"""Fine-tune the mel head and the vocoder together on the spectrograms the acoustic model itself predicts.

The vocoder (the wave stage, liltts.network.WaveStage) was trained on spectrograms of recordings. The mel head (the
mel stage, liltts.network.MelStage), fitted to the absolute error, draws smoother ones, and what the vocoder makes of
those has a metallic echo. Here both learn from the head's own output, with the losses of Vocos (mel reconstruction
x45, multi-period and multi-resolution discriminators continued from the vocoder's pretraining, feature matching);
the head also keeps its fit to the recording's mel. The acoustic model stays frozen and is run as at synthesis: tags
(at the strength of each recording when --strengths is given), the recording's focus word, the acoustic stage on its
own predicted prosody. --ssim and --gvar add the structure and texture terms of GrainSpeech to the head's
spectrogram (the released model: --ssim 1 --gvar 0.5).

    python scripts/finetune_generator.py runs/NAME/inference.pt data/emotion runs/NAME-generator --head runs/NAME-head/head.pt \
        --vocoder 384x8 --vocoder-init runs/vocoder-384x8/vocoder-1000000.pt --critics runs/vocoder-384x8/last.pt --mrd 0.1 \
        --ssim 1 --gvar 0.5 --lr 1e-4 --steps 20000 --strengths data/emotion/strengths.json

Needs the vocos package (pip install -e '.[vocoder]').

Every --checkpoint-every steps: last.pt, head.pt and vocoder.pt (what scripts/attach_generator.py reads), the held-out mel
distance and clips-NNNNNN/ with one sentence under several tags.
"""
import argparse, json, math, time
from pathlib import Path
import torch, torch.nn as nn
import torch.nn.functional as F
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.feature_extractors import MelSpectrogramFeatures
from vocos.loss import DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss, MelSpecReconstructionLoss
from liltts.batching import LengthGroupedSampler, assemble
from liltts.checkpoint import load_checkpoint
from liltts.dataset import SpeechDataset
from liltts.network import conditioning
from liltts.text import phonemize
from frozen_states import batch_states, cache_states, compare, frame_mask
from generator_parts import acoustic_parameters, head_sizes, is_small_flow, new_flow_head, new_head, new_vocoder, pretrained_vocoder

TEXT = "Майстер забив цвях прямо в трубу, і в сусідів знизу тече стеля, а він мені розказує, що труба була стара."


def states(model, batch):
    """Acoustic states as at synthesis, with the recording's frame counts and focus word."""
    own = torch.zeros(batch["symbol_ids"].shape[0], dtype=torch.bool, device=batch["symbol_ids"].device)
    passed = model.recorded_pass(batch, 0.0, recorded=own, tests=False)
    return passed.acoustic_states, passed.frame_mask


def states_with_prosody(model, batch, head_prosody="recorded"):
    own = torch.zeros(batch["symbol_ids"].shape[0], dtype=torch.bool, device=batch["symbol_ids"].device)
    passed = model.recorded_pass(batch, 0.0, recorded=own, tests=False)
    prosody = passed.condition if head_prosody == "own" else batch["prosody_frames"]
    return passed.acoustic_states, passed.frame_mask, prosody


def write(path, wave, rate, rms=0.06):
    import soundfile as sf
    wave = wave.detach().float().cpu()
    wave = wave * (rms / wave.square().mean().sqrt().clamp_min(1e-5))
    sf.write(path, (wave / max(1.0, float(wave.abs().max()) / 0.98)).numpy(), rate)

def window_mean(value, mask, kernel):
    """Mean of ``value`` [B, 1, T, F] under ``kernel`` [1, 1, kt, kf], counting only cells inside ``mask``."""
    padding = (kernel.shape[2] // 2, kernel.shape[3] // 2)
    return F.conv2d(value * mask, kernel, padding=padding) / F.conv2d(mask, kernel, padding=padding).clamp_min(1e-6)


def grain_losses(predicted, target, mask, size=(11, 5), sigma=(1.5, 1.0)):
    """The two terms GrainSpeech (github.com/lab-emi/GrainSpeech, grainspeech/model_l1_ssim_gvar.py) adds to the
    absolute error of a predicted spectrogram [B, T, F] so that it keeps the fine texture of a recorded one:

    structure    1 - SSIM in a Gaussian window of 11 frames x 5 bands (local mean, contrast and co-variation);
    texture      absolute difference of the log local variances of the frame-to-frame and band-to-band steps.

    An absolute-error fit alone draws the average of the spectrograms a text allows: smooth, and a vocoder turns
    smoothness into a metallic echo."""
    p, t = predicted.float()[:, None], target.float()[:, None]
    m = mask[:, None, :, None].expand_as(p).float()
    time = torch.arange(size[0], device=p.device) - (size[0] - 1) / 2
    band = torch.arange(size[1], device=p.device) - (size[1] - 1) / 2
    bell = torch.exp(-0.5 * (time / sigma[0]).square())[:, None] * torch.exp(-0.5 * (band / sigma[1]).square())[None]
    bell = (bell / bell.sum())[None, None]
    box = torch.full((1, 1, *size), 1 / (size[0] * size[1]), device=p.device)
    mean_p, mean_t = window_mean(p, m, bell), window_mean(t, m, bell)
    var_p = (window_mean(p * p, m, bell) - mean_p.square()).clamp_min(0)
    var_t = (window_mean(t * t, m, bell) - mean_t.square()).clamp_min(0)
    together = window_mean(p * t, m, bell) - mean_p * mean_t
    inside = m > 0
    span = (t.masked_fill(~inside, float("-inf")).flatten(1).amax(1) - t.masked_fill(~inside, float("inf")).flatten(1).amin(1))
    span = span.clamp_min(1e-6).detach().view(-1, 1, 1, 1)
    c1, c2 = (0.01 * span).square(), (0.03 * span).square()
    ssim = ((2 * mean_p * mean_t + c1) * (2 * together + c2) / ((mean_p.square() + mean_t.square() + c1) * (var_p + var_t + c2)).clamp_min(1e-6)).clamp(-1, 1)
    structure = ((1 - ssim) * m).sum() / m.sum().clamp_min(1)
    texture = 0
    for axis in (2, 3):
        step = lambda x: x.diff(dim=axis)
        both = m.narrow(axis, 1, m.shape[axis] - 1) * m.narrow(axis, 0, m.shape[axis] - 1)
        spread = lambda x: torch.log((window_mean(x.square(), both, box) - window_mean(x, both, box).square()).clamp_min(1e-6) + 1e-6)
        texture = texture + ((spread(step(p)) - spread(step(t)).detach()).abs() * both).sum() / both.sum().clamp_min(1)
    return structure, texture / 2


SEGMENT, CONTEXT, HOP = 65, 16, 256      # frames decoded per crop (64 hops of audio), frames of context on each side


def crops(mel, wave, lengths, generator):
    """Per row a random stretch of SEGMENT frames with CONTEXT frames around it (zeros outside the utterance)
    and the matching samples of the recording."""
    start = (torch.rand(len(lengths), generator=generator) * (lengths.cpu() - SEGMENT + 1).clamp_min(1)).long().to(mel.device)
    index = start[:, None] - CONTEXT + torch.arange(SEGMENT + 2 * CONTEXT, device=mel.device)[None]
    inside = (index >= 0) & (index < lengths[:, None])
    piece = mel.gather(1, index.clamp(0, mel.shape[1] - 1)[..., None].expand(-1, -1, mel.shape[-1])) * inside[..., None]
    samples = start[:, None] * HOP + torch.arange((SEGMENT - 1) * HOP, device=mel.device)[None]
    return piece, wave.gather(1, samples.clamp(max=wave.shape[1] - 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint"); parser.add_argument("data", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--strengths", type=Path); parser.add_argument("--voice", default="Siren")
    parser.add_argument("--tags", nargs="*", default=["", "angry", "whispers", "shouting", "sad", "happy"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--head", type=Path)
    group.add_argument("--flow", type=Path, help="frozen FlowMelStage checkpoint (flow.pt): only the vocoder is fine-tuned")
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--head-prosody", choices=("recorded", "own"), default="recorded")
    parser.add_argument("--head-width", type=int, default=256)
    parser.add_argument("--head-layers", type=int, default=4)
    parser.add_argument("--vocoder", default="pretrained"); parser.add_argument("--vocoder-init", type=Path)
    parser.add_argument("--steps", type=int, default=30000); parser.add_argument("--disc-warmup", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-4); parser.add_argument("--head-weight", type=float, default=5.0)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--batch-frames", type=int, default=6000)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--critics", type=Path); parser.add_argument("--mrd", type=float, default=1.0)
    parser.add_argument("--ssim", type=float, default=0.0, help="weight of the structure term on the head's spectrogram (GrainSpeech: 1)")
    parser.add_argument("--gvar", type=float, default=0.0, help="weight of the texture term on the head's spectrogram (GrainSpeech: 0.5)")
    parser.add_argument("--seed", type=int, help="seed of whatever is drawn besides the batches and the crops, which are seeded (default: not fixed)")
    parser.add_argument("--cache-states", action="store_true", help="compute the frozen model's states once for every recording "
                        "(scripts/frozen_states.py) instead of at every step")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = args.device
    model = load_checkpoint(args.checkpoint, device)        # refuses a checkpoint of another text front end
    c = model.config
    for p in model.parameters():
        p.requires_grad_(False)
    use_flow = args.flow is not None
    if use_flow:
        saved = torch.load(args.flow, map_location="cpu", weights_only=True)
        flow_state = saved.get("ema", saved.get("flow", saved))
        sizes = head_sizes(flow_state)
        mu_stage = new_head(c, sizes["mel_stage_width"], sizes["mel_stage_blocks"], sizes["mel_band_count"])
        head = new_flow_head(c, mu_stage, bands=sizes["mel_band_count"], small=bool(saved.get("small", is_small_flow(flow_state)))).to(device)
        head.load_state_dict(flow_state)
        head.steps = args.flow_steps
        for p in head.parameters():
            p.requires_grad_(False)
        head.eval()
    else:
        head = new_head(c, args.head_width, args.head_layers, 100).to(device)
        head.load_state_dict(torch.load(args.head, map_location=device, weights_only=True))
    # mel [B, T, 100] -> wave [B, (T - 1) * HOP]; with a slice of frames only those are rendered
    vocoder = (pretrained_vocoder() if args.vocoder == "pretrained" else new_vocoder(args.vocoder)).to(device)
    if args.vocoder_init:
        vocoder.load_state_dict(torch.load(args.vocoder_init, map_location=device, weights_only=True)["vocoder"])
    periods, resolutions = MultiPeriodDiscriminator().to(device), MultiResolutionDiscriminator().to(device)
    if args.critics:
        state = torch.load(args.critics, map_location=device, weights_only=True)
        periods.load_state_dict(state["periods"]); resolutions.load_state_dict(state["resolutions"])
        args.disc_warmup = 0
        del state
    adversarial, critic, matching = GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    mel_loss = MelSpecReconstructionLoss(sample_rate=c.sampling_rate_hz).to(device)
    feature = MelSpectrogramFeatures(sample_rate=c.sampling_rate_hz, n_fft=1024, hop_length=HOP, n_mels=100, padding="center").to(device)
    count = lambda module: sum(p.numel() for p in module.parameters())
    print(json.dumps({"acoustic": acoustic_parameters(model), "head": count(head), "vocoder": count(vocoder),
                      "total_inference": acoustic_parameters(model) + count(head) + count(vocoder)}), flush=True)
    generator_parameters = list(vocoder.parameters()) if use_flow else (list(head.parameters()) + list(vocoder.parameters()))
    critic_parameters = list(periods.parameters()) + list(resolutions.parameters())
    optimizer = torch.optim.AdamW(generator_parameters, args.lr, betas=(0.8, 0.9))
    critic_optimizer = torch.optim.AdamW(critic_parameters, args.lr, betas=(0.8, 0.9))
    there = lambda name: args.data / name if (args.data / name).exists() else None
    options = dict(force_vowel_voicing=True, style_file=there("styles.json"), focus_file=there("focus.json"), strength_file=args.strengths)
    held = SpeechDataset(args.data / "annotations" / "validation.jsonl", c, keep_in_memory=False, **options)
    captured = {}
    model.acoustic_stage.register_forward_hook(lambda module, inputs, output: captured.update(acoustic=output))

    def held_out():
        """Mel distance between the recording and the whole chain on recorded durations and pitch."""
        head.eval(); vocoder.eval()
        total, parts = 0.0, [0.0, 0.0, 0.0]
        limit = min(len(held), args.eval_limit) if args.eval_limit else len(held)
        with torch.no_grad():
            for index in range(limit):
                batch = assemble([held[index]], device)
                acoustic, mask, prosody = states_with_prosody(model, batch, args.head_prosody)
                drawn = head(acoustic, prosody, mask)
                fake = vocoder.waveforms(drawn)
                total += float(mel_loss(fake, batch["waveform"][:, :fake.shape[1]]))
                target = feature(batch["waveform"])[..., :mask.shape[1]].transpose(1, 2)
                structure, texture = grain_losses(drawn, target, mask)
                for k, value in enumerate(((drawn - target).abs().mean(), structure, texture)):
                    parts[k] += float(value)
        if not use_flow:
            head.train()
        vocoder.train()
        print(json.dumps({"held_out_head": dict(zip(("l1", "structure", "texture"), (round(v / max(1, limit), 4) for v in parts)))}), flush=True)
        return round(total / max(1, limit), 4)

    def render(directory):
        head.eval(); vocoder.eval()
        directory.mkdir(parents=True, exist_ok=True)
        speaker = torch.tensor([c.voice_names.index(args.voice)], device=device)
        phones = phonemize(TEXT)
        tokens, stress = torch.tensor([phones.ids], device=device), torch.tensor([phones.stress], device=device)
        with torch.no_grad():
            for tag in args.tags:
                style = torch.tensor([c.style_names.index(tag) + 1 if tag else 0], device=device)
                _, _, info = model(tokens, stress, torch.tensor([tokens.shape[1]], device=device), speaker, style=style)
                mel = head(captured["acoustic"], conditioning(info.prosody, 0.0)[1], info.frame_mask)
                write(directory / f"{tag or 'none'}.wav", vocoder.waveforms(mel)[0], c.sampling_rate_hz)
        if not use_flow:
            head.train()
        vocoder.train()

    print(json.dumps({"step": 0, "held_out_mel": held_out()}), flush=True)
    data = SpeechDataset(args.data / "annotations" / "train.jsonl", c, **options)
    data.warm_up(range(len(data)), threads=16)
    sampler = LengthGroupedSampler(data.frames, args.batch_frames, args.max_batch, 7)
    chooser = torch.Generator().manual_seed(11)
    cached = None
    if args.cache_states and args.head_prosody == "recorded":
        cached = cache_states(states, model, data, assemble, device, args.batch_frames, args.max_batch)
        probe = LengthGroupedSampler(data.frames, args.batch_frames, args.max_batch, 2)
        print(json.dumps({"cached_states": len(cached), **compare(states, model, cached, data, assemble, [next(probe) for _ in range(8)], device)}), flush=True)
    use_bf16 = bool(args.bf16 and str(device).startswith("cuda"))
    started, running = time.time(), {}
    for step in range(1, args.steps + 1):
        rate = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups + critic_optimizer.param_groups:
            group["lr"] = rate
        indices = next(sampler)
        batch = assemble([data[i] for i in indices], device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if cached is None:
                acoustic, mask, prosody = states_with_prosody(model, batch, args.head_prosody)
            else:
                mask = frame_mask(batch)
                acoustic = batch_states(cached, indices, mask)
                prosody = batch["prosody_frames"]
            target = feature(batch["waveform"].float())[..., :mask.shape[1]].transpose(1, 2)
            if use_flow:
                predicted = head(acoustic, prosody, mask, seed=step).float()
        if not use_flow:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                predicted = head(acoustic, prosody, mask).float()
        piece, real = crops(predicted, batch["waveform"], batch["frames_per_row"], chooser)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            fake = vocoder.waveforms(piece, slice(CONTEXT, CONTEXT + SEGMENT)).float()
        # discriminators
        real_p, fake_p, _, _ = periods(y=real, y_hat=fake.detach())
        real_r, fake_r, _, _ = resolutions(y=real, y_hat=fake.detach())
        loss_p, parts_p, _ = critic(disc_real_outputs=real_p, disc_generated_outputs=fake_p)
        loss_r, parts_r, _ = critic(disc_real_outputs=real_r, disc_generated_outputs=fake_r)
        critic_loss = loss_p / len(parts_p) + args.mrd * loss_r / len(parts_r)
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic_parameters, 100.0)
        critic_optimizer.step()
        terms = {"critic": critic_loss.item()}
        if step > args.disc_warmup:
            for parameter in critic_parameters:      # same generator gradient, no gradient kept for the critics
                parameter.requires_grad_(False)
            _, fake_p, maps_real_p, maps_fake_p = periods(y=real, y_hat=fake)
            _, fake_r, maps_real_r, maps_fake_r = resolutions(y=real, y_hat=fake)
            gan_p, list_p = adversarial(disc_outputs=fake_p)
            gan_r, list_r = adversarial(disc_outputs=fake_r)
            match = matching(fmap_r=maps_real_p, fmap_g=maps_fake_p) / len(maps_real_p) + args.mrd * matching(fmap_r=maps_real_r, fmap_g=maps_fake_r) / len(maps_real_r)
            wave_mel = mel_loss(fake, real)
            head_mel = ((predicted - target).abs().mean(-1) * mask).sum() / mask.sum()
            gan = gan_p / len(list_p) + args.mrd * gan_r / len(list_r)
            loss = gan + match + 45 * wave_mel + (0.0 if use_flow else args.head_weight * head_mel)
            if not use_flow and (args.ssim or args.gvar):
                structure, texture = grain_losses(predicted, target, mask)
                loss = loss + args.head_weight * (args.ssim * structure + args.gvar * texture)
                terms.update(structure=structure.item(), texture=texture.item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(generator_parameters, 100.0)
            optimizer.step()
            for parameter in critic_parameters:
                parameter.requires_grad_(True)
            terms.update(adversarial=gan.item(), matching=match.item(), wave_mel=wave_mel.item(), head_mel=head_mel.item())
        for key, value in terms.items():
            running[key] = value if key not in running else 0.98 * running[key] + 0.02 * value
        if step % 250 == 0:
            print(json.dumps({"step": step, **{k: round(v, 4) for k, v in running.items()}, "steps_per_second": round(step / (time.time() - started), 2)}), flush=True)
        if step % args.checkpoint_every == 0 or step == args.steps:
            torch.save({"head": head.state_dict(), "vocoder": vocoder.state_dict(), "step": step, "vocoder_kind": args.vocoder,
                        "head_width": args.head_width, "head_layers": args.head_layers}, args.output / "last.pt")
            torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, args.output / "head.pt")
            torch.save({"vocoder": {k: v.detach().cpu() for k, v in vocoder.state_dict().items()}, "step": step}, args.output / "vocoder.pt")
            print(json.dumps({"step": step, "held_out_mel": held_out()}), flush=True)
            render(args.output / f"clips-{step:06d}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
