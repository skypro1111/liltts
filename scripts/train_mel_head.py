"""Train the mel head of the neural generator on a frozen acoustic model (with or without style tags and a focus word).

The acoustic model stays frozen. Its acoustic states are computed as the trainer does without teacher forcing
(tags added, the recording's focus word marked, acoustic stage on the model's own predicted prosody) and a small head
(the mel stage, liltts.network.MelStage) learns the log-mel spectrogram the vocoder takes (24 kHz, FFT 1024, hop 256,
100 bands). With --init the head starts from the one trained for the model this one grew from, otherwise from scratch
(--head WIDTHxLAYERS). Before and after, on held-out clips and by tag: the head's mel error and the vocoder's own error
on the recordings (its ceiling on this voice and these styles).

    python scripts/train_mel_head.py runs/NAME/inference.pt data/emotion runs/NAME-head \
        --vocoder runs/vocoder-384x8/vocoder-1000000.pt --steps 20000 [--init OLD/head.pt] [--strengths data/emotion/strengths.json]

The data folder holds annotations/{train,validation,test}.jsonl and, for a tagged model, styles.json and focus.json.
Needs the vocos package (pip install -e '.[vocoder]').
"""
import argparse, json, math, time
from pathlib import Path
import torch, torch.nn as nn
from vocos.feature_extractors import MelSpectrogramFeatures
from vocos.loss import MelSpecReconstructionLoss
from liltts.batching import LengthGroupedSampler, assemble
from liltts.checkpoint import load_checkpoint
from liltts.dataset import SpeechDataset
from frozen_states import batch_states, cache_states, compare, frame_mask
from generator_parts import head_sizes, new_head, stored_vocoder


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path); parser.add_argument("data", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--init", type=Path, help="head.pt to start from"); parser.add_argument("--vocoder", type=Path, required=True)
    parser.add_argument("--head", default="256x4", help="width x layers of a head trained from scratch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--steps", type=int, default=10000); parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--strengths", type=Path, help="per-recording tag strengths the acoustic model was trained with")
    parser.add_argument("--seed", type=int, help="seed of the head's first weights (default: not fixed)")
    parser.add_argument("--cache-states", action="store_true", help="compute the frozen model's states once for every recording "
                        "(scripts/frozen_states.py) instead of at every step")
    parser.add_argument("--head-prosody", choices=("recorded", "own"), default="recorded",
                        help="prosody triple fed to the mel head (own matches synthesis)")
    parser.add_argument("--batch-frames", type=int, default=9000)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--eval-limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = args.device
    model = load_checkpoint(args.checkpoint, device)        # refuses a checkpoint of another text front end
    c = model.config
    for p in model.parameters():
        p.requires_grad_(False)
    if args.init:
        start = torch.load(args.init, map_location="cpu", weights_only=True)
        sizes = head_sizes(start)
        head = new_head(c, sizes["mel_stage_width"], sizes["mel_stage_blocks"], sizes["mel_band_count"]).to(device)
        head.load_state_dict(start)
    else:
        width, layers = (int(v) for v in args.head.split("x"))
        head = new_head(c, width, layers, 100).to(device)
    feature = MelSpectrogramFeatures(sample_rate=c.sampling_rate_hz, n_fft=1024, hop_length=c.frame_shift_samples, n_mels=100, padding="center").to(device)
    mel_loss = MelSpecReconstructionLoss(sample_rate=c.sampling_rate_hz).to(device)
    # The vocoder alone, as the finished model will hold it.
    vocoder = stored_vocoder(torch.load(args.vocoder, map_location="cpu", weights_only=True)["vocoder"]).to(device).eval()
    there = lambda name: args.data / name if (args.data / name).exists() else None
    names = json.loads(there("styles.json").read_text()) if there("styles.json") else {}
    options = dict(force_vowel_voicing=True, style_file=there("styles.json"), focus_file=there("focus.json"), strength_file=args.strengths)
    held = [SpeechDataset(args.data / "annotations" / f"{part}.jsonl", c, keep_in_memory=False, **options) for part in ("validation", "test")]

    def kind(key):
        return names.get(key) or ("question" if key.startswith("qq_") else "statement" if key.startswith("qs_") else "neutral")

    def evaluate(ceiling=False):
        """Held-out, by tag: the head's mel error (absolute, log-mel) and, once, the vocoder's on the recordings."""
        head.eval()
        sums = {}
        with torch.no_grad():
            for data in held:
                limit = min(len(data), args.eval_limit) if args.eval_limit else len(data)
                for index in range(limit):
                    item = data[index]
                    batch = assemble([item], device)
                    acoustic, mask, prosody = states_with_prosody(model, batch, args.head_prosody)
                    target = feature(batch["waveform"])[..., :mask.shape[1]].transpose(1, 2)
                    values = {"head": float((head(acoustic, prosody, mask) - target).abs().mean())}
                    if ceiling:
                        wave = batch["waveform"]
                        fake = vocoder.waveforms(feature(wave).transpose(1, 2))
                        size = min(fake.shape[1], wave.shape[1])
                        values["vocoder"] = float(mel_loss(fake[:, :size], wave[:, :size]))
                    for group in ("all", kind(data.rows[index]["id"])):
                        for name, value in values.items():
                            total, weight = sums.get((group, name), (0.0, 0))
                            sums[(group, name)] = (total + value, weight + 1)
        head.train()
        return {f"{group}/{name}": round(total / weight, 4) for (group, name), (total, weight) in sorted(sums.items())}

    print(json.dumps({"step": 0, "head_parameters": sum(p.numel() for p in head.parameters()), "held_out": evaluate(ceiling=True)}), flush=True)
    data = SpeechDataset(args.data / "annotations" / "train.jsonl", c, **options)
    data.warm_up(range(len(data)), threads=args.workers)
    sampler = LengthGroupedSampler(data.frames, args.batch_frames, args.max_batch, 1)
    cached = None
    if args.cache_states and args.head_prosody == "recorded":
        cached = cache_states(states, model, data, assemble, device)
        probe = LengthGroupedSampler(data.frames, args.batch_frames, args.max_batch, 2)
        print(json.dumps({"cached_states": len(cached), **compare(states, model, cached, data, assemble, [next(probe) for _ in range(8)], device)}), flush=True)
    optimizer = torch.optim.AdamW(head.parameters(), args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    use_bf16 = bool(args.bf16 and str(device).startswith("cuda"))
    started, running = time.time(), 0.0
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, step / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = ((head(acoustic, prosody, mask) - target).abs().mean(-1) * mask).sum() / mask.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 10.0)
        optimizer.step()
        running = loss.item() if step == 1 else 0.98 * running + 0.02 * loss.item()
        if step % 500 == 0:
            print(json.dumps({"step": step, "mel_l1": round(running, 4), "steps_per_second": round(step / (time.time() - started), 2)}), flush=True)
        if step % 2500 == 0 or step == args.steps:
            torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, args.output / "head.pt")
            print(json.dumps({"step": step, "held_out": evaluate()}), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
