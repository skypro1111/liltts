"""Train a small Vocos-type vocoder (the wave stage, liltts.network.WaveStage) from scratch on recordings (the packed
corpus of scripts/vocoder_pack.py).

The recipe is that of Vocos (vocos/experiment.py and configs/vocos.yaml): batches of 16 crops of 16384 samples,
AdamW 5e-4 with betas (0.8, 0.9) on a cosine to zero, hinge GAN with multi-period and multi-resolution
discriminators (the latter weighted 0.1), feature matching, mel reconstruction x45; the critic steps first.
The mel input is the one the pretrained 24 kHz Vocos takes (FFT 1024, hop 256, 100 bands), so heads trained
for it fit this vocoder as well.

The run can be killed at any moment and started again with the same command: it continues from
``last.pt`` (or ``prev.pt`` if the last one is unreadable), which holds the vocoder, both discriminators,
both optimizers and the step. ``vocoder-NNNNNNN.pt`` milestones hold the vocoder alone
(``--vocoder-init`` of scripts/finetune_generator.py reads them).

    python scripts/vocoder_train.py data/vocoder runs/vocoder-384x8 --kind 384x8 --steps 1000000

Needs the vocos package (pip install -e '.[vocoder]') for the discriminators, the losses and the mel input.
Exit codes: 0 finished, 10 stopped on request (SIGTERM / SIGINT, state saved), 3 non-finite loss (nothing saved).
"""
import argparse, json, math, os, signal, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator
from vocos.feature_extractors import MelSpectrogramFeatures
from vocos.loss import DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss, MelSpecReconstructionLoss
from generator_parts import new_vocoder

RATE, FFT, HOP, BANDS, CROP = 24000, 1024, 256, 100, 16384
LISTEN = ("Mark", "Bill", "Daniel", "Alice")


class Corpus:
    def __init__(self, root):
        index = np.load(root / "index.npz")
        self.offset, self.length, self.voice, self.peak, self.held = (index[k] for k in ("offset", "length", "voice", "peak", "held"))
        self.voices = json.loads((root / "index.json").read_text(encoding="utf-8"))["voices"]
        self.audio = np.memmap(root / "audio.int16", dtype=np.int16, mode="r")
        self.train = np.flatnonzero(~self.held & (self.peak > 0.02))
        self.cumulative = np.cumsum(self.length[self.train])

    def clip(self, number):
        return self.audio[self.offset[number]:self.offset[number] + self.length[number]].astype(np.float32) / 32768

    def batch(self, size, random):
        """Crops drawn evenly over the hours of audio. Half keep the level of the corpus (what the acoustic model
        imitates), half are set to a peak of -1..-6 dB as in the Vocos recipe."""
        out = np.zeros((size, CROP), dtype=np.float32)
        for row, position in enumerate(random.integers(0, self.cumulative[-1], size)):
            number = self.train[np.searchsorted(self.cumulative, position, side="right")]
            length, offset = int(self.length[number]), int(self.offset[number])
            if length >= CROP:
                start = offset + int(random.integers(0, length - CROP + 1))
                piece = self.audio[start:start + CROP].astype(np.float32)
            else:
                piece = np.tile(self.audio[offset:offset + length].astype(np.float32), CROP // length + 1)[:CROP]
            gain = 1.0 if random.random() < 0.5 else 10 ** (random.uniform(-6, -1) / 20) / float(self.peak[number])
            out[row] = piece * (gain / 32768)
        return torch.from_numpy(out)


def save(path, state):
    """Never leaves a half-written ``last.pt``: write aside, keep the previous one, then swap."""
    aside = path.with_suffix(".tmp")
    torch.save(state, aside)
    if path.exists():
        os.replace(path, path.with_name("prev.pt"))
    os.replace(aside, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--kind", default="384x8"); parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=16); parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--mrd", type=float, default=0.1); parser.add_argument("--mel", type=float, default=45.0)
    parser.add_argument("--checkpoint-every", type=int, default=2000); parser.add_argument("--evaluate-every", type=int, default=10000)
    parser.add_argument("--milestone-every", type=int, default=50000); parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = args.device
    torch.backends.cudnn.benchmark = True
    recipe = {"kind": args.kind, "steps": args.steps, "batch": args.batch, "lr": args.lr, "mrd": args.mrd, "mel": args.mel, "seed": args.seed}
    corpus = Corpus(args.data)
    feature = MelSpectrogramFeatures(sample_rate=RATE, n_fft=FFT, hop_length=HOP, n_mels=BANDS, padding="center").to(device)
    vocoder = new_vocoder(args.kind).to(device)
    render_wave = lambda mel: vocoder.waveforms(mel.transpose(1, 2))      # mel [B, 100, T] -> wave [B, (T - 1) * HOP]
    periods, resolutions = MultiPeriodDiscriminator().to(device), MultiResolutionDiscriminator().to(device)
    adversarial, critic, matching = GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    mel_loss = MelSpecReconstructionLoss(sample_rate=RATE).to(device)
    critic_parameters = list(periods.parameters()) + list(resolutions.parameters())
    optimizer = torch.optim.AdamW(vocoder.parameters(), args.lr, betas=(0.8, 0.9))
    critic_optimizer = torch.optim.AdamW(critic_parameters, args.lr, betas=(0.8, 0.9))
    step = restarts = 0
    for name in ("last.pt", "prev.pt"):
        if not (args.output / name).exists():
            continue
        try:
            state = torch.load(args.output / name, map_location=device, weights_only=True)
        except Exception as error:
            print(json.dumps({"unreadable": name, "error": str(error)[:200]}), flush=True)
            continue
        if state["recipe"] != recipe:
            sys.exit(f"{name} was trained with {state['recipe']}, this command asks for {recipe}; refusing to mix them")
        vocoder.load_state_dict(state["vocoder"]); periods.load_state_dict(state["periods"]); resolutions.load_state_dict(state["resolutions"])
        optimizer.load_state_dict(state["optimizer"]); critic_optimizer.load_state_dict(state["critic_optimizer"])
        step, restarts = state["step"], state["restarts"] + 1
        print(json.dumps({"resumed_from": name, "step": step, "restarts": restarts}), flush=True)
        break
    else:
        if any(args.output.glob("vocoder-*.pt")):
            sys.exit("milestones exist but no readable last.pt or prev.pt; refusing to start over on top of them")
        count = lambda module: sum(p.numel() for p in module.parameters())
        print(json.dumps({"vocoder_parameters": count(vocoder), "critic_parameters": count(periods) + count(resolutions), "recipe": recipe,
                          "train_clips": len(corpus.train), "train_hours": round(float(corpus.cumulative[-1]) / RATE / 3600, 1),
                          "held_clips": int(corpus.held.sum())}), flush=True)

    held = np.flatnonzero(corpus.held)

    def bundle():
        return {"vocoder": vocoder.state_dict(), "periods": periods.state_dict(), "resolutions": resolutions.state_dict(),
                "optimizer": optimizer.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                "step": step, "restarts": restarts, "recipe": recipe, "vocoder_kind": args.kind}

    def evaluate():
        """Mel distance to the recording on the acoustic model's held-out clips, whole utterances, by voice group."""
        vocoder.eval()
        sums = {}
        with torch.no_grad():
            for number in held:
                wave = torch.from_numpy(corpus.clip(number))[None].to(device)
                fake = render_wave(feature(wave))
                size = min(fake.shape[1], wave.shape[1])
                value = float(mel_loss(fake[:, :size], wave[:, :size]))
                for key in ("all", corpus.voices[corpus.voice[number]]):
                    total, weight = sums.get(key, (0.0, 0))
                    sums[key] = (total + value, weight + 1)
        vocoder.train()
        return {key: round(total / weight, 4) for key, (total, weight) in sorted(sums.items())}

    def render(directory):
        """One held-out recording per listening voice, through its own mel and this vocoder."""
        vocoder.eval()
        directory.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for voice in LISTEN:
                mine = [n for n in held if corpus.voices[corpus.voice[n]] == voice and 6 * RATE <= corpus.length[n] <= 11 * RATE]
                if mine:
                    wave = torch.from_numpy(corpus.clip(mine[0]))[None].to(device)
                    sf.write(directory / f"{voice}_vocoder.wav", render_wave(feature(wave))[0].clamp(-1, 1).cpu().numpy(), RATE)
                    if not (args.output / f"{voice}_recording.wav").exists():
                        sf.write(args.output / f"{voice}_recording.wav", wave[0].cpu().numpy(), RATE)
        vocoder.train()

    stop = {"asked": False}
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: stop.update(asked=True))
    if step == 0:
        print(json.dumps({"step": 0, "held_out_mel": evaluate()}), flush=True)
    started, first, running = time.time(), step, {}
    while step < args.steps:
        if stop["asked"]:
            save(args.output / "last.pt", bundle())
            print(json.dumps({"stopped_at": step}), flush=True)
            sys.exit(10)
        rate = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for group in optimizer.param_groups + critic_optimizer.param_groups:
            group["lr"] = rate
        # A resumed run draws fresh crops: the stream depends on the step and on how often the run was restarted.
        real = corpus.batch(args.batch, np.random.default_rng((args.seed, restarts, step))).to(device, non_blocking=True)
        with torch.no_grad():
            mel = feature(real)
            fake = render_wave(mel)
        real_p, fake_p, _, _ = periods(y=real, y_hat=fake)
        real_r, fake_r, _, _ = resolutions(y=real, y_hat=fake)
        loss_p, parts_p, _ = critic(disc_real_outputs=real_p, disc_generated_outputs=fake_p)
        loss_r, parts_r, _ = critic(disc_real_outputs=real_r, disc_generated_outputs=fake_r)
        critic_loss = loss_p / len(parts_p) + args.mrd * loss_r / len(parts_r)
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_optimizer.step()

        # The generator step needs no gradients for the critics' weights (a third of the step's time); its own
        # gradient is unchanged.
        for parameter in critic_parameters:
            parameter.requires_grad_(False)
        fake = render_wave(mel)
        _, fake_p, maps_real_p, maps_fake_p = periods(y=real, y_hat=fake)
        _, fake_r, maps_real_r, maps_fake_r = resolutions(y=real, y_hat=fake)
        gan_p, list_p = adversarial(disc_outputs=fake_p)
        gan_r, list_r = adversarial(disc_outputs=fake_r)
        gan = gan_p / len(list_p) + args.mrd * gan_r / len(list_r)
        match = matching(fmap_r=maps_real_p, fmap_g=maps_fake_p) / len(maps_real_p) + args.mrd * matching(fmap_r=maps_real_r, fmap_g=maps_fake_r) / len(maps_real_r)
        wave_mel = mel_loss(fake, real)
        loss = gan + match + args.mel * wave_mel
        if not (torch.isfinite(loss) and torch.isfinite(critic_loss)):
            print(json.dumps({"non_finite_at": step, "critic": float(critic_loss), "generator": float(loss)}), flush=True)
            sys.exit(3)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for parameter in critic_parameters:
            parameter.requires_grad_(True)
        step += 1
        for key, value in (("critic", critic_loss), ("adversarial", gan), ("matching", match), ("mel", wave_mel)):
            running[key] = value.item() if key not in running else 0.98 * running[key] + 0.02 * value.item()
        if step % 500 == 0:
            line = {"step": step, **{k: round(v, 4) for k, v in running.items()}, "lr": round(rate, 7),
                    "steps_per_second": round((step - first) / (time.time() - started), 2)}
            print(json.dumps(line), flush=True)
        if step % args.evaluate_every == 0 or step == args.steps:
            line = {"step": step, "held_out_mel": evaluate()}
            print(json.dumps(line), flush=True)
            with open(args.output / "metrics.jsonl", "a", encoding="utf-8") as sink:
                sink.write(json.dumps({**line, **{k: round(v, 4) for k, v in running.items()}}) + "\n")
        if step % args.checkpoint_every == 0 or step == args.steps:
            save(args.output / "last.pt", bundle())
        if step % args.milestone_every == 0 or step == args.steps:
            torch.save({"vocoder": vocoder.state_dict(), "step": step, "vocoder_kind": args.kind}, args.output / f"vocoder-{step:07d}.pt")
            render(args.output / f"clips-{step:07d}")
    print("done", flush=True)


if __name__ == "__main__":
    main()
