"""Train a conditional flow-matching mel head (FlowMelStage) on a frozen acoustic model.

Given a frozen acoustic model and a pretrained L1 MelStage (``--mu head.pt``), fits a
flow decoder (default Matcha U-Net, or compact ~2.58M ConvNeXt with ``--small``) to
sample sharp, textured log-mel spectrograms without the smoothing that causes metallic
reverb in Vocos.

    python scripts/train_flow_head.py runs/NAME/inference.pt data/two runs/NAME/flow \
        --mu runs/NAME/head/head.pt --small --head-prosody own --steps 40000 --bf16
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from vocos.feature_extractors import MelSpectrogramFeatures

from liltts.batching import LengthGroupedSampler, assemble
from liltts.checkpoint import load_checkpoint
from liltts.dataset import SpeechDataset
from generator_parts import head_sizes, new_flow_head, new_head


def states(model, batch, head_prosody="own"):
    own = torch.zeros(batch["symbol_ids"].shape[0], dtype=torch.bool, device=batch["symbol_ids"].device)
    passed = model.recorded_pass(batch, 0.0, recorded=own, tests=False)
    prosody = passed.condition if head_prosody == "own" else batch["prosody_frames"]
    return passed.acoustic_states, passed.frame_mask, prosody


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mu", type=Path, required=True, help="pretrained L1 MelStage head.pt")
    parser.add_argument("--small", action="store_true", help="compact ~2.58M SmallFlowDecoder (ConvNeXt)")
    parser.add_argument("--head-prosody", choices=("recorded", "own"), default="own")
    parser.add_argument("--strengths", type=Path)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-frames", type=int, default=18000)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--eval-limit", type=int, default=128)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = args.device

    model = load_checkpoint(args.checkpoint, device)
    c = model.config
    for p in model.parameters():
        p.requires_grad_(False)

    mu_state = torch.load(args.mu, map_location="cpu", weights_only=True)
    sizes = head_sizes(mu_state)
    mu_stage = new_head(c, sizes["mel_stage_width"], sizes["mel_stage_blocks"], sizes["mel_band_count"])
    mu_stage.load_state_dict(mu_state)
    for p in mu_stage.parameters():
        p.requires_grad_(False)
    mu_stage.eval()

    flow = new_flow_head(c, mu_stage, bands=sizes["mel_band_count"], small=args.small).to(device)
    feature = MelSpectrogramFeatures(
        sample_rate=c.sampling_rate_hz, n_fft=1024, hop_length=c.frame_shift_samples,
        n_mels=sizes["mel_band_count"], padding="center",
    ).to(device)

    there = lambda name: args.data / name if (args.data / name).exists() else None
    options = dict(force_vowel_voicing=True, style_file=there("styles.json"),
                   focus_file=there("focus.json"), strength_file=args.strengths)
    data = SpeechDataset(args.data / "annotations" / "train.jsonl", c, **options)
    data.warm_up(range(len(data)), threads=args.workers)
    val = SpeechDataset(args.data / "annotations" / "validation.jsonl", c, keep_in_memory=False, **options)

    # Measure mel mean / std on a subset of training clips so flow integrates in standard-normal space.
    with torch.no_grad():
        s1, s2, count = 0.0, 0.0, 0
        for idx in range(0, len(data), max(1, len(data) // 256)):
            mel = feature(data[idx]["waveform"].unsqueeze(0).to(device))
            s1 += float(mel.sum())
            s2 += float(mel.square().sum())
            count += mel.numel()
        mean = s1 / max(1, count)
        std = math.sqrt(max(1e-6, s2 / max(1, count) - mean * mean))
        flow.mean.fill_(mean)
        flow.std.fill_(std)

    ema = copy.deepcopy(flow).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    trainable = [p for p in flow.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    use_bf16 = bool(args.bf16 and str(device).startswith("cuda"))
    sampler = LengthGroupedSampler(data.frames, args.batch_frames, args.max_batch, args.seed)
    print(json.dumps({"step": 0, "small": args.small, "flow_parameters": sum(p.numel() for p in trainable),
                      "mel_mean": round(mean, 4), "mel_std": round(std, 4)}), flush=True)

    def evaluate():
        ema.eval()
        gen = torch.Generator().manual_seed(0)
        total, n = 0.0, min(len(val), args.eval_limit) if args.eval_limit else len(val)
        with torch.no_grad():
            for idx in range(n):
                batch = assemble([val[idx]], device)
                acoustic, mask, prosody = states(model, batch, args.head_prosody)
                target = feature(batch["waveform"].float())[..., :mask.shape[1]].transpose(1, 2)
                total += float(ema.loss(acoustic, prosody, mask, target, generator=gen))
        return round(total / max(1, n), 4)

    started, running = time.time(), 0.0
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = next(sampler)
        batch = assemble([data[i] for i in indices], device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            acoustic, mask, prosody = states(model, batch, args.head_prosody)
            target = feature(batch["waveform"].float())[..., :mask.shape[1]].transpose(1, 2)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = flow.loss(acoustic, prosody, mask, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 10.0)
        optimizer.step()
        with torch.no_grad():
            decay = min(args.ema_decay, (1 + step) / (10 + step))
            for ep, fp in zip(ema.parameters(), flow.parameters()):
                ep.mul_(decay).add_(fp, alpha=1.0 - decay)
        running = loss.item() if step == 1 else 0.98 * running + 0.02 * loss.item()
        if step % 500 == 0:
            print(json.dumps({"step": step, "flow": round(running, 4),
                              "steps_per_second": round(step / (time.time() - started), 2)}), flush=True)
        if step % 5000 == 0 or step == args.steps:
            payload = {
                "flow": {k: v.detach().cpu() for k, v in flow.state_dict().items()},
                "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                "small": bool(args.small),
                "step": step,
            }
            torch.save(payload, args.output / "flow.pt")
            print(json.dumps({"step": step, "val_flow": evaluate()}), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
