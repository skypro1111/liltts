#!/usr/bin/env python
"""How strongly does each recording carry its style tag? One number per tagged utterance, for ``liltts train --strengths``.

    python scripts/build_style_strengths.py --data data/emotion

The number is the utterance's place along its tag's direction in the features of scripts/style_classifier.py
(spectrum of voiced and unvoiced sounds, melody, loudness, timing), with the untagged recordings at 0 and the
tag's average recording at 1. The direction is the matched filter: the tag's mean against the spread of untagged
speech (ridge-regularised), which lets the wording of a sentence disturb the number as little as a linear measure
can. Directions come from the training split; the other splits are measured along them.

A model trained with these numbers as the scale of the tag vector has heard its tags weak and strong, so
``style_strength`` above 1 at synthesis asks for something it knows, up to about the strongest recordings (the
95th percentile is printed and stored). A tag vector scaled beyond anything trained gave a metallic echo.

Kept at 1: styles spoken without voice (too few sounds to measure), tags whose spread is no more than the spread
the same measure has on untagged speech (that spread is wording, not strength), and utterances that cannot be measured.
Writes DATA/strengths.json {id: strength} and DATA/strengths-summary.json.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

LOW, HIGH = 0.3, 2.0


def load_features():
    spec = importlib.util.spec_from_file_location("style_classifier", Path(__file__).resolve().parent / "style_classifier.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.features


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Directory with annotations/, styles.json and config.json")
    parser.add_argument("--min-spread", type=float, default=0.1, help="Spread a tag's strength must have beyond that of untagged speech")
    args = parser.parse_args()
    from liltts.config import data_config
    features = load_features()
    names = json.loads((args.data / "styles.json").read_text(encoding="utf-8"))
    c = data_config(args.data / "config.json")
    acoustic = Path(json.loads((args.data / "annotations" / "annotations.json").read_text())["acoustic_root"])
    tags = ["none"] + list(c.style_names)

    def measured(split):
        xs, ys, ids = [], [], []
        path = args.data / "annotations" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else ():
            if not line.strip():
                continue
            row = json.loads(line)
            stored = torch.load(acoustic / row["path"], map_location="cpu", weights_only=True)
            prosody = stored["prosody"].numpy()
            f = features(row["tokens"], row["durations"], stored["mel"].numpy(), prosody[:, 0], prosody[:, 1] > 0.5,
                         (prosody[:, 2] - c.energy_offset) / c.energy_divisor, c.frame_shift_samples / c.sampling_rate_hz)
            if f is not None:
                xs.append(f); ys.append(tags.index(names.get(row["id"], "none"))); ids.append(row["id"])
        return np.array(xs), np.array(ys), np.array(ids)

    x, y, ids = measured("train")
    plain = x[y == 0]
    centre, scale = plain.mean(0), plain.std(0) + 1e-6
    z = (x - centre) / scale
    cov = np.cov(z[y == 0].T)
    cov += 0.5 * np.trace(cov) / len(cov) * np.eye(len(cov))
    filters, summary, strengths = {}, {}, {}
    print(f"{'tag':11s} clips    p5   p50   p95   spread beyond untagged speech")
    for index, tag in enumerate(tags[1:], 1):
        mine = z[y == index]
        if tag in c.voiceless_style_names or len(mine) < 50:
            summary[tag] = {"fixed": "spoken without voice" if tag in c.voiceless_style_names else "too few measurable recordings"}
            print(f"{tag:11s} {len(mine):5d}  kept at 1: {summary[tag]['fixed']}")
            continue
        direction = mine.mean(0)
        w = np.linalg.solve(cov, direction)
        w /= direction @ w
        s, noise = mine @ w, z[y == 0] @ w
        beyond = float(np.sqrt(max(s.var() - noise.var(), 0.0)))
        if beyond < args.min_spread:
            summary[tag] = {"fixed": "its spread is that of untagged speech", "spread": round(beyond, 3)}
            print(f"{tag:11s} {len(mine):5d}  kept at 1: {summary[tag]['fixed']} ({beyond:.2f})")
            continue
        filters[index] = w
        clipped = np.clip(s, LOW, HIGH)
        summary[tag] = {"clips": int(len(mine)), "p5": round(float(np.percentile(clipped, 5)), 2), "p50": round(float(np.percentile(clipped, 50)), 2),
                        "p95": round(float(np.percentile(clipped, 95)), 2), "spread": round(beyond, 3)}
        print(f"{tag:11s} {len(mine):5d} {summary[tag]['p5']:5.2f} {summary[tag]['p50']:5.2f} {summary[tag]['p95']:5.2f}   {beyond:.2f}")
    for split in ("train", "validation", "test"):
        if split != "train":
            x, y, ids = measured(split)
            if not len(x):
                continue
            z = (x - centre) / scale
        for index, w in filters.items():
            for key, value in zip(ids[y == index], np.clip(z[y == index] @ w, LOW, HIGH)):
                strengths[str(key)] = round(float(value), 3)
    (args.data / "strengths.json").write_text(json.dumps(strengths), encoding="utf-8")
    (args.data / "strengths-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(strengths):,} utterances with a strength; the rest count as 1")


if __name__ == "__main__":
    main()
