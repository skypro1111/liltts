"""Can the style tag be told from the sound alone — in the recordings, and in a checkpoint's speech?

    python scripts/style_classifier.py --annotations data/emotion/annotations --styles data/emotion/styles.json \
        --checkpoint runs/RUN/inference.pt --voice Siren --output eval/style-classifier

A classifier is trained on the recordings to name the tag of an utterance from its sound: the spectrum of its
voiced and unvoiced sounds (timbre, breathiness, tension), its melody, its loudness and its timing. No single
feature is trusted in advance; ``--groups`` reports what each family of features knows on its own.

1. Recordings: accuracy on recordings the classifier did not see (five folds). This is how distinguishable the tags
   are in the data at all; chance is one in the number of tags.
2. Checkpoint: held-out TEXTS are spoken under every tag (the same text nine times, so the wording cannot give the
   tag away) and the classifier names the tag. Features are taken relative to the untagged speech of the same
   source (recordings: untagged recordings; model: its untagged speech), so the generator's own colour cancels.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from liltts.text import SOUNDING_IDS, VOWEL_IDS

GROUPS = {"timbre": slice(0, 240), "melody": slice(240, 249), "loudness": slice(249, 253), "timing": slice(253, 257)}


def features(tokens, durations, mel, pitch, voiced, energy, frame_seconds):
    """One utterance -> 257 numbers. ``mel`` [T, 80] log-mel, tracks [T]; pauses are left out of the spectra."""
    tokens, durations = np.asarray(tokens), np.asarray(durations)
    phone = np.array([int(t) in SOUNDING_IDS for t in tokens])
    vowel = np.array([int(t) in VOWEL_IDS for t in tokens])
    spoken, in_vowel = np.repeat(phone, durations), np.repeat(vowel, durations)
    if spoken.sum() < 10 or in_vowel.sum() < 5:
        return None
    level = mel[spoken].mean()                                   # overall level goes to the loudness group
    shape = mel - mel.mean(1, keepdims=True)                     # spectral shape of each frame, level removed
    other = spoken & ~in_vowel
    timbre = np.concatenate((shape[in_vowel].mean(0), shape[in_vowel].std(0), shape[other].mean(0) if other.sum() > 2 else np.zeros(mel.shape[1])))
    sung = voiced & spoken
    if sung.sum() < 5:
        return None
    p = pitch[sung] * 12 / math.log(2)
    steps = np.diff(p) if len(p) > 1 else np.zeros(1)
    half = len(p) // 2
    melody = np.array([p.mean(), p.std(), np.percentile(p, 5), np.percentile(p, 95), np.abs(steps).mean(), steps.std(),
                       p[half:].mean() - p[:half].mean(), p[-max(3, len(p) // 8):].mean() - p.mean(), sung.sum() / spoken.sum()])
    e = energy[spoken]
    loudness = np.array([level, e.mean(), e.std(), np.percentile(e, 95) - np.percentile(e, 5)])
    d = durations[phone] * frame_seconds * 1000
    pauses = durations[~phone].sum() / max(durations.sum(), 1)
    timing = np.array([d.mean(), d.std(), durations[vowel].mean() / max(durations[phone & ~vowel].mean(), 1e-3), pauses])
    return np.concatenate((timbre, melody, loudness, timing)).astype(np.float64)


def fit(x, y, classes, steps=400, decay=1e-2, seed=0):
    """Multinomial logistic regression (full batch, Adam). Returns a function x -> class scores."""
    torch.manual_seed(seed)
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y)
    layer = torch.nn.Linear(x.shape[1], classes)
    torch.nn.init.zeros_(layer.weight)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.05, weight_decay=decay)
    for _ in range(steps):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(layer(x), y).backward()
        optimizer.step()
    return lambda z: layer(torch.tensor(z, dtype=torch.float32)).detach().numpy()


def relative(x, reference):
    """Features against the untagged utterances of the same source: zero mean and unit spread there."""
    return (x - reference.mean(0)) / (reference.std(0) + 1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--styles", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--voice")
    p.add_argument("--texts", type=int, default=30, help="held-out texts spoken under every tag")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--strength", type=float, default=1.0, help="tag strength at synthesis (1: as trained)")
    p.add_argument("--groups", action="store_true", help="also report every feature family alone")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    names = json.loads(args.styles.read_text(encoding="utf-8"))
    meta = json.loads((args.annotations / "annotations.json").read_text())
    root = Path(meta["acoustic_root"])
    from liltts.config import data_config
    c = data_config(args.annotations.parent / "config.json")
    frame = c.frame_shift_samples / c.sampling_rate_hz
    tags = ["none"] + list(c.style_names)

    def recorded(split):
        xs, ys, rows = [], [], []
        for line in (args.annotations / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            if args.voice and row["speaker"] != args.voice:
                continue
            stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
            prosody = stored["prosody"].numpy()
            f = features(row["tokens"], row["durations"], stored["mel"].numpy(), prosody[:, 0], prosody[:, 1] > 0.5,
                         (prosody[:, 2] - c.energy_offset) / c.energy_divisor, frame)
            if f is not None:
                xs.append(f); ys.append(tags.index(names.get(row["id"], "none"))); rows.append(row)
        return np.array(xs), np.array(ys), rows
    x, y, _ = recorded("train")
    raw, spread = x, x[y == 0].std(0) + 1e-6                     # kept in the recordings' own units for the shares below
    x = relative(x, x[y == 0])
    result = {"tags": tags, "recordings": len(y), "chance": round(1 / len(tags), 3)}

    def cross_validated(columns):
        order = np.random.RandomState(0).permutation(len(y))
        hits, confusion = 0, np.zeros((len(tags), len(tags)), dtype=int)
        for fold in range(5):
            test = order[fold::5]
            train = np.setdiff1d(order, test)
            guess = fit(x[train][:, columns], y[train], len(tags))(x[test][:, columns]).argmax(1)
            hits += int((guess == y[test]).sum())
            for a, b in zip(y[test], guess):
                confusion[a, b] += 1
        return hits / len(y), confusion
    accuracy, confusion = cross_validated(slice(None))
    result["recordings_accuracy"] = round(accuracy, 3)
    result["recordings_per_tag"] = {t: round(float(confusion[i, i]) / max(int(confusion[i].sum()), 1), 2) for i, t in enumerate(tags)}
    result["recordings_confusion"] = confusion.tolist()
    print(f"recordings: the tag is named right for {accuracy:.0%} of unseen recordings (chance {1 / len(tags):.0%})")
    print("  per tag:", result["recordings_per_tag"])
    if args.groups:
        result["recordings_accuracy_by_group"] = {}
        for name, columns in GROUPS.items():
            result["recordings_accuracy_by_group"][name] = round(cross_validated(columns)[0], 3)
        without = np.r_[0:240, 253:257]
        result["recordings_accuracy_by_group"]["all but melody and loudness"] = round(cross_validated(without)[0], 3)
        print("  one family of features alone:", result["recordings_accuracy_by_group"])

    if args.checkpoint:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from liltts.checkpoint import load_checkpoint
        from liltts.features import analyse
        from liltts.text import phonemize
        model = load_checkpoint(args.checkpoint, "cpu")              # refuses a checkpoint of another text front end
        classifier = fit(x, y, len(tags))
        speaker = torch.tensor([model.config.voice_names.index(args.voice)])
        texts = []
        for split in ("validation", "test"):
            texts += [json.loads(l)["text"] for l in (args.annotations / f"{split}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
        texts = texts[:args.texts]
        xs, wanted = [], []
        for text in texts:
            phones = phonemize(text, auto_stress=False)
            tokens, stress, n = torch.tensor([phones.ids]), torch.tensor([phones.stress]), torch.tensor([len(phones.ids)])
            for index in range(len(tags)):
                wave, samples, details = model(tokens, stress, n, speaker, style=torch.tensor([index]), style_strength=args.strength)
                wave = wave[0, :int(samples[0])].numpy()
                peak = float(np.abs(wave).max())
                _, mel, prosody = analyse(wave / max(peak, 1.0), c)  # the same analysis as for the recordings
                frames = mel.shape[0]
                durations = details.frame_counts[0].numpy()
                if durations.sum() != frames:
                    continue
                f = features(phones.ids, durations, mel, prosody[:, 0], prosody[:, 1] > 0.5,
                             (prosody[:, 2] - c.energy_offset) / c.energy_divisor, frame)
                if f is not None:
                    xs.append(f); wanted.append(index)
        xs, wanted = np.array(xs), np.array(wanted)
        # How much of the change the recordings show does the model make? Both shifts are taken against the untagged
        # speech of their own source and expressed in the spread of the untagged RECORDINGS, so a small but consistent
        # shift counts as small. 1: the whole recorded change, 0: none of it (or an unrelated one).
        share = {}
        for name, columns in GROUPS.items():
            want = np.array([(raw[y == i].mean(0) - raw[y == 0].mean(0))[columns] / spread[columns] for i in range(1, len(tags))])
            got = np.array([(xs[wanted == i].mean(0) - xs[wanted == 0].mean(0))[columns] / spread[columns] for i in range(1, len(tags))])
            share[name] = {"all": round(float((want * got).sum() / (want * want).sum()), 2),
                           **{t: round(float((w * g).sum() / (w * w).sum()), 2) for t, w, g in zip(tags[1:], want, got)}}
        xs = relative(xs, xs[wanted == 0])
        guess = classifier(xs).argmax(1)
        confusion = np.zeros((len(tags), len(tags)), dtype=int)
        for a, b in zip(wanted, guess):
            confusion[a, b] += 1
        step = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("step")
        result.update(share_of_recorded_change=share, step=step, strength=args.strength, model_clips=len(wanted), model_accuracy=round(float((guess == wanted).mean()), 3),
                      model_per_tag={t: round(float(confusion[i, i]) / max(int(confusion[i].sum()), 1), 2) for i, t in enumerate(tags)},
                      model_confusion=confusion.tolist())
        print(f"step {step}, strength {args.strength}: the tag of the model's speech is named right for {result['model_accuracy']:.0%} of {len(wanted)} clips "
              f"(the same {len(texts)} texts under every tag)")
        print("  per tag:", result["model_per_tag"])
        print("  share of the recorded change the model makes:", {name: v["all"] for name, v in share.items()})
        print("  timbre share per tag:", {t: v for t, v in share["timbre"].items() if t != "all"})
    (args.output / "classifier.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
