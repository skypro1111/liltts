"""The focus word of every sentence, read off the recordings -> JSON for ``liltts train --focus``.

    python scripts/build_focus_labels.py --annotations data/emotion/annotations --output data/emotion/focus.json

The focus word of a sentence is the word whose stressed vowel is highest in the recording (mean pitch over the
vowel's voiced frames; an unstressed word is judged by its highest vowel). A sentence needs two words with a
measurable vowel, otherwise it gets no focus word. Output: {utterance id: [[first token, stop token], ...]}.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from liltts.text import VOWEL_IDS, sentence_words


def focus_words(tokens, stress, durations, pitch, voiced):
    ends, total = [], 0
    for d in durations:
        total += d
        ends.append(total)
    spans = []
    for words in sentence_words(tokens):
        heights = []
        for a, b in words:
            best = None
            for i in range(a, b):
                if tokens[i] not in VOWEL_IDS:
                    continue
                start, stop = ends[i] - durations[i], ends[i]
                sung = voiced[start:stop]
                if int(sung.sum()) < 2:
                    continue
                value = float(pitch[start:stop][sung].mean())
                if stress[i]:
                    best = value
                    break
                best = value if best is None else max(best, value)
            heights.append(best)
        known = [(h, i) for i, h in enumerate(heights) if h is not None]
        if len(known) >= 2:
            spans.append(list(words[max(known)[1]]))
    return spans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = Path(json.loads((args.annotations / "annotations.json").read_text())["acoustic_root"])
    labels, count = {}, Counter()
    for split in ("train", "validation", "test"):
        path = args.annotations / f"{split}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            prosody = torch.load(root / row["path"], map_location="cpu", weights_only=True)["prosody"]
            spans = focus_words(row["tokens"], row["stress"], row["durations"], prosody[:, 0], prosody[:, 1] > 0.5)
            labels[row["id"]] = spans
            count["utterances"] += 1
            count["sentences"] += len(sentence_words(row["tokens"]))
            count["with a focus word"] += len(spans)
    args.output.write_text(json.dumps(labels), encoding="utf-8")
    print(dict(count))


if __name__ == "__main__":
    main()
