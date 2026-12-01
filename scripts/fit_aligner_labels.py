"""Choose, for every inventory phone, the recogniser label that best matches it.

Aligns prepared clips with the current mapping, then averages the recogniser's
posterior over each phone's emission span and reports the labels with the
highest mean posterior. Iterate: put the suggestions into the label table of
``liltts.recogniser`` and run again until the mapping is stable.

    LILTTS_AUTO_STRESS=0 python scripts/fit_aligner_labels.py --features data/features --splits validation test
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from liltts import recogniser  # noqa: E402
from liltts.alignment import emission_spans  # noqa: E402
from liltts.config import data_config  # noqa: E402
from liltts.text import SOUNDING_IDS, SYMBOL_ID, phonemize  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("aligner_labels.json"))
    args = parser.parse_args()
    config = data_config(args.config)
    recognizer = recogniser.load(args.device)
    labels = {index: label for label, index in recognizer.vocabulary.items()}
    sums, counts, frames = defaultdict(lambda: 0.0), defaultdict(int), defaultdict(int)
    rows = [json.loads(line) for split in args.splits
            for line in (args.features / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    for count, row in enumerate(rows[:args.limit], 1):
        item = torch.load(args.features / row["path"], map_location="cpu", weights_only=True)
        phones = phonemize(row["text"], auto_stress=False)
        symbols = [s for s in phones.symbols if SYMBOL_ID[s] in SOUNDING_IDS]
        ids = [recognizer.vocabulary[recogniser.SYMBOL_LABEL[s]] for s in symbols]
        log_probs = recogniser.posteriors(recognizer, item["wave"].numpy(), config.sampling_rate_hz).numpy()
        try:
            spans = emission_spans(log_probs, ids, recognizer.blank)
        except ValueError:
            continue
        probs = np.exp(log_probs)
        probs[:, recognizer.blank] = 0
        for symbol, (first, last) in zip(symbols, spans):
            # the span of a phone: its emission frames plus the frames up to the next emission
            sums[symbol] = sums[symbol] + probs[first:last + 2].mean(0)
            counts[symbol] += 1
            frames[symbol] += last - first + 1
        if count % 200 == 0:
            print(f"{count}/{min(len(rows), args.limit)}", flush=True)
    report = {}
    for symbol in sorted(counts, key=lambda s: -counts[s]):
        mean = sums[symbol] / counts[symbol]
        best = np.argsort(-mean)[:4]
        current = recogniser.SYMBOL_LABEL[symbol]
        report[symbol] = {"count": counts[symbol], "current": current,
                          "current_p": round(float(mean[recognizer.vocabulary[current]]), 3),
                          "best": [(labels[int(i)], round(float(mean[i]), 3)) for i in best]}
        print(f"{symbol:6s} n={counts[symbol]:6d} current={current}:{report[symbol]['current_p']:.3f} best={report[symbol]['best']}")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
