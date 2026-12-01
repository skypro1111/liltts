"""A data folder with the recordings of some voices only, for training a generator on them.

    python scripts/select_voice.py data/annotations data/mark --voices Mark

<source> is a folder of `liltts annotate` (train.jsonl, validation.jsonl, test.jsonl, annotations.json), or a data
folder that has such a folder as annotations/. <output>/annotations/ gets the rows of the named voices and the same
annotations.json; the feature files stay where they are. Tags, focus words and strengths are not copied: this is for
voices of a model without them.
"""
import argparse, json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--voices", nargs="+", required=True)
    args = parser.parse_args()
    source = args.source / "annotations" if (args.source / "annotations" / "annotations.json").exists() else args.source
    metadata = json.loads((source / "annotations.json").read_text())
    metadata["acoustic_root"] = str(Path(metadata["acoustic_root"]).resolve())
    target = args.output / "annotations"
    target.mkdir(parents=True, exist_ok=True)
    (target / "annotations.json").write_text(json.dumps(metadata))
    for part in ("train", "validation", "test"):
        lines = [line for line in (source / f"{part}.jsonl").read_text(encoding="utf-8").split("\n")
                 if line.strip() and json.loads(line)["speaker"] in args.voices]
        if not lines:
            raise SystemExit(f"no rows of {args.voices} in {part}")
        (target / f"{part}.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        hours = sum(int(json.loads(line)["frames"]) for line in lines) * 256 / 24000 / 3600
        print(f"{part}: {len(lines)} rows, {hours:.2f} h")


if __name__ == "__main__":
    main()
