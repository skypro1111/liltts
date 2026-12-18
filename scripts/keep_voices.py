"""A model with some of its voices only: the rows of the others are taken out of its two voice tables.

    python scripts/keep_voices.py runs/all/inference.pt runs/two/inference.pt --voices Siren Boyd

For a model that was grown from a base of other voices and trained on the new ones only. Nothing else changes, so the
kept voices sound exactly as before; the voices are numbered in the order given. The work is that of
``python -m liltts subset-voices`` (liltts.checkpoint.subset_voices), which writes the same file.
"""
import argparse
from pathlib import Path
import torch
from liltts.checkpoint import VOICE_TABLES, read_container, subset_voices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--voices", nargs="+", required=True)
    args = parser.parse_args()
    state = read_container(args.source)
    old = list(state["config"]["voice_names"])
    missing = [v for v in args.voices if v not in old]
    if missing or len(set(args.voices)) != len(args.voices):
        raise SystemExit(f"--voices must be distinct voices of {old}")
    tables = [name for name, tensor in state["model"].items() if tensor.ndim == 2 and tensor.shape[0] == len(old) and "voice_table" in name]
    required = {"text_stage.voice_table.weight", "frame_stage.voice_table.weight"}
    if not (required <= set(tables) <= set(VOICE_TABLES)):
        raise SystemExit(f"expected voice tables in {VOICE_TABLES}, found {tables}")
    state = subset_voices(state, args.voices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    print(f"{args.source} ({len(old)} voices: {old}) -> {args.output} ({list(args.voices)}); "
          f"{sum(t.numel() for t in state['model'].values()):,} parameters")


if __name__ == "__main__":
    main()
