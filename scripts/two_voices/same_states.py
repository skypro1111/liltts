"""Do the kept voices give the same acoustic states after the other voices left the model?

    python scripts/two_voices/same_states.py <model with all voices> <model with the kept voices> <data> [--rows 24]

The states of held-out lines are computed with both models, line by line; they must be equal to the bit.
"""
import argparse, sys
from pathlib import Path
import torch
sys.path.insert(0, "scripts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("full", type=Path); parser.add_argument("kept", type=Path); parser.add_argument("data", type=Path)
    parser.add_argument("--rows", type=int, default=24); parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from liltts.batching import assemble
    from liltts.checkpoint import load_checkpoint
    from liltts.dataset import SpeechDataset
    from train_mel_head import states
    there = lambda name: args.data / name if (args.data / name).exists() else None
    results = []
    for path in (args.full, args.kept):
        model = load_checkpoint(path, args.device)
        data = SpeechDataset(args.data / "annotations" / "validation.jsonl", model.config, keep_in_memory=False, force_vowel_voicing=True,
                             style_file=there("styles.json"), focus_file=there("focus.json"), strength_file=there("strengths.json"))
        step = max(1, len(data) // args.rows)
        with torch.no_grad():
            results.append([(data.rows[i]["id"], states(model, assemble([data[i]], args.device))[0].float().cpu())
                            for i in range(0, len(data), step)])
    different = [a[0] for a, b in zip(*results) if a[0] != b[0] or not torch.equal(a[1], b[1])]
    voices = sorted({i.split("@")[-1] for i, _ in results[0]})
    print(f"held-out lines compared: {len(results[0])} (voices {voices}); with different states: {len(different)}")
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
