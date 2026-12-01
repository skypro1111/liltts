"""One data folder from the data of several tagged voices.

    python scripts/merge_voices.py <out> <data of voice 1> <data of voice 2> ... [--own-tags]

Each input is a folder of scripts/build_emotion_data.sh built with the same VOICES, TAG_ORDER and SPLIT_BY_TABLE=1, so
the configurations are equal and every voice holds out the same texts. The voices read the same tables, so their
recordings have the same ids: in the output an id gets its voice after "@" (laughw_0002@Boyd; the id still starts as it
did, which --oversample relies on). The feature files stay where they are.

--own-tags gives every voice after the first its own tags: "angry" of Boyd becomes "angry@Boyd", a row of its own in
the model's tag tables, listed after the tags of the first voice (whose names and numbers stay as they were). A tag
spoken without voice stays so under its new name. ``liltts speak`` reads "angry" for Boyd as "angry@Boyd" when the model
has it.

Refused: a line that is held out for one voice and trained on for another, and a text that lies in two parts.
"""
import argparse, hashlib, json, os
from collections import Counter
from pathlib import Path

from liltts.config import data_config

PARTS = ("train", "validation", "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path); parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--own-tags", action="store_true")
    args = parser.parse_args()
    configs = [json.loads((folder / "config.json").read_text()) for folder in args.inputs]
    if any(c != configs[0] for c in configs):
        raise SystemExit("the configurations differ: build every voice with the same VOICES and TAG_ORDER")
    c = data_config(args.inputs[0] / "config.json")              # refuses unknown keys; keys a file leaves out have their defaults
    notes = [json.loads((folder / "annotations" / "annotations.json").read_text()) for folder in args.inputs]
    if not all(n.get("complete") for n in notes):
        raise SystemExit("an annotation run is incomplete")
    roots = [Path(n["acoustic_root"]).resolve() for n in notes]
    root = Path(os.path.commonpath(roots))
    rows = {part: [] for part in PARTS}
    voices, home, text_home, renamed = [], {}, {}, []
    for folder, note, features in zip(args.inputs, notes, roots):
        mine = {part: [json.loads(line) for line in (folder / "annotations" / f"{part}.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
                for part in PARTS}
        speakers = {r["speaker"] for part in PARTS for r in mine[part]}
        if len(speakers) != 1 or speakers & set(voices):
            raise SystemExit(f"{folder}: expected the recordings of one voice not seen yet, found {sorted(speakers)}")
        voice = speakers.pop(); voices.append(voice)
        prefix = features.relative_to(root)
        for part in PARTS:
            for r in mine[part]:
                if home.setdefault(r["id"], part) != part:
                    raise SystemExit(f"{r['id']} is in {home[r['id']]} for one voice and in {part} for {voice}")
                if text_home.setdefault(r["text_hash"], part) != part:
                    raise SystemExit(f"the text of {r['id']} ({voice}) is in {text_home[r['text_hash']]} and in {part}")
                rows[part].append({**r, "id": f"{r['id']}@{voice}", "path": str(prefix / r["path"]), "split": part})
        renamed.append((folder, voice))
    fingerprint = hashlib.sha256(json.dumps(sorted((v, n["fingerprint"]) for v, n in zip(voices, notes))).encode()).hexdigest()
    target = args.output / "annotations"
    target.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        (target / f"{part}.jsonl").write_text("".join(json.dumps({**r, "annotation": fingerprint}, ensure_ascii=False) + "\n" for r in rows[part]),
                                             encoding="utf-8")
    (target / "annotations.json").write_text(json.dumps({
        "identity": {"merged": [{"voice": v, "fingerprint": n["fingerprint"], "identity": n["identity"]} for v, n in zip(voices, notes)]},
        "fingerprint": fingerprint, "complete": True, "acoustic_root": str(root)}, ensure_ascii=False, indent=1))
    config = dict(configs[0])
    own = voices[1:] if args.own_tags else []
    if own:
        config["style_names"] = list(config["style_names"]) + [f"{tag}@{voice}" for voice in own for tag in configs[0]["style_names"]]
        if config.get("voiceless_style_names"):
            config["voiceless_style_names"] = list(config["voiceless_style_names"]) + [f"{tag}@{voice}" for voice in own for tag in configs[0]["voiceless_style_names"]]
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    ids = {r["id"] for part in PARTS for r in rows[part]}
    for name in ("styles.json", "focus.json", "strengths.json"):
        merged = {}
        for folder, voice in renamed:
            if (folder / name).exists():
                renamed_tag = name == "styles.json" and voice in own
                merged.update({f"{key}@{voice}": f"{value}@{voice}" if renamed_tag else value
                               for key, value in json.loads((folder / name).read_text()).items() if f"{key}@{voice}" in ids})
        if merged:
            (args.output / name).write_text(json.dumps(merged, ensure_ascii=False, indent=0), encoding="utf-8")
    seconds = c.frame_shift_samples / c.sampling_rate_hz
    for part in PARTS:
        count = Counter(r["speaker"] for r in rows[part])
        hours = {v: round(sum(r["frames"] for r in rows[part] if r["speaker"] == v) * seconds / 3600, 2) for v in voices}
        print(f"{part}: {len(rows[part])} rows", {v: (count[v], hours[v]) for v in voices})
    print("voices of the configuration:", config["voice_names"], "| tags:", len(config.get("style_names", ())), "| features under", root)


if __name__ == "__main__":
    main()
