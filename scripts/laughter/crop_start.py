"""Give the [laughing] tag recordings that start with a word.

Nearly every laughing recording starts with a breath or a laugh (314 of 339 after scripts/laughter/unwritten_rows.py wrote them
out), so the model never saw the tag with a sentence that starts with a word, and asked for one it waits: 0.57 s of
near silence in front of the first word. Here every second recording that starts with laughter loses that laughter:
its frames are cut from the features (a new feature file beside the old ones) and its first item from the text.
Recordings that start with a word keep at most LEAD frames in front of it. The other half still starts with laughter.

    python scripts/laughter/crop_start.py <data dir> <out data dir>
"""
import hashlib, json, os, re, shutil, sys
from pathlib import Path
import torch
from liltts.config import data_config
from liltts.text import phonemize

source, target = Path(sys.argv[1]), Path(sys.argv[2])
names = json.loads((source / "styles.json").read_text())
c = data_config(source / "config.json")
root = Path(json.loads((source / "annotations" / "annotations.json").read_text())["acoustic_root"])
LEAD = 2
LAUGH = re.compile(r"(ха|х)(-(ха|х))*")
notes = target / "annotations"
notes.mkdir(parents=True, exist_ok=True)
for name in ("config.json", "styles.json"):
    (target / name).write_bytes((source / name).read_bytes())
shutil.copy(source / "annotations" / "annotations.json", notes / "annotations.json")
CROP = os.environ.get("CROP_DIR", "laughing-start")      # another folder for another annotation of the same recordings
(root / CROP).mkdir(exist_ok=True)
report = {"laughter cut from the start": 0, "kept its laughter at the start": 0, "silence cut from the start": 0, "as it was": 0, "could not": {}, "frames cut": 0}


def cut(row, tokens, stress, symbols, durations, text, frames_cut):
    stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
    t = row["frames"]
    new = {key: (value[frames_cut:] if getattr(value, "shape", (0,))[:1] == (t,) else value[frames_cut * c.frame_shift_samples:] if getattr(value, "shape", (0,)) == (t * c.frame_shift_samples,) else value)
           for key, value in stored.items()}
    path = f"{CROP}/{Path(row['path']).name}"
    torch.save({key: (value.clone() if hasattr(value, "clone") else value) for key, value in new.items()}, root / path)
    assert sum(durations) == t - frames_cut == new["mel"].shape[0] == new["prosody"].shape[0] and new["wave"].shape[0] == sum(durations) * c.frame_shift_samples
    out = {**row, "text": text, "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(), "path": path, "frames": t - frames_cut,
           "tokens": tokens, "stress": stress, "durations": durations}
    if "symbols" in out:
        out["symbols"] = symbols
    report["frames cut"] += frames_cut
    return out


for split in ("train", "validation", "test"):
    path = source / "annotations" / f"{split}.jsonl"
    if not path.exists():
        continue
    out = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if names.get(row["id"]) == "laughing":
            items = row["text"].split()
            tokens, durations = row["tokens"], row["durations"]
            if LAUGH.fullmatch(items[0]) and len(items) > 1:
                if int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % 2:
                    report["kept its laughter at the start"] += 1
                else:
                    text = " ".join(items[1:])
                    result = phonemize(text, auto_stress=False)
                    k = len(tokens) - (len(result.ids) - 1)                 # the old tokens in front of the first word
                    if k < 2 or list(result.ids[1:]) != tokens[k:] or list(result.stress[1:]) != row["stress"][k:]:
                        report["could not"][row["id"]] = "the text without its first item does not give the rest of the tokens"
                    else:
                        lead = sum(durations[:k])
                        keep = min(LEAD, lead)
                        row = cut(row, list(result.ids), list(result.stress), list(result.symbols), [keep] + durations[k:], text, lead - keep)
                        report["laughter cut from the start"] += 1
            elif durations[0] > LEAD:
                row = cut(row, tokens, row["stress"], row.get("symbols"), [LEAD] + durations[1:], row["text"], durations[0] - LEAD)
                report["silence cut from the start"] += 1
            else:
                report["as it was"] += 1
        out.append(json.dumps(row, ensure_ascii=False))
    (notes / path.name).write_text("\n".join(out) + "\n", encoding="utf-8")
(target / "laugh-crop.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: (v if not isinstance(v, dict) else len(v)) for k, v in report.items()}, "| seconds cut:", round(report["frames cut"] * c.frame_shift_samples / c.sampling_rate_hz))
