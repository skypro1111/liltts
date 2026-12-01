"""Manifests for the recordings with laughter written in their text (data/laugh-written) -> prepare / annotate.

    python scripts/laughter/written_manifest.py <service output dir> <texts.tsv> <output of count_bursts.py> <main data dir> <out data dir>

Keeps a clip when the service spoke every word (word count), at a usual rate, and when the loudness bursts inside
the written laughter are as many as its written syllables (scripts/laughter/count_bursts.py): only then does every "ха" of
the text have a burst of its own. Configuration, voice and tag list are those of the main data."""
import csv, hashlib, json, sys
from pathlib import Path

audio, texts, look, base, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
with open(texts, encoding="utf-8", newline="") as table:
    stressed = {r[0]: r[3] for r in csv.reader(table, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 4 and r[0] != "id"}
counted = {}
for line in open(look, encoding="utf-8"):
    part = line.split()
    if len(part) > 3 and part[0].startswith("laughw_") and part[1].isdigit():
        counted.setdefault(part[0], []).append((int(part[1]), int(part[2])))
voice = json.loads((base / "manifests" / "train.jsonl").read_text(encoding="utf-8").split("\n", 1)[0])["voice_id"]   # the voice of the main data
kept, dropped = [], {}
for line in (audio / "manifest.jsonl").read_text(encoding="utf-8").split("\n"):
    if not line.strip():
        continue
    row = json.loads(line)
    seconds, letters = row.get("seconds"), sum(ch.isalpha() for ch in row["text"])
    reason = ("no stressed text" if row["id"] not in stressed else
              "word count" if row.get("words") is not None and row["words"] != row["words_in_text"] else
              "rate" if not 3.5 <= letters / seconds <= 24 else
              "no time for the laughter" if row["id"] not in counted else
              "bursts differ from the written syllables" if any(a != b for a, b in counted[row["id"]]) else None)
    if reason:
        dropped[reason] = dropped.get(reason, 0) + 1
        continue
    kept.append({"id": row["id"], "text": stressed[row["id"]], "voice_id": voice, "audio": str((audio / row["audio_file"]).resolve()),
                 "seconds": seconds, "style": "laughing"})
kept.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
splits = {"validation": kept[:6], "test": kept[6:10], "train": sorted(kept[10:], key=lambda r: r["id"])}
(out / "manifests").mkdir(parents=True, exist_ok=True)
for name, rows in splits.items():
    with open(out / "manifests" / f"{name}.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps({**row, "split": name}, ensure_ascii=False) + "\n")
(out / "config.json").write_bytes((base / "config.json").read_bytes())
(out / "styles.json").write_text(json.dumps({r["id"]: "laughing" for r in kept}, ensure_ascii=False, indent=0), encoding="utf-8")
print({name: len(rows) for name, rows in splits.items()}, "hours", round(sum(r["seconds"] for r in kept) / 3600, 3), "dropped", dropped)
