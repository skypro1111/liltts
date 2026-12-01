"""Add the rows of the recordings with written laughter to a data folder of the main annotation run.

    python scripts/laughter/merge.py <main data> <rows folder of scripts/laughter/written_rows.py> <out data> [--whole]

With --whole the rows of laughter alone (ids ending in _only) are left out: tag strengths are measured on whole
recordings, and the cut rows then take the strength of their recording (scripts/laughter/strengths.py)."""
import json, shutil, sys
from pathlib import Path

main, rows, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
whole = "--whole" in sys.argv
(out / "annotations").mkdir(parents=True, exist_ok=True)
(out / "config.json").write_bytes((main / "config.json").read_bytes())
shutil.copy(main / "annotations" / "annotations.json", out / "annotations" / "annotations.json")
styles = json.loads((main / "styles.json").read_text())
count = {}
for split in ("train", "validation", "test"):
    lines = [l for l in (main / "annotations" / f"{split}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    added = [l for l in (rows / f"{split}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip() and not (whole and json.loads(l)["id"].endswith("_only"))]
    for line in added:
        styles[json.loads(line)["id"]] = "laughing"
    (out / "annotations" / f"{split}.jsonl").write_text("\n".join(lines + added) + "\n", encoding="utf-8")
    count[split] = (len(lines), len(added))
(out / "styles.json").write_text(json.dumps(styles, ensure_ascii=False, indent=0), encoding="utf-8")
print("rows (old, added):", count)
