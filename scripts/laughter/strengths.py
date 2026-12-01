"""Tag strengths for the rows cut from laughing recordings: the strength of their recording (measuring them anew
would rank a row of laughter alone far above every whole sentence and push the sentences below 1).
    python scripts/laughter/strengths.py <data with the old strengths> <data with the cut rows>"""
import json, sys
from pathlib import Path
old, new = Path(sys.argv[1]), Path(sys.argv[2])
strengths = json.loads((old / "strengths.json").read_text())
added = 0
for line in (new / "annotations" / "train.jsonl").read_text(encoding="utf-8").split("\n"):
    if line.strip():
        key = json.loads(line)["id"]
        for mark in ("_end", "_only"):
            if mark in key and key.split(mark)[0] in strengths:
                strengths[key] = strengths[key.split(mark)[0]]; added += 1
(new / "strengths.json").write_text(json.dumps(strengths), encoding="utf-8")
print(len(strengths), "strengths,", added, "of them for cut rows")
