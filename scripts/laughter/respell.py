"""Give the voiced laughs of the FIRST laughing recordings a spelling of their own: "хе" instead of "ха".

    python scripts/laughter/respell.py <data dir> <out data dir>

The first recordings laugh between the words by themselves, quietly (a voiced burst peaks 2 dB above the speech
level, spread 7 dB); the recordings with laughter written in their text laugh aloud (13 dB above, spread 3 dB). Under
one spelling a model fitted to both gives the middle of the two. Here the quiet chuckles become "хе" (rows whose id
starts with laughing_), and "ха" is left to the laughter that was really written."""
import hashlib, json, re, shutil, sys
from pathlib import Path
from liltts.text import SYMBOL_ID, phonemize

source, target = Path(sys.argv[1]), Path(sys.argv[2])
A, E = SYMBOL_ID["ɑ"], SYMBOL_ID["ɛ"]
LAUGH = re.compile(r"(ха|х)(-(ха|х))*")
(target / "annotations").mkdir(parents=True, exist_ok=True)
for name in ("config.json", "styles.json", "focus.json", "strengths.json"):
    (target / name).write_bytes((source / name).read_bytes())
shutil.copy(source / "annotations" / "annotations.json", target / "annotations" / "annotations.json")
changed = syllables = failed = 0
for split in ("train", "validation", "test"):
    out = []
    for line in (source / "annotations" / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"].startswith("laughing_"):
            items = row["text"].split()
            new = [item.replace("ха", "хе") if LAUGH.fullmatch(item) else item for item in items]
            if new != items:
                text = " ".join(new)
                result = phonemize(text, auto_stress=False)
                ids = list(result.ids)
                if len(ids) == len(row["tokens"]) and all(a == b or (a == E and b == A) for a, b in zip(ids, row["tokens"])):
                    syllables += sum(a != b for a, b in zip(ids, row["tokens"]))
                    row = {**row, "text": text, "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(), "tokens": ids, "stress": list(result.stress),
                           **({"symbols": list(result.symbols)} if "symbols" in row else {})}
                    changed += 1
                else:
                    failed += 1
        out.append(json.dumps(row, ensure_ascii=False))
    (target / "annotations" / f"{split}.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"{changed} recordings respelled, {syllables} syllables ха -> хе, {failed} could not be")
