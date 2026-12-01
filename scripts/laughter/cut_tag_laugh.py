"""Cut the tag's own laugh from the start of the recordings with written laughter.

The lines were sent to the service as "[laughing] text", and it voices the tag: a breath, a burst of laughter and a
breath again, about 0.8 s in front of the first word. scripts/laughter/crop_start.py cut that from the older laughing recordings;
the recordings with written laughter (laughw_*) came later and kept it, labelled as the silence a line starts with
(<bos>). Drawn six times as often (stage 12a) they taught the model a long start under the laughing tag.

Here every such recording that starts with a word keeps LEAD frames in front of it (the rule of scripts/laughter/crop_start.py):
its features are cut (a new file beside the old ones) and its <bos> shortened. Where the aligner put the tag's laugh
into the first word instead (the word starts more than EARLY frames before the service's own time for it) the frames
of that word cannot be trusted, and the recording is left out. Recordings that start with their written laughter are
left as they are. Everything else of the data folder is copied.

    python scripts/laughter/cut_tag_laugh.py <source data dir> <target data dir or -> <service output dir>     (-: report only)
"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np, torch
from liltts.config import data_config
from liltts.text import SOUNDING_IDS, SYMBOL_ID

source = Path(sys.argv[1])
target = Path(sys.argv[2]) if sys.argv[2] != "-" else None
written = Path(sys.argv[3])
c = data_config(source / "config.json")
root = Path(json.loads((source / "annotations" / "annotations.json").read_text())["acoustic_root"])
BOS, X = SYMBOL_ID["<bos>"], SYMBOL_ID["x"]
LEAD, EARLY, FOLDER = 2, 12, "laughw-lead" + os.environ.get("FEATURE_SUFFIX", "")
SEC, DB = c.frame_shift_samples / c.sampling_rate_hz, c.energy_divisor * 8.686
report = {"cut": 0, "left out: the tag's laugh is inside the first word": [], "starts with its laughter": 0, "of them with a long start": 0,
          "laughter alone": 0, "short already": 0, "frames cut": 0}
stats = {"cut s": [], "loudest cut": [], "kept loudest": [], "opens s": [], "opens loudest": [], "end s": [], "end loudest": []}
if target:
    (target / "annotations").mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "styles.json", "focus.json", "strengths.json"):
        shutil.copy(source / name, target / name)
    shutil.copy(source / "annotations" / "annotations.json", target / "annotations" / "annotations.json")
    (root / FOLDER).mkdir(exist_ok=True)

for split in ("train", "validation", "test"):
    out = []
    for line in (source / "annotations" / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row["id"].startswith("laughw_"):
            out.append(row); continue
        if row["id"].endswith("_only"):
            report["laughter alone"] += 1
            out.append(row); continue
        t, d = row["tokens"], row["durations"]
        assert t[0] == BOS
        stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
        energy = stored["prosody"][:, 2].numpy() * DB
        level = np.median(energy[np.repeat(np.array([x in SOUNDING_IDS for x in t]), d)])
        if d[-1]:
            stats["end s"].append(d[-1] * SEC); stats["end loudest"].append(energy[-d[-1]:].max() - level)
        first = next(i for i in range(1, len(t)) if t[i] in SOUNDING_IDS)
        if t[first] == X and (first + 1 == len(t) or t[first + 1] not in SOUNDING_IDS or (first + 2 < len(t) and t[first + 2] not in SOUNDING_IDS)):
            report["starts with its laughter"] += 1
            lead = sum(d[:first])
            stats["opens s"].append(lead * SEC)
            if lead > 8:
                report["of them with a long start"] += 1
                stats["opens loudest"].append(energy[:lead].max() - level)
            out.append(row); continue
        service = json.loads((written / "meta" / f"{row['id']}.json").read_text())["words"][0]["start"] / SEC
        if service - d[0] > EARLY:
            report["left out: the tag's laugh is inside the first word"].append(f"{row['id']} ({split}): word at frame {d[0]}, the service's at {service:.0f}")
            continue
        if d[0] <= LEAD:
            report["short already"] += 1
            out.append(row); continue
        n = d[0] - LEAD
        stats["cut s"].append(n * SEC); stats["loudest cut"].append(energy[:n].max() - level); stats["kept loudest"].append(energy[n:d[0]].max() - level)
        report["cut"] += 1; report["frames cut"] += n
        frames = row["frames"]
        path = f"{FOLDER}/{row['id']}.pt"
        new = {key: (value[n:] if getattr(value, "shape", (0,))[:1] == (frames,) else value[n * c.frame_shift_samples:] if getattr(value, "shape", (0,)) == (frames * c.frame_shift_samples,) else value)
               for key, value in stored.items()}
        durations = [LEAD] + d[1:]
        assert sum(durations) == frames - n == new["mel"].shape[0] == new["prosody"].shape[0] and new["wave"].shape[0] == sum(durations) * c.frame_shift_samples
        if target:
            torch.save({key: (value.clone() if hasattr(value, "clone") else value) for key, value in new.items()}, root / path)
        out.append({**row, "path": path, "frames": frames - n, "durations": durations})
    if target:
        (target / "annotations" / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out), encoding="utf-8")
mean = lambda key: float(np.mean(stats[key])) if stats[key] else float("nan")
report["what was cut"] = f"{mean('cut s'):.2f} s a recording; its loudest frame {mean('loudest cut'):+.1f} dB against the speech level; the frames kept: {mean('kept loudest'):+.1f} dB"
report["recordings that start with laughter"] = (f"start of {mean('opens s'):.2f} s (90% under {np.quantile(stats['opens s'], 0.9):.2f}); "
                                                 f"the long ones' loudest frame {mean('opens loudest'):+.1f} dB")
report["the end of the line (<eos>)"] = f"{mean('end s'):.2f} s (90% under {np.quantile(stats['end s'], 0.9):.2f}), loudest frame {mean('end loudest'):+.1f} dB"
report["seconds cut"] = round(report["frames cut"] * SEC, 1)
if target:
    (target / "laughw-lead.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
