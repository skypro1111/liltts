"""Pack the segmented corpus into one int16 file on the fast disk for vocoder training (random crops from a
rotational disk would be the bottleneck).

    python scripts/vocoder_pack.py <corpus root> data/vocoder --held data/manifests/validation.jsonl data/manifests/test.jsonl

The corpus is the one scripts/build_uk_dataset.py reads: <root>/<source> lists the clips as "<voice>/<file>.wav|...".

Writes audio.int16 (all clips end to end), index.json (voices, held-out clip numbers) and index.npz with per clip:
offset, length (samples), voice number, peak (0..1), held (bool: a validation or test clip of the acoustic model)."""
import argparse, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path); parser.add_argument("output", type=Path)
parser.add_argument("--source", default="reader_ds_with_stress.txt"); parser.add_argument("--held", nargs="*", type=Path, default=[])
parser.add_argument("--rate", type=int, default=24000)
parser.add_argument("--every", type=int, default=1, help="For a quick trial: every N-th clip plus all held-out ones")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
held = {json.loads(line)["id"] for path in args.held for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
paths = [line.split("|", 1)[0] for line in (args.root / args.source).read_text(encoding="utf-8").splitlines() if line.strip()]
voices = sorted({Path(p).parent.name for p in paths})
named = lambda path: f"{Path(path).parent.name.replace(' ', '_')}_r2_{Path(path).stem.split('_')[-1]}"
paths = [path for number, path in enumerate(paths) if number % args.every == 0 or named(path) in held]


def load(path):
    try:
        wave, rate = sf.read(args.root / path, dtype="int16", always_2d=True)
    except Exception as error:
        return path, None, str(error)
    if rate != args.rate or len(wave) == 0:
        return path, None, f"rate {rate}, samples {len(wave)}"
    return path, wave[:, 0] if wave.shape[1] == 1 else wave.astype(np.int32).mean(1).astype(np.int16), None


rows, skipped, offset = [], [], 0
with open(args.output / "audio.int16.tmp", "wb") as sink, ThreadPoolExecutor(16) as pool:
    for number, (path, wave, problem) in enumerate(pool.map(load, paths), 1):
        if wave is None:
            skipped.append((path, problem)); continue
        voice = Path(path).parent.name
        name = f"{voice.replace(' ', '_')}_r2_{Path(path).stem.split('_')[-1]}"
        sink.write(wave.tobytes())
        rows.append((offset, len(wave), voices.index(voice), float(np.abs(wave.astype(np.int32)).max()) / 32768, name in held))
        offset += len(wave)
        if number % 10000 == 0:
            print(number, "clips", round(offset / args.rate / 3600, 1), "hours", flush=True)
(args.output / "audio.int16.tmp").rename(args.output / "audio.int16")
columns = list(zip(*rows))
np.savez(args.output / "index.npz", offset=np.array(columns[0], dtype=np.int64), length=np.array(columns[1], dtype=np.int64),
         voice=np.array(columns[2], dtype=np.int16), peak=np.array(columns[3], dtype=np.float32), held=np.array(columns[4], dtype=bool))
(args.output / "index.json").write_text(json.dumps({"voices": voices, "rate": args.rate, "samples": offset, "skipped": skipped[:200]}, ensure_ascii=False, indent=1), encoding="utf-8")
peak = np.array(columns[3])
print(json.dumps({"clips": len(rows), "hours": round(offset / args.rate / 3600, 2), "skipped": len(skipped), "held": int(sum(columns[4])), "voices": len(voices),
                  "peak_db_percentiles_1_10_50_90_99": [round(float(20 * np.log10(max(v, 1e-5))), 1) for v in np.percentile(peak, (1, 10, 50, 90, 99))]}))
print("done", flush=True)
