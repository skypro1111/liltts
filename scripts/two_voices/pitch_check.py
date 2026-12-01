"""Where the pitch error of arm V comes from: per-frame heard minus asked pitch, from wavs named <row id>_<arm>.wav
(arms V, B, G) of the held-out rows, and from the test clips of the joint fine-tune.

    python scripts/two_voices/pitch_check.py <attached inference.pt> <data> <OUT/free> <OUT/generator> [device]
"""
import json, sys
from pathlib import Path
import numpy as np, torch, soundfile as sf
from liltts.batching import assemble
from liltts.checkpoint import load_checkpoint
from liltts.dataset import SpeechDataset
from liltts.features import analyse
from liltts.network import conditioning
checkpoint, data_dir, free, gen = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
device = sys.argv[5] if len(sys.argv) > 5 else "cuda"
model = load_checkpoint(checkpoint, device); c = model.config      # refuses a checkpoint of another text front end
ST = 12 / np.log(2)
diffs = {a: [] for a in "VBG"}; heard_hz = {a: [] for a in "VBG"}; asked_hz = []
with torch.no_grad():
    for part in ("validation", "test"):
        data = SpeechDataset(data_dir / "annotations" / f"{part}.jsonl", c, force_vowel_voicing=True, keep_in_memory=False)
        for i, row in enumerate(data.rows):
            batch = assemble([data[i]], device)
            _, _, info = model(batch["symbol_ids"], batch["stress_ids"], batch["symbols_per_row"], batch["voice_ids"])
            asked = conditioning(info.prosody, 0.0)[1][0].float().cpu().numpy()
            for arm in "VBG":
                wave, _ = sf.read(free / f"{row['id']}_{arm}.wav")
                heard = analyse(wave.astype(np.float32), c)[2]
                n = min(len(heard), len(asked)); h, a = heard[:n], asked[:n]
                both = (h[:, 1] > 0.5) & (a[:, 1] > 0.5)
                diffs[arm].append((h[both, 0] - a[both, 0]) * ST); heard_hz[arm].append(h[both, 0])
                if arm == "V": asked_hz.append(a[both, 0])
print("pitch column, asked: median", float(np.median(np.concatenate(asked_hz))), "(units of the model's pitch feature)")
for arm in "VBG":
    d = np.concatenate(diffs[arm])
    print(arm, f"frames {len(d)}  signed mean {d.mean():+.3f} st  median {np.median(d):+.3f}  mean abs {np.abs(d).mean():.3f}  median abs {np.median(np.abs(d)):.3f}  "
          f"|d|>5 st {100 * (np.abs(d) > 5).mean():.2f}%  |d|>2 st {100 * (np.abs(d) > 2).mean():.2f}%  after removing the row's own median shift: mean abs "
          f"{np.mean([np.abs(x - np.median(x)).mean() for x in diffs[arm]]):.3f}")
    print("   per-row median shift:", " ".join(f"{np.median(x):+.2f}" for x in diffs[arm]))
print("test clip of the fine-tune (same text, same commanded pitch): median heard pitch over voiced frames, in semitones relative to step 5000")
base = None
for folder in sorted(gen.glob("clips-*")):
    wave, _ = sf.read(folder / "none.wav")
    p = analyse(wave.astype(np.float32), c)[2]; v = p[:, 1] > 0.5
    m = float(np.median(p[v, 0])); base = m if base is None else base
    print("  ", folder.name, f"voiced {int(v.sum())}  median {(m - base) * ST:+.3f} st")
