"""Pitch and voicing of laughing recordings under the tracker setting that hears breathy laughter.

    python scripts/laughter/voice.py <data dir> <annotations folder name> <out dir>

pYIN draws every frame's threshold from a beta distribution; the default (2, 18) expects the deep troughs of a clean
voice and called 45% of the loud frames of written laughter voiced, (2, 10) calls 91%, while
voiceless consonants stay where they were (27% -> 30%). For every laughing recording of the annotation run this
writes <out dir>/<feature file name>: a tensor [frames, 2] of log(F0 / 200 Hz) (0 where voiceless) and voicing.
Other scripts use it INSIDE laughter only; everywhere else the features keep the default tracker's answer."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

data, notes, out = Path(sys.argv[1]), Path(sys.argv[1]) / sys.argv[2], Path(sys.argv[3])


def work(path):
    import librosa, torch
    from liltts.config import data_config
    c = data_config(data / "config.json")
    target = out / Path(path).name
    if target.exists():
        return 0
    stored = torch.load(path, map_location="cpu", weights_only=True)
    wave, frames = stored["wave"].numpy(), stored["prosody"].shape[0]
    f0, voiced, _ = librosa.pyin(wave, fmin=c.pitch_floor_hz, fmax=c.pitch_ceiling_hz, sr=c.sampling_rate_hz, frame_length=c.analysis_fft_size, hop_length=c.frame_shift_samples, center=True,
                                pad_mode="constant", resolution=c.pitch_tracker_resolution, n_thresholds=c.pitch_tracker_thresholds, beta_parameters=(2, 10))
    f0, voiced = f0[:frames], voiced[:frames]
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1) / 200.0), 0)
    torch.save(torch.from_numpy(np.stack((pitch, voiced.astype(np.float32)), -1).astype(np.float32)), target)
    return 1


if __name__ == "__main__":
    names = json.loads((data / "styles.json").read_text())
    root = Path(json.loads((notes / "annotations.json").read_text())["acoustic_root"])
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in ("train", "validation", "test"):
        file = notes / f"{split}.jsonl"
        for line in file.read_text(encoding="utf-8").split("\n") if file.exists() else ():
            if line.strip():
                row = json.loads(line)
                if names.get(row["id"]) == "laughing":
                    paths.append(str(root / row["path"]))
    with Pool(int(os.environ.get("WORKERS", 16))) as pool:
        done = sum(pool.map(work, paths))
    print(len(paths), "laughing recordings,", done, "tracked now ->", out)
