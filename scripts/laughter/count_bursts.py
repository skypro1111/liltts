"""Laughter written into the text given to the speech service: does the voice laugh it syllable by syllable?

    python scripts/laughter/count_bursts.py <service output dir> [id prefix] [limit] > bursts.txt

Per clip: the written syllables, the loudness bursts found inside the time the service gives to the written laughter
(the rule of scripts/laughter/unwritten_rows.py: peaks of the smoothed loudness at least 3 dB above the dip before them and 8 frames
apart), how many of them have voice, how deep they pulse, and how long the voice sounds outside every word."""
import json, re, sys
from pathlib import Path
import numpy as np, soundfile as sf

root = Path(sys.argv[1])
HOP, WIN = 256, 1024
LAUGH = re.compile(r"^ха(-ха)*$", re.I)


def frames_of(wave):
    count = 1 + (len(wave) - WIN) // HOP
    index = np.arange(WIN)[None] + HOP * np.arange(count)[:, None]
    return wave[index] * np.hanning(WIN)[None]


def voiced_of(pieces, rate):
    spectrum = np.abs(np.fft.rfft(pieces, 2 * WIN)) ** 2
    auto = np.fft.irfft(spectrum)[:, :WIN]
    low, high = rate // 500, rate // 80
    return auto[:, low:high].max(1) / np.maximum(auto[:, 0], 1e-9) > 0.45


def peaks(e):
    kept = []
    for t in range(1, len(e) - 1):
        if not (e[t] >= e[t - 1] and e[t] > e[t + 1]):
            continue
        left = e[kept[-1]:t].min() if kept else e[:t + 1].min()
        if e[t] - left >= 3 and (not kept or t - kept[-1] >= 8):
            kept.append(t)
        elif kept and e[t] > e[kept[-1]] and t - kept[-1] < 8:
            kept[-1] = t
    return kept


tally = []
print(f"{'clip':9s} {'written':8s} {'bursts':6s} {'voiced':6s} {'seconds':7s} {'per syllable':12s} {'pulse dB':8s} {'peak vs speech':14s} {'voice outside words, s':22s} sent")
PREFIX, LIMIT = (sys.argv[2] if len(sys.argv) > 2 else ""), int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
for path in sorted((root / "meta").glob(PREFIX + "*.json"))[:LIMIT]:
    meta = json.loads(path.read_text())
    wave, rate = sf.read(root / meta["audio_file"], dtype="float32")
    pieces = frames_of(wave)
    energy = 20 * np.log10(np.sqrt((pieces ** 2).mean(1)) + 1e-6)
    smooth = np.convolve(energy, np.ones(3) / 3, mode="same")
    voiced = voiced_of(pieces, rate)
    at = lambda seconds: int(np.clip(round(seconds * rate / HOP - WIN / HOP / 2), 0, len(energy) - 1))
    word = np.zeros(len(energy), bool)
    spans = []
    for w in meta["words"]:
        a, b = at(w["start"]), at(w["end"]) + 1
        if LAUGH.match(w["text"]):
            spans.append((w["text"], a, b))
        else:
            word[a:b] = True
    level = np.median(energy[word]) if word.any() else np.median(energy)
    laugh = np.zeros(len(energy), bool)
    for _, a, b in spans:
        laugh[a:b] = True
    stray = float(((~word) & (~laugh) & voiced & (energy > level - 13)).sum() * HOP / rate)
    if not spans:
        print(f"{meta['id']:16s} no written laughter; voice outside words {stray:.2f} s of {len(wave) / rate:.1f} s | {meta['sent_text'][:70]}")
    for text, a, b in spans:
        written = text.count("а")
        found = peaks(smooth[a:b])
        sung = sum(bool(voiced[a + max(p - 2, 0):a + p + 3].mean() > 0.4) for p in found)
        edges = [0] + [found[i] + int(np.argmin(smooth[a + found[i]:a + found[i + 1]])) for i in range(len(found) - 1)] + [b - a]
        depth = [smooth[a + edges[i]:a + edges[i + 1]].max() - smooth[a + edges[i]:a + edges[i + 1]].min() for i in range(len(found))]
        tally.append((meta["id"], written, len(found), sung, (b - a) * HOP / rate / written, float(np.mean(depth)) if depth else 0.0, float(smooth[a:b].max() - level)))
        print(f"{meta['id']:9s} {written:^8d} {len(found):^6d} {sung:^6d} {(b - a) * HOP / rate:^7.2f} {(b - a) * HOP / rate / written:^12.2f} "
              f"{np.mean(depth) if depth else 0:^8.1f} {smooth[a:b].max() - level:^+14.1f} {stray:^22.2f} {meta['sent_text']}")

if tally:
    t = np.array([row[1:] for row in tally], float)
    off = {}
    for row in tally:
        off[row[2] - row[1]] = off.get(row[2] - row[1], 0) + 1
    print(f"SUMMARY: {len(tally)} written laughs; bursts equal to the written syllables in {int((t[:, 0] == t[:, 1]).sum())}, "
          f"and all of them voiced in {int(((t[:, 0] == t[:, 1]) & (t[:, 2] == t[:, 0])).sum())}; bursts minus written: {dict(sorted(off.items()))}; "
          f"seconds per syllable {t[:, 3].mean():.2f} (spread {t[:, 3].std():.2f}); pulse {t[:, 4].mean():.1f} dB; peak against speech {t[:, 5].mean():+.1f} dB (spread {t[:, 5].std():.1f})")
