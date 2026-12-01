"""Write the wordless laughter of the [laughing] recordings into their text AND their frames, burst by burst.

The voice laughs between words and the text does not say so: the alignment stretched a neighbouring sound over
the laughter or left it in a pause. Here every laughter stretch is found in that alignment (loud frames of pause
tokens; the part of a word's first or last sound beyond 0.43 s), cut into its bursts (peaks of the smoothed energy)
and written at that place of the text as one syllable per burst, "ха" for a burst with voice and "х" for a breath,
joined by hyphens. The frames of each burst are then given to its own syllable directly: the aligner cannot do
that (asked to, it put "х" on a burst's first frames and left the rest in the pauses).

    QUIET=25 VOICE=<voice folder> python scripts/laughter/unwritten_rows.py <data dir> <out data dir>

With VOICE=<folder of scripts/laughter/voice.py> the voice of the bursts is taken from the tracker setting that hears
breathy laughter (the default one called a third of the loud voiced laughs voiceless, and they were written "х"), and
the frames given to laughter syllables get that pitch and voicing in a copy of the feature file (laughing-voice/
beside the old ones); every other frame keeps the default tracker's answer.

Writes <out data dir>/annotations (the same annotation run with the laughing rows rewritten: text, tokens, stress,
durations), copies config.json and styles.json, and laugh-rows.json with what was done. The feature files stay
where they are. Frames keep their order; every row is checked to cover its frames exactly.
"""
import hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np, torch
from liltts.config import data_config
from liltts.text import SOUNDING_IDS, SYMBOL_ID, phonemize

source, target = Path(sys.argv[1]), Path(sys.argv[2])
names = json.loads((source / "styles.json").read_text())
c = data_config(source / "config.json")
root = Path(json.loads((source / "annotations" / "annotations.json").read_text())["acoustic_root"])
FRAME = c.frame_shift_samples / c.sampling_rate_hz
# QUIET: a pause frame louder than the speech level minus this many dB is laughter. 13 finds the laughter itself;
# 25 also finds the quiet breaths around it (with 13 they stayed in the pauses, and the tag learned to breathe
# for 0.7 s in front of every sentence). Untagged recordings have 0.5% of such frames, the laughing ones 7.5%.
LONG, KEEP, QUIET, MIN_FRAMES, MAX_BURSTS = 40, 10, float(os.environ.get("QUIET", 13)), int(os.environ.get("MIN_FRAMES", 10)), 12
BOS, EOS, SP, X, A = (SYMBOL_ID[s] for s in ("<bos>", "<eos>", "<sp>", "x", "ɑ"))
VOICE = Path(os.environ["VOICE"]) if os.environ.get("VOICE") else None
VOICED = "laughing-voice" + os.environ.get("FEATURE_SUFFIX", "")      # folder of the feature copies, beside the old ones


def item_of_token(items, tokens):
    """For every token the index of the space-separated text item it comes from (-1 for the start mark), or None
    when the text does not give these tokens item by item."""
    owner, done = [-1], 1
    for index in range(len(items)):
        ids = phonemize(" ".join(items[:index + 1]), auto_stress=False).ids[:-1]
        if len(ids) < done or list(ids[:done]) != list(tokens[:done]):
            return None
        owner += [index] * (len(ids) - done)
        done = len(ids)
    if done != len(tokens) - 1 or list(phonemize(" ".join(items), auto_stress=False).ids) != list(tokens):
        return None
    return owner + [len(items) - 1]


def bursts(energy, voiced, a, b):
    """One stretch -> its syllables: (kind, first frame, stop frame, first voiced frame, stop of the voiced part)."""
    e = np.convolve(energy[a:b], np.ones(3) / 3, mode="same")
    kept = []
    for t in range(1, len(e) - 1):
        if not (e[t] >= e[t - 1] and e[t] > e[t + 1]):
            continue
        left = e[kept[-1]:t].min() if kept else e[:t + 1].min()
        if e[t] - left >= 3 and (not kept or t - kept[-1] >= 8):
            kept.append(t)
        elif kept and e[t] > e[kept[-1]] and t - kept[-1] < 8:
            kept[-1] = t
    if not kept:
        kept = [int(e.argmax())]
    edges = [a] + [a + int(np.argmin(e[kept[i]:kept[i + 1]])) + kept[i] for i in range(len(kept) - 1)] + [b]      # cut at the dip between two peaks
    out = []
    for i in range(len(kept)):
        first, stop = edges[i], edges[i + 1]
        if stop - first < 1:
            continue
        sung = np.flatnonzero(voiced[first:stop])
        if len(sung) > 0.3 * (stop - first) and stop - first >= 3:
            v0 = max(first + int(sung[0]), first + 1)                # "х" keeps at least one frame
            v1 = max(first + int(sung[-1]) + 1, v0 + 1)
            v1 = min(v1, stop)
            if stop - v1 >= 5:                                       # a breath after the voice is a syllable of its own
                out.append(("ха", first, v1, v0, v1))
                out.append(("х", v1, stop, stop, stop))
            else:
                out.append(("ха", first, stop, v0, v1))
        else:
            out.append(("х", first, stop, stop, stop))
    return out


def rewrite(row, energy, voiced):
    """The row with its laughter written out, or (None, reason)."""
    tokens, durations = row["tokens"], np.array(row["durations"])
    n = len(tokens)
    phone = np.array([t in SOUNDING_IDS for t in tokens])
    starts = np.concatenate(([0], np.cumsum(durations)))
    frames = int(starts[-1])
    owner_frame = np.repeat(np.arange(n), durations)
    level = np.median(energy[phone[owner_frame]])
    items = row["text"].split()
    owner = item_of_token(items, tokens)
    if owner is None:
        return None, "the text does not give the tokens item by item"
    first_phone, last_phone = {}, {}
    for i in range(n):
        if phone[i]:
            first_phone.setdefault(owner[i], i)
            last_phone[owner[i]] = i
    # laughter intervals: (first frame, stop frame, gap) where gap g is "after item g" (-1: before the first item)
    found = []
    loud = (~phone[owner_frame]) & (energy > level - QUIET)
    start = None
    for t, flag in enumerate(np.append(loud, False)):
        if flag and start is None:
            start = t
        elif not flag and start is not None:
            if found and start - found[-1][1] <= 4 and owner_frame[found[-1][1] - 1] == owner_frame[start]:
                found[-1][1] = t
            else:
                found.append([start, t, None])
            start = None
    for interval in found:
        index = int(owner_frame[interval[0]])
        interval[2] = -1 if tokens[index] == BOS else owner[index] - 1 if tokens[index] == SP else owner[index]
    for i in np.flatnonzero(phone & (durations > LONG)):
        item = owner[i]
        if first_phone[item] == i and last_phone[item] != i:          # laughter, then the word
            found.append([int(starts[i]), int(starts[i + 1]) - KEEP, item - 1])
        elif last_phone[item] == i and first_phone[item] != i:        # the word, then laughter
            found.append([int(starts[i]) + KEEP, int(starts[i + 1]), item])
    found = sorted((a, b, g) for a, b, g in found if b - a >= MIN_FRAMES)
    if not found:
        return row, "no laughter"
    gaps = {}
    for a, b, g in found:
        gaps.setdefault(g, []).extend(bursts(energy, voiced, a, b))
    gaps = {g: sorted(s, key=lambda x: x[1])[:MAX_BURSTS] for g, s in gaps.items()}
    new_items, laugh_item = [], {}
    for position in range(-1, len(items)):
        if position >= 0:
            new_items.append(items[position])
        if position in gaps:
            laugh_item[len(new_items)] = position
            new_items.append("-".join(kind for kind, *_ in gaps[position]))
    text = " ".join(new_items)
    result = phonemize(text, auto_stress=False)
    new_tokens = list(result.ids)
    new_owner = item_of_token(new_items, new_tokens)
    if new_owner is None:
        return None, "the new text does not give its tokens item by item"
    m = len(new_tokens)
    new_phone = np.array([t in SOUNDING_IDS for t in new_tokens])
    # old token -> new token: the old tokens in their order, the syllables skipped; a word boundary in front of a
    # laughter word stands for the old boundary at that place
    to_new, j = [], 0
    for i in range(n):
        while j < m and new_owner[j] in laugh_item and not (new_tokens[j] == SP and tokens[i] == SP):
            j += 1
        while j < m and new_tokens[j] != tokens[i]:
            if new_tokens[j] != SP:
                return None, "old and new tokens do not line up"
            j += 1
        if j >= m:
            return None, "old and new tokens do not line up"
        to_new.append(j)
        j += 1
    label = np.array(to_new)[owner_frame]
    pause_frame = ~phone[owner_frame]
    # the syllables' own tokens, in order, for every laughter item
    for item_index, gap in laugh_item.items():
        own = [j for j in range(m) if new_owner[j] == item_index and new_phone[j]]
        cursor = 0
        for kind, first, stop, v0, v1 in gaps[gap]:
            x = own[cursor]; cursor += 1
            label[first:v0] = x; pause_frame[first:v0] = False
            if kind == "ха":
                vowel = own[cursor]; cursor += 1
                label[v0:v1] = vowel; pause_frame[v0:v1] = False
                label[v1:stop] = vowel; pause_frame[v1:stop] = True       # breath after the voice: to the next pause token
        if cursor != len(own):
            return None, "syllables and their tokens do not line up"
    # time order: a frame never belongs to an earlier token than the frame before it. Pause frames that fell behind
    # (a comma's silence after the laughter) move to the next pause token; a sound's frame may not fall behind.
    pause_tokens = np.flatnonzero(~new_phone)
    highest = 0
    for t in range(frames):
        if pause_frame[t]:
            k = max(int(label[t]), highest)
            if new_phone[k]:
                later = pause_tokens[pause_tokens > k]
                if not len(later):
                    return None, "no pause token left for the silence after the laughter"
                k = int(later[0])
            label[t] = k
        elif label[t] < highest:
            return None, "laughter inside a word"
        highest = max(highest, int(label[t]))
    new_durations = np.bincount(label, minlength=m)
    if new_durations.sum() != frames or (new_durations[new_phone] < 1).any():
        return None, "a sound was left without frames"
    out = {**row, "text": text, "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(), "tokens": new_tokens,
           "stress": list(result.stress), "durations": [int(d) for d in new_durations]}
    if "symbols" in out:
        out["symbols"] = list(result.symbols)
    laughter_tokens = np.array([new_owner[j] in laugh_item and bool(new_phone[j]) for j in range(m)])
    out["_laughter"] = laughter_tokens[label] & ~pause_frame          # frames of the laughter syllables' own sounds
    return out, sum(len(s) for s in gaps.values())


notes = target / "annotations"
notes.mkdir(parents=True, exist_ok=True)
for name in ("config.json", "styles.json"):
    (target / name).write_bytes((source / name).read_bytes())
shutil.copy(source / "annotations" / "annotations.json", notes / "annotations.json")
report = {"rewritten": 0, "no laughter": 0, "left as they were": {}, "syllables": 0, "voiced": 0, "examples": []}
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
            stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
            energy = stored["prosody"][:, 2].numpy() * c.energy_divisor * 8.686 / 2          # dB
            voice = torch.load(VOICE / Path(row["path"]).name, map_location="cpu", weights_only=True) if VOICE else None
            new, note = rewrite(row, energy, (voice[:, 1] if VOICE else stored["prosody"][:, 1]).numpy() > 0.5)
            if new is None:
                report["left as they were"][row["id"]] = note
            elif note == "no laughter":
                report["no laughter"] += 1
            else:
                report["rewritten"] += 1; report["syllables"] += note; report["voiced"] += new["text"].count("ха")
                if len(report["examples"]) < 10:
                    report["examples"].append([row["id"], new["text"]])
                laughter = torch.from_numpy(new.pop("_laughter"))
                if VOICE:
                    prosody = stored["prosody"].clone()
                    prosody[laughter, :2] = voice[laughter]
                    report["frames made voiced"] = report.get("frames made voiced", 0) + int(((prosody[:, 1] > 0.5) & (stored["prosody"][:, 1] <= 0.5)).sum())
                    (root / VOICED).mkdir(exist_ok=True)
                    new["path"] = f"{VOICED}/{Path(row['path']).name}"
                    torch.save({**stored, "prosody": prosody}, root / new["path"])
                row = new
        out.append(json.dumps(row, ensure_ascii=False))
    (notes / path.name).write_text("\n".join(out) + "\n", encoding="utf-8")
(target / "laugh-rows.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
reasons = {}
for reason in report["left as they were"].values():
    reasons[reason] = reasons.get(reason, 0) + 1
print(f"rewritten {report['rewritten']} rows with {report['syllables']} syllables; {report['no laughter']} have no laughter; left as they were: {reasons}")
for key, text in report["examples"][:6]:
    print(" ", key, "|", text[:230])
