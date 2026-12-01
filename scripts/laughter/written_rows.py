"""Frames for the laughter that is written in the text of the new recordings (data/laugh-written): one burst a syllable.

    python scripts/laughter/written_rows.py <laughter data dir> <its annotations folder name> <service output dir> <voice folder> <main data dir> <out rows dir>

The first argument's annotation run is that of the laughter recordings (scripts/laughter/written_manifest.py ->
prepare -> annotate). The aligner is not trusted inside laughter (one burst per syllable in 70%, syllables half again too long), so there
the frames are given directly, as scripts/laughter/unwritten_rows.py does for laughter it writes itself:

  - the words keep the aligner's frames; a recording is left out when the words next to the laughter start or end
    more than SLACK frames away from the service's own word times, or its words in the middle more than that;
  - the laughter lies between its neighbouring words, inside the time the service gives to the written "ха-ха-ха";
    its bursts are the peaks of the smoothed loudness there, and there must be as many as written syllables;
  - a burst with voice (more than 0.3 of its frames, the rule of scripts/laughter/unwritten_rows.py; voice from the tracker setting
    that hears breathy laughter, scripts/laughter/voice.py) is a "ха": its "х" is all the breath since the sound before,
    its vowel runs from the first voiced frame through the last. A burst without voice is written as it sounds, "х":
    laughter often dies into a breath ("ха-ха-х"). The frames of laughter get that pitch and voicing in the feature file;
  - a recording none of whose bursts has voice is left out, unless ALL_BREATH=1: a voice that laughs in breaths only
    then gets its laughter written "х-х-х";
  - a recording that starts with its laughter also gives a row of the laughter alone ("Ха-ха-ха!").

Writes <out>/{train,validation,test}.jsonl (rows of the main annotation run, feature files in laughw/ under its
features), <out>/styles.json and a report. Twenty recordings are held out (12 validation, 8 test); when the main data
has split.json (build_emotion_dataset.py --split-by-table), a recording goes instead where the table puts the tagged
line of the same number, whose words it has."""
import hashlib, json, os, re, sys
from pathlib import Path
import numpy as np, torch
from liltts.config import data_config
from liltts.text import SOUNDING_IDS, SYMBOL_ID, phonemize

data, notes, audio, voice_dir, main, out = Path(sys.argv[1]), Path(sys.argv[1]) / sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
c = data_config(main / "config.json")
meta_main = json.loads((main / "annotations" / "annotations.json").read_text())
main_root, fingerprint = Path(meta_main["acoustic_root"]), meta_main["fingerprint"]
root = Path(json.loads((notes / "annotations.json").read_text())["acoustic_root"])
X, A, SP, BOS, EOS = (SYMBOL_ID[s] for s in ("x", "ɑ", "<sp>", "<bos>", "<eos>"))
DB, SLACK, QUIET, TAIL, LEAD = 8.686, 6, 25.0, 12, 2
FOLDER = "laughw" + os.environ.get("FEATURE_SUFFIX", "")            # feature files of the rows, under the main run's features
ALL_BREATH = os.environ.get("ALL_BREATH") == "1"                    # keep a recording whose written laughter has no voiced burst ("х-х-х")
LAUGH = re.compile(r"^ха(-ха)*$", re.I)
letters = lambda text: "".join(ch for ch in text if ch.isalpha() or ch == "-").strip("-")


def item_of_token(items, tokens):
    owner, done = [-1], 1
    for index in range(len(items)):
        ids = phonemize(" ".join(items[:index + 1]), auto_stress=False).ids[:-1]
        if len(ids) < done or list(ids[:done]) != list(tokens[:done]):
            return None
        owner += [index] * (len(ids) - done)
        done = len(ids)
    if done != len(tokens) - 1:
        return None
    return owner + [len(items) - 1]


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


def place(row, words, stored, voice):
    """-> the row with its laughter placed (text, tokens, stress, durations), the mask of laughter frames, the stop
    token of the laughter item, the first frame of the laughter and the frame where its last sound ends; or a reason."""
    t, d = list(row["tokens"]), np.array(row["durations"])
    frames = int(d.sum())
    edges = np.concatenate(([0], np.cumsum(d)))
    items = row["text"].split()
    owner = item_of_token(items, t)
    if owner is None:
        return "the text does not give the tokens item by item"
    worded = [k for k, item in enumerate(items) if any(ch.isalpha() for ch in item)]
    if len(worded) != len(words):
        return "the service's words do not match the text's"
    phone = np.array([x in SOUNDING_IDS for x in t])
    span = {}                                                   # item -> (first phone token, stop token)
    for j in range(len(t)):
        if phone[j]:
            a, b = span.get(owner[j], (j, j + 1))
            span[owner[j]] = (min(a, j), max(b, j + 1))
    laughs = [k for k in worded if LAUGH.match(letters(items[k].replace("ˈ", "")))]
    if len(laughs) != 1:
        return "not exactly one written laughter"
    k = laughs[0]
    at = lambda seconds: seconds * c.sampling_rate_hz / c.frame_shift_samples
    off = [abs(edges[span[item][0]] - at(words[index]["start"])) for index, item in enumerate(worded) if item != k]
    before = [i for i in worded if i < k]; after = [i for i in worded if i > k]
    lo = int(edges[span[before[-1]][1]]) if before else 0
    hi = int(edges[span[after[0]][0]]) if after else frames
    w = words[worded.index(k)]
    if off and np.median(off) > SLACK:
        return "words far from the service's times"
    # The service ends a word well before its sound does, so only running INTO the laughter counts.
    if lo > at(w["start"]) + SLACK:
        return "the word before the laughter runs into it"
    if hi < at(w["end"]) - SLACK:
        return "the word after the laughter starts inside it"
    a, b = max(lo, int(at(w["start"])) - 3), min(hi, int(np.ceil(at(w["end"]))) + 4)
    if b - a < 8:
        return "no room for the laughter"
    energy = np.convolve(stored[:, 2].numpy() * DB, np.ones(3) / 3, mode="same")
    speech = phone[np.repeat(np.arange(len(t)), d)].copy()
    speech[lo:hi] = False
    level = np.median(energy[speech]) if speech.sum() > 20 else np.median(energy)
    loud = np.flatnonzero(energy[a:b] > level - QUIET)
    if not len(loud):
        return "no sound where the laughter is written"
    a, b = a + int(loud[0]), a + int(loud[-1]) + 1
    found = peaks(energy[a:b])
    first, stop = span[k]
    syllables = [j for j in range(first, stop) if t[j] == X]
    if any(t[j + 1] != A for j in syllables) or stop - first != 3 * len(syllables) - 1:
        return "the laughter's tokens are not х ɑ pairs"
    if len(found) != len(syllables):
        return "bursts differ from the written syllables"
    cuts = [a] + [a + found[i] + int(np.argmin(energy[a + found[i]:a + found[i + 1]])) for i in range(len(found) - 1)] + [b]
    voiced = voice[:, 1].numpy() > 0.5
    left = span[before[-1]][1] if before else 0
    right = span[after[0]][0] if after else len(t)
    if first - left < 1 or right - stop < 1:
        return "no pause token beside the laughter"
    new = d.copy()
    new[left:right] = 0                                          # every token between the neighbouring words starts from nothing
    new[left] = cuts[0] - lo                                     # the pause in front of the laughter
    laughter = np.zeros(frames, bool)
    kinds, drop, last = [], [], cuts[0]
    for i, j in enumerate(syllables):
        s0, s1 = cuts[i], cuts[i + 1]
        sung = np.flatnonzero(voiced[s0:s1])
        if len(sung) > 0.3 * (s1 - s0) and s1 - s0 >= 3:         # the rule of scripts/laughter/unwritten_rows.py: a burst with voice is "ха"
            v0 = max(s0 + int(sung[0]), last + 1)
            v1 = min(max(s0 + int(sung[-1]) + 1, v0 + 1), s1)
            new[j], new[j + 1] = v0 - last, v1 - v0              # "х": all the breath since the sound before; the vowel: the voice
            laughter[last:v1] = True
            last = v1
            kinds.append("ха")
        else:                                                    # a burst without voice is written as it sounds: "х"
            new[j] = s1 - last
            laughter[last:s1] = True
            last = s1
            kinds.append("х"); drop.append(j + 1)
    if "ха" not in kinds and not ALL_BREATH:
        return "no written syllable has voice"
    trailing = int(min(d[-1], hi - last)) if not after and t[-1] == EOS and right - stop > 1 else 0
    new[stop] = hi - last - trailing                             # the breath after the last sound: to the pause that follows
    if trailing:
        new[-1] = trailing
    core = re.search(r"[Хх]а(-ха)*", items[k])
    written = "-".join(kinds)
    items[k] = items[k][:core.start()] + (written.capitalize() if core.group()[0] == "Х" else written) + items[k][core.end():]
    text = " ".join(items)
    result = phonemize(text, auto_stress=False)
    keep = [j for j in range(len(t)) if j not in drop]
    if list(result.ids) != [t[j] for j in keep]:
        return "the rewritten text does not give the tokens"
    durations = [int(new[j]) for j in keep]
    kept_phone = [bool(phone[j]) for j in keep]
    if sum(durations) != frames or any(x < 1 for x, p in zip(durations, kept_phone) if p) or min(durations) < 0:
        return "the frames do not add up"
    out = {**row, "text": text, "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(), "tokens": list(result.ids),
           "stress": list(result.stress), "durations": durations}
    if "symbols" in out:
        out["symbols"] = list(result.symbols)
    return out, laughter, stop - len(drop), cuts[0], last, k == 0


def save(key, row, stored, prosody, a=0, b=None):
    b = stored["prosody"].shape[0] if b is None else b
    path = f"{FOLDER}/{key}.pt"
    torch.save({"wave": stored["wave"][a * c.frame_shift_samples:b * c.frame_shift_samples].clone(), "mel": stored["mel"][a:b].clone(), "prosody": prosody[a:b].clone()}, main_root / path)
    return path


(main_root / FOLDER).mkdir(exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
rows, reasons, alone, written = [], {}, [], {}
made_voiced = total_laughter = 0
for split in ("train", "validation", "test"):
    for line in (notes / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        meta = json.loads((audio / "meta" / f"{row['id']}.json").read_text())
        stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
        voice = torch.load(voice_dir / Path(row["path"]).name, map_location="cpu", weights_only=True)
        result = place(row, meta["words"], stored["prosody"], voice)
        if isinstance(result, str):
            reasons[result] = reasons.get(result, 0) + 1
            continue
        placed, laughter, stop, start, last, opens = result
        mask = torch.from_numpy(laughter)
        prosody = stored["prosody"].clone()
        prosody[mask, :2] = voice[mask]
        made_voiced += int(((prosody[:, 1] > 0.5) & (stored["prosody"][:, 1] <= 0.5)).sum()); total_laughter += int(mask.sum())
        new = {**placed, "path": save(row["id"], row, stored, prosody), "annotation": fingerprint}
        rows.append(new)
        written[new["text"].split()[[i for i, item in enumerate(new["text"].split()) if re.search(r"^[Хх]а?(-ха?)*[,.!?]*$", item)][0]].strip(",.!?").lower()] = \
            written.get(new["text"].split()[[i for i, item in enumerate(new["text"].split()) if re.search(r"^[Хх]а?(-ха?)*[,.!?]*$", item)][0]].strip(",.!?").lower(), 0) + 1
        if opens:                                                # the recording starts with its laughter: a row of the laughter alone
            item = new["text"].split()[0]
            only = phonemize(item, auto_stress=False)
            tokens, durations = list(only.ids), new["durations"]
            if tokens[:stop + 1] == new["tokens"][:stop + 1] and len(tokens) == stop + 2:
                cut = max(start - LEAD, 0)
                end = min(last + min(durations[stop], TAIL), sum(durations))
                d = [start - cut] + durations[1:stop] + [end - last, 0]
                if sum(d) == end - cut and end - cut >= 40:
                    alone.append({**new, "id": row["id"] + "_only", "text": item, "text_hash": hashlib.sha256(item.strip().encode()).hexdigest(),
                                  "tokens": tokens, "stress": list(only.stress), "durations": d, "frames": end - cut,
                                  "path": save(row["id"] + "_only", row, stored, prosody, cut, end),
                                  **({"symbols": list(only.symbols)} if "symbols" in row else {})})
rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
if (main / "split.json").exists():                                  # the main data chose its held-out lines from the table of texts
    # A written-laughter line has the words of the tagged line of the same number, so it goes where that line is.
    table = json.loads((main / "split.json").read_text())
    where = lambda r: table.get("laughing_" + r["id"].split("_")[1], "train")
    parts = {name: [r for r in rows if where(r) == name] for name in ("validation", "test", "train")}
    held = {r["id"] for r in parts["validation"] + parts["test"]}
    splits = {"validation": parts["validation"], "test": parts["test"],
              "train": sorted(parts["train"], key=lambda r: r["id"]) + [r for r in alone if r["id"].split("_only")[0] not in held]}
else:
    held = {r["id"] for r in rows[:20]}
    splits = {"validation": rows[:12], "test": rows[12:20],
              "train": sorted(rows[20:], key=lambda r: r["id"]) + [r for r in alone if r["id"].split("_only")[0] not in held]}
for name, part in splits.items():
    (out / f"{name}.jsonl").write_text("".join(json.dumps({**r, "split": name}, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
(out / "styles.json").write_text(json.dumps({r["id"]: "laughing" for part in splits.values() for r in part}, ensure_ascii=False, indent=0), encoding="utf-8")
report = {"kept": len(rows), "left out": reasons, "rows of laughter alone": len(splits["train"]) - len(rows) + len(held),
          "written after placing": dict(sorted(written.items(), key=lambda kv: -kv[1])), "laughter frames": total_laughter, "of them made voiced": made_voiced, "splits": {k: len(v) for k, v in splits.items()}}
(out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False))
