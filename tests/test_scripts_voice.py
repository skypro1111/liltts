"""scripts/build_emotion_data.sh and every step it calls, on two synthetic voices; then scripts/merge_voices.py.

The recordings are synthetic readings in folders of the layout the build script reads; the build
script is run as it is, with ``python -m liltts annotate`` meeting the stand-in recogniser.
Half of the "laughing" recordings hold laughter their text does not have; the recordings of the
laughter table have theirs written, and those that start with a word are voiced with the tag's own
laugh in front.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import datakit
import scriptkit
from scriptkit import Reading, records, run, run_process, write_recordings
from trainkit import ON_RECORDINGS, lively
from liltts import cli
from liltts.checkpoint import write_container
from liltts.config import Config, data_config
from liltts.dataset import SpeechDataset
from liltts.objective import ModelSide
from liltts.text import SOUNDING_IDS, SYMBOL_ID, phonemize, sentence_words

VOICES = ("Anna", "Borys")
SPLITS = ("train", "validation", "test")
TAG_ORDER = "neutral,happy,laughing,whispers"
WORDS = ["маˈма", "таˈто", "миˈла", "раˈму", "доˈбре", "тут", "там", "соˈнце", "ліˈто", "зимаˈ", "водаˈ", "ноˈги", "руˈки",
         "дим", "дім", "луˈна", "риˈба", "ниˈва", "гориˈ", "буˈде", "меˈне", "тебеˈ", "поˈле", "моˈре", "неˈбо", "зоˈрі"]
X, A, E, GAP = (SYMBOL_ID[symbol] for symbol in ("x", "ɑ", "ɛ", "<sp>"))
RUN = ["--device", "cpu", "--frames-per-batch", "260", "--batch-rows-limit", "4", "--adversarial-from", "999999999",
       "--checkpoint-every", "2", "--report-every", "1", "--excerpt-samples", "2048", "--warmup-steps", "4",
       "--recorded-only-steps", "1", "--recorded-fade-steps", "4", "--validation-rows", "3", "--max-parameters", "60000"]


def halves(number):
    """The two halves of sentence ``number``: four words, no sentence twice."""
    a, b, c, d = (WORDS[(number + shift + turn * (number // len(WORDS))) % len(WORDS)]
                  for shift, turn in ((0, 0), (7, 0), (13, 1), (19, 2)))
    return f"{a.capitalize()} {b}", f"{c} {d}"


def tables():
    """Rows of the two tables (id, tag, text with stress marks) and a reading of every different text."""
    tagged, written, readings, number = [], [], [], 0
    for tag, count in (("happy", 9), ("neutral", 9), ("laughing", 10)):
        for n in range(1, count + 1):
            number += 1
            first, second = halves(number)
            text, heard = f"{first}, {second}.", None
            if tag == "laughing" and n <= 5:            # the voice laughs before the line,
                heard = f"ха-ха-ха, {text}"
            elif tag == "laughing" and n <= 8:          # in the middle of it,
                heard = f"{first}, ха-ха-ха-ха, {second}."
            tagged.append((f"{tag}_{n:04d}", tag, text))   # or not at all
            readings.append(Reading(text, heard))
    for n, source in enumerate((10, 11, 12), 1):        # three neutral lines once more, whispered
        tagged.append((f"whispers_{n:04d}", "whispers", tagged[source - 1][2]))
    for n in range(1, 15):                              # the words of laughing_<n>, laughter written in
        first, second = halves(18 + n)
        text = (f"Ха-ха-ха! {first}, {second}.", f"{first}, {second}, ха-ха!", f"{first}, ха-ха-ха, {second}.")[(n - 1) % 3]
        written.append((f"laughw_{n:04d}", "laughing", text))
        readings.append(Reading(text, None if text.startswith("Ха") else f"ха, {text}"))
    return tagged, written, readings


def stored(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def rows_of(folder, split=None):
    return [row for name in ([split] if split else SPLITS) for row in records(folder / "annotations" / f"{name}.jsonl")]


def by_id(folder):
    return {row["id"]: row for row in rows_of(folder)}


def feature_root(folder):
    return Path(json.loads((folder / "annotations" / "annotations.json").read_text())["acoustic_root"])


def check_row(row):
    """A rewritten row is what the front end gives for its text, and its frames add up."""
    spoken = phonemize(row["text"], auto_stress=False)
    assert row["tokens"] == spoken.ids and row["stress"] == spoken.stress
    assert row["text_hash"] == hashlib.sha256(row["text"].strip().encode()).hexdigest()
    assert len(row["durations"]) == len(row["tokens"]) and sum(row["durations"]) == row["frames"]
    assert all(count >= (n in SOUNDING_IDS) for n, count in zip(row["tokens"], row["durations"]))


def open_all(folder):
    """Read every example of a data folder as the trainer would -> the examples by row id."""
    config = data_config(folder / "config.json")
    side = {f"{option}_file": folder / f"{name}.json" for option, name in
            (("style", "styles"), ("strength", "strengths"), ("focus", "focus")) if (folder / f"{name}.json").exists()}
    examples = {}
    for split in SPLITS:
        data = SpeechDataset(folder / "annotations" / f"{split}.jsonl", config, keep_in_memory=False, **side)
        examples.update({row["id"]: data[index] for index, row in enumerate(data.rows)})
    return examples


def tree(folder):
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


@pytest.fixture(scope="module")
def material(tmp_path_factory):
    folder = tmp_path_factory.mktemp("voices").resolve()
    tagged, written, readings = tables()
    assert len({text for _, _, text in tagged[:28] + written}) == 42
    base = Config(**{**ON_RECORDINGS, "voice_names": ["F2", "M2"], "style_names": [], "voiceless_style_names": [],
                     "has_focus_word": False}).to_dict()
    (folder / "base.json").write_text(json.dumps(base), encoding="utf-8")
    recogniser = datakit.StandInRecogniser()
    for reading in readings:
        reading.teach(recogniser)
    return SimpleNamespace(
        folder=folder, base=base, tagged=tagged, written=written, recogniser=recogniser,
        readings={reading.text: reading for reading in readings},
        texts=scriptkit.write_table(folder / "emotion.tsv", tagged),
        laugh_texts=scriptkit.write_table(folder / "laughter.tsv", written),
        shim=scriptkit.python_shim(folder / "bin", recogniser))


def build_command(material, voice, **more):
    home = material.folder / voice
    env = scriptkit.shell_environment(
        material.shim, AUDIO=home / "audio", LAUGH_AUDIO=home / "laugh-audio", BASE_CONFIG=material.folder / "base.json",
        VOICE=voice, VOICES=",".join(VOICES), SPLIT_BY_TABLE=1, TAG_ORDER=TAG_ORDER, WORKERS=2, DEVICE="cpu",
        TEXTS=material.texts, LAUGH_TEXTS=material.laugh_texts, **more)
    return dict(args=["bash", str(scriptkit.SCRIPTS / "build_emotion_data.sh"), str(home / "data")], env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@pytest.fixture(scope="module")
def built(material):
    """The recordings of both voices, built by the build script side by side."""
    jobs = {}
    for voice in VOICES:
        for table, name in ((material.texts, "audio"), (material.laugh_texts, "laugh-audio")):
            write_recordings(material.folder / voice / name, table, material.readings.values(), voice)
        jobs[voice] = subprocess.Popen(**build_command(material, voice))
    result = {}
    for voice, job in jobs.items():
        printed, _ = job.communicate()
        assert job.returncode == 0, printed
        home = material.folder / voice
        result[voice] = SimpleNamespace(audio=home / "audio", laugh_audio=home / "laugh-audio", data=home / "data",
                                        build=home / "data-build", printed=printed)
    return result


@pytest.fixture(scope="module")
def merged(material, built):
    folder = material.folder / "merged"
    printed = run("merge_voices.py", folder, *(built[voice].data for voice in VOICES))
    return SimpleNamespace(folder=folder, printed=printed)


# --- the tagged recordings: manifests, configuration, styles ---------------------------------------------------

def test_manifests_configuration_and_styles_of_the_tagged_recordings(material, built):
    main = built["Anna"].build / "main"
    config = json.loads((main / "config.json").read_text())
    # The base configuration with the new voices after its own, the tags as styles, under the present key names.
    assert list(config) == list(material.base) + ["style_names", "voiceless_style_names", "has_focus_word"]
    assert config == {**material.base, "voice_names": ["F2", "M2", "Anna", "Borys"],
                      "style_names": ["happy", "laughing", "whispers"], "voiceless_style_names": ["whispers"],
                      "has_focus_word": True}
    assert (main / "config.json").read_text() == json.dumps(config, indent=2) + "\n"
    assert data_config(main / "config.json").style_names == ("happy", "laughing", "whispers")
    other = built["Borys"].build / "main"
    assert (other / "config.json").read_bytes() == (main / "config.json").read_bytes()
    assert (other / "split.json").read_bytes() == (main / "split.json").read_bytes()

    table = json.loads((main / "split.json").read_text())
    assert sorted(table.values()) == ["test"] * 12 + ["validation"] * 12        # four lines of each of the three tags
    stressed = {key: text for key, _, text in material.tagged}
    manifests = {split: records(main / "manifests" / f"{split}.jsonl") for split in SPLITS}
    home = {}
    for split, rows in manifests.items():
        for row in rows:
            assert list(row) == ["id", "text", "voice_id", "audio", "seconds", "style", "split"]
            assert row["text"] == stressed[row["id"]] and row["voice_id"] == "Anna" and row["split"] == split
            assert Path(row["audio"]).is_file() and row["style"] == row["id"].split("_")[0]
            assert home.setdefault(row["text"], split) == split                 # a whisper goes where its text is
            if row["style"] != "whispers":
                assert table.get(row["id"], "train") == split
    assert sum(map(len, manifests.values())) == 31
    # In the held-out parts the tags take turns, in the order of the configuration; the whispers come after them.
    assert [row["style"] for row in manifests["validation"]][:12] == ["neutral", "happy", "laughing"] * 4
    order = TAG_ORDER.split(",")                                                # training rows: tag by tag, sorted by id
    assert [row["id"] for row in manifests["train"]] \
        == sorted((row["id"] for row in manifests["train"]), key=lambda key: (order.index(key.split("_")[0]), key))

    styles = json.loads((main / "styles.json").read_text())
    assert styles == {row["id"]: row["style"] for rows in manifests.values() for row in rows if row["style"] != "neutral"}
    assert (main / "styles.json").read_text() == json.dumps(styles, ensure_ascii=False, indent=0)
    summary = json.loads((main / "summary.json").read_text())
    assert list(summary) == ["voice", "styles", "plain_tags", "clips", "hours", "train_per_tag", "train_hours_per_tag",
                             "dropped"]
    assert summary["clips"] == {split: len(rows) for split, rows in manifests.items()} and summary["dropped"] == {}

    notes = json.loads((main / "annotations" / "annotations.json").read_text())
    assert notes["complete"] is True and notes["counts"] == summary["clips"]    # the stand-in aligns every recording
    assert notes["limits"]["max_phone_frames"] == 160 and notes["limits"]["min_vowel_voiced"] == 0


# --- written laughter: bursts, manifests, voice ------------------------------------------------------------------

def test_bursts_are_counted_and_the_written_recordings_get_manifests(material, built):
    build = built["Anna"].build
    counted = {}
    for line in (build / "bursts.txt").read_text(encoding="utf-8").splitlines():
        part = line.split()
        if part[0].startswith("laughw_"):
            counted[part[0]] = (int(part[1]), int(part[2]), int(part[3]))
    # One burst for every written syllable, all of them with voice.
    assert counted == {key: (text.lower().count("ха"),) * 3 for key, _, text in material.written}
    assert "SUMMARY: 14 written laughs; bursts equal to the written syllables in 14" in (build / "bursts.txt").read_text()
    # Some clips only; and in a tagged recording without written laughter, how long the voice sounds outside every word.
    printed = run("laughter/count_bursts.py", built["Anna"].laugh_audio, "laughw_000", 2).splitlines()
    assert [line.split()[0] for line in printed] == ["clip", "laughw_0001", "laughw_0002", "SUMMARY:"]
    outside = {}
    for key in ("laughing_0001", "happy_0001"):
        (line,) = run("laughter/count_bursts.py", built["Anna"].audio, key).splitlines()[1:]
        assert line.startswith(f"{key:16s} no written laughter; voice outside words ")
        outside[key] = float(line.split("voice outside words ")[1].split()[0])
    assert outside["laughing_0001"] > 0.2 and outside["happy_0001"] < 0.05     # three bursts of laughter before the line

    written = build / "written"
    manifests = {split: records(written / "manifests" / f"{split}.jsonl") for split in SPLITS}
    assert {split: len(rows) for split, rows in manifests.items()} == {"train": 4, "validation": 6, "test": 4}
    order = sorted((key for key, _, _ in material.written), key=lambda key: hashlib.sha256(key.encode()).hexdigest())
    assert [row["id"] for row in manifests["validation"] + manifests["test"]] == order[:10]
    assert [row["id"] for row in manifests["train"]] == sorted(order[10:])
    for split, rows in manifests.items():
        for row in rows:
            assert list(row) == ["id", "text", "voice_id", "audio", "seconds", "style", "split"]
            assert row["voice_id"] == "Anna" and row["style"] == "laughing" and row["split"] == split
    assert (written / "config.json").read_bytes() == (build / "main" / "config.json").read_bytes()
    assert json.loads((written / "styles.json").read_text()) == {key: "laughing" for key in order}

    # A clip whose bursts differ from its syllables, one that was not counted and one the service cut short are left out.
    changed = material.folder / "bursts-changed.txt"
    changed.write_text("".join(f"{key} {written} {bursts - (key == 'laughw_0001')} {voiced} 0.4\n"
                               for key, (written, bursts, voiced) in counted.items() if key != "laughw_0002"), "utf-8")
    service = material.folder / "service-changed"
    service.mkdir()
    rows = records(built["Anna"].laugh_audio / "manifest.jsonl")
    for row in rows:
        row["audio_file"] = str(built["Anna"].laugh_audio / row["audio_file"])
        if row["id"] == "laughw_0003":
            row["words"] -= 1
    (service / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), "utf-8")
    printed = run("laughter/written_manifest.py", service, material.laugh_texts, changed, build / "main",
                  material.folder / "written-changed")
    assert "'bursts differ from the written syllables': 1" in printed and "'no time for the laughter': 1" in printed
    assert "'word count': 1" in printed
    kept = [row["id"] for split in SPLITS for row in records(material.folder / "written-changed" / "manifests" / f"{split}.jsonl")]
    assert sorted(kept) == [f"laughw_{n:04d}" for n in range(4, 15)]


def test_the_laughing_recordings_are_tracked_for_breathy_voice(built):
    build = built["Anna"].build
    laughing = [row for folder in ("main", "written") for row in rows_of(build / folder)
                if row["id"].startswith(("laughing_", "laughw_"))]
    assert len(laughing) == 24 and len(list((build / "voice").iterdir())) == 24
    for row in laughing:
        folder = "written" if row["id"].startswith("laughw_") else "main"
        track = stored(build / "voice" / Path(row["path"]).name)
        assert track.dtype == torch.float32 and track.shape == (row["frames"], 2)
        assert set(track[:, 1].tolist()) <= {0.0, 1.0} and bool((track[track[:, 1] == 0, 0] == 0).all())
        features = stored(build / folder / "features" / row["path"])
        # The tone of the synthetic voice is voiced under either tracker setting, and at the same pitch.
        both = (track[:, 1] > 0.5) & (features["prosody"][:, 1] > 0.5)
        assert int(both.sum()) > row["frames"] // 3
        assert float(((track[both, 0] - features["prosody"][both, 0]).abs() < 0.02).float().mean()) > 0.9
    # A recording that was tracked is not tracked again.
    printed = run_process("laughter/voice.py", build / "main", "annotations", build / "voice", env={"WORKERS": 1}).stdout
    assert "10 laughing recordings, 0 tracked now" in printed


# --- laughter the text does not have ---------------------------------------------------------------------------

def test_wordless_laughter_is_written_into_text_and_frames(material, built):
    build = built["Anna"].build
    before, after = by_id(build / "main"), by_id(build / "a")
    report = json.loads((build / "a" / "laugh-rows.json").read_text())
    assert (report["rewritten"], report["no laughter"], report["left as they were"]) == (8, 2, {})
    assert (report["syllables"], report["voiced"]) == (5 * 3 + 3 * 4, 27)
    assert list(after) == list(before)
    root = feature_root(build / "main")
    for key, tag, text in material.tagged:
        old, new = before[key], after[key]
        number = int(key.split("_")[1])
        if tag != "laughing" or number > 8:
            assert new == old                                   # other tags and lines without laughter stay as they are
            continue
        first, second = text[:-1].split(", ")
        assert new["text"] == (f"ха-ха-ха {text}" if number <= 5 else f"{first}, ха-ха-ха-ха {second}.")
        check_row(new)
        assert new["symbols"] == phonemize(new["text"], auto_stress=False).symbols
        assert new["frames"] == old["frames"] and new["path"] == f"laughing-voice/{Path(old['path']).name}"
        assert {k: v for k, v in new.items() if k not in ("text", "text_hash", "tokens", "stress", "durations", "symbols", "path")} \
            == {k: v for k, v in old.items() if k not in ("text", "text_hash", "tokens", "stress", "durations", "symbols", "path")}
        # Every syllable sits on its burst of the recording: "х" on the noise, the vowel on the tone.
        reading = material.readings[text]
        heard, planned = datakit.plan(reading.heard)
        begins = np.cumsum([0] + planned[:-1])
        bursts = [int(begins[i]) for i in range(len(heard) - 1) if heard[i] == X and heard[i + 1] == A
                  and int(begins[i]) not in reading.starts]
        ends = np.cumsum(new["durations"])
        laughs = [i for i in range(len(new["tokens"]) - 1) if new["tokens"][i] == X and new["tokens"][i + 1] == A]
        assert len(laughs) == len(bursts) == (3 if number <= 5 else 4)
        for position, burst in zip(laughs, bursts):
            vowel_starts = ends[position]
            assert burst + 3 <= vowel_starts <= burst + 7       # the vowel was planned five frames after its "х"
            assert 6 <= new["durations"][position + 1] <= 13    # eight frames of tone, and what the tracker adds
        # Pitch and voicing of the laughter frames come from the tracker that hears breathy voice; the rest is kept.
        track = stored(build / "voice" / Path(old["path"]).name)
        was, now = stored(root / old["path"]), stored(root / new["path"])
        laughter = torch.zeros(new["frames"], dtype=torch.bool)
        for position in laughs:
            laughter[ends[position] - new["durations"][position]:ends[position + 1]] = True
        assert torch.equal(now["prosody"][laughter, :2], track[laughter])
        assert torch.equal(now["prosody"][~laughter], was["prosody"][~laughter])
        assert torch.equal(now["prosody"][:, 2], was["prosody"][:, 2])
        assert torch.equal(now["wave"], was["wave"]) and torch.equal(now["mel"], was["mel"]) and now["speaker"] == was["speaker"]
    for name in ("config.json", "styles.json"):
        assert (build / "a" / name).read_bytes() == (build / "main" / name).read_bytes()
    assert (build / "a" / "annotations" / "annotations.json").read_bytes() \
        == (build / "main" / "annotations" / "annotations.json").read_bytes()


def test_without_a_voice_folder_the_rows_keep_their_feature_files(material, built, tmp_path):
    build = built["Anna"].build
    printed = run("laughter/unwritten_rows.py", build / "main", tmp_path / "a", env={"QUIET": 25})
    assert printed.startswith("rewritten 8 rows with 27 syllables; 2 have no laughter")
    before = by_id(build / "main")
    for key, row in by_id(tmp_path / "a").items():
        assert row["path"] == before[key]["path"]
        check_row(row)
    # With the default threshold the quiet edges of the laughter stay in the pauses; the bursts are found all the same.
    printed = run("laughter/unwritten_rows.py", build / "main", tmp_path / "loud")
    assert printed.startswith("rewritten 8 rows with 27 syllables")


def test_half_of_the_recordings_that_start_with_laughter_lose_it(material, built):
    build = built["Anna"].build
    before, after = by_id(build / "a"), by_id(build / "b")
    root = feature_root(build / "main")
    report = json.loads((build / "b" / "laugh-crop.json").read_text())
    stressed = {key: text for key, _, text in material.tagged}
    counts = {"laughter cut from the start": 0, "kept its laughter at the start": 0, "silence cut from the start": 0}
    for key, old in before.items():
        new = after[key]
        if not key.startswith("laughing_"):
            assert new == old
            continue
        check_row(new)
        if not old["text"].startswith("ха-"):
            counts["silence cut from the start"] += 1           # starts with a word: two frames stay in front of it
            cut = old["durations"][0] - 2
            assert cut > 0 and new["durations"] == [2] + old["durations"][1:] and new["text"] == old["text"]
        elif int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2:
            counts["kept its laughter at the start"] += 1
            assert new == old
            continue
        else:
            counts["laughter cut from the start"] += 1
            assert new["text"] == stressed[key] and new["tokens"][1] != X
            kept = len(new["tokens"]) - 1
            cut = sum(old["durations"][:-kept]) - new["durations"][0]
            assert new["durations"][0] <= 2 and new["durations"][1:] == old["durations"][-kept:]
        assert new["frames"] == old["frames"] - cut and new["path"] == f"laughing-start/{Path(old['path']).name}"
        was, now = stored(root / old["path"]), stored(root / new["path"])
        assert torch.equal(now["mel"], was["mel"][cut:]) and torch.equal(now["prosody"], was["prosody"][cut:])
        assert torch.equal(now["wave"], was["wave"][cut * 256:]) and now["speaker"] == was["speaker"]
    assert {name: report[name] for name in counts} == counts
    assert counts["laughter cut from the start"] and counts["kept its laughter at the start"]
    assert report["as it was"] == 0 and report["could not"] == {}
    assert report["frames cut"] == sum(before[key]["frames"] - after[key]["frames"] for key in before)


# --- laughter that was written in the text sent to the service -----------------------------------------------------

def test_written_laughter_gets_a_burst_for_every_syllable(material, built):
    build = built["Anna"].build
    rows_folder = build / "written" / "rows"
    report = json.loads((rows_folder / "report.json").read_text())
    assert list(report) == ["kept", "left out", "rows of laughter alone", "written after placing", "laughter frames",
                            "of them made voiced", "splits"]
    assert report["kept"] == 14 and report["left out"] == {}
    assert report["written after placing"] == {"ха-ха-ха": 9, "ха-ха": 5}
    main_notes = json.loads((build / "main" / "annotations" / "annotations.json").read_text())
    root, table = feature_root(build / "main"), json.loads((build / "main" / "split.json").read_text())
    aligned = by_id(build / "written")
    stressed = {key: text for key, _, text in material.written}
    seen = {}
    for split in SPLITS:
        for row in records(rows_folder / f"{split}.jsonl"):
            seen[row["id"]] = split
            check_row(row)
            assert row["split"] == split and row["annotation"] == main_notes["fingerprint"]
            assert row["path"] == f"laughw/{row['id']}.pt"
            features = stored(root / row["path"])
            assert sorted(features) == ["mel", "prosody", "wave"]
            assert features["mel"].shape[0] == features["prosody"].shape[0] == row["frames"]
            assert features["wave"].shape == (row["frames"] * 256,)
            base = row["id"].split("_only")[0]
            # A line goes where the table of texts puts the tagged line of the same number.
            assert table.get("laughing_" + base.split("_")[1], "train") == split
            if row["id"].endswith("_only"):                     # the laughter a recording starts with, alone
                assert split == "train" and stressed[base].startswith("Ха-ха-ха!") and row["text"] == "Ха-ха-ха!"
                assert row["frames"] >= 40 and row["durations"][0] <= 2 and row["durations"][-1] == 0
                continue
            assert row["text"] == stressed[base] and row["frames"] == aligned[base]["frames"]
            # The words keep the aligner's frames; the syllables of the laughter lie on its bursts.
            reading = material.readings[row["text"]]
            starts = np.cumsum([0] + row["durations"][:-1])
            sounds = [int(start) for n, start in zip(row["tokens"], starts) if n in SOUNDING_IDS]
            assert max(abs(a - b) for a, b in zip(sounds, reading.starts)) <= 4
            was = stored(feature_root(build / "written") / aligned[base]["path"])
            assert torch.equal(features["wave"], was["wave"]) and torch.equal(features["mel"], was["mel"])
            assert torch.equal(features["prosody"][:, 2], was["prosody"][:, 2])
    whole = [key for key in seen if not key.endswith("_only")]
    assert sorted(whole) == sorted(stressed)
    alone = sorted(key for key in seen if key.endswith("_only"))
    assert alone == sorted(f"{key}_only" for key in whole if stressed[key].startswith("Ха") and seen[key] == "train")
    assert report["rows of laughter alone"] == len(alone) == 3
    assert report["splits"] == {split: sum(1 for value in seen.values() if value == split) for split in ("validation", "test", "train")}
    assert json.loads((rows_folder / "styles.json").read_text()) == {key: "laughing" for key in seen}


def test_written_laughter_without_a_table_split_and_in_breaths_only(material, built, tmp_path):
    """Without split.json twenty recordings are held out; ALL_BREATH keeps a recording whose bursts have no voice."""
    build = built["Anna"].build
    main = tmp_path / "main"
    shutil.copytree(build / "main" / "annotations", main / "annotations")
    shutil.copy(build / "main" / "config.json", main / "config.json")           # no split.json here
    voiceless = tmp_path / "voice"
    voiceless.mkdir()
    for path in (build / "voice").iterdir():
        torch.save(torch.zeros_like(stored(path)), voiceless / path.name)
    environment = {"FEATURE_SUFFIX": "-trial"}                                  # feature files beside those of the build
    printed = run("laughter/written_rows.py", build / "written", "annotations", built["Anna"].laugh_audio, voiceless,
                  main, tmp_path / "none", env=environment)
    assert json.loads(printed) ["left out"] == {"no written syllable has voice": 14}
    printed = run("laughter/written_rows.py", build / "written", "annotations", built["Anna"].laugh_audio, voiceless,
                  main, tmp_path / "breaths", env={**environment, "ALL_BREATH": 1})
    report = json.loads(printed)
    assert report["kept"] == 14 and report["written after placing"] == {"х-х-х": 9, "х-х": 5}
    assert report["splits"] == {"validation": 12, "test": 2, "train": 0}
    for split in SPLITS:
        for row in records(tmp_path / "breaths" / f"{split}.jsonl"):
            check_row(row)
            assert row["path"].startswith("laughw-trial/") and A not in [row["tokens"][i + 1] for i, n in enumerate(row["tokens"][:-1]) if n == X]
    # With voice and no table: the first twelve by the hash of their ids are validation, the next eight test.
    printed = run("laughter/written_rows.py", build / "written", "annotations", built["Anna"].laugh_audio, build / "voice",
                  main, tmp_path / "plain", env=environment)
    assert json.loads(printed)["splits"] == {"validation": 12, "test": 2, "train": 0}
    order = sorted((key for key, _, _ in material.written), key=lambda key: hashlib.sha256(key.encode()).hexdigest())
    assert [row["id"] for row in records(tmp_path / "plain" / "validation.jsonl")] == order[:12]
    shutil.rmtree(feature_root(build / "main") / "laughw-trial")


# --- the data folder is put together --------------------------------------------------------------------------------

def test_the_rows_are_merged_and_cut_rows_take_the_strength_of_their_recording(built, tmp_path):
    build = built["Anna"].build
    whole, both = by_id(build / "whole"), by_id(build / "merged")
    assert [key for key in both if key not in whole] == [key for key in both if key.endswith("_only")] != []
    assert list(whole) == [key for key in both if not key.endswith("_only")]
    for split in SPLITS:
        old = (build / "b" / "annotations" / f"{split}.jsonl").read_text(encoding="utf-8")
        added = (build / "written" / "rows" / f"{split}.jsonl").read_text(encoding="utf-8")
        assert (build / "merged" / "annotations" / f"{split}.jsonl").read_text(encoding="utf-8") == old + added
    styles = json.loads((build / "merged" / "styles.json").read_text())
    assert {key for key, tag in styles.items() if key.startswith("laughw_")} == {key for key in both if key.startswith("laughw_")}
    assert {styles[key] for key in both if key.startswith("laughw_")} == {"laughing"}
    assert (build / "merged" / "config.json").read_bytes() == (build / "main" / "config.json").read_bytes()
    # Too few recordings here to measure a tag: every strength stays 1 (tests of the measure: test_scripts_tools.py).
    assert json.loads((build / "whole" / "strengths.json").read_text()) == {}
    assert set(json.loads((build / "whole" / "strengths-summary.json").read_text())) == {"happy", "laughing", "whispers"}

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    shutil.copytree(build / "merged" / "annotations", new / "annotations")
    alone = [key for key in both if key.endswith("_only")]
    measured = {"happy_0001": 0.9, "laughw_0002": 0.75, **{key[:-5]: 1.25 + n / 8 for n, key in enumerate(alone[:2])}}
    (old / "strengths.json").write_text(json.dumps(measured))
    printed = run("laughter/strengths.py", old, new)
    assert json.loads((new / "strengths.json").read_text()) == {**measured, alone[0]: 1.25, alone[1]: 1.375}
    assert (new / "strengths.json").read_text() == json.dumps({**measured, alone[0]: 1.25, alone[1]: 1.375})
    assert printed == "6 strengths, 2 of them for cut rows\n"


def test_focus_words_are_read_off_the_recordings(built):
    build = built["Anna"].build
    focus = json.loads((build / "merged" / "focus.json").read_text())
    rows = by_id(build / "merged")
    assert list(focus) == list(rows)
    marked = 0
    for key, row in rows.items():
        chosen = iter(focus[key])
        span = next(chosen, None)
        for words in sentence_words(row["tokens"]):             # at most one word of every sentence, in their order
            if span is not None and tuple(span) in words:
                assert len(words) >= 2
                marked += 1
                span = next(chosen, None)
        assert span is None
    assert marked == sum(map(len, focus.values())) >= len(rows)  # the tone of the synthetic voice is always measurable
    assert f"'utterances': {len(rows)}, 'sentences': " in built["Anna"].printed


def test_the_quiet_chuckles_are_respelled(built):
    build = built["Anna"].build
    before, after = by_id(build / "merged"), by_id(build / "respelled")
    changed = syllables = 0
    for key, old in before.items():
        new = after[key]
        if key.startswith("laughing_") and "ха" in old["text"]:
            changed += 1
            syllables += old["text"].count("ха")
            check_row(new)
            assert new["text"] == old["text"].replace("ха", "хе") and new["durations"] == old["durations"]
            assert [(a, b) for a, b in zip(old["tokens"], new["tokens"]) if a != b] == [(A, E)] * old["text"].count("ха")
            assert new["path"] == old["path"] and new["frames"] == old["frames"]
        else:
            assert new == old                                   # written laughter stays "ха"
    assert changed == 5 and f"5 recordings respelled, {syllables} syllables ха -> хе, 0 could not be" in built["Anna"].printed
    for name in ("config.json", "styles.json", "focus.json", "strengths.json"):
        assert (build / "respelled" / name).read_bytes() == (build / "merged" / name).read_bytes()


def test_the_tags_own_laugh_is_cut_from_the_written_recordings(material, built):
    build, data = built["Anna"].build, built["Anna"].data
    before, after = by_id(build / "respelled"), by_id(data)
    root = feature_root(data)
    report = json.loads((data / "laughw-lead.json").read_text())
    stressed = {key: text for key, _, text in material.written}
    cut = 0
    assert list(after) == list(before)
    for key, old in before.items():
        new = after[key]
        if not key.startswith("laughw_") or key.endswith("_only") or stressed[key].startswith("Ха"):
            assert new == old
            continue
        cut += 1
        frames = old["durations"][0] - 2                        # the tag's laugh was labelled as the silence of the start
        assert frames >= 20 and new["durations"] == [2] + old["durations"][1:] and new["frames"] == old["frames"] - frames
        assert new["path"] == f"laughw-lead/{key}.pt"
        assert {k: v for k, v in new.items() if k not in ("path", "frames", "durations")} \
            == {k: v for k, v in old.items() if k not in ("path", "frames", "durations")}
        was, now = stored(root / old["path"]), stored(root / new["path"])
        assert torch.equal(now["mel"], was["mel"][frames:]) and torch.equal(now["wave"], was["wave"][frames * 256:])
    assert cut == report["cut"] == 9 and report["starts with its laughter"] == 5 and report["laughter alone"] == 3
    assert report["left out: the tag's laugh is inside the first word"] == [] and report["short already"] == 0
    assert report["frames cut"] == sum(before[key]["frames"] - after[key]["frames"] for key in before)
    for name in ("config.json", "styles.json", "focus.json", "strengths.json"):
        assert (data / name).read_bytes() == (build / "respelled" / name).read_bytes()

    # Report only: nothing is written. A first word far before the service's time for it means that the aligner
    # put the tag's laugh into that word: such a recording is left out.
    service = material.folder / "service-late"
    (service / "meta").mkdir(parents=True)
    for path in (built["Anna"].laugh_audio / "meta").iterdir():
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["id"] == "laughw_0002":
            meta["words"][0]["start"] += 0.5
        (service / "meta" / path.name).write_text(json.dumps(meta), encoding="utf-8")
    files = tree(root / "laughw-lead")
    printed = json.loads(run("laughter/cut_tag_laugh.py", build / "respelled", "-", service))
    assert printed["cut"] == 8 and len(printed["left out: the tag's laugh is inside the first word"]) == 1
    assert printed["left out: the tag's laugh is inside the first word"][0].startswith("laughw_0002 (")
    assert tree(root / "laughw-lead") == files


def test_the_data_folder_is_what_the_trainer_reads(built):
    for voice in VOICES:
        data = built[voice].data
        assert sorted(path.name for path in data.iterdir()) == ["annotations", "config.json", "focus.json",
                                                                 "laughw-lead.json", "strengths.json", "styles.json"]
        examples = open_all(data)
        rows = by_id(data)
        assert len(examples) == len(rows) == 48
        styles = ("happy", "laughing", "whispers")
        for key, example in examples.items():
            tag = key.split("_")[0].replace("laughw", "laughing")
            assert example["style_id"] == (styles.index(tag) + 1 if tag in styles else 0)
            assert example["voice_id"] == 2 + VOICES.index(voice) and example["strength_of_style"] == 1.0
            assert int(example["focus_marks"].sum()) > 0 or len(sentence_words(rows[key]["tokens"])[0]) < 2
            assert int(example["frame_counts"].sum()) == rows[key]["frames"] == len(example["mel_frames"])


def test_a_second_build_from_the_kept_features_gives_the_same_folder(material, built):
    data, build = built["Borys"].data, built["Borys"].build
    again = subprocess.run(**build_command(material, "Borys"))
    assert again.returncode == 0 and again.stdout.startswith(f"have {data}\n")  # a finished folder is left alone
    files = tree(data)
    notes = files.pop("annotations/annotations.json")
    # Without the folder, with other limits for the aligner: nothing is analysed, aligned or tracked again, the
    # limits are applied to the journal (no synthetic recording comes near them) and the laughter steps are redone.
    shutil.rmtree(data)
    again = subprocess.run(**build_command(material, "Borys", ALIGN_OPTIONS="--longest-sound-frames 150",
                                           LAUGH_ALIGN_OPTIONS="--longest-sound-frames 12 --slowest-sounds-per-second 3"))
    assert again.returncode == 0, again.stdout
    assert again.stdout.count("0 rows to align") == 6 and again.stdout.count("0 tracked now") == 2
    limits = {name: json.loads((build / name / "annotations" / "annotations.json").read_text())["limits"]
              for name in ("main", "written")}
    assert limits["main"] == {"max_weak_phone_fraction": 0.32, "min_token_probability": 0.42, "max_phone_frames": 150,
                              "min_vowel_voiced": 0.0, "min_phones_per_second": 4.0, "max_phones_per_second": 30.0}
    assert limits["written"] == {"max_weak_phone_fraction": 0.45, "min_token_probability": 0.35, "max_phone_frames": 12,
                                 "min_vowel_voiced": 0.0, "min_phones_per_second": 3.0, "max_phones_per_second": 30.0}
    rebuilt = tree(data)
    assert json.loads(rebuilt.pop("annotations/annotations.json")) == {**json.loads(notes), "limits": limits["main"]}
    assert rebuilt == files


# --- several voices ---------------------------------------------------------------------------------------------------

def test_two_voices_are_merged(material, built, merged):
    folder = merged.folder
    assert sorted(path.name for path in folder.iterdir()) == ["annotations", "config.json", "focus.json", "styles.json"]
    notes = {voice: json.loads((built[voice].data / "annotations" / "annotations.json").read_text()) for voice in VOICES}
    note = json.loads((folder / "annotations" / "annotations.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(sorted((voice, notes[voice]["fingerprint"]) for voice in VOICES)).encode()).hexdigest()
    assert list(note) == ["identity", "fingerprint", "complete", "acoustic_root"]
    assert note["identity"] == {"merged": [{"voice": voice, "fingerprint": notes[voice]["fingerprint"],
                                            "identity": notes[voice]["identity"]} for voice in VOICES]}
    assert note["fingerprint"] == fingerprint and note["complete"] is True
    root = Path(note["acoustic_root"])
    assert root == material.folder
    parts, texts = {}, {}
    for split in SPLITS:
        rows = records(folder / "annotations" / f"{split}.jsonl")
        sources = [row for voice in VOICES for row in rows_of(built[voice].data, split)]
        assert len(rows) == len(sources)
        for row, source in zip(rows, sources):                  # the voices one after the other, their rows in order
            voice = source["speaker"]
            assert row == {**source, "id": f"{source['id']}@{voice}", "annotation": fingerprint, "split": split,
                           "path": f"{voice}/data-build/main/features/{source['path']}"}
            assert list(row) == list(source)
            assert (root / row["path"]).is_file()
            assert parts.setdefault(source["id"], split) == split   # a line is in the same part for every voice
            assert texts.setdefault(row["text_hash"], split) == split   # and no text lies in two parts
    assert (folder / "config.json").read_bytes() == (built["Anna"].data / "config.json").read_bytes()
    for name in ("styles.json", "focus.json"):
        expected = {f"{key}@{voice}": value for voice in VOICES
                    for key, value in json.loads((built[voice].data / name).read_text()).items()}
        assert json.loads((folder / name).read_text()) == expected
        assert (folder / name).read_text() == json.dumps(expected, ensure_ascii=False, indent=0)
    assert "train: 28 rows {'Anna': (14, 0.01), 'Borys': (14, 0.01)}" in merged.printed
    assert "voices of the configuration: ['F2', 'M2', 'Anna', 'Borys'] | tags: 3 | features under" in merged.printed
    examples = open_all(folder)
    assert len(examples) == 96 and {example["voice_id"] for example in examples.values()} == {2, 3}


def test_every_voice_after_the_first_can_have_tags_of_its_own(material, built):
    folder = material.folder / "own-tags"
    printed = run("merge_voices.py", folder, built["Anna"].data, built["Borys"].data, "--own-tags")
    config = json.loads((folder / "config.json").read_text())
    assert config["style_names"] == ["happy", "laughing", "whispers", "happy@Borys", "laughing@Borys", "whispers@Borys"]
    assert config["voiceless_style_names"] == ["whispers", "whispers@Borys"]
    assert {key: value for key, value in config.items() if "style" not in key} \
        == {key: value for key, value in json.loads((built["Anna"].data / "config.json").read_text()).items() if "style" not in key}
    styles = json.loads((folder / "styles.json").read_text())
    for voice in VOICES:
        for key, tag in json.loads((built[voice].data / "styles.json").read_text()).items():
            assert styles[f"{key}@{voice}"] == (tag if voice == "Anna" else f"{tag}@Borys")
    assert "| tags: 6 |" in printed
    examples = open_all(folder)
    assert {example["style_id"] for key, example in examples.items() if key.endswith("@Borys")} == {0, 4, 5, 6}
    assert {example["style_id"] for key, example in examples.items() if key.endswith("@Anna")} == {0, 1, 2, 3}


def test_voices_that_do_not_fit_are_refused(material, built, tmp_path):
    def copy(voice, name):
        target = tmp_path / name
        shutil.copytree(built[voice].data, target)
        return target

    def rewrite(folder, split, change):
        path = folder / "annotations" / f"{split}.jsonl"
        rows = change(records(path))
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return rows

    anna = built["Anna"].data
    with pytest.raises(SystemExit, match="expected the recordings of one voice not seen yet"):
        run("merge_voices.py", tmp_path / "out", anna, anna)
    other = copy("Borys", "other-configuration")
    config = json.loads((other / "config.json").read_text())
    (other / "config.json").write_text(json.dumps({**config, "frame_limit": 2999}))
    with pytest.raises(SystemExit, match="the configurations differ"):
        run("merge_voices.py", tmp_path / "out", anna, other)
    unfinished = copy("Borys", "unfinished")
    notes = json.loads((unfinished / "annotations" / "annotations.json").read_text())
    (unfinished / "annotations" / "annotations.json").write_text(json.dumps({**notes, "complete": False}))
    with pytest.raises(SystemExit, match="incomplete"):
        run("merge_voices.py", tmp_path / "out", anna, unfinished)
    # A line that one voice holds out and the other trains on.
    moved = copy("Borys", "moved")
    rewrite(moved, "validation", lambda rows: rows[1:])
    held = records(built["Borys"].data / "annotations" / "validation.jsonl")[0]
    rewrite(moved, "train", lambda rows: rows + [held])
    with pytest.raises(SystemExit, match=f"{held['id']} is in validation for one voice and in train for Borys"):
        run("merge_voices.py", tmp_path / "out", anna, moved)
    # A text that lies in two parts under two ids.
    twice = copy("Borys", "twice")
    rewrite(twice, "train", lambda rows: rows + [{**held, "id": "another_0001"}])
    with pytest.raises(SystemExit, match="the text of another_0001 \\(Borys\\) is in validation and in train"):
        run("merge_voices.py", tmp_path / "out", anna, twice)
    assert not (tmp_path / "out").exists()                      # a refusal leaves nothing behind
    # A configuration with an unknown key, or without voice_names, is refused before anything is written.
    for name in ("first", "second"):
        folder = copy("Anna" if name == "first" else "Borys", name)
        config = json.loads((folder / "config.json").read_text())
        config["speakers"] = config.pop("voice_names")
        (folder / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="voice_names"):
        run("merge_voices.py", tmp_path / "renamed", tmp_path / "first", tmp_path / "second")
    assert not (tmp_path / "renamed").exists()


# --- the folder in use --------------------------------------------------------------------------------------------------

def test_the_trainer_takes_the_merged_folder(merged, tmp_path, capsys):
    folder = merged.folder
    flags = ["train", "--train", str(folder / "annotations" / "train.jsonl"), "--validation",
             str(folder / "annotations" / "validation.jsonl"), "--config", str(folder / "config.json"), "--styles",
             str(folder / "styles.json"), "--focus", str(folder / "focus.json"), "--output", str(tmp_path / "run"),
             "--steps", "2", *RUN]
    assert cli.main(flags) == 0
    lines = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert lines[-1]["step"] == 2 and (tmp_path / "run" / "inference.pt").is_file()
    stored_config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert stored_config["voice_names"] == ["F2", "M2", "Anna", "Borys"] and stored_config["has_focus_word"] is True
    capsys.readouterr()


def test_the_tags_are_told_from_the_sound_of_recordings_and_of_a_checkpoint(merged, tmp_path):
    folder = merged.folder
    config = Config.from_dict(json.loads((folder / "config.json").read_text()))
    torch.manual_seed(0)
    side = lively(ModelSide(config)).eval()
    with torch.no_grad():
        side.model.timing_stage.readout.bias.copy_(torch.tensor([1.8, 0.0]))    # sounds long enough to be measured
    write_container(tmp_path / "model.pt", side.model, step=7)
    printed = run("style_classifier.py", "--annotations", folder / "annotations", "--styles", folder / "styles.json",
                  "--checkpoint", tmp_path / "model.pt", "--voice", "Anna", "--texts", 3, "--output", tmp_path / "report",
                  "--groups")
    result = json.loads((tmp_path / "report" / "classifier.json").read_text())
    assert list(result) == ["tags", "recordings", "chance", "recordings_accuracy", "recordings_per_tag",
                            "recordings_confusion", "recordings_accuracy_by_group", "share_of_recorded_change", "step",
                            "strength", "model_clips", "model_accuracy", "model_per_tag", "model_confusion"]
    assert result["tags"] == ["none", "happy", "laughing", "whispers"] and result["chance"] == 0.25
    assert result["recordings"] == 14                           # the training recordings of the one voice
    assert np.array(result["recordings_confusion"]).sum() == 14
    assert list(result["recordings_accuracy_by_group"]) == ["timbre", "melody", "loudness", "timing",
                                                            "all but melody and loudness"]
    # Three held-out texts under "none" and every tag; the model's frames are those of its audio.
    assert result["model_clips"] == 12 and np.array(result["model_confusion"]).sum() == 12
    assert result["step"] == 7 and result["strength"] == 1.0
    assert list(result["share_of_recorded_change"]) == ["timbre", "melody", "loudness", "timing"]
    assert list(result["share_of_recorded_change"]["timbre"]) == ["all", "happy", "laughing", "whispers"]
    assert "step 7, strength 1.0: the tag of the model's speech is named right for" in printed
