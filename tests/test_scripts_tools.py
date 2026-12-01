"""The scripts of scripts/ one by one, on small made-up material (the whole build of a voice: test_scripts_voice.py)."""

import csv
import hashlib
import itertools
import json
import re
import runpy
import subprocess

import numpy as np
import pytest
import torch

import scriptkit
from scriptkit import ROOT, SCRIPTS, records, run
from liltts import cli
from liltts.config import Config, data_config
from liltts.dataset import SpeechDataset
from liltts.features import acoustic_fingerprint
from liltts.network import choose_focus_words
from liltts.recogniser import SYMBOL_LABEL
from liltts.text import (CLOSING_IDS, SOUNDING_IDS, SYMBOL_ID, SYMBOLS, VOWEL_IDS, frontend_fingerprint, phonemize,
                        sentence_words)

SPLITS = ("train", "validation", "test")
LAUGHTER_STEPS = ("count_bursts.py", "written_manifest.py", "voice.py", "unwritten_rows.py", "crop_start.py",
                  "written_rows.py", "merge.py", "strengths.py", "respell.py", "cut_tag_laugh.py")
DATA_SCRIPTS = ("build_emotion_dataset.py", "build_uk_dataset.py", "build_focus_labels.py", "build_style_strengths.py",
                "merge_voices.py", "fit_aligner_labels.py", "style_classifier.py",
                *(f"laughter/{name}" for name in LAUGHTER_STEPS))


def ids_of(symbols):
    return [SYMBOL_ID[symbol] for symbol in symbols.split()]


# --- words and sentences, focus words ------------------------------------------------------------------------------

def test_words_and_sentences_are_those_of_the_focus_stage(rows):
    ids = ids_of("<bos> p r ɪ ʋʲ i t , <sp> s ʋʲ i t ! <sp> j ɑ k <sp> t ɪ ? <eos>")
    assert sentence_words(ids) == [[(1, 7), (9, 13)], [(15, 18), (19, 21)]]
    # A closing mark with no word before it closes nothing; the unknown sound is a word; a last word needs no mark.
    assert sentence_words(ids_of("<bos> . ! t ɑ k … . <unk> <eos>")) == [[(3, 6)], [(8, 9)]]
    assert sentence_words(ids_of("t ɑ k")) == [[(0, 3)]]
    assert sentence_words(ids_of("<bos> , — <eos>")) == [] and sentence_words([]) == []
    for row in rows + [ids_of("<bos> t ɑ k . <sp> nʲ i . <eos>")]:
        sentences = sentence_words(row)
        for pick in (0, -1):                                    # the stage marks the word its scores single out
            scores, expected = torch.zeros(1, len(row) + 2), torch.zeros(1, len(row) + 2, dtype=torch.long)
            for words in sentences:
                first, stop = words[pick]
                scores[0, first:stop] = 1.0
                if len(words) >= 2:
                    expected[0, first:stop] = 1
            padded = torch.tensor([row + [0, 0]])
            sounding = torch.tensor([[n in SOUNDING_IDS for n in padded[0].tolist()]])
            closing = torch.tensor([[n in CLOSING_IDS for n in padded[0].tolist()]])
            assert torch.equal(choose_focus_words(scores, sounding, closing, torch.tensor([len(row)])), expected)


def test_the_focus_word_is_the_one_with_the_highest_stressed_vowel():
    focus_words = runpy.run_path(str(SCRIPTS / "build_focus_labels.py"))["focus_words"]
    spoken = phonemize("Маˈма миˈла раˈму. Так. Тут і там", auto_stress=False)
    tokens, stress = spoken.ids, spoken.stress
    words = [word for sentence in sentence_words(tokens) for word in sentence]
    assert len(words) == 7 and [len(sentence) for sentence in sentence_words(tokens)] == [3, 1, 3]
    durations = [3 if n in SOUNDING_IDS else 1 for n in tokens]
    starts = np.cumsum([0] + durations[:-1])

    def tracks(heights, voiceless=()):
        """Pitch per frame: every vowel of word ``w`` at ``heights[w]``, the stressed one 0.1 higher."""
        pitch, voiced = torch.zeros(sum(durations)), torch.zeros(sum(durations), dtype=torch.bool)
        for number, (first, stop) in enumerate(words):
            for position in range(first, stop):
                if tokens[position] in VOWEL_IDS and number not in voiceless:
                    frames = slice(int(starts[position]), int(starts[position]) + durations[position])
                    pitch[frames] = heights[number] + 0.1 * stress[position]
                    voiced[frames] = True
        return pitch, voiced

    # One word of every sentence of two words or more; "Так." alone gets none.
    assert focus_words(tokens, stress, durations, *tracks([0.1, 0.5, 0.2, 0.9, 0.3, 0.2, 0.1])) == [list(words[1]), list(words[4])]
    assert focus_words(tokens, stress, durations, *tracks([0.7, 0.5, 0.2, 0.9, 0.0, 0.2, 0.4])) == [list(words[0]), list(words[6])]
    # The stressed vowel decides, not a higher unstressed one: here the unstressed "а" of "мама" is the highest sound.
    pitch, voiced = tracks([0.1, 0.3, 0.2, 0, 0, 0, 0])
    last_vowel = [position for position in range(*words[0]) if tokens[position] in VOWEL_IDS][-1]
    pitch[int(starts[last_vowel]):int(starts[last_vowel]) + 3] = 2.0
    assert focus_words(tokens, stress, durations, pitch, voiced)[0] == list(words[1])
    # A word whose vowels have no voice cannot be judged; with one measurable word left a sentence gets no focus.
    assert focus_words(tokens, stress, durations, *tracks([0.1, 0.5, 0.2, 0, 0.3, 0.2, 0.1], voiceless=(1,)))[0] == list(words[2])
    assert focus_words(tokens, stress, durations, *tracks([0.1, 0.5, 0.2, 0, 0.3, 0.2, 0.1], voiceless=(1, 2, 4, 5))) == []


# --- input manifests of a tagged voice ------------------------------------------------------------------------------

TAGGED = [(f"{tag}_{n:04d}", tag, f"{first.capitalize()} {tag} {n}, тут і там.")
          for tag, first in (("neutral", "маˈма"), ("happy", "таˈто"), ("sad", "ліˈто")) for n in range(1, 5)]
TAGGED += [("whispers_0001", "whispers", TAGGED[0][2]), ("whispers_0002", "whispers", TAGGED[6][2])]


def service_folder(folder, lines, **changes):
    """What the service client leaves behind, as far as the manifest builder reads it."""
    folder.mkdir()
    rows = []
    for key, tag, text in lines:
        plain = text.replace("ˈ", "")
        words = len(plain.replace(",", "").replace(".", "").split())
        rows.append({"id": key, "tag": tag, "text": plain, "audio_file": f"audio/{key}.wav", "seconds": 2.0, "words": words,
                     "words_in_text": words, **changes.get(key, {})})
    (folder / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), "utf-8")
    return folder


@pytest.fixture
def tagged(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"voice_names": ["F2", "M2"], "frame_limit": 900}), encoding="utf-8")
    return base, scriptkit.write_table(tmp_path / "texts.tsv", TAGGED)


def test_tagged_manifests_from_the_recordings_that_were_kept(tagged, tmp_path):
    base, texts = tagged
    audio = service_folder(tmp_path / "audio", TAGGED + [("happy_0099", "happy", "Цьоˈго в табліˈці немаˈ.")], **{
        "happy_0001": {"seconds": None}, "happy_0002": {"seconds": 0.5}, "sad_0001": {"words": 3},
        "sad_0002": {"seconds": 0.9}, "neutral_0001": {"seconds": 31.0}})
    common = ["--audio", audio, "--texts", texts, "--voice", "Anna", "--base-config", base, "--heldout-per-tag", 1,
              "--twin-tags", "whispers", "--unvoiced-tags", "whispers", "--max-rate", 12]
    printed = run("build_emotion_dataset.py", *common, "--output", tmp_path / "data")
    summary = json.loads((tmp_path / "data" / "summary.json").read_text())
    assert json.loads(printed) == summary
    assert summary["dropped"] == {"happy: length": 1, "happy: no audio length": 1, "happy: no stressed text": 1,
                                  "neutral: length": 1, "sad: rate": 1, "sad: word count": 1}
    assert (summary["voice"], summary["styles"], summary["plain_tags"]) == ("Anna", ["happy", "sad", "whispers"], ["neutral"])
    manifests = {split: records(tmp_path / "data" / "manifests" / f"{split}.jsonl") for split in SPLITS}
    assert summary["clips"] == {split: len(rows) for split, rows in manifests.items()}
    assert summary["hours"] == {split: round(2.0 * len(rows) / 3600, 3) for split, rows in manifests.items()}
    assert summary["train_per_tag"] == {"neutral": 1, "whispers": 1}
    kept = {row["id"]: split for split, rows in manifests.items() for row in rows}
    assert sorted(kept) == sorted(key for key, _, _ in TAGGED if key not in ("happy_0001", "happy_0002", "sad_0001", "sad_0002",
                                                                              "neutral_0001"))
    # One line of every tag in each held-out part, chosen by the seed among the recordings that were kept.
    for split in ("validation", "test"):
        assert [row["style"] for row in manifests[split]][:3] == ["neutral", "happy", "sad"]
    # A whisper goes where the line of the same text is; the text of whispers_0001 was not kept, so it is trained on.
    assert kept["whispers_0001"] == "train" and kept["whispers_0002"] == kept["happy_0003"] != "train"
    texts_home = {row["text"]: split for split, rows in manifests.items() for row in rows if row["style"] != "whispers"}
    for split, rows in manifests.items():
        for row in rows:
            assert row["audio"] == str((audio / "audio" / f"{row['id']}.wav").resolve()) and row["seconds"] == 2.0
            if row["style"] == "whispers":
                assert split == texts_home.get(row["text"], "train")
    config = json.loads((tmp_path / "data" / "config.json").read_text())
    assert config == {"voice_names": ["F2", "M2", "Anna"], "frame_limit": 900, "style_names": ["happy", "sad", "whispers"],
                      "voiceless_style_names": ["whispers"]}        # no focus word unless asked for
    assert data_config(tmp_path / "data" / "config.json").voiceless_style_names == ("whispers",)
    assert not (tmp_path / "data" / "split.json").exists()
    styles = json.loads((tmp_path / "data" / "styles.json").read_text())
    assert styles == {key: key.split("_")[0] for key in kept if not key.startswith("neutral")}

    # The same seed gives the same files; another seed holds out other lines.
    run("build_emotion_dataset.py", *common, "--output", tmp_path / "again")
    run("build_emotion_dataset.py", *common, "--output", tmp_path / "other", "--seed", 7)
    def held(name):
        return [row["id"] for split in ("validation", "test") for row in records(tmp_path / name / "manifests" / f"{split}.jsonl")]
    for split in SPLITS:
        assert (tmp_path / "again" / "manifests" / f"{split}.jsonl").read_bytes() \
            == (tmp_path / "data" / "manifests" / f"{split}.jsonl").read_bytes()
    assert held("other") != held("data") and sorted(held("other")) != sorted(held("data"))


def test_held_out_lines_from_the_table_of_texts(tagged, tmp_path):
    """--split-by-table: what is held out does not depend on which recordings a voice kept."""
    base, texts = tagged
    tables = {}
    for voice, lost in (("Anna", {}), ("Borys", {"happy_0003": {"seconds": None}, "neutral_0002": {"words": 0}})):
        audio = service_folder(tmp_path / f"audio-{voice}", TAGGED, **lost)
        run("build_emotion_dataset.py", "--audio", audio, "--texts", texts, "--voice", voice, "--voices", "Anna,Borys",
            "--base-config", base, "--heldout-per-tag", 1, "--twin-tags", "whispers", "--split-by-table", "--focus",
            "--tag-order", "sad,neutral,whispers,happy", "--output", tmp_path / voice)
        tables[voice] = (tmp_path / voice / "split.json").read_text()
        assert (tmp_path / voice / "split.json").read_text() == json.dumps(json.loads(tables[voice]), ensure_ascii=False, indent=0)
        config = json.loads((tmp_path / voice / "config.json").read_text())
        assert config == {"voice_names": ["F2", "M2", "Anna", "Borys"], "frame_limit": 900,
                          "style_names": ["sad", "whispers", "happy"], "has_focus_word": True}
        table = json.loads(tables[voice])
        assert sorted(table.values()) == ["test"] * 3 + ["validation"] * 3
        for split in SPLITS:
            for row in records(tmp_path / voice / "manifests" / f"{split}.jsonl"):
                if row["style"] != "whispers":
                    assert table.get(row["id"], "train") == split
    assert tables["Anna"] == tables["Borys"]
    kept = {voice: {row["id"] for split in SPLITS for row in records(tmp_path / voice / "manifests" / f"{split}.jsonl")}
            for voice in tables}
    assert kept["Anna"] - kept["Borys"] == {"happy_0003", "neutral_0002"}


def test_tagged_manifests_that_cannot_be_built(tagged, tmp_path):
    base, texts = tagged
    audio = service_folder(tmp_path / "audio", TAGGED)
    common = ["--audio", audio, "--texts", texts, "--output", tmp_path / "data", "--heldout-per-tag", 1]
    with pytest.raises(SystemExit, match="the same text occurs twice"):         # the whispers were not named as twins
        run("build_emotion_dataset.py", *common, "--voice", "Anna", "--base-config", base)
    common += ["--twin-tags", "whispers"]
    with pytest.raises(SystemExit, match="--tag-order names"):
        run("build_emotion_dataset.py", *common, "--voice", "Anna", "--base-config", base, "--tag-order", "neutral,happy")
    with pytest.raises(SystemExit, match="--voices must name --voice"):
        run("build_emotion_dataset.py", *common, "--voice", "Anna", "--base-config", base, "--voices", "Borys,Vira")
    with pytest.raises(SystemExit, match="must have neither these voices nor style tags"):
        run("build_emotion_dataset.py", *common, "--voice", "M2", "--base-config", base)
    styled = tmp_path / "styled.json"
    styled.write_text(json.dumps({"voice_names": ["F2"], "style_names": ["happy"]}))
    with pytest.raises(SystemExit, match="must have neither these voices nor style tags"):
        run("build_emotion_dataset.py", *common, "--voice", "Anna", "--base-config", styled)


# --- input manifests of the read corpus --------------------------------------------------------------------------------

def test_manifests_of_the_read_corpus(tmp_path):
    words = ["мама", "тато", "мила", "раму", "добре", "сонце", "літо", "зима", "вода", "ноги", "руки", "луна", "риба", "нива"]

    def bucket(plain):
        return int(hashlib.sha256(re.sub(r"[^\w]", "", plain.lower()).encode()).hexdigest()[:8], 16) % 1000

    sentences = (" ".join(pick) + "." for pick in itertools.permutations(words, 4))
    found = {"validation": [], "test": [], "train": []}
    for plain in sentences:
        part = "validation" if bucket(plain) < 10 else "test" if bucket(plain) < 20 else "train"
        if len(found[part]) < 2:
            found[part].append(plain)
        if all(len(part) == 2 for part in found.values()):
            break
    root = tmp_path / "corpus" / "reader"
    (root / "wavs").mkdir(parents=True)
    (root / "Borys K").mkdir()
    (root / "scripts").mkdir()
    (tmp_path / "corpus" / "read_scripts" / "Anna").mkdir(parents=True)
    (tmp_path / "corpus" / "read_scripts" / "Anna" / "Anna.txt").write_text("Було п’ять хвилин. П'ять!", encoding="utf-8")
    (root / "scripts" / "stressified_words_from_ds.txt").write_text(
        "спокій|споˈкій\nколи|колиˈ\nнебудь|неˈбудь\nБуло|Булоˈ\nне слово\nхиба|хиˈбна\n", encoding="utf-8")
    lines, number = [], 0

    def line(path, plain, seconds, stressed=None, size=1000):
        (root / path).write_bytes(b"R" * size)
        lines.append(f"{path}|1|{plain}|{seconds}|{stressed or plain}")

    for part in ("train", "validation", "test"):
        for plain in found[part]:
            number += 1
            line(f"wavs/Anna_segment_{number}.wav", plain, 1.6)
            line(f"Borys K/segment_{number}.wav", plain, 1.6)
    line("wavs/Anna_segment_50.wav", "Було пять хвилин, спокій. Коли-небудь зявляється хиба.", 4.0,
         "Було пяˈть хвилиˈн, спокій. колиˈ-небудь зявляˈється хиба.")
    line("wavs/Anna_segment_51.wav", "Надто довгий запис цього речення.", 25.0)
    line("wavs/Anna_segment_52.wav", "Надто швидко сказане довге речення про все на світі.", 1.5)
    line("wavs/Anna_segment_53.wav", "Запис без жодного звуку всередині.", 2.5, size=44)
    line("wavs/Anna_segment_54.wav", "Тут є цифра 7 і більше нічого.", 2.0)
    lines.append("wavs/none.wav|1|three fields only")
    (root / "reader_ds_with_stress_and_wavs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    printed = run("build_uk_dataset.py", "--root", root, "--output", tmp_path / "data", "--heldout-per-speaker", 1)
    summary = json.loads((tmp_path / "data" / "summary.json").read_text(encoding="utf-8"))
    assert json.loads(printed) == summary and list(summary) == ["speakers", "repairs", "splits"]
    assert summary["speakers"] == ["Anna", "Borys K"]
    repairs = summary["repairs"]
    assert (repairs["bad_line"], repairs["drop_duration"], repairs["drop_rate"], repairs["drop_empty_wav"]) == (1, 1, 1, 1)
    assert (repairs["has_digits"], repairs["stress_dictionary_words"], repairs["apostrophe_words_in_scripts"]) == (1, 4, 1)
    assert (repairs["apostrophe_from_scripts"], repairs["apostrophe_from_lexicon"], repairs["stress_from_dictionary"]) == (1, 1, 3)
    manifests = {split: records(tmp_path / "data" / f"{split}.jsonl") for split in SPLITS}
    for split, rows in manifests.items():
        for row in rows:
            assert list(row) == ["id", "text", "voice_id", "audio", "seconds", "split"] and row["split"] == split
            assert row["audio"].startswith(str(root)) and row["voice_id"] in ("Anna", "Borys K")
    # A held-out sentence is in no other part, whoever reads it; one line a voice is held out here.
    for split in ("validation", "test"):
        assert [row["voice_id"] for row in manifests[split]] == ["Anna", "Borys K"]
        assert {row["text"] for row in manifests[split]} <= set(found[split])
    assert {row["text"] for row in manifests["train"]} >= set(found["train"])
    assert not {row["text"] for row in manifests["train"]} & set(found["validation"] + found["test"])
    assert summary["splits"]["train"] == {"clips": len(manifests["train"]), "hours": 0.0}
    ids = {row["id"]: row for rows in manifests.values() for row in rows}
    assert "Anna_segment_1" in ids and "Borys_K_r2_1" in ids and "Anna_segment_54" in ids
    # Apostrophes come back from the read scripts, then from the lexicon; words with a mark attached get their stress.
    assert ids["Anna_segment_50"]["text"] == "Булоˈ п'яˈть хвилиˈн, споˈкій. колиˈ-неˈбудь з'являˈється хиба."
    assert ids["Anna_segment_50"]["seconds"] == 4.0
    # The configuration of the voices that were found, under the present key names.
    config = json.loads((tmp_path / "data" / "config.json").read_text(encoding="utf-8"))
    assert config == Config(voice_names=("Anna", "Borys K")).to_dict() and config["voice_names"] == ["Anna", "Borys K"]
    assert (tmp_path / "data" / "config.json").read_text(encoding="utf-8") == json.dumps(config, ensure_ascii=False, indent=1) + "\n"
    assert data_config(tmp_path / "data" / "config.json").voice_names == ("Anna", "Borys K")
    # Only some voices.
    run("build_uk_dataset.py", "--root", root, "--output", tmp_path / "one", "--voices", "Borys K")
    assert {row["voice_id"] for row in records(tmp_path / "one" / "train.jsonl")} == {"Borys K"}
    assert json.loads((tmp_path / "one" / "config.json").read_text(encoding="utf-8"))["voice_names"] == ["Borys K"]


# --- the label table of the recogniser ----------------------------------------------------------------------------------

def test_labels_are_fitted_to_the_sounds_of_prepared_recordings(corpus, features, stand_in, tmp_path):
    output = tmp_path / "labels.json"
    printed = run("fit_aligner_labels.py", "--features", features, "--splits", "validation", "test", "--config",
                  corpus.config_path, "--device", "cpu", "--output", output)
    report = json.loads(output.read_text(encoding="utf-8"))
    rows = [row for split in ("validation", "test") for row in records(features / f"{split}.jsonl")]
    counts = {}
    for row in rows:
        for symbol in phonemize(row["text"], auto_stress=False).symbols:
            if SYMBOL_ID[symbol] in SOUNDING_IDS:
                counts[symbol] = counts.get(symbol, 0) + 1
    assert {symbol: entry["count"] for symbol, entry in report.items()} == counts
    assert [entry["count"] for entry in report.values()] == sorted(counts.values(), reverse=True)
    for symbol, entry in report.items():
        assert list(entry) == ["count", "current", "current_p", "best"] and len(entry["best"]) == 4
        # The stand-in emits the label of the table in the first frame of every sound: that label is the best one.
        assert entry["current"] == SYMBOL_LABEL[symbol] == entry["best"][0][0]
        assert entry["current_p"] == entry["best"][0][1] > 0.3
    assert len(printed.splitlines()) == len(report) and stand_in.calls >= len(rows)
    assert output.read_text(encoding="utf-8").endswith("}\n")
    # Fewer recordings, the default configuration.
    run("fit_aligner_labels.py", "--features", features, "--splits", "test", "--limit", 1, "--device", "cpu", "--output",
        tmp_path / "one.json")
    one = json.loads((tmp_path / "one.json").read_text(encoding="utf-8"))
    assert sum(entry["count"] for entry in one.values()) \
        == sum(SYMBOL_ID[s] in SOUNDING_IDS for s in phonemize(records(features / "test.jsonl")[0]["text"], auto_stress=False).symbols)


# --- how strongly a recording carries its tag -------------------------------------------------------------------------------

STYLED = {"voice_names": ["Anna"], "style_names": ["happy", "calm", "rare", "whispers"], "voiceless_style_names": ["whispers"],
          "frame_shift_samples": 8}


@pytest.fixture(scope="module")
def styled(tmp_path_factory):
    """A data folder made by hand: "happy" recordings differ from the plain ones by a spectral change of varying
    size, "calm" ones by a change of one size, whispers have no voice, and of "rare" there are only five."""
    folder = tmp_path_factory.mktemp("styled")
    features = folder / "features"
    (folder / "annotations").mkdir()
    (folder / "config.json").write_text(json.dumps(STYLED), encoding="utf-8")
    config = data_config(folder / "config.json")
    spoken = phonemize("Маˈма миˈла раˈму.", auto_stress=False)
    durations = [3 if n in SOUNDING_IDS else 2 * (position in (0, len(spoken) - 1)) for position, n in enumerate(spoken.ids)]
    frames = sum(durations)
    sounding = torch.tensor(np.repeat([n in SOUNDING_IDS for n in spoken.ids], durations))
    vowel = torch.tensor(np.repeat([n in VOWEL_IDS for n in spoken.ids], durations))
    generator = torch.Generator().manual_seed(5)
    bright = 1.5 * torch.tensor([1.0, -1.0] * 40)                # brighter and duller bands in turn: no change of level
    dark = 1.5 * torch.tensor([1.0, 1.0, -1.0, -1.0] * 20)
    plan = {"train": [("none", 60), ("happy", 60), ("calm", 55), ("rare", 5), ("whispers", 10)],
            "validation": [("none", 2), ("happy", 4)], "test": [("happy", 3), ("calm", 2)]}
    styles, sizes = {}, {}
    for split, groups in plan.items():
        (features / split).mkdir(parents=True)
        rows = []
        for tag, count in groups:
            for n in range(count):
                key = f"{tag}_{split}_{n:03d}"
                size = float(torch.empty(1).uniform_(0.4, 1.6, generator=generator)) if tag == "happy" else 1.0
                mel = torch.randn(frames, 80, generator=generator) - 5.0
                pitch = 0.05 * torch.randn(frames, generator=generator)
                if tag == "happy":
                    mel[vowel] += size * bright
                    pitch += 0.2 * size
                elif tag == "calm":
                    mel[vowel] += dark
                voiced = sounding & (tag != "whispers")
                prosody = torch.stack((pitch * voiced, voiced.float(), -3.0 + 0.3 * torch.randn(frames, generator=generator)), 1)
                torch.save({"wave": torch.zeros(frames * 8), "mel": mel, "prosody": prosody, "speaker": 0},
                           features / split / f"{key}.pt")
                rows.append({"id": key, "split": split, "speaker": "Anna", "text": "Маˈма миˈла раˈму.",
                             "text_hash": hashlib.sha256("Маˈма миˈла раˈму.".encode()).hexdigest(),
                             "path": f"{split}/{key}.pt", "frames": frames, "symbols": " ".join(spoken.symbols),
                             "tokens": spoken.ids, "stress": spoken.stress, "durations": durations, "unknown": [], "qc": {},
                             "provenance": {"dataset_revision": "by-hand"}, "acoustic": acoustic_fingerprint(config),
                             "frontend": frontend_fingerprint(), "annotation": "made-by-hand"})
                if tag != "none":
                    styles[key] = tag
                    sizes[key] = size
        (folder / "annotations" / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (folder / "annotations" / "annotations.json").write_text(json.dumps(
        {"identity": {"made": "by hand"}, "fingerprint": "made-by-hand", "complete": True, "acoustic_root": str(features)}))
    (folder / "styles.json").write_text(json.dumps(styles), encoding="utf-8")
    return folder, sizes


def test_tag_strengths_are_measured_along_the_direction_of_the_tag(styled):
    folder, sizes = styled
    printed = run("build_style_strengths.py", "--data", folder)
    strengths = json.loads((folder / "strengths.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "strengths-summary.json").read_text(encoding="utf-8"))
    # Only the tag whose recordings differ in strength gets numbers, in every part of the data.
    happy = [key for key in sizes if key.startswith("happy_")]
    assert sorted(strengths) == sorted(happy) and len(happy) == 67
    assert (folder / "strengths.json").read_text(encoding="utf-8") == json.dumps(strengths)
    values = np.array([strengths[key] for key in happy])
    assert values.min() >= 0.3 and values.max() <= 2.0 and all(round(value, 3) == value for value in values)
    assert np.corrcoef(values, [sizes[key] for key in happy])[0, 1] > 0.97
    held_out = [key for key in happy if "_train_" not in key]
    assert np.corrcoef([strengths[key] for key in held_out], [sizes[key] for key in held_out])[0, 1] > 0.9
    assert abs(np.mean([strengths[key] for key in happy if "_train_" in key]) - 1.0) < 0.05   # the average recording is at 1
    assert list(summary) == ["happy", "calm", "rare", "whispers"]
    assert list(summary["happy"]) == ["clips", "p5", "p50", "p95", "spread"] and summary["happy"]["clips"] == 60
    assert 0.3 <= summary["happy"]["p5"] < summary["happy"]["p50"] < summary["happy"]["p95"] <= 2.0
    assert 0.2 < summary["happy"]["spread"] < 0.5                 # the sizes were drawn between 0.4 and 1.6
    assert summary["calm"]["fixed"] == "its spread is that of untagged speech" and summary["calm"]["spread"] < 0.1
    assert summary["rare"] == {"fixed": "too few measurable recordings"}
    assert summary["whispers"] == {"fixed": "spoken without voice"}
    assert printed.splitlines()[0] == "tag         clips    p5   p50   p95   spread beyond untagged speech"
    assert printed.splitlines()[-1] == "67 utterances with a strength; the rest count as 1"
    # The file is one the dataset takes.
    config = data_config(folder / "config.json")
    for split in SPLITS:
        data = SpeechDataset(folder / "annotations" / f"{split}.jsonl", config, keep_in_memory=False,
                             style_file=folder / "styles.json", strength_file=folder / "strengths.json")
        for index, row in enumerate(data.rows):
            assert data[index]["strength_of_style"] == strengths.get(row["id"], 1.0)
    # A tag has to spread further than this limit to be measured.
    printed = run("build_style_strengths.py", "--data", folder, "--min-spread", 0.6)
    assert json.loads((folder / "strengths.json").read_text(encoding="utf-8")) == {}
    assert printed.splitlines()[-1] == "0 utterances with a strength; the rest count as 1"
    run("build_style_strengths.py", "--data", folder)


def test_the_tag_is_told_from_the_sound_of_the_recordings(styled, tmp_path):
    folder, _ = styled
    printed = run("style_classifier.py", "--annotations", folder / "annotations", "--styles", folder / "styles.json",
                  "--output", tmp_path / "report", "--groups")
    result = json.loads((tmp_path / "report" / "classifier.json").read_text(encoding="utf-8"))
    assert list(result) == ["tags", "recordings", "chance", "recordings_accuracy", "recordings_per_tag",
                            "recordings_confusion", "recordings_accuracy_by_group"]
    assert result["tags"] == ["none", "happy", "calm", "rare", "whispers"] and result["chance"] == 0.2
    assert result["recordings"] == 180                           # the whispers have too little voice to be measured
    confusion = np.array(result["recordings_confusion"])
    assert confusion.sum(1).tolist() == [60, 60, 55, 5, 0] and result["recordings_accuracy"] == round(confusion.trace() / 180, 3)
    # The two tags with a sound of their own are named right in recordings the classifier has not seen. (Plain
    # recordings are not: "rare" sounds like them, and 257 features of 180 recordings leave room for chance.)
    assert result["recordings_per_tag"]["happy"] > 0.9 and result["recordings_per_tag"]["calm"] > 0.9
    assert result["recordings_per_tag"] == {tag: round(float(confusion[i, i]) / max(int(confusion[i].sum()), 1), 2)
                                            for i, tag in enumerate(result["tags"])}
    # The made-up tags differ in the spectrum of the vowels and, for one of them, in pitch; not in loudness or timing.
    by_group = result["recordings_accuracy_by_group"]
    assert list(by_group) == ["timbre", "melody", "loudness", "timing", "all but melody and loudness"]
    assert min(by_group["timbre"], by_group["melody"]) > max(by_group["loudness"], by_group["timing"]) + 0.2
    assert printed.startswith("recordings: the tag is named right for ")


# --- the scripts as files ----------------------------------------------------------------------------------------------

def test_the_build_script_calls_commands_that_exist():
    path = SCRIPTS / "build_emotion_data.sh"
    checked = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    called = re.findall(r"python (scripts/[\w/]+\.py)", text)
    assert len(called) >= 15 and all((ROOT / name).is_file() for name in called)
    assert {name.rsplit("/", 1)[1] for name in called if "/laughter/" in name} == set(LAUGHTER_STEPS)
    subcommands = cli.build_parser()._subparsers._group_actions[0].choices
    commands = re.findall(r"python -m liltts (\w+)((?: +(?:--[\w-]+|\"[^\"]*\"|\$\w+|[\w.-]+))*)", text)
    assert [name for name, _ in commands] == ["prepare", "annotate", "prepare", "annotate"]
    for name, arguments in commands:
        flags = re.findall(r"--[\w-]+", arguments)
        assert flags and set(flags) <= set(subcommands[name]._option_string_actions), (name, flags)
    assert "export LILTTS_AUTO_STRESS=0" in text


def test_every_data_script_compiles_and_names_files_that_exist():
    for path in [SCRIPTS / name for name in DATA_SCRIPTS] + [SCRIPTS / "build_emotion_data.sh", ROOT / "README.md"]:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            compile(text, str(path), "exec")
        for name in set(re.findall(r"scripts/[\w/]+\.(?:py|sh)\b", text)):
            assert (ROOT / name).is_file(), f"{path.name} names {name}"
        for command in set(re.findall(r"(?:python -m liltts|\bliltts) (prepare|annotate|train|speak|evaluate)\b", text)):
            assert command in cli.build_parser()._subparsers._group_actions[0].choices


def test_the_text_tables_are_read_by_the_scripts_and_by_the_front_end(tmp_path):
    laugh, tags = re.compile(r"^ха(-ха)*$", re.IGNORECASE), {}
    for name, lines in (("emotion.tsv", 5600), ("laughter.tsv", 245)):
        with open(ROOT / "texts" / name, encoding="utf-8", newline="") as source:
            rows = [row for row in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)]
        assert rows[0] == ["id", "tag", "text", "stressed"] and len(rows) == lines + 1
        assert all(len(row) == 4 for row in rows) and len({row[0] for row in rows}) == len(rows)
        for key, tag, text, stressed in rows[1:]:
            tags.setdefault(name, set()).add(tag)
            assert stressed.replace("ˈ", "") == text
            spoken = phonemize(stressed, auto_stress=False)     # every line can be read, with sounds of the inventory
            assert not spoken.unknown and len(spoken) <= 512
            if name == "laughter.tsv":                          # one written laughter a line, as the laughter steps expect
                items = ["".join(c for c in item if c.isalpha() or c == "-").strip("-") for item in text.split()]
                assert key.startswith("laughw_") and sum(bool(laugh.match(item)) for item in items) == 1
    assert tags["laughter.tsv"] == {"laughing"}
    assert tags["emotion.tsv"] == {"neutral", "excited", "angry", "happy", "annoyed", "sad", "surprised", "thoughtful", "curious",
                                   "whispers", "shouting", "sarcastic", "laughing"}
