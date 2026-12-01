import io
import json
import shutil

import numpy as np
import pytest
import torch

import datakit
from liltts import cli
from liltts.annotate import (DEFAULT_LIMITS, EARLIER_FRONTEND, KNOWN_FRONTENDS, annotate, duration_statistics,
                            probe_summary, quantiles, rejection_codes, split_summary, voicing_flips)
from liltts.alignment import method_record
from liltts.features import acoustic_fingerprint
from liltts.records import file_hash, read_record, read_records, record_hash, text_hash, write_record
from liltts.refine import FrameClassifier, fold_of, refine_counts, retime, symbol_class
from liltts.text import SYMBOL_ID, SYMBOLS, frontend_fingerprint, phonemize

SPLITS = ("train", "validation", "test")
QC = {"token_probability_mean": 0.9, "weak_phone_fraction": 0.1, "max_phone_frames": 30,
      "one_frame_phone_fraction": 0.0, "phones_per_second": 12.0, "pause_frames": 3, "leading_frames": 1,
      "trailing_frames": 2, "vowel_voiced": 0.8, "voiceless_voiced": None, "pause_voiced": 0.0,
      "pause_level_db": -70.0, "speech_level_db": -20.0, "silence_threshold_db": -60.0}


def ids_of(symbols):
    return [SYMBOL_ID[symbol] for symbol in symbols.split()]


def run(features, output, corpus, **options):
    out = io.StringIO()
    result = annotate(features, output, options.pop("revision", "synthetic-1"), corpus.config, device="cpu",
                      out=out, **options)
    return result, [json.loads(line) for line in out.getvalue().splitlines()]


def files_of(folder):
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


# --- pure parts ---------------------------------------------------------------------------------

def test_front_end_fingerprints():
    assert frontend_fingerprint() == "329a4ba0f66126f2f670b11c5da1e8a9d40589bb47d7dff99c4b2b51d43ab8f9"
    assert KNOWN_FRONTENDS == {frontend_fingerprint(),
                               "62832b0f83e6fc0da311bb152a930384ac4d8ac1092c98910fa406d771c3465a"}


def test_rejection_codes():
    assert rejection_codes(QC, [], DEFAULT_LIMITS) == []
    # A value equal to its limit passes.
    edge = {**QC, "weak_phone_fraction": 0.25, "token_probability_mean": 0.5, "max_phone_frames": 70,
            "vowel_voiced": 0.5, "phones_per_second": 4.0}
    assert rejection_codes(edge, [], DEFAULT_LIMITS) == []
    assert rejection_codes({**edge, "phones_per_second": 30.0}, [], DEFAULT_LIMITS) == []
    bad = {**QC, "weak_phone_fraction": 0.2501, "token_probability_mean": 0.4999, "max_phone_frames": 71,
           "vowel_voiced": 0.4999, "phones_per_second": 3.99}
    assert rejection_codes(bad, ["q"], DEFAULT_LIMITS) == ["unknown_phoneme", "weak_alignment", "low_confidence",
                                                           "overlong_phone", "vowels_not_voiced", "implausible_rate"]
    assert rejection_codes({**QC, "phones_per_second": 30.01}, [], DEFAULT_LIMITS) == ["implausible_rate"]
    assert rejection_codes({**QC, "vowel_voiced": None}, [], DEFAULT_LIMITS) == []
    assert rejection_codes(QC, [], {**DEFAULT_LIMITS, "max_phone_frames": 29}) == ["overlong_phone"]


def test_voicing_flips():
    ids = ids_of("<bos> ɑ <sp> t ɑ s ɑ m <eos>")
    counts = [2, 6, 0, 5, 6, 5, 6, 4, 2]
    #            <bos>  ɑ                  t               ɑ                  s               ɑ                  m, <eos>
    voiced = np.array([0, 0] + [1] * 6 + [0] * 5 + [1] * 6 + [0] * 5 + [1] * 6 + [1] * 6, dtype=bool)
    # ɑ -> t (the gap owns nothing and is passed over), ɑ -> s; s -> ɑ; t is no fricative, m is not voiceless.
    assert voicing_flips(ids, counts, voiced) == [("vowel_to_voiceless", 0), ("vowel_to_voiceless", 0),
                                                  ("fricative_to_vowel", 0)]
    late = np.roll(voiced, 2)
    assert voicing_flips(ids, counts, late) == [("vowel_to_voiceless", 2), ("vowel_to_voiceless", 2),
                                                ("fricative_to_vowel", 2)]
    # Six frames is as far as the probe looks.
    assert voicing_flips(ids_of("ɑ t"), [8, 8], np.arange(16) < 2) == [("vowel_to_voiceless", -6)]
    assert voicing_flips(ids_of("ɑ t"), [8, 8], np.arange(16) < 1) == [("vowel_to_voiceless", None)]
    assert voicing_flips(ids_of("ɑ t"), [8, 8], np.arange(16) < 14) == [("vowel_to_voiceless", 6)]
    assert voicing_flips(ids_of("ɑ t"), [8, 8], np.arange(16) < 15) == [("vowel_to_voiceless", None)]
    assert voicing_flips(ids, counts, np.ones(36, dtype=bool)) == [("vowel_to_voiceless", None)] * 2 \
        + [("fricative_to_vowel", None)]
    # Of two switches at the same distance the earlier one is taken.
    both = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool)
    assert voicing_flips(ids_of("ɑ t"), [4, 4], both) == [("vowel_to_voiceless", -1)]
    # A switch needs a frame before it: frame 0 is never one, whatever the last frame holds.
    assert voicing_flips(ids_of("s ɑ"), [1, 3], np.array([1, 1, 1, 0], dtype=bool)) == [("fricative_to_vowel", None)]
    assert voicing_flips(ids_of("s ɑ"), [0, 3], np.ones(3, dtype=bool)) == []
    assert voicing_flips(ids_of("ɑ s"), [1, 2], np.array([1, 0, 0], dtype=bool)) == [("vowel_to_voiceless", 0)]


def test_probe_summary():
    assert probe_summary(None) == {}
    assert probe_summary([]) == {"vowel_to_voiceless": {"boundaries": 0, "flip_found": 0.0},
                                 "fricative_to_vowel": {"boundaries": 0, "flip_found": 0.0}}
    results = [("vowel_to_voiceless", shift) for shift in (0, -1, 3, None, -2, 1, 1)] + [("fricative_to_vowel", None)]
    summary = probe_summary(results)
    assert list(summary) == ["vowel_to_voiceless", "fricative_to_vowel"]
    assert list(summary["vowel_to_voiceless"].items()) == [
        ("boundaries", 7), ("flip_found", 0.8571), ("mean_offset_frames", 0.333), ("mean_abs_frames", 1.333),
        ("within_1_frame", 0.6667), ("within_2_frames", 0.8333)]
    assert summary["fricative_to_vowel"] == {"boundaries": 1, "flip_found": 0.0}


def test_statistics(corpus):
    assert quantiles([]) is None
    assert quantiles([1, 2, 3, 4]) == {"0": 1.0, "1": 1.03, "5": 1.15, "25": 1.75, "50": 2.5, "75": 3.25,
                                       "95": 3.85, "99": 3.97, "100": 4.0}
    accepted = [{"speaker": "Borys", "frames": 100, "symbols": "<bos> t ɑ , t ɑ <eos>",
                 "tokens": ids_of("<bos> t ɑ , t ɑ <eos>"), "durations": [0, 1, 4, 3, 1, 5, 2]},
                {"speaker": "Borys", "frames": 2000, "symbols": "<bos> m ɑ <sp> ɑ <eos>",
                 "tokens": ids_of("<bos> m ɑ <sp> ɑ <eos>"), "durations": [2, 1, 6, 0, 2, 0]}]
    rejected = [{"reasons": ["ValueError: audio is too short for this phoneme sequence"]},
                {"reasons": ["low_confidence", "weak_alignment"], "qc": QC},
                {"reasons": ["RuntimeError: device: out of memory"]}, {"reasons": ["weak_alignment"], "qc": QC}]
    summary = split_summary(accepted, rejected, [QC, {**QC, "token_probability_mean": 0.7, "vowel_voiced": None}],
                            corpus.config)
    assert list(summary) == ["accepted", "rejected", "accepted_by_voice", "accepted_hours", "rejection_reasons",
                             "qc_quantiles"]
    assert summary["accepted"] == 2 and summary["rejected"] == 4
    assert summary["accepted_by_voice"] == {"Anna": 0, "Borys": 2}
    assert summary["accepted_hours"] == round(2100 * 256 / 24000 / 3600, 3) == 0.006
    assert list(summary["rejection_reasons"].items()) == [("ValueError", 1), ("low_confidence", 1),
                                                          ("weak_alignment", 2), ("RuntimeError", 1)]
    assert list(summary["qc_quantiles"]) == [
        "token_probability_mean", "weak_phone_fraction", "max_phone_frames", "one_frame_phone_fraction",
        "phones_per_second", "vowel_voiced", "voiceless_voiced", "pause_voiced", "leading_frames",
        "trailing_frames", "pause_level_db"]
    assert summary["qc_quantiles"]["token_probability_mean"]["50"] == 0.8
    assert summary["qc_quantiles"]["vowel_voiced"] == dict.fromkeys(["0", "1", "5", "25", "50", "75", "95", "99", "100"], 0.8)
    assert summary["qc_quantiles"]["voiceless_voiced"] is None

    phones, pauses = duration_statistics(accepted, corpus.config)
    assert list(phones) == ["Anna", "Borys"] and phones["Anna"] == {}
    assert list(phones["Borys"].items()) == [
        ("ɑ", {"count": 4, "mean": 4.25, "median": 4.5, "one_frame": 0.0}),        # most frequent first
        ("t", {"count": 2, "mean": 1.0, "median": 1.0, "one_frame": 1.0}),
        ("m", {"count": 1, "mean": 1.0, "median": 1.0, "one_frame": 1.0})]
    assert list(pauses.items()) == [("<bos>", {"count": 2, "with_frames": 0.5}), (",", {"count": 1, "with_frames": 1.0}),
                                    ("<eos>", {"count": 2, "with_frames": 0.5}), ("<sp>", {"count": 1, "with_frames": 0.0})]


# --- the annotation directory -----------------------------------------------------------------------

def test_files_of_an_annotation_directory(corpus, features, annotations):
    config, acoustic = corpus.config, acoustic_fingerprint(corpus.config)
    assert sorted(path.name for path in annotations.iterdir()) == sorted(
        ["annotations.json", "phonemes.jsonl", "raw", "summary.json"]
        + [f"{split}{suffix}" for split in SPLITS for suffix in (".jsonl", ".rejected.jsonl")])
    status = read_record(annotations / "annotations.json")
    assert list(status) == ["identity", "fingerprint", "complete", "stage", "acoustic_root", "limits", "counts"]
    identity = status["identity"]
    assert list(identity.items()) == [
        ("annotation_version", 3), ("acoustic", acoustic), ("frontend", frontend_fingerprint()),
        ("phonemizer", "uk-1"),
        ("aligner", {"model": "facebook/wav2vec2-lv-60-espeak-cv-ft", "revision": "stand-in-revision"}),
        ("alignment", method_record(7)), ("dataset_revision", "synthetic-1"), ("limit", None),
        ("sources", {split: file_hash(features / f"{split}.jsonl") for split in SPLITS})]
    assert list(identity["sources"]) == list(SPLITS)
    assert status["fingerprint"] == record_hash(identity)
    assert status["complete"] is True and status["stage"] == "ctc"
    assert status["acoustic_root"] == str(features.resolve())
    assert list(status["limits"].items()) == list(DEFAULT_LIMITS.items())
    assert status["counts"] == {"train": 8, "validation": 4, "test": 4}

    texts = [text for split in SPLITS for text in datakit.TEXTS[split]]
    lines = read_records(annotations / "phonemes.jsonl")
    assert [line["text_hash"] for line in lines] == [text_hash(text) for text in texts]      # each transcript once
    for line, text in zip(lines, texts):
        spoken = phonemize(text, auto_stress=False)
        assert line == {"text_hash": text_hash(text), "symbols": spoken.symbols, "stress": spoken.stress,
                        "unknown": []}

    for split in SPLITS:
        source = read_records(features / f"{split}.jsonl")
        journal = read_records(annotations / "raw" / f"{split}.jsonl")
        rows = read_records(annotations / f"{split}.jsonl")
        assert (annotations / f"{split}.rejected.jsonl").read_bytes() == b""
        assert [row["id"] for row in source] == [line["id"] for line in journal] == [row["id"] for row in rows]
        for feature_row, line, row in zip(source, journal, rows):
            spoken = phonemize(feature_row["text"], auto_stress=False)
            assert list(line) == ["id", "ok", "durations", "qc"] and line["ok"] is True
            assert list(row) == ["id", "split", "speaker", "text", "text_hash", "path", "frames", "symbols",
                                 "tokens", "stress", "durations", "unknown", "qc", "provenance", "acoustic",
                                 "frontend", "annotation"]
            assert row == {
                "id": feature_row["id"], "split": split, "speaker": feature_row["speaker"],
                "text": feature_row["text"], "text_hash": feature_row["text_hash"], "path": feature_row["path"],
                "frames": feature_row["frames"], "symbols": " ".join(spoken.symbols), "tokens": spoken.ids,
                "stress": spoken.stress, "durations": line["durations"], "unknown": [], "qc": line["qc"],
                "provenance": {"origin": "synthetic", "dataset_revision": "synthetic-1"}, "acoustic": acoustic,
                "frontend": frontend_fingerprint(), "annotation": status["fingerprint"]}
            assert sum(row["durations"]) == row["frames"] and len(row["durations"]) == len(row["tokens"])
            _, planned = datakit.plan(row["text"])
            assert np.abs(np.cumsum(row["durations"]) - np.cumsum(planned)).max() <= 1
            assert row["qc"]["token_probability_mean"] > 0.99 and row["qc"]["vowel_voiced"] > 0.9

    summary = read_record(annotations / "summary.json")
    assert list(summary) == ["limits", "stage", "timing_probe", "splits", "phone_duration_frames", "pause_tokens"]
    assert summary["limits"] == status["limits"] and summary["stage"] == "ctc"
    assert list(summary["timing_probe"]) == ["ctc"] and list(summary["timing_probe"]["ctc"]) == ["Anna", "Borys"]
    probe = summary["timing_probe"]["ctc"]["Anna"]
    assert list(probe) == ["vowel_to_voiceless", "fricative_to_vowel"]
    assert probe["vowel_to_voiceless"]["boundaries"] == 16 and probe["vowel_to_voiceless"]["flip_found"] == 1.0
    assert abs(probe["vowel_to_voiceless"]["mean_offset_frames"]) < 3
    assert list(summary["splits"]) == list(SPLITS)
    assert summary["splits"]["train"]["accepted"] == 8 and summary["splits"]["train"]["rejection_reasons"] == {}
    assert summary["splits"]["train"]["accepted_by_voice"] == {"Anna": 4, "Borys": 4}
    assert list(summary["phone_duration_frames"]) == ["Anna", "Borys"]
    counts = [entry["count"] for entry in summary["phone_duration_frames"]["Anna"].values()]
    assert counts == sorted(counts, reverse=True) and list(summary["phone_duration_frames"]["Anna"])[0] == "ɑ"
    assert summary["pause_tokens"]["<bos>"] == {"count": 16, "with_frames": 1.0}
    assert summary["pause_tokens"]["<sp>"]["with_frames"] == 0.0 and summary["pause_tokens"][","]["with_frames"] == 1.0
    for name in ("annotations.json", "summary.json"):
        assert (annotations / name).read_bytes().count(b"\n") == 1


def test_command_line_and_progress(corpus, features, stand_in, tmp_path, capsys):
    output = tmp_path / "annotations"
    arguments = ["annotate", "--features", str(features), "--output", str(output), "--source-revision", "r2",
                 "--config", str(corpus.config_path), "--device", "cpu", "--splits", "validation", "test",
                 "--limit", "3", "--shortest-pause-frames", "9"]
    limits = ["--weak-sound-share-limit", "0.3", "--lowest-symbol-probability", "0.45", "--longest-sound-frames", "55",
              "--lowest-vowel-voicing", "0.4", "--slowest-sounds-per-second", "3.5", "--fastest-sounds-per-second", "31"]
    assert cli.main(arguments + limits) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(list(event) == ["elapsed", "message"] and isinstance(event["elapsed"], float) for event in events)
    messages = [event["message"] for event in events]
    assert messages[-2]["timing_probe"] == "ctc" and list(messages[-2]) == ["timing_probe", "Anna", "Borys"]
    final = messages[-1]
    assert list(final) == ["complete", "validation", "test"] and final["complete"] is False
    assert list(final["test"]) == ["accepted", "rejected", "accepted_by_voice", "accepted_hours", "rejection_reasons"]
    status = read_record(output / "annotations.json")
    assert status["complete"] is False and status["counts"] == {"validation": 3, "test": 3}
    assert status["identity"]["limit"] == 3 and status["identity"]["alignment"]["min_pause_frames"] == 9
    assert status["identity"]["dataset_revision"] == "r2"
    # Every limit is stored under its own member, whatever the flag that sets it is called.
    assert status["limits"] == {"max_weak_phone_fraction": 0.3, "min_token_probability": 0.45, "max_phone_frames": 55,
                                "min_vowel_voiced": 0.4, "min_phones_per_second": 3.5, "max_phones_per_second": 31.0}
    assert list(status["identity"]["sources"]) == ["validation", "test"]        # the whole manifests, in this order
    assert status["identity"]["sources"]["test"] == file_hash(features / "test.jsonl")
    assert not (output / "train.jsonl").exists() and len(read_records(output / "raw" / "test.jsonl")) == 3
    assert read_records(output / "test.jsonl")[0]["provenance"]["dataset_revision"] == "r2"

    with pytest.raises(ValueError, match="--resume"):           # an existing directory is never overwritten
        cli.main(arguments)
    for change in (["--shortest-pause-frames", "7"], ["--limit", "2"], ["--source-revision", "r3"],
                   ["--splits", "test"]):
        with pytest.raises(ValueError, match="stale"):
            cli.main(arguments + ["--resume"] + change)
    with pytest.raises(ValueError, match="unknown stage 'refined-1'; this run has: ctc"):
        cli.main(arguments + ["--resume", "--stage", "refined-1"])
    with pytest.raises(SystemExit):
        cli.main(arguments[:-4] + ["--splits", "dev"])


def test_resume_reevaluates_without_aligning(corpus, features, annotations, stand_in, tmp_path):
    output = tmp_path / "annotations"
    shutil.copytree(annotations, output)
    before, calls = files_of(output), stand_in.calls
    result, messages = run(features, output, corpus, resume=True)
    assert files_of(output) == before and stand_in.calls == calls       # byte for byte, nothing aligned again
    assert result == read_record(output / "annotations.json")
    assert "0 rows to align, 8 in the journal" in messages[0]["message"]

    # Other limits re-apply the rules to the journal; they are not part of the identity.
    limits = {"max_weak_phone_fraction": -1.0, "min_token_probability": 1.1, "max_phone_frames": 3,
              "min_vowel_voiced": 1.1, "min_phones_per_second": 15.0, "max_phones_per_second": 15.1}
    result, messages = run(features, output, corpus, resume=True, limits=limits)
    assert stand_in.calls == calls and result["counts"] == {"train": 0, "validation": 0, "test": 0}
    assert result["complete"] is True and result["limits"] == limits
    assert result["fingerprint"] == read_record(annotations / "annotations.json")["fingerprint"]
    after = files_of(output)
    assert all(after[name] == before[name] for name in before if name.startswith("raw/") or name == "phonemes.jsonl")
    assert (output / "train.jsonl").read_bytes() == b""
    rejected = read_records(output / "train.rejected.jsonl")
    journal = read_records(output / "raw" / "train.jsonl")
    assert [row["id"] for row in rejected] == [line["id"] for line in journal]
    for row, line in zip(rejected, journal):
        assert list(row) == ["id", "speaker", "text", "reasons", "qc"] and row["qc"] == line["qc"]
        assert row["reasons"][:4] == ["weak_alignment", "low_confidence", "overlong_phone", "vowels_not_voiced"]
    summary = read_record(output / "summary.json")
    assert summary["limits"] == limits
    assert summary["splits"]["train"]["rejection_reasons"]["overlong_phone"] == 8
    assert summary["splits"]["train"]["rejection_reasons"]["implausible_rate"] >= 1
    assert summary["splits"]["train"]["qc_quantiles"]["max_phone_frames"]["100"] >= 8.0     # over all aligned rows
    assert summary["phone_duration_frames"] == {"Anna": {}, "Borys": {}} and summary["pause_tokens"] == {}
    assert summary["timing_probe"] == read_record(annotations / "summary.json")["timing_probe"]

    # Back to the first limits: the first files again.
    run(features, output, corpus, resume=True)
    assert files_of(output) == before


def test_resume_after_an_interruption(corpus, features, annotations, stand_in, tmp_path):
    output = tmp_path / "annotations"
    shutil.copytree(annotations, output)
    before = files_of(output)
    journal = before["raw/train.jsonl"].splitlines(keepends=True)
    (output / "raw" / "train.jsonl").write_bytes(b"".join(journal[:5]) + journal[5][:40])
    phonemes = before["phonemes.jsonl"].splitlines(keepends=True)
    (output / "phonemes.jsonl").write_bytes(b"".join(phonemes[:3]) + phonemes[3][:30])
    for name in ("train.jsonl", "summary.json", "test.rejected.jsonl"):
        (output / name).unlink()
    status = read_record(output / "annotations.json")
    write_record(output / "annotations.json", {name: status[name] for name in ("identity", "fingerprint")}
                 | {"complete": False})
    calls = stand_in.calls
    _, messages = run(features, output, corpus, resume=True)
    assert stand_in.calls == calls + 3                              # only the rows missing from the journal
    assert files_of(output) == before
    assert messages[0]["message"].startswith("5 transcripts")
    assert "3 rows to align, 5 in the journal" in messages[1]["message"]

    (output / "raw" / "train.jsonl").write_bytes(b"".join(journal[:2]) + b"{broken}\n" + b"".join(journal[3:]))
    with pytest.raises(ValueError, match="damaged"):
        run(features, output, corpus, resume=True)


def test_resume_keeps_an_earlier_front_end_fingerprint(corpus, features, annotations, stand_in, tmp_path):
    output = tmp_path / "annotations"
    shutil.copytree(annotations, output)
    status = read_record(output / "annotations.json")
    status["identity"]["frontend"], status["fingerprint"] = EARLIER_FRONTEND, "f" * 64
    write_record(output / "annotations.json", status)
    result, _ = run(features, output, corpus, resume=True)
    assert result["identity"]["frontend"] == EARLIER_FRONTEND and result["fingerprint"] == "f" * 64
    row = read_records(output / "train.jsonl")[0]
    assert row["frontend"] == EARLIER_FRONTEND and row["annotation"] == "f" * 64
    status["identity"]["frontend"] = "0" * 64                  # not a front end this code knows
    write_record(output / "annotations.json", status)
    with pytest.raises(ValueError, match="stale"):
        run(features, output, corpus, resume=True)


def tampered_features(features, tmp_path, corpus, change):
    """A copy of the feature directory whose manifests went through ``change(split, rows)``."""
    folder = tmp_path / "features"
    shutil.copytree(features, folder)
    for split in SPLITS:
        rows = read_records(folder / f"{split}.jsonl")
        change(split, rows)
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                               encoding="utf-8")
    return folder


def test_rows_that_fail_to_align(corpus, features, stand_in, tmp_path):
    def change(split, rows):
        if split == "train":
            rows[1]["frames"] += 1                          # the manifest disagrees with the feature file
            stored = torch.load(features / rows[2]["path"], weights_only=True)
            stored["wave"] = stored["wave"][:-1]
            torch.save(stored, tmp_path / "features" / rows[2]["path"])
            # A recording far too short for what its transcript says.
            rows[3]["text"] = "тато тут, а ми там, і мама тут, і всі ми там разом, а кіт спить."
            rows[3]["text_hash"] = text_hash(rows[3]["text"])
            short = torch.load(features / rows[3]["path"], weights_only=True)
            torch.save({"wave": short["wave"][:32 * 256], "mel": short["mel"][:32], "prosody": short["prosody"][:32],
                        "speaker": 1}, tmp_path / "features" / rows[3]["path"])
            rows[3]["frames"] = 32

    folder = tampered_features(features, tmp_path, corpus, change)
    result, _ = run(folder, tmp_path / "annotations", corpus)
    assert result["counts"]["train"] == 5 and result["complete"] is True
    journal = read_records(tmp_path / "annotations" / "raw" / "train.jsonl")
    reasons = ["ValueError: frame count differs from the manifest", "ValueError: waveform length must be frames * hop",
               "ValueError: audio is too short for this phoneme sequence"]
    assert journal[1:4] == [{"id": line["id"], "ok": False, "reason": reason}
                            for line, reason in zip(journal[1:4], reasons)]
    rejected = read_records(tmp_path / "annotations" / "train.rejected.jsonl")
    assert [list(row) for row in rejected] == [["id", "speaker", "text", "reasons"]] * 3
    assert [row["reasons"] for row in rejected] == [[reason] for reason in reasons]
    summary = read_record(tmp_path / "annotations" / "summary.json")["splits"]["train"]
    assert summary["rejected"] == 3 and summary["rejection_reasons"] == {"ValueError": 3}
    # A failure is journalled like a success: a resume does not try the row again.
    calls = stand_in.calls
    run(folder, tmp_path / "annotations", corpus, resume=True)
    assert stand_in.calls == calls


def test_what_stops_the_command(corpus, features, stand_in, tmp_path):
    def refuse(change, match, **options):
        folder = tampered_features(features, tmp_path, corpus, change)
        with pytest.raises((ValueError, OSError), match=match):
            run(folder, tmp_path / "annotations", corpus, **options)
        shutil.rmtree(folder)
        shutil.rmtree(tmp_path / "annotations", ignore_errors=True)

    def same_sentence(split, rows):
        if split == "test":
            rows[0]["text"], rows[0]["text_hash"] = " так, так.\n", text_hash("так, так.")

    refuse(same_sentence, "occurs in both train and test")
    refuse(lambda split, rows: rows[0].update(text_hash="0" * 64), "text hash")
    refuse(lambda split, rows: rows[-1].update(acoustic="0" * 64), "other acoustic settings")
    refuse(lambda split, rows: rows[-1].update(speaker="Zed"), "unknown voice")
    refuse(lambda split, rows: rows[0].update(text="!!!", text_hash=text_hash("!!!")), "nothing to pronounce")
    refuse(lambda split, rows: rows[0].update(path="gone.pt"), "gone.pt")      # a feature file is missing

    folder = tmp_path / "features"
    shutil.copytree(features, folder)
    status = read_record(folder / "test.preparation.json")
    write_record(folder / "test.preparation.json", {**status, "complete": False})
    with pytest.raises(ValueError, match="preparation of test is not complete"):
        run(folder, tmp_path / "annotations", corpus)
    result, _ = run(folder, tmp_path / "annotations", corpus, splits=["train", "validation"])
    assert result["complete"] is False                          # not all three splits

    vocabulary = stand_in.vocabulary
    try:
        stand_in.vocabulary = {label: n for label, n in vocabulary.items() if label != "ts"}
        with pytest.raises(ValueError, match="no label for: t͡s"):
            run(features, tmp_path / "other", corpus)
    finally:
        stand_in.vocabulary = vocabulary
    assert not (tmp_path / "other").exists()


def test_earlier_generation_manifests(corpus, features, stand_in, tmp_path):
    from liltts.features import earlier_fingerprint

    def change(split, rows):
        for row in rows:
            del row["acoustic"]
            row["features"] = earlier_fingerprint(corpus.config)

    result, _ = run(tampered_features(features, tmp_path, corpus, change), tmp_path / "annotations", corpus)
    assert result["counts"] == {"train": 8, "validation": 4, "test": 4}
    assert read_records(tmp_path / "annotations" / "test.jsonl")[0]["acoustic"] == acoustic_fingerprint(corpus.config)


# --- refinement -------------------------------------------------------------------------------------

def test_classes_and_folds():
    assert symbol_class(SYMBOL_ID["p"]) == 0 and symbol_class(SYMBOL_ID["ɔ"]) == 98
    assert {symbol_class(SYMBOL_ID[s]) for s in ("<bos>", "<eos>", "<sp>", ",", "…", "<pad>")} == {99}
    assert symbol_class(SYMBOL_ID["<unk>"]) == 100
    assert sorted(symbol_class(n) for n in range(len(SYMBOLS)) if n >= 17) == list(range(99))
    assert fold_of("0000000f" + "0" * 56) == 1 and fold_of("fffffffe" + "f" * 56) == 0


def test_classifier():
    torch.manual_seed(0)
    model = FrameClassifier(80, 2)
    assert sum(p.numel() for p in model.parameters()) == (80 * 5 + 1) * 256 + 2 * 256 + 3 * (256 * 3 + 1) * 256 \
        + (256 + 1) * 101
    mel, voice = torch.randn(1, 40, 80), torch.zeros(1, 40, dtype=torch.long)
    out = model(mel, voice)
    assert out.shape == (1, 40, 101)
    changed = mel.clone()
    changed[0, 20] += 1.0
    moved = (model(changed, voice) - out).abs().sum(-1)[0] > 0
    assert moved.nonzero().flatten().tolist() == list(range(15, 26))        # a field of 11 frames
    other = model(mel, torch.ones(1, 40, dtype=torch.long))
    assert not torch.allclose(other, out)


def test_retime():
    truth = np.repeat(np.arange(4), [5, 8, 7, 4])
    scores = np.where(np.arange(4)[None, :] == truth[:, None], 0.0, -3.0)
    first = [(0, 7), (7, 11), (11, 21), (21, 24)]
    assert retime(scores, [0, 1, 2, 3], first, 1) == [6, 6, 8, 4]
    assert retime(scores, [0, 1, 2, 3], first, 2) == [5, 8, 7, 4]
    assert retime(scores, [0, 1, 2, 3], first, 9) == [5, 8, 7, 4]
    # Equal scores: leaving a symbol needs a strictly better score, so every symbol is left as late as allowed...
    assert retime(np.zeros((10, 3)), [0, 1, 2], [(0, 3), (3, 6), (6, 10)], 2) == [1, 3, 6]
    assert retime(np.zeros((10, 3)), [0, 0, 0], [(0, 3), (3, 6), (6, 10)], 0) == [3, 3, 4]
    assert retime(scores, [2], [(0, 24)], 0) == [24]
    with pytest.raises(ValueError):         # the second symbol cannot reach from frame 1 to its allowed frames
        retime(np.zeros((10, 3)), [0, 1, 2], [(0, 1), (8, 9), (9, 10)], 0)


def test_refinement_pass(corpus):
    rng = np.random.default_rng(3)
    rows = []
    for number in range(12):
        ids = ids_of("<bos> m ɑ , <sp> t ɔ <eos>")
        counts = [int(rng.integers(0, 4)), 6, 9, int(rng.integers(0, 8)), 0, 5, 8, int(rng.integers(1, 5))]
        classes = np.repeat([symbol_class(n) for n in ids], counts)
        mel = torch.from_numpy(rng.normal(-5.0, 0.3, (sum(counts), 80)).astype(np.float32))
        mel[:, :40] += torch.from_numpy((classes[:, None] % 7).astype(np.float32))      # the sound shows in the mel
        rows.append({"ids": ids, "counts": counts, "mel": mel, "voice": number % 2, "text_hash": f"{number:08x}" + "0" * 56})
    log = []
    passes = refine_counts(rows, corpus.config, 2, 2, log=log.append, steps=30, windows=16, window_frames=24)
    assert len(passes) == 2 and all(len(result) == len(rows) for result in passes)
    for result in passes:
        for row, counts in zip(rows, result):
            assert sum(counts) == sum(row["counts"]) and len(counts) == len(row["counts"])
            assert all((new == 0) == (old == 0) for new, old in zip(counts, row["counts"]))    # zero stays zero
            assert np.abs(np.cumsum(counts) - np.cumsum(row["counts"])).max() <= 2           # the band, from the first counts
    assert sum("loss" in line for line in log) == 2 * 2 * 2 and sum("accuracy" in line for line in log) == 2
    again = refine_counts(rows, corpus.config, 2, 2, log=lambda line: None, steps=30, windows=16, window_frames=24)
    assert again == passes                  # seeded
    with pytest.raises(ValueError, match="too few frames"):
        refine_counts(rows[:2], corpus.config, 1, 2, log=lambda line: None)


def test_refined_stage(corpus, features, annotations, stand_in, tmp_path, monkeypatch):
    monkeypatch.setattr("liltts.refine.STEPS", 20)
    monkeypatch.setattr("liltts.refine.WINDOWS", 8)
    monkeypatch.setattr("liltts.refine.WINDOW_FRAMES", 32)
    output = tmp_path / "annotations"
    shutil.copytree(annotations, output)
    result, messages = run(features, output, corpus, resume=True, retime=2, retime_band=3, stage="refined-2")
    assert result["stage"] == "refined-2" and result["complete"] is True
    assert result["fingerprint"] == read_record(annotations / "annotations.json")["fingerprint"]
    assert any(event["message"] == "refinement starts" for event in messages)
    summary = read_record(output / "summary.json")
    assert list(summary["timing_probe"]) == ["ctc", "refined-1", "refined-2"] and summary["stage"] == "refined-2"
    for split in SPLITS:
        journal = read_records(output / "raw" / f"{split}.jsonl")
        rows = read_records(output / f"{split}.jsonl")
        for number in (1, 2):
            refined = read_records(output / f"refined-{number}" / f"{split}.jsonl")
            assert [list(line) for line in refined] == [["id", "durations"]] * len(journal)
            assert [line["id"] for line in refined] == [line["id"] for line in journal]
        assert [row["durations"] for row in rows] == [line["durations"] for line in refined]
        for row, line in zip(rows, journal):
            assert row["qc"] == line["qc"]              # the measures are those of the first alignment
            assert np.abs(np.cumsum(row["durations"]) - np.cumsum(line["durations"])).max() <= 3
            assert [n == 0 for n in row["durations"]] == [n == 0 for n in line["durations"]]
    # The files of the passes are there now: they are read, not computed again.
    before = files_of(output)
    _, messages = run(features, output, corpus, resume=True, retime=2, retime_band=3, stage="refined-2")
    assert not any(event["message"] == "refinement starts" for event in messages) and files_of(output) == before
    result, _ = run(features, output, corpus, resume=True, retime=2, stage="refined-1")
    assert [row["durations"] for row in read_records(output / "test.jsonl")] \
        == [line["durations"] for line in read_records(output / "refined-1" / "test.jsonl")]
