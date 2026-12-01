import json
import math

import numpy as np
import pytest
import soundfile

from conftest import build
from liltts import cli
from liltts.checkpoint import write_container
from liltts.config import Config, data_config
from liltts.dataset import SpeechDataset
from liltts.evaluate import (NEW_SENTENCES, comparable, comparison_mel, length_spread, pitch_statistics, summarise,
                            warped_distance, word_error_rate, write_audio)
from liltts.records import read_records, text_hash
from liltts.report import parameter_report
from liltts.text import AUTO_STRESS_VARIABLE, phonemize


# --- parameter report -------------------------------------------------------------------------------

def test_parameter_report(tmp_path, capsys):
    report = parameter_report(Config(voice_names=("F2", "M2"), waveform_method="neural"))
    assert list(report["parts"].values())[:5] == [24_384, 1_588_864, 123_906, 795_971, 1_985_984]
    assert report["total"] == 13_972_395 == sum(report["parts"].values())
    assert report["megabytes_32_bit"] == 55.89 and report["megabytes_16_bit"] == 27.945
    assert report["below_5_million"] is False and set(report["parts"]) == {
        "tables", "text_transformer", "timing", "prosody", "acoustic_transformer", "waveform"}

    # Styles and the focus stage are parts of their own, so such a configuration can be counted too.
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"voice_names": ["a"], "waveform_method": "neural", "style_names": ["x", "y"],
                                "has_focus_word": True, "model_width": 16, "attention_heads": 2,
                                "block_inner_width": 32, "timing_width": 12, "mel_stage_width": 20,
                                "wave_stage_width": 24, "mel_band_count": 10}))
    assert cli.main(["parameters", "--config", str(path)]) == 0
    printed = capsys.readouterr().out
    small = json.loads(printed)
    assert printed.startswith('{\n  "parts": {\n    "tables": ')            # indent 2
    assert small["parts"]["styles"] == 2 * 3 * 16 and small["parts"]["focus"] == 2 * 16 + 16 * 12 + 12 + 12 + 1
    assert small["total"] == sum(small["parts"].values()) and small["below_5_million"] is True
    default = parameter_report(data_config())   # the default method is the source-filter one
    assert list(default["parts"].values()) == [24_384, 1_588_864, 123_906, 795_971, 1_985_984, 25_862]
    assert default["total"] == 4_544_971 and default["below_5_million"] is True
    assert default["training_only_parts"] == {"auxiliary_mel_readout": 15_440, "critics": 2_675_312}
    assert parameter_report(data_config(path)) == small


# --- evaluation: the pieces ---------------------------------------------------------------------------

def test_length_spread():
    frames = [50, 10, 30, 30, 20, 60, 40, 70, 80, 90, 100]
    order = sorted(range(11), key=lambda index: (frames[index], index))
    assert order == [1, 4, 2, 3, 6, 0, 5, 7, 8, 9, 10]
    assert length_spread(frames, range(11), 10) == [order[p] for p in (1, 1, 2, 3, 4, 5, 6, 7, 8, 9)]
    assert length_spread(frames, range(11), 2) == [order[1], order[9]]
    assert length_spread(frames, range(11), 1) == [order[1]]
    assert length_spread(frames, range(11), 11) == order and length_spread(frames, [5, 2, 3], 4) == [2, 3, 5]
    assert length_spread(frames, [], 4) == []


def test_new_sentences():
    assert len(NEW_SENTENCES) == 8 and NEW_SENTENCES[0].startswith("Добрий вечір! Сьогодні")
    assert "п'ятниці" in NEW_SENTENCES[6] and "Щастя — це" in NEW_SENTENCES[7]
    assert text_hash(NEW_SENTENCES[2]) == text_hash(" Скільки людей прийде на зустріч у вересні?\n")
    assert all(len(phonemize(sentence, auto_stress=False)) > 10 for sentence in NEW_SENTENCES)


def test_comparable_and_error_rate():
    assert comparable("  Щастяˈ — це, коли: «ТЕБЕ» розумі́ють!  ") == "щастя це коли тебе розуміють"
    assert comparable("п’ять пʼять п`ять п´ять ёж 3_x") == "п'ять п'ять п'ять п'ять еж 3_x"
    pytest.importorskip("jiwer")
    assert word_error_rate("Добрий вечір, друзі!", "добрий вечір друзі") == 0.0
    assert word_error_rate("один два три", "один три") == 0.3333
    assert word_error_rate("один два", " ... ") == 1.0          # an empty transcript counts as one wrong word


def test_comparison_mel_and_distance():
    config = data_config()
    rng = np.random.default_rng(0)
    samples = (0.1 * rng.standard_normal(256 * 20 + 100)).astype(np.float32)
    mel = comparison_mel(samples, config)
    assert mel.shape == (1 + len(samples) // 256, 80) and mel.dtype == np.float32
    # Magnitudes, not power: frame 5 from the formula.
    padded = np.concatenate([np.zeros(512), samples.astype(np.float64), np.zeros(512)])
    window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(1024) / 1024))
    spectrum = np.fft.rfft(padded[5 * 256:5 * 256 + 1024] * window)
    import librosa
    weights = librosa.filters.mel(sr=24000, n_fft=1024, n_mels=80).astype(np.float64)
    expected = np.log(np.maximum(weights @ np.sqrt(spectrum.real ** 2 + spectrum.imag ** 2 + 1e-9), 1e-5))
    assert np.abs(mel[5] - expected).max() < 1e-4
    assert comparison_mel(np.zeros(1024, dtype=np.float32), config).max() < math.log(1e-4)

    first = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32).repeat(80, axis=1)
    assert warped_distance(first, first) == 0.0
    assert warped_distance(first, first.repeat(3, axis=0)) == 0.0          # the same tune at another speed
    assert warped_distance(first, first + 0.5) == pytest.approx(0.5)


def test_audio_files_and_pitch(tmp_path):
    quiet = np.array([0.5, -1.0, 0.25], dtype=np.float32)
    assert write_audio(tmp_path / "quiet.wav", quiet, 24000) == 0.0
    loud = np.array([0.5, -2.0, 0.25], dtype=np.float32)
    assert write_audio(tmp_path / "loud.wav", loud, 24000) == 6.02
    for name, expected in (("quiet", [0.5, -1.0, 0.25]), ("loud", [0.25, -1.0, 0.125])):
        info = soundfile.info(str(tmp_path / f"{name}.wav"))
        assert (info.samplerate, info.subtype, info.channels) == (24000, "PCM_16", 1)
        assert np.abs(soundfile.read(str(tmp_path / f"{name}.wav"))[0] - expected).max() < 1e-4
    assert pitch_statistics([], 200.0) == (None, None)
    assert pitch_statistics([math.log(1.1)], 200.0) == (220.0, None)
    assert pitch_statistics([0.0, math.log(2)], 200.0) == (round(200 * math.sqrt(2), 1), round(12 / math.sqrt(2), 2))


def test_summarise():
    records = [
        {"group": "train", "voice": "Anna", "duration_ratio": 1.0, "mel_dtw": 0.5, "generated_voiced_fraction": 0.4},
        {"group": "train", "voice": "Borys", "duration_ratio": 2.0, "mel_dtw": None, "generated_voiced_fraction": 0.5},
        {"group": "novel", "voice": "Anna", "generated_voiced_fraction": 0.25, "generated_wer": 0.1},
    ]
    summary = summarise(records, ("Anna", "Borys", "Clara"))
    assert list(summary) == ["novel", "train"] and list(summary["train"]) == ["all", "Anna", "Borys", "Clara"]
    assert list(summary["train"]["all"]) == ["samples", "generated_wer", "reference_wer", "duration_ratio",
                                             "pause_ratio", "mel_dtw", "generated_pitch_std_semitones",
                                             "reference_pitch_std_semitones", "generated_voiced_fraction",
                                             "reference_voiced_fraction"]
    assert summary["train"]["all"]["samples"] == 2 and summary["train"]["all"]["duration_ratio"] == 1.5
    assert summary["train"]["all"]["mel_dtw"] == 0.5 and summary["train"]["all"]["generated_wer"] is None
    assert summary["train"]["Clara"] == {"samples": 0, **dict.fromkeys(list(summary["train"]["all"])[1:])}
    assert summary["novel"]["Anna"]["generated_wer"] == 0.1 and summary["novel"]["Borys"]["samples"] == 0


# --- evaluation: the command -----------------------------------------------------------------------------

def test_evaluation_run(corpus, annotations, tmp_path, capsys, monkeypatch):
    model = build(frame_shift_samples=256, wave_fft_size=1024, style_names=[], voiceless_style_names=[],
                  has_focus_word=False)
    checkpoint = tmp_path / "model.pt"
    write_container(checkpoint, model, step=1234)
    monkeypatch.setenv(AUTO_STRESS_VARIABLE, "0")
    seen = []
    import liltts.speak
    real = liltts.speak.synthesize_text

    def spy(model, text, voice, **controls):
        import os
        seen.append((text, voice, os.environ[AUTO_STRESS_VARIABLE], controls))
        return real(model, text, voice, **controls)

    monkeypatch.setattr(liltts.speak, "synthesize_text", spy)
    monkeypatch.setattr("liltts.ukrainian.stress_text", lambda text: text)      # no dictionary in the tests
    output = tmp_path / "report"
    arguments = ["evaluate", "--checkpoint", str(checkpoint), "--annotations", str(annotations), "--output",
                 str(output), "--label", "проба", "--splits", "train", "test", "--train-selection", "4",
                 "--rows-per-voice", "3", "--new-sentences", "2", "--device", "cpu", "--no-recogniser", "--speed", "1.5",
                 "--pitch-span", "0.5", "--seed", "3"]
    assert cli.main(arguments) == 0
    import os
    assert os.environ[AUTO_STRESS_VARIABLE] == "0"                             # put back as it was
    printed = capsys.readouterr().out
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    text = (output / "report.json").read_text(encoding="utf-8")
    assert text.startswith('{\n  "tag": "проба",\n  "checkpoint": ') and text.endswith("}\n")
    assert list(report) == ["tag", "checkpoint", "step", "inference_parameters", "asr_model", "note", "settings",
                            "frontend_token_mismatches", "summary", "samples"]
    assert report["checkpoint"] == str(checkpoint) and report["step"] == 1234 and report["asr_model"] is None
    assert report["inference_parameters"] == sum(p.numel() for p in model.state_dict().values())
    assert report["note"] == "generated audio is free-running: text in, predicted durations/pitch/voicing/energy"
    assert report["settings"] == {"speed": 1.5, "pitch_range": 0.5, "seed": 3}
    assert report["frontend_token_mismatches"] == []

    train = SpeechDataset(annotations / "train.jsonl", corpus.config)
    test = SpeechDataset(annotations / "test.jsonl", corpus.config)

    def chosen(dataset, voice, inside):
        own = [index for index in inside if dataset.rows[index]["speaker"] == voice]
        return [dataset.ids[index] for index in length_spread(dataset.frames, own, 3)]

    expected = [chosen(train, "Anna", range(4)), chosen(train, "Borys", range(4)),     # the selection: rows 0-3
                chosen(test, "Anna", range(4)), chosen(test, "Borys", range(4)),
                ["novel00_Anna", "novel00_Borys", "novel01_Anna", "novel01_Borys"]]
    samples = report["samples"]
    assert [sample["id"] for sample in samples] == sum(expected, [])
    assert [len(group) for group in expected] == [2, 2, 2, 2, 4]
    assert [sample["group"] for sample in samples] == ["train"] * 4 + ["test"] * 4 + ["novel"] * 4
    # Dataset sentences are spoken with the stress marks they carry, new ones get theirs automatically.
    assert [stress for _, _, stress, _ in seen] == ["0"] * 8 + ["1"] * 4
    assert all(controls == {"speed": 1.5, "seed": 3, "pitch_range": 0.5} for *_, controls in seen)

    rows = {row["id"]: row for split in ("train", "test") for row in read_records(annotations / f"{split}.jsonl")}
    for sample in samples[:8]:
        row = rows[sample["id"]]
        assert list(sample) == [
            "group", "voice", "id", "text", "phonemes", "generated", "generated_seconds", "peak", "rms",
            "attenuated_db", "generated_voiced_fraction", "generated_pitch_mean_hz", "generated_pitch_std_semitones",
            "reference", "reference_seconds", "tokens_match_annotation", "duration_ratio", "pause_frames_generated",
            "pause_frames_reference", "pause_ratio", "reference_voiced_fraction", "reference_pitch_mean_hz",
            "reference_pitch_std_semitones", "mel_dtw"]
        assert sample["voice"] == row["speaker"] and sample["text"] == row["text"]
        assert sample["phonemes"] == row["symbols"] and sample["tokens_match_annotation"] is True
        assert sample["generated"] == f"{row['id']}-generated.wav"
        assert sample["reference"] == f"{row['id']}-reference.wav"
        generated, rate = soundfile.read(str(output / "audio" / sample["generated"]))
        reference, _ = soundfile.read(str(output / "audio" / sample["reference"]))
        assert rate == 24000 and soundfile.info(str(output / "audio" / sample["reference"])).subtype == "PCM_16"
        assert sample["generated_seconds"] == round(len(generated) / 24000, 3)
        assert sample["reference_seconds"] == round(row["frames"] * 256 / 24000, 3)
        assert sample["duration_ratio"] == round(len(generated) / len(reference), 3)
        pauses = sum(count for symbol, count in zip(row["symbols"].split(), row["durations"])
                     if symbol in ("<bos>", "<eos>", "<sp>", ",", ".", "?", "!"))
        assert sample["pause_frames_reference"] == pauses == row["qc"]["pause_frames"]
        assert sample["pause_ratio"] == round(sample["pause_frames_generated"] / max(1, pauses), 3)
        assert 0.3 < sample["reference_voiced_fraction"] < 0.9 and sample["mel_dtw"] > 0
        tone = 190.0 if row["speaker"] == "Anna" else 110.0
        assert abs(sample["reference_pitch_mean_hz"] - tone) < 3 and sample["reference_pitch_std_semitones"] < 0.5
        assert sample["attenuated_db"] == (round(20 * math.log10(sample["peak"]), 2) if sample["peak"] > 1 else 0.0)
        assert np.abs(generated).max() <= 1.0
    for sample in samples[8:]:
        assert list(sample)[-1] == "generated_pitch_std_semitones" and len(sample) == 13
        assert sample["text"] == NEW_SENTENCES[int(sample["id"][5:7])] and sample["id"].endswith(sample["voice"])
        assert (output / "audio" / sample["generated"]).exists()
    assert len(list((output / "audio").iterdir())) == 12 + 8

    assert list(report["summary"]) == ["novel", "test", "train"]
    assert list(report["summary"]["train"]) == ["all", "Anna", "Borys"]
    assert report["summary"]["train"]["all"]["samples"] == 4 and report["summary"]["novel"]["Borys"]["samples"] == 2
    assert report["summary"]["train"]["Anna"]["mel_dtw"] == round(np.mean([s["mel_dtw"] for s in samples[:2]]), 4)
    assert report["summary"]["novel"]["all"]["mel_dtw"] is None and report["summary"]["test"]["all"]["generated_wer"] is None
    lines = printed.splitlines()
    assert [json.loads(line) for line in lines[:12]] == [
        {"synthesised": sample["id"], "seconds": sample["generated_seconds"]} for sample in samples]
    assert json.loads("\n".join(lines[12:])) == {"summary": report["summary"], "frontend_token_mismatches": 0}
    assert lines[12] == "{" and lines[13].startswith(' "summary": {')            # indent 1

    # Restricting the voices leaves the summary's labels alone; a dataset sentence among the new ones stops the run.
    assert cli.main(arguments[:6] + [str(tmp_path / "second"), "--label", "t", "--voices", "Borys",
                                     "--new-sentences", "1", "--rows-per-voice", "1", "--splits", "validation",
                                     "--device", "cpu", "--no-recogniser"]) == 0
    second = json.loads((tmp_path / "second" / "report.json").read_text(encoding="utf-8"))
    assert [sample["voice"] for sample in second["samples"]] == ["Borys", "Borys"]
    assert list(second["summary"]["validation"]) == ["all", "Anna", "Borys"]
    assert second["summary"]["validation"]["Anna"]["samples"] == 0
    monkeypatch.setattr("liltts.evaluate.NEW_SENTENCES", ("  кіт спить.\n",))
    with pytest.raises(ValueError, match="part of the annotated data"):
        cli.main(arguments)
    with pytest.raises(ValueError, match="unknown voices: Zed"):
        cli.main(arguments + ["--voices", "Zed"])


# --- the flags kept ----------------------------------------------------------------------------------------

def test_command_line_flags():
    import argparse
    from liltts.batching import add_data_flags

    def flags(parser):
        return {option for action in parser._actions for option in action.option_strings} - {"-h", "--help"}

    commands = cli.build_parser()._subparsers._group_actions[0].choices
    assert flags(commands["prepare"]) == {"--inputs", "--output", "--transcript-column", "--voice-column", "--config",
                                          "--split", "--resume", "--workers"}
    assert flags(commands["annotate"]) == {
        "--features", "--output", "--source-revision", "--config", "--device", "--splits", "--limit", "--resume",
        "--retime", "--retime-band", "--stage", "--shortest-pause-frames", "--weak-sound-share-limit",
        "--lowest-symbol-probability", "--longest-sound-frames", "--lowest-vowel-voicing",
        "--slowest-sounds-per-second", "--fastest-sounds-per-second"}
    assert flags(commands["evaluate"]) == {
        "--checkpoint", "--annotations", "--output", "--label", "--splits", "--train-selection", "--rows-per-voice",
        "--voices", "--new-sentences", "--device", "--recogniser-model", "--recogniser-device", "--no-recogniser",
        "--seed", "--speed", "--pitch-span"}
    assert flags(commands["parameters"]) == {"--config"}
    trainer = argparse.ArgumentParser()
    add_data_flags(trainer)
    assert flags(trainer) == {"--train", "--validation", "--config", "--styles", "--focus", "--strengths",
                              "--balanced-rows", "--oversample", "--frames-per-batch", "--batch-rows-limit",
                              "--validation-rows", "--seed", "--keep-recorded-voicing", "--lazy-read"}
    defaults = vars(commands["annotate"].parse_args(["--features", "f", "--output", "o", "--source-revision", "r"]))
    assert defaults["device"] == "cuda" and defaults["splits"] == ["train", "validation", "test"]
    assert (defaults["limit"], defaults["retime"], defaults["retime_band"], defaults["stage"]) == (None, 0, 4, "ctc")
    assert [defaults[name] for name in ("shortest_pause_frames", "weak_sound_share_limit",
                                        "lowest_symbol_probability", "longest_sound_frames", "lowest_vowel_voicing",
                                        "slowest_sounds_per_second", "fastest_sounds_per_second")] \
        == [7, 0.25, 0.5, 70, 0.5, 4.0, 30.0]
    defaults = vars(commands["evaluate"].parse_args(["--checkpoint", "c", "--annotations", "a", "--output", "o",
                                                     "--label", "t"]))
    assert (defaults["rows_per_voice"], defaults["new_sentences"], defaults["recogniser_model"],
            defaults["recogniser_device"], defaults["seed"], defaults["speed"], defaults["pitch_span"],
            defaults["voices"], defaults["train_selection"]) == (4, 8, "large-v3-turbo", "cuda", 0, 1.0, 1.0, None, None)
    defaults = vars(commands["prepare"].parse_args(["--inputs", "a", "b", "--output", "o", "--split", "test"]))
    assert (defaults["inputs"], defaults["transcript_column"], defaults["voice_column"], defaults["workers"],
            defaults["resume"]) == (["a", "b"], "text", "voice_id", 1, False)
