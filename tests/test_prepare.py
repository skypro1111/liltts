import datetime
import fcntl
import io
import json
import math
import shutil

import numpy as np
import pytest
import soundfile
import torch

import datakit
from liltts import cli
from liltts.config import Config, data_config
from liltts.features import acoustic_fingerprint, acoustic_record, analyse, earlier_fingerprint
from liltts.prepare import prepare
from liltts.records import (append_record, dec, file_hash, raw_json, read_record, read_records, record_hash,
                           recover_records, sha256, storable, text_hash, write_record)

RATE, SHIFT = datakit.RATE, datakit.SHIFT


def quiet_prepare(*args, **options):
    out = io.StringIO()
    counts = prepare(*args, out=out, **options)
    return counts, [json.loads(line) for line in out.getvalue().splitlines()]


def tone(frames, amplitude=0.2):
    return (amplitude * np.sin(2 * np.pi * 150 * np.arange(frames * SHIFT) / RATE)).astype(np.float32)


# --- configuration and fingerprints ------------------------------------------------------------

def test_data_configuration(tmp_path):
    default = data_config()
    assert default.voice_names == ("F2", "M2") and default.frame_limit == 3000 and default.pitch_floor_hz == 50.0
    assert default.waveform_method == "source_filter"       # the data tools never look at the method
    path = tmp_path / "config.json"
    path.write_text('{"voice_names": ["A"], "waveform_method": "neural", "pitch_floor_hz": 50}')
    assert data_config(path).voice_names == ("A",) and type(data_config(path).pitch_floor_hz) is int
    for bad in ('{"waveform_method": "neural"}', '{"voice_names": ["A"], "surprise": 1}',
                '{"voice_names": ["A"], "waveform_method": "other"}', '{"voice_names": ["A", "A"]}'):
        path.write_text(bad)
        with pytest.raises(ValueError):
            data_config(path)
    with pytest.raises(ValueError):     # the switch is not a key and the model still needs the neural method
        Config.from_dict({"voice_names": ["A"], "any_waveform_method": True})


def test_acoustic_fingerprint():
    config = data_config()
    assert list(acoustic_record(config)) == ["sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max",
                                             "pyin_resolution", "pyin_thresholds", "feature_version",
                                             "pitch_reference_hz", "log_floor"]
    assert json.dumps(acoustic_record(config), sort_keys=True) == (
        '{"f0_max": 600.0, "f0_min": 50.0, "feature_version": 2, "hop": 256, "log_floor": 1e-05, "n_fft": 1024, '
        '"n_mels": 80, "pitch_reference_hz": 200, "pyin_resolution": 0.2, "pyin_thresholds": 50, '
        '"sample_rate": 24000}')
    assert acoustic_fingerprint(config) == "b88e83a5e0a102d08259766227507abdbd298163acd1056b730a6323f9a58cf1"
    assert earlier_fingerprint(config) == "8b1517b100ff83bbd732952b23880cef2d6e761e3f8e996aa0e9d5373e095ee1"
    # Voices and model sizes do not enter; an integer where a real stood does.
    assert acoustic_fingerprint(Config(voice_names=("x",), model_width=64, any_waveform_method=True)) \
        == acoustic_fingerprint(config)
    assert acoustic_fingerprint(Config(voice_names=("x",), pitch_floor_hz=50, any_waveform_method=True)) \
        != acoustic_fingerprint(config)
    assert acoustic_fingerprint(Config(voice_names=("x",), pitch_unit_hz=180.0, any_waveform_method=True)) \
        == acoustic_fingerprint(config)


# --- record files --------------------------------------------------------------------------------

def test_json_forms_and_hashes():
    assert raw_json({"a": "ї", "b": [0.2, 50.0, 1e-05, -74.1, 3, None, True]}) \
        == '{"a": "ї", "b": [0.2, 50.0, 1e-05, -74.1, 3, null, true]}'
    assert record_hash({"b": "ї", "a": 1}) == sha256('{"a": 1, "b": "\\u0457"}')
    assert text_hash("  так \u0085\n") == sha256("так")
    assert sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    with pytest.raises(ValueError):
        raw_json({"x": float("nan")}, strict=True)
    assert raw_json(float("inf")) == "Infinity"
    # Decimal rounding of the exact binary value; a numpy scalar must not round its own way.
    assert dec(1 / 160, 4) == 0.0063 and dec(np.float64(1 / 160), 4) == 0.0063
    assert float(np.rint(1 / 160 * 10 ** 4) / 10 ** 4) == 0.0062


def test_record_files(tmp_path):
    path = tmp_path / "rows.jsonl"
    assert recover_records(path) == []
    with open(path, "w", encoding="utf-8") as handle:
        append_record(handle, {"id": "a", "text": "рядок далі"})
        append_record(handle, {"id": "b"}, durable=False)
        with pytest.raises(ValueError):
            append_record(handle, {"x": float("nan")})
        handle.write('{"id": "c", "te')                     # an append that was interrupted
    assert path.read_bytes().count(b"\n") == 2              # U+2028 inside a string is data, not a line end
    assert recover_records(path) == [{"id": "a", "text": "рядок далі"}, {"id": "b"}]
    assert path.read_bytes().endswith(b'{"id": "b"}\n')     # the half line is cut off the file
    assert read_records(path) == recover_records(path)
    path.write_bytes(b'{"id": "a"}\nnot json\n{"id": "b"}\n')
    with pytest.raises(ValueError, match="damaged"):
        recover_records(path)
    path.write_bytes(b'{"id": "a"}\n  \n\n{"id": "b"}')
    assert read_records(path) == [{"id": "a"}, {"id": "b"}]

    target = tmp_path / "one.json"
    write_record(target, {"complete": True, "name": "ї"})
    assert target.read_text(encoding="utf-8") == '{"complete": true, "name": "ї"}\n'
    assert not (tmp_path / "one.json.tmp").exists() and read_record(target) == {"complete": True, "name": "ї"}
    assert file_hash(target) == sha256(target.read_bytes())


def test_storable():
    assert storable({"a": [1, 2.5, None, True, "x", (3,)], 5: float("nan"), None: float("-inf")}) \
        == {"a": [1, 2.5, None, True, "x", [3]], "5": "nan", "None": "-inf"}
    assert storable(float("inf")) == "inf"
    for data in (b"abc", bytearray(b"abc"), memoryview(b"abc")):
        assert storable(data) == {"binary_bytes": 3, "sha256": sha256(b"abc")}
    for value, name in (({1}, "set"), (datetime.datetime(2026, 1, 1), "datetime")):
        with pytest.raises(TypeError, match=f"^unsupported provenance type: {name}$"):
            storable(value)


# --- features ---------------------------------------------------------------------------------------

def formula_features(wave, bands=80, size=1024):
    """Mel and energy straight from the formulas, in double precision."""
    padded = np.concatenate([np.zeros(size // 2), wave.astype(np.float64), np.zeros(size // 2)])
    frames = np.stack([padded[i * SHIFT:i * SHIFT + size] for i in range(len(wave) // SHIFT)])
    window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(size) / size))
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2

    def to_mel(f):
        return np.where(f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27))

    def to_hz(m):
        return np.where(m < 15, m * (200 / 3), 1000 * np.exp((m - 15) * (np.log(6.4) / 27)))

    points = to_hz(np.linspace(to_mel(np.float64(0)), to_mel(np.float64(RATE / 2)), bands + 2))
    bins = np.arange(size // 2 + 1) * RATE / size
    weights = np.stack([np.maximum(0, np.minimum((bins - points[j]) / (points[j + 1] - points[j]),
                                                 (points[j + 2] - bins) / (points[j + 2] - points[j + 1])))
                        * 2 / (points[j + 2] - points[j]) for j in range(bands)])
    return np.log(np.maximum(power @ weights.T, 1e-5)), np.log(np.maximum(np.sqrt((frames ** 2).mean(1)), 1e-5))


def test_features_follow_the_formulas():
    config = data_config()
    samples = datakit.render("тато тут, а ми там.", "Anna")[:-100]      # not a whole number of frames
    wave, mel, prosody = analyse(samples, config)
    frames = math.ceil(len(samples) / SHIFT)
    assert wave.dtype == mel.dtype == prosody.dtype == np.float32
    assert wave.shape == (frames * SHIFT,) and mel.shape == (frames, 80) and prosody.shape == (frames, 3)
    assert np.array_equal(wave[:len(samples)], samples) and not wave[len(samples):].any()
    expected_mel, expected_energy = formula_features(wave)
    assert np.abs(mel - expected_mel).max() < 1e-4
    assert np.abs(prosody[:, 2] - expected_energy).max() < 1e-5
    assert mel.min() >= np.float32(np.log(np.float32(1e-5)))

    pitch, voiced = prosody[:, 0], prosody[:, 1]
    assert set(np.unique(voiced)) == {0.0, 1.0} and not pitch[voiced == 0].any()
    # The reading opens with silence, then a voiceless sound, then a vowel on a 190 Hz tone.
    assert not voiced[:4].any() and voiced[14:17].all()
    assert np.abs(pitch[14:17] - math.log(190 / 200)).max() < 0.02


# --- the preparation command -------------------------------------------------------------------------

def test_files_of_a_feature_directory(corpus, features):
    config, fingerprint = corpus.config, acoustic_fingerprint(corpus.config)
    assert (features / "features.json").read_text() == raw_json(
        {"fingerprint": fingerprint, "fields": acoustic_record(config)}) + "\n"
    for split, manifest in corpus.manifests.items():
        assert (features / f"{split}.lock").read_bytes() == b""
        assert (features / f"{split}.rejected.jsonl").read_bytes() == b""
        rows = read_records(features / f"{split}.jsonl")
        assert read_record(features / f"{split}.preparation.json") == {
            "identity": {"acoustic": fingerprint,
                         "sources": [{"path": str(manifest.resolve()), "sha256": file_hash(manifest)}],
                         "text_column": "text", "speaker_column": "voice_id", "speakers": ["Anna", "Borys"],
                         "admission": {"max_frames": 600, "min_frames": 32}},
            "complete": True, "accepted": len(rows), "rejected": 0}
        inputs = read_records(manifest)
        assert [row["id"] for row in rows] == [row["id"] for row in inputs]        # input order
        for number, (row, source) in enumerate(zip(rows, inputs)):
            samples = datakit.render(source["text"], source["voice_id"], seed=number // 2)
            frames = datakit.frames_of(samples)
            assert list(row) == ["record_key", "id", "path", "acoustic", "text_hash", "text", "speaker",
                                 "source_file", "provenance", "frames"]
            assert row == {"record_key": f"0:{number}", "id": source["id"],
                           "path": f"{split}/{sha256(source['id'])}.pt", "acoustic": fingerprint,
                           "text_hash": text_hash(source["text"]), "text": source["text"],
                           "speaker": source["voice_id"], "source_file": str(manifest),
                           "provenance": {"origin": "synthetic"}, "frames": frames}
            stored = torch.load(features / row["path"], weights_only=True)
            assert list(stored) == ["wave", "mel", "prosody", "speaker"]
            assert stored["speaker"] == config.voice_names.index(source["voice_id"])
            assert all(stored[key].dtype == torch.float32 for key in ("wave", "mel", "prosody"))
            assert stored["wave"].shape == (frames * SHIFT,) and stored["mel"].shape == (frames, 80)
            assert stored["prosody"].shape == (frames, 3)
            assert np.array_equal(stored["wave"].numpy(), samples)
        assert not list((features / split).glob("*.tmp"))


def write_wave(folder, name, samples, rate=RATE, subtype="FLOAT"):
    soundfile.write(str(folder / name), samples, rate, subtype=subtype)
    return name


def test_every_refusal(tmp_path, capsys):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(datakit.CONFIG))
    good = tone(40)
    files = {
        "good": write_wave(tmp_path, "good.wav", good, subtype="PCM_16"),
        "stereo": write_wave(tmp_path, "stereo.wav", np.stack([good, np.zeros_like(good)], axis=1)),
        "rate": write_wave(tmp_path, "rate.wav", good, rate=16000),
        "short": write_wave(tmp_path, "short.wav", tone(31)),
        "long": write_wave(tmp_path, "long.wav", tone(601)),
        "edge": write_wave(tmp_path, "edge.wav", tone(600)[:-255]),
        "nan": write_wave(tmp_path, "nan.wav", np.where(np.arange(40 * SHIFT) == 7, np.nan, good).astype(np.float32)),
        "loud": write_wave(tmp_path, "loud.wav", tone(40, 1.5)),
        "silent": write_wave(tmp_path, "silent.wav", np.zeros(40 * SHIFT, dtype=np.float32)),
    }

    def row(name, **changes):
        return json.dumps({"id": name, "text": "так, так.", "voice_id": "Anna", "audio": files["good"], **changes},
                          ensure_ascii=False)

    lines = [
        row("a"),                                           # 0 accepted
        "[1, 2]",                                           # 1
        '{"id": "broken",',                                 # 2
        "",                                                 #   (blank lines do not count)
        "   ",
        json.dumps({"text": "x", "voice_id": "Anna"}),      # 3
        row(""),                                            # 4
        row(5),                                             # 5
        row("a"),                                           # 6 duplicate
        row("b", split="test"),                             # 7
        json.dumps({"id": "c", "voice_id": "Anna", "audio": files["good"]}),    # 8
        json.dumps({"id": "d", "text": "так", "audio": files["good"]}),         # 9
        row("e", text="  \n"),                              # 10
        row("f", text=7),                                   # 11
        row("g", voice_id="Zed"),                           # 12
        json.dumps({"id": "h", "text": "так", "voice_id": "Anna"}),             # 13
        row("i", audio=None),                               # 14
        row("j", text="так \\ud800").replace("\\\\", "\\"),  # 15 cannot be written as UTF-8
        row("k", audio=files["rate"]),                      # 16
        row("l", audio=files["short"]),                     # 17
        row("m", audio=files["long"]),                      # 18
        row("n", audio=files["nan"]),                       # 19
        row("o", audio=files["loud"]),                      # 20
        row("p", audio=files["silent"]),                    # 21
        row("q", audio="missing.wav"),                      # 22
        row("k"),                                           # 23 its id was taken by a row refused for its audio
        row("s", audio=files["stereo"], split="train", text_id="t1", origin=None, source_id=3,
            source_license="CC0", source_url="u", teacher_model=float("nan"), reference_audio=[1, {"k": 2.5}]),  # 24
        row("t", audio={"bytes": None, "path": files["edge"]}),                 # 25 accepted: exactly 600 frames
        "nonsense",                                         # 26
    ]
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = tmp_path / "features"
    status = cli.main(["prepare", "--inputs", str(manifest), "--output", str(output), "--split", "train",
                       "--config", str(config_path)])
    assert status == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == ['{"accepted": 3, "rejected": 24, "manifest": "%s"}' % (output / "train.jsonl")]

    accepted = read_records(output / "train.jsonl")
    assert [(row["record_key"], row["id"], row["frames"]) for row in accepted] \
        == [("0:0", "a", 40), ("0:24", "s", 40), ("0:25", "t", 600)]
    assert accepted[1]["provenance"] == {"text_id": "t1", "origin": None, "source_id": 3, "source_license": "CC0",
                                         "source_url": "u", "teacher_model": "nan",
                                         "reference_audio": [1, {"k": 2.5}]}
    assert list(accepted[1]["provenance"]) == ["text_id", "origin", "source_id", "source_license", "source_url",
                                               "teacher_model", "reference_audio"]
    assert accepted[0]["provenance"] == {}
    stored = torch.load(output / accepted[1]["path"], weights_only=True)
    assert np.allclose(stored["wave"].numpy(), good / 2, atol=1e-7)        # two channels become their mean
    pcm = torch.load(output / accepted[0]["path"], weights_only=True)["wave"].numpy()
    assert np.abs(pcm - good).max() < 1 / 32768                             # integers are scaled to +-1

    rejected = read_records(output / "train.rejected.jsonl")
    assert all(list(row) == ["record_key", "id", "source", "reason"] and row["source"] == str(manifest)
               for row in rejected)
    found = {row["record_key"]: (row["id"], row["reason"]) for row in rejected}
    silent = "ValueError: audio is clipped/out of range or effectively silent"
    assert found == {
        "0:1": ("None", "ValueError: row must be an object"),
        "0:2": ("None", found["0:2"][1]),
        "0:3": ("None", "ValueError: row must have a stable nonempty string id"),
        "0:4": ("", "ValueError: row must have a stable nonempty string id"),
        "0:5": ("5", "ValueError: row must have a stable nonempty string id"),
        "0:6": ("a", "ValueError: duplicate id"),
        "0:7": ("b", "ValueError: row split differs from --split"),
        "0:8": ("c", "KeyError: 'text'"),
        "0:9": ("d", "KeyError: 'voice_id'"),
        "0:10": ("e", "ValueError: text must be a nonempty string"),
        "0:11": ("f", "ValueError: text must be a nonempty string"),
        "0:12": ("g", "ValueError: unknown speaker 'Zed'; expected ('Anna', 'Borys')"),
        "0:13": ("h", "KeyError: 'audio'"),
        "0:14": ("i", "TypeError: unsupported operand type(s) for /: 'PosixPath' and 'NoneType'"),
        "0:15": ("j", found["0:15"][1]),
        "0:16": ("k", "ValueError: expected 24000 Hz; got 16000. Resample explicitly before preparation"),
        "0:17": ("l", "ValueError: audio duration outside admission limits"),
        "0:18": ("m", "ValueError: audio duration outside admission limits"),
        "0:19": ("n", "ValueError: expected finite mono audio"),
        "0:20": ("o", silent),
        "0:21": ("p", silent),
        "0:22": ("q", found["0:22"][1]),
        "0:23": ("k", "ValueError: duplicate id"),
        "0:26": ("None", found["0:26"][1]),
    }
    assert found["0:2"][1].startswith("ValueError: Expecting ") and "line 2 column 1" in found["0:2"][1]
    assert found["0:26"][1] == "ValueError: Expecting value: line 1 column 1 (char 0)"
    assert found["0:15"][1].startswith("UnicodeEncodeError: ")
    assert found["0:22"][1].startswith("LibsndfileError: Error opening ")
    assert read_record(output / "train.preparation.json")["rejected"] == 24
    assert len(list((output / "train").iterdir())) == 3


def test_one_voice_and_nothing_accepted(tmp_path, capsys):
    (tmp_path / "config.json").write_text('{"voice_names": ["Anna"]}')
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text('{"id": "a", "text": "так", "voice_id": "Borys", "audio": "x.wav"}\n')
    arguments = ["prepare", "--inputs", str(manifest), "--output", str(tmp_path / "out"), "--split", "test",
                 "--config", str(tmp_path / "config.json")]
    assert cli.main(arguments) == 1
    assert capsys.readouterr().err.strip()
    assert read_records(tmp_path / "out" / "test.rejected.jsonl")[0]["reason"] \
        == "ValueError: unknown speaker 'Borys'; expected ('Anna',)"
    assert read_record(tmp_path / "out" / "test.preparation.json")["complete"] is True      # written all the same


def test_parquet_and_columns(tmp_path):
    import pyarrow
    import pyarrow.parquet

    def encoded(samples):
        buffer = io.BytesIO()
        soundfile.write(buffer, samples, RATE, format="WAV", subtype="FLOAT")
        return buffer.getvalue()

    write_wave(tmp_path, "file.wav", tone(33))
    count = 20      # more than one batch of 16
    table = pyarrow.table({
        "id": [f"row{n}" for n in range(count)],
        "sentence": ["так, так."] * count,
        "who": ["Borys"] * (count - 1) + ["Zed"],
        "audio": [{"bytes": encoded(tone(40)), "path": None}, {"bytes": None, "path": "file.wav"}]
        + [{"bytes": encoded(tone(34 + n)), "path": "ignored.wav"} for n in range(count - 2)],
        "reference_audio": [b"abc"] + [None] * (count - 1),
        "origin": [None, None, datetime.datetime(2026, 1, 2)] + [None] * (count - 3),
    })
    pyarrow.parquet.write_table(table, tmp_path / "rows.parquet")
    other = tmp_path / "more.jsonl"
    other.write_text(json.dumps({"id": "extra", "sentence": "так", "who": "Anna", "audio": str(tmp_path / "file.wav")})
                     + "\n")
    output = tmp_path / "features"
    (accepted, rejected), _ = quiet_prepare([tmp_path / "rows.parquet", other], output, "validation",
                                            transcript_column="sentence", voice_column="who",
                                            config=data_config(corpus_config(tmp_path)))
    assert (accepted, rejected) == (19, 2)
    rows = read_records(output / "validation.jsonl")
    assert [row["record_key"] for row in rows] == [f"0:{n}" for n in range(count) if n not in (2, 19)] + ["1:0"]
    assert [row["frames"] for row in rows[:3]] == [40, 33, 35]
    assert rows[0]["provenance"] == {"origin": None, "reference_audio": {"binary_bytes": 3, "sha256": sha256(b"abc")}}
    assert rows[-1]["source_file"] == str(other) and rows[-1]["frames"] == 33     # an absolute audio path
    reasons = {row["record_key"]: row["reason"] for row in read_records(output / "validation.rejected.jsonl")}
    assert reasons == {"0:2": "TypeError: unsupported provenance type: datetime",
                       "0:19": "ValueError: unknown speaker 'Zed'; expected ('Anna', 'Borys')"}
    identity = read_record(output / "validation.preparation.json")["identity"]
    assert [source["path"] for source in identity["sources"]] \
        == [str((tmp_path / "rows.parquet").resolve()), str(other.resolve())]
    assert identity["text_column"] == "sentence" and identity["speaker_column"] == "who"

    with pytest.raises(ValueError, match="jsonl or .parquet"):
        quiet_prepare([tmp_path / "file.wav"], tmp_path / "other", "train")
    assert not (tmp_path / "other").exists()


def corpus_config(folder):
    path = folder / "config.json"
    path.write_text(json.dumps(datakit.CONFIG))
    return path


def snapshot(folder, split):
    return {name: (folder / name).read_bytes() for name in
            (f"{split}.jsonl", f"{split}.rejected.jsonl", f"{split}.preparation.json", "features.json")}


def test_resume(corpus, features, tmp_path):
    manifest, config = corpus.manifests["validation"], corpus.config
    output = tmp_path / "features"
    shutil.copytree(features, output)
    finished = snapshot(output, "validation")

    with pytest.raises(ValueError, match="already prepared"):
        quiet_prepare([manifest], output, "validation", config=config)
    counts, printed = quiet_prepare([manifest], output, "validation", config=config, resume=True)
    assert counts == (4, 0) and snapshot(output, "validation") == finished          # nothing left to do
    assert printed == [{"accepted": 4, "rejected": 0, "manifest": str(output / "validation.jsonl")}]

    # An interrupted run: the last row half written, its feature file gone, the split not complete.
    lines = finished["validation.jsonl"].splitlines(keepends=True)
    (output / "validation.jsonl").write_bytes(b"".join(lines[:-1]) + lines[-1][:25])
    last = json.loads(lines[-1])
    (output / last["path"]).unlink()
    write_record(output / "validation.preparation.json",
                 {"identity": read_record(output / "validation.preparation.json")["identity"], "complete": False})
    assert quiet_prepare([manifest], output, "validation", config=config, resume=True)[0] == (4, 0)
    assert snapshot(output, "validation") == finished and (output / last["path"]).exists()

    # What must stop a run.
    (output / last["path"]).unlink()
    with pytest.raises(ValueError, match="missing"):
        quiet_prepare([manifest], output, "validation", config=config, resume=True)
    other = tmp_path / "other.jsonl"
    other.write_bytes(manifest.read_bytes())
    for arguments, options in ((([other], output, "validation"), {}),
                               (([manifest], output, "validation"), {"transcript_column": "sentence"}),
                               (([manifest, manifest], output, "validation"), {})):
        with pytest.raises(ValueError, match="changed"):
            quiet_prepare(*arguments, config=config, resume=True, **options)

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="without train.preparation.json"):
        quiet_prepare([corpus.manifests["train"]], fresh, "train", config=config, resume=True)
    with open(fresh / "test.lock", "a") as handle:          # another process is preparing this split
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another preparation"):
            quiet_prepare([corpus.manifests["test"]], fresh, "test", config=config)
    assert not (fresh / "test.jsonl").exists()


def test_other_settings_in_one_directory(corpus, features, tmp_path):
    output = tmp_path / "features"
    shutil.copytree(features, output)
    for name in ("test.jsonl", "test.rejected.jsonl", "test.preparation.json"):
        (output / name).unlink()
    changed = Config(voice_names=corpus.config.voice_names, frame_limit=600, analysis_mel_bands=40,
                     any_waveform_method=True)
    with pytest.raises(ValueError, match="other acoustic settings"):
        quiet_prepare([corpus.manifests["test"]], output, "test", config=changed)
    assert quiet_prepare([corpus.manifests["test"]], output, "test", config=corpus.config, resume=True)[0] == (4, 0)


def test_workers_and_progress(corpus, features, tmp_path, monkeypatch):
    """Several worker processes give the same manifest and the same tensors as one."""
    monkeypatch.setattr("liltts.prepare.REPORT_EVERY", 3)
    manifest = corpus.manifests["train"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "text": "", "voice_id": "Anna", "audio": "a.wav"}\n'
                   '{"id": "y", "text": "так", "voice_id": "Anna", "audio": "nowhere.wav"}\n')
    counts, printed = quiet_prepare([manifest, bad], tmp_path / "out", "train", config=corpus.config, workers=2)
    assert counts == (8, 2)
    assert printed == [{"processed": 3, "accepted": 2, "rejected": 1}, {"processed": 6, "accepted": 5, "rejected": 1},
                       {"processed": 9, "accepted": 8, "rejected": 1},
                       {"accepted": 8, "rejected": 2, "manifest": str(tmp_path / "out" / "train.jsonl")}]
    assert (tmp_path / "out" / "train.jsonl").read_bytes() == (features / "train.jsonl").read_bytes()
    # The row refused by a cheap check is written at once, before the group being collected.
    assert [row["record_key"] for row in read_records(tmp_path / "out" / "train.rejected.jsonl")] == ["1:0", "1:1"]
    for row in read_records(features / "train.jsonl"):
        one = torch.load(features / row["path"], weights_only=True)
        many = torch.load(tmp_path / "out" / row["path"], weights_only=True)
        assert all(torch.equal(one[key], many[key]) for key in ("wave", "mel", "prosody"))
