import gzip
import json
import lzma
import re
import zipfile
from collections import Counter

import pytest

from conftest import build
from liltts import cli, stress_lite, web
from liltts import ukrainian as rules
from liltts.checkpoint import write_container
from liltts.text import AUTO_STRESS_VARIABLE


def test_mark_positions():
    assert web.mark_positions("замоˈк") == (4,)
    assert web.mark_positions("жоˈвто-блакиˈтний") == (2, 11)
    assert web.mark_positions("п'яˈть") == (3,)
    assert web.mark_positions("привіт") == ()


def test_corpus_readings(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text('{"text": "Стариˈй замоˈк. Замоˈк стоїть."}\n\n{"text": "Заˈмок на двеˈрях, об\'єˈкт"}\n',
                     encoding="utf-8")
    second.write_text('{"text": "Заˈмок на двеˈрях, об\'єˈкт"}\n{"text": "заˈмок"}\n', encoding="utf-8")
    readings = web.corpus_readings([first, second])
    assert readings["замок"] == {(4,): 2, (2,): 2}         # the repeated text counts once
    assert readings["старий"] == {(5,): 1} and readings["об'єкт"] == {(4,): 1}
    assert "стоїть" not in readings and "на" not in readings


def test_stress_entries(monkeypatch):
    pytest.importorskip("ukrainian_word_stress")
    every = rules.lexicon()

    class Few:                                          # three forms of the package's own dictionary
        def keys(self):
            return ["замок", "привіт", "п'ять"]

        def __getitem__(self, word):
            return every[word]

    monkeypatch.setattr(rules, "lexicon", Few)
    assert dict(web.stress_entries({})) == {"замок": (2,), "привіт": (5,), "п'ять": ()}
    common = {"замок": Counter({(4,): 3, (2,): 1}), "привіт": Counter({(2,): 9})}
    assert dict(web.stress_entries(common)) == {"замок": (4,), "привіт": (5,), "п'ять": ()}
    unknown = {"замок": Counter({(1,): 3, (4,): 2})}              # the dictionary has no such reading: next one
    assert dict(web.stress_entries(unknown))["замок"] == (4,)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_web_export(tmp_path, monkeypatch, capsys):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("num2words")
    monkeypatch.setenv(AUTO_STRESS_VARIABLE, "0")
    monkeypatch.setattr(web, "build_stress_dictionary", lambda corpus=(): pytest.fail("must not be rebuilt"))
    # A low sampling rate lets the tiny model pass the one-second check.
    write_container(tmp_path / "model.pt", build(sampling_rate_hz=200), step=42)
    site = tmp_path / "site"
    site.mkdir()
    packed = stress_lite.pack([("замок", (2,)), ("привіт", (5,))])
    (site / "stress.bin.xz").write_bytes(lzma.compress(packed, format=lzma.FORMAT_XZ))

    assert cli.main(["export-web", "--checkpoint", str(tmp_path / "model.pt"), "--output", str(site)]) == 0
    assert sorted(p.name for p in site.iterdir()) == ["config.json", "model.onnx", "phonemizer.zip", "stress.bin.gz",
                                                      "stress.bin.xz"]
    raw = (site / "stress.bin.gz").read_bytes()
    assert gzip.decompress(raw) == packed and raw[4:8] == bytes(4)
    names = zipfile.ZipFile(site / "phonemizer.zip").namelist()
    package = web.__name__.split(".")[0]
    assert names[:4] == [f"{package}/{name}" for name in ("__init__.py", "text.py", "ukrainian.py", "stress_lite.py")]
    assert "num2words/lang_UK.py" in names and names[4:] == sorted(names[4:])

    text = (site / "config.json").read_text(encoding="utf-8")
    config = json.loads(text)
    assert text.endswith("}\n") and text.startswith('{\n "sample_rate": 200,') and "…" in text
    assert list(config)[-4:] == ["model", "parameters", "files", "version"] and list(config)[0] == "sample_rate"
    assert config["model"] == {"max_tokens": 512, "max_frames": 3000}
    assert config["parameters"] == sum(p.numel() for p in build().parameters())
    assert list(config["files"]) == ["model.onnx", "stress.bin.xz", "stress.bin.gz", "phonemizer.zip"]
    assert all(config["files"][name] == (site / name).stat().st_size for name in config["files"])
    assert re.fullmatch(r"42-[0-9a-f]{12}", config["version"]) and config["step"] == 42
    assert "version 42-" in capsys.readouterr().out

    # A second export keeps the dictionary files; a checkpoint that fails the check writes no config.
    stamps = [(site / name).stat().st_mtime_ns for name in ("stress.bin.xz", "stress.bin.gz")]
    (site / "config.json").unlink()
    write_container(tmp_path / "short.pt", build(), step=43)
    with pytest.raises(RuntimeError):
        cli.main(["export-web", "--checkpoint", str(tmp_path / "short.pt"), "--output", str(site)])
    assert not (site / "config.json").exists()
    assert stamps == [(site / name).stat().st_mtime_ns for name in ("stress.bin.xz", "stress.bin.gz")]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_export_onnx_command(tmp_path, capsys):
    pytest.importorskip("onnx")
    write_container(tmp_path / "model.pt", build(), step=5)
    arguments = ["export-onnx", "--checkpoint", str(tmp_path / "model.pt"), "--output", str(tmp_path / "x" / "tts.onnx")]
    assert cli.main(arguments + ["--opset", "18"]) == 0
    text = (tmp_path / "x" / "tts.json").read_text(encoding="utf-8")
    assert json.loads(text)["step"] == 5 and text.startswith('{\n "sample_rate"') and text.endswith("true\n}\n")
    assert "tts.onnx" in capsys.readouterr().out
    import onnx
    assert onnx.load(str(tmp_path / "x" / "tts.onnx")).opset_import[0].version == 18
    with pytest.raises(ValueError):
        cli.main(arguments + ["--noise-input"])
