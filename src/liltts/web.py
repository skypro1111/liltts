"""The web export: one directory with everything the browser client downloads."""

import gzip
import hashlib
import json
import logging
import lzma
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import stress_lite
from . import ukrainian as rules
from .checkpoint import load_checkpoint
from .export import DEFAULT_OPSET, export_onnx, input_names, write_json
from .text import phonemize

GRAPH, STRESS_XZ, STRESS_GZ, FRONTEND_ZIP, CONFIG = \
    "model.onnx", "stress.bin.xz", "stress.bin.gz", "phonemizer.zip", "config.json"
CHECK_TEXT = "Добрий день! Це перевірка синтезу мовлення у вашому браузері."
SPOT_CHECKS = 5000
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")     # the stress mark is a letter for this pattern


# --- stress dictionary ---------------------------------------------------------------------

def mark_positions(marked):
    """Offsets in the unmarked word at which the stress marks of ``marked`` stand."""
    marks = [i for i, char in enumerate(marked) if char == rules.STRESS]
    return tuple(i - earlier for earlier, i in enumerate(marks))


def corpus_readings(paths):
    """{lower-case word: Counter of its stress readings} over the distinct texts of JSON-lines files."""
    texts = {}
    for path in paths:
        with open(path, encoding="utf-8") as lines:
            texts.update((json.loads(line)["text"], None) for line in lines if line.strip())
    readings = defaultdict(Counter)
    for text in texts:
        for word in _WORD.findall(rules.normalize(text)):
            if rules.STRESS in word:
                readings[word.replace(rules.STRESS, "").lower()][mark_positions(word)] += 1
    return readings


def stress_entries(readings):
    """(word form, stress positions) for every form the stress package knows.

    A form gets what the package's dictionary-only mode places from the form's own stored value,
    taking the first reading; the whole form is one token there, a phrase too. A heteronym is a
    form whose first stored value holds more than one reading: for it the reading most frequent
    in the corpus wins when it is one of those readings.
    """
    from ukrainian_word_stress.stressify_ import OnAmbiguity, _accent_positions_from_values, _parse_dictionary_value

    logging.getLogger("ukrainian_word_stress").setLevel(logging.ERROR)    # forms without stress data are reported one by one
    forms = rules.lexicon()
    if not hasattr(forms, "keys"):
        raise RuntimeError("the dictionary of ukrainian-word-stress is not available")
    for word in forms.keys():
        values = forms[word]
        positions = tuple(_accent_positions_from_values(values, {"text": word}, OnAmbiguity.First))
        known = {tuple(accents) for _, accents in _parse_dictionary_value(values[0])}
        if len(known) > 1:
            for reading, _ in readings.get(word.lower(), Counter()).most_common():
                if reading in known:
                    positions = reading
                    break
        yield word, positions


def build_stress_dictionary(corpus_paths=()):
    entries = [entry for entry in stress_entries(corpus_readings(corpus_paths))
               if len(entry[0].encode("utf-8")) < 256]
    packed = stress_lite.pack(entries)
    lexicon = stress_lite.Lexicon(packed)
    for word, positions in entries[::max(1, len(entries) // SPOT_CHECKS)]:
        if lexicon.get(word) != tuple(positions):
            raise RuntimeError(f"the packed stress dictionary disagrees with its source on {word!r}")
    return lzma.compress(packed, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME)


# --- the other files -----------------------------------------------------------------------

def write_frontend_archive(path):
    """The text front end as sources for a Python interpreter running in the page."""
    import num2words
    package = Path(__file__).parent
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        # A stub: the page must not import anything but the text modules.
        archive.writestr(f"{package.name}/__init__.py", '"""Text front end."""\n')
        for name in ("text.py", "ukrainian.py", "stress_lite.py"):
            archive.write(package / name, f"{package.name}/{name}")
        for source in sorted(Path(num2words.__file__).parent.glob("*.py")):
            archive.write(source, f"num2words/{source.name}")


def check_graph(path, model):
    """Speak a fixed text through ONNX Runtime; returns the seconds the run took."""
    import onnxruntime
    phonemes = phonemize(CHECK_TEXT)
    feed = {"tokens": np.array([phonemes.ids], dtype=np.int64), "stress": np.array([phonemes.stress], dtype=np.int64),
            "voice": np.zeros(1, dtype=np.int64), "speed": np.ones(1, dtype=np.float32),
            "pitch_shift": np.zeros(1, dtype=np.float32), "pitch_range": np.ones(1, dtype=np.float32),
            "style": np.ones(1, dtype=np.int64), "style_strength": np.ones(1, dtype=np.float32),
            "style_weights": np.zeros((1, len(model.config.style_names) + 1), dtype=np.float32)}
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    started = time.perf_counter()
    audio = session.run(["audio"], {name: feed[name] for name in input_names(model)})[0][0]
    elapsed = time.perf_counter() - started
    seconds = len(audio) / model.config.sampling_rate_hz
    if not np.isfinite(audio).all() or np.abs(audio).max(initial=0.0) < 0.01 or seconds < 1.0:
        raise RuntimeError(f"the exported graph failed its check ({seconds:.2f} s of audio)")
    return elapsed, seconds


def export_web(checkpoint, directory, rebuild_stress=False, stress_corpus=(), opset=DEFAULT_OPSET, report=print):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = load_checkpoint(checkpoint, "cpu")
    record = export_onnx(model, directory / GRAPH, opset)

    xz, gz = directory / STRESS_XZ, directory / STRESS_GZ
    if rebuild_stress or not xz.exists():
        report("building the stress dictionary (a few minutes)")
        xz.write_bytes(build_stress_dictionary(stress_corpus))
    write_frontend_archive(directory / FRONTEND_ZIP)
    if rebuild_stress or not gz.exists() or gz.stat().st_mtime < xz.stat().st_mtime:
        # A zero time field keeps the file identical from build to build.
        gz.write_bytes(gzip.compress(lzma.decompress(xz.read_bytes()), compresslevel=9, mtime=0))

    elapsed, seconds = check_graph(directory / GRAPH, model)
    files = (GRAPH, STRESS_XZ, STRESS_GZ, FRONTEND_ZIP)
    digest = hashlib.sha256(b"".join((directory / name).read_bytes() for name in sorted(files))).hexdigest()
    record.update(model={"max_tokens": record["max_tokens"], "max_frames": record["max_frames"]},
                  parameters=sum(p.numel() for p in model.parameters()),
                  files={name: (directory / name).stat().st_size for name in files},
                  version=f"{record['step']}-{digest[:12]}")
    write_json(directory / CONFIG, record)

    for name in files + (CONFIG,):
        report(f"{(directory / name).stat().st_size:>12,}  {name}")
    report(f"version {record['version']}, {len(record['voices'])} voices; "
           f"check: {seconds:.2f} s of audio in {elapsed:.2f} s")
    return record
