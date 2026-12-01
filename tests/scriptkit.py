"""Material for the tests of scripts/: runners, readings with laughter, folders of recordings.

A reading is a synthetic recording (datakit) of what the voice says, which may hold laughter
that the text does not: the stand-in recogniser is told where the sounds of the text begin in
it. ``write_recordings`` puts such readings into a folder of the layout the build scripts read.
"""

import contextlib
import csv
import io
import json
import math
import os
import re
import runpy
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

import datakit
from liltts.recogniser import SYMBOL_LABEL
from liltts.text import SOUNDING_IDS, SYMBOLS, phonemize

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
WORD = re.compile(r"[^\W\d_]+(?:['’ʼ`-][^\W\d_]+)*")       # a word as the service client counts them
TAG = re.compile(r"\[[^\]]*\]\s*")
STRESS = "ˈ"


# --- running a script ------------------------------------------------------------------------

def run(script, *arguments, env=None):
    """Run a file of scripts/ in this process as its command line would -> what it printed."""
    path = SCRIPTS / script
    saved_argv, saved_path, saved_env = sys.argv, list(sys.path), dict(os.environ)
    printed = io.StringIO()
    sys.argv = [str(path), *map(str, arguments)]
    os.environ.update({key: str(value) for key, value in (env or {}).items()})
    try:
        with contextlib.redirect_stdout(printed):
            runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv, sys.path[:] = saved_argv, saved_path
        os.environ.clear()
        os.environ.update(saved_env)
    return printed.getvalue()


def process_environment(env=None):
    paths = [str(ROOT / "src"), str(ROOT / "tests")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths), **{key: str(value) for key, value in (env or {}).items()}}


def run_process(script, *arguments, env=None, check=True):
    """Run a file of scripts/ as a process of its own (needed where the script starts worker processes)."""
    result = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, arguments)], cwd=ROOT,
                            env=process_environment(env), capture_output=True, text=True)
    if check and result.returncode:
        raise AssertionError(f"{script} ended with status {result.returncode}:\n{result.stdout}\n{result.stderr}")
    return result


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


# --- readings ----------------------------------------------------------------------------------

def owners(items, ids):
    """For every symbol of ``ids`` the space-separated item of the text it comes from (-1: the start mark)."""
    owner, done = [-1], 1
    for index in range(len(items)):
        prefix = phonemize(" ".join(items[:index + 1]), auto_stress=False).ids[:-1]
        assert list(prefix[:done]) == list(ids[:done]), f"{items[index]!r} changes the symbols before it"
        owner += [index] * (len(prefix) - done)
        done = len(prefix)
    assert done == len(ids) - 1, "the text does not give its symbols item by item"
    return owner + [len(items) - 1]


class Reading:
    """``text`` read aloud; the recording holds ``heard`` (the same words, possibly with laughter between them)."""

    def __init__(self, text, heard=None):
        self.text, self.heard = text, heard or text
        self.ids = phonemize(text, auto_stress=False).ids
        heard_ids, self.frames = datakit.plan(self.heard)
        begins = np.cumsum([0] + self.frames[:-1])
        wanted = [n for n in self.ids if n in SOUNDING_IDS]
        self.starts, self.stops, position = [], [], 0    # frames of every sound of the text; laughter is passed over
        for n in wanted:
            while heard_ids[position] != n:
                position += 1
            self.starts.append(int(begins[position]))
            self.stops.append(int(begins[position]) + self.frames[position])
            position += 1
        self.total = sum(self.frames)

    def wave(self, voice, seed=0):
        return datakit.render(self.heard, voice, seed)

    def teach(self, recogniser):
        """Tell the stand-in recogniser when it would first emit every sound of the text."""
        samples = math.ceil(self.total * datakit.SHIFT * 2 / 3)
        sounds = [n for n in self.ids if n in SOUNDING_IDS]
        recogniser.schedules[samples] = [
            (round((start * datakit.SHIFT / datakit.RATE + 0.019) / 0.02), recogniser.vocabulary[SYMBOL_LABEL[SYMBOLS[n]]])
            for n, start in zip(sounds, self.starts)]

    def item_seconds(self):
        """(start, end) in seconds of every item of the text that has a sound, in order."""
        items = self.text.split()
        owner, sound, spans = owners(items, self.ids), 0, {}
        for position, n in enumerate(self.ids):
            if n in SOUNDING_IDS:
                first, _ = spans.get(owner[position], (self.starts[sound], None))
                spans[owner[position]] = (first, self.stops[sound])
                sound += 1
        return [(first * datakit.SHIFT / datakit.RATE, stop * datakit.SHIFT / datakit.RATE)
                for _, (first, stop) in sorted(spans.items())]


def alignment(sent, reading):
    """A character alignment of the text as it was sent (tags in front) for a reading of its words."""
    times, spans = [[0.0, 0.0] for _ in sent], iter(reading.item_seconds())
    clock = 0.0
    tags = [(m.start(), m.end()) for m in TAG.finditer(sent)]
    for match in WORD.finditer(sent):
        if any(a <= match.start() < b for a, b in tags):
            continue
        start, end = next(spans)
        step = (end - start) / (match.end() - match.start())
        for k, position in enumerate(range(match.start(), match.end())):
            times[position] = [start + k * step, start + (k + 1) * step]
    for position, (start, end) in enumerate(times):          # everything that is no letter of a word takes no time
        if end == 0.0:
            times[position] = [clock, clock]
        clock = times[position][1]
    return {"characters": list(sent), "character_start_times_seconds": [round(a, 4) for a, _ in times],
            "character_end_times_seconds": [round(b, 4) for _, b in times]}


def pcm(wave):
    return (np.clip(wave, -1, 1) * 32767).astype("<i2").tobytes()


# --- a folder of recordings ----------------------------------------------------------------------

def write_recordings(folder, table, readings, voice, plain_tags=("neutral",)):
    """A folder of recordings as scripts/build_emotion_data.sh takes it, for the lines of a text table.

    ``audio/<id>.wav`` (mono 16-bit), ``meta/<id>.json`` (the text as it was given to the voice, with the
    tag in square brackets in front, and when each of its words is heard) and ``manifest.jsonl`` (one
    row per recording: id, tag, text, audio file, seconds, words heard and words in the text).
    """
    folder = Path(folder)
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    (folder / "meta").mkdir(exist_ok=True)
    known = {reading.text.replace(STRESS, ""): reading for reading in readings}
    with open(table, encoding="utf-8", newline="") as source:
        lines = [row for row in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)][1:]
    rows = []
    for ident, tag, text, _ in lines:
        reading = known[text]
        sent = text if tag in plain_tags else f"[{tag}] {text}"
        samples = pcm(reading.wave(voice))
        with wave.open(str(folder / "audio" / f"{ident}.wav"), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(datakit.RATE)
            out.writeframes(samples)
        times = alignment(sent, reading)
        starts, ends = times["character_start_times_seconds"], times["character_end_times_seconds"]
        tags = [(found.start(), found.end()) for found in re.finditer(r"\[[^\]]*\]", sent)]
        words = [{"text": found.group(0), "start": starts[found.start()], "end": ends[found.end() - 1]}
                 for found in WORD.finditer(sent) if not any(a <= found.start() < b for a, b in tags)]
        meta = {"id": ident, "tag": tag, "text": text, "sent_text": sent, "audio_file": f"audio/{ident}.wav", "words": words}
        (folder / "meta" / f"{ident}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append({"id": ident, "tag": tag, "text": text, "audio_file": meta["audio_file"],
                     "seconds": round(len(samples) / 2 / datakit.RATE, 4), "words": len(words),
                     "words_in_text": len(WORD.findall(TAG.sub(" ", text)))})
    (folder / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows


def write_table(path, rows):
    """A table of texts: id, tag, text, text with stress marks."""
    lines = ["id\ttag\ttext\tstressed"] + [f"{key}\t{tag}\t{text.replace(STRESS, '')}\t{text}" for key, tag, text in rows]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- the build script ----------------------------------------------------------------------------

def python_shim(folder, recogniser):
    """A folder for the front of PATH. Its ``python`` is this interpreter; only ``python -m liltts annotate``
    differs: there the stand-in recogniser takes the place of the one in the hub cache."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "schedules.json").write_text(json.dumps(recogniser.schedules), encoding="utf-8")
    (folder / "annotate.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "import datakit\n"
        "from liltts import cli, recogniser\n"
        "stand_in = datakit.StandInRecogniser()\n"
        "schedules = json.loads((Path(__file__).parent / 'schedules.json').read_text(encoding='utf-8'))\n"
        "stand_in.schedules = {int(samples): [tuple(item) for item in emissions] for samples, emissions in schedules.items()}\n"
        "recogniser.load = lambda device: stand_in\n"
        "sys.exit(cli.main(sys.argv[1:]))\n", encoding="utf-8")
    shim = folder / "python"
    shim.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = "-m" ] && [ "$2" = "liltts" ] && [ "$3" = "annotate" ]; then\n'
        f'  shift 2; exec "{sys.executable}" "{folder / "annotate.py"}" "$@"\n'
        "fi\n"
        f'exec "{sys.executable}" "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    return folder


def shell_environment(shim, **variables):
    env = process_environment(variables)
    env["PATH"] = f"{shim}{os.pathsep}{env['PATH']}"
    return env
