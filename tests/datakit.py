"""Synthetic recordings and a stand-in recogniser for the tests of the data pipeline.

A recording is built from the symbols of its text: a harmonic tone on voiced sounds, noise
on voiceless ones, near-silence on pauses. The stand-in recogniser knows the same schedule
and emits each sound's label once, in the frame the real recogniser would first emit it.
"""

import json
import math

import numpy as np
import soundfile

from liltts.alignment import VOICELESS_IDS
from liltts.recogniser import SYMBOL_LABEL
from liltts.text import SOUNDING_IDS, SYMBOLS, VOWEL_IDS, phonemize

RATE, SHIFT = 24000, 256
VOICES = {"Anna": 190.0, "Borys": 110.0}                    # voice -> pitch of its tone in Hz
CONFIG = {"voice_names": list(VOICES), "frame_limit": 600}
LEADING, TRAILING, PAUSE, VOWEL, CONSONANT = 6, 9, 11, 8, 5  # frames
TEXTS = {
    "train": ["так, так.", "мама мила раму?", "тато тут, а ми там.", "добре, ходімо!"],
    "validation": ["сонце світить.", "ха-ха, смішно."],
    "test": ["кіт спить.", "пес не спить, ні."],
}
LABELS = ["<pad>", "<s>", "</s>"] + sorted(set(SYMBOL_LABEL.values()))


_plans, _lengths = {}, set()


def plan(text):
    """(symbol ids, frames of every symbol) of a synthetic reading of ``text``.

    The closing silence is stretched until no other text has the same number of frames:
    the stand-in recogniser tells readings apart by their length.
    """
    if text not in _plans:
        ids, frames = _plan(text)
        while sum(frames) in _lengths:
            frames[-1] += 1
        _lengths.add(sum(frames))
        _plans[text] = (ids, frames)
    return _plans[text]


def _plan(text):
    spoken = phonemize(text, auto_stress=False)
    frames = []
    for position, n in enumerate(spoken.ids):
        if n in SOUNDING_IDS:
            frames.append(VOWEL if n in VOWEL_IDS else CONSONANT)
        elif position == 0:
            frames.append(LEADING)
        elif position == len(spoken) - 1:
            frames.append(TRAILING)
        else:   # a mark inside the sentence is a pause; the closing mark leaves the silence to the end symbol
            frames.append(PAUSE if SYMBOLS[n] == "," else 0)
    return spoken.ids, frames


def render(text, voice, seed=0):
    """Float32 samples of the reading."""
    ids, frames = plan(text)
    rng = np.random.default_rng(seed)
    total = sum(frames) * SHIFT
    time = np.arange(total) / RATE
    tone = sum(np.sin(2 * np.pi * VOICES[voice] * k * time) / k for k in range(1, 6))
    noise = rng.standard_normal(total)
    wave, start = np.zeros(total), 0
    for n, count in zip(ids, frames):
        piece = slice(start, start + count * SHIFT)
        if n not in SOUNDING_IDS:
            wave[piece] = 2e-4 * noise[piece]
        elif n in VOICELESS_IDS:
            wave[piece] = 0.03 * noise[piece]
        else:
            wave[piece] = (0.2 if n in VOWEL_IDS else 0.12) * tone[piece]
        start += count * SHIFT
    return wave.astype(np.float32)


class StandInRecogniser:
    """Satisfies the interface of ``liltts.recogniser.Recogniser`` without any weights."""

    revision = "stand-in-revision"
    blank = 0

    def __init__(self):
        self.vocabulary = {label: n for n, label in enumerate(LABELS)}
        self.schedules, self.calls = {}, 0

    def learn(self, text):
        """Remember when the sounds of a reading begin; readings are told apart by their length."""
        ids, frames = plan(text)
        samples = math.ceil(sum(frames) * SHIFT * 2 / 3)        # at the recogniser's 16 kHz
        starts = np.cumsum([0] + frames[:-1]) * SHIFT / RATE
        emissions = [(round((start + 0.019) / 0.02), self.vocabulary[SYMBOL_LABEL[SYMBOLS[n]]])
                     for n, start in zip(ids, starts) if n in SOUNDING_IDS]
        self.schedules[samples] = emissions

    def logits(self, samples):
        import torch

        self.calls += 1
        assert samples.dtype == np.float32 and abs(float(samples.mean())) < 1e-3 and abs(float(samples.std()) - 1) < 1e-2
        frames = (len(samples) - 400) // 320 + 1
        scores = np.random.default_rng(len(samples)).normal(0.0, 0.3, (frames, len(LABELS)))
        scores[:, self.blank] += 12.0
        for frame, label in self.schedules.get(len(samples), ()):
            if frame < frames:
                scores[frame, label] += 24.0
        return torch.from_numpy(scores.astype(np.float32))

    def release(self):
        pass


def write_corpus(folder, recogniser=None):
    """Sound files, one input manifest per split and a configuration file; returns the manifests by split."""
    (folder / "audio").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    manifests = {}
    for split, texts in TEXTS.items():
        rows = []
        for number, text in enumerate(texts):
            if recogniser is not None:
                recogniser.learn(text)
            for voice in VOICES:
                name = f"{split}-{voice}-{number}"
                soundfile.write(str(folder / "audio" / f"{name}.wav"), render(text, voice, seed=number), RATE,
                                subtype="FLOAT")
                rows.append({"id": name, "text": text, "voice_id": voice, "audio": f"audio/{name}.wav",
                             "split": split, "origin": "synthetic", "seconds": 1.0})
        manifests[split] = folder / f"{split}.jsonl"
        manifests[split].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                    encoding="utf-8")
    return manifests


def frames_of(samples):
    return math.ceil(len(samples) / SHIFT)
