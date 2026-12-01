"""The phonetic recogniser used for annotation, and which of its labels stands for each sound.

It is an annotation tool only: none of its weights or outputs enter the speech model.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from .text import SOUNDING_IDS, SYMBOL_ID, SYMBOLS, UNKNOWN

NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"
RATE_HZ = 16000
FRAME_SECONDS = 0.02            # 320 samples
FRAME_MIDDLE_SECONDS = 0.0125   # the middle of a frame's 400-sample field lies 200 samples after its start

_LENGTH, _SOFT = "ː", "ʲ"
# Label -> the sounds it stands for (each also in its long variant). Fitted on recordings:
# for each sound the label the recogniser prefers in that sound's frames. It is data, and
# some rows are not the phonetically obvious choice.
_PLAIN_AND_SOFT = {"p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "m": "m", "n": "n", "ɭ": "l", "r": "r"}
_BOTH = {"ɡ": "ɡ", "f": "f", "s": "s", "x": "x", "h": "ɦ"}
_LABELS = {
    **{label: (sound,) for label, sound in _PLAIN_AND_SOFT.items()},
    **{label + _SOFT: (sound + _SOFT,) for label, sound in _PLAIN_AND_SOFT.items()},
    **{label: (sound, sound + _SOFT) for label, sound in _BOTH.items()},
    "z": ("z", "zʲ", "d͡z"), "ʃ": ("ʃ",), "ɕ": ("ʃʲ",), "ʒ": ("ʒ", "ʒʲ", "d͡ʒ"),
    "v": ("ʋ", "w", "ʍ", "u̯"), "vʲ": ("ʋʲ",),
    "ts": ("t͡s", "t͡sʲ", "d͡zʲ"), "tʃ": ("t͡ʃ",), "tʃʲ": ("t͡ʃʲ",), "dʒ": ("d͡ʒʲ",),
    "j": ("j",), "a": ("ɑ",), "e": ("ɛ",), "i": ("i", "ɪ"), "u": ("u",), "o": ("ɔ",),
}
SYMBOL_LABEL = {UNKNOWN: "<unk>"}
for _label, _sounds in _LABELS.items():
    for _sound in _sounds:
        SYMBOL_LABEL[_sound] = _label
        if _sound + _LENGTH in SYMBOL_ID:
            SYMBOL_LABEL[_sound + _LENGTH] = _label


def label_ids(vocabulary):
    """Symbol id -> label id for every sounding symbol; fails when the recogniser lacks a label."""
    missing = [SYMBOLS[n] for n in sorted(SOUNDING_IDS) if SYMBOL_LABEL.get(SYMBOLS[n]) not in vocabulary]
    if missing:
        raise ValueError(f"the recogniser has no label for: {' '.join(missing)}")
    return {n: vocabulary[SYMBOL_LABEL[SYMBOLS[n]]] for n in SOUNDING_IDS}


class Recogniser:
    """The wav2vec 2.0 CTC model of the local hub cache. The weights are read on first use."""

    def __init__(self, name=NAME, device="cuda", cache_dir=None):
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig

        # Nothing is ever downloaded; ``cache_dir`` None means the hub cache of the environment.
        self._source = dict(cache_dir=cache_dir, local_files_only=True)
        vocabulary = Path(hf_hub_download(name, "vocab.json", **self._source))
        self.name, self.device = name, torch.device(device)
        self.revision = vocabulary.parent.name      # the snapshot folder is named after the commit
        self.vocabulary = json.loads(vocabulary.read_text(encoding="utf-8"))
        self.blank = AutoConfig.from_pretrained(name, **self._source).pad_token_id
        self._model = None

    def logits(self, samples):
        """Normalised 16 kHz float32 samples -> float32 logits [frames, labels]."""
        if self._model is None:
            from transformers import Wav2Vec2ForCTC

            model = Wav2Vec2ForCTC.from_pretrained(self.name, **self._source).eval().to(self.device)
            self._model = model.half() if self.device.type == "cuda" else model
        batch = torch.from_numpy(samples).unsqueeze(0).to(self.device, next(self._model.parameters()).dtype)
        with torch.no_grad():
            return self._model(batch).logits[0].float()

    def release(self):
        self._model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def load(device):
    """The recogniser of the annotation command (tests put a stand-in here)."""
    return Recogniser(NAME, device)


def posteriors(recogniser, wave, rate):
    """Log-probabilities [recogniser frames, labels] (float32, CPU) for a waveform at ``rate`` Hz."""
    from scipy.signal import resample_poly

    divisor = math.gcd(rate, RATE_HZ)
    samples = resample_poly(np.asarray(wave, dtype=np.float64), RATE_HZ // divisor, rate // divisor)
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    logits = recogniser.logits(samples.astype(np.float32))
    return torch.log_softmax(logits.float(), dim=-1).cpu()
