"""The training dataset: one annotation manifest joined with the feature files it points to.

Symbols, stress and frame counts come only from the manifest. The loader checks what
training depends on and nothing else: tools that rewrite rows or merge annotation
directories rely on that tolerance.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .annotate import KNOWN_FRONTENDS
from .features import acoustic_fingerprint, read_feature_file
from .records import file_hash, read_record, read_records
from .text import SOUNDING_IDS, VOWEL_IDS

OCTAVE_ERROR = 0.45         # in ln(F0): about 0.65 octave from the neighbourhood's median
MEDIAN_REACH = 2
STRENGTH_LIMIT = 4.0
WARM_UP_THREADS = 8


def clean_pitch(pitch, voiced):
    """(continuous pitch curve, reliability mask) from the stored pitch and voiced flag.

    Voiced frames far from the median of their five voiced neighbours are octave errors of
    the tracker: they stay voiced but are bridged like unvoiced gaps.
    """
    pitch = np.asarray(pitch, dtype=np.float32)
    reliable = np.asarray(voiced) > 0.5
    where = np.flatnonzero(reliable)
    if len(where) >= 3:
        values = pitch[where]       # voiced stretches closed up into one sequence
        neighbours = np.clip(np.arange(len(values))[:, None] + np.arange(-MEDIAN_REACH, MEDIAN_REACH + 1),
                             0, len(values) - 1)
        median = np.sort(values[neighbours], axis=1)[:, MEDIAN_REACH]
        reliable[where[np.abs(values - median) > np.float32(OCTAVE_ERROR)]] = False
        where = np.flatnonzero(reliable)
    mask = reliable.astype(np.float32)
    if not len(where):
        return np.zeros_like(pitch), mask
    frames = np.arange(len(pitch))
    # The nearest reliable frame on each side; outside the reliable stretch both are its edge.
    left = where[np.maximum(np.searchsorted(where, frames, side="right") - 1, 0)]
    right = where[np.minimum(np.searchsorted(where, frames, side="left"), len(where) - 1)]
    weight = np.clip((frames - left).astype(np.float32) / np.maximum(right - left, 1).astype(np.float32),
                     np.float32(0), np.float32(1))
    return pitch[left] * (np.float32(1) - weight) + pitch[right] * weight, mask


def _side_file(path):
    with open(path, encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: a side file is a JSON object keyed by row id")
    return values


class SpeechDataset:
    """Examples of one split, in manifest order. An example is a mapping of the fields
    ``symbol_ids``, ``stress_ids``, ``frame_counts``, ``voice_id``, ``waveform``, ``mel_frames``,
    ``prosody_frames``, ``pitch_reliable`` and, with the side files, ``style_id``,
    ``strength_of_style``, ``focus_marks``."""

    def __init__(self, manifest, config, feature_root=None, keep_in_memory=True, force_vowel_voicing=False,
                 style_file=None, strength_file=None, focus_file=None):
        manifest = Path(manifest)
        status_path = manifest.parent / "annotations.json"
        if not status_path.exists():
            raise ValueError(f"{manifest}: not an annotation manifest (no annotations.json beside it)")
        status = read_record(status_path)
        if status.get("complete") is not True:
            raise ValueError(f"{status_path}: the annotation is not complete")
        self.config = config
        self.annotation_fingerprint = status["fingerprint"]
        self.feature_root = Path(status["acoustic_root"] if feature_root is None else feature_root)
        self.dataset_fingerprint = file_hash(manifest)
        self.rows = read_records(manifest)
        if not self.rows:
            raise ValueError(f"{manifest}: no rows")
        acoustic = acoustic_fingerprint(config)
        for row in self.rows:
            try:
                self._check(row, acoustic, manifest)
            except (KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"{manifest}: a row lacks a member or has one of the wrong kind "
                                 f"({type(error).__name__}: {error})") from None
        self.ids = [row["id"] for row in self.rows]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f"{manifest}: row ids are not unique")
        self.frames = [row["frames"] for row in self.rows]
        self.keep_in_memory, self.force_vowel_voicing = keep_in_memory, force_vowel_voicing
        self._kept = {}
        self._read_side_files(style_file, strength_file, focus_file)

    def _check(self, row, acoustic, manifest):
        def require(condition, message):
            if not condition:
                raise ValueError(f"{manifest}: row {row.get('id')!r}: {message}")

        config = self.config
        require("durations" in row and row.get("frontend") in KNOWN_FRONTENDS,
                "no frame counts, or symbols of another text front end")
        require(row.get("acoustic") == acoustic, "features made with other acoustic settings")
        require(row.get("annotation") == self.annotation_fingerprint, "belongs to another annotation")
        tokens, counts = row["tokens"], row["durations"]
        require(len(tokens) == len(counts) == len(row["stress"]), "symbols, frame counts and stress differ in length")
        require(sum(counts) == row["frames"] and min(counts, default=0) >= 0,
                "frame counts are negative or do not sum to the frames")
        require(all(count >= 1 for n, count in zip(tokens, counts) if n in SOUNDING_IDS), "a sound without a frame")
        require(1 <= len(tokens) <= config.symbol_limit and 1 <= row["frames"] <= config.frame_limit,
                "too many symbols or frames, or none")
        require(all(1 <= n < config.symbol_count for n in tokens) and row["speaker"] in config.voice_names,
                "a symbol id outside the inventory, or an unknown voice")

    def _read_side_files(self, style_file, strength_file, focus_file):
        """Side files are keyed by row id and may serve several splits: other ids are ignored."""
        config = self.config
        self.style_ids = self.strengths = self.focus = None
        if strength_file is not None and style_file is None:
            raise ValueError("a strength file needs a style file")
        if style_file is not None:
            styles = _side_file(style_file)
            unknown = sorted({str(name) for name in styles.values() if name not in config.style_names})
            if unknown:
                raise ValueError(f"{style_file}: unknown styles: {', '.join(unknown)}")
            self.style_ids = [config.style_names.index(styles[name]) + 1 if name in styles else 0 for name in self.ids]
        if strength_file is not None:
            strengths = _side_file(strength_file)
            self.strengths = [float(strengths.get(name, 1.0)) for name in self.ids]
            for name, strength in zip(self.ids, self.strengths):
                if not 0 < strength <= STRENGTH_LIMIT:
                    raise ValueError(f"{strength_file}: the strength of row {name!r} must be above 0 and at most 4")
        if focus_file is not None:
            focus = _side_file(focus_file)
            self.focus = []
            for row in self.rows:
                marks = [0] * len(row["tokens"])
                for first, stop in focus.get(row["id"], ()):
                    if not 0 <= first < stop <= len(marks) \
                            or not all(n in SOUNDING_IDS for n in row["tokens"][first:stop]):
                        raise ValueError(f"{focus_file}: row {row['id']!r}: [{first}, {stop}) is not a word")
                    marks[first:stop] = [1] * (stop - first)
                self.focus.append(marks)

    def __len__(self):
        return len(self.rows)

    def voiceless_styled(self, index):
        style = self.style_ids[index] if self.style_ids is not None else 0
        return style > 0 and self.config.style_names[style - 1] in self.config.voiceless_style_names

    def _read(self, index):
        row, config = self.rows[index], self.config
        root = self.feature_root.resolve()
        path = (self.feature_root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"row {row['id']!r}: the feature file {row['path']} lies outside {root}")
        stored = read_feature_file(path)
        frames = row["frames"]
        shapes = {"mel": (frames, config.analysis_mel_bands), "prosody": (frames, 3),
                  "wave": (frames * config.frame_shift_samples,)}
        for key, shape in shapes.items():
            tensor = stored.get(key)
            if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{path}: {key} must be a finite tensor of shape {list(shape)}")
        prosody = stored["prosody"].float()
        curve, reliable = clean_pitch(prosody[:, 0].numpy(), prosody[:, 1].numpy())
        flag = prosody[:, 1].clone()
        if self.force_vowel_voicing and not self.voiceless_styled(index):
            # The tracker often hears no voice in low or creaky vowels; such labels teach the model to drop them.
            vowel = torch.tensor([n in VOWEL_IDS for n in row["tokens"]])
            owned_by_vowel = torch.repeat_interleave(vowel, torch.tensor(row["durations"]))
            flag = torch.where(owned_by_vowel, flag.clamp(min=1.0), flag)
        energy = (prosody[:, 2] - config.energy_offset) / config.energy_divisor
        return {"symbol_ids": torch.tensor(row["tokens"], dtype=torch.int64),
                "stress_ids": torch.tensor(row["stress"], dtype=torch.int64),
                "frame_counts": torch.tensor(row["durations"], dtype=torch.int64),
                "voice_id": config.voice_names.index(row["speaker"]),
                "waveform": stored["wave"].float(), "mel_frames": stored["mel"].float(),
                "prosody_frames": torch.stack([torch.from_numpy(curve), flag, energy], dim=1),
                "pitch_reliable": torch.from_numpy(reliable)}

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        kept = self._kept.get(index)
        if kept is not None:
            # Later reads return the half-precision round trip of the two large fields.
            example = {**kept, "waveform": kept["waveform"].float(), "mel_frames": kept["mel_frames"].float()}
        else:
            example = self._read(index)     # the first read returns the file's exact values
            if self.keep_in_memory:
                self._kept[index] = {**example, "waveform": example["waveform"].half(),
                                     "mel_frames": example["mel_frames"].half()}
        if self.style_ids is not None:
            example["style_id"] = self.style_ids[index]
        if self.strengths is not None:
            example["strength_of_style"] = self.strengths[index]
        if self.focus is not None:
            example["focus_marks"] = torch.tensor(self.focus[index], dtype=torch.int64)
        return example

    def warm_up(self, indices, threads=WARM_UP_THREADS):
        """Read examples once so that the memory cache is full before the first training step."""
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(self.__getitem__, dict.fromkeys(indices)))    # an oversampled pool repeats indices
        try:    # hand freed memory back to the system where the C library can
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
