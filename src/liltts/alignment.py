"""Frames per symbol for one recording, from the recogniser's posteriors and the signal level.

The best CTC path gives the recogniser frame in which each sound is first emitted; with this
recogniser that frame marks the beginning of the sound. Silence is found from the level on
the acoustic frame grid and handed to the pause-capable symbol standing at that place.
"""

import numpy as np
import torch

from .recogniser import FRAME_MIDDLE_SECONDS, FRAME_SECONDS, NAME, posteriors
from .records import dec
from .text import GAP, PUNCTUATION, SOUNDING_IDS, SYMBOL_ID, VOWEL_IDS
from .ukrainian import FRICATIVES, VOICELESS

ALIGNMENT_VERSION = 2
ONSET_OFFSET_SECONDS = -0.019
MIN_PAUSE_FRAMES = 7
SILENCE_BELOW_PEAK_DB, SILENCE_ABOVE_FLOOR_DB, SILENCE_CEILING_BELOW_PEAK_DB = 45.0, 8.0, 30.0
ENERGY_WINDOW = 512
WEAK_PROBABILITY = 0.1

VOICELESS_IDS = frozenset(SYMBOL_ID[s] for s in VOICELESS)
FRICATIVE_IDS = frozenset(SYMBOL_ID[s] for s in FRICATIVES)
_PAUSE_MARKS = tuple(SYMBOL_ID[s] for s in (",", ".", "?", "!", ";", ":", "—", "…"))
_ALL_MARKS = tuple(SYMBOL_ID[s] for s in PUNCTUATION)
_GAP_ID = SYMBOL_ID[GAP]

TOO_SHORT = "audio is too short for this phoneme sequence"


def method_record(min_pause_frames=MIN_PAUSE_FRAMES):
    """The constants of the method as the annotation identity records them."""
    return {"alignment_version": ALIGNMENT_VERSION, "aligner": NAME, "onset_offset_seconds": ONSET_OFFSET_SECONDS,
            "min_pause_frames": min_pause_frames, "silence_below_peak_db": SILENCE_BELOW_PEAK_DB,
            "silence_above_floor_db": SILENCE_ABOVE_FLOOR_DB,
            "silence_ceiling_below_peak_db": SILENCE_CEILING_BELOW_PEAK_DB, "energy_window": ENERGY_WINDOW}


# --- emission spans: the best CTC path ---------------------------------------------------

def _enough_frames(frames, labels):
    repeats = sum(a == b for a, b in zip(labels, labels[1:]))
    if frames < len(labels) + repeats:
        raise ValueError(TOO_SHORT)


def best_path_spans(log_probabilities, labels, blank=0):
    """(first, last) recogniser frame of every label on the best path; own dynamic programme.

    States 0 … 2K: even ones are the blank, state 2k+1 is label k. Among equally good
    predecessors staying wins over advancing by one, which wins over skipping a blank.
    """
    scores = np.asarray(log_probabilities, dtype=np.float64)
    frames, count = len(scores), len(labels)
    _enough_frames(frames, labels)
    state_labels = np.full(2 * count + 1, blank)
    state_labels[1::2] = labels
    emit = scores[:, state_labels]                                  # [frames, states]
    # A blank may be skipped only between two different labels.
    may_skip = np.zeros(2 * count + 1, dtype=bool)
    may_skip[3::2] = state_labels[3::2] != state_labels[1:-2:2]

    best = np.full(2 * count + 1, -np.inf)
    best[:2] = emit[0, :2]
    step = np.zeros((frames, 2 * count + 1), dtype=np.int8)        # how far the path advanced into each state
    for t in range(1, frames):
        candidates = np.full((3, 2 * count + 1), -np.inf)
        candidates[0] = best
        candidates[1, 1:] = best[:-1]
        candidates[2, 2:] = np.where(may_skip[2:], best[:-2], -np.inf)
        step[t] = candidates.argmax(0)                              # the first of equal candidates: the smaller step
        best = candidates.max(0) + emit[t]
    state = 2 * count if best[-1] >= best[-2] else 2 * count - 1
    if best[state] == -np.inf:
        raise ValueError(TOO_SHORT)
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= step[t, state]
    spans = []
    for k in range(count):
        visited = np.flatnonzero(path == 2 * k + 1)
        spans.append((int(visited[0]), int(visited[-1])))
    return spans


def library_spans(log_probabilities, labels, blank=0):
    """The same with torchaudio's routine, which made the existing data."""
    from torchaudio.functional import forced_align

    scores = torch.as_tensor(log_probabilities, dtype=torch.float32)
    _enough_frames(len(scores), labels)
    path = forced_align(scores.unsqueeze(0), torch.tensor([list(labels)], dtype=torch.int64), blank=blank)[0][0]
    spans, previous = [], blank
    for t, label in enumerate(path.tolist()):
        if label != blank:
            if label != previous:
                spans.append([t, t])
            else:
                spans[-1][1] = t
        previous = label
    if len(spans) != len(labels):
        raise ValueError("forced alignment did not visit every phoneme")
    return [tuple(span) for span in spans]


def emission_spans(log_probabilities, labels, blank=0):
    try:
        import torchaudio.functional    # noqa: F401
    except ImportError:
        return best_path_spans(log_probabilities, labels, blank)
    return library_spans(log_probabilities, labels, blank)


# --- level and silence ------------------------------------------------------------------

def frame_levels(wave, frames, shift, window=ENERGY_WINDOW):
    """Level in dB of the window around every frame centre.

    The window sums are differences of one running sum: the last bits of the levels decide
    rounded quality measures, so the order of the additions is part of the format.
    """
    padded = np.zeros(len(wave) + window, dtype=np.float64)
    padded[window // 2:window // 2 + len(wave)] = wave
    running = np.concatenate([[0.0], np.cumsum(padded * padded)])
    starts = np.arange(frames) * shift
    return 10.0 * np.log10(np.maximum((running[starts + window] - running[starts]) / window, 1e-12))


def silence_threshold(levels):
    loud, floor = np.percentile(levels, 95), np.percentile(levels, 2)
    return min(loud - SILENCE_CEILING_BELOW_PEAK_DB, max(loud - SILENCE_BELOW_PEAK_DB, floor + SILENCE_ABOVE_FLOOR_DB))


# --- frames per symbol ------------------------------------------------------------------------

def _pause_owner(ids, first, stop):
    """Which of the symbols between two sounds owns the pause between them."""
    between = range(first, stop)
    for candidates in (_PAUSE_MARKS, _ALL_MARKS, (_GAP_ID,)):
        for position in between:
            if ids[position] in candidates:
                return position
    return first


def frame_counts(ids, emission_frames, silent, shift, rate, min_pause_frames=MIN_PAUSE_FRAMES):
    """Frames owned by each symbol, given the first emission frame of every sounding symbol
    and the silent flag of every acoustic frame."""
    silent = np.asarray(silent, dtype=bool)
    frames, sounds = len(silent), [position for position, n in enumerate(ids) if n in SOUNDING_IDS]
    count = len(sounds)
    if count == 0 or len(emission_frames) != count:
        raise ValueError("phoneme count differs from alignment")
    emitted = np.asarray(emission_frames, dtype=np.float64) * FRAME_SECONDS

    # Anchors: one frame per sound that nothing can take from it, where the middle of its emission frame falls.
    anchors = np.clip(np.rint((emitted + FRAME_MIDDLE_SECONDS) * rate / shift), 0, frames - 1).astype(np.int64)
    for k in range(1, count):
        anchors[k] = max(anchors[k], anchors[k - 1] + 1)
    if anchors[-1] > frames - 1:
        raise ValueError(TOO_SHORT)

    times = np.arange(frames) * shift / rate
    onsets = np.minimum(np.searchsorted(times, emitted + ONSET_OFFSET_SECONDS, side="left"), anchors)
    onsets[0] = 0
    onsets[1:] = np.maximum(onsets[1:], anchors[:-1] + 1)

    owner = np.repeat(sounds, np.diff(np.append(onsets, frames)))
    leading = np.flatnonzero(silent[:anchors[0]])
    if len(leading):
        owner[:leading[-1] + 1] = 0             # everything up to the last silent frame, silent or not
    trailing = np.flatnonzero(silent[anchors[-1] + 1:])
    if len(trailing):
        owner[anchors[-1] + 1 + trailing[0]:] = len(ids) - 1
    for k in range(count - 1):
        if sounds[k + 1] == sounds[k] + 1:
            continue                            # nothing stands between the two sounds: never a pause
        quiet = anchors[k] + 1 + np.flatnonzero(silent[anchors[k] + 1:anchors[k + 1]])
        if len(quiet) < min_pause_frames:       # silent frames in the interval, not a contiguous run
            continue
        owner[anchors[k] + 1:quiet[0]] = sounds[k]
        owner[quiet[0]:quiet[-1] + 1] = _pause_owner(ids, sounds[k] + 1, sounds[k + 1])
        owner[quiet[-1] + 1:anchors[k + 1]] = sounds[k + 1]

    if np.any(np.diff(owner) < 0):
        raise ValueError("alignment is not monotonic")
    counts = np.bincount(owner, minlength=len(ids))
    if counts.sum() != frames or np.any(counts[sounds] < 1):
        raise ValueError("durations do not cover the acoustic frames")
    return counts.tolist()


# --- quality measures -----------------------------------------------------------------------

def _inner_voiced_share(ids, counts, voiced, group):
    """Voiced share of the inner frames (first and last left out) of the symbols of a group."""
    ends = np.cumsum(counts)
    inner = [voiced[end - count + 1:end - 1] for n, count, end in zip(ids, counts, ends) if n in group and count >= 3]
    if not inner:
        return None
    inner = np.concatenate(inner)
    # Rounded numpy's way (scale, round, scale back), unlike the other members: kept, the data were made so.
    return float(np.rint(inner.sum() / len(inner) * 10 ** 4) / 10 ** 4)


def quality(ids, counts, spans, log_probabilities, labels, voiced, levels, threshold, shift, rate):
    """The quality measures of one alignment, members in the order they are written."""
    counts, voiced = np.asarray(counts), np.asarray(voiced, dtype=bool)
    scores = np.asarray(log_probabilities, dtype=np.float32)
    sounding = np.array([n in SOUNDING_IDS for n in ids])
    confidence = np.array([np.exp(scores[first:last + 1, label]).mean()
                           for (first, last), label in zip(spans, labels)], dtype=np.float64)
    pause = np.repeat(~sounding, counts)
    pause_frames, sound_counts = int(pause.sum()), counts[sounding]
    speech_seconds = (len(pause) - pause_frames) * shift / rate
    return {
        "token_probability_mean": dec(confidence.mean(), 4),
        "weak_phone_fraction": dec(np.mean(confidence < WEAK_PROBABILITY), 4),
        "max_phone_frames": int(sound_counts.max()),
        "one_frame_phone_fraction": dec(np.mean(sound_counts == 1), 4),
        "phones_per_second": dec(len(sound_counts) / max(speech_seconds, 1e-6), 2),
        "pause_frames": pause_frames,
        "leading_frames": int(counts[0]),
        "trailing_frames": int(counts[-1]),
        "vowel_voiced": _inner_voiced_share(ids, counts, voiced, VOWEL_IDS),
        "voiceless_voiced": _inner_voiced_share(ids, counts, voiced, VOICELESS_IDS),
        "pause_voiced": dec(voiced[pause].mean(), 4) if pause_frames else None,
        "pause_level_db": dec(levels[pause].mean(), 1) if pause_frames else None,
        "speech_level_db": dec(np.percentile(levels[~pause], 95), 1),
        "silence_threshold_db": dec(threshold, 1),
    }


# --- one recording ---------------------------------------------------------------------------

def align(recogniser, label_of, ids, frames, wave, voiced, config, min_pause_frames=MIN_PAUSE_FRAMES):
    """(frame counts, quality) for one recording of ``frames`` frames; a ValueError or
    RuntimeError refuses the row.

    ``label_of`` maps sounding symbol ids to recogniser label ids, ``wave`` is the stored
    waveform, ``voiced`` the stored flag of every frame.
    """
    shift, rate = config.frame_shift_samples, config.sampling_rate_hz
    wave, voiced = np.asarray(wave), np.asarray(voiced)
    if len(wave) != frames * shift or len(voiced) != frames:
        raise ValueError("waveform length must be frames * hop")
    labels = [label_of[n] for n in ids if n in SOUNDING_IDS]
    scores = posteriors(recogniser, wave, rate)
    spans = emission_spans(scores, labels, recogniser.blank)
    levels = frame_levels(wave, frames, shift)
    threshold = silence_threshold(levels)
    counts = frame_counts(ids, [first for first, _ in spans], levels < threshold, shift, rate, min_pause_frames)
    return counts, quality(ids, counts, spans, scores.numpy(), labels, voiced > 0.5, levels, threshold, shift, rate)
