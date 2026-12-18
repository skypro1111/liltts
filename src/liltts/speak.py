"""From text to audio: one utterance, and text of any length cut into utterances."""

import re

import numpy as np
import torch

from .network import SPEED_RANGE, TooManyFrames
from .text import MARK, UnreadableText, Phonemes, phonemize, phonemize_with_focus

PEAK = 0.99
BROWSER_MARGIN = 12     # the browser client keeps this many symbols below the limit; both must cut alike

_SPACE = r"[\s﻿]"
_CAPITAL = "A-ZА-ЯІЇЄҐ"
_CLOSERS = ".!?…"
_BOUNDARY = re.compile(rf"""(?:(?<=[{_CLOSERS}])|(?<=[{_CLOSERS}]["')\]]))[ ](?=["'(\[]?[{_CAPITAL}0-9])""")
_ABBREVIATIONS = ("проф", "акад", "доц", "вул", "просп", "ім", "напр", "див", "св", "мр", "dr", "mr", "mrs", "prof",
                  "e.g", "a.m", "p.m")
# A full stop after an abbreviation or an initial does not end a sentence.
_OPEN_END = re.compile(rf"(?<![\w'])(?:{'|'.join(map(re.escape, _ABBREVIATIONS))}|[{_CAPITAL}])\.$", re.IGNORECASE)
_LAUGH = re.compile(r"х[ае]?(?:-х[ае]?)*", re.IGNORECASE)
_NOT_LETTERS = re.compile(r"^[\W\d_]+|[\W\d_]+$")
_SPEED_TAG = re.compile(r"\[(?:speed=([0-9]*\.?[0-9]+)|(/speed))\]", re.IGNORECASE)


# --- one utterance -----------------------------------------------------------------------

def _voice_id(model, voice):
    names = model.config.voice_names
    if voice not in names:
        raise ValueError(f"unknown voice {voice!r}; available: {', '.join(names)}")
    return names.index(voice)


def _style_id(model, style, voice):
    names = model.config.style_names
    own = f"{style}@{voice}"    # a voice may have its own variant of a style
    style = own if own in names else style
    if style not in names:
        raise ValueError(f"unknown style {style!r}; available: {', '.join(names) or 'none'}")
    return names.index(style) + 1


def parse_style(style):
    """Accept a single style name, a ``{name: weight}`` mapping, or a comma-separated
    ``"angry:0.9,whispers:0.9"`` specification."""
    if style is None or isinstance(style, dict):
        return style
    if isinstance(style, str) and (":" in style or "," in style):
        weights = {}
        for part in style.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                name, raw = part.split(":", 1)
                weights[name.strip()] = float(raw.strip())
            else:
                weights[part] = 1.0
        return weights if weights else None
    return style


def _style_tensor(model, style, voice, device):
    style = parse_style(style)
    if style is None:
        return None
    if isinstance(style, dict):
        weights = torch.zeros(1, len(model.config.style_names) + 1, dtype=torch.float32, device=device)
        for name, weight in style.items():
            if not weight:
                continue
            weights[0, _style_id(model, name, voice)] += float(weight)
        return weights
    return torch.tensor([_style_id(model, style, voice)], dtype=torch.long, device=device)


def synthesize(model, phonemes: Phonemes, voice, style=None, style_strength=1.0, speed=1.0, pitch_shift=0.0,
               pitch_range=1.0, focus=None, voiced_vowels=True, seed=0, focus_strength=1.0):
    """One utterance from phonemised text -> (float32 samples, Diagnostics).

    ``style`` may be a style name, a ``{name: weight}`` dict (negative weights allowed),
    or a string such as ``"angry:0.9,whispers:0.9"``.
    ``speed`` is one number, or a sequence with a factor for every symbol of ``phonemes``.
    """
    device = next(model.parameters()).device
    if not isinstance(speed, (int, float)):
        if len(speed) != len(phonemes):
            raise ValueError(f"{len(speed)} speeds for {len(phonemes)} symbols")
        speed = torch.tensor([list(speed)], dtype=torch.float32, device=device)

    def batch_of_one(value):
        return torch.tensor([value], dtype=torch.long, device=device)

    waveform, sample_counts, diagnostics = model(
        batch_of_one(phonemes.ids), batch_of_one(phonemes.stress), batch_of_one(len(phonemes)),
        batch_of_one(_voice_id(model, voice)),
        style=_style_tensor(model, style, voice, device),
        style_strength=style_strength, speed=speed, pitch_shift=pitch_shift, pitch_range=pitch_range,
        focus=None if focus is None else batch_of_one(list(focus)), voiced_vowels=voiced_vowels, seed=seed,
        focus_strength=focus_strength)
    if not bool(torch.isfinite(waveform).all()):
        raise RuntimeError("the model produced samples that are not finite")
    return waveform[0, :int(sample_counts[0])].float().cpu().numpy(), diagnostics


def synthesize_text(model, text, voice, auto_stress=None, focus=None, focus_strength=None, **controls):
    """A short text as ONE utterance (no splitting, no peak limit) -> (samples, Diagnostics, Phonemes).

    Words wrapped in ``*word*`` override automatic logical stress when ``focus`` is not given.
    """
    phonemes, parsed_focus = phonemize_with_focus(text, auto_stress)
    if len(phonemes) > model.config.symbol_limit:
        raise ValueError(f"{len(phonemes)} symbols in one utterance, the limit is {model.config.symbol_limit}")
    eff_focus = (parsed_focus if model.has_focus else None) if focus is None else focus
    eff_fs = (1.5 if parsed_focus is not None else 1.0) if focus_strength is None else float(focus_strength)
    return synthesize(model, phonemes, voice, focus=eff_focus, focus_strength=eff_fs, **controls) + (phonemes,)


# --- text of any length ---------------------------------------------------------------------

def add_final_mark(text):
    """Close a text that just stops, so its last sentence is read with a falling end."""
    core = re.sub(rf"{_SPACE}+$", "", text)
    if not core:
        return text
    tail = re.split(rf"{_SPACE}+", core)[-1]
    if any(c.isalnum() for c in tail):
        closed = tail.rstrip("\"'”’)]»")[-1:] in tuple(".!?…,;:")
    else:
        closed = any(c in tail for c in _CLOSERS) or tail in (",", ";", ":")
    return text if closed else core + "."


def _is_laughter(sentence):
    words = [_NOT_LETTERS.sub("", word) for word in sentence.split(" ")]
    words = [word for word in words if word]
    return bool(words) and all(_LAUGH.fullmatch(word) for word in words)


def split_sentences(text):
    text = re.sub(rf"{_SPACE}+", " ", text).strip(" ")
    sentences, pending = [], ""
    for piece in _BOUNDARY.split(text):
        pending = f"{pending} {piece}" if pending else piece
        if not _OPEN_END.search(pending):
            sentences.append(pending)
            pending = ""
    if pending:
        sentences.append(pending)
    sentences = [s for s in sentences if any(c.isalnum() for c in s)]

    # Written laughter is never spoken alone: it leans on the sentence before it and pulls
    # the next one in; at the very start it leans on the first real sentence.
    results, prefix, join_next = [], "", False
    for sentence in sentences:
        if _is_laughter(sentence):
            if results:
                results[-1] += " " + sentence
                join_next = True
            else:
                prefix = f"{prefix} {sentence}" if prefix else sentence
        elif join_next:
            results[-1] += " " + sentence
            join_next = False
        else:
            results.append(f"{prefix} {sentence}" if prefix else sentence)
            prefix = ""
    return results or ([prefix] if prefix else [])


def cut_piece(piece):
    """Smaller parts of a piece that is too long for one utterance."""
    parts = re.split(r"(?<=[,;:—])\s+", piece)
    if len(parts) > 1:
        return parts
    words = piece.split()
    if len(words) < 2:
        raise ValueError(f"a single word is too long to be spoken: {piece[:40]!r}")
    middle = (len(words) + 1) // 2
    return [" ".join(words[:middle]), " ".join(words[middle:])]


def limit_peak(samples, peak=PEAK):
    """Scale the audio down when it exceeds ``peak``; never up."""
    if peak is None or not len(samples):
        return samples
    # Compared as float32, the type of the samples: a peak of exactly 0.99 is left alone.
    loudest, peak = np.abs(samples).max(), np.float32(peak)
    return samples * (peak / loudest) if loudest > peak else samples


def read_speed_tags(text):
    """Text with ``[speed=0.8]`` ... ``[/speed]`` tags -> (the text without them, the changes of speed).

    A change is (number of non-space characters before it, factor in force from there on). Tags may
    be nested: a closing tag returns to the factor that was in force before its opening tag. A tag
    takes effect from the next word (punctuation before that word is still read at the earlier speed).
    """
    plain, changes, stack, seen, last = [], [], [1.0], 0, 0
    for tag in _SPEED_TAG.finditer(text):
        between = text[last:tag.start()]
        plain.append(between)
        seen += len("".join(between.split()))
        last = tag.end()
        if tag.group(2):
            if len(stack) == 1:
                raise ValueError("a closing [/speed] without an opening [speed=...]")
            stack.pop()
        else:
            factor = float(tag.group(1))
            if not SPEED_RANGE[0] <= factor <= SPEED_RANGE[1]:
                raise ValueError(f"speed {factor} is outside {SPEED_RANGE}")
            stack.append(factor)
        changes.append((seen, stack[-1]))
    plain.append(text[last:])
    return "".join(plain), changes


def speak(model, text, voice, peak=PEAK, auto_stress=None, seed=0, speed=1.0, focus_strength=None, **controls):
    """Text of any length -> (float32 samples, the list of Phonemes spoken).

    ``peak=None`` returns the audio as the model made it. ``controls`` are those of ``synthesize``.
    The text may carry speed tags, ``[speed=0.8]slower words[/speed]`` (a tag's factor multiplies
    ``speed`` for the words it encloses, across sentence ends too) and ``*word*`` logical-stress
    markers (when the model has a focus stage).
    """
    cap = model.config.symbol_limit - BROWSER_MARGIN
    waves, spoken = [], []
    text, changes = read_speed_tags(text)

    def marked(piece, first):
        """The piece with a MARK at every change inside it, the factor at its start, the factors after the marks."""
        inside = [(at - first, factor) for at, factor in changes if first < at < first + len("".join(piece.split()))]
        start = [factor for at, factor in changes if at <= first]
        out, count, wanted = [], 0, [at for at, _ in inside]
        for char in piece:
            if not char.isspace():
                out.extend(MARK for at in wanted if at == count)
                count += 1
            out.append(char)
        return "".join(out), (start[-1] if start else 1.0), [factor for _, factor in inside]

    def say(piece, first):
        with_marks, factor, later = marked(piece, first) if changes else (piece, 1.0, [])
        try:
            phonemes, parsed_focus = phonemize_with_focus(with_marks, auto_stress)
        except UnreadableText:
            return
        if len(phonemes) <= cap:
            rate = speed * factor
            if later:           # a speed for every symbol: the factor changes at each mark
                rate, steps = [], [0] + phonemes.marks + [len(phonemes)]
                for factor, start, stop in zip([factor] + later, steps, steps[1:]):
                    rate.extend([min(max(speed * factor, SPEED_RANGE[0]), SPEED_RANGE[1])] * (stop - start))
            try:
                eff_focus = parsed_focus if (model.has_focus and "focus" not in controls) else controls.get("focus")
                eff_fs = (1.5 if parsed_focus is not None else 1.0) if focus_strength is None else float(focus_strength)
                call_controls = {k: v for k, v in controls.items() if k != "focus"}
                wave, _ = synthesize(model, phonemes, voice, seed=seed + len(spoken), speed=rate,
                                     focus=eff_focus, focus_strength=eff_fs, **call_controls)
            except TooManyFrames:
                pass
            else:
                waves.append(wave)
                phonemes.marks = []
                spoken.append(phonemes)
                return
        for part in cut_piece(piece):
            say(part, first)
            first += len("".join(part.split()))

    text = add_final_mark(text)
    squeezed, after = "".join(text.split()), 0
    for sentence in split_sentences(text):
        core = "".join(sentence.split())
        first = squeezed.find(core, after)          # the splitter drops sentences without a letter or a digit
        first = after if first < 0 else first
        after = first + len(core)
        say(sentence, first)
    if not spoken:
        raise UnreadableText("there is nothing to read aloud: only Ukrainian text can be read")
    return limit_peak(np.concatenate(waves), peak), spoken
