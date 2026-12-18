"""Text -> symbol ids and stress ids: the layer between the rule files and the network."""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field

from . import ukrainian as rules

PAD, START, END, GAP, UNKNOWN = SPECIALS = ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>")
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")
# The order is frozen: trained tables are indexed by it.
SYMBOLS = SPECIALS + PUNCTUATION + tuple(rules.CONSONANTS) + tuple(rules.VOWELS)
SYMBOL_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}

SOUNDING_IDS = frozenset(SYMBOL_ID[s] for s in (UNKNOWN,) + tuple(rules.CONSONANTS) + tuple(rules.VOWELS))
VOWEL_IDS = frozenset(SYMBOL_ID[s] for s in rules.VOWELS)
CLOSING_IDS = frozenset(SYMBOL_ID[s] for s in (".", "?", "!", "…"))

# Data strings, deliberately not derived from the package name: the identity is hashed
# into every checkpoint and the variable is read by users' scripts.
FRONTEND_NAME = "uk"
FRONTEND_IDENTITY = {"frontend_version": "uk-1", "language": "uk", "phonemizer": "liltts.ukrainian",
                     "symbols": list(SYMBOLS)}
AUTO_STRESS_VARIABLE = "LILTTS_AUTO_STRESS"
# A private-use character a caller may put into a text: it is not spoken and changes no symbol;
# `Phonemes.marks` gives, for each one, the position of the first symbol of the word after it
# (inside a word it counts as standing after that word). See liltts.speak, speed tags.
MARK = "\ue000"

_LENGTH, _SOFT, _NON_SYLLABIC = "ː", "ʲ", "̯"
_SOUNDS = frozenset(rules.CONSONANTS) | frozenset(rules.VOWELS)
_FOCUS_MARK = re.compile(r"\*([^*\n]+)\*")


class UnreadableText(ValueError):
    """The text has no sound in it (signs only, or no Ukrainian letters)."""


def frontend_fingerprint(identity=None):
    record = json.dumps(FRONTEND_IDENTITY if identity is None else identity, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(record.encode("utf-8")).hexdigest()


def select_frontend(name):
    if name != FRONTEND_NAME:
        raise ValueError(f"unknown front end {name!r}; the only one is {FRONTEND_NAME!r}")
    return name


@dataclass
class Phonemes:
    symbols: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    stress: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    marks: list = field(default_factory=list)      # for every MARK of the text, the position of the symbol after it

    def __len__(self):
        return len(self.ids)

    def _append(self, symbol, level=0):
        self.symbols.append(symbol)
        self.ids.append(SYMBOL_ID[symbol])
        self.stress.append(level)


def _pieces(text):
    """Punctuation marks and the stretches of text between them, in order."""
    pieces, start = [], 0

    def close_word(end):
        word = text[start:end].strip()
        if word:
            pieces.append(word)

    for i, char in enumerate(text):
        if char not in PUNCTUATION:
            continue
        if char == "'" and 0 < i < len(text) - 1:
            before, after = text[i - 1], text[i + 1]
            if (before.isalpha() and (after.isalpha() or after == rules.STRESS)) \
                    or (before == rules.STRESS and after.isalpha()):
                continue    # an apostrophe inside a word belongs to its spelling
        close_word(i)
        pieces.append(char)
        start = i + 1
    close_word(len(text))
    return pieces


def _inventory_sound(sound):
    """The inventory symbol for a sound of the rules, or None."""
    if sound in _SOUNDS:
        return sound
    for candidate in (sound.replace(_LENGTH, ""), sound.replace(_SOFT, ""),
                      sound.replace(_LENGTH, "").replace(_SOFT, ""), sound.replace(_NON_SYLLABIC, "")):
        if candidate in SYMBOL_ID:
            return candidate
    return None


def _words_in(text):
    """How many words the front end makes of a normalised text."""
    return sum(len(rules.phrase_words(piece)) for piece in _pieces(text) if piece not in PUNCTUATION)


def phonemize(text, auto_stress=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the text must be a non-empty string")
    if auto_stress is None:
        auto_stress = os.environ.get(AUTO_STRESS_VARIABLE) != "0"
    # Marks are taken out before anything reads the text, so that they change neither the reading of a
    # number nor the stress of a word; each is remembered by the number of words in front of it.
    parts = text.split(MARK)
    before = [_words_in(rules.normalize(head)) if head.strip() else 0
              for head in ("".join(parts[:k]) for k in range(1, len(parts)))]
    text = rules.normalize("".join(parts))
    if auto_stress:
        text = rules.stress_text(text)

    result = Phonemes()
    result._append(START)
    said = 0
    for piece in _pieces(text):
        if piece in PUNCTUATION:
            if result.symbols[-1] != piece:
                result._append(piece)
            continue
        for word in rules.phrase_words(piece):
            while before and before[0] <= said:     # the mark stands before this word
                result.marks.append(len(result.symbols))
                before.pop(0)
            said += 1
            if result.ids[-1] in SOUNDING_IDS:
                result._append(GAP)
            for sound, level in word:
                symbol = _inventory_sound(sound)
                if symbol is None:
                    result.unknown.append(sound)
                    result._append(UNKNOWN)
                else:
                    result._append(symbol, level if symbol in rules.VOWELS else 0)
    result.marks.extend([len(result.symbols)] * len(before))
    result._append(END)
    if not SOUNDING_IDS.intersection(result.ids):
        raise UnreadableText("there is nothing to pronounce in this text")
    return result


def sentence_words(ids):
    """The sentences of a symbol sequence, each a list of its words as (first position, stop position).

    A word is a run of sounding symbols; a sentence-closing mark closes the sentence when at
    least one word was collected since the last one; the words left at the end form a last
    sentence. These are the words and sentences among which the focus stage chooses.
    """
    sentences, words, start = [], [], None
    for position, symbol in enumerate(list(ids) + [None]):
        if symbol in SOUNDING_IDS:
            start = position if start is None else start
            continue
        if start is not None:
            words.append((start, position))
            start = None
        if words and (symbol is None or symbol in CLOSING_IDS):
            sentences.append(words)
            words = []
    return sentences


def phonemize_with_focus(text, auto_stress=None):
    """Phonemise text that may contain ``*word*`` logical-stress markup.

    Returns ``(Phonemes, focus_marks)`` where ``focus_marks`` is ``None`` when no
    ``*...*`` markers appear (so the model uses its automatic focus scorer), or a
    list of ``0/1`` flags aligned 1-to-1 with ``Phonemes.ids`` marking every symbol
    of the starred words.
    """
    if "*" not in text or not _FOCUS_MARK.search(text):
        return phonemize(text, auto_stress), None
    clean = _FOCUS_MARK.sub(r"\1", text)
    phones = phonemize(clean, auto_stress)
    all_words = [span for sent in sentence_words(phones.ids) for span in sent]

    flags, pos = [], 0
    for match in _FOCUS_MARK.finditer(text):
        for marked, segment in ((False, text[pos:match.start()]), (True, match.group(1))):
            plain = segment.replace(MARK, "")
            if not plain.strip():
                continue
            norm = rules.normalize(plain)
            if not norm.strip():
                continue
            for piece in _pieces(norm):
                if piece not in PUNCTUATION:
                    n_words = sum(
                        1 for w in rules.phrase_words(piece)
                        if any(_inventory_sound(sound) is not None for sound, _ in w)
                    )
                    flags.extend([1 if marked else 0] * n_words)
        pos = match.end()
    if pos < len(text):
        plain = text[pos:].replace(MARK, "")
        if plain.strip():
            norm = rules.normalize(plain)
            if norm.strip():
                for piece in _pieces(norm):
                    if piece not in PUNCTUATION:
                        n_words = sum(
                            1 for w in rules.phrase_words(piece)
                            if any(_inventory_sound(sound) is not None for sound, _ in w)
                        )
                        flags.extend([0] * n_words)

    focus = [0] * len(phones.ids)
    for flag, (a, b) in zip(flags, all_words):
        if flag:
            for idx in range(a, b):
                focus[idx] = 1
    return phones, (focus if any(focus) else None)
