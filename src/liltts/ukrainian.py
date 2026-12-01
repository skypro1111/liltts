"""Ukrainian text -> words of ``(phone, stress)`` pairs.

Three steps, all rule-based except the optional automatic stress:

1. ``normalize``: Unicode clean-up, numbers, units and a few abbreviations
   spelled out in words (num2words), Latin letters transliterated.
2. Stress. A text may carry its own marks: ``ˈ`` (U+02C8) or a combining acute
   (U+0301) AFTER the stressed vowel, the convention of the training corpus.
   Words without a mark get one from ``ukrainian-word-stress`` when automatic
   stress is on (inference), and single-vowel words that are not clitics are
   stressed by rule.
3. ``word_phones``: grapheme-to-phoneme rules ported from the Wiktionary module
   uk-pron (via the Python port in pflowtts / lang-uk ipa-uk). Assimilation of
   voicing and palatalization, geminates and the allophones of /ʋ/ are kept.
   Vowel reduction (ɐ, ʊ, e, o) is NOT applied: the stress feature carries it,
   so a wrong or missing stress mark changes one feature, not the phone.
"""

import re
import unicodedata

ACUTE = "́"
STRESS = "ˈ"
VOWEL_LETTERS = "аеєиіїоуюя"
LETTERS = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя'"

# --- phone inventory ---------------------------------------------------------

VOWELS = ("ɑ", "ɛ", "i", "ɪ", "u", "ɔ")
_PAIRED = ("p", "b", "t", "d", "k", "ɡ", "f", "s", "z", "ʃ", "ʒ", "x", "ɦ", "m", "n", "l", "r", "ʋ",
           "t͡s", "d͡z", "t͡ʃ", "d͡ʒ")
CONSONANTS = tuple(base + mark for base in _PAIRED for mark in ("", "ʲ", "ː", "ʲː")) + ("j", "jː", "w", "ʍ", "u̯")
PHONES = CONSONANTS + VOWELS
_VOICELESS_BASE = ("p", "t", "k", "f", "s", "ʃ", "x", "t͡s", "t͡ʃ")
VOICELESS = tuple(p for p in CONSONANTS if p.rstrip("ʲː") in _VOICELESS_BASE) + ("ʍ",)
FRICATIVES = tuple(p for p in CONSONANTS if p.rstrip("ʲː") in ("f", "s", "ʃ", "x"))
_PHONE_SET = frozenset(PHONES)

# Single-vowel words that are normally unstressed (proclitics, particles).
CLITICS = frozenset("""
а б би в во ж же з зі зо й і із к ку на над не о об од по під при про та у за до від без для чи ще аж хоч ось от
""".split())

# --- normalization -----------------------------------------------------------

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "ʼ": "'", "ʹ": "'", "′": "'",
                         "´": ACUTE, "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"',
                         "–": "—", "―": "—", "‑": "-", "[": "(", "{": "(", "]": ")", "}": ")",
                         # Russian letters that turn up in Ukrainian text
                         "ы": "и", "Ы": "И", "э": "е", "Э": "Е", "ъ": "'", "Ъ": "'"})
_LATIN = {"a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "і", "j": "дж",
          "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т",
          "u": "у", "v": "в", "w": "в", "x": "кс", "y": "і", "z": "з"}
_LATIN_PAIRS = {"sh": "ш", "ch": "ч", "th": "т", "ph": "ф", "oo": "у", "ee": "і", "kh": "х", "zh": "ж", "ck": "к"}
_LATIN_LETTER_NAMES = {"a": "ей", "b": "бі", "c": "сі", "d": "ді", "e": "і", "f": "еф", "g": "джі", "h": "ейч",
                       "i": "ай", "j": "джей", "k": "кей", "l": "ел", "m": "ем", "n": "ен", "o": "оу", "p": "пі",
                       "q": "к'ю", "r": "ар", "s": "ес", "t": "ті", "u": "ю", "v": "ві", "w": "дабл ю", "x": "екс",
                       "y": "вай", "z": "зед"}
_CYRILLIC_LETTER_NAMES = {"б": "бе", "в": "ве", "г": "ге", "ґ": "ґе", "д": "де", "ж": "же", "з": "зе", "к": "ка",
                          "л": "ел", "м": "ем", "н": "ен", "п": "пе", "р": "ер", "с": "ес", "т": "те", "ф": "еф",
                          "х": "ха", "ц": "це", "ч": "че", "ш": "ша", "щ": "ща"}

ABBREVIATIONS = {
    "т. д.": "тощо", "т.д.": "тощо", "т. п.": "тощо", "т.п.": "тощо", "і т.д": "і так далі",
    "напр.": "наприклад", "див.": "дивись", "тис.": "тисяч", "млн": "мільйонів", "млрд": "мільярдів",
    "вул.": "вулиця", "просп.": "проспект", "грн.": "гривень", "коп.": "копійок", "ім.": "імені",
    "проф.": "професор", "акад.": "академік", "р.": "року", "рр.": "років", "ст.": "століття", "хв.": "хвилин",
    "сек.": "секунд", "год.": "годин", "кг": "кілограмів", "км": "кілометрів",
}
_ABBREVIATION_RE = re.compile(r"(?<![\w'])(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True))
                              + r")(?![\w])", re.IGNORECASE)

_UNITS = {  # symbol -> (gender, forms for 1 / 2-4 / 5+)
    "%": ("masculine", ("відсоток", "відсотки", "відсотків")),
    "$": ("masculine", ("долар", "долари", "доларів")),
    "€": ("neuter", ("євро", "євро", "євро")),
    "₴": ("feminine", ("гривня", "гривні", "гривень")),
    "грн": ("feminine", ("гривня", "гривні", "гривень")),
    "°": ("masculine", ("градус", "градуси", "градусів")),
}
_ORDINAL_ENDINGS = {
    "й": ("nominative", "masculine"), "ий": ("nominative", "masculine"), "ій": ("nominative", "masculine"),
    "а": ("nominative", "feminine"), "я": ("nominative", "feminine"), "е": ("nominative", "neuter"),
    "го": ("genitive", "masculine"), "ого": ("genitive", "masculine"), "ї": ("genitive", "feminine"),
    "ої": ("genitive", "feminine"), "му": ("locative", "masculine"), "ому": ("locative", "masculine"),
    "у": ("accusative", "feminine"), "ю": ("accusative", "feminine"), "им": ("instrumental", "masculine"),
    "ім": ("locative", "masculine"), "ими": ("instrumental", "plural"), "і": ("nominative", "plural"),
    "х": ("genitive", "plural"), "их": ("genitive", "plural"),
}


def _plural_form(number):
    n = int(number) % 100
    if 11 <= n <= 14:
        return 2
    return 0 if n % 10 == 1 else 1 if n % 10 in (2, 3, 4) else 2


_HARD = {("nominative", "masculine"): "ий", ("genitive", "masculine"): "ого", ("dative", "masculine"): "ому",
         ("accusative", "masculine"): "ий", ("instrumental", "masculine"): "им", ("locative", "masculine"): "ому",
         ("nominative", "feminine"): "а", ("genitive", "feminine"): "ої", ("dative", "feminine"): "ій",
         ("accusative", "feminine"): "у", ("instrumental", "feminine"): "ою", ("locative", "feminine"): "ій",
         ("nominative", "neuter"): "е", ("genitive", "neuter"): "ого", ("dative", "neuter"): "ому",
         ("accusative", "neuter"): "е", ("instrumental", "neuter"): "им", ("locative", "neuter"): "ому",
         ("nominative", "plural"): "і", ("genitive", "plural"): "их", ("instrumental", "plural"): "ими"}
_SOFT = {key: {"ий": "ій", "ого": "ього", "ому": "ьому", "им": "ім", "а": "я", "ої": "ьої", "у": "ю", "ою": "ьою",
               "е": "є", "их": "іх", "ими": "іми"}.get(value, value) for key, value in _HARD.items()}


def _ordinal(number, case="nominative", gender="masculine"):
    """Ordinal numeral in any case: num2words gives the nominative masculine,
    the last word is declined here like an adjective."""
    from num2words import num2words
    words = num2words(int(number), lang="uk", to="ordinal").split()
    last = words[-1]
    if last.endswith("ій"):
        stem, table = last[:-2], _SOFT
    elif last.endswith("ий"):
        stem, table = last[:-2], _HARD
    else:
        return " ".join(words)
    words[-1] = stem + table.get((case, gender), table[("nominative", "masculine")])
    return " ".join(words)


def _words(number, to="cardinal", case="nominative", gender="masculine"):
    from num2words import num2words
    if to == "ordinal":
        try:
            return _ordinal(number, case, gender)
        except Exception:
            pass
    try:
        return num2words(int(number), lang="uk", to=to, case=case, gender=gender)
    except (TypeError, NotImplementedError, ValueError, KeyError):
        try:
            return num2words(int(number), lang="uk", to=to)
        except Exception:
            return " ".join(num2words(int(d), lang="uk") for d in number)


def _number(match):
    whole, fraction, dash, ending, unit = match.group("whole"), match.group("fraction"), match.group("dash"), \
        match.group("ending"), match.group("unit")
    whole = whole.replace(" ", "").replace(" ", "")
    if dash and ending:
        case, gender = _ORDINAL_ENDINGS.get(ending.lower(), ("nominative", "masculine"))
        return " " + _words(whole, "ordinal", case, gender) + " "
    if fraction:
        text = f"{_words(whole, gender='feminine')} кома {_words(fraction, gender='feminine')}"
        if unit:
            text += " " + _UNITS[unit.lower()][1][1]
        return " " + text + " "
    if unit:
        gender, forms = _UNITS[unit.lower()]
        return f" {_words(whole, gender=gender)} {forms[_plural_form(whole)]} "
    return " " + _words(whole) + " " + (ending or "")


_NUMBER_RE = re.compile(r"(?P<whole>\d{1,3}(?:[  ]\d{3})+|\d+)(?:[.,](?P<fraction>\d+))?"
                        r"(?:(?P<dash>-)(?P<ending>[а-яіїєґ]{1,3})\b)?"
                        r"\s?(?P<unit>%|\$|€|₴|°|грн\b)?", re.IGNORECASE)
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_YEAR_RE = re.compile(r"\b(\d{1,4})\s+(рік|року|році|роком|рр?\.)(?=\W|$)")
_YEAR_CASES = {"рік": "nominative", "року": "genitive", "році": "locative", "роком": "instrumental", "р.": "genitive",
               "рр.": "genitive"}


def _year(match):
    word = match.group(2)
    case = _YEAR_CASES.get(word, "genitive")
    return f" {_words(match.group(1), 'ordinal', case, 'masculine')} {word if not word.endswith('.') else 'року'}"


def _time(match):
    hours, minutes = match.group(1), match.group(2)
    return f" {_words(hours, gender='feminine')} {_words(minutes, gender='feminine') if minutes != '00' else 'нуль нуль'} "


def _latin_word(match):
    word = match.group(0)
    if word.isupper() and len(word) <= 5:   # acronym: spell it
        return " ".join(_LATIN_LETTER_NAMES.get(c.lower(), "") for c in word)
    lower, out, i = word.lower(), [], 0
    while i < len(lower):
        pair = lower[i:i + 2]
        if pair in _LATIN_PAIRS:
            out.append(_LATIN_PAIRS[pair])
            i += 2
        else:
            out.append(_LATIN.get(lower[i], ""))
            i += 1
    return "".join(out)


def normalize(text):
    """Clean text ready for chunking: marks, numbers and Latin words resolved.
    Stress marks are kept and become ``ˈ`` after the vowel."""
    text = unicodedata.normalize("NFD", text)       # separates combining acute from its vowel
    text = text.translate(_QUOTES)
    # Combining marks: acute (stress) -> ˈ ; й/ї decomposed by NFD are recomposed below.
    text = text.replace(ACUTE, STRESS)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[̀-ͯ]", "", text)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s|^-\s", "—", text)
    text = text.replace("№", " номер ").replace("\u00a7", " параграф ").replace("&", " і ").replace("+", " плюс ")
    text = _ABBREVIATION_RE.sub(lambda m: ABBREVIATIONS.get(m.group(0).lower(), m.group(0)), text)
    text = _TIME_RE.sub(_time, text)
    text = _YEAR_RE.sub(_year, text)
    text = _NUMBER_RE.sub(_number, text)
    text = re.sub(r"[A-Za-z]+", _latin_word, text)
    text = restore_apostrophes(text)
    text = re.sub(r"\s+([,.?!;:…)])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


# --- apostrophes ------------------------------------------------------------

_lexicon = None
_IOTATED = "яюєї"
_CONSONANT_LETTERS = "бвгґджзклмнпрстфхцчшщ"


def lexicon():
    """The word forms of ``ukrainian-word-stress`` (2.9M, lowercase, with
    apostrophes), or an empty set when the package is not installed."""
    global _lexicon
    if _lexicon is None:
        try:
            import os
            import marisa_trie
            import ukrainian_word_stress
            trie = marisa_trie.BytesTrie()
            trie.load(os.path.join(os.path.dirname(ukrainian_word_stress.__file__), "data", "stress.trie"))
            _lexicon = trie
        except Exception:
            _lexicon = frozenset()
    return _lexicon


def _restore_word(word):
    lower = word.lower().replace(STRESS, "")
    words = lexicon()
    if not words or "'" in lower or lower in words:
        return word
    positions = [i for i in range(1, len(lower)) if lower[i] in _IOTATED and lower[i - 1] in _CONSONANT_LETTERS]
    found = [i for i in positions if lower[:i] + "'" + lower[i:] in words]
    if len(found) != 1:
        return word
    letters = [j for j, c in enumerate(word) if c != STRESS]     # index in ``word`` of every letter
    i = letters[found[0]]
    return word[:i] + "'" + word[i:]


def restore_apostrophes(text):
    """Put back apostrophes that were lost (``пять`` -> ``п'ять``,
    ``зявляється`` -> ``з'являється``): a word that is not in the lexicon
    gets the one apostrophe before я/ю/є/ї that makes it a known word."""
    return re.sub(r"[А-Яа-яІіЇїЄєҐґˈ]+(?:'[А-Яа-яІіЇїЄєҐґˈ]+)*", lambda m: _restore_word(m.group(0)), text)


# --- stress ------------------------------------------------------------------

_stressifier = None


def _auto_stress(text):
    global _stressifier
    if _stressifier is None:
        from ukrainian_word_stress import Stressifier
        _stressifier = Stressifier(stress_symbol=STRESS, on_ambiguity="first")
    return _stressifier(text)


def stress_text(text):
    """Add ``ˈ`` after the stressed vowel of words that have no mark."""
    plain = text.replace(STRESS, "")
    if plain == text:
        return _auto_stress(text)
    # Keep the given marks; fill unmarked words from the automatic result.
    automatic = _auto_stress(plain)
    given = re.findall(r"\S+", text)
    filled = re.findall(r"\S+", automatic)
    if len(given) != len(filled):
        return text
    return " ".join(g if STRESS in g or g.replace(STRESS, "") != f.replace(STRESS, "") else f
                    for g, f in zip(given, filled))


# --- grapheme to phoneme (Wiktionary uk-pron) ----------------------------------

_ORTHOGRAPHIC = (
    (r"нтськ", "ньськ"), (r"стськ", "ськ"), (r"нтст", "нст"), (r"стч", "шч"), (r"стд", "зд"), (r"стс", "сː"),
    (r"^зш", "шː"), (r"зш", "жш"), (r"^зч", "шч"), (r"зч", "жч"),
    (r"([бвгґд])\1", r"\1ː"), (r"([^д]+)жж", r"\1жː"), (r"([^д]+)зз", r"\1зː"),
    (r"([йклмнпрстфхцчшщ])\1", r"\1ː"), (r"дждж", r"джː"), (r"дздз", r"дзː"),
)
_CHARS = (
    {"дзь": "d͡zʲ", "тьс": "t͡sʲː"},
    {"дж": "d͡ʒ", "дз": "d͡z", "дс": "d͡zs", "дш": "d͡ʒʃ", "дч": "d͡ʒt͡ʃ", "дц": "d͡zt͡s",
     "тс": "t͡s", "тш": "t͡ʃʃ", "тч": "t͡ʃː", "тц": "t͡sː"},
    {"а": "ɑ", "б": "b", "в": "ʋ", "г": "ɦ", "ґ": "ɡ", "д": "d", "е": "ɛ", "є": "jɛ", "ж": "ʒ", "з": "z",
     "и": "ɪ", "і": "i", "ї": "ji", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n", "о": "ɔ", "п": "p",
     "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "t͡s", "ч": "t͡ʃ", "ш": "ʃ", "щ": "ʃt͡ʃ",
     "ь": "ʲ", "ю": "ju", "я": "jɑ", STRESS: "ˈ"},
)
_PALATALIZABLE = r"[tdsznlrbpʋfɡmkɦxʃʒ]"
_VOICED_OBSTRUENT = r"[bdzʒɡɦ]"
_VOWEL = r"[ɑɛiɪuɔ]"
_CONSONANT = r"[bdzʒɡɦmnlrpftskxʃʋj]"
_VOICING = (("p", "b"), ("s", "z"), ("t͡sʲ", "d͡zʲ"), ("t", "d"), ("f", "v"), ("ʃt͡ʃ", "ʒd͡ʒ"), ("x", "ɦ"),
            ("k", "ɡ"), ("ʃ", "ʒ"), ("tʲ", "dʲ"), ("sʲ", "zʲ"), ("t͡ʃ", "d͡ʒ"), ("t͡s", "d͡z"))


def word_ipa(word):
    """IPA of one lowercase word; ``ˈ`` stands right before the stressed vowel.
    Input stress marks follow the stressed vowel; ``'`` is the apostrophe."""
    p = word
    for pattern, replacement in _ORTHOGRAPHIC:
        p = re.sub(pattern, replacement, p)
    p = p.replace("'", "!")
    for table in _CHARS:
        for key, value in table.items():
            p = p.replace(key, value)
    p = re.sub(r"(" + _VOWEL + r")ˈ", r"ˈ\1", p)
    p = re.sub(r"ˈ+", "ˈ", p)
    # palatalization before /i/ and /j/
    p = re.sub(r"(" + _PALATALIZABLE + r")(ː?)(ˈ?)i", r"\1ʲ\2\3i", p)
    p = re.sub(r"(" + _PALATALIZABLE + r")(ː?)j", r"\1ʲ\2", p)
    p = re.sub(r"ʲːj", r"ʲː", p)
    p = re.sub(r"st͡sʲː?", r"sʲt͡sʲ", p)
    # regressive voicing assimilation
    while True:
        previous = p
        for voiceless, voiced in _VOICING:
            p = re.sub(voiceless + "(" + _VOICED_OBSTRUENT + "+)", voiced + r"\1", p)
        if p == previous:
            break
    p = p.replace("v", "ʋ")
    # soft dentals before soft consonants
    p = re.sub(r"([tdsznl])([^ʲ\W\d_ˈ͡ː!])ʲ", r"\1ʲ\2ʲ", p)
    p = re.sub(r"([tdsznl])t͡sʲ", r"\1ʲt͡sʲ", p)
    p = re.sub(r"([tdsznl])d͡zʲ", r"\1ʲd͡zʲ", p)
    p = re.sub(r"t͡s([^ʲ\W\d_ˈ͡ː!])ʲ", r"t͡sʲ\1ʲ", p)
    p = re.sub(r"d͡z([^ʲ\W\d_ˈ͡ː!])ʲ", r"d͡zʲ\1ʲ", p)
    p = p.replace("d͡zt͡sʲ", "d͡zʲt͡sʲ").replace("t͡sd͡zʲ", "t͡sʲd͡zʲ")
    # hushing before hissing, hissing before hushing
    p = p.replace("ʒt͡sʲ", "zʲt͡sʲ").replace("t͡ʃt͡sʲ", "t͡sʲː").replace("ʃt͡sʲ", "sʲt͡sʲ").replace("ʃsʲ", "sʲː")
    p = p.replace("zʒ", "ʒː").replace("sʃ", "ʃː").replace("zt͡s", "ʒt͡s").replace("zd͡ʒ", "ʒd͡ʒ")
    p = re.sub(r"ʲʲ+", "ʲ", p)
    # /ʋ/: [u̯] in a coda (after a vowel, before a consonant or at the end), [w] before /ɔ, u/
    p = re.sub(r"(" + _VOWEL + r")ʋ(?=[bdzʒɡɦmnlrpftskxʃʋjt]|$|!)", r"\1u̯", p)
    p = re.sub(r"(^|[^ɑɛiɪuɔ̯])ʋ(ˈ?[ɔu])", r"\1w\2", p)
    p = re.sub(r"^ʋ(?=[ptkfsʃx])", "ʍ", p)
    p = p.replace("!", "")
    p = re.sub(r"ʲ?ːʲ", "ʲː", p)
    return p


_UNIT_RE = re.compile(r"ˈ|(?:[td]͡[szʃʒ]|[a-zɑɛɪɔʊɐʋɦɡʃʒʍ])[ʲː̯]*")


def word_phones(word):
    """``[(phone, stress), ...]`` for one word (lowercase, marks after vowels)."""
    ipa = word_ipa(word)
    phones, stressed = [], False
    for unit in _UNIT_RE.findall(ipa):
        if unit == "ˈ":
            stressed = True
            continue
        base = re.sub(r"[ʲː̯]", "", unit)
        unit = base + ("ʲ" if "ʲ" in unit else "") + ("ː" if "ː" in unit else "") + ("̯" if "̯" in unit else "")
        level = 0
        if unit in VOWELS and stressed:
            level, stressed = 1, False
        phones.append((unit, level))
    vowels = [i for i, (p, _) in enumerate(phones) if p in VOWELS]
    if len(vowels) == 1 and not any(s for _, s in phones) and word.replace(STRESS, "") not in CLITICS:
        i = vowels[0]
        phones[i] = (phones[i][0], 1)
    return phones


def phrase_words(piece):
    """Words of a text piece (no punctuation) as lists of ``(phone, stress)``."""
    words = []
    for raw in re.split(r"[\s\-]+", piece.lower()):
        word = "".join(c for c in raw if c in LETTERS or c == STRESS)
        word = word.strip("'")
        if not word.replace(STRESS, "").strip("'"):
            continue
        # one mark per word: keep the first, a second one is a corpus error
        if word.count(STRESS) > 1:
            first = word.index(STRESS)
            word = word[:first + 1] + word[first + 1:].replace(STRESS, "")
        letters = word.replace(STRESS, "").replace("'", "")
        if not any(v in word for v in VOWEL_LETTERS) and len(letters) > 1:   # ДТП, США: spell it
            spelled = [_CYRILLIC_LETTER_NAMES.get(c) for c in word if c in _CYRILLIC_LETTER_NAMES]
            for name in spelled:
                words.append(word_phones(name))
            continue
        phones = word_phones(word)
        if phones:
            words.append(phones)
    return words
