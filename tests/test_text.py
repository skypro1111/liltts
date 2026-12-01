import pytest

from liltts import text
from liltts import ukrainian as rules
from liltts.text import UnreadableText, phonemize


def plain(sentence, **options):
    return phonemize(sentence, auto_stress=False, **options)


def test_inventory_order_and_classes():
    assert len(text.SYMBOLS) == 116
    assert text.SYMBOLS[:5] == ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>")
    assert "".join(text.SYMBOLS[5:17]) == ",.?!;:\"'()—…"
    assert text.SYMBOLS[17:21] == ("p", "pʲ", "pː", "pʲː")
    assert text.SYMBOLS[101:110] == ("d͡ʒ", "d͡ʒʲ", "d͡ʒː", "d͡ʒʲː", "j", "jː", "w", "ʍ", "u̯")
    assert text.SYMBOLS[110:] == ("ɑ", "ɛ", "i", "ɪ", "u", "ɔ")
    assert text.SOUNDING_IDS == {4} | set(range(17, 116))
    assert text.VOWEL_IDS == set(range(110, 116))
    assert text.CLOSING_IDS == {6, 7, 8, 16}


def test_fingerprint_of_the_production_inventory():
    assert text.frontend_fingerprint() == "329a4ba0f66126f2f670b11c5da1e8a9d40589bb47d7dff99c4b2b51d43ab8f9"
    assert text.frontend_fingerprint(dict(text.FRONTEND_IDENTITY, language="xx")) != text.frontend_fingerprint()


def test_only_one_frontend():
    assert text.select_frontend("uk") == "uk"
    with pytest.raises(ValueError):
        text.select_frontend("en")


@pytest.mark.parametrize("bad", ["", "  \n", None, 5])
def test_empty_text_is_invalid(bad):
    with pytest.raises(ValueError):
        phonemize(bad)


@pytest.mark.parametrize("signs", ["?!", "...", "— ,"])
def test_nothing_to_pronounce(signs):
    with pytest.raises(UnreadableText):
        plain(signs)
    assert issubclass(UnreadableText, ValueError)


def test_sequence_layout():
    result = plain("маˈма, тато!")
    assert result.symbols == "<bos> m ɑ m ɑ , t ɑ t ɔ ! <eos>".split()
    assert result.ids == [text.SYMBOL_ID[s] for s in result.symbols]
    assert result.stress == [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert len(result) == 12 and result.unknown == []


def test_gap_only_between_sounds():
    assert plain("так так. так").symbols == "<bos> t ɑ k <sp> t ɑ k . t ɑ k <eos>".split()


def test_repeated_marks_collapse_but_different_marks_stay():
    assert plain("так!! так. . так?!").symbols == "<bos> t ɑ k ! t ɑ k . t ɑ k ? ! <eos>".split()


def test_apostrophe_inside_a_word_is_not_punctuation():
    assert "'" not in plain("п'ять").symbols
    assert "'" not in plain("пʼяˈть").symbols
    assert plain("'так'").symbols == "<bos> ' t ɑ k ' <eos>".split()
    assert text._pieces("об'єˈкт 'і' яˈ'м") == ["об'єˈкт", "'", "і", "'", "яˈ'м"]


def test_stress_only_on_vowels():
    result = plain("сонцеˈ світиˈть")
    assert all(level == 0 or symbol in rules.VOWELS for symbol, level in zip(result.symbols, result.stress))
    assert sum(result.stress) == 2


def test_environment_switches_automatic_stress(monkeypatch):
    calls = []
    monkeypatch.setattr(rules, "stress_text", lambda value: calls.append(value) or value)
    monkeypatch.setenv(text.AUTO_STRESS_VARIABLE, "0")
    phonemize("так")
    assert calls == []
    monkeypatch.setenv(text.AUTO_STRESS_VARIABLE, "1")
    phonemize("так")
    monkeypatch.delenv(text.AUTO_STRESS_VARIABLE)
    phonemize("так")
    phonemize("так", auto_stress=False)
    assert len(calls) == 2


def test_sounds_outside_the_inventory(monkeypatch):
    sounds = [("ɑː", 1), ("jʲ", 0), ("jʲː", 0), ("ɔ̯", 0), ("q", 1), ("t", 1)]
    monkeypatch.setattr(rules, "phrase_words", lambda piece: [sounds])
    result = plain("слово")
    assert result.symbols == ["<bos>", "ɑ", "j", "jː", "ɔ", "<unk>", "t", "<eos>"]
    assert result.stress == [0, 1, 0, 0, 0, 0, 0, 0]      # a level counts on vowels only
    assert result.unknown == ["q"]


def test_marks_are_not_spoken_and_give_word_positions():
    mark = text.MARK
    bare = plain("У 2024 році ми жили тут, а не там.")
    marked = plain(f"У {mark}2024 році{mark} ми жи{mark}ли тут, а не там.{mark}")
    assert (marked.symbols, marked.ids, marked.stress) == (bare.symbols, bare.ids, bare.stress)
    assert bare.marks == [] and len(marked.marks) == 4
    first, second, third, last = marked.marks
    # Each position is where the word after the mark begins, the gap in front of it included.
    assert marked.symbols[first] == "<sp>" and marked.symbols[first - 1] == "u"
    assert marked.symbols[second] == "<sp>" and "".join(marked.symbols[second + 1:second + 3]) == "mɪ"
    assert "".join(marked.symbols[third + 1:third + 4]) == "tut"          # a mark inside "жили" waits for the word's end
    assert last == len(marked) - 1 and marked.symbols[last] == "<eos>"
    assert plain(f"{mark}так").marks == [1] and plain(f"так{mark}").marks == [4]


def test_marks_do_not_disturb_automatic_stress():
    pytest.importorskip("ukrainian_word_stress")
    line = "Дідусю, вечеря готова, сідайте!"
    words = line.split(" ")
    for cut in range(1, len(words)):
        marked = " ".join((text.MARK if index == cut else "") + word for index, word in enumerate(words))
        with_marks, without = phonemize(marked, auto_stress=True), phonemize(line, auto_stress=True)
        assert (with_marks.ids, with_marks.stress) == (without.ids, without.stress) and len(with_marks.marks) == 1

