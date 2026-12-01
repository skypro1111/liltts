import numpy as np
import pytest

from liltts.speak import add_final_mark, cut_piece, limit_peak, split_sentences


@pytest.mark.parametrize("given, expected", [
    ("привіт", "привіт."), ("привіт,", "привіт,"), ("привіт :)", "привіт :)."), ('привіт "так!"', 'привіт "так!"'),
    ("привіт »", "привіт »."), ("ок ,", "ок ,"), ("ок ...", "ок ..."), ("ок —", "ок —."), ("слово)", "слово)."),
    ("слово.)  \n", "слово.)  \n"), ("кінець!»", "кінець!»"), ("кінець»", "кінець»."), ("5", "5."),
    ("a﻿", "a."), ("  ", "  "), ("", ""),
])
def test_final_mark(given, expected):
    assert add_final_mark(given) == expected


@pytest.mark.parametrize("given, expected", [
    ('Проф. Іваненко прийшов. Він сказав: "Привіт!" А потім пішов.',
     ["Проф. Іваненко прийшов.", 'Він сказав: "Привіт!"', "А потім пішов."]),
    ("Ха-ха-ха! Це смішно. Хе-хе.", ["Ха-ха-ха! Це смішно. Хе-хе."]),
    ("Це смішно. Ха-ха! Справді?", ["Це смішно. Ха-ха! Справді?"]),
    ("Ха-ха! Хе-хе! Привіт. Як ти?", ["Ха-ха! Хе-хе! Привіт.", "Як ти?"]),
    ("Ціна 3.5 грн. Наступне речення. маленька літера. Далі",
     ["Ціна 3.5 грн.", "Наступне речення. маленька літера.", "Далі."]),
    ("А. С. Пушкін народився в 1799 р. У Москві.", ["А. С. Пушкін народився в 1799 р. У Москві."]),
    ("Він сказав «так». Вона ні.", ["Він сказав «так».", "Вона ні."]),
    ("Що?! Ні... Так… Добре", ["Що?!", "Ні...", "Так…", "Добре."]),
    (":) ... !!! Текст", ["Текст."]),
    ("Hello world. This is e.g. a test. Dr. Who came at 5 p.m. Then left.",
     ["Hello world.", "This is e.g. a test.", "Dr. Who came at 5 p.m. Then left."]),
    ("перше\n\nдруге речення.\tТретє", ["перше друге речення.", "Третє."]),
    ('Кінець (так.) Далі йде. "Цитата." Ще.', ["Кінець (так.)", "Далі йде.", '"Цитата."', "Ще."]),
    ("Ха", ["Ха."]),
    ("х-х. Привіт", ["х-х. Привіт."]),
    ("...", []),
])
def test_sentences(given, expected):
    assert split_sentences(add_final_mark(given)) == expected


@pytest.mark.parametrize("given, expected", [
    ("один, два; три: чотири — п'ять", ["один,", "два;", "три:", "чотири —", "п'ять"]),
    ("один два три", ["один два", "три"]),
    ("один два три чотири п'ять", ["один два три", "чотири п'ять"]),
])
def test_cutting(given, expected):
    assert cut_piece(given) == expected


@pytest.mark.parametrize("given", ["слово", "один,два"])
def test_a_single_word_cannot_be_cut(given):
    with pytest.raises(ValueError):
        cut_piece(given)


def test_peak_limit():
    loud = np.array([0.5, -2.0], dtype=np.float32)
    assert np.allclose(limit_peak(loud), [0.2475, -0.99]) and limit_peak(loud).dtype == np.float32
    quiet = np.array([0.5, -0.99], dtype=np.float32)
    assert limit_peak(quiet) is quiet
    assert limit_peak(loud, None) is loud
    assert len(limit_peak(np.zeros(0, dtype=np.float32))) == 0
