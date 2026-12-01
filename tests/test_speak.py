import math
import re

import numpy as np
import pytest
import torch

from conftest import build
from liltts import cli
from liltts.checkpoint import load_checkpoint, write_container
from liltts.speak import read_speed_tags, speak, synthesize, synthesize_text
from liltts.text import AUTO_STRESS_VARIABLE, SOUNDING_IDS, UnreadableText, phonemize

LONG = "один два три чотири, п'ять шість сім вісім"     # 16 sounds on each side of the comma


def phonemes(text):
    return phonemize(text, auto_stress=False)


def steady(**changes):
    """A model that gives every sound exactly two frames and no pauses."""
    model = build(**changes)
    with torch.no_grad():
        model.timing_stage.readout.weight.zero_()
        model.timing_stage.readout.bias.copy_(torch.tensor([math.log(3.0), -1.0]))
    return model


# --- one utterance -----------------------------------------------------------------------

def test_synthesize(model):
    spoken = phonemes("так, так")
    wave, diagnostics = synthesize(model, spoken, "Borys", speed=1.2)
    assert wave.dtype == np.float32 and wave.shape == ((int(diagnostics.frame_counts.sum()) - 1) * 8,)
    assert diagnostics.frame_counts.shape == (1, len(spoken))
    with pytest.raises(ValueError, match="Anna, Borys"):
        synthesize(model, spoken, "Nobody")
    with pytest.raises(ValueError, match="happy, whispers"):
        synthesize(model, spoken, "Anna", style="gloomy")
    with pytest.raises(ValueError):
        synthesize(model, spoken, "Anna", speed=9.0)


def test_a_voice_may_have_its_own_style(model):
    spoken = phonemes("так, так")

    def direct(voice, style):
        ids, stress = torch.tensor([spoken.ids]), torch.tensor([spoken.stress])
        return model(ids, stress, torch.tensor([len(spoken)]), torch.tensor([voice]), style=torch.tensor([style]))[0][0]

    assert np.array_equal(synthesize(model, spoken, "Anna", style="happy")[0], direct(0, 1).numpy())
    assert np.array_equal(synthesize(model, spoken, "Borys", style="happy")[0], direct(1, 3).numpy())
    assert np.array_equal(synthesize(model, spoken, "Anna")[0], direct(0, 0).numpy())


def test_samples_that_are_not_finite_are_an_error():
    broken = build()
    with torch.no_grad():
        broken.wave_stage.bin_projection.bias.fill_(float("nan"))
    with pytest.raises(RuntimeError):
        synthesize(broken, phonemes("так"), "Anna")


def test_text_as_one_utterance(model):
    wave, diagnostics, spoken = synthesize_text(model, "Так. Ні!", "Anna", auto_stress=False, style="happy")
    assert spoken.symbols == "<bos> t ɑ k . nʲ i ! <eos>".split() and len(wave) > 0
    with pytest.raises(ValueError, match="limit"):
        synthesize_text(build(symbol_limit=6), "Так. Ні!", "Anna", auto_stress=False)


# --- long text -----------------------------------------------------------------------------

def test_utterances_are_joined_as_they_are(model):
    wave, spoken = speak(model, "Так. Ні, не так!\n:) Ха-ха", "Borys", peak=None, auto_stress=False, style="happy")
    assert [" ".join(u.symbols) for u in spoken] == ["<bos> t ɑ k . <eos>",
                                                     "<bos> nʲ i , n ɛ <sp> t ɑ k ! : ) x ɑ <sp> x ɑ . <eos>"]
    parts = [synthesize(model, u, "Borys", style="happy")[0] for u in spoken]
    assert np.array_equal(wave, np.concatenate(parts))


def test_peak_is_limited_by_default(model):
    raw, _ = speak(model, "Так. Ні!", "Anna", peak=None, auto_stress=False)
    quiet, _ = speak(model, "Так. Ні!", "Anna", peak=float(np.abs(raw).max()) / 2, auto_stress=False)
    assert np.allclose(quiet, raw / 2, atol=1e-6)


@pytest.mark.parametrize("text", [":) !!!", "...", " "])
def test_nothing_to_read(model, text):
    with pytest.raises(UnreadableText):
        speak(model, text, "Anna", auto_stress=False)


@pytest.mark.parametrize("limits, expected", [
    (dict(frame_limit=64), [LONG + "."]),
    (dict(frame_limit=40), ["один два три чотири,", "п'ять шість сім вісім."]),
    (dict(frame_limit=20), ["один два", "три чотири,", "п'ять шість", "сім вісім."]),
    (dict(symbol_limit=42), ["один два три чотири,", "п'ять шість сім вісім."]),     # 30 symbols at most
])
def test_long_pieces_are_cut(limits, expected):
    wave, spoken = speak(steady(**limits), LONG, "Anna", auto_stress=False)
    assert [u.symbols for u in spoken] == [phonemes(piece).symbols for piece in expected]
    sounds = sum(n in SOUNDING_IDS for u in spoken for n in u.ids)
    assert sounds == 32 and len(wave) == (2 * sounds - len(expected)) * 8


def test_a_word_that_cannot_be_cut():
    with pytest.raises(ValueError, match="single word"):
        speak(steady(frame_limit=6), LONG, "Anna", auto_stress=False)


# --- command line ------------------------------------------------------------------------------

@pytest.fixture()
def checkpoint(model, tmp_path, monkeypatch):
    monkeypatch.setenv(AUTO_STRESS_VARIABLE, "1")       # restored after the test, whatever the command sets
    write_container(tmp_path / "model.pt", model, step=7)
    return str(tmp_path / "model.pt")


def test_speak_command(checkpoint, tmp_path, capsys):
    soundfile = pytest.importorskip("soundfile")
    output = tmp_path / "new" / "folder" / "out.wav"
    status = cli.main(["speak", "--checkpoint", checkpoint, "--text", "Так. Ні, не так!", "--output", str(output),
                       "--no-auto-stress", "--voice", "Borys", "--style", "happy", "--speed", "0.9",
                       "--style-strength", "1.5", "--pitch-offset", "0.1", "--pitch-span", "1.2", "--frontend", "uk"])
    lines = capsys.readouterr().out.splitlines()
    assert status == 0 and lines[:2] == ["<bos> t ɑ k . <eos>", "<bos> nʲ i , n ɛ <sp> t ɑ k ! <eos>"]
    assert re.fullmatch(r"\d+\.\d\d s, 2 utterances, peak \d\.\d{4}", lines[2])
    audio, rate = soundfile.read(str(output), dtype="float32")
    info = soundfile.info(str(output))
    assert (rate, info.channels, info.subtype) == (24000, 1, "FLOAT")
    expected, _ = speak(load_checkpoint(checkpoint), "Так. Ні, не так!", "Borys", auto_stress=False, style="happy",
                        speed=0.9, style_strength=1.5, pitch_shift=0.1, pitch_range=1.2)
    assert np.array_equal(audio, expected)


def test_speak_command_scales_loud_audio(tmp_path, capsys, monkeypatch):
    soundfile = pytest.importorskip("soundfile")
    monkeypatch.setenv(AUTO_STRESS_VARIABLE, "0")
    loud = build()
    with torch.no_grad():
        loud.wave_stage.bin_projection.bias[:17] += 4.0
    write_container(tmp_path / "loud.pt", loud)
    (tmp_path / "text.txt").write_text("Так", encoding="utf-8")
    status = cli.main(["speak", "--checkpoint", str(tmp_path / "loud.pt"), "--text-file", str(tmp_path / "text.txt"),
                       "--output", str(tmp_path / "out.wav")])
    summary = capsys.readouterr().out.splitlines()[-1]
    assert status == 0 and re.fullmatch(r"\d+\.\d\d s, 1 utterance, peak \d+\.\d{4}, scaled down to 0\.99", summary)
    assert np.abs(soundfile.read(str(tmp_path / "out.wav"), dtype="float32")[0]).max() == pytest.approx(0.99)


def test_speak_command_failures(checkpoint, tmp_path, capsys):
    common = ["speak", "--checkpoint", checkpoint, "--output", str(tmp_path / "out.wav")]
    assert cli.main(common + ["--text", "так", "--list-voices"]) == 0
    assert capsys.readouterr().out == "Anna Borys\n"
    assert cli.main(common + ["--text", ":) ?!"]) == 1
    assert "Ukrainian" in capsys.readouterr().err
    for arguments in (["--text", "так", "--voice", "Nobody"], [], ["--text", "a", "--text-file", "b"]):
        with pytest.raises(SystemExit) as stop:
            cli.main(common + arguments)
        assert stop.value.code == 2
    assert "Anna, Borys" in capsys.readouterr().err
    with pytest.raises(ValueError):
        cli.main(common + ["--text", "так", "--frontend", "en"])
    with pytest.raises(ValueError):
        cli.main(common + ["--text", "так", "--no-auto-stress", "--style", "gloomy"])
    assert not (tmp_path / "out.wav").exists()


def test_subset_voices_command(checkpoint, tmp_path, capsys):
    result = tmp_path / "one.pt"
    assert cli.main(["subset-voices", checkpoint, str(result), "--voices", "Borys"]) == 0
    assert load_checkpoint(result).config.voice_names == ("Borys",)
    with pytest.raises(ValueError):
        cli.main(["subset-voices", checkpoint, str(result), "--voices", "Nobody"])


# --- speed tags -----------------------------------------------------------------------------

def test_reading_speed_tags():
    assert read_speed_tags("без тегів") == ("без тегів", [])
    text, changes = read_speed_tags("так, [speed=0.5]дуже повільно[/speed] і [SPEED=2]швидко. Ще[/speed] раз")
    assert text == "так, дуже повільно і швидко. Ще раз"
    assert changes == [(4, 0.5), (16, 1.0), (17, 2.0), (26, 1.0)]          # non-space characters in front of each change
    assert read_speed_tags("[speed=0.5]а [speed=2]б[/speed] в[/speed] г")[1] == [(0, 0.5), (1, 2.0), (2, 0.5), (3, 1.0)]
    assert read_speed_tags("[speed=2]до кінця")[1] == [(0, 2.0)]
    assert read_speed_tags("[speed] [speed=] [швидко]")[0] == "[speed] [speed=] [швидко]"       # not tags: left as text
    for wrong in ("слово [/speed]", "[speed=9]слово[/speed]", "[speed=0.1]слово"):
        with pytest.raises(ValueError):
            read_speed_tags(wrong)


def test_speed_tags_change_only_the_words_inside():
    model = steady()
    frames = lambda spoken: [int(n) for n in synthesize(model, spoken, "Anna")[1].frame_counts[0]]      # noqa: E731
    even, _ = speak(model, "один два три чотири", "Anna", auto_stress=False)
    assert np.array_equal(speak(model, "[speed=1]один два[/speed] три чотири", "Anna", auto_stress=False)[0], even)
    words = phonemes("один два три чотири.")                                  # speak closes the text with a full stop
    assert frames(words).count(2) == 16 and sum(frames(words)) == 32          # two frames a sound, no pauses
    slow, spoken = speak(model, "один [speed=0.5]два три[/speed] чотири", "Anna", auto_stress=False)
    assert spoken[0].ids == words.ids and spoken[0].marks == []
    # "два" and "три" have six sounds: each gets four frames instead of two.
    assert len(slow) - len(even) == 6 * 2 * model.config.frame_shift_samples
    faster, _ = speak(model, "один [speed=0.5]два три[/speed] чотири", "Anna", auto_stress=False, speed=2.0)
    assert len(faster) < len(even)                                           # the tag multiplies the speed of the call
    # A tag stays in force across the end of a sentence.
    two, _ = speak(model, "Один [speed=0.5]два. Три[/speed] чотири.", "Anna", auto_stress=False)
    plain_two, _ = speak(model, "Один два. Три чотири.", "Anna", auto_stress=False)
    assert len(two) - len(plain_two) == 6 * 2 * model.config.frame_shift_samples
    with pytest.raises(ValueError):
        speak(model, "один [/speed] два", "Anna", auto_stress=False)


def test_a_speed_for_every_symbol_of_an_utterance(model):
    spoken = phonemes("так, так")
    wave, diagnostics = synthesize(model, spoken, "Anna", speed=[1.0] * len(spoken))
    assert np.array_equal(wave, synthesize(model, spoken, "Anna")[0])
    with pytest.raises(ValueError, match="speeds for"):
        synthesize(model, spoken, "Anna", speed=[1.0, 2.0])

