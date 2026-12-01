import math

import numpy as np
import pytest
import torch

from conftest import SMALL, batch, build, ids_of
from liltts.config import Config
from liltts.network import (Network, TooManyFrames, choose_focus_words, conditioning, frame_counts, rotate,
                           rotation_table, scale_pitch_range)

PRODUCTION = dict(waveform_method="neural", voice_names=["Siren", "Boyd"], has_focus_word=True,
                  style_names=[f"style{i}" for i in range(12)], voiceless_style_names=["style8"])


def run(model, rows, voice=0, **controls):
    return model(*batch(rows, voice), **controls)


# --- configuration and tensors ---------------------------------------------------------

def test_production_tensors():
    state = Network(Config(**PRODUCTION)).state_dict()
    assert len(state) == 305 and sum(t.numel() for t in state.values()) == 14_002_604
    shapes = {name: tuple(tensor.shape) for name, tensor in state.items()}
    assert shapes["text_stage.symbol_table.weight"] == (116, 192)
    assert shapes["text_stage.stress_table.weight"] == (3, 192)
    assert shapes["text_stage.style_table.weight"] == (13, 192)
    assert shapes["text_stage.transformer.layers.3.attention.joint_projection.weight"] == (576, 192)
    assert shapes["prosody_stage.transformer.layers.1.time_conv.weight"] == (192, 1, 7)
    assert shapes["acoustic_stage.transformer.layers.4.feed_in.weight"] == (640, 192)
    assert shapes["acoustic_stage.transformer.output_norm.bias"] == (192,)
    assert shapes["focus_stage.mark_table.weight"] == (2, 192)
    assert shapes["focus_stage.scorer_output.weight"] == (1, 128)
    assert shapes["timing_stage.first_conv.weight"] == (128, 192, 3)
    assert shapes["timing_stage.readout.weight"] == (2, 128)
    assert shapes["frame_stage.position_projection.weight"] == (192, 3)
    assert shapes["frame_stage.voice_table.weight"] == (2, 192)
    assert shapes["prosody_stage.readout.weight"] == (3, 192)
    assert shapes["acoustic_stage.condition_projection.weight"] == (192, 3)
    assert shapes["mel_stage.input_projection.weight"] == (256, 195)
    assert shapes["mel_stage.layers.3.feed_out.weight"] == (256, 768)
    assert shapes["mel_stage.band_projection.weight"] == (100, 256)
    assert shapes["wave_stage.input_conv.weight"] == (384, 100, 7)
    assert shapes["wave_stage.layers.7.branch_gain"] == (384,)
    assert shapes["wave_stage.layers.0.post_conv_norm.weight"] == (384,)
    assert shapes["wave_stage.bin_projection.weight"] == (1026, 384)
    assert not any("window" in name or "kernel" in name for name in shapes)


def test_optional_parts_have_no_tensors():
    names = set(build(style_names=[], voiceless_style_names=[], has_focus_word=False).state_dict())
    assert not any("style_table" in name or name.startswith("focus_stage") for name in names)
    assert len(set(build().state_dict()) - names) == 2 + 5


@pytest.mark.parametrize("change", [
    dict(symbol_count=100), dict(model_width=18), dict(attention_heads=16), dict(voice_names=[]),
    dict(voice_names=["a", "a"]), dict(style_names=["x", "x"], voiceless_style_names=[]),
    dict(style_names=["", "y"], voiceless_style_names=[]), dict(voiceless_style_names=["absent"]),
    dict(text_blocks=0), dict(wave_stage_blocks=0), dict(block_conv_taps=4), dict(waveform_method="other"),
    dict(wave_fft_size=64), dict(mel_band_count=0), dict(mel_detail_frames=2), dict(voice_names="Anna"),
])
def test_invalid_configurations(change):
    with pytest.raises(ValueError):
        Config(**{**SMALL, **change})


def test_configuration_keys():
    with pytest.raises(ValueError, match="unknown"):
        Config.from_dict({**SMALL, "surprise": 1})
    with pytest.raises(ValueError):                    # no waveform method means the source-filter one, whose
        Config.from_dict({key: value for key, value in SMALL.items() if key != "waveform_method"})    # sizes must fit
    plain = Config.from_dict({**SMALL, "style_names": [], "voiceless_style_names": [], "has_focus_word": False,
                              "source_filter_noise_order": 7, "dropout_rate": 0.5})
    stored = plain.to_dict()
    assert not {"style_names", "voiceless_style_names", "has_focus_word", "mel_detail_frames"} & set(stored)
    assert stored["voice_names"] == ["Anna", "Borys"] and stored["source_filter_noise_order"] == 7
    assert Config.from_dict(stored) == plain
    assert Config.from_dict({**SMALL, "voice_names": ("Anna", "Borys")}) == Config(**SMALL)


# --- input validation ----------------------------------------------------------------------

@pytest.mark.parametrize("controls", [
    dict(speed=0.2), dict(speed=4.5), dict(speed=float("nan")), dict(style_strength=-0.1), dict(style_strength=4.1),
    dict(pitch_shift=float("inf")), dict(pitch_range=-0.1), dict(pitch_range=3.5), dict(pitch_range=float("nan")),
    dict(style=torch.tensor([4, 0, 0])), dict(style=torch.tensor([-1, 0, 0])), dict(style=torch.tensor([1])),
    dict(focus=torch.zeros(3, 2, dtype=torch.long)),
])
def test_invalid_controls(model, rows, controls):
    with pytest.raises(ValueError):
        run(model, rows, **controls)


def test_invalid_shapes(model, rows):
    ids, stress, lengths, voice = batch(rows)
    for arguments in [(ids[0], stress[0], lengths, voice), (ids, stress[:, :-1], lengths, voice),
                      (ids, stress, lengths[:2], voice), (ids, stress, lengths, voice[:1]),
                      (ids, stress, torch.tensor([0, 5, 5]), voice), (ids, stress, lengths + 1, voice)]:
        with pytest.raises(ValueError):
            model(*arguments)
    with pytest.raises(ValueError, match="limit"):
        run(build(symbol_limit=10), rows)


def test_models_without_optional_parts(rows):
    bare = build(style_names=[], voiceless_style_names=[], has_focus_word=False)
    wave, _, diagnostics = run(bare, rows)
    assert torch.equal(run(bare, rows, style=torch.zeros(3, dtype=torch.long))[0], wave)    # id 0 is always valid
    assert not diagnostics.focus_marks.any()
    with pytest.raises(ValueError):
        run(bare, rows, style=torch.tensor([1, 0, 0]))
    with pytest.raises(ValueError):
        run(bare, rows, focus=torch.zeros_like(batch(rows)[0]))


# --- behaviour of the stages -----------------------------------------------------------------

def test_outputs_and_frame_counts(model, rows):
    ids, _, lengths, _ = batch(rows)
    wave, samples, diagnostics = run(model, rows)
    counts, totals = diagnostics.frame_counts, diagnostics.frame_counts.sum(1)
    assert wave.dtype == torch.float32 and wave.shape == (3, int(samples.max()))
    assert torch.equal(samples, (totals - 1) * model.config.frame_shift_samples)
    assert all(not wave[row, int(samples[row]):].any() for row in range(3))
    real = torch.arange(ids.shape[1])[None] < lengths[:, None]
    assert not counts[~real].any()
    assert (counts[real & model.sounding[ids]] >= 1).all()
    assert torch.equal(diagnostics.frame_mask.sum(1), totals)
    assert diagnostics.prosody.shape == (3, int(totals.max()), 3)
    assert not diagnostics.prosody[~diagnostics.frame_mask].any()


def test_frame_count_arithmetic():
    timing = torch.tensor([[[-3.0, -1.0], [math.log(3.5), -1.0], [math.log(3.5), 1.0], [9.0, 1.0], [0.0, -1.0],
                            [math.log(4.5), -1.0], [1.0, 5.0]]])
    sounding = torch.tensor([[True, True, False, True, False, True, True]])
    mask = torch.tensor([[True] * 6 + [False]])
    #  at least 1 | 2.5 rounds to even | pause present | capped at 400 | pause absent | 3.5 rounds to even | padding
    assert frame_counts(timing, sounding, 1.0, mask).tolist() == [[1, 2, 2, 400, 0, 4, 0]]
    assert frame_counts(timing, sounding, 0.25, mask).tolist() == [[1, 10, 10, 1600, 0, 14, 0]]
    assert frame_counts(timing, sounding, 4.0, mask).tolist() == [[1, 1, 1, 100, 0, 1, 0]]
    assert frame_counts(timing, sounding, torch.tensor([1.0]), exact=False).tolist() == [[1, 2, 2, 400, 0, 4, 2]]


def test_a_speed_for_every_symbol(model, rows):
    ids, _, lengths, _ = batch(rows)
    plain = run(model, rows)[2].frame_counts
    assert torch.equal(run(model, rows, speed=torch.full(ids.shape, 1.0))[2].frame_counts, plain)
    assert torch.equal(run(model, rows, speed=torch.full(ids.shape, 0.5))[2].frame_counts,
                       run(model, rows, speed=0.5)[2].frame_counts)
    speeds = torch.ones(ids.shape)
    speeds[:, 2:5] = 0.5            # three symbols at half speed, the rest as they were
    counts = run(model, rows, speed=speeds)[2].frame_counts
    assert torch.equal(counts[:, :2], plain[:, :2]) and torch.equal(counts[:, 5:], plain[:, 5:])
    assert torch.equal(counts[:, 2:5], run(model, rows, speed=0.5)[2].frame_counts[:, 2:5])
    for wrong in (torch.ones(ids.shape[0]), torch.full(ids.shape, 0.2), torch.full(ids.shape, float("nan"))):
        with pytest.raises(ValueError, match="speed per symbol"):
            run(model, rows, speed=wrong)


def test_a_row_does_not_depend_on_its_batch(model, rows):
    together, samples, diagnostics = run(model, rows, style=torch.tensor([1, 2, 0]), speed=0.8, pitch_range=1.4)
    for row, style in enumerate([1, 2, 0]):
        alone, count, single = run(model, [rows[row]], style=torch.tensor([style]), speed=0.8, pitch_range=1.4)
        assert int(count) == int(samples[row])
        assert torch.equal(single.frame_counts[0], diagnostics.frame_counts[row, :len(rows[row])])
        assert torch.equal(single.focus_marks[0], diagnostics.focus_marks[row, :len(rows[row])])
        assert torch.allclose(alone[0], together[row, :int(count)], atol=1e-4)


def test_padding_content_is_ignored(model, rows):
    ids, stress, lengths, voice = batch(rows)
    noisy = ids.clone()
    noisy[1, int(lengths[1]):] = 50
    assert torch.equal(model(noisy, stress, lengths, voice)[0], model(ids, stress, lengths, voice)[0])


def test_style_zero_is_no_style(model, rows):
    plain = run(model, rows)[0]
    assert torch.equal(run(model, rows, style=torch.zeros(3, dtype=torch.long), style_strength=2.0)[0], plain)
    styled = run(model, rows, style=torch.tensor([1, 1, 1]))[0]
    assert styled.shape != plain.shape or not torch.allclose(styled, plain)
    assert torch.equal(run(model, rows, style=torch.tensor([1, 1, 1]), style_strength=0.0)[0], plain)


def test_vowels_are_voiced_except_in_voiceless_styles(rows):
    model = build()
    with torch.no_grad():
        model.prosody_stage.readout.bias[1] = -5.0       # make the model predict "unvoiced" everywhere
    ids = batch(rows)[0]
    whisper = torch.full((3,), model.config.style_names.index("whispers") + 1)

    def logits(**controls):
        _, _, diagnostics = run(model, rows, **controls)
        ends = diagnostics.frame_counts.cumsum(1)
        frames = torch.arange(diagnostics.frame_mask.shape[1]).expand(3, -1).contiguous()
        source = torch.searchsorted(ends, frames, right=True).clamp(max=ids.shape[1] - 1)
        return diagnostics.prosody[..., 1], model.vowel[ids].gather(1, source) & diagnostics.frame_mask

    voicing, on_vowel = logits()
    assert on_vowel.any() and (voicing[on_vowel] == 2.0).all() and (voicing[~on_vowel] <= 0).all()
    assert (logits(voiced_vowels=False)[0] <= 0).all()
    # The exemption looks at the style id alone, so strength 0 gives "no style" without the rule.
    whispered, _ = logits(style=whisper, style_strength=0.0)
    assert torch.equal(whispered, logits(voiced_vowels=False)[0])
    styled, styled_vowel = logits(style=torch.ones(3, dtype=torch.long))
    assert (styled[styled_vowel] == 2.0).all()


def test_pitch_range(model, rows):
    _, _, natural = run(model, rows)
    _, _, flat = run(model, rows, pitch_range=0.0)
    _, _, wide = run(model, rows, pitch_range=2.0)
    for row in range(3):
        real = natural.frame_mask[row]
        pitch, voiced = natural.prosody[row, real, 0], natural.prosody[row, real, 1] > 0
        mean = pitch[voiced].mean() if voiced.any() else torch.tensor(0.0)
        assert torch.allclose(flat.prosody[row, real, 0], mean.expand(int(real.sum())), atol=1e-5)
        assert torch.allclose(wide.prosody[row, real, 0], mean + 2 * (pitch - mean), atol=1e-5)
    assert torch.equal(wide.prosody[..., 1:], natural.prosody[..., 1:])
    assert not wide.prosody[~wide.frame_mask].any()
    # The same function at 1.0 (what the exported graph computes) changes nothing but rounding.
    assert torch.allclose(scale_pitch_range(natural.prosody, 1.0, natural.frame_mask), natural.prosody, atol=1e-6)


def test_pitch_shift_reaches_only_the_mel_stage(model, rows):
    wave, samples, plain = run(model, rows)
    shifted_wave, shifted_samples, shifted = run(model, rows, pitch_shift=0.3)
    assert torch.equal(samples, shifted_samples) and torch.equal(plain.prosody, shifted.prosody)
    assert not torch.allclose(wave, shifted_wave)
    prosody = torch.tensor([[[1.4, 0.5, 5.0], [-3.0, -0.5, -6.0], [0.0, 0.0, 0.0]]])
    acoustic, mel = conditioning(prosody, 0.5)
    assert torch.allclose(acoustic, torch.tensor([[[1.4, 1.0, 3.0], [-2.0, 0.0, -4.5], [0.0, 0.0, 0.0]]]))
    assert torch.allclose(mel, torch.tensor([[[1.5, 1.0, 3.0], [-2.0, 0.0, -4.5], [0.5, 0.0, 0.0]]]))


def test_seed_changes_nothing(model, rows):
    assert torch.equal(run(model, rows, seed=1)[0], run(model, rows, seed=99)[0])


def test_frame_limit(rows):
    with pytest.raises(TooManyFrames):
        run(build(frame_limit=5), rows)
    assert issubclass(TooManyFrames, ValueError)


# --- focus ------------------------------------------------------------------------------------

def focus_of(symbols, scores):
    ids = torch.tensor([ids_of(symbols)])
    model = build()
    marks = choose_focus_words(torch.tensor([scores], dtype=torch.float32), model.sounding[ids], model.closing[ids],
                               torch.tensor([ids.shape[1]]))
    return marks[0].tolist()


def test_focus_word_choice():
    #                  <bos> t  ɑ  <sp> t  ɑ   k  ,  t  .  ɑ  !  <eos>
    assert focus_of("<bos> t ɑ <sp> t ɑ k , t . ɑ ! <eos>", [9, 1, 2, 9, 3, 3, 3, 9, 2, 9, 7, 9, 9]) == \
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]        # the mean decides; a one-word sentence has no mark
    assert focus_of("<bos> t ɑ <sp> t ɑ <sp> t <eos>", [0, 2, 2, 0, 1, 3, 0, 2, 0]) == [0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert focus_of("<bos> . ! t <sp> ɑ … ? t <sp> t <sp> ɑ", [0, 0, 0, 1, 0, 2, 0, 0, 1, 0, 5, 0, 1]) == \
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]        # closing marks without words open nothing
    assert focus_of("<bos> t <unk> <sp> ɑ <eos>", [0, 1, 5, 0, 2, 0]) == [0, 1, 1, 0, 0, 0]


def test_focus_marks_from_the_caller(model, rows):
    ids = batch(rows)[0]
    _, _, chosen = run(model, rows)
    assert chosen.focus_marks[0].any() and not chosen.focus_marks[1].any()      # "так." is a single word
    given = torch.zeros_like(ids)
    given[0, 1:6] = 1
    wave, _, diagnostics = run(model, rows, focus=given)
    assert torch.equal(diagnostics.focus_marks, given)
    assert torch.equal(run(model, rows, focus=chosen.focus_marks)[0], run(model, rows)[0])


# --- transformer and wave stage -------------------------------------------------------------

def test_rotation_table():
    cos, sin = rotation_table(5, 48, "cpu")
    position, j = 3, 7
    angle = position / 10000 ** (2 * j / 48)
    assert cos.shape == sin.shape == (5, 24)
    assert math.isclose(cos[position, j], math.cos(angle), abs_tol=1e-6)
    assert math.isclose(sin[position, j], math.sin(angle), abs_tol=1e-6)
    u = torch.randn(5, 48)
    turned = rotate(u, cos, sin)
    assert torch.allclose(turned[position, 2 * j], u[position, 2 * j] * cos[position, j]
                          - u[position, 2 * j + 1] * sin[position, j])
    assert torch.allclose(turned[position, 2 * j + 1], u[position, 2 * j] * sin[position, j]
                          + u[position, 2 * j + 1] * cos[position, j])
    assert torch.equal(turned[0], u[0])


def test_attention_sees_relative_positions_only(model):
    """With rotated queries and keys, shifting a sequence inside its padding moves the result with it."""
    transformer = model.text_stage.transformer
    x = torch.randn(1, 6, 16)
    padded = torch.cat((x, torch.zeros(1, 3, 16)), dim=1)
    mask = torch.arange(9)[None] < 6
    with torch.no_grad():
        alone, inside = transformer(x), transformer(padded, mask)
    assert torch.allclose(inside[:, :6], alone, atol=1e-5) and not inside[:, 6:].any()


def test_inverse_stft_matches_the_definition(model):
    stage, (size, shift) = model.wave_stage, (model.config.wave_fft_size, model.config.frame_shift_samples)
    mel = torch.randn(7, model.config.mel_band_count)
    with torch.no_grad():
        magnitude, phase = stage(mel[None])
        wave = stage.render(mel).numpy()
    assert float(magnitude.max()) <= 100.0 and magnitude.shape == phase.shape == (1, 7, size // 2 + 1)
    spectrum = (magnitude * torch.exp(1j * phase))[0].numpy().astype(np.complex128)
    window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(size) / size))
    total = np.zeros((7 - 1) * shift + size)
    envelope = np.zeros_like(total)
    for t in range(7):
        total[t * shift:t * shift + size] += np.fft.irfft(spectrum[t], size) * window
        envelope[t * shift:t * shift + size] += window ** 2
    kept = slice(size // 2, size // 2 + (7 - 1) * shift)
    expected = total[kept] / envelope[kept]
    assert wave.shape == expected.shape and np.allclose(wave, expected, atol=1e-4)
    assert stage.render(mel[:1]).shape == (0,)


def test_batched_wave_pass(model):
    """The pass a trainer of the wave stage makes: every row as ``render`` gives it, a kept stretch
    with the frames around it as context, and gradients to the frames and to the stage."""
    stage = model.wave_stage
    torch.manual_seed(3)
    mel = torch.randn(3, 12, model.config.mel_band_count)
    waves = stage.waveforms(mel)
    assert waves.shape == (3, 11 * model.config.frame_shift_samples)
    for row in range(3):
        assert torch.allclose(waves[row], stage.render(mel[row]), atol=1e-6)

    kept = stage.waveforms(mel, slice(4, 9))
    magnitude, phase = stage(mel)
    spectrum = torch.polar(magnitude[:, 4:9], phase[:, 4:9]).transpose(1, 2)
    by_hand = torch.istft(spectrum, stage.fft_size, hop_length=stage.shift, window=stage.window, center=True)
    assert kept.shape == (3, 4 * model.config.frame_shift_samples) and torch.allclose(kept, by_hand, atol=1e-6)
    assert not torch.allclose(kept, stage.waveforms(mel[:, 4:9]), atol=1e-3)      # the context is heard

    mel.requires_grad_(True)
    stage.waveforms(mel, slice(4, 9)).square().sum().backward()
    assert mel.grad[:, :4].abs().sum() > 0 and mel.grad[:, 9:].abs().sum() > 0
    assert all(tensor.grad is not None and tensor.grad.abs().sum() > 0 for tensor in stage.parameters())
    stage.zero_grad()
