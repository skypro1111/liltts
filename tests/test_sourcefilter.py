import math

import numpy as np
import pytest
import torch

from trainkit import small_config
from liltts.checkpoint import load_checkpoint, write_container
from liltts.config import Config
from liltts.critics import (PERIODS, Critics, NormalisedConv, adversarial_loss, critic_loss,
                           feature_matching_loss)
from liltts.export import SingleUtterance, SourceFilterGraph, export_onnx, input_names, metadata
from liltts.network import Network, seeded_noise
from liltts.sourcefilter import SourceFilterStage, cepstral_weights, pulse_train, response, shape_signal
from liltts.spectral import frames_inside, log_mel, magnitude, mel_matrix, spectral_distances, spectrum_distance

RATE, SHIFT = 24000, 256


def stage_with_weights(seed=0, **changes):
    torch.manual_seed(seed)
    stage = SourceFilterStage(small_config(**changes))
    with torch.no_grad():
        stage.harmonic_readout.weight.normal_(0.0, 0.1)
        stage.noise_readout.weight.normal_(0.0, 0.1)
    return stage


# --- the pulse train ---------------------------------------------------------------------------

@pytest.mark.parametrize("hz", [110.0, 220.0])
def test_constant_pitch_has_unit_power_and_a_flat_band_limited_spectrum(hz):
    frames = 400
    signal = pulse_train(torch.full((1, frames), hz), torch.tensor([frames]), SHIFT, RATE, 0.47)
    assert signal.dtype == torch.float64 and signal.shape == (1, frames * SHIFT)
    assert abs(float(signal.pow(2).mean()) - 1.0) < 0.02

    cycles = round(hz * 2)      # two seconds hold a whole number of periods
    spectrum = torch.fft.rfft(signal[0, :2 * RATE]).abs() / RATE
    harmonics = spectrum[cycles::cycles]
    count = math.floor(0.47 * RATE / hz)
    amplitude = math.sqrt(2.0 / (0.47 * RATE / hz))
    assert torch.allclose(harmonics[:count - 1], torch.full((count - 1,), amplitude, dtype=torch.float64), rtol=0.02)
    assert float(spectrum[int(0.48 * RATE * 2):].max()) < 1e-6          # nothing above the limit


def test_glide_start_phase_and_held_pitch():
    frames = 120
    glide = torch.linspace(math.log(90.0), math.log(300.0), frames).exp().unsqueeze(0)
    signal = pulse_train(glide, torch.tensor([frames]), SHIFT, RATE, 0.47)
    assert bool(torch.isfinite(signal).all()) and float(signal.abs().max()) < 40.0
    shifted = pulse_train(glide, torch.tensor([frames]), SHIFT, RATE, 0.47, phase=torch.tensor([1.0]))
    assert float((shifted - signal).abs().max()) > 0.1
    # A phase of a whole turn, of either sign, changes nothing beyond rounding.
    turned = pulse_train(glide, torch.tensor([frames]), SHIFT, RATE, 0.47, phase=torch.tensor([-2.0 * math.pi]))
    assert float((turned - signal).abs().max()) < 1e-3

    # The first sample already has the phase of one step, and the log of the pitch is interpolated.
    two = pulse_train(torch.tensor([[100.0, 200.0]]), torch.tensor([2]), 4, RATE, 0.47)
    steps = [100.0, 100.0 * 2 ** 0.25, 100.0 * 2 ** 0.5, 100.0 * 2 ** 0.75, 200.0, 200.0, 200.0, 200.0]
    theta = 2.0 * math.pi * np.cumsum(np.array(steps) / RATE)
    q = 0.47 * RATE / np.array(steps)
    whole = np.floor(q)
    expected = (sum(np.cos(m * theta) * (m <= whole) for m in range(1, 113))
                + (q - whole) * np.cos((whole + 1) * theta)) * np.sqrt(2.0 / q)
    assert np.allclose(two[0].numpy(), expected, atol=1e-9)

    # Padding frames repeat the row's last real pitch, whatever they hold; values below 1 Hz count as 1 Hz.
    padded = pulse_train(torch.tensor([[100.0, 200.0, 555.0, 0.0]]), torch.tensor([2]), 4, RATE, 0.47)
    assert torch.equal(padded[0, :8], two[0]) and bool(torch.isfinite(padded).all())
    low = pulse_train(torch.tensor([[0.0, 0.5]]), torch.tensor([2]), 4, RATE, 0.47)
    assert torch.equal(low, pulse_train(torch.tensor([[1.0, 1.0]]), torch.tensor([2]), 4, RATE, 0.47))


# --- filters ---------------------------------------------------------------------------------------

def test_cepstral_weights_and_responses():
    assert cepstral_weights(3, 0).tolist() == pytest.approx([1.0, 0.8, 2 / 3])
    assert cepstral_weights(2, 1).tolist() == pytest.approx([0.8, 2 / 3])
    stage = SourceFilterStage(small_config())
    assert stage.causal_weights[0] == stage.noise_weights[0] == 2.0 and stage.causal_weights[4] == 0.5
    assert stage.anticausal_weights[0] == pytest.approx(0.8) and stage.anticausal_weights.shape == (4,)

    # A lone coefficient 0 is a gain; coefficient 1 is a cosine in the log-magnitude and a sine in the phase.
    cepstrum = torch.zeros(3, 16)
    cepstrum[0, 0], cepstrum[1, 1], cepstrum[2, 15] = 0.5, 0.25, 0.25
    gain, causal, anticausal = response(cepstrum)
    omega = 2.0 * math.pi * torch.arange(9) / 16
    assert torch.allclose(gain, torch.full((9,), math.exp(0.5), dtype=torch.complex64))
    assert torch.allclose(causal.abs(), torch.exp(0.25 * omega.cos())) and torch.allclose(
        causal.angle(), -0.25 * omega.sin(), atol=1e-6)
    assert torch.allclose(anticausal.abs(), causal.abs()) and torch.allclose(anticausal.angle(), 0.25 * omega.sin(),
                                                                             atol=1e-6)
    # The magnitude is bounded to exp(-14) ... exp(6).
    extreme = response(torch.tensor([[40.0] + [0.0] * 15, [-40.0] + [0.0] * 15]))
    assert torch.allclose(extreme.abs()[0], torch.full((9,), math.exp(6.0)))
    assert torch.allclose(extreme.abs()[1], torch.full((9,), math.exp(-14.0)))


def test_filtering_with_flat_responses_returns_the_signal():
    torch.manual_seed(0)
    signal = torch.randn(2, 20 * 64)
    for size in (128, 64):
        flat = torch.ones(2, 20 * 64 // (size // 4) + 3, size // 2 + 1, dtype=torch.complex64)
        window = torch.hann_window(size, periodic=True)
        assert float((shape_signal(signal, flat, size, window) - signal).abs().max()) < 1e-4
        with pytest.raises(ValueError, match="responses"):
            shape_signal(signal, flat[:, :-1], size, window)


def test_initial_stage_is_quiet_and_flat():
    stage = SourceFilterStage(small_config())
    assert not stage.harmonic_readout.weight.any() and not stage.noise_readout.weight.any()
    assert stage.harmonic_readout.bias.tolist() == [-1.5] + [0.0] * 15      # 10 causal, 4 anticausal, 2 gains
    assert stage.noise_readout.bias.tolist() == [-2.5] + [0.0] * 9          # 6 coefficients, 4 gains
    assert set(stage.state_dict()) == {"harmonic_readout.weight", "harmonic_readout.bias", "noise_readout.weight",
                                       "noise_readout.bias"}
    states, frames = torch.randn(1, 30, 16), torch.tensor([30])
    assert torch.allclose(stage.harmonic_responses(states, frames).abs(), torch.tensor(math.exp(-3.0)))
    assert torch.allclose(stage.noise_responses(states, frames).abs(), torch.tensor(math.exp(-5.0)))
    assert stage.harmonic_responses(states, frames).shape == (1, 2 * 30 + 3, 65)
    assert stage.noise_responses(states, frames).shape == (1, 4 * 30 + 3, 33)


def test_envelopes_are_interpolated_and_gains_are_not():
    stage = stage_with_weights()
    states = torch.randn(1, 3, 16)
    values = stage.harmonic_readout(states)[0]
    here, following, gain = stage._subframes(values.unsqueeze(0), torch.tensor([3]), 2)
    frames_here, frames_next = [0, 0, 1, 1, 2, 2, 2, 2, 2], [0, 1, 1, 2, 2, 2, 2, 2, 2]
    assert torch.equal(here[0], values[frames_here]) and torch.equal(following[0], values[frames_next])
    assert torch.equal(gain[0, :, 0], values[frames_here, [14, 15, 14, 15, 14, 15, 15, 15, 15]])
    # A shorter row inside the same padding stops at its own last frame and last gain.
    here, following, gain = stage._subframes(values.unsqueeze(0), torch.tensor([2]), 2)
    assert torch.equal(here[0], values[[0, 0, 1, 1, 1, 1, 1, 1, 1]])
    assert torch.equal(following[0], values[[0, 1, 1, 1, 1, 1, 1, 1, 1]])
    assert torch.equal(gain[0, :, 0], values[[0, 0, 1, 1, 1, 1, 1, 1, 1], [14, 15, 14, 15, 15, 15, 15, 15, 15]])


def test_stage_output_padding_and_gradient():
    stage = stage_with_weights()
    torch.manual_seed(1)
    states = torch.randn(2, 40, 16, requires_grad=True)
    f0 = 100.0 + 200.0 * torch.rand(2, 40)
    frames, noise = torch.tensor([40, 23]), torch.randn(2, 40 * 64)
    wave = stage(states, f0, frames, noise)
    assert wave.shape == (2, 40 * 64) and wave.dtype == torch.float32
    assert float(wave[0].detach().abs().max()) > 0.01 and not wave[1, 23 * 64:].any() and bool(wave[1, :23 * 64].any())

    # A row's audio does not depend on what the batch was padded with.
    alone = stage(states[1:, :23], f0[1:, :23], frames[1:], noise[1:, :23 * 64])
    assert float((alone - wave[1:, :23 * 64]).abs().max()) < 1e-6
    wave[1].pow(2).sum().backward()
    assert not states.grad[1, 23:].any() and bool(states.grad[1, :23].any()) and not states.grad[0].any()

    # Noise is drawn when none is given, a start phase changes the samples, and neither takes a gradient.
    drawn = stage(states, f0, frames)
    assert float((drawn - wave).abs().max()) > 1e-3 and not drawn[1, 23 * 64:].any()
    assert float((stage(states, f0, frames, noise, phase=torch.tensor([1.0, 2.0])) - wave).abs().max()) > 1e-3
    assert not stage(states, f0, torch.tensor([40, 0]), noise)[1].any()        # a row without frames is silent


# --- spectral distances --------------------------------------------------------------------------------

def test_mel_matrix():
    librosa = pytest.importorskip("librosa")
    weights = mel_matrix(RATE, 1024, 80)
    assert weights.shape == (80, 513) and weights.dtype == torch.float32
    reference = librosa.filters.mel(sr=RATE, n_fft=1024, n_mels=80)
    assert np.allclose(weights.numpy(), reference, rtol=1e-5, atol=1e-9)


def test_magnitude_and_frame_mask():
    signal = torch.sin(2 * math.pi * 3000.0 * torch.arange(4096) / RATE).unsqueeze(0)
    spectrum = magnitude(signal, 512, 128)
    assert spectrum.shape == (1, 257, 4096 // 128 + 1)
    # A full-scale sine at the centre of bin 64 has the magnitude of half the window's sum.
    assert int(spectrum[0, :, 8].argmax()) == 64 and float(spectrum[0, 64, 8]) == pytest.approx(128.0, rel=1e-4)
    assert float(magnitude(torch.zeros(1, 1000), 512, 128).max()) == pytest.approx(math.sqrt(1e-9))
    assert spectrum.requires_grad is False and magnitude(torch.zeros(1, 100), 2048, 512).shape == (1, 1025, 1)
    inside = frames_inside(torch.tensor([512, 513, 0]), 6, 128)
    assert inside.shape == (3, 1, 6) and inside[:, 0].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [0] * 6]


def test_distances_by_hand_and_properties():
    torch.manual_seed(0)
    # One resolution on small made-up magnitudes: [rows, bins, frames].
    ours = torch.tensor([[[1.0, 2.0, 9.0], [3.0, 4.0, 9.0]], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]])
    theirs = torch.tensor([[[2.0, 2.0, 7.0], [3.0, 1.0, 7.0]], [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]])
    inside = torch.tensor([[[1.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]])
    log_term = (math.log(2) + math.log(4) + 2 * math.log(2)) / (2 * 3)      # over the six real cells of the batch
    relative = (math.sqrt(1 + 9 + 1e-9) / math.sqrt(4 + 4 + 9 + 1) + math.sqrt(0.5 + 1e-9) / 1.0) / 2
    assert float(spectrum_distance(ours, theirs, inside)) == pytest.approx(log_term + relative, rel=1e-6)

    recording = 0.1 * torch.randn(2, 6000)
    generated = (recording + 0.05 * torch.randn(2, 6000)).requires_grad_()
    samples = torch.tensor([6000, 3072])
    by_resolution, mel = spectral_distances(generated, recording, samples, RATE)
    assert len(by_resolution) == 3 and all(float(value) > 0 for value in by_resolution) and float(mel) > 0
    # A signal against itself gives nearly nothing: about 2e-7, not 0.
    same, same_mel = spectral_distances(recording, recording, samples, RATE)
    assert all(0 < float(value) < 1e-6 for value in same) and float(same_mel) == 0.0
    # What lies beyond a row's end, and how far the batch is padded, does not matter.
    longer = torch.nn.functional.pad(generated, (0, 2048)), torch.nn.functional.pad(recording, (0, 2048))
    padded, padded_mel = spectral_distances(*longer, samples, RATE)
    assert torch.allclose(torch.stack(padded), torch.stack(by_resolution), rtol=1e-5) and torch.allclose(
        padded_mel, mel, rtol=1e-5)
    (sum(by_resolution) + mel).backward()
    assert bool(torch.isfinite(generated.grad).all()) and bool(generated.grad.any())

    # The mel distance, band by band, on one row.
    ours, theirs = (log_mel(magnitude(signal[:1], 1024, 256), RATE) for signal in (generated.detach(), recording))
    assert ours.shape == (1, 80, 6000 // 256 + 1)
    one, one_mel = spectral_distances(generated[:1], recording[:1], samples[:1], RATE)
    assert float(one_mel) == pytest.approx(float((ours - theirs).abs().mean()), rel=1e-5)


# --- critics ------------------------------------------------------------------------------------------------

def test_critics_tensors_and_shapes():
    torch.manual_seed(0)
    critics = Critics()
    names = [name for name, _ in critics.named_parameters()]
    assert len(names) == 129 and sum(tensor.numel() for tensor in critics.parameters()) == 2_675_312
    assert names[:3] == ["period_critics.0.convs.0.bias", "period_critics.0.convs.0.weight_gain",
                         "period_critics.0.convs.0.weight_direction"]
    assert names[12:15] == ["period_critics.0.score_conv.bias", "period_critics.0.score_conv.weight_gain",
                            "period_critics.0.score_conv.weight_direction"]
    assert names[75] == "spectrum_critics.0.convs.0.bias"
    assert names[-1] == "spectrum_critics.2.score_conv.weight_direction"
    shapes = {name: tuple(tensor.shape) for name, tensor in critics.named_parameters()}
    assert [shapes[f"period_critics.4.convs.{n}.weight_direction"] for n in range(4)] == [
        (32, 1, 5, 1), (96, 32, 5, 1), (192, 96, 5, 1), (384, 192, 5, 1)]
    assert shapes["period_critics.4.score_conv.weight_direction"] == (1, 384, 3, 1)
    assert shapes["period_critics.4.score_conv.weight_gain"] == (1, 1, 1, 1)
    assert [shapes[f"spectrum_critics.1.convs.{n}.weight_direction"] for n in range(5)] == [
        (32, 1, 3, 9)] + [(32, 32, 3, 9)] * 3 + [(32, 32, 3, 3)]
    assert shapes["spectrum_critics.1.score_conv.weight_direction"] == (1, 32, 3, 3)
    assert PERIODS == (2, 3, 5, 7, 11)

    scores, features = critics(0.1 * torch.randn(3, 8192))
    assert [tuple(score.shape) for score in scores] == [
        (3, 1, 51, 2), (3, 1, 34, 3), (3, 1, 21, 5), (3, 1, 15, 7), (3, 1, 10, 11), (3, 1, 65, 33), (3, 1, 33, 65),
        (3, 1, 17, 129)]
    assert [len(maps) for maps in features] == [4] * 5 + [5] * 3
    assert tuple(features[0][0].shape) == (3, 32, 1366, 2) and tuple(features[5][0].shape) == (3, 32, 65, 257)
    # Any excerpt length works, also one that is not a multiple of the period.
    assert tuple(critics(torch.randn(1, 1000))[0][2].shape) == (1, 1, 3, 5)


def test_normalised_convolution():
    torch.manual_seed(0)
    conv = NormalisedConv(3, 4, (5, 1), (3, 1))
    assert list(dict(conv.named_parameters())) == ["bias", "weight_gain", "weight_direction"]
    bound = 1 / math.sqrt(3 * 5)
    assert float(conv.weight_direction.abs().max()) <= bound and float(conv.bias.abs().max()) <= bound
    # At the start the gain is the length of the direction, so the kernel is the direction itself.
    assert torch.allclose(conv.weight_gain.flatten(), conv.weight_direction.flatten(1).norm(dim=1))
    x, kernel = torch.randn(2, 3, 20, 2), conv.weight_direction.detach().clone()
    plain = torch.nn.functional.conv2d(x, kernel, conv.bias, (3, 1), (2, 0))
    assert torch.allclose(conv(x), plain, atol=1e-6) and conv(x).shape == (2, 4, 7, 2)
    # Only the direction of the stored kernel matters, and the gain scales the kernel.
    with torch.no_grad():
        conv.weight_direction.mul_(7.0)
    assert torch.allclose(conv(x), plain, atol=1e-5)
    with torch.no_grad():
        conv.weight_gain.mul_(2.0)
        conv.bias.zero_()
    assert torch.allclose(conv(x), torch.nn.functional.conv2d(x, 2.0 * kernel, None, (3, 1), (2, 0)), atol=1e-5)
    period = Critics().period_critics[1]
    folded = period.arrange(torch.arange(7.0).unsqueeze(0))
    assert folded.tolist() == [[[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 0.0, 0.0]]]]


def test_critic_losses():
    real = [torch.tensor([[1.0, 3.0]]), torch.tensor([[0.0]])]
    fake = [torch.tensor([[0.5, -0.5]]), torch.tensor([[2.0]])]
    assert float(critic_loss(real, fake)) == pytest.approx(((0 + 4) / 2 + 0.25 + 1 + 4) / 2)
    assert float(adversarial_loss(fake)) == pytest.approx(((0.25 + 2.25) / 2 + 1) / 2)
    recorded = [[torch.tensor([1.0, 2.0])], [torch.tensor([0.0]), torch.tensor([[4.0, 4.0]])]]
    generated = [[torch.tensor([2.0, 2.0], requires_grad=True)], [torch.tensor([3.0]), torch.tensor([[4.0, 0.0]])]]
    assert float(feature_matching_loss(recorded, generated)) == pytest.approx((0.5 + 3.0 + 2.0) / 3)
    # Of the 35 feature maps of the real critics each counts the same; the recorded side is a constant.
    torch.manual_seed(0)
    critics = Critics()
    excerpts = (0.1 * torch.randn(2, 2048)).requires_grad_()
    target = (0.1 * torch.randn(2, 2048)).requires_grad_()
    _, wanted = critics(target)
    _, got = critics(excerpts)
    loss = feature_matching_loss(wanted, got)
    maps = [(a - b).abs().mean() for ours, theirs in zip(got, wanted) for a, b in zip(ours, theirs)]
    assert len(maps) == 35 and float(loss) == pytest.approx(float(sum(maps) / 35), rel=1e-6)
    loss.backward()
    assert target.grad is None and bool(excerpts.grad.any())


# --- the method at inference and in the exported graph -------------------------------------------------------

def source_filter_model(seed=0, **changes):
    torch.manual_seed(seed)
    model = Network(small_config(**changes))
    with torch.no_grad():
        model.timing_stage.readout.bias.copy_(torch.tensor([1.5, 0.0]))
        model.source_filter_stage.harmonic_readout.weight.normal_(0.0, 0.05)
        model.source_filter_stage.noise_readout.weight.normal_(0.0, 0.05)
        if model.has_styles:
            model.text_stage.style_table.weight[1:].normal_(0.0, 0.3)
        if model.has_focus:
            model.focus_stage.mark_table.weight[1:].normal_(0.0, 0.3)
    return model


def test_source_filter_configuration():
    config = small_config()
    assert config.source_filter and "waveform_method" not in config.to_dict()
    assert not {"mel_stage_width", "mel_stage_blocks", "mel_band_count", "wave_fft_size", "wave_stage_width",
                "wave_stage_blocks"} & set(config.to_dict())
    assert Config.from_dict(config.to_dict()) == config
    assert Config.from_dict({**config.to_dict(), "waveform_method": "source_filter", "wave_fft_size": 77}).source_filter
    for change in (dict(source_filter_harmonic_fft=256), dict(source_filter_noise_shift=24, source_filter_noise_fft=96),
                   dict(source_filter_causal_order=61), dict(source_filter_noise_order=32),
                   dict(training_mel_divisor=0.0), dict(energy_divisor=-1.0), dict(source_filter_band_limit=0.5),
                   dict(source_filter_band_limit=0.0), dict(mel_detail_frames=1)):
        with pytest.raises(ValueError):
            small_config(**change)
    names = set(Network(config).state_dict())
    assert {name for name in names if "source_filter" in name} == {
        f"source_filter_stage.{part}_readout.{kind}" for part in ("harmonic", "noise") for kind in ("weight", "bias")}
    assert not any(name.startswith(("mel_stage", "wave_stage")) for name in names)


def test_batched_synthesis_with_the_source_filter_method(rows, tmp_path):
    from conftest import batch

    model = source_filter_model()
    ids, stress, lengths, voice = batch(rows)
    style = torch.tensor([1, 2, 0])
    waveform, sample_counts, diagnostics = model(ids, stress, lengths, voice, style=style, seed=3)
    totals = diagnostics.frame_counts.sum(1)
    assert torch.equal(sample_counts, totals * 64) and waveform.shape == (3, int(sample_counts.max()))
    for row in range(3):        # every frame gives audio, and nothing follows a row's end
        assert bool(waveform[row, :int(sample_counts[row])].any()) and not waveform[row, int(sample_counts[row]):].any()
    again, _, _ = model(ids, stress, lengths, voice, style=style, seed=3)
    other, _, _ = model(ids, stress, lengths, voice, style=style, seed=4)
    assert torch.equal(again, waveform) and float((other - waveform).abs().max()) > 1e-4

    # A row alone, with the seed of its position, sounds as inside the batch (up to the rounding of
    # the stages before): its noise is its own stream.
    alone, count, _ = model(ids[1:2, :int(lengths[1])], stress[1:2, :int(lengths[1])], lengths[1:2], voice[1:2],
                            style=style[1:2], seed=4)
    assert float((alone[0] - waveform[1, :int(count[0])]).abs().max()) < 5e-4
    noise = seeded_noise(torch.tensor([5, 3]), 7)
    assert torch.equal(noise[0], torch.randn(5, generator=torch.Generator().manual_seed(7)))
    assert torch.equal(noise[1, :3], torch.randn(3, generator=torch.Generator().manual_seed(8)))
    assert noise[1, 3:].tolist() == [0, 0]

    # The pitch shift moves the pulse train only: frame counts and the prosody are untouched.
    shifted, _, shifted_diagnostics = model(ids, stress, lengths, voice, style=style, seed=3, pitch_shift=0.3)
    assert torch.equal(shifted_diagnostics.prosody, diagnostics.prosody)
    assert float((shifted - waveform).abs().max()) > 1e-4

    # The container round trip: strict loading of exactly the tensors of this method.
    path = tmp_path / "model.pt"
    write_container(path, model, step=12, annotation="a")
    stored = torch.load(path, weights_only=True)
    assert "waveform_method" not in stored["config"] and len(stored["model"]) == len(model.state_dict())
    loaded = load_checkpoint(path)
    assert loaded.step == 12 and torch.equal(loaded(ids, stress, lengths, voice, style=style, seed=3)[0], waveform)
    stored["model"]["mel_stage.band_projection.bias"] = torch.zeros(3)
    torch.save(stored, path)
    with pytest.raises(ValueError, match="do not fit"):
        load_checkpoint(path)


def test_graph_arithmetic_follows_the_batched_path(rows):
    model = source_filter_model()
    single = SingleUtterance(model, noise_input=True)
    for voice, row in enumerate(rows[:2]):
        ids = torch.tensor([row])
        controls = dict(speed=0.8, pitch_shift=0.1, pitch_range=1.3) if voice else dict()
        waveform, count, diagnostics = model(ids, torch.zeros_like(ids), torch.tensor([len(row)]),
                                             torch.tensor([voice]), style=torch.tensor([voice]), seed=1, **controls)
        scalars = [torch.tensor([controls.get(name, default)])
                   for name, default in (("speed", 1.0), ("pitch_shift", 0.0), ("pitch_range", 1.0))]
        with torch.no_grad():
            audio, counts = single(ids, torch.zeros_like(ids), torch.tensor([voice]), *scalars, torch.tensor([voice]),
                                   torch.ones(1), seeded_noise(count, 1))
        assert torch.equal(counts, diagnostics.frame_counts) and audio.shape == waveform.shape
        assert float(waveform.abs().max()) > 0.01 and float((audio - waveform).abs().max()) < 2e-3

    # The two pulse trains agree closely on a short curve; the float32 one drifts slowly with length.
    graph = SourceFilterGraph(model.source_filter_stage)
    f0 = (200.0 * torch.exp(0.3 * torch.randn(1, 50, generator=torch.Generator().manual_seed(0)))).clamp(50, 600)
    exact = pulse_train(f0, torch.tensor([50]), 64, RATE, 0.47).float()
    assert float((graph.pulses(f0) - exact).abs().max()) < 0.02


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("external", [True, False])
def test_onnx_graph_of_a_source_filter_model(rows, tmp_path, external):
    onnx, runtime = pytest.importorskip("onnx"), pytest.importorskip("onnxruntime")
    model = source_filter_model() if external else source_filter_model(style_names=[], voiceless_style_names=[],
                                                                      has_focus_word=False)
    path = tmp_path / "model.onnx"
    record = export_onnx(model, path, noise_input=external)
    assert record == metadata(model) and "noise" not in record["inputs"]       # the record never lists the noise

    graph = onnx.load(str(path)).graph
    names = [value.name for value in graph.input]
    assert names == list(input_names(model)) + (["noise"] if external else [])
    described = {value.name: [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
                 for value in list(graph.input) + list(graph.output)}
    assert described["audio"] == [1, "samples"] and described["durations"] == [1, "tokens"]
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    single = SingleUtterance(model, noise_input=external)
    for voice, row in enumerate(rows):          # lengths other than the traced one
        ids = torch.tensor([row])
        feed = {"tokens": ids, "stress": torch.zeros_like(ids), "voice": torch.tensor([voice % 2]),
                "speed": torch.tensor([1.0 + 0.2 * voice]), "pitch_shift": torch.tensor([0.1 * voice]),
                "pitch_range": torch.tensor([1.0 + 0.1 * voice])}
        if model.has_styles:
            feed.update(style=torch.tensor([voice]), style_strength=torch.tensor([1.2]),
                        style_weights=torch.zeros(1, len(model.config.style_names) + 1))
        if not external:
            audio, counts = session.run(None, {name: value.numpy() for name, value in feed.items()})
            again, _ = session.run(None, {name: value.numpy() for name, value in feed.items()})
            assert audio.shape == (1, int(counts.sum()) * 64) and np.isfinite(audio).all()
            assert np.abs(audio - again).max() > 0          # fresh noise on every run
            continue
        assert described["noise"] == [1, "noise_samples"]
        # More noise than the utterance needs: its beginning is used.
        feed["noise"] = torch.randn(1, 64 * 700 + 13 * voice, generator=torch.Generator().manual_seed(voice))
        with torch.no_grad():
            audio, counts = single(*feed.values())
        got_audio, got_counts = session.run(None, {name: value.numpy() for name, value in feed.items()})
        assert np.array_equal(got_counts, counts.numpy())
        assert got_audio.shape == audio.shape == (1, int(counts.sum()) * 64)
        # Where the float32 phase comes close to a whole turn, the pulse train amplifies the last bit of
        # the runtime's exponentials and sums: single samples differ visibly, the signal as a whole does not.
        difference = got_audio - audio.numpy()
        assert np.abs(difference).max() < 1e-2 and np.sqrt(np.mean(difference ** 2)) < 2e-4


def test_noise_input_needs_the_source_filter_method(model, tmp_path):
    with pytest.raises(ValueError, match="source-filter"):
        export_onnx(model, tmp_path / "model.onnx", noise_input=True)
