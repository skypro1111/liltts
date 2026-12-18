import json

import numpy as np
import pytest
import torch

from conftest import batch, build
from liltts.export import SingleUtterance, export_onnx, focus_marks, input_names, metadata, synthesis_kernel
from liltts.network import choose_focus_words

CONTROLS = [dict(), dict(style=1, style_strength=1.5, speed=0.7, pitch_shift=-0.2, pitch_range=1.3),
            dict(style=2, speed=1.6, pitch_range=0.0), dict(style=2, style_strength=0.0, pitch_shift=0.4)]


def feed_for(model, row, voice=0, style=0, style_strength=1.0, speed=1.0, pitch_shift=0.0, pitch_range=1.0,
             style_weights=None):
    ids, stress, _, voices = batch([row], voice)
    weights = (torch.zeros(1, len(model.config.style_names) + 1) if style_weights is None
               else torch.as_tensor(style_weights, dtype=torch.float32).reshape(1, -1))
    feed = {"tokens": ids, "stress": stress, "voice": voices, "speed": torch.tensor([speed]),
            "pitch_shift": torch.tensor([pitch_shift]), "pitch_range": torch.tensor([pitch_range]),
            "style": torch.tensor([style]), "style_strength": torch.tensor([style_strength]),
            "style_weights": weights}
    return {name: feed[name] for name in input_names(model)}


@pytest.mark.parametrize("controls", CONTROLS)
def test_single_utterance_equals_the_batched_path(model, rows, controls):
    single = SingleUtterance(model)
    for voice, row in enumerate(rows[:2]):
        with torch.no_grad():
            audio, counts = single(*feed_for(model, row, voice, **controls).values())
        batched = dict(controls, style=torch.tensor([controls["style"]])) if "style" in controls else controls
        wave, samples, diagnostics = model(*batch([row], voice), **batched)
        assert torch.equal(counts, diagnostics.frame_counts)
        assert audio.shape == wave.shape == (1, int(samples))
        assert torch.allclose(audio, wave, atol=2e-4)


def test_focus_by_pairs_equals_focus_by_words(model):
    generator = torch.Generator().manual_seed(3)
    for _ in range(200):
        length = int(torch.randint(1, 40, (1,), generator=generator))
        # Few distinct symbols and few distinct scores: many words, sentences, edges and ties.
        ids = torch.tensor([1, 3, 3, 6, 8, 5, 20, 110, 4])[torch.randint(0, 9, (length,), generator=generator)]
        scores = torch.randint(0, 3, (length,), generator=generator).float()
        looped = choose_focus_words(scores[None], model.sounding[ids][None], model.closing[ids][None],
                                    torch.tensor([length]))[0]
        assert torch.equal(focus_marks(scores, model.sounding[ids], model.closing[ids]), looped)


def test_synthesis_kernel():
    kernel, envelope = synthesis_kernel(16)
    assert kernel.shape == (18, 1, 16) and envelope.shape == (1, 1, 16) and kernel.dtype == torch.float32
    window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(16) / 16))
    assert np.allclose(envelope[0, 0], window ** 2, atol=1e-7)
    spectrum = np.random.default_rng(0).normal(size=9) + 1j * np.random.default_rng(1).normal(size=9)
    frame = np.concatenate((spectrum.real, spectrum.imag)) @ kernel[:, 0].double().numpy()
    assert np.allclose(frame, np.fft.irfft(spectrum, 16) * window, atol=1e-6)
    assert not kernel[9].any() and not kernel[17].any()


def test_metadata(model):
    record = metadata(model)
    assert list(record) == ["sample_rate", "hop", "voices", "symbols", "max_tokens", "max_frames", "step", "frontend",
                            "frontend_fingerprint", "inputs", "outputs", "styles", "speed_per_symbol"]
    assert record["speed_per_symbol"] is True
    assert record["inputs"] == ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "style",
                                "style_strength", "style_weights"]
    assert record["outputs"] == ["audio", "durations"] and record["step"] is None
    assert record["voices"] == ["Anna", "Borys"] and len(record["symbols"]) == 116
    assert (record["sample_rate"], record["hop"], record["max_tokens"], record["max_frames"]) == (24000, 8, 512, 3000)
    assert record["frontend"] == "liltts.ukrainian" and len(record["frontend_fingerprint"]) == 64
    json.dumps(record)
    bare = metadata(build(style_names=[], voiceless_style_names=[]))
    assert bare["styles"] == [] and bare["inputs"][-1] == "pitch_range"


def test_noise_input_is_rejected(model, tmp_path):
    with pytest.raises(ValueError):
        export_onnx(model, tmp_path / "sub" / "model.onnx", noise_input=True)
    assert not (tmp_path / "sub").exists()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("styles", [True, False])
def test_onnx_graph(rows, tmp_path, styles):
    onnx, runtime = pytest.importorskip("onnx"), pytest.importorskip("onnxruntime")
    model = build() if styles else build(style_names=[], voiceless_style_names=[], has_focus_word=False)
    path = tmp_path / "deep" / "model.onnx"
    export_onnx(model, path)

    graph = onnx.load(str(path)).graph
    described = {value.name: (value.type.tensor_type.elem_type,
                              [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim])
                 for value in list(graph.input) + list(graph.output)}
    INT64, FLOAT = onnx.TensorProto.INT64, onnx.TensorProto.FLOAT
    assert [value.name for value in graph.input] == list(input_names(model))
    assert [value.name for value in graph.output] == ["audio", "durations"]
    assert described["tokens"] == described["stress"] == (INT64, [1, "tokens"])
    assert described["voice"] == (INT64, [1]) and described["speed"] == (FLOAT, ["one_or_tokens"])
    assert described["pitch_shift"] == described["pitch_range"] == (FLOAT, [1])
    assert described["audio"] == (FLOAT, [1, "samples"])
    assert described["durations"] == (INT64, [1, "tokens"])
    if styles:
        assert described["style"] == (INT64, [1]) and described["style_strength"] == (FLOAT, [1])
        assert described["style_weights"] == (FLOAT, [1, len(model.config.style_names) + 1])

    # Lengths other than the traced one, both voices, every control.
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    single = SingleUtterance(model)
    # A speed for every symbol: the frames of each symbol are divided by its own factor.
    feed = feed_for(model, rows[0])
    speeds = torch.ones(feed["tokens"].shape[1])
    speeds[1:4] = 0.5
    even = session.run(None, {name: value.numpy() for name, value in feed.items()})[1]
    half = session.run(None, {name: value.numpy() for name, value in {**feed, "speed": torch.tensor([0.5])}.items()})[1]
    mixed = session.run(None, {name: value.numpy() for name, value in {**feed, "speed": speeds}.items()})[1]
    assert np.array_equal(mixed[:, 1:4], half[:, 1:4]) and np.array_equal(mixed[:, 4:], even[:, 4:])
    assert np.array_equal(mixed[:, :1], even[:, :1])
    for voice, row in enumerate(rows[:2]):
        for controls in (CONTROLS if styles else [dict(), dict(speed=0.6, pitch_shift=0.3, pitch_range=1.5)]):
            feed = feed_for(model, row, voice, **controls)
            with torch.no_grad():
                audio, counts = single(*feed.values())
            got_audio, got_counts = session.run(None, {name: value.numpy() for name, value in feed.items()})
            assert np.array_equal(got_counts, counts.numpy())
            assert got_audio.shape == audio.shape == (1, (int(counts.sum()) - 1) * model.config.frame_shift_samples)
            assert np.allclose(got_audio, audio.numpy(), atol=2e-4)
    if styles:
        # Continuous emotion mixing (positive + negative weights, including voiceless style) matches PyTorch.
        mix = torch.tensor([[0.0, 0.9, -0.5, 0.7][:len(model.config.style_names) + 1]], dtype=torch.float32)
        feed = feed_for(model, rows[0], 0, style=0, style_strength=1.4, style_weights=mix)
        got_audio, got_counts = session.run(None, {name: value.numpy() for name, value in feed.items()})
        with torch.no_grad():
            wave, samples, diagnostics = model(*batch([rows[0]], 0), style=mix, style_strength=1.4)
        assert np.array_equal(got_counts, diagnostics.frame_counts.numpy())
        assert got_audio.shape == wave.shape == (1, int(samples))
        assert np.allclose(got_audio, wave.numpy(), atol=2e-4)
