"""Unit tests for liltts v2 features: Looped Transformer, style_film, prosody_focus,
acoustic_voices, SmallFlowDecoder, emotion mixing, *word* logical focus, and v2 ONNX export."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import batch
from liltts.checkpoint import load_checkpoint, subset_voices, write_container
from liltts.config import NEURAL, Config
from liltts.export import SingleUtterance, export_onnx, focus_regions_single
from liltts.network import Network, focus_regions
from liltts.speak import parse_style, speak, synthesize_text
from liltts.text import phonemize_with_focus


def build_v2(**overrides):
    defaults = dict(
        voice_names=("Alice", "Siren", "Boyd"),
        style_names=("angry", "happy", "whispers"),
        voiceless_style_names=("whispers",),
        waveform_method=NEURAL,
        model_width=64, attention_heads=4, block_inner_width=128, timing_width=32,
        text_blocks=2, prosody_blocks=2, acoustic_blocks=2,
        text_loops=3, prosody_loops=3,
        style_film=True, has_focus_word=True, prosody_focus=True, acoustic_voices=True,
        mel_stage_width=64, mel_stage_blocks=2, mel_band_count=100,
        wave_fft_size=1024, frame_shift_samples=256, wave_stage_width=64, wave_stage_blocks=2,
        flow_head=True, flow_small=True,
    )
    defaults.update(overrides)
    model = Network(Config(**defaults)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.02)
                if "style_table" in name or "mark_table" in name or "focus_table" in name or "focus_delta" in name:
                    p[0].zero_()
    return model


def test_v2_config_defaults_stay_backward_compatible():
    v1 = Config(voice_names=("Siren", "Boyd")).to_dict()
    for key in ("text_loops", "prosody_loops", "style_film", "prosody_focus", "acoustic_voices", "flow_head", "flow_small"):
        assert key not in v1
    v2 = Config(voice_names=("Siren", "Boyd"), text_loops=3, prosody_loops=3, style_film=True,
                has_focus_word=True, prosody_focus=True, acoustic_voices=True,
                waveform_method=NEURAL, flow_head=True, flow_small=True).to_dict()
    assert v2["text_loops"] == 3 and v2["prosody_loops"] == 3 and v2["flow_small"] is True
    assert Config.from_dict(v2).to_dict() == v2


def test_focus_regions_single_matches_batched():
    g = torch.Generator().manual_seed(13)
    for _ in range(200):
        n = int(torch.randint(2, 40, (1,), generator=g))
        marks = (torch.randint(0, 5, (n,), generator=g) == 0).long()
        closing = torch.randint(0, 6, (n,), generator=g) == 0
        assert torch.equal(focus_regions_single(marks, closing), focus_regions(marks[None], closing[None])[0])


def test_phonemize_with_focus_and_speak():
    phones, focus = phonemize_with_focus("Я *вчора* купила нову машину.")
    assert focus is not None and len(focus) == len(phones.ids) and sum(focus) > 0
    phones_plain, focus_plain = phonemize_with_focus("Я вчора купила нову машину.")
    assert focus_plain is None and phones_plain.ids == phones.ids

    model = build_v2()
    w1, _ = speak(model, "Я *вчора* купила нову машину.", "Siren", seed=0)
    w2, _ = speak(model, "Я вчора купила *нову* машину.", "Siren", seed=0)
    assert w1.size > 0 and w2.size > 0
    assert not (w1.shape == w2.shape and np.allclose(w1, w2))


def test_emotion_mixing_and_parse_style():
    assert parse_style("angry:0.9, whispers:0.7") == {"angry": 0.9, "whispers": 0.7}
    assert parse_style("happy:0.9,angry:-0.4") == {"happy": 0.9, "angry": -0.4}
    assert parse_style("angry") == "angry"
    assert parse_style(None) is None

    model = build_v2()
    w_dict, _ = speak(model, "Послухай мене уважно.", "Siren", style={"angry": 0.9, "whispers": 0.9}, style_strength=1.4, seed=0)
    w_str, _ = speak(model, "Послухай мене уважно.", "Siren", style="angry:0.9,whispers:0.9", style_strength=1.4, seed=0)
    assert np.allclose(w_dict, w_str, atol=1e-6)


def test_v2_checkpoint_roundtrip_and_subset_voices(tmp_path):
    model = build_v2()
    full = tmp_path / "full.pt"
    trimmed = tmp_path / "two.pt"
    write_container(full, model, step=100000)
    reloaded = load_checkpoint(full)
    w_before, _, _ = synthesize_text(reloaded, "Добрий вечір!", "Boyd", style="angry", seed=0)

    torch.save(subset_voices(torch.load(full, map_location="cpu", weights_only=True), ["Siren", "Boyd"]), trimmed)
    sub = load_checkpoint(trimmed)
    assert sub.config.voice_names == ("Siren", "Boyd")
    assert sub.acoustic_stage.voice_table.weight.shape[0] == 2
    w_after, _, _ = synthesize_text(sub, "Добрий вечір!", "Boyd", style="angry", seed=0)
    assert np.allclose(w_before, w_after, atol=1e-6)


def test_v2_recorded_pass_and_flow_loss_gradients():
    model = build_v2(waveform_method="source_filter", flow_head=False, flow_small=False).train()
    ids = torch.tensor([[1, 20, 110, 3, 25, 111, 6, 2]])
    stress = torch.zeros_like(ids)
    counts = torch.tensor([[2, 3, 4, 1, 3, 4, 2, 2]])
    t = int(counts.sum())
    fake_batch = {
        "symbol_ids": ids, "stress_ids": stress, "frame_counts": counts,
        "symbols_per_row": torch.tensor([ids.shape[1]]), "frames_per_row": torch.tensor([t]),
        "voice_ids": torch.tensor([1]), "style_ids": torch.tensor([2]),
        "style_strengths": torch.tensor([1.0]),
        "focus_marks": torch.tensor([[0, 1, 1, 0, 0, 0, 0, 0]]),
        "mel_frames": torch.randn(1, t, 80), "prosody_frames": torch.randn(1, t, 3),
    }
    passed = model.recorded_pass(fake_batch, 0.5, tests=True)
    loss = passed.acoustic_states.square().mean() + passed.prosody.square().mean() + passed.timing.square().mean() + passed.focus_scores.square().mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_v2_onnx_export_and_ort_parity(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = build_v2(voice_names=("Siren", "Boyd"))
    single = SingleUtterance(model).eval()
    path = tmp_path / "v2.onnx"
    export_onnx(model, path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(5)
    n_styles = len(model.config.style_names) + 1
    for length, st, sw in (
        (9, 0, torch.zeros(1, n_styles)),
        (17, 1, torch.zeros(1, n_styles)),
        (28, 3, torch.zeros(1, n_styles)),
        (19, 0, torch.tensor([[0.0, 0.9, -0.5, 0.8][:n_styles]], dtype=torch.float32)),
    ):
        tokens = torch.randint(5, 110, (1, length), generator=g)
        feed = {
            "tokens": tokens, "stress": torch.zeros_like(tokens), "voice": torch.tensor([1]),
            "speed": torch.tensor([1.0]), "pitch_shift": torch.tensor([0.0]),
            "pitch_range": torch.tensor([1.0]), "style": torch.tensor([st]),
            "style_strength": torch.tensor([1.3]), "style_weights": sw,
        }
        with torch.no_grad():
            pt_audio, pt_dur = single(*feed.values())
        ort_audio, ort_dur = sess.run(None, {k: v.numpy() for k, v in feed.items()})
        assert np.array_equal(ort_dur, pt_dur.numpy())
        assert np.allclose(ort_audio, pt_audio.numpy(), atol=1e-4)


def test_attach_generator_with_flow(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from attach_generator import attach
    from generator_parts import new_flow_head, new_head, new_vocoder

    acoustic = build_v2(voice_names=("Siren", "Boyd"), waveform_method="source_filter", flow_head=False, flow_small=False)
    src = tmp_path / "ac.pt"
    write_container(src, acoustic, step=1000)
    mu = new_head(acoustic.config, 64, 2, 100)
    flow = new_flow_head(acoustic.config, mu, bands=100, small=True)
    voc = new_vocoder("64x2")
    combined = attach(torch.load(src, map_location="cpu", weights_only=True), flow.state_dict(), voc.state_dict(), flow=True, flow_small=True)
    out = tmp_path / "attached.pt"
    torch.save(combined, out)
    loaded = load_checkpoint(out)
    assert loaded.config.flow_head and loaded.config.flow_small
    w, _, _ = synthesize_text(loaded, "Привіт!", "Siren", style="happy", seed=0)
    assert w.size > 0
