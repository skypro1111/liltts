import pytest
import torch

from conftest import batch, build
from liltts.checkpoint import load_checkpoint, read_container, subset_voices, write_container


@pytest.fixture()
def path(model, tmp_path):
    write_container(tmp_path / "model.pt", model, step=1234)
    return tmp_path / "model.pt"


def rewrite(path, **changes):
    container = read_container(path)
    container.update(changes)
    torch.save(container, path)


def test_round_trip(model, path, rows):
    container = read_container(path)
    assert list(container) == ["format_version", "config", "step", "frontend", "annotation", "model"]
    assert container["format_version"] == 5 and set(container["frontend"]) == {
        "frontend_version", "language", "phonemizer", "symbols", "fingerprint"}
    loaded = load_checkpoint(path)
    assert loaded.step == 1234 and loaded.config == model.config and not loaded.training
    assert torch.equal(loaded(*batch(rows))[0], model(*batch(rows))[0])


def test_other_formats_are_rejected(path):
    rewrite(path, format_version=4)
    with pytest.raises(ValueError, match="format"):
        load_checkpoint(path)


def test_frontend_mismatch(path):
    rewrite(path, frontend={"fingerprint": "0" * 64})
    with pytest.raises(ValueError, match="front end"):
        load_checkpoint(path)
    assert load_checkpoint(path, accept_other_frontend=True).step == 1234


def test_tensors_must_fit_exactly(model, path):
    state = dict(read_container(path)["model"])
    for broken in ({**state, "extra.weight": torch.zeros(1)},
                   {name: tensor for name, tensor in state.items() if name != "timing_stage.readout.bias"},
                   {**state, "timing_stage.readout.bias": torch.zeros(3)}):
        rewrite(path, model=broken)
        with pytest.raises(ValueError):
            load_checkpoint(path)
    rewrite(path, model=state, config={**model.config.to_dict(), "unknown_key": 1})
    with pytest.raises(ValueError):
        load_checkpoint(path)


def test_voice_subset(model, path, rows, tmp_path):
    container = read_container(path)
    for bad in ([], ["Nobody"], ["Anna", "Anna"]):
        with pytest.raises(ValueError):
            subset_voices(container, bad)
    torch.save(subset_voices(container, ["Borys"]), tmp_path / "one.pt")
    one = load_checkpoint(tmp_path / "one.pt")
    assert one.config.voice_names == ("Borys",) and one.step == 1234
    assert container["config"]["voice_names"] == ["Anna", "Borys"]      # the source is left alone
    assert torch.equal(one(*batch(rows, voice=0))[0], model(*batch(rows, voice=1))[0])
    swapped = subset_voices(container, ["Borys", "Anna"])
    assert torch.equal(swapped["model"]["frame_stage.voice_table.weight"][1],
                       container["model"]["frame_stage.voice_table.weight"][0])
