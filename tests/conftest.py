import pytest
import torch

from liltts.config import Config
from liltts.network import Network
from liltts.text import SYMBOL_ID

SMALL = dict(voice_names=["Anna", "Borys"], style_names=["happy", "whispers", "happy@Borys"],
             voiceless_style_names=["whispers"], has_focus_word=True, waveform_method="neural",
             model_width=16, attention_heads=2, block_inner_width=32, text_blocks=2, prosody_blocks=1,
             acoustic_blocks=1, timing_width=12, mel_stage_width=20, mel_stage_blocks=1, mel_band_count=10,
             wave_fft_size=32, frame_shift_samples=8, wave_stage_width=24, wave_stage_blocks=2)


def build(seed=0, **changes):
    """A small randomly initialised model with lively frame counts."""
    torch.manual_seed(seed)
    model = Network(Config(**{**SMALL, **changes}))
    with torch.no_grad():
        model.timing_stage.readout.bias.copy_(torch.tensor([1.5, 0.0]))
    return model


def ids_of(symbols):
    return [SYMBOL_ID[symbol] for symbol in symbols.split()]


def batch(rows, voice=0):
    """Padded tensors for rows of symbol ids: ids, stress, lengths, voice ids."""
    longest = max(map(len, rows))
    ids = torch.tensor([row + [0] * (longest - len(row)) for row in rows])
    stress = torch.tensor([[int(110 <= n <= 115 and i % 3 == 0) for i, n in enumerate(row)] + [0] * (longest - len(row))
                           for row in rows])
    return ids, stress, torch.tensor([len(row) for row in rows]), torch.full((len(rows),), voice)


@pytest.fixture(scope="session")
def model():
    return build()


@pytest.fixture(scope="session")
def rows():
    return [ids_of("<bos> p r ɪ ʋʲ i t , <sp> s ʋʲ i t ! <sp> j ɑ k <sp> t ɪ ? <eos>"),
            ids_of("<bos> t ɑ k . <eos>"),
            ids_of("<bos> d ɔ b r ɛ <sp> n u <sp> ɦ ɑ r ɑ z d . <sp> x ɔ dʲ i m ɔ … <eos>")]


# --- data pipeline: one synthetic corpus, prepared and annotated once per session ---------------

@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    """Synthetic recordings with input manifests, and the stand-in recogniser that knows them."""
    import datakit
    from types import SimpleNamespace
    from liltts.config import data_config

    folder = tmp_path_factory.mktemp("corpus")
    recogniser = datakit.StandInRecogniser()
    manifests = datakit.write_corpus(folder, recogniser)
    return SimpleNamespace(folder=folder, manifests=manifests, recogniser=recogniser,
                           config_path=folder / "config.json", config=data_config(folder / "config.json"))


@pytest.fixture(scope="session")
def features(corpus, tmp_path_factory):
    """A feature directory holding the three splits of the corpus."""
    import io
    from liltts.prepare import prepare

    folder = tmp_path_factory.mktemp("features")
    for split, manifest in corpus.manifests.items():
        prepare([manifest], folder, split, config=corpus.config, out=io.StringIO())
    return folder


@pytest.fixture(scope="session")
def annotations(corpus, features, tmp_path_factory):
    """A complete annotation directory of the corpus, made with the stand-in recogniser."""
    import io
    from liltts import recogniser
    from liltts.annotate import annotate

    folder = tmp_path_factory.mktemp("data") / "annotations"
    real, recogniser.load = recogniser.load, lambda device: corpus.recogniser
    try:
        annotate(features, folder, "synthetic-1", corpus.config, device="cpu", out=io.StringIO())
    finally:
        recogniser.load = real
    return folder


@pytest.fixture
def stand_in(corpus, monkeypatch):
    """The annotation command meets the stand-in instead of the recogniser of the hub cache."""
    from liltts import recogniser

    monkeypatch.setattr(recogniser, "load", lambda device: corpus.recogniser)
    return corpus.recogniser
