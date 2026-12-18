"""The mel stage and the wave stage outside a model: built from sizes, from stored tensors or from a Vocos model.

The scripts that train the neural generator keep each part as the state of its own module: ``head.pt`` is the state of
a mel stage (liltts.network.MelStage, "the head"), a vocoder file holds ``{"vocoder": state of a wave stage}``
(liltts.network.WaveStage). The sizes are never stored beside the tensors: they are read from their shapes.
"""
import torch
from torch import nn

from liltts.config import NEURAL, Config
from liltts.flow import FlowMelStage
from liltts.network import MelStage, WaveStage

WAVEFORM_PARTS = ("source_filter_stage.", "mel_stage.", "wave_stage.")
# The names the vocos package gives the tensors of the wave stage.
VOCOS_PARTS = {"backbone.embed.": "input_conv.", "backbone.norm.": "input_norm.",
               "backbone.final_layer_norm.": "output_norm.", "head.out.": "bin_projection."}
VOCOS_BLOCK = {"gamma": "branch_gain", "dwconv": "time_conv", "norm": "post_conv_norm", "pwconv1": "feed_in",
               "pwconv2": "feed_out"}


def blocks(state, prefix="layers."):
    return 1 + max(int(name[len(prefix):].split(".")[0]) for name in state if name.startswith(prefix))


def head_sizes(state):
    """The configuration keys of a mel stage (plain or flow), read from its tensors."""
    prefix = "mu_stage." if "mu_stage.input_projection.weight" in state else ""
    return {"mel_stage_width": state[f"{prefix}input_projection.weight"].shape[0],
            "mel_stage_blocks": blocks(state, f"{prefix}layers."),
            "mel_band_count": state[f"{prefix}band_projection.weight"].shape[0]}


def is_small_flow(state):
    return "decoder.blocks.0.depth.weight" in state


def new_flow_head(config, mu_stage, bands=100, small=False):
    """A fresh FlowMelStage wrapping ``mu_stage``."""
    return FlowMelStage(config.model_width, mu_stage, bands=bands, small=small)


def vocoder_sizes(state):
    """The configuration keys of a wave stage, read from its tensors."""
    return {"mel_band_count": state["input_conv.weight"].shape[1],
            "wave_fft_size": state["bin_projection.weight"].shape[0] - 2,
            "wave_stage_width": state["input_conv.weight"].shape[0], "wave_stage_blocks": blocks(state)}


def with_stages(config, **sizes):
    """The configuration of the same model with a mel and a wave stage of the given sizes."""
    return Config.from_dict({**config.to_dict(), "waveform_method": NEURAL, **sizes})


def new_head(config, width, layers, bands=100):
    """A fresh mel stage for the acoustic states of ``config``."""
    return MelStage(with_stages(config, mel_stage_width=width, mel_stage_blocks=layers, mel_band_count=bands))


def wave_stage(sizes):
    return WaveStage(Config(waveform_method=NEURAL, frame_shift_samples=sizes.get("wave_fft_size", 1024) // 4, **sizes))


def new_vocoder(kind):
    """A fresh wave stage of ``kind`` ("WIDTHxLAYERS") for 100 bands, FFT 1024, hop 256, with the first weights of
    the Vocos recipe: the convolutions and the feed-forward layers of the blocks from a normal distribution of
    deviation 0.02 (cut at -2 and 2), their offsets zero, every branch gain 1 / LAYERS; the projection to the bins
    as the library draws a linear layer."""
    width, layers = (int(v) for v in kind.split("x"))
    stage = wave_stage({"wave_stage_width": width, "wave_stage_blocks": layers})
    with torch.no_grad():
        for module in [stage.input_conv] + [m for layer in stage.layers for m in (layer.time_conv, layer.feed_in, layer.feed_out)]:
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.constant_(module.bias, 0)
        for layer in stage.layers:
            layer.branch_gain.fill_(1 / layers)
    return stage


def stored_vocoder(state):
    """The wave stage of a stored state (the ``vocoder`` entry of a vocoder file)."""
    stage = wave_stage(vocoder_sizes(state))
    stage.load_state_dict(state)
    return stage


def from_vocos(state):
    """The tensors of a Vocos model (``backbone.*``, ``head.out.*``) under the names of the wave stage; the window
    of its inverse transform is left out (the wave stage builds its own from the FFT size)."""
    out = {}
    for name, tensor in state.items():
        if name == "head.istft.window":
            continue
        if name.startswith("backbone.convnext."):
            number, part, *rest = name[len("backbone.convnext."):].split(".")
            out[".".join(["layers", number, VOCOS_BLOCK[part], *rest])] = tensor
        else:
            prefix = next(p for p in VOCOS_PARTS if name.startswith(p))
            out[VOCOS_PARTS[prefix] + name[len(prefix):]] = tensor
    return out


def pretrained_vocoder():
    """The pretrained 24 kHz Vocos as a wave stage."""
    from vocos import Vocos
    source = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    return stored_vocoder(from_vocos({f"{part}.{name}": tensor for part in ("backbone", "head")
                                      for name, tensor in getattr(source, part).state_dict().items()}))


def acoustic_parameters(model):
    """The number of values of a model without its waveform part."""
    return sum(p.numel() for name, p in model.named_parameters() if not name.startswith(WAVEFORM_PARTS))
