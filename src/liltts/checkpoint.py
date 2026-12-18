"""Checkpoint containers: reading, writing and the voice-subset tool."""

import torch

from .config import Config
from .network import Network
from .text import FRONTEND_IDENTITY, frontend_fingerprint

FORMAT_VERSION = 5
VOICE_TABLES = ("text_stage.voice_table.weight", "frame_stage.voice_table.weight", "acoustic_stage.voice_table.weight")


def read_container(path):
    container = torch.load(path, map_location="cpu", weights_only=True)
    version = container.get("format_version") if isinstance(container, dict) else None
    if version != FORMAT_VERSION:
        raise ValueError(f"{path}: checkpoint format {version!r}, this program reads format {FORMAT_VERSION} only")
    return container


def write_container(path, model, step=0, annotation=""):
    torch.save({"format_version": FORMAT_VERSION, "config": model.config.to_dict(), "step": step,
                "frontend": dict(FRONTEND_IDENTITY, fingerprint=frontend_fingerprint()), "annotation": annotation,
                "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}}, path)


def load_checkpoint(path, device="cpu", accept_other_frontend=False):
    """The model of a checkpoint, in evaluation mode on ``device``; ``model.step`` is its training step."""
    container = read_container(path)
    if not accept_other_frontend:
        stored = container.get("frontend", {}).get("fingerprint")
        if stored != frontend_fingerprint():
            raise ValueError(f"{path}: the checkpoint was trained with another text front end "
                             f"(fingerprint {stored}, this one is {frontend_fingerprint()})")
    model = Network(Config.from_dict(container["config"]))
    try:
        model.load_state_dict(container["model"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"{path}: the tensors do not fit the configuration: {error}") from None
    model.step = container.get("step")
    return model.to(device).eval()


def subset_voices(container, voices):
    """A container that keeps only ``voices``, in that order; they sound exactly as before."""
    voices = list(voices)
    known = list(container["config"]["voice_names"])
    missing = [name for name in voices if name not in known]
    if not voices or missing or len(set(voices)) != len(voices):
        raise ValueError(f"voices must be distinct names out of {', '.join(known)}")
    rows = torch.tensor([known.index(name) for name in voices])
    result = dict(container, config=dict(container["config"], voice_names=voices), model=dict(container["model"]))
    for name in VOICE_TABLES:
        if name in container["model"]:
            result["model"][name] = container["model"][name][rows].clone()
    return result
