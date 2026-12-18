"""Give a finished acoustic model the neural waveform generator (the mel stage and the wave stage of liltts.network).

    python scripts/attach_generator.py --model runs/NAME/inference.pt --head runs/NAME-generator/head.pt \
        --vocoder runs/NAME-generator/vocoder.pt --output runs/NAME-neural/inference.pt

``--model`` is an inference checkpoint of the regular trainer; its source-filter stage is dropped. ``--head`` holds
the state of a mel stage trained on that model's acoustic states, ``--vocoder`` a ``{"vocoder": state}`` file of a
wave stage. The sizes are read from the tensors. The output is an ordinary inference checkpoint with
``waveform_method: "neural"`` in its config.
"""

import argparse
from pathlib import Path

import torch

from liltts.checkpoint import read_container
from liltts.config import Config
from liltts.network import Network
from generator_parts import head_sizes, is_small_flow, vocoder_sizes, with_stages


def attach(model_state, head, vocoder, flow=False, flow_small=False):
    """Checkpoint dictionary of the model with the neural generator in place of the source-filter stage."""
    old = Config.from_dict(model_state["config"])
    if not old.source_filter:
        raise ValueError("the model already has a neural generator")
    sizes = {**head_sizes(head), **vocoder_sizes(vocoder), "flow_head": bool(flow), "flow_small": bool(flow and flow_small)}
    c = with_stages(old, **sizes)      # the bands are the vocoder's
    weights = {key: value for key, value in model_state["model"].items() if not key.startswith("source_filter_stage.")}
    weights.update({f"mel_stage.{key}": value for key, value in head.items()})
    # The window of the inverse transform is not stored: the model builds it from the FFT size.
    weights.update({f"wave_stage.{key}": value for key, value in vocoder.items()})
    Network(c).load_state_dict(weights, strict=True)
    return {**model_state, "config": c.to_dict(), "model": {key: value.detach().cpu() for key, value in weights.items()}}


def main():
    parser = argparse.ArgumentParser(description="Attach a trained mel/flow head and vocoder to an acoustic model")
    parser.add_argument("--model", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--head", type=Path, help="L1 MelStage state_dict (head.pt)")
    group.add_argument("--flow", type=Path, help="FlowMelStage checkpoint (flow.pt with 'ema' or 'flow' key)")
    parser.add_argument("--vocoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    if args.flow:
        saved = load(args.flow)
        head_state = saved.get("ema", saved.get("flow", saved))
        small = bool(saved.get("small", is_small_flow(head_state)))
        state = attach(read_container(args.model), head_state, load(args.vocoder)["vocoder"], flow=True, flow_small=small)
    else:
        state = attach(read_container(args.model), load(args.head), load(args.vocoder)["vocoder"], flow=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    count = sum(value.numel() for value in state["model"].values())
    print(f"wrote {args.output}: {count:,} parameters, step {state.get('step')}")


if __name__ == "__main__":
    main()
