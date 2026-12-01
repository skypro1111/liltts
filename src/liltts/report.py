"""Parameter report: how many values the tensors of a model hold, part by part."""

import json

from .config import Config, data_config
from .records import dec

SMALL_MODEL = 5_000_000
# Part -> the prefixes of its tensor names. Every tensor belongs to exactly one part.
PARTS = {
    "tables": ("text_stage.symbol_table.", "text_stage.stress_table.", "text_stage.voice_table.",
               "frame_stage.voice_table.", "frame_stage.position_projection."),
    "text_transformer": ("text_stage.transformer.",),
    "timing": ("timing_stage.",),
    "prosody": ("prosody_stage.", "acoustic_stage.condition_projection."),
    "acoustic_transformer": ("acoustic_stage.transformer.",),
    "waveform": ("mel_stage.", "wave_stage.", "source_filter_stage."),
    "styles": ("text_stage.style_table.", "frame_stage.style_table."),
    "focus": ("focus_stage.",),
}


def parameter_report(config):
    """Sizes of a freshly initialised model of ``config``; nothing is loaded."""
    from .critics import Critics
    from .network import Network

    # The data tools' configuration skipped the checks of the waveform part; a model needs them.
    tensors = Network(Config.from_dict(config.to_dict())).state_dict()
    total = sum(tensor.numel() for tensor in tensors.values())
    parts = {part: sum(tensor.numel() for name, tensor in tensors.items() if name.startswith(prefixes))
             for part, prefixes in PARTS.items()}
    if sum(parts.values()) != total:
        raise ValueError(f"the parts hold {sum(parts.values())} values, the model {total}")
    return {"parts": {part: count for part, count in parts.items() if count}, "total": total,
            # What exists during training only: a linear read-out of mel frames and the critics.
            "training_only_parts": {
                "auxiliary_mel_readout": (config.model_width + 1) * config.analysis_mel_bands,
                "critics": sum(tensor.numel() for tensor in Critics().parameters())},
            "megabytes_32_bit": dec(total * 4 / 10 ** 6, 3), "megabytes_16_bit": dec(total * 2 / 10 ** 6, 3),
            "below_5_million": total < SMALL_MODEL}


def main(args):
    print(json.dumps(parameter_report(data_config(args.config)), indent=2))
    return 0
