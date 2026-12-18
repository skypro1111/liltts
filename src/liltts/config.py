"""The configuration stored in a checkpoint or given to the data tools as a JSON file."""

import json
from dataclasses import InitVar, dataclass, fields

from .text import SYMBOLS

NEURAL, SOURCE_FILTER = "neural", "source_filter"
# Written only when they differ from these values.
_OPTIONAL = {"style_names": (), "voiceless_style_names": (), "has_focus_word": False, "mel_detail_frames": 0,
              "text_loops": 1, "prosody_loops": 1, "style_film": False, "prosody_focus": False,
              "acoustic_voices": False, "flow_head": False, "flow_small": False}
# A source-filter model is written without any trace of the other method.
_NEURAL_ONLY = ("waveform_method", "mel_stage_width", "mel_stage_blocks", "mel_band_count", "wave_fft_size",
                "wave_stage_width", "wave_stage_blocks")


@dataclass(frozen=True)
class Config:
    sampling_rate_hz: int = 24000
    frame_shift_samples: int = 256
    voice_names: tuple = ("voice",)
    symbol_count: int = len(SYMBOLS)
    model_width: int = 192
    attention_heads: int = 4
    block_inner_width: int = 640
    block_conv_taps: int = 7
    text_blocks: int = 4
    prosody_blocks: int = 2
    acoustic_blocks: int = 5
    text_loops: int = 1
    prosody_loops: int = 1
    timing_width: int = 128
    symbol_limit: int = 512
    frame_limit: int = 3000
    # An absent method means the source-filter synthesiser, the one the trainer fits.
    waveform_method: str = SOURCE_FILTER
    mel_stage_width: int = 256
    mel_stage_blocks: int = 4
    mel_band_count: int = 100
    wave_fft_size: int = 1024
    wave_stage_width: int = 384
    wave_stage_blocks: int = 8
    mel_detail_frames: int = 0
    style_names: tuple = ()
    voiceless_style_names: tuple = ()
    style_film: bool = False
    has_focus_word: bool = False
    prosody_focus: bool = False
    acoustic_voices: bool = False
    flow_head: bool = False
    flow_small: bool = False
    # Training and analysis settings: carried along, never read at inference.
    analysis_fft_size: int = 1024
    analysis_mel_bands: int = 80
    pitch_floor_hz: float = 50.0
    pitch_ceiling_hz: float = 600.0
    pitch_tracker_resolution: float = 0.2
    pitch_tracker_thresholds: int = 50
    dropout_rate: float = 0.1
    source_filter_harmonic_fft: int = 512
    source_filter_harmonic_shift: int = 128
    source_filter_noise_fft: int = 256
    source_filter_noise_shift: int = 64
    source_filter_causal_order: int = 80
    source_filter_anticausal_order: int = 16
    source_filter_noise_order: int = 32
    source_filter_band_limit: float = 0.47
    training_mel_offset: float = -5.0
    training_mel_divisor: float = 5.0
    energy_offset: float = -4.0
    energy_divisor: float = 2.0
    pitch_unit_hz: float = 200.0
    # Not a key: the data tools never build the waveform part and do not judge its sizes.
    any_waveform_method: InitVar[bool] = False

    def __post_init__(self, any_waveform_method):
        for name in ("voice_names", "style_names", "voiceless_style_names"):
            value = getattr(self, name)
            if isinstance(value, str) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"{name} must be a list of strings")
            object.__setattr__(self, name, tuple(value))
        self._check(any_waveform_method)

    def _check(self, any_waveform_method=False):
        def require(condition, message):
            if not condition:
                raise ValueError(f"invalid configuration: {message}")

        require(self.symbol_count == len(SYMBOLS),
                f"symbol_count is {self.symbol_count}, the front end has {len(SYMBOLS)} symbols")
        require(self.attention_heads >= 1 and self.model_width % self.attention_heads == 0
                and self.head_width % 2 == 0, "model_width must give every attention head an even width")
        require(self.voice_names and len(set(self.voice_names)) == len(self.voice_names),
                "voice_names must be non-empty and unique")
        require(all(self.style_names) and len(set(self.style_names)) == len(self.style_names),
                "style_names must be unique non-empty strings")
        require(set(self.voiceless_style_names) <= set(self.style_names),
                "voiceless_style_names must be taken from style_names")
        for name in ("text_blocks", "prosody_blocks", "acoustic_blocks", "text_loops", "prosody_loops"):
            require(getattr(self, name) >= 1, f"{name} must be positive")
        require(self.block_conv_taps % 2 == 1, "block_conv_taps must be odd")
        require(self.waveform_method in (NEURAL, SOURCE_FILTER),
                f"waveform_method must be {NEURAL!r} or {SOURCE_FILTER!r}")
        require(self.mel_detail_frames == 0, "mel_detail_frames is not supported")
        if self.waveform_method == NEURAL:
            for name in ("mel_stage_blocks", "wave_stage_blocks", "mel_stage_width", "mel_band_count",
                         "wave_fft_size", "wave_stage_width"):
                require(getattr(self, name) >= 1, f"{name} must be positive")
            require(self.wave_fft_size == 4 * self.frame_shift_samples,
                    "wave_fft_size must be 4 * frame_shift_samples")
        elif not any_waveform_method:
            self._check_source_filter(require)

    def _check_source_filter(self, require):
        shift = self.frame_shift_samples
        for part in ("harmonic", "noise"):
            size, step = getattr(self, f"source_filter_{part}_fft"), getattr(self, f"source_filter_{part}_shift")
            require(step >= 1 and size == 4 * step and shift % step == 0,
                    f"source_filter_{part}_fft must be 4 * source_filter_{part}_shift, "
                    f"and frame_shift_samples a multiple of that shift")
        require(self.source_filter_causal_order >= 1 and self.source_filter_anticausal_order >= 0
                and self.source_filter_causal_order + self.source_filter_anticausal_order
                < self.source_filter_harmonic_fft / 2, "the harmonic cepstrum does not fit half its FFT size")
        require(1 <= self.source_filter_noise_order < self.source_filter_noise_fft / 2,
                "the noise cepstrum does not fit half its FFT size")
        require(self.training_mel_divisor > 0 and self.energy_divisor > 0, "the divisors must be positive")
        require(0 < self.source_filter_band_limit < 0.5, "source_filter_band_limit must lie between 0 and 0.5")

    @property
    def head_width(self):
        return self.model_width // self.attention_heads

    @property
    def wave_bins(self):
        return self.wave_fft_size // 2 + 1

    @property
    def source_filter(self):
        return self.waveform_method == SOURCE_FILTER

    @classmethod
    def from_dict(cls, values, any_waveform_method=False):
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown configuration keys: {', '.join(unknown)}")
        return cls(**values, any_waveform_method=any_waveform_method)

    def to_dict(self):
        """Plain values for a checkpoint or JSON (name lists as lists)."""
        result = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if (f.name in _OPTIONAL and value == _OPTIONAL[f.name]) or (self.source_filter and f.name in _NEURAL_ONLY):
                continue
            result[f.name] = list(value) if isinstance(value, tuple) else value
        return result


DATA_VOICES = ("F2", "M2")      # the voices of a data tool started without a configuration file


def data_config(path=None):
    """The configuration of a data tool: a JSON file, or every key at its default.

    Numbers stay as the JSON parser delivers them (50 and 50.0 give different acoustic fingerprints).
    """
    if path is None:
        return Config(voice_names=DATA_VOICES, any_waveform_method=True)
    with open(path, encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, dict) or "voice_names" not in values:
        raise ValueError(f"{path}: a configuration file is a JSON object with voice_names")
    return Config.from_dict(values, any_waveform_method=True)
