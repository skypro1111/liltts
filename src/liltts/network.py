"""The network: symbol ids -> waveform, and the states a trainer fits to recordings.

Every stage is a module whose parameters carry the names of the checkpoint format.
A mask of None means "every position is real"; the single-utterance export
(export.py) runs the same stages that way. In evaluation mode nothing is random
except the noise of the source-filter method, which is seeded per call.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .config import Config
from .flow import FlowMelStage
from .sourcefilter import SourceFilterStage
from .text import CLOSING_IDS, SOUNDING_IDS, VOWEL_IDS

STRESS_LEVELS = 3
LONGEST_SYMBOL_FRAMES = 400     # at speed 1; the bound applies before the division by the speed
VOICED_VOWEL_LOGIT = 2.0
PITCH_BOUNDS, ENERGY_BOUNDS = (-2.0, 1.5), (-4.5, 3.0)
MAGNITUDE_CAP = 100.0
SCORER_DROPOUT = 0.3            # a constant of the focus scorer, not the configuration's rate
STYLE_STRENGTH_RANGE, SPEED_RANGE, PITCH_RANGE_RANGE = (0.0, 4.0), (0.25, 4.0), (0.0, 3.0)
FOCUS_STRENGTH_RANGE = (0.0, 3.0)


class TooManyFrames(ValueError):
    """An utterance would be longer than the frame limit; the caller may split the text."""


@dataclass
class Diagnostics:
    frame_counts: torch.Tensor      # [B, N] frames per symbol
    prosody: torch.Tensor           # [B, T, 3] pitch, voicing logit, energy (before shift and clamps)
    frame_mask: torch.Tensor        # [B, T]
    focus_marks: torch.Tensor       # [B, N]


@dataclass
class RecordedPass:
    """What the stages give when the frames are those of a recording (the trainer's view)."""
    mask: torch.Tensor              # [B, N]
    frame_mask: torch.Tensor        # [B, T]
    frames: torch.Tensor            # [B] frames per row
    focus_scores: torch.Tensor      # [B, N], or None without the focus stage
    symbol_states: torch.Tensor     # [B, N, C] with the recorded focus marks applied
    timing: torch.Tensor            # [B, N, 2] log-length and presence logit
    prosody_states: torch.Tensor    # [B, T, C]
    prosody: torch.Tensor           # [B, T, 3] the prediction
    recorded: torch.Tensor          # [B] rows whose acoustic stage saw the recorded prosody
    condition: torch.Tensor         # [B, T, 3] what the acoustic stage saw
    acoustic_states: torch.Tensor   # [B, T, C]


def masked(x, mask):
    return x if mask is None else x * mask.unsqueeze(-1).to(x.dtype)


def over_time(conv, x):
    """Apply a Conv1d to a channel-last sequence."""
    return conv(x.transpose(1, 2)).transpose(1, 2)


def per_row(table, index):
    """A table row per batch row, shaped to add to every position: [B, 1, C]."""
    return table(index).unsqueeze(1)


def table_with_empty_row(rows, width):
    """A table whose id 0 means "nothing": row 0 is zero and never receives a gradient,
    whatever the loss, so it stays zero through training."""
    return nn.Embedding(rows, width, padding_idx=0)


def style_vector(table, style, strength):
    """Style vector [B, 1, C] from style indices [B] (0: none) or float weights [B, 1 + styles] for mixing."""
    if style is None:
        return None
    if style.ndim == 2:
        vectors = style.to(table.weight.dtype) @ table.weight
        active = (style[:, 1:].abs() > 1e-6).sum(dim=1) > 1
        if bool(active.any()):
            ref_norm = table.weight[1:].norm(dim=-1).mean().clamp_min(1e-6)
            cap = 1.6 * ref_norm
            v_norm = vectors.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = torch.where(active[:, None] & (v_norm > cap), cap / v_norm, torch.ones_like(v_norm))
            vectors = vectors * scale
        vectors = vectors.unsqueeze(1)
    else:
        vectors = per_row(table, style)
    return vectors * strength


def apply_film(x, style_vec, layer, mask=None):
    if style_vec is None or layer is None:
        return x
    scale, shift = layer(style_vec).chunk(2, dim=-1)
    return masked(x * (1.0 + scale) + shift, mask)


# --- transformer ------------------------------------------------------------------

def rotation_table(length, head_width, device):
    """cos and sin of position * frequency, [length, head_width / 2], in float32 throughout."""
    exponent = torch.arange(0, head_width, 2, dtype=torch.float32, device=device) / head_width
    frequency = 1.0 / (10000.0 ** exponent)
    angle = torch.arange(length, dtype=torch.float32, device=device).unsqueeze(1) * frequency
    return angle.cos(), angle.sin()


def rotate(u, cos, sin):
    """Rotate consecutive pairs of the last axis by the angle of their position."""
    first, second = u.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.joint_projection = nn.Linear(width, 3 * width)
        self.output_projection = nn.Linear(width, width)

    def forward(self, x, mask, rotation):
        # [B, L, 3 * H * d] -> queries, keys, values of [B, H, L, d]
        joint = self.joint_projection(x).unflatten(-1, (3, self.heads, -1))
        query, key, value = joint.permute(2, 0, 3, 1, 4).unbind(0)
        query, key = rotate(query, *rotation), rotate(key, *rotation)
        keys = None if mask is None else mask[:, None, None, :]     # padding is never attended to
        # In training the weights are thinned after the softmax; the routine would do so in any mode.
        mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=keys,
                                               dropout_p=self.dropout if self.training else 0.0)
        return self.output_projection(mixed.transpose(1, 2).flatten(2))


class TransformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, taps = config.model_width, config.block_conv_taps
        self.pre_attention_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.attention = Attention(width, config.attention_heads, config.dropout_rate)
        self.pre_conv_norm = nn.LayerNorm(width)
        self.time_conv = nn.Conv1d(width, width, taps, padding=taps // 2, groups=width)
        self.feed_in = nn.Linear(width, config.block_inner_width)
        self.feed_out = nn.Linear(config.block_inner_width, width)

    def forward(self, x, mask, rotation):
        x = masked(x + self.dropout(self.attention(self.pre_attention_norm(x), mask, rotation)), mask)
        # The normalisation gives padding non-zero values; they must not leak through the convolution.
        y = over_time(self.time_conv, masked(self.pre_conv_norm(x), mask))
        y = self.feed_out(self.dropout(F.gelu(self.feed_in(y))))
        return masked(x + self.dropout(y), mask)


class Transformer(nn.Module):
    def __init__(self, config, layers, loops=1):
        super().__init__()
        self.head_width = config.head_width
        self.loops = int(loops)
        self.layers = nn.ModuleList(TransformerLayer(config) for _ in range(layers))
        self.output_norm = nn.LayerNorm(config.model_width)
        if self.loops > 1:
            self.loop_in = nn.Linear(config.model_width, config.model_width, bias=False)
            self.loop_step = nn.Embedding(self.loops, config.model_width)
            self.loop_norm = nn.LayerNorm(config.model_width)

    def forward(self, x, mask=None):
        rotation = rotation_table(x.shape[1], self.head_width, x.device)
        if self.loops <= 1:
            for layer in self.layers:
                x = layer(x, mask, rotation)
            return masked(self.output_norm(x), mask)
        x0 = self.loop_in(x)
        h = x
        for t in range(self.loops):
            step_e = self.loop_step.weight[t]
            h = masked(h + step_e, mask) if t == 0 else masked(self.loop_norm(h + x0 + step_e), mask)
            for layer in self.layers:
                h = layer(h, mask, rotation)
        return masked(self.output_norm(h), mask)


# --- stages ---------------------------------------------------------------------------

class TextStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.model_width
        self.symbol_table = table_with_empty_row(config.symbol_count, width)
        self.stress_table = nn.Embedding(STRESS_LEVELS, width)
        self.voice_table = nn.Embedding(len(config.voice_names), width)
        if config.style_names:
            self.style_table = table_with_empty_row(len(config.style_names) + 1, width)
        self.transformer = Transformer(config, config.text_blocks, loops=config.text_loops)

    def forward(self, ids, stress, voice, style, strength, mask=None):
        x = self.symbol_table(ids) + self.stress_table(stress) + per_row(self.voice_table, voice)
        if style is not None:
            x = x + style_vector(self.style_table, style, strength)
        return self.transformer(masked(x, mask), mask)


class FocusStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mark_table = table_with_empty_row(2, config.model_width)
        self.scorer_hidden = nn.Linear(config.model_width, config.timing_width)
        self.scorer_output = nn.Linear(config.timing_width, 1)

    def scores(self, h):
        h = F.dropout(h, SCORER_DROPOUT, self.training)
        return self.scorer_output(F.gelu(self.scorer_hidden(h))).squeeze(-1)

    def forward(self, h, marks, mask=None):
        return h + masked(self.mark_table(marks), mask)


def choose_focus_words(scores, sounding, closing, lengths):
    """Marks [B, N]: 1 on the symbols of the best-scored word of every sentence of two or more words."""
    marks = torch.zeros(scores.shape, dtype=torch.long, device=scores.device)
    for row in range(scores.shape[0]):
        sentence, start = [], None      # words of the open sentence as (first symbol, one past the last)

        def close_sentence():
            if len(sentence) >= 2:
                means = torch.stack([scores[row, a:b].mean() for a, b in sentence])
                a, b = sentence[int(means.argmax())]    # argmax returns the earliest of equal values
                marks[row, a:b] = 1
            sentence.clear()

        length = int(lengths[row])
        row_sounding, row_closing = sounding[row].tolist(), closing[row].tolist()
        for n in range(length + 1):
            if n < length and row_sounding[n]:
                start = n if start is None else start
                continue
            if start is not None:
                sentence.append((start, n))
                start = None
            if n == length or (row_closing[n] and sentence):
                close_sentence()
    return marks


class TimingStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.timing_width
        self.first_conv = nn.Conv1d(config.model_width, width, 3, padding=1)
        self.first_norm = nn.LayerNorm(width)
        self.second_conv = nn.Conv1d(width, width, 3, padding=1)
        self.second_norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 2)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, h, mask=None):
        """[B, N, 2]: log-length and presence logit. The activation comes before the
        normalisation and only the first block is masked: the weights were trained so."""
        u = over_time(self.first_conv, masked(h, mask))
        u = masked(self.dropout(self.first_norm(F.gelu(u))), mask)
        u = over_time(self.second_conv, u)
        u = self.dropout(self.second_norm(F.gelu(u)))
        return masked(self.readout(u), mask)


def frame_counts(timing, sounding, speed, mask=None, exact=True):
    """Integer frames per symbol. A sounding symbol always gets at least one frame;
    any other symbol gets frames only when its presence logit is positive."""
    length = timing[..., 0].clamp(0.0, math.log(LONGEST_SYMBOL_FRAMES + 1))
    # exact=False is the arithmetic of the exported graph, which has no expm1.
    frames = torch.expm1(length) if exact else torch.exp(length) - 1.0
    frames = torch.round(frames / speed).clamp(min=1.0).long()
    counts = torch.where(sounding | (timing[..., 1] > 0), frames, torch.zeros_like(frames))
    return counts if mask is None else counts * mask


def frame_layout(counts, length=None):
    """(end of every symbol [B, N], symbol of every frame [B, T], frame mask [B, T]) for integer frame counts.

    The symbol of a frame is the first one that ends after it; padding frames get a valid dummy.
    """
    ends = counts.cumsum(1)
    totals = ends[:, -1]
    frame = torch.arange(int(totals.max()) if length is None else length, device=counts.device).unsqueeze(0)
    source = torch.searchsorted(ends, frame.expand(counts.shape[0], -1).contiguous(), right=True)
    return ends, source.clamp(max=counts.shape[1] - 1), frame < totals.unsqueeze(1)


def focus_regions(marks, closing, mask=None):
    """Map binary focus [B, N] (0/1) -> 3-way regions [B, N]: 0=pre/none, 1=focused word, 2=post-focal."""
    active = marks > 0 if mask is None else ((marks > 0) & mask)
    cf = active.long().cumsum(dim=1)
    prev_cf = F.pad(cf[:, :-1], (1, 0), value=0)
    is_start = F.pad(closing[:, :-1], (1, 0), value=True)
    idx = torch.arange(marks.shape[1], device=marks.device).unsqueeze(0).expand_as(marks)
    start_idx = torch.where(is_start, idx, torch.zeros_like(idx)).cummax(dim=1).values
    base_cf = prev_cf.gather(1, start_idx)
    seen = (cf - base_cf) > 0
    post = seen & ~closing if mask is None else (seen & mask & ~closing)
    regions = torch.where(active, torch.ones_like(marks), torch.where(post, torch.full_like(marks, 2), torch.zeros_like(marks)))
    return regions if mask is None else regions * mask.long()


class FrameStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.model_width
        self.voice_table = nn.Embedding(len(config.voice_names), width)
        if config.style_names:
            self.style_table = table_with_empty_row(len(config.style_names) + 1, width)
        if config.has_focus_word and config.prosody_focus:
            self.focus_table = table_with_empty_row(3, width)
        self.position_projection = nn.Linear(3, width)

    def forward(self, h, counts, ends, source, voice, style, strength, frame_mask=None, frame_focus=None, focus_strength=1.0):
        """Repeat symbol states over their frames. ``source`` [B, T] is the symbol of every frame."""
        frame = torch.arange(source.shape[1], device=source.device).unsqueeze(0)
        own = counts.gather(1, source)
        held = own.clamp(min=1).to(h.dtype)
        position = (frame - (ends.gather(1, source) - own)).to(h.dtype)
        along = (position + 0.5) / held
        features = torch.stack((along, 1.0 - along, torch.log1p(held) / 4.0), dim=-1)
        e = h.gather(1, source.unsqueeze(-1).expand(-1, -1, h.shape[-1])) + self.position_projection(features)
        e = e + per_row(self.voice_table, voice)
        if style is not None:
            e = e + style_vector(self.style_table, style, strength)
        if frame_focus is not None and hasattr(self, "focus_table"):
            ff_vec = self.focus_table(frame_focus)
            e = e + (ff_vec * focus_strength if focus_strength != 1.0 else ff_vec)
        return masked(e, frame_mask)


class ProsodyStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.model_width
        if config.style_names and config.style_film:
            self.style_film = nn.Linear(width, 2 * width, bias=False)
            nn.init.zeros_(self.style_film.weight)
        self.transformer = Transformer(config, config.prosody_blocks, loops=config.prosody_loops)
        self.readout = nn.Linear(width, 3)
        if config.has_focus_word and config.prosody_focus:
            self.focus_delta = table_with_empty_row(3, 3)
            nn.init.zeros_(self.focus_delta.weight)

    def forward(self, e, frame_mask=None, style_vec=None, frame_focus=None, focus_strength=1.0):
        if style_vec is not None and hasattr(self, "style_film"):
            e = apply_film(e, style_vec, self.style_film, frame_mask)
        g = self.transformer(e, frame_mask)
        prosody = self.readout(g)
        if frame_focus is not None and hasattr(self, "focus_delta"):
            delta = self.focus_delta(frame_focus).to(prosody.dtype)
            if focus_strength != 1.0:
                delta = delta * focus_strength
            delta = torch.stack((delta[..., 0], torch.zeros_like(delta[..., 1]), delta[..., 2]), dim=-1)
            prosody = prosody + delta
        return g, masked(prosody, frame_mask)


def voice_vowels(prosody, where):
    """Raise the voicing logit to a clearly voiced value on the frames selected by ``where``."""
    pitch, voicing, energy = prosody.unbind(-1)
    voicing = torch.where(where, voicing.clamp(min=VOICED_VOWEL_LOGIT), voicing)
    return torch.stack((pitch, voicing, energy), dim=-1)


def scale_pitch_range(prosody, pitch_range, frame_mask=None):
    """Stretch the pitch around its mean over the voiced frames of each row."""
    pitch, voicing, energy = prosody.unbind(-1)
    voiced = voicing > 0
    if frame_mask is not None:
        voiced = voiced & frame_mask
    voiced = voiced.to(pitch.dtype)
    mean = ((pitch * voiced).sum(1) / voiced.sum(1).clamp(min=1.0)).unsqueeze(1)
    pitch = mean + (pitch - mean) * pitch_range
    return masked(torch.stack((pitch, voicing, energy), dim=-1), frame_mask)


def conditioning(prosody, pitch_shift):
    """The triple the acoustic stage sees and the one the mel stage sees; only the latter is shifted."""
    pitch, voicing, energy = prosody.unbind(-1)
    flag = (voicing > 0).to(pitch.dtype)
    energy = energy.clamp(*ENERGY_BOUNDS)
    plain = torch.stack((pitch.clamp(*PITCH_BOUNDS), flag, energy), dim=-1)
    shifted = torch.stack(((pitch + pitch_shift).clamp(*PITCH_BOUNDS), flag, energy), dim=-1)
    return plain, shifted


class AcousticStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.model_width
        self.condition_projection = nn.Linear(3, width)
        if config.acoustic_voices:
            self.voice_table = nn.Embedding(len(config.voice_names), width)
            nn.init.zeros_(self.voice_table.weight)
        if config.style_names and config.style_film:
            self.style_film = nn.Linear(width, 2 * width, bias=False)
            nn.init.zeros_(self.style_film.weight)
        self.transformer = Transformer(config, config.acoustic_blocks)

    def forward(self, g, condition, frame_mask=None, voice=None, style_vec=None):
        x = g + self.condition_projection(condition)
        if voice is not None and hasattr(self, "voice_table"):
            x = x + per_row(self.voice_table, voice)
        x = masked(x, frame_mask)
        if style_vec is not None and hasattr(self, "style_film"):
            x = apply_film(x, style_vec, self.style_film, frame_mask)
        return self.transformer(x, frame_mask)


class ConvBranch(nn.Module):
    """Residual branch of the mel and wave stages: per-channel conv, norm, feed-forward."""

    def __init__(self, width, epsilon, gain=False):
        super().__init__()
        if gain:
            self.branch_gain = nn.Parameter(torch.ones(width))
        self.time_conv = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.post_conv_norm = nn.LayerNorm(width, eps=epsilon)
        self.feed_in = nn.Linear(width, 3 * width)
        self.feed_out = nn.Linear(3 * width, width)

    def forward(self, x):
        y = self.post_conv_norm(over_time(self.time_conv, x))
        return self.feed_out(F.gelu(self.feed_in(y)))


class MelStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.mel_stage_width
        self.input_projection = nn.Linear(config.model_width + 3, width)
        self.layers = nn.ModuleList(ConvBranch(width, 1e-5) for _ in range(config.mel_stage_blocks))
        self.output_norm = nn.LayerNorm(width)
        self.band_projection = nn.Linear(width, config.mel_band_count)

    def forward(self, acoustic, condition, frame_mask=None):
        m = masked(self.input_projection(torch.cat((acoustic, condition), dim=-1)), frame_mask)
        for layer in self.layers:
            m = masked(m + layer(m), frame_mask)
        return self.band_projection(self.output_norm(m))    # padding frames are left as they come out


class WaveStage(nn.Module):
    EPSILON = 1e-6      # this stage was trained with its own value

    def __init__(self, config):
        super().__init__()
        width = config.wave_stage_width
        self.fft_size, self.shift, self.bins = config.wave_fft_size, config.frame_shift_samples, config.wave_bins
        self.input_conv = nn.Conv1d(config.mel_band_count, width, 7, padding=3)
        self.input_norm = nn.LayerNorm(width, eps=self.EPSILON)
        self.layers = nn.ModuleList(ConvBranch(width, self.EPSILON, gain=True) for _ in range(config.wave_stage_blocks))
        self.output_norm = nn.LayerNorm(width, eps=self.EPSILON)
        self.bin_projection = nn.Linear(width, 2 * self.bins)
        # Not stored in checkpoints: it follows from the FFT size.
        self.register_buffer("window", torch.hann_window(self.fft_size, periodic=True), persistent=False)

    def forward(self, mel):
        """Log-mel [B, T, bands] -> magnitude and phase of every STFT bin, [B, T, bins] each."""
        u = self.input_norm(over_time(self.input_conv, mel))
        for layer in self.layers:
            u = u + layer.branch_gain * layer(u)
        log_magnitude, phase = self.bin_projection(self.output_norm(u)).split(self.bins, dim=-1)
        return log_magnitude.exp().clamp(max=MAGNITUDE_CAP), phase

    def render(self, mel):
        """Waveform of one row from its own frames [T, bands]: (T - 1) * shift samples."""
        if mel.shape[0] <= 1:
            return mel.new_zeros(0)
        magnitude, phase = self(mel.unsqueeze(0))
        spectrum = torch.polar(magnitude, phase).transpose(1, 2)
        return torch.istft(spectrum, self.fft_size, hop_length=self.shift, win_length=self.fft_size,
                           window=self.window, center=True)[0]

    def waveforms(self, mel, keep=None):
        """Waveforms of padded rows [B, T, bands] -> [B, (T - 1) * shift], open to gradients (the pass
        a trainer of this stage makes). ``keep`` is a slice of frames: the network sees all of
        them and only the kept ones are rendered, so a stretch can be given context on both sides.
        """
        u = self.input_norm(over_time(self.input_conv, mel))
        for layer in self.layers:
            u = u + layer.branch_gain * layer(u)
        u = self.output_norm(u)
        log_magnitude, phase = self.bin_projection(u if keep is None else u[:, keep]).split(self.bins, dim=-1)
        spectrum = torch.polar(log_magnitude.exp().clamp(max=MAGNITUDE_CAP), phase).transpose(1, 2)
        return torch.istft(spectrum, self.fft_size, hop_length=self.shift, win_length=self.fft_size,
                           window=self.window, center=True)


# --- the whole network ---------------------------------------------------------------

def seeded_noise(sample_counts, seed):
    """Noise for the source-filter method, [B, longest]: every row has its own stream, drawn at
    the row's own length on the CPU, so batching and padding never change a row's audio."""
    return torch.nn.utils.rnn.pad_sequence(
        [torch.randn(int(count), generator=torch.Generator().manual_seed(seed + row))
         for row, count in enumerate(sample_counts)], batch_first=True)


def _in_range(value, bounds):
    return math.isfinite(value) and bounds[0] <= value <= bounds[1]


class Network(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.text_stage = TextStage(config)
        if config.has_focus_word:
            self.focus_stage = FocusStage(config)
        self.timing_stage = TimingStage(config)
        self.frame_stage = FrameStage(config)
        self.prosody_stage = ProsodyStage(config)
        self.acoustic_stage = AcousticStage(config)
        if config.source_filter:
            self.source_filter_stage = SourceFilterStage(config)
        else:
            mel_stage = MelStage(config)
            self.mel_stage = (
                FlowMelStage(config.model_width, mel_stage, bands=config.mel_band_count, small=config.flow_small)
                if config.flow_head else mel_stage
            )
            self.wave_stage = WaveStage(config)

        def symbol_class(ids):
            return torch.tensor([n in ids for n in range(config.symbol_count)])

        # Symbol classes follow from the inventory and are rebuilt here, never stored.
        self.register_buffer("sounding", symbol_class(SOUNDING_IDS), persistent=False)
        self.register_buffer("vowel", symbol_class(VOWEL_IDS), persistent=False)
        self.register_buffer("closing", symbol_class(CLOSING_IDS), persistent=False)
        voiced = [True] + [name not in config.voiceless_style_names for name in config.style_names]
        self.register_buffer("style_voices_vowels", torch.tensor(voiced), persistent=False)
        self.eval()

    @property
    def has_styles(self):
        return bool(self.config.style_names)

    @property
    def has_focus(self):
        return self.config.has_focus_word

    def _validate(self, ids, stress, lengths, voice, style, style_strength, speed, pitch_shift, pitch_range, focus,
                  focus_strength=1.0):
        config = self.config
        if ids.dim() != 2 or stress.shape != ids.shape:
            raise ValueError("symbol ids and stress ids must be two matrices [rows, symbols] of one shape")
        rows, symbols = ids.shape
        if lengths.shape != (rows,) or voice.shape != (rows,):
            raise ValueError("lengths and voice ids must hold one value per row")
        if symbols > config.symbol_limit:
            raise ValueError(f"{symbols} symbols in an utterance, the limit is {config.symbol_limit}")
        if rows and (int(lengths.min()) < 1 or int(lengths.max()) > symbols):
            raise ValueError("every length must be between 1 and the number of symbols")
        if style is not None:
            if style.ndim == 2:
                if style.shape != (rows, len(config.style_names) + 1):
                    raise ValueError(f"style weights must have shape [rows, {len(config.style_names) + 1}]")
            else:
                if style.shape != (rows,):
                    raise ValueError("style ids must hold one value per row")
                if rows and (int(style.min()) < 0 or int(style.max()) > len(config.style_names)):
                    raise ValueError(f"style ids must be between 0 and {len(config.style_names)}")
        if not _in_range(style_strength, STYLE_STRENGTH_RANGE):
            raise ValueError(f"style strength {style_strength} is outside {STYLE_STRENGTH_RANGE}")
        if not _in_range(focus_strength, FOCUS_STRENGTH_RANGE):
            raise ValueError(f"focus strength {focus_strength} is outside {FOCUS_STRENGTH_RANGE}")
        if torch.is_tensor(speed):
            if speed.shape != ids.shape:
                raise ValueError("a speed per symbol must have the shape of the symbol ids")
            if not bool(torch.isfinite(speed).all()) or float(speed.min()) < SPEED_RANGE[0] or float(speed.max()) > SPEED_RANGE[1]:
                raise ValueError(f"a speed per symbol is outside {SPEED_RANGE}")
        elif not _in_range(speed, SPEED_RANGE):
            raise ValueError(f"speed {speed} is outside {SPEED_RANGE}")
        if not math.isfinite(pitch_shift):
            raise ValueError("pitch shift must be finite")
        if not _in_range(pitch_range, PITCH_RANGE_RANGE):
            raise ValueError(f"pitch range {pitch_range} is outside {PITCH_RANGE_RANGE}")
        if focus is not None:
            if not self.has_focus:
                raise ValueError("this model has no focus stage and takes no focus marks")
            if focus.shape != ids.shape:
                raise ValueError("focus marks must have the shape of the symbol ids")

    @torch.no_grad()
    def forward(self, ids, stress, lengths, voice, style=None, style_strength=1.0, speed=1.0, pitch_shift=0.0,
                pitch_range=1.0, focus=None, voiced_vowels=True, seed=0, focus_strength=1.0):
        """Padded rows of symbols -> (waveform [B, S], sample counts [B], Diagnostics).

        ``style`` is either style indices [B] (0: none) or a float weight matrix [B, 1 + styles] for mixing.
        ``speed`` is one number for the call or a tensor [B, N] with a factor for every symbol:
        each symbol's predicted frames are divided by its own factor.
        ``seed`` selects the noise of the source-filter or flow-matching method.
        """
        style_strength = float(style_strength)
        focus_strength = float(focus_strength)
        speed = speed.to(ids.device, torch.float32) if torch.is_tensor(speed) else float(speed)
        pitch_shift, pitch_range = float(pitch_shift), float(pitch_range)
        self._validate(ids, stress, lengths, voice, style, style_strength, speed, pitch_shift, pitch_range, focus,
                       focus_strength)
        if style is not None and not self.has_styles:
            style = None    # validated to be all zeros: no style
        config = self.config
        rows, symbols = ids.shape
        mask = torch.arange(symbols, device=ids.device).unsqueeze(0) < lengths.unsqueeze(1)

        h = self.text_stage(ids, stress, voice, style, style_strength, mask)
        sounding = self.sounding[ids]
        marks = torch.zeros_like(ids)
        regions = None
        if self.has_focus:
            marks = focus if focus is not None else choose_focus_words(
                self.focus_stage.scores(h), sounding, self.closing[ids], lengths)
            h = self.focus_stage(h, marks, mask)
            if config.prosody_focus:
                regions = focus_regions(marks, self.closing[ids], mask)

        counts = frame_counts(self.timing_stage(h, mask), sounding, speed, mask)
        totals = counts.sum(1)
        if int(totals.min()) < 1:
            raise ValueError("an utterance without a single frame")
        if int(totals.max()) > config.frame_limit:
            raise TooManyFrames(f"{int(totals.max())} frames in an utterance, the limit is {config.frame_limit}")

        ends, source, frame_mask = frame_layout(counts)
        frame_focus = regions.gather(1, source) * frame_mask.long() if regions is not None else None
        style_vec = style_vector(self.frame_stage.style_table, style, style_strength) if (style is not None and config.style_film) else None
        e = self.frame_stage(h, counts, ends, source, voice, style, style_strength, frame_mask,
                             frame_focus=frame_focus, focus_strength=focus_strength)
        g, prosody = self.prosody_stage(e, frame_mask, style_vec=style_vec, frame_focus=frame_focus,
                                        focus_strength=focus_strength)
        if voiced_vowels:
            where = self.vowel[ids].gather(1, source) & frame_mask
            if style is not None:
                if style.ndim == 2:
                    silent = [i for i, voiced in enumerate(self.style_voices_vowels.tolist()) if not voiced]
                    if silent:
                        is_voiceless = style[:, silent].sum(dim=1) * style_strength >= 0.3
                        where = where & (~is_voiceless).unsqueeze(1)
                else:
                    where = where & self.style_voices_vowels[style].unsqueeze(1)
            prosody = voice_vowels(prosody, where)
        if pitch_range != 1.0:
            prosody = scale_pitch_range(prosody, pitch_range, frame_mask)
        plain, shifted = conditioning(prosody, pitch_shift)
        acoustic = self.acoustic_stage(g, plain, frame_mask, voice=voice, style_vec=style_vec)
        diagnostics = Diagnostics(counts, prosody, frame_mask, marks)
        if config.source_filter:
            # Here the shift transposes the pulse train exactly; the acoustic stage saw the unshifted pitch.
            sample_counts = totals * config.frame_shift_samples
            noise = seeded_noise(sample_counts, seed).to(ids.device)
            waveform = self.source_filter_stage(acoustic, self.pitch_hz(prosody[..., 0] + pitch_shift), totals, noise)
            return waveform, sample_counts, diagnostics

        mel = self.mel_stage(acoustic, shifted, frame_mask, seed=seed) if config.flow_head else self.mel_stage(acoustic, shifted, frame_mask)
        # Every row is rendered on its own frames, so padding never touches its audio.
        waves = [self.wave_stage.render(mel[row, :int(totals[row])]) for row in range(rows)]
        sample_counts = (totals - 1).clamp(min=0) * config.frame_shift_samples
        waveform = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
        return waveform, sample_counts, diagnostics

    def pitch_hz(self, pitch):
        """The frequency the pulse train follows for a pitch value of the prosody channel."""
        config = self.config
        return (config.pitch_unit_hz * torch.exp(pitch)).clamp(config.pitch_floor_hz, config.pitch_ceiling_hz)

    def _check_batch(self, batch, tests):
        """The input checks of a training batch. Those that need values back from the device
        are made only with ``tests``: the data layer has validated every row already."""
        config, ids = self.config, batch["symbol_ids"]
        rows, symbols = ids.shape
        style, strengths = batch.get("style_ids"), batch.get("style_strengths")
        if batch["stress_ids"].shape != ids.shape or batch["frame_counts"].shape != ids.shape:
            raise ValueError("symbol ids, stress ids and frame counts must have one shape [rows, symbols]")
        if batch["symbols_per_row"].shape != (rows,) or batch["voice_ids"].shape != (rows,):
            raise ValueError("lengths and voice ids must hold one value per row")
        if symbols > config.symbol_limit:
            raise ValueError(f"{symbols} symbols in an utterance, the limit is {config.symbol_limit}")
        if any(value is not None and value.shape != (rows,) for value in (style, strengths)):
            raise ValueError("style ids and style strengths must hold one value per row")
        if self.has_focus and batch.get("focus_marks") is None:
            raise ValueError("a model with the focus stage is trained with focus marks")
        if not tests:
            return
        lengths, counts = batch["symbols_per_row"], batch["frame_counts"]
        if int(lengths.min()) < 1 or int(lengths.max()) > symbols:
            raise ValueError("every length must be between 1 and the number of symbols")
        if style is not None and (int(style.min()) < 0 or int(style.max()) > len(config.style_names)):
            raise ValueError(f"style ids must be between 0 and {len(config.style_names)}")
        padding = torch.arange(symbols, device=ids.device).unsqueeze(0) >= lengths.unsqueeze(1)
        totals = counts.sum(1)
        if int(counts.min()) < 0 or bool((counts * padding).any()) or int(totals.min()) < 1:
            raise ValueError("frame counts must not be negative, must be zero on padding and give every row a frame")
        if int(totals.max()) > config.frame_limit:
            raise TooManyFrames(f"{int(totals.max())} frames in an utterance, the limit is {config.frame_limit}")
        if not torch.equal(totals, batch["frames_per_row"]):
            raise ValueError("the frame counts of a row do not sum to its number of frames")

    def recorded_pass(self, batch, recorded_share, recorded=None, tests=True):
        """The stages up to the acoustic one on a training batch, in the module's current mode.

        Frames, focus marks and style strengths are the recording's. Each row's acoustic stage
        sees the recorded prosody with probability ``recorded_share`` and otherwise the model's
        own prediction, exactly as at inference and as a constant; ``recorded`` [B] fixes the
        choice instead of drawing it.
        """
        self._check_batch(batch, tests)
        ids, voice, counts = batch["symbol_ids"], batch["voice_ids"], batch["frame_counts"]
        style = batch.get("style_ids") if self.has_styles else None
        strength = batch.get("style_strengths")
        strength = 1.0 if strength is None else strength.view(-1, 1, 1)    # each recording carries its own
        mask = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0) < batch["symbols_per_row"].unsqueeze(1)

        h = self.text_stage(ids, batch["stress_ids"], voice, style, strength, mask)
        scores = None
        regions = None
        if self.has_focus:
            # The scorer learns from the states without shaping them; the recorded marks are applied, not its choice.
            scores = self.focus_stage.scores(h.detach()).float()
            h = self.focus_stage(h, batch["focus_marks"], mask)
            if self.config.prosody_focus:
                regions = focus_regions(batch["focus_marks"], self.closing[ids], mask)
        timing = self.timing_stage(h, mask).float()

        ends, source, frame_mask = frame_layout(counts, batch["mel_frames"].shape[1])
        frame_focus = regions.gather(1, source) * frame_mask.long() if regions is not None else None
        style_vec = style_vector(self.frame_stage.style_table, style, strength) if (style is not None and self.config.style_film) else None
        e = self.frame_stage(h, counts, ends, source, voice, style, strength, frame_mask, frame_focus=frame_focus)
        g, prosody = self.prosody_stage(e, frame_mask, style_vec=style_vec, frame_focus=frame_focus)
        prosody = prosody.float()

        if recorded is None:
            recorded = torch.rand(ids.shape[0], device=ids.device) < recorded_share
        # The recording's triple is used as it is; the model's own is the clamped, thresholded one of inference.
        own, _ = conditioning(prosody.detach(), 0.0)
        condition = torch.where(recorded.view(-1, 1, 1), batch["prosody_frames"], own)
        acoustic = self.acoustic_stage(g, condition.to(g.dtype), frame_mask, voice=voice, style_vec=style_vec)
        return RecordedPass(mask, frame_mask, ends[:, -1], scores, h, timing, g, prosody, recorded, condition,
                            acoustic)
