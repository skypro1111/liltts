"""What a batch costs: the forward pass of training, its loss terms and its monitors."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .network import Network, RecordedPass, frame_counts
from .spectral import spectral_distances

# Term keys are data: they are the keys of --loss-weights, of the recipe and of the log.
DEFAULT_WEIGHTS = {"timing": 1.0, "pause_presence": 1.0, "pitch_contour": 2.0, "pitch_variation": 2.0,
                   "voiced_flag": 1.0, "loudness": 1.0, "loudness_variation": 0.0, "auxiliary_mel": 2.0,
                   "spectrum": 2.0, "mel_bands": 10.0}
FOCUS_TERM = "focus"                # weighs 1 unless the weights name it
TERMS = tuple(DEFAULT_WEIGHTS) + (FOCUS_TERM,)
UNRELIABLE_PITCH_WEIGHT = 0.1       # interpolated stretches only keep the curve continuous
SPREAD_FRAMES = 10                  # a row's pitch spread needs this many voiced, reliable frames
ENERGY_WINDOWS = (11, 25)           # frames
SEMITONES_PER_UNIT = 12.0 / math.log(2.0)

# The positions of the model-side tensors in a stored optimiser state follow this order of name prefixes.
_ORDER = ("model.text_stage.symbol_table.", "model.text_stage.stress_table.", "model.text_stage.voice_table.",
          "model.text_stage.transformer.", "model.timing_stage.first_conv.", "model.timing_stage.second_conv.",
          "model.timing_stage.first_norm.", "model.timing_stage.second_norm.", "model.timing_stage.readout.",
          "model.frame_stage.voice_table.", "model.frame_stage.position_projection.", "model.prosody_stage.",
          "model.acoustic_stage.", "model.text_stage.style_table.", "model.frame_stage.style_table.",
          "model.focus_stage.", "model.source_filter_stage.", "auxiliary_mel_readout.")


class ModelSide(nn.Module):
    """Everything the main optimiser updates: the acoustic model and a linear read-out of mel
    frames from its acoustic states, which exists only to give those states a direct target."""

    def __init__(self, config):
        super().__init__()
        if not config.source_filter:
            raise ValueError("the trainer fits the acoustic model through the source-filter stage only")
        self.model = Network(config)
        self.auxiliary_mel_readout = nn.Linear(config.model_width, config.analysis_mel_bands)
        # A run starts with empty style and focus tables: a model that gains styles or the focus
        # stage behaves exactly as before until it has learned them.
        model = self.model
        tables = [model.focus_stage.mark_table] if model.has_focus else []
        tables += [model.text_stage.style_table, model.frame_stage.style_table] if model.has_styles else []
        with torch.no_grad():
            for table in tables:
                table.weight.zero_()

    def ordered(self):
        """(name, tensor) pairs in the order optimiser states are stored in."""
        def rank(item):
            return next(n for n, prefix in enumerate(_ORDER) if item[0].startswith(prefix))

        return sorted(self.named_parameters(), key=rank)        # stable: the modules' own order inside a prefix


@dataclass
class Draws:
    """Random choices of an update that a caller may fix; None means "draw it"."""
    recorded: torch.Tensor = None           # [B] bool: rows conditioned on the recording
    phase: torch.Tensor = None              # [B] start phases in radians
    noise: torch.Tensor = None              # [B, T * H]
    excerpt_starts: torch.Tensor = None     # [B, excerpts]


@dataclass
class Outcome:
    loss: torch.Tensor                  # the weighted sum of the terms
    values: dict                        # terms, then monitors, as detached scalars
    waveform: torch.Tensor              # [B, T * H], attached to the graph
    reconstruction: torch.Tensor        # the weighted spectrum and mel terms alone
    states: RecordedPass
    spectrum_by_resolution: list


def weighted_mean(values, weights):
    """One mean over all elements of the batch; never a mean of per-row means."""
    return (values * weights).sum() / weights.sum().clamp(min=1.0)


def row_spread(values, chosen):
    """Deviation of each row's values around their mean over the chosen frames, [B]."""
    count = chosen.sum(1).clamp(min=1.0)
    mean = (values * chosen).sum(1) / count
    return torch.sqrt(((values - mean.unsqueeze(1)) ** 2 * chosen).sum(1) / count + 1e-8)


def windowed_spread(predicted, recorded, frame_mask):
    """(mean difference, mean ratio) of the deviations inside short windows that lie wholly in a row.

    Over a whole utterance the deviation of loudness is that of speech against pauses; in
    short windows it is the liveliness of the speech itself.
    """
    errors, ratios = [], []
    for length in ENERGY_WINDOWS:
        if predicted.shape[1] < length:
            continue
        covered = frame_mask.unfold(1, length, 1).all(-1).float()
        ours, theirs = (torch.sqrt(values.unfold(1, length, 1).var(-1, unbiased=False) + 1e-4)
                        for values in (predicted, recorded))
        errors.append(weighted_mean((ours - theirs).abs(), covered))
        ratios.append(weighted_mean(ours, covered) / weighted_mean(theirs, covered).clamp(min=1e-3))
    zero, used = predicted.new_zeros(()), max(len(errors), 1)
    return sum(errors, zero) / used, sum(ratios, zero) / used


def focus_word_loss(scores, marks, sounding, closing, mask):
    """(cross-entropy of choosing the marked word, share of sentences where it scores highest).

    Counted are the sentences of two or more words of which exactly one is marked (on its first
    symbol). Words are runs of sounding symbols; words with the same number of closing marks
    before them share a sentence. Everything is computed per symbol with scattered sums, so no
    value has to come back from the device.
    """
    rows, symbols = scores.shape
    sounding = sounding & mask
    begins = sounding & ~F.pad(sounding[:, :-1], (1, 0))
    slots = rows * (symbols + 1)                    # every word and sentence number of a row fits in symbols + 1
    offset = torch.arange(rows, device=scores.device).unsqueeze(1) * (symbols + 1)
    word = (begins.long().cumsum(1) + offset).flatten()
    sentence = ((closing & mask).long().cumsum(1) + offset).flatten()

    def gathered(values, index):
        return scores.new_zeros(slots).index_add(0, index, values.flatten().to(scores.dtype))

    value = (gathered(scores * sounding, word) / gathered(sounding, word).clamp(min=1.0))[word]    # its word's mean
    begins, marked = begins.flatten(), (marks != 0).flatten()
    counting = (gathered(begins, sentence) >= 2) & (gathered(begins & marked, sentence) == 1)
    use = begins & counting[sentence]               # one entry per word of a counting sentence
    with torch.no_grad():
        lowest = torch.full_like(value, -math.inf)
        best = scores.new_full((slots,), -math.inf).scatter_reduce(0, sentence, torch.where(use, value, lowest), "amax")
        best = torch.where(counting, best, torch.zeros_like(best))
    # ln(sum(exp)) around the largest value, which is a constant of the differentiation.
    spread = gathered(use * torch.exp(torch.where(use, value - best[sentence], torch.zeros_like(value))), sentence)
    target = gathered(torch.where(use & marked, value, torch.zeros_like(value)), sentence)
    entropy = torch.log(torch.where(counting, spread, torch.ones_like(spread))) + best - target
    count = counting.sum().clamp(min=1)
    hits = counting & (target >= best - 1e-6)
    return (entropy * counting).sum() / count, hits.sum() / count


def training_losses(side, batch, recorded_share, weights, random_phase=True, tests=True, draws=None, mixed=False):
    """Forward pass of the model side on a batch, in its current mode -> Outcome.

    ``recorded_share`` is the probability that a row's acoustic stage is conditioned on the
    recorded prosody. ``tests`` switches the batch checks that wait for the device. ``mixed``
    runs the transformers in reduced precision on a CUDA device.
    """
    model = side.model
    config, draws = model.config, draws or Draws()
    if not config.source_filter:
        raise ValueError("training needs a model with the source-filter waveform stage")
    ids, counts, device = batch["symbol_ids"], batch["frame_counts"], batch["symbol_ids"].device
    recorded, reliable = batch["prosody_frames"], batch["pitch_reliable"]

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed and device.type == "cuda"):
        states = model.recorded_pass(batch, recorded_share, draws.recorded, tests)
        auxiliary = side.auxiliary_mel_readout(states.acoustic_states).float()
        phase = draws.phase
        if phase is None and random_phase:
            phase = 2.0 * math.pi * torch.rand(ids.shape[0], device=device)
        # The pulse train always follows the recorded pitch curve, as the waveform target does.
        waveform = model.source_filter_stage(states.acoustic_states, model.pitch_hz(recorded[..., 0]), states.frames,
                                             draws.noise, phase)
        with torch.no_grad():
            # Free-running frame counts for the monitors: in training mode a second, differently thinned pass.
            free = frame_counts(model.timing_stage(states.symbol_states, states.mask).float(), model.sounding[ids],
                                1.0, states.mask)

    timing, prosody = states.timing, states.prosody
    mask, frame_mask = states.mask, states.frame_mask.float()
    has_frames = counts > 0
    pause_capable = (mask & ~model.sounding[ids]).float()
    pitch_error = (prosody[..., 0] - recorded[..., 0]).abs()
    trusted = frame_mask * recorded[..., 1] * reliable      # real, voiced, reliable frames
    eligible = (trusted.sum(1) >= SPREAD_FRAMES).float()
    spread, recorded_spread = row_spread(prosody[..., 0], trusted), row_spread(recorded[..., 0], trusted)
    energy_spread, energy_ratio = windowed_spread(prosody[..., 2], recorded[..., 2], states.frame_mask)
    mel_target = (batch["mel_frames"] - config.training_mel_offset) / config.training_mel_divisor
    by_resolution, mel = spectral_distances(waveform, batch["waveform"], states.frames * config.frame_shift_samples,
                                            config.sampling_rate_hz)

    terms = {
        # The length is learned only where a symbol has frames; whether a pause exists is the yes/no target below.
        "timing": weighted_mean((timing[..., 0] - torch.log1p(counts.float())) ** 2, (mask & has_frames).float()),
        "pause_presence": weighted_mean(F.binary_cross_entropy_with_logits(timing[..., 1], has_frames.float(),
                                                                           reduction="none"), pause_capable),
        "pitch_contour": weighted_mean(pitch_error,
                                       frame_mask * (reliable + UNRELIABLE_PITCH_WEIGHT * (1.0 - reliable))),
        # A fit to the absolute error alone predicts a flatter melody than people speak.
        "pitch_variation": weighted_mean((spread - recorded_spread).abs(), eligible),
        "voiced_flag": weighted_mean(F.binary_cross_entropy_with_logits(prosody[..., 1], recorded[..., 1],
                                                                        reduction="none"), frame_mask),
        "loudness": weighted_mean((prosody[..., 2] - recorded[..., 2]).abs(), frame_mask),
        "loudness_variation": energy_spread,
        "auxiliary_mel": weighted_mean((auxiliary - mel_target).abs().mean(-1), frame_mask),
        "spectrum": sum(by_resolution) / len(by_resolution),
        "mel_bands": mel,
    }
    monitors = {}
    if model.has_focus:
        terms[FOCUS_TERM], monitors["focus_accuracy"] = focus_word_loss(
            states.focus_scores, batch["focus_marks"], model.sounding[ids], model.closing[ids], mask)
    loss = 0.0
    for key, term in terms.items():
        loss = loss + weights.get(key, 1.0) * term
    reconstruction = weights["spectrum"] * terms["spectrum"] + weights["mel_bands"] * terms["mel_bands"]

    with torch.no_grad():
        frames, predicted = states.frames.float(), free.sum(1).float()
        monitors = {
            "base_loss": loss,
            "recorded_share": states.recorded.float().mean(),
            **monitors,
            "pitch_miss_semitones": SEMITONES_PER_UNIT * weighted_mean(pitch_error, trusted),
            "pitch_variation_ratio": weighted_mean(spread / recorded_spread.clamp(min=1e-3), eligible),
            "loudness_variation_ratio": energy_ratio,
            "voiced_flag_accuracy": weighted_mean(((prosody[..., 1] > 0) == (recorded[..., 1] != 0)).float(),
                                                  frame_mask),
            "pause_presence_accuracy": weighted_mean(((timing[..., 1] > 0) == has_frames).float(), pause_capable),
            "pause_frames_ratio": (free * pause_capable).sum() / (counts * pause_capable).sum().clamp(min=1.0),
            # Means of per-row ratios, unlike everything above.
            "total_frames_ratio": (predicted / frames).mean(),
            "total_frames_miss": ((predicted - frames).abs() / frames).mean(),
        }
    values = {key: value.detach() for key, value in {**terms, **monitors}.items()}
    return Outcome(loss, values, waveform, reconstruction, states, by_resolution)
