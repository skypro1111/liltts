"""One utterance as a traceable computation, and its ONNX export."""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .network import conditioning, frame_counts, scale_pitch_range, style_vector, voice_vowels
from .sourcefilter import EXTRA_SUBFRAMES, LOG_MAGNITUDE_BOUNDS
from .text import FRONTEND_IDENTITY, SYMBOLS, frontend_fingerprint

DEFAULT_OPSET = 17
OUTPUT_NAMES = ("audio", "durations")
NOISE_INPUT, NOISE_AXIS = "noise", "noise_samples"
ENVELOPE_FLOOR = 1e-8
PHASE_STEPS = 1 << 24       # fractions of a cycle carried from frame to frame as integers


def input_names(model):
    names = ("tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range")
    return names + (("style", "style_strength", "style_weights") if model.has_styles else ())


def synthesis_kernel(fft_size):
    """Windowed inverse real FFT as transposed-convolution weights, [fft_size + 2, 1, fft_size]:
    the cosine rows take the real parts of the bins, the sine rows the imaginary parts."""
    bins = fft_size // 2 + 1
    n = torch.arange(fft_size, dtype=torch.float64)
    angle = 2.0 * math.pi * torch.arange(bins, dtype=torch.float64).unsqueeze(1) * n / fft_size
    window = 0.5 * (1.0 - torch.cos(2.0 * math.pi * n / fft_size))
    weight = torch.full((bins, 1), 2.0 / fft_size, dtype=torch.float64)
    weight[0] = weight[-1] = 1.0 / fft_size     # the two bins without a mirror image
    real = window * weight * angle.cos()
    imaginary = -window * weight * angle.sin()
    imaginary[0] = imaginary[-1] = 0.0          # the imaginary parts of those bins do not exist
    return torch.cat((real, imaginary)).unsqueeze(1).float(), (window * window).view(1, 1, -1).float()


def analysis_kernel(fft_size):
    """Windowed real FFT as convolution weights, [fft_size + 2, 1, fft_size]: real parts of the bins, then imaginary."""
    n = torch.arange(fft_size, dtype=torch.float64)
    angle = 2.0 * math.pi * torch.arange(fft_size // 2 + 1, dtype=torch.float64).unsqueeze(1) * n / fft_size
    window = 0.5 * (1.0 - torch.cos(2.0 * math.pi * n / fft_size))
    return torch.cat((window * angle.cos(), -window * angle.sin())).unsqueeze(1).float()


def response_matrices(positions, fft_size):
    """Real and imaginary part of the transform of a unit cepstral coefficient at each of ``positions``,
    [coefficients, fft_size / 2 + 1] each."""
    angle = 2.0 * math.pi * torch.tensor(positions, dtype=torch.float64).unsqueeze(1) \
        * torch.arange(fft_size // 2 + 1, dtype=torch.float64) / fft_size
    return angle.cos().float(), (-angle.sin()).float()


def subframes(values, parts):
    """[1, T, D] -> [1, parts * T + extra, D]: every frame repeated over its sub-frames, the last one held."""
    repeated = values.unsqueeze(2).expand(-1, -1, parts, -1).reshape(1, -1, values.shape[-1])
    return torch.cat((repeated, repeated[:, -1:].expand(-1, EXTRA_SUBFRAMES, -1)), dim=1)


class SourceFilterGraph(nn.Module):
    """The source-filter stage for one unpadded row, in arithmetic an exported graph can hold:
    cepstra become responses through constant matrices, the short-time transforms are
    convolutions, and the pulse train is summed in float32 (a browser runtime has no float64) -
    inside each frame as real numbers, across frames as integer fractions of a cycle, which
    wrap exactly however long the utterance is."""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        cepstra = {"harmonic": (stage.harmonic_fft, list(range(stage.causal))
                                + [stage.harmonic_fft - 1 - i for i in range(stage.anticausal)]),
                   "noise": (stage.noise_fft, list(range(stage.noise_order)))}
        for name, (size, positions) in cepstra.items():
            real, imaginary = response_matrices(positions, size)
            synthesis, envelope = synthesis_kernel(size)
            for part, value in (("real", real), ("imaginary", imaginary), ("analysis", analysis_kernel(size)),
                                ("synthesis", synthesis), ("envelope", envelope)):
                self.register_buffer(f"{name}_{part}", value, persistent=False)
        self.register_buffer("along", torch.arange(stage.shift, dtype=torch.float32) / stage.shift, persistent=False)

    def _response(self, name, cepstrum):
        real = (cepstrum @ getattr(self, f"{name}_real")).clamp(*LOG_MAGNITUDE_BOUNDS).exp()
        imaginary = cepstrum @ getattr(self, f"{name}_imaginary")
        return (real * imaginary.cos()).transpose(1, 2), (real * imaginary.sin()).transpose(1, 2)

    def _shape(self, name, size, signal, response):
        shift = size // 4
        frames = F.conv1d(F.pad(signal, (size // 2, size)).unsqueeze(1), getattr(self, f"{name}_analysis"),
                          stride=shift)
        real, imaginary = frames[:, :size // 2 + 1], frames[:, size // 2 + 1:]
        shaped = torch.cat((real * response[0] - imaginary * response[1],
                            real * response[1] + imaginary * response[0]), dim=1)
        overlapped = F.conv_transpose1d(shaped, getattr(self, f"{name}_synthesis"), stride=shift)
        envelope = F.conv_transpose1d(torch.ones_like(shaped[:, :1]), getattr(self, f"{name}_envelope"), stride=shift)
        # No floor: the envelope is positive on every sample that is kept.
        return (overlapped / envelope)[:, 0, size // 2:size // 2 + signal.shape[1]]

    def pulses(self, f0):
        stage = self.stage
        log_f0 = torch.log(f0.clamp(min=1.0))
        following = torch.cat((log_f0[:, 1:], log_f0[:, -1:]), dim=1)
        frequency = torch.exp(log_f0.unsqueeze(-1) * (1.0 - self.along) + following.unsqueeze(-1) * self.along)
        cycles = torch.cumsum(frequency / stage.rate, dim=-1)       # [1, T, shift], a few cycles at most
        ending = cycles[..., -1]
        carried = torch.round((ending - ending.floor()) * PHASE_STEPS).long()
        offset = ((torch.cumsum(carried, dim=1) - carried) % PHASE_STEPS).to(cycles.dtype) / PHASE_STEPS
        turn = cycles + offset.unsqueeze(-1)
        theta = (2.0 * math.pi * (turn - turn.floor())).reshape(1, -1)
        frequency = frequency.reshape(1, -1)

        harmonics = ((stage.band_limit * stage.rate) / frequency).clamp(min=1.0)
        whole = harmonics.floor()
        denominator = 2.0 * torch.sin(theta / 2.0)
        comb = torch.where(denominator.abs() < 1e-6, whole, torch.sin((whole + 0.5) * theta) / denominator - 0.5)
        return (comb + (harmonics - whole) * torch.cos((whole + 1.0) * theta)) * torch.sqrt(2.0 / harmonics)

    def forward(self, states, f0, noise=None):
        """States [1, T, C] and pitch [1, T] in Hz -> audio [1, T * shift]."""
        stage = self.stage
        pulses = self.pulses(f0)
        noise = torch.randn_like(pulses) if noise is None else noise[:, :pulses.shape[1]]

        values = stage.harmonic_readout(states)
        here = subframes(values, stage.harmonic_parts)
        following = torch.cat((here[:, 1:], here[:, -1:]), dim=1)       # the frame of the next sub-frame
        orders = stage.causal + stage.anticausal
        gains = subframes(values[..., orders:].reshape(1, -1, 1), 1)
        weights = torch.cat((stage.causal_weights, stage.anticausal_weights))
        cepstrum = 0.5 * (here[..., :orders] + following[..., :orders]) * weights
        cepstrum = torch.cat((cepstrum[..., :1] + gains, cepstrum[..., 1:]), dim=-1)
        voiced = self._shape("harmonic", stage.harmonic_fft, pulses, self._response("harmonic", cepstrum))

        values = stage.noise_readout(states)
        gains = subframes(values[..., stage.noise_order:].reshape(1, -1, 1), 1)
        cepstrum = subframes(values, stage.noise_parts)[..., :stage.noise_order] * stage.noise_weights
        cepstrum = torch.cat((cepstrum[..., :1] + gains, cepstrum[..., 1:]), dim=-1)
        unvoiced = self._shape("noise", stage.noise_fft, noise, self._response("noise", cepstrum))
        return voiced + unvoiced


def focus_marks(scores, sounding, closing):
    """The word choice of ``network.choose_focus_words`` for one row, without loops:
    relations between all pairs of symbols stand in for the walk over words."""
    before = torch.cat((torch.zeros_like(sounding[:1]), sounding[:-1]))
    begins = sounding & ~before
    word = begins.long().cumsum(0)
    sentence = closing.long().cumsum(0)
    both = sounding.unsqueeze(0) & sounding.unsqueeze(1)
    same_word = both & (word.unsqueeze(0) == word.unsqueeze(1))
    same_sentence = both & (sentence.unsqueeze(0) == sentence.unsqueeze(1))

    word_mean = (same_word.to(scores.dtype) * scores).sum(1) / same_word.sum(1).clamp(min=1)
    low = torch.full_like(word_mean, -1e30)
    best = torch.where(same_sentence, word_mean.unsqueeze(0), low.unsqueeze(0)).max(1).values
    reaches_best = same_sentence & (word_mean.unsqueeze(0) == best.unsqueeze(1))
    far = torch.full_like(word, 1 << 40)
    first_best = torch.where(reaches_best, word.unsqueeze(0), far.unsqueeze(0)).min(1).values
    words_in_sentence = (same_sentence & begins.unsqueeze(0)).long().sum(1)
    return (sounding & (word == first_best) & (words_in_sentence > 1)).long()


def focus_regions_single(marks, closing):
    """ONNX-friendly ``network.focus_regions`` for one unpadded row [N] (no cummax, no loops)."""
    sent = F.pad(closing[:-1].long(), (1, 0), value=0).cumsum(0)
    idx = torch.arange(marks.shape[0], device=marks.device)
    same_before = (sent.unsqueeze(0) == sent.unsqueeze(1)) & (idx.unsqueeze(1) < idx.unsqueeze(0))
    seen = (((marks > 0).unsqueeze(1) & same_before).long().sum(dim=0)) > 0
    return torch.where(marks > 0, torch.ones_like(marks),
                       torch.where(seen & ~closing, torch.full_like(marks, 2), torch.zeros_like(marks)))


class SingleUtterance(nn.Module):
    """Sections of the network for one unpadded row with tensor-only arithmetic.

    Differences from ``Network.forward``: no validation and no limits, the style is always
    added (id 0 is the zero row), and the inverse STFT is an explicit overlap-add. A
    source-filter model draws its noise inside the graph, or takes it as a last input.
    """

    def __init__(self, model, noise_input=False):
        super().__init__()
        self.model, self.noise_input = model, noise_input
        if model.config.source_filter:
            self.source_filter = SourceFilterGraph(model.source_filter_stage)
        else:
            kernel, envelope_kernel = synthesis_kernel(model.config.wave_fft_size)
            self.register_buffer("kernel", kernel, persistent=False)
            self.register_buffer("envelope_kernel", envelope_kernel, persistent=False)
            if model.config.flow_head:
                gen = torch.Generator().manual_seed(model.mel_stage.seed)
                # Stored as fp16 (~600 KB) so ONNX CPU, WebAssembly and PyTorch share deterministic noise.
                noise = torch.randn(1, model.config.mel_band_count, model.config.frame_limit + 4, generator=gen).half()
                self.register_buffer("flow_noise", noise, persistent=False)

    def forward(self, tokens, stress, voice, speed, pitch_shift, pitch_range, *further):
        """``further``: style id, style strength and style_weights [1, 1 + styles] (for a model with styles),
        then the noise if it is external. When ``style_weights[:, 1:]`` has any non-zero entry it overrides
        ``style`` for continuous emotion mixing; all-zero weights fall back to the discrete ``style`` id."""
        model = self.model
        config = model.config
        noise = further[-1] if self.noise_input else None
        if model.has_styles:
            style, style_strength = further[:2]
            if len(further) >= (4 if self.noise_input else 3):
                style_weights = further[2]
            else:
                style_weights = torch.zeros(1, len(config.style_names) + 1, device=tokens.device, dtype=style_strength.dtype)
            use_weights = style_weights[:, 1:].abs().sum(dim=1, keepdim=True) > 1e-6
            one_hot = F.one_hot(style, num_classes=len(config.style_names) + 1).to(style_weights.dtype)
            eff_style = torch.where(use_weights, style_weights, one_hot)
        else:
            style = style_strength = style_weights = use_weights = eff_style = None

        h = model.text_stage(tokens, stress, voice, eff_style, style_strength)
        sounding = model.sounding[tokens]
        regions = None
        if model.has_focus:
            marks = focus_marks(model.focus_stage.scores(h)[0], sounding[0], model.closing[tokens][0])
            h = model.focus_stage(h, marks.unsqueeze(0))
            if config.prosody_focus:
                regions = focus_regions_single(marks, model.closing[tokens][0]).unsqueeze(0)

        counts = frame_counts(model.timing_stage(h), sounding, speed, exact=False)
        ends = counts.cumsum(1)
        frame = torch.arange(ends[0, -1], device=tokens.device)
        source = (ends.unsqueeze(1) <= frame.view(1, -1, 1)).long().sum(-1)

        frame_focus = regions.gather(1, source) if regions is not None else None
        style_vec = style_vector(model.frame_stage.style_table, eff_style, style_strength) if (eff_style is not None and config.style_film) else None
        e = model.frame_stage(h, counts, ends, source, voice, eff_style, style_strength, frame_focus=frame_focus)
        g, prosody = model.prosody_stage(e, style_vec=style_vec, frame_focus=frame_focus)
        vowels = model.vowel[tokens].gather(1, source)
        if eff_style is not None:
            voiceless = (~model.style_voices_vowels).to(eff_style.dtype)
            mix_voiceless = (eff_style * voiceless.unsqueeze(0)).sum(dim=1) * style_strength >= 0.3
            single_voiceless = ~model.style_voices_vowels[style]
            uw = use_weights.squeeze(1)
            is_voiceless = (uw & mix_voiceless) | ((~uw) & single_voiceless)
            vowels = vowels & (~is_voiceless).unsqueeze(1)
        prosody = scale_pitch_range(voice_vowels(prosody, vowels), pitch_range)
        plain, shifted = conditioning(prosody, pitch_shift)
        acoustic = model.acoustic_stage(g, plain, voice=voice, style_vec=style_vec)
        if config.source_filter:
            # The shift moves the pulse train directly; the acoustic stage saw the unshifted pitch.
            audio = self.source_filter(acoustic, model.pitch_hz(prosody[..., 0] + pitch_shift), noise)
            return audio[0].unsqueeze(0), counts.view_as(tokens)
        if config.flow_head:
            flow_noise = self.flow_noise.to(acoustic.dtype) if noise is None else noise
            mel = model.mel_stage(acoustic, shifted, noise=flow_noise)
        else:
            mel = model.mel_stage(acoustic, shifted)

        magnitude, phase = model.wave_stage(mel)
        spectrum = torch.cat((magnitude * phase.cos(), magnitude * phase.sin()), dim=-1).transpose(1, 2)
        shift, half = config.frame_shift_samples, config.wave_fft_size // 2
        overlapped = F.conv_transpose1d(spectrum, self.kernel, stride=shift)
        envelope = F.conv_transpose1d(torch.ones_like(spectrum[:, :1]), self.envelope_kernel, stride=shift)
        audio = (overlapped / envelope.clamp(min=ENVELOPE_FLOOR))[:, 0, half:-half]
        # Stated so that the graph declares a first axis of exactly 1 for both outputs.
        return audio[0].unsqueeze(0), counts.view_as(tokens)


def example_inputs(model, symbols=24):
    """The inputs the graph is traced with (random ids from a fixed seed, so exports repeat)."""
    generator = torch.Generator().manual_seed(0)
    one = torch.ones(1)
    inputs = (torch.randint(5, len(SYMBOLS), (1, symbols), generator=generator),
              torch.zeros(1, symbols, dtype=torch.long), torch.zeros(1, dtype=torch.long), one, torch.zeros(1), one)
    if model.has_styles:
        weights = torch.zeros(1, len(model.config.style_names) + 1)
        return inputs + (torch.ones(1, dtype=torch.long), one, weights)
    return inputs


def metadata(model):
    config = model.config
    return {"sample_rate": config.sampling_rate_hz, "hop": config.frame_shift_samples,
            "voices": list(config.voice_names), "symbols": list(SYMBOLS), "max_tokens": config.symbol_limit,
            "max_frames": config.frame_limit, "step": getattr(model, "step", None),
            "frontend": FRONTEND_IDENTITY["phonemizer"], "frontend_fingerprint": frontend_fingerprint(),
            "inputs": list(input_names(model)), "outputs": list(OUTPUT_NAMES), "styles": list(config.style_names),
            "speed_per_symbol": True}       # the input "speed" takes one value or one for every symbol


def write_json(path, record):
    Path(path).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def export_onnx(model, path, opset=DEFAULT_OPSET, noise_input=False):
    """Write the graph of one utterance to ``path``; returns its metadata record.

    With ``noise_input`` a source-filter model takes its noise from a further input instead
    of drawing it; the metadata does not list that input.
    """
    if noise_input and not model.config.source_filter:
        raise ValueError("an external noise input exists only for the source-filter waveform method")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = SingleUtterance(model, noise_input).eval()
    device = next(model.parameters()).device
    inputs, names = example_inputs(model), list(input_names(model))
    # "speed" holds one value for the utterance or one per symbol (it divides the frames of every symbol).
    axes = {"tokens": {1: "tokens"}, "stress": {1: "tokens"}, "speed": {0: "one_or_tokens"},
            "audio": {1: "samples"}, "durations": {1: "tokens"}}
    if noise_input:
        generator = torch.Generator().manual_seed(0)
        inputs += (torch.randn(1, model.config.frame_shift_samples * model.config.frame_limit, generator=generator),)
        names.append(NOISE_INPUT)
        axes[NOISE_INPUT] = {1: NOISE_AXIS}
    with torch.no_grad():
        torch.onnx.export(
            module, tuple(value.to(device) for value in inputs), str(path), input_names=names,
            output_names=list(OUTPUT_NAMES), dynamic_axes=axes,
            opset_version=opset, do_constant_folding=True, dynamo=False)    # the tracing exporter
    return metadata(model)
