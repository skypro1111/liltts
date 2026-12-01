"""The source-filter waveform stage: acoustic states and a pitch curve -> audio.

A band-limited pulse train and white noise are each shaped by a filter that changes from
sub-frame to sub-frame, in the short-time Fourier domain, and added. The network predicts
only the two filters, as cepstra; nothing is up-sampled by learned layers.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

LOG_MAGNITUDE_BOUNDS = (-14.0, 6.0)
EXTRA_SUBFRAMES = 3         # cover the half window of zeros appended before filtering
QUIET_HARMONICS, QUIET_NOISE = -1.5, -2.5       # initial log-gains: a fresh model is nearly silent


def cepstral_weights(order, first):
    """Higher coefficients get a smaller range: 1 / (1 + n / 4) for n = first, first + 1, ..."""
    return 1.0 / (1.0 + torch.arange(first, first + order, dtype=torch.float32) / 4.0)


def pulse_train(f0, frames, shift, rate, band_limit, phase=None):
    """A unit-power sum of all harmonics of ``f0`` [B, T] (Hz) below ``band_limit * rate``, [B, T * shift].

    Computed in float64 so the phase stays exact over long utterances; the result is float64
    and runs on through padding (the caller silences it).
    """
    rows, count = f0.shape
    last = (frames - 1).clamp(min=0).unsqueeze(1)
    # A row's last real value is held through its padding frames.
    held = f0.gather(1, torch.minimum(torch.arange(count, device=f0.device).unsqueeze(0), last))
    log_f0 = torch.log(held.double().clamp(min=1.0))
    log_f0 = torch.cat((log_f0, log_f0[:, -1:]), dim=1)

    position = torch.arange(count * shift, dtype=torch.float64, device=f0.device) / shift
    frame = position.floor()
    weight = position - frame
    frame = frame.long()
    frequency = torch.exp(log_f0[:, frame] * (1.0 - weight) + log_f0[:, frame + 1] * weight)
    theta = 2.0 * math.pi * torch.cumsum(frequency / rate, dim=1)
    if phase is not None:
        theta = theta + phase.double().unsqueeze(1)
    theta = torch.remainder(theta, 2.0 * math.pi)

    # The number of harmonics under the limit is a real number; its fraction fades the top one in and out.
    harmonics = ((band_limit * rate) / frequency).clamp(min=1.0)
    whole = harmonics.floor()
    denominator = 2.0 * torch.sin(theta / 2.0)
    # The sum of cos(m * theta) over m = 1 .. whole, in closed form.
    comb = torch.where(denominator.abs() < 1e-7, whole, torch.sin((whole + 0.5) * theta) / denominator - 0.5)
    return (comb + (harmonics - whole) * torch.cos((whole + 1.0) * theta)) * torch.sqrt(2.0 / harmonics)


def response(cepstrum):
    """Complex frequency responses [..., M / 2 + 1] of cepstra laid out over M quefrencies."""
    spectrum = torch.fft.rfft(cepstrum, dim=-1)
    return torch.polar(torch.exp(spectrum.real.clamp(*LOG_MAGNITUDE_BOUNDS)), spectrum.imag)


def shape_signal(signal, responses, size, window):
    """Filter ``signal`` [B, S] with one response per sub-frame, [B, J, size / 2 + 1].

    Half a window of zeros is appended first, so the frames around a row's end are the same
    whether the row stands alone or is padded inside a batch.
    """
    samples, shift = signal.shape[1], size // 4
    spectrum = torch.stft(F.pad(signal, (0, size // 2)), size, hop_length=shift, window=window, center=True,
                          pad_mode="constant", return_complex=True)
    if spectrum.shape[-1] != responses.shape[1]:
        raise ValueError(f"{responses.shape[1]} filter responses for {spectrum.shape[-1]} sub-frames")
    shaped = torch.istft(spectrum * responses.transpose(1, 2), size, hop_length=shift, window=window, center=True,
                         length=samples + size // 2)
    return shaped[:, :samples]


class SourceFilterStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.shift, self.rate, self.band_limit = config.frame_shift_samples, config.sampling_rate_hz, \
            config.source_filter_band_limit
        self.harmonic_fft, self.noise_fft = config.source_filter_harmonic_fft, config.source_filter_noise_fft
        self.causal, self.anticausal = config.source_filter_causal_order, config.source_filter_anticausal_order
        self.noise_order = config.source_filter_noise_order
        self.harmonic_parts = self.shift // config.source_filter_harmonic_shift     # sub-frames per frame
        self.noise_parts = self.shift // config.source_filter_noise_shift
        self.harmonic_readout = nn.Linear(config.model_width, self.causal + self.anticausal + self.harmonic_parts)
        self.noise_readout = nn.Linear(config.model_width, self.noise_order + self.noise_parts)
        with torch.no_grad():       # quiet and spectrally flat at the start
            for readout, gain in ((self.harmonic_readout, QUIET_HARMONICS), (self.noise_readout, QUIET_NOISE)):
                readout.weight.zero_()
                readout.bias.zero_()
                readout.bias[0] = gain

        def constant(name, value):      # rebuilt from the configuration, never stored
            self.register_buffer(name, value, persistent=False)

        causal, noise = cepstral_weights(self.causal, 0), cepstral_weights(self.noise_order, 0)
        causal[0] = noise[0] = 2.0      # coefficient 0 is the log-gain and gets a larger range
        constant("causal_weights", causal)
        constant("anticausal_weights", cepstral_weights(self.anticausal, 1))
        constant("noise_weights", noise)
        constant("harmonic_window", torch.hann_window(self.harmonic_fft, periodic=True))
        constant("noise_window", torch.hann_window(self.noise_fft, periodic=True))

    def _subframes(self, values, frames, parts):
        """Read-out values of the frame each sub-frame lies in, of the next frame, and the sub-frame's own gain."""
        rows, count, width = values.shape
        last = (frames - 1).clamp(min=0).unsqueeze(1)
        index = torch.arange(parts * count + EXTRA_SUBFRAMES, device=values.device).unsqueeze(0)
        index = torch.minimum(index, (parts * frames - 1).clamp(min=0).unsqueeze(1))    # past the end: the last one
        own = index // parts
        following = torch.minimum((index + 1) // parts, last)

        def at(frame):
            return values.gather(1, frame.unsqueeze(-1).expand(-1, -1, width))

        here = at(own)
        gain = here.gather(2, (width - parts + index % parts).unsqueeze(-1))
        return here, at(following), gain

    def harmonic_responses(self, states, frames):
        here, following, gain = self._subframes(self.harmonic_readout(states), frames, self.harmonic_parts)
        # The envelope is interpolated between frames, the gain never is.
        mean = 0.5 * (here + following)
        causal = mean[..., :self.causal] * self.causal_weights
        anticausal = mean[..., self.causal:self.causal + self.anticausal] * self.anticausal_weights
        causal = torch.cat((causal[..., :1] + gain, causal[..., 1:]), dim=-1)
        silent = causal.new_zeros(*causal.shape[:2], self.harmonic_fft - self.causal - self.anticausal)
        # Anticausal coefficient i sits at quefrency -(i + 1), the end of the transform's period.
        return response(torch.cat((causal, silent, anticausal.flip(-1)), dim=-1))

    def noise_responses(self, states, frames):
        here, _, gain = self._subframes(self.noise_readout(states), frames, self.noise_parts)
        cepstrum = here[..., :self.noise_order] * self.noise_weights
        cepstrum = torch.cat((cepstrum[..., :1] + gain, cepstrum[..., 1:]), dim=-1)
        return response(F.pad(cepstrum, (0, self.noise_fft - self.noise_order)))

    def forward(self, states, f0, frames, noise=None, phase=None):
        """States [B, T, C], pitch [B, T] in Hz and frames per row [B] -> audio [B, T * shift], zero after each row.

        Voicing plays no part: the pulse train runs through unvoiced frames and pauses, and
        the network closes the harmonic filter there.
        """
        with torch.autocast(states.device.type, enabled=False):     # float32 whatever the caller's precision
            states = states.float()
            samples = states.shape[1] * self.shift
            alive = torch.arange(samples, device=states.device).unsqueeze(0) < (frames * self.shift).unsqueeze(1)
            with torch.no_grad():
                pulses = pulse_train(f0, frames, self.shift, self.rate, self.band_limit, phase).float() * alive
                if noise is None:
                    noise = torch.randn(states.shape[0], samples, device=states.device)
                noise = noise * alive
            voiced = shape_signal(pulses, self.harmonic_responses(states, frames), self.harmonic_fft,
                                  self.harmonic_window)
            unvoiced = shape_signal(noise, self.noise_responses(states, frames), self.noise_fft, self.noise_window)
            return (voiced + unvoiced) * alive
