"""Spectral distances between a generated waveform and its recording. Nothing here is trained."""

import functools
import math

import torch

RESOLUTIONS = ((512, 128), (1024, 256), (2048, 512))    # FFT size and shift
MEL_RESOLUTION, MEL_BANDS = (1024, 256), 80             # fixed, whatever the configuration says
LOG_FLOOR = 1e-5


@functools.lru_cache(maxsize=None)
def hann(size, device):
    return torch.hann_window(size, periodic=True, device=device)


def magnitude(signal, size, shift):
    """|STFT| of [B, S] as [B, size / 2 + 1, 1 + S // shift]; frame j is centred on sample j * shift.

    A small constant under the root keeps the gradient finite where the spectrum is exactly zero.
    """
    with torch.autocast(signal.device.type, enabled=False):
        spectrum = torch.stft(signal.float(), size, hop_length=shift, window=hann(size, signal.device), center=True,
                              pad_mode="constant", return_complex=True)
        return torch.sqrt(spectrum.real ** 2 + spectrum.imag ** 2 + 1e-9)


def frames_inside(samples, frames, shift):
    """1.0 for the frames whose centre lies inside the row, [B, 1, frames]: with it a row
    contributes the frames it would have alone, however far the batch is padded."""
    centre = torch.arange(frames, device=samples.device) * shift
    return (centre.unsqueeze(0) < samples.unsqueeze(1)).float().unsqueeze(1)


@functools.lru_cache(maxsize=None)
def mel_matrix(rate, size, bands):
    """Slaney-scale, area-normalised triangular filters between 0 Hz and rate / 2, [bands, size / 2 + 1]."""
    linear_end, step, log_step = 1000.0, 200.0 / 3.0, math.log(6.4) / 27.0

    def to_mel(hz):
        return hz / step if hz < linear_end else linear_end / step + math.log(hz / linear_end) / log_step

    mel = torch.linspace(to_mel(0.0), to_mel(rate / 2.0), bands + 2, dtype=torch.float64)
    edges = torch.where(mel < linear_end / step, mel * step,
                        linear_end * torch.exp((mel - linear_end / step) * log_step))
    bins = torch.arange(size // 2 + 1, dtype=torch.float64) * rate / size
    rising = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp(min=0.0) * (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights.float()


def log_mel(magnitudes, rate):
    """Log of mel-filtered MAGNITUDES (not powers) of a 1024-point spectrum, [B, 80, frames]."""
    weights = mel_matrix(rate, MEL_RESOLUTION[0], MEL_BANDS).to(magnitudes.device)
    return torch.log(torch.clamp(weights @ magnitudes, min=LOG_FLOOR))


def spectrum_distance(generated, recorded, inside):
    """One resolution: the mean log difference over all real cells of the batch, plus each row's
    relative difference (its denominator floored at 1, so silence stays finite) averaged over rows."""
    logs = (torch.log(generated.clamp(min=LOG_FLOOR)) - torch.log(recorded.clamp(min=LOG_FLOOR))).abs()
    log_term = (logs * inside).sum() / (generated.shape[1] * inside.sum()).clamp(min=1.0)
    difference = torch.sqrt(((generated - recorded) ** 2 * inside).sum((1, 2)) + 1e-9)
    return log_term + (difference / torch.sqrt((recorded ** 2 * inside).sum((1, 2))).clamp(min=1.0)).mean()


def spectral_distances(generated, recorded, samples, rate):
    """(distance per resolution, mel distance) of whole waveforms [B, S]; ``samples`` [B] real samples per row."""
    by_resolution, mel = [], None
    for size, shift in RESOLUTIONS:
        ours, theirs = magnitude(generated, size, shift), magnitude(recorded, size, shift)
        inside = frames_inside(samples, ours.shape[-1], shift)
        by_resolution.append(spectrum_distance(ours, theirs, inside))
        if (size, shift) == MEL_RESOLUTION:
            difference = (log_mel(ours, rate) - log_mel(theirs, rate)).abs()
            mel = (difference * inside).sum() / (MEL_BANDS * inside.sum()).clamp(min=1.0)
    return by_resolution, mel
