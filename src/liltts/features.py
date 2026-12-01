"""Acoustic features of one recording and the fingerprint of their settings."""

import math
import os

import numpy as np
import torch

from .records import record_hash

FEATURE_VERSION = 2
STORED_PITCH_UNIT_HZ = 200      # the divisor inside the stored pitch; a constant of the data, not pitch_unit_hz
LOG_FLOOR = 1e-05
FEATURE_SPLITS = ("train", "validation", "test")


def acoustic_record(config):
    """The settings that determine the stored tensors, under the names they have on disk."""
    return {"sample_rate": config.sampling_rate_hz, "hop": config.frame_shift_samples,
            "n_fft": config.analysis_fft_size, "n_mels": config.analysis_mel_bands,
            "f0_min": config.pitch_floor_hz, "f0_max": config.pitch_ceiling_hz,
            "pyin_resolution": config.pitch_tracker_resolution,
            "pyin_thresholds": config.pitch_tracker_thresholds,
            "feature_version": FEATURE_VERSION, "pitch_reference_hz": STORED_PITCH_UNIT_HZ, "log_floor": LOG_FLOOR}


def acoustic_fingerprint(config):
    return record_hash(acoustic_record(config))


def earlier_fingerprint(config):
    """What feature manifests of the generation that stored symbol ids carry in ``features``."""
    record = acoustic_record(config)
    shared = ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")
    return record_hash({**{name: record[name] for name in shared},
                        "speakers": list(config.voice_names), "vocab_size": 259, "feature_version": FEATURE_VERSION,
                        "frontend_version": 2, "pitch_reference_hz": STORED_PITCH_UNIT_HZ, "log_floor": LOG_FLOOR})


def frame_count(samples, config):
    return math.ceil(samples / config.frame_shift_samples)


def analyse(samples, config):
    """Mono float32 samples -> (wave padded to whole frames, mel [F, bands], prosody [F, 3]).

    Prosody holds ln(F0 / 200 Hz) (0 where unvoiced), the voiced flag and ln(RMS).
    The analysis itself is librosa's: the stored data were made with these routines.
    """
    import librosa

    shift, size = config.frame_shift_samples, config.analysis_fft_size
    frames = frame_count(len(samples), config)
    wave = np.zeros(frames * shift, dtype=np.float32)
    wave[:len(samples)] = samples
    framing = dict(hop_length=shift, center=True, pad_mode="constant")      # yields frames + 1; the last is dropped

    spectrum = librosa.stft(wave, n_fft=size, **framing)
    weights = librosa.filters.mel(sr=config.sampling_rate_hz, n_fft=size, n_mels=config.analysis_mel_bands)
    power = np.abs(spectrum) ** 2
    mel = np.log(np.maximum(weights @ power, np.float32(LOG_FLOOR))).T[:frames]

    frequency, voiced, _ = librosa.pyin(
        wave, fmin=config.pitch_floor_hz, fmax=config.pitch_ceiling_hz, sr=config.sampling_rate_hz,
        frame_length=size, resolution=config.pitch_tracker_resolution,
        n_thresholds=config.pitch_tracker_thresholds, **framing)
    frequency, voiced = frequency[:frames], voiced[:frames]
    frequency = np.maximum(np.where(np.isnan(frequency), float(STORED_PITCH_UNIT_HZ), frequency), 1.0)
    pitch = np.where(voiced, np.log(frequency / STORED_PITCH_UNIT_HZ), 0.0)

    rms = librosa.feature.rms(y=wave, frame_length=size, **framing)[0, :frames]
    energy = np.log(np.maximum(rms, np.float32(LOG_FLOOR)))

    prosody = np.stack([pitch, voiced.astype(np.float64), energy], axis=1).astype(np.float32)
    return wave, np.ascontiguousarray(mel, dtype=np.float32), prosody


def write_feature_file(path, wave, mel, prosody, voice_id):
    """Under its final name a feature file is always complete."""
    temporary = f"{path}.tmp"
    with open(temporary, "wb") as handle:
        torch.save({"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel),
                    "prosody": torch.from_numpy(prosody), "speaker": int(voice_id)}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_feature_file(path):
    return torch.load(path, map_location="cpu", weights_only=True)
