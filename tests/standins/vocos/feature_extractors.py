import torch
import torchaudio
from torch import nn


def safe_log(x, clip_val=1e-7):
    return torch.log(torch.clip(x, min=clip_val))


class MelSpectrogramFeatures(nn.Module):
    """Log of mel-filtered magnitudes, [B, n_mels, 1 + samples // hop_length] with centred frames."""

    def __init__(self, sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100, padding="center"):
        super().__init__()
        if padding != "center":
            raise ValueError("the stand-in knows centred frames only")
        self.mel_spec = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
                                                             n_mels=n_mels, center=True, power=1)

    def forward(self, audio):
        return safe_log(self.mel_spec(audio))
