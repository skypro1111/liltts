import torch
import torchaudio
from torch import nn

from .feature_extractors import safe_log


class MelSpecReconstructionLoss(nn.Module):
    def __init__(self, sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
                                                             n_mels=n_mels, center=True, power=1)

    def forward(self, y_hat, y):
        return nn.functional.l1_loss(safe_log(self.mel_spec(y)), safe_log(self.mel_spec(y_hat)))


class GeneratorLoss(nn.Module):
    def forward(self, disc_outputs):
        losses = [torch.mean(torch.clamp(1 - scores, min=0)) for scores in disc_outputs]
        return sum(losses).view(1), losses


class DiscriminatorLoss(nn.Module):
    def forward(self, disc_real_outputs, disc_generated_outputs):
        real = [torch.mean(torch.clamp(1 - scores, min=0)) for scores in disc_real_outputs]
        generated = [torch.mean(torch.clamp(1 + scores, min=0)) for scores in disc_generated_outputs]
        return (sum(real) + sum(generated)).view(1), real, generated


class FeatureMatchingLoss(nn.Module):
    def forward(self, fmap_r, fmap_g):
        return sum(torch.mean(torch.abs(real - generated)) for reals, generateds in zip(fmap_r, fmap_g)
                   for real, generated in zip(reals, generateds)).view(1)
