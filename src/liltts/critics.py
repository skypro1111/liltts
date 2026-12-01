"""The critics of the adversarial phase: eight small networks that score waveform excerpts.

Five look at the excerpt folded by a period, three at its magnitude spectrogram. Each returns
a score map and the outputs of its rectifiers (the feature maps the model side is matched on).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .spectral import RESOLUTIONS, magnitude

PERIODS = (2, 3, 5, 7, 11)
PERIOD_CHANNELS = (1, 32, 96, 192, 384)
SPECTRUM_CHANNELS = 32
SLOPE = 0.1


class NormalisedConv(nn.Module):
    """A two-dimensional convolution whose kernel is stored as a direction and one gain per output channel."""

    def __init__(self, inputs, outputs, kernel, stride=(1, 1)):
        super().__init__()
        self.stride, self.padding = stride, (kernel[0] // 2, kernel[1] // 2)
        bound = 1.0 / math.sqrt(inputs * kernel[0] * kernel[1])
        direction = torch.empty(outputs, inputs, *kernel).uniform_(-bound, bound)
        self.bias = nn.Parameter(torch.empty(outputs).uniform_(-bound, bound))
        self.weight_gain = nn.Parameter(direction.flatten(1).norm(dim=1).view(-1, 1, 1, 1))     # kernel = direction
        self.weight_direction = nn.Parameter(direction)

    def forward(self, x):
        direction = self.weight_direction
        length = direction.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        return F.conv2d(x, self.weight_gain * direction / length, self.bias, self.stride, self.padding)


class Critic(nn.Module):
    def __init__(self, convs, score_conv):
        super().__init__()
        self.convs = nn.ModuleList(convs)
        self.score_conv = score_conv

    def arrange(self, excerpts):
        raise NotImplementedError

    def forward(self, excerpts):
        """Excerpts [n, samples] -> (score map, feature maps)."""
        x, features = self.arrange(excerpts), []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), SLOPE)
            features.append(x)
        return self.score_conv(x), features


class PeriodCritic(Critic):
    """Sees the excerpt as rows of one period each; its kernels run along time and never mix the columns."""

    def __init__(self, period):
        channels = PERIOD_CHANNELS
        super().__init__([NormalisedConv(a, b, (5, 1), (3, 1)) for a, b in zip(channels, channels[1:])],
                         NormalisedConv(channels[-1], 1, (3, 1)))
        self.period = period

    def arrange(self, excerpts):
        excerpts = F.pad(excerpts, (0, -excerpts.shape[1] % self.period))
        return excerpts.view(excerpts.shape[0], 1, -1, self.period)


class SpectrumCritic(Critic):
    """Sees the magnitude spectrogram, frames by bins; the bins are halved three times."""

    def __init__(self, size, shift):
        width = SPECTRUM_CHANNELS
        super().__init__([NormalisedConv(1, width, (3, 9))]
                         + [NormalisedConv(width, width, (3, 9), (1, 2)) for _ in range(3)]
                         + [NormalisedConv(width, width, (3, 3))], NormalisedConv(width, 1, (3, 3)))
        self.size, self.shift = size, shift

    def arrange(self, excerpts):
        return magnitude(excerpts, self.size, self.shift).transpose(1, 2).unsqueeze(1)


class Critics(nn.Module):
    def __init__(self):
        super().__init__()
        self.period_critics = nn.ModuleList(PeriodCritic(period) for period in PERIODS)
        self.spectrum_critics = nn.ModuleList(SpectrumCritic(size, shift) for size, shift in RESOLUTIONS)

    def __iter__(self):
        yield from self.period_critics
        yield from self.spectrum_critics

    def forward(self, excerpts):
        """(score maps, feature maps) of the eight critics, period critics first."""
        outputs = [critic(excerpts) for critic in self]
        return [scores for scores, _ in outputs], [features for _, features in outputs]


def critic_loss(scores_recorded, scores_generated):
    """Recordings towards 1, generated excerpts towards 0, averaged over the critics."""
    pairs = zip(scores_recorded, scores_generated)
    return sum(((real - 1.0) ** 2).mean() + (fake ** 2).mean() for real, fake in pairs) / len(scores_recorded)


def adversarial_loss(scores_generated):
    return sum(((fake - 1.0) ** 2).mean() for fake in scores_generated) / len(scores_generated)


def feature_matching_loss(features_recorded, features_generated):
    """Mean absolute difference of every feature map, averaged over all maps of all critics."""
    pairs = [(real, fake) for reals, fakes in zip(features_recorded, features_generated)
             for real, fake in zip(reals, fakes)]
    return sum((fake - real.detach()).abs().mean() for real, fake in pairs) / len(pairs)
