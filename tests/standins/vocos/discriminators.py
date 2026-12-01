import torch
import torch.nn.functional as F
from torch import nn


class _Critic(nn.Module):
    def __init__(self, kernel, stride):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(1, 4, kernel, stride, padding=(kernel[0] // 2, kernel[1] // 2)),
                                    nn.Conv2d(4, 4, kernel, stride, padding=(kernel[0] // 2, kernel[1] // 2))])
        self.conv_post = nn.Conv2d(4, 1, (3, 1), padding=(1, 0))

    def arrange(self, x):
        raise NotImplementedError

    def forward(self, x):
        x, maps = self.arrange(x), []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            maps.append(x)
        x = self.conv_post(x)
        maps.append(x)
        return x.flatten(1), maps


class _Period(_Critic):
    def __init__(self, period):
        super().__init__((5, 1), (3, 1))
        self.period = period

    def arrange(self, x):
        x = F.pad(x, (0, -x.shape[1] % self.period))
        return x.view(x.shape[0], 1, -1, self.period)


class _Resolution(_Critic):
    def __init__(self, size):
        super().__init__((3, 9), (1, 4))
        self.size = size

    def arrange(self, x):
        window = torch.hann_window(self.size, device=x.device)
        return torch.stft(x, self.size, self.size // 4, window=window, return_complex=True).abs().transpose(1, 2)[:, None]


class _Several(nn.Module):
    def forward(self, y, y_hat, bandwidth_id=None):
        real, generated = [critic(y) for critic in self.discriminators], [critic(y_hat) for critic in self.discriminators]
        return [r[0] for r in real], [g[0] for g in generated], [r[1] for r in real], [g[1] for g in generated]


class MultiPeriodDiscriminator(_Several):
    def __init__(self, periods=(2, 3)):
        super().__init__()
        self.discriminators = nn.ModuleList(_Period(period) for period in periods)


class MultiResolutionDiscriminator(_Several):
    def __init__(self, fft_sizes=(512, 256)):
        super().__init__()
        self.discriminators = nn.ModuleList(_Resolution(size) for size in fft_sizes)
