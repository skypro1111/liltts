import torch
from torch import nn


class _Block(nn.Module):
    def __init__(self, dim, intermediate_dim, layer_scale_init_value):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x):
        y = self.pwconv2(self.act(self.pwconv1(self.norm(self.dwconv(x).transpose(1, 2)))))
        return x + (self.gamma * y).transpose(1, 2)


class _Backbone(nn.Module):
    def __init__(self, input_channels, dim, intermediate_dim, num_layers):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList(_Block(dim, intermediate_dim, 1 / num_layers) for _ in range(num_layers))
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):                               # [B, bands, T] -> [B, T, dim]
        x = self.norm(self.embed(x).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))


class _InverseTransform(nn.Module):
    def __init__(self, n_fft, hop_length):
        super().__init__()
        self.n_fft, self.hop_length = n_fft, hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, spectrum):
        return torch.istft(spectrum, self.n_fft, self.hop_length, self.n_fft, self.window, center=True)


class _Head(nn.Module):
    def __init__(self, dim, n_fft, hop_length):
        super().__init__()
        self.out = nn.Linear(dim, n_fft + 2)
        self.istft = _InverseTransform(n_fft, hop_length)

    def forward(self, x):
        magnitude, phase = self.out(x).transpose(1, 2).chunk(2, dim=1)
        magnitude = torch.clip(torch.exp(magnitude), max=1e2)
        return self.istft(magnitude * (torch.cos(phase) + 1j * torch.sin(phase)))


class Vocos(nn.Module):
    """A model of the layout of the pretrained one (``backbone`` and ``head``), small and untrained."""

    def __init__(self, dim=12, num_layers=2):
        super().__init__()
        self.backbone = _Backbone(100, dim, 3 * dim, num_layers)
        self.head = _Head(dim, 1024, 256)

    @classmethod
    def from_pretrained(cls, name):
        return cls().eval()

    def decode(self, mel):
        return self.head(self.backbone(mel))
