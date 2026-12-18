"""Conditional flow-matching mel stage for the neural waveform generator.

Replaces the deterministic L1 mel stage at synthesis time: given the coarse L1
mel prediction (``mu_stage``) and the acoustic/prosody states, samples realistic
log-mel spectrograms via Euler integration so the vocoder never sees averaged
inter-harmonic valleys or smeared whisper/laughter texture.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, scale=1000):
        half = self.dim // 2
        emb = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
        emb = scale * x.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1).to(x.dtype)


class Block1D(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(dim, dim_out, 3, padding=1), nn.GroupNorm(groups, dim_out), nn.Mish())

    def forward(self, x, mask):
        return self.block(x * mask) * mask


class ResnetBlock1D(nn.Module):
    def __init__(self, dim, dim_out, time_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Mish(), nn.Linear(time_dim, dim_out))
        self.block1, self.block2 = Block1D(dim, dim_out), Block1D(dim_out, dim_out)
        self.res_conv = nn.Conv1d(dim, dim_out, 1)

    def forward(self, x, mask, time):
        h = self.block1(x, mask) + self.mlp(time).unsqueeze(-1)
        return self.block2(h, mask) + self.res_conv(x * mask)


class FlowAttention(nn.Module):
    def __init__(self, dim, heads, head_dim, dropout):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, heads * head_dim, bias=False) for _ in range(3))
        self.to_out = nn.Sequential(nn.Linear(heads * head_dim, dim), nn.Dropout(dropout))

    def forward(self, x, mask):
        b, t, _ = x.shape
        split = lambda v: v.view(b, t, self.heads, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.to_q(x)), split(self.to_k(x)), split(self.to_v(x)),
                                           attn_mask=mask[:, None, None])
        return self.to_out(y.transpose(1, 2).reshape(b, t, -1))


class SnakeBeta(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim, dim_out)
        self.alpha, self.beta = nn.Parameter(torch.zeros(dim_out)), nn.Parameter(torch.zeros(dim_out))

    def forward(self, x):
        x = self.proj(x)
        return x + torch.sin(x * self.alpha.exp()).square() / (self.beta.exp() + 1e-9)


class FlowTransformerBlock(nn.Module):
    def __init__(self, dim, heads, head_dim, dropout):
        super().__init__()
        self.norm1, self.attn1 = nn.LayerNorm(dim), FlowAttention(dim, heads, head_dim, dropout)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(SnakeBeta(dim, 4 * dim), nn.Dropout(dropout), nn.Linear(4 * dim, dim))

    def forward(self, x, mask):
        x = x + self.attn1(self.norm1(x), mask)
        return x + self.ff(self.norm3(x))


class FlowDecoder(nn.Module):
    """1-D U-Net predicting flow velocity ``[B, out, T]`` from noisy mel + hint ``[B, in, T]``."""

    def __init__(self, in_channels, out_channels, channels=(256, 256), dropout=0.05, head_dim=64, blocks=1,
                 mid_blocks=2, heads=2):
        super().__init__()
        self.time_embeddings = SinusoidalPosEmb(in_channels)
        time_dim = channels[0] * 4
        self.time_mlp = nn.Sequential(nn.Linear(in_channels, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        stack = lambda dim: nn.ModuleList(FlowTransformerBlock(dim, heads, head_dim, dropout) for _ in range(blocks))
        self.down_blocks, self.mid_blocks, self.up_blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        out = in_channels
        for i, width in enumerate(channels):
            last = i == len(channels) - 1
            self.down_blocks.append(nn.ModuleList([
                ResnetBlock1D(out, width, time_dim),
                stack(width),
                nn.Conv1d(width, width, 3, padding=1) if last else nn.Conv1d(width, width, 3, 2, 1),
            ]))
            out = width
        for _ in range(mid_blocks):
            self.mid_blocks.append(nn.ModuleList([
                ResnetBlock1D(channels[-1], channels[-1], time_dim),
                stack(channels[-1]),
            ]))
        rising = tuple(channels[::-1]) + (channels[0],)
        for i in range(len(rising) - 1):
            last = i == len(rising) - 2
            self.up_blocks.append(nn.ModuleList([
                ResnetBlock1D(2 * rising[i], rising[i + 1], time_dim),
                stack(rising[i + 1]),
                nn.Conv1d(rising[i + 1], rising[i + 1], 3, padding=1) if last
                else nn.ConvTranspose1d(rising[i + 1], rising[i + 1], 4, 2, 1),
            ]))
        self.final_block = Block1D(rising[-1], rising[-1])
        self.final_proj = nn.Conv1d(rising[-1], out_channels, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, mask, t):
        time = self.time_mlp(self.time_embeddings(t))
        hiddens, masks = [], [mask]
        for resnet, transformers, down in self.down_blocks:
            m = masks[-1]
            x = resnet(x, m, time).transpose(1, 2)
            for block in transformers:
                x = block(x, m[:, 0] > 0)
            x = x.transpose(1, 2)
            hiddens.append(x)
            x = down(x * m)
            masks.append(m[:, :, ::2])
        masks = masks[:-1]
        m = masks[-1]
        for resnet, transformers in self.mid_blocks:
            x = resnet(x, m, time).transpose(1, 2)
            for block in transformers:
                x = block(x, m[:, 0] > 0)
            x = x.transpose(1, 2)
        for resnet, transformers, up in self.up_blocks:
            m = masks.pop()
            x = resnet(torch.cat((x, hiddens.pop()), dim=1), m, time).transpose(1, 2)
            for block in transformers:
                x = block(x, m[:, 0] > 0)
            x = up(x.transpose(1, 2) * m)
        return self.final_proj(self.final_block(x, m) * m) * mask


class TimeBlock(nn.Module):
    """Lightweight ConvNeXt-style block with flow time conditioning (no attention/U-Net)."""

    def __init__(self, width):
        super().__init__()
        self.depth = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.time = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.wide, self.narrow = nn.Linear(width, 3 * width), nn.Linear(3 * width, width)

    def forward(self, x, time):
        y = self.depth(x.transpose(1, 2)).transpose(1, 2) + self.time(time).unsqueeze(1)
        return x + self.narrow(F.gelu(self.wide(self.norm(y))))


class SmallFlowDecoder(nn.Module):
    """Compact ~2.58M ConvNeXt flow decoder for fast CPU and browser ONNX synthesis."""

    def __init__(self, in_channels, out_channels, width=256, layers=5):
        super().__init__()
        self.time_embeddings = SinusoidalPosEmb(width)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.enter = nn.Linear(in_channels, width)
        self.blocks = nn.ModuleList(TimeBlock(width) for _ in range(layers))
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, out_channels)

    def forward(self, x, mask, t):
        time = self.time_mlp(self.time_embeddings(t))
        m = mask.transpose(1, 2)
        x = self.enter(x.transpose(1, 2)) * m
        for block in self.blocks:
            x = block(x, time) * m
        return (self.leave(self.norm(x)) * m).transpose(1, 2)


class FlowMelStage(nn.Module):
    """Drop-in replacement for ``MelStage`` using conditional flow matching."""

    def __init__(self, channels, mu_stage, bands=100, hint=128, sigma_min=1e-4, small=False):
        super().__init__()
        self.bands = bands
        self.small = bool(small)
        self.mu_stage = mu_stage
        self.hint = nn.Linear(channels + 3, hint)
        self.decoder = SmallFlowDecoder(2 * bands + hint, bands) if small else FlowDecoder(2 * bands + hint, bands)
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))
        self.sigma_min, self.steps, self.temperature, self.seed = sigma_min, 10, 0.667, 0

    def condition(self, acoustic, prosody, mask=None):
        frames = acoustic.shape[1]
        if mask is None:
            mask = torch.ones((acoustic.shape[0], frames), dtype=torch.bool, device=acoustic.device)
        with torch.no_grad():
            mu = (self.mu_stage(acoustic, prosody, mask) - self.mean) / self.std
        m = mask.to(acoustic.dtype).unsqueeze(-1)
        cond = torch.cat((mu, self.hint(torch.cat((acoustic, prosody), dim=-1))), dim=-1) * m
        extra = (4 - (frames % 4)) % 4
        return F.pad(cond.transpose(1, 2), (0, extra)), F.pad(m.transpose(1, 2), (0, extra))

    def loss(self, acoustic, prosody, mask, target, generator=None):
        cond, m = self.condition(acoustic, prosody, mask)
        pad_len = cond.shape[2] - target.shape[1]
        target_norm = (target - self.mean) / self.std
        x1 = F.pad(target_norm.transpose(1, 2), (0, pad_len)) * m
        draw = lambda *shape: torch.rand(*shape, generator=generator).to(x1) if generator else torch.rand(*shape, device=x1.device)
        noise = lambda: torch.randn(x1.shape, generator=generator).to(x1) if generator else torch.randn_like(x1)
        t, z = draw(x1.shape[0], 1, 1), noise()
        y = (1 - (1 - self.sigma_min) * t) * z + t * x1
        u = x1 - (1 - self.sigma_min) * z
        predicted = self.decoder(torch.cat((y, cond), dim=1), m, t.view(-1))
        return ((predicted - u).square() * m).sum() / (m.sum() * self.bands)

    @torch.no_grad()
    def forward(self, acoustic, prosody, mask=None, steps=None, temperature=None, seed=None, noise=None):
        steps = int(steps or self.steps)
        temperature = self.temperature if temperature is None else float(temperature)
        frames = acoustic.shape[1]
        cond, m = self.condition(acoustic, prosody, mask)
        if noise is None:
            generator = torch.Generator().manual_seed(self.seed if seed is None else int(seed))
            x = torch.randn(cond.shape[0], self.bands, cond.shape[2], generator=generator).to(cond) * temperature
        else:
            x = noise[:, :self.bands, :cond.shape[2]].to(cond) * temperature
        dt = 1.0 / steps
        for step in range(steps):
            t = torch.full((x.shape[0],), step * dt, device=cond.device, dtype=cond.dtype)
            v = self.decoder(torch.cat((x, cond), dim=1), m, t)
            x = x + dt * v
        return x[..., :frames].transpose(1, 2) * self.std + self.mean
