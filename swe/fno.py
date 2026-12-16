"""2D Fourier Neural Operator for one time step of the shallow-water state.

Shapes (B = batch, W = width = 20, n = 64):
  input        (B, 3, n, n)   physical h, u, v
  normalise    (B, 3, n, n)   (h-1)/s_h, u/s_u, v/s_v
  lift 1x1     (B, W, n, n)
  4 x block    (B, W, n, n)   spectral convolution + 1x1 convolution, GELU between blocks
    rfft2      (B, W, n, n//2+1) complex; only |ky| < modes and 0 <= kx < modes are kept
  head 1x1     (B, 64, n, n) -> (B, 3, n, n)
  output       input + head   (the network predicts the change), then un-normalised

No coordinate channels: the periodic problem looks the same everywhere. No g or time-step
channel: both are constants in this dataset.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (width * width)
        self.w_pos = nn.Parameter(scale * torch.rand(width, width, modes, modes, dtype=torch.cfloat))
        self.w_neg = nn.Parameter(scale * torch.rand(width, width, modes, modes, dtype=torch.cfloat))

    def forward(self, x):
        m = self.modes
        if 2 * m > min(x.shape[-2:]):
            raise ValueError("grid too small for the number of Fourier modes")
        x_ft = torch.fft.rfft2(x)
        out = torch.zeros_like(x_ft)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m, :m], self.w_pos)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m:, :m], self.w_neg)
        return torch.fft.irfft2(out, s=x.shape[-2:])


class FNO2d(nn.Module):
    def __init__(self, width=20, modes=12, layers=4, head_width=64, scale=(1.0, 1.0, 1.0)):
        super().__init__()
        self.register_buffer("offset", torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).view(1, 3, 1, 1))
        self.lift = nn.Conv2d(3, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.head = nn.Sequential(nn.Conv2d(width, head_width, 1), nn.GELU(), nn.Conv2d(head_width, 3, 1))

    def normalise(self, state):
        return (state - self.offset) / self.scale

    def features(self, z):
        v = self.lift(z)
        for i, (spec, loc) in enumerate(zip(self.spectral, self.local)):
            v = spec(v) + loc(v)
            if i < len(self.spectral) - 1:
                v = F.gelu(v)
        return v

    def forward(self, state):
        z = self.normalise(state)
        return (z + self.head(self.features(z))) * self.scale + self.offset

    def rollout(self, state, steps):
        out = []
        for _ in range(steps):
            state = self(state)
            out.append(state)
        return torch.stack(out, dim=1)
