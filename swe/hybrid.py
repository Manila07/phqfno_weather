"""FNO with a feature branch between the last Fourier layer and the output head.

Where the branch sits (B = batch, W = 20 channels, n = 64):
    features v                      (B, W, n, n)   output of the 4 Fourier blocks
    1x1 conv -> summary field s     (B, 1, n, n)
    rfft2(s) / n^2, take the 4 lowest non-constant modes (ky,kx) = (0,1), (1,0), (1,1), (-1,1)
    f_k = |S_k| / rms(s)            (B, 4)   magnitudes: unchanged by periodic shifts, scale-free
    angle_k = pi * tanh(a_k f_k + b_k)   (B, 4)   a_k, b_k trainable
    CORE: 4 angles -> 4 numbers in [-1, 1]        (differs between models, see make_model)
    gain = Linear(4 -> W)           (B, W)
    v' = v + gain * lowpass(v)      (B, W, n, n)   lowpass keeps |ky| <= 2, 0 <= kx <= 2
    head (1x1 convs)                (B, 3, n, n)   predicted change, added to the input state

Models: "fno" (no branch), "mlp", "quantum", "quantum_noent", "matched".
"""
import torch
import torch.nn as nn

from .fno import FNO2d
from .quantum import QiskitFeatureCircuit

MODES = [(0, 1), (1, 0), (1, 1), (-1, 1)]
KINDS = ("fno", "mlp", "quantum", "quantum_noent", "matched")
LABELS = {"fno": "FNO", "mlp": "FNO+MLP", "quantum": "FNO+quantum (Qiskit)",
          "quantum_noent": "FNO+quantum, no CNOT", "matched": "FNO+matched classical"}


class MatchedCore(nn.Module):
    """Classical control with 16 trainable weights, like the circuit: tanh(angles @ A), A is 4x4."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(0.5 * torch.randn(4, 4))

    def forward(self, angles):
        return torch.tanh(angles @ self.a)


class MLPCore(nn.Module):
    """4 -> 8 -> 4 network (76 weights) with bounded outputs."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4), nn.Tanh())

    def forward(self, angles):
        return self.net(angles)


def make_core(kind):
    return {"mlp": MLPCore, "matched": MatchedCore,
            "quantum": lambda: QiskitFeatureCircuit(entangle=True),
            "quantum_noent": lambda: QiskitFeatureCircuit(entangle=False)}[kind]()


class HybridFNO2d(FNO2d):
    def __init__(self, kind, width=20, modes=12, layers=4, head_width=64, scale=(1.0, 1.0, 1.0)):
        super().__init__(width, modes, layers, head_width, scale)  # backbone first: same start for every model
        self.kind = kind
        self.summary = nn.Conv2d(width, 1, 1)
        self.angle_scale = nn.Parameter(torch.full((4,), 4.0))
        self.angle_shift = nn.Parameter(torch.zeros(4))
        self.up = nn.Linear(4, width)
        nn.init.normal_(self.up.weight, std=0.1)
        nn.init.zeros_(self.up.bias)
        self.core = make_core(kind)  # created last, after everything shared

    def encode(self, v):
        """Fourier features -> 4 angles."""
        s = self.summary(v)[:, 0]
        n = s.shape[-1]
        S = torch.fft.fft2(s) / n**2
        mags = torch.stack([torch.sqrt(S[:, ky, kx].real ** 2 + S[:, ky, kx].imag ** 2 + 1e-12) for ky, kx in MODES], 1)
        rms = s.pow(2).mean((-2, -1)).sqrt().unsqueeze(1) + 1e-6
        return torch.pi * torch.tanh(self.angle_scale * mags / rms + self.angle_shift)

    @staticmethod
    def lowpass(v, keep=2):
        n = v.shape[-1]
        ft = torch.fft.rfft2(v)
        ky = torch.fft.fftfreq(n, 1.0 / n).abs() <= keep
        kx = torch.arange(n // 2 + 1) <= keep
        mask = (ky[:, None] & kx[None, :]).to(v.dtype)
        return torch.fft.irfft2(ft * mask, s=v.shape[-2:])

    def fuse(self, v):
        gain = self.up(self.core(self.encode(v)))
        return v + gain[:, :, None, None] * self.lowpass(v)

    def forward(self, state):
        z = self.normalise(state)
        return (z + self.head(self.fuse(self.features(z)))) * self.scale + self.offset

    def circuit_stats(self):
        ex = getattr(self.core, "executor", None)
        return None if ex is None else {"circuits": ex.circuits_run, "calls": ex.calls, "seconds": ex.seconds}


def make_model(kind, cfg, scale):
    if kind == "fno":
        return FNO2d(cfg["width"], cfg["modes"], cfg["layers"], cfg["head_width"], scale)
    return HybridFNO2d(kind, cfg["width"], cfg["modes"], cfg["layers"], cfg["head_width"], scale)


def core_parameters(model):
    return sum(p.numel() for p in model.core.parameters()) if hasattr(model, "core") else 0


def branch_parameters(model):
    """Everything added to the plain FNO."""
    return sum(p.numel() for n, p in model.named_parameters()
               if n.startswith(("summary", "angle_", "up.", "core.")))
