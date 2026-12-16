"""FNO, FNO with a quantum-inspired global branch ("phqfno") and three control models."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """FFT -> keep low frequencies -> multiply by learned weights -> inverse FFT."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (width * width)
        # Two blocks: positive and negative frequencies along the first axis
        self.w_pos = nn.Parameter(scale * torch.rand(width, width, modes, modes, dtype=torch.cfloat))
        self.w_neg = nn.Parameter(scale * torch.rand(width, width, modes, modes, dtype=torch.cfloat))

    def forward(self, x):
        m = self.modes
        x_ft = torch.fft.rfft2(x)
        out = torch.zeros_like(x_ft)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m, :m], self.w_pos)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m:, :m], self.w_neg)
        return torch.fft.irfft2(out, s=x.shape[-2:])


class QuantumLayer(nn.Module):
    """Exact state-vector simulation of a small parameterised circuit.

    Encoding: RY(input) on each qubit.
    Each variational layer: RX and RY on every qubit, then a ring of CNOTs.
    Output: probabilities of all 2**n basis states. Qubit 0 is the leftmost bit.
    """

    def __init__(self, n_qubits=4, n_layers=2, entangle=True):
        super().__init__()
        self.n, self.layers, self.entangle = n_qubits, n_layers, entangle
        self.theta = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 2))

    def _apply_1q(self, state, gate, q):
        # state: (batch, 2, 2, ..., 2); gate: (batch or 1, 2, 2)
        s = state.movedim(q + 1, -1)
        shape = s.shape
        s = s.reshape(shape[0], -1, 2) @ gate.transpose(-1, -2)
        return s.reshape(shape).movedim(-1, q + 1)

    def _cnot(self, state, control, target):
        s = state.movedim((control + 1, target + 1), (1, 2))
        s = torch.stack([s[:, 0], s[:, 1].flip(1)], dim=1)  # flip target if control is 1
        return s.movedim((1, 2), (control + 1, target + 1))

    @staticmethod
    def _rx(a):
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        c, s = c.to(torch.cfloat), s.to(torch.cfloat)
        return torch.stack([c, -1j * s, -1j * s, c], dim=-1).reshape(-1, 2, 2)

    @staticmethod
    def _ry(a):
        c, s = torch.cos(a / 2), torch.sin(a / 2)
        return torch.stack([c, -s, s, c], dim=-1).reshape(-1, 2, 2).to(torch.cfloat)

    def forward(self, angles):  # (batch, n_qubits)
        b = angles.shape[0]
        state = torch.zeros(b, 2**self.n, dtype=torch.cfloat, device=angles.device)
        state[:, 0] = 1
        state = state.reshape(b, *([2] * self.n))
        for q in range(self.n):
            state = self._apply_1q(state, self._ry(angles[:, q]), q)
        for layer in range(self.layers):
            for q in range(self.n):
                state = self._apply_1q(state, self._rx(self.theta[layer, q, 0]), q)
                state = self._apply_1q(state, self._ry(self.theta[layer, q, 1]), q)
            for q in range(self.n if self.entangle else 0):
                state = self._cnot(state, q, (q + 1) % self.n)
        return state.reshape(b, -1).abs() ** 2


class MatchedCore(nn.Module):
    """Classical control with exactly as many trainable weights as the circuit (16).

    4x4 trainable matrix -> tanh -> fixed random projection to 16 -> softmax.
    """

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(0.5 * torch.randn(4, 4))
        g = torch.Generator().manual_seed(123)
        self.register_buffer("proj", 2 * torch.randn(4, 16, generator=g))

    def forward(self, angles):
        return torch.softmax(torch.tanh(angles @ self.a) @ self.proj, dim=-1)


def make_core(kind):
    if kind == "phqfno":
        return QuantumLayer()
    if kind == "no_entangle":
        return QuantumLayer(entangle=False)
    if kind == "matched":
        return MatchedCore()
    if kind == "fno_mlp":
        return nn.Sequential(nn.Linear(4, 2), nn.GELU(), nn.Linear(2, 16), nn.Softmax(dim=-1))
    raise ValueError(f"unknown model: {kind}")


class GlobalBranch(nn.Module):
    """Pool the field to a vector, pass it through `core`, rescale the channels."""

    def __init__(self, width, kind):
        super().__init__()
        # down/up are created first so every branch model starts with the same weights
        self.down = nn.Linear(width, 4)
        self.up = nn.Linear(16, width)
        self.core = make_core(kind)  # maps 4 values to 16 values

    def forward(self, x):
        space = tuple(range(2, x.ndim))  # works for 1D and 2D fields
        angles = torch.pi * torch.tanh(self.down(x.mean(dim=space)))
        gain = self.up(self.core(angles))
        return x * (1 + gain.reshape(*gain.shape, *([1] * len(space))))


class FNO2d(nn.Module):
    def __init__(self, kind="fno", width=20, modes=12, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(3, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(n_layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(n_layers))
        self.head = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
        self.branch = nn.Identity() if kind == "fno" else GlobalBranch(width, kind)

    def forward(self, x):
        x = self.lift(x)
        for i, (spec, loc) in enumerate(zip(self.spectral, self.local)):
            x = spec(x) + loc(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        return self.head(self.branch(x))
