"""1D viscous Burgers: du/dt + u du/dx = nu d2u/dx2 on a periodic [0,1). Predict u at t=1 from u at t=0.

python burgers.py                    # all 10 seeds
python burgers.py --seeds 0 2 4      # selected seeds
python burgers.py --quick            # smoke test
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment import NAMES
from models import GlobalBranch

NU, T, FINE = 0.01, 1.0, 1024

SHIFTS = {
    "in distribution": {},
    "larger amplitude (x1.5)": {"amplitude": 1.5},
    "rougher start (8 waves)": {"waves": 8},
    "resolution 64": {"size": 64},
    "resolution 256": {"size": 256},
}


def initial_condition(n, seed, waves=4, amplitude=1.0):
    """Random zero-mean sum of sine and cosine waves, evaluated on the fine grid."""
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(FINE, dtype=torch.float64) / FINE
    k = torch.arange(1, waves + 1, dtype=torch.float64)
    a = torch.randn(n, waves, generator=g, dtype=torch.float64) / k
    b = torch.randn(n, waves, generator=g, dtype=torch.float64) / k
    u = a @ torch.sin(2 * math.pi * k[:, None] * x) + b @ torch.cos(2 * math.pi * k[:, None] * x)
    return amplitude * 0.5 * u / u.std(dim=1).mean()


def cole_hopf(u0, nu=NU, t=T):
    """Exact solution for zero-mean u0: Burgers turns into the heat equation."""
    k = 2 * math.pi * torch.fft.rfftfreq(FINE, d=1.0 / FINE, dtype=torch.float64)
    u_hat = torch.fft.rfft(u0)
    integral_hat = torch.zeros_like(u_hat)
    integral_hat[:, 1:] = u_hat[:, 1:] / (1j * k[1:])
    log_phi = -torch.fft.irfft(integral_hat, n=FINE) / (2 * nu)
    phi = torch.exp(log_phi - log_phi.amax(dim=1, keepdim=True))  # avoids overflow
    phi_hat = torch.fft.rfft(phi) * torch.exp(-nu * k**2 * t)
    phi_t = torch.fft.irfft(phi_hat, n=FINE)
    phi_x = torch.fft.irfft(1j * k * phi_hat, n=FINE)
    return -2 * nu * phi_x / phi_t


def make_dataset(n, size=128, seed=0, waves=4, amplitude=1.0):
    u0 = initial_condition(n, seed, waves, amplitude)
    uT = cole_hopf(u0)
    step = FINE // size
    x = torch.arange(size) / size
    inputs = torch.stack([u0[:, ::step].float(), torch.sin(2 * math.pi * x).expand(n, size),
                          torch.cos(2 * math.pi * x).expand(n, size)], dim=1)
    return inputs, uT[:, ::step].float().unsqueeze(1)


class SpectralConv1d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.w = nn.Parameter(torch.rand(width, width, modes, dtype=torch.cfloat) / width**2)

    def forward(self, x):
        x_ft = torch.fft.rfft(x)
        out = torch.zeros_like(x_ft)
        out[:, :, :self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, :self.modes], self.w)
        return torch.fft.irfft(out, n=x.shape[-1])


class FNO1d(nn.Module):
    def __init__(self, kind="fno", width=32, modes=16, n_layers=4):
        super().__init__()
        self.lift = nn.Conv1d(3, width, 1)
        self.spectral = nn.ModuleList(SpectralConv1d(width, modes) for _ in range(n_layers))
        self.local = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(n_layers))
        self.head = nn.Sequential(nn.Conv1d(width, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        self.branch = nn.Identity() if kind == "fno" else GlobalBranch(width, kind)

    def forward(self, x):
        x = self.lift(x)
        for i, (spec, loc) in enumerate(zip(self.spectral, self.local)):
            x = spec(x) + loc(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        return self.head(self.branch(x))


def rel_l2(pred, true):
    return (torch.linalg.vector_norm(pred - true, dim=(1, 2))
            / torch.linalg.vector_norm(true, dim=(1, 2)))


def run(kind, seed, train, tests, epochs, batch=20):
    torch.manual_seed(seed)
    model = FNO1d(kind)
    shuffle = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, y = train
    history = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), generator=shuffle).split(batch):
            loss = rel_l2(model(x[idx]), y[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        history.append(total / len(x))
    model.eval()
    with torch.no_grad():
        scores = {k: rel_l2(model(tx), ty).mean().item() for k, (tx, ty) in tests.items()}
    params = sum(p.numel() for p in model.parameters())
    return {"model": kind, "seed": seed, "params": params, "history": history, "scores": scores}, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    epochs, n_train, n_test, out = 60, 1000, 200, Path("results_burgers")
    if args.quick:
        args.seeds, epochs, n_train, n_test, out = [0], 1, 40, 20, Path("results_quick")
    (out / "runs").mkdir(parents=True, exist_ok=True)
    train = make_dataset(n_train, seed=1)
    tests = {k: make_dataset(n_test, seed=2, **v) for k, v in SHIFTS.items()}
    ref = {k: {"no change": rel_l2(x[:, :1], y).mean().item()} for k, (x, y) in tests.items()}
    (out / "reference.json").write_text(json.dumps(ref, indent=1))
    for seed in args.seeds:
        for kind in NAMES:
            path = out / "runs" / f"{kind}_{seed}.json"
            if path.exists():
                continue
            result, model = run(kind, seed, train, tests, epochs)
            path.write_text(json.dumps(result))
            torch.save(model.state_dict(), out / "runs" / f"{kind}_{seed}.pth")
            print(f"{kind:12s} seed {seed}: rel L2 {result['scores']['in distribution']:.4f}", flush=True)


if __name__ == "__main__":
    main()
