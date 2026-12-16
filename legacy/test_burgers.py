"""Checks the exact (Cole-Hopf) data against a separate time-stepping solver."""
import math

import torch

from burgers import FINE, NU, T, cole_hopf, initial_condition


def time_stepping(u0, nu=NU, t=T, dt=2e-4):
    """Pseudo-spectral RK4 with an integrating factor and 2/3 dealiasing."""
    k = 2 * math.pi * torch.fft.rfftfreq(FINE, d=1.0 / FINE, dtype=torch.float64)
    keep = (torch.arange(len(k)) < FINE // 3).double()
    half = torch.exp(-nu * k**2 * dt / 2)

    def nonlinear(v):
        u = torch.fft.irfft(v, n=FINE)
        return -0.5j * k * keep * torch.fft.rfft(u * u)

    v = torch.fft.rfft(u0)
    for _ in range(round(t / dt)):
        a = nonlinear(v)
        b = nonlinear(half * (v + dt / 2 * a))
        c = nonlinear(half * v + dt / 2 * b)
        d = nonlinear(half**2 * v + dt * half * c)
        v = half**2 * v + dt / 6 * (half**2 * a + 2 * half * (b + c) + d)
    return torch.fft.irfft(v, n=FINE)


for name, kw in {"training range": {}, "larger amplitude": {"amplitude": 1.5}, "8 waves": {"waves": 8}}.items():
    u0 = initial_condition(20, seed=7, **kw)
    a, b = cole_hopf(u0), time_stepping(u0)
    err = (torch.linalg.vector_norm(a - b, dim=1) / torch.linalg.vector_norm(b, dim=1)).max().item()
    print(f"{name}: largest relative difference {err:.2e}")
    assert err < 1e-3
print("OK: two independent solvers agree")
