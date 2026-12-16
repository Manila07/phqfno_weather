"""Synthetic 2D advection-diffusion on a periodic square, solved exactly with FFT.

PDE:  du/dt + cx du/dx + cy du/dy = nu * laplacian(u)
Input channels : u at t=0, cx (constant map), cy (constant map)
Target         : u at t=T
"""
import math
import torch

NU, T = 0.002, 1.0


def make_dataset(n, size=64, seed=0, nu=NU, speed=(0.0, 0.2), n_blobs=2, widths=(0.06, 0.14)):
    """speed = range of |cx| and |cy| (random sign). Other arguments are for shift tests."""
    g = torch.Generator().manual_seed(seed)

    def uniform(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=g)

    x = torch.arange(size) / size
    X, Y = torch.meshgrid(x, x, indexing="ij")

    # Initial field: two periodic Gaussian blobs with random place, width, height
    u0 = torch.zeros(n, size, size)
    for _ in range(n_blobs):
        px, py = uniform(0, 1, n, 1, 1), uniform(0, 1, n, 1, 1)
        width, amp = uniform(*widths, n, 1, 1), uniform(0.5, 1.0, n, 1, 1)
        dx = torch.remainder(X - px + 0.5, 1.0) - 0.5
        dy = torch.remainder(Y - py + 0.5, 1.0) - 0.5
        u0 += amp * torch.exp(-(dx**2 + dy**2) / (2 * width**2))

    def velocity():
        r = uniform(-1, 1, n, 1, 1)  # sign and size from one draw
        return torch.sign(r) * (speed[0] + (speed[1] - speed[0]) * r.abs())

    cx, cy = velocity(), velocity()

    # Exact solution: multiply each Fourier mode by shift and decay factors
    k = 2 * math.pi * torch.fft.fftfreq(size, d=1.0 / size)
    KX, KY = torch.meshgrid(k, k, indexing="ij")
    phase = -(cx * KX + cy * KY) * T
    decay = torch.exp(-nu * (KX**2 + KY**2) * T)
    uT = torch.fft.ifft2(torch.fft.fft2(u0) * torch.polar(decay.expand_as(phase), phase)).real

    inputs = torch.stack([u0, cx.expand_as(u0), cy.expand_as(u0)], dim=1)
    return inputs, uT.unsqueeze(1)
