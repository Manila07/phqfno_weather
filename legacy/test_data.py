"""Checks the FFT solver against the closed-form solution for one Gaussian blob."""
import torch

from data import NU, T, make_dataset

for size in (32, 64, 128):
    inp, out = make_dataset(20, size=size, seed=5, n_blobs=1)
    # Recover blob parameters from the same random stream the generator uses
    g = torch.Generator().manual_seed(5)
    u = [torch.rand(20, 1, 1, generator=g) for _ in range(6)]
    px, py, w, amp = u[0], u[1], 0.06 + 0.08 * u[2], 0.5 + 0.5 * u[3]
    cx, cy = inp[:, 1], inp[:, 2]
    x = torch.arange(size) / size
    X, Y = torch.meshgrid(x, x, indexing="ij")
    var = w**2 + 2 * NU * T
    exact = 0
    for i in (-1, 0, 1):  # periodic images
        for j in (-1, 0, 1):
            dx = X - (px + cx * T) % 1.0 + i
            dy = Y - (py + cy * T) % 1.0 + j
            exact = exact + torch.exp(-(dx**2 + dy**2) / (2 * var))
    exact = amp * w**2 / var * exact
    err = (out[:, 0] - exact).abs().max().item()
    print(f"resolution {size}: max difference from closed form {err:.2e}")
    assert err < 2e-3
print("OK: solver matches the closed-form solution")
