"""Unit tests for the FNO, the loss and checkpoints. No dataset needed."""
import numpy as np
import pytest
import torch

from swe import train
from swe.fno import FNO2d, SpectralConv2d

CFG = {"width": 8, "modes": 6, "layers": 2, "head_width": 16, "epochs": 1, "batch": 4, "lr": 3e-3}


def state(b=4, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.tensor([1.0, 0, 0]).view(1, 3, 1, 1) + 0.05 * torch.randn(b, 3, n, n, generator=g)


@pytest.mark.parametrize("n", [32, 64, 96])
def test_shapes_and_resolutions(n):
    model = FNO2d()
    x = state(2, n)
    assert model(x).shape == (2, 3, n, n)
    assert model.rollout(x, 3).shape == (2, 3, 3, n, n)


def test_grid_too_small_raises():
    with pytest.raises(ValueError):
        FNO2d(modes=12)(state(1, 16))


def test_mode_truncation():
    layer = SpectralConv2d(1, 4)
    with torch.no_grad():
        for w in (layer.w_pos, layer.w_neg):
            w.copy_(torch.ones_like(w))  # identity on every kept mode
    n = 32
    x = torch.arange(n) / n
    Y, X = torch.meshgrid(x, x, indexing="ij")
    low = torch.sin(2 * np.pi * 2 * X) + torch.cos(2 * np.pi * 3 * Y)
    high = torch.sin(2 * np.pi * 9 * X)
    out = layer((low + high)[None, None])[0, 0]
    assert torch.allclose(out, low, atol=1e-5)  # low kept exactly, high removed


def test_shift_equivariance():
    torch.manual_seed(0)
    model = FNO2d(8, 6, 2, 16)
    x = state(1, 32)
    a = model(torch.roll(x, (5, 7), dims=(-2, -1)))
    b = torch.roll(model(x), (5, 7), dims=(-2, -1))
    assert torch.allclose(a, b, atol=1e-5)


def test_relative_l2_known_values():
    y = torch.ones(3, 2, 4, 4)
    assert torch.allclose(train.rel_l2(y, y), torch.zeros(3))
    assert torch.allclose(train.rel_l2(1.1 * y, y), torch.full((3,), 0.1))
    assert torch.allclose(train.rel_l2(0 * y, y), torch.ones(3))


def test_all_parameters_get_gradients_and_loss_falls():
    torch.manual_seed(0)
    model = FNO2d(8, 6, 2, 16, scale=(0.05, 0.05, 0.05))
    x, y = state(4, 32, 0), state(4, 32, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = train.loss_fn(model, x, y)
    first.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    for _ in range(30):
        opt.zero_grad()
        loss = train.loss_fn(model, x, y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.8 * first.item()


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    scale = (0.04, 0.05, 0.06)
    model = train.build_model(CFG, scale).eval()
    path = tmp_path / "m.pt"
    train.save_checkpoint(path, model, CFG, scale, {"seed": 0})
    again, ck = train.load_checkpoint(path)
    x = state()
    with torch.no_grad():
        assert torch.equal(model(x), again(x))
    assert ck["info"]["seed"] == 0 and torch.allclose(again.scale.flatten(), torch.tensor(scale))
