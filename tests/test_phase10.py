"""Phase 10: core learning-rate multiplier, hard-data configuration."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from swe import data, hybrid, train

CFG = json.loads(Path("configs/experiment.json").read_text())


def tiny(kind):
    torch.manual_seed(0)
    return hybrid.make_model(kind, {**CFG, "width": 8, "modes": 4, "layers": 2, "head_width": 8}, [0.05, 0.05, 0.05])


def test_core_lr_multiplier_is_applied_only_to_core():
    model = tiny("matched")
    x = torch.randn(8, 3, 16, 16) * 0.05 + torch.tensor([1.0, 0, 0]).view(1, 3, 1, 1)
    cfg = {**CFG, "epochs": 1, "batch": 4, "core_lr_mult": 10.0, "width": 8}
    captured = {}
    orig = torch.optim.Adam

    class Spy(orig):
        def __init__(self, groups, *a, **k):
            captured["lrs"] = [g["lr"] for g in groups]
            captured["sizes"] = [sum(p.numel() for p in g["params"]) for g in groups]
            super().__init__(groups, *a, **k)

    torch.optim.Adam = Spy
    try:
        train.fit(model, (x, x), (x, x), cfg, 0, "/tmp/_p10.pt", [0.05] * 3, log=lambda s: None)
    finally:
        torch.optim.Adam = orig
    assert captured["lrs"] == [CFG["lr"], CFG["lr"] * 10]
    assert captured["sizes"][1] == hybrid.core_parameters(model) == 16


def test_fno_has_single_group():
    model = tiny("fno")
    assert not any(n.startswith("core.") for n, _ in model.named_parameters())


def test_hard_config_is_distinct_and_valid():
    hard = json.loads(Path("configs/data_hard.json").read_text())
    easy = json.loads(Path("configs/data.json").read_text())
    seeds = lambda c: {s for sp in c["splits"].values() for s in range(sp["first_seed"], sp["first_seed"] + sp["n"])}
    assert not seeds(hard) & seeds(easy)
    for a, b in zip(hard["splits"].values(), list(hard["splits"].values())[1:]):
        assert a["first_seed"] + a["n"] <= b["first_seed"]
    assert hard["initial"]["amplitude"][0] > easy["initial"]["amplitude"][1] - 1e-9


def test_hard_trajectory_is_valid_and_reproducible():
    hard = json.loads(Path("configs/data_hard.json").read_text())
    a = data.trajectory(130000, hard)
    b = data.trajectory(130000, hard)
    assert np.isfinite(a).all() and a[:, 0].min() > 0.3
    assert np.array_equal(a, b)
    mass = a[:, 0].mean((-2, -1))
    assert np.abs(mass - mass[0]).max() < 1e-9
