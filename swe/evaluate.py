"""Metrics and evaluation shared by the experiment scripts.

All errors are computed in physical units on h-1, u, v. 'rel_l2_all' divides each channel by its
training-set scale first, so h, u and v carry equal weight (the same quantity the loss uses).
"""
import numpy as np
import torch

from . import data

OFFSET = np.array([1.0, 0.0, 0.0]).reshape(3, 1, 1)
NAMES = ["h - 1", "u", "v"]


def metrics(pred, true, scale):
    """pred, true: (N, 3, n, n) in physical units; scale: (3,) normalisation."""
    scale = np.asarray(scale).reshape(3, 1, 1)
    d, ref = pred - true, true - OFFSET
    flat = lambda a: a.reshape(len(a), -1)
    out = {"rel_l2_all": float(np.mean(np.linalg.norm(flat(d / scale), axis=1) / np.linalg.norm(flat(ref / scale), axis=1)))}
    for c, name in enumerate(NAMES):
        e, r = flat(d[:, c]), flat(ref[:, c])
        out[name] = {"rel_l2": float(np.mean(np.linalg.norm(e, axis=1) / np.linalg.norm(r, axis=1))),
                     "mse": float(np.mean(e**2)), "rmse": float(np.sqrt(np.mean(e**2)))}
    return out


@torch.no_grad()
def evaluate_set(model, fields, scale, batch=50):
    """One-step metrics (all consecutive pairs) and a 5-step rollout from t=0."""
    model.eval()
    f = fields.astype(np.float64)
    steps = fields.shape[1] - 1
    x, y = data.pairs(fields)
    pred = torch.cat([model(b) for b in torch.from_numpy(x.copy()).split(batch)]).numpy().astype(np.float64)
    start = torch.from_numpy(fields[:, 0].copy())
    roll = torch.cat([model.rollout(b, steps) for b in start.split(batch)]).numpy().astype(np.float64)
    mass = np.abs(roll[:, :, 0].mean((-2, -1)) - f[:, 1:, 0].mean((-2, -1))) / f[:, 1:, 0].mean((-2, -1))
    return {"one_step": metrics(pred, y.astype(np.float64), scale),
            "rollout_rel_l2": [metrics(roll[:, k], f[:, k + 1], scale)["rel_l2_all"] for k in range(steps)],
            "rollout_mass_error": float(mass.max(axis=1).mean())}
