"""Dataset generation and loading.

Saved array `fields`: float32, shape (trajectories, times, 3, 64, 64), channels (h, u, v).
Learning pairs: input = fields[i, k], target = fields[i, k+1]  (one step = 0.1 time units).
"""
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import initial, solver


def coarsen(a, factor):
    n = a.shape[-1] // factor
    return a.reshape(*a.shape[:-2], n, factor, n, factor).mean((-3, -1))


def trajectory(seed, cfg, solver_grid=None):
    """One simulation. Returns primitive fields (times, 3, n, n) in float64."""
    fine = solver_grid or cfg["solver_grid"]
    params = initial.sample_parameters(seed, **cfg["initial"])
    U0 = solver.to_conserved(*initial.build_fields(params, fine))
    states = np.concatenate([U0[None], solver.simulate(U0, cfg["times"][1:], cfg["g"], cfg["cfl"])])
    states = coarsen(states, fine // cfg["data_grid"])  # average conserved variables
    return np.stack([solver.to_primitive(U) for U in states])


def _job(args):
    return trajectory(*args)


def generate(cfg, out_dir, processes=2):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"config": cfg, "channels": ["h", "u", "v"], "layout": "(trajectory, time, channel, y, x)",
            "domain": "[0,1) x [0,1)", "boundary": "periodic", "source_terms": "none",
            "numpy": np.__version__, "splits": {}}
    for name, split in cfg["splits"].items():
        seeds = list(range(split["first_seed"], split["first_seed"] + split["n"]))
        with Pool(processes) as pool:
            fields = np.stack(pool.map(_job, [(s, cfg) for s in seeds], chunksize=4)).astype(np.float32)
        np.savez_compressed(out / f"{name}.npz", fields=fields, seeds=np.array(seeds),
                            times=np.array(cfg["times"]))
        meta["splits"][name] = {
            "seeds": [seeds[0], seeds[-1]], "shape": list(fields.shape),
            "sha256": hashlib.sha256(fields.tobytes()).hexdigest(),
            "parameters": [initial.sample_parameters(s, **cfg["initial"]) for s in seeds]}
        print(f"{name}: {fields.shape}", flush=True)
    (out / "metadata.json").write_text(json.dumps(meta, indent=1))


def load(split, data_dir="data/swe"):
    with np.load(Path(data_dir) / f"{split}.npz") as f:
        return f["fields"], f["seeds"]


def pairs(fields):
    """(N, T, 3, n, n) -> inputs and targets of shape (N*(T-1), 3, n, n)."""
    x = fields[:, :-1].reshape(-1, *fields.shape[2:])
    y = fields[:, 1:].reshape(-1, *fields.shape[2:])
    return x, y
