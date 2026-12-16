"""Phase 7: generalisation test sets, generated like the main data but with one change each.
Run: python scripts/06_make_shift_sets.py"""
import copy
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data

SHIFTS = {  # name: (n trajectories, first seed, changes)
    "bigger_bumps": (50, 40000, {"initial": {"amplitude": [0.2, 0.35]}}),
    "faster_flow": (50, 41000, {"initial": {"max_speed": [0.1, 0.2]}}),
    "narrower_bumps": (50, 42000, {"initial": {"width": [0.04, 0.06]}}),
    "more_bumps": (50, 43000, {"initial": {"n_bumps": [4, 6]}}),
    "gravity_1.5": (50, 44000, {"g": 1.5}),
    "resolution_32": (50, 45000, {"data_grid": 32}),
    "resolution_128": (30, 46000, {"data_grid": 128, "solver_grid": 256}),
}


def _job(args):
    return data.trajectory(*args)


def main():
    base = json.loads(Path("configs/data.json").read_text())
    meta = {}
    for name, (n, first, change) in SHIFTS.items():
        cfg = copy.deepcopy(base)
        for k, v in change.items():
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
        seeds = list(range(first, first + n))
        with Pool(2) as pool:
            fields = np.stack(pool.map(_job, [(s, cfg) for s in seeds], chunksize=2)).astype(np.float32)
        np.savez_compressed(f"data/swe/shift_{name}.npz", fields=fields, seeds=np.array(seeds))
        h = fields[:, :, 0]
        meta[name] = {"change": change, "n": n, "g": cfg["g"], "shape": list(fields.shape),
                      "min_h": float(h.min()), "max_h": float(h.max()), "finite": bool(np.isfinite(fields).all())}
        print(name, meta[name], flush=True)
    Path("results_swe/phase7").mkdir(parents=True, exist_ok=True)
    Path("results_swe/phase7/shift_sets.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
