"""Phase 10: generate and check the harder dataset.  Run: python scripts/10_make_hard_dataset.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data

OUT = "data/swe_hard"


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def gradmax(h):
    """Largest finite-difference gradient of h (per cell) on the periodic 64 grid."""
    gx = np.abs(np.roll(h, -1, -1) - h)
    gy = np.abs(np.roll(h, -1, -2) - h)
    return np.maximum(gx, gy).max((-2, -1))


def main():
    cfg = json.loads(Path("configs/data_hard.json").read_text())
    start = time.time()
    data.generate(cfg, OUT)
    report = {"generation_minutes": round((time.time() - start) / 60, 1), "splits": {}}
    seeds_seen = []
    for name in cfg["splits"]:
        f, seeds = data.load(name, OUT)
        seeds_seen += list(seeds)
        h, u, v = f[:, :, 0].astype(np.float64), f[:, :, 1].astype(np.float64), f[:, :, 2].astype(np.float64)
        drift = []
        for q in (h, h * u, h * v):
            total = q.mean((-2, -1))
            drift.append(float(np.max(np.abs(total - total[:, :1]))))
        g = gradmax(h)
        report["splits"][name] = {
            "trajectories": len(f), "pairs": len(f) * (f.shape[1] - 1), "finite": bool(np.isfinite(f).all()),
            "min_h": float(h.min()), "max_h": float(h.max()), "max_speed": float(np.sqrt(u**2 + v**2).max()),
            "max_froude": float((np.sqrt(u**2 + v**2) / np.sqrt(h)).max()),
            "mass_momentum_drift": drift,
            "max_gradient_ratio_t05_over_t0": float(np.median(g[:, -1] / g[:, 0])),
            "size_MB": round(Path(f"{OUT}/{name}.npz").stat().st_size / 1e6, 1)}
    easy = []
    for name in ("train", "val", "test"):
        fe, _ = data.load(name)
        he = fe[:, :, 0].astype(np.float64)
        g = gradmax(he)
        easy.append(g[:, -1] / g[:, 0])
    report["easy_median_gradient_ratio_t05_over_t0"] = float(np.median(np.concatenate(easy)))
    report["seed_overlap"] = len(seeds_seen) - len(set(seeds_seen))
    # regeneration identity
    f, seeds = data.load("test", OUT)
    again = data.trajectory(int(seeds[3]), cfg).astype(np.float32)
    report["regeneration_max_difference"] = float(np.abs(again - f[3]).max())
    errors = []
    for seed in range(130000, 130008):
        a, b = data.trajectory(seed, cfg), data.trajectory(seed, cfg, solver_grid=256)
        errors.append([rel(a[k, 0] - 1, b[k, 0] - 1) for k in range(1, len(cfg["times"]))])
    report["label_error_h_by_time"] = np.mean(errors, axis=0).tolist()
    out = Path("results_swe/phase10")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
