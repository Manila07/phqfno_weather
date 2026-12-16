"""Phase 3: generate the dataset, check it, and plot it.  Run: python scripts/02_make_dataset.py"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, exact


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def main():
    cfg = json.loads(Path("configs/data.json").read_text())
    start = time.time()
    data.generate(cfg, "data/swe")
    report = {"generation_minutes": round((time.time() - start) / 60, 1), "splits": {}}

    for name in cfg["splits"]:
        f, _ = data.load(name)
        h, u, v = f[:, :, 0].astype(np.float64), f[:, :, 1].astype(np.float64), f[:, :, 2].astype(np.float64)
        drift = []
        for q in (h, h * u, h * v):
            total = q.mean((-2, -1))
            drift.append(float(np.max(np.abs(total - total[:, :1]))))
        report["splits"][name] = {
            "trajectories": len(f), "pairs": len(f) * (f.shape[1] - 1),
            "finite": bool(np.isfinite(f).all()), "min_h": float(h.min()), "max_h": float(h.max()),
            "max_speed": float(np.sqrt(u**2 + v**2).max()),
            "max_froude": float((np.sqrt(u**2 + v**2) / np.sqrt(h)).max()),
            "mass_momentum_drift": drift, "size_MB": round(Path(f"data/swe/{name}.npz").stat().st_size / 1e6, 1)}

    # How accurate are the labels themselves? Compare with a solver twice as fine.
    errors = []
    for seed in range(30000, 30008):
        a, b = data.trajectory(seed, cfg), data.trajectory(seed, cfg, solver_grid=256)
        errors.append([rel(a[k, 0] - 1, b[k, 0] - 1) for k in range(1, len(cfg["times"]))])
    report["label_error_h_by_time"] = np.mean(errors, axis=0).tolist()

    meta = json.loads(Path("data/swe/metadata.json").read_text())
    p = meta["splits"]["train"]["parameters"]
    values = {"bumps per sample": [len(s["bumps"]) for s in p],
              "bump height": [b["amplitude"] for s in p for b in s["bumps"]],
              "bump width": [b["width"] for s in p for b in s["bumps"]],
              "initial max speed": [s["max_speed"] for s in p]}
    report["train_parameters"] = {k: [float(np.min(v)), float(np.mean(v)), float(np.max(v))] for k, v in values.items()}

    out = Path("results_swe/phase3")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(json.dumps(report, indent=1))
    (out / "metadata.json").write_text(json.dumps(meta))

    fig, ax = plt.subplots(1, 4, figsize=(14, 3), layout="constrained")
    for a, (k, v) in zip(ax, values.items()):
        a.hist(v, bins=3 if k == "bumps per sample" else 20)
        a.set_title(k)
    fig.savefig(out / "parameters.png", dpi=120)

    f, _ = data.load("train")
    fig, ax = plt.subplots(4, 4, figsize=(11, 10), layout="constrained")
    for row in range(4):
        s = f[row]
        lim = np.abs(s[:, 0] - 1).max()
        for col, k in enumerate((0, 1, 3, 5)):
            ax[row, col].imshow(s[k, 0] - 1, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax[row, col].set_title(f"sample {row}, t={cfg['times'][k]:.1f}")
            ax[row, col].axis("off")
    fig.suptitle("Height change h - 1 (colour scale per row)")
    fig.savefig(out / "samples.png", dpi=110)
    print(json.dumps({k: v for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
