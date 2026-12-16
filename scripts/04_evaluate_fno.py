"""Phase 4: evaluate the trained FNO on the test set.  Run: python scripts/04_evaluate_fno.py"""
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, exact, train

OUT = Path("results_swe/phase4")
OFFSET = np.array([1.0, 0.0, 0.0]).reshape(3, 1, 1)
NAMES = ["h - 1", "u", "v"]


def metrics(pred, true, scale):
    """pred, true: (N, 3, n, n) physical units."""
    d = pred - true
    ref = true - OFFSET
    out = {"rel_l2_all": float(np.mean(np.linalg.norm((d / scale).reshape(len(d), -1), axis=1)
                                       / np.linalg.norm((ref / scale).reshape(len(d), -1), axis=1)))}
    for c, name in enumerate(NAMES):
        e, r = d[:, c].reshape(len(d), -1), ref[:, c].reshape(len(d), -1)
        out[name] = {"rel_l2": float(np.mean(np.linalg.norm(e, axis=1) / np.linalg.norm(r, axis=1))),
                     "mse": float(np.mean(e**2)), "rmse": float(np.sqrt(np.mean(e**2)))}
    return out


def linear_rollout(start, steps, dt=0.1):
    return np.stack([np.stack(exact.linear_wave(start[:, 0], start[:, 1], start[:, 2], dt * k), axis=1)
                     for k in range(1, steps + 1)], axis=1)


@torch.no_grad()
def predict(model, x, batch=50):
    return torch.cat([model(b) for b in x.split(batch)]).numpy().astype(np.float64)


def main():
    cfg = json.loads(Path("configs/fno.json").read_text())
    fields = data.load("test")[0]
    x, y = data.pairs(fields)
    xt = torch.from_numpy(x.copy())
    x64, y64, f64 = x.astype(np.float64), y.astype(np.float64), fields.astype(np.float64)
    steps = fields.shape[1] - 1
    scale = np.array(train.load_checkpoint(OUT / "fno_seed0.pt")[1]["scale"]).reshape(3, 1, 1)

    results = {"baselines": {}, "seeds": {}}
    base = {"No change": (x64, np.repeat(f64[:, :1], steps, axis=1)),
            "Linear wave (no learning)": (linear_rollout(x64, 1)[:, 0], linear_rollout(f64[:, 0], steps))}
    for name, (one, roll) in base.items():
        results["baselines"][name] = {
            "one_step": metrics(one, y64, scale),
            "rollout": [metrics(roll[:, k], f64[:, k + 1], scale) for k in range(steps)]}

    histories = {}
    for seed in cfg["seeds"]:
        model, ck = train.load_checkpoint(OUT / f"fno_seed{seed}.pt")
        hist = json.loads((OUT / f"history_seed{seed}.json").read_text())
        histories[seed] = hist["history"]
        one = predict(model, xt)
        with torch.no_grad():
            roll = torch.cat([model.rollout(b, steps) for b in
                              torch.from_numpy(fields[:, 0].copy()).split(50)]).numpy().astype(np.float64)
        best = hist["history"][ck["info"]["epoch"] - 1]
        mass = roll[:, :, 0].mean((-2, -1)) - f64[:, :1, 0].mean((-2, -1))
        results["seeds"][seed] = {
            "best_epoch": ck["info"]["epoch"], "train_loss": best["train"], "val_loss": best["val"],
            "train_minutes": hist["train_seconds"] / 60, "parameters": hist["parameters"],
            "one_step": metrics(one, y64, scale),
            "rollout": [metrics(roll[:, k], f64[:, k + 1], scale) for k in range(steps)],
            "max_mass_error": float(np.abs(mass).max())}

    model = train.load_checkpoint(OUT / "fno_seed0.pt")[0]
    timing = {}
    for b in (1, 20):
        t = []
        with torch.no_grad():
            for _ in range(30):
                s = time.perf_counter()
                model(xt[:b])
                t.append(time.perf_counter() - s)
        timing[f"batch_{b}_ms"] = 1000 * statistics.median(t)
    results["inference"] = timing
    results["machine"] = f"{platform.system()} {platform.machine()}, {torch.get_num_threads()} CPU threads, torch {torch.__version__}"

    ref = {k: v["one_step"]["rel_l2_all"] for k, v in results["baselines"].items()}
    results["gate"] = {str(s): {"beats_baselines": r["one_step"]["rel_l2_all"] < min(ref.values()),
                                "no_severe_overfit": r["val_loss"] < 1.5 * r["train_loss"]}
                       for s, r in results["seeds"].items()}
    passed = all(all(v.values()) for v in results["gate"].values())
    results["gate_passed"] = passed
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    def ms(get, fmt="{:.2f}", mult=100):
        v = [mult * get(r) for r in results["seeds"].values()]
        return f"{fmt.format(np.mean(v))} ± {fmt.format(np.std(v, ddof=1))}"

    lines = ["# Classical FNO: test results", "", f"Machine: {results['machine']}", "",
             "## One step (0.1 time units), 500 test pairs. FNO: mean ± SD over 3 seeds.", "",
             "| Method | Rel. L2 all (%) | Rel. L2 h-1 (%) | Rel. L2 u (%) | Rel. L2 v (%) |", "|---|---|---|---|---|"]
    for name, r in results["baselines"].items():
        o = r["one_step"]
        lines.append(f"| {name} | {100*o['rel_l2_all']:.2f} | " + " | ".join(f"{100*o[n]['rel_l2']:.2f}" for n in NAMES) + " |")
    lines.append("| FNO | " + ms(lambda r: r["one_step"]["rel_l2_all"]) + " | " +
                 " | ".join(ms(lambda r, n=n: r["one_step"][n]["rel_l2"]) for n in NAMES) + " |")
    lines += ["", "| Variable | FNO MSE | FNO RMSE |", "|---|---|---|"]
    for n in NAMES:
        lines.append(f"| {n} | " + ms(lambda r: r["one_step"][n]["mse"], "{:.2e}", 1) + " | "
                     + ms(lambda r: r["one_step"][n]["rmse"], "{:.2e}", 1) + " |")
    lines += ["", "## Rollout from t=0 (predictions fed back in): relative L2 all channels (%)", "",
              "| Method | t=0.1 | t=0.2 | t=0.3 | t=0.4 | t=0.5 |", "|---|---|---|---|---|---|"]
    for name, r in results["baselines"].items():
        lines.append(f"| {name} | " + " | ".join(f"{100*m['rel_l2_all']:.2f}" for m in r["rollout"]) + " |")
    lines.append("| FNO | " + " | ".join(ms(lambda r, k=k: r["rollout"][k]["rel_l2_all"]) for k in range(steps)) + " |")
    lines += ["", "## Training", "", "| Seed | Best epoch | Train loss | Val loss | Minutes | Largest mean-depth error in rollout |",
              "|---|---|---|---|---|---|"]
    for s, r in results["seeds"].items():
        lines.append(f"| {s} | {r['best_epoch']} | {r['train_loss']:.5f} | {r['val_loss']:.5f} | "
                     f"{r['train_minutes']:.1f} | {r['max_mass_error']:.1e} |")
    lines += ["", f"Trainable parameters: {results['seeds'][cfg['seeds'][0]]['parameters']:,}. "
              f"Inference: {timing['batch_1_ms']:.1f} ms per state, {timing['batch_20_ms']:.0f} ms per batch of 20.",
              "", f"**Baseline gate (docs/phase4_pass_limits.md): {'PASSED' if passed else 'FAILED'}.**"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).replace("±", "+/-"))

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for seed, h in histories.items():
        ax.plot([e["epoch"] for e in h], [e["train"] for e in h], color=f"C{seed}", label=f"train, seed {seed}")
        ax.plot([e["epoch"] for e in h], [e["val"] for e in h], color=f"C{seed}", ls="--", label=f"validation, seed {seed}")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("relative L2")
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(OUT / "training_curves.png", dpi=300)

    i = 0  # first test trajectory, not hand-picked
    with torch.no_grad():
        roll = model.rollout(torch.from_numpy(fields[i:i + 1, 0].copy()), steps)[0].numpy()
    shown = [0, 2, 4]
    for name, get, cmap, signed in [("height", lambda s: s[0] - 1, "RdBu_r", True),
                                    ("speed", lambda s: np.hypot(s[1], s[2]), "viridis", False)]:
        fig, ax = plt.subplots(3, 3, figsize=(10, 9), layout="constrained")
        for col, k in enumerate(shown):
            true, pred = get(fields[i, k + 1]), get(roll[k])
            lim = np.abs(true).max()
            kw = dict(cmap=cmap, origin="lower", vmin=-lim if signed else 0, vmax=lim)
            for row, (img, label) in enumerate([(true, "true"), (pred, "FNO rollout")]):
                a = ax[row, col].imshow(img, **kw)
                ax[row, col].set_title(f"{label}, t={0.1*(k+1):.1f}")
                if name == "speed":
                    s = fields[i, k + 1] if row == 0 else roll[k]
                    q = np.arange(3, 64, 7)
                    ax[row, col].quiver(q, q, s[1][np.ix_(q, q)], s[2][np.ix_(q, q)], color="white")
            fig.colorbar(a, ax=ax[:2, col].tolist(), shrink=0.7)
            e = ax[2, col].imshow(np.abs(pred - true), cmap="magma", origin="lower")
            ax[2, col].set_title("absolute error (own scale)")
            fig.colorbar(e, ax=ax[2, col], shrink=0.8)
        for a in ax.flat:
            a.axis("off")
        fig.savefig(OUT / f"prediction_{name}.png", dpi=110)


if __name__ == "__main__":
    main()
