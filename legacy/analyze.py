"""Statistics, tables and figures from results/. Follows PROTOCOL.md. Run: python analyze.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from experiment import NAMES, SHIFTS

# python analyze.py            -> 2D advection-diffusion
# python analyze.py burgers    -> 1D Burgers
out = Path("results")
if "burgers" in sys.argv[1:]:
    from burgers import SHIFTS
    out = Path("results_burgers")
runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
by = {k: {r["seed"]: r for r in runs if r["model"] == k} for k in NAMES}
seeds = sorted(set.intersection(*(set(v) for v in by.values())))
n = len(seeds)
assert n >= 2, "need at least 2 complete seeds"


dp = 3 if "burgers" in sys.argv[1:] else 2


def values(kind, shift="in distribution"):
    return np.array([100 * by[kind][s]["scores"][shift] for s in seeds])


def ci(x):
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - half, x.mean() + half


lines = [f"# Results ({n} seeds). Errors are relative L2 in %.", "", "## Accuracy, in distribution", "",
         "| Model | Parameters | Trainable core weights | Mean | SD | 95% CI |", "|---|---|---|---|---|---|"]
core = {"fno": 0, "fno_mlp": 58, "phqfno": 16, "no_entangle": 16, "matched": 16}
for k, name in NAMES.items():
    m, lo, hi = ci(values(k))
    lines.append(f"| {name} | {by[k][seeds[0]]['params']:,} | {core[k]} | {m:.{dp}f} | "
                 f"{values(k).std(ddof=1):.{dp}f} | {lo:.{dp}f} to {hi:.{dp}f} |")

comparisons = ["fno", "matched", "no_entangle", "fno_mlp"]
rows = []
for k in comparisons:
    d = values("phqfno") - values(k)
    rows.append({"k": k, "d": ci(d), "wins": int((d < 0).sum()), "p": stats.ttest_rel(values("phqfno"), values(k)).pvalue,
                 "w": stats.wilcoxon(d).pvalue, "rel": -100 * d.mean() / values(k).mean()})
# Holm correction over the three primary comparisons
order = sorted(range(3), key=lambda i: rows[i]["p"])
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (3 - rank) * rows[i]["p"]))
    rows[i]["holm"] = running

lines += ["", "## Paired comparisons: FNO+quantum minus other (negative favours quantum)", "",
          "| Compared with | Difference (points) | 95% CI | Quantum better in | t-test p | Holm p | Wilcoxon p | Error reduction |",
          "|---|---|---|---|---|---|---|---|"]
for r in rows:
    m, lo, hi = r["d"]
    holm = f"{r['holm']:.3f}" if "holm" in r else "secondary"
    lines.append(f"| {NAMES[r['k']]} | {m:+.4f} | {lo:+.4f} to {hi:+.4f} | {r['wins']}/{n} seeds | "
                 f"{r['p']:.3f} | {holm} | {r['w']:.3f} | {r['rel']:+.1f}% |")
helps = all(r["holm"] < 0.05 and r["rel"] >= 5 for r in rows[:3])
lines += ["", f"**Pre-set criterion for 'the circuit helps': {'MET' if helps else 'NOT MET'}.**"]

ref = json.loads((out / "reference.json").read_text())
lines += ["", "## Generalization (mean ± 95% half-width)", "",
          "| Test set | " + " | ".join([*NAMES.values(), *ref["in distribution"]]) + " |",
          "|" + "---|" * (1 + len(NAMES) + len(ref["in distribution"]))]
for shift in SHIFTS:
    cells = []
    for k in NAMES:
        m, lo, hi = ci(values(k, shift))
        cells.append(f"{m:.{dp}f} ± {hi - m:.{dp}f}")
    cells += [f"{100 * v:.1f}" for v in ref[shift].values()]
    lines.append(f"| {shift} | " + " | ".join(cells) + " |")

bench = out / "benchmark.json"
if bench.exists():
    b = json.loads(bench.read_text())
    lines += ["", f"## Efficiency ({b['machine']}, batch of 20 at 64x64)", "",
              "| Model | Training step (ms) | Inference (ms per batch) | Extra peak memory in training (MB) |",
              "|---|---|---|---|"]
    for k, name in NAMES.items():
        lines.append(f"| {name} | {b[k]['train_ms']:.0f} | {b[k]['infer_ms']:.0f} | {b[k]['train_mem_mb']:.0f} |")
(out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines).replace("±", "+/-"))

fig, ax = plt.subplots(figsize=(8, 4.5))
data = np.stack([values(k) for k in NAMES], axis=1)
for row in data:
    ax.plot(range(len(NAMES)), row, color="gray", alpha=0.35, marker="o", ms=3)
ax.errorbar(range(len(NAMES)), data.mean(0), yerr=[ci(values(k))[2] - ci(values(k))[0] for k in NAMES],
            fmt="s", color="black", capsize=5, label="mean and 95% CI")
ax.set_xticks(range(len(NAMES)), [v.replace(" ", "\n", 1) for v in NAMES.values()])
ax.set_ylabel("Test relative L2 (%)")
ax.set_title("Each grey line is one seed")
ax.legend()
fig.tight_layout()
fig.savefig(out / "paired_seeds.png", dpi=150)
