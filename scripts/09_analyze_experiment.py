"""Statistics, tables and figures from the run files named in the config (default: Phase 7, easy data; Phase 10: configs/hard_experiment.json).
Run: python scripts/09_analyze_experiment.py [config]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, evaluate, exact, hybrid, train

CFG_PATH = sys.argv[1] if len(sys.argv) > 1 else "configs/experiment.json"
CFG = json.loads(Path(CFG_PATH).read_text())
OUT = Path(CFG.get("results_dir", "results_swe/phase7"))
RUNS = Path(CFG.get("out_dir", str(OUT / "runs")))
DATA_DIR, SHIFT_DIR = CFG.get("data_dir", "data/swe"), CFG.get("shift_dir", "data/swe")
PROTOCOL = CFG.get("protocol", "docs/phase7_protocol.md")
LABEL = hybrid.LABELS
KINDS = [k for k in hybrid.KINDS if k in CFG["models"]]
NK = len(KINDS)
SETS = ["bigger_bumps", "faster_flow", "narrower_bumps", "more_bumps", "gravity_1.5", "resolution_32", "resolution_128"]
SET_TITLE = {"test": "test (in distribution)", "bigger_bumps": "bigger bumps", "faster_flow": "faster initial flow",
             "narrower_bumps": "narrower bumps", "more_bumps": "more bumps", "gravity_1.5": "gravity g = 1.5 (not an input)",
             "resolution_32": "resolution 32", "resolution_128": "resolution 128"}
MARGIN = 5.0  # percent; see the protocol

runs = {k: {} for k in KINDS}
OUT.mkdir(parents=True, exist_ok=True)
for p in sorted(RUNS.glob("*.json")):
    r = json.loads(p.read_text())
    runs[r["kind"]][r["seed"]] = r
seeds = sorted(set.intersection(*(set(v) for v in runs.values())))
n = len(seeds)
assert n >= 2, "need at least two complete seeds"
tcrit = stats.t.ppf(0.975, n - 1)


def arr(kind, getter):
    return np.array([getter(runs[kind][s]) for s in seeds], dtype=float)


def one_step(r, name="test"):
    return 100 * r["scores"][name]["one_step"]["rel_l2_all"]


def ci(x):
    half = tcrit * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def compare(a, b, name="test"):
    """Paired comparison of model a against model b on one set. Negative difference favours a."""
    x, y = arr(a, lambda r: one_step(r, name)), arr(b, lambda r: one_step(r, name))
    d = x - y
    m, lo, hi = ci(d)
    return {"diff": (m, lo, hi), "rel": tuple(100 * v / y.mean() for v in (m, lo, hi)), "wins": int((d < 0).sum()),
            "t_p": float(stats.ttest_rel(x, y).pvalue),
            "w_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}


L = [f"# Results ({RUNS.parent.name}, {n} seeds: {seeds})", "",
     "Relative L2 errors are in %, on the held-out test set unless stated. Intervals are 95% t-intervals over seeds.", ""]

# ---- main table
L += ["## Accuracy (one step of 0.1 time units, 500 test pairs)", "",
      "| Model | Parameters | Core weights | Rel. L2 mean | SD | 95% CI | MSE (h-1) | RMSE (h-1) | RMSE u | RMSE v | Mean-depth error, rollout |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for k in KINDS:
    v = arr(k, one_step)
    m, lo, hi = ci(v)
    g = lambda var, key: arr(k, lambda r: r["scores"]["test"]["one_step"][var][key]).mean()
    L.append(f"| {LABEL[k]} | {runs[k][seeds[0]]['parameters']:,} | {runs[k][seeds[0]]['core_parameters']} | {m:.3f} | {v.std(ddof=1):.3f} | "
             f"{lo:.3f} to {hi:.3f} | {g('h - 1', 'mse'):.2e} | {g('h - 1', 'rmse'):.2e} | {g('u', 'rmse'):.2e} | {g('v', 'rmse'):.2e} | "
             f"{arr(k, lambda r: r['scores']['test']['rollout_mass_error']).mean():.1e} |")

# ---- paired comparisons and the outcome rule
primary = ["fno", "matched", "quantum_noent"]
secondary = ["mlp"] if "mlp" in KINDS else []
cmp_ = {b: compare("quantum", b) for b in primary + secondary}
order = sorted(range(3), key=lambda i: cmp_[primary[i]]["t_p"])
run_max = 0.0
for rank, i in enumerate(order):
    run_max = max(run_max, min(1.0, (3 - rank) * cmp_[primary[i]]["t_p"]))
    cmp_[primary[i]]["holm"] = run_max
L += ["", "## Paired comparisons: FNO+quantum minus comparison model (negative favours the quantum model)", "",
      "| Compared with | Difference (points) | 95% CI | Relative difference | 95% CI | Quantum better in | t-test p | Holm p | Wilcoxon p |",
      "|---|---|---|---|---|---|---|---|---|"]
for b in primary + secondary:
    c = cmp_[b]
    L.append(f"| {LABEL[b]}{'' if b in primary else ' (secondary)'} | {c['diff'][0]:+.4f} | {c['diff'][1]:+.4f} to {c['diff'][2]:+.4f} | "
             f"{c['rel'][0]:+.1f}% | {c['rel'][1]:+.1f}% to {c['rel'][2]:+.1f}% | {c['wins']}/{n} | {c['t_p']:.3f} | "
             f"{c['holm']:.3f} | {c['w_p']:.3f} |" if b in primary else
             f"| {LABEL[b]} (secondary) | {c['diff'][0]:+.4f} | {c['diff'][1]:+.4f} to {c['diff'][2]:+.4f} | {c['rel'][0]:+.1f}% | "
             f"{c['rel'][1]:+.1f}% to {c['rel'][2]:+.1f}% | {c['wins']}/{n} | {c['t_p']:.3f} | n/a | {c['w_p']:.3f} |")
improve = all(cmp_[b]["rel"][0] <= -MARGIN and cmp_[b]["holm"] < 0.05 for b in primary)
worse = cmp_["fno"]["rel"][0] >= MARGIN and cmp_["fno"]["holm"] < 0.05
none = all(-MARGIN <= cmp_[b]["rel"][1] and cmp_[b]["rel"][2] <= MARGIN for b in primary)
outcome = "IMPROVEMENT" if improve else "WORSE than the plain FNO" if worse else \
    "NO MEASURABLE DIFFERENCE (all intervals inside +-5%)" if none else "INCONCLUSIVE (intervals are wider than the +-5% margin)"
L += ["", f"**Outcome by the pre-set rules ({PROTOCOL}): {outcome}.**"]
summary = {"outcome": outcome, "n_seeds": n, "comparisons": cmp_}

# ---- horizons
steps = 5
L += ["", "## Prediction error against horizon (rollout from t = 0, relative L2 %, mean and 95% CI half-width)", "",
      "| Model | t=0.1 | t=0.2 | t=0.3 | t=0.4 | t=0.5 |", "|---|---|---|---|---|---|"]
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for j, k in enumerate(KINDS):
    cells, means = [], []
    for h in range(steps):
        v = arr(k, lambda r: 100 * r["scores"]["test"]["rollout_rel_l2"][h])
        m, lo, hi = ci(v)
        cells.append(f"{m:.2f} ± {hi - m:.2f}")
        means.append((m, hi - m))
    L.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    ax.errorbar(np.arange(1, steps + 1) + 0.03 * (j - (NK - 1) / 2), [a for a, _ in means], yerr=[b for _, b in means], marker="o", ms=4, capsize=2, label=LABEL[k])
ax.set_xticks(range(1, steps + 1), [f"{0.1 * i:.1f}" for i in range(1, steps + 1)])
ax.set_xlabel("time")
ax.set_ylabel("relative L2 (%)")
ax.legend(fontsize=8)
fig.savefig(OUT / "rollout_error.png", dpi=300)

# ---- reference solutions on every set
fs = {"test": data.load("test", DATA_DIR)[0]}
fs.update({s: np.load(f"{SHIFT_DIR}/shift_{s}.npz")["fields"] for s in SETS})
meta = json.loads((OUT / "shift_sets.json").read_text())
tr_pairs = [a.copy() for a in data.pairs(data.load("train", DATA_DIR)[0])]
scale = train.channel_scales(__import__("torch").from_numpy(tr_pairs[0]))


def reference(fields, g):
    f = fields.astype(np.float64)
    x, y = data.pairs(fields)
    x, y = x.astype(np.float64), y.astype(np.float64)
    nochange = evaluate.metrics(x, y, scale)["rel_l2_all"]
    one = np.stack(exact.linear_wave(x[:, 0], x[:, 1], x[:, 2], 0.1, g), axis=1)
    return {"no change": 100 * nochange, "linear wave": 100 * evaluate.metrics(one, y, scale)["rel_l2_all"]}


# ---- generalisation
L += ["", "## Generalisation: one-step relative L2 (%), mean over seeds (exploratory, no significance claims)", "",
      "| Test set | " + " | ".join(LABEL[k] for k in KINDS) + " | Quantum vs FNO, relative difference (95% CI) | No change | Linear wave g=1 |", "|" + "---|" * (NK + 4)]
gen = {}
for name in ["test"] + SETS:
    means = [arr(k, lambda r: one_step(r, name)).mean() for k in KINDS]
    c = compare("quantum", "fno", name)
    g_set = meta[name]["g"] if name in meta else 1.0
    ref = reference(fs[name], 1.0)
    extra = f" (true g: {reference(fs[name], g_set)['linear wave']:.2f})" if g_set != 1.0 else ""
    L.append(f"| {SET_TITLE[name]} | " + " | ".join(f"{m:.3f}" for m in means) + f" | {c['rel'][0]:+.1f}% ({c['rel'][1]:+.1f} to {c['rel'][2]:+.1f}) | "
             f"{ref['no change']:.1f} | {ref['linear wave']:.2f}{extra} |")
    gen[name] = {"means": dict(zip(KINDS, means)), "quantum_vs_fno": c["rel"], "reference": ref}
summary["generalisation"] = gen
fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
names = ["test"] + SETS
w = 0.8 / NK
for j, k in enumerate(KINDS):
    ax.bar(np.arange(len(names)) + (j - (NK - 1) / 2) * w, [gen[s]["means"][k] for s in names], w, label=LABEL[k])
ax.plot(np.arange(len(names)), [gen[s]["reference"]["linear wave"] for s in names], "k_", ms=22, label="linear-wave formula")
ax.set_yscale("log")
ax.set_xticks(range(len(names)), [SET_TITLE[s].replace(" (", "\n(") for s in names], fontsize=7)
ax.set_ylabel("one-step relative L2 (%)")
ax.legend(fontsize=7, ncol=3)
fig.savefig(OUT / "generalisation.png", dpi=300)

# ---- seeds figure and training curves
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
mat = np.stack([arr(k, one_step) for k in KINDS], 1)
for row in mat:
    ax.plot(range(len(KINDS)), row, color="gray", alpha=0.4, marker="o", ms=3)
ax.errorbar(range(len(KINDS)), mat.mean(0), yerr=[ci(mat[:, j])[2] - mat[:, j].mean() for j in range(len(KINDS))], fmt="s", color="black", capsize=5, label="mean and 95% CI")
ax.set_xticks(range(len(KINDS)), [LABEL[k].replace(" ", "\n", 1) for k in KINDS], fontsize=8)
ax.set_ylabel("test relative L2 (%)")
ax.set_title("Each grey line is one seed")
ax.legend()
fig.savefig(OUT / "paired_seeds.png", dpi=300)
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for j, k in enumerate(KINDS):
    ax.plot(np.mean([[h["val"] for h in runs[k][s]["history"]] for s in seeds], 0), label=LABEL[k], color=f"C{j}")
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("validation relative L2 (mean over seeds)")
ax.legend(fontsize=8)
fig.savefig(OUT / "validation_curves.png", dpi=300)

# ---- cost
L += ["", "## Cost", "", "| Model | Training minutes per run (mean) | Circuits executed in training | Best epoch (mean) |", "|---|---|---|---|"]
for k in KINDS:
    circ = arr(k, lambda r: (r["circuit_stats_training"] or {"circuits": 0})["circuits"]).mean()
    L.append(f"| {LABEL[k]} | {arr(k, lambda r: r['train_seconds'] / 60).mean():.1f} | {circ:,.0f} | {arr(k, lambda r: r['best_epoch']).mean():.1f} |")
L += ["", "Training times were measured with 2 runs sharing 2 CPU cores (1 thread each), so they are comparable between models but not to a dedicated machine."]
bench = OUT / "benchmark.json"
if bench.exists():
    b = json.loads(bench.read_text())
    L += ["", f"Benchmark ({b['machine']}, batch of 20 at 64x64, run alone):", "",
          "| Model | Training step (ms) | Inference, 1 state (ms) | Inference, batch of 20 (ms) | Peak memory (MB) |", "|---|---|---|---|---|"]
    for k in KINDS:
        L.append(f"| {LABEL[k]} | {b[k]['train_step_ms']:.0f} | {b[k]['infer_1_ms']:.1f} | {b[k]['infer_20_ms']:.1f} | {b[k]['peak_memory_mb']:.0f} |")
(OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print("\n".join(L).replace("±", "+/-"))
