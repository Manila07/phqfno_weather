"""Stage 1 audit: independent re-computation of the paper's statistics from the raw run files.

Written separately from scripts/09_analyze_experiment.py (own t critical value, own paired t statistic, own Holm step)
and compared with its output and with the numbers printed in paper/paper.tex.  Run: python scripts/13_audit_statistics.py
"""
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TEX = (ROOT / "paper/paper.tex").read_text()
problems, checks = [], 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        problems.append(msg)


def load(run_dir):
    runs = {}
    for f in glob.glob(str(ROOT / run_dir / "*.json")):
        r = json.load(open(f))
        runs.setdefault(r["kind"], {})[r["seed"]] = r["scores"]["test"]["one_step"]["rel_l2_all"] * 100
    return runs


def mean_ci(x):
    n = len(x)
    half = stats.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / math.sqrt(n)
    return np.mean(x), np.mean(x) - half, np.mean(x) + half


def paired(a, b):
    d = a - b
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    p = 2 * (1 - stats.t.cdf(abs(t), n - 1))
    m, lo, hi = mean_ci(d)
    return {"rel": [100 * v / b.mean() for v in (m, lo, hi)], "t_p": p, "wins": int((d < 0).sum())}


def holm(ps):
    order = np.argsort(ps)
    out, run = np.zeros(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


report = {}
for name, run_dir, summ, models in [("A (easy)", "results_swe/phase7/runs", "results_swe/phase7/summary.json", None),
                                    ("B (hard)", "results_swe/phase10/runs", "results_swe/phase10/summary.json", None)]:
    runs = load(run_dir)
    seeds = sorted(set.intersection(*[set(v) for v in runs.values()]))
    S = json.load(open(ROOT / summ))
    arr = {k: np.array([runs[k][s] for s in seeds]) for k in runs}
    primary = ["fno", "matched", "quantum_noent"]
    res = {b: paired(arr["quantum"], arr[b]) for b in primary + (["mlp"] if "mlp" in arr else [])}
    h = holm(np.array([res[b]["t_p"] for b in primary]))
    for b, hp in zip(primary, h):
        res[b]["holm"] = float(hp)
    for b, r in res.items():
        c = S["comparisons"][b]
        check(np.allclose(r["rel"], c["rel"], atol=1e-8), f"{name} {b}: relative difference/CI differ from summary.json")
        check(abs(r["t_p"] - c["t_p"]) < 1e-9, f"{name} {b}: t-test p differs")
        check(r["wins"] == c["wins"], f"{name} {b}: win count differs")
        if "holm" in r:
            check(abs(r["holm"] - c["holm"]) < 1e-9, f"{name} {b}: Holm p differs")
    # the numbers printed in the paper
    for k, v in arr.items():
        m, lo, hi = mean_ci(v)
        if name.startswith("B") or True:
            check(f"{m:.3f}" in TEX, f"{name} {k}: mean {m:.3f} not found in paper.tex")
            check(f"[{lo:.3f}, {hi:.3f}]" in TEX, f"{name} {k}: CI [{lo:.3f}, {hi:.3f}] not found in paper.tex")
    fmt = lambda x: f"{x:+.1f}".replace("-", "$-$")
    for b in primary:
        a, lo, hi = res[b]["rel"]
        check(f"{fmt(a)} & [{fmt(lo)}, {fmt(hi)}]" in TEX, f"{name} {b}: '{fmt(a)} [{fmt(lo)}, {fmt(hi)}]' not found in paper.tex")
    # the outcome rule, recomputed
    within = all(max(abs(res[b]["rel"][1]), abs(res[b]["rel"][2])) < 5 for b in primary)
    improve = all(res[b]["rel"][0] <= -5 and res[b]["holm"] < 0.05 for b in primary)
    worse = res["fno"]["rel"][0] >= 5 and res["fno"]["holm"] < 0.05
    outcome = "improvement" if improve else "worse" if worse else "no measurable difference" if within else "inconclusive"
    check(outcome in S["outcome"].lower() or outcome.split()[0] in S["outcome"].lower(), f"{name}: outcome differs ({outcome} vs {S['outcome']})")
    report[name] = {"seeds": len(seeds), "outcome": outcome,
                    "means": {k: round(float(v.mean()), 4) for k, v in arr.items()},
                    "comparisons": {b: {"rel": [round(x, 2) for x in r["rel"]], "t_p": round(r["t_p"], 3), "holm": round(r.get("holm", float("nan")), 3)} for b, r in res.items()}}

# other numbers quoted in the text
B = json.load(open(ROOT / "results_swe/phase7/benchmark.json"))
ratio = B["quantum"]["train_step_ms"] / B["fno"]["train_step_ms"]
check(abs(ratio - 2.57) < 0.02, f"training-step ratio {ratio:.2f} differs from the 2.6 quoted")
check("2.6 times" in TEX, "paper does not state the 2.6x cost ratio")
pilot = json.load(open(ROOT / "results_swe/phase10/pilot/fno_ep30_s100.json"))["test_one_step_rel_l2"] * 100
lab = json.load(open(ROOT / "results_swe/phase10/dataset_report.json"))["label_error_h_by_time"][0] * 100
check(abs(pilot / lab - 5.1) < 0.1, f"headroom ratio {pilot / lab:.2f} differs from 5.1")
report["quoted"] = {"cost_ratio": round(ratio, 3), "headroom_ratio": round(pilot / lab, 2), "label_error_t01_percent": round(lab, 3)}
report["checks_run"], report["problems"] = checks, problems
(ROOT / "results_swe/audit").mkdir(exist_ok=True)
(ROOT / "results_swe/audit/statistics_audit.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
sys.exit(1 if problems else 0)
