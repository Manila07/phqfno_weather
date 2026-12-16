"""Generate paper/paper.tex from results_swe/phase7 (all numbers come from the run files)."""
import json, glob, numpy as np
from scipy import stats
R = "results_swe/phase7/"
S = json.load(open(R + "summary.json")); B = json.load(open(R + "benchmark.json"))
KINDS = ["fno", "mlp", "quantum", "quantum_noent", "matched"]
NAME = {"fno": "FNO", "mlp": "FNO+MLP", "quantum": "FNO+Qiskit", "quantum_noent": "FNO+Qiskit, no CNOT", "matched": "FNO+matched"}
runs = {k: {} for k in KINDS}
for f in glob.glob(R + "runs/*.json"):
    r = json.load(open(f)); runs[r["kind"]][r["seed"]] = r
seeds = sorted(runs["fno"]); n = len(seeds)
assert all(sorted(runs[k]) == seeds for k in KINDS)
arr = lambda k, f: np.array([f(runs[k][s]) for s in seeds])
one = lambda r: 100 * r["scores"]["test"]["one_step"]["rel_l2_all"]
tc = stats.t.ppf(0.975, n - 1)
def ci(x): h = tc * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - h, x.mean() + h

acc = []
for k in KINDS:
    v = arr(k, one); m, lo, hi = ci(v)
    g = lambda var, key: arr(k, lambda r: r["scores"]["test"]["one_step"][var][key]).mean()
    mass = arr(k, lambda r: r["scores"]["test"]["rollout_mass_error"]).mean()
    acc.append(f"{NAME[k]} & {runs[k][seeds[0]]['parameters']:,} & {runs[k][seeds[0]]['core_parameters']} & {m:.3f} & {v.std(ddof=1):.3f} & [{lo:.3f}, {hi:.3f}] & {g('h - 1','rmse')*1e4:.2f} & {mass*1e4:.2f} \\\\")
cmpr = []
for key, lab in [("fno", "FNO"), ("matched", "FNO+matched"), ("quantum_noent", "FNO+Qiskit, no CNOT"), ("mlp", "FNO+MLP (secondary)")]:
    c = S["comparisons"][key]
    cmpr.append(f"{lab} & {c['rel'][0]:+.1f} & [{c['rel'][1]:+.1f}, {c['rel'][2]:+.1f}] & {c['wins']}/{n} & {c['t_p']:.3f} & " + (f"{c['holm']:.3f}" if 'holm' in c else "--") + f" & {c['w_p']:.3f} \\\\")
roll = []
for k in KINDS:
    a = np.array([runs[k][s]["scores"]["test"]["rollout_rel_l2"] for s in seeds]) * 100
    roll.append(NAME[k] + " & " + " & ".join(f"{a[:, j].mean():.2f}" for j in range(5)) + " \\\\")
GN = {"bigger_bumps": "Taller bumps", "faster_flow": "Faster flow", "narrower_bumps": "Narrower bumps", "more_bumps": "More bumps",
      "gravity_1.5": "Gravity $g=1.5$", "resolution_32": "Grid $32^2$", "resolution_128": "Grid $128^2$", "test": "In-distribution test"}
gen = []
for key, v in S["generalisation"].items():
    m = v["means"]; q = v["quantum_vs_fno"]
    gen.append(f"{GN.get(key, key)} & {m['fno']:.3f} & {m['quantum']:.3f} & {m['matched']:.3f} & {q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}] \\\\")
cost = []
for k in KINDS:
    tm = arr(k, lambda r: r["train_seconds"]).mean() / 60
    b = B[k]
    circ = (runs[k][seeds[0]].get("circuit_stats_training") or {}).get("circuits", 0)
    cost.append(f"{NAME[k]} & {tm:.1f} & {b['train_step_ms']:.0f} & {b['infer_1_ms']:.1f} & {b['infer_20_ms']:.0f} & {circ:,} \\\\")
ref = S["generalisation"]["test"]["reference"]
c0 = S["comparisons"]["fno"]

# ---------- extended tables (all from run files) ----------
perseed = []
for s in seeds:
    perseed.append(f"{s} & " + " & ".join(f"{one(runs[k][s]):.3f}" for k in KINDS) + " \\\\")
pervar = []
for k in KINDS:
    g = lambda var, key: 100 * arr(k, lambda r: r["scores"]["test"]["one_step"][var][key]).mean()
    mse = lambda var: arr(k, lambda r: r["scores"]["test"]["one_step"][var]["mse"]).mean()
    pervar.append(f"{NAME[k]} & {g('h - 1','rel_l2'):.3f} & {g('u','rel_l2'):.3f} & {g('v','rel_l2'):.3f} & {mse('h - 1'):.2e} & {mse('u'):.2e} & {mse('v'):.2e} \\\\")
rollci = []
for k in KINDS:
    a = np.array([runs[k][s]["scores"]["test"]["rollout_rel_l2"] for s in seeds]) * 100
    rollci.append(NAME[k] + " & " + " & ".join(f"{a[:, j].mean():.2f}$\\pm${tc*a[:, j].std(ddof=1)/np.sqrt(n):.2f}" for j in range(5)) + " \\\\")
genfull = []
for key, v in S["generalisation"].items():
    m = v["means"]
    genfull.append(f"{GN.get(key, key)} & " + " & ".join(f"{m[k]:.3f}" for k in KINDS) + " \\\\")
# sensitivity: seeds needed to detect a relative difference d (80% power, alpha 0.05, normal approximation)
qv, fv = arr("quantum", one), arr("fno", one)
sd_rel = float(np.std(100 * (qv - fv) / fv.mean(), ddof=1))
zs = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
need = lambda d: int(np.ceil((zs * sd_rel / d) ** 2)) + 1
sens = f"{sd_rel:.2f}"; n1, n2, n5 = need(1.0), need(2.0), need(0.5)


pdiff = []
for s in seeds:
    q = one(runs["quantum"][s])
    pdiff.append(f"{s} & " + " & ".join(f"{q-one(runs[k][s]):+.3f}" for k in ["fno", "matched", "quantum_noent", "mlp"]) + " \\\\")
pdiff.append("Mean & " + " & ".join(f"{(arr('quantum', one)-arr(k, one)).mean():+.4f}" for k in ["fno", "matched", "quantum_noent", "mlp"]) + " \\\\")


# ================= Experiment B (hard data) =================
HR = "results_swe/phase10/"
SH = json.load(open(HR + "summary.json")); DR = json.load(open(HR + "dataset_report.json"))
HK = ["fno", "quantum", "quantum_noent", "matched"]
hruns = {k: {} for k in HK}
for f in glob.glob(HR + "runs/*.json"):
    r = json.load(open(f)); hruns[r["kind"]][r["seed"]] = r
hs = sorted(hruns["fno"]); hn = len(hs)
assert all(sorted(hruns[k]) == hs for k in HK)
harr = lambda k, f: np.array([f(hruns[k][s]) for s in hs])
htc = stats.t.ppf(0.975, hn - 1)
def hci(x): h = htc * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - h, x.mean() + h
hacc = []
for k in HK:
    v = harr(k, one); m, lo, hi = hci(v)
    g = lambda var, key: harr(k, lambda r: r["scores"]["test"]["one_step"][var][key]).mean()
    mass = harr(k, lambda r: r["scores"]["test"]["rollout_mass_error"]).mean()
    hacc.append(f"{NAME[k]} & {m:.3f} & {v.std(ddof=1):.3f} & [{lo:.3f}, {hi:.3f}] & {g('h - 1','rmse')*1e3:.2f} & {g('u','rmse')*1e3:.2f} & {g('v','rmse')*1e3:.2f} & {mass*1e4:.2f} \\\\")
hcmp = []
for key, lab in [("fno", "FNO"), ("matched", "FNO+matched"), ("quantum_noent", "FNO+Qiskit, no CNOT")]:
    c = SH["comparisons"][key]
    hcmp.append(f"{lab} & {c['rel'][0]:+.1f} & [{c['rel'][1]:+.1f}, {c['rel'][2]:+.1f}] & {c['wins']}/{hn} & {c['t_p']:.3f} & {c['holm']:.3f} & {c['w_p']:.3f} \\\\")
hroll = []
for k in HK:
    a = np.array([hruns[k][s]["scores"]["test"]["rollout_rel_l2"] for s in hs]) * 100
    hroll.append(NAME[k] + " & " + " & ".join(f"{a[:, j].mean():.2f}$\\pm${htc*a[:, j].std(ddof=1)/np.sqrt(hn):.2f}" for j in range(5)) + " \\\\")
hgen = []
for key, v in SH["generalisation"].items():
    m = v["means"]; q = v["quantum_vs_fno"]
    hgen.append(f"{GN.get(key, key)} & " + " & ".join(f"{m[k]:.3f}" for k in HK) + f" & {q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}] \\\\")
hpd = []
for s in hs:
    q = one(hruns["quantum"][s])
    hpd.append(f"{s} & " + " & ".join(f"{q-one(hruns[k][s]):+.3f}" for k in ["fno", "matched", "quantum_noent"]) + " \\\\")
hpd.append("Mean & " + " & ".join(f"{(harr('quantum', one)-harr(k, one)).mean():+.4f}" for k in ["fno", "matched", "quantum_noent"]) + " \\\\")
hq, hf = harr("quantum", one), harr("fno", one)
hsd = float(np.std(100 * (hq - hf) / hf.mean(), ddof=1))
hneed = lambda d: int(np.ceil((zs * hsd / d) ** 2)) + 1
hcost = []
for k in HK:
    tm = harr(k, lambda r: r["train_seconds"]).mean() / 60
    b = B[k]; circ = (hruns[k][hs[0]].get("circuit_stats_training") or {}).get("circuits", 0)
    hcost.append(f"{NAME[k]} & {tm:.1f} & {b['train_step_ms']:.0f} & {b['infer_1_ms']:.1f} & {b['infer_20_ms']:.0f} & {circ:,} \\\\")
# pilot
pil = {}
for f in glob.glob(HR + "pilot/*.json"):
    d = json.load(open(f)); pil[d["name"]] = d
conv = ", ".join(f"{100*pil[f'fno_ep{e}_s100']['best_val']:.2f}" for e in (30, 60, 100))
lrrows = []
for k in ["quantum", "matched"]:
    cells = []
    for m in (1, 10, 100):
        vals = [pil[f"{k}_m{m}_s{s}"]["best_val"] for s in (100, 101)]
        cells.append(f"{100*np.mean(vals):.3f}")
    lrrows.append(NAME[k] + " & " + " & ".join(cells) + " \\\\")
hr_ = DR["splits"]
hdata = f"{hr_['train']['min_h']:.3f} & {hr_['train']['max_h']:.3f} & {hr_['train']['max_froude']:.2f}"
lab = DR["label_error_h_by_time"]
hlabel = ", ".join(f"{100*x:.2f}" for x in lab)
hgrad = f"{hr_['train']['max_gradient_ratio_t05_over_t0']:.2f}"
hdict = {"@@H_ACC@@": "\n".join(hacc), "@@H_CMP@@": "\n".join(hcmp), "@@H_ROLL@@": "\n".join(hroll), "@@H_GEN@@": "\n".join(hgen),
         "@@H_PDIFF@@": "\n".join(hpd), "@@H_COST@@": "\n".join(hcost), "@@H_N@@": str(hn), "@@H_SD@@": f"{hsd:.2f}",
         "@@H_N1@@": str(hneed(1.0)), "@@H_N05@@": str(hneed(0.5)), "@@H_N2@@": str(hneed(2.0)), "@@H_CONV@@": conv, "@@H_LR@@": "\n".join(lrrows),
         "@@H_Q@@": f"{hq.mean():.3f}", "@@H_F@@": f"{hf.mean():.3f}", "@@H_QFNO@@": f"{SH['comparisons']['fno']['rel'][0]:+.1f}",
         "@@H_QFNOLO@@": f"{SH['comparisons']['fno']['rel'][1]:+.1f}", "@@H_QFNOHI@@": f"{SH['comparisons']['fno']['rel'][2]:+.1f}",
         "@@H_QMAT@@": f"{SH['comparisons']['matched']['rel'][0]:+.1f}", "@@H_QMATLO@@": f"{SH['comparisons']['matched']['rel'][1]:+.1f}", "@@H_QMATHI@@": f"{SH['comparisons']['matched']['rel'][2]:+.1f}",
         "@@H_QNO@@": f"{SH['comparisons']['quantum_noent']['rel'][0]:+.1f}", "@@H_QNOLO@@": f"{SH['comparisons']['quantum_noent']['rel'][1]:+.1f}", "@@H_QNOHI@@": f"{SH['comparisons']['quantum_noent']['rel'][2]:+.1f}",
         "@@H_OUTCOME@@": SH["outcome"].replace("+-", "$\\pm$").replace("%", "\\%"),
         "@@H_NOCHANGE@@": f"{SH['generalisation']['test']['reference']['no change']:.1f}", "@@H_LINWAVE@@": f"{SH['generalisation']['test']['reference']['linear wave']:.2f}",
         "@@H_DATA@@": hdata, "@@H_LABEL@@": hlabel, "@@H_GRAD@@": hgrad,
         "@@H_RATIO_ERR@@": f"{100*0+hf.mean()/ (100*lab[0]):.1f}", "@@H_TRAINMIN_F@@": f"{harr('fno', lambda r: r['train_seconds']).mean()/60:.1f}",
         "@@H_TRAINMIN_Q@@": f"{harr('quantum', lambda r: r['train_seconds']).mean()/60:.1f}"}

# ---- Stage 2 tables ----
PV = json.load(open("results_swe/stage2/physical_validation.json"))
NZ = json.load(open("results_swe/stage2/noise_sensitivity.json"))
phys = []
for k in HK:
    e = [PV[f"{k}_{s}"] for s in range(8)]
    g = lambda f: np.array([f(x) for x in e])
    phys.append(NAME[k] + f" & {g(lambda x: x['mass'][-1]).mean()*1e4:.2f} & {g(lambda x: x['energy'][-1]).mean()*1e4:.2f} & "
                f"{g(lambda x: x['min_depth']).min():.2f} & {g(lambda x: x['shift_equivariance']).max():.1e} & {g(lambda x: x['xy_swap']).mean():.4f} \\\\")
noise = []
for c in ["100 shots", "1,000 shots", "10,000 shots", "p=1e-4", "p=1e-3", "p=1e-2", "p=1e-3, 1,000 shots"]:
    cells = []
    for k in ("quantum", "quantum_noent"):
        v = np.array([(NZ[f"{k}_{s}"][c] - NZ[f"{k}_{s}"]["stored"]) / NZ[f"{k}_{s}"]["stored"] * 100 for s in range(4)])
        cells.append(f"{v.mean():+.3f} & {np.abs(v).max():.3f}")
    noise.append(c.replace("p=", "$p=$").replace("e-", "\\times10^{-").replace("1\\times10^{-4", "10^{-4}") if False else c)
    noise[-1] = noise[-1] + " & " + " & ".join(cells) + " \\\\"
noise_san = max(NZ[k]["sanity_noiseless_rel_diff"] for k in NZ)
hdict["@@PHYS@@"] = "\n".join(phys); hdict["@@NOISE@@"] = "\n".join(noise); hdict["@@NOISE_SAN@@"] = f"{noise_san:.0e}"

T = open("paper/template.tex").read()
import re
mn = lambda s: re.sub(r"(?<![\w$\\{])-(?=\d)", "$-$", s)
for key, val in hdict.items():
    T = T.replace(key, mn(val))
for key, val in {"@@PDIFF@@": "\n".join(pdiff), "@@PERSEED@@": "\n".join(perseed), "@@PERVAR@@": "\n".join(pervar), "@@ROLLCI@@": "\n".join(rollci), "@@GENFULL@@": "\n".join(genfull), "@@SDREL@@": sens, "@@N1@@": str(n1), "@@N2@@": str(n2), "@@N05@@": str(n5), "@@ACC@@": "\n".join(acc), "@@CMP@@": "\n".join(cmpr), "@@ROLL@@": "\n".join(roll), "@@GEN@@": "\n".join(gen),
                 "@@COST@@": "\n".join(cost), "@@NSEEDS@@": str(n), "@@NOCHANGE@@": f"{ref['no change']:.1f}", "@@LINWAVE@@": f"{ref['linear wave']:.2f}",
                 "@@QFNO@@": f"{c0['rel'][0]:+.1f}", "@@QFNOLO@@": f"{c0['rel'][1]:+.1f}", "@@QFNOHI@@": f"{c0['rel'][2]:+.1f}",
                 "@@OUTCOME@@": S["outcome"].replace("+-", "$\\pm$").replace("%", "\\%"), "@@QMEAN@@": f"{arr('quantum', one).mean():.3f}", "@@FMEAN@@": f"{arr('fno', one).mean():.3f}",
                 "@@RATIO@@": f"{B['quantum']['train_step_ms']/B['fno']['train_step_ms']:.1f}"}.items():
    T = T.replace(key, mn(val))
open("paper/paper.tex", "w").write(T)
print("ok", S["outcome"])
