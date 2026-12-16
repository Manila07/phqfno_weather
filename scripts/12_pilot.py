"""Phase 10 pilot (validation data only; pilot seeds 100-102 are not used in the main run).

python scripts/12_pilot.py convergence       # FNO at 30, 60, 100 epochs, seed 100
python scripts/12_pilot.py lr --seeds 100 101   # core learning-rate multiplier 1, 10, 100 for quantum and matched
Each finished run is saved in results_swe/phase10/pilot/ and skipped on restart.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, evaluate, hybrid, train

OUT = Path("results_swe/phase10/pilot")


def run(name, kind, seed, cfg, sets, scale, test=None):
    path = OUT / f"{name}.json"
    if path.exists():
        return
    torch.manual_seed(seed)
    model = hybrid.make_model(kind, cfg, scale)
    history, seconds = train.fit(model, sets["train"], sets["val"], cfg, seed, OUT / f"{name}.pt", scale, log=lambda s: None)
    best = min(h["val"] for h in history)
    res = {"name": name, "kind": kind, "seed": seed, "epochs": cfg["epochs"], "core_lr_mult": cfg.get("core_lr_mult", 1.0),
           "best_val": best, "final_val": history[-1]["val"], "seconds": seconds, "history": history}
    if test is not None:
        m, _ = train.load_checkpoint(OUT / f"{name}.pt")
        res["test_one_step_rel_l2"] = evaluate.evaluate_set(m, test, scale)["one_step"]["rel_l2_all"]
    path.write_text(json.dumps(res))
    (OUT / f"{name}.pt").unlink()
    print(f"{time.strftime('%H:%M')} {name}: best val {best:.5f} ({seconds / 60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["convergence", "lr"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101])
    ap.add_argument("--kinds", nargs="+", default=["quantum", "matched"])
    ap.add_argument("--mults", type=float, nargs="+", default=[1, 10, 100])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base = json.loads(Path("configs/experiment.json").read_text())
    sets = {s: [torch.from_numpy(a.copy()) for a in data.pairs(data.load(s, "data/swe_hard")[0])] for s in ("train", "val")}
    scale = train.channel_scales(sets["train"][0])
    if args.job == "convergence":
        test = data.load("test", "data/swe_hard")[0]
        for ep in (30, 60, 100):
            run(f"fno_ep{ep}_s100", "fno", 100, {**base, "epochs": ep}, sets, scale, test if ep == 30 else None)
    else:
        for seed in args.seeds:
            for kind in args.kinds:
                for m in args.mults:
                    run(f"{kind}_m{int(m)}_s{seed}", kind, seed, {**base, "epochs": 30, "core_lr_mult": m}, sets, scale)


if __name__ == "__main__":
    main()
