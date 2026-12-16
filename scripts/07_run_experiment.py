"""Phase 7: train and evaluate every model for the chosen seeds.  Finished runs are skipped.

python scripts/07_run_experiment.py                 # all seeds and models (about 2.5 h on 2 cores)
python scripts/07_run_experiment.py --seeds 0 2 4   # one of two parallel streams
python scripts/07_run_experiment.py --quick         # smoke test (results_quick/)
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

SHIFT_FILES = ["bigger_bumps", "faster_flow", "narrower_bumps", "more_bumps", "gravity_1.5", "resolution_32", "resolution_128"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", default="configs/experiment.json")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    data_dir, shift_prefix = cfg.get("data_dir", "data/swe"), cfg.get("shift_dir", "data/swe")
    seeds, models = args.seeds or cfg["seeds"], args.models or cfg["models"]
    out = Path(cfg.get("out_dir", "results_swe/phase7/runs"))
    shifts = SHIFT_FILES
    if args.quick:
        cfg["epochs"], seeds, models, out, shifts = 1, [0], ["fno", "quantum"], Path("results_quick/runs"), SHIFT_FILES[:1]
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    sets = {s: [torch.from_numpy(a.copy()) for a in data.pairs(data.load(s, data_dir)[0])] for s in ("train", "val")}
    test = data.load("test", data_dir)[0]
    shift_data = {n: np.load(f"{shift_prefix}/shift_{n}.npz")["fields"] for n in shifts}
    if args.quick:
        sets = {k: [a[:40] for a in v] for k, v in sets.items()}
        test, shift_data = test[:10], {k: v[:5] for k, v in shift_data.items()}
    scale = train.channel_scales(sets["train"][0])

    for seed in seeds:
        for kind in models:
            path = out / f"{kind}_{seed}.json"
            if path.exists():
                continue
            torch.manual_seed(seed)
            model = hybrid.make_model(kind, cfg, scale)
            n_params = sum(p.numel() for p in model.parameters())
            history, seconds = train.fit(model, sets["train"], sets["val"], cfg, seed, out / f"{kind}_{seed}.pt",
                                         scale, log=lambda s: None)
            stats = model.circuit_stats() if hasattr(model, "circuit_stats") else None
            best, _ = train.load_checkpoint(out / f"{kind}_{seed}.pt")  # lowest validation loss
            scores = {"test": evaluate.evaluate_set(best, test, scale)}
            for name, fields in shift_data.items():
                scores[name] = evaluate.evaluate_set(best, fields, scale)
            result = {"kind": kind, "seed": seed, "parameters": n_params, "core_parameters": hybrid.core_parameters(model),
                      "branch_parameters": hybrid.branch_parameters(model) if kind != "fno" else 0,
                      "train_seconds": seconds, "history": history, "circuit_stats_training": stats,
                      "best_epoch": min(history, key=lambda h: h["val"])["epoch"], "scores": scores}
            path.write_text(json.dumps(result))
            print(f"{time.strftime('%H:%M')} {kind:14s} seed {seed}: test rel L2 {100 * scores['test']['one_step']['rel_l2_all']:.3f}% "
                  f"({seconds / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
