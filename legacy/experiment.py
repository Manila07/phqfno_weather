"""Train every model for several seeds and test it on shifted data.

python experiment.py                 # all 10 seeds
python experiment.py --seeds 0 2 4   # selected seeds (can run two processes at once)
python experiment.py --quick         # smoke test
Finished runs are skipped, so you can stop and restart.
"""
import argparse
import json
from pathlib import Path

import torch

from data import NU, make_dataset
from models import FNO2d

NAMES = {"fno": "FNO", "fno_mlp": "FNO+MLP", "phqfno": "FNO+quantum",
         "no_entangle": "FNO+quantum, no CNOTs", "matched": "FNO+matched classical"}

# name -> arguments of make_dataset that differ from training
SHIFTS = {
    "in distribution": {},
    "faster velocity (0.2-0.3)": {"speed": (0.2, 0.3)},
    "less diffusion (nu=0.0005)": {"nu": 0.0005},
    "more diffusion (nu=0.005)": {"nu": 0.005},
    "4 blobs": {"n_blobs": 4},
    "narrow blobs (0.04-0.06)": {"widths": (0.04, 0.06)},
    "resolution 32": {"size": 32},
    "resolution 96": {"size": 96},
    "resolution 128": {"size": 128},
}


def rel_l2(pred, true):
    return (torch.linalg.vector_norm(pred - true, dim=(1, 2, 3))
            / torch.linalg.vector_norm(true, dim=(1, 2, 3)))


def run(kind, seed, train, tests, epochs, batch):
    torch.manual_seed(seed)  # backbone is built first: same start for every model
    model = FNO2d(kind)
    shuffle = torch.Generator().manual_seed(1000 + seed)  # same batch order for every model
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, y = train
    history = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), generator=shuffle).split(batch):
            loss = rel_l2(model(x[idx]), y[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        history.append(total / len(x))
    model.eval()
    scores = {}
    with torch.no_grad():
        for name, (tx, ty) in tests.items():
            scores[name] = torch.cat([rel_l2(model(a), b) for a, b in
                                      zip(tx.split(batch), ty.split(batch))]).mean().item()
    params = sum(p.numel() for p in model.parameters())
    return {"model": kind, "seed": seed, "params": params, "history": history, "scores": scores}, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    epochs, n_train, n_test, out = 20, 800, 200, Path("results")
    if args.quick:
        args.seeds, epochs, n_train, n_test, out = [0], 1, 40, 20, Path("results_quick")
    (out / "runs").mkdir(parents=True, exist_ok=True)

    train = make_dataset(n_train, seed=1)
    tests = {k: make_dataset(n_test, seed=2, **v) for k, v in SHIFTS.items()}

    # Reference errors that need no training
    ref = {}
    for name, kw in SHIFTS.items():
        tx, ty = tests[name]
        assumed = make_dataset(n_test, seed=2, **{**kw, "nu": NU})[1]
        ref[name] = {"no change": rel_l2(tx[:, :1], ty).mean().item(),
                     "exact solver using training nu": rel_l2(assumed, ty).mean().item()}
    (out / "reference.json").write_text(json.dumps(ref, indent=1))

    for seed in args.seeds:
        for kind in NAMES:
            path = out / "runs" / f"{kind}_{seed}.json"
            if path.exists():
                continue
            result, model = run(kind, seed, train, tests, epochs, 20)
            path.write_text(json.dumps(result))
            torch.save(model.state_dict(), out / "runs" / f"{kind}_{seed}.pth")
            print(f"{kind:12s} seed {seed}: rel L2 {result['scores']['in distribution']:.4f}", flush=True)


if __name__ == "__main__":
    main()
