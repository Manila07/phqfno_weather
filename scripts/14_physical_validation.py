"""Stage 2A: physical validation of the trained Experiment-B models (no training).  Protocol: docs/stage2_protocol.md"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, train

G = 1.0
KINDS = ["fno", "matched", "quantum", "quantum_noent"]
SEEDS = range(8)
OUT = Path("results_swe/stage2")


def energy(q):  # q: (..., 3, n, n); mean over the domain of 0.5 h (u^2+v^2) + 0.5 g h^2
    h, u, v = q[..., 0, :, :], q[..., 1, :, :], q[..., 2, :, :]
    return (0.5 * h * (u**2 + v**2) + 0.5 * G * h**2).mean((-2, -1))


def dev_norm(q):  # norm of the deviation from the resting state (h=1, u=v=0)
    d = q.copy()
    d[:, 0] -= 1
    return np.linalg.norm(d.reshape(len(d), -1), axis=1)


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    fields = data.load("test", "data/swe_hard")[0]
    truth = fields.astype(np.float64)
    x0 = torch.from_numpy(fields[:, 0].copy())
    x_pairs = torch.from_numpy(data.pairs(fields)[0][:100].copy())
    path = OUT / "physical_validation.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for kind in KINDS:
        for seed in SEEDS:
            if f"{kind}_{seed}" in res:
                continue
            model, _ = train.load_checkpoint(f"results_swe/phase10/runs/{kind}_{seed}.pt")
            roll = model.rollout(x0, 5).numpy().astype(np.float64)          # (N, 5, 3, n, n)
            r = {"mass": [], "mom_h_u": [], "mom_h_v": [], "energy": [], "min_depth": float(roll[:, :, 0].min())}
            for k in range(5):
                p, t = roll[:, k], truth[:, k + 1]
                r["mass"].append(float(np.mean(np.abs(p[:, 0].mean((-2, -1)) - t[:, 0].mean((-2, -1))) / t[:, 0].mean((-2, -1)))))
                r["mom_h_u"].append(float(np.mean(np.abs((p[:, 0] * p[:, 1]).mean((-2, -1)) - (t[:, 0] * t[:, 1]).mean((-2, -1))))))
                r["mom_h_v"].append(float(np.mean(np.abs((p[:, 0] * p[:, 2]).mean((-2, -1)) - (t[:, 0] * t[:, 2]).mean((-2, -1))))))
                r["energy"].append(float(np.mean(np.abs(energy(p) - energy(t)) / energy(t))))
            base = model(x_pairs).numpy().astype(np.float64)
            sh = []
            for dx, dy in [(7, 13), (-5, 22)]:
                shifted = torch.roll(x_pairs, shifts=(dy, dx), dims=(-2, -1))
                out = torch.roll(model(shifted), shifts=(-dy, -dx), dims=(-2, -1)).numpy().astype(np.float64)
                sh.append(float(np.mean(np.linalg.norm((out - base).reshape(len(base), -1), axis=1) / dev_norm(base))))
            r["shift_equivariance"] = max(sh)
            swapped = x_pairs.transpose(-1, -2)[:, [0, 2, 1]]
            out = model(swapped).transpose(-1, -2)[:, [0, 2, 1]].numpy().astype(np.float64)
            r["xy_swap"] = float(np.mean(np.linalg.norm((out - base).reshape(len(base), -1), axis=1) / dev_norm(base)))
            res[f"{kind}_{seed}"] = r
            path.write_text(json.dumps(res))
            print(kind, seed, {k: (f'{v:.2e}' if isinstance(v, float) else [f'{a:.1e}' for a in v]) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
