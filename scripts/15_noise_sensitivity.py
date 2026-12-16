"""Stage 2B: sensitivity of trained circuits to finite shots and depolarising gate noise (inference only).
Protocol and sanity limits: docs/stage2_protocol.md.  Seeds 0-3 of Experiment B, models quantum and quantum_noent."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, evaluate, quantum_noise, train

OUT = Path("results_swe/stage2")
CONDITIONS = [("noiseless (new evaluator)", 0.0, None), ("100 shots", 0.0, 100), ("1,000 shots", 0.0, 1000), ("10,000 shots", 0.0, 10000),
              ("p=1e-4", 1e-4, None), ("p=1e-3", 1e-3, None), ("p=1e-2", 1e-2, None), ("p=1e-3, 1,000 shots", 1e-3, 1000)]


@torch.no_grad()
def one_step(model, x, y, scale):
    pred = torch.cat([model(b) for b in torch.from_numpy(x.copy()).split(100)]).numpy().astype(np.float64)
    return evaluate.metrics(pred, y.astype(np.float64), scale)["rel_l2_all"] * 100


def main():
    torch.set_num_threads(2)
    fields = data.load("test", "data/swe_hard")[0]
    x, y = data.pairs(fields)
    path = OUT / "noise_sensitivity.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for kind in ("quantum", "quantum_noent"):
        for seed in range(4):
            key = f"{kind}_{seed}"
            if key in res:
                continue
            model, ck = train.load_checkpoint(f"results_swe/phase10/runs/{kind}_{seed}.pt")
            stored = json.load(open(f"results_swe/phase10/runs/{kind}_{seed}.json"))["scores"]["test"]["one_step"]["rel_l2_all"] * 100
            entangle = model.core.executor.entangle
            r = {"stored": stored}
            for name, p, shots in CONDITIONS:
                model.core.executor = quantum_noise.NoisyExecutor(entangle, p=p, shots=shots, seed=seed)
                r[name] = one_step(model, x, y, ck["scale"])
            r["sanity_noiseless_rel_diff"] = abs(r["noiseless (new evaluator)"] - stored) / stored
            res[key] = r
            path.write_text(json.dumps(res))
            print(key, {k: round(v, 4) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
