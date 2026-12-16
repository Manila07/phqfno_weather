"""Phase 4: train the FNO.  Run: python scripts/03_train_fno.py  (--quick for a smoke test)"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, train


def main():
    cfg = json.loads(Path("configs/fno.json").read_text())
    out = Path("results_swe/phase4")
    quick = "--quick" in sys.argv
    if quick:
        cfg.update(epochs=1, seeds=[0])
        out = Path("results_quick")
    out.mkdir(parents=True, exist_ok=True)
    sets = {s: [torch.from_numpy(a.copy()) for a in data.pairs(data.load(s)[0])] for s in ("train", "val")}
    if quick:
        sets = {k: [a[:40] for a in v] for k, v in sets.items()}
    scale = train.channel_scales(sets["train"][0])
    for seed in cfg["seeds"]:
        torch.manual_seed(seed)
        model = train.build_model(cfg, scale)
        history, seconds = train.fit(model, sets["train"], sets["val"], cfg, seed,
                                     out / f"fno_seed{seed}.pt", scale,
                                     log=lambda s: print(s, flush=True))
        (out / f"history_seed{seed}.json").write_text(json.dumps(
            {"history": history, "train_seconds": seconds,
             "parameters": sum(p.numel() for p in model.parameters())}, indent=1))


if __name__ == "__main__":
    main()
