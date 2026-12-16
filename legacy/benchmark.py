"""Training step time, inference time and peak memory on CPU. Run alone: python benchmark.py"""
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from data import make_dataset
from experiment import NAMES, rel_l2
from models import FNO2d


def peak_mb():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / (1024 * 1024)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def one_step(model, opt, x, y):
    opt.zero_grad()
    rel_l2(model(x), y).mean().backward()
    opt.step()


def measure(kind):  # runs in its own process so peak memory is per model
    torch.manual_seed(0)
    x, y = make_dataset(20, seed=3)
    base = peak_mb()
    model = FNO2d(kind)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train, infer = [], []
    for _ in range(3):
        one_step(model, opt, x, y)
    for _ in range(20):
        t = time.perf_counter()
        one_step(model, opt, x, y)
        train.append(time.perf_counter() - t)
    extra = peak_mb() - base
    model.eval()
    with torch.no_grad():
        for _ in range(30):
            t = time.perf_counter()
            model(x)
            infer.append(time.perf_counter() - t)
    print(json.dumps({"train_ms": 1000 * statistics.median(train),
                      "infer_ms": 1000 * statistics.median(infer), "train_mem_mb": extra}))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(sys.argv[1])
    else:
        rows = {k: [] for k in NAMES}
        for _ in range(3):  # interleave models to average out machine noise
            for k in NAMES:
                out = subprocess.check_output([sys.executable, __file__, k], text=True)
                rows[k].append(json.loads(out))
        result = {k: {m: statistics.median(r[m] for r in v) for m in v[0]} for k, v in rows.items()}
        result["machine"] = f"{platform.system()} {platform.machine()}, {torch.get_num_threads()} threads"
        Path("results").mkdir(exist_ok=True)
        Path("results/benchmark.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
