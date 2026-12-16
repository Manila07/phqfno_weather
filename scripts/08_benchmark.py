"""Phase 7: training-step time, inference time and peak memory for all five models (CPU).
Run alone, with nothing else using the CPU:  python scripts/08_benchmark.py"""
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import data, hybrid, train


def peak_mb():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def measure(kind):  # separate process per model, so peak memory belongs to that model alone
    cfg = json.loads(Path("configs/experiment.json").read_text())
    x, y = [torch.from_numpy(a.copy()[:20]) for a in data.pairs(data.load("val")[0])]
    torch.manual_seed(0)
    model = hybrid.make_model(kind, cfg, train.channel_scales(x))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def step():
        opt.zero_grad()
        train.loss_fn(model, x, y).backward()
        opt.step()

    for _ in range(3):
        step()
    times = []
    for _ in range(15):
        t = time.perf_counter()
        step()
        times.append(time.perf_counter() - t)
    model.eval()
    inf = {}
    with torch.no_grad():
        for b in (1, 20):
            ts = []
            for _ in range(25):
                t = time.perf_counter()
                model(x[:b])
                ts.append(time.perf_counter() - t)
            inf[b] = 1000 * statistics.median(ts)
    print(json.dumps({"train_step_ms": 1000 * statistics.median(times), "infer_1_ms": inf[1],
                      "infer_20_ms": inf[20], "peak_memory_mb": peak_mb()}))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(sys.argv[1])
    else:
        rows = {k: [] for k in hybrid.KINDS}
        for _ in range(3):  # interleaved, to average out machine noise
            for k in hybrid.KINDS:
                rows[k].append(json.loads(subprocess.check_output([sys.executable, __file__, k], text=True).splitlines()[-1]))
        result = {k: {m: statistics.median(r[m] for r in v) for m in v[0]} for k, v in rows.items()}
        result["machine"] = f"{platform.system()} {platform.machine()}, {torch.get_num_threads()} CPU threads, torch {torch.__version__}"
        Path("results_swe/phase7").mkdir(parents=True, exist_ok=True)
        Path("results_swe/phase7/benchmark.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
