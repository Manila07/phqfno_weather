# Reproducing the shallow-water experiments

All commands are run from the repository root. The shallow-water work lives in `swe/`, `scripts/`, `configs/`, `tests/`.
The earlier advection–diffusion / Burgers work is in `legacy/` and is **not** touched by anything below.

## 1. Environment
Tested on Linux, Python 3.13, 2 CPU cores, 7 GB RAM, no GPU. Windows and macOS are untested.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # version ranges; lower bounds are the tested versions
# for the exact tested versions: pip install -r requirements-tested.txt
```
PyTorch is large; if you already have a working PyTorch, create the venv with `--system-site-packages` and skip it.
Check: `python -c "import qiskit, qiskit_aer, torch; print(qiskit.__version__, qiskit_aer.__version__, torch.__version__)"`.

## 2. Tests (about a few minutes)
```bash
python -m pytest -q          # saved output: results_swe/test_output.txt
```

## 3. Solver validation, data (data are not in Git; they are regenerated deterministically)
```bash
python scripts/01_validate_solver.py
python scripts/02_make_dataset.py        # configs/data.json -> data/swe/ (200/40/100 trajectories)
python scripts/06_make_shift_sets.py     # generalisation sets
```

## 4. Classical FNO baseline (Phase 4)
```bash
python scripts/03_train_fno.py           # configs/fno.json, 60 epochs, 3 seeds; --quick for a smoke test
python scripts/04_evaluate_fno.py
```

## 5. Qiskit circuit report (Phase 5)
```bash
python scripts/05_qiskit_report.py       # results_swe/phase5/: report.json, circuit diagrams
```

## 6. Main comparison (Phase 7)
```bash
python scripts/07_run_experiment.py --quick                  # smoke test, minutes
python scripts/07_run_experiment.py                          # full: 5 models x 6 seeds x 30 epochs
python scripts/07_run_experiment.py --seeds 0 2 4            # split over processes; runs are resumable
python scripts/08_benchmark.py                               # timing; run alone, nothing else on the CPU
python scripts/09_analyze_experiment.py                      # summary.md/json, figures
```
Cost on 2 cores with 1 thread per process: about 2.4 hours for the full run (the quantum models take about 13 min each).
Each run writes `results_swe/phase7/runs/{model}_{seed}.json` (kept in Git) and a `.pt` checkpoint (not in Git).
Already-finished runs are skipped, so an interrupted job can be restarted with the same command.

## 7. Loading a checkpoint
```python
import torch
from swe import train
model, ck = train.load_checkpoint("results_swe/phase7/runs/quantum_0.pt")   # kind and scale are stored inside ck
```

## 8. Configuration
- `configs/data.json`: grid, solver settings, split sizes, seeds, time levels.
- `configs/fno.json`: Phase 4 FNO (width 20, modes 12, 4 layers, 60 epochs).
- `configs/experiment.json`: Phase 7 (30 epochs, seeds 0 to 5, five models).
Rules for calling the outcome are in `docs/phase7_protocol.md` and were fixed before the runs.

## 9. What exact reproduction means
Data generation is bit-reproducible (hashes recorded in `results_swe/phase3`). Training uses fixed seeds, but
floating-point results may differ in later digits between machines and library versions; expect agreement within
seed-to-seed spread, not identical numbers.

## 10. Keeping the old version in Git (suggested)
```bash
git tag v1-advection-burgers 1edccf4        # the earlier pushed version
git branch legacy-v1 1edccf4
```


## 11. Experiment B (harder data; added in Phase 10)
```bash
python scripts/10_make_hard_dataset.py        # data/swe_hard + results_swe/phase10/dataset_report.json
python scripts/11_make_hard_shift_sets.py
python scripts/12_pilot.py convergence        # pilot, validation data only (about 45 min)
python scripts/12_pilot.py lr --seeds 100 101 # about 1 h per seed on one core
python scripts/07_run_experiment.py --config configs/hard_experiment.json --seeds 0 2 4 6   # stream 1
python scripts/07_run_experiment.py --config configs/hard_experiment.json --seeds 1 3 5 7   # stream 2 (run in parallel)
cp results_swe/phase7/benchmark.json results_swe/phase10/benchmark.json   # timings are architecture-only, reused
python scripts/09_analyze_experiment.py configs/hard_experiment.json
```
About 5 hours on 2 CPU cores for the main run. Finished runs are skipped on restart.
