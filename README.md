# Hybrid Quantum–Classical Fourier Neural Operator for Two-Dimensional Shallow-Water Dynamics

A controlled, reproducible simulation study. **Research question:** if a small parameterised Qiskit circuit is added to a
Fourier Neural Operator (FNO) that predicts 2D shallow-water flow, does accuracy improve compared with the FNO alone,
with a classical branch of equal size, and with the same circuit without entangling gates?

> **Headline result (pre-specified rules, two experiments): no measurable difference.**
> - **Experiment A (smooth flows, 6 seeds, 30 epochs):** one-step test error 0.810% (Qiskit) vs 0.807% (plain FNO); relative difference +0.4%, 95% CI −1.1% to +1.9%.
> - **Experiment B (harder flows with steepening waves, 8 seeds, 60 epochs, pilot-selected settings):** 1.392% vs 1.388%; relative difference +0.3%, 95% CI −0.2% to +0.8%. Also no difference against a parameter-matched classical branch (−0.4%, CI −0.9 to +0.2) or the circuit without CNOTs (−0.1%, CI −0.6 to +0.4).
> - The quantum model is about 2.6× slower per training step on the simulator. **No quantum hardware was used, and no quantum advantage is claimed.** All data are simulated, not weather observations.

## Two separate projects in this repository
| Folder | What it is |
|---|---|
| `swe/`, `scripts/`, `configs/`, `tests/`, `results_swe/`, `docs/`, `paper/` | **New work:** shallow-water solver, dataset, FNO, Qiskit hybrid, experiments, paper |
| `legacy/` | **Earlier work (version 1):** advection–diffusion and 1D Burgers experiments, kept unchanged. Not shallow-water, and its results must not be mixed with the new ones. See `legacy/NOTE.md` |

Earlier versions are also preserved in Git history.

## Problem
Periodic unit square, flat bottom, no source terms, g = 1:
```
h_t    + (hu)_x              + (hv)_y              = 0
(hu)_t + (hu² + g h²/2)_x    + (huv)_y             = 0
(hv)_t + (huv)_x             + (hv² + g h²/2)_y    = 0
```
Learned map: q(t) → q(t+0.1), q = (h, u, v). Metric: relative L2 error normalised by the deviation from rest.

## Method
```
state (h,u,v) → lift → 4 Fourier layers → [branch] → head → change in state, added to the input
[branch]: 1×1 conv → |4 low Fourier modes| → angles π·tanh(a·f+b) → CORE → gains → v + gain·lowpass(v)
```
![architecture](paper/figures/architecture.png)

**Compared cores** (everything else identical, same starting weights per seed): none (FNO) · 4→8→4 MLP (76 weights) ·
**Qiskit circuit** (16 weights) · same circuit without CNOTs (16) · parameter-matched classical tanh layer (16).

### The quantum circuit (real Qiskit, simulated)
4 qubits, 2 layers; per layer: `RY(x_q)` encodes an input angle, then trainable `RZ`, `RY`, then a ring of CNOTs. Readout: ⟨Z_q⟩ for each qubit,
so 4 numbers in [−1,1]. Depth 14 (6 without CNOTs). Run on `AerSimulator` (statevector, double precision, exact expectation values, no noise).
Gradients by the parameter-shift rule, checked against finite differences (<1e-10) and Qiskit Machine Learning `EstimatorQNN`+`TorchConnector` (<1e-6).
![circuit](paper/figures/circuit_with_cnot.png)

## Install
Python 3.11+ (tested: 3.13, Linux). `pip install -r requirements.txt` (exact tested versions: `requirements-tested.txt`; Qiskit 2.6.3, Aer 0.18.4, PyTorch 2.15.0).
Windows and macOS are untested. Full instructions: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Run
```bash
python -m pytest -q                              # 63 tests; saved output results_swe/test_output.txt
python scripts/02_make_dataset.py                # regenerate data (deterministic; data are not stored in Git)
python scripts/06_make_shift_sets.py             # generalisation sets
python scripts/03_train_fno.py && python scripts/04_evaluate_fno.py     # classical baseline (60 epochs)
python scripts/05_qiskit_report.py               # circuit report and diagrams
python scripts/07_run_experiment.py              # Experiment A: 5 models x 6 seeds x 30 epochs (about 2.4 h on 2 cores; resumable)
python scripts/08_benchmark.py                   # timing (run alone)
python scripts/09_analyze_experiment.py          # tables, figures -> results_swe/phase7/summary.md
# Experiment B (harder data)
python scripts/10_make_hard_dataset.py           # hard dataset + checks -> data/swe_hard, results_swe/phase10/dataset_report.json
python scripts/11_make_hard_shift_sets.py        # generalisation sets for the hard data
python scripts/12_pilot.py convergence; python scripts/12_pilot.py lr --seeds 100 101   # pilot (validation only, about 1.5 h)
python scripts/07_run_experiment.py --config configs/hard_experiment.json   # 4 models x 8 seeds x 60 epochs (about 5 h on 2 cores; resumable)
python scripts/09_analyze_experiment.py configs/hard_experiment.json        # -> results_swe/phase10/summary.md
```

## Results (full tables: `results_swe/phase7/summary.md`, `results_swe/phase10/summary.md`, `paper/paper.pdf`)
**Experiment A (smooth data, 6 seeds, 30 epochs)**

| Model | Params | One-step rel. L2 (%) | 95% CI |
|---|---|---|---|
| FNO | 464,099 | 0.807 | 0.772–0.841 |
| FNO+MLP | 464,304 | 0.812 | 0.778–0.845 |
| FNO+Qiskit | 464,244 | 0.810 | 0.776–0.843 |
| FNO+Qiskit, no CNOT | 464,244 | 0.814 | 0.782–0.845 |
| FNO+matched classical | 464,244 | 0.812 | 0.775–0.848 |

**Experiment B (harder data, 8 seeds, 60 epochs)**

| Model | One-step rel. L2 (%) | 95% CI | Qiskit minus model, relative (95% CI) |
|---|---|---|---|
| FNO | 1.388 | 1.352–1.423 | +0.3% (−0.2, +0.8) |
| FNO+Qiskit | 1.392 | 1.360–1.423 | – |
| FNO+Qiskit, no CNOT | 1.393 | 1.361–1.424 | −0.1% (−0.6, +0.4) |
| FNO+matched classical | 1.397 | 1.363–1.431 | −0.4% (−0.9, +0.2) |

Holm-corrected p-values are 0.48, 0.48, 0.77 (Experiment B). Reference points (Experiment B test set): no-change prediction 85.6%, linear-wave formula 10.8%.
Rollout to t = 0.5, per-variable errors, shifted-condition tests and cost are in the paper and summaries; no meaningful differences appear. A pilot found that raising the circuit's learning rate by 10 or 100 changed validation error by under 1%.
![errors](paper/figures/hard_rollout_error.png)

## Limitations
- Simulator only; 4 qubits are trivially simulable. Nothing here concerns hardware, noise or quantum advantage.
- One circuit/fusion design; the branch sees only 4 numbers per sample (our main hypothesis for the null result). The ~100× smaller circuit gradients were tested in a pilot and did not limit accuracy.
- Training not converged (the pilot FNO kept improving up to 100 epochs; Experiment B used 60). Only a small pilot (2 seeds) of the circuit learning rate; no other tuning. 6 seeds (A) and 8 seeds (B).
- Periodic, flat-bottom flows; the hard set has steepening waves but is not a strongly shock-dominated benchmark. Label error grows with time (0.34% to 3.6% at t=0.1 to 0.5 in B). No real data, PDEBench not used.
- Timings from two runs sharing 2 CPU cores. Windows untested. Fresh-clone check covered the test suite, not a full re-run of the experiment.

## Future work
Richer circuit inputs (more qubits, patches) and other placements; shock-dominated or non-periodic flows or PDEBench; training to convergence; noise models and a small hardware test.

## Documentation
`docs/phase*_pass_limits.md` were written before each phase's tests. `docs/phase7_protocol.md` fixed the analysis rules before training.
`docs/phase8_audit.md` is the audit (completed, failed, pending). `paper/paper.pdf` is the paper; `docs/internship_summary.md` is a short summary.

## AI assistance
This work was developed with an AI assistant (Claude). The repository owner should be able to explain and re-run every step before presenting it.

## References
See the paper. The Qiskit-FNO literature (Jain et al., arXiv:2306.15415; Marcandelli et al., arXiv:2507.08746; Papierz et al., arXiv:2604.04828) differs from this design.
This project is **not** the PHQFNO of Marcandelli et al.
