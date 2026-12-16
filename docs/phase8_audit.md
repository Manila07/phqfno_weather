# Phase 8: scientific and software audit

Date: 12 December 2026. Environment: Linux, Python 3.13.18, 2 CPU cores, no GPU. Everything below was run, unless listed as pending.

## 1. Checks
| Area | Check | Result |
|---|---|---|
| Equations | Conservative form, flux, wave speed reviewed against `swe/solver.py`; linear-wave limit used as a reference | Consistent |
| Solver | Still water, conservation (2e-16), exact dam break (L1 1.70→0.20%, order 1.05), smooth convergence (order ~2.4), linear wave (0.29%), symmetry, energy, positivity | 59-test suite passes |
| Dataset | Finite, depth 0.90–1.34, drift <4e-9, regeneration from seed identical, no leakage across splits, label error vs a finer grid 0.10–0.54% | Pass |
| FNO | Shapes, shift equivariance, overfit of a tiny set, checkpoint round trip, 60-epoch baseline 0.55 ± 0.02% | Pass |
| Qiskit execution | Real `QuantumCircuit`, `AerSimulator` statevector, depth 14 / 6, Aer vs Qiskit `Statevector` (3e-16) | Pass |
| Gradient flow | Parameter shift vs finite differences (<1e-10), vs `EstimatorQNN`+`TorchConnector` (<1e-6), end-to-end loss gradient wrt circuit weights vs finite differences (5.7e-7); all 16 weights have nonzero gradient | Pass |
| Reproducibility | Same seed gives the same circuit output; data hashes identical on regeneration; fresh clone passes the tests (56 passed, 7 data-dependent skipped) | Pass, with the limits below |
| Statistics | Paired by seed, 95% t intervals, t-test and Wilcoxon, Holm over 3 primary comparisons, rules fixed before training | Applied as specified |
| Generalisation | 7 shifted sets, exploratory | No meaningful differences between models |
| Efficiency | Training step 135 ms (FNO) vs 347 ms (Qiskit); inference 5.1 vs 9.4 ms per state; ~1.5M simulated circuits per quantum run | Measured |

## 2. Outcome of the main experiment
Outcome by the pre-set rules: **no measurable difference** (all three primary 95% intervals inside ±5%; Holm p = 1.0). See `results_swe/phase7/summary.md`.

## 3. Completed
Phases 1–9 deliverables: solver, dataset, FNO, circuit, hybrid, five-model experiment with 6 seeds (30 runs), benchmark, analysis, 59 passing tests,
requirements files, reproduction guide, README, IEEE-style paper (`paper/paper.pdf`, source `paper/paper.tex`), internship summary.

## 4. Problems met and how they were handled (failed or corrected items)
- Phase 7 training jobs were stopped twice by sandbox restarts; the runner is resumable and was relaunched. No result was edited or discarded.
- Forward-only timing equalled training timing because Jacobians were computed under `no_grad`; fixed (`want_grad`) and tested.
- Several test-helper bugs (dtype casting of complex weights) were fixed; they were test bugs, not model bugs.
- Qiskit ML `TorchConnector` is about 22× slower than the custom wrapper (4.2 s vs 0.19 s per batch of 20), so it is used only as a reference in tests.

## 5. Pending or not done (not marked complete)
- A full five-model fresh-clone reproduction was **not** run. Only the test suite was run from a fresh clone (data-dependent tests skipped). Dataset regeneration was verified in Phase 3/4 by hash, but the Phase 7 experiment was not re-run from scratch.
- Windows and macOS untested. GPU untested.
- Packages tested only at the versions in `requirements-tested.txt`; compatibility with other versions is not established.
- No longer training (all best checkpoints were at epoch 30), no hyper-parameter tuning, no more than 6 seeds.
- No PDEBench or real data; no noise model; no quantum hardware (and none claimed).
- The paper has placeholders for author and affiliation. The IEEE class file was not available in the build environment, so the supplied PDF uses a two-column fallback layout; compile `paper/paper.tex` with the official `IEEEtran` class (for example on Overleaf) for the true IEEE format. Four classical references (Rusanov, Toro, Stoker, Gottlieb–Shu–Tadmor) were written from memory and must be verified.

## 6. Scientific limitations
- Simulation only; 4 qubits can be simulated exactly on a laptop, so a simulator cannot show hardware or scale effects.
- Easy problem: the one-step model error (0.55–0.8%) is similar in size to the label error (0.1–0.54%), which limits sensitivity to small branch effects. The decision to keep this dataset (instead of making the problem harder before Phase 5) was made to keep the validated pipeline; a harder dataset is the most useful next experiment.
- The circuit gradient was ~100× smaller than other branch weights at initialisation; whether this explains the null result was not tested.
- Six seeds give intervals of about ±2%, so differences smaller than about 3% cannot be ruled out.


# Phase 10 addendum (strengthening study)
Added after the audit above: a harder dataset, a pilot, and a second experiment (`docs/phase10_pass_limits.md` fixed the rules beforehand).

| Item | Result |
|---|---|
| Hard dataset checks | All pass limits met: finite, min depth 0.56, drift <4e-9, no seed overlap, exact regeneration, label error 0.34-3.6% (<5%) |
| Headroom (pilot FNO, 30 epochs) | 1.73% test error, 5.1x label error at t = 0.1 (limit 3x): passed |
| Epochs | Cap of 60 used (validation error 1.85% / 1.47% / 1.27% at 30 / 60 / 100 epochs): still not converged |
| Circuit learning-rate pilot | Multipliers 1, 10, 100 within 1% of each other for quantum and matched models; multiplier 1 chosen by the tie rule |
| Main experiment B | 4 models x 8 seeds x 60 epochs, all 32 runs completed; outcome by the pre-set rules: no measurable difference (intervals about +-0.5%) |
| Tests | 63 pass (`results_swe/test_output.txt`) |
| Phase 7 results after the analysis script refactor | Byte-identical `summary.json` |

Pending or not done: neither experiment was re-run end to end from a fresh clone; the benchmark timings were measured once and reused for Experiment B (same architectures and shapes); the MLP model was not run in Experiment B; convergence not reached; Windows untested; no noise model, no hardware, no public benchmark.
Corrections made along the way: the hard data's maximum Froude number is 0.53, not the 0.3 estimated in advance; the paper reports the measured value.
