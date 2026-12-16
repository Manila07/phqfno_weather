# Results (phase10, 8 seeds: [0, 1, 2, 3, 4, 5, 6, 7])

Relative L2 errors are in %, on the held-out test set unless stated. Intervals are 95% t-intervals over seeds.

## Accuracy (one step of 0.1 time units, 500 test pairs)

| Model | Parameters | Core weights | Rel. L2 mean | SD | 95% CI | MSE (h-1) | RMSE (h-1) | RMSE u | RMSE v | Mean-depth error, rollout |
|---|---|---|---|---|---|---|---|---|---|---|
| FNO | 464,099 | 0 | 1.388 | 0.042 | 1.352 to 1.423 | 3.71e-06 | 1.92e-03 | 1.53e-03 | 1.50e-03 | 4.0e-04 |
| FNO+quantum (Qiskit) | 464,244 | 16 | 1.392 | 0.038 | 1.360 to 1.423 | 3.73e-06 | 1.93e-03 | 1.53e-03 | 1.50e-03 | 4.0e-04 |
| FNO+quantum, no CNOT | 464,244 | 16 | 1.393 | 0.037 | 1.361 to 1.424 | 3.73e-06 | 1.93e-03 | 1.53e-03 | 1.50e-03 | 4.1e-04 |
| FNO+matched classical | 464,244 | 16 | 1.397 | 0.041 | 1.363 to 1.431 | 3.76e-06 | 1.94e-03 | 1.54e-03 | 1.51e-03 | 4.1e-04 |

## Paired comparisons: FNO+quantum minus comparison model (negative favours the quantum model)

| Compared with | Difference (points) | 95% CI | Relative difference | 95% CI | Quantum better in | t-test p | Holm p | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| FNO | +0.0042 | -0.0026 to +0.0111 | +0.3% | -0.2% to +0.8% | 2/8 | 0.189 | 0.482 | 0.148 |
| FNO+matched classical | -0.0051 | -0.0128 to +0.0026 | -0.4% | -0.9% to +0.2% | 7/8 | 0.161 | 0.482 | 0.148 |
| FNO+quantum, no CNOT | -0.0009 | -0.0077 to +0.0060 | -0.1% | -0.6% to +0.4% | 5/8 | 0.773 | 0.773 | 0.844 |

**Outcome by the pre-set rules (docs/phase10_pass_limits.md): NO MEASURABLE DIFFERENCE (all intervals inside +-5%).**

## Prediction error against horizon (rollout from t = 0, relative L2 %, mean and 95% CI half-width)

| Model | t=0.1 | t=0.2 | t=0.3 | t=0.4 | t=0.5 |
|---|---|---|---|---|---|
| FNO | 0.96 ± 0.04 | 1.52 ± 0.06 | 2.08 ± 0.07 | 2.76 ± 0.09 | 3.55 ± 0.10 |
| FNO+quantum (Qiskit) | 0.96 ± 0.03 | 1.52 ± 0.06 | 2.08 ± 0.07 | 2.76 ± 0.07 | 3.56 ± 0.09 |
| FNO+quantum, no CNOT | 0.97 ± 0.03 | 1.52 ± 0.05 | 2.09 ± 0.06 | 2.76 ± 0.07 | 3.56 ± 0.08 |
| FNO+matched classical | 0.97 ± 0.04 | 1.53 ± 0.06 | 2.10 ± 0.07 | 2.78 ± 0.08 | 3.58 ± 0.10 |

## Generalisation: one-step relative L2 (%), mean over seeds (exploratory, no significance claims)

| Test set | FNO | FNO+quantum (Qiskit) | FNO+quantum, no CNOT | FNO+matched classical | Quantum vs FNO, relative difference (95% CI) | No change | Linear wave g=1 |
|---|---|---|---|---|---|---|---|
| test (in distribution) | 1.388 | 1.392 | 1.393 | 1.397 | +0.3% (-0.2 to +0.8) | 85.6 | 10.76 |
| bigger bumps | 3.203 | 3.214 | 3.213 | 3.226 | +0.3% (-0.2 to +0.9) | 95.4 | 15.52 |
| faster initial flow | 3.868 | 3.875 | 3.872 | 3.886 | +0.2% (-0.2 to +0.6) | 74.2 | 16.51 |
| narrower bumps | 2.919 | 2.930 | 2.931 | 2.937 | +0.4% (+0.0 to +0.7) | 82.4 | 10.99 |
| more bumps | 2.381 | 2.390 | 2.392 | 2.400 | +0.4% (-0.1 to +1.0) | 92.1 | 12.89 |
| gravity g = 1.5 (not an input) | 28.551 | 28.549 | 28.547 | 28.552 | -0.0% (-0.0 to +0.0) | 101.1 | 32.46 (true g: 12.09) |
| resolution 32 | 1.345 | 1.350 | 1.350 | 1.354 | +0.4% (-0.1 to +0.8) | 86.3 | 10.78 |
| resolution 128 | 2.278 | 2.282 | 2.283 | 2.288 | +0.2% (-0.1 to +0.4) | 85.0 | 11.82 |

## Cost

| Model | Training minutes per run (mean) | Circuits executed in training | Best epoch (mean) |
|---|---|---|---|
| FNO | 12.6 | 0 | 60.0 |
| FNO+quantum (Qiskit) | 22.6 | 2,952,000 | 60.0 |
| FNO+quantum, no CNOT | 23.0 | 2,952,000 | 60.0 |
| FNO+matched classical | 14.3 | 0 | 60.0 |

Training times were measured with 2 runs sharing 2 CPU cores (1 thread each), so they are comparable between models but not to a dedicated machine.

Benchmark (Linux x86_64, 2 CPU threads, torch 2.15.0+cu132, batch of 20 at 64x64, run alone):

| Model | Training step (ms) | Inference, 1 state (ms) | Inference, batch of 20 (ms) | Peak memory (MB) |
|---|---|---|---|---|
| FNO | 135 | 5.1 | 40.0 | 957 |
| FNO+quantum (Qiskit) | 347 | 9.4 | 47.9 | 1019 |
| FNO+quantum, no CNOT | 336 | 8.7 | 54.4 | 1020 |
| FNO+matched classical | 161 | 7.6 | 50.0 | 991 |
