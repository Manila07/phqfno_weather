# Results (phase7, 6 seeds: [0, 1, 2, 3, 4, 5])

Relative L2 errors are in %, on the held-out test set unless stated. Intervals are 95% t-intervals over seeds.

## Accuracy (one step of 0.1 time units, 500 test pairs)

| Model | Parameters | Core weights | Rel. L2 mean | SD | 95% CI | MSE (h-1) | RMSE (h-1) | RMSE u | RMSE v | Mean-depth error, rollout |
|---|---|---|---|---|---|---|---|---|---|---|
| FNO | 464,099 | 0 | 0.807 | 0.033 | 0.772 to 0.841 | 7.71e-08 | 2.77e-04 | 2.48e-04 | 2.35e-04 | 1.1e-04 |
| FNO+MLP | 464,304 | 76 | 0.812 | 0.032 | 0.778 to 0.845 | 7.85e-08 | 2.80e-04 | 2.49e-04 | 2.36e-04 | 1.1e-04 |
| FNO+quantum (Qiskit) | 464,244 | 16 | 0.810 | 0.032 | 0.776 to 0.843 | 7.69e-08 | 2.77e-04 | 2.50e-04 | 2.34e-04 | 1.2e-04 |
| FNO+quantum, no CNOT | 464,244 | 16 | 0.814 | 0.030 | 0.782 to 0.845 | 7.71e-08 | 2.78e-04 | 2.50e-04 | 2.37e-04 | 1.2e-04 |
| FNO+matched classical | 464,244 | 16 | 0.812 | 0.035 | 0.775 to 0.848 | 7.83e-08 | 2.80e-04 | 2.49e-04 | 2.35e-04 | 1.1e-04 |

## Paired comparisons: FNO+quantum minus comparison model (negative favours the quantum model)

| Compared with | Difference (points) | 95% CI | Relative difference | 95% CI | Quantum better in | t-test p | Holm p | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| FNO | +0.0029 | -0.0093 to +0.0150 | +0.4% | -1.1% to +1.9% | 2/6 | 0.571 | 1.000 | 0.688 |
| FNO+matched classical | -0.0023 | -0.0230 to +0.0184 | -0.3% | -2.8% to +2.3% | 3/6 | 0.785 | 1.000 | 1.000 |
| FNO+quantum, no CNOT | -0.0041 | -0.0168 to +0.0086 | -0.5% | -2.1% to +1.1% | 3/6 | 0.448 | 1.000 | 0.438 |
| FNO+MLP (secondary) | -0.0023 | -0.0179 to +0.0133 | -0.3% | -2.2% to +1.6% | 3/6 | 0.719 | n/a | 1.000 |

**Outcome by the pre-set rules (docs/phase7_protocol.md): NO MEASURABLE DIFFERENCE (all intervals inside +-5%).**

## Prediction error against horizon (rollout from t = 0, relative L2 %, mean and 95% CI half-width)

| Model | t=0.1 | t=0.2 | t=0.3 | t=0.4 | t=0.5 |
|---|---|---|---|---|---|
| FNO | 0.81 ± 0.02 | 1.33 ± 0.05 | 1.67 ± 0.06 | 2.04 ± 0.08 | 2.31 ± 0.09 |
| FNO+MLP | 0.81 ± 0.03 | 1.33 ± 0.05 | 1.68 ± 0.07 | 2.06 ± 0.07 | 2.32 ± 0.08 |
| FNO+quantum (Qiskit) | 0.81 ± 0.03 | 1.33 ± 0.04 | 1.67 ± 0.06 | 2.04 ± 0.07 | 2.31 ± 0.08 |
| FNO+quantum, no CNOT | 0.81 ± 0.03 | 1.34 ± 0.04 | 1.68 ± 0.06 | 2.05 ± 0.07 | 2.31 ± 0.09 |
| FNO+matched classical | 0.81 ± 0.03 | 1.33 ± 0.06 | 1.68 ± 0.08 | 2.06 ± 0.09 | 2.32 ± 0.09 |

## Generalisation: one-step relative L2 (%), mean over seeds (exploratory, no significance claims)

| Test set | FNO | FNO+MLP | FNO+quantum (Qiskit) | FNO+quantum, no CNOT | FNO+matched classical | Quantum vs FNO, relative difference (95% CI) | No change | Linear wave g=1 |
|---|---|---|---|---|---|---|---|---|
| test (in distribution) | 0.807 | 0.812 | 0.810 | 0.814 | 0.812 | +0.4% (-1.1 to +1.9) | 82.3 | 2.91 |
| bigger bumps | 2.909 | 2.904 | 2.902 | 2.904 | 2.936 | -0.2% (-1.6 to +1.1) | 94.0 | 5.80 |
| faster initial flow | 2.655 | 2.652 | 2.646 | 2.640 | 2.647 | -0.4% (-1.2 to +0.5) | 70.2 | 4.69 |
| narrower bumps | 1.935 | 1.975 | 1.954 | 1.956 | 1.980 | +1.0% (+0.2 to +1.8) | 96.1 | 3.66 |
| more bumps | 1.374 | 1.382 | 1.374 | 1.376 | 1.387 | +0.0% (-1.4 to +1.4) | 84.0 | 3.50 |
| gravity g = 1.5 (not an input) | 25.355 | 25.358 | 25.354 | 25.357 | 25.355 | -0.0% (-0.0 to +0.0) | 99.6 | 26.42 (true g: 3.41) |
| resolution 32 | 0.781 | 0.787 | 0.785 | 0.790 | 0.788 | +0.5% (-0.9 to +1.9) | 86.4 | 2.98 |
| resolution 128 | 0.834 | 0.840 | 0.838 | 0.841 | 0.842 | +0.5% (-1.3 to +2.4) | 82.1 | 2.88 |

## Cost

| Model | Training minutes per run (mean) | Circuits executed in training | Best epoch (mean) |
|---|---|---|---|
| FNO | 6.4 | 0 | 30.0 |
| FNO+MLP | 7.4 | 0 | 30.0 |
| FNO+quantum (Qiskit) | 11.9 | 1,476,000 | 30.0 |
| FNO+quantum, no CNOT | 11.8 | 1,476,000 | 30.0 |
| FNO+matched classical | 7.3 | 0 | 30.0 |

Training times were measured with 2 runs sharing 2 CPU cores (1 thread each), so they are comparable between models but not to a dedicated machine.

Benchmark (Linux x86_64, 2 CPU threads, torch 2.15.0+cu132, batch of 20 at 64x64, run alone):

| Model | Training step (ms) | Inference, 1 state (ms) | Inference, batch of 20 (ms) | Peak memory (MB) |
|---|---|---|---|---|
| FNO | 135 | 5.1 | 40.0 | 957 |
| FNO+MLP | 159 | 7.2 | 49.4 | 982 |
| FNO+quantum (Qiskit) | 347 | 9.4 | 47.9 | 1019 |
| FNO+quantum, no CNOT | 336 | 8.7 | 54.4 | 1020 |
| FNO+matched classical | 161 | 7.6 | 50.0 | 991 |
