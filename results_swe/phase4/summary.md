# Classical FNO: test results

Machine: Linux x86_64, 2 CPU threads, torch 2.15.0+cu132

## One step (0.1 time units), 500 test pairs. FNO: mean ± SD over 3 seeds.

| Method | Rel. L2 all (%) | Rel. L2 h-1 (%) | Rel. L2 u (%) | Rel. L2 v (%) |
|---|---|---|---|---|
| No change | 82.26 | 90.40 | 83.38 | 82.25 |
| Linear wave (no learning) | 2.91 | 3.07 | 2.95 | 2.90 |
| FNO | 0.55 ± 0.02 | 0.55 ± 0.02 | 0.58 ± 0.04 | 0.56 ± 0.02 |

| Variable | FNO MSE | FNO RMSE |
|---|---|---|
| h - 1 | 4.03e-08 ± 2.94e-09 | 2.01e-04 ± 7.26e-06 |
| u | 2.79e-08 ± 3.55e-09 | 1.67e-04 ± 1.08e-05 |
| v | 2.54e-08 ± 1.28e-09 | 1.59e-04 ± 3.99e-06 |

## Rollout from t=0 (predictions fed back in): relative L2 all channels (%)

| Method | t=0.1 | t=0.2 | t=0.3 | t=0.4 | t=0.5 |
|---|---|---|---|---|---|
| No change | 81.11 | 123.35 | 134.67 | 129.61 | 119.37 |
| Linear wave (no learning) | 3.49 | 6.27 | 8.50 | 10.67 | 12.21 |
| FNO | 0.55 ± 0.02 | 0.88 ± 0.04 | 1.09 ± 0.05 | 1.34 ± 0.07 | 1.53 ± 0.08 |

## Training

| Seed | Best epoch | Train loss | Val loss | Minutes | Largest mean-depth error in rollout |
|---|---|---|---|---|---|
| 0 | 60 | 0.00397 | 0.00502 | 7.3 | 2.8e-04 |
| 1 | 60 | 0.00413 | 0.00520 | 7.1 | 1.8e-04 |
| 2 | 60 | 0.00436 | 0.00540 | 6.9 | 4.5e-04 |

Trainable parameters: 464,099. Inference: 5.0 ms per state, 32 ms per batch of 20.

**Baseline gate (docs/phase4_pass_limits.md): PASSED.**
