# Phase 4: classical Fourier Neural Operator

## Idea
A normal convolution looks at neighbours. A Fourier layer transforms the field into waves (FFT),
multiplies the longest waves by learned complex weights, drops the shortest ones (mode truncation)
and transforms back. One layer can therefore connect distant points. A parallel 1x1 convolution keeps
local detail, and GELU adds nonlinearity.

## Architecture (`swe/fno.py`)
| Stage | Shape (B = batch) |
|---|---|
| Input h, u, v, then normalised | (B, 3, 64, 64) |
| Lift (1x1) | (B, 20, 64, 64) |
| 4 blocks: spectral convolution (12 modes) + 1x1 | (B, 20, 64, 64) |
| inside a block, after rfft2 | (B, 20, 64, 33), complex |
| Head (1x1, GELU, 1x1) | (B, 64, 64, 64) to (B, 3, 64, 64) |
| Output = input + predicted change | (B, 3, 64, 64) |

Trainable parameters: 464,099 (PyTorch counts each complex weight once).
Normalisation uses training data only. Loss: relative L2 over the normalised channels.
Adam, learning rate 0.003 with cosine decay, 60 epochs, batch 20, 3 seeds. The checkpoint with the
lowest validation loss is kept.

## Results
### One step (0.1 time units), 500 test pairs. FNO: mean ± SD over 3 seeds.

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

### Rollout from t=0 (predictions fed back in): relative L2 all channels (%)

| Method | t=0.1 | t=0.2 | t=0.3 | t=0.4 | t=0.5 |
|---|---|---|---|---|---|
| No change | 81.11 | 123.35 | 134.67 | 129.61 | 119.37 |
| Linear wave (no learning) | 3.49 | 6.27 | 8.50 | 10.67 | 12.21 |
| FNO | 0.55 ± 0.02 | 0.88 ± 0.04 | 1.09 ± 0.05 | 1.34 ± 0.07 | 1.53 ± 0.08 |

### Training

| Seed | Best epoch | Train loss | Val loss | Minutes | Largest mean-depth error in rollout |
|---|---|---|---|---|---|
| 0 | 60 | 0.00397 | 0.00502 | 7.3 | 2.8e-04 |
| 1 | 60 | 0.00413 | 0.00520 | 7.1 | 1.8e-04 |
| 2 | 60 | 0.00436 | 0.00540 | 6.9 | 4.5e-04 |

Trainable parameters: 464,099. Inference: 5.0 ms per state, 32 ms per batch of 20.

**Baseline gate (docs/phase4_pass_limits.md): PASSED.**

![Training curves](../results_swe/phase4/training_curves.png)
![Height](../results_swe/phase4/prediction_height.png)
![Velocity](../results_swe/phase4/prediction_speed.png)

## What the results mean
- The FNO's one-step error (0.55%) is about five times lower than the linear-wave solution (2.91%),
  so it has learned some of the nonlinear behaviour.
- Error grows when predictions are fed back in, to 1.5% at t=0.5.
- The FNO does not conserve mass exactly, unlike the solver.
- The best epoch was the last one, so a longer run might do slightly better.
- **Little headroom:** the targets themselves are only accurate to about 0.1-0.5%. Before comparing
  quantum and classical branches, consider a harder setting (larger waves, longer time step) or finer
  targets, fixed before any quantum result is seen.
- No claim is made against other neural models; none has been compared yet.
