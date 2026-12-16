# Results (10 seeds). Errors are relative L2 in %.

## Accuracy, in distribution

| Model | Parameters | Trainable core weights | Mean | SD | 95% CI |
|---|---|---|---|---|---|
| FNO | 463,969 | 0 | 5.51 | 0.55 | 5.11 to 5.90 |
| FNO+MLP | 464,451 | 58 | 5.52 | 0.55 | 5.13 to 5.91 |
| FNO+quantum | 464,409 | 16 | 5.56 | 0.58 | 5.14 to 5.98 |
| FNO+quantum, no CNOTs | 464,409 | 16 | 5.59 | 0.51 | 5.23 to 5.96 |
| FNO+matched classical | 464,409 | 16 | 5.44 | 0.62 | 5.00 to 5.88 |

## Paired comparisons: FNO+quantum minus other (negative favours quantum)

| Compared with | Difference (points) | 95% CI | Quantum better in | t-test p | Holm p | Wilcoxon p | Error reduction |
|---|---|---|---|---|---|---|---|
| FNO | +0.0506 | -0.2653 to +0.3665 | 6/10 seeds | 0.725 | 0.932 | 0.625 | -0.9% |
| FNO+matched classical | +0.1205 | -0.1096 to +0.3506 | 3/10 seeds | 0.267 | 0.800 | 0.275 | -2.2% |
| FNO+quantum, no CNOTs | -0.0347 | -0.1379 to +0.0685 | 4/10 seeds | 0.466 | 0.932 | 1.000 | +0.6% |
| FNO+MLP | +0.0386 | -0.1620 to +0.2392 | 6/10 seeds | 0.674 | secondary | 0.695 | -0.7% |

**Pre-set criterion for 'the circuit helps': NOT MET.**

## Generalization (mean ± 95% half-width)

| Test set | FNO | FNO+MLP | FNO+quantum | FNO+quantum, no CNOTs | FNO+matched classical | no change | exact solver using training nu |
|---|---|---|---|---|---|---|---|
| in distribution | 5.51 ± 0.40 | 5.52 ± 0.39 | 5.56 ± 0.42 | 5.59 ± 0.36 | 5.44 ± 0.44 | 87.5 | 0.0 |
| faster velocity (0.2-0.3) | 44.41 ± 1.64 | 44.57 ± 1.29 | 44.46 ± 1.60 | 44.41 ± 1.58 | 44.45 ± 1.33 | 136.3 | 0.0 |
| less diffusion (nu=0.0005) | 16.95 ± 0.10 | 16.94 ± 0.13 | 16.97 ± 0.14 | 16.98 ± 0.13 | 16.94 ± 0.14 | 84.0 | 15.6 |
| more diffusion (nu=0.005) | 24.88 ± 0.14 | 24.89 ± 0.16 | 24.88 ± 0.14 | 24.87 ± 0.15 | 24.86 ± 0.17 | 97.4 | 24.6 |
| 4 blobs | 11.48 ± 2.13 | 11.55 ± 2.09 | 11.73 ± 1.86 | 11.94 ± 1.58 | 11.32 ± 2.14 | 74.3 | 0.0 |
| narrow blobs (0.04-0.06) | 18.43 ± 1.02 | 18.60 ± 0.97 | 18.15 ± 0.99 | 18.43 ± 1.10 | 18.34 ± 1.22 | 153.0 | 0.0 |
| resolution 32 | 5.51 ± 0.40 | 5.52 ± 0.39 | 5.56 ± 0.42 | 5.59 ± 0.36 | 5.44 ± 0.44 | 87.5 | 0.0 |
| resolution 96 | 5.51 ± 0.40 | 5.52 ± 0.39 | 5.56 ± 0.42 | 5.59 ± 0.36 | 5.44 ± 0.44 | 87.5 | 0.0 |
| resolution 128 | 5.51 ± 0.40 | 5.52 ± 0.39 | 5.56 ± 0.42 | 5.59 ± 0.36 | 5.44 ± 0.44 | 87.5 | 0.0 |

## Efficiency (Linux x86_64, 2 threads, batch of 20 at 64x64)

| Model | Training step (ms) | Inference (ms per batch) | Extra peak memory in training (MB) |
|---|---|---|---|
| FNO | 123 | 37 | 365 |
| FNO+MLP | 128 | 39 | 377 |
| FNO+quantum | 141 | 40 | 388 |
| FNO+quantum, no CNOTs | 136 | 37 | 387 |
| FNO+matched classical | 135 | 38 | 387 |
