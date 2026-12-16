# Results (10 seeds). Errors are relative L2 in %.

## Accuracy, in distribution

| Model | Parameters | Trainable core weights | Mean | SD | 95% CI |
|---|---|---|---|---|---|
| FNO | 72,065 | 0 | 0.361 | 0.029 | 0.340 to 0.381 |
| FNO+MLP | 72,799 | 58 | 0.362 | 0.023 | 0.346 to 0.378 |
| FNO+quantum | 72,757 | 16 | 0.358 | 0.026 | 0.339 to 0.376 |
| FNO+quantum, no CNOTs | 72,757 | 16 | 0.360 | 0.024 | 0.343 to 0.377 |
| FNO+matched classical | 72,757 | 16 | 0.362 | 0.023 | 0.346 to 0.379 |

## Paired comparisons: FNO+quantum minus other (negative favours quantum)

| Compared with | Difference (points) | 95% CI | Quantum better in | t-test p | Holm p | Wilcoxon p | Error reduction |
|---|---|---|---|---|---|---|---|
| FNO | -0.0028 | -0.0107 to +0.0050 | 5/10 seeds | 0.434 | 0.699 | 0.557 | +0.8% |
| FNO+matched classical | -0.0047 | -0.0118 to +0.0024 | 8/10 seeds | 0.169 | 0.508 | 0.131 | +1.3% |
| FNO+quantum, no CNOTs | -0.0020 | -0.0066 to +0.0026 | 7/10 seeds | 0.350 | 0.699 | 0.193 | +0.6% |
| FNO+MLP | -0.0044 | -0.0158 to +0.0071 | 7/10 seeds | 0.409 | secondary | 0.375 | +1.2% |

**Pre-set criterion for 'the circuit helps': NOT MET.**

## Generalization (mean ± 95% half-width)

| Test set | FNO | FNO+MLP | FNO+quantum | FNO+quantum, no CNOTs | FNO+matched classical | no change |
|---|---|---|---|---|---|---|
| in distribution | 0.361 ± 0.020 | 0.362 ± 0.016 | 0.358 ± 0.019 | 0.360 ± 0.017 | 0.362 ± 0.017 | 272.4 |
| larger amplitude (x1.5) | 1.253 ± 0.077 | 1.278 ± 0.058 | 1.253 ± 0.071 | 1.258 ± 0.055 | 1.291 ± 0.039 | 364.5 |
| rougher start (8 waves) | 3.775 ± 0.131 | 3.759 ± 0.156 | 3.798 ± 0.145 | 3.791 ± 0.149 | 3.784 ± 0.146 | 283.9 |
| resolution 64 | 0.361 ± 0.020 | 0.362 ± 0.016 | 0.358 ± 0.019 | 0.360 ± 0.017 | 0.362 ± 0.017 | 272.4 |
| resolution 256 | 0.361 ± 0.020 | 0.362 ± 0.016 | 0.358 ± 0.019 | 0.360 ± 0.017 | 0.362 ± 0.017 | 272.4 |
