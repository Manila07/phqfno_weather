# Phase 7 experimental protocol (written before any Phase 7 training run)

Seen beforehand: the Phase 4 FNO results (60 epochs, 3 seeds), and Phase 5/6 unit-test outputs, including
a one-batch gradient norm of the circuit weights that was about 100 times smaller than that of the
other branch weights. No Phase 7 accuracy result of any hybrid model has been seen.

## Design
- **Data:** the Phase 3 splits, unchanged. Training pairs 1000, validation 200, test 500 (100 trajectories).
- **Models:** FNO; FNO+MLP (76 core weights); FNO+quantum (Qiskit circuit, 16); FNO+quantum without
  CNOTs (16); FNO+matched classical (16). Everything except the core is identical (see `swe/hybrid.py`).
- **Budget:** 30 epochs, Adam, learning rate 0.003 with cosine decay, batch 20, relative-L2 loss. No tuning for
  any model. The checkpoint with the lowest validation loss is evaluated.
  This is half the Phase 4 budget, chosen so that 30 runs fit into about 2.5 hours on 2 CPU cores.
- **Seeds:** 0 to 5 (6). Within a seed all models share the starting backbone and interface weights, and
  the batch order. Seeds vary initialisation and batch order only, not the data.
- **Primary metric:** test relative L2 error of one step (0.1 time units), all channels.
- **Primary comparisons (paired by seed):** quantum vs FNO, quantum vs matched classical, quantum vs
  no-CNOT. Holm correction over these three (paired t-test p-values). Secondary: quantum vs MLP.
- **Also reported:** MSE and RMSE per variable, rollout error at t = 0.1 to 0.5, mean-depth (mass) error
  of the rollout, parameter counts, training time, inference time, memory, circuit executions.
- **Generalisation sets (exploratory, no significance claims):** bigger bumps (height 0.2-0.35), faster initial
  flow (0.1-0.2), narrower bumps (width 0.04-0.06), more bumps (4-6), gravity g = 1.5 (not a model input),
  resolution 32 and 128 (not trained on).

## Outcome rules (applied mechanically by `scripts/09_analyze_experiment.py`)
Let d = relative error difference of the quantum model against a comparison model, as a percentage of the
comparison model's mean error (negative means quantum is better), with a 95% t confidence interval.
- **Improvement:** against all three primary comparisons, d <= -5% and Holm p < 0.05.
- **Worse:** against the plain FNO, d >= +5% with Holm p < 0.05 (reported the same way against others).
- **No measurable difference:** the 95% interval of d lies inside -5% to +5% for all three comparisons.
- **Inconclusive:** anything else. With 6 seeds this is a likely outcome, and it is an honest one.
A 5% change is the smallest difference we regard as worth reporting; it is a judgement, not a physical constant.

## Known limits, stated in advance
Six seeds give wide intervals. Simulator costs are not hardware costs. One narrow family of flows. Labels
are accurate to about 0.1-0.5% (Phase 3). The circuit only sees four numbers per sample.
