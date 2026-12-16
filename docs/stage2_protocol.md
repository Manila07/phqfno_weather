# Stage 2 protocol: physical validation and noise sensitivity (written before the experiments were run)

## A. Physical validation of the trained models (no new training)
For every trained model of Experiment B (hard data, 8 seeds x 4 models) the 5-step rollout is computed on the 100 test trajectories and compared with the solver:
1. relative error of domain-mean depth (mass), of domain-mean momentum (hu, hv), and of total energy, as functions of time;
2. minimum predicted depth (positivity);
3. periodic-shift equivariance: model(shift(x)) against shift(model(x)) for 2 random integer shifts per sample;
4. x-y swap: model(swap(x)) against swap(model(x)). The FNO is **not** built to be swap symmetric, so this is only measured, not required.
No pass limit is set for 1, 2 and 4 (they are measurements to report, including bad values). Limit for 3: relative difference < 1e-4 for every model (float32 rounding; the architecture is shift-equivariant by construction and unit-tested). Failing this limit would be reported as an implementation defect.

## B. Noise sensitivity of the trained circuits (inference only)
The quantum models were trained with exact noiseless expectation values. We evaluate the trained models of Experiment B (seeds 0-3) on the test set with the circuit executed
(i) with finite shots, no gate noise: 100, 1,000, 10,000 shots; (ii) with depolarising gate noise (single-qubit error p, CNOT error 10p; p = 1e-4, 1e-3, 1e-2), exact expectation values via the density-matrix method; (iii) both: p = 1e-3 with 1,000 shots.
Measured quantity: one-step test relative L2 error and its change relative to the noiseless value of the same model. This measures **sensitivity of models trained without noise**; it is not noise-aware training, and it is not a hardware result.

Sanity limits for the new noisy evaluator, to be met before any noisy result is used:
- noise-free density-matrix evaluator reproduces the exact statevector expectation values to < 1e-10;
- noise-free shot evaluator: error of the estimated expectation shrinks as 1/sqrt(shots) (fitted slope in log-log within 0.5 +- 0.1);
- noiseless evaluation of a trained model with the new evaluator reproduces its stored one-step error to < 1e-6 relative.
Seeds 0-3 are fixed in advance; no other seeds are added after seeing results.
The matched classical model has no circuit and is not affected, so it is not part of this test.
