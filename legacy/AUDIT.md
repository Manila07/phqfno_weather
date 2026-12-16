# Research audit

In PROTOCOL.md, "PHQFNO" means the model now called "FNO+quantum". Sections 1-3 describe the 2D study (`results/summary.md`); the Burgers follow-up is below.

## 1. What is correct (and how it was checked)
- **Data solver:** matches the closed-form Gaussian solution to about 3.5e-4 (`test_data.py`).
  The small gap is expected: initial blobs use only the nearest periodic image.
- **Circuit simulation:** matches an independent matrix simulation (`test_quantum.py`).
- **Pairing:** within a seed, all models share backbone starting weights and batch order, and all
  branch models share the branch's linear layers. The earlier 3-seed version did not do this fully.
- **Matched control:** 16 trainable weights, the same as the circuit. It also uses a fixed random
  projection, so it matches trainable weights, not every aspect of the circuit.

## 2. What the evidence shows
- The pre-set criterion for "the circuit helps" is **not met**.
- The unadjusted 95% intervals exclude an error reduction of 5% or more against FNO, the matched
  control and the no-CNOT circuit, on this task.
- Removing entanglement (CNOTs) made no detectable difference.
- The 3-seed pattern (quantum slightly ahead of FNO in every seed) did not hold with 10 seeds.
- **The global branch itself adds nothing measurable over plain FNO.** So this task cannot tell
  good and bad branch cores apart.
- **Faster velocities:** error rises from about 5.5% to about 44% for every model. None generalizes well.
- **Different diffusion:** errors are close to that of an exact solver that assumes the training value.
  This is expected because nu is not a model input; it is not a fair test of operator learning.
- **Resolution 32-128:** error is unchanged. The fields are smooth, so this is an easy transfer test.
- **Cost:** the quantum branch has a slower training step than plain FNO in this CPU benchmark.

## 3. Limits of this implementation
- The 4-qubit circuit is simulated classically. Each input angle is encoded once, so every output is a
  simple function of sines and cosines of the four angles. No quantum speed-up can be claimed.
- The circuit only sees 4 numbers pooled from the whole field.
- One linear PDE, one fixed training set, no hyperparameter search or validation set.
- Seeds measure variation from initialisation and batch order only, not from the data.

## Follow-up: 1D Burgers
- Data is exact (Cole-Hopf) and agrees with a separate time-stepping solver to about 1e-12.
- Plain FNO already reaches about 0.36% error. The criterion for "the circuit helps" is not met.
- Error rises to about 1.3% at 1.5x amplitude and about 3.8% with rougher starts, similarly for all models.
- The problem is nonlinear but still easy for FNO, so it leaves little room to show a gain.

## 4. Changes that would strengthen the work, in order
1. A harder nonlinear task from a public benchmark (2D Navier-Stokes or shallow water).
2. Make nu and a wider velocity range model inputs in training, then test outside that range.
3. A validation set, with the same tuning budget for every model.
4. Several data seeds as well as model seeds.
5. Only then change the circuit: for example, act on Fourier modes instead of pooled averages.

## What a paper would need
- A literature review. "PHQFNO" is already used by Marcandelli et al.,
  [arXiv:2507.08746](https://arxiv.org/abs/2507.08746), for a different design that partitions the
  Fourier operator between classical and quantum parts. Do not present this model as that method.
- At least two or three PDEs including nonlinear ones, strong classical baselines, tuned fairly.
- Either a repeatable gain over matched controls, or a well-tested negative result with a clear
  explanation of why. The present results alone are a good course or portfolio study, not yet a paper.
