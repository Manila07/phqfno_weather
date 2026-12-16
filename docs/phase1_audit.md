# Phase 1: Repository audit and research design

Repository: `Manila07/phqfno_weather`, branch `main`, commit `1edccf4` (9 Dec 2026).
No repository files were changed during Phase 1. (Later: the solver uses the Rusanov flux, not HLL.) Qiskit tests were run in a separate throwaway environment.

## 1. Short summary

The current code is a working, controlled study of advection-diffusion and Burgers. It has no
shallow-water solver and does not use Qiskit. The training and statistics ideas can be reused. The
data, the quantum layer and the project layout need to be replaced.

## 2. What is in the repository

| File | What it does | Decision |
|---|---|---|
| `data.py` | 2D advection-diffusion data (scalar field) | Replace; keep in legacy |
| `burgers.py` | 1D Burgers data, 1D FNO, training | Legacy only |
| `models.py` | 2D FNO, hand-written PyTorch circuit, controls | Reuse spectral layer and FNO body; replace circuit and branch |
| `experiment.py` | Paired-seed training and shift tests | Reuse the pairing idea; add validation and configs |
| `analyze.py` | Confidence intervals, paired tests, Holm correction | Reuse the statistics; restructure into functions |
| `benchmark.py` | Time and memory | Reuse |
| `make_figures.py` | Sample predictions | Rewrite |
| `test_*.py` | Solver and circuit checks | Same approach, with `pytest` |
| `results*/`, `figures/` | Old results | Legacy only; never mixed with new results |

### Problems found
1. **`make_figures.py` fails on a fresh clone.** It needs `.pth` checkpoints, which Git ignores, and
   `experiment.py` skips finished runs, so they are not recreated. I confirmed this by running it.
2. No validation set, saved datasets, metadata or configuration files.
3. Dependency versions are not pinned, and Qiskit is not listed or used.
4. The "quantum" layer is real state-vector mathematics, but written by hand in PyTorch. It does not
   meet your requirement of Qiskit circuit objects on a simulator.
5. `analyze.py` hard-codes parameter counts and runs everything at import time.
6. The history now starts at an "Initial commit" from 8 Dec. Your earlier notebooks are not in it.

Your three tests pass on the current code.

### What the old results teach us
The pooled-average branch added nothing measurable over plain FNO, with a quantum or classical core.
Repeating that design in Qiskit would probably repeat that result. This is why Section 5 changes
where the branch looks.

## 3. The physics, from the beginning

Think of a shallow tray of water. Push up a bump and let go: waves travel outwards. When waves are
much longer than the water is deep, we can ignore vertical structure and track three numbers at each
point: depth `h` and horizontal velocities `u`, `v`.

```
h_t  + (hu)_x               + (hv)_y               = 0     water is not created or lost
(hu)_t + (hu^2 + g h^2/2)_x + (huv)_y              = 0     x-momentum
(hv)_t + (huv)_x            + (hv^2 + g h^2/2)_y   = 0     y-momentum
```

**Proposed first scenario (all simulated, not weather observations):**

| Choice | Value | Reason |
|---|---|---|
| Source terms | Zero: flat bottom, no rotation, friction or viscosity | Mass and momentum are then exactly conserved, which we can test |
| Boundaries | Periodic square `[0,1)^2` | Matches the Fourier transform |
| Units | Non-dimensional, `g = 1`, mean depth 1 | Wave speed is about 1 |
| Initial depth | 1 + one to three smooth bumps, height 0.05-0.2 | Depth stays far from zero |
| Initial velocity | Small random smooth field, size up to 0.1 | The model must use `u` and `v` |

**Solver:** finite volume, second-order MUSCL reconstruction, HLL flux, two-stage SSP Runge-Kutta,
CFL 0.4, double precision. Solve on 128x128 and average to 64x64.

**Limits:** it smears sharp fronts, and it has no treatment for dry areas. Depth is checked at every step.

**Validation before any training** (pass limits to be written down first):
1. Still water stays still.
2. Total mass and momentum stay constant to rounding error.
3. A 1D dam break matches the exact (Stoker) solution and improves as the grid is refined.
4. Small waves match the linear wave solution.
5. Swapping x and y swaps `u` and `v`.

## 4. Data and learning task

- Input `(batch, 3, 64, 64)`: channels `h-1`, `u`, `v` at time `t`. Output: the same at `t + 0.1`.
- Long horizons: feed predictions back in, up to `t = 0.5`.
- 200 training, 40 validation and 100 test trajectories (5 steps each), split by trajectory.
- Saved as `.npz` with a `.json` record of grid, time step, parameters, boundaries and seeds.
- Errors are measured on `h-1`, not `h`. Otherwise the constant depth of 1 makes errors look tiny.
- Two no-learning baselines: "no change" and the **linearised wave solution**. If FNO cannot beat the
  second, the task is too easy to be interesting, and we raise the wave height.

## 5. Model design

**FNO baseline:** 1x1 lift to 20 channels, 4 Fourier layers (FFT, keep 12 modes, learned complex
weights, inverse FFT, plus a 1x1 convolution, GELU), then a 1x1 head to 3 channels.

**Quantum branch (proposed):**
1. After the last Fourier layer, a 1x1 convolution makes one summary field.
2. Take the strengths of its 4 lowest non-constant Fourier modes: 4 numbers.
3. Scale them to angles and run the circuit.
4. A linear layer turns 4 outputs into 20 gains.
5. `features = features + gain x low-frequency part of features`.

This gives the circuit information about large wave patterns, not just averages. Shifting the input
still shifts the output. It is a **hypothesis**; there is no evidence yet that it will help.

**Circuit:** 4 qubits (one per input; cheap to simulate). Two layers of: `RY(x)` encoding (repeated in
each layer), trainable `RZ` then `RY` on each qubit, ring of `CNOT`. 16 trainable angles. Readout:
the expectation of `Z` on each qubit, a number from -1 to 1.

The gate order matters. With `RY` then `RZ`, my test found **4 of the 16 weights never receive any
gradient**. With `RZ` then `RY`, all 16 do.

| Model | Branch core | Trainable core weights |
|---|---|---|
| A. FNO | none | 0 |
| B. FNO + MLP | 4 -> 8 -> 4 network | 76 |
| C. FNO + quantum | Qiskit circuit | 16 |
| D. FNO + quantum, no CNOT | same circuit, no entanglement | 16 |
| E. FNO + matched classical | `tanh(W x)`, 4x4 `W` | 16 |

B to E share the same input and output layers.

## 6. Qiskit compatibility and gradients (tested)

Tested on Linux, Python 3.13, 2 CPU cores: `qiskit 2.6.3`, `qiskit-aer 0.18.4`,
`qiskit-machine-learning 0.9.1`, `torch 2.15.0`. `qiskit-aer` needs Python 3.11 or newer.
Not yet tested on Windows.

A "parameter-shift" gradient runs the circuit twice per gate angle, shifted by +90 and -90 degrees.

| Route | Time for a batch of 20 with gradients |
|---|---|
| `EstimatorQNN` + `TorchConnector`, default estimator | 4.2 s |
| The same with the Aer estimator | 8.1 s |
| Own `torch.autograd.Function`, all shifted circuits in one Aer batch | 0.19 s |

**Proposal:** use the third route for training, with `TorchConnector` kept as a unit-test reference.
It runs real Qiskit circuit objects on `AerSimulator` (state-vector, exact expectations, no shot
noise). In the prototype it matched Qiskit's `Statevector` to 4e-16 and finite differences to 6e-11.

A trap to remember: `EstimatorQNN` needs `input_gradients=True`. Without it, no gradient reaches the
layers before the circuit, and no error is raised.

## 7. Experiment rules

- Same data, optimiser, schedule, epochs and batch order for all models; 10 paired seeds.
- Settings chosen on validation data with the same budget for each model; test data used once.
- "The circuit helps" only if C beats A, D and E with corrected p < 0.05 **and** 5% less error.
- Report relative L2, MSE and RMSE per variable, error against horizon, new initial conditions,
  different wave heights and `g`, parameter counts, time and memory.
- Rough estimate, to be re-measured: 3-5 hours for all 50 runs on a laptop CPU.

## 8. Migration plan

1. Preserve the old work (safe to do now; changes no files):
   ```
   git tag v1-advection-burgers
   git branch legacy-v1
   git push origin v1-advection-burgers legacy-v1
   ```
2. Work on a new branch `swe`; move old files into `legacy/` there.
3. New layout:
   ```
   configs/   swe/{solver,data,models,quantum,train,evaluate}.py
   scripts/   tests/   results_swe/   paper/   legacy/
   ```
4. Merge into `main` only after the phases are validated.

## 9. Related work (starting list, not a full review)

| Work | What it does | Note for us |
|---|---|---|
| [Jain et al., 2306.15415](https://arxiv.org/abs/2306.15415) | Quantum circuits for FNO layers; Burgers, Darcy, Navier-Stokes; simulation only | Quantum FNO is not a new idea |
| [Marcandelli et al., 2507.08746](https://arxiv.org/abs/2507.08746) | PHQFNO: splits the Fourier operator between classical and quantum parts | Do not reuse the name |
| [Papierz et al., 2604.04828](https://arxiv.org/abs/2604.04828) | Quantum mixer inside FNO for laser processing; includes a matched classical control; mixed results | Closest in method to our controls |
| [PDEBench, 2210.07182](https://arxiv.org/abs/2210.07182) | Public benchmark with a 2D radial dam-break shallow-water set | External test later; its boundaries differ from ours |

My brief search did not turn up a quantum-FNO study on shallow water. That does **not** show that none
exists; a proper literature review is needed before claiming novelty.

## 10. Decisions for you

1. Physical setup in Section 3.
2. Low-Fourier-mode branch (Section 5), rather than the old pooled average.
3. Fast Aer gradient route (Section 6).
4. Migration plan (Section 8).

After approval, Phase 2 is the shallow-water solver and its five validation tests.
