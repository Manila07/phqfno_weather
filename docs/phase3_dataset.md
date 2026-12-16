# Phase 3: the dataset

## Initial conditions (`swe/initial.py`)
- Depth: 1 plus 1-3 Gaussian bumps (height 0.05-0.2, width 0.06-0.12).
- Velocity: a smooth random large-scale field, largest speed 0-0.1.

## Simulation
Solved on 128x128, averaged (conserved variables) to 64x64, saved at t = 0, 0.1, ..., 0.5.

## Splits and shapes
| Split | Trajectories | Seeds | `fields` shape | One-step pairs |
|---|---|---|---|---|
| train | 200 | 10000-10199 | (200, 6, 3, 64, 64) | 1000 |
| val | 40 | 20000-20039 | (40, 6, 3, 64, 64) | 200 |
| test | 100 | 30000-30099 | (100, 6, 3, 64, 64) | 500 |

Order: (trajectory, time, channel, y, x), channels `h, u, v`, float32, compressed `.npz` (about 89 MB).
Model input and target: `(batch, 3, 64, 64)` at `t` and `t + 0.1`. Splitting is by trajectory, so no
time steps of one simulation appear in two splits.

## Should g or coordinates be inputs?
No, for now. `g` and the time step are constant, so they carry no information. The periodic problem
looks the same everywhere, so coordinates are not needed and would let a model memorise positions.
If `g` or the time step is varied in training later, add it as an input channel.

## Checks (all passed)
- Finite; depth between 0.90 and 1.34; largest Froude number 0.15 (gentle, subcritical flow).
- Mass and momentum drift below 4e-9.
- No shared seeds or initial states between splits; regeneration is identical on the same machine.
- **Accuracy of the targets** (128 solver vs 256 solver, 8 samples, height change):
  0.10% at t=0.1 rising to 0.54% at t=0.5. Model errors near these values are not physically meaningful.

![Samples](../results_swe/phase3/samples.png)
![Parameters](../results_swe/phase3/parameters.png)

## Limits
One narrow family of gentle initial conditions, no shocks of note, one `g`, one resolution, small
size. The data itself is not in Git; rebuild it with `python scripts/02_make_dataset.py`.
