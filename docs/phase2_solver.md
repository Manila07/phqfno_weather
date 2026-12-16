# Phase 2: the shallow-water solver

## The physics
Shallow water means waves much longer than the depth, so we track depth `h` and horizontal
velocity `(u, v)`.

```
h_t    + (hu)_x              + (hv)_y              = 0
(hu)_t + (hu^2 + g h^2/2)_x  + (huv)_y             = 0
(hv)_t + (huv)_x             + (hv^2 + g h^2/2)_y  = 0
```
The first line says water is neither created nor destroyed. The others are Newton's second law:
momentum changes because it is carried by the flow and pushed by pressure (`g h^2/2`).

## Assumptions
Flat bottom; no rotation, friction, viscosity or wind (no source terms). Periodic square `[0,1)^2`.
Non-dimensional units with `g = 1` and background depth 1, so waves travel at speed about 1.
No dry areas. These are idealised simulations, **not weather observations**.

## The method, step by step (`swe/solver.py`)
1. **Finite volume:** store the average of `h, hu, hv` in each cell. A cell changes only by what flows
   through its faces, so totals are conserved automatically.
2. **Reconstruction (MUSCL):** estimate a limited slope of `h, u, v` in each cell to get values at the
   faces. The limiter stops new peaks or negative depths from being invented.
3. **Rusanov flux:** average the fluxes from both sides of a face, minus damping proportional to the
   fastest local wave speed `|velocity| + sqrt(g h)`.
4. **Time stepping:** two-stage strong-stability-preserving Runge-Kutta.
5. **CFL condition:** `dt = 0.45 / max((|u|+c)/dx + (|v|+c)/dy)` with `c = sqrt(gh)`. Information must
   not cross more than part of a cell in one step.
6. **Positivity:** the limited face depths and a combined Courant number below 0.5 keep depth
   positive. The code also stops with an error if depth is ever non-positive. It never clips values.

## Validation
Limits were written first (`phase2_pass_limits.md`). Actual output is in `../results_swe/test_output.txt`.

| Check | Result |
|---|---|
| Still water | no change |
| Mass and momentum drift | 2e-16 |
| Deep depression, minimum depth | stayed positive (0.109 at start) |
| Energy | never rose |
| Dam break vs exact solution | 1.70% (50 cells) to 0.196% (400 cells), order 1.05 |
| Smooth flow convergence | order about 2 (fit 2.36, against a finer numerical reference) |
| Small wave vs linear theory | 0.29% |
| x-y symmetry | exact |

Order near 1 at a shock and near 2 for smooth flow is what this type of scheme should give.

![Evolution](../results_swe/phase2/evolution.png)
![Dam break](../results_swe/phase2/dam_break.png)

## Limits
Sharp fronts are smeared. No dry beds, bottom topography or rotation. Second order at best.
