# Phase 2 pass limits (written before the first solver test run)

| Check | Pass limit |
|---|---|
| Still water stays still | change < 1e-13 |
| Total mass and momentum, periodic box | relative drift < 1e-12 |
| Depth stays positive and finite, including a deep depression (min depth 0.1) | min h > 0 |
| Total energy | never rises by more than 1e-8 (relative) between snapshots |
| 1D dam break vs exact Stoker solution | error falls at every refinement; order > 0.7; L1 error at 400 cells < 0.5% |
| Smooth 2D flow, grid convergence | observed order > 1.6 |
| Small wave vs linear theory | relative error < 3% on a 64x64 grid |
| Swapping x and y | difference < 1e-12 |
