# Phase 6 pass limits (written before the hybrid code)

| Check | Pass limit |
|---|---|
| Output shapes at 32, 64 and 96 grid points | exact |
| Shift equivariance (periodic shift of input shifts output), quantum and classical branches | max difference < 1e-5 |
| End-to-end gradient w.r.t. the 16 circuit weights equals a finite-difference estimate of the whole network's loss | relative difference < 1e-4 |
| Gradients reach circuit weights, the Fourier-layer weights before the branch, and the branch interface | all nonzero and finite |
| Branch core sizes: quantum 16, no-CNOT 16, matched classical 16, MLP 76 | exact |
| Same seed gives identical backbone and interface starting weights for all five models | exact |
| Checkpoint save and load reproduces predictions (quantum model included) | identical |
| Circuit executions per training batch of 20 | 980 (49 per sample); 20 in evaluation |
