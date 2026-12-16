# Phase 3 pass limits (written before generating data)

| Check | Pass limit |
|---|---|
| All values finite, depth positive | every snapshot |
| Mass and momentum drift per trajectory (saved float32 data) | < 1e-6 relative |
| No seed or initial state shared between splits | zero overlap |
| Regenerating a sample from its seed | identical |
| Numerical error of the labels (128 solver vs 256 solver, on the 64 grid, height change) | mean relative L2 < 3% |
