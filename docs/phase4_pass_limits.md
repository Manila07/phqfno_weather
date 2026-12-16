# Phase 4 pass limits (written before training)

The FNO counts as a working baseline only if, for every seed:
1. its test relative L2 error (one step, all channels) is lower than BOTH "no change" and the linear-wave solution;
2. validation error is within 1.5 times the training error (no severe overfitting);
3. all unit tests pass, and a reloaded checkpoint gives identical predictions.

Settings are fixed in configs/fno.json. The test set is used only after training; the checkpoint is
chosen on validation error.
