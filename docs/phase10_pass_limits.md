# Phase 10 pass limits and protocol (written before the hard dataset was generated or any Phase 10 model was trained)

## Why
Phase 7 gave "no measurable difference" on an easy problem where the FNO error (0.55-0.8%) was already close to the
solver's label error (0.1-0.54%). That experiment could not detect a benefit even if one existed. Phase 10 asks the same
question on a problem with more headroom, with training that is closer to converged and more seeds. Nothing is tuned on test data.

## Hard dataset ("swe_hard", `configs/data_hard.json`)
Same solver, grid, times and splits (200/40/100), different initial-condition ranges: 2-5 bumps, height 0.2-0.5, width 0.04-0.09,
initial speed up to 0.4 (Froude number up to about 0.3), so that wave steepening and shocks form within t = 0.5. Seeds are disjoint from the easy data.

| Check | Pass limit |
|---|---|
| All values finite, depth positive | every snapshot; min depth > 0.3 |
| Mass and momentum drift (saved float32) | < 1e-6 relative |
| No seed shared between splits (nor with the easy dataset) | zero overlap |
| Regenerating a sample from its seed | identical |
| Label error (128 solver vs 256 solver, height change on the 64 grid) | mean relative L2 < 5% at every time |
| Headroom: pilot FNO one-step test error (seed not used in the main run) | at least 3 times the label error at t = 0.1 |
| Steepening (informational, no limit): max gradient of h at t = 0.5 relative to t = 0, compared with the easy set | reported |

If the headroom check fails, the hard set is reported as not harder in the relevant sense, and the study says so.

## Pilot (validation data only; seeds 100-102, which are NOT used in the main run)
- Convergence: train the FNO for 30, 60 and 100 epochs (one seed each, validation error only). The main epoch count is the smallest
  that improves on the previous length by less than 5% of validation error, capped at 60 for compute reasons.
- Circuit learning rate: the circuit weights had gradients about 100 times smaller than the backbone. Pilot a multiplier m on the learning rate
  of the *core* weights (m = 1, 10, 100) for the quantum model AND the matched classical model, 3 pilot seeds, validation error only.
  The main run uses one m for both, chosen as the value with the lowest mean validation error of the quantum model; ties (within 1%) go to the smaller m.
  Both models get the same m so the comparison stays fair. The pilot results are reported in full, not only the chosen value.

## Main experiment
- Models: FNO, FNO+matched classical, FNO+quantum (Qiskit), FNO+quantum without CNOT, and FNO+MLP if the compute budget allows (secondary).
- Seeds 0-7 (8) if the budget allows; the number is fixed before running and is not changed after seeing results.
- Everything else as in `docs/phase7_protocol.md`: paired by seed, 95% t intervals, Holm correction over the three primary comparisons
  (quantum vs FNO, vs matched, vs no-CNOT), same outcome rules with the +-5% margin.
- Generalisation sets (exploratory): bigger waves, faster flow, narrower bumps, more bumps, resolution 32 and 128, each relative to the hard training range.
- Training and inference cost measured as in Phase 7.

## Reporting
All pilot and main results are reported, including the easy-data Phase 7 result, with the same rules. The easy and hard results are not mixed.

## Decisions taken after the pilot (recorded before the main run started)
- **Headroom check: passed.** FNO one-step test error after 30 epochs (pilot seed 100) was 1.73%, 5.1 times the label error of 0.34% at t = 0.1.
- **Epochs = 60.** Validation error of the FNO: 1.85% (30 epochs), 1.47% (60), 1.27% (100). Neither step improved by less than 5%, so the rule gives the cap of 60 (compute). Training is therefore still not fully converged; this is stated as a limitation.
- **Core learning-rate multiplier = 1.** Mean pilot validation error of the quantum model (2 seeds): m=1: 0.01892, m=10: 0.01881, m=100: 0.01881; m=1 is within 1% of the best, so the tie rule picks the smaller value. Matched classical: 0.01899, 0.01887, 0.01889. The slow circuit gradient is therefore not the bottleneck in this pilot.
- **Models and seeds:** FNO, FNO+matched, FNO+quantum, FNO+quantum without CNOT; the MLP model is dropped for compute (it was secondary and equal to the others in Phase 7). Seeds 0-7. Estimated cost about 5 hours on 2 cores.

## Notes added after the data check
- Measured maximum Froude number of the hard training data is 0.53 (the planning estimate above said about 0.3). Reported as measured.
- The first outcome of the pilot for the circuit learning rate was evaluated mechanically as written above.
