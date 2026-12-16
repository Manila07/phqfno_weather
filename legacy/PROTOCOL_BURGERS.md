# Burgers analysis plan (written before the 10-seed runs)

Seen beforehand: one 10-epoch timing run of the quantum model (seed 99), not used in the results.

Same plan as PROTOCOL.md: 10 paired seeds, primary metric in-distribution relative L2, primary comparisons
quantum vs FNO, vs matched classical, vs quantum without CNOTs, Holm correction, and "helps" only if all
three have Holm p < 0.05 and at least 5% error reduction. Settings are fixed in advance
(width 32, 16 modes, 4 layers, 60 epochs) with no tuning. Shift tests are exploratory.
