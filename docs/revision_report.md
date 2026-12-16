# Manuscript revision report (Stages 1-5)

## Stage 1 - code and results audit
- `scripts/13_audit_statistics.py` recomputes every paired statistic (own t-test, own Holm correction, win counts, outcome rule) for Experiments A and B: 56 checks, 0 problems; numbers also found in `paper/paper.tex`.
- Dataset numbers quoted in the paper match `results_swe/phase3/dataset_report.json` and `phase10/dataset_report.json`.
- Retraining `fno_0` and `quantum_0` (Experiment A) from scratch gave bit-identical results. **Not done:** re-running Experiment B runs or all runs.
- Found and fixed: `docs/REPRODUCE.md` showed a 3-tuple from `load_checkpoint`; it returns `(model, ck)`.
- Full test suite: 66 passed.

## Stage 2 - strengthening (protocol: `docs/stage2_protocol.md`, written first)
- Physical validation (32 models): mass/energy errors ~1e-4 and equal across models; depth positive; shift-equivariance limit met (max 2.3e-7 vs 1e-4); x-y swap error ~1.4% for all (measured, no limit).
- Noise (inference only, seeds 0-3): noiseless re-evaluation reproduces stored errors exactly; shots and depolarising noise change error by <=0.12% except 100 shots and p=1e-2 (largest single change 1.0%). Not noise-aware training; not hardware.

## Stage 3 - manuscript
Added sections for both tests, availability statement with versions, chronology, updated limitations/future work.

## Stage 4 - IEEE compliance (venue unknown)
- Checked: IEEEtran two-column, US Letter, fonts all embedded, bibliography builds, no undefined references, analysis figures now 300 dpi.
- **Open:** venue/template not specified; 13 pages (conferences typically 6-8: a condensed version is needed once the venue is known); author names/affiliations are placeholders; repository URL to be inserted; figures architecture/circuit/dam_break/samples/prediction are still 110-150 dpi (their generating scripts need data or models and were not rerun); Stoker reference unverified.

## Stage 5 - reviewer-style check, remaining weaknesses
- The null result is for one small circuit as a 4-number branch; claims are limited accordingly.
- Training is unconverged (60 epochs); one dataset family; periodic flat-bottom flows only; no real data.
- Noise results cover 4 seeds and depend on the branch's small influence.
- Experiment B was added after A (stated in the paper).
