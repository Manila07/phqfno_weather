# Analysis plan (written before the 10-seed runs)

Note: a 3-seed pilot had already been seen. It showed no clear difference between models.

- Primary metric: test relative L2 error, in distribution.
- Seeds: 0-9. Same backbone start and batch order for every model within a seed. Data is fixed.
- Primary comparisons (paired by seed): PHQFNO vs FNO, vs matched classical, vs PHQFNO without CNOTs.
  Secondary: PHQFNO vs FNO+MLP.
- Statistics: mean paired difference, 95% t confidence interval, paired t-test and Wilcoxon,
  Holm correction over the three primary comparisons.
- The circuit is said to help only if it beats ALL three primary comparisons with Holm p < 0.05
  AND by at least 5% relative error reduction.
- Shift tests are exploratory: reported with intervals, no significance claims.
