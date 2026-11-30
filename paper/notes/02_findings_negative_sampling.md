# Finding 1 — The DDI benchmark largely measures documentation frequency

Run: `experiments/exp01_negative_sampling.py`, seed 0, 80,000 pairs subsampled,
HistGradientBoosting, 2026-11-30. Raw: `results/exp01_negative_sampling.json`.

## The control

`degree_only` is a classifier given **seven numbers and no chemistry**: the two
drugs' documented-interaction counts and symmetric functions of them (min, max,
sum, product, logs). It cannot see an atom. Whatever AUROC it achieves is the
share of the benchmark explained by *how often each drug is written about*.

## Result

| Sampler | Split | chemistry AUROC | degree-only AUROC | Δ |
|---|---|---|---|---|
| uniform | random | 0.857 | **0.900** | +0.043 |
| uniform | cold_one | 0.794 | **0.892** | +0.098 |
| uniform | cold_both | 0.720 | **0.894** | +0.174 |
| degree_matched | random | 0.722 | 0.723 | +0.001 |
| degree_matched | cold_one | 0.674 | **0.705** | +0.031 |
| degree_matched | cold_both | 0.619 | **0.705** | +0.086 |

## Three claims this supports

**1. Uniform negative sampling inflates DDI benchmarks, and the inflation is
popularity.** Under the sampler most of the literature uses, a chemistry-free
model reaches AUROC 0.894 on the *hardest* split — the cold-start setting that
is supposed to be the difficult one. Its performance barely moves across
regimes (0.900 → 0.892 → 0.894) because drug degree is equally available
whether or not the drug was seen in training. A published cold-start DDI number
obtained with uniform sampling does not demonstrate what it appears to.

**2. Degree-matched sampling is necessary but not sufficient.** It equalises
chemistry and degree on random splits (0.722 vs 0.723) but leaves degree ahead
on cold splits (0.705 vs 0.619). *This contradicted our prior.* The cause:
drawing endpoints independently with probability proportional to degree
reproduces the **marginal** degree distribution but not the **joint** one.
Documented interactions are assortative — well-studied drugs are
disproportionately studied against each other — and that correlation survives
as usable signal. A configuration-model sampler using degree-preserving
double-edge swaps (`sample_negatives_edge_swap`) is the stricter null and is
being measured as the third arm.

**3. Structural generalisation to unseen drugs is weak.** Chemistry AUROC falls
0.722 → 0.674 → 0.619 as drugs become unseen. ECFP4 similarity does not
transfer well to novel compounds, consistent with DDI-Ben (Shen et al.,
Bioinformatics 2025;41(11):btaf569).

## Why this reframes the override question

The preliminary NeuroSAN work asked why a three-judge panel failed to improve on
an ML model. The usual answer from the literature is correlated judge errors
(Kim et al. ICML 2025; Kohli arXiv:2605.29800).

This data suggests a more specific and more interesting mechanism:

> The ML model is substantially tracking **how well-documented each drug is**.
> The smoke test in `paper/notes/03` shows the judges are tracking **whether
> they recognise the drug's name** — which is the same latent variable.
> The two arms are not independent evidence sources that happen to correlate;
> they are **two instruments reading the same dial**.

Consensus between them therefore cannot work the way ensembling is supposed to.
It is not that the judges are noisy — it is that their errors and the model's
errors are driven by a shared confound, documentation frequency. That predicts
something testable: **agreement between ML and judges should be strongest on
high-degree pairs and should carry no extra information about correctness once
degree is conditioned on.** That is a falsifiable claim and it is the core
experiment the paper should run.

## Limitations to state in the manuscript

- A sampled negative is an **unobserved** pair, not a pair shown to be safe.
  Absence of a DrugBank record conflates "no interaction" with "never studied".
  Every claim here is about *documented* interaction status.
- Single seed so far. Repeat across ≥5 seeds before publishing these numbers.
- One model family (gradient boosting on ECFP4). A GNN might extract more
  chemistry; it would not change the degree-only control, which is the point.
- 80,000-pair subsample of 383,616 for tractability.
