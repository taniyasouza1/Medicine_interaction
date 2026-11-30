# Finding 2 — The degree confound in DrugBank DDI is structural, not a sampling artifact

**This is the strongest methodological result so far, and it is a negative one:
you cannot build a degree-balanced binary DDI benchmark from an interaction
registry. Three sampler designs failed, for three different proximate reasons
and one shared ultimate reason.**

---

## The saturation measurement

Among the highest-degree drugs, what fraction of all possible pairs is already
a documented interaction?

| Subset | Documented pairs | Possible pairs | Saturation |
|---|---|---|---|
| top 25 drugs by degree | 300 | 300 | **100.0%** |
| top 50 | 1,208 | 1,225 | 98.6% |
| top 100 | 4,679 | 4,950 | 94.5% |
| top 200 | 16,794 | 19,900 | 84.4% |
| top 400 | 52,279 | 79,800 | 65.5% |
| bottom 100 | 1 | 4,950 | **0.02%** |
| bottom 400 | 103 | 79,800 | 0.1% |

Among the 25 most-documented drugs there is **not one single unobserved pair**.
Not a scarce supply — zero. Among the bottom 100, essentially everything is
unobserved.

The DrugBank DDI graph is a near-complete dense core attached to a near-empty
periphery, and a drug's degree therefore almost determines the probability that
any pair containing it is labelled positive.

## Why this defeats negative sampling in principle

A balanced binary benchmark needs negatives drawn from the same degree region as
the positives. In the dense core that region contains **no negatives to draw**.
Any sampler must therefore take its negatives disproportionately from the
periphery, which makes drug degree predictive of the label by construction.

This is not a bug in a sampler. It is a property of the data, and it bounds what
any sampler can achieve.

## The three failed attempts, and what each taught

| Sampler | Mechanism | Residual degree-only AUROC (cold_both) | Why it failed |
|---|---|---|---|
| `uniform` | endpoints uniform | **0.894** | Ignores degree entirely; hubs are vastly over-represented in positives. |
| `degree_matched` | endpoints drawn ∝ degree | **0.705** | Matches the *marginal* degree distribution; documented interactions are assortative, so the *joint* structure still leaks. |
| `edge_swap` | configuration-model double-edge swaps | **0.661** | Preserves the degree sequence exactly, but its rejection test ("skip if the rewired edge already exists") fires more often for high-degree drugs, so they are rewired less often. Produced only 116,972 of 191,402 requested negatives. |
| `stratum_matched` | matched case-control on the joint (lo-degree, hi-degree) histogram | **0.637** | Correct by construction *if the bins can be filled*. 39 of 132 bins came up short — precisely the high-degree bins, because saturation leaves no candidates there. |

Each fix addressed the previous failure's proximate cause and uncovered the next
one. The sequence terminates at the saturation measurement above, which shows
the limit is not reachable by better sampling.

Full AUROC grid, with the degree-only advantage over chemistry:

| Sampler | Split | chemistry | degree-only | advantage |
|---|---|---|---|---|
| uniform | random | 0.857 | 0.900 | +0.043 |
| uniform | cold_one | 0.794 | 0.892 | +0.098 |
| uniform | cold_both | 0.720 | 0.894 | **+0.174** |
| degree_matched | random | 0.722 | 0.723 | +0.001 |
| degree_matched | cold_one | 0.674 | 0.705 | +0.031 |
| degree_matched | cold_both | 0.619 | 0.705 | +0.086 |
| edge_swap | random | 0.704 | 0.687 | **−0.017** |
| edge_swap | cold_one | 0.658 | 0.677 | +0.019 |
| edge_swap | cold_both | 0.606 | 0.661 | +0.055 |

`edge_swap`/`random` is the only cell in which chemistry beats the chemistry-free
control.

## What this means for the field

1. **A binary DDI benchmark built by sampling negatives from an interaction
   registry inherits this confound, and cannot be cleansed of it.** Published
   cold-start DDI results obtained with uniform sampling are not measuring what
   they appear to measure.

2. **The honest practice is not a better sampler but a mandatory control.**
   Every DDI result should be reported alongside a degree-only (or
   popularity-only) baseline on the identical split. Without it, a reader cannot
   tell chemistry from bookkeeping.

3. **It explains the consensus failure that motivated this project.** The ML
   model tracks degree. The judges track name recognition, which is itself a
   proxy for how often a drug is written about. Both instruments read the same
   dial, so disagreement between them is not independent evidence and consensus
   cannot deliver the error cancellation ensembling assumes.

## Interpretation caveat

Saturation has two possible sources and this measurement does not separate them:

- **Real pharmacology.** Warfarin and strong CYP inhibitors genuinely interact
  with a great many drugs.
- **Ascertainment bias.** Well-studied drugs are tested against each other more
  often, so their interactions are recorded more often.

Both readings support the methodological conclusion — degree is doing the work
that is being attributed to structure — but they differ in what the benchmark
*ought* to look like. Distinguishing them would need a source with documented
non-interactions, and a dataset audit found that **no public DDI source provides
documented drug-drug non-interactions.** ChCh-Miner and DDInter are both
interaction registries; DDInter's `Unknown` severity means "severity could not
be graded", not "no interaction", and must not be mined as negatives.

## Reproduce

```bash
./venv/bin/python -I experiments/exp01_negative_sampling.py   # full grid
./venv/bin/python -I experiments/exp05_saturation.py          # the table above
```
