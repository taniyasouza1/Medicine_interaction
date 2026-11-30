# Finding 3 — The same artifact appears in compound-protein interaction benchmarks

Run: `experiments/exp06_human_ligand_only.py`, seed 0, 2026-11-30.
Raw: `results/exp06_human_ligand_only.json`.

The obvious objection to Finding 2 is that it describes a DrugBank quirk. It
does not. The same class of artifact appears on a different task, a different
dataset, and a different research community.

## Dataset

The "Human" compound-protein interaction benchmark (Liu H, Sun J, Guan J, Zheng
J, Zhou S. *Bioinformatics* 2015;31(12):i221-i229), as distributed with
cold-start splits by DrugBAN (MIT licensed). 6,728 rows, 2,726 compounds, 2,001
proteins, balanced 50/50.

Two properties measured directly from the file:

- **731 duplicate (compound, protein) rows — 10.9% of the dataset.** Labels never
  conflict, so deduplication is safe, but most published numbers on this
  benchmark are computed without it.
- **99.24% of rows carry a compound that appears with exactly one label.** Only
  17 of 2,726 compounds appear in both classes. Compound identity therefore very
  nearly determines the label before the protein is consulted at all.

This follows from how the negatives were made. They are **not** experimentally
verified non-binders: compounds dissimilar to a protein's known binders were
assumed not to bind. The accurate description is *similarity-screened in-silico
pseudo-negatives selected under a converse-similarity assumption*, and the paper
should say so rather than calling them experimental.

## The control

A compound-protein model is supposed to learn which compound binds which
protein. So we withhold one half of the pair:

| Split | full | **ligand_only** | **protein_only** |
|---|---|---|---|
| random — AUROC | 0.984 | **0.972** | **0.908** |
| random — AUPRC | 0.982 | 0.968 | 0.894 |
| random — MCC | 0.873 | 0.823 | 0.668 |
| cold — AUROC | 0.830 | **0.798** | 0.627 |
| cold — AUPRC | 0.749 | 0.710 | 0.490 |
| cold — MCC | 0.531 | 0.489 | 0.156 |

## What this shows

**A model that is never shown the protein reaches AUROC 0.972, against 0.984 for
the full model.** Seeing the protein is worth 0.012 AUROC. The task as posed —
*does this compound bind this protein* — is answerable almost perfectly without
knowing which protein is being asked about.

**A model that is never shown the compound reaches AUROC 0.908.** Both
single-entity controls very nearly saturate the benchmark. Whatever this dataset
measures, it is not pair interaction.

The cold split is harder and the gaps widen (0.830 vs 0.798 vs 0.627), but
ligand-only still captures the great majority of achievable performance.

## Why it matters to the central argument

Findings 2 and 3 are the same phenomenon in two fields:

| | DDI (DrugBank) | CPI (Human) |
|---|---|---|
| Control that should fail | degree-only (no chemistry) | ligand-only (no protein) |
| Control's AUROC | 0.894 | 0.972 |
| Full model's AUROC | 0.720 | 0.984 |
| Root cause | graph saturation: no unobserved pairs exist among high-degree drugs | negatives chosen by dissimilarity, so compound identity encodes the label |

In both cases a benchmark intended to test *relational* prediction is largely
decided by a property of a single entity. This is what makes the consensus
question interesting rather than merely disappointing: when the benchmark itself
is decided by entity identity, both an ML model and an LLM judge will key on
entity identity, and their agreement signals a shared shortcut rather than
corroborating evidence.

## Limitation

Our protein featurisation is deliberately cheap (amino-acid composition plus
length). A richer protein encoder would raise `protein_only` and probably `full`
alike; it cannot lower `ligand_only`, which is the number the argument rests on,
because that model never sees a protein representation at all.
