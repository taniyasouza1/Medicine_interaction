# When Should AI Agents Override Machine Learning?

Experimental substrate for a study of consensus reliability in drug-drug
interaction (DDI) prediction.

**Status: research in progress.** Numbers in `paper/notes/` are from actual runs
and are reproducible with the commands below. Nothing here is a published
result. Where a prediction of ours was contradicted by the data, the note says
so rather than quietly dropping it.

---

## The question

Not "can LLM agents predict drug interactions" — they can, and several systems
already do this (DrugAgent arXiv:2408.13378; DDIAgents arXiv:2606.31085; CoMed
J Med Chem 2026;69(3):3477-3489).

The question is: **when should an agent panel be permitted to overturn a trained
model's prediction, and is that override trustworthy?**

The selective-prediction literature is the mirror image of this. CAP (ACML 2025)
and learning-to-defer work ask when a model should defer *upward* to a stronger
model or a human. A targeted search found no work asking when a large language
model should be allowed to overrule a smaller, domain-specific, trained model —
a case where a *less* reliable predictor overrules a *more* reliable one on the
strength of knowledge it may merely have memorised.

## Current working hypothesis

Both arms of the hybrid system are keyed to the same latent variable:
**how well-documented a drug is.**

- The ML model tracks it through drug degree (see Finding 1 below).
- The LLM judges track it through drug-name recognition (Finding 2).

If so, they are not independent evidence sources that happen to correlate —
they are two instruments reading the same dial, which explains why consensus
between them fails to add value in the way ensembling is supposed to.

---

## Setup

```bash
python3.12 -m venv venv
./venv/bin/pip install -r requirements.txt
```

Create `.env` (never committed; it is in `.gitignore`):

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

Data downloads automatically via PyTDC on first run and caches under `data/`.

> **Licensing.** TDC redistributes a DrugBank-derived DDI set. DrugBank's own
> terms are CC BY-NC 4.0 for academic use. Confirm redistribution terms before
> releasing any derived dataset, and check organisational publication approval
> before submission.

---

## Experiments

### Experiment 1 — chemistry vs. popularity

```bash
./venv/bin/python -I experiments/exp01_negative_sampling.py
```

3 negative samplers x 3 split regimes x 2 feature sets. Runtime ~10 min.
Outputs `results/exp01_negative_sampling.json` and
`paper/tables/table1_negative_sampling.md`.

The `degree_only` arm is the control: it sees no chemistry at all, only how
many documented interactions each drug has. Its AUROC is the share of the
benchmark explained by documentation frequency rather than pharmacology.

**Finding:** under uniform negative sampling, degree-only reaches AUROC 0.894
on the hardest cold-start split, beating ECFP4 chemistry (0.720) by 17 points.
See `paper/notes/02`.

### Experiment 2 — is judge competence mediated by drug identity?

```bash
./venv/bin/python -I experiments/exp02_blinded_judges.py --pilot   # ~120 calls
./venv/bin/python -I experiments/exp02_blinded_judges.py --n 300   # full grid
```

Each pair is shown to each judge in three conditions:

| Condition | Judge sees |
|---|---|
| `named` | drug names + SMILES |
| `blinded` | SMILES only |
| `pseudonymised` | SMILES + stable fake ID ("Compound K-1234") |

The `pseudonymised` arm is the control that distinguishes *withheld identity*
from *a missing prompt field*. Without it, a drop from `named` to `blinded` is
confounded.

All calls are cached by SHA-256 of (model, prompt) under `results/judge_cache/`,
so reruns are free and the cache is the audit log. Every call is also appended
to `results/logs/judge_calls.jsonl`.

---

## Layout

```
src/ddi/
  data.py       DrugBank loading; 3 negative samplers; 3 split regimes
  features.py   order-invariant ECFP4 pair encoding + degree-only control
  names.py      cached PubChem DrugBank-ID -> drug-name resolver
  judges.py     LLM panel, blinding conditions, response cache
  evaluate.py   bootstrap CIs, paired override accounting, risk-coverage
experiments/    runnable scripts, one per experiment
results/        raw outputs, JSONL call logs, response cache
paper/notes/    written findings, with contradicted predictions kept
paper/tables/   Markdown tables ready to paste into a manuscript
```

## Reproducibility

- Seeds fixed at 0 and passed explicitly; `dataset_fingerprint()` hashes the
  exact rows used.
- `pseudonym()` uses hashlib, not builtin `hash()`, which Python randomises per
  process.
- Package versions pinned in `requirements.txt`. Python 3.12.16.
- Judge responses cached and logged verbatim, including unparseable ones.
  Unparseable output is counted as a failure, never coerced to a negative —
  coercion would silently bias the panel toward "no interaction".

## Known limitations

- Sampled negatives are **unobserved** pairs, not demonstrated non-interactions.
  Absence of a DrugBank record conflates "no interaction" with "never studied".
  All claims are about *documented* interaction status.
- Single seed so far; repeat across >=5 seeds before publishing any number.
- One ML family (gradient boosting on ECFP4). A GNN may extract more chemistry;
  it would not affect the degree-only control, which is the point.
