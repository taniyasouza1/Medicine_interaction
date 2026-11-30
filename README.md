# Shortcut Learning in Drug Interaction Benchmarks

An empirical study of **benchmark validity** and **selective prediction** for
drug–drug interaction (DDI) and compound–protein interaction (CPI) models, and
of whether an LLM judge panel holds information that justifies overriding a
trained classifier.

All numbers below are produced by scripts in `experiments/` and verified by
`experiments/exp07_provenance_audit.py` (13/13 checks pass). Results that
contradicted our hypotheses are reported as such.

---

## 1. Task formulation

DDI prediction is **binary link prediction on an undirected graph**
`G = (V, E)`, where `V` is a set of drugs (|V| = 1,706) and `E` the documented
interactions (|E| = 191,402, from TDC's DrugBank release).

A model learns `f: V × V → [0,1]` estimating `P(y = 1 | u, v)`, where each
example is encoded by an **order-invariant** pair representation. With ECFP4
fingerprints `φ(u) ∈ {0,1}^512`:

```
ψ(u, v) = [ φ(u) + φ(v) ,  φ(u) ⊙ φ(v) ]        ψ(u,v) = ψ(v,u)
```

Sum counts substructures present in either molecule; the Hadamard product marks
those present in both. Plain concatenation `[φ(u) | φ(v)]` is **not** symmetric
and admits spurious order effects.

### Evaluation regimes = degrees of inductiveness

The standard random edge split is **transductive**: both endpoints are seen in
training. Generalisation to new drugs requires node-level holdout.

| Regime | Held out | Setting |
|---|---|---|
| `random` | edges | transductive |
| `cold_one` | one endpoint unseen | semi-inductive |
| `cold_both` | both endpoints unseen | fully inductive |

Cold regimes partition `V` first, then assign edges, so they are smaller than
random splits. Sizes are reported with every result.

---

## 2. The core problem: the label is recoverable from node degree

`E` contains **only positives**. A binary benchmark must synthesise negatives
from the complement `V×V \ E`, and the sampling distribution `q(u,v)` determines
what the benchmark measures.

If `q` does not reproduce the degree statistics of `E`, then the node degree
`d(u) = |{w : (u,w) ∈ E}|` becomes predictive of `y`, and a model can minimise
empirical risk using a feature that encodes **how well-studied a drug is** rather
than its chemistry. This is textbook **shortcut learning** — a Clever Hans
predictor exploiting a spurious correlate of the label.

### The control

We restrict the hypothesis class to functions of degree alone:

```
h(u,v) = g( min(d_u,d_v), max(d_u,d_v), d_u+d_v, d_u·d_v, log terms )
```

`degree_only` sees **no molecular structure whatsoever**. Its AUROC lower-bounds
the fraction of benchmark performance attributable to the shortcut. A valid
benchmark requires `AUROC(degree_only) ≈ 0.5`.

### Result (`exp01`, seed 0, n = 80,000, HistGradientBoosting)

| Negative sampler | Regime | chemistry | **degree_only** | Δ |
|---|---|---|---|---|
| `uniform` | random | 0.857 | **0.900** | +0.043 |
| `uniform` | cold_one | 0.794 | **0.892** | +0.098 |
| `uniform` | cold_both | 0.720 | **0.894** | **+0.174** |
| `degree_matched` | random | 0.722 | 0.723 | +0.001 |
| `degree_matched` | cold_one | 0.674 | **0.705** | +0.031 |
| `degree_matched` | cold_both | 0.619 | **0.705** | +0.086 |
| `edge_swap` | random | **0.704** | 0.687 | −0.017 |
| `edge_swap` | cold_one | 0.658 | **0.677** | +0.019 |
| `edge_swap` | cold_both | 0.606 | **0.661** | +0.055 |

Under uniform sampling the chemistry-free model attains **AUROC 0.894 in the
fully inductive setting** and is nearly invariant across regimes
(0.900 / 0.892 / 0.894) — because degree is equally available whether or not a
node was seen in training. Only one cell (`edge_swap`/`random`) has chemistry
beating the control.

---

## 3. Four negative samplers, and why none of them works

| Sampler | Construction | degree_only AUROC (cold_both) | Failure mode |
|---|---|---|---|
| `uniform` | endpoints ~ Uniform(V) | 0.894 | ignores degree entirely |
| `degree_matched` | endpoints ~ P(u) ∝ d(u), drawn independently | 0.705 | matches the **marginal** degree distribution; `E` is assortative, so the **joint** distribution still differs |
| `edge_swap` | configuration model via degree-preserving double-edge swaps | 0.661 | preserves the degree sequence exactly, but the rejection test (skip if the rewired edge exists) fires more often for high-degree nodes, so they are rewired less; yielded 116,972 of 191,402 requested negatives |
| `stratum_matched` | matched case-control on the joint histogram of (min-degree, max-degree) | 0.637 | correct by construction **if bins can be filled**; 39 of 132 bins were unfillable |

### Why no sampler can succeed: graph saturation (`exp05`)

For the top-`K` nodes by degree, the fraction of possible pairs already in `E`:

| Subset | in `E` | possible | saturation |
|---|---|---|---|
| top 25 | 300 | 300 | **100.0%** |
| top 50 | 1,208 | 1,225 | 98.6% |
| top 100 | 4,679 | 4,950 | 94.5% |
| top 200 | 16,794 | 19,900 | 84.4% |
| bottom 100 | 1 | 4,950 | **0.02%** |

`G` is a near-complete dense core attached to a near-empty periphery. In the
core the complement is **empty**: no sampler `q` can place probability mass
where there are no non-edges. Formally, for high-degree pairs
`P(y = 1 | d_u, d_v) → 1` regardless of `q`, so `I(y ; degree) > 0` is forced by
the data.

**Consequence.** Degree leakage in DrugBank-derived DDI benchmarks is a property
of the graph, not of the sampler. The appropriate response is not a better
sampler but a **mandatory published control**: report `degree_only` on the
identical split alongside every result, so readers can separate chemistry from
bookkeeping.

---

## 4. The artifact generalises: single-entity ablation on CPI (`exp06`)

To test whether this is a DrugBank idiosyncrasy, we apply the analogous ablation
to the **Human** compound–protein benchmark (Liu et al., *Bioinformatics* 2015;
DrugBAN splits, MIT). A CPI model must learn an interaction between *two*
entities, so we withhold one:

| Split | full | **ligand_only** | **protein_only** |
|---|---|---|---|
| random (AUROC) | 0.984 | **0.972** | **0.908** |
| random (AUPRC) | 0.982 | 0.968 | 0.894 |
| cold (AUROC) | 0.830 | **0.798** | 0.627 |

A model **never shown the protein** reaches AUROC 0.972 against 0.984 for the
full model: conditioning on the target is worth 0.012 AUROC. A model **never
shown the compound** reaches 0.908. Both marginal models nearly saturate a
benchmark defined by a joint relation.

Measured cause: **99.24% of rows carry a compound appearing with exactly one
label** (17 of 2,726 compounds appear in both classes), because negatives were
generated by similarity screening — compounds dissimilar to known binders were
*assumed* inactive. These are **in-silico pseudo-negatives under a
converse-similarity assumption**, not experimental non-binders. We also find
731 duplicate (compound, protein) rows (10.9%), typically left in.

Two fields, two mechanisms, one pathology: a relational benchmark decided by a
single-entity feature.

---

## 5. Do LLM judges carry independent information?

### 5.1 Identity ablation (`exp02`)

If a judge's competence comes from memorised associations rather than
pharmacological reasoning, performance should collapse when entity identity is
withheld. Each pair is presented under three conditions:

| Condition | Input |
|---|---|
| `named` | drug names + SMILES |
| `blinded` | SMILES only |
| `pseudonymised` | SMILES + stable surrogate ID ("Compound K-1234") |

`pseudonymised` is the control separating *withheld identity* from *a missing
prompt field*; without it the `named → blinded` contrast is confounded.

**Result** (gpt-5.2, n = 300 balanced pairs from a `cold_one` split, 2,700 calls):

| Condition | Accuracy [95% CI] | MCC | Positive rate |
|---|---|---|---|
| `named` | **0.667** [0.617, 0.720] | 0.352 | 0.340 |
| `blinded` | 0.497 [0.437, 0.553] | −0.014 | 0.063 |
| `pseudonymised` | 0.500 [0.440, 0.557] | 0.000 | 0.000 |

A 17-point gap with non-overlapping intervals, and `pseudonymised` tracks
`blinded`, not `named`. **Withholding identity reduces the judge to chance.**
Note that `named` itself is only 0.667 on a leakage-controlled, semi-inductive
split — far below figures reported on uncontrolled benchmarks.

### 5.2 Prompt sensitivity is a factor, not a hyperparameter (`exp02`, n = 40)

The decision threshold is governed by prompt framing with evidence held fixed:

| Prompt variant | positive rate (`named`) | positive rate (`blinded`) |
|---|---|---|
| `conservative` | 0.125 | 0.000 |
| `neutral` | 0.275 | 0.025 |
| `balanced_prior` | 0.325 | 0.200 |

Accuracy stays within noise across all three. Prompt wording moves *what the
panel asserts*, not *whether it is right*. We therefore report prompt variant as
an experimental factor and never select the variant that maximises a metric.

### 5.3 The dependence hypothesis (`exp04`, implemented)

Ensembling assumes conditionally independent errors. Our evidence suggests both
arms are driven by a common latent variable `Z` = *how well documented the pair
is*: the classifier accesses `Z` through degree, the judge through name
recognition. We test

```
logit P(ml_correct) ~ judge_correct + log d_min + judge_correct · log d_min
```

and ask whether the judge terms retain significance once degree enters. If they
do not, agreement between the arms indicates a **shared shortcut**, not
corroboration — and overriding is unjustified. If they do, the hypothesis is
false, which is equally reportable.

### 5.4 Deferral must be compared at matched coverage

A selective predictor abstains below a confidence threshold `τ`, trading
coverage for risk:

```
coverage(τ) = E[1{c(x) ≥ τ}]      risk(τ) = E[ℓ(f(x), y) | c(x) ≥ τ]
```

Any gate looks accurate if it answers only easy cases. The question is whether
an **agent-derived** gate (panel disagreement, judge confidence) dominates the
classifier's **own** confidence at equal coverage. We report AURC and risk at
50/70/90% coverage against `ml_confidence`, `judge_confidence`,
`judge_agreement`, and a random gate. Self-reported LLM confidence is treated as
an uncalibrated score and checked with ECE, not trusted.

---

## 6. Status

| Experiment | Question | Status |
|---|---|---|
| `exp01` | degree leakage across 4 samplers × 3 regimes | complete |
| `exp05` | graph saturation | complete |
| `exp06` | single-entity ablation on CPI | complete |
| `exp02` | identity ablation + prompt sensitivity | complete for gpt-5.2 |
| `exp04` | conditional independence, override accounting, deferral | implemented, not run |
| `exp07` | provenance audit | 13/13 pass |

**Known gap:** both Anthropic judges returned HTTP 400 for all 1,800 calls (a
workspace usage cap), so the panel is currently **single-model** and says
nothing yet about cross-provider error correlation — which is central to §5.3.
Rerun after the cap resets.

---

## 7. Reproduction

```bash
python3.12 -m venv venv && ./venv/bin/pip install -r requirements.txt
printf 'OPENAI_API_KEY=...\nANTHROPIC_API_KEY=...\n' > .env     # gitignored

./venv/bin/python -I experiments/exp01_negative_sampling.py   # ~15 min
./venv/bin/python -I experiments/exp05_saturation.py          # ~1 min
./venv/bin/python -I experiments/exp06_human_ligand_only.py   # ~2 min
./venv/bin/python -I experiments/exp02_blinded_judges.py --pilot
./venv/bin/python -I experiments/exp07_provenance_audit.py    # verify all claims
./venv/bin/python -I experiments/make_report.py               # build the PDF
```

**Controls:** seeds fixed and passed explicitly; `dataset_fingerprint()` hashes
the exact rows; `pseudonym()` uses hashlib rather than Python's per-process
randomised `hash()`; every LLM call is cached by SHA-256 of
(model, system prompt, user prompt) and logged verbatim to JSONL. API errors are
**never** cached — doing so once turned a transient outage into a permanently
missing experimental arm.

**Reporting rules:** no point estimate without a bootstrap CI; positive rate
reported beside accuracy to expose degenerate predictors (a judge answering "no"
40/40 times scores 0.500 accuracy and MCC 0.000); unparseable judge output
counted as failure, never coerced to a negative.

---

## 8. Limitations

- **Unobserved ≠ negative.** Sampled negatives are pairs with no documented
  interaction, conflating "no interaction" with "never studied". All claims
  concern *documented* status. A dataset audit found **no public DDI source with
  documented non-interactions**; ChCh-Miner and DDInter are interaction
  registries, and DDInter's `Unknown` severity means "could not be graded", not
  "no interaction".
- **Label noise is bounded, not eliminated.** ChCh-Miner contributes 4,901
  interactions absent from our positives, so **0.388%** of uniformly sampled
  negatives are demonstrably false negatives.
- **Single seed** for the reported grid; repeat across ≥5 seeds before
  publication.
- **One model family** (gradient boosting on ECFP4). A GNN may extract more
  chemistry, but cannot lower the `degree_only` or `ligand_only` controls, which
  carry the argument.
- **Saturation has two possible sources** — genuine polypharmacy of hub drugs,
  and ascertainment bias — which this measurement does not separate. Both
  support the methodological conclusion.
- **Literature metadata is unverified by this project.** See
  `paper/notes/07_provenance_audit.md` §B: citations, DDInter counts and OpenDDI
  claims were relayed from web research and must be checked before citation.

## 9. Layout

```
src/ddi/        data.py (4 samplers, 3 split regimes) · features.py (pair
                encoding + ablation controls) · judges.py (panel, conditions,
                prompt variants, cache) · names.py · evaluate.py (CIs, paired
                override accounting with McNemar, risk–coverage, ECE)
experiments/    one runnable script per experiment, plus the provenance audit
results/        raw JSON/CSV, verbatim LLM response cache, JSONL call log
paper/notes/    written findings, including contradicted predictions
paper/tables/   Markdown tables ready for a manuscript
```
