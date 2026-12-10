# Shortcut Learning in Drug Interaction Benchmarks

An empirical study of **benchmark validity** and **selective prediction** for
drug–drug interaction (DDI) and compound–protein interaction (CPI) models, and
of whether an LLM judge panel holds information that justifies overriding a
trained classifier.

All numbers below are produced by scripts in `experiments/` and verified by
`experiments/exp07_provenance_audit.py` (24/24 checks pass). Results that
contradicted our hypotheses are reported as such.

**Status: interim.** Every result here is single-seed. Two of the five judge
arms in §5.1 are invalid (token-budget defect, found 1 Dec), and the project's
original hypothesis was falsified in §5.3. Write-up:
`paper/working_notes_ddi.pdf`.

### Summary of results

1. A chemistry-free `degree_only` control reaches **AUROC 0.894** on the fully
   inductive split under uniform negative sampling, against 0.720 for the model
   that sees the molecules (§2).
2. No negative sampler removes this. The top-25 drugs form a 100%-complete
   clique, so the dense core contains no non-edges to sample (§3).
3. The same effect appears on the Human CPI benchmark: a model never shown the
   protein reaches 0.972 against 0.984 for the full model (§4).
4. Judge accuracy falls to within 0.003 of chance when drug identity is
   withheld, in three of five models. A pseudonymised control rules out the
   missing prompt field as the cause. One model does not show the effect (§5.1).
5. Judge self-confidence is indistinguishable from random as a deferral gate
   (AURC 0.401; random null 0.387, 95% range [0.332, 0.444]), while the
   classifier's own confidence is better than random (0.258) (§5.4).

Each of these is a control rather than a model result, so a stronger base model
does not change them.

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

A duplicate-row control (`*_dedup` rows in `exp06`) removes repeated
(compound, protein) rows and any test pair also present in train. It removes **0
test rows from the random split** and 7 from the cold split, and leaves the
ligand-only AUROC at 0.972 / 0.796. The ablation is therefore not an artefact of
the 731 duplicates.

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

#### Panel replication across five models (3,600 calls)

The same 300 pairs, three conditions, five models from four families:

| Model | `named` | `blinded` | `pseudonymised` | unparseable (n/b/p) |
|---|---|---|---|---|
| gpt-5.2 | **0.667** | 0.497 | 0.500 | 0 / 0 / 0 |
| gemma4:26b | **0.610** | 0.500 | 0.503 | 0 / 0 / 0 |
| qwen3-coder-next | **0.613** | 0.500 | 0.500 | 0 / 0 / 0 |
| claude-sonnet-5-5 | 0.696 | 0.727 | 0.754 | 1 / 51 / 56 |
| claude-haiku-5-5 | 0.685 | 0.694 | 0.667 | 116 / 228 / 231 |

**The effect replicates in three of five models**, and in those three the
blinded accuracy is within 0.003 of chance while `pseudonymised` tracks
`blinded` — the same signature as gpt-5.2, now across three independent
families with zero parse loss.

**Both Claude rows are invalid.** They ran with the Anthropic backend at
`max_tokens=400` (fixed in `463d541`, now 1024). Models that narrate before
emitting JSON hit the cap mid-object, so the response truncated to unclosed JSON
or returned empty, and `parse_verdict` scored it as a refusal. The loss is
condition-dependent: haiku lost 228/300 blinded against 116/300 named. The
surviving rows are therefore not a random subset of the arm, and the bias runs
towards a larger named-blinded gap. The haiku arm is unusable; the sonnet arm is
weak. Both need re-running.

`claude-sonnet-5-5` scores higher blinded (0.727) than named (0.696). If that
holds after a clean re-run, the claim weakens from "judges rely on name recall"
to "some judges do".

The same failure was found and fixed earlier for the local ollama reasoning
models (`"think": False`, to stop reasoning tokens consuming the budget). It was
missed on the Anthropic path until a cache audit on 1 Dec.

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

### 5.3 The dependence hypothesis (`exp04`, run) — **falsified**

Ensembling assumes conditionally independent errors. We hypothesised that both
arms are driven by a common latent variable `Z` = *how well documented the pair
is*: the classifier accessing `Z` through degree, the judge through name
recognition. The prediction was that judge correctness should **stop** predicting
ML correctness once degree is conditioned on. Logistic models of `ml_correct`
(n = 300, `named`, `balanced_prior`, `cold_one`, degree-matched negatives):

| Model | AIC | p(`judge_correct`) | p(`log_degree`) |
|---|---|---|---|
| `~ judge_correct` | **391.49** | 0.0004 | — |
| `~ log_degree` | 403.46 | — | 0.354 |
| `~ judge_correct + log_degree` | 392.59 | 0.0004 | 0.349 |
| `~ judge_correct * log_degree` | 391.05 | 0.026 | 0.336 |

**The judge term is unchanged by adding degree** (p = 0.0004 both with and
without). Degree alone is a *worse* predictor of ML correctness (AIC 403.5) than
judge correctness alone (AIC 391.5), and degree is not significant in any model.

The hypothesis is false as stated. The judge carries information about where the
classifier errs that degree does not explain. §2–§4 do not depend on it and are
unaffected. The coupling channel is unidentified; candidates are case
difficulty, structural similarity to training pairs, and interaction-type
frequency.

#### Overriding is a wash, not a win

| System | Accuracy [95% CI] | MCC | AUROC |
|---|---|---|---|
| ML (ECFP4 + GBM) | 0.613 [0.557, 0.663] | 0.232 | 0.696 |
| Judge (gpt-5.2, `named`) | **0.667** [0.617, 0.720] | 0.352 | 0.667 |

Paired accounting of the judge's departures from the ML prediction:

| Quantity | Value |
|---|---|
| Overrides | 110 / 300 (36.7%) |
| Beneficial (ML wrong → judge right) | 63 |
| Harmful (ML right → judge wrong) | 47 |
| Net | **+16** |
| Precision of override | 0.573 |
| **McNemar p** | **0.153** |

The judge is more accurate overall, but the gain is not significant and only
57.3% of its overrides help. The headline gap (0.613 → 0.667) is the net of 63
repaired and 47 newly broken cases; reporting the difference of two accuracies
would give "+5.4 points" and show neither.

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

**Result** (AURC lower is better; ML ECE = 0.069):

| Gate | AURC | risk@50% | risk@70% | risk@90% | vs. random |
|---|---|---|---|---|---|
| **`ml_confidence`** | **0.258** | 0.253 | 0.338 | 0.374 | **P(random ≤ gate) = 0.000** |
| `random` | 0.371 | 0.347 | 0.367 | 0.389 | — |
| `judge_agreement` | 0.394 | 0.400 | 0.390 | 0.396 | *invalid, see below* |
| `judge_confidence` | 0.401 | 0.393 | 0.405 | 0.393 | P(random ≤ gate) = 0.73 |

A gate must be tested against **random ordering**, not merely against other
gates. Against a 5,000-draw random-ordering null (mean AURC 0.387, 95% range
[0.332, 0.444]): `ml_confidence` is significantly better; `judge_confidence` is
**indistinguishable from random**, since 0.401 sits inside that interval.

> **Correction.** An earlier draft of this claimed judge confidence was *worse*
> than random. It is not, and the stronger claim is withdrawn. The defensible
> statement is that it carries **no usable selective signal**.

The judge is the more accurate predictor and the worse uncertainty estimator.
These are separable capabilities, and a hybrid system that defers on agent
confidence performs worse than one reading the classifier's own score.

> **Invalid row — do not cite.** `judge_agreement` is meaningless at
> `n_judges = 1`: the panel vote is always 0 or 1, so disagreement is identically
> zero and the gate is a constant. Its AURC reflects an arbitrary tie-ordering,
> which is why it lands near `random`. The row becomes interpretable only once
> the multi-model panel is valid — i.e. after the Claude re-run in §5.1.

---

## 6. Status

| Experiment | Question | Status | Main qualification |
|---|---|---|---|
| `exp01` | degree leakage, 3 samplers × 3 regimes | complete | one seed |
| `exp05` | graph saturation | complete | none; a count over the graph, no model or seed involved |
| `exp06` | single-entity ablation on CPI | complete | one seed |
| `exp02` | identity ablation, 5 models × 3 conditions | complete; 2 of 5 arms invalid | Claude arms unusable (§5.1) |
| `exp04` | conditional independence, override, deferral | complete | n = 300, one seed, one judge |
| `exp07` | provenance audit | 24/24 pass | checks reported numbers against raw files; does not check reasoning |

`stratum_matched` appears in §3 at 0.637 but was validated separately. The
committed `exp01` grid holds 18 rows over three samplers and does not include it.

**Known gaps**

1. **Two judge arms invalid** (§5.1), leaving one usable frontier judge.
   Cross-provider error correlation (§5.3) is untested, `judge_agreement` is
   uninterpretable, and the sonnet result is unresolved.
2. **All results are seed 0.** Target is ≥ 5 seeds before citation.
3. **BioSNAP downloaded, not run.** The degree result rests on one graph.
4. **Literature metadata unverified** (§8, `paper/notes/07` §B).

---

## 7. Reproduction

```bash
python3.12 -m venv venv && ./venv/bin/pip install -r requirements.txt
printf 'OPENAI_API_KEY=...\nANTHROPIC_API_KEY=...\n' > .env     # gitignored

# No API key needed for these three. exp06 also needs data/DTI/human/, which is
# not committed (see "Data" below).
./venv/bin/python -I experiments/exp01_negative_sampling.py   # ~15 min
./venv/bin/python -I experiments/exp05_saturation.py          # ~1 min
./venv/bin/python -I experiments/exp06_human_ligand_only.py   # ~2 min

# Judge experiments (billable; every call is cached, so a re-run is free)
./venv/bin/python -I experiments/exp02_blinded_judges.py --pilot          # n=40 smoke test
./venv/bin/python -I experiments/exp02_blinded_judges.py \
    --n 300 --prompts balanced_prior --out _panel                         # 3,600 calls, §5.1
./venv/bin/python -I experiments/exp04_shared_confound.py \
    --condition named --prompt balanced_prior                             # §5.3–5.4

./venv/bin/python -I experiments/exp07_provenance_audit.py    # verify all claims
./venv/bin/python -I experiments/make_report.py               # -> paper/working_notes_ddi.pdf
```

### Data

| Path | In git | Used by |
|---|---|---|
| `data/DDI/drugbank_positive_pairs.csv`, `drugbank_drugs.csv` | yes | exp01, 02, 04, 05, 07 (`load_drugbank_positives()` falls back to TDC if absent) |
| `data/DDI/name_cache.json` | yes | exp02 (PubChem name resolution) |
| `data/DDI/chchminer/` | no (gitignored) | exp07 contamination check, skipped if absent |
| `data/DTI/human/` | no (gitignored) | exp06, and the Human checks in exp07 (skipped if absent). Source: DrugBAN splits of Liu et al. 2015 |
| `data/DTI/DAVIS/`, `davis_*.csv`, `data/*.tab` | no | nothing; unused downloads |

The DrugBank-derived CSVs are redistributed here. Confirm that DrugBank's
licence permits this before making the repository public or citing it as the
data source.

`exp07` re-derives the headline numbers from the raw data files and exits
non-zero on any mismatch. It currently reports **24/24**.

**Controls:** seeds fixed and passed explicitly; `dataset_fingerprint()` hashes
the exact rows; `pseudonym()` uses hashlib rather than Python's per-process
randomised `hash()`; every LLM call is cached by SHA-256 of
(model, system prompt, user prompt) and logged verbatim to JSONL. API errors are
**never** cached — doing so once turned a transient outage into a permanently
missing experimental arm.

**Reporting rules:** accuracy and MCC carry a bootstrap CI (`bootstrap_ci`);
AUROC and AUPRC carry one from `bootstrap_score_ci`, which resamples scores.
**The committed `exp01` and `exp06` result files predate those intervals and
predate the multi-seed runner**, so every AUROC quoted in §2–§4 is still a
single-seed point estimate until both are re-run. Positive rate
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
- **Committed `exp01` results predate `stratum_matched`, the AUROC intervals
  and the multi-seed runner.** `exp01` now defaults to five seeds over four
  samplers; `results/exp01_negative_sampling.json` holds 18 rows from one seed
  over three. Re-running replaces `table1` with seed means and sds.
- **Judge sampling is not uniform across providers.** The ollama backend pins
  temperature 0; the committed OpenAI and Anthropic arms used each provider's
  default temperature, one draw per prompt. `exp02 --temperature 0` pins all
  backends, at the cost of re-calling the hosted models — the temperature is
  part of the cache key, so draws taken under different sampling are never
  mixed within an arm.
- **Name resolution is a selection effect.** `exp02` only uses drugs PubChem
  resolves to a name, which skews towards well-documented drugs.
- **Single seed** for the reported grid; repeat across ≥5 seeds before
  publication.
- **The judge panel is effectively single-model.** §5.3–5.4 rest on one judge
  (gpt-5.2) over n = 300. With the two Claude arms void (§5.1), nothing here
  constrains cross-provider error correlation, and `judge_agreement` is a
  constant rather than a measurement.
- **"Indistinguishable from random" is not "equivalent to random."** The
  judge-confidence gate is under-powered at n = 300; a larger sample could
  separate the two in either direction.
- **Affected judge arms are re-run, not repaired** (§5.1). Dropping the
  unparseable rows would not recover an unbiased estimate, because the parse
  loss was condition-dependent.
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
results/        raw JSON/CSV, 3,828 verbatim LLM responses, JSONL call log
paper/notes/    written findings, including contradicted predictions
paper/tables/   Markdown tables ready for a manuscript
paper/working_notes_ddi.pdf   5-page interim write-up of everything above
```

`paper/working_notes_ddi.pdf` is the write-up;
`paper/notes/08_finding_override_and_deferral.md` covers the falsified
hypothesis; `experiments/exp07_provenance_audit.py` checks the numbers.

The response cache is committed so the §5.1 parse loss can be recounted: the
empty and truncated bodies are in `results/judge_cache/`.
