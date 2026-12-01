# Finding 4 — The shared-confound hypothesis is FALSIFIED; judge confidence carries no usable deferral signal

> **Heading corrected.** This note was originally titled "...judge confidence is
> *worse* than random for deferral". That claim is withdrawn — see the Correction
> in §3. 0.4009 sits inside the random gate's 95% interval, so the defensible
> statement is *no usable signal*, not *worse than random*. The old title
> survived the body correction by two commits; it should not have.

Run: `experiments/exp04_shared_confound.py --condition named --prompt balanced_prior`
n = 300 paired cases, gpt-5.2, cold_one split, degree-matched negatives.
Raw: `results/exp04.json`, `results/exp04_cases.csv`.

---

## 1. The central hypothesis did not survive

Notes 02 and 05 proposed that the classifier and the judge are **two instruments
reading the same dial** — both keyed to how well documented a drug is, the
classifier via degree, the judge via name recognition — and that this explains
why consensus fails. The prediction was: *judge correctness should stop
predicting ML correctness once degree is conditioned on.*

Logistic models of `ml_correct`:

| Model | AIC | p(judge_correct) |
|---|---|---|
| `~ judge_correct` | 391.49 | **0.0004** |
| `~ log_degree` | 403.46 | — |
| `~ judge_correct + log_degree` | 392.59 | **0.0004** |
| `~ judge_correct * log_degree` | 391.05 | 0.0259 |

**The judge term is unchanged by adding degree (p = 0.0004 in both).** Degree
alone is a *worse* predictor of ML correctness (AIC 403.5) than judge
correctness alone (AIC 391.5), and adding degree to the judge model does not
improve fit.

**Conclusion: the hypothesis is false as stated.** The judge carries information
about where the classifier errs that is *not* explained by documentation
frequency. Findings 2 and 3 remain intact — degree genuinely dominates the
benchmark — but the bridge we drew from there to the consensus failure does not
hold. The two arms are dependent, but degree is not the channel.

This has to be reported as a falsified prediction, not quietly dropped. It was
the project's organising idea for several days.

---

## 2. Overriding is close to a wash, and not significant

| System | Accuracy [95% CI] | MCC | Positive rate |
|---|---|---|---|
| ML (ECFP4 + GBM) | 0.613 [0.557, 0.663] | 0.232 | 0.393 |
| Judge (gpt-5.2, named) | **0.667** [0.617, 0.720] | 0.352 | 0.340 |

Paired accounting of the judge's departures from the ML prediction:

| Quantity | Value |
|---|---|
| Overrides | 110 / 300 (36.7%) |
| Beneficial (ML wrong → judge right) | 63 |
| Harmful (ML right → judge wrong) | 47 |
| Net | **+16** |
| **McNemar p** | **0.1527** |
| Precision of override | 0.573 |

The judge is more accurate overall, but **the improvement is not statistically
significant** (p = 0.15), and only 57.3% of its overrides help — barely better
than a coin flip on the cases it chooses to change. A system that changes 110
predictions to gain a net 16 correct answers is not obviously worth deploying,
and the headline accuracy gap (0.613 → 0.667) conceals 47 freshly-broken cases.

This is why paired accounting matters: the difference of two accuracies would
have reported "+5.4 points" and hidden all of it.

---

## 3. The practical result: agent confidence is a worse deferral signal than random

Risk–coverage over the ML predictions, ordering by each candidate gate
(AURC lower is better):

| Gate | AURC | risk@50% | risk@70% | risk@90% |
|---|---|---|---|---|
| **`ml_confidence`** | **0.2583** | 0.253 | 0.338 | 0.374 |
| `random` | 0.3708 | 0.347 | 0.367 | 0.389 |
| `judge_agreement` | 0.3935 | 0.400 | 0.390 | 0.396 |
| `judge_confidence` | 0.4009 | 0.393 | 0.405 | 0.393 |

### Significance against a random gate (5,000 bootstrap draws)

A gate must be compared against *random ordering*, not merely against the other
gates. Random gate AURC: mean 0.3857, 95% range [0.3328, 0.4408].

| Gate | AURC | P(random ≤ gate) | Verdict |
|---|---|---|---|
| `ml_confidence` | 0.2583 | 0.0000 | **significantly better than random** |
| `judge_confidence` | 0.4009 | 0.7146 | **indistinguishable from random** |

**Correction.** An earlier draft of this note claimed judge confidence was
*worse* than random. That is not supported: 0.4009 lies inside the random gate's
95% interval. The defensible claim is that judge confidence carries **no usable
selective signal**, while the classifier's own confidence is significantly
better than both. (Lower AURC is better; a small P(random ≤ gate) means random
rarely matches the gate, i.e. the gate is better.)

**The classifier's own confidence dominates.** At 50% coverage it cuts the error
rate from 0.393 to 0.253. The judge's self-reported confidence is
non-informative about where the prediction is unreliable.

So although the judge is the *more accurate predictor*, it is the *worse
uncertainty estimator*. Those are separable capabilities, and a hybrid system
that defers based on agent confidence will perform worse than one that simply
reads the classifier's own score. ML expected calibration error is 0.0694.

> **Invalid row — do not cite.** `judge_agreement` is meaningless here. With a
> single judge the panel vote is always 0 or 1, so disagreement is identically
> zero and the gate is a constant; its AURC (0.3935) merely reflects an
> arbitrary tie-ordering, which is why it lands near `random`. This row becomes
> interpretable only with the multi-model panel.

---

## 4. What this changes

1. **Drop the "same dial" framing** from the abstract and introduction. It is
   falsified. Findings 2 and 3 stand on their own as benchmark-validity results
   and do not need it.
2. **The honest answer to the title question** is now: *an LLM judge beats a
   fingerprint classifier on accuracy, but not significantly, and its overrides
   are right only 57% of the time.* Overriding is not clearly justified.
3. **The strongest practical claim is the deferral result** — agent-derived
   gates carry no usable selective signal (indistinguishable from random),
   while the base model's own confidence is significantly better than random.
   A hybrid system that defers on agent confidence is reading noise; it should
   read the classifier's score instead. Directly actionable, and the reverse of
   what selective-prediction intuition suggests.
4. **A new open question:** if not degree, what channel couples judge
   correctness to ML correctness? Candidates are intrinsic case difficulty,
   molecular-structure similarity to training pairs, and interaction-type
   frequency. This should be the next experiment.

## 5. Limitations

- **Statistical power.** n = 300. The judge-confidence gate is *indistinguishable*
  from random, which is not the same as being equivalent to it; a larger n could
  separate them in either direction. Do not state the stronger claim.
- **Single judge.** n_judges = 1 (gpt-5.2) for everything in this note.
  `judge_agreement`, correlated-error analysis and true consensus all require a
  real panel, and this is not one.

  **Panel status (updated 2026-12-01).** The 4-model panel run has since
  completed — 3,600 calls, `results/exp02_panel.csv`. It does *not* yet rescue
  this note. Of the four added models, `gemma4:26b` and `qwen3-coder-next`
  replicate the identity effect cleanly (named 0.610 / 0.613, blinded 0.500 /
  0.500, zero parse loss), but **both Anthropic arms are invalid**: they ran at
  `max_tokens=400`, and the resulting parse failures are condition-dependent
  (haiku lost 228/300 blinded against 116/300 named), so the surviving rows are
  a non-random subset. The budget is fixed (`463d541`, now 1024) and the arms
  must be re-run before any multi-judge quantity in this note becomes
  computable. Until then `n_judges` is still effectively 1.

  Note also that `claude-sonnet-5-5` currently scores *higher* blinded (0.727)
  than named (0.696). If that survives a clean re-run it is a counter-example to
  Finding 4's companion result in `exp02`, and it is recorded here so the re-run
  cannot be read as confirmatory.
- **Single seed, single split.** n = 300 from one `cold_one` split, seed 0.
- **One ML family.** ECFP4 + gradient boosting at accuracy 0.613; a stronger
  base model could change both the override and the deferral comparison.
- The ML model here is deliberately the *degree-matched* benchmark's model, so
  its 0.613 is already a leakage-reduced figure, not an inflated one.
