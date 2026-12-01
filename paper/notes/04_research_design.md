# Research design — questions, hypotheses, and what each experiment decides

This is the scaffold to write the manuscript from. Every hypothesis below is
stated so that it can come out false, and the experiment that would falsify it
is named. Results go in `paper/notes/02`, `03`, and subsequent notes as they
are produced.

---

## The thesis in one paragraph

Hybrid DDI systems combine a trained molecular model with an LLM agent panel and
treat disagreement between them as evidence. That treatment assumes the two
arms draw on independent information. We present evidence that they do not:
both are substantially keyed to **how well-documented a drug is** — the ML model
through interaction degree, the judges through name recognition. Because the
two instruments read the same dial, consensus between them cannot deliver the
error-cancellation that ensembling assumes, and an agent override is reliable
precisely where it is least needed (well-studied drugs) and unreliable where it
would matter most (novel compounds).

---

## Research questions

| ID | Question | Decided by |
|---|---|---|
| RQ1 | How much of DDI benchmark performance is explained by documentation frequency rather than chemistry? | E1 |
| RQ2 | Is LLM judge competence at DDI mediated by drug identity rather than structure? | E2 |
| RQ3 | How much of panel behaviour is driven by prompt framing rather than evidence? | E3 |
| RQ4 | Are ML errors and judge errors independent, conditional on drug degree? | E4 |
| RQ5 | Does an agent-derived gate beat the model's own confidence **at matched coverage**? | E5 |
| RQ6 | Does any of it survive on a second, independent DDI network? | E6 |

RQ4 and RQ5 are the load-bearing ones. RQ1-RQ3 establish the mechanism; RQ4
tests the central claim; RQ5 is the practical payoff; RQ6 is external validity.

---

## Hypotheses and falsification conditions

**H1 (RQ1).** A chemistry-free degree-only classifier matches or beats an ECFP4
chemistry model on standard DDI benchmarks.
*Falsified if* degree-only AUROC sits near 0.5 while chemistry is well above it.
**Status: supported.** Degree-only reached AUROC 0.894 vs chemistry 0.720 on
cold_both under uniform sampling (`notes/02`).

**H1b.** Degree-preserving (configuration-model) negative sampling drives
degree-only to ~0.5 AUROC.
*Falsified if* substantial residual remains. **Status: open** — the weaker
degree-matched sampler left 0.705, which falsified our first attempt. The
edge-swap sampler is the stricter test and is running.

**H2 (RQ2).** Judge accuracy is markedly higher in `named` than in `blinded`.
*Falsified if* the gap is small, or if `blinded` performs comparably — which
would mean the judges reason from structure and the memorisation concern is
unfounded.
**Status: contaminated by H3.** The pilot could not test this because the
prompt drove the judge to a near-constant "no interaction" response (0/40
positives in both blinded conditions). Must be rerun under a neutral prompt.

**H2b (control).** `pseudonymised` tracks `blinded`, not `named`.
This separates *withheld identity* from *a missing prompt field*. If
pseudonymised instead tracks named, the effect is about prompt shape and H2 is
not about memorisation at all.

**H3 (RQ3).** The panel's positive rate moves substantially with prompt framing
alone, holding evidence constant.
*Falsified if* positive rate is stable across the three prompt variants.
**Status: strongly indicated by the pilot** — one sentence instructing the model
not to guess produced a 7.5% positive rate on a 50%-positive set. Being
measured properly in E3.

**H4 (RQ4).** Conditional on drug degree, judge correctness carries little
additional information about ML correctness — i.e. the two arms' errors are
dependent through degree, not independent.
*Falsified if* judge correctness predicts ML errors after conditioning on
degree. That would mean the judges hold genuinely independent evidence and
override could be principled.
**This is the paper's central test.** Fit a logistic model of ML correctness on
(judge verdict, judge confidence, degree, degree x judge) and report whether
judge terms survive the inclusion of degree.

**H5 (RQ5).** An agent-derived deferral gate does not beat the base model's own
predicted probability at matched coverage.
*Falsified if* the agent gate achieves lower risk at equal coverage — which
would be a positive result and a genuine contribution in the other direction.
Either outcome is publishable; the comparison is what matters.
Measured by `area_under_risk_coverage` in `src/ddi/evaluate.py`.

---

## Experiment matrix

*Status column updated 2026-12-01.*

| Exp | Script | Factors | Status |
|---|---|---|---|
| E1 | `exp01_negative_sampling.py` | 3 samplers x 3 splits x 2 feature sets | **complete** — 18 rows, all arms incl. edge_swap. `stratum_matched` validated separately (0.637), **not** in the committed grid |
| E2 | `exp02_blinded_judges.py` | 3 conditions x 5 models | **complete, 2 arms void** — both Anthropic arms invalid on a condition-dependent parse failure; re-run required |
| E3 | `exp02_blinded_judges.py --prompts` | 3 prompts x 3 conditions | **complete** (n = 40 pilot) — prompt moves the positive rate, not accuracy |
| E4 | `exp04_shared_confound.py` | paired ML vs judge, conditioned on degree | **complete — hypothesis FALSIFIED.** Judge term unchanged by degree (p = 0.0004 either way) |
| E5 | `exp04_shared_confound.py` | gate vs model confidence at matched coverage | **complete** — `ml_confidence` AURC 0.258 beats random; `judge_confidence` 0.401 is inside the null |
| E6 | — | replication on BioSNAP ChCh-Miner | **not run.** Data downloaded; the degree result still rests on a single graph |
| E7 | `exp07_provenance_audit.py` | re-derive headline numbers from raw files | **complete** — 24/24 |

---

## Metrics, and why each

- **AUROC / AUPRC** — ranking quality, class-balance robust. AUPRC matters
  because real DDI screening is heavily imbalanced even though our benchmark is
  balanced by construction.
- **MCC** — the single most honest summary for a balanced binary task; immune to
  the constant-predictor artifact that makes accuracy read 0.500.
- **Positive rate** — report it always. It exposes degenerate predictors. The
  pilot's 0.500 accuracy was a judge that said "no" 40 times out of 40, which
  accuracy alone conceals and MCC (0.000) reveals.
- **Bootstrap CIs** — on every headline number. With n=40, the CI on 0.575 was
  [0.425, 0.725]: it includes chance. Point estimates at this scale decide
  nothing.
- **Beneficial / harmful override rate, McNemar** — the paired accounting. A net
  accuracy difference of zero can hide thirty fixes and thirty breakages, which
  is not the same system.
- **Risk-coverage curve, AURC** — the only fair way to judge a deferral system.
  Any system looks accurate if it answers only easy cases; the question is
  whether it beats the baseline **at the same coverage**.
- **ECE** — judges' self-reported confidence must be checked, not trusted. Prior
  work (arXiv:2603.21172) shows entropy-style uncertainty misses confidently
  wrong answers.

---

## Manuscript skeleton

1. **Introduction** — hybrid agent systems for DDI exist and report strong
   numbers; the open question is not capability but *trust*: when may an agent
   overrule a trained model.
2. **Related work** — three strands: (a) DDI prediction and its benchmarks
   (DDI-Ben, OpenDDI); (b) multi-agent drug systems (DrugAgent, DDIAgents,
   CoMed, DrugMCTS); (c) ensemble reliability and selective prediction (Kim
   ICML 2025, Kohli NeurIPS 2026, Morante 2026, CAP ACML 2025). *Cite strand (c)
   as one converging line, not three independent confirmations — see notes/01.*
3. **The shared-confound hypothesis** — the thesis paragraph above.
4. **Benchmark construction** — three negative samplers, three split regimes,
   the degree-only control. This section carries E1 and is a contribution in
   its own right.
5. **Are judges reasoning or recalling?** — E2/E3, blinding and prompt
   sensitivity.
6. **Are the errors independent?** — E4, the central test.
7. **Does override help at matched coverage?** — E5.
8. **Replication** — E6.
9. **Limitations** — unobserved-is-not-safe; single ML family; documented-status
   not clinical truth; model versions drift.
10. **Conclusion.**

---

## Standing methodological commitments

1. No point estimate without a confidence interval.
2. Report positive rate alongside accuracy, always, to expose degenerate
   predictors.
3. Unparseable judge output is a recorded failure, never coerced to a negative.
4. Prompt variants are a reported factor, not a tuned hyperparameter. Do not
   select the prompt that gives the best number.
5. Predictions that the data contradicts stay in the write-up, labelled. Two
   already have: `degree_matched` sampling (notes/02) and the pilot's
   `conservative` prompt (notes/03).
6. The test split stays untouched until final evaluation; all calibration uses
   train/validation only.
