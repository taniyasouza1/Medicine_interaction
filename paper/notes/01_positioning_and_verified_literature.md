# Positioning and verified literature

Status: literature verified 30 Nov 2026 by targeted search. Every entry below was
confirmed against the publisher, arXiv, PubMed or PMLR. **Do not cite anything not
on this list without checking it first.**

---

## 1. Corrections to the original review

The original AI-generated review was substantially accurate — nine of nine
citations resolved to real papers. Three defects must be fixed before submission:

| Claim in review | Correction |
|---|---|
| OpenDDI, ICML 2026, "Unified DDI Benchmarking Framework" | **arXiv:2602.00539, preprint only.** Real title: *OpenDDI: A Comprehensive Benchmark for DDI Prediction*. No ICML acceptance exists. Citing it as ICML 2026 is a factual error a reviewer will catch. |
| Systematic review, 2025, PMC | *Frontiers in Pharmacology* **2026**;17:1816394, PMID 42137320. |
| CoMed AUPRC = 0.974 | **Not in the abstract.** F1 0.971 and AUC 0.982 are confirmed. Obtain the full text or drop the AUPRC figure. |
| DruGagent title | Version-dependent (arXiv:2408.13378 has had three different titles). **Pin the version you cite**: v4, 7 Apr 2025, is the DTI-prediction title. PMC spells it "DruGagent"; that capitalisation is PMC's, not an error. |

---

## 2. Three findings that change the plan

### 2.1 "Majority voting can hurt" is now definitively occupied

> Kohli, G. **Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM
> Evaluation Panels.** arXiv:2605.29800 (May 2026); NeurIPS 2026.

Nine frontier judges carry roughly **two independent votes**. Panels add
negligible or negative lift over the best single judge, and established
aggregation methods recover at most 11% of the gap *even when given ground truth*.

Together with Kim et al. (ICML 2025, PMLR 267:30038) and Morante & García-Rubio
(*Discover Informatics* 2026;1(1):35), the observation that your 3-judge panel
underperformed is **fully explained by published work**. It is a replication,
not a finding. Frame it that way and move past it quickly — a paper whose
headline is "we also observed correlated judge errors" will be desk-rejected.

> **Caution for the related-work section:** these three papers all make the same
> claim and partly share intellectual lineage. Citing them as three independent
> confirmations is itself a correlated-evidence error, in a paper about
> correlated evidence. A reviewer will enjoy pointing that out. Cite them as one
> converging line.

### 2.2 There is a direct multi-agent DDI competitor, from the DDI-Ben group

> Shen, Z., Liu, Y., Fu, X., Yao, Q. **DDIAgents: Mechanism-Conditioned Context
> Flow for Drug-Drug Interaction Prediction.** arXiv:2606.31085 (Jun 2026).

A planner agent instantiates mechanism-specific expert agents, routes knowledge
sources, and a conclusion agent aggregates. Reported to beat feature-, graph-,
LLM- and agent-based baselines. Same group as DDI-Ben.

**Consequence:** "a multi-agent system for DDI prediction" is closed as a
contribution. Any framework-shaped paper (the NeuroSAN architecture itself) now
competes directly with a stronger, better-resourced system. Do not take that
fight.

### 2.3 The genuinely open gap is the *direction* of deferral

The selective-prediction literature is the **mirror image** of your question:

- CAP (Tayebati et al., PMLR 304:926-941, ACML 2025) — conformal abstention.
- Learning-to-defer across a model pool (arXiv:2410.15761).
- *Decide, Ask, or Defer: Clinical LLMs under Incomplete Evidence* (arXiv:2610.04542).

All of these ask: **when should a model defer upward** to a stronger model or a
human. A targeted search found **no paper asking when a large language model
should be permitted to overturn a smaller, trained, domain-specific model.**

That asymmetry is the contribution. It is not a trivial relabelling: deferring
up assumes the receiving model is more competent, whereas an LLM overriding a
fingerprint-based DDI classifier is a *less* reliable model overruling a *more*
reliable one on the strength of knowledge it may merely have memorised.

---

## 3. The proposed contribution

> **Claim.** An LLM agent panel's apparent competence at DDI prediction is
> largely mediated by drug *identity* rather than drug *chemistry*. When drug
> names are withheld, the panel's ability to usefully override a trained
> classifier degrades sharply — which means the override is safe exactly where it
> is least needed (well-documented drugs) and unsafe exactly where it would be
> most valuable (novel compounds).

Two experiments establish it:

**E1 — Blinded evaluation (the contamination control).** Present each drug pair
to the judges in three conditions:

| Condition | What the judge sees |
|---|---|
| `named` | Drug names + SMILES |
| `blinded` | SMILES only, no names |
| `pseudonymised` | SMILES + a consistent fake identifier ("Compound A-417") |

If performance collapses from `named` to `blinded`, the panel is retrieving
memorised DrugBank facts, not reasoning about pharmacology. Method precedent:
the molecular-property blinding study, arXiv:2603.25857 (Mar 2026), which used
blinding plus value transformation to separate memorisation from in-context
learning and flagged ESOL and Lipophilicity as contaminated. **That technique has
not been applied to DDI or to agent panels.**

**E2 — Override at matched coverage.** The override question judged properly:
does an agent-derived gate beat the base model's *own* confidence at **equal
coverage**? This is the comparison almost no agentic paper runs, and it is the
one that decides whether the agents add anything. See `src/ddi/evaluate.py`,
`risk_coverage_curve` and `area_under_risk_coverage`.

Relevant caution: arXiv:2603.21172 (Oxford, Mar 2026) shows entropy-based
uncertainty misses confidently-wrong answers. Do **not** gate on self-reported
LLM confidence alone.

---

## 4. Verified reference list

Copy-paste safe. Checked 30 Nov 2026.

1. Inoue, Y., Song, T., Wang, X., Kuang, R., Fu, T., Luna, A. *DrugAgent:
   Multi-Agent Large Language Model-Based Reasoning for Drug-Target Interaction
   Prediction.* arXiv:2408.13378v4 (2025). PMC12036430 / PMID 40297237.
   ICLR 2025; ICML 2026 life-sciences workshop. F1 0.514 vs 0.355 baseline.
2. Hu, H., Wang, L., Chen, L.-Q., Lin, H., Huang, L.-T., Wang, Z.-W., Hou, X.-M.
   *Benchmarking Large Language Models for Drug Combination Alerts.*
   J Med Chem 2026;69(3):3477-3489. DOI 10.1021/acs.jmedchem.5c03511.
   PMID 41558819. F1 0.971, AUC 0.982.
3. Kim, E., Garg, A., Peng, K., Garg, N. *Correlated Errors in Large Language
   Models.* ICML 2025, PMLR 267:30038-30066. arXiv:2506.07962.
4. Morante, S., García-Rubio, M. R. *Correlation limits the reliability of
   ensemble decision making with large language models.* Discover Informatics
   2026;1(1):35. DOI 10.1007/s44564-026-00040-z.
5. Shen, Z., Zhou, M., Zhang, Y., Yao, Q. *Benchmarking drug-drug interaction
   prediction methods: a perspective of distribution changes.* Bioinformatics
   2025;41(11):btaf569. PMID 41091924. Code: github.com/LARS-research/DDI-Bench.
6. Jin, X., et al. *OpenDDI: A Comprehensive Benchmark for DDI Prediction.*
   arXiv:2602.00539 (2026). **Preprint.** github.com/xiaoriwuguang/OpenDDI.
7. Tayebati, S., et al. *CAP: Conformalized Abstention Policies for
   Context-Adaptive Risk Management for LLMs and VLMs.* ACML 2025,
   PMLR 304:926-941.
8. Hashir, Q., et al. *Computational approaches for drug-drug interaction
   prediction: a systematic review.* Front Pharmacol 2026;17:1816394.
   PMID 42137320.
9. Yang, Z., et al. *DrugMCTS: a drug repurposing framework combining
   multi-agent, RAG and Monte Carlo Tree Search.* arXiv:2507.07426 (2025).
10. Shen, Z., Liu, Y., Fu, X., Yao, Q. *DDIAgents: Mechanism-Conditioned Context
    Flow for Drug-Drug Interaction Prediction.* arXiv:2606.31085 (2026).
11. Kohli, G. *Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM
    Evaluation Panels.* arXiv:2605.29800 (2026); NeurIPS 2026.
12. *What medical LLMs memorize: benefits, risks and recommendations.*
    arXiv:2509.08604; Nature Communications 2026.
13. *Molecular property prediction blinding study.* arXiv:2603.25857 (2026).
    — the methodological template for E1.
14. *Dependence-Aware Label Aggregation for LLM-as-a-Judge via Ising Models.*
    ICML 2026.
15. *Beyond Consensus: Mitigating the Agreeableness Bias in LLM Judge
    Evaluations.* arXiv:2510.11822.
