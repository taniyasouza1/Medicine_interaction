# Provenance audit — what is computed, and what is not

Audited 2026-11-30 in response to a direct challenge about fabrication. The
distinction that matters is between numbers this project **computed from data on
disk** and numbers it **relayed from a research assistant's web search**.

---

## A. Computed from data, reproducible on this machine

Every number below was re-derived through a second, independent code path that
does not read the result files, and matched the reported value exactly.

| Claim | Reported | Re-derived | Source file (sha256 prefix) |
|---|---|---|---|
| degree-only AUROC, uniform/cold_both | 0.894 | 0.893628 | `results/exp01_negative_sampling.json` `2b0da2f805bf` |
| chemistry AUROC, uniform/cold_both | 0.720 | 0.720206 | same |
| saturation, top 25 drugs | 300/300 | 300/300 | recomputed from `data/DDI/drugbank_positive_pairs.csv` |
| Human label purity | 99.24% | 0.9924 | recomputed from `data/DTI/human/full.csv` |
| compounds in both classes | 17 | 17 | same |
| duplicate (compound, protein) rows | 731 | 731 | same |
| ligand-only AUROC, random split | 0.972 | 0.972171 | `results/exp06_human_ligand_only.json` `45e9605529b8` |
| full-model AUROC, random split | 0.984 | 0.984386 | same |
| judge positive rate by prompt (named) | 0.125 / 0.275 / 0.325 | 5/40, 11/40, 13/40 | `results/exp02_pilot.csv` `1a10d6a56b2e` |

### Judge calls are real API calls

*Counts refreshed 2026-12-01, after the 5-model panel run.*

- **3,828** cached response files on disk, each holding the model's verbatim
  output. All are committed, so every claim below can be recounted rather than
  trusted.
- **6,801** logged calls: 6,792 live, 9 cache hits.
- Live latencies min 0.21 s, median 1.19 s, **max 1,071 s** — consistent with
  network round trips, not synthesis. The 1,071 s tail is a local `ollama`
  reasoning model on CPU, not an API call; it is reported rather than trimmed.
- Zero responses contain an API error string.
- Unparseable responses are recorded as failures, never coerced to a label.

### Defect found in this data, 2026-12-01

The audit above establishes the calls are real. It does **not** establish they
were well-formed. A later cache inspection found the Anthropic backend had been
running at `max_tokens=400`, which truncated narrating models mid-JSON:

| Arm | unparseable / 300 |
|---|---|
| `claude-haiku-5-5` blinded | **228** |
| `claude-haiku-5-5` named | 116 |
| `claude-sonnet-5-5` blinded | 51 |
| `claude-sonnet-5-5` named | 1 |
| gpt-5.2 / gemma4 / qwen3, all conditions | 0 |

Because the loss is **condition-dependent**, the surviving rows are not a random
subset of the arm, and per-condition accuracies computed from them are
selection-biased — in the direction that would manufacture a blinding effect.
The haiku arm is **void**; the sonnet arm is weak evidence at best. The budget
is fixed (`463d541`, now 1024) and both arms require a re-run, not a patch.

These counts are now asserted by `exp07_provenance_audit.py`, which grew from 13
checks to **24** on 2026-12-01. The new checks recompute the `exp04` override
accounting and AURC from `results/exp04_cases.csv` rather than reading the
summary JSON, and one of them asserts a *negative* result — that judge
confidence stays inside the random-ordering null — so a later change cannot
quietly promote it into a finding.

**Lesson recorded:** "the calls are real" and "the calls are usable" are
different audits. This note previously only performed the first.

### Verified after the fact

The ChCh-Miner contamination figure was originally relayed from a research
assistant and has now been checked directly by downloading the file:

- ChCh-Miner: 48,514 edges, 1,514 drugs.
- Interactions absent from our positives but inside our drug vocabulary:
  **4,901** (relayed: 4,901).
- Unobserved pairs available to sample: 1,262,963.
- **False-negative rate of a uniformly sampled negative: 0.3881%**
  (relayed: 0.388%).

---

## B. NOT independently verified — treat as unchecked before submission

These were produced by research assistants with web access. They are reported
here because they informed decisions, but **this project has not confirmed
them**, and a manuscript must not cite them on our authority.

| Claim | Status |
|---|---|
| All citation metadata in `notes/01` (DOIs, volumes, page numbers, arXiv IDs, venues) | Checked by an assistant against publisher/arXiv/PubMed/PMLR. **Not re-checked here.** Spot-check every reference before submission. |
| DDInter severity counts (Moderate 7,359 / Major 2,739 / Unknown 4,242 / Minor 800) | Relayed only. DDInter not downloaded. |
| OpenDDI ships no data; install pins Python 3.8/CUDA 11; issue #3 unanswered | Relayed only. Repo not cloned. |
| "OpenDrug" is not an established benchmark | Relayed only. |
| LIT-PCBA and DDIExtraction 2013 details | Relayed only. Not downloaded. |
| TDC `DTI_DG` pandas 2.x `DataFrame.append` bug | Relayed only. Not reproduced here. |

**Rule for the manuscript: nothing from section B may appear as a factual claim
until it has been moved into section A by direct verification.**

---

## C. Things we got wrong, kept on the record

Retained deliberately, because a method section that hides its failed attempts
is less trustworthy, not more.

1. **`degree_matched` sampling was predicted to remove the degree shortcut. It
   did not** — residual degree-only AUROC 0.705 on cold_both.
2. **`edge_swap` was predicted to fix that. It did not** — 0.661, because its
   rejection step is degree-dependent, and it produced only 116,972 of 191,402
   requested negatives.
3. **`stratum_matched` was correct by construction and still failed** — 0.637,
   because 39 of 132 bins could not be filled. This led to the saturation
   measurement, which shows the limit is not reachable by sampling at all.
4. **The blinding hypothesis (H2) is not supported at n=40.** It was the
   project's founding idea. The warfarin/amiodarone case that motivated it is a
   single example and should not have shaped expectations.
5. **A prompt artifact of our own making invalidated the first pilot** — a
   sentence instructing the judge not to guess drove it to answer "no
   interaction" 40 times out of 40.
6. **An earlier recommendation to adopt OpenDDI as a baseline source was wrong**,
   since the benchmark ships no data.

---

## Reproduce this audit

```bash
./venv/bin/python -I experiments/exp07_provenance_audit.py
```
