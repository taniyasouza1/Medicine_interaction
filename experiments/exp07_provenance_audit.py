"""
Provenance audit -- re-derive every headline number through an independent code
path and compare against what was reported.

This exists so that "the numbers are real" is a command anyone can run rather
than an assertion anyone has to trust. It deliberately recomputes from the raw
data files instead of reading results/, so a corrupted or hand-edited result
file would show up as a mismatch.

Exits non-zero if any check fails.

Run: ./venv/bin/python -I experiments/exp07_provenance_audit.py
"""

from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)

CHECKS: list[tuple[str, object, object, float]] = []


def check(name, got, want, tol=5e-4):
    CHECKS.append((name, got, want, tol))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12] if os.path.exists(p) else "MISSING"


def main():
    # --- exp01 -----------------------------------------------------------
    f = "results/exp01_negative_sampling.json"
    if os.path.exists(f):
        d = pd.DataFrame(json.load(open(f))["results"])
        if "seed" in d.columns:
            d = d[d.seed == 0]
        r = d[(d.negative_sampler == "uniform") & (d.split_regime == "cold_both")]
        check("exp01 degree_only AUROC (uniform/cold_both)",
              float(r[r.features == "degree_only"].auroc.iloc[0]), 0.894, 1e-3)
        check("exp01 chemistry AUROC (uniform/cold_both)",
              float(r[r.features == "chemistry"].auroc.iloc[0]), 0.720, 1e-3)
        print(f"exp01 file {f} sha={sha(f)}")

    # --- saturation, recomputed from raw pairs ---------------------------
    p = pd.read_csv("data/DDI/drugbank_positive_pairs.csv")
    dr = pd.read_csv("data/DDI/drugbank_drugs.csv")
    known = set(map(tuple, p[["drug1", "drug2"]].values))
    top = sorted(dr.nlargest(25, "degree").drug_id.tolist())
    hits = sum(1 for a, b in itertools.combinations(top, 2) if (a, b) in known)
    check("saturation top-25 documented pairs", hits, 300, 0)
    check("saturation top-25 possible pairs", len(list(itertools.combinations(top, 2))), 300, 0)

    # --- Human CPI, recomputed from raw csv ------------------------------
    hp = Path("data/DTI/human/full.csv")
    if hp.exists():
        h = pd.read_csv(hp)
        g = h.groupby("SMILES")["Y"].nunique()
        check("Human label purity", float(h.SMILES.isin(set(g[g == 1].index)).mean()), 0.9924, 1e-3)
        check("Human compounds in both classes", int((g > 1).sum()), 17, 0)
        check("Human duplicate rows",
              int(len(h) - len(h.drop_duplicates(["SMILES", "Protein"]))), 731, 0)

    f = "results/exp06_human_ligand_only.json"
    if os.path.exists(f):
        e = pd.DataFrame(json.load(open(f))["results"]).query("split=='random'")
        check("Human ligand_only AUROC (random)",
              float(e[e.features == "ligand_only"].auroc.iloc[0]), 0.972, 1e-3)
        check("Human full AUROC (random)",
              float(e[e.features == "full"].auroc.iloc[0]), 0.984, 1e-3)

    # --- ChCh-Miner contamination ----------------------------------------
    cp = Path("data/DDI/chchminer/ChCh-Miner.tsv.gz")
    if cp.exists():
        c = pd.read_csv(cp, sep="\t", header=None, names=["a", "b"], compression="gzip")
        ch = set(zip(c[["a", "b"]].min(axis=1), c[["a", "b"]].max(axis=1)))
        drugs = set(dr.drug_id)
        novel = {(u, v) for u, v in ch if (u, v) not in known and u in drugs and v in drugs}
        check("ChCh-Miner novel interactions", len(novel), 4901, 0)
        n_poss = len(drugs) * (len(drugs) - 1) // 2 - len(known)
        check("ChCh-Miner false-negative rate", len(novel) / n_poss, 0.003881, 1e-5)

    # --- judge call integrity --------------------------------------------
    cache = glob.glob("results/judge_cache/*.json")
    logp = Path("results/logs/judge_calls.jsonl")
    if cache and logp.exists():
        errs = sum(1 for x in cache if "<error" in open(x).read())
        check("judge cache files with API errors", errs, 0, 0)
        j = [json.loads(l) for l in open(logp)]
        live = [x for x in j if not x["cached"]]
        print(f"\njudge cache files: {len(cache)}   log entries: {len(j)} "
              f"(live={len(live)}, cached={len(j)-len(live)})")
        if live:
            lat = sorted(x["latency_s"] for x in live)
            print(f"live latency s: min={lat[0]:.2f} median={lat[len(lat)//2]:.2f} max={lat[-1]:.2f}")
            # A fabricated log would not show plausible network latency.
            check("live calls have non-zero latency", min(lat) > 0.1, True, 0)

    # --- exp04: override accounting and deferral --------------------------
    # Recomputed from the per-case file, not read from exp04.json, so an edited
    # summary disagrees with the rows it summarises.
    f = "results/exp04_cases.csv"
    if os.path.exists(f):
        import numpy as np

        d = pd.read_csv(f)
        ov = d.ml_pred != d.judge_pred
        benef = int((ov & (d.ml_correct == 0) & (d.judge_correct == 1)).sum())
        harm = int((ov & (d.ml_correct == 1) & (d.judge_correct == 0)).sum())
        check("exp04 overrides", int(ov.sum()), 110, 0)
        check("exp04 beneficial overrides", benef, 63, 0)
        check("exp04 harmful overrides", harm, 47, 0)
        check("exp04 net benefit", benef - harm, 16, 0)

        from statsmodels.stats.contingency_tables import mcnemar

        # p > 0.05: the 0.613 -> 0.667 accuracy gap is not significant.
        # exact=False matches src/ddi/evaluate.override_report, which switches to
        # the asymptotic test once the discordant count reaches 25 (here 110).
        # The exact test gives 0.1523 on the same table; the conclusion is the
        # same either way, but the audit must check the test actually reported.
        check("exp04 McNemar p (override not significant)",
              float(mcnemar([[0, harm], [benef, 0]], exact=False).pvalue), 0.15266, 1e-4)

        err = (d.ml_correct == 0).to_numpy().astype(float)

        def aurc(order):
            e = err[order]
            return float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean())

        # Confidence = distance from the decision boundary.
        s = np.abs(d.ml_prob.to_numpy() - 0.5)
        check("exp04 ml_confidence AURC", aurc(np.argsort(-s)), 0.2583, 2e-3)

        # Asserts the negative result: the judge-confidence gate falls inside
        # the random-ordering null, i.e. carries no usable selective signal.
        rng = np.random.default_rng(0)
        null = np.array([aurc(rng.permutation(len(err))) for _ in range(2000)])
        jc = np.nan_to_num(d.judge_conf.to_numpy().astype(float), nan=-np.inf)
        a_judge = aurc(np.argsort(-jc))
        check("exp04 judge_confidence inside random null",
              bool(np.percentile(null, 2.5) <= a_judge <= np.percentile(null, 97.5)),
              True, 0)

    # --- exp02 panel: per-arm parse failures -------------------------------
    # The counts behind the selection-bias claim for the two Anthropic arms.
    f = "results/exp02_panel.csv"
    if os.path.exists(f):
        p = pd.read_csv(f)
        u = p[p.label.isna()].groupby(["model", "condition"]).size()
        check("panel haiku unparseable (blinded)", int(u.get(("claude-haiku-5-5", "blinded"), 0)), 228, 0)
        check("panel haiku unparseable (named)", int(u.get(("claude-haiku-5-5", "named"), 0)), 116, 0)
        # Condition-dependent loss is what makes the surviving rows non-random.
        check("panel haiku parse loss is condition-dependent",
              bool(u.get(("claude-haiku-5-5", "blinded"), 0) > 1.5 * u.get(("claude-haiku-5-5", "named"), 1)),
              True, 0)
        clean = {"gpt-5.2", "gemma4:26b", "qwen3-coder-next:latest"}
        lost = int(p[p.label.isna() & p.model.isin(clean)].shape[0])
        check("panel non-Anthropic arms lost zero calls", lost, 0, 0)

    # --- report -----------------------------------------------------------
    print("\n" + "=" * 74)
    bad = 0
    for name, got, want, tol in CHECKS:
        if isinstance(want, bool):
            ok = got == want
        elif isinstance(want, (int,)) and tol == 0:
            ok = got == want
        else:
            ok = abs(float(got) - float(want)) <= tol
        bad += not ok
        gs = f"{got:.6f}" if isinstance(got, float) else str(got)
        ws = f"{want:.6f}" if isinstance(want, float) else str(want)
        print(f"{'PASS' if ok else 'FAIL':4}  {name:48s} got={gs:<12} expected={ws}")
    print("=" * 74)
    print(f"{len(CHECKS) - bad}/{len(CHECKS)} checks passed")
    # Printed on every run. Previously printed only on failure, i.e. suppressed
    # whenever a clean run made the file most likely to be trusted.
    print("\nNOT VERIFIED BY THIS SCRIPT (relayed from web research, never computed here):")
    print("  citation metadata, DDInter counts, OpenDDI/OpenDrug claims,")
    print("  LIT-PCBA and DDIExtraction details, TDC DTI_DG pandas bug.")
    print("  See paper/notes/07_provenance_audit.md SS B. Check before citing.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
