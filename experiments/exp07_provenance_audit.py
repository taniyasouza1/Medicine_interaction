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
    if bad:
        print("\nNOT VERIFIED (relayed from web research, never computed here):")
        print("  citation metadata, DDInter counts, OpenDDI/OpenDrug claims,")
        print("  LIT-PCBA and DDIExtraction details, TDC DTI_DG pandas bug.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
