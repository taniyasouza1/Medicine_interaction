"""
Experiment 1 -- Does the DDI benchmark measure chemistry or popularity?

Design
------
2 negative samplers  x  3 split regimes  x  2 feature sets.

  samplers : uniform | degree_matched
  regimes  : random | cold_one | cold_both
  features : chemistry (ECFP4 pair encoding) | degree-only (no chemistry at all)

The degree-only model is the control. It cannot see a single atom. If it scores
well, the benchmark is leaking the label through how often each drug appears,
and any headline number produced on that benchmark -- by an ML model, an LLM, or
an agent panel -- is partly an artefact of the sampler.

Output: results/exp01_negative_sampling.json and a Markdown table under
paper/tables/ ready to drop into a manuscript.

Run:  ./venv/bin/python -I experiments/exp01_negative_sampling.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi.data import build_binary_dataset, make_splits, SplitSpec, dataset_fingerprint
from src.ddi.features import fingerprint_table, encode_pairs, encode_degree_only
from src.ddi.evaluate import binary_metrics, bootstrap_ci, bootstrap_score_ci

from sklearn.ensemble import HistGradientBoostingClassifier

SEEDS = [0, 1, 2, 3, 4]   # override with --seeds; seed 0 reproduces the original grid
N_SUBSAMPLE = 80_000     # keeps the full grid tractable on a laptop
REPO = Path(__file__).resolve().parents[1]


def fit_eval(Xtr, ytr, Xte, yte, seed=0):
    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, random_state=seed, early_stopping=True
    )
    clf.fit(Xtr, ytr)
    score = clf.predict_proba(Xte)[:, 1]
    pred = (score >= 0.5).astype(int)
    m = binary_metrics(yte, pred, score)
    lo, hi = bootstrap_ci(yte, pred, "accuracy", n_boot=1000, seed=seed)
    m["accuracy_ci"] = [lo, hi]
    lo, hi = bootstrap_ci(yte, pred, "mcc", n_boot=1000, seed=seed)
    m["mcc_ci"] = [lo, hi]
    if "auroc" in m:
        m["auroc_ci"] = list(bootstrap_score_ci(yte, score, "auroc", n_boot=500, seed=seed))
        m["auprc_ci"] = list(bootstrap_score_ci(yte, score, "auprc", n_boot=500, seed=seed))
    return m


def run_seed(seed, rows, t0):
    for strategy in ["uniform", "degree_matched", "edge_swap", "stratum_matched"]:
        ds_full, drugs = build_binary_dataset(strategy=strategy, ratio=1.0, seed=seed)
        if len(ds_full) > N_SUBSAMPLE:
            ds_full = ds_full.sample(n=N_SUBSAMPLE, random_state=seed).reset_index(drop=True)

        fps = fingerprint_table(drugs)
        degree = dict(zip(drugs["drug_id"], drugs["degree"]))

        for regime in ["random", "cold_one", "cold_both"]:
            ds = make_splits(ds_full, drugs, SplitSpec(regime=regime, seed=seed))
            tr = ds[ds.split == "train"]
            te = ds[ds.split == "test"]
            if len(te) < 200 or te["y"].nunique() < 2:
                print(f"  SKIP seed{seed} {strategy}/{regime}: test too small ({len(te)})")
                continue

            print(f"[{time.time()-t0:6.1f}s] seed{seed} {strategy:15s} {regime:10s} "
                  f"train={len(tr):6d} test={len(te):6d} pos_rate={te.y.mean():.3f}")

            for featname in ["chemistry", "degree_only"]:
                if featname == "chemistry":
                    Xtr, Xte = encode_pairs(tr, fps), encode_pairs(te, fps)
                else:
                    Xtr, Xte = encode_degree_only(tr, degree), encode_degree_only(te, degree)

                m = fit_eval(Xtr, tr["y"].values, Xte, te["y"].values, seed=seed)
                m.update(
                    seed=seed, negative_sampler=strategy, split_regime=regime,
                    features=featname, n_train=len(tr), n_test=len(te),
                    test_pos_rate=float(te["y"].mean()),
                    fingerprint=dataset_fingerprint(ds),
                )
                rows.append(m)
                print(f"      {featname:12s} acc={m['accuracy']:.3f} "
                      f"auroc={m.get('auroc', float('nan')):.3f} mcc={m['mcc']:.3f}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    rows = []
    t0 = time.time()
    for seed in seeds:
        run_seed(seed, rows, t0)

    out = REPO / "results" / "exp01_negative_sampling.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seeds": seeds, "n_subsample": N_SUBSAMPLE, "results": rows}, indent=2))

    df = pd.DataFrame(rows)
    g = df.groupby(["negative_sampler", "split_regime", "features"])
    agg = g[["auroc", "accuracy", "mcc"]].agg(["mean", "std"]).round(3)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg["n_seeds"] = g.size().values

    md = REPO / "paper" / "tables" / "table1_negative_sampling.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "# Table 1. Chemistry vs. popularity under four negative samplers\n\n"
        "`degree_only` sees no molecular structure whatsoever. Its AUROC is the\n"
        "share of the benchmark explained by how often each drug is documented.\n"
        f"Mean and sd over seeds {seeds}. Per-seed rows, with bootstrap 95% CIs on\n"
        "AUROC/AUPRC, are in `results/exp01_negative_sampling.json`.\n\n"
        + agg.to_markdown(index=False) + "\n"
    )
    print(f"\nWrote {out}\nWrote {md}\n")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
