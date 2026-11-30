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
from src.ddi.evaluate import binary_metrics, bootstrap_ci

from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 0
N_SUBSAMPLE = 80_000     # keeps the full grid tractable on a laptop
REPO = Path(__file__).resolve().parents[1]


def fit_eval(Xtr, ytr, Xte, yte, seed=SEED):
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
    return m


def main():
    rows = []
    t0 = time.time()

    for strategy in ["uniform", "degree_matched", "edge_swap", "stratum_matched"]:
        ds_full, drugs = build_binary_dataset(strategy=strategy, ratio=1.0, seed=SEED)
        if len(ds_full) > N_SUBSAMPLE:
            ds_full = ds_full.sample(n=N_SUBSAMPLE, random_state=SEED).reset_index(drop=True)

        fps = fingerprint_table(drugs)
        degree = dict(zip(drugs["drug_id"], drugs["degree"]))

        for regime in ["random", "cold_one", "cold_both"]:
            ds = make_splits(ds_full, drugs, SplitSpec(regime=regime, seed=SEED))
            tr = ds[ds.split == "train"]
            te = ds[ds.split == "test"]
            if len(te) < 200 or te["y"].nunique() < 2:
                print(f"  SKIP {strategy}/{regime}: test too small ({len(te)})")
                continue

            print(f"[{time.time()-t0:6.1f}s] {strategy:15s} {regime:10s} "
                  f"train={len(tr):6d} test={len(te):6d} pos_rate={te.y.mean():.3f}")

            for featname in ["chemistry", "degree_only"]:
                if featname == "chemistry":
                    Xtr, Xte = encode_pairs(tr, fps), encode_pairs(te, fps)
                else:
                    Xtr, Xte = encode_degree_only(tr, degree), encode_degree_only(te, degree)

                m = fit_eval(Xtr, tr["y"].values, Xte, te["y"].values)
                m.update(
                    negative_sampler=strategy, split_regime=regime, features=featname,
                    n_train=len(tr), n_test=len(te),
                    test_pos_rate=float(te["y"].mean()),
                    fingerprint=dataset_fingerprint(ds),
                )
                rows.append(m)
                print(f"      {featname:12s} acc={m['accuracy']:.3f} "
                      f"auroc={m.get('auroc', float('nan')):.3f} mcc={m['mcc']:.3f}")

    out = REPO / "results" / "exp01_negative_sampling.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seed": SEED, "n_subsample": N_SUBSAMPLE, "results": rows}, indent=2))

    df = pd.DataFrame(rows)
    piv = df.pivot_table(
        index=["negative_sampler", "split_regime"],
        columns="features",
        values=["auroc", "accuracy", "mcc"],
    ).round(3)

    md = REPO / "paper" / "tables" / "table1_negative_sampling.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "# Table 1. Chemistry vs. popularity under two negative samplers\n\n"
        "`degree_only` sees no molecular structure whatsoever. Its AUROC is the\n"
        "share of the benchmark explained by how often each drug is documented.\n\n"
        + piv.to_markdown() + "\n"
    )
    print(f"\nWrote {out}\nWrote {md}\n")
    print(piv.to_string())


if __name__ == "__main__":
    main()
