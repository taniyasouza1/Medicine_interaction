"""
Experiment 5 -- Graph saturation: why no negative sampler can fix the confound.

A balanced binary DDI benchmark needs negatives drawn from the same degree
region as its positives. This script measures whether such negatives exist.

For the top-K drugs by documented-interaction degree, it counts what fraction of
all K*(K-1)/2 possible pairs is already a documented interaction. If that
fraction approaches 1, there are no unobserved pairs left in that region to draw
negatives from, and any sampler must take its negatives from lower-degree drugs
-- which makes degree predictive of the label by construction.

Run: ./venv/bin/python -I experiments/exp05_saturation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ddi.data import load_drugbank_positives

REPO = Path(__file__).resolve().parents[1]


def saturation(ids, known) -> tuple[int, int]:
    k = len(ids)
    total = k * (k - 1) // 2
    hit = 0
    for i in range(k):
        a = ids[i]
        for j in range(i + 1, k):
            b = ids[j]
            t = (a, b) if a < b else (b, a)
            if t in known:
                hit += 1
    return hit, total


def main():
    pairs, drugs = load_drugbank_positives()
    known = set(zip(pairs.drug1, pairs.drug2))
    ranked = drugs.sort_values("degree", ascending=False)

    rows = []
    for k in [25, 50, 100, 200, 400]:
        hit, tot = saturation(ranked.head(k).drug_id.tolist(), known)
        rows.append({"subset": f"top {k}", "k": k, "documented": hit,
                     "possible": tot, "saturation": hit / tot})
    for k in [100, 400]:
        hit, tot = saturation(ranked.tail(k).drug_id.tolist(), known)
        rows.append({"subset": f"bottom {k}", "k": k, "documented": hit,
                     "possible": tot, "saturation": hit / tot})

    df = pd.DataFrame(rows)
    df["saturation_pct"] = (df["saturation"] * 100).round(2)
    print(df[["subset", "documented", "possible", "saturation_pct"]].to_string(index=False))

    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "results" / "exp05_saturation.json").write_text(
        json.dumps({"n_drugs": int(len(drugs)), "n_pairs": int(len(pairs)),
                    "rows": rows}, indent=2))

    md = REPO / "paper" / "tables" / "table3_saturation.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "# Table 3. Saturation of the DrugBank DDI graph\n\n"
        "Among the top-K drugs by degree, the fraction of all possible pairs "
        "that is already a documented interaction. At K=25 there are no "
        "unobserved pairs at all, so no negative can be sampled there.\n\n"
        + df[["subset", "documented", "possible", "saturation_pct"]].to_markdown(index=False)
        + "\n")
    print(f"\nWrote {md}")


if __name__ == "__main__":
    main()
