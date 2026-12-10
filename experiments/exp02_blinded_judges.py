"""
Experiment 2 -- Is LLM judge competence at DDI mediated by drug identity?

Hypothesis
----------
H1. Judges perform well above chance in the `named` condition.
H2. Performance degrades substantially in `blinded` (SMILES only).
H3. `pseudonymised` tracks `blinded`, not `named` -- confirming the drop is
    caused by withheld IDENTITY and not by a missing prompt field.

If H1-H3 hold, reported agentic DDI performance is substantially a measure of
recall over documented drug pairs, and the override capability does not
transfer to novel compounds -- precisely the setting where a trained structural
model cannot help either and where an override would be most valuable.

Evaluation set
--------------
Drawn from the DEGREE-MATCHED sampler (so popularity does not leak the label)
and stratified by drug degree so that well-documented and obscure drugs are
represented in known proportion. Degree is the proxy for how likely a pair is
to appear in pretraining data; it is the moderator variable for the whole
analysis.

Only drugs with a PubChem-resolved name are eligible, because the `named`
condition is undefined without one. The resolution rate is reported.

Cost control
------------
--pilot runs a small grid to validate the pipeline. All calls are cached by
(model, prompt) hash, so scaling up never re-pays for completed work.

Run:
    ./venv/bin/python -I experiments/exp02_blinded_judges.py --pilot
    ./venv/bin/python -I experiments/exp02_blinded_judges.py --n 300
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi.data import build_binary_dataset, make_splits, SplitSpec
from src.ddi.names import build_name_table, pseudonym
from src.ddi.judges import ask_judge, CONDITIONS, PROMPTS
from src.ddi.evaluate import binary_metrics, bootstrap_ci

REPO = Path(__file__).resolve().parents[1]
SEED = 0

PILOT_MODELS = ["gpt-5.2"]
# Four independent model families. Two variants from one vendor are close to
# one vote under the correlated-error literature; Qwen and Gemma are
# independent of each other and of GPT/Claude in training corpus and lineage.
FULL_MODELS = ["gpt-5.2", "claude-sonnet-5-5", "claude-haiku-5-5",
               "qwen3-coder-next:latest", "gemma4:26b"]


def load_env():
    """Read .env without adding a dependency; never print values."""
    p = REPO / ".env"
    if not p.exists():
        return
    import os
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def build_eval_set(n: int, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Stratified, name-resolved evaluation pairs from a cold-drug test split."""
    ds, drugs = build_binary_dataset(strategy="degree_matched", ratio=1.0, seed=seed)
    ds = make_splits(ds, drugs, SplitSpec(regime="cold_one", seed=seed))
    te = ds[ds.split == "test"]

    # Candidate pool, balanced by label.
    rng = np.random.default_rng(seed)
    pool = pd.concat([
        te[te.y == 1].sample(n=min(len(te[te.y == 1]), n * 4), random_state=seed),
        te[te.y == 0].sample(n=min(len(te[te.y == 0]), n * 4), random_state=seed),
    ])

    # Resolve names only for drugs we might actually use -- PubChem is rate
    # limited and the full 1,706-drug sweep is unnecessary here.
    needed = sorted(set(pool.drug1) | set(pool.drug2))
    sub = drugs[drugs.drug_id.isin(needed)].reset_index(drop=True)
    print(f"[exp02] resolving names for {len(sub)} drugs (cached after first run)")
    named = build_name_table(sub)
    name_map = dict(zip(named.drug_id, named.name))
    deg_map = dict(zip(drugs.drug_id, drugs.degree))

    ok = {d for d, nm in name_map.items() if isinstance(nm, str) and nm.strip()}
    pool = pool[pool.drug1.isin(ok) & pool.drug2.isin(ok)]

    # Balanced draw.
    half = n // 2
    pos = pool[pool.y == 1].sample(n=min(half, len(pool[pool.y == 1])), random_state=seed)
    neg = pool[pool.y == 0].sample(n=min(n - len(pos), len(pool[pool.y == 0])), random_state=seed)
    ev = pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    smiles_map = dict(zip(drugs.drug_id, drugs.smiles))
    meta = {
        "name_resolution_rate": float(len(ok) / len(sub)) if len(sub) else 0.0,
        "n_candidates": int(len(pool)),
        "n_eval": int(len(ev)),
        "pos_rate": float(ev.y.mean()) if len(ev) else 0.0,
    }
    info = {"name": name_map, "smiles": smiles_map, "degree": deg_map}
    return ev, (meta, info)


def drug_record(drug_id: str, info: dict) -> dict:
    return {
        "drug_id": drug_id,
        "smiles": info["smiles"].get(drug_id),
        "name": info["name"].get(drug_id),
        "pseudonym": pseudonym(drug_id),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--models", default="", help="comma-separated subset to run")
    ap.add_argument("--out", default="", help="suffix for output files")
    ap.add_argument("--prompts", default="conservative,neutral,balanced_prior",
                    help="comma-separated prompt variants to sweep")
    ap.add_argument("--temperature", type=float, default=None,
                    help="pin sampling temperature on every backend. Omitted, "
                         "hosted models use the provider default and ollama uses "
                         "0.0, which is how the committed results were produced. "
                         "Setting it changes the cache key, so hosted arms are "
                         "re-called rather than reusing draws at another "
                         "temperature.")
    args = ap.parse_args()

    load_env()
    n = 40 if args.pilot else args.n
    models = PILOT_MODELS if args.pilot else FULL_MODELS
    if args.models:
        models = [m.strip() for m in args.models.split(',') if m.strip()]
    variants = [v.strip() for v in args.prompts.split(',') if v.strip()]
    for v in variants:
        if v not in PROMPTS:
            raise SystemExit(f'unknown prompt variant: {v}')

    ev, (meta, info) = build_eval_set(n)
    print(f"[exp02] eval set: {meta}")
    if len(ev) == 0:
        print("[exp02] empty eval set -- aborting")
        return

    records = []
    total = len(ev) * len(models) * len(CONDITIONS) * len(variants)
    done = 0
    for model in models:
      for variant in variants:
        for condition in CONDITIONS:
            for r in ev.itertuples():
                d1 = drug_record(r.drug1, info)
                d2 = drug_record(r.drug2, info)
                v = ask_judge(model, condition, d1, d2, prompt_variant=variant,
                              temperature=args.temperature)
                records.append({
                    **v.as_dict(),
                    "y_true": int(r.y),
                    "degree1": info["degree"].get(r.drug1, 0),
                    "degree2": info["degree"].get(r.drug2, 0),
                })
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{total} calls")
            print(f"[exp02] finished {model} / {variant} / {condition}")

    df = pd.DataFrame(records)
    sfx = args.out or ("pilot" if args.pilot else "full")
    raw_path = REPO / "results" / f"exp02_{sfx}.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["raw"]).to_csv(raw_path, index=False)

    # --- Analysis -------------------------------------------------------
    rows = []
    for (model, variant, condition), g in df.groupby(["model", "prompt_variant", "condition"]):
        parsed = g[g.label.notna()]
        unparse = len(g) - len(parsed)
        if len(parsed) == 0:
            continue
        m = binary_metrics(parsed.y_true.values, parsed.label.values.astype(int))
        lo, hi = bootstrap_ci(parsed.y_true.values, parsed.label.values.astype(int),
                              "accuracy", n_boot=2000, seed=SEED)
        m.update(model=model, prompt_variant=variant, condition=condition,
                 accuracy_ci_low=lo, accuracy_ci_high=hi,
                 unparseable=unparse,
                 mean_confidence=float(parsed.confidence.dropna().mean())
                 if parsed.confidence.notna().any() else None,
                 positive_rate=float(parsed.label.mean()))
        rows.append(m)

    summary = pd.DataFrame(rows)
    out = REPO / "results" / f"exp02_{sfx}_summary.json"
    meta = {**meta, "temperature": args.temperature,
            "models": models, "prompt_variants": variants}
    out.write_text(json.dumps({"meta": meta, "results": rows}, indent=2))

    cols = ["model", "prompt_variant", "condition", "n", "accuracy", "accuracy_ci_low",
            "accuracy_ci_high", "f1", "mcc", "positive_rate", "unparseable"]
    print("\n" + summary[cols].round(3).to_string(index=False))

    tbl = REPO / "paper" / "tables" / f"table2_blinding_{sfx}.md"
    tbl.parent.mkdir(parents=True, exist_ok=True)
    tbl.write_text(
        "# Table 2. Judge accuracy by blinding condition\n\n"
        f"Evaluation set: {meta}\n\n"
        + summary[cols].round(3).to_markdown(index=False) + "\n"
    )
    print(f"\nWrote {raw_path}\nWrote {out}\nWrote {tbl}")


if __name__ == "__main__":
    main()
