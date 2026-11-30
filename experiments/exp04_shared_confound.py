"""
Experiment 4 -- Are ML errors and judge errors independent?

This is the paper's central test.

Ensembling an ML model with an LLM panel assumes the two arms carry independent
evidence, so that their errors partly cancel. Experiments 1 and 2 suggest they
instead share a confound: the ML model tracks drug interaction DEGREE, and the
judges track drug-NAME recognition, and both are proxies for the same latent
variable -- how well documented a drug pair is.

Three analyses:

A. Conditional independence.
   Fit  ml_correct ~ judge_correct + judge_confidence + log_degree
                     + judge_correct:log_degree
   If the judge terms lose significance once log_degree enters, the two arms are
   dependent THROUGH degree rather than independently informative. That is the
   claim. If the judge terms survive, the claim is false and override could be
   principled -- a result worth reporting either way.

B. Paired override accounting.
   What did the panel's departures from the ML prediction actually buy?
   Beneficial vs harmful overrides, with McNemar on the discordant cells. A net
   accuracy change of zero can conceal thirty fixes and thirty breakages.

C. Matched-coverage deferral.
   Does an agent-derived gate (panel disagreement, judge confidence) beat the
   ML model's OWN predicted probability at equal coverage? Any selective system
   looks good if it answers only easy cases; the comparison must hold coverage
   fixed. Reported as AURC plus risk at 50/70/90% coverage.

Requires exp02 to have been run first (reads its judge verdicts).

Run: ./venv/bin/python -I experiments/exp04_shared_confound.py [--pilot]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi.data import build_binary_dataset, make_splits, SplitSpec
from src.ddi.features import fingerprint_table, encode_pairs
from src.ddi.evaluate import (
    binary_metrics, bootstrap_ci, override_report,
    area_under_risk_coverage, risk_at_coverage, expected_calibration_error,
)
from experiments.exp02_blinded_judges import build_eval_set, load_env

from sklearn.ensemble import HistGradientBoostingClassifier

REPO = Path(__file__).resolve().parents[1]
SEED = 0


def train_ml(seed: int = SEED):
    """Train the baseline on the SAME split exp02's eval set was drawn from."""
    ds, drugs = build_binary_dataset(strategy="degree_matched", ratio=1.0, seed=seed)
    ds = make_splits(ds, drugs, SplitSpec(regime="cold_one", seed=seed))
    tr = ds[ds.split == "train"]
    if len(tr) > 60000:
        tr = tr.sample(n=60000, random_state=seed)

    fps = fingerprint_table(drugs)
    Xtr = encode_pairs(tr, fps)
    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, random_state=seed, early_stopping=True)
    clf.fit(Xtr, tr["y"].values)
    return clf, fps, drugs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--condition", default="named",
                    help="judge condition to analyse")
    ap.add_argument("--prompt", default="neutral")
    args = ap.parse_args()
    load_env()

    jpath = REPO / "results" / ("exp02_pilot.csv" if args.pilot else "exp02_full.csv")
    if not jpath.exists():
        raise SystemExit(f"missing {jpath}; run exp02 first")
    jd = pd.read_csv(jpath)
    if "prompt_variant" in jd.columns:
        jd = jd[jd.prompt_variant == args.prompt]
    jd = jd[jd.condition == args.condition]
    if len(jd) == 0:
        raise SystemExit(f"no judge rows for condition={args.condition} prompt={args.prompt}")

    n_eval = 40 if args.pilot else 300
    ev, (meta, info) = build_eval_set(n_eval)

    clf, fps, drugs = train_ml()
    Xev = encode_pairs(ev, fps)
    ml_prob = clf.predict_proba(Xev)[:, 1]
    ev = ev.copy()
    ev["ml_prob"] = ml_prob
    ev["ml_pred"] = (ml_prob >= 0.5).astype(int)

    # Panel: majority vote across models within the chosen condition/prompt.
    panel = (
        jd[jd.label.notna()]
        .groupby(["drug1", "drug2"])
        .agg(judge_vote=("label", "mean"),
             judge_conf=("confidence", "mean"),
             n_judges=("label", "size"))
        .reset_index()
    )
    panel["judge_pred"] = (panel["judge_vote"] >= 0.5).astype(int)
    panel["judge_disagreement"] = 1 - 2 * np.abs(panel["judge_vote"] - 0.5)

    df = ev.merge(panel, on=["drug1", "drug2"], how="inner")
    deg = dict(zip(drugs.drug_id, drugs.degree))
    df["log_degree"] = np.log1p(
        [min(deg.get(a, 0), deg.get(b, 0)) for a, b in zip(df.drug1, df.drug2)])
    df["ml_correct"] = (df.ml_pred == df.y).astype(int)
    df["judge_correct"] = (df.judge_pred == df.y).astype(int)

    print(f"\n=== n={len(df)} paired cases, condition={args.condition}, "
          f"prompt={args.prompt}, judges/pair={panel.n_judges.mean():.1f} ===")

    out = {"n": int(len(df)), "condition": args.condition, "prompt": args.prompt}

    # --- Baselines -------------------------------------------------------
    for name, pred, score in [
        ("ML", df.ml_pred.values, df.ml_prob.values),
        ("Judges", df.judge_pred.values, df.judge_vote.values),
    ]:
        m = binary_metrics(df.y.values, pred, score)
        lo, hi = bootstrap_ci(df.y.values, pred, "accuracy", n_boot=2000, seed=SEED)
        m["accuracy_ci"] = [lo, hi]
        out[name] = m
        print(f"{name:8s} acc={m['accuracy']:.3f} [{lo:.3f},{hi:.3f}] "
              f"mcc={m['mcc']:.3f} pos_rate={pred.mean():.3f}")

    # --- B. Override accounting -----------------------------------------
    rep = override_report(df.y.values, df.ml_pred.values, df.judge_pred.values)
    out["override"] = rep.as_dict()
    print(f"\n-- Override accounting (judges vs ML) --")
    print(f"  overrides: {rep.n_override}/{rep.n} ({rep.override_rate:.1%})")
    print(f"  beneficial={rep.beneficial}  harmful={rep.harmful}  "
          f"net={rep.net_benefit}  McNemar p={rep.mcnemar_p:.4f}")
    print(f"  precision of override = {rep.precision_of_override:.3f}")

    # --- A. Conditional independence ------------------------------------
    print(f"\n-- Conditional independence: ml_correct ~ judge + degree --")
    try:
        import statsmodels.formula.api as smf
        d = df.dropna(subset=["judge_conf"]).copy()
        models = {
            "judge_only": "ml_correct ~ judge_correct",
            "degree_only": "ml_correct ~ log_degree",
            "both": "ml_correct ~ judge_correct + log_degree",
            "interaction": "ml_correct ~ judge_correct * log_degree",
        }
        fits = {}
        for nm, formula in models.items():
            try:
                f = smf.logit(formula, data=d).fit(disp=0)
                fits[nm] = {
                    "llf": float(f.llf), "aic": float(f.aic),
                    "params": {k: float(v) for k, v in f.params.items()},
                    "pvalues": {k: float(v) for k, v in f.pvalues.items()},
                }
                jp = f.pvalues.get("judge_correct")
                print(f"  {nm:12s} AIC={f.aic:7.2f}" +
                      (f"  p(judge_correct)={jp:.4f}" if jp is not None else ""))
            except Exception as e:
                print(f"  {nm:12s} FAILED: {type(e).__name__}: {e}")
        out["conditional_independence"] = fits
    except ImportError:
        print("  statsmodels unavailable")

    # --- C. Matched-coverage deferral -----------------------------------
    print(f"\n-- Matched-coverage deferral (lower risk is better) --")
    gates = {
        "ml_confidence": np.abs(df.ml_prob.values - 0.5) * 2,
        "judge_confidence": df.judge_conf.fillna(0.5).values,
        "judge_agreement": 1 - df.judge_disagreement.values,
        "random": np.random.default_rng(SEED).random(len(df)),
    }
    cov_rows = []
    for gname, conf in gates.items():
        aurc = area_under_risk_coverage(df.y.values, df.ml_pred.values, conf)
        r = {g: risk_at_coverage(df.y.values, df.ml_pred.values, conf, g)
             for g in (0.5, 0.7, 0.9)}
        cov_rows.append({"gate": gname, "aurc": aurc, **{f"risk@{k}": v for k, v in r.items()}})
        print(f"  {gname:18s} AURC={aurc:.4f}  "
              + "  ".join(f"risk@{k:.0%}={v:.3f}" for k, v in r.items()))
    out["deferral"] = cov_rows

    ece = expected_calibration_error(df.y.values, df.ml_prob.values)
    out["ml_ece"] = ece
    print(f"\n  ML expected calibration error = {ece:.4f}")

    rpath = REPO / "results" / ("exp04_pilot.json" if args.pilot else "exp04.json")
    rpath.write_text(json.dumps(out, indent=2, default=str))
    df.to_csv(REPO / "results" / ("exp04_pilot_cases.csv" if args.pilot else "exp04_cases.csv"),
              index=False)
    print(f"\nWrote {rpath}")


if __name__ == "__main__":
    main()
