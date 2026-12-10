"""Metrics, confidence intervals, and selective-prediction curves.

Two principles enforced here, both of which the preliminary NeuroSAN work
violated and which reviewers will check:

1. No point estimate without an interval. On 25 examples, one flipped label
   moves accuracy by four points; reporting "52% vs 40%" without intervals
   invites a conclusion the data cannot support. Every headline number here
   carries a bootstrap CI.

2. Override claims need PAIRED comparison. Whether agents help is not a
   question about two independent accuracies -- it is a question about what
   happens to the SAME cases. We therefore compute beneficial/harmful override
   rates and McNemar's test on the discordant pairs, not a difference of means.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    confusion_matrix,
)


# --------------------------------------------------------------------------
# Point metrics
# --------------------------------------------------------------------------

def binary_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if y_score is not None and len(set(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
        out["auprc"] = float(average_precision_score(y_true, y_score))
    return out


def bootstrap_ci(y_true, y_pred, metric: str = "accuracy",
                 n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for a metric computed from hard predictions.

    Ranking metrics are rejected rather than silently mishandled: they need
    scores, not labels, and `binary_metrics` does not return them when no score
    is supplied. Use `bootstrap_score_ci` for those.
    """
    if metric in ("auroc", "auprc"):
        raise ValueError(
            f"{metric} needs scores, not hard predictions; use bootstrap_score_ci")
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        if len(set(yt)) < 2 and metric == "mcc":
            continue
        vals.append(binary_metrics(yt, yp)[metric])
    vals = np.array(vals)
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def bootstrap_score_ci(y_true, y_score, metric: str = "auroc",
                       n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for a ranking metric ('auroc' or 'auprc').

    Resamples test rows with replacement; resamples containing a single class
    are skipped because the metric is undefined there.
    """
    fn = {"auroc": roc_auc_score, "auprc": average_precision_score}[metric]
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(set(yt)) < 2:
            continue
        vals.append(fn(yt, y_score[idx]))
    vals = np.array(vals)
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


# --------------------------------------------------------------------------
# Paired comparison -- the heart of the override question
# --------------------------------------------------------------------------

@dataclass
class OverrideReport:
    n: int
    n_override: int
    override_rate: float
    beneficial: int       # ML wrong -> system right
    harmful: int          # ML right -> system wrong
    neutral_both_right: int
    neutral_both_wrong: int
    net_benefit: int      # beneficial - harmful
    mcnemar_p: float
    precision_of_override: float  # of overrides made, fraction that helped

    def as_dict(self):
        return asdict(self)


def override_report(y_true, ml_pred, sys_pred) -> OverrideReport:
    """Quantify what a system's departures from the ML baseline actually bought.

    An "override" is any case where the system's label differs from the ML
    model's. Beneficial overrides fix an ML error; harmful ones break an ML
    success. The headline accuracy difference is the net of these two and hides
    which is happening -- a system can post identical accuracy while fixing
    thirty cases and breaking thirty others, which is not the same system.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    y_true = np.asarray(y_true)
    ml = np.asarray(ml_pred)
    sy = np.asarray(sys_pred)

    ml_ok = ml == y_true
    sy_ok = sy == y_true
    changed = ml != sy

    beneficial = int(np.sum(changed & ~ml_ok & sy_ok))
    harmful = int(np.sum(changed & ml_ok & ~sy_ok))
    both_right = int(np.sum(ml_ok & sy_ok))
    both_wrong = int(np.sum(~ml_ok & ~sy_ok))

    # McNemar on the discordant cells (ML right/system wrong vs the reverse).
    table = [[both_right, harmful], [beneficial, both_wrong]]
    try:
        p = float(mcnemar(table, exact=(beneficial + harmful) < 25).pvalue)
    except Exception:
        p = float("nan")

    n_ov = int(changed.sum())
    return OverrideReport(
        n=int(len(y_true)),
        n_override=n_ov,
        override_rate=float(n_ov / len(y_true)) if len(y_true) else 0.0,
        beneficial=beneficial,
        harmful=harmful,
        neutral_both_right=both_right,
        neutral_both_wrong=both_wrong,
        net_benefit=beneficial - harmful,
        mcnemar_p=p,
        precision_of_override=float(beneficial / n_ov) if n_ov else float("nan"),
    )


# --------------------------------------------------------------------------
# Selective prediction
# --------------------------------------------------------------------------

def risk_coverage_curve(y_true, y_pred, confidence):
    """Risk (error rate) as a function of coverage, ordering by confidence.

    This is how a deferral system should be judged. A gate is only useful if,
    at equal coverage, it achieves lower risk than simply trusting the base
    model's own confidence. Reporting abstention accuracy without the matched
    coverage comparison proves nothing: any system can look accurate by
    answering only the easy cases.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    conf = np.asarray(confidence, dtype=float)

    order = np.argsort(-conf)              # most confident first
    err = (y_pred != y_true).astype(float)[order]
    cum_err = np.cumsum(err)
    k = np.arange(1, len(err) + 1)
    return k / len(err), cum_err / k        # coverage, risk


def area_under_risk_coverage(y_true, y_pred, confidence) -> float:
    """Lower is better. Summarises the whole risk-coverage curve in one number."""
    cov, risk = risk_coverage_curve(y_true, y_pred, confidence)
    # np.trapz was removed in NumPy 2.0 in favour of np.trapezoid.
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(risk, cov))


def risk_at_coverage(y_true, y_pred, confidence, coverage: float) -> float:
    cov, risk = risk_coverage_curve(y_true, y_pred, confidence)
    i = int(np.searchsorted(cov, coverage))
    i = min(i, len(risk) - 1)
    return float(risk[i])


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE. A judge that says '90% confident' should be right 90% of the time."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= 0.5).astype(int)
    correct = (pred == y_true).astype(float)
    conf = np.where(prob >= 0.5, prob, 1 - prob)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)
