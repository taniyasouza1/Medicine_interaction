"""
DDI dataset construction with explicit, auditable negative sampling.

Why this module exists
----------------------
TDC's DrugBank DDI release contains 191,808 drug pairs across 86 interaction
types, and EVERY ROW IS A POSITIVE. There is no "no interaction" class. A model
trained on it cannot, by construction, predict the absence of an interaction.
Evaluating such a model on a binary task therefore measures an artifact, not
performance.

Any binary DDI benchmark must therefore manufacture negatives, and HOW it does
so determines what the benchmark actually measures.

The shortcut problem
--------------------
If negatives are drawn uniformly at random from the drug universe, then a drug's
*degree* (how many positive interactions it participates in) leaks the label:
hub drugs such as warfarin appear in thousands of positives but, under uniform
sampling, in proportionally few negatives. A classifier can then score a pair
using nothing but drug popularity and post a high AUROC while knowing no
chemistry at all.

We implement both samplers so the effect can be measured rather than assumed:

  'uniform'        -- the common (leaky) choice. Endpoints drawn uniformly.
  'degree_matched' -- endpoints drawn with probability proportional to their
                      positive degree, so the degree distribution of negatives
                      matches that of positives by construction and degree
                      carries no label information.

Interpretation caveat (important for the paper)
-----------------------------------------------
A sampled negative is an UNOBSERVED pair, not a pair demonstrated to be safe.
DrugBank records interactions that someone documented; absence of a record
conflates "no interaction" with "never studied". Every claim made on this
benchmark is therefore a claim about *documented* interaction status. This is a
limitation to state explicitly, not to paper over.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "DDI"


# --------------------------------------------------------------------------
# Positives
# --------------------------------------------------------------------------

def load_drugbank_positives(cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load TDC DrugBank DDI and reduce it to unique unordered positive pairs.

    Returns
    -------
    pairs : DataFrame[drug1, drug2, y, n_types, types]
        One row per unordered pair. ``drug1 < drug2`` lexicographically so that
        (A,B) and (B,A) collapse. ``y`` is always 1 here.
    drugs : DataFrame[drug_id, smiles, degree]
        The drug universe with canonical SMILES and positive degree.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pairs_path = DATA_DIR / "drugbank_positive_pairs.csv"
    drugs_path = DATA_DIR / "drugbank_drugs.csv"

    if cache and pairs_path.exists() and drugs_path.exists():
        return pd.read_csv(pairs_path), pd.read_csv(drugs_path)

    from tdc.multi_pred import DDI

    raw = DDI(name="DrugBank").get_data()

    # Drug universe: a drug may appear in either column; SMILES must agree.
    left = raw[["Drug1_ID", "Drug1"]].rename(columns={"Drug1_ID": "drug_id", "Drug1": "smiles"})
    right = raw[["Drug2_ID", "Drug2"]].rename(columns={"Drug2_ID": "drug_id", "Drug2": "smiles"})
    drugs = pd.concat([left, right]).drop_duplicates(subset=["drug_id"]).reset_index(drop=True)

    # Canonicalise the unordered pair.
    a = np.minimum(raw["Drug1_ID"].values, raw["Drug2_ID"].values)
    b = np.maximum(raw["Drug1_ID"].values, raw["Drug2_ID"].values)
    flat = pd.DataFrame({"drug1": a, "drug2": b, "type": raw["Y"].values})

    # A pair can carry several interaction types; keep them for the
    # type-classification arm but collapse to one binary row.
    grouped = (
        flat.groupby(["drug1", "drug2"])["type"]
        .agg(lambda s: sorted(set(s)))
        .reset_index()
    )
    grouped["n_types"] = grouped["type"].apply(len)
    grouped["types"] = grouped["type"].apply(lambda t: "|".join(map(str, t)))
    pairs = grouped[["drug1", "drug2", "n_types", "types"]].copy()
    pairs["y"] = 1

    deg = pd.concat([pairs["drug1"], pairs["drug2"]]).value_counts()
    drugs["degree"] = drugs["drug_id"].map(deg).fillna(0).astype(int)

    pairs.to_csv(pairs_path, index=False)
    drugs.to_csv(drugs_path, index=False)
    return pairs, drugs


# --------------------------------------------------------------------------
# Negatives
# --------------------------------------------------------------------------

def sample_negatives(
    pairs: pd.DataFrame,
    drugs: pd.DataFrame,
    strategy: str = "degree_matched",
    ratio: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Sample unobserved pairs as negatives.

    strategy='uniform'        endpoints uniform over the drug universe.
    strategy='degree_matched' endpoints proportional to positive degree.
    """
    rng = np.random.default_rng(seed)
    ids = drugs["drug_id"].to_numpy()
    n_target = int(len(pairs) * ratio)

    if strategy == "uniform":
        p = None
    elif strategy == "degree_matched":
        deg = drugs["degree"].to_numpy().astype(float)
        if deg.sum() == 0:
            raise ValueError("degree column is empty; load positives first")
        p = deg / deg.sum()
    else:
        raise ValueError(f"unknown strategy {strategy!r}")

    known = set(zip(pairs["drug1"], pairs["drug2"]))
    out: set[tuple[str, str]] = set()

    # Oversample in blocks and filter; far faster than rejection one at a time.
    while len(out) < n_target:
        need = n_target - len(out)
        block = max(need * 2, 10_000)
        xa = rng.choice(ids, size=block, p=p)
        xb = rng.choice(ids, size=block, p=p)
        lo = np.minimum(xa, xb)
        hi = np.maximum(xa, xb)
        for u, v in zip(lo, hi):
            if u == v:
                continue
            t = (u, v)
            if t in known or t in out:
                continue
            out.add(t)
            if len(out) >= n_target:
                break

    neg = pd.DataFrame(sorted(out), columns=["drug1", "drug2"])
    neg["n_types"] = 0
    neg["types"] = ""
    neg["y"] = 0
    return neg


def sample_negatives_edge_swap(
    pairs: pd.DataFrame,
    ratio: float = 1.0,
    seed: int = 0,
    swaps_per_edge: int = 10,
) -> pd.DataFrame:
    """Configuration-model negatives via degree-preserving double-edge swaps.

    Why this exists
    ---------------
    Measured result (experiments/exp01): 'degree_matched' sampling did NOT
    remove the popularity shortcut on cold-drug splits. A chemistry-free
    degree-only classifier still reached AUROC 0.705 there. The reason is that
    drawing the two endpoints INDEPENDENTLY with probability proportional to
    degree reproduces the marginal degree distribution but not the JOINT one:
    documented interactions are assortative (well-studied drugs are
    disproportionately studied against each other), and that correlation
    survives as usable signal.

    The fix is the standard configuration-model null. Repeatedly pick two edges
    (a,b) and (c,d) and rewire them to (a,d) and (c,b). Each swap leaves every
    node's degree EXACTLY unchanged while randomising who is connected to whom.
    After enough swaps the result is a uniform draw from graphs with the same
    degree sequence. Rewired edges absent from the original graph are negatives
    whose degree structure -- marginal and joint -- matches the positives by
    construction.

    A degree-only model should score ~0.5 AUROC against these. If it does not,
    the residual is something other than degree and must be investigated rather
    than assumed away.
    """
    rng = np.random.default_rng(seed)
    edges = list(zip(pairs["drug1"], pairs["drug2"]))
    original = set(edges)
    cur = [list(e) for e in edges]
    present = set(original)

    n_swaps = int(len(edges) * swaps_per_edge)
    m = len(cur)
    accepted = 0
    for _ in range(n_swaps):
        i, j = int(rng.integers(m)), int(rng.integers(m))
        if i == j:
            continue
        a, b = cur[i]
        c, d = cur[j]
        if len({a, b, c, d}) < 4:
            continue
        n1 = (a, d) if a < d else (d, a)
        n2 = (c, b) if c < b else (b, c)
        if n1 in present or n2 in present:
            continue
        o1 = (a, b) if a < b else (b, a)
        o2 = (c, d) if c < d else (d, c)
        present.discard(o1)
        present.discard(o2)
        present.add(n1)
        present.add(n2)
        cur[i] = list(n1)
        cur[j] = list(n2)
        accepted += 1

    candidates = sorted(present - original)
    n_target = int(len(pairs) * ratio)
    if len(candidates) > n_target:
        idx = rng.choice(len(candidates), size=n_target, replace=False)
        candidates = [candidates[k] for k in idx]
    print(f"[edge_swap] {accepted}/{n_swaps} swaps accepted, "
          f"{len(candidates)} negatives (target {n_target})")

    neg = pd.DataFrame(candidates, columns=["drug1", "drug2"])
    neg["n_types"] = 0
    neg["types"] = ""
    neg["y"] = 0
    return neg


def sample_negatives_stratum_matched(
    pairs: pd.DataFrame,
    drugs: pd.DataFrame,
    ratio: float = 1.0,
    seed: int = 0,
    n_bins: int = 12,
    oversample: int = 40,
) -> pd.DataFrame:
    """Negatives matched to positives on the JOINT degree distribution.

    Why a third sampler
    -------------------
    Two previous attempts left measurable degree leakage (experiments/exp01):

      degree_matched  endpoints drawn independently proportional to degree.
                      Matches the MARGINAL degree distribution only. Residual
                      degree-only AUROC 0.705 on cold_both.
      edge_swap       configuration-model rewiring. Preserves the degree
                      sequence exactly, but its rejection step ("skip if the
                      rewired edge already exists") fires MORE OFTEN for
                      high-degree drugs, so those pairs are rewired less and
                      end up under-represented among negatives. It also yielded
                      only 116,972 of 191,402 requested negatives. Residual
                      degree-only AUROC 0.661 on cold_both.

    Both failures share a cause: the degree distribution of the negatives was
    controlled indirectly, by an argument about the sampling process, and the
    argument leaked.

    This sampler controls it directly. Pairs are binned on
    (degree of lower-degree drug, degree of higher-degree drug) using quantile
    edges taken from the POSITIVES. For each bin we draw exactly as many
    negatives as there are positives. The joint degree histogram of the
    negatives then matches the positives' by construction, so a degree-only
    classifier is at chance (~0.5 AUROC) because the feature carries no
    information -- not because we argued it shouldn't.

    This is a matched case-control design. Bins that cannot be filled are
    reported as a shortfall rather than silently topped up from elsewhere,
    since topping up would reintroduce the imbalance.
    """
    rng = np.random.default_rng(seed)
    deg = dict(zip(drugs["drug_id"], drugs["degree"]))
    ids = drugs["drug_id"].to_numpy()
    degs = np.array([deg[i] for i in ids], dtype=float)

    def binner(lo, hi, edges_lo, edges_hi):
        return (np.digitize(lo, edges_lo), np.digitize(hi, edges_hi))

    pos_lo = np.array([min(deg[a], deg[b]) for a, b in zip(pairs.drug1, pairs.drug2)], float)
    pos_hi = np.array([max(deg[a], deg[b]) for a, b in zip(pairs.drug1, pairs.drug2)], float)
    q = np.linspace(0, 100, n_bins + 1)[1:-1]
    edges_lo = np.percentile(pos_lo, q)
    edges_hi = np.percentile(pos_hi, q)

    want: dict[tuple, int] = {}
    kl, kh = binner(pos_lo, pos_hi, edges_lo, edges_hi)
    for cell in zip(kl, kh):
        want[cell] = want.get(cell, 0) + 1
    want = {c: int(round(n * ratio)) for c, n in want.items()}

    known = set(zip(pairs.drug1, pairs.drug2))
    buckets: dict[tuple, list] = {c: [] for c in want}
    seen: set[tuple] = set()
    n_need = sum(want.values())

    # Draw candidate unobserved pairs uniformly, then keep only what each bin
    # still needs. Uniform proposals give the widest coverage of the grid.
    for _ in range(oversample):
        if all(len(buckets[c]) >= want[c] for c in want):
            break
        block = max(n_need, 200_000)
        xa = rng.choice(ids, size=block)
        xb = rng.choice(ids, size=block)
        da = np.array([deg[x] for x in xa], float)
        db = np.array([deg[x] for x in xb], float)
        lo_d, hi_d = np.minimum(da, db), np.maximum(da, db)
        bl, bh = binner(lo_d, hi_d, edges_lo, edges_hi)
        for u, v, c1, c2 in zip(xa, xb, bl, bh):
            if u == v:
                continue
            t = (u, v) if u < v else (v, u)
            if t in known or t in seen:
                continue
            cell = (c1, c2)
            b = buckets.get(cell)
            if b is None or len(b) >= want[cell]:
                continue
            b.append(t)
            seen.add(t)

    filled = sum(len(v) for v in buckets.values())
    short = [(c, want[c] - len(buckets[c])) for c in want if len(buckets[c]) < want[c]]
    print(f"[stratum_matched] {filled}/{n_need} negatives "
          f"({len(short)} of {len(want)} bins short)")

    rows = [t for v in buckets.values() for t in v]
    neg = pd.DataFrame(rows, columns=["drug1", "drug2"])
    neg["n_types"] = 0
    neg["types"] = ""
    neg["y"] = 0
    return neg


def build_binary_dataset(
    strategy: str = "degree_matched",
    ratio: float = 1.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positives + sampled negatives, shuffled."""
    pairs, drugs = load_drugbank_positives()
    if strategy == "edge_swap":
        neg = sample_negatives_edge_swap(pairs, ratio=ratio, seed=seed)
    elif strategy == "stratum_matched":
        neg = sample_negatives_stratum_matched(pairs, drugs, ratio=ratio, seed=seed)
    else:
        neg = sample_negatives(pairs, drugs, strategy=strategy, ratio=ratio, seed=seed)
    ds = pd.concat([pairs, neg], ignore_index=True)
    ds = ds.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return ds, drugs


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

@dataclass
class SplitSpec:
    regime: str          # 'random' | 'cold_one' | 'cold_both'
    seed: int
    frac_test: float = 0.2
    frac_valid: float = 0.1


def make_splits(ds: pd.DataFrame, drugs: pd.DataFrame, spec: SplitSpec) -> pd.DataFrame:
    """Add a 'split' column in {'train','valid','test'}.

    random     -- pairs partitioned at random. Both drugs are typically seen in
                  training. This is the standard setting and the easiest.
    cold_one   -- test pairs have exactly one drug never seen in training.
    cold_both  -- test pairs have BOTH drugs unseen. The hardest and the one
                  that matters for genuinely new compounds.

    Cold regimes partition the DRUG universe first, then assign pairs. Pairs
    that straddle the partition in a way the regime does not permit are dropped,
    so cold splits are smaller than random ones. That is expected and must be
    reported alongside results.
    """
    rng = np.random.default_rng(spec.seed)
    ds = ds.copy()

    if spec.regime == "random":
        n = len(ds)
        idx = rng.permutation(n)
        n_test = int(n * spec.frac_test)
        n_valid = int(n * spec.frac_valid)
        split = np.array(["train"] * n, dtype=object)
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_valid]] = "valid"
        ds["split"] = split
        return ds

    if spec.regime not in ("cold_one", "cold_both"):
        raise ValueError(f"unknown regime {spec.regime!r}")

    ids = drugs["drug_id"].to_numpy().copy()
    rng.shuffle(ids)
    n_held = int(len(ids) * spec.frac_test)
    n_held_v = int(len(ids) * spec.frac_valid)
    test_drugs = set(ids[:n_held])
    valid_drugs = set(ids[n_held:n_held + n_held_v])

    def label(r):
        d1, d2 = r.drug1, r.drug2
        in_test = (d1 in test_drugs) + (d2 in test_drugs)
        in_valid = (d1 in valid_drugs) + (d2 in valid_drugs)
        want = 2 if spec.regime == "cold_both" else 1
        if in_test == want and in_valid == 0:
            return "test"
        if in_valid == want and in_test == 0:
            return "valid"
        if in_test == 0 and in_valid == 0:
            return "train"
        return "drop"

    ds["split"] = [label(r) for r in ds.itertuples()]
    return ds[ds["split"] != "drop"].reset_index(drop=True)


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

def dataset_fingerprint(ds: pd.DataFrame) -> str:
    """Stable hash of the exact rows, for the reproducibility appendix."""
    key = (
        ds[["drug1", "drug2", "y"]]
        .sort_values(["drug1", "drug2"])
        .to_csv(index=False)
        .encode()
    )
    return hashlib.sha256(key).hexdigest()[:16]


def write_manifest(path: Path, **fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields, indent=2, default=str))
