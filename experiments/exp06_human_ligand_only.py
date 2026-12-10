"""
Experiment 6 -- Does the artifact generalise from DDI to DTI?

Finding 2 showed that DrugBank DDI benchmarks are dominated by drug degree
rather than chemistry, and that the confound is structural. The obvious
objection is that this is a DrugBank quirk. This experiment tests the same
class of artifact on a completely different task, dataset and community: the
"Human" compound-protein interaction benchmark of Liu et al.
(Bioinformatics 2015;31(12):i221), as distributed with cold-start splits by
DrugBAN (MIT licensed).

The control
-----------
A compound-protein interaction model is supposed to learn which COMPOUND binds
which PROTEIN. So we compare three feature sets:

    full          compound fingerprint + protein features
    ligand_only   compound fingerprint ONLY -- the protein is not shown
    protein_only  protein features ONLY -- the compound is not shown

A ligand-only model cannot in principle know whether a compound binds a
particular protein, because it is never told which protein. If it nonetheless
performs well, the benchmark is answering "is this compound a binder of
anything?" rather than "does this pair interact", and reported numbers on it
do not mean what they appear to.

Why this is expected to happen here: the Human dataset's negatives were chosen
by in-silico similarity screening -- compounds dissimilar to a protein's known
binders were assumed non-binders. That procedure makes compound identity nearly
determine the label.

Note on the negatives: they are NOT experimentally verified non-binders. The
correct description is "similarity-screened in-silico pseudo-negatives selected
under a converse-similarity assumption". Do not describe them as experimental.

Run: ./venv/bin/python -I experiments/exp06_human_ligand_only.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi.evaluate import binary_metrics, bootstrap_ci, bootstrap_score_ci

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingClassifier

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "DTI" / "human"
SEED = 0
N_BITS = 512
AA = "ACDEFGHIKLMNPQRSTVWY"


def ligand_features(smiles_list, n_bits=N_BITS):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            out[i] = gen.GetFingerprintAsNumPy(m).astype(np.float32)
    return out


def protein_features(seqs):
    """Amino-acid composition + dipeptide-lite: cheap but adequate as a control."""
    out = np.zeros((len(seqs), len(AA) + 1), dtype=np.float32)
    idx = {a: i for i, a in enumerate(AA)}
    for i, s in enumerate(seqs):
        if not isinstance(s, str) or not s:
            continue
        for ch in s:
            j = idx.get(ch)
            if j is not None:
                out[i, j] += 1.0
        out[i, :len(AA)] /= max(len(s), 1)
        out[i, len(AA)] = len(s) / 1000.0
    return out


def label_purity(df):
    """Fraction of rows whose compound appears with only one label."""
    g = df.groupby("SMILES")["Y"].nunique()
    pure = set(g[g == 1].index)
    return float(df.SMILES.isin(pure).mean()), int((g > 1).sum()), int(len(g))


def run_split(name, tr, te):
    rows = []
    feats = {
        "full": (np.hstack([ligand_features(tr.SMILES), protein_features(tr.Protein)]),
                 np.hstack([ligand_features(te.SMILES), protein_features(te.Protein)])),
        "ligand_only": (ligand_features(tr.SMILES), ligand_features(te.SMILES)),
        "protein_only": (protein_features(tr.Protein), protein_features(te.Protein)),
    }
    for fname, (Xtr, Xte) in feats.items():
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, random_state=SEED, early_stopping=True)
        clf.fit(Xtr, tr.Y.values)
        score = clf.predict_proba(Xte)[:, 1]
        pred = (score >= 0.5).astype(int)
        m = binary_metrics(te.Y.values, pred, score)
        lo, hi = bootstrap_ci(te.Y.values, pred, "accuracy", n_boot=2000, seed=SEED)
        m["auroc_ci"] = list(bootstrap_score_ci(te.Y.values, score, "auroc", n_boot=500, seed=SEED))
        m["auprc_ci"] = list(bootstrap_score_ci(te.Y.values, score, "auprc", n_boot=500, seed=SEED))
        m.update(split=name, features=fname, accuracy_ci=[lo, hi],
                 n_train=len(tr), n_test=len(te))
        rows.append(m)
        print(f"  {name:8s} {fname:13s} acc={m['accuracy']:.3f} "
              f"auroc={m.get('auroc', float('nan')):.3f} "
              f"auprc={m.get('auprc', float('nan')):.3f} mcc={m['mcc']:.3f}")
    return rows


def main():
    full = pd.read_csv(DATA / "full.csv")
    print(f"Human dataset: {len(full)} rows, {full.SMILES.nunique()} compounds, "
          f"{full.Protein.nunique()} proteins, pos_rate={full.Y.mean():.3f}")
    dup = len(full) - len(full.drop_duplicates(subset=["SMILES", "Protein"]))
    print(f"duplicate (compound, protein) rows: {dup} ({dup/len(full):.1%})")
    purity, n_mixed, n_cmpd = label_purity(full)
    print(f"label purity: {purity:.2%} of rows have a compound that appears "
          f"with ONE label only; {n_mixed}/{n_cmpd} compounds appear in both classes")

    all_rows = []
    for split in ["random", "cold"]:
        tr = pd.read_csv(DATA / split / "train.csv")
        te = pd.read_csv(DATA / split / "test.csv")
        print(f"\n[{split}] train={len(tr)} test={len(te)} "
              f"test_pos_rate={te.Y.mean():.3f}")
        all_rows += run_split(split, tr, te)

        # Leakage control: drop duplicate rows, and drop test rows whose exact
        # (compound, protein) pair also occurs in train. The original rows
        # above are kept so earlier numbers stay comparable.
        key = lambda d: list(zip(d.SMILES, d.Protein))
        tr_d = tr.drop_duplicates(["SMILES", "Protein"])
        te_d = te.drop_duplicates(["SMILES", "Protein"])
        seen = set(key(tr_d))
        te_d = te_d[[k not in seen for k in key(te_d)]]
        print(f"[{split}_dedup] train={len(tr_d)} test={len(te_d)} "
              f"(removed {len(te) - len(te_d)} test rows)")
        all_rows += run_split(f"{split}_dedup", tr_d, te_d)

    out = {
        "n_rows": int(len(full)), "n_compounds": int(full.SMILES.nunique()),
        "n_proteins": int(full.Protein.nunique()),
        "duplicate_rows": int(dup),
        "label_purity_row_fraction": purity,
        "compounds_in_both_classes": n_mixed,
        "results": all_rows,
    }
    (REPO / "results" / "exp06_human_ligand_only.json").write_text(
        json.dumps(out, indent=2, default=str))

    df = pd.DataFrame(all_rows)
    piv = df.pivot_table(index="split", columns="features",
                         values=["auroc", "auprc", "mcc"]).round(3)
    md = REPO / "paper" / "tables" / "table4_human_ligand_only.md"
    md.write_text(
        "# Table 4. Human CPI benchmark: ligand-only control\n\n"
        "`ligand_only` is never shown the protein, so it cannot know whether a "
        "compound binds that particular target. Its AUROC measures how far the "
        "benchmark is decided by compound identity alone.\n\n"
        f"Label purity: {purity:.2%} of rows carry a compound that appears with "
        f"only one label ({n_mixed} of {n_cmpd} compounds appear in both classes).\n\n"
        + piv.to_markdown() + "\n")
    print(f"\n{piv.to_string()}\n\nWrote {md}")


if __name__ == "__main__":
    main()
