"""Molecular featurisation for drug pairs.

Pair representations must be ORDER-INVARIANT: the interaction between A and B
is the same fact as the interaction between B and A, so f(A,B) must equal
f(B,A). Plain concatenation [fp_A | fp_B] violates this and lets a model learn
spurious order effects.

We use the standard symmetric link-prediction encoding:

    pair(A, B) = [ fp_A + fp_B  ,  fp_A * fp_B ]

The sum counts substructures present in either molecule; the Hadamard product
(bitwise AND on binary fingerprints) marks substructures present in both. Both
are symmetric.

A deliberately impoverished 'degree only' featuriser is also provided. It knows
nothing about chemistry -- only how many documented interactions each drug has.
Its score is the measuring stick for how much of a reported DDI result is
explained by drug popularity rather than molecular content.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

N_BITS = 512
RADIUS = 2  # ECFP4


def fingerprint_table(drugs: pd.DataFrame, n_bits: int = N_BITS) -> dict[str, np.ndarray]:
    """drug_id -> ECFP4 bit vector. Unparseable SMILES yield an all-zero vector."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=n_bits)
    table: dict[str, np.ndarray] = {}
    n_failed = 0
    for drug_id, smiles in zip(drugs["drug_id"], drugs["smiles"]):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            table[drug_id] = np.zeros(n_bits, dtype=np.float32)
            n_failed += 1
            continue
        arr = np.frombuffer(
            gen.GetFingerprintAsNumPy(mol).astype(np.uint8).tobytes(), dtype=np.uint8
        ).astype(np.float32)
        table[drug_id] = arr
    if n_failed:
        print(f"[features] {n_failed}/{len(drugs)} SMILES failed to parse -> zero vectors")
    return table


def encode_pairs(ds: pd.DataFrame, fps: dict[str, np.ndarray]) -> np.ndarray:
    """Symmetric pair encoding, shape (n, 2 * n_bits), float32."""
    n_bits = len(next(iter(fps.values())))
    out = np.zeros((len(ds), 2 * n_bits), dtype=np.float32)
    for i, (d1, d2) in enumerate(zip(ds["drug1"], ds["drug2"])):
        a = fps[d1]
        b = fps[d2]
        out[i, :n_bits] = a + b
        out[i, n_bits:] = a * b
    return out


def encode_degree_only(ds: pd.DataFrame, degree: dict[str, int]) -> np.ndarray:
    """Chemistry-free control features: symmetric functions of drug degree.

    If a model built on these alone performs well, the benchmark is leaking the
    label through drug popularity and any headline number on it is suspect.
    """
    d1 = np.array([degree.get(x, 0) for x in ds["drug1"]], dtype=np.float32)
    d2 = np.array([degree.get(x, 0) for x in ds["drug2"]], dtype=np.float32)
    lo = np.minimum(d1, d2)
    hi = np.maximum(d1, d2)
    return np.column_stack(
        [lo, hi, lo + hi, lo * hi, np.log1p(lo), np.log1p(hi), np.log1p(lo * hi)]
    ).astype(np.float32)
