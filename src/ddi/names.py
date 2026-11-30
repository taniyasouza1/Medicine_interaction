"""Resolve DrugBank IDs to common drug names via PubChem.

Why this is needed
------------------
TDC's DrugBank DDI release ships DrugBank accession numbers (DB00460) and
SMILES, but no human-readable names. The contamination experiment turns
entirely on the contrast between a judge that can see "warfarin" and one that
can see only the structure, so names are not optional here -- they are the
independent variable.

We resolve SMILES -> PubChem CID -> preferred title. Results are cached to disk
so the network is hit once. Failures are recorded rather than silently dropped:
a drug with no resolvable name must be EXCLUDED from the blinding experiment,
not quietly treated as blinded, or the conditions stop being comparable.

Rate limit: PubChem permits 5 requests/second. We stay under it.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "data" / "DDI" / "name_cache.json"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
# Generic client string: do not put user or project identity in outbound headers.
HEADERS = {"User-Agent": "ddi-research-script/1.0"}
SLEEP = 0.22  # ~4.5 req/s


def _get(url: str, timeout: int = 20) -> str | None:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()
    except Exception:
        return None


def _load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=0))


def resolve_name(smiles: str, cache: dict) -> str | None:
    """SMILES -> PubChem preferred compound title, or None."""
    if smiles in cache:
        return cache[smiles]

    enc = urllib.parse.quote(smiles, safe="")
    body = _get(f"{PUBCHEM}/compound/smiles/{enc}/property/Title/JSON")
    time.sleep(SLEEP)

    name = None
    if body:
        try:
            props = json.loads(body)["PropertyTable"]["Properties"]
            if props:
                name = props[0].get("Title")
        except Exception:
            name = None

    cache[smiles] = name
    return name


def build_name_table(drugs: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """Add a 'name' column. Prints a resolution-rate summary.

    The resolution rate belongs in the paper: if only 70% of drugs resolve, the
    blinding experiment runs on a 70% subset and that subset is not random
    (obscure compounds fail more often), which is a selection effect to declare.
    """
    cache = _load_cache()
    rows = drugs if limit is None else drugs.head(limit)
    names = []
    try:
        for i, smiles in enumerate(rows["smiles"]):
            names.append(resolve_name(smiles, cache) if isinstance(smiles, str) else None)
            if (i + 1) % 100 == 0:
                _save_cache(cache)
                print(f"[names] {i + 1}/{len(rows)} resolved so far")
    finally:
        _save_cache(cache)

    out = rows.copy()
    out["name"] = names
    n_ok = out["name"].notna().sum()
    print(f"[names] resolved {n_ok}/{len(out)} ({n_ok / len(out):.1%})")
    return out


def pseudonym(drug_id: str) -> str:
    """Stable, meaningless identifier for the pseudonymised condition.

    Must be deterministic so the same drug carries the same label across pairs
    -- the judge should be able to reason about 'the same compound appearing
    twice' without being able to recall which compound it is.

    Uses hashlib, NOT the builtin hash(): Python randomises string hashing per
    process unless PYTHONHASHSEED is fixed, which would silently make the
    pseudonymised condition non-reproducible across runs.
    """
    h = int(hashlib.sha256(drug_id.encode()).hexdigest()[:8], 16) % 10000
    letter = chr(ord("A") + (h % 26))
    return f"Compound {letter}-{h:04d}"
