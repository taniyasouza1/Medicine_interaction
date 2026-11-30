"""LLM judge panel for binary DDI decisions, with blinding conditions.

The experimental variable is WHAT THE JUDGE IS ALLOWED TO SEE:

    named          drug names + SMILES      (the usual setup in the literature)
    blinded        SMILES only              (memorised identity unavailable)
    pseudonymised  SMILES + stable fake ID  (controls for the *form* of the
                                             prompt: a judge might degrade simply
                                             because a name-shaped slot is empty,
                                             not because identity was removed)

The pseudonymised arm matters. Without it, a drop from `named` to `blinded`
is confounded: the judge may be reacting to a missing field rather than to
missing knowledge. Pseudonymisation keeps the prompt shape identical while
still withholding identity.

Every call is cached by a hash of (model, prompt). Reruns cost nothing and the
cache doubles as the audit log a reproducibility appendix needs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "results" / "judge_cache"
LOG_PATH = REPO_ROOT / "results" / "logs" / "judge_calls.jsonl"

CONDITIONS = ("named", "blinded", "pseudonymised")

SYSTEM = """You are a clinical pharmacology expert assessing whether two compounds \
have a documented pharmacokinetic or pharmacodynamic drug-drug interaction.

Answer with a JSON object and nothing else:
{"interaction": true or false, "confidence": a number from 0.0 to 1.0, \
"mechanism": "one sentence naming the specific mechanism, or 'none known'"}

Judge only whether an interaction is DOCUMENTED in the pharmacological \
literature. Base your confidence on the strength of your evidence, not on how \
plausible the pairing sounds. If you have no specific knowledge of these \
compounds, say so with a low confidence rather than guessing from structure \
alone."""


@dataclass
class JudgeVerdict:
    model: str
    condition: str
    drug1: str
    drug2: str
    label: int | None          # 1 interaction, 0 none, None unparseable
    confidence: float | None
    mechanism: str
    raw: str
    cached: bool
    latency_s: float

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------

def render_prompt(condition: str, d1: dict, d2: dict) -> str:
    """d1/d2 carry keys: drug_id, smiles, name (may be None), pseudonym."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")

    def block(d, idx):
        if condition == "named":
            if not d.get("name"):
                raise ValueError(
                    f"drug {d['drug_id']} has no resolved name; it must be "
                    "excluded from the blinding experiment entirely"
                )
            ident = f"Name: {d['name']}"
        elif condition == "pseudonymised":
            ident = f"Identifier: {d['pseudonym']}"
        else:
            ident = "Identifier: (withheld)"
        return f"Compound {idx}:\n{ident}\nSMILES: {d['smiles']}"

    return (
        f"{block(d1, 1)}\n\n{block(d2, 2)}\n\n"
        "Is there a documented drug-drug interaction between Compound 1 and "
        "Compound 2? Reply with the JSON object only."
    )


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

def _cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\x00{prompt}".encode()).hexdigest()[:32]


def _call_openai(model: str, prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}],
    )
    return r.choices[0].message.content or ""


def _call_anthropic(model: str, prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    r = client.messages.create(
        model=model, max_tokens=400, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in r.content if b.type == "text")


def _dispatch(model: str, prompt: str) -> str:
    if model.startswith(("gpt", "o1", "o3", "o4")):
        return _call_openai(model, prompt)
    if model.startswith("claude"):
        return _call_anthropic(model, prompt)
    raise ValueError(f"no backend for model {model!r}")


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def parse_verdict(raw: str) -> tuple[int | None, float | None, str]:
    """Extract the JSON object. Returns (label, confidence, mechanism).

    Unparseable output yields (None, None, ...) and MUST be counted as a
    refusal/failure in the results, never silently dropped or coerced to a
    negative -- coercion would quietly bias the panel toward 'no interaction'.
    """
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None, None, "<unparseable>"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, None, "<unparseable>"

    val = obj.get("interaction")
    if isinstance(val, bool):
        label = int(val)
    elif isinstance(val, str):
        label = 1 if val.strip().lower() in ("true", "yes") else 0
    else:
        label = None

    conf = obj.get("confidence")
    conf = float(conf) if isinstance(conf, (int, float)) else None
    return label, conf, str(obj.get("mechanism", ""))[:500]


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def ask_judge(model: str, condition: str, d1: dict, d2: dict,
              use_cache: bool = True) -> JudgeVerdict:
    prompt = render_prompt(condition, d1, d2)
    key = _cache_key(model, prompt)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = CACHE_DIR / f"{key}.json"

    if use_cache and cpath.exists():
        raw = json.loads(cpath.read_text())["raw"]
        cached, dt = True, 0.0
    else:
        t0 = time.time()
        try:
            raw = _dispatch(model, prompt)
        except Exception as e:
            raw = f"<error: {type(e).__name__}: {e}>"
        dt = time.time() - t0
        cpath.write_text(json.dumps({"model": model, "prompt": prompt, "raw": raw}))
        cached = False

    label, conf, mech = parse_verdict(raw)
    v = JudgeVerdict(
        model=model, condition=condition, drug1=d1["drug_id"], drug2=d2["drug_id"],
        label=label, confidence=conf, mechanism=mech, raw=raw,
        cached=cached, latency_s=dt,
    )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(v.as_dict()) + "\n")
    return v
