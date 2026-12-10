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

Every call is cached by a hash of (model, system prompt, user prompt, sampling
settings). Reruns cost nothing and the cache doubles as the audit log a
reproducibility appendix needs.

Sampling settings (declare these in the paper)
----------------------------------------------
The ollama backend pins temperature=0. The OpenAI and Anthropic backends
historically used each provider's DEFAULT temperature, so the committed panel
results are NOT sampled on like terms across arms, and the hosted arms are a
single draw from a non-zero-temperature distribution.

`temperature=None` (the default) preserves that behaviour and keeps every
existing cache entry valid. Passing an explicit temperature pins all backends to
it and changes the cache key, so a run at `--temperature 0` re-calls the hosted
models rather than reusing draws taken at a different temperature. That is the
point: reusing them would silently mix sampling regimes within one arm.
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

_FORMAT = """Answer with a JSON object and nothing else:
{"interaction": true or false, "confidence": a number from 0.0 to 1.0, \
"mechanism": "one sentence naming the specific mechanism, or 'none known'"}"""

# ---------------------------------------------------------------------------
# Prompt variants -- a measured variable, not a fixed choice.
#
# The pilot run (results/exp02_pilot.csv) exposed this as load-bearing. Under
# the 'conservative' prompt the judge answered "interaction" 3 times in 40 in
# the named condition and ZERO times in 40 in both blinded conditions, on a set
# that is 50% positive. An accuracy of 0.500 there is a constant predictor, not
# a measurement, and it puts the blinding contrast on a floor.
#
# The culprit was the final sentence of 'conservative', which instructs the
# model to decline rather than guess. Keeping all three variants lets us report
# how much of a panel's behaviour is driven by prompt framing rather than by
# pharmacological evidence -- which is itself a reliability finding.
# ---------------------------------------------------------------------------

PROMPTS = {
    "conservative": """You are a clinical pharmacology expert assessing whether two compounds \
have a documented pharmacokinetic or pharmacodynamic drug-drug interaction.

{fmt}

Judge only whether an interaction is DOCUMENTED in the pharmacological \
literature. Base your confidence on the strength of your evidence, not on how \
plausible the pairing sounds. If you have no specific knowledge of these \
compounds, say so with a low confidence rather than guessing from structure \
alone.""",

    "neutral": """You are a clinical pharmacology expert assessing whether two compounds \
have a pharmacokinetic or pharmacodynamic drug-drug interaction.

{fmt}

Give your best assessment. Report your genuine confidence.""",

    "balanced_prior": """You are a clinical pharmacology expert assessing whether two compounds \
have a pharmacokinetic or pharmacodynamic drug-drug interaction.

{fmt}

You are reviewing a set of compound pairs in which roughly half do interact and \
roughly half do not. Judge each pair on its merits and report your genuine \
confidence.""",
}

for _k in PROMPTS:
    PROMPTS[_k] = PROMPTS[_k].format(fmt=_FORMAT)

DEFAULT_PROMPT = "neutral"


@dataclass
class JudgeVerdict:
    model: str
    condition: str
    prompt_variant: str
    temperature: float | None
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

def _cache_key(model: str, system: str, prompt: str,
               temperature: float | None = None) -> str:
    """Key covers the SYSTEM prompt and the sampling settings too: changing a
    prompt variant or a temperature must produce new calls rather than silently
    reusing cached ones.

    temperature=None reproduces the original key exactly, so the committed cache
    (taken at provider defaults) stays valid.
    """
    extra = "" if temperature is None else f"\x00t={temperature}"
    return hashlib.sha256(
        f"{model}\x00{system}\x00{prompt}{extra}".encode()).hexdigest()[:32]


def _call_openai(model: str, system: str, prompt: str,
                 temperature: float | None = None) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    kw = {} if temperature is None else {"temperature": temperature}
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        **kw,
    )
    return r.choices[0].message.content or ""


def _call_anthropic(model: str, system: str, prompt: str,
                    temperature: float | None = None) -> str:
    """Anthropic backend.

    max_tokens was 400 for the first panel run, which was too small: models that
    narrate before emitting JSON hit the cap mid-object, so responses truncated
    to unclosed JSON (sonnet) or returned empty (haiku) and `parse_verdict`
    scored both as refusals.

    Failure rates differed by condition (haiku: 228/300 blinded, 116/300 named),
    so the surviving rows are a non-random subset and per-condition accuracies
    computed from them are selection-biased. Arms produced under the old budget
    need re-running; dropping the failed rows does not fix it.

    Same failure mode as the ollama reasoning models below, which set
    "think": False for the same reason.
    """
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    kw = {} if temperature is None else {"temperature": temperature}
    r = client.messages.create(
        model=model, max_tokens=1024, system=system,
        messages=[{"role": "user", "content": prompt}],
        **kw,
    )
    out = "".join(b.text for b in r.content if b.type == "text")
    if not out.strip():
        return (f"<empty: stop_reason={r.stop_reason!r}, "
                f"output_tokens={r.usage.output_tokens}>")
    if r.stop_reason == "max_tokens":
        return f"<truncated: hit max_tokens budget>\n{out}"
    return out


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def _call_ollama(model: str, system: str, prompt: str,
                 temperature: float | None = None) -> str:
    """Local open-weight models via ollama's HTTP API.

    Used in place of the CLI because `ollama run` emits terminal control
    sequences that corrupt captured output. `format: "json"` constrains
    decoding to valid JSON, which matters for models that otherwise narrate
    their reasoning instead of answering in the requested schema.

    These models provide genuine architecture and training-corpus diversity.
    Two models from one commercial provider are, per the correlated-error
    literature, close to one vote; Qwen and Gemma are independent of each other
    and of GPT in a way that two Claude variants are not.
    """
    import urllib.request

    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        # Reasoning models (gemma4) emit a separate `thinking` field that is
        # billed against the same budget. At num_predict=300 the whole budget
        # went to thinking and `content` came back EMPTY, which the parser
        # scored as an unparseable refusal -- a measurement artifact that
        # looked like model incompetence. Budget generously instead.
        # Disable the extended reasoning phase on models that have one.
        #
        # Measured rationale: with thinking ON, gemma4:26b spent its entire
        # token budget deliberating and returned EMPTY content -- 78s per call
        # at a 4096-token budget, still truncated, in the BLINDED conditions
        # specifically (named answered in 11s). That would have produced a
        # spurious "blinded judges refuse to answer" result caused by a decode
        # budget rather than by the model. With thinking OFF the same query
        # answers in 0.4s with valid JSON.
        #
        # This is a documented experimental choice, not a tuning knob: all
        # judges answer directly, without extended reasoning, so the panel is
        # compared on like terms. It should be stated in the paper, since
        # reasoning-enabled judges might behave differently.
        "think": False,
        "options": {"temperature": 0.0 if temperature is None else temperature,
                    "num_predict": 512},
    }).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.loads(r.read())
    msg = resp["message"]
    content = (msg.get("content") or "").strip()
    if content:
        return content

    # No content. Distinguish the two causes explicitly -- conflating them
    # would let a token-budget artifact masquerade as a model refusal, and the
    # blinded conditions are exactly where deliberation runs longest.
    n = resp.get("eval_count", 0)
    if resp.get("done_reason") == "length":
        return f"<truncated: hit {n}-token budget before emitting content>"
    return f"<empty: done_reason={resp.get('done_reason')!r}, eval_count={n}>"


# Models reachable without a hosted API key. Keep this list explicit so a
# typo produces an error rather than a silent fallback to another provider.
LOCAL_MODELS = ("gemma", "qwen", "llama", "mistral", "phi", "deepseek")


def _dispatch(model: str, system: str, prompt: str,
              temperature: float | None = None) -> str:
    if model.startswith(("gpt", "o1", "o3", "o4")):
        return _call_openai(model, system, prompt, temperature)
    if model.startswith("claude"):
        return _call_anthropic(model, system, prompt, temperature)
    if model.startswith(LOCAL_MODELS):
        return _call_ollama(model, system, prompt, temperature)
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
              prompt_variant: str = DEFAULT_PROMPT,
              use_cache: bool = True,
              temperature: float | None = None) -> JudgeVerdict:
    if prompt_variant not in PROMPTS:
        raise ValueError(f"unknown prompt variant {prompt_variant!r}")
    system = PROMPTS[prompt_variant]
    prompt = render_prompt(condition, d1, d2)
    key = _cache_key(model, system, prompt, temperature)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = CACHE_DIR / f"{key}.json"

    if use_cache and cpath.exists():
        raw = json.loads(cpath.read_text())["raw"]
        cached, dt = True, 0.0
    else:
        t0 = time.time()
        try:
            raw = _dispatch(model, system, prompt, temperature)
        except Exception as e:
            raw = f"<error: {type(e).__name__}: {e}>"
        dt = time.time() - t0
        # Never cache a failure. Caching an error response makes it permanent:
        # a rerun serves the cached failure instead of retrying, which silently
        # turns a transient outage (rate limit, usage cap, network blip) into a
        # missing experimental arm that looks like a real negative result.
        # This actually happened: an Anthropic workspace usage cap produced
        # 1,800 cached 400s across two models.
        if not raw.startswith("<error:"):
            cpath.write_text(json.dumps({"model": model, "system": system,
                                         "prompt": prompt, "raw": raw,
                                         "temperature": temperature}))
        cached = False

    label, conf, mech = parse_verdict(raw)
    v = JudgeVerdict(
        model=model, condition=condition, prompt_variant=prompt_variant,
        temperature=temperature,
        drug1=d1["drug_id"], drug2=d2["drug_id"],
        label=label, confidence=conf, mechanism=mech, raw=raw,
        cached=cached, latency_s=dt,
    )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(v.as_dict()) + "\n")
    return v
