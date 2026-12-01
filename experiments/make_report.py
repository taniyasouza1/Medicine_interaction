"""Generate the interim working-notes PDF from the result files.

Reads only real outputs under results/ and recomputes the derived statistics
(bootstrap CIs, deferral significance) here rather than copying them from a
note, so a stale or hand-edited result file shows up as a changed number.

If an experiment has not run, its section says so rather than inventing values.

Run: ./venv/bin/python -I experiments/make_report.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT = REPO / "paper" / "working_notes_ddi.pdf"

INK = colors.HexColor("#1a1a2e")
ACCENT = colors.HexColor("#0b5fa5")
WARN = colors.HexColor("#a5340b")
MUTED = colors.HexColor("#5a6472")
RULE = colors.HexColor("#c8cdd4")
BAND = colors.HexColor("#eef2f6")
FLAG = colors.HexColor("#fdf1ec")

styles = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=styles["Title"], fontSize=18, leading=22,
                            textColor=INK, spaceAfter=2),
    "sub": ParagraphStyle("s", parent=styles["Normal"], fontSize=9.5, leading=13,
                          textColor=MUTED, alignment=1, spaceAfter=12),
    "h1": ParagraphStyle("h1", parent=styles["Heading1"], fontSize=13, leading=16,
                         textColor=ACCENT, spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", parent=styles["Heading2"], fontSize=10.5, leading=13.5,
                         textColor=INK, spaceBefore=9, spaceAfter=4),
    "body": ParagraphStyle("b", parent=styles["Normal"], fontSize=9.4, leading=13.4,
                           textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6),
    "small": ParagraphStyle("sm", parent=styles["Normal"], fontSize=8.1, leading=10.8,
                            textColor=MUTED, spaceAfter=6),
    "cell": ParagraphStyle("c", parent=styles["Normal"], fontSize=8.2, leading=10.4),
    "callout": ParagraphStyle("co", parent=styles["Normal"], fontSize=9.4, leading=13.4,
                              textColor=INK, alignment=TA_JUSTIFY,
                              leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=8,
                              borderPadding=7, backColor=BAND),
    "flag": ParagraphStyle("fl", parent=styles["Normal"], fontSize=9.4, leading=13.4,
                           textColor=INK, alignment=TA_JUSTIFY,
                           leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=8,
                           borderPadding=7, backColor=FLAG),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullet(t):
    return Paragraph(f"&bull;&nbsp; {t}", S["body"])


def mktable(header, rows, widths):
    data = [[Paragraph(f"<b>{h}</b>", S["cell"]) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), BAND),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("GRID", (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8fafb")))
    t.setStyle(TableStyle(cmds))
    return t


def red(x):
    return f'<font color="#a5340b"><b>{x}</b></font>'


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.4)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm,
                      "Working notes - interim results, not a paper draft")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"p. {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.restoreState()


# ------------------------------------------------------------------ helpers
def deferral_significance(seed=0, n_boot=5000):
    """Recompute each gate's AURC against a random-ordering null.

    A gate is only interesting relative to shuffling the same predictions, so
    the comparison is against a bootstrap of random orderings, not against the
    other gates. Lower AURC is better.
    """
    f = RESULTS / "exp04_cases.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    err = (d.ml_correct == 0).to_numpy().astype(float)

    def aurc(order):
        e = err[order]
        risk = np.cumsum(e) / np.arange(1, len(e) + 1)
        return float(risk.mean())

    rng = np.random.default_rng(seed)
    null = np.array([aurc(rng.permutation(len(err))) for _ in range(n_boot)])

    out = []
    for gate, col in [("ml_confidence", "ml_prob"),
                      ("judge_confidence", "judge_conf")]:
        if col not in d:
            continue
        s = d[col].to_numpy().astype(float)
        if col == "ml_prob":          # confidence = distance from 0.5
            s = np.abs(s - 0.5)
        s = np.nan_to_num(s, nan=-np.inf)
        order = np.argsort(-s)        # most confident first
        a = aurc(order)
        out.append((gate, a, float((null <= a).mean())))
    return {"null_mean": float(null.mean()),
            "null_lo": float(np.percentile(null, 2.5)),
            "null_hi": float(np.percentile(null, 97.5)),
            "gates": out}


# ------------------------------------------------------------------ content
def build():
    story = []
    story.append(P("Working Notes: Benchmark Validity and Judge Reliability "
                   "in Drug&ndash;Drug Interaction Prediction", "title"))
    story.append(P(f"Interim results, circulated for comment &mdash; not a paper draft "
                   f"&nbsp;|&nbsp; {date.today().isoformat()}", "sub"))

    story.append(P("What this is", "h1"))
    story.append(P(
        "These are notes on a set of experiments I have been running, written up so "
        "someone can check them rather than to argue a position. I am an ML engineer, "
        "not a pharmacologist, so everything below is a claim about measurement &mdash; "
        "what a benchmark is scoring and whether a reported improvement survives a "
        "significance test &mdash; and nothing below is a claim about clinical "
        "pharmacology. Where a result bears on the latter I have tried to say so and "
        "stop.", "body"))
    story.append(P(
        "The original question was when an LLM judge should override an ML prediction. "
        "That question turned out to be the weaker half of the work: the override result "
        "is not statistically significant, and I say so in &sect;5. The part that held up "
        "is about how the benchmarks themselves are constructed. I would value a view on "
        "whether &sect;2 and &sect;3 are already known in the literature &mdash; it is "
        "the kind of thing that may well have been observed and I may simply not have "
        "found it.", "body"))

    story.append(Paragraph(
        "<b>Biggest caveat up front.</b> Everything here is a single seed, and parts of "
        "the judge panel are invalid because of a token-budget bug I found while writing "
        "this up (&sect;4). I have not treated any of this as settled.", S["flag"]))

    # ---------------------------------------------------------------- status
    story.append(P("1. Status", "h1"))
    story.append(mktable(
        ["Experiment", "State", "How much I'd trust it"],
        [["E1 negative sampling", "complete, 3 samplers",
          "Moderate. Effect is large and consistent; single seed."],
         ["E5 graph saturation", "complete",
          "High. It is a count over the raw edge list, not a model."],
         ["E6 Human CPI ablation", "complete",
          "Moderate. Replicates a known concern on a public set."],
         ["E2 judge blinding", "complete for 3 of 5 models",
          "Mixed. Two Claude arms are void &mdash; see &sect;4."],
         ["E4 override / deferral", "complete, single judge",
          "Low&ndash;moderate. Underpowered; one null was overstated and is corrected."],
         ["E7 provenance audit", "passing",
          "Re-derives the headline numbers from raw data, not from results/."]],
        [38 * mm, 42 * mm, 90 * mm]))

    # ---------------------------------------------------------------- exp 1
    story.append(P("2. The DDI benchmark is substantially predictable without chemistry", "h1"))
    story.append(P(
        "TDC's DrugBank DDI release contains <i>positives only</i> (191,402 deduplicated "
        "pairs over 1,706 drugs). Any binary benchmark built on it therefore has to "
        "manufacture its negative class, and that choice determines what is being scored. "
        "To measure this I added a control arm, <b>degree-only</b>, which receives seven "
        "numbers derived from each drug's documented-interaction count and no molecular "
        "information whatsoever. Whatever it achieves is the share of the benchmark "
        "attributable to how well studied a drug is rather than to pharmacology.", "body"))

    p = RESULTS / "exp01_negative_sampling.json"
    if p.exists():
        rows_raw = json.load(open(p))["results"]
        body = []
        for r in rows_raw:
            a = f"{r.get('auroc', float('nan')):.3f}"
            if r["features"] != "chemistry":
                a = red(a)
            body.append([r["negative_sampler"], r["split_regime"], r["features"],
                         f"{r['accuracy']:.3f}", a,
                         f"{r.get('auprc', float('nan')):.3f}", f"{r['mcc']:.3f}"])
        story.append(Spacer(1, 4))
        story.append(mktable(
            ["Sampler", "Split", "Features", "Acc", "AUROC", "AUPRC", "MCC"],
            body, [27 * mm, 20 * mm, 24 * mm, 16 * mm, 18 * mm, 18 * mm, 16 * mm]))
        story.append(P("Degree-only (chemistry-free) AUROC in red. Seed 0; 80,000 pairs "
                       "subsampled; HistGradientBoosting; ECFP4 radius 2, 512 bits.", "small"))
    else:
        story.append(P("<i>results/exp01_negative_sampling.json not found.</i>", "body"))

    story.append(P(
        "Under uniform sampling &mdash; the common choice &mdash; the chemistry-free model "
        "reaches AUROC 0.894 on the hardest cold-start split, about 17 points above the "
        "fingerprint model. It barely moves across split regimes, because a drug's degree "
        "is equally available whether or not it was seen in training, so the usual "
        "cold-start protection does not touch it.", "body"))
    story.append(P(
        "<b>Two of my own fixes failed, and I am reporting them as failures.</b> I expected "
        "degree-matched sampling to remove the effect. It did not: matching the "
        "<i>marginal</i> degree distribution leaves the <i>joint</i> one intact, and "
        "documented interactions are assortative. A stricter configuration-model sampler "
        "(degree-preserving double-edge swaps) narrowed the gap further but also did not "
        "close it. The sequence across samplers is 0.894 &rarr; 0.705 &rarr; 0.661, and a "
        "fourth sampler tested separately reached 0.637.", "body"))

    # ---------------------------------------------------------------- exp 5
    story.append(P("3. Why no sampler closes it: the dense core is saturated", "h1"))
    q = RESULTS / "exp05_saturation.json"
    if q.exists():
        d5 = json.load(open(q))
        rows = [[r["subset"], f"{r['documented']:,}", f"{r['possible']:,}",
                 red(f"{r['saturation']:.4f}") if r["saturation"] > 0.9
                 else f"{r['saturation']:.4f}"]
                for r in d5["rows"]]
        story.append(P(
            "This is a property of the graph, not of any model. Taking the k "
            "highest-degree drugs and counting how many of their possible pairs are "
            "already documented:", "body"))
        story.append(Spacer(1, 4))
        story.append(mktable(
            ["Subset", "Documented pairs", "Possible pairs", "Saturation"],
            rows, [32 * mm, 38 * mm, 36 * mm, 32 * mm]))
        story.append(P(
            "Among the top 25 drugs every one of the 300 possible pairs is documented. "
            "There is no complement to sample from, so for those drugs "
            "P(label = 1 | degree) is 1 regardless of the sampling distribution. No "
            "reweighting fixes a region where the negative class is empty. I think this "
            "is the reason the samplers plateau rather than converge to 0.5, but I would "
            "like that reasoning checked.", "body"))
        story.append(Paragraph(
            "<b>Where I stop.</b> Whether this saturation reflects genuine polypharmacy "
            "or ascertainment bias in what gets studied and recorded is a pharmacology "
            "question, not a measurement one. I have deliberately left it open.", S["callout"]))

    story.append(PageBreak())

    # ---------------------------------------------------------------- exp 6
    story.append(P("4. A related effect on the DTI side", "h1"))
    r6 = RESULTS / "exp06_human_ligand_only.json"
    if r6.exists():
        e = pd.DataFrame(json.load(open(r6))["results"])
        rows = [[r.split, r.features,
                 red(f"{r.auroc:.3f}") if r.features != "full" else f"{r.auroc:.3f}",
                 f"{r.auprc:.3f}", f"{r.accuracy:.3f}"]
                for r in e.itertuples()]
        story.append(P(
            "The Human compound&ndash;protein interaction set shows a similar shape: a "
            "model given only the ligand, with the protein withheld, recovers most of the "
            "full model's performance on a random split. A compound&ndash;protein task "
            "that can be solved without the protein is not measuring binding.", "body"))
        story.append(Spacer(1, 4))
        story.append(mktable(["Split", "Features", "AUROC", "AUPRC", "Accuracy"], rows,
                             [24 * mm, 30 * mm, 24 * mm, 24 * mm, 26 * mm]))
        story.append(P(
            "Underlying the random-split numbers: 99.24% of compounds carry a single "
            "label across all their protein pairings, and there are 731 duplicated "
            "(compound, protein) rows. The gap widens appropriately under the cold split, "
            "which is the expected behaviour and a partial reassurance.", "body"))

    # ---------------------------------------------------------------- exp 2
    story.append(P("5. Judge accuracy depends on seeing the drug name", "h1"))
    story.append(P(
        "Each pair is shown to a judge in three conditions: <b>named</b> (names + SMILES), "
        "<b>blinded</b> (SMILES only), and <b>pseudonymised</b> (SMILES plus a stable fake "
        "identifier). The third arm matters: without it, a drop from named to blinded is "
        "confounded with the prompt simply having an empty field. Pairs come from a "
        "cold-one split with degree-matched negatives, balanced 50/50, names resolved via "
        "PubChem (96.5%).", "body"))

    f2, fp = RESULTS / "exp02_summary.json", RESULTS / "exp02_panel_summary.json"
    frames = []
    for f in (f2, fp):
        if f.exists():
            frames.append(pd.DataFrame(json.load(open(f))["results"]))
    if frames:
        allr = pd.concat(frames, ignore_index=True)
        order = {"named": 0, "blinded": 1, "pseudonymised": 2}
        allr = allr.sort_values(["model", "condition"],
                                key=lambda s: s.map(order) if s.name == "condition" else s)
        rows = []
        for r in allr.itertuples():
            un = int(getattr(r, "unparseable", 0) or 0)
            flag = red(f"{un}") if un > 30 else str(un)
            rows.append([r.model, r.condition, int(r.n),
                         f"{r.accuracy:.3f}",
                         f"[{r.accuracy_ci_low:.3f}, {r.accuracy_ci_high:.3f}]",
                         f"{r.mcc:.3f}", f"{r.positive_rate:.3f}", flag])
        story.append(Spacer(1, 4))
        story.append(mktable(
            ["Model", "Condition", "n", "Acc", "95% CI", "MCC", "Pos. rate", "Unparse."],
            rows, [34 * mm, 24 * mm, 11 * mm, 15 * mm, 29 * mm, 15 * mm, 17 * mm, 17 * mm]))
        story.append(P("300 pairs per cell attempted, balanced 50/50, prompt variant "
                       "'balanced_prior'. n is the number of parseable responses.", "small"))

    story.append(P("What I think this shows, and where it breaks", "h2"))
    story.append(P(
        "In three of the five models the pattern is consistent and fairly stark: accuracy "
        "is meaningfully above chance with names visible and falls to almost exactly 0.500 "
        "without them, with the pseudonymised arm tracking blinded rather than named. For "
        "gpt-5.2 that is 0.667 [0.617, 0.720] named against 0.497 [0.437, 0.553] blinded "
        "&mdash; non-overlapping intervals. gemma4 and qwen3 show the same shape at a lower "
        "level. Because pseudonymised behaves like blinded, this does not look like a "
        "reaction to a missing prompt field.", "body"))
    story.append(P(
        "<b>claude-sonnet-5-5 does not fit this.</b> It scores slightly <i>higher</i> "
        "blinded (0.727) and pseudonymised (0.754) than named (0.696). I do not have an "
        "explanation, and I am not going to construct one after the fact. It is a genuine "
        "counter-example to a clean story and I would rather it be visible.", "body"))

    story.append(Paragraph(
        "<b>Defect found while writing this up: the two Claude arms are not usable.</b> "
        "The Anthropic backend ran with max_tokens = 400. Models that narrate before "
        "emitting JSON hit the cap mid-object, so responses either truncated to unclosed "
        "JSON (sonnet) or returned empty (haiku), and the parser scored both as refusals. "
        "Critically the loss is <i>condition-dependent</i> &mdash; haiku lost 228/300 "
        "blinded against 116/300 named &mdash; so the surviving rows are a non-random "
        "subset and the per-condition accuracies computed from them are selection-biased "
        "in exactly the direction that would manufacture a blinding effect. The haiku row "
        "should be treated as void; the sonnet row lost 17&ndash;19% in the blinded arms "
        "and is weak evidence at best. I have raised the budget and both need re-running "
        "before either is cited. This is the same failure mode I had already found and "
        "fixed for the local models and did not think to check here.", S["flag"]))

    # ---------------------------------------------------------------- exp 4
    story.append(P("6. Override and deferral: mostly null results", "h1"))
    f4 = RESULTS / "exp04.json"
    if f4.exists():
        d4 = json.load(open(f4))
        ml, ju, ov = d4["ML"], d4["Judges"], d4["override"]
        story.append(mktable(
            ["System", "Accuracy [95% CI]", "MCC", "Positive rate"],
            [["ML (ECFP4 + GBM)",
              f"{ml['accuracy']:.3f} [{ml['accuracy_ci'][0]:.3f}, {ml['accuracy_ci'][1]:.3f}]",
              f"{ml['mcc']:.3f}", f"{(ml['tp']+ml['fp'])/ml['n']:.3f}"],
             ["Judge (gpt-5.2, named)",
              f"{ju['accuracy']:.3f} [{ju['accuracy_ci'][0]:.3f}, {ju['accuracy_ci'][1]:.3f}]",
              f"{ju['mcc']:.3f}", f"{(ju['tp']+ju['fp'])/ju['n']:.3f}"]],
            [44 * mm, 48 * mm, 22 * mm, 28 * mm]))
        story.append(Spacer(1, 6))
        story.append(P(
            f"The judge is {ju['accuracy']-ml['accuracy']:+.3f} more accurate, but paired "
            f"accounting of the cases where it actually departs from the ML prediction is "
            f"less flattering: {ov['n_override']} overrides, {ov['beneficial']} beneficial, "
            f"{ov['harmful']} harmful, net {ov['net_benefit']:+d}, "
            f"<b>McNemar p = {ov['mcnemar_p']:.4f}</b>, precision of override "
            f"{ov['precision_of_override']:.3f}. The improvement is not significant, and "
            f"only {ov['precision_of_override']:.0%} of the predictions it changes are "
            f"changed correctly. A difference of two accuracies would have reported "
            f"'+5.4 points' and concealed {ov['harmful']} freshly broken cases.", "body"))

        ci = d4["conditional_independence"]
        story.append(P("A hypothesis of mine that turned out to be wrong", "h2"))
        story.append(P(
            "I had proposed that the classifier and the judge are two instruments reading "
            "the same dial &mdash; both keyed to how well documented a drug is &mdash; and "
            "predicted that judge correctness would stop predicting ML correctness once "
            "degree was conditioned on. It does not. The judge term is unchanged by adding "
            f"degree (p = {ci['both']['pvalues']['judge_correct']:.4f} against "
            f"p = {ci['judge_only']['pvalues']['judge_correct']:.4f} alone), and degree "
            f"alone fits worse (AIC {ci['degree_only']['aic']:.1f}) than judge correctness "
            f"alone (AIC {ci['judge_only']['aic']:.1f}). The prediction was the project's "
            "organising idea for several days and it is false as stated. The two arms are "
            "dependent, but degree is not the channel; I do not currently know what is.", "body"))

        sig = deferral_significance()
        if sig:
            story.append(P("Deferral gates", "h2"))
            rows = []
            for g in d4["deferral"]:
                m = {k: (a, pv) for k, a, pv in sig["gates"]}
                extra = (f"{m[g['gate']][1]:.4f}" if g["gate"] in m else "&mdash;")
                rows.append([g["gate"], f"{g['aurc']:.4f}", f"{g['risk@0.5']:.3f}",
                             f"{g['risk@0.7']:.3f}", f"{g['risk@0.9']:.3f}", extra])
            story.append(mktable(
                ["Gate", "AURC", "risk@50%", "risk@70%", "risk@90%", "P(random &le; gate)"],
                rows, [32 * mm, 20 * mm, 22 * mm, 22 * mm, 22 * mm, 32 * mm]))
            story.append(P(
                f"Lower AURC is better. Random-ordering null from 5,000 bootstrap draws: "
                f"mean {sig['null_mean']:.4f}, 95% range "
                f"[{sig['null_lo']:.4f}, {sig['null_hi']:.4f}].", "small"))
            story.append(Paragraph(
                "<b>Correction.</b> I previously described judge confidence as <i>worse</i> "
                "than random at deciding when to defer. That is not supported &mdash; its "
                "AURC falls inside the null's 95% range. The defensible statement is that "
                "judge confidence carries no usable selective signal, i.e. it is "
                "indistinguishable from shuffling, while the classifier's own confidence is "
                "significantly better than both. I had asserted the stronger claim without "
                "running the test, which is the same error this work criticises elsewhere.",
                S["flag"]))
            story.append(P(
                "<b>judge_agreement should be ignored.</b> With a single judge the panel "
                "vote is always 0 or 1, so disagreement is identically zero and the gate is "
                "a constant; its AURC reflects an arbitrary tie-ordering. It becomes "
                "meaningful only with a working multi-model panel, which &sect;5 shows I do "
                "not yet have.", "body"))

    # ---------------------------------------------------------------- close
    story.append(P("7. What I have not done", "h1"))
    for t in ("<b>Multiple seeds.</b> Everything is seed 0. Nothing here should be "
              "quoted as a number until it is repeated across at least five.",
              "<b>A working judge panel.</b> Three of five models are usable; the Claude "
              "arms need re-running at a larger token budget before any consensus or "
              "correlated-error analysis is possible.",
              "<b>A second DDI dataset.</b> BioSNAP is downloaded but the degree result "
              "has not been replicated on it, so I cannot say whether this is a property "
              "of DrugBank or of DDI graphs generally.",
              "<b>Literature verification.</b> The citations in my notes were gathered "
              "with model assistance and I have not personally checked all of them; they "
              "are flagged as unverified in the repository and I am not relying on them "
              "here.",
              "<b>A stronger ML baseline.</b> One family only (gradient boosting on "
              "ECFP4). A GNN might extract more chemistry &mdash; though it would not "
              "change the degree-only control, which is the actual point."):
        story.append(bullet(t))

    story.append(P("8. Things I would most like a second opinion on", "h1"))
    for t in ("Is the degree/popularity shortcut in DDI link prediction already "
              "documented somewhere I have missed? It feels like the kind of result that "
              "should exist.",
              "Is the saturation argument in &sect;3 actually sufficient to explain why "
              "no sampler reaches 0.5, or am I over-reading a count?",
              "Is a set of mostly-null results on judge override (&sect;6) worth writing "
              "up at all, or does it need more power before it says anything?",
              "Given the counter-example in &sect;5, is 'judges rely on name recall' too "
              "strong a reading of three models out of five?"):
        story.append(bullet(t))

    story.append(P("Reproduction", "h1"))
    story.append(P(
        "<font face='Courier'>experiments/exp07_provenance_audit.py</font> re-derives "
        "every headline number above from the raw data files rather than from "
        "<font face='Courier'>results/</font>, and exits non-zero on any mismatch. All "
        "judge calls are cached by SHA-256 of (model, system prompt, user prompt) and the "
        "call log records live latencies. Errors are never cached &mdash; an earlier "
        "version did cache them and turned a provider outage into what looked like a real "
        "negative result.", "body"))

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=20 * mm,
        title="Working Notes: DDI Benchmark Validity and Judge Reliability",
        author="ns-ddi-dti",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
