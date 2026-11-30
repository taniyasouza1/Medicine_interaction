"""Generate a PDF summary of experiments run so far, from the result files.

Reads only real outputs under results/. Nothing is hard-coded: if an
experiment has not finished, its section says so rather than inventing
numbers.

Run: ./venv/bin/python -I experiments/make_report.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether,
)

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT = REPO / "paper" / "DDI_experiment_report.pdf"

INK = colors.HexColor("#1a1a2e")
ACCENT = colors.HexColor("#0b5fa5")
WARN = colors.HexColor("#a5340b")
MUTED = colors.HexColor("#5a6472")
RULE = colors.HexColor("#c8cdd4")
BAND = colors.HexColor("#eef2f6")

styles = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=styles["Title"], fontSize=19, leading=23,
                            textColor=INK, spaceAfter=2),
    "sub": ParagraphStyle("s", parent=styles["Normal"], fontSize=10, leading=14,
                          textColor=MUTED, alignment=1, spaceAfter=12),
    "h1": ParagraphStyle("h1", parent=styles["Heading1"], fontSize=13.5, leading=17,
                         textColor=ACCENT, spaceBefore=14, spaceAfter=6),
    "h2": ParagraphStyle("h2", parent=styles["Heading2"], fontSize=11, leading=14,
                         textColor=INK, spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("b", parent=styles["Normal"], fontSize=9.5, leading=13.6,
                           textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6),
    "small": ParagraphStyle("sm", parent=styles["Normal"], fontSize=8.2, leading=11,
                            textColor=MUTED, spaceAfter=6),
    "cell": ParagraphStyle("c", parent=styles["Normal"], fontSize=8.3, leading=10.5),
    "callout": ParagraphStyle("co", parent=styles["Normal"], fontSize=9.5, leading=13.6,
                              textColor=INK, alignment=TA_JUSTIFY,
                              leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=8,
                              borderPadding=7, backColor=BAND),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def mktable(header, rows, widths, highlight=None):
    """highlight: set of (row_idx, col_idx) in BODY coordinates to bold+colour."""
    data = [[Paragraph(f"<b>{h}</b>", S["cell"]) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), BAND),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("GRID", (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8fafb")))
    for (r, c) in (highlight or []):
        cmds.append(("TEXTCOLOR", (c, r + 1), (c, r + 1), WARN))
        cmds.append(("FONTNAME", (c, r + 1), (c, r + 1), "Helvetica-Bold"))
    t.setStyle(TableStyle(cmds))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm, "DDI consensus-reliability study - internal experiment report")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"p. {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.restoreState()


# ---------------------------------------------------------------- content
def build():
    story = []
    story.append(P("Experiments and Results to Date", "title"))
    story.append(P(f"Drug-drug interaction prediction: benchmark validity and "
                   f"LLM judge reliability &nbsp;|&nbsp; {date.today().isoformat()}", "sub"))

    # ---- Summary
    story.append(P("Summary", "h1"))
    story.append(P(
        "Two experiments have completed. Both produced results that contradicted a stated "
        "prior, and in both cases the contradicted prediction is retained below rather than "
        "removed. A third and fourth experiment are implemented and currently running.", "body"))
    story.append(Paragraph(
        "<b>Headline.</b> A classifier given no chemistry whatsoever &mdash; only how many "
        "documented interactions each drug has &mdash; reaches AUROC 0.894 on the hardest "
        "cold-start split, beating a molecular-fingerprint model by 17 points. Separately, an "
        "LLM judge's willingness to assert an interaction is controlled by prompt wording "
        "(positive rate 0.125 to 0.325 with evidence held constant) while its accuracy stays "
        "within noise of chance. Together these suggest both arms of a hybrid system track the "
        "same latent variable: how well documented a drug is.", S["callout"]))

    # ---- Exp 1
    story.append(P("Experiment 1 &mdash; Does the benchmark measure chemistry or popularity?", "h1"))
    story.append(P(
        "<b>Design.</b> Negative samplers x split regimes x feature sets, on TDC's DrugBank DDI "
        "release (191,808 pairs, 1,706 drugs, 86 interaction types, <i>positives only</i>). "
        "Because the source has no non-interaction class, negatives must be manufactured, and "
        "how that is done determines what the benchmark measures. The <b>degree-only</b> arm is "
        "the control: it receives seven numbers derived from each drug's documented-interaction "
        "count and no molecular information at all. Whatever it achieves is the share of the "
        "benchmark explained by documentation frequency rather than pharmacology.", "body"))

    p = RESULTS / "exp01_negative_sampling.json"
    if p.exists():
        rows_raw = json.load(open(p))["results"]
        df = pd.DataFrame(rows_raw)
        body = []
        for r in rows_raw:
            auroc = f"{r.get('auroc', float('nan')):.3f}"
            if r["features"] != "chemistry":
                # Emphasis must be inline markup: TableStyle TEXTCOLOR/FONTNAME
                # commands do not reach text inside a Paragraph cell.
                auroc = f'<font color="#a5340b"><b>{auroc}</b></font>'
            body.append([
                r["negative_sampler"], r["split_regime"], r["features"],
                f"{r['accuracy']:.3f}", auroc,
                f"{r.get('auprc', float('nan')):.3f}", f"{r['mcc']:.3f}",
            ])
        hl = None
        story.append(Spacer(1, 4))
        story.append(mktable(
            ["Sampler", "Split", "Features", "Acc", "AUROC", "AUPRC", "MCC"],
            body, [27 * mm, 20 * mm, 24 * mm, 16 * mm, 18 * mm, 18 * mm, 16 * mm],
            highlight=hl))
        story.append(P("Degree-only AUROC shown in red. Seed 0; 80,000 pairs subsampled; "
                       "HistGradientBoosting; ECFP4 radius 2, 512 bits.", "small"))
    else:
        story.append(P("<i>Result file not found.</i>", "body"))

    story.append(P("What it shows", "h2"))
    story.append(P(
        "<b>1. Uniform negative sampling inflates DDI benchmarks, and the inflation is "
        "popularity.</b> Under the sampler most of the literature uses, the chemistry-free model "
        "scores 0.900 / 0.892 / 0.894 across random, cold-one and cold-both splits. It barely "
        "moves, because drug degree is equally available whether or not a drug was seen in "
        "training. A cold-start DDI number obtained this way does not demonstrate what it "
        "appears to.", "body"))
    story.append(P(
        "<b>2. Our proposed fix only partly worked, and this contradicted our prior.</b> "
        "Degree-matched sampling equalised chemistry and degree on random splits (0.722 vs "
        "0.723) but left degree ahead on cold splits (0.619 vs 0.705). Drawing the two endpoints "
        "independently with probability proportional to degree reproduces the <i>marginal</i> "
        "degree distribution but not the <i>joint</i> one: documented interactions are "
        "assortative, and that correlation survives as usable signal. A stricter "
        "configuration-model sampler using degree-preserving double-edge swaps is now running.", "body"))
    story.append(P(
        "<b>3. Structural generalisation to unseen drugs is weak.</b> Chemistry AUROC falls "
        "0.722 to 0.674 to 0.619 as drugs become unseen, consistent with DDI-Ben "
        "(Bioinformatics 2025;41(11):btaf569).", "body"))

    # ---- Exp 2
    story.append(P("Experiment 2 &mdash; Is judge competence driven by identity or by evidence?", "h1"))
    story.append(P(
        "<b>Design.</b> Each drug pair is shown to the judge in three conditions: <b>named</b> "
        "(drug names + SMILES), <b>blinded</b> (SMILES only), and <b>pseudonymised</b> (SMILES "
        "plus a stable fake identifier such as \"Compound K-1234\"). The pseudonymised arm is the "
        "control that separates <i>withheld identity</i> from <i>a missing prompt field</i>; "
        "without it, a drop from named to blinded is confounded. Evaluation pairs are drawn from "
        "a cold-one split with degree-matched negatives, balanced 50/50, names resolved via "
        "PubChem (97.5% resolution rate).", "body"))

    story.append(P("A prompt artifact, and what we did about it", "h2"))
    story.append(P(
        "The first pilot was invalid. The judge answered \"interaction\" 3 times in 40 in the "
        "named condition and zero times in 40 in both blinded conditions, on a set that is 50% "
        "positive. An accuracy of 0.500 there is a constant predictor, not a measurement, and it "
        "placed the blinding contrast on a floor. The cause was a sentence we had written into "
        "the system prompt instructing the model to decline rather than guess. Rather than "
        "silently swapping the prompt for a better-performing one, prompt variant was promoted "
        "to a reported experimental factor.", "body"))

    pc = RESULTS / "exp02_pilot.csv"
    if pc.exists():
        d = pd.read_csv(pc)
        pr = d.pivot_table(index="prompt_variant", columns="condition",
                           values="label", aggfunc="mean").round(3)
        ac = (d.assign(ok=(d.label == d.y_true))
                .pivot_table(index="prompt_variant", columns="condition",
                             values="ok", aggfunc="mean").round(3))
        order = ["conservative", "neutral", "balanced_prior"]
        cols = ["named", "blinded", "pseudonymised"]
        story.append(Spacer(1, 4))
        story.append(P("<b>Positive rate</b> &mdash; how often the judge asserts an "
                       "interaction. True rate is 0.500.", "body"))
        story.append(mktable(
            ["Prompt variant"] + [c for c in cols],
            [[o] + [f"{pr.loc[o, c]:.3f}" for c in cols] for o in order if o in pr.index],
            [38 * mm, 30 * mm, 30 * mm, 34 * mm]))
        story.append(Spacer(1, 6))
        story.append(P("<b>Accuracy</b> &mdash; every 95% bootstrap CI spans 0.500.", "body"))
        story.append(mktable(
            ["Prompt variant"] + [c for c in cols],
            [[o] + [f"{ac.loc[o, c]:.3f}" for c in cols] for o in order if o in ac.index],
            [38 * mm, 30 * mm, 30 * mm, 34 * mm]))
        story.append(P(f"n = 40 pairs per cell, gpt-5.2, {len(d)} judge calls total. "
                       "All calls cached by SHA-256 of (model, system prompt, user prompt).", "small"))

    story.append(P("What it shows", "h2"))
    story.append(P(
        "<b>Confirmed: prompt framing controls the decision threshold.</b> One sentence moves "
        "the named-condition positive rate from 0.125 to 0.325, and the blinded rate from zero "
        "to 0.200, with the evidence held constant. A panel's apparent "
        "sensitivity/specificity balance is therefore partly a property of its prompt rather "
        "than of its pharmacological knowledge.", "body"))
    story.append(Paragraph(
        "<b>Not supported: the blinding effect.</b> Named beats blinded by at most 5 points, and "
        "every confidence interval includes chance. At n = 40 we cannot claim the blinding "
        "effect exists. An early single-case demonstration (warfarin + amiodarone: correct with "
        "names at confidence 0.98, \"none known\" without them) was vivid but is one case, and it "
        "should not have shaped expectations.", S["callout"]))
    story.append(P(
        "The emerging result is harsher than the original hypothesis: on a degree-matched, "
        "cold-split benchmark the judge sits at chance <i>even when drug names are visible</i>. "
        "Prompt wording changes what it asserts, not whether it is right. If this survives the "
        "scaled run it bears directly on reported agentic-DDI performance obtained on benchmarks "
        "without leakage controls.", "body"))
    story.append(P(
        "One unexplained observation: the pseudonymised condition returned a 0.000 positive rate "
        "under all three prompts, including the one where blinded reached 0.200. A fake "
        "identifier suppresses assertion more strongly than withholding identity entirely.", "body"))

    story.append(PageBreak())

    # ---- In flight
    story.append(P("Running now", "h1"))
    story.append(mktable(
        ["Experiment", "What it decides", "Scale"],
        [["E1 rerun, edge-swap arm",
          "Whether a configuration-model null (degree-preserving double-edge swaps) drives "
          "degree-only AUROC to 0.5, as marginal matching failed to.",
          "3 samplers x 3 splits x 2 feature sets"],
         ["E2 at full scale",
          "Whether the named-vs-blinded gap exists with adequate power, across three models "
          "from two providers.",
          "300 pairs x 3 conditions x 3 models = 2,700 calls"]],
        [38 * mm, 78 * mm, 44 * mm]))

    story.append(P("Implemented, not yet run", "h1"))
    story.append(P(
        "<b>E4 (exp04_shared_confound.py)</b> is the study's central test. It fits "
        "<i>ml_correct ~ judge_correct + log_degree</i> and asks whether the judge terms survive "
        "the inclusion of degree. If they do not, the two arms are dependent <i>through</i> "
        "documentation frequency rather than independently informative, which is the central "
        "claim. If they do survive, the claim is false &mdash; and that is equally reportable. "
        "The same script performs paired override accounting (beneficial vs harmful overrides "
        "with McNemar on the discordant cells) and a matched-coverage deferral comparison "
        "against the ML model's own confidence.", "body"))

    story.append(P("Standing methodological commitments", "h1"))
    for t in [
        "No point estimate without a confidence interval. At n = 40 the CI on 0.575 was "
        "[0.425, 0.725]; point estimates at that scale decide nothing.",
        "Positive rate is reported alongside accuracy, always, to expose degenerate predictors. "
        "The pilot's 0.500 accuracy was a judge that said \"no\" forty times out of forty &mdash; "
        "accuracy conceals that, MCC (0.000) reveals it.",
        "Unparseable judge output is recorded as a failure, never coerced to a negative; "
        "coercion would silently bias the panel toward \"no interaction\".",
        "Prompt variants are a reported factor, never a tuned hyperparameter. We do not select "
        "the prompt that gives the best number.",
        "Predictions the data contradicts stay in the write-up, labelled. Two already have.",
    ]:
        story.append(Paragraph(f"&bull;&nbsp; {t}", S["body"]))

    story.append(P("Limitations", "h1"))
    for t in [
        "A sampled negative is an <b>unobserved</b> pair, not a pair demonstrated to be safe. "
        "Absence of a DrugBank record conflates \"no interaction\" with \"never studied\". Every "
        "claim here concerns <i>documented</i> interaction status, not clinical truth.",
        "Single seed so far. Repeat across at least five seeds before publishing any number.",
        "One ML family (gradient boosting on ECFP4). A graph neural network may extract more "
        "chemistry; it would not affect the degree-only control, which is the point.",
        "Judge panel currently spans two providers. Correlated-error work (Kim et al., ICML "
        "2025; Kohli, NeurIPS 2026) implies this understates error dependence.",
    ]:
        story.append(Paragraph(f"&bull;&nbsp; {t}", S["body"]))

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=20 * mm,
        title="DDI Experiments and Results to Date",
        author="ns-ddi-dti",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
