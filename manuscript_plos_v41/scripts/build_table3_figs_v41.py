#!/usr/bin/env python3
"""v41: Table 3 with all five cohorts and AUROC, ECE, NLL and Brier score (R1-23), new captions for Figs 2-4
(R1-19 to R1-21) and one sentence on Fig 4 in the calibration paragraph. Values are read from
results/wp3/secondary/wp3_full_metrics_per_seed.csv and INTERNAL_CHECKS/figures_v41/run_info.json.
Before any change, the existing Table 3 cells are regenerated from the CSV and compared with the document.

Usage: python build_table3_figs_v41.py <Manuscript.docx>   (edits in place; run after make_figures_v41.py)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.table import Table

from build_results_v41 import C, merge_row, set_cell, set_par

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FULL = ROOT / "results/wp3/secondary/wp3_full_metrics_per_seed.csv"
MET = ROOT / "results/wp3/summary/wp3_metrics_per_seed.csv"
RUNINFO = HERE.parents[1] / "INTERNAL_CHECKS/figures_v41/run_info.json"

ROWS = [("TabPFN teacher", "TabPFN teacher"), ("MLP, hard labels", "MLP hard"),
        ("MLP, smoothing ε = 0.15", "MLP smooth (fixed)"), ("MLP, distillation α = 0.5, T = 1", "MLP distil (fixed)"),
        ("MLP, smoothing (tuned)", "MLP smooth (tuned)"), ("MLP, entropy-matched (tuned)", "MLP entropy-matched (tuned)"),
        ("MLP, distillation (tuned)", "MLP distil (tuned)"), ("XGBoost, hard labels", "XGB hard"),
        ("XGBoost, smoothing ε = 0.15", "XGB smooth (fixed)"), ("XGBoost, distillation α = 0.5, T = 1", "XGB distil (fixed)"),
        ("XGBoost, smoothing (tuned)", "XGB smooth (tuned)"), ("XGBoost, entropy-matched (tuned)", "XGB entropy-matched (tuned)"),
        ("XGBoost, distillation (tuned)", "XGB distil (tuned)")]
PANELS = [("(a) Macro AUROC (%)", "macro_AUROC", 2), ("(b) Top-label ECE (%)", "ECE_top_label_15bin", 2),
          ("(c) NLL (nats)", "NLL", 3), ("(d) Brier score", "Brier", 3)]
OLD_COLS = [("ptbxl_quota5000", "macro_AUROC"), ("ptbxl_quota5000", "ECE_top_label_15bin"),
            ("ptbxl_natural15160", "macro_AUROC"), ("ptbxl_natural15160", "ECE_top_label_15bin"),
            ("chapman_natural", "macro_AUROC"), ("chapman_natural", "ECE_top_label_15bin")]
WP3_NAME = {"TabPFN teacher": ("teacher_tabpfn", "teacher"), "MLP hard": ("mlp", "H"), "MLP smooth (fixed)": ("mlp", "S_fixed"),
            "MLP distil (fixed)": ("mlp", "D_fixed"), "MLP smooth (tuned)": ("mlp", "S_tuned"),
            "MLP entropy-matched (tuned)": ("mlp", "EM_tuned"), "MLP distil (tuned)": ("mlp", "D_tuned"),
            "XGB hard": ("xgb", "H"), "XGB smooth (fixed)": ("xgb", "S_fixed"), "XGB distil (fixed)": ("xgb", "D_fixed"),
            "XGB smooth (tuned)": ("xgb", "S_tuned"), "XGB entropy-matched (tuned)": ("xgb", "EM_tuned"),
            "XGB distil (tuned)": ("xgb", "D_tuned")}

full = pd.read_csv(FULL)
met = pd.read_csv(MET)


def cell(model, cohort, col, dec):
    v = full[(full.model == model) & (full.cohort == cohort)][col]
    assert len(v) in (1, 5), (model, cohort, len(v))
    return f"{v.mean():.{dec}f} ± {v.std(ddof=1):.{dec}f}" if len(v) > 1 else f"{v.iloc[0]:.{dec}f}"


def consistency():
    """full-metrics file vs the analysis file used for Tables 2 and 4 (same predictions, two scripts)."""
    worst = 0.0
    for name, (lrn, mod) in WP3_NAME.items():
        for col in ("macro_F1", "macro_AUROC", "NLL", "ECE_top_label_15bin"):
            a = full[full.model == name].set_index(["cohort", "seed"])[col].sort_index()
            b = met[(met.learner == lrn) & (met.model == mod)].set_index(["cohort", "seed"])[col].sort_index()
            assert a.index.equals(b.index)
            worst = max(worst, float((a - b).abs().max()))
    assert worst < 1e-9, worst
    return worst


CAP3 = ("Table 3. Discrimination and calibration by cohort: macro one-versus-rest AUROC (%), top-label expected "
        "calibration error (ECE, %, 15 equal-width bins), negative log-likelihood (NLL, nats) and multiclass Brier score.")
NOTES3 = (" Format as in Table 2. Brier score: mean over patients of the summed squared differences between the "
          "predicted probabilities and the one-hot reference label (range 0–2). Lower ECE, NLL and Brier score are "
          "better. Paired ECE differences with intervals are given in the text; macro AUPRC and further metrics are in "
          "Table I in S1 Appendix.")

FIG2 = ("Fig 2. Paired differences in Macro F1 between tuned distillation and three comparators.",
        " Differences in percentage points (pp) between tuned distillation and (a) tuned uniform smoothing, (b) tuned "
        "entropy-matched uniform smoothing and (c) hard labels, for the MLP (circles) and XGBoost (squares) students, "
        "on a common x-axis. Five-partition cohorts: open markers with thin lines are the five partition-level "
        "differences with their 95% patient-blocked bootstrap intervals (B = 2,000), as specified in the analysis plan; "
        "filled markers with thick lines are their mean with the post hoc partition-averaged 95% interval "
        "(B = 10,000). Single-partition cohorts: difference with its 95% patient-blocked bootstrap interval "
        "(B = 2,000). Intervals are conditional on the fitted models and are not adjusted for multiplicity. All "
        "contrasts are exploratory.")
FIG3 = ("Fig 3. Outer-test Macro F1 against mean target entropy for every MLP target configuration.",
        " Panels (a)–(e), one per cohort; markers are means over partitions and error bars ± SD over the five "
        "partitions (single-partition cohorts have none). Every panel spans the same Macro F1 range ({span:.1f} pp), "
        "centred on its own values. Diamond: hard labels; squares joined by a line: uniform smoothing, ε = 0.05–0.30; "
        "filled markers: distillation D(α, T), coloured from light to dark blue for α = 0.25, 0.5, 0.75 and 1, with "
        "circles for T = 1, triangles for T = 2 and squares for T = 4; open purple markers: the entropy-matched "
        "counterpart EM(α, T), with the same shape and at the same entropy as its D(α, T) and drawn larger so that "
        "coinciding values stay visible. Configurations correspond to Tables D and F in S1 Appendix. The figure is "
        "descriptive; no configuration was chosen on these values.")
FIG4 = ("Fig 4. Top-label reliability of single configurations in the two eligible cohorts.",
        " Upper panels: observed accuracy against mean top-label confidence in 15 equal-width bins, with 95% Wilson "
        "intervals; bins with fewer than 30 records are not drawn. Lower panels: number of records in every bin (log "
        "scale; dotted line, 30 records). Solid lines are single target configurations: the TabPFN teacher and the MLP "
        "trained with hard labels, S(0.15), D(0.5, 1) and D(0.75, 4), the distillation configuration chosen most often "
        "over all cohorts and folds (Table F in S1 Appendix). The dashed line is the tuned distilled MLP of Table 3, "
        "whose configuration was chosen separately in each outer fold, so that it combines several configurations. "
        "Points above the diagonal indicate under-confidence. ECE, expected calibration error, computed from all bins. "
        "No temperature scaling was applied.")


def main(path):
    d = docx.Document(path)
    P = list(d.paragraphs)
    T2, T3 = d.tables[1], d.tables[2]
    i3 = next(i for i, p in enumerate(P) if p.text.startswith("Table 3. Macro one-versus-rest AUROC"))
    assert P[i3 + 1].text == "Notes. Format as in Table 2."
    # 1. reproduce existing Table 3 and check the two metric files agree
    worst = consistency()
    lab2full = dict(ROWS)
    for row in T3.rows[1:]:
        m = lab2full[row.cells[0].text]
        for j, (c, col) in enumerate(OLD_COLS, 1):
            assert row.cells[j].text == cell(m, c, col, 2), (row.cells[0].text, c, col, row.cells[j].text)
    print("existing Table 3 reproduced; full-metrics vs analysis file max abs diff", worst)
    # 2. new Table 3 from the 6-column layout of Table 2
    el = copy.deepcopy(T2._tbl)
    tb = Table(el, T3._parent)
    body = copy.deepcopy(tb.rows[1]._tr)
    for row in list(tb.rows[1:]):
        el.remove(row._tr)
    for title, col, dec in PANELS:
        el.append(copy.deepcopy(body)); m = merge_row(tb.rows[-1]); set_cell(m, [title])
        for r in m.paragraphs[0].runs:
            r.italic = True
        for lab, name in ROWS:
            el.append(copy.deepcopy(body)); row = tb.rows[-1]
            set_cell(row.cells[0], [lab])
            for j, c in enumerate(C, 1):
                set_cell(row.cells[j], [cell(name, c, col, dec)])
    T3._tbl.addprevious(el)
    T3._tbl.getparent().remove(T3._tbl)
    set_par(P[i3], CAP3)
    P[i3 + 1].runs[1].text = NOTES3
    # 3. figure captions
    span = json.load(open(RUNINFO))["Fig3"]["y_span_pp"]
    for prefix, (title, legend) in (("Fig 2. ", FIG2), ("Fig 3. ", FIG3), ("Fig 4. ", FIG4)):
        p = next(q for q in P if q.text.startswith(prefix))
        assert len(p.runs) == 2 and p.runs[0].bold
        p.runs[0].text = title
        p.runs[1].text = legend.format(span=span)
    # 4. calibration paragraph: Fig 4 sentence
    info = json.load(open(RUNINFO))["Fig4"]["models"]
    e1, e2 = info["ptbxl_natural15160/mlp_D_a0.75_T4"]["ECE"], info["chapman_natural/mlp_D_a0.75_T4"]["ECE"]
    cal = next(q for q in P if q.text.startswith("Macro F1 and probability quality did not move together"))
    old = " Post hoc recalibration, such as temperature scaling, was not studied."
    assert cal.text.endswith(old) and len(cal.runs) == 1
    cal.runs[0].text = cal.runs[0].text[: -len(old)] + (
        f" In the reliability diagrams of single configurations (Fig 4), D(0.75, 4), the distillation configuration "
        f"chosen most often, was strongly under-confident (ECE {e1:.1f}% and {e2:.1f}% in the two eligible cohorts), "
        f"whereas D(0.5, 1) lay close to the diagonal; the tuned distilled MLP, which combines the configurations chosen "
        f"in different folds, lay between them.") + old
    d.save(path)
    print("saved", path)


if __name__ == "__main__":
    main(sys.argv[1])
