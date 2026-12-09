#!/usr/bin/env python3
"""v41 Results section: tables generated from stored outputs and text revisions (PONE-D-26-55496 revision).

Tables (all values read from stored CSVs; nothing typed by hand):
  Table 2  - XGBoost rows reordered to the MLP order and the fixed XGBoost smoothing row added (R1-17).
  Table 4/5 - former Table 4 split by student (R1-18); five-partition cells get a second line with the post hoc
              partition-averaged interval (former Table H in S1 Appendix).
  Table 6  - new: controls added during peer review (WP5).
  Table 7  - former Table 5, with a size-matched XGBoost row.
Before any change, the script regenerates the existing Table 2 and Table 4 cells from the CSVs and stops if any
differs from the document.

Usage: python build_results_v41.py <Manuscript.docx>   (edits the file in place; keep a copy)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import docx
import numpy as np
import pandas as pd
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from docx.table import Table

ROOT = Path(__file__).resolve().parents[4]          # revizyon_v22
RES = ROOT / "results"
C = ["ptbxl_quota5000", "ptbxl_natural5000", "ptbxl_natural15160", "chapman_quota5000", "chapman_natural"]
MINUS = "−"


def fx(s: str) -> str:
    return s.replace("-", MINUS)


# ----------------------------------------------------------------------------------------------- formatting
def model_cell(v: pd.Series) -> str:
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.iloc[0]:.2f}"


def contrast_cell(g: pd.DataFrame, col="d_macro_F1") -> str:
    if len(g) > 1:
        return fx(f"{g[col].mean():+.2f} ± {g[col].std(ddof=1):.2f} "
                  f"({int((g[col] > 0).sum())}, {int((g[col + '_lo'] > 0).sum())}, {int((g[col + '_hi'] < 0).sum())})")
    r = g.iloc[0]
    return fx(f"{r[col]:+.2f} [{r[col + '_lo']:+.2f}, {r[col + '_hi']:+.2f}]")


def summary_cell(r: pd.Series) -> str:
    if r.n_partitions > 1:
        return fx(f"{r['mean']:+.2f} ± {r.sd:.2f} ({int(r.n_pos)}, {int(r.n_ci_above0)}, {int(r.n_ci_below0)})")
    return fx(f"{r['mean']:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]")


# ----------------------------------------------------------------------------------------------- docx helpers
def set_par(p: Paragraph, text: str):
    rs = p.runs
    rs[0].text = text
    for r in rs[1:]:
        r._r.getparent().remove(r._r)


def set_cell(cell, lines: list[str]):
    ps = cell.paragraphs
    for p in ps[1:]:
        p._p.getparent().remove(p._p)
    set_par(ps[0], lines[0])
    prev = ps[0]
    for ln in lines[1:]:
        n = copy.deepcopy(prev._p)
        prev._p.addnext(n)
        q = Paragraph(n, prev._parent)
        set_par(q, ln)
        prev = q


def rep(p: Paragraph, old: str, new: str):
    hits = [r for r in p.runs if old in r.text]
    assert len(hits) == 1 and hits[0].text.count(old) == 1, old
    hits[0].text = hits[0].text.replace(old, new)


def clone_par_after(anchor_el, template: Paragraph, runs: list[tuple[str, str]]):
    """New paragraph after anchor element, formatted like template. runs: (text, kind) kind in plain/bold/italic."""
    n = copy.deepcopy(template._p)
    for r in list(n.findall(qn("w:r"))):
        n.remove(r)
    anchor_el.addnext(n)
    q = Paragraph(n, template._parent)
    src = {"plain": [r for r in template.runs if not r.bold and not r.italic],
           "bold": [r for r in template.runs if r.bold], "italic": [r for r in template.runs if r.italic]}
    for text, kind in runs:
        base = (src[kind] or src["plain"] or template.runs)[0]
        r = copy.deepcopy(base._r)
        n.append(r)
        Run(r, q).text = text
    return q


def drop_first_column(tbl: Table):
    for tr in tbl._tbl.tr_lst:
        tr.remove(tr.tc_lst[0])
    grid = tbl._tbl.tblGrid
    grid.remove(grid.findall(qn("w:gridCol"))[0])


def merge_row(row):
    a = row.cells[0]
    merged = a.merge(row.cells[-1])
    return merged


# ----------------------------------------------------------------------------------------------- data
w3m = pd.read_csv(RES / "wp3/summary/wp3_metrics_per_seed.csv")
w3c = pd.read_csv(RES / "wp3/summary/wp3_contrasts_per_seed.csv")
w3p = pd.read_csv(RES / "wp3/summary/wp3_contrasts_pooled.csv")
w5m = pd.read_csv(RES / "wp5_revision/summary/wp5_models_per_seed.csv")
w5c = pd.read_csv(RES / "wp5_revision/summary/wp5_contrasts_summary.csv")
w5r = pd.read_csv(RES / "wp5_revision/summary_ravg/ravg_contrasts_summary.csv")
toof = pd.read_csv(RES / "wp5_revision/summary/wp5_teacher_inner_oof.csv")
cost = pd.read_csv(RES / "wp5_revision/cost/xgbsmall_reference_models.csv")


def w3_model(learner, model, c):
    return w3m[(w3m.learner == learner) & (w3m.model == model) & (w3m.cohort == c)].macro_F1


def w5_model(learner, model, c):
    return w5m[(w5m.learner == learner) & (w5m.model == model) & (w5m.cohort == c)].macro_F1


def tuned_mlp(model, c):  # mean over the three initialization seeds within each partition
    s = [w5m[(w5m.learner == f"tmlp_r{r}") & (w5m.model == model) & (w5m.cohort == c)].set_index("seed").macro_F1
         for r in range(3)]
    return pd.concat(s, axis=1).mean(axis=1)


def teacher_oof(col, c):
    return toof[toof.cohort == c].groupby("seed")[col].mean()


ROW2 = {"TabPFN teacher": ("teacher_tabpfn", "teacher"),
        "MLP, hard labels": ("mlp", "H"), "MLP, smoothing ε = 0.15": ("mlp", "S_fixed"),
        "MLP, distillation α = 0.5, T = 1": ("mlp", "D_fixed"), "MLP, smoothing (tuned)": ("mlp", "S_tuned"),
        "MLP, entropy-matched (tuned)": ("mlp", "EM_tuned"), "MLP, distillation (tuned)": ("mlp", "D_tuned"),
        "XGBoost, hard labels": ("xgb", "H"), "XGBoost, smoothing ε = 0.15": ("xgb", "S_fixed"),
        "XGBoost, distillation α = 0.5, T = 1": ("xgb", "D_fixed"), "XGBoost, smoothing (tuned)": ("xgb", "S_tuned"),
        "XGBoost, entropy-matched (tuned)": ("xgb", "EM_tuned"), "XGBoost, distillation (tuned)": ("xgb", "D_tuned")}
XGB_ORDER = ["XGBoost, hard labels", "XGBoost, smoothing ε = 0.15", "XGBoost, distillation α = 0.5, T = 1",
             "XGBoost, smoothing (tuned)", "XGBoost, entropy-matched (tuned)", "XGBoost, distillation (tuned)"]
CON4 = {"Distillation − smoothing (tuned)": "D_tuned - S_tuned",
        "Distillation − entropy-matched (tuned)": "D_tuned - EM_tuned",
        "Distillation (tuned) − hard labels": "D_tuned - H", "Smoothing (tuned) − hard labels": "S_tuned - H",
        "Entropy-matched (tuned) − hard labels": "EM_tuned - H",
        "Distillation − smoothing (fixed α = 0.5, ε = 0.15)": "D_fixed - S_fixed",
        "Distillation (fixed) − hard labels": "D_fixed - H"}
STUDENT = {"MLP": "mlp", "XGBoost": "xgb"}


def t4_cell(learner, label, c):
    g = w3c[(w3c.learner == learner) & (w3c.contrast == CON4[label]) & (w3c.cohort == c)].sort_values("seed")
    return contrast_cell(g)


def pooled_line(learner, label, c):
    r = w3p[(w3p.learner == learner) & (w3p.contrast == CON4[label]) & (w3p.cohort == c)]
    assert len(r) == 1 and int(r.n_seeds.iloc[0]) == 5
    r = r.iloc[0]
    return fx(f"[{r.d_macro_F1_lo:+.2f}, {r.d_macro_F1_hi:+.2f}]")


# ----------------------------------------------------------------------------------------------- main
def main(path: str):
    d = docx.Document(path)
    P = list(d.paragraphs)
    T2, T3, T4, T5 = d.tables[1], d.tables[2], d.tables[3], d.tables[4]
    assert P[75].text.startswith("Table 2.") and P[83].text.startswith("Table 4.") and P[97].text.startswith("Table 5.")

    # --- 1. reproduce existing cells
    for row in T2.rows[1:]:
        lab = row.cells[0].text
        L, M = ROW2[lab]
        for j, c in enumerate(C, 1):
            assert row.cells[j].text == model_cell(w3_model(L, M, c)), (lab, c, row.cells[j].text)
    for row in T4.rows[1:]:
        L = STUDENT[row.cells[0].text]
        for j, c in enumerate(C, 2):
            assert row.cells[j].text == t4_cell(L, row.cells[1].text, c), (row.cells[1].text, c, row.cells[j].text)
    print("existing Table 2 and Table 4 cells reproduced from the stored CSVs")

    # --- 2. Table 2: XGBoost rows in MLP order + fixed smoothing row
    rows = {r.cells[0].text: r for r in T2.rows[1:]}
    tmpl = rows["MLP, smoothing ε = 0.15"]._tr
    new = copy.deepcopy(tmpl)
    rows["XGBoost, hard labels"]._tr.addnext(new)
    nrow = [r for r in T2.rows if r._tr is new][0]
    for run in nrow.cells[0].paragraphs[0].runs:
        if "MLP" in run.text:
            run.text = run.text.replace("MLP", "XGBoost")
    assert nrow.cells[0].text == "XGBoost, smoothing ε = 0.15", nrow.cells[0].text
    rows = {r.cells[0].text: r for r in T2.rows[1:]}
    tbl = T2._tbl
    for lab in XGB_ORDER:                        # move to the end in MLP order
        tr = rows[lab]._tr
        tbl.remove(tr)
        tbl.append(tr)
    for row in T2.rows[1:]:
        L, M = ROW2[row.cells[0].text]
        for j, c in enumerate(C, 1):
            set_cell(row.cells[j], [model_cell(w3_model(L, M, c))])

    # --- 3. Table 4 -> Table 4 (MLP) and Table 5 (XGBoost)
    t5_el = copy.deepcopy(T4._tbl)
    notes4 = P[84]
    cap5 = clone_par_after(notes4._p, P[83], [("Table 5. Paired differences in Macro F1 (percentage points) for the "
                                                 "XGBoost student, summarized as in Table 4; all contrasts are exploratory.",
                                                 "bold")])
    cap5._p.addnext(t5_el)
    T5x = Table(t5_el, T4._parent)
    notes5 = clone_par_after(t5_el, notes4, [("Notes.", "italic"), (" Format as in Table 4.", "plain")])
    for tb, keep in ((T4, "MLP"), (T5x, "XGBoost")):
        for row in list(tb.rows[1:]):
            if row.cells[0].text != keep:
                tb._tbl.remove(row._tr)
        for row in tb.rows[1:]:
            L = STUDENT[row.cells[0].text]
            lab = row.cells[1].text
            for j, c in enumerate(C, 2):
                lines = [t4_cell(L, lab, c)]
                if c not in ("ptbxl_natural15160", "chapman_natural"):
                    lines.append(pooled_line(L, lab, c))
                set_cell(row.cells[j], lines)
        drop_first_column(tb)
    set_par(P[83], "Table 4. Paired differences in Macro F1 (percentage points) for the MLP student, summarized as "
                   "specified in the analysis plan and with post hoc partition-averaged intervals; all contrasts are "
                   "exploratory.")
    assert [r.text for r in notes4.runs][0] == "Notes." and len(notes4.runs) == 2
    notes4.runs[1].text = (" Five-partition cohorts: first line, mean ± SD of the five partition-level differences, followed by "
              "(number of partitions with a positive difference, number whose 95% patient-blocked bootstrap interval "
              "lay above zero, number whose interval lay below zero; B = 2,000 per partition); second line, post hoc "
              "partition-averaged 95% interval (B = 10,000, the same resampled patients in every partition), added "
              "after the results had been seen, which reflects patient sampling only. Single-partition cohorts: "
              "difference with its 95% patient-blocked bootstrap interval (B = 2,000). Intervals are conditional on "
              "the fitted models and fixed partitions and are not adjusted for multiplicity.")

    # --- 4. Table 7 (former Table 5): size-matched XGBoost row
    set_par(P[97], P[97].text.replace("Table 5.", "Table 7.", 1))
    src = T5.rows[3]
    assert src.cells[0].text.startswith("XGBoost, distillation")
    nr = copy.deepcopy(src._tr)
    src._tr.addnext(nr)
    row = [r for r in T5.rows if r._tr is nr][0]
    stored = (cost.stored_parameters.min(), cost.stored_parameters.max())
    ubj = (cost.size_ubj_bytes.min() / 1000, cost.size_ubj_bytes.max() / 1000)
    l1 = (cost.latency_1_record_ms.min(), cost.latency_1_record_ms.max())
    l1k = (cost.latency_1000_records_ms.min(), cost.latency_1000_records_ms.max())
    assert len(cost) == 15 and (cost.test_F1_refit == cost.test_F1_stored).all() and cost.stored_le_mlp.all()
    vals = ["XGBoost, size-matched (hard labels, ε = 0.15 or α = 0.5, T = 1)",
            f"{stored[0]:,}–{stored[1]:,}", f"{ubj[0]:.0f}–{ubj[1]:.0f} kB",
            f"{l1[0]:.3f}–{l1[1]:.3f}", f"{l1k[0]:.2f}–{l1k[1]:.2f}"]
    for j, v in enumerate(vals):
        set_cell(row.cells[j], [v])
    P[98].runs[-1].text += (" The size-matched XGBoost row covers one model per target (hard labels, S(0.15) and "
                            "D(0.5, 1)) on the same reference folds; each was checked to reproduce its stored "
                            "predictions exactly.")

    # Table 6 (controls added during peer review) is built by build_table6 and inserted by build_text_v41
    return d, P, (T4, T5x, cap5, notes5)


PANEL_A = [
    ("XGBoost teacher", "Dxgb − smoothing (tuned)", ("w5", "Dxgb_tuned - S_tuned")),
    ("", "Dxgb − EMxgb (tuned)", ("w5", "Dxgb_tuned - EMxgb_tuned")),
    ("", "Distillation − Dxgb (tuned)", ("w5", "D_tuned - Dxgb_tuned")),
    ("Teacher structure", "Distillation − Dshuf (tuned)", ("w5", "D_tuned - Dshuf_tuned")),
    ("", "Distillation − Dcmean (tuned)", ("w5", "D_tuned - Dcmean_tuned")),
    ("Tuned MLP (mean of 3 seeds)", "Distillation − smoothing (tuned)", ("r", "D_tuned - S_tuned")),
    ("", "Distillation − entropy-matched (tuned)", ("r", "D_tuned - EM_tuned")),
    ("", "Distillation (tuned) − hard labels", ("r", "D_tuned - H")),
    ("Class imbalance", "Distillation (tuned) − hard labels + prior", ("w5", "D_tuned - H_prior")),
    ("", "Distillation (tuned) − class-weighted hard labels", ("w5", "D_tuned - Hw")),
    ("", "Distillation (tuned) + prior − hard labels + prior", ("w5", "D_tuned_prior - H_prior")),
]
PANEL_B = [
    ("Teachers, inner out-of-fold", "TabPFN (student-training set)", ("oof", "tabpfn_teacher_inner_oof_F1")),
    ("", "XGBoost (student-training set)", ("oof", "xgb_teacher_inner_oof_F1")),
    ("XGBoost teacher", "MLP, Dxgb (tuned)", ("m", "mlp", "Dxgb_tuned")),
    ("", "MLP, EMxgb (tuned)", ("m", "mlp", "EMxgb_tuned")),
    ("Teacher structure", "MLP, Dshuf (tuned)", ("m", "mlp", "Dshuf_tuned")),
    ("", "MLP, Dcmean (tuned)", ("m", "mlp", "Dcmean_tuned")),
    ("Tuned MLP (mean of 3 seeds)", "Hard labels", ("t", "H")),
    ("", "Smoothing (tuned)", ("t", "S_tuned")),
    ("", "Entropy-matched (tuned)", ("t", "EM_tuned")),
    ("", "Distillation (tuned)", ("t", "D_tuned")),
    ("Class imbalance", "MLP, hard labels + prior", ("m", "mlp", "H_prior")),
    ("", "MLP, class-weighted hard labels", ("m", "mlp", "Hw")),
    ("", "MLP, class-weighted + prior", ("m", "mlp", "Hw_prior")),
    ("", "MLP, distillation (tuned) + prior", ("m", "mlp", "D_tuned_prior")),
    ("", "XGBoost, hard labels + prior", ("m", "baselines", "xgb_H_prior")),
    ("", "XGBoost, class-weighted hard labels", ("m", "baselines", "xgb_Hw")),
    ("Other students", "XGBoost, tuned (hard labels)", ("m", "baselines", "xgb_tuned")),
    ("", "XGBoost, size-matched, hard labels", ("m", "baselines", "xgbsmall_H")),
    ("", "XGBoost, size-matched, smoothing ε = 0.15", ("m", "baselines", "xgbsmall_S_e0.15")),
    ("", "XGBoost, size-matched, distillation α = 0.5, T = 1", ("m", "baselines", "xgbsmall_D_a0.50_T1")),
    ("", "Logistic regression", ("m", "baselines", "lr_tuned")),
    ("", "Random forest", ("m", "baselines", "rf_tuned")),
]


def panel_a_cell(spec, c):
    src, con = spec
    df = w5c[(w5c.learner == "mlp")] if src == "w5" else w5r
    r = df[(df.contrast == con) & (df.cohort == c)]
    assert len(r) == 1, (con, c)
    return summary_cell(r.iloc[0])


def panel_b_cell(spec, c):
    if spec[0] == "oof":
        return model_cell(teacher_oof(spec[1], c))
    if spec[0] == "t":
        return model_cell(tuned_mlp(spec[1], c))
    return model_cell(w5_model(spec[1], spec[2], c))


def build_table6(template_el, parent):
    el = copy.deepcopy(template_el)                # original 7-column former Table 4 (Student | Contrast | cohorts)
    tb = Table(el, parent)
    hdr = tb.rows[0]
    set_cell(hdr.cells[0], ["Control"])
    set_cell(hdr.cells[1], ["Contrast or model"])
    body = tb.rows[1]._tr
    for row in list(tb.rows[1:]):
        el.remove(row._tr)

    def add(vals, panel=False):
        tr = copy.deepcopy(body)
        el.append(tr)
        row = tb.rows[-1]
        if panel:
            m = merge_row(row)
            set_cell(m, [vals])
            for rr in m.paragraphs[0].runs:
                rr.italic = True
            return
        for j, v in enumerate(vals):
            set_cell(row.cells[j], [v])

    add("(a) Paired differences in Macro F1, MLP student (percentage points)", panel=True)
    for grp, lab, spec in PANEL_A:
        add([grp, lab] + [panel_a_cell(spec, c) for c in C])
    add("(b) Macro F1 (%)", panel=True)
    for grp, lab, spec in PANEL_B:
        add([grp, lab] + [panel_b_cell(spec, c) for c in C])
    return el


if __name__ == "__main__":
    import build_text_v41 as bt
    path = sys.argv[1]
    d0 = docx.Document(path)
    t4_original = copy.deepcopy(d0.tables[3]._tbl)
    d, P, extra = main(path)
    bt.apply_text(d, P, extra, lambda parent: build_table6(t4_original, parent))
    d.save(path)
    print("saved", path)
