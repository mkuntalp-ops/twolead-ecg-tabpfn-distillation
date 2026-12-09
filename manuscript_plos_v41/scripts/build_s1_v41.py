#!/usr/bin/env python3
"""v41: S1 Appendix revision.

- Section 2: PTB-XL exclusion of patients whose recordings mapped to more than one class (count from the cohort file).
- Table G and H captions: cross-reference to Tables 4 and 5 of the main text (Table H is now also shown there).
- Table T (reporting coverage): table numbers and the controls added in revision.
- New Section 9, "Analyses added during peer review", with Tables U-AA, all generated from stored CSVs:
  U  per-partition differences of the revision controls (five-partition cohorts)
  V  tuned MLP by initialization seed
  W  all metrics of the models added in revision
  X  size-matched XGBoost reference models
  Y  temperature scaling: temperatures and metrics before and after
  Z  temperature scaling: paired differences after scaling
  AA Chapman-Shaoxing duplicate recordings: partition-averaged intervals with and without them
  plus a paragraph on the partition audit.
Checks: Table AA "all records" cells must equal the Chapman cells of the existing Table H; Table W Macro F1 must equal
the matching Table 6 (b) cells of the main text.

Usage: python build_s1_v41.py <S1_Appendix.docx> <Manuscript.docx>   (edits the S1 file in place)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import docx
import numpy as np
import pandas as pd
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

import build_results_v41 as BR

RES = BR.RES
C = BR.C
LAB = {"ptbxl_quota5000": "PTB-XL quota-5000", "ptbxl_natural5000": "PTB-XL natural-5000",
       "ptbxl_natural15160": "PTB-XL eligible-15,160", "chapman_quota5000": "Chapman quota-5000",
       "chapman_natural": "Chapman eligible-9,315"}
C5 = ["ptbxl_quota5000", "ptbxl_natural5000", "chapman_quota5000"]
fx = BR.fx

w5c = pd.read_csv(RES / "wp5_revision/summary/wp5_contrasts_per_seed.csv")
w5m = BR.w5m
rav = pd.read_csv(RES / "wp5_revision/summary_ravg/ravg_contrasts_summary.csv")
cost = BR.cost
TS = RES / "wp5_revision/temperature_scaling"
tst, tsm, tss = (pd.read_csv(TS / f) for f in ("ts_temperatures.csv", "ts_metrics_per_seed.csv", "ts_contrasts_summary.csv"))
dup = pd.read_csv(RES / "wp3/sensitivity_chapman_dup/contrasts_pooled.csv")
audit = pd.read_csv(RES / "wp5_revision/matlab_crosscheck/wp5_partition_audit.csv")
wfm = pd.read_csv(RES / "wp5_revision/withinfold_auroc/wf_metrics_per_seed.csv")   # audit fix (PAPER-002)

CON_U = [(lab, con) for _, lab, (src, con) in BR.PANEL_A if src == "w5"]
# audit fix (CODE-002): every tuned-MLP row (spec "t") gets the prefix, not only the first row of its group
MODELS_W = [(lab if spec[0] != "t" else f"Tuned MLP, {lab[0].lower() + lab[1:]}", spec)
            for grp, lab, spec in BR.PANEL_B if spec[0] in ("m", "t")]
assert sum(lab.startswith("Tuned MLP, ") for lab, _ in MODELS_W) == 4
CON_T = {"D_tuned - S_tuned": "Distillation − smoothing (tuned)", "D_tuned - EM_tuned": "Distillation − entropy-matched (tuned)",
         "D_tuned - H": "Distillation (tuned) − hard labels"}
TS_MODELS = {"H": "MLP, hard labels", "S_fixed": "MLP, smoothing ε = 0.15", "D_fixed": "MLP, distillation α = 0.5, T = 1",
             "S_tuned": "MLP, smoothing (tuned)", "EM_tuned": "MLP, entropy-matched (tuned)", "D_tuned": "MLP, distillation (tuned)"}
TS_CON = {"D_tuned - H": "Distillation (tuned) − hard labels", "D_fixed - H": "Distillation (fixed) − hard labels",
          "D_tuned - S_tuned": "Distillation − smoothing (tuned)", "D_tuned - EM_tuned": "Distillation − entropy-matched (tuned)"}
TS_MET = [("ECE_top_label_15bin", "ECE (pp)", 2), ("NLL", "NLL (nats)", 3), ("Brier", "Brier score", 3)]
TGT = {"xgbsmall_H": "Hard labels", "xgbsmall_S_e0.15": "Smoothing ε = 0.15", "xgbsmall_D_a0.50_T1": "Distillation α = 0.5, T = 1"}
H_LABELS = {"D_tuned - S_tuned": "Distillation − smoothing (tuned)", "D_tuned - EM_tuned": "Distillation − entropy-matched (tuned)",
            "D_tuned - H": "Distillation (tuned) − hard labels", "S_tuned - H": "Smoothing (tuned) − hard labels",
            "EM_tuned - H": "Entropy-matched (tuned) − hard labels",
            "D_fixed - S_fixed": "Distillation − smoothing (fixed α = 0.5, ε = 0.15)",
            "D_fixed - H": "Distillation (fixed) − hard labels"}


def ci(d, lo, hi, dec=2):
    return fx(f"{d:+.{dec}f} [{lo:+.{dec}f}, {hi:+.{dec}f}]")


def summ(r, dec=2):
    if r.n_partitions > 1:
        return fx(f"{r['mean']:+.{dec}f} ± {r.sd:.{dec}f} ({int(r.n_pos)}, {int(r.n_ci_above0)}, {int(r.n_ci_below0)})")
    return ci(r["mean"], r.lo, r.hi, dec)


# ------------------------------------------------------------------------------------------------ tables
def table_U():
    rows = []
    for c in C5:
        for lab, con in CON_U:
            g = w5c[(w5c.learner == "mlp") & (w5c.contrast == con) & (w5c.cohort == c)].set_index("seed").sort_index()
            assert list(g.index) == [42, 43, 44, 45, 46]
            rows.append([LAB[c], lab] + [ci(r.d_macro_F1, r.lo, r.hi) for _, r in g.iterrows()])
    return ["Cohort", "Contrast"] + [f"Partition {s}" for s in range(42, 47)], rows


def table_V():
    rows = []
    for c in C:
        for con, lab in CON_T.items():
            cells = []
            for r in range(3):
                g = w5c[(w5c.learner == f"tmlp_r{r}") & (w5c.contrast == con) & (w5c.cohort == c)]
                g = g.rename(columns={"lo": "d_macro_F1_lo", "hi": "d_macro_F1_hi"})
                cells.append(BR.contrast_cell(g))
            ra = rav[(rav.contrast == con) & (rav.cohort == c)]
            assert len(ra) == 1
            rows.append([LAB[c], lab] + cells + [BR.summary_cell(ra.iloc[0])])
    return ["Cohort", "Contrast", "Seed r = 0", "Seed r = 1", "Seed r = 2", "Mean of the three seeds"], rows


def model_metrics(spec, c, col):
    if spec[0] == "t":
        s = [w5m[(w5m.learner == f"tmlp_r{r}") & (w5m.model == spec[1]) & (w5m.cohort == c)].set_index("seed")[col]
             for r in range(3)]
        return pd.concat(s, axis=1).mean(axis=1)
    return w5m[(w5m.learner == spec[1]) & (w5m.model == spec[2]) & (w5m.cohort == c)][col]


def table_W():
    cols = [("macro_F1", 2), ("macro_AUROC", 2), ("NLL", 3), ("Brier", 3), ("ECE_top_label_15bin", 2)]
    rows = []
    for c in C:
        for lab, spec in MODELS_W:
            v = [model_metrics(spec, c, col) for col, _ in cols]
            assert all(len(x) in (1, 5) for x in v)
            rows.append([LAB[c], lab] + [f"{x.mean():.{dec}f}" for x, (_, dec) in zip(v, cols)])
    return ["Cohort", "Model", "Macro F1 (%)", "Macro AUROC (%)", "NLL (nats)", "Brier", "ECE, top-label (%)"], rows


def table_X():
    rows = []
    for c in C:
        for m, lab in TGT.items():
            r = cost[(cost.cohort == c) & (cost.model == m)]
            assert len(r) == 1; r = r.iloc[0]
            assert abs(r.test_F1_refit - r.test_F1_stored) < 1e-9
            assert (int(r.best_iter) + 1) * 5 == int(r.n_trees)   # audit fix (CODE-002): rounds = best_iter + 1
            rows.append([LAB[c], lab, f"{int(r.best_iter) + 1}", f"{int(r.n_trees):,}", f"{int(r.stored_parameters):,}",
                         f"{r.size_ubj_bytes / 1000:.0f}", f"{r.latency_1_record_ms:.3f}", f"{r.latency_1000_records_ms:.2f}"])
    return ["Cohort", "Target", "Boosting rounds", "Trees", "Stored values", "Serialized size (kB)",
            "Latency, 1 record (ms)", "Latency, 1,000 records (ms)"], rows


def table_Y():
    rows = []
    for c in C:
        for m, lab in TS_MODELS.items():
            t = tst[(tst.cohort == c) & (tst.model == m)].tau
            g = tsm[(tsm.cohort == c) & (tsm.model == m)]
            cells = [f"{t.median():.2f} [{t.min():.2f}, {t.max():.2f}]"]
            for col, _, dec in TS_MET:
                for s in ("raw", "ts"):
                    cells.append(f"{g[g.scaling == s][col].mean():.{dec}f}")
            rows.append([LAB[c], lab] + cells)
    return ["Cohort", "Model", "τ, median [range]", "ECE before (%)", "ECE after (%)", "NLL before", "NLL after",
            "Brier before", "Brier after"], rows


def table_Z():
    rows = []
    for con, lab in TS_CON.items():
        for col, mlab, dec in TS_MET:
            cells = []
            for c in C:
                r = tss[(tss.kind == "after_scaling") & (tss.contrast == con) & (tss.metric == col) & (tss.cohort == c)]
                assert len(r) == 1
                cells.append(summ(r.iloc[0], dec))
            rows.append([lab, mlab] + cells)
    return ["Contrast", "Metric"] + [LAB[c] for c in C], rows


AB_MODELS = [("teacher_tabpfn", "teacher", "TabPFN teacher")] + [
    (l, m, f"{L}, {lab}") for l, L in (("mlp", "MLP"), ("xgb", "XGBoost"))
    for m, lab in (("H", "hard labels"), ("S_fixed", "smoothing ε = 0.15"), ("D_fixed", "distillation α = 0.5, T = 1"),
                   ("S_tuned", "smoothing (tuned)"), ("EM_tuned", "entropy-matched (tuned)"),
                   ("D_tuned", "distillation (tuned)"))]


def table_AB():
    """Fold-averaged versus pooled macro AUROC (audit finding PAPER-002)."""
    rows = []
    w = wfm[wfm.scaling == "raw"]
    for lrn, m, lab in AB_MODELS:
        cells = []
        for c in C:
            g = w[(w.cohort == c) & (w.learner == lrn) & (w.model == m)]
            assert len(g) in (1, 5)
            cells.append(f"{g.macro_AUROC_within.mean():.2f} / {g.macro_AUROC_pooled.mean():.2f}")
        rows.append([lab] + cells)
    return ["Model"] + [LAB[c] for c in C], rows


def table_AA(T_H):
    rows = []
    h = {(r.cells[0].text, r.cells[1].text): r for r in T_H.rows[1:]}
    hcols = [cell.text for cell in T_H.rows[0].cells]
    for lrn, slab in (("mlp", "MLP"), ("xgb", "XGBoost")):
        for con, lab in H_LABELS.items():
            cells = []
            for c in ("chapman_quota5000", "chapman_natural"):
                for scope in ("all", "excl_dup"):
                    r = dup[(dup.learner == lrn) & (dup.contrast == con) & (dup.cohort == c) & (dup.scope == scope)]
                    assert len(r) == 1; r = r.iloc[0]
                    cells.append(ci(r.d_macro_F1, r.d_macro_F1_lo, r.d_macro_F1_hi))
                    if scope == "all":   # must equal the existing Table H cell
                        assert h[(slab, lab)].cells[hcols.index(LAB[c])].text == cells[-1], (slab, lab, c)
            rows.append([slab, lab] + cells)
    return ["Student", "Contrast", "Chapman quota-5000, all records", "Chapman quota-5000, duplicates removed",
            "Chapman eligible-9,315, all records", "Chapman eligible-9,315, duplicates removed"], rows


# ------------------------------------------------------------------------------------------------ docx helpers
def set_runs(p: Paragraph, parts):
    """parts: list of (text, bold); reuses the first runs' formatting."""
    runs = p.runs
    while len(runs) < len(parts):
        runs[-1]._r.addnext(copy.deepcopy(runs[-1]._r)); runs = p.runs
    for r, (t, b) in zip(runs, parts):
        r.text = t; r.bold = b
    for r in runs[len(parts):]:
        r._r.getparent().remove(r._r)


def new_par_after(anchor_el, template: Paragraph, parts):
    el = copy.deepcopy(template._p); anchor_el.addnext(el)
    p = Paragraph(el, template._parent); set_runs(p, parts)
    return p


def new_table_after(anchor_el, template: Table, header, rows):
    el = copy.deepcopy(template._tbl)
    trs = el.findall(qn("w:tr"))
    head_tr, body_tr = trs[0], trs[1]
    for tr in trs:
        el.remove(tr)
    grid = el.find(qn("w:tblGrid"))
    for g in list(grid):
        grid.remove(g)
    for _ in header:
        grid.append(copy.deepcopy(template._tbl.find(qn("w:tblGrid"))[0]))

    def make(tr_tmpl, values):
        tr = copy.deepcopy(tr_tmpl)
        tcs = tr.findall(qn("w:tc"))
        for tc in tcs[1:]:
            tr.remove(tc)
        base = tcs[0]
        tr.remove(base)
        for v in values:
            tc = copy.deepcopy(base)
            ps = tc.findall(qn("w:p"))
            for p_ in ps[1:]:
                tc.remove(p_)
            rs = ps[0].findall(qn("w:r"))
            for r_ in rs[1:]:
                ps[0].remove(r_)
            rs[0].find(qn("w:t")).text = v
            rs[0].find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            tr.append(tc)
        return tr
    el.append(make(head_tr, header))
    for r in rows:
        assert len(r) == len(header)
        el.append(make(body_tr, r))
    anchor_el.addnext(el)
    return el


CAP = {
    "U": ("Table U.", "Controls added during peer review (MLP student): paired differences in Macro F1 (pp) in each "
          "partition of the five-partition cohorts, with 95% patient-blocked bootstrap intervals (B = 2,000 per "
          "partition). All models are tuned on student-validation Macro F1. Dxgb and EMxgb, distillation and "
          "entropy-matched targets from the XGBoost teacher; Dshuf, TabPFN teacher vectors permuted within class; "
          "Dcmean, class-mean TabPFN teacher vector; prior, validation-tuned prior (logit) correction; class-weighted, "
          "inverse-frequency class weights. These are the values summarized in Table 6 (a); single-partition cohorts "
          "are shown there."),
    "V": ("Table V.", "Tuned MLP: paired differences in Macro F1 (pp) for each of the three initialization seeds r and "
          "for their mean, which is the value shown in Table 6 (a). Five-partition cohorts: mean ± SD over partitions "
          "(number of partitions with a positive difference, with an interval above zero, with an interval below zero); "
          "single-partition cohorts: difference [95% patient-blocked bootstrap interval]. B = 2,000; for the mean of "
          "the three seeds each bootstrap resample is applied to all three."),
    "W": ("Table W.", "All metrics of the models added during peer review (mean over partitions; tuned MLP also averaged "
          "over the three initialization seeds). Definitions as in Table I. Macro F1 values are those of Table 6 (b). "
          "Macro AUROC is computed on the pooled out-of-fold predictions, as in Table I; for tuned models it is "
          "affected by fold-to-fold differences in probability scale (see Table AB)."),
    "X": ("Table X.", "Size-matched XGBoost (maximum depth 3, learning rate 0.3, at most 135 rounds) on the reference fold "
          "(first partition, fold 1) of each cohort, after truncation at the early-stopping iteration. Stored values: "
          "one feature index and one threshold per split node and one value per leaf; serialized size of the UBJ file. "
          "Latencies on one CPU thread of the workstation of Table 7. Boosting rounds include the early-stopping round; "
          "each round adds five trees, one per class. Serialized sizes in decimal kilobytes (1 kB = 1,000 bytes). "
          "Every refitted model reproduced its stored test Macro F1 exactly."),
    "Y": ("Table Y.", "Post hoc temperature scaling of the MLP students, added after the calibration results had been "
          "seen. τ was fitted per outer fold on the student-validation predictions (NLL, 0.05 ≤ τ ≤ 20) and applied to "
          "the outer-test predictions of that fold; median and range over all outer folds and partitions. τ > 1 "
          "softens and τ < 1 sharpens the predicted probabilities. Metrics are means over partitions of the pooled "
          "out-of-fold predictions before and after scaling; Macro F1 is unchanged by scaling."),
    "Z": ("Table Z.", "Post hoc temperature scaling: paired differences after scaling of both models. Format as in "
          "Table 4: five-partition cohorts, mean ± SD (number of partitions with a positive difference, with a 95% "
          "interval above zero, with an interval below zero); single-partition cohorts, difference [95% interval]. "
          "Patient-blocked bootstrap, B = 2,000, with the indices of the main analysis; τ was not refitted within the "
          "bootstrap. Negative values favour the first model. Not adjusted for multiplicity."),
    "AB": ("Table AB.", "Post hoc comparison, added after the results had been seen: macro one-versus-rest AUROC (%) "
           "computed within each outer fold and averaged over the five folds (first value, as in Table 3 of the main "
           "text) and computed on the pooled out-of-fold predictions of the five folds (second value, as in Table I); "
           "means over partitions. In tuned models the folds may use different targets and therefore different "
           "probability scales, and the pooled value then also compares scores across these scales; for models with "
           "one configuration in every fold the two values are close."),
    "AA": ("Table AA.", "Chapman-Shaoxing duplicate recordings: post hoc partition-averaged paired differences in Macro F1 "
           "(pp) with 95% intervals (B = 10,000) when all records are scored, as in Table H, and when both members of "
           "each pair of recordings with identical signals are removed from scoring (no model was refitted)."),
}


def audit_text():
    a = audit
    f = lambda chk: a[a.check == chk]  # noqa: E731
    n_folds = len(f("record overlap train/val/test"))
    assert (f("record overlap train/val/test").value == 0).all() and (f("patient overlap (train+val)-test").value == 0).all()
    assert f("every record in outer test exactly once")["pass"].all() and f("train+val+test cover cohort")["pass"].all()
    dupr = f("duplicate feature vectors within cohort (groups)").groupby("cohort").value.max()
    tr_all = f("test rows with an exact feature duplicate in train+val")
    trc = tr_all.groupby("cohort").value.max()
    tr = tr_all[tr_all.cohort.str.startswith("chapman")]   # audit fix (CODE-002): Chapman folds only
    assert len(tr) == 30 and (tr_all[~tr_all.cohort.str.startswith("chapman")]["pass"].astype(bool)).all()
    assert (dupr[[c for c in C if c.startswith("ptbxl")]] == 0).all() and (trc[[c for c in C if c.startswith("ptbxl")]] == 0).all()
    dev = f("max class-share deviation of train/val/test vs cohort (pp)").value.max()
    return (f"Partition audit. After the experiments, the stored indices of all {n_folds} outer folds of the 17 partitions "
            f"were checked with a second program (MATLAB R2026b): student-training, student-validation and test sets "
            f"were disjoint at record and patient level and together covered the cohort, every record received exactly "
            f"one outer-test prediction per partition, labels and record identifiers matched the feature files, and the "
            f"class shares of the three sets differed from those of the cohort by at most {dev:.2f} pp. No two PTB-XL "
            f"records had identical feature vectors. Chapman eligible-9,315 contained {int(dupr['chapman_natural'])} "
            f"pairs of recordings with identical signals and diagnostic entries under different record identifiers "
            f"({int(dupr['chapman_quota5000'])} of them in Chapman quota-5000), and in {int((~tr['pass'].astype(bool)).sum())} "
            f"of the {len(tr)} Chapman outer folds at least one test record (at most {int(trc.max())}) had a duplicate in "
            f"the training or validation set of that fold. Table AA and the Results show the effect of removing them from "
            f"scoring; because no model was refitted, a small effect of the duplicates on training and on selection "
            f"in the student-validation set cannot be excluded.")


def main(s1_path, ms_path):
    d = docx.Document(s1_path)
    P = list(d.paragraphs)
    T = d.tables
    # --- Section 2: PTB-XL exclusion
    pm = next(p for p in P if p.text.startswith("PTB-XL: diagnostic statements"))
    old = "other multi-superclass combinations excluded."
    BR.rep(pm, old, old + " A patient was kept only if all classifiable recordings of that patient "
                                              "mapped to the same class; 431 of 15,591 adult PTB-XL patients "
                                              "with a classifiable recording were excluded for this reason before the "
                                              "first eligible recording was taken.")
    ms = docx.Document(ms_path)
    assert any("431 of 15,591 adult patients" in p.text for p in ms.paragraphs), "main-text count differs"
    # --- Table G and H captions
    pg = next(p for p in P if p.text.startswith("Table G."))
    BR.rep(pg, "these are the values summarized in Table 4.", "these are the values summarized in Tables 4 and 5.")
    ph = next(p for p in P if p.text.startswith("Table H."))
    BR.rep(ph, "The point estimates equal the means in Table 4;",
           "For the five-partition cohorts the same intervals are shown in Tables 4 and 5 of the main text; for the "
           "single-partition cohorts, Tables 4 and 5 show the per-partition intervals (B = 2,000), which differ "
           "slightly from those here. The point estimates equal the means of the per-partition differences;")
    # --- Table T
    tt = T[19]
    upd = {"Objectives": "Introduction (five questions)",
           "Model development": "Results, from Cohorts and overall performance to Controls added during peer review; "
                                "S1 Appendix, Sections 3, 4 and 9",
           "Model performance": "Tables 2–6; Figs 2–4; S1 Appendix, Sections 4–7 and 9",
           "Usability": "Choice of student; Table 7 and Table X in S1 Appendix (size and latency; no deployment study)",
           "Class imbalance": "Data sources and cohorts; Outcomes and statistical analysis (quota versus natural cohorts; "
                              "Macro F1; no resampling); class-weighted and prior-corrected baselines (Controls added "
                              "during peer review)",
           "Model output": "Outcomes and statistical analysis (class probabilities; argmax decision); post hoc temperature "
                           "scaling (Controls added during peer review; Tables Y and Z in S1 Appendix)"}
    for r in tt.rows:
        k = r.cells[0].text
        if k in upd:
            BR.set_cell(r.cells[1], [upd.pop(k)])
    assert not upd, upd
    # --- Table A: rr_ent definition (audit PAPER-008 / CODE-007)
    rr = next(r for r in T[0].rows if r.cells[0].text == "RR series")
    BR.rep(rr.cells[1].paragraphs[0], "the entropy (log2) of an eight-bin density histogram of RR between 300 and 1,900 ms.",
           "a histogram entropy, −Σ h log2 h over the non-empty bins of an eight-bin histogram of RR between 300 and "
           "1,900 ms, in which h is the bin density per millisecond rather than the bin probability (a rescaled "
           "entropy, unchanged from the original extractor).")
    # --- Table I: pooled AUROC note (audit PAPER-002)
    BR.rep(next(p for p in P if p.text.startswith("Table I.")), "with abnormal as the positive class.",
           "with abnormal as the positive class. All metrics are computed on the pooled out-of-fold predictions of "
           "each partition; for macro AUROC of tuned models this also compares scores across folds with different "
           "probability scales, and the fold-averaged values used in Table 3 of the main text are given in Table AB.")
    # --- Section 9
    head8 = next(p for p in P if p.text.startswith("Section 8."))
    cap_t = next(p for p in P if p.text.startswith("Table H."))
    body_t = next(p for p in P if p.text.startswith("Confusion matrices for every"))
    first_t = next(p for p in P if p.text.startswith("Table I."))
    anchor = T[19]._tbl
    h9 = new_par_after(anchor, head8, [("Section 9. Analyses added during peer review", None)])
    intro = new_par_after(h9._p, first_t, [(
        "The analyses in this section were added during peer review and run after all original results, including "
        "those on the outer test folds, had been seen; they are exploratory. The controls in Tables U–X were "
        "requested in peer review and followed a protocol frozen before they were run. The temperature scaling in "
        "Tables Y and Z, also requested in peer review, was added after that protocol. The partition audit and the "
        "duplicate-recording analysis in Table AA arose from an audit of the stored partitions, and the AUROC "
        "comparison in Table AB from a final consistency check of the revised analyses. Source files: "
        "results/wp5_revision/ in the code repository.", None)])
    last = intro._p
    tables = {"U": table_U(), "V": table_V(), "W": table_W(), "X": table_X(), "Y": table_Y(), "Z": table_Z(),
              "AA": table_AA(T[7]), "AB": table_AB()}
    for key in ("U", "V", "W", "X", "Y", "Z", "AA", "AB"):
        if key == "AA":
            last = new_par_after(last, body_t, [(audit_text(), None)])._p
        lab, text = CAP[key]
        cap = new_par_after(last, cap_t, [(lab, True), (" ", None), (text, None)])
        header, rows = tables[key]
        last = new_table_after(cap._p, T[7], header, rows)
    # --- check Table W Macro F1 against Table 6 (b) of the main text
    t6 = next(t for t in ms.tables if "Logistic regression" in " ".join(c.text for c in t.columns[0].cells + t.columns[1].cells))
    hdr6 = [c.text for c in t6.rows[0].cells]
    n_chk = 0
    for lab, spec in MODELS_W:
        lab6 = lab.replace("Tuned MLP, ", "")
        lab6 = lab6[0].upper() + lab6[1:]
        r6 = [r for r in t6.rows if r.cells[1].text == lab6]
        if not r6:
            continue
        for c in C:
            v6 = r6[0].cells[hdr6.index(LAB[c])].text.split(" ±")[0]
            assert v6 == f"{model_metrics(spec, c, 'macro_F1').mean():.2f}", (lab, c, v6)
            n_chk += 1
    print("Table W vs Table 6 (b) Macro F1 cells checked:", n_chk)
    d.save(s1_path)
    json.dump({k: {"n_rows": len(v[1]), "n_cols": len(v[0])} for k, v in tables.items()}, sys.stdout); print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
