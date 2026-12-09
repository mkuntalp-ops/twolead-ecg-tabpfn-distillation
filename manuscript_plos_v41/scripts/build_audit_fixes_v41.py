#!/usr/bin/env python3
"""v41: corrections after the author-supplied AI audit (8 Dec 2026), approved by the author ("Hepsini düzelt").

- PAPER-002 / CODE-001: macro AUROC is reported within folds (averaged over the five outer folds); Table 3 (a),
  Abstract, Methods, Results and Discussion. Source: results/wp5_revision/withinfold_auroc/ (wp5_withinfold_auroc.py).
- PAPER-005: tuned-MLP interpretation (selected widths from the stored tuned-MLP grid files).
- PAPER-006 / CODE-004: one unit basis (decimal kB/MB) in Table 7 and the text; reproduction wording = test Macro F1.
- PAPER-007: Fig 1 and Fig 3 captions.
- PAPER-004: two recent TFM-distillation references (verified on arXiv 8 Dec 2026), ICLR versions of [15] and Adam,
  proceedings URLs for NeurIPS/PMLR papers; all later citations renumbered.
Every number is read from stored CSVs.

Usage: python build_audit_fixes_v41.py <Manuscript.docx>   (edits in place)
"""
from __future__ import annotations

import copy
import glob
import re
import sys
from pathlib import Path

import docx
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RES = ROOT / "results"
WF = RES / "wp5_revision/withinfold_auroc"
COH = ["ptbxl_quota5000", "ptbxl_natural5000", "ptbxl_natural15160", "chapman_quota5000", "chapman_natural"]
COH5 = [c for c in COH if c.endswith("5000")]
M_ = "−"

wfm = pd.read_csv(WF / "wf_metrics_per_seed.csv")
wfs = pd.read_csv(WF / "wf_contrasts_summary.csv")
wfc = pd.read_csv(WF / "wf_contrasts_per_seed.csv")
tsm = pd.read_csv(RES / "wp5_revision/temperature_scaling/ts_metrics_per_seed.csv")
xref = pd.read_csv(RES / "wp3/cost/xgb_reference_models.csv")
nn = pd.read_csv(RES / "wp3/cost/nn_costs.csv")


def f(x, d):
    s = f"{x:.{d}f}"
    return s.replace("-", M_) if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def sg(x, d):
    s = f(x, d)
    return s if s.startswith(M_) or float(s) == 0 else "+" + s


def rng(s, d=2, signed=True):
    g = sg if signed else f
    return f"{g(s.min(), d)} to {g(s.max(), d)}"


def wf_mean(lrn, model, scaling="raw"):
    return wfm[(wfm.learner == lrn) & (wfm.model == model) & (wfm.scaling == scaling)].groupby("cohort").macro_AUROC_within


def con(lrn, label, kind="raw"):
    return wfs[(wfs.learner == lrn) & (wfs.contrast == label) & (wfs.kind == kind)].set_index("cohort")


# ---------------------------------------------------------------- numbers
dh = con("mlp", "D_tuned - H")
c5 = wfc[(wfc.learner == "mlp") & (wfc.contrast == "D_tuned - H") & (wfc.kind == "raw") & wfc.cohort.isin(COH5)]
dh_above5, dh_n5 = int((c5.lo > 0).sum()), len(c5)
dh_elig_above = int((dh.loc[["ptbxl_natural15160", "chapman_natural"], "lo"] > 0).sum())
assert dh_n5 == 15
dfh = con("mlp", "D_fixed - H")["mean"]
dt_df = wf_mean("mlp", "D_tuned").mean() - wf_mean("mlp", "D_fixed").mean()
xdh = con("xgb", "D_tuned - H")["mean"]
pooled_lower = (tsm[(tsm.model == "D_tuned") & (tsm.scaling == "raw")].groupby("cohort").macro_AUROC.mean()
                < tsm[(tsm.model == "H") & (tsm.scaling == "raw")].groupby("cohort").macro_AUROC.mean())
n_pooled_lower = int(pooled_lower.sum())
words = {3: "three", 2: "two", 4: "four", 1: "one", 5: "five"}
ts_eff = wfs[(wfs.kind == "ts_effect")]["mean"]
auc_ts_pooled = (tsm[(tsm.model == "D_tuned") & (tsm.scaling == "ts")].groupby("cohort").macro_AUROC.mean()
                 - tsm[(tsm.model == "D_tuned") & (tsm.scaling == "raw")].groupby("cohort").macro_AUROC.mean())
dh_ts = con("mlp", "D_tuned - H", "ts")["mean"]
teacher_chap = wf_mean("teacher_tabpfn", "teacher").mean()["chapman_natural"]
teacher_top = all(wf_mean("teacher_tabpfn", "teacher").mean()[c] == wfm[(wfm.cohort == c) & (wfm.scaling == "raw")]
                  .groupby(["learner", "model"]).macro_AUROC_within.mean().max() for c in COH)
assert teacher_top

# tuned-MLP selections (PAPER-005)
grid = pd.concat([pd.read_csv(p) for p in glob.glob(str(RES / "wp5_revision/*/seed*_mlptuned_grid.csv"))])
sel = grid[grid.selected & (grid.cohort == "chapman_natural")]
n_wide = int(sel.config.str.startswith("w256-128_").sum()); n_sel = len(sel)


def n_params(h1, h2, d=50, k=5):
    return d * h1 + h1 + h1 * h2 + h2 + h2 * k + k


p_wide, p_def = n_params(256, 128), n_params(128, 64)
assert p_def == int(nn[nn.model == "mlp_50_128_64_5"].n_parameters.item())

# sizes, decimal units (PAPER-006)
mlp_kb = nn[nn.model == "mlp_50_128_64_5"].size_bytes.item() / 1e3
tab_mb = nn[nn.model.str.startswith("tabpfn")].size_bytes.dropna().unique()
assert len(tab_mb) == 1; tab_mb = tab_mb[0] / 1e6
xs = xref.groupby("model").size_ubj_bytes.agg(["min", "max"]) / 1e6
xh = f"{xs.loc['xgb_H', 'min']:.1f}–{xs.loc['xgb_H', 'max']:.1f} MB"
xd = f"{xs.loc['xgb_D_fixed', 'min']:.1f}–{xs.loc['xgb_D_fixed', 'max']:.1f} MB"

# ---------------------------------------------------------------- text
ABS_OLD = "Discrimination (macro-averaged AUROC) was lower than with hard labels in three cohorts."
ABS_NEW = f"Tuned distillation raised macro AUROC by {f(dh['mean'].min(), 2)}–{f(dh['mean'].max(), 2)} points over hard labels."
METH_OLD = "Class-specific metrics and confusion matrices are in S1 Appendix."
METH_NEW = ("Macro AUROC was computed within each outer fold and averaged over the five folds; this was a post hoc "
            "change, because pooling the out-of-fold predictions of folds that chose different targets also penalizes "
            "differences in probability scale between folds (values from pooled predictions are in Table AB in S1 "
            "Appendix). The other metrics were computed on the pooled out-of-fold predictions of each partition. "
            "Class-specific metrics and confusion matrices are in S1 Appendix.")
R75_OLD = "although its macro AUROC remained the highest (92.71%; Table 3)."
R75_NEW = f"although its macro AUROC remained the highest ({teacher_chap:.2f}%; Table 3)."
R104_OLD1 = " and the highest macro AUROC among the MLPs, whereas"
R104_NEW1 = f" and a higher macro AUROC than the hard-label MLP ({rng(dfh)} points), whereas"
R104_OLD2 = ("Its macro AUROC was lower than that of the fixed distilled MLP in every cohort and lower than that of the "
             "hard-label MLP in three cohorts (for example 91.91% versus 92.35% in PTB-XL eligible-15,160 and 89.88% "
             "versus 90.35% in Chapman eligible-9,315), so tuned distillation did not improve discrimination.")
R104_NEW2 = (f"Its macro AUROC was similar to that of the fixed distilled MLP ({rng(dt_df)} points) and higher than that "
             f"of the hard-label MLP in every cohort ({rng(dh['mean'])} points; per-partition interval above zero in "
             f"{dh_above5} of the 15 partitions of the 5,000-patient cohorts and in "
             f"{'both' if dh_elig_above == 2 else words[dh_elig_above]} eligible cohorts); for XGBoost, tuned "
             f"distillation and hard labels differed by {rng(xdh)} points. In the originally planned computation on the "
             f"pooled out-of-fold predictions, the tuned distilled MLP appeared lower than the hard-label MLP in "
             f"{words[n_pooled_lower]} cohorts (Table AB in S1 Appendix); this was an artefact of pooling folds whose "
             f"chosen targets, and therefore probability scales, differed.")
R104_OLD3 = ("The macro AUROC of the tuned distilled MLP rose by 0.66 to 1.46 pp with scaling, because a common "
             "temperature changes the one-versus-rest ranking of records, and exceeded that of the scaled hard-label MLP "
             "by 0.39 to 0.89 pp (point estimates).")
R104_NEW3 = (f"Within folds, scaling changed the macro AUROC of the MLPs by {rng(ts_eff)} points (cohort means), and "
             f"the scaled tuned distilled MLP exceeded the scaled hard-label MLP by {rng(dh_ts)} points; on pooled "
             f"predictions, the AUROC of the tuned distilled MLP rose by {rng(auc_ts_pooled, 2, False)} points with "
             f"scaling, mainly because the fold-specific temperatures aligned the probability scales of the folds.")
assert f"{auc_ts_pooled.min():.2f}" == "0.66" and f"{auc_ts_pooled.max():.2f}" == "1.46"
D114_OLD = "The gains were modest, tuned distillation did not improve discrimination, and the benefit"
D114_NEW = (f"The gains were modest, the fold-averaged macro AUROC of tuned distillation exceeded that of hard labels "
            f"by only {rng(dh['mean'])} points, and the benefit")
D114_OLD2 = ("although in PTB-XL eligible-15,160 the advantage over entropy-matched smoothing and hard labels remained.")
D114_NEW2 = (D114_OLD2 + " The tuned MLP was, however, not better than the default MLP in the eligible cohorts and often "
             "used a larger network, so this control does not show how a well-tuned compact student would respond.")
R97_OLD = "and tuned distillation (63.83% versus 65.65%)."
R97_NEW = (R97_OLD + f" In that cohort, {n_wide} of the {n_sel} selected hard-label configurations had the widest hidden "
           f"layers (256–128; {p_wide:,} parameters, {p_wide / p_def:.1f} times the default MLP); the choice among 72 "
           f"candidates on one student-validation set, also used for early stopping and target selection, may have "
           f"favoured configurations that did not carry over to the test folds.")
T3N_OLD = "Notes. Format as in Table 2."
T3N_NEW_RUN = (" Format as in Table 2, except that macro AUROC is computed within each outer fold and averaged over the "
               "five folds (post hoc; values from the pooled out-of-fold predictions are in Table AB in S1 Appendix).")
F1_OLD = "outer-test patients are scored once."
F1_NEW = ("outer-test patients are scored once in the main experiment; the controls and analyses added in revision "
          "reused the same test folds.")
F3_OLD = "Configurations correspond to Tables D and F in S1 Appendix."
F3_NEW = ("Configurations correspond to Tables D and F in S1 Appendix; target entropies are those of each cohort, "
          "whereas Table D gives their mean over cohorts.")
REP_OLD = "checked to reproduce the stored predictions exactly;"
REP_NEW = "checked to reproduce its stored test Macro F1 exactly;"
T7N_OLD = "each was checked to reproduce its stored predictions exactly."
T7N_NEW = ("each was checked to reproduce its stored test Macro F1 exactly. Sizes in decimal units (1 kB = 1,000 bytes; "
           "1 MB = 10⁶ bytes).")
SIZE_REPS = [("15,109 parameters (62 kB)", f"15,109 parameters ({mlp_kb:.0f} kB)"),
             ("serialized, they took 1.5–2.6 and 2.7–4.8 MB", f"serialized, they took {xh[:-3]} and {xd}"),
             ("needs its 203 MB checkpoint", f"needs its {tab_mb:.0f} MB checkpoint")]
T7_CELLS = {"62 kB": f"{mlp_kb:.0f} kB", "1.5–2.6 MB": xh, "2.7–4.8 MB": xd, "203 MB checkpoint": f"{tab_mb:.0f} MB checkpoint"}
SUP_OLD = "(Section 9, Tables U–AA)."
SUP_NEW = "(Section 9, Tables U–AB)."
SUP_OLD2 = "partition audit and duplicate recordings"
SUP_NEW2 = "partition audit, duplicate recordings and within-fold AUROC"
INTRO_OLD = "and TabPFN’s training context has itself been distilled into fewer examples [23]."
INTRO_NEW = ("and TabPFN’s training context has itself been distilled into fewer examples [23]. Recent studies have "
             "distilled tabular foundation models, including TabPFN, into small neural networks or tree ensembles "
             "on general tabular benchmarks [24, 25]; the present study asks instead which part of such a gain "
             "survives regularization-matched controls.")
NEW_REFS = [
    "Dissanayake P, Dutta S. TabDistill: Distilling Transformers into Neural Nets for Few-Shot Tabular Classification. "
    "arXiv:2511.05704 [Preprint]. 2025. Available from: https://arxiv.org/abs/2511.05704",
    "Jeong M, Lee D, Lee J, Yoo J. Distillation of Tabular Foundation Models into Efficient Predictors. "
    "arXiv:2610.01435 [Preprint]. 2026. Available from: https://arxiv.org/abs/2610.01435"]
REF_EDITS = {  # old number -> (old fragment, new fragment)
    15: ("arXiv:2207.01848 [Preprint]. 2022. Available from:",
         "In: International Conference on Learning Representations (ICLR 2023); 2023. Available from:"),
    25: ("Available from: https://arxiv.org/abs/1906.02629",
         "Available from: https://proceedings.neurips.cc/paper_files/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html"),
    28: ("Available from: https://arxiv.org/abs/2106.05945",
         "Available from: https://proceedings.neurips.cc/paper_files/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html"),
    29: ("Available from: https://arxiv.org/abs/2003.02819", "Available from: https://proceedings.mlr.press/v119/lukasik20a.html"),
    30: ("Available from: https://arxiv.org/abs/1706.04599", "Available from: https://proceedings.mlr.press/v70/guo17a.html"),
    42: ("arXiv:1412.6980 [Preprint]. 2014. Available from:",
         "In: 3rd International Conference on Learning Representations (ICLR 2015); 2015. Available from:"),
    45: ("Available from: https://arxiv.org/abs/1912.01703",
         "Available from: https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html"),
}
SHIFT_FROM, SHIFT = 24, 2


def rep_run(p, old, new):
    assert p.text.count(old) == 1, (old[:60], p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, ("spans runs", old[:60])
    hit[0].text = hit[0].text.replace(old, new)


def shift_cite(m):
    inner = m.group(1)
    out = []
    for part in re.split(r"(,\s*)", inner):
        if re.fullmatch(r",\s*", part):
            out.append(part); continue
        nums = part.split("–")
        assert all(n.strip().isdigit() for n in nums), inner
        a = [int(n) for n in nums]
        if len(a) == 2:
            assert not (a[0] < SHIFT_FROM <= a[1]), inner   # no range straddles the insertion point
        out.append("–".join(str(x + SHIFT if x >= SHIFT_FROM else x) for x in a))
    return "[" + "".join(out) + "]"


CITE = re.compile(r"\[(\d+(?:\s*[–,]\s*\d+)*)\]")


def renumber_runs(paragraphs):
    n = 0
    for p in paragraphs:
        for r in p.runs:
            new = CITE.sub(shift_cite, r.text)
            if new != r.text:
                r.text = new; n += 1
    return n


def all_body_paragraphs(d, upto):
    ps = list(d.paragraphs[:upto])
    for t in d.tables:
        for c in t._cells:
            ps += c.paragraphs
    return ps


def main(path):
    d = docx.Document(path)
    P = list(d.paragraphs)
    find = lambda start: next(p for p in P if p.text.startswith(start))  # noqa: E731
    # Abstract
    ab = P[7]; assert ab.text.startswith("Knowledge distillation is a common route")
    rep_run(ab, ABS_OLD, ABS_NEW)
    assert len(ab.text.split()) <= 300, len(ab.text.split())
    rep_run(find("The primary metric was Macro F1"), METH_OLD, METH_NEW)
    rep_run(find("Table 1 summarizes the five cohorts"), R75_OLD, R75_NEW)
    cal = find("Macro F1 and probability quality did not move together")
    for o, n in ((R104_OLD1, R104_NEW1), (R104_OLD2, R104_NEW2), (R104_OLD3, R104_NEW3)):
        rep_run(cal, o, n)
    rep_run(find("Tuned MLP. Tuning the hard-label MLP"), R97_OLD, R97_NEW)
    pf = find("With hyperparameters and controls selected on the same validation data")
    rep_run(pf, D114_OLD, D114_NEW); rep_run(pf, D114_OLD2, D114_NEW2)
    t3n = find("Notes. Format as in Table 2.")
    assert t3n.runs[0].text == "Notes." and t3n.runs[1].text.startswith(" Format as in Table 2.")
    t3n.runs[1].text = t3n.runs[1].text.replace(" Format as in Table 2.", T3N_NEW_RUN, 1)
    rep_run(find("Fig 1. Study design."), F1_OLD, F1_NEW)
    rep_run(find("Fig 3. Outer-test Macro F1 against mean target entropy"), F3_OLD, F3_NEW)
    rep_run(find("Model size and inference latency were measured"), REP_OLD, REP_NEW)
    rep_run(find("Notes. XGBoost values are ranges over the reference fold"), T7N_OLD, T7N_NEW)
    sz = find("The MLP student stored 15,109 parameters")
    for o, n in SIZE_REPS:
        rep_run(sz, o, n)
    sup = find("S1 Appendix. Supplementary methods and results.")
    rep_run(sup, SUP_OLD, SUP_NEW); rep_run(sup, SUP_OLD2, SUP_NEW2)
    # Table 3 (a): within-fold AUROC
    t3 = d.tables[2]
    assert t3.rows[1].cells[0].text == "(a) Macro AUROC (%)" and t3.rows[15].cells[0].text.startswith("(b)")
    hdr = [c.text for c in t3.rows[0].cells]
    lab = {"TabPFN teacher": ("teacher_tabpfn", "teacher")}
    for L, l in (("MLP", "mlp"), ("XGBoost", "xgb")):
        for m, s in (("H", "hard labels"), ("S_fixed", "smoothing ε = 0.15"), ("D_fixed", "distillation α = 0.5, T = 1"),
                     ("S_tuned", "smoothing (tuned)"), ("EM_tuned", "entropy-matched (tuned)"),
                     ("D_tuned", "distillation (tuned)")):
            lab[f"{L}, {s}"] = (l, m)
    w = wfm[wfm.scaling == "raw"]
    n_cells = 0
    for row in t3.rows[2:15]:
        lrn, m = lab[row.cells[0].text]
        for c in COH:
            g = w[(w.cohort == c) & (w.learner == lrn) & (w.model == m)].macro_AUROC_within
            txt = f"{g.mean():.2f} ± {g.std(ddof=1):.2f}" if len(g) == 5 else f"{g.item():.2f}"
            cell = row.cells[hdr.index(LABELS[c])]
            ps = cell.paragraphs; assert len(ps) == 1 and len(ps[0].runs) >= 1
            ps[0].runs[0].text = txt
            for r in ps[0].runs[1:]:
                r._r.getparent().remove(r._r)
            n_cells += 1
    assert n_cells == 65
    # Table 7 cells
    t7 = d.tables[6]
    hit = {k: 0 for k in T7_CELLS}
    for c in t7._cells:
        for p in c.paragraphs:
            for r in p.runs:
                for o, n in T7_CELLS.items():
                    if r.text == o:
                        r.text = n; hit[o] += 1
    assert all(v >= 1 for v in hit.values()), hit
    # references: insert two after [23], edit, renumber
    ri = next(i for i, p in enumerate(P) if p.text == "References")
    refs = {int(p.text.split(".")[0]): p for p in P[ri + 1:] if re.match(r"^\d+\. ", p.text)}
    assert sorted(refs) == list(range(1, 54)), sorted(refs)[-3:]
    for k, (o, n) in REF_EDITS.items():
        rep_run(refs[k], o, n)
    body = all_body_paragraphs(d, ri)
    intro = find("Knowledge distillation transfers part of a large model")
    n_shift = renumber_runs(body)
    rep_run(intro, INTRO_OLD, INTRO_NEW)            # new citations [24, 25] inserted after renumbering
    for k in sorted(refs, reverse=True):
        if k >= SHIFT_FROM:
            p = refs[k]
            assert p.runs[0].text.startswith(f"{k}. "), k
            p.runs[0].text = f"{k + SHIFT}. " + p.runs[0].text[len(f"{k}. "):]
    anchor = refs[23]
    for j, text in enumerate(NEW_REFS):
        el = copy.deepcopy(anchor._p); anchor._p.addnext(el)
        q = docx.text.paragraph.Paragraph(el, anchor._parent)
        q.runs[0].text = f"{24 + j}. {text}"
        for r in q.runs[1:]:
            r._r.getparent().remove(r._r)
        anchor = q
    # check numbering and that every citation number exists
    d2 = d
    P2 = list(d2.paragraphs)
    ri2 = next(i for i, p in enumerate(P2) if p.text == "References")
    nums = [int(p.text.split(".")[0]) for p in P2[ri2 + 1:] if re.match(r"^\d+\. ", p.text)]
    assert nums == list(range(1, 56)), nums
    cited = set()
    for p in all_body_paragraphs(d2, ri2):
        for m in CITE.finditer(p.text):
            for part in m.group(1).split(","):
                a = [int(x) for x in part.strip().split("–")]
                cited |= set(range(a[0], a[-1] + 1))
    assert cited <= set(nums) and set(nums) - cited == set(), sorted(set(nums) - cited)
    d.save(path)
    print({"abstract_words": len(ab.text.split()), "citation_runs_shifted": n_shift, "table3_cells": n_cells,
           "D_tuned-H within": rng(dh["mean"]), "D_fixed-H": rng(dfh), "D_tuned-D_fixed": rng(dt_df),
           "xgb D_tuned-H": rng(xdh), "pooled lower in": n_pooled_lower, "ts effect": rng(ts_eff),
           "D-H ts": rng(dh_ts), "wide": (n_wide, n_sel, p_wide), "sizes": (mlp_kb, xh, xd, tab_mb)})


LABELS = {"ptbxl_quota5000": "PTB-XL quota-5000", "ptbxl_natural5000": "PTB-XL natural-5000",
          "ptbxl_natural15160": "PTB-XL eligible-15,160", "chapman_quota5000": "Chapman quota-5000",
          "chapman_natural": "Chapman eligible-9,315"}

if __name__ == "__main__":
    main(sys.argv[1])
