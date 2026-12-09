#!/usr/bin/env python3
"""v41: post hoc temperature scaling (R1-21, R1-22) in Methods, Results, Discussion, Limitations, Conclusions and
Abstract. Every number is read from results/wp5_revision/temperature_scaling/ (wp5/wp5_temperature_scaling.py).

Usage: python build_ts_text_v41.py <Manuscript.docx> [--dry]   (edits in place unless --dry)
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import docx
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TS = ROOT / "results/wp5_revision/temperature_scaling"
COH5 = ["ptbxl_quota5000", "ptbxl_natural5000", "chapman_quota5000"]
E, M = "ECE_top_label_15bin", "−"

T = pd.read_csv(TS / "ts_temperatures.csv")
MET = pd.read_csv(TS / "ts_metrics_per_seed.csv")
S = pd.read_csv(TS / "ts_contrasts_summary.csv")
C = pd.read_csv(TS / "ts_contrasts_per_seed.csv")


def f(x, dec):
    s = f"{x:.{dec}f}"
    return s.replace("-", M) if x < 0 else s


def sg(x, dec):
    return f(x, dec) if x < 0 else "+" + f(x, dec)


def cohort_means(model, scaling, col):
    return MET[(MET.model == model) & (MET.scaling == scaling)].groupby("cohort")[col].mean()


def rng(s, dec, signed=False):
    g = sg if signed else f
    return f"{g(s.min(), dec)} to {g(s.max(), dec)}"


def con(kind, label, metric):
    return S[(S.kind == kind) & (S.contrast == label) & (S.metric == metric)].set_index("cohort")


def single(kind, label, metric, cohort, dec):
    r = con(kind, label, metric).loc[cohort]
    return f"{sg(r['mean'], dec)}{' pp' if metric == E else ''}, 95% CI {f(r['lo'], dec)} to {f(r['hi'], dec)}"


def all_below(kind, label, metric):
    c = C[(C.kind == kind) & (C.contrast == label)]
    return int((c[f"d_{metric}_hi"] < 0).sum()), len(c)


med = T.groupby("model").tau.median()
ece_raw, ece_ts = cohort_means("D_tuned", "raw", E), cohort_means("D_tuned", "ts", E)
dh = con("after_scaling", "D_tuned - H", E)
c5 = C[(C.kind == "after_scaling") & (C.contrast == "D_tuned - H") & C.cohort.isin(COH5)]
n5_below, n5_above = int((c5[f"d_{E}_hi"] < 0).sum()), int((c5[f"d_{E}_lo"] > 0).sum())
auc = cohort_means("D_tuned", "ts", "macro_AUROC") - cohort_means("D_tuned", "raw", "macro_AUROC")
auc_h = cohort_means("D_tuned", "ts", "macro_AUROC") - cohort_means("H", "ts", "macro_AUROC")
nll_dh, br_dh = con("after_scaling", "D_tuned - H", "NLL")["mean"], con("after_scaling", "D_tuned - H", "Brier")["mean"]
checks = {lab: (all_below("after_scaling", lab, "NLL"), all_below("after_scaling", lab, "Brier"))
          for lab in ("D_tuned - H", "D_tuned - S_tuned", "D_tuned - EM_tuned")}
nll_all = all(a == b for (a, b), _ in checks.values())
br_counts = {lab: v[1] for lab, v in checks.items()}
ece_all_ts = MET[MET.scaling == "ts"].groupby(["cohort", "model"])[E].mean()

METHODS = ("Temperature scaling. Added after the results of the other controls had been seen, following a protocol "
           "written before it was run. For each outer fold and each MLP model (hard labels, S(0.15), D(0.5, 1) and "
           "the three tuned families), one temperature τ was fitted by minimizing the NLL of softmax(log p/τ) on the "
           "stored student-validation predictions of that fold (0.05 ≤ τ ≤ 20) and applied to the outer-test "
           "predictions of the same fold [30]; for tuned models, τ was fitted to the configuration chosen in that fold. "
           "The student-validation set had also been used for early stopping and target selection. Temperature scaling "
           "does not change the argmax and therefore leaves Macro F1 unchanged. ECE, NLL and Brier score before and "
           "after scaling were compared with the patient-blocked bootstrap indices of the main analysis (B = 2,000); "
           "τ was not refitted within the bootstrap.")

nb = {lab: f"{v[0]} of {v[1]}" for lab, v in br_counts.items()}
RESULTS = (
    f" In the post hoc temperature-scaling analysis, the fitted temperatures were mostly above 1 for the hard-label MLP "
    f"(median {med['H']:.2f}) and mostly below 1 for the tuned families (medians {med['S_tuned']:.2f}, {med['EM_tuned']:.2f} "
    f"and {med['D_tuned']:.2f} for smoothing, entropy-matched smoothing and distillation), consistent with "
    f"over-confidence of the hard-label MLP and under-confidence of the tuned students. Scaling lowered the ECE of the "
    f"tuned distilled MLP from {ece_raw.min():.2f}–{ece_raw.max():.2f}% to {ece_ts.min():.2f}–{ece_ts.max():.2f}% (cohort means), and its difference from the "
    f"scaled hard-label MLP became {rng(dh['mean'], 2, True)} pp (per-partition interval below zero in {n5_below} and "
    f"above zero in {n5_above} of the 15 partitions of the 5,000-patient cohorts; PTB-XL eligible-15,160 "
    f"{single('after_scaling', 'D_tuned - H', E, 'ptbxl_natural15160', 2)}; Chapman eligible-9,315 "
    f"{single('after_scaling', 'D_tuned - H', E, 'chapman_natural', 2)}). After scaling, every MLP had an ECE of "
    f"{ece_all_ts.min():.2f}–{ece_all_ts.max():.2f}%, and tuned distillation had lower NLL "
    f"({rng(nll_dh, 3, True)} nats versus the hard-label MLP) and Brier score ({rng(br_dh, 3, True)}) than the "
    f"hard-label, tuned smoothing and tuned entropy-matched MLPs, with NLL intervals below zero in all 17 partitions "
    f"for all three comparisons and Brier intervals below zero in {nb['D_tuned - H']}, {nb['D_tuned - S_tuned']} and "
    f"{nb['D_tuned - EM_tuned']} partitions. The macro AUROC of the tuned distilled MLP rose by "
    f"{rng(auc, 2)} pp with scaling, because a common temperature changes the one-versus-rest ranking of records, "
    f"and exceeded that of the scaled hard-label MLP by {rng(auc_h, 2)} pp (point estimates).")
assert nll_all

DISC_OLD = " Fixed moderate distillation provided a favorable performance–calibration trade-off in the settings studied here."
DISC_NEW = (" In a post hoc analysis, one temperature per fold fitted on the student-validation set removed most of this "
            "under-confidence and the ECE difference from hard-label training, while tuned distillation kept the lowest "
            "NLL and Brier score among the MLP target families. The calibration cost of Macro F1-based selection was "
            "therefore largely a matter of scale that a simple recalibration step corrected here, although the "
            "temperatures were fitted on data already used for model selection and the test folds had been used before. "
            "Without recalibration, fixed moderate distillation provided a favorable performance–calibration trade-off "
            "in the settings studied here.")
LIM_OLD = " and the partition-averaged intervals were added post hoc."
LIM_NEW = (" and the partition-averaged intervals were added post hoc. Temperature scaling was added post hoc, after the "
           "calibration results had been seen, and was fitted on the student-validation set that had also been used for "
           "early stopping and target selection.")
CONC_OLD = ("Macro F1-based target selection was associated with poorer calibration, whereas moderate fixed distillation "
            "retained low calibration error in the settings studied here.")
CONC_NEW = ("Macro F1-based target selection was associated with poorer calibration, whereas moderate fixed distillation "
            "retained low calibration error in the settings studied here; in a post hoc analysis, temperature scaling "
            "removed most of the difference.")
ABS = [("Targets selected for Macro F1 produced under-confident students with higher expected calibration error than "
        "hard-label training.", "Targets selected for Macro F1 produced under-confident students; post hoc temperature "
        "scaling largely corrected this.")]
RES_OLD = " Post hoc recalibration, such as temperature scaling, was not studied."


def replace_single_run(p, old, new):
    assert p.text.count(old) == 1, (old, p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, "text spans runs"
    hit[0].text = hit[0].text.replace(old, new)


def main(path, dry):
    print(METHODS, "\n\n", RESULTS, "\n")
    if dry:
        return
    d = docx.Document(path)
    P = list(d.paragraphs)
    # Methods: new bold-lead paragraph after "Simple baselines."
    sb = next(p for p in P if p.text.startswith("Simple baselines."))
    new = copy.deepcopy(sb._p); sb._p.addnext(new)
    np_ = docx.text.paragraph.Paragraph(new, sb._parent)
    lead, body = METHODS.split(". ", 1)
    np_.runs[0].text = lead + ". "; np_.runs[1].text = body
    for r in np_.runs[2:]:
        r._r.getparent().remove(r._r)
    assert np_.runs[0].bold and np_.text == METHODS
    # Results, Discussion, Limitations, Conclusions, Abstract
    cal = next(p for p in P if p.text.startswith("Macro F1 and probability quality did not move together"))
    replace_single_run(cal, RES_OLD, RESULTS)
    replace_single_run(next(p for p in P if p.text.startswith("Selecting targets for Macro F1 was associated")), DISC_OLD, DISC_NEW)
    replace_single_run(next(p for p in P if p.text.startswith("The PTB-XL data had been analysed")), LIM_OLD, LIM_NEW)
    replace_single_run(next(p for p in P if p.text.startswith("In five patient-level cohorts")), CONC_OLD, CONC_NEW)
    ab = P[7]
    assert ab.text.startswith("Knowledge distillation is a common route")
    for o, n in ABS:
        replace_single_run(ab, o, n)
    assert len(ab.text.split()) <= 300, len(ab.text.split())
    d.save(path)
    print("saved; abstract words", len(ab.text.split()))


if __name__ == "__main__":
    main(sys.argv[1], "--dry" in sys.argv)
