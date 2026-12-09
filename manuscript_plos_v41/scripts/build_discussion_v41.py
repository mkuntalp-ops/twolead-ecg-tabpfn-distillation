#!/usr/bin/env python3
"""v41: Discussion (Principal findings, What the teacher adds, Choice of student), Limitations and Conclusions
revised for the controls added in revision (R1-1, 2, 3, 5, 7, 9, 10, 11, 14, 15, 26).

The Discussion repeats numbers already reported in Results and tables. Consistency check: every number written here
must already occur in the document outside the Discussion and Conclusions (body text or tables); a few model-level
values are also recomputed from the stored CSVs.

Usage: python build_discussion_v41.py <Manuscript.docx> [--dry]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import docx
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

PRINCIPAL = (
    "With hyperparameters and controls selected on the same validation data by the same criterion, TabPFN "
    "distillation targets gave a compact MLP a higher average Macro F1 than tuned uniform smoothing (+0.51 to +1.56 "
    "points) and than the independently tuned entropy-matched family (+0.75 to +1.08 points) in all five cohorts. "
    "The evidence came mainly from the three 5,000-patient cohorts: in PTB-XL eligible-15,160 the interval versus "
    "tuned smoothing included zero, and because the partitions and cohorts resample two databases, they are not "
    "independent replications. The controls added in revision, all evaluated on previously used test folds, qualify "
    "this result in four ways. First, the gain depended on the teacher vector of the individual example: "
    "within-class shuffled and class-mean teacher targets performed like uniform smoothing. Second, it was not "
    "explained by class imbalance, because class-weighted and prior-corrected hard-label baselines remained below "
    "tuned distillation. Third, it was not specific to TabPFN: a hard-label XGBoost teacher with a lower inner "
    "out-of-fold Macro F1 also improved the MLP over smoothing, and TabPFN exceeded it by only +0.01 to +0.75 points "
    "on average. Fourth, its size depended on how well the student was tuned: with a tuned MLP, the advantage over "
    "smoothing fell to +0.44 to +0.67 points in the 5,000-patient cohorts and was not distinguishable from zero in "
    "either eligible cohort, although in PTB-XL eligible-15,160 the advantage over entropy-matched smoothing and hard "
    "labels remained. Within the limits of these exploratory comparisons on partly reused PTB-XL data (see "
    "Limitations), the gain was not reproduced by uniform targets of the same entropy, which supports a benefit "
    "beyond target entropy alone; which part of the teacher’s distribution is responsible was not identified (see "
    "What the teacher adds). The gains were modest, tuned distillation did not improve discrimination, and the "
    "benefit did not carry over consistently to a gradient-boosted tree student, which without any teacher had a "
    "similar or higher Macro F1 point estimate than the distilled MLP in four cohorts, at the price of a larger model.")

TEACH_OLD_1 = ("never ranks a wrong class above it. ")
TEACH_NEW_1 = ("never ranks a wrong class above it. The teacher-structure controls narrow the question: because permuting "
               "the teacher vectors within each class or replacing them by the class mean removed the gain, the useful "
               "part of the targets lies in how they differ between examples of the same class rather than in the "
               "class-level pattern of confusions. ")
TEACH_OLD_2 = ("All of these are consistent with distillation transferring an estimate of the class-posterior distribution "
               "[27] and with smoothing and distillation not being interchangeable [25].")
TEACH_NEW_2 = ("All of these are consistent with distillation transferring an estimate of the class-posterior distribution "
               "[27] and with smoothing and distillation not being interchangeable [25]. That a hard-label XGBoost teacher, "
               "with an inner out-of-fold Macro F1 0.9–2.6 points below that of TabPFN, gave a similar gain suggests that "
               "an example-specific probability estimate from a reasonable model fitted on the same data was sufficient, "
               "and that the result does not depend on properties specific to the foundation model; whether this "
               "reflects regularization, the smoothing of label noise or both cannot be separated in this design.")
TEACH_OLD_3 = ("The smaller advantage in the largest PTB-XL cohort and its lower consistency across the grid in Chapman "
               "eligible-9,315 are compatible with a student needing the teacher less when it has more data, and with a "
               "relatively weaker teacher in Chapman-Shaoxing, but neither explanation was tested.")
TEACH_NEW_3 = ("The smaller advantage in the largest PTB-XL cohort and its lower consistency across the grid in Chapman "
               "eligible-9,315 are compatible with a student needing the teacher less when it has more data. In Chapman "
               "eligible-9,315 the teacher was also weaker than its students: its outer-test Macro F1 (64.63%) was below "
               "that of the tuned distilled MLP (65.65%), largely because it recognized HYP poorly, and the inner "
               "out-of-fold teachers that generated the targets reached 63.98%. The student therefore gained from the "
               "targets without the teacher being the better classifier, which again points to the structure of the "
               "targets rather than to the teacher’s accuracy; neither explanation was tested.")

STUDENT = (
    "The small and inconsistent effect of distillation on XGBoost argues against treating a foundation-model teacher "
    "as a general way to improve compact ECG classifiers. Soft targets change the gradients and Hessians from which "
    "tree splits and leaf values are computed and, because row subsampling acts on the replicated rows, also the "
    "sampling noise of each tree; they also increased the number of trees by about 70%. The XGBoost results therefore "
    "describe this replicated, weighted implementation and may not hold for other ways of fitting soft targets with "
    "trees. Hard-label XGBoost with fixed settings was already close to the teacher on these features, in line with "
    "the strength of tree ensembles on tabular data [13, 14, 18], and tuning its depth and learning rate did not "
    "improve it materially (at most +0.09 points), whereas class weighting or prior correction raised its Macro F1 in the naturally distributed cohorts "
    "by up to 2.82 points. Without a teacher, full-size XGBoost had a similar or higher Macro F1 than the distilled MLP "
    "in four cohorts, but it stores several times more values and has a larger serialized model. When its number of "
    "stored values was matched to the MLP, XGBoost was neither consistently better nor worse (from 2.03 points lower "
    "to 0.45 points higher), and its serialized file remained several times larger and its prediction slower than "
    "those of the MLP. For deployment, the MLP was the smallest and fastest of the students compared here and benefits "
    "from distillation; logistic regression would be smaller still, but its cost was not measured and its Macro F1 "
    "was lower in every cohort.")

LIM_REPL = [
    ("so the PTB-XL results are not an independent test even though all configuration choices used only validation data.",
     "so the PTB-XL results are not an independent test even though all configuration choices used only validation data. "
     "The study was not preregistered, and the controls added in revision were defined after the outer-test results had "
     "been seen and were evaluated on the same test folds."),
    ("Reference labels follow each database’s own coding, with different mappings in the two databases.",
     "Every cohort contains one recording per patient with a single reference class, and the quota cohorts have an "
     "artificial class balance, so the estimates do not transfer directly to multi-label or clinical populations; no "
     "model was trained on one database and tested on the other. Chapman-Shaoxing provides no patient identifier "
     "separate from the record identifier, and seven pairs of recordings with identical signals were found; removing "
     "them from scoring did not change the conclusions, but undetected repeat patients cannot be excluded. Reference "
     "labels follow each database’s own coding, with different mappings in the two databases. The 50 features omit "
     "measures that could be derived from leads I and II, such as the frontal QRS axis and the aVL voltage used in "
     "some hypertrophy criteria, which probably limits the recognition of HYP."),
    ("XGBoost settings were fixed, the XGBoost comparison is specific to the replicated, weighted implementation of "
     "soft targets, and only one teacher (TabPFN-3 with eight estimators), one MLP architecture and one feature set "
     "were studied.",
     "The main XGBoost settings were fixed (tuning was examined only with hard labels), the XGBoost comparison is "
     "specific to the replicated, weighted implementation of soft targets, and the main comparison used one teacher "
     "(TabPFN-3 with eight estimators), one MLP architecture and one feature set; a hard-label XGBoost teacher and a "
     "tuned MLP were examined only as controls. Raw-signal models such as one-dimensional convolutional networks "
     "were not studied, because the question concerned training targets on a fixed feature table."),
]

CONC_OLD = ("The gain was modest, smallest in the largest cohort and inconsistent for a gradient-boosted tree student, "
            "which without a teacher had a similar or higher Macro F1 point estimate in four cohorts but at several "
            "times the size.")
CONC_NEW = ("The gain was modest and smallest in the largest cohort; it depended on example-specific teacher "
            "probabilities but not on TabPFN as the teacher, shrank when the MLP student was tuned, and was "
            "inconsistent for a gradient-boosted tree student, which without a teacher had a similar or higher Macro "
            "F1 point estimate in four cohorts but at several times the size.")
CONC_OLD2 = ("Distillation studies for compact physiological classifiers should include tuned and entropy-matched "
             "smoothing controls, several cohorts and student families, and calibration metrics.")
CONC_NEW2 = ("Distillation studies for compact physiological classifiers should include tuned and entropy-matched "
             "smoothing controls, shuffled-target controls, tuned baselines, several cohorts and student families, and "
             "calibration metrics.")

NUM = re.compile(r"(?<![\w.])[+−-]?\d[\d,]*(?:\.\d+)?%?")


def numbers(text):
    return {n.lstrip("+−-").rstrip("%,") for n in NUM.findall(text)}


def stored_checks():
    m = pd.read_csv(ROOT / "results/wp3/summary/wp3_metrics_per_seed.csv").groupby(["cohort", "learner", "model"]).macro_F1.mean()
    io = pd.read_csv(ROOT / "results/wp5_revision/summary/wp5_teacher_inner_oof.csv").groupby("cohort").mean(numeric_only=True)
    assert f"{m['chapman_natural', 'teacher_tabpfn', 'teacher']:.2f}" == "64.63"
    assert f"{m['chapman_natural', 'mlp', 'D_tuned']:.2f}" == "65.65"
    assert f"{io.loc['chapman_natural', 'tabpfn_teacher_inner_oof_F1']:.2f}" == "63.98"
    gap = io.tabpfn_teacher_inner_oof_F1 - io.xgb_teacher_inner_oof_F1
    assert f"{gap.min():.1f}–{gap.max():.1f}" == "0.9–2.6", gap
    diff = {c: m[c, "xgb", "H"] - m[c, "mlp", "D_tuned"] for c in m.index.get_level_values(0).unique()}
    assert sum(v > 0 for v in diff.values()) == 4, diff   # "similar or higher ... in four cohorts"


def replace(p, old, new):
    assert p.text.count(old) == 1, old[:60]
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, "spans runs: " + old[:60]
    hit[0].text = hit[0].text.replace(old, new)


def set_text(p, text):
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)


def main(path, dry):
    stored_checks()
    d = docx.Document(path)
    P = list(d.paragraphs)
    i0 = next(i for i, p in enumerate(P) if p.text.strip() == "Discussion" and p.style.name.startswith("Heading"))
    i1 = next(i for i, p in enumerate(P) if p.text.strip() == "Conclusions" and p.style.name.startswith("Heading"))
    other = " ".join(p.text for k, p in enumerate(P) if k < i0 or k > i1 + 1)
    other += " " + " ".join(c.text for t in d.tables for r in t.rows for c in r.cells)
    new_text = " ".join([PRINCIPAL, TEACH_NEW_1, TEACH_NEW_2, TEACH_NEW_3, STUDENT, CONC_NEW, CONC_NEW2]
                        + [n for _, n in LIM_REPL])
    have = numbers(other) | {"2", "5", "50", "70", "1", "0"}   # counts and lead names
    missing = sorted(numbers(new_text) - have)
    print("numbers not found elsewhere in the document:", missing)
    assert not missing
    if dry:
        return
    hd = {P[k].text.strip(): k for k in range(i0, i1)}
    pr = P[hd["Principal findings"] + 1]; assert pr.text.startswith("With hyperparameters and controls")
    set_text(pr, PRINCIPAL)
    te = P[hd["What the teacher adds"] + 1]
    for o, n in ((TEACH_OLD_1, TEACH_NEW_1), (TEACH_OLD_2, TEACH_NEW_2), (TEACH_OLD_3, TEACH_NEW_3)):
        replace(te, o, n)
    st = P[hd["Choice of student"] + 1]; assert st.text.startswith("The small and inconsistent effect")
    set_text(st, STUDENT)
    lim = P[hd["Limitations"] + 1]
    for o, n in LIM_REPL:
        replace(lim, o, n)
    conc = P[i1 + 1]
    replace(conc, CONC_OLD, CONC_NEW); replace(conc, CONC_OLD2, CONC_NEW2)
    d.save(path)
    print("saved")


if __name__ == "__main__":
    main(sys.argv[1], "--dry" in sys.argv)
