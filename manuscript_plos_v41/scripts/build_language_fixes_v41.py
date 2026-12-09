#!/usr/bin/env python3
"""v41: language and precision corrections after the fifth AI audit (writing-focused author-side audit,
9 Dec 2026; triage in INTERNAL_CHECKS/12_TUR5_YAZIM_TRIYAJI.md, items M02-M39). Run after build_audit_fixes3_v41.py.

Wording only: every number used already occurs in the manuscript, and no number is changed. One symbol is changed:
the exponent of the prior (logit) correction is now lambda instead of tau, because tau also denotes the calibration
temperature (item M30); build_layout_fixes_v41.py formats the formula afterwards. Table 1 cells are edited in place (item M17).

Sixth AI audit (re-check of the fifth, 9 Dec 2026; INTERNAL_CHECKS/13_TUR6_SONUC_TRIYAJI.md): QRS-cap sentence given
its own subject, patient-identifier wording in Partitioning, Results sentence on teacher-structure controls, and the
XGBoost wording in the Conclusions.

Usage: python build_language_fixes_v41.py <Manuscript.docx>   (edits in place; not idempotent: each old text must
occur exactly once)
"""
from __future__ import annotations

import sys

import docx

ABSTRACT_ANCHOR = "classifying 50 features from leads I and II"
ABSTRACT_MAX_WORDS = 300
EDITS = [  # (paragraph start, or "ABSTRACT"; old text; new text)
    # ---- Abstract
    ("ABSTRACT", "A multilayer perceptron and an XGBoost student were trained under one procedure on hard labels,",
     "A multilayer perceptron and an XGBoost student were each trained on hard labels,"),            # M02
    ("ABSTRACT", "(5,000–15,160 patients; five classes)", "(5,000–15,160 recordings; five classes)"),   # M03
    ("ABSTRACT", "an XGBoost teacher also exceeded smoothing (0.22 to 0.92 points).",
     "distillation from an XGBoost teacher also exceeded smoothing (0.22 to 0.92 points)."),         # M05
    # ---- Introduction
    ("For small tabular data sets, tree ensembles",
     "Inference requires access to the training context or a cached representation of that context, together with a "
     "substantially larger pretrained model than the students evaluated here.",
     "At inference, TabPFN requires the training context or a cached representation of it, and its pretrained model "
     "is substantially larger than the students evaluated here."),                                    # M09
    ("Knowledge distillation transfers part",
     "Knowledge distillation transfers part of a large model’s accuracy to a small one by training the student on a "
     "mixture of the true label and the teacher’s class probabilities",
     "Knowledge distillation trains a small student model on a mixture of the true label and the class probabilities "
     "of a larger teacher, often improving the student’s accuracy"),                                  # M10
    ("Knowledge distillation trains a small student",
     "the present study asks instead which part of such a gain survives regularization-matched controls.",
     "the present study asks instead whether such a gain persists against tuned uniform smoothing and per-example "
     "entropy-matched smoothing."),                                                                   # M11
    ("Soft targets learned from the same features",
     "Answering it needs students trained under matched procedures",
     "Answering these questions requires students trained under matched procedures"),                 # M12
    ("Soft targets learned from the same features",
     "It should also report calibration and model cost.",
     "The evaluation should also report calibration and computational cost."),                        # M13
    ("With hyperparameters chosen only on validation data, do TabPFN",
     "do TabPFN distillation targets give a better compact MLP than tuned uniform smoothing?",
     "do TabPFN distillation targets give a compact MLP a higher Macro F1 than tuned uniform smoothing?"),  # M14
    ("The study is a development and internal-evaluation study",
     "The study is a development and internal-evaluation study of classification models",
     "We developed and internally evaluated classification models"),                                  # M15
    ("We developed and internally evaluated classification models",
     "; it is not a completed official TRIPOD+AI checklist.",
     "; this summary is not a completed official TRIPOD+AI checklist."),                              # M15
    # ---- Methods: data, features, partitioning
    ("PTB-XL contains 21,799",
     "PTB-XL contains 21,799 10-s 12-lead recordings from 18,869 patients sampled at 500 Hz,",
     "PTB-XL contains 21,799 12-lead recordings of 10 s, sampled at 500 Hz, from 18,869 patients,"),  # M16
    ("PTB-XL contains 21,799",
     "Chapman-Shaoxing contains 10,646 10-s 12-lead recordings,",
     "Chapman-Shaoxing contains 10,646 12-lead recordings of 10 s,"),                                 # M16
    ("Notes. Each patient contributes one recording",
     "Each patient contributes one recording,",
     "Each patient identifier contributes one recording,"),                                    # M18
    ("Fig 1. Study design.",
     "class counts (NORM / AFIB/AFL / CD / STTC/MI / HYP)",
     "class counts (NORM, AFIB/AFL, CD, STTC/MI and HYP, in this order)"),                           # F01
    ("Fig 1. Study design.",
     "the scaler, the teacher targets and the configuration choice use only the student-training and "
     "student-validation sets;",
     "the scaler is fitted and the teacher targets are generated on the student-training set only, and the "
     "configuration is chosen on the student-validation set;"),                                       # M19
    ("Before the models in the present revised experiments",
     "The original extractor produced a PR interval unrelated to the references (r ≈ 0.07) and capped QRS duration "
     "at 146 ms,",
     "The PR intervals of the original extractor were almost uncorrelated with the references (r ≈ 0.07), and the "
     "extractor capped QRS duration at 146 ms,"),                # M21; sixth audit: the QRS cap has its own subject
    ("Before the models in the present revised experiments",
     "the revised features were adopted for the gain in PR and QRS range at the cost of slightly lower QRS and QT "
     "correlation,",
     "the revised features were adopted because PR agreement improved and the 146 ms QRS cap was removed, at the cost "
     "of slightly lower QRS and QT correlation,"),                                                    # M22
    ("Before the models in the present revised experiments",
     "On Chapman-Shaoxing, never used for tuning,",
     "On Chapman-Shaoxing, which was not used to tune the extractor,"),                              # M23
    ("All partitions were grouped by patient identifier",
     "the two members of a pair could fall into training and test;",
     "one member of a pair could be in the test fold while the other was in the student-training or "
     "student-validation set of that fold;"),                                                         # M24
    ("Within each outer fold and for each student, the configuration",
     "The test folds were not used for any choice.",
     "No configuration choice used the outer-test folds; their reuse in the analyses added in revision is described "
     "under Status of the analyses."),                                                                # M25
    ("All partitions were grouped by patient identifier",
     "Every patient received exactly one outer-test prediction per partition.",
     "Every patient identifier received exactly one outer-test prediction per partition."),            # sixth audit
    ("All partitions were grouped by patient identifier",
     "no patient appeared in two roles within a fold.",
     "no patient identifier appeared in two roles within a fold."),                                    # sixth audit
    # ---- Methods: controls
    ("Tuned MLP. For each outer fold",
     "The smoothing, distillation and entropy-matched grids were then trained with the chosen hyperparameters. "
     "Because the hyperparameters were chosen with hard labels only, they were not selected in favour of any target "
     "family.",
     "The models of the smoothing, distillation and entropy-matched grids were then trained with the chosen "
     "hyperparameters. The hyperparameters were chosen with hard labels only and were not tuned separately for each "
     "target family."),                                                                               # M26, M27
    ("Class-imbalance baselines. Hard labels with inverse-frequency",
     "τ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}", "λ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5}"),        # M30
    ("Class-imbalance baselines. Hard labels with inverse-frequency",
     "p_adj ∝ p/π^τ", "p_adj ∝ p/π^λ"),         # M30; build_layout_fixes_v41.py later sets sub- and superscript
    ("XGBoost tuning and size matching.",
     "A tuned hard-label XGBoost (maximum depth 2, 4 or 6 × learning rate 0.05, 0.1 or 0.3) and a size-matched "
     "XGBoost (maximum depth 3, learning rate 0.3, at most 135 rounds), trained on hard labels, S(0.15) and D(0.5, 1).",
     "A hard-label XGBoost was tuned (maximum depth 2, 4 or 6 × learning rate 0.05, 0.1 or 0.3), and a size-matched "
     "XGBoost (maximum depth 3, learning rate 0.3, at most 135 rounds) was trained on hard labels, S(0.15) and "
     "D(0.5, 1)."),                                                                                   # M28
    ("Simple baselines.",
     "minimum leaf size 1, 5 or 20), both trained on hard labels.",
     "minimum leaf size 1, 5 or 20) were both trained on hard labels."),                              # M29
    ("Model size and inference latency",
     "For both students, one warm-up call was followed by the median of 1,000 calls for one record and of 20 calls for "
     "1,000 records (time.perf_counter).",
     "For both students, one warm-up call was made, and the median time of 1,000 calls for one record and of 20 calls "
     "for 1,000 records was recorded (time.perf_counter)."),                                          # M32
    # ---- Results
    ("Table 1 summarizes the five cohorts",
     "was the most accurate model in four cohorts", "had the highest Macro F1 in four cohorts"),        # M33
    ("Table 1 summarizes the five cohorts",
     "these values were obtained on different patients from the outer-test values and are not directly comparable "
     "with them.",
     "these values were obtained on the student-training sets, not on the outer-test folds, and are not directly "
     "comparable with the outer-test values."),                                                       # M34
    ("Fig 3. Outer-test Macro F1",
     "Every panel spans the same Macro F1 range (4.0 pp), centred on its own values.",
     "The y-axis of every panel spans the same Macro F1 width (4.0 pp), centred on its own values."),  # F06
    ("XGBoost teacher. The inner out-of-fold",
     "but its per-partition interval lay above zero in only 2,",
     "but its per-partition interval lay entirely above zero in only 2 of the 17,"),                 # R06
    ("Duplicate Chapman-Shaoxing recordings.",
     "In Chapman eligible-9,315 the partition-averaged interval for tuned distillation",
     "In the single partition of Chapman eligible-9,315 the post hoc interval (B = 10,000) for tuned distillation"),  # M37
    ("Macro F1 and probability quality did not move together",
     "(differences −0.67 to −2.04 pp;", "(differences −2.04 to −0.67 pp;"),                           # R20
    ("Macro F1 and probability quality did not move together",
     "the tuned distilled MLP appeared lower than the hard-label MLP in three cohorts",
     "the macro AUROC of the tuned distilled MLP was lower than that of the hard-label MLP in three cohorts"),  # R08
    ("Teacher-structure controls. Permuting the teacher vectors within each class (Dshuf)",
     "The gain therefore depended mainly on the teacher vector of the individual example rather than on the "
     "class-level distribution of the teacher’s probabilities.",
     "These controls therefore point to the teacher vector of the individual example rather than the class-level "
     "distribution of the teacher’s probabilities, but they do not show which part of that vector is responsible."),  # sixth audit
    # ---- Discussion
    ("The class-specific results reflect",
     "The class-specific results reflect the information available in two limb leads.",
     "The class-specific results reflect the features derived from two limb leads and the reference labels of each "
     "database."),                                                                                    # M39
    ("In five cohorts from two public ECG databases",
     "had a similar or higher Macro F1 point estimate in four cohorts",
     "had a higher Macro F1 point estimate in four of the five cohorts"),                              # sixth audit
    ("The PTB-XL data had been analysed in preliminary work",
     "Every cohort contains one recording per patient with a single reference class,",
     "Every cohort contains one recording per patient identifier with a single reference class,"),     # M18
]
CELL_EDITS = [  # (table index, row, column, old, new)
    (0, 1, 2, "1,045 per class, all 820 HYP", "1,045 in each of the other four classes, all 820 HYP"),  # M17
]


def rep_run(p, old, new):
    assert p.text.count(old) == 1, (old[:60], p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, ("spans runs", old[:60])
    hit[0].text = hit[0].text.replace(old, new)


def main(path):
    d = docx.Document(path)
    for start, old, new in EDITS:
        if start == "ABSTRACT":
            ps = [p for p in d.paragraphs if ABSTRACT_ANCHOR in p.text]
        else:
            ps = [p for p in d.paragraphs if p.text.startswith(start)]
        assert len(ps) == 1, (start, len(ps))
        rep_run(ps[0], old, new)
        print("edited:", start[:40], "|", old[:50])
    for ti, ri, ci, old, new in CELL_EDITS:
        cell = d.tables[ti].rows[ri].cells[ci]
        ps = [p for p in cell.paragraphs if old in p.text]
        assert len(ps) == 1, (ti, ri, ci)
        rep_run(ps[0], old, new)
        print("edited table cell:", ti, ri, ci)
    p = next(p for p in d.paragraphs if p.text.startswith("Class-imbalance baselines. Hard labels"))
    assert "τ" not in p.text, p.text
    abstract = [p for p in d.paragraphs if ABSTRACT_ANCHOR in p.text]
    n = len(abstract[0].text.split())
    print("abstract words:", n)
    assert n <= ABSTRACT_MAX_WORDS, n
    d.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
