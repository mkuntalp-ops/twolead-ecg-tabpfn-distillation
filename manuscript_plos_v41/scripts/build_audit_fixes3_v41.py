#!/usr/bin/env python3
"""v41: wording corrections after the fourth AI audit (author-side audit, 9 Dec 2026; triage in
INTERNAL_CHECKS/11_TUR4_DENETIM_TRIYAJI.md, findings PAPER-02 to PAPER-07 and PAPER-10). Run after
build_audit_fixes2_v41.py.

- PAPER-02: the within-fold macro AUROC is labelled post hoc where it is used as a headline (Abstract, Results,
  Discussion), the direction of the originally planned pooled computation is reported beside it, and the pooled value
  is described as answering a different question rather than as an artefact.
- PAPER-03: the tuned-MLP sentence of the Abstract gives a signed range and states that the intervals included zero
  in both eligible cohorts; the Conclusions say the same.
- PAPER-04: the teacher-structure and XGBoost-teacher controls are described by what they showed (shuffled and
  class-mean targets did not reproduce the gain; an XGBoost teacher gave a similar gain) instead of "depended on" /
  "not specific to TabPFN".
- PAPER-05: patient-level wording is qualified for Chapman-Shaoxing; the duplicate-recording limitation states that
  models and selections were not rerun.
- PAPER-06: Limitations note the unequal candidate counts and that quota versus natural cohorts do not isolate a
  sample-size or prevalence effect.
- PAPER-07: "matched or exceeded the distilled perceptron" -> point-estimate wording naming the tuned distilled MLP
  (since the sixth AI audit: "higher ... in four of the five cohorts", which Table 2 shows for all four).
- PAPER-10: the cost ranking is limited to the students whose cost was measured.
Every number used already occurs in the manuscript; no number is changed.

Usage: python build_audit_fixes3_v41.py <Manuscript.docx>   (edits in place; not idempotent: each old text must
occur exactly once)
"""
from __future__ import annotations

import sys

import docx

ABSTRACT = "Knowledge distillation is a common route to compact electrocardiogram"
ABSTRACT_ANCHOR = "classifying 50 features from leads I and II"
EDITS = [
    # ---- Abstract (word count kept within the PLOS limit of 300)
    (ABSTRACT,
     "Knowledge distillation is a common route to compact electrocardiogram (ECG) classifiers, but distillation "
     "targets also soften the labels, so part of their benefit may come from regularization.",
     "Distillation targets for compact electrocardiogram (ECG) classifiers also soften the labels, so part of their "
     "benefit may come from regularization."),
    (ABSTRACT,
     "Because the teacher sees the same features and labels, the design cannot separate transferred information from "
     "regularization; it asks whether teacher targets help beyond uniform softening.",
     "Because the teacher sees the same features and labels, we asked whether its targets help beyond uniform "
     "softening."),
    (ABSTRACT,
     "Five patient-level cohorts were drawn from two databases, PTB-XL and Chapman-Shaoxing",
     "Five cohorts were drawn from the PTB-XL and Chapman-Shaoxing databases"),
    (ABSTRACT,
     "With a tuned perceptron student, the gain over smoothing fell to −0.14 to 0.67 points, and an XGBoost teacher "
     "also exceeded smoothing (0.22 to 0.92 points).",
     "With a tuned perceptron student, differences from smoothing ranged from −0.14 to 0.67 points (intervals "
     "including zero in both eligible cohorts); an XGBoost teacher also exceeded smoothing (0.22 to 0.92 points)."),
    (ABSTRACT,
     "Tuned distillation raised macro AUROC by 0.36–0.82 points over hard labels.",
     "Post hoc within-fold macro AUROC of tuned distillation exceeded hard labels by 0.36–0.82 points; planned "
     "pooled AUROC was lower in three cohorts."),
    (ABSTRACT,
     "Hard-label XGBoost matched or exceeded the distilled perceptron in four cohorts",
     "Hard-label XGBoost had higher point estimates than the tuned distilled perceptron in four of five cohorts"),
    (ABSTRACT,
     "with hyperparameters chosen on validation data only.",
     "with hyperparameters chosen on validation data."),
    (ABSTRACT,
     "Distillation benchmarks for compact classifiers should include",
     "Distillation benchmarks should include"),
    # ---- Methods
    ("All partitions were made at the patient level",
     "All partitions were made at the patient level (one recording per patient).",
     "All partitions were grouped by patient identifier, with one recording per identifier; in Chapman-Shaoxing the "
     "identifier is derived from the record identifier, because the database provides no separate patient identifier "
     "(see below)."),
    ("The primary metric was Macro F1",
     "this was a post hoc change, because pooling the out-of-fold predictions of folds that chose different targets "
     "also penalizes differences in probability scale between folds (values from pooled predictions are in Table AB "
     "in S1 Appendix).",
     "this was a post hoc change. Pooling the out-of-fold predictions of folds that chose different targets also "
     "compares scores across folds with different probability scales, so the pooled value answers a different "
     "question (values from pooled predictions, the originally planned computation, are in Table AB in S1 Appendix)."),
    # ---- Results
    ("Teacher-structure controls. Permuting the teacher vectors within each class (Dshuf)",
     "(Dcmean) removed the gain:",
     "(Dcmean) did not reproduce the gain:"),
    ("Macro F1 and probability quality did not move together",
     "Its macro AUROC was similar to that of the fixed distilled MLP",
     "Its macro AUROC, computed within folds (post hoc), was similar to that of the fixed distilled MLP"),
    ("Macro F1 and probability quality did not move together",
     "this was an artefact of pooling folds whose chosen targets, and therefore probability scales, differed.",
     "the two computations answer different questions: the within-fold value compares only patients scored by the "
     "same fitted model, whereas the pooled value also compares scores across folds whose chosen targets, and "
     "therefore probability scales, differed."),
    # ---- Discussion: principal findings
    ("With hyperparameters and controls selected on the same validation data",
     "First, the gain depended on the teacher vector of the individual example: within-class shuffled and class-mean "
     "teacher targets performed like uniform smoothing.",
     "First, within-class shuffled and class-mean teacher targets performed like uniform smoothing and did not "
     "reproduce the gain, which points to the teacher vector of the individual example, although the difference from "
     "class-mean targets in PTB-XL eligible-15,160 had an interval that included zero."),
    ("With hyperparameters and controls selected on the same validation data",
     "Third, it was not specific to TabPFN:",
     "Third, the evidence argues against a TabPFN-specific effect:"),
    ("With hyperparameters and controls selected on the same validation data",
     "the gain was not reproduced by uniform targets of the same entropy, which supports",
     "the gain was not reproduced by uniform targets of the same entropy (matched setting by setting, with the tuned "
     "families selected independently), which supports"),
    ("With hyperparameters and controls selected on the same validation data",
     "the fold-averaged macro AUROC of tuned distillation exceeded that of hard labels by only +0.36 to +0.82 points,",
     "the fold-averaged macro AUROC of tuned distillation (post hoc) exceeded that of hard labels by only +0.36 to "
     "+0.82 points and was lower on pooled predictions in three cohorts,"),
    ("With hyperparameters and controls selected on the same validation data",
     "a similar or higher Macro F1 point estimate than the distilled MLP in four cohorts",
     "a higher Macro F1 point estimate than the tuned distilled MLP in four of the five cohorts"),
    # ---- Discussion: what the teacher adds
    ("The entropy-matched control keeps the entropy",
     "removed the gain, the useful part of the targets lies in how they differ between examples of the same class "
     "rather than in the class-level pattern of confusions.",
     "did not reproduce the gain, the useful part of the targets appears to lie in how they differ between examples "
     "of the same class rather than in the class-level pattern of confusions, although permutation also breaks other "
     "links between an example and its target."),
    ("The entropy-matched control keeps the entropy",
     "and that the result does not depend on properties specific to the foundation model;",
     "and argues against a dependence on properties specific to the foundation model, although it does not show that "
     "the two teachers are equivalent;"),
    # ---- Discussion: choice of student
    ("The small and inconsistent effect of distillation on XGBoost",
     "full-size XGBoost had a similar or higher Macro F1 than the distilled MLP in four cohorts",
     "full-size XGBoost had a higher Macro F1 point estimate than the tuned distilled MLP in four of the five cohorts"),
    ("The small and inconsistent effect of distillation on XGBoost",
     "the MLP was the smallest and fastest of the students compared here",
     "the MLP was the smallest and fastest of the students whose cost was measured (Table 7)"),
    # ---- Limitations
    ("The PTB-XL data had been analysed in preliminary work",
     "some intervals that exclude zero are expected by chance.",
     "some intervals that exclude zero are expected by chance. The smoothing family had six candidates and the "
     "distillation and entropy-matched families twelve each, which gives the latter more chances to fit the "
     "validation set, and because the quota and natural cohorts differ in both class mix and training composition, "
     "their comparison does not isolate an effect of sample size or prevalence."),
    ("The PTB-XL data had been analysed in preliminary work",
     "removing them from scoring did not change the conclusions, but undetected repeat patients cannot be excluded.",
     "removing them from scoring did not change the conclusions, but the models, early stopping and configuration "
     "choices were not rerun without them, and undetected repeat patients cannot be excluded."),
    # ---- Conclusions
    ("In five patient-level cohorts from two public ECG databases",
     "In five patient-level cohorts from two public ECG databases",
     "In five cohorts from two public ECG databases"),
    ("In five cohorts from two public ECG databases",
     "it depended on example-specific teacher probabilities but not on TabPFN as the teacher, shrank when the MLP "
     "student was tuned,",
     "it was not reproduced by within-class shuffled or class-mean teacher targets, was also obtained with an XGBoost "
     "teacher, shrank when the MLP student was tuned (intervals including zero in both eligible cohorts),"),
]
ABSTRACT_MAX_WORDS = 300


def rep_run(p, old, new):
    assert p.text.count(old) == 1, (old[:60], p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, ("spans runs", old[:60])
    hit[0].text = hit[0].text.replace(old, new)


def main(path):
    d = docx.Document(path)
    for start, old, new in EDITS:
        if start == ABSTRACT:    # the first abstract edit changes its opening words; find it by a stable phrase
            ps = [p for p in d.paragraphs if ABSTRACT_ANCHOR in p.text]
        else:
            ps = [p for p in d.paragraphs if p.text.startswith(start)]
        assert len(ps) == 1, (start, len(ps))
        rep_run(ps[0], old, new)
        print("edited:", start[:40], "|", old[:50])
    abstract = [p for p in d.paragraphs if p.text.startswith("Distillation targets for compact electrocardiogram")]
    assert len(abstract) == 1
    n = len(abstract[0].text.split())
    print("abstract words:", n)
    assert n <= ABSTRACT_MAX_WORDS, n
    d.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
