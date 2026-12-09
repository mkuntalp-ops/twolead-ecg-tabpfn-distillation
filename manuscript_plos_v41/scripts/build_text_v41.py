"""v41 Results text revisions (called by build_results_v41.py). Numbers in the text come from the stored CSVs
listed in INTERNAL_CHECKS/08_V41_METIN_DEGISIKLIK_KAYDI.md (Results section), where each is traced."""
from __future__ import annotations

from build_results_v41 import clone_par_after, rep, set_par

EXPECT = {62: "where ", 74: "Table 1 summarizes", 79: "Among the MLP students", 81: "Fig 2 and Table 4",
          83: "Table 4.", 87: "For the XGBoost student", 88: "Secondary contrasts", 89: "Tuned distillation improved",
          91: "Macro F1 and probability", 96: "The MLP student stored", 71: "Because the same AI tool"}

P74 = ("Table 1 summarizes the five cohorts and Table 2 the Macro F1 of every model. The standalone TabPFN teacher, "
       "fitted on the full student-training set, was the most accurate model in four cohorts (74.91% in PTB-XL "
       "quota-5000, 73.05% in PTB-XL eligible-15,160). In the Chapman eligible cohort, however, it reached only "
       "64.63%, below the tuned (65.65%) and fixed (64.89%) distilled MLPs, although its macro AUROC remained the "
       "highest (92.71%; Table 3). The inner out-of-fold teachers that generated the targets, each fitted on about two "
       "thirds of the student-training set, reached a Macro F1 of 74.39%, 69.71%, 72.58%, 68.02% and 63.98% on the "
       "student-training sets of the five cohorts (in the order of Table 2); these values were obtained on different "
       "patients from the outer-test values and are not directly comparable with them. Performance was lower in the "
       "natural-5000 than in the quota-5000 cohort for every model, consistent with the smaller number of "
       "minority-class examples (for example 270 instead of 820 HYP patients), which also changes the test "
       "composition, and lower in Chapman-Shaoxing than in PTB-XL.")

P79 = ("Among the MLP students, the distillation targets gave the highest Macro F1 in every cohort, whether fixed "
       "(α = 0.5, T = 1) or tuned. Hard-label XGBoost, however, had a higher Macro F1 than every MLP student in the "
       "three 5,000-patient cohorts (for example 73.60% versus 72.99% for the tuned distilled MLP in PTB-XL "
       "quota-5000), a similar value in PTB-XL eligible-15,160 (71.65% versus 71.75% for the fixed and 71.58% for the "
       "tuned distilled MLP) and a lower value in Chapman eligible-9,315 (63.76%). Fixed smoothing (ε = 0.15) changed "
       "the Macro F1 of XGBoost by −0.15 to +0.29 points relative to hard labels. These are point estimates; no "
       "equivalence test was performed. The XGBoost students are much larger than the MLP (see Model size and "
       "inference cost); a size-matched XGBoost is reported under Controls added during peer review.")

P81 = ("Tables 4 and 5 and Fig 2 give the paired differences in percentage points (pp) for the MLP and XGBoost "
       "students. For the MLP, tuned distillation minus tuned uniform smoothing was positive on average in all five "
       "cohorts (+0.51 to +1.56 pp), and so was tuned distillation minus the independently tuned entropy-matched "
       "family (+0.75 to +1.08 pp; Table 4). The differences were clearest in the three 5,000-patient cohorts, where "
       "the post hoc partition-averaged intervals excluded zero for both contrasts. The two eligible cohorts, with one "
       "partition each, gave weaker evidence: in PTB-XL eligible-15,160 the difference from tuned smoothing was "
       "+0.51 pp (95% CI −0.04 to 1.09), and in Chapman eligible-9,315 the difference from entropy-matched smoothing "
       "was +0.82 pp (95% CI 0.01 to 1.64), with a lower limit close to zero. Over the 15 partitions of the "
       "5,000-patient cohorts, the per-partition interval lay above zero in 8 for the comparison with tuned smoothing "
       "and in 10 for the comparison with entropy-matched smoothing, and none lay below zero; because these "
       "partitions resample the same two databases, they are not independent replications.")

P87_ADD = (" In the post hoc partition-averaged analysis, the intervals excluded zero for both contrasts in PTB-XL "
           "quota-5000 (+0.43 pp, 95% CI 0.09 to 0.76, and +0.38 pp, 95% CI 0.04 to 0.71) and included zero in PTB-XL "
           "natural-5000 and Chapman quota-5000 (Table 5).")

CONTROLS = [
    (None, "The analyses in this section were added in revision, after the outer-test results had been seen, and are "
           "exploratory checks of the main comparison (Table 6)."),
    ("XGBoost teacher.", " The inner out-of-fold Macro F1 of the hard-label XGBoost teacher was 0.9–2.6 points lower "
     "than that of the TabPFN teacher in every cohort. Distillation from this teacher still improved the MLP over "
     "tuned uniform smoothing on average in every cohort (+0.22 to +0.92 pp) and over its own entropy-matched family "
     "(+0.10 to +0.71 pp). TabPFN distillation exceeded XGBoost distillation on average in all five cohorts (+0.01 to "
     "+0.75 pp) and in 16 of the 17 partitions, but its per-partition interval lay above zero in only 2, and in PTB-XL "
     "eligible-15,160 the two teachers gave almost the same result (+0.01 pp, 95% CI −0.55 to 0.60). Distillation "
     "from either teacher therefore helped the MLP, but an advantage specific to TabPFN was not established."),
    ("Teacher-structure controls.", " Permuting the teacher vectors within each class (Dshuf) or replacing them by the "
     "class-mean teacher vector (Dcmean) removed the gain: both controls stayed within 0.5 points of tuned uniform "
     "smoothing (−0.47 to +0.15 points), and tuned distillation exceeded Dshuf by +0.80 to +2.02 pp and Dcmean by "
     "+0.36 to +1.67 pp on average. The smallest difference, from Dcmean in PTB-XL eligible-15,160, had an interval "
     "that included zero (+0.36 pp, 95% CI −0.20 to 0.94). The gain therefore depended mainly on the teacher vector "
     "of the individual example rather than on the class-level distribution of the teacher’s probabilities."),
    ("Tuned MLP.", " Tuning the hard-label MLP raised its Macro F1 by 0.16 to 0.60 points in the 5,000-patient "
     "cohorts but lowered it in the eligible cohorts (by 0.38 and 0.46 points; values averaged over three "
     "initialization seeds). With the tuned hyperparameters, the distillation advantage was smaller than with the "
     "default MLP: in the 5,000-patient cohorts, tuned distillation exceeded tuned smoothing by +0.44 to +0.67 pp, "
     "entropy-matched smoothing by +0.39 to +0.54 pp and hard labels by +0.52 to +0.81 pp, and all three differences "
     "were positive in all 15 partitions. In PTB-XL eligible-15,160 the difference from tuned smoothing was +0.10 pp "
     "(95% CI −0.27 to 0.46), whereas those from entropy-matched smoothing (+0.50 pp, 95% CI 0.15 to 0.85) and hard "
     "labels (+0.57 pp, 95% CI 0.18 to 0.94) remained. In Chapman eligible-9,315 none of the three differences was "
     "distinguishable from zero (−0.14, +0.16 and −0.15 pp), and the tuned MLP had a lower Macro F1 than the default "
     "MLP with both hard labels (63.98% versus 64.43%) and tuned distillation (63.83% versus 65.65%)."),
    ("Class-imbalance baselines.", " Neither class weighting nor prior correction closed the gap: tuned distillation "
     "exceeded prior-corrected hard labels by +0.75 to +1.42 pp and class-weighted hard labels by +1.23 to +4.05 pp, "
     "and with the prior correction applied to both it exceeded hard labels by +0.75 to +1.51 pp. For the MLP, class "
     "weighting lowered Macro F1 in the three naturally distributed cohorts (by 0.98 to 3.40 points)."),
    ("Other students.", " Tuning the maximum depth and learning rate of hard-label XGBoost lowered its Macro F1 in four "
     "cohorts and raised it by 0.09 points in Chapman eligible-9,315. Class weighting and prior correction changed "
     "the Macro F1 of XGBoost by −0.05 to +2.82 points, with the largest gains in the naturally distributed cohorts; "
     "in Chapman eligible-9,315, class-weighted XGBoost reached 66.58%, above the tuned distilled MLP (65.65%) and "
     "the TabPFN teacher (64.63%). The size-matched hard-label XGBoost, which stores fewer values than the MLP has "
     "parameters, had a Macro F1 0.07 points lower, 0.45 higher, 0.50 lower, 0.16 higher and 2.03 points lower than "
     "the tuned distilled MLP in the five cohorts (in the order of Table 2); these comparisons are descriptive. "
     "Logistic regression and the random forest had a lower Macro F1 than the tuned distilled MLP in every cohort; "
     "the random forest came closest in PTB-XL quota-5000 (72.55% versus 72.99%)."),
    ("Duplicate Chapman-Shaoxing recordings.", " Removing both members of each duplicate pair from scoring changed "
     "model-level Macro F1 by at most 0.08 points and paired differences by at most 0.07 pp. In the main analysis, no "
     "partition-averaged interval changed its relation to zero (28 contrasts), and in the revision analyses no "
     "cohort-mean difference changed sign. In Chapman eligible-9,315 the partition-averaged interval for tuned "
     "distillation versus entropy-matched smoothing kept its lower limit of 0.01 pp (+0.84 pp, 95% CI 0.01 to 1.64)."),
]

T6_CAPTION = ("Table 6. Controls added during peer review: paired differences in Macro F1 for the MLP student "
              "(percentage points) and Macro F1 (%) of the added models; all analyses are exploratory and were run "
              "after the outer-test results had been seen.")
T6_NOTES = (" Panel (a) is formatted as the planned summaries in Table 4 (B = 2,000 per partition; no "
            "partition-averaged intervals were computed). Panel (b): mean ± SD over partitions in five-partition "
            "cohorts, point estimate otherwise. Teachers, inner out-of-fold: Macro F1 of the three-fold inner "
            "out-of-fold predictions that generated the targets, on the student-training set, averaged over outer "
            "folds; these are not outer-test values. Tuned MLP: hard-label hyperparameters chosen on student-validation "
            "Macro F1 for each of three initialization seeds; Macro F1 values and differences are averaged over the "
            "seeds, and each bootstrap resample is applied to all three. Dxgb and EMxgb, distillation and "
            "entropy-matched targets from the XGBoost teacher; Dshuf, TabPFN teacher vectors permuted within class; "
            "Dcmean, class-mean TabPFN teacher vector; prior, validation-tuned prior (logit) correction; "
            "class-weighted, inverse-frequency class weights. The size-matched XGBoost stores at most 14,850 values "
            "(Table 7).")

P91 = ("Macro F1 and probability quality did not move together (Table 3; Fig 4). With fixed targets, the distilled MLP "
       "had a lower ECE than the hard-label MLP in every cohort (differences −0.67 to −2.04 pp; per-partition "
       "intervals below zero in 13 of the 15 partitions of the 5,000-patient cohorts and in PTB-XL eligible-15,160, "
       "−0.67 pp, 95% CI −1.00 to −0.13, but not in Chapman eligible-9,315, −0.79 pp, 95% CI −1.44 to 0.07) and the "
       "highest macro AUROC among the MLPs, whereas fixed uniform smoothing produced under-confident predictions in "
       "every cohort (ECE 7.93% and 8.03% in the two eligible cohorts). Selecting the target for Macro F1, however, "
       "favoured strongly softened targets in every family (Table F in S1 Appendix), and the tuned students of all "
       "three families were under-confident, their mean top-label confidence lying 5–23 pp below their accuracy "
       "(Table J in S1 Appendix). The ECE of the tuned distilled MLP was higher than that of the hard-label MLP in "
       "every cohort (+2.99 to +9.02 pp; intervals above zero in 13 of the 15 partitions and in both eligible "
       "cohorts), for example 11.47% versus 4.78% in PTB-XL quota-5000 and 10.15% versus 2.33% in Chapman "
       "eligible-9,315. Its macro AUROC was lower than that of the fixed distilled MLP in every cohort and lower than "
       "that of the hard-label MLP in three cohorts (for example 91.91% versus 92.35% in PTB-XL eligible-15,160 and "
       "89.88% versus 90.35% in Chapman eligible-9,315), so tuned distillation did not improve discrimination. Tuned "
       "distillation nevertheless had lower NLL than tuned entropy-matched smoothing in every cohort (differences "
       "−0.213 to −0.047 nats). Hard-label and fixed-distillation XGBoost students had low ECE (≤ 2.52%). Post hoc "
       "recalibration, such as temperature scaling, was not studied.")

P96 = ("The MLP student stored 15,109 parameters (62 kB) and classified one record in about 0.011 ms on one CPU thread "
       "(Table 7). The early-stopped XGBoost students used 1,015–1,655 trees (203–331 boosting rounds of five trees; "
       "39,658–70,274 stored values) with hard labels and 1,740–3,035 trees (348–607 rounds; 75,060–130,739 values) "
       "with fixed distillation targets, 2.6–8.7 times as many stored values as the MLP has weights and biases under "
       "the counting rule of Table 7 (2.6–4.7 times with hard labels); serialized, they took 1.5–2.6 and 2.7–4.8 MB, "
       "and they were 4.6–9.1 times slower per record, though well below 1 ms. Distillation targets increased the "
       "number of trees before early stopping (median over all folds and partitions 1,260 versus 2,140 trees). The "
       "size-matched XGBoost stored 4,934–14,170 values, fewer than the MLP in all 15 reference models, but its "
       "serialized file (266–760 kB) was still several times larger than that of the MLP, because the format stores "
       "further fields for every node (at 4 bytes per stored value it would take 20–57 kB), and it took 0.029–0.045 "
       "ms per record. The TabPFN teacher needs its 203 MB checkpoint and the training set at prediction time; "
       "fitting and predicting, a different operation from the students’ prediction-only latency, took 9–12 s per "
       "1,000 test records on the workstation GPU and 20 s on its CPU.")


def apply_text(d, P, extra, make_t6):
    for i, s in EXPECT.items():
        assert P[i].text.startswith(s), (i, P[i].text[:60])
    T4, T5x, cap5, notes5 = extra
    # Methods: partition-averaged interval now in the main tables
    rep(P[62], "because it was added post hoc, it is reported only in Table H in S1 Appendix.",
        "because it was added post hoc, it is labelled as such in Tables 4 and 5, next to the planned summaries.")
    rep(P[71], "compared its output with the MLP rows of Table 4", "compared its output with Table 4")
    set_par(P[74], P74)
    set_par(P[79], P79)
    set_par(P[81], P81)
    P[87].runs[-1].text += P87_ADD
    old89 = P[89].text
    assert "positive in 15 of the 15 partitions of the five-partition cohorts" in old89
    assert "(Table H in S1 Appendix)" in old89
    set_par(P[89], old89.replace("positive in 15 of the 15 partitions of the five-partition cohorts",
                                 "positive in all 15 partitions of the 5,000-patient cohorts")
            .replace("(Table H in S1 Appendix)", "(Tables 4 and 5)"))
    # New subsection after the secondary-contrast paragraph
    head = clone_par_after(P[89]._p, P[88], [("Controls added during peer review", "plain")])
    anchor = head
    lead_tmpl = P[52]          # Methods item with bold lead ("Teacher-structure controls.")
    assert lead_tmpl.runs[0].bold and lead_tmpl.text.startswith("Teacher-structure controls.")
    for lead, body in CONTROLS:
        if lead is None:
            anchor = clone_par_after(anchor._p, P[89], [(body, "plain")])
        else:
            anchor = clone_par_after(anchor._p, lead_tmpl, [(lead, "bold"), (body, "plain")])
    cap6 = clone_par_after(anchor._p, P[83], [(T6_CAPTION, "bold")])
    t6 = make_t6(P[83]._parent)
    cap6._p.addnext(t6)
    clone_par_after(t6, P[84], [("Notes.", "italic"), (T6_NOTES, "plain")])
    set_par(P[91], P91)
    set_par(P[96], P96)
