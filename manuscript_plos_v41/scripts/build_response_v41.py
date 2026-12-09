#!/usr/bin/env python3
"""v41: draft 'Response to Reviewers' (PONE-D-26-55496).

Reviewer and journal comments are copied verbatim from the decision letter. Responses repeat only numbers that occur
in the revised manuscript, S1 Appendix or decision letter; this is checked automatically. Statements that only the
author can confirm are marked [AUTHOR: ...] and highlighted.

Usage: python build_response_v41.py <DECISION_LETTER.docx> <Manuscript.docx> <S1_Appendix.docx> <out.docx>
"""
from __future__ import annotations

import re
import sys

import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Pt

TITLE_NEW = None  # read from the manuscript

INTRO = (
    "Dear Dr. Alotaibi,\n"
    "Thank you for handling the manuscript and for the opportunity to revise it. The reviewer’s report led to new "
    "control experiments, a narrower framing and several new analyses. The controls requested in the report were "
    "defined in a written protocol that was frozen before they were run, and they were evaluated on the outer test "
    "folds of the original experiments. Because those folds had already been seen, the manuscript labels these "
    "analyses as exploratory and reports every arm and contrast defined in the protocol, including results that "
    "weaken the original conclusion. Three analyses were added after the protocol: post hoc temperature scaling, "
    "requested in comments 21 and 22; a sensitivity analysis for duplicate recordings found during an audit of "
    "the partitions; and the computation of macro AUROC within each outer fold, adopted after a final consistency "
    "check (comment 6). All three are labelled as post hoc.\n"
    "Below, each comment is reproduced in italics, followed by my response and the location of the changes. Section "
    "names refer to the revised manuscript; tables with letters (for example, Table U) are in S1 Appendix. All changes "
    "are shown in the file ‘Revised Manuscript with Track Changes’.")

SUMMARY = [
    "Title and framing. The title now reads “{title}”. The Introduction and Abstract state that the teacher sees the "
    "same features and labels as the student, so the study asks whether teacher targets help beyond uniform "
    "softening, not whether the teacher adds outside information.",
    "New controls (Methods and Results, “Controls added during peer review”; Table 6; S1 Appendix, Section 9): an "
    "XGBoost teacher; within-class shuffled and class-mean teacher targets; a tuned MLP with three initialization "
    "seeds; class-weighted and prior-corrected hard-label baselines; tuned and size-matched XGBoost; logistic "
    "regression and a random forest.",
    "Conclusion after the controls. The advantage of distillation over tuned and entropy-matched smoothing remained, "
    "was not reproduced by within-class shuffled or class-mean teacher targets, was also obtained with an XGBoost "
    "teacher, and was smaller with a "
    "tuned MLP, with which it was no longer distinguishable from zero against tuned smoothing in the two eligible "
    "cohorts. "
    "Abstract, Discussion and Conclusions were rewritten accordingly.",
    "Presentation and statistics: Table 2 completed; the former Table 4 split into Tables 4 (MLP) and 5 (XGBoost) "
    "with the post hoc partition-averaged intervals; Table 3 extended to five cohorts with NLL and Brier score; "
    "Figs 2–4 redrawn; intervals for ECE differences; post hoc temperature scaling.",
    "Discrimination. A final check of the revised analyses showed that macro AUROC computed on the pooled out-of-fold "
    "predictions of tuned models also compares scores across folds that chose different targets and therefore "
    "have different probability scales. Macro AUROC is now computed within each outer fold and averaged over folds "
    "(Methods; Table 3; pooled values in Table AB), labelled as a post hoc change. With this computation, tuned "
    "distillation had a higher macro AUROC than hard labels in every cohort, whereas on pooled predictions it was "
    "lower in three cohorts; the Abstract and Results give both, and the earlier statement that it did not improve "
    "discrimination was withdrawn.",
    "Data: the minimal data set and all code are deposited on Zenodo (https://doi.org/10.5281/zenodo.24928995).",
]

JOURNAL = [
    ("The revised manuscript and supporting files follow the PLOS ONE formatting samples, and the files are named "
     "‘Response to Reviewers’, ‘Revised Manuscript with Track Changes’, ‘Manuscript’, ‘S1 Appendix’ and Fig1–Fig4."),
    # PLOS note removed: checked against both PLOS formatting samples with the author, 9 Dec 2026 (build_plos_format_v41.py)
    ("The section “Use of artificial intelligence tools” (Materials and methods) names every tool and model, states "
     "which parts of the work they affected (code, text, tables and figures, reference checks and recomputation "
     "checks), states that the tables and figures were generated by scripts with no values typed by hand, explains "
     "that checks run with the same AI tool show internal consistency rather than independent verification, and "
     "lists the verification done by the author (see also the response to comment 16)."),
    ("The minimal data set needed to replicate the findings (derived feature tables, cohort and partition manifests, "
     "stored out-of-fold predictions, and the code that generates every table and figure) is deposited on Zenodo "
     "(https://doi.org/10.5281/zenodo.24928995), and reference [50] now points to this record. "
     "[AUTHOR: publish the Zenodo record with the full package before submitting the revision.]"),
    ("The Data Availability statement in the submission form will read: “The derived feature tables, cohort and "
     "partition manifests, stored out-of-fold predictions and the code that generates every table and figure are "
     "available from Zenodo (https://doi.org/10.5281/zenodo.24928995). The source databases are publicly available: "
     "PTB-XL from PhysioNet (https://doi.org/10.13026/kfzx-aw45), PTB-XL+ from PhysioNet "
     "(version 1.0.1, https://doi.org/10.13026/g6h6-7g88; the feature files used are identical in versions 1.0.0 "
     "and 1.0.1) and Chapman-Shaoxing from figshare (https://doi.org/10.6084/m9.figshare.c.4560497).”"),
    ("The reviewer did not ask for specific new citations. The two works mentioned in the report, the 2021 "
     "PhysioNet/Computing in Cardiology Challenge [5] and PTB-XL+ [41], were already cited and are retained. Two recent "
     "studies that distil tabular foundation models into compact students [24, 25] were added to the Introduction, "
     "and two preprints were updated to their conference versions [15, 44]."),
]

R = {
    1: ("I agree. The teacher is fitted on the same 50 features and labels and cannot add outside information. The "
        "title no longer asks whether the teacher adds information; it now describes the comparison (distillation "
        "versus label smoothing). The Introduction states that soft targets learned from the same data cannot supply "
        "absent information, that any benefit may come from regularization or from smoothing out label noise, and "
        "that the design cannot separate these mechanisms; the question tested is whether teacher targets improve the "
        "student beyond uniform softening and whether a gain depends on the instance-specific structure of the "
        "teacher’s probabilities. The Discussion (What the teacher adds) repeats that regularization, label-noise "
        "smoothing and transfer cannot be separated here. The new controls (comments 2 and 9) narrow which part of the "
        "targets matters but do not change this limit."),
    2: ("I agree and added this control. A hard-label XGBoost teacher with the fixed settings of the XGBoost student "
        "produced inner out-of-fold targets with the same three-fold splits as TabPFN, and the MLP was trained on the "
        "resulting distillation and entropy-matched families with the same 24-configuration grid (Methods and Results, "
        "Controls added during peer review; Table 6; Table U). Its inner out-of-fold Macro F1 was 0.9–2.6 points below "
        "that of the TabPFN teacher. Distillation from this teacher still improved the MLP over tuned smoothing "
        "(+0.22 to +0.92 pp) and over its own entropy-matched family (+0.10 to +0.71 pp). TabPFN distillation exceeded "
        "XGBoost distillation on average in all five cohorts (+0.01 to +0.75 pp) and in 16 of the 17 partitions, but "
        "the per-partition interval lay entirely above zero in only 2 of the 17, and in PTB-XL eligible-15,160 the two teachers gave "
        "almost the same result (+0.01 pp, 95% CI −0.55 to 0.60). The manuscript therefore states, in the Abstract, "
        "Results, Discussion and Conclusions, that distillation from either teacher helped and that an advantage "
        "specific to TabPFN was not established."),
    3: ("I agree and added a tuned, multi-seed hard-label MLP. For each outer fold and each of three initialization "
        "seeds, 72 hard-label candidates (three widths, three learning rates, four weight decays, two dropout values) "
        "were compared on student-validation Macro F1, and the models of the smoothing, distillation and entropy-matched "
        "grids were then trained with the chosen hyperparameters (Methods, Tuned MLP; Results; Table 6; Table V for each seed). "
        "Tuning raised the hard-label Macro F1 by 0.16 to 0.60 points in the 5,000-patient cohorts but lowered it in "
        "the eligible cohorts (by 0.38 and 0.46 points). The reviewer’s concern was partly borne out: with the tuned "
        "MLP, the distillation advantage in the 5,000-patient cohorts was smaller (+0.44 to +0.67 pp versus tuned "
        "smoothing, +0.39 to +0.54 pp versus entropy-matched smoothing and +0.52 to +0.81 pp versus hard labels; "
        "positive in all 15 partitions). In PTB-XL eligible-15,160 the difference from tuned smoothing was +0.10 pp "
        "(95% CI −0.27 to 0.46), whereas those from entropy-matched smoothing (+0.50 pp, 95% CI 0.15 to 0.85) and hard "
        "labels (+0.57 pp, 95% CI 0.18 to 0.94) remained; in Chapman eligible-9,315 none of the three differences was "
        "distinguishable from zero. These results are reported in the Abstract (−0.14 to 0.67 points versus "
        "smoothing), Results, Discussion and Conclusions."),
    4: ("I agree. The Abstract now states that the gains were clearest in the 5,000-patient cohorts and that in the "
        "largest cohort the interval versus smoothing included zero; the Results give both PTB-XL eligible-15,160 "
        "intervals (tuned and fixed) and the grid consistency (8 of 12 and 6 of 12 configurations in the two eligible "
        "cohorts, with the dependence on the distillation weight); the Discussion (Principal findings) and "
        "Conclusions say that the evidence came mainly from the three 5,000-patient cohorts and that the gain was "
        "smallest in the largest cohort. The title no longer contains “multi-cohort”."),
    5: ("I agree. The statement “15 of 15 partitions” was removed from the Abstract and the Discussion. Where the "
        "Results report partition counts, they now add that the partitions resample the same two databases and are "
        "not independent replications; the Methods (Data sources and cohorts, Table 1 notes) state that the "
        "overlapping cohorts are not independent samples, and the Limitations repeat this. The post hoc "
        "partition-averaged intervals in Tables 4 and 5 are described as reflecting patient sampling only."),
    6: ("I partly agree. Table 3 now covers all five cohorts, and the point on calibration stands (see below), but "
        "the lower AUROC of the tuned distilled MLP depends on how macro AUROC is computed. A final check "
        "showed that macro AUROC computed on the "
        "pooled out-of-fold predictions of the five folds also compares scores across folds of the tuned models "
        "that chose different targets and therefore have different probability scales; on pooled predictions the "
        "macro AUROC of the tuned distilled MLP "
        "was lower than that of the hard-label MLP in three cohorts. Macro AUROC is therefore now computed within each "
        "outer fold and averaged over folds (Methods, Outcomes and statistical analysis; Table 3; pooled values in "
        "Table AB, labelled as a post hoc change). With this computation the macro AUROC of the tuned distilled MLP "
        "was similar to that of the fixed distilled MLP (−0.15 to +0.10 points) and higher than that of the "
        "hard-label MLP in every cohort (+0.36 to +0.82 points); the Abstract, Results (Calibration and "
        "discrimination) and Discussion (Principal findings) report this small gain together with the direction of "
        "the pooled result, and the Methods state that the two computations answer different questions. The ECE of the tuned distilled MLP was higher than that of the "
        "hard-label MLP in every cohort (+2.99 to +9.02 pp, now with intervals); the post hoc temperature scaling "
        "requested in comments 21 and 22 shows that this difference was largely removed by one temperature per "
        "outer fold, fitted on that fold’s student-validation data."),
    7: ("I agree and added two baselines (Methods, Class-imbalance baselines): hard labels with inverse-frequency "
        "class weights, and a prior (logit) correction p_adj ∝ p/π^λ with λ chosen on student-validation data from "
        "seven values, applied to hard-label MLP and XGBoost, to the class-weighted models and to tuned distillation. "
        "Neither closed the gap (Results; Table 6): tuned distillation exceeded prior-corrected hard labels by +0.75 "
        "to +1.42 pp and class-weighted hard labels by +1.23 to +4.05 pp, and with the prior correction applied to "
        "both it exceeded hard labels by +0.75 to +1.51 pp. For the MLP, class weighting lowered Macro F1 in the "
        "naturally distributed cohorts. For XGBoost, class weighting and prior correction changed Macro F1 by −0.05 "
        "to +2.82 points; in Chapman eligible-9,315 class-weighted XGBoost reached 66.58%, above the tuned distilled "
        "MLP (65.65%), which the Results and Discussion report. The validation-tuned prior correction shifts the "
        "decision boundary between classes; a separate search over per-class thresholds was not added."),
    8: ("I agree. The Teacher section and the Results now report the Macro F1 of the three inner out-of-fold teachers "
        "that actually generated the targets, on the student-training set: 74.39%, 69.71%, 72.58%, 68.02% and 63.98% "
        "in the five cohorts (also in Table 6 (b)). The standalone teacher fitted on the full student-training set is "
        "kept in Table 2 as a reference and is labelled as such."),
    9: ("I agree and added both controls (Methods and Results, Teacher-structure controls; Table 6; Table U). With the "
        "TabPFN teacher and the distillation formula and grid unchanged, the teacher vectors were either permuted "
        "among student-training examples of the same class (Dshuf) or replaced by the mean teacher vector of the "
        "class (Dcmean). Both controls stayed within 0.5 points of tuned uniform smoothing (−0.47 to +0.15 points), "
        "and tuned distillation exceeded Dshuf by +0.80 to +2.02 pp and Dcmean by +0.36 to +1.67 pp; the smallest "
        "difference, from Dcmean in PTB-XL eligible-15,160, had an interval that included zero (+0.36 pp, 95% CI "
        "−0.20 to 0.94). These controls therefore point to the teacher vector of the individual example rather than "
        "the class-level pattern, although permutation also breaks other links between an example and its target. "
        "The Discussion (What the teacher adds) now explains that the entropy-matched "
        "control also changes the probability of the reference class and never ranks a wrong class first, so D minus "
        "EM does not isolate the wrong-class structure; it lists the possible sources of the gain and a control that "
        "could separate them, which was not part of this study. The Abstract reports the comparisons with "
        "entropy-matched, shuffled and class-mean targets without attributing the gain to a specific part of the "
        "teacher’s distribution."),
    10: ("I partly agree. XGBoost was tuned (maximum depth 2, 4 or 6 × learning rate 0.05, 0.1 or 0.3) with hard "
         "labels: tuning lowered its Macro F1 in four cohorts and raised it by 0.09 points in Chapman eligible-9,315. "
         "A size-matched XGBoost (maximum depth 3, learning rate 0.3, at most 135 rounds; at most 14,850 stored "
         "values, fewer than the MLP’s 15,109 parameters) was trained on hard labels, S(0.15) and D(0.5, 1). Its Macro "
         "F1 was neither consistently higher nor consistently lower than that of the tuned distilled MLP (from 2.03 "
         "points lower to 0.45 points higher). Its serialized files were 266–760 kB, and classifier-only latency was "
         "0.029–0.045 ms per record (Results; "
         "Table 7; Table X). The Results and Table 7 notes now explain that stored values of the two model types are "
         "different kinds of quantity and that serialized size is the more direct memory comparison. I did not enlarge "
         "the smoothing grid: smoothing has a single parameter, Macro F1 changed by at most 0.72 pp across its six "
         "values, and the best smoothing configuration was below the best entropy-matched configuration in every "
         "cohort. The entropy-matched family, the control for the main contrast, has the same twelve candidates as "
         "distillation, so that comparison has an equal tuning budget."),
    11: ("I partly agree. Multinomial L2-regularized logistic regression (C from 0.01 to 100) and a random forest "
         "(500 trees, minimum leaf size 1, 5 or 20) were added, both trained on hard labels; both had a lower Macro F1 "
         "than the tuned distilled MLP in every cohort, the random forest coming closest in PTB-XL quota-5000 (72.55% "
         "versus 72.99%). The small tuned boosting model is covered by the tuned and size-matched XGBoost (comment "
         "10). A one-dimensional CNN on the raw leads was not added: the study compares training targets on a fixed "
         "feature table, and a raw-signal model would change the input, the architecture and the computational budget "
         "at once, so it addresses a different question. The Limitations now state this. The Discussion (Choice of "
         "student) was revised: the MLP is the smallest and fastest of the students whose cost was measured (Table 7), "
         "and logistic regression "
         "has fewer parameters, but its cost was not measured, and it had a lower Macro F1 in every cohort."),
    12: ("I agree. The Methods (Outcomes and statistical analysis) now describe the timing: the MLP was timed with "
         "PyTorch in eager mode (no TorchScript or compilation) on one thread, in evaluation mode with gradients "
         "disabled, on a pre-built float32 tensor, timing only the forward pass to the logits; XGBoost used "
         "inplace_predict on one thread without a DMatrix; for both, one warm-up call was made and the median time of "
         "1,000 calls for one record and of 20 calls for 1,000 records was recorded. No embedded device was tested; the "
         "Limitations state that costs cover the classifier only and were measured on one workstation, and the "
         "Results compare model types by serialized size and latency rather than by an embedded deployment."),
    13: ("I partly agree. Tables B and C continue to report that the revised extractor did not meet the pre-set QRS "
         "and QT criteria and met the PR criterion only for lead II against 12SL. The Methods explain why it was "
         "adopted, state that this decision was recorded before any model was trained on the features, and state that "
         "the criteria were not changed afterwards; the Limitations repeat that the intervals agree only moderately with clinical "
         "measurements. PTB-XL+ features were not used as predictors because they exist only for PTB-XL: the "
         "comparison needed one pipeline applied in the same way to both databases, and using PTB-XL+ features for one "
         "database and the present extractor for the other would have confounded database with feature pipeline. A "
         "sentence explaining this was added to the Methods (Signal processing and features). A PTB-XL-only "
         "sensitivity analysis with the PTB-XL+ intervals was not performed."),
    14: ("I agree that this is a limit of the feature set rather than of two leads. Changing the feature set would "
         "have changed every result, so the features were kept, and the Limitations now state that the 50 features "
         "omit measures that could be derived from leads I and II, such as the frontal QRS axis and the aVL voltage "
         "used in some hypertrophy criteria, which probably limits the recognition of HYP."),
    15: ("I agree with the limitation and did not add a cross-database test. The two databases use different label "
         "definitions (for example, the Chapman-Shaoxing rule counts sinus-rhythm variants without beat or morphology "
         "codes as NORM; Methods, Data sources and cohorts, with reference [39]), so a transfer test would mix domain "
         "shift with differences in the reference standard. Instead, the multi-cohort claim was limited: the title no "
         "longer contains “multi-cohort”, and the Abstract, Discussion and Conclusions describe five cohorts from two "
         "databases that are not independent replications. The Limitations now state that every cohort contains one "
         "recording per patient identifier with a single reference class, that the quota cohorts have an artificial class "
         "balance, so the estimates do not transfer directly to multi-label or clinical populations, and that no "
         "model was trained on one database and tested on the other."),
    16: ("I agree. The Methods (Status of the analyses) and Limitations state that the study was not preregistered "
         "and that the PTB-XL results are a second, more controlled look at data that had influenced the design. For "
         "the human audit, I read the configuration-selection and Macro F1 code, ran a short reproduction script "
         "(prepared with Claude Code) and compared its output with the MLP rows of Table 4 (the values matched), "
         "and confirmed one configuration selection by hand from the stored validation results (PTB-XL quota-5000, "
         "partition seed 42, distillation family, fold 1). The key results of the revision analyses were also "
         "recomputed from the stored predictions in MATLAB. Because the same AI tool prepared the MATLAB code, the "
         "manuscript describes these recomputations as checks of internal consistency, not as independent "
         "verification (Use of artificial intelligence tools). A full independent human re-implementation of the "
         "pipeline was not carried out."),  # author confirmed this description, 9 Dec 2026
    17: ("Done. Table 2 now includes the row “XGBoost, smoothing ε = 0.15”, and the XGBoost rows follow the order of "
         "the MLP rows."),
    18: ("Done. The former Table 4 is split into Table 4 (MLP) and Table 5 (XGBoost). In five-partition cohorts, the "
         "first line of each cell gives the planned summary and the second line the post hoc partition-averaged "
         "interval from the former Table H, labelled as post hoc. Table H is kept in S1 Appendix so that all intervals "
         "can be read in one table."),
    19: ("Done. All panels of Fig 2 now use the same x-axis range and show each partition-level difference with its 95% "
         "interval, and the partition mean with the post hoc partition-averaged interval."),
    20: ("Done. In Fig 3, α is shown by the shade of blue and T by the marker shape, and the caption links the "
         "configurations to Tables D and F and notes that the entropies are those of each cohort; entropy-matched configurations are drawn as larger open markers so that "
         "coinciding values stay visible; error bars show ± SD over partitions. Every panel spans the same Macro F1 "
         "range (4.0 pp), centred on the cohort’s own values. I chose a common span rather than a common absolute "
         "range because Macro F1 levels differ between cohorts by more than the differences within a cohort, which a "
         "common absolute range would compress."),
    21: ("Done. Fig 4 now shows single configurations (the TabPFN teacher and the MLP with hard labels, S(0.15), "
         "D(0.5, 1) and D(0.75, 4), the distillation configuration chosen most often), with 95% Wilson intervals in "
         "every bin with at least 30 records and a lower panel with the number of records in every bin. The tuned distilled MLP is kept as a dashed "
         "line and labelled as a combination of the configurations chosen in different folds. Temperature scaling was "
         "added as a post hoc analysis (Methods, Temperature scaling; Results, Calibration and discrimination; Tables "
         "Y and Z): one temperature per outer fold was fitted on the student-validation predictions and applied to "
         "that fold’s test predictions. Scaling lowered the ECE of the tuned distilled MLP from 5.13–13.68% to "
         "0.94–1.48% and made its difference from the scaled hard-label MLP small (−0.94 to +0.11 pp); after scaling, "
         "tuned distillation had the lowest NLL and Brier score of the MLP target families. Because the temperatures "
         "were fitted on the validation set also used for early stopping and target selection, and the test folds had "
         "been used before, the analysis is labelled post hoc and exploratory. Fig 4 itself still shows unscaled "
         "predictions, because it describes the calibration of the configurations as trained; the scaled comparison "
         "is given in Tables Y and Z, and the caption states that no temperature scaling was applied in the figure."),
    22: ("I agree. The Abstract no longer calls fixed distillation well calibrated. The Results compare calibration "
         "with hard labels: with fixed targets, the distilled MLP had a lower ECE than the hard-label MLP in every "
         "cohort (−2.04 to −0.67 pp), with per-partition intervals below zero in 13 of the 15 partitions of the "
         "5,000-patient cohorts and in PTB-XL eligible-15,160, but not in Chapman eligible-9,315; the hard-label and "
         "fixed-distillation XGBoost students also had low ECE (≤ 2.52%). All ECE differences now have patient-blocked "
         "bootstrap intervals. Post hoc temperature scaling is described in the response to comment 21."),
    23: ("Done. Table 3 now covers all five cohorts and gives macro AUROC (computed within folds), top-label ECE, NLL and Brier score for "
         "every model, so the NLL differences cited in the text can be read from the table."),
    24: ("This is a coincidence. An independent recount from the source label files, applying the mapping rules in "
         "S1 Appendix, Section 2, gave 820 HYP patients in each eligible cohort; no cap was applied. Both quota-5000 "
         "cohorts keep all HYP patients of their eligible pools, so they also contain 820 HYP patients each. A note was added "
         "to Table 1. While checking Table 1, I also found that a cohort rule was missing from the text: in PTB-XL, "
         "431 of 15,591 adult patients whose classifiable recordings mapped to more than one class were excluded. "
         "This rule is now stated in the Methods and in S1 Appendix, Section 2."),
    25: ("Done. The Methods state that each boosting round adds one tree per class, that is, five trees, and the "
         "Results give both trees and rounds (for example 1,015–1,655 trees, 203–331 boosting rounds of five trees). "
         "The notes to Table 7 define the stored-value count for each model type, state that these are different "
         "kinds of quantity and that serialized size is the more direct memory comparison."),
    26: ("I agree, and the Discussion (What the teacher adds) now says so explicitly: in Chapman eligible-9,315 the "
         "teacher’s outer-test Macro F1 (64.63%) was below that of the tuned distilled MLP (65.65%), largely because "
         "it recognized HYP poorly, and the inner out-of-fold teachers that generated the targets reached 63.98%. The "
         "student therefore gained from the targets without the teacher being the better classifier. Together with "
         "the XGBoost-teacher result (comment 2), this points to the structure of the targets rather than to the "
         "teacher’s accuracy, which the Discussion states without claiming knowledge transfer."),
    27: ("Yes. The Software and reproducibility section states that all tables and figures can be regenerated from "
         "the stored predictions without the TabPFN checkpoint, which is needed only to regenerate the teacher "
         "probabilities and the TabPFN timings, and that the checkpoint, distributed by its developers under their own "
         "licence, is not redistributed. It now also states that the teacher probabilities were computed on the Apple "
         "GPU and that regeneration on other hardware was not attempted, so small numerical differences there cannot "
         "be excluded. The controls added during revision also use only the stored teacher probabilities."),
}

REC = ("Regarding the recommendation: a non-TabPFN out-of-fold teacher (comment 2), a tuned multi-seed hard-label MLP "
       "(comment 3), hard-label baselines with class weights and prior correction (comment 7), and linear, random-forest "
       "and small-tree baselines (comments 10 and 11) were added. The title, Abstract and Conclusions were narrowed "
       "(comments 1, 4 and 15); a cross-database test was not added, and the multi-cohort claim was limited instead "
       "(comment 15). The S1 Appendix tables are generated by scripts from the stored predictions, like the main tables; "
       "values that appear in both, such as the partition-averaged intervals of the five-partition cohorts in Table H "
       "and Tables 4 and 5, and the "
       "Macro F1 of the added models in Table W and Table 6, were checked to agree.\n"
       "Thank you again for the careful report.\n"
       "Sincerely,\n"
       "Mehmet Kuntalp")

NUM = re.compile(r"(?<![\w.])[+−-]?\d[\d,]*(?:\.\d+)?%?")


def nums(t):
    return {n.lstrip("+−-").rstrip("%,") for n in NUM.findall(t)}


def all_text(d):
    t = [p.text for p in d.paragraphs]
    t += [c.text for tb in d.tables for r in tb.rows for c in r.cells]
    return "\n".join(t)


def parse_letter(letter):
    lines = [x.strip() for p in docx.Document(letter).paragraphs for x in p.text.split("\n")]
    a = lines.index("Journal Requirements:") + 2
    b = next(i for i, l in enumerate(lines) if "HTML markup is below" in l)
    starts = [i for i in range(a, b) if re.match(r"^\d\.\s?\S", lines[i])]
    journal = [" ".join(x for x in lines[s:e] if x.strip()) for s, e in zip(starts, starts[1:] + [b])]
    i0 = lines.index("2. Major Concerns")
    i1 = lines.index("4. Recommendation")
    rev = {}
    for l in lines[i0:i1]:
        m = re.match(r"^(\d{1,2})\. (.*)", l)
        if m and int(m.group(1)) <= 27 and not l.startswith(("2. Major", "3. Minor")):
            rev[int(m.group(1))] = l
    rec = lines[i1 + 1]
    summary = lines[lines.index("1. Summary and General Impression") + 1: i0]
    return journal, rev, rec, summary


def add_par(doc, text, italic=False, bold=False, size=11, style=None):
    p = doc.add_paragraph(style=style)
    for k, part in enumerate(re.split(r"(\[AUTHOR:[^\]]*\])", text)):
        if not part:
            continue
        r = p.add_run(part)
        r.italic, r.bold = italic, bold
        r.font.size = Pt(size)
        if part.startswith("[AUTHOR:"):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def main(letter, ms, s1, out):
    md, sd = docx.Document(ms), docx.Document(s1)
    title = md.paragraphs[0].text.strip()
    journal, rev, rec, summary = parse_letter(letter)
    assert len(journal) == 5 and sorted(rev) == list(range(1, 28)), (len(journal), sorted(rev))
    corpus = all_text(md) + all_text(sd) + "\n".join(p.text for p in docx.Document(letter).paragraphs)
    mine = "\n".join([INTRO, *[s.format(title=title) for s in SUMMARY], *JOURNAL, *R.values(), REC])
    # URLs, DOIs and dotted version identifiers (e.g. dataset version 1.0.1) are not results; they are left out
    missing = sorted(nums(re.sub(r"https?://\S+|10\.\d{4,}/\S+|\b\d+\.\d+\.\d+\b", "", mine))
                     - nums(corpus) - {"1", "2", "3"})
    print("numbers in the responses not found in manuscript, S1 or letter:", missing)
    assert not missing
    doc = docx.Document()
    st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(11)
    add_par(doc, "Response to Reviewers", bold=True, size=14)
    add_par(doc, f"Manuscript PONE-D-26-55496. Revised title: {title}")
    for k, para in enumerate(INTRO.split("\n")):
        add_par(doc, para)
    add_par(doc, "Summary of the main changes", bold=True, size=12)
    for s in SUMMARY:
        add_par(doc, s.format(title=title), style="List Bullet")
    add_par(doc, "Journal requirements", bold=True, size=12)
    for q, a in zip(journal, JOURNAL):
        add_par(doc, q, italic=True)
        add_par(doc, "Response: " + a)
    add_par(doc, "Reviewer #1", bold=True, size=12)
    add_par(doc, "\n".join(summary), italic=True)
    add_par(doc, "Response: Thank you for the detailed report and for recomputing the paired differences. The design "
                 "and inference problems you identify are addressed point by point below.")
    for k in range(1, 28):
        if k == 1:
            add_par(doc, "Major concerns", bold=True)
        if k == 17:
            add_par(doc, "Minor concerns", bold=True)
        add_par(doc, rev[k], italic=True)
        add_par(doc, "Response: " + R[k])
    add_par(doc, "Recommendation", bold=True)
    add_par(doc, rec, italic=True)
    for para in REC.split("\n"):
        add_par(doc, para)
    doc.save(out)
    words = len(mine.split())
    print("saved", out, "| response words", words)


if __name__ == "__main__":
    main(*sys.argv[1:5])
