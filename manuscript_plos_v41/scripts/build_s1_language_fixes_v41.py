#!/usr/bin/env python3
"""v41: S1 Appendix wording and table-format corrections after the fifth AI audit (writing-focused author-side audit,
9 Dec 2026; triage in INTERNAL_CHECKS/12_TUR5_YAZIM_TRIYAJI.md, items S02-S18). Run after build_s1_v41.py.

Checked against the code before editing:
- QTc: feature_extraction/feat50_v2.py uses max(RR, 0.30 s), i.e. a lower bound, not an exclusion (S04).
- Kurtosis is clipped with np.clip(kurtosis, -5, 50) (S06).
- Chapman NORM rule: extract_chapman_v2.py requires an empty "Beat" field; that field holds both beat and morphology
  codes (the CD, ST/T-MI and HYP code lists are read from it), which matches "without beat or morphology codes" in the
  main text (S11).
- Table C N: evaluate_v2_heldout.py drops records without a reference value; one held-out record has no Uni-G lead II
  QRS or QT value (14,159), and 161 of the 13,079 records without AF have no 12SL global PR (12,918) (S09).
- Table X: the booster is truncated to rounds 0..best_iteration, so the count includes the best iteration (S18).
- Table B criterion 2 ("146 ms tavaninda kayit kalmaz", ANALIZ_PLANI_v22.md) concerns the ceiling; the note states
  how it was judged without changing the criterion (S07).
No number in the results is changed; Table C counts only gain thousands separators.

Sixth AI audit (9 Dec 2026): Table B note cites how the analysis plan described the 146 ms ceiling (its wording:
"146 ms tavaninda kayit kalmaz", after describing the ceiling as produced by the fixed QRS search window); Table Q
counts records (Chapman-Shaoxing has no separate patient identifier).

Usage: python build_s1_language_fixes_v41.py <S1_Appendix.docx>   (edits in place; not idempotent)
"""
from __future__ import annotations

import sys

import docx

PAR_EDITS = [  # (paragraph start, old, new)
    ("Table B. Pre-specified acceptance criteria", "Differences are ours minus reference.",
     "Differences are extractor minus reference. Criterion 2 was judged on the ceiling itself: the analysis plan, "
     "written before the extractor was revised, described the 146 ms value as a ceiling produced by the fixed QRS search window "
     "of the original code; the revised code has no such ceiling, and the records at 146 ms are measured durations, "
     "not clipped values."),                                                                                # S08, S07
    ("Table C. Agreement of the original and revised", "Differences are ours minus reference",
     "N differs between rows because records without a reference value were excluded. Differences are extractor "
     "minus reference"),                                                                                     # S08, S09
    ("PTB-XL: diagnostic statements with likelihood", "SR, SB, ST, SI or SA rhythm without beat codes → NORM",
     "SR, SB, ST, SI or SA rhythm with an empty Beat field (which holds the beat and morphology codes) → NORM"),  # S11
    ("Table D. ", "Descriptive only: no configuration was selected on these values.",
     "Descriptive only: these outer-test values were not used to select any configuration."),               # S12
    ("Table E. ", "Descriptive only: no configuration was selected on these values.",
     "Descriptive only: these outer-test values were not used to select any configuration."),               # S12
    ("Table F. ", "(number of outer folds × partitions in parentheses; 25 per family in five-partition cohorts, "
     "5 otherwise)",
     "(in parentheses, the number of outer folds and partitions in which each configuration was chosen; 25 choices "
     "per family in five-partition cohorts, 5 otherwise)"),                                                 # S13
    ("Table H. Post hoc summary", "(B = 10,000; in five-partition cohorts the same resampled patients are used in "
     "every partition)",
     "(B = 10,000; in five-partition cohorts the same resampled patients are used in every partition; in "
     "single-partition cohorts the interval is that of the one partition)"),                                # S15
    ("Table Q. Confusion matrices, Chapman eligible-9,315", "counts of patients", "counts of records"),     # sixth audit
    ("Table X. Size-matched XGBoost", "Boosting rounds include the early-stopping round;",
     "Boosting rounds are those up to and including the best validation round, at which the model was truncated;"),  # S18
    ("Table Z. Post hoc temperature scaling", "Negative values favour the first model.",
     "Differences are the first model minus the comparator; negative values (lower ECE, NLL or Brier score) favour "
     "the first model."),                                                                                   # S16
]
TABLE_A_EDITS = [  # Table A (first table), rule column: (old, new)
    ("(a rescaled entropy, unchanged from the original extractor)",
     "(a density-based variant of the entropy, unchanged from the original extractor)"),                   # S02
    ("isoelectric level = mean of R − 100 to R − 60 ms, subtracted.",
     "isoelectric level = mean of the median beat from R − 100 to R − 60 ms, subtracted from the median beat."),  # S03
    ("with RR in s (RR ≥ 0.30 s);", "with RR in s and a lower bound of 0.30 s;"),                          # S04
    ("All relative to the isoelectric level, in mV.",
     "Amplitudes relative to the isoelectric level, in mV; ST slope in mV/s."),                            # S05
    ("kurtosis (limited to −5 to 50).", "kurtosis (clipped to [−5, 50])."),                                # S06
]
TABLE_C_INDEX = 2


def rep_run(p, old, new):
    assert p.text.count(old) == 1, (old[:60], p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, ("spans runs", old[:60])
    hit[0].text = hit[0].text.replace(old, new)


def main(path):
    d = docx.Document(path)
    for start, old, new in PAR_EDITS:
        ps = [p for p in d.paragraphs if p.text.startswith(start)]
        assert len(ps) == 1, (start, len(ps))
        rep_run(ps[0], old, new)
    cells = {id(c._tc): c for r in d.tables[0].rows for c in r.cells}.values()
    for old, new in TABLE_A_EDITS:
        ps = [p for c in cells for p in c.paragraphs if old in p.text]
        assert len(ps) == 1, (old, len(ps))
        rep_run(ps[0], old, new)
    tc = d.tables[TABLE_C_INDEX]
    assert tc.rows[0].cells[2].text == "N", tc.rows[0].cells[2].text
    for r in tc.rows[1:]:
        c = r.cells[2]
        assert c.text.isdigit(), c.text
        rep_run(c.paragraphs[0], c.text, f"{int(c.text):,}")                                               # S09
        rec = r.cells[1]
        if rec.text == "All":
            rep_run(rec.paragraphs[0], "All", "All records")                                               # S09
    print("S1 language fixes applied:", len(PAR_EDITS), "captions,", len(TABLE_A_EDITS), "Table A cells,",
          len(tc.rows) - 1, "Table C rows")
    d.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
