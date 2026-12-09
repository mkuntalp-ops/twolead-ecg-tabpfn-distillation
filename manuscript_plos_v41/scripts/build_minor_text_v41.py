#!/usr/bin/env python3
"""v41: small text additions needed for the response to reviewers.
  R1-13  why PTB-XL+ features were not used as predictors (Methods, Signal processing and features)
  R1-24  equal HYP counts in the two eligible cohorts (Table 1 notes; recount in INTERNAL_CHECKS/recount_hyp.py)
  R1-27  hardware dependence of the teacher probabilities and checkpoint licence (Software and reproducibility)
  J3     reference [48] points to the Zenodo record instead of GitHub
Usage: python build_minor_text_v41.py <Manuscript.docx>"""
import sys

import docx

from build_results_v41 import rep

EDITS = [
    ("not validated clinical measurements.",
     "not validated clinical measurements. The PTB-XL+ measurements themselves were not used as predictors because "
     "they exist only for PTB-XL: the comparison required one feature pipeline applied in the same way to both "
     "databases, and using PTB-XL+ features for one database and the present extractor for the other would have "
     "confounded the database with the feature pipeline."),
    ("overlapping cohorts are not independent samples.",
     "overlapping cohorts are not independent samples. The two eligible cohorts contain the same number of HYP "
     "patients (820) by coincidence: an independent recount from the source label files with the mapping rules of "
     "S1 Appendix, Section 2 gave 820 in each, and no cap was applied."),
    ("Raw waveforms and the TabPFN checkpoint are not redistributed.",
     "Raw waveforms and the TabPFN checkpoint, which its developers distribute under their own licence, are not "
     "redistributed. The teacher probabilities were computed on the Apple GPU (Metal Performance Shaders); "
     "regeneration on other hardware was not attempted, so small numerical differences there cannot be excluded."),
    ("Kuntalp M. twolead-ecg-tabpfn-distillation: code, derived features and out-of-fold predictions [software]. "
     "GitHub; 2026 [cited 2026 Nov 3]. Available from: https://github.com/mkuntalp-ops/twolead-ecg-tabpfn-distillation",
     "Kuntalp M. twolead-ecg-tabpfn-distillation: code, derived features and out-of-fold predictions [dataset]. "
     "Zenodo; 2026. doi: 10.5281/zenodo.24928995"),
]


def main(path):
    d = docx.Document(path)
    for old, new in EDITS:
        ps = [p for p in d.paragraphs if old in p.text]
        assert len(ps) == 1, old[:50]
        rep(ps[0], old, new)
    d.save(path)
    print("saved", len(EDITS))


if __name__ == "__main__":
    main(sys.argv[1])
