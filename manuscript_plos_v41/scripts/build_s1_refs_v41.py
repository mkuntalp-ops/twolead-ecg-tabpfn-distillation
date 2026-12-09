#!/usr/bin/env python3
"""v41: main-text cross-references to the new S1 Appendix Section 9 (Tables U-AA).
Usage: python build_s1_refs_v41.py <Manuscript.docx>"""
import sys

import docx

from build_results_v41 import rep

EDITS = [
    ("exactly one test prediction per patient. It also found",
     "exactly one test prediction per patient (S1 Appendix, Section 9). It also found"),
    ("changed model-level Macro F1 by at most 0.08 points and paired differences by at most 0.07 pp.",
     "changed model-level Macro F1 by at most 0.08 points and paired differences by at most 0.07 pp (Table AA in S1 Appendix)."),
    ("The size-matched XGBoost stores at most 14,850 values (Table 7).",
     "The size-matched XGBoost stores at most 14,850 values (Table 7). Per-partition differences, results for each "
     "initialization seed and all metrics of the added models are in Tables U–W in S1 Appendix."),
    (" In the post hoc temperature-scaling analysis, the fitted temperatures",
     " In the post hoc temperature-scaling analysis (Tables Y and Z in S1 Appendix), the fitted temperatures"),
    ("The size-matched XGBoost stored 4,934–14,170 values, fewer than the MLP in all 15 reference models,",
     "The size-matched XGBoost stored 4,934–14,170 values, fewer than the MLP in all 15 reference models (Table X in S1 Appendix),"),
    ("summary of reporting coverage (Section 8, Table T).",
     "summary of reporting coverage (Section 8, Table T); analyses added during peer review: controls, temperature "
     "scaling, partition audit and duplicate recordings (Section 9, Tables U–AA)."),
]


def main(path):
    d = docx.Document(path)
    for old, new in EDITS:
        p = [q for q in d.paragraphs if old in q.text]
        assert len(p) == 1, old
        rep(p[0], old, new)
    d.save(path)
    print("saved", len(EDITS), "edits")


if __name__ == "__main__":
    main(sys.argv[1])
