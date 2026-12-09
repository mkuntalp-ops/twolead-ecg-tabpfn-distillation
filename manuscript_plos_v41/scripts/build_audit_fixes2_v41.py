#!/usr/bin/env python3
"""v41: text corrections after the second AI re-review (round 2, 8 Dec 2026; finding PAPER-009, items 3 and the
Fig 1 caption under PAPER-007). Run after build_audit_fixes_v41.py.

- Partitioning and data roles: the sentence on pooled out-of-fold predictions now names the within-fold exception
  for macro AUROC introduced by build_audit_fixes_v41.py.
- Status of the analyses: the within-fold macro AUROC computation is listed among the additions made in revision.
- Fig 1 caption: matches the revised box text ("Outer test (20%) / scoring only", make_fig1_v41.py).
No number is introduced or changed.

Usage: python build_audit_fixes2_v41.py <Manuscript.docx>   (edits in place; not idempotent: each old text must
occur exactly once)
"""
from __future__ import annotations

import sys

import docx

EDITS = [
    ("All partitions were made at the patient level",
     "Every patient received exactly one outer-test prediction per partition, and metrics were computed on the pooled "
     "out-of-fold predictions of all N patients.",
     "Every patient received exactly one outer-test prediction per partition. Macro AUROC was computed within each "
     "outer fold and averaged over the five folds; the other metrics were computed on the pooled out-of-fold "
     "predictions of all N patients (see Outcomes and statistical analysis)."),
    ("The PTB-XL quota-5000 and eligible-15,160 cohorts had been analysed",
     "The analyses described under Controls added during peer review, the partition audit and the duplicate-recording "
     "sensitivity analysis were added during revision,",
     "The analyses described under Controls added during peer review, the partition audit, the duplicate-recording "
     "sensitivity analysis and the computation of macro AUROC within folds were added during revision,"),
    ("Fig 1. Study design.",
     "outer-test patients are scored once in the main experiment; the controls and analyses added in revision reused "
     "the same test folds.",
     "outer-test patients are used only for scoring (once in the main experiment; the controls and analyses added in "
     "revision reused the same test folds)."),
]


def rep_run(p, old, new):
    assert p.text.count(old) == 1, (old[:60], p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, ("spans runs", old[:60])
    hit[0].text = hit[0].text.replace(old, new)


def main(path):
    d = docx.Document(path)
    for start, old, new in EDITS:
        ps = [p for p in d.paragraphs if p.text.startswith(start)]
        assert len(ps) == 1, (start, len(ps))
        rep_run(ps[0], old, new)
        print("edited:", start[:50])
    d.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
