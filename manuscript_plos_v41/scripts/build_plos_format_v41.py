#!/usr/bin/env python3
"""v41: PLOS ONE formatting-sample corrections (9 Dec 2026; checked by the author and Claude against the two PLOS
formatting samples named in Journal requirement 1; record in INTERNAL_CHECKS/14_PLOS_BICIM_KONTROLU.md).
Run last, after build_layout_fixes_v41.py.

1. Heading styles as in the body sample: level 1 bold 18 pt, level 2 bold 16 pt, level 3 bold 14 pt; black text
   (the inherited theme colour is removed).
2. Affiliation without campus, district and postal code ("Do not include ZIP or Postal Codes, street addresses").
3. Corresponding-author e-mail followed by the author's initials in parentheses, as in the title-page sample.
4. Tables cited in order: the Methods (statistical analysis; use of AI tools) no longer cite Tables 4 and 5 by
   number before Table 2.
5. Table 6 (caption, table and notes) placed directly after the paragraph that first cites it; its notes no longer
   cite Table 7 before that table's own first citation.
Wording only; no number in the results changes.

Usage: python build_plos_format_v41.py <Manuscript.docx>   (edits in place; not idempotent)
"""
from __future__ import annotations

import sys

import docx
from docx.oxml.ns import qn
from docx.shared import Pt

HEADINGS = {"Heading 1": 18, "Heading 2": 16, "Heading 3": 14}
TEXT_EDITS = [  # (paragraph start, old, new)
    ("1 Department of Electrical and Electronics Engineering",
     ", Tınaztepe Campus, Buca, 35160 İzmir, Turkey", ", İzmir, Turkey"),
    ("E-mail: ", "E-mail: mehmet.kuntalp@deu.edu.tr", "E-mail: mehmet.kuntalp@deu.edu.tr (MK)"),
    ("where S is the number of partitions",
     "it is labelled as such in Tables 4 and 5, next to the planned summaries.",
     "it is labelled as such in the tables of paired differences, next to the planned summaries."),
    ("Because the same AI tool wrote",
     "compared its output with Table 4;", "compared its output with the reported MLP paired differences;"),
    ("Notes. Panel (a) is formatted as the planned summaries",
     "The size-matched XGBoost stores at most 14,850 values (Table 7).",
     "The size-matched XGBoost stores at most 14,850 values (see Model size and inference cost)."),
]
TABLE6_CAPTION = "Table 6. Controls added during peer review"
TABLE6_FIRST_CITE = "The analyses in this section were added in revision"


def rep_run(p, old, new):
    assert p.text.count(old) == 1, (old[:60], p.text[:80])
    hit = [r for r in p.runs if old in r.text]
    assert len(hit) == 1, ("spans runs", old[:60])
    hit[0].text = hit[0].text.replace(old, new)


def one(d, start):
    ps = [p for p in d.paragraphs if p.text.startswith(start)]
    assert len(ps) == 1, (start, len(ps))
    return ps[0]


def main(path):
    d = docx.Document(path)
    for name, size in HEADINGS.items():
        st = d.styles[name]
        st.font.size, st.font.bold = Pt(size), True
        rpr = st.element.get_or_add_rPr()
        for c in rpr.findall(qn("w:color")):
            rpr.remove(c)
        st.font.color.rgb = docx.shared.RGBColor(0, 0, 0)
    for start, old, new in TEXT_EDITS:
        rep_run(one(d, start), old, new)
    cite = one(d, TABLE6_FIRST_CITE)
    assert "Table 6" in cite.text
    cap = one(d, TABLE6_CAPTION)._p
    tbl, notes = cap.getnext(), cap.getnext().getnext()
    assert tbl.tag == qn("w:tbl"), tbl.tag
    assert "".join(t.text or "" for t in notes.iter(qn("w:t"))).startswith("Notes. Panel (a)")
    anchor = cite._p
    for el in (cap, tbl, notes):        # addnext moves the element
        anchor.addnext(el)
        anchor = el
    print("PLOS formatting applied: heading styles, affiliation, e-mail, Methods table citation, Table 6 position")
    d.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
