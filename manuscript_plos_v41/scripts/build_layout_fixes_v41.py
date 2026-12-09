#!/usr/bin/env python3
"""v41: layout fixes after the visual check of the Word-rendered PDFs (8 Dec 2026). No text or value changes,
except that one formula is set with real subscript/superscript instead of plain-text "_" and "^".

For every table in each document given:
  - no table row may break across a page (w:cantSplit);
  - the caption paragraph before the table is kept in one piece and with the table, and the paragraphs of the
    repeated header row are kept with the next row, so that a caption or a header row is not left alone at the
    bottom of a page.
Manuscript only (identified by its "Table N." captions):
  - Tables 2 and 3: wider model column, equal cohort columns (model labels such as "T = 1" no longer wrap);
  - Tables 4, 5 and 6: equal cohort columns (the first cohort column of Table 6 was narrower and wrapped into
    three lines).
Manuscript and response letter: "p_adj ∝ p/π^λ" -> p with subscript "adj", π with superscript λ (λ since the fifth AI audit; τ is the calibration temperature).

Idempotent: running it twice gives the same document.
Usage: python build_layout_fixes_v41.py <docx> [<docx> ...]   (edits in place)
"""
from __future__ import annotations

import copy
import sys

import docx
from docx.text.run import Run
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

COHORT_COLS = 5
WIDTHS = {  # caption prefix -> leading column widths (twips); the five cohort columns share the rest of the total
    "Table 2.": [2600],
    "Table 3.": [2600],
    "Table 4.": [2182],
    "Table 5.": [2182],
    "Table 6.": [1100, 2000],
}
FORMULA = "p_adj ∝ p/π^λ"
FORMULA_RUNS = [("p", None), ("adj", "subscript"), (" ∝ p/π", None), ("λ", "superscript")]


def text_of(el) -> str:
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def set_flag(parent, tag: str) -> None:
    if parent.find(qn(tag)) is None:
        parent.append(OxmlElement(tag))


def keep_with_next(p_el, lines: bool = False) -> None:
    ppr = p_el.get_or_add_pPr()
    if ppr.find(qn("w:keepNext")) is None:
        k = OxmlElement("w:keepNext")
        # schema order: pStyle, keepNext, keepLines, ...; insert right after pStyle when present
        style = ppr.find(qn("w:pStyle"))
        if style is not None:
            style.addnext(k)
        else:
            ppr.insert(0, k)
    if lines and ppr.find(qn("w:keepLines")) is None:
        ppr.find(qn("w:keepNext")).addnext(OxmlElement("w:keepLines"))


def row_flags(tbl) -> None:
    for tr in tbl.findall(qn("w:tr")):
        trpr = tr.find(qn("w:trPr"))
        if trpr is None:
            trpr = OxmlElement("w:trPr")
            tr.insert(0, trpr)
        if trpr.find(qn("w:cantSplit")) is None:
            cs = OxmlElement("w:cantSplit")
            cnf = trpr.find(qn("w:cnfStyle"))      # cnfStyle must stay first
            if cnf is not None:
                cnf.addnext(cs)
            else:
                trpr.insert(0, cs)
        if trpr.find(qn("w:tblHeader")) is not None:
            for p in tr.iter(qn("w:p")):
                keep_with_next(p)


def set_widths(tbl, lead: list[int]) -> None:
    grid = tbl.find(qn("w:tblGrid")).findall(qn("w:gridCol"))
    assert len(grid) == len(lead) + COHORT_COLS, (len(grid), lead)
    total = sum(int(g.get(qn("w:w"))) for g in grid)
    rest = total - sum(lead)
    each = [rest // COHORT_COLS] * COHORT_COLS
    each[-1] += rest - sum(each)
    widths = lead + each
    for g, w in zip(grid, widths):
        g.set(qn("w:w"), str(w))
    for tr in tbl.findall(qn("w:tr")):
        j = 0
        for tc in tr.findall(qn("w:tc")):
            tcpr = tc.find(qn("w:tcPr"))
            span_el = tcpr.find(qn("w:gridSpan")) if tcpr is not None else None
            span = int(span_el.get(qn("w:val"))) if span_el is not None else 1
            tcw = tcpr.find(qn("w:tcW"))
            tcw.set(qn("w:w"), str(sum(widths[j:j + span])))
            tcw.set(qn("w:type"), "dxa")
            j += span
        assert j == len(widths)


def fix_formula(d) -> int:
    n = 0
    for p in d.paragraphs:
        for r in p.runs:
            if FORMULA not in r.text:
                continue
            before, after = r.text.split(FORMULA, 1)
            r.text = before
            last = r._r
            for txt, va in FORMULA_RUNS + [(after, None)]:
                new = copy.deepcopy(r._r)
                last.addnext(new)
                last = new
                run = Run(new, p)
                run.text = txt
                run.font.subscript = va == "subscript"
                run.font.superscript = va == "superscript"
                if va is None:
                    run.font.subscript = None
                    run.font.superscript = None
            n += 1
    return n


def main(paths: list[str]) -> None:
    for path in paths:
        d = docx.Document(path)
        body = list(d.element.body)
        n_tab = n_w = 0
        for t in d.tables:
            tbl = t._tbl
            prev = body[body.index(tbl) - 1]
            cap = text_of(prev)
            assert prev.tag == qn("w:p") and cap.startswith("Table "), cap[:40]
            keep_with_next(prev, lines=True)
            row_flags(tbl)
            n_tab += 1
            for key, lead in WIDTHS.items():
                if cap.startswith(key) and path.endswith("Manuscript.docx"):
                    set_widths(tbl, lead)
                    n_w += 1
        n_f = fix_formula(d)
        d.save(path)
        print(f"{path}: {n_tab} tables (rows kept whole, captions/headers kept with next), "
              f"{n_w} tables re-widthed, {n_f} formula(s) formatted")


if __name__ == "__main__":
    main(sys.argv[1:])
