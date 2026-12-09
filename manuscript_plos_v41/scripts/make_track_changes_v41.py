#!/usr/bin/env python3
"""v41: build 'Revised Manuscript with Track Changes' by comparing base_v40/Manuscript.docx with v41/Manuscript.docx
in Microsoft Word (Compare Documents, run through AppleScript; macOS with Word installed).

Settings: result in a new document, text changes only (detect format changes = false), so that the reviewers see the
text revisions without hundreds of "Formatted" balloons from the layout-only changes of stage 7 (row keeping,
column widths). Format-only changes are therefore not marked; the clean v41/Manuscript.docx carries them.

After Word has saved the result, the script
  1. sets the document title in docProps/core.xml to the v41 title (Word keeps the v40 title of the original file);
  2. checks that accepting every revision gives exactly the text of v41/Manuscript.docx and rejecting every revision
     gives exactly the text of base_v40/Manuscript.docx (whitespace-normalised paragraph text);
  3. writes MW/v41/Revised_Manuscript_with_Track_Changes.docx.

Word runs in a sandbox, so the files are staged in its container folder.
Usage: python make_track_changes_v41.py
"""
from __future__ import annotations

import copy
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parent
WORK = HERE.parent                                            # MANUSCRIPT_WORK
ORIG = WORK / "base_v40" / "Manuscript.docx"
REV = WORK / "v41" / "Manuscript.docx"
OUT = WORK / "v41" / "Revised_Manuscript_with_Track_Changes.docx"
STAGE = Path.home() / "Library/Containers/com.microsoft.Word/Data/Documents/v41_track_changes"
AUTHOR = "Mehmet Kuntalp"                                     # as in the manuscript byline

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
DC = "http://purl.org/dc/elements/1.1/"


def q(tag: str) -> str:
    return f"{{{W}}}{tag}"


def word_compare(orig: Path, rev: Path, result: Path) -> None:
    script = f'''
tell application "Microsoft Word"
  set d to open file name "{orig}"
  delay 2
  compare d path "{rev}" author name "{AUTHOR}" target compare target new detect format changes false ignore all comparison warnings true add to recent files false
  delay 5
  set r to active document
  save as r file name "{result}" file format format document
  close r saving no
  close d saving no
end tell
'''
    subprocess.run(["osascript", "-"], input=script, text=True, check=True)
    assert result.exists(), result


def doc_root(path: Path):
    with zipfile.ZipFile(path) as z:
        return etree.fromstring(z.read("word/document.xml"))


def text(root, mode: str | None = None) -> str:
    root = copy.deepcopy(root)
    if mode == "accept":
        for el in list(root.iter(q("del"), q("moveFrom"))):
            el.getparent().remove(el)
    elif mode == "reject":
        for el in list(root.iter(q("ins"), q("moveTo"))):
            el.getparent().remove(el)
        for dt in root.iter(q("delText")):
            dt.tag = q("t")
    paras = ["".join(t.text or "" for t in p.iter(q("t"))) for p in root.iter(q("p"))]
    return re.sub(r"\s+", " ", "\n".join(paras)).strip()


def core_title(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        el = etree.fromstring(z.read("docProps/core.xml")).find(f"{{{DC}}}title")
    return el.text if el is not None else ""


def set_core_title(src: Path, dst: Path, title: str) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                root = etree.fromstring(data)
                el = root.find(f"{{{DC}}}title")
                assert el is not None
                el.text = title
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(item, data)


def main() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    o, r, res = STAGE / "Manuscript_v40.docx", STAGE / "Manuscript_v41.docx", STAGE / "TC_word.docx"
    shutil.copyfile(ORIG, o)
    shutil.copyfile(REV, r)
    if res.exists():
        res.unlink()
    word_compare(o, r, res)

    with tempfile.TemporaryDirectory() as tmp:
        fixed = Path(tmp) / OUT.name
        set_core_title(res, fixed, core_title(REV))
        tc = doc_root(fixed)
        n_ins = len(list(tc.iter(q("ins"))))
        n_del = len(list(tc.iter(q("del"))))
        acc_ok = text(tc, "accept") == text(doc_root(REV))
        rej_ok = text(tc, "reject") == text(doc_root(ORIG))
        print(f"revisions: {n_ins} insertions, {n_del} deletions")
        print("accept all == v41/Manuscript.docx text:", acc_ok)
        print("reject all == base_v40/Manuscript.docx text:", rej_ok)
        assert acc_ok and rej_ok
        assert core_title(fixed) == core_title(REV)
        shutil.copyfile(fixed, OUT)
    print("->", OUT)


if __name__ == "__main__":
    main()
