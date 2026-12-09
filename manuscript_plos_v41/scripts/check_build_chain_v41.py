#!/usr/bin/env python3
"""One-step rebuild check for the v41 manuscript files (re-review finding CODE-008).

Replays the scripted part of the v41 build in a temporary folder and compares the result with the deliverables in
MANUSCRIPT_WORK/v41/ (word/document.xml must be byte-identical). Order and starting points: README_BUILD.md.

  1. checkpoints_v41/Manuscript_v41_start.docx -> build_results_v41.py (calls build_text_v41.py)
     -> build_table3_figs_v41.py -> build_ts_text_v41.py -> build_discussion_v41.py -> build_s1_refs_v41.py
     -> build_minor_text_v41.py -> build_audit_fixes_v41.py -> build_audit_fixes2_v41.py      == v41/Manuscript.docx
  2. checkpoints_v41/S1_Appendix_v41_start.docx -> build_s1_v41.py (with the manuscript of step 1)
                                                                                              == v41/S1_Appendix.docx
  3. build_response_v41.py (decision letter, manuscript and S1 of steps 1-2)            == v41/Response_to_Reviewers.docx
  4. build_layout_fixes_v41.py on all three documents (layout only: rows kept whole, captions kept with their
     tables, column widths of Tables 2-6, one formula with sub/superscript); compared after this step

The manuscript scripts patch the document in place and are not idempotent (each asserts the exact text it
replaces), so they must start from the checkpoint and run once, in this order. Figures are not rebuilt here:
make_figures_v41.py (Figs 2-4) and make_fig1_v41.py (Fig 1) write directly to v41/.

Options:
  --install     copy the rebuilt documents to v41/ instead of only comparing (use after changing a script)
  --write-diff  also write checkpoints_v41/base_v40_to_v41_start.diff.txt, a paragraph-level text diff of the
                interactive edits (title, Abstract, Introduction, Methods) that produced the start checkpoint

Usage: python check_build_chain_v41.py [--install] [--write-diff]
"""
from __future__ import annotations

import difflib
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
CK = WORK / "checkpoints_v41"
V41 = WORK / "v41"
LETTER = WORK.parent / "INTERNAL_CHECKS" / "DECISION_LETTER_PONE-D-26-55496.docx"
MS_CHAIN = ["build_results_v41.py", "build_table3_figs_v41.py", "build_ts_text_v41.py", "build_discussion_v41.py",
            "build_s1_refs_v41.py", "build_minor_text_v41.py", "build_audit_fixes_v41.py", "build_audit_fixes2_v41.py",
            "build_audit_fixes3_v41.py", "build_language_fixes_v41.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_sums(sums: Path, folder: Path) -> None:
    for line in sums.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        h, name = line.split(maxsplit=1)
        assert sha(folder / name.strip()) == h, f"hash mismatch: {folder / name}"


def run(script: str, *args) -> None:
    r = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{script} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def same_xml(a: Path, b: Path) -> bool:
    return zipfile.ZipFile(a).read("word/document.xml") == zipfile.ZipFile(b).read("word/document.xml")


def paragraphs(p: Path) -> list[str]:
    import docx
    d = docx.Document(p)
    out = [x.text for x in d.paragraphs]
    for t in d.tables:
        out += [" | ".join(c.text for c in r.cells) for r in t.rows]
    return out


def main() -> None:
    install, write_diff = "--install" in sys.argv, "--write-diff" in sys.argv
    check_sums(WORK / "BASE_v40_sha256.txt", WORK / "base_v40")
    check_sums(CK / "SHA256SUMS.txt", CK)
    if write_diff:
        diff = difflib.unified_diff(paragraphs(WORK / "base_v40" / "Manuscript.docx"),
                                    paragraphs(CK / "Manuscript_v41_start.docx"),
                                    "base_v40/Manuscript.docx", "checkpoints_v41/Manuscript_v41_start.docx",
                                    lineterm="", n=0)
        (CK / "base_v40_to_v41_start.diff.txt").write_text("\n".join(diff) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ms, s1, resp = tmp / "Manuscript.docx", tmp / "S1_Appendix.docx", tmp / "Response_to_Reviewers.docx"
        shutil.copy(CK / "Manuscript_v41_start.docx", ms)
        for script in MS_CHAIN:
            run(script, ms)
        shutil.copy(CK / "S1_Appendix_v41_start.docx", s1)
        run("build_s1_v41.py", s1, ms)
        run("build_s1_language_fixes_v41.py", s1)
        run("build_response_v41.py", LETTER, ms, s1, resp)
        run("build_layout_fixes_v41.py", ms, s1, resp)
        run("build_plos_format_v41.py", ms)
        ok = True
        for built in (ms, s1, resp):
            target = V41 / built.name
            if install:
                shutil.copy(built, target)
                print(f"installed {target.name}  sha256 {sha(target)[:12]}")
            else:
                same = same_xml(built, target)
                ok &= same
                print(f"{target.name}: document.xml identical to v41/ = {same}")
    if not install and not ok:
        sys.exit("rebuild differs from v41/")


if __name__ == "__main__":
    main()
