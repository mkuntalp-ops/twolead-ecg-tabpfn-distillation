#!/usr/bin/env python3
"""v41 Fig 1: the v40 PLOS figure (make_figures_v22.fig1 rendered as in v40_plos_work/scripts/make_figures_plos.py)
with two box texts updated after the round-2 audit (PAPER-007):
  "Outer test (20%)\\nscored once"  ->  "Outer test (20%)\\nscoring only"
      (the controls added in revision reused the test folds, but test data were never used for fitting or selection)
  "Outer-test predictions pooled per partition, compared pairwise"  ->  "Outer-test predictions per partition, compared pairwise"
      (macro AUROC is now computed within folds; the other metrics on the pooled predictions)
After the fifth AI audit (9 Dec 2026): "(a) Cohorts (one recording per patient)" -> "... per patient ID" and the
class-order line uses commas ("Class counts, in order: NORM, AFIB/AFL, CD, STTC/MI, HYP"). Nothing else changes. With --reproduce the texts are left unchanged and the result must equal base_v40/Fig1.tif
pixel for pixel.

Usage (project root): python revizyon_v22/manuscript/v41_plos_revision/MANUSCRIPT_WORK/scripts_v41/make_fig1_v41.py [--reproduce]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = HERE.parent                                   # MANUSCRIPT_WORK
MAN = WORK.parents[1]                                # revizyon_v22/manuscript
sys.path.insert(0, str(MAN))
import make_figures_v22 as F  # noqa: E402

MIN_PT, DPI, SCALE = 8.0, 300, (1.23, 1.42)          # as in make_figures_plos.py for Fig1
NEW_TEXT = {"Outer test (20%)\nscored once": "Outer test (20%)\nscoring only",
            "Outer-test predictions pooled per partition, compared pairwise":
            "Outer-test predictions per partition, compared pairwise",
            # fifth AI audit (items F01, F02): patient identifiers, and an unambiguous class-order list
            "(a) Cohorts (one recording per patient)": "(a) Cohorts (one recording per patient ID)",
            "Class counts: NORM / AFIB/AFL / CD / STTC/MI / HYP": "Class counts, in order: NORM, AFIB/AFL, CD, STTC/MI, HYP"}
REPRODUCE = "--reproduce" in sys.argv
OUT_PNG = WORK.parent / "INTERNAL_CHECKS" / "figures_v41"
OUT_TIF = OUT_PNG / "Fig1_reproduce.tif" if REPRODUCE else WORK / "v41" / "Fig1.tif"

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42})
_orig = plt.subplots


def _subplots(*a, **k):
    w, h = k.get("figsize", plt.rcParams["figure.figsize"])
    k["figsize"] = (w * SCALE[0], h * SCALE[1])
    return _orig(*a, **k)


def _save(fig, name):
    assert name == "Fig1"
    n_rep = 0
    for t in fig.findobj(Text):
        if not REPRODUCE:
            for line_old, line_new in NEW_TEXT.items():
                if line_old in t.get_text():
                    t.set_text(t.get_text().replace(line_old, line_new)); n_rep += 1
        if t.get_text() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
    assert REPRODUCE or n_rep == len(NEW_TEXT), n_rep
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    png = OUT_PNG / ("Fig1_reproduce.png" if REPRODUCE else "Fig1.png")
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    im = Image.open(png).convert("RGB")
    w_in, h_in = im.width / DPI, im.height / DPI
    assert 2.63 <= w_in <= 7.5 and h_in <= 8.75, (w_in, h_in)
    im.save(OUT_TIF, compression="tiff_lzw", dpi=(DPI, DPI))
    if REPRODUCE:
        a = np.asarray(Image.open(OUT_TIF).convert("RGB"))
        b = np.asarray(Image.open(WORK / "base_v40" / "Fig1.tif").convert("RGB"))
        same = a.shape == b.shape and np.array_equal(a, b)
        print("reproduces base_v40/Fig1.tif pixel for pixel:", same, a.shape, b.shape)
        assert same
    print(f"Fig1.tif {im.width} x {im.height} px ({w_in:.2f} x {h_in:.2f} in) -> {OUT_TIF}")


plt.subplots = _subplots
F.plt.subplots = _subplots
F.save = _save
F.fig1()
