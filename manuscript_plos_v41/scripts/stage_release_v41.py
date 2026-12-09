#!/usr/bin/env python3
"""v41: stage the code/data release for the revision, locally only.

Makes a fresh local clone of the public repository (twolead-ecg-tabpfn-distillation, at its current v40 commit) in
  revizyon_v22/manuscript/v41_plos_revision/RELEASE_v41/twolead-ecg-tabpfn-distillation/
and copies into it, byte for byte, the files added for the revision. Nothing is committed, pushed or published; the
original repository folder is not touched. Documentation edits (README, CITATION, SHA256SUMS ...) are made afterwards
in the staged clone.

Copied (source -> repository path):
  revizyon_v22/wp5/ (scripts, matlab_crosscheck/)              -> wp5/
  revizyon_v22/results/wp5_revision/ (all files except logs/)  -> results/wp5_revision/
  revizyon_v22/wp3/wp3_chapman_dup_sensitivity.py, wp3_ece_summary.py -> wp3/
  revizyon_v22/results/wp3/{sensitivity_chapman_dup,summary_ece,summary_v41_figs}/ -> results/wp3/...
  MANUSCRIPT_WORK/scripts_v41/*.py, README_BUILD.md             -> manuscript_plos_v41/scripts/
  MANUSCRIPT_WORK/v41/Fig1-4.tif                               -> manuscript_plos_v41/figures/
  INTERNAL_CHECKS/02, 03, 09, 10 protocol and deviation files  -> docs/revision_v41/
Not copied, as in v40: run logs, *_before_* backups, manuscript and letter documents, the decision letter.

Usage (project root): python revizyon_v22/manuscript/v41_plos_revision/MANUSCRIPT_WORK/scripts_v41/stage_release_v41.py
"""
from __future__ import annotations

import filecmp
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent                                   # MANUSCRIPT_WORK
REV = WORK.parent                                    # v41_plos_revision
ROOT = WORK.parents[3]                               # project root
R22 = ROOT / "revizyon_v22"
REPO = ROOT / "twolead-ecg-tabpfn-distillation"
DEST = REV / "RELEASE_v41" / "twolead-ecg-tabpfn-distillation"
SKIP_NAMES = {".DS_Store"}
SKIP_DIRS = {"__pycache__", "logs"}


def copy_tree(src: Path, dst: Path) -> list[Path]:
    out = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_dir() or p.name in SKIP_NAMES or SKIP_DIRS & set(rel.parts) or p.suffix == ".pyc":
            continue
        out.append(copy_file(p, dst / rel))
    return out


def copy_file(src: Path, dst: Path) -> Path:
    assert not dst.exists() or filecmp.cmp(src, dst, shallow=False), f"would overwrite a different file: {dst}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    assert filecmp.cmp(src, dst, shallow=False)
    return dst


def main() -> None:
    assert not DEST.exists(), f"{DEST} exists; remove it first to restage"
    DEST.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-hardlinks", "--quiet", str(REPO), str(DEST)], check=True)
    head = subprocess.run(["git", "-C", str(DEST), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    print("cloned", REPO.name, "at", head)

    files = []
    files += copy_tree(R22 / "wp5", DEST / "wp5")
    files += copy_tree(R22 / "results/wp5_revision", DEST / "results/wp5_revision")
    for n in ("wp3_chapman_dup_sensitivity.py", "wp3_ece_summary.py"):
        files.append(copy_file(R22 / "wp3" / n, DEST / "wp3" / n))
    for d in ("sensitivity_chapman_dup", "summary_ece", "summary_v41_figs"):
        files += copy_tree(R22 / "results/wp3" / d, DEST / "results/wp3" / d)
    for p in sorted(HERE.glob("*.py")) + [HERE / "README_BUILD.md"]:
        files.append(copy_file(p, DEST / "manuscript_plos_v41/scripts" / p.name))
    for k in range(1, 5):
        files.append(copy_file(WORK / "v41" / f"Fig{k}.tif", DEST / f"manuscript_plos_v41/figures/Fig{k}.tif"))
    ic = REV / "INTERNAL_CHECKS"
    for n in ("02_EK_DENEY_PROTOKOLU.md", "02_EK_DENEY_PROTOKOLU.sha256", "03_SAPMALAR.md",
              "09_SICAKLIK_OLCEKLEME_PROTOKOLU.md", "09_SICAKLIK_OLCEKLEME_PROTOKOLU.sha256",
              "10_KAT_ICI_AUROC_PROTOKOLU.md", "10_KAT_ICI_AUROC_PROTOKOLU.md.sha256"):
        files.append(copy_file(ic / n, DEST / "docs/revision_v41" / n))

    size = sum(f.stat().st_size for f in files)
    print(f"copied {len(files)} files, {size / 2**20:.1f} MiB; largest "
          f"{max(f.stat().st_size for f in files) / 2**20:.1f} MiB")
    print(subprocess.run(["git", "-C", str(DEST), "status", "--short"], capture_output=True, text=True,
                         check=True).stdout)


if __name__ == "__main__":
    main()
