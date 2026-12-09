# Build order of the v41 revision files (PONE-D-26-55496)

This file documents how the v41 deliverables in `MANUSCRIPT_WORK/v41/` were produced:
- `Manuscript.docx`
- `S1_Appendix.docx`
- `Response_to_Reviewers.docx`
- `Revised_Manuscript_with_Track_Changes.docx`
- `Fig1.tif` to `Fig4.tif`

It was written for re-review finding CODE-008.

Paths are relative to the project root unless stated otherwise. `MW` = `revizyon_v22/manuscript/v41_plos_revision/MANUSCRIPT_WORK`.

Software: the project's Python environment, with:
- Python 3.12.14
- python-docx 1.2.0
- pandas 3.0.6
- NumPy 2.5.3
- matplotlib 3.11.2
- Pillow 12.3.0

The analysis scripts record their own versions in their `run_info.json` files.

## One-step check

```
python MW/scripts_v41/check_build_chain_v41.py
```

This replays stages 4–7 below in a temporary folder, starting from the stored checkpoints. It then checks that `word/document.xml` of each rebuilt document is byte-identical to the file in `MW/v41/`.

Before replaying, it verifies the SHA-256 sums of `MW/base_v40/` and `MW/checkpoints_v41/`.

Options:
- `--install` copies the rebuilt documents to `MW/v41/`. Use it after changing a build script.
- `--write-diff` writes `MW/checkpoints_v41/base_v40_to_v41_start.diff.txt`. This is a paragraph-level text diff of the stage 1 edits.

Last run: 8 Dec 2026, after stage 7 was added. All three documents were identical to `MW/v41/`.

## Important: the manuscript scripts are not idempotent

Every manuscript script patches the `.docx` in place. Each one asserts the exact text it replaces, and some also assert the paragraph indices or the reference count. A second run on the same file therefore stops with an `AssertionError`.

To rebuild:
1. Always start from the checkpoint.
2. Run each script once, in the order given in stage 4.

`build_s1_v41.py` and `build_response_v41.py` are different. They rebuild their output from a fixed starting file each time.

## Stages

### 0. Base

`MW/base_v40/` holds the v40 submission files. They are unchanged; their SHA-256 sums are in `MW/BASE_v40_sha256.txt`.

### 1. Interactive edits (not scripted)

The following edits were made with ad hoc python-docx commands, not with stored scripts. They cannot be replayed from `base_v40`:
- the title and short title (`INTERNAL_CHECKS/07_BASLIK_ONERILERI.md`);
- the Abstract and Introduction;
- the first set of Methods changes (`INTERNAL_CHECKS/08_V41_METIN_DEGISIKLIK_KAYDI.md`).

Their result is stored as two checkpoints:
- `MW/checkpoints_v41/Manuscript_v41_start.docx`
- `MW/checkpoints_v41/S1_Appendix_v41_start.docx`. This is the base S1 with only the new title.

Their SHA-256 sums are in `MW/checkpoints_v41/SHA256SUMS.txt`. The text changes from `base_v40` are listed in `base_v40_to_v41_start.diff.txt`.

Later stages rewrote parts of this text again. For example, the Abstract and Methods were revised in stages 4 and 5.

### 2. Analysis outputs read by the build scripts

The build scripts only read stored outputs. They train no model.

- **WP3, original experiments: `results/wp3/`.** These come from `revizyon_v22/wp3/run_wp3_all.sh` and the `wp3_*.py` scripts.
- **WP5, frozen-protocol controls: `results/wp5_revision/`.** The model runs come from `zsh revizyon_v22/wp5/run_wp5_all.sh A` and `... B`. The following were then run separately, in this order:
  1. `wp5_analyze.py`
  2. `wp5_ravg_ci.py`
  3. `wp5_cost_xgbsmall.py`
  4. `wp5_chapman_dup_sensitivity.py`
- **WP5, post hoc analyses (run after the results had been seen):**
  1. `wp5_temperature_scaling.py`, with protocol `INTERNAL_CHECKS/09_SICAKLIK_OLCEKLEME_PROTOKOLU.md`.
  2. `wp5_withinfold_auroc.py`, with protocol `INTERNAL_CHECKS/10_KAT_ICI_AUROC_PROTOKOLU.md`. Run it after `wp5_temperature_scaling.py`, because it reads `ts_temperatures.csv`.

  The SHA-256 sums of the WP5 outputs are in `results/wp5_revision/SHA256SUMS.txt`.

### 3. Figures

The figure scripts write directly to `MW/v41/`.

- `python MW/scripts_v41/make_figures_v41.py` writes `Fig2.tif`, `Fig3.tif` and `Fig4.tif`. It also writes check copies and `run_info.json` to `INTERNAL_CHECKS/figures_v41/`. `build_table3_figs_v41.py` reads that `run_info.json`, so this script must run before stage 4.
- `python MW/scripts_v41/make_fig1_v41.py` writes `Fig1.tif`. This is the v40 figure with two box texts changed.
- `python MW/scripts_v41/make_fig1_v41.py --reproduce` leaves the texts unchanged. It then checks that the output equals `base_v40/Fig1.tif` pixel for pixel. Verified 8 Dec 2026.

### 4. Manuscript

Copy `Manuscript_v41_start.docx` to a working file. Then run each script once on it, in this order:

| # | Script | Content |
|---|---|---|
| 1 | `build_results_v41.py` (imports `build_text_v41.py`) | Tables 2, 4–7; Results text |
| 2 | `build_table3_figs_v41.py` | Table 3; Fig 2–4 captions |
| 3 | `build_ts_text_v41.py` | temperature scaling text |
| 4 | `build_discussion_v41.py` | Discussion, Limitations, Conclusions |
| 5 | `build_s1_refs_v41.py` | cross-references to S1 Section 9 |
| 6 | `build_minor_text_v41.py` | R1-13, R1-24, R1-27, Zenodo reference |
| 7 | `build_audit_fixes_v41.py` | first AI audit: within-fold AUROC, units, references |
| 8 | `build_audit_fixes2_v41.py` | second AI re-review: three text consistency fixes |
| 9 | `build_audit_fixes3_v41.py` | fourth AI audit: post hoc AUROC labelling, control wording, limitations; abstract kept ≤300 words |
| 10 | `build_language_fixes_v41.py` | fifth AI audit (writing): wording, Table 1 cell, prior-correction symbol λ |

Usage for each script: `python <script> <Manuscript.docx>`.

### 5. S1 Appendix

```
python MW/scripts_v41/build_s1_v41.py <copy of S1_Appendix_v41_start.docx> <Manuscript.docx from stage 4>
python MW/scripts_v41/build_s1_language_fixes_v41.py <the same S1_Appendix.docx>
```

### 6. Response to reviewers

```
python MW/scripts_v41/build_response_v41.py INTERNAL_CHECKS/DECISION_LETTER_PONE-D-26-55496.docx \
    <Manuscript.docx> <S1_Appendix.docx> <Response_to_Reviewers.docx>
```

The script stops if a number in a response does not occur in the manuscript, the S1 Appendix or the letter.

### 7. Layout fixes (all three documents)

```
python MW/scripts_v41/build_layout_fixes_v41.py <Manuscript.docx> <S1_Appendix.docx> <Response_to_Reviewers.docx>
```

This step changes layout only:
- no table row breaks across a page;
- each table caption stays in one piece and on the same page as its table;
- the column widths of manuscript Tables 2–6 are adjusted;
- the formula "p_adj ∝ p/π^τ" is set with real subscript and superscript.

It runs last because stages 5 and 6 read the stage 4 manuscript. Unlike the stage 4 scripts, it can be run twice on the same file with the same result.

It was added after the documents were rendered in Microsoft Word, converted to PDF and inspected page by page (8 Dec 2026). The rendered PDFs are in `INTERNAL_CHECKS/visual_check_v41/`.

### 7b. PLOS formatting (manuscript only)

```
python MW/scripts_v41/build_plos_format_v41.py <Manuscript.docx>
```

Runs after stage 7. Heading styles as in the PLOS body sample (bold 18/16/14 pt, black), affiliation without postal
code, e-mail with initials, tables cited in order, Table 6 directly after its first citation. Not idempotent.

### 8. Manuscript with track changes

```
python MW/scripts_v41/make_track_changes_v41.py
```

This writes `MW/v41/Revised_Manuscript_with_Track_Changes.docx`. It needs macOS with Microsoft Word, because it runs Word's Compare Documents through AppleScript:
- original: `MW/base_v40/Manuscript.docx`;
- revised: `MW/v41/Manuscript.docx`;
- only text changes are marked. Format-only changes, such as the stage 7 row and column settings, are not marked.

Afterwards the script:
1. sets the document title in the file properties to the v41 title;
2. checks that accepting every change gives the text of `v41/Manuscript.docx`;
3. checks that rejecting every change gives the text of `base_v40/Manuscript.docx`.

Run it after any change to `v41/Manuscript.docx`. `check_build_chain_v41.py` does not cover this stage.

## TabPFN checkpoint path

`revizyon_v22/wp3/wp3_teacher_mlp.py` (line 39) sets `TABPFN_CKPT` to a machine-specific absolute path. It was kept unchanged on purpose. The SHA-256 of the script is recorded in the run manifests and the provenance record, and changing the line would break that check.

The checkpoint is needed only to refit the teacher, which `wp3_teacher_mlp.py`, `wp3_cost_nn.py` and `wp3_provenance.py` do.

Every table, figure and document in stages 3–7 is rebuilt from the stored teacher probabilities without the checkpoint.

To refit the teacher on another machine:
1. Obtain the checkpoint from its developers, under their licence.
2. Edit that line.
3. Record the changed script hash.
