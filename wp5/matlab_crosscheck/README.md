# WP5 MATLAB cross-check

A second-software recomputation of the WP5 results from the saved out-of-fold predictions. It is a cross-check of
the Python analysis (`../wp5_analyze.py`), not an independent review: the models, partitions and predictions all come
from the same Python pipeline.

## What it recomputes (without calling the Python code)
- Macro F1, macro AUROC, NLL, Brier and top-label ECE (15 bins), using the WP4 definitions.
- Per-fold validation selection of each tuned family: highest validation Macro F1, ties broken by validation NLL, then
  by grid order. Also prior adjustment with tau selection.
- Paired Macro F1 contrasts and per-cohort summaries (mean, SD with N-1, n_pos, n_ci_above0, n_ci_below0).
- A patient-blocked percentile bootstrap (B = 2000), drawn with MATLAB's own RNG. Its intervals therefore differ from
  the numpy ones by Monte Carlo error only. In these data every group ID is a single record.

## How to run
From the project root:

```bash
WP5_NPY_DIR=/path/to/workdir bash revizyon_v22/wp5/matlab_crosscheck/prep_npy.sh
```

`prep_npy.sh` only converts formats: it unzips the `.npz` files to `.npy` and writes the pickled `group` and `uid`
arrays as text. It needs `unzip` and a Python with numpy; set `PYTHON=/path/to/python` to choose one. Then, in MATLAB:

```matlab
setenv('WP5_NPY_DIR', '/path/to/workdir'); run('revizyon_v22/wp5/matlab_crosscheck/wp5_xcheck.m')
```

The script needs base MATLAB only (no toolbox) and runs in about 1 minute.

Sensitivity mode: with `setenv('WP5_EXCL_DUP','1')` the same script handles only the two Chapman cohorts, removes
both members of every within-cohort duplicate recording (exact 50-feature match) from test scoring, and compares with
`results/wp5_revision/sensitivity_chapman_dup/` (from `../wp5_chapman_dup_sensitivity.py`, scope `excl_dup`). Its
outputs carry the prefix `dup_`. Reset with `setenv('WP5_EXCL_DUP','')`.

In normal mode the script also recomputes the E3 r-averaged tuned-MLP contrasts (D_tuned vs S_tuned, EM_tuned, H;
mean over the three initialization seeds r, each bootstrap index vector applied to all three r) and compares them with
`results/wp5_revision/summary_ravg/ravg_contrasts_per_seed.csv` (from `../wp5_ravg_ci.py`). MATLAB's values go to
`m_ravg.csv`.

## Partition and leakage audit (`wp5_partition_audit.m`)
Uses the same prepared directory (`setenv` as above, then `run('revizyon_v22/wp5/matlab_crosscheck/wp5_partition_audit.m')`).
It reads only the stored indices, labels and identifiers and the feature CSVs in `revizyon_v22/data_v2/`; it does not
re-run the Python partition generator. Per cohort, seed and outer fold it checks: identifiers and labels across all
stored files and against the CSV; the record set against the cohort definition; disjoint and complete
train/val/test indices; every record tested exactly once; patient overlap (CSV `patient_id`); exact duplicate
50-feature vectors shared between train+val and test; class proportions; and row counts of the stored teacher and
validation arrays. Outputs: `wp5_partition_audit.csv`, `wp5_partition_audit_summary.csv`,
`partition_audit_run_info.json`.

Limitation: in the Chapman cohorts `patient_id` is derived from the record ID (one record per "patient" by
construction), so the patient-overlap check cannot detect the same patient recorded twice there; the duplicate-feature
check is the only safeguard.

## WP3 Chapman duplicate sensitivity (`wp3_dup_xcheck.m`)
Cross-checks `../../wp3/wp3_chapman_dup_sensitivity.py` for the two Chapman cohorts, in both scopes (`all`,
`excl_dup`): selection from the stored WP3 validation CSVs, per-seed contrasts (bootstrap B = 2000) and seed-averaged
contrasts (B = 10,000, two-sided tail estimate, Holm over the two primary contrasts). Uses the same prepared directory
(`prep_npy.sh` also unzips the WP3 `seed*_xgb.npz` files). Outputs carry the prefix `wp3dup_`.

## Outputs
All outputs go to `revizyon_v22/results/wp5_revision/matlab_crosscheck/`. The Python outputs are only read.

| File | Content |
|---|---|
| `wp5_matlab_crosscheck.csv` | One row per check: counts matched, max/median absolute difference, number of identical decisions |
| `run_info.json` | MATLAB version, time, SHA-256 of both scripts and of the Python summary CSVs that were compared |
| `m_models.csv`, `m_contrasts.csv`, `m_summary.csv`, `m_teacher.csv`, `m_selected.csv`, `m_ravg.csv` | MATLAB's own recomputed values |

Any number quoted from this cross-check (for example in a manuscript or response letter) should be read from
`wp5_matlab_crosscheck.csv`, together with the `run_info.json` of the same run.

## WP3 ECE intervals (`wp3_ece_xcheck.m`)
Cross-checks the top-label ECE values and intervals stored by the frozen WP3 analysis
(`results/wp3/summary/wp3_metrics_per_seed.csv`, `wp3_contrasts_per_seed.csv`; summarised for Reviewer 1, item 22,
by `../../wp3/wp3_ece_summary.py` into `results/wp3/summary_ece/`). For all five cohorts it repeats the WP3
nested selection from the stored validation CSVs and recomputes each model's ECE and the ECE difference of the seven
WP3 contrasts, with per-partition patient-blocked bootstrap intervals (B = 2000, MATLAB RNG). Uses the same prepared
directory. Outputs carry the prefix `wp3ece_`.
