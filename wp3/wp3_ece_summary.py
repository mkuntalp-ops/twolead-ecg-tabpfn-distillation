#!/usr/bin/env python3
"""Summary of the top-label ECE intervals already stored by the frozen WP3 analysis (Reviewer 1, item 22).

Nothing is recomputed or refitted. wp3_analyze.py stored, for every partition, the ECE of each model and of each
contrast with a patient-blocked percentile bootstrap interval (B = 2000, seed 2026 + partition seed), and
wp3_pooled.py stored the post hoc seed-averaged ECE differences (B = 10,000). This script only collects them into the
layout used for Macro F1: mean +- SD over partitions and per-partition interval counts in the five-partition cohorts,
point estimate [interval] in the single-partition cohorts.

Usage (project root): python revizyon_v22/wp3/wp3_ece_summary.py
Outputs (revizyon_v22/results/wp3/summary_ece/): ece_models_summary.csv, ece_contrasts_summary.csv, run_info.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SUM = Path(__file__).resolve().parents[1] / "results" / "wp3" / "summary"
OUT = SUM.parent / "summary_ece"
E = "ECE_top_label_15bin"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarise(df: pd.DataFrame, keys: list[str], col: str) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, sort=False):
        r = dict(zip(keys, k)); n = len(g)
        r.update({"n_partitions": n, "mean": g[col].mean(), "sd": g[col].std(ddof=1) if n > 1 else np.nan,
                  "min": g[col].min(), "max": g[col].max(), "n_pos": int((g[col] > 0).sum()),
                  "n_ci_above0": int((g[f"{col}_lo"] > 0).sum()), "n_ci_below0": int((g[f"{col}_hi"] < 0).sum()),
                  "lo": g[f"{col}_lo"].item() if n == 1 else np.nan, "hi": g[f"{col}_hi"].item() if n == 1 else np.nan})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    met = pd.read_csv(SUM / "wp3_metrics_per_seed.csv")
    con = pd.read_csv(SUM / "wp3_contrasts_per_seed.csv")
    pool = pd.read_csv(SUM / "wp3_contrasts_pooled.csv")
    ms = summarise(met, ["cohort", "learner", "model"], E).drop(columns=["n_pos", "n_ci_above0", "n_ci_below0"])
    ms.to_csv(OUT / "ece_models_summary.csv", index=False)
    cs = summarise(con, ["cohort", "learner", "contrast"], f"d_{E}")
    pl = pool[["cohort", "learner", "contrast", f"d_{E}", f"d_{E}_lo", f"d_{E}_hi", f"p_{E}"]].rename(
        columns={f"d_{E}": "pooled_posthoc_d", f"d_{E}_lo": "pooled_posthoc_lo", f"d_{E}_hi": "pooled_posthoc_hi",
                 f"p_{E}": "pooled_posthoc_p"})
    cs = cs.merge(pl, on=["cohort", "learner", "contrast"], how="left")
    cs.to_csv(OUT / "ece_contrasts_summary.csv", index=False)
    # consistency: the stored seed-averaged point ECE difference equals the mean of the per-partition differences
    chk = float((cs["mean"] - cs["pooled_posthoc_d"]).abs().max())
    json.dump({"note": "summary of stored WP3 outputs; nothing recomputed", "per_partition_mean_vs_pooled_point_max_abs_diff": chk,
               "inputs_sha256": {f.name: sha(f) for f in (SUM / "wp3_metrics_per_seed.csv", SUM / "wp3_contrasts_per_seed.csv",
                                                          SUM / "wp3_contrasts_pooled.csv")},
               "script_sha256": sha(Path(__file__))}, open(OUT / "run_info.json", "w"), indent=2)
    print("mean of per-partition ECE differences vs stored seed-averaged point, max abs diff:", chk)
    pd.set_option("display.width", 250)
    print(cs[cs.contrast.isin(["D_tuned - H", "D_fixed - H", "D_tuned - S_tuned"])].round(2).to_string())


if __name__ == "__main__":
    main()
