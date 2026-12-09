#!/usr/bin/env python3
"""WP5 E3: intervals for the r-averaged tuned-MLP contrasts (closes deviation S1 in 03_SAPMALAR.md).

The protocol asks for the tuned-MLP contrasts "per r and r-averaged". Per-r contrasts with intervals are in
wp5_analyze.py; this script adds the interval of the r-averaged contrast. For each partition the r-averaged Macro F1
difference is (1/3) sum_r [F1(D_tuned_r) - F1(X_r)], X in {S_tuned, EM_tuned, H}; its patient-blocked percentile
interval uses the same B = 2000 index vectors as wp5_analyze.py (seed 2026 + partition seed), applying each index
vector to all three r. Model assembly and validation-only selection are those of wp5_analyze.py (reused through
wp5_chapman_dup_sensitivity.build_models). Nothing is refitted.

Usage (project root): python revizyon_v22/wp5/wp5_ravg_ci.py
Outputs (revizyon_v22/results/wp5_revision/summary_ravg/): ravg_contrasts_per_seed.csv, ravg_contrasts_summary.csv,
run_info.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wp5_analyze as A  # noqa: E402
import wp5_chapman_dup_sensitivity as SX  # noqa: E402
from wp5_common import COHORTS, WP5_OUT, file_sha, load_cohort, versions  # noqa: E402

OUT = WP5_OUT / "summary_ravg"
PAIRS = [("D_tuned", "S_tuned"), ("D_tuned", "EM_tuned"), ("D_tuned", "H")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in COHORTS:
        _, seeds = load_cohort(cohort)
        for seed in seeds:
            if not (WP5_OUT / cohort / f"seed{seed}_mlptuned.npz").exists():
                continue
            y, group, _, models = SX.build_models(cohort, seed)
            idx = A.boot_indices(group, A.BOOT_SEED + seed)
            pred = {r: {n: p.argmax(1) for n, p in models[f"tmlp_r{r}"].items()} for r in range(3)}
            for a, b in PAIRS:
                per_r = [A.macro_f1_counts(y, pred[r][a]) - A.macro_f1_counts(y, pred[r][b]) for r in range(3)]
                bs = np.array([np.mean([A.macro_f1_counts(y[i], pred[r][a][i]) - A.macro_f1_counts(y[i], pred[r][b][i])
                                        for r in range(3)]) for i in idx])
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append({"cohort": cohort, "seed": seed, "contrast": f"{a} - {b}", "d_r0": per_r[0], "d_r1": per_r[1],
                             "d_r2": per_r[2], "d_ravg": float(np.mean(per_r)), "lo": lo, "hi": hi})
            print(f"{cohort} seed {seed}: done", flush=True)
    C = pd.DataFrame(rows); C.to_csv(OUT / "ravg_contrasts_per_seed.csv", index=False)
    summ = []
    for (c, k), g in C.groupby(["cohort", "contrast"], sort=False):
        r = {"cohort": c, "contrast": k, "n_partitions": len(g), "mean": g["d_ravg"].mean(),
             "sd": g["d_ravg"].std(ddof=1) if len(g) > 1 else np.nan, "n_pos": int((g["d_ravg"] > 0).sum()),
             "n_ci_above0": int((g["lo"] > 0).sum()), "n_ci_below0": int((g["hi"] < 0).sum())}
        if len(g) == 1:
            r["lo"], r["hi"] = g["lo"].item(), g["hi"].item()
        summ.append(r)
    S = pd.DataFrame(summ); S.to_csv(OUT / "ravg_contrasts_summary.csv", index=False)
    # check: per-r differences equal the stored per-r contrasts of wp5_analyze.py
    ref = pd.read_csv(WP5_OUT / "summary/wp5_contrasts_per_seed.csv")
    diff = 0.0
    for r in range(3):
        a = C.set_index(["cohort", "seed", "contrast"])[f"d_r{r}"]
        b = ref[ref["learner"] == f"tmlp_r{r}"].set_index(["cohort", "seed", "contrast"])["d_macro_F1"].loc[a.index]
        diff = max(diff, float((a - b).abs().max()))
    json.dump({"per_r_vs_wp5_contrasts_max_abs_diff": diff, "bootstrap": "B = 2000, seed 2026 + partition seed (WP3 index vectors)",
               "versions": versions(), "script_sha256": file_sha(Path(__file__))}, open(OUT / "run_info.json", "w"), indent=2)
    print("per-r reproduction max diff:", diff)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
