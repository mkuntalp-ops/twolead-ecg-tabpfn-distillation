#!/usr/bin/env python3
"""WP5 post hoc sensitivity analysis: Chapman duplicate recordings (not in the frozen protocol; exploratory).

The MATLAB partition audit (wp5/matlab_crosscheck/wp5_partition_audit.m) found 7 pairs of byte-identical Chapman
recordings stored under different record IDs. Because Chapman patient IDs are derived from record IDs, a pair can be
split between training and test. This script rescores the saved WP5 out-of-fold predictions after removing from the
test scoring every record that belongs to such a pair (both members), so that no remaining test record has a copy in
training. Nothing is retrained: model selection and tau selection are exactly those of wp5_analyze.py (validation
data only), so the remaining test predictions are unchanged; only the scored set shrinks.

Duplicates are detected here independently of MATLAB: exact equality of the 50 features (FEAT_50) within the cohort.

Usage (project root): python revizyon_v22/wp5/wp5_chapman_dup_sensitivity.py
Outputs (revizyon_v22/results/wp5_revision/sensitivity_chapman_dup/): dup_pairs.csv, models_per_seed.csv,
contrasts_per_seed.csv, contrasts_summary.csv, run_info.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wp5_analyze as A  # noqa: E402  (frozen analysis; only its helpers are used)
from wp5_common import FEAT_50, K, WP3_OUT, WP5_OUT, file_sha, load_cohort, versions  # noqa: E402

OUT = WP5_OUT / "sensitivity_chapman_dup"
COHORTS = ["chapman_quota5000", "chapman_natural"]


def duplicate_mask(d: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """True for every record whose 50-feature vector occurs more than once in the cohort."""
    key = pd.util.hash_pandas_object(d[FEAT_50], index=False).to_numpy()
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    dup = cnt[inv] > 1
    # confirm exact equality inside each hash group (hash collisions would otherwise merge distinct rows)
    for h in np.unique(key[dup]):
        rows = d.loc[key == h, FEAT_50].to_numpy()
        assert (rows == rows[0]).all(), "hash collision between distinct feature vectors"
    pairs = d.loc[dup, ["uid", "patient_id", "y"]].assign(feature_hash=key[dup]).sort_values(["feature_hash", "uid"])
    return dup, pairs


def build_models(cohort: str, seed: int):
    """Same model assembly as wp5_analyze.analyse (validation-only selection)."""
    cdir = WP5_OUT / cohort
    w3 = np.load(WP3_OUT / cohort / f"seed{seed}_mlp.npz", allow_pickle=True)
    tz = np.load(WP3_OUT / cohort / f"seed{seed}_teacher.npz", allow_pickle=True)
    y, fold_of = w3["y"].astype(int), w3["fold"].astype(int)
    yv = {f: y[tz[f"f{f}_s_val"]] for f in range(1, 6)}
    prior = {f: np.bincount(y[tz[f"f{f}_s_tr"]], minlength=K) / len(tz[f"f{f}_s_tr"]) for f in range(1, 6)}
    models = {"teacher": {"TabPFN_ref": w3["teacher_tabpfn"].astype(np.float64)}}
    zm, tm, vm = A.load(cdir / f"seed{seed}_mlp.npz")
    assert np.array_equal(zm["y"], w3["y"])
    mlp = {"H": tm["mlp_H"], "Hw": tm["mlp_Hw"], "D_fixed": tm["mlp_D_a0.50_T1"], "S_fixed": tm["mlp_S_e0.15"]}
    chosen = {}
    for fam, cands in A.MLP_FAMILIES.items():
        mlp[f"{fam}_tuned"], chosen[fam] = A.assemble(fold_of, vm, tm, cands, yv)
    mlp["H_prior"], _ = A.with_prior(fold_of, {f: vm[(f, "mlp_H")] for f in range(1, 6)}, tm["mlp_H"], yv, prior)
    mlp["Hw_prior"], _ = A.with_prior(fold_of, {f: vm[(f, "mlp_Hw")] for f in range(1, 6)}, tm["mlp_Hw"], yv, prior)
    mlp["D_tuned_prior"], _ = A.with_prior(fold_of, {f: vm[(f, chosen["D"][f])] for f in range(1, 6)}, mlp["D_tuned"], yv, prior)
    models["mlp"] = mlp
    zx, tx, vx = A.load(cdir / f"seed{seed}_xgb.npz")
    xg = {"xgb_H": tx["xgb_H"], "xgb_Hw": tx["xgb_Hw"]}
    xg["xgb_H_prior"], _ = A.with_prior(fold_of, {f: vx[(f, "xgb_H")] for f in range(1, 6)}, tx["xgb_H"], yv, prior)
    arms = list(zx["arms"])
    for fam, pre in (("xgb_tuned", "xgbgrid_"), ("lr_tuned", "lr_C"), ("rf_tuned", "rf_leaf")):
        xg[fam], _ = A.assemble(fold_of, vx, tx, [a for a in arms if a.startswith(pre)], yv)
    for a in ("H", "S_e0.15", "D_a0.50_T1"):
        xg[f"xgbsmall_{a}"] = tx[f"xgbsmall_{a}"]
    models["baselines"] = xg
    zt, tt, vt = A.load(cdir / f"seed{seed}_mlptuned.npz")
    for r in range(3):
        g = {"H": tt[f"tmlp_r{r}_H"]}
        for fam, cands in (("S", [f"tmlp_r{r}_S_e{e:.2f}" for e in A.EPS]), ("D", [f"tmlp_r{r}_D_{x}" for x in A.DGRID]),
                           ("EM", [f"tmlp_r{r}_EM_{x}" for x in A.DGRID])):
            g[f"{fam}_tuned"], _ = A.assemble(fold_of, vt, tt, cands, yv)
        models[f"tmlp_r{r}"] = g
    return y, w3["group"].astype(str), w3["uid"].astype(str), models


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows_m, rows_c, pairs_all = [], [], []
    for cohort in COHORTS:
        d, seeds = load_cohort(cohort)
        dup, pairs = duplicate_mask(d)
        pairs_all.append(pairs.assign(cohort=cohort))
        dup_uid = set(d.loc[dup, "uid"])
        print(f"{cohort}: {dup.sum()} records in {pairs['feature_hash'].nunique()} duplicate groups")
        for seed in seeds:
            y, group, uid, models = build_models(cohort, seed)
            assert np.array_equal(uid, d["uid"].to_numpy()), "record order differs from load_cohort"
            keep = ~np.isin(uid, list(dup_uid))
            for scope, m in (("all", np.ones_like(keep)), ("excl_dup", keep)):
                yy = y[m]
                preds = {(lg, n): p[m].argmax(1) for lg, mp in models.items() for n, p in mp.items()}
                for (lg, n), pr in preds.items():
                    mt = A.wp4.metrics(yy, models[lg][n][m])
                    rows_m.append({"cohort": cohort, "seed": seed, "scope": scope, "n_test": int(m.sum()), "learner": lg,
                                   "model": n, "macro_F1": mt["macro_F1"], **{k: mt[k] for k in A.SECONDARY}})
                idx = A.boot_indices(group[m], A.BOOT_SEED + seed)
                for lg, a, b in A.CONTRASTS:
                    pa, pb = preds[(lg, a)], preds[(lg, b)]
                    dd = A.macro_f1_counts(yy, pa) - A.macro_f1_counts(yy, pb)
                    bs = np.array([A.macro_f1_counts(yy[i], pa[i]) - A.macro_f1_counts(yy[i], pb[i]) for i in idx])
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    rows_c.append({"cohort": cohort, "seed": seed, "scope": scope, "n_test": int(m.sum()), "learner": lg,
                                   "contrast": f"{a} - {b}", "d_macro_F1": dd, "lo": lo, "hi": hi})
            print(f"{cohort} seed {seed}: done", flush=True)
    M, C = pd.DataFrame(rows_m), pd.DataFrame(rows_c)
    M.to_csv(OUT / "models_per_seed.csv", index=False); C.to_csv(OUT / "contrasts_per_seed.csv", index=False)
    pd.concat(pairs_all).to_csv(OUT / "dup_pairs.csv", index=False)
    summ = []
    for (c, sc, lg, k), g in C.groupby(["cohort", "scope", "learner", "contrast"], sort=False):
        summ.append({"cohort": c, "scope": sc, "learner": lg, "contrast": k, "n_partitions": len(g),
                     "mean": g["d_macro_F1"].mean(), "n_pos": int((g["d_macro_F1"] > 0).sum()),
                     "n_ci_above0": int((g["lo"] > 0).sum()), "n_ci_below0": int((g["hi"] < 0).sum())})
    S = pd.DataFrame(summ); S.to_csv(OUT / "contrasts_summary.csv", index=False)
    # self-check: the "all" scope must reproduce the frozen WP5 outputs exactly
    ref = pd.read_csv(WP5_OUT / "summary/wp5_contrasts_per_seed.csv")
    a = C.query("scope == 'all'").set_index(["cohort", "seed", "learner", "contrast"])
    b = ref.set_index(["cohort", "seed", "learner", "contrast"]).loc[a.index]
    chk = {k: float((a[k] - b[k]).abs().max()) for k in ("d_macro_F1", "lo", "hi")}
    json.dump({"note": "post hoc sensitivity analysis, not in the frozen protocol", "reproduces_wp5_all_scope_max_abs_diff": chk,
               "versions": versions(), "script_sha256": file_sha(Path(__file__)),
               "wp5_analyze_sha256": file_sha(Path(A.__file__))}, open(OUT / "run_info.json", "w"), indent=2)
    print("reproduces WP5 (all scope):", chk)


if __name__ == "__main__":
    main()
