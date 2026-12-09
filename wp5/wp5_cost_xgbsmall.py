#!/usr/bin/env python3
"""WP5 E5 size measurement of the size-matched XGBoost students (frozen protocol 02_EK_DENEY_PROTOKOLU.md, E5:
"stored values and serialized size are measured on the reference fold, with the Table 5 method").

Same method as revizyon_v22/wp3/wp3_cost_xgb.py:
1. Tree counts for every cohort/seed/fold from the saved WP5 meta files: trees = (best_iter + 1) * K.
2. Exact size on the reference fold (first partition seed, fold 1) of every cohort: the size-matched students
   (H, S_e0.15, D_a0.50_T1; max_depth 3, learning rate 0.3, at most 135 rounds) are refitted exactly as in
   wp5_xgb.py, truncated to best_iter; split and leaf nodes, stored parameters (split: feature + threshold;
   leaf: value) and saved UBJ/JSON sizes are recorded; CPU latency with one thread for one record (median of 1,000
   calls) and for 1,000 records (median of 20 calls). The refitted test Macro F1 is compared with the stored WP5
   predictions as a reproducibility check.

Usage (project root): python revizyon_v22/wp5/wp5_cost_xgbsmall.py
Writes revizyon_v22/results/wp5_revision/cost/xgbsmall_tree_counts.csv, xgbsmall_reference_models.csv, run_info.json
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wp5_common import COHORTS, FEAT_50, K, WP5_OUT, build_targets, file_sha, folds, load_cohort, versions  # noqa: E402
from wp5_xgb import SIZE_MATCHED  # noqa: E402

OUT = WP5_OUT / "cost"
ARMS = ("H", "S_e0.15", "D_a0.50_T1")
MLP_STORED = 15109  # 50-128-64-5 weights and biases (Table 5)


def latency(fn, x, reps):
    fn(x)  # warm-up
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(x); t.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(t))


def tree_counts() -> pd.DataFrame:
    rows = []
    for c in COHORTS:
        for f in sorted((WP5_OUT / c).glob("seed*_xgb_meta.json")):
            seed = int(f.name[4:6])
            for m in json.load(open(f)):
                if str(m.get("arm", "")).startswith("xgbsmall_"):
                    rows.append({"cohort": c, "seed": seed, "fold": m["fold"], "arm": m["arm"], "best_iter": m["best_iter"],
                                 "n_trees": (m["best_iter"] + 1) * K})
    return pd.DataFrame(rows)


def reference_models() -> pd.DataFrame:
    rows = []
    for c in COHORTS:
        d, seeds = load_cohort(c)
        seed = seeds[0]
        X = d[FEAT_50].to_numpy(np.float64); y = d["y"].to_numpy(np.int64)
        zx = np.load(WP5_OUT / c / f"seed{seed}_xgb.npz", allow_pickle=True)
        fold, s_tr, s_val, te, _, tabpfn_teacher = next(folds(c, d, seed))  # fold 1, checked against WP3 indices
        assert fold == 1
        rs = seed * 1000 + fold  # as wp5_xgb.run_seed
        sc = StandardScaler().fit(X[s_tr])
        Xtr, Xval, Xte = sc.transform(X[s_tr]), sc.transform(X[s_val]), sc.transform(X[te])
        tg = build_targets(y[s_tr], tabpfn_teacher)
        for arm in ARMS:
            n = len(Xtr)
            Xr = np.repeat(Xtr, K, 0); yr = np.tile(np.arange(K), n); wr = tg[arm].reshape(-1).copy(); keep = wr > 0
            clf = xgb.XGBClassifier(**SIZE_MATCHED, random_state=rs)
            clf.fit(Xr[keep], yr[keep], sample_weight=wr[keep], eval_set=[(Xval, y[s_val])], verbose=False)
            best = int(clf.best_iteration)
            pt = clf.predict_proba(Xte)
            f1_refit = 100 * f1_score(y[te], pt.argmax(1), average="macro")
            f1_stored = 100 * f1_score(y[te], zx[f"test_xgbsmall_{arm}"][te].argmax(1), average="macro") \
                if f"test_xgbsmall_{arm}" in zx.files else 100 * f1_score(y[te], zx[f"xgbsmall_{arm}"][te].argmax(1), average="macro")
            booster = clf.get_booster()[: best + 1]
            df = booster.trees_to_dataframe()
            n_leaf = int((df["Feature"] == "Leaf").sum()); n_split = len(df) - n_leaf
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "m.ubj"); booster.save_model(p); size_ubj = os.path.getsize(p)
                p = os.path.join(td, "m.json"); booster.save_model(p); size_json = os.path.getsize(p)
            booster.set_param({"nthread": 1})
            one, batch = np.ascontiguousarray(Xte[:1]), np.ascontiguousarray(Xte[:1000])
            stored = 2 * n_split + n_leaf
            rows.append({"cohort": c, "seed": seed, "fold": fold, "model": f"xgbsmall_{arm}", "best_iter": best,
                         "n_trees": (best + 1) * K, "n_split_nodes": n_split, "n_leaf_nodes": n_leaf,
                         "stored_parameters": stored, "stored_le_mlp": stored <= MLP_STORED,
                         "size_ubj_bytes": size_ubj, "size_json_bytes": size_json,
                         "latency_1_record_ms": latency(booster.inplace_predict, one, 1000),
                         "latency_1000_records_ms": latency(booster.inplace_predict, batch, 20),
                         "test_F1_refit": f1_refit, "test_F1_stored": f1_stored})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tc = tree_counts(); tc.to_csv(OUT / "xgbsmall_tree_counts.csv", index=False)
    print(tc.groupby(["cohort", "arm"]).n_trees.agg(["min", "median", "max"]))
    rm = reference_models(); rm.to_csv(OUT / "xgbsmall_reference_models.csv", index=False)
    json.dump({"versions": versions({"xgboost": xgb.__version__}), "script_sha256": file_sha(Path(__file__)),
               "size_matched_params": SIZE_MATCHED, "mlp_stored_values": MLP_STORED,
               "max_abs_refit_vs_stored_F1": float((rm["test_F1_refit"] - rm["test_F1_stored"]).abs().max())},
              open(OUT / "run_info.json", "w"), indent=2)


if __name__ == "__main__":
    main()
