#!/usr/bin/env python3
"""WP5, process 1 (no torch): XGBoost teacher for E1, XGBoost students for E4/E5, simple baselines for E6.

Frozen protocol 02_EK_DENEY_PROTOKOLU.md:
  E1  XGBoost teacher: hard labels, WP3 fixed settings, early stopping on student-val log-loss (<= 2,000 rounds), same
      inner 3-fold grouped OOF splits as the TabPFN teacher; the inner held-out third is not used for early stopping.
  E4  XGBoost H (WP3 settings) and H_w (inverse-frequency sample weights from student training).
  E5  tuned hard-label XGBoost: max_depth {2, 4, 6} x learning_rate {0.05, 0.1, 0.3}, other settings as WP3;
      size-matched XGBoost: depth 3, learning rate 0.3, <= 135 rounds, early stopping as WP3, with H, S(0.15),
      D(0.5, 1) (TabPFN teacher).
  E6  multinomial L2 logistic regression, C in {0.01, 0.1, 1, 10, 100}; random forest, 500 trees, max_features sqrt,
      min_samples_leaf in {1, 5, 20}; hard labels.
Only validation and test probabilities are stored here; all selection is done in wp5_analyze.py on validation data.

Usage (project root): python revizyon_v22/wp5/wp5_xgb.py --cohort ptbxl_quota5000 [--seeds 42]
Writes revizyon_v22/results/wp5_revision/<cohort>/seed<k>_xgb.npz, seed<k>_xgbteacher.npz, run_manifest_xgb.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wp5_common import (FEAT_50, K, WP5_OUT, build_targets, check_protocol, file_sha, folds,  # noqa: E402
                        inverse_frequency_weights, load_cohort, macro_f1, versions)

WP3_PARAMS = dict(objective="multi:softprob", num_class=K, n_estimators=2000, learning_rate=0.05, max_depth=4,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                  early_stopping_rounds=50, n_jobs=8)
GRID = [(md, lr) for md in (2, 4, 6) for lr in (0.05, 0.1, 0.3)]
SIZE_MATCHED = dict(WP3_PARAMS, max_depth=3, learning_rate=0.3, n_estimators=135)
LR_C = [0.01, 0.1, 1.0, 10.0, 100.0]
RF_LEAF = [1, 5, 20]


def fit_xgb(params, X_tr, Q, X_val, y_val, X_eval, random_state, sample_weight=None):
    """Soft targets by K-fold replication (WP3); optional per-example weights multiply the replicated weights."""
    n = len(X_tr)
    Xr = np.repeat(X_tr, K, 0); yr = np.tile(np.arange(K), n); wr = Q.reshape(-1).copy()
    if sample_weight is not None:
        wr *= np.repeat(sample_weight, K)
    keep = wr > 0
    clf = xgb.XGBClassifier(**params, random_state=random_state)
    clf.fit(Xr[keep], yr[keep], sample_weight=wr[keep], eval_set=[(X_val, y_val)], verbose=False)
    return [clf.predict_proba(x) for x in X_eval], int(clf.best_iteration)


def run_seed(cohort, d, seed, out_dir):
    X = d[FEAT_50].to_numpy(np.float64); y = d["y"].to_numpy(np.int64); N = len(d)
    test, val, meta = {}, {}, []
    teacher_store = {}

    def put(arm, fold, te, pv, pt):
        test.setdefault(arm, np.full((N, K), np.nan, np.float32))[te] = pt
        val[f"f{fold}_{arm}"] = pv.astype(np.float32)

    for fold, s_tr, s_val, te, inner, tabpfn_teacher in folds(cohort, d, seed):
        t0 = time.time(); rs = seed * 1000 + fold
        sc = StandardScaler().fit(X[s_tr])
        Xtr, Xval, Xte = sc.transform(X[s_tr]), sc.transform(X[s_val]), sc.transform(X[te])
        ytr, yval = y[s_tr], y[s_val]
        onehot = np.eye(K)[ytr]

        # E1: XGBoost teacher, inner OOF
        xt = np.zeros((len(s_tr), K)); its = []
        for itr, iva in inner:
            (p,), it = fit_xgb(WP3_PARAMS, Xtr[itr], onehot[itr], Xval, yval, [Xtr[iva]], rs)
            xt[iva] = p; its.append(it)
        assert np.allclose(xt.sum(1), 1.0, atol=1e-5), "XGBoost teacher rows do not sum to 1"
        teacher_store[f"f{fold}_xgbteacher_inner_oof"] = xt.astype(np.float32)
        meta.append({"fold": fold, "what": "xgb_teacher", "inner_best_iters": its,
                     "inner_oof_macro_f1_on_student_train": macro_f1(ytr, xt),
                     "tabpfn_inner_oof_macro_f1_on_student_train": macro_f1(ytr, tabpfn_teacher)})

        # E4 / E5: XGBoost students
        w = inverse_frequency_weights(ytr)
        (pv, pt), it = fit_xgb(WP3_PARAMS, Xtr, onehot, Xval, yval, [Xval, Xte], rs)
        put("xgb_H", fold, te, pv, pt); meta.append({"fold": fold, "arm": "xgb_H", "best_iter": it})
        (pv, pt), it = fit_xgb(WP3_PARAMS, Xtr, onehot, Xval, yval, [Xval, Xte], rs, sample_weight=w[ytr])
        put("xgb_Hw", fold, te, pv, pt); meta.append({"fold": fold, "arm": "xgb_Hw", "best_iter": it})
        for md, lr in GRID:
            arm = f"xgbgrid_d{md}_lr{lr:g}"
            (pv, pt), it = fit_xgb(dict(WP3_PARAMS, max_depth=md, learning_rate=lr), Xtr, onehot, Xval, yval,
                                   [Xval, Xte], rs)
            put(arm, fold, te, pv, pt); meta.append({"fold": fold, "arm": arm, "best_iter": it})
        tg = build_targets(ytr, tabpfn_teacher)
        for a in ("H", "S_e0.15", "D_a0.50_T1"):
            arm = f"xgbsmall_{a}"
            (pv, pt), it = fit_xgb(SIZE_MATCHED, Xtr, tg[a], Xval, yval, [Xval, Xte], rs)
            put(arm, fold, te, pv, pt); meta.append({"fold": fold, "arm": arm, "best_iter": it})

        # E6: simple baselines (hard labels)
        for c in LR_C:
            m = LogisticRegression(C=c, max_iter=10000).fit(Xtr, ytr)
            assert np.array_equal(m.classes_, np.arange(K))
            put(f"lr_C{c:g}", fold, te, m.predict_proba(Xval), m.predict_proba(Xte))
        for leaf in RF_LEAF:
            m = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=leaf, n_jobs=8,
                                       random_state=rs).fit(Xtr, ytr)
            put(f"rf_leaf{leaf}", fold, te, m.predict_proba(Xval), m.predict_proba(Xte))
        print(f"[{cohort} seed {seed}] fold {fold}: xgb teacher inner-OOF F1={100 * macro_f1(ytr, xt):.2f} "
              f"(TabPFN {100 * macro_f1(ytr, tabpfn_teacher):.2f}) | test F1 xgb_H={100 * macro_f1(y[te], test['xgb_H'][te]):.2f} "
              f"rf1={100 * macro_f1(y[te], test['rf_leaf1'][te]):.2f} lr1={100 * macro_f1(y[te], test['lr_C1'][te]):.2f} "
              f"| {time.time() - t0:.0f}s", flush=True)
    assert all(np.isfinite(v).all() for v in test.values()), "missing out-of-fold predictions"
    np.savez_compressed(out_dir / f"seed{seed}_xgbteacher.npz", y=y, uid=d["uid"].to_numpy(), **teacher_store)
    np.savez_compressed(out_dir / f"seed{seed}_xgb.npz", y=y, uid=d["uid"].to_numpy(), arms=np.array(sorted(test)),
                        **{f"test_{k}": v for k, v in test.items()}, **{f"val_{k}": v for k, v in val.items()})
    json.dump(meta, open(out_dir / f"seed{seed}_xgb_meta.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    check_protocol()
    d, seeds = load_cohort(a.cohort)
    seeds = a.seeds or seeds
    out_dir = WP5_OUT / a.cohort; out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"cohort": a.cohort, "seeds": seeds, "wp3_params": WP3_PARAMS, "grid": GRID,
               "size_matched": SIZE_MATCHED, "lr_C": LR_C, "rf_leaf": RF_LEAF,
               "versions": versions({"xgboost": xgb.__version__}),
               "script_sha256": {p.name: file_sha(p) for p in Path(__file__).parent.glob("wp5_*.py")}},
              open(out_dir / "run_manifest_xgb.json", "w"), indent=2)
    for s in seeds:
        if (out_dir / f"seed{s}_xgb.npz").exists():
            print(f"seed {s} already done, skipped"); continue
        run_seed(a.cohort, d, s, out_dir)


if __name__ == "__main__":
    main()
