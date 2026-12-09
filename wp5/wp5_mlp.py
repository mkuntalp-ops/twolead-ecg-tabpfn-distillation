#!/usr/bin/env python3
"""WP5, process 2 (torch): WP3 MLP student (unchanged procedure) on all WP3 arms plus the new arms of E1, E2 and E4.

Frozen protocol 02_EK_DENEY_PROTOKOLU.md:
  WP3 arms (31)  re-run so that validation probabilities are available (the pre-check reproduced WP3 test output
                 bit for bit); the stored WP3 files are not touched.
  E1  Dxgb(alpha, T) and EMxgb(alpha, T): distillation and entropy-matched targets from the XGBoost inner-OOF teacher
      (seed<k>_xgbteacher.npz from wp5_xgb.py).
  E2  Dshuf: TabPFN teacher vectors permuted within class (seed 100000 + 1000 * partition seed + fold);
      Dcmean: class-mean TabPFN teacher vector. Same D formula and (alpha, T) grid.
  E4  Hw: hard labels with inverse-frequency class weights from student training.
Every arm of a fold starts from the WP3 initial weights (seed*1000 + fold) and sees the WP3 minibatch order.

Usage (project root): python revizyon_v22/wp5/wp5_mlp.py --cohort ptbxl_quota5000 [--seeds 42]
Writes revizyon_v22/results/wp5_revision/<cohort>/seed<k>_mlp.npz, seed<k>_mlp_meta.json, run_manifest_mlp.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wp5_common import (ARMS, FEAT_50, K, WP5_OUT, build_targets, check_protocol, class_mean, d_targets,  # noqa: E402
                        entropy, file_sha, folds, inverse_frequency_weights, load_cohort, macro_f1,
                        shuffled_within_class, versions)
from wp5_torch import init_state, train_mlp  # noqa: E402


def run_seed(cohort, d, seed, out_dir):
    X = d[FEAT_50].to_numpy(np.float64); y = d["y"].to_numpy(np.int64); N = len(d)
    xz = np.load(out_dir / f"seed{seed}_xgbteacher.npz", allow_pickle=True)
    assert np.array_equal(xz["y"], y), "XGBoost-teacher file does not match the cohort"
    test, val, meta = {}, {}, []
    for fold, s_tr, s_val, te, _inner, teacher in folds(cohort, d, seed):
        t0 = time.time()
        sc = StandardScaler().fit(X[s_tr])
        Xtr, Xval, Xte = sc.transform(X[s_tr]), sc.transform(X[s_val]), sc.transform(X[te])
        ytr, yval = y[s_tr], y[s_val]
        tg = {f"mlp_{k}": v for k, v in build_targets(ytr, teacher).items()}
        assert set(tg) == {f"mlp_{a}" for a in ARMS}
        tg.update({f"mlp_{k}": v for k, v in
                   d_targets(ytr, xz[f"f{fold}_xgbteacher_inner_oof"].astype(np.float64), "Dxgb", True).items()})
        tg.update({f"mlp_{k}": v for k, v in
                   d_targets(ytr, shuffled_within_class(ytr, teacher, 100000 + 1000 * seed + fold), "Dshuf",
                             False).items()})
        tg.update({f"mlp_{k}": v for k, v in d_targets(ytr, class_mean(ytr, teacher), "Dcmean", False).items()})
        st = init_state(seed * 1000 + fold)
        w = inverse_frequency_weights(ytr)
        jobs = [(arm, q, None) for arm, q in tg.items()] + [("mlp_Hw", np.eye(K)[ytr], w)]
        for arm, q, cw in jobs:
            pv, pt, ep = train_mlp(st, Xtr, q, Xval, yval, Xte, seed, fold, class_weights=cw)
            test.setdefault(arm, np.full((N, K), np.nan, np.float32))[te] = pt
            val[f"f{fold}_{arm}"] = pv.astype(np.float32)
            meta.append({"fold": fold, "arm": arm, "best_epoch": ep, "target_mean_entropy": float(entropy(q).mean()),
                         "target_mean_true_class_prob": float(q[np.arange(len(ytr)), ytr].mean()),
                         "val_macro_f1": macro_f1(yval, pv)})
        print(f"[{cohort} seed {seed}] fold {fold}: {len(jobs)} arms | test F1 H={100 * macro_f1(y[te], test['mlp_H'][te]):.2f} "
              f"D.5/1={100 * macro_f1(y[te], test['mlp_D_a0.50_T1'][te]):.2f} "
              f"Dxgb.5/1={100 * macro_f1(y[te], test['mlp_Dxgb_a0.50_T1'][te]):.2f} "
              f"Dshuf.5/1={100 * macro_f1(y[te], test['mlp_Dshuf_a0.50_T1'][te]):.2f} "
              f"Dcmean.5/1={100 * macro_f1(y[te], test['mlp_Dcmean_a0.50_T1'][te]):.2f} | {time.time() - t0:.0f}s",
              flush=True)
    assert all(np.isfinite(v).all() for v in test.values()), "missing out-of-fold predictions"
    np.savez_compressed(out_dir / f"seed{seed}_mlp.npz", y=y, uid=d["uid"].to_numpy(), arms=np.array(list(test)),
                        **{f"test_{k}": v for k, v in test.items()}, **{f"val_{k}": v for k, v in val.items()})
    json.dump(meta, open(out_dir / f"seed{seed}_mlp_meta.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    check_protocol()
    d, seeds = load_cohort(a.cohort)
    seeds = a.seeds or seeds
    out_dir = WP5_OUT / a.cohort; out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"cohort": a.cohort, "seeds": seeds, "torch_threads": torch.get_num_threads(),
               "versions": versions({"torch": torch.__version__}),
               "script_sha256": {p.name: file_sha(p) for p in Path(__file__).parent.glob("wp5_*.py")}},
              open(out_dir / "run_manifest_mlp.json", "w"), indent=2)
    for s in seeds:
        if (out_dir / f"seed{s}_mlp.npz").exists():
            print(f"seed {s} already done, skipped"); continue
        assert (out_dir / f"seed{s}_xgbteacher.npz").exists(), f"run wp5_xgb.py for seed {s} first"
        run_seed(a.cohort, d, s, out_dir)


if __name__ == "__main__":
    main()
