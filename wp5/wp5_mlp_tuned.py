#!/usr/bin/env python3
"""WP5, process 3 (torch): E3 of the frozen protocol, tuned multi-seed MLP.

Step 1  for each outer fold and init seed r in {0, 1, 2}: 72 hard-label candidates, width {(64, 32), (128, 64),
        (256, 128)} x learning rate {3e-4, 1e-3, 3e-3} x weight decay {0, 1e-4, 1e-3, 1e-2} x dropout {0, 0.2};
        the candidate with the highest student-val Macro F1 is chosen (ties: lower val NLL, then grid order). Targets
        are hard labels only, so the architecture is not chosen in favour of any target family.
Step 2  with the chosen hyperparameters and the same r: S (6), D (12) and EM (12) arms with the TabPFN teacher.
Initial weights: torch seed 1000 * partition seed + fold + 100000 * r (r = 0 is the WP3 seed); minibatch order as WP3
for every r (not varied by the protocol); dropout masks from torch seed = initial-weight seed + 7 (implementation detail,
fixed before running). Selection uses only the student-validation set.

Usage (project root): python revizyon_v22/wp5/wp5_mlp_tuned.py --cohort ptbxl_quota5000 [--seeds 42]
Writes revizyon_v22/results/wp5_revision/<cohort>/seed<k>_mlptuned.npz, seed<k>_mlptuned_grid.csv,
run_manifest_mlptuned.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wp5_common import (ARMS, FEAT_50, K, WP5_OUT, build_targets, check_protocol, file_sha, folds,  # noqa: E402
                        load_cohort, macro_f1, nll, select, versions)
from wp5_torch import init_state, train_mlp  # noqa: E402

WIDTHS = [(64, 32), (128, 64), (256, 128)]
LRS = [3e-4, 1e-3, 3e-3]
WDS = [0.0, 1e-4, 1e-3, 1e-2]
DROPOUTS = [0.0, 0.2]
GRID = [(w, lr, wd, dp) for w in WIDTHS for lr in LRS for wd in WDS for dp in DROPOUTS]
RS = [0, 1, 2]


def cname(c):
    (h1, h2), lr, wd, dp = c
    return f"w{h1}-{h2}_lr{lr:g}_wd{wd:g}_do{dp:g}"


def run_seed(cohort, d, seed, out_dir):
    assert len(GRID) == 72
    X = d[FEAT_50].to_numpy(np.float64); y = d["y"].to_numpy(np.int64); N = len(d)
    test, val, rows = {}, {}, []
    for fold, s_tr, s_val, te, _inner, teacher in folds(cohort, d, seed):
        t0 = time.time()
        sc = StandardScaler().fit(X[s_tr])
        Xtr, Xval, Xte = sc.transform(X[s_tr]), sc.transform(X[s_val]), sc.transform(X[te])
        ytr, yval = y[s_tr], y[s_val]
        tg = build_targets(ytr, teacher)
        for r in RS:
            iseed = seed * 1000 + fold + 100000 * r
            vf, vn, keep = {}, {}, {}
            for c in GRID:
                (h1, h2), lr, wd, dp = c
                st = init_state(iseed, h1, h2, dp)
                pv, pt, ep = train_mlp(st, Xtr, tg["H"], Xval, yval, Xte, seed, fold, h1=h1, h2=h2, dropout=dp,
                                       lr=lr, weight_decay=wd, dropout_seed=iseed + 7)
                n = cname(c); vf[n], vn[n] = macro_f1(yval, pv), nll(yval, pv); keep[n] = (pv, pt)
                rows.append({"cohort": cohort, "seed": seed, "fold": fold, "r": r, "config": n, "best_epoch": ep,
                             "val_macro_f1": vf[n], "val_nll": vn[n]})
            best = select([cname(c) for c in GRID], vf, vn)
            bc = GRID[[cname(c) for c in GRID].index(best)]
            for row in rows[-72:]:
                row["selected"] = row["config"] == best
            (h1, h2), lr, wd, dp = bc
            pv, pt = keep[best]
            test.setdefault(f"tmlp_r{r}_H", np.full((N, K), np.nan, np.float32))[te] = pt
            val[f"f{fold}_tmlp_r{r}_H"] = pv.astype(np.float32)
            st = init_state(iseed, h1, h2, dp)
            for arm in ARMS[1:]:  # S, D, EM
                pv, pt, _ = train_mlp(st, Xtr, tg[arm], Xval, yval, Xte, seed, fold, h1=h1, h2=h2, dropout=dp, lr=lr,
                                      weight_decay=wd, dropout_seed=iseed + 7)
                test.setdefault(f"tmlp_r{r}_{arm}", np.full((N, K), np.nan, np.float32))[te] = pt
                val[f"f{fold}_tmlp_r{r}_{arm}"] = pv.astype(np.float32)
            print(f"[{cohort} seed {seed}] fold {fold} r {r}: selected {best} | test F1 H={100 * macro_f1(y[te], test[f'tmlp_r{r}_H'][te]):.2f} "
                  f"D.5/1={100 * macro_f1(y[te], test[f'tmlp_r{r}_D_a0.50_T1'][te]):.2f} | {time.time() - t0:.0f}s", flush=True)
    assert all(np.isfinite(v).all() for v in test.values()), "missing out-of-fold predictions"
    pd.DataFrame(rows).to_csv(out_dir / f"seed{seed}_mlptuned_grid.csv", index=False)
    np.savez_compressed(out_dir / f"seed{seed}_mlptuned.npz", y=y, uid=d["uid"].to_numpy(), arms=np.array(list(test)),
                        **{f"test_{k}": v for k, v in test.items()}, **{f"val_{k}": v for k, v in val.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    check_protocol()
    d, seeds = load_cohort(a.cohort)
    seeds = a.seeds or seeds
    out_dir = WP5_OUT / a.cohort; out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"cohort": a.cohort, "seeds": seeds, "grid": [cname(c) for c in GRID], "init_seeds_r": RS,
               "torch_threads": torch.get_num_threads(), "versions": versions({"torch": torch.__version__}),
               "script_sha256": {p.name: file_sha(p) for p in Path(__file__).parent.glob("wp5_*.py")}},
              open(out_dir / "run_manifest_mlptuned.json", "w"), indent=2)
    for s in seeds:
        if (out_dir / f"seed{s}_mlptuned.npz").exists():
            print(f"seed {s} already done, skipped"); continue
        run_seed(a.cohort, d, s, out_dir)


if __name__ == "__main__":
    main()
