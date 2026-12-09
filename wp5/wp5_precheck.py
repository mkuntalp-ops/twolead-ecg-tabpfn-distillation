#!/usr/bin/env python3
"""WP5 protocol section 1: deterministic pre-check.

Re-runs the WP3 MLP for the H arm (acceptance criterion of the frozen protocol: max |diff| <= 1e-5 and identical argmax
against stored seed42_mlp.npz, PTB-XL quota-5000, all five folds) and, for information only, S(0.15) and D(0.5, 1),
whose targets are rebuilt from the float32 teacher probabilities stored by WP3. Also times one arm per fold.

Usage (project root): python revizyon_v22/wp5/wp5_precheck.py
Writes revizyon_v22/results/wp5_revision/precheck.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wp5_common import (FEAT_50, WP3_OUT, WP5_OUT, build_targets, check_protocol, file_sha, folds,  # noqa: E402
                        load_cohort, versions)
from wp5_torch import init_state, train_mlp  # noqa: E402

COHORT, SEED = "ptbxl_quota5000", 42
ARMS_CHECK = ["H", "S_e0.15", "D_a0.50_T1"]


def main():
    check_protocol()
    d, _ = load_cohort(COHORT)
    X = d[FEAT_50].to_numpy(np.float64); y = d["y"].to_numpy(np.int64)
    stored = np.load(WP3_OUT / COHORT / f"seed{SEED}_mlp.npz", allow_pickle=True)
    new = {a: np.full((len(d), 5), np.nan, np.float32) for a in ARMS_CHECK}
    secs = []
    for fold, s_tr, s_val, te, _inner, teacher in folds(COHORT, d, SEED):
        sc = StandardScaler().fit(X[s_tr])
        Xtr, Xval, Xte = sc.transform(X[s_tr]), sc.transform(X[s_val]), sc.transform(X[te])
        tg = build_targets(y[s_tr], teacher)
        st = init_state(SEED * 1000 + fold)
        for a in ARMS_CHECK:
            t0 = time.time()
            _, pt, _ = train_mlp(st, Xtr, tg[a], Xval, y[s_val], Xte, SEED, fold)
            secs.append(time.time() - t0)
            new[a][te] = pt
        print(f"fold {fold} done", flush=True)
    res = {}
    for a in ARMS_CHECK:
        ref = stored[f"mlp_{a}"]
        res[a] = {"max_abs_diff": float(np.abs(new[a] - ref).max()),
                  "argmax_identical": bool((new[a].argmax(1) == ref.argmax(1)).all()),
                  "n_argmax_diff": int((new[a].argmax(1) != ref.argmax(1)).sum())}
    h = res["H"]
    res["acceptance_H"] = bool(h["max_abs_diff"] <= 1e-5 and h["argmax_identical"])
    res["seconds_per_arm_median"] = float(np.median(secs))
    res["torch_threads"] = torch.get_num_threads()
    res["versions"] = versions({"torch": torch.__version__})
    res["script_sha256"] = {p.name: file_sha(p) for p in Path(__file__).parent.glob("wp5_*.py")}
    WP5_OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(WP5_OUT / "precheck.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
