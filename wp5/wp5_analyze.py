#!/usr/bin/env python3
"""WP5 analysis (frozen protocol 02_EK_DENEY_PROTOKOLU.md, sections 2-3).

Selection: within every outer fold, each family's configuration with the highest student-val Macro F1 is chosen
(ties: lower val NLL, then grid order), exactly as in WP3; prior-adjustment strengths tau are chosen the same way on
the validation probabilities of the already chosen model. Test data are used only to score the assembled out-of-fold
predictions.

Statistics as WP3: per-partition paired differences with patient-blocked percentile bootstrap intervals, B = 2,000,
with the WP3 index vectors (seed 2026 + partition seed). Only Macro F1 (the primary metric) is bootstrapped; it is
computed from confusion counts and checked against sklearn and against the WP3 contrasts that WP5 reproduces.
Secondary metrics (WP4 definitions) are reported as point estimates.

Usage (project root): python revizyon_v22/wp5/wp5_analyze.py
Outputs (revizyon_v22/results/wp5_revision/summary/): wp5_models_per_seed.csv, wp5_contrasts_per_seed.csv,
wp5_contrasts_summary.csv, wp5_selected.csv, wp5_teacher_inner_oof.csv, wp5_checks.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wp5_common import (ALPHAS, COHORTS, K, ROOT, TEMPS, WP3_OUT, WP5_OUT, check_protocol, file_sha,  # noqa: E402
                        nll, prior_adjust, select, select_tau)

_s = importlib.util.spec_from_file_location("wp4", ROOT / "revizyon_v22/analysis/wp4_calibration_discrimination_subgroups.py")
wp4 = importlib.util.module_from_spec(_s); _s.loader.exec_module(wp4)
B, BOOT_SEED = 2000, 2026
OUT = WP5_OUT / "summary"
SECONDARY = ["macro_AUROC", "NLL", "Brier", "ECE_top_label_15bin"]
EPS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
DGRID = [f"a{a:.2f}_T{t:g}" for a in ALPHAS for t in TEMPS]
MLP_FAMILIES = {"S": [f"mlp_S_e{e:.2f}" for e in EPS], **{fam: [f"mlp_{fam}_{g}" for g in DGRID]
                for fam in ("D", "EM", "Dxgb", "EMxgb", "Dshuf", "Dcmean")}}
CONTRASTS = [  # (learner group, a, b); the first three reproduce WP3 and serve as a check
    ("mlp", "D_tuned", "S_tuned"), ("mlp", "D_tuned", "EM_tuned"), ("mlp", "D_tuned", "H"),
    ("mlp", "Dxgb_tuned", "S_tuned"), ("mlp", "Dxgb_tuned", "EMxgb_tuned"), ("mlp", "D_tuned", "Dxgb_tuned"),
    ("mlp", "D_tuned", "Dshuf_tuned"), ("mlp", "D_tuned", "Dcmean_tuned"),
    ("mlp", "D_tuned", "H_prior"), ("mlp", "D_tuned", "Hw"), ("mlp", "D_tuned_prior", "H_prior"),
] + [(f"tmlp_r{r}", a, b) for r in range(3) for a, b in
     (("D_tuned", "S_tuned"), ("D_tuned", "EM_tuned"), ("D_tuned", "H"))]


def boot_indices(group, seed):  # identical to wp3_analyze.boot_indices
    uniq, inv = np.unique(group, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(B)]


def macro_f1_counts(y, pred):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return 100 * float(np.mean(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)))


def assemble(fold_of, folds_val, test, cands, yv_by_fold):
    """Tuned OOF prediction for a family: per fold, the validation-selected arm's test predictions."""
    p = np.full_like(test[cands[0]], np.nan, dtype=np.float64); chosen = {}
    for f in range(1, 6):
        vf = {a: macro_f1_counts(yv_by_fold[f], folds_val[(f, a)].argmax(1)) for a in cands}
        vn = {a: nll(yv_by_fold[f], folds_val[(f, a)].astype(np.float64)) for a in cands}
        best = select(cands, vf, vn); chosen[f] = best
        p[fold_of == f] = test[best][fold_of == f]
    return p, chosen


def with_prior(fold_of, val_p_by_fold, test_p, yv_by_fold, prior_by_fold):
    p = np.full_like(test_p, np.nan, dtype=np.float64); taus = {}
    for f in range(1, 6):
        t = select_tau(yv_by_fold[f], val_p_by_fold[f].astype(np.float64), prior_by_fold[f]); taus[f] = t
        p[fold_of == f] = prior_adjust(test_p[fold_of == f], prior_by_fold[f], t)
    return p, taus


def load(path):
    z = np.load(path, allow_pickle=True)
    test = {k[5:]: z[k].astype(np.float64) for k in z.files if k.startswith("test_")}
    val = {}
    for k in z.files:
        if k.startswith("val_f"):
            f, arm = k[5:].split("_", 1); val[(int(f), arm)] = z[k]
    return z, test, val


def analyse(cohort):
    cdir, rows_m, rows_c, rows_s, rows_t = WP5_OUT / cohort, [], [], [], []
    seeds = sorted(int(p.stem[4:-4]) for p in cdir.glob("seed*_mlp.npz"))
    for seed in seeds:
        w3 = np.load(WP3_OUT / cohort / f"seed{seed}_mlp.npz", allow_pickle=True)
        tz = np.load(WP3_OUT / cohort / f"seed{seed}_teacher.npz", allow_pickle=True)
        y, fold_of, group = w3["y"].astype(int), w3["fold"].astype(int), w3["group"].astype(str)
        yv = {f: y[tz[f"f{f}_s_val"]] for f in range(1, 6)}
        prior = {f: np.bincount(y[tz[f"f{f}_s_tr"]], minlength=K) / len(tz[f"f{f}_s_tr"]) for f in range(1, 6)}
        models = {"teacher": {"TabPFN_ref": w3["teacher_tabpfn"].astype(np.float64)}}

        zm, tm, vm = load(cdir / f"seed{seed}_mlp.npz")
        assert np.array_equal(zm["y"], w3["y"]), "WP5/WP3 record mismatch"
        mlp = {"H": tm["mlp_H"], "Hw": tm["mlp_Hw"], "D_fixed": tm["mlp_D_a0.50_T1"], "S_fixed": tm["mlp_S_e0.15"]}
        chosen_all = {}
        for fam, cands in MLP_FAMILIES.items():
            mlp[f"{fam}_tuned"], chosen_all[fam] = assemble(fold_of, vm, tm, cands, yv)
        mlp["H_prior"], tau_h = with_prior(fold_of, {f: vm[(f, "mlp_H")] for f in range(1, 6)}, tm["mlp_H"], yv, prior)
        mlp["Hw_prior"], _ = with_prior(fold_of, {f: vm[(f, "mlp_Hw")] for f in range(1, 6)}, tm["mlp_Hw"], yv, prior)
        dval = {f: vm[(f, chosen_all["D"][f])] for f in range(1, 6)}
        mlp["D_tuned_prior"], tau_d = with_prior(fold_of, dval, mlp["D_tuned"], yv, prior)
        models["mlp"] = mlp
        for fam, ch in chosen_all.items():
            rows_s += [{"cohort": cohort, "seed": seed, "learner": "mlp", "family": fam, "fold": f, "chosen": a}
                       for f, a in ch.items()]
        rows_s += [{"cohort": cohort, "seed": seed, "learner": "mlp", "family": "tau_H_prior", "fold": f, "chosen": t}
                   for f, t in tau_h.items()]
        rows_s += [{"cohort": cohort, "seed": seed, "learner": "mlp", "family": "tau_D_prior", "fold": f, "chosen": t}
                   for f, t in tau_d.items()]

        if (cdir / f"seed{seed}_xgb.npz").exists():
            zx, tx, vx = load(cdir / f"seed{seed}_xgb.npz")
            xg = {"xgb_H": tx["xgb_H"], "xgb_Hw": tx["xgb_Hw"]}
            xg["xgb_H_prior"], _ = with_prior(fold_of, {f: vx[(f, "xgb_H")] for f in range(1, 6)}, tx["xgb_H"], yv, prior)
            for fam, pre in (("xgb_tuned", "xgbgrid_"), ("lr_tuned", "lr_C"), ("rf_tuned", "rf_leaf")):
                cands = [a for a in zx["arms"] if a.startswith(pre)]
                cands = sorted(cands, key=lambda a: list(zx["arms"]).index(a))
                xg[fam], ch = assemble(fold_of, vx, tx, cands, yv)
                rows_s += [{"cohort": cohort, "seed": seed, "learner": "baselines", "family": fam, "fold": f, "chosen": a}
                           for f, a in ch.items()]
            for a in ("H", "S_e0.15", "D_a0.50_T1"):
                xg[f"xgbsmall_{a}"] = tx[f"xgbsmall_{a}"]
            models["baselines"] = xg
            meta = json.load(open(cdir / f"seed{seed}_xgb_meta.json"))
            for m in meta:
                if m.get("what") == "xgb_teacher":
                    rows_t.append({"cohort": cohort, "seed": seed, "fold": m["fold"],
                                   "xgb_teacher_inner_oof_F1": 100 * m["inner_oof_macro_f1_on_student_train"],
                                   "tabpfn_teacher_inner_oof_F1": 100 * m["tabpfn_inner_oof_macro_f1_on_student_train"]})

        if (cdir / f"seed{seed}_mlptuned.npz").exists():
            zt, tt, vt = load(cdir / f"seed{seed}_mlptuned.npz")
            for r in range(3):
                g = {"H": tt[f"tmlp_r{r}_H"]}
                for fam, cands in (("S", [f"tmlp_r{r}_S_e{e:.2f}" for e in EPS]),
                                   ("D", [f"tmlp_r{r}_D_{x}" for x in DGRID]),
                                   ("EM", [f"tmlp_r{r}_EM_{x}" for x in DGRID])):
                    g[f"{fam}_tuned"], ch = assemble(fold_of, vt, tt, cands, yv)
                    rows_s += [{"cohort": cohort, "seed": seed, "learner": f"tmlp_r{r}", "family": fam, "fold": f,
                                "chosen": a} for f, a in ch.items()]
                models[f"tmlp_r{r}"] = g

        idx = boot_indices(group, BOOT_SEED + seed)
        preds = {(lg, n): p.argmax(1) for lg, mp in models.items() for n, p in mp.items()}
        for (lg, n), pr in preds.items():
            p = models[lg][n]
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-4), f"{cohort} {seed} {lg} {n}"
            mt = wp4.metrics(y, p)
            assert abs(macro_f1_counts(y, pr) - mt["macro_F1"]) < 1e-9, "fast Macro F1 disagrees with sklearn"
            rows_m.append({"cohort": cohort, "seed": seed, "learner": lg, "model": n, "n": len(y),
                           "macro_F1": mt["macro_F1"], **{m: mt[m] for m in SECONDARY}})
        for lg, a, b in CONTRASTS:
            if lg not in models:
                continue
            pa, pb = preds[(lg, a)], preds[(lg, b)]
            d = macro_f1_counts(y, pa) - macro_f1_counts(y, pb)
            dd = np.array([macro_f1_counts(y[i], pa[i]) - macro_f1_counts(y[i], pb[i]) for i in idx])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            rows_c.append({"cohort": cohort, "seed": seed, "learner": lg, "contrast": f"{a} - {b}",
                           "d_macro_F1": d, "lo": lo, "hi": hi})
        print(f"{cohort} seed {seed}: done", flush=True)
    return rows_m, rows_c, rows_s, rows_t


def summarize(con):
    out = []
    for (c, lg, k), g in con.groupby(["cohort", "learner", "contrast"], sort=False):
        r = {"cohort": c, "learner": lg, "contrast": k, "n_partitions": len(g), "mean": g["d_macro_F1"].mean(),
             "sd": g["d_macro_F1"].std(ddof=1) if len(g) > 1 else np.nan, "n_pos": int((g["d_macro_F1"] > 0).sum()),
             "n_ci_above0": int((g["lo"] > 0).sum()), "n_ci_below0": int((g["hi"] < 0).sum())}
        if len(g) == 1:
            r["lo"], r["hi"] = g["lo"].item(), g["hi"].item()
        out.append(r)
    return pd.DataFrame(out)


def main():
    check_protocol()
    OUT.mkdir(parents=True, exist_ok=True)
    M, C, S, T = [], [], [], []
    for c in COHORTS:
        if not list((WP5_OUT / c).glob("seed*_mlp.npz")):
            print(f"{c}: no WP5 results yet, skipped"); continue
        r = analyse(c); M += r[0]; C += r[1]; S += r[2]; T += r[3]
    M, C, S, T = map(pd.DataFrame, (M, C, S, T))
    M.to_csv(OUT / "wp5_models_per_seed.csv", index=False)
    C.to_csv(OUT / "wp5_contrasts_per_seed.csv", index=False)
    summ = summarize(C); summ.to_csv(OUT / "wp5_contrasts_summary.csv", index=False)
    S.to_csv(OUT / "wp5_selected.csv", index=False); T.to_csv(OUT / "wp5_teacher_inner_oof.csv", index=False)

    # check: the WP3 contrasts reproduced in WP5 must match the stored WP3 per-seed contrasts
    w3 = pd.read_csv(WP3_OUT / "summary/wp3_contrasts_per_seed.csv").query("learner == 'mlp'")
    chk = []
    for k in ("D_tuned - S_tuned", "D_tuned - EM_tuned", "D_tuned - H"):
        a = C.query("learner == 'mlp' and contrast == @k").set_index(["cohort", "seed"])
        b = w3.query("contrast == @k").set_index(["cohort", "seed"]).loc[a.index]
        chk.append({"contrast": k, "max_abs_diff_point": float((a["d_macro_F1"] - b["d_macro_F1"]).abs().max()),
                    "max_abs_diff_lo": float((a["lo"] - b["d_macro_F1_lo"]).abs().max()),
                    "max_abs_diff_hi": float((a["hi"] - b["d_macro_F1_hi"]).abs().max()), "n": len(a)})
    json.dump({"protocol_sha256_checked": True, "reproduces_wp3_contrasts": chk,
               "bootstrap": {"B": B, "seed": "2026 + partition seed (WP3 index vectors)", "unit": "patient"},
               "script_sha256": {p.name: file_sha(p) for p in Path(__file__).parent.glob("wp5_*.py")}},
              open(OUT / "wp5_checks.json", "w"), indent=2)
    print(json.dumps(chk, indent=1))
    pd.set_option("display.width", 220)
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
