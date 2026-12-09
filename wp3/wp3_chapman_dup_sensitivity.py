#!/usr/bin/env python3
"""WP3 post hoc sensitivity analysis: Chapman duplicate recordings (added 7 Dec 2026 after a MATLAB partition audit;
exploratory, not pre-specified).

Seven pairs of byte-identical Chapman recordings are stored under different record IDs; because Chapman patient IDs
are derived from record IDs, a pair can be split between training and test. This script rescores the stored WP3
out-of-fold predictions of the two Chapman cohorts after removing from test scoring both members of every
within-cohort duplicate pair (exact equality of the 50 features). Nothing is refitted and the nested selection of
wp3_analyze.py (student-validation only) is unchanged, so the remaining predictions are identical; only the scored set
shrinks. Two summaries are recomputed, each in scope "all" (reproduction check) and "excl_dup":
  1. per seed (wp3_analyze.py): point estimates of MAIN_METRICS for every model and contrast, and the patient-blocked
     bootstrap interval of the Macro F1 differences (B = 2000, seed 2026 + partition seed);
  2. seed-averaged (wp3_pooled.py): Macro F1, NLL and ECE differences with B = 10,000 patient-blocked replicates,
     two-sided tail estimate and Holm adjustment over the two primary contrasts.
For "excl_dup" the bootstrap draws are taken anew over the reduced patient set (same seeds), so part of any change in
the intervals is Monte Carlo variation.

Usage (project root): python revizyon_v22/wp3/wp3_chapman_dup_sensitivity.py
Outputs (revizyon_v22/results/wp3/sensitivity_chapman_dup/): metrics_per_seed.csv, contrasts_per_seed.csv,
contrasts_pooled.csv, run_info.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wp3_analyze as A  # noqa: E402  (frozen; helpers only)
import wp3_pooled as P  # noqa: E402  (frozen; helpers only)
from wp3_common import FEAT_50, OUT_ROOT, load_cohort  # noqa: E402

OUT = OUT_ROOT / "sensitivity_chapman_dup"
COHORTS = ["chapman_quota5000", "chapman_natural"]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dup_uids(d: pd.DataFrame) -> set[str]:
    X = d[FEAT_50].to_numpy()
    _, inv, cnt = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    return set(d.loc[cnt[inv.ravel()] > 1, "uid"])


def load_seed(cdir: Path, seed: int):
    z = dict(np.load(cdir / f"seed{seed}_mlp.npz", allow_pickle=True))
    zx = dict(np.load(cdir / f"seed{seed}_xgb.npz", allow_pickle=True))
    assert np.array_equal(zx["uid"], z["uid"]) and np.array_equal(zx["y"], z["y"])
    z.update({k: v for k, v in zx.items() if k.startswith("xgb_")})
    val = pd.concat([pd.read_csv(cdir / f"seed{seed}_mlp_val.csv"), pd.read_csv(cdir / f"seed{seed}_xgb_val.csv")],
                    ignore_index=True)
    sel = A.select(val); fold = z["fold"].astype(int)
    models = {"teacher_tabpfn": {"teacher": z["teacher_tabpfn"].astype(np.float64)}}
    for lrn in ("mlp", "xgb"):
        models[lrn] = A.model_probs(z, fold, sel, lrn)
    return z["y"].astype(int), z["group"].astype(str), z["uid"].astype(str), models


def per_seed(cohort, seed, y, group, models, scope):
    met, con = [], []
    idx = A.boot_indices(group, A.BOOT_SEED + seed)
    for lrn, mp in models.items():
        pts = {n: A.wp4.metrics(y, p) for n, p in mp.items()}
        for n in mp:
            met.append({"cohort": cohort, "seed": seed, "scope": scope, "n": len(y), "learner": lrn, "model": n,
                        **{m: pts[n][m] for m in A.MAIN_METRICS}})
        if lrn == "teacher_tabpfn":
            continue
        pred = {n: p.argmax(1) for n, p in mp.items()}
        for a, b in A.CONTRASTS:
            bs = np.array([P.macro_f1(y[i], pred[a][i]) - P.macro_f1(y[i], pred[b][i]) for i in idx])
            con.append({"cohort": cohort, "seed": seed, "scope": scope, "n": len(y), "learner": lrn,
                        "contrast": f"{a} - {b}", **{f"d_{m}": pts[a][m] - pts[b][m] for m in A.MAIN_METRICS},
                        "d_macro_F1_lo": np.percentile(bs, 2.5), "d_macro_F1_hi": np.percentile(bs, 97.5)})
    return met, con


def pooled(cohort, y0, g0, seeds_models, scope):
    """Seed-averaged contrasts exactly as wp3_pooled.main, on the given records."""
    uniq, inv = np.unique(g0, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(P.SEED)
    idx = [np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]) for _ in range(P.B)]
    rows = []
    for lrn in ("mlp", "xgb"):
        names = sorted({n for c in A.CONTRASTS for n in c})
        pre = {n: [(s[lrn][n].argmax(1), np.log(np.clip(s[lrn][n][np.arange(len(y0)), y0], 1e-12, 1)),
                    s[lrn][n].max(1), (s[lrn][n].argmax(1) == y0).astype(float)) for s in seeds_models] for n in names}

        def stats(n, ix):
            f1, nl, ec = [], [], []
            for pred, lp, conf, corr in pre[n]:
                f1.append(P.macro_f1(y0[ix], pred[ix])); nl.append(-lp[ix].mean())
                c, k = conf[ix], corr[ix]; bins = np.minimum((c * 15).astype(int), 14)
                ec.append(100 * np.abs(np.bincount(bins, k, 15) - np.bincount(bins, c, 15)).sum() / len(ix))
            return np.mean(f1), np.mean(nl), np.mean(ec)

        full = np.arange(len(y0))
        pts = {n: dict(zip(P.METRICS, stats(n, full))) for n in names}
        dr = {n: np.array([stats(n, ix) for ix in idx]) for n in names}
        for a, b in A.CONTRASTS:
            row = {"cohort": cohort, "scope": scope, "learner": lrn, "contrast": f"{a} - {b}", "n_seeds": len(seeds_models),
                   "n": len(y0), "primary": (a, b) in P.PRIMARY}
            for j, m in enumerate(P.METRICS):
                draws = dr[a][:, j] - dr[b][:, j]
                n_opp = min(np.sum(draws <= 0), np.sum(draws >= 0))
                row.update({f"d_{m}": pts[a][m] - pts[b][m], f"d_{m}_lo": np.percentile(draws, 2.5),
                            f"d_{m}_hi": np.percentile(draws, 97.5), f"p_{m}": min(1.0, 2 * (n_opp + 1) / (P.B + 1))})
            rows.append(row)
    df = pd.DataFrame(rows)
    df["p_macro_F1_holm_primary"] = np.nan
    for _, g in df[df.primary].groupby("learner"):
        order = g["p_macro_F1"].sort_values().index; run = 0.0
        for i, ix in enumerate(order):
            run = max(run, min(1.0, (len(order) - i) * df.loc[ix, "p_macro_F1"])); df.loc[ix, "p_macro_F1_holm_primary"] = run
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MET, CON, POOL, nexcl = [], [], [], {}
    for cohort in COHORTS:
        d, seeds = load_cohort(cohort)
        dup = dup_uids(d); cdir = OUT_ROOT / cohort
        loaded = [load_seed(cdir, s) for s in seeds]
        uid0 = loaded[0][2]
        assert all(np.array_equal(l[2], uid0) for l in loaded), "record order differs between seeds"
        keep = ~np.isin(uid0, list(dup)); nexcl[cohort] = int((~keep).sum())
        for scope, m in (("all", np.ones(len(uid0), bool)), ("excl_dup", keep)):
            sub = []
            for seed, (y, group, uid, models) in zip(seeds, loaded):
                ms = {l: {n: p[m] for n, p in mp.items()} for l, mp in models.items()}
                a, b = per_seed(cohort, seed, y[m], group[m], ms, scope); MET += a; CON += b
                sub.append(ms)
            POOL.append(pooled(cohort, loaded[0][0][m], loaded[0][1][m], sub, scope))
            print(f"{cohort} {scope}: done (n = {int(m.sum())})", flush=True)
    MET, CON, POOL = pd.DataFrame(MET), pd.DataFrame(CON), pd.concat(POOL, ignore_index=True)
    MET.to_csv(OUT / "metrics_per_seed.csv", index=False); CON.to_csv(OUT / "contrasts_per_seed.csv", index=False)
    POOL.to_csv(OUT / "contrasts_pooled.csv", index=False)
    # reproduction checks against the frozen WP3 outputs
    S = OUT_ROOT / "summary"; chk = {}
    rc = pd.read_csv(S / "wp3_contrasts_per_seed.csv"); key = ["cohort", "seed", "learner", "contrast"]
    a = CON.query("scope == 'all'").set_index(key); b = rc.set_index(key).loc[a.index]
    for c in ["d_macro_F1", "d_macro_F1_lo", "d_macro_F1_hi", "d_macro_AUROC", "d_NLL", "d_ECE_top_label_15bin"]:
        chk[f"per_seed_{c}"] = float((a[c] - b[c]).abs().max())
    rp = pd.read_csv(S / "wp3_contrasts_pooled.csv"); key = ["cohort", "learner", "contrast"]
    a = POOL.query("scope == 'all'").set_index(key); b = rp.set_index(key).loc[a.index]
    for c in [c for c in rp.columns if c.startswith(("d_", "p_"))]:
        chk[f"pooled_{c}"] = float((a[c] - b[c]).abs().max())
    json.dump({"note": "post hoc sensitivity analysis, not pre-specified", "records_excluded": nexcl,
               "reproduces_frozen_wp3_all_scope_max_abs_diff": chk, "script_sha256": sha(Path(__file__)),
               "wp3_analyze_sha256": sha(Path(A.__file__)), "wp3_pooled_sha256": sha(Path(P.__file__))},
              open(OUT / "run_info.json", "w"), indent=2)
    print(json.dumps({"records_excluded": nexcl, "max_reproduction_diff": max(chk.values())}, indent=1))


if __name__ == "__main__":
    main()
