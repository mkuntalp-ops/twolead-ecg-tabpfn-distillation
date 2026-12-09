#!/usr/bin/env python3
"""Post hoc fold-averaged (within-fold) macro AUROC (audit finding PAPER-002 / CODE-001).

Protocol written before the run: manuscript/v41_plos_revision/INTERNAL_CHECKS/10_KAT_ICI_AUROC_PROTOKOLU.md.
No model is refitted and no selection is changed.

Table 3(a) pooled the out-of-fold predictions of the five outer folds before computing macro AUROC. For tuned
models the folds chose different targets, so their probability scales differ and the pooled ranking penalises the
scale mismatch. Here macro one-versus-rest AUROC is computed within each outer fold and averaged over the five folds.
Paired intervals use the WP3 patient-blocked bootstrap indices (B = 2000, seed 2026 + partition seed): in every draw
the AUROC of each fold is computed on the drawn records of that fold and the five values are averaged.
Temperature-scaled MLP probabilities use the stored per-fold temperatures (ts_temperatures.csv); tau is not refitted.

Usage (project root): python revizyon_v22/wp5/wp5_withinfold_auroc.py
Writes revizyon_v22/results/wp5_revision/withinfold_auroc/
"""
from __future__ import annotations

import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wp3"))
sys.path.insert(0, str(HERE))
import wp3_analyze as A  # noqa: E402
from wp3_common import COHORTS, K, OUT_ROOT as WP3  # noqa: E402
from wp5_temperature_scaling import scale  # noqa: E402

wp4 = A.wp4
WP5 = HERE.parent / "results" / "wp5_revision"
OUT = WP5 / "withinfold_auroc"
PROTOCOL = HERE.parent / "manuscript/v41_plos_revision/INTERNAL_CHECKS/10_KAT_ICI_AUROC_PROTOKOLU.md"
TAUS = pd.read_csv(WP5 / "temperature_scaling" / "ts_temperatures.csv")
TS_CONTRASTS = [("D_tuned", "H"), ("D_tuned", "D_fixed")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fast_auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Macro one-versus-rest AUROC (%) via the Mann-Whitney statistic with average ranks for ties."""
    out = []
    for c in range(K):
        pos = y == c
        n1 = int(pos.sum()); n0 = len(y) - n1
        assert n1 > 0 and n0 > 0, "class missing in fold sample"
        r = rankdata(p[:, c])
        out.append((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return 100 * float(np.mean(out))


def within(y, p, fold, ix=None, f_auc=fast_auroc):
    if ix is None:
        return float(np.mean([f_auc(y[fold == f], p[fold == f]) for f in range(1, 6)]))
    fx = fold[ix]
    return float(np.mean([f_auc(y[ix[fx == f]], p[ix[fx == f]]) for f in range(1, 6)]))


def partition(args):
    cohort, seed = args
    cdir = WP3 / cohort
    z = dict(np.load(cdir / f"seed{seed}_mlp.npz", allow_pickle=True))
    y, fold, group = z["y"].astype(int), z["fold"].astype(int), z["group"].astype(str)
    val = [pd.read_csv(cdir / f"seed{seed}_mlp_val.csv")]
    learners = ["mlp"]
    if (cdir / f"seed{seed}_xgb.npz").exists():
        zx = dict(np.load(cdir / f"seed{seed}_xgb.npz", allow_pickle=True))
        assert np.array_equal(zx["y"], z["y"]) and np.array_equal(zx["uid"], z["uid"])
        z.update({k: v for k, v in zx.items() if k.startswith("xgb_")})
        val.append(pd.read_csv(cdir / f"seed{seed}_xgb_val.csv")); learners.append("xgb")
    sel = A.select(pd.concat(val, ignore_index=True))
    probs = {("teacher_tabpfn", "teacher", "raw"): z["teacher_tabpfn"].astype(np.float64)}
    for lrn in learners:
        for m, p in A.model_probs(z, fold, sel, lrn).items():
            probs[(lrn, m, "raw")] = p
    # temperature-scaled MLP models, stored per-fold tau
    tt = TAUS[(TAUS.cohort == cohort) & (TAUS.seed == seed)]
    for m in tt.model.unique():
        p = np.full_like(probs[("mlp", m, "raw")], np.nan)
        for f in range(1, 6):
            r = tt[(tt.model == m) & (tt.fold == f)]
            assert len(r) == 1
            raw = probs[("mlp", m, "raw")][fold == f]
            if m.endswith("_tuned"):
                fam = m.split("_")[0]
                arm = sel[(sel.learner == "mlp") & (sel.fold == f) & (sel.family == fam)]["arm"].item()
                assert arm == r.arm.item(), (cohort, seed, m, f)
            p[fold == f] = scale(raw, float(r.tau.item()))
        probs[("mlp", m, "ts")] = p
    checks = {"fast_vs_sklearn_max_abs": 0.0}
    point, rows = {}, []
    for k, p in probs.items():
        assert np.isfinite(p).all()
        wf = within(y, p, fold)
        wf_sk = within(y, p, fold, f_auc=lambda yy, pp: 100 * wp4.macro_auroc(yy, pp))
        checks["fast_vs_sklearn_max_abs"] = max(checks["fast_vs_sklearn_max_abs"], abs(wf - wf_sk))
        pooled = 100 * wp4.macro_auroc(y, p)
        point[k] = wf
        rows.append({"cohort": cohort, "seed": seed, "learner": k[0], "model": k[1], "scaling": k[2],
                     "macro_AUROC_pooled": pooled, "macro_AUROC_within": wf,
                     **{f"auroc_fold{f}": 100 * wp4.macro_auroc(y[fold == f], p[fold == f]) for f in range(1, 6)}})
    pairs = [((l, a, "raw"), (l, b, "raw"), l, f"{a} - {b}", "raw") for l in learners for a, b in A.CONTRASTS]
    pairs += [(("mlp", a, "ts"), ("mlp", b, "ts"), "mlp", f"{a} - {b}", "ts") for a, b in TS_CONTRASTS]
    pairs += [(("mlp", m, "ts"), ("mlp", m, "raw"), "mlp", f"{m}: scaled - unscaled", "ts_effect")
              for m in tt.model.unique()]
    need = sorted({k for pr in pairs for k in pr[:2]})
    idx = A.boot_indices(group, A.BOOT_SEED + seed)
    draws = {k: np.empty(len(idx)) for k in need}
    for i, ix in enumerate(idx):
        for k in need:
            draws[k][i] = within(y, probs[k], fold, ix)
    crows = []
    for ka, kb, lrn, label, kind in pairs:
        d = draws[ka] - draws[kb]
        lo, hi = np.percentile(d, [2.5, 97.5])
        crows.append({"cohort": cohort, "seed": seed, "learner": lrn, "kind": kind, "contrast": label,
                      "d_macro_AUROC_within": point[ka] - point[kb], "lo": lo, "hi": hi})
    print(f"{cohort} seed {seed} done", flush=True)
    return rows, crows, checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(c, int(p.stem[4:-4])) for c in COHORTS for p in sorted((WP3 / c).glob("seed*_mlp.npz"))]
    with Pool(min(8, len(jobs))) as pool:
        res = pool.map(partition, jobs)
    M = pd.DataFrame([r for rr, _, _ in res for r in rr])
    C = pd.DataFrame([r for _, cc, _ in res for r in cc])
    checks = {"fast_vs_sklearn_max_abs": max(ch["fast_vs_sklearn_max_abs"] for _, _, ch in res)}
    stored = pd.read_csv(WP3 / "summary" / "wp3_metrics_per_seed.csv")
    mm = M[M.scaling == "raw"].merge(stored[["cohort", "seed", "learner", "model", "macro_AUROC"]],
                                     on=["cohort", "seed", "learner", "model"], validate="one_to_one")
    assert len(mm) == (M.scaling == "raw").sum()
    checks["pooled_vs_wp3_stored_max_abs"] = float((mm.macro_AUROC_pooled - mm.macro_AUROC).abs().max())
    tsm = pd.read_csv(WP5 / "temperature_scaling" / "ts_metrics_per_seed.csv")
    mt = M[M.learner == "mlp"].merge(tsm[["cohort", "seed", "model", "scaling", "macro_AUROC"]],
                                     on=["cohort", "seed", "model", "scaling"], validate="one_to_one")
    checks["pooled_vs_ts_stored_max_abs"] = float((mt.macro_AUROC_pooled - mt.macro_AUROC).abs().max())
    for k in checks:
        assert checks[k] < 1e-9, (k, checks[k])
    M.to_csv(OUT / "wf_metrics_per_seed.csv", index=False)
    C.to_csv(OUT / "wf_contrasts_per_seed.csv", index=False)
    srows = []
    for (cohort, lrn, kind, con), g in C.groupby(["cohort", "learner", "kind", "contrast"], sort=False):
        n, c = len(g), g["d_macro_AUROC_within"]
        srows.append({"cohort": cohort, "learner": lrn, "kind": kind, "contrast": con, "n_partitions": n,
                      "mean": c.mean(), "sd": c.std(ddof=1) if n > 1 else np.nan, "min": c.min(), "max": c.max(),
                      "n_pos": int((c > 0).sum()), "n_ci_above0": int((g.lo > 0).sum()),
                      "n_ci_below0": int((g.hi < 0).sum()),
                      "lo": g.lo.item() if n == 1 else np.nan, "hi": g.hi.item() if n == 1 else np.nan})
    pd.DataFrame(srows).to_csv(OUT / "wf_contrasts_summary.csv", index=False)
    json.dump({"note": "post hoc within-fold macro AUROC; protocol 10_KAT_ICI_AUROC_PROTOKOLU.md", "checks": checks,
               "bootstrap": {"B": A.B, "seed": "2026 + partition seed"},
               "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                            "sklearn": sklearn.__version__},
               "protocol_sha256": sha(PROTOCOL), "script_sha256": sha(Path(__file__))},
              open(OUT / "run_info.json", "w"), indent=2)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
