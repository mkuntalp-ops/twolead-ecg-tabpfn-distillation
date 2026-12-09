#!/usr/bin/env python3
"""Post hoc temperature scaling of the MLP students (Reviewer 1, items 21-22).

Protocol written before the run: manuscript/v41_plos_revision/INTERNAL_CHECKS/09_SICAKLIK_OLCEKLEME_PROTOKOLU.md.
Post hoc and exploratory: not in the frozen protocol, added after the outer-test calibration metrics were seen.
No model is refitted and no selection is changed.

For every cohort, partition, outer fold and MLP model (H, S_fixed, D_fixed, S_tuned, EM_tuned, D_tuned) one scalar
temperature tau is fitted by minimising the NLL of softmax(log p / tau) on the stored inner-validation probabilities
(WP5 seed<k>_mlp.npz, key val_f<fold>_mlp_<arm>) and applied to the outer-test probabilities of that fold. Tuned
models use the arm chosen in that fold by the WP3 rule (wp3_analyze.select). Outer-test metrics are computed on the
pooled out-of-fold predictions of each partition, as in Table 3; paired intervals use the WP3 patient-blocked
bootstrap indices (B = 2000, seed 2026 + partition seed). tau is not refitted inside the bootstrap.

Usage (project root): python revizyon_v22/wp5/wp5_temperature_scaling.py
Writes revizyon_v22/results/wp5_revision/temperature_scaling/
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wp3"))
import wp3_analyze as A  # noqa: E402
from wp3_common import COHORTS, K, OUT_ROOT as WP3  # noqa: E402

wp4 = A.wp4
WP5 = HERE.parent / "results" / "wp5_revision"
OUT = WP5 / "temperature_scaling"
PROTOCOL = HERE.parent / "manuscript/v41_plos_revision/INTERNAL_CHECKS/09_SICAKLIK_OLCEKLEME_PROTOKOLU.md"
EPS, TAU_LO, TAU_HI = 1e-12, 0.05, 20.0
FIXED = {"H": "H", "S_fixed": "S_e0.15", "D_fixed": "D_a0.50_T1"}
TUNED = {"S_tuned": "S", "EM_tuned": "EM", "D_tuned": "D"}
MODELS = list(FIXED) + list(TUNED)
CONTRASTS = [("D_tuned", "H"), ("D_fixed", "H"), ("D_tuned", "S_tuned"), ("D_tuned", "EM_tuned")]
METRICS = ["ECE_top_label_15bin", "NLL", "Brier"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scale(p: np.ndarray, tau: float) -> np.ndarray:
    z = np.log(np.clip(p.astype(np.float64), EPS, 1.0)) / tau
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_tau(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float, bool]:
    """tau minimising validation NLL; returns (tau, NLL at tau = 1, NLL at tau, boundary flag)."""
    f = lambda lt: wp4.nll(y, scale(p, float(np.exp(lt))))  # noqa: E731
    r = minimize_scalar(f, bounds=(np.log(TAU_LO), np.log(TAU_HI)), method="bounded", options={"xatol": 1e-6})
    tau = float(np.exp(r.x))
    edge = tau < TAU_LO * 1.01 or tau > TAU_HI / 1.01
    return tau, wp4.nll(y, scale(p, 1.0)), float(r.fun), edge


def fast(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """ECE (%, 15 bins), NLL and Brier as in WP4 (checked against wp4.metrics on every point estimate)."""
    conf = p.max(1); corr = (p.argmax(1) == y).astype(float)
    b = np.minimum((conf * wp4.N_BINS).astype(int), wp4.N_BINS - 1)
    ece = np.abs(np.bincount(b, corr - conf, wp4.N_BINS)).sum() / len(y)
    py = p[np.arange(len(y)), y]
    return {"ECE_top_label_15bin": 100 * ece, "NLL": float(-np.mean(np.log(np.clip(py, EPS, 1.0)))),
            "Brier": float(np.mean((p ** 2).sum(1) - 2 * py + 1))}


def partition(cohort: str, seed: int):
    zw3 = np.load(WP3 / cohort / f"seed{seed}_mlp.npz", allow_pickle=True)
    zt = np.load(WP3 / cohort / f"seed{seed}_teacher.npz", allow_pickle=True)
    z5 = np.load(WP5 / cohort / f"seed{seed}_mlp.npz", allow_pickle=True)
    meta = {(m["fold"], m["arm"]): m["val_macro_f1"] for m in json.load(open(WP5 / cohort / f"seed{seed}_mlp_meta.json"))}
    y, fold, group = zw3["y"].astype(int), zw3["fold"].astype(int), zw3["group"].astype(str)
    assert np.array_equal(z5["y"], y) and np.array_equal(z5["uid"], zw3["uid"]), "WP3/WP5 record mismatch"
    sel = A.select(pd.read_csv(WP3 / cohort / f"seed{seed}_mlp_val.csv"))
    raw = {m: np.full((len(y), K), np.nan) for m in MODELS}
    ts = {m: np.full((len(y), K), np.nan) for m in MODELS}
    trows, worst_val = [], 0.0
    for f in range(1, 6):
        te, sv = zt[f"f{f}_te"], zt[f"f{f}_s_val"]
        assert np.array_equal(np.sort(te), np.where(fold == f)[0]), f"fold {f} test indices differ"
        yv = y[sv]
        for m in MODELS:
            arm = FIXED[m] if m in FIXED else sel[(sel.learner == "mlp") & (sel.fold == f) & (sel.family == TUNED.get(m))]["arm"].item()
            pt5, pt3 = z5[f"test_mlp_{arm}"], zw3[f"mlp_{arm}"]
            assert np.array_equal(pt5, pt3), f"{cohort} {seed} {arm}: WP5 test output differs from WP3"
            pv = z5[f"val_f{f}_mlp_{arm}"]
            assert pv.shape == (len(sv), K) and np.isfinite(pv).all()
            worst_val = max(worst_val, abs(wp4.metrics(yv, pv.astype(np.float64))["macro_F1"] / 100 - meta[(f, f"mlp_{arm}")]))
            tau, nll1, nllt, edge = fit_tau(pv, yv)
            raw[m][fold == f] = pt3[fold == f]
            ts[m][fold == f] = scale(pt3[fold == f], tau)
            trows.append({"cohort": cohort, "seed": seed, "fold": f, "model": m, "arm": arm, "n_val": len(sv),
                          "tau": tau, "val_NLL_raw": nll1, "val_NLL_ts": nllt, "at_bound": edge})
    return y, group, raw, ts, trows, worst_val


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trows, mrows, crows = [], [], []
    checks = {"val_macro_f1_vs_meta_max_abs": 0.0, "fast_vs_wp4_max_abs": 0.0, "macro_f1_change_max_abs": 0.0,
              "raw_contrast_vs_wp3_stored_max_abs": 0.0}
    stored = pd.read_csv(WP3 / "summary" / "wp3_contrasts_per_seed.csv").query("learner == 'mlp'")
    for cohort in COHORTS:
        seeds = sorted(int(p.stem[4:-4]) for p in (WP3 / cohort).glob("seed*_mlp.npz"))
        for seed in seeds:
            y, group, raw, ts, tr, wv = partition(cohort, seed)
            trows += tr; checks["val_macro_f1_vs_meta_max_abs"] = max(checks["val_macro_f1_vs_meta_max_abs"], wv)
            probs = {**{(m, "raw"): raw[m] for m in MODELS}, **{(m, "ts"): ts[m] for m in MODELS}}
            point = {}
            for k, p in probs.items():
                assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-4), k
                full, fp = wp4.metrics(y, p), fast(y, p)
                for mt in METRICS:
                    checks["fast_vs_wp4_max_abs"] = max(checks["fast_vs_wp4_max_abs"], abs(full[mt] - fp[mt]))
                point[k] = full
            for m in MODELS:
                checks["macro_f1_change_max_abs"] = max(checks["macro_f1_change_max_abs"],
                                                        abs(point[(m, "ts")]["macro_F1"] - point[(m, "raw")]["macro_F1"]))
            idx = A.boot_indices(group, A.BOOT_SEED + seed)
            draws = {k: {mt: np.empty(len(idx)) for mt in METRICS} for k in probs}
            for i, ix in enumerate(idx):
                yy = y[ix]
                for k, p in probs.items():
                    v = fast(yy, p[ix])
                    for mt in METRICS:
                        draws[k][mt][i] = v[mt]
            for (m, s), pt in point.items():
                r = {"cohort": cohort, "seed": seed, "model": m, "scaling": s, "n": len(y),
                     "macro_F1": pt["macro_F1"], "macro_AUROC": pt["macro_AUROC"]}
                for mt in METRICS:
                    r[mt] = pt[mt]; r[f"{mt}_lo"], r[f"{mt}_hi"] = np.percentile(draws[(m, s)][mt], [2.5, 97.5])
                mrows.append(r)

            def contrast(ka, kb, label, kind):
                r = {"cohort": cohort, "seed": seed, "kind": kind, "contrast": label}
                for mt in METRICS:
                    r[f"d_{mt}"] = point[ka][mt] - point[kb][mt]
                    r[f"d_{mt}_lo"], r[f"d_{mt}_hi"] = np.percentile(draws[ka][mt] - draws[kb][mt], [2.5, 97.5])
                crows.append(r)
                return r
            for m in MODELS:
                contrast((m, "ts"), (m, "raw"), f"{m}: scaled - unscaled", "scaling_effect")
            for a, b in CONTRASTS:
                contrast((a, "ts"), (b, "ts"), f"{a} - {b}", "after_scaling")
                rr = contrast((a, "raw"), (b, "raw"), f"{a} - {b}", "before_scaling")
                st = stored.query("cohort == @cohort and seed == @seed and contrast == @rr['contrast']")
                for col in ("d_ECE_top_label_15bin", "d_ECE_top_label_15bin_lo", "d_ECE_top_label_15bin_hi",
                            "d_NLL", "d_NLL_lo", "d_NLL_hi"):
                    checks["raw_contrast_vs_wp3_stored_max_abs"] = max(checks["raw_contrast_vs_wp3_stored_max_abs"],
                                                                       abs(st[col].item() - rr[col]))
            print(f"{cohort} seed {seed} done", flush=True)
    T, M, C = pd.DataFrame(trows), pd.DataFrame(mrows), pd.DataFrame(crows)
    T.to_csv(OUT / "ts_temperatures.csv", index=False)
    M.to_csv(OUT / "ts_metrics_per_seed.csv", index=False)
    C.to_csv(OUT / "ts_contrasts_per_seed.csv", index=False)
    rows = []
    for (cohort, kind, con), g in C.groupby(["cohort", "kind", "contrast"], sort=False):
        for mt in METRICS:
            c = f"d_{mt}"; n = len(g)
            rows.append({"cohort": cohort, "kind": kind, "contrast": con, "metric": mt, "n_partitions": n,
                         "mean": g[c].mean(), "sd": g[c].std(ddof=1) if n > 1 else np.nan, "min": g[c].min(),
                         "max": g[c].max(), "n_pos": int((g[c] > 0).sum()), "n_ci_above0": int((g[f"{c}_lo"] > 0).sum()),
                         "n_ci_below0": int((g[f"{c}_hi"] < 0).sum()),
                         "lo": g[f"{c}_lo"].item() if n == 1 else np.nan, "hi": g[f"{c}_hi"].item() if n == 1 else np.nan})
    pd.DataFrame(rows).to_csv(OUT / "ts_contrasts_summary.csv", index=False)
    checks["n_tau_at_bound"] = int(T["at_bound"].sum())
    checks["n_val_nll_increased"] = int((T["val_NLL_ts"] > T["val_NLL_raw"] + 1e-12).sum())
    for k, tol in (("val_macro_f1_vs_meta_max_abs", 1e-9), ("fast_vs_wp4_max_abs", 1e-9),
                   ("macro_f1_change_max_abs", 1e-9), ("raw_contrast_vs_wp3_stored_max_abs", 1e-9)):
        assert checks[k] < tol, (k, checks[k])
    assert checks["n_val_nll_increased"] == 0
    json.dump({"note": "post hoc temperature scaling; protocol 09_SICAKLIK_OLCEKLEME_PROTOKOLU.md", "checks": checks,
               "tau_bounds": [TAU_LO, TAU_HI], "bootstrap": {"B": A.B, "seed": "2026 + partition seed"},
               "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                            "scipy": scipy.__version__},
               "protocol_sha256": sha(PROTOCOL), "script_sha256": sha(Path(__file__)),
               "inputs_sha256": {str(p.relative_to(HERE.parent)): sha(p) for c in COHORTS
                                 for p in sorted((WP5 / c).glob("seed*_mlp.npz"))}},
              open(OUT / "run_info.json", "w"), indent=2)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
