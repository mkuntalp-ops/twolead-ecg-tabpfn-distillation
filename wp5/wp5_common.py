"""WP5 shared code: reviewer-requested experiments (PONE-D-26-55496, Reviewer 1 #2, #3, #7, #9, #10, #11).

Frozen protocol: revizyon_v22/manuscript/v41_plos_revision/INTERNAL_CHECKS/02_EK_DENEY_PROTOKOLU.md
(SHA-256 in 02_EK_DENEY_PROTOKOLU.sha256). Cohorts, partitions, student-train/val splits and the TabPFN inner-OOF
teacher probabilities are those of WP3 (read from revizyon_v22/results/wp3/<cohort>/seed<k>_teacher.npz); the
partition generator is re-run and checked against the stored indices. No torch / xgboost imports here (see wp3_common).
Outputs go to revizyon_v22/results/wp5_revision/<cohort>/; WP3 outputs are never written.
"""
from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wp3"))
from wp3_common import (ALPHAS, ARMS, COHORTS, FEAT_50, K, OUT_ROOT, ROOT, TEMPS, build_targets,  # noqa: E402,F401
                        entropy, entropy_matched_uniform, load_cohort, partitions, temper)

WP3_OUT = OUT_ROOT
WP5_OUT = ROOT / "revizyon_v22/results/wp5_revision"
PROTOCOL = ROOT / "revizyon_v22/manuscript/v41_plos_revision/INTERNAL_CHECKS/02_EK_DENEY_PROTOKOLU.md"
PROTOCOL_SHA256 = "45a017ec27a86d69d36f33dd84c40da0222854122cdaf46865f5c4c81a05a2f0"
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]  # prior (logit) adjustment strengths, protocol E4


def check_protocol() -> None:
    h = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    assert h == PROTOCOL_SHA256, f"frozen protocol changed (sha256 {h}); record a deviation before running"


def folds(cohort: str, d, seed: int):
    """Yield (fold, s_tr, s_val, te, inner, teacher_inner_oof) from the stored WP3 splits, asserting that the
    partition generator reproduces them exactly."""
    y = d["y"].to_numpy(np.int64); grp = d["group"].to_numpy()
    z = np.load(WP3_OUT / cohort / f"seed{seed}_teacher.npz", allow_pickle=True)
    assert np.array_equal(z["y"], y) and np.array_equal(z["uid"].astype(str), d["uid"].to_numpy()), "cohort mismatch"
    for fold, s_tr, s_val, te, inner in partitions(y, grp, seed):
        for k, a in (("s_tr", s_tr), ("s_val", s_val), ("te", te)):
            assert np.array_equal(z[f"f{fold}_{k}"], a), f"{cohort} seed {seed} fold {fold}: {k} differs from WP3"
        yield fold, s_tr, s_val, te, inner, z[f"f{fold}_teacher_inner_oof"].astype(np.float64)


def d_targets(y: np.ndarray, q: np.ndarray, prefix: str, with_em: bool) -> dict[str, np.ndarray]:
    """D(alpha, T) = (1 - alpha) y + alpha temper(q, T) on the WP3 grid, optionally with EM counterparts."""
    onehot = np.eye(K)[y]
    tg = {}
    for a in ALPHAS:
        for t in TEMPS:
            dd = (1 - a) * onehot + a * temper(q, t)
            tg[f"{prefix}_a{a:.2f}_T{t:g}"] = dd
            if with_em:
                tg[f"EM{prefix[1:]}_a{a:.2f}_T{t:g}"] = entropy_matched_uniform(y, entropy(dd))
    for k, v in tg.items():
        assert np.allclose(v.sum(1), 1.0, atol=1e-6) and (v >= 0).all(), f"invalid target {k}"
    return tg


def shuffled_within_class(y: np.ndarray, q: np.ndarray, seed: int) -> np.ndarray:
    """Protocol E2, D_shuf: permute teacher vectors among training examples with the same label."""
    rng = np.random.default_rng(seed); out = q.copy()
    for k in range(K):
        idx = np.flatnonzero(y == k)
        out[idx] = q[rng.permutation(idx)]
    return out


def class_mean(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Protocol E2, D_cmean: replace each teacher vector by the mean teacher vector of its class."""
    out = np.empty_like(q)
    for k in range(K):
        out[y == k] = q[y == k].mean(0)
    return out


def inverse_frequency_weights(y: np.ndarray) -> np.ndarray:
    """Per-class weights n / (K * n_k) from the student-training labels."""
    n_k = np.bincount(y, minlength=K).astype(np.float64)
    assert (n_k > 0).all(), "a class is missing from student training"
    return len(y) / (K * n_k)


def prior_adjust(p: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """p_adj proportional to p / prior^tau."""
    z = np.log(np.clip(p, 1e-12, None)) - tau * np.log(prior)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def macro_f1(y, p) -> float:
    return float(f1_score(y, p.argmax(1), average="macro", zero_division=0))


def nll(y, p) -> float:
    return float(log_loss(y, np.clip(p, 1e-12, 1), labels=list(range(K))))


def select(cands: list[str], val_f1: dict[str, float], val_nll: dict[str, float]) -> str:
    """WP3 rule: highest validation Macro F1, ties by lower validation NLL, then grid (list) order."""
    return min(cands, key=lambda a: (-round(val_f1[a], 12), round(val_nll[a], 12), cands.index(a)))


def select_tau(y_val, p_val, prior) -> float:
    """Protocol E4: tau chosen on the student-validation set by the same rule."""
    f = {t: macro_f1(y_val, prior_adjust(p_val, prior, t)) for t in TAUS}
    n = {t: nll(y_val, prior_adjust(p_val, prior, t)) for t in TAUS}
    return min(TAUS, key=lambda t: (-round(f[t], 12), round(n[t], 12), TAUS.index(t)))


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def versions(extra: dict | None = None) -> dict:
    import sklearn
    v = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}
    v.update(extra or {})
    return v
