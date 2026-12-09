#!/usr/bin/env python3
"""v41 Figs 2-4 (PONE-D-26-55496 revision, Reviewer 1 items 19-21), generated from stored WP3 outputs only.

Fig 2 (R1-19): one x range for all panels; every partition-level difference drawn with its per-partition 95%
       patient-blocked interval (B = 2,000, planned); the partition mean with the post hoc partition-averaged
       interval (B = 10,000) in five-partition cohorts; the single-partition difference with its planned interval.
Fig 3 (R1-20): each distillation configuration identified by colour (alpha) and marker (T); entropy-matched
       counterparts drawn as larger open markers so that coinciding values stay visible; error bars = SD over the
       five partitions; every panel spans the same Macro F1 range (centred per cohort).
       Per-partition Macro F1 of every grid arm is recomputed from the stored test probabilities and checked
       against wp3_grid_test_f1.csv (cohort means) before plotting.
Fig 4 (R1-21): reliability curves of single configurations only (no fold-wise blends): TabPFN teacher, MLP hard
       labels, S(0.15), D(0.5, 1) and D(0.75, 4), the distillation configuration chosen most often over all
       cohorts (Table F in S1 Appendix); for reference, the tuned student (configuration chosen per outer fold, the
       model of Table 3) as a dashed line; 95% Wilson intervals per bin; a lower panel gives the record count of
       every bin. No temperature scaling (not part of the frozen analyses).
PLOS format as in v40: Arial, text >= 8 pt, width <= 7.5 in, TIFF RGB LZW 300 dpi; PDF/PNG copies for checking.

Usage (project root): python revizyon_v22/manuscript/v41_plos_revision/MANUSCRIPT_WORK/scripts_v41/make_figures_v41.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = HERE.parent                                   # MANUSCRIPT_WORK
ROOT = HERE.parents[3]                               # revizyon_v22
RES = ROOT / "results" / "wp3"
SUM = RES / "summary"
OUT_TIF = WORK / "v41"
OUT_CHK = WORK.parent / "INTERNAL_CHECKS" / "figures_v41"
DERIVED = RES / "summary_v41_figs"
_spec = importlib.util.spec_from_file_location("wp4", ROOT / "analysis/wp4_calibration_discrimination_subgroups.py")
wp4 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(wp4)

COHORTS = ["ptbxl_quota5000", "ptbxl_natural5000", "ptbxl_natural15160", "chapman_quota5000", "chapman_natural"]
LABEL = {"ptbxl_quota5000": "PTB-XL quota-5000", "ptbxl_natural5000": "PTB-XL natural-5000",
         "ptbxl_natural15160": "PTB-XL eligible-15,160", "chapman_quota5000": "Chapman quota-5000",
         "chapman_natural": "Chapman eligible-9,315"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"H": "#1baf7a", "S": "#eb6834", "D": "#2a78d6", "EM": "#6250d6", "teacher": "#6b6a66", "xgb": "#eb6834"}
MIN_PT, DPI = 8.0, 300
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(fig, name):
    for t in fig.findobj(Text):
        if t.get_text() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
    OUT_CHK.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_CHK / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    png = OUT_CHK / f"{name}.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    im = Image.open(png).convert("RGB")
    w_in, h_in = im.width / DPI, im.height / DPI
    assert 2.63 <= w_in <= 7.5 and h_in <= 8.75, (name, w_in, h_in)
    im.save(OUT_TIF / f"{name}.tif", compression="tiff_lzw", dpi=(DPI, DPI))
    print(f"{name}.tif  {im.width} x {im.height} px  ({w_in:.2f} x {h_in:.2f} in)")
    return {"px": [im.width, im.height], "in": [round(w_in, 2), round(h_in, 2)]}


# ------------------------------------------------------------------------------------------------------ Fig 2
def fig2():
    d = pd.read_csv(SUM / "wp3_contrasts_per_seed.csv")
    pool = pd.read_csv(SUM / "wp3_contrasts_pooled.csv")
    con = [("D_tuned - S_tuned", "(a) Tuned distillation −\ntuned uniform smoothing"),
           ("D_tuned - EM_tuned", "(b) Tuned distillation −\ntuned entropy-matched"),
           ("D_tuned - H", "(c) Tuned distillation −\nhard labels")]
    sub = d[d.contrast.isin([c for c, _ in con])]
    lo, hi = sub.d_macro_F1_lo.min(), sub.d_macro_F1_hi.max()
    pad = 0.05 * (hi - lo)
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 6.2), sharey=True, sharex=True)
    ys = np.arange(len(COHORTS))[::-1] * 1.0
    for ax, (key, title) in zip(axes, con):
        for y in ys[::2]:
            ax.axhspan(y - 0.5, y + 0.5, color="#f6f5f2", zorder=0, lw=0)
        for lrn, mk, s in [("mlp", "o", 1), ("xgb", "s", -1)]:
            col = COL["D"] if lrn == "mlp" else COL["xgb"]
            for y, c in zip(ys, COHORTS):
                g = d[(d.contrast == key) & (d.learner == lrn) & (d.cohort == c)].sort_values("seed")
                if len(g) == 1:
                    q = g.iloc[0]
                    ax.errorbar(q.d_macro_F1, y + s * 0.22, xerr=[[q.d_macro_F1 - q.d_macro_F1_lo], [q.d_macro_F1_hi - q.d_macro_F1]],
                                fmt=mk, ms=5, color=col, ecolor=col, elinewidth=1.6, capsize=0, zorder=3)
                    continue
                for i, (_, q) in enumerate(g.iterrows()):
                    yy = y + s * (0.17 + 0.065 * i)
                    ax.plot([q.d_macro_F1_lo, q.d_macro_F1_hi], [yy, yy], color=col, lw=0.6, alpha=0.75, zorder=2)
                    ax.scatter(q.d_macro_F1, yy, marker=mk, s=10, facecolor="white", edgecolor=col, linewidth=0.7, zorder=3)
                p = pool[(pool.contrast == key) & (pool.learner == lrn) & (pool.cohort == c)].iloc[0]
                assert abs(p.d_macro_F1 - g.d_macro_F1.mean()) < 1e-9
                ax.errorbar(p.d_macro_F1, y + s * 0.07, xerr=[[p.d_macro_F1 - p.d_macro_F1_lo], [p.d_macro_F1_hi - p.d_macro_F1]],
                            fmt=mk, ms=5, color=col, ecolor=col, elinewidth=1.6, capsize=0, zorder=4)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title, fontsize=MIN_PT, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("Difference in Macro F1 (pp)")
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(ys.min() - 0.55, ys.max() + 0.55)
    axes[0].set_yticks(ys, [f"{LABEL[c]}\n({d.query('cohort == @c').seed.nunique()} partition"
                            f"{'s' if c.endswith('5000') else ''})" for c in COHORTS])
    axes[0].tick_params(axis="y", length=0)
    h = [Line2D([], [], marker="o", color=COL["D"], ls="", ms=5, label="MLP student"),
         Line2D([], [], marker="s", color=COL["xgb"], ls="", ms=5, label="XGBoost student"),
         Line2D([], [], marker="o", mfc="white", mec=INK2, color=INK2, lw=0.6, ms=4,
                label="One partition, 95% interval (B = 2,000)"),
         Line2D([], [], marker="o", color=INK2, lw=1.6, ms=5,
                label="Mean of 5 partitions, post hoc partition-averaged 95% interval (B = 10,000);\n"
                      "single-partition cohorts: difference, 95% interval (B = 2,000)")]
    fig.legend(handles=h, frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.08), ncol=2, fontsize=MIN_PT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, "Fig2")


# ------------------------------------------------------------------------------------------------------ Fig 3
def grid_per_seed() -> pd.DataFrame:
    rows = []
    for c in COHORTS:
        for f in sorted((RES / c).glob("seed*_mlp.npz")):
            z = np.load(f, allow_pickle=True)
            y = (z["y"] if "y" in z.files else z["Y"]).astype(int); seed = int(f.name[4:6])
            for arm in z["arms"]:
                rows.append({"cohort": c, "seed": seed, "arm": str(arm),
                             "test_macro_F1": wp4.metrics(y, z[f"mlp_{arm}"].astype(np.float64))["macro_F1"]})
    df = pd.DataFrame(rows)
    ref = pd.read_csv(SUM / "wp3_grid_test_f1.csv").query("learner == 'mlp'")
    chk = df.groupby(["cohort", "arm"]).test_macro_F1.mean().reset_index().merge(ref, on=["cohort", "arm"],
                                                                                   suffixes=("", "_ref"))
    assert len(chk) == len(ref) == 31 * 5
    diff = float((chk.test_macro_F1 - chk.test_macro_F1_ref).abs().max())
    assert diff < 1e-9, diff
    DERIVED.mkdir(parents=True, exist_ok=True)
    df.to_csv(DERIVED / "grid_test_f1_per_seed_mlp.csv", index=False)
    return df, diff


def fig3():
    per, diff = grid_per_seed()
    ref = pd.read_csv(SUM / "wp3_grid_test_f1.csv").query("learner == 'mlp'")
    stat = per.groupby(["cohort", "arm"]).test_macro_F1.agg(["mean", "std", "count"]).reset_index()
    stat = stat.merge(ref[["cohort", "arm", "target_mean_entropy"]], on=["cohort", "arm"])
    alphas = ["0.25", "0.50", "0.75", "1.00"]
    acol = dict(zip(alphas, ["#86b6ec", "#4f8fdc", "#2a6fc9", "#123f80"]))   # audit: darker alpha = 0.25 for contrast
    tmk = {"1": "o", "2": "^", "4": "s"}
    span = max((g["mean"] + g["std"].fillna(0)).max() - (g["mean"] - g["std"].fillna(0)).min()
               for _, g in stat.groupby("cohort"))
    span = np.ceil((span + 0.3) * 2) / 2
    fig, axs = plt.subplots(3, 2, figsize=(7.3, 8.4))
    axes = axs.ravel()[:5]
    for ax, c, letter in zip(axes, COHORTS, "abcde"):
        h = stat[stat.cohort == c].set_index("arm")
        eb = dict(capsize=1.5, elinewidth=0.6, lw=0)
        s = h[h.index.str.startswith("S_")].sort_values("target_mean_entropy")
        ax.plot(s.target_mean_entropy, s["mean"], "-", color=COL["S"], lw=1.0, zorder=2)
        ax.errorbar(s.target_mean_entropy, s["mean"], yerr=s["std"], fmt="s", ms=3.5, color=COL["S"], **eb, zorder=3)
        hh = h.loc["H"]
        ax.errorbar(hh.target_mean_entropy, hh["mean"], yerr=hh["std"], fmt="D", ms=4, color=COL["H"], **eb, zorder=3)
        for a in alphas:
            for t, mk in tmk.items():
                dd, em = h.loc[f"D_a{a}_T{t}"], h.loc[f"EM_a{a}_T{t}"]
                x = dd.target_mean_entropy
                ax.errorbar(x, em["mean"], yerr=em["std"], fmt=mk, ms=7, mfc="none", mec=COL["EM"], mew=0.9,
                            ecolor=COL["EM"], **eb, zorder=4)
                ax.errorbar(x, dd["mean"], yerr=dd["std"], fmt=mk, ms=4.2, color=acol[a], mec="white", mew=0.3,
                            ecolor=acol[a], **eb, zorder=5)
        mid = 0.5 * ((h["mean"] + h["std"].fillna(0)).max() + (h["mean"] - h["std"].fillna(0)).min())
        ax.set_ylim(mid - span / 2, mid + span / 2)
        n = int(h["count"].iloc[0])
        ax.set_title(f"({letter}) {LABEL[c]} ({n} partition{'s' if n > 1 else ''})", fontsize=MIN_PT, loc="left", color=INK)
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_xlabel("Mean target entropy (nats)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Outer-test Macro F1 (%)")
    leg = axs[2, 1]; leg.set_axis_off()
    hd = [Line2D([], [], marker="D", color=COL["H"], ls="", ms=4, label="Hard labels H"),
          Line2D([], [], marker="s", color=COL["S"], ls="-", lw=1.0, ms=3.5, label="Uniform smoothing S(ε), ε = 0.05–0.30"),
          *[Line2D([], [], marker="o", color=acol[a], ls="", ms=5, label=f"Distillation D(α, T), α = {float(a):g}") for a in alphas],
          *[Line2D([], [], marker=mk, color=INK2, ls="", ms=5, label=f"T = {t}") for t, mk in tmk.items()],
          Line2D([], [], marker="o", mfc="none", mec=COL["EM"], ls="", ms=7, label="Entropy-matched EM(α, T)\n(same marker as its D)")]
    leg.legend(handles=hd, frameon=False, fontsize=MIN_PT, loc="center left", alignment="left",
               title=f"MLP student; mean over partitions,\nerror bars ± SD over partitions.\nEvery panel spans {span:.1f} pp.",
               title_fontsize=MIN_PT)
    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    out = save(fig, "Fig3")
    out.update({"per_partition_vs_stored_cohort_mean_max_abs_diff": diff, "y_span_pp": float(span)})
    return out


# ------------------------------------------------------------------------------------------------------ Fig 4
def wilson(k, n, z=1.959963984540054):
    p = k / n; den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def fig4():
    models = [("TabPFN teacher", "teacher_tabpfn", COL["teacher"], "D"), ("MLP, hard labels", "mlp_H", COL["H"], "^"),
              ("MLP, S(0.15)", "mlp_S_e0.15", COL["S"], "s"), ("MLP, D(0.5, 1)", "mlp_D_a0.50_T1", COL["D"], "o"),
              ("MLP, D(0.75, 4)", "mlp_D_a0.75_T4", COL["EM"], "v"),
              ("MLP, tuned D (chosen per fold)", "mlp_D_tuned", "#0b0b0b", "")]
    sys.path.insert(0, str(ROOT / "wp3"))
    import wp3_secondary as S  # noqa: E402
    sel = pd.read_csv(SUM / "wp3_selected_configs.csv").query("learner == 'mlp' and family == 'D'")
    top = sel.groupby("arm").times_selected.sum().sort_values(ascending=False)
    assert top.index[0] == "D_a0.75_T4" and top.iloc[0] > top.iloc[1], top.head()
    nb = wp4.N_BINS
    fig, axs = plt.subplots(2, 2, figsize=(7.3, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.25]})
    info = {}
    lows = []   # audit fix (PAPER-007): y axis must include every Wilson lower bound
    for j, c in enumerate(["ptbxl_natural15160", "chapman_natural"]):
        z = dict(np.load(RES / c / "seed42_mlp.npz", allow_pickle=True))
        y = (z["y"] if "y" in z else z["Y"]).astype(int)
        y2, _, rep = S.cohort_models(c, 42)          # tuned student: configuration chosen per outer fold (as in Table 3)
        assert np.array_equal(y, y2)
        z["mlp_D_tuned"] = rep["MLP distil (tuned)"]
        ax, axh = axs[0, j], axs[1, j]
        for k, (name, key, col, mk) in enumerate(models):
            p = z[key].astype(np.float64)
            conf = p.max(1); corr = (p.argmax(1) == y).astype(float)
            b = np.minimum((conf * nb).astype(int), nb - 1)
            n_b = np.bincount(b, minlength=nb); k_b = np.bincount(b, weights=corr, minlength=nb)
            m_b = np.bincount(b, weights=conf, minlength=nb) / np.maximum(n_b, 1)
            show = n_b >= 30
            lo, hi = wilson(k_b[show], n_b[show])
            lows.append(lo.min())
            ece = 100 * wp4.top_label_ece(y, p)
            info[f"{c}/{key}"] = {"ECE": ece, "bins_shown": int(show.sum()), "n": int(len(y))}
            dx = (k - 2.5) * 0.004
            ls = "--" if key == "mlp_D_tuned" else "-"
            ax.errorbar(m_b[show] + dx, (k_b / np.maximum(n_b, 1))[show], yerr=[(k_b / np.maximum(n_b, 1))[show] - lo, hi - (k_b / np.maximum(n_b, 1))[show]],
                        fmt=mk, ls=ls, color=col, ms=3.6, lw=1.2, elinewidth=0.7, capsize=0, label=name)
            centers = (np.arange(nb) + 0.5) / nb
            axh.step(centers, np.where(n_b > 0, n_b, np.nan), where="mid", color=col, lw=1.0, ls=ls)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls="--")
        ax.set_xlim(0.2, 1)
        ax.set_title(f"({'ab'[j]}) {LABEL[c]} (N = {len(y):,})", fontsize=MIN_PT, loc="left", color=INK)
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        axh.set_yscale("log"); axh.axhline(30, color=INK2, lw=0.6, ls=":")
        axh.set_xlabel("Mean top-label confidence (15 equal-width bins)")
        axh.grid(color=GRID, lw=0.5); axh.set_axisbelow(True)
    ymin = min(0.2, np.floor((min(lows) - 0.02) * 20) / 20)
    for ax in axs[0]:
        ax.set_ylim(ymin, 1)
    assert min(lows) > ymin
    hs, _ = axs[0, 0].get_legend_handles_labels()
    labs = [f"{name} (ECE {info['ptbxl_natural15160/' + key]['ECE']:.2f}% / {info['chapman_natural/' + key]['ECE']:.2f}%)"
            for name, key, _, _ in models]
    fig.legend(hs, labs, frameon=False, fontsize=MIN_PT, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               title="ECE in panel (a) / panel (b)", title_fontsize=MIN_PT)
    axs[0, 0].set_ylabel("Observed accuracy (95% Wilson interval)")
    axs[1, 0].set_ylabel("Records per bin")
    fig.tight_layout(h_pad=0.6, w_pad=1.2)
    out = save(fig, "Fig4")
    out.update({"y_min": float(ymin), "min_wilson_lo": float(min(lows)), "models": info, "most_selected_D": {k: int(v) for k, v in top.head(3).items()}})
    return out


if __name__ == "__main__":
    log = {"script_sha256": sha(Path(__file__)),
           "inputs_sha256": {f.name: sha(f) for f in (SUM / "wp3_contrasts_per_seed.csv", SUM / "wp3_contrasts_pooled.csv",
                                                       SUM / "wp3_grid_test_f1.csv", SUM / "wp3_selected_configs.csv")},
           "Fig2": fig2(), "Fig3": fig3(), "Fig4": fig4()}
    json.dump(log, open(OUT_CHK / "run_info.json", "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in log.items() if k.startswith("Fig")}, indent=1, default=float)[:1500])
