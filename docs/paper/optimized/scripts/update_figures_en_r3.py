# -*- coding: utf-8 -*-
"""Regenerate Fig 4, Fig 5, and Fig 6 (files fig3/fig4/fig5) for the third revision.

Changes against the second revision: panel 4a adds the peak-referred temporal features; panel 5b uses the
cross-fitted residuals of revision_r3.json; panel 6a no longer prints binomial thresholds. 300 DPI,
colorblind-safe palette.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[4]
TS = REPO / "results" / "timing_study"
R2E = json.loads((TS / "revision_r2.json").read_text(encoding="utf-8"))["env"]["summary"]
OUT = REPO / "docs" / "paper" / "optimized" / "figures_en"

C_BLUE = "#2a78d6"
C_ORANGE = "#eb6834"
C_TEAL = "#1baf7a"
C_VIOLET = "#4a3aa7"
INK_PRI = "#0b0b0b"
INK_SEC = "#52514e"
INK_MUTED = "#76746f"
GRID = "#e5e4de"
AXIS = "#b8b6ae"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": INK_SEC,
    "ytick.color": INK_SEC,
    "text.color": INK_PRI,
    "axes.labelcolor": INK_PRI,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#dcdbd4",
    "legend.fontsize": 7.2,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "savefig.dpi": 300,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def boot_ci(vals, seed=0):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (10000, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def panel_label(ax, text, x=-0.16, y=1.12):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=INK_PRI)


def make_fig3_r1():
    t1 = json.loads((TS / "t1.json").read_text(encoding="utf-8"))
    t3 = json.loads((TS / "t3.json").read_text(encoding="utf-8"))
    r1 = json.loads((TS / "revision_r1.json").read_text(encoding="utf-8"))
    t2c = r1["t2_clean"]["subjects"]
    t3r = r1["t3c_reg"]["subjects"]
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(1, 3, figsize=(10.9, 4.05))
    plt.subplots_adjust(left=0.062, right=0.985, top=0.85, bottom=0.20, wspace=0.31)
    rng = np.random.default_rng(7)

    # (a) Clean T2 deduplicated timing vs loudness ablation
    ax = axes[0]
    p1 = [r["P1"]["ba"] for r in t1]
    dur1 = [r["dur1"] for r in t2c]
    loud2 = [r["loud2"] for r in t2c]
    pure21 = [r["pure21"] for r in t2c]
    r3e = json.loads((TS / "revision_r3.json").read_text(encoding="utf-8"))["envelope"]["subjects"]
    pk15 = [r["peak_15"]["ba"] for r in r3e]
    both23 = [r["both23"] for r in t2c]
    p_m1 = [r["pure21_minus1"] for r in t2c]
    p_p1 = [r["pure21_plus1"] for r in t2c]
    groups = [
        ("EEG\n(30-d)", p1, C_BLUE, 0.85),
        ("Mean\nduration", dur1, C_TEAL, 0.85),
        ("Loudness\n(2-d)", loud2, C_VIOLET, 0.85),
        ("Temporal\nfloor-ref.", pure21, C_ORANGE, 0.90),
        ("Temporal\npeak-ref.", pk15, "#c8461c", 0.90),
        ("Temporal\n+ loud.", both23, C_ORANGE, 0.62),
        ("Floor\n−1 dB", p_m1, C_ORANGE, 0.40),
        ("Floor\n+1 dB", p_p1, C_ORANGE, 0.40),
    ]
    for i, (lbl, vals, col, alp) in enumerate(groups):
        m, lo, hi = boot_ci(vals)
        ax.bar(i, m, width=0.62, color=col, alpha=alp, edgecolor="#ffffff", lw=0.7, zorder=2)
        jit = rng.uniform(-0.14, 0.14, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=10, color=INK_PRI, alpha=0.26, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.15, capsize=2.2, zorder=4)
        ax.text(i, hi + 0.017, f"{m:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK_PRI)
    ax.axhline(chance, color=INK_SEC, lw=0.9, ls="--", zorder=1)
    ax.text(7.45, chance + 0.008, "Chance", ha="right", va="bottom", fontsize=6.5, color=INK_SEC)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.0)
    ax.set_ylim(0.08, 0.80)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Temporal features vs. loudness ablation", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "a", x=-0.16, y=1.12)

    # (b) T3a Single-trial EEG-envelope correlation
    ax = axes[1]
    chs = ["F3", "F4", "C3", "C4", "P3", "P4"]
    mis_f3 = [r["r_mis_median"]["F3"] for r in t3]
    shf_f3 = [r["r_shift_median"]["F3"] for r in t3]
    labels_b = chs + ["F3\nmism.", "F3\nshift"]
    all_v = [[r["r_median"][c] for r in t3] for c in chs] + [mis_f3, shf_f3]
    cols_b = [C_BLUE, C_BLUE, C_VIOLET, C_VIOLET, C_TEAL, C_TEAL, "#9a9891", "#b8b6ae"]
    for i, (vals, col) in enumerate(zip(all_v, cols_b)):
        med = np.median(vals)
        p25, p75 = np.percentile(vals, [25, 75])
        ax.bar(i, med, width=0.58, color=col, alpha=0.82, edgecolor="#ffffff", lw=0.7, zorder=2)
        jit = rng.uniform(-0.14, 0.14, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=10, color=INK_PRI, alpha=0.28, linewidths=0, zorder=3)
        ax.errorbar(i, med, yerr=[[med - p25], [p75 - med]], fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.2, zorder=4)
    ax.axhline(0.0, color=INK_PRI, lw=0.8, zorder=1)
    ax.axvline(5.5, color=AXIS, lw=0.8, ls=":", zorder=1)
    _hp = max(t["p_holm_within_measure"] for t in R2E["tests_F3F4_holm_within_measure"]["volt|rms"]
               if t["null"] == "mis")
    ax.text(7.4, -0.268, "F3/F4 vs. mismatch:\ntwo-sided Holm p ≤ " + f"{_hp:.3f}" + "\n(sustained negative\nslow potential)",
            fontsize=6.4, color=INK_SEC, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=AXIS, lw=0.6))
    ax.set_xticks(range(len(labels_b)))
    ax.set_xticklabels(labels_b, fontsize=6.9)
    ax.set_ylim(-0.28, 0.10)
    ax.set_ylabel("Median single-trial r (8 Hz LP)")
    ax.set_title("Single-trial EEG–envelope correlation", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.18, y=1.12)

    # (c) T3c Duration prediction ΔR²: PCA+Nested-Ridge vs Frozen overfitted Ridge
    ax = axes[2]
    wins = ["win1", "win2", "win3", "win4"]
    w_lbls = ["W1\n(0.70–1.75)", "W2\n(1.50–2.55)", "W3\n(2.30–3.35)", "W4\n(3.10–4.00)"]
    x = np.arange(4)
    w_bar = 0.34
    for i, wk in enumerate(wins):
        d_froz = [r["dur_r2"][wk]["r2"] - r["dur_r2"][wk]["null_mean"] for r in t3]
        d_pca = [r["pca_nested_ridge"][wk]["delta"] for r in t3r]
        mf, lof, hif = boot_ci(d_froz)
        mp, lop, hip = boot_ci(d_pca)
        ax.bar(i - w_bar / 2, mf, width=w_bar * 0.90, color="#b8b6ae", alpha=0.75, edgecolor="#ffffff", lw=0.6,
               label="Raw-waveform Ridge (α=10, R² ≈ −0.88)" if i == 0 else None, zorder=2)
        ax.errorbar(i - w_bar / 2, mf, yerr=[[mf - lof], [hif - mf]], fmt="none", ecolor=INK_SEC, elinewidth=1.0, capsize=2.0, zorder=3)
        ax.bar(i + w_bar / 2, mp, width=w_bar * 0.90, color=C_TEAL, alpha=0.88, edgecolor="#ffffff", lw=0.6,
               label="PCA + Nested-CV Ridge (R² ≈ −0.10)" if i == 0 else None, zorder=2)
        ax.errorbar(i + w_bar / 2, mp, yerr=[[mp - lop], [hip - mp]], fmt="none", ecolor=INK_PRI, elinewidth=1.15, capsize=2.2, zorder=3)
        ax.text(i + w_bar / 2, hip + 0.015, f"{mp:+.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_TEAL)
    ax.axhline(0.0, color=INK_PRI, lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(w_lbls, fontsize=6.7)
    ax.set_ylim(-0.18, 0.42)
    ax.set_ylabel("Out-of-fold ΔR² (observed − null)")
    ax.set_title("Duration prediction w/ regularization control", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=6.3)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "c", x=-0.18, y=1.12)

    fig.savefig(OUT / "fig3_timing_and_tracking.png", dpi=300)
    plt.close(fig)
    print("Updated fig3_timing_and_tracking.png")


def make_fig4_r1():
    t4 = json.loads((TS / "t4.json").read_text(encoding="utf-8"))
    r2m = json.loads((TS / "revision_r2.json").read_text(encoding="utf-8"))["match"]["summary"]
    r1 = json.loads((TS / "revision_r1.json").read_text(encoding="utf-8"))
    t4n = r1["t4_nonlin"]["subjects"]
    r3c = json.loads((TS / "revision_r3.json").read_text(encoding="utf-8"))
    rc = r3c["residcf"]["subjects"]
    rec = r3c["recover"]["summary"]["floor"]           # reading of the procedure on the real design
    subs = sorted(t4["subjects"].keys())
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))
    plt.subplots_adjust(left=0.085, right=0.975, top=0.92, bottom=0.09, hspace=0.40, wspace=0.30)
    rng = np.random.default_rng(11)

    # (a) Word-pair separability Spearman rho
    ax = axes[0, 0]
    rhos = np.array([t4["subjects"][s]["pairs"]["rho"] for s in subs])
    idx = np.argsort(rhos)
    cols = [C_BLUE if r > 0 else C_ORANGE for r in rhos[idx]]
    ax.barh(range(15), rhos[idx], height=0.65, color=cols, alpha=0.82, edgecolor="#ffffff", lw=0.6, zorder=2)
    ax.axvline(0.0, color=INK_PRI, lw=0.9, zorder=3)
    m_rho, lo_rho, hi_rho = boot_ci(rhos)
    ax.axvline(m_rho, color=C_BLUE, lw=1.2, ls="--", zorder=4)
    ax.text(0.70, 1.0, f"Mean ρ = {m_rho:.3f}\n95% CI [{lo_rho:.3f}, {hi_rho:.3f}]\n9/15 positive\nWilcoxon p = 0.165",
            ha="right", va="bottom", fontsize=7.1, bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_yticks(range(15))
    ax.set_yticklabels([subs[i] for i in idx], fontsize=7.2)
    ax.set_xlim(-0.45, 0.78)
    ax.set_xlabel("Spearman ρ (EEG vs. timing word-pair BA)")
    ax.set_title("Test (i): Word-pair separability correlation", loc="left", pad=5)
    style_ax(ax, grid_axis="x")
    panel_label(ax, "a", x=-0.16, y=1.09)

    # (b) Test (ii): EEG decoding after residualization, next to what the procedure reads on the real design
    ax = axes[0, 1]
    res_specs = [
        ("Raw\nEEG", [r["raw_all"]["ba"] for r in rc], C_BLUE, None),
        ("T.−21\nα=10", [r["pure21_ridge_fixed10"]["ba"] for r in rc], C_TEAL, "ridge_fixed10"),
        ("T.−21\nnested", [r["pure21_ridge_nested"]["ba"] for r in rc], C_TEAL, "ridge_nested"),
        ("T.−21\nRF", [r["pure21_rf_nonlin"]["ba"] for r in rc], C_VIOLET, "rf_nonlin"),
        ("T.−21\nKRR", [r["pure21_krr_rbf_nested"]["ba"] for r in rc], C_VIOLET, "krr_rbf_nested"),
        ("T.+L.\nα=10", [r["both23_ridge_fixed10"]["ba"] for r in rc], C_ORANGE, None),
        ("T.+L.\nnested", [r["both23_ridge_nested"]["ba"] for r in rc], C_ORANGE, None),
        ("T.+L.\nRF", [r["both23_rf_nonlin"]["ba"] for r in rc], C_ORANGE, None),
        ("T.+L.\nKRR", [r["both23_krr_rbf_nested"]["ba"] for r in rc], C_ORANGE, None),
    ]
    for i, (lbl, vals, col, sim) in enumerate(res_specs):
        m, lo, hi = boot_ci(vals)
        ax.bar(i, m, width=0.62, color=col, alpha=0.82, edgecolor="#ffffff", lw=0.7, zorder=2)
        jit = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=8, color=INK_PRI, alpha=0.22, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.15, capsize=2.2, zorder=4)
        ax.text(i, hi + 0.012, f"{m:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=INK_PRI)
        if sim and sim in rec:                       # calibrated residualizers only
            ns = float(np.mean([rec[sim][n]["reading_without_signal_crossfitted"] for n in ("white", "eeg")]))
            it = float(np.mean([rec[sim][n]["reading_if_signal_intact_crossfitted"] for n in ("white", "eeg")]))
            ax.scatter([i - 0.19], [ns], marker="D", s=24, color=INK_PRI, zorder=6, edgecolors="#ffffff", linewidths=0.5)
            ax.scatter([i + 0.19], [it], marker="D", s=24, facecolors="#ffffff", edgecolors=INK_PRI, linewidths=0.9,
                       zorder=6)
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(8.45, chance + 0.006, "Chance (0.167)", ha="right", va="bottom", fontsize=6.6, color=INK_SEC)
    ax.scatter([], [], marker="D", s=24, color=INK_PRI, label="no EEG class signal (simulated)")
    ax.scatter([], [], marker="D", s=24, facecolors="#ffffff", edgecolors=INK_PRI, linewidths=0.9,
               label="signal as decodable as raw EEG (simulated)")
    ax.legend(loc="upper left", fontsize=6.0, borderpad=0.3, handlelength=1.0)
    ax.set_xticks(range(len(res_specs)))
    ax.set_xticklabels([s[0] for s in res_specs], fontsize=6.2)
    ax.set_ylim(0.08, 0.50)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Test (ii): EEG decoding after residualization", loc="left", pad=5)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.15, y=1.09)

    # (c) Typicality stratification (n = 14)
    ax = axes[1, 0]
    nf = [(t4["subjects"][s]["typicality"]["near"], t4["subjects"][s]["typicality"]["far"])
          for s in subs if "near" in t4["subjects"][s]["typicality"] and "far" in t4["subjects"][s]["typicality"]]
    near = np.array([x[0] for x in nf])
    far = np.array([x[1] for x in nf])
    for a, b in nf:
        ax.plot([0, 1], [a, b], color=INK_MUTED, alpha=0.35, lw=1.0, zorder=2)
        ax.scatter([0, 1], [a, b], color=[C_BLUE, C_VIOLET], s=22, alpha=0.75, zorder=3, edgecolors="#ffffff", linewidths=0.5)
    mn, lon, hin = boot_ci(near)
    mf, lof, hif = boot_ci(far)
    ax.errorbar([-0.14], [mn], yerr=[[mn - lon], [hin - mn]], fmt="o", color=C_BLUE, ms=6.5, elinewidth=1.6, capsize=3.5, zorder=5)
    ax.errorbar([1.14], [mf], yerr=[[mf - lof], [hif - mf]], fmt="s", color=C_VIOLET, ms=6.5, elinewidth=1.6, capsize=3.5, zorder=5)
    ax.text(-0.14, hin + 0.018, f"{mn:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    ax.text(1.14, hif + 0.018, f"{mf:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_VIOLET)
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(0.5, 0.51, "n = 14 valid subjects\nΔ = +0.005, Wilcoxon p = 0.903",
            ha="center", va="top", fontsize=7.1, bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.08, 0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Temporally typical\n(near class centroid)", "Temporally atypical\n(far from centroid)"])
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Test (iv): Temporal typicality stratification", loc="left", pad=5)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "c", x=-0.16, y=1.09)

    # (d) Multimodal fusion on the matched clean trials (as in Section 3.3, Table 3 and Fig. 2d)
    ax = axes[1, 1]
    mt = r3c["matchnull"]["subjects"]
    p1v = [r["eeg"] for r in mt]
    pu_o = [r["timing"] for r in mt]
    pu_c = [r["fused"] for r in mt]
    # bars and labels read the same summary values as the text; the dots are the subject values
    series = [
        ("EEG only\n(30-d)", p1v, r2m["eeg"], C_BLUE),
        ("Temporal\nfeatures (21-d)", pu_o, r2m["timing"], C_ORANGE),
        ("EEG + temporal\nfeatures (51-d)", pu_c, r2m["fused"], C_VIOLET),
    ]
    for i, (lbl, vals, summ, col) in enumerate(series):
        m, lo, hi = summ["mean"], summ["ci"][0], summ["ci"][1]
        ax.bar(i, m, width=0.52, color=col, alpha=0.84, edgecolor="#ffffff", lw=0.8, zorder=2)
        jit = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=13, color=INK_PRI, alpha=0.28, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.25, capsize=2.8, zorder=4)
        ax.text(i, hi + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=INK_PRI)
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(-0.35, 0.635, f"EEG + temporal features vs. temporal features (matched clean trials):\nΔ = {r2m['fused_minus_timing']['mean_diff']:+.3f}, Wilcoxon p = {r2m['fused_minus_timing']['p_wilcoxon']:.3f}\n(no detectable gain from adding EEG)",
            ha="left", va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([s[0] for s in series], fontsize=7.4)
    ax.set_ylim(0.08, 0.66)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Test (v): Multimodal EEG + temporal features (matched clean trials)", loc="left", pad=5)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "d", x=-0.15, y=1.09)

    fig.savefig(OUT / "fig4_timing_control_tests.png", dpi=300)
    plt.close(fig)
    print("Updated fig4_timing_control_tests.png")


def make_fig5_r1():
    t7 = json.loads((TS / "t7.json").read_text(encoding="utf-8"))
    r1 = json.loads((TS / "revision_r1.json").read_text(encoding="utf-8"))
    t7m = r1["t7_multi"]["subjects"]
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.45), gridspec_kw={"width_ratios": [1.35, 1.15]})
    plt.subplots_adjust(left=0.068, right=0.98, top=0.86, bottom=0.18, wspace=0.24)

    # (a) Per-subject dumbbell (frozen Log-BP + LR)
    ax = axes[0]
    subs = [r["subject"] for r in t7]
    ov = np.array([r["ba_overt_cv"] for r in t7])
    tr = np.array([r["ba_transfer"] for r in t7])
    n_sig = json.loads((TS / "revision_r2.json").read_text(encoding="utf-8"))["perm"]["summary"]["xfer"]["logbp_raw"]["n_subject_sig"]
    x = np.arange(len(subs))
    for i in range(len(subs)):
        ax.plot([x[i], x[i]], [tr[i], ov[i]], color=AXIS, lw=1.25, zorder=1)
    ax.scatter(x, ov, color=C_BLUE, s=40, marker="o", edgecolors="#ffffff", linewidths=0.7, zorder=4,
               label=f"Within-overt CV (mean {ov.mean():.3f})")
    ax.scatter(x, tr, color=C_ORANGE, s=40, marker="s", edgecolors="#ffffff", linewidths=0.7, zorder=4,
               label=f"Overt → imagined transfer (mean {tr.mean():.3f})")
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1, label="Chance (0.167)")
    ax.text(0.03, 0.505, f"{n_sig}/15 subjects with permutation p < 0.05",
            ha="left", va="top", fontsize=6.6, color=INK_SEC)
    ax.set_xticks(x)
    ax.set_xticklabels(subs, fontsize=7.4)
    ax.set_ylim(0.07, 0.52)
    ax.set_xlabel("Subject (median row distance = 7 rows)")
    ax.set_ylabel("Balanced accuracy (6-class words)")
    ax.set_title("Per-subject Log-BP + L2-LR transfer", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=6.9)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "a", x=-0.11, y=1.10)

    # (b) 6-Pipeline Domain Alignment, Riemannian Geometry & Deep Learning Transfer Benchmark
    ax = axes[1]
    pipes = [
        ("logbp_raw", "Log-BP\nRaw"),
        ("logbp_talign", "Log-BP\n+ Z-Align"),
        ("ts_raw", "Riem. TS\nRaw"),
        ("ts_ea", "Riem. TS\n+ EA"),
        ("fbts_ea", "FB-TS\n+ EA"),
        ("eegnet_ea", "EEGNet\n+ EA"),
    ]
    x2 = np.arange(len(pipes))
    w = 0.35
    for i, (pk, lbl) in enumerate(pipes):
        ov_v = [r[pk]["overt_cv"] for r in t7m]
        tr_v = [r[pk]["transfer"] for r in t7m]
        mo, loo, hio = boot_ci(ov_v)
        mt, lot, hit = boot_ci(tr_v)
        ax.bar(i - w / 2, mo, width=w * 0.90, color=C_BLUE, alpha=0.86, edgecolor="#ffffff", lw=0.6,
               label="Within-overt blocked CV" if i == 0 else None, zorder=2)
        ax.errorbar(i - w / 2, mo, yerr=[[mo - loo], [hio - mo]], fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.2, zorder=3)
        ax.text(i - w / 2, hio + 0.010, f"{mo:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLUE)

        ax.bar(i + w / 2, mt, width=w * 0.90, color=C_ORANGE, alpha=0.86, edgecolor="#ffffff", lw=0.6,
               label="Overt → imagined transfer" if i == 0 else None, zorder=2)
        ax.errorbar(i + w / 2, mt, yerr=[[mt - lot], [hit - mt]], fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.2, zorder=3)
        ax.text(i + w / 2, hit + 0.010, f"{mt:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_ORANGE)

    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(-0.48, chance - 0.012, "Chance (0.167)", ha="left", va="top", fontsize=6.5, color=INK_SEC,
            bbox=dict(boxstyle="round,pad=0.15", fc="#ffffff", ec="none", alpha=0.85))
    ax.text(2.5, 0.425, "No detectable transfer (all p ≥ 0.13 vs. chance;\nall six equivalent to chance within ±0.03)",
            ha="center", va="top", fontsize=6.8, bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec=AXIS, lw=0.6))
    ax.set_xticks(x2)
    ax.set_xticklabels([p[1] for p in pipes], fontsize=6.9)
    ax.set_ylim(0.08, 0.48)
    ax.set_xlabel("Decoding & unsupervised alignment pipeline")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Multi-pipeline transfer & alignment benchmark", loc="left", pad=6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.00), fontsize=6.7)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.14, y=1.10)

    fig.savefig(OUT / "fig5_overt_to_imagined_transfer.png", dpi=300)
    plt.close(fig)
    print("Updated fig5_overt_to_imagined_transfer.png")


if __name__ == "__main__":
    make_fig3_r1()
    make_fig4_r1()
    make_fig5_r1()
    print("Fig 4-6 (files fig3-5) regenerated for the third revision.")
