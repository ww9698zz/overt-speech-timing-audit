# -*- coding: utf-8 -*-
"""Fig 7 (third revision, post hoc): temporal structure of the audio envelope and overt EEG decoding.

(a) Decoding of the 21 temporal features along the detector threshold, referred to the noise floor
    (on/off 4/2 .. 15/13 dB) and to each trial's own peak level (10 .. 25 dB below it).
(b) Overt EEG decoding before and after cross-fitted residualization on the
    floor-referred detector, the peak-referred detector, and the peak-referred detector with loudness; diamonds
    mark what the same procedure reads on the real design without any EEG class signal and with a signal as
    decodable as the raw EEG.
All numbers come from results/timing_study/revision_r3.json. 300 DPI, colorblind-safe palette.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[4]
TS = REPO / "results" / "timing_study"
OUT = REPO / "docs" / "paper" / "optimized" / "figures_en"
R3 = json.loads((TS / "revision_r3.json").read_text(encoding="utf-8"))

C_BLUE = "#2a78d6"
C_ORANGE = "#eb6834"
C_RED = "#c8461c"
C_TEAL = "#1baf7a"
C_VIOLET = "#4a3aa7"
C_GREY = "#9a9891"
C_BROWN = "#8a6d3b"
INK_PRI = "#0b0b0b"
INK_SEC = "#52514e"
GRID = "#e5e4de"
AXIS = "#b8b6ae"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8.5,
    "axes.titlesize": 9.3, "axes.titleweight": "bold", "axes.labelsize": 8.5, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "xtick.color": INK_SEC, "ytick.color": INK_SEC, "text.color": INK_PRI,
    "axes.labelcolor": INK_PRI, "legend.frameon": True, "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#dcdbd4", "legend.fontsize": 7.0, "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff", "savefig.dpi": 300,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linestyle="-", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def boot_ci(vals, seed=0):
    v = np.asarray(vals, float)
    idx = np.random.default_rng(seed).integers(0, len(v), (10000, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def panel_label(ax, text, x=-0.13, y=1.10):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color=INK_PRI)


def sweep_curve(subjects, key_fmt, levels):
    """Mean balanced accuracy and 95% CI at every level of a sweep."""
    ms, los, his = [], [], []
    for lv in levels:
        m, lo, hi = boot_ci([r[key_fmt(lv)]["ba"] for r in subjects])
        ms.append(m)
        los.append(m - lo)
        his.append(hi - m)
    return np.array(ms), np.array([los, his])


def panel_sweep(ax, subjects, summary):
    chance = 1 / 6
    fl = summary["sweep_floor_on_off"]
    # the two sweeps are drawn side by side on a categorical axis: the floor-referred thresholds first, then the
    # peak-referred reference levels, then the EEG on the same trials
    xf = np.arange(len(fl), dtype=float)
    mf, ef = sweep_curve(subjects, lambda lv: f"floor_{lv[0]}_{lv[1]}", fl)
    xp = np.arange(len(fl) + 1.6, len(fl) + 1.6 + len(summary["sweep_peak_db"]))
    mp, ep = sweep_curve(subjects, lambda lv: f"peak_{int(lv)}", summary["sweep_peak_db"])
    x_eeg = float(xp[-1] + 1.6)
    m_eeg, lo_e, hi_e = boot_ci([r["eeg_clean"]["ba"] for r in subjects])
    ax.axhspan(chance - 0.03, chance + 0.03, color=INK_SEC, alpha=0.10, lw=0, zorder=0)
    ax.axhline(chance, color=INK_SEC, lw=0.9, ls="--", zorder=1)
    ax.errorbar(xf, mf, yerr=ef, color=C_ORANGE, marker="o", ms=4.5, lw=1.5, capsize=2.5, zorder=3,
                label="Threshold referred to the noise floor (on-set level, dB)")
    ax.errorbar(xp, mp, yerr=ep, color=C_RED, marker="o", ms=4.5, lw=1.5, capsize=2.5, zorder=3,
                label="Threshold referred to the trial's peak (dB below peak)")
    ax.errorbar([x_eeg], [m_eeg], yerr=[[m_eeg - lo_e], [hi_e - m_eeg]], color=C_BLUE, marker="s", ms=5, lw=1.5,
                capsize=2.5, label="EEG (30-d), same trials", zorder=3)
    ax.set_xticks(list(xf) + list(xp) + [x_eeg])
    ax.set_xticklabels([f"{float(on):g}" for on, off in fl]
                       + [f"{int(p)}" for p in summary["sweep_peak_db"]] + ["EEG"], fontsize=7.2)
    ax.text(xf.mean(), 0.135, "floor-referred\n(on / off = x / x − 2 dB)", ha="center", va="bottom", fontsize=6.7, color=C_ORANGE)
    ax.text(xp.mean(), 0.135, "peak-referred\n(dB below peak)", ha="center", va="bottom", fontsize=6.7, color=C_RED)
    ax.set_xlim(-0.7, x_eeg + 0.7)
    ax.set_ylim(0.12, 0.80)
    ax.set_ylabel("Balanced accuracy (six words)")
    ax.set_title("Temporal features vs. detector threshold (post hoc)", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=6.6)
    style_ax(ax)
    panel_label(ax, "a")


def panel_residual(ax, env_subj, resid_subj, rec):
    """EEG decoding after residualization; diamonds: what the fixed-penalty and the cross-validated-penalty
    procedures read on the real design without any EEG class signal and with a signal as decodable as the raw EEG."""
    chance = 1 / 6
    pk = "peak_15"
    spec = [
        ("Raw\nEEG", [r["raw_all"]["ba"] for r in resid_subj], C_BLUE, 0.85, None),
        ("Floor\nfixed R.", [r["pure21_ridge_fixed10"]["ba"] for r in resid_subj], C_GREY, 0.95, ("floor", "ridge_fixed10")),
        ("Floor\nnested R.", [r["pure21_ridge_nested"]["ba"] for r in resid_subj], C_GREY, 0.70, ("floor", "ridge_nested")),
        ("Peak\nfixed R.", [r[f"res_{pk}_ridge_fixed10"]["ba"] for r in env_subj], C_RED, 0.95, ("peak", "ridge_fixed10")),
        ("Peak\nnested R.", [r[f"res_{pk}_ridge_nested"]["ba"] for r in env_subj], C_RED, 0.70, ("peak", "ridge_nested")),
        ("Peak\nRand. F.", [r[f"res_{pk}_rf_nonlin"]["ba"] for r in env_subj], C_RED, 0.50, ("peak", "rf_nonlin")),
        ("Peak\nRBF-KRR", [r[f"res_{pk}_krr_rbf_nested"]["ba"] for r in env_subj], C_RED, 0.32, ("peak", "krr_rbf_nested")),
        ("Peak-20\nnested R.", [r["res_peak_20_ridge_nested"]["ba"] for r in env_subj], C_TEAL, 0.85, None),
        ("Indep.\n5 ms", [r["res_indep5ms_ridge_nested"]["ba"] for r in env_subj], C_VIOLET, 0.85, None),
        ("Peak+L.\nnested R.", [r["res_peak_15_loud_ridge_nested"]["ba"] for r in env_subj], C_BROWN, 0.85, None),
    ]
    rng = np.random.default_rng(5)
    ax.axhspan(chance - 0.03, chance + 0.03, color=INK_SEC, alpha=0.10, lw=0, zorder=0)
    ax.axhline(chance, color=INK_SEC, lw=0.9, ls="--", zorder=1)
    for i, (lbl, vals, col, alp, sim) in enumerate(spec):
        m, lo, hi = boot_ci(vals)
        ax.bar(i, m, width=0.66, color=col, alpha=alp, edgecolor="#ffffff", lw=0.7, zorder=2)
        ax.scatter(np.full(len(vals), i) + rng.uniform(-0.14, 0.14, len(vals)), vals, s=9, color=INK_PRI,
                   alpha=0.25, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.2, zorder=4)
        ax.text(i, hi + 0.012, f"{m:.3f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=INK_PRI)
        if sim and sim[1] in rec[sim[0]]:             # calibrated residualizers only
            ns = float(np.mean([rec[sim[0]][sim[1]][n]["reading_without_signal_crossfitted"] for n in ("white", "eeg")]))
            it = float(np.mean([rec[sim[0]][sim[1]][n]["reading_if_signal_intact_crossfitted"] for n in ("white", "eeg")]))
            ax.scatter([i - 0.20], [ns], marker="D", s=24, color=INK_PRI, zorder=6, edgecolors="#ffffff", linewidths=0.5)
            ax.scatter([i + 0.20], [it], marker="D", s=24, facecolors="#ffffff", edgecolors=INK_PRI, linewidths=0.9,
                       zorder=6)
    ax.scatter([], [], marker="D", s=24, color=INK_PRI, label="procedure's reading with no EEG class signal (simulated)")
    ax.scatter([], [], marker="D", s=24, facecolors="#ffffff", edgecolors=INK_PRI, linewidths=0.9,
               label="with a signal as decodable as raw EEG (simulated)")
    ax.legend(loc="upper right", fontsize=6.0, borderpad=0.3, handlelength=1.0)
    ax.set_xticks(range(len(spec)))
    ax.set_xticklabels([s[0] for s in spec], fontsize=6.6)
    ax.set_ylim(0.08, 0.50)
    ax.set_ylabel("Balanced accuracy (six words)")
    ax.set_title("EEG decoding after residualization (post hoc)", loc="left", pad=6)
    style_ax(ax)
    panel_label(ax, "b")


def main():
    env, rc = R3["envelope"], R3["residcf"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    plt.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.21, wspace=0.24)
    panel_sweep(axes[0], env["subjects"], env["summary"])
    panel_residual(axes[1], env["subjects"], rc["subjects"], R3["recover"]["summary"])
    fig.savefig(OUT / "fig7_envelope_structure.png", dpi=300)
    plt.close(fig)
    print("Saved fig7_envelope_structure.png")


if __name__ == "__main__":
    main()
