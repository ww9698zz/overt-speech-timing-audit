# -*- coding: utf-8 -*-
"""Fig. 2 for the manuscript: cue structure, matched-sample comparison, and transfer controls.

Six panels, all numbers interpolated from results/timing_study/revision_r2.json:
  a  grand-mean cue-evoked difference wave (imagined words minus imagined vowels) with the four peaks
  b  per-subject peak amplitude vs. the maximum of the following control window
  c  trial-average, floor-referenced audio envelope of overt word trials
  d  EEG, temporal features, and fused decoding on identical clean trials and splits
  e  transfer accuracy by temporal distance to the nearest overt training trial
  f  transfer with blink-matched, mixed, and blink-mismatched training sets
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
OUT = REPO / "docs" / "paper" / "optimized" / "figures_en"
OUT.mkdir(parents=True, exist_ok=True)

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
    "legend.fontsize": 7.0,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "savefig.dpi": 300,
})

CUES = (0.9, 1.7, 2.5, 3.3)
WINDOWS = ((0.70, 1.75), (1.50, 2.55), (2.30, 3.35), (3.10, 4.00))
CHANCE = 1 / 6
CHANCE_BOX = dict(boxstyle="round,pad=0.1", fc="#ffffff", ec="none", alpha=0.85)
NOTE_BOX = dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=AXIS, lw=0.6)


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


def panel_label(ax, text, x=-0.15, y=1.13):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=INK_PRI)


def chance_line(ax):
    ax.axhline(CHANCE, color=INK_SEC, lw=0.9, ls="--", zorder=1)
    ax.text(0.98, 0.80, "dashed: chance (0.167)", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.3, color=INK_SEC, bbox=CHANCE_BOX)


def bar_with_dots(ax, i, vals, col, rng, summ=None, alpha=0.85, y_off=0.012, fs=6.9):
    """Bar = group mean with 95% CI from the results summary (same rounding as the text); dots = subjects."""
    if summ is not None:
        m, lo, hi = summ["mean"], summ["ci"][0], summ["ci"][1]
    else:
        m, lo, hi = boot_ci(vals)
    ax.bar(i, m, width=0.60, color=col, alpha=alpha, edgecolor="#ffffff", lw=0.7, zorder=2)
    if vals is not None:
        jit = rng.uniform(-0.13, 0.13, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=9, color=INK_PRI, alpha=0.28, linewidths=0, zorder=3)
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.2, zorder=4)
    ax.text(i, hi + y_off, f"{m:.3f}", ha="center", va="bottom", fontsize=fs, fontweight="bold", color=INK_PRI)
    return m, lo, hi


def make_fig2():
    r2 = json.loads((TS / "revision_r2.json").read_text(encoding="utf-8"))
    cue = r2["cue"]["subjects"]
    cue_s = r2["cue"]["summary"]
    mat, xf = r2["match"]["summary"], r2["xfer"]["summary"]
    rng = np.random.default_rng(23)

    fig, axes = plt.subplots(2, 3, figsize=(10.9, 7.0))
    plt.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.10, hspace=0.44, wspace=0.30)

    # (a) grand-mean cue-evoked difference wave (imagined words minus imagined vowels)
    ax = axes[0, 0]
    W = np.array([s["wave_imag_fc"] for s in cue])
    t = np.arange(W.shape[1]) / 128.0
    keep = t >= 0.5
    m, sem = W.mean(0), W.std(0, ddof=1) / np.sqrt(len(W))
    ax.fill_between(t[keep], (m - 1.96 * sem)[keep], (m + 1.96 * sem)[keep], color=C_BLUE, alpha=0.18, lw=0, zorder=1)
    ax.plot(t[keep], m[keep], color=C_BLUE, lw=1.3, zorder=3)
    for c in CUES:
        ax.axvline(c, color=INK_MUTED, lw=0.7, ls="--", zorder=0)
    for k, c in enumerate(CUES, 1):
        pk = cue_s[f"imag_cue{k}"]["latency_median"]
        y = m[int(round(pk * 128))]
        ax.scatter([pk], [y], s=26, color=C_ORANGE, edgecolors="#ffffff", linewidths=0.6, zorder=5)
        ax.text(pk + 0.04, y + 0.02, f"{pk:.2f} s", fontsize=6.3, color=C_ORANGE, va="bottom")
    ax.axhline(0.0, color=INK_PRI, lw=0.7, zorder=2)
    ax.set_xlim(0.5, 4.0)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_xlabel("Time within imagined trial (s)")
    ax.set_ylabel("Robust-z amplitude (words − vowels)")
    ax.set_title("Cue-evoked potentials (imagined trials)", loc="left", pad=6)
    ax.text(0.98, 0.95, "mean of F3, F4, C3, C4\nband: 95% across subjects\ndashed: nominal cue times",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.1, color=INK_SEC, bbox=NOTE_BOX)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "a", x=-0.17, y=1.13)

    # (b) peak amplitude vs. maximum of the following control window, per subject
    ax = axes[0, 1]
    for k in range(1, 5):
        amp = np.array([s[f"imag_cue{k}"]["amp"] for s in cue])
        ctl = np.array([s[f"imag_cue{k}"]["control_max"] for s in cue])
        for a_, b_ in zip(amp, ctl):
            ax.plot([k - 1 + 0.14, k - 1 + 0.26], [a_, b_], color=AXIS, lw=0.6, zorder=1)
        ax.scatter(np.full(len(amp), k - 1) + 0.14 + rng.uniform(-0.05, 0.05, len(amp)), amp, s=13, color=C_ORANGE,
                   alpha=0.75, linewidths=0, zorder=3)
        ax.scatter(np.full(len(ctl), k - 1) + 0.26 + rng.uniform(-0.05, 0.05, len(ctl)), ctl, s=13, facecolors="none",
                   edgecolors=INK_SEC, linewidths=0.7, alpha=0.8, zorder=3)
        ax.plot([k - 1 + 0.04, k - 1 + 0.24], [np.median(amp)] * 2, color=C_ORANGE, lw=2.0, zorder=4)
        ax.plot([k - 1 + 0.16, k - 1 + 0.36], [np.median(ctl)] * 2, color=INK_SEC, lw=2.0, zorder=4)
    ax.axhline(0.0, color=INK_PRI, lw=0.7, zorder=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Cue {k}\n({c:.1f} s)" for k, c in enumerate(CUES, 1)])
    ax.set_xlim(-0.35, 3.75)
    ax.set_ylabel("Robust-z amplitude")
    ax.set_title("Peaks vs. control windows", loc="left", pad=6)
    ax.scatter([], [], s=16, color=C_ORANGE, label="Peak (filled; median bar)")
    ax.scatter([], [], s=16, facecolors="none", edgecolors=INK_SEC, label="Control max (open; median bar)")
    ax.legend(loc="upper right", fontsize=6.1)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.17, y=1.13)

    # (c) trial-average, floor-referenced audio envelope of overt word trials
    ax = axes[0, 2]
    E = np.array([s["env_avg_word"] for s in cue])
    te = (np.arange(E.shape[1]) + 0.5) / 100.0
    keep = te >= 0.5
    q25, q50, q75 = np.percentile(E, [25, 50, 75], axis=0)
    for i, (a_, b_) in enumerate(WINDOWS):
        ax.axvspan(a_, b_, color=C_TEAL, alpha=0.06 if i % 2 == 0 else 0.11, lw=0, zorder=0)
    ax.fill_between(te[keep], q25[keep], q75[keep], color=C_TEAL, alpha=0.22, lw=0, zorder=1)
    ax.plot(te[keep], q50[keep], color=C_TEAL, lw=1.2, zorder=3)
    for c in CUES:
        ax.axvline(c, color=INK_MUTED, lw=0.7, ls="--", zorder=2)
    for i, (a_, b_) in enumerate(WINDOWS, 1):
        ax.text((a_ + b_) / 2, 1.0, f"W{i}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6.3, color=INK_SEC)
    ax.set_xlim(0.5, 4.0)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_xlabel("Time within overt trial (s)")
    ax.set_ylabel("dB above noise floor")
    ax.set_title("Overt audio envelope (word trials)", loc="left", pad=6)
    ax.text(0.98, 0.95, "median across subjects\nband: IQR; dashed: cue times",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.1, color=INK_SEC, bbox=NOTE_BOX)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "c", x=-0.17, y=1.13)

    # (d) EEG, pure timing, fused on identical trials and splits
    ax = axes[1, 0]
    ms = r2["match"]["subjects"]
    bar_with_dots(ax, 0, [s["eeg"] for s in ms], C_BLUE, rng, summ=mat["eeg"])
    bar_with_dots(ax, 1, [s["timing"] for s in ms], C_ORANGE, rng, summ=mat["timing"])
    bar_with_dots(ax, 2, [s["fused"] for s in ms], C_VIOLET, rng, summ=mat["fused"])
    chance_line(ax)
    d1, d2 = mat["timing_minus_eeg"], mat["fused_minus_timing"]
    ax.text(0.5, 0.60, f"Timing − EEG: {d1['mean_diff']:+.3f} [{d1['boot_ci'][0]:+.3f}, {d1['boot_ci'][1]:+.3f}]\n"
                       f"Fused − timing: {d2['mean_diff']:+.3f} [{d2['boot_ci'][0]:+.3f}, {d2['boot_ci'][1]:+.3f}]",
            ha="center", va="top", fontsize=6.4, bbox=NOTE_BOX)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["EEG\n(30-d)", "Temporal features\n(21-d)", "EEG + timing\n(51-d)"], fontsize=7.2)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.08, 0.62)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Identical trials and splits (n = 1,057)", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "d", x=-0.17, y=1.13)

    # (e) transfer accuracy by distance to the nearest overt training trial
    ax = axes[1, 1]
    keys = ["0-10", "10-25", "25-50", "50-inf"]
    labs = ["≤10", "11–25", "26–50", ">50"]
    xs = r2["xfer"]["subjects"]
    for i, (k, lb) in enumerate(zip(keys, labs)):
        vals = [s["dist"]["strata"][k]["ba"] for s in xs if s["dist"]["strata"][k]["ba"] is not None]
        v = xf["dist"]["strata"][k]
        bar_with_dots(ax, i, vals, C_ORANGE if i % 2 == 0 else C_VIOLET, rng, summ=v["subject_mean"],
                      y_off=0.010, fs=6.7)
    chance_line(ax)
    full = [s["dist"]["strata"] for s in xs if all(s["dist"]["strata"][k]["ba"] is not None for k in keys)]
    fr = stats.friedmanchisquare(*[np.array([f[k]["ba"] for f in full]) for k in keys])
    ax.text(0.5, 0.92, f"Friedman p = {fr.pvalue:.2f} (n = {len(full)} subjects)",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.4, bbox=NOTE_BOX)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{lb} rows\nn = {xf['dist']['strata'][k]['n_pooled']} ({100 * xf['dist']['strata'][k]['share']:.0f}%)"
                        for lb, k in zip(labs, keys)], fontsize=6.8)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0.08, 0.62)
    ax.set_xlabel("Distance to nearest overt training trial (acquisition rows)")
    ax.set_ylabel("Transfer balanced accuracy")
    ax.set_title("Transfer by temporal distance", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "e", x=-0.17, y=1.13)

    # (f) blink-matched, mixed, and blink-mismatched training sets
    ax = axes[1, 2]
    cells, ocv = xf["cells"], xf["overt_cv"]
    groups = [
        ("Blink-free overt", "blinkfree|bf5", ("blinkfree__imag_blinkfree", "bf5"), ("blinkfree__imag_blink", "bf5")),
        ("All overt", "all|bf5", ("all__imag_blinkfree", "bf5"), ("all__imag_blink", "bf5")),
        ("Blink-cont. overt", "blink|all", ("blink__imag_blinkfree", "all_valid"), ("blink__imag_blink", "all_valid")),
    ]
    w = 0.26
    for i, (lbl, cvk, c1, c2) in enumerate(groups):
        cv, b1, b2 = ocv[cvk], cells[c1[0]][c1[1]], cells[c2[0]][c2[1]]
        for dx, d, col, name in ((-w, cv, C_BLUE, "Within-overt CV"), (0.0, b1, C_ORANGE, "→ blink-free imagined"),
                                 (w, b2, C_VIOLET, "→ blink-cont. imagined")):
            ax.bar(i + dx, d["mean"], width=w * 0.9, color=col, alpha=0.85, edgecolor="#ffffff", lw=0.6,
                   label=name if i == 0 else None, zorder=2)
            ax.errorbar(i + dx, d["mean"], yerr=[[d["mean"] - d["ci"][0]], [d["ci"][1] - d["mean"]]], fmt="none",
                        ecolor=INK_PRI, elinewidth=0.9, capsize=1.8, zorder=3)
            ax.text(i + dx, d["ci"][1] + 0.010, f"{d['mean']:.3f}", ha="center", va="bottom", fontsize=5.8,
                    fontweight="bold")
    chance_line(ax)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{g[0]}\nn = {cells[g[2][0]][g[2][1]]['n']} subjects" for g in groups], fontsize=6.9)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.08, 0.62)
    ax.set_xlabel("Overt training set")
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Transfer and blink matching", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=6.0, ncol=1)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "f", x=-0.17, y=1.13)

    fig.savefig(OUT / "fig2_cue_structure_and_controls.png", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT / 'fig2_cue_structure_and_controls.png'}")


if __name__ == "__main__":
    make_fig2()
