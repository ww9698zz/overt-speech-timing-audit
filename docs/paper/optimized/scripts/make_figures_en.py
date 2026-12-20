# -*- coding: utf-8 -*-
"""Generate 5 publication-grade 300 DPI English figures for the manuscript.

Uses the dataviz-validated colorblind-safe categorical palette on white surface:
  Slot 1 Blue:   #2a78d6 (Primary EEG / Blocked protocol)
  Slot 2 Orange: #eb6834 (Audio timing / Contrast / Transfer)
  Slot 3 Teal:   #1baf7a (Residual / Voicing / Positive control — always paired with labels/shapes)
  Slot 4 Violet: #4a3aa7 (Alternative model / Reference)
No dual y-axes, solid hairline grids, clean Arial typography, zero overlapping labels.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[4]
DATA_ROOT = Path(json.loads((REPO / "data" / "paths.json").read_text(encoding="utf-8"))["data_root"])
TS = REPO / "results" / "timing_study"
OUT = REPO / "docs" / "paper" / "optimized" / "figures_en"
OUT.mkdir(parents=True, exist_ok=True)

# Validated dataviz palette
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
    "axes.titlesize": 9.5,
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
    "legend.fontsize": 7.5,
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


def panel_label(ax, text, x=-0.12, y=1.06):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=INK_PRI)


# ------------------------------------------------------------------ Fig 1
def make_fig1():
    rows = list(csv.DictReader((TS / "annotations.csv").open(encoding="utf-8-sig")))
    w_rows = [r for r in rows if r["kind"] == "word"]
    stim_chk = json.loads((TS / "stim_check.json").read_text(encoding="utf-8"))

    # Pick a clean 4-burst trial (S08, 'adelante', trial 22, eeg_row 183) with 4 distinct voiced segments
    pick_r = [r for r in w_rows if r["subject"] == "S08" and int(r["trial"]) == 22][0]
    eeg_row_1based = int(pick_r["eeg_row"])
    trial_idx = int(pick_r["trial"])

    aud_mat = loadmat(DATA_ROOT / "S08" / "S08_Audio.mat")["Audio"]
    aud_sig = aud_mat[trial_idx, :-2].astype(np.float64)
    win = 441
    n_w = len(aud_sig) // win
    env_db = 10.0 * np.log10((aud_sig[:n_w * win].reshape(n_w, win) ** 2).mean(-1) + 1e-12)
    t_aud = np.arange(n_w) / 100.0
    floor = float(np.median(env_db[:60]))

    # Re-detect segments identically to timing_study.py
    thr_on, thr_off = floor + 5.0, floor + 3.0
    segs, inside = [], False
    for i, val in enumerate(env_db):
        if not inside and val > thr_on:
            inside, st = True, i
        elif inside and val < thr_off:
            inside = False
            segs.append([st, i])
    if inside:
        segs.append([st, len(env_db)])
    merged = []
    for s0, s1 in segs:
        if merged and s0 - merged[-1][1] < 4:
            merged[-1][1] = s1
        else:
            merged.append([s0, s1])
    segs = [s for s in merged if s[1] - s[0] >= 8]

    # Load synchronized EEG trial from cache
    d5 = np.load(TS / "cache" / "S08.npz")
    idx_eeg = int(np.where(d5["row"] == eeg_row_1based - 1)[0][0])
    eeg_tr = d5["X128"][idx_eeg].astype(np.float64)  # (6, 512)
    sos = butter(4, 8.0, "lowpass", fs=128, output="sos")
    eeg_lp = sosfiltfilt(sos, eeg_tr, axis=-1)
    # Normalize to z-score for clean visual display of slow-wave morphology (original scale is arbitrary ADC/uV)
    f3_z = (eeg_lp[0] - eeg_lp[0].mean()) / (eeg_lp[0].std() + 1e-12)
    c3_z = (eeg_lp[2] - eeg_lp[2].mean()) / (eeg_lp[2].std() + 1e-12)
    t_eeg = np.arange(512) / 128.0

    fig = plt.figure(figsize=(10.2, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.25, 1.0],
                          hspace=0.40, wspace=0.28)
    gs_left = gs[0, 0].subgridspec(2, 1, hspace=0.14)
    ax1 = fig.add_subplot(gs_left[0])
    ax2 = fig.add_subplot(gs_left[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[0, 1])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])

    # (a) Audio envelope + hysteresis segmentation
    ax1.axvspan(0.45, 0.75, color="#e8f1fb", alpha=0.9, zorder=0, label="Pre-voicing (0.45–0.75 s)")
    for k, (a0, b0) in enumerate(segs):
        ax1.axvspan(a0 / 100, b0 / 100, color=C_ORANGE, alpha=0.22, zorder=1,
                    label="Voiced segment" if k == 0 else None)
    ax1.plot(t_aud, env_db, color=INK_PRI, lw=1.1, zorder=3)
    ax1.axhline(thr_on, color=C_ORANGE, lw=0.9, ls="--", zorder=2, label="Onset (+5 dB)")
    ax1.axhline(thr_off, color=C_TEAL, lw=0.8, ls=":", zorder=2, label="Offset (+3 dB)")
    for c_t in (0.9, 1.7, 2.5, 3.3):
        ax1.axvline(c_t, color=INK_MUTED, lw=0.7, ls="-.", alpha=0.7)
    ax1.set_ylabel("Audio RMS (dB)")
    ax1.set_title("Synchronized audio segmentation (S08, 'adelante')", loc="left", pad=5)
    ax1.legend(loc="lower right", ncol=2, fontsize=6.5, handlelength=1.4, columnspacing=0.8)
    plt.setp(ax1.get_xticklabels(), visible=False)
    style_ax(ax1, grid_axis="y")
    panel_label(ax1, "a", x=-0.13, y=1.18)

    # (b) Synchronized EEG slow waves (shared x-axis, separate panel — no dual y-axis)
    ax2.axvspan(0.45, 0.75, color="#e8f1fb", alpha=0.9, zorder=0)
    for a0, b0 in segs:
        ax2.axvspan(a0 / 100, b0 / 100, color=C_ORANGE, alpha=0.14, zorder=1)
    ax2.plot(t_eeg, f3_z, color=C_BLUE, lw=1.15, label="F3 (8 Hz LP)", zorder=3)
    ax2.plot(t_eeg, c3_z - 3.2, color=C_VIOLET, lw=1.05, label="C3 (offset)", zorder=3)
    ax2.set_xlim(0, 4.0)
    ax2.set_xlabel("Time in production window (s)")
    ax2.set_ylabel("EEG (z-score)")
    ax2.set_yticks([0, -3.2])
    ax2.set_yticklabels(["F3", "C3"])
    ax2.legend(loc="lower right", ncol=2, fontsize=6.8)
    style_ax(ax2, grid_axis="y")
    panel_label(ax2, "b", x=-0.13, y=1.08)

    # (c) Distribution of all utterance onsets across 1,088 overt word trials
    onsets_all = []
    for k in range(1, 5):
        v = [float(r[f"on_{k}"]) for r in w_rows if int(r[f"nseg_{k}"]) > 0]
        onsets_all.append(v)
    bins = np.linspace(0.5, 4.0, 71)
    cols_w = [C_BLUE, C_ORANGE, C_TEAL, C_VIOLET]
    medians = [1.08, 1.81, 2.59, 3.34]
    cues = [0.9, 1.7, 2.5, 3.3]
    for k in range(4):
        ax3.hist(onsets_all[k], bins=bins, color=cols_w[k], alpha=0.62, edgecolor="#ffffff", lw=0.4,
                 label=f"W{k+1}: med {medians[k]:.2f} s")
        ax3.axvline(cues[k], color=INK_MUTED, lw=0.8, ls="--")
    ax3.text(0.56, 192, "Dashed lines:\ninferred cues\n0.9/1.7/2.5/3.3 s", fontsize=6.8, color=INK_SEC, va="top",
             bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=AXIS, lw=0.6))
    ax3.set_xlim(0.5, 4.0)
    ax3.set_ylim(0, 205)
    ax3.set_xlabel("Detected utterance onset time (s)")
    ax3.set_ylabel("Voiced window count")
    ax3.set_title("Four-utterance onset structure (N = 1,088 trials)", loc="left", pad=5)
    ax3.legend(loc="upper right", fontsize=6.8)
    style_ax(ax3, grid_axis="y")
    panel_label(ax3, "c", x=-0.14, y=1.08)

    # (d) Utterance duration per command word (sorted by median duration)
    ws = stim_chk["word_structure"]
    syll = {"atras": "atrás (2)", "izquierda": "izquierda (3)", "arriba": "arriba (3)",
            "abajo": "abajo (3)", "derecha": "derecha (3)", "adelante": "adelante (4)"}
    order = sorted(ws.keys(), key=lambda w: ws[w]["dur_median"])
    y_pos = np.arange(len(order))
    durs = [ws[w]["dur_median"] for w in order]
    # Compute IQRs directly from annotations.csv
    wmap = {6: "arriba", 7: "abajo", 8: "adelante", 9: "atras", 10: "derecha", 11: "izquierda"}
    by_w = {w: [] for w in order}
    for r in w_rows:
        wn = wmap[int(r["stim"])]
        for k in range(1, 5):
            if int(r[f"nseg_{k}"]) > 0:
                by_w[wn].append(float(r[f"dur_{k}"]))
    q25 = [np.percentile(by_w[w], 25) for w in order]
    q75 = [np.percentile(by_w[w], 75) for w in order]

    bars = ax4.barh(y_pos, durs, height=0.56, color=C_BLUE, alpha=0.85, edgecolor="#ffffff", lw=0.8, zorder=3)
    ax4.errorbar(durs, y_pos, xerr=[np.array(durs) - np.array(q25), np.array(q75) - np.array(durs)],
                 fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.5, zorder=4)
    for i, d in enumerate(durs):
        ax4.text(q75[i] + 0.015, i, f"{d:.2f} s", va="center", ha="left", fontsize=7.5, color=INK_PRI)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([syll[w] for w in order])
    ax4.set_xlim(0, 1.05)
    ax4.set_xlabel("Per-utterance voicing duration (s, median ± IQR)")
    ax4.set_title("Command-word voicing duration scales with syllable count", loc="left", pad=5)
    style_ax(ax4, grid_axis="x")
    panel_label(ax4, "d", x=-0.13, y=1.08)

    # (e) Audit workflow summary diagram (clean schematic in ax5)
    ax5.axis("off")
    ax5.set_xlim(0, 10)
    ax5.set_ylim(0, 10)
    ax5.set_title("Five-stage audio-synchronized audit pipeline", loc="left", pad=5)
    boxes = [
        (0.3, 8.1, 9.4, 1.45, "#edf4fc", C_BLUE, "Stage 1: Hysteresis Audio Segmentation & 60-Trial QA", "10 ms RMS (dB) | floor +5/+3 dB | 1,088 word & 886 vowel trials"),
        (0.3, 6.1, 9.4, 1.45, "#fef2ec", C_ORANGE, "Stage 2: Blocked Leakage-Controlled Overt Decoding", "5 contiguous blocks, g = 12 guard | band/region/ref/window/blink"),
        (0.3, 4.1, 9.4, 1.45, "#eaf8f2", C_TEAL, "Stage 3: Acoustic Ablation & Envelope/Duration Coupling", "21-d temporal features vs. 2-d loudness | 8 Hz LP corr. & PCA-Ridge R²"),
        (0.3, 2.1, 9.4, 1.45, "#f1effa", C_VIOLET, "Stage 4: Timing-Control Battery & Nonlinear Residualization", "Word-pair ρ | Nested-Ridge, RBF-KRR & RF resid. | Pre-voicing | Fusion"),
        (0.3, 0.1, 9.4, 1.45, "#f5f5f3", INK_SEC, "Stage 5: Six-Pipeline Overt → Imagined Zero-Shot Transfer", "Raw, Z-Align, TS, TS+EA, FB-TS+EA & EEGNet+EA → 2,852 imagined"),
    ]
    for x, y, w, h, fc, ec, title, sub in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.2",
                                       facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax5.add_patch(rect)
        ax5.text(x + 0.3, y + h * 0.66, title, fontsize=7.5, fontweight="bold", color=INK_PRI, va="center")
        ax5.text(x + 0.3, y + h * 0.27, sub, fontsize=6.7, color=INK_SEC, va="center")
    for y_top in (8.1, 6.1, 4.1, 2.1):
        ax5.annotate("", xy=(5.0, y_top - 0.52), xytext=(5.0, y_top - 0.04),
                     arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.0))
    panel_label(ax5, "e", x=-0.10, y=1.08)

    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.08)
    fig.savefig(OUT / "fig1_pipeline_and_trial.png", dpi=300)
    plt.close(fig)
    print("Saved fig1_pipeline_and_trial.png")


# ------------------------------------------------------------------ Fig 2
def make_fig2():
    t1 = json.loads((TS / "t1.json").read_text(encoding="utf-8"))
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))
    plt.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.09, hspace=0.38, wspace=0.42)

    def plot_hbar_group(ax, items, title, p_lbl):
        y_pos = np.arange(len(items))
        rng = np.random.default_rng(42)
        for i, (key, label, color) in enumerate(items):
            vals = [r[key]["ba"] for r in t1 if isinstance(r.get(key), dict) and r[key] is not None]
            m, lo, hi = boot_ci(vals)
            ax.barh(i, m, height=0.58, color=color, alpha=0.82, edgecolor="#ffffff", lw=0.7, zorder=2)
            # Individual subject dots (subtle)
            jit = rng.uniform(-0.16, 0.16, len(vals))
            ax.scatter(vals, np.full(len(vals), i) + jit, s=11, color=INK_PRI, alpha=0.28, linewidths=0, zorder=3)
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.2, capsize=2.5, zorder=4)
            ax.text(max(hi, m) + 0.009, i, f"{m:.3f}", va="center", ha="left", fontsize=7.4, color=INK_PRI, fontweight="bold")
        ax.axvline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
        ax.text(chance + 0.004, -0.52, "Chance (0.167)", fontsize=6.8, color=INK_SEC, va="bottom")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([x[1] for x in items], fontsize=7.8)
        ax.set_ylim(len(items) - 0.35, -0.78)
        ax.set_xlim(0.08, 0.44)
        ax.set_xlabel("Balanced accuracy (15 subjects)")
        ax.set_title(title, loc="left", pad=5)
        style_ax(ax, grid_axis="x")
        panel_label(ax, p_lbl, x=-0.34, y=1.09)

    # (a) Frequency band & time window
    items_a = [
        ("during", "Voicing (0.9–4.0 s)", C_TEAL),
        ("band_0", "Delta (2–4 Hz)", C_BLUE),
        ("P1", "Primary: Full (0–4 s, 5 bands)", C_BLUE),
        ("band_1", "Theta (4–8 Hz)", C_BLUE),
        ("band_4", "Low-gamma (30–40 Hz)", C_BLUE),
        ("band_ab", "Alpha+Beta (8–30 Hz)", C_VIOLET),
        ("band_3", "Beta (13–30 Hz)", C_VIOLET),
        ("band_2", "Alpha (8–13 Hz)", C_VIOLET),
        ("precue", "Pre-voicing (0.45–0.75 s)", C_ORANGE),
    ]
    plot_hbar_group(axes[0, 0], items_a, "Spectral & temporal localization", "a")

    # (b) Spatial region, reference & blink controls
    items_b = [
        ("chC", "Central (C3, C4)", C_BLUE),
        ("chF", "Frontal (F3, F4)", C_BLUE),
        ("car", "Average reference (CAR)", C_TEAL),
        ("blinkfree", "Blink-free subset (n = 8)", C_TEAL),
        ("ica", "ICA blink-cleaned", C_TEAL),
        ("chP", "Parietal (P3, P4)", C_VIOLET),
        ("word_from_blink", "Blink flag only", C_ORANGE),
    ]
    plot_hbar_group(axes[0, 1], items_b, "Spatial, reference & ocular sensitivity", "b")

    # (c) Feature & classifier invariance
    items_c = [
        ("random_ref", "Random 5-fold (ref.)", C_ORANGE),
        ("clf_svm", "Log-BP + RBF-SVM", C_BLUE),
        ("P1", "Log-BP + L2-LR (primary)", C_BLUE),
        ("tf120", "Time-Freq (120-d) + LR", C_TEAL),
        ("clf_xgb", "Log-BP + XGBoost", C_BLUE),
        ("erp", "ERP template + LR", C_VIOLET),
        ("dwt30", "DWT (30-d) + LR", C_VIOLET),
    ]
    plot_hbar_group(axes[1, 0], items_c, "Feature, classifier & split sensitivity", "c")

    # (d) Positive-control injection curve (detection floor)
    ax_d = axes[1, 1]
    gains = [0.0, 0.1, 0.2, 0.5]
    means, los, his, ab_cnts = [], [], [], []
    # subjects above the 95% threshold of their own within-block permutation null (revision_r3.json), when it
    # exists; the binomial count of t1.json only without it
    r3f = TS / "revision_r3.json"
    n_above3 = {}
    if r3f.exists():
        r3 = json.loads(r3f.read_text(encoding="utf-8"))
        n_above3["P1"] = r3["perm"]["summary"]["wb"]["n_above"]
        n_above3.update({f"A{g}": r3["injnull"]["summary"][f"A{g}"]["n_above"] for g in (0.1, 0.2, 0.5)})
    for g in gains:
        if g == 0.0:
            vals = [r["P1"]["ba"] for r in t1]
            ab = n_above3.get("P1", sum(r["P1"]["above_binom"] for r in t1))
        else:
            vals = [r["inject"][f"A{g}"]["ba"] for r in t1]
            ab = n_above3.get(f"A{g}", sum(r["inject"][f"A{g}"]["above_binom"] for r in t1))
        m, lo, hi = boot_ci(vals)
        means.append(m); los.append(lo); his.append(hi); ab_cnts.append(ab)
        # Individual subject faint trajectories
    subj_mat = np.array([[r["P1"]["ba"], r["inject"]["A0.1"]["ba"], r["inject"]["A0.2"]["ba"], r["inject"]["A0.5"]["ba"]] for r in t1])
    for row in subj_mat:
        ax_d.plot(gains, row, color=C_BLUE, alpha=0.18, lw=0.8, zorder=1)
    ax_d.fill_between(gains, los, his, color=C_BLUE, alpha=0.22, zorder=2)
    ax_d.plot(gains, means, color=C_BLUE, lw=2.0, marker="o", ms=6.5, markeredgecolor="#ffffff", markeredgewidth=1.0, zorder=4, label="Group mean ± 95% CI")
    for x, y, ab in zip(gains, means, ab_cnts):
        ax_d.text(x, y + 0.048, f"{y:.3f}\n({ab}/15)", ha="center", va="bottom", fontsize=7.3, color=INK_PRI, fontweight="bold")
    ax_d.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax_d.text(0.49, chance + 0.012, "Chance (0.167)", ha="right", va="bottom", fontsize=6.8, color=INK_SEC)
    ax_d.set_xlim(-0.04, 0.55)
    ax_d.set_ylim(0.08, 0.88)
    ax_d.set_xticks(gains)
    ax_d.set_xticklabels(["0\n(observed)", "0.1", "0.2", "0.5"])
    ax_d.set_xlabel("Class-specific injected amplitude gain (A)")
    ax_d.set_ylabel("Balanced accuracy")
    ax_d.set_title("Injection positive control (detection floor)", loc="left", pad=5)
    style_ax(ax_d, grid_axis="y")
    panel_label(ax_d, "d", x=-0.20, y=1.09)

    fig.savefig(OUT / "fig2_overt_localization.png", dpi=300)
    plt.close(fig)
    print("Saved fig2_overt_localization.png")


# ------------------------------------------------------------------ Fig 3
def make_fig3():
    t1 = json.loads((TS / "t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((TS / "t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((TS / "t3.json").read_text(encoding="utf-8"))
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.85))
    plt.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.19, wspace=0.30)

    # (a) T2 Audio timing vs T1 EEG
    ax = axes[0]
    p1 = [r["P1"]["ba"] for r in t1]
    dur1 = [r["dur_mean_only"]["ba"] for r in t2["main"]]
    t2_lr = [r["lr"]["ba"] for r in t2["main"]]
    t2_xgb = [r["xgb"]["ba"] for r in t2["main"]]
    t2_m1 = [t2["sensitivity"][s]["minus1"] for s in sorted(t2["sensitivity"])]
    t2_p1 = [t2["sensitivity"][s]["plus1"] for s in sorted(t2["sensitivity"])]
    groups = [
        ("EEG P1\n(30-d)", p1, C_BLUE),
        ("Mean\ndur.", dur1, C_TEAL),
        ("Timing\nLR", t2_lr, C_ORANGE),
        ("Timing\nXGB", t2_xgb, C_VIOLET),
        ("−1 dB\nsens.", t2_m1, C_ORANGE),
        ("+1 dB\nsens.", t2_p1, C_ORANGE),
    ]
    rng = np.random.default_rng(7)
    for i, (lbl, vals, col) in enumerate(groups):
        m, lo, hi = boot_ci(vals)
        alpha_bar = 0.85 if i < 4 else 0.50
        ax.bar(i, m, width=0.58, color=col, alpha=alpha_bar, edgecolor="#ffffff", lw=0.7, zorder=2)
        jit = rng.uniform(-0.14, 0.14, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=11, color=INK_PRI, alpha=0.28, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.2, capsize=2.5, zorder=4)
        ax.text(i, hi + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK_PRI)
    ax.axhline(chance, color=INK_SEC, lw=0.9, ls="--", zorder=1)
    ax.text(5.45, chance + 0.008, "Chance", ha="right", va="bottom", fontsize=6.6, color=INK_SEC)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.2)
    ax.set_ylim(0.08, 0.65)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Audio timing vs. EEG decoding (T2)", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "a", x=-0.16, y=1.12)

    # (b) T3a Single-trial EEG-envelope correlation (frontal-to-parietal negative gradient vs nulls)
    ax = axes[1]
    chs = ["F3", "F4", "C3", "C4", "P3", "P4"]
    x_obs = np.arange(len(chs))
    meds = [np.median([r["r_median"][c] for r in t3]) for c in chs]
    q25 = [np.percentile([r["r_median"][c] for r in t3], 25) for c in chs]
    q75 = [np.percentile([r["r_median"][c] for r in t3], 75) for c in chs]
    # Add mismatch and shift for F3/F4
    mis_f3 = [r["r_mis_median"]["F3"] for r in t3]
    shf_f3 = [r["r_shift_median"]["F3"] for r in t3]
    labels_b = chs + ["F3\nmism.", "F3\nshift"]
    all_v = [[r["r_median"][c] for r in t3] for c in chs] + [mis_f3, shf_f3]
    cols_b = [C_BLUE, C_BLUE, C_VIOLET, C_VIOLET, C_TEAL, C_TEAL, "#9a9891", "#b8b6ae"]
    for i, (vals, col) in enumerate(zip(all_v, cols_b)):
        med = np.median(vals)
        p25, p75 = np.percentile(vals, [25, 75])
        ax.bar(i, med, width=0.58, color=col, alpha=0.80, edgecolor="#ffffff", lw=0.7, zorder=2)
        jit = rng.uniform(-0.14, 0.14, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=10, color=INK_PRI, alpha=0.30, linewidths=0, zorder=3)
        ax.errorbar(i, med, yerr=[[med - p25], [p75 - med]], fmt="none", ecolor=INK_PRI, elinewidth=1.1, capsize=2.2, zorder=4)
    ax.axhline(0.0, color=INK_PRI, lw=0.8, zorder=1)
    ax.axvline(5.5, color=AXIS, lw=0.8, ls=":", zorder=1)
    ax.text(7.4, -0.265, "F3/F4 vs. mismatch:\ntwo-sided p = 0.0002\n(one-sided >: p = 1.00)",
            fontsize=6.5, color=INK_SEC, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec=AXIS, lw=0.6))
    ax.set_xticks(range(len(labels_b)))
    ax.set_xticklabels(labels_b, fontsize=7.0)
    ax.set_ylim(-0.28, 0.10)
    ax.set_ylabel("Median single-trial r (8 Hz LP)")
    ax.set_title("EEG–envelope correlation & nulls (T3a)", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.18, y=1.12)

    # (c) T3c Duration prediction ΔR² across windows W1–W4
    ax = axes[2]
    wins = ["win1", "win2", "win3", "win4"]
    w_lbls = ["W1\n(0.70–1.75 s)", "W2\n(1.50–2.55 s)", "W3\n(2.30–3.35 s)", "W4\n(3.10–4.00 s)"]
    p_txts = ["p = 0.084", "p = 0.104", "p = 0.115", "p = 0.681"]
    for i, (w, pt) in enumerate(zip(wins, p_txts)):
        diffs = [r["dur_r2"][w]["r2"] - r["dur_r2"][w]["null_mean"] for r in t3]
        m, lo, hi = boot_ci(diffs)
        col = C_TEAL if i < 3 else "#9a9891"
        ax.bar(i, m, width=0.52, color=col, alpha=0.82, edgecolor="#ffffff", lw=0.7, zorder=2)
        jit = rng.uniform(-0.12, 0.12, len(diffs))
        ax.scatter(np.full(len(diffs), i) + jit, diffs, s=11, color=INK_PRI, alpha=0.28, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.2, capsize=2.5, zorder=4)
        ax.text(i, hi + 0.025, f"{m:+.3f}\n({pt})", ha="center", va="bottom", fontsize=6.7, color=INK_PRI)
    ax.axhline(0.0, color=INK_PRI, lw=0.8, zorder=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(w_lbls, fontsize=6.8)
    ax.set_ylim(-0.45, 0.55)
    ax.set_ylabel("Out-of-fold ΔR² (observed − null)")
    ax.set_title("Utterance duration prediction (T3c)", loc="left", pad=6)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "c", x=-0.18, y=1.12)

    fig.savefig(OUT / "fig3_timing_and_tracking.png", dpi=300)
    plt.close(fig)
    print("Saved fig3_timing_and_tracking.png")


# ------------------------------------------------------------------ Fig 4
def make_fig4():
    t4 = json.loads((TS / "t4.json").read_text(encoding="utf-8"))
    subs = sorted(t4["subjects"].keys())
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8))
    plt.subplots_adjust(left=0.085, right=0.97, top=0.92, bottom=0.09, hspace=0.38, wspace=0.28)
    rng = np.random.default_rng(11)

    # (a) Word-pair separability Spearman rho (15 subjects)
    ax = axes[0, 0]
    rhos = np.array([t4["subjects"][s]["pairs"]["rho"] for s in subs])
    idx = np.argsort(rhos)
    cols = [C_BLUE if r > 0 else C_ORANGE for r in rhos[idx]]
    ax.barh(range(15), rhos[idx], height=0.65, color=cols, alpha=0.82, edgecolor="#ffffff", lw=0.6, zorder=2)
    ax.axvline(0.0, color=INK_PRI, lw=0.9, zorder=3)
    m_rho, lo_rho, hi_rho = boot_ci(rhos)
    ax.axvline(m_rho, color=C_BLUE, lw=1.2, ls="--", zorder=4)
    ax.text(0.68, 1.3, f"Mean ρ = {m_rho:.3f}\n95% CI [{lo_rho:.3f}, {hi_rho:.3f}]\n9/15 positive\nWilcoxon p = 0.165",
            ha="right", va="bottom", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_yticks(range(15))
    ax.set_yticklabels([subs[i] for i in idx], fontsize=7.2)
    ax.set_xlim(-0.45, 0.78)
    ax.set_xlabel("Spearman ρ (EEG vs. timing word-pair BA)")
    ax.set_title("Test (i): Word-pair separability correlation (P3)", loc="left", pad=5)
    style_ax(ax, grid_axis="x")
    panel_label(ax, "a", x=-0.16, y=1.09)

    # (b) Fold-wise Ridge residualization (paired slopegraph)
    ax = axes[0, 1]
    p1v = np.array([t4["subjects"][s]["p1"] for s in subs])
    resv = np.array([t4["subjects"][s]["residual"] for s in subs])
    for a, b in zip(p1v, resv):
        col = C_BLUE if b < a else C_ORANGE
        ax.plot([0, 1], [a, b], color=col, alpha=0.45, lw=1.1, zorder=2)
        ax.scatter([0, 1], [a, b], color=[C_BLUE, C_TEAL], s=22, alpha=0.75, zorder=3, edgecolors="#ffffff", linewidths=0.5)
    m1, lo1, hi1 = boot_ci(p1v)
    m2, lo2, hi2 = boot_ci(resv)
    ax.errorbar([-0.14], [m1], yerr=[[m1 - lo1], [hi1 - m1]], fmt="o", color=C_BLUE, ms=6.5, elinewidth=1.6, capsize=3.5, zorder=5)
    ax.errorbar([1.14], [m2], yerr=[[m2 - lo2], [hi2 - m2]], fmt="s", color=C_TEAL, ms=6.5, elinewidth=1.6, capsize=3.5, zorder=5)
    ax.text(-0.14, hi1 + 0.018, f"{m1:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax.text(1.14, hi2 + 0.018, f"{m2:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(-0.32, chance + 0.008, "Chance (0.167)", ha="left", va="bottom", fontsize=6.8, color=INK_SEC)
    ax.text(0.5, 0.455, "Δ = −0.058 (13/15 decreased)\nWilcoxon p = 0.0003\nResidual vs. chance: p = 0.0068",
            ha="center", va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.08, 0.50)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Raw EEG\n(P1)", "Timing-residualized\nEEG (Ridge α = 10)"])
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Test (ii): Fold-wise timing residualization", loc="left", pad=5)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.15, y=1.09)

    # (c) Typicality split (n = 14 subjects with both near & far)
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
    ax.text(-0.14, hin + 0.018, f"{mn:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax.text(1.14, hif + 0.018, f"{mf:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_VIOLET)
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(0.5, 0.505, "n = 14 valid subjects\nΔ = +0.005, Wilcoxon p = 0.903",
            ha="center", va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.08, 0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Temporally typical\n(near class centroid)", "Temporally atypical\n(far from centroid)"])
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Test (iv): Temporal typicality stratification", loc="left", pad=5)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "c", x=-0.16, y=1.09)

    # (d) Descriptive fusion: EEG alone vs Timing alone vs EEG + Timing
    ax = axes[1, 1]
    comb = np.array([t4["subjects"][s]["comb_vs_time"]["comb"] for s in subs])
    tm = np.array([t4["subjects"][s]["comb_vs_time"]["time"] for s in subs])
    series = [("EEG only\n(30-d)", p1v, C_BLUE), ("Timing only\n(26-d)", tm, C_ORANGE), ("EEG + Timing\n(56-d)", comb, C_VIOLET)]
    for i, (lbl, vals, col) in enumerate(series):
        m, lo, hi = boot_ci(vals)
        ax.bar(i, m, width=0.52, color=col, alpha=0.82, edgecolor="#ffffff", lw=0.8, zorder=2)
        jit = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=14, color=INK_PRI, alpha=0.30, linewidths=0, zorder=3)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_PRI, elinewidth=1.3, capsize=3.0, zorder=4)
        ax.text(i, hi + 0.022, f"{m:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK_PRI)
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1)
    ax.text(0.0, 0.715, "Combined vs. Timing alone:\nΔ = −0.021, Wilcoxon p = 0.229\n(no additive gain from EEG)",
            ha="left", va="top", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([s[0] for s in series])
    ax.set_ylim(0.08, 0.75)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Test (v): Multimodal EEG + timing fusion", loc="left", pad=5)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "d", x=-0.15, y=1.09)

    fig.savefig(OUT / "fig4_timing_control_tests.png", dpi=300)
    plt.close(fig)
    print("Saved fig4_timing_control_tests.png")


# ------------------------------------------------------------------ Fig 5
def make_fig5():
    t7 = json.loads((TS / "t7.json").read_text(encoding="utf-8"))
    chance = 1.0 / 6.0

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]})
    plt.subplots_adjust(left=0.075, right=0.97, top=0.87, bottom=0.16, wspace=0.26)

    # (a) Per-subject dumbbell: Overt CV vs Overt -> Imagined transfer
    ax = axes[0]
    subs = [r["subject"] for r in t7]
    ov = np.array([r["ba_overt_cv"] for r in t7])
    tr = np.array([r["ba_transfer"] for r in t7])
    thrs = np.array([r["binom_thr"] for r in t7])
    x = np.arange(len(subs))

    for i in range(len(subs)):
        ax.plot([x[i], x[i]], [tr[i], ov[i]], color=AXIS, lw=1.3, zorder=1)
        ax.plot([x[i] - 0.22, x[i] + 0.22], [thrs[i], thrs[i]], color=INK_MUTED, lw=0.9, zorder=2)
    ax.scatter(x, ov, color=C_BLUE, s=42, marker="o", edgecolors="#ffffff", linewidths=0.7, zorder=4,
               label=f"Within-overt CV (mean {ov.mean():.3f})")
    ax.scatter(x, tr, color=C_ORANGE, s=42, marker="s", edgecolors="#ffffff", linewidths=0.7, zorder=4,
               label=f"Overt → imagined transfer (mean {tr.mean():.3f})")
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=1, label="Chance (0.167)")
    ax.plot([], [], color=INK_MUTED, lw=1.0, label="Per-subject transfer binomial thr.")
    ax.set_xticks(x)
    ax.set_xticklabels(subs, fontsize=7.6)
    ax.set_ylim(0.07, 0.52)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Balanced accuracy (6-class words)")
    ax.set_title("Per-subject within-overt decoding vs. cross-condition transfer (T7)", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=7.1, ncol=1)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "a", x=-0.10, y=1.10)

    # (b) Transfer accuracy vs median acquisition distance to nearest test trial
    ax = axes[1]
    dists = np.array([r["dist_to_test_median"] for r in t7])
    ax.axhspan(0.1538, 0.1713, color=C_ORANGE, alpha=0.14, zorder=1, label="Transfer 95% CI [0.154, 0.171]")
    ax.axhline(chance, color=INK_SEC, lw=1.0, ls="--", zorder=2, label="Chance (0.167)")
    ax.scatter(dists, tr, color=C_ORANGE, s=48, marker="s", edgecolors="#ffffff", linewidths=0.8, zorder=4)
    for r in t7:
        if r["subject"] in ("S08", "S14", "S06", "S10"):
            ax.text(r["dist_to_test_median"] + 0.18, r["ba_transfer"] + 0.002, r["subject"],
                    fontsize=7.0, color=INK_SEC)
    ax.text(13.2, 0.242, "0/15 above binomial threshold\n0/15 shuffle-significant (p < 0.05)\nMedian distance = 7 rows",
            ha="right", va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.32", fc="#ffffff", ec=AXIS, lw=0.7))
    ax.set_xlim(5.2, 13.8)
    ax.set_ylim(0.11, 0.255)
    ax.set_xlabel("Median distance to nearest imagined test trial (rows)")
    ax.set_ylabel("Transfer balanced accuracy")
    ax.set_title("Zero transfer despite short temporal proximity", loc="left", pad=6)
    ax.legend(loc="lower right", fontsize=7.0)
    style_ax(ax, grid_axis="y")
    panel_label(ax, "b", x=-0.16, y=1.10)

    fig.savefig(OUT / "fig5_overt_to_imagined_transfer.png", dpi=300)
    plt.close(fig)
    print("Saved fig5_overt_to_imagined_transfer.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 English figures generated successfully.")
