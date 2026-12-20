# -*- coding: utf-8 -*-
"""Revision R1 supplementary analyses addressing Reviewer Major Comments #2, #3, and #4.

Executes four strictly leakage-controlled analyses on the real UNER dataset (15 subjects)
using the identical frozen K=5 contiguous temporal block split with g=12 guard rows:
  1. T2_clean: Deduplicated pure timing (21-d), loudness-only (2-d), timing+loudness (23-d),
     mean-duration-only (1-d), frozen 27-col reference, and +/-1 dB sensitivity on pure 21-d timing.
  2. T3c_reg: Overfitting-controlled utterance duration regression using fold-wise PCA +
     nested-CV Ridge (and compact 30-d bandpower Ridge) to resolve p>>n variance inflation.
  3. T4_nonlin: Residualization robustness battery comparing frozen linear Ridge (alpha=10)
     against Nested-CV linear Ridge, Nonlinear Kernel Ridge (RBF, nested CV), and Nonlinear
     Random Forest regression on both pure 21-d timing and 23-d timing+loudness.
  4. T7_multi: Expanded overt->imagined zero-shot transfer battery comparing:
     (a) Log-BP (30-d) + L2-LR (frozen baseline)
     (b) Log-BP (30-d) + Unsupervised Target Z-Score Alignment (T-Align) + L2-LR
     (c) Riemannian Tangent Space (21-d, Ledoit-Wolf) + L2-LR (raw & Unsupervised Euclidean Alignment EA)
     (d) Filter-Bank Riemannian Tangent Space (105-d, 5 bands) + Unsupervised EA + L2-LR
     (e) EEGNet-8,2 (PyTorch, Lawhern et al. 2018) with Unsupervised EA (overt CV + transfer)

Outputs verified JSON to: results/timing_study/revision_r1.json
"""
from __future__ import annotations

import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from scipy.linalg import fractional_matrix_power
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from io_uner import SUBJECTS  # noqa: E402
from stats import binomial_threshold  # noqa: E402
import pilot_word_vs_vowel as Pv  # noqa: E402
import timing_study as TS_MOD  # noqa: E402

OUT_DIR = REPO / "results" / "timing_study"
K_MAIN, G_MAIN, SEED = 5, 12, 0
N_PERM = 200


def boot_ci(vals, seed=0):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (10000, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
                ci=[round(float(lo), 4), round(float(hi), 4)])


# ============================================================================
# 1. T2 Clean Deduplicated Feature Sets & Ablation
# ============================================================================
def load_clean_audio_features(path: Path, variant: str | None = None):
    """Build strictly deduplicated acoustic feature subsets:
       - T_pure (21-d): on_1..4, off_1..4, dur_1..4, nseg_1..4 (16) + isi_1..3 (3) + std(on) (1) + mean(dur) (1)
       - T_loud (2-d): peak_db, voiced_db
       - T_both (23-d): hstack([T_pure, T_loud])
       - T_dur1 (1-d): mean(dur)
       - T_frozen27 (27-d): exact legacy matrix from timing_study.py (includes duplicated dur_1..4)
    """
    per = {}
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["kind"] != "word":
                continue
            if variant is not None and r.get("variant") != variant:
                continue
            per.setdefault(r["subject"], []).append(r)

    out = {}
    base_cols = ([f"on_{k}" for k in range(1, 5)] + [f"off_{k}" for k in range(1, 5)] +
                 [f"dur_{k}" for k in range(1, 5)] + [f"nseg_{k}" for k in range(1, 5)])
    for s, rs in per.items():
        rs.sort(key=lambda r: int(r["eeg_row"]))
        rows = np.array([int(r["eeg_row"]) for r in rs])
        y = np.array([int(r["stim"]) - 6 for r in rs])
        clean = np.array([r.get("flag_word", "") == "" for r in rs])
        fl = lambda v: float(v) if v not in (None, "", "nan") else np.nan

        pure_list, loud_list, frozen_list = [], [], []
        for r in rs:
            b16 = [float(r[c]) for c in base_cols]
            ons = [float(r[f"on_{k}"]) for k in range(1, 5)]
            durs = [float(r[f"dur_{k}"]) for k in range(1, 5)]
            isi = [ons[k] - ons[k - 1] for k in range(1, 4)]
            std_on = float(np.std(ons))
            mean_dur = float(np.mean(durs))
            pk, vd = fl(r["peak_db"]), fl(r["voiced_db"])
            pure_list.append(b16 + isi + [std_on, mean_dur])                   # 16 + 3 + 2 = 21
            loud_list.append([pk, vd])                                         # 2
            frozen_list.append(b16 + durs + isi + [std_on, pk, vd, mean_dur])  # 16 + 4 + 3 + 4 = 27

        T_pure = np.array(pure_list, dtype=np.float64)
        T_loud = np.array(loud_list, dtype=np.float64)
        T_both = np.hstack([T_pure, T_loud])
        T_dur1 = T_pure[:, -1:]
        T_froz = np.array(frozen_list, dtype=np.float64)
        assert T_pure.shape[1] == 21 and T_loud.shape[1] == 2 and T_both.shape[1] == 23 and T_froz.shape[1] == 27
        out[s] = dict(rows=rows, y=y, clean=clean, pure21=T_pure, loud2=T_loud,
                      both23=T_both, dur1=T_dur1, frozen27=T_froz)
    return out


def cv_lr_impute(F: np.ndarray, y: np.ndarray, splits):
    pred = np.full(len(y), -1)
    for tr, te in splits:
        col_m = np.nanmean(F[tr], axis=0)
        Ftr = np.where(np.isnan(F[tr]), col_m[None, :], F[tr])
        Fte = np.where(np.isnan(F[te]), col_m[None, :], F[te])
        sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(Ftr), y[tr])
        pred[te] = clf.predict(sc.transform(Fte))
    return float(balanced_accuracy_score(y, pred))


def block_perm_lr(F, y, splits, n_perm=N_PERM, seed=SEED):
    change = np.where(np.diff(y) != 0)[0] + 1
    starts, ends = np.r_[0, change], np.r_[change, len(y)]
    lab0 = y[starts]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        lab = rng.permutation(lab0)
        yp = np.concatenate([np.full(e - st, lab[i]) for i, (st, e) in enumerate(zip(starts, ends))])
        if any(len(np.unique(yp[tr])) < 6 for tr, _ in splits):
            continue
        null.append(cv_lr_impute(F, yp, splits))
    return np.array(null)


def run_t2_clean():
    print("[1/4] Running T2 deduplicated pure-timing vs. loudness ablation...")
    main_d = load_clean_audio_features(OUT_DIR / "annotations.csv")
    m1_d = load_clean_audio_features(OUT_DIR / "annotations_sensitivity.csv", variant="minus1")
    p1_d = load_clean_audio_features(OUT_DIR / "annotations_sensitivity.csv", variant="plus1")

    per_sub = []
    for s in SUBJECTS:
        d = main_d[s]
        m = d["clean"]
        rows, y = d["rows"][m], d["y"][m]
        splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
        TS_MOD.assert_splits_mc(splits, rows, y, G_MAIN)
        bthr = float(binomial_threshold(len(y), p0=1.0 / 6.0))

        row = {"subject": s, "n": int(m.sum()), "binom_thr": round(bthr, 4)}
        for k in ("pure21", "loud2", "both23", "dur1", "frozen27"):
            ba = cv_lr_impute(d[k][m], y, splits)
            row[k] = round(ba, 4)
            row[f"{k}_above"] = bool(ba >= bthr)

        # Permutation p on pure21 & loud2
        for k in ("pure21", "loud2"):
            null = block_perm_lr(d[k][m], y, splits)
            row[f"{k}_perm_p"] = round(float((1 + (null >= row[k]).sum()) / (1 + len(null))), 4)

        # +/-1 dB sensitivity on pure21 (clean trials of each variant)
        for vname, vd in (("minus1", m1_d[s]), ("plus1", p1_d[s])):
            mv = vd["clean"]
            spv = Pv.time_blocked_splits(vd["rows"][mv], K_MAIN, G_MAIN)
            TS_MOD.assert_splits_mc(spv, vd["rows"][mv], vd["y"][mv], G_MAIN)
            row[f"pure21_{vname}"] = round(cv_lr_impute(vd["pure21"][mv], vd["y"][mv], spv), 4)
        per_sub.append(row)

    summary = {}
    for k in ("pure21", "loud2", "both23", "dur1", "frozen27", "pure21_minus1", "pure21_plus1"):
        summary[k] = boot_ci([r[k] for r in per_sub])
    summary["pure21_above_binom"] = sum(r["pure21_above"] for r in per_sub)
    summary["pure21_perm_sig"] = sum(r["pure21_perm_p"] < 0.05 for r in per_sub)
    summary["loud2_above_binom"] = sum(r["loud2_above"] for r in per_sub)
    summary["loud2_perm_sig"] = sum(r["loud2_perm_p"] < 0.05 for r in per_sub)
    summary["pure21_vs_both23_p"] = round(float(stats.wilcoxon(
        [r["pure21"] for r in per_sub], [r["both23"] for r in per_sub]).pvalue), 4)
    summary["pure21_vs_frozen27_p"] = round(float(stats.wilcoxon(
        [r["pure21"] for r in per_sub], [r["frozen27"] for r in per_sub]).pvalue), 4)
    print("  T2_clean summary:", json.dumps(summary, indent=2))
    return dict(subjects=per_sub, summary=summary)


# ============================================================================
# 2. T3c Regularized PCA + Nested-CV Ridge Duration Prediction
# ============================================================================
def t3c_subject(s: str):
    X_all, stim_all, _, rows_all = TS_MOD.load_overt(s)
    mw = stim_all >= 6
    X, rows = X_all[mw], rows_all[mw]
    E100 = TS_MOD.lp8_resample(X, 128, 100)  # (n, 6, 400)

    # Align annotations by eeg_row (rows in cache are 0-based; annotations are 1-based)
    aud_d = load_clean_audio_features(OUT_DIR / "annotations.csv")[s]
    align = {int(r) - 1: i for i, r in enumerate(aud_d["rows"])}
    idx_a = np.array([align[int(r)] for r in rows])
    dur_mat = aud_d["pure21"][idx_a, 8:12]  # dur_1..4

    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    wins = ((0.70, 1.75), (1.50, 2.55), (2.30, 3.35), (3.10, 4.00))
    alphas = (1.0, 10.0, 100.0, 1000.0, 10000.0)
    k_pcs = (5, 10, 15)

    out = {"subject": s, "n": int(len(rows)), "pca_nested_ridge": {}, "bp_nested_ridge": {}}
    E_env = Pv.band_envelope(X)

    for wk, (w0, w1) in enumerate(wins):
        a0, b0 = int(w0 * 100), int(w1 * 100)
        Xw = TS_MOD.lp8_resample(E100[:, :, a0:b0], 100, 32).reshape(len(rows), -1)  # ~198-d
        Xbp = Pv.env_feats(E_env, [(w0, w1)], "log")  # compact 30-d window bandpower
        tgt = dur_mat[:, wk]
        ss_tot = float(((tgt - tgt.mean()) ** 2).sum()) + 1e-12

        # Method A: Fold-wise PCA + Nested-CV Ridge on 32 Hz waveforms
        oof_pca = np.full(len(tgt), np.nan)
        for tr, te in splits:
            # Inner 4-fold contiguous CV on training fold (already sorted by acquisition row)
            inner_kf = KFold(n_splits=4, shuffle=False)
            best_score, best_cfg = -1e9, (5, 1000.0)
            for kp in k_pcs:
                for alp in alphas:
                    iscs = []
                    for itr, iva in inner_kf.split(tr):
                        ti, vi = tr[itr], tr[iva]
                        sc = StandardScaler().fit(Xw[ti])
                        n_comp = min(kp, len(ti) - 1, Xw.shape[1])
                        pca = PCA(n_components=n_comp, random_state=SEED).fit(sc.transform(Xw[ti]))
                        reg = Ridge(alpha=alp).fit(pca.transform(sc.transform(Xw[ti])), tgt[ti])
                        pred_v = reg.predict(pca.transform(sc.transform(Xw[vi])))
                        iscs.append(-float(np.mean((tgt[vi] - pred_v) ** 2)))
                    sc_m = float(np.mean(iscs))
                    if sc_m > best_score:
                        best_score, best_cfg = sc_m, (kp, alp)
            kp_b, alp_b = best_cfg
            sc = StandardScaler().fit(Xw[tr])
            pca = PCA(n_components=min(kp_b, len(tr) - 1, Xw.shape[1]), random_state=SEED).fit(sc.transform(Xw[tr]))
            reg = Ridge(alpha=alp_b).fit(pca.transform(sc.transform(Xw[tr])), tgt[tr])
            oof_pca[te] = reg.predict(pca.transform(sc.transform(Xw[te])))

        r2_pca = float(1.0 - ((tgt - oof_pca) ** 2).sum() / ss_tot)
        # Shuffled null (within test folds, 200 perms)
        rng = np.random.default_rng(SEED + 10 + wk)
        null_pca = []
        for _ in range(200):
            o2 = oof_pca.copy()
            for _, te in splits:
                o2[te] = rng.permutation(o2[te])
            null_pca.append(float(1.0 - ((tgt - o2) ** 2).sum() / ss_tot))
        null_m = float(np.mean(null_pca))
        p_pca = float((1 + (np.array(null_pca) >= r2_pca).sum()) / (1 + len(null_pca)))
        out["pca_nested_ridge"][f"win{wk+1}"] = dict(
            r2=round(r2_pca, 4), null_mean=round(null_m, 4),
            delta=round(r2_pca - null_m, 4), p=round(p_pca, 4),
        )

        # Method B: Compact 30-d window log-bandpower + Nested-CV Ridge
        oof_bp = np.full(len(tgt), np.nan)
        for tr, te in splits:
            inner_kf = KFold(n_splits=4, shuffle=False)
            best_score, best_alp = -1e9, 100.0
            for alp in alphas:
                iscs = []
                for itr, iva in inner_kf.split(tr):
                    ti, vi = tr[itr], tr[iva]
                    sc = StandardScaler().fit(Xbp[ti])
                    reg = Ridge(alpha=alp).fit(sc.transform(Xbp[ti]), tgt[ti])
                    iscs.append(-float(np.mean((tgt[vi] - reg.predict(sc.transform(Xbp[vi]))) ** 2)))
                if float(np.mean(iscs)) > best_score:
                    best_score, best_alp = float(np.mean(iscs)), alp
            sc = StandardScaler().fit(Xbp[tr])
            reg = Ridge(alpha=best_alp).fit(sc.transform(Xbp[tr]), tgt[tr])
            oof_bp[te] = reg.predict(sc.transform(Xbp[te]))
        r2_bp = float(1.0 - ((tgt - oof_bp) ** 2).sum() / ss_tot)
        null_bp = []
        for _ in range(200):
            o2 = oof_bp.copy()
            for _, te in splits:
                o2[te] = rng.permutation(o2[te])
            null_bp.append(float(1.0 - ((tgt - o2) ** 2).sum() / ss_tot))
        nm_bp = float(np.mean(null_bp))
        p_bp = float((1 + (np.array(null_bp) >= r2_bp).sum()) / (1 + len(null_bp)))
        out["bp_nested_ridge"][f"win{wk+1}"] = dict(
            r2=round(r2_bp, 4), null_mean=round(nm_bp, 4),
            delta=round(r2_bp - nm_bp, 4), p=round(p_bp, 4),
        )
    return out


def run_t3c_reg():
    print("[2/4] Running T3c overfitting-controlled PCA + Nested-CV Ridge duration regression...")
    res = Parallel(n_jobs=8)(delayed(t3c_subject)(s) for s in SUBJECTS)
    summary = {}
    for meth in ("pca_nested_ridge", "bp_nested_ridge"):
        summary[meth] = {}
        for wk in ("win1", "win2", "win3", "win4"):
            r2s = [r[meth][wk]["r2"] for r in res]
            nms = [r[meth][wk]["null_mean"] for r in res]
            ds = [r[meth][wk]["delta"] for r in res]
            ps = [r[meth][wk]["p"] for r in res]
            pw = float(stats.wilcoxon(ds, alternative="greater").pvalue)
            summary[meth][wk] = dict(
                r2=boot_ci(r2s), null_mean=round(float(np.mean(nms)), 4),
                delta=boot_ci(ds), wilcoxon_gt_p=round(pw, 4),
                n_pos=sum(x > 0 for x in ds), n_indiv_sig=sum(x < 0.05 for x in ps),
            )
    print("  T3c_reg PCA-Nested-Ridge summary:", json.dumps(summary["pca_nested_ridge"], indent=2))
    print("  T3c_reg BP-Nested-Ridge summary:", json.dumps(summary["bp_nested_ridge"], indent=2))
    return dict(subjects=res, summary=summary)


# ============================================================================
# 3. T4 Linear Nested-CV & Nonlinear (KRR-RBF, Random Forest) Residualization
# ============================================================================
def residualize_cv(F: np.ndarray, T: np.ndarray, y: np.ndarray, splits, method: str) -> float:
    oof = np.full(len(y), -1)
    for tr, te in splits:
        # Fold-wise median/mean imputation on T
        col_m = np.nanmean(T[tr], axis=0)
        T_imp = np.where(np.isnan(T), col_m[None, :], T)
        scT = StandardScaler().fit(T_imp[tr])
        scF = StandardScaler().fit(F[tr])
        Ttr, Tte = scT.transform(T_imp[tr]), scT.transform(T_imp[te])
        Ftr, Fte = scF.transform(F[tr]), scF.transform(F[te])

        if method == "ridge_fixed10":
            reg = Ridge(alpha=10.0).fit(Ttr, Ftr)
            P_tr, P_te = reg.predict(Ttr), reg.predict(Tte)
        elif method == "ridge_nested":
            inner_kf = KFold(n_splits=4, shuffle=False)
            best_s, best_a = -1e9, 10.0
            for alp in (0.1, 1.0, 10.0, 100.0, 1000.0):
                mses = []
                for itr, iva in inner_kf.split(Ttr):
                    r = Ridge(alpha=alp).fit(Ttr[itr], Ftr[itr])
                    mses.append(-float(np.mean((Ftr[iva] - r.predict(Ttr[iva])) ** 2)))
                if float(np.mean(mses)) > best_s:
                    best_s, best_a = float(np.mean(mses)), alp
            reg = Ridge(alpha=best_a).fit(Ttr, Ftr)
            P_tr, P_te = reg.predict(Ttr), reg.predict(Tte)
        elif method == "krr_rbf_nested":
            inner_kf = KFold(n_splits=4, shuffle=False)
            best_s, best_cfg = -1e9, (1.0, 0.05)
            d_inv = 1.0 / max(Ttr.shape[1], 1)
            for alp in (0.1, 1.0, 10.0, 100.0):
                for gam in (d_inv * 0.25, d_inv, d_inv * 4.0):
                    mses = []
                    for itr, iva in inner_kf.split(Ttr):
                        r = KernelRidge(alpha=alp, kernel="rbf", gamma=gam).fit(Ttr[itr], Ftr[itr])
                        mses.append(-float(np.mean((Ftr[iva] - r.predict(Ttr[iva])) ** 2)))
                    if float(np.mean(mses)) > best_s:
                        best_s, best_cfg = float(np.mean(mses)), (alp, gam)
            reg = KernelRidge(alpha=best_cfg[0], kernel="rbf", gamma=best_cfg[1]).fit(Ttr, Ftr)
            P_tr, P_te = reg.predict(Ttr), reg.predict(Tte)
        elif method == "rf_nonlin":
            # Out-of-fold predictions inside training fold to prevent RF in-sample overfitting destroying Ftr variance!
            inner_kf = KFold(n_splits=4, shuffle=False)
            P_tr = np.zeros_like(Ftr)
            for itr, iva in inner_kf.split(Ttr):
                rf_in = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=3,
                                              random_state=SEED, n_jobs=1).fit(Ttr[itr], Ftr[itr])
                P_tr[iva] = rf_in.predict(Ttr[iva])
            rf_full = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=3,
                                            random_state=SEED, n_jobs=1).fit(Ttr, Ftr)
            P_te = rf_full.predict(Tte)
        else:
            raise ValueError(method)

        Frtr, Frte = Ftr - P_tr, Fte - P_te
        oof[te] = Pv.fit_predict(Frtr, y[tr], Frte)
    return float(balanced_accuracy_score(y, oof))


def t4_nonlin_subject(s: str):
    X_all, stim_all, _, rows_all = TS_MOD.load_overt(s)
    mw = stim_all >= 6
    X, y, rows = X_all[mw], stim_all[mw] - 6, rows_all[mw]
    F = Pv.welch_feats(X, "log")
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    TS_MOD.assert_splits_mc(splits, rows, y, G_MAIN)
    bthr = float(binomial_threshold(len(y), p0=1.0 / 6.0))

    aud_d = load_clean_audio_features(OUT_DIR / "annotations.csv")[s]
    align = {int(r) - 1: i for i, r in enumerate(aud_d["rows"])}
    idx_a = np.array([align[int(r)] for r in rows])

    p1 = cv_lr_impute(F, y, splits)
    out = {"subject": s, "p1": round(p1, 4), "binom_thr": round(bthr, 4)}
    for tset in ("pure21", "both23"):
        T = aud_d[tset][idx_a]
        for meth in ("ridge_fixed10", "ridge_nested", "krr_rbf_nested", "rf_nonlin"):
            ba = residualize_cv(F, T, y, splits, meth)
            out[f"{tset}_{meth}"] = round(ba, 4)
    # Also fusion with clean pure21 vs pure21 alone (all word trials imputed)
    T21 = aud_d["pure21"][idx_a]
    out["pure21_all_only"] = round(cv_lr_impute(T21, y, splits), 4)
    out["pure21_all_comb"] = round(cv_lr_impute(np.hstack([F, T21]), y, splits), 4)
    return out


def run_t4_nonlin():
    print("[3/4] Running T4 Nested-CV linear + nonlinear (KRR-RBF, RF) residualization robustness battery...")
    res = Parallel(n_jobs=8)(delayed(t4_nonlin_subject)(s) for s in SUBJECTS)
    p1 = np.array([r["p1"] for r in res])
    bthrs = np.array([r["binom_thr"] for r in res])
    summary = {"p1": boot_ci(p1)}
    for tset in ("pure21", "both23"):
        for meth in ("ridge_fixed10", "ridge_nested", "krr_rbf_nested", "rf_nonlin"):
            k = f"{tset}_{meth}"
            arr = np.array([r[k] for r in res])
            summary[k] = dict(
                **boot_ci(arr),
                delta_vs_p1=round(float((arr - p1).mean()), 4),
                n_decreased=int((arr < p1).sum()),
                p_vs_p1_wilcoxon=round(float(stats.wilcoxon(arr, p1).pvalue), 4),
                p_vs_chance_t=round(float(stats.ttest_1samp(arr, 1.0 / 6.0).pvalue), 4),
                p_vs_chance_w=round(float(stats.wilcoxon(arr - 1.0 / 6.0).pvalue), 4),
                n_above_binom=int((arr >= bthrs).sum()),
            )
    c_only = np.array([r["pure21_all_only"] for r in res])
    c_comb = np.array([r["pure21_all_comb"] for r in res])
    summary["fusion_pure21"] = dict(
        timing_only=boot_ci(c_only), combined=boot_ci(c_comb),
        delta=round(float((c_comb - c_only).mean()), 4),
        wilcoxon_p=round(float(stats.wilcoxon(c_comb, c_only).pvalue), 4),
    )
    print("  T4_nonlin summary:", json.dumps(summary, indent=2))
    return dict(subjects=res, summary=summary)


# ============================================================================
# 4. T7 Expanded Overt -> Imagined Transfer Battery (EA, TS, FB-TS, EEGNet)
# ============================================================================
def euclidean_align(X: np.ndarray) -> np.ndarray:
    """Unsupervised Euclidean Alignment (He & Wu, 2020, IEEE TBME):
       Whiten a set of trials X (n, C, T) by its own mean spatial covariance R^{-1/2}.
       Uses NO class labels; applied independently to source (overt) and target (imagined) domains."""
    X = X.astype(np.float64)
    X_zm = X - X.mean(axis=-1, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", X_zm, X_zm) / (X_zm.shape[-1] - 1)
    R = covs.mean(axis=0)
    R = R + 1e-6 * np.trace(R) / R.shape[0] * np.eye(R.shape[0])
    R_inv_sqrt = np.real(fractional_matrix_power(R, -0.5))
    return np.einsum("cd,ndt->nct", R_inv_sqrt, X_zm)


def lw_covs(X: np.ndarray) -> np.ndarray:
    out = []
    for i in range(len(X)):
        x = X[i] - X[i].mean(axis=-1, keepdims=True)
        lw = LedoitWolf(assume_centered=True).fit(x.T)
        C = lw.covariance_
        C = C + 1e-6 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
        out.append(C)
    return np.array(out)


def fb_ts_feats(X_tr: np.ndarray, X_te: np.ndarray, apply_ea: bool = True):
    """5-band Filter-Bank Riemannian Tangent Space (105-d) with optional per-domain EA."""
    ftr_list, fte_list = [], []
    for _, lo, hi in Pv.BANDS:
        sos = butter(4, [lo, hi], btype="bandpass", fs=128, output="sos")
        b_tr = sosfiltfilt(sos, X_tr.astype(np.float64), axis=-1)
        b_te = sosfiltfilt(sos, X_te.astype(np.float64), axis=-1)
        if apply_ea:
            b_tr = euclidean_align(b_tr)
            b_te = euclidean_align(b_te)
        ftr, fte = Pv.tangent_features(lw_covs(b_tr), lw_covs(b_te))
        ftr_list.append(ftr)
        fte_list.append(fte)
    return np.hstack(ftr_list), np.hstack(fte_list)


class CompactEEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018, JNE) adapted for 6-ch 128 Hz (512 samples) 6-class decoding."""
    def __init__(self, n_ch=6, n_times=512, n_cls=6, F1=8, D=2, F2=16, drop=0.35):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, 32), padding=(0, 16), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(drop),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_ch, n_times)
            flat = self.block2(self.block1(dummy)).numel()
        self.fc = nn.Linear(flat, n_cls)

    def forward(self, x):
        z = self.block2(self.block1(x))
        return self.fc(z.flatten(1))


def train_predict_eegnet(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int = 0, epochs: int = 60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Channel-wise z-score per domain (EA already aligned spatial covariance, standardize amplitude scale)
    m_tr, s_tr = X_tr.mean(axis=(0, 2), keepdims=True), X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    m_te, s_te = X_te.mean(axis=(0, 2), keepdims=True), X_te.std(axis=(0, 2), keepdims=True) + 1e-6
    Ztr = ((X_tr - m_tr) / s_tr).astype(np.float32)
    Zte = ((X_te - m_te) / s_te).astype(np.float32)

    cnts = np.bincount(y_tr, minlength=6).astype(np.float32)
    wts = torch.tensor(len(y_tr) / (6.0 * np.maximum(cnts, 1.0)), dtype=torch.float32)
    model = CompactEEGNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(weight=wts)

    Xt = torch.from_numpy(Ztr[:, None, :, :])
    yt = torch.from_numpy(y_tr.astype(np.int64))
    Xte_t = torch.from_numpy(Zte[:, None, :, :])

    model.train()
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    bs = 16
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(Xte_t).argmax(dim=1).numpy()
    return pred


def t7_multi_subject(s: str):
    X_all, stim_all, _, rows_all = TS_MOD.load_overt(s)
    mw = stim_all >= 6
    Xo, yo, rowo = X_all[mw], stim_all[mw] - 6, rows_all[mw]

    d = np.load(Pv.CACHE / f"{s}.npz")
    mi = (d["blink"] == 0) & (d["stim"] >= 6)
    o = np.argsort(d["row"][mi], kind="stable")
    Xi, yi = d["X128"][mi][o], d["stim"][mi][o].astype(int) - 6

    splits_o = Pv.time_blocked_splits(rowo, K_MAIN, G_MAIN)
    bthr_i = float(binomial_threshold(len(yi), p0=1.0 / 6.0))
    bthr_o = float(binomial_threshold(len(yo), p0=1.0 / 6.0))

    res = {"subject": s, "n_train": int(len(yo)), "n_test": int(len(yi)),
           "binom_thr_transfer": round(bthr_i, 4), "binom_thr_overt": round(bthr_o, 4)}

    # (1) Log-BP + L2-LR (frozen raw) & (2) Log-BP + Target Z-score Domain Alignment (T-Align)
    Fo, Fi = Pv.welch_feats(Xo, "log"), Pv.welch_feats(Xi, "log")
    sc_o = StandardScaler().fit(Fo)
    sc_i = StandardScaler().fit(Fi)  # Unsupervised target-domain alignment (no labels!)
    lr_raw = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc_o.transform(Fo), yo)
    ba_bp_raw = float(balanced_accuracy_score(yi, lr_raw.predict(sc_o.transform(Fi))))
    ba_bp_talign = float(balanced_accuracy_score(yi, lr_raw.predict(sc_i.transform(Fi))))
    ov_bp = cv_lr_impute(Fo, yo, splits_o)

    # Shuffle p for T-Align
    rng = np.random.default_rng(SEED)
    null_ta = []
    Fo_z, Fi_z = sc_o.transform(Fo), sc_i.transform(Fi)
    for _ in range(N_PERM):
        yl = rng.permutation(yo)
        clf_n = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Fo_z, yl)
        null_ta.append(float(balanced_accuracy_score(yi, clf_n.predict(Fi_z))))
    p_ta = float((1 + (np.array(null_ta) >= ba_bp_talign).sum()) / (1 + len(null_ta)))

    res["logbp_raw"] = dict(overt_cv=round(ov_bp, 4), transfer=round(ba_bp_raw, 4), above_binom=bool(ba_bp_raw >= bthr_i))
    res["logbp_talign"] = dict(overt_cv=round(ov_bp, 4), transfer=round(ba_bp_talign, 4),
                               above_binom=bool(ba_bp_talign >= bthr_i), shuffle_p=round(p_ta, 4))

    # (3) Riemannian Tangent Space (21-d) raw & + Unsupervised Euclidean Alignment (EA)
    Xo_ea, Xi_ea = euclidean_align(Xo), euclidean_align(Xi)
    # Within-overt CV for TS+EA (EA computed separately on each fold's train & test — zero leakage!)
    pred_ov_ts = np.full(len(yo), -1)
    for tr, te in splits_o:
        Ftr, Fte = Pv.tangent_features(lw_covs(euclidean_align(Xo[tr])), lw_covs(euclidean_align(Xo[te])))
        pred_ov_ts[te] = Pv.fit_predict(Ftr, yo[tr], Fte)
    ov_ts_ea = float(balanced_accuracy_score(yo, pred_ov_ts))

    # Transfer TS raw
    Ftr_r, Fte_r = Pv.tangent_features(lw_covs(Xo), lw_covs(Xi))
    ba_ts_raw = float(balanced_accuracy_score(yi, Pv.fit_predict(Ftr_r, yo, Fte_r)))
    # Transfer TS + EA
    Ftr_e, Fte_e = Pv.tangent_features(lw_covs(Xo_ea), lw_covs(Xi_ea))
    ba_ts_ea = float(balanced_accuracy_score(yi, Pv.fit_predict(Ftr_e, yo, Fte_e)))
    sc_e = StandardScaler().fit(Ftr_e)
    Ftr_ez, Fte_ez = sc_e.transform(Ftr_e), sc_e.transform(Fte_e)
    null_ts = []
    for _ in range(N_PERM):
        yl = rng.permutation(yo)
        clf_n = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Ftr_ez, yl)
        null_ts.append(float(balanced_accuracy_score(yi, clf_n.predict(Fte_ez))))
    p_ts = float((1 + (np.array(null_ts) >= ba_ts_ea).sum()) / (1 + len(null_ts)))
    res["ts_raw"] = dict(overt_cv=round(ov_ts_ea, 4), transfer=round(ba_ts_raw, 4), above_binom=bool(ba_ts_raw >= bthr_i))
    res["ts_ea"] = dict(overt_cv=round(ov_ts_ea, 4), transfer=round(ba_ts_ea, 4),
                        above_binom=bool(ba_ts_ea >= bthr_i), shuffle_p=round(p_ts, 4))

    # (4) Filter-Bank Riemannian Tangent Space (105-d) + Unsupervised EA
    pred_ov_fb = np.full(len(yo), -1)
    for tr, te in splits_o:
        Ftr, Fte = fb_ts_feats(Xo[tr], Xo[te], apply_ea=True)
        pred_ov_fb[te] = Pv.fit_predict(Ftr, yo[tr], Fte)
    ov_fb_ea = float(balanced_accuracy_score(yo, pred_ov_fb))
    Ftr_fb, Fte_fb = fb_ts_feats(Xo, Xi, apply_ea=True)
    ba_fb_ea = float(balanced_accuracy_score(yi, Pv.fit_predict(Ftr_fb, yo, Fte_fb)))
    sc_fb = StandardScaler().fit(Ftr_fb)
    Ftr_fbz, Fte_fbz = sc_fb.transform(Ftr_fb), sc_fb.transform(Fte_fb)
    null_fb = []
    for _ in range(N_PERM):
        yl = rng.permutation(yo)
        clf_n = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Ftr_fbz, yl)
        null_fb.append(float(balanced_accuracy_score(yi, clf_n.predict(Fte_fbz))))
    p_fb = float((1 + (np.array(null_fb) >= ba_fb_ea).sum()) / (1 + len(null_fb)))
    res["fbts_ea"] = dict(overt_cv=round(ov_fb_ea, 4), transfer=round(ba_fb_ea, 4),
                          above_binom=bool(ba_fb_ea >= bthr_i), shuffle_p=round(p_fb, 4))

    # (5) EEGNet-8,2 (PyTorch) + Unsupervised EA
    pred_ov_en = np.full(len(yo), -1)
    for fi, (tr, te) in enumerate(splits_o):
        pred_ov_en[te] = train_predict_eegnet(euclidean_align(Xo[tr]), yo[tr], euclidean_align(Xo[te]), seed=SEED + fi)
    ov_en = float(balanced_accuracy_score(yo, pred_ov_en))
    # Average over 3 seeds for stable transfer estimate
    tr_preds = [float(balanced_accuracy_score(yi, train_predict_eegnet(Xo_ea, yo, Xi_ea, seed=SEED + sd))) for sd in range(3)]
    ba_en = float(np.mean(tr_preds))
    res["eegnet_ea"] = dict(overt_cv=round(ov_en, 4), transfer=round(ba_en, 4),
                            above_binom=bool(ba_en >= bthr_i))
    return res


def run_t7_multi():
    print("[4/4] Running T7 expanded transfer battery (T-Align, TS, TS+EA, FB-TS+EA, EEGNet+EA)...")
    t0 = time.time()
    # Run sequentially or with modest parallelism since PyTorch uses threads
    torch.set_num_threads(1)
    res = Parallel(n_jobs=6)(delayed(t7_multi_subject)(s) for s in SUBJECTS)
    summary = {}
    for k in ("logbp_raw", "logbp_talign", "ts_raw", "ts_ea", "fbts_ea", "eegnet_ea"):
        ov = np.array([r[k]["overt_cv"] for r in res])
        tr = np.array([r[k]["transfer"] for r in res])
        ab = sum(r[k]["above_binom"] for r in res)
        sh_sig = sum(r[k].get("shuffle_p", 1.0) < 0.05 for r in res) if "shuffle_p" in res[0][k] else None
        summary[k] = dict(
            overt_cv=boot_ci(ov), transfer=boot_ci(tr),
            n_above_binom=int(ab), n_shuffle_sig=sh_sig,
            p_overt_vs_transfer=round(float(stats.wilcoxon(ov, tr).pvalue), 4),
            p_transfer_vs_chance_t=round(float(stats.ttest_1samp(tr, 1.0 / 6.0).pvalue), 4),
        )
    print(f"  T7_multi completed in {time.time() - t0:.1f}s")
    print("  T7_multi summary:", json.dumps(summary, indent=2))
    return dict(subjects=res, summary=summary)


def main():
    t0 = time.time()
    out = {
        "meta": dict(date="2026-12-12", protocol=f"K={K_MAIN}, g={G_MAIN}, seed={SEED}",
                     note="Supplementary R1 revision analyses addressing Reviewer Major Comments 2, 3, and 4"),
        "t2_clean": run_t2_clean(),
        "t3c_reg": run_t3c_reg(),
        "t4_nonlin": run_t4_nonlin(),
        "t7_multi": run_t7_multi(),
    }
    dest = OUT_DIR / "revision_r1.json"
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {dest} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
