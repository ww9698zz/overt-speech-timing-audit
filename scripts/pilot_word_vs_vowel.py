# -*- coding: utf-8 -*-
"""Cache builder and shared helpers for analyses of imagined and overt trials (temporally blocked splits,
band-power features, ERP templates, tangent-space features, removal of evoked components, injections).

The pilot analyses of imagined command words versus imagined vowels in this module are exploratory and are not
part of the manuscript; `timing_study.py t6` and the revision scripts use the cache and the helper functions.

Usage:
  python scripts/pilot_word_vs_vowel.py cache   # per-subject cache of imagined trials
  python scripts/pilot_word_vs_vowel.py test    # unit tests of the splits and of the removal of evoked components
  python scripts/pilot_word_vs_vowel.py run     # pilot analyses -> results.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from io_uner import DOCUMENTED_COUNTS, SUBJECTS, data_root  # noqa: E402

OUT = REPO / "results" / "pilot_word_vs_vowel"
CACHE = OUT / "cache"
FS = 128
T = 512
N_CH = 6
BANDS = [("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("lowgamma", 30, 40)]
MODES = ("rel", "log")

# 时间窗（秒）。提示音时刻的依据：出声命令词试次的音频在约 1.0/1.8/2.6/3.4 s 出现发音，
# 想象命令词试次 ERP 在相同潜伏期出现小的时间锁相响应（见 cue_timing 图）。
CUE_TIMES = (0.9, 1.7, 2.5, 3.3)
WIN = {
    "whole": [(0.00, 4.00)],
    "onset": [(0.00, 0.45)],                       # 任务图像出现，两类都有
    "precue": [(0.45, 0.85)],                      # 起始响应之后、第一次提示音之前
    "cue1": [(0.85, 1.45)],
    "cue2": [(1.65, 2.25)],
    "cue3": [(2.45, 3.05)],
    "cue4": [(3.25, 3.85)],
    "cues": [(0.85, 1.45), (1.65, 2.25), (2.45, 3.05), (3.25, 3.85)],
    "intercue": [(1.45, 1.65), (2.25, 2.45), (3.05, 3.25), (3.85, 4.00)],
    "eventfree": [(0.45, 0.85), (1.45, 1.65), (2.25, 2.45), (3.05, 3.25), (3.85, 4.00)],
    "after_onset": [(0.45, 4.00)],
}
K_MAIN, G_MAIN = 5, 12          # 主设置：5 段，清空区 12 行 ≈ 一个采集块（12 个命令词试次，约 2.4 分钟）
G_SWEEP = (0, 1, 2, 4, 8, 12, 16, 24, 36)
N_JOBS = 8


# ---------------------------------------------------------------- 数据
def build_cache() -> None:
    """每个被试一个 npz：全部想象试次（元音与命令词），128 Hz。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    root = data_root()
    for s in SUBJECTS:
        f = CACHE / f"{s}.npz"
        if f.exists():
            continue
        eeg = loadmat(root / s / f"{s}_EEG.mat")["EEG"]
        assert eeg.shape[1] == 24579, eeg.shape
        mode = eeg[:, 24576].astype(int)
        stim = eeg[:, 24577].astype(int)
        art = eeg[:, 24578].astype(int)
        rows = np.where(mode == 1)[0]
        X = eeg[rows, :24576].reshape(len(rows), N_CH, 4096).astype(np.float64)
        X128 = resample_poly(X, 1, 8, axis=-1).astype(np.float32)
        y = (stim[rows] >= 6).astype(np.int8)
        blink = (art[rows] == 2).astype(np.int8)
        n_clean_words = int(((y == 1) & (blink == 0)).sum())
        assert n_clean_words == DOCUMENTED_COUNTS[s], (s, n_clean_words, DOCUMENTED_COUNTS[s])
        np.savez(f, X128=X128, y=y, blink=blink, row=rows.astype(np.int32), stim=stim[rows].astype(np.int8))
        print(f"{s}: {len(rows)} imagined trials, blink-free words = {n_clean_words} (= published n)")


def load_subject(s: str, blink_free: bool = True):
    """返回按采集行排序的 (X, y, rows)。y=1 命令词，0 元音。"""
    d = np.load(CACHE / f"{s}.npz")
    m = d["blink"] == 0 if blink_free else np.ones(len(d["y"]), bool)
    X, y, r = d["X128"][m], d["y"][m].astype(int), d["row"][m].astype(int)
    o = np.argsort(r, kind="stable")
    return X[o], y[o], r[o]


# ---------------------------------------------------------------- 划分
def time_blocked_splits(rows: np.ndarray, K: int = K_MAIN, g: int = G_MAIN):
    """时间连续分块：rows 是每个试次的采集行号（唯一）。按行号排序后均切 K 段。
    第 f 折：测试 = 第 f 段；训练 = 行号 < 段首行 − g 或 > 段末行 + g 的试次。"""
    order = np.argsort(rows, kind="stable")
    n = len(rows)
    bounds = np.linspace(0, n, K + 1).astype(int)
    splits = []
    for f in range(K):
        te = order[bounds[f]:bounds[f + 1]]
        lo, hi = rows[te].min(), rows[te].max()
        keep = np.ones(n, bool)
        keep[bounds[f]:bounds[f + 1]] = False
        tr = order[keep]
        tr = tr[(rows[tr] < lo - g) | (rows[tr] > hi + g)]
        splits.append((np.sort(tr), np.sort(te)))
    return splits


def check_splits(splits, rows: np.ndarray, y: np.ndarray, g: int) -> None:
    """每个试次恰好被测试一次；训练/测试不相交；训练行与测试行的采集行距 > g；训练集含两类。"""
    seen = np.zeros(len(rows), bool)
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0, "训练/测试相交"
        assert not seen[te].any(), "试次被测试多次"
        seen[te] = True
        d = np.abs(rows[tr][:, None] - rows[te][None, :])
        assert d.min() > g, f"清空区不足：最小行距 {d.min()}，要求 > {g}"
        assert set(y[tr].tolist()) == {0, 1}, "训练折缺类"
    assert seen.all(), "有试次未被测试"


def random_guarded_splits(rows: np.ndarray, y: np.ndarray, seed: int, g: int, k: int = 5):
    """随机分层 K 折 + 清空区：训练集中与任一测试试次采集行距 <= g 的试次移出训练集。"""
    out = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(rows, y):
        near = (np.abs(rows[tr][:, None] - rows[te][None, :]) <= g).any(axis=1)
        out.append((tr[~near], te))
    return out


# ---------------------------------------------------------------- 解码
def fit_predict(Ftr, ytr, Fte):
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(Ftr), ytr)
    return clf.predict(sc.transform(Fte))


def cv_predict(F, y, splits):
    pred = np.full(len(y), -1)
    for tr, te in splits:
        assert set(y[tr].tolist()) == {0, 1}, "训练折缺类"
        pred[te] = fit_predict(F[tr], y[tr], F[te])
    assert (pred >= 0).all()
    return pred


def cv_ba(F, y, splits) -> float:
    return float(balanced_accuracy_score(y, cv_predict(F, y, splits)))


def cv_ba_or_nan(F, y, splits) -> float:
    """有折训练集缺类时返回 NaN（随机折 + 大清空区会这样：被挖掉的邻居恰好都是同一类）。"""
    try:
        return cv_ba(F, y, splits)
    except AssertionError:
        return float("nan")


def cv_ba_custom(feature_fn, y, splits) -> float:
    """feature_fn(tr, te) -> (F_train, F_test)；用于依赖训练折的特征（切空间、模板去除）。"""
    pred = np.full(len(y), -1)
    for tr, te in splits:
        Ftr, Fte = feature_fn(tr, te)
        pred[te] = fit_predict(Ftr, y[tr], Fte)
    assert (pred >= 0).all()
    return float(balanced_accuracy_score(y, pred))


def run_lengths(y: np.ndarray):
    change = np.where(np.diff(y) != 0)[0] + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(y)]
    return starts, ends


def permutation_p(F, y, rows, K=K_MAIN, g=G_MAIN, n_perm=200, seed=0) -> float:
    """块级标签置换：以采集顺序中同类连续段为单位置换标签（保留段时间自相关），重跑同一划分。"""
    splits = time_blocked_splits(rows, K, g)
    obs = cv_ba(F, y, splits)
    starts, ends = run_lengths(y)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        lab = rng.integers(0, 2, size=len(starts))
        yp = np.concatenate([np.full(e - st, lab[i]) for i, (st, e) in enumerate(zip(starts, ends))])
        if len(np.unique(yp)) < 2:
            continue
        try:
            null.append(cv_ba(F, yp, splits))
        except AssertionError:          # 置换后某折训练集缺类
            continue
    return float((1 + np.sum(np.array(null) >= obs)) / (1 + len(null)))


# ---------------------------------------------------------------- 特征
def seg(w):
    lo, hi = int(round(w[0] * FS)), int(round(w[1] * FS))
    return lo, max(hi, lo + 2)


def welch_feats(X, mode: str, nperseg: int = 256) -> np.ndarray:
    """整段 Welch 谱的带功率，6 通道 × 5 频带。rel = 相对功率（与 src/features/bandpower.py 相同），log = 对数绝对功率。"""
    fr, p = welch(X.astype(np.float64), fs=FS, nperseg=nperseg, axis=-1)
    bp = np.stack([p[..., (fr >= lo) & (fr < hi)].sum(-1) for _, lo, hi in BANDS], -1)
    bp = bp / (p.sum(-1)[..., None] + 1e-12) if mode == "rel" else np.log10(bp + 1e-12)
    return bp.reshape(len(X), -1)


def band_envelope(X) -> np.ndarray:
    """滤波器组带限功率包络：每个频带零相位带通后平方，(n, 6, 5, 512)。"""
    X = X.astype(np.float64)
    E = np.empty((X.shape[0], N_CH, len(BANDS), T))
    for b, (_, lo, hi) in enumerate(BANDS):
        sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
        z = sosfiltfilt(sos, X, axis=-1)
        E[:, :, b, :] = z * z
    return E


def env_feats(E, windows, mode: str) -> np.ndarray:
    """各时间窗内的带功率，窗间取平均，6 通道 × 5 频带。"""
    P = np.mean([E[..., a:b].mean(-1) for a, b in (seg(w) for w in windows)], axis=0)
    P = P / (P.sum(-1, keepdims=True) + 1e-12) if mode == "rel" else np.log10(P + 1e-12)
    return P.reshape(len(P), -1)


def cov_matrices(X) -> np.ndarray:
    Z = X.astype(np.float64) - X.mean(-1, keepdims=True)
    C = np.einsum("nct,ndt->ncd", Z, Z) / (Z.shape[-1] - 1)
    return C + 1e-6 * np.trace(C, axis1=1, axis2=2)[:, None, None] * np.eye(N_CH) / N_CH


def _sym_fn(C, fn):
    w, V = np.linalg.eigh(C)
    return (V * fn(w)) @ V.T


def tangent_features(C_train, C_other):
    """切空间映射（参考点 = 训练折协方差的 log-Euclidean 均值），上三角 21 维。"""
    ref = _sym_fn(np.mean([_sym_fn(c, np.log) for c in C_train], axis=0), np.exp)
    w, V = np.linalg.eigh(ref)
    ref_isqrt = (V / np.sqrt(w)) @ V.T
    iu = np.triu_indices(N_CH)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))

    def tan(C):
        Tm = _sym_fn(ref_isqrt @ C @ ref_isqrt, np.log)
        return Tm[iu] * coef
    return np.array([tan(c) for c in C_train]), np.array([tan(c) for c in C_other])


def erp_template_feats(X, windows, tr, ytr) -> np.ndarray:
    """与训练折两类 ERP 模板的相关（逐通道），只用时间锁相信息。"""
    TW, TV = X[tr][ytr == 1].mean(0), X[tr][ytr == 0].mean(0)
    out = []
    for w in windows:
        a, b = seg(w)
        for Tm in (TW, TV):
            x = X[:, :, a:b] - X[:, :, a:b].mean(-1, keepdims=True)
            t = Tm[None, :, a:b] - Tm[None, :, a:b].mean(-1, keepdims=True)
            out.append((x * t).sum(-1) / (np.sqrt((x * x).sum(-1) * (t * t).sum(-1)) + 1e-12))
    return np.concatenate(out, axis=1)


def _shift_no_wrap(v, s):
    out = np.zeros_like(v)
    if s >= 0:
        out[s:] = v[:len(v) - s]
    else:
        out[:len(v) + s] = v[-s:]
    return out


def _window_mask(windows, taper=0.05):
    mask = np.zeros(T)
    for w in windows:
        a, b = seg(w)
        mask[a:b] = 1.0
    n = int(round(taper * FS))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    edges = np.where(np.diff(np.r_[0.0, mask]) != 0)[0]
    for e in edges:
        if mask[e] > 0:          # 上升沿
            mask[e:e + n] *= ramp
        else:                    # 下降沿
            mask[e - n:e] *= ramp[::-1]
    return mask


def remove_evoked(X, tr, ytr, windows, max_shift=3, lp=20.0):
    """把每个 trial 投影到训练折两类模板（及其 ±max_shift 个采样点的平移）张成的子空间并扣除。
    模板 = 训练折该类平均波形，经 lp Hz 零相位低通，且只在给定时间窗内非零。
    对所有 trial 做同样的操作，不用测试标签。模板里的噪声与诱发响应幅度相当时，去除不完全。"""
    mask = _window_mask(windows)
    sos = butter(4, lp, btype="lowpass", fs=FS, output="sos")
    TW = sosfiltfilt(sos, X[tr][ytr == 1].mean(0), axis=-1) * mask
    TV = sosfiltfilt(sos, X[tr][ytr == 0].mean(0), axis=-1) * mask
    Xr = X.astype(np.float64).copy()
    for ch in range(N_CH):
        A = np.stack([_shift_no_wrap(Tm[ch], s) for Tm in (TW, TV) for s in range(-max_shift, max_shift + 1)], axis=1)
        Q, _ = np.linalg.qr(A)
        Xr[:, ch, :] -= (Xr[:, ch, :] @ Q) @ Q.T
    return Xr


def inject(X, y, A, band="theta") -> np.ndarray:
    """阳性对照用：命令词 trial 的 theta 带成分幅度乘 (1 + A)。只用于检测能力评估。"""
    _, lo, hi = [b for b in BANDS if b[0] == band][0]
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    X2 = X.astype(np.float64).copy()
    X2[y == 1] += A * sosfiltfilt(sos, X[y == 1].astype(np.float64), axis=-1)
    return X2


# ---------------------------------------------------------------- 各分析块（逐被试）
def ladder_subject(s, seeds):
    res = {"subject": s}
    Xa, ya, ra = load_subject(s, blink_free=False)
    X, y, r = load_subject(s, blink_free=True)
    res["n_all"] = [int((ya == 1).sum()), int((ya == 0).sum())]
    res["n_clean"] = [int((y == 1).sum()), int((y == 0).sum())]
    for mode in MODES:
        Fa, Fc = welch_feats(Xa, mode), welch_feats(X, mode)
        rnd_all = [list(StratifiedKFold(5, shuffle=True, random_state=sd).split(Fa, ya)) for sd in seeds]
        rnd = [list(StratifiedKFold(5, shuffle=True, random_state=sd).split(Fc, y)) for sd in seeds]
        res[f"random_all_{mode}"] = float(np.mean([cv_ba(Fa, ya, sp) for sp in rnd_all]))
        res[f"random_clean_{mode}"] = float(np.mean([cv_ba(Fc, y, sp) for sp in rnd]))
        for g in (1, 2, 4):
            vals = [cv_ba_or_nan(Fc, y, random_guarded_splits(r, y, sd, g)) for sd in seeds]
            res[f"random_g{g}_{mode}"] = float(np.nanmean(vals))
            res[f"random_g{g}_valid_{mode}"] = int(np.sum(~np.isnan(vals)))
        for K in (5, 10):
            for g in G_SWEEP:
                sp = time_blocked_splits(r, K, g)
                check_splits(sp, r, y, g)
                res[f"blocked_K{K}_g{g}_{mode}"] = cv_ba(Fc, y, sp)
        sp_all = time_blocked_splits(ra, 5, 12)
        check_splits(sp_all, ra, ya, 12)
        res[f"blocked_K5_g12_all_{mode}"] = cv_ba(Fa, ya, sp_all)
    Ca, Cc = cov_matrices(Xa), cov_matrices(X)
    sp = time_blocked_splits(r, 5, 12)
    res["cov_random_all"] = float(np.mean([cv_ba_custom(lambda tr, te: tangent_features(Ca[tr], Ca[te]), ya, sp_) for sp_ in rnd_all]))
    res["cov_blocked_g12"] = cv_ba_custom(lambda tr, te: tangent_features(Cc[tr], Cc[te]), y, sp)
    res["test_word_fraction"] = [float((y[te] == 1).mean()) for _, te in sp]
    res["train_size"] = [int(len(tr)) for tr, _ in sp]
    return res


def env_band_feats(E, windows, b) -> np.ndarray:
    """单个频带的对数功率（6 维），用于按频带拆分。"""
    P = np.mean([E[:, :, b, a:c].mean(-1) for a, c in (seg(w) for w in windows)], axis=0)
    return np.log10(P + 1e-12)


def timecourse_subject(s, seeds):
    X, y, r = load_subject(s)
    sp = time_blocked_splits(r, K_MAIN, G_MAIN)
    check_splits(sp, r, y, G_MAIN)
    rnd = [list(StratifiedKFold(5, shuffle=True, random_state=sd).split(X[:, 0, 0], y)) for sd in seeds]
    E = band_envelope(X)
    res = {"subject": s}
    for mode in MODES:
        for name, windows in WIN.items():
            F = env_feats(E, windows, mode)
            res[f"set_{name}_{mode}"] = {"blocked": cv_ba(F, y, sp), "random": float(np.mean([cv_ba(F, y, q) for q in rnd]))}
    for name in ("whole", "onset", "precue", "cues", "eventfree"):
        for b, (band, _, _) in enumerate(BANDS):
            res[f"band_{name}_{band}"] = cv_ba(env_band_feats(E, WIN[name], b), y, sp)
    starts = np.round(np.arange(0.0, 4.0 - 0.4 + 1e-9, 0.05) * FS).astype(int)
    res["starts"] = starts.tolist()
    for mode in MODES:
        tc_b, tc_r = [], []
        for a in starts:
            F = env_feats(E, [(a / FS, (a + 51) / FS)], mode)
            tc_b.append(cv_ba(F, y, sp))
            tc_r.append(float(np.mean([cv_ba(F, y, q) for q in rnd])))
        res[f"tc_{mode}"] = {"blocked": tc_b, "random": tc_r}
    return res


def evoked_subject(s):
    X, y, r = load_subject(s)
    sp = time_blocked_splits(r, K_MAIN, G_MAIN)
    res = {"subject": s}
    ev_windows = WIN["onset"] + WIN["cues"]
    for mode in MODES:
        res[f"evoked_removed_{mode}"] = cv_ba_custom(
            lambda tr, te: (lambda Xr: (welch_feats(Xr[tr], mode), welch_feats(Xr[te], mode)))(remove_evoked(X, tr, y[tr], ev_windows)),
            y, sp)
    # 扣除时间锁相成分后，各时间窗的带功率解码
    names = ("whole", "onset", "cues", "eventfree")
    feats = {name: np.empty((len(y), 30)) for name in names}
    for tr, te in sp:
        Er = band_envelope(remove_evoked(X, tr, y[tr], ev_windows))
        for name in names:
            feats[name] = env_feats(Er, WIN[name], "log")
    for name in names:
        pred = np.full(len(y), -1)
        for tr, te in sp:
            pred[te] = fit_predict(feats[name][tr], y[tr], feats[name][te])
        res[f"evoked_removed_env_{name}"] = float(balanced_accuracy_score(y, pred))
    for name in ("whole", "onset", "precue", "cues", "eventfree"):
        res[f"erp_{name}"] = cv_ba_custom(
            lambda tr, te: (lambda F: (F[tr], F[te]))(erp_template_feats(X, WIN[name], tr, y[tr])), y, sp)
    return res


def perm_subject(s, seeds, n_perm=200):
    X, y, r = load_subject(s)
    E = band_envelope(X)
    res = {"subject": s}
    for cell, F in (("welch_whole_log", welch_feats(X, "log")),
                    ("env_eventfree_log", env_feats(E, WIN["eventfree"], "log")),
                    ("env_onset_log", env_feats(E, WIN["onset"], "log")),
                    ("env_precue_log", env_feats(E, WIN["precue"], "log")),
                    ("env_cues_log", env_feats(E, WIN["cues"], "log"))):
        res[cell] = permutation_p(F, y, r, n_perm=n_perm, seed=seeds[0] + SUBJECTS.index(s))
    return res


def loso_features(s):
    X, y, r = load_subject(s)
    E = band_envelope(X)
    feats = {f"welch_whole_{m}": welch_feats(X, m) for m in MODES}
    for name in ("onset", "precue", "eventfree", "whole"):
        for m in MODES:
            feats[f"env_{name}_{m}"] = env_feats(E, WIN[name], m)
    return feats, y


def run_loso(seeds):
    per = Parallel(n_jobs=N_JOBS)(delayed(loso_features)(s) for s in SUBJECTS)
    out = {}
    for key in per[0][0]:
        accs = []
        for i, s in enumerate(SUBJECTS):
            Ftr = np.concatenate([per[j][0][key] for j in range(len(SUBJECTS)) if j != i])
            ytr = np.concatenate([per[j][1] for j in range(len(SUBJECTS)) if j != i])
            accs.append(float(balanced_accuracy_score(per[i][1], fit_predict(Ftr, ytr, per[i][0][key]))))
        out[key] = accs
    return out


def positive_control_subject(s):
    X, y, r = load_subject(s)
    sp = time_blocked_splits(r, K_MAIN, G_MAIN)
    res = {"subject": s}
    for A in (0.0, 0.05, 0.1, 0.2):            # A=0 即实测数据，给出注入的基线
        X2 = inject(X, y, A)
        E = band_envelope(X2)
        for name in ("whole", "eventfree", "onset"):
            res[f"A{A}_{name}"] = cv_ba(env_feats(E, WIN[name], "log"), y, sp)
    return res


def cue_timing_subject(s):
    """提示音时刻的证据：想象试次 ERP（去眨眼）与出声命令词试次的音频包络。"""
    X, y, r = load_subject(s)
    sc = np.median(np.abs(X - np.median(X, axis=-1, keepdims=True))) * 1.4826 + 1e-12
    erp_w = (X[y == 1].mean(0) / sc).astype(np.float32)
    erp_v = (X[y == 0].mean(0) / sc).astype(np.float32)
    aud = loadmat(data_root() / s / f"{s}_Audio.mat")["Audio"]
    L = aud.shape[1]
    stim = aud[:, L - 2].astype(int)
    a = resample_poly(aud[stim >= 6, :L - 2], 256, 11025, axis=1)       # ≈1024 Hz
    c = np.cumsum(np.concatenate([np.zeros((a.shape[0], 1)), a ** 2], axis=1), axis=1)
    e = np.sqrt((c[:, 51:] - c[:, :-51]) / 51)                          # 50 ms RMS
    env_db = (10 * np.log10(e.mean(0) + 1e-12)).astype(np.float32)
    return {"subject": s, "erp_w": erp_w, "erp_v": erp_v, "audio_env": env_db}


# ---------------------------------------------------------------- 汇总与作图
def summarize(v):
    v = np.asarray(v, float)
    n_all = len(v)
    v = v[~np.isnan(v)]
    m, sd = v.mean(), v.std(ddof=1)
    half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    _, p = stats.ttest_1samp(v, 0.5)
    return {"mean": float(m), "sd": float(sd), "ci95": [float(m - half), float(m + half)],
            "n_above": int((v > 0.5).sum()), "n_valid": int(len(v)), "n_all": int(n_all), "p_vs_chance": float(p)}


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_rel(a, b)
    try:
        w, pw = stats.wilcoxon(a, b)
    except ValueError:
        pw = float("nan")
    return {"mean_diff": float((a - b).mean()), "p_ttest": float(p), "p_wilcoxon": float(pw),
            "n_down": int((b < a).sum())}


# ---------------------------------------------------------------- 入口
def slim_dump(res) -> dict:
    """results.json 的内容：除作图用的大数组（cue_timing，另存 npz）外的全部结果。"""
    return {k: v for k, v in res.items() if k != "cue_timing"}


def unit_tests() -> None:
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(2000, 300, replace=False))
    y = np.tile([0, 1], 150)
    for K in (5, 10):
        for g in (0, 1, 12, 36):
            sp = time_blocked_splits(rows, K, g)
            check_splits(sp, rows, y, g)
    # 行号连续时，训练行与测试行的最小行距恰为 g+1
    rows = np.arange(100)
    sp = time_blocked_splits(rows, 5, 12)
    check_splits(sp, rows, y[:100], 12)
    assert len(sp) == 5
    for tr, te in sp:
        d = np.abs(rows[tr][:, None] - rows[te][None, :]).min()
        assert d == 13, d
    # 中间有未保留的行时，行距按采集行计算：段 [50,51,52] 两侧各挖 48 行，
    # 剩下的训练行必须 < 2 或 > 100，所以 2 和 100 都被挖掉
    rows = np.array([0, 1, 2, 50, 51, 52, 100, 101, 102])
    yy = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0])
    sp = time_blocked_splits(rows, 3, 48)
    check_splits(sp, rows, yy, 48)
    assert list(rows[sp[1][0]]) == [0, 1, 101, 102]
    # 随机折 + 清空区：训练集中没有与测试试次行距 <= g 的试次
    rows = np.arange(60) * 3
    yy = np.tile([0, 1], 30)
    sp = random_guarded_splits(rows, yy, seed=0, g=10)
    for tr, te in sp:
        assert (np.abs(rows[tr][:, None] - rows[te][None, :]).min(axis=1) > 10).all()

    # 诱发成分去除：类间平均的锁相成分被去掉（模板噪声远小于诱发响应时）
    n = 200
    bg = rng.normal(size=(n, N_CH, T))
    ev = np.zeros((N_CH, T)); ev[:, 60:120] = np.sin(np.linspace(0, 6 * np.pi, 60))
    yy = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    X = bg + 1.0 * ev[None] * yy[:, None, None]
    Xr = remove_evoked(X, np.arange(n), yy, [(60 / FS, 120 / FS)])
    before = np.linalg.norm(X[yy == 1].mean(0) - bg[yy == 1].mean(0))
    after = np.linalg.norm(Xr[yy == 1].mean(0) - bg[yy == 1].mean(0))
    assert after / before < 0.25, after / before
    # 窗外没有模板成分时，窗外不变；改动只发生在事件窗及其 ±max_shift 个采样点内
    assert np.allclose(Xr[0, :, 200:], X[0, :, 200:], atol=1e-9)
    # 切空间：训练集自身的特征在参考点处有限且有限差
    C = cov_matrices(bg[:10])
    Ftr, Fte = tangent_features(C[:5], C[5:])
    assert Ftr.shape == (5, 21) and np.isfinite(Ftr).all() and np.isfinite(Fte).all()
    # 包络特征形状
    E = band_envelope(bg.astype(np.float32))
    F = env_feats(E, WIN["eventfree"], "rel")
    assert F.shape == (n, 30) and np.allclose(F.reshape(n, 6, 5).sum(-1), 1.0, atol=1e-6)
    print("unit tests passed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "test", "run"])
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if a.cmd == "cache":
        build_cache()
        return
    if a.cmd == "test":
        unit_tests()
        return
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    if not (CACHE / "S15.npz").exists():
        build_cache()
    seeds = json.loads((REPO / "data" / "seed_registry.json").read_text(encoding="utf-8"))["ml_within_seeds"][:3]
    res = {"meta": {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
        "seeds": seeds, "K_main": K_MAIN, "G_main": G_MAIN, "g_sweep": list(G_SWEEP),
        "windows": WIN, "cue_times": CUE_TIMES, "classifier": "StandardScaler(train) + LogisticRegression(C=1, balanced)",
    }}
    print("ladder ...", flush=True); res["ladder"] = Parallel(n_jobs=N_JOBS)(delayed(ladder_subject)(s, seeds) for s in SUBJECTS)
    print("timecourse ...", flush=True); res["timecourse"] = Parallel(n_jobs=N_JOBS)(delayed(timecourse_subject)(s, seeds) for s in SUBJECTS)
    print("evoked ...", flush=True); res["evoked"] = Parallel(n_jobs=N_JOBS)(delayed(evoked_subject)(s) for s in SUBJECTS)
    print("positive control ...", flush=True); res["positive_control"] = Parallel(n_jobs=N_JOBS)(delayed(positive_control_subject)(s) for s in SUBJECTS)
    print("loso ...", flush=True); res["loso"] = run_loso(seeds)
    print("cue timing ...", flush=True); res["cue_timing"] = Parallel(n_jobs=N_JOBS)(delayed(cue_timing_subject)(s) for s in SUBJECTS)
    print("permutation ...", flush=True); res["perm"] = Parallel(n_jobs=N_JOBS)(delayed(perm_subject)(s, seeds) for s in SUBJECTS)
    res["meta"]["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(slim_dump(res), ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(OUT / "cue_timing.npz", **{f"{r['subject']}_{k}": r[k] for r in res["cue_timing"] for k in ("erp_w", "erp_v", "audio_env")})
    print(f"done in {res['meta']['runtime_s']} s -> {OUT}")


if __name__ == "__main__":
    main()
