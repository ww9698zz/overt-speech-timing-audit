# -*- coding: utf-8 -*-
"""Method battery (exploratory; not part of the manuscript): feature families, classifiers and preprocessing
variants for imagined-trial decoding compared under one leakage-controlled protocol, instead of reporting only the
best combination.

  protocol  temporally blocked splits (K = 5, guard 12 rows; main setting); stratified random 5-fold, seed 0
            (reference for comparison with the literature). Normalization on training folds only; CSP, ERP
            templates and the tangent-space reference point are fitted on training folds only.
  tasks     WV = imagined command words versus imagined vowels (chance 50%)
            W6 = six imagined command words (chance 16.7%)
            V5 = five imagined vowels (chance 20%)
  stage 1   classifier comparison (baseline features logbp30 with 8 classifiers); feature comparison
            (15 feature sets with logistic regression, RBF-SVM and XGBoost)
  stage 2   the three best feature sets of each task by a declared rule, then: ICA blink removal (blink trials
            kept), common average reference (CAR), feature concatenation, XGBoost with inner tuning; for WV three
            further controls (onset segment removed, event-free windows, time-locked components projected out).
  perm      block-level label permutations of the baseline and of the best combination of each task.
  inject    class-specific amplitude injections.
Hyperparameters are fixed in advance (except xgb_cv, which is tuned inside the training folds). The data cache is
shared with pilot_word_vs_vowel.py.

Usage: python scripts/method_battery.py smoke | stage1 | stage2 | perm | inject | all
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pywt
from joblib import Parallel, delayed
from scipy import stats
from scipy import linalg as sla
from scipy.signal import butter, csd, hilbert, sosfiltfilt, welch
from sklearn.decomposition import FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import pilot_word_vs_vowel as P  # noqa: E402

OUT = REPO / "results" / "method_battery"
CACHE = P.CACHE
FS, N_CH = P.FS, P.N_CH
BANDS5 = [(lo, hi) for _, lo, hi in P.BANDS]
FINE = [(lo, lo + 2) for lo in range(2, 40, 2)]
SUBJECTS = P.SUBJECTS
TASKS = ("WV", "W6", "V5")
CHANCE = {"WV": 0.5, "W6": 1 / 6, "V5": 0.2}
TASK_LABEL = {"WV": "命令词 vs 元音（2 类）", "W6": "6 类想象命令词", "V5": "5 类想象元音"}
K_MAIN, G_MAIN = 5, 12
N_JOBS = 8
STAGE1_FEATS = ["logbp30", "relbp30", "finebp114", "logvar6", "hjorth18", "nonlin36", "dwt30", "emd30",
                "tf120", "plv75", "icoh75", "cov21", "fbcov105", "csp", "erp"]
STAGE1_CLFS = ["lr", "svm_rbf", "xgb"]
CLFS_ON_BASE = ["lda", "svm_lin", "knn", "rf", "et"]
FOLD_FEATS = ("cov21", "fbcov105", "csp", "erp")          # 需要训练折才能算的特征
VARIANTS = ("icar", "car", "comb")                       # 阶段 2 里参与"最好一组"评选的做法
FEAT_LABEL = {
    "logbp30": "对数带功率（Welch，30 维）", "relbp30": "相对带功率（30 维）",
    "finebp114": "2 Hz 细带对数功率（114 维）", "logvar6": "对数方差（6 维）",
    "hjorth18": "Hjorth 参数（18 维）", "nonlin36": "非线性：谱熵、置换熵、1/f 斜率、峰度、Higuchi、Katz（36 维）",
    "dwt30": "DWT（db4，5 层，128 Hz）对数能量（30 维）", "emd30": "EMD（PyEMD）前 5 个 IMF 的对数能量（30 维）",
    "tf120": "时频：5 频带 × 4 个 1 s 时间格（120 维）",
    "plv75": "PLV 相位锁定值（15 对 × 5 频带）", "icoh75": "虚部相干（15 对 × 5 频带）",
    "cov21": "协方差切空间（21 维）", "fbcov105": "滤波器组协方差切空间（5 频带 × 21 = 105 维）",
    "csp": "CSP（每类 2 个成分的对数方差）", "erp": "ERP 模板匹配（与各类平均波形的相关）",
    "comb": "前 3 种无监督特征拼接",
}
CLF_LABEL = {"lr": "逻辑回归", "lda": "收缩 LDA", "svm_lin": "线性 SVM", "svm_rbf": "RBF-SVM",
             "knn": "kNN（k=10）", "rf": "随机森林", "et": "Extra Trees", "xgb": "XGBoost", "xgb_cv": "XGBoost（内层调参）"}
VAR_LABEL = {"base": "基线：剔除眨眼试次", "icar": "ICA 去眨眼，保留全部试次", "car": "共平均参考 CAR", "comb": "前 3 种无监督特征拼接"}
XGB_PARAMS = dict(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=1, reg_lambda=1.0, tree_method="hist", n_jobs=1, random_state=0, verbosity=0)
XGB_GRID = [(2, 100), (2, 300), (4, 100), (4, 300), (8, 100), (8, 300)]   # (max_depth, n_estimators)


# ---------------------------------------------------------------- 数据与划分
def load_all(s: str):
    """被试 s 的全部想象试次，按采集行排序。返回 X, stim, blink, row。"""
    d = np.load(CACHE / f"{s}.npz")
    stim, blink, row = d["stim"].astype(int), d["blink"].astype(int), d["row"].astype(int)
    o = np.argsort(row, kind="stable")
    return d["X128"][o], stim[o], blink[o], row[o]


def task_mask_labels(stim: np.ndarray, task: str):
    if task == "WV":
        return np.ones(len(stim), bool), (stim >= 6).astype(int)
    if task == "W6":
        return stim >= 6, (stim - 6).astype(int)
    if task == "V5":
        return stim <= 5, (stim - 1).astype(int)
    raise ValueError(task)


def check_splits_mc(splits, rows, y, g) -> None:
    """每个试次恰好测试一次；训练/测试不相交；训练行与测试行的采集行距 > g；训练折含全部类别。"""
    classes = set(y.tolist())
    seen = np.zeros(len(rows), bool)
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0, "训练/测试相交"
        assert not seen[te].any(), "试次被测试多次"
        seen[te] = True
        assert np.abs(rows[tr][:, None] - rows[te][None, :]).min() > g, "清空区不足"
        assert set(y[tr].tolist()) == classes, "训练折缺类"
    assert seen.all(), "有试次未被测试"


def make_splits(rows, y):
    blk = P.time_blocked_splits(rows, K_MAIN, G_MAIN)
    check_splits_mc(blk, rows, y, G_MAIN)
    rnd = list(StratifiedKFold(5, shuffle=True, random_state=0).split(rows, y))
    return {"blocked": blk, "random": rnd}


# ---------------------------------------------------------------- 特征
def welch_psd(X, nperseg=256):
    return welch(X.astype(np.float64), fs=FS, nperseg=min(nperseg, X.shape[-1]), axis=-1)


def band_pow(fr, p, bands):
    return np.stack([p[..., (fr >= lo) & (fr < hi)].sum(-1) for lo, hi in bands], -1)


def hjorth(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = x.var(-1), d1.var(-1), d2.var(-1)
    mob = np.sqrt(v1 / (v0 + 1e-12))
    comp = np.sqrt(v2 / (v1 + 1e-12)) / (mob + 1e-12)
    return np.stack([np.log10(v0 + 1e-12), mob, comp], -1).reshape(len(x), -1)


def higuchi(x, kmax=10):
    n, ch, N = x.shape
    L = np.zeros((n, ch, kmax))
    ks = np.arange(1, kmax + 1)
    for k in ks:
        for m in range(k):
            idx = np.arange(m, N, k)
            seg = x[:, :, idx]
            L[:, :, k - 1] += np.abs(np.diff(seg, axis=-1)).sum(-1) * (N - 1) / ((len(idx) - 1) * k)
        L[:, :, k - 1] /= k
    lk = np.log10(1.0 / ks)
    ll = np.log10(L + 1e-12)
    lk = lk - lk.mean()
    return ((ll - ll.mean(-1, keepdims=True)) * lk).sum(-1) / (lk ** 2).sum()


def nonlin(X):
    x = X.astype(np.float64)
    n = len(x)
    out = []
    fr, p = welch_psd(x)
    m = (fr >= 1) & (fr <= 40)
    pn = p[..., m] / (p[..., m].sum(-1, keepdims=True) + 1e-12)
    out.append(-(pn * np.log(pn + 1e-12)).sum(-1) / np.log(m.sum()))                 # 谱熵
    w = np.lib.stride_tricks.sliding_window_view(x, 3, axis=-1)                       # 3 阶置换熵
    r = np.argsort(w, axis=-1, kind="stable")
    code = 9 * r[..., 0] + 3 * r[..., 1] + r[..., 2]
    cnt = np.zeros((n, N_CH, 27))
    for i in range(n):
        for c in range(N_CH):
            cnt[i, c] = np.bincount(code[i, c], minlength=27)
    pr = cnt / cnt.sum(-1, keepdims=True)
    out.append(-(pr * np.log(pr + 1e-12)).sum(-1) / np.log(6))
    lf = np.log10(fr[m])
    lf = lf - lf.mean()
    out.append((np.log10(p[..., m] + 1e-12) * lf).sum(-1) / (lf ** 2).sum())          # 1/f 斜率
    out.append(stats.kurtosis(x, axis=-1))
    out.append(higuchi(x))
    z = x / (x.std(-1, keepdims=True) + 1e-12)
    L = np.abs(np.diff(z, axis=-1)).sum(-1)
    d = np.abs(z - z[:, :, :1]).max(-1)
    out.append(np.log10(511) / (np.log10(511) + np.log10(L / (d + 1e-12) + 1e-12)))  # Katz 分形维
    return np.stack(out, -1).reshape(n, -1)


def dwt_feats(X):
    coeffs = pywt.wavedec(X.astype(np.float64), "db4", level=5, axis=-1)
    E = [np.log10((c ** 2).mean(-1) + 1e-12) for c in coeffs[1:]]                       # cD5 … cD1
    return np.stack(E, -1).reshape(len(X), -1)


def emd_feats(X):
    """EMD（PyEMD 默认参数，与 MATLAB 的 emd 不等价）前 5 个 IMF 的对数能量。IMF 不足 5 个时补到下限。"""
    from PyEMD import EMD as PyEMD_EMD
    emd = PyEMD_EMD()
    out = np.full((len(X), N_CH, 5), -12.0)
    for i in range(len(X)):
        for c in range(N_CH):
            e = (emd.emd(X[i, c].astype(np.float64))[:5] ** 2).mean(-1)
            out[i, c, :len(e)] = np.log10(e + 1e-12)
    return out.reshape(len(X), -1)


def band_env(X):
    """各频带带限功率包络 (n, 6, 5, T)。pilot 的 band_envelope 写死了 T=512，这里对任意长度都适用。"""
    X = X.astype(np.float64)
    E = np.empty((X.shape[0], N_CH, len(BANDS5), X.shape[-1]))
    for b, (lo, hi) in enumerate(BANDS5):
        z = bandpass(X, lo, hi)
        E[:, :, b, :] = z * z
    return E


def tf_feats(X):
    E = band_env(X)
    parts = np.array_split(E, 4, axis=-1)
    tiles = np.stack([p.mean(-1) for p in parts], -1)                                   # 4 个等长的时间格
    return np.log10(tiles + 1e-12).reshape(len(X), -1)


def bandpass(X, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos"), X.astype(np.float64), axis=-1)


def plv(X):
    x = X.astype(np.float64)
    iu = np.triu_indices(N_CH, 1)
    out = np.empty((len(x), len(iu[0]), len(BANDS5)))
    for b, (lo, hi) in enumerate(BANDS5):
        ph = np.angle(hilbert(bandpass(x, lo, hi), axis=-1))
        d = ph[:, iu[0], :] - ph[:, iu[1], :]
        out[:, :, b] = np.abs(np.exp(1j * d).mean(-1))
    return np.log10(out + 1e-6).reshape(len(x), -1)


def icoh(X):
    out = np.empty((len(X), 15, len(BANDS5)))
    iu = np.triu_indices(N_CH, 1)
    for b, (lo, hi) in enumerate(BANDS5):
        z = bandpass(X, lo, hi)
        f, _ = csd(z[:, 0], z[:, 0], fs=FS, nperseg=128)
        mb = (f >= lo) & (f <= hi)
        sxx = [csd(z[:, i], z[:, i], fs=FS, nperseg=128)[1].real[:, mb].mean(1) for i in range(N_CH)]
        for k, (i, j) in enumerate(zip(*iu)):
            sxy = csd(z[:, i], z[:, j], fs=FS, nperseg=128)[1][:, mb].mean(1)
            out[:, k, b] = np.abs(sxy.imag) / np.sqrt(sxx[i] * sxx[j] + 1e-12)
    return out.reshape(len(X), -1)


def band_covs(X):
    """宽频 + 5 个频带的协方差，每个 (n, 6, 6)。"""
    return [P.cov_matrices(X)] + [P.cov_matrices(bandpass(X, lo, hi)) for lo, hi in BANDS5]


def build_unsup(X):
    """无监督特征字典与各频带协方差。X: (n, 6, T)。"""
    fr, p = welch_psd(X)
    bp5 = band_pow(fr, p, BANDS5)
    n = len(X)
    U = {
        "logbp30": np.log10(bp5 + 1e-12).reshape(n, -1),
        "relbp30": (bp5 / (p.sum(-1)[..., None] + 1e-12)).reshape(n, -1),
        "finebp114": np.log10(band_pow(fr, p, FINE) + 1e-12).reshape(n, -1),
        "logvar6": np.log10(X.astype(np.float64).var(-1) + 1e-12),
        "hjorth18": hjorth(X),
        "nonlin36": nonlin(X),
        "dwt30": dwt_feats(X),
        "tf120": tf_feats(X),
        "plv75": plv(X),
        "icoh75": icoh(X),
        "emd30": emd_feats(X),
    }
    return U, band_covs(X)


def erp_feats(X, tr, ytr):
    """每个 trial 与训练折各类平均波形的相关（逐通道）。"""
    x = X - X.mean(-1, keepdims=True)
    out = []
    for c in np.unique(ytr):
        t = X[tr][ytr == c].mean(0)[None]
        t = t - t.mean(-1, keepdims=True)
        out.append((x * t).sum(-1) / (np.sqrt((x * x).sum(-1) * (t * t).sum(-1)) + 1e-12))
    return np.concatenate(out, axis=1)


def csp_feats(X, y, tr, te, n_pc=2):
    """一类对其余类的 CSP，每类取 2 个成分；协方差加相对 1e-2 的岭。"""
    classes = np.unique(y[tr])
    Z = X[tr].astype(np.float64)
    Z = Z - Z.mean(-1, keepdims=True)
    cov = np.einsum("nct,ndt->ncd", Z, Z) / (Z.shape[-1] - 1)
    covs = {c: cov[y[tr] == c].mean(0) for c in classes}
    Ws = []
    for c in classes:
        Cc = covs[c] + 1e-2 * np.trace(covs[c]) / N_CH * np.eye(N_CH)
        rest = sum(covs[o] for o in classes if o != c)
        Cr = rest + 1e-2 * np.trace(rest) / N_CH * np.eye(N_CH)
        evals, evecs = sla.eigh(Cc, Cc + Cr)                                         # 广义特征问题
        Ws.append(evecs[:, np.argsort(evals)[::-1][:n_pc]].T)
    W = np.vstack(Ws)
    return tuple(np.log10(np.einsum("nct,fc->nft", X[i].astype(np.float64), W).var(-1) + 1e-12) for i in (tr, te))


def fold_feats(name, X, y, tr, te, U, COV):
    """返回 (F_train, F_test)。无监督特征直接切片；有监督的只用训练折拟合。"""
    if name in U:
        return U[name][tr], U[name][te]
    if name == "cov21":
        return P.tangent_features(COV[0][tr], COV[0][te])
    if name == "fbcov105":
        parts = [P.tangent_features(c[tr], c[te]) for c in COV[1:]]
        return np.hstack([a for a, _ in parts]), np.hstack([b for _, b in parts])
    if name == "csp":
        return csp_feats(X, y, tr, te)
    if name == "erp":
        F = erp_feats(X, tr, y[tr])
        return F[tr], F[te]
    raise KeyError(name)


# ---------------------------------------------------------------- 分类器
def make_clf(name):
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    if name == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if name == "svm_lin":
        return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0, class_weight="balanced"))
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced"))
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, weights="distance"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, n_jobs=1, random_state=0)
    if name == "et":
        return ExtraTreesClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, n_jobs=1, random_state=0)
    if name == "xgb":
        return XGBClassifier(**XGB_PARAMS)
    raise KeyError(name)


def balanced_w(y):
    cnt = np.bincount(y)
    return len(y) / (len(cnt) * cnt[y])


def fit_predict(name, Ftr, ytr, Fte):
    clf = make_clf(name)
    if name == "xgb":
        clf.fit(Ftr, ytr, sample_weight=balanced_w(ytr))
    else:
        clf.fit(Ftr, ytr)
    return clf.predict(Fte)


def fit_predict_xgb_cv(Ftr, ytr, Fte, rows_tr):
    """XGBoost：在训练折内部用时间分块 4 折选 (max_depth, n_estimators)，平局取更简单的。"""
    try:
        inner = P.time_blocked_splits(rows_tr, 4, G_MAIN)
        for itr, _ in inner:
            assert set(ytr[itr].tolist()) == set(ytr.tolist())
    except AssertionError:
        inner = list(StratifiedKFold(3, shuffle=True, random_state=1).split(Ftr, ytr))
    best, best_ba = XGB_GRID[0], -1.0
    for d, n in XGB_GRID:
        pred = np.full(len(ytr), -1)
        for itr, ite in inner:
            m = XGBClassifier(**{**XGB_PARAMS, "max_depth": d, "n_estimators": n})
            m.fit(Ftr[itr], ytr[itr], sample_weight=balanced_w(ytr[itr]))
            pred[ite] = m.predict(Ftr[ite])
        ba = balanced_accuracy_score(ytr, pred)
        if ba > best_ba + 1e-9:
            best, best_ba = (d, n), ba
    d, n = best
    m = XGBClassifier(**{**XGB_PARAMS, "max_depth": d, "n_estimators": n})
    m.fit(Ftr, ytr, sample_weight=balanced_w(ytr))
    return m.predict(Fte)


def cv_ba_combo(feat, clf, X, y, splits, U, COV, rows=None):
    pred = np.full(len(y), -1)
    for tr, te in splits:
        Ftr, Fte = fold_feats(feat, X, y, tr, te, U, COV)
        if clf == "xgb_cv":
            pred[te] = fit_predict_xgb_cv(Ftr, y[tr], Fte, rows[tr])
        else:
            pred[te] = fit_predict(clf, Ftr, y[tr], Fte)
    assert (pred >= 0).all()
    return float(balanced_accuracy_score(y, pred))


# ---------------------------------------------------------------- 信号变体 → 任务视图
BLINK_TOPO = np.array([1.0, 1.0, 0.6, 0.6, 0.2, 0.2])


def ica_clean(X_all):
    """FastICA（6 成分）拟合于该被试全部想象试次；去掉与额极拓扑相关的成分（最多 2 个）。不用标签。"""
    data = X_all.astype(np.float64).transpose(1, 0, 2).reshape(N_CH, -1).T
    ica = FastICA(n_components=N_CH, whiten="unit-variance", max_iter=2000, random_state=0).fit(data)
    A = ica.mixing_
    corr = np.abs(A.T @ BLINK_TOPO) / (np.linalg.norm(A, axis=0) * np.linalg.norm(BLINK_TOPO) + 1e-12)
    drop = [k for k in np.argsort(corr)[::-1][:2] if corr[k] > 0.75]
    S = ica.transform(data)
    clean = S @ A.T
    if drop:
        clean = clean - S[:, drop] @ A[:, drop].T
    info = {"corr": [float(c) for c in corr], "n_removed": len(drop)}
    return (data.mean(0) + clean).reshape(-1, P.T, N_CH).transpose(0, 2, 1), info


def make_variant(s, variant):
    """一种信号变体：X、标签、采集行、无监督特征、频带协方差。icar 保留全部试次，其余只用去眨眼试次。"""
    X_all, stim, blink, row = load_all(s)
    info = None
    if variant == "base":
        Xv, keep = X_all, blink == 0
    elif variant == "car":
        Xv, keep = X_all - X_all.mean(1, keepdims=True), blink == 0
    elif variant == "icar":
        Xv, info = ica_clean(X_all)
        keep = np.ones(len(stim), bool)
    else:
        raise KeyError(variant)
    U, COV = build_unsup(Xv[keep])
    return {"X": Xv[keep], "stim": stim[keep], "blink": blink[keep], "row": row[keep], "U": U, "COV": COV, "info": info}


def task_view(V, task, plan_task=None):
    m, y = task_mask_labels(V["stim"], task)
    idx = np.where(m)[0]
    U = {k: a[idx] for k, a in V["U"].items()}
    if plan_task is not None:
        U["comb"] = np.hstack([U[f] for f in plan_task["top_unsup"]])
    return {"X": V["X"][idx], "y": y[idx], "rows": V["row"][idx], "U": U, "COV": [c[idx] for c in V["COV"]]}


def run_grid(view, feats, clfs, protos=("blocked", "random"), prefix=""):
    """对一个任务视图跑 特征 × 分类器 × 协议。返回 {key: BA}。"""
    S = make_splits(view["rows"], view["y"])
    out = {}
    for f in feats:
        for c in clfs:
            for proto in protos:
                out[f"{prefix}{f}|{c}|{proto}"] = cv_ba_combo(f, c, view["X"], view["y"], S[proto], view["U"], view["COV"])
    return out


# ---------------------------------------------------------------- 阶段 1
def stage1_subject(s):
    V = make_variant(s, "base")
    out = {"subject": s}
    for task in TASKS:
        view = task_view(V, task)
        pairs = [(f, c) for f in STAGE1_FEATS for c in STAGE1_CLFS] + [("logbp30", c) for c in CLFS_ON_BASE]
        S = make_splits(view["rows"], view["y"])
        for f, c in pairs:
            for proto, sp in S.items():
                out[f"{task}|{f}|{c}|{proto}"] = cv_ba_combo(f, c, view["X"], view["y"], sp, view["U"], view["COV"])
    return out


# ---------------------------------------------------------------- 阶段 2
def eventfree_covs(X):
    """无事件时段各频带协方差：逐段计算后平均。"""
    segs = [P.seg(w) for w in P.WIN["eventfree"]]
    return [np.mean([P.cov_matrices(bandpass(X, lo, hi)[..., a:b]) for a, b in segs], axis=0) for lo, hi in BANDS5]


def stage2_subject(s, plan):
    out = {"subject": s}
    X_all, stim, blink, row = load_all(s)
    X_ica, info = ica_clean(X_all)
    out["ica_n_removed"] = info["n_removed"]
    out["ica_corr_max"] = max(info["corr"])
    # 去眨眼是否成功：能否从对数带功率解出"有无眨眼"（随机 5 折，逻辑回归）。缓存里 blink 为 1 表示有眨眼。
    yb = blink.astype(int)
    sp = list(StratifiedKFold(5, shuffle=True, random_state=0).split(row, yb))
    for name, Xv in (("raw", X_all), ("ica", X_ica)):
        F = build_unsup(Xv)[0]["logbp30"]
        pred = np.full(len(yb), -1)
        for tr, te in sp:
            pred[te] = fit_predict("lr", F[tr], yb[tr], F[te])
        out[f"blink_decodable_{name}"] = float(balanced_accuracy_score(yb, pred))

    V = {"base": make_variant(s, "base"), "icar": make_variant(s, "icar"), "car": make_variant(s, "car")}
    for task in TASKS:
        pt = plan[task]
        feats = list(dict.fromkeys(pt["top_unsup"] + ["logbp30"]))
        for v in ("icar", "car"):
            view = task_view(V[v], task)
            out.update({f"{task}|{v}|" + k: val for k, val in run_grid(view, feats, ("lr", "xgb")).items()})
        view = task_view(V["base"], task, pt)
        S = make_splits(view["rows"], view["y"])
        for c in ("lr", "svm_rbf", "xgb"):
            for proto in ("blocked", "random"):
                out[f"{task}|comb|comb|{c}|{proto}"] = cv_ba_combo("comb", c, view["X"], view["y"], S[proto], view["U"], view["COV"])
        out[f"{task}|base|{pt['top'][0]}|xgb_cv|blocked"] = cv_ba_combo(pt["top"][0], "xgb_cv", view["X"], view["y"], S["blocked"], view["U"], view["COV"], rows=view["rows"])

        if task == "WV":
            X, y, rows = view["X"], view["y"], view["rows"]
            Va = {"X": X[..., 58:], "y": y, "rows": rows}
            Va["U"], Va["COV"] = build_unsup(Va["X"])
            out.update({f"WV|crop_after|" + k: val for k, val in run_grid(Va, feats, ("lr", "xgb"), protos=("blocked",)).items()})
            E = band_env(X)
            Ve = {"X": X, "y": y, "rows": rows, "U": {"logbp30": P.env_feats(E, P.WIN["eventfree"], "log")}, "COV": eventfree_covs(X)}
            out.update({f"WV|eventfree|" + k: val for k, val in run_grid(Ve, ["logbp30", "fbcov105"], ("lr", "xgb"), protos=("blocked",)).items()})
            ev_windows = P.WIN["onset"] + P.WIN["cues"]
            for f in feats:
                for c in ("lr", "xgb"):
                    pred = np.full(len(y), -1)
                    for tr, te in S["blocked"]:
                        Ux = build_unsup(P.remove_evoked(X, tr, y[tr], ev_windows))[0]
                        pred[te] = fit_predict(c, Ux[f][tr], y[tr], Ux[f][te])
                    out[f"WV|evorm|{f}|{c}|blocked"] = float(balanced_accuracy_score(y, pred))
    return out


# ---------------------------------------------------------------- 置换检验
def perm_subject_task(s, task, perm_plan, plan_task, n_perm_by_clf):
    out = {"subject": s}
    variants = {"base" if p[0] == "comb" else p[0] for p in perm_plan.values()}       # comb 是基线信号上的拼接特征
    V = {v: make_variant(s, v) for v in variants}
    for tag, (v, f, c) in perm_plan.items():
        view = task_view(V["base" if v == "comb" else v], task, plan_task)
        splits = P.time_blocked_splits(view["rows"], K_MAIN, G_MAIN)
        X, y, U, COV = view["X"], view["y"], view["U"], view["COV"]
        obs = cv_ba_combo(f, c, X, y, splits, U, COV)
        n_cls = len(np.unique(y))
        starts, ends = P.run_lengths(y)
        rng = np.random.default_rng(SUBJECTS.index(s))
        null = []
        for _ in range(n_perm_by_clf[c]):
            lab = rng.integers(0, n_cls, size=len(starts))
            yp = np.concatenate([np.full(e - st, lab[i]) for i, (st, e) in enumerate(zip(starts, ends))])
            if len(np.unique(yp)) != n_cls:
                continue
            try:
                null.append(cv_ba_combo(f, c, X, yp, splits, U, COV))
            except (AssertionError, ValueError):
                continue
        out[f"{task}|{tag}"] = float((1 + np.sum(np.array(null) >= obs)) / (1 + len(null)))
    return out


# ---------------------------------------------------------------- 阳性对照：注入
INJ_LEVELS = (0.1, 0.2, 0.5)


def inject_class_specific(X, y, A):
    """第 c 类试次在通道 c、频带 c 上的带限成分幅度乘 (1+A)。只用于检测能力评估。"""
    X2 = X.astype(np.float64).copy()
    for c in np.unique(y):
        ch, b = int(c) % N_CH, int(c) % len(BANDS5)
        m = y == c
        lo, hi = BANDS5[b]
        X2[m, ch, :] += A * bandpass(X[m][:, ch:ch + 1, :], lo, hi)[:, 0, :]
    return X2


def inject_subject(s, plan):
    out = {"subject": s}
    V = make_variant(s, "base")
    for task in TASKS:
        view = task_view(V, task, plan[task])
        X, y, rows = view["X"], view["y"], view["rows"]
        splits = P.time_blocked_splits(rows, K_MAIN, G_MAIN)
        top_u, top = plan[task]["top_unsup"], plan[task]["top"][0]
        for A in INJ_LEVELS:
            X2 = inject_class_specific(X, y, A)
            U, COV = build_unsup(X2)
            combos = [("logbp30", "lr")] + [(f, c) for f in top_u for c in ("lr", "xgb")] + ([(top, "xgb")] if top not in U else [])
            for f, c in dict.fromkeys(combos):
                out[f"{task}|inj{A}|{f}|{c}"] = cv_ba_combo(f, c, X2, y, splits, U, COV)
    return out


def inj_combos(plan):
    """表 F 里除"对数带功率 + 逻辑回归"一列之外，再列前 3 种特征 × 两种分类器。"""
    return {t: list(dict.fromkeys([(f, c) for f in plan[t]["top_unsup"] if f != "logbp30" for c in ("lr", "xgb")])) for t in TASKS}


# ---------------------------------------------------------------- 汇总
def summarize(v, chance):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    m, sd = v.mean(), v.std(ddof=1)
    half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    _, p = stats.ttest_1samp(v, chance)
    return {"mean": float(m), "sd": float(sd), "ci95": [float(m - half), float(m + half)],
            "n_above": int((v > chance).sum()), "n": int(len(v)), "p": float(p)}


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    t, p = stats.ttest_rel(a[ok], b[ok])
    return {"diff": float((a[ok] - b[ok]).mean()), "p": float(p), "n_better": int((a[ok] > b[ok]).sum()), "n": int(ok.sum())}


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def cell(v):
    return f"{pct(v['mean'])} [{pct(v['ci95'][0])}, {pct(v['ci95'][1])}]，{v['n_above']}/{v['n']}"


def select_plan(r1):
    """声明好的规则：每个任务按时间分块下逻辑回归的平均准确率取前 3 种特征；无监督特征另取前 3。"""
    plan = {}
    for task in TASKS:
        score = {f: float(np.mean([r[f"{task}|{f}|lr|blocked"] for r in r1])) for f in STAGE1_FEATS}
        order = sorted(STAGE1_FEATS, key=lambda f: (-score[f], STAGE1_FEATS.index(f)))
        plan[task] = {"top": order[:3], "top_unsup": [f for f in order if f not in FOLD_FEATS][:3], "score": score}
    return plan


def parse_key(k):
    """结果键 → (task, variant, feature, clf, proto)。阶段 1 的键没有变体段，记为 base。"""
    p = k.split("|")
    if len(p) == 4:
        return p[0], "base", p[1], p[2], p[3]
    if len(p) == 5:
        return p[0], p[1], p[2], p[3], p[4]
    return None


def collect(rows, task, proto="blocked", variants=None, clfs=None):
    """{key: 逐被试准确率}，只收每个被试都有数值的格子。rows 可以是阶段 1 和阶段 2 拼在一起的列表。"""
    cand = {}
    n_sub = len({r["subject"] for r in rows})
    for r in rows:
        for k, v in r.items():
            if k == "subject" or not isinstance(v, float):
                continue
            pr = parse_key(k)
            if pr is None or pr[0] != task or pr[4] != proto:
                continue
            if variants is not None and pr[1] not in variants:
                continue
            if clfs is not None and pr[3] not in clfs:
                continue
            cand.setdefault(k, []).append(v)
    return {k: v for k, v in cand.items() if len(v) == n_sub}


def best_key(cands):
    return max(cands, key=lambda k: np.mean(cands[k]))


def dump_csv(rows_list, out):
    with (out / "per_subject.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["subject", "condition", "value"])
        for rows in rows_list:
            for r in rows:
                for k, v in r.items():
                    if k != "subject" and isinstance(v, (int, float)):
                        w.writerow([r["subject"], k, v])


# ---------------------------------------------------------------- 入口
def run_stage1():
    t0 = time.time()
    r1 = Parallel(n_jobs=N_JOBS)(delayed(stage1_subject)(s) for s in SUBJECTS)
    (OUT / "stage1.json").write_text(json.dumps(r1, ensure_ascii=False), encoding="utf-8")
    print(f"stage1 done in {time.time() - t0:.0f} s", flush=True)
    return r1


def run_stage2(plan):
    t0 = time.time()
    r2 = Parallel(n_jobs=N_JOBS)(delayed(stage2_subject)(s, plan) for s in SUBJECTS)
    (OUT / "stage2.json").write_text(json.dumps(r2, ensure_ascii=False), encoding="utf-8")
    print(f"stage2 done in {time.time() - t0:.0f} s", flush=True)
    return r2


def build_perm_plan(r1, r2):
    perm_plan = {}
    for task in TASKS:
        k2 = best_key(collect(r1 + r2, task, "blocked", variants=VARIANTS + ("base",), clfs=("lr", "svm_rbf", "xgb")))
        perm_plan[task] = {"best": parse_key(k2)[1:4], "base": ("base", "logbp30", "lr")}
    return perm_plan


def run_inject(plan):
    t0 = time.time()
    rinj = Parallel(n_jobs=N_JOBS)(delayed(inject_subject)(s, plan) for s in SUBJECTS)
    (OUT / "inj.json").write_text(json.dumps(rinj, ensure_ascii=False), encoding="utf-8")
    print(f"inject done in {time.time() - t0:.0f} s", flush=True)
    return rinj


def run_perm(plan, perm_plan, n_perm):
    t0 = time.time()
    n_perm_by_clf = {"lr": n_perm, "svm_rbf": n_perm, "xgb": max(n_perm // 4, 25)}
    jobs = [(s, t) for t in TASKS for s in SUBJECTS]
    res = Parallel(n_jobs=N_JOBS)(delayed(perm_subject_task)(s, t, perm_plan[t], plan[t], n_perm_by_clf) for s, t in jobs)
    merged = []
    for s in SUBJECTS:
        d = {"subject": s}
        for r in res:
            if r["subject"] == s:
                d.update({k: v for k, v in r.items() if k != "subject"})
        merged.append(d)
    (OUT / "perm.json").write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"perm done in {time.time() - t0:.0f} s", flush=True)
    return merged


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "stage1", "stage2", "perm", "inject", "all"])
    ap.add_argument("--subject", default="S02")
    ap.add_argument("--n-perm", type=int, default=200)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "smoke":
        t0 = time.time()
        r = stage1_subject(a.subject)
        print(f"stage1 one subject {time.time() - t0:.0f} s")
        for task in TASKS:
            print(task, sorted([(round(100 * v, 1), k) for k, v in r.items() if k.startswith(task) and k.endswith("blocked")], reverse=True)[:5])
        return
    t_all = time.time()
    if a.cmd == "stage1":
        r1 = run_stage1()
        print("plan:", {k: (v["top"], v["top_unsup"]) for k, v in select_plan(r1).items()})
        return
    r1 = load("stage1.json")
    plan = select_plan(r1)
    if a.cmd == "stage2":
        run_stage2(plan)
        return
    r2 = load("stage2.json")
    perm_plan = build_perm_plan(r1, r2)
    if a.cmd == "perm":
        run_perm(plan, perm_plan, a.n_perm)
        return
    if a.cmd == "inject":
        run_inject(plan)
        return
    if a.cmd == "all":
        r1 = run_stage1()
        plan = select_plan(r1)
        r2 = run_stage2(plan)
        perm_plan = build_perm_plan(r1, r2)
        run_perm(plan, perm_plan, a.n_perm)
        run_inject(plan)
    rp = load("perm.json")
    rinj = load("inj.json")
    import xgboost
    meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "xgb_version": xgboost.__version__, "n_perm": a.n_perm}
    dump_csv([r1, r2, rp, rinj], OUT)
    print("report ->", OUT, f"({time.time() - t_all:.0f} s)")


if __name__ == "__main__":
    main()
