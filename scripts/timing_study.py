# -*- coding: utf-8 -*-
"""Main audit (analysis plan v3.0, time-stamped snapshot docs/prereg/20261212_135323): per-trial annotation of
the synchronized vocal recordings, overt command-word decoding with its secondary analyses, acoustic temporal
features, envelope tracking, timing-control tests, the cue confound in imagined trials (not part of the
manuscript), and zero-shot overt-to-imagined transfer.

Subcommands (an optional comma-separated subject list restricts the subject-level blocks):
  annot    T0: voiced segments of the synchronized recordings -> annotations.csv,
           annotations_sensitivity.csv, annot_report.json
  check    T0: manual-check sheets (four command-word trials and one vowel trial per subject) -> annot_check/
  stimchk  T0: trial counts against the dataset publication; cue timing; duration structure of the words
  t1       T1: overt six-word decoding (primary endpoint, secondary analyses, block-level permutations,
           amplitude injections, random-split reference)
  t2       T2: acoustic temporal features
  t3       T3: envelope tracking, lag, duration regression
  t4       T4: timing-control tests
  t6       T6: cue confound in imagined trials
  t7       T7: zero-shot overt-to-imagined transfer

Protocol: five contiguous temporal blocks with a 12-row guard; log band power (Welch, 6 channels x 5 bands,
0-4 s) with logistic regression; 200 block-level label permutations (seed 0). The inference reported in the
manuscript uses the within-block permutations and the permutation-null thresholds of revision_r3.py.
"""
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from io_uner import SUBJECTS, data_root  # noqa: E402
import pilot_word_vs_vowel as Pv  # noqa: E402
import method_battery as MB  # noqa: E402
from stats import binomial_threshold  # noqa: E402  → src/stats.py

OUT = REPO / "results" / "timing_study"
CACHE = OUT / "cache"
CHECK = OUT / "annot_check"
FS_AUD = 44100
WIN_AUD = 441                       # 10 ms
N_WIN_AUD = 400
CUES = (0.9, 1.7, 2.5, 3.3)         # 推断的提示时刻（附录 B；T0 复核）
WORD_WINDOWS = ((0.70, 1.75), (1.50, 2.55), (2.30, 3.35), (3.10, 4.00))
BAND_NAMES = ("delta", "theta", "alpha", "beta", "lowgamma")
CH_NAMES = ("F3", "F4", "C3", "C4", "P3", "P4")
K_MAIN, G_MAIN, N_PERM, PERM_SEED = 5, 12, 200, 0
SEED = 0
N_JOBS = 8
INJ_LEVELS = (0.1, 0.2, 0.5)
CHANCE = {"W6": 1.0 / 6.0, "V5": 0.2, "BLINK": 0.5}

# 数据集论文（Pressel Coretto et al. 2017）Table 4 的 P 列：每人每词的出声试次数，词序 = 刺激码 6–11
PAPER_P_WORDS = {
    "S01": [11, 10, 7, 9, 7, 9], "S02": [11, 11, 12, 12, 12, 12], "S03": [13, 14, 13, 14, 14, 14],
    "S04": [10, 13, 13, 13, 13, 12], "S05": [12, 8, 12, 9, 11, 12], "S06": [13, 13, 14, 14, 14, 13],
    "S07": [12, 14, 11, 13, 13, 12], "S08": [13, 13, 14, 14, 12, 13], "S09": [12, 12, 12, 12, 12, 12],
    "S10": [14, 14, 12, 11, 14, 14], "S11": [12, 12, 12, 12, 12, 12], "S12": [11, 11, 11, 11, 10, 12],
    "S13": [13, 14, 14, 14, 14, 14], "S14": [12, 12, 12, 11, 11, 12], "S15": [11, 12, 11, 12, 11, 11],
}
# Table 3 的 P 列（元音；论文里 S01 的五项之和比本地音频少 1，见 annot 报告）
PAPER_P_VOWELS = {
    "S01": [14, 10, 12, 10, 10], "S02": [12, 12, 12, 12, 12], "S03": [13, 12, 13, 14, 13],
    "S04": [11, 12, 12, 11, 11], "S05": [11, 11, 9, 9, 12], "S06": [12, 12, 12, 11, 12],
    "S07": [12, 11, 12, 12, 10], "S08": [12, 12, 12, 11, 12], "S09": [11, 12, 14, 13, 13],
    "S10": [14, 14, 14, 13, 14], "S11": [12, 12, 12, 12, 12], "S12": [12, 11, 12, 11, 11],
    "S13": [11, 10, 12, 12, 12], "S14": [11, 11, 11, 12, 11], "S15": [11, 11, 12, 12, 12],
}


# ---------------------------------------------------------------- T0：录音标注（附录 A）
def env_db(audio: np.ndarray, win: int = WIN_AUD) -> np.ndarray:
    """10 ms 窗的 RMS 功率 → dB，(n, 400)。"""
    a = audio.astype(np.float64)
    n = a.shape[1] // win * win
    p = (a[:, :n].reshape(a.shape[0], -1, win) ** 2).mean(-1)
    return 10 * np.log10(p + 1e-12)


def detect_segments(db: np.ndarray, floor: float, on_delta: float = 5.0, off_delta: float = 3.0,
                    min_len: int = 8, merge_gap: int = 4):
    """迟滞检测：超过 floor+on_delta 开始，低于 floor+off_delta 结束。
    短于 min_len（×10 ms）的段丢弃；间隔 < merge_gap（×10 ms）的段合并。返回 [(起, 止)，单位 10 ms]。"""
    thr_on, thr_off = floor + on_delta, floor + off_delta
    segs, inside = [], False
    i = 0
    while i < len(db):
        if not inside and db[i] > thr_on:
            inside, start = True, i
        elif inside and db[i] < thr_off:
            inside = False
            segs.append([start, i])
        i += 1
    if inside:
        segs.append([start, len(db)])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= min_len]


def window_stats(segs, w0: float, w1: float):
    """一个时间窗内的发声统计（单位秒）。
    dur/nseg：窗内全部重叠发声段（含从上一窗延续进来的尾巴）的总发声时长与段数。
    on：窗内**新开始**的第一个发声段（≥ a+1 个采样；延续进来的尾巴不算，回退为裁剪边）；
    没有任何重叠时 on=off=w1。off：窗内最后一次发声结束。"""
    a, b = w0 * 100, w1 * 100          # 秒 → 10 ms 单位
    inside = [[max(s0, a), min(s1, b)] for s0, s1 in segs if s1 > a and s0 < b]
    if not inside:
        return dict(on=w1, off=w1, dur=0.0, nseg=0)
    inside = [s for s in inside if s[1] - s[0] >= 2]     # 窗内剩不足 20 ms 的尾巴不算
    if not inside:
        return dict(on=w1, off=w1, dur=0.0, nseg=0)
    fresh = [s0 for s0, _ in [(s0, s1) for s0, s1 in segs if s1 > a and s0 < b] if s0 >= a + 1]
    on = (fresh[0] if fresh else inside[0][0]) / 100
    return dict(on=on, off=inside[-1][1] / 100,
                dur=sum(s[1] - s[0] for s in inside) / 100, nseg=len(inside))


def trial_features(segs, kind: str) -> dict:
    if kind == "word":
        ws = [window_stats(segs, *w) for w in WORD_WINDOWS]
        out = {}
        for k, w in enumerate(ws, 1):
            out[f"on_{k}"] = w["on"]; out[f"off_{k}"] = w["off"]
            out[f"dur_{k}"] = w["dur"]; out[f"nseg_{k}"] = w["nseg"]
        voiced = [k for k in range(1, 5) if out[f"nseg_{k}"] > 0]
        out["n_win_voiced"] = len(voiced)
        out["flag_word"] = ("few" if len(voiced) < 3 else "") + \
                           ("|early" if (voiced and out[f"on_{voiced[0]}"] < 0.75) else "")
        return out
    ws = window_stats(segs, 0.0, 4.0)
    gaps = sum(1 for i in range(1, len(segs)) if segs[i][0] / 100 - segs[i - 1][1] / 100 > 0.2)
    return dict(vowel_on=ws["on"], vowel_off=ws["off"], vowel_dur=ws["dur"],
                vowel_nseg=ws["nseg"], vowel_gaps=gaps, flag_vowel="")


def annot_row(db: np.ndarray, floor: float, kind: str, on_delta: float = 5.0, off_delta: float = 3.0):
    segs = detect_segments(db, floor, on_delta=on_delta, off_delta=off_delta)
    f = trial_features(segs, kind)
    f["n_seg"] = len(segs)
    f["peak_db"] = round(float(np.percentile(db, 99)), 1)
    f["voiced_db"] = round(float(np.mean([db[a0:b0].mean() for a0, b0 in segs])), 1) if segs else float("nan")
    return f, segs


def load_audio_trials(s: str):
    aud = loadmat(data_root() / s / f"{s}_Audio.mat")["Audio"]
    L = aud.shape[1]
    stim = aud[:, L - 2].astype(int)
    eeg_row = aud[:, L - 1].astype(int)          # 1-based
    eeg = loadmat(data_root() / s / f"{s}_EEG.mat")["EEG"]
    mode = eeg[:, 24576].astype(int)
    assert all(mode[r - 1] == 2 for r in eeg_row), f"{s}: 录音试次对应的脑电行不全是出声"
    return aud[:, :L - 2], stim, eeg_row


def annot_subject(s: str):
    aud, stim, eeg_row = load_audio_trials(s)
    db = env_db(aud)
    floors = np.median(db[:, :60], axis=1)
    rows = []
    for t in range(len(stim)):
        kind = "word" if stim[t] >= 6 else "vowel"
        f, segs = annot_row(db[t], floors[t], kind)
        rows.append(dict(subject=s, trial=t, eeg_row=int(eeg_row[t]), stim=int(stim[t]), kind=kind,
                         floor_db=round(float(floors[t]), 1), **f))
    # 敏感性：起始阈值 −1 dB 与 +1 dB（结束阈值跟着平移 1 dB）
    sens = []
    for delta in (4.0, 6.0):
        for t in range(len(stim)):
            if stim[t] < 6:
                continue
            f, _ = annot_row(db[t], floors[t], "word", on_delta=delta, off_delta=delta - 2.0)
            sens.append(dict(subject=s, trial=t, eeg_row=int(eeg_row[t]), stim=int(stim[t]), kind="word",
                             variant=("minus1" if delta == 4.0 else "plus1"), **f))
    return rows, sens


def run_annot():
    OUT.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=N_JOBS)(delayed(annot_subject)(s) for s in SUBJECTS)
    rows = [r for rs, _ in res for r in rs]
    sens = [r for _, ss in res for r in ss]
    cols = ["subject", "trial", "eeg_row", "stim", "kind", "floor_db", "peak_db", "voiced_db", "n_seg",
            "on_1", "off_1", "dur_1", "nseg_1", "on_2", "off_2", "dur_2", "nseg_2",
            "on_3", "off_3", "dur_3", "nseg_3", "on_4", "off_4", "dur_4", "nseg_4",
            "n_win_voiced", "flag_word",
            "vowel_on", "vowel_off", "vowel_dur", "vowel_nseg", "vowel_gaps", "flag_vowel"]
    for path, data, fieldnames in ((OUT / "annotations.csv", rows, cols),
                                   (OUT / "annotations_sensitivity.csv", sens,
                                    ["subject", "trial", "eeg_row", "stim", "variant", "kind"] + cols[6:])):
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in data:
                w.writerow(r)
    # 提示时刻复核：各窗首次起始的分布（主变体，命令词试次）
    cue = {}
    for k in range(1, 5):
        v = [r[f"on_{k}"] for r in rows if r["kind"] == "word" and r[f"nseg_{k}"] > 0]
        v = np.array(v)
        cue[f"win{k}"] = dict(n_voiced=int(len(v)), n_total=int(sum(1 for r in rows if r["kind"] == "word")),
                              onset_median=round(float(np.median(v)), 2),
                              onset_iqr=[round(float(x), 2) for x in np.percentile(v, [25, 75])])
    rep = dict(cue_check=cue,
               n_trials=len(rows), n_word=sum(1 for r in rows if r["kind"] == "word"),
               n_vowel=sum(1 for r in rows if r["kind"] == "vowel"),
               atypical=[f"{r['subject']}#{r['trial']}({r['flag_word']})" for r in rows if r.get("flag_word")],
               vowel_interrupted=sum(1 for r in rows if r["kind"] == "vowel" and r["vowel_gaps"] > 0))
    (OUT / "annot_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep["cue_check"], indent=1, ensure_ascii=False))
    print(f"atypical word trials: {len(rep['atypical'])}; vowel interrupted: {rep['vowel_interrupted']}")


# ---------------------------------------------------------------- T0：试次数与词结构核对
def run_stimchk():
    rows = list(csv.DictReader((OUT / "annotations.csv").open(encoding="utf-8-sig")))
    rep = {"word_count_mismatch": [], "vowel_count_mismatch": [], "word_ok": 0, "vowel_ok": 0}
    cnt = {}
    for r in rows:
        cnt.setdefault(r["subject"], {}).setdefault(int(r["stim"]), 0)
        cnt[r["subject"]][int(r["stim"])] += 1
    for s in SUBJECTS:
        got_w = [cnt[s].get(6 + k, 0) for k in range(6)]
        got_v = [cnt[s].get(1 + k, 0) for k in range(5)]
        if got_w != PAPER_P_WORDS[s]:
            rep["word_count_mismatch"].append(dict(subject=s, got=got_w, paper=PAPER_P_WORDS[s]))
        else:
            rep["word_ok"] += 1
        if got_v != PAPER_P_VOWELS[s]:
            rep["vowel_count_mismatch"].append(dict(subject=s, got=got_v, paper=PAPER_P_VOWELS[s]))
        else:
            rep["vowel_ok"] += 1
    # 各词的发声结构（主变体，全部出声命令词试次）
    words = {}
    name = {6: "arriba", 7: "abajo", 8: "adelante", 9: "atras", 10: "derecha", 11: "izquierda"}
    for r in rows:
        if r["kind"] != "word":
            continue
        d = words.setdefault(int(r["stim"]), dict(dur=[], nseg=[]))
        for k in range(1, 5):
            if int(r[f"nseg_{k}"]) > 0:
                d["dur"].append(float(r[f"dur_{k}"]))
                d["nseg"].append(int(r[f"nseg_{k}"]))
    rep["word_structure"] = {name[k]: dict(n_voiced_windows=len(v["dur"]),
                                           dur_median=round(float(np.median(v["dur"])), 2),
                                           nseg_mode=int(np.bincount(v["nseg"]).argmax()))
                             for k, v in sorted(words.items())}
    (OUT / "stim_check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:1800])


# ---------------------------------------------------------------- T0：人工核对图
def run_check(seed: int = SEED):
    CHECK.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for s in SUBJECTS:
        aud, stim, eeg_row = load_audio_trials(s)
        db = env_db(aud)
        floors = np.median(db[:, :60], axis=1)
        wi = [t for t in range(len(stim)) if stim[t] >= 6]
        rng = np.random.default_rng(seed)
        pick = sorted(rng.choice(wi, 4, replace=False).tolist())
        vs = [t for t in range(len(stim)) if stim[t] <= 5]
        pick.append(int(rng.choice(vs)))
        fig, ax = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
        for k, t in enumerate(pick):
            floor = floors[t]
            segs = detect_segments(db[t], floor)
            ax[k].plot(np.arange(N_WIN_AUD) / 100, db[t], lw=0.7, color="k")
            for a0, b0 in segs:
                ax[k].axvspan(a0 / 100, b0 / 100, color="tab:orange", alpha=0.35)
            ax[k].axhline(floor + 5, color="tab:blue", lw=0.7, ls="--")
            ax[k].axhline(floor + 3, color="tab:cyan", lw=0.7, ls=":")
            if stim[t] >= 6:
                for a0, b0 in WORD_WINDOWS:
                    ax[k].axvline(a0, color="tab:green", lw=0.7, ls="-")
                    ax[k].axvline(b0, color="tab:green", lw=0.7, ls="-")
            ax[k].set_ylabel("dB")
            ax[k].set_title(f"{s} trial {t} stim {stim[t]} ({'word' if stim[t] >= 6 else 'vowel'})", fontsize=9)
        ax[-1].set_xlabel("time in production window (s)")
        ax[-1].set_xlim(0, 4)
        fig.tight_layout()
        fig.savefig(CHECK / f"{s}.png", dpi=90)
        plt.close(fig)
    print(f"check sheets → {CHECK}")


# ---------------------------------------------------------------- 出声脑电缓存
def overt_cache(s: str):
    f = CACHE / f"{s}.npz"
    if f.exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    eeg = loadmat(data_root() / s / f"{s}_EEG.mat")["EEG"]
    mode = eeg[:, 24576].astype(int)
    rows = np.where(mode == 2)[0]
    stim = eeg[rows, 24577].astype(int)
    blink = (eeg[rows, 24578].astype(int) == 2).astype(np.int8)
    X = eeg[rows][:, :24576].reshape(len(rows), 6, 4096).astype(np.float64)
    X128 = resample_poly(X, 1, 8, axis=-1).astype(np.float32)
    np.savez(f, X128=X128, stim=stim, blink=blink, row=rows.astype(np.int32))
    print(f"{s}: {len(rows)} overt trials cached")


def load_overt(s: str):
    d = np.load(CACHE / f"{s}.npz")
    o = np.argsort(d["row"], kind="stable")
    return d["X128"][o], d["stim"][o].astype(int), d["blink"][o].astype(int), d["row"][o].astype(int)


# ---------------------------------------------------------------- T1：解码
def assert_splits_mc(splits, rows, y, g):
    seen = np.zeros(len(rows), bool)
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0 and not seen[te].any()
        seen[te] = True
        assert np.abs(rows[tr][:, None] - rows[te][None, :]).min() > g, "清空区不足"
        assert set(np.unique(y[tr])) == set(np.unique(y)), "训练折缺类"
    assert seen.all()


def cv_pred_clf(name, F, y, splits):
    pred = np.full(len(y), -1)
    for tr, te in splits:
        assert set(np.unique(y[tr])) == set(np.unique(y)), "训练折缺类"
        pred[te] = MB.fit_predict(name, F[tr], y[tr], F[te])
    assert (pred >= 0).all()
    return pred


def cv_ba_clf(name, F, y, splits) -> float:
    return float(balanced_accuracy_score(y, cv_pred_clf(name, F, y, splits)))


def block_perm_null(F, y, rows, splits, name="lr", n_perm=N_PERM, seed=PERM_SEED):
    """块级标签置换：以采集顺序中同类连续段为单位，打乱段标签（保持类计数与段长）。"""
    change = np.where(np.diff(y) != 0)[0] + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(y)]
    lab0 = y[starts]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        lab = rng.permutation(lab0)
        yp = np.concatenate([np.full(e - st, lab[i]) for i, (st, e) in enumerate(zip(starts, ends))])
        try:
            null.append(cv_ba_clf(name, F, yp, splits))
        except AssertionError:
            continue
    return np.array(null)


def feat_select(logbp: np.ndarray, bands=None, chans=None) -> np.ndarray:
    """从 (n, 30) 的扁平对数带功率里选通道/频带子集。flat = ch*5 + band。"""
    m = np.zeros((6, 5), bool)
    if bands is None:
        m[:, :] = True
    else:
        for b in bands:
            m[:, b] = True
    if chans is not None:
        keep = np.zeros(6, bool)
        keep[list(chans)] = True
        m &= keep[:, None]
    idx = np.where(m.ravel())[0]
    return logbp[:, idx]


CONFIGS = ([("P1", "logbp", "lr", "blocked", dict())]
           + [(f"band_{b}", "logbp", "lr", "blocked", dict(bands=(b,))) for b in range(5)]
           + [("band_ab", "logbp", "lr", "blocked", dict(bands=(2, 3)))]
           + [(f"ch_{c}", "logbp", "lr", "blocked", dict(chans=(c,))) for c in range(6)]
           + [("chF", "logbp", "lr", "blocked", dict(chans=(0, 1))),
              ("chC", "logbp", "lr", "blocked", dict(chans=(2, 3))),
              ("chP", "logbp", "lr", "blocked", dict(chans=(4, 5))),
              ("car", "logbp_car", "lr", "blocked", dict()),
              ("precue", "precue", "lr", "blocked", dict()),
              ("during", "during", "lr", "blocked", dict()),
              ("tf120", "tf120", "lr", "blocked", dict()),
              ("dwt30", "dwt30", "lr", "blocked", dict()),
              ("erp", "erp", "lr", "blocked", dict()),
              ("clf_svm", "logbp", "svm_rbf", "blocked", dict()),
              ("clf_xgb", "logbp", "xgb", "blocked", dict()),
              ("random_ref", "logbp", "lr", "random", dict())])


def erp_feats_mc(X: np.ndarray, tr: np.ndarray, ytr: np.ndarray) -> np.ndarray:
    """多分类 ERP 模板匹配：训练折各类平均波形做模板，对全部试次算逐通道相关（6 类 × 6 通道）。"""
    x = X - X.mean(-1, keepdims=True)
    out = []
    for c in np.unique(ytr):
        Tm = X[tr][ytr == c].mean(0)
        t = Tm[None] - Tm.mean(-1, keepdims=True)[None]
        num = (x * t).sum(-1)
        den = np.sqrt((x * x).sum(-1) * (t * t).sum(-1)) + 1e-12
        out.append(num / den)
    return np.concatenate(out, axis=1)


def t1_subject(s: str):
    overt_cache(s)
    X_all, stim_all, blink_all, rows_all = load_overt(s)
    mw = stim_all >= 6                                  # 主分析：出声命令词
    X, stim, blink, rows = X_all[mw], stim_all[mw], blink_all[mw], rows_all[mw]
    assert set(np.unique(stim)) == set(range(6, 12)), "命令词刺激码不全"
    y = stim - 6
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    assert_splits_mc(splits, rows, y, G_MAIN)
    fr, ps = welch(X.astype(np.float64), fs=Pv.FS, nperseg=256, axis=-1)
    bp = np.stack([ps[..., (fr >= lo) & (fr < hi)].sum(-1) for _, lo, hi in Pv.BANDS], -1)   # (n,6,5)
    logbp = np.log10(bp + 1e-12).reshape(len(X), -1)
    E = Pv.band_envelope(X)
    F = {"logbp": logbp,
         "logbp_car": Pv.welch_feats(X - X.mean(1, keepdims=True), "log"),
         "precue": Pv.env_feats(E, [(0.45, 0.75)], "log"),
         "during": Pv.env_feats(E, [(0.9, 4.0)], "log"),
         "tf120": MB.tf_feats(X),
         "dwt30": MB.dwt_feats(X)}
    binom_thr = float(binomial_threshold(len(y), p0=CHANCE["W6"]))
    out = {"subject": s, "n": int(len(y)), "chance": CHANCE["W6"], "binom_thr": binom_thr}
    for cfg, feat, clf, proto, kw in CONFIGS:
        sp = StratifiedKFold(5, shuffle=True, random_state=0).split(rows, y) if proto == "random" else splits
        sp = [(tr, te) for tr, te in sp]
        try:
            if feat == "erp":
                pred = np.full(len(y), -1)
                for tr, te in sp:
                    Ftr, Fte = erp_feats_mc(X, tr, y[tr])[tr], erp_feats_mc(X, tr, y[tr])[te]
                    pred[te] = Pv.fit_predict(Ftr, y[tr], Fte)
                assert (pred >= 0).all()
                ba = float(balanced_accuracy_score(y, pred))
            elif clf == "lr":
                Fsel = feat_select(F[feat], **kw) if feat.startswith("logbp") else F[feat]
                ba = float(balanced_accuracy_score(y, cv_pred_clf("lr", Fsel, y, sp)))
            else:
                ba = cv_ba_clf(clf, F[feat], y, sp)
        except AssertionError as e:
            ba = float("nan")
        p = float("nan")
        if proto == "blocked" and clf == "lr" and feat.startswith("logbp"):
            Fsel = feat_select(F[feat], **kw)
            null = block_perm_null(Fsel, y, rows, splits)
            p = float((1 + (null >= ba).sum()) / (1 + len(null)))
            out.setdefault("_null_mean", {})[cfg] = null.tolist()
        out[cfg] = dict(ba=round(ba, 4), perm_p=None if np.isnan(p) else round(p, 4),
                        above_binom=bool(ba >= binom_thr) if not np.isnan(ba) else None)
    # 注入对照（logbp | lr | blocked）
    inj = {}
    for A in INJ_LEVELS:
        X2 = MB.inject_class_specific(X, y, A)
        ba_inj = float(balanced_accuracy_score(y, cv_pred_clf("lr", Pv.welch_feats(X2, "log"), y, splits)))
        inj[f"A{A}"] = dict(ba=round(ba_inj, 4), above_binom=bool(ba_inj >= binom_thr))
    out["inject"] = inj
    # 元音 5 类（描述性）
    mv = stim_all <= 5
    Xv, rowv = X_all[mv], rows_all[mv]
    sv = Pv.time_blocked_splits(rowv, K_MAIN, G_MAIN)
    yv5 = (stim_all[mv] - 1)
    assert_splits_mc(sv, rowv, yv5, G_MAIN)
    out["V5"] = dict(ba=round(float(balanced_accuracy_score(yv5, cv_pred_clf("lr", 
        Pv.welch_feats(Xv, "log"), yv5, sv))), 4), n=int(len(yv5)))
    yb = blink
    out["blink_decode"] = dict(ba=round(float(balanced_accuracy_score(yb, cv_pred_clf("lr", logbp, yb, splits))), 4))
    out["word_from_blink"] = dict(ba=round(float(balanced_accuracy_score(
        y, cv_pred_clf("lr", blink[:, None].astype(np.float64), y, splits))), 4))
    bf = blink == 0
    ybf, rowbf = y[bf], rows[bf]
    if min(np.bincount(ybf, minlength=6)) >= 5:
        sbf = Pv.time_blocked_splits(rowbf, K_MAIN, G_MAIN)
        assert_splits_mc(sbf, rowbf, ybf, G_MAIN)
        out["blinkfree"] = dict(ba=round(float(balanced_accuracy_score(
            ybf, cv_pred_clf("lr", Pv.welch_feats(X[bf], "log"), ybf, sbf))), 4), n=int(bf.sum()))
    else:
        out["blinkfree"] = None
    Xica, ica_info = MB.ica_clean(X)
    out["ica"] = dict(ba=round(float(balanced_accuracy_score(
        y, cv_pred_clf("lr", Pv.welch_feats(Xica, "log"), y, splits))), 4),
        n_removed=int(ica_info["n_removed"]))
    return out


def run_t1(subjects=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    subs = subjects or SUBJECTS
    res = Parallel(n_jobs=N_JOBS)(delayed(t1_subject)(s) for s in subs)
    path = OUT / "t1.json"
    merged = {}
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8")):
            merged[r["subject"]] = r
    for r in res:
        merged[r["subject"]] = r
    path.write_text(json.dumps([merged[s] for s in SUBJECTS if s in merged], indent=1, ensure_ascii=False),
                    encoding="utf-8")
    print(f"t1 done for {sorted(res_dict_subject(r) for r in res)}")


def res_dict_subject(r):
    return r["subject"]


# ---------------------------------------------------------------- 汇总
def summ(vals, thr=0.05):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(v), (10000, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return dict(n=len(v), mean=round(float(v.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)])


def load_time_feats(path=None):
    """从标注表读出声命令词的时间特征。返回 subject -> (rows, y, T, clean, dur_mean)。"""
    path = path or OUT / "annotations.csv"
    per = {}
    for r in csv.DictReader(Path(path).open(encoding="utf-8-sig")):
        if r["kind"] != "word":
            continue
        per.setdefault(r["subject"], []).append(r)
    out = {}
    for s, rs in per.items():
        rs.sort(key=lambda r: int(r["eeg_row"]))
        rows = np.array([int(r["eeg_row"]) for r in rs])
        y = np.array([int(r["stim"]) - 6 for r in rs])
        T = np.array([[float(r[c]) for c in T2_COLS] for r in rs])
        fl = lambda v: float(v) if v not in (None, "") else float("nan")
        extra = []
        for r in rs:
            durs = [float(r[f"dur_{k}"]) for k in range(1, 5)]
            ons = [float(r[f"on_{k}"]) for k in range(1, 5)]
            isi = [ons[k] - ons[k - 1] for k in range(1, 4)]
            extra.append(durs + isi + [float(np.std(ons)), fl(r["peak_db"]), fl(r["voiced_db"]),
                                       float(np.mean(durs))])
        T = np.hstack([T, np.array(extra)])
        clean = np.array([r["flag_word"] == "" for r in rs])
        out[s] = (rows, y, T, clean, T[:, -1])
    return out


def t2_subject(s: str, path=None):
    rows, y, T, clean, dur_mean = load_time_feats(path)[s]
    m = clean
    rows2, y2, T2 = rows[m], y[m], T[m]
    splits = Pv.time_blocked_splits(rows2, K_MAIN, G_MAIN)
    assert_splits_mc(splits, rows2, y2, G_MAIN)
    binom = float(binomial_threshold(len(y2), p0=CHANCE["W6"]))
    out = {"subject": s, "n": int(m.sum()), "n_dropped": int((~m).sum()), "binom_thr": binom}
    for name, clf in (("lr", "lr"), ("xgb", "xgb")):
        out[name] = dict(ba=round(cv_ba_clf(clf, T2, y2, splits), 4))
    null = block_perm_null(T2, y2, rows2, splits, n_perm=N_PERM)
    out["perm_p"] = round(float((1 + (null >= out["lr"]["ba"]).sum()) / (1 + len(null))), 4)
    out["dur_mean_only"] = dict(ba=round(cv_ba_clf("lr", dur_mean[m][:, None], y2, splits), 4))
    out["above_binom"] = bool(out["lr"]["ba"] >= binom)
    return out


def run_t2():
    res = Parallel(n_jobs=N_JOBS)(delayed(t2_subject)(s) for s in SUBJECTS)
    sens = {}
    for var, path in (("minus1", OUT / "annotations_sensitivity.csv"),):
        pass
    # 敏感性：±1 dB 变体（同一被试同一种子）
    sens_rows = {}
    for var in ("minus1", "plus1"):
        dfp = OUT / f"annotations_sensitivity.csv"
        allrows = [r for r in csv.DictReader(dfp.open(encoding="utf-8-sig")) if r["variant"] == var]
        tmp = OUT / f"annot_{var}.csv"
        with tmp.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()), extrasaction="ignore")
            w.writeheader()
            for r in allrows:
                w.writerow(r)
        for s in SUBJECTS:
            r = t2_subject(s, tmp)
            sens_rows.setdefault(s, {})[var] = r["lr"]["ba"]
        tmp.unlink()
    (OUT / "t2.json").write_text(json.dumps(dict(main=res, sensitivity=sens_rows), indent=1, ensure_ascii=False),
                                 encoding="utf-8")
    ba = [r["lr"]["ba"] for r in res]
    print(f"T2 lr mean BA {np.mean(ba):.3f} | xgb {np.mean([r['xgb']['ba'] for r in res]):.3f} | "
          f"dur_mean_only {np.mean([r['dur_mean_only']['ba'] for r in res]):.3f} | "
          f"above binom {sum(r['above_binom'] for r in res)}/15 | perm<0.05 {sum(r['perm_p'] < 0.05 for r in res)}/15")


# ---------------------------------------------------------------- T3：脑电是否跟踪时间结构
def lp8_resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    from math import gcd
    g = gcd(fs_in, fs_out)
    sos = butter(4, 8, "lowpass", fs=fs_in, output="sos")
    return resample_poly(sosfiltfilt(sos, x, axis=-1), fs_out // g, fs_in // g, axis=-1)


def audio_env_100hz(aud_row: np.ndarray) -> np.ndarray:
    """单试次线性 RMS 包络 @100 Hz（10 ms 窗），8 Hz 低通。"""
    n = len(aud_row) // 441 * 441
    p = (aud_row[:n].reshape(-1, 441) ** 2).mean(-1)
    e = np.sqrt(p)
    return lp8_resample(e[None, :], 100, 100)[0]


def t3_subject(s: str):
    overt_cache(s)
    X_all, stim_all, blink_all, rows_all = load_overt(s)
    mw = stim_all >= 6
    X, rows = X_all[mw], rows_all[mw]
    aud, stim_a, eeg_row = load_audio_trials(s)
    # 按 eeg_row 对齐（缓存按行排序，音频试次与脑电行一一对应）
    order = {int(r) + 1: i for i, r in enumerate(rows)}      # 音频文件里的脑电行号从 1 起
    idx = np.array([order[int(r)] for r in eeg_row if int(r) in order])
    aud_rows = [int(r) for r in eeg_row if int(r) in order]
    env = np.stack([audio_env_100hz(aud[t]) for t in range(len(stim_a)) if int(eeg_row[t]) in order])
    E100 = lp8_resample(X[idx], 128, 100)                     # (n, 6, 400)
    sl = slice(50, 400)                                       # 0.5–4.0 s
    def corr_block(eeg, en):
        e = eeg - eeg.mean(-1, keepdims=True)
        v = en - en.mean(-1, keepdims=True)
        return (e * v[None, :]).sum(-1) / (np.sqrt((e * e).sum(-1) * (v * v).sum() + 1e-12))
    r_obs = np.stack([corr_block(E100[i, :, sl], env[i][sl]) for i in range(len(idx))])   # (n, 6)
    rng = np.random.default_rng(SEED)
    r_mis, r_shift = [], []
    for i in range(len(idx)):
        j = int(rng.choice([k for k in range(len(idx)) if k != i]))
        r_mis.append(corr_block(E100[i, :, sl], env[j][sl]))
        sh = int(rng.integers(80, 320))
        e2 = np.roll(env[i], sh)
        r_shift.append(corr_block(E100[i, :, sl], e2[sl]))
    r_mis, r_shift = np.array(r_mis), np.array(r_shift)
    # (b) 滞后：−300..+300 ms
    lags = range(-30, 31, 1)
    cc = []
    for lag in lags:
        if lag >= 0:
            a0, b0 = sl.start + lag, min(sl.stop + lag, 400)
            cc.append(np.mean([np.corrcoef(E100[i, c, a0:b0], env[i][sl.start:sl.start + (b0 - a0)])[0, 1]
                               for i in range(len(idx)) for c in (0, 1)]))
        else:
            a0, b0 = sl.start - lag, sl.stop
            cc.append(np.mean([np.corrcoef(E100[i, c, sl.start:sl.start + (b0 - a0)], env[i][a0:b0])[0, 1]
                               for i in range(len(idx)) for c in (0, 1)]))
    best_lag = int(lags[int(np.argmax(cc))]) * 10
    # (c) 时长预测：窗内发声总时长（标注），岭回归，折外 R²
    rows_w, y_w, T_w, clean_w, _ = load_time_feats()[s]
    _, _, _, _, dur_cols = load_time_feats()[s]
    Tf = load_time_feats()[s][2]
    dur_tot = Tf[:, 8:12]                                     # dur_1..4（总发声时长）
    align = {int(r) : i for i, r in enumerate(rows_w)}
    idx_w = np.array([align[int(r)] for r in aud_rows if int(r) in align])
    wins = ((0.7, 1.75), (1.5, 2.55), (2.3, 3.35), (3.1, 4.0))
    r2_out = {}
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    splits_w = Pv.time_blocked_splits(rows_w, K_MAIN, G_MAIN)
    for k, (w0, w1) in enumerate(wins):
        a0, b0 = int(w0 * 100), int(w1 * 100)
        Xw = lp8_resample(E100[idx_w, :, a0:b0], 100, 32).reshape(len(idx_w), -1)
        tgt = dur_tot[:, k]
        splits = Pv.time_blocked_splits(rows_w, K_MAIN, G_MAIN)
        oof = np.full(len(tgt), np.nan)
        for tr, te in splits:
            sc = StandardScaler().fit(Xw[tr]); reg = Ridge(alpha=10.0).fit(sc.transform(Xw[tr]), tgt[tr])
            oof[te] = reg.predict(sc.transform(Xw[te]))
        ss = ((tgt - tgt.mean()) ** 2).sum()
        r2 = 1 - ((tgt - oof) ** 2).sum() / (ss + 1e-12)
        rng2 = np.random.default_rng(SEED + 1)
        null = []
        for _ in range(100):
            oof2 = oof.copy()
            for _, te in splits:
                oof2[te] = rng2.permutation(oof2[te])
            null.append(1 - ((tgt - oof2) ** 2).sum() / (ss + 1e-12))
        r2_out[f"win{k+1}"] = dict(r2=round(float(r2), 4), null_mean=round(float(np.mean(null)), 4),
                                   p=round(float((1 + (np.array(null) >= r2).sum()) / (1 + len(null))), 4))
    # (d) 起点锁时平均波形（描述性）
    X8 = lp8_resample(X, 128, 128)
    on1 = {int(r["eeg_row"]): float(r["on_1"]) for r in csv.DictReader((OUT / "annotations.csv").open(encoding="utf-8-sig"))
           if r["kind"] == "word"}
    ep = []
    for i, r in enumerate(aud_rows):
        c = on1.get(int(r))
        if c is None or not (0.3 <= c <= 3.4):
            continue
        a = int(round(c * 128)) - 38
        ep.append(X8[idx[i], :, a:a + 116])                   # −300..+600 ms
    ep = np.array(ep)
    avg = ep.mean(0)                                          # (6, 116)
    base = avg[:, 10:26].mean(-1, keepdims=True)              # −300..−100 ms
    front = (avg[:2, 38:77] - base[:2]).mean()                # 0..+300 ms
    post = (avg[4:, 38:77] - base[4:]).mean()
    return {"subject": s, "n_word": int(len(idx)),
            "r_median": {CH_NAMES[c]: round(float(np.median(r_obs[:, c])), 3) for c in range(6)},
            "r_mis_median": {CH_NAMES[c]: round(float(np.median(r_mis[:, c])), 3) for c in range(2)},
            "r_shift_median": {CH_NAMES[c]: round(float(np.median(r_shift[:, c])), 3) for c in range(2)},
            "best_lag_ms": best_lag, "dur_r2": r2_out,
            "onset_locked": dict(front_uV=round(float(front * 1e6), 1), front_minus_post_uV=round(float((front - post) * 1e6), 1))}


def run_t3():
    res = Parallel(n_jobs=N_JOBS)(delayed(t3_subject)(s) for s in SUBJECTS)
    (OUT / "t3.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for c in ("F3", "F4"):
        obs = np.array([r["r_median"][c] for r in res]); mis = np.array([r["r_mis_median"][c] for r in res])
        from scipy.stats import wilcoxon
        w, p = wilcoxon(obs, mis, alternative="greater")
        print(f"T3a {c}: obs median of medians {np.median(obs):+.3f} vs mismatch {np.median(mis):+.3f} "
              f"| Wilcoxon one-sided p={p:.4g} | higher in {sum(o > m for o, m in zip(obs, mis))}/15")
    print("T3b best lag (ms):", [r["best_lag_ms"] for r in res])
    print("T3c R2:", {k: round(float(np.mean([r["dur_r2"][k]["r2"] for r in res])), 3) for k in ("win1", "win2", "win3", "win4")})
    print("T3c null:", {k: round(float(np.mean([r["dur_r2"][k]["null_mean"] for r in res])), 3) for k in ("win1", "win2", "win3", "win4")})


# ---------------------------------------------------------------- T4：控制时间结构之后再解词
def run_t4():
    X_by, y_by, rows_by = {}, {}, {}
    for s in SUBJECTS:
        overt_cache(s)
        X, stim, blink, rows = load_overt(s)
        mw = stim >= 6
        X_by[s], y_by[s], rows_by[s] = X[mw], stim[mw] - 6, rows[mw]
    Tf = load_time_feats()[SUBJECTS[0]][2]
    n_t = Tf.shape[1]
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr, wilcoxon
    res = {s: {} for s in SUBJECTS}
    for s in SUBJECTS:
        X, y, rows = X_by[s], y_by[s], rows_by[s]
        splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
        logbp = Pv.welch_feats(X, "log")
        rows_w, y_w, T_w, clean_w, _ = load_time_feats()[s]
        # NaN（无发声试次的 voiced_db）用无标记的列均值填补
        col = np.nanmean(np.where(clean_w[:, None], T_w, np.nan), axis=0)
        T_w = np.where(np.isnan(T_w), col[None, :], T_w)
        # (i) 15 个词对：脑电 vs 时间特征
        pair_eeg, pair_time = [], []
        for a in range(6):
            for b in range(a + 1, 6):
                m = (y == a) | (y == b)
                if min((y[m] == a).sum(), (y[m] == b).sum()) < 5:
                    continue
                sp = Pv.time_blocked_splits(rows[m], K_MAIN, G_MAIN)
                ya = (y[m] == b).astype(int)
                try:
                    fe = float(balanced_accuracy_score(ya, cv_pred_clf("lr", logbp[m], ya, sp)))
                    ft = float(balanced_accuracy_score(ya, cv_pred_clf("lr", T_w[m], ya, sp)))
                    pair_eeg.append(fe); pair_time.append(ft)
                except AssertionError:
                    continue
        rho = spearmanr(pair_eeg, pair_time).statistic if len(pair_eeg) >= 10 else np.nan
        res[s]["pairs"] = dict(n=len(pair_eeg), rho=round(float(rho), 3) if not np.isnan(rho) else None)
        # (ii) 残差化（时间特征里的 NaN 用训练折均值填补）
        oof = np.full(len(y), -1)
        for tr, te in splits:
            Tm = np.nanmean(T_w[tr], axis=0)
            Tna = np.where(np.isnan(T_w), Tm[None, :], T_w)
            scT = StandardScaler().fit(Tna[tr]); scF = StandardScaler().fit(logbp[tr])
            Ttr, Tte = scT.transform(Tna[tr]), scT.transform(Tna[te])
            Ftr, Fte = scF.transform(logbp[tr]), scF.transform(logbp[te])
            reg = Ridge(alpha=10.0).fit(Ttr, Ftr)
            Frtr, Frte = Ftr - reg.predict(Ttr), Fte - reg.predict(Tte)
            oof[te] = Pv.fit_predict(Frtr, y[tr], Frte)
        res[s]["residual"] = round(float(balanced_accuracy_score(y, oof)), 4)
        # (iv) 典型性分层
        accs = {"near": [], "far": []}
        for tr, te in splits:
            scT = StandardScaler().fit(T_w[tr]); Tstd = scT.transform(T_w)
            med = {c: Tstd[tr][y[tr] == c].mean(0) for c in range(6)}
            d = np.array([np.linalg.norm(Tstd[i] - med[y[i]]) for i in range(len(y))])
            thr = np.median(d[te])
            for name, m in (("near", d[te] <= thr), ("far", d[te] > thr)):
                if m.sum() >= 6 and len(set(y[te][m])) >= 2:
                    accs[name].append(float(balanced_accuracy_score(y[te][m], Pv.fit_predict(logbp[tr], y[tr], logbp[te][m]))))
        res[s]["typicality"] = {k: round(float(np.mean(v)), 4) for k, v in accs.items() if v}
        # (v) 联合 vs 仅时间
        comb = np.hstack([logbp, T_w])
        res[s]["comb_vs_time"] = dict(comb=round(cv_ba_clf("lr", comb, y, splits), 4),
                                      time=round(cv_ba_clf("lr", T_w, y, splits), 4))
        res[s]["p1"] = round(float(balanced_accuracy_score(y, cv_pred_clf("lr", logbp, y, splits))), 4)
    # 组水平
    rhos = [r["pairs"]["rho"] for r in res.values() if r["pairs"]["rho"] is not None]
    w, p_gt = wilcoxon(rhos, alternative="greater")
    resid = [r["residual"] for r in res.values()]
    p1v = [r["p1"] for r in res.values()]
    wt, p_res = wilcoxon(resid, p1v)
    pairs_nf = [(r["typicality"]["near"], r["typicality"]["far"]) for r in res.values()
                if "near" in r["typicality"] and "far" in r["typicality"]]
    wt2, p_typ = wilcoxon([a for a, _ in pairs_nf], [b for _, b in pairs_nf])
    near = [a for a, _ in pairs_nf]
    far = [b for _, b in pairs_nf]
    out = dict(subjects=res,
               group=dict(rho_mean=round(float(np.mean(rhos)), 3), n_pairs_per_subject=[r["pairs"]["n"] for r in res.values()],
                          wilcoxon_p_greater=round(float(p_gt), 5), n_rho_positive=sum(x > 0 for x in rhos),
                          residual_mean=round(float(np.mean(resid)), 4), p1_mean=round(float(np.mean(p1v)), 4),
                          residual_vs_p1_p=round(float(p_res), 4),
                          near_mean=round(float(np.mean(near)), 4), far_mean=round(float(np.mean(far)), 4),
                          typicality_p=round(float(p_typ), 4)))
    (OUT / "t4.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("T4 group:", json.dumps(out["group"], ensure_ascii=False))


# ---------------------------------------------------------------- T6：想象条件的提示混淆（固定协议复核）
def t6_subject(s: str):
    X, y, r = Pv.load_subject(s)                     # 无眨眼想象试次，y=1 命令词
    splits = Pv.time_blocked_splits(r, K_MAIN, G_MAIN)
    Pv.check_splits(splits, r, y, G_MAIN)
    E = Pv.band_envelope(X)
    logbp = Pv.welch_feats(X, "log")
    binom = float(binomial_threshold(len(y), p0=0.5))
    out = {"subject": s, "n": int(len(y)), "binom_thr": binom}
    for name, wins in (("whole", [(0.0, 4.0)]), ("onset", [(0.0, 0.45)]), ("precue", [(0.45, 0.85)]),
                       ("cues", Pv.WIN["cues"]), ("eventfree", Pv.WIN["eventfree"])):
        out[name] = dict(ba=round(float(balanced_accuracy_score(y, cv_pred_clf("lr", Pv.env_feats(E, wins, "log"), y, splits))), 4))
    null = block_perm_null(Pv.env_feats(E, Pv.WIN["eventfree"], "log"), y, r, splits, n_perm=N_PERM)
    out["eventfree_perm_p"] = round(float((1 + (null >= out["eventfree"]["ba"]).sum()) / (1 + len(null))), 4)
    # ERP 模板与投影去除
    out["erp"] = dict(ba=round(float(Pv.cv_ba_custom(
        lambda tr, te: (lambda F: (F[tr], F[te]))(Pv.erp_template_feats(X, Pv.WIN["cues"], tr, y[tr])), y, splits)), 4))
    out["evoked_removed"] = dict(ba=round(float(Pv.cv_ba_custom(
        lambda tr, te: (lambda F: (F[tr], F[te]))(
            Pv.env_feats(Pv.band_envelope(Pv.remove_evoked(X, tr, y[tr], Pv.WIN["cues"])), Pv.WIN["cues"], "log")), y, splits)), 4))
    # 阳性对照：命令词 θ 带注入
    for A in (0.05, 0.1, 0.2):
        X2 = Pv.inject(X, y, A)
        E2 = Pv.band_envelope(X2)
        out[f"inj{A}"] = dict(ba=round(float(balanced_accuracy_score(
            y, cv_pred_clf("lr", Pv.env_feats(E2, Pv.WIN["whole"], "log"), y, splits))), 4))
    return out


def run_t6():
    res = Parallel(n_jobs=N_JOBS)(delayed(t6_subject)(s) for s in SUBJECTS)
    (OUT / "t6.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    ev = [r["eventfree"]["ba"] for r in res]
    ps = [r["eventfree_perm_p"] for r in res]
    print(f"T6 eventfree: mean {np.mean(ev):.3f} (随机 0.5) | above binom {sum(r['eventfree']['ba'] >= r['binom_thr'] for r in res)}/15 "
          f"| perm<0.05 {sum(p < 0.05 for p in ps)}/15")
    for k in ("whole", "onset", "precue", "cues", "erp", "evoked_removed", "inj0.05", "inj0.1", "inj0.2"):
        print(f"  {k}: {np.mean([r[k]['ba'] for r in res]):.3f}")



def t7_subject(s: str, n_shuffle: int = 200, seed: int = SEED):
    """出声命令词训练 → 同被试想象命令词测试（无眨眼）。训练集中与任一测试试次
    采集行距 ≤ 12 的试次移出。零分布：打乱训练标签（保持类计数）后重训。"""
    overt_cache(s)
    X_all, stim_all, _, rows_all = load_overt(s)
    mw = stim_all >= 6
    Xo, rowo = X_all[mw], rows_all[mw]
    Fo = Pv.welch_feats(Xo, "log")
    d = np.load(Pv.CACHE / f"{s}.npz")                   # 预实验缓存：全部想象试次
    mi = (d["blink"] == 0) & (d["stim"] >= 6)            # 无眨眼想象命令词
    o = np.argsort(d["row"][mi], kind="stable")
    Xi = d["X128"][mi][o]
    yi = d["stim"][mi][o].astype(int) - 6
    ri = d["row"][mi][o].astype(int)
    Fi = Pv.welch_feats(Xi, "log")
    assert set(np.unique(yi)) == set(range(6))
    # 预注册的行级清空区在本数据上会移除全部出声训练试次（出声块与想象块交替、块距中位约 8–10 行，
    # 任何出声试次都在某个想象试次的 12 行内）。按 CHANGELOG 的偏离记录：不做行级清空，
    # 改为报告每个出声训练试次到最近想象测试试次的行距分布，并用出声内部 CV 与打乱零分布作对照。
    dmin = np.abs(rowo[:, None] - ri[None, :]).min(axis=1)
    Fo_tr, rowo_tr = Fo, rowo
    sc = StandardScaler().fit(Fo_tr)
    from sklearn.linear_model import LogisticRegression as _LR
    yo = stim_all[mw] - 6
    lr = _LR(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(Fo_tr), yo)
    pred = lr.predict(sc.transform(Fi))
    ba = float(balanced_accuracy_score(yi, pred))
    binom = float(binomial_threshold(len(yi), p0=CHANCE["W6"]))
    rng = np.random.default_rng(seed)
    labels0 = stim_all[mw] - 6
    null = []
    for _ in range(n_shuffle):
        lab = rng.permutation(labels0)
        lr2 = _LR(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(Fo_tr), lab)
        null.append(float(balanced_accuracy_score(yi, lr2.predict(sc.transform(Fi)))))
    null = np.array(null)
    p = float((1 + (null >= ba).sum()) / (1 + len(null)))
    # 同一解码器在出声内部的分块 CV（阳性对照，即 T1 的 P1 配置）
    splits_o = Pv.time_blocked_splits(rowo_tr, K_MAIN, G_MAIN)
    try:
        ba_overt = float(balanced_accuracy_score(yo, cv_pred_clf("lr", Fo_tr, yo, splits_o)))
    except AssertionError:
        ba_overt = float("nan")
    return {"subject": s, "n_train": int(len(Fo_tr)),
            "dist_to_test_median": round(float(np.median(dmin)), 1),
            "dist_to_test_iqr": [round(float(x), 1) for x in np.percentile(dmin, [25, 75])],
            "n_test": int(len(yi)), "ba_transfer": round(ba, 4), "binom_thr": binom,
            "above_binom": bool(ba >= binom), "shuffle_p": round(p, 4),
            "null_mean": round(float(null.mean()), 4),
            "ba_overt_cv": round(ba_overt, 4) if not np.isnan(ba_overt) else None}


def run_t7(subjects=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    subs = subjects or SUBJECTS
    res = Parallel(n_jobs=N_JOBS)(delayed(t7_subject)(s) for s in subs)
    path = OUT / "t7.json"
    merged = {}
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8")):
            merged[r["subject"]] = r
    for r in res:
        merged[r["subject"]] = r
    path.write_text(json.dumps([merged[s] for s in SUBJECTS if s in merged], indent=1, ensure_ascii=False),
                    encoding="utf-8")
    ba = [r["ba_transfer"] for r in res]
    print(f"T7 transfer: mean BA {np.mean(ba):.3f} (随机 {1/6:.3f}) | above binom "
          f"{sum(r['above_binom'] for r in res)}/{len(res)} | shuffle p<0.05 {sum(r['shuffle_p'] < 0.05 for r in res)}/{len(res)} "
          f"| overt-CV control mean {np.mean([r['ba_overt_cv'] for r in res if r['ba_overt_cv'] is not None]):.3f}")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "annot"
    subs = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    t0 = time.time()
    if cmd == "annot":
        run_annot()
    elif cmd == "stimchk":
        run_stimchk()
    elif cmd == "check":
        run_check()
    elif cmd == "t1":
        run_t1(subs)
    elif cmd == "t2":
        run_t2()
    elif cmd == "t3":
        run_t3()
    elif cmd == "t4":
        run_t4()
    elif cmd == "t6":
        run_t6()
    elif cmd == "t7":
        run_t7(subs)
    else:
        raise SystemExit(f"unknown command {cmd}")
    print(f"[{cmd}] {time.time() - t0:.1f} s")
