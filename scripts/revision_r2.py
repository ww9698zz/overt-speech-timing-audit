# -*- coding: utf-8 -*-
"""Revision R2 supplementary analyses (2026-12-19), second-round review.

Unless a variant is itself the object of the test, every analysis keeps the main-study protocol:
K = 5 contiguous temporal blocks, g = 12 acquisition-row guard band, seed 0, class-balanced L2
logistic regression (C = 1), six-class balanced accuracy, subjects as the unit of inference.

Subcommands (each merges its own block into results/timing_study/revision_r2.json):
  cue    Cue structure: cue-evoked potentials in imagined and overt word trials, utterance onsets
         against cue peaks, audibility of the click in the microphone recording, pre-cue / late sounds.
  seg    Segmentation sensitivity: non-overlapping frame windows, segment-ownership windows,
         three-event schemes, and cross-method agreement (precision / recall / F1).
  match  Experiment A: EEG vs pure timing vs fused on identical clean trials and identical splits,
         sub-family decomposition of the 21 timing features, paired block-permutation test.
  resid  Residual sensitivity: band-resolved residualization, voicing-only vs silence-only EEG
         features, richer acoustic covariates (cross-fitted PCA of the dB envelope).
  xfer   Experiment B: blink-matched transfer matrix, distance-stratified transfer,
         block-wise guarded transfer (the registered row guard applied per imagined block).
  env    Envelope coupling: signed voltage vs Hilbert amplitude vs power envelopes, two-sided tests,
         common-average reference, boxcar voicing pattern, lag curves.
  perm   5,000-permutation inference: primary endpoint (group and subject), transfer pipelines,
         word-pair correlation.
  fold   Per-fold sample sizes and class distributions of the blocked protocol.
  stat   Effect sizes, CIs, sign-flip randomization tests, TOST equivalence, Holm correction.
  report Markdown summary -> results/timing_study/R2_REPORT.md

Usage: python scripts/revision_r2.py <cmd> [S01,S02]   (optional subject filter, for smoke tests)
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from io_uner import SUBJECTS  # noqa: E402
from stats import binomial_threshold  # noqa: E402
import pilot_word_vs_vowel as Pv  # noqa: E402
import timing_study as TS  # noqa: E402

OUT = REPO / "results" / "timing_study"
CACHE = OUT / "cache"
RJSON = OUT / "revision_r2.json"
K_MAIN, G_MAIN, SEED = 5, 12, 0
CHANCE = 1.0 / 6.0
CUES = (0.9, 1.7, 2.5, 3.3)                   # nominal cue times (0.8 s cadence)
NONOV = ((0.70, 1.50), (1.50, 2.30), (2.30, 3.10), (3.10, 4.00))   # non-overlapping utterance windows
N_PERM_MAIN = int(os.environ.get("R2_NPERM", "5000"))   # override only for smoke tests
N_PERM_CELL = 200
N_JOBS = 8
CH = TS.CH_NAMES
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


# ---------------------------------------------------------------- generic helpers
def merge_block(block: str, data: dict) -> None:
    out = json.loads(RJSON.read_text(encoding="utf-8")) if RJSON.exists() else {}
    out.setdefault("meta", {}).update(date="2026-12-19", protocol=f"K={K_MAIN}, g={G_MAIN}, seed={SEED}")
    out[block] = data
    RJSON.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[{block}] merged into {RJSON.name}")


def boot_mean_ci(v, n_boot: int = 10000, seed: int = 0) -> dict:
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
                ci=[round(float(lo), 4), round(float(hi), 4)], n=int(len(v)))


def paired_diff(a, b, seed: int = 0) -> dict:
    """a − b across subjects: mean, bootstrap CI, Cohen's dz, paired t, Wilcoxon."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (10000, n))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    p_t = float(stats.ttest_rel(a, b).pvalue)
    try:
        p_w = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:                       # all differences zero
        p_w = 1.0
    sd = float(d.std(ddof=1))
    return dict(mean_diff=round(float(d.mean()), 4), boot_ci=[round(float(lo), 4), round(float(hi), 4)],
                dz=round(float(d.mean() / (sd + 1e-12)), 3), n_positive=int((d > 0).sum()),
                n_negative=int((d < 0).sum()), p_t=round(p_t, 5), p_wilcoxon=round(p_w, 5))


def vs_chance(v, chance: float = CHANCE, margins=(0.03, 0.05)) -> dict:
    """One-sample inference across subjects with effect size, exact sign-flip randomization test,
    TOST equivalence for each margin, 90% CI and the minimum detectable difference at 80% power."""
    v = np.asarray(v, float)
    d = v - chance
    n = len(d)
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))      # 2^n sign patterns
    null = (signs * d).mean(1)
    tost = {}
    for m in margins:
        p_lo = float(stats.ttest_1samp(d, m, alternative="less").pvalue)        # H0: mean ≥ chance + m
        p_hi = float(stats.ttest_1samp(d, -m, alternative="greater").pvalue)    # H0: mean ≤ chance − m
        tost[str(m)] = dict(p=round(max(p_lo, p_hi), 5), equivalent=bool(max(p_lo, p_hi) < 0.05))
    half90 = float(stats.t.ppf(0.95, n - 1)) * se
    mdd = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se
    try:
        p_w = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        p_w = 1.0
    return dict(mean=round(float(v.mean()), 4), chance=chance, n=n,
                dz=round(float(d.mean() / (sd + 1e-12)), 3),
                p_t=round(float(stats.ttest_1samp(d, 0).pvalue), 5), p_wilcoxon=round(p_w, 5),
                p_signflip=round(float((np.abs(null) >= abs(d.mean()) - 1e-12).mean()), 5),
                ci90=[round(float(v.mean() - half90), 4), round(float(v.mean() + half90), 4)],
                mdd80=round(float(mdd), 4), tost=tost)


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    adj = np.empty(n)
    m = 0.0
    for rank, i in enumerate(np.argsort(p)):
        m = max(m, (n - rank) * p[i])
        adj[i] = min(1.0, m)
    return adj


def cv_lr(F, y, splits) -> np.ndarray:
    """Out-of-fold predictions of the primary decoder; NaN cells imputed with training-fold column means."""
    pred = np.full(len(y), -1)
    for tr, te in splits:
        col = np.nanmean(F[tr], axis=0)
        Ftr = np.where(np.isnan(F[tr]), col[None, :], F[tr])
        Fte = np.where(np.isnan(F[te]), col[None, :], F[te])
        pred[te] = Pv.fit_predict(Ftr, y[tr], Fte)
    return pred


def cv_ba(F, y, splits) -> float:
    return float(balanced_accuracy_score(y, cv_lr(F, y, splits)))


def block_perm_labels(y, rng) -> np.ndarray:
    """Permute the labels of contiguous same-class runs. Run lengths are kept exactly; class counts are
    only preserved when all runs have the same length (as in the main-study block permutation)."""
    change = np.where(np.diff(y) != 0)[0] + 1
    starts, ends = np.r_[0, change], np.r_[change, len(y)]
    lab = rng.permutation(y[starts])
    return np.concatenate([np.full(e - st, lab[i]) for i, (st, e) in enumerate(zip(starts, ends))])


def lr_fit_predict(Ztr, ytr, Zte):
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Ztr, ytr).predict(Zte)


def pre_scaled_splits(F, splits):
    """Features standardized per training fold once (label-free, so identical under label permutation)."""
    return [(lambda sc: (sc.transform(F[tr]), sc.transform(F[te]), tr, te))(StandardScaler().fit(F[tr]))
            for tr, te in splits]


def load_subjects(arg):
    return arg.split(",") if arg else SUBJECTS


# ---------------------------------------------------------------- audio caches
def load_segments(s: str) -> dict:
    """Word-trial voiced segments (primary hysteresis detector) keyed by 1-based EEG row, 10 ms units."""
    f = CACHE / f"{s}_segs.json"
    if f.exists():
        return {int(k): v for k, v in json.loads(f.read_text()).items()}
    aud, stim, eeg_row = TS.load_audio_trials(s)
    db = TS.env_db(aud)
    floors = np.median(db[:, :60], axis=1)
    out = {int(eeg_row[t]): TS.detect_segments(db[t], floors[t]) for t in np.where(stim >= 6)[0]}
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def load_audb(s: str):
    """10 ms dB envelope and noise floor of every word trial, sorted by 1-based EEG row."""
    f = CACHE / f"{s}_audb.npz"
    if f.exists():
        d = np.load(f)
        return d["rows"].astype(int), d["db"].astype(float), d["floor"].astype(float)
    aud, stim, eeg_row = TS.load_audio_trials(s)
    db = TS.env_db(aud)
    floors = np.median(db[:, :60], axis=1)
    wi = np.where(stim >= 6)[0]
    o = np.argsort(eeg_row[wi], kind="stable")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, rows=eeg_row[wi][o].astype(int), db=db[wi][o].astype(np.float32), floor=floors[wi][o])
    return eeg_row[wi][o].astype(int), db[wi][o].astype(float), floors[wi][o].astype(float)


def voiced_mask_128(segs, dil: int = 0) -> np.ndarray:
    """Voiced mask at 128 Hz from 10 ms segments; dil dilates by `dil` samples on each side."""
    m10 = np.zeros(400, bool)
    for a, b in segs:
        m10[a:b] = True
    m = m10[np.minimum((np.arange(Pv.T) * 100) // 128, 399)]
    if dil:
        m = np.convolve(m.astype(float), np.ones(2 * dil + 1), "same") > 0
    return m


# ---------------------------------------------------------------- cue structure
def robust_erp(X: np.ndarray) -> np.ndarray:
    """Robust-z averaged waveform per channel, baseline-corrected over 0.45–0.85 s."""
    sc = np.median(np.abs(X - np.median(X, axis=-1, keepdims=True)), axis=-1) * 1.4826 + 1e-12
    erp = (X / sc[..., None]).mean(0)
    b = slice(int(0.45 * Pv.FS), int(0.85 * Pv.FS))
    return erp - erp[:, b].mean(-1, keepdims=True)


def peak_props(x: np.ndarray, fs: int):
    j = int(np.argmax(x))
    half = x[j] / 2.0
    l = r = j
    while l > 0 and x[l] > half:
        l -= 1
    while r < len(x) - 1 and x[r] > half:
        r += 1
    return float(x[j]), j, max(r - l - 2, 1) / fs * 1000.0      # samples between the first off-peak samples


def cue_subject(s: str) -> dict:
    fs = Pv.FS
    d = np.load(Pv.CACHE / f"{s}.npz")
    mw = (d["blink"] == 0) & (d["stim"] >= 6)
    mv = (d["blink"] == 0) & (d["stim"] <= 5)
    diff_i = robust_erp(d["X128"][mw].astype(float)) - robust_erp(d["X128"][mv].astype(float))
    Xo, stim_o, _, _ = TS.load_overt(s)
    diff_o = robust_erp(Xo[stim_o >= 6].astype(float)) - robust_erp(Xo[stim_o <= 5].astype(float))
    out = {"subject": s, "n_imag_words": int(mw.sum()), "n_imag_vowels": int(mv.sum()),
           "n_overt_words": int((stim_o >= 6).sum())}

    win = lambda c: (int((c - 0.05) * fs), int((c + 0.22) * fs))  # noqa: E731  peak search window per cue
    fci = diff_i[:4].mean(0)
    mask = np.ones(Pv.T, bool)                          # reference samples for the peak z-score:
    mask[:int(0.85 * fs)] = False                        # whole post-cue epoch minus +-0.10 s around each cue peak
    for c in CUES:
        pk = win(c)[0] + int(np.argmax(fci[win(c)[0]:win(c)[1]]))
        mask[max(0, pk - int(0.10 * fs)):pk + int(0.10 * fs)] = False
    vals = np.array([fci[i:i + 3].mean() for i in range(Pv.T - 3) if mask[i:i + 3].all()])
    mu, sd = float(vals.mean()), float(vals.std())

    fc_i = diff_i[:4].mean(0)
    for k, c in enumerate(CUES, 1):                     # imagined trials: cue-evoked peaks and control windows
        a, b = win(c)
        amp, j, fwhm = peak_props(fc_i[a:b], fs)
        out[f"imag_cue{k}"] = dict(
            latency=round((a + j) / fs, 3), amp=round(amp, 3), fwhm_ms=round(fwhm, 0),
            chans={ch: round(float(diff_i[ci, a + j]), 3) for ci, ch in enumerate(CH)},
            z_vs_noncue=round((amp - mu) / (sd + 1e-12), 2),
            control_max=round(float(fc_i[int((c + 0.30) * fs):int((c + 0.70) * fs)].max()), 3))
    # overt trials (descriptive): word-minus-vowel amplitude at the imagined-trial peak latency of the same subject
    fc_o = diff_o[:4].mean(0)
    for k, c in enumerate(CUES, 1):
        j = int(round(out[f"imag_cue{k}"]["latency"] * fs))
        out[f"overt_cue{k}"] = dict(latency=out[f"imag_cue{k}"]["latency"], amp=round(float(fc_o[j]), 3),
                                    chans={ch: round(float(diff_o[ci, j]), 3) for ci, ch in enumerate(CH)})

    # microphone: is the click itself recorded? Trial-average (floor-relative) envelope of word trials that are
    # quiet around the cue (every voiced segment ends >= 0.15 s before or starts >= 0.10 s after the cue);
    # excess of the +-30 ms window around the nominal cue over the quietest part of the preceding 260 ms
    rows_db, db, floors = load_audb(s)
    segs = load_segments(s)
    mic = []
    for c in CUES:
        sel = [i for i, r in enumerate(rows_db)
               if all(b / 100 <= c - 0.15 or a / 100 >= c + 0.10 for a, b in segs[int(r)])]
        if sel:
            env = (db[sel] - floors[sel, None]).mean(0)
            exc = float(env[int((c - 0.03) * 100):int((c + 0.03) * 100)].max()
                        - np.percentile(env[int((c - 0.30) * 100):int((c - 0.04) * 100)], 20))
        else:
            exc = float("nan")
        mic.append(dict(excess_db=round(exc, 2), n_trials=len(sel)))
    out["mic_click"] = mic
    out["env_avg_word"] = ((db - floors[:, None]).mean(0)).round(2).tolist()     # all word trials, for figures
    out["wave_imag_fc"] = fci.round(4).tolist()                                 # cue-evoked difference wave, for figures
    out["wave_imag_ch"] = diff_i.round(4).tolist()

    # segments: utterance counts, pre-cue (< 0.70 s) and late (>= 3.75 s) sounds and their level
    segs = load_segments(s)
    n_pre = n_pre_speech = n_late = n_late_speech = n_four = 0
    for i, r in enumerate(rows_db):
        sg, pk = segs[int(r)], float(np.percentile(db[i], 99))
        pre = [x for x in sg if x[0] < 70]
        late = [x for x in sg if x[0] >= 375]
        n_pre += bool(pre)
        n_late += bool(late)
        n_pre_speech += any(db[i][a:b].max() >= pk - 6.0 for a, b in pre)
        n_late_speech += any(db[i][a:b].max() >= pk - 6.0 for a, b in late)
        n_four += int(TS.trial_features(sg, "word")["n_win_voiced"] == 4)
    out.update(n_four_windows=int(n_four), n_precue_sound=int(n_pre), n_precue_speech_level=int(n_pre_speech),
               n_late_sound=int(n_late), n_late_speech_level=int(n_late_speech))

    # utterance onset minus the cue-evoked peak of the same subject (clean trials only)
    on = [r for r in csv.DictReader((OUT / "annotations.csv").open(encoding="utf-8-sig"))
          if r["subject"] == s and r["kind"] == "word" and r["flag_word"] == ""]
    out["onset_minus_cuepeak_median"] = [
        round(float(np.median([float(r[f"on_{k}"]) - out[f"imag_cue{k}"]["latency"]
                               for r in on if int(r[f"nseg_{k}"]) > 0])), 3) for k in range(1, 5)]
    out["n_clean"] = len(on)
    return out


def run_cue(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(cue_subject)(s) for s in load_subjects(subjects))
    summ = {}
    for name in ("imag", "overt"):
        for k in range(1, 5):
            key = f"{name}_cue{k}"
            lat = np.array([r[key]["latency"] for r in res])
            amp = np.array([r[key]["amp"] for r in res])
            rec = dict(latency_median=round(float(np.median(lat)), 3), latency_range=[float(lat.min()), float(lat.max())],
                       amp_median=round(float(np.median(amp)), 3), amp_pos=f"{int((amp > 0).sum())}/{len(res)}",
                       chans_median={ch: round(float(np.median([r[key]["chans"][ch] for r in res])), 3) for ch in CH})
            if name == "imag":
                fw = np.array([r[key]["fwhm_ms"] for r in res])
                z = np.array([r[key]["z_vs_noncue"] for r in res])
                ctl = np.array([r[key]["control_max"] for r in res])
                rec.update(fwhm_ms_median=round(float(np.median(fw)), 0),
                           z_median=round(float(np.median(z)), 2), z_min=round(float(z.min()), 2),
                           n_z_gt2=int((z > 2).sum()), vs_control=paired_diff(amp, ctl))
            summ[key] = rec
    exc = np.array([[c["excess_db"] for c in r["mic_click"]] for r in res])      # (15, 4); NaN where no quiet trial
    with np.errstate(all="ignore"):
        mx = np.nanmax(exc, axis=1)
        per_cue = np.nanmedian(exc, axis=0)
    summ["mic_click_excess_db"] = dict(per_cue_median=[round(float(x), 2) for x in per_cue],
                                       max_per_subject=[round(float(x), 2) for x in mx],
                                       max_overall=round(float(np.nanmax(exc)), 2),
                                       n_subjects_any_cue_ge3db=int((mx >= 3.0).sum()),
                                       quiet_trials_per_cue=[sum(r["mic_click"][k]["n_trials"] for r in res) for k in range(4)])
    tot = lambda k: int(sum(r[k] for r in res))  # noqa: E731
    summ["trials"] = dict(n_word=int(sum(r["n_overt_words"] for r in res)), n_four_windows=tot("n_four_windows"),
                          n_precue_sound=tot("n_precue_sound"), n_precue_speech_level=tot("n_precue_speech_level"),
                          n_late_sound=tot("n_late_sound"), n_late_speech_level=tot("n_late_speech_level"))
    om = np.array([r["onset_minus_cuepeak_median"] for r in res])
    summ["onset_minus_cuepeak_median_s"] = dict(
        per_cue=[round(float(x), 3) for x in np.median(om, axis=0)],
        per_cue_range=[[round(float(x), 3) for x in (om[:, k].min(), om[:, k].max())] for k in range(4)])
    merge_block("cue", dict(subjects=res, summary=summ))


# ---------------------------------------------------------------- segmentation sensitivity
def own_stats(segs, w0: float, w1: float) -> dict:
    """Segment-ownership window: every segment is attributed to the window in which it starts."""
    a, b = w0 * 100, w1 * 100
    owned = [sg for sg in segs if a <= sg[0] < b]
    if not owned:
        return dict(on=w1, off=w1, dur=0.0, nseg=0)
    return dict(on=owned[0][0] / 100, off=owned[-1][1] / 100,
                dur=sum(e - s0 for s0, e in owned) / 100, nseg=len(owned))


def timing21(ws) -> list:
    """Four per-utterance stat dicts -> 21-d pure timing vector in the canonical column order."""
    on = [w["on"] for w in ws]
    dur = [w["dur"] for w in ws]
    isi = [on[k] - on[k - 1] for k in range(1, 4)]
    return (on + [w["off"] for w in ws] + dur + [w["nseg"] for w in ws] + isi
            + [float(np.std(on)), float(np.mean(dur))])


def three_event(T: np.ndarray, ks) -> np.ndarray:
    """Pure-timing features restricted to three utterance windows (16-d)."""
    ons, durs = T[:, list(ks)], T[:, [8 + k for k in ks]]
    base = [T[:, k] for k in ks] + [T[:, 4 + k] for k in ks] + [T[:, 8 + k] for k in ks] + [T[:, 12 + k] for k in ks]
    isi = [ons[:, i + 1] - ons[:, i] for i in range(2)]
    return np.column_stack(base + isi + [ons.std(1), durs.mean(1)])


def frames_mask(segs, n: int = 400) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in segs:
        m[a:b] = True
    return m


def bool_to_segments(on: np.ndarray, min_len: int, merge_gap: int):
    segs, inside, start = [], False, 0
    for i, v in enumerate(on):
        if v and not inside:
            inside, start = True, i
        elif not v and inside:
            inside = False
            segs.append([start, i])
    if inside:
        segs.append([start, len(on)])
    merged = []
    for sg in segs:
        if merged and sg[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = sg[1]
        else:
            merged.append(sg)
    return [sg for sg in merged if sg[1] - sg[0] >= min_len]


def detect_5ms(aud_row: np.ndarray, floor_db: float) -> np.ndarray:
    """Independent reference detector: ~5 ms RMS frames, single threshold floor + 6 dB,
    min 60 ms, merge gaps < 60 ms; returned as a 10 ms mask."""
    win = 220
    n = len(aud_row) // win
    p = (aud_row[:n * win].reshape(n, win) ** 2).mean(-1)
    on = 10 * np.log10(p + 1e-12) > floor_db + 6.0
    m5 = np.zeros(n, bool)
    for a, b in bool_to_segments(on, min_len=12, merge_gap=12):
        m5[a:b] = True
    return m5[:800].reshape(400, 2).any(1)


def seg_subject(s: str) -> dict:
    import revision_analyses as RA
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    assert np.array_equal(rows_all[mw] + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    segs = load_segments(s)
    clean = aud["clean"]
    rows, y = aud["rows"][clean], aud["y"][clean]
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    TS.assert_splits_mc(splits, rows, y, G_MAIN)
    T = aud["pure21"]
    # self-check: the primary detector reproduces the stored 21-d features through the main windows
    first = next(i for i, r in enumerate(aud["rows"]) if clean[i])
    rec = timing21([TS.window_stats(segs[int(aud["rows"][first])], *w) for w in TS.WORD_WINDOWS])
    assert np.allclose(rec, T[first], atol=1e-9), f"{s}: primary feature reconstruction mismatch"
    F = {"overlapping4_ref": T,
         "nonoverlap_frame4": np.array([timing21([TS.window_stats(segs[int(r)], *w) for w in NONOV])
                                        for r in aud["rows"]]),
         "ownership4": np.array([timing21([own_stats(segs[int(r)], *w) for w in NONOV]) for r in aud["rows"]]),
         "first3": three_event(T, (0, 1, 2)),
         "last3": three_event(T, (1, 2, 3))}
    out = {"subject": s, "n_clean": int(clean.sum())}
    for name, M in F.items():
        out[name] = round(cv_ba(M[clean], y, splits), 4)
    # cross-method agreement on all word trials (frame level, 10 ms) and onset agreement within 50 ms
    aud_raw, stim_a, eeg_row = TS.load_audio_trials(s)
    db = TS.env_db(aud_raw)
    floors = np.median(db[:, :60], axis=1)
    agg = {k: dict(tp=0, fp=0, fn=0) for k in ("minus1", "plus1", "indep5ms")}
    agree = {k: [] for k in ("minus1", "plus1")}
    for t in np.where(stim_a >= 6)[0]:
        prim = frames_mask(segs[int(eeg_row[t])])
        wp = TS.trial_features(segs[int(eeg_row[t])], "word")
        for k, m in (("minus1", frames_mask(TS.detect_segments(db[t], floors[t], on_delta=4.0, off_delta=2.0))),
                     ("plus1", frames_mask(TS.detect_segments(db[t], floors[t], on_delta=6.0, off_delta=4.0))),
                     ("indep5ms", detect_5ms(aud_raw[t], floors[t]))):
            agg[k]["tp"] += int((prim & m).sum())
            agg[k]["fp"] += int((prim & ~m).sum())
            agg[k]["fn"] += int((~prim & m).sum())
        for k, (od, fd) in (("minus1", (4.0, 2.0)), ("plus1", (6.0, 4.0))):
            wv = [TS.window_stats(TS.detect_segments(db[t], floors[t], on_delta=od, off_delta=fd), *w)
                  for w in TS.WORD_WINDOWS]
            for j in range(4):
                if wp[f"nseg_{j + 1}"] > 0 and wv[j]["nseg"] > 0:
                    agree[k].append(abs(wv[j]["on"] - wp[f"on_{j + 1}"]))
    out["agreement"] = {}
    for k, a in agg.items():
        prec = a["tp"] / (a["tp"] + a["fp"] + 1e-12)
        rl = a["tp"] / (a["tp"] + a["fn"] + 1e-12)
        rec = {"precision": round(prec, 4), "recall": round(rl, 4),
               "f1": round(2 * prec * rl / (prec + rl + 1e-12), 4)}
        if k in agree and agree[k]:
            rec.update(onset_agree_50ms=round(float(np.mean(np.array(agree[k]) <= 0.05)), 4),
                       onset_absdev_median_ms=round(float(np.median(agree[k]) * 1000), 1))
        out["agreement"][k] = rec
    return out


def run_seg(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(seg_subject)(s) for s in load_subjects(subjects))
    summ = {}
    ref = np.array([r["overlapping4_ref"] for r in res])
    for name in ("overlapping4_ref", "nonoverlap_frame4", "ownership4", "first3", "last3"):
        v = np.array([r[name] for r in res])
        summ[name] = dict(**boot_mean_ci(v), vs_ref=paired_diff(v, ref) if name != "overlapping4_ref" else None)
    for k in ("minus1", "plus1", "indep5ms"):
        summ[f"agree_{k}"] = {m: round(float(np.mean([r["agreement"][k][m] for r in res])), 4)
                              for m in res[0]["agreement"][k]}
    merge_block("seg", dict(subjects=res, summary=summ))


# ---------------------------------------------------------------- Experiment A: matched samples
FAMILIES = dict(onset=[0, 1, 2, 3, 19], offset=[4, 5, 6, 7], duration=[8, 9, 10, 11, 20],
                ioi=[16, 17, 18], nseg=[12, 13, 14, 15])


def match_subject(s: str) -> dict:
    import revision_analyses as RA
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    assert np.array_equal(rows_all[mw] + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    clean = aud["clean"]
    X, y, rows = X_all[mw][clean], aud["y"][clean], aud["rows"][clean]
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    TS.assert_splits_mc(splits, rows, y, G_MAIN)
    F, T = Pv.welch_feats(X, "log"), aud["pure21"][clean]
    out = {"subject": s, "n_clean": int(clean.sum()),
           "eeg": round(cv_ba(F, y, splits), 4), "timing": round(cv_ba(T, y, splits), 4),
           "fused": round(cv_ba(np.hstack([F, T]), y, splits), 4),
           "loud": round(cv_ba(aud["loud2"][clean], y, splits), 4)}
    # same subjects, all trials: the primary baseline
    splits_all = Pv.time_blocked_splits(rows_all[mw], K_MAIN, G_MAIN)
    Fa = Pv.welch_feats(X_all[mw], "log")
    out["eeg_all"] = round(cv_ba(Fa, aud["y"], splits_all), 4)
    # sub-families of the 21 timing features
    for fam, cols in FAMILIES.items():
        out[f"alone_{fam}"] = round(cv_ba(T[:, cols], y, splits), 4)
        out[f"drop_{fam}"] = round(cv_ba(T[:, [c for c in range(21) if c not in cols]], y, splits), 4)
    # paired block permutation: the same permuted labels drive the EEG and the timing decoder
    rng = np.random.default_rng(SEED)
    obs_d = out["timing"] - out["eeg"]
    null_d, null_e, null_t = [], [], []
    for _ in range(N_PERM_CELL):
        yp = block_perm_labels(y, rng)
        if any(len(np.unique(yp[tr])) < 6 for tr, _ in splits):
            continue
        be, bt = cv_ba(F, yp, splits), cv_ba(T, yp, splits)
        null_e.append(be)
        null_t.append(bt)
        null_d.append(bt - be)
    out["p_perm_timing_minus_eeg"] = round(float((1 + (np.array(null_d) >= obs_d).sum()) / (1 + len(null_d))), 4)
    out["p_perm_eeg"] = round(float((1 + (np.array(null_e) >= out["eeg"]).sum()) / (1 + len(null_e))), 4)
    out["p_perm_timing"] = round(float((1 + (np.array(null_t) >= out["timing"]).sum()) / (1 + len(null_t))), 4)
    # confusion of the all-trial primary decoder (for the trial-count-weighted balanced accuracy)
    pred = cv_lr(Fa, aud["y"], splits_all)
    out["cls_n"] = np.bincount(aud["y"], minlength=6).tolist()
    out["cls_correct"] = np.bincount(aud["y"][pred == aud["y"]], minlength=6).tolist()
    return out


def run_match(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(match_subject)(s) for s in load_subjects(subjects))
    e, t, f = (np.array([r[k] for r in res]) for k in ("eeg", "timing", "fused"))
    summ = dict(eeg=boot_mean_ci(e), timing=boot_mean_ci(t), fused=boot_mean_ci(f),
                eeg_all=boot_mean_ci([r["eeg_all"] for r in res]),
                timing_minus_eeg=paired_diff(t, e), fused_minus_timing=paired_diff(f, t),
                fused_minus_eeg=paired_diff(f, e),
                eeg_all_minus_eeg_clean=paired_diff([r["eeg_all"] for r in res], e),
                n_timing_gt_eeg=int((t > e).sum()), n_fused_gt_timing=int((f > t).sum()),
                p_perm_timing_minus_eeg_sig=int(sum(r["p_perm_timing_minus_eeg"] < 0.05 for r in res)),
                p_perm_eeg_sig=int(sum(r["p_perm_eeg"] < 0.05 for r in res)),
                p_perm_timing_sig=int(sum(r["p_perm_timing"] < 0.05 for r in res)))
    for fam in FAMILIES:
        a, d = np.array([r[f"alone_{fam}"] for r in res]), np.array([r[f"drop_{fam}"] for r in res])
        summ[f"alone_{fam}"] = dict(**boot_mean_ci(a))
        summ[f"drop_{fam}"] = dict(**boot_mean_ci(d), vs_full=paired_diff(d, t))
    n_all = np.sum([r["cls_n"] for r in res], axis=0)
    c_all = np.sum([r["cls_correct"] for r in res], axis=0)
    summ["weighted_ba_all_trials"] = dict(value=round(float(np.mean(c_all / n_all)), 4),
                                          recall_per_class=[round(float(x), 4) for x in c_all / n_all],
                                          n_per_class=n_all.tolist())
    merge_block("match", dict(subjects=res, summary=summ))


# ---------------------------------------------------------------- residual sensitivity
def resid_ridge_nested(F, cov_folds, y, splits) -> float:
    """Nested-CV linear Ridge residualization (same penalty grid and inner CV as the eight-model battery).
    cov_folds[f] = (T_train, T_test) lets covariates be cross-fitted inside the training fold."""
    oof = np.full(len(y), -1)
    for (tr, te), (Ttr, Tte) in zip(splits, cov_folds):
        col = np.nanmean(Ttr, axis=0)
        Ttr = np.where(np.isnan(Ttr), col[None, :], Ttr)
        Tte = np.where(np.isnan(Tte), col[None, :], Tte)
        scT, scF = StandardScaler().fit(Ttr), StandardScaler().fit(F[tr])
        Ttr, Tte, Ftr, Fte = scT.transform(Ttr), scT.transform(Tte), scF.transform(F[tr]), scF.transform(F[te])
        best_s, best_a = -1e9, 10.0
        for alp in ALPHAS:
            mses = []
            for itr, iva in KFold(n_splits=4, shuffle=False).split(Ttr):
                r = Ridge(alpha=alp).fit(Ttr[itr], Ftr[itr])
                mses.append(-float(np.mean((Ftr[iva] - r.predict(Ttr[iva])) ** 2)))
            if float(np.mean(mses)) > best_s:
                best_s, best_a = float(np.mean(mses)), alp
        reg = Ridge(alpha=best_a).fit(Ttr, Ftr)
        oof[te] = Pv.fit_predict(Ftr - reg.predict(Ttr), y[tr], Fte - reg.predict(Tte))
    return float(balanced_accuracy_score(y, oof))


def resid_subject(s: str) -> dict:
    import revision_analyses as RA
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    X, y, rows = X_all[mw], stim_all[mw] - 6, rows_all[mw]
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    assert np.array_equal(rows + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    T = aud["pure21"]
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    TS.assert_splits_mc(splits, rows, y, G_MAIN)
    F = Pv.welch_feats(X, "log")                       # flat index = ch * 5 + band
    cov_pure = [(T[tr], T[te]) for tr, te in splits]
    out = {"subject": s, "raw_all": round(cv_ba(F, y, splits), 4),
           "resid_all": round(resid_ridge_nested(F, cov_pure, y, splits), 4)}
    band_sets = dict(delta=[5 * c + 0 for c in range(6)], theta=[5 * c + 1 for c in range(6)],
                     alpha_beta=[5 * c + b for c in range(6) for b in (2, 3)])
    for name, cols in band_sets.items():
        out[f"raw_{name}"] = round(cv_ba(F[:, cols], y, splits), 4)
        out[f"resid_{name}"] = round(resid_ridge_nested(F[:, cols], cov_pure, y, splits), 4)

    # voicing-only vs silence-only band power inside the same overt trials (masks from the audio)
    segs = load_segments(s)
    vm = np.array([voiced_mask_128(segs[int(r)]) for r in rows + 1])
    sm = np.array([~voiced_mask_128(segs[int(r)], dil=19) for r in rows + 1])   # ≥ 150 ms from any speech
    E = Pv.band_envelope(X)
    mean_mask = lambda m: np.log10(np.array([(E[i] * m[i][None, None, :]).sum(-1) / max(m[i].sum(), 1) for i in range(len(rows))]) + 1e-20).reshape(len(rows), -1)  # noqa: E731
    fv, fs_ = mean_mask(vm), mean_mask(sm)
    out.update(voiced_only=round(cv_ba(fv, y, splits), 4), silence_only=round(cv_ba(fs_, y, splits), 4),
               voiced_resid=round(resid_ridge_nested(fv, cov_pure, y, splits), 4),
               silence_fraction=round(float(sm.mean()), 4))

    # richer acoustic covariates: cross-fitted PCA (10 components) of the floor-relative dB envelope, 0.70–4.00 s
    rows_db, db, floors = load_audb(s)
    assert np.array_equal(rows_db, rows + 1)
    Z = np.clip(db - floors[:, None], -10.0, 40.0)[:, 70:]
    Tp = np.full((len(rows), 10), np.nan)                # test rows: PCA fitted on the training fold
    cov = []
    for tr, te in splits:
        Ttr = np.full((len(tr), 10), np.nan)
        for itr, iva in KFold(n_splits=4, shuffle=False).split(tr):   # cross-fitted coordinates for training rows
            sc = StandardScaler().fit(Z[tr[itr]])
            pca = PCA(n_components=10, random_state=SEED).fit(sc.transform(Z[tr[itr]]))
            Ttr[iva] = pca.transform(sc.transform(Z[tr[iva]]))
        sc = StandardScaler().fit(Z[tr])
        pca = PCA(n_components=10, random_state=SEED).fit(sc.transform(Z[tr]))
        Tp[te] = pca.transform(sc.transform(Z[te]))
        cov.append((Ttr, Tp[te]))
    out["envpca_only"] = round(cv_ba(Tp, y, splits), 4)
    out["resid_envpca"] = round(resid_ridge_nested(F, cov, y, splits), 4)
    cov_both = [(np.hstack([T[tr], a]), np.hstack([T[te], b])) for (tr, te), (a, b) in zip(splits, cov)]
    out["resid_pure_plus_envpca"] = round(resid_ridge_nested(F, cov_both, y, splits), 4)
    return out


def run_resid(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(resid_subject)(s) for s in load_subjects(subjects))
    keys = ["raw_all", "resid_all", "raw_delta", "resid_delta", "raw_theta", "resid_theta", "raw_alpha_beta",
            "resid_alpha_beta", "voiced_only", "silence_only", "voiced_resid", "envpca_only", "resid_envpca",
            "resid_pure_plus_envpca"]
    summ = {k: boot_mean_ci([r[k] for r in res]) for k in keys}
    base = np.array([r["raw_all"] for r in res])
    for k in ("resid_all", "resid_envpca", "resid_pure_plus_envpca", "voiced_only", "silence_only", "voiced_resid"):
        summ[k]["vs_raw"] = paired_diff([r[k] for r in res], base)
    summ["silence_fraction"] = round(float(np.mean([r["silence_fraction"] for r in res])), 4)
    merge_block("resid", dict(subjects=res, summary=summ))


# ---------------------------------------------------------------- Experiment B: transfer controls
def xfer_subject(s: str) -> dict:
    Xo_all, stim_all, blink_all, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    Fo, yo, bo, rowo = Pv.welch_feats(Xo_all[mw], "log"), stim_all[mw] - 6, blink_all[mw], rows_all[mw]
    d = np.load(Pv.CACHE / f"{s}.npz")
    iw = d["stim"] >= 6
    o = np.argsort(d["row"][iw], kind="stable")
    Xi, yi, bi, rowi = (d["X128"][iw][o], d["stim"][iw][o].astype(int) - 6, d["blink"][iw][o],
                        d["row"][iw][o].astype(int))
    Fi = Pv.welch_feats(Xi, "log")
    rng = np.random.default_rng(SEED)
    train_sets = {"all": np.ones(len(yo), bool), "blinkfree": bo == 0, "blink": bo == 1}
    test_sets = {"imag_blinkfree": bi == 0, "imag_blink": bi == 1}
    cnt = lambda m: np.bincount(yo[m], minlength=6)  # noqa: E731
    out = {"subject": s, "cells": {}, "overt_cv": {},
           "elig": dict(bf5=bool(cnt(train_sets["blinkfree"]).min() >= 5), bl5=bool(cnt(train_sets["blink"]).min() >= 5),
                        bf2=bool(cnt(train_sets["blinkfree"]).min() >= 2), bl2=bool(cnt(train_sets["blink"]).min() >= 2))}
    for tn, tm in train_sets.items():
        for en, em in test_sets.items():
            rec = dict(n_train=int(tm.sum()), n_test=int(em.sum()), min_class_train=int(cnt(tm).min()),
                       min_class_test=int(np.bincount(yi[em], minlength=6).min()))
            if len(np.unique(yo[tm])) == 6 and len(np.unique(yi[em])) == 6:
                sc = StandardScaler().fit(Fo[tm])
                Ztr, Zte = sc.transform(Fo[tm]), sc.transform(Fi[em])
                ba = float(balanced_accuracy_score(yi[em], lr_fit_predict(Ztr, yo[tm], Zte)))
                null = np.array([balanced_accuracy_score(yi[em], lr_fit_predict(Ztr, rng.permutation(yo[tm]), Zte))
                                 for _ in range(N_PERM_CELL)])
                rec.update(ba=round(ba, 4), null_mean=round(float(null.mean()), 4),
                           perm_p=round(float((1 + (null >= ba).sum()) / (1 + len(null))), 4))
            out["cells"][f"{tn}__{en}"] = rec
        try:                                          # within-overt blocked CV of the same training subset
            sp = Pv.time_blocked_splits(rowo[tm], K_MAIN, G_MAIN)
            TS.assert_splits_mc(sp, rowo[tm], yo[tm], G_MAIN)
            out["overt_cv"][tn] = dict(ba=round(cv_ba(Fo[tm], yo[tm], sp), 4), n=int(tm.sum()))
        except AssertionError:
            out["overt_cv"][tn] = None

    # distance analyses: all-overt decoder tested on blink-free imagined words
    em = test_sets["imag_blinkfree"]
    yte, rte = yi[em], rowi[em]
    sc = StandardScaler().fit(Fo)
    pred = lr_fit_predict(sc.transform(Fo), yo, sc.transform(Fi[em]))
    dmin = np.abs(rte[:, None] - rowo[None, :]).min(1)
    strata = ((0, 10), (10, 25), (25, 50), (50, 10 ** 6))
    out["dist"] = dict(median=float(np.median(dmin)), iqr=[float(x) for x in np.percentile(dmin, [25, 75])],
                       max=float(dmin.max()), strata={}, _rows=np.column_stack([dmin, yte, pred]).tolist())
    for lo, hi in strata:
        m = (dmin > lo) & (dmin <= hi)
        key = f"{lo}-{hi if hi < 10 ** 6 else 'inf'}"
        out["dist"]["strata"][key] = dict(
            n=int(m.sum()), ba=round(float(balanced_accuracy_score(yte[m], pred[m])), 4)
            if m.sum() >= 6 and len(np.unique(yte[m])) == 6 else None)
    # block-wise guarded transfer: for every imagined test block, drop overt training trials within g rows
    brk = np.where(np.diff(rte) > 1)[0] + 1
    starts, ends = np.r_[0, brk], np.r_[brk, len(rte)]
    for g in (12, 24):
        gp = np.full(len(rte), -1)
        skipped = 0
        for a, b in zip(starts, ends):
            tm = np.abs(rowo[:, None] - rte[a:b][None, :]).min(1) > g
            if len(np.unique(yo[tm])) < 6:
                skipped += 1
                continue
            sc = StandardScaler().fit(Fo[tm])
            gp[a:b] = lr_fit_predict(sc.transform(Fo[tm]), yo[tm], sc.transform(Fi[em][a:b]))
        m = gp >= 0
        ok = bool(m.sum()) and len(np.unique(yte[m])) == 6
        out[f"guarded{g}"] = dict(ba=round(float(balanced_accuracy_score(yte[m], gp[m])), 4) if ok else None,
                                  unguarded_same_trials=round(float(balanced_accuracy_score(yte[m], pred[m])), 4) if ok else None,
                                  n_test=int(m.sum()), n_blocks=int(len(starts)), n_blocks_skipped=skipped)
    return out


def run_xfer(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(xfer_subject)(s) for s in load_subjects(subjects))
    summ = dict(cells={}, overt_cv={})
    for cell in res[0]["cells"]:
        summ["cells"][cell] = {}
        for flag in (None, "bf5", "bl5", "bf2", "bl2"):
            sel = [r for r in res if (flag is None or r["elig"][flag]) and r["cells"][cell].get("ba") is not None]
            if sel:
                v = np.array([r["cells"][cell]["ba"] for r in sel])
                summ["cells"][cell][flag or "all_valid"] = dict(
                    **boot_mean_ci(v), n_eligible=int(sum(1 for r in res if flag is None or r["elig"][flag])),
                    n_train=int(np.mean([r["cells"][cell]["n_train"] for r in sel])),
                    perm_sig=int(sum(r["cells"][cell]["perm_p"] < 0.05 for r in sel)))
    for tn in ("all", "blinkfree", "blink"):
        for flag in (None, "bf5", "bl5"):
            sel = [r for r in res if (flag is None or r["elig"][flag]) and r["overt_cv"].get(tn)]
            if sel:
                summ["overt_cv"][f"{tn}|{flag or 'all'}"] = dict(
                    **boot_mean_ci([r["overt_cv"][tn]["ba"] for r in sel]), n_subsets=int(len(sel)))
    rows = np.array(np.vstack([np.array(r["dist"]["_rows"]) for r in res]))
    summ["dist"] = dict(median_of_subject_medians=round(float(np.median([r["dist"]["median"] for r in res])), 1),
                        pooled_median=round(float(np.median(rows[:, 0])), 1),
                        pooled_iqr=[round(float(x), 1) for x in np.percentile(rows[:, 0], [25, 75])],
                        pooled_max=float(rows[:, 0].max()), strata={})
    for key in res[0]["dist"]["strata"]:
        lo, hi = key.split("-")
        m = (rows[:, 0] > float(lo)) & (rows[:, 0] <= (float(hi) if hi != "inf" else 10 ** 9))
        v = [r["dist"]["strata"][key]["ba"] for r in res if r["dist"]["strata"][key]["ba"] is not None]
        summ["dist"]["strata"][key] = dict(
            pooled_ba=round(float(balanced_accuracy_score(rows[m, 1], rows[m, 2])), 4), n_pooled=int(m.sum()),
            subject_mean=boot_mean_ci(v) if v else None, n_subjects=len(v),
            share=round(float(m.mean()), 4))
    for g in (12, 24):
        sel = [r for r in res if r[f"guarded{g}"]["ba"] is not None]
        summ[f"guarded{g}"] = dict(
            guarded=boot_mean_ci([r[f"guarded{g}"]["ba"] for r in sel]),
            unguarded_same=boot_mean_ci([r[f"guarded{g}"]["unguarded_same_trials"] for r in sel]),
            paired=paired_diff([r[f"guarded{g}"]["ba"] for r in sel],
                               [r[f"guarded{g}"]["unguarded_same_trials"] for r in sel]),
            n_subjects=len(sel), n_blocks_total=int(sum(r[f"guarded{g}"]["n_blocks"] for r in sel)),
            n_blocks_skipped=int(sum(r[f"guarded{g}"]["n_blocks_skipped"] for r in sel)))
    for r in res:
        del r["dist"]["_rows"]
    merge_block("xfer", dict(subjects=res, summary=summ))


# ---------------------------------------------------------------- envelope coupling
def corr_trials(a: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Row-wise Pearson r between a (n, C, T) signal and an (n, T) envelope -> (n, C)."""
    n, C, T_ = a.shape
    aa = a.reshape(n * C, T_)
    ee = np.repeat(e, C, axis=0)
    aa = aa - aa.mean(-1, keepdims=True)
    ee = ee - ee.mean(-1, keepdims=True)
    return ((aa * ee).sum(-1) / np.sqrt((aa * aa).sum(-1) * (ee * ee).sum(-1) + 1e-18)).reshape(n, C)


def env_subject(s: str) -> dict:
    fs = Pv.FS
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    X, rows = X_all[mw].astype(np.float64), rows_all[mw]
    n = len(rows)
    aud, stim_a, eeg_row = TS.load_audio_trials(s)
    order = {int(r): i for i, r in enumerate(rows + 1)}
    wi = np.where(stim_a >= 6)[0]
    pos = np.array([order[int(eeg_row[t])] for t in wi])
    assert len(pos) == n and len(np.unique(pos)) == n
    rms = np.empty((n, Pv.T))
    rms[pos] = np.array([resample_poly(TS.audio_env_100hz(aud[t]), 32, 25) for t in wi])
    envs = {"rms": rms, "logrms": np.log10(np.clip(rms, 0, None) + 1e-5)}
    segs = load_segments(s)
    sos8 = butter(4, 8, "lowpass", fs=fs, output="sos")
    lp8 = lambda x: sosfiltfilt(sos8, x, axis=-1)  # noqa: E731
    envs["boxcar"] = lp8(np.array([voiced_mask_128(segs[int(r)]) for r in rows + 1], dtype=float))
    M = {"volt": lp8(X), "volt_car": lp8(X - X.mean(1, keepdims=True)),
         "hilb_broad": lp8(np.abs(hilbert(X, axis=-1)))}
    for name, lo, hi in (("delta", 2, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30)):
        sos = butter(4, [lo, hi], "bandpass", fs=fs, output="sos")
        M[f"hilb_{name}"] = lp8(np.abs(hilbert(sosfiltfilt(sos, X, axis=-1), axis=-1)))
    M["pow"] = lp8(np.log10(Pv.band_envelope(X) + 1e-20)).reshape(n, 30, Pv.T)     # flat = ch * 5 + band
    pairs = [("volt", "rms"), ("volt", "logrms"), ("volt", "boxcar"), ("volt_car", "rms"), ("volt_car", "logrms"),
             ("hilb_broad", "rms"), ("hilb_broad", "logrms"), ("hilb_delta", "logrms"), ("hilb_theta", "logrms"),
             ("hilb_alpha", "logrms"), ("hilb_beta", "logrms"), ("pow", "logrms")]
    sl = slice(int(0.5 * fs), Pv.T)
    rng = np.random.default_rng(SEED)
    out = {"subject": s, "n": n, "r": {}}
    for mname, ename in pairs:
        sig, e = M[mname][:, :, sl], envs[ename][:, sl]
        r_obs = corr_trials(sig, e)
        r_mis = np.empty_like(r_obs)
        r_sh = np.empty_like(r_obs)
        for i in range(n):
            j = int(rng.choice([k for k in range(n) if k != i]))
            r_mis[i] = corr_trials(sig[i:i + 1], e[j:j + 1])[0]
            r_sh[i] = corr_trials(sig[i:i + 1], np.roll(e[i:i + 1], int(rng.integers(102, 411)), axis=-1))[0]
        med = lambda r: r.mean(0)  # noqa: E731  (median across trials, taken below)
        out["r"][f"{mname}|{ename}"] = dict(
            obs=np.median(r_obs, axis=0).round(4).tolist(), mis=np.median(r_mis, axis=0).round(4).tolist(),
            shift=np.median(r_sh, axis=0).round(4).tolist())
    # lag curves (-300..+300 ms, 10 ms steps): mean over trials, F3 and F4
    lags = np.arange(-300, 301, 10)
    out["lags_ms"] = lags.tolist()
    for mname, ename in (("volt", "rms"), ("volt_car", "rms"), ("hilb_broad", "logrms"), ("pow", "logrms")):
        curve = []
        for ms in lags:
            L = int(round(ms * fs / 1000))
            if L >= 0:
                a_, e_ = M[mname][:, :2, sl.start + L:], envs[ename][:, sl.start:sl.stop - L]
            else:
                a_, e_ = M[mname][:, :2, sl.start:sl.stop + L], envs[ename][:, sl.start - L:]
            curve.append(corr_trials(a_, e_).mean(0))
        out["lag"] = out.get("lag", {})
        out["lag"][f"{mname}|{ename}"] = np.array(curve).round(4).tolist()     # (n_lags, 2)
    return out


def run_env(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(env_subject)(s) for s in load_subjects(subjects))
    summ, tests = {}, []
    for key in res[0]["r"]:
        obs = np.array([r["r"][key]["obs"] for r in res])            # (15, C)
        mis = np.array([r["r"][key]["mis"] for r in res])
        sh = np.array([r["r"][key]["shift"] for r in res])
        C = obs.shape[1]
        names = CH if C == 6 else [f"{CH[c // 5]}:{Pv.BANDS[b][0]}" for c in range(6) for b in range(5)]
        rec = {}
        for ci, nm in enumerate(names):
            rec[nm] = dict(obs_median=round(float(np.median(obs[:, ci])), 4), mis_median=round(float(np.median(mis[:, ci])), 4),
                           shift_median=round(float(np.median(sh[:, ci])), 4))
            if ci in ([0, 5] if C == 30 else [0, 1]):                # F3, F4 (delta band for the power measure)
                for lbl, nullv in (("mis", mis), ("shift", sh)):
                    p = float(stats.wilcoxon(obs[:, ci], nullv[:, ci]).pvalue)
                    tests.append(dict(measure=key, channel=nm, null=lbl,
                                      diff=round(float((obs[:, ci] - nullv[:, ci]).mean()), 4), p=p))
        if C == 30:
            rec = {nm: rec[nm] for nm in names if nm.split(":")[1] in ("delta", "theta")}
        summ[key] = rec
    adj = holm([t["p"] for t in tests])
    fam = {}
    for t, q in zip(tests, adj):
        t["p_holm_within_measure"] = round(float(q), 5)
        t["p"] = round(t["p"], 5)
        fam.setdefault(t["measure"], []).append(t)
    summ["tests_F3F4_holm_within_measure"] = fam
    lags = np.array(res[0]["lags_ms"])
    summ["lag"] = {}
    for key in res[0]["lag"]:
        cur = np.array([r["lag"][key] for r in res])                # (15, n_lags, 2)
        mean = cur.mean(0)
        rng = np.random.default_rng(0)
        rec = {}
        for ci, ch in enumerate(("F3", "F4")):
            pk = int(np.argmax(np.abs(mean[:, ci])))
            bs = [int(np.argmax(np.abs(cur[rng.integers(0, len(res)), :, ci]))) for _ in range(2000)]
            indiv = [int(np.argmax(np.abs(c[:, ci]))) for c in cur]
            rec[ch] = dict(r_at_zero=round(float(mean[lags == 0, ci][0]), 4),
                           peak_lag_ms=float(lags[pk]), peak_r=round(float(mean[pk, ci]), 4),
                           peak_lag_boot_ci=[float(lags[min(bs)]), float(lags[max(bs)])],
                           n_subjects_peak_at_boundary=int(sum(abs(lags[i]) >= 290 for i in indiv)),
                           mean_curve=mean[:, ci].round(4).tolist())
        summ["lag"][key] = rec
    merge_block("env", dict(subjects=[{k: v for k, v in r.items() if k != "lag"} for r in res], summary=summ))


# ---------------------------------------------------------------- 5,000-permutation inference
def perm_subject_p1(s: str) -> dict:
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    X, y, rows = X_all[mw], stim_all[mw] - 6, rows_all[mw]
    F = Pv.welch_feats(X, "log")
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    pre = pre_scaled_splits(F, splits)

    def ba_of(yy):
        yy = y if yy is None else yy
        pred = np.full(len(y), -1)
        for Ztr, Zte, tr, te in pre:
            pred[te] = lr_fit_predict(Ztr, yy[tr], Zte)
        return float(balanced_accuracy_score(y, pred))

    blk = _perm_block(ba_of, lambda rng: block_perm_labels(y, rng),
                      lambda yp: all(len(np.unique(yp[tr])) == 6 for _, _, tr, _ in pre), [SEED, 7, int(s[1:])])
    return dict(subject=s, **blk)


def _perm_block(score, permute, keep, seed):
    """score(labels) for the observed labels and for N_PERM_MAIN permuted label vectors
    (permuations failing `keep` are skipped)."""
    obs = score(None)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(N_PERM_MAIN):
        yp = permute(rng)
        if keep is not None and not keep(yp):
            continue
        null.append(score(yp))
    return dict(obs=round(float(obs), 4), null=np.array(null))


def perm_subject_xfer(s: str) -> dict:
    """Label-shuffled retraining of three transfer pipelines (the shuffle used in the main study)."""
    import revision_analyses as RA
    Xo_all, stim_all, _, _ = TS.load_overt(s)
    mw = stim_all >= 6
    Xo, yo = Xo_all[mw], stim_all[mw] - 6
    d = np.load(Pv.CACHE / f"{s}.npz")
    mi = (d["blink"] == 0) & (d["stim"] >= 6)
    o = np.argsort(d["row"][mi], kind="stable")
    Xi, yi = d["X128"][mi][o], d["stim"][mi][o].astype(int) - 6
    feats = {"logbp_raw": (Pv.welch_feats(Xo, "log"), Pv.welch_feats(Xi, "log")),
             "ts_ea": Pv.tangent_features(RA.lw_covs(RA.euclidean_align(Xo)), RA.lw_covs(RA.euclidean_align(Xi))),
             "fbts_ea": RA.fb_ts_feats(Xo, Xi, apply_ea=True)}
    out = {"subject": s}
    for k, (name, (Ftr, Fte)) in enumerate(feats.items()):
        sc = StandardScaler().fit(Ftr)
        Ztr, Zte = sc.transform(Ftr), sc.transform(Fte)
        blk = _perm_block(lambda yy: float(balanced_accuracy_score(yi, lr_fit_predict(Ztr, yo if yy is None else yy, Zte))),
                          lambda rng: rng.permutation(yo), None, [SEED, 11 + k, int(s[1:])])
        out[name] = blk
    return out


def perm_subject_pairs(s: str) -> dict:
    """Word-pair separability (EEG vs timing) exactly as in the main study, plus pair-level values."""
    import revision_analyses as RA
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    X, y, rows = X_all[mw], stim_all[mw] - 6, rows_all[mw]
    logbp = Pv.welch_feats(X, "log")
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    assert np.array_equal(rows + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    T = aud["frozen27"]
    col = np.nanmean(np.where(aud["clean"][:, None], T, np.nan), axis=0)    # as in the main study
    T = np.where(np.isnan(T), col[None, :], T)
    fe, ft = [], []
    for a in range(6):
        for b in range(a + 1, 6):
            m = (y == a) | (y == b)
            if min((y[m] == a).sum(), (y[m] == b).sum()) < 5:
                continue
            sp = Pv.time_blocked_splits(rows[m], K_MAIN, G_MAIN)
            ya = (y[m] == b).astype(int)
            fe.append(float(balanced_accuracy_score(ya, TS.cv_pred_clf("lr", logbp[m], ya, sp))))
            ft.append(float(balanced_accuracy_score(ya, TS.cv_pred_clf("lr", T[m], ya, sp))))
    fe, ft = np.array(fe), np.array(ft)
    rho = float(stats.spearmanr(fe, ft).statistic) if len(fe) >= 10 else float("nan")
    return dict(subject=s, n_pairs=int(len(fe)), rho=rho, eeg=fe.tolist(), timing=ft.tolist())


def run_perm(subjects=None):
    t0 = time.time()
    p1 = Parallel(n_jobs=N_JOBS)(delayed(perm_subject_p1)(s) for s in load_subjects(subjects))
    xfer = Parallel(n_jobs=N_JOBS)(delayed(perm_subject_xfer)(s) for s in load_subjects(subjects))
    pairs = Parallel(n_jobs=N_JOBS)(delayed(perm_subject_pairs)(s) for s in load_subjects(subjects))
    summ = {"n_perm": N_PERM_MAIN}

    # primary endpoint: per-subject and group (mean across subjects at matched permutation index)
    obs = np.array([r["obs"] for r in p1])
    nulls = [r["null"] for r in p1]
    m = min(len(x) for x in nulls)
    gnull = np.mean([x[:m] for x in nulls], axis=0)
    summ["p1"] = dict(obs_mean=boot_mean_ci(obs), group_p=round(float((1 + (gnull >= obs.mean()).sum()) / (1 + len(gnull))), 5),
                      group_null_mean=round(float(gnull.mean()), 4),
                      group_null_q=[round(float(x), 4) for x in np.percentile(gnull, [50, 95, 99])],
                      subject_p=[round(float((1 + (x >= o).sum()) / (1 + len(x))), 5) for x, o in zip(nulls, obs)],
                      n_subject_sig=int(sum(((1 + (x >= o).sum()) / (1 + len(x))) < 0.05 for x, o in zip(nulls, obs))))

    # transfer pipelines
    summ["xfer"] = {}
    for name in ("logbp_raw", "ts_ea", "fbts_ea"):
        obs = np.array([r[name]["obs"] for r in xfer])
        nulls = [r[name]["null"] for r in xfer]
        m = min(len(x) for x in nulls)
        gnull = np.mean([x[:m] for x in nulls], axis=0)
        ps = [round(float((1 + (x >= o).sum()) / (1 + len(x))), 5) for x, o in zip(nulls, obs)]
        summ["xfer"][name] = dict(obs=boot_mean_ci(obs), subject_p=ps, n_subject_sig=int(sum(p < 0.05 for p in ps)),
                                  group_shuffle_mean=round(float(gnull.mean()), 4),
                                  group_null_q=[round(float(x), 4) for x in np.percentile(gnull, [50, 95, 99])],
                                  null_sd_mean=round(float(np.mean([x.std() for x in nulls])), 4))
    # word-pair correlation: mean within-subject Spearman rho with within-subject permutation null
    rhos = np.array([r["rho"] for r in pairs])
    rng = np.random.default_rng(SEED)
    obs_stat = float(np.nanmean(rhos))
    null_stat = []
    for _ in range(N_PERM_MAIN):
        null_stat.append(np.mean([stats.spearmanr(r["eeg"], rng.permutation(r["timing"])).statistic for r in pairs]))
    null_stat = np.array(null_stat)
    summ["pairs"] = dict(rho_mean=round(float(obs_stat), 4), n_pairs_total=int(sum(r["n_pairs"] for r in pairs)),
                         n_rho_positive=int((rhos > 0).sum()),
                         p_greater=round(float((1 + (null_stat >= obs_stat).sum()) / (1 + len(null_stat))), 5),
                         null_q=[round(float(x), 4) for x in np.percentile(null_stat, [50, 95])],
                         wilcoxon_greater_p=round(float(stats.wilcoxon(rhos, alternative="greater").pvalue), 5))
    slim = lambda blk: [{k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "null"})
                         for k, v in r.items() if k != "null"} for r in blk]  # noqa: E731
    summ["runtime_s"] = round(time.time() - t0, 1)
    merge_block("perm", dict(subjects=dict(p1=slim(p1), xfer=slim(xfer), pairs=pairs), summary=summ))


# ---------------------------------------------------------------- fold structure
def fold_subject(s: str) -> dict:
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    y, rows = stim_all[mw] - 6, rows_all[mw]
    splits = Pv.time_blocked_splits(rows, K_MAIN, G_MAIN)
    TS.assert_splits_mc(splits, rows, y, G_MAIN)
    folds = []
    for tr, te in splits:
        folds.append(dict(test_rows=[int(rows[te].min()), int(rows[te].max())], n_test=int(len(te)),
                          n_train=int(len(tr)), guard_excluded=int(len(rows) - len(te) - len(tr)),
                          class_counts_train=np.bincount(y[tr], minlength=6).tolist(),
                          class_counts_test=np.bincount(y[te], minlength=6).tolist()))
    return dict(subject=s, n=int(len(y)), folds=folds)


def run_fold(subjects=None):
    res = Parallel(n_jobs=N_JOBS)(delayed(fold_subject)(s) for s in load_subjects(subjects))
    tr = np.array([[f["n_train"] for f in r["folds"]] for r in res])
    te = np.array([[f["n_test"] for f in r["folds"]] for r in res])
    gx = np.array([[f["guard_excluded"] for f in r["folds"]] for r in res])
    mc = np.array([[min(f["class_counts_train"]) for f in r["folds"]] for r in res])
    mx = np.array([[max(f["class_counts_train"]) for f in r["folds"]] for r in res])
    summ = dict(n_per_subject=[int(r["n"]) for r in res], n_train=dict(mean=round(float(tr.mean()), 1), min=int(tr.min()), max=int(tr.max())),
                n_test=dict(mean=round(float(te.mean()), 1), min=int(te.min()), max=int(te.max())),
                guard_excluded=dict(mean=round(float(gx.mean()), 1), min=int(gx.min()), max=int(gx.max())),
                min_class_in_train=dict(median=float(np.median(mc)), min=int(mc.min()), max=int(mc.max())),
                max_class_in_train=dict(median=float(np.median(mx)), min=int(mx.min()), max=int(mx.max())))
    merge_block("fold", dict(subjects=res, summary=summ))


# ---------------------------------------------------------------- inference bundle
def run_stat():
    r2 = json.loads(RJSON.read_text(encoding="utf-8"))
    t1 = json.loads((OUT / "t1.json").read_text(encoding="utf-8"))
    t7 = json.loads((OUT / "t7.json").read_text(encoding="utf-8"))
    r1 = json.loads((OUT / "revision_r1.json").read_text(encoding="utf-8"))
    out = {}
    p1v = np.array([r["P1"]["ba"] for r in t1])
    out["primary"] = dict(overt_eeg=vs_chance(p1v))
    if "perm" in r2:
        out["primary"]["group_perm_p_5000"] = r2["perm"]["summary"]["p1"]["group_p"]
    # primary endpoints Holm (overt decoding, envelope tracking, word-pair correlation)
    env_obs = np.array([r["r_median"]["F3"] for r in json.loads((OUT / "t3.json").read_text(encoding="utf-8"))])
    env_mis = np.array([r["r_mis_median"]["F3"] for r in json.loads((OUT / "t3.json").read_text(encoding="utf-8"))])
    p_env = float(stats.wilcoxon(env_obs, env_mis, alternative="greater").pvalue)
    p_pair = r2["perm"]["summary"]["pairs"]["p_greater"] if "perm" in r2 else 0.165
    p3 = [out["primary"].get("group_perm_p_5000", 0.0054), p_env, p_pair]
    out["primary_endpoints_holm"] = dict(raw=[round(float(x), 5) for x in p3], holm=[round(float(x), 5) for x in holm(p3)])
    # eight residualization specifications
    t4 = r1["t4_nonlin"]
    keys = [k for k in t4["summary"] if k not in ("p1", "fusion_pure21")]
    arrs = {k: np.array([r[k] for r in t4["subjects"]]) for k in keys}
    base = np.array([r["p1"] for r in t4["subjects"]])
    q_chance, q_delta = holm([vs_chance(v)["p_t"] for k, v in arrs.items()]), holm([paired_diff(v, base)["p_t"] for k, v in arrs.items()])
    out["residualization"] = {k: dict(**vs_chance(v), vs_baseline=paired_diff(v, base)) for k, v in arrs.items()}
    for k, qc, qd in zip(arrs, q_chance, q_delta):
        out["residualization"][k]["p_t_holm8_vs_chance"] = round(float(qc), 5)
        out["residualization"][k]["p_t_holm8_vs_baseline"] = round(float(qd), 5)
    # transfer pipelines
    out["transfer"] = {}
    for k in ("logbp_raw", "logbp_talign", "ts_raw", "ts_ea", "fbts_ea", "eegnet_ea"):
        v = np.array([r[k]["transfer"] for r in r1["t7_multi"]["subjects"]])
        out["transfer"][k] = vs_chance(v)
    out["transfer_eegnet_3seed_sd"] = None
    # matched comparison (Experiment A)
    if "match" in r2:
        ms = r2["match"]["summary"]
        out["matched"] = {k: ms[k] for k in ("timing_minus_eeg", "fused_minus_timing", "fused_minus_eeg",
                                             "eeg_all_minus_eeg_clean", "weighted_ba_all_trials")}
        out["matched"]["eeg_vs_chance"] = vs_chance([r["eeg"] for r in r2["match"]["subjects"]])
        out["matched"]["timing_vs_chance"] = vs_chance([r["timing"] for r in r2["match"]["subjects"]])
    if "xfer" in r2:
        xs = r2["xfer"]["summary"]
        out["xfer"] = {cell: {fl: vs_chance([r["cells"][cell]["ba"] for r in r2["xfer"]["subjects"]
                                             if (fl == "all_valid" or r["elig"][fl]) and r["cells"][cell].get("ba") is not None])
                              for fl in xs["cells"][cell]} for cell in xs["cells"]}
    merge_block("stat", out)


# ---------------------------------------------------------------- report
def run_report():
    r2 = json.loads(RJSON.read_text(encoding="utf-8"))
    L = [f"# R2 补充分析汇总（生成于 {time.strftime('%Y-%m-%d %H:%M')}；全部数字来自 revision_r2.json）", ""]
    for block, data in r2.items():
        if block == "meta":
            continue
        L += [f"## {block}", "", "```json", json.dumps(data.get("summary", data), ensure_ascii=False, indent=1)[:12000], "```", ""]
    (OUT / "R2_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"report -> {OUT / 'R2_REPORT.md'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    t0 = time.time()
    if cmd == "cue":
        run_cue(arg)
    elif cmd == "seg":
        run_seg(arg)
    elif cmd == "match":
        run_match(arg)
    elif cmd == "resid":
        run_resid(arg)
    elif cmd == "xfer":
        run_xfer(arg)
    elif cmd == "env":
        run_env(arg)
    elif cmd == "perm":
        run_perm(arg)
    elif cmd == "fold":
        run_fold(arg)
    elif cmd == "stat":
        run_stat()
    elif cmd == "report":
        run_report()
    else:
        raise SystemExit(f"unknown command {cmd}")
    print(f"[{cmd}] {time.time() - t0:.1f} s")
