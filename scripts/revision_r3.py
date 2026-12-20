# -*- coding: utf-8 -*-
"""Corrected statistical inference for the manuscript. Nothing earlier is modified.

All results go to results/timing_study/revision_r3.json.

  perm        Primary endpoint: labels permuted inside the five temporal blocks, which keeps every class
              count (the earlier run-label permutation did not); 5,000 permutations at subject and group
              level, the 95% threshold of each subject's own null, and a circular-shift null as a
              sensitivity analysis.
  t1null      The same for the secondary decoding configurations and the ICA variant.
  t2null      The same for the acoustic timing features (frozen 27, pure 21, loudness 2, both 23, one
              duration, XGBoost, and the -1/+1 dB detector variants).
  injnull     The same for the class-specific injections.
  t6null      The same for the imagined-trial control (command word vs vowel).
  matchnull   Matched-sample comparison of EEG and timing features with a paired within-block permutation.
  xfernull    Label-shuffle nulls of the transfer pipelines (transfer, and within-overt CV where missing).
  eegnetnull  Label-shuffle null of the EEGNet transfer (R3_NNET shuffles, three seeds each).
  residcf     Eight residualization specifications with cross-fitted residuals and a guarded inner CV,
              band-resolved, voicing-only and envelope-PCA variants; within-block nulls.
  onsetrel    Decoding in windows aligned to each trial's first speech-level onset, clean trials only.
  envelope    Post hoc: decoding of the temporal features along the detector threshold, with a detector
              referred to the trial's own peak (invariant to gain and loudness) and with the independent
              5 ms detector; loudness separated by cross-fitted residualization; EEG residualized on the
              peak-relative features (four residualizers, band-resolved).
  robust      Temporal features after a -6 dB gain change and after white noise at -6/-3/0 dB re the floor
              power, for the floor-referenced and the peak-referenced detector.
  lagci       Bootstrap confidence interval of the group peak lag (subjects resampled, curves averaged).
  recover     What the residual test can show: its reading on the real design with simulated EEG features
              that carry a class signal of known strength, and the out-of-sample R² of the residualizers
              on the real EEG features.
  stat        Collation.  report  writes R3_REPORT.md.

    python scripts/revision_r3.py <block>|all [S01,S02]
    R3_NPERM, R3_NSEC, R3_NNET override the permutation counts (smoke tests only).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import pilot_word_vs_vowel as Pv  # noqa: E402
import timing_study as TS  # noqa: E402
import revision_analyses as RA  # noqa: E402
import revision_r2 as R2  # noqa: E402
import method_battery as MB  # noqa: E402

OUT = REPO / "results" / "timing_study"
RJSON = OUT / os.environ.get("R3_OUT", "revision_r3.json")     # R3_OUT: smoke-test file
N_PERM = int(os.environ.get("R3_NPERM", "5000"))
N_SEC = int(os.environ.get("R3_NSEC", "500"))
N_NNET = int(os.environ.get("R3_NNET", "50"))
N_JOBS = int(os.environ.get("R3_NJOBS", "8"))
K, G, SEED, CHANCE = R2.K_MAIN, R2.G_MAIN, R2.SEED, R2.CHANCE
BASE16 = [f"on_{k}" for k in range(1, 5)] + [f"off_{k}" for k in range(1, 5)] + \
         [f"dur_{k}" for k in range(1, 5)] + [f"nseg_{k}" for k in range(1, 5)]
METHODS = ("ridge_fixed10", "ridge_nested", "krr_rbf_nested", "rf_nonlin")
MIN_INNER_TRAIN = 10          # training rows required in every inner fold (the PCA covariates need 10)
INNER_GRID = ((4, 12), (3, 12), (2, 12), (4, 8), (3, 8), (2, 8), (4, 6), (3, 6), (2, 6))


# ---------------------------------------------------------------- generic helpers
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None       # NaN is not valid JSON
    return o


def load_json() -> dict:
    return json.loads(RJSON.read_text(encoding="utf-8")) if RJSON.exists() else {}


def load_json_old(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def merge(block: str, data: dict) -> None:
    out = load_json()
    out.setdefault("meta", {}).update(
        date=time.strftime("%Y-%m-%d"), protocol=f"K={K}, g={G}, seed={SEED}",
        note="Corrected inference: within-block permutations that keep class counts, permutation-null "
             "thresholds for balanced accuracy, cross-fitted residualization, onset-aligned windows, "
             "robustness of the timing features, lag confidence interval.")
    out[block] = clean(data)
    RJSON.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[{block}] merged into {RJSON.name}")


def blocks(rows: np.ndarray):
    """Blocked CV splits and the test-block index (0..K-1) of every trial."""
    splits = Pv.time_blocked_splits(rows, K, G)
    bid = np.full(len(rows), -1, int)
    for k, (_, te) in enumerate(splits):
        bid[te] = k
    assert (bid >= 0).all(), "test blocks do not cover every trial"
    return bid, splits


def wb_perm(y: np.ndarray, bid: np.ndarray, rng) -> np.ndarray:
    """Shuffle the labels inside each temporal block: every class count is kept in every block."""
    yp = y.copy()
    for b in np.unique(bid):
        idx = np.flatnonzero(bid == b)
        yp[idx] = rng.permutation(y[idx])
    return yp


def shift_perm(y: np.ndarray, rng) -> np.ndarray:
    """Circular shift of the label sequence to a run boundary at least G trials away: class counts and run
    lengths are kept. (An arbitrary shift would cut a run in two.)"""
    change = np.where(np.diff(y) != 0)[0] + 1
    ok = change[(change >= G) & (len(y) - change >= G)]
    s = int(rng.choice(ok)) if len(ok) else int(rng.integers(G, len(y) - G + 1))
    return np.roll(y, s)


def run_lengths(y: np.ndarray) -> list:
    ch = np.where(np.diff(y) != 0)[0] + 1
    return np.diff(np.r_[0, ch, len(y)]).tolist()


def pval(null, obs: float) -> float:
    null = np.asarray(null, float)
    return round(float((1 + (null >= obs).sum()) / (1 + len(null))), 5)


def one_null(obs: float, null) -> dict:
    null = np.asarray(null, float)
    thr = float(np.percentile(null, 95))
    return dict(ba=round(float(obs), 4), p=pval(null, obs), thr95=round(thr, 4), above=bool(obs >= thr),
                null_mean=round(float(null.mean()), 4), null_sd=round(float(null.std()), 4),
                null_q=[round(float(v), 4) for v in np.percentile(null, [2.5, 50, 97.5])], n_perm=int(len(null)))


def null_summary(obs, nulls) -> dict:
    obs, thr = np.asarray(obs, float), np.array([np.percentile(x, 95) for x in nulls])
    ps = np.array([(1 + (x >= o).sum()) / (1 + len(x)) for x, o in zip(nulls, obs)])
    g = np.mean([np.asarray(x, float)[: min(len(v) for v in nulls)] for x in nulls], axis=0)
    return dict(obs=R2.boot_mean_ci(obs), subject_p=ps.round(5).tolist(), n_sig=int((ps < 0.05).sum()),
                n_above=int((obs >= thr).sum()), thr95=[round(float(t), 4) for t in thr],
                thr95_median=round(float(np.median(thr)), 4),
                null_mean=round(float(np.mean([np.mean(x) for x in nulls])), 4),
                null_sd_median=round(float(np.median([np.std(x) for x in nulls])), 4),
                group_p=round(float((1 + (g >= obs.mean()).sum()) / (1 + len(g))), 5),
                group_null_q=[round(float(v), 4) for v in np.percentile(g, [50, 95, 99])])


def group_entry(entries, ref=None) -> dict:
    """Group summary of per-subject decoding entries that carry their own permutation null."""
    obs = np.array([e["ba"] for e in entries])
    thr = np.array([e["thr95"] for e in entries])
    ps = np.array([e["p"] for e in entries])
    e = dict(ba=R2.boot_mean_ci(obs), vs_chance=R2.vs_chance(obs),
             n_above=int((obs >= thr).sum()), n_sig=int((ps < 0.05).sum()), p_subject=ps.round(4).tolist(),
             thr95_median=round(float(np.median(thr)), 4),
             null_mean=round(float(np.mean([v["null_mean"] for v in entries])), 4),
             null_sd_median=round(float(np.median([v["null_sd"] for v in entries])), 4))
    if ref is not None:
        e["vs_ref"] = R2.paired_diff(obs, ref)
    return e


def load_overt(s: str):
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    return X_all[mw], stim_all[mw] - 6, rows_all[mw]


def raw_folds(F, splits):
    return [dict(tr=tr, te=te, Rtr=F[tr], Rte=F[te]) for tr, te in splits]


def folds_decoder(folds):
    """Pre-standardized (residual) features per fold. Residuals never depend on labels, so the same
    folds serve the observed labels and every permuted label vector."""
    pre = []
    for f in folds:
        A, B = np.asarray(f["Rtr"], float), np.asarray(f["Rte"], float)
        col = np.nanmean(A, axis=0)
        A = np.where(np.isnan(A), col[None, :], A)
        sc = StandardScaler().fit(A)
        pre.append((sc.transform(A), sc.transform(np.where(np.isnan(B), col[None, :], B)), f["tr"], f["te"]))

    def ba_of(yy):
        pred = np.full(len(yy), -1)
        for Ztr, Zte, tr, te in pre:
            pred[te] = R2.lr_fit_predict(Ztr, yy[tr], Zte)
        return float(balanced_accuracy_score(yy, pred))
    return ba_of


def pre_decoder(F, splits):
    return folds_decoder(raw_folds(np.asarray(F, float), splits))


def subj_arg(arg):
    return arg.split(",") if arg else list(TS.SUBJECTS)


# ---------------------------------------------------------------- perm: primary endpoint
def perm_subject(s: str) -> dict:
    X, y, rows = load_overt(s)
    bid, splits = blocks(rows)
    ba_of = pre_decoder(Pv.welch_feats(X, "log"), splits)
    obs = ba_of(y)
    cnt = np.bincount(y, minlength=6)
    rng0 = np.random.default_rng([SEED, 10, int(s[1:])])
    dev = max(int(np.abs(np.bincount(R2.block_perm_labels(y, rng0), minlength=6) - cnt).sum()) for _ in range(1000))
    out = dict(subject=s, obs=round(obs, 4), n=int(len(y)), counts=cnt.tolist(), run_lengths=run_lengths(y),
               run_label_count_change_max=dev)
    for name, code in (("wb", 11), ("shift", 12)):
        rng = np.random.default_rng([SEED, code, int(s[1:])])
        null = np.array([ba_of(wb_perm(y, bid, rng) if name == "wb" else shift_perm(y, rng)) for _ in range(N_PERM)])
        out[name] = null.round(4).tolist()
    return out


def run_perm(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(perm_subject)(s) for s in subj_arg(subjects))
    obs = np.array([r["obs"] for r in res])
    old = load_json_old("revision_r2.json")["perm"]["summary"]["p1"]
    t1 = {r["subject"]: r for r in load_json_old("t1.json")}
    summ = dict(subjects=[r["subject"] for r in res], n_perm=N_PERM)
    for name in ("wb", "shift"):
        summ[name] = null_summary(obs, [np.array(r[name]) for r in res])
    summ["old_run_label_permutation"] = dict(group_p=old["group_p"], n_subject_sig=old["n_subject_sig"],
                                             subject_p=old["subject_p"], group_null_mean=old["group_null_mean"])
    summ["old_binomial"] = dict(n_above=int(sum(bool(t1[r["subject"]]["P1"]["above_binom"]) for r in res)),
                                thr=[round(t1[r["subject"]]["binom_thr"], 4) for r in res])
    summ["count_check"] = dict(
        note="largest number of trials whose class count changes under the old run-label permutation "
             "(1,000 draws); the within-block permutation changes none",
        run_label_max_over_subjects=int(max(r["run_label_count_change_max"] for r in res)), within_block=0,
        first_subject=dict(subject=res[0]["subject"], counts=res[0]["counts"], run_lengths=res[0]["run_lengths"]))
    merge("perm", dict(subjects=res, summary=summ))
    print(f"[perm] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- t1null
def t1null_subject(s: str) -> dict:
    X, y, rows = load_overt(s)
    splits = Pv.time_blocked_splits(rows, K, G)
    TS.assert_splits_mc(splits, rows, y, G)
    bid, _ = blocks(rows)
    fr, ps = welch(X.astype(np.float64), fs=Pv.FS, nperseg=256, axis=-1)
    bp = np.stack([ps[..., (fr >= lo) & (fr < hi)].sum(-1) for _, lo, hi in Pv.BANDS], -1)
    E = Pv.band_envelope(X)
    Xica, _ = MB.ica_clean(X)
    F_ica = Pv.welch_feats(Xica, "log")
    F = {"logbp": np.log10(bp + 1e-12).reshape(len(X), -1),
         "logbp_car": Pv.welch_feats(X - X.mean(1, keepdims=True), "log"),
         "precue": Pv.env_feats(E, [(0.45, 0.75)], "log"),
         "during": Pv.env_feats(E, [(0.9, 4.0)], "log"),
         "tf120": MB.tf_feats(X), "dwt30": MB.dwt_feats(X)}
    out = {"subject": s}
    for ci, (cfg, feat, clf, proto, kw) in enumerate(TS.CONFIGS):
        if cfg == "P1":
            continue
        sp = [(tr, te) for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(rows, y)] \
            if proto == "random" else splits
        Fsel = None if feat == "erp" else (TS.feat_select(F[feat], **kw) if feat.startswith("logbp") else F[feat])

        def score(yy, feat=feat, clf=clf, Fsel=Fsel, sp=sp):
            if feat == "erp":
                pred = np.full(len(y), -1)
                for tr, te in sp:
                    Ea = TS.erp_feats_mc(X, tr, yy[tr])
                    pred[te] = Pv.fit_predict(Ea[tr], yy[tr], Ea[te])
                return float(balanced_accuracy_score(yy, pred))
            return float(balanced_accuracy_score(yy, TS.cv_pred_clf(clf, Fsel, yy, sp)))

        ba = score(y)
        n = N_SEC if clf == "lr" else max(50, N_SEC // 2)
        rng = np.random.default_rng([SEED, 20, ci, int(s[1:])])
        null = []
        while len(null) < n:
            try:
                null.append(score(rng.permutation(y) if proto == "random" else wb_perm(y, bid, rng)))
            except AssertionError:       # a training fold lost a class (random protocol only)
                continue
        out[cfg] = one_null(ba, null)
    ba = float(balanced_accuracy_score(y, TS.cv_pred_clf("lr", F_ica, y, splits)))
    f_ica = pre_decoder(F_ica, splits)
    assert abs(f_ica(y) - ba) < 1e-9
    rng = np.random.default_rng([SEED, 20, 99, int(s[1:])])
    out["ica"] = one_null(ba, [f_ica(wb_perm(y, bid, rng)) for _ in range(N_SEC)])
    return out


def run_t1null(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(t1null_subject)(s) for s in subj_arg(subjects))
    old = {r["subject"]: r for r in load_json_old("t1.json")}
    summ = {"subjects": [r["subject"] for r in res]}
    for cfg in [c[0] for c in TS.CONFIGS if c[0] != "P1"] + ["ica"]:
        o = [old[r["subject"]].get(cfg, {}) for r in res]
        e = group_entry([r[cfg] for r in res])
        e["old_above_binom"] = int(sum(bool(x.get("above_binom")) for x in o))
        e["old_perm_p"] = [x.get("perm_p") for x in o]
        summ[cfg] = e
    merge("t1null", dict(subjects=res, summary=summ))
    print(f"[t1null] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- t2null
def t2null_subject(s: str) -> dict:
    out = {"subject": s}
    parts = (("main", OUT / "annotations.csv", None, ("frozen27", "pure21", "loud2", "both23", "dur1")),
             ("minus1", OUT / "annotations_sensitivity.csv", "minus1", ("pure21",)),
             ("plus1", OUT / "annotations_sensitivity.csv", "plus1", ("pure21",)))
    for pi, (part, path, variant, keys) in enumerate(parts):
        d = RA.load_clean_audio_features(path, variant)[s]
        m = d["clean"]
        rows, y = d["rows"][m], d["y"][m]
        sp = Pv.time_blocked_splits(rows, K, G)
        TS.assert_splits_mc(sp, rows, y, G)
        bid, _ = blocks(rows)
        rec = {"n": int(m.sum())}
        for ki, k in enumerate(keys):
            f = pre_decoder(d[k][m], sp)
            rng = np.random.default_rng([SEED, 30, pi, ki, int(s[1:])])
            rec[k] = one_null(f(y), [f(wb_perm(y, bid, rng)) for _ in range(N_SEC)])
        if part == "main":
            Fe = d["frozen27"][m]
            rng = np.random.default_rng([SEED, 31, int(s[1:])])
            rec["frozen27_xgb"] = one_null(
                float(balanced_accuracy_score(y, TS.cv_pred_clf("xgb", Fe, y, sp))),
                [balanced_accuracy_score(y, TS.cv_pred_clf("xgb", Fe, wb_perm(y, bid, rng), sp))
                 for _ in range(max(50, N_SEC // 2))])
        out[part] = rec
    return out


def run_t2null(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(t2null_subject)(s) for s in subj_arg(subjects))
    old2 = {r["subject"]: r for r in load_json_old("t2.json")["main"]}
    r1 = {r["subject"]: r for r in load_json_old("revision_r1.json")["t2_clean"]["subjects"]}
    summ = {"subjects": [r["subject"] for r in res], "n_clean_total": int(sum(r["main"]["n"] for r in res))}
    for k in ("frozen27", "pure21", "loud2", "both23", "dur1", "frozen27_xgb"):
        e = group_entry([r["main"][k] for r in res])
        k1 = {"frozen27_xgb": "frozen27"}.get(k, k)
        e["old_above_binom"] = int(sum(bool(r1[r["subject"]][f"{k1}_above"]) for r in res))
        summ[f"main|{k}"] = e
    summ["old_t2"] = dict(above_binom=int(sum(bool(old2[r["subject"]]["above_binom"]) for r in res)),
                          perm_p=[old2[r["subject"]]["perm_p"] for r in res])
    for part in ("minus1", "plus1"):
        summ[f"{part}|pure21"] = group_entry([r[part]["pure21"] for r in res])
    merge("t2null", dict(subjects=res, summary=summ))
    print(f"[t2null] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- injnull
def inj_subject(s: str) -> dict:
    X, y, rows = load_overt(s)
    splits = Pv.time_blocked_splits(rows, K, G)
    bid, _ = blocks(rows)
    out = {"subject": s}
    for A in TS.INJ_LEVELS:
        f = pre_decoder(Pv.welch_feats(MB.inject_class_specific(X, y, A), "log"), splits)
        rng = np.random.default_rng([SEED, 40, int(A * 10), int(s[1:])])
        out[f"A{A}"] = one_null(f(y), [f(wb_perm(y, bid, rng)) for _ in range(N_SEC)])
    return out


def run_injnull(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(inj_subject)(s) for s in subj_arg(subjects))
    old = {r["subject"]: r for r in load_json_old("t1.json")}
    summ = {"subjects": [r["subject"] for r in res]}
    for A in TS.INJ_LEVELS:
        k = f"A{A}"
        summ[k] = group_entry([r[k] for r in res])
        summ[k]["old_above_binom"] = int(sum(bool(old[r["subject"]]["inject"][k]["above_binom"]) for r in res))
    merge("injnull", dict(subjects=res, summary=summ))
    print(f"[injnull] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- t6null
def t6null_subject(s: str) -> dict:
    X, y, r = Pv.load_subject(s)                     # blink-free imagined trials, y = 1 command word
    splits = Pv.time_blocked_splits(r, K, G)
    Pv.check_splits(splits, r, y, G)
    bid, _ = blocks(r)
    E = Pv.band_envelope(X)
    out = {"subject": s, "n": int(len(y))}
    wins = (("whole", [(0.0, 4.0)]), ("onset", [(0.0, 0.45)]), ("precue", [(0.45, 0.85)]),
            ("cues", Pv.WIN["cues"]), ("eventfree", Pv.WIN["eventfree"]))
    for wi, (name, w) in enumerate(wins):
        f = pre_decoder(Pv.env_feats(E, w, "log"), splits)
        rng = np.random.default_rng([SEED, 50, wi, int(s[1:])])
        out[name] = one_null(f(y), [f(wb_perm(y, bid, rng)) for _ in range(2 * N_SEC)])
    return out


def run_t6null(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(t6null_subject)(s) for s in subj_arg(subjects))
    old = {r["subject"]: r for r in load_json_old("t6.json")}
    summ = {"subjects": [r["subject"] for r in res]}
    for name in ("whole", "onset", "precue", "cues", "eventfree"):
        summ[name] = group_entry([r[name] for r in res])
        summ[name]["old_above_binom"] = int(sum(r[name]["ba"] >= old[r["subject"]]["binom_thr"] for r in res))
        summ[name]["old_perm_sig"] = int(sum(old[r["subject"]].get(f"{name}_perm_p", 1.0) < 0.05 for r in res))
    merge("t6null", dict(subjects=res, summary=summ))
    print(f"[t6null] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- matchnull
def match_subject(s: str) -> dict:
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    X_all, stim_all, _, rows_all = TS.load_overt(s)
    mw = stim_all >= 6
    assert np.array_equal(rows_all[mw] + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    clean = aud["clean"]
    y, rows = aud["y"][clean], aud["rows"][clean]
    splits = Pv.time_blocked_splits(rows, K, G)
    TS.assert_splits_mc(splits, rows, y, G)
    bid, _ = blocks(rows)
    Fe = Pv.welch_feats(X_all[mw][clean], "log")
    f_e, f_t = pre_decoder(Fe, splits), pre_decoder(aud["pure21"][clean], splits)
    f_f = pre_decoder(np.hstack([Fe, aud["pure21"][clean]]), splits)
    e, t, fu = f_e(y), f_t(y), f_f(y)
    out = {"subject": s, "n_clean": int(clean.sum()), "eeg": round(e, 4), "timing": round(t, 4), "fused": round(fu, 4)}
    rng = np.random.default_rng([SEED, 60, int(s[1:])])
    ne, nt, nf = [], [], []
    for _ in range(4 * N_SEC):
        yp = wb_perm(y, bid, rng)
        ne.append(f_e(yp))
        nt.append(f_t(yp))
        nf.append(f_f(yp))
    ne, nt, nf = map(np.array, (ne, nt, nf))
    out.update(n_perm=int(len(ne)), p_perm_eeg=pval(ne, e), p_perm_timing=pval(nt, t), p_perm_fused=pval(nf, fu),
               p_perm_timing_minus_eeg=pval(nt - ne, t - e), p_perm_fused_minus_timing=pval(nf - nt, fu - t),
               p_perm_eeg_minus_fused=pval(ne - nf, e - fu),
               thr95_eeg=round(float(np.percentile(ne, 95)), 4), thr95_timing=round(float(np.percentile(nt, 95)), 4),
               thr95_fused=round(float(np.percentile(nf, 95)), 4),
               null_diff_mean=round(float((nt - ne).mean()), 4))
    out["above_eeg"] = bool(e >= out["thr95_eeg"])
    out["above_timing"] = bool(t >= out["thr95_timing"])
    return out


def run_matchnull(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(match_subject)(s) for s in subj_arg(subjects))
    e, t, f = (np.array([r[k] for r in res]) for k in ("eeg", "timing", "fused"))
    summ = dict(subjects=[r["subject"] for r in res], n_perm=int(res[0]["n_perm"]),
                eeg=R2.boot_mean_ci(e), timing=R2.boot_mean_ci(t), fused=R2.boot_mean_ci(f),
                timing_minus_eeg=R2.paired_diff(t, e), fused_minus_timing=R2.paired_diff(f, t),
                n_sig_eeg=int(sum(r["p_perm_eeg"] < 0.05 for r in res)),
                n_sig_timing=int(sum(r["p_perm_timing"] < 0.05 for r in res)),
                n_sig_fused=int(sum(r["p_perm_fused"] < 0.05 for r in res)),
                n_sig_timing_minus_eeg=int(sum(r["p_perm_timing_minus_eeg"] < 0.05 for r in res)),
                n_sig_fused_minus_timing=int(sum(r["p_perm_fused_minus_timing"] < 0.05 for r in res)),
                n_sig_eeg_minus_fused=int(sum(r["p_perm_eeg_minus_fused"] < 0.05 for r in res)),
                thr95_eeg_median=round(float(np.median([r["thr95_eeg"] for r in res])), 4),
                thr95_timing_median=round(float(np.median([r["thr95_timing"] for r in res])), 4))
    old = load_json_old("revision_r2.json")["match"]["summary"]
    summ["old_run_label"] = {k: old[k] for k in ("p_perm_timing_minus_eeg_sig", "p_perm_eeg_sig", "p_perm_timing_sig")}
    merge("matchnull", dict(subjects=res, summary=summ))
    print(f"[matchnull] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- xfernull
def xfer_subject(s: str) -> dict:
    Xo, yo, rowo = load_overt(s)
    d = np.load(Pv.CACHE / f"{s}.npz")
    mi = (d["blink"] == 0) & (d["stim"] >= 6)
    o = np.argsort(d["row"][mi], kind="stable")
    Xi, yi = d["X128"][mi][o], d["stim"][mi][o].astype(int) - 6
    splits_o = Pv.time_blocked_splits(rowo, K, G)
    bid, _ = blocks(rowo)
    out = {"subject": s, "n_train": int(len(yo)), "n_test": int(len(yi))}

    # (a) transfer of the two pipelines that only had a 200-shuffle null: unrestricted label shuffles,
    #     as for every transfer pipeline
    Fo, Fi = Pv.welch_feats(Xo, "log"), Pv.welch_feats(Xi, "log")
    Fo_z, Fi_z = StandardScaler().fit(Fo).transform(Fo), StandardScaler().fit(Fi).transform(Fi)
    Ftr_r, Fte_r = Pv.tangent_features(RA.lw_covs(Xo), RA.lw_covs(Xi))
    rng = np.random.default_rng([SEED, 70, int(s[1:])])
    ta, ts = [], []
    for _ in range(4 * N_SEC):
        yp = rng.permutation(yo)
        ta.append(float(balanced_accuracy_score(yi, R2.lr_fit_predict(Fo_z, yp, Fi_z))))
        ts.append(float(balanced_accuracy_score(yi, Pv.fit_predict(Ftr_r, yp, Fte_r))))
    out["transfer"] = {
        "logbp_talign": one_null(float(balanced_accuracy_score(yi, R2.lr_fit_predict(Fo_z, yo, Fi_z))), ta),
        "ts_raw": one_null(float(balanced_accuracy_score(yi, Pv.fit_predict(Ftr_r, yo, Fte_r))), ts)}

    # (b) within-overt CV: fold-wise features are label-free, so only the decoder is refitted per shuffle
    cov = [Pv.tangent_features(RA.lw_covs(RA.euclidean_align(Xo[tr])), RA.lw_covs(RA.euclidean_align(Xo[te])))
           for tr, te in splits_o]
    fb = [RA.fb_ts_feats(Xo[tr], Xo[te], apply_ea=True) for tr, te in splits_o]
    out["overt"] = {}
    for code, (name, ff) in enumerate((("ts_ea", cov), ("fbts_ea", fb))):
        f = folds_decoder([dict(tr=tr, te=te, Rtr=a, Rte=b) for (tr, te), (a, b) in zip(splits_o, ff)])
        rng = np.random.default_rng([SEED, 71, code, int(s[1:])])
        out["overt"][name] = one_null(f(yo), [f(wb_perm(yo, bid, rng)) for _ in range(N_SEC)])
    return out


def run_xfernull(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(xfer_subject)(s) for s in subj_arg(subjects))
    r1 = {r["subject"]: r for r in load_json_old("revision_r1.json")["t7_multi"]["subjects"]}
    summ = {"subjects": [r["subject"] for r in res], "n_transfer_shuffle": int(res[0]["transfer"]["ts_raw"]["n_perm"])}
    for part, keys in (("transfer", ("logbp_talign", "ts_raw")), ("overt", ("ts_ea", "fbts_ea"))):
        for k in keys:
            summ[f"{part}|{k}"] = group_entry([r[part][k] for r in res])
    summ["old"] = {k: dict(above_binom=int(sum(bool(r1[r["subject"]][k]["above_binom"]) for r in res)),
                           shuffle_p_200=[r1[r["subject"]][k].get("shuffle_p") for r in res])
                   for k in ("logbp_raw", "logbp_talign", "ts_raw", "ts_ea", "fbts_ea", "eegnet_ea")}
    merge("xfernull", dict(subjects=res, summary=summ))
    print(f"[xfernull] {time.time() - t0:.1f} s")


def eegnet_subject(s: str) -> dict:
    import torch
    torch.set_num_threads(1)
    Xo, yo, rowo = load_overt(s)
    d = np.load(Pv.CACHE / f"{s}.npz")
    mi = (d["blink"] == 0) & (d["stim"] >= 6)
    o = np.argsort(d["row"][mi], kind="stable")
    Xi, yi = d["X128"][mi][o], d["stim"][mi][o].astype(int) - 6
    Xo_ea, Xi_ea = RA.euclidean_align(Xo), RA.euclidean_align(Xi)

    def transfer(yy):
        return float(np.mean([balanced_accuracy_score(yi, RA.train_predict_eegnet(Xo_ea, yy, Xi_ea, seed=SEED + sd))
                              for sd in range(3)]))
    obs = transfer(yo)
    rng = np.random.default_rng([SEED, 80, int(s[1:])])
    null = [transfer(rng.permutation(yo)) for _ in range(N_NNET)]
    return {"subject": s, "n_test": int(len(yi)), "eegnet_ea": one_null(obs, null), "seeds": 3}


def run_eegnetnull(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(eegnet_subject)(s) for s in subj_arg(subjects))
    summ = dict(subjects=[r["subject"] for r in res], n_shuffle=int(res[0]["eegnet_ea"]["n_perm"]), seeds=3,
                min_attainable_p=round(1 / (1 + res[0]["eegnet_ea"]["n_perm"]), 4))
    summ.update(group_entry([r["eegnet_ea"] for r in res]))
    merge("eegnetnull", dict(subjects=res, summary=summ))
    print(f"[eegnetnull] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- residcf: cross-fitted residualization
def inner_splits(rows):
    """Inner temporally blocked CV of a training fold: the 12-row guard of the outer protocol and four
    blocks wherever every inner training subset keeps at least MIN_INNER_TRAIN rows; otherwise fewer
    blocks first and then a narrower guard (both recorded per fold)."""
    last = None
    for k, g in INNER_GRID:
        try:
            sp = Pv.time_blocked_splits(np.asarray(rows), k, g)
        except Exception:  # noqa: BLE001 - too few rows for k blocks
            continue
        if min(len(tr) for tr, _ in sp) >= MIN_INNER_TRAIN:
            return sp, k, g
        last = (sp, k, g)
    return last


def hp_candidates(method: str, n_cov: int) -> list:
    """Hyperparameter grid of a residualizer; a single None for the methods with none."""
    if method == "ridge_nested":
        return list(R2.ALPHAS)
    if method == "krr_rbf_nested":
        d_inv = 1.0 / max(n_cov, 1)
        return [(a, g) for a in (0.1, 1.0, 10.0, 100.0) for g in (d_inv * 0.25, d_inv, d_inv * 4.0)]
    return [None]                                     # ridge_fixed10, rf_nonlin


def make_pipe(method: str, hp=None):
    """Standardizer + regressor as one pipeline, so the scaler is refit on every set the model is fitted on."""
    if method == "ridge_fixed10":
        m = Ridge(alpha=10.0)
    elif method == "ridge_nested":
        m = Ridge(alpha=float(hp))
    elif method == "krr_rbf_nested":
        m = KernelRidge(alpha=float(hp[0]), kernel="rbf", gamma=float(hp[1]))
    elif method == "rf_nonlin":
        m = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=3, random_state=SEED, n_jobs=1)
    else:
        raise ValueError(method)
    return Pipeline([("sc", StandardScaler()), ("m", m)])


def select_hp(method: str, T, F, isp_sel):
    """Hyperparameters scored on the given selection splits only; the scaler is part of the pipeline and is
    refit on every selection split, so a row that is to be predicted never enters its own selection."""
    cands = hp_candidates(method, T.shape[1])
    if len(cands) == 1:
        return cands[0]
    if not isp_sel:                                   # too few rows for any second-level split
        return cands[-1]                              # the strongest regularization, deterministically
    best, best_mse = cands[0], np.inf
    for hp in cands:
        mse = float(np.mean([np.mean((F[b] - make_pipe(method, hp).fit(T[a], F[a]).predict(T[b])) ** 2)
                             for a, b in isp_sel]))
        if mse < best_mse:
            best, best_mse = hp, mse
    return best


def model_hp(method: str, hp) -> dict:
    """Selected hyperparameters of a residualizer, for the record."""
    if method == "krr_rbf_nested":
        return (round(float(hp[0]), 4), round(float(hp[1]), 6))
    if method == "ridge_nested":
        return round(float(hp), 4)
    if method == "ridge_fixed10":
        return 10.0
    return None


def fallback_splits(rows):
    """Contiguous four-fold split without a guard, for inner training sets too small for the blocked one."""
    parts = [p for p in np.array_split(np.arange(len(rows)), 4) if len(p)]
    out = []
    for i, te in enumerate(parts):
        tr = np.concatenate([p for j, p in enumerate(parts) if j != i])
        if len(tr) and len(te):
            out.append((tr, te))
    return out


def hp_counts(res, k) -> dict:
    """How often each hyperparameter setting was selected over all outer folds of all subjects."""
    c = {}
    for r in res:
        for h in (r[k].get("hp", []) if isinstance(r.get(k), dict) else []):
            c[str(h)] = c.get(str(h), 0) + 1
    return dict(sorted(c.items()))


def resid_features(F, T, rows, splits, method):
    """Cross-fitted residual features, in raw feature units (the decoders standardize internally).

    Training rows carry out-of-fold residuals from the inner blocked CV; test rows carry residuals from the
    model fitted on all training rows. Nothing that shapes the residual of a row sees that row: for an inner
    validation set iva, the scaler and the hyperparameters come from itr alone (the hyperparameters are
    selected on a second-level split of itr, the scaler is part of the pipeline and is refit on itr), and the
    model for the outer test rows is selected on the inner folds, which never see a test row. Residuals never
    depend on labels."""
    folds = []
    for tr, te in splits:
        col = np.nanmean(T[tr], axis=0)
        Ttr = np.where(np.isnan(T[tr]), col[None, :], T[tr])
        Tte = np.where(np.isnan(T[te]), col[None, :], T[te])
        isp, k_in, g_in = inner_splits(rows[tr])
        isp = [(a, b) for a, b in isp if len(a) and len(b)]
        Rtr = np.empty_like(F[tr])
        hp_oof = []
        for itr, iva in isp:
            sel2 = inner_splits(rows[tr[itr]])
            isp2 = [(a, b) for a, b in (sel2[0] if sel2 else []) if len(a) and len(b)]
            if not isp2:
                isp2 = fallback_splits(rows[tr[itr]])
            hp = select_hp(method, Ttr[itr], F[tr][itr], isp2)
            pipe = make_pipe(method, hp).fit(Ttr[itr], F[tr][itr])
            Rtr[iva] = F[tr][iva] - pipe.predict(Ttr[iva])
            hp_oof.append(model_hp(method, hp))
        hp_te = select_hp(method, Ttr, F[tr], isp)
        reg = make_pipe(method, hp_te).fit(Ttr, F[tr])
        folds.append(dict(tr=tr, te=te, Rtr=Rtr, Rte=F[te] - reg.predict(Tte), Rin=F[tr] - reg.predict(Ttr),
                          k_in=k_in, g_in=g_in, n_in_min=int(min(len(a) for a, _ in isp)),
                          hp=model_hp(method, hp_te), hp_oof=hp_oof))
    return folds


def env_pca(Z, rows, splits):
    """Cross-fitted PCA coordinates (10 components) of the floor-relative dB envelope, guarded inner CV."""
    Tp = np.full((len(rows), 10), np.nan)
    for tr, te in splits:
        isp, _, _ = inner_splits(rows[tr])
        for itr, iva in isp:
            sc = StandardScaler().fit(Z[tr[itr]])
            pca = PCA(n_components=10, random_state=SEED).fit(sc.transform(Z[tr[itr]]))
            Tp[tr[iva]] = pca.transform(sc.transform(Z[tr[iva]]))
        sc = StandardScaler().fit(Z[tr])
        pca = PCA(n_components=10, random_state=SEED).fit(sc.transform(Z[tr]))
        Tp[te] = pca.transform(sc.transform(Z[te]))
    return Tp


def resid_subject(s: str) -> dict:
    X, y, rows = load_overt(s)
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    assert np.array_equal(rows + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    T21, T23 = aud["pure21"], aud["both23"]
    splits = Pv.time_blocked_splits(rows, K, G)
    TS.assert_splits_mc(splits, rows, y, G)
    bid, _ = blocks(rows)
    F = Pv.welch_feats(X, "log")                       # flat index = ch * 5 + band
    specs = {f"{tset}_{m}": resid_features(F, T, rows, splits, m)
             for tset, T in (("pure21", T21), ("both23", T23)) for m in METHODS}
    band_sets = dict(delta=[5 * c + 0 for c in range(6)], theta=[5 * c + 1 for c in range(6)],
                     alpha_beta=[5 * c + b for c in range(6) for b in (2, 3)])
    for name, cols in band_sets.items():
        specs[f"band_{name}"] = resid_features(F[:, cols], T21, rows, splits, "ridge_nested")
    segs = R2.load_segments(s)
    vm = np.array([R2.voiced_mask_128(segs[int(r)]) for r in rows + 1])
    sm = np.array([~R2.voiced_mask_128(segs[int(r)], dil=19) for r in rows + 1])   # >= 150 ms from any speech
    E = Pv.band_envelope(X)

    def mean_mask(m):
        return np.log10(np.array([(E[i] * m[i][None, None, :]).sum(-1) / max(m[i].sum(), 1) for i in range(len(rows))])
                        + 1e-20).reshape(len(rows), -1)
    fv, fs_ = mean_mask(vm), mean_mask(sm)
    specs["voiced"] = resid_features(fv, T21, rows, splits, "ridge_nested")
    rows_db, db, floors = R2.load_audb(s)
    assert np.array_equal(rows_db, rows + 1)
    Z = np.clip(db - floors[:, None], -10.0, 40.0)[:, 70:]
    Tp = env_pca(Z, rows, splits)
    specs["envpca"] = resid_features(F, Tp, rows, splits, "ridge_nested")
    specs["pure_envpca"] = resid_features(F, np.hstack([T21, Tp]), rows, splits, "ridge_nested")

    raw = {"all": raw_folds(F, splits), "silence": raw_folds(fs_, splits), "envpca_only": raw_folds(Tp, splits),
           "voiced": raw_folds(fv, splits)}
    for name, cols in band_sets.items():
        raw[f"band_{name}"] = raw_folds(F[:, cols], splits)
    dec = {k: folds_decoder(v) for k, v in specs.items()}
    dec_raw = {k: folds_decoder(v) for k, v in raw.items()}
    rng = np.random.default_rng([SEED, 90, int(s[1:])])
    perms = [wb_perm(y, bid, rng) for _ in range(N_SEC)]
    null_raw = np.array([dec_raw["all"](yp) for yp in perms])
    base = dec_raw["all"](y)
    out = {"subject": s, "n": int(len(y))}
    for k, f in dec.items():
        null = np.array([f(yp) for yp in perms])
        out[k] = one_null(f(y), null)
        out[k]["drop"] = round(float(f(y) - base), 4)
        out[k]["p_paired_perm_drop"] = pval(-(null - null_raw), -(f(y) - base))   # drop larger than under permuted labels?
        vi = float(np.mean([np.nanvar(fo["Rin"], axis=0).mean() for fo in specs[k]]))
        vo = float(np.mean([np.nanvar(fo["Rtr"], axis=0).mean() for fo in specs[k]]))
        vt = float(np.mean([np.nanvar(fo["Rte"], axis=0).mean() for fo in specs[k]]))
        out[k]["var_in_over_test"] = round(vi / vt, 4)
        out[k]["var_oof_over_test"] = round(vo / vt, 4)
        out[k]["inner_k"] = sorted({int(fo["k_in"]) for fo in specs[k]})
        out[k]["inner_g"] = sorted({int(fo["g_in"]) for fo in specs[k]})
        out[k]["inner_train_min"] = int(min(fo["n_in_min"] for fo in specs[k]))
        out[k]["hp"] = [fo["hp"] for fo in specs[k]]
    for k, f in dec_raw.items():
        out[f"raw_{k}"] = one_null(f(y), np.array([f(yp) for yp in perms]))
    old = R2.resid_subject(s)                         # the earlier in-sample version, recomputed unchanged
    out["old_in_sample"] = {k: old[k] for k in (
        "resid_all", "resid_delta", "resid_theta", "resid_alpha_beta", "silence_only", "voiced_only", "voiced_resid",
        "envpca_only", "resid_envpca", "resid_pure_plus_envpca")}
    return out


def run_residcf(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(resid_subject)(s) for s in subj_arg(subjects))
    base = np.array([r["raw_all"]["ba"] for r in res])
    eight = [f"{tset}_{m}" for tset in ("pure21", "both23") for m in METHODS]
    arrs = {k: np.array([r[k]["ba"] for r in res]) for k in eight}
    q_chance = R2.holm([R2.vs_chance(v)["p_t"] for v in arrs.values()])
    q_delta = R2.holm([R2.paired_diff(v, base)["p_t"] for v in arrs.values()])
    summ = dict(subjects=[r["subject"] for r in res], n_perm=N_SEC, raw_all=group_entry([r["raw_all"] for r in res]))
    for k, qc, qd in zip(eight, q_chance, q_delta):
        summ[k] = group_entry([r[k] for r in res], base)
        summ[k]["p_t_holm8_vs_chance"] = round(float(qc), 5)
        summ[k]["p_t_holm8_vs_baseline"] = round(float(qd), 5)
    refs = {"band_delta": "raw_band_delta", "band_theta": "raw_band_theta", "band_alpha_beta": "raw_band_alpha_beta",
            "voiced": "raw_voiced", "envpca": "raw_all", "pure_envpca": "raw_all"}
    for k, ref in refs.items():
        summ[k] = group_entry([r[k] for r in res], np.array([r[ref]["ba"] for r in res]))
    for k in ("raw_silence", "raw_envpca_only", "raw_band_delta", "raw_band_theta", "raw_band_alpha_beta", "raw_voiced"):
        summ[k] = group_entry([r[k] for r in res])
    for k in list(summ):
        if k in eight or k in refs:
            summ[k]["n_paired_perm_drop_sig"] = int(sum(r[k]["p_paired_perm_drop"] < 0.05 for r in res))
            summ[k]["p_paired_perm_drop"] = [r[k]["p_paired_perm_drop"] for r in res]
            summ[k]["var_in_over_test"] = round(float(np.mean([r[k]["var_in_over_test"] for r in res])), 4)
            summ[k]["var_oof_over_test"] = round(float(np.mean([r[k]["var_oof_over_test"] for r in res])), 4)
            summ[k]["inner_k"] = sorted({v for r in res for v in r[k]["inner_k"]})
            summ[k]["inner_g"] = sorted({v for r in res for v in r[k]["inner_g"]})
            summ[k]["inner_train_min"] = int(min(r[k]["inner_train_min"] for r in res))
            summ[k]["selected_hp"] = hp_counts(res, k)
    summ["margin_removed"] = round(float(1 - (arrs["pure21_ridge_nested"].mean() - CHANCE) / (base.mean() - CHANCE)), 4)
    old = {k: np.array([r["old_in_sample"][k] for r in res]) for k in res[0]["old_in_sample"]}
    summ["old_in_sample"] = {k: dict(**R2.boot_mean_ci(v), vs_raw=R2.paired_diff(v, base)) for k, v in old.items()}
    summ["old_margin_removed"] = round(float(1 - (old["resid_all"].mean() - CHANCE) / (base.mean() - CHANCE)), 4)
    summ["cf_vs_old_pure21_ridge_nested"] = R2.paired_diff(arrs["pure21_ridge_nested"], old["resid_all"])
    merge("residcf", dict(subjects=res, summary=summ))
    print(f"[residcf] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- onsetrel
def _win(a: int, b: int) -> np.ndarray:
    m = np.zeros(Pv.T, bool)
    m[max(a, 0):min(b, Pv.T)] = True
    return m


def onset_subject(s: str) -> dict:
    segs = R2.load_segments(s)
    X, y, rows = load_overt(s)
    first = np.array([segs[int(r)][0][0] if segs[int(r)] else 400 for r in rows + 1])   # 10 ms; 400 = no voicing
    ok = (first >= 75) & (first < 400)                 # voicing present, none before 0.75 s
    E = Pv.band_envelope(X)
    fs = Pv.FS

    def rel(a, b):
        return lambda i: _win(int(round((first[i] / 100 + a) * fs)), int(round((first[i] / 100 + b) * fs)))

    wins = {"pre_600_300": rel(-0.60, -0.30), "pre_300_150": rel(-0.30, -0.15), "pre_150_0": rel(-0.15, 0.0),
            "voiced_0_300": rel(0.0, 0.30), "fixed_045_075": lambda i: _win(int(0.45 * fs), int(0.75 * fs)),
            "precue_045_085": lambda i: _win(int(0.45 * fs), int(0.85 * fs)),
            "fixed_090_400": lambda i: _win(int(0.9 * fs), 4 * fs)}
    out = {"subject": s, "n": int(len(rows)), "n_early": int((first < 75).sum()), "n_no_voicing": int((first == 400).sum()),
           "n_clean": int(ok.sum()), "t0_median_s": round(float(np.median(first[ok])) / 100, 4) if ok.any() else None}
    yk, rowsk, idx = y[ok], rows[ok], np.flatnonzero(ok)
    splits = Pv.time_blocked_splits(rowsk, K, G)
    try:
        TS.assert_splits_mc(splits, rowsk, yk, G)
    except AssertionError as e:
        out["skipped"] = str(e)
        return out
    bid, _ = blocks(rowsk)
    for wi, (name, fn) in enumerate(wins.items()):
        Fk = np.array([np.log10((E[i] * fn(i)[None, None, :]).sum(-1) / max(fn(i).sum(), 1) + 1e-12).reshape(-1) for i in idx])
        f = pre_decoder(Fk, splits)
        rng = np.random.default_rng([SEED, 100, wi, int(s[1:])])
        out[name] = one_null(f(yk), [f(wb_perm(yk, bid, rng)) for _ in range(N_SEC)])
    return out


ONSET_WINS = ("pre_600_300", "pre_300_150", "pre_150_0", "voiced_0_300", "fixed_045_075", "precue_045_085", "fixed_090_400")


def run_onsetrel(subjects=None) -> None:
    t0 = time.time()
    allres = Parallel(n_jobs=N_JOBS)(delayed(onset_subject)(s) for s in subj_arg(subjects))
    res = [r for r in allres if ONSET_WINS[-1] in r]
    cue = {r["subject"]: r for r in load_json_old("revision_r2.json")["cue"]["subjects"]}
    t1 = {r["subject"]: r for r in load_json_old("t1.json")}
    summ = dict(subjects=[r["subject"] for r in res], n_skipped=len(allres) - len(res),
                n_trials_total=int(sum(r["n"] for r in allres)), n_early_total=int(sum(r["n_early"] for r in allres)),
                n_no_voicing_total=int(sum(r["n_no_voicing"] for r in allres)), n_clean_total=int(sum(r["n_clean"] for r in res)),
                t0_median_s=dict(median=round(float(np.median([r["t0_median_s"] for r in res])), 3),
                                 min=round(float(min(r["t0_median_s"] for r in res)), 3),
                                 max=round(float(max(r["t0_median_s"] for r in res)), 3)),
                onset_minus_cue1_peak_s=round(float(np.median([r["t0_median_s"] - cue[r["subject"]]["imag_cue1"]["latency"]
                                                               for r in res])), 3))
    for name in ONSET_WINS:
        summ[name] = group_entry([r[name] for r in res])
    for a, b in (("voiced_0_300", "fixed_045_075"), ("fixed_090_400", "fixed_045_075"), ("fixed_090_400", "voiced_0_300"),
                 ("fixed_045_075", "precue_045_085"), ("pre_150_0", "pre_600_300"), ("pre_300_150", "pre_600_300"),
                 ("pre_150_0", "pre_300_150"), ("voiced_0_300", "pre_150_0")):
        summ[f"{a}_vs_{b}"] = R2.paired_diff([r[a]["ba"] for r in res], [r[b]["ba"] for r in res])
    summ["old_fixed_windows_all_trials"] = dict(
        precue_045_075=round(float(np.mean([t1[r["subject"]]["precue"]["ba"] for r in res])), 4),
        during_090_400=round(float(np.mean([t1[r["subject"]]["during"]["ba"] for r in res])), 4))
    merge("onsetrel", dict(subjects=allres, summary=summ))
    print(f"[onsetrel] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- robust: gain and added noise
def _mask(g) -> np.ndarray:
    m = np.zeros(400, bool)
    for a, b in g:
        m[a:b] = True
    return m


def t21_from_segments(sg):
    """The 21 temporal features (16 window statistics, three inter-onset intervals, onset SD, mean duration)
    from any list of voiced segments."""
    Tt = []
    for g in sg:
        f = TS.trial_features(g, "word")
        ons = [f[f"on_{k}"] for k in range(1, 5)]
        Tt.append([f[c] for c in BASE16] + [ons[k] - ons[k - 1] for k in range(1, 4)]
                  + [float(np.std(ons)), float(np.mean([f[f"dur_{k}"] for k in range(1, 5)]))])
    return np.array(Tt)


def segments_from_audio(a, mode: str = "floor", P: float = 15.0):
    """Voiced segments of every trial of an audio matrix.
    floor: primary detector, thresholds at the trial's noise floor + 5 / + 3 dB;
    peak: thresholds at the trial's 99th-percentile level minus P dB (+ 5 / + 3 dB), which is invariant to
    the gain of the recording and to how loudly the word was spoken."""
    db = TS.env_db(a)
    ref = np.median(db[:, :60], axis=1) if mode == "floor" else np.percentile(db, 99, axis=1) - P
    return [TS.detect_segments(db[t], ref[t]) for t in range(len(db))], db, ref


def robust_subject(s: str) -> dict:
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    a, stim_a, eeg_row = TS.load_audio_trials(s)
    wi = np.where(stim_a >= 6)[0]
    wi = wi[np.argsort(eeg_row[wi], kind="stable")]
    assert np.array_equal(eeg_row[wi], aud["rows"]), f"{s}: audio/annotation row misalignment"
    base = a[wi].astype(np.float64)
    clean, y, rows = aud["clean"], aud["y"], aud["rows"]
    y_c, rows_c = y[clean], rows[clean]                 # clean trials only, with their own blocked splits
    splits = Pv.time_blocked_splits(rows_c, K, G)
    TS.assert_splits_mc(splits, rows_c, y_c, G)
    dec = lambda T: round(pre_decoder(T[clean], splits)(y_c), 4)  # noqa: E731
    sg0, db0, fl0 = segments_from_audio(base, "floor")
    pk0, _, _ = segments_from_audio(base, "peak", PK_REF)
    m0, mp0 = [_mask(g) for g in sg0], [_mask(g) for g in pk0]
    assert np.allclose(t21_from_segments(sg0)[clean], aud["pure21"][clean], equal_nan=True)
    floor_p = 10 ** (fl0 / 10)                          # floor power of each trial (same statistic as the detector)
    out = {"subject": s, "n": int(len(wi)), "n_clean": int(clean.sum()),
           "orig": dict(floor=dec(t21_from_segments(sg0)), peak=dec(t21_from_segments(pk0)),
                        floor_db=round(float(np.median(fl0)), 2),
                        peak_over_floor_db=round(float(np.median(np.percentile(db0, 99, axis=1) - fl0)), 2))}

    def compare(name, arr):
        sg1, _, ref1 = segments_from_audio(arr, "floor")
        pk1, _, _ = segments_from_audio(arr, "peak", PK_REF)
        rec = dict(floor=dec(t21_from_segments(sg1)), peak=dec(t21_from_segments(pk1)))
        for key, s1, s0 in (("floor", sg1, sg0), ("peak", pk1, pk0)):
            m1 = [_mask(g) for g in s1]
            m_0 = m0 if key == "floor" else mp0
            dev = [abs(s1[t][0][0] - s0[t][0][0]) * 10 for t in range(len(wi)) if s0[t] and s1[t]]
            rec[key + "_iou"] = round(float(np.mean([(m_0[t] & m1[t]).sum() / max((m_0[t] | m1[t]).sum(), 1)
                                                     for t in range(len(wi))])), 4)
            rec[key + "_onset_dev_ms"] = round(float(np.median(dev)), 1) if dev else None
            rec[key + "_dur_absdev_s"] = round(float(np.mean(np.abs(t21_from_segments(s1)[clean, 20]
                                                                   - t21_from_segments(s0)[clean, 20]))), 4)
        rec["floor_rise_db"] = round(float(np.median(ref1 - fl0)), 2)
        out[name] = rec

    compare("gain_-6dB", base * 0.5)
    for li, lvl in enumerate(NOISE_LEVELS):
        for sd in range(N_NOISE_SEEDS):
            rng = np.random.default_rng([SEED, 110, li, sd, int(s[1:])])
            sig = (np.sqrt(floor_p) * 10 ** (lvl / 20))[:, None]
            compare(f"noise_{lvl:+d}dB_s{sd}", base + rng.normal(0.0, 1.0, base.shape) * sig)
    return out


NOISE_LEVELS = (-6, -3, 0)          # white noise power relative to the trial's floor power
N_NOISE_SEEDS = 2
PK_REF = 15.0                       # peak-relative reference level used in the robustness block


def run_robust(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(robust_subject)(s) for s in subj_arg(subjects))
    fo = np.array([r["orig"]["floor"] for r in res])
    pk = np.array([r["orig"]["peak"] for r in res])
    conds = [k for k in res[0] if k.startswith(("gain_", "noise_"))]
    summ = dict(subjects=[r["subject"] for r in res], n_clean_total=int(sum(r["n_clean"] for r in res)),
                orig=dict(floor=R2.boot_mean_ci(fo), peak=R2.boot_mean_ci(pk),
                          floor_db=round(float(np.median([r["orig"]["floor_db"] for r in res])), 2),
                          peak_over_floor_db=round(float(np.median([r["orig"]["peak_over_floor_db"] for r in res])), 2)))
    for k in conds:
        f = np.array([r[k]["floor"] for r in res])
        p = np.array([r[k]["peak"] for r in res])
        summ[k] = dict(floor=dict(**R2.boot_mean_ci(f), vs_orig=R2.paired_diff(f, fo)),
                       peak=dict(**R2.boot_mean_ci(p), vs_orig=R2.paired_diff(p, pk)),
                       floor_iou=round(float(np.mean([r[k]["floor_iou"] for r in res])), 4),
                       peak_iou=round(float(np.mean([r[k]["peak_iou"] for r in res])), 4),
                       floor_onset_dev_ms=round(float(np.median([r[k]["floor_onset_dev_ms"] or 0.0 for r in res])), 1),
                       peak_onset_dev_ms=round(float(np.median([r[k]["peak_onset_dev_ms"] or 0.0 for r in res])), 1),
                       floor_dur_absdev_s=round(float(np.mean([r[k]["floor_dur_absdev_s"] for r in res])), 4),
                       peak_dur_absdev_s=round(float(np.mean([r[k]["peak_dur_absdev_s"] for r in res])), 4),
                       floor_rise_db=round(float(np.median([r[k]["floor_rise_db"] for r in res])), 2))
    for lvl in NOISE_LEVELS:
        for key, ref in (("floor", fo), ("peak", pk)):
            v = np.array([[r[f"noise_{lvl:+d}dB_s{sd}"][key] for sd in range(N_NOISE_SEEDS)] for r in res]).mean(1)
            summ[f"noise_{lvl:+d}dB_{key}_mean_of_seeds"] = dict(ba=R2.boot_mean_ci(v), vs_orig=R2.paired_diff(v, ref))
    merge("robust", dict(subjects=res, summary=summ))
    print(f"[robust] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- envelope (post hoc): temporal structure of the
# amplitude envelope, separated from loudness
FLOOR_SWEEP = ((4, 2), (5, 3), (6, 4), (7, 5), (8, 6), (10, 8), (12, 10), (15, 13))   # on / off dB re floor
PEAK_SWEEP = (10.0, 15.0, 20.0, 25.0)                                                  # dB below the trial peak
PK_PRIMARY, PK_SECOND = 15.0, 20.0


def indep_segments(aud_row: np.ndarray, floor_db: float):
    """Independent (non-primary) detector of the second round: ~5 ms frames, one threshold at floor + 6 dB."""
    m = R2.detect_5ms(aud_row.astype(np.float64), float(floor_db))
    return R2.bool_to_segments(m, min_len=8, merge_gap=4)


def envelope_subject(s: str) -> dict:
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    X, y, rows = load_overt(s)
    assert np.array_equal(rows + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    a, stim_a, eeg_row = TS.load_audio_trials(s)
    wi = np.where(stim_a >= 6)[0]
    wi = wi[np.argsort(eeg_row[wi], kind="stable")]
    assert np.array_equal(eeg_row[wi], aud["rows"])
    base = a[wi].astype(np.float64)
    db = TS.env_db(base)
    fl = np.median(db[:, :60], axis=1)
    pk = np.percentile(db, 99, axis=1)
    clean = aud["clean"]
    y_c, rows_c = y[clean], rows[clean]
    sp_c = Pv.time_blocked_splits(rows_c, K, G)
    TS.assert_splits_mc(sp_c, rows_c, y_c, G)
    bid_c, _ = blocks(rows_c)
    splits = Pv.time_blocked_splits(rows, K, G)
    TS.assert_splits_mc(splits, rows, y, G)
    bid, _ = blocks(rows)
    F = Pv.welch_feats(X, "log")
    loud = aud["loud2"]

    def segs_floor(on, off):
        return [TS.detect_segments(db[t], fl[t], on_delta=on, off_delta=off) for t in range(len(db))]

    sets = {f"floor_{on}_{off}": segs_floor(on, off) for on, off in FLOOR_SWEEP}
    sets.update({f"peak_{int(P)}": [TS.detect_segments(db[t], pk[t] - P) for t in range(len(db))] for P in PEAK_SWEEP})
    sets["indep5ms"] = [indep_segments(base[t], fl[t]) for t in range(len(db))]
    T = {k: t21_from_segments(v) for k, v in sets.items()}

    def nested_peak_reference(splits_use, rows_use, y_use):
        """Peak-referred features whose reference level P in PEAK_SWEEP is selected inside each training fold
        by the inner blocked decoding of the 21 features; the test rows only ever see a P chosen without them."""
        Tn = np.full((len(rows_use), T[f"peak_{int(PK_PRIMARY)}"].shape[1]), np.nan)
        chosen = []
        for tr, te in splits_use:
            sel = inner_splits(rows_use[tr])
            isp_in = sel[0] if sel else fallback_splits(rows_use[tr])
            best = None
            for P in PEAK_SWEEP:
                fp = folds_decoder(raw_folds(T[f"peak_{int(P)}"][tr], isp_in))(y_use[tr])
                if best is None or fp > best[0]:
                    best = (fp, P)
            chosen.append(int(best[1]))
            Tn[tr] = T[f"peak_{int(best[1])}"][tr]
            Tn[te] = T[f"peak_{int(best[1])}"][te]
        return Tn, chosen

    rng = np.random.default_rng([SEED, 120, int(s[1:])])
    perms_c = [wb_perm(y_c, bid_c, rng) for _ in range(N_SEC)]

    def total_dur(sg):
        return np.array([sum(b - a_ for a_, b in g) for g in sg]) / 100

    def null_c(Fc):
        f = pre_decoder(Fc, sp_c)
        return one_null(f(y_c), [f(yp) for yp in perms_c])

    out = {"subject": s, "n_clean": int(clean.sum())}
    for k in sets:                                     # decoding and level dependence of every feature set
        f = pre_decoder(T[k][clean], sp_c)
        td = total_dur(sets[k])[clean]
        out[k] = dict(one_null(f(y_c), [f(yp) for yp in perms_c]),
                      r_dur_peaklevel=round(float(np.corrcoef(td, pk[clean] - fl[clean])[0, 1]), 3))
    # loudness separated (cross-fitted ridge on the two loudness descriptors), clean trials
    out["loud2_only"] = null_c(loud[clean])
    for k in ("floor_5_3", f"peak_{int(PK_PRIMARY)}", f"peak_{int(PK_SECOND)}", "indep5ms"):
        f = folds_decoder(resid_features(T[k][clean], loud[clean], rows_c, sp_c, "ridge_nested"))
        out[f"{k}_perp_loud"] = one_null(f(y_c), [f(yp) for yp in perms_c])
    f = pre_decoder(np.hstack([F[clean], T[f"peak_{int(PK_PRIMARY)}"][clean]]), sp_c)
    out["eeg_plus_peak15"] = one_null(f(y_c), [f(yp) for yp in perms_c])
    f = pre_decoder(F[clean], sp_c)
    out["eeg_clean"] = one_null(f(y_c), [f(yp) for yp in perms_c])
    Tn_c, P_c = nested_peak_reference(sp_c, rows_c, y_c)          # nested reference, clean trials
    out["peak_nested"] = null_c(Tn_c)
    out["peak_nested_P"] = P_c
    # EEG residualized on envelope-shape covariates (all overt trials, as in the pre-specified analysis)
    perms = [wb_perm(y, bid, rng) for _ in range(N_SEC)]
    f_raw = pre_decoder(F, splits)
    null_raw = np.array([f_raw(yp) for yp in perms])
    raw = f_raw(y)
    covs = {f"peak_{int(PK_PRIMARY)}": T[f"peak_{int(PK_PRIMARY)}"], f"peak_{int(PK_SECOND)}": T[f"peak_{int(PK_SECOND)}"],
            "indep5ms": T["indep5ms"], f"peak_{int(PK_PRIMARY)}_loud": np.hstack([T[f"peak_{int(PK_PRIMARY)}"], loud]),
            "floor_5_3_loud": aud["both23"]}
    for ci, (name, Tc) in enumerate(covs.items()):
        for m in (METHODS if name == f"peak_{int(PK_PRIMARY)}" else ("ridge_nested",)):
            fdl = resid_features(F, Tc, rows, splits, m)
            f = folds_decoder(fdl)
            null = np.array([f(yp) for yp in perms])
            out[f"res_{name}_{m}"] = dict(one_null(f(y), null), drop=round(float(f(y) - raw), 4),
                                          p_paired_perm_drop=pval(-(null - null_raw), -(f(y) - raw)),
                                          hp=[fo["hp"] for fo in fdl])
    Tn_all, P_all = nested_peak_reference(splits, rows, y)        # nested reference, all overt trials
    for m in METHODS:
        fdl = resid_features(F, Tn_all, rows, splits, m)
        f = folds_decoder(fdl)
        null = np.array([f(yp) for yp in perms])
        out[f"res_peak_nested_{m}"] = dict(one_null(f(y), null), drop=round(float(f(y) - raw), 4),
                                           p_paired_perm_drop=pval(-(null - null_raw), -(f(y) - raw)),
                                           hp=[fo["hp"] for fo in fdl], P_chosen=P_all)
    for name, cols in (("delta", [5 * c for c in range(6)]), ("theta", [5 * c + 1 for c in range(6)]),
                       ("alpha_beta", [5 * c + b for c in range(6) for b in (2, 3)])):
        f = folds_decoder(resid_features(F[:, cols], T[f"peak_{int(PK_PRIMARY)}"], rows, splits, "ridge_nested"))
        out[f"res_peak_{int(PK_PRIMARY)}_band_{name}"] = one_null(f(y), [f(yp) for yp in perms])
        g = pre_decoder(F[:, cols], splits)
        out[f"raw_band_{name}"] = one_null(g(y), [g(yp) for yp in perms])
    out["raw_all"] = one_null(raw, null_raw)
    return out


def run_envelope(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(envelope_subject)(s) for s in subj_arg(subjects))
    summ = {"subjects": [r["subject"] for r in res], "n_clean_total": int(sum(r["n_clean"] for r in res)),
            "post_hoc": True, "n_perm": N_SEC}
    prim = "floor_5_3"
    ref = np.array([r[prim]["ba"] for r in res])
    for k in [f"floor_{on}_{off}" for on, off in FLOOR_SWEEP] + [f"peak_{int(P)}" for P in PEAK_SWEEP] + ["indep5ms",
             "loud2_only", "peak_nested", "floor_5_3_perp_loud", f"peak_{int(PK_PRIMARY)}_perp_loud",
             f"peak_{int(PK_SECOND)}_perp_loud", "indep5ms_perp_loud", "eeg_plus_peak15", "eeg_clean"]:
        e = group_entry([r[k] for r in res])
        if "r_dur_peaklevel" in res[0][k]:
            rr = [r[k]["r_dur_peaklevel"] for r in res]
            e["r_dur_peaklevel_mean"] = round(float(np.mean(rr)), 3)
            e["r_dur_peaklevel_range"] = [round(float(min(rr)), 2), round(float(max(rr)), 2)]
        e["vs_floor_primary"] = R2.paired_diff(np.array([r[k]["ba"] for r in res]), ref)
        summ[k] = e
    summ["sweep_floor_ba_mean"] = [round(float(np.mean([r[f"floor_{on}_{off}"]["ba"] for r in res])), 4) for on, off in FLOOR_SWEEP]
    summ["sweep_floor_on_off"] = [list(x) for x in FLOOR_SWEEP]
    summ["sweep_peak_ba_mean"] = [round(float(np.mean([r[f"peak_{int(P)}"]["ba"] for r in res])), 4) for P in PEAK_SWEEP]
    summ["sweep_peak_db"] = list(PEAK_SWEEP)
    summ["peak_nested_P_counts_clean"] = {str(int(p)): int(sum(r["peak_nested_P"].count(int(p)) for r in res))
                                          for p in PEAK_SWEEP}
    summ["peak_nested_P_counts_all"] = {str(int(p)): int(sum(r[f"res_peak_nested_{m}"]["P_chosen"].count(int(p))
                                                             for r in res for m in ("ridge_nested",)))
                                        for p in PEAK_SWEEP}
    raw = np.array([r["raw_all"]["ba"] for r in res])
    summ["raw_all"] = group_entry([r["raw_all"] for r in res])
    summ["eeg_plus_peak15_vs_peak15"] = R2.paired_diff(np.array([r["eeg_plus_peak15"]["ba"] for r in res]),
                                                       np.array([r[f"peak_{int(PK_PRIMARY)}"]["ba"] for r in res]))
    pk = f"peak_{int(PK_PRIMARY)}"
    keys = [k for k in res[0] if k.startswith("res_") and "_band_" not in k]
    for k in keys:
        e = group_entry([r[k] for r in res], raw)
        e["n_paired_perm_drop_sig"] = int(sum(r[k]["p_paired_perm_drop"] < 0.05 for r in res))
        e["selected_hp"] = hp_counts(res, k)
        summ[k] = e
    bands = [k for k in res[0] if k.startswith("res_") and "_band_" in k]
    for k in bands:
        name = k.split("_band_")[1]
        raw_b = np.array([r[f"raw_band_{name}"]["ba"] for r in res])
        summ[k] = group_entry([r[k] for r in res], raw_b)
    main = [f"res_{pk}_{m}" for m in METHODS]
    q_c = R2.holm([R2.vs_chance(np.array([r[k]["ba"] for r in res]))["p_t"] for k in main])
    q_d = R2.holm([R2.paired_diff(np.array([r[k]["ba"] for r in res]), raw)["p_t"] for k in main])
    for k, qc, qd in zip(main, q_c, q_d):
        summ[k]["p_t_holm4_vs_chance"] = round(float(qc), 5)
        summ[k]["p_t_holm4_vs_baseline"] = round(float(qd), 5)
    summ["margin_removed"] = {k: round(float(1 - (np.mean([r[k]["ba"] for r in res]) - CHANCE) / (raw.mean() - CHANCE)), 4)
                              for k in keys}
    merge("envelope", dict(subjects=res, summary=summ))
    print(f"[envelope] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- lagci
def lag_subject(s: str) -> dict:
    r = R2.env_subject(s)
    return {"subject": s, "lags_ms": r["lags_ms"], "lag": r["lag"]}


def lag_bootstrap(cur, lags, idx):
    """Peak lag of every subject-resampled mean curve. cur: (subjects, lags, channels); idx: (n_boot, subjects)
    of resampled subject indices. Returns (n_boot, channels) peak lags and (n_boot, channels) peak correlations."""
    cur, lags = np.asarray(cur, float), np.asarray(lags)
    assert cur.ndim == 3 and cur.shape[1] == len(lags), cur.shape
    peaks, cors = np.empty((len(idx), cur.shape[2])), np.empty((len(idx), cur.shape[2]))
    for b, i in enumerate(idx):
        m = cur[i].mean(0)                                 # (lags, channels): mean over the resampled subjects
        j = np.argmax(np.abs(m), axis=0)
        peaks[b] = lags[j]
        cors[b] = m[j, np.arange(cur.shape[2])]
    return peaks, cors


def run_lagci(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(lag_subject)(s) for s in subj_arg(subjects))
    lags = np.array(res[0]["lags_ms"])
    n = len(res)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, (10000, n))
    summ = {"subjects": [r["subject"] for r in res], "n_boot": 10000,
            "method": "subjects resampled with replacement; lag curve of each resample averaged over its "
                      "subjects; peak = lag of the largest absolute mean correlation; percentiles 2.5 and 97.5"}
    for key in res[0]["lag"]:
        cur = np.array([r["lag"][key] for r in res])                  # (subjects, lags, 2 channels)
        mean = cur.mean(0)
        bs, bs_r = lag_bootstrap(cur, lags, idx)
        rec = {}
        for c, ch in enumerate(("F3", "F4")):
            j_pk = int(np.argmax(np.abs(mean[:, c])))
            pk = lags[j_pk]
            rec[ch] = dict(peak_lag_ms=float(pk), peak_r=round(float(mean[j_pk, c]), 4),
                           r_at_zero=round(float(mean[lags == 0, c][0]), 4),
                           boot_ci=[float(np.percentile(bs[:, c], 2.5)), float(np.percentile(bs[:, c], 97.5))],
                           boot_ci_r=[round(float(np.percentile(np.abs(bs_r[:, c]), 2.5)), 4),
                                      round(float(np.percentile(np.abs(bs_r[:, c]), 97.5)), 4)],
                           share_at_peak=round(float((bs[:, c] == pk).mean()), 4),
                           share_same_sign=round(float((np.sign(bs_r[:, c]) == np.sign(mean[j_pk, c])).mean()), 4))
        summ[key] = rec
    old = load_json_old("revision_r2.json")["env"]["summary"]["lag"]
    summ["old_range_of_individual_peaks"] = {k: {ch: old[k][ch]["peak_lag_boot_ci"] for ch in ("F3", "F4")} for k in old}
    summ["mean_curves"] = {k: np.array([r["lag"][k] for r in res]).mean(0).round(4).tolist() for k in res[0]["lag"]}
    merge("lagci", dict(subjects=[{k: v for k, v in r.items() if k != "lag"} for r in res], summary=summ))
    print(f"[lagci] {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- stat, report
def run_stat() -> None:
    r3 = load_json()
    env = r3.get("envelope")
    if env and "eeg_plus_peak15_vs_peak15" not in env["summary"]:       # envelope block run before the line existed
        env["summary"]["eeg_plus_peak15_vs_peak15"] = R2.paired_diff(
            np.array([r["eeg_plus_peak15"]["ba"] for r in env["subjects"]]),
            np.array([r[f"peak_{int(PK_PRIMARY)}"]["ba"] for r in env["subjects"]]))
        merge("envelope", env)
        r3 = load_json()
    merge("stat", {b: r3[b]["summary"] for b in r3 if b not in ("meta", "stat", "report")})


def run_report() -> None:
    r3 = load_json()
    L = [f"# Corrected inference: summary (generated {time.strftime('%Y-%m-%d %H:%M')}; "
         f"all numbers from revision_r3.json)", ""]
    for b, d in r3.items():
        if b in ("meta", "stat", "report"):
            continue
        L += [f"## {b}", "", "```json", json.dumps(clean(d.get("summary", d)), indent=1, ensure_ascii=False), "```", ""]
    (OUT / "R3_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"report -> {OUT / 'R3_REPORT.md'}")


# ---------------------------------------------------------------- recover: what the residual test can show
# A residual decoder is compared with the chance level, but the procedure has a level of its own: when the
# covariates separate the classes, a regressor with a fixed penalty also fits class-specific noise in the
# training trials, and with no class signal in the features at all the residual decoder reads below chance.
# This block measures that level on the real design (real covariates, labels and splits; EEG features replaced by
# noise plus class centroids of known strength) and calibrates the readings of the manuscript against it.
RECOVER_RHOS = (0.0, 0.6, 0.9, 1.2, 1.6, 2.2)                # strength of the class centroids, in within-class SD units
RECOVER_REPS = int(os.environ.get("R3_NRECOVER", "20"))     # simulated datasets per subject, covariate set, noise and strength
RECOVER_PERMS = 10                                           # label permutations of the simulated no-signal decoder
RECOVER_METHODS = METHODS                                      # every residualizer of Table 4 is calibrated
NOISE_MODELS = ("white", "eeg")                              # i.i.d. noise, or the pooled within-class covariance of the EEG
SHARED_LAMBDAS = (0.25, 0.5, 0.75, 1.0)                     # fraction of a raw-EEG-strength signal that is a linear
                                                            # function of the covariates (shared-information simulation)
JOINT_RHOS = (0.0, 1.2, 1.6)                                 # strengths at which the joint decoder is also run
OBS_BLOCKS = {"floor": ("residcf", "pure21_"),               # block and key prefix of the observed residual
              "peak": ("envelope", f"res_peak_{int(PK_PRIMARY)}_")}   # decoding of every residualizer


def recover_subject(s: str) -> dict:
    """One subject. The simulated features do not depend on the covariates, so the true residual is the
    simulated feature set itself; its decodability is the reference for what the two procedures read."""
    X, y, rows = load_overt(s)
    aud = RA.load_clean_audio_features(OUT / "annotations.csv")[s]
    assert np.array_equal(rows + 1, aud["rows"]), f"{s}: annotation/EEG row misalignment"
    a, stim_a, eeg_row = TS.load_audio_trials(s)
    wi = np.where(stim_a >= 6)[0]
    wi = wi[np.argsort(eeg_row[wi], kind="stable")]
    assert np.array_equal(eeg_row[wi], aud["rows"])
    db = TS.env_db(a[wi].astype(np.float64))
    pk = np.percentile(db, 99, axis=1)
    Tpk = t21_from_segments([TS.detect_segments(db[t], pk[t] - PK_PRIMARY) for t in range(len(db))])
    splits = Pv.time_blocked_splits(rows, K, G)
    TS.assert_splits_mc(splits, rows, y, G)
    bid, _ = blocks(rows)
    F = Pv.welch_feats(X, "log")
    Fc = F - np.stack([F[y == c].mean(0) for c in range(6)])[y]
    S = Fc.T @ Fc / max(len(y) - 6, 1)
    L = np.linalg.cholesky(S + 1e-6 * np.eye(S.shape[0]))        # pooled within-class covariance of the real features
    sd_w = float(np.sqrt(np.mean(np.diag(S))))
    out = {"subject": s, "n": int(len(y))}
    for cname, T in (("floor", aud["pure21"]), ("peak", Tpk)):
        T = np.asarray(T, float)
        Tj = np.where(np.isnan(T), np.nanmean(T, axis=0)[None, :], T)        # label-free column means
        rec = dict(cov_ba=pre_decoder(Tj, splits)(y), real_eeg=pre_decoder(F, splits)(y),
                   cov_plus_real_eeg=pre_decoder(np.hstack([Tj, F]), splits)(y))
        for m in METHODS:                                   # out-of-sample R² of the residualizers on the real EEG
            folds_r = resid_features(F, T, rows, splits, m)
            r_te, r_oof, r_in = [], [], []
            for f in folds_r:
                r_te.append(1 - f["Rte"].var(0).mean() / F[f["te"]].var(0).mean())
                r_oof.append(1 - f["Rtr"].var(0).mean())
                r_in.append(1 - f["Rin"].var(0).mean())
            rec[f"r2_{m}"] = dict(cv=float(np.mean(r_te)), oof=float(np.mean(r_oof)), in_sample=float(np.mean(r_in)),
                                  hp=[f["hp"] for f in folds_r])
        sims = []
        for ni, noise in enumerate(NOISE_MODELS):
            scale = 1.0 if noise == "white" else sd_w
            for ci, rho in enumerate(RECOVER_RHOS):
                for rep in range(RECOVER_REPS):
                    rng = np.random.default_rng([SEED, 130, int(s[1:]), int(cname == "peak"), ni, ci, rep])
                    U = rng.normal(size=(6, F.shape[1]))
                    U = U / np.linalg.norm(U, axis=1, keepdims=True)
                    Z = rng.normal(size=F.shape)
                    Fs = (Z if noise == "white" else Z @ L.T) + rho * scale * U[y]
                    oracle = pre_decoder(Fs, splits)(y)
                    joint = pre_decoder(np.hstack([Tj, Fs]), splits)(y) if rho in JOINT_RHOS else None
                    for m in RECOVER_METHODS:
                        folds = resid_features(Fs, T, rows, splits, m)
                        d_in = folds_decoder([dict(tr=f["tr"], te=f["te"], Rtr=f["Rin"], Rte=f["Rte"]) for f in folds])
                        d_cf = folds_decoder(folds)
                        r = dict(noise=noise, method=m, rho=rho, oracle=oracle, insample=d_in(y), crossfitted=d_cf(y))
                        if joint is not None:              # covariates plus simulated features, as in the joint decoder
                            r["cov_plus_eeg"] = joint
                        if rho == 0.0 and rep < 5:         # label-permutation null of the no-signal decoder
                            prng = np.random.default_rng([SEED, 131, int(s[1:]), ni, rep])
                            r["perm_null"] = float(np.mean([d_cf(wb_perm(y, bid, prng)) for _ in range(RECOVER_PERMS)]))
                        sims.append(r)
        rec["sims"] = sims

        # Shared-information simulation: a fraction lam of a decodable signal whose total strength is matched
        # to the subject's real EEG is a linear function of the covariates (a residualizer can remove such a
        # part in principle); the rest of the signal is independent of them (noise plus class centroids). This
        # measures what the residual test can detect, not only what it does not remove wrongly: if a shared
        # fraction lam made the observed reading, the observed reading should lie at the lam-readings here.
        Tc_std = StandardScaler().fit(Tj).transform(Tj)
        real_ba = rec["real_eeg"]                       # the total decodability is matched to this
        rec["shared"] = []
        # Two pure class signals, standardized: the shared one is a random linear mix of the covariates
        # (decodable at roughly the covariates' own level), the independent one is the centroid signal of
        # strength 1.2. They are mixed with weights sqrt(lambda)/sqrt(1-lambda) and added on top of the fixed
        # EEG-covariance noise; a single signal gain g (grid) scales the class signal against that noise so
        # that the total oracle decodability matches the subject's real EEG. (A global scale applied AFTER
        # standardization would not work: the scaler+linear decoder is invariant to it.)
        W0 = None
        for lam in SHARED_LAMBDAS:
            for rep_i in range(RECOVER_REPS):
                rng = np.random.default_rng([SEED, 132, int(s[1:]), int(cname == "peak"), int(round(lam * 100)), rep_i])
                W = rng.normal(size=(F.shape[1], Tj.shape[1]))
                W /= np.linalg.norm(W, axis=1, keepdims=True)
                S_sh = ((W @ Tc_std.T).T - (W @ Tc_std.T).T.mean(0)) / ((W @ Tc_std.T).T.std(0) + 1e-12) * sd_w
                U = rng.normal(size=(6, F.shape[1]))
                U /= np.linalg.norm(U, axis=1, keepdims=True)
                S_ind = 1.2 * U[y]
                S_ind = (S_ind - S_ind.mean(0)) / (S_ind.std(0) + 1e-12) * sd_w
                Z = rng.normal(size=F.shape)                    # fixed-scale EEG-covariance noise
                noise = Z @ L.T
                best = None
                for g in (0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.0):  # class-signal-to-noise gain, matched per dataset
                    Fs_try = g * (np.sqrt(lam) * S_sh + np.sqrt(1.0 - lam) * S_ind) + noise
                    d_try = pre_decoder(Fs_try, splits)(y)
                    if best is None or abs(d_try - real_ba) < best[0]:
                        best = (abs(d_try - real_ba), Fs_try, d_try)
                Fs, oracle = best[1], best[2]
                for meth in RECOVER_METHODS:
                    folds_sh = resid_features(Fs, T, rows, splits, meth)
                    d_in = folds_decoder([dict(tr=f["tr"], te=f["te"], Rtr=f["Rin"], Rte=f["Rte"]) for f in folds_sh])
                    rec["shared"].append(dict(lam=lam, method=meth, oracle=round(float(oracle), 4),
                                              insample=round(float(d_in(y)), 4),
                                              crossfitted=round(float(folds_decoder(folds_sh)(y)), 4)))
        out[cname] = rec
    return out


def _mono(v):
    return np.maximum.accumulate(np.asarray(v, float))


def run_recover(subjects=None) -> None:
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(recover_subject)(s) for s in subj_arg(subjects))
    r3 = load_json()
    raw_subj = np.array([r["floor"]["real_eeg"] for r in res])
    summ = dict(subjects=[r["subject"] for r in res], methods=list(RECOVER_METHODS), n_rep=RECOVER_REPS,
                rhos=list(RECOVER_RHOS), noise_models=list(NOISE_MODELS),
                design="Real covariates, labels and blocked splits of every subject; EEG features replaced by noise "
                       "plus class centroids of known strength (in units of the within-class SD), so that the true "
                       "residual is the simulated feature set itself. Noise: i.i.d. standard normal (white) or Gaussian "
                       "with the pooled within-class covariance of the subject's real EEG features (eeg). oracle = "
                       "decoding of the simulated features; insample / crossfitted = decoding after residualization on "
                       "the covariates with in-sample training residuals / cross-fitted residuals; cov_plus_eeg = joint "
                       "decoding of covariates and simulated features; perm_null = label-permutation null of the "
                       "no-signal cross-fitted decoder.",
                raw_eeg=R2.boot_mean_ci(raw_subj))
    raw = summ["raw_eeg"]["mean"]
    for c in ("floor", "peak"):
        e = dict(cov_ba=R2.boot_mean_ci(np.array([r[c]["cov_ba"] for r in res])),
                 cov_plus_real_eeg=R2.boot_mean_ci(np.array([r[c]["cov_plus_real_eeg"] for r in res])))
        e["cov_plus_real_eeg_vs_cov"] = R2.paired_diff(np.array([r[c]["cov_plus_real_eeg"] for r in res]),
                                                       np.array([r[c]["cov_ba"] for r in res]))
        for m in METHODS:
            for part in ("cv", "oof", "in_sample"):
                v = np.array([r[c][f"r2_{m}"][part] for r in res])
                e[f"r2_{m}_{part}"] = dict(mean=round(float(v.mean()), 3), median=round(float(np.median(v)), 3),
                                           min=round(float(v.min()), 3), max=round(float(v.max()), 3),
                                           n_not_above_zero=int((v <= 0).sum()))
        blk, pre = OBS_BLOCKS[c]
        obs_rows = {r["subject"]: r for r in r3[blk]["subjects"]}
        for m in RECOVER_METHODS:
            obs_subj = np.array([obs_rows[r["subject"]][pre + m]["ba"] for r in res])   # same subjects as simulated
            e[f"observed_residual_ba_{m}"] = R2.boot_mean_ci(obs_subj)
            for noise in NOISE_MODELS:
                sims = [x for r in res for x in r[c]["sims"] if x["noise"] == noise and x["method"] == m]
                curve = []
                for rho in RECOVER_RHOS:
                    ss = [x for x in sims if x["rho"] == rho]
                    rec = dict(rho=rho, **{k: round(float(np.mean([x[k] for x in ss])), 4)
                                           for k in ("oracle", "insample", "crossfitted")})
                    if "cov_plus_eeg" in ss[0]:
                        rec["cov_plus_eeg"] = round(float(np.mean([x["cov_plus_eeg"] for x in ss])), 4)
                    pn = [x["perm_null"] for x in ss if "perm_null" in x]        # first five replicates only
                    if pn:
                        rec["perm_null"] = round(float(np.mean(pn)), 4)
                    curve.append(rec)
                q = dict(curve=curve)
                orc = np.array([x["oracle"] for x in curve])
                for k in ("crossfitted", "insample"):
                    q[f"reading_without_signal_{k}"] = curve[0][k]
                    q[f"reading_if_signal_intact_{k}"] = round(float(np.interp(raw, orc, _mono([x[k] for x in curve]))), 4)
                q["implied_true_residual"] = round(float(np.interp(obs_subj.mean(), _mono([x["crossfitted"] for x in curve]),
                                                                  orc)), 4)
                # subject-wise comparison with the simulated levels of the same subject
                none, intact, q95 = [], [], []
                for r in res:
                    ss = [x for x in r[c]["sims"] if x["noise"] == noise and x["method"] == m]
                    v0 = np.array([x["crossfitted"] for x in ss if x["rho"] == 0.0])
                    none.append(v0.mean())
                    q95.append(np.percentile(v0, 95))
                    o_s = np.array([np.mean([x["oracle"] for x in ss if x["rho"] == rho]) for rho in RECOVER_RHOS])
                    c_s = _mono([np.mean([x["crossfitted"] for x in ss if x["rho"] == rho]) for rho in RECOVER_RHOS])
                    intact.append(float(np.interp(r[c]["real_eeg"], o_s, c_s)))
                q["observed_vs_no_signal"] = R2.paired_diff(obs_subj, np.array(none))
                q["n_subjects_above_no_signal_q95"] = int((obs_subj >= np.array(q95)).sum())
                q["observed_vs_intact"] = R2.paired_diff(obs_subj, np.array(intact))
                jp = [x for x in curve if "cov_plus_eeg" in x]
                q["joint_decoding"] = dict(**{f"sim_rho_{x['rho']}": dict(oracle=x["oracle"], cov_plus_eeg=x["cov_plus_eeg"],
                                                                          gain=round(x["cov_plus_eeg"] - e["cov_ba"]["mean"], 4))
                                              for x in jp},
                                          real=dict(eeg=raw, cov_plus_eeg=e["cov_plus_real_eeg"]["mean"],
                                                    gain=e["cov_plus_real_eeg_vs_cov"]["mean_diff"]))
                e.setdefault(m, {})[noise] = q
        # shared-information readings: the level each procedure returns when a fraction lam of a
        # raw-EEG-strength decodable signal is a linear function of the covariates, and the lambda that the
        # observed reading corresponds to, subject by subject
        blk, pre = OBS_BLOCKS[c]
        obs_rows = {r["subject"]: r for r in r3[blk]["subjects"]}
        for m in RECOVER_METHODS:
            obs_subj = np.array([obs_rows[r["subject"]][pre + m]["ba"] for r in res])
            for lam in SHARED_LAMBDAS:
                ss = [x for r in res for x in r[c]["shared"] if x["lam"] == lam and x["method"] == m]
                e.setdefault(m, {})[f"shared_lam_{lam}"] = dict(
                    lam=lam, oracle=round(float(np.mean([x["oracle"] for x in ss])), 4),
                    insample=round(float(np.mean([x["insample"] for x in ss])), 4),
                    crossfitted=round(float(np.mean([x["crossfitted"] for x in ss])), 4))
            lam_read, obs_read = [], []
            for r in res:
                ss = [x for x in r[c]["shared"] if x["method"] == m]
                lams = sorted({x["lam"] for x in ss})
                lam_read.append([np.mean([x["crossfitted"] for x in ss if x["lam"] == L]) for L in lams])
                obs_read.append(obs_rows[r["subject"]][pre + m]["ba"])
            lams = sorted({x["lam"] for x in res[0][c]["shared"] if x["method"] == m})
            implied = [float(np.interp(o, lam_read[i], lams)) for i, o in enumerate(obs_read)]
            e.setdefault(m, {})["shared_implied_lambda"] = dict(
                median=round(float(np.median(implied)), 3),
                iqr=[round(float(np.percentile(implied, 25)), 3), round(float(np.percentile(implied, 75)), 3)],
                note="lambda such that the shared-simulation reading of this procedure equals the observed "
                     "reading of the same subject; the shared-simulation curve starts from the independent "
                     "signal (lambda -> 0) and ends at a signal that the covariates fully determine (lambda = 1)")
        summ[c] = e
    merge(os.environ.get("R3_TAG", "recover"), dict(subjects=res, summary=summ))   # R3_TAG: trial runs
    print(f"[recover] {time.time() - t0:.1f} s")


BLOCKS = dict(perm=run_perm, t1null=run_t1null, t2null=run_t2null, injnull=run_injnull, t6null=run_t6null,
              matchnull=run_matchnull, xfernull=run_xfernull, eegnetnull=run_eegnetnull, residcf=run_residcf,
              onsetrel=run_onsetrel, envelope=run_envelope, robust=run_robust, lagci=run_lagci, recover=run_recover, stat=run_stat,
              report=run_report)
ORDER = ["perm", "t1null", "t2null", "injnull", "t6null", "matchnull", "xfernull", "residcf", "onsetrel", "envelope",
         "robust", "lagci", "recover"]


def selftest() -> None:
    """Permutations keep the class counts; cross-fitted residuals have training and test variance of one order."""
    rng = np.random.default_rng(0)
    y = np.array([0, 0, 1, 2, 2, 3, 4, 5, 5, 0, 1, 1, 2, 3, 3, 4, 5, 0, 0, 1, 2, 3, 4, 4, 5])
    bid = np.repeat([0, 1, 2], [9, 9, 7])
    for _ in range(200):
        yp = wb_perm(y, bid, rng)
        assert np.array_equal(np.bincount(yp, minlength=6), np.bincount(y, minlength=6))
        for b in (0, 1, 2):
            i = np.flatnonzero(bid == b)
            assert np.array_equal(np.bincount(yp[i], minlength=6), np.bincount(y[i], minlength=6))
        ys = shift_perm(y, rng)
        assert sorted(run_lengths(ys)) == sorted(run_lengths(y)) and y[0] != y[-1]
        assert np.array_equal(np.bincount(ys, minlength=6), np.bincount(y, minlength=6))
    assert sum(run_lengths(y)) == len(y) and run_lengths(np.array([3, 3, 3])) == [3]
    yl = R2.block_perm_labels(np.array([0, 0, 1, 2, 2, 3, 4, 5, 5]), rng)
    print("run-label permutation: counts", np.bincount(yl, minlength=6).tolist(), "(observed [2, 1, 2, 1, 1, 2])")
    rng = np.random.default_rng(1)
    rows = np.arange(0, 300, 4).astype(float)
    splits = Pv.time_blocked_splits(rows, 5, 12)
    T = rng.normal(size=(len(rows), 4))
    F = T @ rng.normal(size=(4, 6)) + 0.5 * rng.normal(size=(len(rows), 6))
    for m in METHODS:
        folds = resid_features(F, T, rows, splits, m)
        v_oof = float(np.mean([f["Rtr"].var(0).mean() for f in folds]))
        v_test = float(np.mean([f["Rte"].var(0).mean() for f in folds]))
        print(f"  {m}: residual variance OOF / test = {v_oof / v_test:.3f}")
        assert 0.33 < v_oof / v_test < 3.0, (m, v_oof, v_test)
    print("selftest ok")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
        arg = sys.argv[2] if len(sys.argv) > 2 else None
        for name in (ORDER if cmd == "all" else [cmd]):
            if name in ORDER:                    # subject-taking blocks accept an optional subject list
                BLOCKS[name](arg)
            else:                                # stat and report take no argument
                BLOCKS[name]()
