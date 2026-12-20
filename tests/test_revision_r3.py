# -*- coding: utf-8 -*-
"""Unit tests of the pure functions in revision_r3 (synthetic data; the dataset is not needed)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import revision_r3 as R3  # noqa: E402

Y = np.array([0, 0, 1, 2, 2, 3, 4, 5, 5, 0, 1, 1, 2, 3, 3, 4, 5, 0, 0, 1, 2, 3, 4, 4, 5])


def test_wb_perm_keeps_counts_in_every_block():
    bid = np.repeat([0, 1, 2], [9, 9, 7])
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(100):
        yp = R3.wb_perm(Y, bid, rng)
        assert np.array_equal(np.bincount(yp, minlength=6), np.bincount(Y, minlength=6))
        for b in (0, 1, 2):                       # the class counts of every temporal block are kept
            i = np.flatnonzero(bid == b)
            assert np.array_equal(np.bincount(yp[i], minlength=6), np.bincount(Y[i], minlength=6))
        assert all(yp[i] in set(Y[bid == bid[i]]) for i in range(len(Y)))   # labels never leave their block
        seen.add(tuple(yp))
    assert len(seen) > 1                          # the labels are really shuffled
    assert R3.wb_perm(np.array([3, 3, 3]), np.zeros(3, int), rng).tolist() == [3, 3, 3]


def test_shift_perm_keeps_counts_and_runs():
    assert Y[0] != Y[-1]
    rng = np.random.default_rng(0)
    for _ in range(100):
        ys = R3.shift_perm(Y, rng)
        assert np.array_equal(np.bincount(ys, minlength=6), np.bincount(Y, minlength=6))
        assert sorted(R3.run_lengths(ys)) == sorted(R3.run_lengths(Y))       # first != last: the multiset of run lengths is kept
        # shift of at least G trials: the new start lies in [G, n − G] of the old sequence and is a run boundary
        starts = [s for s in range(len(Y)) if np.array_equal(ys, np.roll(Y, len(Y) - s))]
        assert len(starts) == 1 and R3.G <= starts[0] <= len(Y) - R3.G
        assert starts[0] == 0 or Y[starts[0] - 1] != Y[starts[0]]


def test_run_label_permutation_changes_counts_but_within_block_does_not():
    # Contrast with the earlier permutation: it keeps run lengths but not class counts (the reason of the correction)
    y = np.array([0, 0, 1, 2, 2, 3, 4, 5, 5])
    rng = np.random.default_rng(0)
    changed = any(not np.array_equal(np.bincount(R3.R2.block_perm_labels(y, rng), minlength=6),
                                     np.bincount(y, minlength=6)) for _ in range(50))
    assert changed


def test_resid_features_are_cross_fitted_and_label_free():
    rng = np.random.default_rng(1)
    rows = np.arange(0, 300, 4).astype(float)
    splits = R3.Pv.time_blocked_splits(rows, 5, R3.G)
    T = rng.normal(size=(len(rows), 4))
    F = T @ rng.normal(size=(4, 6)) + 0.5 * rng.normal(size=(len(rows), 6))
    for m in R3.METHODS:
        folds = R3.resid_features(F, T, rows, splits, m)
        v_oof = np.mean([f["Rtr"].var(0).mean() for f in folds])
        v_test = np.mean([f["Rte"].var(0).mean() for f in folds])
        assert 0.33 < v_oof / v_test < 3.0, (m, v_oof, v_test)       # training and test residuals: same order of magnitude
        v_in = np.mean([f["Rin"].var(0).mean() for f in folds])
        assert v_in < v_oof                                           # in-sample residuals are the clean ones
        for f in folds:                                               # inner guard never wider than the outer one (12 rows)
            isp, k_in, g_in = R3.inner_splits(rows[f["tr"]])
            assert k_in == 4 and g_in == R3.G
            for itr, iva in isp:
                assert np.abs(rows[f["tr"]][itr][:, None] - rows[f["tr"]][iva][None, :]).min() > g_in


def test_one_null_threshold_replaces_binomial():
    null = np.linspace(0.10, 0.40, 1000)
    e = R3.one_null(0.39, null)
    assert abs(e["thr95"] - np.percentile(null, 95)) < 1e-4 and e["above"] and e["p"] < 0.06
    assert R3.one_null(0.12, null)["above"] is False
    assert abs(R3.one_null(0.50, null)["p"] - 1 / (1 + len(null))) < 1e-5   # nothing of the null reaches the observation


def test_hp_selection_minimizes_inner_error():
    # with nothing to predict the largest penalty is chosen; with an exact linear relation the smallest one
    # (the pipeline scales internally, so the raw matrices go straight in)
    rng = np.random.default_rng(3)
    rows = np.arange(0, 300, 4).astype(float)
    splits = R3.Pv.time_blocked_splits(rows, 5, R3.G)
    tr, _ = splits[0]
    T = rng.normal(size=(len(rows), 6))
    F_noise = rng.normal(size=(len(rows), 4))
    F_lin = T @ rng.normal(size=(6, 4))
    isp, k_in, g_in = R3.inner_splits(rows[tr])
    assert R3.select_hp("ridge_nested", T[tr], F_noise[tr], isp) == max(R3.R2.ALPHAS)
    assert R3.select_hp("ridge_nested", T[tr], F_lin[tr], isp) == min(R3.R2.ALPHAS)


def test_resid_oof_ignores_its_own_rows():
    # the model that produces a row's residual must not be shaped by the row itself: flipping the features of
    # one inner validation set leaves that set's predictions and hyperparameters unchanged (scaler and
    # hyperparameters come from the inner training rows only), while the other rows of the fold change
    # legitimately. (The residuals themselves change with the target, of course.)
    rng = np.random.default_rng(7)
    rows = np.arange(0, 300, 4).astype(float)
    splits = R3.Pv.time_blocked_splits(rows, 5, R3.G)
    T = rng.normal(size=(len(rows), 4))
    F = T @ rng.normal(size=(4, 6)) + rng.normal(size=(len(rows), 6))
    tr0, _ = splits[0]
    isp0, _, _ = R3.inner_splits(rows[tr0])
    itr_j, iva_j = isp0[1]
    for m in ("ridge_nested", "krr_rbf_nested"):
        f0 = R3.resid_features(F, T, rows, splits, m)[0]
        F2 = F.copy()
        F2[tr0[iva_j]] *= -1.0
        f1 = R3.resid_features(F2, T, rows, splits, m)[0]
        pred0 = F[tr0][iva_j] - f0["Rtr"][iva_j]
        pred1 = F2[tr0][iva_j] - f1["Rtr"][iva_j]
        assert np.allclose(pred0, pred1), m
        assert f0["hp_oof"][1] == f1["hp_oof"][1], (m, f0["hp_oof"], f1["hp_oof"])
        assert not np.allclose(f0["Rtr"], f1["Rtr"]), m


def test_resid_exact_linear_is_removed():
    # an exact linear relation is regressed out completely; the residuals are carried in raw feature units
    rng = np.random.default_rng(11)
    rows = np.arange(0, 300, 4).astype(float)
    splits = R3.Pv.time_blocked_splits(rows, 5, R3.G)
    T = rng.normal(size=(len(rows), 4))
    F = T @ rng.normal(size=(4, 6))
    folds = R3.resid_features(F, T, rows, splits, "ridge_nested")
    worst = max(np.abs(f["Rte"]).max() for f in folds)
    assert worst < 0.05 * F.std(), (worst, F.std())   # shrinkage of the smallest alpha is the only remainder


def test_lag_bootstrap_resamples_subjects_and_averages_curves():
    lags = np.array([-300.0, -150.0, 0.0, 150.0, 300.0])
    rng = np.random.default_rng(5)
    cur = rng.normal(size=(15, len(lags), 2))
    cur[:, 1, 0] += 5.0                          # channel F3: every subject has its maximum at −150 ms
    cur[:, 3, 1] -= 5.0                          # channel F4: its minimum at +150 ms
    peaks, cors = R3.lag_bootstrap(cur, lags, rng.integers(0, 15, (200, 15)))
    assert peaks.shape == cors.shape == (200, 2)
    assert (peaks[:, 0] == -150.0).all() and (peaks[:, 1] == 150.0).all()
    assert (cors[:, 0] > 0).all() and (cors[:, 1] < 0).all()         # signed correlation at the peak
    p1, c1 = R3.lag_bootstrap(cur, lags, np.full((3, 15), 7))         # one subject drawn repeatedly: its own curve
    j = np.argmax(np.abs(cur[7]), axis=0)
    assert (p1 == lags[j]).all() and np.allclose(c1, cur[7][j, np.arange(2)])
    with np.testing.assert_raises(AssertionError):                    # a curve of one subject is not an input
        R3.lag_bootstrap(cur[0], lags, np.zeros((3, 15), int))


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
