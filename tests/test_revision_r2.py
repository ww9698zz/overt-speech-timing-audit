# -*- coding: utf-8 -*-
"""revision_r2 的纯函数单测（合成信号，不需要数据）。"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import revision_r2 as R2  # noqa: E402


def test_block_perm_labels_keeps_run_structure():
    y = np.array([0, 0, 1, 1, 1, 2, 0, 3, 3, 2])
    change = np.where(np.diff(y) != 0)[0] + 1
    starts, ends = np.r_[0, change], np.r_[change, len(y)]
    rng = np.random.default_rng(0)
    seen = []
    for _ in range(20):
        yp = R2.block_perm_labels(y, rng)
        # 原来的每个同类连续段内部标签不变（段长保持），段标签是原来段标签的一个排列
        lab = [yp[s] for s, e in zip(starts, ends)]
        assert all(len(np.unique(yp[s:e])) == 1 for s, e in zip(starts, ends)), yp
        assert sorted(lab) == sorted(y[starts].tolist()), (lab, y[starts])
        seen.append(lab)
    assert any(seen[0] != x for x in seen[1:])            # 确实在打乱
    assert R2.block_perm_labels(np.array([3, 3, 3]), rng).tolist() == [3, 3, 3]


def test_holm():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    adj = R2.holm(p)
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5]), adj           # 排序 0.01,0.03,0.04,0.5 → 4×0.01, max(0.04,3×0.03), max(0.09,2×0.04), 0.5
    assert R2.holm([0.2])[0] == 0.2 and np.allclose(R2.holm([0.01, 0.2]), [0.02, 0.2])


def test_vs_chance_signflip_and_tost():
    v = R2.CHANCE + np.array([0.05, 0.06, 0.04, 0.07, 0.05, 0.03])
    r = R2.vs_chance(v)
    # 符号翻转精确检验：6 个全为正 → 单侧 1/64，双侧 2/64
    assert abs(r["p_signflip"] - 2 / 64) < 1e-9, r["p_signflip"]
    assert r["tost"]["0.03"]["equivalent"] is False          # 效应约 0.05，不与 ±0.03 等效
    v0 = R2.CHANCE + np.array([0.002, -0.003, 0.001, -0.001, 0.0, 0.002])
    r0 = R2.vs_chance(v0)
    assert r0["tost"]["0.03"]["equivalent"] is True and r0["tost"]["0.03"]["p"] < 0.05
    assert r0["mdd80"] > 0 and abs(r0["ci90"][1] - r0["ci90"][0]) < 0.01


def test_paired_diff():
    a = np.array([0.30, 0.40, 0.35, 0.45, 0.38])
    b = a - np.array([0.05, 0.06, 0.04, 0.07, 0.05])
    r = R2.paired_diff(a, b)
    assert abs(r["mean_diff"] - 0.054) < 1e-12 and r["n_positive"] == 5 and r["n_negative"] == 0
    assert r["p_t"] < 0.001 and abs(r["p_wilcoxon"] - 2 / 32) < 1e-9 and r["dz"] > 3   # 5 对全为正：Wilcoxon 精确双侧 2/32
    assert r["boot_ci"][0] <= 0.054 <= r["boot_ci"][1]


def test_own_stats_and_timing21():
    segs = [[105, 145], [178, 220], [222, 250], [255, 290], [330, 375]]
    w = [R2.own_stats(segs, *win) for win in R2.NONOV]
    assert w[0] == dict(on=1.05, off=1.45, dur=0.40, nseg=1)
    assert abs(w[1]["on"] - 1.78) < 1e-12 and w[1]["nseg"] == 2 and abs(w[1]["dur"] - 0.70) < 1e-9   # 跨窗的段整体归起始窗
    assert abs(w[1]["off"] - 2.50) < 1e-12
    assert w[2] == dict(on=2.55, off=2.90, dur=0.35, nseg=1) and w[3]["nseg"] == 1
    empty = R2.own_stats([[105, 145]], 1.50, 2.30)
    assert empty == dict(on=2.30, off=2.30, dur=0.0, nseg=0)
    v = R2.timing21(w)
    assert len(v) == 21 and abs(v[0] - 1.05) < 1e-12 and abs(v[16] - (1.78 - 1.05)) < 1e-9
    assert abs(v[19] - np.std([1.05, 1.78, 2.55, 3.30])) < 1e-9 and abs(v[20] - np.mean([0.40, 0.70, 0.35, 0.45])) < 1e-9


def test_three_event_columns():
    T = np.arange(21 * 4, dtype=float).reshape(4, 21) + 1.0
    F = R2.three_event(T, (0, 1, 2))
    assert F.shape == (4, 16)
    assert np.array_equal(F[0, :3], T[0, :3]) and np.array_equal(F[0, 3:6], T[0, 4:7])
    assert np.array_equal(F[0, 6:9], T[0, 8:11]) and np.array_equal(F[0, 9:12], T[0, 12:15])
    assert abs(F[0, 12] - (T[0, 2] - T[0, 1])) < 1e-12 and abs(F[0, 13] - (T[0, 3] - T[0, 2])) < 1e-12
    G = R2.three_event(T, (1, 2, 3))
    assert np.array_equal(G[0, :3], T[0, 1:4]) and abs(G[0, 14] - np.std(T[0, 1:4])) < 1e-12


def test_bool_to_segments_and_mask():
    on = np.zeros(100, bool)
    on[10:14] = True            # 4 帧 → 丢弃（< 12）
    on[30:50] = True            # 20 帧
    on[54:80] = True            # 间隔 4 帧 → 合并
    segs = R2.bool_to_segments(on, min_len=12, merge_gap=12)
    assert segs == [[30, 80]], segs
    m = R2.frames_mask(segs, 100)
    assert m.sum() == 50 and not m[29] and m[30] and m[79] and not m[80]
    assert R2.bool_to_segments(np.ones(30, bool), 5, 3) == [[0, 30]]     # 末尾仍在段内


def test_voiced_mask_128():
    segs = [[100, 200]]                       # 1.00–2.00 s
    m = R2.voiced_mask_128(segs)
    assert m.shape == (512,) and m[128] and m[255] and not m[127] and not m[256]
    md = R2.voiced_mask_128(segs, dil=13)     # 约 100 ms 膨胀
    assert md[115] and md[268] and not md[114] and not md[269]


def test_corr_trials_matches_numpy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 3, 200))
    e = rng.normal(size=(5, 200))
    r = R2.corr_trials(a, e)
    assert r.shape == (5, 3)
    for i in range(5):
        for c in range(3):
            assert abs(r[i, c] - np.corrcoef(a[i, c], e[i])[0, 1]) < 1e-10
    assert np.allclose(R2.corr_trials(e[:, None, :], e)[:, 0], 1.0)


def test_peak_props_fwhm():
    x = np.zeros(101)
    x[40:61] = 1.0                      # 平顶 21 个采样 → 半高宽 = 20 个采样间隔
    amp, j, fwhm = R2.peak_props(x, fs=128)
    assert amp == 1.0 and j == 40 and abs(fwhm - 20 / 128 * 1000) < 1e-9
    g = np.exp(-np.linspace(-3, 3, 301) ** 2)       # exp(−u²)：σ = 50/√2 个采样 → FWHM = 2.355σ ≈ 83
    _, j, fwhm = R2.peak_props(g, fs=1000)
    assert j == 150 and abs(fwhm - 2.3548 * 50 / np.sqrt(2)) < 3.0, fwhm


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
