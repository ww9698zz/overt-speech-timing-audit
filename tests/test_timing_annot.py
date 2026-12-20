# -*- coding: utf-8 -*-
"""timing_study 的 T0 标注函数单测（合成信号，不需要数据）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from timing_study import detect_segments, env_db, window_stats, trial_features, block_perm_null  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def test_env_db():
    fs = 44100
    t = np.arange(4 * fs) / fs
    a = np.zeros((1, 4 * fs))
    a[0, int(1.0 * fs):int(2.0 * fs)] = np.sin(2 * np.pi * 200 * t[:int(1.0 * fs)]) * 0.1
    db = env_db(a)
    assert db.shape == (1, 400)
    floor = np.median(db[0, :60])
    assert floor < -40, floor
    assert db[0, 150] > floor + 5, "发声段应高于阈值"


def test_detect_segments_hysteresis():
    db = np.full(400, -60.0)
    db[100:150] = -45.0      # 一段 0.5 s
    db[200:202] = -45.0      # 20 ms 的短脉冲，应被丢弃
    db[250:300] = -56.0      # 介于结束阈值(-57)与起始阈值(-55)之间：不应开新段
    segs = detect_segments(db, floor=-60.0)
    assert len(segs) == 1 and abs(segs[0][0] * 0.01 - 1.0) < 0.02 and abs(segs[0][1] * 0.01 - 1.5) < 0.02, segs


def test_detect_segments_merge():
    db = np.full(400, -60.0)
    db[100:140] = -40.0
    db[142:180] = -40.0      # 20 ms 间隔，应合并
    segs = detect_segments(db, floor=-60.0)
    assert len(segs) == 1 and abs((segs[0][1] - segs[0][0]) * 0.01 - 0.8) < 0.03, segs


def test_window_stats():
    segs = [[105, 145], [178, 220], [255, 290], [330, 375]]   # 4 遍，单位 10 ms
    w = window_stats(segs, 0.70, 1.75)
    assert abs(w["on"] - 1.05) < 0.02 and abs(w["off"] - 1.45) < 0.03 and abs(w["dur"] - 0.40) < 0.05
    assert w["nseg"] == 1
    # 窗内只有上一遍延续进来的尾巴、没有新开始的发声段：on 回退为窗的裁剪边，dur 只算尾巴
    segs2 = [[60, 90], [178, 220]]
    w2 = window_stats(segs2, 0.70, 1.75)
    assert abs(w2["on"] - 0.70) < 0.02 and abs(w2["dur"] - 0.20) < 0.03 and w2["nseg"] == 1, w2
    empty = window_stats([[10, 20]], 0.70, 1.75)
    assert empty["nseg"] == 0 and empty["dur"] == 0.0


def test_trial_features_flags():
    segs = [[105, 145], [178, 220], [255, 290]]                # 只有 3 遍有发声
    f = trial_features(segs, "word")
    assert f["n_win_voiced"] == 3 and f["flag_word"] == "", f["flag_word"]
    segs2 = [[40, 80], [178, 220], [255, 290], [330, 375]]     # 第一遍 0.4 s 就开始：早
    f2 = trial_features(segs2, "word")
    assert "early" in f2["flag_word"]


def test_block_perm_keeps_counts():
    y = np.tile(np.repeat(np.arange(6), 5), 10)       # 10 轮循环，每类每轮 1 块；任何 2 轮都含全部 6 类
    F = np.random.default_rng(0).normal(size=(len(y), 6))
    rows = np.arange(len(y))
    n = len(y)
    splits = [(np.setdiff1d(np.arange(n), np.arange(i * 60, (i + 1) * 60)), np.arange(i * 60, (i + 1) * 60))
              for i in range(5)]                       # 完整 5 折
    null = block_perm_null(F, y, rows, splits, name="lr", n_perm=5)
    assert len(null) == 5 and np.all((null > 0) & (null <= 1))


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
