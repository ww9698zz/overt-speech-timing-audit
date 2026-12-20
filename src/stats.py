# -*- coding: utf-8 -*-
"""统计件套（研究方案 §4.5）。

- 二项精确检验（双侧，p0=1/6）
- 标签打乱零分布（n_perms 次重跑 CV）
- trial 级 bootstrap 95% CI
- BH-FDR 多重校正
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

CHANCE = 1.0 / 6.0


def binomial_p(k: int, n: int, p0: float = CHANCE) -> float:
    """汇总正确数 k / 总数 n 的双侧精确二项检验。"""
    if n == 0:
        return 1.0
    return float(binomtest(int(k), int(n), p0, alternative="two-sided").pvalue)


def binomial_threshold(n: int, alpha: float = 0.05, p0: float = CHANCE) -> float:
    """【已停用于推断，仅为复现早期结果保留】n 个试次中需要达到的最低正确率（单侧 α）才显著高于随机。

    更正说明：原说明写“双侧”有误，这里是单侧上尾；并且该阈值针对“正确试次比例”，不适用于平衡准确率
    （六类召回率的平均，其零分布取决于每名被试的类别与时间块结构）。显著性判断改用每名被试自己的
    块内置换零分布，见 scripts/revision_r3.py（one_null、wb_perm）。函数体未改动。
    """
    from scipy.stats import binom
    k = int(binom.isf(alpha, n, p0))  # 最小 k 使 P(X>=k)<=alpha（单侧上尾）
    return k / n


def bootstrap_ci(correct_by_trial: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """对 trial 级 0/1 正确向量做 bootstrap，返回 (lo, hi) 95% 百分位区间。"""
    rng = np.random.default_rng(seed)
    v = np.asarray(correct_by_trial, dtype=float)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def shuffle_null(F, y, splits_factory, n_perms: int = 100, seed: int = 0,
                 fit_score=None):
    """标签打乱零分布。splits_factory(F, y) 返回 [(tr, te)]；fit_score(tr, te, y) 返回 acc。

    返回 null 均值准确率数组。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    nulls = []
    for i in range(n_perms):
        yp = rng.permutation(y)
        splits = splits_factory(F, yp)
        accs = [fit_score(tr, te, yp) for tr, te in splits]
        nulls.append(float(np.mean(accs)))
    return np.array(nulls)


def shuffle_p(obs: float, nulls: np.ndarray) -> float:
    """(1 + #null>=obs) / (1 + n_perms)。"""
    return float((1 + np.sum(nulls >= obs)) / (1 + len(nulls)))


def benjamini_hochberg(pvals) -> np.ndarray:
    """BH-FDR 校正。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


def sign_test(x):
    """跨被试符号检验（H0: 中位数=0，双侧），Wilcoxon 不带零修正的简化版。"""
    from scipy.stats import binomtest
    x = np.asarray(x, dtype=float)
    pos = int(np.sum(x > 0))
    n = int(np.sum(x != 0))
    return float(binomtest(pos, n, 0.5, alternative="two-sided").pvalue) if n else 1.0
