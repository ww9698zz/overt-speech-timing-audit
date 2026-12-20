# -*- coding: utf-8 -*-
"""UNER imagined-speech 数据集 I/O 与完整性断言（Phase 0）。

数据布局（官方 Pressel Coretto et al. 2017, SPIE 10160:1016002）：
  <root>/Sxx/Sxx_EEG.mat : 变量 EEG, 形状 (N, 24579), double
      cols 0..24575 : 6 通道 x 4096 采样点，顺序 F3, F4, C3, C4, P3, P4（每 trial 4 s @1024 Hz）
      col  24576    : mode     1=想象(imagined), 2=发音(pronounced)
      col  24577    : stimulus 1..5 元音(A,E,I,O,U); 6..11 命令词
                      (6=arriba 上, 7=abajo 下, 8=adelante 前, 9=atras 后,
                       10=derecha 右, 11=izquierda 左)
      col  24578    : artifact 1/2（眨眼伪迹标记；两种编码方向在 P0 用数量核对判定）
  <root>/Sxx/Sxx_Audio.mat : 发音模式的单通道音频（主实验不用，仅肌电对照）

本模块只读原始数据；所有划分/归一化在 src/splits.py 与管线中完成。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat

REPO_ROOT = Path(__file__).resolve().parents[1]
N_COL = 24579
IDX_MODE = 24576          # 0-based
IDX_STIM = 24577
IDX_BLINK = 24578
STIM_WORDS = list(range(6, 12))          # 6..11 命令词
CHANNEL_ORDER = ("F3", "F4", "C3", "C4", "P3", "P4")
WORD_NAMES = {
    6: "arriba", 7: "abajo", 8: "adelante",
    9: "atras", 10: "derecha", 11: "izquierda",
}
SUBJECTS = [f"S{i:02d}" for i in range(1, 16)]

# 无眨眼想象命令词试次的逐被试数量（合计 2852）
DOCUMENTED_COUNTS = {
    "S01": 132, "S02": 225, "S03": 192, "S04": 230, "S05": 159,
    "S06": 89,  "S07": 228, "S08": 225, "S09": 226, "S10": 208,
    "S11": 198, "S12": 163, "S13": 224, "S14": 172, "S15": 181,
}
# 数据集论文 Table 4 的想象命令词 trial 总数（soft expectation）
PAPER_IMAGINED_TOTALS = {
    "S01": 304, "S02": 261, "S03": 278, "S04": 263, "S05": 242,
    "S06": 256, "S07": 252, "S08": 278, "S09": 270, "S10": 268,
    "S11": 278, "S12": 272, "S13": 264, "S14": 284, "S15": 255,
}


def data_root() -> Path:
    cfg = json.loads((REPO_ROOT / "data" / "paths.json").read_text(encoding="utf-8"))
    return Path(cfg["data_root"])


def subject_eeg_path(s: str) -> Path:
    return data_root() / s / f"{s}_EEG.mat"


def load_subject_eeg(s: str) -> np.ndarray:
    """返回 (N, 24579) float64。只读。"""
    p = subject_eeg_path(s)
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}")
    out = loadmat(p)
    if "EEG" not in out:
        raise KeyError(f"{p} 中没有变量 EEG；实际变量: {sorted(k for k in out if not k.startswith('__'))}")
    eeg = np.asarray(out["EEG"])
    if eeg.ndim != 2 or eeg.shape[1] != N_COL:
        raise ValueError(f"{p} EEG 形状 {eeg.shape}，期望 (*, {N_COL})")
    return eeg


def extract_imagined_commands(eeg: np.ndarray, blink_value: int = 1):
    """按筛选规则抽取想象命令词 trial。

    返回 (X, meta)：X (n, 6, 4096) float32；meta 含 labels(1..6)、stim、blink、row_idx。
    labels 编码：arriba=1, abajo=2, adelante=3, atras=4,
    derecha=5, izquierda=6（按 stim 6..11 顺序重编）。
    """
    rows = np.where((eeg[:, IDX_MODE] == 1)
                    & np.isin(eeg[:, IDX_STIM], STIM_WORDS)
                    & (eeg[:, IDX_BLINK] == blink_value))[0]
    stim = eeg[rows, IDX_STIM].astype(int)
    labels = stim - 5                      # 6..11 -> 1..6
    X = eeg[np.ix_(rows, range(24576))].astype(np.float32).reshape(len(rows), 6, 4096)
    meta = {
        "labels": labels,
        "stim": stim,
        "blink": eeg[rows, IDX_BLINK].astype(int),
        "row_idx": rows,
    }
    return X, meta


def verify_dataset(verbose: bool = True) -> dict:
    """Phase 0 断言全集。返回逐被试统计；硬错误抛异常。"""
    report = {}
    print(f"数据根目录: {data_root()}")
    for s in SUBJECTS:
        p = subject_eeg_path(s)
        assert p.exists(), f"缺少 {p}"
        info = whosmat(p)
        names = {n: tuple(shape) for n, shape, _ in info}
        assert "EEG" in names, f"{s}: 无 EEG 变量"
        eeg = load_subject_eeg(s)
        n_rows = eeg.shape[0]
        mode = eeg[:, IDX_MODE]
        stim = eeg[:, IDX_STIM]
        blink = eeg[:, IDX_BLINK]
        # 标签列取值域断言
        assert set(np.unique(mode)).issubset({1.0, 2.0}), f"{s}: mode 取值异常 {set(np.unique(mode))}"
        assert set(np.unique(stim)).issubset(set(range(1, 12))), f"{s}: stimulus 取值异常"
        assert set(np.unique(blink)).issubset({1.0, 2.0}), f"{s}: artifact 取值异常 {set(np.unique(blink))}"
        n_imag_cmd = int(np.sum((mode == 1) & np.isin(stim, STIM_WORDS)))
        n_b1 = int(np.sum((mode == 1) & np.isin(stim, STIM_WORDS) & (blink == 1)))
        n_b2 = int(np.sum((mode == 1) & np.isin(stim, STIM_WORDS) & (blink == 2)))
        doc = DOCUMENTED_COUNTS[s]
        pap = PAPER_IMAGINED_TOTALS[s]
        report[s] = dict(rows=n_rows, imagined_cmd=n_imag_cmd,
                         blink1=n_b1, blink2=n_b2,
                         match_doc_blink1=(n_b1 == doc),
                         match_doc_blink2=(n_b2 == doc),
                         match_paper_total=(n_imag_cmd == pap),
                         paper_total=pap, documented=doc)
        if verbose:
            flag = "OK " if (n_b1 == doc or n_b2 == doc) else "???"
            print(f"{s}: rows={n_rows:4d}  想象命令词={n_imag_cmd:3d} (论文表4={pap})  "
                  f"blink==1:{n_b1:3d}  blink==2:{n_b2:3d}  "
                  f"已发表样本量={doc:3d}  [{flag}]")
    total_b1 = sum(r["blink1"] for r in report.values())
    total_b2 = sum(r["blink2"] for r in report.values())
    print(f"\n合计: blink==1 → {total_b1}, blink==2 → {total_b2}, 已发表总量 = 2852")
    return report


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_dataset()
    else:
        print(__doc__)
