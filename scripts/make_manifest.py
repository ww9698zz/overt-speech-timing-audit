# -*- coding: utf-8 -*-
"""为本地数据副本生成 SHA256 清单（Phase 0：防止静默损坏 / 固定数据版本）。

覆盖：S01-S15 的 EEG/Audio .mat + 关键派生矩阵（2852 行的全量特征与标签来源）。
用法：python scripts/make_manifest.py   （输出 data/manifest.sha256，追加式去重）
"""
import hashlib
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from io_uner import data_root, SUBJECTS  # noqa: E402

DERIVED = [
    "DATA.mat", "data_filter.mat",
    "6_channel_filter_DATA.mat",
    "6_channel_filter_DWTfeature.mat", "6_channel_filter_EMDfeature.mat",
    "6_channel_filter_EMD_DWTfeature.mat",
    "mix_random_DWT_feature.mat", "mix_random_DWT-EMD_feature.mat",
]


def sha256(path: Path, buf_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    root = data_root()
    files = []
    for s in SUBJECTS:
        files += [Path(s) / f"{s}_EEG.mat", Path(s) / f"{s}_Audio.mat"]
    files += [Path(f) for f in DERIVED]
    entries = []
    t0 = time.time()
    for rel in files:
        p = root / rel
        if not p.exists():
            print(f"[MISSING] {rel}", file=sys.stderr)
            continue
        digest = sha256(p)
        size = p.stat().st_size
        entries.append((str(rel).replace("\\", "/"), str(size), digest))
        print(f"{digest}  {size:>12d}  {rel}")
    out = REPO_ROOT / "data" / "manifest.sha256"
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "root": str(root), "files": entries},
                           ensure_ascii=False, indent=1))
    print(f"\n{len(entries)} 个文件已写入 {out}  (耗时 {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
