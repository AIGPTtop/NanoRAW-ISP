"""将 DIV2K_train_HR 800 张 2K 无压缩图像预处理为 9600 个 256x256 Patch 内存映射缓存。"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.raw_dataset import resolve_div2k_root


PATCH_SIZE = 256
_DIV2K_ROOT = resolve_div2k_root()
SRC_DIR = _DIV2K_ROOT / "DIV2K_train_HR"
OUT_PATH = _DIV2K_ROOT / "div2k_train_patches_9600.npy"


def extract_12_patches(img_path: Path) -> List[np.ndarray]:
    """从单张 2K 图像中按网格均匀裁切 12 个 256x256 RGB Patch。"""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"无法读取图像: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    if h < PATCH_SIZE or w < PATCH_SIZE:
        rgb = cv2.copyMakeBorder(
            rgb,
            0,
            max(0, PATCH_SIZE - h),
            0,
            max(0, PATCH_SIZE - w),
            borderType=cv2.BORDER_REFLECT_101,
        )
        h, w, _ = rgb.shape

    rows, cols = (4, 3) if h >= w else (3, 4)
    ys = np.linspace(0, h - PATCH_SIZE, rows, dtype=int)
    xs = np.linspace(0, w - PATCH_SIZE, cols, dtype=int)

    patches: List[np.ndarray] = []
    for y in ys:
        for x in xs:
            patches.append(np.ascontiguousarray(rgb[y : y + PATCH_SIZE, x : x + PATCH_SIZE]))
    return patches


def main() -> None:
    paths = sorted(SRC_DIR.glob("*.png"))
    assert len(paths) == 800, f"期望 800 张 DIV2K 训练图，实际找到 {len(paths)} 张"

    all_patches = np.empty((len(paths) * 12, PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
    idx = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for patch_list in ex.map(extract_12_patches, paths, chunksize=16):
            for p in patch_list:
                all_patches[idx] = p
                idx += 1

    assert idx == 9600, f"Patch 数量不匹配: {idx}"
    # 校验无全黑/异常块
    means = all_patches.reshape(9600, -1).mean(axis=1)
    assert np.all(np.isfinite(means)) and np.sum(means < 1.0) < 50, "检测到异常全黑 Patch"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH, all_patches)
    size_gb = OUT_PATH.stat().st_size / (1024**3)
    print(f"[Done] 已生成 {OUT_PATH} | shape={all_patches.shape} | size={size_gb:.2f} GB")


if __name__ == "__main__":
    main()
