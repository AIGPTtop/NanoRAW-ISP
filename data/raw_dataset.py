"""物理 RAW 域动态训练与严格隔离验证集构造模块。

训练集：DIV2K_valid_HR 前 80 张 (0801~0880) + 本地 2000 张 ILSVRC2012 自然图像
验证集：DIV2K_valid_HR 后 20 张 (0881~0900)，严格隔离绝不重叠
"""

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data.unprocess import (
    ensure_even_hw,
    unprocess_srgb_to_raw,
    add_poisson_gaussian_noise,
    pack_rggb,
)

# 预设 4 档标准 ISO 物理噪声参数（含训练范围外 OOD 极暗光场景）
ISO_PRESETS: Dict[str, Tuple[float, float]] = {
    "low": (0.001, 0.0003),
    "mid": (0.004, 0.0012),
    "high": (0.010, 0.0035),
    "ood_extreme": (0.018, 0.0060),
}


def _load_rgb_u8(path: Path) -> np.ndarray:
    """读取图像并转换为 RGB uint8。"""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _random_crop_and_augment(
    img_rgb: np.ndarray,
    patch_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """随机裁切指定偶数尺寸 Patch 并进行随机翻转/90°旋转增强。"""
    h, w, _ = img_rgb.shape
    if h < patch_size or w < patch_size:
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        img_rgb = cv2.copyMakeBorder(
            img_rgb,
            0,
            pad_h,
            0,
            pad_w,
            borderType=cv2.BORDER_REFLECT_101,
        )
        h, w, _ = img_rgb.shape

    y0 = int(rng.integers(0, h - patch_size + 1)) if h > patch_size else 0
    x0 = int(rng.integers(0, w - patch_size + 1)) if w > patch_size else 0
    patch = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]

    # 随机翻转与旋转 (保持 4 像素几何变换不变性)
    if rng.random() < 0.5:
        patch = np.fliplr(patch)
    if rng.random() < 0.5:
        patch = np.flipud(patch)
    k = int(rng.integers(0, 4))
    if k > 0:
        patch = np.rot90(patch, k=k)

    return ensure_even_hw(np.ascontiguousarray(patch))


def resolve_div2k_root() -> Path:
    """解析 DIV2K 数据集根目录，优先读取环境变量 DIV2K_DIR，否则自动探测项目内或上级 datasets/DIV2K。"""
    env_dir = os.environ.get("DIV2K_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    proj_root = Path(__file__).resolve().parents[1]
    for cand in (proj_root / "datasets/DIV2K", proj_root.parent / "datasets/DIV2K"):
        if cand.exists():
            return cand
    return proj_root.parent / "datasets/DIV2K"


class RAWTrainDataset(Dataset):
    """动态在线合成物理 RGGB RAW 与泊松-高斯噪声的训练集。"""

    def __init__(
        self,
        div2k_dir: Optional[str] = None,
        extra_dir: Optional[str] = None,
        patch_size: int = 256,
        div2k_repeat: int = 15,
        max_extra: int = 1200,
        shot_range: Tuple[float, float] = (0.0005, 0.012),
        read_range: Tuple[float, float] = (0.0001, 0.004),
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size - (patch_size % 2)
        self.shot_range = shot_range
        self.read_range = read_range
        self.base_seed = seed

        if div2k_dir is None:
            div2k_dir = str(resolve_div2k_root() / "DIV2K_valid_HR")
        if extra_dir is None:
            extra_dir = os.environ.get("EXTRA_IMG_DIR", "")

        div2k_paths = sorted(Path(div2k_dir).glob("*.png"))
        assert len(div2k_paths) >= 100, f"DIV2K 验证集图像不足 100 张: {len(div2k_paths)}"
        # 严格取前 80 张 (0801~0880) 作为训练用 2K 源图并预加载到内存加速裁切
        self.div2k_train_paths = div2k_paths[:80]
        self.div2k_cache: List[np.ndarray] = [_load_rgb_u8(p) for p in self.div2k_train_paths]

        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        extra_paths = sorted([p for p in Path(extra_dir).iterdir() if p.suffix.lower() in exts]) if Path(extra_dir).exists() else []
        if max_extra > 0 and len(extra_paths) > max_extra:
            extra_paths = extra_paths[:max_extra]
        self.extra_paths = extra_paths

        # 构造索引列表: (source_type, idx_in_source), source_type=0 为 DIV2K 缓存，1 为额外目录
        self.samples: List[Tuple[int, int]] = []
        for _ in range(div2k_repeat):
            for i in range(len(self.div2k_cache)):
                self.samples.append((0, i))
        for j in range(len(self.extra_paths)):
            self.samples.append((1, j))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        # 使用随机种子确保每轮采样不同随机裁剪与噪声等级
        rng = np.random.default_rng()

        src_type, src_idx = self.samples[idx]
        if src_type == 0:
            img_rgb = self.div2k_cache[src_idx]
        else:
            img_rgb = _load_rgb_u8(self.extra_paths[src_idx])

        patch = _random_crop_and_augment(img_rgb, self.patch_size, rng)

        # 1. 物理逆 ISP 合成干净线性 RGGB RAW
        clean_raw_01, _, _ = unprocess_srgb_to_raw(patch, use_inv_tone=True, rng=rng)

        # 2. 对数均匀采样散粒噪声与读出噪声，覆盖低/中/高 ISO
        log_shot = rng.uniform(math.log(self.shot_range[0]), math.log(self.shot_range[1]))
        log_read = rng.uniform(math.log(self.read_range[0]), math.log(self.read_range[1]))
        shot_noise = float(math.exp(log_shot))
        read_noise = float(math.exp(log_read))

        noisy_raw_01, noise_map = add_poisson_gaussian_noise(
            clean_raw_01,
            shot_noise=shot_noise,
            read_noise=read_noise,
            rng=rng,
        )

        # 3. 打包为 4 通道 RGGB 张量 (4, H/2, W/2)
        noisy_4ch = torch.from_numpy(pack_rggb(noisy_raw_01))
        clean_4ch = torch.from_numpy(pack_rggb(clean_raw_01))
        noise_map_4ch = torch.from_numpy(pack_rggb(noise_map))

        return {
            "noisy": noisy_4ch,
            "clean": clean_4ch,
            "noise_map": noise_map_4ch,
        }


class RAWValDataset(Dataset):
    """严格隔离的 20 张 DIV2K 验证集 (0881~0900)，使用固定种子生成可复现测试样本。"""

    def __init__(
        self,
        div2k_dir: Optional[str] = None,
        crop_size: int = 512,
        iso_level: str = "high",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if div2k_dir is None:
            div2k_dir = str(resolve_div2k_root() / "DIV2K_valid_HR")
        assert iso_level in ISO_PRESETS, f"未知 ISO 档位: {iso_level}，可选 {list(ISO_PRESETS.keys())}"
        self.crop_size = crop_size - (crop_size % 2)
        self.iso_level = iso_level
        self.shot_noise, self.read_noise = ISO_PRESETS[iso_level]

        if div2k_dir is None:
            div2k_dir = str(resolve_div2k_root() / "DIV2K_valid_HR")
        if extra_dir is None:
            extra_dir = os.environ.get("EXTRA_IMG_DIR", "")

        div2k_paths = sorted(Path(div2k_dir).glob("*.png"))
        assert len(div2k_paths) >= 100, f"DIV2K 验证集图像不足 100 张: {len(div2k_paths)}"
        # 严格取后 20 张 (0881~0900)
        self.val_paths = div2k_paths[80:100]

        self.cached_items: List[Dict] = []
        for idx, p in enumerate(self.val_paths):
            rng = np.random.default_rng(seed + idx * 131)
            rgb = _load_rgb_u8(p)
            h, w, _ = rgb.shape
            ch = min(h - (h % 2), self.crop_size)
            cw = min(w - (w % 2), self.crop_size)
            y0 = (h - ch) // 2
            x0 = (w - cw) // 2
            crop_rgb = ensure_even_hw(np.ascontiguousarray(rgb[y0 : y0 + ch, x0 : x0 + cw]))

            clean_raw_01, _, meta = unprocess_srgb_to_raw(crop_rgb, use_inv_tone=True, rng=rng)
            noisy_raw_01, noise_map = add_poisson_gaussian_noise(
                clean_raw_01,
                shot_noise=self.shot_noise,
                read_noise=self.read_noise,
                rng=rng,
            )
            self.cached_items.append(
                {
                    "name": p.name,
                    "rgb_gt": crop_rgb,
                    "noisy": torch.from_numpy(pack_rggb(noisy_raw_01)),
                    "clean": torch.from_numpy(pack_rggb(clean_raw_01)),
                    "noise_map": torch.from_numpy(pack_rggb(noise_map)),
                    "clean_raw_01": clean_raw_01,
                    "noisy_raw_01": noisy_raw_01,
                    "meta": meta,
                }
            )

    def __len__(self) -> int:
        return len(self.cached_items)

    def __getitem__(self, idx: int) -> Dict:
        return self.cached_items[idx]


class DIV2KPatchTrainDataset(Dataset):
    """基于 DIV2K 9600 个无压缩 2K Patch 内存映射缓存的高速物理 RAW 训练集。"""

    def __init__(
        self,
        npy_path: Optional[str] = None,
        samples_per_epoch: int = 3200,
        shot_range: Tuple[float, float] = (0.0005, 0.012),
        read_range: Tuple[float, float] = (0.0001, 0.004),
    ) -> None:
        super().__init__()
        if npy_path is None:
            npy_path = str(resolve_div2k_root() / "div2k_train_patches_9600.npy")
        self.npy_path = npy_path
        self.samples_per_epoch = int(samples_per_epoch)
        self.shot_range = shot_range
        self.read_range = read_range
        self.patches = np.load(npy_path, mmap_mode="r")
        self.num_patches = len(self.patches)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng()
        p_idx = int(rng.integers(0, self.num_patches))
        patch = np.array(self.patches[p_idx], copy=True)

        if rng.random() < 0.5:
            patch = np.fliplr(patch)
        if rng.random() < 0.5:
            patch = np.flipud(patch)
        k = int(rng.integers(0, 4))
        if k > 0:
            patch = np.rot90(patch, k=k)
        patch = ensure_even_hw(np.ascontiguousarray(patch))

        clean_raw_01, _, _ = unprocess_srgb_to_raw(patch, use_inv_tone=True, rng=rng)

        log_shot = rng.uniform(math.log(self.shot_range[0]), math.log(self.shot_range[1]))
        log_read = rng.uniform(math.log(self.read_range[0]), math.log(self.read_range[1]))
        shot_noise = float(math.exp(log_shot))
        read_noise = float(math.exp(log_read))

        noisy_raw_01, noise_map = add_poisson_gaussian_noise(
            clean_raw_01,
            shot_noise=shot_noise,
            read_noise=read_noise,
            rng=rng,
        )

        return {
            "noisy": torch.from_numpy(pack_rggb(noisy_raw_01)),
            "clean": torch.from_numpy(pack_rggb(clean_raw_01)),
            "noise_map": torch.from_numpy(pack_rggb(noise_map)),
        }
