"""ISP 可调参数安全边界、Tool-Calling Schema 与快速增量渲染环境。"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agent_tuner.iqa_diag import diagnose_image_quality
from traditional_isp.pipeline import (
    apply_ccm,
    apply_srgb_gamma,
    awb_apply_gains,
    sharpen_usm,
    tone_mapping_aces,
)

DEFAULT_CCM = np.array(
    [
        [1.50, -0.35, -0.15],
        [-0.20, 1.45, -0.25],
        [-0.05, -0.35, 1.40],
    ],
    dtype=np.float32,
)


# 5 个核心 ISP 后处理参数的安全调节边界
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "exposure_gain": (0.40, 3.50),
    "awb_r_gain": (0.50, 3.00),
    "awb_b_gain": (0.50, 3.00),
    "tone_contrast": (0.60, 1.80),
    "sharpen_amount": (0.00, 1.20),
}

DEFAULT_ISP_PARAMS: Dict[str, float] = {
    "exposure_gain": 1.00,
    "awb_r_gain": 1.00,
    "awb_b_gain": 1.00,
    "tone_contrast": 1.05,
    "sharpen_amount": 0.35,
}

# 供 OpenAI-Compatible VLM Function/Tool Calling 使用的标准 Schema
ISP_TOOL_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "adjust_isp_params",
            "description": (
                "调整传统 ISP 后端颜色与色调参数以修复图像曝光、白平衡、对比度及锐化问题。"
                "所有参数将被自动限幅在安全物理边界内。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exposure_gain": {
                        "type": "number",
                        "description": "曝光增益，范围 [0.4, 3.5]。偏暗时增大，过曝时减小。",
                    },
                    "awb_r_gain": {
                        "type": "number",
                        "description": "红通道白平衡增益，范围 [0.5, 3.0]。画面偏青缺红时增大。",
                    },
                    "awb_b_gain": {
                        "type": "number",
                        "description": "蓝通道白平衡增益，范围 [0.5, 3.0]。画面偏黄缺蓝时增大。",
                    },
                    "tone_contrast": {
                        "type": "number",
                        "description": "ACES 色调映射对比度指数，范围 [0.6, 1.8]。画面发灰时增大，高光或暗部溢出时减小。",
                    },
                    "sharpen_amount": {
                        "type": "number",
                        "description": "sRGB USM 锐化强度，范围 [0.0, 1.2]。偏软时增大，有过锐振铃或噪点时减小。",
                    },
                    "reason": {
                        "type": "string",
                        "description": "简述本轮调参的物理依据与预期改善方向。",
                    },
                },
                "required": [
                    "exposure_gain",
                    "awb_r_gain",
                    "awb_b_gain",
                    "tone_contrast",
                    "sharpen_amount",
                    "reason",
                ],
            },
        },
    }
]


def clamp_isp_params(params: Dict[str, float]) -> Dict[str, float]:
    """将输入参数字典按 PARAM_BOUNDS 安全限幅并返回浮点副本。"""
    clamped: Dict[str, float] = {}
    for k, (lo, hi) in PARAM_BOUNDS.items():
        val = float(params.get(k, DEFAULT_ISP_PARAMS[k]))
        clamped[k] = round(float(np.clip(val, lo, hi)), 4)
    return clamped


class ISPToolEnv:
    """
    ISP 参数调优执行环境。
    缓存去噪与 Demosaic 后的线性相机域 RGB（rgb_cam），使每轮闭环调参仅重跑
    AWB -> CCM -> ACES ToneMapping -> sRGB Gamma -> USM Sharpen，大幅加速闭环迭代。
    """

    def __init__(
        self,
        rgb_cam: np.ndarray,
        ccm: Optional[np.ndarray] = None,
        init_params: Optional[Dict[str, float]] = None,
    ) -> None:
        self.rgb_cam = np.clip(rgb_cam.astype(np.float32), 0.0, 1.0)
        self.ccm = DEFAULT_CCM.copy() if ccm is None else np.asarray(ccm, dtype=np.float32)
        base = dict(DEFAULT_ISP_PARAMS)
        if init_params:
            base.update(init_params)
        self.current_params = clamp_isp_params(base)
        self.history: List[Dict[str, Any]] = []

    def render(self, params: Optional[Dict[str, float]] = None) -> np.ndarray:
        """按指定参数执行快速后端渲染，输出 [0, 1] float32 sRGB 图像。"""
        p = self.current_params if params is None else clamp_isp_params(params)
        rgb_awb = awb_apply_gains(self.rgb_cam, r_gain=p["awb_r_gain"], b_gain=p["awb_b_gain"], rgb_gain=1.0)
        rgb_ccm = apply_ccm(rgb_awb, self.ccm)
        rgb_tm = tone_mapping_aces(rgb_ccm, exposure_gain=p["exposure_gain"], contrast=p["tone_contrast"])
        rgb_srgb = apply_srgb_gamma(rgb_tm)
        if p["sharpen_amount"] > 1e-4:
            rgb_out = sharpen_usm(rgb_srgb, amount=p["sharpen_amount"], sigma=1.0)
        else:
            rgb_out = rgb_srgb
        return np.clip(rgb_out.astype(np.float32), 0.0, 1.0)

    def evaluate(self, params: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """渲染图像并运行 NR-IQA 诊断，返回 (rgb_srgb, diag)。"""
        rgb_srgb = self.render(params)
        diag = diagnose_image_quality(rgb_srgb)
        return rgb_srgb, diag

    def step(self, params_update: Dict[str, float]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """应用参数更新、重新渲染并诊断，记录历史。"""
        merged = dict(self.current_params)
        merged.update({k: v for k, v in params_update.items() if k in PARAM_BOUNDS})
        self.current_params = clamp_isp_params(merged)
        rgb_srgb, diag = self.evaluate(self.current_params)
        self.history.append({
            "params": dict(self.current_params),
            "diag": diag,
        })
        return rgb_srgb, diag

    def set_params(self, params: Dict[str, float]) -> None:
        """直接重置当前参数（用于 Best-State Rollback 护栏回滚）。"""
        self.current_params = clamp_isp_params(params)
