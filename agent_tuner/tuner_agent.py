"""Agentic ISP 多轮闭环自动调优器（支持 OpenAI-Compatible VLM 与确定性物理反馈双策略 + 最优回滚护栏）。"""

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from agent_tuner.isp_tools import (
    ISP_TOOL_SCHEMA,
    ISPToolEnv,
    clamp_isp_params,
)


@dataclass
class TuningStepRecord:
    """单轮闭环调优记录。"""

    round_idx: int
    params: Dict[str, float]
    score: float
    sub_scores: Dict[str, float]
    mean_luma: float
    awb_dev: float
    dynamic_range: float
    hf_noise_est: float
    issues: List[str]
    policy_used: str
    reason: str
    rolled_back: bool = False
    step_ms: float = 0.0


@dataclass
class TuningResult:
    """完整多轮调优输出。"""

    init_score: float
    best_score: float
    score_gain: float
    init_params: Dict[str, float]
    best_params: Dict[str, float]
    init_diag: Dict[str, Any]
    best_diag: Dict[str, Any]
    init_rgb: np.ndarray
    best_rgb: np.ndarray
    records: List[TuningStepRecord] = field(default_factory=list)
    total_ms: float = 0.0
    rollback_count: int = 0
    stop_reason: str = ""


class PhysicalFeedbackPolicy:
    """
    基于 3A / 动态范围 / 高频噪声统计的确定性物理阻尼反馈策略。
    支持 step_scale 衰减系数，在发生回滚后缩小步长以稳定收敛。
    """

    def __init__(self, target_luma: float = 0.44, target_dr: float = 0.62) -> None:
        self.target_luma = target_luma
        self.target_dr = target_dr

    def propose(
        self,
        cur_params: Dict[str, float],
        diag: Dict[str, Any],
        step_scale: float = 1.0,
    ) -> Tuple[Dict[str, float], str]:
        """根据当前 IQA 诊断生成下一步安全调参建议与物理解释。"""
        nxt = dict(cur_params)
        reasons: List[str] = []

        # 1. 曝光闭环控制（结合平均亮度与高光溢出抑制）
        mean_luma = max(0.05, float(diag["mean_luma"]))
        over_ratio = float(diag["over_exposed_ratio"])
        raw_exp_ratio = (self.target_luma / mean_luma) ** 0.78
        if over_ratio > 0.04 and raw_exp_ratio > 0.90:
            raw_exp_ratio = min(raw_exp_ratio, max(0.65, 0.94 - (over_ratio - 0.04) * 2.5))
            reasons.append(f"抑制高光溢出({over_ratio * 100:.1f}%)")
        elif abs(mean_luma - self.target_luma) > 0.03:
            direction = "提亮" if raw_exp_ratio > 1.0 else "压暗"
            reasons.append(f"AE {direction}(luma={mean_luma:.3f}->{self.target_luma:.2f})")

        raw_exp_ratio = float(np.clip(raw_exp_ratio, 0.55, 1.85))
        damped_exp_ratio = 1.0 + (raw_exp_ratio - 1.0) * 0.72 * step_scale
        nxt["exposure_gain"] = cur_params["exposure_gain"] * damped_exp_ratio

        # 2. AWB 灰世界阻尼反馈（利用 G 通道作为参考中性基准）
        mean_r = max(1e-4, float(diag["mean_r"]))
        mean_g = max(1e-4, float(diag["mean_g"]))
        mean_b = max(1e-4, float(diag["mean_b"]))

        r_ratio = float(np.clip((mean_g / mean_r) ** 0.75, 0.62, 1.60))
        b_ratio = float(np.clip((mean_g / mean_b) ** 0.75, 0.62, 1.60))
        damped_r_ratio = 1.0 + (r_ratio - 1.0) * 0.75 * step_scale
        damped_b_ratio = 1.0 + (b_ratio - 1.0) * 0.75 * step_scale

        nxt["awb_r_gain"] = cur_params["awb_r_gain"] * damped_r_ratio
        nxt["awb_b_gain"] = cur_params["awb_b_gain"] * damped_b_ratio
        if abs(r_ratio - 1.0) > 0.04 or abs(b_ratio - 1.0) > 0.04:
            reasons.append(f"AWB 增益修正(r×{damped_r_ratio:.2f}, b×{damped_b_ratio:.2f})")

        # 3. 对比度控制（基于 p95-p05 动态范围与过曝约束）
        dr = float(diag["dynamic_range"])
        contrast = cur_params["tone_contrast"]
        if over_ratio > 0.05 and contrast > 0.95:
            delta_c = -0.15 * step_scale
            reasons.append("适度降对比度保护高光")
        elif dr < 0.54:
            delta_c = min(0.28, (0.62 - dr) * 0.85) * step_scale
            reasons.append(f"增强对比度(DR={dr:.2f})")
        elif dr > 0.90:
            delta_c = -0.10 * step_scale
            reasons.append("微降对比度防止两端裁切")
        else:
            delta_c = 0.0
        nxt["tone_contrast"] = contrast + delta_c

        # 4. 锐化自适应控制（抑制高频振铃与边缘过冲，补偿过软细节）
        hf_noise = float(diag["hf_noise_est"])
        edge_overshoot = float(diag.get("edge_overshoot", 0.0))
        ten = float(diag["tenengrad"])
        sharp = cur_params["sharpen_amount"]
        if hf_noise > 0.024 or edge_overshoot > 0.26 or ten > 0.55 or sharp > 0.75:
            # 过锐或高频噪点/边缘过冲过高时回撤锐化到自然区间
            target_s = 0.35 if sharp > 0.65 else max(0.15, sharp - 0.15)
            nxt["sharpen_amount"] = sharp + (target_s - sharp) * 0.70 * step_scale
            reasons.append(f"回撤锐化抑制过冲(overshoot={edge_overshoot:.3f})")
        elif ten < 0.055 and hf_noise < 0.020:
            nxt["sharpen_amount"] = min(0.55, sharp + 0.14 * step_scale)
            reasons.append(f"温和补锐(ten={ten:.3f})")

        if not reasons:
            reasons.append("微调收敛精细优化")

        return clamp_isp_params(nxt), "；".join(reasons)


def _encode_rgb_to_base64_jpeg(rgb_srgb: np.ndarray, max_side: int = 512) -> str:
    """将 sRGB [0, 1] 图像缩放并编码为 JPEG Base64 字符串以供 VLM 调用。"""
    h, w = rgb_srgb.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        vis = cv2.resize(rgb_srgb, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        vis = rgb_srgb
    bgr_u8 = cv2.cvtColor(np.clip(vis * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _try_vlm_propose(
    rgb_srgb: np.ndarray,
    cur_params: Dict[str, float],
    diag: Dict[str, Any],
    model: Optional[str] = None,
    timeout_s: float = 20.0,
) -> Optional[Tuple[Dict[str, float], str]]:
    """
    若环境变量 OPENAI_API_KEY 存在，使用 Python 标准库 urllib.request 调用
    OpenAI-Compatible VLM Tool Calling 给出调参建议；若未配置或调用失败则返回 None。
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model_name = model or os.environ.get("NANORAW_VLM_MODEL", "gpt-4o-mini")

    b64_img = _encode_rgb_to_base64_jpeg(rgb_srgb)
    prompt_text = (
        f"当前 ISP 参数: {json.dumps(cur_params, ensure_ascii=False)}\n"
        f"当前 NR-IQA 诊断指标: score={diag['composite_score']}/100, "
        f"sub={diag['sub_scores']}, mean_luma={diag['mean_luma']}, "
        f"over={diag['over_exposed_ratio']}, rg_dev={diag['rg_deviation']}, "
        f"bg_dev={diag['bg_deviation']}, dr={diag['dynamic_range']}, "
        f"tenengrad={diag['tenengrad']}, hf_noise={diag['hf_noise_est']}\n"
        f"诊断问题: {'; '.join(diag['issues'])}\n"
        "请结合视觉观感与上述物理指标，调用 adjust_isp_params 给出下一轮优化参数。"
    )
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是资深手机/无人机影像 ISP 调优专家。"
                    "请通过 adjust_isp_params 工具谨慎调节 5 个 ISP 参数，避免单步过冲。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            },
        ],
        "tools": ISP_TOOL_SCHEMA,
        "tool_choice": {"type": "function", "function": {"name": "adjust_isp_params"}},
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        url=f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]["message"]
        tool_calls = choice.get("tool_calls", [])
        if not tool_calls:
            return None
        args = json.loads(tool_calls[0]["function"]["arguments"])
        reason = str(args.pop("reason", "VLM 视觉与物理联合调优"))
        return clamp_isp_params(args), reason
    except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError, TimeoutError, ValueError):
        return None


class AgenticISPTuner:
    """
    Agentic 多轮 ReAct ISP 闭环自动调优器。
    - mode="auto": 优先检测 OPENAI_API_KEY 调用 VLM，不可用时自动降级为 PhysicalFeedbackPolicy。
    - mode="vlm": 尝试调用 VLM，失败时同样安全回退 PhysicalFeedbackPolicy。
    - mode="physical": 纯本地确定性物理闭环（零外部网络依赖，毫秒级响应）。
    内置 Best-State Rollback 护栏：若单轮分数较历史最佳下降 > 0.5，立即回滚并衰减步长。
    """

    def __init__(
        self,
        mode: str = "auto",
        max_rounds: int = 5,
        target_score: float = 93.0,
        rollback_tol: float = 0.5,
        vlm_model: Optional[str] = None,
    ) -> None:
        self.mode = mode
        self.max_rounds = int(max_rounds)
        self.target_score = float(target_score)
        self.rollback_tol = float(rollback_tol)
        self.vlm_model = vlm_model
        self.physical_policy = PhysicalFeedbackPolicy()

    def _propose_action(
        self,
        rgb_srgb: np.ndarray,
        cur_params: Dict[str, float],
        diag: Dict[str, Any],
        step_scale: float,
    ) -> Tuple[Dict[str, float], str, str]:
        if self.mode in ("auto", "vlm") and step_scale >= 0.99:
            vlm_res = _try_vlm_propose(rgb_srgb, cur_params, diag, model=self.vlm_model)
            if vlm_res is not None:
                return vlm_res[0], vlm_res[1], "VLM-ToolCall"
        nxt, reason = self.physical_policy.propose(cur_params, diag, step_scale=step_scale)
        return nxt, reason, "PhysicalFeedbackPolicy"

    def tune(self, env: ISPToolEnv) -> TuningResult:
        """执行 Round 0 基线评估及最多 max_rounds 轮 Observe-Diagnose-Act-Verify 闭环调优。"""
        t_all0 = time.perf_counter()

        # Round 0：初始基线评估
        t0 = time.perf_counter()
        init_params = dict(env.current_params)
        init_rgb, init_diag = env.evaluate(init_params)
        r0_ms = (time.perf_counter() - t0) * 1000.0

        best_score = float(init_diag["composite_score"])
        best_params = dict(init_params)
        best_diag = dict(init_diag)
        best_rgb = init_rgb.copy()

        records: List[TuningStepRecord] = [
            TuningStepRecord(
                round_idx=0,
                params=dict(init_params),
                score=best_score,
                sub_scores=dict(init_diag["sub_scores"]),
                mean_luma=float(init_diag["mean_luma"]),
                awb_dev=float(init_diag["awb_dev"]),
                dynamic_range=float(init_diag["dynamic_range"]),
                hf_noise_est=float(init_diag["hf_noise_est"]),
                issues=list(init_diag["issues"]),
                policy_used="Baseline",
                reason="初始劣化参数基线评估",
                rolled_back=False,
                step_ms=round(r0_ms, 2),
            )
        ]

        cur_rgb = init_rgb
        cur_diag = init_diag
        step_scale = 1.0
        rollback_count = 0
        small_gain_streak = 0
        prev_score = best_score
        stop_reason = f"达到最大轮次 max_rounds={self.max_rounds}"

        for r in range(1, self.max_rounds + 1):
            t_r0 = time.perf_counter()
            cur_params = dict(env.current_params)
            nxt_params, reason, policy_used = self._propose_action(
                cur_rgb, cur_params, cur_diag, step_scale=step_scale
            )
            cand_rgb, cand_diag = env.step(nxt_params)
            cand_score = float(cand_diag["composite_score"])
            step_ms = (time.perf_counter() - t_r0) * 1000.0

            rolled_back = False
            if cand_score < best_score - self.rollback_tol:
                # Best-State Rollback 护栏触发：回滚至历史最佳状态并减半步长
                rolled_back = True
                rollback_count += 1
                env.set_params(best_params)
                cur_rgb = best_rgb
                cur_diag = best_diag
                step_scale *= 0.5
                reason = f"{reason} [触发回滚: {cand_score:.2f}<{best_score:.2f}，步长缩至 {step_scale:.2f}x]"
            else:
                if cand_score > best_score:
                    best_score = cand_score
                    best_params = dict(env.current_params)
                    best_diag = dict(cand_diag)
                    best_rgb = cand_rgb.copy()
                cur_rgb = cand_rgb
                cur_diag = cand_diag

            records.append(
                TuningStepRecord(
                    round_idx=r,
                    params=dict(nxt_params),
                    score=cand_score,
                    sub_scores=dict(cand_diag["sub_scores"]),
                    mean_luma=float(cand_diag["mean_luma"]),
                    awb_dev=float(cand_diag["awb_dev"]),
                    dynamic_range=float(cand_diag["dynamic_range"]),
                    hf_noise_est=float(cand_diag["hf_noise_est"]),
                    issues=list(cand_diag["issues"]),
                    policy_used=policy_used,
                    reason=reason,
                    rolled_back=rolled_back,
                    step_ms=round(step_ms, 2),
                )
            )

            gain = cand_score - prev_score
            prev_score = best_score if rolled_back else cand_score

            if best_score >= self.target_score:
                stop_reason = f"第 {r} 轮达标（score={best_score:.2f} >= {self.target_score:.1f}）"
                break

            if r >= 2 and not rolled_back and abs(gain) < 0.3:
                small_gain_streak += 1
            else:
                small_gain_streak = 0

            if small_gain_streak >= 2:
                stop_reason = f"连续 2 轮增益 < 0.3 分，稳定收敛早停（round={r}）"
                break

        # 保证环境定格在历史最优参数状态
        env.set_params(best_params)
        total_ms = (time.perf_counter() - t_all0) * 1000.0

        return TuningResult(
            init_score=float(init_diag["composite_score"]),
            best_score=float(best_score),
            score_gain=round(float(best_score - init_diag["composite_score"]), 2),
            init_params=init_params,
            best_params=best_params,
            init_diag=init_diag,
            best_diag=best_diag,
            init_rgb=init_rgb,
            best_rgb=best_rgb,
            records=records,
            total_ms=round(total_ms, 2),
            rollback_count=rollback_count,
            stop_reason=stop_reason,
        )
