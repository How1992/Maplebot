"""T6.2 物理半自动标定状态机（纯逻辑，不碰画面/硬件）。

职责：
- 在 ``BotRuntime.tick`` 内以 60Hz 采样小地图原始坐标，驱动跑速/延迟与跳跃物理标定；
- 每帧只返回「本帧应按住哪些键」，由 runtime 经 ``CommandArbiter`` 发包；
- 分析只在单次试验结束时做（几百个点），不阻塞感知与主控制步长。

标定项：
- 跑速 ``walk_speed``：平地交替左右跑，最小二乘拟合；
- ``obs_lag``：分段直线模型网格搜索；
- 跳跃 ``gravity`` / ``jump_vy0``：原地跳，测滞空 T 与峰值 H，
  ``g = 8H/T²``、``v0 = -4H/T``；
- ``safe_margin``：按标定移速缩放（只写 profile，不改已验收的导航逻辑）。

``feet_offset`` 没有可靠观测量，由 UI 手动确认；``measurement_step_px`` 由 runtime
从当前地图几何读取后随结果带回。
"""

from __future__ import annotations

import json
import math
import statistics

from pathlib import Path
from typing import Callable

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "calibration_profile.json"

KEY_LEFT = "left"
KEY_RIGHT = "right"
KEY_JUMP = "alt"

_REQUIRED = {
    "walk": (
        "trials",
        "min_success_trials",
        "hold_sec",
        "baseline_sec",
        "settle_sec",
        "tail_sec",
        "min_hold_sec",
        "min_platform_width_px",
        "stance_dy_max_px",
        "min_vx_ratio",
        "lag_bounds_sec",
        "baseline_max_spread_px",
    ),
    "jump": (
        "trials",
        "min_success_trials",
        "hold_sec",
        "baseline_sec",
        "tail_sec",
        "max_air_sec",
        "min_rise_px",
        "min_rise_step_ratio",
        "land_tolerance_px",
        "land_tolerance_step_ratio",
        "land_confirm_samples",
        "baseline_max_spread_px",
        "min_gravity",
        "max_gravity",
        "min_jump_speed",
        "max_jump_speed",
    ),
    "safe_margin": ("base_px", "reference_speed", "min_px", "max_px"),
    "limits": ("trial_timeout_sec", "total_timeout_sec"),
}


def load_calibration_params(path: Path | str | None = None) -> dict:
    """读取标定参数；缺段/缺字段直接报错，不在代码里兜底。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    result: dict = {}
    for section, keys in _REQUIRED.items():
        raw = payload.get(section)
        if not isinstance(raw, dict):
            raise ValueError(f"calibration_profile 缺少 {section} 段")
        missing = [key for key in keys if key not in raw]
        if missing:
            raise ValueError(f"calibration_profile.{section} 缺少字段: {missing}")
        result[section] = dict(raw)
    return result


def _safe_margin(vx: float, params: dict) -> float:
    base = float(params["base_px"])
    reference = max(1e-6, float(params["reference_speed"]))
    low = float(params["min_px"])
    high = float(params["max_px"])
    value = base * vx / reference
    return max(low, min(high, value))


class CalibrationSession:
    """一次标定会话：跑速/延迟 + 跳跃物理。

    ``direction_picker(wx, preferred)`` 由 runtime 注入，用于根据当前平台剩余空间
    选择方向；返回 +1 向右、-1 向左。缺省时按 preferred 交替。
    """

    def __init__(
        self,
        params: dict,
        *,
        profile: dict,
        measurement_step_px: float,
        mode: str = "all",
        direction_picker: Callable[[float, int], int] | None = None,
        started_at: float = 0.0,
    ) -> None:
        if mode not in ("all", "walk", "jump"):
            raise ValueError(f"未知标定模式: {mode}")
        self._params = params
        self._mode = mode
        self._walk_enabled = mode in ("all", "walk")
        self._jump_enabled = mode in ("all", "jump")
        if not self._walk_enabled and not self._jump_enabled:
            raise ValueError("至少选择跑速或跳跃标定")
        self._walk_cfg = params["walk"]
        self._jump_cfg = params["jump"]
        self._margin_cfg = params["safe_margin"]
        self._limits = params["limits"]
        self._step = max(0.1, float(measurement_step_px))
        self._expected_vx = max(
            1.0,
            float(profile.get("walk_speed", 125.0)) * float(profile.get("speed_pct", 100.0)) / 100.0,
        )
        self._direction_picker = direction_picker or (lambda wx, preferred: preferred)
        self._started_at = float(started_at)
        self._phase_started = float(started_at)
        self._samples: list[tuple[float, float | None, float | None]] = []
        self._phase = "prepare"
        self._active = True
        self._message = "准备标定：请保持角色站在宽平台中央"
        self._errors: list[str] = []
        self._walk_index = 0
        self._jump_index = 0
        self._walk_results: list[dict] = []
        self._jump_results: list[dict] = []
        self._direction = 1
        self._preferred = 1
        self._t_press = 0.0
        self._t_release = 0.0
        self._baseline_y: float | None = None
        self._airborne = False
        self._takeoff_ts: float | None = None
        self._peak_y: float | None = None
        self._land_count = 0
        self._last_wx: float | None = None
        self._last_wy: float | None = None
        self._result: dict | None = None
        self._total = (
            int(self._walk_cfg["trials"]) if self._walk_enabled else 0
        ) + (int(self._jump_cfg["trials"]) if self._jump_enabled else 0)
        if self._walk_enabled:
            self._enter("walk_baseline", started_at)
        else:
            self._enter("jump_baseline", started_at)

    # ---- 只读 -----------------------------------------------------------

    @property
    def active(self) -> bool:
        return self._active

    @property
    def result(self) -> dict | None:
        return self._result

    def status(self, now: float | None = None) -> dict:
        completed = self._walk_index + self._jump_index
        if self._active:
            completed = max(0, completed - 1 + (1 if self._phase not in ("done", "failed") else 0))
        progress = 0.0 if self._total <= 0 else min(1.0, completed / self._total)
        return {
            "active": self._active,
            "phase": self._phase,
            "mode": self._mode,
            "message": self._message,
            "progress": progress,
            "completed": completed,
            "total": self._total,
            "walk_index": self._walk_index,
            "walk_trials": int(self._walk_cfg["trials"]) if self._walk_enabled else 0,
            "jump_index": self._jump_index,
            "jump_trials": int(self._jump_cfg["trials"]) if self._jump_enabled else 0,
            "live": self._live(),
            "result": self._result,
            "errors": list(self._errors),
            "elapsed": 0.0 if now is None else max(0.0, now - self._started_at),
        }

    def cancel(self, reason: str = "cancelled") -> None:
        if not self._active:
            return
        self._active = False
        self._phase = "cancelled"
        self._message = str(reason)
        self._samples.clear()

    # ---- 每帧推进 -------------------------------------------------------

    def update(
        self,
        now: float,
        ts: float,
        wx: float | None,
        wy: float | None,
    ) -> tuple[str, ...]:
        if not self._active:
            return ()
        if now - self._started_at > float(self._limits["total_timeout_sec"]):
            self._fail("标定总超时，请检查小地图定位/键位通道")
            return ()
        if wx is not None:
            self._last_wx = float(wx)
        if wy is not None:
            self._last_wy = float(wy)
        self._samples.append((float(ts), wx, wy))
        if len(self._samples) > 4000:  # 防御性上限，正常 60Hz 远达不到
            self._samples = self._samples[-2000:]

        if self._phase == "walk_baseline":
            return self._tick_walk_baseline(now)
        if self._phase == "walk_run":
            return self._tick_walk_run(now)
        if self._phase == "walk_tail":
            return self._tick_walk_tail(now)
        if self._phase == "jump_baseline":
            return self._tick_jump_baseline(now)
        if self._phase == "jump_press":
            return self._tick_jump_press(now, ts, wy)
        if self._phase == "jump_air":
            return self._tick_jump_air(now, ts, wy)
        return ()

    # ---- 跑速/延迟 ------------------------------------------------------

    def _tick_walk_baseline(self, now: float) -> tuple[str, ...]:
        if now - self._phase_started < float(self._walk_cfg["baseline_sec"]):
            self._message = f"跑速标定 {self._walk_index + 1}/{self._walk_cfg['trials']}：静置基线"
            return ()
        if self._last_wx is None:
            self._fail("基线阶段没有小地图 X 坐标，请确认小地图定位正常")
            return ()
        direction = 1 if self._preferred >= 0 else -1
        try:
            direction = int(self._direction_picker(float(self._last_wx), direction))
        except Exception:
            direction = 1 if self._preferred >= 0 else -1
        self._direction = 1 if direction >= 0 else -1
        self._preferred = -self._preferred
        self._t_press = float(now)
        self._enter("walk_run", now)
        self._message = (
            f"跑速标定 {self._walk_index + 1}/{self._walk_cfg['trials']}："
            f"{'右' if self._direction > 0 else '左'}移"
        )
        return (KEY_RIGHT if self._direction > 0 else KEY_LEFT,)

    def _tick_walk_run(self, now: float) -> tuple[str, ...]:
        if now - self._phase_started < float(self._walk_cfg["hold_sec"]):
            return (KEY_RIGHT if self._direction > 0 else KEY_LEFT,)
        self._t_release = float(now)
        self._enter("walk_tail", now)
        self._message = "松键，等待观测收尾"
        return ()

    def _tick_walk_tail(self, now: float) -> tuple[str, ...]:
        if now - self._phase_started < float(self._walk_cfg["tail_sec"]):
            return ()
        self._finish_walk_trial(now)
        return ()

    def _finish_walk_trial(self, now: float) -> None:
        from ui_tools.measure_physics import analyse

        points = [(ts, x) for ts, x, _ in self._samples if x is not None]
        label = f"第{self._walk_index + 1}次跑速"
        try:
            data = analyse(
                points,
                self._t_press,
                self._t_release,
                float(self._walk_cfg["baseline_sec"]),
                float(self._walk_cfg["settle_sec"]),
                self._step,
                expected_vx=self._expected_vx,
                min_vx_ratio=float(self._walk_cfg["min_vx_ratio"]),
                lag_bounds=tuple(float(v) for v in self._walk_cfg["lag_bounds_sec"]),
                direction=self._direction,
            )
            spread = float(data["spread"])
            limit = float(self._walk_cfg["baseline_max_spread_px"]) * self._step
            if spread > limit:
                raise ValueError(f"基线抖动 {spread:.1f}px 超过上限 {limit:.1f}px")
        except Exception as exc:
            self._errors.append(f"{label}: {type(exc).__name__}: {exc}")
        else:
            self._walk_results.append(data)
        self._walk_index += 1
        self._samples.clear()
        if self._walk_index < int(self._walk_cfg["trials"]):
            self._enter("walk_baseline", now)
            return
        if self._jump_enabled:
            self._enter("jump_baseline", now)
        else:
            self._finalize()

    # ---- 跳跃物理 -------------------------------------------------------

    def _tick_jump_baseline(self, now: float) -> tuple[str, ...]:
        if now - self._phase_started < float(self._jump_cfg["baseline_sec"]):
            self._message = f"跳跃标定 {self._jump_index + 1}/{self._jump_cfg['trials']}：静置基线"
            return ()
        ys = [y for _, _, y in self._samples if y is not None]
        if len(ys) < 3:
            self._fail("基线阶段没有小地图 Y 坐标，请确认小地图定位正常")
            return ()
        baseline = statistics.median(ys)
        spread = max(ys) - min(ys)
        limit = float(self._jump_cfg["baseline_max_spread_px"]) * self._step
        if spread > limit:
            self._fail(f"跳跃基线不稳定（{spread:.1f}px > {limit:.1f}px），请让角色站定")
            return ()
        self._baseline_y = float(baseline)
        self._airborne = False
        self._takeoff_ts = None
        self._peak_y = None
        self._land_count = 0
        self._t_press = float(now)
        self._enter("jump_press", now)
        self._message = "起跳"
        return (KEY_JUMP,)

    def _tick_jump_press(self, now: float, ts: float, wy: float | None) -> tuple[str, ...]:
        # 起跳发生在按住 jump 的瞬间，必须从这一阶段就开始追踪离地，
        # 否则滞空时间会被少算一个 hold_sec，反推重力偏大。
        if self._observe_jump(now, ts, wy):
            return ()
        if now - self._phase_started < float(self._jump_cfg["hold_sec"]):
            return (KEY_JUMP,)
        self._enter("jump_air", now)
        self._message = "空中：等待落地"
        return ()

    def _tick_jump_air(self, now: float, ts: float, wy: float | None) -> tuple[str, ...]:
        if self._observe_jump(now, ts, wy):
            return ()
        if now - self._phase_started > float(self._jump_cfg["max_air_sec"]):
            self._errors.append(
                f"第{self._jump_index + 1}次跳跃: 滞空超时（{self._jump_cfg['max_air_sec']}s）"
            )
            self._advance_jump(now)
        return ()

    def _observe_jump(self, now: float, ts: float, wy: float | None) -> bool:
        """追踪离地/峰值/落地；完成一次跳跃时返回 True。"""
        if wy is None or self._baseline_y is None:
            return False
        y = float(wy)
        rise = max(
            float(self._jump_cfg["min_rise_px"]),
            self._step * float(self._jump_cfg["min_rise_step_ratio"]),
        )
        land_tol = max(
            float(self._jump_cfg["land_tolerance_px"]),
            self._step * float(self._jump_cfg["land_tolerance_step_ratio"]),
        )
        if not self._airborne:
            if y <= self._baseline_y - rise:
                self._airborne = True
                self._takeoff_ts = float(ts)
                self._peak_y = y
            return False
        if self._peak_y is None or y < self._peak_y:
            self._peak_y = y
        if y >= self._baseline_y - land_tol:
            self._land_count += 1
        else:
            self._land_count = 0
        if self._land_count >= int(self._jump_cfg["land_confirm_samples"]):
            self._finish_jump_trial(float(ts), now)
            return True
        return False

    def _finish_jump_trial(self, land_ts: float, now: float) -> None:
        label = f"第{self._jump_index + 1}次跳跃"
        if (
            self._takeoff_ts is None
            or self._peak_y is None
            or self._baseline_y is None
        ):
            self._errors.append(f"{label}: 没有检测到起跳")
            self._advance_jump(now)
            return
        air = land_ts - self._takeoff_ts
        height = self._baseline_y - self._peak_y
        if air <= 0.05 or height <= 0:
            self._errors.append(f"{label}: 滞空/峰值异常 air={air:.3f}s height={height:.1f}px")
            self._advance_jump(now)
            return
        gravity = 8.0 * height / (air * air)
        jump_speed = 4.0 * height / air
        if not (
            float(self._jump_cfg["min_gravity"])
            <= gravity
            <= float(self._jump_cfg["max_gravity"])
        ):
            self._errors.append(f"{label}: 反推重力 {gravity:.0f} 超出合理范围")
            self._advance_jump(now)
            return
        if not (
            float(self._jump_cfg["min_jump_speed"])
            <= jump_speed
            <= float(self._jump_cfg["max_jump_speed"])
        ):
            self._errors.append(f"{label}: 反推起跳速度 {jump_speed:.0f} 超出合理范围")
            self._advance_jump(now)
            return
        self._jump_results.append(
            {
                "gravity": gravity,
                "jump_speed": jump_speed,
                "air_sec": air,
                "height_px": height,
            }
        )
        self._advance_jump(now)

    def _advance_jump(self, now: float) -> None:
        self._jump_index += 1
        self._samples.clear()
        if self._jump_index < int(self._jump_cfg["trials"]):
            self._enter("jump_baseline", now)
        else:
            self._finalize()

    # ---- 收尾 -----------------------------------------------------------

    def _finalize(self) -> None:
        if self._walk_enabled and len(self._walk_results) < int(
            self._walk_cfg["min_success_trials"]
        ):
            self._fail(
                f"跑速/延迟有效试次不足（{len(self._walk_results)}/"
                f"{self._walk_cfg['min_success_trials']}）"
            )
            return
        if self._jump_enabled and len(self._jump_results) < int(
            self._jump_cfg["min_success_trials"]
        ):
            self._fail(
                f"跳跃有效试次不足（{len(self._jump_results)}/"
                f"{self._jump_cfg['min_success_trials']}）"
            )
            return
        result: dict = {"measurement_step_px": round(self._step, 2)}
        if self._walk_results:
            vx = statistics.median(item["vx"] for item in self._walk_results)
            lag = statistics.median(item["lag"] for item in self._walk_results)
            result["walk_speed"] = round(float(vx), 1)
            result["obs_lag"] = round(float(lag), 3)
            result["safe_margin"] = round(_safe_margin(float(vx), self._margin_cfg), 1)
        if self._jump_results:
            gravity = statistics.median(item["gravity"] for item in self._jump_results)
            speed = statistics.median(item["jump_speed"] for item in self._jump_results)
            result["gravity"] = round(float(gravity), 0)
            result["jump_vy0"] = -round(float(speed), 0)
        result["trials"] = {
            "walk": len(self._walk_results),
            "jump": len(self._jump_results),
        }
        self._result = result
        self._active = False
        self._phase = "done"
        self._message = self._summary(result)
        self._samples.clear()

    def _fail(self, message: str) -> None:
        self._active = False
        self._phase = "failed"
        self._message = message
        self._samples.clear()

    def _enter(self, phase: str, now: float) -> None:
        self._phase = phase
        self._phase_started = float(now)

    def _live(self) -> dict:
        live: dict = {}
        if self._walk_results:
            live["vx"] = round(
                float(statistics.median(item["vx"] for item in self._walk_results)), 1
            )
            live["obs_lag"] = round(
                float(statistics.median(item["lag"] for item in self._walk_results)), 3
            )
        if self._jump_results:
            live["gravity"] = round(
                float(statistics.median(item["gravity"] for item in self._jump_results))
            )
            live["jump_vy0"] = -round(
                float(
                    statistics.median(item["jump_speed"] for item in self._jump_results)
                )
            )
        return live

    @staticmethod
    def _summary(result: dict) -> str:
        parts = []
        if "walk_speed" in result:
            parts.append(f"跑速={result['walk_speed']:.1f}px/s")
            parts.append(f"观测延迟={result['obs_lag'] * 1000:.0f}ms")
            parts.append(f"安全边距={result['safe_margin']:.1f}px")
        if "gravity" in result:
            parts.append(f"重力={result['gravity']:.0f}")
            parts.append(f"起跳初速={result['jump_vy0']:.0f}")
        return "标定完成：" + "，".join(parts) if parts else "标定完成"
