"""第 2 层运动学状态估计适配层（T2.4）。

内部调用 vendor 源码基线 ``src/vision/world_filter.py`` 的 InputAwareHorizontalKalman，
不改写源码；对外封装为主方案 ``StateEstimator``，只输出 ``WorldState``。

三条铁律（必须随代码保留）：
1. 丢帧只做 predict(dt) 物理外推，绝不把预测值当观测喂回滤波器；
2. 按键脉冲注入按 obs.ts 去重；
3. vx / vy 做物理最大速度钳位。

关键行为（参考实现可借鉴点对照表 一-2）：
- X 轴：量化区间内不回拉格心、越界重锚并清零速度、松键稳定 ≥150ms 施加 vx=0
  —— 由 vendor 滤波器实现，本层只负责按 ts 注入方向与观测；
- Y 轴不进 Kalman：wy 保持小地图 raw Y，vy 用短窗差分 + 低通平滑并做速度钳位；
- dt 钳位 ≤0.25s；
- 所有物理与滤波参数一律从 ``config/physics_profile.json`` 读取，禁止在代码里硬编码。
  其中 ``vendor_internal`` 列出的四项是 vendor 滤波器内部常量（源码不改写，无法注入），
  配置里只作镜像记录；自检会校验 vendor 实际行为与镜像一致，防止漂移。

按键解耦：``update(obs, pressed_keys)`` 只通过参数接收按键集合；
本模块不读 ``InputService._pressed``，不使用 Win32 GetAsyncKeyState。
本步只做运动学估计与滤波：``plat_id / rope_id`` 保留字段接口并置 None，留待 T2.5。
"""

from __future__ import annotations

import json
import math

from collections import deque
from pathlib import Path
from typing import Iterable

from contracts import ObservationPacket, WorldState

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"

# 方向键名与第 6 层保持完全一致：InputService.apply 统一小写，
# transport_hid / transport_sendinput 都使用 "left" / "right" 这两个键名。
KEY_LEFT = "left"
KEY_RIGHT = "right"

# 本层读取的全部参数；缺一即视为配置错误（不在代码里兜底硬编码）。
_REQUIRED_KEYS = (
    "jump_vy0",
    "max_fall_speed",
    "walk_speed",
    "speed_pct",
    "obs_lag",
    "measurement_step_px",
    "push_accel",
    "drag_accel",
    "process_accel_noise",
    "measurement_noise_floor",
    "dt_clamp_sec",
    "key_release_settle_sec",
    "reanchor_min_px",
    "reanchor_step_multiple",
    "vy_window_sec",
    "vy_lowpass_alpha",
)
# vendor 滤波器内部常量：配置只做镜像，无法注入；自检校验行为一致。
VENDOR_INTERNAL_KEYS = (
    "dt_clamp_sec",
    "key_release_settle_sec",
    "reanchor_min_px",
    "reanchor_step_multiple",
)


def load_physics_profile(path: Path | str | None = None) -> dict:
    """读取物理/滤波参数；缺字段直接报错，不在代码里兜底默认值。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    profile = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_KEYS if key not in profile]
    if missing:
        raise ValueError(f"physics_profile 缺少字段: {missing}")
    return profile


class StateEstimator:
    """区间卡尔曼（X）+ 短窗差分低通（Y）→ ``WorldState``。"""

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
    ) -> None:
        self._profile = dict(profile) if profile is not None else load_physics_profile(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._profile]
        if missing:
            raise ValueError(f"physics_profile 缺少字段: {missing}")

        from vendor import ensure_paths

        ensure_paths()
        from src.vision.world_filter import InputAwareHorizontalKalman

        p = self._profile
        self._kalman = InputAwareHorizontalKalman(
            speed_percent=float(p["speed_pct"]),
            push_accel=float(p["push_accel"]),
            drag_accel=float(p["drag_accel"]),
            process_accel_noise=float(p["process_accel_noise"]),
            measurement_noise_floor=float(p["measurement_noise_floor"]),
            base_speed_px_s=float(p["walk_speed"]),
        )
        self._kalman.set_measurement_step(float(p["measurement_step_px"]))

        # 铁律 3：物理最大速度钳位边界（全部来自配置）。
        self._vx_max = float(p["walk_speed"]) * float(p["speed_pct"]) / 100.0
        self._vy_low = min(float(p["jump_vy0"]), float(p["max_fall_speed"]))
        self._vy_high = max(float(p["jump_vy0"]), float(p["max_fall_speed"]))
        self._obs_lag = float(p["obs_lag"])
        self._dt_clamp = float(p["dt_clamp_sec"])
        self._vy_window_sec = float(p["vy_window_sec"])
        self._vy_alpha = float(p["vy_lowpass_alpha"])

        self._y_window: deque[tuple[float, float]] = deque()
        self._vy = 0.0
        self._last_wy: float | None = None
        self._last_wy_ts: float | None = None
        self._last_key_ts: float | None = None
        self._observations = 0
        self._dropped = 0
        self._key_pulses = 0
        self._key_pulses_deduped = 0
        self._reanchors = 0
        self._ready = False
        self._measurement_step_px = float(p["measurement_step_px"])
        self._measurement_step_source = "profile"

    # ---- 对外状态 -------------------------------------------------------

    @property
    def ready(self) -> bool:
        """是否已同时拿到过 X 与 Y 观测；此前 ``update`` 返回全零状态。"""
        return self._ready

    @property
    def vx_max(self) -> float:
        return self._vx_max

    @property
    def measurement_step_px(self) -> float:
        return self._measurement_step_px

    @property
    def measurement_step_source(self) -> str:
        """当前刻度来源：profile（配置兜底）/ map（按地图比例尺自动覆盖）/ calibrated（标定写回）。"""
        return self._measurement_step_source

    def set_measurement_step(self, step_px: float, source: str = "map") -> float:
        """覆盖量化刻度。

        实机每个小地图像素对应的世界单位随地图变化（例如当前图约 16.1），
        主循环应在 map_id 变化时传入 ``MinimapAdapter.measurement_step_px``；
        T2.4 最小标定也可直接把实测值写回 ``physics_profile.json``。
        """
        value = float(step_px)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"measurement_step_px 必须为正有限值: {step_px}")
        self._kalman.set_measurement_step(value)
        self._measurement_step_px = value
        self._measurement_step_source = str(source)
        return value

    def reset(self) -> None:
        """换图/重连后清空滤波状态（保留累计计数供诊断）。"""
        self._kalman.reset()
        self._y_window.clear()
        self._vy = 0.0
        self._last_wy = None
        self._last_wy_ts = None
        self._last_key_ts = None
        self._ready = False

    def diagnostics(self) -> dict:
        """只读诊断（不回喂、不推进时间），供 UI 与回放排错。"""
        snapshot = self._kalman.snapshot(advance=False)
        return {
            "ready": self._ready,
            "observations": self._observations,
            "dropped_frames": self._dropped,
            "key_pulses": self._key_pulses,
            "key_pulses_deduped": self._key_pulses_deduped,
            "reanchors": self._reanchors,
            "vx_max": self._vx_max,
            "measurement_step_px": self._measurement_step_px,
            "measurement_step_source": self._measurement_step_source,
            "vy_low": self._vy_low,
            "vy_high": self._vy_high,
            "obs_lag": self._obs_lag,
            "last_measurement": snapshot["measurement"],
            "interval_low": snapshot["interval_low"],
            "interval_high": snapshot["interval_high"],
            "position_variance": snapshot["position_variance"],
            "innovation": snapshot["innovation"],
            "gain_x": snapshot["gain_x"],
            "reanchored": snapshot["reanchored"],
            "direction": snapshot["direction"],
            "state_at": snapshot["state_at"],
        }

    # ---- 每帧更新 -------------------------------------------------------

    def update(
        self,
        obs: ObservationPacket,
        pressed_keys: Iterable[str] | None = None,
    ) -> WorldState:
        """吸收一帧观测与当前按键集合，输出 ``WorldState``。"""
        ts = float(obs.ts)
        keys = frozenset(str(key).lower() for key in (pressed_keys or ()))
        direction = (1 if KEY_RIGHT in keys else 0) - (1 if KEY_LEFT in keys else 0)

        # 铁律 2：按键脉冲按 obs.ts 去重——同一 ts 只注入一次方向。
        if self._last_key_ts is None or ts != self._last_key_ts:
            self._kalman.set_direction(direction, timestamp=ts)
            self._last_key_ts = ts
            self._key_pulses += 1
        else:
            self._key_pulses_deduped += 1

        if obs.raw_wx is not None:
            wx = self._kalman.correct_measurement(float(obs.raw_wx), timestamp=ts)
            self._observations += 1
            if self._kalman.last_reanchored:
                self._reanchors += 1
        else:
            # 铁律 1：丢帧只 predict(dt) 外推，绝不把预测值当观测喂回滤波器。
            wx = self._kalman.predict(timestamp=ts)
            self._dropped += 1

        if obs.raw_wy is not None:
            self._push_y(float(obs.raw_wy), ts)
            wy = float(obs.raw_wy)
        else:
            wy = self._extrapolate_y(ts)

        if not self._ready:
            if wx is not None and self._last_wy is not None:
                self._ready = True
            else:
                return WorldState(0.0, 0.0, 0.0, 0.0, 0.0, None, None)

        # 铁律 3：输出前再做一次物理最大速度钳位。
        vx = min(max(float(self._kalman.vx), -self._vx_max), self._vx_max)
        vy = self._vy
        eff_x = float(wx) + vx * self._obs_lag
        return WorldState(
            wx=float(wx),
            wy=float(wy),
            vx=vx,
            vy=vy,
            eff_x=eff_x,
            plat_id=None,
            rope_id=None,
        )

    # ---- Y 轴（不进 Kalman） --------------------------------------------

    def _push_y(self, wy: float, ts: float) -> None:
        """短窗差分 + 低通平滑 + 速度钳位。"""
        self._y_window.append((ts, wy))
        while len(self._y_window) > 2 and ts - self._y_window[0][0] > self._vy_window_sec:
            self._y_window.popleft()
        if len(self._y_window) >= 2:
            t0, y0 = self._y_window[0]
            dt = ts - t0
            if dt >= 1e-3:
                # dt 钳位 ≤ dt_clamp_sec。
                raw_vy = (wy - y0) / min(dt, self._dt_clamp)
                self._vy = self._vy_alpha * raw_vy + (1.0 - self._vy_alpha) * self._vy
        self._vy = min(max(self._vy, self._vy_low), self._vy_high)
        self._last_wy = wy
        self._last_wy_ts = ts

    def _extrapolate_y(self, ts: float) -> float:
        """丢帧时按当前 vy 物理外推 wy；不写回观测缓存，不喂任何滤波器。"""
        if self._last_wy is None or self._last_wy_ts is None:
            return 0.0
        dt = min(max(ts - self._last_wy_ts, 0.0), self._dt_clamp)
        return self._last_wy + self._vy * dt
