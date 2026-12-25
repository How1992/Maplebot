"""T6.3 Buff 定时续杯（第 4 层非掌权动作）。

设计边界：
- Buff **不参与** ``Safety > Event > Combat > Patrol`` 掌权竞争；只有 Brain 判定
  Combat 交还 Patrol 后才可能返回 ``BuffCast``（与吃药 ``safety_request`` 类似）。
- **执行窗口**：Navigator 状态必须在配置允许的导航态内（默认含移动/跳跃的
  ``ALIGN/EXEC/CRESTING``），角色不在绳上、``vx/vy`` 在阈值内并连续稳定 N 帧。
  所有阈值来自 ``buff_profile.json``。
- 本模块只产出「该补哪个 Buff、按哪些键、按多久、锁多久」，不碰硬件与导航；
  runtime 负责经 ``CommandArbiter`` 发包、锁移动、结束重置导航。
"""

from __future__ import annotations

import json

from dataclasses import dataclass
from pathlib import Path

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "buff_profile.json"

_REQUIRED_TOP = ("enabled", "min_gap_sec", "retry_delay_sec", "window", "buffs", "knockback")
_REQUIRED_WINDOW = (
    "allowed_nav_states",
    "stable_frames",
    "max_vx_px",
    "max_vy_px",
    "require_platform",
)
_REQUIRED_BUFF = (
    "name",
    "keys",
    "interval_sec",
    "first_delay_sec",
    "press_sec",
    "cast_lock_sec",
    "enabled",
)


def load_buff_profile(path: Path | str | None = None) -> dict:
    """读取并校验 Buff/击退配置；缺字段直接报错，不静默兜底。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_TOP if key not in payload]
    if missing:
        raise ValueError(f"buff_profile 缺少字段: {missing}")
    window = payload.get("window")
    if not isinstance(window, dict):
        raise ValueError("buff_profile.window 必须是对象")
    missing = [key for key in _REQUIRED_WINDOW if key not in window]
    if missing:
        raise ValueError(f"buff_profile.window 缺少字段: {missing}")
    states = window.get("allowed_nav_states")
    if not isinstance(states, list) or not states:
        raise ValueError("buff_profile.window.allowed_nav_states 必须是非空数组")
    if int(window["stable_frames"]) < 1:
        raise ValueError("buff_profile.window.stable_frames 必须 ≥ 1")
    buffs = payload.get("buffs")
    if not isinstance(buffs, list):
        raise ValueError("buff_profile.buffs 必须是数组")
    names: set[str] = set()
    for index, item in enumerate(buffs):
        if not isinstance(item, dict):
            raise ValueError(f"buff_profile.buffs[{index}] 必须是对象")
        missing = [key for key in _REQUIRED_BUFF if key not in item]
        if missing:
            raise ValueError(f"buff_profile.buffs[{index}] 缺少字段: {missing}")
        name = str(item["name"]).strip()
        if not name:
            raise ValueError(f"buff_profile.buffs[{index}].name 不能为空")
        if name in names:
            raise ValueError(f"buff_profile 存在重名 Buff: {name}")
        names.add(name)
        keys = item["keys"]
        if not isinstance(keys, list) or not keys:
            raise ValueError(f"buff {name} 的 keys 必须是非空数组")
        if float(item["interval_sec"]) <= 0:
            raise ValueError(f"buff {name} 的 interval_sec 必须为正")
        if float(item["first_delay_sec"]) < 0:
            raise ValueError(f"buff {name} 的 first_delay_sec 不得为负")
        if float(item["press_sec"]) < 0 or float(item["cast_lock_sec"]) < float(
            item["press_sec"]
        ):
            raise ValueError(f"buff {name} 的 press_sec/cast_lock_sec 非法")
    knockback = payload.get("knockback")
    if not isinstance(knockback, dict):
        raise ValueError("buff_profile.knockback 必须是对象")
    if float(payload["min_gap_sec"]) < 0:
        raise ValueError("buff_profile.min_gap_sec 不得为负")
    if float(payload["retry_delay_sec"]) < 0:
        raise ValueError("buff_profile.retry_delay_sec 不得为负")
    return payload


@dataclass(frozen=True)
class BuffCast:
    """一次待执行的 Buff 按键动作。"""

    name: str
    keys: tuple[str, ...]
    press_sec: float
    cast_lock_sec: float


class BuffManager:
    """按安全窗口与各自周期决定「现在该不该补 Buff」。"""

    def __init__(self, profile: dict) -> None:
        self._profile = profile
        self._enabled = bool(profile["enabled"])
        window = profile["window"]
        self._allowed_states = frozenset(str(item).upper() for item in window["allowed_nav_states"])
        self._stable_need = max(1, int(window["stable_frames"]))
        self._max_vx = float(window["max_vx_px"])
        self._max_vy = float(window["max_vy_px"])
        self._require_platform = bool(window["require_platform"])
        self._min_gap = max(0.0, float(profile["min_gap_sec"]))
        self._retry_delay = max(0.0, float(profile["retry_delay_sec"]))
        self._buffs: list[dict] = [dict(item) for item in profile["buffs"]]
        self._next_due: dict[str, float] = {}
        self._last_cast: str = ""
        self._last_cast_at: float | None = None
        self._last_failed: str = ""
        self._last_failed_at: float | None = None
        self._pending: BuffCast | None = None
        self._next_allowed_at = 0.0
        self._stable = 0
        self._initialized = False

    # ---- 只读 -----------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    def describe(self) -> tuple[dict, ...]:
        """给启动日志/UI 的只读 Buff 清单（名称、按键、周期、开关）。"""
        return tuple(
            {
                "name": str(item["name"]),
                "keys": tuple(str(key).lower() for key in item["keys"]),
                "interval_sec": float(item["interval_sec"]),
                "first_delay_sec": float(item["first_delay_sec"]),
                "enabled": bool(item["enabled"]),
            }
            for item in self._buffs
        )

    def state(self, now: float | None = None) -> dict:
        upcoming: dict[str, float] = {}
        if now is not None:
            for name, due in self._next_due.items():
                upcoming[name] = max(0.0, due - now)
        return {
            "enabled": self._enabled,
            "stable_frames": self._stable,
            "stable_need": self._stable_need,
            "last_cast": self._last_cast,
            "last_cast_at": self._last_cast_at,
            "last_failed": self._last_failed,
            "last_failed_at": self._last_failed_at,
            "pending": None if self._pending is None else self._pending.name,
            "retry_delay_sec": self._retry_delay,
            "next_due_in": upcoming,
            "buffs": len(self._buffs),
        }

    def reset(self) -> None:
        """急停/重载：清安全窗口计数，保留周期基准。"""
        self._stable = 0
        self._pending = None

    # ---- 执行结果回写 ---------------------------------------------------

    def complete(self, cast: BuffCast, now: float) -> None:
        """只有真正走完 cast_lock 才把这次 Buff 记为已续杯。"""
        name = str(cast.name)
        self._next_due[name] = float(now) + float(
            next(
                (item["interval_sec"] for item in self._buffs if str(item["name"]) == name),
                0.0,
            )
        )
        self._last_cast = name
        self._last_cast_at = float(now)
        self._pending = None
        self._next_allowed_at = float(now) + self._min_gap

    def fail(self, cast: BuffCast, now: float, reason: str = "") -> None:
        """被抢占/急停打断：不算续杯，进入短冷却后重试。"""
        name = str(cast.name)
        self._next_due[name] = float(now) + self._retry_delay
        self._last_failed = name
        self._last_failed_at = float(now)
        self._pending = None
        self._next_allowed_at = float(now) + self._retry_delay
        _ = reason  # 原因由 runtime 记录/展示，这里只负责调度

    # ---- 每帧决策 -------------------------------------------------------

    def update(self, world, now: float, nav_state: str) -> BuffCast | None:
        if not self._enabled:
            return None
        if self._pending is not None:
            # 上一次 Buff 还没由 runtime 回写完成/失败，绝不重复下发。
            return None
        if not self._window_ok(world, nav_state):
            return None
        if now < self._next_allowed_at:
            return None
        if not self._initialized:
            for item in self._buffs:
                if bool(item["enabled"]):
                    self._next_due[str(item["name"])] = now + float(item["first_delay_sec"])
            self._initialized = True
        candidates = [
            (due, str(item["name"]), item)
            for item in self._buffs
            if bool(item["enabled"]) and (due := self._next_due.get(str(item["name"]))) is not None and due <= now
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda entry: (entry[0], entry[1]))
        _, name, item = candidates[0]
        cast = BuffCast(
            name=name,
            keys=tuple(str(key).lower() for key in item["keys"]),
            press_sec=float(item["press_sec"]),
            cast_lock_sec=float(item["cast_lock_sec"]),
        )
        self._pending = cast
        return cast

    def _window_ok(self, world, nav_state: str) -> bool:
        state = str(nav_state or "").upper()
        ok = state in self._allowed_states
        if ok and world.rope_id is not None:
            ok = False
        if ok and self._require_platform and world.plat_id is None:
            ok = False
        if ok and abs(float(world.vx)) > self._max_vx:
            ok = False
        if ok and abs(float(world.vy)) > self._max_vy:
            ok = False
        if not ok:
            self._stable = 0
            return False
        if self._stable < self._stable_need:
            self._stable += 1
        return self._stable >= self._stable_need
