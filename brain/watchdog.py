"""第 4/5 层异常看门狗（T5.4）：软卡死脱困、零击杀提醒、运行期心跳兜底。

三块能力：

1. **软卡死**（纯逻辑，注入 Safety）：
   过去 ``window_sec`` 内位置始终落在 ``area_px × area_px`` 的小范围，
   且期间重规划次数 ≥ ``replan_threshold``，判为软卡死；
   随后按 Safety 优先级执行 ``escape_hold_sec`` 的随机方向+跳跃脱困，
   冷却后仍卡死则重试，超过 ``max_escapes`` 按 ``on_exhausted`` 安全停机并告警。
2. **收益兜底**（纯逻辑）：有 EXP OCR 时以 EXP 增长作为击杀信号；
   没有 EXP 时退化为「长时间无战斗施法」提醒，默认 10 分钟、5 分钟冷却。
3. **心跳兜底**（线程）：感知/取帧链路长期没有调用 ``touch()`` 时，
   通过 ``on_stall`` 回调走 ``CommandArbiter.emergency_stop()`` 特权边界，
   防「感知线程卡死但硬件还按着方向键」。

职责边界：软卡死只产出 ``KeyRequest(priority=SAFETY)``；心跳只调用组合根注入的
回调，不 import ``input/``、不直接碰硬件。所有时间窗/次数/策略均来自
``config/watchdog_profile.json``。
"""

from __future__ import annotations

import json
import random
import threading
import time

from collections import deque
from pathlib import Path
from typing import Callable

from contracts import SAFETY, KeyRequest, WorldState

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "watchdog_profile.json"

_REQUIRED_KEYS = ("enabled", "key_ttl_sec", "ttl_pad_sec", "soft_stuck", "zero_kill", "heartbeat")

_SOFT_DEFAULTS = {
    "enabled": False,
    "window_sec": 16.0,
    "area_px": 100.0,
    "replan_threshold": 3,
    "min_samples": 30,
    "max_escapes": 2,
    "escape_hold_sec": 0.6,
    "escape_cooldown_sec": 3.0,
    "escape_keys_left": ["left", "alt"],
    "escape_keys_right": ["right", "alt"],
    "on_exhausted": "stop",
}
_ZERO_DEFAULTS = {
    "enabled": False,
    "remind_sec": 600.0,
    "cooldown_sec": 300.0,
    "consider_combat_casts": True,
}
_HEARTBEAT_DEFAULTS = {
    "enabled": False,
    "tick_stall_sec": 2.0,
    "startup_grace_sec": 8.0,
    "check_interval_sec": 0.5,
    "state_not_ready_sec": 12.0,
}
# 遮挡脱困：独立于 replans 的锚点丢失脱困（高遮挡地图防止原地卡死）。
_OCCLUSION_UNSTUCK_DEFAULTS = {
    "enabled": False,
    "trigger_sec": 1.5,
    "window_sec": 1.5,
    "move_eps_px": 12.0,
    "action_hold_sec": 0.35,
    "cooldown_sec": 1.2,
    "max_actions": 2,
    "edge_margin_px": 30.0,
}


def occlusion_unstuck_params(raw=None) -> dict:
    params = _merge(_OCCLUSION_UNSTUCK_DEFAULTS, raw if isinstance(raw, dict) else {})
    params["enabled"] = bool(params["enabled"])
    for key in (
        "trigger_sec",
        "window_sec",
        "move_eps_px",
        "action_hold_sec",
        "cooldown_sec",
        "edge_margin_px",
    ):
        try:
            params[key] = max(0.0, float(params[key]))
        except (TypeError, ValueError):
            params[key] = float(_OCCLUSION_UNSTUCK_DEFAULTS[key])
    try:
        params["max_actions"] = max(1, int(params["max_actions"]))
    except (TypeError, ValueError):
        params["max_actions"] = int(_OCCLUSION_UNSTUCK_DEFAULTS["max_actions"])
    return params


def _merge(defaults: dict, raw) -> dict:
    section = dict(defaults)
    if isinstance(raw, dict):
        section.update(raw)
    return section


def load_watchdog_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``watchdog_profile``；缺失子段按「该能力未启用」降级。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_KEYS if key not in profile]
    if missing:
        raise ValueError(f"watchdog_profile 缺少字段: {missing}")
    params = dict(profile)
    params["enabled"] = bool(params["enabled"])
    params["soft_stuck"] = _merge(_SOFT_DEFAULTS, params["soft_stuck"])
    params["zero_kill"] = _merge(_ZERO_DEFAULTS, params["zero_kill"])
    params["heartbeat"] = _merge(_HEARTBEAT_DEFAULTS, params["heartbeat"])
    params["occlusion_unstuck"] = occlusion_unstuck_params(
        params.get("occlusion_unstuck")
    )
    return params


class SafetyWatchdog:
    """软卡死 + 收益兜底；``update`` 返回 ``(active, request, reason)``。"""

    def __init__(self, params: dict | None = None, profile_path: Path | str | None = None) -> None:
        self._params = dict(params) if params is not None else load_watchdog_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"watchdog 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._key_ttl = max(0.01, float(self._params["key_ttl_sec"]))
        self._ttl_pad = max(0.0, float(self._params["ttl_pad_sec"]))

        soft = self._params["soft_stuck"]
        self._soft_enabled = self._enabled and bool(soft["enabled"])
        self._window = max(0.1, float(soft["window_sec"]))
        self._area = max(1.0, float(soft["area_px"]))
        self._replan_threshold = max(1, int(soft["replan_threshold"]))
        self._min_samples = max(2, int(soft["min_samples"]))
        self._max_escapes = max(1, int(soft["max_escapes"]))
        self._escape_hold = max(0.0, float(soft["escape_hold_sec"]))
        self._escape_cooldown = max(0.0, float(soft["escape_cooldown_sec"]))
        self._escape_left = tuple(str(key).lower() for key in soft["escape_keys_left"] or ())
        self._escape_right = tuple(str(key).lower() for key in soft["escape_keys_right"] or ())
        self._on_exhausted = str(soft["on_exhausted"]).lower()

        zero = self._params["zero_kill"]
        self._zero_enabled = self._enabled and bool(zero["enabled"])
        self._remind_sec = max(0.0, float(zero["remind_sec"]))
        self._remind_cooldown = max(0.0, float(zero["cooldown_sec"]))
        self._consider_casts = bool(zero["consider_combat_casts"])

        self._box_min_x = 0.0
        self._box_max_x = 0.0
        self._box_min_y = 0.0
        self._box_max_y = 0.0
        self._box_since: float | None = None
        self._box_samples = 0
        self._replans: deque[float] = deque()
        self._escape_until = 0.0
        self._escape_ready_at = 0.0
        self._escapes = 0
        self._stopped = False
        self._alarms: deque[str] = deque()
        self._rng = random.Random()
        self._last_reason = "init"
        self._started_at: float | None = None
        self._last_exp: int | None = None
        self._last_reward_at: float | None = None
        self._exp_seen = False
        self._last_cast_at: float | None = None
        self._next_remind_at = 0.0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    def state(self) -> dict:
        return {
            "enabled": self._enabled,
            "reason": self._last_reason,
            "escapes": self._escapes,
            "stopped": self._stopped,
            "replans_in_window": len(self._replans),
            "samples": self._box_samples,
            "zero_kill": self._zero_enabled,
        }

    def pop_alarms(self) -> tuple[str, ...]:
        alarms = tuple(self._alarms)
        self._alarms.clear()
        return alarms

    def reset(self) -> None:
        """急停 / 换图 / 人工恢复：清空软卡死与收益计时。"""
        self._box_since = None
        self._box_samples = 0
        self._replans.clear()
        self._escape_until = 0.0
        self._escape_ready_at = 0.0
        self._escapes = 0
        self._stopped = False
        self._alarms.clear()
        self._last_reason = "reset"
        self._started_at = None
        self._last_exp = None
        self._last_reward_at = None
        self._exp_seen = False
        self._last_cast_at = None
        self._next_remind_at = 0.0

    # ---- 运行时信号 -----------------------------------------------------

    def note_replan(self, now: float) -> None:
        if self._soft_enabled:
            self._replans.append(float(now))

    def note_progress(self, now: float) -> None:
        if not self._soft_enabled:
            return
        self._replans.clear()
        # 有进展就从当前位置重新累积「小范围停留」窗口，避免旧窗口残留。
        self._box_since = None
        self._box_samples = 0
        if not self._stopped:
            self._escapes = 0

    def note_combat(self, now: float) -> None:
        self._last_cast_at = float(now)

    # ---- 每帧决策 -------------------------------------------------------

    def update(
        self, world: WorldState, now: float, dt: float = 0.0
    ) -> tuple[bool, KeyRequest | None, str]:
        if not self._enabled:
            return False, None, "disabled"
        self._update_reward(world, now)
        if not self._soft_enabled:
            return False, None, "idle"

        if self._stopped:
            return True, self._request_empty(), "soft_stuck:stopped"

        # 脱困按住/冷却期间不累积新的「小范围窗口」，否则窗口会在冷却中提前成熟。
        if now < self._escape_until:
            self._last_reason = "soft_stuck:escape"
            return True, self._press(self._escape_keys(), self._escape_until, now), self._last_reason
        if now < self._escape_ready_at:
            self._last_reason = "soft_stuck:cooldown"
            return False, None, self._last_reason

        self._observe_box(now, float(world.wx), float(world.wy))
        # 只统计当前「小范围窗口」开始后的重规划。
        while self._replans and self._box_since is not None and self._replans[0] < self._box_since:
            self._replans.popleft()

        if self._is_stuck(now):
            if self._escapes >= self._max_escapes:
                self._alarms.append("soft_stuck_giveup")
                if self._on_exhausted == "stop":
                    self._stopped = True
                    self._last_reason = "soft_stuck:giveup"
                    return True, self._request_empty(), self._last_reason
                # 只报警不夺权：清空窗口并进入冷却，避免每帧重复告警。
                self._escapes = 0
                self._escape_ready_at = now + self._escape_cooldown
                self._box_since = None
                self._box_samples = 0
                self._replans.clear()
                self._last_reason = "soft_stuck:alarm"
                return False, None, self._last_reason
            keys = self._escape_keys()
            self._escapes += 1
            self._escape_until = now + self._escape_hold
            self._escape_ready_at = self._escape_until + self._escape_cooldown
            self._box_since = None
            self._box_samples = 0
            self._replans.clear()
            self._last_reason = "soft_stuck:escape"
            return True, self._press(keys, self._escape_until, now), self._last_reason

        self._last_reason = "idle"
        return False, None, self._last_reason

    # ---- 软卡死判定 -----------------------------------------------------

    def _observe_box(self, now: float, x: float, y: float) -> None:
        """维护「当前位置附近 area×area 小框」的起始时间与采样数。"""
        if self._box_since is None:
            self._box_since = now
            self._box_min_x = self._box_max_x = x
            self._box_min_y = self._box_max_y = y
            self._box_samples = 1
            return
        new_min_x = min(self._box_min_x, x)
        new_max_x = max(self._box_max_x, x)
        new_min_y = min(self._box_min_y, y)
        new_max_y = max(self._box_max_y, y)
        if new_max_x - new_min_x > self._area or new_max_y - new_min_y > self._area:
            # 走出小框：从当前位置重新开始计时，旧重规划不再计入。
            self._box_since = now
            self._box_min_x = self._box_max_x = x
            self._box_min_y = self._box_max_y = y
            self._box_samples = 1
            self._replans.clear()
            return
        self._box_min_x, self._box_max_x = new_min_x, new_max_x
        self._box_min_y, self._box_max_y = new_min_y, new_max_y
        self._box_samples += 1

    def _is_stuck(self, now: float) -> bool:
        if self._box_since is None:
            return False
        if self._box_samples < self._min_samples:
            return False
        if now - self._box_since < self._window:
            return False
        return len(self._replans) >= self._replan_threshold

    def _escape_keys(self) -> tuple[str, ...]:
        return self._escape_right if self._rng.random() < 0.5 else self._escape_left

    # ---- 收益兜底 -------------------------------------------------------

    def _update_reward(self, world: WorldState, now: float) -> None:
        if not self._zero_enabled:
            return
        if self._started_at is None:
            self._started_at = now
        bar = getattr(world, "status_bar", None)
        exp = None if bar is None else bar.exp_int
        if exp is not None:
            self._exp_seen = True
            if self._last_exp is not None and exp > self._last_exp:
                self._last_reward_at = now
            self._last_exp = int(exp)
        if now - self._started_at < self._remind_sec:
            return
        if self._exp_seen:
            reference = self._last_reward_at if self._last_reward_at is not None else self._started_at
        elif self._consider_casts:
            reference = self._last_cast_at if self._last_cast_at is not None else self._started_at
        else:
            reference = self._started_at
        if now - reference >= self._remind_sec and now >= self._next_remind_at:
            self._alarms.append("zero_kill_remind")
            self._next_remind_at = now + self._remind_cooldown

    # ---- 输出 -----------------------------------------------------------

    def _request_empty(self) -> KeyRequest:
        return KeyRequest(keys=(), priority=SAFETY, ttl=self._key_ttl)

    def _press(self, keys: tuple[str, ...], until: float, now: float) -> KeyRequest:
        ttl = max(self._ttl_pad, until - now + self._ttl_pad)
        return KeyRequest(keys=tuple(keys), priority=SAFETY, ttl=ttl)


class HeartbeatWatchdog:
    """感知/主循环心跳；超时通过回调走仲裁器急停。"""

    def __init__(
        self,
        params: dict,
        *,
        on_stall: Callable[[str], None],
        should_check: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        name: str = "runtime-heartbeat",
    ) -> None:
        self._enabled = bool(params.get("enabled", False))
        self._tick_stall = max(0.05, float(params.get("tick_stall_sec", 2.0)))
        self._startup_grace = max(0.0, float(params.get("startup_grace_sec", 8.0)))
        self._interval = max(0.02, float(params.get("check_interval_sec", 0.5)))
        self._on_stall = on_stall
        self._should_check = should_check
        self._clock = clock
        self._name = name
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_touch = clock()
        self._seen_tick = False
        self._fired = False
        self.last_error = ""

    @property
    def enabled(self) -> bool:
        return self._enabled

    def state(self) -> dict:
        return {
            "enabled": self._enabled,
            "fired": self._fired,
            "seen_tick": self._seen_tick,
            "tick_stall_sec": self._tick_stall,
        }

    def start(self) -> None:
        if not self._enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def touch(self) -> None:
        with self._lock:
            self._last_touch = self._clock()
            self._seen_tick = True

    def rearm(self) -> None:
        with self._lock:
            self._fired = False
            self._last_touch = self._clock()
            self._seen_tick = True

    def check_once(self, now: float | None = None) -> bool:
        if not self._enabled:
            return False
        if self._should_check is not None:
            try:
                if not self._should_check():
                    return False
            except Exception:
                return False
        with self._lock:
            if self._fired:
                return False
            moment = self._clock() if now is None else float(now)
            limit = self._tick_stall if self._seen_tick else self._startup_grace
            if moment - self._last_touch < limit:
                return False
            self._fired = True
        try:
            self._on_stall("perception_stall")
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        return True

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.check_once()
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
