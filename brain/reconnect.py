"""第 4 层 Safety 子模块（T5.2）：断线 / 回登录界面 / 公告弹窗的重连状态机。

职责边界：

- **只消费** ``WorldState.alerts``（第 1 层弹窗模板匹配结果），
  **只产出** ``KeyRequest(priority=SAFETY)``；不 import ``input/``、不碰硬件；
- 由 :class:`brain.safety.Safety` 持有并优先调度；激活时 Brain 掌权者切到
  ``Safety``，主循环停发 NAV/COMBAT，所有登录按键仍经 ``CommandArbiter`` 出口。

状态机::

    idle ──连续 confirm_frames 帧命中──► stopping（全松，stop_hold_sec）
      │                                      ├─ auto_reconnect=false ──► 停手等待告警消失
      │                                      └─ auto_reconnect=true  ──► running（登录步骤）
      │                                                                     │
      │                                                              finishing（等地图就绪）
      │                                                                     │
      └────────────── recovered（交还 Patrol）◄──────────────────────────────┘
                        failed（超时/步骤异常：安全停机，等告警消失后恢复）

登录步骤全部配置化（``safety_profile.reconnect.steps``）：每步可配
``keys / hold_sec / wait_sec / timeout_sec``；步骤之间返回空键，确保不会
一边跑图一边按登录键。``dismiss_alerts``（公告弹窗）走独立的短按键节流。

安全降级：

- 模板缺失时第 1 层根本不会产生对应告警，本模块永不触发，不会误重连；
- ``auto_reconnect=false`` 或步骤为空时只做「全松停手」，等告警消失后交还；
- ``map_ready_provider`` 可选注入（运行时用状态栏可用性 + ready 判定），
  默认不强制，避免状态栏未标定时卡死在重连流程；
- 失败/超时一律进入 ``failed`` 安全停机，绝不在登录界面按移动键。
"""

from __future__ import annotations

import json

from pathlib import Path
from typing import Callable

from contracts import SAFETY, KeyRequest, WorldState

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"

_REQUIRED_KEYS = (
    "enabled",
    "confirm_frames",
    "trigger_alerts",
    "dismiss_alerts",
    "dismiss_keys",
    "dismiss_hold_sec",
    "dismiss_cooldown_sec",
    "dismiss_max_presses",
    "auto_reconnect",
    "stop_hold_sec",
    "steps",
    "clear_confirm_frames",
    "finish_hold_sec",
    "finish_timeout_sec",
    "resume_after_fail",
    "map_ready_required",
    "key_ttl_sec",
    "ttl_pad_sec",
)

IDLE = "idle"
STOPPING = "stopping"
RUNNING = "running"
FINISHING = "finishing"
FAILED = "failed"
DISMISSING = "dismissing"


def _parse_steps(raw) -> list[dict]:
    steps: list[dict] = []
    for index, item in enumerate(raw or ()):
        if not isinstance(item, dict):
            raise ValueError(f"reconnect.steps[{index}] 不是对象")
        missing = [key for key in ("name", "keys", "hold_sec", "wait_sec", "timeout_sec") if key not in item]
        if missing:
            raise ValueError(f"reconnect.steps[{index}] 缺少字段: {missing}")
        keys = tuple(str(key).lower() for key in item["keys"] or ())
        hold = max(0.0, float(item["hold_sec"]))
        wait = max(0.0, float(item["wait_sec"]))
        timeout = max(hold + wait, float(item["timeout_sec"]))
        steps.append(
            {
                "name": str(item["name"]),
                "keys": keys,
                "hold_sec": hold,
                "wait_sec": wait,
                "timeout_sec": timeout,
            }
        )
    return steps


def load_reconnect_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``safety_profile.reconnect`` 段；缺字段直接报错，不兜底。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("reconnect")
    if not isinstance(section, dict):
        raise ValueError("safety_profile 缺少 reconnect 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"safety_profile.reconnect 缺少字段: {missing}")
    params = dict(section)
    for key in _REQUIRED_KEYS:
        if key in ("enabled", "auto_reconnect", "resume_after_fail", "map_ready_required"):
            params[key] = bool(params[key])
        elif key in ("trigger_alerts", "dismiss_alerts", "dismiss_keys", "steps"):
            continue
        else:
            params[key] = float(params[key])
    params["confirm_frames"] = max(1, int(params["confirm_frames"]))
    params["clear_confirm_frames"] = max(1, int(params["clear_confirm_frames"]))
    params["trigger_alerts"] = tuple(str(name) for name in params["trigger_alerts"] or ())
    params["dismiss_alerts"] = tuple(str(name) for name in params["dismiss_alerts"] or ())
    params["dismiss_keys"] = tuple(str(key).lower() for key in params["dismiss_keys"] or ())
    params["steps"] = _parse_steps(params["steps"])
    if params["key_ttl_sec"] <= 0:
        raise ValueError("reconnect.key_ttl_sec 必须为正")
    if not params["trigger_alerts"]:
        raise ValueError("reconnect.trigger_alerts 不能为空")
    return params


class ReconnectGuard:
    """断线重连状态机；``update`` 返回 ``(active, request, reason)``。"""

    def __init__(
        self,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        map_ready_provider: Callable[[], bool] | None = None,
    ) -> None:
        self._params = dict(params) if params is not None else load_reconnect_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"reconnect 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._confirm_frames = max(1, int(self._params["confirm_frames"]))
        self._trigger_alerts = tuple(str(name) for name in self._params["trigger_alerts"])
        self._dismiss_alerts = tuple(str(name) for name in self._params["dismiss_alerts"])
        self._dismiss_keys = tuple(str(key).lower() for key in self._params["dismiss_keys"])
        self._dismiss_hold = max(0.0, float(self._params["dismiss_hold_sec"]))
        self._dismiss_cooldown = max(0.0, float(self._params["dismiss_cooldown_sec"]))
        self._dismiss_max_presses = max(1, int(self._params["dismiss_max_presses"]))
        self._auto_reconnect = bool(self._params["auto_reconnect"])
        self._stop_hold = max(0.0, float(self._params["stop_hold_sec"]))
        self._steps: list[dict] = list(self._params["steps"])
        self._clear_confirm_frames = max(1, int(self._params["clear_confirm_frames"]))
        self._finish_hold = max(0.0, float(self._params["finish_hold_sec"]))
        self._finish_timeout = max(0.0, float(self._params["finish_timeout_sec"]))
        self._resume_after_fail = bool(self._params["resume_after_fail"])
        self._map_ready_required = bool(self._params["map_ready_required"])
        self._key_ttl = float(self._params["key_ttl_sec"])
        self._ttl_pad = max(0.0, float(self._params["ttl_pad_sec"]))
        self._map_ready_provider = map_ready_provider

        self._state = IDLE
        self._state_since = 0.0
        self._hits = 0
        self._dismiss_hits = 0
        self._clear_hits = 0
        self._dismiss_clear_hits = 0
        self._last_trigger_at: float | None = None
        self._step_index = 0
        self._step_started = 0.0
        self._press_until = 0.0
        self._next_dismiss_at = 0.0
        self._dismiss_presses = 0
        self.attempts = 0
        self.last_reason = "init"

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def active(self) -> bool:
        return self._state != IDLE

    @property
    def owned_alerts(self) -> frozenset[str]:
        """本模块负责的告警：Safety 的通用停手不应抢先处理它们。"""
        if not self._enabled:
            return frozenset()
        owned = set(self._trigger_alerts)
        if self._dismiss_keys:
            owned.update(self._dismiss_alerts)
        return frozenset(owned)

    def state(self) -> dict:
        step_name = ""
        if 0 <= self._step_index < len(self._steps):
            step_name = str(self._steps[self._step_index]["name"])
        return {
            "enabled": self._enabled,
            "state": self._state,
            "step": self._step_index,
            "step_name": step_name,
            "step_total": len(self._steps),
            "attempts": self.attempts,
            "hits": self._hits,
            "dismiss_presses": self._dismiss_presses,
            "last_reason": self.last_reason,
            "auto_reconnect": self._auto_reconnect,
        }

    def reset(self) -> None:
        """急停 / 人工接管：中止当前流程，下次告警重新从确认开始。"""
        self._state = IDLE
        self._hits = 0
        self._dismiss_hits = 0
        self._clear_hits = 0
        self._dismiss_clear_hits = 0
        self._last_trigger_at = None
        self._step_index = 0
        self._step_started = 0.0
        self._press_until = 0.0
        self._next_dismiss_at = 0.0
        self._dismiss_presses = 0
        self.last_reason = "reset"

    # ---- 每帧决策 -------------------------------------------------------

    def update(
        self, world: WorldState, now: float, dt: float = 0.0
    ) -> tuple[bool, KeyRequest | None, str]:
        if not self._enabled:
            return False, None, "disabled"

        alerts = frozenset(str(name) for name in (getattr(world, "alerts", ()) or ()))
        trigger = bool(alerts.intersection(self._trigger_alerts))
        dismiss = bool(alerts.intersection(self._dismiss_alerts))

        if trigger:
            self._last_trigger_at = now
            self._clear_hits = 0
            if self._state == DISMISSING:
                self._dismiss_clear_hits = 0
                self._dismiss_hits = 0
            if self._state in (IDLE, DISMISSING):
                self._hits += 1
                if self._hits >= self._confirm_frames:
                    self._begin(now)
                elif self._state == DISMISSING:
                    # 公告弹窗处理中确认出掉线：先保持全松，等待连续确认。
                    return True, self._request_empty(), "dismiss:reconnect_pending"
                else:
                    return False, None, "confirming"
        else:
            if self._state in (IDLE, DISMISSING):
                self._hits = 0
            elif self._state != IDLE:
                self._clear_hits += 1

        if self._state == IDLE:
            return self._idle(now, dismiss)

        if self._state == DISMISSING:
            return self._dismissing(now, dismiss)

        if self._state == STOPPING:
            if now - self._state_since < self._stop_hold:
                return True, self._request_empty(), "reconnect:stop_hold"
            if self._auto_reconnect and self._steps:
                self._start_step(0, now)
                self._state = RUNNING
            else:
                # 安全停机策略：不按任何键，直到告警消失并稳定。
                if self._can_recover(now):
                    return self._recover()
                return True, self._request_empty(), "reconnect:hold"

        if self._state == RUNNING:
            return self._running(now)

        if self._state == FINISHING:
            if self._can_recover(now):
                return self._recover()
            if now - self._state_since > self._finish_timeout:
                self._fail(now, "finish_timeout")
                return True, self._request_empty(), "reconnect:failed:finish_timeout"
            return True, self._request_empty(), "reconnect:finishing:wait_clear"

        # FAILED：安全停机，等告警消失后（可配置）恢复。
        if self._can_recover(now):
            return self._recover()
        return True, self._request_empty(), "reconnect:failed"

    # ---- 子状态 ---------------------------------------------------------

    def _idle(self, now: float, dismiss: bool) -> tuple[bool, KeyRequest | None, str]:
        if not dismiss or not self._dismiss_keys:
            self._dismiss_hits = 0
            return False, None, "idle"
        self._dismiss_hits += 1
        if self._dismiss_hits < self._confirm_frames:
            return False, None, "dismiss_confirming"
        self._state = DISMISSING
        self._state_since = now
        self._dismiss_clear_hits = 0
        self._dismiss_presses = 0
        self._press_until = 0.0
        self._next_dismiss_at = now
        self.last_reason = "dismiss:notice_popup"
        return self._dismissing(now, dismiss=True)

    def _dismissing(self, now: float, dismiss: bool) -> tuple[bool, KeyRequest | None, str]:
        if not dismiss:
            self._dismiss_clear_hits += 1
            if self._dismiss_clear_hits >= self._clear_confirm_frames:
                self._dismiss_hits = 0
                self._dismiss_presses = 0
                self._state = IDLE
                self.last_reason = "dismiss:cleared"
                return False, None, "dismiss:cleared"
            return True, self._request_empty(), "dismiss:clear_wait"
        self._dismiss_clear_hits = 0
        if now < self._press_until:
            ttl = max(self._ttl_pad, self._press_until - now + self._ttl_pad)
            return (
                True,
                KeyRequest(keys=self._dismiss_keys, priority=SAFETY, ttl=ttl),
                "dismiss:press",
            )
        if now >= self._next_dismiss_at and self._dismiss_presses < self._dismiss_max_presses:
            self._dismiss_presses += 1
            self._press_until = now + self._dismiss_hold
            self._next_dismiss_at = now + self._dismiss_hold + self._dismiss_cooldown
            ttl = max(self._ttl_pad, self._dismiss_hold + self._ttl_pad)
            return (
                True,
                KeyRequest(keys=self._dismiss_keys, priority=SAFETY, ttl=ttl),
                "dismiss:press",
            )
        return True, self._request_empty(), "dismiss:wait"

    def _running(self, now: float) -> tuple[bool, KeyRequest | None, str]:
        if self._step_index >= len(self._steps):
            self._state = FINISHING
            self._state_since = now
            return True, self._request_empty(), "reconnect:finishing"
        step = self._steps[self._step_index]
        name = str(step["name"])
        if now - self._step_started > float(step["timeout_sec"]):
            self._fail(now, f"step_timeout:{name}")
            return True, self._request_empty(), f"reconnect:failed:step_timeout:{name}"
        if now < self._press_until and step["keys"]:
            ttl = max(self._ttl_pad, self._press_until - now + self._ttl_pad)
            return (
                True,
                KeyRequest(keys=tuple(step["keys"]), priority=SAFETY, ttl=ttl),
                f"reconnect:{name}:press",
            )
        if now < self._step_started + float(step["hold_sec"]) + float(step["wait_sec"]):
            return True, self._request_empty(), f"reconnect:{name}:wait"
        self._step_index += 1
        if self._step_index >= len(self._steps):
            self._state = FINISHING
            self._state_since = now
            return True, self._request_empty(), "reconnect:finishing"
        self._start_step(self._step_index, now)
        return self._running(now)

    # ---- 内部 -----------------------------------------------------------

    def _begin(self, now: float) -> None:
        self._state = STOPPING
        self._state_since = now
        self._hits = 0
        self._dismiss_hits = 0
        self._clear_hits = 0
        self._step_index = 0
        self._press_until = 0.0
        self.attempts += 1
        self.last_reason = "reconnect:begin"

    def _start_step(self, index: int, now: float) -> None:
        self._step_index = index
        self._step_started = now
        step = self._steps[index]
        self._press_until = now + float(step["hold_sec"])

    def _fail(self, now: float, reason: str) -> None:
        self._state = FAILED
        self._state_since = now
        self.last_reason = f"reconnect:failed:{reason}"

    def _can_recover(self, now: float) -> bool:
        if self._clear_hits < self._clear_confirm_frames:
            return False
        if self._last_trigger_at is not None and now - self._last_trigger_at < self._finish_hold:
            return False
        if self._state == FAILED and not self._resume_after_fail:
            return False
        return self._map_ready()

    def _map_ready(self) -> bool:
        if not self._map_ready_required:
            return True
        if self._map_ready_provider is None:
            return False
        try:
            return bool(self._map_ready_provider())
        except Exception:
            return False

    def _recover(self) -> tuple[bool, KeyRequest | None, str]:
        self.reset()
        self.last_reason = "recovered"
        return False, None, "recovered"

    def _request_empty(self) -> KeyRequest:
        return KeyRequest(keys=(), priority=SAFETY, ttl=self._key_ttl)
