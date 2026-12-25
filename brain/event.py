"""第 4 层 Event 地图事件（T5.3）：红点避人 / 定时解符文 / 高价值掉落拾取。

职责边界：

- **只消费** ``WorldState`` 的透传观测：``red_dots``（世界坐标）、``rune_pos``
  （世界坐标）、``drops``（主画面像素框）+ ``yolo_player / cv_player`` 脚底；
- **只产出** ``KeyRequest(priority=EVENT)``；不 import ``input/``、不碰硬件；
- 抢占顺序由 Brain 保证：``Safety > Event > Combat > Patrol``；本模块激活时
  主循环停发 NAV/COMBAT，所有按键仍经 ``CommandArbiter`` 单一出口。

三个事件各自独立配置、独立冷却：

1. **红点避人**：任意红点（其他玩家）在 ``radius_x/y`` 内持续 ``trigger_sec``
   才触发，随后全松停手 ``pause_sec``，冷却 ``cooldown_sec``。
   红点来自小地图、Y 为身体中心（未加 ``minimap_dot_y_offset_px``），
   ``radius_y_px`` 需覆盖该常数偏差；``action="channel"``（换线）按蓝图
   「仅参考预留」处理：回退为 pause 并在状态里标记 ``channel_reserved``。
2. **解符文**：``rune_pos`` 在触发半径内且冷却就绪，连续 ``confirm_frames`` 帧
   确认后按 ``key`` 一次；符文检测由第 1 层小地图模板提供，模板缺失则
   ``rune_pos`` 恒 None，本模块自然降级。
3. **掉落拾取**：只认 ``valuable_class_ids / valuable_names`` 显式声明的掉落，
   框位必须未桥接、未过期、分数达标且在人物脚底附近；短暂按 ``pickup_key``
   后立即交还，冷却期内不重复拾取。两个过滤器都为空 = 不启用掉落拾取。

本模块纯 Python 无 IO，时间由调用方传入，可离线单测与回放。
"""

from __future__ import annotations

import json

from pathlib import Path
from typing import Any

from contracts import EVENT, KeyRequest, WorldState

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "event_profile.json"

_REQUIRED_KEYS = ("enabled", "key_ttl_sec", "ttl_pad_sec", "red_dot", "rune", "drops")

_RED_DEFAULTS = {
    "enabled": False,
    "radius_x_px": 120.0,
    "radius_y_px": 90.0,
    "trigger_sec": 3.0,
    "pause_sec": 2.0,
    "cooldown_sec": 5.0,
    "action": "pause",
}
_RUNE_DEFAULTS = {
    "enabled": False,
    "trigger_radius_x_px": 90.0,
    "trigger_radius_y_px": 80.0,
    "confirm_frames": 2,
    "key": "up",
    "hold_sec": 0.08,
    "cooldown_sec": 60.0,
}
_DROP_DEFAULTS = {
    "enabled": False,
    "valuable_class_ids": [],
    "valuable_names": [],
    "min_score": 0.35,
    "max_age_sec": 0.5,
    "radius_x_px": 80.0,
    "radius_y_above_px": 70.0,
    "radius_y_below_px": 40.0,
    "confirm_frames": 2,
    "pickup_key": "z",
    "hold_sec": 0.06,
    "cooldown_sec": 0.8,
}


def _merge(defaults: dict, raw) -> dict:
    section = dict(defaults)
    if isinstance(raw, dict):
        section.update(raw)
    return section


def load_event_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``event_profile``；缺失子段按「该事件未启用」优雅降级。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_KEYS if key not in profile]
    if missing:
        raise ValueError(f"event_profile 缺少字段: {missing}")
    params = dict(profile)
    params["enabled"] = bool(params["enabled"])
    params["key_ttl_sec"] = float(params["key_ttl_sec"])
    params["ttl_pad_sec"] = float(params["ttl_pad_sec"])
    if params["key_ttl_sec"] <= 0:
        raise ValueError("event.key_ttl_sec 必须为正")
    params["red_dot"] = _merge(_RED_DEFAULTS, params["red_dot"])
    params["rune"] = _merge(_RUNE_DEFAULTS, params["rune"])
    params["drops"] = _merge(_DROP_DEFAULTS, params["drops"])
    return params


class EventManager:
    """地图事件状态机；``update`` 返回 ``(active, request, reason)``。"""

    def __init__(
        self, params: dict | None = None, profile_path: Path | str | None = None
    ) -> None:
        self._params = dict(params) if params is not None else load_event_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"event 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._key_ttl = float(self._params["key_ttl_sec"])
        self._ttl_pad = max(0.0, float(self._params["ttl_pad_sec"]))

        red = self._params["red_dot"]
        self._red_enabled = bool(red["enabled"])
        self._red_rx = max(0.0, float(red["radius_x_px"]))
        self._red_ry = max(0.0, float(red["radius_y_px"]))
        self._red_trigger = max(0.0, float(red["trigger_sec"]))
        self._red_pause = max(0.0, float(red["pause_sec"]))
        self._red_cooldown = max(0.0, float(red["cooldown_sec"]))
        self._red_action = str(red["action"]).lower()
        self._red_channel_reserved = self._red_action == "channel"
        if self._red_action not in ("pause", "channel"):
            self._red_enabled = False

        rune = self._params["rune"]
        self._rune_enabled = bool(rune["enabled"]) and bool(str(rune["key"]).strip())
        self._rune_rx = max(0.0, float(rune["trigger_radius_x_px"]))
        self._rune_ry = max(0.0, float(rune["trigger_radius_y_px"]))
        self._rune_confirm = max(1, int(rune["confirm_frames"]))
        self._rune_key = str(rune["key"]).strip().lower()
        self._rune_hold = max(0.0, float(rune["hold_sec"]))
        self._rune_cooldown = max(0.0, float(rune["cooldown_sec"]))

        drops = self._params["drops"]
        self._drop_class_ids = frozenset(int(value) for value in drops["valuable_class_ids"] or ())
        self._drop_names = tuple(str(name) for name in drops["valuable_names"] or ())
        self._drop_enabled = (
            bool(drops["enabled"])
            and bool(str(drops["pickup_key"]).strip())
            and bool(self._drop_class_ids or self._drop_names)
        )
        self._drop_min_score = float(drops["min_score"])
        self._drop_max_age = max(0.0, float(drops["max_age_sec"]))
        self._drop_rx = max(0.0, float(drops["radius_x_px"]))
        self._drop_above = max(0.0, float(drops["radius_y_above_px"]))
        self._drop_below = max(0.0, float(drops["radius_y_below_px"]))
        self._drop_confirm = max(1, int(drops["confirm_frames"]))
        self._drop_key = str(drops["pickup_key"]).strip().lower()
        self._drop_hold = max(0.0, float(drops["hold_sec"]))
        self._drop_cooldown = max(0.0, float(drops["cooldown_sec"]))

        self._red_since: float | None = None
        self._red_pause_until = 0.0
        self._red_ready_at = 0.0
        self._rune_hits = 0
        self._rune_press_until = 0.0
        self._rune_ready_at = 0.0
        self._drop_hits = 0
        self._drop_sig: tuple | None = None
        self._drop_press_until = 0.0
        self._drop_ready_at = 0.0

        self.last_reason = "init"
        self.red_count = 0
        self.rune_count = 0
        self.drop_count = 0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    def state(self) -> dict:
        return {
            "enabled": self._enabled,
            "reason": self.last_reason,
            "red_runs": self.red_count,
            "rune_presses": self.rune_count,
            "drop_picks": self.drop_count,
            "channel_reserved": self._red_channel_reserved,
        }

    def reset(self) -> None:
        """急停 / 换图：清所有停留计时、按压窗口与冷却。"""
        self._red_since = None
        self._red_pause_until = 0.0
        self._red_ready_at = 0.0
        self._rune_hits = 0
        self._rune_press_until = 0.0
        self._rune_ready_at = 0.0
        self._drop_hits = 0
        self._drop_sig = None
        self._drop_press_until = 0.0
        self._drop_ready_at = 0.0
        self.last_reason = "reset"

    # ---- 每帧决策 -------------------------------------------------------

    def update(
        self, world: WorldState, now: float, dt: float = 0.0
    ) -> tuple[bool, KeyRequest | None, str]:
        if not self._enabled:
            return False, None, "disabled"

        # 红点停留计时：任意红点持续在半径内才累计，离开即清零。
        red_near = self._red_near(world) if self._red_enabled else False
        if self._red_enabled:
            if red_near:
                if self._red_since is None:
                    self._red_since = now
            else:
                self._red_since = None

        # 1) 红点停手窗口（最高优先）。
        if now < self._red_pause_until:
            return True, self._request_empty(), "red_pause"
        if (
            self._red_enabled
            and self._red_since is not None
            and now >= self._red_ready_at
            and now - self._red_since >= self._red_trigger
        ):
            self._red_pause_until = now + self._red_pause
            self._red_ready_at = self._red_pause_until + self._red_cooldown
            self._red_since = now
            self.red_count += 1
            reason = "red_pause:trigger"
            if self._red_channel_reserved:
                reason = "red_pause:channel_reserved"
            self.last_reason = reason
            return True, self._request_empty(), reason

        # 2) 符文按压窗口。
        if now < self._rune_press_until:
            self.last_reason = "rune:press"
            return True, self._press(self._rune_key, self._rune_press_until, now), "rune:press"

        # 3) 符文触发：附近 + 冷却就绪 + 连续确认。
        rune_near = self._rune_near(world) if self._rune_enabled else False
        if self._rune_enabled and rune_near and now >= self._rune_ready_at:
            self._rune_hits += 1
            if self._rune_hits >= self._rune_confirm:
                self._rune_hits = 0
                self._rune_press_until = now + self._rune_hold
                self._rune_ready_at = self._rune_press_until + self._rune_cooldown
                self.rune_count += 1
                self.last_reason = "rune"
                return True, self._press(self._rune_key, self._rune_press_until, now), "rune"
        elif not rune_near:
            self._rune_hits = 0

        # 4) 掉落按压窗口。
        if now < self._drop_press_until:
            self.last_reason = "drop:press"
            return True, self._press(self._drop_key, self._drop_press_until, now), "drop:press"

        # 5) 高价值掉落：附近 + 新鲜 + 连续确认。
        candidate = self._best_drop(world, now) if self._drop_enabled else None
        if candidate is not None and now >= self._drop_ready_at:
            signature, _ = candidate
            if signature == self._drop_sig:
                self._drop_hits += 1
            else:
                self._drop_sig = signature
                self._drop_hits = 1
            if self._drop_hits >= self._drop_confirm:
                self._drop_hits = 0
                self._drop_sig = None
                self._drop_press_until = now + self._drop_hold
                self._drop_ready_at = self._drop_press_until + self._drop_cooldown
                self.drop_count += 1
                self.last_reason = "drop"
                return True, self._press(self._drop_key, self._drop_press_until, now), "drop"
        else:
            self._drop_sig = None
            self._drop_hits = 0

        self.last_reason = "idle"
        return False, None, "idle"

    # ---- 判定辅助 -------------------------------------------------------

    def _red_near(self, world: WorldState) -> bool:
        for point in getattr(world, "red_dots", ()) or ():
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                continue
            if abs(x - world.wx) <= self._red_rx and abs(y - world.wy) <= self._red_ry:
                return True
        return False

    def _rune_near(self, world: WorldState) -> bool:
        pos = getattr(world, "rune_pos", None)
        if pos is None:
            return False
        try:
            x, y = float(pos[0]), float(pos[1])
        except (TypeError, ValueError, IndexError):
            return False
        return abs(x - world.wx) <= self._rune_rx and abs(y - world.wy) <= self._rune_ry

    def _player_feet(self, world: WorldState) -> tuple[float, float] | None:
        for key in ("cv_player", "yolo_player"):
            player = getattr(world, key, None)
            if not isinstance(player, dict):
                continue
            if key == "cv_player" and player.get("fresh") is False:
                continue
            feet = player.get("feet")
            if feet is None:
                continue
            try:
                return float(feet[0]), float(feet[1])
            except (TypeError, ValueError, IndexError):
                continue
        return None

    def _best_drop(
        self, world: WorldState, now: float
    ) -> tuple[tuple, dict[str, Any]] | None:
        feet = self._player_feet(world)
        if feet is None:
            return None
        best: tuple[float, tuple, dict[str, Any]] | None = None
        for raw in getattr(world, "drops", ()) or ():
            if not isinstance(raw, dict):
                continue
            if raw.get("bridged"):
                continue
            if str(raw.get("state", "live")) not in ("live", ""):
                continue
            try:
                cls = int(raw["cls"])
                score = float(raw["score"])
                cx = float(raw["cx"])
                cy = float(raw["cy"])
                obs_ts = float(raw["obs_ts"])
            except (KeyError, TypeError, ValueError):
                continue
            if score < self._drop_min_score or now - obs_ts > self._drop_max_age:
                continue
            name = str(raw.get("name", ""))
            if not self._is_valuable(cls, name):
                continue
            dx = cx - feet[0]
            dy = cy - feet[1]
            if abs(dx) > self._drop_rx:
                continue
            if dy < -self._drop_above or dy > self._drop_below:
                continue
            signature = (cls, name, int(dx // 24), int(dy // 24))
            distance = abs(dx) + abs(dy)
            if best is None or distance < best[0]:
                best = (distance, signature, raw)
        if best is None:
            return None
        return best[1], best[2]

    def _is_valuable(self, cls: int, name: str) -> bool:
        if cls in self._drop_class_ids:
            return True
        folded = name.casefold()
        return any(token.casefold() in folded for token in self._drop_names)

    # ---- 输出 -----------------------------------------------------------

    def _request_empty(self) -> KeyRequest:
        return KeyRequest(keys=(), priority=EVENT, ttl=self._key_ttl)

    def _press(self, key: str, until: float, now: float) -> KeyRequest:
        ttl = max(self._ttl_pad, until - now + self._ttl_pad)
        return KeyRequest(keys=(key,), priority=EVENT, ttl=ttl)
