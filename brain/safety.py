"""第 4 层 Safety 安全锁（T5.1）：低血蓝吃药、遮挡/弹窗/死亡停手。

职责边界：

- **只消费** ``WorldState``（含第 1 层透传的 ``status_bar`` 与 ``alerts``），
  **只产出** ``KeyRequest(priority=SAFETY)``；不 import ``input/``、不碰硬件；
- 纯 Python 无 IO，时间由调用方传入，可离线单测与回放。
- T5.2 ``ReconnectGuard`` 作为子模块**最先调度**：断线/登录界面/公告弹窗
  激活时由它给出登录步骤键位；它未激活时才进入死亡/遮挡/吃药判定。

两类输出严格区分（这是本模块最关键的设计）：

1. ``active=True``：必须**接管控制权**的停手态（死亡 / 测谎弹窗 / 掉线 /
   血条被遮挡）。Brain 会把掌权者切到 Safety，主循环停发 NAV/COMBAT 键；
2. ``active=False + request!=None``：**不掌权**的快速动作（吃药）。
   Brain 把它作为 ``safety_request`` 单独提交，由 ``CommandArbiter`` 按
   SAFETY(80) 优先级压过 NAV/COMBAT，但掌权者不变——
   否则每次吃药都会触发一次「非 Patrol 交还 → Navigator 重置」，
   跑图会被切成频繁重规划。

安全降级：状态栏未配置 / 从未读到颜色条时 ``status_bar=None`` 或
``available=False``，本模块保持沉默（不误停手）；只有「读到过、本帧突然消失」
的 ``occluded=True`` 才在宽限后停手。
"""

from __future__ import annotations

import json

from pathlib import Path

from contracts import SAFETY, KeyRequest, StatusBar, WorldState
from brain.reconnect import ReconnectGuard
from brain.watchdog import SafetyWatchdog

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"

_REQUIRED_KEYS = (
    "enabled",
    "hp_potion_key",
    "mp_potion_key",
    "hp_potion_pct",
    "mp_potion_pct",
    "potion_cooldown_sec",
    "potion_hold_sec",
    "potion_ttl_pad_sec",
    "key_ttl_sec",
    "stop_alerts",
    "status_occluded_grace_sec",
    "dead_hp_pct",
    "dead_confirm_sec",
)

_HP = "hp"
_MP = "mp"


def load_safety_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``safety_profile.safety`` 段；缺字段直接报错，不兜底。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("safety")
    if not isinstance(section, dict):
        raise ValueError("safety_profile 缺少 safety 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"safety_profile.safety 缺少字段: {missing}")
    params = dict(section)
    for key in (
        "hp_potion_pct",
        "mp_potion_pct",
        "potion_cooldown_sec",
        "potion_hold_sec",
        "potion_ttl_pad_sec",
        "key_ttl_sec",
        "status_occluded_grace_sec",
        "dead_hp_pct",
        "dead_confirm_sec",
    ):
        params[key] = float(params[key])
    if params["key_ttl_sec"] <= 0:
        raise ValueError("safety.key_ttl_sec 必须为正")
    return params


class Safety:
    """安全锁状态机；``update`` 返回 ``(active, request, reason)``。"""

    def __init__(
        self,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        reconnect: ReconnectGuard | None = None,
        map_ready_provider=None,
        watchdog: SafetyWatchdog | None = None,
    ) -> None:
        self._params = dict(params) if params is not None else load_safety_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"safety 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._stop_alerts = tuple(str(name) for name in self._params["stop_alerts"])
        # 测谎完成弹窗：报警名命中后，由组合根按按钮偏移发一次绝对鼠标点击。
        click = self._params.get("lie_detector_autoclick") or {}
        offset = click.get("button_offset") or (257, 129)
        screen = click.get("screen_size") or (1920, 1080)
        origin = click.get("frame_origin") or (0, 0)
        self.lie_autoclick = {
            "enabled": bool(click.get("enabled", False)),
            "alert": str(click.get("alert", "lie_detector_done")),
            "button_offset": (int(offset[0]), int(offset[1])),
            # 采集帧在副机桌面上的原点与桌面分辨率：CH9329 绝对坐标按整屏归一化。
            "screen_size": (int(screen[0]), int(screen[1])),
            "frame_origin": (int(origin[0]), int(origin[1])),
            "button": str(click.get("button", "left")),
            "click_count": max(1, int(click.get("click_count", 1))),
            "click_cooldown_sec": max(0.0, float(click.get("click_cooldown_sec", 1.0))),
            "max_clicks": max(1, int(click.get("max_clicks", 5))),
        }
        # T5.2：断线重连子模块。配置缺失/非法只关闭重连，安全锁其它部分照常。
        self._reconnect = reconnect
        self.reconnect_error = ""
        if self._reconnect is None:
            try:
                self._reconnect = ReconnectGuard(
                    profile_path=profile_path, map_ready_provider=map_ready_provider
                )
            except Exception as exc:
                self.reconnect_error = f"{type(exc).__name__}: {exc}"
        # T5.4 异常看门狗：软卡死脱困 / 零击杀提醒；配置缺失时功能关闭。
        self._watchdog = watchdog
        self._keys = {
            _HP: str(self._params["hp_potion_key"]),
            _MP: str(self._params["mp_potion_key"]),
        }
        self._thresholds = {
            _HP: float(self._params["hp_potion_pct"]),
            _MP: float(self._params["mp_potion_pct"]),
        }
        self._cooldown = max(0.0, float(self._params["potion_cooldown_sec"]))
        self._hold = max(0.0, float(self._params["potion_hold_sec"]))
        self._ttl_pad = max(0.0, float(self._params["potion_ttl_pad_sec"]))
        self._key_ttl = float(self._params["key_ttl_sec"])
        self._occluded_grace = max(0.0, float(self._params["status_occluded_grace_sec"]))
        self._dead_hp = float(self._params["dead_hp_pct"])
        self._dead_confirm = max(0.0, float(self._params["dead_confirm_sec"]))
        # 低血/低蓝必须持续 potion_confirm_sec 才触发，防单次误读/反色抖动；
        # 0% 永不喝药（尸体或读取异常），死亡由 dead 分支处理。
        self._potion_confirm = max(0.0, float(self._params.get("potion_confirm_sec", 0.3)))
        self._low_since: dict[str, float | None] = {_HP: None, _MP: None}

        self._occluded_since: float | None = None
        self._dead_since: float | None = None
        self._potion_until: dict[str, float] = {}
        self._potion_ready_at: dict[str, float] = {}
        self._last_kind = ""
        self._is_stopped = False
        self._attack_busy = False

        self.last_reason = "init"
        self.last_hp: float | None = None
        self.last_mp: float | None = None
        self.last_potion_at: float | None = None
        self.last_potion_info: dict = {}
        self.stop_count = 0
        self.potion_count = 0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    def state(self) -> dict:
        return {
            "enabled": self._enabled,
            "reason": self.last_reason,
            "hp_pct": self.last_hp,
            "mp_pct": self.last_mp,
            "occluded_pending": self._occluded_since is not None,
            "dead_pending": self._dead_since is not None,
            "potion": self._last_kind,
            "stops": self.stop_count,
            "potions": self.potion_count,
            "last_potion": dict(self.last_potion_info),
            "lie_autoclick": dict(self.lie_autoclick),
            "reconnect": None if self._reconnect is None else self._reconnect.state(),
            "reconnect_error": self.reconnect_error,
            "watchdog": None if self._watchdog is None else self._watchdog.state(),
        }

    def set_attack_busy(self, busy: bool) -> None:
        """由 Brain 每帧注入：当前是否处于出招硬直，硬直中不开始新的吃药按键。"""
        self._attack_busy = bool(busy)

    def reset(self) -> None:
        """急停 / 换图：清计时器与吃药节流，避免恢复瞬间补按键。"""
        self._occluded_since = None
        self._dead_since = None
        self._potion_until.clear()
        self._potion_ready_at.clear()
        self._low_since = {_HP: None, _MP: None}
        self.last_potion_info = {}
        self._last_kind = ""
        self._is_stopped = False
        self.last_reason = "reset"
        if self._reconnect is not None:
            self._reconnect.reset()
        if self._watchdog is not None:
            self._watchdog.reset()

    # ---- 看门狗运行时信号（由组合根在导航/战斗事件处调用） -------------

    def note_replan(self, now: float) -> None:
        if self._watchdog is not None:
            self._watchdog.note_replan(now)

    def note_progress(self, now: float) -> None:
        if self._watchdog is not None:
            self._watchdog.note_progress(now)

    def note_combat(self, now: float) -> None:
        if self._watchdog is not None:
            self._watchdog.note_combat(now)

    def pop_alarms(self) -> tuple[str, ...]:
        if self._watchdog is None:
            return ()
        return self._watchdog.pop_alarms()

    # ---- 每帧决策 -------------------------------------------------------

    def update(
        self, world: WorldState, now: float, dt: float = 0.0
    ) -> tuple[bool, KeyRequest | None, str]:
        if not self._enabled:
            return False, None, "disabled"

        bar: StatusBar | None = getattr(world, "status_bar", None)
        alerts = tuple(getattr(world, "alerts", ()) or ())
        self.last_hp = None if bar is None else bar.hp_pct
        self.last_mp = None if bar is None else bar.mp_pct

        # 断线/登录/公告归 ReconnectGuard（含两帧确认）；其余告警（测谎等）
        # 必须**先于**重连处理，绝不能在测谎弹窗上继续按登录键。
        owned = (
            self._reconnect.owned_alerts
            if self._reconnect is not None
            else frozenset()
        )
        for name in self._stop_alerts:
            if name in alerts and name not in owned:
                if self._reconnect is not None:
                    self._reconnect.reset()
                self._occluded_since = None
                self._dead_since = None
                return self._stop(f"alert:{name}", now)

        # 0) 断线重连 / 公告弹窗：Safety 内最高优先，激活时由状态机给出键位。
        if self._reconnect is not None:
            active, request, reason = self._reconnect.update(world, now, dt)
            if active:
                self.last_reason = reason
                if not self._is_stopped:
                    self.stop_count += 1
                    self._is_stopped = True
                self._potion_until.clear()
                return True, request, reason

        # 1) 测谎弹窗 / 掉线框等非重连告警已在上面处理。

        # 2) 血条被遮挡：读到过颜色条之后突然双空，宽限后停手。
        if bar is not None and bar.occluded:
            if self._occluded_since is None:
                self._occluded_since = now
            if now - self._occluded_since >= self._occluded_grace:
                self._dead_since = None
                return self._stop("status_bar_occluded", now)
        else:
            self._occluded_since = None

        # 3) 死亡：HP 连续为 0 达到确认时长才停手（防单帧误读）。
        hp = self.last_hp
        if hp is not None and hp <= self._dead_hp:
            if self._dead_since is None:
                self._dead_since = now
            if now - self._dead_since >= self._dead_confirm:
                return self._stop("dead", now)
            # 死亡确认中：不喝药（对尸体喝药毫无意义），也不停手以外的动作。
            self.last_reason = "dead_pending"
            return False, None, "dead_pending"
        self._dead_since = None

        # 4) 软卡死看门狗：15~20s 小范围反复重规划 → 随机方向+跳跃脱困；
        #    超过最大次数按配置安全停机。收益兜底只告警，不夺权。
        if self._watchdog is not None:
            active, request, reason = self._watchdog.update(world, now, dt)
            if active:
                self.last_reason = f"watchdog:{reason}"
                if not self._is_stopped:
                    self.stop_count += 1
                    self._is_stopped = True
                self._potion_until.clear()
                return True, request, f"watchdog:{reason}"

        # 5) 低血蓝吃药：不掌权的快速动作，走 SAFETY 优先级压过 NAV/COMBAT。
        self._is_stopped = False
        request, reason = self._potion(now)
        self.last_reason = reason
        return False, request, reason

    # ---- 内部 -----------------------------------------------------------

    def _stop(self, reason: str, now: float) -> tuple[bool, KeyRequest, str]:
        self.last_reason = reason
        if not self._is_stopped:
            self.stop_count += 1
            self._is_stopped = True
        # 停手期间不保留任何吃药按压，避免接管结束后残留按键。
        self._potion_until.clear()
        return True, KeyRequest(keys=(), priority=SAFETY, ttl=self._key_ttl), reason

    def _potion(self, now: float) -> tuple[KeyRequest | None, str]:
        for kind in (_HP, _MP):
            value = self.last_hp if kind == _HP else self.last_mp
            if value is None or value <= 0.0 or value > self._thresholds[kind]:
                self._low_since[kind] = None
                continue
            until = self._potion_until.get(kind, 0.0)
            if now < until:
                # 按住期内每帧续期，键位不抖；ttl 只覆盖剩余时长 + 一帧余量。
                ttl = max(self._ttl_pad, until - now + self._ttl_pad)
                return (
                    KeyRequest(keys=(self._keys[kind],), priority=SAFETY, ttl=ttl),
                    f"potion:{kind}",
                )
            if self._low_since[kind] is None:
                self._low_since[kind] = now
            if now - self._low_since[kind] < self._potion_confirm:
                continue
            if now < self._potion_ready_at.get(kind, 0.0):
                continue
            if self._attack_busy:
                # 攻击硬直中按药键容易被游戏吞掉：等硬直结束再按，Combat 会暂停起手配合。
                continue
            # 新一次吃药：记冷却并开始按住窗口。
            self._potion_until[kind] = now + self._hold
            self._potion_ready_at[kind] = now + self._hold + self._cooldown
            self._low_since[kind] = None
            self.last_potion_at = now
            self.potion_count += 1
            self._last_kind = kind
            self.last_potion_info = {
                "kind": kind,
                "value": value,
                "threshold": self._thresholds[kind],
                "hp": self.last_hp,
                "mp": self.last_mp,
                "ts": now,
            }
            ttl = max(self._ttl_pad, self._hold + self._ttl_pad)
            return (
                KeyRequest(keys=(self._keys[kind],), priority=SAFETY, ttl=ttl),
                f"potion:{kind}",
            )
        return None, "ok"
