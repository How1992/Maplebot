"""第 4 层 Brain 四级抢占调度（T4.5）：``Safety > Event > Combat > Patrol``。

职责：

- 同一时刻**只允许一个模块掌权**，返回唯一意图；
- ``Safety`` 由 T5.1 注入（默认在 ``combat_profile.brain.safety_enabled`` 开启），
  ``Event`` 由 T5.3 注入（``event_enabled``）；两者接口一致，不需要改调度逻辑；
- 掌权者从非 ``Patrol`` 交还给 ``Patrol`` 时，必须给出 ``handover_from``，
  由组合根调用 ``Navigator.reset_transient_state_on_resume()`` —— 这是
  「放完位移技能 / 被怪击退后继续走旧路线掉台」的唯一防线。

本模块**不产生按键语义**：Combat 的 ``KeyRequest`` 由组合根原样交给
``CommandArbiter``；Brain 自己不碰 ``input/``。
"""

from __future__ import annotations

import json

from dataclasses import dataclass, replace
from pathlib import Path

from contracts import KeyRequest, WorldState
from brain.buff import BuffCast, BuffManager
from brain.combat import Combat, CombatDecision
from brain.guard_handler import GuardDecision, GuardState

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

OWNER_SAFETY = "Safety"
OWNER_EVENT = "Event"
OWNER_GUARD = "Guard"
OWNER_COMBAT = "Combat"
OWNER_PATROL = "Patrol"

_REQUIRED_KEYS = (
    "safety_enabled",
    "event_enabled",
    "combat_enabled",
    "handover_reset_nav",
)


def load_brain_profile(path: Path | str | None = None, *, profile: dict | None = None) -> dict:
    """读取 ``brain`` 段；``profile`` 可直接传整份 combat_profile。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_COMBAT_PROFILE
        profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("brain")
    if not isinstance(section, dict):
        raise ValueError("combat_profile 缺少 brain 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"combat_profile.brain 缺少字段: {missing}")
    return {key: bool(section[key]) for key in _REQUIRED_KEYS}


@dataclass(frozen=True)
class BrainDecision:
    """一帧的掌权结果。"""

    owner: str
    request: KeyRequest | None
    reason: str
    handover_from: str | None = None  # 非空表示刚从该层交还控制权
    combat: CombatDecision | None = None
    # 不掌权的安全快速动作（吃药）：由组合根按 SAFETY 优先级单独提交，
    # 掌权者不变，避免每次吃药都触发一次 Navigator 重置。
    safety_request: KeyRequest | None = None
    # T6.3 不掌权的 Buff 动作：由 runtime 按 NAV 优先级执行，
    # 只有真正走完 cast_lock 才回写 BuffManager.complete()。
    buff: BuffCast | None = None
    # 守卫决策（即使非活跃也透传确认态/诊断，便于日志与 UI 查看）。
    guard: GuardDecision | None = None

    @property
    def is_combat(self) -> bool:
        return self.owner == OWNER_COMBAT

    @property
    def is_guard(self) -> bool:
        return self.owner == OWNER_GUARD


class Brain:
    """四级抢占调度器。Safety/Event 预留为可注入的钩子。"""

    def __init__(
        self,
        combat: Combat | None = None,
        *,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        safety=None,
        event=None,
        buff: BuffManager | None = None,
        guard=None,
    ) -> None:
        self._config = load_brain_profile(profile_path, profile=profile)
        self._combat = combat if combat is not None else Combat(profile_path=profile_path)
        # T5.1 / T5.3 直接注入：接口约定 ``update(world, now, dt) -> (active, KeyRequest|None, reason)``。
        self._safety = safety
        self._event = event
        # T6.3 Buff：非掌权动作，只在 Patrol 结果里附带。
        self._buff = buff
        # 防挂机守卫：Safety/Event 之后、Combat 之前仲裁；enabled=false 时零开销直通。
        self._guard = guard
        self._owner = OWNER_PATROL
        self.last_owner = OWNER_PATROL
        self.handover_count = 0
        self._last_now = 0.0

    # ---- 只读 -----------------------------------------------------------

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def combat(self) -> Combat:
        return self._combat

    @property
    def buff(self) -> BuffManager | None:
        return self._buff

    @property
    def guard(self):
        return self._guard

    @property
    def handover_resets_nav(self) -> bool:
        return bool(self._config["handover_reset_nav"])

    def set_buff(self, buff: BuffManager | None) -> None:
        """T6.3 热重载：替换 BuffManager，下一帧按新配置调度。"""
        self._buff = buff

    def set_guard(self, guard) -> None:
        """注入/热重载守卫处理器；None 表示关闭守卫仲裁。"""
        self._guard = guard
        self._clear_combat_guard_focus()

    def _clear_combat_guard_focus(self) -> None:
        setter = getattr(self._combat, "set_guard_focus", None)
        if callable(setter):
            setter(None)

    def _apply_combat_guard_focus(self, guard: GuardDecision) -> None:
        setter = getattr(self._combat, "set_guard_focus", None)
        if not callable(setter):
            return
        target = guard.target or {}
        setter(
            {
                "guard_key": guard.guard_key,
                "track_id": int(target.get("track_id", 0) or 0),
                "prefer_skill_mode": guard.prefer_skill_mode,
                "display_name": guard.display_name,
                "bbox": target.get("bbox"),
            }
        )

    def set_safety(self, safety) -> None:
        """T6.1 热重载：替换 Safety 实例，下一帧按新配置调度。"""
        self._safety = safety

    def set_event(self, event) -> None:
        """T6.1 热重载：替换 Event 实例，下一帧按新配置调度。"""
        self._event = event

    def reset(self) -> None:
        """急停 / 人工接管：强制回到 Patrol 并清空下层状态。"""
        self._owner = OWNER_PATROL
        self._combat.reset()
        self._clear_combat_guard_focus()
        guard = self._guard
        if guard is not None and hasattr(guard, "reset_transient_state_on_resume"):
            guard.reset_transient_state_on_resume(self._last_now)
        safety = self._safety
        if safety is not None and hasattr(safety, "reset"):
            safety.reset()
        event = self._event
        if event is not None and hasattr(event, "reset"):
            event.reset()

    # ---- 每帧调度 -------------------------------------------------------

    def update(
        self,
        world: WorldState,
        now: float,
        dt: float = 0.0,
        *,
        nav_state: str = "",
        nav_busy: bool = False,
    ) -> BrainDecision:
        previous = self._owner
        self._last_now = float(now)
        owner, request, reason, combat, safety_request, buff, guard = self._dispatch(
            world, now, dt, nav_state, nav_busy=nav_busy
        )
        self._owner = owner
        self.last_owner = owner
        handover = None
        if owner != previous:
            self.handover_count += 1
            if previous != OWNER_PATROL:
                # 从任何非 Patrol 层交还：必须让组合根重置导航瞬态。
                handover = previous
                if owner == OWNER_PATROL:
                    # 正常交还只清瞬态，保留技能冷却与追怪/AoE/转身防抖截止时刻，
                    # 否则交还当帧就把冷却清空，防抖形同虚设。
                    release = getattr(self._combat, "release_control", None)
                    if release is not None:
                        release()
                    else:
                        self._combat.reset()
                    self._clear_combat_guard_focus()
        return BrainDecision(
            owner=owner,
            request=request,
            reason=reason,
            handover_from=handover,
            combat=combat,
            safety_request=safety_request,
            buff=buff,
            guard=guard,
        )

    def _dispatch(
        self,
        world: WorldState,
        now: float,
        dt: float,
        nav_state: str,
        *,
        nav_busy: bool = False,
    ) -> tuple[
        str,
        KeyRequest | None,
        str,
        CombatDecision | None,
        KeyRequest | None,
        BuffCast | None,
        GuardDecision | None,
    ]:
        safety_action: KeyRequest | None = None
        # 1) Safety（T5.1 注入后生效）
        if self._config["safety_enabled"] and self._safety is not None:
            busy_setter = getattr(self._safety, "set_attack_busy", None)
            if callable(busy_setter):
                locked_fn = getattr(self._combat, "is_cast_locked", None)
                busy_setter(bool(locked_fn(now)) if callable(locked_fn) else False)
            active, request, reason = self._safety.update(world, now, dt)
            if active:
                if self._guard is not None and self._guard.enabled:
                    self._guard.reset_transient_state_on_resume(now)
                self._clear_combat_guard_focus()
                return OWNER_SAFETY, request, f"safety:{reason}", None, None, None, None
            # active=False 的请求是「吃药」这类不掌权动作，随任意掌权者一起提交。
            safety_action = request
        # 2) Event（T5.3 注入后生效）
        if self._config["event_enabled"] and self._event is not None:
            active, request, reason = self._event.update(world, now, dt)
            if active:
                if self._guard is not None and self._guard.enabled:
                    self._guard.reset_transient_state_on_resume(now)
                self._clear_combat_guard_focus()
                return OWNER_EVENT, request, f"event:{reason}", None, safety_action, None, None
        # 3) Guard：优先级高于常规打怪/巡逻；低血低蓝吃药仅暂缓当帧发键，不清锁/预算。
        guard_decision: GuardDecision | None = None
        guard = self._guard
        if guard is not None and getattr(guard, "enabled", False):
            guard_decision = guard.update(world, now, dt)
            if safety_action is not None:
                # 普通吃血/蓝药：保持确认计数、目标锁与 max_engage_sec 预算继续推进，
                # 只压制本帧守卫/战斗按键，让 SAFETY 药键稳定生效。
                if guard_decision.active:
                    suppressed = replace(
                        guard_decision,
                        keys=(),
                        need_reposition=False,
                        reason=f"{guard_decision.reason}:potion_yield",
                    )
                    return (
                        OWNER_GUARD,
                        None,
                        f"guard:{guard_decision.state.value.lower()}:potion_yield",
                        None,
                        safety_action,
                        None,
                        suppressed,
                    )
                self._clear_combat_guard_focus()
            elif guard_decision.active:
                if guard_decision.state == GuardState.ENGAGING_KILL:
                    self._apply_combat_guard_focus(guard_decision)
                    hold_setter = getattr(self._combat, "set_potion_hold", None)
                    if callable(hold_setter):
                        hold_setter(False)
                    combat_decision = self._combat.update(world, now, dt)
                    return (
                        OWNER_GUARD,
                        combat_decision.request,
                        f"guard:{guard_decision.state.value.lower()}:{combat_decision.reason}",
                        combat_decision,
                        safety_action,
                        None,
                        guard_decision,
                    )
                self._clear_combat_guard_focus()
                return (
                    OWNER_GUARD,
                    None,
                    f"guard:{guard_decision.state.value.lower()}:{guard_decision.reason}",
                    None,
                    safety_action,
                    None,
                    guard_decision,
                )
            else:
                self._clear_combat_guard_focus()
        # 4) Combat：寻路跳跃/爬绳执行中（nav_busy）绝不让 Combat 插队（蓝图 T4.5），
        #    避免起跳瞬间被技能打断；Combat 掌权时绝不补 Buff。
        if self._config["combat_enabled"] and not nav_busy:
            hold_setter = getattr(self._combat, "set_potion_hold", None)
            if callable(hold_setter):
                hold_setter(safety_action is not None)
            decision = self._combat.update(world, now, dt)
            if decision.active:
                return (
                    OWNER_COMBAT,
                    decision.request,
                    f"combat:{decision.reason}",
                    decision,
                    safety_action,
                    None,
                    guard_decision,
                )
            buff_cast = self._buff.update(world, now, nav_state) if self._buff is not None else None
            return (
                OWNER_PATROL,
                None,
                f"patrol:{decision.reason}",
                decision,
                safety_action,
                buff_cast,
                guard_decision,
            )
        # 5) Patrol（由组合根驱动，这里只表达「掌权者是 Patrol」）
        buff_cast = self._buff.update(world, now, nav_state) if self._buff is not None else None
        return OWNER_PATROL, None, "patrol", None, safety_action, buff_cast, guard_decision


def load_brain(
    profile_path: Path | str | None = None,
    *,
    face_lock=None,
    safety=None,
    event=None,
    buff: BuffManager | None = None,
) -> Brain:
    """一次性装配 Brain + Combat + SkillBook。"""
    from brain.combat import load_combat_params
    from brain.skills import load_skill_book

    combat = Combat(
        skills=load_skill_book(profile_path),
        params=load_combat_params(profile_path),
        profile_path=profile_path,
        face_lock=face_lock,
    )
    return Brain(
        combat=combat,
        profile_path=profile_path,
        safety=safety,
        event=event,
        buff=buff,
    )
