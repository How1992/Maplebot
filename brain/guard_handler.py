"""第 4 层防挂机怪物守卫状态机（Guard Mob）。

优先级边界（由 Brain 调度保证）：
    Safety / Event > Guard > Combat / Patrol
外部 ``OverrideGuard`` 租约在 runtime 层直接冻结一切，并在接管/恢复时调用
``reset_transient_state_on_resume(now)`` 清空残留锁与计时器。

状态流转::

    IDLE -> CONFIRMING -> ENGAGING_KILL / EVADING / ALERT_PAUSED -> CLEARING -> IDLE

- 守卫列表、阈值、策略全部来自 ``config/guard_profile.json``，本模块不写死怪物名；
- 只消费 ``WorldState``（融合后的 ``monsters`` 或 ``active_guards``），产出
  ``GuardDecision``；不直接碰 ``InputService`` / 硬件 / 画面；
- 处置预算使用独立 ``max_engage_sec`` 计时器，不读写导航的
  ``_step_preempt_elapsed`` 硬超时；超时按规则 ``on_timeout`` 降级并进入
  同目标短冷却，避免死磕；
- 纯 Python 无 IO（仅读配置 + 写结构化日志），可离线单测。
"""

from __future__ import annotations

import math
import time

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

from contracts import WorldState
from guard_profile import load_guard_profile
from logbus import INFO, WARN, get_bus

_LOG = get_bus()
SOURCE = "guard"
# EVADING 无退路判定滞回：≤24px 进入换平台请求，恢复到 ≥48px 才切回同平台移动。
_EVADE_REPOSITION_ENTER_PX = 24.0
_EVADE_REPOSITION_EXIT_PX = 48.0


class GuardState(str, Enum):
    IDLE = "IDLE"
    CONFIRMING = "CONFIRMING"
    ENGAGING_KILL = "ENGAGING_KILL"
    EVADING = "EVADING"
    ALERT_PAUSED = "ALERT_PAUSED"
    CLEARING = "CLEARING"


@dataclass(frozen=True)
class GuardRule:
    key: str
    display_name: str
    yolo_classes: tuple[str, ...]
    match_keywords: tuple[str, ...]
    priority: int
    strategy: str
    prefer_skill_mode: str
    safe_dist_px: float
    on_timeout: str
    template_paths: tuple[str, ...] = ()
    clear_before_kill: bool = False
    post_clear_strategy: str = ""
    active_clear_retry_cooldown_sec: float = 15.0
    clear_steps: tuple[dict, ...] = ()


@dataclass(frozen=True)
class GuardDecision:
    """一帧守卫决策（供 Brain/runtime 消费，不直接发键）。"""

    active: bool
    state: GuardState
    reason: str
    guard_key: str = ""
    display_name: str = ""
    strategy: str = ""
    prefer_skill_mode: str = ""
    target: dict | None = None
    keys: tuple[str, ...] = ()
    need_reposition: bool = False
    need_rope_evade: bool = False
    timed_out: bool = False
    cleared: bool = False
    elapsed_sec: float = 0.0
    remaining_sec: float = 0.0


def _rule_from_dict(item: dict) -> GuardRule:
    return GuardRule(
        key=str(item["key"]),
        display_name=str(item.get("display_name") or item["key"]),
        yolo_classes=tuple(str(v) for v in (item.get("yolo_classes") or ())),
        match_keywords=tuple(str(v) for v in (item.get("match_keywords") or ())),
        priority=int(item.get("priority", 0) or 0),
        strategy=str(item.get("strategy") or "alert_pause"),
        prefer_skill_mode=str(item.get("prefer_skill_mode") or "coexist"),
        safe_dist_px=float(item.get("safe_dist_px", 160.0)),
        on_timeout=str(item.get("on_timeout") or "evade"),
        template_paths=tuple(str(v) for v in (item.get("template_paths") or ())),
        clear_before_kill=bool(item.get("clear_before_kill", False)),
        post_clear_strategy=str(item.get("post_clear_strategy") or ""),
        active_clear_retry_cooldown_sec=max(
            0.0, float(item.get("active_clear_retry_cooldown_sec", 15.0) or 0.0)
        ),
        clear_steps=tuple(
            dict(step) for step in (item.get("clear_steps") or ())
        ),
    )


class GuardHandler:
    """配置驱动的守卫状态机；``enabled=false`` 时每帧 O(1) 返回非活跃。"""

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        platform_bounds_provider=None,
        clock=time.perf_counter,
    ) -> None:
        self._clock = clock
        self._platform_bounds_provider = platform_bounds_provider
        self._profile = load_guard_profile(profile_path, profile=profile)
        self._rules: dict[str, GuardRule] = {
            rule["key"]: _rule_from_dict(rule) for rule in self._profile["guards"]
        }
        self._enabled = bool(self._profile["enabled"])
        self._confirm_frames = max(1, int(self._profile["confirm_frames"]))
        self._clear_grace_sec = max(0.0, float(self._profile["clear_grace_sec"]))
        self._max_engage_sec = max(0.001, float(self._profile["max_engage_sec"]))
        self._cooldown_after_timeout_sec = max(
            0.0, float(self._profile["cooldown_after_timeout_sec"])
        )
        self._state = GuardState.IDLE
        self._confirm_identity: tuple[str, int] | None = None
        self._confirm_count = 0
        self._locked_identity: tuple[str, int] | None = None
        self._target: dict | None = None
        self._engaged_at = 0.0
        self._budget_until = 0.0
        self._clear_started_at = 0.0
        self._clear_flow_started_at: float | None = None
        self._clearing_from: GuardState | None = None
        self._timed_out = False
        self._cooldown_until: dict[tuple[str, int], float] = {}
        self._last_decision = GuardDecision(False, GuardState.IDLE, "init")
        self.last_timeout_action = ""
        self.cleared_count = 0
        self.timeout_count = 0
        self.last_clear_elapsed: float | None = None
        self.last_clear_key = ""
        self._last_update_at = 0.0
        self._evade_reposition_active = False
        self._rope_evade_active = False
        self._cleared_identities: set[tuple[str, int]] = set()
        # 已确认锁定守卫的最后可见时刻 / 消除完成登记时刻：key 级已消除标记
        # 超过 active_clear_key_reset_absent_sec 未再见该守卫即失效（新一轮刷新）。
        self._last_guard_seen_at: dict[str, float] = {}
        self._clear_marked_at: dict[str, float] = {}
        self._clear_retry_cooldown_until: dict[str, float] = {}
        self._last_seen_targets: dict[str, dict] = {}
        self._pending_chase: dict[str, dict] = {}
        self._last_seen_ttl_sec = 60.0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def profile(self) -> dict:
        return self._profile

    @property
    def rope_evade(self) -> dict:
        return dict(self._profile.get("rope_evade") or {})

    @property
    def active_clear(self) -> dict:
        return dict(self._profile.get("active_clear") or {})

    @property
    def rope_evading(self) -> bool:
        return bool(self._rope_evade_active)

    @property
    def rules(self) -> tuple[GuardRule, ...]:
        return tuple(self._rules.values())

    def rule(self, key: str) -> GuardRule | None:
        return self._rules.get(str(key or ""))

    @property
    def state(self) -> GuardState:
        return self._state

    @property
    def locked_key(self) -> str:
        return "" if self._locked_identity is None else self._locked_identity[0]

    @property
    def locked_track_id(self) -> int:
        return 0 if self._locked_identity is None else int(self._locked_identity[1])

    def confirmed_guard_keys(self) -> frozenset[str]:
        """只读：已通过双确认并处于击杀/宽限保持期的 guard_key 列表。"""
        if self._locked_identity is None:
            return frozenset()
        if self._state in (GuardState.ENGAGING_KILL, GuardState.CLEARING):
            return frozenset((self._locked_identity[0],))
        return frozenset()

    @property
    def last_decision(self) -> GuardDecision:
        return self._last_decision

    def set_clock(self, clock) -> None:
        self._clock = clock if callable(clock) else time.perf_counter

    def state_dict(self) -> dict:
        now = float(self._last_update_at or 0.0)
        return {
            "enabled": self._enabled,
            "state": self._state.value,
            "guard_key": self.locked_key,
            "display_name": self._target["display_name"] if self._target else "",
            "track_id": self.locked_track_id,
            "timed_out": self._timed_out,
            "elapsed_sec": round(self._elapsed(now), 2),
            "remaining_sec": round(self._remaining(now), 2),
            "cleared_count": self.cleared_count,
            "timeout_count": self.timeout_count,
            "last_timeout_action": self.last_timeout_action,
            "last_reason": self._last_decision.reason,
            "rope_evading": bool(self._rope_evade_active),
            "pending_chase_target": self.pending_chase_target(None, now),
        }

    def set_platform_bounds_provider(self, provider) -> None:
        self._platform_bounds_provider = provider if callable(provider) else None

    # ---- 热重载 / 复位 --------------------------------------------------

    def reload(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
    ) -> dict:
        """热重载配置；任何非法配置抛 ValueError，旧状态由调用方决定是否复位。"""
        normalized = load_guard_profile(profile_path, profile=profile)
        self._profile = normalized
        self._rules = {
            rule["key"]: _rule_from_dict(rule) for rule in normalized["guards"]
        }
        self._enabled = bool(normalized["enabled"])
        self._confirm_frames = max(1, int(normalized["confirm_frames"]))
        self._clear_grace_sec = max(0.0, float(normalized["clear_grace_sec"]))
        self._max_engage_sec = max(0.001, float(normalized["max_engage_sec"]))
        self._cooldown_after_timeout_sec = max(
            0.0, float(normalized["cooldown_after_timeout_sec"])
        )
        self.reset_transient_state_on_resume(self._clock())
        return self._profile

    def reset(self, now: float | None = None) -> None:
        self.reset_transient_state_on_resume(now)

    def reset_transient_state_on_resume(self, now: float | None = None) -> None:
        """Override 接管/恢复、急停、换图：清空残留锁、确认计数与全部旧计时。"""
        moment = self._clock() if now is None else float(now)
        self._state = GuardState.IDLE
        self._confirm_identity = None
        self._confirm_count = 0
        self._locked_identity = None
        self._target = None
        self._engaged_at = 0.0
        self._budget_until = 0.0
        self._clear_started_at = 0.0
        self._clear_flow_started_at = None
        self._clearing_from = None
        self._timed_out = False
        self._evade_reposition_active = False
        self._rope_evade_active = False
        self._cooldown_until.clear()
        self._cleared_identities.clear()
        self._last_guard_seen_at.clear()
        self._clear_marked_at.clear()
        self._clear_retry_cooldown_until.clear()
        self._last_seen_targets.clear()
        self._pending_chase.clear()
        self._last_decision = GuardDecision(False, GuardState.IDLE, "reset", elapsed_sec=0.0)
        self._last_update_at = moment
        self._reset_at = moment

    # ---- 每帧更新 -------------------------------------------------------

    def update(
        self, world: WorldState | None, now: float, dt: float = 0.0
    ) -> GuardDecision:
        del dt
        moment = float(now)
        self._last_update_at = moment
        if not self._enabled:
            decision = GuardDecision(False, GuardState.IDLE, "disabled")
            self._last_decision = decision
            return decision
        if world is None:
            decision = GuardDecision(False, GuardState.IDLE, "no_world")
            self._last_decision = decision
            return decision
        if isinstance(world, dict):
            world = SimpleNamespace(**world)
        elif isinstance(world, (list, tuple)):
            world = SimpleNamespace(monsters=list(world))
        self._observe_guard_deaths(world)
        candidates = self._extract_candidates(world)
        # 先按「上次可见时刻」判定过期，再刷新本次可见，避免新刷新一出现就把
        # 过期窗口续上、导致旧标记永久残留。
        self._expire_stale_clear_marks(moment)
        locked_key = "" if self._locked_identity is None else str(self._locked_identity[0])
        if locked_key:
            for item in candidates:
                if str(item.get("guard_key") or "") == locked_key:
                    self._last_guard_seen_at[locked_key] = moment
                    break
        self._remember_last_seen(candidates, world, moment)
        self._prune_cooldowns(moment)

        if self._state in (GuardState.IDLE, GuardState.CONFIRMING):
            return self._update_confirming(candidates, world, moment)
        if self._state == GuardState.CLEARING:
            return self._update_clearing(candidates, world, moment)
        return self._update_active(candidates, world, moment)

    # ---- 候选提取 -------------------------------------------------------

    def _extract_candidates(self, world: WorldState) -> list[dict]:
        monsters = getattr(world, "monsters", None) or ()
        source = [
            item
            for item in monsters
            if isinstance(item, dict)
            and (
                bool(item.get("is_guard", False))
                or str(item.get("guard_key", "") or "") in self._rules
            )
        ]
        if not source:
            source = [
                item
                for item in (getattr(world, "active_guards", None) or ())
                if isinstance(item, dict)
            ]
        result: list[dict] = []
        for item in source:
            state = str(item.get("state", "live") or "live").strip().lower()
            if state in ("dying", "dead"):
                continue
            key = str(item.get("guard_key") or "")
            rule = self._rules.get(key)
            if rule is None:
                continue
            try:
                dx = float(item.get("dx", 0.0) or 0.0)
                dy = float(item.get("dy", 0.0) or 0.0)
                track_id = int(item.get("track_id", 0) or 0)
                score = float(item.get("score", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            attackable = bool(item.get("attackable", True))
            gate_reason = str(item.get("gate_reason") or "")
            player_source = str(item.get("player_source") or "")
            # 无玩家锚点时融合层把 dx/dy 填 0 占位并标 no_player_anchor；
            # 这种候选只能证明“守卫在画面里”，不能当作真实世界坐标去追击/记 last_seen。
            position_valid = not (
                gate_reason == "no_player_anchor"
                or (player_source == "none" and not attackable)
            )
            bbox_half_h = 0.0
            bbox_raw = item.get("bbox")
            if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) >= 4:
                try:
                    bbox_half_h = max(
                        0.0, (float(bbox_raw[3]) - float(bbox_raw[1])) * 0.5
                    )
                except (TypeError, ValueError):
                    bbox_half_h = 0.0
            distance_raw = item.get("distance")
            try:
                distance = (
                    float(distance_raw)
                    if distance_raw is not None
                    else math.hypot(dx, dy)
                )
            except (TypeError, ValueError):
                distance = math.hypot(dx, dy)
            item_priority = int(
                item.get("guard_priority", item.get("priority", 0)) or 0
            )
            priority = rule.priority if rule.priority != 0 else item_priority
            world_x_raw = item.get("world_x")
            world_y_raw = item.get("world_y")
            try:
                base_wx = float(getattr(world, "wx", 0.0) or 0.0)
            except (TypeError, ValueError):
                base_wx = 0.0
            try:
                base_wy = float(getattr(world, "wy", 0.0) or 0.0)
            except (TypeError, ValueError):
                base_wy = 0.0
            try:
                world_x = float(world_x_raw) if world_x_raw is not None else base_wx + dx
            except (TypeError, ValueError):
                world_x = base_wx + dx
            try:
                world_y = float(world_y_raw) if world_y_raw is not None else base_wy - dy
            except (TypeError, ValueError):
                world_y = base_wy - dy
            if position_valid:
                # dy 是相对角色脚底的「怪物框中心」高差，换算世界坐标后要补回半个框高
                # 才是怪物脚底位置；否则跨平台追击时目标 Y 落在平台上方导致 planner
                # no_goal，运行时只会原地等/空走。
                world_y += bbox_half_h
            result.append(
                {
                    "identity": (key, track_id if track_id > 0 else 0),
                    "guard_key": key,
                    "track_id": track_id,
                    "display_name": rule.display_name,
                    "name": str(item.get("name") or rule.display_name),
                    "cls": int(item.get("cls", -1) or -1),
                    "score": score,
                    "bbox": item.get("bbox"),
                    "screen_x": float(item.get("screen_x", item.get("cx", 0.0)) or 0.0),
                    "screen_y": float(item.get("screen_y", item.get("cy", 0.0)) or 0.0),
                    "dx": dx,
                    "dy": dy,
                    "distance": max(0.0, distance),
                    "world_x": world_x,
                    "world_y": world_y,
                    "attackable": attackable,
                    "gate_reason": gate_reason,
                    "position_valid": position_valid,
                    "priority": priority,
                    "rule": rule,
                    "obs_ts": item.get("obs_ts"),
                }
            )
        result.sort(key=self._candidate_sort_key)
        return result

    @staticmethod
    def _candidate_sort_key(item: dict) -> tuple:
        return (
            -int(item["priority"]),
            float(item["distance"]),
            -float(item["score"]),
            str(item["guard_key"]),
            int(item["track_id"]),
        )

    def _observe_guard_deaths(self, world: WorldState) -> None:
        """看到守卫 dying/dead 实体后才清掉该 guard_key 的已消除标记。

        目标只是走出识别范围/暂时丢失时不能清标记，否则重新出现会无限重复
        主动消除流程；真正死亡后才允许下一次刷新重新执行消除步骤。
        """
        dead_keys: set[str] = set()
        for collection in ("monsters", "active_guards"):
            for item in getattr(world, collection, None) or ():
                if not isinstance(item, dict):
                    continue
                state = str(item.get("state", "live") or "live").strip().lower()
                if state in ("dying", "dead"):
                    key = str(item.get("guard_key") or "")
                    if key:
                        dead_keys.add(key)
        for key in dead_keys:
            removed = [
                identity
                for identity in self._cleared_identities
                if identity[0] == key
            ]
            for identity in removed:
                self._cleared_identities.discard(identity)
            self._clear_retry_cooldown_until.pop(key, None)
            self._last_guard_seen_at.pop(key, None)
            self._clear_marked_at.pop(key, None)
            self._last_seen_targets.pop(key, None)
            self._pending_chase.pop(key, None)
            if removed:
                _LOG.log_event(
                    INFO,
                    SOURCE,
                    "守卫已死亡，清除主动消除完成标记",
                    guard_key=key,
                )

    def _remember_last_seen(
        self, candidates: list[dict], world: WorldState, now: float
    ) -> None:
        map_id = getattr(world, "map_id", None)
        for candidate in candidates:
            key = str(candidate.get("guard_key") or "")
            if not key:
                continue
            if not bool(candidate.get("position_valid", True)):
                # 无锚点帧的 dx/dy 是 0 占位，不能覆盖真正最后已知坐标。
                continue
            # 玩家当前 plat_id 不是守卫所在平台，不能带入搜寻 move_to 的
            # target_plat_id；否则 planner 会被迫按错误平台规划直接 no_goal。
            # 交给 planner 用 (world_x, world_y) 自行反推最近可行平台。
            self._last_seen_targets[key] = {
                "guard_key": key,
                "track_id": int(candidate.get("track_id", 0) or 0),
                "display_name": str(candidate.get("display_name") or ""),
                "world_x": float(candidate.get("world_x", 0.0) or 0.0),
                "world_y": float(candidate.get("world_y", 0.0) or 0.0),
                "plat_id": None,
                "map_id": map_id,
                "seen_at": float(now),
            }

    def _prune_cooldowns(self, now: float) -> None:
        expired = [key for key, until in self._cooldown_until.items() if now >= until]
        for key in expired:
            self._cooldown_until.pop(key, None)

    def _in_cooldown(self, candidate: dict, now: float) -> bool:
        until = self._cooldown_until.get(candidate["identity"], 0.0)
        return now < until - 1e-9

    def _best_candidate(self, candidates: list[dict], now: float) -> dict | None:
        available = [
            c
            for c in candidates
            if c.get("position_valid", True) and not self._in_cooldown(c, now)
        ]
        if not available:
            return None
        available.sort(key=self._candidate_sort_key)
        return available[0]

    def _find_identity(self, candidates: list[dict], identity: tuple[str, int]) -> dict | None:
        key, track_id = identity
        valid = [c for c in candidates if c.get("position_valid", True)]
        exact = next((c for c in valid if c["identity"] == identity), None)
        if exact is not None:
            return exact
        if track_id > 0:
            # 同一只守卫暂时丢失 MOT id 时仍按 guard_key 续上，避免误判消除。
            fallback = [c for c in valid if c["guard_key"] == key and c["track_id"] <= 0]
            if fallback:
                fallback.sort(key=self._candidate_sort_key)
                return fallback[0]
        # MOT 重分配 track_id 后同一 guard_key 的新候选直接续接当前锁，
        # 不再走 CLEARING -> 离开视野 -> 重新确认的抖动链路。
        same_key = [c for c in valid if c["guard_key"] == key]
        if same_key:
            same_key.sort(key=self._candidate_sort_key)
            return same_key[0]
        return None

    def _relink_locked_identity(self, found: dict) -> None:
        old = self._locked_identity
        new = found.get("identity")
        if new is None or old == new:
            return
        self._locked_identity = new
        _LOG.log_event(
            INFO,
            SOURCE,
            "守卫目标换轨续接",
            guard_key=str(found.get("guard_key") or "-"),
            old_track_id=int(old[1]) if isinstance(old, tuple) and len(old) > 1 else 0,
            new_track_id=int(new[1]) if isinstance(new, tuple) and len(new) > 1 else 0,
            dx=round(float(found.get("dx", 0.0) or 0.0), 1),
            dy=round(float(found.get("dy", 0.0) or 0.0), 1),
            distance=round(float(found.get("distance", 0.0) or 0.0), 1),
            state=self._state.value,
        )

    # ---- 状态机 ---------------------------------------------------------

    def _update_confirming(
        self, candidates: list[dict], world: WorldState, now: float
    ) -> GuardDecision:
        chosen: dict | None = None
        if self._confirm_identity is not None:
            current = self._find_identity(candidates, self._confirm_identity)
            best = self._best_candidate(candidates, now)
            if current is not None and not self._in_cooldown(current, now):
                if best is not None and int(best["priority"]) > int(current["priority"]):
                    chosen = best
                else:
                    chosen = current
            else:
                chosen = best
        else:
            chosen = self._best_candidate(candidates, now)
        if chosen is not None and not bool(chosen.get("position_valid", True)):
            # 无玩家锚点占位帧（no_player_anchor）不能进入确认/锁定。
            chosen = None
        if chosen is None:
            self._state = GuardState.IDLE
            self._confirm_identity = None
            self._confirm_count = 0
            decision = GuardDecision(False, GuardState.IDLE, "no_guard")
            self._last_decision = decision
            return decision
        identity = chosen["identity"]
        if identity == self._confirm_identity:
            self._confirm_count += 1
        else:
            self._confirm_identity = identity
            self._confirm_count = 1
        if self._confirm_count < self._confirm_frames:
            self._state = GuardState.CONFIRMING
            decision = GuardDecision(
                False,
                GuardState.CONFIRMING,
                "confirming",
                guard_key=chosen["guard_key"],
                display_name=chosen["display_name"],
                strategy=chosen["rule"].strategy,
                prefer_skill_mode=chosen["rule"].prefer_skill_mode,
                target=self._snapshot_target(chosen, now, chosen["rule"].strategy),
            )
            self._last_decision = decision
            return decision
        return self._engage(chosen, world, now)

    def _engage(self, candidate: dict, world: WorldState, now: float) -> GuardDecision:
        rule: GuardRule = candidate["rule"]
        if not bool(candidate.get("position_valid", True)):
            # 无锚点候选的 dx/dy=0 是占位，禁止按其距离 0 锁定/触发追击。
            self._state = GuardState.IDLE
            self._locked_identity = None
            self._target = None
            self._confirm_identity = None
            self._confirm_count = 0
            decision = GuardDecision(
                False,
                GuardState.IDLE,
                "no_player_anchor",
                guard_key=rule.key,
                display_name=rule.display_name,
            )
            self._last_decision = decision
            return decision
        self._locked_identity = candidate["identity"]
        self._target = candidate
        self._confirm_identity = None
        self._confirm_count = 0
        self._engaged_at = now
        self._last_guard_seen_at[str(rule.key)] = float(now)
        self._budget_until = now + self._max_engage_sec
        self._clear_started_at = 0.0
        self._clearing_from = None
        self._timed_out = False
        self._evade_reposition_active = False
        self._rope_evade_active = False
        clear_done = self.is_active_clear_done(
            rule.key, candidate["track_id"]
        )
        if clear_done:
            self._pending_chase.pop(rule.key, None)
        clear_pending = False
        if rule.clear_before_kill and rule.clear_steps:
            # clear_before_kill + 步骤流语义就是“先消除再处理”；即使策略列仍是
            # evade，也不能在消除后继续规避/重复消除。
            if not clear_done:
                self._state = GuardState.ALERT_PAUSED
                clear_pending = True
            else:
                self._state = self._state_for_strategy(
                    self._effective_post_strategy(rule)
                )
        elif rule.strategy == "kill_priority":
            self._state = GuardState.ENGAGING_KILL
            if rule.clear_before_kill and not clear_done:
                # 先完成主动消除工作流，避免提前攻击导致该守卫进入不可消除状态。
                self._state = GuardState.ALERT_PAUSED
                clear_pending = True
        elif rule.strategy == "evade":
            self._state = GuardState.EVADING
        else:
            self._state = GuardState.ALERT_PAUSED
        self._clear_flow_started_at = now if clear_pending else None
        _LOG.log_event(
            INFO,
            SOURCE,
            "守卫确认触发处置",
            guard_key=rule.key,
            display_name=rule.display_name,
            state=self._state.value,
            strategy=rule.strategy,
            priority=rule.priority,
            track_id=candidate["track_id"],
            dx=round(candidate["dx"], 1),
            dy=round(candidate["dy"], 1),
            distance=round(candidate["distance"], 1),
        )
        return self._active_decision(candidate, world, now, reason=f"engage:{rule.strategy}")

    def _update_active(
        self, candidates: list[dict], world: WorldState, now: float
    ) -> GuardDecision:
        identity = self._locked_identity
        if identity is None:
            self._state = GuardState.IDLE
            decision = GuardDecision(False, GuardState.IDLE, "no_lock")
            self._last_decision = decision
            return decision
        found = self._find_identity(candidates, identity)
        if found is not None and not bool(found.get("position_valid", True)):
            # 占位帧不作为可追击目标；按目标暂失进入 CLEARING 宽限，
            # 等待有效锚点帧恢复，避免按 dx=dy=0 触发距离 0 锁定/追击。
            found = None
        if found is not None and found["identity"] != identity:
            self._relink_locked_identity(found)
            identity = found["identity"]
        if found is None:
            previous_state = self._state
            self._state = GuardState.CLEARING
            if previous_state in (
                GuardState.ENGAGING_KILL,
                GuardState.EVADING,
                GuardState.ALERT_PAUSED,
            ):
                self._clearing_from = previous_state
            else:
                self._clearing_from = self._strategy_state_for_rule(
                    self._rules.get(identity[0])
                )
            self._clear_started_at = now
            decision = GuardDecision(
                True,
                GuardState.CLEARING,
                "clearing",
                guard_key=self._target["guard_key"] if self._target else identity[0],
                display_name=self._target["display_name"] if self._target else "",
                strategy=self._strategy_for_state(self._clearing_from),
                prefer_skill_mode=(
                    self._target["rule"].prefer_skill_mode if self._target else ""
                ),
                target=(
                    self._snapshot_target(self._target, now, self._strategy_for_state(self._clearing_from))
                    if self._target
                    else None
                ),
                elapsed_sec=self._elapsed(now),
                remaining_sec=0.0,
                timed_out=self._timed_out,
            )
            self._last_decision = decision
            return decision
        self._target = found
        rule: GuardRule = found["rule"]
        # 目标消失后在宽限期内重新出现：恢复原处置态（若消除已在丢失期间完成则直接进击杀）。
        if self._state == GuardState.CLEARING:
            restored = self._restored_state_after_clearing(
                rule, found["track_id"]
            )
            if self._timed_out:
                restored = self._timeout_state(rule)
            self._state = restored
            self._clearing_from = None
            self._clear_started_at = 0.0
        if (
            rule.clear_before_kill
            and rule.clear_steps
            and self.is_active_clear_done(rule.key, found["track_id"])
            and self._state != GuardState.ENGAGING_KILL
        ):
            # 消除期间 MOT 重新分配了 track_id 时 mark 可能未直接命中旧锁，
            # 后续更新发现该 guard_key 已完成消除则立即切回有效后置策略（默认击杀）。
            effective = self._effective_post_strategy(rule)
            if effective == "kill_priority":
                self._state = GuardState.ENGAGING_KILL
                # 步骤流可能耗时超过旧预算；移交击杀时重新给足独立击杀预算。
                self._engaged_at = now
                self._budget_until = now + self._max_engage_sec
                self._timed_out = False
                self._rope_evade_active = False
                self._evade_reposition_active = False
        # 独立预算计时器：超时只降级一次，绝不反复重置。
        if (
            not self._timed_out
            and self._budget_until > 0.0
            and now >= self._budget_until - 1e-9
        ):
            return self._handle_timeout(found, world, now)
        if self._state == GuardState.ENGAGING_KILL:
            return self._active_decision(found, world, now, reason="engage_kill")
        if self._state == GuardState.EVADING:
            return self._evade_decision(found, world, now)
        return self._active_decision(found, world, now, reason="alert_pause")

    def _update_clearing(
        self,
        candidates: list[dict],
        world: WorldState | None = None,
        now: float | None = None,
    ) -> GuardDecision:
        # 兼容旧签名 ``_update_clearing(candidates, now)``；新调用必须带真实 world，
        # 这样 CLEARING 宽限期内目标复现时 EVADING 当帧即可按平台边界出方向键。
        if now is None:
            if isinstance(world, (int, float)):
                now = float(world)
                world = None
            else:
                now = float(self._last_update_at)
        else:
            now = float(now)
        identity = self._locked_identity
        found = self._find_identity(candidates, identity) if identity is not None else None
        if found is not None:
            if identity is not None and found["identity"] != identity:
                self._relink_locked_identity(found)
            # 宽限期内目标回来：恢复原处置状态（若消除已完成则直接进击杀）。
            rule: GuardRule = found["rule"]
            self._target = found
            restored = self._restored_state_after_clearing(
                rule, found["track_id"]
            )
            if self._timed_out:
                restored = self._timeout_state(rule)
            self._state = restored
            self._clearing_from = None
            self._clear_started_at = 0.0
            if (
                not self._timed_out
                and self._budget_until > 0.0
                and now >= self._budget_until - 1e-9
            ):
                return self._handle_timeout(found, world, now)
            if self._state == GuardState.ENGAGING_KILL:
                return self._active_decision(found, world, now, reason="engage_kill")
            if self._state == GuardState.EVADING:
                return self._evade_decision(found, world, now)
            return self._active_decision(found, world, now, reason="alert_pause")
        elapsed = max(0.0, now - self._clear_started_at)
        if elapsed >= self._clear_grace_sec - 1e-9:
            return self._finish_cleared(now)
        key = identity[0] if identity is not None else (self.locked_key or "")
        rule = self._rules.get(key)
        strategy = self._strategy_for_state(self._clearing_from)
        target = self._target
        decision = GuardDecision(
            True,
            GuardState.CLEARING,
            "clearing",
            guard_key=key,
            display_name=(target["display_name"] if target else (rule.display_name if rule else "")),
            strategy=strategy,
            prefer_skill_mode=(rule.prefer_skill_mode if rule else ""),
            target=(
                self._snapshot_target(target, now, strategy) if target is not None else None
            ),
            elapsed_sec=self._elapsed(now),
            remaining_sec=0.0,
            timed_out=self._timed_out,
        )
        self._last_decision = decision
        return decision

    def _handle_timeout(
        self, candidate: dict, world: WorldState | None, now: float
    ) -> GuardDecision:
        rule: GuardRule = candidate["rule"]
        self._timed_out = True
        self.timeout_count += 1
        self.last_timeout_action = rule.on_timeout
        self._cooldown_until[candidate["identity"]] = (
            now + self._cooldown_after_timeout_sec
        )
        elapsed = self._elapsed(now)
        _LOG.log_event(
            WARN,
            SOURCE,
            "守卫处置超时降级",
            guard_key=rule.key,
            display_name=rule.display_name,
            state=self._state.value,
            on_timeout=rule.on_timeout,
            elapsed_sec=round(elapsed, 2),
            max_engage_sec=self._max_engage_sec,
            cooldown_sec=self._cooldown_after_timeout_sec,
        )
        if rule.on_timeout == "resume_patrol":
            key = rule.key
            strategy = rule.strategy
            snapshot = self._snapshot_target(candidate, now, "resume_patrol")
            self._clear_lock()
            decision = GuardDecision(
                False,
                GuardState.IDLE,
                "timeout_resume_patrol",
                guard_key=key,
                display_name=rule.display_name,
                strategy=strategy,
                prefer_skill_mode=rule.prefer_skill_mode,
                target=snapshot,
                timed_out=True,
                elapsed_sec=elapsed,
                remaining_sec=0.0,
            )
            self._last_decision = decision
            return decision
        if rule.on_timeout == "alert_pause":
            self._state = GuardState.ALERT_PAUSED
            return self._active_decision(
                candidate, world, now, reason="timeout_alert_pause", timed_out=True
            )
        self._state = GuardState.EVADING
        return self._active_decision(
            candidate, world, now, reason="timeout_evade", timed_out=True
        )

    def _finish_cleared(self, now: float) -> GuardDecision:
        elapsed = self._elapsed(now)
        identity = self._locked_identity
        key = identity[0] if identity is not None else ""
        rule = self._rules.get(key)
        target_snapshot = (
            self._snapshot_target(self._target, now, self._strategy_for_state(self._clearing_from))
            if self._target is not None
            else None
        )
        cleared_was_kill = self._strategy_for_state(self._clearing_from) == "kill_priority"
        # 配置了 clear_steps 的规则，“消除”由主动消除流程完成时登记；
        # 击杀途中目标暂时离开视野只是 CLEARING 宽限到期，不能算一次消除。
        has_step_clear = bool(
            rule is not None and rule.clear_before_kill and rule.clear_steps
        )
        if cleared_was_kill and not has_step_clear:
            self.cleared_count += 1
            self.last_clear_elapsed = elapsed
            self.last_clear_key = key
            _LOG.log_event(
                INFO,
                SOURCE,
                "守卫已消除",
                guard_key=key,
                display_name=rule.display_name if rule else "",
                elapsed_sec=round(elapsed, 2),
                timed_out=self._timed_out,
            )
        elif has_step_clear:
            _LOG.log_event(
                INFO,
                SOURCE,
                "守卫目标离开视野",
                guard_key=key,
                display_name=rule.display_name if rule else "",
                strategy=self._strategy_for_state(self._clearing_from),
                elapsed_sec=round(elapsed, 2),
            )
        else:
            _LOG.log_event(
                INFO,
                SOURCE,
                "守卫目标消失",
                guard_key=key,
                display_name=rule.display_name if rule else "",
                strategy=self._strategy_for_state(self._clearing_from),
                elapsed_sec=round(elapsed, 2),
            )
        decision = GuardDecision(
            False,
            GuardState.IDLE,
            "cleared",
            guard_key=key,
            display_name=rule.display_name if rule else "",
            strategy=self._strategy_for_state(self._clearing_from),
            prefer_skill_mode=rule.prefer_skill_mode if rule else "",
            target=target_snapshot,
            cleared=True,
            timed_out=self._timed_out,
            elapsed_sec=elapsed,
            remaining_sec=0.0,
        )
        self._clear_lock()
        self._last_decision = decision
        return decision

    def _clear_lock(self) -> None:
        # 目标暂时离开识别范围也会走 CLEARING -> _clear_lock；已消除标记必须保留到
        # 看到 dying/dead 或 reset_transient_state_on_resume，避免重新出现时重复消除。
        self._state = GuardState.IDLE
        self._locked_identity = None
        self._target = None
        self._engaged_at = 0.0
        self._budget_until = 0.0
        self._clear_started_at = 0.0
        self._clearing_from = None
        self._timed_out = False
        self._evade_reposition_active = False
        self._rope_evade_active = False

    def _schedule_pending_chase(self, guard_key: str, moment: float) -> None:
        key = str(guard_key or "")
        if not key:
            return
        target = self._last_seen_targets.get(key)
        if not isinstance(target, dict):
            return
        seen_at = float(target.get("seen_at", 0.0) or 0.0)
        if moment - seen_at > self._last_seen_ttl_sec + 1e-9:
            return
        entry = dict(target)
        entry["recorded_at"] = float(moment)
        self._pending_chase[key] = entry
        _LOG.log_event(
            INFO,
            SOURCE,
            "记录消除后待追击目标",
            guard_key=key,
            world_x=round(float(entry.get("world_x", 0.0)), 1),
            world_y=round(float(entry.get("world_y", 0.0)), 1),
            plat_id=entry.get("plat_id"),
            seen_age_sec=round(max(0.0, moment - seen_at), 2),
        )

    def pending_chase_target(
        self, guard_key: str | None = None, now: float | None = None
    ) -> dict | None:
        moment = self._last_update_at if now is None else float(now)
        for key in list(self._pending_chase.keys()):
            entry = self._pending_chase.get(key) or {}
            seen_at = float(entry.get("seen_at", 0.0) or 0.0)
            if (
                not self.is_active_clear_done(key, 0)
                or moment - seen_at > self._last_seen_ttl_sec + 1e-9
            ):
                self._pending_chase.pop(key, None)
        if guard_key is not None:
            entry = self._pending_chase.get(str(guard_key or ""))
            return dict(entry) if isinstance(entry, dict) else None
        if not self._pending_chase:
            return None
        latest_key, latest = max(
            self._pending_chase.items(),
            key=lambda item: float(item[1].get("seen_at", 0.0) or 0.0),
        )
        return dict(latest) if isinstance(latest, dict) else None

    def mark_active_clear_failed(
        self,
        guard_key: str,
        now: float,
        cooldown_sec: float | None = None,
    ) -> float:
        key = str(guard_key or "")
        if not key:
            return 0.0
        if cooldown_sec is None:
            rule = self._rules.get(key)
            if rule is not None:
                cooldown_sec = rule.active_clear_retry_cooldown_sec
            else:
                cooldown_sec = float(
                    (self._profile.get("active_clear") or {}).get(
                        "active_clear_retry_cooldown_sec", 15.0
                    )
                    or 0.0
                )
        try:
            cooldown = max(0.0, float(cooldown_sec))
        except (TypeError, ValueError):
            cooldown = 15.0
        moment = float(now)
        until = moment + cooldown
        self._clear_retry_cooldown_until[key] = until
        _LOG.log_event(
            INFO,
            SOURCE,
            "主动消除失败进入冷却",
            guard_key=key,
            cooldown_sec=round(cooldown, 2),
            cooldown_until=round(until, 2),
        )
        return cooldown

    def clear_retry_cooldown_remaining(self, guard_key: str, now: float) -> float:
        until = self._clear_retry_cooldown_until.get(str(guard_key or ""), 0.0)
        return max(0.0, float(until) - float(now))

    def can_start_active_clear(self, guard_key: str, now: float) -> bool:
        key = str(guard_key or "")
        if not key:
            return True
        if self.is_active_clear_done(key, 0):
            return False
        until = self._clear_retry_cooldown_until.get(key, 0.0)
        return float(now) >= float(until) - 1e-9

    def clear_key_reset_absent_sec(self) -> float:
        """key 级已消除标记的过期阈值（秒）；0 表示禁用。"""
        active = self._profile.get("active_clear") or {}
        try:
            return max(
                0.0,
                float(active.get("active_clear_key_reset_absent_sec", 600.0) or 0.0),
            )
        except (TypeError, ValueError):
            return 600.0

    def _expire_stale_clear_marks(self, moment: float) -> None:
        """守卫长时间未再出现后重置 key 级「已消除」标记。

        实机 02:05 消除完成写入 (guard_heishan, 0)，之后到 03:06 近 1 小时未再
        确认出现；但死亡框在 vision dying 分支没有 guard_key，_observe_guard_deaths
        永远看不到死亡，标记一直残留，03:06 新刷新被误判「已消除」直接攻击导致回城。
        黑山老妖每次出现都要重新走消除步骤：以最后可见/登记时刻起超过阈值即清理，
        视为新一轮刷新。
        """
        ttl = self.clear_key_reset_absent_sec()
        if ttl <= 0.0 or not self._cleared_identities:
            return
        keys = {key for key, _ in self._cleared_identities}
        for key in keys:
            last = self._last_guard_seen_at.get(key)
            if last is None:
                last = self._clear_marked_at.get(key)
            if last is None:
                continue
            absent = float(moment) - float(last)
            if absent <= ttl + 1e-9:
                continue
            self._cleared_identities = {
                identity for identity in self._cleared_identities if identity[0] != key
            }
            self._clear_retry_cooldown_until.pop(key, None)
            self._pending_chase.pop(key, None)
            self._last_guard_seen_at.pop(key, None)
            self._clear_marked_at.pop(key, None)
            _LOG.log_event(
                INFO,
                SOURCE,
                "守卫长时间未再出现，重置主动消除完成标记",
                guard_key=key,
                absent_sec=round(absent, 1),
                reset_after_sec=round(ttl, 1),
            )

    def is_active_clear_done(self, guard_key: str, track_id: int) -> bool:
        key = str(guard_key or "")
        tid = int(track_id or 0)
        if (key, tid) in self._cleared_identities:
            return True
        if tid <= 0 and any(k == key for k, _ in self._cleared_identities):
            return True
        if tid > 0 and (key, 0) in self._cleared_identities:
            return True
        return False

    def mark_active_clear_done(
        self, guard_key: str, track_id: int, now: float | None = None
    ) -> bool:
        """主动消除完成后登记 identity；命中当前锁定目标时按 post_clear_strategy 移交。"""
        key = str(guard_key or "")
        tid = int(track_id or 0)
        moment = self._last_update_at if now is None else float(now)
        already_done = self.is_active_clear_done(key, tid)
        self._cleared_identities.add((key, tid))
        # 同 guard_key 的 key 级标记，MOT 重新分配 track_id 后也不重复消除。
        self._cleared_identities.add((key, 0))
        self._clear_marked_at[key] = moment
        self._last_guard_seen_at[key] = moment
        rule_for_key = self._rules.get(key)
        if rule_for_key is None and self._target is not None:
            rule_for_key = self._target.get("rule")
        if not already_done:
            # “累计消除”只统计真正完成的主动消除流程，不统计击杀途中暂失视野。
            # 计时口径：确认进入主动消除时刻 → 本次消除移交时刻；不能用 _engaged_at
            # （目标中途离开视野会走 _finish_cleared 清零，导致日志 elapsed_sec=0.0）。
            flow_started = self._clear_flow_started_at
            if flow_started is not None and moment >= float(flow_started):
                elapsed = max(0.0, float(moment) - float(flow_started))
            else:
                elapsed = self._elapsed(moment)
            self.cleared_count += 1
            self.last_clear_elapsed = elapsed
            self.last_clear_key = key
            _LOG.log_event(
                INFO,
                SOURCE,
                "守卫已消除",
                guard_key=key,
                display_name=rule_for_key.display_name if rule_for_key else "",
                track_id=tid,
                elapsed_sec=round(elapsed, 2),
            )
            self._clear_flow_started_at = None
        effective = self._effective_post_strategy(rule_for_key)
        locked = self._locked_identity
        if locked is None:
            if effective == "kill_priority":
                self._schedule_pending_chase(key, moment)
            return False
        locked_key, locked_tid = locked
        exact_match = locked_key == key and locked_tid == tid
        key_only_match = tid <= 0 and locked_key == key
        if not (exact_match or key_only_match):
            if locked_key != key and effective == "kill_priority":
                self._schedule_pending_chase(key, moment)
            return False
        rule = self._rules.get(locked_key) or rule_for_key
        if effective != "kill_priority":
            return False
        self._pending_chase.pop(key, None)
        self._state = GuardState.ENGAGING_KILL
        self._engaged_at = moment
        self._budget_until = moment + self._max_engage_sec
        self._timed_out = False
        self._rope_evade_active = False
        self._evade_reposition_active = False
        self._clearing_from = None
        self._clear_started_at = 0.0
        if self._target is not None:
            decision = self._active_decision(
                self._target,
                None,
                moment,
                reason="active_clear_done:kill_priority",
            )
        else:
            decision = GuardDecision(
                True,
                GuardState.ENGAGING_KILL,
                "active_clear_done:kill_priority",
                guard_key=locked_key,
                strategy="kill_priority",
                elapsed_sec=0.0,
                remaining_sec=self._remaining(moment),
            )
            self._last_decision = decision
        _LOG.log_event(
            INFO,
            SOURCE,
            "主动消除完成移交击杀",
            guard_key=locked_key,
            track_id=tid,
            strategy=effective,
            budget_sec=round(self._max_engage_sec, 2),
        )
        return True

    # ---- 输出构造 -------------------------------------------------------

    def _restored_state_after_clearing(
        self, rule: GuardRule, track_id: int
    ) -> GuardState:
        if (
            rule.clear_before_kill
            and rule.clear_steps
            and self.is_active_clear_done(rule.key, track_id)
        ):
            return self._state_for_strategy(
                self._effective_post_strategy(rule)
            )
        return self._clearing_from or self._strategy_state_for_rule(rule)

    def _effective_post_strategy(self, rule: GuardRule | None) -> str:
        """消除完成后的有效策略。

        - 显式配置 rule.post_clear_strategy / workflow.post_clear_strategy 优先；
        - 未配置但规则启用了 clear_before_kill 且存在 clear_steps 时，语义默认
          为 kill_priority（先消除再击杀），避免沿用旧 evade 策略导致不还手/循环消除。
        """
        workflow = ((self._profile.get("active_clear") or {}).get("workflow") or {})
        explicit = (
            (rule.post_clear_strategy if rule is not None else "")
            or str(workflow.get("post_clear_strategy") or "")
        ).strip().lower()
        if explicit:
            return explicit
        if rule is not None and rule.clear_before_kill and rule.clear_steps:
            return "kill_priority"
        if rule is not None:
            return str(rule.strategy or "").strip().lower()
        return ""

    @staticmethod
    def _state_for_strategy(strategy: str) -> GuardState:
        value = str(strategy or "").strip().lower()
        if value == "kill_priority":
            return GuardState.ENGAGING_KILL
        if value == "evade":
            return GuardState.EVADING
        return GuardState.ALERT_PAUSED

    def _strategy_state_for_rule(self, rule: GuardRule | None) -> GuardState:
        if rule is None:
            return GuardState.IDLE
        return self._state_for_strategy(self._effective_post_strategy(rule))

    @staticmethod
    def _timeout_state(rule: GuardRule) -> GuardState:
        if rule.on_timeout == "alert_pause":
            return GuardState.ALERT_PAUSED
        if rule.on_timeout == "evade":
            return GuardState.EVADING
        return GuardState.IDLE

    @staticmethod
    def _strategy_for_state(state: GuardState | None) -> str:
        if state == GuardState.ENGAGING_KILL:
            return "kill_priority"
        if state == GuardState.EVADING:
            return "evade"
        if state == GuardState.ALERT_PAUSED:
            return "alert_pause"
        return ""

    def _snapshot_target(self, candidate: dict, now: float, strategy: str) -> dict:
        rule: GuardRule = candidate["rule"]
        return {
            "guard_key": candidate["guard_key"],
            "display_name": candidate["display_name"],
            "name": candidate["name"],
            "track_id": int(candidate["track_id"]),
            "cls": int(candidate["cls"]),
            "score": float(candidate["score"]),
            "bbox": candidate["bbox"],
            "screen_x": float(candidate["screen_x"]),
            "screen_y": float(candidate["screen_y"]),
            "dx": float(candidate["dx"]),
            "dy": float(candidate["dy"]),
            "distance": float(candidate["distance"]),
            "world_x": float(candidate["world_x"]),
            "world_y": float(candidate["world_y"]),
            "attackable": bool(candidate.get("attackable", True)),
            "gate_reason": str(candidate.get("gate_reason") or ""),
            "position_valid": bool(candidate.get("position_valid", True)),
            "priority": int(candidate["priority"]),
            "guard_priority": int(candidate["priority"]),
            "strategy": strategy,
            "prefer_skill_mode": rule.prefer_skill_mode,
            "safe_dist_px": float(rule.safe_dist_px),
            "on_timeout": rule.on_timeout,
            "elapsed_sec": round(self._elapsed(now), 3),
        }

    def _active_decision(
        self,
        candidate: dict,
        world: WorldState | None,
        now: float,
        *,
        reason: str,
        timed_out: bool | None = None,
        keys: tuple[str, ...] | None = None,
        need_reposition: bool = False,
    ) -> GuardDecision:
        rule: GuardRule = candidate["rule"]
        strategy = self._strategy_for_state(self._state)
        if keys is None:
            if self._state == GuardState.EVADING and world is not None:
                keys, need_reposition = self._evade_action(candidate, world, rule)
            else:
                keys = ()
        rope_enabled = bool((self._profile.get("rope_evade") or {}).get("enabled"))
        need_rope_evade = bool(
            rope_enabled
            and self._state in (GuardState.EVADING, GuardState.ALERT_PAUSED)
        )
        self._rope_evade_active = need_rope_evade
        decision = GuardDecision(
            True,
            self._state,
            reason,
            guard_key=candidate["guard_key"],
            display_name=candidate["display_name"],
            strategy=strategy,
            prefer_skill_mode=rule.prefer_skill_mode,
            target=self._snapshot_target(candidate, now, strategy),
            keys=tuple(keys),
            need_reposition=bool(need_reposition),
            need_rope_evade=need_rope_evade,
            timed_out=self._timed_out if timed_out is None else bool(timed_out),
            elapsed_sec=self._elapsed(now),
            remaining_sec=self._remaining(now),
        )
        self._last_decision = decision
        return decision

    def _evade_decision(
        self, candidate: dict, world: WorldState | None, now: float
    ) -> GuardDecision:
        rule: GuardRule = candidate["rule"]
        if world is None:
            return self._active_decision(
                candidate, world, now, reason="evade", timed_out=None
            )
        keys, need_reposition = self._evade_action(candidate, world, rule)
        reason = "evade"
        if need_reposition:
            reason = "evade_reposition"
        elif not keys:
            reason = "evade_hold"
        return self._active_decision(
            candidate,
            world,
            now,
            reason=reason,
            keys=keys,
            need_reposition=need_reposition,
        )

    def _evade_action(
        self, candidate: dict, world: WorldState, rule: GuardRule
    ) -> tuple[tuple[str, ...], bool]:
        if candidate["distance"] >= rule.safe_dist_px - 1e-9:
            self._evade_reposition_active = False
            return (), False
        dx = float(candidate["dx"])
        away_dir = -1 if dx >= 0.0 else 1
        bounds = self._platform_bounds(world)
        if bounds is not None:
            lo, hi = bounds
            try:
                wx = float(getattr(world, "wx", 0.0) or 0.0)
            except (TypeError, ValueError):
                self._evade_reposition_active = True
                return (), True
            if lo <= wx <= hi:
                if abs(dx) < 1e-6:
                    left_space = wx - lo
                    right_space = hi - wx
                    away_dir = 1 if right_space > left_space else -1
                space = (wx - lo) if away_dir < 0 else (hi - wx)
                if space <= _EVADE_REPOSITION_ENTER_PX:
                    self._evade_reposition_active = True
                    return (), True
                if self._evade_reposition_active:
                    if space < _EVADE_REPOSITION_EXIT_PX:
                        # 滞回区：已请求换平台时不在边界附近切回同平台移动。
                        return (), True
                    self._evade_reposition_active = False
            else:
                # 角色坐标尚未与平台对齐时不冒险盲走，交给 planner 重新定位。
                self._evade_reposition_active = True
                return (), True
        key = "left" if away_dir < 0 else "right"
        return (key,), False

    def _platform_bounds(self, world: WorldState) -> tuple[float, float] | None:
        provider = self._platform_bounds_provider
        plat_id = getattr(world, "plat_id", None)
        if provider is None or plat_id is None:
            return None
        try:
            value = provider(int(plat_id))
        except Exception:
            return None
        if value is None:
            return None
        try:
            lo, hi = value
            lo_f, hi_f = float(lo), float(hi)
        except (TypeError, ValueError):
            return None
        if hi_f <= lo_f:
            return None
        return lo_f, hi_f

    def _elapsed(self, now: float) -> float:
        if self._engaged_at <= 0.0:
            return 0.0
        return max(0.0, float(now) - float(self._engaged_at))

    def _remaining(self, now: float) -> float:
        if self._budget_until <= 0.0 or self._timed_out:
            return 0.0
        return max(0.0, float(self._budget_until) - float(now))
