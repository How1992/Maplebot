"""防挂机怪物守卫自检：状态机 / 复发宽限 / 多目标锁 / 超时降级 / 复位 / 机动差异。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.guard_handler_self_test

全部离线：使用合成 WorldState/检测字典，不依赖游戏、模型与硬件。
"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.combat import Combat, load_combat_params
from brain.guard_handler import GuardHandler, GuardState
from brain.skills import SkillBook, SkillSpec
from contracts import COMBAT, NAV, SAFETY, KeyRequest, WorldState
from guard_profile import load_guard_profile


def _profile(**overrides) -> dict:
    profile = {
        "enabled": True,
        "confirm_frames": 3,
        "clear_grace_sec": 0.5,
        "max_engage_sec": 2.0,
        "cooldown_after_timeout_sec": 1.0,
        "template_scan_hz": 4.0,
        "template_threshold": 0.75,
        "guards": [
            {
                "key": "guard_shield",
                "display_name": "谢尔德",
                "yolo_classes": ["谢尔德"],
                "match_keywords": ["谢尔德"],
                "priority": 100,
                "strategy": "kill_priority",
                "prefer_skill_mode": "single_only",
                "safe_dist_px": 150.0,
                "on_timeout": "evade",
            },
            {
                "key": "guard_heishan",
                "display_name": "黑山老妖",
                "yolo_classes": ["黑山老妖"],
                "match_keywords": ["黑山老妖"],
                "priority": 50,
                "strategy": "evade",
                "prefer_skill_mode": "coexist",
                "safe_dist_px": 150.0,
                "on_timeout": "alert_pause",
            },
        ],
    }
    for key, value in overrides.items():
        profile[key] = value
    return profile


def _guard(
    key: str = "guard_shield",
    *,
    track_id: int = 1,
    dx: float = 80.0,
    dy: float = 0.0,
    priority: int = 0,
    score: float = 0.9,
    name: str | None = None,
) -> dict:
    display = "谢尔德" if key == "guard_shield" else "黑山老妖"
    distance = (dx * dx + dy * dy) ** 0.5
    return {
        "track_id": track_id,
        "cls": 30,
        "name": name or display,
        "score": score,
        "bbox": (600.0 + dx - 20.0, 400.0 - dy - 30.0, 600.0 + dx + 20.0, 400.0 - dy + 30.0),
        "cx": 600.0 + dx,
        "cy": 400.0 - dy,
        "dx": dx,
        "dy": dy,
        "distance": distance,
        "state": "live",
        "attackable": True,
        "is_fresh": True,
        "is_guard": True,
        "guard_key": key,
        "guard_priority": priority,
    }


def _world(
    guards=(),
    *,
    wx: float = 1000.0,
    plat_id: int | None = 1,
    active_only: bool = False,
) -> WorldState:
    world = WorldState(
        wx=wx,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=wx,
        plat_id=plat_id,
        rope_id=None,
    )
    if active_only:
        world.active_guards = [dict(item, is_guard=True) for item in guards]
        world.monsters = [
            {
                "track_id": 99,
                "cls": 0,
                "name": "mob",
                "score": 0.9,
                "bbox": (0.0, 0.0, 10.0, 10.0),
                "cx": 10.0,
                "cy": 10.0,
                "dx": 10.0,
                "dy": 0.0,
                "distance": 10.0,
                "attackable": True,
                "state": "live",
            }
        ]
    else:
        world.monsters = [dict(item) for item in guards]
    return world


# ---------------------------------------------------------------------------
# 状态机验收
# ---------------------------------------------------------------------------


def confirm_and_clear_grace() -> str:
    handler = GuardHandler(profile=_profile())
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    single = handler.update(_world([guard]), 0.0)
    if single.active or handler.state != GuardState.CONFIRMING:
        raise AssertionError(f"单帧误检不应触发处置: {single} / {handler.state}")
    reset = handler.update(_world([]), 0.1)
    if reset.active or handler.state != GuardState.IDLE:
        raise AssertionError(f"单帧消失应清零确认: {reset} / {handler.state}")
    decision = None
    for index in range(3):
        decision = handler.update(_world([guard]), 0.2 + index * 0.05)
    if decision is None or not decision.active or handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"连续 confirm_frames 帧应进入击杀: {decision} / {handler.state}")
    if decision.guard_key != "guard_shield" or decision.prefer_skill_mode != "single_only":
        raise AssertionError(f"目标/技能偏好暴露错误: {decision}")
    # 目标消失但未达到 clear_grace_sec：保持 CLEARING，不立刻交还。
    clearing = handler.update(_world([]), 0.4)
    if handler.state != GuardState.CLEARING or not clearing.active:
        raise AssertionError(f"目标消失应先进入 CLEARING 防抖: {clearing} / {handler.state}")
    # 宽限期内回来：恢复 ENGAGING_KILL。
    back = handler.update(_world([guard]), 0.5)
    if handler.state != GuardState.ENGAGING_KILL or not back.active:
        raise AssertionError(f"宽限期内目标返回应恢复处置: {back} / {handler.state}")
    # 再次消失并超过宽限：判定消除，回 IDLE，记录清除耗时。
    handler.update(_world([]), 0.6)
    cleared = handler.update(_world([]), 1.2)
    if handler.state != GuardState.IDLE or cleared.active or not cleared.cleared:
        raise AssertionError(f"超过 clear_grace_sec 应消除回 IDLE: {cleared} / {handler.state}")
    if handler.cleared_count != 1 or handler.last_clear_elapsed is None:
        raise AssertionError("应记录守卫消除次数与耗时日志字段")
    if abs(handler.last_clear_elapsed - (1.2 - 0.3)) > 1e-6:
        raise AssertionError(f"清除耗时错误: {handler.last_clear_elapsed}")
    return f"单帧过滤→{handler._confirm_frames}帧确认→CLEARING 防抖→消除耗时={handler.last_clear_elapsed:.2f}s"


def multi_guard_priority_lock() -> str:
    profile = _profile(confirm_frames=1)
    handler = GuardHandler(profile=profile)
    high = _guard("guard_shield", track_id=11, dx=240.0, priority=100)
    low = _guard("guard_heishan", track_id=22, dx=20.0, priority=50)
    decision = handler.update(_world([low, high]), 1.0)
    if not decision.active or decision.guard_key != "guard_shield":
        raise AssertionError(f"多守卫应按 priority 锁定高优目标: {decision}")
    for step in range(5):
        # 低优更近且位置抖动，锁定目标不得抖动切换。
        moving_low = _guard("guard_heishan", track_id=22, dx=15.0 + step, priority=50)
        kept = handler.update(_world([moving_low, high]), 1.1 + step * 0.05)
        if kept.guard_key != "guard_shield" or handler.locked_key != "guard_shield":
            raise AssertionError(f"锁定后不应被低优目标抢走: {kept}")
    # 高优目标消失宽限后清除；低优目标仍存在，重新确认后再接管。
    handler.update(_world([low]), 1.5)
    cleared = handler.update(_world([low]), 2.1)
    if handler.state != GuardState.IDLE or not cleared.cleared:
        raise AssertionError(f"高优目标消失宽限后应清锁: {cleared} / {handler.state}")
    re_engaged = handler.update(_world([low]), 2.2)
    if not re_engaged.active or re_engaged.guard_key != "guard_heishan":
        raise AssertionError(f"高优清锁后应可转锁剩余守卫: {re_engaged}")
    return "多守卫按 priority 锁定高优、近距低优不抖动；高优清除后可转锁"


def timeout_downgrade_and_cooldown() -> str:
    for on_timeout, expected_state in (
        ("evade", GuardState.EVADING),
        ("alert_pause", GuardState.ALERT_PAUSED),
    ):
        profile = _profile(
            confirm_frames=1,
            max_engage_sec=1.0,
            cooldown_after_timeout_sec=1.5,
            guards=[
                dict(
                    _profile()["guards"][0],
                    on_timeout=on_timeout,
                )
            ],
        )
        handler = GuardHandler(profile=profile)
        guard = _guard("guard_shield", track_id=7, dx=80.0)
        first = handler.update(_world([guard]), 1.0)
        if first.state != GuardState.ENGAGING_KILL:
            raise AssertionError(f"应先进入击杀: {first}")
        timeout = handler.update(_world([guard]), 2.05)
        if timeout.state != expected_state or not timeout.timed_out:
            raise AssertionError(
                f"超时应降级为 {expected_state}: {timeout} / {handler.state}"
            )
        if timeout.strategy not in ("evade", "alert_pause"):
            raise AssertionError(f"超时降级后 strategy 应对应生效策略: {timeout.strategy}")
        if expected_state == GuardState.EVADING and timeout.keys != ("left",):
            raise AssertionError(f"超时降级 evade 应给出远离守卫方向键: {timeout.keys}")
        if expected_state == GuardState.ALERT_PAUSED and timeout.keys:
            raise AssertionError(f"alert_pause 不得继续发移动键: {timeout.keys}")
        if handler.timeout_count != 1 or handler.last_timeout_action != on_timeout:
            raise AssertionError("超时次数/动作记录错误")
    # resume_patrol：超时回 IDLE，且同目标进入短冷却，冷却期内不立刻重新确认。
    resume_profile = _profile(
        confirm_frames=1,
        max_engage_sec=1.0,
        cooldown_after_timeout_sec=2.0,
        guards=[dict(_profile()["guards"][0], on_timeout="resume_patrol")],
    )
    resume = GuardHandler(profile=resume_profile)
    resume.update(_world([guard]), 1.0)
    timed_out = resume.update(_world([guard]), 2.05)
    if resume.state != GuardState.IDLE or timed_out.active or not timed_out.timed_out:
        raise AssertionError(f"resume_patrol 超时应回 IDLE: {timed_out} / {resume.state}")
    cooling = resume.update(_world([guard]), 2.2)
    if cooling.active or resume.state != GuardState.IDLE:
        raise AssertionError(f"超时后同目标冷却期内不应立刻重新处置: {cooling}")
    after_cd = resume.update(_world([guard]), 4.1)
    if not after_cd.active or resume.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"冷却结束后应可重新处置: {after_cd}")
    return "kill_priority 超时按 on_timeout 降级 evade/alert_pause/resume_patrol，并带同目标冷却"


def evade_requires_reposition() -> str:
    profile = _profile(
        confirm_frames=1,
        guards=[dict(_profile()["guards"][1], strategy="evade", safe_dist_px=150.0)],
    )
    handler = GuardHandler(
        profile=profile,
        platform_bounds_provider=lambda _plat: (400.0, 600.0),
    )
    guard = _guard("guard_heishan", track_id=3, dx=-80.0)
    decision = handler.update(_world([guard], wx=595.0), 1.0)
    if decision.state != GuardState.EVADING or not decision.need_reposition:
        raise AssertionError(f"同平台无退路应请求 planner 临时换平台: {decision}")
    if decision.keys:
        raise AssertionError("需要换平台时不应继续在同平台盲走")
    safe_world = _world([_guard("guard_heishan", track_id=3, dx=80.0)], wx=450.0)
    handler2 = GuardHandler(
        profile=profile,
        platform_bounds_provider=lambda _plat: (400.0, 600.0),
    )
    moving = handler2.update(safe_world, 1.0)
    if moving.need_reposition or moving.keys != ("left",):
        raise AssertionError(f"有退路时应直接向远离方向移动: {moving}")
    return "规避策略：有退路发远离方向键；无退路请求 planner 换平台"


def clearing_replay_and_evade_hysteresis() -> str:
    profile = _profile(
        confirm_frames=1,
        clear_grace_sec=1.0,
        guards=[dict(_profile()["guards"][1], strategy="evade", safe_dist_px=150.0)],
    )
    handler = GuardHandler(
        profile=profile,
        platform_bounds_provider=lambda _plat: (400.0, 600.0),
    )
    guard = _guard("guard_heishan", track_id=3, dx=-80.0)
    world = _world([guard], wx=450.0)
    first = handler.update(world, 1.0)
    if first.state != GuardState.EVADING or first.keys != ("right",):
        raise AssertionError(f"EVADING 初始应远离守卫向右: {first}")
    clearing = handler.update(_world([], wx=450.0), 1.1)
    if clearing.state != GuardState.CLEARING or not clearing.active:
        raise AssertionError(f"目标消失应进入 CLEARING: {clearing}")
    # 宽限期内复现：同一帧必须拿到真实 world，按平台边界直接算出方向键。
    back = handler.update(world, 1.2)
    if back.state != GuardState.EVADING or back.need_reposition or back.keys != ("right",):
        raise AssertionError(f"CLEARING 复现 EVADING 当帧应带 world 出方向键: {back}")

    # 兼容旧签名 `_update_clearing(candidates, now)` 不崩溃。
    handler_old = GuardHandler(
        profile=profile,
        platform_bounds_provider=lambda _plat: (400.0, 600.0),
    )
    handler_old.update(world, 2.0)
    handler_old.update(_world([], wx=450.0), 2.1)
    legacy = handler_old._update_clearing(  # noqa: SLF001
        handler_old._extract_candidates(world), 2.2  # noqa: SLF001
    )
    if legacy.state != GuardState.EVADING:
        raise AssertionError(f"旧调用签名兼容失败: {legacy}")

    # need_reposition 滞回：≤24 进入，恢复 ≥48 才退出，中间不来回抖动。
    hyster = GuardHandler(
        profile=profile,
        platform_bounds_provider=lambda _plat: (400.0, 600.0),
    )
    enter = hyster.update(_world([guard], wx=576.0), 3.0)  # 右侧仅 24px
    if not enter.need_reposition or enter.keys:
        raise AssertionError(f"边界 24px 应进入换平台请求: {enter}")
    hold = hyster.update(_world([guard], wx=570.0), 3.1)  # 30px 滞回区仍保持
    if not hold.need_reposition or hold.keys:
        raise AssertionError(f"滞回区不应立刻切回同平台移动: {hold}")
    exit_ = hyster.update(_world([guard], wx=552.0), 3.2)  # 48px 达到退出阈值
    if exit_.need_reposition or exit_.keys != ("right",):
        raise AssertionError(f"恢复 ≥48px 后退回应走同平台方向键: {exit_}")
    normal = hyster.update(_world([guard], wx=570.0), 3.3)  # 30px 未达进入阈值
    if normal.need_reposition or normal.keys != ("right",):
        raise AssertionError(f"未进入滞回态时 30px 可同平台移动: {normal}")
    return "CLEARING 复现当帧带 world 出方向键；need_reposition 24/48px 滞回生效且兼容旧签名"


def reset_after_takeover() -> str:
    profile = _profile(confirm_frames=2)
    handler = GuardHandler(profile=profile)
    guard = _guard("guard_shield", track_id=5, dx=90.0)
    handler.update(_world([guard]), 1.0)
    engaged = handler.update(_world([guard]), 1.1)
    if not engaged.active or handler.locked_key != "guard_shield":
        raise AssertionError(f"应先锁定守卫: {engaged}")
    handler.reset_transient_state_on_resume(5.0)
    if handler.state != GuardState.IDLE or handler.locked_key or handler.locked_track_id:
        raise AssertionError(f"复位后不得残留锁: {handler.state_dict()}")
    if handler.last_decision.active or handler.state_dict()["elapsed_sec"] != 0.0:
        raise AssertionError(f"复位后不得残留旧计时: {handler.state_dict()}")
    after = handler.update(_world([guard]), 5.1)
    if after.active or handler.state != GuardState.CONFIRMING:
        raise AssertionError(f"复位后必须重新走确认帧: {after} / {handler.state}")
    ready = handler.update(_world([guard]), 5.2)
    if not ready.active or handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"重新确认后应可正常接管: {ready}")
    return "reset_transient_state_on_resume 清锁/清旧计时，恢复后需重新确认"


def disabled_and_active_guards_snapshot() -> str:
    disabled = GuardHandler(profile=_profile(enabled=False))
    decision = disabled.update(_world([_guard()]), 1.0)
    if decision.active or decision.reason != "disabled" or disabled.state != GuardState.IDLE:
        raise AssertionError(f"enabled=false 必须零处置直通: {decision}")
    handler = GuardHandler(profile=_profile(confirm_frames=1))
    # 只提供 WorldState.active_guards 快照（monsters 只有普通怪）也应可识别。
    world = _world([_guard("guard_shield", track_id=8, dx=60.0)], active_only=True)
    active = handler.update(world, 1.0)
    if not active.active or active.guard_key != "guard_shield":
        raise AssertionError(f"应兼容 active_guards 只读快照输入: {active}")
    return "enabled=false 直通；WorldState.active_guards 只读快照可驱动状态机"


def config_validation_and_reload() -> str:
    real = load_guard_profile()
    if not isinstance(real["enabled"], bool) or not real["guards"]:
        raise AssertionError("真实 guard_profile.json 应可加载并包含规则")
    if real["confirm_frames"] < 1 or real["max_engage_sec"] <= 0:
        raise AssertionError(f"真实 guard_profile.json 全局参数非法: {real}")
    try:
        load_guard_profile(
            profile={"enabled": True, "guards": [{"key": "x", "strategy": "bad"}]}
        )
    except ValueError:
        pass
    else:
        raise AssertionError("非法 strategy 必须被配置校验拒绝")
    try:
        load_guard_profile(
            profile={
                "enabled": True,
                "guards": [{"key": "dup"}, {"key": "dup"}],
            }
        )
    except ValueError:
        pass
    else:
        raise AssertionError("重复 guard key 必须被配置校验拒绝")
    handler = GuardHandler(profile=_profile(confirm_frames=1))
    guard = _guard("guard_shield", track_id=2, dx=80.0)
    handler.update(_world([guard]), 1.0)
    handler.reload(profile=_profile(enabled=False))
    if handler.enabled or handler.state != GuardState.IDLE or handler.locked_key:
        raise AssertionError(f"热重载关闭应清空守卫状态: {handler.state_dict()}")
    handler.reload(profile=_profile(confirm_frames=1))
    if not handler.enabled:
        raise AssertionError("热重载重新启用失败")
    return "配置默认值/字段校验/重复 key 拒绝与 Handler 热重载复位正确"


def potion_preserves_guard_budget() -> str:
    class _PotionSafety:
        mode = "ok"

        def set_attack_busy(self, busy: bool) -> None:
            del busy

        def update(self, world, now, dt=0.0):
            del world, now, dt
            if self.mode == "potion":
                return False, KeyRequest(("hp_key",), SAFETY, 0.2), "potion:hp"
            return False, None, "ok"

        def reset(self) -> None:
            self.mode = "ok"

    safety = _PotionSafety()
    handler = GuardHandler(
        profile=_profile(confirm_frames=3, max_engage_sec=1.0)
    )
    brain = Brain(
        combat=_combat_for_guard(False),
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": False,
                "combat_enabled": True,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
        guard=handler,
    )
    world = WorldState(
        wx=1000.0,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=1000.0,
        plat_id=1,
        rope_id=None,
        monsters=[_target_dict(1, 60.0)],
    )
    brain.update(world, 1.0)
    brain.update(world, 1.1)
    if handler.state != GuardState.CONFIRMING:
        raise AssertionError(f"前两帧应处于确认中: {handler.state}")
    safety.mode = "potion"
    # 第 3 帧在吃药中完成确认：不得清确认计数，也不得绕开预算计时。
    engaged = brain.update(world, 1.2)
    if handler.state != GuardState.ENGAGING_KILL or handler.locked_key != "guard_shield":
        raise AssertionError(f"吃药帧仍应完成确认并保持锁定: {handler.state_dict()}")
    if engaged.guard is None or engaged.guard.keys or engaged.combat is not None:
        raise AssertionError(f"吃药帧应暂缓守卫/战斗发键: {engaged}")
    if engaged.safety_request is None or engaged.safety_request.keys != ("hp_key",):
        raise AssertionError(f"吃药帧药键请求丢失: {engaged.safety_request}")
    budget_until = handler._budget_until  # noqa: SLF001
    engaged_at = handler._engaged_at  # noqa: SLF001
    if abs(budget_until - 2.2) > 1e-6:
        raise AssertionError(f"超时预算起点/时长错误: {budget_until}")
    later = brain.update(world, 1.8)
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"持续吃药期间不得重置守卫状态: {handler.state_dict()}")
    if abs(handler._budget_until - budget_until) > 1e-9 or abs(handler._engaged_at - engaged_at) > 1e-9:
        raise AssertionError("吃药不得重置 max_engage_sec 超时预算")
    if later.guard is None or abs(later.guard.remaining_sec - 0.4) > 1e-6:
        raise AssertionError(f"吃药期间剩余预算应继续递减到 0.4s: {later.guard}")
    if later.guard.keys or later.combat is not None:
        raise AssertionError(f"吃药期间仍不得发守卫/战斗键: {later}")
    safety.mode = "ok"
    timed_out = brain.update(world, 2.3)
    if handler.state != GuardState.EVADING or timed_out.guard is None or not timed_out.guard.timed_out:
        raise AssertionError(f"吃药后仍应按原预算 2.2s 触发超时降级: {timed_out}")
    return "普通吃药仅暂缓当帧发键：确认计数/锁定/预算保持，1.0s 预算到点仍按原时限降级"


# ---------------------------------------------------------------------------
# 战斗 / Brain / 感知 / 运行时接线
# ---------------------------------------------------------------------------


def _target_dict(
    track_id: int,
    dx: float,
    *,
    name: str = "谢尔德",
    is_guard: bool = True,
    guard_key: str = "guard_shield",
    attackable: bool = True,
) -> dict:
    return {
        "track_id": track_id,
        "cls": 30 if is_guard else 0,
        "name": name,
        "score": 0.95,
        "bbox": (600.0 + dx - 20.0, 370.0, 600.0 + dx + 20.0, 430.0),
        "cx": 600.0 + dx,
        "cy": 400.0,
        "dx": dx,
        "dy": 0.0,
        "side": "front",
        "height": "level",
        "distance": abs(dx),
        "obs_ts": 0.0,
        "frame_id": 1,
        "obs_age": 0.0,
        "misses": 0,
        "is_fresh": True,
        "extrapolated": False,
        "state": "live",
        "bridged": False,
        "attackable": attackable,
        "gate_reason": "" if attackable else "frame_unusable",
        "player_source": "cv",
        "facing": "right",
        "is_guard": is_guard,
        "guard_key": guard_key if is_guard else "",
        "guard_priority": 100 if is_guard else 0,
    }


def _combat_for_guard(teleport_enabled: bool) -> Combat:
    spec = SkillSpec.from_dict(
        {
            "name": "normal",
            "key": "ctrl",
            "mode": "single_only",
            "reach_x_px": 120.0,
            "behind_x_px": 20.0,
            "reach_y_up_px": 80.0,
            "reach_y_down_px": 60.0,
            "cast_lock_ms": 200.0,
            "cooldown_ms": 0.0,
            "priority": 10,
            "aoe_min_targets": 1,
        }
    )
    combat = Combat(skills=SkillBook([spec]), params=load_combat_params())
    combat.set_platform_bounds(lambda _plat: (0.0, 2000.0))
    if teleport_enabled:
        combat.set_teleport_config(
            {
                "enabled": True,
                "key": "m",
                "horizontal_dist_px": 130.0,
                "min_confirm_dist_px": 40.0,
                "press_sec": 0.05,
                "confirm_sec": 0.2,
                "cooldown_sec": 0.4,
                "walk_edge_margin_px": 20.0,
                "job_supports_teleport": True,
            }
        )
        combat.set_teleport_available(True)
    else:
        combat.set_teleport_config(
            {
                "enabled": True,
                "key": "m",
                "horizontal_dist_px": 130.0,
                "min_confirm_dist_px": 40.0,
                "press_sec": 0.05,
                "confirm_sec": 0.2,
                "cooldown_sec": 0.4,
                "walk_edge_margin_px": 20.0,
                "job_supports_teleport": False,
            }
        )
        combat.set_teleport_available(False)
    return combat


def combat_guard_focus_and_mobility() -> str:
    world = WorldState(
        wx=1000.0,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=1000.0,
        plat_id=1,
        rope_id=None,
        monsters=[
            _target_dict(1, 200.0, guard_key="guard_shield"),
            _target_dict(2, 20.0, name="普通怪", is_guard=False),
        ],
    )
    focus = {
        "guard_key": "guard_shield",
        "track_id": 1,
        "prefer_skill_mode": "single_only",
    }
    with_teleport = _combat_for_guard(True)
    with_teleport.set_guard_focus(focus)
    tp_decision = with_teleport.update(world, 3.0)
    if not tp_decision.active or tp_decision.target_track_id != 1:
        raise AssertionError(f"守卫焦点应优先锁守卫目标而不是近处普通怪: {tp_decision}")
    if not str(tp_decision.reason).startswith("combat:teleport"):
        raise AssertionError(f"有瞬移职业应复用现有瞬移门限追击守卫: {tp_decision}")
    without_teleport = _combat_for_guard(False)
    without_teleport.set_guard_focus(focus)
    walk_decision = without_teleport.update(world, 3.0)
    if not walk_decision.active or walk_decision.reason != "chase":
        raise AssertionError(f"无瞬移职业应纯走跳追击守卫: {walk_decision}")
    if walk_decision.request is None or walk_decision.request.keys != ("right",):
        raise AssertionError(f"无瞬移追击方向键错误: {walk_decision.request}")
    # 清除焦点后恢复常规打怪，近处普通怪重新成为目标。
    without_teleport.set_guard_focus(None)
    normal = without_teleport.update(world, 3.1)
    if not normal.active or normal.target_track_id != 2:
        raise AssertionError(f"守卫结束清除焦点后应恢复正常索敌: {normal}")
    return "Combat 守卫焦点优先锁守卫/过滤普通怪；有瞬移按门限追击，无瞬移走位追击，结束后恢复"


def brain_priority_and_safety_yield() -> str:
    class _SafetyStub:
        def __init__(self) -> None:
            self.mode = "ok"

        def set_attack_busy(self, busy: bool) -> None:
            del busy

        def update(self, world, now, dt=0.0):
            del world, now, dt
            if self.mode == "stop":
                return True, KeyRequest((), SAFETY, 0.2), "dead"
            if self.mode == "potion":
                return False, KeyRequest(("hp_key",), SAFETY, 0.2), "potion:hp"
            return False, None, "ok"

        def reset(self) -> None:
            self.mode = "ok"

    combat = _combat_for_guard(False)
    safety = _SafetyStub()
    handler = GuardHandler(profile=_profile(confirm_frames=1))
    brain = Brain(
        combat=combat,
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": False,
                "combat_enabled": True,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
        guard=handler,
    )
    world = WorldState(
        wx=1000.0,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=1000.0,
        plat_id=1,
        rope_id=None,
        monsters=[_target_dict(1, 60.0)],
    )
    guard_decision = brain.update(world, 1.0)
    if guard_decision.owner != "Guard" or not guard_decision.is_guard:
        raise AssertionError(f"Guard 应高于常规 Combat: {guard_decision}")
    safety.mode = "potion"
    potion = brain.update(world, 1.1)
    if potion.safety_request is None or potion.safety_request.keys != ("hp_key",):
        raise AssertionError(f"低血吃药时药键请求必须保留: {potion}")
    if potion.request is not None and potion.request.keys:
        raise AssertionError(f"吃药当帧守卫/战斗不应继续发按键: {potion.request}")
    if potion.combat is not None:
        raise AssertionError(f"吃药暂缓帧不应再驱动 Combat 出招: {potion.combat}")
    if potion.guard is None or potion.guard.keys or potion.guard.need_reposition:
        raise AssertionError(f"吃药暂缓帧守卫不得发移动/换平台请求: {potion.guard}")
    if handler.state != GuardState.ENGAGING_KILL or handler.locked_key != "guard_shield":
        raise AssertionError(f"普通吃药不得清空守卫锁定/状态: {handler.state_dict()}")
    safety.mode = "stop"
    stopped = brain.update(world, 1.2)
    if stopped.owner != "Safety":
        raise AssertionError(f"Safety 必须高于 Guard: {stopped}")
    if handler.state != GuardState.IDLE or handler.locked_key:
        raise AssertionError(f"Safety 真正掌权才应复位守卫: {handler.state_dict()}")
    safety.mode = "ok"
    re_enter = brain.update(world, 1.3)
    if re_enter.owner != "Guard":
        raise AssertionError(f"安全解除后守卫应重新确认并接管: {re_enter}")
    return "Brain 优先级 Safety > Guard > Combat；普通吃药仅暂缓发键且保留守卫锁，Safety 掌权才复位"


def perception_and_fusion_metadata() -> str:
    from contracts import ObservationPacket, VisionView
    from perception.guard_recognition import GuardRecognizer
    from world.monster_fusion import MonsterFusion

    profile = _profile()
    recognizer = GuardRecognizer(profile=profile)
    item = {"cls": 30, "name": "谢尔德", "score": 0.9}
    tagged = recognizer.tag_item(item)
    if not tagged.get("is_guard") or tagged.get("guard_key") != "guard_shield":
        raise AssertionError(f"YOLO 独立类别应标记守卫元数据: {tagged}")
    if recognizer.template_matches(None, ts=0.0, frame_id=1, now=0.0):
        raise AssertionError("无模板/无画面时模板钩子必须静默返回空")
    got_hook_call = []

    def _hook(frame, hook_profile, now):
        got_hook_call.append((frame, len(hook_profile["guards"]), now))
        return [
            {
                "cls": -1,
                "name": "谢尔德",
                "score": 0.8,
                "bbox": (1.0, 2.0, 10.0, 20.0),
                "cx": 5.5,
                "cy": 11.0,
                "obs_ts": 1.0,
                "frame_id": 1,
                "state": "live",
                "is_guard": True,
                "guard_key": "guard_shield",
            }
        ]

    hooked = GuardRecognizer(profile=profile, template_matcher=_hook)
    hook_matches = hooked.template_matches(object(), ts=1.0, frame_id=1, now=1.0)
    if len(hook_matches) != 1 or hook_matches[0]["guard_key"] != "guard_shield":
        raise AssertionError(f"可插拔模板钩子结果未透传: {hook_matches}")
    if got_hook_call != [(got_hook_call[0][0], 2, 1.0)]:
        raise AssertionError(f"模板钩子参数错误: {got_hook_call}")

    packet = ObservationPacket(ts=1.0, raw_wx=None, raw_wy=None)
    packet.vision = VisionView(
        frame_id=1,
        batch_ts=0.98,
        batch_frame_id=1,
        usable_for_attack=True,
    )
    packet.yolo_player = {
        "cls": 15,
        "facing": "right",
        "feet": (600.0, 400.0),
        "bbox": (580.0, 340.0, 620.0, 400.0),
        "score": 0.9,
        "obs_ts": 0.98,
        "frame_id": 1,
        "bridged": False,
        "state": "live",
    }
    packet.monsters = [
        {
            "cls": 30,
            "name": "谢尔德",
            "score": 0.91,
            "bbox": (680.0, 330.0, 720.0, 390.0),
            "cx": 700.0,
            "cy": 360.0,
            "w": 40.0,
            "h": 60.0,
            "obs_ts": 0.98,
            "frame_id": 1,
            "bridged": False,
            "state": "live",
            "is_guard": True,
            "guard_key": "guard_shield",
            "guard_priority": 100,
        },
        {
            "cls": 0,
            "name": "普通怪",
            "score": 0.9,
            "bbox": (560.0, 330.0, 600.0, 390.0),
            "cx": 580.0,
            "cy": 360.0,
            "w": 40.0,
            "h": 60.0,
            "obs_ts": 0.98,
            "frame_id": 1,
            "bridged": False,
            "state": "live",
        },
    ]
    from world.monster_tracker import MonsterTracker

    tracked = MonsterTracker().update(packet)
    world = MonsterFusion().resolve(
        WorldState(
            wx=1000.0,
            wy=500.0,
            vx=0.0,
            vy=0.0,
            eff_x=1000.0,
            plat_id=3,
            rope_id=None,
        ),
        packet,
        tracked,
    )
    if len(world.active_guards) != 1:
        raise AssertionError(f"融合层应输出 active_guards 快照: {world.active_guards}")
    snapshot = world.active_guards[0]
    if snapshot["guard_key"] != "guard_shield" or snapshot["score"] != 0.91:
        raise AssertionError(f"守卫快照元数据错误: {snapshot}")
    if abs(snapshot["world_x"] - 1100.0) > 1e-6 or abs(snapshot["world_y"] - 460.0) > 1e-6:
        raise AssertionError(f"守卫快照世界坐标错误: {snapshot}")
    if abs(snapshot["dx"] - 100.0) > 1e-6 or abs(snapshot["dy"] - 40.0) > 1e-6:
        raise AssertionError(f"守卫快照屏幕相对坐标错误: {snapshot}")
    guard_targets = [item for item in world.monsters if item.get("is_guard")]
    if len(guard_targets) != 1 or not guard_targets[0].get("guard_key"):
        raise AssertionError("MonsterTarget 应保留 is_guard/guard_key/guard_priority 元数据")
    return "YOLO 独立类/关键词匹配、空模板静默降级、融合层 active_guards 坐标与置信度快照正确"


def template_guard_hold_and_mot_semantics() -> str:
    from contracts import ObservationPacket, VisionView
    from perception.guard_recognition import GuardRecognizer
    from world.monster_fusion import MonsterFusion
    from world.monster_tracker import MonsterTracker

    profile = _profile(confirm_frames=3, clear_grace_sec=0.5, template_scan_hz=2.0)
    scan_calls: list[float] = []

    def _template_hook(frame, hook_profile, now):
        del frame, hook_profile
        scan_calls.append(float(now))
        return [
            {
                "cls": -1,
                "name": "谢尔德",
                "score": 0.82,
                "bbox": (680.0, 330.0, 720.0, 390.0),
                "cx": 700.0,
                "cy": 360.0,
                "w": 40.0,
                "h": 60.0,
                "obs_ts": float(now),
                "frame_id": int(now * 100.0) + 1,
                "bridged": False,
                "state": "live",
                "is_guard": True,
                "guard_key": "guard_shield",
                "guard_priority": 100,
                "source": "guard_template",
            }
        ]

    recognizer = GuardRecognizer(profile=profile, template_matcher=_template_hook)
    handler = GuardHandler(profile=profile)
    held_flags: list[bool] = []
    for index in range(25):  # 2Hz 扫描间隔 0.5s 内连续 25 帧（60Hz 级别）
        moment = index * 0.02
        matches = recognizer.template_matches(
            object(), ts=moment, frame_id=index + 1, now=moment
        )
        if not matches:
            raise AssertionError(f"模板扫描空窗应保持上一帧守卫: frame={index}")
        held_flags.append(bool(matches[0].get("template_held")))
        handler.update(_world(matches), moment)
    if len(scan_calls) != 1:
        raise AssertionError(f"0.5s 内只应执行一次模板扫描: {scan_calls}")
    if held_flags[0] or not all(held_flags[1:]):
        raise AssertionError(f"帧间保持标记错误: {held_flags[:5]}")
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"模板守卫保持后应能完成 confirm_frames 确认: {handler.state}")
    fresh = recognizer.template_matches(object(), ts=0.5, frame_id=99, now=0.5)
    if len(scan_calls) != 2 or not fresh or fresh[0].get("template_held"):
        raise AssertionError(f"到达扫描周期应重新执行模板扫描: {scan_calls} {fresh}")
    # 离线回放时间基回退不得沿用旧扫描计时卡死节流。
    rewind = recognizer.template_matches(object(), ts=0.1, frame_id=100, now=0.1)
    if len(scan_calls) != 3 or not rewind or rewind[0].get("template_held"):
        raise AssertionError(f"时间基回退应重置节流并重新扫描: {scan_calls}")

    # ---- MonsterTracker same 批次语义 -----------------------------------
    def _packet(ts: float, frame_id: int, batch_frame_id: int, batch_ts: float, items):
        packet = ObservationPacket(ts=ts, raw_wx=None, raw_wy=None)
        packet.vision = VisionView(
            frame_id=frame_id,
            batch_ts=batch_ts,
            batch_frame_id=batch_frame_id,
            usable_for_attack=True,
        )
        packet.yolo_player = {
            "facing": "right",
            "feet": (500.0, 400.0),
            "obs_ts": batch_ts,
            "frame_id": batch_frame_id,
            "state": "live",
            "bridged": False,
        }
        packet.monsters = list(items)
        return packet

    def _mob(obs_ts: float, frame_id: int) -> dict:
        return {
            "cls": 0,
            "name": "普通怪",
            "score": 0.9,
            "bbox": (480.0, 330.0, 520.0, 390.0),
            "cx": 500.0,
            "cy": 360.0,
            "w": 40.0,
            "h": 60.0,
            "obs_ts": obs_ts,
            "frame_id": frame_id,
            "bridged": False,
            "state": "live",
        }

    def _tpl(obs_ts: float, frame_id: int, held: bool = False) -> dict:
        return {
            "cls": -1,
            "name": "谢尔德",
            "score": 0.82,
            "bbox": (680.0, 330.0, 720.0, 390.0),
            "cx": 700.0,
            "cy": 360.0,
            "w": 40.0,
            "h": 60.0,
            "obs_ts": obs_ts,
            "frame_id": frame_id,
            "bridged": False,
            "state": "live",
            "is_guard": True,
            "guard_key": "guard_shield",
            "guard_priority": 100,
            "source": "guard_template",
            "template_held": held,
        }

    tracker = MonsterTracker()
    tracks = tracker.update(
        _packet(1.0, 10, 10, 1.0, [_mob(1.0, 10)])
    )
    normal_before = next(t for t in tracks if not t.get("is_guard"))
    if normal_before["hits"] != 1 or abs(normal_before["obs_ts"] - 1.0) > 1e-9:
        raise AssertionError(f"普通怪初始轨迹错误: {normal_before}")
    # same 批次复用帧首次出现纯模板守卫：必须建轨，同时不刷新普通怪命中。
    tracks = tracker.update(
        _packet(1.05, 15, 10, 1.0, [_mob(1.0, 10), _tpl(1.05, 15, held=False)])
    )
    normal = next(t for t in tracks if not t.get("is_guard"))
    guard = next((t for t in tracks if t.get("is_guard")), None)
    if guard is None or tracker.created != 2:
        raise AssertionError(f"same 批次复用帧应给模板守卫建轨: {tracks}")
    if (
        normal["hits"] != 1
        or abs(normal["obs_ts"] - 1.0) > 1e-9
        or normal["misses"] != 0
    ):
        raise AssertionError(f"same 批次不得刷新普通 YOLO 怪统计: {normal}")
    if (
        guard["guard_key"] != "guard_shield"
        or guard["hits"] != 1
        or abs(guard["obs_ts"] - 1.05) > 1e-9
    ):
        raise AssertionError(f"模板守卫新轨元数据错误: {guard}")
    # 帧间保持副本：几何可同步，但不得把模板守卫 hits/obs_ts 刷成每帧命中。
    tracks = tracker.update(
        _packet(1.10, 20, 10, 1.0, [_mob(1.0, 10), _tpl(1.05, 15, held=True)])
    )
    normal = next(t for t in tracks if not t.get("is_guard"))
    guard = next(t for t in tracks if t.get("is_guard"))
    if normal["hits"] != 1 or abs(normal["obs_ts"] - 1.0) > 1e-9:
        raise AssertionError(f"same 保持帧不得刷新普通怪: {normal}")
    if guard["hits"] != 1 or abs(guard["obs_ts"] - 1.05) > 1e-9:
        raise AssertionError(f"模板保持帧不得刷新模板守卫命中统计: {guard}")
    fused = MonsterFusion().resolve(
        WorldState(
            wx=1000.0,
            wy=500.0,
            vx=0.0,
            vy=0.0,
            eff_x=1000.0,
            plat_id=3,
            rope_id=None,
        ),
        _packet(1.10, 20, 10, 1.0, [_mob(1.0, 10), _tpl(1.05, 15, held=True)]),
        tracks,
    )
    if len(fused.active_guards) != 1 or fused.active_guards[0]["guard_key"] != "guard_shield":
        raise AssertionError(f"模板守卫应安全透传到融合层 active_guards: {fused.active_guards}")
    # 新 YOLO 批次中的帧间保持项：普通怪正常刷新，模板守卫仍只同步几何。
    tracks = tracker.update(
        _packet(1.15, 21, 11, 1.15, [_mob(1.15, 11), _tpl(1.05, 15, held=True)])
    )
    normal = next(t for t in tracks if not t.get("is_guard"))
    guard = next(t for t in tracks if t.get("is_guard"))
    if normal["hits"] != 2 or abs(normal["obs_ts"] - 1.15) > 1e-9:
        raise AssertionError(f"新批次普通怪应正常刷新: {normal}")
    if guard["hits"] != 1 or abs(guard["obs_ts"] - 1.05) > 1e-9:
        raise AssertionError(f"新批次中的模板保持项不应刷新守卫 hits/obs_ts: {guard}")
    tracks = tracker.update(
        _packet(1.60, 26, 12, 1.60, [_mob(1.60, 26), _tpl(1.60, 26, held=False)])
    )
    guard = next(t for t in tracks if t.get("is_guard"))
    if guard["hits"] != 2 or abs(guard["obs_ts"] - 1.60) > 1e-9:
        raise AssertionError(f"模板真实新扫描应刷新守卫轨迹: {guard}")
    return "模板 2Hz 帧间保持支撑 3 帧确认；same 批次可建模板轨且普通 YOLO 统计不被误刷"


def template_reload_auto_matcher() -> str:
    import os
    import tempfile

    import cv2
    import numpy as np

    from perception.guard_recognition import GuardRecognizer, GuardTemplateMatcher

    rule = dict(
        _profile()["guards"][0],
        template_paths=["assets/templates/guard/__missing__.png"],
    )
    recognizer = GuardRecognizer(profile=_profile(enabled=False, guards=[rule]))
    if recognizer._template_matcher is not None:  # noqa: SLF001
        raise AssertionError("关闭状态下初始化不应自动创建模板匹配器")
    recognizer.reload(profile=_profile(enabled=True, guards=[rule]))
    if not isinstance(recognizer._template_matcher, GuardTemplateMatcher):  # noqa: SLF001
        raise AssertionError("关→开热重载且存在 template_paths 时应自动实例化 GuardTemplateMatcher")
    if recognizer.state()["template_available"]:
        raise AssertionError("模板文件不存在时 template_available 应为 false")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "guard.png")
        tile = np.zeros((8, 8), dtype=np.uint8)
        tile[2:6, 2:6] = 255
        if not cv2.imwrite(path, tile):
            raise AssertionError("测试模板图写入失败")
        recognizer.reload(
            profile=_profile(
                enabled=True,
                guards=[dict(rule, template_paths=[path])],
            )
        )
        if not recognizer.state()["template_available"]:
            raise AssertionError("热重载后应加载到非空模板")
        recognizer.reload(
            profile=_profile(
                enabled=True,
                guards=[dict(rule, template_paths=[])],
            )
        )
        if recognizer.state()["template_available"]:
            raise AssertionError("移除 template_paths 后应置为惰性空模板")
        recognizer.reload(
            profile=_profile(enabled=False, guards=[dict(rule, template_paths=[path])])
        )
        if recognizer.enabled or recognizer.state()["template_available"]:
            raise AssertionError("关闭后模板匹配器应保持惰性不可用")
    return "关→开热重载自动补建 GuardTemplateMatcher；关闭/移除模板后保持惰性"


class _BareTransport:
    def __init__(self) -> None:
        self.pressed: frozenset[str] = frozenset()
        self.key_history: list[frozenset[str]] = []
        self.mouse_events: list[tuple] = []

    def keyboard(self, keys) -> None:
        self.pressed = frozenset(keys)
        self.key_history.append(self.pressed)

    def mouse_move(self, dx: int, dy: int) -> None:
        self.mouse_events.append(("move", int(dx), int(dy)))

    def mouse_move_abs(self, x: int, y: int) -> None:
        self.mouse_events.append(("abs", int(x), int(y)))

    def mouse_down(self, button: str = "left") -> None:
        self.mouse_events.append(("down", str(button)))

    def mouse_up(self, button: str = "left") -> None:
        self.mouse_events.append(("up", str(button)))

    def click(self, button: str = "left", count: int = 1) -> None:
        self.mouse_events.append(("click", str(button), int(count)))

    def key_up_all(self) -> None:
        self.pressed = frozenset()
        self.key_history.append(self.pressed)

    def close(self) -> None:
        self.key_up_all()


class _BareNav:
    def __init__(self) -> None:
        self.state = "IDLE"
        self.plan = None
        self._params = {"key_ttl_sec": 0.2}
        self.updates = 0

    def set_plan(self, plan) -> None:
        self.plan = plan

    def update(self, world, dt: float, now=None):
        del world, dt, now
        self.updates += 1
        from motion.navigator import NavResult

        return NavResult("WALK", (), 0, 0, reason="test_nav")

    def reset_transient_state_on_resume(self, now: float) -> None:
        del now
        self.plan = None


def _guard_search_planner_stub(
    surface_y: float, *, x_min: float = 900.0, x_max: float = 1400.0
):
    """守卫搜寻前置校验用的最小 planner 桩：含一个可通过 y_gate 的主平台。"""
    from types import SimpleNamespace

    class _Platform:
        plat_id = 1
        is_main = True

        def __init__(self) -> None:
            self.x_min = float(x_min)
            self.x_max = float(x_max)

        def surface_y_at(self, x: float) -> float:
            del x
            return float(surface_y)

    platform = _Platform()

    class _Planner:
        _y_gate = 50.0
        _goal_tol = 24.0

        def __init__(self) -> None:
            self.compiled = SimpleNamespace(
                main_platforms=lambda: (platform,),
                platform=lambda plat_id: platform if int(plat_id) == 1 else None,
            )

        def component_of(self, plat_id):
            del plat_id
            return 1

    return _Planner()


def _light_guard_runtime(profile: dict, *, topology=None, planner=None):
    """构造最小 BotRuntime（仅挂守卫/绳梯/主动消除需要的只读依赖），不启动线程。"""
    from types import SimpleNamespace

    from input.arbiter import CommandArbiter
    from input.input_service import InputService
    from runtime import BotRuntime

    handler = GuardHandler(profile=profile)
    transport = _BareTransport()
    service = InputService(transport, press_delay=(0.0, 0.0))
    arbiter = CommandArbiter(service)
    nav = _BareNav()
    rt = object.__new__(BotRuntime)
    rt._engine = SimpleNamespace(topology=lambda _map_id: topology, map_id=1)
    rt._engine_map_id = 1
    rt._guard_handler = handler
    rt._guard_rope_warned_map = None
    rt._guard_safe_rope_id = None
    rt._guard_rope_target_y = None
    rt._guard_route_active = False
    rt._guard_route_kind = ""
    rt._guard_escape_retry_until = 0.0
    rt._guard_chase_replan_until = 0.0
    rt._guard_rope_evading = False
    rt._guard_rope_hold = False
    rt._knockback_hold = False
    rt._knockback = None
    rt._active_clear = None
    rt._active_clear_last_started_at = float("-inf")
    rt._active_clear_last_result = ""
    rt._active_clear_phase = "IDLE"
    rt._log_state = {}
    rt.command_log = []
    rt.guard_error = ""
    rt._paused = False
    rt._key_test = None
    rt._calibration = None
    rt._soft_lease_active = False
    rt.last_pause_reason = ""
    rt.last_error = ""
    rt.alarms = []
    rt._navigator = nav
    rt._arbiter = arbiter
    rt._planner = planner
    rt._planner_for = lambda _map_id: planner
    rt._clock = lambda: 0.0
    rt._record = lambda *_args, **_kwargs: None
    rt._navigator_ttl = lambda: 0.2
    rt._nav_update_accepts_now = lambda: True
    return rt, handler, transport, arbiter


def guard_profile_rope_and_active_clear_validation() -> str:
    from guard_profile import normalize_guard_profile

    defaults = normalize_guard_profile({})
    if defaults["rope_evade"] != {
        "enabled": False,
        "rope_mode": "auto",
        "rope_id": None,
        "y_pct": 75.0,
        "hold_sec": 0.5,
    }:
        raise AssertionError(f"rope_evade 默认值错误: {defaults['rope_evade']}")
    expected_active_clear = {
        "enabled": False,
        "attack_key": "a",
        "inventory_key": "i",
        "press_sec": 0.08,
        "gap_sec": 0.25,
        "cooldown_sec": 15.0,
        "active_clear_retry_cooldown_sec": 15.0,
        "active_clear_key_reset_absent_sec": 600.0,
        "workflow": {
            "enabled": False,
            "targets_by_map": {},
            "inventory_anchor_template": "",
            "tab_template": "",
            "item_template": "",
            "quantity_popup_template": "",
            "box_template": "",
            "template_threshold": 0.75,
            "drop_mode": "drag",
            "drop_norm_x": 0.5,
            "drop_norm_y": 0.5,
            "drop_offset": [],
            "drop_count": 1,
            "confirm_key": "enter",
            "nav_timeout_sec": 10.0,
            "ui_step_timeout_sec": 2.5,
            "wait_box_timeout_sec": 3.0,
            "break_timeout_sec": 4.0,
            "max_retries": 2,
            "post_clear_strategy": "",
        },
    }
    if defaults["active_clear"] != expected_active_clear:
        raise AssertionError(f"active_clear 默认值错误: {defaults['active_clear']}")
    custom = normalize_guard_profile(
        {
            "enabled": True,
            "rope_evade": {
                "enabled": True,
                "rope_mode": "manual",
                "rope_id": 3,
                "y_pct": 60.0,
                "hold_sec": 1.2,
            },
            "active_clear": {
                "enabled": True,
                "attack_key": "A",
                "inventory_key": "I",
                "press_sec": 0.1,
                "gap_sec": 0.2,
                "cooldown_sec": 5.0,
            },
        }
    )
    if custom["rope_evade"]["rope_id"] != 3 or custom["rope_evade"]["y_pct"] != 60.0:
        raise AssertionError(f"合法 rope_evade 解析错误: {custom['rope_evade']}")
    if custom["active_clear"]["attack_key"] != "a" or custom["active_clear"]["inventory_key"] != "i":
        raise AssertionError(f"active_clear 键名归一化错误: {custom['active_clear']}")
    invalid_cases = (
        {"rope_evade": {"rope_mode": "bad"}},
        {"rope_evade": {"rope_mode": "manual", "rope_id": None}},
        {"rope_evade": {"rope_mode": "manual", "rope_id": -1}},
        {"rope_evade": {"y_pct": 4.9}},
        {"rope_evade": {"y_pct": 95.1}},
        {"rope_evade": {"hold_sec": -0.1}},
        {"active_clear": {"attack_key": "not_a_key"}},
        {"active_clear": {"inventory_key": "??"}},
        {"active_clear": {"press_sec": 0.0}},
        {"active_clear": {"gap_sec": -0.1}},
        {"active_clear": {"cooldown_sec": -1.0}},
        {"active_clear": {"enabled": True, "attack_key": ""}},
        {"active_clear": {"enabled": True, "inventory_key": ""}},
    )
    for raw in invalid_cases:
        try:
            normalize_guard_profile(raw)
        except ValueError:
            continue
        raise AssertionError(f"非法配置应被拒绝: {raw}")
    real = load_guard_profile()
    if real["rope_evade"]["enabled"] is not False or real["active_clear"]["enabled"] is not False:
        raise AssertionError("真实 guard_profile.json 新子对象应默认关闭")
    return "rope_evade/active_clear 默认值、合法归一化与非法枚举/范围/键名校验通过"


def safe_rope_evade_route_hold_and_reset() -> str:
    from dataclasses import replace
    from types import SimpleNamespace

    from world.platform import PlatformMap, Rope

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        rope_evade={
            "enabled": True,
            "rope_mode": "auto",
            "rope_id": None,
            "y_pct": 75.0,
            "hold_sec": 0.5,
        },
    )
    guard = SimpleNamespace(
        guard_key="guard_shield",
        display_name="谢尔德",
        target={"world_x": 920.0, "safe_dist_px": 200.0},
    )
    world = WorldState(
        wx=1000.0,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=1000.0,
        plat_id=1,
        rope_id=None,
    )
    # 无绳梯：返回 None 且按地图仅 WARN 一次；保留降级路径。
    rt_none, _h_none, _t_none, _a_none = _light_guard_runtime(
        profile, topology=PlatformMap(1, [], [])
    )
    if rt_none._resolve_safe_rope(world, guard) is not None:
        raise AssertionError("无绳梯地图应返回 None 降级")
    if rt_none._guard_rope_warned_map != "1":
        raise AssertionError("无绳梯降级应记录当前地图 WARN 标记")
    rt_none._resolve_safe_rope(world, guard)
    if rt_none._guard_rope_warned_map != "1":
        raise AssertionError("同一地图无绳梯 WARN 标记应保持幂等")

    ropes = [
        Rope(1, 900.0, 100.0, 500.0, False),
        Rope(2, 1500.0, 100.0, 500.0, False),
        Rope(3, 950.0, 100.0, 130.0, False),  # 过短
    ]
    topology = PlatformMap(1, [], ropes)
    rt, handler, transport, arbiter = _light_guard_runtime(profile, topology=topology)
    chosen = rt._resolve_safe_rope(world, guard)
    if chosen is None or int(chosen.rope_id) != 2:
        raise AssertionError(f"auto 应选远离守卫且长度足够的绳: {chosen}")
    manual_profile = _profile(
        enabled=True,
        confirm_frames=1,
        rope_evade={
            "enabled": True,
            "rope_mode": "manual",
            "rope_id": 1,
            "y_pct": 75.0,
            "hold_sec": 0.5,
        },
    )
    rt_manual, _hm, _tm, _am = _light_guard_runtime(manual_profile, topology=topology)
    chosen_manual = rt_manual._resolve_safe_rope(world, guard)
    if chosen_manual is None or int(chosen_manual.rope_id) != 1:
        raise AssertionError(f"manual 应精确返回指定 rope_id: {chosen_manual}")
    manual_missing_profile = _profile(
        enabled=True,
        confirm_frames=1,
        rope_evade={
            "enabled": True,
            "rope_mode": "manual",
            "rope_id": 99,
            "y_pct": 75.0,
            "hold_sec": 0.5,
        },
    )
    rt_missing, _hx, _tx, _ax = _light_guard_runtime(
        manual_missing_profile, topology=topology
    )
    fallback = rt_missing._resolve_safe_rope(world, guard)
    if fallback is None or int(fallback.rope_id) != 2:
        raise AssertionError(f"manual 指定绳不存在时应回退 auto: {fallback}")
    if abs(rt._rope_target_y(ropes[1], 75.0) - 400.0) > 1e-6:
        raise AssertionError(f"目标 Y 计算错误: {rt._rope_target_y(ropes[1], 75.0)}")

    # 未在绳上：planner 规划到目标绳对应点；上绳后当帧即可按 up/down 或空键保持。
    planner_calls: list[tuple[float, float]] = []

    class _Planner:
        def plan(self, _world, target):
            planner_calls.append((float(target[0]), float(target[1])))
            return SimpleNamespace(
                steps=[SimpleNamespace(action="WALK")],
            )

    rt2, handler2, transport2, arbiter2 = _light_guard_runtime(
        profile, topology=topology, planner=_Planner()
    )
    routed = rt2._tick_guard_reposition(
        None, world, guard, 1.0, 0.016, kind="rope_evade"
    )
    if not routed or not planner_calls or abs(planner_calls[0][0] - 1500.0) > 1e-6 or abs(planner_calls[0][1] - 400.0) > 1e-6:
        raise AssertionError(f"挂绳避险 planner 目标应为 (rope.x, target_y): {planner_calls}")
    if rt2._guard_route_kind != "rope_evade" or rt2._guard_safe_rope_id != 2:
        raise AssertionError("挂绳路线状态未记录")
    world_on_rope = replace(world, rope_id=2, wy=300.0, plat_id=1)
    climbed = rt2._tick_guard_reposition(
        None, world_on_rope, guard, 1.1, 0.016, kind="rope_evade"
    )
    if not climbed or transport2.pressed != frozenset({"down"}):
        raise AssertionError(f"目标Y更低时应按下 down 爬绳: {transport2.pressed} {climbed}")
    world_up = replace(world_on_rope, wy=460.0)
    rt2._tick_guard_reposition(None, world_up, guard, 1.2, 0.016, kind="rope_evade")
    if transport2.pressed != frozenset({"up"}):
        raise AssertionError(f"目标Y更高时应按 up 爬绳: {transport2.pressed}")
    world_hold = replace(world_on_rope, wy=400.0)
    held = rt2._tick_guard_reposition(
        None, world_hold, guard, 1.3, 0.016, kind="rope_evade"
    )
    if not held or not rt2._guard_rope_hold or transport2.pressed:
        raise AssertionError(f"到位后应挂绳空键保持: {rt2._guard_rope_hold} {transport2.pressed}")
    diag = rt2.guard_state()
    if (
        diag.get("safe_rope_id") != 2
        or abs(float(diag.get("safe_rope_y_pct", 0.0)) - 75.0) > 1e-6
        or not diag.get("rope_evading")
        or "active_clear_phase" not in diag
    ):
        raise AssertionError(f"guard_state 挂绳/主动消除诊断字段缺失: {diag}")
    handler2.reset_transient_state_on_resume(1.4)
    rt2._reset_guard_runtime_state(clear_plan=True)
    if (
        handler2.rope_evading
        or rt2._guard_rope_evading
        or rt2._guard_rope_hold
        or rt2._guard_safe_rope_id is not None
        or rt2._guard_route_kind
    ):
        raise AssertionError("离开/复位后挂绳状态与临时路线应全部清空")
    return "无绳梯降级 WARN 幂等、auto/manual 选绳、目标 Y、爬绳/保持/guard_state 透传与复位正确"


def active_clear_sequence_cooldown_and_interrupt() -> str:
    from types import SimpleNamespace

    from ui_tools.commands import UICommand

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={
            "enabled": True,
            "attack_key": "a",
            "inventory_key": "i",
            "press_sec": 0.08,
            "gap_sec": 0.25,
            "cooldown_sec": 15.0,
        },
    )
    rt, _handler, transport, arbiter = _light_guard_runtime(profile)
    if not rt._start_active_clear("auto", 0.0, manual=False):
        raise AssertionError("auto 主动消除应能启动")
    rt._pump_active_clear(0.0)
    if rt._active_clear_phase != "press_attack" or transport.pressed != frozenset({"a"}):
        raise AssertionError(f"第1步应普通攻击键 a: {rt._active_clear_phase} {transport.pressed}")
    rt._pump_active_clear(0.081)
    if rt._active_clear_phase != "wait_gap_1" or transport.pressed:
        raise AssertionError(f"第2步应等待间隔并松键: {rt._active_clear_phase} {transport.pressed}")
    t_open = 0.08 + 0.25 + 0.001
    rt._pump_active_clear(t_open)
    if rt._active_clear_phase != "press_inventory_open" or transport.pressed != frozenset({"i"}):
        raise AssertionError(f"第3步应按背包键 i 打开: {rt._active_clear_phase} {transport.pressed}")
    t_wait2 = 0.08 + 0.25 + 0.08 + 0.10
    rt._pump_active_clear(t_wait2)
    if rt._active_clear_phase != "wait_gap_2" or transport.pressed:
        raise AssertionError(f"第4步应等待间隔并松键: {rt._active_clear_phase} {transport.pressed}")
    t_close = 0.08 + 0.25 + 0.08 + 0.25 + 0.001
    rt._pump_active_clear(t_close)
    if rt._active_clear_phase != "press_inventory_close" or transport.pressed != frozenset({"i"}):
        raise AssertionError(f"第5步应再按背包键 i 关闭: {rt._active_clear_phase} {transport.pressed}")
    total = 3 * 0.08 + 2 * 0.25
    rt._pump_active_clear(total + 0.01)
    if rt._active_clear is not None or rt._active_clear_phase != "IDLE" or transport.pressed:
        raise AssertionError(f"序列结束应清相位并全松: {rt._active_clear_phase} {transport.pressed}")
    if rt._active_clear_last_result != "done":
        raise AssertionError(f"完成原因错误: {rt._active_clear_last_result}")
    if rt._maybe_auto_start_active_clear(5.0):
        raise AssertionError("冷却期内不得再次自动触发")
    if not rt._maybe_auto_start_active_clear(15.1):
        raise AssertionError("超过 cooldown_sec 后应允许再次自动触发")
    rt._finish_active_clear("cleanup", 15.2, release=True)

    # 手动实测：暂停/仲裁器急停中也可执行，结束后恢复暂停态。
    rt_manual, _hm, tr_m, arb_m = _light_guard_runtime(profile)
    rt_manual._paused = True
    arb_m.emergency_stop()
    rt_manual._handle_command(UICommand("test_guard_clear", {}))
    if rt_manual._active_clear is None or arb_m.paused or tr_m.pressed != frozenset({"a"}):
        raise AssertionError(f"暂停中手动实测应临时解开并发送首步: {tr_m.pressed} paused={arb_m.paused}")
    rt_manual._pump_active_clear(total + 0.01)
    if (
        rt_manual._active_clear is not None
        or not arb_m.paused
        or tr_m.pressed
        or rt_manual._active_clear_phase != "IDLE"
    ):
        raise AssertionError(f"手动实测结束应全松并恢复暂停: {tr_m.pressed} paused={arb_m.paused}")

    # Safety/Override/急停打断：必须立刻清相位并全松。
    rt_s, _hs, tr_s, arb_s = _light_guard_runtime(profile)
    rt_s._start_active_clear("auto", 0.0)
    rt_s._pump_active_clear(0.0)
    if tr_s.pressed != frozenset({"a"}):
        raise AssertionError("Safety 打断前应已按下 a")
    rt_s._finish_active_clear("safety", 0.02, release=True)
    if rt_s._active_clear is not None or tr_s.pressed or rt_s._active_clear_phase != "IDLE":
        raise AssertionError("Safety 打断后应清相位并全松键")
    rt_o, _ho, tr_o, arb_o = _light_guard_runtime(profile)
    rt_o._start_active_clear("auto", 0.0)
    rt_o._pump_active_clear(0.0)
    arb_o.acquire_override(30.0)
    rt_o._pump_active_clear(0.02)
    if rt_o._active_clear is not None or rt_o._active_clear_phase != "IDLE":
        raise AssertionError("OverrideGuard 接管后应清空主动消除相位")
    arb_o.release_override()
    arb_o.tick()
    if tr_o.pressed:
        raise AssertionError("OverrideGuard 释放后不得残留主动消除按键")
    rt_e, _he, tr_e, arb_e = _light_guard_runtime(profile)
    rt_e._start_active_clear("auto", 0.0)
    rt_e._pump_active_clear(0.0)
    rt_e._finish_active_clear("emergency", 0.02, release=False)
    arb_e.emergency_stop()
    if rt_e._active_clear is not None or tr_e.pressed or not arb_e.paused:
        raise AssertionError("急停打断应清相位并全松键")

    # 自动触发：守卫刚确认触发时启动一次自动主动消除。
    rt_auto, _ha, tr_a, _aa = _light_guard_runtime(profile)
    world = _world([_guard("guard_shield", track_id=5, dx=80.0)])
    guard_dec = rt_auto._guard_handler.update(world, 2.0)
    tick_decision = SimpleNamespace(
        guard=guard_dec,
        combat=None,
        request=None,
        safety_request=None,
        reason=f"guard:{guard_dec.state.value.lower()}:{guard_dec.reason}",
    )
    rt_auto._tick_guard(None, world, tick_decision, 2.0, 0.016)
    if (
        rt_auto._active_clear is None
        or rt_auto._active_clear.get("source") != "auto"
        or rt_auto._active_clear_phase != "press_attack"
        or tr_a.pressed != frozenset({"a"})
    ):
        raise AssertionError(
            f"守卫刚确认应自动启动主动消除: {rt_auto._active_clear} {rt_auto._active_clear_phase} {tr_a.pressed}"
        )
    rt_auto._finish_active_clear("done", 2.02, release=True)
    return "主动消除非阻塞 a→间隔→i→间隔→i、自动/冷却门禁、暂停手动实测与 Safety/Override/急停全松复位通过"


def runtime_override_resets_guard() -> str:
    from contracts import ObservationPacket, UIStateSnapshot
    from input.input_service import InputService
    from input.transport import Transport
    from brain.patrol import Patrol, Waypoint
    from motion.navigator import NavResult
    from runtime import BotRuntime

    class _Clock:
        value = 0.0

        def __call__(self) -> float:
            return self.value

    class _Transport(Transport):
        def keyboard(self, keys) -> None:
            pass

        def mouse_move(self, dx: int, dy: int) -> None:
            pass

        def click(self, button: str = "left", count: int = 1) -> None:
            pass

        def key_up_all(self) -> None:
            pass

        def close(self) -> None:
            self.key_up_all()

    class _FakeNav:
        def __init__(self) -> None:
            self.state = "IDLE"
            self.plan = None
            self.updates = 0
            self.reset_count = 0
            self._params = {"key_ttl_sec": 0.2}

        def reset(self) -> None:
            self.plan = None
            self.state = "IDLE"

        def reset_transient_state_on_resume(self, now: float) -> None:
            del now
            self.reset_count += 1
            self.plan = None
            self.state = "IDLE"

        def update(self, world, dt: float, now=None):
            del world, dt, now
            self.updates += 1
            return NavResult("IDLE", (), 0, 0)

        def result(self) -> NavResult:
            return NavResult("IDLE", (), 0, 0)

        def current_step(self):
            return None

        def set_plan(self, plan) -> None:
            self.plan = plan

    class _FakePlan:
        map_id = None

        def plan(self, world, target):
            from contracts import RoutePlan as _RP, RouteStep as _RS

            return _RP(
                [
                    _RS(
                        action="WALK",
                        src_plat_id=world.plat_id,
                        dst_plat_id=world.plat_id,
                        src_x=world.wx,
                        src_y=world.wy,
                        dst_x=float(target[0]),
                        dst_y=float(target[1]),
                    )
                ]
            )

        def plan_to_plat(self, world, plat_id, x):
            del plat_id
            return self.plan(world, (x, world.wy))

    class _Engine:
        def __init__(self, snapshot) -> None:
            self.snapshot = snapshot
            self.hooks = []
            self.map_id = None

        def add_tick_hook(self, hook) -> None:
            pass

        def latest_snapshot(self):
            return self.snapshot

    class _IdleCombat:
        last_reason = ""
        last_skill = ""
        cast_locked = False
        attack_recovery_sec = 0.0

        def is_cast_locked(self, now: float) -> bool:
            del now
            return False

        def update(self, world, now, dt=0.0):
            del world, now, dt
            from brain.combat import CombatDecision

            return CombatDecision(False, None, "combat_disabled")

        def reset(self) -> None:
            pass

        def cooldown_remaining(self, now: float):
            del now
            return {}

        def reach_box(self):
            return None

    world = WorldState(
        wx=1000.0,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=1000.0,
        plat_id=1,
        rope_id=None,
        monsters=[_guard("guard_shield", track_id=1, dx=60.0)],
    )
    snapshot = UIStateSnapshot(
        ts=0.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=world,
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=None,
        ready=True,
    )
    clock = _Clock()
    engine = _Engine(snapshot)
    service = InputService(_Transport(), press_delay=(0.0, 0.0))
    navigator = _FakeNav()
    handler = GuardHandler(profile=_profile(confirm_frames=1, enabled=True))
    brain = Brain(
        combat=_IdleCombat(),
        profile={
            "brain": {
                "safety_enabled": False,
                "event_enabled": False,
                "combat_enabled": False,
                "handover_reset_nav": True,
            }
        },
        guard=handler,
    )
    runtime = BotRuntime(
        engine,
        service,
        patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
        navigator=navigator,
        planner_factory=lambda _map_id: _FakePlan(),
        brain=brain,
        enable_combat=False,
        enable_safety=False,
        enable_override=False,
        enable_hotkey=False,
        guard_handler=handler,
        clock=clock,
    )
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    cleared_priorities: list[int] = []
    original_clear = runtime.arbiter.clear_priority

    def _spy_clear(priority: int) -> None:
        cleared_priorities.append(int(priority))
        original_clear(priority)

    runtime.arbiter.clear_priority = _spy_clear  # type: ignore[method-assign]
    try:
        runtime._paused = False
        runtime._running = True
        runtime._tick(packet)
        if handler.state != GuardState.ENGAGING_KILL:
            raise AssertionError(f"守卫激活应接管: {handler.state}")
        if COMBAT not in cleared_priorities:
            raise AssertionError(
                f"ENGAGING_KILL 切入临时路线前必须清理 COMBAT 残留: {cleared_priorities}"
            )
        diagnostic = runtime.guard_state()
        for field in ("error", "template_available", "rules_count"):
            if field not in diagnostic:
                raise AssertionError(f"guard_state 缺少诊断字段 {field}: {diagnostic}")
        if diagnostic["error"] != "" or diagnostic["rules_count"] != 2:
            raise AssertionError(f"guard_state 诊断摘要错误: {diagnostic}")
        updates_before_override = navigator.updates
        runtime.arbiter.acquire_override(1.0)
        runtime._tick(packet)
        if handler.state != GuardState.IDLE or handler.locked_key:
            raise AssertionError(f"Override 接管必须清空守卫锁与计时: {handler.state_dict()}")
        if navigator.updates != updates_before_override:
            raise AssertionError("Override 接管期间不得驱动导航")
        runtime.arbiter.release_override()
        runtime._tick(packet)
        if handler.state != GuardState.ENGAGING_KILL:
            raise AssertionError(f"Override 结束恢复后守卫应重新确认接管: {handler.state}")
        if service.get_pressed_keys():
            raise AssertionError("Override 恢复后不得残留按键")
        return "runtime Override 接管/恢复清空守卫锁残留并释放按键"
    finally:
        runtime.stop()


def active_clear_workflow_config_validation() -> str:
    from guard_profile import normalize_guard_profile

    defaults = normalize_guard_profile({})
    workflow = defaults["active_clear"]["workflow"]
    if workflow["enabled"] is not False or workflow["targets_by_map"] != {}:
        raise AssertionError(f"缺省 workflow 应安全降级关闭: {workflow}")
    if workflow["drop_mode"] != "drag" or workflow["drop_count"] != 1:
        raise AssertionError(f"workflow 默认值错误: {workflow}")
    if defaults["guards"] != []:
        raise AssertionError("缺省守卫列表应为空")

    valid = normalize_guard_profile(
        {
            "enabled": True,
            "guards": [
                {
                    "key": "g1",
                    "strategy": "kill_priority",
                    "clear_before_kill": True,
                    "post_clear_strategy": "kill_priority",
                }
            ],
            "active_clear": {
                "enabled": True,
                "workflow": {
                    "enabled": True,
                    "targets_by_map": {
                        "42": {
                            "target_plat_id": 7,
                            "target_x": 123.5,
                            "target_y": -45.0,
                            "arrive_tol_px": 18.0,
                        }
                    },
                    "inventory_anchor_template": "anchor.png",
                    "tab_template": "tab.png",
                    "item_template": "item.png",
                    "quantity_popup_template": "popup.png",
                    "box_template": "box.png",
                    "template_threshold": 0.8,
                    "drop_mode": "click",
                    "drop_norm_x": 0.75,
                    "drop_norm_y": 0.25,
                    "drop_offset": [12.0, -8.0],
                    "drop_count": 3,
                    "confirm_key": "enter",
                    "nav_timeout_sec": 4.0,
                    "ui_step_timeout_sec": 1.5,
                    "wait_box_timeout_sec": 2.0,
                    "break_timeout_sec": 3.0,
                    "max_retries": 1,
                    "post_clear_strategy": "kill_priority",
                },
            },
        }
    )
    rule = valid["guards"][0]
    if rule["clear_before_kill"] is not True or rule["post_clear_strategy"] != "kill_priority":
        raise AssertionError(f"守卫规则新字段归一化失败: {rule}")
    wf = valid["active_clear"]["workflow"]
    target = wf["targets_by_map"]["42"]
    if (
        target["target_plat_id"] != 7
        or abs(target["target_x"] - 123.5) > 1e-6
        or abs(target["target_y"] + 45.0) > 1e-6
        or abs(target["arrive_tol_px"] - 18.0) > 1e-6
    ):
        raise AssertionError(f"targets_by_map 归一化错误: {target}")
    if (
        wf["drop_mode"] != "click"
        or wf["drop_count"] != 3
        or wf["drop_offset"] != [12.0, -8.0]
        or wf["post_clear_strategy"] != "kill_priority"
        or abs(wf["template_threshold"] - 0.8) > 1e-6
    ):
        raise AssertionError(f"workflow 合法配置解析错误: {wf}")

    invalid_cases = (
        {"active_clear": {"workflow": {"drop_mode": "drop_bad"}}},
        {"active_clear": {"workflow": {"drop_count": 0}}},
        {"active_clear": {"workflow": {"drop_count": -1}}},
        {"active_clear": {"workflow": {"post_clear_strategy": "bad"}}},
        {"guards": [{"key": "g", "post_clear_strategy": "bad"}]},
        {"guards": [{"key": "g", "clear_before_kill": "yes"}]},
        {"active_clear": {"workflow": {"template_threshold": 1.01}}},
        {"active_clear": {"workflow": {"template_threshold": -0.1}}},
        {"active_clear": {"workflow": {"nav_timeout_sec": 0}}},
        {"active_clear": {"workflow": {"ui_step_timeout_sec": -1.0}}},
        {"active_clear": {"workflow": {"wait_box_timeout_sec": -0.1}}},
        {"active_clear": {"workflow": {"break_timeout_sec": 0}}},
        {"active_clear": {"workflow": {"max_retries": -1}}},
        {"active_clear": {"workflow": {"confirm_key": "not_a_key"}}},
        {"active_clear": {"workflow": {"drop_norm_x": 4096.0}}},
        {"active_clear": {"workflow": {"drop_offset": [1.0]}}},
        {
            "active_clear": {
                "workflow": {"targets_by_map": {"1": {"target_x": 0.0}}}
            }
        },
    )
    for raw in invalid_cases:
        try:
            normalize_guard_profile(raw)
        except ValueError:
            continue
        raise AssertionError(f"非法 workflow/规则配置应被拒绝: {raw}")
    return "workflow 缺省降级、targets_by_map/规则新字段归一化与非法枚举/范围/键名校验通过"


def guard_mark_active_clear_done_handover() -> str:
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    # 1) kill_priority + clear_before_kill：消除前不提前进 ENGAGING_KILL，
    #    策略取 workflow.post_clear_strategy 回退，完成后重置预算并进入击杀。
    profile_a = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=2.0,
        active_clear={
            "enabled": True,
            "workflow": {"enabled": True, "post_clear_strategy": "kill_priority"},
        },
        guards=[
            dict(
                _profile()["guards"][0],
                clear_before_kill=True,
                post_clear_strategy="",
            ),
            _profile()["guards"][1],
        ],
    )
    handler_a = GuardHandler(profile=profile_a)
    first = handler_a.update(_world([guard]), 0.0)
    if not first.active or handler_a.state != GuardState.ALERT_PAUSED:
        raise AssertionError(
            f"clear_before_kill 未完成前应保持 ALERT_PAUSED: {handler_a.state} {first}"
        )
    warm = handler_a.update(_world([guard]), 1.0)
    if handler_a.state != GuardState.ALERT_PAUSED or not warm.active:
        raise AssertionError("等待主动消除期间应保持安全暂停态")
    switched = handler_a.mark_active_clear_done("guard_shield", 1, 1.0)
    if switched is not True:
        raise AssertionError("workflow post_clear_strategy=kill_priority 应触发状态切换")
    if handler_a.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"移交后应进入 ENGAGING_KILL: {handler_a.state}")
    if (
        abs(handler_a._engaged_at - 1.0) > 1e-6
        or abs(handler_a._budget_until - 3.0) > 1e-6
        or handler_a._timed_out
        or handler_a._rope_evade_active
        or handler_a._evade_reposition_active
        or handler_a._clearing_from is not None
        or handler_a._clear_started_at != 0.0
    ):
        raise AssertionError(
            "移交后预算/瞬态未正确重置: "
            f"engaged={handler_a._engaged_at} budget={handler_a._budget_until} "
            f"timed_out={handler_a._timed_out} rope={handler_a._rope_evade_active}"
        )
    if (
        handler_a.last_decision.state != GuardState.ENGAGING_KILL
        or "active_clear_done" not in handler_a.last_decision.reason
    ):
        raise AssertionError(f"移交后决策未刷新: {handler_a.last_decision}")
    if not handler_a.is_active_clear_done("guard_shield", 1):
        raise AssertionError("移交后 identity 应登记为已消除")
    if handler_a.mark_active_clear_done("guard_shield", 999, 1.1) is not False:
        raise AssertionError("非锁定 identity 不应触发状态切换")
    handler_a.reset_transient_state_on_resume(1.2)
    if handler_a._cleared_identities or handler_a.is_active_clear_done("guard_shield", 1):
        raise AssertionError("reset_transient_state_on_resume 应清空已消除登记")

    # 2) EVADING 态 + 规则级 post_clear_strategy=kill_priority：清除挂绳避险标记并重置预算。
    profile_b = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=2.5,
        rope_evade={"enabled": True, "rope_mode": "auto", "y_pct": 75.0, "hold_sec": 0.5},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="evade",
                clear_before_kill=True,
                post_clear_strategy="kill_priority",
            ),
            _profile()["guards"][1],
        ],
    )
    handler_b = GuardHandler(profile=profile_b)
    handler_b.update(_world([guard]), 0.0)
    if handler_b.state != GuardState.EVADING:
        raise AssertionError(f"evade 规则应进入 EVADING: {handler_b.state}")
    handler_b.update(_world([guard]), 1.0)
    if handler_b.rope_evading is not True:
        raise AssertionError("EVADING 且挂绳避险启用时应标记 rope_evade_active")
    switched_b = handler_b.mark_active_clear_done("guard_shield", 1, 1.0)
    if switched_b is not True or handler_b.state != GuardState.ENGAGING_KILL:
        raise AssertionError(
            f"EVADING 移交击杀失败: switched={switched_b} state={handler_b.state}"
        )
    if (
        abs(handler_b._engaged_at - 1.0) > 1e-6
        or abs(handler_b._budget_until - 3.5) > 1e-6
        or handler_b._rope_evade_active
        or handler_b._evade_reposition_active
        or handler_b._clearing_from is not None
        or handler_b._clear_started_at != 0.0
        or handler_b._timed_out
    ):
        raise AssertionError("EVADING 移交后预算/挂绳避险瞬态未清理")
    if handler_b.last_decision.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"EVADING 移交后决策状态错误: {handler_b.last_decision}")

    # 3) 非 kill_priority 策略保持安全态并返回 False。
    profile_c = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={
            "enabled": True,
            "workflow": {"enabled": True, "post_clear_strategy": "alert_pause"},
        },
    )
    handler_c = GuardHandler(profile=profile_c)
    handler_c.update(_world([guard]), 0.0)
    before_state = handler_c.state
    if handler_c.mark_active_clear_done("guard_shield", 1, 0.5) is not False:
        raise AssertionError("其他策略不应切换状态")
    if handler_c.state != before_state:
        raise AssertionError("非 kill_priority 应保持安全状态")
    if not handler_c.is_active_clear_done("guard_shield", 1):
        raise AssertionError("非 kill_priority 仍应登记 identity 供本轮判定")
    return "clear_before_kill 暂缓攻击→mark_active_clear_done 切入 ENGAGING_KILL 并重置预算/挂绳避险，复位清空登记"


def arbiter_safety_mouse_channels() -> str:
    import time

    from input.arbiter import CommandArbiter
    from input.input_service import InputService

    transport = _BareTransport()
    service = InputService(transport, press_delay=(0.0, 0.0))
    arbiter = CommandArbiter(service)
    if not arbiter.safety_mouse_move_abs(100, 200):
        raise AssertionError("正常态 safety_mouse_move_abs 应成功")
    if not arbiter.safety_mouse_down("left"):
        raise AssertionError("正常态 safety_mouse_down 应成功")
    if not arbiter.safety_mouse_up("left"):
        raise AssertionError("正常态 safety_mouse_up 应成功")
    if (
        ("abs", 100, 200) not in transport.mouse_events
        or ("down", "left") not in transport.mouse_events
        or ("up", "left") not in transport.mouse_events
    ):
        raise AssertionError(f"鼠标通道未透传到后端: {transport.mouse_events}")

    arbiter.emergency_stop()
    if (
        arbiter.safety_mouse_move_abs(1, 2)
        or arbiter.safety_mouse_down("left")
        or arbiter.safety_mouse_up("left")
    ):
        raise AssertionError("急停暂停期间受保护鼠标通道必须拒绝执行")
    before = len(transport.mouse_events)
    if not arbiter.safety_mouse_up("left", force=True):
        raise AssertionError("急停期间 force=True 必须允许强制抬键")
    if ("up", "left") not in transport.mouse_events[before:]:
        raise AssertionError(f"force=True 未下发抬键: {transport.mouse_events[before:]}")

    arbiter.resume()
    arbiter.acquire_override(30.0, now=time.monotonic())
    if (
        arbiter.safety_mouse_move_abs(3, 4)
        or arbiter.safety_mouse_down("left")
        or arbiter.safety_mouse_up("left")
    ):
        raise AssertionError("OVERRIDE 租约期间受保护鼠标通道必须拒绝执行")
    before = len(transport.mouse_events)
    if not arbiter.safety_mouse_up("left", force=True):
        raise AssertionError("OVERRIDE 租约期间 force=True 必须允许强制抬键")
    if ("up", "left") not in transport.mouse_events[before:]:
        raise AssertionError("租约期间 force=True 未下发抬键")
    arbiter.release_override()
    return "正常透传、paused/租约拒绝、force=True 在急停/租约边界强制抬键通过"


def active_clear_workflow_state_machine() -> str:
    from types import SimpleNamespace

    class _Matcher:
        def __init__(self, present: dict[str, bool] | None = None) -> None:
            self.present = {
                "anchor.png": True,
                "tab.png": True,
                "item.png": True,
                "popup.png": True,
                "box.png": True,
            }
            if present:
                self.present.update(present)
            self.calls: list[str] = []

        def match(self, frame, template_path, *, threshold=0.75):
            path = str(template_path)
            self.calls.append(path)
            if frame is None or not self.present.get(path, False):
                return None
            return {
                "score": float(threshold) + 0.1,
                "bbox": (100.0, 60.0, 140.0, 100.0),
                "cx": 120.0,
                "cy": 80.0,
                "w": 40.0,
                "h": 40.0,
            }

    class _Planner:
        def __init__(self) -> None:
            self.plan_to_plat_calls: list[tuple] = []
            self.plan_calls: list[tuple] = []

        def plan_to_plat(self, world, plat_id, target_x):
            self.plan_to_plat_calls.append((int(plat_id), float(target_x)))
            return SimpleNamespace(steps=[SimpleNamespace(action="WALK")])

        def plan(self, world, target):
            self.plan_calls.append((float(target[0]), float(target[1])))
            return SimpleNamespace(steps=[SimpleNamespace(action="WALK")])

    workflow = {
        "enabled": True,
        "targets_by_map": {
            "1": {
                "target_plat_id": 2,
                "target_x": 500.0,
                "target_y": 300.0,
                "arrive_tol_px": 25.0,
            }
        },
        "inventory_anchor_template": "anchor.png",
        "tab_template": "tab.png",
        "item_template": "item.png",
        "quantity_popup_template": "popup.png",
        "box_template": "box.png",
        "template_threshold": 0.75,
        "drop_mode": "drag",
        "drop_norm_x": 0.8,
        "drop_norm_y": 0.2,
        "drop_offset": [],
        "drop_count": 12,
        "confirm_key": "enter",
        "nav_timeout_sec": 5.0,
        "ui_step_timeout_sec": 1.0,
        "wait_box_timeout_sec": 1.0,
        "break_timeout_sec": 2.0,
        "max_retries": 1,
        "post_clear_strategy": "kill_priority",
    }
    base_guards = _profile()["guards"]
    profile = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=2.0,
        clear_grace_sec=0.5,
        active_clear={
            "enabled": True,
            "attack_key": "a",
            "inventory_key": "i",
            "press_sec": 0.08,
            "gap_sec": 0.2,
            "cooldown_sec": 0.0,
            "workflow": dict(workflow),
        },
        guards=[
            dict(base_guards[0], clear_before_kill=True, post_clear_strategy=""),
            dict(base_guards[1]),
        ],
    )

    def _make_rig(present=None):
        planner = _Planner()
        rt, handler, transport, arbiter = _light_guard_runtime(
            profile, planner=planner
        )
        matcher = _Matcher(present)
        rt._active_clear_matcher = matcher
        rt._active_clear_last_retries = 0
        clock = [0.0]
        rt._clock = lambda: clock[0]
        guard = _guard("guard_shield", track_id=1, dx=80.0)
        handler.update(_world([guard]), 0.0)
        if handler.state != GuardState.ALERT_PAUSED:
            raise AssertionError(f"workflow 启动前守卫应等待主动消除: {handler.state}")
        if not rt._maybe_auto_start_active_clear(
            0.0, guard_key="guard_shield", track_id=1
        ):
            raise AssertionError("workflow 自动启动失败")
        world = SimpleNamespace(wx=0.0, wy=300.0, plat_id=2, rope_id=None)
        frame = SimpleNamespace(shape=(200, 320, 3))
        return rt, handler, transport, arbiter, matcher, planner, clock, world, frame

    # 完整 7 步 + drag/数量弹窗/破盒移交
    rt, handler, transport, arbiter, matcher, planner, clock, world, frame = _make_rig()
    phase_subs: set[tuple] = set()
    for index in range(800):
        t = round(clock[0] + 0.02, 4)
        clock[0] = t
        if index >= 2:
            world.wx = 500.0
        rt._pump_active_clear(t, world=world, frame=frame)
        state = rt._active_clear
        if state is None:
            break
        phase_subs.add((state.get("phase"), state.get("subphase") or ""))
        if state.get("phase") == "BREAK_BOX":
            matcher.present["box.png"] = False
    else:
        raise AssertionError(f"workflow 未在限定步数内完成: {rt._active_clear}")
    if rt._active_clear_last_result != "done" or rt._active_clear_phase != "IDLE":
        raise AssertionError(
            f"workflow 完成原因/相位错误: {rt._active_clear_last_result} {rt._active_clear_phase}"
        )
    if planner.plan_to_plat_calls != [(2, 500.0)]:
        raise AssertionError(
            f"Step1 应调用 plan_to_plat(2, 500): {planner.plan_to_plat_calls}"
        )
    if (
        ("OPEN_INVENTORY", "opening_press") not in phase_subs
        or ("SELECT_TAB_ETC", "tab_clicked") not in phase_subs
        or ("DROP_ITEM", "drag_move_item") not in phase_subs
        or ("DROP_ITEM", "drag_down") not in phase_subs
        or ("DROP_ITEM", "drag_move_drop") not in phase_subs
        or ("DROP_ITEM", "drag_up") not in phase_subs
        or ("DROP_ITEM", "popup_keys") not in phase_subs
        or ("DROP_ITEM", "close_press") not in phase_subs
        or ("WAIT_BOX", "") not in phase_subs
        or ("BREAK_BOX", "") not in phase_subs
    ):
        raise AssertionError(f"7 步子相位未完整覆盖: {sorted(phase_subs)}")
    events = transport.mouse_events
    click_indices = [
        i for i, event in enumerate(events) if event == ("click", "left", 1)
    ]
    down_indices = [
        i for i, event in enumerate(events) if event == ("down", "left")
    ]
    up_indices = [i for i, event in enumerate(events) if event == ("up", "left")]
    if not click_indices or not down_indices or not up_indices:
        raise AssertionError(f"页签点击/拖拽子相位未产生完整鼠标事件: {events}")
    down_index = down_indices[0]
    if (
        not any(i > down_index and events[i][0] == "abs" for i in range(len(events)))
        or up_indices[0] <= down_index
    ):
        raise AssertionError(f"拖拽子相位顺序错误: {events}")
    history = transport.key_history
    for expected_key in ("i", "1", "2", "enter", "a"):
        if frozenset({expected_key}) not in history:
            raise AssertionError(
                f"缺少按键事件 {expected_key!r}: {history}"
            )
    if transport.pressed or arbiter.desired_keys:
        raise AssertionError(
            f"流程结束后不得残留按键: {transport.pressed} {arbiter.desired_keys}"
        )
    if (
        handler.state != GuardState.ENGAGING_KILL
        or not handler.is_active_clear_done("guard_shield", 1)
    ):
        raise AssertionError(
            f"HANDOVER_KILL 后应移交 ENGAGING_KILL: {handler.state}"
        )
    diag = rt.guard_state()
    if "active_clear_retries" not in diag or diag["active_clear_retries"] != 0:
        raise AssertionError(f"guard_state 应暴露 active_clear_retries: {diag}")

    # 拖拽中途被 OVERRIDE 租约打断：强制抬起鼠标左键并安全结束
    rt_o, _ho, tr_o, arb_o, _mo, _po, clk_o, world_o, frame_o = _make_rig()
    for index in range(400):
        t = round(clk_o[0] + 0.02, 4)
        clk_o[0] = t
        if index >= 2:
            world_o.wx = 500.0
        rt_o._pump_active_clear(t, world=world_o, frame=frame_o)
        state = rt_o._active_clear
        if state is None:
            break
        if state.get("subphase") == "drag_move_drop" and state.get("mouse_held"):
            break
    else:
        raise AssertionError("未能在拖拽子相位触发 OVERRIDE 中断")
    if not rt_o._active_clear.get("mouse_held"):
        raise AssertionError("拖拽中断前应处于鼠标按住状态")
    arb_o.acquire_override(30.0)
    before_events = len(tr_o.mouse_events)
    clk_o[0] = round(clk_o[0] + 0.02, 4)
    rt_o._pump_active_clear(clk_o[0], world=world_o, frame=frame_o)
    if rt_o._active_clear is not None or rt_o._active_clear_last_result != "override":
        raise AssertionError(
            f"OVERRIDE 应中断工作流: {rt_o._active_clear_last_result} {rt_o._active_clear}"
        )
    if ("up", "left") not in tr_o.mouse_events[before_events:]:
        raise AssertionError(
            f"拖拽中途被打断必须调用 safety_mouse_up(force=True): {tr_o.mouse_events[before_events:]}"
        )
    arb_o.release_override()

    # item_template 缺失超重试上限：安全中止、关背包并记录失败原因/重试数
    rt_m, _hm, tr_m, _am, matcher_m, _pm, clk_m, world_m, frame_m = _make_rig(
        present={"item.png": False}
    )
    for index in range(1200):
        t = round(clk_m[0] + 0.02, 4)
        clk_m[0] = t
        if index >= 2:
            world_m.wx = 500.0
        rt_m._pump_active_clear(t, world=world_m, frame=frame_m)
        if rt_m._active_clear is None:
            break
    else:
        raise AssertionError("item_template 缺失应在重试超限后中止")
    if rt_m._active_clear_last_result != "missing_item":
        raise AssertionError(
            f"item 缺失失败原因错误: {rt_m._active_clear_last_result}"
        )
    inventory_presses = sum(
        1 for keys in tr_m.key_history if keys == frozenset({"i"})
    )
    if inventory_presses < 2:
        raise AssertionError(
            f"item 缺失中止应关闭已打开的背包: {tr_m.key_history}"
        )
    diag_m = rt_m.guard_state()
    if int(diag_m.get("active_clear_retries", 0)) < 1:
        raise AssertionError(f"失败后应保留重试计数诊断: {diag_m}")
    if tr_m.pressed:
        raise AssertionError(f"失败中止后不得残留按键: {tr_m.pressed}")

    # workflow.enabled=False 向后兼容：仍走旧 5 步纯键盘宏
    legacy_profile = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={
            "enabled": True,
            "attack_key": "a",
            "inventory_key": "i",
            "press_sec": 0.08,
            "gap_sec": 0.25,
            "cooldown_sec": 15.0,
            "workflow": {"enabled": False},
        },
    )
    rt_l, _hl, tr_l, _al = _light_guard_runtime(legacy_profile)
    rt_l._active_clear_matcher = _Matcher()
    if not rt_l._start_active_clear("auto", 0.0):
        raise AssertionError("legacy 宏启动失败")
    if rt_l._active_clear.get("mode") != "macro":
        raise AssertionError(f"workflow 关闭时应保持旧宏模式: {rt_l._active_clear}")
    rt_l._pump_active_clear(0.0)
    if rt_l._active_clear_phase != "press_attack" or tr_l.pressed != frozenset({"a"}):
        raise AssertionError(
            f"旧 5 步宏第 1 步应普通攻击: {rt_l._active_clear_phase} {tr_l.pressed}"
        )
    rt_l._pump_active_clear(0.081)
    if rt_l._active_clear_phase != "wait_gap_1" or tr_l.pressed:
        raise AssertionError(
            f"旧 5 步宏第 2 步应等待间隔并松键: {rt_l._active_clear_phase} {tr_l.pressed}"
        )
    rt_l._finish_active_clear("cleanup", 0.1, release=True)
    return "7 步 NAV/背包/页签/拖拽+数量弹窗/破盒/移交、OVERRIDE 强制抬鼠标、item 缺失关背包与旧宏兼容通过"


def guard_clear_done_sticky_across_track_loss() -> str:
    profile = _profile(
        enabled=True,
        confirm_frames=1,
        clear_grace_sec=0.2,
        active_clear={"enabled": False},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="evade",
                clear_before_kill=True,
                post_clear_strategy="",
                clear_steps=[
                    {
                        "type": "press_key",
                        "timeout_sec": 1.0,
                        "key": "a",
                        "press_sec": 0.08,
                        "gap_sec": 0.25,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )
    handler = GuardHandler(profile=profile)
    guard1 = _guard("guard_shield", track_id=1, dx=80.0)
    first = handler.update(_world([guard1]), 0.0)
    if not first.active or handler.state != GuardState.ALERT_PAUSED:
        raise AssertionError(
            f"clear_before_kill+clear_steps 应先等待消除: {handler.state}"
        )
    # 策略列是 evade / 消除后策略继承：有效语义仍应默认消除后优先击杀
    if handler.mark_active_clear_done("guard_shield", 1, 0.1) is not True:
        raise AssertionError("clear_before_kill+clear_steps 完成应默认移交击杀")
    if handler.cleared_count != 1:
        raise AssertionError(f"主动消除完成应累计消除 1 次: {handler.cleared_count}")
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"消除完成应切入 ENGAGING_KILL: {handler.state}")
    # 目标暂时消失但仍在宽限期内回来：不能退回 ALERT_PAUSED
    handler.update(_world([]), 0.2)
    if handler.state != GuardState.CLEARING:
        raise AssertionError(f"目标离开视野应进入 CLEARING: {handler.state}")
    handler.update(_world([guard1]), 0.3)
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(
            f"宽限期内重现应恢复 ENGAGING_KILL 而非重新消除: {handler.state}"
        )
    # 长时间离开视野，锁被清空，但已消除标记应保留
    handler.update(_world([]), 0.4)
    handler.update(_world([]), 0.8)
    if handler.state != GuardState.IDLE or handler._locked_identity is not None:
        raise AssertionError("离开视野超过宽限期后应清空当前锁")
    if handler.cleared_count != 1:
        raise AssertionError(
            f"击杀途中离开视野不得增加累计消除次数: {handler.cleared_count}"
        )
    guard2 = _guard("guard_shield", track_id=2, dx=70.0)
    if not handler.is_active_clear_done("guard_shield", 2):
        raise AssertionError("MOT 新 track_id 应视为同一 guard_key 已完成消除")
    reappear = handler.update(_world([guard2]), 0.9)
    if not reappear.active or handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(
            f"黑山老妖重现后应直接进入击杀而不是重复消除: {handler.state} {reappear}"
        )
    after = handler.update(_world([guard2]), 1.0)
    if after.state != GuardState.ENGAGING_KILL or after.reason != "engage_kill":
        raise AssertionError(f"重现后后续帧应持续输出击杀决策: {after}")
    # 看到 dying/dead 实体后才清掉标记，下一次刷新允许重新执行消除
    dead = dict(guard2)
    dead["state"] = "dying"
    handler.update(_world([dead]), 1.1)
    if handler.is_active_clear_done("guard_shield", 2):
        raise AssertionError("守卫确认 dying/dead 后应清除已消除标记")
    handler.update(_world([]), 1.4)
    guard3 = _guard("guard_shield", track_id=3, dx=60.0)
    fresh = handler.update(_world([guard3]), 1.5)
    if fresh.state != GuardState.ALERT_PAUSED:
        raise AssertionError(
            f"新刷新守卫应重新等待消除步骤: {fresh.state}"
        )
    handler.mark_active_clear_done("guard_shield", 3, 1.6)
    if handler.cleared_count != 2:
        raise AssertionError(
            f"新刷新守卫完成消除后累计次数应 +1: {handler.cleared_count}"
        )
    return "消除完成标记跨 track_id/暂失视野保持，重现直接击杀；仅在 dying/dead 或复位后重置；暂失视野不虚增累计消除"


def guard_clear_mark_expires_after_absent() -> str:
    """守卫长时间未再出现后重置 key 级已消除标记：新一轮刷新必须重新走消除步骤。

    复现 02:05 消除完成 → 02:05:37 后长时间不可见 → 03:06 再次出现：
    - 阈值内重现（同一轮遭遇，track_id 变化）仍直接击杀，不重复消除；
    - 超过阈值（默认 600s，测试用 60s）后标记失效，再出现必须回到 ALERT_PAUSED 走消除步骤。
    """
    base = _profile()
    heishan = dict(
        base["guards"][1],
        strategy="kill_priority",
        prefer_skill_mode="coexist",
        on_timeout="alert_pause",
        clear_before_kill=True,
        post_clear_strategy="kill_priority",
        clear_steps=[
            {
                "type": "press_key",
                "timeout_sec": 1.0,
                "key": "a",
                "press_sec": 0.08,
                "gap_sec": 0.25,
            }
        ],
    )
    profile = _profile(
        enabled=True,
        confirm_frames=1,
        clear_grace_sec=0.2,
        active_clear={
            "enabled": False,
            "active_clear_retry_cooldown_sec": 15.0,
            "active_clear_key_reset_absent_sec": 60.0,
        },
        guards=[heishan],
    )
    handler = GuardHandler(profile=profile)
    if abs(handler.clear_key_reset_absent_sec() - 60.0) > 1e-9:
        raise AssertionError(
            f"过期阈值应读取配置 60s: {handler.clear_key_reset_absent_sec()}"
        )
    guard1 = _guard("guard_heishan", track_id=1, dx=60.0)
    first = handler.update(_world([guard1]), 0.0)
    if not first.active or handler.state != GuardState.ALERT_PAUSED:
        raise AssertionError(
            f"黑山老妖首次确认应等待消除步骤: {first} {handler.state}"
        )
    # 02:05 消除完成：登记 (guard_heishan, 1) 与 key 级 (guard_heishan, 0)。
    if handler.mark_active_clear_done("guard_heishan", 1, 0.1) is not True:
        raise AssertionError("消除完成应移交 kill_priority 击杀")
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"消除完成应进入 ENGAGING_KILL: {handler.state}")
    # 阈值内（5s 后）新 track_id 重现：保持直接击杀，不重复消除。
    handler.update(_world([]), 1.0)
    handler.update(_world([]), 2.0)
    same_round = _guard("guard_heishan", track_id=2, dx=60.0)
    again = handler.update(_world([same_round]), 5.0)
    if (
        not handler.is_active_clear_done("guard_heishan", 2)
        or again.state != GuardState.ENGAGING_KILL
    ):
        raise AssertionError(
            f"阈值内新 track_id 重现应直接击杀而非重复消除: {again} {handler.state}"
        )
    # 离开视野并锁定清空后，长时间（至 t=80，距最后可见 5s 已 75s > 60s）不可见。
    handler.update(_world([]), 6.0)
    handler.update(_world([]), 7.0)
    handler.update(_world([]), 80.0)
    if handler.is_active_clear_done("guard_heishan", 0):
        raise AssertionError("超过阈值未再出现后 key 级已消除标记应失效")
    cleared_before = handler.cleared_count
    # 03:06 新一轮刷新（新 track_id）：必须重新回到 ALERT_PAUSED 走消除步骤。
    fresh = _guard("guard_heishan", track_id=3, dx=60.0)
    renewed = handler.update(_world([fresh]), 81.0)
    if not renewed.active or handler.state != GuardState.ALERT_PAUSED:
        raise AssertionError(
            f"过期重置后新刷新必须重新等待消除步骤: {renewed} {handler.state}"
        )
    if handler.cleared_count != cleared_before:
        raise AssertionError(
            f"未完成新一轮消除前不得虚增累计消除次数: {handler.cleared_count}"
        )
    return (
        "阈值内重现保持直接击杀；超过 active_clear_key_reset_absent_sec(默认600s)"
        "后标记失效，新刷新重新走消除步骤"
    )


def guard_last_seen_pending_chase_after_lock_cleared() -> str:
    profile = _profile(
        enabled=True,
        confirm_frames=1,
        clear_grace_sec=0.2,
        active_clear={"enabled": False},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="evade",
                clear_before_kill=True,
                post_clear_strategy="",
                clear_steps=[
                    {
                        "type": "press_key",
                        "timeout_sec": 1.0,
                        "key": "a",
                        "press_sec": 0.08,
                        "gap_sec": 0.25,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )
    handler = GuardHandler(profile=profile)
    guard1 = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard1], wx=1000.0, plat_id=1), 0.0)
    expected_x = handler._last_seen_targets["guard_shield"]["world_x"]
    if abs(expected_x - 1080.0) > 1e-6:
        raise AssertionError(f"last_seen world_x 记录错误: {expected_x}")
    # 消除过程中目标走出视野 -> CLEARING -> 清锁
    handler.update(_world([]), 0.2)
    handler.update(_world([]), 0.5)
    if handler._locked_identity is not None or handler._target is not None:
        raise AssertionError("目标持续离开视野后锁应已清空")
    # 锁清空后消除完成：仍登记标记并保留待追击目标
    if handler.mark_active_clear_done("guard_shield", 1, 0.6) is not False:
        raise AssertionError("锁已清空时 mark 应返回 False 但保留完成标记")
    if not handler.is_active_clear_done("guard_shield", 2):
        raise AssertionError("锁清空后仍应保留 guard_key 级已消除标记")
    pending = handler.pending_chase_target("guard_shield", 0.6)
    if not isinstance(pending, dict) or abs(
        float(pending.get("world_x", 0.0)) - expected_x
    ) > 1e-6:
        raise AssertionError(f"应暴露最后已知坐标供追击: {pending}")
    if not isinstance(handler.state_dict().get("pending_chase_target"), dict):
        raise AssertionError("state_dict 应暴露 pending_chase_target")
    # 新 track_id 重现：直接进击杀并清掉待追击目标
    guard2 = _guard("guard_shield", track_id=2, dx=60.0)
    reappear = handler.update(_world([guard2]), 0.7)
    if reappear.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"重现应直接进入 ENGAGING_KILL: {reappear}")
    if handler.pending_chase_target("guard_shield", 0.7) is not None:
        raise AssertionError("重新识别守卫后应清除待追击目标")
    # dying/dead 才清除标记与 last_seen
    dead = dict(guard2)
    dead["state"] = "dying"
    handler.update(_world([dead]), 0.8)
    if handler.is_active_clear_done("guard_shield", 2):
        raise AssertionError("dying 后应清除已消除标记")
    if "guard_shield" in handler._last_seen_targets:
        raise AssertionError("dying 后应清除 last_seen_target")
    return "锁清空后 mark 仍保留最后已知坐标与 key 级标记，重现直接击杀，dying/dead 后清理"


def guard_search_chase_after_handover() -> str:
    profile = _profile(
        enabled=True,
        confirm_frames=1,
        clear_grace_sec=0.2,
        active_clear={"enabled": False, "cooldown_sec": 0.0},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="evade",
                clear_before_kill=True,
                post_clear_strategy="",
                clear_steps=[
                    {
                        "type": "press_key",
                        "timeout_sec": 1.0,
                        "key": "a",
                        "press_sec": 0.08,
                        "gap_sec": 0.25,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )
    rt, handler, _transport, _arbiter = _light_guard_runtime(
        profile, planner=_guard_search_planner_stub(330.0)
    )
    rt._active_clear_matcher = None
    rt._active_clear_last_retries = 0
    clock = [0.6]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard], wx=1000.0, plat_id=1), 0.0)
    handler.update(_world([]), 0.2)
    handler.update(_world([], wx=1000.0, plat_id=1), 0.5)
    if handler._locked_identity is not None:
        raise AssertionError("搜寻用例前应已清锁")
    if not rt._start_active_clear(
        "auto",
        0.6,
        manual=True,
        guard_key="guard_shield",
        track_id=1,
        clear_steps=[
            {
                "type": "press_key",
                "timeout_sec": 1.0,
                "key": "a",
                "press_sec": 0.08,
                "gap_sec": 0.25,
            }
        ],
    ):
        raise AssertionError("搜寻用例主动消除启动失败")
    rt._steps_handover(rt._active_clear, 0.6)
    search_state = rt._active_clear
    if (
        not isinstance(search_state, dict)
        or not search_state.get("search_only")
        or search_state.get("mode") != "steps"
    ):
        raise AssertionError(f"handover 后应发起最后已知位置搜寻: {search_state}")
    step = (search_state.get("steps") or [{}])[0]
    target = (step.get("targets_by_map") or {}).get("1") or {}
    if abs(float(target.get("target_x", 0.0)) - 1080.0) > 1e-6:
        raise AssertionError(f"搜寻导航目标坐标错误: {target}")
    if handler.clear_retry_cooldown_remaining("guard_shield", 0.6) > 0.0:
        raise AssertionError("消除完成后的搜寻不应触发失败冷却")
    rt._finish_active_clear("cleanup", 0.61, release=True)
    return "锁清空后消除完成会自动发起最后已知坐标搜寻导航，不触发失败冷却"


def clear_steps_config_validation() -> str:
    from guard_profile import normalize_guard_profile

    valid_steps = [
        {
            "type": "move_to",
            "timeout_sec": 5.0,
            "targets_by_map": {
                "1": {
                    "target_plat_id": None,
                    "target_x": 500.0,
                    "target_y": 300.0,
                    "arrive_tol_px": 20.0,
                }
            },
        },
        {
            "type": "press_key",
            "timeout_sec": 2.0,
            "key": "A",
            "press_sec": 0.1,
            "gap_sec": 0.2,
        },
        {
            "type": "wait_template",
            "timeout_sec": 2.0,
            "template_path": "assets/templates/guard/waited.png",
            "threshold": 0.8,
        },
        {
            "type": "click_template",
            "timeout_sec": 2.0,
            "template_path": "assets/templates/guard/click.png",
            "threshold": 0.78,
            "button": "right",
            "count": 2,
            "offset": [4.0, -6.0],
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 4.0,
            "item_template": "assets/templates/guard/item.png",
            "threshold": 0.72,
            "drop_mode": "click",
            "drop_norm_x": 0.8,
            "drop_norm_y": 0.2,
            "drop_offset": [10.0, 20.0],
            "drag_dx": 180.0,
            "drag_dy": -20.0,
            "popup_delay_sec": 0.05,
            "quantity_popup_template": "assets/templates/guard/popup.png",
            "drop_count": 2,
            "confirm_key": "enter",
        },
        {
            "type": "attack_until_gone",
            "timeout_sec": 3.0,
            "attack_key": "a",
            "target_template": "assets/templates/guard/box.png",
            "threshold": 0.7,
            "missing_frames": 4,
            "missing_confirm_sec": 0.6,
            "press_sec": 0.08,
            "gap_sec": 0.25,
        },
        {"type": "wait", "duration_sec": 0.5},
    ]
    profile = normalize_guard_profile(
        {
            "enabled": True,
            "guards": [{"key": "rule_steps", "clear_steps": valid_steps}],
        }
    )
    steps = profile["guards"][0]["clear_steps"]
    if [step["type"] for step in steps] != [
        "move_to",
        "press_key",
        "wait_template",
        "click_template",
        "drag_item_drop",
        "attack_until_gone",
        "wait",
    ]:
        raise AssertionError(f"clear_steps 类型顺序错误: {steps}")
    if steps[0]["targets_by_map"]["1"]["target_plat_id"] is not None or abs(
        steps[0]["targets_by_map"]["1"]["arrive_tol_px"] - 20.0
    ) > 1e-6:
        raise AssertionError(f"move_to targets_by_map 归一化错误: {steps[0]}")
    if (
        abs(steps[0]["settle_sec"] - 0.25) > 1e-6
        or abs(steps[0]["settle_vx_px"] - 15.0) > 1e-6
        or abs(steps[0]["settle_vy_px"] - 25.0) > 1e-6
    ):
        raise AssertionError(f"move_to 停稳默认参数错误: {steps[0]}")
    if steps[1]["key"] != "a" or abs(steps[1]["press_sec"] - 0.1) > 1e-6:
        raise AssertionError(f"press_key 归一化错误: {steps[1]}")
    if steps[3]["button"] != "right" or steps[3]["offset"] != [4.0, -6.0]:
        raise AssertionError(f"click_template 归一化错误: {steps[3]}")
    drag_step = steps[4]
    if (
        drag_step["drop_mode"] != "click"
        or abs(drag_step["drop_norm_x"] - 0.8) > 1e-6
        or abs(drag_step["drop_norm_y"] - 0.2) > 1e-6
        or drag_step["drop_offset"] != [10.0, 20.0]
        or drag_step["drop_count"] != 2
        or drag_step["confirm_key"] != "enter"
        or abs(drag_step["drag_dx"] - 180.0) > 1e-6
        or abs(drag_step["drag_dy"] + 20.0) > 1e-6
        or abs(drag_step["popup_delay_sec"] - 0.05) > 1e-6
    ):
        raise AssertionError(f"drag_item_drop 归一化错误: {drag_step}")
    if (
        steps[5]["missing_frames"] != 4
        or steps[5]["attack_key"] != "a"
        or abs(steps[5]["missing_confirm_sec"] - 0.6) > 1e-6
    ):
        raise AssertionError(f"attack_until_gone 归一化错误: {steps[5]}")
    if abs(steps[6]["duration_sec"] - 0.5) > 1e-6:
        raise AssertionError(f"wait 归一化错误: {steps[6]}")

    # workflow drop_norm_x/y 统一限制 0~1（1.0 合法，>1 / 负数非法）
    boundary = normalize_guard_profile(
        {"active_clear": {"workflow": {"drop_norm_x": 1.0, "drop_norm_y": 0.0}}}
    )
    if (
        abs(boundary["active_clear"]["workflow"]["drop_norm_x"] - 1.0) > 1e-6
        or abs(boundary["active_clear"]["workflow"]["drop_norm_y"]) > 1e-6
    ):
        raise AssertionError("workflow drop_norm 边界 0/1 应合法")

    invalid_steps = (
        {"type": "bad"},
        {"type": "move_to", "timeout_sec": 5.0},
        {"type": "move_to", "timeout_sec": 5.0, "targets_by_map": []},
        {
            "type": "move_to",
            "timeout_sec": 0.0,
            "targets_by_map": {},
        },
        {
            "type": "move_to",
            "timeout_sec": 5.0,
            "targets_by_map": {},
            "settle_sec": -0.1,
        },
        {
            "type": "move_to",
            "timeout_sec": 5.0,
            "targets_by_map": {},
            "settle_vx_px": -1.0,
        },
        {
            "type": "move_to",
            "timeout_sec": 5.0,
            "targets_by_map": {},
            "settle_vy_px": -1.0,
        },
        {"type": "press_key", "timeout_sec": 1.0},
        {"type": "press_key", "timeout_sec": 1.0, "key": "not_a_key"},
        {
            "type": "press_key",
            "timeout_sec": 1.0,
            "key": "a",
            "press_sec": 0.0,
        },
        {"type": "press_key", "timeout_sec": 1.0, "key": "a", "gap_sec": -1.0},
        {"type": "wait_template", "timeout_sec": 1.0},
        {
            "type": "wait_template",
            "timeout_sec": 1.0,
            "template_path": "x.png",
            "threshold": 1.1,
        },
        {"type": "click_template", "timeout_sec": 1.0, "template_path": "x.png", "button": "middle"},
        {"type": "click_template", "timeout_sec": 1.0, "template_path": "x.png", "count": 0},
        {"type": "click_template", "timeout_sec": 1.0, "template_path": "x.png", "offset": [1.0]},
        {"type": "click_template", "timeout_sec": 1.0, "template_path": "x.png", "threshold": 1.2},
        {"type": "drag_item_drop", "timeout_sec": 2.0},
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "drop_mode": "bad",
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "drop_norm_x": 1.1,
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "drop_norm_y": -0.1,
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "drop_count": 0,
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "confirm_key": "bad_key",
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "drag_dx": "not-number",
        },
        {
            "type": "drag_item_drop",
            "timeout_sec": 2.0,
            "item_template": "i.png",
            "popup_delay_sec": -0.1,
        },
        {"type": "attack_until_gone", "timeout_sec": 2.0},
        {
            "type": "attack_until_gone",
            "timeout_sec": 2.0,
            "attack_key": "a",
            "missing_frames": 0,
        },
        {
            "type": "attack_until_gone",
            "timeout_sec": 2.0,
            "attack_key": "a",
            "press_sec": 0.0,
        },
        {
            "type": "attack_until_gone",
            "timeout_sec": 2.0,
            "attack_key": "a",
            "missing_confirm_sec": -0.1,
        },
        {"type": "wait"},
        {"type": "wait", "duration_sec": -0.1},
        {"type": "press_key"},
    )
    for step in invalid_steps:
        try:
            normalize_guard_profile(
                {"guards": [{"key": "g", "clear_steps": [step]}]}
            )
        except ValueError:
            continue
        raise AssertionError(f"非法 clear_steps 步骤应被拒绝: {step}")
    for raw in (
        {"guards": [{"key": "g", "clear_steps": "not-list"}]},
        {"guards": [{"key": "g", "clear_steps": [123]}]},
        {"active_clear": {"workflow": {"drop_norm_x": 1.01}}},
        {"active_clear": {"workflow": {"drop_norm_y": 4095.0}}},
        {"active_clear": {"workflow": {"drop_norm_x": -0.01}}},
    ):
        try:
            normalize_guard_profile(raw)
        except ValueError:
            continue
        raise AssertionError(f"非法配置应被拒绝: {raw}")
    return "7 种 clear_steps 步骤类型合法/非法校验与 drop_norm 0~1 限制通过"


def attack_timeout_fail_cooldown_guard() -> str:
    from types import SimpleNamespace

    import runtime as runtime_mod

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=3.0,
        active_clear={
            "enabled": False,
            "cooldown_sec": 0.0,
            "active_clear_retry_cooldown_sec": 5.0,
        },
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="evade",
                clear_before_kill=True,
                post_clear_strategy="",
                active_clear_retry_cooldown_sec=5.0,
                clear_steps=[
                    {
                        "type": "attack_until_gone",
                        "timeout_sec": 0.20,
                        "attack_key": "a",
                        "target_template": "box.png",
                        "threshold": 0.9,
                        "missing_frames": 4,
                        "missing_confirm_sec": 0.1,
                        "on_timeout": "fail",
                        "press_sec": 0.05,
                        "gap_sec": 0.05,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )

    class _LowScoreMatcher:
        def __init__(self) -> None:
            self.last_score = None

        def match(self, frame, template_path, *, threshold=0.75):
            self.last_score = 0.42
            return None

    rt, handler, _transport, _arbiter = _light_guard_runtime(profile)
    rt._active_clear_matcher = _LowScoreMatcher()
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard]), 0.0)
    if not rt._maybe_auto_start_active_clear(
        0.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("attack 超时冷却用例启动失败")
    world = SimpleNamespace(
        wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
    )
    frame = SimpleNamespace(shape=(200, 320, 3))
    events: list[tuple] = []
    original_log = runtime_mod._LOG.log_event

    def _spy(level, source, message, **fields):
        events.append((message, dict(fields)))
        return original_log(level, source, message, **fields)

    runtime_mod._LOG.log_event = _spy  # type: ignore[method-assign]
    try:
        t = 0.0
        for _ in range(200):
            if rt._active_clear is None:
                break
            t = round(t + 0.02, 4)
            clock[0] = t
            rt._pump_active_clear(t, world=world, frame=frame)
        else:
            raise AssertionError("attack_until_gone 应超时结束")
    finally:
        runtime_mod._LOG.log_event = original_log
    if rt._active_clear_last_result != "timeout":
        raise AssertionError(f"超时应以 timeout 结束: {rt._active_clear_last_result}")
    timeout_logs = [
        fields for msg, fields in events if msg == "主动消除步骤超时"
    ]
    if not timeout_logs:
        raise AssertionError(f"缺少步骤超时日志: {events[-10:]}")
    diag = timeout_logs[-1]
    if (
        diag.get("target_seen") is not False
        or abs(float(diag.get("best_score", 0.0)) - 0.42) > 1e-6
        or int(diag.get("missing_streak", 0)) < 4
        or int(diag.get("attacks_sent", 0)) < 1
    ):
        raise AssertionError(f"超时诊断字段不完整: {diag}")
    if handler.can_start_active_clear("guard_shield", t + 1.0):
        raise AssertionError("失败冷却期内不应允许重新启动")
    if rt._maybe_auto_start_active_clear(
        t + 1.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("冷却期内守卫重新出现不得立即重启步骤流")
    if not handler.can_start_active_clear("guard_shield", t + 6.0):
        raise AssertionError("失败冷却过期后应允许重试")
    if not rt._maybe_auto_start_active_clear(
        t + 6.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("冷却过期后应允许重新启动步骤流")
    rt._finish_active_clear("cleanup", t + 6.01, release=True)
    return "attack_until_gone 超时输出诊断字段并触发 guard_key 失败冷却，冷却后允许重试"


def attack_timeout_handover_guard() -> str:
    from types import SimpleNamespace

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=3.0,
        active_clear={"enabled": False, "cooldown_sec": 0.0},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="evade",
                clear_before_kill=True,
                post_clear_strategy="",
                clear_steps=[
                    {
                        "type": "attack_until_gone",
                        "timeout_sec": 0.20,
                        "attack_key": "a",
                        "target_template": "box.png",
                        "threshold": 0.75,
                        "missing_frames": 4,
                        "missing_confirm_sec": 0.1,
                        "on_timeout": "handover",
                        "press_sec": 0.05,
                        "gap_sec": 0.05,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )
    rt, handler, _transport, _arbiter = _light_guard_runtime(profile)
    rt._active_clear_matcher = None
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard]), 0.0)
    if not rt._maybe_auto_start_active_clear(
        0.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("attack 超时移交用例启动失败")
    world = SimpleNamespace(
        wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
    )
    frame = SimpleNamespace(shape=(200, 320, 3))
    t = 0.0
    for _ in range(200):
        if rt._active_clear is None:
            break
        t = round(t + 0.02, 4)
        clock[0] = t
        rt._pump_active_clear(t, world=world, frame=frame)
    else:
        raise AssertionError("on_timeout=handover 步骤流未结束")
    if rt._active_clear_last_result != "done":
        raise AssertionError(
            f"handover 超时应以 done 结束: {rt._active_clear_last_result}"
        )
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(
            f"handover 超时应 mark_active_clear_done 并切入 ENGAGING_KILL: {handler.state}"
        )
    if not handler.is_active_clear_done("guard_shield", 1):
        raise AssertionError("handover 超时应登记已消除")
    return "attack_until_gone on_timeout=handover 超时正确移交并进入 kill_priority"


def clear_steps_simple_click_press_handover() -> str:
    from types import SimpleNamespace

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=2.0,
        active_clear={"enabled": False},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="kill_priority",
                clear_before_kill=True,
                post_clear_strategy="kill_priority",
                clear_steps=[
                    {
                        "type": "click_template",
                        "timeout_sec": 2.0,
                        "template_path": "click.png",
                        "threshold": 0.75,
                        "button": "left",
                        "count": 1,
                        "offset": [],
                    },
                    {
                        "type": "press_key",
                        "timeout_sec": 2.0,
                        "key": "enter",
                        "press_sec": 0.08,
                        "gap_sec": 0.25,
                    },
                ],
            ),
            _profile()["guards"][1],
        ],
    )

    class _Matcher:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def match(self, frame, template_path, *, threshold=0.75):
            self.calls.append(str(template_path))
            if str(template_path) != "click.png" or frame is None:
                return None
            return {
                "score": 0.95,
                "bbox": (10.0, 20.0, 30.0, 40.0),
                "cx": 20.0,
                "cy": 30.0,
                "w": 20.0,
                "h": 20.0,
            }

    rt, handler, transport, arbiter = _light_guard_runtime(profile)
    matcher = _Matcher()
    rt._active_clear_matcher = matcher
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard]), 0.0)
    if handler.state != GuardState.ALERT_PAUSED:
        raise AssertionError(f"简单流程启动前应等待主动消除: {handler.state}")
    if not rt._maybe_auto_start_active_clear(
        0.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("per-guard clear_steps 应可不依赖全局 active_clear.enabled 自动启动")
    if rt._active_clear.get("mode") != "steps":
        raise AssertionError(f"应按规则步骤流模式执行: {rt._active_clear}")
    diag = rt.guard_state()
    if diag.get("active_clear_step_index") != 0 or diag.get("active_clear_step_type") != "click_template":
        raise AssertionError(f"步骤诊断初始值错误: {diag}")
    world = SimpleNamespace(wx=100.0, wy=300.0, plat_id=1, rope_id=None)
    frame = SimpleNamespace(shape=(200, 320, 3))
    rt._pump_active_clear(0.0, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 1:
        raise AssertionError(f"click_template 命中后应推进到 press_key: {rt._active_clear}")
    diag = rt.guard_state()
    if diag.get("active_clear_step_index") != 1 or diag.get("active_clear_step_type") != "press_key":
        raise AssertionError(f"步骤诊断未实时更新: {diag}")
    if ("click", "left", 1) not in transport.mouse_events:
        raise AssertionError(f"click_template 未走 safety_click_at 点击: {transport.mouse_events}")
    t = 0.0
    for _ in range(120):
        if rt._active_clear is None:
            break
        t = round(t + 0.02, 4)
        clock[0] = t
        rt._pump_active_clear(t, world=world, frame=frame)
    else:
        raise AssertionError("简单两步流程未在限定步数内完成")
    if rt._active_clear_last_result != "done" or rt._active_clear_phase != "IDLE":
        raise AssertionError(
            f"两步流程完成原因/相位错误: {rt._active_clear_last_result} {rt._active_clear_phase}"
        )
    if "click.png" not in matcher.calls:
        raise AssertionError(f"未调用模板匹配: {matcher.calls}")
    if frozenset({"enter"}) not in transport.key_history:
        raise AssertionError(f"press_key 未发送确认键: {transport.key_history}")
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"两步流程结束后应交还击杀: {handler.state}")
    if not handler.is_active_clear_done("guard_shield", 1):
        raise AssertionError("步骤流完成应调用 mark_active_clear_done 登记")
    return "click_template → press_key → mark_active_clear_done 切入 ENGAGING_KILL，步骤诊断实时更新"


def clear_steps_complex_move_drag_attack() -> str:
    from types import SimpleNamespace

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=3.0,
        active_clear={"enabled": False},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="kill_priority",
                clear_before_kill=True,
                post_clear_strategy="kill_priority",
                clear_steps=[
                    {
                        "type": "move_to",
                        "timeout_sec": 5.0,
                        "targets_by_map": {
                            "1": {
                                "target_plat_id": None,
                                "target_x": 500.0,
                                "target_y": 300.0,
                                "arrive_tol_px": 20.0,
                            }
                        },
                    },
                    {
                        "type": "drag_item_drop",
                        "timeout_sec": 5.0,
                        "item_template": "item.png",
                        "threshold": 0.75,
                        "drop_mode": "drag",
                        "drop_norm_x": 0.8,
                        "drop_norm_y": 0.5,
                        "drop_offset": [],
                        "drag_dx": 180.0,
                        "drag_dy": 0.0,
                        "popup_delay_sec": 0.05,
                        "quantity_popup_template": "",
                        "drop_count": 2,
                        "confirm_key": "enter",
                    },
                    {
                        "type": "attack_until_gone",
                        "timeout_sec": 5.0,
                        "attack_key": "a",
                        "target_template": "box.png",
                        "threshold": 0.75,
                        "missing_frames": 4,
                        "press_sec": 0.08,
                        "gap_sec": 0.25,
                    },
                ],
            ),
            _profile()["guards"][1],
        ],
    )

    class _Matcher:
        def __init__(self) -> None:
            self.present = {"item.png": True, "popup.png": True, "box.png": True}
            self.calls: list[str] = []

        def match(self, frame, template_path, *, threshold=0.75):
            path = str(template_path)
            self.calls.append(path)
            if frame is None or not self.present.get(path, False):
                return None
            return {
                "score": 0.95,
                "bbox": (10.0, 20.0, 30.0, 40.0),
                "cx": 20.0,
                "cy": 30.0,
                "w": 20.0,
                "h": 20.0,
            }

    class _Planner:
        def __init__(self) -> None:
            self.plan_calls: list[tuple] = []
            self.plan_to_plat_calls: list[tuple] = []

        def plan(self, world, target):
            self.plan_calls.append((float(target[0]), float(target[1])))
            return SimpleNamespace(steps=[SimpleNamespace(action="WALK")])

        def plan_to_plat(self, world, plat_id, target_x):
            self.plan_to_plat_calls.append((int(plat_id), float(target_x)))
            return SimpleNamespace(steps=[SimpleNamespace(action="WALK")])

    planner = _Planner()
    rt, handler, transport, arbiter = _light_guard_runtime(
        profile, planner=planner
    )
    matcher = _Matcher()
    rt._active_clear_matcher = matcher
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard]), 0.0)
    if not rt._maybe_auto_start_active_clear(
        0.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("复杂步骤流启动失败")
    world = SimpleNamespace(
        wx=500.0, wy=100.0, vx=0.0, vy=0.0, plat_id=2, rope_id=None
    )
    frame = SimpleNamespace(shape=(200, 320, 3))
    rt._pump_active_clear(0.0, world=world, frame=frame)
    if rt._active_clear.get("step_index") != 0:
        raise AssertionError(
            "target_plat_id=None 且 Y 不满足容差时 move_to 不得误判到达"
        )
    if planner.plan_calls != [(500.0, 300.0)]:
        raise AssertionError(
            f"move_to 应调用 planner.plan(500,300): {planner.plan_calls}"
        )
    world.wy = 300.0
    clock[0] = 0.02
    world.vx = 80.0
    rt._pump_active_clear(0.02, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 0:
        raise AssertionError("move_to 到点但速度未停稳时不得直接推进下一步")
    world.vx = 0.0
    clock[0] = 0.04
    rt._pump_active_clear(0.04, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 0:
        raise AssertionError("move_to 停稳确认窗未满时不得提前推进")
    clock[0] = 0.10
    rt._pump_active_clear(0.10, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 0:
        raise AssertionError("move_to 停稳时间不足 0.25s 时不得提前推进")
    clock[0] = 0.30
    rt._pump_active_clear(0.30, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 1:
        raise AssertionError(
            f"move_to 满足 X/Y/平台/非挂绳并停稳 0.25s 后应推进到 drag_item_drop: {rt._active_clear}"
        )
    diag = rt.guard_state()
    if diag.get("active_clear_step_index") != 1 or diag.get("active_clear_step_type") != "drag_item_drop":
        raise AssertionError(f"drag 步骤诊断错误: {diag}")
    t = 0.30
    for _ in range(120):
        if rt._active_clear is None or rt._active_clear.get("step_index") != 1:
            break
        t = round(t + 0.02, 4)
        clock[0] = t
        rt._pump_active_clear(t, world=world, frame=frame)
    else:
        raise AssertionError("drag_item_drop 未在限定步数内完成")
    if rt._active_clear is None or rt._active_clear.get("step_index") != 2:
        raise AssertionError(f"drag_item_drop 应推进到 attack_until_gone: {rt._active_clear}")
    click_count = sum(
        1
        for event in transport.mouse_events
        if event and event[0] == "click"
    )
    abs_count = sum(
        1
        for event in transport.mouse_events
        if event and event[0] == "abs"
    )
    if click_count < 2 or abs_count < 2:
        raise AssertionError(
            f"drag_item_drop 应先点击物品、移动距离、再点击目标: {transport.mouse_events}"
        )
    if (
        frozenset({"2"}) not in transport.key_history
        or frozenset({"enter"}) not in transport.key_history
    ):
        raise AssertionError(
            f"数量弹窗应逐键输入 2 + enter: {transport.key_history}"
        )
    if "item.png" not in matcher.calls:
        raise AssertionError(f"drag 物品模板匹配调用缺失: {matcher.calls}")
    diag = rt.guard_state()
    if diag.get("active_clear_step_index") != 2 or diag.get("active_clear_step_type") != "attack_until_gone":
        raise AssertionError(f"attack 步骤诊断错误: {diag}")
    t = round(t + 0.02, 4)
    clock[0] = t
    rt._pump_active_clear(t, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 2:
        raise AssertionError("攻击步骤首帧不应提前完成")
    matcher.present["box.png"] = False
    t = round(t + 0.02, 4)
    clock[0] = t
    rt._pump_active_clear(t, world=world, frame=frame)
    t = round(t + 0.02, 4)
    clock[0] = t
    rt._pump_active_clear(t, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 2:
        raise AssertionError("目标仅消失 2 帧时不得提前结束（默认确认 4 帧）")
    for _ in range(200):
        if rt._active_clear is None:
            break
        t = round(t + 0.02, 4)
        clock[0] = t
        rt._pump_active_clear(t, world=world, frame=frame)
    else:
        raise AssertionError("目标持续消失超过确认时长后应完成步骤流")
    if rt._active_clear_last_result != "done":
        raise AssertionError(
            f"连续消失确认后应完成步骤流: {rt._active_clear_last_result}"
        )
    attack_presses = sum(
        1 for keys in transport.key_history if keys == frozenset({"a"})
    )
    if attack_presses < 2:
        raise AssertionError(
            f"目标消失确认期间应连续多次攻击而不是只按一次: {transport.key_history}"
        )
    if handler.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"复杂步骤流完成后应交还击杀: {handler.state}")
    if "box.png" not in matcher.calls or "a" not in [
        key for keys in transport.key_history for key in keys
    ]:
        raise AssertionError("attack_until_gone 未实际攻击/匹配目标模板")
    return "move_to Y 容差门禁 → drag_item_drop 含弹窗确认 → attack_until_gone 连续 4 帧消失确认通过"


def clear_steps_drag_override_forces_mouse_up() -> str:
    from types import SimpleNamespace

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={"enabled": False},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="kill_priority",
                clear_before_kill=True,
                post_clear_strategy="kill_priority",
                clear_steps=[
                    {
                        "type": "drag_item_drop",
                        "timeout_sec": 5.0,
                        "item_template": "item.png",
                        "threshold": 0.75,
                        "drop_mode": "drag",
                        "drop_norm_x": 0.8,
                        "drop_norm_y": 0.5,
                        "drop_offset": [],
                        "drag_dx": 180.0,
                        "drag_dy": 0.0,
                        "popup_delay_sec": 0.05,
                        "quantity_popup_template": "",
                        "drop_count": 1,
                        "confirm_key": "enter",
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )

    class _Matcher:
        def match(self, frame, template_path, *, threshold=0.75):
            if frame is None:
                return None
            return {
                "score": 0.95,
                "bbox": (10.0, 20.0, 30.0, 40.0),
                "cx": 20.0,
                "cy": 30.0,
                "w": 20.0,
                "h": 20.0,
            }

    rt, handler, transport, arbiter = _light_guard_runtime(profile)
    rt._active_clear_matcher = _Matcher()
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard]), 0.0)
    if not rt._maybe_auto_start_active_clear(
        0.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("拖拽中断用例启动失败")
    world = SimpleNamespace(wx=0.0, wy=300.0, plat_id=1, rope_id=None)
    frame = SimpleNamespace(shape=(200, 320, 3))
    t = 0.0
    for _ in range(20):
        rt._pump_active_clear(t, world=world, frame=frame)
        state = rt._active_clear
        if state is not None and state.get("subphase") == "move_to_drop":
            break
        t = round(t + 0.02, 4)
        clock[0] = t
    else:
        raise AssertionError(f"未能进入拖拽移动阶段: {rt._active_clear}")
    calls: list[tuple[str, bool]] = []
    original_up = arbiter.safety_mouse_up

    def _spy_up(button="left", *, force=False, now=None):
        calls.append((str(button), bool(force)))
        return original_up(button, force=force, now=now)

    arbiter.safety_mouse_up = _spy_up  # type: ignore[method-assign]
    arbiter.acquire_override(30.0)
    before = len(transport.mouse_events)
    t = round(t + 0.02, 4)
    clock[0] = t
    rt._pump_active_clear(t, world=world, frame=frame)
    if rt._active_clear is not None or rt._active_clear_last_result != "override":
        raise AssertionError(
            f"OVERRIDE 应中断步骤流: {rt._active_clear_last_result} {rt._active_clear}"
        )
    if ("left", True) not in calls:
        raise AssertionError(
            f"拖拽中断必须调用 safety_mouse_up('left', force=True): {calls}"
        )
    if ("up", "left") not in transport.mouse_events[before:]:
        raise AssertionError(
            f"强制抬键未下发到后端: {transport.mouse_events[before:]}"
        )
    if rt._active_clear_phase != "IDLE":
        raise AssertionError(f"中断后相位未归零: {rt._active_clear_phase}")
    return "drag_item_drop 拖拽中途 OVERRIDE 立即中断并强制 safety_mouse_up(force=True)"


def active_clear_inventory_close_nonblocking() -> str:
    from types import SimpleNamespace

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={
            "enabled": True,
            "attack_key": "a",
            "inventory_key": "i",
            "press_sec": 0.08,
            "gap_sec": 0.25,
            "cooldown_sec": 15.0,
        },
    )
    rt, _handler, transport, arbiter = _light_guard_runtime(profile)
    rt._active_clear_matcher = None
    rt._clock = lambda: 1.0
    if not rt._start_active_clear("auto", 1.0):
        raise AssertionError("旧版流程启动失败")
    rt._active_clear["inventory_open"] = True
    rt._active_clear["inventory_key"] = "i"
    rt._finish_active_clear("missing_item", 1.0)
    if rt._active_clear is None or rt._active_clear.get("mode") != "closing":
        raise AssertionError(f"关背包应进入非阻塞收尾子相位: {rt._active_clear}")
    if transport.pressed != frozenset({"i"}):
        raise AssertionError(
            f"收尾首帧应保持背包键按下而不被同帧 clear_priority 清掉: {transport.pressed}"
        )
    rt._pump_active_clear(1.04, world=SimpleNamespace(wx=0.0, wy=0.0, plat_id=1, rope_id=None), frame=SimpleNamespace(shape=(100, 100, 3)))
    if rt._active_clear is None or transport.pressed != frozenset({"i"}):
        raise AssertionError("未到 press_sec 前收尾应继续按住背包键")
    rt._pump_active_clear(1.09, world=SimpleNamespace(wx=0.0, wy=0.0, plat_id=1, rope_id=None), frame=SimpleNamespace(shape=(100, 100, 3)))
    if rt._active_clear is not None or rt._active_clear_phase != "IDLE":
        raise AssertionError("收尾子相位完成后应清空主动消除状态")
    if transport.pressed:
        raise AssertionError(f"收尾完成后不得残留按键: {transport.pressed}")
    if arbiter.desired_keys:
        raise AssertionError(f"收尾完成后不得残留仲裁期望键: {arbiter.desired_keys}")
    return "自动关背包改为非阻塞收起子相位：按住 press_sec 后再抬起并清 EVENT"


def guard_chase_foot_y_and_no_anchor_position() -> str:
    from types import SimpleNamespace

    profile = _profile(
        confirm_frames=1,
        guards=[
            dict(_profile()["guards"][1], strategy="kill_priority"),
        ],
    )
    handler = GuardHandler(profile=profile)
    guard = _guard("guard_heishan", track_id=7, dx=-902.3, dy=134.0)
    guard["bbox"] = (1530.0, 250.0, 1568.0, 398.0)  # h=148 -> 半高 74
    no_anchor_guard = dict(
        guard,
        track_id=8,
        dx=0.0,
        dy=0.0,
        attackable=False,
        gate_reason="no_player_anchor",
        player_source="none",
    )
    no_anchor_world = SimpleNamespace(
        wx=2441.0,
        wy=94.0,
        vx=0.0,
        vy=0.0,
        plat_id=6,
        rope_id=None,
        map_id=211041300,
        monsters=[no_anchor_guard],
        active_guards=[],
    )
    # 只有无锚点占位帧时不得确认锁定、记录世界坐标或请求追击。
    fresh_handler = GuardHandler(profile=profile)
    no_anchor_decision = fresh_handler.update(no_anchor_world, 0.5)
    if (
        no_anchor_decision.active
        or fresh_handler.state != GuardState.IDLE
        or fresh_handler._locked_identity is not None
        or fresh_handler._last_seen_targets
    ):
        raise AssertionError(
            f"no_player_anchor 不得触发锁定/记录 last_seen: "
            f"decision={no_anchor_decision} state={fresh_handler.state} "
            f"lock={fresh_handler._locked_identity} seen={fresh_handler._last_seen_targets}"
        )
    invalid_candidates = fresh_handler._extract_candidates(no_anchor_world)
    if not invalid_candidates or fresh_handler._engage(
        invalid_candidates[0], no_anchor_world, 0.5
    ).active:
        raise AssertionError("_engage 不得接受 no_player_anchor 候选")
    world = SimpleNamespace(
        wx=2441.0,
        wy=94.0,
        vx=0.0,
        vy=0.0,
        plat_id=6,
        rope_id=None,
        map_id=211041300,
        monsters=[guard],
        active_guards=[],
    )
    decision = handler.update(world, 1.0)
    if not decision.active or decision.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"守卫应进入击杀: {decision} / {handler.state}")
    target = decision.target or {}
    if abs(float(target.get("world_y", 0.0)) - 34.0) > 1e-6:
        raise AssertionError(
            f"守卫世界坐标应换算到脚底平台 Y=34: {target}"
        )
    if target.get("position_valid") is not True:
        raise AssertionError(f"有效锚点候选应标 position_valid=True: {target}")
    expected_x = 2441.0 - 902.3
    last_seen_entry = handler._last_seen_targets["guard_heishan"]
    if (
        abs(float(last_seen_entry["world_x"]) - expected_x) > 1e-6
        or abs(float(last_seen_entry["world_y"]) - 34.0) > 1e-6
    ):
        raise AssertionError(
            f"last_seen 应记录脚底世界坐标: {handler._last_seen_targets}"
        )
    if last_seen_entry.get("plat_id") is not None:
        raise AssertionError(
            f"_last_seen 不得误用玩家当前平台: {last_seen_entry}"
        )
    # 无玩家锚点帧：dx/dy=0 只是占位，不能覆盖 last_seen，也不能维持距离 0 锁定。
    world.monsters = [no_anchor_guard]
    decision2 = handler.update(world, 1.1)
    if decision2.state != GuardState.CLEARING:
        raise AssertionError(f"无锚点占位帧应按目标暂失进入 CLEARING: {decision2}")
    last_seen = handler._last_seen_targets["guard_heishan"]
    if (
        abs(float(last_seen["world_x"]) - expected_x) > 1e-6
        or abs(float(last_seen["world_y"]) - 34.0) > 1e-6
    ):
        raise AssertionError(f"无锚点帧不得覆盖 last_seen: {last_seen}")
    rt, _handler2, _transport, _arbiter = _light_guard_runtime(profile)
    rt._trace_combat = lambda *_args, **_kwargs: None
    tick_decision = SimpleNamespace(
        guard=decision2,
        combat=SimpleNamespace(active=False, reason="out_of_range", skill=None),
        request=None,
        safety_request=None,
        reason="guard:engaging_kill:out_of_range",
    )
    rt._tick_guard(None, world, tick_decision, 1.1, 0.016)
    if rt._guard_route_active or rt._navigator.plan is not None:
        raise AssertionError(
            f"无锚点守卫不得发起跨平台追击: active={rt._guard_route_active} plan={rt._navigator.plan}"
        )
    return "守卫世界坐标换算到脚底平台 Y；no_player_anchor 不锁定/不追击；last_seen 不误用玩家平台"


def guard_search_chase_no_goal_fast_exit() -> str:
    from types import SimpleNamespace

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={"enabled": False},
    )

    class _NoGoalPlanner:
        _y_gate = 50.0
        _goal_tol = 24.0

        def __init__(self) -> None:
            self.plan_calls = 0
            from types import SimpleNamespace

            platform = SimpleNamespace(
                plat_id=1,
                is_main=True,
                x_min=900.0,
                x_max=1400.0,
                surface_y_at=lambda x: -84.1,
            )
            self.compiled = SimpleNamespace(
                main_platforms=lambda: (platform,),
                platform=lambda plat_id: platform if int(plat_id) == 1 else None,
            )

        def component_of(self, plat_id):
            del plat_id
            return 1

        def plan(self, world, target):
            del world, target
            self.plan_calls += 1
            return SimpleNamespace(steps=[])

        def plan_to_plat(self, world, plat_id, target_x):
            del world, plat_id, target_x
            self.plan_calls += 1
            return SimpleNamespace(steps=[])

        def stats(self):
            return {"reason": "no_goal"}

    planner = _NoGoalPlanner()
    rt, _handler, _transport, _arbiter = _light_guard_runtime(
        profile, planner=planner
    )
    rt._active_clear_matcher = None
    clock = [0.0]
    rt._clock = lambda: clock[0]
    target = {
        "guard_key": "guard_heishan",
        "world_x": 1284.8,
        "world_y": -84.1,
        "plat_id": None,
        "map_id": 1,
        "seen_at": 0.0,
    }
    if not rt._start_guard_search_chase("guard_heishan", target, 0.0):
        raise AssertionError("最后已知位置搜寻启动失败")
    search_state = rt._active_clear
    if not isinstance(search_state, dict) or not search_state.get("search_only"):
        raise AssertionError(f"应处于 search_only 搜寻态: {search_state}")
    world = SimpleNamespace(
        wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
    )
    frame = SimpleNamespace(shape=(100, 100, 3))
    t = 0.0
    for _ in range(12):
        rt._pump_active_clear(t, world=world, frame=frame)
        if rt._active_clear is None:
            break
        t = round(t + 0.25, 2)
        clock[0] = t
    else:
        raise AssertionError("search_only 遇 no_goal 未快速结束，仍等待 10s 超时")
    if rt._active_clear is not None or rt._active_clear_last_result != "done":
        raise AssertionError(
            f"search_only 快速结束结果错误: active={rt._active_clear} "
            f"result={rt._active_clear_last_result}"
        )
    if t >= 1.01 or planner.plan_calls < 1:
        raise AssertionError(
            f"search_only 应在 1s/3 次内退出: t={t} calls={planner.plan_calls}"
        )
    return "search_only 连续 no_goal 超过短阈值立即结束并恢复巡逻"


def drag_and_click_template_best_score_diagnostics() -> str:
    from types import SimpleNamespace

    import runtime as runtime_mod

    class _LowMatcher:
        def __init__(self, score: float) -> None:
            self.score = float(score)
            self.last_score = None
            self.calls: list[str] = []

        def match(self, frame, template_path, *, threshold=0.75):
            del frame, threshold
            self.calls.append(str(template_path))
            self.last_score = self.score
            return None

    def _run_case(step: dict, score: float, expected_template: str) -> None:
        profile = _profile(
            enabled=True,
            confirm_frames=1,
            active_clear={"enabled": False},
            guards=[
                dict(
                    _profile()["guards"][0],
                    strategy="kill_priority",
                    clear_before_kill=True,
                    post_clear_strategy="kill_priority",
                    clear_steps=[step],
                ),
                _profile()["guards"][1],
            ],
        )
        rt, handler, _transport, _arbiter = _light_guard_runtime(profile)
        matcher = _LowMatcher(score)
        rt._active_clear_matcher = matcher
        rt._active_clear_last_retries = 0
        clock = [0.0]
        rt._clock = lambda: clock[0]
        guard = _guard("guard_shield", track_id=1, dx=80.0)
        handler.update(_world([guard]), 0.0)
        if not rt._maybe_auto_start_active_clear(
            0.0, guard_key="guard_shield", track_id=1
        ):
            raise AssertionError(f"步骤 {step['type']} 启动失败")
        world = SimpleNamespace(
            wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
        )
        frame = SimpleNamespace(shape=(200, 320, 3))
        events: list[tuple] = []
        original_log = runtime_mod._LOG.log_event

        def _spy(level, source, message, **fields):
            events.append((message, dict(fields)))
            return original_log(level, source, message, **fields)

        runtime_mod._LOG.log_event = _spy  # type: ignore[method-assign]
        try:
            clock[0] = 0.0
            rt._pump_active_clear(0.0, world=world, frame=frame)
            clock[0] = 0.12
            rt._pump_active_clear(0.12, world=world, frame=frame)
        finally:
            runtime_mod._LOG.log_event = original_log  # type: ignore[method-assign]
        if expected_template not in matcher.calls:
            raise AssertionError(
                f"{step['type']} 未调用模板匹配 {expected_template}: {matcher.calls}"
            )
        timeout_events = [
            fields
            for message, fields in events
            if message in ("主动消除步骤超时", "主动消除步骤丢弃物品未找到")
        ]
        if not timeout_events:
            raise AssertionError(f"{step['type']} 超时未输出失败日志: {events}")
        fields = timeout_events[-1]
        if fields.get("template") != expected_template:
            raise AssertionError(
                f"{step['type']} 失败日志 template 路径错误: {fields}"
            )
        if abs(float(fields.get("best_score", 0.0)) - score) > 1e-4:
            raise AssertionError(
                f"{step['type']} 失败日志 best_score 未记录匹配分: {fields}"
            )
        if int(fields.get("retries", 0) or 0) < 1:
            raise AssertionError(
                f"{step['type']} 失败日志缺少 retries: {fields}"
            )

    _run_case(
        {
            "type": "click_template",
            "timeout_sec": 0.10,
            "template_path": "tab.png",
            "threshold": 0.75,
            "button": "left",
            "count": 1,
            "offset": [],
        },
        0.37,
        "tab.png",
    )
    _run_case(
        {
            "type": "drag_item_drop",
            "timeout_sec": 0.10,
            "item_template": "item.png",
            "threshold": 0.75,
            "drop_mode": "click",
            "drop_norm_x": 0.8,
            "drop_norm_y": 0.5,
            "drop_offset": [],
            "drag_dx": 180.0,
            "drag_dy": 0.0,
            "popup_delay_sec": 0.05,
            "quantity_popup_template": "",
            "drop_count": 1,
            "confirm_key": "enter",
        },
        0.43,
        "item.png",
    )
    return "click_template/drag_item_drop 匹配失败记录 best_score、模板路径与 retries"


def guard_template_miss_grace_and_kill_hold() -> str:
    from types import SimpleNamespace

    import numpy as np

    from contracts import ObservationPacket, VisionView
    from perception.vision import VisionAdapter

    import brain.guard_handler as gh_mod

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        clear_grace_sec=0.2,
        template_miss_grace_sec=4.0,
        template_hold_min_yolo_score=0.7,
        guards=[
            dict(_profile()["guards"][0], strategy="kill_priority"),
            dict(_profile()["guards"][1], strategy="kill_priority"),
        ],
    )
    handler = GuardHandler(profile=profile)
    guard = _guard("guard_heishan", track_id=5, dx=80.0)
    engaged = handler.update(_world([guard]), 10.0)
    if engaged.state != GuardState.ENGAGING_KILL or not handler.confirmed_guard_keys():
        raise AssertionError(f"前置确认守卫失败: {engaged} / {handler.state}")

    class _GraceRecognizer:
        profile = {
            "template_miss_grace_sec": 4.0,
            "template_hold_min_yolo_score": 0.7,
        }

        def __init__(self, matches):
            self.matches = list(matches)

        def template_matches(self, frame, *, ts, frame_id, now):
            del frame, ts, frame_id, now
            return [dict(item) for item in self.matches]

        def requires_template_confirmation(self, key: str) -> bool:
            return str(key) == "guard_heishan"

    def _yolo_packet(ts: float, cx: float = 680.0, cy: float = 370.0, score: float = 0.86):
        packet = ObservationPacket(ts=float(ts), raw_wx=None, raw_wy=None)
        packet.vision = VisionView(frame_id=1)
        packet.monsters = [
            {
                "cls": 1,
                "name": "黑山老妖",
                "score": float(score),
                "bbox": (cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0),
                "cx": cx,
                "cy": cy,
                "w": 40.0,
                "h": 60.0,
                "obs_ts": float(ts),
                "frame_id": 1,
                "state": "live",
                "is_guard": True,
                "guard_key": "guard_heishan",
                "guard_priority": 50,
                "guard_source": "yolo",
            }
        ]
        return packet

    def _tpl(cx: float, cy: float, ts: float, score: float = 0.92) -> dict:
        return {
            "cls": -1,
            "name": "黑山老妖",
            "score": score,
            "bbox": (cx - 15.0, cy - 20.0, cx + 15.0, cy + 20.0),
            "cx": cx,
            "cy": cy,
            "w": 30.0,
            "h": 40.0,
            "obs_ts": ts,
            "frame_id": 1,
            "state": "live",
            "is_guard": True,
            "guard_key": "guard_heishan",
            "guard_priority": 50,
            "source": "guard_template",
            "template_held": False,
        }

    def _adapter(recognizer, provider):
        adapter = object.__new__(VisionAdapter)
        adapter._guard_recognizer = recognizer  # noqa: SLF001
        adapter._frame_id = 1  # noqa: SLF001
        adapter._clock = lambda: 10.0  # noqa: SLF001
        adapter._dual_confirm_log_at = {}  # noqa: SLF001
        adapter._guard_template_hold_state = {}  # noqa: SLF001
        adapter.set_confirmed_guard_provider(provider)
        return adapter

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rec = _GraceRecognizer([_tpl(680.0, 370.0, 10.1)])
    adapter = _adapter(rec, handler.confirmed_guard_keys)
    packet = _yolo_packet(10.1)
    adapter._append_template_guards(packet, frame)  # noqa: SLF001
    if len([m for m in packet.monsters if m.get("template_confirmed")]) != 1:
        raise AssertionError(f"首次 YOLO+模板应确认守卫: {packet.monsters}")
    # 2Hz 模板扫描连续漏检，但已 ENGAGING_KILL + YOLO 高分且位置连续：4s 宽限内
    # 即使目标随镜头逐步移动累计超过单次门限也应滑动保持不断档（实机 miss 可达 3s+）。
    rec.matches = []
    for ts, cx in (
        (10.5, 684.0),
        (10.9, 672.0),
        (11.3, 632.0),
        (11.7, 592.0),
        (12.1, 552.0),
        (12.5, 512.0),
        (12.9, 472.0),
    ):
        miss_packet = _yolo_packet(ts, cx=cx, score=0.81)
        adapter._append_template_guards(miss_packet, frame)  # noqa: SLF001
        guards = [m for m in miss_packet.monsters if m.get("is_guard")]
        if len(guards) != 1 or not guards[0].get("template_grace"):
            raise AssertionError(
                f"已确认守卫在模板漏检宽限内必须保持: ts={ts} {miss_packet.monsters}"
            )
    # YOLO 位置跳变超动态门限：即使宽限内也不保持。
    far_packet = _yolo_packet(13.3, cx=1000.0, score=0.9)
    adapter._append_template_guards(far_packet, frame)  # noqa: SLF001
    if any(m.get("is_guard") for m in far_packet.monsters):
        raise AssertionError(f"位置不连续不得套用模板漏检宽限: {far_packet.monsters}")
    # 模板与 YOLO 同时消失超过宽限后：YOLO 框被丢弃并进入 CLEARING/离开视野。
    expired_packet = _yolo_packet(14.2, cx=472.0, score=0.86)
    adapter._append_template_guards(expired_packet, frame)  # noqa: SLF001
    if any(m.get("is_guard") for m in expired_packet.monsters):
        raise AssertionError(f"超过模板漏检宽限应丢弃守卫框: {expired_packet.monsters}")
    clearing = handler.update(_world([]), 14.3)
    if clearing.state != GuardState.CLEARING:
        raise AssertionError(f"双重消失后应进入 CLEARING: {clearing} / {handler.state}")
    gone = handler.update(_world([]), 14.7)
    if gone.state != GuardState.IDLE or handler._locked_identity is not None:  # noqa: SLF001
        raise AssertionError(f"超宽限应收尾离开视野: {gone} / {handler.state}")
    # 未确认（无锁定 guard_key）：单 YOLO 无模板仍必须丢弃，不误触发。
    fresh_handler = GuardHandler(profile=profile)
    rec2 = _GraceRecognizer([])
    adapter2 = _adapter(rec2, fresh_handler.confirmed_guard_keys)
    unconfirmed_packet = _yolo_packet(10.2, score=0.95)
    adapter2._append_template_guards(unconfirmed_packet, frame)  # noqa: SLF001
    if any(m.get("is_guard") for m in unconfirmed_packet.monsters):
        raise AssertionError(
            f"未确认状态单 YOLO 无模板仍应丢弃: {unconfirmed_packet.monsters}"
        )

    # 刚施法/out_of_range 短缺失：guard_kill_hold 内不得立即切跨平台追击。
    class _PlannerStub:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, world, target):
            del world, target
            self.calls += 1
            return SimpleNamespace(steps=[SimpleNamespace(action="WALK")])

    planner = _PlannerStub()
    rt, handler2, _transport, _arbiter = _light_guard_runtime(
        profile, planner=planner
    )
    rt._trace_combat = lambda *_args, **_kwargs: None
    g = _guard("guard_shield", track_id=1, dx=80.0)
    d0 = handler2.update(_world([g]), 0.0)
    if d0.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"待测守卫未进入击杀: {d0} / {handler2.state}")
    cast_decision = SimpleNamespace(
        guard=d0,
        combat=SimpleNamespace(active=True, reason="cast_lock", skill="群体治愈"),
        request=None,
        safety_request=None,
        reason="guard:engage_kill:cast_lock",
    )
    rt._tick_guard(None, _world([g]), cast_decision, 0.1, 0.016)
    short_decision = SimpleNamespace(
        guard=d0,
        combat=SimpleNamespace(active=False, reason="out_of_range", skill=None),
        request=None,
        safety_request=None,
        reason="guard:engage_kill:out_of_range",
    )
    rt._tick_guard(None, _world([g]), short_decision, 0.7, 0.016)
    if rt._guard_route_active or planner.calls:
        raise AssertionError(
            f"击杀原地保持窗内不应立即跨平台追击: active={rt._guard_route_active} "
            f"calls={planner.calls}"
        )
    rt._tick_guard(None, _world([g]), short_decision, 1.2, 0.016)
    if not rt._guard_route_active or planner.calls < 1:
        raise AssertionError(
            f"保持窗过期后仍应恢复正常追击: active={rt._guard_route_active} "
            f"calls={planner.calls}"
        )

    # 主动消除完成日志计时口径：确认→移交时长而不是 0.0。
    clear_profile = _profile(
        enabled=True,
        confirm_frames=1,
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="kill_priority",
                clear_before_kill=True,
                post_clear_strategy="kill_priority",
                clear_steps=[
                    {
                        "type": "press_key",
                        "timeout_sec": 2.0,
                        "key": "a",
                        "press_sec": 0.08,
                        "gap_sec": 0.25,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )
    handler3 = GuardHandler(profile=clear_profile)
    handler3.update(_world([g]), 10.0)
    captured: list[tuple[str, dict]] = []
    original_log = gh_mod._LOG.log_event

    def _spy(level, source, event, **fields):
        del level, source
        captured.append((str(event), dict(fields)))
        return None

    gh_mod._LOG.log_event = _spy  # type: ignore[method-assign]
    try:
        handler3.mark_active_clear_done("guard_shield", 1, 13.5)
    finally:
        gh_mod._LOG.log_event = original_log  # type: ignore[method-assign]
    done_logs = [fields for event, fields in captured if event == "守卫已消除"]
    if not done_logs or abs(float(done_logs[0].get("elapsed_sec", 0.0)) - 3.5) > 0.02:
        raise AssertionError(f"守卫已消除 elapsed_sec 口径错误: {done_logs}")
    return (
        "已确认守卫模板漏检宽限保持/过期收尾正确；未确认单 YOLO 仍丢弃；"
        "击杀原地保持窗防抖生效；守卫已消除 elapsed_sec 按流程耗时记录"
    )


def guard_track_relink_and_active_clear_sync() -> str:
    from types import SimpleNamespace

    import brain.guard_handler as gh_mod

    relink_profile = _profile(
        enabled=True,
        confirm_frames=1,
        clear_grace_sec=0.2,
        guards=[
            dict(_profile()["guards"][0], strategy="kill_priority"),
            _profile()["guards"][1],
        ],
    )
    handler = GuardHandler(profile=relink_profile)
    logs: list[tuple[str, dict]] = []
    original_log = gh_mod._LOG.log_event

    def _spy(level, source, event, **fields):
        del level, source
        logs.append((str(event), dict(fields)))
        return None

    gh_mod._LOG.log_event = _spy  # type: ignore[method-assign]
    try:
        guard1 = _guard("guard_shield", track_id=1, dx=80.0)
        guard2 = _guard("guard_shield", track_id=2, dx=90.0)
        d1 = handler.update(_world([guard1]), 0.0)
        if (
            d1.state != GuardState.ENGAGING_KILL
            or handler.locked_track_id != 1
        ):
            raise AssertionError(f"初始锁 track1 异常: {d1} / {handler.state}")
        # 同一 guard_key 直接换新 track_id：应续接当前锁，不进入 CLEARING/重新确认。
        d2 = handler.update(_world([guard2]), 0.1)
        if (
            d2.state != GuardState.ENGAGING_KILL
            or handler.locked_track_id != 2
            or int((d2.target or {}).get("track_id", 0) or 0) != 2
        ):
            raise AssertionError(f"MOT 换 track_id 应续接击杀锁: {d2} / {handler.state}")
        if not any(event == "守卫目标换轨续接" for event, _fields in logs):
            raise AssertionError(f"换轨续接应输出诊断日志: {logs}")
        if any(event == "守卫目标离开视野" for event, _fields in logs):
            raise AssertionError(f"直接换轨不应误报离开视野: {logs}")

        # 主动消除流程：同步新 track_id，离开/重新出现只记录状态转换，收尾用新 track。
        clear_profile = _profile(
            enabled=True,
            confirm_frames=1,
            max_engage_sec=3.0,
            active_clear={"enabled": False},
            guards=[
                dict(
                    _profile()["guards"][0],
                    strategy="kill_priority",
                    clear_before_kill=True,
                    post_clear_strategy="kill_priority",
                    clear_steps=[
                        {
                            "type": "press_key",
                            "timeout_sec": 1.0,
                            "key": "a",
                            "press_sec": 0.08,
                            "gap_sec": 0.25,
                        }
                    ],
                ),
                _profile()["guards"][1],
            ],
        )
        rt, handler2, _transport, _arbiter = _light_guard_runtime(clear_profile)
        rt._active_clear_matcher = None
        rt._active_clear_last_retries = 0
        clock = [0.0]
        rt._clock = lambda: clock[0]
        handler2.update(_world([guard1]), 0.0)
        if not rt._maybe_auto_start_active_clear(
            0.0, guard_key="guard_shield", track_id=1
        ):
            raise AssertionError("主动消除同步用例启动失败")
        state = rt._active_clear
        if not isinstance(state, dict) or state.get("track_id") != 1:
            raise AssertionError(f"主动消除初始 track_id 错误: {state}")
        d_track2 = SimpleNamespace(
            guard=SimpleNamespace(
                active=True,
                guard_key="guard_shield",
                target={"track_id": 2},
            )
        )
        rt._sync_active_clear_guard_tracking(state, d_track2, 0.1)
        if state.get("track_id") != 2:
            raise AssertionError(f"主动消除应续接新 track_id=2: {state}")
        d_absent = SimpleNamespace(
            guard=SimpleNamespace(active=False, guard_key="guard_shield", target=None)
        )
        logs.clear()
        rt._sync_active_clear_guard_tracking(state, d_absent, 0.2)
        if abs(float(state.get("guard_lost_at", 0.0)) - 0.2) > 1e-6:
            raise AssertionError(f"守卫离开视野应记录 guard_lost_at: {state}")
        rt._sync_active_clear_guard_tracking(state, d_absent, 0.3)
        if len([e for e, _ in logs if e == "主动消除期间守卫离开视野"]) != 1:
            raise AssertionError(f"离开视野日志只应记录一次状态转换: {logs}")
        d_track3 = SimpleNamespace(
            guard=SimpleNamespace(
                active=True,
                guard_key="guard_shield",
                target={"track_id": 3},
            )
        )
        rt._sync_active_clear_guard_tracking(state, d_track3, 0.4)
        if state.get("track_id") != 3 or state.get("guard_lost_at") is not None:
            raise AssertionError(f"守卫重新出现应续接 track3 并清 lost: {state}")
        if not any(e == "主动消除守卫目标重新进入视野" for e, _ in logs):
            raise AssertionError(f"重新进入视野应输出状态日志: {logs}")
        rt._finish_active_clear("done", 0.45, release=False)
        if rt._active_clear is not None or rt._active_clear_last_result != "done":
            raise AssertionError(
                f"换轨续接后收尾应正常 done: {rt._active_clear_last_result}"
            )
    finally:
        gh_mod._LOG.log_event = original_log  # type: ignore[method-assign]

    # 换轨后目标真正消失超过宽限期：正常 CLEARING -> IDLE 收尾。
    gone = handler.update(_world([]), 0.2)
    if gone.state not in (GuardState.CLEARING, GuardState.IDLE):
        raise AssertionError(f"目标消失应进入 CLEARING: {gone}")
    gone2 = handler.update(_world([]), 0.6)
    if gone2.state != GuardState.IDLE or handler._locked_identity is not None:
        raise AssertionError(f"超过宽限期应清锁收尾: {gone2} / {handler.state}")
    return "守卫换 track_id 续接不再刷离开/确认；主动消除同步新 track 并正常收尾"


def guard_climb_continue_and_airborne_route() -> str:
    """守卫在爬绳途中接管应继续完成 Navigator 步骤；追击路线在空中/挂绳阶段不得被清空。"""
    from types import SimpleNamespace

    from motion.navigator import NavResult

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        guards=[
            dict(_profile()["guards"][0], strategy="kill_priority"),
            _profile()["guards"][1],
        ],
    )

    class _ClimbNav:
        def __init__(self) -> None:
            self.state = "EXEC"
            self.plan = SimpleNamespace(steps=[SimpleNamespace(action="CLIMB_DOWN")])
            self.step = SimpleNamespace(action="CLIMB_DOWN")
            self.updates = 0
            self._params = {"key_ttl_sec": 0.2}

        def set_plan(self, plan) -> None:
            self.plan = plan

        def current_step(self):
            return self.step if self.plan is not None else None

        def update(self, world, dt, now=None):
            del world, dt, now
            self.updates += 1
            return NavResult("EXEC", ("down",), 0, 1, reason="climb")

        def launch_in_progress(self) -> bool:
            return False

        def reset_transient_state_on_resume(self, now) -> None:
            del now
            self.plan = None

    class _Planner:
        def __init__(self) -> None:
            self.calls = 0

        def plan(self, world, target):
            del world, target
            self.calls += 1
            return SimpleNamespace(steps=[SimpleNamespace(action="DROP")])

    rt, handler, _transport, _arbiter = _light_guard_runtime(profile)
    nav = _ClimbNav()
    rt._navigator = nav
    rt._trace_combat = lambda *_args, **_kwargs: None
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    gd = handler.update(_world([guard]), 0.0)
    if gd.state != GuardState.ENGAGING_KILL:
        raise AssertionError(f"待测守卫未进入击杀: {gd} / {handler.state}")
    rope_world = SimpleNamespace(
        wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=None, rope_id=7
    )
    not_grounded = SimpleNamespace(
        guard=gd,
        combat=SimpleNamespace(active=False, reason="not_grounded", skill=None),
        request=None,
        safety_request=None,
        reason="guard:engage_kill:not_grounded",
    )
    rt._navigator = nav
    rt._tick_guard(None, rope_world, not_grounded, 1.0, 0.016)
    if nav.updates != 1:
        raise AssertionError(
            f"守卫在爬绳/空中接管时应继续推进 Navigator 收尾: updates={nav.updates}"
        )

    # 已生成的跨平台追击路线在 DROP/JUMP 腾空帧必须保持并继续 update。
    planner = _Planner()
    rt._planner = planner
    rt._planner_for = lambda _map_id: planner
    rt._guard_route_active = False
    rt._guard_route_kind = ""
    rt._guard_escape_retry_until = 0.0
    rt._guard_chase_replan_until = 0.0
    rt._guard_kill_hold_until = 0.0
    ground_world = SimpleNamespace(
        wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
    )
    out_of_range = SimpleNamespace(
        guard=gd,
        combat=SimpleNamespace(active=False, reason="out_of_range", skill=None),
        request=None,
        safety_request=None,
        reason="guard:engage_kill:out_of_range",
    )
    rt._tick_guard(None, ground_world, out_of_range, 2.0, 0.016)
    if (
        not rt._guard_route_active
        or rt._guard_route_kind != "chase"
        or planner.calls != 1
        or nav.updates != 2
    ):
        raise AssertionError(
            "应首次生成追击路线并推进 Navigator: "
            f"active={rt._guard_route_active} kind={rt._guard_route_kind} "
            f"plans={planner.calls} updates={nav.updates}"
        )
    nav.state = "EXEC"
    midair_world = SimpleNamespace(
        wx=1000.0, wy=330.0, vx=0.0, vy=140.0, plat_id=None, rope_id=None
    )
    rt._tick_guard(None, midair_world, not_grounded, 2.1, 0.016)
    if (
        not rt._guard_route_active
        or rt._guard_route_kind != "chase"
        or planner.calls != 1
        or nav.updates != 3
    ):
        raise AssertionError(
            "空中/下落帧不得清空并重规划已有追击路线: "
            f"active={rt._guard_route_active} kind={rt._guard_route_kind} "
            f"plans={planner.calls} updates={nav.updates}"
        )
    return "守卫接管爬绳继续 Navigator 收尾；追击路线腾空帧保持不中断、不重复规划"


def guard_chase_replan_throttle() -> str:
    from types import SimpleNamespace

    from motion.navigator import NavResult

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        guards=[
            dict(_profile()["guards"][0], strategy="kill_priority"),
            _profile()["guards"][1],
        ],
    )

    class _Planner:
        def __init__(self) -> None:
            self.plan_calls = 0

        def plan(self, world, target):
            del world, target
            self.plan_calls += 1
            return SimpleNamespace(steps=[SimpleNamespace(action="WALK")])

    class _FinishNav(_BareNav):
        def update(self, world, dt, now=None):
            self.updates += 1
            return NavResult("WALK", (), 0, 0, finished=True, reason="done")

    planner = _Planner()
    rt, handler, _transport, _arbiter = _light_guard_runtime(
        profile, planner=planner
    )
    rt._navigator = _FinishNav()
    rt._trace_combat = lambda *_args, **_kwargs: None
    guard = _guard("guard_shield", track_id=1, dx=300.0)
    handler_decision = handler.update(_world([guard]), 0.0)
    world = SimpleNamespace(
        wx=1000.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
    )
    tick_decision = SimpleNamespace(
        guard=handler_decision,
        combat=SimpleNamespace(active=False, reason="out_of_range", skill=None),
        request=None,
        safety_request=None,
        reason="guard:engage_kill:out_of_range",
    )
    rt._tick_guard(None, world, tick_decision, 1.0, 0.016)
    if planner.plan_calls != 1:
        raise AssertionError(f"首次追击应请求路线: {planner.plan_calls}")
    rt._tick_guard(None, world, tick_decision, 1.1, 0.016)
    if planner.plan_calls != 1:
        raise AssertionError(
            f"0.5s 内不得重复请求跨平台追击路线: {planner.plan_calls}"
        )
    world.vy = 120.0
    rt._tick_guard(None, world, tick_decision, 1.7, 0.016)
    if planner.plan_calls != 1:
        raise AssertionError(
            f"not_grounded 期间不得重复下发追击路线: {planner.plan_calls}"
        )
    world.vy = 0.0
    rt._tick_guard(None, world, tick_decision, 2.2, 0.016)
    if planner.plan_calls != 2:
        raise AssertionError(
            f"冷却结束且落地后应允许再次规划: {planner.plan_calls}"
        )
    return "守卫跨平台追击路线最小 0.5s 重规划冷却且 not_grounded 期间不重复下发"


def move_to_replans_after_nav_failure() -> str:
    from types import SimpleNamespace

    from motion.navigator import EXEC, REPLAN, NavResult

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        max_engage_sec=3.0,
        active_clear={"enabled": False},
        guards=[
            dict(
                _profile()["guards"][0],
                strategy="kill_priority",
                clear_before_kill=True,
                post_clear_strategy="kill_priority",
                clear_steps=[
                    {
                        "type": "move_to",
                        "timeout_sec": 5.0,
                        "targets_by_map": {
                            "1": {
                                "target_plat_id": 1,
                                "target_x": 500.0,
                                "target_y": 300.0,
                                "arrive_tol_px": 20.0,
                            }
                        },
                        "settle_sec": 0.10,
                        "settle_vx_px": 15.0,
                        "settle_vy_px": 25.0,
                    }
                ],
            ),
            _profile()["guards"][1],
        ],
    )

    class _Planner:
        def __init__(self) -> None:
            self.plan_to_plat_calls = 0
            self.note_failure_calls = 0

        def plan_to_plat(self, world, plat_id, target_x):
            self.plan_to_plat_calls += 1
            return SimpleNamespace(steps=[SimpleNamespace(action="ROPE_GRAB")])

        def note_failure(self, step):
            self.note_failure_calls += 1

    class _FlakyNav:
        """模拟抓绳失败/被击退：首次 update 返回 REPLAN 并清空内部路线。"""

        def __init__(self) -> None:
            self.plan = None
            self._fail_once = True
            self.update_calls = 0

        def set_plan(self, plan):
            self.plan = plan

        def release_keys(self):
            pass

        def current_step(self):
            return SimpleNamespace(action="ROPE_GRAB")

        def update(self, world, dt, now=None):
            self.update_calls += 1
            if self._fail_once:
                self._fail_once = False
                self.plan = None
                return NavResult(
                    REPLAN, (), 0, 1, replan=True, reason="rope_grab_failed"
                )
            return NavResult(EXEC, ("right",), 0, 1, reason="exec")

    planner = _Planner()
    nav = _FlakyNav()
    rt, handler, _transport, _arbiter = _light_guard_runtime(
        profile, planner=planner
    )
    rt._navigator = nav
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    guard = _guard("guard_shield", track_id=1, dx=80.0)
    handler.update(_world([guard]), 0.0)
    if not rt._maybe_auto_start_active_clear(
        0.0, guard_key="guard_shield", track_id=1
    ):
        raise AssertionError("导航重规划用例启动失败")
    world = SimpleNamespace(
        wx=0.0, wy=300.0, vx=0.0, vy=0.0, plat_id=1, rope_id=None
    )
    frame = SimpleNamespace(shape=(200, 320, 3))
    rt._pump_active_clear(0.0, world=world, frame=frame)
    if rt._active_clear is None or rt._active_clear.get("step_index") != 0:
        raise AssertionError("抓绳失败返回 REPLAN 后步骤流不应结束")
    if planner.note_failure_calls != 1:
        raise AssertionError(
            f"导航失败边应回写 planner.note_failure: {planner.note_failure_calls}"
        )
    if rt._active_clear.get("step_vars", {}).get("planned") is not False:
        raise AssertionError("REPLAN 后应清空 planned 以触发重新规划")
    rt._pump_active_clear(0.02, world=world, frame=frame)
    if planner.plan_to_plat_calls < 2:
        raise AssertionError(
            f"REPLAN 后应重新调用 planner.plan_to_plat: {planner.plan_to_plat_calls}"
        )
    # 模拟后续到达目标并停稳完成步骤
    world.wx = 500.0
    t = 0.02
    for _ in range(200):
        if rt._active_clear is None:
            break
        t = round(t + 0.02, 4)
        clock[0] = t
        rt._pump_active_clear(t, world=world, frame=frame)
    else:
        raise AssertionError("导航重规划后未能继续到达目标并完成步骤流")
    if rt._active_clear_last_result != "done":
        raise AssertionError(
            f"重规划后步骤流结果错误: {rt._active_clear_last_result}"
        )
    if planner.plan_to_plat_calls < 2 or nav.update_calls < 2:
        raise AssertionError("重规划后未继续调用导航更新")
    return "move_to 遇抓绳失败/击退 REPLAN 自动重规划并继续到目标，不原地停住"


def guard_yolo_template_dual_confirmation() -> str:
    from types import SimpleNamespace

    import numpy as np

    from contracts import ObservationPacket, VisionView
    from perception.guard_recognition import GuardRecognizer
    from perception.vision import VisionAdapter

    profile = _profile(
        enabled=True,
        guards=[
            dict(_profile()["guards"][0]),
            dict(
                _profile()["guards"][1],
                template_paths=["assets/heishan/黑山老妖.png"],
            ),
        ],
    )
    recognizer = GuardRecognizer(profile=profile)
    if not recognizer.requires_template_confirmation("guard_heishan"):
        raise AssertionError("同时配置 YOLO 类别与模板的规则应要求双确认")
    if recognizer.requires_template_confirmation("guard_shield"):
        raise AssertionError("未配置模板的规则不应要求模板确认")

    class _DualRecognizer:
        def __init__(self, matches):
            self.matches = list(matches)

        def template_matches(self, frame, *, ts, frame_id, now):
            del frame, ts, frame_id, now
            return [dict(item) for item in self.matches]

        def requires_template_confirmation(self, key: str) -> bool:
            return str(key) in ("guard_heishan",)

    def _packet(yolo_guard=True):
        packet = ObservationPacket(ts=1.0, raw_wx=None, raw_wy=None)
        packet.vision = VisionView(frame_id=1)
        items = [
            {
                "cls": 0,
                "name": "僵尸",
                "score": 0.9,
                "bbox": (100.0, 300.0, 140.0, 380.0),
                "cx": 120.0,
                "cy": 340.0,
                "w": 40.0,
                "h": 80.0,
                "obs_ts": 1.0,
                "frame_id": 1,
                "state": "live",
            }
        ]
        if yolo_guard:
            items.append(
                {
                    "cls": 1,
                    "name": "黑山老妖",
                    "score": 0.81,
                    "bbox": (300.0, 260.0, 380.0, 380.0),
                    "cx": 340.0,
                    "cy": 320.0,
                    "w": 80.0,
                    "h": 120.0,
                    "obs_ts": 1.0,
                    "frame_id": 1,
                    "state": "live",
                    "is_guard": True,
                    "guard_key": "guard_heishan",
                    "guard_priority": 50,
                    "guard_source": "yolo",
                }
            )
        packet.monsters = items
        return packet

    def _template(cx: float, cy: float, *, held: bool = False) -> dict:
        return {
            "cls": -1,
            "name": "黑山老妖",
            "score": 0.93,
            "bbox": (cx - 20.0, cy - 28.0, cx + 20.0, cy + 28.0),
            "cx": cx,
            "cy": cy,
            "w": 40.0,
            "h": 57.0,
            "obs_ts": 1.0,
            "frame_id": 1,
            "state": "live",
            "is_guard": True,
            "guard_key": "guard_heishan",
            "guard_priority": 50,
            "source": "guard_template",
            "template_held": held,
        }

    def _adapter(matches):
        adapter = object.__new__(VisionAdapter)
        adapter._guard_recognizer = _DualRecognizer(matches)  # noqa: SLF001
        adapter._frame_id = 1  # noqa: SLF001
        adapter._clock = lambda: 10.0  # noqa: SLF001
        adapter._dual_confirm_log_at = {}  # noqa: SLF001
        return adapter

    # template_held 容差动态收紧且硬上限 <=80px：旧 140/160 会误配对不同位置目标。
    probe_item = {
        "bbox": (300.0, 260.0, 380.0, 380.0),
        "w": 80.0,
        "h": 120.0,
        "cx": 340.0,
        "cy": 320.0,
    }
    # held: min(80, max(32, 0.6*120)) = 72
    if not VisionAdapter._template_confirms_item(
        {"bbox": (452.0, 290.0, 492.0, 347.0), "template_held": True}, probe_item
    ):
        raise AssertionError("template_held 在动态容差边界内应确认")
    if VisionAdapter._template_confirms_item(
        {"bbox": (452.5, 290.0, 492.5, 347.0), "template_held": True}, probe_item
    ):
        raise AssertionError("template_held 超出动态容差应拒绝")
    if VisionAdapter._template_confirms_item(
        {"bbox": (470.0, 290.0, 510.0, 347.0), "template_held": True}, probe_item
    ):
        raise AssertionError("template_held 旧 140px 级错位配对应被拒绝（<=80px）")
    # fresh: min(48, max(20, 0.35*120)) = 42
    if not VisionAdapter._template_confirms_item(
        {"bbox": (422.0, 290.0, 462.0, 347.0), "template_held": False}, probe_item
    ):
        raise AssertionError("新鲜模板在动态容差边界内应确认")
    if VisionAdapter._template_confirms_item(
        {"bbox": (423.0, 290.0, 463.0, 347.0), "template_held": False}, probe_item
    ):
        raise AssertionError("新鲜模板超出动态容差应拒绝")

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # 只有 YOLO 命中、无模板确认：丢弃守卫框，只保留普通怪。
    packet = _packet()
    _adapter([])._append_template_guards(packet, frame)
    if [m["guard_key"] for m in packet.monsters if m.get("is_guard")]:
        raise AssertionError(f"无模板确认的 YOLO 守卫应被过滤: {packet.monsters}")
    if len(packet.monsters) != 1:
        raise AssertionError(f"普通怪不应被过滤: {packet.monsters}")
    # 模板命中但位置不在同一目标（远离 YOLO 框）：仍不确认，且模板不单独建守卫。
    packet = _packet()
    _adapter([_template(40.0, 60.0)])._append_template_guards(packet, frame)
    if [m["guard_key"] for m in packet.monsters if m.get("is_guard")]:
        raise AssertionError(f"模板与 YOLO 位置不匹配不应确认守卫: {packet.monsters}")
    # 模板与 YOLO 同目标：双确认通过，只保留一个守卫框，并限频记录命中详情。
    import perception.vision as vision_mod

    captured_logs: list[tuple[str, dict]] = []
    original_log_event = vision_mod._VISION_LOG.log_event

    def _spy_log(level, source, event, **fields):
        del level, source
        captured_logs.append((str(event), dict(fields)))
        return None

    vision_mod._VISION_LOG.log_event = _spy_log  # type: ignore[method-assign]
    try:
        log_clock = [10.0]
        adapter = _adapter([_template(340.0, 318.0)])
        adapter._clock = lambda: log_clock[0]  # noqa: SLF001
        packet = _packet()
        adapter._append_template_guards(packet, frame)
        adapter._append_template_guards(_packet(), frame)
        if len(captured_logs) != 1:
            raise AssertionError(
                f"双确认日志应 1s 限频，不应每帧刷屏: {captured_logs}"
            )
        event, fields = captured_logs[0]
        if event != "守卫双确认命中" or fields.get("guard_key") != "guard_heishan":
            raise AssertionError(f"双确认日志字段/事件错误: {captured_logs}")
        for key in ("yolo_score", "template_score", "template_held", "confirmed"):
            if key not in fields:
                raise AssertionError(f"双确认日志缺少字段 {key}: {fields}")
        if fields.get("confirmed") is not True or fields.get("template_held") is not False:
            raise AssertionError(f"双确认命中字段值错误: {fields}")
        log_clock[0] = 11.1
        adapter._append_template_guards(_packet(), frame)
        if len(captured_logs) != 2:
            raise AssertionError(f"限频窗口过期后应重新记录: {captured_logs}")
    finally:
        vision_mod._VISION_LOG.log_event = original_log_event  # type: ignore[method-assign]
    guards = [m for m in packet.monsters if m.get("is_guard")]
    if len(guards) != 1 or guards[0].get("guard_key") != "guard_heishan":
        raise AssertionError(f"YOLO+模板同目标应确认唯一守卫: {packet.monsters}")
    if guards[0].get("template_confirmed") is not True:
        raise AssertionError(f"确认通过的守卫应标记 template_confirmed: {guards[0]}")
    # 模板独有命中（无 YOLO 框）：双确认规则不得单独创建守卫目标。
    packet = _packet(yolo_guard=False)
    _adapter([_template(340.0, 318.0)])._append_template_guards(packet, frame)
    if [m["guard_key"] for m in packet.monsters if m.get("is_guard")]:
        raise AssertionError(f"模板单独命中不得绕过 YOLO 确认: {packet.monsters}")
    # 未配置模板的规则仍按 YOLO 单确认放行。
    packet = _packet(yolo_guard=False)
    packet.monsters.append(
        {
            "cls": 30,
            "name": "谢尔德",
            "score": 0.9,
            "bbox": (300.0, 300.0, 340.0, 380.0),
            "cx": 320.0,
            "cy": 340.0,
            "w": 40.0,
            "h": 80.0,
            "obs_ts": 1.0,
            "frame_id": 1,
            "state": "live",
            "is_guard": True,
            "guard_key": "guard_shield",
            "guard_priority": 100,
            "guard_source": "yolo",
        }
    )
    _adapter([])._append_template_guards(packet, frame)
    if len([m for m in packet.monsters if m.get("guard_key") == "guard_shield"]) != 1:
        raise AssertionError(f"无模板规则不应被双确认过滤: {packet.monsters}")
    return "同时配置 YOLO 与模板的守卫规则必须同目标双确认；模板单独命中不触发守卫"


def unicode_template_path_matching() -> str:
    import tempfile

    import cv2
    import numpy as np

    from perception.guard_recognition import ActiveClearTemplateMatcher

    rng = np.random.default_rng(7)
    template = rng.integers(0, 255, (18, 26), dtype=np.uint8)
    frame = np.zeros((80, 120), dtype=np.uint8)
    frame[30:48, 50:76] = template
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "其他_中文模板.png"
        encoded = cv2.imencode(".png", template)[1]
        path.write_bytes(encoded.tobytes())
        matcher = ActiveClearTemplateMatcher()
        hit = matcher.match(frame, str(path), threshold=0.9)
    if hit is None:
        raise AssertionError("中文/Unicode 路径模板应能正常加载并匹配")
    if abs(hit["cx"] - 63.0) > 1.0 or abs(hit["cy"] - 39.0) > 1.0:
        raise AssertionError(f"Unicode 模板匹配中心错误: {hit}")
    if matcher.match(frame, str(path) + ".missing", threshold=0.9) is not None:
        raise AssertionError("缺失模板应静默返回 None")
    return "中文/Unicode 路径模板通过 imdecode 正常加载匹配（修复点击模板不命中问题）"


def test_guard_clear_steps_payload() -> str:
    from types import SimpleNamespace

    from ui_tools.commands import UICommand

    profile = _profile(
        enabled=True,
        confirm_frames=1,
        active_clear={"enabled": False},
    )

    class _Matcher:
        def match(self, frame, template_path, *, threshold=0.75):
            if frame is None or str(template_path) != "click.png":
                return None
            return {
                "score": 0.95,
                "bbox": (10.0, 20.0, 30.0, 40.0),
                "cx": 20.0,
                "cy": 30.0,
                "w": 20.0,
                "h": 20.0,
            }

    rt, _handler, transport, _arbiter = _light_guard_runtime(profile)
    rt._active_clear_matcher = _Matcher()
    rt._active_clear_last_retries = 0
    clock = [0.0]
    rt._clock = lambda: clock[0]
    payload_steps = [
        {
            "type": "click_template",
            "timeout_sec": 2.0,
            "template_path": "click.png",
            "threshold": 0.75,
            "button": "left",
            "count": 1,
            "offset": [],
        },
        {
            "type": "press_key",
            "timeout_sec": 2.0,
            "key": "enter",
            "press_sec": 0.08,
            "gap_sec": 0.25,
        },
    ]
    rt._handle_command(
        UICommand(
            "test_guard_clear",
            {"guard_key": "manual_rule", "clear_steps": payload_steps},
        )
    )
    if (
        rt._active_clear is None
        or rt._active_clear.get("mode") != "steps"
        or rt._active_clear.get("source") != "manual"
        or rt._active_clear.get("guard_key") != "manual_rule"
    ):
        raise AssertionError(f"测试指令应按载荷步骤流启动: {rt._active_clear}")
    world = SimpleNamespace(wx=0.0, wy=0.0, plat_id=1, rope_id=None)
    frame = SimpleNamespace(shape=(200, 320, 3))
    t = 0.0
    for _ in range(120):
        if rt._active_clear is None:
            break
        t = round(t + 0.02, 4)
        clock[0] = t
        rt._pump_active_clear(t, world=world, frame=frame)
    else:
        raise AssertionError("测试步骤流未在限定步数内完成")
    if (
        rt._active_clear_last_result != "done"
        or ("click", "left", 1) not in transport.mouse_events
        or frozenset({"enter"}) not in transport.key_history
    ):
        raise AssertionError(
            f"测试步骤流未完整执行: result={rt._active_clear_last_result} "
            f"mouse={transport.mouse_events} keys={transport.key_history}"
        )
    return "test_guard_clear 载荷步骤流手动测试可独立于已保存规则完整执行"


def guard_search_precheck_skips_stale_and_unreachable() -> str:
    """guard_chase 搜寻前置校验：过期目标/无平台/异连通分量直接跳过并记录原因。"""
    from types import SimpleNamespace

    import runtime as runtime_mod

    profile = _profile(enabled=True, confirm_frames=1, active_clear={"enabled": False})
    rt, _handler, _transport, _arbiter = _light_guard_runtime(
        profile, planner=_guard_search_planner_stub(-84.1, x_min=900.0, x_max=1400.0)
    )
    rt._active_clear_matcher = None
    clock = [20.0]
    rt._clock = lambda: clock[0]
    events: list[tuple] = []
    original_log = runtime_mod._LOG.log_event

    def _spy(level, source, message, **fields):
        events.append((message, dict(fields)))
        return original_log(level, source, message, **fields)

    runtime_mod._LOG.log_event = _spy
    try:
        # 1) 实机 234339：seen_age_sec=17.68s 已过期 → 直接跳过，不启动 active_clear
        stale = {
            "guard_key": "guard_heishan",
            "world_x": 1350.0,
            "world_y": -84.1,
            "plat_id": None,
            "map_id": 1,
            "seen_at": 20.0 - 17.68,
        }
        if rt._start_guard_search_chase("guard_heishan", stale, 20.0):
            raise AssertionError("过期目标不应发起搜寻")
        if rt._active_clear is not None:
            raise AssertionError("过期目标不应进入 active_clear 流程")
        stale_logs = [f for m, f in events if m == "跳过守卫搜寻：最后已知位置已过期"]
        if (
            not stale_logs
            or stale_logs[-1].get("reason") != "target_stale"
            or abs(float(stale_logs[-1].get("seen_age_sec", 0.0)) - 17.68) > 0.01
        ):
            raise AssertionError(f"过期跳过缺少明确日志原因: {events}")

        # 2) 目标坐标落不到任何主平台（y 偏离平台表面超过 y_gate=50）
        off_platform = {
            "guard_key": "guard_heishan",
            "world_x": 1300.0,
            "world_y": 400.0,
            "plat_id": None,
            "map_id": 1,
            "seen_at": 20.0,
        }
        if rt._start_guard_search_chase("guard_heishan", off_platform, 20.0):
            raise AssertionError("无有效平台目标不应发起搜寻")
        if rt._active_clear is not None:
            raise AssertionError("无有效平台目标不应进入 active_clear 流程")
        no_plat = [f for m, f in events if m == "跳过守卫搜寻：目标坐标无有效可达平台"]
        if not no_plat or no_plat[-1].get("reason") != "no_platform":
            raise AssertionError(f"无平台跳过缺少明确日志原因: {events}")

        # 3) 目标平台存在但与当前所站平台不连通 → 同样跳过
        class _SplitComponentPlanner:
            _y_gate = 50.0
            _goal_tol = 24.0

            def __init__(self) -> None:
                platform = SimpleNamespace(
                    plat_id=1,
                    is_main=True,
                    x_min=900.0,
                    x_max=1400.0,
                    surface_y_at=lambda x: -84.1,
                )
                self.compiled = SimpleNamespace(
                    main_platforms=lambda: (platform,),
                    platform=lambda pid: platform if int(pid) == 1 else None,
                )

            def component_of(self, plat_id):
                return 2 if int(plat_id or 0) == 2 else 1

        rt._planner = _SplitComponentPlanner()
        rt._planner_for = lambda _map_id: rt._planner
        rt._engine.latest_snapshot = lambda: SimpleNamespace(
            world=_world([], wx=1000.0, plat_id=2)
        )
        split = {
            "guard_key": "guard_heishan",
            "world_x": 1300.0,
            "world_y": -84.1,
            "plat_id": None,
            "map_id": 1,
            "seen_at": 20.0,
        }
        if rt._start_guard_search_chase("guard_heishan", split, 20.0):
            raise AssertionError("异连通分量目标不应发起搜寻")
        diff_logs = [f for m, f in events if m == "跳过守卫搜寻：目标坐标无有效可达平台"]
        if not diff_logs or diff_logs[-1].get("reason") != "different_component":
            raise AssertionError(f"连通分量跳过缺少明确日志原因: {events}")
    finally:
        runtime_mod._LOG.log_event = original_log
    return "seen_age 超限 / 无平台 / 异分量均直接跳过搜寻并记录原因，不进入 move_to 空规划"


TESTS = (
    ("confirm_clear", confirm_and_clear_grace),
    ("multi_priority", multi_guard_priority_lock),
    ("timeout_downgrade", timeout_downgrade_and_cooldown),
    ("evade_reposition", evade_requires_reposition),
    ("clearing_evade_hysteresis", clearing_replay_and_evade_hysteresis),
    ("reset_after_takeover", reset_after_takeover),
    ("disabled_snapshot", disabled_and_active_guards_snapshot),
    ("config_reload", config_validation_and_reload),
    ("potion_budget", potion_preserves_guard_budget),
    ("combat_mobility", combat_guard_focus_and_mobility),
    ("brain_priority", brain_priority_and_safety_yield),
    ("perception_fusion", perception_and_fusion_metadata),
    ("template_hold_mot", template_guard_hold_and_mot_semantics),
    ("template_reload", template_reload_auto_matcher),
    ("guard_profile_ext", guard_profile_rope_and_active_clear_validation),
    ("safe_rope_evade", safe_rope_evade_route_hold_and_reset),
    ("active_clear", active_clear_sequence_cooldown_and_interrupt),
    ("runtime_override", runtime_override_resets_guard),
    ("workflow_config", active_clear_workflow_config_validation),
    ("workflow_handover", guard_mark_active_clear_done_handover),
    ("guard_clear_done_sticky", guard_clear_done_sticky_across_track_loss),
    ("guard_clear_mark_expires", guard_clear_mark_expires_after_absent),
    ("guard_last_seen_chase", guard_last_seen_pending_chase_after_lock_cleared),
    ("guard_search_chase", guard_search_chase_after_handover),
    ("arbiter_mouse", arbiter_safety_mouse_channels),
    ("workflow_state_machine", active_clear_workflow_state_machine),
    ("clear_steps_config", clear_steps_config_validation),
    ("attack_timeout_fail", attack_timeout_fail_cooldown_guard),
    ("attack_timeout_handover", attack_timeout_handover_guard),
    ("clear_steps_simple", clear_steps_simple_click_press_handover),
    ("clear_steps_complex", clear_steps_complex_move_drag_attack),
    ("clear_steps_override", clear_steps_drag_override_forces_mouse_up),
    ("active_clear_close_inventory", active_clear_inventory_close_nonblocking),
    ("test_guard_clear_payload", test_guard_clear_steps_payload),
    ("guard_chase_foot_y", guard_chase_foot_y_and_no_anchor_position),
    ("guard_search_no_goal", guard_search_chase_no_goal_fast_exit),
    ("guard_search_precheck", guard_search_precheck_skips_stale_and_unreachable),
    ("guard_drag_best_score", drag_and_click_template_best_score_diagnostics),
    ("guard_chase_throttle", guard_chase_replan_throttle),
    ("guard_climb_air_route", guard_climb_continue_and_airborne_route),
    ("guard_dual_confirm", guard_yolo_template_dual_confirmation),
    ("guard_template_grace", guard_template_miss_grace_and_kill_hold),
    ("guard_track_relink", guard_track_relink_and_active_clear_sync),
    ("unicode_template_path", unicode_template_path_matching),
    ("move_to_replan", move_to_replans_after_nav_failure),
)


def main() -> int:
    failed = 0
    for name, fn in TESTS:
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    print(f"RESULT {len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
