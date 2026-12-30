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
    if real["enabled"] is not False or not real["guards"]:
        raise AssertionError("真实 guard_profile.json 应默认关闭并提供占位规则")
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
    if potion.owner == "Guard" or potion.safety_request is None:
        raise AssertionError(f"低血吃药时守卫必须立即让位: {potion}")
    if potion.request is not None and potion.request.keys:
        raise AssertionError(f"吃药当帧守卫/战斗不应继续发按键: {potion.request}")
    if handler.state != GuardState.IDLE:
        raise AssertionError(f"吃药让位应清守卫残留状态: {handler.state}")
    safety.mode = "stop"
    stopped = brain.update(world, 1.2)
    if stopped.owner != "Safety":
        raise AssertionError(f"Safety 必须高于 Guard: {stopped}")
    safety.mode = "ok"
    re_enter = brain.update(world, 1.3)
    if re_enter.owner != "Guard":
        raise AssertionError(f"安全解除后守卫应重新确认并接管: {re_enter}")
    return "Brain 优先级 Safety > Guard > Combat；低血吃药让位释放按键后恢复重确认"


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
    try:
        runtime._paused = False
        runtime._running = True
        runtime._tick(packet)
        if handler.state != GuardState.ENGAGING_KILL:
            raise AssertionError(f"守卫激活应接管: {handler.state}")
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


TESTS = (
    ("confirm_clear", confirm_and_clear_grace),
    ("multi_priority", multi_guard_priority_lock),
    ("timeout_downgrade", timeout_downgrade_and_cooldown),
    ("evade_reposition", evade_requires_reposition),
    ("reset_after_takeover", reset_after_takeover),
    ("disabled_snapshot", disabled_and_active_guards_snapshot),
    ("config_reload", config_validation_and_reload),
    ("combat_mobility", combat_guard_focus_and_mobility),
    ("brain_priority", brain_priority_and_safety_yield),
    ("perception_fusion", perception_and_fusion_metadata),
    ("runtime_override", runtime_override_resets_guard),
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
