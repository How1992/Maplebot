"""T4.5 Combat / Brain 自检：四级抢占、选技、硬直锁、交还重置、禁攻门禁，全部离线。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.combat_self_test

不依赖游戏实机、不加载 ONNX、不碰硬件；WorldState 用合成数据构造。
"""

from __future__ import annotations

import argparse
import ast
import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.combat import Combat, CombatDecision, load_combat_params, normalize_intent_kind
from brain.skills import SkillBook, SkillSpec, best_aoe_stand
from contracts import COMBAT, WorldState
from motion.navigator import Navigator


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


def _profile(*, safety=False, event=False, combat=True) -> dict:
    return {
        "brain": {
            "safety_enabled": safety,
            "event_enabled": event,
            "combat_enabled": combat,
            "handover_reset_nav": True,
        },
        "combat": {
            "stand_max_vy_px": 40.0,
            "min_targets": 1,
            "hold_attack_sec": 0.1,
            "lock_hold_sec": 0.15,
            "chase_budget_sec": 1.2,
            "chase_abort_cooldown_sec": 2.0,
            "chase_range_px": 320.0,
            "chase_dy_min_px": -35.0,
            "chase_dy_max_px": 65.0,
            "key_ttl_sec": 0.15,
            "aoe_scan_step_px": 10.0,
            "aoe_scan_radius_px": 200.0,
            "cast_lock_poll_sec": 0.016,
            "skills": [
                {
                    "name": "normal",
                    "key": "ctrl",
                    "mode": "single_only",
                    "reach_x_px": 120.0,
                    "behind_x_px": 20.0,
                    "reach_y_up_px": 80.0,
                    "reach_y_down_px": 60.0,
                    "cast_lock_ms": 300.0,
                    "cooldown_ms": 0.0,
                    "priority": 10,
                    "aoe_min_targets": 1,
                },
                {
                    "name": "aoe",
                    "key": "x",
                    "mode": "aoe_only",
                    "reach_x_px": 200.0,
                    "behind_x_px": 40.0,
                    "reach_y_up_px": 120.0,
                    "reach_y_down_px": 90.0,
                    "cast_lock_ms": 600.0,
                    "cooldown_ms": 4000.0,
                    "priority": 30,
                    "aoe_min_targets": 3,
                },
            ],
        },
    }


def _monster(dx: float, dy: float = 0.0, *, attackable: bool = True, track_id: int = 1, score: float = 0.9) -> dict:
    return {
        "track_id": track_id,
        "cls": 0,
        "name": "mob",
        "score": score,
        "bbox": (0.0, 0.0, 1.0, 1.0),
        "cx": 600.0 + dx,
        "cy": 400.0 - dy,
        "dx": dx,
        "dy": dy,
        "side": "front" if dx > 0 else "back",
        "height": "level",
        "distance": abs(dx),
        "obs_ts": 1.0,
        "frame_id": 1,
        "obs_age": 0.02,
        "misses": 0,
        "is_fresh": attackable,
        "extrapolated": not attackable,
        "bridged": False,
        "attackable": attackable,
        "gate_reason": "" if attackable else "extrapolated",
        "player_source": "yolo",
        "facing": "right",
    }


def _world(monsters=(), *, plat_id: int | None = 1, rope_id: int | None = None, vy: float = 0.0) -> WorldState:
    return WorldState(
        wx=1000.0,
        wy=500.0,
        vx=0.0,
        vy=vy,
        eff_x=1000.0,
        plat_id=plat_id,
        rope_id=rope_id,
        monsters=list(monsters),
    )


def _combat(*, profile: dict | None = None, face_lock=None) -> Combat:
    data = profile or _profile()
    params = {
        key: float(value)
        for key, value in data["combat"].items()
        if isinstance(value, (int, float))
    }
    # 老测试夹具未显式配置聚怪：默认关闭，保持既有行为断言稳定。
    params["clustering"] = {"enabled": False}
    if isinstance(data["combat"].get("blind_recast"), dict):
        params["blind_recast"] = dict(data["combat"]["blind_recast"])
    return Combat(
        skills=SkillBook.from_profile(data),
        params=params,
        face_lock=face_lock,
    )


def _brain(*, profile: dict | None = None, face_lock=None) -> Brain:
    data = profile or _profile()
    return Brain(combat=_combat(profile=data, face_lock=face_lock), profile=data)


# ---------------------------------------------------------------------------
# 四级抢占
# ---------------------------------------------------------------------------


class _StubLayer:
    """Safety / Event 的测试替身：按设定返回 active。"""

    def __init__(self, active: bool, key: str = "f1") -> None:
        self._active = active
        self._key = key
        self.calls = 0

    def update(self, world, now, dt):
        self.calls += 1
        return (self._active, None, "stub") if not self._active else (True, None, "stub")


def safety_overrides_all() -> str:
    profile = _profile(safety=True, event=True)
    brain = Brain(combat=_combat(profile=profile), profile=profile, safety=_StubLayer(True), event=_StubLayer(True))
    decision = brain.update(_world([_monster(100.0)]), 1.0)
    if decision.owner != "Safety":
        raise AssertionError(f"Safety 必须最高优先: {decision.owner}")
    return "Safety > Event > Combat"


def event_overrides_combat() -> str:
    profile = _profile(safety=True, event=True)
    brain = Brain(combat=_combat(profile=profile), profile=profile, safety=_StubLayer(False), event=_StubLayer(True))
    decision = brain.update(_world([_monster(100.0)]), 1.0)
    if decision.owner != "Event":
        raise AssertionError(f"Safety 不活跃时应由 Event 掌权: {decision.owner}")
    return "Safety 关闭 -> Event 掌权"


def combat_overrides_patrol() -> str:
    profile = _profile(safety=True, event=True)
    brain = Brain(combat=_combat(profile=profile), profile=profile, safety=_StubLayer(False), event=_StubLayer(False))
    decision = brain.update(_world([_monster(100.0)]), 1.0)
    if decision.owner != "Combat":
        raise AssertionError(f"应轮到 Combat: {decision.owner}")
    if decision.request is None or decision.request.priority != COMBAT:
        raise AssertionError(f"Combat 必须提交 COMBAT 优先级: {decision.request}")
    return "Safety/Event 关闭 -> Combat 掌权（priority=COMBAT）"


def nav_busy_blocks_combat() -> str:
    """寻路跳跃/爬绳执行中不得被 Combat 插队；站稳后恢复抢占（蓝图 T4.5）。"""
    brain = _brain()
    world = _world([_monster(100.0)])
    blocked = brain.update(world, 1.0, nav_busy=True)
    if blocked.owner != "Patrol":
        raise AssertionError(f"nav_busy=True 时 Combat 不得插队，实际 {blocked.owner}")
    allowed = brain.update(world, 1.01, nav_busy=False)
    if allowed.owner != "Combat":
        raise AssertionError(f"nav_busy=False 时应允许 Combat 抢占，实际 {allowed.owner}")
    return "nav_busy=True 时 Combat 让位 Patrol，站稳后恢复抢占"


def patrol_when_no_target() -> str:
    brain = _brain()
    decision = brain.update(_world([]), 1.0)
    if decision.owner != "Patrol":
        raise AssertionError(f"无目标必须交还 Patrol: {decision.owner}")
    return "无目标 -> Patrol"


def handover_from_combat() -> str:
    brain = _brain()
    first = brain.update(_world([_monster(100.0)]), 1.0)
    if first.owner != "Combat":
        raise AssertionError("首帧应抢占")
    # 目标消失且超过 hold 宽限 -> 交还
    second = brain.update(_world([]), 1.0 + 0.3)
    if second.owner != "Patrol":
        raise AssertionError(f"应交还 Patrol: {second.owner}")
    if second.handover_from != "Combat":
        raise AssertionError(f"必须报告 handover_from=Combat: {second.handover_from}")
    return "Combat 结束 -> handover_from=Combat"


# ---------------------------------------------------------------------------
# 站姿与门禁
# ---------------------------------------------------------------------------


def grounded_gate() -> str:
    combat = _combat()
    cases = [
        (dict(plat_id=None), "空中"),
        (dict(rope_id=0), "挂绳"),
        (dict(vy=120.0), "下落"),
    ]
    for kwargs, label in cases:
        decision = combat.update(_world([_monster(100.0)], **kwargs), 1.0)
        if decision.active:
            raise AssertionError(f"{label} 时严禁出招: {decision.reason}")
        if decision.reason != "not_grounded":
            raise AssertionError(f"{label} 原因应为 not_grounded: {decision.reason}")
    ok = combat.update(_world([_monster(100.0)]), 1.0)
    if not ok.active:
        raise AssertionError("站稳且有目标时应出招")
    return "空中/挂绳/下落全部拦截，站稳放行"


def no_attackable_no_cast() -> str:
    combat = _combat()
    decision = combat.update(_world([_monster(100.0, attackable=False)]), 1.0)
    if decision.active or decision.request is not None:
        raise AssertionError(f"禁攻目标不得出招: {decision}")
    return "attackable=False -> 不出招"


# ---------------------------------------------------------------------------
# 选技：单体 / AoE / 冷却
# ---------------------------------------------------------------------------


def single_skill() -> str:
    combat = _combat()
    decision = combat.update(_world([_monster(100.0)]), 1.0)
    if not decision.active or decision.skill != "normal":
        raise AssertionError(f"单只怪应选单体技能: {decision}")
    if decision.request.keys != ("ctrl",):
        raise AssertionError(f"技能键位错误: {decision.request.keys}")
    return f"1 只怪 -> {decision.skill} key={decision.request.keys}"


def aoe_skill() -> str:
    combat = _combat()
    targets = [_monster(100.0, track_id=1), _monster(110.0, track_id=2), _monster(120.0, track_id=3)]
    decision = combat.update(_world(targets), 1.0)
    if not decision.active or decision.skill != "aoe":
        raise AssertionError(f"3 只怪在 AoE 框内应选 AoE: {decision}")
    if decision.request.keys != ("x",):
        raise AssertionError(f"AoE 键位错误: {decision.request.keys}")
    return "3 只怪 -> aoe（priority 更高）"


def aoe_below_threshold() -> str:
    combat = _combat()
    targets = [_monster(100.0, track_id=1), _monster(110.0, track_id=2)]
    decision = combat.update(_world(targets), 1.0)
    if not decision.active or decision.skill != "normal":
        raise AssertionError(f"2 只怪未达 AoE 阈值应回退单体: {decision}")
    return "2 只怪 -> 回退 normal（aoe_min_targets=3）"


def cooldown_blocks() -> str:
    combat = _combat()
    targets = [_monster(100.0, track_id=i) for i in range(1, 4)]
    first = combat.update(_world(targets), 1.0)
    if first.skill != "aoe":
        raise AssertionError("首帧应放 AoE")
    # 冷却中且仍在硬直：不重复放
    second = combat.update(_world(targets), 1.0 + 0.1)
    if second.request is not None:
        raise AssertionError(f"硬直窗内不得重复出招: {second}")
    # 硬直结束后 AoE 仍在冷却：回退单体
    third = combat.update(_world(targets), 1.0 + 0.7)
    if third.skill != "normal":
        raise AssertionError(f"AoE 冷却中应回退单体: {third.skill}")
    return "AoE 4000ms 冷却 -> 回退 normal"


# ---------------------------------------------------------------------------
# 硬直锁与朝向
# ---------------------------------------------------------------------------


def cast_lock_blocks_movement() -> str:
    combat = _combat()
    decision = combat.update(_world([_monster(100.0)]), 1.0)
    if decision.request is None:
        raise AssertionError("首帧应出招")
    locked = combat.update(_world([_monster(100.0)]), 1.0 + 0.1)
    if not locked.active:
        raise AssertionError("硬直期间仍应掌权（防止 NAV 插队）")
    if locked.request is not None:
        raise AssertionError(f"硬直期间不得提交任何移动/技能键: {locked.request}")
    if not locked.cast_locked:
        raise AssertionError("硬直窗标记缺失")
    return "硬直窗内 active=True 但零键位（锁移动）"


def cast_lock_locks_facing() -> str:
    locks: list[tuple[str, float]] = []
    combat = _combat(face_lock=lambda facing, duration: locks.append((facing, duration)))
    combat.update(_world([_monster(100.0)]), 1.0)
    if not locks:
        raise AssertionError("出招时必须锁朝向")
    if locks[0][0] != "right":
        raise AssertionError(f"目标在右侧应锁 right: {locks[0]}")
    if locks[0][1] <= 0:
        raise AssertionError(f"锁定时长必须为正: {locks[0]}")
    # 目标在左侧（仍在 behind_x 容差内）
    combat2 = _combat(face_lock=lambda facing, duration: locks.append((facing, duration)))
    combat2.update(_world([_monster(-10.0)]), 1.0)
    if locks[-1][0] != "left":
        raise AssertionError(f"目标在左侧应锁 left: {locks[-1]}")
    return f"右侧锁 right / 左侧锁 left（时长 {locks[0][1] * 1000:.0f}ms）"


def face_lock_failure_does_not_block() -> str:
    def _boom(facing, duration):
        raise RuntimeError("CV 不可用")

    combat = _combat(face_lock=_boom)
    decision = combat.update(_world([_monster(100.0)]), 1.0)
    if decision.request is None:
        raise AssertionError("锁朝向失败不得阻断出招")
    return "锁朝向异常时仍正常出招"


# ---------------------------------------------------------------------------
# hold-attack / 追怪 / AoE 站位
# ---------------------------------------------------------------------------


def hold_attack_grace() -> str:
    profile = _profile()
    profile["combat"]["hold_attack_sec"] = 0.65
    combat = _combat(profile=profile)
    combat.update(_world([_monster(100.0)]), 1.0)
    # 受击闪白期目标短暂全部消失：先在前摇锁(300ms)内保持掌权，不得交还 Patrol。
    during_lock = combat.update(_world([]), 1.0 + 0.05)
    if not during_lock.active or during_lock.reason != "cast_lock":
        raise AssertionError(f"前摇期间即使目标闪白消失也必须保持掌权: {during_lock}")
    # 前摇锁结束且没有任何近期存活/闪白线索：不得无条件拖满 hold_attack_sec，立即交还。
    no_clue = combat.update(_world([]), 1.0 + 0.35)
    if no_clue.active or no_clue.reason != "no_target":
        raise AssertionError(f"前摇结束后无线索应提前交还 Patrol: {no_clue}")

    # 有近期闪白线索：保留 hold_attack_empty 等待目标恢复，恢复后立即继续出招。
    combat2 = _combat(profile=profile)
    combat2.update(_world([_monster(100.0)]), 1.0)
    clue = combat2.update(_world([_monster(100.0, attackable=False)]), 1.25)
    if not clue.active or clue.reason != "cast_lock":
        raise AssertionError(f"前摇内闪白线索帧仍应保持硬锁: {clue}")
    held = combat2.update(_world([]), 1.35)
    if not held.active or held.reason != "hold_attack_empty":
        raise AssertionError(f"锁后仍有近期线索时应在 hold 窗内继续等待: {held}")
    resumed = combat2.update(_world([_monster(100.0)]), 1.40)
    if not resumed.active or resumed.request is None or "cast" not in resumed.reason:
        raise AssertionError(f"宽限内目标恢复应继续出招: {resumed}")
    expired = combat2.update(_world([]), 1.40 + 0.65 + 0.05)
    if expired.active:
        raise AssertionError(f"超过宽限应交还: {expired}")
    return "前摇内保持；锁后无线索立即交还；有近期线索保留 hold 窗并在恢复后继续出招"


def chase_moves_toward_target() -> str:
    combat = _combat()
    # 200px：超出单体技能框（reach_x=120）但仍在 chase_range（320）内。
    decision = combat.update(_world([_monster(200.0)]), 1.0)
    if not decision.active or decision.reason != "chase":
        raise AssertionError(f"超出技能框但可追击时应追怪: {decision}")
    if decision.request.keys != ("right",):
        raise AssertionError(f"追怪方向错误: {decision.request.keys}")
    return "目标 200px -> 提交 right 追怪"


def chase_budget_exhausted() -> str:
    combat = _combat()
    now = 1.0
    for _ in range(100):
        combat.update(_world([_monster(200.0)]), now)
        now += 0.02
    after = combat.update(_world([_monster(200.0)]), now)
    if after.active:
        raise AssertionError(f"预算耗尽应放弃追击: {after}")
    return "chase_budget_sec 耗尽 -> 放弃并进入冷却"


def aoe_stand_scan() -> str:
    book = SkillBook.from_profile(_profile())
    aoe = book.get("aoe")
    from world.monster_fusion import MonsterTarget

    targets = [
        MonsterTarget.from_dict(_monster(100.0, track_id=1)),
        MonsterTarget.from_dict(_monster(150.0, track_id=2)),
        MonsterTarget.from_dict(_monster(190.0, track_id=3)),
        MonsterTarget.from_dict(_monster(300.0, track_id=4)),
    ]
    stand = best_aoe_stand(targets, aoe.box, 600.0, step_px=10.0, radius_px=200.0)
    if stand.count < 4:
        raise AssertionError(f"最优站位应覆盖 4 只: {stand}")
    if abs(stand.x - 700.0) > 10.0:
        raise AssertionError(f"最优站位应靠近 700: {stand.x}")
    return f"站位扫描 -> x={stand.x:.0f} 覆盖 {stand.count} 只"


# ---------------------------------------------------------------------------
# 交还重置
# ---------------------------------------------------------------------------


def handover_resets_navigator() -> str:
    from contracts import RoutePlan, RouteStep

    navigator = Navigator(
        params={
            "align_stop_px": 6.0,
            "climb_align_px": 8.0,
            "align_vx_stop_px": 12.0,
            "align_tap_px": 24.0,
            "tap_press_sec": 0.03,
            "tap_release_sec": 0.045,
            "runup_px": 60.0,
            "jump_hold_sec": 0.06,
            "down_hold_sec": 0.08,
            "inertia_vx_floor_px": 120.0,
            "grab_window_px": 18.0,
            "cresting_top_px": 24.0,
            "cresting_bottom_px": 8.0,
            "cresting_dx_px": 4.0,
            "settle_vx_px": 15.0,
            "settle_frames": 3,
            "wall_stuck_px": 5,
            "wall_window_sec": 0.5,
            "wall_reverse_sec": 0.2,
            "stuck_jump_wait_sec": 0.6,
            "watchdog_sec": 0.9,
            "walk_stall_sec": 2.5,
            "progress_px": 6,
            "step_timeout_sec": 10.0,
            "replan_cooldown_sec": 0.3,
            "arrive_px": 14,
            "key_ttl_sec": 0.2,
        }
    )
    step = RouteStep(
        action="WALK",
        src_plat_id=1,
        dst_plat_id=1,
        src_x=1000.0,
        src_y=500.0,
        dst_x=1200.0,
        dst_y=500.0,
    )
    navigator.set_plan(RoutePlan(steps=[step]))
    if navigator.plan is None:
        raise AssertionError("应先设置路线")
    navigator.reset_transient_state_on_resume(12.5)
    if navigator.plan is not None or navigator.current_step() is not None:
        raise AssertionError("交还后必须丢弃旧 RouteStep（禁止续走旧路线）")
    if navigator.state != "IDLE":
        raise AssertionError(f"交还后应回到 IDLE: {navigator.state}")
    if navigator._now != 12.5:  # noqa: SLF001
        raise AssertionError(f"时间基准必须续接外部 now（不归零）: {navigator._now}")  # noqa: SLF001
    return "清 plan/ctx、回 IDLE、时间基准续接"


def combat_reset_clears_state() -> str:
    combat = _combat()
    combat.update(_world([_monster(100.0)]), 1.0)
    if not combat.cast_locked:
        raise AssertionError("出招后应处于硬直")
    combat.reset()
    if combat.cast_locked:
        raise AssertionError("reset 必须清前摇锁")
    if combat.cooldown_remaining(1.0 + 0.1):
        raise AssertionError("reset 必须清冷却")
    return "reset 清前摇锁 / 冷却 / 锁定"


def cast_locked_expires() -> str:
    """cast_locked 只读属性在硬直窗过期后必须回到 False（不能首次出招后永远 True）。"""
    combat = _combat()
    combat.update(_world([_monster(100.0)]), 1.0)
    if not combat.cast_locked or not combat.is_cast_locked(1.1):
        raise AssertionError("出招后硬直窗内应判为锁定")
    combat.update(_world([]), 1.4)  # 300ms 硬直窗已过期
    if combat.cast_locked or combat.is_cast_locked(1.4):
        raise AssertionError("硬直窗过期后不得继续报 True")
    return "出招 300ms 后 cast_locked / is_cast_locked 均回到 False"


def release_keeps_cooldown() -> str:
    """Combat 交还 Patrol 只清瞬态：技能冷却必须保留，否则交还当帧就能再放。"""
    profile = _profile()
    profile["combat"]["skills"][0]["cooldown_ms"] = 1500.0
    brain = _brain(profile=profile)
    combat = brain.combat
    target = _monster(100.0)
    first = brain.update(_world([target]), 1.0)
    if not first.is_combat or first.combat is None or first.combat.skill != "normal":
        raise AssertionError(f"首帧应放 normal: {first}")
    handed = brain.update(_world([]), 1.3)
    if handed.owner != "Patrol" or handed.handover_from != "Combat":
        raise AssertionError(f"应正常交还 Patrol: {handed}")
    if "normal" not in combat.cooldown_remaining(1.3):
        raise AssertionError(f"交还不能清技能冷却: {combat.cooldown_remaining(1.3)}")
    again = brain.update(_world([target]), 1.4)
    if again.is_combat and again.combat is not None and again.combat.skill == "normal":
        raise AssertionError(f"冷却未结束不得立刻再放 normal: {again}")
    return "交还 Patrol 后技能冷却仍生效，冷却内不重复出招"


def release_keeps_cast_lock() -> str:
    """交还 Patrol 不得清前摇锁与最近出招时刻（单帧抖动后仍按硬直窗处理）。"""
    brain = _brain()
    target = _monster(100.0)
    first = brain.update(_world([target]), 1.0)
    if not first.is_combat or first.combat is None or first.combat.skill != "normal":
        raise AssertionError(f"首帧应放 normal: {first}")
    # 硬直窗内（1.05 < 1.3）被 nav_busy 抖动交还 Patrol
    preempted = brain.update(_world([target]), 1.05, nav_busy=True)
    if preempted.owner != "Patrol" or preempted.handover_from != "Combat":
        raise AssertionError(f"nav_busy 应让位 Patrol: {preempted}")
    if not brain.combat.is_cast_locked(1.05):
        raise AssertionError("交还 Patrol 不得清前摇锁")
    back = brain.update(_world([target]), 1.1)
    if back.owner != "Combat" or back.reason != "combat:cast_lock":
        raise AssertionError(f"硬直窗内回到 Combat 应仍处硬直锁: {back}")
    if back.combat is None or back.combat.request is not None:
        raise AssertionError(f"硬直窗内不得提交按键: {back}")
    return "交还 Patrol 保留前摇锁，硬直窗内回到 Combat 仍锁键"


def release_keeps_chase_abort() -> str:
    """追怪预算耗尽后的中止冷却不因交还 Patrol 被清空（否则下一帧又贴墙抽搐）。"""
    brain = _brain()
    target = _monster(200.0)
    now = 1.0
    aborted_at = None
    for _ in range(200):
        decision = brain.update(_world([target]), now)
        if not decision.is_combat:
            aborted_at = now
            break
        now += 0.02
    if aborted_at is None:
        raise AssertionError("追怪预算应耗尽")
    cooling = brain.update(_world([target]), aborted_at + 0.02)
    if cooling.is_combat:
        raise AssertionError(f"追怪中止冷却内不得立刻重启追击: {cooling}")
    resumed = brain.update(_world([target]), aborted_at + 2.05)
    if not resumed.is_combat or resumed.reason != "combat:chase":
        raise AssertionError(f"冷却结束后应恢复追击: {resumed}")
    return "追怪预算耗尽交还 Patrol 后中止冷却保留，到期恢复追击"


def chase_aligned_holds_still() -> str:
    """异层目标（当前平台无同层怪）不再原地等待/跨层追，交还 Patrol 继续巡逻。"""
    combat = _combat()
    decision = combat.update(_world([_monster(0.0, 100.0)]), 1.0)
    if decision.active or decision.reason != "out_of_range":
        raise AssertionError(f"异层 dx=0 目标应交还 Patrol: {decision}")
    return "异层 dx=0 目标 -> out_of_range 交还 Patrol（同层目标由技能框处理）"


def aoe_stand_bounds() -> str:
    """站位扫描必须受当前平台边界钳位，不得把最优点算到平台外。"""
    from world.monster_fusion import MonsterTarget

    book = SkillBook.from_profile(_profile())
    aoe = book.get("aoe")
    targets = [
        MonsterTarget.from_dict(_monster(250.0, track_id=1)),
        MonsterTarget.from_dict(_monster(270.0, track_id=2)),
        MonsterTarget.from_dict(_monster(290.0, track_id=3)),
    ]
    free = best_aoe_stand(targets, aoe.box, 600.0, step_px=10.0, radius_px=200.0)
    if free.count != 3 or abs(free.x - 690.0) > 1e-6:
        raise AssertionError(f"无边界约束时应走到 690 覆盖 3 只: {free}")
    bounded = best_aoe_stand(
        targets, aoe.box, 600.0, step_px=10.0, radius_px=200.0, x_min=600.0, x_max=660.0
    )
    if bounded.x > 660.0 or bounded.x < 600.0:
        raise AssertionError(f"最优站位越出平台边界: {bounded}")
    if bounded.count != 1:
        raise AssertionError(f"钳位在 [600,660] 内应只覆盖 1 只: {bounded}")
    return f"平台 [600,660] 钳位 -> x={bounded.x:.0f} 覆盖 {bounded.count} 只"


def aoe_stand_turn_facing() -> str:
    """扫描线同时评估转身朝左/朝右：原地转身即可覆盖更多目标，不必白走一段。"""
    from world.monster_fusion import MonsterTarget

    book = SkillBook.from_profile(_profile())
    aoe = book.get("aoe")
    targets = [
        MonsterTarget.from_dict(_monster(-200.0, track_id=1)),
        MonsterTarget.from_dict(_monster(-180.0, track_id=2)),
        MonsterTarget.from_dict(_monster(-160.0, track_id=3)),
    ]
    stand = best_aoe_stand(targets, aoe.box, 600.0, step_px=10.0, radius_px=200.0)
    if stand.count != 3:
        raise AssertionError(f"转身朝左应能覆盖 3 只: {stand}")
    if abs(stand.x - 600.0) > 1e-6:
        raise AssertionError(f"最优站位应是原地转身（x=600），实际 {stand.x}")
    if stand.facing != "left":
        raise AssertionError(f"最优站位应携带朝向 left: {stand}")
    return f"原地转身覆盖 {stand.count} 只（x={stand.x:.0f}, facing={stand.facing}）"


def aoe_turn_to_best_facing() -> str:
    """非对称 AoE 框：到站后最优朝向与当前朝向不一致时先转身再出招。"""
    profile = _profile()
    profile["combat"]["skills"] = [
        {
            "name": "aoe",
            "key": "x",
            "mode": "aoe_only",
            "reach_x_px": 200.0,
            "behind_x_px": 40.0,
            "reach_y_up_px": 120.0,
            "reach_y_down_px": 90.0,
            "cast_lock_ms": 300.0,
            "cooldown_ms": 0.0,
            "priority": 10,
            "aoe_min_targets": 2,
        }
    ]
    combat = _combat(profile=profile)
    targets = [_monster(-150.0, track_id=1), _monster(20.0, track_id=2)]
    turn = combat.update(_world(targets), 1.0)
    if not turn.active or turn.reason != "aoe_turn_left":
        raise AssertionError(f"到站后应转身朝左覆盖 2 只: {turn}")
    if turn.request is None or tuple(turn.request.keys) != ("left",):
        raise AssertionError(f"转身键应为 left: {turn.request}")
    turned = [dict(item, facing="left", side="front") for item in targets]
    cast = combat.update(_world(turned), 1.1)
    if not cast.active or cast.reason != "cast:aoe" or cast.request is None:
        raise AssertionError(f"朝向对齐后应直接放 AoE（不再朝最近目标反向转身）: {cast}")
    if tuple(cast.request.keys) != ("x",):
        raise AssertionError(f"AoE 键位错误: {cast.request}")
    return "到站转身 left；对齐后直接 cast:aoe"


def clustering_early_exit_clears_transient() -> str:
    """_cluster_lure 的 no_ready_aoe / teleport_guard / disabled 早退分支必须清理瞬态。"""
    from world.targeting import ClusterParams

    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(
        _cluster_params(enabled=True, min_cluster_size=3, use_teleport=False)
    )
    targets = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    targets_mt = [
        _cluster_mt(250.0, track_id=1),
        _cluster_mt(300.0, track_id=2),
        _cluster_mt(350.0, track_id=3),
    ]
    world = _world(targets)

    def _assert_cleared(label: str) -> None:
        if (
            combat._cluster_lure_started_at != 0.0  # noqa: SLF001
            or combat._cluster_lure_stand_x != 0.0  # noqa: SLF001
            or combat._cluster_lure_player_cx != 0.0  # noqa: SLF001
            or combat._cluster_lure_target_ids != ()  # noqa: SLF001
            or combat._cluster_world_x is not None  # noqa: SLF001
        ):
            raise AssertionError(
                f"{label} 早退应清理聚怪瞬态: started={combat._cluster_lure_started_at} "  # noqa: SLF001
                f"stand_x={combat._cluster_lure_stand_x} world_x={combat._cluster_world_x}"  # noqa: SLF001
            )

    first = combat.update(world, 1.0)
    if first.reason != "cluster_lure" or combat._cluster_lure_started_at <= 0.0:  # noqa: SLF001
        raise AssertionError(f"应进入聚怪走位并记录起始快照: {first}")
    # 1) no_ready_aoe：AoE 全在冷却时早退清瞬态
    combat._cooldowns["aoe"] = 100.0  # noqa: SLF001
    combat.update(world, 1.05)
    if combat._cluster_diag_reason != "no_ready_aoe":  # noqa: SLF001
        raise AssertionError(f"应命中 no_ready_aoe 分支: {combat._cluster_diag_reason}")  # noqa: SLF001
    _assert_cleared("no_ready_aoe")
    # 2) teleport_guard：瞬移执行/评估窗内早退清瞬态
    combat._cooldowns["aoe"] = 0.0  # noqa: SLF001
    rearmed = combat._cluster_lure(world, targets_mt, 1.1)  # noqa: SLF001
    if rearmed is None or combat._cluster_lure_started_at <= 0.0:  # noqa: SLF001
        raise AssertionError("瞬移分支用例前应重新进入聚怪走位")
    combat._teleport_active = True  # noqa: SLF001
    if combat._cluster_lure(world, targets_mt, 1.15) is not None:  # noqa: SLF001
        raise AssertionError("瞬移保护窗内不应发起聚怪")
    if combat._cluster_diag_reason != "teleport_guard":  # noqa: SLF001
        raise AssertionError(f"应命中 teleport_guard 分支: {combat._cluster_diag_reason}")  # noqa: SLF001
    _assert_cleared("teleport_guard")
    combat._teleport_active = False  # noqa: SLF001
    # 3) disabled：聚怪被禁用时早退清瞬态
    again = combat._cluster_lure(world, targets_mt, 1.2)  # noqa: SLF001
    if again is None or combat._cluster_lure_started_at <= 0.0:  # noqa: SLF001
        raise AssertionError("disabled 分支用例前应重新进入聚怪走位")
    combat._cluster_params = ClusterParams.disabled()  # noqa: SLF001
    if combat._cluster_lure(world, targets_mt, 1.25) is not None:  # noqa: SLF001
        raise AssertionError("聚怪禁用后不应发起聚怪")
    if combat._cluster_diag_reason != "disabled":  # noqa: SLF001
        raise AssertionError(f"应命中 disabled 分支: {combat._cluster_diag_reason}")  # noqa: SLF001
    _assert_cleared("disabled")
    return "no_ready_aoe / teleport_guard / disabled 早退均清空聚怪瞬态（started_at/锁点/目标快照）"


def aoe_reposition_edge_margin() -> str:
    """AoE 走位扫描需按 clustering.edge_margin_px 钳位，不得走到平台边缘贴边。"""
    targets = [
        _monster(330.0, track_id=1),
        _monster(350.0, track_id=2),
        _monster(360.0, track_id=3),
        _monster(380.0, track_id=4),
    ]

    def make(margin: float):
        combat = _combat()
        combat.set_platform_bounds(lambda plat_id: (900.0, 1200.0) if plat_id == 1 else None)
        combat.set_clustering_params(_cluster_params(enabled=False, edge_margin_px=margin))
        return combat

    # 无边距：最优站位落在画面 x=780（世界 1180，距平台右缘仅 20px）
    raw = make(0.0).update(_world(targets), 1.0)
    if raw.reason != "aoe_reposition" or raw.aoe_stand_x is None or abs(raw.aoe_stand_x - 780.0) > 1e-6:
        raise AssertionError(f"无边距时最优站位应到 780 贴边: {raw}")
    # edge_margin_px=36（与 _cluster_stand 同口径）：安全区世界 [936,1164]→画面 [536,764]，
    # 站位被钳到 <=764；此组目标在 760 仍可覆盖 3 只（门槛）→ 走位但不得贴边。
    margined = make(36.0).update(_world(targets), 1.0)
    if margined.reason != "aoe_reposition" or margined.aoe_stand_x is None:
        raise AssertionError(f"安全区内仍达标时应继续走位: {margined}")
    if margined.aoe_stand_x > 764.0 + 1e-6 or abs(margined.aoe_stand_x - 760.0) > 1e-6:
        raise AssertionError(f"站位应被安全边距钳到 760（<=764）: {margined.aoe_stand_x}")
    # 只有贴边（800）才能覆盖 3 只时：安全边距内不达标，不得发起贴边走位。
    edge_only = [
        _monster(360.0, track_id=1),
        _monster(380.0, track_id=2),
        _monster(400.0, track_id=3),
    ]
    blocked = make(36.0).update(_world(edge_only), 1.0)
    if blocked.reason == "aoe_reposition":
        raise AssertionError(f"安全边距内无法达标时不得再贴边走位: {blocked}")
    return "无安全边距最优 780；edge_margin_px=36 时钳到 760，贴边才达标则改常规决策"


def edge_knockback_guard() -> str:
    """贴边接战保护：211041400 绳3 顶落 P3 左沿（距左沿 62px），右侧怪不接战。"""
    data = _profile()
    data["combat"]["edge_knockback_margin_px"] = 160.0
    combat = _combat(profile=data)
    combat.set_platform_bounds(lambda plat_id: (1310.0, 2200.0) if plat_id == 3 else None)

    def world(wx: float, monsters):
        return WorldState(
            wx=wx,
            wy=-386.0,
            vx=0.0,
            vy=0.0,
            eff_x=wx,
            plat_id=3,
            rope_id=None,
            monsters=list(monsters),
        )

    # 绳顶落点 x=1372：距 P3 左沿 62px < 160px；怪在右侧（dx>0，受击被推向左）
    # → 贴边不接战，交给 Patrol 沿路点走离边缘。
    near_edge = combat.update(world(1372.0, [_monster(48.0, track_id=1)]), 1.0)
    if near_edge.active or near_edge.reason != "edge_guard_blocked":
        raise AssertionError(f"绳顶贴边有右侧怪时应贴边拒战优先交还: {near_edge}")
    if not combat.edge_guard_blocking(1.0):
        raise AssertionError("贴边拒战后应暴露 edge_guard_blocking 供 Patrol 解除清怪空等")
    if combat.edge_guard_blocking(1.5):
        raise AssertionError("贴边拒战标记应在 max_age 后过期")
    # 实机 00:55:41：贴左沿时左侧怪（dx=-46）本来是「击退朝台内」允许出招，
    # 但右侧仍有怪会被 AoE 命中/贴上来碰人，把角色往左推下台。只要存在右侧
    # 危险怪，本轮整体不接战（不是只过滤那一只右侧怪）。
    mixed = combat.update(
        world(1376.0, [_monster(-46.0, track_id=1), _monster(48.0, track_id=2)]), 1.0
    )
    if mixed.active or mixed.reason != "edge_guard_blocked":
        raise AssertionError(f"左侧怪可打但右侧还有危险怪时应整体不接战: {mixed}")
    # 同站位怪在左侧（受击被推向右=台内）：允许立即接战/转身。
    left_monster = combat.update(world(1372.0, [_monster(-15.0, track_id=2)]), 1.0)
    if not left_monster.active:
        raise AssertionError(f"怪在左侧、击退方向朝台内时应允许接战: {left_monster}")
    # 走离边缘到距左沿 160px 处（=== 安全边距）：解除限制正常出招（左右都有怪也可打）。
    safe = combat.update(
        world(1470.0, [_monster(-46.0, track_id=1), _monster(48.0, track_id=2)]), 1.0
    )
    if not safe.active or not safe.reason.startswith("cast"):
        raise AssertionError(f"走离安全边距后应恢复接战: {safe}")

    # 窄平台（宽 170）：边距按半宽收紧到 85px，站在平台中点仍可正常出招，
    # 不会被「两边都小于边距」卡成永不进攻。
    narrow = _combat(profile=data)
    narrow.set_platform_bounds(lambda plat_id: (0.0, 170.0) if plat_id == 3 else None)
    narrow_world = WorldState(
        wx=85.0,
        wy=-386.0,
        vx=0.0,
        vy=0.0,
        eff_x=85.0,
        plat_id=3,
        rope_id=None,
        monsters=[_monster(40.0, track_id=1)],
    )
    narrow_decision = narrow.update(narrow_world, 1.0)
    if not narrow_decision.active or not narrow_decision.reason.startswith("cast"):
        raise AssertionError(f"窄平台站在中点应仍可接战: {narrow_decision}")

    # aoe_reposition 走位扫描同样叠加击退安全边距（关闭聚怪时也不贴边）。
    aoe_targets = [
        _monster(330.0, track_id=1),
        _monster(350.0, track_id=2),
        _monster(360.0, track_id=3),
        _monster(380.0, track_id=4),
    ]
    aoe_combat = _combat(profile=data)
    aoe_combat.set_platform_bounds(lambda plat_id: (900.0, 1200.0) if plat_id == 1 else None)
    aoe_combat.set_clustering_params(_cluster_params(enabled=False, edge_margin_px=36.0))
    blocked = aoe_combat.update(_world(aoe_targets), 1.0)
    if blocked.reason == "aoe_reposition":
        raise AssertionError(f"击退安全边距内不得发起贴边 AoE 走位: {blocked}")
    return "绳顶 P3 x=1372 右侧怪/混合两侧怪均不接战、走离 160px 后恢复；窄平台按半宽；aoe 走位同受约束"


def edge_guard_priority_handover() -> str:
    """贴边拒战优先交还 Patrol：压过 hold_attack/flash/teleport_eval，cast_lock 内仍不动。"""
    data = _profile()
    data["combat"]["edge_knockback_margin_px"] = 160.0
    data["combat"]["hold_attack_sec"] = 0.8
    bounds_box = [(0.0, 2000.0)]
    combat = _combat(profile=data)
    combat.set_platform_bounds(
        lambda plat_id: bounds_box[0] if plat_id == 1 else None
    )

    # 1) 安全区（平台宽 2000，wx=1000 居中）正常出招进入前摇 cast_lock。
    cast = combat.update(_world([_monster(15.0, track_id=1)]), 1.0)
    if not cast.active or not cast.reason.startswith("cast:"):
        raise AssertionError(f"安全区应正常出招: {cast}")
    # 2) 前摇硬锁内（cast_lock 300ms）平台变窄到左沿余量 100px<160，出现同层右侧怪：
    #    硬锁不可打断，仍保持 cast_lock。
    bounds_box[0] = (900.0, 1200.0)
    locked = combat.update(_world([_monster(15.0, track_id=1)]), 1.05)
    if not locked.active or locked.reason != "cast_lock":
        raise AssertionError(f"前摇硬锁内贴边拒战仍应保持 cast_lock: {locked}")
    # 3) 前摇结束但仍在 hold_attack 窗内（1.4-1.0=0.4 < hold 0.8）：必须立即
    #    edge_guard_blocked 交还，而不是 hold_attack_empty 原地罚站。
    handed = combat.update(_world([_monster(15.0, track_id=1)]), 1.4)
    if handed.active or handed.reason != "edge_guard_blocked":
        raise AssertionError(
            f"hold_attack 窗内贴边拒战应优先交还 edge_guard_blocked: {handed}"
        )
    if not combat.edge_guard_blocking(1.4):
        raise AssertionError("edge_guard_blocked 应刷新贴边拒战时刻")

    # 4) teleport_eval 窗内同样优先交还：先远距瞬移，按键结束后评估窗内贴边拒战。
    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    eval_box = [(0.0, 2000.0)]
    tp_data = _profile()
    tp_data["combat"]["edge_knockback_margin_px"] = 160.0
    tp = _combat(profile=tp_data)
    tp.set_platform_bounds(lambda plat_id: eval_box[0] if plat_id == 1 else None)
    tp.set_teleport_config(tp_cfg)
    tp.set_teleport_available(True)
    far = _monster(300.0, track_id=7)
    launched = tp.update(_world([far]), 1.1)
    if launched.reason != "combat:teleport":
        raise AssertionError(f"远距应触发瞬移: {launched}")
    # 1.17 按键结束开启 teleport_eval 窗；此时平台收窄到左沿余量 100px<160，
    # 右侧怪成为贴边威胁 → 下一帧必须 edge_guard_blocked 而不是 teleport_eval。
    tp.update(_world([far]), 1.17)
    if not tp._in_teleport_eval(1.19):  # noqa: SLF001
        raise AssertionError("瞬移按键结束后应处于 teleport_eval 评估窗")
    eval_box[0] = (900.0, 1250.0)
    eval_blocked = tp.update(_world([far]), 1.19)
    if eval_blocked.active or eval_blocked.reason != "edge_guard_blocked":
        raise AssertionError(
            f"teleport_eval 窗内贴边拒战应优先交还 edge_guard_blocked: {eval_blocked}"
        )
    return "贴边拒战优先交还：cast_lock 内保持不动；hold_attack/teleport_eval 窗内返回 edge_guard_blocked(active=False)"


def nav_rooted_blocks_teleport() -> str:
    """nav_rooted（含 grab_runup 助跑）期间严禁发起战斗瞬移。"""
    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_teleport_config(tp_cfg)
    combat.set_teleport_available(True)
    far = _monster(300.0, track_id=7)
    combat.set_nav_rooted(True)
    blocked = combat.update(_world([far]), 1.0)
    if blocked.reason == "combat:teleport":
        raise AssertionError(f"nav_rooted 期间不得发起战斗瞬移: {blocked}")
    if getattr(combat, "_teleport_active", False):
        raise AssertionError("nav_rooted 期间不得进入瞬移按键相位")
    if blocked.request is not None and tuple(blocked.request.keys) == ("right", "e"):
        raise AssertionError(f"nav_rooted 期间不得提交瞬移键: {blocked.request}")
    # 直接入口校验：即使绕过上层走位门禁，_teleport_toward 自身也拒绝发起瞬移。
    from world.monster_fusion import MonsterTarget

    combat._teleport_diag_reason = ""  # noqa: SLF001
    direct = combat._teleport_toward(  # noqa: SLF001
        _world([far]), 300.0, 1.0, target=MonsterTarget.from_dict(far), skill="normal"
    )
    if direct is not None or combat._teleport_diag_reason != "nav_rooted":  # noqa: SLF001
        raise AssertionError(
            f"nav_rooted 时 _teleport_toward 应直接拒绝: {direct} diag={combat._teleport_diag_reason}"  # noqa: SLF001
        )
    # 解除 nav_rooted 后同条件应恢复可瞬移（冷却未被错误消耗）。
    combat.set_nav_rooted(False)
    allowed = combat.update(_world([far]), 1.05)
    if allowed.reason != "combat:teleport":
        raise AssertionError(f"解除 nav_rooted 后应恢复瞬移: {allowed}")
    return "nav_rooted=True 时战斗瞬移被拦截（diag=nav_rooted），解除后恢复可瞬移"


def patrol_cross_platform_edge_blocked() -> str:
    """Patrol 贴边拒战遇跨平台下一航点：优先同平台靠内航点，否则跳过清怪等待离台。"""
    from brain.patrol import Patrol, Waypoint, load_patrol_params

    params = load_patrol_params()
    params["hotspot"] = {"enabled": False}
    params["same_platform_clear_guard"] = True
    params["platform_clear_max_wait_sec"] = 3.5
    world = WorldState(
        wx=1674.0,
        wy=94.0,
        vx=0.0,
        vy=0.0,
        eff_x=1674.0,
        plat_id=5,
        rope_id=None,
        monsters=[
            {
                "attackable": True,
                "name": "僵尸",
                "dx": -103.0,
                "dy": 0.0,
                "obs_age": 0.01,
                "misses": 0,
            }
        ],
    )

    def bounds(plat_id: int):
        if int(plat_id) == 5:
            return (-40.0, 1760.0)
        if int(plat_id) == 6:
            return (1760.0, 2380.0)
        return None

    # 1) 跨平台下一航点 + 同平台存在更靠台内的备选航点 → 切到该备选航点。
    patrol = Patrol(
        [
            Waypoint(x=1672.0, plat_id=5),
            Waypoint(x=2289.0, plat_id=6),
            Waypoint(x=1200.0, plat_id=5),
        ],
        params=params,
    )
    patrol.set_platform_bounds(bounds)
    patrol.set_combat_edge_blocked_provider(lambda now: True)
    switched = patrol.update(world, 0.0)
    if not switched.arrived or patrol.index != 2 or switched.reason != "edge_step_away":
        raise AssertionError(
            f"跨平台下一航点时应先切同平台更靠内航点: {switched} idx={patrol.index}"
        )

    # 2) 跨平台下一航点 + 无同平台备选航点 → 不再 dwell 等满 3.5s，直接推进离台航点。
    off = Patrol(
        [Waypoint(x=1672.0, plat_id=5), Waypoint(x=2289.0, plat_id=6)],
        params=params,
    )
    off.set_platform_bounds(bounds)
    off.set_combat_edge_blocked_provider(lambda now: True)
    advanced = off.update(world, 0.0)
    if not advanced.arrived or off.index != 1 or advanced.reason != "edge_step_away":
        raise AssertionError(
            f"贴边拒战跨平台且无备选应跳过清怪等待推进离台: {advanced} idx={off.index}"
        )

    # 3) 对照：无贴边拒战信号时保持原 dwell 清怪等待（不误放行）。
    held_patrol = Patrol(
        [Waypoint(x=1672.0, plat_id=5), Waypoint(x=2289.0, plat_id=6)],
        params=params,
    )
    held_patrol.set_platform_bounds(bounds)
    held = held_patrol.update(world, 0.0)
    if held.arrived or held.reason != "dwell":
        raise AssertionError(f"未贴边拒战时应保持原 dwell 清怪等待: {held}")
    return "跨平台下一航点+贴边拒战：优先切同平台靠内航点，无备选直接推进离台，不再空等清怪"


def aoe_reposition_when_threshold_unmet() -> str:
    """AoE 原地不达标但挪位可达标时，先走位聚怪（不再被 select 过滤掉直接追怪）。"""
    combat = _combat()
    targets = [
        _monster(150.0, track_id=1),
        _monster(210.0, track_id=2),
        _monster(230.0, track_id=3),
    ]
    decision = combat.update(_world(targets), 1.0)
    if not decision.active or decision.reason != "aoe_reposition":
        raise AssertionError(f"应进入 AoE 聚怪走位: {decision}")
    if decision.skill != "aoe":
        raise AssertionError(f"AoE 走位应携带技能名: {decision}")
    if decision.request is None or tuple(decision.request.keys) != ("right",):
        raise AssertionError(f"应向右挪到最优站位: {decision.request}")
    if decision.aoe_stand_x is None or abs(decision.aoe_stand_x - 630.0) > 10.0:
        raise AssertionError(f"最优站位应在 630 附近: {decision.aoe_stand_x}")
    return f"AoE 门槛不足 -> 走位至 x={decision.aoe_stand_x:.0f} 聚怪"


def aoe_reposition_bounds_guard() -> str:
    """边界钳位要求 wx 与当前平台一致；wx 未同步时退回无边界扫描，不误钳成不能动。"""
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (900.0, 1050.0) if plat_id == 1 else None)
    targets = [
        _monster(250.0, track_id=1),
        _monster(270.0, track_id=2),
        _monster(290.0, track_id=3),
    ]
    # wx=1000 在平台 [900,1050] 内：换算成画面 x_max=650，钳位后够不到 3 只门槛，
    # 不应盲目走位，回退常规决策（目标也在平台外时直接让回 Patrol）。
    clamped = combat.update(_world(targets), 1.0)
    if clamped.reason != "out_of_range":
        raise AssertionError(f"钳位后无可达站位应走常规决策: {clamped}")
    # 刚切图/wx 未同步：wx=50 不在当前平台范围内，放弃钳位按无边界扫描走位。
    stale = WorldState(
        wx=50.0,
        wy=500.0,
        vx=0.0,
        vy=0.0,
        eff_x=50.0,
        plat_id=1,
        rope_id=None,
        monsters=list(targets),
    )
    relaxed = combat.update(stale, 1.0)
    if not relaxed.active or relaxed.reason != "aoe_reposition":
        raise AssertionError(f"wx 与平台不一致时应放弃钳位继续走位: {relaxed}")
    if relaxed.aoe_stand_x is None or abs(relaxed.aoe_stand_x - 690.0) > 1e-6:
        raise AssertionError(f"无边界扫描最优点应为 690: {relaxed.aoe_stand_x}")
    return "wx 与平台一致才钳位；wx 未同步时退回无边界扫描"


def nav_rooted_blocks_reposition_allows_cast() -> str:
    """寻路对齐保护(nav_rooted)：禁止 AoE/聚怪/追击位移，但允许原地出招。"""
    combat = _combat()
    combat.set_nav_rooted(True)
    stationary = combat.update(_world([_monster(100.0, track_id=1)]), 1.0)
    if not stationary.active or stationary.reason != "cast:normal":
        raise AssertionError(f"rooted 期间原地有目标应允许出招: {stationary}")
    reposition = _combat()
    reposition.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    reposition.set_clustering_params(
        _cluster_params(
            enabled=True,
            min_cluster_size=3,
            window_half_width_px=120.0,
            use_teleport=False,
        )
    )
    reposition.set_nav_rooted(True)
    targets = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    blocked = reposition.update(_world(targets), 1.0)
    if blocked.reason in ("aoe_reposition", "cluster_lure", "cluster_settle"):
        raise AssertionError(f"rooted 期间不得发起 aoe_reposition/cluster_lure: {blocked}")
    return "nav_rooted 禁止聚怪/AoE 走位拉离对齐窗，但允许原地正常出招"


def cluster_lure_switch_guard() -> str:
    """刚进入 cluster_lure 且目标/距离未实质变化时，短窗内不切去 aoe_reposition。"""
    profile = _profile()
    for skill in profile["combat"]["skills"]:
        if skill["name"] == "normal":
            skill["reach_x_px"] = 220.0
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.5,
        "lure_switch_guard_sec": 0.2,
        "use_teleport": False,
        "target_names": [],
    }
    combat = _combat(profile=profile)
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    far = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    first = combat.update(_world(far), 1.0)
    if first.reason != "cluster_lure":
        raise AssertionError(f"首帧无框内技能应进入聚怪走位: {first}")
    # 相同 track_id/name/attackable + 角色站位未变，仅目标1移动进普攻框：
    # 这是历史上 93ms 内 cluster_lure→aoe_reposition 抖动的场景。
    near = [
        _monster(190.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    guarded = combat.update(_world(near), 1.05)
    if guarded.reason == "aoe_reposition":
        raise AssertionError(f"聚怪保护窗内目标/距离未实质变化不得切 aoe_reposition: {guarded}")
    if not guarded.active or guarded.reason != "cast:normal":
        raise AssertionError(f"保护窗内应回退原地普攻而非拉位: {guarded}")
    # 保护窗（0.2s）过期后允许正常切回 AoE 走位。
    later = combat.update(_world(near), 1.4)
    if later.reason != "aoe_reposition":
        raise AssertionError(f"聚怪保护窗过期后应恢复 aoe_reposition: {later}")

    # 目标 track_id 瞬时抖动：若最优站位与进入聚怪时偏差仍小于换簇阈值，也不得秒切。
    jitter_combat = _combat(profile=profile)
    jitter_combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    jitter_combat.set_clustering_params(section)
    jitter_first = jitter_combat.update(_world(far), 1.0)
    if jitter_first.reason != "cluster_lure" or jitter_first.aoe_stand_x is None:
        raise AssertionError(f"jitter 夹具应先进入聚怪: {jitter_first}")
    lure_stand = float(jitter_first.aoe_stand_x)
    jitter_world = _world(
        [
            _monster(250.0, track_id=101),
            _monster(300.0, track_id=102),
            _monster(350.0, track_id=103),
        ]
    )
    jitter_targets = jitter_combat._targets(jitter_world)  # noqa: SLF001
    if not jitter_combat._cluster_lure_switch_guard_active(  # noqa: SLF001
        jitter_world, jitter_targets, 1.08, stand_x=lure_stand + 19.8
    ):
        raise AssertionError("track_id 抖动且站位偏差 < 阈值时应保持聚怪保护")
    if jitter_combat._cluster_lure_switch_guard_active(  # noqa: SLF001
        jitter_world, jitter_targets, 1.08, stand_x=lure_stand + 80.0
    ):
        raise AssertionError("最优站位实质变化超过阈值时应允许切走")
    if jitter_combat._cluster_lure_switch_guard_active(  # noqa: SLF001
        jitter_world, jitter_targets, 1.25, stand_x=lure_stand + 19.8
    ):
        raise AssertionError("保护窗过期后应恢复正常走位决策")
    return (
        "cluster_lure 进入后 0.2s 内目标/站位未变或仅 track_id 抖动且 stand_x 偏差 "
        "< 阈值不切 aoe_reposition；实质变化/过期恢复正常"
    )


# ---------------------------------------------------------------------------
# 配置与纯度
# ---------------------------------------------------------------------------


def config_loads() -> str:
    params = load_combat_params()
    if params["key_ttl_sec"] <= 0:
        raise AssertionError("真实配置应可加载")
    book = SkillBook.from_profile(__import__("json").loads(
        (Path(__file__).resolve().parent.parent / "config" / "combat_profile.json").read_text(encoding="utf-8")
    ))
    names = [skill.name for skill in book.skills]
    if len(names) < 1:
        raise AssertionError("技能表不得为空")
    try:
        SkillSpec.from_dict({"name": "bad", "key": "z", "mode": "nope"})
    except ValueError as exc:
        if "缺少字段" not in str(exc):
            raise AssertionError(f"缺字段应报「缺少字段」: {exc}")
    else:
        raise AssertionError("缺字段必须报错")
    return f"真实配置可加载，技能={names}"


def skill_enabled_filter() -> str:
    """UI 未勾选启用的候选技能（enabled=false）不得进入 SkillBook；旧配置缺字段默认启用。"""
    profile = _profile()
    profile["combat"]["skills"][0]["enabled"] = False
    book = SkillBook.from_profile(profile)
    names = [skill.name for skill in book.skills]
    if names != ["aoe"]:
        raise AssertionError(f"enabled=false 技能未被过滤: {names}")
    legacy = _profile()
    for item in legacy["combat"]["skills"]:
        item.pop("enabled", None)
    if len(SkillBook.from_profile(legacy).skills) != 2:
        raise AssertionError("旧配置缺 enabled 字段应默认全部启用")
    disabled_all = _profile()
    for item in disabled_all["combat"]["skills"]:
        item["enabled"] = False
    try:
        SkillBook.from_profile(disabled_all)
    except ValueError as exc:
        if "没有启用的技能" not in str(exc):
            raise AssertionError(f"全禁用应报无启用技能: {exc}")
    else:
        raise AssertionError("全部技能禁用必须报错")
    return "enabled=false 技能被过滤，缺字段默认启用，全禁用报错"


def purity() -> str:
    package = Path(__file__).resolve().parent
    forbidden = {"input", "perception", "planner", "engine"}
    problems: list[str] = []
    checked = 0
    for path in sorted(package.glob("*.py")):
        if path.name == "__init__.py" or path.name.endswith("self_test.py"):
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    problems.append(f"{path.name}: from {node.module}")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}, 无 input/perception/planner 依赖"


def reach_box_exposed() -> str:
    """预览要画攻击范围：reach_box 必须与配置一致，并优先最近出招的技能。

    预览里的框和 Combat 判断「怪在不在框内」用的是同一组数（蓝图 T4.6）。
    """
    combat = _combat()
    default = combat.reach_box()
    if default is None:
        raise AssertionError("没出过招也应给出默认（优先级最高）技能的判定框")
    if default["skill"] != "aoe" or default["reach_x"] != 200.0 or default["up"] != 120.0:
        raise AssertionError(f"默认技能框应取优先级最高的 aoe: {default}")
    # 放一次单体技能后，框必须切到「最近出招」的那个
    combat.update(_world([_monster(100.0)]), 1.0)
    current = combat.reach_box()
    if current is None or current["skill"] != "normal":
        raise AssertionError(f"出招后应切到最近使用的技能: {current}")
    if (current["reach_x"], current["behind_x"], current["up"], current["down"]) != (
        120.0,
        20.0,
        80.0,
        60.0,
    ):
        raise AssertionError(f"判定框数值与配置不一致: {current}")
    return "默认取最高优先级、出招后跟随最近技能，数值与 combat_profile 一致"


def turn_to_target_behind() -> str:
    """怪在身后必须先转身再出招：不能朝反方向一直空挥（用户实测）。"""
    combat = _combat()
    behind = _monster(-15.0)  # 在 behind_x=20 框内、又在转身死区之外
    first = combat.update(_world([behind]), 1.0)
    if not first.active or first.reason != "turn_left":
        raise AssertionError(f"身后有怪应先转身: {first}")
    if first.request is None or first.request.keys != ("left",):
        raise AssertionError(f"转身键应为 left: {first.request}")
    if first.skill:
        raise AssertionError("转身那一帧不得出招")
    # 转身完成（朝向已翻转）后必须立刻出招
    turned = dict(behind, facing="left", side="front")
    second = combat.update(_world([turned]), 1.02)
    if not second.active or not second.reason.startswith("cast:"):
        raise AssertionError(f"转向后应立刻出招: {second}")
    if second.request is None or second.request.keys != ("ctrl",):
        raise AssertionError(f"出招键错误: {second.request}")
    # 死区内（几乎正上/正下）不转身，直接按框判定出招
    close = _combat().update(_world([_monster(-5.0)]), 1.0)
    if close.reason.startswith("turn"):
        raise AssertionError(f"转身死区内不应转身: {close}")
    # 朝向一直不翻转：turn_max_sec 后必须让出控制权，绝不继续朝反方向空打
    stuck = _combat()
    world = _world([_monster(-15.0)])
    decisions = [stuck.update(world, 1.0 + index * 0.05) for index in range(24)]
    if any(item.reason.startswith("cast:") for item in decisions):
        raise AssertionError("转身失败时绝不能继续出招（否则就是一直朝反方向空打）")
    if not any(item.reason == "turn_blocked" for item in decisions):
        raise AssertionError("转身超时后必须让出控制权（turn_blocked）")
    return "身后目标 -> turn_left；翻转后 -> cast；死区不转身；转不动时让权而不是空打"


def chase_filters_and_sticky() -> str:
    """追怪要过滤楼上/楼下的怪，且短时间内不翻方向（实机日志里的「左右抽」）。"""
    combat = _combat()
    high = _monster(-120.0, 268.0)
    if combat.update(_world([high]), 1.0).reason == "chase":
        raise AssertionError("楼上（dy=268）的怪不应触发追击（会一直撞墙/掉台）")
    combat = _combat()
    first = combat.update(_world([_monster(-200.0, track_id=1)]), 1.0)
    if first.reason != "chase" or tuple(first.request.keys) != ("left",):
        raise AssertionError(f"应先追左边的怪: {first}")
    both = _world([_monster(-200.0, track_id=1), _monster(180.0, track_id=2)])
    sticky = combat.update(both, 1.1)
    if sticky.reason != "chase" or tuple(sticky.request.keys) != ("left",):
        raise AssertionError(f"粘滞窗内不得翻方向: {sticky}")
    later = combat.update(both, 1.6)
    if later.reason != "chase" or tuple(later.request.keys) != ("right",):
        raise AssertionError(f"粘滞窗过后应改追更近的右边怪: {later}")
    return "楼上怪不追；方向粘滞 0.35s 内不翻转，之后才改追更近的目标"


def combat_teleport() -> str:
    """法师打怪位移加速：追怪/AoE 走位远距离用瞬移；冷却/贴边/未启用回退，超时进冷却。"""
    from dataclasses import replace as _replace

    bounds_box = [(0.0, 2000.0)]
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: bounds_box[0] if plat_id == 1 else None)
    far = _monster(300.0, track_id=7)
    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    walk = combat.update(_world([far]), 1.0)
    if walk.reason != "chase" or walk.request is None or tuple(walk.request.keys) != ("right",):
        raise AssertionError(f"未启用瞬移时应普通追怪: {walk}")
    combat.set_teleport_config(tp_cfg)
    combat.set_teleport_available(True)
    # 追击现在使用 prefer 门槛：剩余 > 130 - max(8, turn_deadband=12)=118 即可瞬移；
    # 身后 dx=-110（在单体框外且未达瞬移门槛）仍走路向左追，dx=300 远距离触发瞬移。
    mid = _monster(-110.0, track_id=6)
    mid_res = combat.update(_world([mid]), 1.05)
    if mid_res.reason != "chase" or mid_res.request is None or tuple(mid_res.request.keys) != ("left",):
        raise AssertionError(f"追击距离未超过瞬移容差门槛时不得瞬移: {mid_res}")
    tp = combat.update(_world([far]), 1.1)
    if tp.reason != "combat:teleport" or tp.request is None:
        raise AssertionError(f"远距离追怪应触发瞬移: {tp}")
    if tuple(tp.request.keys) != ("right", "e") or tp.request.priority != COMBAT:
        raise AssertionError(f"瞬移键集合/优先级错误: {tp.request}")
    hold = combat.update(_world([far]), 1.11)
    if hold.reason != "combat:teleport_hold" or hold.request is None:
        raise AssertionError(f"按压窗内应保持瞬移键: {hold}")
    # 按键序列结束后立即恢复普通追怪（冷却中），不再等待位移确认窗。
    resumed = combat.update(_world([far]), 1.17)
    if resumed.reason != "chase" or resumed.request is None or tuple(resumed.request.keys) != ("right",):
        raise AssertionError(f"瞬移按键结束后应立即恢复普通走位(冷却中): {resumed}")
    if combat.in_teleport_guard(1.17) is not True:
        raise AssertionError("瞬移后 0.35s 位移识别窗内应保持护盾")
    again = combat.update(_world([far]), 1.75)
    if again.reason != "combat:teleport":
        raise AssertionError(f"冷却结束后远距离应可再次瞬移: {again}")

    # 贴边保护：瞬移终点距平台边缘不足 walk_edge_margin_px → 不瞬移，回退走路。
    edge = _combat()
    edge.set_platform_bounds(lambda plat_id: (0.0, 860.0) if plat_id == 1 else None)
    edge.set_teleport_config(tp_cfg)
    edge.set_teleport_available(True)
    near_edge = _monster(-300.0, track_id=8)
    edge_res = edge.update(_world([near_edge]), 1.0)
    if edge_res.reason != "chase" or edge_res.request is None or tuple(edge_res.request.keys) != ("left",):
        raise AssertionError(f"贴边时不得瞬移: {edge_res}")

    # MP 不足/不可用：回退普通追怪。
    disabled = _combat()
    disabled.set_platform_bounds(lambda plat_id: bounds_box[0] if plat_id == 1 else None)
    disabled.set_teleport_config(tp_cfg)
    disabled.set_teleport_available(False)
    dis = disabled.update(_world([far]), 1.0)
    if dis.reason != "chase" or dis.request is None or tuple(dis.request.keys) != ("right",):
        raise AssertionError(f"瞬移不可用时应普通追怪: {dis}")

    # 确认窗超时未位移：进冷却并回退走路，不连按。
    timeout = _combat()
    timeout.set_platform_bounds(lambda plat_id: bounds_box[0] if plat_id == 1 else None)
    timeout.set_teleport_config(tp_cfg)
    timeout.set_teleport_available(True)
    launched = timeout.update(_world([far]), 2.0)
    if launched.reason != "combat:teleport":
        raise AssertionError("应先触发瞬移")
    fallback = None
    for now in (2.11, 2.2, 2.31):
        frame = timeout.update(_world([far]), now)
        if frame.reason == "chase":
            fallback = frame
            break
    if fallback is None or fallback.request is None or tuple(fallback.request.keys) != ("right",):
        raise AssertionError(f"瞬移超时应回退普通追怪: {fallback}")
    cooling = timeout.update(_world([far]), 2.35)
    if cooling.reason != "chase":
        raise AssertionError(f"瞬移失败后应进冷却不连按: {cooling}")

    # AoE/聚怪走位使用 prefer_teleport 放宽门槛（dist + max(8, 容差)）。
    aoe = _combat()
    aoe.set_platform_bounds(lambda plat_id: bounds_box[0] if plat_id == 1 else None)
    aoe.set_teleport_config(tp_cfg)
    aoe.set_teleport_available(True)
    # 落点后能让 3 只目标全部入框的站位才允许瞬移。
    targets = [
        _monster(260.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(325.0, track_id=3),
    ]
    aoe_res = aoe.update(_world(targets), 1.0)
    if aoe_res.reason != "combat:teleport" or aoe_res.skill != "aoe":
        raise AssertionError(f"AoE 聚怪走位应优先触发瞬移: {aoe_res}")
    if aoe_res.aoe_stand_x is None:
        raise AssertionError("AoE 瞬移应携带目标站位")
    # 落点后无法覆盖足够目标的 AoE 瞬移（原 250/300/350 跳后仅 2 只入框）必须拒绝，
    # 回退普通走路，避免「瞬移完成后立刻 out_of_range 交还」的无收益空跳。
    bad_aoe = _combat()
    bad_aoe.set_platform_bounds(lambda plat_id: bounds_box[0] if plat_id == 1 else None)
    bad_aoe.set_teleport_config(tp_cfg)
    bad_aoe.set_teleport_available(True)
    bad_targets = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    bad_res = bad_aoe.update(_world(bad_targets), 1.0)
    if bad_res.reason.startswith("combat:teleport") or (
        bad_res.request is not None and "e" in bad_res.request.keys
    ):
        raise AssertionError(f"落点后目标未入框的无收益瞬移应被拒绝: {bad_res}")
    if bad_res.reason != "aoe_reposition" or bad_res.request is None:
        raise AssertionError(f"拒绝无收益瞬移后应回退 AoE 走位: {bad_res}")

    # 攻击后摇内不得瞬移（按键会被吞、白耗冷却）
    recovery = _combat()
    recovery.set_platform_bounds(lambda plat_id: bounds_box[0] if plat_id == 1 else None)
    recovery.set_teleport_config(tp_cfg)
    recovery.set_teleport_available(True)
    cast = recovery.update(_world([_monster(80.0, track_id=1)]), 1.0)
    if not cast.reason.startswith("cast:"):
        raise AssertionError(f"应先出招: {cast}")
    in_recovery = recovery.update(_world([far]), 1.4)  # cast_lock 1.3 已过，后摇到 1.78
    if in_recovery.reason != "chase" or in_recovery.request is None or tuple(in_recovery.request.keys) != ("right",):
        raise AssertionError(f"攻击后摇内不得触发瞬移: {in_recovery}")
    after_recovery = recovery.update(_world([far]), 1.85)
    if after_recovery.reason != "combat:teleport":
        raise AssertionError(f"后摇结束后应可触发瞬移: {after_recovery}")
    return "追怪/AoE 远距离瞬移；后摇内回退走路；按压/确认/冷却/贴边/不可用/超时回退全部正确"


def combat_teleport_job_gate() -> str:
    """非瞬移职业（job_supports_teleport=False）不得在运行态显示 teleport_enabled=True。"""
    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_teleport_config(dict(tp_cfg, job_supports_teleport=False))
    combat.set_teleport_available(True)
    state = combat.runtime_state(1.0)
    if state["teleport_enabled"] or state["teleport_available"]:
        raise AssertionError(f"非瞬移职业不应显示 teleport_enabled=True: {state}")
    far = _monster(300.0, track_id=7)
    walk = combat.update(_world([far]), 1.0)
    if walk.reason != "chase" or walk.request is None or tuple(walk.request.keys) != ("right",):
        raise AssertionError(f"非瞬移职业应回退普通追怪: {walk}")
    # 支持瞬移的职业（显式 True）与缺省（旧调用方兼容）必须保持启用。
    for name, extra in (("job_true", {"job_supports_teleport": True}), ("legacy_default", {})):
        ok = _combat()
        ok.set_teleport_config(dict(tp_cfg, **extra))
        ok.set_teleport_available(True)
        ok_state = ok.runtime_state(1.0)
        if not ok_state["teleport_enabled"] or not ok_state["teleport_available"]:
            raise AssertionError(f"{name} 应保持启用瞬移: {ok_state}")
    return "job_supports_teleport=False 时 teleport_enabled/available 均为 False，True 与缺省保持启用"


def skill_modes_generic() -> str:
    """技能模式泛化：single_only/aoe_only/coexist 在 1 怪、多怪、无匹配怪下的出招与回退。"""
    from brain.skills import SkillChoice
    from world.monster_fusion import MonsterTarget

    def skill(
        name: str,
        key: str,
        mode: str,
        *,
        reach: float = 200.0,
        behind: float = 200.0,
        up: float = 120.0,
        down: float = 90.0,
        lock: float = 300.0,
        prio: int = 10,
        min_t: int = 2,
    ) -> dict:
        return {
            "name": name,
            "key": key,
            "mode": mode,
            "reach_x_px": reach,
            "behind_x_px": behind,
            "reach_y_up_px": up,
            "reach_y_down_px": down,
            "cast_lock_ms": lock,
            "cooldown_ms": 0.0,
            "priority": prio,
            "aoe_min_targets": min_t,
        }

    def profile(skills: list[dict]) -> dict:
        data = _profile()
        data["combat"]["skills"] = skills
        return data

    single = skill("s", "ctrl", "single_only", reach=130.0, behind=20.0, up=80.0, down=60.0, min_t=1)
    aoe = skill("a", "a", "aoe_only", min_t=2)
    one = [_monster(60.0, track_id=1)]
    two = [_monster(-60.0, track_id=1), _monster(60.0, track_id=2)]

    # 1) single_only + aoe_only（同优先级且单攻排在前面）：1 怪回退单攻，2 怪优先群攻。
    mixed = profile([single, aoe])
    r1 = _combat(profile=mixed).update(_world(one), 1.0)
    if r1.skill != "s" or not r1.reason.startswith("cast:"):
        raise AssertionError(f"1 怪未达 aoe_min_targets 应回退单攻: {r1}")
    r2 = _combat(profile=mixed).update(_world(two), 1.0)
    if r2.skill != "a" or not r2.reason.startswith("cast:"):
        raise AssertionError(f"2 怪达 aoe_min_targets 同优先级应优先群攻: {r2}")

    # 2) 显式更高优先级的单攻仍按配置优先（priority 为第一排序键）。
    single_hi = skill(
        "s_hi", "ctrl", "single_only", reach=130.0, behind=20.0, up=80.0, down=60.0, prio=20, min_t=1
    )
    aoe_lo = skill("a_lo", "a", "aoe_only", prio=10, min_t=2)
    rhi = _combat(profile=profile([single_hi, aoe_lo])).update(_world(two), 1.0)
    if rhi.skill != "s_hi" or not rhi.reason.startswith("cast:"):
        raise AssertionError(f"显式高优先级单攻应优先: {rhi}")

    # 3) coexist 单技能：1 怪按单体回退出招，2 怪按群攻角色出招。
    coexist = skill("h", "a", "coexist", min_t=2)
    coexist_profile = profile([coexist])
    rc1 = _combat(profile=coexist_profile).update(_world(one), 1.0)
    if rc1.skill != "h" or not rc1.reason.startswith("cast:"):
        raise AssertionError(f"coexist 技能 1 怪应按单体回退出招: {rc1}")
    rc2 = _combat(profile=coexist_profile).update(_world(two), 1.0)
    if rc2.skill != "h" or not rc2.reason.startswith("cast:"):
        raise AssertionError(f"coexist 技能 2 怪应正常群攻出招: {rc2}")
    book = SkillBook.from_profile(coexist_profile)
    sel_one = book.select([MonsterTarget.from_dict(one[0])], 1.0, {})
    sel_two = book.select([MonsterTarget.from_dict(m) for m in two], 1.0, {})
    if sel_one is None or sel_one.acts_as_aoe:
        raise AssertionError(f"coexist 1 怪应按单体角色（acts_as_aoe=False）: {sel_one}")
    if sel_two is None or not sel_two.acts_as_aoe or not isinstance(sel_two, SkillChoice):
        raise AssertionError(f"coexist 2 怪应按群攻角色（acts_as_aoe=True）: {sel_two}")

    # 4) 纯 aoe_only：1 怪不出招（不空转/不死锁），2 怪正常群攻。
    aoe_only_profile = profile([aoe])
    ra1 = _combat(profile=aoe_only_profile).update(_world(one), 1.0)
    if ra1.reason.startswith("cast:"):
        raise AssertionError(f"纯 aoe_only 未达门槛不得出招: {ra1}")
    ra2 = _combat(profile=aoe_only_profile).update(_world(two), 1.0)
    if ra2.skill != "a" or not ra2.reason.startswith("cast:"):
        raise AssertionError(f"纯 aoe_only 达门槛应群攻: {ra2}")

    # 5) 纯 single_only：多怪时仍能出单攻（不回退死锁）。
    rs2 = _combat(profile=profile([single])).update(_world(two), 1.0)
    if rs2.skill != "s" or not rs2.reason.startswith("cast:"):
        raise AssertionError(f"纯 single_only 多怪应正常出单攻: {rs2}")

    # 6) 无匹配怪（target_names 白名单不含当前怪名）：不得对未匹配目标出招。
    gated = dict(skill("gated", "a", "coexist", min_t=2), target_names=["only_other_mob"])
    rg = _combat(profile=profile([gated])).update(_world(two), 1.0)
    if rg.reason.startswith("cast:"):
        raise AssertionError(f"目标名不匹配时不得出招: {rg}")
    return "single_only/aoe_only/coexist 在 1 怪/多怪/无匹配怪下选技与回退正确"


def travel_flash_hold_policy() -> str:
    """行进途中策略：默认不为零散单怪停步；显式开启才停；
    闪白等待（flash_hold）仅按已知伤害估算触发、与前摇并行计时、traveling 不截断。"""
    def profile(**overrides) -> dict:
        data = _profile()
        data["combat"]["flash_hold_sec"] = 0.5
        data["combat"]["hold_attack_sec"] = 0.1
        data["combat"].update(overrides)
        return data

    one = [_monster(60.0, track_id=1)]
    # 1) 显式开启 travel_allow_single_attack=True：移动途中 1 怪也停下出招
    c1 = _combat(profile=profile(travel_allow_single_attack=True))
    c1.set_traveling(True)
    r1 = c1.update(_world(one), 1.0)
    if r1.skill != "normal" or not r1.reason.startswith("cast:"):
        raise AssertionError(f"显式开启单目标停步后移动途中应停下清单个目标: {r1}")

    # 2) 默认/关闭 travel_allow_single_attack：即使 travel_stop_min_targets=1，
    #    1 只零散目标也不停步交还 Patrol。
    prof_off = profile(travel_allow_single_attack=False, travel_stop_min_targets=1)
    c2 = _combat(profile=prof_off)
    if c2._travel_allow_single:  # noqa: SLF001
        raise AssertionError("travel_allow_single_attack=false 应关闭单目标停步")
    c2.set_traveling(True)
    r2 = c2.update(_world(one), 1.0)
    if r2.reason != "out_of_range" or r2.active:
        raise AssertionError(f"关闭单目标停步时 1 怪应继续行进: {r2}")

    # 3) 已配置逐技能伤害估算 + 刚出招后闪白漏检：flash_hold 窗口内保持掌权等待恢复，
    #    不得被 traveling 早退截断；窗口到期后必须交还。
    known = profile(
        travel_allow_single_attack=True,
        blind_recast={
            "enabled": False,
            "window_sec": 1.2,
            "max_casts": 3,
            "move_tolerance_px": 20.0,
            "skill_damage_pct": {"normal": 40.0},
        },
    )
    c3 = _combat(profile=known)
    c3.set_traveling(True)
    cast = c3.update(_world(one), 1.0)
    if cast.skill != "normal":
        raise AssertionError(f"应先出招: {cast}")
    flashed = _monster(60.0, attackable=False, track_id=1)
    hold = c3.update(_world([flashed]), 1.45)
    if not hold.active or hold.reason != "hold_attack":
        raise AssertionError(f"已知伤害估算下的闪白等待不得被截断: {hold}")
    expired = c3.update(_world([flashed]), 1.57)
    if expired.active:
        raise AssertionError(f"flash_hold（与前摇取 max）到期后不得继续原地等待: {expired}")

    # 4) 未知 skill_damage_pct：不得把命中目标无条件当存活，没目标时不得 hold_attack_empty；
    #    目标持续闪白也只在短缓冲内等待，超时后必须交还（不得无限罚站）。
    c4 = _combat(profile=profile(travel_allow_single_attack=True))
    c4.set_traveling(True)
    if not c4.update(_world(one), 1.0).reason.startswith("cast:"):
        raise AssertionError("未知伤害用例应先出招")
    gone = c4.update(_world([]), 1.45)
    if gone.active or gone.reason in ("hold_attack_empty", "hold_attack", "teleport_eval"):
        raise AssertionError(f"未知伤害击杀后不得无条件保留目标原地罚站: {gone}")

    c5 = _combat(profile=profile(travel_allow_single_attack=True))
    c5.set_traveling(True)
    c5.update(_world(one), 1.0)
    flashed_hold = c5.update(_world([flashed]), 1.45)
    if not flashed_hold.active or flashed_hold.reason != "hold_attack":
        raise AssertionError(
            f"目标仍在的闪白应由短 post-lock 缓冲保持掌权等待恢复: {flashed_hold}"
        )
    flashed_gone = c5.update(_world([flashed]), 1.57)
    if flashed_gone.active:
        raise AssertionError(f"未知伤害不得靠 flash_hold 无限拖住离台: {flashed_gone}")
    return "默认不停零散单怪/已知伤害闪白等待不截断且与前摇并行到期/未知伤害仅短缓冲不无限罚站"


def hold_attack_post_lock_buffer() -> str:
    """cast_lock 600ms + 锁后缓冲：闪白 200ms 不提前丢权；空平台无目标线索快速交还。"""
    profile = _profile()
    profile["combat"]["hold_attack_sec"] = 0.7
    profile["combat"]["hold_attack_post_lock_sec"] = 0.25
    profile["combat"]["skills"][0]["cast_lock_ms"] = 600.0
    combat = _combat(profile=profile)
    cast = combat.update(_world([_monster(100.0, track_id=1)]), 1.0)
    if not cast.active or not cast.reason.startswith("cast:"):
        raise AssertionError(f"应先出招: {cast}")
    # 前摇锁到 1.6s；旧 hold_attack_sec=0.7 到 1.7s 只剩 100ms 缓冲。
    # 闪白持续到 1.8s：1.78s 仍必须保持掌权等待恢复，不得提前交还。
    flashed = _world([_monster(100.0, attackable=False, track_id=1)])
    late = combat.update(flashed, 1.78)
    if not late.active or late.reason not in ("hold_attack", "hold_attack_empty"):
        raise AssertionError(f"前摇锁后 200ms 闪白期内不得提前丢权: {late}")
    resumed = combat.update(_world([_monster(100.0, track_id=1)]), 1.82)
    if not resumed.active or not resumed.reason.startswith("cast:"):
        raise AssertionError(f"闪白恢复后应立即补刀出招: {resumed}")
    # 空目标 + 已超过基础观察线索窗：不得因扩展缓冲继续原地站桩。
    empty_combat = _combat(profile=profile)
    empty_combat.update(_world([_monster(100.0, track_id=1)]), 1.0)
    empty_gone = empty_combat.update(_world([]), 1.78)
    if empty_gone.active:
        raise AssertionError(f"空平台无目标线索不得被 post-lock 缓冲拖住交还: {empty_gone}")
    return "cast_lock 600ms 后保留锁后缓冲，闪白 200ms 不丢权；空平台无线索 0.78s 即交还"


def teleport_eval_cluster_budget() -> str:
    """瞬移执行/落地评估窗不耗尽 AoE 预算、不误触发聚怪冷却，已出招即终止评估窗。"""
    from brain.skills import SkillChoice
    from world.monster_fusion import MonsterTarget

    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    targets = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    mtargets = [MonsterTarget.from_dict(item) for item in targets]
    # 1) 评估窗内预算恰好过期：不得把聚怪拉入 1.8s 冷却。
    guarded = _combat()
    guarded.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    guarded.set_clustering_params(_cluster_params(enabled=True, use_teleport=False))
    guarded.set_teleport_config(tp_cfg)
    guarded.set_teleport_available(True)
    guarded._aoe_until = 0.5  # noqa: SLF001
    guarded._teleport_eval_until = 2.0  # noqa: SLF001
    skill = guarded._skills.get("aoe")  # noqa: SLF001
    choice = SkillChoice(skill=skill, targets=())
    _move, _stand = guarded._reposition_for_aoe(  # noqa: SLF001
        _world(targets), mtargets, choice, 1.0
    )
    if guarded._cluster_abort_until != 0.0:  # noqa: SLF001
        raise AssertionError("teleport_eval 期间预算到期不得触发聚怪冷却")
    if guarded._aoe_abort_until != 0.0:  # noqa: SLF001
        raise AssertionError("teleport_eval 期间预算到期不得触发 AoE 走位冷却")
    # 聚怪走位自身在 teleport_eval 窗口内也不得因预算/到点判定进入失败冷却。
    eval_only = _combat()
    eval_only.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    eval_only.set_clustering_params(_cluster_params(enabled=True, use_teleport=False))
    eval_only.set_teleport_config(tp_cfg)
    eval_only.set_teleport_available(True)
    eval_only._teleport_eval_until = 2.0  # noqa: SLF001
    eval_only._cluster_until = 0.5  # noqa: SLF001
    expired_eval = eval_only.update(_world(targets), 1.0)
    if eval_only._cluster_abort_until != 0.0:  # noqa: SLF001
        raise AssertionError(f"teleport_eval 期间聚怪走位不得触发失败冷却: {expired_eval}")
    if expired_eval.reason in ("cluster_lure", "cluster_settle"):
        raise AssertionError(f"评估窗内不得启动聚怪走位: {expired_eval}")

    # 2) 完整瞬移按键→评估窗链路：预算被顺延 paused + confirm_sec，不误触发聚怪冷却。
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(_cluster_params(enabled=True, use_teleport=False))
    combat.set_teleport_config(tp_cfg)
    combat.set_teleport_available(True)
    combat._aoe_until = 1.01  # noqa: SLF001
    tp = combat._teleport_toward(  # noqa: SLF001
        _world(targets), 130.0, 1.0, skill="aoe", prefer_teleport=True,
        tolerance=10.0, targets=mtargets, min_targets=2,
    )
    if tp is None or tp.reason != "combat:teleport":
        raise AssertionError(f"应触发 AoE 瞬移: {tp}")
    ended = combat.update(_world([]), 1.06)
    if ended.reason != "teleport_eval":
        raise AssertionError(f"瞬移按键结束后应进入 teleport_eval: {ended}")
    if combat._cluster_abort_until != 0.0:  # noqa: SLF001
        raise AssertionError("瞬移落地进入评估窗不得触发聚怪冷却")
    if combat._aoe_until <= 1.31:  # noqa: SLF001
        raise AssertionError(f"AoE 预算应顺延覆盖执行+评估窗，实际 _aoe_until={combat._aoe_until}")
    # 评估窗内出现足够有效目标：立即终止评估窗并出招，不再白等。
    cast = combat.update(_world([_monster(60.0, track_id=7)]), 1.12)
    if not cast.active or not cast.reason.startswith("cast:"):
        raise AssertionError(f"评估窗内出现目标应立即出招: {cast}")
    if combat._in_teleport_eval(1.12):  # noqa: SLF001
        raise AssertionError("出招后应立即终止 teleport_eval 评估窗")

    # 瞬移前 0.05s 刚见过怪，落点空时不得拿旧线索拖满整个评估窗：
    # 落地当帧保持评估（首帧保护），下一确认节拍即判定空落点并交还。
    stale = _combat()
    stale.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    stale.set_teleport_config(tp_cfg)
    stale.set_teleport_available(True)
    seek = stale.update(_world([_monster(300.0, track_id=11)]), 1.0)
    if seek.reason != "combat:teleport":
        raise AssertionError(f"应触发追怪瞬移以验证旧线索隔离: {seek}")
    empty_landing = stale.update(_world([]), 1.06)
    if not empty_landing.active or empty_landing.reason != "teleport_eval":
        raise AssertionError(f"落地当帧应保留首帧评估保护: {empty_landing}")
    revealed = stale.update(_world([]), 1.12)
    if revealed.active and revealed.reason == "teleport_eval":
        raise AssertionError(f"瞬移前旧目标线索不得拖住空落点评估: {revealed}")

    # 空落点提前退出：仅 <=0.25s 的近期目标线索阻断，不再被 0.75s 长窗拖住。
    ev = _combat()
    ev._last_target_seen_at = 1.5  # noqa: SLF001
    if ev._teleport_eval_confirmed_empty(1.6):  # noqa: SLF001
        raise AssertionError("极短窗内仍有近期目标线索时不得确认空落点")
    if ev._teleport_eval_confirmed_empty(1.8):  # noqa: SLF001
        raise AssertionError("刚离开线索窗需先记录空落点起点")
    if not ev._teleport_eval_confirmed_empty(2.1):  # noqa: SLF001
        raise AssertionError("线索超出 0.25s 后应按确认节拍提前退出空落点评估窗")
    return "瞬移执行+落地评估窗顺延预算且不触发聚怪冷却；空落点仅认极短闪白线索并提前退出"


def teleport_landing_filter() -> str:
    """瞬移落点校验：AoE 计数按 spec.allows 过滤无效目标，并扣除保守落点余量。"""
    from world.monster_fusion import MonsterTarget

    def target(dx: float, name: str, tid: int) -> MonsterTarget:
        data = _monster(dx, track_id=tid)
        data["name"] = name
        return MonsterTarget.from_dict(data)

    prof = _profile()
    prof["combat"]["skills"][1]["target_names"] = ["幽灵"]
    combat = _combat(profile=prof)
    # 落点 730：三个目标都在 aoe 框内，但 325 是「青蛇」不被 aoe 技能允许。
    targets = [
        target(260.0, "幽灵", 1),
        target(300.0, "幽灵", 2),
        target(325.0, "青蛇", 3),
    ]
    if not combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="aoe", targets=targets, min_targets=2
    ):
        raise AssertionError("两个有效目标应满足 min_targets=2 的落点门槛")
    if combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="aoe", targets=targets, min_targets=3
    ):
        raise AssertionError("spec.allows=False 的无效目标不得计入 AoE 落点达标数")

    # 保守余量：标称落点恰好够 3 只，扣除余量 20px 后第 3 只出框，应拒绝。
    all_valid = [
        target(260.0, "幽灵", 1),
        target(300.0, "幽灵", 2),
        target(325.0, "幽灵", 3),
    ]
    combat._teleport_landing_margin_px = 0.0  # noqa: SLF001
    if not combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="aoe", targets=all_valid, min_targets=3
    ):
        raise AssertionError("零余量时 3 只有效目标应通过落点校验")
    combat._teleport_landing_margin_px = 20.0  # noqa: SLF001
    if combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="aoe", targets=all_valid, min_targets=3
    ):
        raise AssertionError("扣除保守余量后第 3 只出框，应拒绝该无收益瞬移")
    return "AoE 落点计数过滤 spec.allows=False 目标；保守余量会拒绝临界无收益瞬移"


def combat_teleport_landing_and_eval() -> str:
    """瞬移落点校验 + 落地短期评估窗；赶路瞬移不触发 recently_engaged。"""
    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_teleport_config(tp_cfg)
    combat.set_teleport_available(True)
    far = _monster(300.0, track_id=9)
    tp = combat.update(_world([far]), 1.0)
    if tp.reason != "combat:teleport":
        raise AssertionError(f"应触发追怪瞬移: {tp}")
    if combat.recently_engaged(1.05):
        raise AssertionError("仅瞬移（未出招）不得算作 recently_engaged，避免赶路被离台冻结")
    # 按键 0.05s 结束；1.06 进入短期评估窗，目标暂失也不立刻交还。
    ended = combat.update(_world([]), 1.06)
    if not ended.active or ended.reason != "teleport_eval":
        raise AssertionError(f"落地后目标暂失应先进入短期有效出招评估窗: {ended}")
    # 评估窗内即使 traveling 关闭单目标停步，框内目标也应完成一次有效出招。
    combat.set_traveling(True)
    cast = combat.update(_world([_monster(60.0, track_id=3)]), 1.12)
    if cast.skill != "normal" or not cast.reason.startswith("cast:"):
        raise AssertionError(f"评估窗内 traveling 也应完成有效出招评估: {cast}")
    # 评估窗与攻击宽限都过期且无目标后交还。
    after = combat.update(_world([]), 1.6)
    if after.active:
        raise AssertionError(f"评估窗到期后仍无目标应交还 Patrol: {after}")

    # 真实出招才触发 recently_engaged，窗口按 departure_quiet_sec 到期。
    prof = _profile()
    prof["combat"]["departure_quiet_sec"] = 0.6
    atk = _combat(profile=prof)
    atk.update(_world([_monster(60.0, track_id=1)]), 1.0)
    if not atk.recently_engaged(1.1):
        raise AssertionError("真实出招后 departure_quiet_sec 内 recently_engaged 应为 True")
    if atk.recently_engaged(1.61):
        raise AssertionError("超过 departure_quiet_sec 后 recently_engaged 应为 False")
    return "落点校验拒绝无收益瞬移；落地评估窗防瞬移-交还乒乓；recently_engaged 仅认真实出招"


def combat_teleport_guard() -> str:
    """瞬移发键后 guard_sec 窗口内 in_teleport_guard=True，过期自动 False，reset 清零。"""
    cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 260.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_teleport_config(cfg)
    combat.set_teleport_available(True)
    far = _monster(300.0, track_id=9)
    tp = combat.update(_world([far]), 1.0)
    if tp.reason != "combat:teleport":
        raise AssertionError(f"应触发瞬移: {tp}")
    if not combat.in_teleport_guard(1.2):
        raise AssertionError("按键序列及余震窗口内应处于瞬移护盾")
    resumed = combat.update(_world([far]), 1.2)
    if resumed.reason != "chase":
        raise AssertionError(f"按键结束后应恢复普通走位: {resumed}")
    # 1.0 发键，press 0.05 + guard 0.35 => 护盾到 1.40。
    if not combat.in_teleport_guard(1.39):
        raise AssertionError("0.35s 位移识别窗内护盾应保持 True")
    if combat.in_teleport_guard(1.41):
        raise AssertionError("瞬移护盾到期后应自动为 False")
    # release_control 保留护盾按时间自然过期；reset 清零。
    combat.release_control()
    if not combat.in_teleport_guard(1.39):
        raise AssertionError("release_control 不应立即清除仍有效的瞬移护盾")
    combat.reset()
    if combat.in_teleport_guard(1.2):
        raise AssertionError("reset 必须清零瞬移护盾")
    return "发键后 0.35s 护盾保持、到期自动失效、release 自然过期、reset 清零"


def aoe_turn_timer_isolated() -> str:
    """单目标转身计时不得串扰 AoE 走位：未到站不误触发 aoe_turn_*，AoE 计时独立清理。"""
    combat = _combat()
    turned = combat.update(_world([_monster(-15.0, track_id=1)]), 1.0)
    if turned.reason != "turn_left":
        raise AssertionError(f"应先进入单目标转身: {turned}")
    if combat._turn_started_at <= 0.0:  # noqa: SLF001
        raise AssertionError("单目标转身计时应已启动")
    targets = [
        _monster(-250.0, track_id=2),
        _monster(-300.0, track_id=3),
        _monster(-350.0, track_id=4),
    ]
    move = combat.update(_world(targets), 1.05)
    if move.reason.startswith("aoe_turn"):
        raise AssertionError(f"未到站不得因单目标转身计时误触发 AoE 转身: {move}")
    if move.reason != "aoe_reposition" or move.request is None or tuple(move.request.keys) != ("left",):
        raise AssertionError(f"未到站应继续 AoE 走位: {move}")
    if combat._aoe_turn_started_at != 0.0:  # noqa: SLF001
        raise AssertionError("AoE 转身计时不应被单目标转身启动")

    # 到站后 AoE 转身启动，并在 arrived 完成 / release_control / reset / _clear_target 清零。
    left_targets = [
        _monster(-200.0, track_id=1),
        _monster(-180.0, track_id=2),
        _monster(-160.0, track_id=3),
    ]
    arrived = _combat()
    res = arrived.update(_world(left_targets), 1.0)
    if not res.reason.startswith("aoe_turn_"):
        raise AssertionError(f"到站朝向不对应触发 AoE 转身: {res}")
    if arrived._aoe_turn_started_at <= 0.0:  # noqa: SLF001
        raise AssertionError("AoE 转身计时应已启动")
    arrived.release_control()
    if arrived._aoe_turn_started_at != 0.0:  # noqa: SLF001
        raise AssertionError("release_control 应清 AoE 转身计时")

    cleared = _combat()
    cleared.update(_world(left_targets), 1.0)
    cleared._clear_target()  # noqa: SLF001
    if cleared._aoe_turn_started_at != 0.0:  # noqa: SLF001
        raise AssertionError("_clear_target 应清 AoE 转身计时")

    reset_combat = _combat()
    reset_combat.update(_world(left_targets), 1.0)
    reset_combat.reset()
    if reset_combat._aoe_turn_started_at != 0.0:  # noqa: SLF001
        raise AssertionError("reset 应清 AoE 转身计时")
    return "单目标转身计时与 AoE 独立；未到站不误触发；release/reset/_clear_target 清零"


def _cluster_params(**overrides):
    from world.targeting import ClusterParams

    base = dict(
        enabled=True,
        min_cluster_size=3,
        window_half_width_px=120.0,
        dy_min_px=-40.0,
        dy_max_px=80.0,
        edge_margin_px=36.0,
        switch_hysteresis_px=35.0,
        min_gain_targets=1,
        settle_hold_sec=0.25,
        lure_budget_sec=2.2,
        lure_cooldown_sec=1.8,
        use_teleport=False,
        target_names=(),
    )
    base.update(overrides)
    return ClusterParams(**base)


def _cluster_mt(dx: float, dy: float = 0.0, *, track_id: int = 1, name: str = "mob",
                is_fresh: bool = True, extrapolated: bool = False,
                attackable: bool = True):
    from world.monster_fusion import MonsterTarget

    data = _monster(dx, dy, track_id=track_id)
    data["name"] = name
    data["attackable"] = attackable
    data["is_fresh"] = is_fresh
    data["extrapolated"] = extrapolated
    return MonsterTarget.from_dict(data)


def clustering_filters() -> str:
    """聚怪候选严格过滤：外推/不新鲜/不可攻击/垂直带外/跨平台/白名单外全部排除。"""
    from world.targeting import find_best_cluster

    params = _cluster_params()
    valid = [
        _cluster_mt(-40.0, track_id=1),
        _cluster_mt(0.0, track_id=2),
        _cluster_mt(40.0, track_id=3),
    ]
    invalid = [
        _cluster_mt(10.0, track_id=11, extrapolated=True),
        _cluster_mt(20.0, track_id=12, is_fresh=False),
        _cluster_mt(30.0, track_id=13, attackable=False),
        _cluster_mt(5.0, 120.0, track_id=14),
        _cluster_mt(6.0, -60.0, track_id=15),
        _cluster_mt(60.0, track_id=16),  # 跨平台：world=1060 超出 bounds 1040
    ]
    plan = find_best_cluster(
        valid + invalid, 600.0, 1000.0, params, plat_bounds=(900.0, 1040.0)
    )
    if plan is None:
        raise AssertionError("应找到合格怪堆")
    if plan.count != 3 or set(plan.member_ids) != {1, 2, 3}:
        raise AssertionError(f"未严格过滤无效怪: {plan}")
    named = _cluster_params(target_names=("小幽灵",))
    named_targets = [
        _cluster_mt(-30.0, track_id=1, name="小幽灵"),
        _cluster_mt(0.0, track_id=2, name="小幽灵"),
        _cluster_mt(30.0, track_id=3, name="小幽灵"),
        _cluster_mt(5.0, track_id=4, name="蛇"),
    ]
    named_plan = find_best_cluster(named_targets, 600.0, 1000.0, named)
    if named_plan is None or set(named_plan.member_ids) != {1, 2, 3}:
        raise AssertionError(f"target_names 白名单未生效: {named_plan}")
    return "外推/不新鲜/不可攻击/垂直带外/跨平台/非白名单目标均被排除"


def clustering_edge_clamp() -> str:
    """edge_margin_px 钳位 + 钳位后重统计门槛 + 超窄平台退回中点。"""
    from world.targeting import find_best_cluster

    params = _cluster_params(window_half_width_px=50.0)
    targets = [
        _cluster_mt(-100.0, track_id=1),
        _cluster_mt(-90.0, track_id=2),
        _cluster_mt(-80.0, track_id=3),
    ]
    plan = find_best_cluster(targets, 600.0, 1000.0, params, plat_bounds=(900.0, 1040.0))
    if plan is None:
        raise AssertionError("钳位后仍应有合格簇")
    if abs(plan.world_x - 936.0) > 1e-6 or abs(plan.stand_x - 536.0) > 1e-6:
        raise AssertionError(f"未钳制到安全边距 [936,1004]: {plan}")
    if plan.count != 3:
        raise AssertionError(f"钳位后重统计数量错误: {plan}")
    narrow = find_best_cluster(targets, 600.0, 1000.0, params, plat_bounds=(900.0, 960.0))
    if narrow is None or abs(narrow.world_x - 930.0) > 1e-6:
        raise AssertionError(f"过窄平台应退回平台中点 930: {narrow}")
    far_targets = [
        _cluster_mt(100.0, track_id=1),
        _cluster_mt(120.0, track_id=2),
        _cluster_mt(140.0, track_id=3),
    ]
    dropped = find_best_cluster(
        far_targets, 600.0, 1000.0, params, plat_bounds=(900.0, 1040.0)
    )
    if dropped is not None:
        raise AssertionError(f"钳位后 count 低于门槛应丢弃: {dropped}")
    return "edge_margin 钳位、窄平台取中点、钳位后重统计不足门槛丢弃"


def clustering_hysteresis() -> str:
    """滞后防抖：等量两簇切换在 hysteresis 内保持原锁定；提升达到 min_gain 才切换。"""
    from world.targeting import find_best_cluster

    params = _cluster_params(
        min_cluster_size=2,
        window_half_width_px=15.0,
        edge_margin_px=0.0,
        switch_hysteresis_px=50.0,
        min_gain_targets=1,
    )
    targets = [
        _cluster_mt(-120.0, track_id=1),
        _cluster_mt(-105.0, track_id=2),
        _cluster_mt(-80.0, track_id=3),
        _cluster_mt(-65.0, track_id=4),
    ]
    prev_world_x = 1000.0 + (487.5 - 600.0)
    held = find_best_cluster(
        targets, 600.0, 1000.0, params, prev_world_x=prev_world_x
    )
    if held is None or abs(held.stand_x - 487.5) > 1e-6:
        raise AssertionError(f"等量两簇不应来回切换，应保留更接近 prev 的簇: {held}")
    stronger = targets + [_cluster_mt(-55.0, track_id=5)]
    switched = find_best_cluster(
        stronger, 600.0, 1000.0, params, prev_world_x=prev_world_x
    )
    if switched is None or switched.count < 3:
        raise AssertionError(f"新簇多 1 只怪且达到 min_gain_targets 应切换: {switched}")
    if abs(switched.stand_x - 487.5) <= 1e-6:
        raise AssertionError(f"新簇更优时应切换，实际仍锁旧簇: {switched}")
    return "等量簇在滞后窗内保持原簇；提升 ≥ min_gain_targets 才切换"


def clustering_lure_flow() -> str:
    """cluster_lure → cluster_settle → 超时冷却；release 保留冷却、reset 全清；use_teleport 复用瞬移。"""
    from world.targeting import ClusterParams, load_clustering_params

    real_params = load_clustering_params()
    if real_params.enabled:
        raise AssertionError("纯 aoe_min_targets=1 基线默认 clustering.enabled 应为 false")
    if real_params.min_cluster_size != 1:
        raise AssertionError(
            f"默认 min_cluster_size 应与 aoe_min_targets=1 对齐，实际 {real_params.min_cluster_size}"
        )
    if real_params.target_names:
        raise AssertionError(f"默认应适配所有怪物 target_names 为空: {real_params.target_names}")
    if real_params.max_walk_cooldown_sec < 1.0 - 1e-9:
        raise AssertionError(
            f"max_walk_cooldown_sec 应调高到 1.0~1.2s 减少刷屏，实际 {real_params.max_walk_cooldown_sec}"
        )
    if not ClusterParams().enabled:
        raise AssertionError("ClusterParams 默认应开启聚怪")
    if ClusterParams.from_profile({"combat": {}}).enabled:
        raise AssertionError("老配置缺少 clustering 段应平滑回退 disabled")
    if _cluster_params().enabled is not True:
        raise AssertionError("测试聚怪参数构造失败")

    profile = _profile()
    for skill in profile["combat"]["skills"]:
        skill["target_names"] = ["boss"]  # 让 select 永远选不出技能，专测聚怪分支

    # 默认关闭（真实配置 disabled）时行为与修改前一致：远距离目标不进入聚怪走位。
    legacy_targets = [
        _monster(400.0, track_id=1),
        _monster(450.0, track_id=2),
        _monster(500.0, track_id=3),
    ]
    legacy = _combat(profile=profile)
    legacy.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    legacy_res = legacy.update(_world(legacy_targets), 1.0)
    if legacy_res.reason in ("cluster_lure", "cluster_settle") or legacy_res.active:
        raise AssertionError(f"默认关闭时不应进入聚怪走位: {legacy_res}")
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.25,
        "lure_budget_sec": 0.5,
        "lure_cooldown_sec": 1.5,
        "use_teleport": False,
        "target_names": [],
    }
    far = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    combat = _combat(profile=profile)
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    move = combat.update(_world(far), 1.0)
    if move.reason != "cluster_lure" or move.request is None or tuple(move.request.keys) != ("right",):
        raise AssertionError(f"应进入聚怪走位: {move}")
    if move.aoe_stand_x is None or abs(move.aoe_stand_x - 900.0) > 1e-6:
        raise AssertionError(f"聚怪站位应为簇中心 900: {move.aoe_stand_x}")
    if combat._cluster_world_x is None or abs(combat._cluster_world_x - 1300.0) > 1e-6:
        raise AssertionError(f"聚怪锁点世界坐标错误: {combat._cluster_world_x}")
    # 预算耗尽 → 清瞬态并进入 lure_cooldown_sec 冷却
    expired = combat.update(_world(far), 1.6)
    if combat._cluster_abort_until <= 1.6:
        raise AssertionError("超预算应进入聚怪冷却")
    if expired.reason == "cluster_lure":
        raise AssertionError("冷却/超预算后不得继续聚怪走位")
    abort_at = combat._cluster_abort_until
    combat.release_control()
    if combat._cluster_abort_until != abort_at:
        raise AssertionError("release_control 应保留聚怪失败冷却")
    if combat._cluster_world_x is not None or combat._cluster_until != 0.0:
        raise AssertionError("release_control 应清聚怪瞬态")
    combat.reset()
    if combat._cluster_abort_until != 0.0:
        raise AssertionError("reset 必须全清聚怪状态（含冷却）")

    # 到站先 cluster_settle，等待到期后交回正常流程。
    arrive = _combat(profile=profile)
    arrive.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    arrive.set_clustering_params(section)
    from dataclasses import replace as _replace

    arrived_targets = [
        _monster(-50.0, track_id=1),
        _monster(0.0, track_id=2),
        _monster(50.0, track_id=3),
    ]
    arrived_world = _replace(_world(arrived_targets), wx=1300.0, eff_x=1300.0)
    settle = arrive.update(arrived_world, 1.0)
    if settle.reason != "cluster_settle" or not settle.active or settle.request is not None:
        raise AssertionError(f"到站应进入 cluster_settle 等待聚拢: {settle}")
    if arrive._cluster_settle_until <= 0.0:
        raise AssertionError("到站应设置 settle 截止时刻")
    still = arrive.update(arrived_world, 1.1)
    if still.reason != "cluster_settle":
        raise AssertionError(f"settle 窗内应保持等待: {still}")
    after = arrive.update(arrived_world, 1.4)
    if after.reason in ("cluster_settle", "cluster_lure"):
        raise AssertionError(f"settle 到期后应清锁交回正常流程: {after}")
    if arrive._cluster_world_x is not None or arrive._cluster_settle_until != 0.0:
        raise AssertionError("settle 到期后应清聚类锁")
    if arrive._cluster_abort_until <= 1.4:
        raise AssertionError("settle 到期后应进入再触发冷却，避免下一帧原地重进 cluster_settle")

    # use_teleport=True 且满足安全边距：复用 _teleport_toward() 打怪瞬移。
    # 目标过滤生效后需用允许这些目标名的技能配置，避免全部被 spec.allows 过滤。
    tp_profile = _profile()
    tp_combat = _combat(profile=tp_profile)
    tp_combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    tp_combat.set_clustering_params(dict(section, use_teleport=True))
    tp_combat.set_teleport_config(
        {
            "enabled": True,
            "key": "e",
            "horizontal_dist_px": 150.0,
            "min_confirm_dist_px": 40.0,
            "press_sec": 0.05,
            "press_min_sec": 0.05,
            "press_max_sec": 0.05,
            "confirm_sec": 0.25,
            "cooldown_sec": 0.6,
            "cooldown_min_sec": 0.6,
            "cooldown_max_sec": 0.6,
            "walk_edge_margin_px": 30.0,
            "walk_min_dist_px": 300.0,
            "walk_speed_scale_min": 0.8,
            "walk_prefer_margin_px": 8.0,
            "guard_sec": 0.35,
            "direction_pre_hold_sec": 0.0,
            "up_pre_hold_sec": 0.0,
            "up_post_hold_sec": 0.0,
        }
    )
    tp_combat.set_teleport_available(True)
    tp_move = tp_combat.update(_world(far), 1.0)
    if tp_move.reason != "combat:teleport" or tp_move.request is None:
        raise AssertionError(f"聚类走位应复用打怪瞬移: {tp_move}")
    if tuple(tp_move.request.keys) != ("right", "e") or tp_move.aoe_stand_x is None:
        raise AssertionError(f"聚类瞬移键/站位错误: {tp_move}")
    # 聚怪距离未达到 prefer 门槛（120 <= 150 + max(8, 16)）时不瞬移，改走路防折返。
    tp_combat2 = _combat(profile=tp_profile)
    tp_combat2.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    tp_combat2.set_teleport_config(dict(tp_combat._teleport_cfg))
    tp_combat2.set_teleport_available(True)
    # 目标 dx=80/120/160、窗半宽 80 → 簇中心 dx=120，站位 delta=120（瞬移 150 会越过 30px）。
    overshoot_targets = [
        _monster(80.0, track_id=1),
        _monster(120.0, track_id=2),
        _monster(160.0, track_id=3),
    ]
    tp_combat2.set_clustering_params(
        dict(section, window_half_width_px=80.0, use_teleport=True)
    )
    no_tp = tp_combat2.update(_world(overshoot_targets), 1.0)
    if no_tp.reason.startswith("combat:teleport") or (no_tp.request and "e" in no_tp.request.keys):
        raise AssertionError(f"聚怪距离未达 prefer 门槛时不应触发瞬移: {no_tp}")
    return "cluster_lure→cluster_settle→超时冷却；release 保留冷却 reset 全清；聚怪走位按 prefer 门槛触发瞬移"


def clustering_aoe_gate_and_mutex() -> str:
    """聚怪前置：必须有冷却就绪的 AoE；聚怪刚进冷却时不得同波接力 AoE 走位。"""
    import copy

    profile = _profile()
    for skill in profile["combat"]["skills"]:
        skill["target_names"] = ["boss"]  # 原地 select 永远为空，专测聚怪与走位互斥
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.5,
        "use_teleport": False,
        "target_names": [],
    }
    far = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    # 1) 仅单体技能（无可用 AoE）：不得进入聚怪走位。
    single_profile = copy.deepcopy(profile)
    for skill in single_profile["combat"]["skills"]:
        skill["enabled"] = skill["name"] == "normal"
    single = _combat(profile=single_profile)
    single.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    single.set_clustering_params(section)
    single_res = single.update(_world(far), 1.0)
    if single_res.reason in ("cluster_lure", "cluster_settle"):
        raise AssertionError(f"无 AoE 技能时不应聚怪走位: {single_res}")
    # 2) AoE 在冷却：不聚怪；冷却结束恢复聚怪。
    combat = _combat(profile=profile)
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    combat._cooldowns["aoe"] = 50.0  # noqa: SLF001
    cooling = combat.update(_world(far), 1.0)
    if cooling.reason in ("cluster_lure", "cluster_settle"):
        raise AssertionError(f"AoE 冷却中不应聚怪: {cooling}")
    combat._cooldowns.clear()  # noqa: SLF001
    ready = combat.update(_world(far), 51.0)
    if ready.reason != "cluster_lure":
        raise AssertionError(f"AoE 冷却结束后应恢复聚怪: {ready}")
    # 3) 聚怪刚进入冷却时，同波目标不得接力 aoe_reposition 串行空走。
    mutex = _combat()
    mutex.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    mutex.set_clustering_params(section)
    mutex._cluster_abort_until = 10.5  # noqa: SLF001 - 模拟 settle 到期/放弃后的冷却
    pending_targets = [
        _monster(-250.0, track_id=1),
        _monster(-300.0, track_id=2),
        _monster(-350.0, track_id=3),
    ]
    blocked = mutex.update(_world(pending_targets), 1.0)
    if blocked.reason == "aoe_reposition":
        raise AssertionError(f"聚怪冷却期间不应立刻接力 AoE 走位: {blocked}")
    if mutex._aoe_until != 0.0:  # noqa: SLF001
        raise AssertionError("跳过 AoE 走位时应清空其预算计时")
    return "无就绪 AoE 不聚怪；AoE 冷却中不聚怪；聚怪冷却期间不接力 AoE 走位"


def traveling_triggers_cluster_lure() -> str:
    """行进途中(choice=None)非关键发射阶段允许聚怪；nav_rooted 关键阶段仍禁止。"""
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.5,
        "use_teleport": False,
        "target_names": [],
    }
    far = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    combat.set_traveling(True)
    decision = combat.update(_world(far), 1.0)
    if decision.reason != "cluster_lure":
        raise AssertionError(f"traveling 非关键阶段应允许聚怪走位: {decision}")
    if decision.request is None or tuple(decision.request.keys) != ("right",):
        raise AssertionError(f"traveling 聚怪应朝怪堆方向移动: {decision}")
    rooted = _combat()
    rooted.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    rooted.set_clustering_params(section)
    rooted.set_traveling(True)
    rooted.set_nav_rooted(True)
    blocked = rooted.update(_world(far), 1.0)
    if blocked.reason in ("cluster_lure", "cluster_settle"):
        raise AssertionError(f"关键发射/对齐固定期不得聚怪拉离路线: {blocked}")
    return "traveling 且非 nav_rooted 时 choice=None 可进入 cluster_lure；nav_rooted 仍禁止"


def aoe_abort_does_not_chill_cluster() -> str:
    """AoE 走位预算耗尽只进自身冷却，不得把聚怪强连坐进完整 1.8s 冷却。"""
    from brain.skills import SkillChoice
    from world.monster_fusion import MonsterTarget

    targets = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]
    mtargets = [MonsterTarget.from_dict(item) for item in targets]
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(
        _cluster_params(enabled=True, use_teleport=False, lure_cooldown_sec=1.8)
    )
    combat._aoe_until = 0.5  # noqa: SLF001
    choice = SkillChoice(skill=combat._skills.get("aoe"), targets=())  # noqa: SLF001
    move, _stand = combat._reposition_for_aoe(  # noqa: SLF001
        _world(targets), mtargets, choice, 1.0
    )
    if move is not None:
        raise AssertionError(f"预算耗尽应放弃本次 AoE 走位: {move}")
    if combat._aoe_abort_until <= 1.0:  # noqa: SLF001
        raise AssertionError("AoE 预算耗尽应进入自身冷却")
    if combat._cluster_abort_until != 0.0:  # noqa: SLF001
        raise AssertionError(
            f"AoE 预算耗尽不得把聚怪拉入完整冷却: {combat._cluster_abort_until}"
        )
    lure = combat.update(_world(targets), 1.0)
    if lure.reason != "cluster_lure":
        raise AssertionError(f"AoE 冷却期间聚怪仍应可立即触发: {lure}")
    return "AoE 预算耗尽仅自身冷却；聚怪不被连坐，同帧仍可进入 cluster_lure"


def hold_post_lock_requires_recent_clue() -> str:
    """post_lock 延长需近期真实存活/闪白线索；无线索按基础窗及时交还。"""
    profile = _profile()
    profile["combat"]["hold_attack_sec"] = 0.7
    profile["combat"]["hold_attack_post_lock_sec"] = 0.25
    profile["combat"]["departure_quiet_sec"] = 0.6
    profile["combat"]["skills"][0]["cast_lock_ms"] = 600.0
    combat = _combat(profile=profile)
    combat.update(_world([_monster(100.0, track_id=1)]), 1.0)
    # 陈旧线索(1.2s)：仍在旧 base_sec 0.7 内，但已超出 0.25s 近期线索窗。
    combat._last_target_seen_at = 1.2  # noqa: SLF001
    if combat._in_hold_attack(1.74):  # noqa: SLF001
        raise AssertionError("无近期线索不得用 post_lock 延长 hold_attack")
    if combat.recently_engaged(1.75):
        raise AssertionError("无近期线索不得用 post_lock 过度延长 recently_engaged")
    # 近期闪白线索仍应保留 post_lock 缓冲。
    combat._last_target_seen_at = 1.7  # noqa: SLF001
    if not combat._in_hold_attack(1.78):  # noqa: SLF001
        raise AssertionError("近期闪白线索应保留 post_lock 缓冲")
    if not combat.recently_engaged(1.8):
        raise AssertionError("近期线索下 recently_engaged 应保留 post_lock 缓冲")
    return "post_lock 延长必须近期存活/闪白线索；无线索按基础窗口及时交还"


def hold_attack_flash_recovery_buffer() -> str:
    """真实配置：群攻 cast_lock 结束后 0.1s 仍短暂漏检时不立刻 no_target 交还。"""
    import json

    profile = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "combat_profile.json").read_text(
            encoding="utf-8"
        )
    )
    params = load_combat_params()
    hold_sec = float(params["hold_attack_sec"])
    if not (0.65 - 1e-9 <= hold_sec <= 0.70 + 1e-9):
        raise AssertionError(f"真实配置 hold_attack_sec 应回调至 0.65~0.70s，实际 {hold_sec}")
    if params.get("hold_attack_post_lock_sec", 0.0) < 0.4 - 1e-9:
        raise AssertionError("真实配置 hold_attack_post_lock_sec 应 >=0.4s")
    combat = Combat(skills=SkillBook.from_profile(profile), params=params)
    cast = combat.update(
        _world([_monster(60.0, track_id=1), _monster(90.0, track_id=2)]), 1.0
    )
    if cast.reason != "cast:群体治愈":
        raise AssertionError(f"两只怪应触发群体治愈: {cast}")
    # cast_lock=600ms 在 1.6s 结束；无近期线索时锁一结束就交还，不再空等 hold_attack_sec。
    in_lock = combat.update(_world(), 1.05)
    if in_lock.reason != "cast_lock" or not in_lock.active:
        raise AssertionError(f"前摇硬锁不得被提前打断: {in_lock}")
    after_lock = combat.update(_world(), 1.61)
    if after_lock.reason != "no_target" or after_lock.active:
        raise AssertionError(f"cast_lock 结束后无线索应提前交还 no_target: {after_lock}")

    # 有近期闪白线索：保留至延长窗口(cast_lock 0.6 + post 0.4 = 1.0s)。
    clue_combat = Combat(skills=SkillBook.from_profile(profile), params=params)
    clue_combat.update(
        _world([_monster(60.0, track_id=1), _monster(90.0, track_id=2)]), 1.0
    )
    flashed_during_lock = clue_combat.update(
        _world([_monster(60.0, track_id=1, attackable=False)]), 1.55
    )
    if flashed_during_lock.reason != "cast_lock":
        raise AssertionError(f"前摇内闪白不应打断 cast_lock: {flashed_during_lock}")
    held = clue_combat.update(_world(), 1.65)
    if held.reason != "hold_attack_empty":
        raise AssertionError(f"锁结束 50ms 且有近期闪白线索应保持 hold_attack_empty: {held}")
    near_end = clue_combat.update(_world(), 1.72)
    if near_end.reason != "hold_attack_empty":
        raise AssertionError(f"近期线索下应保留至延长窗口: {near_end}")
    flashed = clue_combat.update(
        _world([_monster(60.0, track_id=1, attackable=False)]), 1.80
    )
    if flashed.reason == "no_target":
        raise AssertionError(f"近期闪白漏检帧不应 no_target: {flashed}")
    extended = clue_combat.update(_world(), 1.95)
    if extended.reason != "hold_attack_empty":
        raise AssertionError(f"近期闪白线索应保留至延长窗口结束: {extended}")
    expired = clue_combat.update(_world(), 2.01)
    if expired.reason != "no_target":
        raise AssertionError(f"延长窗口结束且无线索应正常交还 no_target: {expired}")
    return "真实配置 hold=0.7s/post=0.4s：cast_lock 结束后无线索立即 no_target；有近期闪白线索保留至 1.0s 延长窗"


def hold_attack_empty_early_release() -> str:
    """无目标 hold_attack_empty 无线索提前交还：锁内不动，锁后无近期线索立即 no_target。"""
    profile = _profile()
    profile["combat"]["hold_attack_sec"] = 0.7
    profile["combat"]["hold_attack_post_lock_sec"] = 0.4
    profile["combat"]["skills"][0]["cast_lock_ms"] = 600.0
    combat = _combat(profile=profile)
    cast = combat.update(_world([_monster(100.0, track_id=1)]), 1.0)
    if not cast.active or not cast.reason.startswith("cast:"):
        raise AssertionError(f"应先出招: {cast}")
    # 前摇硬锁必须完整保留，不允许因目标闪白提前发移动/跳跃键。
    locked = combat.update(_world([]), 1.05)
    if not locked.active or locked.reason != "cast_lock" or locked.request is not None:
        raise AssertionError(f"施法动画中不得提前交还或发键: {locked}")
    # 锁结束(1.6s)后无目标、无近期存活/闪白线索：立即交还，不能拖到 hold_attack_sec(1.7s)。
    early = combat.update(_world([]), 1.61)
    if early.active or early.reason != "no_target":
        raise AssertionError(f"锁后无线索应提前结束空等: {early}")
    # 对比：锁结束前出现近期闪白线索时仍需保留 hold 窗口等待恢复。
    with_clue = _combat(profile=profile)
    with_clue.update(_world([_monster(100.0, track_id=1)]), 1.0)
    with_clue.update(_world([_monster(100.0, attackable=False, track_id=1)]), 1.55)
    held = with_clue.update(_world([]), 1.61)
    if not held.active or held.reason != "hold_attack_empty":
        raise AssertionError(f"有近期闪白线索时锁后应保留 hold_attack_empty: {held}")
    return "前摇硬锁完整保留；锁后无线索立即 no_target（不空等 hold_attack_sec）；有近期线索才保留 hold 窗"


def real_config_baseline() -> str:
    """真实默认配置基线：纯群攻 aoe_min_targets=1 遇怪即打；聚怪关闭且口径对齐；hold 回调。"""
    import json

    profile = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "combat_profile.json").read_text(
            encoding="utf-8"
        )
    )
    book = SkillBook.from_profile(profile)
    names = [skill.name for skill in book.skills]
    if names != ["群体治愈"]:
        raise AssertionError(f"默认应只启用纯群攻 群体治愈（魔法双击禁用）: {names}")
    group = book.get("群体治愈")
    if group is None or int(group.aoe_min_targets) != 1:
        raise AssertionError(f"群体治愈应为 aoe_min_targets=1: {group}")
    if any(skill.target_names for skill in book.skills):
        raise AssertionError("全局默认战斗配置不得写死地图专用 target_names")
    cluster = profile["combat"]["clustering"]
    if bool(cluster.get("enabled", True)):
        raise AssertionError("纯 aoe_min_targets=1 基线应关闭聚怪，避免与 aoe_min_targets 倒挂")
    if int(cluster.get("min_cluster_size", 0)) != int(group.aoe_min_targets):
        raise AssertionError(
            f"clustering.min_cluster_size={cluster.get('min_cluster_size')} 应与 aoe_min_targets={group.aoe_min_targets} 对齐"
        )
    params = load_combat_params()
    if not (0.65 - 1e-9 <= float(params["hold_attack_sec"]) <= 0.70 + 1e-9):
        raise AssertionError(f"hold_attack_sec 应回落到 0.65~0.70: {params['hold_attack_sec']}")
    if params.get("hold_attack_post_lock_sec", 0.0) < 0.4 - 1e-9:
        raise AssertionError("hold_attack_post_lock_sec 应保留 >=0.4s")
    combat = Combat(skills=book, params=params)
    decision = combat.update(_world([_monster(60.0, track_id=1)]), 1.0)
    if decision.request is None or decision.reason != "cast:群体治愈":
        raise AssertionError(f"单怪也应直接群体治愈而非 out_of_range: {decision}")
    if "a" not in decision.request.keys:
        raise AssertionError(f"群体治愈应按已标定按键 a 出招: {decision.request}")
    return (
        f"真实配置技能={names}；单怪直接 cast:群体治愈(a)；"
        f"聚怪 disabled 且 min_cluster_size={cluster['min_cluster_size']}；hold={params['hold_attack_sec']}"
    )


def teleport_landing_requires_hit_gain() -> str:
    """打怪瞬移收益：落点必须比当前站位多命中至少 1 个有效目标，命中数不增则拒绝。"""
    from world.monster_fusion import MonsterTarget

    profile = _profile()
    aoe = next(item for item in profile["combat"]["skills"] if item["name"] == "aoe")
    aoe["reach_x_px"] = 150.0
    aoe["behind_x_px"] = 150.0
    aoe["aoe_min_targets"] = 1
    combat = _combat(profile=profile)

    def mt(dx: float, track_id: int = 1) -> MonsterTarget:
        return MonsterTarget.from_dict(_monster(dx, track_id=track_id))

    # 当前 1 只在框内，瞬移 130px 后仍只有 1 只：命中数没有增加 → 拒绝白耗冷却/MP。
    no_gain = [mt(100.0)]
    if combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="aoe", targets=no_gain, min_targets=1
    ):
        raise AssertionError("命中数未增加的落点不应发起瞬移")
    # 当前 0 只在框内，瞬移后命中 1 只：命中数 +1 → 允许发起。
    gain = [mt(250.0)]
    if not combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="aoe", targets=gain, min_targets=1
    ):
        raise AssertionError("命中数增加的有效落点应允许发起瞬移")
    return "打怪瞬移仅在落点有效命中数至少 +1 时发起；持平落点拒绝"


def cluster_landing_low_value_boundary() -> str:
    """聚怪/瞬移落点收益：conservative margin 边界不再误拒 chase_range 内目标。"""
    import json
    from world.monster_fusion import MonsterTarget

    profile = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "combat_profile.json").read_text(
            encoding="utf-8"
        )
    )
    combat = Combat(skills=SkillBook.from_profile(profile), params=load_combat_params())

    def mt(dx: float, track_id: int = 1) -> MonsterTarget:
        return MonsterTarget.from_dict(_monster(dx, track_id=track_id))

    # 实际落点=600+130=730；群体治愈框半宽 210，保守落点=718。
    # 目标 cx=936/940：保守距离 218/222 出框，但实际落点距离 206/210 在框内且都在 chase_range 320 内。
    boundary = [mt(336.0, 1), mt(340.0, 2)]
    if not combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="群体治愈", targets=boundary, min_targets=2,
        cluster_lure=True,
    ):
        raise AssertionError("保守 margin 边界不应误判 cluster_lure landing_low_value")
    far = [mt(650.0, 1), mt(660.0, 2)]
    if combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, skill_name="群体治愈", targets=far, min_targets=2,
        cluster_lure=True,
    ):
        raise AssertionError("远超 chase_range 的落点仍应拒绝 landing_low_value")
    # 单目标追击边界：new_dx 已扣 margin，不应在 chase_range 上再扣一次。
    if not combat._teleport_landing_worthwhile(  # noqa: SLF001
        1, 130.0, target=mt(430.0, 9)
    ):
        raise AssertionError("目标在 chase_range 内不应因 margin 重复扣减被拒")
    if combat._teleport_landing_worthwhile(1, 130.0, target=mt(440.0, 9)):  # noqa: SLF001
        raise AssertionError("超出 chase_range 的目标应拒绝瞬移")
    return "group heal 保守落点边界(实际 206/210px<=210)允许瞬移；far>320px 拒绝；chase_range 不再双扣 margin"


def flash_hold_missing_damage_warning() -> str:
    """flash_hold_sec 开启但未配置 skill_damage_pct 时给出诊断提示，不写死伤害百分比。"""
    profile = _profile()
    profile["combat"]["flash_hold_sec"] = 0.6
    profile["combat"]["blind_recast"] = {
        "enabled": False, "skill_damage_pct": {}
    }
    combat = _combat(profile=profile)
    warning = combat.flash_hold_config_warning()
    if "flash_hold_sec" not in warning or "skill_damage_pct" not in warning:
        raise AssertionError(f"缺 skill_damage_pct 应有明确诊断提示: {warning}")
    profile2 = _profile()
    profile2["combat"]["flash_hold_sec"] = 0.6
    profile2["combat"]["blind_recast"] = {
        "enabled": False, "skill_damage_pct": {"normal": 30.0, "aoe": 30.0}
    }
    if _combat(profile=profile2).flash_hold_config_warning():
        raise AssertionError("已配置 skill_damage_pct 时不应误报告警")
    return "flash_hold_sec>0 且 skill_damage_pct 缺失时提示不写死伤害/不空打尸体；配置齐全时无告警"


def cluster_teleport_min_targets_relaxed() -> str:
    """聚怪瞬移门槛放宽：当前 0 命中、落点可命中 >=2 时允许发起（旧门槛=3 会拒绝）。"""
    section = {
        "enabled": True,
        "min_cluster_size": 2,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.5,
        "use_teleport": True,
        "target_names": [],
    }
    combat = _combat()
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    combat.set_teleport_config(
        {
            "enabled": True,
            "key": "e",
            "horizontal_dist_px": 150.0,
            "min_confirm_dist_px": 40.0,
            "press_sec": 0.05,
            "press_min_sec": 0.05,
            "press_max_sec": 0.05,
            "confirm_sec": 0.25,
            "cooldown_sec": 0.6,
            "cooldown_min_sec": 0.6,
            "cooldown_max_sec": 0.6,
            "walk_edge_margin_px": 30.0,
            "walk_min_dist_px": 300.0,
            "walk_speed_scale_min": 0.8,
            "walk_prefer_margin_px": 8.0,
            "guard_sec": 0.35,
            "direction_pre_hold_sec": 0.0,
            "up_pre_hold_sec": 0.0,
            "up_post_hold_sec": 0.0,
        }
    )
    combat.set_teleport_available(True)
    targets = [_monster(250.0, track_id=1), _monster(300.0, track_id=2)]
    decision = combat.update(_world(targets), 1.0)
    if decision.reason not in ("combat:teleport", "combat:teleport_pre"):
        raise AssertionError(f"聚怪落点能增加命中数时应允许发起瞬移: {decision}")
    if decision.request is None or "e" not in decision.request.keys:
        raise AssertionError(f"聚怪瞬移未下发瞬移键: {decision}")
    return "聚怪瞬移门槛按当前命中数放宽，落点可增加命中时允许发起"


def cluster_diag_and_short_cooldown() -> str:
    """聚怪跳过原因可观测；max_walk 只进短冷却；可控开关允许聚怪优先于远距单体。"""
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.8,
        "lure_switch_guard_sec": 0.2,
        "max_walk_cooldown_sec": 0.5,
        "prefer_over_single": False,
        "use_teleport": False,
        "target_names": [],
    }
    far = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]

    rooted = _combat()
    rooted.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    rooted.set_clustering_params(section)
    rooted.set_nav_rooted(True)
    rooted.update(_world(far), 1.0)
    if rooted.runtime_state(1.0).get("clustering_diag") != "nav_rooted":
        raise AssertionError(
            f"nav_rooted 应记录 skip 原因: {rooted.runtime_state(1.0).get('clustering_diag')}"
        )

    no_ready = _combat()
    no_ready.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    no_ready.set_clustering_params(section)
    no_ready._cooldowns["aoe"] = 10.0  # noqa: SLF001
    no_ready.update(_world(far), 1.0)
    if no_ready.runtime_state(1.0).get("clustering_diag") != "no_ready_aoe":
        raise AssertionError(
            f"AoE 冷却时应记录 no_ready_aoe: {no_ready.runtime_state(1.0).get('clustering_diag')}"
        )

    no_cluster = _combat()
    no_cluster.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    no_cluster.set_clustering_params(section)
    no_cluster.update(_world([_monster(250.0, track_id=1)]), 1.0)
    if no_cluster.runtime_state(1.0).get("clustering_diag") != "no_cluster":
        raise AssertionError(
            f"无合格簇应记录 no_cluster: {no_cluster.runtime_state(1.0).get('clustering_diag')}"
        )

    profile = _profile()
    profile["combat"]["cluster_lure_max_walk_px"] = 40.0
    max_walk = _combat(profile=profile)
    max_walk.set_platform_bounds(
        lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None
    )
    max_walk.set_clustering_params(section)
    max_walk.update(_world(far), 1.0)
    if max_walk.runtime_state(1.0).get("clustering_diag") != "max_walk":
        raise AssertionError(
            f"超过 max_walk 应记录 max_walk: {max_walk.runtime_state(1.0).get('clustering_diag')}"
        )
    cd = max_walk.runtime_state(1.0).get("clustering_cooldown_sec", 0.0)
    if not (0.4 - 1e-6 <= float(cd) <= 0.5 + 1e-6):
        raise AssertionError(f"max_walk 应只进入 0.5s 短冷却而非 1.8s: {cd}")
    extra = max_walk.runtime_state(1.0).get("clustering_diag_extra") or {}
    if "delta" not in extra or float(extra.get("max_walk", 0.0)) != 40.0:
        raise AssertionError(f"max_walk 诊断应含 delta/max_walk: {extra}")
    if extra.get("tp_skip") != "use_teleport_off":
        raise AssertionError(f"未启用聚怪瞬移时应记录 tp_skip=use_teleport_off: {extra}")

    # 瞬移可用但处于冷却：max_walk 诊断应明确记录 tp_skip=cooldown。
    tp_section = dict(section, use_teleport=True)
    tp_cooldown = _combat(profile=profile)
    tp_cooldown.set_platform_bounds(
        lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None
    )
    tp_cooldown.set_clustering_params(tp_section)
    tp_cooldown.set_teleport_config(
        {
            "enabled": True,
            "key": "e",
            "horizontal_dist_px": 130.0,
            "min_confirm_dist_px": 40.0,
            "press_sec": 0.05,
            "press_min_sec": 0.05,
            "press_max_sec": 0.05,
            "confirm_sec": 0.25,
            "cooldown_sec": 0.6,
            "cooldown_min_sec": 0.6,
            "cooldown_max_sec": 0.6,
            "walk_edge_margin_px": 30.0,
            "walk_min_dist_px": 105.0,
            "walk_speed_scale_min": 0.8,
            "walk_prefer_margin_px": 8.0,
            "guard_sec": 0.35,
            "direction_pre_hold_sec": 0.0,
            "up_pre_hold_sec": 0.0,
            "up_post_hold_sec": 0.0,
        }
    )
    tp_cooldown.set_teleport_available(True)
    tp_cooldown.set_teleport_cooldown_remaining(1.0, 5.0)
    tp_cooldown.update(_world(far), 1.0)
    tp_extra = tp_cooldown.runtime_state(1.0).get("clustering_diag_extra") or {}
    if tp_extra.get("tp_skip") != "cooldown":
        raise AssertionError(f"瞬移冷却时 max_walk 诊断应记录 tp_skip=cooldown: {tp_extra}")

    # 明确回归：delta=361.6 且 tp_skip=cooldown 时只进 0.5s 短冷却，不误拉到 1.8s。
    from unittest.mock import patch
    from world.targeting import ClusterPlan

    exact = _combat(profile=profile)
    exact.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    exact.set_clustering_params(tp_section)
    exact.set_teleport_config(tp_cooldown._teleport_cfg)  # noqa: SLF001
    exact.set_teleport_available(True)
    exact.set_teleport_cooldown_remaining(1.0, 5.0)
    fake_plan = ClusterPlan(
        stand_x=961.6,
        world_x=1361.6,
        count=3,
        member_ids=(1, 2, 3),
        center_x=961.6,
        score=3.0,
    )
    with patch("brain.combat.find_best_cluster", return_value=fake_plan):
        exact.update(_world(far), 1.0)
    exact_extra = exact.runtime_state(1.0).get("clustering_diag_extra") or {}
    if exact_extra.get("delta") != 361.6:
        raise AssertionError(f"max_walk 应记录 delta=361.6: {exact_extra}")
    if exact_extra.get("tp_skip") != "cooldown":
        raise AssertionError(f"delta=361.6 应记录 tp_skip=cooldown: {exact_extra}")
    exact_cd = exact.runtime_state(1.0).get("clustering_cooldown_sec", 0.0)
    if not (0.4 - 1e-6 <= float(exact_cd) <= 0.5 + 1e-6):
        raise AssertionError(f"delta=361.6/tp_skip=cooldown 不得误延长聚怪冷却: {exact_cd}")

    # 开关关闭：单体可出招时记录 single_override 并正常普攻。
    single_profile = _profile()
    for skill in single_profile["combat"]["skills"]:
        if skill["name"] == "normal":
            skill["reach_x_px"] = 280.0
    single = _combat(profile=single_profile)
    single.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    single.set_clustering_params(dict(section, prefer_over_single=False))
    # 框内 1 只进单体，AoE 未达门槛且开关关闭：记录 single_override 并正常普攻。
    single_res = single.update(_world([_monster(100.0, track_id=1)]), 1.0)
    if single_res.reason != "cast:normal":
        raise AssertionError(f"关闭开关时应回退单攻: {single_res}")
    if single.runtime_state(1.0).get("clustering_diag") != "single_override":
        raise AssertionError(
            f"单体截胡应记录 single_override: {single.runtime_state(1.0).get('clustering_diag')}"
        )

    # 开关开启：远距单体可出招但存在有效 3 怪簇且 AoE 就绪时优先聚怪。
    prefer = _combat(profile=single_profile)
    prefer.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    prefer.set_clustering_params(dict(section, prefer_over_single=True))
    prefer_res = prefer.update(_world(far), 1.0)
    if prefer_res.reason != "cluster_lure":
        raise AssertionError(f"开关开启时应优先聚怪而非单体截胡: {prefer_res}")
    if prefer.runtime_state(1.0).get("clustering_diag") != "lure":
        raise AssertionError(
            f"聚怪激活应记录 lure: {prefer.runtime_state(1.0).get('clustering_diag')}"
        )
    return (
        "聚怪 diag 可区分 nav_rooted/no_ready_aoe/no_cluster/max_walk/single_override/lure；"
        "max_walk 仅 0.5s 短冷却；prefer_over_single 开启时聚怪优先于远距单体"
    )


def blind_recast_bridges_flash() -> str:
    profile = _profile()
    profile["combat"]["blind_recast"] = {
        "enabled": True,
        "window_sec": 1.0,
        "max_casts": 3,
        "move_tolerance_px": 20.0,
        "skill_damage_pct": {"normal": 60.0},
    }
    combat = _combat(profile=profile)
    first = combat.update(_world([_monster(100.0, track_id=5)]), 1.0)
    if not first.active or first.request is None or first.request.keys != ("ctrl",):
        raise AssertionError(f"首发出招失败: {first}")
    # 受击闪白：目标变为不可攻击（extrapolated），原地应盲续放同一技能。
    flash_world = _world([_monster(100.0, attackable=False, track_id=5)])
    second = combat.update(flash_world, 1.31)
    if not second.active or second.request is None or second.request.keys != ("ctrl",):
        raise AssertionError(f"闪白期间应盲续放同一技能: {second}")
    # 估算累计 120% 已击杀：不再盲续放。
    third = combat.update(flash_world, 1.62)
    if third.active and third.request is not None and third.request.keys == ("ctrl",):
        raise AssertionError(f"估算已击杀不得继续空放: {third}")
    # 角色离开原站位后不得盲续放。
    combat2 = _combat(profile=profile)
    combat2.update(_world([_monster(100.0, track_id=7)]), 1.0)
    moved = _world([_monster(100.0, attackable=False, track_id=7)])
    moved = type(moved)(**{**moved.__dict__, "wx": 1080.0, "eff_x": 1080.0})
    after_move = combat2.update(moved, 1.31)
    if after_move.active and after_move.request is not None and after_move.request.keys == ("ctrl",):
        raise AssertionError(f"位移后不得盲续放: {after_move}")
    return "闪白盲续放 1 次后按估算击杀停止 / 位移后不续放"


def dying_or_stale_does_not_refresh_clues() -> str:
    """dying/dead 与过期框不得刷新 _last_target_seen_at/评估窗，也不得阻塞空落点确认。"""
    c = _combat()
    c._teleport_eval_until = 3.0  # noqa: SLF001
    dying = _monster(60.0, track_id=1)
    dying.update(
        state="dying",
        attackable=False,
        is_fresh=False,
        gate_reason="dying",
        extrapolated=False,
        misses=0,
        obs_age=0.0,
    )
    c.update(_world([dying]), 1.0)
    if c._last_target_seen_at > -1e12:  # noqa: SLF001
        raise AssertionError("dying 框不得刷新 _last_target_seen_at")
    if c._teleport_eval_empty_since != 0.0:  # noqa: SLF001
        raise AssertionError("dying 框不得清零评估窗空确认起点")
    confirm = 2.0 * float(c._p.get("cast_lock_poll_sec", 0.05))
    if c._teleport_eval_confirmed_empty(1.0):  # noqa: SLF001
        raise AssertionError("空落点首次确认应只记录起点")
    if not c._teleport_eval_confirmed_empty(1.0 + confirm + 0.02):  # noqa: SLF001
        raise AssertionError("dying 框不得阻塞瞬移空落点评估确认")

    c2 = _combat()
    c2._teleport_eval_until = 3.0  # noqa: SLF001
    stale = _monster(60.0, track_id=2)
    stale.update(
        attackable=False,
        gate_reason="extrapolated",
        extrapolated=True,
        is_fresh=False,
        misses=2,
        obs_age=0.9,
    )
    c2.update(_world([stale]), 1.0)
    if c2._last_target_seen_at > -1e12:  # noqa: SLF001
        raise AssertionError("过期 extrapolated 框不得刷新目标线索时间")

    c3 = _combat()
    c3.update(_world([_monster(60.0, track_id=3)]), 1.0)
    if abs(c3._last_target_seen_at - 1.0) > 1e-9:  # noqa: SLF001
        raise AssertionError("有效 attackable 存活目标应刷新目标线索时间")
    return "dying/dead 与过期框不刷新线索、不阻塞空落点确认；存活目标正常刷新"


def _pure_aoe_profile(min_targets: int = 1) -> dict:
    """纯群攻夹具：仅一个 aoe_only 技能，短射程/短扫描半径便于验证追怪兜底。"""
    profile = _profile()
    aoe = next(item for item in profile["combat"]["skills"] if item["name"] == "aoe")
    skill = dict(aoe)
    skill["enabled"] = True
    skill["mode"] = "aoe_only"
    skill["aoe_min_targets"] = int(min_targets)
    skill["reach_x_px"] = 100.0
    skill["behind_x_px"] = 100.0
    profile["combat"]["skills"] = [skill]
    profile["combat"]["aoe_scan_radius_px"] = 100.0
    return profile


def pure_aoe_chases_out_of_box() -> str:
    """纯群攻 aoe_min_targets=1：同平台框外目标应短追；超程或门槛>1 仍不追。"""
    combat = _combat(profile=_pure_aoe_profile(1))
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    # dx=230 在 AoE 框(±100)与扫描覆盖(100+100)外，但仍在 chase_range=320 内、同平台 dy=0。
    decision = combat.update(_world([_monster(230.0, track_id=1)]), 1.0)
    if decision.reason != "chase" or decision.request is None:
        raise AssertionError(f"纯群攻 aoe_min_targets=1 应追框外近怪: {decision}")
    if tuple(decision.request.keys) != ("right",):
        raise AssertionError(f"追怪方向错误: {decision.request.keys}")

    far = _combat(profile=_pure_aoe_profile(1))
    far.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    far_decision = far.update(_world([_monster(400.0, track_id=1)]), 1.0)
    if far_decision.reason != "out_of_range" or far_decision.active:
        raise AssertionError(f"超出 chase_range 不得追: {far_decision}")

    need2 = _combat(profile=_pure_aoe_profile(2))
    need2.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    blocked = need2.update(_world([_monster(230.0, track_id=1)]), 1.0)
    if blocked.reason != "out_of_range" or blocked.active:
        raise AssertionError(f"aoe_min_targets>1 纯群攻不应追零散单怪: {blocked}")
    return "纯群攻 aoe_min_targets=1 可追框外近怪；超 chase_range 或 aoe_min_targets>1 仍不追"


def pure_aoe_single_target_clustering_disabled() -> str:
    """纯群攻 aoe_min_targets=1：即使配置误开 clustering，也不产生 max_walk 空循环。"""
    section = {
        "enabled": True,
        "min_cluster_size": 1,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.8,
        "max_walk_cooldown_sec": 1.2,
        "prefer_over_single": True,
        "use_teleport": False,
        "target_names": [],
    }
    combat = _combat(profile=_pure_aoe_profile(1))
    combat.set_platform_bounds(lambda plat_id: (0.0, 5000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    if combat.clustering_params.enabled:
        raise AssertionError("纯群攻 aoe_min_targets=1 应强制禁用聚怪")
    far = [_monster(250.0, track_id=1), _monster(300.0, track_id=2), _monster(350.0, track_id=3)]
    combat.update(_world(far), 1.0)
    state = combat.runtime_state(1.0)
    if state.get("clustering_diag") == "max_walk" or state.get("clustering_diag_extra"):
        raise AssertionError(f"纯群攻 aoe_min_targets=1 不应进入 max_walk 聚怪空循环: {state}")
    # 有单攻或 aoe_min_targets>=2 时聚怪仍按配置启用。
    need2 = _combat(profile=_pure_aoe_profile(2))
    need2.set_platform_bounds(lambda plat_id: (0.0, 5000.0) if plat_id == 1 else None)
    need2.set_clustering_params(section)
    if not need2.clustering_params.enabled:
        raise AssertionError("aoe_min_targets>=2 时聚怪不应被误禁用")
    return "纯群攻 aoe_min_targets=1 聚怪自动禁用且零 max_walk 空循环；多目标群攻保留聚怪"


def traveling_chase_after_cluster_none() -> str:
    """移动途中聚怪返回 None 后：允许单目标策略下短追，而不是立刻 out_of_range。"""
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.5,
        "use_teleport": False,
    }
    profile = _pure_aoe_profile(1)
    # 追加一个低优先级单攻：技能组合不再是「纯群攻 aoe_min_targets=1」，
    # 聚怪保持有效以覆盖「聚怪返回 None 后短追」路径（纯群攻单目标聚怪会被自动禁用）。
    single = dict(
        next(item for item in _profile()["combat"]["skills"] if item["name"] == "normal")
    )
    single["enabled"] = True
    profile["combat"]["skills"].append(single)
    profile["combat"]["travel_allow_single_attack"] = True
    one = [_monster(230.0, track_id=1)]

    combat = _combat(profile=profile)
    combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    combat.set_clustering_params(section)
    combat.set_traveling(True)
    decision = combat.update(_world(one), 1.0)
    if decision.reason != "chase" or decision.request is None:
        raise AssertionError(f"traveling 聚怪无簇后应短追同平台近怪: {decision}")
    if tuple(decision.request.keys) != ("right",):
        raise AssertionError(f"traveling 追怪方向错误: {decision.request.keys}")
    if combat.runtime_state(1.0).get("clustering_diag") != "no_cluster":
        raise AssertionError(
            f"应确实经过聚怪 no_cluster 分支: {combat.runtime_state(1.0).get('clustering_diag')}"
        )

    # nav_rooted：关键发射/对齐阶段仍禁止追怪，直接交还。
    rooted = _combat(profile=profile)
    rooted.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    rooted.set_clustering_params(section)
    rooted.set_traveling(True)
    rooted.set_nav_rooted(True)
    blocked = rooted.update(_world(one), 1.0)
    if blocked.reason != "out_of_range" or blocked.active:
        raise AssertionError(f"nav_rooted 时不得追怪: {blocked}")

    # travel_allow_single_attack=False：保持原策略不开追。
    off_profile = _pure_aoe_profile(1)
    off_profile["combat"]["travel_allow_single_attack"] = False
    off = _combat(profile=off_profile)
    off.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 1 else None)
    off.set_clustering_params(section)
    off.set_traveling(True)
    closed = off.update(_world(one), 1.0)
    if closed.reason != "out_of_range" or closed.active:
        raise AssertionError(f"关闭单目标停步后仍应交还 Patrol: {closed}")
    return (
        "traveling 且 travel_allow_single、非 nav_rooted：聚怪无簇后短追同平台近怪；"
        "nav_rooted 或关闭单目标停步仍 out_of_range"
    )


def cluster_max_walk_tp_cooldown_short() -> str:
    """max_walk 撞瞬移冷却只退避到瞬移恢复；landing_low_value 仍罚满长冷却。"""
    section = {
        "enabled": True,
        "min_cluster_size": 3,
        "window_half_width_px": 100.0,
        "dy_min_px": -40.0,
        "dy_max_px": 80.0,
        "edge_margin_px": 36.0,
        "switch_hysteresis_px": 35.0,
        "min_gain_targets": 1,
        "settle_hold_sec": 0.1,
        "lure_budget_sec": 1.2,
        "lure_cooldown_sec": 1.8,
        "max_walk_cooldown_sec": 1.2,
        "prefer_over_single": False,
        "use_teleport": True,
        "target_names": [],
    }
    tp_cfg = {
        "enabled": True,
        "key": "e",
        "horizontal_dist_px": 130.0,
        "min_confirm_dist_px": 40.0,
        "press_sec": 0.05,
        "press_min_sec": 0.05,
        "press_max_sec": 0.05,
        "confirm_sec": 0.25,
        "cooldown_sec": 0.6,
        "cooldown_min_sec": 0.6,
        "cooldown_max_sec": 0.6,
        "walk_edge_margin_px": 30.0,
        "walk_min_dist_px": 105.0,
        "walk_speed_scale_min": 0.8,
        "walk_prefer_margin_px": 8.0,
        "guard_sec": 0.35,
        "direction_pre_hold_sec": 0.0,
        "up_pre_hold_sec": 0.0,
        "up_post_hold_sec": 0.0,
    }
    profile = _profile()
    profile["combat"]["cluster_lure_max_walk_px"] = 40.0
    near_cluster = [
        _monster(250.0, track_id=1),
        _monster(300.0, track_id=2),
        _monster(350.0, track_id=3),
    ]

    # 瞬移剩余冷却仅 0.3s：max_walk 只退避 0.3s，不得罚满 1.2s。
    cooling = _combat(profile=profile)
    cooling.set_platform_bounds(lambda plat_id: (0.0, 5000.0) if plat_id == 1 else None)
    cooling.set_clustering_params(section)
    cooling.set_teleport_config(tp_cfg)
    cooling.set_teleport_available(True)
    cooling.set_teleport_cooldown_remaining(1.0, 0.3)
    cooling.update(_world(near_cluster), 1.0)
    info = cooling.runtime_state(1.0)
    if info.get("clustering_diag") != "max_walk":
        raise AssertionError(f"应命中 max_walk 诊断: {info.get('clustering_diag')}")
    extra = info.get("clustering_diag_extra") or {}
    if extra.get("tp_skip") != "cooldown":
        raise AssertionError(f"诊断应保留 tp_skip=cooldown: {extra}")
    cd = float(info.get("clustering_cooldown_sec", 0.0))
    if not (0.25 - 1e-6 <= cd <= 0.31 + 1e-6):
        raise AssertionError(f"瞬移冷却碰撞应只退避到剩余冷却(~0.3s)，实际 {cd}")

    # landing_low_value：非冷却类拒绝仍按 max_walk_cooldown_sec=1.2s 退避。
    far_targets = [
        _monster(500.0, track_id=1),
        _monster(550.0, track_id=2),
        _monster(600.0, track_id=3),
    ]
    landing = _combat(profile=profile)
    landing.set_platform_bounds(lambda plat_id: (0.0, 5000.0) if plat_id == 1 else None)
    landing.set_clustering_params(section)
    landing.set_teleport_config(tp_cfg)
    landing.set_teleport_available(True)
    landing.update(_world(far_targets), 1.0)
    l_info = landing.runtime_state(1.0)
    if l_info.get("clustering_diag") != "max_walk":
        raise AssertionError(f"远距无收益瞬移应回落到 max_walk: {l_info.get('clustering_diag')}")
    l_extra = l_info.get("clustering_diag_extra") or {}
    if l_extra.get("tp_skip") != "landing_low_value":
        raise AssertionError(f"诊断应记录 landing_low_value: {l_extra}")
    l_cd = float(l_info.get("clustering_cooldown_sec", 0.0))
    if not (1.15 - 1e-6 <= l_cd <= 1.20 + 1e-6):
        raise AssertionError(f"landing_low_value 仍应罚满 1.2s 长冷却，实际 {l_cd}")
    return (
        "max_walk 撞瞬移冷却仅退避到剩余冷却(0.3s，不罚满 1.2s)；"
        "landing_low_value 仍按 max_walk_cooldown_sec=1.2s 退避"
    )


def engagement_active_route_commitment() -> str:
    """连续战斗承诺：施法锁/追怪与 AoE 预算内为真，预算耗尽或交还后为假。"""
    combat = _combat()
    if combat.engagement_active(0.0):
        raise AssertionError("未出招/未追击/无动作锁时不应处于战斗承诺")
    combat._cast_lock_until = 7.0  # noqa: SLF001
    if not combat.engagement_active(6.9):
        raise AssertionError("施法前摇锁内应视为战斗承诺")
    if combat.engagement_active(7.1):
        raise AssertionError("前摇锁过期且无近期出招应退出战斗承诺")
    combat._cast_lock_until = 0.0  # noqa: SLF001
    combat._chase_until = 5.0  # noqa: SLF001
    if not combat.engagement_active(4.9):
        raise AssertionError("追怪预算未耗尽时应视为战斗承诺")
    if combat.engagement_active(5.1):
        raise AssertionError("追怪预算耗尽后应允许巡路恢复")
    combat._chase_until = 0.0  # noqa: SLF001
    combat._aoe_until = 6.0  # noqa: SLF001
    if not combat.engagement_active(5.9):
        raise AssertionError("AoE 走位预算未耗尽时应视为战斗承诺")
    if combat.engagement_active(6.1):
        raise AssertionError("AoE 预算到期后应退出战斗承诺")
    combat._aoe_until = 6.0  # noqa: SLF001
    combat.release_control()
    if combat.engagement_active(5.9):
        raise AssertionError("交还 Patrol 后应清除 AoE/追怪瞬态承诺")
    return "前摇锁/追怪预算/AoE 预算内为真；到期或交还后为假"


def combat_intent_snapshot() -> str:
    """只读战斗意图快照：目标/站位/聚怪坐标/贴边拒战/归一化类型/真实范围参数。"""
    data = _profile()
    data["combat"]["edge_knockback_margin_px"] = 160.0
    combat = _combat(profile=data)
    combat.set_clustering_params(
        _cluster_params(
            enabled=True,
            window_half_width_px=185.0,
            dy_min_px=-42.0,
            dy_max_px=84.0,
        )
    )
    # 1) 正常出招：target_track_id / intent_kind=cast / ranges 全部来自生效配置。
    decision = combat.update(_world([_monster(40.0, track_id=7)]), 1.0)
    if not decision.active or not decision.reason.startswith("cast:"):
        raise AssertionError(f"用例应进入正常出招: {decision}")
    state = combat.intent_state(1.0)
    if state["target_track_id"] != 7:
        raise AssertionError(f"target_track_id 应为锁定目标: {state}")
    if state["intent_kind"] != "cast":
        raise AssertionError(f"出招意图应归一化为 cast: {state}")
    if state["edge_guard_active"]:
        raise AssertionError(f"安全区不应贴边拒战: {state}")
    ranges = state["ranges"]
    if not isinstance(ranges, dict):
        raise AssertionError(f"ranges 应为字典: {state}")
    reach = ranges.get("reach") or {}
    if abs(float(reach.get("reach_x", 0.0)) - 120.0) > 1e-6:
        raise AssertionError(f"ranges.reach 应复用 reach_box: {reach}")
    chase = ranges.get("chase") or {}
    if (
        abs(float(chase.get("range_x", 0.0)) - 320.0) > 1e-6
        or abs(float(chase.get("dy_min", 0.0)) - (-35.0)) > 1e-6
        or abs(float(chase.get("dy_max", 0.0)) - 65.0) > 1e-6
    ):
        raise AssertionError(f"chase 范围应来自配置: {chase}")
    cluster = ranges.get("cluster") or {}
    if (
        not cluster.get("enabled")
        or abs(float(cluster.get("window_half_width", 0.0)) - 185.0) > 1e-6
        or abs(float(cluster.get("dy_min", 0.0)) - (-42.0)) > 1e-6
        or abs(float(cluster.get("dy_max", 0.0)) - 84.0) > 1e-6
    ):
        raise AssertionError(f"cluster 参数应来自生效 ClusterParams: {cluster}")
    if abs(float(ranges.get("edge_knockback_margin_px", 0.0)) - 160.0) > 1e-6:
        raise AssertionError(f"edge_knockback_margin_px 应为生效配置: {ranges}")

    # 2) 走位/聚怪意图透传：aoe_stand_x（屏幕 cx 坐标）与 cluster_world_x（世界 X）。
    combat.last_decision = CombatDecision(
        True, None, "aoe_reposition", target_track_id=7, skill="aoe", aoe_stand_x=612.5
    )
    combat._cluster_world_x = 1042.0  # noqa: SLF001 - 测试直接注入聚怪锁点
    state = combat.intent_state(1.0)
    if state["intent_kind"] != "aoe_reposition":
        raise AssertionError(f"aoe_reposition 意图映射错误: {state}")
    if abs(float(state["aoe_stand_x"]) - 612.5) > 1e-6:
        raise AssertionError(f"aoe_stand_x 透传错误: {state}")
    if abs(float(state["cluster_world_x"]) - 1042.0) > 1e-6:
        raise AssertionError(f"cluster_world_x 透传错误: {state}")

    # 3) 贴边拒战：edge_guard_active + intent_kind=edge_blocked，且不再带旧目标。
    edge_combat = _combat(profile=data)
    edge_combat.set_platform_bounds(lambda plat_id: (1310.0, 2200.0) if plat_id == 3 else None)
    edge_world = WorldState(
        wx=1372.0,
        wy=-386.0,
        vx=0.0,
        vy=0.0,
        eff_x=1372.0,
        plat_id=3,
        rope_id=None,
        monsters=[_monster(48.0, track_id=8)],
    )
    blocked = edge_combat.update(edge_world, 2.0)
    if blocked.reason != "edge_guard_blocked":
        raise AssertionError(f"用例应触发贴边拒战: {blocked}")
    edge_state = edge_combat.intent_state(2.0)
    if not edge_state["edge_guard_active"] or edge_state["intent_kind"] != "edge_blocked":
        raise AssertionError(f"贴边拒战意图暴露错误: {edge_state}")
    if edge_state["target_track_id"] is not None:
        raise AssertionError(f"贴边拒战不应继续锁定目标: {edge_state}")

    # 4) 归一化映射覆盖列表内全部类型。
    mapping = {
        "cast:群体治愈": "cast",
        "turn_left": "turn",
        "aoe_turn_right": "turn",
        "chase": "chase",
        "aoe_reposition": "aoe_reposition",
        "cluster_lure": "cluster_lure",
        "cluster_settle": "cluster_settle",
        "combat:teleport_pre": "teleport",
        "combat:teleport": "teleport",
        "hold_attack_empty": "hold",
        "edge_guard_blocked": "edge_blocked",
        "no_target": "idle",
    }
    for reason, expected in mapping.items():
        got = normalize_intent_kind(reason)
        if got != expected:
            raise AssertionError(f"normalize_intent_kind({reason!r})={got!r}, 期望 {expected!r}")
    if normalize_intent_kind("chase", guard_focus=True) != "guard":
        raise AssertionError("守卫焦点下追击意图应归一化为 guard")
    return (
        "target/aoe_stand_x/cluster_world_x/edge_guard_active/intent_kind/ranges 全部只读透传，"
        "贴边拒战为 edge_blocked 且不锁旧目标"
    )


_OFFLINE_TESTS = (
    ("combat_teleport", combat_teleport),
    ("dying_clue", dying_or_stale_does_not_refresh_clues),
    ("combat_teleport_landing_eval", combat_teleport_landing_and_eval),
    ("combat_teleport_job_gate", combat_teleport_job_gate),
    ("skill_modes", skill_modes_generic),
    ("travel_flash", travel_flash_hold_policy),
    ("hold_post_lock", hold_attack_post_lock_buffer),
    ("teleport_eval_cluster", teleport_eval_cluster_budget),
    ("teleport_landing_filter", teleport_landing_filter),
    ("combat_teleport_guard", combat_teleport_guard),
    ("aoe_turn_timer", aoe_turn_timer_isolated),
    ("clustering_filters", clustering_filters),
    ("clustering_edge", clustering_edge_clamp),
    ("clustering_hysteresis", clustering_hysteresis),
    ("clustering_flow", clustering_lure_flow),
    ("clustering_aoe_gate", clustering_aoe_gate_and_mutex),
    ("traveling_cluster", traveling_triggers_cluster_lure),
    ("aoe_abort_no_cluster_tie", aoe_abort_does_not_chill_cluster),
    ("hold_post_lock_clue", hold_post_lock_requires_recent_clue),
    ("hold_attack_flash_buffer", hold_attack_flash_recovery_buffer),
    ("hold_empty_release", hold_attack_empty_early_release),
    ("real_baseline", real_config_baseline),
    ("pure_aoe_chase", pure_aoe_chases_out_of_box),
    ("pure_aoe_no_cluster", pure_aoe_single_target_clustering_disabled),
    ("traveling_chase", traveling_chase_after_cluster_none),
    ("cluster_tp_cooldown", cluster_max_walk_tp_cooldown_short),
    ("cluster_landing_boundary", cluster_landing_low_value_boundary),
    ("teleport_landing_gain", teleport_landing_requires_hit_gain),
    ("flash_hold_no_damage", flash_hold_missing_damage_warning),
    ("cluster_teleport_min", cluster_teleport_min_targets_relaxed),
    ("cluster_diag", cluster_diag_and_short_cooldown),
    ("safety", safety_overrides_all),
    ("event", event_overrides_combat),
    ("combat", combat_overrides_patrol),
    ("nav_busy", nav_busy_blocks_combat),
    ("patrol", patrol_when_no_target),
    ("handover", handover_from_combat),
    ("grounded", grounded_gate),
    ("no_attackable", no_attackable_no_cast),
    ("single", single_skill),
    ("turn", turn_to_target_behind),
    ("chase_filter", chase_filters_and_sticky),
    ("aoe", aoe_skill),
    ("aoe_threshold", aoe_below_threshold),
    ("cooldown", cooldown_blocks),
    ("cast_lock", cast_lock_blocks_movement),
    ("face_lock", cast_lock_locks_facing),
    ("face_lock_fail", face_lock_failure_does_not_block),
    ("hold", hold_attack_grace),
    ("chase", chase_moves_toward_target),
    ("chase_budget", chase_budget_exhausted),
    ("engagement_active", engagement_active_route_commitment),
    ("aoe_stand", aoe_stand_scan),
    ("nav_reset", handover_resets_navigator),
    ("combat_reset", combat_reset_clears_state),
    ("cast_locked_expire", cast_locked_expires),
    ("release_cooldown", release_keeps_cooldown),
    ("release_cast_lock", release_keeps_cast_lock),
    ("release_abort", release_keeps_chase_abort),
    ("chase_aligned", chase_aligned_holds_still),
    ("aoe_bounds", aoe_stand_bounds),
    ("aoe_turn", aoe_stand_turn_facing),
    ("aoe_turn_at_stand", aoe_turn_to_best_facing),
    ("aoe_pending", aoe_reposition_when_threshold_unmet),
    ("aoe_bounds_guard", aoe_reposition_bounds_guard),
    ("aoe_edge_margin", aoe_reposition_edge_margin),
    ("edge_knockback_guard", edge_knockback_guard),
    ("edge_guard_priority", edge_guard_priority_handover),
    ("nav_rooted_teleport", nav_rooted_blocks_teleport),
    ("patrol_cross_platform_edge", patrol_cross_platform_edge_blocked),
    ("cluster_early_exit", clustering_early_exit_clears_transient),
    ("nav_rooted_cast", nav_rooted_blocks_reposition_allows_cast),
    ("cluster_lure_guard", cluster_lure_switch_guard),
    ("config", config_loads),
    ("skill_enabled", skill_enabled_filter),
    ("reach_box", reach_box_exposed),
    ("intent_state", combat_intent_snapshot),
    ("blind_recast", blind_recast_bridges_flash),
    ("purity", purity),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4.5 Combat/Brain 自检（离线）")
    parser.add_argument("--only", choices=[name for name, _ in _OFFLINE_TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
        if args.only and name != args.only:
            continue
        try:
            print(f"[PASS] {name}: {test()}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
