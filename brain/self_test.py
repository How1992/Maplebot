"""T3.5 Patrol + 运行时主循环 + F12 急停单元测试：不依赖游戏与硬件。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.self_test
"""

from __future__ import annotations

import ast
import sys
import tempfile

from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import BrainDecision
from brain.combat import CombatDecision
from brain.patrol import Patrol, Waypoint, load_patrol_params
from contracts import COMBAT, NAV, OVERRIDE, KeyRequest, ObservationPacket, RoutePlan, RouteStep, UIStateSnapshot, WorldState
from input.arbiter import CommandArbiter
from input.hotkey import EmergencyHotkey
from input.input_service import InputService
from input.transport import Transport
from motion.navigator import Navigator, load_navigator_params
from planner.map_compiler import CompiledMap, compile_map, load_compiler_params
from planner.path_planner import PathPlanner, edge_key
from runtime import BotRuntime

_FORBIDDEN_IMPORTS = {"input", "perception", "planner", "motion", "cv2", "numpy", "ctypes", "serial"}


def _world(
    x: float,
    y: float = 300.0,
    plat_id: int | None = 0,
    vx: float = 0.0,
    vy: float = 0.0,
) -> WorldState:
    return WorldState(
        wx=x, wy=y, vx=vx, vy=vy, eff_x=x, plat_id=plat_id, rope_id=None
    )


def _params(**overrides) -> dict:
    base = load_patrol_params()
    # 既有顺序巡逻用例显式关闭动态热点；动态用例在各自用例里传 hotspot 配置启用。
    base["hotspot"] = {"enabled": False}
    base.update(overrides)
    return base


class _RecorderTransport(Transport):
    """记录所有下发的键位集合，用于验证「急停后不粘键」。"""

    def __init__(self) -> None:
        self.history: list[frozenset[str]] = []
        self.pressed: frozenset[str] = frozenset()
        self.abs_moves: list[tuple[int, int]] = []
        self.clicks: list[tuple[str, int]] = []

    def keyboard(self, keys) -> None:
        self.pressed = frozenset(keys)
        self.history.append(self.pressed)

    def mouse_move(self, dx: int, dy: int) -> None:
        pass

    def mouse_move_abs(self, x: int, y: int) -> None:
        self.abs_moves.append((int(x), int(y)))

    def click(self, button: str = "left", count: int = 1) -> None:
        self.clicks.append((str(button), int(count)))

    def key_up_all(self) -> None:
        self.pressed = frozenset()
        self.history.append(frozenset())

    def close(self) -> None:
        self.key_up_all()


class _FakeEngine:
    """只实现 BotRuntime 用到的最小接口。"""

    def __init__(self) -> None:
        self.hooks = []
        self.snapshot: UIStateSnapshot | None = None
        self.map_id: int | None = 1

    def add_tick_hook(self, hook) -> None:
        self.hooks.append(hook)

    def latest_snapshot(self) -> UIStateSnapshot | None:
        return self.snapshot

    def pulse(self) -> None:
        for hook in self.hooks:
            hook(ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None), None)


class _FakeAlerts:
    def __init__(self, match) -> None:
        self._match = match

    def match_of(self, name: str):
        return self._match


class _FakeFrame:
    shape = (768, 1366, 3)
    size = 768 * 1366 * 3


class _FakeSafety:
    lie_autoclick = {
        "enabled": True,
        "alert": "lie_detector_done",
        "button_offset": (257, 129),
        "screen_size": (1920, 1080),
        "frame_origin": (277, 167),
        "button": "left",
        "click_count": 1,
        "click_cooldown_sec": 1.0,
        "max_clicks": 2,
    }

    def reset(self) -> None:
        pass


def _snapshot(world: WorldState, ready: bool = True, map_id: int = 1) -> UIStateSnapshot:
    return UIStateSnapshot(
        ts=0.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=world,
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=map_id,
        ready=ready,
    )


def _simple_compiled(map_id: int = 1) -> CompiledMap:
    payload = {
        "map_id": map_id,
        "name": "patrol-fixture",
        "footholds": [
            {"x1": 0, "y1": 300, "x2": 1200, "y2": 300},
        ],
        "ladders": [],
    }
    return compile_map(payload, load_compiler_params(), map_id)


def _two_tier_compiled(map_id: int = 1) -> CompiledMap:
    """上层只能 DROP 到下层、下层无法返回：两个强连通分量。"""
    payload = {
        "map_id": map_id,
        "name": "two-tier-fixture",
        "footholds": [
            {"x1": 0, "y1": 100, "x2": 400, "y2": 100},
            {"x1": 0, "y1": 400, "x2": 800, "y2": 400},
        ],
        "ladders": [],
    }
    return compile_map(payload, load_compiler_params(), map_id)


# ---------------------------------------------------------------------------
# Patrol
# ---------------------------------------------------------------------------


def patrol_arrive_debounce() -> str:
    """站进热区要连续停留满 arrive_hold_sec 才算到达，中途离开要重新计时。"""
    params = _params()
    hold = params["arrive_hold_sec"]
    patrol = Patrol([Waypoint(x=100.0, plat_id=0), Waypoint(x=400.0, plat_id=0)], params=params)

    decision = patrol.update(_world(100.0), now=0.0)
    if decision.arrived:
        raise AssertionError("刚进热区不能算到达")
    decision = patrol.update(_world(100.0), now=hold * 0.5)
    if decision.arrived:
        raise AssertionError(f"停留不足 {hold:g}s 不能算到达")
    patrol.update(_world(150.0), now=hold * 0.6)  # 离开热区
    decision = patrol.update(_world(100.0), now=hold * 0.7)
    if decision.arrived:
        raise AssertionError("中途离开后必须重新计时")
    decision = patrol.update(_world(100.0), now=hold * 0.7 + hold + 0.01)
    if not decision.arrived:
        raise AssertionError(f"连续停留满 {hold:g}s 应判到达")
    if patrol.index != 1:
        raise AssertionError(f"到达后应推进到下一个航点，实际 index={patrol.index}")
    return f"0.6s 不算到达、离开重置、满 {hold:g}s 后到达并推进到 index=1"


def patrol_platform_sticky() -> str:
    """平台粘滞：x 进热区但 plat_id 不对（从上层掠过）不算到达。"""
    params = _params()
    hold = params["arrive_hold_sec"]
    patrol = Patrol([Waypoint(x=100.0, plat_id=5)], params=params)
    for step in range(10):
        decision = patrol.update(_world(100.0, y=100.0, plat_id=9), now=step * 0.2)
        if decision.arrived:
            raise AssertionError("平台不对时不得判到达")
    if patrol.index != 0:
        raise AssertionError("不应推进航点")
    decision = patrol.update(_world(100.0, y=100.0, plat_id=5), now=5.0)
    patrol.update(_world(100.0, y=100.0, plat_id=5), now=5.0 + hold + 0.01)
    final = patrol.update(_world(100.0, y=100.0, plat_id=5), now=5.0 + hold + 0.02)
    if not (decision.reason == "dwell" or final.arrived):
        raise AssertionError("换到正确平台后应开始计时并到达")
    return "错平台 2s 不判到达；换到 P5 后正常计时到达"


def patrol_skip_unreachable() -> str:
    """不可达跳过：推进一个航点并立刻返回新航点；连续跳过达上限时标记 exhausted。"""
    params = _params(max_consecutive_skip=2)
    patrol = Patrol(
        [Waypoint(x=100.0, plat_id=0), Waypoint(x=200.0, plat_id=1), Waypoint(x=300.0, plat_id=2)],
        params=params,
    )
    decision = patrol.skip_unreachable()
    if not decision.skipped or decision.index != 1 or decision.waypoint.x != 200.0:
        raise AssertionError(f"跳过应立刻返回下一个航点，实际 {decision}")
    if decision.exhausted:
        raise AssertionError("只跳 1 次不应 exhausted")
    decision = patrol.skip_unreachable()
    if not decision.exhausted:
        raise AssertionError("连续跳过达上限应 exhausted")
    patrol.update(_world(0.0), now=0.0)
    decision = patrol.skip_unreachable()
    if decision.waypoint is None:
        raise AssertionError("轮转后仍应给出航点")
    return "跳过 1 次返回新航点、达上限标记 exhausted"


def patrol_hotspot_dynamic() -> str:
    """动态聚怪定位：按当前可见怪物簇密度切换航点，平台高度不匹配不计分。"""
    hotspot = dict(load_patrol_params()["hotspot"])
    hotspot.update(
        {
            "enabled": True,
            "cluster_radius_px": 150.0,
            "cluster_dy_px": 50.0,
            "min_targets": 1,
            "count_weight": 1.0,
            "distance_weight": 0.00035,
            "switch_margin": 0.5,
            "max_switch_distance_px": 0.0,
            "skip_cooldown_sec": 5.0,
            "target_names": [],
        }
    )
    params = _params(hotspot=hotspot)
    patrol = Patrol(
        [
            Waypoint(x=100.0, plat_id=0, radius=10.0),
            Waypoint(x=500.0, plat_id=0, radius=10.0),
            Waypoint(x=300.0, plat_id=1, radius=10.0),
        ],
        params=params,
    )
    patrol.set_surface_lookup(lambda pid, x: 100.0 if int(pid) == 0 else 200.0)

    def target(dx: float, dy: float = 0.0) -> dict:
        return {"attackable": True, "name": "小幽灵", "dx": dx, "dy": dy}

    # 世界原点 (0,100)：x500 平台0簇4只；x340 的3只若误按同高度计分会压过 x500，
    # 但它们应归属 P1(y=200) 的候选，不应被 P0 候选命中；x100 附近1只。
    monsters = [target(490), target(500), target(510), target(520)]
    monsters += [target(335), target(340), target(345)]
    monsters.append(target(95))
    world = _world(0.0, y=100.0, plat_id=0)
    world.monsters = monsters
    decision = patrol.update(world, now=0.0)
    if decision.reason != "hotspot_switch" or decision.index != 1:
        raise AssertionError(f"应按可见簇密度切到 x=500，实际 {decision}")

    # 到达 x=500 后本平台仍有可攻击怪：即使防抖时间已满也不得判定到达/推进航点。
    # 怪物 dx/dy 是相对当前角色的像素偏移，角色移动后需按新世界坐标重算。
    arrived_world = _world(500.0, y=100.0, plat_id=0)
    arrived_world.monsters = [
        target(-10), target(-5), target(0), target(5),
        target(-165), target(-160), target(-155),
        target(-400),
    ]
    patrol.update(arrived_world, now=1.0)
    blocked = patrol.update(arrived_world, now=1.0 + params["arrive_hold_sec"] + 0.01)
    if blocked.arrived or blocked.index != 1 or blocked.reason != "dwell":
        raise AssertionError(f"本平台仍有可攻击怪时不得判定到达推进航点: {blocked}")

    # 清空本平台近处怪簇后，防抖满才推进，并排除当前点改去剩余有怪的 x=100。
    arrived_world.monsters = [
        target(-165), target(-160), target(-155),
        target(-400),
    ]
    patrol.update(arrived_world, now=2.0)
    hold_total = max(
        params["arrive_hold_sec"], float(params.get("platform_clear_hold_sec", 0.0))
    )
    decision = patrol.update(arrived_world, now=2.0 + hold_total + 0.02)
    if not decision.arrived or decision.waypoint is None or decision.waypoint.x != 100.0:
        raise AssertionError(f"清完平台怪后到点应选剩余可见簇 x=100，实际 {decision}")

    # 不可达跳过：当前候选进入冷却，下一帧应选非冷却的可见簇候选。
    decision = patrol.skip_unreachable("unreachable")
    if not decision.skipped or decision.exhausted or decision.waypoint is None:
        raise AssertionError(f"热点模式跳过应立刻选下一候选，实际 {decision}")
    if decision.waypoint.x != 500.0:
        raise AssertionError(f"不可达的 x=100 已进冷却，应改选仍有可见簇的 x=500，实际 {decision}")
    return "可见簇密度选点、平台高度过滤、本平台有怪不判到达、清怪后再选、不可达冷却均正确"


# ---------------------------------------------------------------------------
# 运行时主循环
# ---------------------------------------------------------------------------


def runtime_unreachable_does_not_override() -> str:
    """不可达时必须「跳一个航点后立刻 return」，不能被空路线再跳一次。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    # 第 0 个航点指向不存在的 P99 → 规划必然为空
    patrol = Patrol(
        [Waypoint(x=100.0, plat_id=99), Waypoint(x=400.0, plat_id=0), Waypoint(x=700.0, plat_id=0)],
        params=_params(),
    )
    compiled = _simple_compiled()

    def factory(map_id: int) -> PathPlanner:
        return PathPlanner(compiled)

    runtime = BotRuntime(
        engine, service, patrol=patrol, planner_factory=factory, enable_hotkey=False
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(10.0))
    engine.pulse()
    if runtime.paused:
        raise AssertionError("单次不可达不应暂停引擎")
    if patrol.index != 1:
        raise AssertionError(f"应只跳过 1 个航点，实际 index={patrol.index}")
    if runtime.navigator.plan is not None:
        raise AssertionError("不可达时不应留下空路线")
    runtime.stop()
    return f"不可达 → 跳 1 个航点（index={patrol.index}）并立刻返回，空路线未覆盖"


class _HandoverBrain:
    """先 Combat 掌权、再交还 Patrol 的假 Brain：验证交还当帧清掉旧层残留。"""

    handover_resets_nav = True
    buff = None

    def __init__(self) -> None:
        self.owner = "Combat"
        self.calls = 0

    def reset(self) -> None:
        pass

    def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
        self.calls += 1
        if self.calls == 1:
            self.owner = "Combat"
            return BrainDecision(
                owner="Combat",
                request=KeyRequest((), COMBAT, 0.2),
                reason="combat:cast_lock",
            )
        self.owner = "Patrol"
        return BrainDecision(
            owner="Patrol",
            request=None,
            reason="patrol",
            handover_from="Combat" if self.calls == 2 else None,
        )


class _LightHandoverBrain:
    """Patrol 走路 → Combat 短暂掌权 → 因够不到怪轻微交还 Patrol。"""

    handover_resets_nav = True
    buff = None

    def __init__(self) -> None:
        self.owner = "Patrol"
        self.calls = 0

    def reset(self) -> None:
        pass

    def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
        self.calls += 1
        if self.calls == 1:
            self.owner = "Patrol"
            return BrainDecision(owner="Patrol", request=None, reason="patrol")
        if self.calls == 2:
            self.owner = "Combat"
            combat = CombatDecision(
                True, KeyRequest((), COMBAT, 0.2), "cast_lock"
            )
            return BrainDecision(
                owner="Combat",
                request=combat.request,
                reason="combat:cast_lock",
                combat=combat,
            )
        self.owner = "Patrol"
        combat = CombatDecision(False, None, "out_of_range")
        return BrainDecision(
            owner="Patrol",
            request=None,
            reason="patrol:out_of_range",
            handover_from="Combat",
            combat=combat,
        )


def runtime_light_handover_preserves_route() -> str:
    """Combat 因够不到怪轻微交还且角色仍在原平台时，保留 RoutePlan 不整条重置。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    brain = _LightHandoverBrain()
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=brain,
        enable_hotkey=False, enable_safety=False, enable_event=False,
        enable_buff=False, enable_watchdog=False,
        clock=lambda: 100.0,
    )
    runtime._combat_trace_reason = "combat:cast_lock"  # noqa: SLF001
    runtime._combat_trace_at = 100.0  # noqa: SLF001
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    if runtime.navigator.plan is None:
        raise AssertionError("第 1 帧 Patrol 应已规划路线")
    plan_before = runtime.navigator.plan
    engine.pulse()  # Combat 短暂掌权
    engine.pulse()  # 轻微交还 Patrol
    if runtime.navigator.plan is not plan_before:
        raise AssertionError("轻微交还（out_of_range）不应清空原 RoutePlan")
    if "right" not in transport.pressed:
        raise AssertionError(f"保留路线后 NAV 应立即继续下发: {transport.pressed}")
    runtime.stop()
    return "Combat out_of_range 轻微交还：保留原 RoutePlan 并继续 NAV，不整条重规划"


def runtime_handover_walk_hold() -> str:
    """Combat 以 no_target/out_of_range 交还且刚出过招+附近有存活/闪白怪时，暂缓同平台 WALK 起跑。"""
    from types import SimpleNamespace

    class _CombatStub:
        stand_max_vy_px = 40.0
        last_reason = "cast:test"
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.engaged = True

        def recently_engaged(self, now: float) -> bool:
            return bool(self.engaged)

        def active_action_lock(self, now: float) -> bool:
            return False

        def in_teleport_guard(self, now: float) -> bool:
            return False

        def is_cast_locked(self, now: float) -> bool:
            return False

        def has_ready_attack(self, world, now: float) -> bool:
            return False

        def can_attack(self, world) -> bool:
            return False

        def set_nav_rooted(self, active: bool) -> None:
            pass

        def set_traveling(self, active: bool) -> None:
            pass

        def set_potion_hold(self, active: bool) -> None:
            pass

        def release_control(self) -> None:
            pass

    class _HoldBrain:
        handover_resets_nav = True
        buff = None
        owner = "Patrol"

        def __init__(self) -> None:
            self.combat = _CombatStub()
            self.calls = 0

        def reset(self) -> None:
            self.owner = "Patrol"

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            self.calls += 1
            if self.calls == 1:
                return BrainDecision(owner="Patrol", request=None, reason="patrol")
            if self.calls == 2:
                self.owner = "Combat"
                cd = CombatDecision(True, KeyRequest((), COMBAT, 0.2), "cast_lock")
                return BrainDecision(
                    owner="Combat", request=cd.request, reason="combat:cast_lock", combat=cd
                )
            if self.calls == 3:
                self.owner = "Patrol"
                cd = CombatDecision(False, None, "no_target")
                return BrainDecision(
                    owner="Patrol", request=None, reason="patrol:no_target",
                    handover_from="Combat", combat=cd,
                )
            return BrainDecision(owner="Patrol", request=None, reason="patrol")

    engine = _FakeEngine()
    transport = _RecorderTransport()
    brain = _HoldBrain()
    runtime = BotRuntime(
        engine, InputService(transport),
        patrol=Patrol([Waypoint(x=600.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=brain,
        enable_hotkey=False, enable_safety=False, enable_event=False,
        enable_buff=False, enable_watchdog=False, enable_override=False,
        clock=lambda: 100.0,
    )
    runtime._combat_trace_reason = "combat:cast_lock"  # noqa: SLF001
    runtime._combat_trace_at = 100.0  # noqa: SLF001
    runtime.start()
    try:
        world = _world(100.0, y=300.0, plat_id=0)
        world.monsters = [
            {"attackable": True, "name": "小幽灵", "dx": 0.0, "dy": 0.0,
             "obs_age": 0.01, "misses": 0}
        ]
        engine.snapshot = _snapshot(world)
        engine.pulse()
        if runtime.navigator.plan is None:
            raise AssertionError("首帧 Patrol 应已规划同平台 WALK")
        engine.pulse()  # Combat 短暂出招
        engine.pulse()  # no_target 轻微交还：刚出过招 + 附近存活怪 → 暂缓 WALK 起跑
        if not runtime._combat_handover_walk_hold:  # noqa: SLF001
            raise AssertionError("no_target 交还且刚出招+附近有怪应置位交还停顿保护")
        if transport.pressed:
            raise AssertionError(f"保护窗内不得立即起跑同平台 WALK/瞬移: {transport.pressed}")
        brain.combat.engaged = False
        engine.pulse()  # 近期交战窗结束：恢复同平台 WALK
        if "right" not in transport.pressed:
            raise AssertionError(f"近期交战窗结束后应恢复同平台 WALK: {transport.pressed}")
    finally:
        runtime.stop()
    return "Combat no_target/out_of_range 交还后刚出招+附近存活/闪白怪暂缓同平台 WALK；交战窗结束恢复"


def runtime_handover_clears_stale_layer() -> str:
    """Combat 交还 Patrol 的当帧必须清掉 COMBAT 残留请求，NAV 立即下发。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    brain = _HandoverBrain()
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=brain,
        enable_hotkey=False, enable_safety=False, enable_event=False,
        enable_buff=False, enable_watchdog=False,
        clock=lambda: 100.0,
    )
    runtime._combat_trace_reason = "combat:cast_lock"  # noqa: SLF001 - 跳过 trace 写盘
    runtime._combat_trace_at = 100.0  # noqa: SLF001
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    if transport.pressed:
        raise AssertionError(f"Combat 空键应保持全松，实际 {transport.pressed}")
    if brain.calls != 1:
        raise AssertionError(f"第 1 帧应由 Combat 掌权，实际 calls={brain.calls}")
    engine.pulse()
    if "right" not in transport.pressed:
        raise AssertionError(
            f"交还 Patrol 当帧 NAV 应立即可用（不能等 COMBAT TTL 过期），实际 {transport.pressed}"
        )
    runtime.stop()
    return "Combat→Patrol 交还当帧清掉 COMBAT 残留，NAV 立即下发"


class _MidAirPlanner:
    """空中没有起点时返回空路线（no_start），落地后返回一条 WALK。"""

    map_id = 1

    def __init__(self) -> None:
        self.reason = "no_start"

    def stats(self) -> dict:
        return {"reason": self.reason}

    def set_disabled_edges(self, keys) -> None:
        pass

    def note_failure(self, step) -> None:
        pass

    def note_success(self, step) -> None:
        pass

    def plan_to_plat(self, world: WorldState, plat_id: int, x: float | None = None):
        if world.plat_id is None:
            self.reason = "no_start"
            return RoutePlan(steps=[])
        self.reason = "ok"
        dst_x = world.wx if x is None else float(x)
        step = RouteStep(
            action="WALK",
            src_plat_id=world.plat_id,
            dst_plat_id=world.plat_id,
            src_x=world.wx,
            src_y=world.wy,
            dst_x=dst_x,
            dst_y=world.wy,
            is_static=True,
            cost=abs(dst_x - world.wx),
        )
        return RoutePlan(steps=[step])

    def plan(self, world: WorldState, target):
        return self.plan_to_plat(world, world.plat_id or 0, target[0])


def runtime_midair_no_start_waits() -> str:
    """空中 no_start 是瞬态：不能连续跳过航点导致 patrol_exhausted 软停手。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    planner = _MidAirPlanner()
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: planner,
        enable_hotkey=False, enable_combat=False, enable_safety=False,
        enable_event=False, enable_buff=False, enable_watchdog=False,
    )
    runtime.start()
    # 空中（起跳/下跳/被击退下落）：plat_id 与 rope_id 都为空，规划器 no_start。
    engine.snapshot = _snapshot(_world(100.0, plat_id=None))
    for _ in range(6):
        engine.pulse()
    if runtime.paused:
        raise AssertionError(f"空中 no_start 不应软停手: {runtime.last_pause_reason}")
    if patrol.index != 0 or patrol.exhausted:
        raise AssertionError(f"空中 no_start 不应跳过航点: index={patrol.index}")
    # 落地到平台后恢复规划并下发 WALK 键。
    engine.snapshot = _snapshot(_world(100.0, plat_id=0))
    engine.pulse()
    if runtime.navigator.plan is None:
        raise AssertionError("落地后应重新规划出路线")
    if "right" not in transport.pressed:
        raise AssertionError(f"落地后应向右走，实际 {transport.pressed}")
    runtime.stop()
    return "空中 no_start 连续等待不跳航点/不软停；落地后恢复规划"


def runtime_drop_walk_keeps_combat() -> str:
    """DROP 走到平台边缘是地面行走，不得按空中动作屏蔽 Combat（P16→P11 沿途不打怪回归）。"""
    from runtime import _nav_busy_for

    if _nav_busy_for("DROP", "EXEC"):
        raise AssertionError("DROP 走边缘(EXEC)是地面行走，不应屏蔽 Combat")
    if not _nav_busy_for("DROP", "CRESTING"):
        raise AssertionError("DROP 离台下落(CRESTING)应屏蔽 Combat")
    if not _nav_busy_for("JUMP", "EXEC") or not _nav_busy_for("ROPE_GRAB", "CRESTING"):
        raise AssertionError("起跳/抓绳空中阶段应屏蔽 Combat")
    if _nav_busy_for("WALK", "EXEC") or _nav_busy_for("DROP", "SETTLE"):
        raise AssertionError("普通行走/落地 SETTLE 不应屏蔽 Combat")
    return "DROP 走边(EXEC)允许 Combat；离台/跳跃/抓绳空中阶段屏蔽 Combat"


def runtime_airborne_reasons_and_launch_guard() -> str:
    """刚发出起跳/抓绳键的确认窗与登台状态不得被 Combat 插队。"""
    from types import SimpleNamespace

    from runtime import _AIRBORNE_ACTION_REASONS

    required = {
        "jump_confirm_wait",
        "grab_confirm_wait",
        "climb_jump_hold",
        "climb_jump_wait",
        "climb_disembark",
        "down_hold",
        "crest_air",
        "crest_climb",
    }
    missing = required - _AIRBORNE_ACTION_REASONS
    if missing:
        raise AssertionError(f"空中/起跳确认窗 reason 漏项: {sorted(missing)}")

    nav = Navigator(params=load_navigator_params())
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=100.0,
        src_y=300.0,
        dst_x=300.0,
        dst_y=200.0,
        takeoff_range=(90.0, 110.0),
        land_x_range=(280.0, 320.0),
        launch_span=200.0,
        rope_id=0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    result = nav.update(_world(100.0), 1.0 / 60.0)
    if result.reason != "grab_jump" or nav.state != "EXEC":
        raise AssertionError(f"起跳抓绳应进入 EXEC/grab_jump: {result} state={nav.state}")
    if not nav.launch_in_progress():
        raise AssertionError("已发出抓绳起跳键后 launch_in_progress 应为 True")
    runtime_stub = SimpleNamespace(_navigator=nav)
    if BotRuntime._combat_may_preempt_runup(runtime_stub, step, _world(100.0)):
        raise AssertionError("已起跳/抓绳（jumped=True）后不得允许 Combat 抢占")
    for action in ("DOWN_JUMP", "TELEPORT"):
        probe = RouteStep(
            action=action,
            src_plat_id=0,
            dst_plat_id=1,
            src_x=100.0,
            src_y=300.0,
            dst_x=350.0,
            dst_y=300.0,
            takeoff_range=(90.0, 110.0),
            land_x_range=(340.0, 360.0),
            launch_span=250.0,
            rope_id=0,
        )
        if BotRuntime._combat_may_preempt_runup(runtime_stub, probe, _world(100.0)):
            raise AssertionError(f"EXEC 已发键的 {action} 不得允许 Combat 抢占")
    return "漏项 reason 已补齐；EXEC 已起跳/抓绳/DOWN_JUMP/TELEPORT 时禁止 Combat 抢占"


def runtime_knockback_step_action() -> str:
    """击退守卫动作归类：ALIGN 且 Combat 在瞬移时必须判 TELEPORT，不被 WALK 覆盖。"""
    from types import SimpleNamespace

    from runtime import _knockback_step_action

    step = SimpleNamespace(action="CLIMB_DOWN")
    cases = (
        ("ALIGN", "align_walk", "combat:teleport", False, step, "TELEPORT"),
        ("ALIGN", "align_walk", "chase", True, step, "TELEPORT"),
        ("ALIGN", "teleport_confirm_wait", "chase", False, step, "TELEPORT"),
        ("ALIGN", "align_walk", "chase", False, step, "WALK"),
        ("EXEC", "climb", "", False, step, "CLIMB_DOWN"),
        ("EXEC", "", "", False, None, ""),
    )
    for state, nav_reason, combat_reason, guard, item, expect in cases:
        got = _knockback_step_action(
            navigator_state=state,
            nav_reason=nav_reason,
            combat_reason=combat_reason,
            combat_teleport_guard=guard,
            step=item,
        )
        if got != expect:
            raise AssertionError(
                f"step_action 归类错误 state={state} nav={nav_reason} "
                f"combat={combat_reason} guard={guard}: 期望 {expect} 实际 {got}"
            )
    guarded = _knockback_step_action(
        navigator_state="EXEC",
        nav_reason="walk",
        combat_reason="chase",
        combat_teleport_guard=False,
        mobility_teleport_guard=True,
        step=SimpleNamespace(action="WALK"),
    )
    if guarded != "TELEPORT":
        raise AssertionError(f"Navigator 瞬移位移识别窗内应归类为 TELEPORT: {guarded}")
    # 计划内 DOWN_JUMP 刚完成、Navigator 已切到下一步 ALIGN：宽限期内按 DOWN_JUMP 归类，
    # 否则落地大位移会被误判为被怪击退。
    landed = _knockback_step_action(
        navigator_state="ALIGN",
        nav_reason="next_step",
        combat_reason="",
        combat_teleport_guard=False,
        step=SimpleNamespace(action="WALK"),
        recent_completed_action="DOWN_JUMP",
    )
    if landed != "DOWN_JUMP":
        raise AssertionError(f"下跳落地宽限期内应归类为 DOWN_JUMP 而非 WALK: {landed}")
    # 落地后的 landing_wait / align_* 过渡态同样处于宽限期，不能退回 WALK 触发假击退。
    landed_wait = _knockback_step_action(
        navigator_state="ALIGN",
        nav_reason="landing_wait",
        combat_reason="",
        combat_teleport_guard=False,
        step=SimpleNamespace(action="DOWN_JUMP"),
        recent_completed_action="DOWN_JUMP",
    )
    if landed_wait != "DOWN_JUMP":
        raise AssertionError(f"landing_wait 宽限期内应归类为 DOWN_JUMP: {landed_wait}")
    # 下跳落地后紧跟一个很短的 WALK 步骤进入 EXEC：宽限期内仍应按 DOWN_JUMP 归类。
    landed_exec = _knockback_step_action(
        navigator_state="EXEC",
        nav_reason="walk",
        combat_reason="",
        combat_teleport_guard=False,
        step=SimpleNamespace(action="WALK"),
        recent_completed_action="DOWN_JUMP",
    )
    if landed_exec != "DOWN_JUMP":
        raise AssertionError(f"短 WALK EXEC 落地宽限期内应归类为 DOWN_JUMP: {landed_exec}")
    # DOWN_JUMP 是路线最后一步：WALK/步骤秒完后 Navigator 进入 IDLE，宽限期内仍须按 DOWN_JUMP 归类，
    # 否则落地大位移会在下一帧被判成击退触发重锚。
    landed_idle = _knockback_step_action(
        navigator_state="IDLE",
        nav_reason="arrived",
        combat_reason="",
        combat_teleport_guard=False,
        step=None,
        recent_completed_action="DOWN_JUMP",
    )
    if landed_idle != "DOWN_JUMP":
        raise AssertionError(f"IDLE 落地宽限期内应归类为 DOWN_JUMP 而非 WALK: {landed_idle}")
    nav_grace = Navigator(params=load_navigator_params())
    down = RouteStep(
        action="DOWN_JUMP",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=100.0,
        src_y=100.0,
        dst_x=100.0,
        dst_y=200.0,
        takeoff_range=(90.0, 110.0),
        land_x_range=(90.0, 110.0),
        launch_span=0.0,
        rope_id=None,
        is_static=True,
        cost=0.0,
    )
    walk = RouteStep(
        action="WALK",
        src_plat_id=1,
        dst_plat_id=1,
        src_x=100.0,
        src_y=200.0,
        dst_x=300.0,
        dst_y=200.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=200.0,
        rope_id=None,
        is_static=True,
        cost=0.0,
    )
    nav_grace.set_plan(RoutePlan(steps=[down, walk]))
    if nav_grace._ctx is None:
        raise AssertionError("测试路线应建立 ctx")
    nav_grace._advance(nav_grace._ctx)
    if nav_grace.recent_completed_action(nav_grace._now) != "DOWN_JUMP":
        raise AssertionError("步骤完成后宽限期内应返回 DOWN_JUMP")
    # 紧跟的极短 WALK 步骤在同一宽限期内完成，也不得覆盖 DOWN_JUMP 的落地归因。
    nav_grace._now += 0.01
    if nav_grace._ctx is None:
        raise AssertionError("应进入下一步 WALK 上下文")
    nav_grace._advance(nav_grace._ctx)
    if nav_grace.recent_completed_action(nav_grace._now) != "DOWN_JUMP":
        raise AssertionError("短 WALK 步骤完成不得覆盖仍在宽限期内的 DOWN_JUMP 归因")
    # 路线走完进入 IDLE 后下一帧立刻 set_plan 新路线：仍需保留宽限期内的 DOWN_JUMP 归因。
    nav_grace.set_plan(RoutePlan(steps=[walk]))
    if nav_grace.recent_completed_action(nav_grace._now) != "DOWN_JUMP":
        raise AssertionError("紧接着 set_plan 新路线不得清掉仍在宽限期内的 DOWN_JUMP 归因")
    grace = float(nav_grace._p.get("landing_knockback_grace_sec", 0.0))
    nav_grace._now += grace + 0.05
    if nav_grace.recent_completed_action(nav_grace._now):
        raise AssertionError("超过落地宽限期后不应再返回旧动作")
    return "ALIGN+Combat瞬移/位移识别窗 优先判 TELEPORT；下跳落地宽限期按 DOWN_JUMP 归类；其余保持 ALIGN→WALK"


def runtime_teleport_availability() -> str:
    """运行时瞬移开关随 MP 变化：低蓝跳过、回蓝恢复、状态栏不可用按配置降级、总开关关闭禁用。"""
    from dataclasses import replace
    from types import SimpleNamespace

    from contracts import StatusBar
    from motion.navigator import Navigator, load_navigator_params, load_teleport_params
    from runtime import BotRuntime

    nav_cfg = load_teleport_params()
    nav_cfg = dict(
        nav_cfg,
        enabled=True,
        key="e",
        horizontal_dist_px=150.0,
        min_mp_pct=30.0,
        walk_min_dist_px=260.0,
        walk_edge_margin_px=30.0,
    )
    nav = Navigator(params=load_navigator_params(), teleport=nav_cfg)
    flags: list[bool] = []
    planner = SimpleNamespace(set_teleport_available=lambda value: flags.append(bool(value)))
    stub = SimpleNamespace(
        _teleport_params=nav_cfg,
        teleport_error="",
        _teleport_available=False,
        _navigator=nav,
        _planner=planner,
    )
    base = _world(100.0, 300.0)
    low = replace(
        base, status_bar=StatusBar(ts=1.0, hp_pct=90.0, mp_pct=10.0, available=True)
    )
    BotRuntime._update_teleport_availability(stub, low)
    if stub._teleport_available or nav.teleport_available or flags[-1] is not False:
        raise AssertionError("MP=10% < 30% 应同时禁用 navigator 与 planner 的瞬移")
    # 迟滞回差：关闭后 MP 回到 30~34% 之间仍应保持关闭，达到 min_mp + margin 才恢复。
    mid = replace(
        base, status_bar=StatusBar(ts=1.05, hp_pct=90.0, mp_pct=32.0, available=True)
    )
    BotRuntime._update_teleport_availability(stub, mid)
    if stub._teleport_available or nav.teleport_available or flags[-1] is not False:
        raise AssertionError("MP 回升到 min_mp 与 min_mp+margin 之间时应保持迟滞关闭")
    resumed = replace(
        base, status_bar=StatusBar(ts=1.08, hp_pct=90.0, mp_pct=34.0, available=True)
    )
    BotRuntime._update_teleport_availability(stub, resumed)
    if not stub._teleport_available or not nav.teleport_available or flags[-1] is not True:
        raise AssertionError("MP 达到 min_mp + mp_resume_margin_pct 后应恢复瞬移")
    ok = replace(
        base, status_bar=StatusBar(ts=1.1, hp_pct=90.0, mp_pct=45.0, available=True)
    )
    BotRuntime._update_teleport_availability(stub, ok)
    if not stub._teleport_available or not nav.teleport_available or flags[-1] is not True:
        raise AssertionError("MP=45% 应恢复瞬移可用")
    unknown = replace(base, status_bar=StatusBar(ts=1.2, available=False))
    BotRuntime._update_teleport_availability(stub, unknown)
    if not stub._teleport_available or not nav.teleport_available:
        raise AssertionError("状态栏不可用时应按配置降级（不因拿不到 MP 就禁用）")
    off = SimpleNamespace(
        _teleport_params=dict(nav_cfg, enabled=False),
        teleport_error="",
        _teleport_available=True,
        _navigator=nav,
        _planner=planner,
    )
    BotRuntime._update_teleport_availability(off, ok)
    if off._teleport_available or nav.teleport_available:
        raise AssertionError("总开关关闭必须禁用瞬移")
    nojob = SimpleNamespace(
        _teleport_params=dict(nav_cfg, job_supports_teleport=False),
        teleport_error="",
        _teleport_available=True,
        _navigator=nav,
        _planner=planner,
    )
    BotRuntime._update_teleport_availability(nojob, ok)
    if nojob._teleport_available or nav.teleport_available:
        raise AssertionError("当前职业无瞬移技能时必须禁用瞬移")
    # 喝药阈值低于 min_mp + resume_margin 时：收紧瞬移恢复余量到喝药线并告警，
    # 避免「喝蓝拉不回恢复阈值」的迟滞死区（默认 12 + 4 > 15 的旧配置场景）。
    warnings: list[tuple] = []
    potion_stub = SimpleNamespace(
        _teleport_params=dict(
            nav_cfg, min_mp_pct=12.0, mp_resume_margin_pct=4.0
        ),
        teleport_error="",
        _teleport_available=False,
        _navigator=nav,
        _planner=planner,
        _safety=SimpleNamespace(_thresholds={"MP": 15.0}),
        _log_once=lambda *args, **kwargs: warnings.append((args, kwargs)),
    )
    low12 = replace(
        base, status_bar=StatusBar(ts=2.0, hp_pct=90.0, mp_pct=11.0, available=True)
    )
    BotRuntime._update_teleport_availability(potion_stub, low12)
    if potion_stub._teleport_available or not potion_stub._teleport_mp_blocked:
        raise AssertionError("MP=11% < 12% 应关闭瞬移并进入迟滞阻塞")
    if not warnings:
        raise AssertionError("喝药阈值 15 < min12+margin4 时应输出阈值倒挂告警")
    mid15 = replace(
        base, status_bar=StatusBar(ts=2.05, hp_pct=90.0, mp_pct=14.5, available=True)
    )
    BotRuntime._update_teleport_availability(potion_stub, mid15)
    if potion_stub._teleport_available:
        raise AssertionError("MP=14.5% 未到收紧后的恢复线 15% 应保持阻塞")
    at15 = replace(
        base, status_bar=StatusBar(ts=2.1, hp_pct=90.0, mp_pct=15.0, available=True)
    )
    BotRuntime._update_teleport_availability(potion_stub, at15)
    if not potion_stub._teleport_available or potion_stub._teleport_mp_blocked:
        raise AssertionError("MP 达到喝药线 15% 应解除阻塞恢复瞬移（余量已收紧）")
    return "MP<阈值禁用 / 回蓝恢复 / 状态栏不可用降级 / 总开关关闭或职业无瞬移禁用 / 喝药阈值倒挂自动收紧余量并告警"


def runtime_teleport_reload() -> str:
    """reload_teleport 热重载开关/按键/职业门禁：构图门禁变化重建 planner/路线，仅改按键保留。"""
    import json
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    from motion.navigator import Navigator, load_navigator_params, load_teleport_params
    from runtime import BotRuntime

    config = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["teleport"]["enabled"] = True
    payload["teleport"]["key"] = "q"
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        path = root / "physics_profile.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        char = {
            "job_id": 230,
            "job_name": "牧师",
            "mobility": {
                **payload["teleport"],
                "kind": "teleport",
                "enabled": True,
                "key": "q",
                "vertical_enabled": True,
                "vertical_up_dist_px": 130.0,
                "vertical_land_snap_px": 18.0,
                "walk_min_dist_px": 260.0,
            },
        }
        (root / "character_profile.json").write_text(
            json.dumps(char, ensure_ascii=False), encoding="utf-8"
        )
        nav = Navigator(params=load_navigator_params(), teleport=load_teleport_params())
        combat_calls: list[tuple] = []
        fake_combat = SimpleNamespace(
            set_teleport_config=lambda params: combat_calls.append(
                ("cfg", bool(params.get("enabled")), params.get("key"))
            ),
            set_teleport_available=lambda value: combat_calls.append(("avail", bool(value))),
        )
        mobility_calls: list[tuple] = []
        fake_planner = SimpleNamespace(
            map_id=1,
            set_mobility_available=lambda kind, value: mobility_calls.append((kind, bool(value))),
            set_teleport_available=lambda value: mobility_calls.append(("legacy", bool(value))),
        )
        old_params = dict(char["mobility"], job_supports_teleport=True, kind="teleport")
        stub = SimpleNamespace(
            _mode="dual",
            _base_physics_path=None,
            _profile_path=path,
            _config_dir=root,
            _teleport_params=old_params,
            teleport_error="",
            _teleport_available=False,
            _navigator=nav,
            _planner=fake_planner,
            _brain=SimpleNamespace(combat=fake_combat),
            command_log=[],
            _last_patrol_index=0,
            _route_failures=0,
        )
        stub._load_teleport_config = lambda target: BotRuntime._load_teleport_config(stub, target)
        stub._apply_teleport_to_combat = lambda: BotRuntime._apply_teleport_to_combat(stub)
        BotRuntime._reload_teleport(stub)
        if not stub._teleport_params.get("enabled") or stub._teleport_params.get("key") != "q":
            raise AssertionError(f"reload_teleport 未载入新配置: {stub._teleport_params}")
        if not stub._teleport_available or not nav.teleport_available:
            raise AssertionError("reload_teleport 后瞬移应立即可用")
        if ("cfg", True, "q") not in combat_calls or ("avail", True) not in combat_calls:
            raise AssertionError(f"reload_teleport 未同步 Combat 瞬移配置: {combat_calls}")
        # 门禁 true->true（仅按键/参数变化）保留 planner。
        if stub._planner is not fake_planner:
            raise AssertionError("构图门禁未变化时不应清空/重建 planner")
        if ("teleport", True) not in mobility_calls:
            raise AssertionError(f"reload_teleport 未同步 planner 位移能力开关: {mobility_calls}")

        # MP 迟滞状态热重载同步：低蓝阻塞时重载不能瞬间放行；回升到恢复阈值后才解除。
        stub._last_mp_pct = 5.0  # noqa: SLF001
        BotRuntime._reload_teleport(stub)
        if stub._teleport_available or nav.teleport_available or not stub._teleport_mp_blocked:  # noqa: SLF001
            raise AssertionError("低蓝状态下重载瞬移配置应保持 MP 阻塞且不可用")
        stub._last_mp_pct = 14.0  # noqa: SLF001  # min 12 + margin 4 = 16，未到恢复线
        BotRuntime._reload_teleport(stub)
        if stub._teleport_available or not stub._teleport_mp_blocked:  # noqa: SLF001
            raise AssertionError("重载时 MP 位于迟滞回差内应继续保持阻塞")
        stub._last_mp_pct = 20.0  # noqa: SLF001
        BotRuntime._reload_teleport(stub)
        if not stub._teleport_available or nav.teleport_available is False or stub._teleport_mp_blocked:  # noqa: SLF001
            raise AssertionError("重载时 MP 回升到恢复阈值以上应解除阻塞并恢复可用")

        # 关闭瞬移（构图门禁 true->false）：planner 与旧路线必须失效并按新拓扑重建。
        char["mobility"]["enabled"] = False
        (root / "character_profile.json").write_text(
            json.dumps(char, ensure_ascii=False), encoding="utf-8"
        )
        nav.set_plan(SimpleNamespace(steps=[]))
        BotRuntime._reload_teleport(stub)
        if stub._teleport_available or nav.teleport_available:
            raise AssertionError("关闭瞬移后应不可用")
        if stub._planner is not None:
            raise AssertionError("瞬移构图门禁变化必须丢弃旧 planner 以重建拓扑边")
        if "reload_teleport" not in stub.command_log:
            raise AssertionError("reload_teleport 未记录指令日志")
    return "reload_teleport 同步开关/按键/职业门禁；门禁变化丢弃 planner/路线，仅改按键保留"


def runtime_combat_action_lock_holds_nav() -> str:
    """Combat 前摇锁进行中时即使 nav_busy 让 Brain 交还 Patrol，也不得推进 Navigator 发位移键。"""
    from types import SimpleNamespace

    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    compiled = _simple_compiled()
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled),
        enable_hotkey=False,
    )
    runtime.start()
    real_brain = runtime._brain
    fake_combat = SimpleNamespace(
        active_action_lock=lambda now: True,
        last_reason="cast_lock",
    )
    fake_brain = SimpleNamespace(
        combat=fake_combat,
        handover_resets_nav=False,
        reset=lambda: None,
        update=lambda *args, **kwargs: BrainDecision(
            owner="Patrol", request=None, reason="patrol", handover_from="Combat"
        ),
    )
    runtime._brain = fake_brain  # noqa: SLF001
    engine.snapshot = _snapshot(_world(580.0))
    engine.pulse()
    if runtime.navigator.plan is not None:
        raise AssertionError("前摇锁期间不得启动/推进 Navigator 路线")
    if any("right" in item for item in transport.history):
        raise AssertionError(f"前摇锁期间不得下发移动键: {transport.history}")
    # 前摇锁结束后同一路线应正常规划并下发移动键。
    runtime._brain = real_brain  # noqa: SLF001
    engine.pulse()
    if runtime.navigator.plan is None or not any("right" in item for item in transport.history):
        raise AssertionError("前摇锁结束后导航应恢复规划并移动")
    runtime.stop()
    return "前摇锁期间 Brain 交还也不推进导航；锁结束后恢复规划移动"


def runtime_plans_and_sends_keys() -> str:
    """可达时：规划 → Navigator 发 NAV 键 → 仲裁器下发到 Transport。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    compiled = _simple_compiled()
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled), enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    if runtime.navigator.plan is None:
        raise AssertionError("应已生成路线")
    if not any("right" in item for item in transport.history):
        raise AssertionError(f"应向右走，实际下发 {transport.history}")
    runtime.stop()
    return f"规划 {len(runtime.navigator.plan.steps)} 步并下发 right"


def runtime_startup_standby() -> str:
    """启动默认待命：不跑巡逻/打怪、不发键，但外部接管仍可申请租约。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    compiled = _simple_compiled()
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled),
        enable_hotkey=False,
        auto_start=False,
    )
    runtime.start()
    if not runtime.paused or runtime.last_pause_reason != "startup":
        raise AssertionError("启动应进入待命暂停态")
    if runtime.arbiter.paused:
        raise AssertionError("待命不得冻结仲裁器，否则外部接管无法申请租约")
    if runtime.control_state()[0] != "Idle":
        raise AssertionError(f"待命掌权者应为 Idle: {runtime.control_state()}")
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    if any(transport.history):
        raise AssertionError(f"待命期间不得下发任何按键: {transport.history}")
    runtime.arbiter.acquire_override(1.0)
    if not runtime.arbiter.override_mouse_move(1, 1):
        raise AssertionError("待命期间外部接管应可用")
    runtime.arbiter.release_override()
    runtime.resume()
    if runtime.paused:
        raise AssertionError("resume 后应解除待命")
    engine.pulse()
    if not any("right" in item for item in transport.history):
        raise AssertionError(f"恢复后应开始巡逻: {transport.history}")
    runtime.stop()
    return "启动待命不发键、仲裁器未冻结、外部接管可用；resume 后开始巡逻"


def runtime_lie_detector_autoclick() -> str:
    """测谎完成弹窗：命中位置 → 仲裁器绝对点击；节流、上限与清除复位。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    runtime = BotRuntime(
        engine,
        InputService(transport),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        enable_hotkey=False,
        enable_combat=False,
        enable_safety=False,
        enable_buff=False,
    )
    runtime._safety = _FakeSafety()  # noqa: SLF001 - 只测自动点击分支
    engine.alerts = _FakeAlerts((100, 100, 280, 145))
    engine.latest_frame = lambda: _FakeFrame()
    world = replace(_world(100.0), alerts=("lie_detector_done",))
    expected_x = round((277 + 100 + 257) / (1920 - 1) * 4095)
    expected_y = round((167 + 100 + 129) / (1080 - 1) * 4095)
    runtime._maybe_autoclick_lie_detector(world, 10.0)  # noqa: SLF001
    if transport.abs_moves != [(expected_x, expected_y)] or transport.clicks != [("left", 1)]:
        raise AssertionError(
            f"自动点击坐标/按钮错误: {transport.abs_moves} {transport.clicks}"
        )
    runtime._maybe_autoclick_lie_detector(world, 10.5)  # noqa: SLF001
    if len(transport.clicks) != 1:
        raise AssertionError("冷却期内不应重复点击")
    runtime._maybe_autoclick_lie_detector(world, 11.1)  # noqa: SLF001
    runtime._maybe_autoclick_lie_detector(world, 12.2)  # noqa: SLF001
    if len(transport.clicks) != 2 or not runtime._lie_click_exhausted:  # noqa: SLF001
        raise AssertionError(f"达到上限后应停止点击: clicks={len(transport.clicks)}")
    runtime._maybe_autoclick_lie_detector(replace(world, alerts=()), 13.0)  # noqa: SLF001
    if runtime._lie_click_count or runtime._lie_click_exhausted:  # noqa: SLF001
        raise AssertionError("弹窗消失后计数未复位")
    runtime._maybe_autoclick_lie_detector(world, 14.0)  # noqa: SLF001
    if len(transport.clicks) != 3:
        raise AssertionError("下一次弹窗应重新允许点击")
    runtime.stop()
    return "命中位置->绝对点击、1s 冷却、2 次上限、弹窗消失复位"


def runtime_lie_autoclick_dynamic_origin() -> str:
    """自动定位窗口后，测谎自动点击必须用动态 origin 计算屏幕绝对坐标。"""
    engine = _FakeEngine()
    engine.capture_geometry = lambda: {
        "frame_size": (1366, 768),
        "screen_size": (1920, 1080),
        "frame_origin": (281, 128),
        "auto_detect": True,
        "locked": True,
    }
    transport = _RecorderTransport()
    runtime = BotRuntime(
        engine,
        InputService(transport),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        enable_hotkey=False,
        enable_combat=False,
        enable_safety=False,
        enable_buff=False,
    )
    runtime._safety = _FakeSafety()  # noqa: SLF001
    engine.alerts = _FakeAlerts((100, 100, 280, 145))
    engine.latest_frame = lambda: _FakeFrame()
    world = replace(_world(100.0), alerts=("lie_detector_done",))
    expected_x = round((281 + 100 + 257) / (1920 - 1) * 4095)
    expected_y = round((128 + 100 + 129) / (1080 - 1) * 4095)
    if runtime.capture_geometry() != engine.capture_geometry():
        raise AssertionError("BotRuntime.capture_geometry 未委托采集几何")
    runtime._maybe_autoclick_lie_detector(world, 10.0)  # noqa: SLF001
    if transport.abs_moves != [(expected_x, expected_y)] or transport.clicks != [("left", 1)]:
        raise AssertionError(
            f"动态 origin 下自动点击坐标错误: {transport.abs_moves} 期望 {(expected_x, expected_y)}"
        )
    runtime.stop()
    return "动态 origin 下测谎自动点击坐标正确"


def runtime_standby_allows_override() -> str:
    """运行中切待命：不发键、不冻结仲裁器，Gpctrk2 可立即申请租约接管。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    compiled = _simple_compiled()
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled),
        enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    runtime.standby()
    if not runtime.paused or runtime.last_pause_reason != "standby":
        raise AssertionError("standby 未进入待命态")
    if runtime.arbiter.paused:
        raise AssertionError("待命不得冻结仲裁器，否则 Gpctrk2 的 start 会被 paused 拒绝")
    if runtime.control_state()[0] != "Idle":
        raise AssertionError(f"待命掌权者应为 Idle: {runtime.control_state()}")
    before = len(transport.history)
    engine.pulse()
    if any(transport.history[before:]):
        raise AssertionError("待命期间不得下发任何按键")
    runtime.arbiter.acquire_override(1.0)
    if not runtime.arbiter.override_mouse_move(1, 1):
        raise AssertionError("待命期间外部接管应可用")
    runtime.arbiter.submit(KeyRequest(("right",), OVERRIDE, 0.3))
    engine.pulse()
    if transport.pressed != frozenset({"right"}):
        raise AssertionError(f"待命期间外部接管键盘未下发: {transport.pressed}")
    runtime.arbiter.release_override()
    engine.pulse()
    if transport.pressed:
        raise AssertionError(f"释放租约后应全松: {sorted(transport.pressed)}")
    runtime.resume()
    engine.pulse()
    if not any("right" in item for item in transport.history):
        raise AssertionError(f"恢复后应开始巡逻: {transport.history}")
    runtime.stop()
    return "待命不发键、仲裁器未冻结、外部可接管（键鼠均下发）；恢复后开始巡逻"


def runtime_multi_scc_scopes_to_reachable() -> str:
    """多强连通地图：从下层开始时自动裁剪到可达航点，不再连续跳过误软停手。"""
    compiled = _two_tier_compiled()
    upper = Waypoint(x=200.0, plat_id=0)
    lower_a = Waypoint(x=200.0, plat_id=1)
    lower_b = Waypoint(x=600.0, plat_id=1)
    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol([upper, lower_a, lower_b], params=_params())
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled),
        enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(300.0, y=400.0, plat_id=1))
    engine.pulse()
    if runtime.paused:
        raise AssertionError(f"下层存在可达航点不应软停手: {runtime.last_pause_reason}")
    if tuple(patrol.waypoints) != (lower_a, lower_b):
        raise AssertionError(f"应裁剪到下层可达航点: {patrol.waypoints}")
    if runtime.navigator.plan is None:
        raise AssertionError("裁剪后应立即规划到可达航点")
    runtime.stop()

    # 站在上层且当前航点可达：保持全部航点不裁剪。
    engine2 = _FakeEngine()
    patrol2 = Patrol([upper, lower_a, lower_b], params=_params())
    runtime2 = BotRuntime(
        engine2,
        InputService(_RecorderTransport()),
        patrol=patrol2,
        planner_factory=lambda map_id: PathPlanner(compiled),
        enable_hotkey=False,
    )
    runtime2.start()
    engine2.snapshot = _snapshot(_world(100.0, y=100.0, plat_id=0))
    engine2.pulse()
    if tuple(patrol2.waypoints) != (upper, lower_a, lower_b):
        raise AssertionError(f"当前航点可达时不应裁剪: {patrol2.waypoints}")
    runtime2.stop()
    return "下层开始 → 裁剪为 2 个可达航点并立即规划；上层当前点可达 → 不裁剪"


def runtime_soft_stop_allows_override() -> str:
    """航点全部不可达：软停手不冻结仲裁器，Gpctrk2 可 start 接管，租约结束自动恢复。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    # 三个航点都指向不存在的平台 → 连续跳过 3 次后 exhausted（模拟弹窗遮挡小地图）
    patrol = Patrol(
        [
            Waypoint(x=100.0, plat_id=99),
            Waypoint(x=200.0, plat_id=98),
            Waypoint(x=300.0, plat_id=97),
        ],
        params=_params(),
    )
    compiled = _simple_compiled()
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled),
        enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(10.0))
    try:
        for _ in range(4):
            engine.pulse()
        if not runtime.paused or runtime.last_pause_reason != "patrol_exhausted":
            raise AssertionError(
                f"应软停手 patrol_exhausted: paused={runtime.paused} "
                f"reason={runtime.last_pause_reason}"
            )
        if runtime.arbiter.paused:
            raise AssertionError("软停手不得冻结仲裁器，否则 Gpctrk2 start 会被 paused 拒绝")
        if runtime.control_state()[0] != "Idle":
            raise AssertionError(f"软停手掌权者应为 Idle: {runtime.control_state()}")
        # 模拟 Gpctrk2 start：外部租约期间键鼠都必须下发
        runtime.arbiter.acquire_override(1.0)
        runtime.arbiter.submit(KeyRequest(("right",), OVERRIDE, 0.3))
        engine.pulse()
        if transport.pressed != frozenset({"right"}):
            raise AssertionError(f"软停手期间外部接管键盘未下发: {transport.pressed}")
        if not runtime.arbiter.override_mouse_move_abs(1000, 1000):
            raise AssertionError("软停手期间外部接管鼠标应可用")
        runtime.arbiter.release_override()
        engine.pulse()
        if runtime.paused:
            raise AssertionError("外部接管结束后应自动恢复运行")
    finally:
        runtime.stop()
    return "航点不可达软停手：不冻结仲裁器、外部键鼠可接管、结束后自动恢复"


def runtime_emergency_releases_all() -> str:
    """F12 急停：全松键 + 进入暂停 + 清路线，暂停期间不再发包。"""
    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    compiled = _simple_compiled()
    hotkey = EmergencyHotkey(lambda: None, dry_run=True)
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled), hotkey=hotkey,
    )
    hotkey._callback = runtime.emergency_stop  # noqa: SLF001 - 模拟系统热键回调
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    if "right" not in transport.pressed:
        raise AssertionError("急停前应正在按住方向键")
    hotkey.trigger()  # 等价于用户按 F12
    if transport.pressed:
        raise AssertionError(f"急停后仍粘键: {sorted(transport.pressed)}")
    if not runtime.paused or not runtime.arbiter.paused:
        raise AssertionError("急停后应进入暂停态")
    if runtime.navigator.plan is not None:
        raise AssertionError("急停后应清空路线，避免恢复时按旧路线走")
    before = len(transport.history)
    engine.pulse()
    engine.pulse()
    if len(transport.history) != before:
        raise AssertionError("暂停期间不得再下发任何按键")
    runtime.resume()
    if runtime.paused:
        raise AssertionError("resume 后应解除暂停")
    runtime.stop()
    return f"F12 全松键（history={len(transport.history)}）、暂停期间零发包、resume 可恢复"


def runtime_missing_compiled_map() -> str:
    """地图没有编译产物时不得崩溃，只记录错误并停手。"""
    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())

    def factory(map_id: int):
        raise FileNotFoundError("no compiled")

    runtime = BotRuntime(engine, service, patrol=patrol, planner_factory=factory, enable_hotkey=False)
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    if "planner" not in runtime.last_error:
        raise AssertionError(f"应记录规划器错误，实际 {runtime.last_error!r}")
    if runtime.navigator.plan is not None:
        raise AssertionError("规划失败不应有路线")
    runtime.stop()
    return f"缺产物 → last_error={runtime.last_error.split(':')[0]}"


def runtime_records_jsonl() -> str:
    """主循环每帧写环形缓冲，可导出 .jsonl 供回放。"""
    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol([Waypoint(x=600.0, plat_id=0)], params=_params())
    compiled = _simple_compiled()
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled), enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    for _ in range(5):
        engine.pulse()
    if len(runtime.recorder) == 0:
        raise AssertionError("主循环应写入环形缓冲")
    with tempfile.TemporaryDirectory() as folder:
        path = runtime.export_replay(Path(folder) / "scene.jsonl")
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(runtime.recorder):
        raise AssertionError(f"导出帧数不一致 {len(lines)} vs {len(runtime.recorder)}")
    runtime.stop()
    return f"{len(lines)} 帧导出成功"


def patrol_config_driven() -> str:
    """航点与阈值都来自配置；缺字段直接报错。"""
    import json

    params = load_patrol_params()
    for key in ("arrive_radius_px", "arrive_hold_sec", "plat_y_tolerance_px", "max_consecutive_skip"):
        if key not in params:
            raise AssertionError(f"缺字段 {key}")
    if Patrol([Waypoint(x=1.0)]).current is None:
        raise AssertionError("航点未生效")

    with tempfile.TemporaryDirectory() as folder:
        broken = Path(folder) / "p.json"
        broken.write_text(json.dumps({"patrol": {"arrive_radius_px": 1}}), encoding="utf-8")
        try:
            load_patrol_params(broken)
        except ValueError as exc:
            if "patrol" not in str(exc):
                raise AssertionError(f"缺字段应点名 patrol: {exc}")
        else:
            raise AssertionError("缺字段必须报错")
    return f"阈值来自配置（hold={params['arrive_hold_sec']:g}s），缺字段直接报错"


def waypoints_by_map() -> str:
    """航点按 map_id 独立配置；未配置/文件缺失都返回空表而不是抛异常。"""
    import json

    from brain.patrol import load_waypoints

    default = load_waypoints(104040000)
    if len(default) < 2:
        raise AssertionError(f"104040000 应配置航点，实际 {len(default)} 个")
    plats = {item.plat_id for item in default}
    if len(plats) < 2:
        raise AssertionError(f"应包含跨层航点（多个平台），实际 {plats}")
    if load_waypoints(999999999):
        raise AssertionError("未配置的地图应返回空表")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "waypoints.json"
        path.write_text(
            json.dumps({"maps": {"7": {"waypoints": [{"x": 10, "plat_id": 3}, {"x": 20}]}}}),
            encoding="utf-8",
        )
        got = load_waypoints(7, path)
        if [item.plat_id for item in got] != [3, None]:
            raise AssertionError(f"按 map_id 读取失败: {got}")
        if load_waypoints(8, path):
            raise AssertionError("另一张图不应串用航点")
        if load_waypoints(7, Path(folder) / "missing.json"):
            raise AssertionError("文件缺失应返回空表")

        # patrol 用 map_id 直接装配
        patrol = Patrol(map_id=7, waypoint_path=path)
        if len(patrol.waypoints) != 2:
            raise AssertionError("Patrol(map_id=...) 未按图装配航点")
    return f"104040000 有 {len(default)} 个航点（平台 {sorted(plats)}），未配置/缺失均返回空表"


def runtime_map_switch_waypoints() -> str:
    """换图后自动加载该图航点，不沿用上一张图；旧地图计划必须立即清空不续跑。"""
    import json

    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "waypoints.json"
        path.write_text(
            json.dumps({"maps": {
                "1": {"waypoints": [{"x": -500, "plat_id": 0}]},
                "2": {"waypoints": [{"x": 200, "plat_id": 0}, {"x": 300, "plat_id": 0}]},
            }}),
            encoding="utf-8",
        )
        runtime = BotRuntime(
            engine, service,
            patrol=Patrol(map_id=1, waypoint_path=path),
            planner_factory=lambda map_id: PathPlanner(_simple_compiled(map_id)),
            waypoint_path=path,
            enable_hotkey=False,
        )
        runtime.start()
        engine.snapshot = _snapshot(_world(10.0), map_id=1)
        engine.pulse()
        if len(runtime.patrol.waypoints) != 1:
            raise AssertionError(f"地图 1 应有 1 个航点，实际 {len(runtime.patrol.waypoints)}")
        old_plan = runtime.navigator.plan
        if old_plan is None:
            raise AssertionError("地图 1 首帧应已生成旧路线计划")
        if "left" not in transport.pressed:
            raise AssertionError(f"地图 1 旧计划应向 x=-500 左走，实际按键={transport.pressed}")
        engine.snapshot = _snapshot(_world(10.0), map_id=2)
        engine.pulse()
        # 换图即停手：运行中从地图 1 切到 2，必须先软停手（不自动在新图继续跑），
        # 但新图航点/规划器要立刻切换到位、旧计划清空、按键全松。
        if not runtime.paused or runtime.last_pause_reason != "map_changed":
            raise AssertionError(
                f"运行中换图应软停手(map_changed): paused={runtime.paused} "
                f"reason={runtime.last_pause_reason}"
            )
        if len(runtime.patrol.waypoints) != 2:
            raise AssertionError(f"换到地图 2 后应有 2 个航点，实际 {len(runtime.patrol.waypoints)}")
        if runtime.patrol.index != 0:
            raise AssertionError("换图后航点索引应归零")
        if runtime._engine_map_id != 2:  # noqa: SLF001
            raise AssertionError(f"换图后 runtime map_id 应为 2，实际 {runtime._engine_map_id}")  # noqa: SLF001
        if runtime.navigator.plan is not None or runtime.navigator.plan is old_plan:
            raise AssertionError("换图后必须清空旧地图 RoutePlan，停手期间也不得保留")
        if runtime._planner is None or int(runtime._planner.map_id) != 2:  # noqa: SLF001
            raise AssertionError("换图后应重建新地图 PathPlanner")
        if transport.pressed:
            raise AssertionError(f"换图停手后不得残留按键: {transport.pressed}")
        # 人工点“恢复运行”后，才按新地图航点继续（右走），且不得残跑旧计划（左走）。
        runtime.resume()
        engine.pulse()
        if runtime.paused:
            raise AssertionError(
                f"恢复运行后不应仍处于停手: reason={runtime.last_pause_reason}"
            )
        if "right" not in transport.pressed or "left" in transport.pressed:
            raise AssertionError(
                f"恢复运行后应按新地图路线右走，不得残跑旧计划（左走）: {transport.pressed}"
            )
        # 新地图快照尚未 ready 时也必须清空旧计划并切到新 map_id，不能继续旧图导航。
        engine.snapshot = _snapshot(_world(10.0), ready=False, map_id=3)
        engine.pulse()
        if runtime._engine_map_id != 3:  # noqa: SLF001
            raise AssertionError(f"未 ready 的新地图也应立即切换 map_id=3，实际 {runtime._engine_map_id}")  # noqa: SLF001
        if runtime.navigator.plan is not None:
            raise AssertionError("切到未 ready 的新地图时必须清空旧 RoutePlan")
        runtime.stop()
    return (
        "地图 1→1 航点/旧计划左走；切地图 2→软停手(map_changed)/2 航点/索引归零/旧计划清空/按键全松，"
        "恢复运行后改右走；未 ready 新图也立刻切 map_id 并清旧计划"
    )


def runtime_route_failure_skips_waypoint() -> str:
    """同一航点反复重规划要能自愈：回写失败边 + 超限跳过，不能死循环。"""
    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol(
        [Waypoint(x=100.0, plat_id=0), Waypoint(x=400.0, plat_id=0)], params=_params()
    )
    compiled = _simple_compiled()
    planner = PathPlanner(compiled)
    clock = [0.0]
    # 缩短单步超时，让「失败→重规划」在测试里几秒内跑完
    fast_nav = Navigator(
        params={
            **load_navigator_params(),
            "step_timeout_sec": 0.4,
            "step_timeout_walk_factor": 1.0,
            "step_timeout_walk_margin_sec": 0.0,
            "step_timeout_walk_max_sec": 0.4,
        }
    )
    runtime = BotRuntime(
        engine, service, patrol=patrol,
        planner_factory=lambda map_id: planner,
        navigator=fast_nav,
        clock=lambda: clock[0],
        enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(10.0))
    for _ in range(400):
        clock[0] += 1.0 / 60.0
        engine.pulse()  # 角色永远不动 → 单步超时 → 反复 REPLAN
        if patrol.index != 0:
            break
    if patrol.index == 0:
        raise AssertionError("同一航点持续失败后应跳过")
    if not runtime.last_error:
        raise AssertionError("应记录 route_failed")
    runtime.stop()
    return f"持续失败后跳到航点 {patrol.index}（len(penalties)={len(planner.penalties())}）"


def runtime_clears_penalty_on_finish() -> str:
    """路线走完（最后一步）也必须清零失败边，否则成功过的边会一直被加权。"""
    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    planner = PathPlanner(_simple_compiled())
    patrol = Patrol([Waypoint(x=200.0, plat_id=0)], params=_params())
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: planner,
        enable_hotkey=False,
    )
    runtime.start()
    engine.snapshot = _snapshot(_world(100.0))
    engine.pulse()
    step = runtime.navigator.current_step()
    if step is None:
        raise AssertionError("应规划出一步")
    planner.note_failure(step)  # 模拟上一次尝试失败过
    if planner.penalties().get(edge_key(step)) != 1:
        raise AssertionError(f"失败计数未记录: {planner.penalties()}")
    for x in (140.0, 180.0, 195.0, 200.0, 200.0, 200.0, 200.0):
        engine.snapshot = _snapshot(_world(x))
        engine.pulse()
    if planner.penalties():
        raise AssertionError(f"最后一步走完也应清零失败边: {planner.penalties()}")
    runtime.stop()
    return "单步路线完成 → note_success 清零失败边"


def navigator_rope_grab_hard_timeout_replans() -> str:
    """ROPE_GRAB 卡在 grab_jump_hold 必须硬超时释放按键并 replan；反复原地起跳未挂绳按失败重规划。"""
    params = load_navigator_params()
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=100.0,
        src_y=300.0,
        dst_x=300.0,
        dst_y=200.0,
        takeoff_range=(90.0, 110.0),
        land_x_range=(280.0, 320.0),
        launch_span=200.0,
        rope_id=0,
    )
    world = _world(100.0)

    submitted: list[tuple[str, ...]] = []
    nav = Navigator(
        params=params,
        submit=lambda request: submitted.append(tuple(request.keys)),
    )
    nav.set_plan(RoutePlan(steps=[step]))
    first = nav.update(world, 1.0 / 60.0)
    if first.reason != "grab_jump" or nav.current_step() is None:
        raise AssertionError(f"应先发出抓绳起跳: {first}")
    ctx = nav._ctx  # noqa: SLF001
    # 模拟 grab_jump_hold 状态残留：jump_until 远未到期且单次起跳已超过硬超时。
    ctx.jump_until = nav._now + 100.0
    ctx.rope_jump_started_at = nav._now - 2.0
    ctx.rope_jump_elapsed0 = ctx.elapsed - 2.0
    replayed = nav.update(world, 1.0 / 60.0)
    if (
        not replayed.replan
        or replayed.reason != "grab_jump_timeout"
        or replayed.keys != ()
        or nav.plan is not None
    ):
        raise AssertionError(
            f"grab_jump_hold 硬超时应释放按键并 replan: {replayed} plan={nav.plan}"
        )
    if submitted[-1] != ():
        raise AssertionError(f"硬超时必须提交松键请求: {submitted[-1:]}")

    # 连续同一小范围起跳但始终未挂绳：有限次后按失败 replan，不得无限原地跳。
    nav2 = Navigator(params=params)
    nav2.set_plan(RoutePlan(steps=[step]))
    result = None
    elapsed = 0.0
    for _ in range(600):
        result = nav2.update(world, 1.0 / 60.0)
        elapsed += 1.0 / 60.0
        if result.replan:
            break
    if (
        result is None
        or not result.replan
        or result.reason != "grab_repeated_failed"
        or result.keys != ()
    ):
        raise AssertionError(f"连续原地起跳未挂绳应失败重规划: {result}")
    if elapsed > 5.0:
        raise AssertionError(f"重复起跳失败耗时过长: {elapsed:.2f}s")
    return f"grab_jump_hold 超时→grab_jump_timeout 松键 replan；原地重复起跳 {elapsed:.2f}s→grab_repeated_failed"


def navigator_rope_grab_slope_takeoff_height() -> str:
    """斜坡上的惯性抓绳：低处坡面不提前起跳，压到与计划起跳面等高再跳。"""
    params = load_navigator_params()
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=5,
        dst_plat_id=2,
        src_x=894.8,
        src_y=-26.0,
        dst_x=851.0,
        dst_y=-386.0,
        takeoff_range=(865.0, 915.0),
        land_x_range=(841.0, 861.0),
        launch_span=43.8,
        rope_id=1,
        is_static=False,
        cost=331.0,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    slope_world = _world(910.0, y=-19.0, plat_id=5, vx=-135.0)
    slope_world.eff_x = 900.0
    result = nav.update(slope_world, 1.0 / 60.0)
    if (
        result.state != "EXEC"
        or result.reason != "grab_slope_align"
        or result.keys != ("left",)
    ):
        raise AssertionError(
            f"斜坡低处不应提前起跳: state={result.state} reason={result.reason} keys={result.keys}"
        )
    flat_world = _world(895.0, y=-26.0, plat_id=5, vx=-135.0)
    flat_world.eff_x = 891.0
    jumped = nav.update(flat_world, 1.0 / 60.0)
    if (
        jumped.reason != "grab_jump"
        or "alt" not in jumped.keys
        or "up" not in jumped.keys
    ):
        raise AssertionError(f"到达计划起跳高度应正常起跳抓绳: {jumped}")
    return "斜坡低处继续走到计划起跳面再起跳，避免提前起跳抓空"


def navigator_rope_grab_dynamic_timeout() -> str:
    """长距离走向绳底+整段攀爬的 ROPE_GRAB 不应被固定 10s 步超时在绳顶前掐断。"""
    params = load_navigator_params()
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=5,
        dst_plat_id=2,
        src_x=894.8,
        src_y=-26.0,
        dst_x=851.0,
        dst_y=-386.0,
        takeoff_range=(865.0, 915.0),
        land_x_range=(841.0, 861.0),
        launch_span=43.8,
        rope_id=1,
        is_static=False,
        cost=331.0,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    far_world = _world(1400.0, y=-26.0, plat_id=5)
    nav.update(far_world, 1.0 / 60.0)
    timeout = nav._step_timeout_for(step, nav._ctx)  # noqa: SLF001
    if timeout <= params["step_timeout_sec"] + 1.5:
        raise AssertionError(
            f"远距抓绳+整段爬绳应动态放宽超时: timeout={timeout:.2f} base={params['step_timeout_sec']}"
        )
    ctx = nav._ctx  # noqa: SLF001
    ctx.elapsed = params["step_timeout_sec"] + 0.5
    not_yet = nav.update(far_world, 1.0 / 60.0)
    if not_yet.replan:
        raise AssertionError(f"动态超时内不应在绳顶前被 step_timeout 掐断: {not_yet}")
    ctx.elapsed = timeout + 0.5
    expired = nav.update(far_world, 1.0 / 60.0)
    if not expired.replan or expired.reason != "step_timeout":
        raise AssertionError(f"超过动态上限仍应 step_timeout: {expired}")
    return f"远距抓绳+爬绳动态超时={timeout:.1f}s（固定值 {params['step_timeout_sec']:g}s），超限才重规划"


def runtime_resume_resets_anchor_tracking() -> str:
    """暂停/急停/换图/恢复后清空融合锚点时间轴，恢复首帧 anchor_lost_sec 从 0 累计。"""
    from contracts import VisionView
    from world.monster_fusion import MonsterFusion

    class _PatrolOnlyBrain:
        handover_resets_nav = True
        buff = None
        combat = None
        owner = "Patrol"

        def reset(self) -> None:
            pass

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            return BrainDecision(owner="Patrol", request=None, reason="patrol")

    fusion = MonsterFusion(
        profile={
            "fusion": {
                "lateral_deadband_px": 6.0,
                "above_min_px": 24.0,
                "below_min_px": 24.0,
                "max_obs_age_sec": 0.5,
                "max_misses": 20,
                "require_usable_for_attack": True,
                "anchor_retain_sec": 2.0,
                "anchor_retain_move_px": 12.0,
                "anchor_predict_sec": 1.2,
                "anchor_predict_max_delta_px": 240.0,
            }
        }
    )

    def _fusion_packet(ts: float, *, anchor: bool) -> ObservationPacket:
        packet = ObservationPacket(ts=ts, raw_wx=None, raw_wy=None)
        packet.vision = VisionView(
            frame_id=1,
            batch_ts=ts,
            batch_frame_id=1,
            usable_for_attack=True,
            reset_reason="",
        )
        if anchor:
            packet.yolo_player = {
                "feet": (600.0, 400.0),
                "facing": "right",
                "score": 0.9,
            }
        return packet

    world = _world(100.0)
    real = fusion.resolve(world, _fusion_packet(10.0, anchor=True))
    if real.anchor_source != "yolo" or abs(real.anchor_lost_sec) > 1e-9:
        raise AssertionError(f"真实锚点初始化失败: {real.anchor_source} {real.anchor_lost_sec}")
    lost = fusion.resolve(world, _fusion_packet(140.0, anchor=False))
    if lost.anchor_lost_sec <= 100.0 or lost.anchor_source != "none":
        raise AssertionError(f"应累计长时间丢锚: {lost.anchor_source} {lost.anchor_lost_sec}")

    engine = _FakeEngine()
    engine.fusion = fusion  # type: ignore[attr-defined]
    transport = _RecorderTransport()
    service = InputService(transport)
    clock = [10.0]
    runtime = BotRuntime(
        engine,
        service,
        patrol=Patrol([Waypoint(x=500.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=_PatrolOnlyBrain(),
        enable_hotkey=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_override=False,
        enable_guard=False,
        enable_watchdog=False,
        clock=lambda: clock[0],
    )
    runtime._watchdog_params = {  # noqa: SLF001
        "enabled": True,
        "occlusion_unstuck": {
            "enabled": True,
            "trigger_sec": 0.5,
            "window_sec": 0.5,
            "move_eps_px": 5.0,
            "action_hold_sec": 0.2,
            "cooldown_sec": 0.5,
            "max_actions": 2,
            "edge_margin_px": 20.0,
        },
    }
    runtime.start()
    try:
        runtime.pause("ui")
        if (
            fusion._last_real_anchor_ts is not None  # noqa: SLF001
            or fusion._retained_anchor is not None  # noqa: SLF001
            or fusion._anchor_lost_sec != 0.0  # noqa: SLF001
            or fusion._anchor_source != "none"  # noqa: SLF001
        ):
            raise AssertionError("pause 后应清空融合锚点时间轴/缓存")
        clock[0] += 20.0
        runtime.resume()
        for label in ("resume",):
            if (
                fusion._last_real_anchor_ts is not None  # noqa: SLF001
                or fusion._retained_anchor is not None  # noqa: SLF001
                or fusion._anchor_lost_sec != 0.0  # noqa: SLF001
            ):
                raise AssertionError(f"{label} 后锚点状态未清零")
        # 恢复首帧仍无真实锚点：anchor_lost_sec 必须从 0 重新累计，不得触发遮挡脱困。
        first = fusion.resolve(world, _fusion_packet(160.0, anchor=False))
        if first.anchor_source != "none" or abs(first.anchor_lost_sec) > 1e-9:
            raise AssertionError(
                f"恢复首帧 anchor_lost_sec 应从 0 开始: {first.anchor_source} {first.anchor_lost_sec}"
            )
        clock[0] += 0.1
        engine.snapshot = _snapshot(first)
        engine.pulse()
        if (
            runtime._occlusion_unstuck_action != "idle"  # noqa: SLF001
            or runtime._occlusion_unstuck_count != 0  # noqa: SLF001
        ):
            raise AssertionError(
                "恢复首帧不得误触发遮挡脱困: "
                f"action={runtime._occlusion_unstuck_action} count={runtime._occlusion_unstuck_count}"
            )

        # 急停/换图同样清零锚点时间轴。
        fusion.resolve(world, _fusion_packet(200.0, anchor=False))
        clock[0] += 1.0
        runtime.emergency_stop("test")
        if fusion._last_real_anchor_ts is not None or fusion._anchor_lost_sec != 0.0:  # noqa: SLF001
            raise AssertionError("emergency_stop 后锚点状态未清零")
        runtime.resume()
        fusion.resolve(world, _fusion_packet(260.0, anchor=False))
        clock[0] += 1.0
        runtime._on_map_changed(2, clock[0])  # noqa: SLF001
        if (
            fusion._last_real_anchor_ts is not None  # noqa: SLF001
            or fusion._retained_anchor is not None  # noqa: SLF001
            or fusion._anchor_lost_sec != 0.0  # noqa: SLF001
        ):
            raise AssertionError("换图后锚点状态未清零")
    finally:
        runtime.stop()
    return "pause/resume/emergency/map_change 清空锚点缓存；恢复首帧 lost_sec=0 且不误触发遮挡脱困"


def runtime_standby_resume_first_frame_no_occlusion_unstuck() -> str:
    """待命>10s 后恢复运行首帧：待命期发布的旧快照不得触发遮挡脱困。"""
    class _PatrolOnlyBrain:
        handover_resets_nav = True
        buff = None
        combat = None
        owner = "Patrol"

        def reset(self) -> None:
            pass

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            return BrainDecision(owner="Patrol", request=None, reason="patrol")

    engine = _FakeEngine()
    transport = _RecorderTransport()
    clock = [100.0]
    runtime = BotRuntime(
        engine,
        InputService(transport),
        patrol=Patrol([Waypoint(x=500.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=_PatrolOnlyBrain(),
        enable_hotkey=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_override=False,
        enable_guard=False,
        enable_watchdog=False,
        clock=lambda: clock[0],
    )
    runtime._watchdog_params = {  # noqa: SLF001
        "enabled": True,
        "occlusion_unstuck": {
            "enabled": True,
            "trigger_sec": 1.5,
            "window_sec": 1.5,
            "move_eps_px": 12.0,
            "action_hold_sec": 0.2,
            "cooldown_sec": 0.5,
            "max_actions": 2,
            "edge_margin_px": 20.0,
        },
    }
    runtime.start()
    try:
        runtime.standby("ui")
        if not runtime.paused:
            raise AssertionError("standby 后应处于待命暂停态")
        # 待命 27.57s：期间没有任何 tick（不触发脱困），但引擎快照里的 anchor_lost_sec
        # 已随待命时长累计到 27.57（实机 23:44:07.864 复现值）。
        clock[0] = 100.0 + 27.57
        stale_world = replace(
            _world(100.0), anchor_source="none", anchor_lost_sec=27.57
        )
        engine.snapshot = replace(_snapshot(stale_world), ts=clock[0] - 0.05)
        runtime.resume()
        if runtime.paused:
            raise AssertionError("resume 后应恢复运行态")
        # 恢复首帧：latest_snapshot 仍是 resume 之前发布的旧快照（ts < 重置时刻）。
        engine.pulse()
        if (
            runtime._occlusion_unstuck_action != "idle"  # noqa: SLF001
            or runtime._occlusion_unstuck_count != 0  # noqa: SLF001
        ):
            raise AssertionError(
                "待命>10s 后恢复运行首帧不得用旧快照触发遮挡脱困: "
                f"action={runtime._occlusion_unstuck_action} "  # noqa: SLF001
                f"count={runtime._occlusion_unstuck_count}"  # noqa: SLF001
            )
        # 恢复后新快照：融合层已重置，lost_sec 从 0 重新累计（0.3s < 1.5s）不触发。
        clock[0] += 0.3
        fresh = replace(_world(100.0), anchor_source="none", anchor_lost_sec=0.3)
        engine.snapshot = replace(_snapshot(fresh), ts=clock[0])
        engine.pulse()
        if (
            runtime._occlusion_unstuck_action != "idle"  # noqa: SLF001
            or runtime._occlusion_unstuck_count != 0  # noqa: SLF001
        ):
            raise AssertionError(
                "恢复后 lost=0.3s 未达阈值不应触发遮挡脱困: "
                f"action={runtime._occlusion_unstuck_action}"  # noqa: SLF001
            )
        # 恢复后真实持续失锚超过 trigger_sec：仍应正常触发脱困（修复不削弱正常功能）。
        clock[0] += 1.4
        real_lost = replace(_world(100.0), anchor_source="none", anchor_lost_sec=1.7)
        engine.snapshot = replace(_snapshot(real_lost), ts=clock[0])
        engine.pulse()
        if (
            runtime._occlusion_unstuck_action  # noqa: SLF001
            not in ("move_left", "move_right", "resume_navigation")
            or runtime._occlusion_unstuck_count != 1  # noqa: SLF001
        ):
            raise AssertionError(
                "恢复后持续失锚超阈值应正常触发一次脱困: "
                f"action={runtime._occlusion_unstuck_action} "  # noqa: SLF001
                f"count={runtime._occlusion_unstuck_count}"  # noqa: SLF001
            )
    finally:
        runtime.stop()
    return "待命 27.57s 后恢复首帧不误触发遮挡脱困；恢复后 lost=0.3s 不触发、1.7s 正常触发一次"


def runtime_teleport_sequence_survives_anchor_loss_frame() -> str:
    """瞬移按键相位进行中遇短暂失锚/失速帧：nav_busy 不得翻转打断，状态不 active→ready 闪烁。"""
    class _TeleportCombat:
        stand_max_vy_px = 40.0
        last_reason = "combat:teleport_pre"
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.teleport_active = True

        def can_attack(self, world) -> bool:
            return (
                world.plat_id is not None
                and world.rope_id is None
                and abs(float(world.vy)) <= self.stand_max_vy_px
            )

        def active_action_lock(self, now: float) -> bool:
            del now
            return bool(self.teleport_active)

        def in_teleport_guard(self, now: float) -> bool:
            del now
            return False

        def teleport_sequence_active(self, now: float) -> bool:
            del now
            return bool(self.teleport_active)

        def set_teleport_available(self, available: bool) -> None:
            del available

        def set_nav_rooted(self, active: bool) -> None:
            del active

        def set_traveling(self, active: bool) -> None:
            del active

        def set_potion_hold(self, active: bool) -> None:
            del active

    class _TeleportBrain:
        handover_resets_nav = True
        buff = None

        def __init__(self, combat: _TeleportCombat) -> None:
            self.combat = combat
            self.owner = "Combat"
            self.nav_busy_seen: list[bool] = []
            self.handovers = 0

        def reset(self) -> None:
            pass

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            del world, now, dt, nav_state
            self.nav_busy_seen.append(bool(nav_busy))
            if nav_busy:
                # 模拟真实 Brain：nav_busy 时跳过 Combat.update 让位 Patrol，
                # 交还触发 release_control() 清掉进行中的瞬移相位。
                if self.owner == "Combat":
                    self.handovers += 1
                self.owner = "Patrol"
                self.combat.teleport_active = False
                return BrainDecision(
                    owner="Patrol", request=None, reason="patrol", handover_from="Combat"
                )
            self.owner = "Combat"
            request = KeyRequest(("right",), COMBAT, 0.2)
            return BrainDecision(
                owner="Combat",
                request=request,
                reason="combat:teleport_pre_hold",
                combat=CombatDecision(True, request, "combat:teleport_pre_hold"),
            )

    engine = _FakeEngine()
    transport = _RecorderTransport()
    clock = [1.0]
    combat = _TeleportCombat()
    brain = _TeleportBrain(combat)
    runtime = BotRuntime(
        engine,
        InputService(transport),
        patrol=Patrol([], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=brain,
        enable_hotkey=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_override=False,
        enable_guard=False,
        enable_watchdog=False,
        clock=lambda: clock[0],
    )
    runtime.start()
    try:
        # 正常帧：地面站稳，Combat 掌权推进 teleport_pre_hold
        engine.snapshot = _snapshot(replace(_world(100.0), vy=0.0))
        engine.pulse()
        if brain.nav_busy_seen[-1]:
            raise AssertionError("地面正常帧 nav_busy 不应为真")
        if not combat.teleport_active or brain.handovers != 0:
            raise AssertionError("正常帧不应打断瞬移相位")
        # 短暂失锚/失速帧：实机 23:56:39.588 anchor_source=none + vy 抖动导致
        # grounded/can_attack 瞬时为假。修复前 nav_busy 翻转 → 让位 Patrol →
        # release_control 清相位 → 日志 active→ready 15ms 闪烁；修复后应保持掌权。
        clock[0] += 0.015
        engine.snapshot = _snapshot(
            replace(_world(100.0), anchor_source="none", anchor_lost_sec=0.29, vy=-310.2)
        )
        engine.pulse()
        if brain.nav_busy_seen[-1]:
            raise AssertionError(
                "瞬移相位进行中遇短暂失锚/失速帧不应翻转 nav_busy（会把相位交给 Patrol 清掉）"
            )
        if not combat.teleport_active or brain.handovers != 0:
            raise AssertionError(
                f"瞬移相位不应在短暂失锚帧回退: active={combat.teleport_active} handovers={brain.handovers}"
            )
        # 对照：瞬移相位已结束后的失速帧，nav_busy 仍应按 can_attack 门禁翻转（修复不放松正常门禁）。
        combat.teleport_active = False
        clock[0] += 0.015
        engine.pulse()
        if not brain.nav_busy_seen[-1]:
            raise AssertionError("非瞬移相位的失速帧仍应由 can_attack 门禁置 nav_busy=True")
        if combat.teleport_active or brain.handovers == 0:
            raise AssertionError("对照帧应让位 Patrol 并记录 handover")
    finally:
        runtime.stop()
    return "瞬移相位中失锚/失速帧保持 Combat 掌权不 active→ready 闪烁；无相位时门禁照常让位"


def runtime_anchor_recovery_log_quiet() -> str:
    """未真正进入脱困动作时，预测锚点切回 cv/yolo 恢复不得刷 INFO 恢复日志。"""
    import runtime as runtime_mod

    class _PatrolOnlyBrain:
        handover_resets_nav = True
        buff = None
        combat = None
        owner = "Patrol"

        def reset(self) -> None:
            pass

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            return BrainDecision(owner="Patrol", request=None, reason="patrol")

    engine = _FakeEngine()
    clock = [10.0]
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=500.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=_PatrolOnlyBrain(),
        enable_hotkey=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_override=False,
        enable_guard=False,
        enable_watchdog=False,
        clock=lambda: clock[0],
    )
    runtime._watchdog_params = {  # noqa: SLF001
        "enabled": True,
        "occlusion_unstuck": {
            "enabled": True,
            "trigger_sec": 0.5,
            "window_sec": 0.5,
            "move_eps_px": 5.0,
            "action_hold_sec": 0.2,
            "cooldown_sec": 0.5,
            "max_actions": 2,
            "edge_margin_px": 20.0,
        },
    }
    events: list[tuple[str, str]] = []
    original_log = runtime_mod._LOG

    class _CaptureLog:
        def log_event(self, level, source, event, **fields):
            events.append((str(source), str(event)))

        def __getattr__(self, name):
            return getattr(original_log, name)

    runtime.start()
    runtime_mod._LOG = _CaptureLog()
    try:
        # 普通瞬态预测帧：只置 _occlusion_unstuck_since，action 仍 idle、count=0。
        clock[0] = 10.0
        engine.snapshot = _snapshot(
            replace(
                _world(100.0),
                anchor_source="world_predicted",
                anchor_lost_sec=0.1,
                cv_miss_reason="glyph_rejected:1",
            )
        )
        engine.pulse()
        if runtime._occlusion_unstuck_action != "idle" or runtime._occlusion_unstuck_count != 0:  # noqa: SLF001
            raise AssertionError("瞬态预测帧不应进入脱困动作")
        clock[0] = 10.1
        cv_world = replace(_world(100.0), anchor_source="cv", anchor_lost_sec=0.0)
        engine.snapshot = _snapshot(cv_world)
        engine.pulse()
        recovery_events = [
            event for source, event in events if event == "视觉锚点恢复，清空遮挡脱困状态"
        ]
        if recovery_events:
            raise AssertionError(f"未触发脱困时恢复不应刷日志: {events}")

        # 真正进入过脱困动作：恢复时仍应输出一条 INFO 清空日志。
        clock[0] = 10.2
        engine.snapshot = _snapshot(
            replace(
                _world(100.0),
                anchor_source="none",
                anchor_lost_sec=1.0,
                cv_miss_reason="glyph_rejected:2",
            )
        )
        engine.pulse()
        if (
            runtime._occlusion_unstuck_action == "idle"  # noqa: SLF001
            or runtime._occlusion_unstuck_count != 1  # noqa: SLF001
        ):
            raise AssertionError(
                f"应触发一次脱困动作: action={runtime._occlusion_unstuck_action} "
                f"count={runtime._occlusion_unstuck_count}"
            )
        clock[0] = 10.3
        engine.snapshot = _snapshot(cv_world)
        engine.pulse()
        recovery_events = [
            event for source, event in events if event == "视觉锚点恢复，清空遮挡脱困状态"
        ]
        if len(recovery_events) != 1:
            raise AssertionError(f"触发过脱困后恢复应输出一次清空日志: {events}")
    finally:
        runtime_mod._LOG = original_log
        runtime.stop()
    return "未进入脱困的预测/恢复静默；真正脱困后恢复仍输出一条 INFO 清空日志"


def navigator_clears_plan_on_finish() -> str:
    """路线走完后必须清空 plan，否则 runtime 会永久停在 IDLE 不再规划。"""
    nav = Navigator(params=load_navigator_params())
    step = RouteStep(
        action="WALK", src_plat_id=0, dst_plat_id=0, src_x=0.0, src_y=300.0,
        dst_x=20.0, dst_y=300.0, is_static=True, cost=20.0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    x = 0.0
    for _ in range(600):
        x = min(20.0, x + 2.0)
        result = nav.update(_world(x), 1.0 / 60.0)
        if result.finished:
            break
    if not result.finished:
        raise AssertionError("应当走完")
    if nav.plan is not None:
        raise AssertionError("finished 后 plan 必须清空，否则主循环不会重新规划")
    if nav.update(_world(x), 1.0 / 60.0).state != "IDLE":
        raise AssertionError("无路线时应为 IDLE")
    return "走完后 plan=None、状态 IDLE，主循环可重新规划"


def navigator_walk_skips_align() -> str:
    """WALK 步不该先对齐（会对齐到身后的 src_x 导致原地左右震荡）。"""
    nav = Navigator(params=load_navigator_params())
    step = RouteStep(
        action="WALK", src_plat_id=0, dst_plat_id=0, src_x=1428.0, src_y=215.0,
        dst_x=1200.0, dst_y=215.0, is_static=True, cost=228.0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    result = nav.update(_world(1402.0, 215.0), 1.0 / 60.0)
    if result.state != "EXEC":
        raise AssertionError(f"WALK 应直接进 EXEC，实际 {result.state} {result.keys}")
    if "left" not in result.keys:
        raise AssertionError(f"应向左走向 dst_x，实际 {result.keys}")
    return "WALK 首帧即 EXEC 并朝 dst_x 走"


def navigator_walk_stall_replans() -> str:
    """WALK 卡住（怪物挡路 / 人物倒地）不许靠跳自救，必须迅速交回上层换路。"""
    params = load_navigator_params()
    nav = Navigator(params=params)
    step = RouteStep(
        action="WALK", src_plat_id=0, dst_plat_id=0, src_x=0.0, src_y=215.0,
        dst_x=200.0, dst_y=215.0, is_static=True, cost=200.0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    jumped = False
    result = None
    elapsed = 0.0
    while elapsed < params["walk_stall_sec"] + 0.5:
        result = nav.update(_world(10.0), 1.0 / 60.0)  # 位置恒定：卡住
        elapsed += 1.0 / 60.0
        if "alt" in result.keys:
            jumped = True
        if result.replan:
            break
    if jumped:
        raise AssertionError("WALK 卡住时不应按跳跃键（现场表现就是原地傻跳）")
    if result is None or not result.replan:
        raise AssertionError(f"{params['walk_stall_sec']}s 无进展应 REPLAN，实际 {result}")
    if result.reason != "walk_stalled":
        raise AssertionError(f"重规划原因应为 walk_stalled，实际 {result.reason}")
    return f"WALK 停住 {params['walk_stall_sec']}s → walk_stalled，全程不跳"


def hotkey_dry_run() -> str:
    """dry_run 下 trigger() 等价于按 F12；注册失败/被占用要能上报组合与告警。"""
    hits = []
    hotkey = EmergencyHotkey(lambda: hits.append(1), dry_run=True)
    hotkey.start()  # dry_run 不启线程
    hotkey.trigger()
    hotkey.trigger()
    hotkey.stop()
    if len(hits) != 2 or hotkey.trigger_count != 2:
        raise AssertionError("回调次数不符")
    if hotkey.running:
        raise AssertionError("dry_run 不应启动监听线程")
    if hotkey.combination != "":
        raise AssertionError("未注册时组合应为空")

    # 上层必须能看到热键告警：F12 被占用时急停靠 Ctrl+F12 或 UI 按钮。
    hotkey.warning = "F12 已被其它程序占用"
    hotkey._registered = True  # noqa: SLF001
    hotkey._modifiers = 0x0002  # noqa: SLF001
    if hotkey.combination != "Ctrl+F12":
        raise AssertionError(f"组合描述错误: {hotkey.combination}")
    return "trigger 两次回调两次；未注册时组合为空；Ctrl+F12 组合与告警可上报"


def module_purity() -> str:
    """brain 核心不得 import 硬件/截图/其他层。"""
    root = Path(__file__).resolve().parent
    problems: list[str] = []
    checked = 0
    for path in sorted(root.glob("*.py")):
        if path.name.endswith("self_test.py"):
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in _FORBIDDEN_IMPORTS:
                    problems.append(f"{path.name}: from {node.module}")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}，无硬件/截图/跨层依赖"


def runtime_map_change_paused_resume_absorb() -> str:
    """换图停手只在运行中生效：停手后不自动恢复；待命期间换图，恢复运行后直接按新图开工。"""
    import json

    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "waypoints.json"
        path.write_text(
            json.dumps(
                {
                    "maps": {
                        "1": {"waypoints": [{"x": -500, "plat_id": 0}]},
                        "2": {"waypoints": [{"x": 200, "plat_id": 0}]},
                    }
                }
            ),
            encoding="utf-8",
        )
        runtime = BotRuntime(
            engine,
            service,
            patrol=Patrol(map_id=1, waypoint_path=path),
            planner_factory=lambda map_id: PathPlanner(_simple_compiled(map_id)),
            waypoint_path=path,
            enable_hotkey=False,
        )
        runtime.start()
        engine.snapshot = _snapshot(_world(10.0), map_id=1)
        engine.pulse()
        # 运行中换图：软停手(map_changed)，后续多帧保持停手、不得自动恢复或在 2 号图空跑
        engine.snapshot = _snapshot(_world(10.0), map_id=2)
        engine.pulse()
        if not runtime.paused or runtime.last_pause_reason != "map_changed":
            raise AssertionError(
                f"运行中换图应停手 map_changed: paused={runtime.paused} "
                f"reason={runtime.last_pause_reason}"
            )
        for _ in range(3):
            engine.pulse()
        if not runtime.paused or runtime.last_pause_reason != "map_changed":
            raise AssertionError(
                f"换图停手后不得自动恢复: paused={runtime.paused} reason={runtime.last_pause_reason}"
            )
        # 待命期间换图（人工把角色带去别的图）→ 点恢复运行：以当前地图为起点直接开工
        runtime.standby()
        engine.snapshot = _snapshot(_world(10.0), map_id=1)
        engine.pulse()
        runtime.resume()
        engine.pulse()
        if runtime.paused:
            raise AssertionError(
                f"待命期间换图后恢复运行不应再被停手: {runtime.last_pause_reason}"
            )
        if runtime._engine_map_id != 1 or len(runtime.patrol.waypoints) != 1:  # noqa: SLF001
            raise AssertionError(
                f"恢复运行后应切到当前地图 1 及其航点: map={runtime._engine_map_id} "
                f"waypoints={len(runtime.patrol.waypoints)}"
            )
        if "left" not in transport.pressed or "right" in transport.pressed:
            raise AssertionError(f"恢复运行后应按当前地图航点左走: {transport.pressed}")
        runtime.stop()
    return "运行中换图停手(map_changed)且不自动恢复；待命期间换图后恢复运行直接按新图开工"


def runtime_cross_map_patrol_degradation() -> str:
    """跨图巡逻泛化：手写航点图 / spawn_profile 自动航点图 / 无数据地图（no_waypoint 软停手）均零异常。"""
    import json

    import planner.spawn_waypoints as spawn_mod

    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    compiled_flat = _simple_compiled(1)
    compiled_two_tier = _two_tier_compiled(2)
    compiled_auto = _simple_compiled(3)
    compiled_missing = _simple_compiled(424242)

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "waypoints.json"
        path.write_text(
            json.dumps(
                {
                    "maps": {
                        "1": {"waypoints": [{"x": 200, "plat_id": 0}, {"x": 800, "plat_id": 0}]},
                        "2": {"waypoints": [{"x": 100, "plat_id": 0}]},
                    }
                }
            ),
            encoding="utf-8",
        )
        spawns_root = root / "spawns"
        spawns_root.mkdir()
        (spawns_root / "3.json").write_text(
            json.dumps(
                {
                    "spawns": [
                        {"mob_id": 100100, "x": 200, "cy": 300},
                        {"mob_id": 100100, "x": 320, "cy": 300},
                        {"mob_id": 120100, "x": 800, "cy": 300},
                    ]
                }
            ),
            encoding="utf-8",
        )
        old_root = spawn_mod.DEFAULT_SPAWN_ROOT
        spawn_mod.DEFAULT_SPAWN_ROOT = spawns_root
        try:
            by_map = {
                1: compiled_flat,
                2: compiled_two_tier,
                3: compiled_auto,
                424242: compiled_missing,
            }
            runtime = BotRuntime(
                engine,
                service,
                planner_factory=lambda mid: PathPlanner(by_map[int(mid)]),
                waypoint_path=path,
                enable_hotkey=False,
            )
            runtime.start()
            # 地图1：使用手写航点
            engine.snapshot = _snapshot(_world(150.0), map_id=1)
            engine.pulse()
            if len(runtime.patrol.waypoints) != 2:
                raise AssertionError(
                    f"地图1 应加载 2 个手写航点，实际 {len(runtime.patrol.waypoints)}"
                )
            # 地图2：多层落差图，换图自动切换航点；运行中换图先软停手，恢复后继续
            engine.snapshot = _snapshot(_world(50.0, y=400.0, plat_id=0), map_id=2)
            engine.pulse()
            if len(runtime.patrol.waypoints) != 1:
                raise AssertionError(
                    f"地图2 应加载 1 个航点，实际 {len(runtime.patrol.waypoints)}"
                )
            if not runtime.paused or runtime.last_pause_reason != "map_changed":
                raise AssertionError(
                    f"换到地图2 应软停手(map_changed): paused={runtime.paused} "
                    f"reason={runtime.last_pause_reason}"
                )
            runtime.resume()
            engine.pulse()
            # 地图3：无手写航点 → 按 spawn_profile + 刷怪点自动生成 2 个猎区航点（换图零配置）
            # 角色位于 x=750（靠近第 2 个猎区 x≈800）：首帧应就近选起点航点，而不是从远端第 1 个开始。
            engine.snapshot = _snapshot(_world(750.0), map_id=3)
            engine.pulse()
            if len(runtime.patrol.waypoints) != 2:
                raise AssertionError(
                    f"地图3 应按 spawn_profile 自动生成 2 个航点，实际 {len(runtime.patrol.waypoints)}"
                )
            if not runtime.paused or runtime.last_pause_reason != "map_changed":
                raise AssertionError(
                    f"换到地图3 应软停手(map_changed): paused={runtime.paused} "
                    f"reason={runtime.last_pause_reason}"
                )
            runtime.resume()
            engine.pulse()
            if runtime.paused:
                raise AssertionError(f"自动生成航点后恢复运行不应停手: {runtime.last_pause_reason}")
            if runtime.patrol.index != 1:
                raise AssertionError(
                    f"换图恢复后应就近选起点航点 index=1，实际 {runtime.patrol.index}"
                )
            # 地图4：无手写航点且无刷怪数据 → 按 no_waypoint 优雅软停手，不抛异常
            engine.snapshot = _snapshot(_world(150.0), map_id=424242)
            engine.pulse()
            if len(runtime.patrol.waypoints) != 0:
                raise AssertionError("无数据地图不应残留上一张图的航点")
            if not runtime.paused or runtime.last_pause_reason != "patrol_exhausted":
                raise AssertionError(
                    f"无航点地图应软停手(patrol_exhausted): paused={runtime.paused} "
                    f"reason={runtime.last_pause_reason}"
                )
            if runtime.last_error:
                raise AssertionError(f"无航点地图不得报异常: {runtime.last_error}")
            runtime.stop()
        finally:
            spawn_mod.DEFAULT_SPAWN_ROOT = old_root
    return "手写航点图/多层图/spawn_profile 自动航点图/无数据地图(no_waypoint 软停手) 换图零改代码均通过"


def patrol_platform_clear() -> str:
    """平台清怪保护：与 hotspot 开关解耦；闪白/近期漏检目标仍算存活，过期漏检视为已清空。"""
    params = _params()
    params["hotspot"] = {"enabled": False}
    world = _world(300.0, y=100.0, plat_id=5)
    hold = params["arrive_hold_sec"]

    def make_patrol() -> Patrol:
        patrol = Patrol(
            [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)], params=params
        )
        patrol.set_platform_bounds(lambda pid: (0.0, 600.0) if pid == 5 else None)
        return patrol

    live = {
        "dx": 10.0,
        "dy": 30.0,
        "attackable": True,
        "obs_age": 0.02,
        "misses": 0,
    }
    p1 = make_patrol()
    p1.update(replace(world, monsters=[live]), 0.0)
    d1 = p1.update(replace(world, monsters=[live]), hold + 0.1)
    if d1.arrived or d1.reason != "dwell":
        raise AssertionError(f"平台仍有可攻击怪时不得推进航点: {d1}")

    flash = {
        "dx": 10.0,
        "dy": 30.0,
        "attackable": False,
        "gate_reason": "extrapolated",
        "obs_age": 0.2,
        "misses": 2,
    }
    p2 = make_patrol()
    p2.update(replace(world, monsters=[flash]), 0.0)
    d2 = p2.update(replace(world, monsters=[flash]), hold + 0.1)
    if d2.arrived:
        raise AssertionError(f"受击闪白/近期漏检中的怪不得判清空提前离开平台: {d2}")

    stale = {
        "dx": 10.0,
        "dy": 30.0,
        "attackable": False,
        "obs_age": 1.5,
        "misses": 12,
    }
    p3 = make_patrol()
    p3.update(replace(world, monsters=[stale]), 0.0)
    d3 = p3.update(replace(world, monsters=[stale]), hold + 0.1)
    if not d3.arrived:
        raise AssertionError(f"超出观测窗口/漏检上限的目标不应继续阻塞推进: {d3}")

    # 长平台远端存活怪（超出平台清怪半径）：不阻塞离台推进，避免在长平台被钉死。
    radius = float(params["platform_clear_radius_px"])
    far_x = radius + 120.0
    far = {"dx": far_x, "dy": 30.0, "attackable": True, "obs_age": 0.02, "misses": 0}
    p4 = Patrol(
        [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)], params=params
    )
    p4.set_platform_bounds(lambda pid: (0.0, 3000.0) if pid == 5 else None)
    p4.update(replace(world, monsters=[far]), 0.0)
    d4 = p4.update(replace(world, monsters=[far]), hold + 0.1)
    if not d4.arrived:
        raise AssertionError(f"超出清怪半径的远端怪不应阻塞离台推进: {d4}")

    # 离台清怪防抖确认窗：平台无怪时 arrive_hold_sec 与 platform_clear_hold_sec
    # 并行计时（取 max），不得串行叠加成 hold + clear_hold。
    clear_hold = float(params.get("platform_clear_hold_sec", 0.0))
    if clear_hold > 0.0:
        p5 = Patrol(
            [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)], params=params
        )
        p5.set_platform_bounds(lambda pid: (0.0, 600.0) if pid == 5 else None)
        empty = replace(world, monsters=[])
        p5.update(empty, 0.0)
        early = p5.update(empty, clear_hold * 0.5)
        if early.arrived:
            raise AssertionError(f"清空确认窗未满不得离台: {early}")
        parallel_at = max(hold, clear_hold) + 0.02
        if parallel_at >= hold + clear_hold - 1e-6:
            raise AssertionError("测试参数应满足并行 max 小于串行累加 hold+clear_hold")
        late = p5.update(empty, parallel_at)
        if not late.arrived:
            raise AssertionError(f"并行确认窗满（max 而非串行叠加）后应允许离台: {late}")

    # 邻层怪（垂直偏移超出 platform_clear_y_extra_px 容差）不得阻塞离台。
    adjacent_dy = float(params["platform_clear_center_offset_px"]) + float(
        max(float(params["plat_y_tolerance_px"]), abs(float(params["platform_clear_center_offset_px"])))
        + float(params["platform_clear_y_extra_px"])
        + 8.0
    )
    adjacent = {
        "dx": 10.0,
        "dy": adjacent_dy,
        "attackable": True,
        "obs_age": 0.02,
        "misses": 0,
    }
    p6 = Patrol(
        [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)], params=params
    )
    p6.set_platform_bounds(lambda pid: (0.0, 600.0) if pid == 5 else None)
    p6.update(replace(world, monsters=[adjacent]), 0.0)
    d6 = p6.update(
        replace(world, monsters=[adjacent]), max(hold, clear_hold) + 0.02
    )
    if not d6.arrived:
        raise AssertionError(f"邻层怪不应阻塞离台推进: {d6} params={params}")

    # 技能目标白名单注入：被当前技能忽略的类名（如未训练/不可伤害目标）不阻塞离台。
    p7 = Patrol(
        [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)], params=params
    )
    p7.set_platform_bounds(lambda pid: (0.0, 600.0) if pid == 5 else None)
    p7.set_target_filter(lambda name: name in ("小幽灵",))
    ignored = {
        "name": "青蛇",
        "dx": 10.0,
        "dy": 30.0,
        "attackable": True,
        "obs_age": 0.02,
        "misses": 0,
    }
    p7.update(replace(world, monsters=[ignored]), 0.0)
    d7 = p7.update(replace(world, monsters=[ignored]), max(hold, clear_hold) + 0.02)
    if not d7.arrived:
        raise AssertionError(f"被技能 target_names 忽略的目标不应阻塞离台推进: {d7}")
    p8 = Patrol(
        [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)], params=params
    )
    p8.set_platform_bounds(lambda pid: (0.0, 600.0) if pid == 5 else None)
    p8.set_target_filter(lambda name: name in ("小幽灵",))
    allowed_live = dict(ignored, name="小幽灵")
    p8.update(replace(world, monsters=[allowed_live]), 0.0)
    d8 = p8.update(replace(world, monsters=[allowed_live]), max(hold, clear_hold) + 0.02)
    if d8.arrived:
        raise AssertionError(f"技能白名单内仍存活的怪必须继续阻塞离台: {d8}")

    # 死亡/消散框（dying/dead）不得被当作闪白存活怪阻塞离台或同平台扫点。
    dying_box = {
        "dx": 10.0,
        "dy": 30.0,
        "attackable": False,
        "gate_reason": "dying",
        "state": "dead",
        "obs_age": 0.05,
        "misses": 1,
    }
    p9 = make_patrol()
    p9.update(replace(world, monsters=[dying_box]), 0.0)
    d9 = p9.update(replace(world, monsters=[dying_box]), max(hold, clear_hold) + 0.02)
    if not d9.arrived:
        raise AssertionError(f"state=dead 的死亡框不应阻塞离台: {d9}")
    # 同平台扫点：死亡框也不应触发 flashing_near 停留。
    p10 = Patrol(
        [Waypoint(x=300.0, plat_id=5), Waypoint(x=450.0, plat_id=5)], params=params
    )
    p10.set_platform_bounds(lambda pid: (0.0, 600.0) if pid == 5 else None)
    same_world = _world(300.0, y=100.0, plat_id=5)
    p10.update(replace(same_world, monsters=[dying_box]), 0.0)
    d10 = p10.update(replace(same_world, monsters=[dying_box]), hold + 0.02)
    if not d10.arrived:
        raise AssertionError(f"同平台扫点不应被死亡框阻塞: {d10}")

    # 热区持续有怪/残影时超过 platform_clear_max_wait_sec 必须强制推进，防止单点死站。
    max_wait = float(params.get("platform_clear_max_wait_sec", 3.5))
    if max_wait <= hold:
        raise AssertionError(f"测试参数 platform_clear_max_wait_sec 应大于 arrive_hold_sec: {max_wait}")
    p11 = make_patrol()
    p11.update(replace(world, monsters=[live]), 0.0)
    mid = p11.update(replace(world, monsters=[live]), hold + 0.1)
    if mid.arrived:
        raise AssertionError("最大等待上限未满时仍应等待清怪")
    near_cap = p11.update(replace(world, monsters=[live]), max_wait - 0.1)
    if near_cap.arrived:
        raise AssertionError(f"最大等待上限前不应提前推进: {near_cap}")
    capped = p11.update(replace(world, monsters=[live]), max_wait + 0.05)
    if not capped.arrived:
        raise AssertionError(f"超过 platform_clear_max_wait_sec 必须强制推进: {capped}")
    return "死亡/消散框不阻塞；闪白仅限 extrapolated 线索；超最大等待强制推进；并行确认窗生效"


def runtime_drop_reanchor_and_preempt() -> str:
    """掉落到新平台：重锚同平台最近航点（带冷却防抖）；回程未发射瞬态允许原地清怪抢权。"""
    from contracts import RoutePlan, RouteStep
    from motion.navigator import ALIGN, EXEC, NavResult, Navigator, load_navigator_params

    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    compiled = _two_tier_compiled(1)
    patrol = Patrol(
        [
            Waypoint(x=200.0, plat_id=0),
            Waypoint(x=300.0, plat_id=1),
            Waypoint(x=600.0, plat_id=1),
        ],
        params=_params(),
    )
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(compiled),
        navigator=Navigator(params=load_navigator_params()),
        enable_hotkey=False,
    )
    lower = _world(280.0, y=400.0, plat_id=1)
    if not runtime._maybe_reanchor_after_drop(lower, 1.0, "knockback_end"):
        raise AssertionError("掉落到有航点的新平台应重锚")
    if patrol.index != 1:
        raise AssertionError(f"重锚应选新平台最近航点 index=1，实际 {patrol.index}")
    if runtime._maybe_reanchor_after_drop(
        _world(620.0, y=400.0, plat_id=1), 2.0, "knockback_end"
    ):
        raise AssertionError("重锚冷却期内不应再次重锚（防高低台反复跳变）")
    # 仍在当前目标航点所在平台（同平台被击退）：不做无意义重锚，避免同平台相邻航点间来回跳变。
    if runtime._maybe_reanchor_after_drop(
        _world(620.0, y=400.0, plat_id=1), 5.0, "knockback_end"
    ):
        raise AssertionError("仍在当前航点平台时不应重锚")
    if patrol.index != 1:
        raise AssertionError(f"同平台击退不应改变航点索引，实际 {patrol.index}")
    # 被击退/掉回已走过的旧平台（小索引旧航点）：不得把航点索引反复拉回，避免局部画圈。
    if runtime._maybe_reanchor_after_drop(
        _world(180.0, y=100.0, plat_id=0), 9.0, "off_src_platform"
    ):
        raise AssertionError("落回已走过平台且只有后向旧航点时不应重锚拉回")
    if patrol.index != 1:
        raise AssertionError(f"后向旧航点不得改变当前进度索引，实际 {patrol.index}")
    idx_before = patrol.index
    if runtime._maybe_reanchor_after_drop(
        _world(100.0, y=200.0, plat_id=9), 12.0, "knockback_end"
    ):
        raise AssertionError("当前平台无航点时不应强行重锚")
    if patrol.index != idx_before:
        raise AssertionError("无匹配航点时索引应保持不变")
    # 前向可接受航点仍可重锚（当前 index=1，plat1 上的 index=2 为下一优先级航点）。
    patrol._visited_at.clear()  # noqa: SLF001
    patrol._index = 0  # noqa: SLF001
    runtime._reanchor_platform_at.clear()  # noqa: SLF001
    runtime._last_reanchor_at = float("-inf")  # noqa: SLF001
    runtime._reanchor_window.clear()  # noqa: SLF001
    if not runtime._maybe_reanchor_after_drop(
        _world(620.0, y=400.0, plat_id=1), 20.0, "knockback_end"
    ):
        raise AssertionError("前向合理距离内的同平台航点应允许重锚")
    if patrol.index != 1:
        raise AssertionError(f"前向重锚应选择下一航点 index=1，实际 {patrol.index}")
    # 连续重锚节流：窗口内达到 burst_max 后即使冷却/平台冷却均已过，也保留原航点防互踢。
    runtime._reanchor_window.clear()  # noqa: SLF001
    runtime._reanchor_window.extend([19.0, 20.0])  # noqa: SLF001
    runtime._last_reanchor_at = float("-inf")  # noqa: SLF001
    runtime._reanchor_platform_at.clear()  # noqa: SLF001
    patrol._visited_at.clear()  # noqa: SLF001
    patrol._index = 0  # noqa: SLF001
    if runtime._maybe_reanchor_after_drop(
        _world(620.0, y=400.0, plat_id=1), 21.0, "knockback_end"
    ):
        raise AssertionError("连续重锚达到窗口上限时应节流保留原航点")
    if patrol.index != 0:
        raise AssertionError(f"节流期间不应改变航点索引，实际 {patrol.index}")

    # 回程/行进步骤：只在长距离 ALIGN 行走且离起跳点足够远时允许 Combat 抢权；
    # 距起跳窗很近或已进入发射瞬态（grab_runup/jumped）一律禁止。
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=100.0,
        dst_x=200.0,
        dst_y=400.0,
        takeoff_range=(195.0, 205.0),
        land_x_range=(195.0, 205.0),
        launch_span=0.0,
        rope_id=1,
        is_static=False,
        cost=0.0,
    )
    nav = Navigator(params=load_navigator_params())
    runtime._navigator = nav
    nav.set_plan(RoutePlan(steps=[step]))
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")
    far_world = _world(20.0, y=100.0, plat_id=0)
    if not runtime._combat_may_preempt_runup(step, far_world):
        raise AssertionError("抓绳长距离 align_walk（超过 align_preempt_gap_px）应允许 Combat 清怪")
    near_world = _world(190.0, y=100.0, plat_id=0)
    if runtime._combat_may_preempt_runup(step, near_world):
        raise AssertionError("抓绳距起跳窗很近的微调阶段不得允许战斗抢权")
    if nav._ctx is not None:
        nav._ctx.jumped = True
        nav._enter(nav._ctx, EXEC)
    if runtime._combat_may_preempt_runup(step, far_world):
        raise AssertionError("抓绳/下跳发射瞬态不得允许战斗抢权")
    return "掉落新平台重锚同平台最近航点/冷却防抖/无匹配保持；长距离对齐可抢权、微调/发射瞬态禁抢权"


def patrol_same_platform_clear_guard() -> str:
    """同平台近身有存活/闪白怪时短窗停留；到 platform_clear_max_wait_sec 打 force_advance 日志并推进；近期交战后抑制 hotspot_switch。"""
    from logbus import get_bus

    params = _params(
        same_platform_clear_guard=True,
        platform_clear_max_wait_sec=0.5,
    )
    pts = [Waypoint(x=100.0, plat_id=0), Waypoint(x=500.0, plat_id=0)]
    world = _world(100.0, y=300.0, plat_id=0)
    world.monsters = [
        {"attackable": True, "name": "小幽灵", "dx": 0.0, "dy": 0.0, "obs_age": 0.01, "misses": 0}
    ]
    patrol = Patrol(pts, params=params)
    first = patrol.update(world, 0.0)
    mid = patrol.update(world, 0.4)
    if first.arrived or mid.arrived or mid.reason != "dwell":
        raise AssertionError(f"同平台近身有存活怪时应在短窗内停留清怪: {first} / {mid}")
    bus = get_bus()
    seq = bus.latest_seq
    forced = patrol.update(world, 0.6)
    if not forced.arrived or patrol.index != 1:
        raise AssertionError(f"超过 platform_clear_max_wait_sec 应强制推进下一航点: {forced}")
    msg = "\n".join(e.message for e in bus.tail(after_seq=seq))
    if "reason=force_advance" not in msg or "live_count=1" not in msg or "zone_elapsed=" not in msg:
        raise AssertionError(f"force_advance 应打印带 reason/zone_elapsed/live_count 的日志: {msg}")
    # 可配置关闭：同平台近身存活怪不再额外停留（仍受 hold_sec 约束）。
    off = Patrol(
        pts,
        params=_params(same_platform_clear_guard=False, platform_clear_max_wait_sec=0.5),
    )
    off.update(world, 0.0)
    advanced = off.update(world, 0.3)
    if not advanced.arrived:
        raise AssertionError(f"关闭 same_platform_clear_guard 后应恢复原推进行为: {advanced}")

    # Combat 刚真实出过招时短窗抑制 hotspot_switch。
    hotspot = dict(load_patrol_params()["hotspot"])
    hotspot.update(
        {
            "enabled": True, "cluster_radius_px": 150.0, "cluster_dy_px": 50.0,
            "min_targets": 1, "count_weight": 1.0, "distance_weight": 0.00035,
            "switch_margin": 0.5, "max_switch_distance_px": 0.0, "skip_cooldown_sec": 5.0, "target_names": [],
        }
    )
    hp = Patrol(
        [Waypoint(x=100.0, plat_id=0, radius=10.0), Waypoint(x=500.0, plat_id=0, radius=10.0)],
        params=_params(hotspot=hotspot),
    )
    hp.set_surface_lookup(lambda pid, x: 100.0 if int(pid) == 0 else 200.0)
    hw = _world(0.0, y=100.0, plat_id=0)
    hw.monsters = [
        {"attackable": True, "name": "小幽灵", "dx": 490.0 + i * 10.0, "dy": 0.0,
         "obs_age": 0.01, "misses": 0}
        for i in range(4)
    ]
    hp.set_combat_recent_provider(lambda now: True)
    held = hp.update(hw, 0.0)
    if held.reason == "hotspot_switch" or hp.index != 0:
        raise AssertionError(f"Combat 刚出过招时应抑制 hotspot_switch: {held}")
    hp.set_combat_recent_provider(lambda now: False)
    switched = hp.update(hw, 0.1)
    if switched.reason != "hotspot_switch" or hp.index != 1:
        raise AssertionError(f"近期交战窗结束后应恢复正常 hotspot_switch: {switched}")
    return "同平台近身存活怪短窗停留并在上限后 force_advance 日志推进；关闭开关恢复原行为；近期交战抑制 hotspot_switch"


def patrol_edge_guard_skips_clear_wait() -> str:
    """贴边拒战（Combat 因击退安全边距整轮拒战）时不在同平台航点空等清怪，直接推进下一航点。"""
    params = _params(
        same_platform_clear_guard=True,
        platform_clear_max_wait_sec=3.5,
    )
    pts = [Waypoint(x=1672.0, plat_id=5), Waypoint(x=1417.0, plat_id=5)]
    world = _world(1674.0, y=94.0, plat_id=5)
    world.monsters = [
        {
            "attackable": True,
            "name": "僵尸",
            "dx": -103.0,
            "dy": 0.0,
            "obs_age": 0.01,
            "misses": 0,
        }
    ]
    # 对照：无贴边拒战信号时保持原逻辑（同平台有活怪 → 停留清怪）。
    baseline = Patrol(pts, params=params)
    held = baseline.update(world, 0.0)
    if held.arrived or held.reason != "dwell":
        raise AssertionError(f"未贴边拒战时应保持原 dwell 清怪等待: {held}")
    # 贴边拒战：立刻推进到同平台下一航点（不再空等 platform_clear_max_wait_sec）。
    patrol = Patrol(pts, params=params)
    patrol.set_combat_edge_blocked_provider(lambda now: True)
    first = patrol.update(world, 0.0)
    if not first.arrived or patrol.index != 1 or first.reason != "edge_step_away":
        raise AssertionError(f"贴边拒战应跳过清怪等待并推进下一航点(edge_step_away): {first} idx={patrol.index}")
    if abs(float(patrol.current.x) - 1417.0) > 1e-6:
        raise AssertionError(f"应推进到同平台更靠台内的下一航点: {patrol.current}")
    # 下一航点跨平台：有同平台更靠台内航点时优先切过去；无备选则跳过清怪等待推进离台。
    cross_pts = [
        Waypoint(x=1672.0, plat_id=5),
        Waypoint(x=2289.0, plat_id=6),
        Waypoint(x=1200.0, plat_id=5),
    ]
    cross = Patrol(cross_pts, params=params)
    cross.set_platform_bounds(
        lambda pid: (-40.0, 1760.0) if int(pid) == 5 else (1760.0, 2380.0)
    )
    cross.set_combat_edge_blocked_provider(lambda now: True)
    cross_switched = cross.update(world, 0.0)
    if (
        not cross_switched.arrived
        or cross.index != 2
        or cross_switched.reason != "edge_step_away"
    ):
        raise AssertionError(
            f"跨平台下一航点应优先切同平台更靠台内航点: {cross_switched} idx={cross.index}"
        )
    no_alt = Patrol(
        [Waypoint(x=1672.0, plat_id=5), Waypoint(x=2289.0, plat_id=6)],
        params=params,
    )
    no_alt.set_combat_edge_blocked_provider(lambda now: True)
    no_alt_res = no_alt.update(world, 0.0)
    if (
        not no_alt_res.arrived
        or no_alt.index != 1
        or no_alt_res.reason != "edge_step_away"
    ):
        raise AssertionError(
            f"跨平台且无同平台备选时应跳过清怪等待直接推进离台: {no_alt_res} idx={no_alt.index}"
        )
    return "贴边拒战同平台立即推进下一航点；跨平台优先切同平台靠内航点，无备选直接推进离台"


def patrol_clear_activity_timeout() -> str:
    """无战斗活动超时 + 硬上限：持续交战/活怪变化不触发旧固定总时长误推进。"""
    params = _params(
        platform_clear_max_wait_sec=0.5,
        platform_clear_hard_max_sec=2.0,
    )
    pts = [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)]
    world = _world(300.0, y=100.0, plat_id=5)
    live = {"dx": 10.0, "dy": 30.0, "attackable": True, "obs_age": 0.02, "misses": 0}
    # 1) 持续交战活动期间不在 0.5s 无活动超时被踢走，达到 2s 硬上限才强制推进。
    p1 = Patrol(pts, params=params)
    p1.set_combat_recent_provider(lambda now: True)
    p1.update(replace(world, monsters=[live]), 0.0)
    if p1.update(replace(world, monsters=[live]), 0.6).arrived:
        raise AssertionError("持续交战活动期间不得在 0.5s 无活动超时被强制推进")
    if p1.update(replace(world, monsters=[live]), 1.4).arrived:
        raise AssertionError("持续交战活动期间不得被中途强制推进")
    hard = p1.update(replace(world, monsters=[live]), 2.05)
    if not hard.arrived:
        raise AssertionError(f"达到 platform_clear_hard_max_sec 必须推进防止死站: {hard}")

    # 2) 无活动（未出招、活怪数量不变）时仍按 platform_clear_max_wait_sec 超时。
    p2 = Patrol(pts, params=params)
    p2.set_combat_recent_provider(lambda now: False)
    p2.update(replace(world, monsters=[live]), 0.0)
    if p2.update(replace(world, monsters=[live]), 0.4).arrived:
        raise AssertionError("无活动超时未满不应推进")
    if not p2.update(replace(world, monsters=[live]), 0.55).arrived:
        raise AssertionError("无活动超时到期应强制推进")

    # 3) 活怪数量变化（击杀/新目标进入）刷新活动时间，不误触发无活动超时。
    two = [dict(live), {**live, "dx": 40.0}]
    p3 = Patrol(pts, params=params)
    p3.set_combat_recent_provider(lambda now: False)
    p3.update(replace(world, monsters=two), 0.0)
    p3.update(replace(world, monsters=[live]), 0.45)  # 2→1 击杀变化
    if p3.update(replace(world, monsters=[live]), 0.8).arrived:
        raise AssertionError("活怪数量刚变化后 0.35s 不应无活动超时推进")
    if not p3.update(replace(world, monsters=[live]), 1.02).arrived:
        raise AssertionError("活怪数量变化后满无活动超时应推进")
    return "持续交战按硬上限推进；无活动按 max_wait 超时；活怪数量变化刷新活动时间"


def patrol_hotspot_max_switch_distance() -> str:
    """已走远时不再被远处另一侧新怪簇吸回去：超过最大改选距离的热点不切换。"""
    hotspot = dict(load_patrol_params()["hotspot"])
    hotspot.update(
        {
            "enabled": True,
            "cluster_radius_px": 150.0,
            "cluster_dy_px": 50.0,
            "min_targets": 1,
            "count_weight": 1.0,
            "distance_weight": 0.0,
            "switch_margin": 0.0,
            "max_switch_distance_px": 420.0,
            "skip_cooldown_sec": 5.0,
            "target_names": [],
        }
    )
    params = _params(hotspot=hotspot)
    patrol = Patrol(
        [
            Waypoint(x=100.0, plat_id=0),
            Waypoint(x=1300.0, plat_id=0),
            Waypoint(x=600.0, plat_id=0),
        ],
        params=params,
    )
    patrol.set_surface_lookup(lambda pid, x: 100.0 if int(pid) == 0 else None)
    patrol._index = 2  # noqa: SLF001
    world = _world(1500.0, y=100.0, plat_id=0)
    world.monsters = [
        {"attackable": True, "name": "小幽灵", "dx": -1400.0, "dy": 0.0},
    ]
    far = patrol.update(world, now=0.0)
    if far.reason != "travel" or patrol.index != 2:
        raise AssertionError(f"超过 max_switch_distance 的远处热点不应改选: {far} idx={patrol.index}")
    world.monsters = [
        {"attackable": True, "name": "小幽灵", "dx": -200.0, "dy": 0.0},
    ]
    near = patrol.update(world, now=0.1)
    if near.reason != "hotspot_switch" or patrol.index != 1:
        raise AssertionError(f"限距内的近处热点应正常切换: {near} idx={patrol.index}")
    return "热点改选受 max_switch_distance 限距：远处不折返，近处正常切换"


def patrol_force_advance_far_monster_no_backtrack() -> str:
    """force_advance 时残余怪在本地清怪半径外：不切同平台远端航点折返。"""
    hotspot = dict(load_patrol_params()["hotspot"])
    hotspot.update(
        {
            "enabled": True,
            "cluster_radius_px": 150.0,
            "cluster_dy_px": 50.0,
            "min_targets": 2,
            "count_weight": 1.0,
            "distance_weight": 0.00035,
            "switch_margin": 0.4,
            "max_switch_distance_px": 420.0,
            "skip_cooldown_sec": 5.0,
            "target_names": [],
        }
    )
    params = dict(
        _params(hotspot=hotspot),
        platform_clear_max_wait_sec=0.5,
        platform_clear_hard_max_sec=12.0,
    )
    patrol = Patrol(
        [
            Waypoint(x=1000.0, plat_id=5),
            Waypoint(x=900.0, plat_id=5),
            Waypoint(x=300.0, plat_id=5),
            Waypoint(x=100.0, plat_id=6),
        ],
        params=params,
    )
    patrol._index = 2  # noqa: SLF001
    patrol.set_platform_bounds(lambda pid: (0.0, 1800.0) if int(pid) == 5 else None)
    patrol.set_surface_lookup(lambda pid, x: 100.0)
    world = _world(300.0, y=100.0, plat_id=5)
    world.monsters = [
        {"attackable": True, "name": "小幽灵", "dx": 900.0, "dy": 30.0},
    ]
    patrol.update(world, 0.0)
    forced = patrol.update(world, 0.6)
    if not forced.arrived or patrol.index != 3:
        raise AssertionError(
            f"远端落单怪超出本地清怪半径时不应折返同平台，应推进跨平台: {forced} idx={patrol.index}"
        )
    return "force_advance 仅对本地清怪半径内活怪改同平台航点；远端落单怪不折返"


def patrol_engaged_blocks_cross_platform_advance() -> str:
    """刚出招仍在战斗宽限窗：即使本帧漏检无怪，跨平台离台也必须等待清怪/安静。"""
    params = dict(
        _params(),
        platform_clear_max_wait_sec=3.5,
        platform_clear_hold_sec=0.2,
        platform_clear_hard_max_sec=12.0,
    )
    hold = float(params["arrive_hold_sec"])
    clear_hold = float(params["platform_clear_hold_sec"])
    world = _world(300.0, y=100.0, plat_id=5)
    empty = replace(world, monsters=[])
    patrol = Patrol(
        [Waypoint(x=300.0, plat_id=5), Waypoint(x=100.0, plat_id=6)],
        params=params,
    )
    patrol.set_platform_bounds(lambda pid: (0.0, 600.0) if int(pid) == 5 else None)
    engaged = [True]
    patrol.set_combat_recent_provider(lambda now: engaged[0])
    first = patrol.update(empty, 0.0)
    if first.arrived:
        raise AssertionError("进入离台热区首帧不应推进")
    blocked = patrol.update(empty, hold + clear_hold + 0.1)
    if blocked.arrived or blocked.reason != "dwell" or patrol.index != 0:
        raise AssertionError(
            f"仍在战斗宽限窗内即使本帧漏检无怪也不得跨平台推进: {blocked} index={patrol.index}"
        )
    if patrol.update(empty, 2.0).arrived:
        raise AssertionError("战斗宽限窗未结束前反复调用也不得推进")
    engaged[0] = False
    quiet_start = 3.0
    waiting = patrol.update(empty, quiet_start)
    if waiting.arrived:
        raise AssertionError("战斗宽限窗结束当帧仍需重新起算清怪确认窗")
    leave_at = quiet_start + max(hold, clear_hold) + 0.02
    left = patrol.update(empty, leave_at)
    if not left.arrived or patrol.index != 1:
        raise AssertionError(f"安静确认窗满后应正常推进到下一平台航点: {left} index={patrol.index}")
    return "战斗宽限窗内漏检无怪不跨平台推进；安静确认窗满后正常推进"


def patrol_force_advance_stays_on_platform_with_monsters() -> str:
    """清怪超时但仍有存活怪时，跨平台下一航点应让位给同平台更靠近活怪的航点。"""
    from brain.combat import load_combat_params

    params = _params(
        same_platform_clear_guard=True,
        platform_clear_max_wait_sec=0.5,
    )
    pts = [
        Waypoint(x=1000.0, plat_id=5),
        Waypoint(x=900.0, plat_id=5),
        Waypoint(x=300.0, plat_id=5),
        Waypoint(x=100.0, plat_id=6),
    ]
    world = _world(300.0, y=100.0, plat_id=5)
    world.monsters = [
        {
            "attackable": True,
            "name": "小幽灵",
            "dx": 350.0,
            "dy": 30.0,
            "obs_age": 0.02,
            "misses": 0,
        }
    ]
    patrol = Patrol(pts, params=params)
    patrol._index = 2  # noqa: SLF001
    patrol.set_platform_bounds(lambda pid: (0.0, 1800.0) if int(pid) == 5 else None)
    patrol.set_combat_recent_provider(lambda now: False)
    first = patrol.update(world, 0.0)
    if first.arrived:
        raise AssertionError("清怪等待窗内不应推进")
    forced = patrol.update(world, 0.6)
    if (
        not forced.arrived
        or patrol.index != 1
        or forced.reason != "arrived_same_platform_clear"
    ):
        raise AssertionError(
            f"有存活怪时不应跨平台离开，应切到同平台靠近活怪的航点: {forced} index={patrol.index}"
        )
    combat_params = load_combat_params()
    clear_radius = float(_params()["platform_clear_radius_px"])
    stationary_chase = float(
        combat_params.get("stationary_chase_range_px", combat_params["chase_range_px"])
    )
    if stationary_chase < clear_radius:
        raise AssertionError(
            f"驻点清怪追击距离必须覆盖平台清怪半径: chase={stationary_chase} clear={clear_radius}"
        )
    if float(combat_params["chase_budget_sec"]) < 2.0:
        raise AssertionError(
            f"追击预算过短无法覆盖清怪半径内目标: {combat_params['chase_budget_sec']}"
        )
    return "force_advance 有存活怪时留在同平台靠近怪的航点；驻点追怪射程/预算覆盖清怪半径"


def patrol_landing_platform_transient() -> str:
    """落地瞬间 platform 归属短暂为空时，用拓扑表面 Y 复核热区，避免重复规划同航点。"""
    params = _params()
    patrol = Patrol([Waypoint(x=100.0, plat_id=5)], params=params)
    patrol.set_surface_lookup(lambda plat_id, x: 300.0 if int(plat_id) == 5 else None)
    world = _world(100.0, y=300.0, plat_id=None)
    decision = patrol.update(world, 0.0)
    if decision.reason != "dwell":
        raise AssertionError(f"平台归属短暂为空但高度匹配热区，应直接进入 dwell: {decision}")
    hold = float(params["arrive_hold_sec"])
    arrived = patrol.update(world, hold + 0.02)
    if not arrived.arrived:
        raise AssertionError(f"停留满 arrive_hold_sec 后应正常到达: {arrived}")
    mismatch = _world(100.0, y=900.0, plat_id=None)
    patrol2 = Patrol([Waypoint(x=100.0, plat_id=5)], params=params)
    patrol2.set_surface_lookup(lambda plat_id, x: 300.0 if int(plat_id) == 5 else None)
    if patrol2.update(mismatch, 0.0).reason == "dwell":
        raise AssertionError("高度不匹配时不得误判到达/进入 dwell")
    return "平台归属短暂为空时按表面 Y 复核进入 dwell，不误触发同航点空规划"


def runtime_no_same_waypoint_replan() -> str:
    """到达航点后的下一帧不得对同一 waypoint_index 再规划 1 步 WALK 空路线。"""
    from motion.navigator import Navigator, load_navigator_params

    compiled = _simple_compiled()

    class _TopologyEngine(_FakeEngine):
        def __init__(self, planner: PathPlanner) -> None:
            super().__init__()
            self._topology_source = planner.compiled

        def topology(self, map_id: int | None):
            return self._topology_source

    planner = PathPlanner(compiled)
    engine = _TopologyEngine(planner)
    now = [1.0]
    patrol = Patrol(
        [Waypoint(x=100.0, plat_id=0), Waypoint(x=400.0, plat_id=0)],
        params=_params(),
    )
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=patrol,
        planner_factory=lambda map_id: planner,
        navigator=Navigator(params=load_navigator_params()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: now[0],
    )
    runtime.start()
    # 刚落地瞬间 platform 归属为空，但 wx/wy 已落在航点热区内。
    engine.snapshot = _snapshot(_world(100.0, y=300.0, plat_id=None), map_id=1)
    engine.pulse()
    if runtime.plans != 0 or runtime.navigator.plan is not None:
        raise AssertionError(
            f"已在热区时不应规划同航点 1 步空路线: plans={runtime.plans} plan={runtime.navigator.plan}"
        )
    if patrol.index != 0:
        raise AssertionError(f"dwell 防抖未满不应推进航点，实际 index={patrol.index}")
    now[0] += float(_params()["arrive_hold_sec"]) + 0.02
    engine.pulse()
    if patrol.index != 1:
        raise AssertionError(f"dwell 到期后应推进到下一航点，实际 index={patrol.index}")
    if runtime.plans != 1 or runtime.navigator.plan is None:
        raise AssertionError(
            f"只应为下一航点规划一次，实际 plans={runtime.plans} plan={runtime.navigator.plan}"
        )
    runtime.stop()
    # 无 topology 查询的简化引擎：runtime 通过 planner.project 补回平台归属，
    # 同样先让 Patrol 做热区 dwell 判定，不规划 1 步空 WALK。
    plain_engine = _FakeEngine()
    plain_now = [1.5]
    plain_planner = PathPlanner(compiled)
    plain_runtime = BotRuntime(
        plain_engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: plain_planner,
        navigator=Navigator(params=load_navigator_params()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: plain_now[0],
    )
    plain_runtime.start()
    try:
        plain_engine.snapshot = _snapshot(
            _world(100.0, y=300.0, plat_id=None), map_id=1
        )
        plain_engine.pulse()
        if plain_runtime.plans != 0 or plain_runtime.navigator.plan is not None:
            raise AssertionError(
                f"无 topology 时 runtime 投影补回平台后也应直接 dwell: plans={plain_runtime.plans}"
            )
    finally:
        plain_runtime.stop()
    # 窄热区（radius=10 < WALK 停步容差 14）：规划目标必须略越过中心，
    # 保证 Navigator 首次进入停步容差时角色已落在 Patrol 热区内，不产生 1 步空规划。
    narrow_planner = PathPlanner(compiled)
    narrow_engine = _TopologyEngine(narrow_planner)
    narrow_now = [2.0]
    narrow_runtime = BotRuntime(
        narrow_engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0, radius=10.0)], params=_params()),
        planner_factory=lambda map_id: narrow_planner,
        navigator=Navigator(params=load_navigator_params()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: narrow_now[0],
    )
    narrow_runtime.start()
    try:
        narrow_engine.snapshot = _snapshot(
            _world(0.0, y=300.0, plat_id=0), map_id=1
        )
        narrow_engine.pulse()
        narrow_plan = narrow_runtime.navigator.plan
        if narrow_plan is None or not narrow_plan.steps:
            raise AssertionError("窄热区应向航点规划 WALK 路线")
        stop_x = float(narrow_plan.steps[0].dst_x) - narrow_runtime.navigator.arrive_px
        if abs(stop_x - 100.0) > 10.0 + 1e-6:
            raise AssertionError(
                f"窄热区首次停步点应落在热区内: stop_x={stop_x} dst_x={narrow_plan.steps[0].dst_x}"
            )
    finally:
        narrow_runtime.stop()
    return "平台归属短暂为空直接 dwell；窄热区目标对齐停步容差，无同航点 1 步重复规划"


def runtime_finished_done_no_duplicate_plan() -> str:
    """IDLE/done 后下一帧不得为同一航点再规划 steps=1 WALK；dwell 到期后正常推进。"""
    from motion.navigator import Navigator, load_navigator_params

    compiled = _simple_compiled()
    planner = PathPlanner(compiled)
    engine = _FakeEngine()
    now = [5.0]
    patrol = Patrol(
        [Waypoint(x=100.0, plat_id=0), Waypoint(x=400.0, plat_id=0)],
        params=dict(_params(), arrive_hold_sec=0.05),
    )
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=patrol,
        planner_factory=lambda map_id: planner,
        navigator=Navigator(params=load_navigator_params()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: now[0],
    )
    runtime.start()
    try:
        world = _world(300.0, y=300.0, plat_id=0)
        engine.snapshot = _snapshot(world, map_id=1)
        engine.pulse()
        if runtime.plans != 1 or runtime.navigator.plan is None:
            raise AssertionError(
                f"首次应规划到 waypoint0: plans={runtime.plans} plan={runtime.navigator.plan}"
            )
        first_dst = float(runtime.navigator.plan.steps[0].dst_x)
        if abs(first_dst - 100.0) > 1e-6:
            raise AssertionError(
                f"默认热区(radius14=arrive14)目标应保持航点中心，避免反侧停步超界: dst_x={first_dst}"
            )
        finished = False
        x = 300.0
        for _ in range(100):
            x = max(100.0, x - 20.0)
            world = _world(x, y=300.0, plat_id=0)
            now[0] += 0.04
            engine.snapshot = _snapshot(world, map_id=1)
            engine.pulse()
            if getattr(runtime.navigator.result(), "finished", False):
                finished = True
                break
        if not finished:
            raise AssertionError("模拟 WALK 推进后应到达 IDLE/done")
        plans_at_done = runtime.plans
        # 下一帧：Patrol 应进入 dwell，不得再规划同航点 1 步 WALK。
        now[0] += 0.016
        engine.snapshot = _snapshot(world, map_id=1)
        engine.pulse()
        if runtime.plans != plans_at_done:
            raise AssertionError(
                f"IDLE/done 后不应重复规划同航点: plans {plans_at_done}->{runtime.plans}"
            )
        if patrol.index != 0:
            raise AssertionError(f"dwell 未到期不应提前推进: index={patrol.index}")
        # dwell 到期后正常推进下一航点，只为新航点规划一次。
        now[0] += 0.08
        engine.snapshot = _snapshot(world, map_id=1)
        engine.pulse()
        if patrol.index != 1:
            raise AssertionError(f"dwell 到期应推进到 waypoint1: index={patrol.index}")
        if runtime.plans != plans_at_done + 1:
            raise AssertionError(
                f"只应为下一航点规划一次: plans={runtime.plans} expected={plans_at_done + 1}"
            )
    finally:
        runtime.stop()
    # 兜底短宽限：Navigator 刚 done 时即使坐标因观测滞后略超热区(15px>14px)，
    # 也按已到达进入 dwell，不立即重规划同航点。
    grace_patrol = Patrol([Waypoint(x=100.0, plat_id=0)], params=_params())
    grace_patrol.note_route_finished(1.0, 14.0)
    grace_decision = grace_patrol.update(
        _world(115.0, y=300.0, plat_id=0), 1.1
    )
    if grace_decision.reason != "dwell":
        raise AssertionError(
            f"finished 短宽限内略超热区应进入 dwell 而非 travel: {grace_decision}"
        )
    # Combat 短暂抢占把角色带离一点但仍同平台且未明显远离：更宽的 rejoin 容差仍按到达处理。
    rejoin_patrol = Patrol([Waypoint(x=100.0, plat_id=0)], params=_params())
    rejoin_tol = rejoin_patrol.route_finish_rejoin_px
    rejoin_patrol.note_route_finished(1.0, rejoin_tol)
    near_after_combat = rejoin_patrol.update(
        _world(100.0 + rejoin_tol * 0.5, y=300.0, plat_id=0), 1.1
    )
    if near_after_combat.reason != "dwell":
        raise AssertionError(
            f"Combat 交还后未明显远离航点应进入 dwell 不回拉: {near_after_combat}"
        )
    far_patrol = Patrol([Waypoint(x=100.0, plat_id=0)], params=_params())
    far_patrol.note_route_finished(1.0, rejoin_tol)
    far_after_combat = far_patrol.update(
        _world(100.0 + rejoin_tol * 2.0, y=300.0, plat_id=0), 1.1
    )
    if far_after_combat.reason != "travel":
        raise AssertionError(
            f"明显远离航点后应恢复 travel 允许重新规划: {far_after_combat}"
        )
    return "IDLE/done 后进入 dwell 不再重复规划同航点；finished 短宽限兜底滞后坐标"


def runtime_low_mp_warn_no_crash() -> str:
    """低 MP 节流提醒使用 log_event 字段，不得因 LogBus.warn 不接受 kwargs 触发急停。"""
    from types import SimpleNamespace
    import runtime as runtime_mod

    runtime = BotRuntime(
        _FakeEngine(),
        InputService(_RecorderTransport()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
    )
    runtime._safety = SimpleNamespace(_thresholds={"MP": 15.0})  # noqa: SLF001
    runtime._teleport_params = {  # noqa: SLF001
        "kind": "teleport",
        "enabled": True,
        "key": "m",
        "min_mp_pct": 12.0,
    }
    runtime._low_mp_warn_cfg = {"sustain": 0.0, "interval": 0.0}  # noqa: SLF001
    events = []

    class _StrictLog:
        def log_event(self, level, source, event, **fields):
            events.append((level, source, event, dict(fields)))

        def warn(self, source, message):
            # 旧实现传 kwargs 会在此被复现为 TypeError，避免回归再次触发 runtime 急停。
            return None

    world = SimpleNamespace(
        status_bar=SimpleNamespace(available=True, occluded=False, mp_pct=1.1)
    )
    old_log = runtime_mod._LOG
    runtime_mod._LOG = _StrictLog()
    try:
        runtime._maybe_warn_low_mp(world, 10.0)  # noqa: SLF001
    finally:
        runtime_mod._LOG = old_log
    if not events:
        raise AssertionError("低 MP 持续提醒未输出诊断日志")
    fields = events[0][3]
    if fields.get("mp_pct") != 1.1 or fields.get("threshold_pct") != 15.0:
        raise AssertionError(f"低 MP 提醒字段不完整: {events[0]}")
    return "低 MP 持续提醒走 log_event(mp_pct/threshold_pct/sustained_sec)，不再因 warn kwargs 急停"


def runtime_teleport_align_preempt_guard() -> str:
    """TELEPORT ALIGN：walk_accel 发键/保护窗/近起跳点期间禁止 Combat 抢权。"""
    from motion.navigator import ALIGN, NavResult, Navigator, load_navigator_params

    engine = _FakeEngine()
    nav = Navigator(params=load_navigator_params())
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav,
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: 1.0,
    )
    step = RouteStep(
        action="TELEPORT",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=300.0,
        dst_x=200.0,
        dst_y=150.0,
        takeoff_range=(190.0, 210.0),
        land_x_range=(190.0, 210.0),
        launch_span=0.0,
        rope_id=None,
        is_static=True,
        cost=0.0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
    far = _world(0.0, y=300.0, plat_id=0)
    near = _world(150.0, y=300.0, plat_id=0)
    if not runtime._combat_may_preempt_runup(step, far):  # noqa: SLF001
        raise AssertionError("远离起跳点且无瞬移发键/保护窗时应允许 Combat 抢权")
    if runtime._combat_may_preempt_runup(step, near):  # noqa: SLF001
        raise AssertionError("TELEPORT ALIGN 贴近 src_x/即将进 EXEC 时不得被 Combat 抢权")
    nav._ctx.walk_tp_active = True  # noqa: SLF001
    if runtime._combat_may_preempt_runup(step, far):  # noqa: SLF001
        raise AssertionError("walk_accel 瞬移发键相位进行中不得被 Combat 抢权")
    nav._ctx.walk_tp_active = False  # noqa: SLF001
    nav._teleport_guard_until = nav._now + 0.4  # noqa: SLF001
    if runtime._combat_may_preempt_runup(step, far):  # noqa: SLF001
        raise AssertionError("walk_accel 刚结束的保护窗内不得被 Combat 抢权")
    return "TELEPORT ALIGN 近 src_x / walk_accel 发键或保护窗内禁抢占；远距普通 ALIGN 放行"


def runtime_reanchor_hotspot_lock() -> str:
    """重锚成功后短暂锁住当前平台/航点，同帧/锁内不被 hotspot 覆盖到其它航点。"""
    from motion.navigator import Navigator, load_navigator_params

    hotspot = dict(load_patrol_params()["hotspot"])
    hotspot.update(
        {
            "enabled": True,
            "cluster_radius_px": 100.0,
            "cluster_dy_px": 50.0,
            "cluster_down_dy_px": 50.0,
            "center_offset_px": 30.0,
            "min_targets": 1,
            "count_weight": 1.0,
            "distance_weight": 0.00035,
            "switch_margin": 0.0,
            "max_switch_distance_px": 0.0,
            "skip_cooldown_sec": 5.0,
            "target_names": [],
        }
    )
    params = _params(
        hotspot=hotspot,
        reanchor_max_forward_frac=0.6,
    )
    engine = _FakeEngine()
    planner = PathPlanner(_two_tier_compiled(1))
    patrol = Patrol(
        [
            Waypoint(x=100.0, plat_id=0),
            Waypoint(x=600.0, plat_id=1),
            Waypoint(x=900.0, plat_id=1),
            Waypoint(x=300.0, plat_id=0),
        ],
        params=params,
    )
    now = [1.0]
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=patrol,
        planner_factory=lambda map_id: planner,
        navigator=Navigator(params=load_navigator_params()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: now[0],
    )
    runtime._engine_map_id = 1  # noqa: SLF001
    world = _world(640.0, y=400.0, plat_id=1)
    world.monsters = [
        {
            "cls": 4,
            "name": "mob",
            "score": 0.9,
            "attackable": True,
            "dx": 260.0,
            "dy": 30.0,
            "obs_age": 0.02,
            "misses": 0,
            "track_id": 1,
        }
    ]
    if not runtime._maybe_reanchor_after_drop(world, 1.0, "off_src_platform"):  # noqa: SLF001
        raise AssertionError("掉落到 plat1 应重锚到同平台最近前向航点")
    if patrol.index != 1:
        raise AssertionError(f"重锚应选 index=1，实际 {patrol.index}")
    runtime._start_route(world, packet=None)  # noqa: SLF001
    if patrol.index != 1:
        raise AssertionError(
            f"重锚后同帧不应被 hotspot 覆盖到其它航点，实际 index={patrol.index}"
        )
    if "switch" in str(patrol.last_hotspot_reason or ""):
        raise AssertionError(f"重锚锁定期间不应执行 hotspot switch: {patrol.last_hotspot_reason}")
    # 锁定时间窗过后，热点选择应恢复正常（此时可见怪簇在 index=2 x=900）。
    now[0] = 3.0
    runtime.navigator.set_plan(None)
    runtime._start_route(world, packet=None)  # noqa: SLF001
    if patrol.index != 2:
        raise AssertionError(
            f"重锚热点锁过期后应恢复正常 hotspot 选点 index=2，实际 {patrol.index}"
        )
    return "重锚锁定 1.0s 内 hotspot 不覆盖当前航点；过期后恢复热点选点"


def runtime_grab_lost_knockback_exempt() -> str:
    """Navigator 因 grab_lost 重规划后，下一次大位移不得误触发击退守卫。"""
    from motion.knockback import KnockbackGuard, load_knockback_params
    from motion.navigator import ALIGN, IDLE, REPLAN, NavResult

    class _ReplanNavigator:
        def __init__(self, reason: str = "grab_lost") -> None:
            self.state = IDLE
            self.plan = None
            self._params = {"key_ttl_sec": 0.2, "replan_knockback_grace_sec": 0.5}
            self._last = NavResult(IDLE, (), 0, 0)
            self._replan_once = True
            self._reason = reason

        def reset(self) -> None:
            self.plan = None
            self.state = IDLE

        def reset_transient_state_on_resume(self, now: float) -> None:
            self.reset()

        def update(self, world, dt: float, now=None) -> NavResult:
            if self._replan_once:
                self._replan_once = False
                self.state = REPLAN
                self._last = NavResult(
                    REPLAN, (), 0, 1, replan=True, reason=self._reason
                )
                return self._last
            self.state = ALIGN
            self._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")
            return self._last

        def result(self) -> NavResult:
            return self._last

        def current_step(self):
            return None

        def set_plan(self, plan) -> None:
            self.plan = plan
            if plan is None:
                self._last = NavResult(IDLE, (), 0, 0)

        def launch_in_progress(self) -> bool:
            return False

        def release_keys(self) -> None:
            pass

        def recent_completed_action(self, now=None) -> str:
            return ""

    guard = KnockbackGuard(
        load_knockback_params(
            {
                "enabled": True,
                "vx_spike_px": 300.0,
                "vy_spike_px": 260.0,
                "max_step_px": 80.0,
                "guard_sec": 0.2,
                "stable_vx_px": 80.0,
                "stable_vy_px": 80.0,
                "stable_frames": 1,
                "force_exit_sec": 0.25,
                "ignore_actions": ["JUMP", "ROPE_GRAB"],
            }
        )
    )
    engine = _FakeEngine()
    clock = [1.0]
    nav = _ReplanNavigator()
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav,
        knockback=guard,
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: clock[0],
    )
    runtime.start()
    try:
        engine.snapshot = _snapshot(_world(1000.0, y=300.0, plat_id=0), map_id=1)
        engine.pulse()
        if runtime._knockback_hold:  # noqa: SLF001
            raise AssertionError("抓绳失败重规划当帧不应进入击退守卫")
        if runtime._knockback_exempt_until < 1.0 + 0.5 - 1e-9:  # noqa: SLF001
            raise AssertionError(
                f"grab_lost 重规划后应记录豁免窗: {runtime._knockback_exempt_until}"  # noqa: SLF001
            )
        # 失败掉落大位移：豁免窗内不得触发 knockback。
        engine.snapshot = _snapshot(_world(1500.0, y=300.0, plat_id=0, vx=400.0), map_id=1)
        clock[0] = 1.1
        engine.pulse()
        if runtime._knockback_hold:  # noqa: SLF001
            raise AssertionError("grab_lost 后 0.5s 豁免窗内不得误触发击退守卫")
        # 豁免窗结束后的首帧也不得把豁免期位移翻旧账触发守卫。
        engine.snapshot = _snapshot(_world(1500.0, y=300.0, plat_id=0), map_id=1)
        clock[0] = 1.7
        engine.pulse()
        if runtime._knockback_hold:  # noqa: SLF001
            raise AssertionError("豁免窗结束首帧不应回溯旧位移触发击退")
    finally:
        runtime.stop()
    import runtime as runtime_mod

    for reason in (
        "rope_grab_failed",
        "grab_failed",
        "teleport_failed",
        "teleport_missed",
        "drop_failed",
        "runup_failed",
    ):
        if reason not in runtime_mod._KNOCKBACK_REPLAN_EXEMPT_REASONS:
            raise AssertionError(f"{reason} 应纳入 replan 击退豁免原因")

    # 复现实机 grab_failed 后 0.02s vy=-374.3 不得误触发 knockback_hold。
    engine2 = _FakeEngine()
    clock2 = [2.0]
    nav2 = _ReplanNavigator("grab_failed")
    runtime2 = BotRuntime(
        engine2,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav2,
        knockback=KnockbackGuard(
            load_knockback_params(
                {
                    "enabled": True,
                    "vx_spike_px": 300.0,
                    "vy_spike_px": 260.0,
                    "max_step_px": 80.0,
                    "guard_sec": 0.2,
                    "stable_vx_px": 80.0,
                    "stable_vy_px": 80.0,
                    "stable_frames": 1,
                    "force_exit_sec": 0.25,
                    "ignore_actions": ["JUMP", "ROPE_GRAB"],
                }
            )
        ),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: clock2[0],
    )
    runtime2.start()
    try:
        engine2.snapshot = _snapshot(_world(1000.0, y=300.0, plat_id=0), map_id=1)
        engine2.pulse()
        if runtime2._knockback_replan_grace_sec() < 0.5 - 1e-9:  # noqa: SLF001
            raise AssertionError(
                f"replan 击退豁免配置应解析为 0.5s: {runtime2._knockback_replan_grace_sec()}"  # noqa: SLF001
            )
        if runtime2._knockback_exempt_until < 2.0 + 0.5 - 1e-9:  # noqa: SLF001
            raise AssertionError(
                f"grab_failed 应写入豁免窗: {runtime2._knockback_exempt_until}"  # noqa: SLF001
            )
        engine2.snapshot = _snapshot(
            _world(1000.0, y=300.0, plat_id=0, vx=131.7, vy=-374.3), map_id=1
        )
        clock2[0] = 2.02
        engine2.pulse()
        if runtime2._knockback_hold:  # noqa: SLF001
            raise AssertionError(
                "grab_failed 后 0.02s 上报 vy=-374.3 不得误触发 knockback_hold"
            )
    finally:
        runtime2.stop()

    # 失败重规划后角色仍在空中下落：豁免应跨过 0.5s 基础窗延长，但受最大 cap 约束。
    engine3 = _FakeEngine()
    clock3 = [5.0]
    nav3 = _ReplanNavigator("rope_grab_failed")
    nav3._params["replan_knockback_air_max_sec"] = 2.0  # noqa: SLF001
    runtime3 = BotRuntime(
        engine3,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=_params()),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav3,
        knockback=KnockbackGuard(
            load_knockback_params(
                {
                    "enabled": True,
                    "vx_spike_px": 300.0,
                    "vy_spike_px": 260.0,
                    "max_step_px": 80.0,
                    "guard_sec": 0.2,
                    "stable_vx_px": 80.0,
                    "stable_vy_px": 80.0,
                    "stable_frames": 1,
                    "force_exit_sec": 0.25,
                    "ignore_actions": ["JUMP", "ROPE_GRAB"],
                }
            )
        ),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: clock3[0],
    )
    runtime3.start()
    try:
        engine3.snapshot = _snapshot(_world(1000.0, y=300.0, plat_id=0), map_id=1)
        engine3.pulse()
        cap = float(runtime3._knockback_exempt_cap_until)  # noqa: SLF001
        if cap < 5.0 + 2.0 - 1e-6:
            raise AssertionError(f"失败重规划应写入未落地豁免 cap: {cap}")
        extended = False
        hold_at = None
        t = 5.02
        fall_y = 300.0
        while t <= 7.20 + 1e-9:
            clock3[0] = round(t, 3)
            fall_y += 40.0  # 持续下落（每帧位移超过 y 量化噪声，满足击退位移佐证）
            engine3.snapshot = _snapshot(
                _world(1000.0, y=fall_y, plat_id=0, vx=0.0, vy=350.0), map_id=1
            )
            engine3.pulse()
            if runtime3._knockback_hold:  # noqa: SLF001
                hold_at = clock3[0]
                break
            exempt_until = float(runtime3._knockback_exempt_until)  # noqa: SLF001
            if exempt_until > 5.5 + 1e-6:
                extended = True
            if exempt_until > cap + 1e-6:
                raise AssertionError(
                    f"未落地豁免不得超过最大兜底 cap: until={exempt_until} cap={cap}"
                )
            t += 0.02
        if not extended:
            raise AssertionError("未落地期间豁免应超过 0.5s 基础窗并顺延")
        if hold_at is None:
            raise AssertionError("未落地豁免达到最大 cap 后必须失效，不能无限豁免")
        if not (7.0 - 1e-6 <= hold_at <= 7.10 + 1e-6):
            raise AssertionError(f"最大 cap 到期后应立即恢复击退检测，实际 hold_at={hold_at}")
    finally:
        runtime3.stop()
    return (
        "grab_lost/grab_failed/rope_grab_failed/teleport_failed 等重规划后 0.5s 豁免；"
        "grab_failed 后 0.02s vy=-374.3 不误触发；未落地期间豁免顺延至 cap=2.0s 后失效"
    )


def runtime_step_preempt_starvation() -> str:
    """关键寻路步骤被 Combat 持续抢占超时后强制放行 Navigator；对齐期禁止位移。"""
    from motion.navigator import ALIGN, NavResult, Navigator, load_navigator_params

    class _FakeCombat:
        stand_max_vy_px = 40.0
        last_reason = "cast:test"
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.nav_rooted = False
            self.traveling = False

        def has_ready_attack(self, world, now: float) -> bool:
            return True

        def can_attack(self, world) -> bool:
            return True

        def active_action_lock(self, now: float) -> bool:
            return False

        def in_teleport_guard(self, now: float) -> bool:
            return False

        def set_nav_rooted(self, active: bool) -> None:
            self.nav_rooted = bool(active)

        def set_traveling(self, active: bool) -> None:
            self.traveling = bool(active)

        def set_potion_hold(self, active: bool) -> None:
            pass

        def release_control(self) -> None:
            pass

    class _PriorityBrain:
        owner = "Patrol"
        handover_resets_nav = True
        buff = None

        def __init__(self) -> None:
            self.combat = _FakeCombat()
            self.last_nav_busy: bool | None = None
            self.calls = 0

        def update(
            self,
            world,
            now: float,
            dt: float = 0.0,
            *,
            nav_state: str = "",
            nav_busy: bool = False,
        ):
            self.calls += 1
            self.last_nav_busy = bool(nav_busy)
            if nav_busy:
                previous = self.owner
                self.owner = "Patrol"
                return BrainDecision(
                    owner="Patrol",
                    request=None,
                    reason="patrol",
                    handover_from="Combat" if previous == "Combat" else None,
                )
            self.owner = "Combat"
            combat_decision = CombatDecision(
                True, KeyRequest((), COMBAT, 0.2), "cast:test"
            )
            return BrainDecision(
                owner="Combat",
                request=combat_decision.request,
                reason="combat:cast:test",
                combat=combat_decision,
            )

        def reset(self) -> None:
            self.owner = "Patrol"

    class _CountingNavigator(Navigator):
        def __init__(self, params: dict) -> None:
            super().__init__(params=params)
            self.updates = 0

        def update(self, world, dt: float, now: float | None = None):
            self.updates += 1
            return super().update(world, dt, now=now)

    for action, reason, static in (
        ("ROPE_GRAB", "align_walk", False),
        ("DOWN_JUMP", "down_align_walk", True),
    ):
        engine = _FakeEngine()
        brain = _PriorityBrain()
        nav = _CountingNavigator(load_navigator_params())
        now = [1.0]
        patrol = Patrol(
            [Waypoint(x=900.0, plat_id=0)],
            params=dict(_params(), route_preempt_max_sec=0.2),
        )
        runtime = BotRuntime(
            engine,
            InputService(_RecorderTransport()),
            patrol=patrol,
            planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
            navigator=nav,
            brain=brain,
            enable_safety=False,
            enable_event=False,
            enable_buff=False,
            enable_watchdog=False,
            enable_override=False,
            enable_hotkey=False,
            clock=lambda: now[0],
        )
        step = RouteStep(
            action=action,
            src_plat_id=0,
            dst_plat_id=1,
            src_x=200.0,
            src_y=300.0,
            dst_x=260.0,
            dst_y=100.0,
            takeoff_range=(195.0, 205.0),
            land_x_range=(255.0, 265.0),
            launch_span=0.0,
            rope_id=1 if action == "ROPE_GRAB" else None,
            is_static=static,
            cost=0.0,
        )
        nav.set_plan(RoutePlan(steps=[step]))
        nav._last = NavResult(ALIGN, (), 0, 1, reason=reason)  # noqa: SLF001
        runtime._engine_map_id = 1  # noqa: SLF001
        runtime.start()
        world = _world(20.0, y=300.0, plat_id=0)
        engine.snapshot = _snapshot(world, map_id=1)
        try:
            for index in range(5):
                now[0] = 1.0 + index * 0.05
                engine.pulse()
                if nav.updates != 0:
                    raise AssertionError(
                        f"{action}: 抢占累计未超限前不应放行 Navigator，updates={nav.updates}"
                    )
                if brain.combat.nav_rooted is not True:
                    raise AssertionError(
                        f"{action}: 对齐地面阶段应 rooted 禁止走位拉离起跳窗"
                    )
            now[0] = 1.25
            engine.pulse()
            if nav.updates < 1:
                raise AssertionError(f"{action}: 抢占超限后应强制放行 Navigator")
            if brain.last_nav_busy is not True:
                raise AssertionError(f"{action}: 超限后应传 nav_busy=True 禁止 Combat 抢占")
            if runtime.navigator.plan is None:
                raise AssertionError(f"{action}: 强制放行应保留当前路线，不整条重置")
            if runtime._step_preempt_elapsed < 0.2 - 1e-9:  # noqa: SLF001
                raise AssertionError(
                    f"{action}: 累计抢占时长统计不足: {runtime._step_preempt_elapsed}"  # noqa: SLF001
                )
            if action == "DOWN_JUMP":
                guard_until = float(runtime._down_align_guard_until)  # noqa: SLF001
                guard_sec = runtime._route_preempt_guard_sec()  # noqa: SLF001
                if guard_until < now[0] + guard_sec - 1e-6:
                    raise AssertionError(
                        f"DOWN_JUMP 抢占超时后应开启禁抢防抖窗: until={guard_until} now={now[0]}"
                    )
                # 新一次 DOWN_JUMP ALIGN 尝试在防抖窗内仍不得被 Combat 抢权。
                nav.set_plan(RoutePlan(steps=[step]))
                nav._last = NavResult(ALIGN, (), 0, 1, reason="down_align_walk")  # noqa: SLF001
                runtime._step_preempt_key = None  # noqa: SLF001
                runtime._step_preempt_elapsed = 0.0  # noqa: SLF001
                updates_before = nav.updates
                now[0] = 1.30
                engine.pulse()
                if brain.last_nav_busy is not True or nav.updates <= updates_before:
                    raise AssertionError(
                        "DOWN_JUMP 防抖窗内应保持 nav_busy=True 禁止 Combat 再次抢占"
                    )
                if runtime._combat_preempt_locked(  # noqa: SLF001
                    step, "down_align_walk", "ALIGN", guard_until + 0.01
                ):
                    raise AssertionError("DOWN_JUMP 防抖窗过期后应恢复正常抢权判定")
        finally:
            runtime.stop()
    return "ROPE_GRAB/DOWN_JUMP 被抢占累计超 0.2s 后强制 nav_busy=True 放行；DOWN_JUMP 对齐超时后禁抢防抖窗生效；对齐期 rooted 禁止拉位"


def runtime_route_combat_suspend() -> str:
    """跨平台离台路线遇到连续战斗承诺：清空抢占计时并暂停 Navigator，承诺结束再恢复。"""
    from motion.navigator import EXEC, NavResult, Navigator, load_navigator_params

    class _EngagedCombat:
        stand_max_vy_px = 40.0
        last_reason = "cast:test"
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.engaged = True
            self.nav_rooted = False
            self.traveling = False

        def engagement_active(self, now: float) -> bool:
            return bool(self.engaged)

        def recently_engaged(self, now: float) -> bool:
            return bool(self.engaged)

        def active_action_lock(self, now: float) -> bool:
            return False

        def in_teleport_guard(self, now: float) -> bool:
            return False

        def has_ready_attack(self, world, now: float) -> bool:
            return False

        def can_attack(self, world) -> bool:
            return True

        def set_nav_rooted(self, active: bool) -> None:
            self.nav_rooted = bool(active)

        def set_traveling(self, active: bool) -> None:
            self.traveling = bool(active)

        def set_potion_hold(self, active: bool) -> None:
            pass

        def release_control(self) -> None:
            pass

    class _SuspendBrain:
        owner = "Patrol"
        handover_resets_nav = True
        buff = None

        def __init__(self) -> None:
            self.combat = _EngagedCombat()

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            return BrainDecision(owner="Patrol", request=None, reason="patrol")

        def reset(self) -> None:
            self.owner = "Patrol"

    class _CountingNavigator(Navigator):
        def __init__(self, params: dict) -> None:
            super().__init__(params=params)
            self.updates = 0

        def update(self, world, dt: float, now: float | None = None):
            self.updates += 1
            return super().update(world, dt, now=now)

    engine = _FakeEngine()
    brain = _SuspendBrain()
    nav = _CountingNavigator(load_navigator_params())
    clock = [1.0]
    patrol = Patrol(
        [Waypoint(x=900.0, plat_id=1)],
        params=dict(_params(), route_preempt_max_sec=0.2),
    )
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav,
        brain=brain,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: clock[0],
    )
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=300.0,
        dst_x=260.0,
        dst_y=100.0,
        takeoff_range=(195.0, 205.0),
        land_x_range=(255.0, 265.0),
        launch_span=0.0,
        rope_id=1,
        is_static=False,
        cost=0.0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    nav._last = NavResult(EXEC, (), 0, 1, reason="grab_runup")  # noqa: SLF001
    runtime._engine_map_id = 1  # noqa: SLF001
    runtime.start()
    try:
        world = _world(20.0, y=300.0, plat_id=0)
        engine.snapshot = _snapshot(world, map_id=1)
        engine.pulse()  # 首帧建立步骤抢占计数键
        runtime._step_preempt_total = 0.25  # noqa: SLF001 - 已超过 limit=0.2
        clock[0] += 0.05
        engine.pulse()
        if nav.updates != 0:
            raise AssertionError("连续战斗承诺期间不得放行跨平台离台路线")
        if runtime._step_preempt_total != 0.0:  # noqa: SLF001
            raise AssertionError(
                f"战斗承诺期间应清空抢占累计而非触发硬超时: {runtime._step_preempt_total}"  # noqa: SLF001
            )
        if runtime._log_state.get("route_preempt_starved"):  # noqa: SLF001
            raise AssertionError("战斗承诺期间不得记录 route_preempt_starved 硬超时")
        if runtime.navigator.plan is None:
            raise AssertionError("挂起期间应保留跨平台路线，不得整条清空")
        brain.combat.engaged = False
        clock[0] += 0.05
        engine.pulse()
        if nav.updates < 1:
            raise AssertionError("战斗承诺结束后应恢复 Navigator 推进离台路线")
    finally:
        runtime.stop()
    return "跨平台路线遇战斗承诺时暂停 Navigator、清零抢占计时；承诺结束恢复推进"


def runtime_preempt_tightening() -> str:
    """收紧起跳/抓绳/下跳抢权：只放行长距离 align_walk/down_align_walk，微调与发射瞬态禁抢权。"""
    from types import SimpleNamespace

    from motion.navigator import ALIGN, CRESTING, EXEC, NavResult, Navigator, load_navigator_params
    from runtime import _nav_busy_for

    nav = Navigator(params=load_navigator_params())
    runtime_stub = SimpleNamespace(_navigator=nav)

    def make_step(action: str, *, is_static: bool = False) -> RouteStep:
        return RouteStep(
            action=action,
            src_plat_id=0,
            dst_plat_id=1,
            src_x=200.0,
            src_y=100.0,
            dst_x=260.0,
            dst_y=100.0,
            takeoff_range=(190.0, 210.0),
            land_x_range=(240.0, 280.0),
            launch_span=0.0,
            rope_id=1 if action in ("ROPE_GRAB", "CLIMB") else None,
            is_static=is_static,
            cost=0.0,
        )

    def set_nav(step, state: str, reason: str, *, jumped: bool = False) -> None:
        nav.set_plan(RoutePlan(steps=[step]))
        if nav._ctx is not None:
            nav._ctx.jumped = bool(jumped)
            nav._enter(nav._ctx, state)
        nav._last = NavResult(state, (), 0, 1, reason=reason)

    far = _world(20.0, y=100.0, plat_id=0)   # 距 src_x 180px > align_preempt_gap_px
    near = _world(150.0, y=100.0, plat_id=0)  # 距 src_x 50px < 门限

    rope = make_step("ROPE_GRAB")
    cases = (
        (ALIGN, "align_walk", far, False, True),
        (ALIGN, "align_walk", near, False, False),
        (ALIGN, "align_tap", far, False, False),
        (ALIGN, "align_coast", far, False, False),
        (ALIGN, "align_brake", far, False, False),
        (ALIGN, "runup_align", far, False, False),
        (EXEC, "runup_start", far, False, False),
        (EXEC, "grab_runup", far, False, True),
        (EXEC, "grab_runup", near, False, False),
        (EXEC, "grab_jump", far, True, False),
        (CRESTING, "grab_air", far, True, False),
    )
    for state, reason, world, jumped, expected in cases:
        set_nav(rope, state, reason, jumped=jumped)
        got = BotRuntime._combat_may_preempt_runup(runtime_stub, rope, world)
        if got != expected:
            raise AssertionError(
                f"ROPE_GRAB 抢权判定错误 state={state} reason={reason} "
                f"x={world.wx}: 期望 {expected} 实际 {got}"
            )
    # 角色腾空/竖直速度过大（未站稳）时即使长距离 align_walk 也禁止抢权。
    set_nav(rope, ALIGN, "align_walk")
    air_world = _world(20.0, y=100.0, plat_id=0)
    air_world = replace(air_world, vy=120.0)
    if BotRuntime._combat_may_preempt_runup(runtime_stub, rope, air_world):
        raise AssertionError("角色未站稳（vy 超阈值）时长距离 align_walk 也不得抢权")

    down = make_step("DOWN_JUMP", is_static=True)
    down_cases = (
        (ALIGN, "down_align_walk", far, False, True),
        (ALIGN, "down_align_walk", near, False, False),
        (ALIGN, "align_tap", far, False, False),
        (ALIGN, "down_align_brake", far, False, False),
        (EXEC, "down_hold", far, False, False),
        (EXEC, "down_jump", far, True, False),
    )
    for state, reason, world, jumped, expected in down_cases:
        set_nav(down, state, reason, jumped=jumped)
        got = BotRuntime._combat_may_preempt_runup(runtime_stub, down, world)
        if got != expected:
            raise AssertionError(
                f"DOWN_JUMP 抢权判定错误 state={state} reason={reason}: 期望 {expected} 实际 {got}"
            )

    jump = make_step("JUMP", is_static=False)
    if not _nav_busy_for("JUMP", "ALIGN"):
        raise AssertionError("JUMP ALIGN 应纳入默认保护，由距离门限决定是否放行抢权")
    set_nav(jump, ALIGN, "align_walk")
    if not BotRuntime._combat_may_preempt_runup(runtime_stub, jump, far):
        raise AssertionError("JUMP 长距离 align_walk 应允许抢权")
    set_nav(jump, ALIGN, "align_tap")
    if BotRuntime._combat_may_preempt_runup(runtime_stub, jump, far):
        raise AssertionError("JUMP 贴窗 align_tap 微调阶段不得抢权")
    return "ROPE_GRAB/DOWN_JUMP/JUMP 长距离对齐与远距 grab_runup 可抢权；贴窗/runup_start/down_hold/tap/brake/runup_align 禁抢权"


def runtime_monster_first_priority() -> str:
    """打怪优先于寻路：站稳且范围内有可出招怪时，抓绳/爬升助跑地面阶段也让位 Combat；
    已发射/空中/无平台时仍禁止抢权。"""
    from contracts import RoutePlan
    from motion.navigator import ALIGN, EXEC, NavResult, Navigator, load_navigator_params

    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol(
        [Waypoint(x=200.0, plat_id=0), Waypoint(x=400.0, plat_id=1)],
        params=_params(),
    )
    nav = Navigator(params=load_navigator_params())
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled(1)),
        navigator=nav,
        enable_hotkey=False,
    )
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=300.0,
        dst_x=200.0,
        dst_y=100.0,
        takeoff_range=(195.0, 205.0),
        land_x_range=(195.0, 205.0),
        launch_span=0.0,
        rope_id=1,
        is_static=False,
        cost=0.0,
    )
    world = _world(20.0, y=300.0, plat_id=0)
    world.monsters = [
        {
            "cls": 4,
            "name": "小幽灵",
            "score": 0.9,
            "bbox": (0.0, 0.0, 10.0, 10.0),
            "cx": 0.0,
            "cy": 0.0,
            "dx": -60.0,
            "dy": 30.0,
            "attackable": True,
            "obs_age": 0.01,
            "misses": 0,
            "track_id": 1,
        },
        {
            "cls": 4,
            "name": "小幽灵",
            "score": 0.9,
            "bbox": (0.0, 0.0, 10.0, 10.0),
            "cx": 0.0,
            "cy": 0.0,
            "dx": 60.0,
            "dy": 30.0,
            "attackable": True,
            "obs_age": 0.01,
            "misses": 0,
            "track_id": 2,
        },
    ]
    # 普通 WALK 与 ROPE_GRAB 远距 align_walk 仍保持打怪优先。
    walk_step = RouteStep(
        action="WALK",
        src_plat_id=0,
        dst_plat_id=0,
        src_x=20.0,
        src_y=300.0,
        dst_x=500.0,
        dst_y=300.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=0.0,
        rope_id=None,
        is_static=True,
        cost=480.0,
    )
    nav.set_plan(RoutePlan(steps=[walk_step]))
    nav._last = NavResult(EXEC, (), 0, 1, reason="walk")  # noqa: SLF001
    if not runtime._monster_first_preempt_allowed(world, 1.0):  # noqa: SLF001
        raise AssertionError("普通 WALK 地面阶段 + 范围内有怪仍应允许打怪优先")
    nav.set_plan(RoutePlan(steps=[step]))
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
    if not runtime._monster_first_preempt_allowed(world, 1.0):  # noqa: SLF001
        raise AssertionError("抓绳远距 align_walk 地面阶段 + 范围内有怪仍应允许打怪优先")
    # ROPE_GRAB 进入起跑/对准发射瞬态后禁止 Combat 抢权（含 monster_priority 与间隙门禁）。
    for critical_state, critical_reason in (
        (EXEC, "runup_start"),
        (ALIGN, "runup_align"),
    ):
        nav._last = NavResult(critical_state, (), 0, 1, reason=critical_reason)  # noqa: SLF001
        if runtime._monster_first_preempt_allowed(world, 1.0):  # noqa: SLF001
            raise AssertionError(f"ROPE_GRAB {critical_reason} 禁止打怪优先抢权")
        if runtime._combat_may_preempt_runup(step, world):  # noqa: SLF001
            raise AssertionError(f"ROPE_GRAB {critical_reason} 禁止 Combat 抢权")
        if not runtime._combat_preempt_locked(step, critical_reason, critical_state, 1.0):  # noqa: SLF001
            raise AssertionError(f"ROPE_GRAB {critical_reason} 应命中抢权门禁锁")
    # grab_runup 是横穿平台去抓绳点的长距离赶路：远处允许清怪，贴窗仍禁抢。
    nav._last = NavResult(EXEC, (), 0, 1, reason="grab_runup")  # noqa: SLF001
    if not runtime._monster_first_preempt_allowed(world, 1.0):  # noqa: SLF001
        raise AssertionError("ROPE_GRAB 远距 grab_runup 赶路应允许打怪优先")
    if not runtime._combat_may_preempt_runup(step, world):  # noqa: SLF001
        raise AssertionError("ROPE_GRAB 远距 grab_runup 赶路应允许 Combat 抢权")
    near_world = _world(150.0, y=300.0, plat_id=0)
    near_world.monsters = list(world.monsters)
    if runtime._combat_may_preempt_runup(step, near_world):  # noqa: SLF001
        raise AssertionError("ROPE_GRAB 近距 grab_runup 不得抢权")
    if runtime._combat_preempt_locked(walk_step, "walk", EXEC, 1.0):  # noqa: SLF001
        raise AssertionError("普通 WALK 不应被 ROPE_GRAB 助跑门禁误锁")
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
    if nav._ctx is not None:
        nav._ctx.jumped = True  # noqa: SLF001
    if runtime._monster_first_preempt_allowed(world, 1.0):  # noqa: SLF001
        raise AssertionError("已发射抓绳瞬态不得被 Combat 抢权打断")
    if nav._ctx is not None:
        nav._ctx.jumped = False  # noqa: SLF001
    nav._last = NavResult(ALIGN, (), 0, 1, reason="grab_jump")  # noqa: SLF001
    if runtime._monster_first_preempt_allowed(world, 1.0):  # noqa: SLF001
        raise AssertionError("空中抓绳动作原因期间不得抢权")
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
    air = _world(20.0, y=300.0, plat_id=None)
    air.monsters = list(world.monsters)
    if runtime._monster_first_preempt_allowed(air, 1.0):  # noqa: SLF001
        raise AssertionError("无平台/空中不得抢权打怪")
    return "普通 WALK/抓绳远距 align_walk 与远距 grab_runup 允许打怪优先；近距 grab_runup 与 runup_start/runup_align 禁抢权；发射/空中禁抢权"


def runtime_platform_hold_gate() -> str:
    """离台等待门禁：仅 EXEC 发射前 + 刚真实出招 + 附近有闪白/存活怪才 hold；赶路瞬移不触发。"""
    from types import SimpleNamespace

    from motion.navigator import ALIGN, EXEC, SETTLE, NavResult, Navigator, load_navigator_params

    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol(
        [Waypoint(x=200.0, plat_id=0), Waypoint(x=300.0, plat_id=1)],
        params=_params(),
    )
    nav = Navigator(params=load_navigator_params())
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled(1)),
        navigator=nav,
        enable_hotkey=False,
    )
    combat = getattr(getattr(runtime, "_brain", None), "combat", None)
    if combat is None:
        raise AssertionError("测试夹具应加载 Combat")
    quiet = float(getattr(combat, "_p", {}).get("departure_quiet_sec", 0.6))
    walk_leave = SimpleNamespace(action="WALK", dst_plat_id=1, src_plat_id=0)
    walk_same = SimpleNamespace(action="WALK", dst_plat_id=0, src_plat_id=0)
    rope = SimpleNamespace(action="ROPE_GRAB", dst_plat_id=1, src_plat_id=0)

    nav.set_plan(RoutePlan(steps=[RouteStep(action="WALK", src_plat_id=0, dst_plat_id=1, src_x=300.0, src_y=100.0, dst_x=700.0, dst_y=100.0)]))
    nav._last = NavResult(EXEC, (), 0, 1, reason="walk")
    world = _world(300.0, y=100.0, plat_id=0)
    world.monsters = [
        {
            "dx": 10.0,
            "dy": 30.0,
            "attackable": False,
            "gate_reason": "extrapolated",
            "obs_age": 0.2,
            "misses": 2,
        }
    ]
    combat._last_attack_at = 10.0  # noqa: SLF001
    combat._last_teleport_at = float("-inf")  # noqa: SLF001
    if not runtime._combat_platform_hold_active(world, 10.1, step=walk_leave):
        raise AssertionError("EXEC 即将离台 + 刚真实出招 + 附近闪白怪应短暂等待")
    if not runtime._combat_platform_hold_active(world, 10.1, step=rope):
        raise AssertionError("EXEC 即将抓绳离台 + 附近存活怪应短暂等待")

    # 附近无怪：ALIGN/SETTLE/EXEC 一律不得空等 combat_hold_wait。
    empty = replace(world, monsters=[])
    for state in (ALIGN, SETTLE, EXEC):
        nav._last = NavResult(state, (), 0, 1, reason="walk")
        if runtime._combat_platform_hold_active(empty, 10.1, step=walk_leave):
            raise AssertionError(f"无怪时 {state} 阶段不得 hold")
    # EXEC 有怪但 ALIGN/SETTLE/同平台 WALK 仍不得等待。
    for state in (ALIGN, SETTLE):
        nav._last = NavResult(state, (), 0, 1, reason="walk")
        if runtime._combat_platform_hold_active(world, 10.1, step=walk_leave):
            raise AssertionError(f"{state} 阶段不是即将离台，不得提交 combat_hold_wait")
    nav._last = NavResult(EXEC, (), 0, 1, reason="walk")
    if runtime._combat_platform_hold_active(world, 10.1, step=walk_same):
        raise AssertionError("同平台 WALK 不算离台，不得 hold")
    # 过期漏检怪不算存活：不得 hold。
    stale = replace(
        world,
        monsters=[{"dx": 10.0, "dy": 30.0, "attackable": False, "obs_age": 5.0, "misses": 99}],
    )
    if runtime._combat_platform_hold_active(stale, 10.1, step=walk_leave):
        raise AssertionError("过期漏检怪不应阻塞离台")
    # 仅赶路瞬移（_last_teleport_at）不得触发离台冻结：departure_quiet_sec 只认真实出招。
    combat._last_attack_at = float("-inf")  # noqa: SLF001
    combat._last_teleport_at = 20.0  # noqa: SLF001
    if runtime._combat_platform_hold_active(world, 20.1, step=walk_leave):
        raise AssertionError("赶路瞬移不得触发 combat_hold_wait")
    # 真实出招保护窗到期后不再 hold。
    combat._last_attack_at = 30.0  # noqa: SLF001
    combat._last_teleport_at = float("-inf")  # noqa: SLF001
    if runtime._combat_platform_hold_active(world, 30.0 + quiet + 0.05, step=walk_leave):
        raise AssertionError("departure_quiet_sec 到期后不得继续 hold")
    return "离台等待仅限 EXEC 发射前+真实出招+附近存活/闪白怪；无怪/ALIGN/SETTLE/同平台/赶路瞬移/过期均不 hold"


def runtime_walk_teleport_suppression() -> str:
    """刚出招+附近有存活/闪白怪时，同平台 WALK 禁止瞬移逃离怪堆；空平台仍正常瞬移。"""
    engine = _FakeEngine()
    service = InputService(_RecorderTransport())
    patrol = Patrol(
        [Waypoint(x=600.0, plat_id=0), Waypoint(x=600.0, plat_id=1)],
        params=_params(),
    )
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled(1)),
        enable_hotkey=False,
        enable_buff=False,
        enable_safety=False,
        enable_event=False,
        enable_watchdog=False,
        enable_override=False,
    )
    combat = getattr(getattr(runtime, "_brain", None), "combat", None)
    if combat is None:
        raise AssertionError("测试夹具应加载 Combat")
    # 技能目标过滤诊断：任意启用技能未配置 target_names 时应能列出并告警。
    unrestricted = getattr(combat, "unrestricted_skill_names", lambda: ())()
    runtime._warn_unrestricted_skill_targets()  # noqa: SLF001
    if unrestricted:
        logged_text = str(runtime._log_state.get("skill_target_unrestricted", ""))  # noqa: SLF001
        if not any(str(name) in logged_text for name in unrestricted):
            raise AssertionError(f"未配置 target_names 时应在日志状态中留下诊断告警: {unrestricted}")
    else:
        if runtime._log_state.get("skill_target_unrestricted"):  # noqa: SLF001
            raise AssertionError("全部技能已配置 target_names 时不应留下告警")

    nav = runtime._navigator  # noqa: SLF001
    cfg = getattr(nav, "_teleport", {})
    if not cfg.get("enabled"):
        raise AssertionError(f"真实角色配置应启用瞬移: {cfg}")
    step = RouteStep(
        action="WALK",
        src_plat_id=0,
        dst_plat_id=0,
        src_x=100.0,
        src_y=300.0,
        dst_x=600.0,
        dst_y=300.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=500.0,
        rope_id=None,
        is_static=True,
        cost=500.0,
    )
    cross_step = replace(step, dst_plat_id=1)
    nav.set_platform_bounds(lambda pid: (0.0, 800.0) if pid == 0 else None)
    # 测试夹具无地图拓扑：落点安全检查恒放行，验证 WALK 瞬移开关本身。
    nav.set_teleport_landing_check(lambda plat_id, land_x: True)
    world = _world(100.0, 300.0, plat_id=0)
    world.monsters = [
        {
            "dx": 10.0,
            "dy": 30.0,
            "attackable": False,
            "gate_reason": "extrapolated",
            "obs_age": 0.2,
            "misses": 2,
        }
    ]
    quiet = float(getattr(combat, "_p", {}).get("departure_quiet_sec", 0.6))
    combat._last_attack_at = 10.0  # noqa: SLF001
    combat._last_cast_lock_sec = 0.6  # noqa: SLF001
    combat._last_target_seen_at = 10.0  # noqa: SLF001
    if not runtime._walk_teleport_suppression_active(world, 10.2, step):  # noqa: SLF001
        raise AssertionError("同平台 WALK + 刚出招 + 附近闪白怪应短暂抑制瞬移")
    # 无近期真实存活/闪白线索：不得因 post_lock 把基础 quiet 窗继续延长。
    no_clue_at = 10.0 + quiet + 0.02
    if combat.recently_engaged(no_clue_at):
        raise AssertionError("无近期目标线索时 recently_engaged 应按基础窗及时过期")
    if runtime._walk_teleport_suppression_active(world, no_clue_at, step):  # noqa: SLF001
        raise AssertionError("无近期目标线索时不得用 post_lock 过度延长 WALK 瞬移抑制")
    # 有近期闪白线索时保留单份锁后缓冲到 cast_lock+post_lock，且不得再叠加第二份尾缓冲。
    post_lock = float(getattr(combat, "_hold_post_lock_sec", 0.0))
    extended_sec = max(quiet, 0.6 + post_lock)
    combat._last_target_seen_at = 10.7  # noqa: SLF001
    if not runtime._walk_teleport_suppression_active(world, 10.84, step):  # noqa: SLF001
        raise AssertionError("有近期闪白线索时单份锁后缓冲窗口内仍应抑制同平台瞬移")
    combat._last_target_seen_at = 10.8  # noqa: SLF001
    near_expiry = 10.0 + extended_sec - 0.02
    if not runtime._walk_teleport_suppression_active(world, near_expiry, step):  # noqa: SLF001
        raise AssertionError("有近期闪白线索时在单份锁后缓冲窗口内应抑制同平台瞬移")
    expiry = 10.0 + extended_sec + 0.01
    if combat.recently_engaged(expiry):
        raise AssertionError(f"recently_engaged 应在 {extended_sec:g}s 后过期")
    if runtime._walk_teleport_suppression_active(world, expiry, step):  # noqa: SLF001
        raise AssertionError("瞬移抑制不得在 recently_engaged 外再叠加第二份尾缓冲")
    if runtime._walk_teleport_suppression_active(world, 10.2, cross_step):  # noqa: SLF001
        raise AssertionError("跨平台 WALK 不属于同平台瞬移抑制范围")
    nav.set_plan(RoutePlan(steps=[step]))
    runtime._update_walk_teleport_suppression(world, 10.2, step)  # noqa: SLF001
    if not nav.walk_teleport_suppressed:
        raise AssertionError("应把抑制标志注入 Navigator")
    suppressed = nav.update(world, 1.0 / 60.0)
    if "teleport" in suppressed.reason or suppressed.reason == "teleport_pre_hold":
        raise AssertionError(f"刚出招后同平台 WALK 不得立即瞬移离开: {suppressed}")
    if suppressed.reason != "walk":
        raise AssertionError(f"抑制瞬移后应继续普通步行: {suppressed}")

    # 空平台无附近存活怪：不抑制，正常瞬移推进。
    empty = replace(world, monsters=[])
    if runtime._walk_teleport_suppression_active(empty, 10.2, step):  # noqa: SLF001
        raise AssertionError("空平台无怪时不得抑制 WALK 瞬移")
    nav.set_plan(RoutePlan(steps=[step]))
    runtime._update_walk_teleport_suppression(empty, 10.2, step)  # noqa: SLF001
    if nav.walk_teleport_suppressed:
        raise AssertionError("空平台应解除瞬移抑制")
    moved = nav.update(empty, 1.0 / 60.0)
    if not ("teleport" in moved.reason or moved.reason == "teleport_pre_hold"):
        raise AssertionError(f"空平台应正常发起同平台瞬移: {moved}")
    # TELEPORT 步骤远距 align_walk 同样让出冷却给 Combat：最近出招+附近有怪时抑制
    # Nav 水平瞬移加速，避免 Nav 先耗冷却后 Combat 立刻 tp_skip=cooldown 空等。
    from motion.navigator import ALIGN, NavResult

    tp_align_step = replace(
        step,
        action="TELEPORT",
        dst_plat_id=1,
        src_x=200.0,
        dst_x=200.0,
        takeoff_range=(190.0, 210.0),
        land_x_range=(190.0, 210.0),
    )
    nav.set_plan(RoutePlan(steps=[tp_align_step]))
    if nav._ctx is not None:  # noqa: SLF001
        nav._enter(nav._ctx, ALIGN)  # noqa: SLF001
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
    if not runtime._walk_teleport_suppression_active(world, 10.2, tp_align_step):  # noqa: SLF001
        raise AssertionError("TELEPORT ALIGN align_walk + 刚出招 + 附近有怪应抑制 Nav 瞬移")
    if runtime._walk_teleport_suppression_active(empty, 10.2, tp_align_step):  # noqa: SLF001
        raise AssertionError("TELEPORT ALIGN 空平台无怪时不应抑制瞬移")
    nav._last = NavResult(ALIGN, (), 0, 1, reason="align_brake")  # noqa: SLF001
    if runtime._walk_teleport_suppression_active(world, 10.2, tp_align_step):  # noqa: SLF001
        raise AssertionError("TELEPORT ALIGN 非 align_walk 微调阶段不属于冷却收敛范围")
    return "刚出招+附近存活/闪白怪抑制同平台 WALK/TELEPORT ALIGN 瞬移；空平台/跨平台/微调阶段不受影响"


def runtime_critical_preempt_gate() -> str:
    """关键寻路动作 monster_priority 不能绕过 _combat_may_preempt_runup；瞬移保护窗内不触发 preempt_starved。"""
    from motion.navigator import ALIGN, EXEC, NavResult, Navigator, load_navigator_params

    class _FakeCombat:
        stand_max_vy_px = 40.0
        last_reason = "cast:test"
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.nav_rooted = False
            self.traveling = False
            self.tp_guard = False

        def has_ready_attack(self, world, now: float) -> bool:
            return True

        def can_attack(self, world) -> bool:
            return True

        def active_action_lock(self, now: float) -> bool:
            return False

        def in_teleport_guard(self, now: float) -> bool:
            return bool(self.tp_guard)

        def set_nav_rooted(self, active: bool) -> None:
            self.nav_rooted = bool(active)

        def set_traveling(self, active: bool) -> None:
            self.traveling = bool(active)

        def set_potion_hold(self, active: bool) -> None:
            pass

        def release_control(self) -> None:
            pass

    class _CombatBrain:
        owner = "Patrol"
        handover_resets_nav = True
        buff = None

        def __init__(self) -> None:
            self.combat = _FakeCombat()
            self.last_nav_busy: bool | None = None

        def update(self, world, now: float, dt: float = 0.0, *, nav_state: str = "", nav_busy: bool = False):
            self.last_nav_busy = bool(nav_busy)
            if nav_busy:
                self.owner = "Patrol"
                return BrainDecision(owner="Patrol", request=None, reason="patrol")
            self.owner = "Combat"
            combat_decision = CombatDecision(True, KeyRequest((), COMBAT, 0.2), "cast:test")
            return BrainDecision(
                owner="Combat",
                request=combat_decision.request,
                reason="combat:cast:test",
                combat=combat_decision,
            )

        def reset(self) -> None:
            self.owner = "Patrol"

    def make_step(action: str, *, is_static: bool = True) -> RouteStep:
        return RouteStep(
            action=action, src_plat_id=0, dst_plat_id=1,
            src_x=200.0, src_y=100.0, dst_x=200.0 if action == "TELEPORT" else 500.0,
            dst_y=100.0, takeoff_range=(190.0, 210.0), land_x_range=(195.0, 205.0),
            launch_span=0.0, rope_id=1 if action == "ROPE_GRAB" else None,
            is_static=is_static, cost=0.0,
        )

    engine = _FakeEngine()
    brain = _CombatBrain()
    nav = Navigator(params=load_navigator_params())
    patrol = Patrol([Waypoint(x=900.0, plat_id=0)], params=_params())
    clock = [1.0]
    runtime = BotRuntime(
        engine, InputService(_RecorderTransport()), patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav, brain=brain, clock=lambda: clock[0],
        enable_safety=False, enable_event=False, enable_buff=False,
        enable_watchdog=False, enable_override=False, enable_hotkey=False,
    )
    runtime._engine_map_id = 1  # noqa: SLF001
    runtime.start()
    try:
        tp_step = make_step("TELEPORT")
        far = _world(20.0, y=100.0, plat_id=0)
        near = _world(200.0, y=100.0, plat_id=0)
        # TELEPORT ALIGN 贴窗 align_tap：monster_priority 不得短路门禁。
        nav.set_plan(RoutePlan(steps=[tp_step]))
        nav._last = NavResult(ALIGN, (), 0, 1, reason="align_tap")  # noqa: SLF001
        engine.snapshot = _snapshot(far, map_id=1)
        engine.pulse()
        if brain.last_nav_busy is not True:
            raise AssertionError("TELEPORT align_tap 贴窗微调阶段不得被 monster_priority 短路抢权")
        # TELEPORT ALIGN 远距 align_walk：允许打怪优先。
        nav.set_plan(RoutePlan(steps=[tp_step]))
        nav._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
        clock[0] += 0.05
        engine.snapshot = _snapshot(far, map_id=1)
        engine.pulse()
        if brain.last_nav_busy is not False:
            raise AssertionError("TELEPORT 远距 align_walk 仍应允许打怪优先")
        # DOWN_JUMP 贴窗 align_tap 同样不得被 monster_priority 放行。
        down_step = make_step("DOWN_JUMP")
        nav.set_plan(RoutePlan(steps=[down_step]))
        nav._last = NavResult(ALIGN, (), 0, 1, reason="align_tap")  # noqa: SLF001
        clock[0] += 0.05
        engine.snapshot = _snapshot(near, map_id=1)
        engine.pulse()
        if brain.last_nav_busy is not True:
            raise AssertionError("DOWN_JUMP align_tap 不得被 monster_priority 短路抢权")
        # 普通 WALK 仍保留打怪优先语义。
        walk_step = make_step("WALK", is_static=True)
        nav.set_plan(RoutePlan(steps=[walk_step]))
        nav._last = NavResult(EXEC, (), 0, 1, reason="walk")  # noqa: SLF001
        clock[0] += 0.05
        engine.snapshot = _snapshot(near, map_id=1)
        engine.pulse()
        if brain.last_nav_busy is not False:
            raise AssertionError("普通 WALK 地面阶段仍应允许 monster_priority 打怪优先")
    finally:
        runtime.stop()

    # preempt_starved 到点但 Combat 正处于 teleport 保护窗：不得强行抢回。
    engine2 = _FakeEngine()
    brain2 = _CombatBrain()
    nav2 = Navigator(params=load_navigator_params())
    clock2 = [1.0]
    runtime2 = BotRuntime(
        engine2, InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=900.0, plat_id=0)], params=dict(_params(), route_preempt_max_sec=0.2)),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav2, brain=brain2, clock=lambda: clock2[0],
        enable_safety=False, enable_event=False, enable_buff=False,
        enable_watchdog=False, enable_override=False, enable_hotkey=False,
    )
    runtime2._engine_map_id = 1  # noqa: SLF001
    runtime2.start()
    try:
        step = make_step("TELEPORT")
        nav2.set_plan(RoutePlan(steps=[step]))
        nav2._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")  # noqa: SLF001
        brain2.combat.tp_guard = True
        far = _world(20.0, y=100.0, plat_id=0)
        for index in range(7):
            clock2[0] = 1.0 + index * 0.05
            engine2.snapshot = _snapshot(far, map_id=1)
            engine2.pulse()
            if brain2.last_nav_busy is not False:
                raise AssertionError("Combat 瞬移保护窗内即使抢占超时也不得强行切回 nav_busy")
        if runtime2._step_preempt_elapsed < 0.2 - 1e-6:  # noqa: SLF001
            raise AssertionError("测试夹具应累计到抢占上限")
        if runtime2.navigator.plan is None:
            raise AssertionError("保护窗等待期间不得清空当前路线")
        brain2.combat.tp_guard = False
        clock2[0] += 0.05
        engine2.snapshot = _snapshot(far, map_id=1)
        engine2.pulse()
        if brain2.last_nav_busy is not True:
            raise AssertionError("瞬移保护窗结束后 preempt_starved 应正常放行 Navigator")
    finally:
        runtime2.stop()
    return "关键动作 TELEPORT/DOWN_JUMP 贴窗阶段 monster_priority 不再短路禁抢；远距/普通 WALK 仍打怪优先；瞬移保护窗内延迟 preempt_starved"


def runtime_state_not_ready_auto_resume() -> str:
    """state_not_ready 软停手后切回 ready 且本地有航点/拓扑的地图应自动恢复，其他暂停语义不变。"""
    import json

    engine = _FakeEngine()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "waypoints.json"
        path.write_text(
            json.dumps({"maps": {"1": {"waypoints": [{"x": 100, "plat_id": 0}]}}}),
            encoding="utf-8",
        )
        runtime = BotRuntime(
            engine, InputService(_RecorderTransport()),
            patrol=Patrol(map_id=1, waypoint_path=path),
            planner_factory=lambda map_id: PathPlanner(_simple_compiled(map_id)) if map_id == 1 else None,
            waypoint_path=path,
            enable_safety=False, enable_event=False, enable_buff=False,
            enable_watchdog=False, enable_override=False, enable_hotkey=False,
        )
        runtime.start()
        try:
            runtime._soft_stop("state_not_ready", error="state_not_ready")  # noqa: SLF001
            engine.snapshot = _snapshot(_world(10.0), map_id=1)
            engine.pulse()
            if runtime._paused or runtime.last_pause_reason:  # noqa: SLF001
                raise AssertionError("切回 ready 且本地有航点/拓扑的地图应自动恢复运行")
            if runtime._ready_at is not None:  # noqa: SLF001
                raise AssertionError("自动恢复后 _ready_at 应置空避免立即重触发")

            # standby 暂停语义不受影响。
            runtime._soft_stop("standby")  # noqa: SLF001
            engine.pulse()
            if not runtime._paused or runtime.last_pause_reason != "standby":  # noqa: SLF001
                raise AssertionError("standby 不得被 state_not_ready 自动恢复逻辑解除")
            runtime.resume()

            # emergency 错误标记不得自动恢复。
            runtime._soft_stop("state_not_ready", error="emergency:test")  # noqa: SLF001
            engine.pulse()
            if not runtime._paused:  # noqa: SLF001
                raise AssertionError("emergency 暂停不得自动恢复")
            runtime.resume()

            # snapshot 未 ready 不自动恢复。
            runtime._soft_stop("state_not_ready", error="state_not_ready")  # noqa: SLF001
            engine.snapshot = _snapshot(_world(10.0), ready=False, map_id=1)
            engine.pulse()
            if not runtime._paused:  # noqa: SLF001
                raise AssertionError("snapshot 未 ready 时不得自动恢复")
            runtime.resume()

            # ready 但本地无有效航点/拓扑的 map_id 不自动恢复。
            runtime._soft_stop("state_not_ready", error="state_not_ready")  # noqa: SLF001
            engine.snapshot = _snapshot(_world(10.0), map_id=999)
            engine.pulse()
            if not runtime._paused:  # noqa: SLF001
                raise AssertionError("本地无航点/拓扑的 map_id 不得自动恢复")
        finally:
            runtime.stop()
    return "state_not_ready + ready + 本地有效航点/拓扑自动 resume 并清 _ready_at；standby/emergency/未ready/无拓扑不恢复"


def runtime_grab_not_launched_knockback_exempt() -> str:
    """grab_not_launched 或 ROPE_GRAB 刚退回 ALIGN 仍在空中：短豁免避免下落误判击退。"""
    from motion.knockback import KnockbackGuard, load_knockback_params
    from motion.navigator import ALIGN, EXEC, IDLE, NavResult

    step = RouteStep(
        action="ROPE_GRAB", src_plat_id=0, dst_plat_id=1,
        src_x=200.0, src_y=100.0, dst_x=200.0, dst_y=400.0,
        takeoff_range=(195.0, 205.0), land_x_range=(195.0, 205.0),
        launch_span=0.0, rope_id=1, is_static=False, cost=0.0,
    )

    class _GrabNav:
        def __init__(self) -> None:
            self.state = ALIGN
            self.plan = object()
            self._params = {
                "key_ttl_sec": 0.2,
                "replan_knockback_grace_sec": 0.5,
                "replan_knockback_air_max_sec": 2.0,
            }
            self._last = NavResult(ALIGN, (), 0, 1, reason="grab_not_launched")

        def reset(self) -> None:
            self.state = IDLE

        def reset_transient_state_on_resume(self, now: float) -> None:
            pass

        def update(self, world, dt: float, now=None) -> NavResult:
            return self._last

        def result(self) -> NavResult:
            return self._last

        def current_step(self):
            return step

        def set_plan(self, plan) -> None:
            self.plan = plan

        def launch_in_progress(self) -> bool:
            return False

        def release_keys(self) -> None:
            pass

        def recent_completed_action(self, now=None) -> str:
            return ""

    def make_runtime(nav, clock):
        return BotRuntime(
            _FakeEngine(), InputService(_RecorderTransport()),
            patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=_params()),
            planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
            navigator=nav,
            knockback=KnockbackGuard(
                load_knockback_params(
                    {
                        "enabled": True, "vx_spike_px": 300.0, "vy_spike_px": 260.0,
                        "max_step_px": 80.0, "guard_sec": 0.2,
                        "stable_vx_px": 80.0, "stable_vy_px": 80.0,
                        "stable_frames": 1, "force_exit_sec": 0.25,
                        "ignore_actions": ["JUMP", "ROPE_GRAB", "DOWN_JUMP", "TELEPORT"],
                    }
                )
            ),
            enable_combat=False, enable_safety=False, enable_event=False,
            enable_buff=False, enable_watchdog=False, enable_override=False,
            enable_hotkey=False, clock=clock,
        )

    # 1) nav_reason == grab_not_launched 当帧即豁免（vy=435.5 下落不触发）。
    nav = _GrabNav()
    clock = [10.0]
    runtime = make_runtime(nav, lambda: clock[0])
    runtime._engine_map_id = 1  # noqa: SLF001
    runtime.start()
    try:
        engine = runtime._engine  # noqa: SLF001
        engine.snapshot = _snapshot(_world(100.0, y=300.0, plat_id=0, vy=435.5), map_id=1)
        engine.pulse()
        if runtime._knockback_hold:  # noqa: SLF001
            raise AssertionError("grab_not_launched 下落帧不应误触发击退守卫")
        if runtime._knockback_exempt_until < 10.0 + 0.5 - 1e-6:  # noqa: SLF001
            raise AssertionError(f"grab_not_launched 应写入 0.5s 短豁免: {runtime._knockback_exempt_until}")  # noqa: SLF001
    finally:
        runtime.stop()

    # 2) 刚从 ROPE_GRAB EXEC 退回 ALIGN（reason 非 grab_not_launched）且仍在空中：同样豁免。
    nav2 = _GrabNav()
    clock2 = [20.0]
    runtime2 = make_runtime(nav2, lambda: clock2[0])
    runtime2._engine_map_id = 1  # noqa: SLF001
    runtime2.start()
    try:
        engine2 = runtime2._engine  # noqa: SLF001
        nav2.state = EXEC
        nav2._last = NavResult(EXEC, (), 0, 1, reason="grab_confirm_wait")  # noqa: SLF001
        engine2.snapshot = _snapshot(_world(100.0, y=300.0, plat_id=0, vy=0.0), map_id=1)
        engine2.pulse()
        nav2.state = ALIGN
        nav2._last = NavResult(ALIGN, (), 0, 1, reason="align_brake")  # noqa: SLF001
        clock2[0] = 20.02
        engine2.snapshot = _snapshot(_world(100.0, y=300.0, plat_id=0, vy=435.5), map_id=1)
        engine2.pulse()
        if runtime2._knockback_hold:  # noqa: SLF001
            raise AssertionError("ROPE_GRAB 退回 ALIGN 空中下落不应误触发击退守卫")
        if runtime2._knockback_exempt_until < 20.02 + 0.5 - 1e-6:  # noqa: SLF001
            raise AssertionError("ROPE_GRAB 退回 ALIGN 空中下落应写入短豁免")
    finally:
        runtime2.stop()
    return "grab_not_launched 与 ROPE_GRAB→ALIGN 空中下落均获得 0.5s 击退短豁免，不误触发 knockback_hold"


def patrol_start_index_generic() -> str:
    """自动/手写航点起点选择：同平台优先、横向最近；无同平台航点时全图横向最近。"""
    params = _params()
    patrol = Patrol(
        [Waypoint(x=100.0, plat_id=0), Waypoint(x=500.0, plat_id=5), Waypoint(x=900.0, plat_id=5)],
        params=params,
    )
    changed = patrol.select_start_index(_world(600.0, y=100.0, plat_id=5))
    if not changed or patrol.index != 1:
        raise AssertionError(f"同平台应选最近航点 index=1，实际 {patrol.index}")
    changed = patrol.select_start_index(_world(880.0, y=100.0, plat_id=5))
    if not changed or patrol.index != 2:
        raise AssertionError(f"同平台更近航点应切到 index=2，实际 {patrol.index}")
    patrol2 = Patrol([Waypoint(x=100.0, plat_id=0), Waypoint(x=500.0, plat_id=5)], params=params)
    patrol2.select_start_index(_world(450.0, y=300.0, plat_id=9))
    if patrol2.index != 1:
        raise AssertionError(f"无同平台航点应选全图横向最近 index=1，实际 {patrol2.index}")
    patrol2._index = 0  # noqa: SLF001
    if patrol2.select_start_index(_world(450.0, plat_id=None)):
        raise AssertionError("无平台归属时不应切换起点航点")
    return "起点选择：同平台优先/横向最近/无同平台退化为全图最近/无归属不切换"


def runtime_teleport_failed_burst_fallback() -> str:
    """同一 TELEPORT 边连续 teleport_failed 2 次：临时禁用该边并回退普通边。"""
    from motion.navigator import IDLE, REPLAN, NavResult
    from planner.map_compiler import CompiledEdge, CompiledMap, CompiledPlatform, CompiledRope
    from planner.path_planner import edge_key

    def platform(pid: int, y: float) -> CompiledPlatform:
        return CompiledPlatform(
            plat_id=pid, role="main", decor_reason="",
            segments=((0.0, y, 300.0, y),), x_min=0.0, x_max=300.0, y_min=y, y_max=y,
        )

    tp_edge = CompiledEdge(
        action="TELEPORT", src_plat_id=0, dst_plat_id=1,
        src_x=100.0, src_y=300.0, dst_x=180.0, dst_y=100.0,
        takeoff_range=(90.0, 110.0), land_x_range=(90.0, 110.0),
        launch_span=0.0, rope_id=None, is_static=True, cost=50.0,
    )
    rope_edge = CompiledEdge(
        action="ROPE_GRAB", src_plat_id=0, dst_plat_id=1,
        src_x=180.0, src_y=300.0, dst_x=180.0, dst_y=100.0,
        takeoff_range=(170.0, 190.0), land_x_range=(170.0, 190.0),
        launch_span=0.0, rope_id=7, is_static=True, cost=220.0,
    )
    compiled = CompiledMap(
        map_id=1, map_name="tp-burst-fallback",
        platforms=(platform(0, 300.0), platform(1, 100.0)),
        ropes=(CompiledRope(rope_id=7, x=180.0, y_top=100.0, y_bottom=300.0, is_ladder=True),),
        edges=(tp_edge, rope_edge), params={},
    )
    planner = PathPlanner(compiled)

    class _TeleportFailNav:
        """极简 Navigator 替身：每次执行 TELEPORT 稳定报 teleport_failed。"""

        def __init__(self) -> None:
            self.state = IDLE
            self.plan = None
            self._params = {"key_ttl_sec": 0.2}
            self._last = NavResult(IDLE, (), 0, 0)
            self.plans: list[list[str]] = []

        def reset(self) -> None:
            self.plan = None
            self.state = IDLE

        def reset_transient_state_on_resume(self, now: float) -> None:
            self.reset()

        def set_plan(self, plan) -> None:
            self.plan = plan
            if plan is None:
                self._last = NavResult(IDLE, (), 0, 0)
            elif plan.steps:
                self.plans.append([s.action for s in plan.steps])

        def current_step(self):
            if self.plan is None or not self.plan.steps:
                return None
            return self.plan.steps[0]

        def result(self) -> NavResult:
            return self._last

        def update(self, world, dt: float, now=None) -> NavResult:
            step = self.current_step()
            if step is None:
                self._last = NavResult(IDLE, (), 0, 0)
                return self._last
            self.state = REPLAN
            self._last = NavResult(
                REPLAN, (), 0, len(self.plan.steps), replan=True, reason="teleport_failed"
            )
            return self._last

        def launch_in_progress(self) -> bool:
            return False

        def release_keys(self) -> None:
            pass

        def recent_completed_action(self, now=None) -> str:
            return ""

    nav = _TeleportFailNav()
    engine = _FakeEngine()
    clock = [1.0]
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=180.0, plat_id=1)], params=_params()),
        planner_factory=lambda map_id: planner,
        navigator=nav,
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: clock[0],
    )
    runtime._engine_map_id = 1  # noqa: SLF001
    runtime._teleport_available = True  # noqa: SLF001
    runtime._update_teleport_availability = lambda world: None  # noqa: SLF001
    planner.set_teleport_available(True)
    runtime.start()
    try:
        engine.snapshot = _snapshot(_world(100.0, y=300.0, plat_id=0), map_id=1)
        for index in range(3):
            clock[0] = 1.0 + index * 0.1
            engine.pulse()
    finally:
        runtime.stop()
    if len(nav.plans) < 3:
        raise AssertionError(f"应连续规划 3 次（2 次瞬移失败后回退普通边），实际 {nav.plans}")
    if "TELEPORT" not in nav.plans[0] or "TELEPORT" not in nav.plans[1]:
        raise AssertionError(f"前两次失败前仍应规划同一条 TELEPORT 边: {nav.plans}")
    if "TELEPORT" in nav.plans[2]:
        raise AssertionError(f"同一边连续 teleport_failed 2 次后仍原地重试 TELEPORT: {nav.plans}")
    key = edge_key(tp_edge)
    if key not in runtime._teleport_banned_keys:  # noqa: SLF001
        raise AssertionError(f"失败 TELEPORT 边应进入临时禁用集合: {runtime._teleport_banned_keys}")  # noqa: SLF001
    streak = runtime._teleport_fail_streak.get(key, {}).get("count")  # noqa: SLF001
    if streak != 2:
        raise AssertionError(f"连续失败计数应为 2，实际 {streak}")
    if not runtime._teleport_edge_ban_until.get(key, 0.0) > clock[0]:  # noqa: SLF001
        raise AssertionError("临时禁用应带未来截止时刻")
    if runtime._teleport_global_ban_until <= clock[0]:  # noqa: SLF001
        raise AssertionError("短时连续 teleport_failed 应触发全局瞬移熔断")
    if planner._runtime_teleport_blocked is not True:  # noqa: SLF001
        raise AssertionError("全局熔断应同步到规划器禁用 TELEPORT 边")
    return f"同一 TELEPORT 边连续失败 2 次 → 临时禁用+全局熔断并回退普通边：{nav.plans}"


def runtime_teleport_align_guard_window() -> str:
    """TELEPORT ALIGN：交还后短禁抢窗阻止 combat:teleport_pre 反向抢回；超时/步骤切换后恢复。"""
    from motion.navigator import ALIGN, IDLE, NavResult

    class _StubCombat:
        stand_max_vy_px = 40.0
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.nav_rooted = False
            self.traveling = False

        def has_ready_attack(self, world, now: float) -> bool:
            return True

        def can_attack(self, world) -> bool:
            return True

        def active_action_lock(self, now: float) -> bool:
            return False

        def in_teleport_guard(self, now: float) -> bool:
            return False

        def set_nav_rooted(self, active: bool) -> None:
            self.nav_rooted = bool(active)

        def set_traveling(self, active: bool) -> None:
            self.traveling = bool(active)

        def set_potion_hold(self, active: bool) -> None:
            pass

        def release_control(self) -> None:
            pass

    class _StubBrain:
        owner = "Patrol"
        handover_resets_nav = True
        buff = None

        def __init__(self) -> None:
            self.combat = _StubCombat()
            self.last_nav_busy: bool | None = None
            self.handover_once = False

        def update(self, world, now: float, dt: float = 0.0, *, nav_state: str = "", nav_busy: bool = False):
            self.last_nav_busy = bool(nav_busy)
            if nav_busy:
                self.owner = "Patrol"
                return BrainDecision(owner="Patrol", request=None, reason="patrol")
            if self.handover_once:
                self.handover_once = False
                self.owner = "Patrol"
                combat_decision = CombatDecision(False, None, "out_of_range")
                return BrainDecision(
                    owner="Patrol",
                    request=None,
                    reason="patrol:out_of_range",
                    handover_from="Combat",
                    combat=combat_decision,
                )
            self.owner = "Combat"
            combat_decision = CombatDecision(True, KeyRequest((), COMBAT, 0.2), "cast:test")
            return BrainDecision(
                owner="Combat",
                request=combat_decision.request,
                reason="combat:cast:test",
                combat=combat_decision,
            )

        def reset(self) -> None:
            self.owner = "Patrol"

    class _AlignNav:
        def __init__(self, step: RouteStep) -> None:
            self.step = step
            self.plan = RoutePlan(steps=[step])
            self.state = ALIGN
            self._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")
            from motion.navigator import load_navigator_params

            self._params = load_navigator_params()
            self.reset_calls = 0

        def reset(self) -> None:
            self.plan = RoutePlan(steps=[self.step])

        def reset_transient_state_on_resume(self, now: float) -> None:
            self.reset_calls += 1
            self.plan = None

        def set_plan(self, plan) -> None:
            self.plan = plan
            if plan is None:
                self.state = IDLE
                self._last = NavResult(IDLE, (), 0, 0)

        def current_step(self):
            if self.plan is None or not self.plan.steps:
                return None
            return self.plan.steps[0]

        def result(self) -> NavResult:
            return self._last

        def update(self, world, dt: float, now=None) -> NavResult:
            if self.plan is not None:
                self.state = ALIGN
                self._last = NavResult(ALIGN, (), 0, 1, reason="align_walk")
            return self._last

        def launch_in_progress(self) -> bool:
            return False

        def release_keys(self) -> None:
            pass

        def recent_completed_action(self, now=None) -> str:
            return ""

    step = RouteStep(
        action="TELEPORT", src_plat_id=0, dst_plat_id=1,
        src_x=200.0, src_y=300.0, dst_x=200.0, dst_y=150.0,
        takeoff_range=(190.0, 210.0), land_x_range=(190.0, 210.0),
        launch_span=0.0, rope_id=None, is_static=True, cost=0.0,
    )
    nav = _AlignNav(step)
    brain = _StubBrain()
    engine = _FakeEngine()
    clock = [1.0]
    patrol_params = dict(_params(), route_preempt_max_sec=2.5, route_preempt_guard_sec=1.5)
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=Patrol([Waypoint(x=100.0, plat_id=0)], params=patrol_params),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav,
        brain=brain,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: clock[0],
    )
    runtime._engine_map_id = 1  # noqa: SLF001
    runtime.start()
    try:
        far = _world(20.0, y=300.0, plat_id=0)
        engine.snapshot = _snapshot(far, map_id=1)
        # 第 1 帧：TELEPORT ALIGN 远距 align_walk 仍允许打怪优先（初始 owner=Patrol）。
        engine.pulse()
        if brain.last_nav_busy is not False or brain.owner != "Combat":
            raise AssertionError(
                "TELEPORT 远距 align_walk 首帧应允许 Combat 抢权 "
                f"nav_busy={brain.last_nav_busy} owner={brain.owner} plan={nav.plan} "
                f"state={nav.state} reason={nav.result().reason} "
                f"step={nav.current_step()} elapsed={runtime._step_preempt_elapsed}"  # noqa: SLF001
            )
        # 第 2 帧：Combat 因 out_of_range 轻微交还 → 保留路线并开启 TELEPORT ALIGN 禁抢窗。
        clock[0] = 1.05
        brain.handover_once = True
        engine.pulse()
        guard_until = float(runtime._teleport_align_guard_until)  # noqa: SLF001
        if guard_until < clock[0] + 1.5 - 1e-6:
            raise AssertionError(f"handover_preserve_route 后应开启 1.5s 禁抢窗: {guard_until}")
        if runtime._step_preempt_elapsed != 0.0:  # noqa: SLF001
            raise AssertionError("交还后的禁抢窗应重置抢占累计，避免立即到达 preempt_starved")
        if nav.reset_calls != 0:
            raise AssertionError("TELEPORT ALIGN 轻微交回应保留原 RoutePlan，不得整体重置")
        # 第 3 帧：禁抢窗内 Combat 不得用 combat:teleport_pre 反向抢回。
        clock[0] = 1.10
        engine.pulse()
        if brain.last_nav_busy is not True:
            raise AssertionError("TELEPORT ALIGN 禁抢窗内不得被 Combat 反向抢回")
        # 抢占累计接近 limit-guard 时：提前进入 TELEPORT ALIGN 短禁抢窗并重置累计，
        # 不产生 route_preempt_starved 硬超时日志。
        clock[0] = guard_until + 0.10
        engine.pulse()
        if brain.last_nav_busy is not False:
            raise AssertionError("TELEPORT ALIGN 禁抢窗过期后应恢复打怪优先")
        runtime._step_preempt_elapsed = 1.0  # noqa: SLF001
        runtime._step_preempt_total = 2.47  # noqa: SLF001
        clock[0] += 0.05
        engine.pulse()
        early_guard = float(runtime._teleport_align_guard_until)  # noqa: SLF001
        if early_guard < clock[0] + 1.5 - 1e-6:
            raise AssertionError(f"累计抢占达软上限应提前写入防抖窗: {early_guard}")
        if runtime._step_preempt_elapsed != 0.0:  # noqa: SLF001
            raise AssertionError("提前进入防抖窗应重置单轮抢占计时")
        if runtime._step_preempt_total < 2.47 - 1e-9:  # noqa: SLF001
            raise AssertionError(
                "软上限清零只能清单轮计时，步骤累计抢占总时长不得被清零: "
                f"{runtime._step_preempt_total}"
            )
        clock[0] += 0.05
        engine.pulse()
        if brain.last_nav_busy is not True:
            raise AssertionError("提前进入防抖窗后应禁止 Combat 抢占")
        # 防抖窗过期后 Combat 可再次抢占；累计总时长继续增长到硬上限后必须触发
        # route_preempt_starved（旧逻辑每次软上限清零 elapsed 导致硬超时永远失效）。
        clock[0] = early_guard + 0.05
        engine.pulse()
        clock[0] += 0.05
        engine.pulse()
        if brain.last_nav_busy is not True:
            raise AssertionError("累计抢占总时长越过硬上限后应触发 preempt_starved")
        if not runtime._log_state.get("route_preempt_starved"):  # noqa: SLF001
            raise AssertionError(
                "累计总时长越过硬上限后应记录 route_preempt_starved 日志"
            )
        if runtime._step_preempt_total < 2.5 - 1e-6:  # noqa: SLF001
            raise AssertionError(
                f"步骤累计抢占总时长应持续累计: {runtime._step_preempt_total}"
            )
    finally:
        runtime.stop()
    return (
        "TELEPORT ALIGN 交还后开启 1.5s 短禁抢窗且仅清单轮计时/保留路线；窗口内 Combat 无法反向抢回；"
        "软上限只清单轮计时、步骤累计总时长保留并在硬上限触发 preempt_starved"
    )


def runtime_down_jump_failure_ban() -> str:
    """DOWN_JUMP 对齐/超时连续失败：同边第 2 次失败临时禁边 + 开启对齐禁抢防抖窗。"""
    from types import SimpleNamespace

    from motion.navigator import ALIGN, NavResult

    step = RouteStep(
        action="DOWN_JUMP",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=300.0,
        dst_x=200.0,
        dst_y=420.0,
        takeoff_range=(180.0, 220.0),
        land_x_range=(180.0, 220.0),
        launch_span=0.0,
        rope_id=None,
        is_static=True,
        cost=0.0,
    )
    runtime = BotRuntime(
        _FakeEngine(),
        InputService(_RecorderTransport()),
        patrol=Patrol(
            [Waypoint(x=200.0, plat_id=1)],
            params=_params(down_jump_fail_edge_ban_sec=3.0, route_preempt_guard_sec=1.5),
        ),
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
    )
    runtime._engine_map_id = 1  # noqa: SLF001
    disabled_calls: list[tuple] = []
    runtime._planner = SimpleNamespace(  # noqa: SLF001
        map_id=1,
        set_runtime_disabled_edges=lambda keys: disabled_calls.append(tuple(keys)),
        set_runtime_teleport_blocked=lambda blocked: None,
    )
    world = _world(200.0, y=300.0, plat_id=0)
    runtime._record_down_jump_failure(step, world, 10.0, "step_timeout")  # noqa: SLF001
    if runtime._down_jump_edge_ban_until:  # noqa: SLF001
        raise AssertionError("首次 DOWN_JUMP 失败不应立即禁边，仅开启防抖窗")
    if runtime._down_align_guard_until < 10.0 + 1.5 - 1e-6:  # noqa: SLF001
        raise AssertionError("DOWN_JUMP 失败后应写入对齐禁抢防抖窗")
    runtime._record_down_jump_failure(  # noqa: SLF001
        step, _world(205.0, y=300.0, plat_id=0), 10.5, "step_timeout"
    )
    key = edge_key(step)
    if key not in runtime._down_jump_edge_ban_until:  # noqa: SLF001
        raise AssertionError("同一 DOWN_JUMP 边连续 2 次失败应写入临时禁边")
    runtime._sync_teleport_edge_bans(10.8)  # noqa: SLF001
    if key not in runtime._teleport_banned_keys:  # noqa: SLF001
        raise AssertionError("DOWN_JUMP 禁边应同步到 planner 的 runtime_disabled_edges")
    if not disabled_calls or key not in disabled_calls[-1]:
        raise AssertionError(f"planner 未收到 DOWN_JUMP 禁边集合: {disabled_calls}")
    if runtime._teleport_global_blocked:  # noqa: SLF001
        raise AssertionError("DOWN_JUMP 失败不得触发全局 TELEPORT 熔断")
    runtime._sync_teleport_edge_bans(14.0)  # noqa: SLF001
    if key in runtime._teleport_banned_keys or runtime._down_jump_edge_ban_until:  # noqa: SLF001
        raise AssertionError("DOWN_JUMP 禁边到期后应自动解除")
    return "DOWN_JUMP 连续 2 次失败→临时禁边+防抖窗；planner 同步禁用并到期自动解除；不误触发全局瞬移熔断"


def runtime_combat_intent_fields() -> str:
    """runtime.combat_state 应把 Combat.intent_state 的只读意图字段合并进快照 combat 字典。"""
    from types import SimpleNamespace

    reach = {"skill": "群体治愈", "reach_x": 200.0, "behind_x": 200.0, "up": 120.0, "down": 95.0}
    ranges = {
        "reach": reach,
        "chase": {"range_x": 320.0, "stationary_range_x": 480.0, "dy_min": -35.0, "dy_max": 65.0},
        "cluster": {"enabled": False, "window_half_width": 180.0, "dy_min": -40.0, "dy_max": 80.0},
        "edge_knockback_margin_px": 160.0,
    }
    intent = {
        "target_track_id": 42,
        "aoe_stand_x": 655.5,
        "cluster_world_x": 1234.0,
        "edge_guard_active": True,
        "intent_kind": "aoe_reposition",
        "ranges": ranges,
    }
    fake_combat = SimpleNamespace(
        last_reason="aoe_reposition",
        last_skill="群体治愈",
        is_cast_locked=lambda now: False,
        cooldown_remaining=lambda now: {},
        runtime_state=lambda now: {},
        reach_box=lambda: reach,
        intent_state=lambda now, reach=None: dict(intent, ranges=ranges),
    )
    fake_brain = SimpleNamespace(owner="Combat", handover_count=3, combat=fake_combat)
    stub = SimpleNamespace(_brain=fake_brain, _clock=lambda: 5.0)
    state = BotRuntime.combat_state(stub)  # type: ignore[arg-type]
    for key in ("target_track_id", "aoe_stand_x", "cluster_world_x", "edge_guard_active", "intent_kind", "ranges"):
        if key not in state:
            raise AssertionError(f"combat_state 缺少意图字段 {key}: {state}")
    if (
        state["target_track_id"] != 42
        or abs(state["aoe_stand_x"] - 655.5) > 1e-6
        or abs(state["cluster_world_x"] - 1234.0) > 1e-6
        or state["edge_guard_active"] is not True
        or state["intent_kind"] != "aoe_reposition"
        or state["ranges"] != ranges
        or state["reach"] != reach
    ):
        raise AssertionError(f"combat_state 意图字段透传错误: {state}")
    return "combat_state 合并 target/aoe_stand_x/cluster_world_x/edge_guard_active/intent_kind/ranges"


def memory_oracle_isolation_scan() -> str:
    """静态扫描：生产代码零 ReadProcessMemory/内存真值引用；tools 探针不 import 生产模块。"""
    root = Path(__file__).resolve().parent.parent
    forbidden_tokens = ("ReadProcessMemory", "beidou_memory_offsets", "qa_mem_probe")
    problems: list[str] = []
    scanned = 0
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        parts = set(rel.parts)
        if parts & {".venv", "__pycache__", "tools", "logs", "data", "assets"}:
            continue
        if path.name.endswith("self_test.py"):
            continue
        scanned += 1
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for token in forbidden_tokens:
            if token in text:
                problems.append(f"{rel}: 含 {token}")
    if problems:
        raise AssertionError("; ".join(problems))
    probe = root / "tools" / "qa_mem_probe.py"
    if not probe.is_file():
        raise AssertionError("缺少隔离的 tools/qa_mem_probe.py 诊断探针")
    probe_text = probe.read_text(encoding="utf-8")
    if "ReadProcessMemory" not in probe_text:
        raise AssertionError("tools/qa_mem_probe.py 应保留内存只读真值探针实现")
    production_roots = {
        "brain",
        "motion",
        "planner",
        "perception",
        "world",
        "input",
        "runtime",
        "engine",
        "contracts",
        "teleport_policy",
        "mobility_profile",
        "mode_profile",
        "logbus",
        "ui_tools",
        "tools",
    }
    tree = ast.parse(probe_text, filename=str(probe))
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise AssertionError("tools/qa_mem_probe.py 不得使用相对导入")
            names = [node.module or ""]
        for name in names:
            top = name.split(".")[0]
            if top in production_roots:
                raise AssertionError(f"tools/qa_mem_probe.py 不得 import 生产模块: {name}")
    return f"扫描 {scanned} 个生产 py：零 ReadProcessMemory/内存真值引用；tools 探针零生产模块 import"


def runtime_grab_runup_nav_rooted() -> str:
    """ROPE_GRAB grab_runup 助跑期间即使离台路线遇战斗承诺，也必须 nav_rooted 禁止战斗瞬移/走位。"""
    from motion.navigator import EXEC, NavResult

    class _RunupCombat:
        stand_max_vy_px = 40.0
        last_reason = "cast:test"
        attack_recovery_sec = 0.0

        def __init__(self) -> None:
            self.nav_rooted = False
            self.traveling = False

        def has_ready_attack(self, world, now: float) -> bool:
            return True

        def can_attack(self, world) -> bool:
            return True

        def active_action_lock(self, now: float) -> bool:
            return False

        def in_teleport_guard(self, now: float) -> bool:
            return False

        def engagement_active(self, now: float) -> bool:
            return True

        def recently_engaged(self, now: float) -> bool:
            return True

        def set_nav_rooted(self, active: bool) -> None:
            self.nav_rooted = bool(active)

        def set_traveling(self, active: bool) -> None:
            self.traveling = bool(active)

        def set_potion_hold(self, active: bool) -> None:
            pass

        def release_control(self) -> None:
            pass

    class _RunupBrain:
        owner = "Patrol"
        handover_resets_nav = True
        buff = None

        def __init__(self) -> None:
            self.combat = _RunupCombat()
            self.last_nav_busy: bool | None = None
            self.calls = 0

        def update(
            self,
            world,
            now: float,
            dt: float = 0.0,
            *,
            nav_state: str = "",
            nav_busy: bool = False,
        ):
            self.calls += 1
            self.last_nav_busy = bool(nav_busy)
            if nav_busy:
                previous = self.owner
                self.owner = "Patrol"
                return BrainDecision(
                    owner="Patrol",
                    request=None,
                    reason="patrol",
                    handover_from="Combat" if previous == "Combat" else None,
                )
            self.owner = "Combat"
            combat_decision = CombatDecision(
                True, KeyRequest((), COMBAT, 0.2), "cast:test"
            )
            return BrainDecision(
                owner="Combat",
                request=combat_decision.request,
                reason="combat:cast:test",
                combat=combat_decision,
            )

        def reset(self) -> None:
            self.owner = "Patrol"

    engine = _FakeEngine()
    brain = _RunupBrain()
    nav = Navigator(params=load_navigator_params())
    now = [1.0]
    patrol = Patrol(
        [Waypoint(x=900.0, plat_id=0)],
        params=dict(_params(), route_preempt_max_sec=0.2),
    )
    runtime = BotRuntime(
        engine,
        InputService(_RecorderTransport()),
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        navigator=nav,
        brain=brain,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        clock=lambda: now[0],
    )
    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=300.0,
        dst_x=260.0,
        dst_y=100.0,
        takeoff_range=(195.0, 205.0),
        land_x_range=(255.0, 265.0),
        launch_span=0.0,
        rope_id=1,
        is_static=False,
        cost=0.0,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    nav._last = NavResult(EXEC, (), 0, 1, reason="grab_runup")  # noqa: SLF001
    runtime._engine_map_id = 1  # noqa: SLF001
    runtime.start()
    try:
        world = _world(20.0, y=300.0, plat_id=0)  # 距 src_x 180px > align_preempt_gap_px
        engine.snapshot = _snapshot(world, map_id=1)
        engine.pulse()
        if brain.calls < 1:
            raise AssertionError("grab_runup 期间应进入 Brain 调度")
        if brain.combat.nav_rooted is not True:
            raise AssertionError(
                "grab_runup 助跑期间（即便离台路线遇战斗承诺 route_combat_suspend）"
                "必须 nav_rooted=True 禁止战斗瞬移/追击走位"
            )
    finally:
        runtime.stop()
    return "grab_runup 助跑期间即使跨平台离台遇战斗承诺也强制 nav_rooted，禁止战斗瞬移/走位"


def runtime_grab_runup_retry_preempt_suppressed() -> str:
    """ROPE_GRAB 发生过抢占超时或重试>=1 时整段 grab_runup 禁止 Combat 抢占。"""
    from types import SimpleNamespace

    from runtime import BotRuntime

    step = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=100.0,
        dst_x=200.0,
        dst_y=400.0,
        takeoff_range=(195.0, 205.0),
        land_x_range=(195.0, 205.0),
        launch_span=0.0,
        rope_id=1,
        is_static=False,
        cost=0.0,
    )
    nav = SimpleNamespace(
        state="EXEC",
        _params={"align_preempt_gap_px": 100.0},
        launch_in_progress=lambda: False,
        result=lambda: SimpleNamespace(reason="grab_runup"),
        _ctx=SimpleNamespace(runup_retries=0),
    )
    runtime = SimpleNamespace(
        _navigator=nav,
        _brain=SimpleNamespace(combat=SimpleNamespace(stand_max_vy_px=40.0)),
        _route_failures=0,
        _grab_runup_preempt_lock_token=None,
    )
    far = WorldState(
        wx=20.0,
        wy=100.0,
        vx=0.0,
        vy=0.0,
        eff_x=20.0,
        plat_id=0,
        rope_id=None,
    )
    if not BotRuntime._combat_may_preempt_runup(runtime, step, far):  # noqa: SLF001
        raise AssertionError("首次 grab_runup 远距应允许 Combat 抢占")
    runtime._route_failures = 1  # noqa: SLF001
    if BotRuntime._combat_may_preempt_runup(runtime, step, far):  # noqa: SLF001
        raise AssertionError("关键抓绳步骤重试>=1 后整段 grab_runup 应禁止抢占")
    if not BotRuntime._combat_preempt_locked(
        runtime, step, "grab_runup", "EXEC", 1.0
    ):  # noqa: SLF001
        raise AssertionError("重试后的 grab_runup 应命中抢权门禁锁")
    runtime._route_failures = 0  # noqa: SLF001
    nav._ctx.runup_retries = 1
    if BotRuntime._combat_may_preempt_runup(runtime, step, far):  # noqa: SLF001
        raise AssertionError("runup_retries>=1 后整段 grab_runup 应禁止抢占")
    nav._ctx.runup_retries = 0
    if not BotRuntime._combat_may_preempt_runup(runtime, step, far):  # noqa: SLF001
        raise AssertionError("无重试/无抢占超时记录时远距 grab_runup 仍允许抢占")
    runtime._grab_runup_preempt_lock_token = BotRuntime._route_step_preempt_token(
        step
    )  # noqa: SLF001
    if BotRuntime._combat_may_preempt_runup(runtime, step, far):  # noqa: SLF001
        raise AssertionError("已发生 route_preempt_starved 的当步整段 grab_runup 应禁抢")
    other = RouteStep(
        action="ROPE_GRAB",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=260.0,
        src_y=100.0,
        dst_x=260.0,
        dst_y=400.0,
        takeoff_range=(255.0, 265.0),
        land_x_range=(255.0, 265.0),
        launch_span=0.0,
        rope_id=2,
        is_static=False,
        cost=0.0,
    )
    if not BotRuntime._combat_may_preempt_runup(runtime, other, far):  # noqa: SLF001
        raise AssertionError("抢占超时锁定不应误伤其它抓绳步骤")
    return "grab_runup 抢占超时/重试>=1 时整段禁抢；其它抓绳步骤不受影响"


def runtime_occlusion_unstuck_and_recovery() -> str:
    """遮挡丢锚且 replans==0 时脱困移动/续导航；真实锚点恢复清零；有冷却上限且不锁守卫。"""
    from types import SimpleNamespace

    from brain.guard_handler import GuardHandler, GuardState

    class _OccludedFrozenBrain:
        handover_resets_nav = True
        buff = None
        combat = None

        def __init__(self) -> None:
            self.owner = "Combat"

        def reset(self) -> None:
            pass

        def update(self, world, now, dt=0.0, *, nav_state="", nav_busy=False):
            del now, dt, nav_state, nav_busy
            if str(getattr(world, "anchor_source", "none")) in ("cv", "yolo"):
                self.owner = "Patrol"
                return BrainDecision(owner="Patrol", request=None, reason="patrol")
            self.owner = "Combat"
            return BrainDecision(
                owner="Combat",
                request=KeyRequest((), COMBAT, 0.2),
                reason="combat:cast_lock",
                combat=CombatDecision(True, None, "cast_lock"),
            )

    engine = _FakeEngine()
    transport = _RecorderTransport()
    service = InputService(transport)
    patrol = Patrol([Waypoint(x=500.0, plat_id=0)], params=_params())
    clock = [10.0]
    runtime = BotRuntime(
        engine,
        service,
        patrol=patrol,
        planner_factory=lambda map_id: PathPlanner(_simple_compiled()),
        brain=_OccludedFrozenBrain(),
        enable_hotkey=False,
        enable_safety=False,
        enable_event=False,
        enable_buff=False,
        enable_override=False,
        enable_guard=False,
        enable_watchdog=False,
        clock=lambda: clock[0],
    )
    runtime._watchdog_params = {
        "enabled": True,
        "occlusion_unstuck": {
            "enabled": True,
            "trigger_sec": 0.5,
            "window_sec": 0.5,
            "move_eps_px": 5.0,
            "action_hold_sec": 0.2,
            "cooldown_sec": 0.5,
            "max_actions": 2,
            "edge_margin_px": 20.0,
        },
    }
    runtime.start()
    try:
        occluded = replace(
            _world(100.0),
            anchor_source="none",
            anchor_lost_sec=0.6,
            cv_miss_reason="glyph_rejected:2",
        )
        engine.snapshot = _snapshot(occluded)
        engine.pulse()
        if runtime._occlusion_unstuck_action != "move_right":  # noqa: SLF001
            raise AssertionError(
                f"无路线持续遮挡应直接短移脱困: action={runtime._occlusion_unstuck_action} "
                f"count={runtime._occlusion_unstuck_count} plan={runtime.navigator.plan}"
            )
        if runtime._waypoint_replans != 0:  # noqa: SLF001
            raise AssertionError("脱困不应依赖重规划计数")
        if transport.pressed != frozenset({"right"}):
            raise AssertionError(f"脱困应下发朝下一航点/平台中心的短移键: {transport.pressed}")
        if runtime._occlusion_unstuck_count != 1:  # noqa: SLF001
            raise AssertionError("首次脱困计数错误")
        diag = dict(runtime._last_anchor_diag)  # noqa: SLF001
        for key in (
            "anchor_source",
            "anchor_lost_sec",
            "cv_miss_reason",
            "occlusion_unstuck_action",
        ):
            if key not in diag:
                raise AssertionError(f"锚点诊断缺少字段 {key}: {diag}")
        if diag["cv_miss_reason"] != "glyph_rejected:2":
            raise AssertionError(f"锚点诊断未带 CV 失配原因: {diag}")
        # 脱困保持期内继续移动，不重复计数。
        clock[0] = 10.1
        engine.pulse()
        if runtime._occlusion_unstuck_count != 1:  # noqa: SLF001
            raise AssertionError("保持期内不应重复计数")
        # 真实视觉锚点恢复：立即清零脱困计数/状态并恢复 Patrol 导航。
        clock[0] = 11.0
        recovered = replace(
            _world(100.0), anchor_source="cv", anchor_lost_sec=0.0
        )
        engine.snapshot = _snapshot(recovered)
        engine.pulse()
        if (
            runtime._occlusion_unstuck_count != 0  # noqa: SLF001
            or runtime._occlusion_unstuck_action != "idle"  # noqa: SLF001
        ):
            raise AssertionError(
                "真实 CV/YOLO 命中应立即清零遮挡计时/计数: "
                f"count={runtime._occlusion_unstuck_count} action={runtime._occlusion_unstuck_action}"
            )
        if runtime.navigator.plan is None:
            raise AssertionError("真实锚点恢复后 Patrol 应正常规划路线")
        # 再次遮挡且已有巡逻路线：优先恢复导航推进路线，而不是继续卡死。
        clock[0] = 11.1
        engine.snapshot = _snapshot(
            replace(
                occluded, anchor_lost_sec=0.6, cv_miss_reason="no_glyph_peak:1"
            )
        )
        engine.pulse()
        if runtime._occlusion_unstuck_action != "resume_navigation":  # noqa: SLF001
            raise AssertionError(
                f"已有路线时应优先恢复导航: {runtime._occlusion_unstuck_action}"
            )
        if runtime._occlusion_unstuck_count != 1:  # noqa: SLF001
            raise AssertionError("恢复导航后计入一次脱困动作")
        if transport.pressed != frozenset({"right"}):
            raise AssertionError(f"恢复导航应正常下发路线方向键: {transport.pressed}")
        # 冷却 + 最大连续次数（直接驱动脱困状态机）。
        world_ns = SimpleNamespace(
            wx=100.0,
            wy=300.0,
            plat_id=0,
            rope_id=None,
            anchor_source="none",
            anchor_lost_sec=1.0,
            cv_miss_reason="glyph_rejected:2",
        )
        clock[0] = 12.0
        active2, _keys2 = runtime._update_occlusion_unstuck(world_ns, 12.0)  # noqa: SLF001
        if not active2 or runtime._occlusion_unstuck_count != 2:  # noqa: SLF001
            raise AssertionError(
                f"冷却后应允许第二次脱困: active={active2} count={runtime._occlusion_unstuck_count}"
            )
        clock[0] = 13.0
        active3, keys3 = runtime._update_occlusion_unstuck(world_ns, 13.0)  # noqa: SLF001
        if active3 or keys3 or runtime._occlusion_unstuck_action != "max_reached":  # noqa: SLF001
            raise AssertionError(
                f"达到最大连续次数后应停止脱困: action={runtime._occlusion_unstuck_action}"
            )
    finally:
        runtime.stop()

    # 无真实锚点占位帧不得触发守卫锁定（即使怪物框命中守卫类）。
    guard = GuardHandler(
        profile={
            "enabled": True,
            "confirm_frames": 1,
            "guards": [
                {
                    "key": "guard_heishan",
                    "display_name": "黑山老妖",
                    "yolo_classes": ["黑山老妖"],
                    "match_keywords": ["黑山老妖"],
                    "priority": 50,
                    "strategy": "kill_priority",
                }
            ],
        }
    )
    guard_world = replace(
        _world(100.0),
        anchor_source="none",
        anchor_lost_sec=2.0,
        monsters=[
            {
                "track_id": 9,
                "cls": 1,
                "name": "黑山老妖",
                "score": 0.9,
                "bbox": (500.0, 300.0, 540.0, 380.0),
                "cx": 520.0,
                "cy": 340.0,
                "dx": 0.0,
                "dy": 0.0,
                "distance": 0.0,
                "obs_ts": 10.0,
                "frame_id": 1,
                "state": "live",
                "attackable": False,
                "gate_reason": "no_player_anchor",
                "player_source": "none",
                "is_guard": True,
                "guard_key": "guard_heishan",
                "guard_priority": 50,
            }
        ],
    )
    gd = guard.update(guard_world, 13.0)
    if gd.active or guard.state != GuardState.IDLE or guard._locked_identity is not None:  # noqa: SLF001
        raise AssertionError(f"无真实锚点不得误锁守卫: {gd} / {guard.state}")
    return "遮挡丢锚 replans=0 触发短移/续导航；真实锚点恢复清零；冷却上限生效且不误锁守卫"


_TESTS = (
    ("patrol_debounce", patrol_arrive_debounce),
    ("patrol_sticky", patrol_platform_sticky),
    ("patrol_skip", patrol_skip_unreachable),
    ("patrol_hotspot", patrol_hotspot_dynamic),
    ("patrol_same_platform_clear", patrol_same_platform_clear_guard),
    ("patrol_edge_guard_step_away", patrol_edge_guard_skips_clear_wait),
    ("runtime_unreachable", runtime_unreachable_does_not_override),
    ("runtime_multi_scc", runtime_multi_scc_scopes_to_reachable),
    ("runtime_handover", runtime_handover_clears_stale_layer),
    ("runtime_light_handover", runtime_light_handover_preserves_route),
    ("runtime_handover_walk_hold", runtime_handover_walk_hold),
    ("runtime_midair", runtime_midair_no_start_waits),
    ("runtime_drop_combat", runtime_drop_walk_keeps_combat),
    ("runtime_airborne_guard", runtime_airborne_reasons_and_launch_guard),
    ("runtime_knockback_action", runtime_knockback_step_action),
    ("runtime_teleport", runtime_teleport_availability),
    ("runtime_teleport_reload", runtime_teleport_reload),
    ("runtime_combat_lock_nav", runtime_combat_action_lock_holds_nav),
    ("runtime_keys", runtime_plans_and_sends_keys),
    ("runtime_startup", runtime_startup_standby),
    ("runtime_standby", runtime_standby_allows_override),
    ("runtime_soft_stop", runtime_soft_stop_allows_override),
    ("runtime_lie_autoclick", runtime_lie_detector_autoclick),
    ("runtime_lie_autoclick_dynamic", runtime_lie_autoclick_dynamic_origin),
    ("runtime_emergency", runtime_emergency_releases_all),
    ("runtime_no_map", runtime_missing_compiled_map),
    ("runtime_record", runtime_records_jsonl),
    ("runtime_route_fail", runtime_route_failure_skips_waypoint),
    ("nav_finish", navigator_clears_plan_on_finish),
    ("nav_rope_grab_timeout", navigator_rope_grab_hard_timeout_replans),
    ("nav_rope_slope_takeoff", navigator_rope_grab_slope_takeoff_height),
    ("nav_rope_dynamic_timeout", navigator_rope_grab_dynamic_timeout),
    ("nav_walk", navigator_walk_skips_align),
    ("nav_walk_stall", navigator_walk_stall_replans),
    ("penalty_clear", runtime_clears_penalty_on_finish),
    ("patrol_config", patrol_config_driven),
    ("waypoints_by_map", waypoints_by_map),
    ("runtime_map_switch", runtime_map_switch_waypoints),
    ("runtime_map_change_paused_resume", runtime_map_change_paused_resume_absorb),
    ("runtime_cross_map", runtime_cross_map_patrol_degradation),
    ("patrol_start", patrol_start_index_generic),
    ("patrol_clear", patrol_platform_clear),
    ("patrol_clear_activity", patrol_clear_activity_timeout),
    ("patrol_hotspot_max_switch", patrol_hotspot_max_switch_distance),
    ("patrol_force_far_no_backtrack", patrol_force_advance_far_monster_no_backtrack),
    ("patrol_engaged_block", patrol_engaged_blocks_cross_platform_advance),
    ("patrol_force_same_platform", patrol_force_advance_stays_on_platform_with_monsters),
    ("runtime_preempt", runtime_preempt_tightening),
    ("runtime_monster_first", runtime_monster_first_priority),
    ("runtime_grab_runup_retry_preempt", runtime_grab_runup_retry_preempt_suppressed),
    ("runtime_grab_runup_rooted", runtime_grab_runup_nav_rooted),
    ("runtime_occlusion_unstuck", runtime_occlusion_unstuck_and_recovery),
    ("runtime_combat_intent", runtime_combat_intent_fields),
    ("runtime_anchor_reset", runtime_resume_resets_anchor_tracking),
    ("runtime_standby_resume_unstuck", runtime_standby_resume_first_frame_no_occlusion_unstuck),
    ("runtime_teleport_no_flicker", runtime_teleport_sequence_survives_anchor_loss_frame),
    ("runtime_anchor_log_quiet", runtime_anchor_recovery_log_quiet),
    ("runtime_hold_gate", runtime_platform_hold_gate),
    ("runtime_walk_tp_suppress", runtime_walk_teleport_suppression),
    ("runtime_drop_reanchor", runtime_drop_reanchor_and_preempt),
    ("patrol_landing_transient", patrol_landing_platform_transient),
    ("runtime_no_dup_plan", runtime_no_same_waypoint_replan),
    ("runtime_done_no_dup", runtime_finished_done_no_duplicate_plan),
    ("runtime_low_mp_warn", runtime_low_mp_warn_no_crash),
    ("runtime_tp_align_guard", runtime_teleport_align_preempt_guard),
    ("runtime_reanchor_lock", runtime_reanchor_hotspot_lock),
    ("runtime_grab_exempt", runtime_grab_lost_knockback_exempt),
    ("runtime_preempt_starvation", runtime_step_preempt_starvation),
    ("runtime_route_combat_suspend", runtime_route_combat_suspend),
    ("runtime_critical_preempt_gate", runtime_critical_preempt_gate),
    ("runtime_tp_align_release_guard", runtime_teleport_align_guard_window),
    ("runtime_tp_failed_fallback", runtime_teleport_failed_burst_fallback),
    ("runtime_state_not_ready_resume", runtime_state_not_ready_auto_resume),
    ("runtime_grab_not_launched_exempt", runtime_grab_not_launched_knockback_exempt),
    ("runtime_down_jump_ban", runtime_down_jump_failure_ban),
    ("memory_isolation", memory_oracle_isolation_scan),
    ("hotkey", hotkey_dry_run),
    ("purity", module_purity),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T3.5 Patrol 与主循环单元测试")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _TESTS:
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
