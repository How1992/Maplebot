"""T5.1 运行时接线自检：Override 租约停手 / 解除后重置导航 / Safety 掌权不驱动导航。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.safety_runtime_self_test

使用假引擎 + 假导航器，不依赖游戏画面与硬件。
"""

from __future__ import annotations

import json
import sys
import tempfile
import time

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.event import EventManager, load_event_params
from brain.patrol import Patrol, Waypoint
from brain.reconnect import ReconnectGuard, load_reconnect_params
from brain.safety import Safety, load_safety_params
from contracts import (
    NAV,
    ObservationPacket,
    RoutePlan,
    RouteStep,
    StatusBar,
    UIStateSnapshot,
    WorldState,
)
from input.input_service import InputService
from input.transport import Transport
from motion.navigator import NavResult
from runtime import BotRuntime

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"
_EVENT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "event_profile.json"


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _Transport(Transport):
    def __init__(self) -> None:
        self.pressed = frozenset()

    def keyboard(self, keys) -> None:
        self.pressed = frozenset(keys)

    def mouse_move(self, dx: int, dy: int) -> None:
        pass

    def click(self, button: str = "left", count: int = 1) -> None:
        pass

    def key_up_all(self) -> None:
        self.pressed = frozenset()

    def close(self) -> None:
        self.key_up_all()


class _FakeEngine:
    def __init__(self, snapshot: UIStateSnapshot) -> None:
        self.snapshot = snapshot
        self.hooks = []

    def add_tick_hook(self, hook) -> None:
        self.hooks.append(hook)

    def latest_snapshot(self) -> UIStateSnapshot:
        return self.snapshot


class _FakeNavigator:
    def __init__(self) -> None:
        self.state = "IDLE"
        self.plan: RoutePlan | None = None
        self.updates = 0
        self.reset_count = 0
        self._params = {"key_ttl_sec": 0.2}

    def reset(self) -> None:
        self.plan = None
        self.state = "IDLE"

    def reset_transient_state_on_resume(self, now: float) -> None:
        self.reset_count += 1
        self.plan = None
        self.state = "IDLE"

    def update(self, world: WorldState, dt: float) -> NavResult:
        self.updates += 1
        return NavResult("IDLE", (), 0, 0)

    def result(self) -> NavResult:
        return NavResult("IDLE", (), 0, 0)

    def current_step(self) -> RouteStep | None:
        return None

    def set_plan(self, plan: RoutePlan | None) -> None:
        self.plan = plan


class _FakePlanner:
    map_id = None

    def plan(self, world: WorldState, target) -> RoutePlan:
        step = RouteStep(
            action="WALK",
            src_plat_id=world.plat_id,
            dst_plat_id=world.plat_id,
            src_x=world.wx,
            src_y=world.wy,
            dst_x=float(target[0]),
            dst_y=float(target[1]),
        )
        return RoutePlan([step])

    def plan_to_plat(self, world: WorldState, plat_id, x: float) -> RoutePlan:
        return self.plan(world, (x, world.wy))


class _StubCombat:
    def reset(self) -> None:
        pass


def _snapshot(world: WorldState, ready: bool = True) -> UIStateSnapshot:
    return UIStateSnapshot(
        ts=0.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=world,
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=None,
        ready=ready,
    )


def _world(bar: StatusBar | None) -> WorldState:
    return WorldState(
        wx=0.0,
        wy=300.0,
        vx=0.0,
        vy=0.0,
        eff_x=0.0,
        plat_id=1,
        rope_id=None,
        status_bar=bar,
    )


def _bar(hp: float | None, mp: float | None, *, occluded: bool = False) -> StatusBar:
    return StatusBar(
        ts=0.0,
        hp_pct=hp,
        mp_pct=mp,
        available=not occluded and hp is not None,
        occluded=occluded,
        source="hsv",
    )


def _runtime(world: WorldState, *, brain: Brain | None = None):
    clock = _Clock()
    engine = _FakeEngine(_snapshot(world))
    navigator = _FakeNavigator()
    service = InputService(_Transport(), press_delay=(0.0, 0.0))
    runtime = BotRuntime(
        engine,
        service,
        patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
        navigator=navigator,
        planner_factory=lambda map_id: _FakePlanner(),
        brain=brain,
        enable_combat=False,
        enable_safety=False,
        enable_override=False,
        enable_hotkey=False,
        clock=clock,
    )
    runtime._paused = False  # 单测直接驱动 tick，不启动引擎线程
    return runtime, navigator, service, clock


def override_lease_stops_bot_and_resets_on_resume() -> str:
    runtime, navigator, service, _ = _runtime(_world(_bar(80.0, 80.0)))
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    try:
        runtime._running = True
        runtime.arbiter.acquire_override(1.0)
        runtime._tick(packet)
        if navigator.updates != 0:
            raise AssertionError("接管期间不得驱动 Navigator")
        if navigator.reset_count != 1:
            raise AssertionError(f"接管开始应重置导航瞬态: {navigator.reset_count}")
        if runtime.control_state()[0] != "Override":
            raise AssertionError(f"顶栏掌权者应为 Override: {runtime.control_state()}")

        runtime.arbiter.release_override()
        runtime._tick(packet)
        if navigator.reset_count != 2:
            raise AssertionError(f"接管结束应再次重置导航瞬态: {navigator.reset_count}")
        if navigator.updates != 1:
            raise AssertionError("接管结束后应恢复控制")
        if service.get_pressed_keys():
            raise AssertionError("接管结束不应残留按键")
        return f"resets={navigator.reset_count}, resumed_updates={navigator.updates}"
    finally:
        runtime.stop()


def safety_stop_blocks_navigator_and_hands_back() -> str:
    params = load_safety_params(_PROFILE)
    params.update(
        status_occluded_grace_sec=0.8,
        hp_potion_pct=0.0,
        mp_potion_pct=0.0,
        dead_confirm_sec=1.0,
    )
    safety = Safety(params=params)
    brain = Brain(
        combat=_StubCombat(),
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": False,
                "combat_enabled": False,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
    )
    hidden = _world(_bar(None, None, occluded=True))
    runtime, navigator, _, clock = _runtime(hidden, brain=brain)
    runtime._engine.snapshot = _snapshot(hidden)
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    try:
        runtime._running = True
        clock.value = 0.0
        runtime._tick(packet)
        clock.value = 0.9
        runtime._tick(packet)
        if runtime.control_state()[0] != "Safety":
            raise AssertionError(f"遮挡超宽限应 Safety 掌权: {runtime.control_state()}")
        updates_at_stop = navigator.updates
        clock.value = 1.0
        runtime._tick(packet)
        if navigator.updates != updates_at_stop:
            raise AssertionError("Safety 停手期间不得驱动 Navigator")

        visible = _world(_bar(80.0, 80.0))
        runtime._engine.snapshot = _snapshot(visible)
        clock.value = 1.2
        runtime._tick(packet)
        if runtime.control_state()[0] != "Patrol":
            raise AssertionError("状态栏恢复后应交还 Patrol")
        if navigator.reset_count < 1:
            raise AssertionError("交还控制权必须重置导航瞬态")
        return f"safety_stop_updates={updates_at_stop}, handover_resets={navigator.reset_count}"
    finally:
        runtime.stop()


def potion_request_reaches_arbiter_without_ownership_change() -> str:
    params = load_safety_params(_PROFILE)
    params.update(hp_potion_pct=60.0, mp_potion_pct=0.0, potion_confirm_sec=0.0)
    safety = Safety(params=params)
    brain = Brain(
        combat=_StubCombat(),
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": False,
                "combat_enabled": False,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
    )
    runtime, navigator, _, clock = _runtime(_world(_bar(50.0, 80.0)), brain=brain)
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    try:
        runtime._running = True
        clock.value = 0.0
        runtime._tick(packet)
        if runtime.control_state()[0] != "Patrol":
            raise AssertionError("吃药不得改变掌权者")
        if runtime.arbiter.desired_keys != frozenset({str(params["hp_potion_key"])}):
            raise AssertionError(f"吃药键未按 SAFETY 下发: {runtime.arbiter.desired_keys}")
        return (
            f"safety_request -> desired_keys={runtime.arbiter.desired_keys}, owner=Patrol"
        )
    finally:
        runtime.stop()


def _reconnect_params() -> dict:
    params = load_reconnect_params(_PROFILE)
    params.update(
        enabled=True,
        confirm_frames=2,
        auto_reconnect=True,
        stop_hold_sec=0.1,
        clear_confirm_frames=3,
        finish_hold_sec=0.5,
        finish_timeout_sec=5.0,
        resume_after_fail=True,
        map_ready_required=False,
        key_ttl_sec=0.2,
        ttl_pad_sec=0.02,
    )
    params["steps"] = [
        {"name": "press", "keys": ("enter",), "hold_sec": 0.05, "wait_sec": 0.2, "timeout_sec": 1.0},
        {"name": "wait", "keys": (), "hold_sec": 0.0, "wait_sec": 0.2, "timeout_sec": 1.0},
    ]
    return params


def reconnect_blocks_navigator_and_resets_on_handback() -> str:
    guard = ReconnectGuard(params=_reconnect_params())
    safety = Safety(params=load_safety_params(_PROFILE), reconnect=guard)
    brain = Brain(
        combat=_StubCombat(),
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": False,
                "combat_enabled": False,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
    )
    alert_world = _world(None)
    alert_world.alerts = ("disconnected",)
    clean_world = _world(None)
    runtime, navigator, _, clock = _runtime(alert_world, brain=brain)
    runtime._engine.snapshot = _snapshot(alert_world)
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    try:
        runtime._running = True
        clock.value = 0.0
        runtime._tick(packet)
        clock.value = 0.01
        runtime._tick(packet)
        if runtime.control_state()[0] != "Safety":
            raise AssertionError(f"重连确认后应 Safety 掌权: {runtime.control_state()}")
        updates_active = navigator.updates

        clock.value = 0.12
        runtime._tick(packet)
        if runtime.arbiter.desired_keys != frozenset({"enter"}):
            raise AssertionError(f"登录按键未经仲裁器下发: {runtime.arbiter.desired_keys}")
        for moment in (0.18, 0.38, 0.59):
            clock.value = moment
            runtime._tick(packet)
        if navigator.updates != updates_active:
            raise AssertionError("重连步骤期间不得驱动 Navigator")

        runtime._engine.snapshot = _snapshot(clean_world)
        for moment in (0.60, 0.62, 0.64):
            clock.value = moment
            runtime._tick(packet)
        clock.value = 1.10
        runtime._tick(packet)
        if runtime.control_state()[0] != "Patrol":
            raise AssertionError(f"重连完成应交还 Patrol: {runtime.control_state()}")
        if navigator.reset_count < 1:
            raise AssertionError("交还控制权必须重置导航瞬态")
        return f"reconnect_updates={updates_active}, handover_resets={navigator.reset_count}"
    finally:
        runtime.stop()


def _event_params() -> dict:
    params = load_event_params(_EVENT_PROFILE)
    params["enabled"] = True
    params["red_dot"].update(
        enabled=True,
        radius_x_px=100.0,
        radius_y_px=80.0,
        trigger_sec=0.2,
        pause_sec=0.3,
        cooldown_sec=0.5,
        action="pause",
    )
    params["rune"]["enabled"] = False
    params["drops"]["enabled"] = False
    return params


def event_blocks_navigator_and_resets_on_handback() -> str:
    event = EventManager(params=_event_params())
    brain = Brain(
        combat=_StubCombat(),
        profile={
            "brain": {
                "safety_enabled": False,
                "event_enabled": True,
                "combat_enabled": False,
                "handover_reset_nav": True,
            }
        },
        event=event,
    )
    near = _world(None)
    near.red_dots = ((50.0, 300.0),)
    runtime, navigator, _, clock = _runtime(near, brain=brain)
    runtime._engine.snapshot = _snapshot(near)
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    try:
        runtime._running = True
        clock.value = 0.0
        runtime._tick(packet)
        clock.value = 0.1
        runtime._tick(packet)
        clock.value = 0.25
        runtime._tick(packet)
        if runtime.control_state()[0] != "Event":
            raise AssertionError(f"红点停留超时应由 Event 掌权: {runtime.control_state()}")
        updates_active = navigator.updates
        clock.value = 0.3
        runtime._tick(packet)
        if navigator.updates != updates_active:
            raise AssertionError("Event 停手期间不得驱动 Navigator")

        clean = _world(None)
        runtime._engine.snapshot = _snapshot(clean)
        clock.value = 0.6
        runtime._tick(packet)
        if runtime.control_state()[0] != "Patrol":
            raise AssertionError(f"红点停手结束应交还 Patrol: {runtime.control_state()}")
        if navigator.reset_count < 1:
            raise AssertionError("Event 交还必须重置导航瞬态")
        return f"event_updates={updates_active}, handover_resets={navigator.reset_count}"
    finally:
        runtime.stop()


def _watchdog_profile(path: Path, heartbeat: dict) -> Path:
    payload = {
        "enabled": True,
        "key_ttl_sec": 0.2,
        "ttl_pad_sec": 0.02,
        "soft_stuck": {"enabled": False},
        "zero_kill": {"enabled": False},
        "heartbeat": heartbeat,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def state_not_ready_triggers_safe_stop() -> str:
    clock = _Clock()
    with tempfile.TemporaryDirectory() as tmp:
        profile = _watchdog_profile(
            Path(tmp) / "watchdog.json",
            {
                "enabled": True,
                "tick_stall_sec": 10.0,
                "startup_grace_sec": 10.0,
                "check_interval_sec": 1.0,
                "state_not_ready_sec": 0.2,
            },
        )
        engine = _FakeEngine(_snapshot(_world(None), ready=False))
        navigator = _FakeNavigator()
        service = InputService(_Transport(), press_delay=(0.0, 0.0))
        runtime = BotRuntime(
            engine,
            service,
            patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
            navigator=navigator,
            planner_factory=lambda map_id: _FakePlanner(),
            enable_combat=False,
            enable_safety=False,
            enable_event=False,
            enable_override=False,
            enable_hotkey=False,
            watchdog_profile_path=profile,
            clock=clock,
        )
        runtime._running = True
        packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
        try:
            clock.value = 0.0
            runtime._tick(packet)
            clock.value = 0.3
            runtime._tick(packet)
            if not runtime.paused:
                raise AssertionError("state_not_ready 超时应安全停机")
            if "state_not_ready" not in runtime.last_error:
                raise AssertionError(f"停机原因错误: {runtime.last_error}")
            return f"paused={runtime.paused} reason={runtime.last_error}"
        finally:
            runtime.stop()


def heartbeat_stall_triggers_safe_stop() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        profile = _watchdog_profile(
            Path(tmp) / "watchdog.json",
            {
                "enabled": True,
                "tick_stall_sec": 0.05,
                "startup_grace_sec": 0.05,
                "check_interval_sec": 0.02,
                "state_not_ready_sec": 10.0,
            },
        )
        engine = _FakeEngine(_snapshot(_world(None), ready=True))
        service = InputService(_Transport(), press_delay=(0.0, 0.0))
        runtime = BotRuntime(
            engine,
            service,
            patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
            navigator=_FakeNavigator(),
            planner_factory=lambda map_id: _FakePlanner(),
            enable_combat=False,
            enable_safety=False,
            enable_event=False,
            enable_override=False,
            enable_hotkey=False,
            watchdog_profile_path=profile,
        )
        try:
            runtime.start()
            # 不调用 tick：模拟取帧/感知链路卡死。
            time.sleep(0.2)
            if not runtime.paused:
                raise AssertionError("心跳超时应安全停机")
            if "perception_stall" not in runtime.last_error:
                raise AssertionError(f"停机原因错误: {runtime.last_error}")
            return f"paused={runtime.paused} reason={runtime.last_error}"
        finally:
            runtime.stop()


def no_combat_still_runs_safety() -> str:
    """--no-combat 只跑图时，Safety 仍必须由 Brain 调度。"""
    clock = _Clock()
    hidden = _world(_bar(None, None, occluded=True))
    engine = _FakeEngine(_snapshot(hidden))
    navigator = _FakeNavigator()
    service = InputService(_Transport(), press_delay=(0.0, 0.0))
    runtime = BotRuntime(
        engine,
        service,
        patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
        navigator=navigator,
        planner_factory=lambda map_id: _FakePlanner(),
        enable_combat=False,
        enable_safety=True,
        enable_override=False,
        enable_hotkey=False,
        safety_profile_path=_PROFILE,
        clock=clock,
    )
    runtime._running = True
    packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
    try:
        if runtime.brain is None:
            raise AssertionError("--no-combat 时 Brain 仍应存在以调度 Safety")
        clock.value = 0.0
        runtime._tick(packet)
        clock.value = 0.9
        runtime._tick(packet)
        if runtime.control_state()[0] != "Safety":
            raise AssertionError(f"纯跑图模式 Safety 未生效: {runtime.control_state()}")
        return "owner=Safety with combat disabled"
    finally:
        runtime.stop()


_TESTS = (
    ("override_lease_stops_bot_and_resets_on_resume", override_lease_stops_bot_and_resets_on_resume),
    ("safety_stop_blocks_navigator_and_hands_back", safety_stop_blocks_navigator_and_hands_back),
    ("potion_request_reaches_arbiter_without_ownership_change", potion_request_reaches_arbiter_without_ownership_change),
    ("reconnect_blocks_navigator_and_resets_on_handback", reconnect_blocks_navigator_and_resets_on_handback),
    ("event_blocks_navigator_and_resets_on_handback", event_blocks_navigator_and_resets_on_handback),
    ("state_not_ready_triggers_safe_stop", state_not_ready_triggers_safe_stop),
    ("heartbeat_stall_triggers_safe_stop", heartbeat_stall_triggers_safe_stop),
    ("no_combat_still_runs_safety", no_combat_still_runs_safety),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.1 运行时接线自检")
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
            print(f"[FAIL] {name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
