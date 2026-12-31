"""T6.1/T6.2/T6.3 控制面板、指令通道、物理标定与 Buff/击退自检。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.panel_self_test

覆盖：
1. CommandInbox 线程安全、有界丢旧、顺序 drain；
2. 配置原子读写（航点 / 禁用边 / 硬件）；
3. PathPlanner 禁用边后不再走该边；
4. BotRuntime 指令消费（暂停/恢复/热重载/清惩罚/测键），且恢复能穿透暂停；
5. 右侧 Tab 离屏构建、航点/禁用边落盘与指令投递；
6. HudWindow 挂载面板与省流开关（关闭后不再拉帧）。
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import json

from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6 import QtCore, QtWidgets

from brain.brain import BrainDecision
from brain.buff import DEFAULT_PROFILE_PATH as DEFAULT_BUFF_PROFILE_PATH
from brain.buff import BuffCast, BuffManager, load_buff_profile
from brain.combat import CombatDecision
from brain.patrol import Patrol, Waypoint
from contracts import (
    COMBAT,
    KeyRequest,
    ObservationPacket,
    RoutePlan,
    RouteStep,
    UIStateSnapshot,
    WorldState,
)
from input.input_service import InputService
from input.transport import Transport
from motion.navigator import NavResult
from motion.knockback import KnockbackGuard, load_knockback_params
from planner.map_compiler import load_compiled
from planner.path_planner import PathPlanner, edge_key
from perception.capture_source import CaptureSource
from engine import PerceptionEngine
from runtime import BotRuntime
from ui_tools.calibration import CalibrationSession, load_calibration_params
from ui_tools.commands import CommandInbox
from ui_tools.config_io import (
    load_edge_blacklist,
    load_guard_profile_ui,
    load_hardware_profile,
    load_map_waypoints,
    read_json,
    save_edge_blacklist,
    save_guard_profile,
    save_hardware_profile,
    save_map_waypoints,
    save_physics_profile,
)
from ui_tools.control_panel import ControlPanel
from ui_tools.hud import HudWindow
from world.platform import Platform, PlatformMap

_ROOT = Path(__file__).resolve().parent.parent
_COMPILED = _ROOT / "data" / "compiled" / "100000203.json"
_MAP_ID = 100000203


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _CharacterSim:
    """合成角色运动：用于不依赖游戏实机的标定状态机测试。"""

    def __init__(
        self,
        *,
        x: float = 1000.0,
        y: float = 200.0,
        vx: float = 125.0,
        lag: float = 0.08,
        gravity: float = 2000.0,
        jump_speed: float = 555.0,
    ) -> None:
        self.x = float(x)
        self.y = float(y)
        self.base_y = float(y)
        self.vx = float(vx)
        self.lag = float(lag)
        self.gravity = float(gravity)
        self.jump_speed = float(jump_speed)
        self.t = 0.0
        self.press_t: float | None = None
        self.direction = 0
        self.in_air = False
        self.vy = 0.0

    def step(self, keys, dt: float) -> None:
        key = next((item for item in keys if item in ("left", "right")), None)
        if key is None:
            self.press_t = None
            self.direction = 0
        else:
            direction = 1 if key == "right" else -1
            if self.press_t is None or self.direction != direction:
                self.press_t = self.t
                self.direction = direction
            if self.t - self.press_t >= self.lag:
                self.x += direction * self.vx * dt
        if "alt" in keys and not self.in_air:
            self.in_air = True
            self.vy = -self.jump_speed
        if self.in_air:
            self.y += self.vy * dt
            self.vy += self.gravity * dt
            if self.y >= self.base_y:
                self.y = self.base_y
                self.in_air = False
                self.vy = 0.0


class _FakeCaptureSource(CaptureSource):
    def get_frame(self):
        return None

    def close(self) -> None:
        pass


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
    def __init__(self, snapshot: UIStateSnapshot, topology_map: PlatformMap | None = None) -> None:
        self.snapshot = snapshot
        self.topology_map = topology_map
        self.bound: list[int | None] = []
        self.physics_reloads: list = []

    def add_tick_hook(self, hook) -> None:
        pass

    def latest_snapshot(self) -> UIStateSnapshot:
        return self.snapshot

    def topology(self, map_id: int | None) -> PlatformMap | None:
        return self.topology_map

    def bind_map(self, map_id: int | None) -> None:
        self.bound.append(map_id)

    def reload_physics(self, profile_path=None) -> None:
        self.physics_reloads.append(profile_path)


class _FakeNavigator:
    def __init__(self) -> None:
        self.state = "IDLE"
        self.plan: RoutePlan | None = None
        self._params = {"key_ttl_sec": 0.2}
        self.reset_count = 0
        self.transient_resets = 0

    def reset(self) -> None:
        self.reset_count += 1
        self.plan = None
        self.state = "IDLE"

    def reset_transient_state_on_resume(self, now: float) -> None:
        self.transient_resets += 1
        self.reset()

    def update(self, world: WorldState, dt: float) -> NavResult:
        return NavResult("IDLE", (), 0, 0)

    def result(self) -> NavResult:
        return NavResult("IDLE", (), 0, 0)

    def current_step(self) -> RouteStep | None:
        return None

    def set_plan(self, plan: RoutePlan | None) -> None:
        self.plan = plan


class _BoomNavigator(_FakeNavigator):
    """模拟主循环里真实发生的异常，用于验证异常详情不会丢失。"""

    def update(self, world: WorldState, dt: float) -> NavResult:
        raise RuntimeError("boom")


class _CombatBrain:
    """只走 Combat 交棒路径的假 Brain，验证 runtime 不误读 BrainDecision 字段。"""

    owner = "Combat"
    handover_count = 0
    handover_resets_nav = True

    def __init__(self) -> None:
        self.resets = 0

    def update(
        self,
        world: WorldState,
        now: float,
        dt: float = 0.0,
        *,
        nav_state: str = "",
        nav_busy: bool = False,
    ) -> BrainDecision:
        combat = CombatDecision(
            True,
            KeyRequest(("ctrl",), COMBAT, 0.15),
            "test",
            skill="normal_attack",
        )
        return BrainDecision(
            owner="Combat",
            request=combat.request,
            reason="combat:test",
            combat=combat,
        )

    def reset(self) -> None:
        self.resets += 1


class _PatrolBrain:
    """恒 Patrol 的假 Brain，用于 Buff/击退 runtime 路径测试。"""

    owner = "Patrol"
    handover_count = 0
    handover_resets_nav = True
    buff = None

    def update(
        self,
        world: WorldState,
        now: float,
        dt: float = 0.0,
        *,
        nav_state: str = "",
        nav_busy: bool = False,
    ) -> BrainDecision:
        return BrainDecision(owner="Patrol", request=None, reason="patrol")

    def reset(self) -> None:
        pass

    def set_buff(self, buff) -> None:
        self.buff = buff


class _BuffBrain(_PatrolBrain):
    """在 Patrol 结果里附带 BuffCast，或切换到 Combat 模拟抢占。"""

    def __init__(self, manager: BuffManager) -> None:
        self.buff = manager
        self.mode = "buff"

    def update(
        self,
        world: WorldState,
        now: float,
        dt: float = 0.0,
        *,
        nav_state: str = "",
        nav_busy: bool = False,
    ) -> BrainDecision:
        if self.mode == "combat":
            combat = CombatDecision(
                True, KeyRequest(("ctrl",), COMBAT, 0.15), "test", skill="normal_attack"
            )
            return BrainDecision(
                owner="Combat", request=combat.request, reason="combat:test", combat=combat
            )
        cast = self.buff.update(world, now, nav_state) if self.buff is not None else None
        return BrainDecision(owner="Patrol", request=None, reason="patrol", buff=cast)


class _FakePlanner:
    map_id = _MAP_ID

    def __init__(self) -> None:
        self.disabled: set[tuple] = set()
        self.reset_count = 0
        self.penalties_map: dict[tuple, int] = {("WALK", 1, 2, None): 2}

    def plan(self, world: WorldState, target) -> RoutePlan:
        return RoutePlan(
            [
                RouteStep(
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

    def plan_to_plat(self, world: WorldState, plat_id: int, x: float) -> RoutePlan:
        return self.plan(world, (x, world.wy))

    def note_failure(self, step) -> None:
        pass

    def note_success(self, step) -> None:
        pass

    def set_disabled_edges(self, keys) -> int:
        self.disabled = set(keys)
        return len(self.disabled)

    def reset_penalties(self) -> None:
        self.reset_count += 1
        self.penalties_map.clear()

    def penalties(self) -> dict:
        return dict(self.penalties_map)


def _snapshot(map_id: int | None = _MAP_ID) -> UIStateSnapshot:
    return UIStateSnapshot(
        ts=0.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(100.0, 200.0, 0.0, 0.0, 100.0, 1, None),
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=map_id,
        ready=True,
    )


def _calibration_snapshot() -> UIStateSnapshot:
    return UIStateSnapshot(
        ts=0.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(1000.0, 200.0, 0.0, 0.0, 1000.0, 1, None),
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=_MAP_ID,
        ready=True,
        measurement_step_px=16.0,
    )


def _calibration_platform_map() -> PlatformMap:
    platform = Platform(
        1,
        ((0.0, 200.0, 2000.0, 200.0),),
        0.0,
        2000.0,
        200.0,
        200.0,
    )
    return PlatformMap(_MAP_ID, [platform], [])


def _fast_calibration_params() -> dict:
    params = load_calibration_params()
    params["walk"].update(
        trials=2,
        min_success_trials=1,
        hold_sec=0.5,
        baseline_sec=0.2,
        settle_sec=0.1,
        tail_sec=0.2,
        min_hold_sec=0.3,
    )
    params["jump"].update(
        trials=2,
        min_success_trials=2,
        baseline_sec=0.2,
        hold_sec=0.05,
        max_air_sec=0.8,
        tail_sec=0.1,
    )
    return params


def _buff_profile(
    *,
    enabled: bool = True,
    interval_sec: float = 0.2,
    retry_delay_sec: float = 1.0,
    stable_frames: int = 1,
    guard_sec: float = 0.2,
    knockback_stable_frames: int = 2,
) -> dict:
    profile = json.loads(json.dumps(load_buff_profile()))
    profile["enabled"] = enabled
    profile["retry_delay_sec"] = retry_delay_sec
    profile["min_gap_sec"] = 0.05
    profile["window"]["stable_frames"] = stable_frames
    profile["window"]["max_vx_px"] = 30.0
    profile["window"]["max_vy_px"] = 30.0
    profile["buffs"] = [
        {
            "name": "test_buff",
            "keys": ["f1"],
            "interval_sec": interval_sec,
            "first_delay_sec": 0.0,
            "press_sec": 0.05,
            "cast_lock_sec": 0.1,
            "enabled": True,
        }
    ]
    profile["knockback"]["enabled"] = True
    profile["knockback"]["guard_sec"] = guard_sec
    profile["knockback"]["stable_frames"] = knockback_stable_frames
    profile["knockback"]["vx_spike_px"] = 260.0
    profile["knockback"]["vy_spike_px"] = 220.0
    profile["knockback"]["max_step_px"] = 80.0
    profile["knockback"]["stable_vx_px"] = 40.0
    profile["knockback"]["stable_vy_px"] = 40.0
    return profile


def _world_snapshot(
    *,
    wx: float = 1000.0,
    wy: float = 200.0,
    vx: float = 0.0,
    vy: float = 0.0,
    plat_id: int | None = 1,
    rope_id: int | None = None,
) -> UIStateSnapshot:
    base = _snapshot()
    return replace(
        base,
        ready=True,
        map_id=_MAP_ID,
        measurement_step_px=16.0,
        world=WorldState(wx, wy, vx, vy, wx, plat_id, rope_id),
    )


def _runtime(tmp: Path, *, clock: _Clock | None = None):
    clock = clock or _Clock()
    engine = _FakeEngine(_snapshot())
    navigator = _FakeNavigator()
    transport = _Transport()
    service = InputService(transport, press_delay=(0.0, 0.0))
    inbox = CommandInbox()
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
        command_inbox=inbox,
        edge_blacklist_path=tmp / "edge_blacklist.json",
        waypoint_path=tmp / "waypoints.json",
        clock=clock,
    )
    runtime._running = True
    return runtime, inbox, transport, navigator, clock, engine


# ---------------------------------------------------------------------------
# 1. CommandInbox
# ---------------------------------------------------------------------------


def command_inbox_thread_safe() -> str:
    inbox = CommandInbox(maxlen=4)
    dropped = sum(1 for index in range(6) if not inbox.post("noop", {"index": index}, ts=0.0))
    if dropped != 2 or inbox.stats()["dropped"] != 2:
        raise AssertionError(f"有界队列应丢最旧 2 条: {inbox.stats()}")
    drained = inbox.drain()
    if [item.payload["index"] for item in drained] != [2, 3, 4, 5]:
        raise AssertionError("drain 顺序错误")

    big = CommandInbox(maxlen=1000)
    workers = [
        threading.Thread(target=lambda: [big.post("noop", {"t": 1}) for _ in range(100)])
        for _ in range(4)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if len(big.drain()) != 400:
        raise AssertionError(f"并发投递丢指令: {big.stats()}")
    if big.drain():
        raise AssertionError("drain 后应为空")
    return "有界丢旧=2、并发 4x100 全收、顺序稳定"


# ---------------------------------------------------------------------------
# 2. 配置原子读写
# ---------------------------------------------------------------------------


def config_roundtrip() -> str:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        waypoint_path = root / "waypoints.json"
        waypoint_path.write_text(
            '{"_comment":"keep","maps":{"1":{"name":"a","waypoints":[{"x":1,"plat_id":1}]}}}',
            encoding="utf-8",
        )
        save_map_waypoints(
            _MAP_ID,
            [{"x": 10, "plat_id": 2, "label": "入口"}, {"x": 20, "plat_id": 2}],
            waypoint_path,
        )
        payload = read_json(waypoint_path, {})
        if payload.get("_comment") != "keep" or "1" not in payload.get("maps", {}):
            raise AssertionError("保存航点破坏了其它地图或文件头")
        loaded = load_map_waypoints(_MAP_ID, waypoint_path)
        if len(loaded) != 2 or loaded[0]["label"] != "入口":
            raise AssertionError(f"航点读回错误: {loaded}")

        blacklist_path = root / "edge_blacklist.json"
        save_edge_blacklist(_MAP_ID, {("WALK", 3, 4, None), ("JUMP", 5, 6, None)}, blacklist_path)
        keys = load_edge_blacklist(_MAP_ID, blacklist_path)
        if keys != {("WALK", 3, 4, None), ("JUMP", 5, 6, None)}:
            raise AssertionError(f"禁用边读回错误: {keys}")
        save_edge_blacklist(_MAP_ID, set(), blacklist_path)
        if load_edge_blacklist(_MAP_ID, blacklist_path):
            raise AssertionError("清空禁用边未生效")

        hardware_path = root / "hardware_profile.json"
        save_hardware_profile(
            {"transport": "sendinput", "port": "COM9", "baudrate": 57600, "dry_run": True},
            hardware_path,
        )
        hardware = load_hardware_profile(hardware_path)
        if hardware["transport"] != "sendinput" or hardware["port"] != "COM9":
            raise AssertionError(f"硬件配置读回错误: {hardware}")

        physics_path = root / "physics_profile.json"
        physics_path.write_text(
            json.dumps(
                {
                    "walk_speed": 100.0,
                    "obs_lag": 0.2,
                    "feet_offset": 56,
                    "uncalibrated": True,
                    "compiler": {"jump_penalty_px": 180},
                    "navigator": {"watchdog_sec": 0.9},
                }
            ),
            encoding="utf-8",
        )
        save_physics_profile(
            {
                "walk_speed": 126.4,
                "obs_lag": 0.101,
                "gravity": 2035.0,
                "jump_vy0": -577.0,
                "safe_margin": 25.3,
                "feet_offset": 57,
                "measurement_step_px": 16.07,
            },
            physics_path,
        )
        physics = read_json(physics_path, {})
        if physics["walk_speed"] != 126.4 or physics["feet_offset"] != 57:
            raise AssertionError(f"物理标定写入错误: {physics}")
        if physics.get("compiler") != {"jump_penalty_px": 180}:
            raise AssertionError("物理写入破坏了 compiler 段")
        if physics.get("navigator") != {"watchdog_sec": 0.9} or physics["uncalibrated"] is not False:
            raise AssertionError("物理写入破坏了 navigator 段或未清除 uncalibrated")

        bad = root / "bad.json"
        bad.write_text("{broken", encoding="utf-8")
        if read_json(bad, {"fallback": True}) != {"fallback": True}:
            raise AssertionError("损坏 JSON 应返回默认值")
    return "航点保留其它地图、禁用边增删、硬件配置、坏 JSON 降级"


# ---------------------------------------------------------------------------
# 3. PathPlanner 禁用边
# ---------------------------------------------------------------------------


def planner_blacklist() -> str:
    if not _COMPILED.exists():
        raise AssertionError(f"缺少编译产物: {_COMPILED}")
    compiled = load_compiled(_COMPILED)
    planner = PathPlanner(compiled)
    platforms = compiled.main_platforms()
    if len(platforms) < 2:
        raise AssertionError("测试地图主平台不足")
    start = platforms[0]
    world = WorldState(
        wx=(start.x_min + start.x_max) / 2.0,
        wy=start.surface_y_at((start.x_min + start.x_max) / 2.0),
        vx=0.0,
        vy=0.0,
        eff_x=(start.x_min + start.x_max) / 2.0,
        plat_id=start.plat_id,
        rope_id=None,
    )
    compiled_keys = {edge_key(edge) for edge in compiled.edges}
    target_key = None
    goal = None
    for platform in platforms[1:]:
        plan = planner.plan_to_plat(world, platform.plat_id, (platform.x_min + platform.x_max) / 2.0)
        hit = next((edge_key(step) for step in plan.steps if edge_key(step) in compiled_keys), None)
        if hit is not None:
            target_key, goal = hit, platform
            break
    if target_key is None or goal is None:
        raise AssertionError("找不到包含编译边的可达目标")

    planner.disable_edge(target_key)
    replanned = planner.plan_to_plat(world, goal.plat_id, (goal.x_min + goal.x_max) / 2.0)
    used = {edge_key(step) for step in replanned.steps}
    if target_key in used:
        raise AssertionError(f"禁用后仍走了该边: {target_key}")
    planner.clear_disabled_edges()
    if planner.disabled_edges():
        raise AssertionError("clear_disabled_edges 未清空")
    return f"禁用 {target_key} 后绕行/不可达，未再使用"


# ---------------------------------------------------------------------------
# 4. BotRuntime 指令消费
# ---------------------------------------------------------------------------


def runtime_commands() -> str:
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        save_map_waypoints(_MAP_ID, [{"x": 1, "plat_id": 1}, {"x": 2, "plat_id": 1}], tmp / "waypoints.json")
        save_edge_blacklist(_MAP_ID, {("WALK", 1, 2, None)}, tmp / "edge_blacklist.json")
        runtime, inbox, transport, navigator, clock, engine = _runtime(tmp)
        packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
        try:
            # 暂停后仍要能收到 resume：指令消费必须先于 _paused 早退。
            inbox.post("pause", {"reason": "test"})
            runtime.tick(packet, None)
            if not runtime.paused or transport.pressed:
                raise AssertionError(f"暂停失败 paused={runtime.paused} keys={transport.pressed}")
            if runtime.control_state()[0] != "Emergency":
                raise AssertionError("暂停态顶栏应显示 Emergency")

            # 暂停中也要能测键：窗口内临时解开仲裁器暂停，结束后恢复。
            inbox.post("test_keys", {"keys": ["left"], "hold_sec": 0.2})
            runtime.tick(packet, None)
            if transport.pressed != frozenset({"left"}):
                raise AssertionError(f"暂停中测键未按下: {transport.pressed}")
            if not runtime.paused:
                raise AssertionError("测键不得改变 runtime 暂停状态")
            clock.value += 0.3
            runtime.tick(packet, None)
            if transport.pressed:
                raise AssertionError(f"暂停中测键未全松: {transport.pressed}")
            if not runtime.paused:
                raise AssertionError("测键结束后 runtime 应仍保持暂停")
            if not runtime.arbiter.paused:
                raise AssertionError("测键结束后仲裁器应恢复暂停")

            inbox.post("resume")
            runtime.tick(packet, None)
            if runtime.paused:
                raise AssertionError("resume 未穿透暂停")
            if runtime.arbiter.paused:
                raise AssertionError("恢复运行后仲裁器应解除暂停")

            # 人工测键：按下 → 到点自动全松。
            inbox.post("test_keys", {"keys": ["left"], "hold_sec": 0.2})
            runtime.tick(packet, None)
            if transport.pressed != frozenset({"left"}):
                raise AssertionError(f"测键未按下: {transport.pressed}")
            clock.value += 0.3
            runtime.tick(packet, None)
            if transport.pressed:
                raise AssertionError(f"测键到点未全松: {transport.pressed}")

            # 全松键特权通道。
            inbox.post("test_keys", {"keys": ["alt"], "hold_sec": 0.2})
            runtime.tick(packet, None)
            inbox.post("release_all")
            runtime.tick(packet, None)
            if transport.pressed:
                raise AssertionError(f"release_all 后仍按住: {transport.pressed}")

            # 热重载航点：先换图同步，再重读文件。
            inbox.post("set_map", {"map_id": _MAP_ID})
            runtime.tick(packet, None)
            if engine.bound != [_MAP_ID]:
                raise AssertionError(f"set_map 未下发 bind_map: {engine.bound}")
            if len(runtime.patrol.waypoints) != 2:
                raise AssertionError(f"换图后航点未加载: {runtime.patrol.waypoints}")
            save_map_waypoints(_MAP_ID, [{"x": 9, "plat_id": 1}], tmp / "waypoints.json")
            inbox.post("reload_waypoints", {"map_id": _MAP_ID})
            runtime.tick(packet, None)
            if [item.x for item in runtime.patrol.waypoints] != [9.0]:
                raise AssertionError(f"航点热重载失败: {runtime.patrol.waypoints}")

            # 禁用边与清惩罚表：作用于当前 planner。
            fake = _FakePlanner()
            runtime._planner = fake
            inbox.post("reload_edge_blacklist", {"map_id": _MAP_ID})
            runtime.tick(packet, None)
            if ("WALK", 1, 2, None) not in fake.disabled:
                raise AssertionError(f"禁用边未注入 planner: {fake.disabled}")
            if fake.disabled != {("WALK", 1, 2, None)}:
                raise AssertionError(f"禁用边集合错误: {fake.disabled}")
            inbox.post("clear_penalties")
            runtime.tick(packet, None)
            if fake.reset_count != 1:
                raise AssertionError("清空惩罚表未调用 planner.reset_penalties")
            if not navigator.plan:
                raise AssertionError("禁用边后应强制清空旧路线等待重规划")
            return "暂停/恢复穿透、测键、全松、set_map、航点热重载、禁用边、清惩罚"
        finally:
            runtime.stop()


# ---------------------------------------------------------------------------
# 5. 配置面板
# ---------------------------------------------------------------------------


def control_panel_offscreen() -> str:
    app = _app()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        commands: list[tuple[str, dict]] = []
        renders: list[bool] = []
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: commands.append((kind, payload)),
            penalty_provider=lambda: {("WALK", 1, 2, None): 2},
            on_render_toggle=renders.append,
            config_dir=root,
        )
        panel.show()
        app.processEvents()
        if panel.tabs.count() != 5:
            raise AssertionError(f"应构建 5 个分组 Tab，实际 {panel.tabs.count()}")
        tab_texts = [panel.tabs.tabText(index) for index in range(panel.tabs.count())]
        if tab_texts != ["打怪", "地图", "安全", "守卫", "系统"]:
            raise AssertionError(f"分组 Tab 名称不符: {tab_texts}")
        if panel._system_tabs.count() != 4:
            raise AssertionError(f"系统子 Tab 应为 4 个，实际 {panel._system_tabs.count()}")
        if not panel._skill_table.isColumnHidden(4):
            raise AssertionError("技能表低频编辑列应隐藏（改由下方详情区编辑）")
        visible_skill_cols = [
            column
            for column in range(panel._skill_table.columnCount())
            if not panel._skill_table.isColumnHidden(column)
        ]
        if visible_skill_cols != [0, 1, 2, 3, 10]:
            raise AssertionError(f"技能主表应只保留 5 列: {visible_skill_cols}")
        if panel._buff_table.horizontalHeaderItem(4).text() != "按住(s)":
            raise AssertionError("Buff 表第 5 列应为「按住(s)」")
        if panel._buff_table.rowCount() and not (
            panel._buff_table.item(0, 6).flags() & QtCore.Qt.ItemIsUserCheckable
        ):
            raise AssertionError("Buff 启用列应为复选框")
        panel.refresh(snapshot)
        if panel._penalty_table.rowCount() != 1:
            raise AssertionError("惩罚表未显示")
        if not panel._pause_button.isEnabled():
            raise AssertionError("运行中暂停按钮应可用")
        if panel._resume_button.isEnabled():
            raise AssertionError("运行中恢复按钮应禁用")
        if any(not button.isEnabled() for button in panel._key_test_buttons):
            raise AssertionError("运行中硬件自检按钮应可用")

        panel.refresh(
            replace(
                snapshot,
                control_owner="Emergency",
                runtime={"last_error": "emergency:state_not_ready"},
            )
        )
        if panel._pause_button.isEnabled():
            raise AssertionError("暂停/急停中暂停按钮应禁用")
        if not panel._resume_button.isEnabled():
            raise AssertionError("暂停/急停中恢复按钮应可用")
        if any(not button.isEnabled() for button in panel._key_test_buttons):
            raise AssertionError("暂停/急停中硬件自检按钮仍应可用")
        if "感知长时间未就绪" not in panel._pause_reason_label.text():
            raise AssertionError(f"暂停原因未显示: {panel._pause_reason_label.text()}")
        if panel._pause_reason_label.isHidden():
            raise AssertionError("暂停原因标签应可见")
        panel.refresh(
            replace(
                snapshot,
                control_owner="Emergency",
                runtime={
                    "last_error": "emergency:exception | RuntimeError: boom",
                    "last_exception": "RuntimeError: boom",
                },
            )
        )
        if "主循环异常" not in panel._pause_reason_label.text():
            raise AssertionError(f"异常原因未显示: {panel._pause_reason_label.text()}")
        if "RuntimeError: boom" not in panel._pause_reason_label.text():
            raise AssertionError(f"异常详情被吞掉: {panel._pause_reason_label.text()}")
        panel.refresh(snapshot)
        if not panel._pause_reason_label.isHidden():
            raise AssertionError("恢复运行后暂停原因标签应隐藏")

        panel.add_waypoint(321.0, 123.0, 7)
        if len(panel._waypoints) != 1 or panel._waypoint_table.rowCount() != 1:
            raise AssertionError("添加航点未进入表格")
        if not panel.delete_waypoint_near(321.0, 123.0):
            raise AssertionError("右键删除最近航点失败")
        if panel._waypoints:
            raise AssertionError("删除航点后列表未清空")
        panel.add_waypoint(321.0, 123.0, 7)
        panel._save_waypoints()
        saved = load_map_waypoints(_MAP_ID, root / "waypoints.json")
        if len(saved) != 1 or saved[0]["plat_id"] != 7:
            raise AssertionError(f"航点保存失败: {saved}")
        if ("reload_waypoints", {"map_id": _MAP_ID}) not in commands:
            raise AssertionError("保存航点未投递 reload_waypoints")

        panel.toggle_edge(("WALK", 3, 4, None))
        if load_edge_blacklist(_MAP_ID, root / "edge_blacklist.json") != {("WALK", 3, 4, None)}:
            raise AssertionError("禁用边未落盘")
        if not panel.is_edge_disabled(("WALK", 3, 4, None)):
            raise AssertionError("面板禁用边状态未更新")
        if not any(kind == "reload_edge_blacklist" for kind, _ in commands):
            raise AssertionError("禁用边未投递热重载")

        panel._clear_penalties()
        if ("clear_penalties", {}) not in commands:
            raise AssertionError("清惩罚表未投递指令")
        panel._post_pause()
        panel._post_resume()
        panel._post_emergency()
        panel._post_set_map()
        if ("pause", {"reason": "ui"}) not in commands:
            raise AssertionError("暂停按钮未投递指令")
        if ("resume", {}) not in commands:
            raise AssertionError("恢复按钮未投递指令")
        if ("emergency", {"reason": "ui"}) not in commands:
            raise AssertionError("急停按钮未投递指令")
        if not any(kind == "set_map" for kind, _ in commands):
            raise AssertionError("切图按钮未投递指令")
        panel._post_test_keys(["left"], 0.2)
        if ("test_keys", {"keys": ["left"], "hold_sec": 0.2}) not in commands:
            raise AssertionError("测键未投递指令")
        panel._post_release_all()
        if ("release_all", {}) not in commands:
            raise AssertionError("全松键未投递指令")

        panel._render_check.setChecked(True)
        if renders != [True]:
            raise AssertionError(f"省流开关回调错误: {renders}")

        panel._add_skill_row()
        panel._save_combat()
        if not (root / "combat_profile.json").exists() or ("reload_combat", {}) not in commands:
            raise AssertionError("打怪配置保存/热重载失败")
        panel._save_safety()
        if not (root / "safety_profile.json").exists() or ("reload_safety", {}) not in commands:
            raise AssertionError("安全配置保存/热重载失败")
        if not (root / "event_profile.json").exists() or ("reload_event", {}) not in commands:
            raise AssertionError("事件配置保存/热重载失败")
        panel._save_hardware()
        if not (root / "hardware_profile.json").exists():
            raise AssertionError("硬件配置未落盘")

        # 标定 Tab：开始/取消/应用指令与按钮状态。
        panel._post_start_calibration()
        if ("start_calibration", {"walk": True, "jump": True}) not in commands:
            raise AssertionError("开始标定未投递指令")
        panel.refresh(
            replace(
                snapshot,
                runtime={
                    "calibration": {
                        "active": True,
                        "phase": "walk_run",
                        "message": "跑速标定 1/2",
                        "progress": 0.25,
                        "live": {"vx": 120.0},
                        "result": None,
                        "errors": [],
                    }
                },
            )
        )
        if panel._calib_start_button.isEnabled():
            raise AssertionError("标定进行中开始按钮应禁用")
        if not panel._calib_cancel_button.isEnabled():
            raise AssertionError("标定进行中取消按钮应可用")
        if panel._calib_apply_button.isEnabled():
            raise AssertionError("标定进行中应用按钮应禁用")
        panel._post_cancel_calibration()
        if ("cancel_calibration", {}) not in commands:
            raise AssertionError("取消标定未投递指令")

        panel.refresh(
            replace(
                snapshot,
                runtime={
                    "calibration": {
                        "active": False,
                        "phase": "done",
                        "message": "标定完成",
                        "progress": 1.0,
                        "live": {},
                        "result": {
                            "walk_speed": 126.4,
                            "obs_lag": 0.101,
                            "gravity": 2035.0,
                            "jump_vy0": -577.0,
                            "safe_margin": 25.3,
                            "measurement_step_px": 16.07,
                        },
                        "errors": [],
                    }
                },
            )
        )
        if not panel._calib_start_button.isEnabled():
            raise AssertionError("标定完成后开始按钮应可用")
        if panel._calib_cancel_button.isEnabled():
            raise AssertionError("标定完成后取消按钮应禁用")
        if not panel._calib_apply_button.isEnabled():
            raise AssertionError("标定完成后应用按钮应可用")
        if "vx=120.0" not in panel._calib_live.text() and "126.4" not in panel._calib_result.text():
            raise AssertionError("标定结果未显示")
        panel._calib_feet.setValue(57)
        panel._apply_calibration()
        physics = read_json(root / "physics_profile.json", {})
        if physics.get("walk_speed") != 126.4 or physics.get("feet_offset") != 57:
            raise AssertionError(f"标定结果未正确写盘: {physics}")
        if physics.get("measurement_step_px") != 16.07:
            raise AssertionError(f"measurement_step_px 未写盘: {physics}")
        if ("reload_physics", {}) not in commands:
            raise AssertionError("应用标定未投递 reload_physics")

        panel._buff_fields["enabled"].setChecked(True)
        panel._buff_fields["stable_frames"].setValue(8)
        panel._add_buff_row()
        panel._save_buff()
        buff_profile = read_json(root / "buff_profile.json", {})
        if not buff_profile.get("enabled") or not buff_profile.get("buffs"):
            raise AssertionError(f"Buff 配置未正确写盘: {buff_profile}")
        if ("reload_buff", {}) not in commands:
            raise AssertionError("保存 Buff 未投递 reload_buff")
        panel.refresh(
            replace(
                snapshot,
                runtime={
                    "buff": {
                        "enabled": True,
                        "active": True,
                        "current": "test_buff",
                        "phase": "press",
                        "stable_frames": 8,
                        "stable_need": 8,
                        "pending": "test_buff",
                        "last_cast": "",
                        "last_failed": "",
                        "next_due_in": {},
                        "knockback_hold": False,
                    }
                },
            )
        )
        if "Buff 状态" not in panel._buff_status.text() or "test_buff" not in panel._buff_status.text():
            raise AssertionError(f"Buff 状态未刷新: {panel._buff_status.text()}")
        panel.close()
    return "5 分组 Tab（打怪/地图/安全/守卫/系统）、航点/禁用边/惩罚表/测键/配置保存/标定应用/Buff 配置与指令投递全部生效"


# ---------------------------------------------------------------------------
# 6. HUD 挂载与省流
# ---------------------------------------------------------------------------


def hud_panel_and_render_toggle() -> str:
    app = _app()
    snapshot = _snapshot()
    frames: list[int] = []

    def frame_provider():
        frames.append(1)
        return None

    window = HudWindow(
        snapshot_provider=lambda: snapshot,
        topology_provider=lambda map_id: None,
        compiled_provider=lambda map_id: None,
        frame_provider=frame_provider,
        command_sink=lambda kind, payload: None,
        penalty_provider=lambda: {},
    )
    try:
        if window.panel.tabs.count() != 5:
            raise AssertionError("HUD 未挂载五分组配置面板")
        if window.panel_toggle_button is None:
            raise AssertionError("HUD 缺少右侧面板折叠开关按钮")
        window._toggle_panel_collapsed(True)
        if not window.panel.isHidden():
            raise AssertionError("折叠后右侧面板应隐藏")
        window._toggle_panel_collapsed(False)
        if window.panel.isHidden():
            raise AssertionError("展开后右侧面板应恢复显示")
        if window.canvas.on_add_waypoint is None or window.canvas.on_delete_waypoint is None:
            raise AssertionError("画布右键航点回调未接线")
        if window.canvas.on_toggle_edge is None:
            raise AssertionError("画布右键禁用边回调未接线")
        window.refresh_once()
        if len(frames) != 0:
            raise AssertionError("非视觉页不应拉取预览帧（性能方案四）")
        window.tabs.setCurrentIndex(1)  # 切到视觉融合预览页
        window.refresh_once()
        if len(frames) != 1:
            raise AssertionError("切到视觉页后应拉取一次帧")
        window.refresh_once()
        if len(frames) != 2:
            raise AssertionError("视觉页刷新应拉取帧")
        window.set_render_enabled(False)
        window.refresh_once()
        if len(frames) != 2:
            raise AssertionError("省流关闭后仍拉取帧")
        if window.vision_canvas.render_enabled:
            raise AssertionError("省流开关未传给视觉画布")
        window.set_render_enabled(True)
        window.refresh_once()
        if len(frames) != 3:
            raise AssertionError("恢复渲染后未重新拉帧")
        if window.panel._map_id != _MAP_ID:
            raise AssertionError(f"面板未跟随快照 map_id: {window.panel._map_id}")
        return "面板挂载、快照地图同步、视觉页按需拉帧与省流开关正常"
    finally:
        window.close()


def _point_segment_distance() -> str:
    from ui_tools.hud import _point_segment_distance as distance

    if abs(distance(0.0, 5.0, -10.0, 0.0, 10.0, 0.0) - 5.0) > 1e-6:
        raise AssertionError("点到线段距离错误")
    if abs(distance(20.0, 0.0, -10.0, 0.0, 10.0, 0.0) - 10.0) > 1e-6:
        raise AssertionError("线段端点外距离错误")
    return "右键边命中距离计算正确"


def theme_contrast() -> str:
    """防止再退回「黑底黑字」：调色板文字必须亮、窗口底色必须暗。"""
    from PySide6 import QtGui

    from ui_tools.theme import apply_theme

    app = _app()
    apply_theme(app)
    palette = app.palette()
    text = palette.color(QtGui.QPalette.WindowText).lightness()
    base = palette.color(QtGui.QPalette.Window).lightness()
    button_text = palette.color(QtGui.QPalette.ButtonText).lightness()
    if text < 160 or button_text < 160:
        raise AssertionError(f"文字颜色过暗: window={text} button={button_text}")
    if base > 80:
        raise AssertionError(f"窗口底色不够深: {base}")
    stylesheet = app.styleSheet()
    if "#d8e0ea" not in stylesheet or "QPushButton:disabled" not in stylesheet:
        raise AssertionError("全局 QSS 未覆盖文字/禁用态颜色")
    return f"窗口亮度={base}、文字亮度={text}/{button_text}，黑底黑字已修复"


def state_not_ready_resume_grace() -> str:
    """恢复运行必须重置「状态未就绪」宽限，不能沿用暂停前的旧起点立刻再急停。"""
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        profile = tmp / "watchdog_profile.json"
        profile.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "key_ttl_sec": 0.2,
                    "ttl_pad_sec": 0.02,
                    "soft_stuck": {"enabled": False},
                    "zero_kill": {"enabled": False},
                    "heartbeat": {
                        "enabled": True,
                        "tick_stall_sec": 60.0,
                        "startup_grace_sec": 60.0,
                        "check_interval_sec": 0.5,
                        "state_not_ready_sec": 0.2,
                    },
                }
            ),
            encoding="utf-8",
        )
        clock = _Clock()
        engine = _FakeEngine(replace(_snapshot(), ready=False))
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
            command_inbox=CommandInbox(),
            watchdog_profile_path=profile,
            waypoint_path=tmp / "waypoints.json",
            edge_blacklist_path=tmp / "edge_blacklist.json",
            clock=clock,
        )
        runtime._running = True
        packet = ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)
        try:
            clock.value = 0.0
            runtime.tick(packet, None)
            clock.value = 0.3
            runtime.tick(packet, None)
            if not runtime.paused:
                raise AssertionError("状态未就绪超过宽限后应安全停机")
            runtime.resume()
            if runtime._ready_at is not None:  # noqa: SLF001
                raise AssertionError("恢复运行必须清空旧的未就绪计时起点")
            clock.value = 0.4
            runtime.tick(packet, None)
            if runtime.paused:
                raise AssertionError("恢复后立刻又急停：仍在用暂停前的旧宽限起点")
            clock.value = 0.61
            runtime.tick(packet, None)
            if not runtime.paused:
                raise AssertionError("重新计时后超过宽限应再次安全停机")
            return "恢复后宽限重新计时；到期才再次急停"
        finally:
            runtime.stop()


def tick_exception_preserves_detail() -> str:
    """主循环异常必须保留真实异常与堆栈，不能只剩一句“主循环异常”。"""
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        clock = _Clock()
        engine = _FakeEngine(_snapshot())
        navigator = _BoomNavigator()
        navigator.plan = RoutePlan(
            [
                RouteStep(
                    action="WALK",
                    src_plat_id=1,
                    dst_plat_id=1,
                    src_x=100.0,
                    src_y=200.0,
                    dst_x=120.0,
                    dst_y=200.0,
                )
            ]
        )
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
            command_inbox=CommandInbox(),
            waypoint_path=tmp / "waypoints.json",
            edge_blacklist_path=tmp / "edge_blacklist.json",
            clock=clock,
        )
        runtime._running = True
        try:
            runtime.tick(ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None), None)
            if not runtime.paused:
                raise AssertionError("主循环异常必须安全停机")
            if "RuntimeError: boom" not in runtime.last_error:
                raise AssertionError(f"异常详情被覆盖: {runtime.last_error}")
            state = runtime.runtime_state()
            if state.get("last_exception") != "RuntimeError: boom":
                raise AssertionError(f"runtime_state 缺少异常详情: {state}")
            if "RuntimeError: boom" not in str(state.get("last_traceback")):
                raise AssertionError("runtime_state 缺少 Traceback")
            return "异常详情与 Traceback 均保留，并已安全停机"
        finally:
            runtime.stop()


def combat_decision_contract() -> str:
    """Combat 掌权时不得从 BrainDecision 上读 skill（技能名在 CombatDecision 上）。"""
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        clock = _Clock()
        engine = _FakeEngine(_snapshot())
        navigator = _FakeNavigator()
        service = InputService(_Transport(), press_delay=(0.0, 0.0))
        brain = _CombatBrain()
        runtime = BotRuntime(
            engine,
            service,
            patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
            navigator=navigator,
            planner_factory=lambda map_id: _FakePlanner(),
            brain=brain,
            enable_combat=False,
            enable_safety=False,
            enable_event=False,
            enable_override=False,
            enable_hotkey=False,
            command_inbox=CommandInbox(),
            waypoint_path=tmp / "waypoints.json",
            edge_blacklist_path=tmp / "edge_blacklist.json",
            clock=clock,
        )
        runtime._running = True
        try:
            runtime.tick(ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None), None)
            if runtime.paused:
                raise AssertionError(f"Combat 正常决策不应触发急停: {runtime.last_error}")
            if runtime.last_combat_reason != "combat:test":
                raise AssertionError(f"Combat 决策未执行: {runtime.last_combat_reason}")
            if runtime.control_state()[0] != "Combat":
                raise AssertionError(f"顶栏掌权者错误: {runtime.control_state()}")
            return "Combat 交棒路径不再误读 BrainDecision.skill"
        finally:
            runtime.stop()


def calibration_session_synthetic() -> str:
    """纯逻辑标定：合成匀速移动 + 抛物线跳跃，反推跑速/延迟/重力/初速。"""
    params = _fast_calibration_params()
    session = CalibrationSession(
        params,
        profile={"walk_speed": 125.0, "speed_pct": 100.0},
        measurement_step_px=16.0,
        mode="all",
        direction_picker=lambda wx, preferred: preferred,
    )
    sim = _CharacterSim(vx=125.0, lag=0.08, gravity=2000.0, jump_speed=555.0)
    dt = 1.0 / 60.0
    t = 0.0
    while session.active and t < 20.0:
        keys = session.update(t, t, sim.x, sim.y)
        sim.step(keys, dt)
        t += dt
        sim.t = t
    status = session.status(t)
    if status["phase"] != "done" or status["active"]:
        raise AssertionError(f"标定未完成: {status['phase']} {status['errors']}")
    result = status["result"] or {}
    vx = float(result.get("walk_speed", 0.0))
    lag = float(result.get("obs_lag", 0.0))
    gravity = float(result.get("gravity", 0.0))
    jump_speed = abs(float(result.get("jump_vy0", 0.0)))
    if not 115.0 <= vx <= 135.0:
        raise AssertionError(f"跑速反推异常: {vx}")
    if not 0.04 <= lag <= 0.18:
        raise AssertionError(f"obs_lag 反推异常: {lag}")
    if not 1500.0 <= gravity <= 2600.0:
        raise AssertionError(f"重力反推异常: {gravity}")
    if not 450.0 <= jump_speed <= 720.0:
        raise AssertionError(f"起跳速度反推异常: {jump_speed}")
    if not 25.0 <= float(result.get("safe_margin", 0.0)) <= 35.0:
        raise AssertionError(f"safe_margin 越界: {result.get('safe_margin')}")
    return (
        f"vx={vx:.1f} lag={lag * 1000:.0f}ms "
        f"g={gravity:.0f} vy0={result.get('jump_vy0')}"
    )


def calibration_session_failure() -> str:
    """机器人不动时必须失败并给出可读原因，不能写出垃圾参数。"""
    params = _fast_calibration_params()
    session = CalibrationSession(
        params,
        profile={"walk_speed": 125.0, "speed_pct": 100.0},
        measurement_step_px=16.0,
        mode="walk",
        direction_picker=lambda wx, preferred: preferred,
    )
    sim = _CharacterSim(vx=0.0)
    dt = 1.0 / 60.0
    t = 0.0
    while session.active and t < 10.0:
        keys = session.update(t, t, sim.x, sim.y)
        sim.step(keys, dt)
        t += dt
        sim.t = t
    status = session.status(t)
    if status["phase"] != "failed" or status["active"]:
        raise AssertionError(f"不动时标定应失败: {status['phase']}")
    if not status["errors"]:
        raise AssertionError("失败时应给出原因")
    if status["result"] is not None:
        raise AssertionError("失败时不得产出结果")
    return f"失败原因: {status['errors'][0][:60]}"


def runtime_calibration_flow() -> str:
    """runtime 接线：开始自动暂停、60Hz 采样、结束保持暂停、取消全松、reload_physics。"""
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        physics = read_json(_ROOT / "config" / "physics_profile.json", {})
        (tmp / "physics_profile.json").write_text(
            json.dumps(physics, ensure_ascii=False), encoding="utf-8"
        )
        (tmp / "calibration_profile.json").write_text(
            json.dumps(_fast_calibration_params(), ensure_ascii=False), encoding="utf-8"
        )
        clock = _Clock()
        engine = _FakeEngine(_calibration_snapshot(), _calibration_platform_map())
        navigator = _FakeNavigator()
        transport = _Transport()
        service = InputService(transport, press_delay=(0.0, 0.0))
        inbox = CommandInbox()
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
            command_inbox=inbox,
            profile_path=tmp / "physics_profile.json",
            waypoint_path=tmp / "waypoints.json",
            edge_blacklist_path=tmp / "edge_blacklist.json",
            calibration_profile_path=tmp / "calibration_profile.json",
            clock=clock,
        )
        runtime._running = True
        try:
            inbox.post("start_calibration", {"walk": True, "jump": True})
            packet = ObservationPacket(ts=0.0, raw_wx=1000.0, raw_wy=200.0)
            runtime.tick(packet, None)
            if not runtime.paused:
                raise AssertionError("开始标定后机器人必须暂停")
            if runtime._calibration is None or not runtime._calibration.active:
                raise AssertionError("标定会话未启动")
            if runtime.arbiter.paused:
                raise AssertionError("标定期间仲裁器应临时解开暂停")

            sim = _CharacterSim(vx=125.0, lag=0.08, gravity=2000.0, jump_speed=555.0)
            dt = 1.0 / 60.0
            t = 0.0
            while runtime._calibration.active and t < 25.0:
                packet = ObservationPacket(ts=t, raw_wx=sim.x, raw_wy=sim.y)
                runtime.tick(packet, None)
                sim.step(transport.pressed, dt)
                t += dt
                clock.value = t
                sim.t = t
            state = runtime.calibration_state()
            if state["phase"] != "done":
                raise AssertionError(f"标定未完成: {state['phase']} {state['errors']}")
            if not state["result"]:
                raise AssertionError("标定结果为空")
            if transport.pressed:
                raise AssertionError(f"标定结束应全松: {transport.pressed}")
            if not runtime.paused or not runtime.arbiter.paused:
                raise AssertionError("标定结束应保持暂停，仲裁器也应恢复暂停")

            old_navigator = runtime._navigator
            inbox.post("reload_physics")
            runtime.tick(packet, None)
            if runtime._navigator is old_navigator:
                raise AssertionError("reload_physics 未重建 Navigator")
            if not engine.physics_reloads:
                raise AssertionError("reload_physics 未通知 Engine 重建 StateEstimator")
            if not runtime.paused:
                raise AssertionError("热重载后应保持暂停")
            if [item.x for item in runtime.patrol.waypoints] != [1000.0]:
                raise AssertionError(f"热重载丢失航点: {runtime.patrol.waypoints}")

            inbox.post("start_calibration", {"walk": True, "jump": False})
            runtime.tick(packet, None)
            if not runtime._calibration.active:
                raise AssertionError("取消前标定应处于进行中")
            inbox.post("cancel_calibration")
            runtime.tick(packet, None)
            if runtime._calibration.active:
                raise AssertionError("取消后标定仍在进行")
            if transport.pressed:
                raise AssertionError(f"取消后仍有按键: {transport.pressed}")

            # 异常边界：状态未就绪时必须拒绝启动，并把原因留在指令错误里。
            engine.snapshot = replace(_calibration_snapshot(), ready=False)
            inbox.post("start_calibration", {"walk": True, "jump": False})
            runtime.tick(packet, None)
            if runtime._calibration.active:
                raise AssertionError("状态未就绪时不得启动标定")
            if "就绪" not in runtime.last_command_error:
                raise AssertionError(f"标定启动失败原因未上报: {runtime.last_command_error}")
            engine.snapshot = _calibration_snapshot()
            return "自动暂停→60Hz 采样→结束保持暂停→取消全松→热重载重建→坏状态拒绝启动"
        finally:
            runtime.stop()


def engine_physics_reload() -> str:
    """reload_physics 必须重建 StateEstimator，同时保留当前地图的量化刻度。"""
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        physics = read_json(_ROOT / "config" / "physics_profile.json", {})
        physics["walk_speed"] = 170.0
        physics["measurement_step_px"] = 99.0
        profile_path = tmp / "physics_profile.json"
        profile_path.write_text(json.dumps(physics, ensure_ascii=False), encoding="utf-8")

        engine = PerceptionEngine(
            source=_FakeCaptureSource(),
            enable_vision=False,
            enable_cv=False,
            enable_fusion=False,
            enable_mot=False,
            enable_status_bar=False,
            enable_alerts=False,
            enable_rune=False,
        )
        engine.bind_map(_MAP_ID)
        old_estimator = engine._estimator  # noqa: SLF001
        old_step = engine.measurement_step_px
        if engine.measurement_step_source != "map":
            raise AssertionError("绑定地图后刻度来源应为 map")
        engine.reload_physics(profile_path)
        if engine._estimator is old_estimator:  # noqa: SLF001
            raise AssertionError("reload_physics 未重建 StateEstimator")
        if abs(engine.measurement_step_px - old_step) > 1e-9:
            raise AssertionError(
                f"reload_physics 覆盖了地图刻度: {old_step} -> {engine.measurement_step_px}"
            )
        if engine.measurement_step_source != "map":
            raise AssertionError("reload_physics 后刻度来源应仍为 map")
        if abs(engine._estimator.vx_max - 170.0) > 1e-6:  # noqa: SLF001
            raise AssertionError(f"新 profile 的 walk_speed 未生效: {engine._estimator.vx_max}")
        return f"estimator 已重建，地图刻度 {old_step:.2f}px 保留，vx_max=170"


def buff_manager_interrupt_retry() -> str:
    """被打断的 Buff 不计入完成；短冷却后安全窗口内重试。"""
    manager = BuffManager(_buff_profile())
    world = WorldState(1000.0, 200.0, 0.0, 0.0, 1000.0, 1, None)
    first = manager.update(world, 0.0, "IDLE")
    if first is None or first.name != "test_buff":
        raise AssertionError("安全窗口内应到期补 Buff")
    if manager.state(0.0).get("pending") != "test_buff":
        raise AssertionError("下发的 Buff 应处于 pending")
    manager.fail(first, 0.1, "preempted")
    state = manager.state(0.1)
    if state.get("last_failed") != "test_buff" or state.get("pending") is not None:
        raise AssertionError(f"打断未正确回写失败: {state}")
    if state.get("last_cast"):
        raise AssertionError("被打断不得记为已续杯")
    if manager.update(world, 0.5, "IDLE") is not None:
        raise AssertionError("短冷却未生效，过早重试")
    second = manager.update(world, 1.2, "IDLE")
    if second is None:
        raise AssertionError("短冷却结束后应可重试")
    manager.complete(second, 1.3)
    state = manager.state(1.3)
    if state.get("last_cast") != "test_buff" or state.get("pending") is not None:
        raise AssertionError(f"完成回写错误: {state}")
    if manager.update(world, 1.4, "IDLE") is not None:
        raise AssertionError("完成后应等满完整间隔")
    return "打断→短冷却→重试→完成，不把打断算续杯"


def knockback_guard_flow() -> str:
    profile = _buff_profile()
    profile["knockback"]["stable_frames"] = 2
    guard = KnockbackGuard(load_knockback_params(profile["knockback"]))
    normal = WorldState(1000.0, 200.0, 0.0, 0.0, 1000.0, 1, None)
    if guard.observe(normal, 0.0, ""):
        raise AssertionError("首个样本不应触发击退")
    spike = WorldState(1200.0, 200.0, 400.0, 0.0, 1200.0, 1, None)
    if not guard.observe(spike, 0.1, "WALK"):
        raise AssertionError("位置/速度突变应触发击退")
    if not guard.active(0.2):
        raise AssertionError("守卫窗内应为 active")
    if guard.ready(0.21, normal) or guard.ready(0.35, normal):
        raise AssertionError("守卫窗结束前/稳定帧不足不得恢复")
    if not guard.ready(0.55, normal):
        raise AssertionError("守卫结束且稳定足够后应恢复")
    jump_guard = KnockbackGuard(load_knockback_params(profile["knockback"]))
    jump_guard.observe(normal, 1.0, "")
    jumping = WorldState(1000.0, 150.0, 0.0, -555.0, 1000.0, 1, None)
    if jump_guard.observe(jumping, 1.05, "JUMP"):
        raise AssertionError("合法 JUMP 步骤不得误判击退")
    return "突变触发、守卫窗、稳定恢复；合法跳跃不误判"


def runtime_buff_complete_and_preempt() -> str:
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        profile = _buff_profile()
        manager = BuffManager(profile)
        guard = KnockbackGuard(load_knockback_params(profile["knockback"]))
        brain = _BuffBrain(manager)
        clock = _Clock()
        engine = _FakeEngine(_world_snapshot())
        navigator = _FakeNavigator()
        transport = _Transport()
        service = InputService(transport, press_delay=(0.0, 0.0))
        runtime = BotRuntime(
            engine,
            service,
            patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
            navigator=navigator,
            planner_factory=lambda map_id: _FakePlanner(),
            brain=brain,
            buff=manager,
            knockback=guard,
            enable_combat=False,
            enable_safety=False,
            enable_event=False,
            enable_override=False,
            enable_hotkey=False,
            command_inbox=CommandInbox(),
            waypoint_path=tmp / "waypoints.json",
            edge_blacklist_path=tmp / "edge_blacklist.json",
            clock=clock,
        )
        runtime._running = True
        packet = ObservationPacket(ts=0.0, raw_wx=1000.0, raw_wy=200.0)
        try:
            runtime.tick(packet, None)
            if not runtime._buff_active:
                raise AssertionError("到期 Buff 未开始执行")
            if transport.pressed != frozenset({"f1"}):
                raise AssertionError(f"Buff 按键未下发: {transport.pressed}")
            if runtime.control_state()[1] != "BUFF":
                raise AssertionError(f"顶栏导航态错误: {runtime.control_state()}")
            clock.value = 0.06
            runtime.tick(packet, None)
            if transport.pressed:
                raise AssertionError(f"press_sec 后应松键进入硬直: {transport.pressed}")
            clock.value = 0.12
            runtime.tick(packet, None)
            if runtime._buff_active:
                raise AssertionError("cast_lock 结束后 Buff 应完成")
            if runtime.buff_state().get("last_cast") != "test_buff":
                raise AssertionError("完成回写错误")
            if navigator.transient_resets < 2:
                raise AssertionError("Buff 开始/结束都应重置导航瞬态")

            clock.value = 0.4
            runtime.tick(packet, None)
            if not runtime._buff_active:
                raise AssertionError("周期到期后应再次补 Buff")
            brain.mode = "combat"
            clock.value = 0.46
            runtime.tick(packet, None)
            if runtime._buff_active:
                raise AssertionError("Combat 抢占后 Buff 仍处于 active")
            state = runtime.buff_state()
            if state.get("last_failed") != "test_buff":
                raise AssertionError(f"抢占未记为失败: {state}")
            if "f1" in transport.pressed:
                raise AssertionError("抢占后 Buff 键未释放")
            return "执行→硬直→完成；被 Combat 抢占→记为失败并松键"
        finally:
            runtime.stop()


def runtime_knockback_exit_reset() -> str:
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        profile = _buff_profile()
        profile["enabled"] = False
        profile["knockback"]["stable_frames"] = 3
        manager = BuffManager(profile)
        guard = KnockbackGuard(load_knockback_params(profile["knockback"]))
        brain = _PatrolBrain()
        clock = _Clock()
        engine = _FakeEngine(_world_snapshot())
        navigator = _FakeNavigator()
        transport = _Transport()
        service = InputService(transport, press_delay=(0.0, 0.0))
        runtime = BotRuntime(
            engine,
            service,
            patrol=Patrol(waypoints=[Waypoint(x=1000.0, plat_id=1)]),
            navigator=navigator,
            planner_factory=lambda map_id: _FakePlanner(),
            brain=brain,
            buff=manager,
            knockback=guard,
            enable_combat=False,
            enable_safety=False,
            enable_event=False,
            enable_override=False,
            enable_hotkey=False,
            command_inbox=CommandInbox(),
            waypoint_path=tmp / "waypoints.json",
            edge_blacklist_path=tmp / "edge_blacklist.json",
            clock=clock,
        )
        runtime._running = True
        packet = ObservationPacket(ts=0.0, raw_wx=1000.0, raw_wy=200.0)
        try:
            runtime.tick(packet, None)
            engine.snapshot = _world_snapshot(wx=1300.0, vx=400.0)
            clock.value = 0.1
            runtime.tick(packet, None)
            if not runtime._knockback_hold:
                raise AssertionError("位置/速度突变未进入击退守卫")
            if runtime.control_state()[1] != "KNOCKBACK":
                raise AssertionError(f"顶栏导航态错误: {runtime.control_state()}")
            entry_resets = navigator.transient_resets
            if entry_resets < 1:
                raise AssertionError("进入击退守卫未重置导航瞬态")

            engine.snapshot = _world_snapshot(wx=1300.0)
            clock.value = 0.35
            runtime.tick(packet, None)
            clock.value = 0.4
            runtime.tick(packet, None)
            clock.value = 0.45
            runtime.tick(packet, None)
            if runtime._knockback_hold:
                raise AssertionError("守卫结束且稳定后未退出")
            if navigator.transient_resets < entry_resets + 1:
                raise AssertionError("退出击退守卫未再次重置导航瞬态")
            return "突变进入守卫；退出时再次 reset_transient_state_on_resume"
        finally:
            runtime.stop()


def log_bus_and_panel() -> str:
    """日志总线：tee 级别归类 / 增量游标 / 环形裁剪 / 落盘；控制面板日志页可过滤。"""
    import io

    from logbus import ERROR, INFO, WARN, LogBus, _TeeStream

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        bus = LogBus(capacity=100, log_dir=root / "logs")
        console = io.StringIO()
        tee = _TeeStream(console, bus, "stdout")
        print("[warn] 弹窗模板缺失", file=tee)
        print("[run] 启动完成", file=tee)
        if console.getvalue() != "[warn] 弹窗模板缺失\n[run] 启动完成\n":
            raise AssertionError(f"tee 破坏了控制台输出: {console.getvalue()!r}")
        entries = bus.entries()
        if len(entries) != 2 or entries[0].level != WARN or entries[1].level != INFO:
            raise AssertionError(f"tee 级别归类错误: {[(e.level, e.message) for e in entries]}")
        bus.error("runtime", "RuntimeError: boom")
        log_path = bus.path
        if log_path is None or not log_path.exists():
            raise AssertionError("日志文件未创建")
        content = log_path.read_text(encoding="utf-8")
        if "RuntimeError: boom" not in content or "[ERROR]" not in content:
            raise AssertionError(f"日志文件内容不完整: {content!r}")
        tail = bus.tail(entries[0].seq)
        if len(tail) != 2 or tail[-1].level != ERROR:
            raise AssertionError(f"增量游标错误: {tail}")

        small = LogBus(capacity=100)
        for index in range(130):
            small.info("test", f"line-{index}")
        if len(small.entries()) != 100 or small.latest_seq != 130:
            raise AssertionError("环形缓冲未按容量裁剪")

        # 日志文件总数上限：超过 max_files 时按时间删除最旧的，当前写入文件受保护。
        prune_dir = root / "prune_logs"
        prune_dir.mkdir(parents=True)
        base_time = 1_700_000_000.0
        for index in range(12):
            path = prune_dir / f"maplebot_20260101_0000{index:02d}.log"
            path.write_text(f"old-{index}\n", encoding="utf-8")
            os.utime(path, (base_time + index, base_time + index))
        pruned = LogBus(capacity=100, log_dir=prune_dir, max_files=10)
        pruned.info("test", "new session")
        remaining = sorted(path.name for path in prune_dir.glob("maplebot_*.log*"))
        if len(remaining) != 10:
            raise AssertionError(f"日志文件数应限制为 10: {remaining}")
        if "maplebot_20260101_000000.log" in remaining or "maplebot_20260101_000001.log" in remaining:
            raise AssertionError(f"最旧的日志文件未被删除: {remaining}")
        if "maplebot_20260101_000011.log" not in remaining:
            raise AssertionError(f"最新的日志文件不应被删除: {remaining}")
        if pruned.path is None or pruned.path.name not in remaining:
            raise AssertionError(f"当前写入文件必须保留: {pruned.path} / {remaining}")
        pruned.close()

        app = _app()
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
            log_bus=bus,
        )
        try:
            panel.refresh(snapshot)
            if "弹窗模板缺失" not in panel._log_view.toPlainText():
                raise AssertionError("日志页未显示启动阶段的历史日志")
            before = panel._log_view.toPlainText()
            bus.info("ui", "新的日志")
            panel.refresh(snapshot)
            after = panel._log_view.toPlainText()
            if "新的日志" not in after or len(after) <= len(before):
                raise AssertionError("日志页未增量追加")
            panel._log_filter.setCurrentIndex(2)  # 仅错误
            filtered = panel._log_view.toPlainText()
            if "新的日志" in filtered or "RuntimeError: boom" not in filtered:
                raise AssertionError(f"级别过滤错误: {filtered!r}")
            panel._clear_logs()
            if panel._log_view.toPlainText().strip():
                raise AssertionError("清空后日志视图仍有内容")
        finally:
            panel.close()
        app.processEvents()
        bus.close()
    return "tee 级别/增量/环形裁剪/落盘 + 日志页历史/追加/过滤/清空全部正确"


def log_dedup_and_filters() -> str:
    """日志去重折叠/节流 + 面板模块/关键词过滤/回到底部/清空确认。"""
    import io

    from logbus import INFO, LogBus, _TeeStream

    with tempfile.TemporaryDirectory() as name:
        app = _app()
        root = Path(name)
        bus = LogBus(capacity=100, log_dir=root / "logs")
        tee = _TeeStream(io.StringIO(), bus, "stdout")
        tee.write("重复行\n重复行\n重复行\n")
        entries = bus.entries()
        if len(entries) != 1 or "(x3)" not in entries[0].message:
            raise AssertionError(f"重复日志应折叠为一条 (x3): {entries}")
        if bus.throttled(INFO, "nal", "same-key", "节流消息", min_interval_sec=10.0) is None:
            raise AssertionError("首次节流日志应输出")
        if bus.throttled(INFO, "nal", "same-key", "节流消息", min_interval_sec=10.0) is not None:
            raise AssertionError("节流窗口内应抑制重复输出")
        bus.log_event(INFO, "nav", "导航重规划", reason="stuck", action="WALK")
        if not any("reason=stuck" in e.message and "action=WALK" in e.message for e in bus.entries()):
            raise AssertionError("结构化日志缺少 key=value 字段")
        # 面板过滤
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
            log_bus=bus,
        )
        try:
            try:
                panel.refresh(snapshot)
                if "导航重规划" not in panel._log_view.toPlainText():
                    raise AssertionError("日志页未展示结构化日志")
                # 增量到达的重复日志：UI 原地替换为 (x2)，不重复追加两行
                bus.info("ui", "连续折叠测试")
                panel.refresh(snapshot)
                bus.info("ui", "连续折叠测试")
                panel.refresh(snapshot)
                fold_text = panel._log_view.toPlainText()
                if fold_text.count("连续折叠测试") != 1 or "(x2)" not in fold_text:
                    raise AssertionError(f"重复日志未在日志页原地折叠: {fold_text!r}")
                panel._log_keyword.setText("节流消息")
                filtered = panel._log_view.toPlainText()
                if "节流消息" not in filtered or "导航重规划" in filtered:
                    raise AssertionError(f"关键词过滤错误: {filtered!r}")
                panel._log_keyword.clear()
                panel._reload_log_view()
                # 模块筛选
                panel._sync_log_sources()
                index = panel._log_source_filter.findData("nav")
                if index < 0:
                    raise AssertionError("模块筛选缺少动态来源 nav")
                panel._log_source_filter.setCurrentIndex(index)
                nav_only = panel._log_view.toPlainText()
                if "导航重规划" not in nav_only or "重复行" in nav_only or "节流消息" in nav_only:
                    raise AssertionError(f"模块过滤错误: {nav_only!r}")
                panel._log_source_filter.setCurrentIndex(0)
                # 清空需二次确认：第一次只改按钮文字，不立即清空
                panel._on_clear_logs_clicked()
                if not panel._log_view.toPlainText().strip():
                    raise AssertionError("首次点击清空不应直接清空视图")
                if panel._log_clear_button.text() != "确认清空？":
                    raise AssertionError("首次点击清空应进入确认态")
                panel._on_clear_logs_clicked()
                if panel._log_view.toPlainText().strip():
                    raise AssertionError("二次确认后仍应清空视图")
            finally:
                panel.close()
                app.processEvents()
        finally:
            bus.close()
    return "重复日志折叠 (xN)、节流、结构化字段、面板关键词/模块筛选与清空二次确认均正确"


def exp_panel_ui() -> str:
    """经验统计面板：分段收益为「最近 N 分钟获得的 EXP」、曲线缩放/滚动条/7 天持久化。"""
    from contracts import StatusBar
    from types import SimpleNamespace

    from ui_tools.exp_panel import ExpPanel
    from world.exp_history import ExpHistory

    app = _app()
    now = [0.0]
    base = 1_700_000_040.0  # 整分钟对齐（epoch 秒 % 60 == 0）
    wall = [base]

    def snap(pct: float, exp: int):
        return SimpleNamespace(
            status_bar=StatusBar(ts=0.0, exp_pct=pct, exp_int=exp, available=True)
        )

    with tempfile.TemporaryDirectory() as name:
        history_path = Path(name) / "exp_history.json"
        panel = ExpPanel(
            clock=lambda: now[0],
            wall_clock=lambda: wall[0],
            history_path=history_path,
        )
        try:
            empty = SimpleNamespace(status_bar=None)
            panel.update_from_snapshot(empty, 0.0, paused=True, render=True)
            if "等待" not in panel._status_label.text() and "冻结" not in panel._status_label.text():
                raise AssertionError(f"无经验源应显示等待/冻结: {panel._status_label.text()}")
            if panel._trend.has_history:
                raise AssertionError("首次启动无历史时曲线不应有数据")
            # 隐藏时 render=False：只累计不刷新标签，但恢复可见后应看到累计值
            now[0] = 1.0
            wall[0] = base + 1.0
            panel.update_from_snapshot(snap(10.0, 1000), 1.0, render=False)
            before_hidden_text = panel._metric_labels["current"].text()
            now[0] = 2.0
            wall[0] = base + 2.0
            panel.update_from_snapshot(snap(30.0, 3000), 2.0, render=False)
            if panel._metric_labels["current"].text() != before_hidden_text:
                raise AssertionError("隐藏 Tab 的 render=False 不应刷新文字")
            panel.render_now(2.0)
            if "3,000 EXP" not in panel._metric_labels["current"].text():
                raise AssertionError(
                    f"恢复可见后应刷新当前经验: {panel._metric_labels['current'].text()}"
                )
            if "+2,000 EXP" != panel._metric_labels["total"].text():
                raise AssertionError(
                    f"累计获得应显示精确 EXP 数字: {panel._metric_labels['total'].text()}"
                )
            if "kills" in panel._metric_labels:
                raise AssertionError("经验面板不应再显示击杀统计等复杂次要指标")
            if "eta" not in panel._metric_labels or "约" not in panel._metric_labels["eta"].text():
                raise AssertionError(
                    "顶部卡片应显示预计升级: "
                    f"{panel._metric_labels.get('eta') and panel._metric_labels['eta'].text()}"
                )
            if panel._progress.value() != 300:
                raise AssertionError(f"当前经验进度条未同步: {panel._progress.value()}")
            # 分段收益：最近 10 分钟/30 分钟/1 小时必须是「获得的经验」，不再显示 EXP/h
            for key in ("rate_10m", "rate_30m", "rate_1h"):
                text = panel._metric_labels[key].text()
                if text != "+2,000 EXP" or "EXP/h" in text or "%" in text:
                    raise AssertionError(f"{key} 应显示最近窗口获得的 EXP 而非速率: {text}")
                if "折合" not in panel._metric_labels[key].toolTip():
                    raise AssertionError(f"{key} Tooltip 应给出折合速率: {panel._metric_labels[key].toolTip()}")
            avg_text = panel._metric_labels["avg"].text()
            if "EXP/h" not in avg_text or "%" in avg_text:
                raise AssertionError(f"本次平均应显示 EXP/h: {avg_text}")
            if "%" in panel._metric_labels["total"].text():
                raise AssertionError("累计获得不应显示百分比")
            # 经验曲线：默认分钟制，纵轴为该分钟获得的 EXP
            trend = panel._trend
            if trend.bucket_minutes != 1 or "每分钟" not in trend.scale_text():
                raise AssertionError(f"默认应为分钟制: {trend.scale_text()}")
            if trend.values != [2000.0]:
                raise AssertionError(f"曲线纵轴应为每分钟获得的 EXP: {trend.values}")
            if "视图均" not in panel._trend_avg_label.text():
                raise AssertionError(f"曲线右上角应显示视图均值: {panel._trend_avg_label.text()}")
            # 缩小到小时制：每个点 = 1 小时获得的 EXP
            for _ in range(3):
                trend.zoom_out()
            if trend.bucket_minutes != 60 or "每小时" not in panel._trend_scale_label.text():
                raise AssertionError(
                    f"缩小应切到小时制: {trend.bucket_minutes} {panel._trend_scale_label.text()}"
                )
            if trend.values != [2000.0]:
                raise AssertionError(f"小时制应聚合 60 个分钟桶: {trend.values}")
            for _ in range(3):
                trend.zoom_in()
            if trend.bucket_minutes != 1:
                raise AssertionError("放大应回到分钟制")
            trend.set_zoom_index(0)
            if trend.can_zoom_in or panel._trend_zoom_in_btn.isEnabled():
                raise AssertionError("最大放大档应禁用放大按钮")
            trend.set_zoom_index(2)
            # 暂停统计：切换按钮并冻结收益
            panel.toggle_suspended()
            if panel._pause_button.text() != "恢复统计":
                raise AssertionError("暂停统计后按钮文案应切换")
            now[0] = 3.0
            wall[0] = base + 3.0
            panel.update_from_snapshot(snap(60.0, 6000), 3.0, render=True)
            before = panel._metric_labels["total"].text()
            panel.toggle_suspended()
            now[0] = 4.0
            wall[0] = base + 4.0
            panel.update_from_snapshot(snap(61.0, 6100), 4.0, render=True)
            if panel._metric_labels["total"].text() != before:
                raise AssertionError("暂停/恢复不应丢失既有累计")
        finally:
            panel.close()
        if not history_path.exists():
            raise AssertionError("关闭面板后经验历史应已落盘")
        # 预置历史：4 小时前 15000、50 分钟前 9000、20 分钟前 6000、5 分钟前 4000
        hist = ExpHistory(history_path, clock=lambda: base + 120.0)
        hist.add(15000.0, when=base - 4 * 3600.0)
        hist.add(9000.0, when=base - 3000.0)
        hist.add(6000.0, when=base - 1200.0)
        hist.add(4000.0, when=base - 300.0)
        hist.flush(force=True)

        # 重新打开面板：历史数据应显示出来，近 N 分钟获得包含历史
        now[0] = 10.0
        wall[0] = base + 120.0
        reopened = ExpPanel(
            clock=lambda: now[0],
            wall_clock=lambda: wall[0],
            history_path=history_path,
        )
        try:
            reopened.render_now(10.0)
            if not reopened._trend.has_history:
                raise AssertionError("重新打开应加载最近一周的历史曲线")
            labels = reopened._metric_labels
            if labels["rate_10m"].text() != "+6,000 EXP":
                raise AssertionError(f"近 10 分钟获得应含历史: {labels['rate_10m'].text()}")
            if labels["rate_30m"].text() != "+12,000 EXP":
                raise AssertionError(f"近 30 分钟获得应含历史: {labels['rate_30m'].text()}")
            if labels["rate_1h"].text() != "+21,000 EXP":
                raise AssertionError(f"近 1 小时获得应含历史: {labels['rate_1h'].text()}")
            chart = reopened._trend
            bar = chart.scroll_bar
            if bar.maximum() <= 0:
                raise AssertionError("历史跨度超过一屏时底部滚动条应可拖动")
            if bar.value() != bar.maximum():
                raise AssertionError("默认应跟随最右端（现在）")
            if len(chart.values) != 60 or chart.bucket_minutes != 1:
                raise AssertionError(f"默认视图应为 60 个分钟点: {len(chart.values)}")
            # 视图 [现在-59m, 现在]：M0-50→9000、M0-20→6000、M0-5→4000、M0→2000，其余补 0
            expected_tail = [9000.0, 6000.0, 4000.0, 2000.0]
            got_tail = [chart.values[7], chart.values[37], chart.values[52], chart.values[57]]
            if got_tail != expected_tail:
                raise AssertionError(f"最近 60 分钟曲线数据/补 0 错误: {got_tail}")
            if chart.values[58:] != [0.0, 0.0]:
                raise AssertionError(f"尚未到达的分钟应补 0: {chart.values[55:]}")
            # 拖动滚动条到最左端：显示最早的历史，且无数据的时间为 0
            bar.setValue(0)
            if chart.values[0] != 15000.0:
                raise AssertionError(f"拖到最左应显示最早一小时的数据: {chart.values[:3]}")
            if any(value != 0.0 for value in chart.values[1:]):
                raise AssertionError(f"无数据的分钟应补 0: {chart.values[:5]}")
            app.processEvents()
            # 查看历史时不跟随现在：时间前移后起点保持
            started = chart.view_start_minute
            reopened.render_now(10.0)
            if chart.view_start_minute != started:
                raise AssertionError("拖到历史区间后刷新不应跳回现在")
            bar.setValue(bar.maximum())
            # 小时制聚合：全部历史分钟桶求和
            for _ in range(3):
                chart.zoom_out()
            if chart.bucket_minutes != 60:
                raise AssertionError("缩小后应为小时制")
            if abs(sum(chart.values) - 36000.0) > 1e-6:
                raise AssertionError(f"小时制应聚合全部历史收益: {sum(chart.values)}")
            # 重置需二次确认，并清空历史与落盘文件
            reopened._on_reset_clicked()
            if reopened._reset_button.text() != "确认重置？":
                raise AssertionError("首次点击重置应进入确认态")
            reopened._on_reset_clicked()
            if "+2,000 EXP" in reopened._metric_labels["total"].text():
                raise AssertionError("二次确认后应清空累计")
            if reopened._trend.has_history:
                raise AssertionError("确认重置后应清空历史曲线")
            if reopened._metric_labels["rate_10m"].text() != "0 EXP":
                raise AssertionError(
                    f"重置后分段收益应归零: {reopened._metric_labels['rate_10m'].text()}"
                )
            if ExpHistory(history_path, clock=lambda: wall[0]).total() != 0.0:
                raise AssertionError("确认重置后落盘历史应清空")
        finally:
            reopened.close()
    app.processEvents()
    return (
        "经验页等待态/1Hz 节流、分段收益显示最近窗口 EXP、曲线分钟↔小时缩放、"
        "滚动条拖动与补 0、7 天历史持久化/重开恢复与二次确认重置全部正确"
    )


def job_skill_loading() -> str:
    app = _app()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        # 预置一个自定义 Buff，验证职业载入不会把它冲掉。
        default_buff = json.loads(Path(DEFAULT_BUFF_PROFILE_PATH).read_text(encoding="utf-8"))
        default_buff["buffs"] = [
            {
                "name": "宠物药",
                "keys": ["home"],
                "interval_sec": 1800.0,
                "first_delay_sec": 3.0,
                "press_sec": 0.06,
                "cast_lock_sec": 0.6,
                "enabled": True,
            }
        ]
        (root / "buff_profile.json").write_text(
            json.dumps(default_buff, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        commands: list[tuple[str, dict]] = []
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: commands.append((kind, payload)),
            penalty_provider=lambda: {},
            config_dir=root,
        )
        try:
            app.processEvents()
            if panel._catalog is None:
                raise AssertionError(f"技能目录应默认可用: {panel._catalog_error}")
            job_index = panel._job_combo.findData(230)
            if job_index < 0:
                raise AssertionError("职业下拉缺少牧师 230")
            panel._job_combo.setCurrentIndex(job_index)
            app.processEvents()
            if "牧师" not in panel._job_note.text():
                raise AssertionError(f"职业说明未更新: {panel._job_note.text()}")

            def skill_col(name: str, column: int) -> int:
                for row in range(panel._skill_table.rowCount()):
                    item = panel._skill_table.item(row, 1)
                    if item is not None and item.text() == name:
                        return row
                raise AssertionError(f"技能表缺少 {name}")

            arrow_row = skill_col("圣箭术", 1)
            heal_row = skill_col("群体治愈", 1)
            if panel._skill_table.item(arrow_row, 0).checkState() != QtCore.Qt.Unchecked:
                raise AssertionError("新载入技能默认不应勾选")
            if panel._skill_table.item(heal_row, 4).text() != "300":
                raise AssertionError(
                    f"群体治愈射程未自动填充: {panel._skill_table.item(heal_row, 4).text()}"
                )

            def buff_row(name: str) -> int:
                for row in range(panel._buff_table.rowCount()):
                    item = panel._buff_table.item(row, 0)
                    if item is not None and item.text() == name:
                        return row
                raise AssertionError(f"Buff 表缺少 {name}")

            protect_row = buff_row("神之保护")
            bless_row = buff_row("祝福")
            shield_row = buff_row("魔法盾")
            pet_row = buff_row("宠物药")
            if panel._buff_table.item(protect_row, 2).text() != "295.0":
                raise AssertionError(
                    f"神之保护周期应为 295s: {panel._buff_table.item(protect_row, 2).text()}"
                )
            if panel._buff_table.item(bless_row, 2).text() != "195.0":
                raise AssertionError(
                    f"祝福周期应为 195s: {panel._buff_table.item(bless_row, 2).text()}"
                )
            if panel._buff_table.item(shield_row, 2).text() != "595.0":
                raise AssertionError(
                    f"魔法盾周期应为 595s: {panel._buff_table.item(shield_row, 2).text()}"
                )
            if panel._buff_table.item(pet_row, 6).checkState() != QtCore.Qt.Checked:
                raise AssertionError("自定义 Buff 宠物药被冲掉")

            # 全部未勾选 → 拒绝保存
            panel._save_combat()
            if (root / "combat_profile.json").exists() or "至少勾选启用一个技能" not in panel.status.text():
                raise AssertionError(f"全未勾选未拦截: {panel.status.text()}")
            # 勾选启用但未填按键 → 拒绝保存
            panel._skill_table.item(arrow_row, 0).setCheckState(QtCore.Qt.Checked)
            panel._save_combat()
            if (root / "combat_profile.json").exists() or "未填写按键" not in panel.status.text():
                raise AssertionError(f"启用未填按键未拦截: {panel.status.text()}")
            if any(kind == "reload_combat" for kind, _ in commands):
                raise AssertionError("校验失败不应投递 reload_combat")

            def set_cell(table, row: int, col: int, text: str) -> None:
                table.item(row, col).setText(text)

            set_cell(panel._skill_table, arrow_row, 2, "a")
            set_cell(panel._skill_table, arrow_row, 4, "120")
            set_cell(panel._skill_table, arrow_row, 5, "0")
            set_cell(panel._skill_table, arrow_row, 6, "80")
            set_cell(panel._skill_table, arrow_row, 7, "60")
            set_cell(panel._skill_table, heal_row, 2, "s")
            app.processEvents()
            panel._save_combat()
            combat_payload = read_json(root / "combat_profile.json", {}) or {}
            saved_skills = {
                int(item["skill_id"]): item
                for item in (combat_payload.get("combat") or {}).get("skills") or []
                if item.get("skill_id") is not None
            }
            if 2301005 not in saved_skills or saved_skills[2301005]["key"] != "a":
                raise AssertionError(f"圣箭术未正确保存: {saved_skills.get(2301005)}")
            arrow_saved = saved_skills[2301005]
            if not arrow_saved.get("enabled") or not arrow_saved.get("calibrated"):
                raise AssertionError(f"手填范围应标记 calibrated/enabled: {arrow_saved}")
            if arrow_saved.get("range_source") != "manual":
                raise AssertionError(f"缺范围技能手填后来源应为 manual: {arrow_saved}")
            if saved_skills.get(2301002, {}).get("enabled") is not False:
                raise AssertionError("未勾选的群体治愈应以 enabled=false 保存")
            if saved_skills.get(2301002, {}).get("key") != "s":
                raise AssertionError("未勾选技能的按键应保留")
            if ("reload_combat", {}) not in commands:
                raise AssertionError("保存技能未投递 reload_combat")
            profile = read_json(root / "character_profile.json", {}) or {}
            if profile.get("job_id") != 230 or "main_skill_id" in profile:
                raise AssertionError(f"character_profile 职业保存异常: {profile}")

            set_cell(panel._buff_table, bless_row, 1, "2")
            panel._buff_table.item(bless_row, 6).setCheckState(QtCore.Qt.Checked)
            panel._save_buff()
            buff_payload = read_json(root / "buff_profile.json", {}) or {}
            saved_buffs = {item.get("name"): item for item in buff_payload.get("buffs") or []}
            if "祝福" not in saved_buffs or saved_buffs["祝福"]["keys"] != ["2"]:
                raise AssertionError(f"祝福 Buff 未正确保存: {saved_buffs.get('祝福')}")
            if not saved_buffs["祝福"].get("enabled"):
                raise AssertionError("祝福应保存为 enabled=true")
            if "魔法盾" in saved_buffs:
                raise AssertionError("未填按键的魔法盾不应写入 buff_profile")
            if "宠物药" not in saved_buffs:
                raise AssertionError("自定义 Buff 宠物药应保留")
            if ("reload_buff", {}) not in commands:
                raise AssertionError("保存 Buff 未投递 reload_buff")
        finally:
            panel.close()

        # 重建面板：职业/勾选/按键/手填范围/Buff 周期与按键自动恢复
        panel2 = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
        )
        try:
            app.processEvents()
            if panel2._job_combo.currentData() != 230:
                raise AssertionError(f"重启后职业未恢复: {panel2._job_combo.currentData()}")

            def row_by_name(table, col: int, name: str) -> int:
                for row in range(table.rowCount()):
                    item = table.item(row, col)
                    if item is not None and item.text() == name:
                        return row
                raise AssertionError(f"恢复后缺少 {name}")

            arrow_row = row_by_name(panel2._skill_table, 1, "圣箭术")
            if panel2._skill_table.item(arrow_row, 2).text() != "a":
                raise AssertionError("重启后圣箭术按键未恢复")
            if panel2._skill_table.item(arrow_row, 0).checkState() != QtCore.Qt.Checked:
                raise AssertionError("重启后圣箭术启用状态未恢复")
            if panel2._skill_table.item(arrow_row, 4).text() != "120":
                raise AssertionError(
                    f"重启后手填范围未恢复: {panel2._skill_table.item(arrow_row, 4).text()}"
                )
            heal_row = row_by_name(panel2._skill_table, 1, "群体治愈")
            if panel2._skill_table.item(heal_row, 0).checkState() != QtCore.Qt.Unchecked:
                raise AssertionError("重启后未勾选状态未恢复")
            if panel2._skill_table.item(heal_row, 2).text() != "s":
                raise AssertionError("重启后未勾选技能按键未恢复")
            bless_row = row_by_name(panel2._buff_table, 0, "祝福")
            if panel2._buff_table.item(bless_row, 1).text() != "2":
                raise AssertionError("重启后祝福按键未恢复")
            if panel2._buff_table.item(bless_row, 6).checkState() != QtCore.Qt.Checked:
                raise AssertionError("重启后祝福启用状态未恢复")
            panel2._skill_table.item(arrow_row, 0).setCheckState(QtCore.Qt.Unchecked)
            panel2._save_combat()
            if "至少勾选启用一个技能" not in panel2.status.text():
                raise AssertionError(f"全禁用未拦截: {panel2.status.text()}")

            # 切换职业不叠加：牧师 230 → 法师冰雷 220 → 牧师 230
            catalog = panel2._catalog
            expected_220 = len(catalog.combat_rows(220))
            panel2._job_combo.setCurrentIndex(panel2._job_combo.findData(220))
            app.processEvents()
            if panel2._skill_table.rowCount() != expected_220:
                raise AssertionError(
                    f"切换职业后技能行数应={expected_220}，实际={panel2._skill_table.rowCount()}"
                )
            names_220 = [
                panel2._skill_table.item(row, 1).text()
                for row in range(panel2._skill_table.rowCount())
            ]
            if "圣箭术" in names_220 or len(names_220) != len(set(names_220)):
                raise AssertionError(f"切换职业后技能叠加/残留: {names_220}")
            if panel2._buff_table.rowCount() != len(catalog.buff_rows(220)) + 1:
                raise AssertionError(
                    f"切换职业后 Buff 行数异常: {panel2._buff_table.rowCount()}"
                )
            panel2._job_combo.setCurrentIndex(panel2._job_combo.findData(230))
            app.processEvents()
            expected_230 = len(catalog.combat_rows(230))
            if panel2._skill_table.rowCount() != expected_230:
                raise AssertionError(
                    f"切回牧师后技能行数应={expected_230}，实际={panel2._skill_table.rowCount()}"
                )
            names_230 = [
                panel2._skill_table.item(row, 1).text()
                for row in range(panel2._skill_table.rowCount())
            ]
            if len(names_230) != len(set(names_230)) or names_230.count("圣箭术") != 1:
                raise AssertionError(f"切回牧师后技能重复: {names_230}")
        finally:
            panel2.close()

        # 目录缺失时 UI 优雅降级，不阻塞其他配置页
        bad_panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
            skill_catalog_path=root / "missing_catalog.json",
        )
        try:
            app.processEvents()
            if bad_panel._catalog is not None or "技能目录不可用" not in bad_panel._job_note.text():
                raise AssertionError(f"目录缺失未优雅降级: {bad_panel._job_note.text()}")
            if bad_panel._load_job_button.isEnabled():
                raise AssertionError("目录缺失时载入按钮应禁用")
        finally:
            bad_panel.close()
    return "牧师职业自动载入技能/Buff、启用勾选、按键/手填范围保留、保存校验、重启恢复与目录缺失降级全部生效"


def ui_layout_modernized() -> str:
    """现代布局自检：分组 Tab、技能详情编辑、Buff 复选启用、可折叠卡片、统一顶栏/底栏。"""
    from ui_tools.widgets import Card

    app = _app()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
        )
        panel.show()
        app.processEvents()
        try:
            if panel.tabs.count() != 5:
                raise AssertionError(f"面板应为 5 个分组 Tab: {panel.tabs.count()}")
            if [panel.tabs.tabText(i) for i in range(5)] != ["打怪", "地图", "安全", "守卫", "系统"]:
                raise AssertionError("分组 Tab 文案不符")
            if panel._system_tabs.count() != 4:
                raise AssertionError("系统子 Tab 应为 4 个")

            # 技能主表 5 列 + 下方详情编辑：改详情 → 写回隐藏列（保存仍读同一张表）
            panel._add_skill_row()
            row = panel._skill_table.rowCount() - 1
            detail_reach = panel._skill_detail_fields[4]
            detail_reach.setValue(175.0)
            app.processEvents()
            if panel._skill_table.item(row, 4).text() != "175":
                raise AssertionError(
                    f"技能详情编辑器未写回隐藏列: {panel._skill_table.item(row, 4).text()}"
                )
            detail_aoe = panel._skill_detail_fields[11]
            detail_aoe.setValue(4)
            app.processEvents()
            if panel._skill_table.item(row, 11).text() != "4":
                raise AssertionError("群攻数详情未写回隐藏列")
            # 反向：表格隐藏列变化 → 详情同步
            panel._skill_table.item(row, 8).setText("420")
            app.processEvents()
            if int(panel._skill_detail_fields[8].value()) != 420:
                raise AssertionError(f"技能表隐藏列改动未同步到详情: {panel._skill_detail_fields[8].value()}")

            # Buff 表：启用列为复选框，不依赖手输 1/0
            panel._add_buff_row()
            buff_row = panel._buff_table.rowCount() - 1
            enabled_item = panel._buff_table.item(buff_row, 6)
            if not (enabled_item.flags() & QtCore.Qt.ItemIsUserCheckable):
                raise AssertionError("Buff 启用列不是复选框")
            enabled_item.setCheckState(QtCore.Qt.Unchecked)
            app.processEvents()
            if panel._buff_row_enabled(buff_row):
                raise AssertionError("Buff 取消勾选后仍判为启用")

            # 可折叠高级区默认收起，点击/接口可展开
            cards = [card for card in panel.findChildren(Card) if card.header_button is not None]
            if len(cards) < 3:
                raise AssertionError(f"可折叠卡片过少: {len(cards)}")
            if not all(not card.expanded for card in cards):
                raise AssertionError("高级区默认应折叠收起")
            cards[0].set_expanded(True)
            app.processEvents()
            if not cards[0].expanded or cards[0]._content.isHidden():  # noqa: SLF001
                raise AssertionError("折叠卡片展开失败")
            cards[0].set_expanded(False)
            app.processEvents()
            if cards[0].expanded or not cards[0]._content.isHidden():  # noqa: SLF001
                raise AssertionError("折叠卡片收起失败")

            # 吸底保存条存在，且生效方式徽章已落到卡片标题旁
            save_bars = panel.findChildren(QtWidgets.QFrame, "saveBar")
            if len(save_bars) < 4:
                raise AssertionError(f"吸底保存条数量不足: {len(save_bars)}")
            if panel._header_bar.objectName() != "headerBar":
                raise AssertionError("面板顶栏未使用全局 Header Bar 样式")
            panel.refresh(snapshot)
            app.processEvents()
            if not panel._owner_label.styleSheet():
                raise AssertionError("掌权徽章未应用徽章样式")
        finally:
            panel.close()
            app.processEvents()

        # HUD：全局顶栏/横幅/底栏复用面板控件，无重复状态区
        window = HudWindow(
            snapshot_provider=lambda: snapshot,
            topology_provider=lambda map_id: None,
            compiled_provider=lambda map_id: None,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
        )
        try:
            if window._header_bar.objectName() != "headerBar":
                raise AssertionError("HUD 全局顶栏缺失")
            if window._header_bar is not window.panel._header_bar:
                raise AssertionError("HUD 与控制面板应复用同一条顶栏")
            if window.link_label is not window.panel._link_label:
                raise AssertionError("HUD 连接摘要应与面板复用同一控件")
            if window.stale_label is not window.panel._stale_label:
                raise AssertionError("HUD 停滞告警应与面板复用同一横幅")
            if window.panel.status.parent() is None or window.panel.status.parent().objectName() != "bottomBar":
                raise AssertionError("保存反馈应归入全局底部状态栏")
            window.show()
            app.processEvents()
            window.refresh_once()
            app.processEvents()
            if window.tabs.count() != 3:
                raise AssertionError("左侧主视图应保留拓扑/视觉/经验统计三个分段")
            tab_names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
            if not any("经验统计" in name for name in tab_names):
                raise AssertionError(f"缺少经验统计 Tab: {tab_names}")
            window._toggle_panel_collapsed(True)
            if not window.panel.isHidden():
                raise AssertionError("右栏折叠未生效")
            window._toggle_panel_collapsed(False)
            if window.panel.isHidden():
                raise AssertionError("右栏展开未生效")
            if window.grab().isNull():
                raise AssertionError("现代化布局离屏渲染失败")
        finally:
            window.close()
            app.processEvents()
    return "5 分组 Tab / 技能主表+详情编辑 / Buff 复选启用 / 可折叠高级区 / 吸底保存条 / 统一顶栏底栏与右栏折叠全部正常"


def teleport_ui_settings() -> str:
    """角色与职业：法师系职业才显示瞬移开关/按键；启用+有效按键保存即开启并热重载。"""
    from planner.skill_catalog import is_mage_job, job_has_teleport_skill

    if not (is_mage_job(230) and is_mage_job(220) and is_mage_job(1200)):
        raise AssertionError("法师系职业识别遗漏（230/220/1200）")
    if is_mage_job(100) or is_mage_job(300) or is_mage_job(None):
        raise AssertionError("非法师职业不应识别为法师系")
    if not (job_has_teleport_skill(230) and job_has_teleport_skill(220) and job_has_teleport_skill(210)):
        raise AssertionError("牧师/冰雷/火毒应识别为有瞬移技能的职业")
    if job_has_teleport_skill(100) or job_has_teleport_skill(200) or job_has_teleport_skill(None):
        raise AssertionError("战士/一转魔法师(无瞬移技能)/空职业不得识别为可瞬移职业")
    app = _app()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        physics = read_json(_ROOT / "config" / "physics_profile.json", {}) or {}
        (root / "physics_profile.json").write_text(
            json.dumps(physics, ensure_ascii=False), encoding="utf-8"
        )
        character = {
            "job_id": 230,
            "job_name": "牧师",
            "include_previous_jobs": True,
            "buff_renew_lead_sec": 5.0,
        }
        (root / "character_profile.json").write_text(
            json.dumps(character, ensure_ascii=False), encoding="utf-8"
        )
        commands: list[tuple[str, dict]] = []
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: commands.append((kind, payload)),
            penalty_provider=lambda: {},
            config_dir=root,
        )
        panel.show()
        app.processEvents()
        try:
            if not panel._teleport_row.isVisible():
                raise AssertionError("法师系职业（牧师 230）应显示瞬移设置")
            if panel._teleport_enabled_check.isChecked():
                raise AssertionError("物理配置默认关闭时 UI 瞬移开关应为关闭")
            expected_default_key = str(
                (physics.get("teleport") or {}).get("key") or ""
            ).strip().lower()
            if panel._teleport_key_edit.text() != expected_default_key:
                raise AssertionError(
                    f"应从物理配置载入默认瞬移按键: {panel._teleport_key_edit.text()!r} "
                    f"!= {expected_default_key!r}"
                )
            if panel._teleport_key_edit.isEnabled():
                raise AssertionError("未勾选启用前瞬移按键输入应禁用")

            # 勾选启用但未填按键：阻止保存且不写盘/不热重载
            panel._teleport_enabled_check.setChecked(True)
            panel._teleport_key_edit.setText("")
            if not panel._teleport_key_edit.isEnabled():
                raise AssertionError("勾选启用后瞬移按键输入应可编辑")
            def prepare_first_skill() -> None:
                if panel._skill_table.rowCount() == 0:
                    panel._add_skill_row()
                panel._skill_table.item(0, 0).setCheckState(QtCore.Qt.Checked)
                panel._skill_table.item(0, 2).setText("a")
                for col, value in ((4, "120"), (5, "20"), (6, "80"), (7, "60")):
                    panel._skill_table.item(0, col).setText(value)

            prepare_first_skill()
            panel._save_combat()
            if "未填写瞬移技能按键" not in panel.status.text():
                raise AssertionError(f"启用但未填按键应拦截: {panel.status.text()}")
            if any(kind == "reload_teleport" for kind, _ in commands):
                raise AssertionError("校验失败不应投递 reload_teleport")

            # 填有效按键并保存 → character_profile.mobility.enabled=true / key=q（与物理/模式覆盖解耦）
            panel._teleport_key_edit.setText("q")
            panel._save_combat()
            saved = read_json(root / "character_profile.json", {}) or {}
            tp = saved.get("mobility") or {}
            if tp.get("enabled") is not True or tp.get("key") != "q":
                raise AssertionError(f"位移能力未写入 character_profile.mobility: {tp}")
            if tp.get("kind") != "teleport" or float(tp.get("horizontal_dist_px", 0)) <= 0:
                raise AssertionError(f"迁移 mobility 应保留位移类型与几何: {tp}")
            if ("reload_teleport", {}) not in commands:
                raise AssertionError("保存瞬移设置未投递 reload_teleport")

            # 切换到非法师职业：设置行隐藏，保存自动关闭瞬移并保留按键
            idx = panel._job_combo.findData(100)
            if idx < 0:
                raise AssertionError("技能目录缺少战士(100)职业")
            panel._job_combo.setCurrentIndex(idx)
            app.processEvents()
            if panel._teleport_row.isVisible():
                raise AssertionError("非法师职业（战士 100）不应显示瞬移设置")
            prepare_first_skill()
            panel._save_combat()
            saved = read_json(root / "character_profile.json", {}) or {}
            tp = saved.get("mobility") or {}
            if tp.get("enabled") is not False or tp.get("key") != "q":
                raise AssertionError(f"非法师职业保存应关闭瞬移并保留按键: {tp}")
        finally:
            panel.close()
            app.processEvents()
    return "仅法师系显示瞬移开关/按键；启用+有效按键保存即开启并热重载；非法师保存自动关闭"


def clustering_ui_and_runtime() -> str:
    """聚怪定位 UI：载入/校验/保存落盘，聚怪与瞬移运行态标签随只读快照刷新。"""
    app = _app()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for fname in ("combat_profile.json", "physics_profile.json", "character_profile.json"):
            source = _ROOT / "config" / fname
            if source.exists():
                (root / fname).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        commands: list[tuple[str, dict]] = []
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: commands.append((kind, payload)),
            penalty_provider=lambda: {},
            config_dir=root,
        )
        panel.show()
        app.processEvents()
        try:
            fields = panel._cluster_fields
            if fields["enabled"].isChecked() != bool(
                (read_json(root / "combat_profile.json", {}) or {})
                .get("combat", {})
                .get("clustering", {})
                .get("enabled", False)
            ):
                raise AssertionError("聚怪启用勾选状态应与 combat_profile 默认配置一致")
            if fields["target_names"].text().strip():
                raise AssertionError("默认适配所有怪物时名称白名单应为空")
            # 非法的上下界：阻止保存且不投递热重载
            fields["dy_min_px"].setValue(50.0)
            fields["dy_max_px"].setValue(10.0)
            panel._save_combat()
            if "垂直下界" not in panel.status.text():
                raise AssertionError(f"上下界倒置未拦截: {panel.status.text()}")
            if any(kind == "reload_combat" for kind, _ in commands):
                raise AssertionError("校验失败不应投递 reload_combat")
            # 修正并保存：参数落盘到 combat.clustering
            fields["dy_min_px"].setValue(-50.0)
            fields["dy_max_px"].setValue(100.0)
            fields["min_cluster_size"].setValue(4)
            fields["target_names"].setText("蓝蘑菇, 绿蘑菇")
            fields["use_teleport"].setChecked(False)
            panel._save_combat()
            saved = (read_json(root / "combat_profile.json", {}) or {}).get("combat", {})
            clustering = saved.get("clustering") or {}
            if (
                clustering.get("min_cluster_size") != 4
                or clustering.get("dy_min_px") != -50.0
                or clustering.get("dy_max_px") != 100.0
                or clustering.get("target_names") != ["蓝蘑菇", "绿蘑菇"]
                or clustering.get("use_teleport") is not False
            ):
                raise AssertionError(f"聚怪参数未正确落盘: {clustering}")
            if ("reload_combat", {}) not in commands:
                raise AssertionError("保存聚怪参数未投递 reload_combat")
            # 运行态标签：走位聚怪 / 失败冷却 / 瞬移确认与冷却
            features = {
                "teleport_enabled": True,
                "teleport_available": True,
                "teleport_key": "e",
                "teleport_active": True,
                "teleport_cooldown_sec": 0.0,
                "clustering_enabled": True,
                "clustering_names": 0,
                "clustering_lure_active": True,
                "clustering_settle_sec": 0.0,
                "clustering_cooldown_sec": 0.0,
            }
            panel.refresh(replace(snapshot, combat={"reason": "cluster_lure", "features": features}))
            if "走位聚怪中" not in panel._cluster_status_label.text():
                raise AssertionError(f"聚怪走位态未显示: {panel._cluster_status_label.text()}")
            if "确认位移中" not in panel._teleport_status_label.text():
                raise AssertionError(f"瞬移确认态未显示: {panel._teleport_status_label.text()}")
            cooled = dict(features)
            cooled.update(
                clustering_lure_active=False,
                clustering_cooldown_sec=1.5,
                teleport_active=False,
                teleport_cooldown_sec=0.8,
            )
            panel.refresh(
                replace(snapshot, combat={"reason": "attack", "features": cooled})
            )
            if "失败冷却中" not in panel._cluster_status_label.text():
                raise AssertionError(f"聚怪冷却态未显示: {panel._cluster_status_label.text()}")
            if "冷却中" not in panel._teleport_status_label.text():
                raise AssertionError(f"瞬移冷却态未显示: {panel._teleport_status_label.text()}")
        finally:
            panel.close()
            app.processEvents()
    return "聚怪参数载入/校验/保存，聚怪与瞬移运行态标签随只读快照刷新正确"


def guard_panel_and_preview() -> str:
    """守卫 Tab：配置读写/校验/热重载、诊断卡片、顶栏胶囊与预览高亮离屏冒烟。"""
    import numpy as np

    from ui_tools.labels import guard_state_label, guard_strategy_label
    from ui_tools.theme import OWNER_COLORS
    from world.platform import PlatformMap, Rope

    app = _app()
    source_path = _ROOT / "config" / "guard_profile.json"
    source_text = source_path.read_text(encoding="utf-8")
    source_raw = json.loads(source_text)
    source_comment = str(source_raw.get("_comment") or "")
    default_profile = load_guard_profile_ui(source_path)
    guard_topology = PlatformMap(
        _MAP_ID,
        [],
        [
            Rope(11, 300.0, 100.0, 500.0, False),
            Rope(22, 900.0, 100.0, 500.0, False),
        ],
    )
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        (root / "guard_profile.json").write_text(source_text, encoding="utf-8")
        commands: list[tuple[str, dict]] = []
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: commands.append((kind, payload)),
            penalty_provider=lambda: {},
            topology_provider=lambda map_id: guard_topology
            if map_id == _MAP_ID
            else None,
            config_dir=root,
        )
        panel.show()
        app.processEvents()
        panel.refresh(snapshot)
        app.processEvents()
        try:
            tab_texts = [panel.tabs.tabText(i) for i in range(panel.tabs.count())]
            if panel.tabs.count() != 5 or "守卫" not in tab_texts:
                raise AssertionError(f"配置面板应包含守卫 Tab: {tab_texts}")
            if panel._guard_rules_table.rowCount() != len(default_profile["guards"]):
                raise AssertionError(
                    f"默认 guard_profile 规则数不符: {panel._guard_rules_table.rowCount()}"
                )
            if (
                panel._guard_fields["confirm_frames"].value()
                != int(default_profile["confirm_frames"])
            ):
                raise AssertionError("默认 confirm_frames 未正确载入")
            if "谢尔德" not in panel._guard_detail_fields["yolo_classes"].text():
                raise AssertionError(
                    f"选中首行应载入 detail: {panel._guard_detail_fields['yolo_classes'].text()}"
                )
            # 旧版「挂绳避险与主动消除」UI 已移除，配置字段仍应保留兼容
            for legacy_attr in (
                "_guard_rope_enabled_check",
                "_guard_active_clear_enabled_check",
                "_guard_test_clear_button",
            ):
                if hasattr(panel, legacy_attr):
                    raise AssertionError(f"旧版守卫 UI 控件应已删除: {legacy_attr}")
            if (
                panel._guard_clear_steps_table.rowCount() != 0
                or panel._guard_clear_add_type_combo.currentData() != "move_to"
                or panel._guard_clear_preset_combo.count() < 3
            ):
                raise AssertionError("消除流程面板默认控件初始化错误")
            # 预设后可直接测试当前界面步骤（无需先保存，直接发 test_guard_clear 载荷）
            panel._guard_clear_preset_combo.setCurrentIndex(
                panel._guard_clear_preset_combo.findData("click_confirm")
            )
            panel._guard_clear_preset_button.click()
            app.processEvents()
            if panel._guard_clear_steps_table.rowCount() != 2:
                raise AssertionError("预设应生成 2 步点击确认流程")
            before_test = len(commands)
            panel._guard_clear_test_button.click()
            app.processEvents()
            test_cmds = [
                (kind, payload)
                for kind, payload in commands[before_test:]
                if kind == "test_guard_clear"
            ]
            if (
                not test_cmds
                or test_cmds[-1][1].get("guard_key") not in {"guard_shield", "guard_heishan"}
                or len(test_cmds[-1][1].get("clear_steps") or []) != 2
            ):
                raise AssertionError(f"测试按钮未发送当前步骤流载荷: {commands[before_test:]}")
            if "步骤流测试指令" not in panel.status.text():
                raise AssertionError(f"测试按钮状态提示缺失: {panel.status.text()}")
            panel._guard_clear_preset_combo.setCurrentIndex(
                panel._guard_clear_preset_combo.findData("none")
            )
            panel._guard_clear_preset_button.click()
            app.processEvents()
            if panel._guard_clear_steps_table.rowCount() != 0:
                raise AssertionError("无流程预设应清空步骤")

            panel._add_guard_rule()
            app.processEvents()
            row = panel._guard_rules_table.rowCount() - 1
            if panel._guard_rules_table.item(row, 0).text() != "new_guard":
                raise AssertionError("添加规则默认行错误")
            table = panel._guard_rules_table
            table.item(row, 0).setText("guard_test")
            table.item(row, 1).setText("测试守卫")
            table.item(row, 2).setText("77")
            table.item(row, 3).setText("evade")
            table.item(row, 4).setText("aoe_only")
            table.item(row, 5).setText("220")
            table.item(row, 6).setText("alert_pause")
            panel._guard_detail_fields["yolo_classes"].setText("测试怪, test_guard")
            panel._guard_detail_fields["match_keywords"].setText("测试, guard")
            panel._guard_detail_fields["template_paths"].setText(
                "assets/templates/guard/test.png"
            )
            panel._guard_fields["enabled"].setChecked(True)
            panel._guard_fields["template_threshold"].setValue(0.82)
            before_save = len(commands)
            panel._guard_save_button.click()
            app.processEvents()
            if ("reload_guard", {}) not in commands[before_save:]:
                raise AssertionError(f"保存守卫未投递 reload_guard: {commands[before_save:]}")
            raw_saved = read_json(root / "guard_profile.json", {}) or {}
            if raw_saved.get("_comment") != source_comment:
                raise AssertionError("保存守卫配置未保留 _comment")
            if any(path.suffix == ".tmp" for path in root.iterdir()):
                raise AssertionError("原子写后残留临时文件")
            saved = load_guard_profile_ui(root / "guard_profile.json")
            if saved.get("enabled") is not True or abs(saved["template_threshold"] - 0.82) > 1e-6:
                raise AssertionError(f"守卫全局参数未正确保存: {saved}")
            test_rule = next(
                (item for item in saved["guards"] if item["key"] == "guard_test"), None
            )
            if test_rule is None:
                raise AssertionError(f"新增规则未落盘: {saved['guards']}")
            if (
                test_rule["display_name"] != "测试守卫"
                or test_rule["priority"] != 77
                or test_rule["strategy"] != "evade"
                or test_rule["prefer_skill_mode"] != "aoe_only"
                or abs(test_rule["safe_dist_px"] - 220.0) > 1e-6
                or test_rule["on_timeout"] != "alert_pause"
                or test_rule["yolo_classes"] != ["测试怪", "test_guard"]
                or test_rule["match_keywords"] != ["测试", "guard"]
                or test_rule["template_paths"] != ["assets/templates/guard/test.png"]
            ):
                raise AssertionError(f"规则字段保存错误: {test_rule}")
            if saved["rope_evade"] != default_profile["rope_evade"]:
                raise AssertionError(
                    f"删除旧 UI 后挂绳避险配置应原样保留: {saved['rope_evade']}"
                )
            if saved["active_clear"] != default_profile["active_clear"]:
                raise AssertionError(
                    f"删除旧 UI 后旧版主动消除配置应原样保留: {saved['active_clear']}"
                )

            # 非法 strategy：拦截并保留磁盘旧配置
            table.item(row, 3).setText("bad_strategy")
            before_bad = len(commands)
            panel._guard_save_button.click()
            app.processEvents()
            if "strategy" not in panel.status.text():
                raise AssertionError(f"非法 strategy 未提示: {panel.status.text()}")
            if len(commands) != before_bad:
                raise AssertionError("非法 strategy 不应投递 reload_guard")
            unchanged = read_json(root / "guard_profile.json", {}) or {}
            if unchanged["guards"][-1]["strategy"] != "evade":
                raise AssertionError("非法保存覆盖了磁盘旧配置")
            table.item(row, 3).setText("evade")

            # 重复 key：拦截且不落盘
            panel._add_guard_rule()
            app.processEvents()
            dup_row = table.rowCount() - 1
            table.item(dup_row, 0).setText("guard_test")
            panel._guard_save_button.click()
            app.processEvents()
            if "重复" not in panel.status.text():
                raise AssertionError(f"重复 key 未提示: {panel.status.text()}")
            if len(commands) != before_bad:
                raise AssertionError("重复 key 不应投递 reload_guard")
            table.setCurrentCell(dup_row, 0)
            app.processEvents()
            panel._delete_guard_rule()
            app.processEvents()
            if table.rowCount() != 3:
                raise AssertionError(f"删除重复行后行数错误: {table.rowCount()}")

            # 重新加载：放弃未保存修改
            panel._guard_fields["template_threshold"].setValue(0.5)
            panel._guard_reload_button.click()
            app.processEvents()
            if abs(panel._guard_fields["template_threshold"].value() - 0.82) > 1e-6:
                raise AssertionError(
                    f"重新加载未恢复磁盘值: {panel._guard_fields['template_threshold'].value()}"
                )

            # 删除测试规则并再次保存
            for index in range(table.rowCount()):
                item = table.item(index, 0)
                if item is not None and item.text() == "guard_test":
                    table.setCurrentCell(index, 0)
                    break
            app.processEvents()
            panel._delete_guard_rule()
            app.processEvents()
            panel._guard_save_button.click()
            app.processEvents()
            saved_after_delete = load_guard_profile_ui(root / "guard_profile.json")
            if any(item["key"] == "guard_test" for item in saved_after_delete["guards"]):
                raise AssertionError("删除规则后仍残留在配置中")
            if len(saved_after_delete["guards"]) != len(default_profile["guards"]):
                raise AssertionError(
                    f"删除规则后应保留默认规则: {len(saved_after_delete['guards'])}"
                )

            # config_io 直接校验非法输入
            bad_path = root / "bad_guard.json"
            for payload in (
                {"enabled": True, "guards": [{"key": "x", "strategy": "bad"}]},
                {"enabled": True, "guards": [{"key": "x"}, {"key": "x"}]},
            ):
                try:
                    save_guard_profile(payload, bad_path)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"save_guard_profile 应拒绝非法输入: {payload}")
            if bad_path.exists():
                raise AssertionError("校验失败不应写出配置文件")

            if (
                guard_state_label("ENGAGING_KILL") != "击杀守卫"
                or guard_state_label("EVADING") != "规避守卫"
                or guard_state_label("ALERT_PAUSED") != "守卫停手"
                or guard_strategy_label("kill_priority") != "优先击杀"
            ):
                raise AssertionError("守卫状态/策略中文标签映射错误")

            # 运行态诊断卡片：只读快照刷新
            diag_guard = {
                "enabled": True,
                "state": "ENGAGING_KILL",
                "guard_key": "guard_shield",
                "display_name": "谢尔德",
                "track_id": 7,
                "elapsed_sec": 12.3,
                "remaining_sec": 5.7,
                "cleared_count": 2,
                "timeout_count": 1,
                "last_reason": "engage_kill",
                "template_available": True,
                "error": "",
                "rules_count": 2,
                "safe_rope_id": 22,
                "safe_rope_y_pct": 60.0,
                "rope_evading": True,
                "active_clear_phase": "press_inventory_open",
                "active_clear_source": "auto",
                "active_clear_last_reason": "",
            }
            active_guard = {
                "guard_key": "guard_shield",
                "display_name": "谢尔德",
                "name": "谢尔德",
                "track_id": 7,
                "score": 0.91,
                "bbox": (120.0, 80.0, 180.0, 180.0),
                "attackable": True,
            }
            diag_snapshot = replace(
                snapshot,
                control_owner="Guard",
                runtime={"guard": diag_guard},
                world=replace(snapshot.world, active_guards=[active_guard]),
            )
            panel.refresh(diag_snapshot)
            app.processEvents()
            labels = panel._guard_diag_labels
            if "击杀守卫" not in labels["state"].text() or "ENGAGING_KILL" not in labels["state"].text():
                raise AssertionError(f"诊断卡状态未刷新: {labels['state'].text()}")
            if "谢尔德" not in labels["target"].text() or "#7" not in labels["target"].text():
                raise AssertionError(f"诊断卡目标未刷新: {labels['target'].text()}")
            if "12.3" not in labels["budget"].text() or "5.7" not in labels["budget"].text():
                raise AssertionError(f"诊断卡预算未刷新: {labels['budget'].text()}")
            if "2" not in labels["counts"].text() or "1" not in labels["counts"].text():
                raise AssertionError(f"诊断卡计数未刷新: {labels['counts'].text()}")
            if "engage_kill" not in labels["reason"].text():
                raise AssertionError(f"诊断卡原因未刷新: {labels['reason'].text()}")
            if "模板 可用" not in labels["health"].text():
                raise AssertionError(f"诊断卡模板状态未刷新: {labels['health'].text()}")
            if (
                "安全绳 #22" not in labels["rope"].text()
                or "60%" not in labels["rope"].text()
                or "挂绳避险中" not in labels["rope"].text()
            ):
                raise AssertionError(f"诊断卡挂绳状态未刷新: {labels['rope'].text()}")
            if (
                "打开背包" not in labels["active_clear"].text()
                or "来源 auto" not in labels["active_clear"].text()
            ):
                raise AssertionError(
                    f"诊断卡主动消除状态未刷新: {labels['active_clear'].text()}"
                )
            err_guard = dict(diag_guard, template_available=False, error="模板加载失败")
            panel.refresh(replace(diag_snapshot, runtime={"guard": err_guard}))
            app.processEvents()
            if "模板加载失败" not in labels["health"].text() or "模板 不可用" not in labels["health"].text():
                raise AssertionError(f"诊断卡错误状态未刷新: {labels['health'].text()}")
        finally:
            panel.close()
            app.processEvents()

        # HUD：Guard 胶囊、掌权徽章与预览守卫高亮（is_guard + active_guards 两条路径）
        frame = np.full((360, 640, 3), 36, dtype=np.uint8)
        guard_monster = {
            "track_id": 7,
            "cls": 30,
            "name": "谢尔德",
            "score": 0.91,
            "bbox": (120.0, 80.0, 180.0, 180.0),
            "cx": 150.0,
            "cy": 130.0,
            "dx": 50.0,
            "dy": 70.0,
            "distance": 86.0,
            "attackable": True,
            "extrapolated": False,
            "state": "live",
            "is_guard": True,
            "guard_key": "guard_shield",
            "guard_priority": 100,
            "gate_reason": "",
            "misses": 0,
        }
        normal_monster = {
            "track_id": 8,
            "cls": 0,
            "name": "普通怪",
            "score": 0.88,
            "bbox": (260.0, 80.0, 310.0, 180.0),
            "cx": 285.0,
            "cy": 130.0,
            "dx": 185.0,
            "dy": 70.0,
            "distance": 198.0,
            "attackable": True,
            "extrapolated": False,
            "state": "live",
            "is_guard": False,
            "gate_reason": "",
            "misses": 0,
        }
        guard_runtime = {
            "enabled": True,
            "state": "ENGAGING_KILL",
            "guard_key": "guard_shield",
            "display_name": "谢尔德",
            "track_id": 7,
            "elapsed_sec": 12.3,
            "remaining_sec": 5.7,
            "cleared_count": 2,
            "timeout_count": 1,
            "last_reason": "engage_kill",
            "template_available": True,
            "error": "",
            "rules_count": 2,
            "safe_rope_id": 22,
            "safe_rope_y_pct": 60.0,
            "rope_evading": True,
            "active_clear_phase": "press_attack",
            "active_clear_source": "auto",
            "active_clear_last_reason": "",
        }
        guard_snapshot = replace(
            snapshot,
            control_owner="Guard",
            frame_size=(640, 360),
            runtime={"guard": guard_runtime},
            world=replace(
                snapshot.world,
                monsters=[guard_monster, normal_monster],
                active_guards=[
                    {
                        "guard_key": "guard_shield",
                        "display_name": "谢尔德",
                        "name": "谢尔德",
                        "track_id": 7,
                        "score": 0.91,
                        "bbox": (120.0, 80.0, 180.0, 180.0),
                        "attackable": True,
                    },
                    {
                        "guard_key": "guard_heishan",
                        "display_name": "黑山老妖",
                        "name": "黑山老妖",
                        "track_id": 9,
                        "score": 0.88,
                        "bbox": (420.0, 120.0, 500.0, 220.0),
                        "attackable": True,
                    },
                ],
            ),
        )
        window = HudWindow(
            snapshot_provider=lambda: guard_snapshot,
            topology_provider=lambda map_id: guard_topology
            if map_id == _MAP_ID
            else None,
            compiled_provider=lambda map_id: None,
            frame_provider=lambda: frame,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
        )
        window.show()
        app.processEvents()
        try:
            window.tabs.setCurrentIndex(1)
            window.refresh_once()
            window.panel.refresh(guard_snapshot)
            app.processEvents()
            run_items = window.run_label.items()
            guard_items = [
                (text, color)
                for text, color in run_items
                if text.startswith("守卫:谢尔德")
            ]
            if not guard_items or "12.3s" not in guard_items[0][0]:
                raise AssertionError(f"顶栏缺少守卫活跃胶囊: {run_items}")
            if guard_items[0][1].name().lower() != OWNER_COLORS["Guard"].lower():
                raise AssertionError(
                    f"守卫胶囊配色未使用品红/紫红令牌: {guard_items[0][1].name()} != {OWNER_COLORS['Guard']}"
                )
            if "守卫处置" not in window.panel._owner_label.text():
                raise AssertionError(f"顶栏掌权未显示守卫: {window.panel._owner_label.text()}")
            if "击杀守卫" not in window.panel._guard_diag_labels["state"].text():
                raise AssertionError("HUD 面板守卫诊断未刷新")
            if "安全绳 #22" not in window.panel._guard_diag_labels["rope"].text():
                raise AssertionError("HUD 面板守卫挂绳诊断未刷新")
            if "普通攻击" not in window.panel._guard_diag_labels["active_clear"].text():
                raise AssertionError("HUD 面板守卫主动消除诊断未刷新")
            for mode in ("compact", "debug"):
                window.vision_canvas.set_view_mode(mode)
                window.vision_canvas.set_state(guard_snapshot, frame)
                app.processEvents()
                pix = window.vision_canvas.grab()
                if pix.isNull() or pix.width() <= 0:
                    raise AssertionError(f"守卫预览高亮离屏绘制失败: mode={mode}")
            if window.grab().isNull():
                raise AssertionError("含守卫快照的 HUD 整体离屏渲染失败")
        finally:
            window.close()
            app.processEvents()
    return "守卫 Tab 配置增删改/校验/原子写/热重载/重新加载、诊断卡片、顶栏守卫胶囊与预览高亮全部通过"


def runtime_teleport_cooldown_sync() -> str:
    """runtime 在交还/每帧把 Combat 与 Navigator 的瞬移剩余冷却取最大值同步。"""
    from types import SimpleNamespace

    class _Combat:
        def __init__(self, remaining: float) -> None:
            self.remaining = remaining
            self.synced = 0.0

        def teleport_cooldown_remaining(self, now: float) -> float:
            return self.remaining

        def set_teleport_cooldown_remaining(self, now: float, seconds: float) -> None:
            self.synced = max(self.synced, float(seconds))
            self.remaining = max(self.remaining, float(seconds))

    class _Nav:
        def __init__(self, remaining: float) -> None:
            self.remaining = remaining
            self.synced = 0.0

        def teleport_cooldown_remaining(self) -> float:
            return self.remaining

        def set_teleport_cooldown_remaining(self, seconds: float) -> None:
            self.synced = max(self.synced, float(seconds))
            self.remaining = max(self.remaining, float(seconds))

    combat = _Combat(0.55)
    nav = _Nav(0.0)
    stub = SimpleNamespace(_brain=SimpleNamespace(combat=combat), _navigator=nav)
    BotRuntime._sync_teleport_cooldown(stub, 7.0)  # noqa: SLF001
    if abs(nav.synced - 0.55) > 1e-6:
        raise AssertionError(f"Combat 冷却未同步给 Navigator: {nav.synced}")
    # 反向：Navigator 剩余冷却更长时应回灌给 Combat
    combat2 = _Combat(0.0)
    nav2 = _Nav(0.9)
    stub2 = SimpleNamespace(_brain=SimpleNamespace(combat=combat2), _navigator=nav2)
    BotRuntime._sync_teleport_cooldown(stub2, 8.0)  # noqa: SLF001
    if abs(combat2.synced - 0.9) > 1e-6:
        raise AssertionError(f"Navigator 冷却未同步给 Combat: {combat2.synced}")
    return "Combat ↔ Navigator 瞬移剩余冷却双向取最大同步正确"


def ui_polish_panel() -> str:
    """右侧面板/曲线精致化：暂停原因语义配色、保存栏脏状态、SpinBox 单位后缀、趋势图悬停。"""
    from PySide6 import QtCore, QtGui

    from ui_tools.exp_panel import ExpPanel, ExpTrendChart
    from ui_tools.theme import ACCENT, DANGER, WARNING
    from world.exp_history import ExpHistory

    app = _app()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        snapshot = _snapshot()
        panel = ControlPanel(
            snapshot_provider=lambda: snapshot,
            command_sink=lambda kind, payload: None,
            penalty_provider=lambda: {},
            config_dir=root,
        )
        panel.show()
        app.processEvents()
        try:
            # 1) 暂停原因横幅语义配色：startup/standby 蓝灰、pause:ui 琥珀、emergency 红。
            cases = (
                (
                    "neutral",
                    replace(snapshot, control_owner="Idle", runtime={"paused": True, "pause_reason": "startup", "last_error": ""}),
                    ACCENT,
                ),
                (
                    "neutral",
                    replace(snapshot, control_owner="Idle", runtime={"paused": True, "pause_reason": "standby", "last_error": ""}),
                    ACCENT,
                ),
                (
                    "warning",
                    replace(snapshot, control_owner="Idle", runtime={"paused": True, "pause_reason": "pause:ui", "last_error": ""}),
                    WARNING,
                ),
                (
                    "danger",
                    replace(snapshot, control_owner="Emergency", runtime={"paused": True, "last_error": "emergency:state_not_ready"}),
                    DANGER,
                ),
            )
            for expected_level, snap, tone in cases:
                panel.refresh(snap)
                app.processEvents()
                label = panel._pause_reason_label
                if label.isHidden():
                    raise AssertionError("暂停原因横幅应可见")
                qss = label.styleSheet()
                if panel._pause_reason_level != expected_level or tone not in qss:
                    raise AssertionError(
                        f"暂停原因配色错误: level={panel._pause_reason_level} expected={expected_level}, qss={qss}"
                    )
                if "border-left: 3px solid" not in qss or "background:" not in qss:
                    raise AssertionError(f"暂停原因横幅缺少淡底色/左侧细竖条: {qss}")
            panel.refresh(snapshot)
            app.processEvents()

            # 2) 保存栏脏状态：修改字段 → 显示「● 未保存更改」，保存成功 → 清除。
            save_btn = next(
                button
                for button in panel._button_save_bars
                if isinstance(button, QtWidgets.QPushButton)
                and button.text().startswith("保存感知")
            )
            bar = panel._button_save_bars[save_btn]
            if panel._is_dirty(bar):
                raise AssertionError("初始状态不应标记未保存")
            edit = panel._perception_fields["model_path"]
            edit.setText("tmp-model.onnx")
            edit.textEdited.emit("tmp-model.onnx")
            app.processEvents()
            if not panel._is_dirty(bar):
                raise AssertionError("修改字段后保存栏应显示未保存更改")
            label = panel._dirty_labels[bar]
            if label.isHidden() or "未保存更改" not in label.text():
                raise AssertionError(f"脏状态提示文案异常: {label.text()}")
            save_btn.click()
            app.processEvents()
            if panel._is_dirty(bar):
                raise AssertionError("保存成功后应清除未保存更改提示")
            if len(panel._dirty_labels) < 6 or len(panel._button_save_bars) < 6:
                raise AssertionError("各 Tab 保存栏均应绑定脏状态提示")

            # 3) SpinBox 统一单位后缀并清理标签尾部重复单位。
            if panel._perception_fields["imgsz"].suffix() != " px":
                raise AssertionError(f"imgsz 缺少 px 后缀: {panel._perception_fields['imgsz'].suffix()!r}")
            if panel._combat_fields["stand_max_vy_px"].suffix() != " px/s":
                raise AssertionError("stand_max_vy_px 缺少 px/s 后缀")
            if panel._combat_fields["hold_attack_sec"].suffix() != " s":
                raise AssertionError("hold_attack_sec 缺少 s 后缀")
            if panel._safety_fields["dead_hp_pct"].suffix() != " %":
                raise AssertionError("dead_hp_pct 缺少 % 后缀")
            dead_confirm = panel._safety_fields["dead_confirm_sec"]
            if dead_confirm.suffix() != " s" or "（秒）" in str(dead_confirm.property("fieldCaption") or ""):
                raise AssertionError(
                    f"死亡确认应改为后缀 s 且标签去重: {dead_confirm.suffix()!r} / {dead_confirm.property('fieldCaption')}"
                )
            spins = [
                widget
                for widget in panel.findChildren(QtWidgets.QWidget)
                if isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox))
            ]
            bad_suffix = [w.suffix() for w in spins if w.suffix().strip() in ("秒", "毫秒")]
            if bad_suffix:
                raise AssertionError(f"仍有中文后缀未统一: {bad_suffix}")
            suffixed = sum(1 for w in spins if w.suffix())
            if suffixed < len(spins) - 16:
                raise AssertionError(f"仍有过半数值控件缺少单位后缀: {suffixed}/{len(spins)}")
        finally:
            panel.close()
            app.processEvents()

    # 4) 经验曲线悬停十字准星/Tooltip、主色统一与空状态。
    base = 1_700_000_040.0
    wall = [base + 30.0]
    with tempfile.TemporaryDirectory() as name:
        history = ExpHistory(Path(name) / "exp_history.json", clock=lambda: wall[0])
        history.add(4000.0, when=base - 300.0)
        history.add(3000.0, when=base - 120.0)
        history.add(2000.0, when=base - 30.0)
        panel = ExpPanel(
            clock=lambda: 0.0,
            wall_clock=lambda: wall[0],
            history_path=Path(name) / "exp_history.json",
            history=history,
        )
        panel.resize(900, 660)
        panel.show()
        panel.render_now(0.0)
        app.processEvents()
        try:
            chart = panel._trend
            chart._canvas.repaint()
            app.processEvents()
            points = chart._plot_points
            if len(points) < 5:
                raise AssertionError(f"曲线绘制后应记录可悬停点位: {len(points)}")
            mid = points[len(points) // 2]
            chart.set_hover_pos(mid)
            chart._canvas.repaint()
            app.processEvents()
            if chart.hover_index() is None:
                raise AssertionError("鼠标悬停应命中最近数据点")
            hover_text = chart.hover_text()
            if "EXP/m" not in hover_text or "获得" not in hover_text or not chart._hover_time:
                raise AssertionError(f"悬停 Tooltip 文案缺少时间/收益: {hover_text}")
            image = chart._canvas.grab().toImage()
            accent_hits = 0
            warning_hits = 0
            for px in range(0, image.width(), 1):
                for py in range(0, image.height(), 1):
                    name_color = image.pixelColor(px, py).name().lower()
                    if name_color == ACCENT.lower():
                        accent_hits += 1
                    elif name_color == WARNING.lower():
                        warning_hits += 1
            if accent_hits <= 0:
                raise AssertionError("经验曲线/进度条主色未统一使用 ACCENT")
            if warning_hits > 0:
                raise AssertionError(f"经验曲线仍残留 WARNING 主色: {warning_hits}px")
        finally:
            panel.close()
            app.processEvents()
    empty = ExpTrendChart()
    empty.resize(420, 200)
    empty.show()
    app.processEvents()
    try:
        empty._canvas.repaint()
        app.processEvents()
        if empty.has_history or empty._plot_points:
            raise AssertionError("无历史时曲线不应有数据点")
        empty.set_hover_pos(QtCore.QPointF(100.0, 60.0))
        empty._canvas.repaint()
        app.processEvents()
        if empty._canvas.grab().isNull() or empty.hover_text():
            raise AssertionError("空状态应可渲染且不产生悬停数据")
    finally:
        empty.close()
        app.processEvents()
    return "暂停原因三级配色、保存栏脏状态、SpinBox 单位后缀、曲线悬停/统一主色/空状态全部正常"


_TESTS = (
    ("command_inbox", command_inbox_thread_safe),
    ("teleport_cooldown_sync", runtime_teleport_cooldown_sync),
    ("config_roundtrip", config_roundtrip),
    ("planner_blacklist", planner_blacklist),
    ("runtime_commands", runtime_commands),
    ("resume_grace", state_not_ready_resume_grace),
    ("tick_exception", tick_exception_preserves_detail),
    ("combat_contract", combat_decision_contract),
    ("calibration_session", calibration_session_synthetic),
    ("calibration_failure", calibration_session_failure),
    ("calibration_runtime", runtime_calibration_flow),
    ("engine_physics_reload", engine_physics_reload),
    ("buff_manager", buff_manager_interrupt_retry),
    ("knockback_guard", knockback_guard_flow),
    ("buff_runtime", runtime_buff_complete_and_preempt),
    ("knockback_runtime", runtime_knockback_exit_reset),
    ("log_panel", log_bus_and_panel),
    ("log_filters", log_dedup_and_filters),
    ("exp_panel", exp_panel_ui),
    ("control_panel", control_panel_offscreen),
    ("job_skill_loading", job_skill_loading),
    ("hud_panel", hud_panel_and_render_toggle),
    ("ui_layout", ui_layout_modernized),
    ("teleport_ui", teleport_ui_settings),
    ("feature_ui", clustering_ui_and_runtime),
    ("guard_ui", guard_panel_and_preview),
    ("edge_hit", _point_segment_distance),
    ("theme_contrast", theme_contrast),
    ("ui_polish_panel", ui_polish_panel),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T6.1 控制面板与指令通道自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)
    failed = 0
    for name, test in _TESTS:
        if args.only and args.only != name:
            continue
        try:
            detail = test()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"[PASS] {name}: {detail}")
    if failed:
        print(f"[RESULT] {failed} 项失败")
        return 1
    print("[RESULT] T6.1/T6.2/T6.3 控制面板、物理标定与 Buff/击退自检全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
