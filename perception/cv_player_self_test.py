"""T4.2 CV 人物定位自检：模板解析 / 缺模板降级 / 字段映射 / 朝向互证 / 异步与锁，全部离线。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.cv_player_self_test

不加载真实模板与真实画面：本地化器用测试替身注入，模板目录用临时目录构造。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time

from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket
from perception.cv_player import CvPlayerAdapter, resolve_template_dir
from perception.yolo import load_vision_profile


class _FakeClock:
    def __init__(self, start: float = 2000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _StubLocalizer:
    """vendor PlayerLocalizer 的最小替身：只实现适配层用到的接口。"""

    def __init__(
        self,
        *,
        found: bool = True,
        feet=(100, 200),
        bbox=(80, 120, 40, 80),
        facing: str = "right",
        source: str = "nametag_text",
        fresh: bool = True,
        gate: threading.Event | None = None,
    ) -> None:
        self._found = found
        self._feet = feet
        self._bbox = bbox
        self._gate = gate
        self.current_facing = facing
        self.last_player_source = source
        self.last_player_matched_this_frame = True
        # vendor 在 _match_facing_feature 里记录的朝向特征框（预览按它画 FEATURE 框）。
        # 必须落在主角色框内，否则会被适配层判成上一帧残留而丢弃。
        self.last_feature_bbox = (90, 130, 20, 20) if found else None
        self._fresh = fresh
        self.calls = 0
        self.locks: list[tuple[str | None, float]] = []
        self.resets = 0
        self.exclusion_calls: list[list[dict]] = []
        self.contexts: list[dict | None] = []

    def set_exclusion_regions(self, regions) -> None:
        self.exclusion_calls.append([dict(region) for region in (regions or ())])

    def detect_player(self, frame):
        self.calls += 1
        getter = getattr(self, "player_location_context_getter", None)
        self.contexts.append(getter() if callable(getter) else None)
        if self._gate is not None:
            self._gate.wait(5.0)
        return self._found, self._feet, self._bbox

    def player_localization_is_fresh(self, now=None) -> bool:
        return self._fresh

    def lock_facing_during_attack(self, facing=None, duration_sec: float = 0.45) -> None:
        self.locks.append((facing, float(duration_sec)))
        if facing in ("left", "right"):
            self.current_facing = facing

    def reset_player_tracking(self, clear_monsters: bool = True) -> None:
        self.resets += 1


def _frame() -> np.ndarray:
    return np.zeros((768, 1366, 3), np.uint8)


def _packet(ts: float) -> ObservationPacket:
    return ObservationPacket(ts=float(ts), raw_wx=None, raw_wy=None)


def _profile(**overrides) -> dict:
    profile = load_vision_profile()
    # 单测按帧验证异步/切图语义，显式关闭生产配置里的 CV 推理节流。
    profile["cv_player"] = dict(profile.get("cv_player") or {}, inference_interval_sec=0.0)
    profile.update(overrides)
    return profile


def _result_frame_id(adapter: CvPlayerAdapter) -> int | None:
    with adapter._state_lock:  # noqa: SLF001
        result = adapter._result  # noqa: SLF001
    return None if result is None else int(result.frame_id)


def _wait_result_frame(adapter: CvPlayerAdapter, frame_id: int, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if _result_frame_id(adapter) == int(frame_id):
            return
        time.sleep(0.005)
    raise AssertionError(f"CV 线程未在超时内产出第 {frame_id} 帧的结果")


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("等待条件超时")


def _attach(adapter: CvPlayerAdapter, clock: _FakeClock, yolo_facing: str | None = None):
    """提交一帧并等结果落库，再跑一帧把结果挂上 packet（可指定本帧 YOLO 朝向）。"""
    frame = _frame()
    adapter.observe(_packet(clock.now), frame)
    _wait_result_frame(adapter, adapter.frame_id)
    clock.advance(0.02)
    second = _packet(clock.now)
    if yolo_facing is not None:
        second.yolo_player = {"facing": yolo_facing, "cls": 8}
    adapter.observe(second, frame)
    return second


# ---------------------------------------------------------------------------
# 模板目录解析与降级
# ---------------------------------------------------------------------------


def template_resolution() -> str:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        direct = root / "direct"
        direct.mkdir()
        (direct / "player_nametag.png").write_bytes(b"x")
        if resolve_template_dir(direct)[0] != direct:
            raise AssertionError("直接布局应原样返回")

        lab = root / "lab"
        (lab / "sets" / "abc123").mkdir(parents=True)
        (lab / "sets" / "abc123" / "player_feature_right.png").write_bytes(b"x")
        (lab / "current.json").write_text(
            json.dumps({"version": 1, "set": "abc123"}), encoding="utf-8"
        )
        resolved, layout = resolve_template_dir(lab)
        if resolved != lab / "sets" / "abc123" or layout != "lab_set":
            raise AssertionError(f"lab 版本化布局解析错误: {resolved} / {layout}")

        profile_dir = root / "profiles" / "client_a"
        (profile_dir / "sets" / "v1").mkdir(parents=True)
        (profile_dir / "sets" / "v1" / "player_body.png").write_bytes(b"x")
        (profile_dir / "current.json").write_text(
            json.dumps({"version": 1, "set": "v1"}), encoding="utf-8"
        )
        resolved, layout = resolve_template_dir(root / "profiles")
        if resolved != profile_dir / "sets" / "v1" or layout != "lab_set":
            raise AssertionError(f"按 profile 分组的布局解析错误: {resolved} / {layout}")

        empty = root / "empty"
        empty.mkdir()
        resolved, reason = resolve_template_dir(empty)
        if resolved is not None or not reason.startswith("templates_missing"):
            raise AssertionError(f"空目录必须判缺模板: {resolved} / {reason}")
        if resolve_template_dir(root / "missing")[0] is not None:
            raise AssertionError("不存在的目录必须判缺模板")
    return "direct / lab_set（含 profile 分组）/ 缺失 三类布局均正确"


def exclusions_injected() -> str:
    """识别排除区与参考 lab 对齐：HUD 底栏 + 小地图内画布；短缺失沿用，reset 清空。"""
    stub = _StubLocalizer()
    clock = _FakeClock()
    box = {"value": (40, 40, 200, 130)}
    adapter = CvPlayerAdapter(
        _profile(),
        localizer=stub,
        clock=clock,
        minimap_box_provider=lambda: box["value"],
    )
    adapter.start()
    try:
        frame = _frame()
        adapter.observe(_packet(clock.now), frame)
        _wait_until(lambda: len(stub.exclusion_calls) >= 1)
        first = stub.exclusion_calls[-1]
        if not any((r["x"], r["y"], r["w"], r["h"]) == (0, 660, 1366, 108) for r in first):
            raise AssertionError(f"HUD 底栏排除区缺失（期望 0,660,1366,108）: {first}")
        if not any((r["x"], r["y"], r["w"], r["h"]) == (40, 40, 200, 130) for r in first):
            raise AssertionError(f"小地图框排除区缺失: {first}")
        if not all(r["player"] is True and r["monster"] is False for r in first):
            raise AssertionError(f"排除区角色标记错误: {first}")
        # 顶部系统横幅（"Welcome to Scania!"）会被名牌匹配误命中：顶部窄带必须排除。
        if not any(
            (r["x"], r["y"]) == (0, 0) and r["w"] == 1366 and r["player"] is True for r in first
        ):
            raise AssertionError(f"顶部横幅排除区缺失: {first}")
        # 小地图框短暂缺失：沿用最近有效框，避免 vendor 因签名抖动重置跟踪。
        box["value"] = None
        clock.advance(0.02)
        adapter.observe(_packet(clock.now), frame)
        _wait_until(lambda: len(stub.exclusion_calls) >= 2)
        second = stub.exclusion_calls[-1]
        if not any((r["x"], r["y"], r["w"], r["h"]) == (40, 40, 200, 130) for r in second):
            raise AssertionError(f"小地图短缺失时排除区不应消失: {second}")
        # reset 后清空缓存；下帧小地图仍缺失则不再保留旧框。
        adapter.reset("map_change")
        clock.advance(0.02)
        adapter.observe(_packet(clock.now), frame)
        _wait_until(lambda: len(stub.exclusion_calls) >= 3)
        third = stub.exclusion_calls[-1]
        if any((r["x"], r["y"], r["w"], r["h"]) == (40, 40, 200, 130) for r in third):
            raise AssertionError(f"reset 后必须清掉旧小地图排除框: {third}")
    finally:
        adapter.stop()
    return "HUD 底栏 + 小地图框注入排除区；短缺失沿用；reset 清空"


def world_camera_context_delivered() -> str:
    """参考源码跟随核心：每帧小地图上下文必须传给本地化器，reset 后清空 getter。"""
    stub = _StubLocalizer()
    clock = _FakeClock()
    context = {
        "fresh": True,
        "world": (123.0, 456.0),
        "observed_at": clock.now,
        "frame_at": clock.now,
        "map_id": 104040000,
        "world_basis": ("maplebot", 104040000, (0, 0, 200, 160), 16.0, 16.0),
        "steps": (16.0, 16.0),
        "horizontal_moving": True,
    }
    adapter = CvPlayerAdapter(
        _profile(), localizer=stub, clock=clock, context_provider=lambda: context
    )
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), _frame())
        _wait_until(lambda: bool(stub.contexts))
        got = stub.contexts[-1]
        if not got or got.get("world") != (123.0, 456.0) or got.get("steps") != (16.0, 16.0):
            raise AssertionError(f"world_camera 上下文未传入本地化器: {got}")
        if got.get("horizontal_moving") is not True:
            raise AssertionError(f"horizontal_moving 未透传: {got}")
        adapter.reset("map_change")
        _wait_until(lambda: getattr(stub, "player_location_context_getter", None) is None)
    finally:
        adapter.stop()
    return "每帧小地图上下文随 job 传入 detect_player；reset 清空 getter"


def result_held_between_batches() -> str:
    """同一结果在短保持窗口内每帧都挂，避免 12Hz 快照落到无新结果的空档而卡顿。"""
    stub = _StubLocalizer()
    clock = _FakeClock()
    profile = _profile()
    profile["cv_player"] = dict(profile["cv_player"], inference_interval_sec=0.5)
    adapter = CvPlayerAdapter(profile, localizer=stub, clock=clock)
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), _frame())
        _wait_result_frame(adapter, 1)
        clock.advance(0.02)
        second = _packet(clock.now)
        adapter.observe(second, _frame())
        if second.cv_player is None or second.cv_player["frame_id"] != 1:
            raise AssertionError(f"首帧结果应挂载: {second.cv_player}")
        clock.advance(0.10)
        third = _packet(clock.now)
        adapter.observe(third, _frame())
        if third.cv_player is None or third.cv_player["frame_id"] != 1:
            raise AssertionError(f"无新批次时应在保持窗口内继续挂最近结果: {third.cv_player}")
        clock.advance(0.50)
        fourth = _packet(clock.now)
        adapter.observe(fourth, _frame())
        if fourth.cv_player is not None:
            raise AssertionError("超过保持窗口不得再复用旧结果")
    finally:
        adapter.stop()
    return "结果短时零阶保持：同批次内每帧连续挂载，超时隐藏"


def degrade_without_templates() -> str:
    with tempfile.TemporaryDirectory() as folder:
        profile = _profile()
        profile["cv_player"] = dict(profile["cv_player"], template_dir="assets/templates")
        adapter = CvPlayerAdapter(profile, project_root=folder)
        if adapter.available:
            raise AssertionError("缺模板时必须降级为不可用")
        if not adapter.degraded_reason.startswith("templates_missing"):
            raise AssertionError(f"降级原因应说明缺模板: {adapter.degraded_reason}")
        adapter.start()
        packet = _packet(1.0)
        adapter.observe(packet, _frame())
        adapter.observe(packet, None)  # 空帧同样不得抛异常
        if packet.cv_player is not None:
            raise AssertionError("降级模式下 cv_player 必须恒为 None")
        if adapter.lock_facing("left") or adapter.is_fresh():
            raise AssertionError("降级模式下锁朝向/新鲜度必须恒为 False")
        if adapter._thread is not None:  # noqa: SLF001
            raise AssertionError("降级模式不应起线程")
        adapter.stop()
    return "缺模板：不起线程、cv_player=None、锁朝向/新鲜度恒 False"


# ---------------------------------------------------------------------------
# 字段映射与朝向互证
# ---------------------------------------------------------------------------


def mapping_and_crosscheck() -> str:
    cases = {"right": True, "left": False, "center": None, None: None}
    details = []
    with tempfile.TemporaryDirectory() as folder:
        for yolo_facing, expected in cases.items():
            stub = _StubLocalizer()
            clock = _FakeClock()
            # 隔离项目根：本机真实标定的脚底补丁会平移 feet，本地化器本身就是注入的。
            adapter = CvPlayerAdapter(
                _profile(), localizer=stub, clock=clock, project_root=Path(folder)
            )
            adapter.start()
            try:
                packet = _attach(adapter, clock, yolo_facing)
            finally:
                adapter.stop()
            cv_player = packet.cv_player
            if cv_player is None:
                raise AssertionError(f"应产出 cv_player（yolo={yolo_facing}）")
            if cv_player["feet"] != (100.0, 200.0) or cv_player["bbox"] != (80, 120, 40, 80):
                raise AssertionError(f"脚底/bbox 映射错误: {cv_player}")
            if cv_player["feature_bbox"] != (90, 130, 20, 20):
                raise AssertionError(f"特征框必须透传 vendor last_feature_bbox: {cv_player}")
            if cv_player["facing"] != "right" or cv_player["source"] != "nametag_text":
                raise AssertionError(f"朝向/来源映射错误: {cv_player}")
            if cv_player["fresh"] is not True or cv_player["matched"] is not True:
                raise AssertionError(f"新鲜度/命中标记错误: {cv_player}")
            if cv_player["facing_agree"] is not expected:
                raise AssertionError(
                    f"朝向互证错误（yolo={yolo_facing}）: {cv_player['facing_agree']} != {expected}"
                )
            if cv_player["yolo_facing"] != yolo_facing:
                raise AssertionError("必须原样带出本帧 YOLO 朝向")
            details.append(f"{yolo_facing}->{expected}")

        # 残留特征框（与本帧主角色框完全不相交）必须丢弃，不能画到别处。
        stale_stub = _StubLocalizer()
        stale_stub.last_feature_bbox = (900, 700, 20, 20)
        clock = _FakeClock()
        stale_adapter = CvPlayerAdapter(
            _profile(), localizer=stale_stub, clock=clock, project_root=Path(folder)
        )
        stale_adapter.start()
        try:
            stale_packet = _attach(stale_adapter, clock)
        finally:
            stale_adapter.stop()
        if stale_packet.cv_player is None or stale_packet.cv_player["feature_bbox"] is not None:
            raise AssertionError(f"不相交的残留特征框必须丢弃: {stale_packet.cv_player}")
    return "字段映射正确；互证 " + ", ".join(details) + "；残留特征框已丢弃"


def async_not_blocking() -> str:
    gate = threading.Event()
    stub = _StubLocalizer(gate=gate)
    clock = _FakeClock()
    adapter = CvPlayerAdapter(_profile(), localizer=stub, clock=clock)
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), _frame())
        _wait_until(lambda: stub.calls >= 1)  # 线程已取走帧并卡在闸门上
        clock.advance(0.02)
        packet = _packet(clock.now)
        adapter.observe(packet, _frame())  # 视觉线程必须立刻返回
        if packet.cv_player is not None:
            raise AssertionError("结果未完成前不得挂载")
        gate.set()
        _wait_result_frame(adapter, 2)
        clock.advance(0.02)
        final = _packet(clock.now)
        adapter.observe(final, _frame())
    finally:
        adapter.stop()
    if final.cv_player is None or final.cv_player["frame_id"] != 2:
        raise AssertionError(f"应挂载第 2 帧的结果: {final.cv_player}")
    return "视觉线程未阻塞，结果按帧归属挂载"


def stale_result_discarded() -> str:
    stub = _StubLocalizer()
    clock = _FakeClock()
    adapter = CvPlayerAdapter(_profile(), localizer=stub, clock=clock)
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), _frame())
        _wait_result_frame(adapter, adapter.frame_id)
        clock.advance(0.9)  # 超过 max_result_age_sec
        packet = _packet(clock.now)
        adapter.observe(packet, _frame())
    finally:
        adapter.stop()
    if packet.cv_player is not None:
        raise AssertionError("超龄结果必须丢弃")
    if adapter.dropped != 1:
        raise AssertionError(f"丢弃计数错误: {adapter.dropped}")
    return "超龄定位结果丢弃，cv_player=None"


# ---------------------------------------------------------------------------
# 攻击锁与切图
# ---------------------------------------------------------------------------


def clock_offset_same_timebase() -> str:
    """packet.ts 与墙钟 clock() 存在固定偏移时，_poll 不误判结果过期丢帧。"""
    stub = _StubLocalizer()
    clock = _FakeClock(start=1000.0)
    adapter = CvPlayerAdapter(_profile(), localizer=stub, clock=clock)
    offset = -100.0  # 采集帧时间戳比墙钟慢 100s（例如采集源另一时间基）
    adapter.start()
    try:
        adapter.observe(_packet(clock.now + offset), _frame())
        _wait_result_frame(adapter, adapter.frame_id)
        clock.advance(0.02)
        fresh = _packet(clock.now + offset)
        adapter.observe(fresh, _frame())
        if adapter.dropped != 0:
            raise AssertionError(f"时间基偏移下不得误判过期丢帧: dropped={adapter.dropped}")
        if fresh.cv_player is None:
            raise AssertionError("时间基偏移下本应有效的结果被丢弃")
        # 结果保持窗同基判断；同基真正超龄仍必须丢弃。
        _wait_result_frame(adapter, adapter.frame_id)
        clock.advance(0.9)
        stale = _packet(clock.now + offset)
        adapter.observe(stale, _frame())
        if stale.cv_player is not None or adapter.dropped < 1:
            raise AssertionError(
                f"同一时间基超龄结果仍应丢弃: cv={stale.cv_player} dropped={adapter.dropped}"
            )
    finally:
        adapter.stop()
    return "packet.ts 与 clock() 偏移 -100s 时不误丢帧；同时间基超龄仍正常丢弃"


def lock_facing_non_blocking() -> str:
    idle = _StubLocalizer()
    idle_adapter = CvPlayerAdapter(_profile(), localizer=idle)
    if not idle_adapter.lock_facing("right", 0.3):
        raise AssertionError("本地化器空闲时必须立即加锁")
    if idle.locks != [("right", 0.3)]:
        raise AssertionError(f"立即加锁未生效: {idle.locks}")

    gate = threading.Event()
    busy = _StubLocalizer(gate=gate)
    clock = _FakeClock()
    adapter = CvPlayerAdapter(_profile(), localizer=busy, clock=clock)
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), _frame())
        _wait_until(lambda: busy.calls >= 1)  # 工作线程正持有本地化器
        if adapter.lock_facing("left", 0.5):
            raise AssertionError("本地化器正忙时不得阻塞调用方，应登记为待应用")
        gate.set()
        clock.advance(0.02)
        adapter.observe(_packet(clock.now), _frame())
        _wait_result_frame(adapter, adapter.frame_id)
    finally:
        adapter.stop()
    if ("left", 0.5) not in busy.locks:
        raise AssertionError(f"待应用的锁必须由工作线程补做: {busy.locks}")
    return "空闲立即加锁；正忙时不阻塞，登记后由工作线程补做"


def reset_drops_inflight() -> str:
    gate = threading.Event()
    stub = _StubLocalizer(gate=gate)
    clock = _FakeClock()
    adapter = CvPlayerAdapter(_profile(), localizer=stub, clock=clock)
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), _frame())
        _wait_until(lambda: stub.calls >= 1)
        adapter.reset("map_change")
        gate.set()
        _wait_result_frame(adapter, 1)  # 切图前提交的在途结果已落库（旧 epoch）
        clock.advance(0.02)
        packet = _packet(clock.now)
        adapter.observe(packet, _frame())
        if packet.cv_player is not None:
            raise AssertionError("切图前的在途结果不得污染当前帧")
        _wait_result_frame(adapter, adapter.frame_id)
    finally:
        adapter.stop()
    if adapter.dropped < 1:
        raise AssertionError("在途旧结果必须计入丢弃")
    if stub.resets < 1:
        raise AssertionError("切图必须重置 vendor 跟踪状态（忙时由工作线程补做）")
    return "切图：在途结果丢弃 + vendor 跟踪状态重置"


def feet_offset_applied() -> str:
    """脚底补丁：标定分辨率 → 当前帧高度等比换算，脚底与 bbox 一起平移。"""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        set_dir = root / "templates" / "sets" / "manual"
        set_dir.mkdir(parents=True)
        (set_dir / "player_nametag.png").write_bytes(b"x")
        (set_dir / "player_calibration.json").write_text(
            json.dumps(
                {
                    "nametag_feet_offset_y": -4.0,
                    "client_size": [1366, 768],
                    "nametag_box": {"x": 600, "y": 400, "w": 52, "h": 21},
                    "feet_point": [626, 396],
                }
            ),
            encoding="utf-8",
        )
        (root / "templates" / "current.json").write_text(
            json.dumps({"version": 1, "set": "manual"}), encoding="utf-8"
        )
        profile = _profile()
        profile["cv_player"] = dict(profile["cv_player"], template_dir="templates")
        stub = _StubLocalizer()
        clock = _FakeClock()
        adapter = CvPlayerAdapter(profile, localizer=stub, clock=clock, project_root=root)
        adapter.start()
        try:
            packet = _attach(adapter, clock)
            # 2 倍帧高：偏移按同一比例放大（与模板按帧高缩放同口径）
            doubled = np.zeros((1536, 2732, 3), np.uint8)
            if abs(adapter._feet_offset(doubled) - (-8.0)) > 1e-9:  # noqa: SLF001
                raise AssertionError(
                    f"换分辨率后脚底偏移应按帧高等比缩放: {adapter._feet_offset(doubled)}"
                )
        finally:
            adapter.stop()
    if packet.cv_player is None:
        raise AssertionError("应产出 cv_player")
    if packet.cv_player["feet"] != (100.0, 196.0):
        raise AssertionError(f"同分辨率脚底应平移 −4：{packet.cv_player['feet']}")
    if packet.cv_player["bbox"] != (80, 116, 40, 80):
        raise AssertionError(f"bbox 必须跟着脚底一起平移：{packet.cv_player['bbox']}")
    # 名牌框 = 脚底 + 标定关系反推：left = 100 − (626−600) = 74，top = 196 − (−4) = 200
    if packet.cv_player["nametag_bbox"] != (74.0, 200.0, 52.0, 21.0):
        raise AssertionError(f"名牌框反推错误：{packet.cv_player['nametag_bbox']}")
    return "脚底补丁 −4px 生效、bbox 同步平移、名牌框按标定反推、换分辨率按帧高等比缩放"


def facing_hook_drives_vendor() -> str:
    """朝向判定必须由适配层驱动：源码包里 ``_detect_facing_direction`` 没有调用方，
    不调它 ``current_facing`` 就永远是初始 "right"（用户实测「一直显示右」的根因）。"""
    stub = _StubLocalizer()
    stub.current_facing = "right"
    calls: list[tuple[tuple[int, ...], tuple[float, float]]] = []

    def hook(gray, center):
        calls.append((tuple(gray.shape), (float(center[0]), float(center[1]))))
        stub.current_facing = "left"  # 模拟 vendor 判定出朝左

    stub._detect_facing_direction = hook  # noqa: SLF001
    clock = _FakeClock()
    adapter = CvPlayerAdapter(_profile(), localizer=stub, clock=clock)
    adapter.start()
    try:
        packet = _attach(adapter, clock)
    finally:
        adapter.stop()
    if packet.cv_player is None or packet.cv_player["facing"] != "left":
        raise AssertionError(f"适配层必须把 vendor 的朝向判定结果带出来: {packet.cv_player}")
    if not calls or calls[0][1] != (100.0, 200.0):
        raise AssertionError(f"应以原始脚底为中心调用朝向判定: {calls}")
    if len(calls[0][0]) != 2:
        raise AssertionError(f"朝向判定应传灰度帧: {calls[0][0]}")
    return "适配层主动调用 _detect_facing_direction，facing 能随画面翻转（不再恒为 right）"


def jump_gate_rejects_far_mismatch() -> str:
    """跳变门禁：遮挡期误匹配会把框甩到很远（甚至画面外），该帧必须丢弃而不是照画。

    vendor 的投票拒绝依赖 world 上下文；这里验证与上下文无关的硬兜底，
    以及 reset 后重新锚定（切图不能一直拒绝新位置）。
    """
    with tempfile.TemporaryDirectory() as folder:
        stub = _StubLocalizer()
        clock = _FakeClock()
        adapter = CvPlayerAdapter(
            _profile(), localizer=stub, clock=clock, project_root=Path(folder)
        )
        adapter.start()
        try:
            # 第 1 帧：建立锚点 (100, 200)
            if _attach(adapter, clock).cv_player is None:
                raise AssertionError("首帧必须直接接受并锚定")
            # 第 2 帧：同分辨率跳到 (900, 600)，位移 ≈ 940px 远超门限 → 丢弃
            stub._feet = (900, 600)  # noqa: SLF001
            clock.advance(0.02)
            jumped = _attach(adapter, clock)
            if jumped.cv_player is not None:
                raise AssertionError(f"跳变帧不得产出 cv_player: {jumped.cv_player}")
            if adapter.jump_rejections < 1:
                raise AssertionError(f"跳变必须计入拒绝: {adapter.jump_rejections}")
            rejected = adapter.jump_rejections
            with adapter._state_lock:  # noqa: SLF001
                source = "" if adapter._result is None else adapter._result.source  # noqa: SLF001
            if source != "jump_rejected":
                raise AssertionError(f"跳变源的判定错误: {source}")
            # 第 3 帧：正常小位移（≈45px）必须接受，不能被误杀
            stub._feet = (140, 220)  # noqa: SLF001
            clock.advance(0.02)
            normal = _attach(adapter, clock)
            if normal.cv_player is None or normal.cv_player["feet"] != (140.0, 220.0):
                raise AssertionError(f"正常位移必须接受: {normal.cv_player}")
            if adapter.jump_rejections != rejected:
                raise AssertionError(f"正常位移不得计入拒绝: {adapter.jump_rejections}")
            # 脚底落在顶部横幅带（y<28）不可能是角色：直接丢弃
            stub._feet = (700, 4)  # noqa: SLF001
            clock.advance(0.02)
            top = _attach(adapter, clock)
            if top.cv_player is not None:
                raise AssertionError(f"顶部横幅带不得产出 cv_player: {top.cv_player}")
            # 脚底落到帧外（1366×768）不可能是真实角色：直接丢弃
            stub._feet = (1500, 900)  # noqa: SLF001
            clock.advance(0.02)
            outside = _attach(adapter, clock)
            if outside.cv_player is not None:
                raise AssertionError(f"帧外脚底不得产出 cv_player: {outside.cv_player}")
            with adapter._state_lock:  # noqa: SLF001
                source = "" if adapter._result is None else adapter._result.source  # noqa: SLF001
            if source != "out_of_frame":
                raise AssertionError(f"帧外帧的判定错误: {source}")
            # reset（切图/瞬移）后上一帧锚点不再可信：远处位置应直接接受
            stub._feet = (900, 600)  # noqa: SLF001
            adapter.reset("map_change")
            clock.advance(0.02)
            reanchored = _attach(adapter, clock)
            if reanchored.cv_player is None or reanchored.cv_player["feet"] != (900.0, 600.0):
                raise AssertionError(f"reset 后必须重新锚定: {reanchored.cv_player}")
        finally:
            adapter.stop()
    return "远端误匹配丢弃（jump_rejected）、帧外丢弃（out_of_frame）、reset 后重新锚定"


def crosscheck_with_yolo() -> str:
    """CV 与同帧 YOLO 位置互证：差太远标 conflicted，融合/攻击范围就不拿它当锚点。"""
    with tempfile.TemporaryDirectory() as folder:
        stub = _StubLocalizer()
        clock = _FakeClock()
        adapter = CvPlayerAdapter(
            _profile(), localizer=stub, clock=clock, project_root=Path(folder)
        )
        adapter.start()
        try:
            frame = _frame()
            # 首帧建立锚点
            adapter.observe(_packet(clock.now), frame)
            _wait_result_frame(adapter, adapter.frame_id)
            # YOLO 与 CV 一致（脚底都在 100,200 附近）→ 不冲突
            clock.advance(0.02)
            near = _packet(clock.now)
            near.yolo_player = {"facing": "right", "cls": 15, "feet": (104.0, 206.0)}
            adapter.observe(near, frame)
            if near.cv_player is None or near.cv_player["conflicted"] is not False:
                raise AssertionError(f"位置一致时不得判冲突: {near.cv_player}")
            if near.cv_player["cv_yolo_gap"] is None or near.cv_player["cv_yolo_gap"] > 10.0:
                raise AssertionError(f"偏差应被记录: {near.cv_player}")
            # YOLO 指向别处（>80px）→ CV 标冲突（框照画，但不当锚点）
            clock.advance(0.02)
            far = _packet(clock.now)
            far.yolo_player = {"facing": "right", "cls": 15, "feet": (100.0, 460.0)}
            adapter.observe(far, frame)
            if far.cv_player is None or far.cv_player["conflicted"] is not True:
                raise AssertionError(f"位置矛盾时必须标冲突: {far.cv_player}")
        finally:
            adapter.stop()
    return "YOLO 与 CV 位置一致不冲突；相差 >80px 标 conflicted 且记录 gap"


_OFFLINE_TESTS = (
    ("templates", template_resolution),
    ("exclusions", exclusions_injected),
    ("context", world_camera_context_delivered),
    ("hold", result_held_between_batches),
    ("degrade", degrade_without_templates),
    ("mapping", mapping_and_crosscheck),
    ("feet_offset", feet_offset_applied),
    ("facing_hook", facing_hook_drives_vendor),
    ("jump", jump_gate_rejects_far_mismatch),
    ("crosscheck", crosscheck_with_yolo),
    ("async", async_not_blocking),
    ("stale", stale_result_discarded),
    ("clock_offset", clock_offset_same_timebase),
    ("lock", lock_facing_non_blocking),
    ("reset", reset_drops_inflight),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4.2 CV 人物定位自检（离线）")
    parser.add_argument("--only", choices=[name for name, _ in _OFFLINE_TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
        if args.only and name != args.only:
            continue
        try:
            detail = test()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
