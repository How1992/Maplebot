"""T2.6 最小 HUD 自检：快照频率 / 地图绑定 / 只读刷新 / 离屏绘制。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.self_test
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6 import QtCore, QtWidgets

import numpy as np

from contracts import MinimapView, UIStateSnapshot, VisionView, WorldState
from engine import PerceptionEngine, SnapshotPublisher
from perception.capture_source import CaptureSource
from ui_tools.hud import HudWindow
from world.platform import PlatformMap

_ROOT = Path(__file__).resolve().parent.parent
_MAP_ID = 104040000
_DECOR_MAP_ID = 100000000  # 该图含被剔除的装饰物，用于验证灰显


class _FakeSource(CaptureSource):
    def __init__(self) -> None:
        self._closed = False

    def get_frame(self):
        return None

    def close(self) -> None:
        self._closed = True


def snapshot_rate() -> str:
    publisher = SnapshotPublisher(12.0)
    built = 0

    def build() -> UIStateSnapshot:
        nonlocal built
        built += 1
        return UIStateSnapshot(
            ts=0.0,
            control_owner="Idle",
            pressed_keys=(),
            world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, None, None),
            route=None,
            nav_state="IDLE",
            perf={},
            alerts=(),
            map_id=None,
        )

    for index in range(100):
        publisher.maybe_publish(index * 0.01, build)
    if publisher.count != 12:
        raise AssertionError(f"1s 内应发布 12 次，实际 {publisher.count}")
    if built != 12:
        raise AssertionError(f"快照构建次数应为 12，实际 {built}")
    try:
        SnapshotPublisher(20.0)
    except ValueError:
        pass
    else:
        raise AssertionError("超出 10~15Hz 的快照频率应被拒绝")
    return f"1s 内发布 {publisher.count} 次（12Hz 门控生效）"


def engine_map_binding() -> str:
    engine = PerceptionEngine(source=_FakeSource(), initial_map_id=_MAP_ID)
    try:
        if engine.map_id != _MAP_ID:
            raise AssertionError("初始地图未绑定")
        if engine.measurement_step_source != "map":
            raise AssertionError(f"刻度来源应为 map，实际 {engine.measurement_step_source}")
        if not 15.9 <= engine.measurement_step_px <= 16.2:
            raise AssertionError(f"刻度未按地图比例尺覆盖: {engine.measurement_step_px}")
        topology = engine.topology(_MAP_ID)
        if topology is None or not topology.platforms or not topology.ropes:
            raise AssertionError("平台/绳梯拓扑未加载")
        if engine.topology(100000000) is not None:
            raise AssertionError("map_id 不匹配时不应返回拓扑")

        engine.bind_map(100000000)
        if engine.topology(100000000) is None:
            raise AssertionError("切换地图后未重新绑定拓扑")
        if not 15.0 <= engine.measurement_step_px <= 16.2:
            raise AssertionError(f"切换地图后刻度未更新: {engine.measurement_step_px}")

        engine.bind_map(None)
        if engine.topology(None) is not None:
            raise AssertionError("解绑后拓扑应为 None")
    finally:
        engine.stop()
    return (
        f"map_id={_MAP_ID} step≈{16.07:.2f} source=map，切换 100000000 后重新绑定，解绑清空"
    )


def _snapshot(platform, ready: bool = True) -> UIStateSnapshot:
    x = (platform.x_min + platform.x_max) / 2.0
    y = platform.surface_y_at(x)
    world = WorldState(
        wx=x,
        wy=y,
        vx=125.0,
        vy=-40.0,
        eff_x=x + 4.0,
        plat_id=platform.plat_id,
        rope_id=None,
    )
    return UIStateSnapshot(
        ts=1.0,
        control_owner="Idle",
        pressed_keys=("right",),
        world=world,
        route=None,
        nav_state="IDLE",
        perf={"minimap_ms": 0.8, "yolo_ms": 0.0, "cv_ms": 0.0, "obs_lag": 0.02},
        alerts=(),
        map_id=_MAP_ID,
        ready=ready,
        measurement_step_px=16.07,
    )


def hud_offscreen_paint() -> str:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    snapshot = _snapshot(topology.platforms[0])
    state = {"snapshot": snapshot}
    calls = {"topology": 0}

    def topology_provider(map_id):
        calls["topology"] += 1
        return topology if map_id == _MAP_ID else None

    window = HudWindow(lambda: state["snapshot"], topology_provider, refresh_hz=12.0)
    try:
        if not 66 <= window.refresh_interval_ms <= 101:
            raise AssertionError(f"HUD 刷新间隔越界: {window.refresh_interval_ms}ms")
        window.show()
        app.processEvents()
        window.refresh_once()
        window.refresh_once()
        app.processEvents()
        if calls["topology"] != 1:
            raise AssertionError(f"同一地图不应重复取拓扑: {calls['topology']}")
        if window.canvas.missing_platform:
            raise AssertionError("已锁定平台时不应显示红色告警")
        image = window.grab()
        if image.isNull() or image.width() < 600 or image.height() < 300:
            raise AssertionError("HUD 离屏渲染失败")
        qimage = image.toImage()
        colors = set()
        for px in range(0, qimage.width(), 6):
            for py in range(0, qimage.height(), 6):
                colors.add(qimage.pixelColor(px, py).name())
        if len(colors) < 4:
            raise AssertionError(f"HUD 画面颜色过于单一，疑似未绘制: {colors}")
        if "#ffd23f" not in colors:
            raise AssertionError("未找到角色点颜色 #ffd23f，角色未绘制")

        lost = replace(snapshot, world=replace(snapshot.world, plat_id=None, rope_id=None))
        state["snapshot"] = lost
        window.refresh_once()
        app.processEvents()
        if not window.canvas.missing_platform:
            raise AssertionError("plat_id/rope_id 均为 None 时未触发红色告警")
        if window.grab().isNull():
            raise AssertionError("告警态离屏渲染失败")
    finally:
        window.close()
        app.processEvents()
    return (
        f"refresh={window.refresh_interval_ms}ms, 颜色数≥{len(colors)}, "
        "锁定高亮正常，None 红色告警正常"
    )


def compiled_overlay() -> str:
    """T3.1 叠加层：主平台 / 装饰物灰显 / 六类边 + 离线查看。"""
    from planner.map_compiler import compile_map_file, load_compiler_params

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    map_id = _DECOR_MAP_ID
    compiled = compile_map_file(map_id, load_compiler_params())
    decor = compiled.decor_platforms()
    if not decor:
        raise AssertionError(f"{map_id} 应至少含 1 个被剔除的装饰物")
    topology = PlatformMap.load(map_id, _ROOT / "data" / "maps")
    snapshot = replace(_snapshot(topology.platforms[0]), map_id=map_id)
    state = {"snapshot": snapshot}

    window = HudWindow(
        lambda: state["snapshot"],
        lambda mid: topology if mid == map_id else None,
        refresh_hz=12.0,
        compiled_provider=lambda mid: compiled if mid == map_id else None,
    )
    try:
        # 叠加层全量颜色检查需看全部编译边（显式切全图模式，避免受本地精简偏好影响）。
        window.canvas.set_view_mode("all")
        window.show()
        app.processEvents()
        window.refresh_once()
        app.processEvents()
        stats = compiled.stats()
        bottom_text = window.bottom_label.text()
        if "主平台=" in bottom_text or "连通分量=" in bottom_text:
            raise AssertionError(f"全局底栏不应再显示拓扑编译统计: {bottom_text}")
        if "平台=" not in bottom_text or "坐标=" not in bottom_text:
            raise AssertionError(f"全局底栏缺少关键运行信息: {bottom_text}")
        image = window.grab()
        if image.isNull():
            raise AssertionError("编译叠加层离屏渲染失败")
        qimage = image.toImage()
        colors = set()
        # 装饰物线宽 1.6px 且抗锯齿，细线核心色像素很少；逐像素采样才能稳定命中。
        for px in range(qimage.width()):
            for py in range(qimage.height()):
                colors.add(qimage.pixelColor(px, py).name())
        if "#5a6572" not in colors:
            raise AssertionError("未找到装饰物灰色 #5a6572，装饰物未灰显")
        if "#ff9f43" not in colors:
            raise AssertionError("未找到 JUMP 边颜色 #ff9f43")
        if "#4da3ff" not in colors:
            raise AssertionError("未找到 DROP 边颜色 #4da3ff")

        # 离线模式：无快照也要能画出编译产物。
        offline = HudWindow(
            lambda: None,
            lambda mid: None,
            refresh_hz=12.0,
            compiled_provider=lambda mid: compiled if mid == map_id else None,
            offline_map_id=map_id,
        )
        try:
            offline.show()
            app.processEvents()
            offline.refresh_once()
            app.processEvents()
            if "离线查看" not in offline.top_label.text():
                raise AssertionError(f"离线模式顶栏异常: {offline.top_label.text()}")
            if offline.grab().isNull():
                raise AssertionError("离线模式离屏渲染失败")
            missing = HudWindow(
                lambda: None,
                lambda mid: None,
                compiled_provider=lambda mid: None,
                offline_map_id=map_id,
            )
            try:
                missing.refresh_once()
                if "未找到" not in missing.top_label.text():
                    raise AssertionError("编译产物缺失时应提示未找到")
            finally:
                missing.close()
        finally:
            offline.close()
            app.processEvents()
    finally:
        window.close()
        app.processEvents()
    return (
        f"map_id={map_id}: main={stats['main']} decor={stats['decor']} edges={stats['edges']}"
        "，装饰物灰显 / JUMP / DROP 着色与离线查看均正常"
    )


def measure_analysis() -> str:
    """obs_lag / vx_max 测量脚本的离线分析逻辑（不碰硬件）。"""
    import json
    import tempfile

    from ui_tools.measure_physics import analyse, write_profile

    speed, lag, x0, t_press, hold = 125.0, 0.15, 500.0, 10.0, 1.0
    samples: list[tuple[float, float]] = []
    t = t_press - 0.4
    while t <= t_press + hold + 0.4:
        if t < t_press + lag:
            x = x0
        elif t <= t_press + hold:
            x = x0 + speed * (t - t_press - lag)
        else:
            x = x0 + speed * (hold - lag)
        samples.append((t, x))
        t += 1.0 / 60.0
    result = analyse(samples, t_press, t_press + hold, 0.4, 0.25, 16.0)
    if abs(result["vx"] - speed) > 1.0:
        raise AssertionError(f"vx 拟合偏差过大: {result['vx']}")
    if abs(result["lag"] - lag) > 0.01:
        raise AssertionError(f"obs_lag 拟合偏差过大: {result['lag']}")

    # 向左走：拟合斜率为负，必须靠 direction 还原成正的速度大小。
    left = [(t, 2 * x0 - x) for t, x in samples]
    left_result = analyse(left, t_press, t_press + hold, 0.4, 0.25, 16.0, direction=-1)
    if abs(left_result["vx"] - speed) > 1.0:
        raise AssertionError(f"左行 vx 符号未还原: {left_result['vx']}")
    if abs(left_result["lag"] - lag) > 0.01:
        raise AssertionError(f"左行 obs_lag 偏差过大: {left_result['lag']}")

    # 撞墙/到平台边提前停住：结尾平台段不能把斜率拉低（实测曾把 126 压到 111px/s）。
    stopped = list(samples)
    stop_index = int(len(stopped) * 0.55)
    frozen_x = stopped[stop_index][1]
    for index in range(stop_index, len(stopped)):
        stopped[index] = (stopped[index][0], frozen_x)
    stopped_result = analyse(stopped, t_press, t_press + hold, 0.4, 0.25, 16.0)
    if abs(stopped_result["vx"] - speed) > 8.0:
        raise AssertionError(f"末尾停住时 vx 被拉低: {stopped_result['vx']:.2f}")

    noisy = [(ts, x + (40.0 if index % 2 else -40.0)) for index, (ts, x) in enumerate(samples)]
    try:
        analyse(noisy, t_press, t_press + hold, 0.4, 0.25, 16.0)
    except ValueError as exc:
        if "baseline" not in str(exc):
            raise AssertionError(f"baseline 不稳定应报 baseline 错: {exc}") from exc
    else:
        raise AssertionError("baseline 抖动超过 2×刻度时必须拒绝该 trial")

    # 键位没生效（角色不动）时不能算出「有效」结果——否则会写回 walk_speed=0.1。
    frozen = [(t, x0) for t, _ in samples]
    try:
        analyse(frozen, t_press, t_press + hold, 0.4, 0.25, 16.0)
    except ValueError as exc:
        if "几乎没有移动" not in str(exc):
            raise AssertionError(f"角色不动应报「几乎没有移动」: {exc}") from exc
    else:
        raise AssertionError("角色没移动时必须拒绝该 trial，禁止写回")

    # 小地图跳格造成的荒谬延迟同样要拒绝。
    jumped = [(t, x - 800.0 if t > t_press else x) for t, x in samples]
    try:
        analyse(jumped, t_press, t_press + hold, 0.4, 0.25, 16.0)
    except ValueError as exc:
        if "几乎没有移动" not in str(exc) and "合理区间" not in str(exc):
            raise AssertionError(f"跳格应被拦下: {exc}") from exc
    else:
        raise AssertionError("obs_lag 超界时必须拒绝该 trial")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "physics.json"
        path.write_text(json.dumps({"walk_speed": 125, "obs_lag": 0.0, "speed_pct": 100}), encoding="utf-8")
        write_profile(path, 124.36, 0.1424)
        data = json.loads(path.read_text(encoding="utf-8"))
    if data != {"walk_speed": 124.4, "obs_lag": 0.142, "speed_pct": 100}:
        raise AssertionError(f"写回应只改 walk_speed / obs_lag: {data}")
    return f"合成序列 vx={result['vx']:.2f}px/s obs_lag={result['lag'] * 1000.0:.1f}ms 还原正确，写回只改两个键"


def replay_window() -> str:
    """回放器：帧 → 快照还原、进度条步进、离屏渲染。"""
    from ui_tools.replay import ReplayWindow, frame_to_snapshot

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    base = {
        "map_id": _MAP_ID,
        "plat_id": 0,
        "rope_id": None,
        "keys": ["right"],
        "nav_state": "EXEC",
        "step_index": 0,
        "step_total": 2,
        "step_action": "JUMP",
        "reason": "jump",
        "minimap_ms": 1.2,
        "obs_lag": 0.165,
    }
    frames = [
        {**base, "ts": 10.0 + index * 0.05, "wx": 100.0 + index * 2.0, "wy": 215.0,
         "vx": 120.0, "vy": 0.0, "eff_x": 105.0 + index * 2.0}
        for index in range(20)
    ]
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    window = ReplayWindow(frames, lambda map_id: topology if map_id == _MAP_ID else None)
    try:
        window.show()
        app.processEvents()
        snapshot = frame_to_snapshot(frames[0])
        if snapshot.world.wx != 100.0 or snapshot.pressed_keys != ("right",):
            raise AssertionError("帧还原快照失败")
        if snapshot.nav_state != "EXEC" or snapshot.map_id != _MAP_ID:
            raise AssertionError("快照缺少导航状态或地图")
        window.step(5)
        app.processEvents()
        if window.index != 5 or abs(snapshot.world.wx - 100.0) > 1e-9:
            raise AssertionError("进度条步进失败")
        if "执行" not in window.info.text() or "按键=right" not in window.info.text():
            raise AssertionError(f"顶部信息未刷新: {window.info.text()}")
        window.step(-100)
        if window.index != 0:
            raise AssertionError("越界步进未夹紧")
        if window.grab().isNull():
            raise AssertionError("回放窗口离屏渲染失败")
    finally:
        window.close()
        app.processEvents()
    return f"{len(frames)} 帧可步进、信息刷新正常、越界夹紧、离屏渲染成功"


def _count_rgb(
    image,
    hex_color: str,
    tolerance: int = 24,
    region: tuple[int, int, int, int] | None = None,
) -> int:
    """数离屏截图里接近指定颜色的像素数（断言某类叠加真的画出来了）。

    ``region`` 限定 (left, top, right, bottom)，用于断言「某块区域里不该有这种颜色」。
    """
    from PySide6 import QtGui

    target = QtGui.QColor(hex_color)
    if image.format() not in (
        QtGui.QImage.Format_RGB32,
        QtGui.QImage.Format_ARGB32,
        QtGui.QImage.Format_ARGB32_Premultiplied,
    ):
        image = image.convertToFormat(QtGui.QImage.Format_RGB32)
    rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine()
    )
    pixels = rows[:, : image.width() * 4].reshape(image.height(), image.width(), 4).astype(np.int16)
    if region is not None:
        left, top, right, bottom = region
        pixels = pixels[max(0, top) : max(0, bottom), max(0, left) : max(0, right)]
    # RGB32 小端字节序：B G R A
    return int(
        np.count_nonzero(
            (np.abs(pixels[..., 2] - target.red()) <= tolerance)
            & (np.abs(pixels[..., 1] - target.green()) <= tolerance)
            & (np.abs(pixels[..., 0] - target.blue()) <= tolerance)
        )
    )


def vision_tab() -> str:
    """T4.6 视觉融合预览页：底图 + 三态怪框 + 玩家框/脚底 + CV 十字 + 掌权/战斗/视觉状态。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    base = _snapshot(topology.platforms[0])
    batch_ts = base.ts - 0.03

    def _fused(
        track_id: int,
        bbox: tuple[float, float, float, float],
        *,
        attackable: bool,
        extrapolated: bool,
        misses: int,
        reason: str,
    ) -> dict:
        x1, y1, x2, y2 = bbox
        return {
            "track_id": track_id,
            "cls": 0,
            "name": "蜗牛",
            "score": 0.91,
            "bbox": bbox,
            "cx": (x1 + x2) / 2.0,
            "cy": (y1 + y2) / 2.0,
            "dx": 40.0,
            "dy": 10.0,
            "side": "front",
            "height": "level",
            "distance": 41.2,
            "obs_ts": batch_ts,
            "frame_id": 1,
            "obs_age": 0.03,
            "misses": misses,
            "is_fresh": attackable,
            "extrapolated": extrapolated,
            "bridged": False,
            "attackable": attackable,
            "gate_reason": reason,
            "player_source": "yolo",
            "facing": "right",
        }

    fused = (
        _fused(7, (100.0, 200.0, 140.0, 260.0), attackable=True, extrapolated=False, misses=0, reason=""),
        _fused(8, (240.0, 200.0, 280.0, 260.0), attackable=False, extrapolated=True, misses=2, reason="extrapolated"),
        _fused(9, (380.0, 200.0, 420.0, 260.0), attackable=False, extrapolated=False, misses=21, reason="misses_exceeded"),
    )
    snapshot = replace(
        base,
        world=replace(base.world, monsters=list(fused)),
        control_owner="Combat",
        combat={
            "owner": "Combat",
            "reason": "cast:aoe_burst",
            "skill": "aoe_burst",
            "cast_locked": True,
            "cooldowns": {"aoe_burst": 3.4},
            "handovers": 2,
            "reach": {
                "skill": "normal_attack",
                "key": "ctrl",
                "reach_x": 130.0,
                "behind_x": 130.0,
                "up": 60.0,
                "down": 60.0,
            },
        },
        vision=VisionView(
            frame_id=2,
            batch_ts=batch_ts,
            batch_frame_id=1,
            camera_dx=4.0,
            camera_dy=-2.0,
            flow_inlier_ratio=0.9,
            bridged=True,
            usable_for_attack=True,
        ),
        detections=(),
        yolo_player={
            "cls": 8,
            "facing": "right",
            "score": 0.88,
            "bbox": (600.0, 300.0, 640.0, 380.0),
            "cx": 620.0,
            "cy": 340.0,
            "feet": (620.0, 380.0),
            "obs_ts": batch_ts,
            "frame_id": 1,
            "bridged": True,
            "state": "live",
        },
        cv_player={
            "feet": (622.0, 381.0),
            "bbox": (600, 300, 40, 80),
            "feature_bbox": (606, 312, 24, 20),
            "nametag_bbox": (598.0, 382.0, 52.0, 21.0),
            "facing": "right",
            "source": "nametag_text",
            "fresh": True,
            "matched": True,
            "obs_ts": batch_ts,
            "frame_id": 1,
            "yolo_facing": "right",
            "facing_agree": True,
        },
        frame_size=(1366, 768),
        minimap_view=MinimapView(
            inner_box=(40, 40, 200, 130),
            scroll_offset_x=0.0,
            scroll_offset_y=0.0,
            matched_x=True,
            matched_y=True,
            match_score=0.92,
            match_reason="matched",
            dot=(90.0, 70.0),
        ),
    )
    frame = np.full((768, 1366, 3), (40, 60, 80), np.uint8)
    window = HudWindow(
        lambda: snapshot,
        lambda map_id: topology,
        refresh_hz=12.0,
        frame_provider=lambda max_width=960: frame,
        vision_status_provider=lambda: "CV 模板缺失（降级）",
    )
    try:
        # 全量诊断颜色断言前切到调试模式；简洁模式默认只保留关键叠加层。
        window.vision_canvas.set_view_mode("debug")
        window._sync_vision_toolbar()  # noqa: SLF001
        window.show()
        window.tabs.setCurrentIndex(1)
        app.processEvents()
        window.refresh_once()
        app.processEvents()
        image = window.grab()
        if image.isNull():
            raise AssertionError("视觉页离屏渲染失败")
        text = window.vision_label.text()
        if "融合目标 3（可攻击 1）" not in text:
            raise AssertionError(f"视觉页底栏未刷新精简信息: {text}")
        if "玩家定位 YOLO+CV" not in text or "出招 允许" not in text:
            raise AssertionError(f"视觉页底栏缺少关键状态: {text}")
        if "掌权" in text:
            raise AssertionError(f"视觉页底栏不应再混入拓扑/掌权信息: {text}")
        run_text = window.run_label.text()
        for needle in ("打怪 cast:aoe_burst", "硬直", "批次龄", "CV 模板缺失（降级）"):
            if needle not in run_text:
                raise AssertionError(f"全局顶栏运行状态缺少 {needle}: {run_text}")
        if "掌权" in run_text or "HP " in run_text:
            raise AssertionError(f"顶栏运行状态不应重复掌权/HP·MP: {run_text}")
        if "status" in window.vision_layer_checks or "status" in window.vision_canvas.layers:
            raise AssertionError("状态图层应已从视觉画布移至全局顶栏")
        if window.run_label.width() <= 0 or window.vitals_label.width() <= 0:
            raise AssertionError(
                f"顶栏运行状态/HP·MP 胶囊未获得可见宽度:"
                f" run={window.run_label.width()}, vitals={window.vitals_label.width()}"
            )
        vitals_text = window.vitals_label.text()
        if "HP " not in vitals_text or "MP " not in vitals_text or " · " not in vitals_text:
            raise AssertionError(f"顶栏 HP/MP 胶囊未合并显示: {vitals_text}")
        if window.run_label.sizeHint().height() < 44:
            raise AssertionError(
                f"运行状态胶囊应分两行并列显示: height={window.run_label.sizeHint().height()}"
            )
        hint_text = window.vision_hint_label.text()
        if "1366x768" not in hint_text or "滚轮缩放" not in hint_text:
            raise AssertionError(f"视觉页底栏右侧缺少帧尺寸/缩放提示: {hint_text}")
        if window.vision_hint_label.parentWidget() is not window.vision_footer:
            raise AssertionError("帧尺寸/缩放提示应位于融合目标同一栏右侧")
        if window.tabs.cornerWidget(QtCore.Qt.TopRightCorner) is not None:
            raise AssertionError("预览工具条不应再占用 Tab 栏 CornerWidget")
        if window.vision_toolbar_frame.parentWidget() is not window._vision_tab:  # noqa: SLF001
            raise AssertionError("预览工具条应作为视觉页内画布正上方独立一行")
        if not (32 <= window.vision_toolbar_frame.height() <= 36):
            raise AssertionError(
                f"预览工具条应为 32~36px 固定高度: {window.vision_toolbar_frame.height()}"
            )
        if not window.vision_toolbar_frame.isVisible():
            raise AssertionError("视觉融合预览页激活时预览工具条应显示")
        canvas = window.vision_canvas
        if (
            canvas.width() < 100
            or canvas.height() < 60
            or abs(canvas.width() / float(canvas.height()) - 1366.0 / 768.0) > 0.05
        ):
            raise AssertionError(
                f"预览画布未按采集帧比例贴合窗口，仍有大面积黑边:"
                f" {canvas.width()}x{canvas.height()}"
            )
        if window.tabs.tabBar().drawBase() or window.panel.tabs.tabBar().drawBase():
            raise AssertionError("Tab 栏应关闭默认基线，避免暂停原因下方出现白色横线")
        bottom_gap = window._vision_tab.height() - (  # noqa: SLF001
            window.vision_footer.y() + window.vision_footer.height()
        )
        if bottom_gap > 80:
            raise AssertionError(
                f"默认窗口视觉预览页下方空白过大: {bottom_gap}px"
            )
        stable_width = window.width()
        stable_canvas = (canvas.width(), canvas.height())
        for _ in range(5):
            window.refresh_once()
            app.processEvents()
        if window.width() != stable_width or (canvas.width(), canvas.height()) != stable_canvas:
            raise AssertionError(
                "视觉页定时刷新不应改变窗口/预览尺寸（会表现为一直自动放大）:"
                f" win {stable_width}->{window.width()},"
                f" canvas {stable_canvas}->{(canvas.width(), canvas.height())}"
            )
        qimage = image.toImage()
        # 用 numpy 向量计数代替逐像素 Python 扫描：既避免抽样漏掉细线，
        # 也不会因为扫描过慢跨过叠加保持窗口导致后续兜底断言失真。
        for expected in (
            "#3fbf7f", "#8a97a6", "#c05a5a", "#ffd23f", "#4dd0e1",
            "#ff9f43", "#ff70ff", "#ff4d4f", "#3cf028", "#ffff00", "#6ea8ff",
        ):
            if _count_rgb(qimage, expected, tolerance=8) <= 0:
                raise AssertionError(f"视觉页缺少 {expected}（叠加层未绘制）")

        # 蓝图 T4.2「YOLO 漏检时 CV 顶上」：CV 标定框始终可见（虚线）。
        # 预览叠加层保持：YOLO 短暂漏检（异步推理间隙/单帧漏检）时沿用最近有效框，
        # 不立刻闪烁消失；超过保持窗口仍无新检测才隐藏。
        cyan_before = _count_rgb(image.toImage(), "#4dd0e1")
        if cyan_before < 80:
            raise AssertionError(f"CV 标定框必须始终绘制（青色只有 {cyan_before}px）")
        window._snapshot_provider = lambda: replace(snapshot, yolo_player=None)  # noqa: SLF001
        window.refresh_once()
        app.processEvents()
        fallback = window.grab().toImage()
        if _count_rgb(fallback, "#4dd0e1") < 80:
            raise AssertionError("YOLO 漏检时 CV 兜底框必须仍在")
        yellow = _count_rgb(fallback, "#ffd23f")
        if yellow <= 200:
            raise AssertionError(f"YOLO 短暂漏检时应沿用最近有效框，避免闪烁（仅 {yellow}px）")
        # 超过保持窗口仍无新检测：YOLO 框隐藏，CV 兜底仍绘制。
        window.vision_canvas._held_yolo_at -= 10.0  # noqa: SLF001
        window.refresh_once()
        app.processEvents()
        expired = window.grab().toImage()
        if _count_rgb(expired, "#ffd23f") > 200:
            raise AssertionError("超过保持窗口后不应残留黄色玩家框")
        if _count_rgb(expired, "#4dd0e1") < 80:
            raise AssertionError("YOLO 框过期后 CV 兜底框必须仍在")
        # 回归：CV 的 bbox 是 vendor 口径 (x, y, w, h)，不是 YOLO 的角点。
        # 若当角点画，(600,300,40,80) 会被画成 (40,80)-(600,300) 横跨半屏的一大块，
        # 左上角区域就会出现青色；正确画法下那里什么都没有。
        corner = _count_rgb(
            fallback,
            "#4dd0e1",
            region=(0, 0, fallback.width() // 4, fallback.height() // 4),
        )
        if corner > 20:
            raise AssertionError(f"CV 兜底框位置错误：左上角出现了 {corner}px 青色（bbox 被当成角点画了）")
    finally:
        window.close()
        app.processEvents()
    return "三态怪框 + 玩家框/脚底 + CV 十字/兜底框已绘制，运行状态已移至全局顶栏"


def ui_polish() -> str:
    """桌面端精致化：状态胶囊溢出、顶栏地图徽章/分隔线/按钮层级、遥测底栏与 1280/1400 布局。"""
    from PySide6 import QtGui

    from ui_tools.hud import _StatusCapsuleBar
    from ui_tools.theme import ACCENT, DANGER, GUARD, SUCCESS, WARNING

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # 1) 状态胶囊溢出：窄宽度不再静默丢弃，保留高优先级告警并给出 +N 项/Tooltip。
    bar = _StatusCapsuleBar()
    bar.resize(560, 45)
    items = [
        ("打怪 cast:aoe_burst · 硬直", QtGui.QColor("#ff9f43")),
        ("批次龄 30ms", QtGui.QColor("#d8e0ea")),
        ("聚怪 走位中", QtGui.QColor(ACCENT)),
        ("守卫:黑山老妖 12.3s", QtGui.QColor(GUARD)),
        ("采集断流 400ms × 3", QtGui.QColor(DANGER)),
        ("状态栏遮挡", QtGui.QColor(DANGER)),
    ]
    bar.set_items(items)
    bar.show()
    app.processEvents()
    bar.grab()
    if bar.overflow_count() <= 0:
        raise AssertionError("窄宽度下状态胶囊应产生溢出计数")
    visible = [label for label, _tone in bar.visible_items() if not label.startswith("+")]
    for must in ("守卫:黑山老妖 12.3s", "采集断流 400ms × 3", "状态栏遮挡"):
        if must not in visible:
            raise AssertionError(f"高优先级告警被丢弃: {must} in {visible}")
    if not any(label.startswith("+") and label.endswith("项") for label, _ in bar.visible_items()):
        raise AssertionError(f"缺少 +N 项溢出胶囊: {bar.visible_items()}")
    tip = bar.toolTip()
    for label, _tone in items:
        if label not in tip:
            raise AssertionError(f"溢出 Tooltip 应列出全部状态文案，缺少: {label}")
    bar.close()

    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    snapshot = replace(_snapshot(topology.platforms[0]), pressed_keys=("right", "up"))
    state = {"snapshot": snapshot}
    frame = np.full((768, 1366, 3), (40, 60, 80), np.uint8)
    window = HudWindow(
        lambda: state["snapshot"],
        lambda map_id: topology if map_id == _MAP_ID else None,
        refresh_hz=12.0,
        frame_provider=lambda max_width=960: frame,
    )
    try:
        window.show()
        window.resize(1280, 720)
        app.processEvents()
        window.refresh_once()
        app.processEvents()
        # 2) 地图就绪徽章 + 连接徽章点 + 操作按钮层级 + 分隔线。
        badge = window.map_ready_label.text()
        if str(_MAP_ID) not in badge or "●" not in badge or SUCCESS not in badge:
            raise AssertionError(f"顶栏地图/就绪徽章异常: {badge}")
        if window._header_divider.parentWidget() is not window._header_bar or window._header_divider.width() != 1:
            raise AssertionError("连接徽章与操作按钮之间应有 1px 竖向分隔线")
        if "<br>" not in window.link_label.text() or "●" not in window.link_label.text():
            raise AssertionError(f"连接状态应为紧凑双行徽章点样式: {window.link_label.text()}")
        if (
            window.panel._resume_button.objectName() != "primary"
            or window.panel._standby_button.objectName() != "quiet"
            or window.panel._pause_button.objectName() != "quiet"
            or window.panel._emergency_button.objectName() != "danger"
        ):
            raise AssertionError("恢复/待命/暂停/急停视觉层级对象名未按预期设置")
        # 3) 遥测底栏：等宽分区/分隔符 + 按键高亮徽章。
        bottom = window.bottom_label.text()
        if "│" not in bottom or "平台=" not in bottom or "坐标=" not in bottom or "按键=" not in bottom:
            raise AssertionError(f"底栏遥测条缺少分区/分隔符: {bottom}")
        if WARNING not in bottom or "按键=right,up" not in bottom:
            raise AssertionError(f"非空按键应以高亮徽章显示: {bottom}")
        state["snapshot"] = replace(snapshot, pressed_keys=(), ready=False)
        window.refresh_once()
        app.processEvents()
        if DANGER not in window.map_ready_label.text():
            raise AssertionError(f"未就绪应显示红色圆点: {window.map_ready_label.text()}")
        if "按键=—" not in window.bottom_label.text():
            raise AssertionError(f"空按键应显示占位: {window.bottom_label.text()}")

        # 4) 1280x720 与 1400x700 无控件重叠/越界/截断。
        state["snapshot"] = snapshot
        for width, height in ((1280, 720), (1400, 700)):
            window.resize(width, height)
            app.processEvents()
            window.refresh_once()
            app.processEvents()
            if window.width() > width:
                raise AssertionError(f"窗口最小宽度超过 {width}: {window.width()}")
            header = window._header_bar
            children = [
                child
                for child in header.findChildren(QtWidgets.QWidget)
                if child.parentWidget() is header and child.isVisible() and child.width() > 0
            ]
            for child in children:
                g = child.geometry()
                if g.right() > header.width() + 1 or g.bottom() > header.height() + 1:
                    raise AssertionError(f"顶栏控件越界 @{width}: {child.objectName()} {g}")
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    inter = children[i].geometry().intersected(children[j].geometry())
                    if inter.width() > 1 and inter.height() > 1:
                        raise AssertionError(
                            f"顶栏控件重叠 @{width}: {children[i].objectName()} / {children[j].objectName()}"
                        )
            status = window.panel.status
            if status.width() < 120:
                raise AssertionError(f"底部状态栏被遥测条挤得过窄: {status.width()}")
            if window.bottom_label.width() + 2 < window.bottom_label.sizeHint().width():
                raise AssertionError("底栏遥测文字被截断")
            # 视觉页：工具条 32~36px、底栏分段不截断、画布居中。
            window.tabs.setCurrentIndex(1)
            app.processEvents()
            window.refresh_once()
            app.processEvents()
            toolbar = window.vision_toolbar_frame
            if not (32 <= toolbar.height() <= 36):
                raise AssertionError(f"视觉工具条高度越界: {toolbar.height()}")
            if toolbar.y() >= window.vision_canvas.y():
                raise AssertionError("视觉工具条应位于画布正上方")
            doc = QtGui.QTextDocument()
            doc.setDefaultFont(window.vision_label.font())
            doc.setHtml(window.vision_label.text())
            if doc.idealWidth() > window.vision_label.width() + 2:
                raise AssertionError(
                    f"视觉页分段底栏文字被截断 @{width}: {doc.idealWidth()} > {window.vision_label.width()}"
                )
            hint = window.vision_hint_label
            if hint.fontMetrics().horizontalAdvance(hint.text()) > hint.width() + 2:
                raise AssertionError(f"视觉页右侧操作提示被截断 @{width}")
            if window.vision_label.geometry().right() >= hint.geometry().left():
                raise AssertionError("视觉页底栏左右分区重叠")
            canvas = window.vision_canvas
            scale, offset_x, _offset_y, draw_w, _draw_h = canvas._geometry(1366, 768)  # noqa: SLF001
            if draw_w < canvas.width() and abs(offset_x - (canvas.width() - draw_w) / 2.0) > 1.0:
                raise AssertionError("预览画面未在画布内水平居中")
            if window.width() != width:
                raise AssertionError(f"@{width} 窗口被布局撑大: {window.width()}")
            window.tabs.setCurrentIndex(0)
            app.processEvents()
    finally:
        window.close()
        app.processEvents()
    return "状态胶囊溢出/Tooltip、顶栏地图徽章+分隔线+按钮层级、遥测底栏与 1280/1400 布局均正常"


def link_status_display() -> str:
    """T7.1 连接状态行：共享内存出帧 + 外部接管端口（HUD 顶栏 + 控制面板）。"""
    from ui_tools.labels import link_status_parts

    expected = (
        (
            {"enabled": True, "active": True, "seq": 12, "last_error": ""},
            {"enabled": True, "listening": True, "port": 47653},
            ["ok", "warn"],
        ),
        (
            {"enabled": True, "active": True, "seq": 3, "last_error": ""},
            {
                "enabled": True,
                "listening": True,
                "port": 47653,
                "owner_connected": True,
                "lease_ms": 1800,
            },
            ["ok", "ok"],
        ),
        (
            {"enabled": True, "active": False, "last_error": "FileExistsError: occupied"},
            {"enabled": False, "active": False},
            ["error", "off"],
        ),
        (None, None, ["off", "off"]),
    )
    for shm_info, override_info, levels in expected:
        parts = link_status_parts(shm_info, override_info)
        if [level for _, level in parts] != levels:
            raise AssertionError(f"连接级别不符: {parts} != {levels}")
    waiting = link_status_parts(
        {"enabled": True, "active": True, "seq": 0, "publishes": 0, "last_error": ""},
        None,
    )
    if "等待首帧" not in waiting[0][0]:
        raise AssertionError(f"共享内存尚未发布时应显示等待首帧: {waiting}")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    snapshot = replace(
        _snapshot(topology.platforms[0]),
        shm={
            "enabled": True,
            "active": True,
            "seq": 42,
            "name": "LocalKVM_Frame_v1",
            "target_fps": 30.0,
        },
        override={
            "enabled": True,
            "listening": True,
            "port": 47653,
            "owner_connected": True,
            "lease_ms": 1800,
        },
    )
    state = {"snapshot": snapshot}
    window = HudWindow(
        lambda: state["snapshot"],
        lambda mid: topology if mid == _MAP_ID else None,
    )
    try:
        window.show()
        app.processEvents()
        window.refresh_once()
        app.processEvents()
        hud_text = window.link_label.text()
        for needle in ("共享内存 本端就绪 seq=42", "外部接管 已连接 租约1.8s"):
            if needle not in hud_text:
                raise AssertionError(f"HUD 连接行缺少 {needle}: {hud_text}")
        if "<br>" not in hud_text:
            raise AssertionError(f"连接状态应分成两行并列显示: {hud_text}")
        if window.panel._link_caption.text() != "连接：":  # noqa: SLF001
            raise AssertionError("连接状态缺少左侧「连接：」标签")
        panel_text = window.panel._link_label.text()  # noqa: SLF001 - 只读断言
        for needle in ("共享内存 本端就绪", "外部接管 已连接"):
            if needle not in panel_text:
                raise AssertionError(f"控制面板连接行缺少 {needle}: {panel_text}")
        tip = window.panel._link_label.toolTip()  # noqa: SLF001
        if "LocalKVM_Frame_v1" not in tip or "47653" not in tip:
            raise AssertionError(f"连接提示缺少段名/端口: {tip}")
        if "单向写入" not in tip or "无法探测" not in tip:
            raise AssertionError(f"连接提示应说明共享内存单向写入无法探测读取端: {tip}")

        state["snapshot"] = replace(
            snapshot,
            shm={"enabled": False, "active": False},
            override={"enabled": False, "active": False},
        )
        window.refresh_once()
        app.processEvents()
        if "已关闭" not in window.link_label.text():
            raise AssertionError("HUD 关闭态未显示「已关闭」")
        if "已关闭" not in window.panel._link_label.text():  # noqa: SLF001
            raise AssertionError("控制面板关闭态未显示「已关闭」")
        if window.grab().isNull():
            raise AssertionError("连接状态行离屏渲染失败")
    finally:
        window.close()
        app.processEvents()
    return "连接行四态（本端就绪+已连接 / 监听中 / 失败 / 关闭）与 tooltip 在 HUD 与控制面板均正确"


def action_coverage() -> str:
    """每种构图动作都必须有 HUD 颜色与中文标签，防止新动作在预览图上「隐形」。"""
    from planner import map_compiler as mc
    from ui_tools.hud import _EDGE_COLORS
    from ui_tools.labels import ACTION_TEXT

    actions = {
        mc.ACTION_WALK,
        mc.ACTION_JUMP,
        mc.ACTION_DROP,
        mc.ACTION_DOWN_JUMP,
        mc.ACTION_CLIMB,
        mc.ACTION_CLIMB_DOWN,
        mc.ACTION_ROPE_GRAB,
        mc.ACTION_ROPE_CHAIN,
        mc.ACTION_TELEPORT,
    }
    if set(_EDGE_COLORS) != actions:
        raise AssertionError(f"HUD 颜色表与动作集合不一致: {set(_EDGE_COLORS) ^ actions}")
    if set(ACTION_TEXT) != actions:
        raise AssertionError(f"中文标签表与动作集合不一致: {set(ACTION_TEXT) ^ actions}")
    compiled = mc.compile_map_file(104040000, mc.load_compiler_params())
    used = {edge.action for edge in compiled.edges}
    missing = used - set(_EDGE_COLORS)
    if missing:
        raise AssertionError(f"实机图使用了没有颜色的动作: {missing}")
    return f"7 类动作颜色/标签齐全；104040000 实际使用 {sorted(used)}"


def snapshot_stall_display() -> str:
    """T7.2：感知快照停滞红色提示 + 启动待命按钮/文案。"""
    import time as _time

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    snapshot = replace(_snapshot(topology.platforms[0]), ts=_time.perf_counter())
    state = {"snapshot": snapshot}
    window = HudWindow(
        lambda: state["snapshot"],
        lambda mid: topology if mid == _MAP_ID else None,
    )
    try:
        window.show()
        app.processEvents()
        window.refresh_once()
        app.processEvents()
        if window.stale_label.isVisible():
            raise AssertionError("新快照不应显示停滞告警")
        # 模拟“快照对象不再更新”：把最近一次到达时间往前拨 5 秒。
        window._last_snapshot_at = _time.perf_counter() - 5.0  # noqa: SLF001
        window.refresh_once()
        app.processEvents()
        hud_text = window.stale_label.text()
        if not window.stale_label.isVisible() or "感知快照停滞" not in hud_text:
            raise AssertionError(f"HUD 未显示快照停滞告警: {hud_text}")
        panel_text = window.panel._stale_label.text()  # noqa: SLF001
        if not window.panel._stale_label.isVisible() or "感知快照停滞" not in panel_text:  # noqa: SLF001
            raise AssertionError(f"控制面板未显示快照停滞告警: {panel_text}")
        # 新快照到达后告警应自动消失。
        state["snapshot"] = replace(snapshot, ts=_time.perf_counter())
        window.refresh_once()
        app.processEvents()
        if window.stale_label.isVisible() or window.panel._stale_label.isVisible():  # noqa: SLF001
            raise AssertionError("新快照到达后停滞告警未消失")

        # 启动待命：掌权=Idle，但恢复按钮可用、暂停按钮禁用、文案明确。
        standby = replace(
            snapshot,
            control_owner="Idle",
            runtime={"paused": True, "pause_reason": "startup", "last_error": ""},
        )
        window.panel.refresh(standby)
        if "待命" not in window.panel._owner_label.text():  # noqa: SLF001
            raise AssertionError(f"待命文案错误: {window.panel._owner_label.text()}")  # noqa: SLF001
        if not window.panel._resume_button.isEnabled():  # noqa: SLF001
            raise AssertionError("待命时恢复按钮必须可用")
        if window.panel._pause_button.isEnabled():  # noqa: SLF001
            raise AssertionError("待命时暂停按钮应禁用")
        if "待命" not in window.panel._pause_reason_label.text():  # noqa: SLF001
            raise AssertionError(f"待命原因错误: {window.panel._pause_reason_label.text()}")  # noqa: SLF001

        # 运行中切待命（允许外部接管）：按钮状态与文案同步切换。
        runtime_standby = replace(
            snapshot,
            control_owner="Idle",
            runtime={"paused": True, "pause_reason": "standby", "last_error": ""},
        )
        window.panel.refresh(runtime_standby)
        if "允许外部接管" not in window.panel._owner_label.text():  # noqa: SLF001
            raise AssertionError(
                f"运行待命文案错误: {window.panel._owner_label.text()}"  # noqa: SLF001
            )
        if window.panel._standby_button.isEnabled():  # noqa: SLF001
            raise AssertionError("已待命时待命按钮应禁用")
        if not window.panel._resume_button.isEnabled():  # noqa: SLF001
            raise AssertionError("运行待命时恢复按钮必须可用")
        if "允许外部接管" not in window.panel._pause_reason_label.text():  # noqa: SLF001
            raise AssertionError(
                f"运行待命原因错误: {window.panel._pause_reason_label.text()}"  # noqa: SLF001
            )
    finally:
        window.close()
        app.processEvents()
    return "快照停滞红色告警可显示/自动消失；启动待命/运行待命按钮与文案正确"


def manual_preview_button() -> str:
    """预览页“人工接管”按钮：begin/续租/结束，按钮与状态文案同步。"""
    import time as _time

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    snapshot = replace(_snapshot(topology.platforms[0]), ts=_time.perf_counter())

    class _FakeManual:
        def __init__(self) -> None:
            self.active = False
            self.keys = frozenset()

        def begin(self):
            self.active = True
            return True, ""

        def end(self) -> None:
            self.active = False

        def renew(self) -> bool:
            return self.active

        def set_keys(self, keys) -> None:
            self.keys = frozenset(keys or ())

    manual = _FakeManual()
    window = HudWindow(
        lambda: snapshot,
        lambda mid: topology if mid == _MAP_ID else None,
        manual=manual,
    )
    try:
        window.show()
        app.processEvents()
        if not window.manual_button.isEnabled():
            raise AssertionError("带 manual 控制器时人工接管按钮应可用")
        toolbar = window.manual_button.parentWidget()
        if toolbar is None or toolbar.objectName() != "visionToolbar":
            raise AssertionError("人工接管按钮应位于预览工具条中")
        layout = toolbar.layout()
        if layout is None or layout.indexOf(window.manual_button) != 0:
            raise AssertionError("人工接管按钮应排在预览工具条最前面")
        if window.tabs.cornerWidget(QtCore.Qt.TopRightCorner) is not None:
            raise AssertionError("预览工具条不应再占用 Tab 栏 CornerWidget")
        if toolbar.parentWidget() is not window._vision_tab:  # noqa: SLF001
            raise AssertionError("预览工具条应放在视觉页画布正上方")
        if toolbar.isVisible():
            raise AssertionError("未切到视觉融合预览页时预览工具条不应显示")
        window.tabs.setCurrentIndex(1)
        app.processEvents()
        if not toolbar.isVisible():
            raise AssertionError("切到视觉融合预览页后预览工具条应显示")
        if window.manual_button.height() > 24:
            raise AssertionError(
                f"预览工具条按钮未缩小，边框容易被裁剪: height={window.manual_button.height()}"
            )
        if window.manual_status.isVisible() or window.manual_status.parentWidget() is not None:
            raise AssertionError("人工接管按钮的说明注释不应再显示在界面上")
        window.manual_button.click()
        app.processEvents()
        if not manual.active or not window.manual_button.isChecked():
            raise AssertionError("点击人工接管未进入接管态")
        if "人工接管中" not in window.manual_status.text():
            raise AssertionError(f"接管状态文案错误: {window.manual_status.text()}")
        window._manual_tick()  # noqa: SLF001
        window._end_manual()  # noqa: SLF001
        if manual.active or window.manual_button.isChecked():
            raise AssertionError("结束接管未释放租约/按钮未复位")
        window.tabs.setCurrentIndex(0)
        app.processEvents()
        if toolbar.isVisible():
            raise AssertionError("切离视觉融合预览页后预览工具条应隐藏")
    finally:
        window.close()
        app.processEvents()
    return "人工接管按钮 begin/续租/结束与状态文案正确"


_TESTS = (
    ("snapshot_rate", snapshot_rate),
    ("engine_binding", engine_map_binding),
    ("hud_paint", hud_offscreen_paint),
    ("link_status", link_status_display),
    ("snapshot_stall", snapshot_stall_display),
    ("manual_button", manual_preview_button),
    ("compiled_overlay", compiled_overlay),
    ("action_coverage", action_coverage),
    ("vision_tab", vision_tab),
    ("ui_polish", ui_polish),
    ("measure", measure_analysis),
    ("replay", replay_window),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T2.6 最小 HUD 自检")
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
