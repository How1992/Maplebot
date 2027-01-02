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


def minimap_pip_and_geofence() -> str:
    """拓扑页左上角实时小地图浮窗：裁剪/切图清空/缩放不变/鼠标隔离/偏好持久化 + 电子围栏预留接口。"""
    import json
    import tempfile

    from PySide6 import QtGui

    from ui_tools.minimap_pip import GeofenceZone, map_display_name

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    topology = PlatformMap.load(_MAP_ID, _ROOT / "data" / "maps")
    compiled = None
    try:
        from planner.map_compiler import load_compiled

        compiled = load_compiled(_ROOT / "data" / "compiled" / f"{_MAP_ID}.json")
    except Exception:
        compiled = None
    base = _snapshot(topology.platforms[0])
    frame = np.full((768, 1366, 3), 24, np.uint8)
    box = (100, 60, 160, 120)  # x, y, w, h（帧坐标系内画布框）
    frame[60:180, 100:260] = (0, 0, 255)  # BGR 红：校验 PiP 图像确实来自裁剪区域
    minimap = MinimapView(inner_box=box, match_reason="no_scroll", matched_x=True, matched_y=True)
    state = {"snapshot": replace(base, minimap_view=minimap, ready=True, map_id=_MAP_ID), "frames": 0}

    def frame_provider(max_width=0):
        state["frames"] += 1
        return frame

    class _FakeGeometry:
        step_x = 2.0
        step_y = 2.0
        center_x = 100.0
        center_y = 50.0
        display_scale = 1.0

        def world(self, canvas_x, canvas_y):
            return (
                (canvas_x + 0.5) * self.step_x - self.center_x,
                canvas_y * self.step_y - self.center_y,
            )

    def geometry_provider(map_id):
        return _FakeGeometry() if map_id == _MAP_ID else None

    def click(canvas, point, button=QtCore.Qt.LeftButton):
        canvas.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonPress,
                QtCore.QPointF(point),
                button,
                button,
                QtCore.Qt.NoModifier,
            )
        )
        canvas.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseButtonRelease,
                QtCore.QPointF(point),
                button,
                QtCore.Qt.NoButton,
                QtCore.Qt.NoModifier,
            )
        )
        app.processEvents()

    with tempfile.TemporaryDirectory() as folder:
        window = HudWindow(
            lambda: state["snapshot"],
            lambda mid: topology if mid == _MAP_ID else None,
            refresh_hz=12.0,
            compiled_provider=lambda mid: compiled if mid == _MAP_ID else None,
            frame_provider=frame_provider,
            snapshot_frame_provider=frame_provider,
            minimap_geometry_provider=geometry_provider,
            config_dir=folder,
        )
        try:
            window._timer.stop()  # noqa: SLF001 - 测试手动驱动刷新
            window._preview_timer.stop()  # noqa: SLF001
            window.resize(1280, 720)
            window.show()
            app.processEvents()
            window.refresh_once()
            app.processEvents()
            canvas = window.canvas
            if window.tabs.currentIndex() != 0:
                raise AssertionError("测试应位于拓扑/寻路页")
            # 1) 有帧：按 inner_box 裁剪并渲染到左上角固定浮窗。
            if not canvas.show_minimap_pip or canvas._minimap_pip_image is None:  # noqa: SLF001
                raise AssertionError("开启开关且有实时帧时浮窗应显示小地图图像")
            card = canvas._minimap_pip_rect  # noqa: SLF001
            image_rect = canvas._minimap_image_rect  # noqa: SLF001
            if card is None or image_rect is None:
                raise AssertionError("浮窗卡片/图像矩形未计算")
            if abs(card.left() - 12.0) > 0.5 or abs(card.top() - 40.0) > 0.5:
                raise AssertionError(f"浮窗应固定在画布左上角(12,40): {card}")
            if card.width() > 260 or card.height() > 210:
                raise AssertionError(f"浮窗尺寸超出上限: {card.width()}x{card.height()}")
            aspect = image_rect.width() / image_rect.height()
            if abs(aspect - 160.0 / 120.0) > 0.03:
                raise AssertionError(f"浮窗应保持小地图宽高比(4:3): {aspect}")
            if not card.contains(image_rect):
                raise AssertionError(f"图像区超出卡片: {image_rect} not in {card}")
            # 地图中文名：浮窗标题与顶栏徽章都应显示本地表中文名而不是纯编号（未知图回退编号）。
            expected_name = map_display_name(_MAP_ID)
            if not expected_name:
                raise AssertionError("本地地图表应能查到测试地图的中文名")
            if canvas._minimap_pip_name != expected_name:  # noqa: SLF001
                raise AssertionError(
                    f"浮窗标题应带地图中文名: {canvas._minimap_pip_name!r} != {expected_name!r}"
                )
            if expected_name not in window.map_ready_label.text():
                raise AssertionError(
                    f"顶栏地图徽章应显示中文名 {expected_name}: {window.map_ready_label.text()}"
                )
            if map_display_name(999999) != "":
                raise AssertionError("未知地图 ID 应回退空串由编号兜底")
            for rect, _mode in canvas._mode_rects:  # noqa: SLF001
                if card.intersects(rect):
                    raise AssertionError(f"浮窗不应遮挡 精简/全图 按钮: {card} vs {rect}")
            legend = canvas._legend_box  # noqa: SLF001
            if legend is not None and card.intersects(legend):
                raise AssertionError(f"浮窗不应遮挡右上图例: {card} vs {legend}")
            grab = canvas.grab().toImage()
            cx = int(round(image_rect.center().x()))
            cy = int(round(image_rect.center().y()))
            color = grab.pixelColor(cx, cy)
            if not (color.red() > 180 and color.green() < 90 and color.blue() < 90):
                raise AssertionError(f"浮窗图像应来自裁剪的小地图区域(红): {color.name()}")

            # 2) 坐标映射：归一化 <-> 浮窗像素 <-> 世界坐标。
            pip_pos = canvas.norm_to_pip_pos(0.25, 0.75)
            if pip_pos is None:
                raise AssertionError("norm_to_pip_pos 应返回像素坐标")
            expect_x = image_rect.left() + 0.25 * image_rect.width()
            expect_y = image_rect.top() + 0.75 * image_rect.height()
            if abs(pip_pos[0] - expect_x) > 1e-6 or abs(pip_pos[1] - expect_y) > 1e-6:
                raise AssertionError(f"norm_to_pip_pos 映射错误: {pip_pos} != {(expect_x, expect_y)}")
            back_norm = canvas.pip_pos_to_norm(QtCore.QPointF(*pip_pos))
            if back_norm is None or abs(back_norm[0] - 0.25) > 1e-6 or abs(back_norm[1] - 0.75) > 1e-6:
                raise AssertionError(f"pip_pos_to_norm 往返错误: {back_norm}")
            world = canvas.norm_to_world(0.5, 0.5)
            # canvas_x = 0 + 0.5*160 = 80；canvas_y = 0.5*120 = 60 → world=(80.5*2-100, 60*2-50)=(61,70)
            if world is None or abs(world[0] - 61.0) > 1e-6 or abs(world[1] - 70.0) > 1e-6:
                raise AssertionError(f"norm_to_world 换算错误: {world} != (61, 70)")
            world_back = canvas.world_to_norm(61.0, 70.0)
            if world_back is None or abs(world_back[0] - 0.5) > 1e-6 or abs(world_back[1] - 0.5) > 1e-6:
                raise AssertionError(f"world_to_norm 逆变换错误: {world_back}")

            # 3) 鼠标隔离：浮窗内滚轮/按下/拖拽不缩放、不平移、不触发底层操作。
            zoom0, pan0 = canvas._zoom, (canvas._pan_x, canvas._pan_y)  # noqa: SLF001
            center = card.center()
            wheel = QtGui.QWheelEvent(
                center,
                canvas.mapToGlobal(center.toPoint()),
                QtCore.QPoint(0, 0),
                QtCore.QPoint(0, 120),
                QtCore.Qt.NoButton,
                QtCore.Qt.NoModifier,
                QtCore.Qt.NoScrollPhase,
                False,
            )
            canvas.wheelEvent(wheel)
            if abs(canvas._zoom - zoom0) > 1e-9:  # noqa: SLF001
                raise AssertionError("浮窗内滚轮不应缩放底层拓扑画布")
            canvas.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonPress,
                    center,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoModifier,
                )
            )
            move = QtCore.QPointF(center.x() + 40.0, center.y() + 30.0)
            canvas.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseMove,
                    move,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoModifier,
                )
            )
            canvas.mouseReleaseEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonRelease,
                    move,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoModifier,
                )
            )
            if canvas._drag is not None:  # noqa: SLF001
                raise AssertionError("浮窗内按下不应启动底层画布拖拽")
            if abs(canvas._pan_x - pan0[0]) > 1e-9 or abs(canvas._pan_y - pan0[1]) > 1e-9:  # noqa: SLF001
                raise AssertionError("浮窗内拖拽不应平移底层拓扑画布")
            # 浮窗外（画布中部）按下拖动仍应正常平移。
            outside = QtCore.QPointF(canvas.width() * 0.55, canvas.height() * 0.6)
            canvas.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonPress,
                    outside,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoModifier,
                )
            )
            canvas.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseMove,
                    QtCore.QPointF(outside.x() + 30.0, outside.y()),
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoModifier,
                )
            )
            canvas.mouseReleaseEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonRelease,
                    outside,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoModifier,
                )
            )
            if abs(canvas._pan_x - pan0[0]) < 1e-6:  # noqa: SLF001
                raise AssertionError("浮窗外拖拽应正常平移拓扑画布")
            canvas._pan_x = 0.0  # noqa: SLF001
            canvas._pan_y = 0.0  # noqa: SLF001

            # 4) 缩放/平移时浮窗位置与大小固定不变（固定屏幕坐标，不随拓扑变形）。
            rect_before = (card.left(), card.top(), card.width(), card.height())
            canvas._zoom = 2.6  # noqa: SLF001
            canvas._pan_x = 35.0  # noqa: SLF001
            canvas._pan_y = -18.0  # noqa: SLF001
            canvas.grab()
            card2 = canvas._minimap_pip_rect  # noqa: SLF001
            rect_after = (card2.left(), card2.top(), card2.width(), card2.height())
            if any(abs(a - b) > 1e-6 for a, b in zip(rect_before, rect_after)):
                raise AssertionError(f"缩放/平移后浮窗位置尺寸应固定: {rect_before} -> {rect_after}")
            canvas._zoom = 1.0  # noqa: SLF001
            canvas._pan_x = 0.0  # noqa: SLF001
            canvas._pan_y = 0.0  # noqa: SLF001

            # 5) 电子围栏叠加接口：喂入测试矩形/多边形后正确映射绘制，清空后恢复默认。
            def px_at(nx, ny):
                return grab_img.pixelColor(
                    int(round(image_rect.left() + nx * image_rect.width())),
                    int(round(image_rect.top() + ny * image_rect.height())),
                )

            grab_img = canvas.grab().toImage()
            base_rect = px_at(0.3, 0.3)      # 测试矩形内（0.1..0.5）
            base_out = px_at(0.15, 0.8)      # 矩形与多边形外
            base_poly = px_at(0.78, 0.72)    # 测试多边形内（三角形内部）
            canvas.set_geofences(
                [
                    GeofenceZone(
                        zone_id="test_rect",
                        name="测试矩形",
                        kind="forbid",
                        shape="rect",
                        points_norm=((0.1, 0.1), (0.5, 0.5)),
                    ),
                    GeofenceZone(
                        zone_id="test_poly",
                        name="测试多边形",
                        kind="allow",
                        shape="polygon",
                        points_norm=((0.6, 0.55), (0.95, 0.6), (0.8, 0.95)),
                    ),
                ]
            )
            grab_img = canvas.grab().toImage()
            fence_rect = px_at(0.3, 0.3)
            fence_out = px_at(0.15, 0.8)
            fence_poly = px_at(0.78, 0.72)
            if abs(fence_rect.green() - base_rect.green()) < 4:
                raise AssertionError(
                    f"围栏矩形内应被半透明叠加绘制: {base_rect.name()} -> {fence_rect.name()}"
                )
            if abs(fence_poly.green() - base_poly.green()) < 20:
                raise AssertionError(
                    f"围栏多边形内应被叠加绘制: {base_poly.name()} -> {fence_poly.name()}"
                )
            if abs(fence_out.green() - base_out.green()) > 3:
                raise AssertionError(
                    f"围栏外的像素不应被改动: {base_out.name()} -> {fence_out.name()}"
                )
            canvas.set_geofences([])
            if canvas.geofences:
                raise AssertionError("清空围栏后应保持默认空列表")
            grab_img = canvas.grab().toImage()
            reset_rect = px_at(0.3, 0.3)
            if abs(reset_rect.green() - base_rect.green()) > 3:
                raise AssertionError("清空围栏后叠加层应消失")

            # 6) 右下角「小地图」胶囊开关 + ui_preferences.json 持久化。
            pip_btn = next(
                rect for rect, action in canvas._view_btn_rects if action == "minimap"  # noqa: SLF001
            )
            click(canvas, pip_btn.center())
            if canvas.show_minimap_pip:
                raise AssertionError("点击「小地图」胶囊应关闭浮窗")
            prefs_file = Path(folder) / "ui_preferences.json"
            prefs = json.loads(prefs_file.read_text(encoding="utf-8"))
            if prefs.get("topology", {}).get("show_minimap_pip") is not False:
                raise AssertionError(f"开关应持久化到 ui_preferences.json: {prefs}")
            frames_before = state["frames"]
            window.refresh_once()
            window.refresh_once()
            if state["frames"] != frames_before:
                raise AssertionError("关闭浮窗后拓扑页不应再拉取实时帧裁剪")
            # 关闭状态再开图（新窗口读取偏好）应为关闭。
            window2 = HudWindow(
                lambda: state["snapshot"],
                lambda mid: topology if mid == _MAP_ID else None,
                refresh_hz=12.0,
                frame_provider=frame_provider,
                config_dir=folder,
            )
            try:
                if window2.canvas.show_minimap_pip:
                    raise AssertionError("新窗口应读取到 show_minimap_pip=false 偏好")
            finally:
                window2.close()
                app.processEvents()
            # 再点一次恢复显示，并刷新出图像。
            pip_btn = next(
                rect for rect, action in canvas._view_btn_rects if action == "minimap"  # noqa: SLF001
            )
            click(canvas, pip_btn.center())
            if not canvas.show_minimap_pip:
                raise AssertionError("再次点击应恢复浮窗显示")
            prefs = json.loads(prefs_file.read_text(encoding="utf-8"))
            if prefs.get("topology", {}).get("show_minimap_pip") is not True:
                raise AssertionError(f"恢复显示后偏好应写回 true: {prefs}")
            window.refresh_once()
            app.processEvents()
            if canvas._minimap_pip_image is None:  # noqa: SLF001
                raise AssertionError("重新开启后应刷新出实时小地图图像")

            # 7) 切图 / 无帧 / 非法裁剪框：立即清空旧图，不保留上一张图残影。
            other = replace(
                state["snapshot"],
                map_id=_DECOR_MAP_ID,
                minimap_view=MinimapView(),
                ready=True,
            )
            state["snapshot"] = other
            window.refresh_once()
            app.processEvents()
            if canvas._minimap_pip_image is not None:  # noqa: SLF001
                raise AssertionError("切图后应立即清空上一张图的实时小地图（无残影）")
            if canvas._minimap_pip_map_id != _DECOR_MAP_ID:  # noqa: SLF001
                raise AssertionError(f"浮窗应跟随换图: {canvas._minimap_pip_map_id}")  # noqa: SLF001
            state["snapshot"] = replace(base, minimap_view=minimap, ready=True, map_id=_MAP_ID)
            window.refresh_once()
            app.processEvents()
            if canvas._minimap_pip_image is None:  # noqa: SLF001
                raise AssertionError("切回有帧地图后应重新出现实时小地图")
            bad_box = replace(
                base,
                minimap_view=MinimapView(inner_box=(5000, 5000, 10, 10)),
                ready=True,
                map_id=_MAP_ID,
            )
            state["snapshot"] = bad_box
            window.refresh_once()
            app.processEvents()
            if canvas._minimap_pip_image is not None:  # noqa: SLF001
                raise AssertionError("非法/越界 inner_box 应清空旧图并降级为占位提示")
            state["snapshot"] = replace(base, minimap_view=minimap, ready=True, map_id=_MAP_ID)
            window.refresh_once()
            app.processEvents()
            state["snapshot"] = replace(base, minimap_view=None, ready=True, map_id=_MAP_ID)
            window.refresh_once()
            app.processEvents()
            if canvas._minimap_pip_image is not None:  # noqa: SLF001
                raise AssertionError("minimap_view 无效时应清空旧图（不保留残影）")
        finally:
            window.close()
            app.processEvents()
    return (
        "浮窗固定左上角/保持宽高比/不遮按钮与图例；缩放平移不变；浮窗内滚轮与拖拽被隔离；"
        "围栏叠加对齐且默认空；开关持久化；切图/无帧/非法框即清空无残影"
    )


def combat_intent_overlay() -> str:
    """视觉/拓扑画布战斗意图叠加：范围框符号、锁定连线、走位旗标、贴边禁战、图层开关与偏好持久化。"""
    import json
    import tempfile

    from PySide6 import QtGui

    from contracts import VisionView
    from planner.map_compiler import load_compiled
    from ui_tools.hud import HudWindow, TopologyCanvas, VisionCanvas
    from ui_tools.theme import DANGER, GUARD, INTENT_CHASE, INTENT_CLUSTER, INTENT_STAND

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _near(color: QtGui.QColor, hex_value: str, tol: int = 38) -> bool:
        target = QtGui.QColor(hex_value)
        return (
            abs(color.red() - target.red()) <= tol
            and abs(color.green() - target.green()) <= tol
            and abs(color.blue() - target.blue()) <= tol
        )

    def _count_near(
        image: QtGui.QImage,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        hex_value: str,
        *,
        tol: int = 38,
        step: int = 1,
    ) -> int:
        left = max(0, int(min(x0, x1)))
        right = min(image.width() - 1, int(max(x0, x1)))
        top = max(0, int(min(y0, y1)))
        bottom = min(image.height() - 1, int(max(y0, y1)))
        hits = 0
        for px in range(left, right + 1, step):
            for py in range(top, bottom + 1, step):
                if _near(image.pixelColor(px, py), hex_value, tol):
                    hits += 1
        return hits

    def _vision_snapshot(combat: dict, monsters: list[dict]) -> UIStateSnapshot:
        world = WorldState(
            wx=0.0, wy=0.0, vx=0.0, vy=0.0, eff_x=0.0, plat_id=1, rope_id=None,
            monsters=list(monsters),
        )
        yolo_player = {
            "bbox": (600.0, 300.0, 640.0, 380.0),
            "feet": (620.0, 380.0),
            "facing": "right",
        }
        cv_player = {
            "bbox": (600, 300, 40, 80),
            "feet": (620.0, 380.0),
            "facing": "right",
            "source": "nametag_text",
            "fresh": True,
            "matched": True,
        }
        return UIStateSnapshot(
            ts=10.0,
            control_owner="Combat",
            pressed_keys=(),
            world=world,
            route=None,
            nav_state="IDLE",
            perf={},
            alerts=(),
            map_id=1,
            frame_size=(1366, 768),
            vision=VisionView(frame_id=2, batch_ts=9.98, usable_for_attack=True),
            yolo_player=yolo_player,
            cv_player=cv_player,
            combat=combat,
        )

    def _monster(
        dx: float,
        dy: float,
        *,
        track_id: int,
        attackable: bool = True,
        extrapolated: bool = False,
        is_guard: bool = False,
        gate_reason: str = "",
    ) -> dict:
        cx = 620.0 + dx
        cy = 380.0 - dy
        return {
            "track_id": track_id,
            "cls": 0,
            "name": "守卫" if is_guard else "僵尸",
            "score": 0.9,
            "bbox": (cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0),
            "cx": cx,
            "cy": cy,
            "dx": dx,
            "dy": dy,
            "attackable": attackable,
            "extrapolated": extrapolated,
            "gate_reason": gate_reason,
            "is_guard": is_guard,
            "guard_key": "guard_test" if is_guard else "",
            "guard_priority": 100 if is_guard else 0,
            "facing": "right",
        }

    frame = np.full((768, 1366, 3), (35, 45, 60), np.uint8)
    base_ranges = {
        "reach": {
            "skill": "群体治愈",
            "reach_x": 220.0,
            "behind_x": 180.0,
            "up": 120.0,
            "down": 95.0,
        },
        "chase": {
            "range_x": 260.0,
            "stationary_range_x": 420.0,
            "dy_min": -40.0,
            "dy_max": 70.0,
        },
        "cluster": {
            "enabled": True,
            "window_half_width": 180.0,
            "dy_min": -40.0,
            "dy_max": 80.0,
        },
        "edge_knockback_margin_px": 160.0,
    }

    # ---- VisionCanvas ----
    canvas = VisionCanvas()
    canvas.resize(1000, 600)
    try:
        canvas.set_view_mode("debug")
        canvas.show()
        app.processEvents()
        scale, ox, oy, _dw, _dh = canvas._geometry(1366, 768)  # noqa: SLF001
        sx = lambda value: ox + float(value) * scale
        sy = lambda value: oy + float(value) * scale
        anchor_y = sy(380.0)

        # 1) 追击框 dy 符号：dy_min=20, dy_max=80（两只都在脚底上方）→ 橙色框应在锚点上方。
        sign_ranges = dict(base_ranges)
        sign_ranges["chase"] = {
            "range_x": 240.0,
            "stationary_range_x": 420.0,
            "dy_min": 20.0,
            "dy_max": 80.0,
        }
        sign_snap = _vision_snapshot(
            {
                "reason": "chase",
                "skill": "",
                "target_track_id": None,
                "aoe_stand_x": None,
                "edge_guard_active": False,
                "intent_kind": "chase",
                "ranges": sign_ranges,
            },
            [],
        )
        canvas.set_state(sign_snap, frame, "")
        app.processEvents()
        img = canvas.grab().toImage()
        orange_pts = []
        for px in range(0, img.width(), 2):
            for py in range(0, img.height(), 2):
                color = img.pixelColor(px, py)
                if _near(color, INTENT_CHASE, 26):
                    orange_pts.append((px, py))
        if not orange_pts:
            raise AssertionError("debug 模式追击框应绘制橙色点线")
        if max(py for _px, py in orange_pts) >= anchor_y:
            raise AssertionError(
                f"追击框 dy 符号颠倒（应在脚底上方）: max_y={max(py for _px, py in orange_pts)} >= anchor={anchor_y}"
            )

        # 2) 主场景：目标(cast)+外推怪+守卫+aoe站位+贴边拒战。
        cast_combat = {
            "reason": "cast:群体治愈",
            "skill": "群体治愈",
            "target_track_id": 7,
            "aoe_stand_x": 812.0,
            "edge_guard_active": True,
            "intent_kind": "aoe_reposition",
            "ranges": base_ranges,
        }
        monsters = [
            _monster(120.0, 40.0, track_id=7),
            _monster(-40.0, -10.0, track_id=8, attackable=False, extrapolated=True, gate_reason="extrapolated"),
            _monster(-160.0, 60.0, track_id=9, is_guard=True),
        ]
        snap = _vision_snapshot(cast_combat, monsters)
        canvas.set_state(snap, frame, "")
        app.processEvents()
        img_on = canvas.grab().toImage()
        # 锁定目标(7)屏幕位置
        tx, ty = sx(740.0), sy(340.0)
        stand_sx = sx(812.0)
        # aoe_reposition 连线是青色 INTENT_STAND；验证目标附近有青色 + 站位旗标在 stand_sx 列。
        lock_cyan = _count_near(img_on, tx - 28, ty - 28, tx + 28, ty + 28, INTENT_STAND, tol=40)
        if lock_cyan <= 0:
            raise AssertionError("aoe_reposition 意图连线应为青色（INTENT_STAND）")
        stand_cyan = _count_near(
            img_on, stand_sx - 8, anchor_y - 150.0 * scale, stand_sx + 8, anchor_y + 10, INTENT_STAND, tol=40
        )
        if stand_cyan <= 0:
            raise AssertionError("aoe_stand_x 位置应绘制站位竖向虚线与旗标")
        # 聚怪扫描窗：debug + cluster.enabled → 淡紫框。
        purple = _count_near(img_on, 0, 0, img_on.width(), img_on.height(), INTENT_CLUSTER, tol=42, step=2)
        if purple <= 0:
            raise AssertionError("debug 模式且 cluster.enabled 时应绘制聚怪扫描窗（淡紫点划线）")
        # 贴边拒战：锚点附近应有红色警示标签/像素。
        edge_red = _count_near(img_on, sx(620.0) - 10, sy(380.0) - 70, sx(620.0) + 130, sy(380.0), DANGER, tol=16)
        if edge_red <= 0:
            raise AssertionError("edge_guard_active=True 时脚底附近应出现红色「贴边拒战」警示")

        # 出招意图：橙色实线锁定连线/准星。
        cast_snap = _vision_snapshot(
            dict(cast_combat, intent_kind="cast", edge_guard_active=False), monsters
        )
        canvas.set_state(cast_snap, frame, "")
        app.processEvents()
        img_cast = canvas.grab().toImage()
        cast_orange = _count_near(img_cast, tx - 28, ty - 28, tx + 28, ty + 28, INTENT_CHASE, tol=34)
        if cast_orange <= 0:
            raise AssertionError("出招意图应在锁定目标附近绘制橙色实线连线/准星")
        canvas.set_state(snap, frame, "")
        app.processEvents()
        canvas.grab()

        # 关闭战斗意图：连线/旗标/贴边警示消失，但范围层仍可独立。
        canvas.set_layer("intent", False)
        app.processEvents()
        canvas.grab()
        img_no_intent = canvas.grab().toImage()
        if (
            _count_near(img_no_intent, tx - 28, ty - 28, tx + 28, ty + 28, INTENT_STAND, tol=40) > 0
            or _count_near(img_no_intent, stand_sx - 8, anchor_y - 150.0 * scale, stand_sx + 8, anchor_y + 10, INTENT_STAND, tol=40) > 0
            or _count_near(img_no_intent, sx(620.0) - 10, sy(380.0) - 70, sx(620.0) + 130, sy(380.0), DANGER, tol=16) > 0
        ):
            raise AssertionError("关闭「战斗意图」图层后连线/旗标/贴边警示应消失")
        canvas.set_layer("intent", True)
        canvas.set_layer("intent_ranges", False)
        app.processEvents()
        canvas.set_state(sign_snap, frame, "")
        app.processEvents()
        img_no_ranges = canvas.grab().toImage()
        if _count_near(img_no_ranges, 0, 0, img_no_ranges.width(), img_no_ranges.height(), INTENT_CHASE, tol=26, step=2) > 0:
            raise AssertionError("关闭「追击/聚怪框」图层后追击框应消失")
    finally:
        canvas.close()
        app.processEvents()

    # ---- TopologyCanvas ----
    topo_map_id = 100000203  # schema v3 编译产物齐全的地图
    topology = PlatformMap.load(topo_map_id, _ROOT / "data" / "maps")
    compiled = load_compiled(_ROOT / "data" / "compiled" / f"{topo_map_id}.json")
    plat = max(
        (p for p in compiled.platforms if getattr(p, "role", "main") == "main"),
        key=lambda p: p.width,
    )
    base = _snapshot(plat)
    wx0, wy0 = float(base.world.wx), float(base.world.wy)
    topo_monsters = [
        {
            "track_id": 5, "name": "僵尸", "dx": 140.0, "dy": 40.0, "cx": 900.0, "cy": 400.0,
            "attackable": True, "extrapolated": False, "gate_reason": "", "is_guard": False,
        },
        {
            "track_id": 9, "name": "守卫", "dx": -160.0, "dy": 20.0, "cx": 400.0, "cy": 420.0,
            "attackable": True, "extrapolated": False, "gate_reason": "", "is_guard": True,
        },
        {
            "track_id": 11, "name": "占位", "dx": 0.0, "dy": 0.0, "cx": 600.0, "cy": 440.0,
            "attackable": False, "extrapolated": False, "gate_reason": "no_player_anchor", "is_guard": False,
        },
    ]
    topo_combat = {
        "reason": "cast:群体治愈",
        "skill": "群体治愈",
        "target_track_id": 5,
        "aoe_stand_x": None,
        "cluster_world_x": wx0 + 80.0,
        "edge_guard_active": True,
        "intent_kind": "cast",
        "ranges": base_ranges,
    }
    topo_world = replace(base.world, monsters=list(topo_monsters))
    topo_snap = replace(base, map_id=topo_map_id, world=topo_world, combat=topo_combat)
    topo = TopologyCanvas()
    topo.resize(1000, 680)
    try:
        topo.show()
        app.processEvents()
        topo.set_state(topo_snap, topology, compiled)
        app.processEvents()
        img_on = topo.grab().toImage()
        t_sx, t_sy, t_scale = topo._transform(topo.width(), topo.height())  # noqa: SLF001
        actions = [action for _r, action in topo._view_btn_rects]  # noqa: SLF001
        if "combat_intent" not in actions:
            raise AssertionError(f"拓扑右下角应有「战斗」悬浮胶囊: {actions}")
        pip_rect = topo._minimap_pip_rect  # noqa: SLF001
        legend = topo._legend_box  # noqa: SLF001
        btn = next(r for r, a in topo._view_btn_rects if a == "combat_intent")  # noqa: SLF001
        if pip_rect is not None and btn.intersects(pip_rect):
            raise AssertionError("战斗胶囊不应遮挡小地图浮窗")
        if legend is not None and btn.intersects(legend):
            raise AssertionError("战斗胶囊不应遮挡图例")
        # 守卫散点（紫红菱形）与目标锁定（橙色连线/圆环）。
        gx, gy = t_sx(wx0 - 160.0), t_sy(wy0 - 20.0)
        guard_on = _count_near(img_on, gx - 8, gy - 8, gx + 8, gy + 8, GUARD, tol=45)
        if guard_on <= 0:
            raise AssertionError("拓扑画布守卫散点应绘制紫红菱形")
        tx0, ty0 = t_sx(wx0 + 140.0), t_sy(wy0 - 40.0)
        lock_on = _count_near(img_on, tx0 - 16, ty0 - 16, tx0 + 16, ty0 + 16, INTENT_CHASE, tol=34)
        if lock_on <= 0:
            raise AssertionError("拓扑锁定目标应有橙色圆环/连线")
        # 当前平台贴边禁战红带（左端安全边距内）。
        p_lo, p_hi = float(plat.x_min), float(plat.x_max)
        margin = min(160.0, (p_hi - p_lo) * 0.5)
        band_x = p_lo + margin * 0.5
        band_sx = t_sx(band_x)
        # 采样点落在平台线/当前平台光晕下方、红带填充内部（避免采样到平台线本身）。
        band_sy = t_sy(float(plat.surface_y_at(band_x))) + 7.0
        px_on = img_on.pixelColor(int(band_sx), int(band_sy))
        # 聚怪站位旗标（cluster_world_x，紫色三角旗/竖虚线）。
        flag_wx = wx0 + 80.0
        flag_x = t_sx(flag_wx)
        flag_base_y = t_sy(float(plat.surface_y_at(min(max(flag_wx, p_lo), p_hi))))
        flag_on = _count_near(img_on, flag_x - 14, flag_base_y - 56, flag_x + 16, flag_base_y, INTENT_CLUSTER, tol=45)
        if flag_on <= 0:
            raise AssertionError("拓扑画布应绘制聚怪站位紫色旗标")
        # 关闭叠加层：以上元素消失，PiP/图例/按钮仍正常。
        topo.set_combat_intent_visible(False)
        app.processEvents()
        img_off = topo.grab().toImage()
        # 底图边/路线可能使用相近橙色，按「叠加后像素数增加」比较，避免与地图元素混淆。
        guard_off = _count_near(img_off, gx - 8, gy - 8, gx + 8, gy + 8, GUARD, tol=45)
        lock_off = _count_near(img_off, tx0 - 16, ty0 - 16, tx0 + 16, ty0 + 16, INTENT_CHASE, tol=34)
        flag_off = _count_near(img_off, flag_x - 14, flag_base_y - 56, flag_x + 16, flag_base_y, INTENT_CLUSTER, tol=45)
        if guard_off >= guard_on:
            raise AssertionError(f"关闭战斗意图后守卫散点应消失: off={guard_off} on={guard_on}")
        if lock_off >= lock_on:
            raise AssertionError(f"关闭战斗意图后锁定连线应消失: off={lock_off} on={lock_on}")
        if flag_off >= flag_on:
            raise AssertionError(f"关闭战斗意图后聚怪旗标应消失: off={flag_off} on={flag_on}")
        px_off = img_off.pixelColor(int(band_sx), int(band_sy))
        if px_on.red() <= px_off.red() + 8:
            raise AssertionError(
                f"贴边禁战红带应给平台边缘像素加红: on={px_on.name()} off={px_off.name()}"
            )
        if topo._minimap_pip_rect is None or topo._legend_box is None:  # noqa: SLF001
            raise AssertionError("关闭叠加层后小地图浮窗/图例仍应正常存在")
        topo.show()
        app.processEvents()
        topo.grab()
        topo.set_combat_intent_visible(True)
        if not topo.show_combat_intent:
            raise AssertionError("set_combat_intent_visible(True) 应恢复叠加层")
    finally:
        topo.close()
        app.processEvents()

    # ---- 偏好持久化（拓扑开关 + 视觉图层）----
    with tempfile.TemporaryDirectory() as folder:
        window = HudWindow(
            lambda: topo_snap,
            lambda mid: topology if mid == topo_map_id else None,
            refresh_hz=12.0,
            compiled_provider=lambda mid: compiled if mid == topo_map_id else None,
            config_dir=folder,
        )
        try:
            window._timer.stop()  # noqa: SLF001
            window._preview_timer.stop()  # noqa: SLF001
            window.resize(1280, 720)
            window.show()
            app.processEvents()
            window.refresh_once()
            app.processEvents()
            c = window.canvas
            c.grab()
            app.processEvents()
            btn = next(r for r, a in c._view_btn_rects if a == "combat_intent")  # noqa: SLF001
            c.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonPress,
                    btn.center(),
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoModifier,
                )
            )
            c.mouseReleaseEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonRelease,
                    btn.center(),
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoModifier,
                )
            )
            app.processEvents()
            if c.show_combat_intent:
                raise AssertionError("点击战斗胶囊应关闭叠加层")
            prefs_file = Path(folder) / "ui_preferences.json"
            prefs = json.loads(prefs_file.read_text(encoding="utf-8"))
            if prefs.get("topology", {}).get("show_combat_intent") is not False:
                raise AssertionError(f"拓扑战斗意图开关应持久化: {prefs}")
            if "intent" not in window.vision_layer_checks or "intent_ranges" not in window.vision_layer_checks:
                raise AssertionError("视觉工具条应有 战斗意图 / 追击聚怪框 两个开关")
            window.vision_layer_checks["intent_ranges"].setChecked(True)
            app.processEvents()
            prefs = json.loads(prefs_file.read_text(encoding="utf-8"))
            if prefs.get("vision", {}).get("layers", {}).get("intent_ranges") is not True:
                raise AssertionError(f"视觉意图范围层开关应持久化: {prefs}")
            window2 = HudWindow(
                lambda: topo_snap,
                lambda mid: topology if mid == topo_map_id else None,
                refresh_hz=12.0,
                config_dir=folder,
            )
            try:
                if window2.canvas.show_combat_intent:
                    raise AssertionError("新窗口应读取 show_combat_intent=false")
                if window2.vision_canvas.layers.get("intent_ranges") is not True:
                    raise AssertionError("新窗口应读取 intent_ranges=true")
            finally:
                window2.close()
                app.processEvents()
        finally:
            window.close()
            app.processEvents()
    return (
        "视觉/拓扑意图叠加：范围框 dy 符号正确、锁定准星/连线、站位旗标、贴边禁战红带、"
        "图层开关与偏好持久化均正常"
    )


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
    ("minimap_pip", minimap_pip_and_geofence),
    ("combat_intent", combat_intent_overlay),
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
