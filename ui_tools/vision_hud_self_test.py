"""T4.6 视觉监控页自检：快照构建 / 掌权透传 / 黑帧保持 / 三态框，全部离屏无实机。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.vision_hud_self_test
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import json
import tempfile

from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from contracts import ObservationPacket, RoutePlan, UIStateSnapshot, VisionView, WorldState
from engine import PerceptionEngine
from perception.capture_source import CaptureSource
from planner.map_compiler import load_compiled
from planner.path_planner import edge_key
from ui_tools.hud import HudWindow, TopologyCanvas, VisionCanvas, _is_blank
from world.platform import PlatformMap

_ROOT = Path(__file__).resolve().parent.parent


class _FakeSource(CaptureSource):
    def __init__(self) -> None:
        self._closed = False

    def get_frame(self):
        return None

    def close(self) -> None:
        self._closed = True


def _engine(*, state_provider=None) -> PerceptionEngine:
    return PerceptionEngine(
        source=_FakeSource(),
        enable_vision=False,
        enable_cv=False,
        enable_fusion=False,
        enable_mot=False,
        state_provider=state_provider,
    )


def _packet(ts: float = 10.0) -> ObservationPacket:
    packet = ObservationPacket(ts=ts, raw_wx=1000.0, raw_wy=500.0)
    packet.vision = VisionView(frame_id=2, batch_ts=ts - 0.02, usable_for_attack=True)
    packet.monsters = [
        {
            "track_id": 3,
            "cls": 0,
            "name": "蜗牛",
            "score": 0.9,
            "bbox": (100.0, 200.0, 140.0, 260.0),
            "cx": 120.0,
            "cy": 230.0,
            "obs_ts": ts - 0.02,
            "frame_id": 1,
            "bridged": False,
            "state": "live",
        }
    ]
    packet.yolo_player = {
        "cls": 8,
        "facing": "right",
        "feet": (620.0, 380.0),
        "bbox": (600.0, 300.0, 640.0, 380.0),
        "score": 0.9,
        "obs_ts": ts - 0.02,
        "frame_id": 1,
        "bridged": False,
        "state": "live",
    }
    return packet


# ---------------------------------------------------------------------------
# 快照构建
# ---------------------------------------------------------------------------


def snapshot_carries_combat() -> str:
    """state_provider 第三项必须透传到 UIStateSnapshot.combat。"""
    engine = _engine(
        state_provider=lambda: (
            "Combat",
            "COMBAT",
            {
                "combat": {
                    "owner": "Combat",
                    "reason": "cast:aoe_burst",
                    "skill": "aoe_burst",
                    "cast_locked": True,
                    "cooldowns": {"aoe_burst": 3.4},
                    "handovers": 2,
                },
                "runtime": {
                    "paused": False,
                    "last_error": "",
                    "last_alarm": "",
                },
            },
        )
    )
    engine._last_packet = _packet()  # noqa: SLF001
    engine._world = WorldState(1000.0, 500.0, 0.0, 0.0, 1000.0, 1, None)  # noqa: SLF001
    snapshot = engine._build_snapshot()  # noqa: SLF001
    if snapshot.control_owner != "Combat" or snapshot.nav_state != "COMBAT":
        raise AssertionError(f"掌权层未透传: {snapshot.control_owner}/{snapshot.nav_state}")
    combat = snapshot.combat or {}
    if combat.get("skill") != "aoe_burst" or combat.get("cast_locked") is not True:
        raise AssertionError(f"Combat 状态未透传: {combat}")
    if combat.get("cooldowns", {}).get("aoe_burst") != 3.4:
        raise AssertionError(f"冷却未透传: {combat}")
    if (snapshot.runtime or {}).get("paused") is not False:
        raise AssertionError(f"运行时诊断未透传: {snapshot.runtime}")
    return "control_owner/nav_state/combat/runtime 全部透传"


def snapshot_provider_compat() -> str:
    """旧的二元组 state_provider 不得报错（向后兼容）。"""
    engine = _engine(state_provider=lambda: ("Patrol", "EXEC"))
    engine._last_packet = _packet()  # noqa: SLF001
    engine._world = WorldState(1000.0, 500.0, 0.0, 0.0, 1000.0, 1, None)  # noqa: SLF001
    snapshot = engine._build_snapshot()  # noqa: SLF001
    if snapshot.control_owner != "Patrol" or snapshot.combat is not None:
        raise AssertionError(f"二元组 provider 兼容失败: {snapshot.control_owner}/{snapshot.combat}")
    return "二元组 provider 兼容，combat=None"


def snapshot_freezes_vision() -> str:
    """快照里的 vision / 玩家框必须是拷贝，不能与 packet 共享可变对象。"""
    engine = _engine()
    packet = _packet()
    engine._last_packet = packet  # noqa: SLF001
    engine._world = WorldState(1000.0, 500.0, 0.0, 0.0, 1000.0, 1, None)  # noqa: SLF001
    snapshot = engine._build_snapshot()  # noqa: SLF001
    if snapshot.vision is not packet.vision:
        raise AssertionError("视觉段应原样引用不可变 VisionView")
    if snapshot.yolo_player is packet.yolo_player:
        raise AssertionError("玩家框必须是拷贝，避免 UI 与引擎共享可变字典")
    return "VisionView 引用（不可变）/ 玩家框拷贝"


# ---------------------------------------------------------------------------
# 黑帧保持
# ---------------------------------------------------------------------------


def blank_detection() -> str:
    black = np.zeros((768, 1366, 3), np.uint8)
    normal = np.full((768, 1366, 3), (40, 60, 80), np.uint8)
    if not _is_blank(black):
        raise AssertionError("全黑帧必须判为断流")
    if _is_blank(normal):
        raise AssertionError("正常画面不得判为断流")
    if not _is_blank(None):
        raise AssertionError("None 帧必须判为断流")
    # 深色但非全黑的游戏画面（mean≈12）不应误判
    dim = np.full((768, 1366, 3), 12, np.uint8)
    if _is_blank(dim):
        raise AssertionError("深色游戏画面不得误判断流")
    return "全黑/None 判断流，深色正常画面不误判"


def blank_holds_last_frame() -> str:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    canvas = VisionCanvas()
    base = replace(
        UIStateSnapshot(
            ts=10.0,
            control_owner="Combat",
            pressed_keys=(),
            world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, 1, None),
            route=None,
            nav_state="COMBAT",
            perf={},
            alerts=(),
            map_id=1,
            frame_size=(1366, 768),
        ),
    )
    good = np.full((768, 1366, 3), (40, 60, 80), np.uint8)
    canvas.set_state(base, good, "")
    first = canvas._image  # noqa: SLF001
    if first is None:
        raise AssertionError("正常帧应生成底图")
    # 紧接着来一帧全黑：应沿用上一张有效画面
    canvas.set_state(base, np.zeros((768, 1366, 3), np.uint8), "")
    held = canvas._image  # noqa: SLF001
    if held is None or held is not first:
        raise AssertionError("黑帧应沿用上一张有效画面（避免闪黑）")
    if canvas.stall_count != 1:
        raise AssertionError(f"断流计数未累加: {canvas.stall_count}")
    if canvas._blank_since is None:  # noqa: SLF001
        raise AssertionError("断流起点未记录（状态行无法告警）")
    # 超过保持窗口后应如实显示黑屏
    canvas._last_good_at = time.perf_counter() - 10.0  # noqa: SLF001
    canvas.set_state(base, np.zeros((768, 1366, 3), np.uint8), "")
    if canvas._image is first:  # noqa: SLF001
        raise AssertionError("超过保持窗口后必须显示真实黑帧")
    canvas.deleteLater()
    app.processEvents()
    return "黑帧沿用上一张有效画面，超 3s 后如实显示并告警"


def canvas_paints_three_states() -> str:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    canvas = VisionCanvas()
    canvas.resize(900, 520)

    def _fused(track_id: int, x: float, *, attackable: bool, extrapolated: bool, misses: int, reason: str) -> dict:
        return {
            "track_id": track_id,
            "cls": 0,
            "name": "mob",
            "score": 0.9,
            "bbox": (x, 200.0, x + 40.0, 260.0),
            "cx": x + 20.0,
            "cy": 230.0,
            "dx": 40.0,
            "dy": 10.0,
            "side": "front",
            "height": "level",
            "distance": 41.0,
            "obs_ts": 9.98,
            "frame_id": 1,
            "obs_age": 0.02,
            "misses": misses,
            "is_fresh": attackable,
            "extrapolated": extrapolated,
            "bridged": False,
            "attackable": attackable,
            "gate_reason": reason,
            "player_source": "yolo",
            "facing": "right",
        }

    snapshot = UIStateSnapshot(
        ts=10.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1,
            None,
            monsters=[
                _fused(1, 100.0, attackable=True, extrapolated=False, misses=0, reason=""),
                _fused(2, 240.0, attackable=False, extrapolated=True, misses=2, reason="extrapolated"),
                _fused(3, 380.0, attackable=False, extrapolated=False, misses=21, reason="misses_exceeded"),
            ],
        ),
        route=None,
        nav_state="IDLE",
        perf={"yolo_ms": 13.7, "cv_ms": 0.0, "obs_lag": 0.02},
        alerts=(),
        map_id=1,
        vision=VisionView(frame_id=2, batch_ts=9.98, usable_for_attack=True),
        frame_size=(1366, 768),
        combat={"reason": "chase", "skill": "", "cast_locked": False, "cooldowns": {}, "handovers": 1},
    )
    try:
        # 默认简洁模式：可攻击怪物绿框可见，不可攻击怪淡虚线；调试模式才全量原色绘制。
        canvas.set_state(snapshot, np.full((768, 1366, 3), (40, 60, 80), np.uint8), "")
        canvas.show()
        app.processEvents()
        compact_img = canvas.grab().toImage()
        if compact_img.isNull():
            raise AssertionError("画布离屏渲染失败")
        compact_colors = {
            compact_img.pixelColor(px, py).name()
            for px in range(0, compact_img.width(), 2)
            for py in range(0, compact_img.height(), 2)
        }
        if "#3fbf7f" not in compact_colors:
            raise AssertionError("简洁模式应绘制可攻击怪绿框")
        canvas.set_view_mode("debug")
        app.processEvents()
        image = canvas.grab()
        if image.isNull():
            raise AssertionError("画布离屏渲染失败")
        qimage = image.toImage()
        colors = set()
        for px in range(0, qimage.width(), 2):
            for py in range(0, qimage.height(), 2):
                colors.add(qimage.pixelColor(px, py).name())
        for expected, label in (
            ("#3fbf7f", "可攻击框"),
            ("#8a97a6", "外推框"),
            ("#c05a5a", "禁攻框"),
            ("#3fbf7f", "Patrol 掌权色"),
        ):
            if expected not in colors:
                raise AssertionError(f"缺少 {label} 颜色 {expected}")
    finally:
        canvas.close()
        app.processEvents()
    return "简洁/调试模式下三态怪框 + 掌权色绘制正确"


def overlay_hold_no_flicker() -> str:
    """玩家框（YOLO 人物 / CV 人物框 / 脚底 / 名牌 / 特征）在快照缺失时应沿用最近有效框。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    canvas = VisionCanvas()
    canvas.resize(900, 520)
    frame = np.full((768, 1366, 3), (40, 60, 80), np.uint8)

    def _snapshot(*, map_id: int = 1, yolo: bool = True, cv: bool = True) -> UIStateSnapshot:
        return UIStateSnapshot(
            ts=10.0,
            control_owner="Patrol",
            pressed_keys=(),
            world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, 1, None),
            route=None,
            nav_state="IDLE",
            perf={},
            alerts=(),
            map_id=map_id,
            frame_size=(1366, 768),
            yolo_player=(
                {"bbox": (600.0, 300.0, 640.0, 380.0), "feet": (620.0, 380.0), "facing": "right"}
                if yolo
                else None
            ),
            cv_player=(
                {
                    "bbox": (80, 120, 40, 80),
                    "feet": (100.0, 200.0),
                    "facing": "left",
                    "feature_bbox": (90, 130, 20, 20),
                    "nametag_bbox": (74, 200, 52, 21),
                }
                if cv
                else None
            ),
        )

    def _colors() -> set[str]:
        image = canvas.grab().toImage()
        colors: set[str] = set()
        for px in range(0, image.width(), 2):
            for py in range(0, image.height(), 2):
                colors.add(image.pixelColor(px, py).name())
        return colors

    expected = ("#ffd23f", "#4dd0e1", "#ff4d4f", "#ff70ff", "#ff9f43")
    try:
        canvas.set_view_mode("debug")
        canvas.set_state(_snapshot(), frame, "")
        canvas.show()
        app.processEvents()
        live = _colors()
        if any(color not in live for color in expected):
            raise AssertionError("调试模式实帧应绘出 YOLO/CV 玩家框、脚底、特征与名牌")
        # 后续快照没有玩家检测（异步间隙/漏检）：所有玩家框应继续显示，不闪烁
        canvas.set_state(_snapshot(yolo=False, cv=False), frame, "")
        app.processEvents()
        held = _colors()
        missing = [color for color in expected if color not in held]
        if missing:
            raise AssertionError(f"短暂缺失未沿用最近有效框，缺少：{missing}")
        # 换图后旧坐标失效：缓存必须清空
        canvas.set_state(_snapshot(map_id=2, yolo=False, cv=False), frame, "")
        app.processEvents()
        changed = _colors()
        if any(color in changed for color in expected):
            raise AssertionError("换图后不得残留上一张图的玩家框")
        # 超时（超过 _OVERLAY_HOLD_SEC）才隐藏
        canvas.set_state(_snapshot(map_id=2, yolo=False, cv=False), frame, "")
        canvas._held_yolo_at -= 10.0  # noqa: SLF001
        canvas._held_cv_at -= 10.0  # noqa: SLF001
        app.processEvents()
        expired = _colors()
        if "#ffd23f" in expired or "#4dd0e1" in expired:
            raise AssertionError("超过保持窗口后玩家框应隐藏")
    finally:
        canvas.close()
        app.processEvents()
    return "玩家框缺失时沿用最近有效框（YOLO/CV/脚底/名牌/特征），换图或超时后清除"


def overlay_hold_yolo_follows_cv() -> str:
    """YOLO 批次缺失时，保持中的 YOLO 框应跟随逐帧更新的 CV 脚底平移，而不是停在原地。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    canvas = VisionCanvas()
    canvas.resize(900, 520)
    frame = np.full((768, 1366, 3), (40, 60, 80), np.uint8)

    def _snapshot(*, yolo=None, cv=None, ts=10.0) -> UIStateSnapshot:
        return UIStateSnapshot(
            ts=ts,
            control_owner="Patrol",
            pressed_keys=(),
            world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, 1, None),
            route=None,
            nav_state="IDLE",
            perf={},
            alerts=(),
            map_id=1,
            frame_size=(1366, 768),
            yolo_player=yolo,
            cv_player=cv,
        )

    yolo = {"bbox": (600.0, 300.0, 640.0, 380.0), "feet": (620.0, 380.0), "facing": "right"}
    cv1 = {"bbox": (80, 120, 40, 80), "feet": (100.0, 200.0), "facing": "left"}
    cv2 = {"bbox": (120, 140, 40, 80), "feet": (140.0, 220.0), "facing": "left"}
    try:
        canvas.set_state(_snapshot(yolo=yolo, cv=cv1), frame, "")
        canvas.set_state(_snapshot(yolo=None, cv=cv2), frame, "")
        effective_yolo, _ = canvas._display_players(canvas._snapshot, time.perf_counter())  # noqa: SLF001
        if effective_yolo is None:
            raise AssertionError("YOLO 保持框丢失")
        feet = tuple(float(v) for v in effective_yolo["feet"])
        # CV 脚底 +40,+20 → YOLO 保持框也必须同步 +40,+20（相对偏移不变）
        if abs(feet[0] - 660.0) > 0.01 or abs(feet[1] - 400.0) > 0.01:
            raise AssertionError(f"YOLO 保持框未跟随 CV 平移: feet={feet}")
        bbox = tuple(float(v) for v in effective_yolo["bbox"])
        if abs(bbox[0] - 640.0) > 0.01 or abs(bbox[1] - 320.0) > 0.01:
            raise AssertionError(f"YOLO 保持框 bbox 未跟随 CV 平移: bbox={bbox}")
    finally:
        canvas.close()
        app.processEvents()
    return "YOLO 批次缺失时保持框按 CV 脚底位移同步平移，不拖尾"


def manual_preview_input() -> str:
    """预览页人工接管：帧坐标映射、按键转发、滚轮/点击、Esc 退出。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    canvas = VisionCanvas()
    canvas.resize(900, 520)

    class _FakeManual:
        def __init__(self) -> None:
            self.abs_points: list[tuple[float, float]] = []
            self.keys: frozenset[str] = frozenset()
            self.downs: list[str] = []
            self.ups: list[str] = []
            self.wheels: list[int] = []

        def set_keys(self, keys) -> None:
            self.keys = frozenset(keys or ())

        def mouse_frame_abs(self, x, y) -> bool:
            self.abs_points.append((float(x), float(y)))
            return True

        def mouse_down(self, button) -> bool:
            self.downs.append(str(button))
            return True

        def mouse_up(self, button) -> bool:
            self.ups.append(str(button))
            return True

        def wheel(self, steps) -> bool:
            self.wheels.append(int(steps))
            return True

    fake = _FakeManual()
    snapshot = UIStateSnapshot(
        ts=10.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, 1, None),
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=1,
        frame_size=(1366, 768),
    )
    canvas.set_state(snapshot, np.full((768, 1366, 3), (40, 60, 80), np.uint8), "")
    canvas.set_manual_controller(fake)
    canvas.set_manual_active(True)
    if not canvas.hasMouseTracking():
        raise AssertionError("人工接管必须开启 mouseTracking，否则悬停移动不会转发")
    scale, ox, oy, dw, dh = canvas._geometry(1366, 768)  # noqa: SLF001
    center = QtCore.QPointF(ox + dw / 2.0, oy + dh / 2.0)
    canvas.mouseMoveEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove,
            center,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )
    if not fake.abs_points:
        raise AssertionError("鼠标移动未转发")
    x, y = fake.abs_points[-1]
    if abs(x - 683.0) > 2.0 or abs(y - 384.0) > 2.0:
        raise AssertionError(f"帧坐标映射错误: {fake.abs_points[-1]}")
    # 真实事件路由（走窗口系统）：没按住鼠标时悬停移动也必须转发。
    canvas.show()
    app.processEvents()
    delivered_before = len(fake.abs_points)
    QtTest.QTest.mouseMove(canvas, center.toPoint())
    app.processEvents()
    if len(fake.abs_points) <= delivered_before:
        raise AssertionError("悬停移动未到达画布：mouseTracking 未生效")
    canvas.keyPressEvent(
        QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Right, QtCore.Qt.NoModifier)
    )
    if fake.keys != frozenset({"right"}):
        raise AssertionError(f"按键未转发: {fake.keys}")
    canvas.keyReleaseEvent(
        QtGui.QKeyEvent(QtCore.QEvent.KeyRelease, QtCore.Qt.Key_Right, QtCore.Qt.NoModifier)
    )
    if fake.keys:
        raise AssertionError(f"按键释放未转发: {fake.keys}")
    canvas.mousePressEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            center,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    canvas.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            center,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )
    if fake.downs != ["left"] or fake.ups != ["left"]:
        raise AssertionError(f"鼠标按下/抬起未转发: {fake.downs} {fake.ups}")
    # 双击：Qt 的第二下是 DblClick（不含 Press），必须补一次按下，否则游戏只收到单击。
    canvas.mouseDoubleClickEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonDblClick,
            center,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    canvas.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            center,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )
    if fake.downs != ["left", "left"] or fake.ups != ["left", "left"]:
        raise AssertionError(f"双击未转成两次点击: {fake.downs} {fake.ups}")
    canvas.wheelEvent(
        QtGui.QWheelEvent(
            center,
            canvas.mapToGlobal(center.toPoint()),
            QtCore.QPoint(0, 0),
            QtCore.QPoint(0, 120),
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
            QtCore.Qt.NoScrollPhase,
            False,
        )
    )
    if fake.wheels != [1]:
        raise AssertionError(f"滚轮未转发: {fake.wheels}")
    exited: list[bool] = []
    canvas.on_manual_exit = lambda: exited.append(True)
    canvas.keyPressEvent(
        QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
    )
    if not exited:
        raise AssertionError("Esc 未触发退出回调")
    canvas.set_manual_active(False)
    canvas.close()
    app.processEvents()
    return "帧坐标/按键/鼠标/滚轮转发，Esc 退出"


def vision_compact_and_toolbar() -> str:
    """视觉预览简洁/调试预设、图层开关与本地偏好持久化。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    frame = np.full((768, 1366, 3), (40, 60, 80), np.uint8)
    snapshot = UIStateSnapshot(
        ts=10.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, 1, None),
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=1,
        frame_size=(1366, 768),
        vision=VisionView(frame_id=2, batch_ts=9.98, usable_for_attack=True),
        combat={
            "reason": "chase",
            "skill": "",
            "cast_locked": False,
            "cooldowns": {},
            "reach": {
                "skill": "群体治愈",
                "reach_x": 200.0,
                "behind_x": 200.0,
                "up": 115.0,
                "down": 112.0,
            },
        },
        yolo_player={"bbox": (600.0, 300.0, 640.0, 380.0), "feet": (620.0, 380.0), "facing": "right"},
        cv_player={
            "feet": (620.0, 380.0),
            "bbox": (600, 300, 40, 80),
            "feature_bbox": (606, 312, 24, 20),
            "nametag_bbox": (598.0, 382.0, 52.0, 21.0),
            "facing": "right",
            "source": "nametag_text",
            "fresh": True,
            "matched": True,
        },
    )
    with tempfile.TemporaryDirectory() as name:
        window = HudWindow(
            lambda: snapshot,
            lambda map_id: None,
            refresh_hz=12.0,
            frame_provider=lambda max_width=960: frame,
            config_dir=name,
        )
        try:
            canvas = window.vision_canvas
            if canvas.view_mode != "compact":
                raise AssertionError("默认应为简洁模式")
            if any(canvas.layers[k] for k in ("yolo", "cv", "minimap")):
                raise AssertionError(f"简洁模式默认应关闭诊断层: {canvas.layers}")
            if not canvas.layers.get("intent") or canvas.layers.get("intent_ranges"):
                raise AssertionError(
                    f"简洁模式默认应开战斗意图、关追击/聚怪框: {canvas.layers}"
                )
            if "status" in canvas.layers or "status" in window.vision_layer_checks:
                raise AssertionError("状态图层应已移至全局顶栏，不再留在视觉画布/工具条")
            window.show()
            app.processEvents()
            if window.vision_toolbar_frame.isVisible():
                raise AssertionError("未切到视觉融合预览页时预览工具条应隐藏")
            window.tabs.setCurrentIndex(1)
            app.processEvents()
            if not window.vision_toolbar_frame.isVisible():
                raise AssertionError("切到视觉融合预览页后预览工具条应显示")
            window.refresh_once()
            run_text = window.run_label.text()
            if "打怪 chase" not in run_text or "批次龄" not in run_text:
                raise AssertionError(f"全局顶栏运行状态缺少打怪/批次龄: {run_text}")
            hint_text = window.vision_hint_label.text()
            if "1366x768" not in hint_text or "滚轮缩放" not in hint_text:
                raise AssertionError(f"视觉页底栏右侧提示缺失: {hint_text}")
            image = window.grab().toImage()
            if image.isNull():
                raise AssertionError("简洁模式离屏渲染失败")
            colors = {
                image.pixelColor(px, py).name()
                for px in range(0, image.width(), 3)
                for py in range(0, image.height(), 3)
            }
            # 简洁模式不应绘制 CV 诊断层颜色（角色青框/特征品红）。
            for hidden_color in ("#ff70ff", "#4dd0e1"):
                if hidden_color in colors:
                    raise AssertionError(f"简洁模式不应绘制诊断色 {hidden_color}")
            # 切到调试模式：全部图层开启，工具条复选框同步，偏好落盘。
            idx = window.vision_mode_combo.findData("debug")
            window.vision_mode_combo.setCurrentIndex(idx)
            app.processEvents()
            if canvas.view_mode != "debug" or not all(canvas.layers.values()):
                raise AssertionError(f"调试模式应开启全部图层: {canvas.view_mode}/{canvas.layers}")
            if not window.vision_layer_checks["cv"].isChecked():
                raise AssertionError("工具条图层复选框未同步调试模式")
            window.vision_layer_checks["monsters"].setChecked(False)
            app.processEvents()
            if canvas.layers["monsters"] is not False:
                raise AssertionError("图层开关未生效")
            prefs = json.loads((Path(name) / "ui_preferences.json").read_text(encoding="utf-8"))
            if (
                prefs["vision"]["mode"] != "debug"
                or prefs["vision"]["layers"]["monsters"] is not False
            ):
                raise AssertionError(f"UI 偏好未正确落盘: {prefs['vision']}")
        finally:
            window.close()
            app.processEvents()
        # 新建窗口应恢复上次偏好
        window2 = HudWindow(
            lambda: snapshot,
            lambda map_id: None,
            refresh_hz=12.0,
            frame_provider=lambda max_width=960: frame,
            config_dir=name,
        )
        try:
            if window2.vision_canvas.view_mode != "debug":
                raise AssertionError("重启后未恢复视觉调试模式偏好")
            if window2.vision_canvas.layers["monsters"] is not False:
                raise AssertionError("重启后未恢复图层开关偏好")
        finally:
            window2.close()
            app.processEvents()
    return "简洁/调试模式切换、图层开关、诊断色隐藏与本地偏好恢复正确"


def topology_filters_and_hover() -> str:
    """拓扑预设/动作筛选、活动路线高亮、禁用/惩罚样式、悬停详情与隐藏边不可点。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    map_id = 100000203
    compiled = load_compiled(_ROOT / "data" / "compiled" / f"{map_id}.json")
    topology = PlatformMap.load(map_id, _ROOT / "data" / "maps")
    if not compiled.edges:
        raise AssertionError("测试编译产物没有边")
    first_edge = compiled.edges[0]
    step = first_edge.to_route_step()
    base_plat = topology.platforms[0]
    snapshot = UIStateSnapshot(
        ts=10.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(100.0, 200.0, 0.0, 0.0, 100.0, base_plat.plat_id, None),
        route=RoutePlan(steps=[step]),
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=map_id,
    )
    canvas = TopologyCanvas()
    canvas.resize(900, 560)
    try:
        canvas.set_state(snapshot, topology, compiled)
        canvas.show()
        app.processEvents()
        image = canvas.grab().toImage()
        if image.isNull():
            raise AssertionError("拓扑画布离屏渲染失败")
        if canvas.view_mode != "all":
            raise AssertionError(f"默认预设应为全图模式（保持原有画法）: {canvas.view_mode}")
        if len(canvas._mode_rects) != 2 or not canvas._legend_rects:  # noqa: SLF001
            raise AssertionError("交互预设应为 精简/全图 两项且图例已绘制")
        all_edges = list(compiled.edges)
        route_key = edge_key(first_edge)
        if not canvas._visible_edges(compiled) or not any(  # noqa: SLF001
            edge_key(e) == route_key for e in canvas._visible_edges(compiled)  # noqa: SLF001
        ):
            raise AssertionError("全图模式应包含活动路线与全部编译边")
        canvas.set_view_mode("simple")
        simple = canvas._visible_edges(compiled)  # noqa: SLF001
        if not simple or any(edge_key(e) != route_key for e in simple):
            raise AssertionError(f"精简模式只应保留当前路线: {[edge_key(e) for e in simple]}")
        canvas.set_view_mode("all")
        if len(canvas._visible_edges(compiled)) != len(all_edges):  # noqa: SLF001
            raise AssertionError("全图模式应显示全部动作边")
        # 点击右上图例隐藏 JUMP 类动作边（活动路线边仍保留）。
        target_action = first_edge.action
        canvas.set_action_visible(target_action, False)
        shown = canvas._visible_edges(compiled)  # noqa: SLF001
        if any(e.action == target_action and edge_key(e) != route_key for e in shown):
            raise AssertionError("图例关闭后对应动作边仍被绘制")
        canvas.set_action_visible(target_action, True)
        # 活动路线高亮色真实绘制
        colors = set()
        grab = canvas.grab().toImage()
        for px in range(0, grab.width(), 2):
            for py in range(0, grab.height(), 2):
                colors.add(grab.pixelColor(px, py).name())
        if "#ffd166" not in colors:
            raise AssertionError("活动路线高亮色 #ffd166 未绘制")
        # 悬停/禁用/惩罚详情
        canvas.penalty_provider = lambda: {route_key: 2}
        info = canvas.edge_info_text(first_edge)
        if "失败惩罚 x2" not in info or "动作" not in info or "代价" not in info:
            raise AssertionError(f"悬停详情缺少惩罚字段: {info}")
        canvas.edge_disabled_predicate = lambda edge: edge_key(edge) == route_key
        if "已人工禁用" not in canvas.edge_info_text(first_edge):
            raise AssertionError("悬停详情未标注人工禁用")
        canvas.edge_disabled_predicate = None
        canvas.penalty_provider = None
        # 悬停高亮：用边直线中点触发鼠标移动
        sx, sy, _ = canvas._transform(canvas.width(), canvas.height())
        geometry = canvas._edge_geometry(canvas._visible_edges(compiled), sx, sy)  # noqa: SLF001
        edge, x1, y1, x2, y2 = next(item for item in geometry if edge_key(item[0]) == route_key)
        mid = QtCore.QPointF((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        canvas.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                mid,
                QtCore.Qt.NoButton,
                QtCore.Qt.NoButton,
                QtCore.Qt.NoModifier,
            )
        )
        if canvas._hover_edge != route_key:  # noqa: SLF001
            raise AssertionError(f"悬停未命中活动路线边: {canvas._hover_edge}")
        # 全部动作关闭后，隐藏边不可被右键命中。
        canvas.set_view_mode("all")
        for action in list(canvas.action_visibility):
            canvas.set_action_visible(action, False)
        empty_snapshot = replace(snapshot, route=None)
        hidden = TopologyCanvas()
        hidden.resize(900, 560)
        try:
            hidden.set_state(empty_snapshot, topology, compiled)
            hidden.show()
            app.processEvents()
            hidden.grab()
            for action in list(hidden.action_visibility):
                hidden.set_action_visible(action, False)
            hidden.grab()
            h_sx, h_sy, _ = hidden._transform(hidden.width(), hidden.height())
            point = QtCore.QPointF(h_sx(first_edge.src_x), h_sy(first_edge.src_y))
            if hidden._edge_at(point) is not None:  # noqa: SLF001
                raise AssertionError("被筛选隐藏的边不应被命中/误点")
        finally:
            hidden.close()
            app.processEvents()
    finally:
        canvas.close()
        app.processEvents()
    return "拓扑预设/动作筛选、活动路线高亮、禁用/惩罚样式、悬停详情与隐藏边防误点均正确"


def topology_ladder_rope_style() -> str:
    """拓扑画布按 is_ladder 区分梯子（双轨+横档）与绳子（单线+端点横杠）。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    payload = {
        "map_id": 999,
        "footholds": [
            {"x1": 0.0, "y1": 300.0, "x2": 400.0, "y2": 300.0},
            {"x1": 0.0, "y1": 50.0, "x2": 400.0, "y2": 50.0},
        ],
        "ladders": [
            {"x": 100.0, "y1": 50.0, "y2": 300.0, "l": 1},
            {"x": 300.0, "y1": 50.0, "y2": 300.0, "l": 0},
        ],
    }
    topology = PlatformMap.from_map_payload(payload)
    ladders = [rope for rope in topology.ropes if rope.is_ladder]
    ropes = [rope for rope in topology.ropes if not rope.is_ladder]
    if len(ladders) != 1 or len(ropes) != 1:
        raise AssertionError(
            f"绳/梯类型标记错误: ladders={len(ladders)} ropes={len(ropes)}"
        )
    snapshot = UIStateSnapshot(
        ts=10.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(20.0, 300.0, 0.0, 0.0, 20.0, 0, None),
        route=None,
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=999,
    )
    canvas = TopologyCanvas()
    canvas.resize(640, 420)
    try:
        canvas.set_state(snapshot, topology, None)
        canvas.show()
        app.processEvents()
        image = canvas.grab().toImage()
        colors = {
            image.pixelColor(px, py).name()
            for px in range(0, image.width(), 1)
            for py in range(0, image.height(), 1)
        }
        if "#e0a458" not in colors:
            raise AssertionError("梯子未使用独立暖木色 #e0a458 绘制双轨")
        if "#3fbf7f" not in colors:
            raise AssertionError("绳子未使用绿色 #3fbf7f 绘制单线")
    finally:
        canvas.close()
        app.processEvents()
    return "拓扑画布已区分梯子（双轨横档/暖木色）与绳子（单线端点杠/绿色）"


def topology_overlay_controls() -> str:
    """拓扑画布：未锁定告警不遮挡预设/图例，悬浮胶囊可折叠图例与复位视图。"""
    from ui_tools.theme import EDGE_COLORS, GUARD

    if len({EDGE_COLORS["ROPE_GRAB"], EDGE_COLORS["ROPE_CHAIN"], EDGE_COLORS["TELEPORT"]}) != 3:
        raise AssertionError("绳抓/绳链/瞬移边色应互不相同")
    for key in ("ROPE_GRAB", "ROPE_CHAIN", "TELEPORT"):
        if EDGE_COLORS[key].lower() == GUARD.lower():
            raise AssertionError(f"{key} 不应与守卫紫品红撞色")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    map_id = 100000203
    compiled = load_compiled(_ROOT / "data" / "compiled" / f"{map_id}.json")
    topology = PlatformMap.load(map_id, _ROOT / "data" / "maps")
    step = compiled.edges[0].to_route_step()
    snapshot = UIStateSnapshot(
        ts=10.0,
        control_owner="Patrol",
        pressed_keys=(),
        world=WorldState(100.0, 200.0, 0.0, 0.0, 100.0, None, None),
        route=RoutePlan(steps=[step]),
        nav_state="IDLE",
        perf={},
        alerts=(),
        map_id=map_id,
    )
    canvas = TopologyCanvas()
    canvas.resize(900, 560)
    try:
        canvas.set_state(snapshot, topology, compiled)
        canvas.show()
        app.processEvents()
        canvas.grab()
        banner = canvas._missing_banner_rect  # noqa: SLF001
        legend = canvas._legend_box  # noqa: SLF001
        if banner is None or legend is None:
            raise AssertionError("未锁定平台告警横幅或图例未绘制")
        if banner.intersects(legend):
            raise AssertionError(f"告警横幅与图例重叠: {banner} vs {legend}")
        for rect, _mode in canvas._mode_rects:  # noqa: SLF001
            if banner.intersects(rect):
                raise AssertionError(f"告警横幅与精简/全图按钮重叠: {banner} vs {rect}")
        btn_actions = [action for _rect, action in canvas._view_btn_rects]  # noqa: SLF001
        if len(btn_actions) != 5 or set(btn_actions) != {
            "minimap",
            "combat_intent",
            "legend_toggle",
            "reset",
            "zoom",
        }:
            raise AssertionError(
                f"右下角应有 小地图/战斗/图例折叠/复位/缩放 5 个悬浮胶囊: {canvas._view_btn_rects}"
            )
        pip_rect = canvas._minimap_pip_rect  # noqa: SLF001
        if pip_rect is None:
            raise AssertionError("左上角实时小地图浮窗（占位态）应已绘制")
        if banner.intersects(pip_rect):
            raise AssertionError(f"告警横幅与小地图浮窗重叠: {banner} vs {pip_rect}")
        for rect, _mode in canvas._mode_rects:  # noqa: SLF001
            if rect.intersects(pip_rect):
                raise AssertionError(f"精简/全图按钮与小地图浮窗重叠: {rect} vs {pip_rect}")
        for rect, action in canvas._view_btn_rects:  # noqa: SLF001
            if banner.intersects(rect):
                raise AssertionError(f"告警横幅与悬浮胶囊 {action} 重叠")
            if legend.intersects(rect):
                raise AssertionError(f"图例与悬浮胶囊 {action} 重叠")
            if pip_rect.intersects(rect):
                raise AssertionError(f"小地图浮窗与悬浮胶囊 {action} 重叠")

        def click(point: QtCore.QPointF) -> None:
            canvas.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonPress,
                    point,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoModifier,
                )
            )
            canvas.mouseReleaseEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.MouseButtonRelease,
                    point,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoButton,
                    QtCore.Qt.NoModifier,
                )
            )
            app.processEvents()

        toggle_rect = next(rect for rect, action in canvas._view_btn_rects if action == "legend_toggle")  # noqa: SLF001
        click(toggle_rect.center())
        canvas.grab()
        if not canvas._legend_collapsed or canvas._legend_rects:  # noqa: SLF001
            raise AssertionError("点击图例胶囊后应折叠图例并清空可点击行")
        toggle_rect = next(rect for rect, action in canvas._view_btn_rects if action == "legend_toggle")  # noqa: SLF001
        click(toggle_rect.center())
        canvas.grab()
        if canvas._legend_collapsed or not canvas._legend_rects:  # noqa: SLF001
            raise AssertionError("再次点击图例胶囊应重新展开图例")
        canvas._zoom = 2.4  # noqa: SLF001
        canvas._pan_x = 12.0  # noqa: SLF001
        reset_rect = next(rect for rect, action in canvas._view_btn_rects if action == "reset")  # noqa: SLF001
        click(reset_rect.center())
        if abs(canvas._zoom - 1.0) > 1e-6 or abs(canvas._pan_x) > 1e-6:  # noqa: SLF001
            raise AssertionError(f"复位视图未恢复 zoom/pan: {canvas._zoom}, {canvas._pan_x}")
        # 右下角「小地图」胶囊一键显隐浮窗（并通知外层持久化偏好）。
        if not canvas.show_minimap_pip:
            raise AssertionError("默认应显示实时小地图浮窗")
        pip_btn = next(rect for rect, action in canvas._view_btn_rects if action == "minimap")  # noqa: SLF001
        click(pip_btn.center())
        canvas.grab()
        if canvas.show_minimap_pip or canvas._minimap_pip_rect is not None:  # noqa: SLF001
            raise AssertionError("点击「小地图」胶囊后应隐藏浮窗并清空命中矩形")
        pip_btn = next(rect for rect, action in canvas._view_btn_rects if action == "minimap")  # noqa: SLF001
        click(pip_btn.center())
        canvas.grab()
        if not canvas.show_minimap_pip or canvas._minimap_pip_rect is None:  # noqa: SLF001
            raise AssertionError("再次点击「小地图」胶囊应重新显示浮窗")
        # 右下角「战斗」胶囊切换战斗意图叠加层。
        if not canvas.show_combat_intent:
            raise AssertionError("战斗意图叠加层默认应开启")
        combat_btn = next(
            rect for rect, action in canvas._view_btn_rects if action == "combat_intent"  # noqa: SLF001
        )
        click(combat_btn.center())
        if canvas.show_combat_intent:
            raise AssertionError("点击「战斗」胶囊应关闭战斗意图叠加层")
        combat_btn = next(
            rect for rect, action in canvas._view_btn_rects if action == "combat_intent"  # noqa: SLF001
        )
        click(combat_btn.center())
        if not canvas.show_combat_intent:
            raise AssertionError("再次点击「战斗」胶囊应恢复战斗意图叠加层")
    finally:
        canvas.close()
        app.processEvents()
    return "告警横幅不遮挡预设/图例/悬浮胶囊/小地图浮窗；图例折叠/展开、复位视图、小地图与战斗意图显隐可点击"



_OFFLINE_TESTS = (
    ("snapshot_combat", snapshot_carries_combat),
    ("provider_compat", snapshot_provider_compat),
    ("snapshot_freeze", snapshot_freezes_vision),
    ("blank_detect", blank_detection),
    ("blank_hold", blank_holds_last_frame),
    ("paint_states", canvas_paints_three_states),
    ("overlay_hold", overlay_hold_no_flicker),
    ("overlay_hold_follow", overlay_hold_yolo_follows_cv),
    ("manual_input", manual_preview_input),
    ("vision_compact", vision_compact_and_toolbar),
    ("topology_filters", topology_filters_and_hover),
    ("topology_ladder_rope", topology_ladder_rope_style),
    ("topology_overlay_controls", topology_overlay_controls),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4.6 视觉监控页自检（离屏）")
    parser.add_argument("--only", choices=[name for name, _ in _OFFLINE_TESTS], default=None)
    args = parser.parse_args(argv)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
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
