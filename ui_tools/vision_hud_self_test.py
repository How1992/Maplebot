"""T4.6 视觉监控页自检：快照构建 / 掌权透传 / 黑帧保持 / 三态框，全部离屏无实机。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.vision_hud_self_test
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from contracts import ObservationPacket, UIStateSnapshot, VisionView, WorldState
from engine import PerceptionEngine
from perception.capture_source import CaptureSource
from ui_tools.hud import VisionCanvas, _is_blank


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
        canvas.set_state(snapshot, np.full((768, 1366, 3), (40, 60, 80), np.uint8), "")
        canvas.show()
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
    return "三态怪框 + 掌权色全部绘制"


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
        canvas.set_state(_snapshot(), frame, "")
        canvas.show()
        app.processEvents()
        live = _colors()
        if any(color not in live for color in expected):
            raise AssertionError("实帧应绘出 YOLO/CV 玩家框、脚底、特征与名牌")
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
