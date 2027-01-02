"""T2.6 最小拓扑 HUD（PySide6）+ T3.1 编译产物叠加层。

只读消费 ``UIStateSnapshot``（10~15Hz）与只读 ``PlatformMap``：
- 平台线段 + plat_id 标签，当前锁定平台高亮；
- 绳梯竖线 + rope_id；
- 角色点、速度矢量、eff_x 延迟补偿线；
- plat_id / rope_id 同时为 None 时红色边框与提示；
- 顶栏显示 map_id / ready / measurement_step_px / 耗时。

T3.1 叠加层（传入 ``compiled_provider`` 时启用）：
- 主平台按原色绘制，被剔除的装饰物灰显（``role="decor"``）；
- 六类有向边按动作着色 + 箭头，起跳区间画成源平台上的粗线段；
- 左上角图例显示各动作边数；底栏显示编译统计。
- ``--offline-map-id`` 可在不启动引擎的情况下单独查看编译产物。
- 画布支持滚轮缩放、左键拖拽平移、右键复位（只影响视图，不碰引擎）。

线程约束：本文件只在 Qt 主线程跑定时器与绘制，绝不调用引擎的计算方法；
引擎在后台线程以 60Hz 更新，HUD 每帧只取最新快照引用。
"""

from __future__ import annotations

import argparse
import ctypes
import html
import json
import math
import os
import sys
import time

from ctypes import wintypes
from pathlib import Path

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from contracts import UIStateSnapshot
from logbus import get_bus
from planner.map_compiler import DEFAULT_COMPILED_ROOT, CompiledMap, load_compiled
from planner.path_planner import edge_key
from planner.topology_cache import TopologyCache
from ui_tools.control_panel import ControlPanel
from ui_tools.exp_panel import ExpPanel
from ui_tools.labels import (
    SNAPSHOT_STALE_SEC,
    action_label,
    facing_label,
    guard_state_label,
    link_status_parts,
    owner_label,
    snapshot_stale_text,
)
from ui_tools.minimap_pip import (
    GeofenceZone,
    coerce_geofences,
    crop_frame_for_minimap,
    map_display_name as _map_display_name,
    norm_to_pip_pos as _pip_norm_to_pos,
    norm_to_world as _pip_norm_to_world,
    pip_pos_to_norm as _pip_pos_to_norm,
    to_rgb_array as _pip_to_rgb_array,
    world_to_norm as _pip_world_to_norm,
)
from ui_tools.theme import (
    ACCENT,
    ACCENT_SOFT,
    ATTACK_RANGE,
    BORDER,
    BORDER_STRONG,
    BORDER_SUBTLE,
    CANVAS_BG,
    CARD,
    CV_ESTIMATE,
    CV_FEATURE,
    CV_FEET,
    CV_NAMETAG,
    CV_PLAYER,
    DANGER,
    DANGER_BG,
    DANGER_SOFT,
    DECOR,
    EDGE_COLORS as THEME_EDGE_COLORS,
    EDGE_DISABLED,
    EDGE_PUNISHED,
    EFF_X,
    GUARD,
    INTENT_CHASE,
    INTENT_CLUSTER,
    INTENT_EDGE_FORBID,
    INTENT_LOCK,
    INTENT_STAND,
    LADDER,
    LADDER_CURRENT,
    LINK_LEVEL_COLORS,
    MINIMAP_BOX,
    MINIMAP_DOT,
    MONSTER_BLOCKED,
    MONSTER_BRIDGED,
    MONSTER_USABLE,
    MUTED,
    MUTED_SOFT,
    OVERLAY_BG,
    OVERLAY_BORDER,
    OWNER_COLORS as THEME_OWNER_COLORS,
    PLATFORM,
    PLATFORM_CURRENT,
    PLAYER,
    RADIUS_MD,
    RADIUS_SM,
    ROPE,
    ROPE_CURRENT,
    ROUTE_ACTIVE,
    SHADOW,
    SPACE_MD,
    SPACE_SM,
    SPACE_XS,
    SUCCESS,
    SUCCESS_SOFT,
    SURFACE,
    SURFACE_ALT,
    SURFACE_RAISED,
    TEXT,
    TEXT_STRONG,
    VELOCITY,
    WARNING,
    WARNING_SOFT,
    WHITE,
    YOLO_PLAYER,
    apply_theme,
    color as theme_color,
    font as theme_font,
    qcolor,
    soft_rgba,
)
from world.platform import PlatformMap

# ---- 单机人工接管：原生窗口辅助（置顶不抢焦点 / 鼠标穿透转发 / 焦点归还） ----
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_LWA_ALPHA = 0x00000002
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_WM_MOUSEACTIVATE = 0x0021
_MA_NOACTIVATE = 3


class _WinMsg(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


def _get_exstyle(hwnd: int) -> int:
    try:
        user32 = ctypes.windll.user32
        user32.GetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
        user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        return int(user32.GetWindowLongPtrW(int(hwnd), _GWL_EXSTYLE))
    except Exception:
        return 0


def _set_window_exstyle(hwnd: int, exstyle: int) -> None:
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        user32.SetWindowPos.argtypes = (
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        )
        user32.SetWindowPos.restype = wintypes.BOOL
        user32.SetWindowLongPtrW(int(hwnd), _GWL_EXSTYLE, ctypes.c_ssize_t(int(exstyle)))
        user32.SetWindowPos(
            int(hwnd), 0, 0, 0, 0, 0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_FRAMECHANGED,
        )
    except Exception:
        pass


def _set_topmost(hwnd: int, topmost: bool) -> None:
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowPos.argtypes = (
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        )
        user32.SetWindowPos.restype = wintypes.BOOL
        target = wintypes.HWND(_HWND_TOPMOST if topmost else _HWND_NOTOPMOST)
        user32.SetWindowPos(
            int(hwnd), target, 0, 0, 0, 0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
        )
    except Exception:
        pass


def _set_layered_alpha(hwnd: int, alpha: int = 255) -> None:
    try:
        user32 = ctypes.windll.user32
        user32.SetLayeredWindowAttributes.argtypes = (
            wintypes.HWND, wintypes.DWORD, wintypes.BYTE, wintypes.DWORD,
        )
        user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
        user32.SetLayeredWindowAttributes(int(hwnd), 0, int(alpha), _LWA_ALPHA)
    except Exception:
        pass


def _set_cursor_screen(x: int, y: int) -> None:
    try:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
    except Exception:
        pass


def _focus_foreground_window(hwnd: int) -> bool:
    """安全把指定窗口切到前台（AttachThreadInput，避免模拟 Alt 导致角色误跳）。"""
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = int(hwnd)
        if not user32.IsWindow(hwnd):
            return False
        if int(user32.GetForegroundWindow() or 0) == hwnd:
            return True
        user32.ShowWindow(hwnd, 9 if user32.IsIconic(hwnd) else 5)
        cur_tid = kernel32.GetCurrentThreadId()
        fg = int(user32.GetForegroundWindow() or 0)
        fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
        target_tid = int(user32.GetWindowThreadProcessId(hwnd, None) or 0)
        attached: list[int] = []
        for tid in (fg_tid, target_tid):
            if tid and tid != cur_tid and tid not in attached:
                user32.AttachThreadInput(cur_tid, tid, True)
                attached.append(tid)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            user32.SetFocus(hwnd)
        finally:
            for tid in attached:
                user32.AttachThreadInput(cur_tid, tid, False)
        return int(user32.GetForegroundWindow() or 0) == hwnd
    except Exception:
        return False


# 画布 / 预览配色全部来自 ui_tools.theme 的语义令牌，不在 UI 代码里散落硬编码色值。
_BG = QtGui.QColor(CANVAS_BG)
_PLATFORM = QtGui.QColor(PLATFORM)
_PLATFORM_CURRENT = QtGui.QColor(PLATFORM_CURRENT)
_DECOR = QtGui.QColor(DECOR)
_ROPE = QtGui.QColor(ROPE)
_ROPE_CURRENT = QtGui.QColor(ROPE_CURRENT)
_LADDER = QtGui.QColor(LADDER)
_LADDER_CURRENT = QtGui.QColor(LADDER_CURRENT)
_PLAYER = QtGui.QColor(PLAYER)
_VELOCITY = QtGui.QColor(VELOCITY)
_EFF_X = QtGui.QColor(EFF_X)
_DANGER = QtGui.QColor(theme_color("danger"))
_WARNING = QtGui.QColor(theme_color("warning"))
_TEXT = QtGui.QColor(theme_color("text"))
_MUTED = QtGui.QColor(theme_color("muted"))
_WHITE = QtGui.QColor(WHITE)
# 画布上的状态/图例底板：半透明深色，避免文字直接压在画面或连线上。
_OVERLAY_BG = qcolor(OVERLAY_BG, 0.72)
_OVERLAY_BORDER = qcolor(OVERLAY_BORDER, 0.16)
_SHADOW = qcolor(SHADOW)
_SURFACE_RAISED = qcolor(SURFACE_RAISED)
_CARD_BG = qcolor(CARD)
_MUTED_COLOR = qcolor(MUTED)
_WARNING_COLOR = qcolor(WARNING)
_SUCCESS_COLOR = qcolor(SUCCESS)
_GUARD_OVERLAY = qcolor(GUARD)
_SELECTION_SOFT = qcolor(ACCENT, 0.30)
_EDGE_COLORS = {
    name: QtGui.QColor(value) for name, value in THEME_EDGE_COLORS.items()
}
# 视觉预览配色：可攻击判定=绿、仅桥接渲染=灰、玩家=黄、CV 脚底=青。
_MONSTER_USABLE = QtGui.QColor(MONSTER_USABLE)
_MONSTER_BRIDGED = QtGui.QColor(MONSTER_BRIDGED)
_MONSTER_BLOCKED = QtGui.QColor(MONSTER_BLOCKED)
_YOLO_PLAYER = QtGui.QColor(YOLO_PLAYER)
# CV 侧四件套沿用源码 web lab 的语义配色（bbox 青、FEATURE 品红、脚底十字红）：
# 源码在 preview 里就是「一个框一个颜色 + 标签」，标定框才看得清是哪一层命中。
_CV_PLAYER = QtGui.QColor(CV_PLAYER)
_CV_FEET = QtGui.QColor(CV_FEET)
_CV_FEATURE = QtGui.QColor(CV_FEATURE)
_CV_NAMETAG = QtGui.QColor(CV_NAMETAG)
# 参考 lab 语义：只有真实匹配用原色；保留/估算（非本帧真实命中）用橙色虚线区分。
_CV_ESTIMATE = QtGui.QColor(CV_ESTIMATE)
# 小地图内画布框 + 人物黄点：沿用源码 preview 的 BGR(40,240,60) / BGR(0,255,255)。
_MINIMAP_BOX = QtGui.QColor(MINIMAP_BOX)
_MINIMAP_DOT = QtGui.QColor(MINIMAP_DOT)
# 攻击范围（技能判定框）：淡蓝半透明填充 + 虚线，和已有框色区分开。
_ATTACK_RANGE = QtGui.QColor(ATTACK_RANGE)
_ATTACK_RANGE_FILL = QtGui.QColor(ATTACK_RANGE)
_ATTACK_RANGE_FILL.setAlpha(30)
# 掌权层配色：与《UI架构》顶栏一致（Safety 红 / Event 黄 / Combat 橙 / Patrol 绿）。
_OWNER_COLORS = {
    name: QtGui.QColor(value) for name, value in THEME_OWNER_COLORS.items()
}
_GUARD_COLOR = _OWNER_COLORS.get("Guard", QtGui.QColor(ACCENT))
# 战斗意图叠加配色（全部来自 theme 语义令牌）。
_INTENT_CHASE = QtGui.QColor(INTENT_CHASE)
_INTENT_CLUSTER = QtGui.QColor(INTENT_CLUSTER)
_INTENT_STAND = QtGui.QColor(INTENT_STAND)
_INTENT_LOCK = QtGui.QColor(INTENT_LOCK)
_INTENT_EDGE = QtGui.QColor(INTENT_EDGE_FORBID)


def _combat_intent_kind(combat) -> str:
    """从只读快照 combat 字典取归一化意图类型；旧快照缺字段时按 reason 简单兜底。"""
    if not isinstance(combat, dict):
        return ""
    kind = str(combat.get("intent_kind") or "").strip()
    if kind:
        return kind
    reason = str(combat.get("reason") or "").strip().lower()
    if not reason:
        return ""
    if reason == "edge_guard_blocked":
        return "edge_blocked"
    if reason.startswith("cast:") or reason == "cast_lock":
        return "cast"
    if reason.startswith("turn_") or reason.startswith("aoe_turn_") or reason == "turn_blocked":
        return "turn"
    if reason.startswith("chase"):
        return "chase"
    if reason == "aoe_reposition":
        return "aoe_reposition"
    if reason == "cluster_lure":
        return "cluster_lure"
    if reason == "cluster_settle":
        return "cluster_settle"
    if reason.startswith("combat:teleport"):
        return "teleport"
    if reason in ("hold_attack", "hold_attack_empty", "teleport_eval", "potion_hold"):
        return "hold"
    return "idle"


def _intent_line_style(
    kind: str, *, is_guard: bool = False
) -> tuple[QtGui.QColor, float, QtCore.Qt.PenStyle]:
    """意图连线样式：出招=橙实线 / 追击=黄虚线 / 转身=青虚线 / 守卫=紫红加粗。"""
    value = str(kind or "")
    if is_guard or value == "guard":
        return _GUARD_COLOR, 3.0, QtCore.Qt.SolidLine
    if value == "cast":
        return _OWNER_COLORS.get("Combat", _WARNING), 2.2, QtCore.Qt.SolidLine
    if value == "chase":
        return _WARNING, 1.8, QtCore.Qt.DashLine
    if value == "turn":
        return _CV_PLAYER, 1.8, QtCore.Qt.DashLine
    if value in ("cluster_lure", "cluster_settle"):
        return _INTENT_CLUSTER, 1.8, QtCore.Qt.DashLine
    if value == "aoe_reposition":
        return _INTENT_STAND, 1.8, QtCore.Qt.DashLine
    if value == "teleport":
        return _ACCENT, 1.8, QtCore.Qt.DotLine
    if value == "edge_blocked":
        return _INTENT_EDGE, 1.6, QtCore.Qt.DotLine
    return _INTENT_LOCK, 1.6, QtCore.Qt.DotLine


def _intent_lock_label(kind: str, skill: str = "", *, is_guard: bool = False) -> str:
    """锁定目标旁的简短状态标签。"""
    value = str(kind or "")
    skill_text = str(skill or "")
    if value == "cast" or (is_guard and skill_text):
        return f"LOCK · {skill_text}" if skill_text else "LOCK"
    if is_guard or value == "guard":
        return "LOCK · 守卫"
    if value == "chase":
        return "追击"
    if value == "turn":
        return "转身"
    if value == "aoe_reposition":
        return "AoE走位"
    if value == "cluster_lure":
        return "聚怪"
    if value == "cluster_settle":
        return "聚怪等待"
    if value == "teleport":
        return "瞬移"
    if value == "edge_blocked":
        return "贴边拒战"
    if value == "hold":
        return "等待"
    return ""


def _paint_intent_chip(
    painter: QtGui.QPainter,
    x: float,
    y: float,
    text: str,
    color: QtGui.QColor,
    *,
    font_size: int = 8,
) -> QtCore.QRectF:
    """画一个紧凑的深色底标签（不污染调用方 painter 状态）。"""
    painter.save()
    font = theme_font(font_size, mono=True, bold=True)
    painter.setFont(font)
    metrics = painter.fontMetrics()
    width = metrics.horizontalAdvance(text) + 10.0
    height = metrics.height() + 3.0
    rect = QtCore.QRectF(float(x), float(y), width, height)
    painter.setPen(QtCore.Qt.NoPen)
    painter.setBrush(qcolor(OVERLAY_BG, 0.88))
    painter.drawRoundedRect(rect, 4.0, 4.0)
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.setPen(color)
    painter.drawText(rect, QtCore.Qt.AlignCenter, text)
    painter.restore()
    return rect


def _paint_intent_arrow(
    painter: QtGui.QPainter,
    start: QtCore.QPointF,
    end: QtCore.QPointF,
    color: QtGui.QColor,
    width: float = 2.0,
    style: QtCore.Qt.PenStyle = QtCore.Qt.SolidLine,
) -> None:
    """带方向箭头的意图连线（起点角色脚底 → 终点目标）。"""
    painter.save()
    shadow = QtGui.QPen(qcolor(SHADOW, 0.68), width + 2.2, style)
    painter.setPen(shadow)
    painter.drawLine(start, end)
    pen = QtGui.QPen(color, width, style, QtCore.Qt.RoundCap)
    painter.setPen(pen)
    painter.drawLine(start, end)
    dx = end.x() - start.x()
    dy = end.y() - start.y()
    if math.hypot(dx, dy) > 1.0:
        angle = math.atan2(dy, dx)
        size = min(11.0, max(7.0, width * 4.0))
        for delta in (math.radians(155.0), math.radians(-155.0)):
            painter.drawLine(
                end,
                QtCore.QPointF(
                    end.x() + size * math.cos(angle + delta),
                    end.y() + size * math.sin(angle + delta),
                ),
            )
    painter.restore()


def _guard_capsule_item(snapshot) -> tuple[str, QtGui.QColor] | None:
    """从只读快照生成守卫活跃胶囊文案（非 IDLE 才显示）。"""
    runtime_info = getattr(snapshot, "runtime", None)
    runtime_info = runtime_info if isinstance(runtime_info, dict) else {}
    guard = runtime_info.get("guard")
    if not isinstance(guard, dict) or not guard:
        return None
    state = str(guard.get("state") or "IDLE").upper()
    if state == "IDLE":
        return None
    name = str(
        guard.get("display_name") or guard.get("guard_key") or guard_state_label(state)
    )
    try:
        elapsed = float(guard.get("elapsed_sec") or 0.0)
    except (TypeError, ValueError):
        elapsed = 0.0
    return (f"守卫:{name} {elapsed:.1f}s", _GUARD_COLOR)
_ROUTE_ACTIVE = QtGui.QColor(ROUTE_ACTIVE)
_EDGE_DISABLED = QtGui.QColor(EDGE_DISABLED)
_EDGE_PUNISHED = QtGui.QColor(EDGE_PUNISHED)
_ACCENT = QtGui.QColor(ACCENT)
_SUCCESS = QtGui.QColor(SUCCESS)
_CARD = QtGui.QColor(CARD)
_TEXT_STRONG = QtGui.QColor(TEXT_STRONG)
# T7.1 连接状态配色：在线/已连接=绿、监听中=橙、未启用=灰、失败=红。
_LINK_COLORS = LINK_LEVEL_COLORS


class _StatusCapsuleBar(QtWidgets.QWidget):
    """顶栏运行状态胶囊条：沿用原视觉预览胶囊画法，按两行并列排布。

    空间不足时不再静默丢弃末尾胶囊：按优先级保留守卫/遮挡/断流等高优先级告警，
    其余折叠为「+N 项」溢出胶囊，完整状态文案放在悬停 Tooltip 中。
    """

    PILL_H = 21.0
    GAP = 6.0
    ROW_GAP = 3.0
    PAD_X = 9.0
    DOT_R = 3.0

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[tuple[str, QtGui.QColor]] = []
        self._text = "运行状态 —"
        self._font = theme_font(9, mono=True)
        self._tooltip_full = self._text
        self._visible_items: list[tuple[str, QtGui.QColor]] = []
        self._rows: list[list[tuple[str, QtGui.QColor]]] = []
        self._overflow_count = 0
        self._overflow_rect: QtCore.QRectF | None = None
        self.setFixedHeight(22)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.setToolTip("打怪/聚怪/瞬移/批次龄/断流等运行状态（只读）")

    def text(self) -> str:
        return self._text

    def items(self) -> list[tuple[str, QtGui.QColor]]:
        return list(self._items)

    def visible_items(self) -> list[tuple[str, QtGui.QColor]]:
        return list(self._visible_items)

    def overflow_count(self) -> int:
        return int(self._overflow_count)

    @classmethod
    def _is_high_priority(cls, label: str, color: QtGui.QColor) -> bool:
        """守卫 / 遮挡 / 断流等高优先级告警在空间不足时必须优先保留。"""
        if label.startswith("守卫:"):
            return True
        if any(word in label for word in ("断流", "遮挡", "停滞", "急停", "告警", "失败", "异常")):
            return True
        tone = color.name().lower()
        return tone in (_DANGER.name().lower(), _GUARD_COLOR.name().lower())

    @classmethod
    def _pill_width(cls, metrics: QtGui.QFontMetrics, text: str) -> float:
        return cls.PAD_X * 2 + cls.DOT_R * 2 + 5.0 + float(metrics.horizontalAdvance(text))

    def set_items(self, items: list[tuple[str, QtGui.QColor]] | None) -> None:
        normalized: list[tuple[str, QtGui.QColor]] = []
        for text, color in items or ():
            label = str(text or "")
            if not label:
                continue
            tone = color if isinstance(color, QtGui.QColor) else QtGui.QColor(color)
            normalized.append((label, tone))
        if normalized == self._items:
            return
        self._items = normalized
        self._text = (
            "  ·  ".join(label for label, _ in normalized)
            if normalized
            else "运行状态 —"
        )
        self._tooltip_full = (
            "\n".join(f"· {label}" for label, _ in normalized)
            if normalized
            else self._text
        )
        self._visible_items = list(normalized)
        self._overflow_count = 0
        self._overflow_rect = None
        self.setToolTip(self._tooltip_full)
        rows = 1 if len(normalized) <= 1 else 2
        height = int(math.ceil(max(22.0, rows * self.PILL_H + (rows - 1) * self.ROW_GAP)))
        self.setFixedHeight(height)
        self.updateGeometry()
        self.update()

    @staticmethod
    def _rows_for(
        items: list[tuple[str, QtGui.QColor]],
    ) -> list[list[tuple[str, QtGui.QColor]]]:
        if len(items) <= 1:
            return [list(items)]
        cols = (len(items) + 1) // 2
        return [list(items[:cols]), list(items[cols:])]

    def _row_items(self) -> list[list[tuple[str, QtGui.QColor]]]:
        items = self._items if self._items else [(self._text, _MUTED)]
        return self._rows_for(items)

    def _grid_metrics_for(
        self, items: list[tuple[str, QtGui.QColor]], metrics: QtGui.QFontMetrics
    ) -> tuple[list[list[tuple[str, QtGui.QColor]]], list[float], float, float]:
        rows = self._rows_for(items)
        cols = max((len(row) for row in rows), default=0)
        col_widths = [0.0] * cols
        for row in rows:
            for col, (label, _tone) in enumerate(row):
                col_widths[col] = max(
                    col_widths[col], self._pill_width(metrics, label)
                )
        total_w = sum(col_widths) + self.GAP * max(0, cols - 1)
        content_h = len(rows) * self.PILL_H + max(0, len(rows) - 1) * self.ROW_GAP
        return rows, col_widths, total_w, content_h

    def _grid_metrics(
        self, metrics: QtGui.QFontMetrics
    ) -> tuple[list[list[tuple[str, QtGui.QColor]]], list[float], float, float]:
        return self._grid_metrics_for(self._items if self._items else [(self._text, _MUTED)], metrics)

    def _fit_items(
        self, metrics: QtGui.QFontMetrics, available: float
    ) -> tuple[list[tuple[str, QtGui.QColor]], int]:
        """按优先级挑选能放进当前宽度的胶囊，剩余用「+N 项」占位。"""
        full = list(self._items)
        if not full:
            return [(self._text, _MUTED)], 0
        rows, _widths, total_w, _h = self._grid_metrics_for(full, metrics)
        if total_w <= available + 0.5:
            return full, 0
        order = sorted(
            range(len(full)),
            key=lambda index: (
                0 if self._is_high_priority(full[index][0], full[index][1]) else 1,
                index,
            ),
        )
        selected: set[int] = set()
        for index in order:
            candidate = sorted(selected | {index})
            remaining = len(full) - len(candidate)
            display = [full[i] for i in candidate]
            if remaining > 0:
                display = display + [(f"+{remaining} 项", _WARNING)]
            _r, _w, cand_w, _h = self._grid_metrics_for(display, metrics)
            if cand_w <= available + 0.5:
                selected = set(candidate)
        chosen = [full[i] for i in sorted(selected)]
        remaining = len(full) - len(chosen)
        if remaining > 0:
            chosen.append((f"+{remaining} 项", _WARNING))
        return chosen, max(0, remaining)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt 命名
        metrics = QtGui.QFontMetrics(self._font)
        _rows, _col_widths, total_w, content_h = self._grid_metrics(metrics)
        return QtCore.QSize(
            int(total_w + 0.5), int(math.ceil(max(22.0, content_h)))
        )

    def minimumSizeHint(self) -> QtCore.QSize:  # noqa: N802 - Qt 命名
        return QtCore.QSize(0, self.height())

    def _draw_pill(
        self,
        painter: QtGui.QPainter,
        x: float,
        y: float,
        width: float,
        text: str,
        color: QtGui.QColor,
        metrics: QtGui.QFontMetrics,
    ) -> None:
        rect = QtCore.QRectF(x, y, width, self.PILL_H)
        radius = self.PILL_H / 2.0
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(_OVERLAY_BG)
        painter.drawRoundedRect(rect, radius, radius)
        border = QtGui.QColor(color)
        border.setAlpha(110)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawRoundedRect(rect, radius, radius)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(
            QtCore.QPointF(x + self.PAD_X + self.DOT_R, y + self.PILL_H / 2.0),
            self.DOT_R,
            self.DOT_R,
        )
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(_TEXT)
        baseline = y + self.PILL_H / 2.0 + metrics.ascent() / 2.0 - 1.0
        painter.drawText(
            QtCore.QPointF(x + self.PAD_X + self.DOT_R * 2 + 5.0, baseline), text
        )

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt 命名
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setFont(self._font)
        metrics = painter.fontMetrics()
        available = float(self.width())
        visible, overflow = self._fit_items(metrics, available)
        self._visible_items = list(visible)
        self._overflow_count = int(overflow)
        self._overflow_rect = None
        rows, col_widths, _total_w, content_h = self._grid_metrics_for(visible, metrics)
        self._rows = rows
        y0 = max(0.0, (self.height() - content_h) / 2.0)
        col_x: list[float] = []
        cursor = 0.0
        for width in col_widths:
            col_x.append(cursor)
            cursor += width + self.GAP
        for row_index, row in enumerate(rows):
            y = y0 + row_index * (self.PILL_H + self.ROW_GAP)
            for col, (label, color) in enumerate(row):
                x = col_x[col]
                width = self._pill_width(metrics, label)
                if x + width > available + 0.5:
                    continue
                self._draw_pill(painter, x, y, width, label, color, metrics)
                if overflow > 0 and label == f"+{overflow} 项":
                    self._overflow_rect = QtCore.QRectF(x, y, width, self.PILL_H)
        painter.end()


def _wrap_qimage(frame: np.ndarray | None):
    """numpy BGR/灰度 → QImage 零拷贝包装。

    返回 ``(image, logical_size, crop, owner)``：
    - ``logical_size`` 是逻辑帧尺寸 ``(w, h)``（ROI 裁切后的尺寸）；
    - ``crop`` 是 ``image`` 内对应的源矩形 ``(x, y, w, h)``；
    - ``owner`` 是必须保持存活的 numpy 缓冲引用。

    采集卡 ROI 是整帧 1920x1080 的切片视图（非 C 连续）；直接包裹底层的连续
    整帧缓冲并在绘制时取子矩形，避免每帧 3MB 的 ascontiguousarray/copy 拷贝。
    仅当底层缓冲不可用时才回退为拷贝一份连续数组。
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8, copy=False)
    if frame.ndim == 3 and frame.shape[2] == 1:
        frame = frame[:, :, 0]
    if frame.ndim not in (2, 3):
        return None
    height, width = int(frame.shape[0]), int(frame.shape[1])
    channels = 1 if frame.ndim == 2 else int(frame.shape[2])
    if channels not in (1, 3):
        return None
    fmt = QtGui.QImage.Format_Grayscale8 if channels == 1 else QtGui.QImage.Format_BGR888
    size = (width, height)
    if frame.strides[-1] != 1 or (frame.ndim == 3 and int(frame.strides[1]) != channels):
        frame = np.ascontiguousarray(frame)
    if frame.flags["C_CONTIGUOUS"]:
        try:
            image = QtGui.QImage(frame.data, width, height, int(frame.strides[0]), fmt)
        except BufferError:
            image = None
        if image is not None and not image.isNull():
            return image, size, (0.0, 0.0, float(width), float(height)), frame
    else:
        # ROI 行切片视图：包裹底层连续整帧，绘制时按 crop 取子区。
        base = frame.base
        try:
            if (
                isinstance(base, np.ndarray)
                and base.dtype == np.uint8
                and base.flags["C_CONTIGUOUS"]
                and base.ndim == frame.ndim
            ):
                offset = int(frame.ctypes.data) - int(base.ctypes.data)
                row_bytes = int(base.strides[0])
                if offset >= 0 and row_bytes > 0:
                    row_index, col_bytes = divmod(offset, row_bytes)
                    col_index = col_bytes // channels
                    base_h, base_w = int(base.shape[0]), int(base.shape[1])
                    image = QtGui.QImage(base.data, base_w, base_h, row_bytes, fmt)
                    if not image.isNull():
                        crop = (float(col_index), float(row_index), float(width), float(height))
                        return image, size, crop, base
        except BufferError:
            pass
    contiguous = np.ascontiguousarray(frame)
    try:
        image = QtGui.QImage(contiguous.data, width, height, int(contiguous.strides[0]), fmt)
    except BufferError:
        return None
    if image.isNull():
        return None
    return image, size, (0.0, 0.0, float(width), float(height)), contiguous


def _to_qimage(frame: np.ndarray | None) -> QtGui.QImage | None:
    """numpy BGR → QImage（零拷贝包装；调用方必须持有 frame 引用直到不再使用）。"""
    wrapped = _wrap_qimage(frame)
    return None if wrapped is None else wrapped[0]


# 采集卡断流时会输出全黑帧；低于该亮度按「无效画面」处理（游戏画面极少全黑）。
_BLANK_MEAN = 8.0
# 黑帧时最多沿用上一张有效画面这么久，超过就如实显示黑屏并告警，避免误导。
_BLANK_HOLD_SEC = 3.0
# 预览叠加层保持：CV 推定（约 12.5Hz）与 YOLO 关键帧不是每帧都有玩家框，
# 短暂缺失时沿用最近一次有效框，避免预览框高频闪烁；超过该时长仍无新结果才隐藏。
# 预览叠加的「短暂保持」窗口：只为跨过 1~2 帧漏检，**不能久留**。
# 之前设 3s：一旦 CV/YOLO 漏检，旧框会在原位置僵住 3 秒，等新结果回来再瞬移，
# 看起来就像「框到处飞」。0.5s 足够防闪烁，又不会把过期位置画出来。
_OVERLAY_HOLD_SEC = 0.5


def _is_blank(frame: np.ndarray | None) -> bool:
    """降采样求亮度判断全黑帧（1366x768 下开销可忽略）。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return True
    return float(frame[::16, ::16].mean()) < _BLANK_MEAN


def _cv_player_is_estimate(cv_player: dict | None) -> bool:
    """CV 玩家框是否属于保留/估算（非本帧真实视觉命中，仅影响预览配色）。"""
    if not isinstance(cv_player, dict):
        return False
    if cv_player.get("matched") is False:
        return True
    source = str(cv_player.get("source") or "").lower()
    return any(token in source for token in ("estimate", "retained", "feature_pending"))


def _cv_player_anchor_ok(cv_player: dict | None) -> bool:
    """CV 框能否作为攻击范围/朝向锚点（与 MonsterFusion.anchor 同口径）。

    world_camera_estimate 逐帧跟随允许当锚点（除非 conflicted）；
    retained / feature_pending / 不新鲜 / 冲突态仍拒绝。
    """
    if not isinstance(cv_player, dict):
        return False
    if cv_player.get("conflicted"):
        return False
    source = str(cv_player.get("source") or "").lower()
    if source == "world_camera_estimate":
        return True
    if any(token in source for token in ("estimate", "retained", "feature_pending")):
        return False
    if cv_player.get("fresh") is False or cv_player.get("matched") is False:
        return False
    return True


def _point_segment_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """点到线段距离；用于右键命中最近的编译边。"""
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_sq))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


# ---- 实时小地图浮窗（PiP）布局常量：固定屏幕坐标，不随拓扑缩放/平移变 ------------
_PIP_LEFT = 12.0
_PIP_TOP = 40.0              # 避开左上角「精简/全图」按钮行 (y=10..32)
_PIP_TITLE_H = 20.0
_PIP_PAD = 4.0
_PIP_MIN_W = 140.0
_PIP_MAX_W = 240.0
_PIP_MAX_H = 190.0
_PIP_PLACEHOLDER_H = 44.0
_PIP_MIN_INTERVAL_SEC = 0.08  # 裁剪/转图节流 ≤12.5Hz，避免每帧重复深拷贝
_PIP_OFFLINE_ROOT = _PROJECT_ROOT / "data" / "client" / "minimap_images"


class TopologyCanvas(QtWidgets.QWidget):
    """世界坐标系拓扑画布（Y 向下，与游戏世界一致）。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self._snapshot: UIStateSnapshot | None = None
        self._topology: PlatformMap | None = None
        self._compiled: CompiledMap | None = None
        self.missing_platform = False
        # T6.1 右键编辑：回调由 HudWindow 注入，画布只负责把世界坐标/边键算出来。
        self.on_add_waypoint = None
        self.on_delete_waypoint = None
        self.on_toggle_edge = None
        self.edge_disabled_predicate = None
        self.penalty_provider = None
        self.on_view_changed = None
        # 分层筛选 / 视图预设：simple=只看当前路线，all=全图（默认，与原拓扑画法一致）。
        self.view_mode = "all"
        self._action_visible: dict[str, bool] = {action: True for action in _EDGE_COLORS}
        self._hover_edge: tuple | None = None
        self._hover_pos: QtCore.QPointF | None = None
        self._mode_rects: list[tuple[QtCore.QRectF, str]] = []
        self._legend_rects: list[tuple[QtCore.QRectF, str]] = []
        self._legend_box: QtCore.QRectF | None = None
        self._legend_collapsed = False
        self._view_btn_rects: list[tuple[QtCore.QRectF, str]] = []
        self._missing_banner_rect: QtCore.QRectF | None = None
        # 实时小地图浮窗（PiP）：固定屏幕坐标的圆角卡片，只读实时帧 + 防残影/节流。
        self.show_minimap_pip = True
        # 战斗意图叠加（怪物散点/范围框/锁定连线/贴边禁战/站位旗标），默认开启。
        self.show_combat_intent = True
        self._minimap_collapsed = False
        self._minimap_pip_rect: QtCore.QRectF | None = None
        self._minimap_image_rect: QtCore.QRectF | None = None
        self._minimap_collapse_rect: QtCore.QRectF | None = None
        self._minimap_pip_image: QtGui.QImage | None = None
        self._minimap_pip_pixmap: QtGui.QPixmap | None = None
        self._minimap_pip_source_px: tuple[int, int] | None = None
        self._minimap_pip_last_inner: tuple[int, int, int, int] | None = None
        self._minimap_pip_map_id: int | None = None
        self._minimap_pip_name = ""
        self._minimap_pip_status = ""
        self._minimap_pip_static = False
        self._minimap_pip_updated_at = 0.0
        # 电子围栏预留：纯数据列表（默认空，不参与任何业务决策），仅在浮窗图像上叠加绘制。
        self._geofences: tuple[GeofenceZone, ...] = ()
        self.minimap_geometry_provider = None
        self._minimap_geometry_cache: tuple | None = None
        # 视图缩放 / 平移（滚轮缩放、左键拖拽、右键菜单复位），只影响显示。
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._drag: QtCore.QPointF | None = None
        self.setMouseTracking(True)
        self.setToolTip(
            "拓扑视图：点击左上预设或右上图例切换显示/动作层；悬停边看详情；"
            "滚轮缩放、左键拖拽平移、右键编辑航点/禁用边"
        )

    @property
    def action_visibility(self) -> dict[str, bool]:
        return dict(self._action_visible)

    def set_view_mode(self, mode: str) -> None:
        """设置视图预设：simple（精简）/ all（全图，默认）。"""
        value = str(mode or "").strip().lower()
        if value not in ("simple", "all"):
            value = "all"
        if value == self.view_mode:
            return
        self.view_mode = value
        self._hover_edge = None
        self.update()
        self._notify_view_changed()

    def set_action_visible(self, action: str, visible: bool) -> None:
        """单类动作边显示/隐藏（点击右上图例项等价调用）。"""
        action = str(action or "")
        if action not in self._action_visible:
            return
        self._action_visible[action] = bool(visible)
        self._hover_edge = None
        self.update()
        self._notify_view_changed()

    def _notify_view_changed(self) -> None:
        callback = self.on_view_changed
        if callable(callback):
            try:
                callback()
            except Exception:
                pass

    def toggle_action_visible(self, action: str) -> None:
        if action in self._action_visible:
            self.set_action_visible(action, not self._action_visible[action])

    # ---- 实时小地图浮窗（PiP）与电子围栏预留接口 ---------------------------

    def set_minimap_pip_visible(self, visible: bool, *, notify: bool = True) -> None:
        """显示/隐藏左上角实时小地图浮窗（右下角胶囊开关与偏好持久化共用入口）。"""
        value = bool(visible)
        if value == self.show_minimap_pip:
            return
        self.show_minimap_pip = value
        if not value:
            self._minimap_pip_rect = None
            self._minimap_image_rect = None
            self._minimap_collapse_rect = None
            self._reset_minimap_pip("")
        self.update()
        if notify:
            self._notify_view_changed()

    def toggle_minimap_pip(self) -> None:
        self.set_minimap_pip_visible(not self.show_minimap_pip)

    def set_combat_intent_visible(self, visible: bool, *, notify: bool = True) -> None:
        """显示/隐藏拓扑画布的战斗意图叠加层（怪物散点/范围/锁定连线/贴边禁战/旗标）。"""
        value = bool(visible)
        if value == self.show_combat_intent:
            return
        self.show_combat_intent = value
        self.update()
        if notify:
            self._notify_view_changed()

    def toggle_combat_intent(self) -> None:
        self.set_combat_intent_visible(not self.show_combat_intent)

    def set_geofences(self, zones) -> None:
        """电子围栏预留入口：喂入 GeofenceZone/dict 列表即可叠加显示（默认空列表）。"""
        self._geofences = coerce_geofences(zones)
        self.update()

    @property
    def geofences(self) -> tuple[GeofenceZone, ...]:
        return self._geofences

    def _set_minimap_pip_map(self, map_id: int | None, name: str = "") -> None:
        """同步浮窗标题所用的地图标识：优先中文名，缺失回退编号。"""
        self._minimap_pip_map_id = map_id
        if map_id is None:
            self._minimap_pip_name = ""
        else:
            self._minimap_pip_name = _map_display_name(map_id, fallback=name)

    def _reset_minimap_pip(self, status: str = "") -> None:
        self._minimap_pip_image = None
        self._minimap_pip_pixmap = None
        self._minimap_pip_source_px = None
        self._minimap_pip_last_inner = None
        self._minimap_pip_static = False
        self._minimap_pip_updated_at = 0.0
        self._minimap_pip_status = str(status or "")

    def update_minimap_pip(self, snapshot, frame, now: float) -> None:
        """按 minimap_view.inner_box 从实时帧只读裁剪小地图并转 QImage（带节流/降级）。"""
        if not self.show_minimap_pip:
            if self._minimap_pip_image is not None or self._minimap_pip_status:
                self._reset_minimap_pip("")
            return
        map_id = None if snapshot is None else getattr(snapshot, "map_id", None)
        if map_id is None:
            self._set_minimap_pip_map(None)
            self._reset_minimap_pip("无实时地图")
            self.update()
            return
        if self._minimap_pip_map_id != map_id:
            self._set_minimap_pip_map(map_id)
            self._reset_minimap_pip("等待实时画面…")
            self.update()
        view = getattr(snapshot, "minimap_view", None)
        inner_box = None if view is None else getattr(view, "inner_box", None)
        if not inner_box:
            if (
                self._minimap_pip_image is not None
                or self._minimap_pip_status != "等待小地图识别…"
            ):
                self._reset_minimap_pip("等待小地图识别…")
                self.update()
            return
        if frame is None:
            if (
                self._minimap_pip_image is not None
                or self._minimap_pip_status != "等待实时画面…"
            ):
                self._reset_minimap_pip("等待实时画面…")
                self.update()
            return
        try:
            box_key = tuple(int(round(float(value))) for value in list(inner_box)[:4])
            if len(box_key) != 4:
                box_key = None
        except (TypeError, ValueError):
            box_key = None
        if box_key is None:
            if (
                self._minimap_pip_image is not None
                or self._minimap_pip_status != "小地图框无效"
            ):
                self._reset_minimap_pip("小地图框无效")
                self.update()
            return
        # 节流只对「同一个裁剪框 + 已有图像」生效：内框变化（重框选）要立即重裁/清空。
        if (
            self._minimap_pip_image is not None
            and box_key == self._minimap_pip_last_inner
            and float(now) - float(self._minimap_pip_updated_at) < _PIP_MIN_INTERVAL_SEC
        ):
            return
        self._minimap_pip_last_inner = box_key
        crop = crop_frame_for_minimap(frame, box_key)
        rgb = _pip_to_rgb_array(crop) if crop is not None else None
        if rgb is None:
            if (
                self._minimap_pip_image is not None
                or self._minimap_pip_status != "小地图框无效"
            ):
                self._reset_minimap_pip("小地图框无效")
                self.update()
            return
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        image = QtGui.QImage(
            rgb.data, width, height, int(rgb.strides[0]), QtGui.QImage.Format_RGB888
        ).copy()
        if image.isNull():
            self._reset_minimap_pip("小地图渲染失败")
            self.update()
            return
        self._minimap_pip_image = image
        self._minimap_pip_pixmap = QtGui.QPixmap.fromImage(image)
        self._minimap_pip_source_px = (width, height)
        self._minimap_pip_static = False
        self._minimap_pip_status = ""
        self._minimap_pip_updated_at = float(now)
        self.update()

    def set_minimap_static_map(self, map_id: int | None) -> None:
        """离线查看模式回退：读静态底图 minimap_images/<map_id>.png，缺失则占位提示。"""
        if not self.show_minimap_pip:
            return
        if map_id is None:
            self._set_minimap_pip_map(None)
            self._reset_minimap_pip("离线查看 · 无小地图底图")
            self.update()
            return
        if (
            self._minimap_pip_map_id == int(map_id)
            and self._minimap_pip_static
            and self._minimap_pip_image is not None
        ):
            return
        compiled_name = ""
        compiled = self._compiled
        if compiled is not None and getattr(compiled, "map_id", None) == int(map_id):
            compiled_name = str(getattr(compiled, "map_name", "") or "")
        self._set_minimap_pip_map(int(map_id), name=compiled_name)
        path = _PIP_OFFLINE_ROOT / f"{int(map_id)}.png"
        image = QtGui.QImage(str(path)) if path.is_file() else QtGui.QImage()
        if image.isNull():
            self._reset_minimap_pip("离线查看 · 无小地图底图")
            self.update()
            return
        self._minimap_pip_image = image
        self._minimap_pip_pixmap = QtGui.QPixmap.fromImage(image)
        self._minimap_pip_source_px = (int(image.width()), int(image.height()))
        self._minimap_pip_static = True
        self._minimap_pip_status = ""
        self._minimap_pip_updated_at = 0.0
        self.update()

    def _minimap_pip_metrics(self):
        """计算浮窗卡片/图像区/标题条矩形（固定屏幕坐标；写入缓存供鼠标命中）。"""
        self._minimap_pip_rect = None
        self._minimap_image_rect = None
        self._minimap_collapse_rect = None
        if not self.show_minimap_pip:
            return None
        width = float(self.width())
        height = float(self.height())
        if width < 120.0 or height < 80.0:
            return None
        left = _PIP_LEFT
        top = _PIP_TOP
        right_limit = width - _PIP_LEFT
        legend = self._legend_box
        if legend is not None and float(legend.left()) > left + 60.0:
            right_limit = min(right_limit, float(legend.left()) - 8.0)
        max_w = min(_PIP_MAX_W, max(_PIP_MIN_W, width * 0.32))
        avail = right_limit - left
        if avail >= 90.0:
            max_w = min(max_w, avail)
        else:
            max_w = max(90.0, avail)
        max_h = max(84.0, min(_PIP_MAX_H, height - top - 34.0))
        aspect = None
        if self._minimap_pip_source_px:
            sw, sh = self._minimap_pip_source_px
            if sw > 0 and sh > 0:
                aspect = float(sw) / float(sh)
        title_h = _PIP_TITLE_H
        pad = _PIP_PAD
        image_rect = None
        if aspect is not None and not self._minimap_collapsed:
            img_max_w = max(40.0, max_w - 2.0 * pad)
            img_max_h = max(30.0, max_h - title_h - 2.0 * pad)
            img_w = img_max_w
            img_h = img_w / aspect
            if img_h > img_max_h:
                img_h = img_max_h
                img_w = img_h * aspect
            card_w = img_w + 2.0 * pad
            card_h = title_h + img_h + 2.0 * pad
            image_rect = QtCore.QRectF(left + pad, top + title_h + pad, img_w, img_h)
        else:
            card_w = min(max_w, 150.0 if self._minimap_collapsed else 168.0)
            card_h = title_h if self._minimap_collapsed else title_h + _PIP_PLACEHOLDER_H
        card = QtCore.QRectF(left, top, card_w, card_h)
        header = QtCore.QRectF(left, top, card_w, title_h)
        self._minimap_pip_rect = card
        self._minimap_image_rect = image_rect
        self._minimap_collapse_rect = header
        return card, image_rect, header

    # ---- 坐标映射辅助（归一化 <-> 浮窗像素 <-> 世界坐标） --------------------

    def _minimap_image_rect_parts(self):
        rect = self._minimap_image_rect
        if rect is None:
            metrics = self._minimap_pip_metrics()
            rect = metrics[1] if metrics is not None else None
        if rect is None:
            return None
        return (
            float(rect.left()),
            float(rect.top()),
            float(rect.width()),
            float(rect.height()),
        )

    def pip_pos_to_norm(self, pos) -> tuple[float, float] | None:
        """浮窗图像区屏幕坐标（QPointF / (x, y)）→ 小地图归一化坐标 [0..1]；不可用返回 None。"""
        try:
            px = float(pos.x()) if hasattr(pos, "x") else float(pos[0])
            py = float(pos.y()) if hasattr(pos, "y") else float(pos[1])
        except (TypeError, ValueError, IndexError):
            return None
        rect = self._minimap_image_rect_parts()
        if rect is None:
            return None
        return _pip_pos_to_norm(px, py, rect)

    def norm_to_pip_pos(self, nx: float, ny: float) -> tuple[float, float] | None:
        rect = self._minimap_image_rect_parts()
        if rect is None:
            return None
        return _pip_norm_to_pos(nx, ny, rect)

    def _minimap_viewport_px(self):
        snapshot = self._snapshot
        view = getattr(snapshot, "minimap_view", None) if snapshot is not None else None
        inner = getattr(view, "inner_box", None) if view is not None else None
        if inner:
            try:
                w = float(inner[2])
                h = float(inner[3])
                if w > 0.0 and h > 0.0:
                    return (w, h)
            except (TypeError, ValueError, IndexError):
                pass
        if self._minimap_pip_source_px:
            return (
                float(self._minimap_pip_source_px[0]),
                float(self._minimap_pip_source_px[1]),
            )
        return None

    def _minimap_geometry(self):
        provider = self.minimap_geometry_provider
        snapshot = self._snapshot
        map_id = getattr(snapshot, "map_id", None) if snapshot is not None else None
        if not callable(provider) or map_id is None:
            return None
        cache = self._minimap_geometry_cache
        if cache is not None and cache[0] == map_id and cache[1] is provider:
            return cache[2]
        try:
            geometry = provider(int(map_id))
        except Exception:
            geometry = None
        self._minimap_geometry_cache = (map_id, provider, geometry)
        return geometry

    def norm_to_world(self, nx: float, ny: float) -> tuple[float, float] | None:
        """浮窗归一化坐标 → 游戏世界坐标（复用 MinimapGeometry 与卷轴偏移；缺信息 None）。"""
        snapshot = self._snapshot
        view = getattr(snapshot, "minimap_view", None) if snapshot is not None else None
        geometry = self._minimap_geometry()
        viewport = self._minimap_viewport_px()
        if geometry is None or viewport is None or view is None:
            return None
        return _pip_norm_to_world(
            nx,
            ny,
            geometry,
            viewport_px=viewport,
            scroll_offset=(
                getattr(view, "scroll_offset_x", 0.0),
                getattr(view, "scroll_offset_y", 0.0),
            ),
        )

    def world_to_norm(self, wx: float, wy: float) -> tuple[float, float] | None:
        snapshot = self._snapshot
        view = getattr(snapshot, "minimap_view", None) if snapshot is not None else None
        geometry = self._minimap_geometry()
        viewport = self._minimap_viewport_px()
        if geometry is None or viewport is None or view is None:
            return None
        return _pip_world_to_norm(
            wx,
            wy,
            geometry,
            viewport_px=viewport,
            scroll_offset=(
                getattr(view, "scroll_offset_x", 0.0),
                getattr(view, "scroll_offset_y", 0.0),
            ),
        )

    def _paint_minimap_pip(self, painter: QtGui.QPainter) -> None:
        """左上角实时小地图浮窗：固定屏幕坐标的圆角卡片（不随拓扑缩放/平移变形）。"""
        metrics = self._minimap_pip_metrics()
        if metrics is None:
            return
        card, image_rect, _header = metrics
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(qcolor(OVERLAY_BG, 0.92))
        painter.drawRoundedRect(card, RADIUS_MD, RADIUS_MD)
        # 标题条（半透明深色，顶部圆角）
        header_clip = QtGui.QPainterPath()
        header_clip.addRoundedRect(card, RADIUS_MD, RADIUS_MD)
        painter.save()
        painter.setClipPath(header_clip)
        painter.setBrush(qcolor(SURFACE_RAISED, 0.85))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawRect(QtCore.QRectF(card.left(), card.top(), card.width(), _PIP_TITLE_H))
        painter.restore()
        painter.setFont(theme_font(8, bold=True))
        painter.setPen(_TEXT_STRONG)
        title_metrics = painter.fontMetrics()
        map_id = self._minimap_pip_map_id
        map_name = self._minimap_pip_name
        chevron = "▸" if self._minimap_collapsed else "▾"
        if map_id is None:
            title = "实时小地图"
        elif map_name:
            # 标题优先显示中文地图名（本地表/编译产物），编号作缺失兜底。
            title = f"实时小地图 · {map_name}"
        else:
            title = f"实时小地图 · {map_id}"
        chev_w = title_metrics.horizontalAdvance(chevron) + 12.0
        text_rect = QtCore.QRectF(
            card.left() + 8.0,
            card.top(),
            max(10.0, card.width() - chev_w - 10.0),
            _PIP_TITLE_H,
        )
        painter.drawText(
            text_rect,
            QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
            title_metrics.elidedText(title, QtCore.Qt.ElideRight, int(text_rect.width())),
        )
        painter.setPen(_ACCENT)
        painter.drawText(
            QtCore.QRectF(card.right() - chev_w, card.top(), chev_w - 4.0, _PIP_TITLE_H),
            QtCore.Qt.AlignCenter,
            chevron,
        )
        if image_rect is not None and self._minimap_pip_image is not None:
            painter.save()
            clip = QtGui.QPainterPath()
            clip.addRoundedRect(image_rect, RADIUS_SM, RADIUS_SM)
            painter.setClipPath(clip)
            painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
            if self._minimap_pip_pixmap is not None:
                painter.drawPixmap(
                    image_rect,
                    self._minimap_pip_pixmap,
                    QtCore.QRectF(self._minimap_pip_pixmap.rect()),
                )
            else:
                painter.drawImage(image_rect, self._minimap_pip_image)
            # 电子围栏叠加层：绘制完实时小地图图片后、浮窗边框前（预留接口）。
            self._paint_minimap_geofence_overlay(painter, image_rect)
            painter.restore()
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(qcolor(OVERLAY_BORDER, 0.25), 1.0))
            painter.drawRoundedRect(image_rect, RADIUS_SM, RADIUS_SM)
        elif not self._minimap_collapsed:
            placeholder = QtCore.QRectF(
                card.left() + 6.0,
                card.top() + _PIP_TITLE_H,
                card.width() - 12.0,
                max(10.0, card.height() - _PIP_TITLE_H - 4.0),
            )
            painter.setPen(_MUTED)
            painter.setFont(theme_font(8))
            painter.drawText(
                placeholder,
                QtCore.Qt.AlignCenter,
                self._minimap_pip_status or "等待实时画面…",
            )
        # 卡片边框最后画，避免盖住图像/围栏。
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(qcolor(OVERLAY_BORDER, 0.45), 1.0))
        painter.drawRoundedRect(card, RADIUS_MD, RADIUS_MD)
        painter.restore()

    def _paint_minimap_geofence_overlay(
        self, painter: QtGui.QPainter, image_rect: QtCore.QRectF
    ) -> None:
        """电子围栏叠加层（预留）：归一化顶点映射到浮窗图像矩形；默认无数据零开销。"""
        if not self._geofences or image_rect is None:
            return
        parts = (
            float(image_rect.left()),
            float(image_rect.top()),
            float(image_rect.width()),
            float(image_rect.height()),
        )
        if parts[2] <= 0.0 or parts[3] <= 0.0:
            return
        for zone in self._geofences:
            if not getattr(zone, "enabled", True):
                continue
            pts = zone.polygon_norm()
            if len(pts) < 3:
                continue
            polygon = QtGui.QPolygonF()
            for nx, ny in pts:
                mapped = _pip_norm_to_pos(nx, ny, parts)
                if mapped is None:
                    polygon = QtGui.QPolygonF()
                    break
                polygon.append(QtCore.QPointF(mapped[0], mapped[1]))
            if polygon.isEmpty():
                continue
            tone = (
                SUCCESS
                if str(getattr(zone, "kind", "forbid")).strip().lower() == "allow"
                else DANGER
            )
            painter.save()
            brush = QtGui.QColor(tone)
            brush.setAlpha(48)
            painter.setBrush(brush)
            painter.setPen(QtGui.QPen(QtGui.QColor(tone), 1.6))
            painter.drawPolygon(polygon)
            painter.restore()

    def _edge_state(self, edge) -> tuple[bool, int]:
        """返回 (是否人工禁用, 失败惩罚次数)。"""
        disabled = False
        if self.edge_disabled_predicate is not None:
            try:
                disabled = bool(self.edge_disabled_predicate(edge))
            except Exception:
                disabled = False
        failures = 0
        if self.penalty_provider is not None:
            try:
                values = self.penalty_provider() or {}
                failures = int(values.get(edge_key(edge), 0) or 0)
            except Exception:
                failures = 0
        return disabled, max(0, failures)

    def _active_route_keys(self) -> set[tuple]:
        snapshot = self._snapshot
        if snapshot is None or snapshot.route is None:
            return set()
        keys: set[tuple] = set()
        for step in getattr(snapshot.route, "steps", ()) or ():
            try:
                keys.add(edge_key(step))
            except Exception:
                continue
        return keys

    def _visible_edges(self, compiled: CompiledMap | None) -> list:
        """当前预设 + 动作开关过滤后的可见边（活动路线边始终保留）。"""
        if compiled is None:
            return []
        route_keys = self._active_route_keys()
        current_plat = (
            self._snapshot.world.plat_id
            if self._snapshot is not None
            else None
        )
        result = []
        for edge in compiled.edges:
            key = edge_key(edge)
            if key in route_keys:
                result.append(edge)
                continue
            if not self._action_visible.get(edge.action, True):
                continue
            if self.view_mode == "simple":
                continue
            result.append(edge)
        return result

    def _edge_geometry(
        self, edges: list, sx, sy
    ) -> list[tuple[object, float, float, float, float]]:
        """返回 (edge, 屏幕起点x, 起点y, 终点x, 终点y)；保持原始直线画法不偏移。"""
        return [
            (edge, sx(edge.src_x), sy(edge.src_y), sx(edge.dst_x), sy(edge.dst_y))
            for edge in edges
        ]

    def _edge_at(self, pos: QtCore.QPointF) -> tuple | None:
        """找离鼠标最近的可见边（屏幕距离 ≤ 8px）；被过滤隐藏的边不可误点。"""
        if self._compiled is None:
            return None
        sx, sy, _ = self._transform(self.width(), self.height())
        edges = self._visible_edges(self._compiled)
        geometry = self._edge_geometry(edges, sx, sy)
        best: tuple[float, tuple] | None = None
        for edge, x1, y1, x2, y2 in geometry:
            distance = _point_segment_distance(pos.x(), pos.y(), x1, y1, x2, y2)
            if distance <= 8.0 and (best is None or distance < best[0]):
                best = (distance, edge_key(edge))
        return None if best is None else best[1]

    def edge_info_text(self, edge) -> str:
        """悬停 Tooltip 文本：动作/平台/代价/静态性/禁用与失败惩罚。"""
        if edge is None:
            return ""
        action = action_label(getattr(edge, "action", ""))
        src = getattr(edge, "src_plat_id", None)
        dst = getattr(edge, "dst_plat_id", None)
        rope = getattr(edge, "rope_id", None)
        cost = float(getattr(edge, "cost", 0.0) or 0.0)
        static = "静态" if bool(getattr(edge, "is_static", True)) else "惯性"
        disabled, failures = self._edge_state(edge)
        if disabled:
            status = "已人工禁用"
        elif failures > 0:
            status = f"失败惩罚 x{failures}"
        else:
            status = "正常"
        rope_text = f" · 绳梯 R{rope}" if rope is not None else ""
        return (
            f"动作：{action}\n"
            f"平台：{src if src is not None else '—'} → {dst if dst is not None else '—'}{rope_text}\n"
            f"代价：{cost:.1f} · {static}\n"
            f"状态：{status}"
        )

    def set_state(
        self,
        snapshot: UIStateSnapshot | None,
        topology: PlatformMap | None,
        compiled: CompiledMap | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._topology = topology
        self._compiled = compiled
        if snapshot is not None:
            new_map_id = snapshot.map_id
            if (
                self._minimap_pip_map_id is not None
                and self._minimap_pip_map_id != new_map_id
            ):
                # 切图保护：立即清空旧图小地图，避免新图首帧前保留上一张图的残影。
                self._reset_minimap_pip("等待实时画面…")
            compiled_name = ""
            if (
                compiled is not None
                and new_map_id is not None
                and getattr(compiled, "map_id", None) == new_map_id
            ):
                compiled_name = str(getattr(compiled, "map_name", "") or "")
            self._set_minimap_pip_map(new_map_id, name=compiled_name)
        world = snapshot.world if snapshot is not None else None
        self.missing_platform = bool(
            world is not None and world.plat_id is None and world.rope_id is None
        )
        self.update()

    # ---- 坐标变换 -------------------------------------------------------

    def _bounds(self) -> tuple[float, float, float, float]:
        xs: list[float] = []
        ys: list[float] = []
        for source in (self._topology, self._compiled):
            if source is None:
                continue
            for platform in source.platforms:
                xs.extend((platform.x_min, platform.x_max))
                ys.extend((platform.y_min, platform.y_max))
            for rope in source.ropes:
                xs.append(rope.x)
                ys.extend((rope.y_top, rope.y_bottom))
        if self._compiled is not None:
            for edge in self._compiled.edges:
                xs.extend((edge.src_x, edge.dst_x))
                ys.extend((edge.src_y, edge.dst_y))
        snapshot = self._snapshot
        if snapshot is not None:
            world = snapshot.world
            if snapshot.ready or world.wx != 0.0 or world.wy != 0.0:
                xs.extend((world.wx, world.eff_x))
                ys.append(world.wy)
        if not xs or not ys:
            return -500.0, -500.0, 500.0, 500.0
        return min(xs), min(ys), max(xs), max(ys)

    def _transform(self, width: int, height: int):
        x_min, y_min, x_max, y_max = self._bounds()
        pad = 24.0
        span_x = max(x_max - x_min, 1.0)
        span_y = max(y_max - y_min, 1.0)
        scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        scale *= self._zoom
        # 以画布中心为锚点；zoom=1 / pan=0 时与「自动撑满」完全等价。
        offset_x = width / 2 - ((x_min + x_max) / 2 + self._pan_x) * scale
        offset_y = height / 2 - ((y_min + y_max) / 2 + self._pan_y) * scale
        return (
            lambda x: offset_x + x * scale,
            lambda y: offset_y + y * scale,
            scale,
        )

    # ---- 交互（仅影响视图，不触碰引擎） -----------------------------------

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802 - Qt 命名
        metrics = self._minimap_pip_metrics()
        if metrics is not None and metrics[0].contains(event.position()):
            # 鼠标落在小地图浮窗内：拦截滚轮，不缩放底层拓扑画布。
            event.accept()
            return
        step = 1.2 if event.angleDelta().y() > 0 else 1.0 / 1.2
        self._zoom = min(40.0, max(1.0, self._zoom * step))
        self.update()

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:  # noqa: N802 - Qt 命名
        """右键菜单：添加航点 / 切换禁用边 / 复位视图。"""
        metrics = self._minimap_pip_metrics()
        if metrics is not None and metrics[0].contains(event.pos()):
            # 浮窗内右键不触发拓扑编辑菜单（避免误在世界坐标下落航点/禁边）。
            event.accept()
            return
        menu = QtWidgets.QMenu(self)
        wx, wy = self._world_at(event.pos())
        add_action = menu.addAction(f"添加航点（x={wx:.0f}, y={wy:.0f}）")
        delete_action = menu.addAction(f"删除最近航点（x={wx:.0f}, y={wy:.0f}）")
        edge = self._edge_at(event.pos())
        toggle_action = None
        if edge is not None and self.on_toggle_edge is not None:
            edge_obj = self._edge_by_key(edge)
            disabled = self._edge_state(edge_obj)[0] if edge_obj is not None else False
            label = "恢复该边" if disabled else "禁用该边"
            toggle_action = menu.addAction(
                f"{label} {action_label(edge[0])} 平台 {edge[1]}→{edge[2]}"
            )
        reset_action = menu.addAction("复位视图")
        chosen = menu.exec(event.globalPos())
        if chosen is add_action and self.on_add_waypoint is not None:
            self.on_add_waypoint(wx, wy, self._platform_at(wx, wy))
        elif chosen is delete_action and self.on_delete_waypoint is not None:
            self.on_delete_waypoint(wx, wy)
        elif toggle_action is not None and chosen is toggle_action and self.on_toggle_edge is not None:
            self.on_toggle_edge(edge)
        elif chosen is reset_action:
            self._zoom = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self.update()

    def _world_at(self, pos: QtCore.QPointF) -> tuple[float, float]:
        sx, sy, scale = self._transform(self.width(), self.height())
        scale = scale if scale else 1.0
        return (pos.x() - sx(0.0)) / scale, (pos.y() - sy(0.0)) / scale

    def _platform_at(self, wx: float, wy: float) -> int | None:
        """按世界坐标找脚下平台（容差 60px，优先表面最接近的）。"""
        source = self._compiled or self._topology
        if source is None:
            return None
        best: tuple[float, int] | None = None
        for platform in source.platforms:
            if not (platform.x_min - 8.0 <= wx <= platform.x_max + 8.0):
                continue
            delta = abs(platform.surface_y_at(wx) - wy)
            if delta <= 60.0 and (best is None or delta < best[0]):
                best = (delta, platform.plat_id)
        return None if best is None else best[1]

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        if self._drag is not None:
            _, _, scale = self._transform(self.width(), self.height())
            delta = event.position() - self._drag
            self._drag = event.position()
            self._pan_x -= delta.x() / scale
            self._pan_y -= delta.y() / scale
            self.update()
            return
        pos = event.position()
        hovered = self._edge_at(pos)
        if hovered != self._hover_edge:
            self._hover_edge = hovered
            if hovered is not None:
                edge = self._edge_by_key(hovered)
                if edge is not None:
                    QtWidgets.QToolTip.showText(
                        event.globalPosition().toPoint(), self.edge_info_text(edge), self
                    )
            else:
                QtWidgets.QToolTip.hideText()
            self.update()
        self._hover_pos = pos

    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802 - Qt 命名
        self._hover_edge = None
        self._hover_pos = None
        QtWidgets.QToolTip.hideText()
        self.update()
        super().leaveEvent(event)

    def _edge_by_key(self, key: tuple):
        if self._compiled is None:
            return None
        for edge in self._compiled.edges:
            if edge_key(edge) == key:
                return edge
        return None

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        metrics = self._minimap_pip_metrics()
        if metrics is not None and metrics[0].contains(event.position()):
            # 浮窗内按下：整块拦截（不启动底层拖拽）；左键点标题条切换折叠/展开。
            if (
                event.button() == QtCore.Qt.LeftButton
                and metrics[2] is not None
                and metrics[2].contains(event.position())
            ):
                self._minimap_collapsed = not self._minimap_collapsed
                self._drag = None
                self.update()
            return
        if event.button() == QtCore.Qt.LeftButton:
            pos = event.position()
            for rect, mode in self._mode_rects:
                if rect.contains(pos):
                    self.set_view_mode(mode)
                    return
            for rect, action in self._legend_rects:
                if rect.contains(pos):
                    self.toggle_action_visible(action)
                    return
            for rect, action in self._view_btn_rects:
                if rect.contains(pos):
                    if action == "legend_toggle":
                        self._legend_collapsed = not self._legend_collapsed
                        self._hover_edge = None
                        self.update()
                    elif action == "minimap":
                        self.toggle_minimap_pip()
                        return
                    elif action == "combat_intent":
                        self.toggle_combat_intent()
                        return
                    elif action == "reset":
                        self._zoom = 1.0
                        self._pan_x = 0.0
                        self._pan_y = 0.0
                        self.update()
                    return
            self._drag = pos
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        self._drag = None

    # ---- 绘制 -----------------------------------------------------------

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt 命名
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), _BG)
        width, height = self.width(), self.height()
        sx, sy, scale = self._transform(width, height)

        snapshot = self._snapshot
        compiled = self._compiled
        # 有编译产物时以编译产物为准（平台集合与第 2 层一致，额外带 role）。
        source = compiled if compiled is not None else self._topology
        if source is None:
            painter.setPen(_MUTED)
            painter.setFont(theme_font(10))
            text = "等待地图数据…" if snapshot is None else f"地图 ID={snapshot.map_id} 暂无拓扑"
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, text)
            self._paint_minimap_pip(painter)
            self._paint_missing_border(painter)
            self._paint_view_controls(painter)
            painter.end()
            return

        world = snapshot.world if snapshot is not None else None
        current_plat = world.plat_id if world is not None else None
        current_rope = world.rope_id if world is not None else None
        label_font = theme_font(8, mono=True)

        # 平台（被剔除的装饰物灰显；当前所在平台加柔光高亮）：恢复原有画法
        for platform in source.platforms:
            decor = getattr(platform, "role", "main") != "main"
            current = platform.plat_id == current_plat
            color = _PLATFORM_CURRENT if current else (_DECOR if decor else _PLATFORM)
            if current:
                glow = QtGui.QColor(_PLATFORM_CURRENT)
                glow.setAlpha(70)
                painter.setPen(
                    QtGui.QPen(glow, 9.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
                )
                for x1, y1, x2, y2 in platform.segments:
                    painter.drawLine(QtCore.QPointF(sx(x1), sy(y1)), QtCore.QPointF(sx(x2), sy(y2)))
            painter.setPen(
                QtGui.QPen(color, 3.0 if current else 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
            )
            for x1, y1, x2, y2 in platform.segments:
                painter.drawLine(QtCore.QPointF(sx(x1), sy(y1)), QtCore.QPointF(sx(x2), sy(y2)))
            if platform.width * scale >= 24:
                painter.setFont(label_font)
                painter.setPen(_PLATFORM_CURRENT if current else (_DECOR if decor else _MUTED))
                painter.drawText(
                    QtCore.QPointF(sx((platform.x_min + platform.x_max) / 2) - 8, sy(platform.y_min) - 4),
                    f"P{platform.plat_id}{' 装饰' if decor else ''}",
                )

        # 绳子 / 梯子：按 WZ is_ladder 区分画法（梯子画双轨+横档，绳子画单线+端点横杠）
        for rope in source.ropes:
            current = rope.rope_id == current_rope
            is_ladder = bool(getattr(rope, "is_ladder", False))
            x = sx(rope.x)
            y_top = sy(rope.y_top)
            y_bottom = sy(rope.y_bottom)
            if is_ladder:
                color = _LADDER_CURRENT if current else _LADDER
                rail_half = 4.0
                rail_width = 2.6 if current else 1.8
                painter.setPen(QtGui.QPen(color, rail_width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
                painter.drawLine(QtCore.QPointF(x - rail_half, y_top), QtCore.QPointF(x - rail_half, y_bottom))
                painter.drawLine(QtCore.QPointF(x + rail_half, y_top), QtCore.QPointF(x + rail_half, y_bottom))
                height_px = abs(y_bottom - y_top)
                rung_count = max(2, int(height_px / 11.0) + 1)
                painter.setPen(QtGui.QPen(color, 1.2 if not current else 1.6))
                for index in range(rung_count):
                    ratio = 0.0 if rung_count <= 1 else index / float(rung_count - 1)
                    yy = y_top + (y_bottom - y_top) * ratio
                    painter.drawLine(QtCore.QPointF(x - rail_half, yy), QtCore.QPointF(x + rail_half, yy))
            else:
                color = _ROPE_CURRENT if current else _ROPE
                painter.setPen(QtGui.QPen(color, 3.5 if current else 1.6))
                painter.drawLine(QtCore.QPointF(x, y_top), QtCore.QPointF(x, y_bottom))
                painter.drawLine(QtCore.QPointF(x - 4, y_top), QtCore.QPointF(x + 4, y_top))
                painter.drawLine(QtCore.QPointF(x - 4, y_bottom), QtCore.QPointF(x + 4, y_bottom))
            painter.setFont(label_font)
            painter.setPen(color)
            label = f"梯{rope.rope_id}" if is_ladder else f"绳{rope.rope_id}"
            painter.drawText(QtCore.QPointF(x + 5, y_top + 10), label)

        # 编译产物：六类有向边 + 起跳区间
        edge_counts = None
        if compiled is not None:
            edge_counts = self._paint_edges(painter, compiled, sx, sy)

        # 战斗意图叠加层（世界坐标）：画在边之后、图例/浮窗/胶囊之前，避免遮挡这些 UI。
        if (
            self.show_combat_intent
            and snapshot is not None
            and world is not None
            and (snapshot.ready or world.wx != 0.0 or world.wy != 0.0)
        ):
            self._paint_combat_intent_world(
                painter, snapshot, world, source, current_plat, sx, sy, scale
            )
        if edge_counts is not None:
            self._paint_legend(painter, edge_counts)

        if world is not None and (snapshot.ready or world.wx != 0.0 or world.wy != 0.0):
            px, py = sx(world.wx), sy(world.wy)
            # eff_x 延迟补偿线
            if abs(world.eff_x - world.wx) > 0.5:
                painter.setPen(QtGui.QPen(_EFF_X, 1.4, QtCore.Qt.DashLine))
                painter.drawLine(QtCore.QPointF(sx(world.eff_x), py - 16), QtCore.QPointF(sx(world.eff_x), py + 16))
                painter.setFont(label_font)
                painter.drawText(QtCore.QPointF(sx(world.eff_x) + 3, py - 18), "eff_x")
            # 速度矢量（0.25s 外推）
            speed_px = math.hypot(world.vx, world.vy) * scale * 0.25
            if speed_px >= 4.0:
                ex = sx(world.wx + world.vx * 0.25)
                ey = sy(world.wy + world.vy * 0.25)
                painter.setPen(QtGui.QPen(_VELOCITY, 2.0))
                painter.drawLine(QtCore.QPointF(px, py), QtCore.QPointF(ex, ey))
                angle = math.atan2(ey - py, ex - px)
                for delta in (math.radians(150), math.radians(-150)):
                    painter.drawLine(
                        QtCore.QPointF(ex, ey),
                        QtCore.QPointF(ex + 8 * math.cos(angle + delta), ey + 8 * math.sin(angle + delta)),
                    )
            # 角色点（外层柔光光晕 + 实心圆点，方便在大图里一眼定位）
            halo = QtGui.QColor(_PLAYER)
            halo.setAlpha(78)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(QtCore.QPointF(px, py), 13.0, 13.0)
            painter.setPen(QtGui.QPen(_WHITE, 1.5))
            painter.setBrush(_PLAYER)
            painter.drawEllipse(QtCore.QPointF(px, py), 5.0, 5.0)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(_TEXT)
            painter.setFont(theme_font(8, mono=True))
            painter.drawText(QtCore.QPointF(px + 8, py - 6), f"({world.wx:.0f},{world.wy:.0f})")

        self._paint_minimap_pip(painter)
        self._paint_missing_border(painter)
        self._paint_view_controls(painter)
        painter.end()

    def _paint_combat_intent_world(
        self,
        painter: QtGui.QPainter,
        snapshot: UIStateSnapshot,
        world,
        source,
        current_plat,
        sx,
        sy,
        scale: float,
    ) -> None:
        """拓扑画布战斗意图叠加层（全部世界坐标，只读快照数据）。

        坐标系口径：
        - 怪物散点：世界坐标 ``wx_m = world.wx + dx``、``wy_m = world.wy - dy``（dy 向上为正）；
        - ``aoe_stand_x`` 为采集帧屏幕 x，借助怪物 ``cx - dx`` 反推角色屏幕锚点后换算世界 x；
        - 贴边禁战边距与 ``Combat._knockback_safe_margin`` 同口径：
          ``margin = min(edge_knockback_margin_px, platform.width / 2)``。
        """
        painter.save()
        combat = snapshot.combat if isinstance(snapshot.combat, dict) else {}
        ranges = combat.get("ranges")
        ranges = ranges if isinstance(ranges, dict) else {}
        reach = ranges.get("reach") if isinstance(ranges.get("reach"), dict) else combat.get("reach")
        chase = ranges.get("chase") if isinstance(ranges.get("chase"), dict) else {}
        cluster = ranges.get("cluster") if isinstance(ranges.get("cluster"), dict) else {}
        intent_kind = _combat_intent_kind(combat)
        edge_active = bool(combat.get("edge_guard_active"))
        try:
            margin_cfg = float(
                ranges.get("edge_knockback_margin_px", combat.get("edge_knockback_margin_px", 0.0))
                or 0.0
            )
        except (TypeError, ValueError):
            margin_cfg = 0.0
        try:
            wx, wy = float(world.wx), float(world.wy)
        except (TypeError, ValueError):
            painter.restore()
            return

        plat = None
        if current_plat is not None:
            for candidate in getattr(source, "platforms", ()) or ():
                if candidate.plat_id == current_plat:
                    plat = candidate
                    break

        def _surface_y(platform, x: float) -> float:
            fn = getattr(platform, "surface_y_at", None)
            if callable(fn):
                try:
                    return float(fn(float(x)))
                except Exception:
                    pass
            return float(getattr(platform, "y_min", 0.0))

        # 1) 当前平台贴边禁战区（左右两端各一段红带；贴边拒战激活时加深并标注）。
        if plat is not None and margin_cfg > 0.0:
            try:
                p_lo, p_hi = float(plat.x_min), float(plat.x_max)
                p_width = max(0.0, p_hi - p_lo)
                margin = min(margin_cfg, p_width * 0.5)
            except (TypeError, ValueError):
                margin = 0.0
            if margin > 0.0:
                fill = QtGui.QColor(_INTENT_EDGE)
                fill.setAlpha(70 if edge_active else 38)
                border = QtGui.QColor(_INTENT_EDGE)
                border.setAlpha(230 if edge_active else 140)
                painter.save()
                painter.setBrush(fill)
                painter.setPen(QtGui.QPen(border, 1.6 if edge_active else 1.0))
                for bx0, bx1 in ((p_lo, p_lo + margin), (p_hi - margin, p_hi)):
                    y0 = _surface_y(plat, bx0)
                    y1 = _surface_y(plat, bx1)
                    top = sy(min(y0, y1)) - 4.0
                    bottom = sy(max(y0, y1)) + 10.0
                    rect = QtCore.QRectF(
                        sx(bx0),
                        top,
                        max(1.0, (bx1 - bx0) * scale),
                        max(8.0, bottom - top),
                    )
                    painter.drawRect(rect)
                painter.restore()
                if edge_active and (p_lo <= wx <= p_hi):
                    near_left = abs(wx - p_lo) <= abs(p_hi - wx)
                    band_x = p_lo + margin * 0.5 if near_left else p_hi - margin * 0.5
                    band_y = _surface_y(plat, band_x)
                    _paint_intent_chip(
                        painter,
                        sx(band_x) - 28.0,
                        sy(band_y) - 30.0,
                        "贴边禁战",
                        _INTENT_EDGE,
                        font_size=8,
                    )

        # 2) 技能攻击范围框（世界坐标；朝向未知时左右对称）。
        if isinstance(reach, dict) and reach:
            try:
                reach_x = float(reach.get("reach_x", 0.0) or 0.0)
                behind_x = float(reach.get("behind_x", 0.0) or 0.0)
                up = float(reach.get("up", 0.0) or 0.0)
                down = float(reach.get("down", 0.0) or 0.0)
            except (TypeError, ValueError):
                reach_x = behind_x = up = down = 0.0
            if max(reach_x, behind_x) > 0.0 and (up > 0.0 or down > 0.0):
                facing = ""
                for item in world.monsters or ():
                    if isinstance(item, dict) and str(item.get("facing") or "") in ("left", "right"):
                        facing = str(item.get("facing"))
                        break
                if facing == "left":
                    left_x, right_x = wx - reach_x, wx + behind_x
                elif facing == "right":
                    left_x, right_x = wx - behind_x, wx + reach_x
                else:
                    half = max(reach_x, behind_x)
                    left_x, right_x = wx - half, wx + half
                rect = QtCore.QRectF(
                    sx(left_x),
                    sy(wy - up),
                    max(1.0, (right_x - left_x) * scale),
                    max(1.0, (up + down) * scale),
                )
                painter.save()
                fill = QtGui.QColor(_ATTACK_RANGE)
                fill.setAlpha(16)
                painter.setBrush(fill)
                painter.setPen(QtGui.QPen(_ATTACK_RANGE, 1.2, QtCore.Qt.DashLine))
                painter.drawRect(rect)
                painter.restore()

        # 3) 水平追击范围框（淡橙细虚线，带四角刻度）。
        if isinstance(chase, dict) and chase:
            try:
                chase_x = float(chase.get("range_x", 0.0) or 0.0)
                dy_min = float(chase.get("dy_min", 0.0) or 0.0)
                dy_max = float(chase.get("dy_max", 0.0) or 0.0)
            except (TypeError, ValueError):
                chase_x, dy_min, dy_max = 0.0, 0.0, 0.0
            if chase_x > 0.0 and dy_max > dy_min:
                rect = QtCore.QRectF(
                    sx(wx - chase_x),
                    sy(wy - dy_max),
                    max(1.0, (2.0 * chase_x) * scale),
                    max(1.0, (dy_max - dy_min) * scale),
                )
                painter.save()
                fill = QtGui.QColor(_INTENT_CHASE)
                fill.setAlpha(12)
                painter.setBrush(fill)
                painter.setPen(QtGui.QPen(_INTENT_CHASE, 1.1, QtCore.Qt.DotLine))
                painter.drawRect(rect)
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(_INTENT_CHASE, 1.8))
                tick = min(7.0, max(3.0, rect.width() * 0.12))
                for cx0, cy0, sign_x, sign_y in (
                    (rect.left(), rect.top(), 1.0, 1.0),
                    (rect.right(), rect.top(), -1.0, 1.0),
                    (rect.left(), rect.bottom(), 1.0, -1.0),
                    (rect.right(), rect.bottom(), -1.0, -1.0),
                ):
                    painter.drawLine(QtCore.QPointF(cx0, cy0), QtCore.QPointF(cx0 + sign_x * tick, cy0))
                    painter.drawLine(QtCore.QPointF(cx0, cy0), QtCore.QPointF(cx0, cy0 + sign_y * tick))
                painter.restore()

        # 4) 怪物散点（排除 no_player_anchor 占位）与锁定目标。
        try:
            raw_target = combat.get("target_track_id")
            target_id = int(raw_target) if raw_target is not None else None
        except (TypeError, ValueError):
            target_id = None
        target_point: tuple[float, float, bool] | None = None
        scattered: list[tuple[float, float, bool, bool, int]] = []
        for item in world.monsters or ():
            if not isinstance(item, dict):
                continue
            if str(item.get("gate_reason") or "") == "no_player_anchor":
                continue
            dx_raw, dy_raw = item.get("dx"), item.get("dy")
            if dx_raw is None or dy_raw is None:
                continue
            try:
                dx, dy = float(dx_raw), float(dy_raw)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(dx) and math.isfinite(dy)):
                continue
            try:
                tid = int(item.get("track_id", 0) or 0)
            except (TypeError, ValueError):
                tid = 0
            point = (wx + dx, wy - dy)
            is_guard = bool(item.get("is_guard"))
            scattered.append((point[0], point[1], bool(item.get("attackable")), is_guard, tid))
            if target_id is not None and tid == target_id:
                if target_point is None or is_guard or not target_point[2]:
                    target_point = (point[0], point[1], is_guard)
        if scattered:
            painter.save()
            for mx_w, my_w, attackable, is_guard, _tid in scattered:
                px, py = sx(mx_w), sy(my_w)
                if is_guard:
                    color = _GUARD_COLOR
                    painter.setPen(QtGui.QPen(qcolor(SHADOW, 0.7), 1.6))
                    painter.setBrush(color)
                    size = 4.5
                    painter.drawPolygon(
                        QtGui.QPolygonF(
                            [
                                QtCore.QPointF(px, py - size),
                                QtCore.QPointF(px + size, py),
                                QtCore.QPointF(px, py + size),
                                QtCore.QPointF(px - size, py),
                            ]
                        )
                    )
                else:
                    color = QtGui.QColor(_MONSTER_USABLE if attackable else _MONSTER_BRIDGED)
                    if not attackable:
                        color.setAlpha(170)
                    size = 3.2 if attackable else 2.4
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(color)
                    painter.drawEllipse(QtCore.QPointF(px, py), size, size)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.restore()

        # 5) 锁定目标高亮圆环 + 角色连线 + 标签。
        if target_point is not None:
            try:
                tx, ty = sx(target_point[0]), sy(target_point[1])
                target_guard = bool(target_point[2])
                color, width, style = _intent_line_style(intent_kind, is_guard=target_guard)
                start = QtCore.QPointF(sx(wx), sy(wy))
                end = QtCore.QPointF(tx, ty)
                _paint_intent_arrow(painter, start, end, color, width, style)
                painter.save()
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(qcolor(SHADOW, 0.72), 4.4))
                painter.drawEllipse(end, 9.0, 9.0)
                painter.setPen(QtGui.QPen(color, 2.2))
                painter.drawEllipse(end, 9.0, 9.0)
                painter.restore()
                skill_name = str(combat.get("skill") or "")
                if not skill_name and isinstance(reach, dict):
                    skill_name = str(reach.get("skill") or "")
                label = _intent_lock_label(intent_kind, skill_name, is_guard=target_guard)
                if label:
                    _paint_intent_chip(painter, tx + 11.0, max(4.0, ty - 26.0), label, color)
            except (TypeError, ValueError):
                pass

        # 6) 聚怪/AoE 站位旗标（cluster_world_x 优先；否则由 aoe_stand_x 反推世界 x）。
        stand_world_x: float | None = None
        stand_is_cluster = False
        raw_cluster_x = combat.get("cluster_world_x")
        if raw_cluster_x is not None:
            try:
                stand_world_x = float(raw_cluster_x)
                stand_is_cluster = True
            except (TypeError, ValueError):
                stand_world_x = None
        if stand_world_x is None and combat.get("aoe_stand_x") is not None:
            try:
                stand_screen_x = float(combat.get("aoe_stand_x"))
                player_cx = None
                for item in world.monsters or ():
                    if not isinstance(item, dict):
                        continue
                    if item.get("cx") is None or item.get("dx") is None:
                        continue
                    player_cx = float(item["cx"]) - float(item["dx"])
                    break
                if player_cx is not None:
                    stand_world_x = wx + (stand_screen_x - player_cx)
            except (TypeError, ValueError):
                stand_world_x = None
        if stand_world_x is not None:
            try:
                if plat is not None and float(plat.x_min) <= stand_world_x <= float(plat.x_max):
                    base_world_y = _surface_y(plat, stand_world_x)
                else:
                    base_world_y = wy
                flag_x = sx(stand_world_x)
                base_y = sy(base_world_y)
                top_y = max(6.0, base_y - 46.0)
                stand_color = _INTENT_CLUSTER if stand_is_cluster else _INTENT_STAND
                painter.save()
                painter.setPen(QtGui.QPen(stand_color, 1.5, QtCore.Qt.DashLine))
                painter.drawLine(QtCore.QPointF(flag_x, top_y), QtCore.QPointF(flag_x, base_y))
                painter.setBrush(stand_color)
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawPolygon(
                    QtGui.QPolygonF(
                        [
                            QtCore.QPointF(flag_x, top_y),
                            QtCore.QPointF(flag_x + 11.0, top_y + 5.0),
                            QtCore.QPointF(flag_x, top_y + 10.0),
                        ]
                    )
                )
                painter.restore()
                _paint_intent_chip(
                    painter,
                    flag_x + 13.0,
                    max(4.0, top_y - 2.0),
                    "聚怪位" if stand_is_cluster else "AoE站位",
                    stand_color,
                )
            except (TypeError, ValueError):
                pass
        painter.restore()

    def _paint_edges(
        self, painter: QtGui.QPainter, compiled: CompiledMap, sx, sy
    ) -> dict[str, int]:
        """按当前预设/动作开关绘制可见边；活动路线高亮、禁用/惩罚边区分、悬停高亮。"""
        counts: dict[str, int] = {}
        for edge in compiled.edges:
            counts[edge.action] = counts.get(edge.action, 0) + 1
        route_keys = self._active_route_keys()
        has_route = bool(route_keys)
        hover = self._hover_edge
        current_plat = (
            self._snapshot.world.plat_id if self._snapshot is not None else None
        )
        visible = self._visible_edges(compiled)
        geometry = self._edge_geometry(visible, sx, sy)
        for edge, x1, y1, x2, y2 in geometry:
            key = edge_key(edge)
            if key in route_keys:
                # 活动路线统一在最后用高亮线条覆盖绘制。
                continue
            disabled, failures = self._edge_state(edge)
            color = QtGui.QColor(_EDGE_COLORS.get(edge.action, _MUTED))
            width = 1.2
            style = QtCore.Qt.SolidLine
            if disabled:
                color = QtGui.QColor(_EDGE_DISABLED)
                style = QtCore.Qt.DashLine
                width = 1.3
            elif failures > 0:
                color = QtGui.QColor(_EDGE_PUNISHED)
                width = 1.8 + min(failures, 3) * 0.25
            if hover is not None and key == hover:
                color = color.lighter(135)
                width = max(width + 1.2, 2.8)
            elif hover is not None:
                color.setAlpha(80)
            elif has_route and self.view_mode != "all":
                color.setAlpha(76)
            elif has_route and self.view_mode == "all":
                # 全图模式下轻微降低非悬停、非活动路线边的透明度，让路线/当前平台更突出。
                color.setAlpha(168)
            chain = getattr(edge, "chain", ()) or ()
            arrow_x, arrow_y = x1, y1
            if edge.action == "ROPE_CHAIN" and chain:
                # 绳链侧跳按真实执行路径画在绳子上：沿绳段实线，空中段虚线。
                segments: list[tuple[tuple[float, float], tuple[float, float], bool]] = []
                prev = (float(edge.src_x), float(edge.src_y))
                for stage in chain:
                    catch = (float(stage.x), float(stage.catch_y))
                    launch = (float(stage.x), float(stage.launch_y))
                    segments.append((prev, catch, False))
                    segments.append((catch, launch, True))
                    prev = launch
                segments.append((prev, (float(edge.dst_x), float(edge.dst_y)), False))
                last_x1, last_y1 = sx(prev[0]), sy(prev[1])
                last_x2, last_y2 = sx(edge.dst_x), sy(edge.dst_y)
                for p0, p1, on_rope in segments:
                    px0, py0 = sx(p0[0]), sy(p0[1])
                    px1, py1 = sx(p1[0]), sy(p1[1])
                    if math.hypot(px1 - px0, py1 - py0) < 0.5:
                        continue
                    pen = QtGui.QPen(color, 2.2 if on_rope else 1.3)
                    if not on_rope or style == QtCore.Qt.DashLine:
                        pen.setStyle(QtCore.Qt.DashLine)
                    painter.setPen(pen)
                    painter.drawLine(QtCore.QPointF(px0, py0), QtCore.QPointF(px1, py1))
                painter.setPen(QtGui.QPen(color, 1.0))
                for stage in chain:
                    for px, py in ((sx(stage.x), sy(stage.catch_y)), (sx(stage.x), sy(stage.launch_y))):
                        painter.drawEllipse(QtCore.QPointF(px, py), 2.2, 2.2)
                x1, y1, x2, y2 = last_x1, last_y1, last_x2, last_y2
            else:
                pen = QtGui.QPen(color, width, style)
                painter.setPen(pen)
                # TELEPORT 拓扑边只表示垂直向上瞬移，直接画竖直箭头；
                # 水平瞬移属于同平台走动时的机会动作，不进入拓扑图。
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                arrow_x, arrow_y = x1, y1
            if math.hypot(x2 - arrow_x, y2 - arrow_y) >= 6.0:
                angle = math.atan2(y2 - arrow_y, x2 - arrow_x)
                for delta in (math.radians(155), math.radians(-155)):
                    painter.drawLine(
                        QtCore.QPointF(x2, y2),
                        QtCore.QPointF(x2 + 7 * math.cos(angle + delta), y2 + 7 * math.sin(angle + delta)),
                    )
            # 起跳区间粗线段：恢复原有画法（可见边总是绘制粗线段）。
            src = compiled.platform(edge.src_plat_id)
            if src is not None and edge.takeoff_range is not None:
                low, high = edge.takeoff_range
                painter.setPen(QtGui.QPen(color, 3.2, style))
                painter.drawLine(
                    QtCore.QPointF(sx(low), sy(src.surface_y_at(low))),
                    QtCore.QPointF(sx(high), sy(src.surface_y_at(high))),
                )
        # 活动路线高亮：流向线 + 步骤序号 1→2→3，压在底图与其他边之上。
        snapshot = self._snapshot
        route = None if snapshot is None else snapshot.route
        if route is not None:
            steps = list(getattr(route, "steps", ()) or ())
            for index, step in enumerate(steps, start=1):
                x1, y1 = sx(float(step.src_x)), sy(float(step.src_y))
                x2, y2 = sx(float(step.dst_x)), sy(float(step.dst_y))
                if math.hypot(x2 - x1, y2 - y1) < 1.0:
                    continue
                shadow = QtGui.QPen(qcolor(SHADOW, 0.75), 5.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
                painter.setPen(shadow)
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                painter.setPen(QtGui.QPen(_ROUTE_ACTIVE, 3.2, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
                painter.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
                angle = math.atan2(y2 - y1, x2 - x1)
                for delta in (math.radians(155), math.radians(-155)):
                    painter.drawLine(
                        QtCore.QPointF(x2, y2),
                        QtCore.QPointF(x2 + 9 * math.cos(angle + delta), y2 + 9 * math.sin(angle + delta)),
                    )
                mid = QtCore.QPointF((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                painter.setBrush(qcolor(OVERLAY_BG, 0.90))
                painter.setPen(QtGui.QPen(_ROUTE_ACTIVE, 1.5))
                painter.drawEllipse(mid, 9.0, 9.0)
                painter.setPen(_ROUTE_ACTIVE)
                painter.setFont(theme_font(8, mono=True, bold=True))
                painter.drawText(
                    QtCore.QRectF(mid.x() - 9.0, mid.y() - 9.0, 18.0, 18.0),
                    QtCore.Qt.AlignCenter,
                    str(index),
                )
                painter.setBrush(QtCore.Qt.NoBrush)
        return counts

    def _paint_legend(self, painter: QtGui.QPainter, counts: dict[str, int]) -> None:
        """左上预设切换 + 右上可折叠动作图例（隐藏项灰显）。"""
        self._mode_rects = []
        self._legend_rects = []
        self._legend_box = None
        painter.setFont(theme_font(8, mono=True))
        metrics = painter.fontMetrics()
        modes = (("simple", "精简"), ("all", "全图"))
        x = 12.0
        y0 = 10.0
        btn_h = 22.0
        for mode, label in modes:
            width = metrics.horizontalAdvance(label) + 18.0
            rect = QtCore.QRectF(x, y0, width, btn_h)
            active = self.view_mode == mode
            bg = QtGui.QColor(_ACCENT)
            bg.setAlpha(76 if active else 24)
            painter.setBrush(bg)
            painter.setPen(QtGui.QPen(_ACCENT if active else _OVERLAY_BORDER, 1.0))
            painter.drawRoundedRect(rect, 6, 6)
            painter.setPen(_TEXT_STRONG if active else _MUTED)
            painter.drawText(rect, QtCore.Qt.AlignCenter, label)
            self._mode_rects.append((rect, mode))
            x += width + 4.0
        painter.setPen(_MUTED)
        hint_x = x + 4.0
        if self.width() - hint_x > 230.0:
            painter.drawText(QtCore.QPointF(hint_x, y0 + 15.0), "左键开关 · 右键编辑 · 滚轮缩放")
        if self._legend_collapsed:
            return
        entries = [
            (action, action_label(action), color, counts.get(action, 0))
            for action, color in _EDGE_COLORS.items()
            if counts.get(action, 0)
        ]
        if not entries:
            return
        pad_x, pad_y, row_h, swatch = 12, 8, 17, 18
        label_w = max(metrics.horizontalAdvance(label) for _, label, _, _ in entries)
        count_w = max(metrics.horizontalAdvance(f"x{count}") for *_, count in entries)
        box_w = max(128.0, pad_x * 2 + swatch + 8 + label_w + 12 + count_w)
        box_h = pad_y * 2 + row_h + len(entries) * row_h
        bx = self.width() - box_w - 12
        panel_rect = QtCore.QRectF(bx, y0, box_w, box_h)
        self._legend_box = panel_rect
        painter.setPen(QtGui.QPen(_OVERLAY_BORDER, 1.0))
        painter.setBrush(_OVERLAY_BG)
        painter.drawRoundedRect(panel_rect, RADIUS_MD, RADIUS_MD)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(_MUTED)
        painter.drawText(QtCore.QPointF(bx + pad_x, y0 + pad_y + 10), "图例（点击开关）")
        y = y0 + pad_y + row_h + 12
        for action, label, color, count in entries:
            row_rect = QtCore.QRectF(bx + 3, y - 12, box_w - 6, row_h - 1)
            self._legend_rects.append((row_rect, action))
            visible = self._action_visible.get(action, True)
            if visible:
                painter.setPen(QtGui.QPen(color, 3.0, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
                painter.drawLine(
                    QtCore.QPointF(bx + pad_x, y - 4),
                    QtCore.QPointF(bx + pad_x + swatch, y - 4),
                )
                painter.setPen(_TEXT)
                painter.drawText(QtCore.QPointF(bx + pad_x + swatch + 8, y), label)
                count_text = f"x{count}"
                painter.setPen(_MUTED)
            else:
                dim = QtGui.QColor(_EDGE_DISABLED)
                painter.setPen(QtGui.QPen(dim, 2.0, QtCore.Qt.DashLine))
                painter.drawLine(
                    QtCore.QPointF(bx + pad_x, y - 4),
                    QtCore.QPointF(bx + pad_x + swatch, y - 4),
                )
                painter.setPen(_MUTED)
                painter.drawText(QtCore.QPointF(bx + pad_x + swatch + 8, y), label)
                count_text = "关闭"
                painter.setPen(_EDGE_DISABLED)
            painter.drawText(
                QtCore.QPointF(
                    bx + box_w - pad_x - metrics.horizontalAdvance(count_text), y
                ),
                count_text,
            )
            y += row_h

    def _paint_view_controls(self, painter: QtGui.QPainter) -> None:
        """右下角悬浮胶囊：图例折叠/展开、复位视图、当前缩放倍率。"""
        self._view_btn_rects = []
        painter.setFont(theme_font(8, mono=True))
        metrics = painter.fontMetrics()
        entries = [
            ("minimap", "小地图"),
            ("combat_intent", "战斗"),
            ("legend_toggle", "图例 ▾" if not self._legend_collapsed else "图例 ▸"),
            ("reset", "复位视图"),
            ("zoom", f"{self._zoom:.1f}x"),
        ]
        btn_h = 20.0
        gap = 6.0
        widths = [metrics.horizontalAdvance(label) + 16.0 for _action, label in entries]
        total_w = sum(widths) + gap * max(0, len(entries) - 1)
        x = max(12.0, self.width() - 12.0 - total_w)
        y = max(12.0, self.height() - 10.0 - btn_h)
        for (action, label), width in zip(entries, widths):
            rect = QtCore.QRectF(x, y, width, btn_h)
            painter.setPen(QtGui.QPen(_OVERLAY_BORDER, 1.0))
            painter.setBrush(_OVERLAY_BG)
            painter.drawRoundedRect(rect, btn_h / 2.0, btn_h / 2.0)
            painter.setBrush(QtCore.Qt.NoBrush)
            if action == "zoom":
                painter.setPen(_ACCENT)
            elif action == "minimap":
                painter.setPen(_ACCENT if self.show_minimap_pip else _MUTED)
            elif action == "combat_intent":
                painter.setPen(_ACCENT if self.show_combat_intent else _MUTED)
            else:
                painter.setPen(_TEXT)
            painter.drawText(rect, QtCore.Qt.AlignCenter, label)
            self._view_btn_rects.append((rect, action))
            x += width + gap

    def _missing_banner_geometry(self) -> QtCore.QRectF:
        """未锁定平台告警横幅：放在顶部按钮行下方、图例左侧并居中，互不重叠。"""
        banner_w = 168.0
        banner_h = 28.0
        top_y = 40.0
        left = 12.0
        right = float(self.width()) - 12.0
        # 左上角实时小地图浮窗也要避让：告警横幅从浮窗右侧起算。
        if self.show_minimap_pip:
            pip_rect = self._minimap_pip_rect
            if pip_rect is None:
                metrics = self._minimap_pip_metrics()
                pip_rect = metrics[0] if metrics is not None else None
            if pip_rect is not None:
                left = max(left, float(pip_rect.right()) + 8.0)
        if self._legend_box is not None:
            right = min(right, self._legend_box.left() - 8.0)
        # 底部悬浮控制条所在高度也要避开（小画布时）。
        bottom_limit = self.height() - 40.0
        if bottom_limit - top_y < banner_h:
            top_y = max(34.0, min(bottom_limit - banner_h, 12.0))
        if right - left >= banner_w:
            x = max(left, min((left + right) / 2.0 - banner_w / 2.0, right - banner_w))
        else:
            x = max(left, min((left + right) / 2.0 - banner_w / 2.0, self.width() - 12.0 - banner_w))
        return QtCore.QRectF(x, top_y, banner_w, banner_h)

    def _paint_missing_border(self, painter: QtGui.QPainter) -> None:
        if not self.missing_platform:
            self._missing_banner_rect = None
            return
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(_DANGER, 2.5))
        painter.drawRect(self.rect().adjusted(2, 2, -2, -2))
        banner = self._missing_banner_geometry()
        self._missing_banner_rect = banner
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(qcolor(DANGER_BG, 0.90))
        painter.drawRoundedRect(banner, RADIUS_SM, RADIUS_SM)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(_DANGER, 1.0))
        painter.drawRoundedRect(banner, RADIUS_SM, RADIUS_SM)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setFont(theme_font(9, bold=True))
        painter.setPen(_DANGER)
        painter.drawText(banner, QtCore.Qt.AlignCenter, "未锁定平台/绳梯")


class VisionCanvas(QtWidgets.QWidget):
    """视觉融合预览（T4.2）：采集帧底图 + YOLO 怪/玩家框 + CV 脚底与朝向 + 桥接状态。

    只读消费 ``UIStateSnapshot`` 的视觉字段与引擎交出的原始帧，不调用任何引擎计算接口。

    采集卡断流会输出全黑帧（实测 DSHOW 后端约每秒一次、每次 1 帧），
    这里对黑帧沿用上一张有效画面，避免预览页整屏闪黑；超过
    ``_BLANK_HOLD_SEC`` 仍无有效帧才如实显示黑屏并在状态行告警。

    视图支持滚轮以光标为锚点缩放、左键拖拽平移、双击在适应窗口与 1:1 之间切换；
    只影响预览显示，不改变采集帧、感知坐标与叠加层数据。
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self._snapshot: UIStateSnapshot | None = None
        self._image: QtGui.QImage | None = None
        # 零拷贝 QImage 依赖的 numpy 缓冲引用：必须与 QImage 同生命周期持有。
        self._image_owner: np.ndarray | None = None
        self._image_size: tuple[int, int] | None = None
        self._image_crop: tuple[float, float, float, float] | None = None
        # 最近一次换图的帧对象；预览 30Hz 轮询用对象身份判断是否是新帧。
        self._frame_ref: np.ndarray | None = None
        self._status = ""
        self._last_good: QtGui.QImage | None = None
        self._last_good_owner: np.ndarray | None = None
        self._last_good_size: tuple[int, int] | None = None
        self._last_good_crop: tuple[float, float, float, float] | None = None
        self._last_good_at = 0.0
        self._blank_since: float | None = None
        self.stall_count = 0
        # 预览叠加层保持缓存（只影响显示，不改变感知数据/战斗判定）。
        self._held_yolo_player: dict | None = None
        self._held_yolo_at = 0.0
        self._held_cv_player: dict | None = None
        self._held_cv_at = 0.0
        self._held_cv_feature: tuple | None = None
        self._held_cv_feature_at = 0.0
        self._held_cv_nametag: tuple | None = None
        self._held_cv_nametag_at = 0.0
        # 保持中的 YOLO 框相对 CV 脚底的偏移：YOLO 批次缺失时用逐帧跟随的 CV 脚底平移它。
        self._held_yolo_cv_rel: tuple[float, float] | None = None
        self._held_map_id: int | None = None
        # 视图缩放 / 平移：只影响预览显示，不改变采集帧与感知坐标。
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._drag: QtCore.QPointF | None = None
        # T6.1 省流开关：关闭后不拉帧、不画叠加层，稳定挂机时显著降 CPU/GPU。
        self.render_enabled = True
        # 预览显示模式：compact=平时挂机清爽（默认），debug=全量诊断。
        self.view_mode = "compact"
        self._COMPACT_LAYERS = {
            "attack_range": True,
            "monsters": True,
            "intent": True,
            "intent_ranges": False,
            "yolo": False,
            "cv": False,
            "minimap": False,
        }
        self._DEBUG_LAYERS = {
            "attack_range": True,
            "monsters": True,
            "intent": True,
            "intent_ranges": True,
            "yolo": True,
            "cv": True,
            "minimap": True,
        }
        self.layers: dict[str, bool] = dict(self._COMPACT_LAYERS)
        self._hover_frame: tuple[float, float] | None = None
        # T7.3 预览页人工接管：获得焦点后把键鼠转给 CommandArbiter 的 OVERRIDE 通道。
        self._manual = None
        self.manual_active = False
        # 单机模式：游戏保持前台，控制台置顶悬浮；键盘直接进游戏，鼠标经预览转发。
        self.single_manual = False
        self._manual_pos: QtCore.QPointF | None = None
        self._manual_frame_point: tuple[float, float] | None = None
        # 转发后还原真实光标会触发一次合成 MouseMove，短暂抑制避免被当成拖动再次转发。
        self._single_suppress_move_until = 0.0
        self._manual_keys: set[str] = set()
        self.on_manual_exit = None
        self.on_emergency = None
        # HudWindow 注入：单机转发鼠标时临时打开/关闭窗口鼠标穿透（保持画面可见）。
        self.on_click_through = None
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        # 人工接管的鼠标跟随依赖悬停移动事件；Qt 默认只在按键按住时才发 MouseMove，
        # 不开 mouseTracking 会出现“键盘能用但鼠标不动”的现象。
        self.setMouseTracking(True)

    def set_manual_controller(self, manual) -> None:
        self._manual = manual

    def set_manual_active(self, active: bool, single: bool = False) -> None:
        self.manual_active = bool(active)
        self.single_manual = bool(active and single)
        self._manual_keys.clear()
        self._manual_pos = None
        self._manual_frame_point = None
        self._drag = None
        if self.manual_active:
            if not self.single_manual:
                self.setFocus(QtCore.Qt.OtherFocusReason)
                self.setCursor(QtCore.Qt.BlankCursor)
            else:
                # 单机：焦点留给前台游戏窗口，预览画布不能抢焦点。
                self.unsetCursor()
        else:
            self.unsetCursor()
            self.clearFocus()
        if self._manual is not None:
            self._manual.set_keys(())
        self.update()

    # ---- 单机预览鼠标转发辅助：穿透窗口 + 还原真实光标 -------------------

    def _single_forward_begin(self):
        original = QtGui.QCursor.pos()
        callback = self.on_click_through
        if callable(callback):
            try:
                callback(True)
            except Exception:
                pass
        return original

    def _single_forward_end(self, original, hold_ms: float = 0.0) -> None:
        # 先把鼠标事件留给前台游戏处理（游戏可能在按下回调里读取光标坐标），
        # 再关闭穿透并恢复用户停留在预览画布上的真实光标位置。
        if hold_ms > 0:
            time.sleep(hold_ms / 1000.0)
        callback = self.on_click_through
        if callable(callback):
            try:
                callback(False)
            except Exception:
                pass
        if original is not None:
            self._single_suppress_move_until = time.perf_counter() + 0.08
            _set_cursor_screen(original.x(), original.y())

    def _frame_point(self, pos: QtCore.QPointF) -> tuple[float, float] | None:
        """预览控件坐标 → 采集帧坐标；落在画面外返回 None。"""
        if self._snapshot is None:
            return None
        frame_width, frame_height = self._frame_size(self._snapshot)
        if frame_width <= 0 or frame_height <= 0:
            return None
        scale, offset_x, offset_y, _, _ = self._geometry(frame_width, frame_height)
        if scale <= 0:
            return None
        x = (pos.x() - offset_x) / scale
        y = (pos.y() - offset_y) / scale
        if 0.0 <= x < frame_width and 0.0 <= y < frame_height:
            return x, y
        return None

    def _manual_key_name(self, key: int) -> str | None:
        if QtCore.Qt.Key_A <= key <= QtCore.Qt.Key_Z:
            return chr(key).lower()
        if QtCore.Qt.Key_0 <= key <= QtCore.Qt.Key_9:
            return chr(key)
        if QtCore.Qt.Key_F1 <= key <= QtCore.Qt.Key_F12:
            return f"f{key - QtCore.Qt.Key_F1 + 1}"
        return {
            QtCore.Qt.Key_Left: "left",
            QtCore.Qt.Key_Right: "right",
            QtCore.Qt.Key_Up: "up",
            QtCore.Qt.Key_Down: "down",
            QtCore.Qt.Key_Space: "space",
            QtCore.Qt.Key_Return: "enter",
            QtCore.Qt.Key_Enter: "enter",
            QtCore.Qt.Key_Control: "ctrl",
            QtCore.Qt.Key_Shift: "shift",
            QtCore.Qt.Key_Alt: "alt",
            # 仅映射 CH9329 HID 表里存在的键，避免下发未支持键名直接报错。
            QtCore.Qt.Key_Insert: "insert",
            QtCore.Qt.Key_Delete: "delete",
            QtCore.Qt.Key_Home: "home",
            QtCore.Qt.Key_End: "end",
            QtCore.Qt.Key_PageUp: "pageup",
            QtCore.Qt.Key_PageDown: "pagedown",
        }.get(key)

    @staticmethod
    def _manual_button_name(button: QtCore.Qt.MouseButton) -> str | None:
        return {
            QtCore.Qt.LeftButton: "left",
            QtCore.Qt.RightButton: "right",
            QtCore.Qt.MiddleButton: "middle",
        }.get(button)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt 命名
        if not self.manual_active:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == QtCore.Qt.Key_Escape:
            if self.on_manual_exit is not None:
                self.on_manual_exit()
            event.accept()
            return
        if key == QtCore.Qt.Key_F12:
            if self.on_emergency is not None:
                self.on_emergency()
            if self.on_manual_exit is not None:
                self.on_manual_exit()
            event.accept()
            return
        if self.single_manual:
            # 单机接管时游戏窗口才是前台，键盘由系统直接送入游戏；
            # 画布即使意外获得按键也不能再经仲裁器重复注入。
            event.accept()
            return
        if event.isAutoRepeat():
            event.accept()
            return
        name = self._manual_key_name(key)
        if name is not None and self._manual is not None:
            self._manual_keys.add(name)
            self._manual.set_keys(self._manual_keys)
        event.accept()

    def keyReleaseEvent(self, event: QtGui.QKeyEvent) -> None:  # noqa: N802 - Qt 命名
        if not self.manual_active:
            super().keyReleaseEvent(event)
            return
        if self.single_manual:
            event.accept()
            return
        if not event.isAutoRepeat():
            name = self._manual_key_name(event.key())
            if name is not None:
                self._manual_keys.discard(name)
                if self._manual is not None:
                    self._manual.set_keys(self._manual_keys)
        event.accept()

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:  # noqa: N802 - Qt 命名
        if self.manual_active and self.on_manual_exit is not None:
            self.on_manual_exit()
        super().focusOutEvent(event)

    def set_render_enabled(self, enabled: bool) -> None:
        self.render_enabled = bool(enabled)
        self.update()

    def set_view_mode(self, mode: str) -> None:
        """切换预览预设：compact（简洁默认）/ debug（全量诊断）。"""
        value = "debug" if str(mode or "").strip().lower() == "debug" else "compact"
        self.view_mode = value
        self.layers = dict(self._DEBUG_LAYERS if value == "debug" else self._COMPACT_LAYERS)
        self.update()

    def set_layer(self, name: str, visible: bool) -> None:
        """单独开关某个预览图层（不影响感知/融合数据）。"""
        key = str(name or "")
        if key in self.layers:
            self.layers[key] = bool(visible)
            self.update()

    def layer_visible(self, name: str) -> bool:
        return bool(self.layers.get(str(name), False))

    def stall_text(self) -> str:
        """采集断流摘要（供全局顶栏状态显示），无断流返回空串。"""
        if self._blank_since is None:
            return ""
        held_ms = max(0.0, time.perf_counter() - self._blank_since) * 1000.0
        return f"采集断流 {held_ms:.0f}ms × {self.stall_count}"

    def source_size(self) -> tuple[int, int]:
        """当前预览帧的逻辑尺寸；无帧时返回 (0, 0)。"""
        snapshot = self._snapshot
        if snapshot is None:
            return 0, 0
        return self._frame_size(snapshot)

    def view_hint_text(self) -> str:
        """预览底部提示：帧尺寸、当前缩放百分比与操作提示（显示在融合目标同栏右侧）。"""
        snapshot = self._snapshot
        if snapshot is None:
            return ""
        frame_width, frame_height = self._frame_size(snapshot)
        if frame_width <= 0 or frame_height <= 0:
            return ""
        fit = self._fit_scale(frame_width, frame_height)
        low, high, _ = self._zoom_limits(fit)
        zoom = min(high, max(low, self._zoom))
        scale = fit * zoom
        hint = (
            "人工接管中 · Esc退出"
            if self.manual_active
            else "滚轮缩放/拖拽/双击1:1"
        )
        return f"{frame_width}x{frame_height} · {scale * 100.0:.0f}% · {hint}"

    def _clear_held_overlays(self) -> None:
        self._held_yolo_player = None
        self._held_yolo_at = 0.0
        self._held_cv_player = None
        self._held_cv_at = 0.0
        self._held_cv_feature = None
        self._held_cv_feature_at = 0.0
        self._held_cv_nametag = None
        self._held_cv_nametag_at = 0.0
        self._held_yolo_cv_rel = None

    def _update_held_overlays(self, snapshot: UIStateSnapshot | None, now: float) -> None:
        """更新预览玩家框保持缓存；换图/无快照时清空，避免旧框残留。"""
        if snapshot is None:
            self._clear_held_overlays()
            self._held_map_id = None
            return
        if (
            snapshot.map_id is not None
            and self._held_map_id is not None
            and snapshot.map_id != self._held_map_id
        ):
            self._clear_held_overlays()
        if snapshot.map_id is not None:
            self._held_map_id = snapshot.map_id
        yolo = snapshot.yolo_player
        yolo_fresh = isinstance(yolo, dict) and bool(yolo.get("bbox"))
        if yolo_fresh:
            self._held_yolo_player = dict(yolo)
            self._held_yolo_at = now
        cv = snapshot.cv_player
        cv_fresh = isinstance(cv, dict) and bool(cv.get("bbox") or cv.get("feet"))
        if cv_fresh:
            merged = dict(cv)
            # feature_bbox / nametag_bbox 并非每个成功 CV 帧都带：各自单独保持，
            # 避免人物框稳定了、子框却还在闪。
            feature = cv.get("feature_bbox")
            if feature:
                self._held_cv_feature = feature
                self._held_cv_feature_at = now
            elif (
                self._held_cv_feature is not None
                and now - self._held_cv_feature_at <= _OVERLAY_HOLD_SEC
            ):
                merged["feature_bbox"] = self._held_cv_feature
            nametag = cv.get("nametag_bbox")
            if nametag:
                self._held_cv_nametag = nametag
                self._held_cv_nametag_at = now
            elif (
                self._held_cv_nametag is not None
                and now - self._held_cv_nametag_at <= _OVERLAY_HOLD_SEC
            ):
                merged["nametag_bbox"] = self._held_cv_nametag
            self._held_cv_player = merged
            self._held_cv_at = now
        # 只有同一帧同时拿到 YOLO 与 CV 时才更新相对脚底偏移；避免拿旧 CV 脚底
        # 去配新 YOLO 框，导致后续保持平移基准错误。
        if yolo_fresh and cv_fresh:
            yolo_player = self._held_yolo_player
            cv_player = self._held_cv_player
            if yolo_player is not None and cv_player is not None:
                yolo_feet = yolo_player.get("feet")
                cv_feet = cv_player.get("feet")
                try:
                    if (
                        yolo_feet is not None
                        and len(yolo_feet) == 2
                        and cv_feet is not None
                        and len(cv_feet) == 2
                    ):
                        self._held_yolo_cv_rel = (
                            float(yolo_feet[0]) - float(cv_feet[0]),
                            float(yolo_feet[1]) - float(cv_feet[1]),
                        )
                except (TypeError, ValueError):
                    pass

    def _display_players(
        self, snapshot: UIStateSnapshot, now: float
    ) -> tuple[dict | None, dict | None]:
        """预览实际绘制的玩家框：当前帧优先，缺失时沿用保持窗口内的最近有效值。"""
        yolo = snapshot.yolo_player
        yolo_from_hold = False
        if not (isinstance(yolo, dict) and yolo.get("bbox")):
            yolo = (
                self._held_yolo_player
                if self._held_yolo_player is not None
                and now - self._held_yolo_at <= _OVERLAY_HOLD_SEC
                else None
            )
            yolo_from_hold = yolo is not None
        cv = snapshot.cv_player
        if isinstance(cv, dict) and (cv.get("bbox") or cv.get("feet")):
            if (
                self._held_cv_player is not None
                and now - self._held_cv_at <= _OVERLAY_HOLD_SEC
            ):
                cv = self._held_cv_player
        else:
            cv = (
                self._held_cv_player
                if self._held_cv_player is not None
                and now - self._held_cv_at <= _OVERLAY_HOLD_SEC
                else None
            )
        if yolo_from_hold and yolo is not None and cv is not None:
            yolo = self._follow_held_yolo_to_cv(yolo, cv)
        return yolo, cv

    def _follow_held_yolo_to_cv(self, held: dict, cv_player: dict) -> dict:
        """YOLO 批次缺失时，用逐帧跟随的 CV 脚底平移保持框，避免框停在旧位置拖尾。"""
        rel = self._held_yolo_cv_rel
        cv_feet = cv_player.get("feet")
        held_feet = held.get("feet")
        bbox = held.get("bbox")
        if (
            rel is None
            or cv_feet is None
            or len(cv_feet) != 2
            or held_feet is None
            or len(held_feet) != 2
            or bbox is None
            or len(bbox) != 4
        ):
            return held
        try:
            dx = float(cv_feet[0]) + rel[0] - float(held_feet[0])
            dy = float(cv_feet[1]) + rel[1] - float(held_feet[1])
            x1, y1, x2, y2 = (float(value) for value in bbox[:4])
            fx, fy = float(held_feet[0]), float(held_feet[1])
        except (TypeError, ValueError):
            return held
        # 保持框只做「小幅跟随」：一次平移超过 120px 说明 CV 认错了人/切图，
        # 宁可不跟随，也不要让旧 YOLO 框被拽到别处。
        if abs(dx) > 120.0 or abs(dy) > 120.0:
            return held
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            return held
        shifted = dict(held)
        shifted["bbox"] = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
        shifted["feet"] = (fx + dx, fy + dy)
        for key, delta in (("cx", dx), ("cy", dy)):
            value = held.get(key)
            if isinstance(value, (int, float)):
                shifted[key] = float(value) + delta
        return shifted

    def set_state(
        self,
        snapshot: UIStateSnapshot | None,
        frame: np.ndarray | None = None,
        status: str = "",
        *,
        with_frame: bool = True,
    ) -> None:
        now = time.perf_counter()
        self._snapshot = snapshot
        self._status = str(status)
        self._update_held_overlays(snapshot, now)
        if not with_frame:
            # 非视觉页/省流：只更新快照与叠加数据，不转换底图、不把 None 误判成断流。
            self.update()
            return
        self._apply_frame(frame, now)
        self.update()

    def set_frame(self, frame: np.ndarray | None) -> bool:
        """30Hz 预览专用：只有拿到新的帧对象才换底图并重绘，返回是否触发了重绘。"""
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        if frame is self._frame_ref:
            return False
        self._apply_frame(frame, time.perf_counter())
        self.update()
        return True

    def _apply_frame(self, frame: np.ndarray | None, now: float) -> None:
        wrapped = _wrap_qimage(frame)
        if wrapped is None:
            self._image = None
            self._image_owner = None
            self._image_size = None
            self._image_crop = None
            self._frame_ref = None
            self._blank_since = None
            return
        image, size, crop, owner = wrapped
        self._frame_ref = frame
        if _is_blank(frame):
            # 断流黑帧：沿用上一张有效画面；超过保持窗口则如实显示黑帧。
            self.stall_count += 1
            if self._blank_since is None:
                self._blank_since = now
            held = self._last_good is not None and now - self._last_good_at < _BLANK_HOLD_SEC
            if held:
                self._image = self._last_good
                self._image_owner = self._last_good_owner
                self._image_size = self._last_good_size
                self._image_crop = self._last_good_crop
            else:
                self._image = image
                self._image_owner = owner
                self._image_size = size
                self._image_crop = crop
            return
        self._blank_since = None
        self._image = image
        self._image_owner = owner
        self._image_size = size
        self._image_crop = crop
        self._last_good = image
        self._last_good_owner = owner
        self._last_good_size = size
        self._last_good_crop = crop
        self._last_good_at = now

    def _logical_frame_size(self) -> tuple[int, int]:
        """逻辑帧尺寸（ROI 尺寸），不是底层整帧 QImage 的宽度。"""
        if self._image_size is not None:
            return self._image_size
        if self._image_crop is not None:
            return int(self._image_crop[2]), int(self._image_crop[3])
        if self._image is not None:
            return self._image.width(), self._image.height()
        return 0, 0

    def _frame_size(self, snapshot: UIStateSnapshot) -> tuple[int, int]:
        if snapshot.frame_size:
            return int(snapshot.frame_size[0]), int(snapshot.frame_size[1])
        return self._logical_frame_size()

    _FIT_PAD = 0.0
    _MAX_ZOOM = 8.0

    def _fit_scale(self, frame_width: int, frame_height: int) -> float:
        scale = min(
            (self.width() - 2 * self._FIT_PAD) / frame_width,
            (self.height() - 2 * self._FIT_PAD) / frame_height,
        )
        if not math.isfinite(scale) or scale <= 0:
            return 1.0
        return scale

    def _zoom_limits(self, fit: float) -> tuple[float, float, float]:
        """返回 (最小 zoom, 最大 zoom, 1:1 对应的 zoom)。

        画布比画面大时 fit > 1，1:1 需要 zoom < 1，因此下限必须允许到 native；
        否则「双击切 1:1」会被 max(1.0, …) 夹住，表现为双击没反应。
        """
        native = 1.0 / fit if fit > 0 else 1.0
        return min(1.0, native), self._MAX_ZOOM, native

    def _geometry(self, frame_width: int, frame_height: int):
        """返回 (scale, offset_x, offset_y, draw_w, draw_h)，zoom=1 时等价于适应窗口。"""
        fit = self._fit_scale(frame_width, frame_height)
        low, high, _ = self._zoom_limits(fit)
        self._zoom = min(high, max(low, self._zoom))
        scale = fit * self._zoom
        draw_width, draw_height = frame_width * scale, frame_height * scale
        if draw_width <= self.width():
            offset_x = (self.width() - draw_width) / 2.0
            self._pan_x = 0.0
        else:
            center_x = (self.width() - draw_width) / 2.0
            offset_x = min(0.0, max(self.width() - draw_width, center_x + self._pan_x))
            self._pan_x = offset_x - center_x
        if draw_height <= self.height():
            offset_y = (self.height() - draw_height) / 2.0
            self._pan_y = 0.0
        else:
            center_y = (self.height() - draw_height) / 2.0
            offset_y = min(0.0, max(self.height() - draw_height, center_y + self._pan_y))
            self._pan_y = offset_y - center_y
        return scale, offset_x, offset_y, draw_width, draw_height

    def _zoom_at(self, anchor: QtCore.QPointF, factor: float) -> None:
        """以光标为锚点缩放，保证鼠标下的像素不跑。"""
        if self._image is None:
            return
        frame_width, frame_height = self._logical_frame_size()
        fit = self._fit_scale(frame_width, frame_height)
        low, high, _ = self._zoom_limits(fit)
        new_zoom = min(high, max(low, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        old_scale, old_x, old_y, _, _ = self._geometry(frame_width, frame_height)
        image_x = (anchor.x() - old_x) / old_scale
        image_y = (anchor.y() - old_y) / old_scale
        new_scale = fit * new_zoom
        self._zoom = new_zoom
        self._pan_x = (
            anchor.x() - image_x * new_scale - (self.width() - frame_width * new_scale) / 2.0
        )
        self._pan_y = (
            anchor.y() - image_y * new_scale - (self.height() - frame_height * new_scale) / 2.0
        )
        self.update()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802 - Qt 命名
        if self.manual_active:
            if self._manual is not None:
                delta = event.angleDelta().y()
                if delta:
                    steps = 1 if delta > 0 else -1
                    if self.single_manual:
                        point = self._frame_point(event.position()) or self._manual_frame_point
                        if point is not None:
                            original = self._single_forward_begin()
                            try:
                                self._manual.mouse_frame_abs(point[0], point[1])
                                self._manual.wheel(steps)
                            finally:
                                self._single_forward_end(original, hold_ms=25)
                    else:
                        self._manual.wheel(steps)
            event.accept()
            return
        if not self.render_enabled or self._image is None:
            return
        delta = event.angleDelta().y()
        if delta:
            self._zoom_at(event.position(), 1.2 if delta > 0 else 1.0 / 1.2)
            event.accept()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        if self.manual_active:
            point = self._frame_point(event.position())
            if point is not None and self._manual is not None:
                self._manual_pos = event.position()
                self._manual_frame_point = point
                if self.single_manual:
                    original = self._single_forward_begin()
                    try:
                        self._manual.mouse_frame_abs(point[0], point[1])
                        button = self._manual_button_name(event.button())
                        if button is not None:
                            self._manual.mouse_down(button)
                    finally:
                        self._single_forward_end(original, hold_ms=35)
                else:
                    self._manual.mouse_frame_abs(point[0], point[1])
                    button = self._manual_button_name(event.button())
                    if button is not None:
                        self._manual.mouse_down(button)
                self.update()
            event.accept()
            return
        if event.button() == QtCore.Qt.LeftButton and self._zoom > 1.0:
            self._drag = event.position()
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        if self.manual_active:
            point = self._frame_point(event.position())
            if point is not None and self._manual is not None:
                self._manual_pos = event.position()
                self._manual_frame_point = point
                if self.single_manual:
                    # 单机悬停不转发（不移动真实光标），只在按住拖动时跟随。
                    if (
                        event.buttons() != QtCore.Qt.NoButton
                        and time.perf_counter() >= self._single_suppress_move_until
                    ):
                        original = self._single_forward_begin()
                        try:
                            self._manual.mouse_frame_abs(point[0], point[1])
                        finally:
                            self._single_forward_end(original, hold_ms=0)
                        self.update()
                else:
                    self._manual.mouse_frame_abs(point[0], point[1])
                    self.update()
            event.accept()
            return
        if self._drag is None:
            point = self._frame_point(event.position())
            if point != self._hover_frame:
                self._hover_frame = point
                self.update()
            return
        delta = event.position() - self._drag
        self._drag = event.position()
        self._pan_x += delta.x()
        self._pan_y += delta.y()
        self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802 - Qt 命名
        if self._hover_frame is not None:
            self._hover_frame = None
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        if self.manual_active:
            if self._manual is not None:
                button = self._manual_button_name(event.button())
                if button is not None:
                    if self.single_manual:
                        point = self._frame_point(event.position()) or self._manual_frame_point
                        original = self._single_forward_begin()
                        try:
                            if point is not None:
                                self._manual.mouse_frame_abs(point[0], point[1])
                            self._manual.mouse_up(button)
                        finally:
                            self._single_forward_end(original, hold_ms=35)
                    else:
                        self._manual.mouse_up(button)
            event.accept()
            return
        if self._drag is not None:
            self._drag = None
            self.unsetCursor()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 - Qt 命名
        """非接管时双击切换「适应窗口 / 1:1」；接管时把第二下补成真实按下。"""
        if self.manual_active:
            point = self._frame_point(event.position())
            if point is not None and self._manual is not None:
                self._manual_pos = event.position()
                self._manual_frame_point = point
                if self.single_manual:
                    original = self._single_forward_begin()
                    try:
                        self._manual.mouse_frame_abs(point[0], point[1])
                        button = self._manual_button_name(event.button())
                        if button is not None:
                            self._manual.mouse_down(button)
                    finally:
                        self._single_forward_end(original, hold_ms=35)
                else:
                    self._manual.mouse_frame_abs(point[0], point[1])
                    button = self._manual_button_name(event.button())
                    if button is not None:
                        # 双击的第二下在 Qt 里只发 DblClick、不发 Press；
                        # 这里补一次按下，紧随其后的 Release 会补上抬起，游戏才收得到两次点击。
                        self._manual.mouse_down(button)
                self.update()
            event.accept()
            return
        if event.button() != QtCore.Qt.LeftButton or self._image is None:
            return
        fit = self._fit_scale(*self._logical_frame_size())
        low, high, native = self._zoom_limits(fit)
        near_fit = abs(self._zoom - 1.0) < 0.01
        near_native = abs(self._zoom - native) < 0.01
        if near_fit:
            target = native
        elif near_native:
            target = 1.0
        else:
            target = native
        self._zoom = min(high, max(low, target))
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 - Qt 命名
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        # 底图按原始分辨率交出，这里做平滑缩放；关掉会退化成最近邻，画面发糊。
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), _BG)
        if not self.render_enabled:
            painter.setPen(_MUTED)
            painter.setFont(theme_font(11))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "画面渲染已关闭（省流）")
            painter.end()
            return
        snapshot = self._snapshot
        if snapshot is None:
            painter.setPen(_MUTED)
            painter.setFont(theme_font(10))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "等待感知数据…")
            painter.end()
            return

        frame_width, frame_height = self._frame_size(snapshot)
        if frame_width <= 0 or frame_height <= 0:
            painter.setPen(_MUTED)
            painter.setFont(theme_font(10))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "暂无采集帧")
            painter.end()
            return

        scale, offset_x, offset_y, draw_width, draw_height = self._geometry(
            frame_width, frame_height
        )
        target = QtCore.QRectF(offset_x, offset_y, draw_width, draw_height)
        if self._image is not None:
            crop = self._image_crop or (0.0, 0.0, float(frame_width), float(frame_height))
            painter.drawImage(
                target,
                self._image,
                QtCore.QRectF(crop[0], crop[1], crop[2], crop[3]),
            )
        else:
            painter.setPen(QtGui.QPen(_MUTED, 1.0, QtCore.Qt.DashLine))
            painter.drawRect(target)
        # 叠加层只允许画在画面区域内：任何越界的框/十字都被裁掉，
        # 不会再出现「框跑到预览窗口外」的观感（缩放/平移同样适用）。
        painter.setClipRect(target)

        def sx(value: float) -> float:
            return offset_x + float(value) * scale

        def sy(value: float) -> float:
            return offset_y + float(value) * scale

        vision = snapshot.vision
        usable = bool(vision.usable_for_attack) if vision is not None else False
        now = time.perf_counter()
        yolo_player, cv_player = self._display_players(snapshot, now)
        cv_estimated = _cv_player_is_estimate(cv_player)
        label_font = theme_font(9, mono=True)
        label_font.setBold(True)
        compact = self.view_mode != "debug"
        layers = self.layers

        # 小地图内画布框 + 人物黄点：源码 preview 的第一层叠加
        # （box(tr.inner_box, ..., 'MINIMAP') + 以 tr.subpixel_pos 画黄点圈）。
        minimap = getattr(snapshot, "minimap_view", None)
        if layers.get("minimap", True) and minimap is not None and minimap.inner_box:
            mx, my, mw, mh = (float(value) for value in minimap.inner_box)
            self._halo_box(
                painter,
                QtCore.QRectF(sx(mx), sy(my), mw * scale, mh * scale),
                _MINIMAP_BOX,
                "小地图",
            )
            if minimap.dot:
                dot = QtCore.QPointF(sx(mx + float(minimap.dot[0])), sy(my + float(minimap.dot[1])))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(_MINIMAP_DOT, 2.0))
                radius = max(4.0, 7.0 * scale)
                painter.drawEllipse(dot, radius, radius)

        # 攻击范围框（蓝图 T4.6「技能判定框叠加」）：直接用 Combat 的
        # reach_x / behind_x / up / down，锚点优先 CV 脚底（已按标定校正），
        # 这样预览里的框和「怪在不在框内」的判定是同一组数。
        combat = snapshot.combat or {}
        reach = combat.get("reach") if isinstance(combat, dict) else None
        if layers.get("attack_range", True) and isinstance(reach, dict) and reach:
            # 与 MonsterFusion 同口径：world_camera_estimate 可作锚点，其余估算/保留回退 YOLO。
            cv_ok = _cv_player_anchor_ok(cv_player)
            cv_anchor = (cv_player or {}).get("feet") if cv_ok else None
            yolo_anchor = (yolo_player or {}).get("feet")
            anchor = cv_anchor or yolo_anchor
            facing = (
                ((cv_player or {}).get("facing") if cv_ok else None)
                or (yolo_player or {}).get("facing")
            )
            if anchor:
                ax, ay = float(anchor[0]), float(anchor[1])
                forward = float(reach.get("reach_x", 0.0) or 0.0)
                behind = float(reach.get("behind_x", 0.0) or 0.0)
                left = ax - (forward if facing == "left" else behind)
                right = ax + (behind if facing == "left" else forward)
                top = ay - float(reach.get("up", 0.0) or 0.0)
                bottom = ay + float(reach.get("down", 0.0) or 0.0)
                rect = QtCore.QRectF(
                    sx(left), sy(top), (right - left) * scale, (bottom - top) * scale
                )
                if compact:
                    fill = QtGui.QColor(_ATTACK_RANGE)
                    fill.setAlpha(16)
                    painter.setBrush(fill)
                    painter.setPen(QtGui.QPen(_ATTACK_RANGE, 1.2, QtCore.Qt.DashLine))
                    text = str(reach.get("skill", "") or "攻击范围")
                else:
                    painter.setBrush(_ATTACK_RANGE_FILL)
                    painter.setPen(QtGui.QPen(_ATTACK_RANGE, 2.0, QtCore.Qt.DashLine))
                    text = (
                        f"攻击范围 {reach.get('skill', '')} "
                        f"{forward:.0f}/{behind:.0f} 上{float(reach.get('up', 0.0)):.0f}"
                        f" 下{float(reach.get('down', 0.0)):.0f}"
                    )
                painter.drawRect(rect)
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setFont(label_font)
                painter.setPen(qcolor(SHADOW, 0.78))
                anchor_text = QtCore.QPointF(rect.left() + 4.0, max(14.0, rect.top() - 5.0))
                painter.drawText(anchor_text + QtCore.QPointF(1.0, 1.0), text)
                painter.setPen(_ATTACK_RANGE)
                painter.drawText(anchor_text, text)

        # 战斗意图：追击框 / 聚怪扫描窗（锚点口径与攻击范围一致，dy 正=目标在脚底上方）。
        intent_kind = _combat_intent_kind(combat)
        intent_on = bool(layers.get("intent", True))
        intent_ranges_on = bool(layers.get("intent_ranges", False))
        intent_anchor = (
            ((cv_player or {}).get("feet") if _cv_player_anchor_ok(cv_player) else None)
            or (yolo_player or {}).get("feet")
        )
        intent_ranges = (
            combat.get("ranges") if isinstance(combat, dict) else None
        ) or {}
        if not isinstance(intent_ranges, dict):
            intent_ranges = {}
        if intent_on and intent_ranges_on and intent_anchor is not None:
            try:
                iax, iay = float(intent_anchor[0]), float(intent_anchor[1])
            except (TypeError, IndexError, ValueError):
                iax = iay = None
            if iax is not None:
                chase = intent_ranges.get("chase")
                if isinstance(chase, dict):
                    try:
                        chase_x = float(chase.get("range_x", 0.0) or 0.0)
                        dy_min = float(chase.get("dy_min", 0.0) or 0.0)
                        dy_max = float(chase.get("dy_max", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        chase_x, dy_min, dy_max = 0.0, 0.0, 0.0
                    if chase_x > 0.0 and dy_max > dy_min:
                        # 屏幕 Y 向下、dy = feet_y - cy（向上为正）：cy = ay - dy。
                        rect = QtCore.QRectF(
                            sx(iax - chase_x),
                            sy(iay - dy_max),
                            (2.0 * chase_x) * scale,
                            (dy_max - dy_min) * scale,
                        )
                        painter.save()
                        fill = QtGui.QColor(_INTENT_CHASE)
                        fill.setAlpha(14)
                        painter.setBrush(fill)
                        pen = QtGui.QPen(_INTENT_CHASE, 1.1, QtCore.Qt.DotLine)
                        painter.setPen(pen)
                        painter.drawRect(rect)
                        painter.setBrush(QtCore.Qt.NoBrush)
                        painter.setPen(QtGui.QPen(_INTENT_CHASE, 1.8))
                        tick = min(7.0, max(3.0, rect.width() * 0.12))
                        for cx0, cy0, sxn, syn in (
                            (rect.left(), rect.top(), 1.0, 1.0),
                            (rect.right(), rect.top(), -1.0, 1.0),
                            (rect.left(), rect.bottom(), 1.0, -1.0),
                            (rect.right(), rect.bottom(), -1.0, -1.0),
                        ):
                            painter.drawLine(
                                QtCore.QPointF(cx0, cy0),
                                QtCore.QPointF(cx0 + sxn * tick, cy0),
                            )
                            painter.drawLine(
                                QtCore.QPointF(cx0, cy0),
                                QtCore.QPointF(cx0, cy0 + syn * tick),
                            )
                        painter.restore()
                cluster = intent_ranges.get("cluster")
                cluster_active = intent_kind in ("cluster_lure", "cluster_settle")
                if (
                    isinstance(cluster, dict)
                    and bool(cluster.get("enabled"))
                    and ((not compact) or cluster_active)
                ):
                    try:
                        half_w = float(cluster.get("window_half_width", 0.0) or 0.0)
                        c_min = float(cluster.get("dy_min", 0.0) or 0.0)
                        c_max = float(cluster.get("dy_max", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        half_w, c_min, c_max = 0.0, 0.0, 0.0
                    if half_w > 0.0 and c_max > c_min:
                        rect = QtCore.QRectF(
                            sx(iax - half_w),
                            sy(iay - c_max),
                            (2.0 * half_w) * scale,
                            (c_max - c_min) * scale,
                        )
                        painter.save()
                        fill = QtGui.QColor(_INTENT_CLUSTER)
                        fill.setAlpha(14)
                        painter.setBrush(fill)
                        pen = QtGui.QPen(_INTENT_CLUSTER, 1.2, QtCore.Qt.DashDotLine)
                        painter.setPen(pen)
                        painter.drawRect(rect)
                        painter.setBrush(QtCore.Qt.NoBrush)
                        painter.restore()

        # 怪物框（用第 2 层融合结果，才能区分「可攻击 / 外推宽限 / 明确禁攻」）：
        #   绿实线 = attackable，可直接索敌；
        #   灰虚线 = extrapolated，只为渲染连续性，禁止出招；
        #   红虚线 = 其他禁攻（过期 / misses 超限 / 无锚点），原因写在标签里。
        fused = tuple(snapshot.world.monsters or ())
        guard_snapshots = [
            item
            for item in (getattr(snapshot.world, "active_guards", None) or ())
            if isinstance(item, dict)
        ]
        guard_track_ids = {
            int(item.get("track_id", 0) or 0)
            for item in guard_snapshots
            if int(item.get("track_id", 0) or 0) > 0
        }
        guard_keys = {
            str(item.get("guard_key") or "")
            for item in guard_snapshots
            if str(item.get("guard_key") or "")
        }
        guard_bboxes: list[tuple[float, ...]] = []
        for guard_item in guard_snapshots:
            raw_bbox = guard_item.get("bbox")
            if raw_bbox and len(raw_bbox) == 4:
                try:
                    guard_bboxes.append(tuple(float(v) for v in raw_bbox))
                except (TypeError, ValueError):
                    pass

        def _is_guard_target(item: dict) -> bool:
            if bool(item.get("is_guard")):
                return True
            try:
                tid = int(item.get("track_id", 0) or 0)
            except (TypeError, ValueError):
                tid = 0
            if tid > 0 and tid in guard_track_ids:
                return True
            key = str(item.get("guard_key") or "")
            if key and key in guard_keys:
                return True
            raw_bbox = item.get("bbox")
            if raw_bbox and len(raw_bbox) == 4:
                try:
                    box = tuple(float(v) for v in raw_bbox)
                except (TypeError, ValueError):
                    return False
                for other in guard_bboxes:
                    if max(abs(box[i] - other[i]) for i in range(4)) <= 6.0:
                        return True
            return False

        drawn_guard_tracks: set[int] = set()
        drawn_guard_bboxes: list[tuple[float, ...]] = []
        if layers.get("monsters", True):
            for item in fused:
                bbox = item.get("bbox")
                if not bbox:
                    continue
                x1, y1, x2, y2 = (float(value) for value in bbox)
                attackable = bool(item.get("attackable"))
                extrapolated = bool(item.get("extrapolated"))
                track = int(item.get("track_id", 0) or 0)
                name = str(item.get("name", "") or "?")
                if _is_guard_target(item):
                    # 防挂机守卫：加粗品红/紫红框 + 固定标签，永远区别于普通绿/灰怪框。
                    guard_name = str(
                        item.get("display_name") or item.get("guard_key") or name
                    )
                    score = float(item.get("score", 0.0) or 0.0)
                    guard_text = f"守卫 {guard_name} {score:.2f}"
                    if not compact and not attackable:
                        reason = str(item.get("gate_reason", "") or "")
                        if reason:
                            guard_text += f" [{reason}]"
                    self._halo_box(
                        painter,
                        QtCore.QRectF(sx(x1), sy(y1), (x2 - x1) * scale, (y2 - y1) * scale),
                        _GUARD_COLOR,
                        guard_text,
                        dash=False,
                        width=(2.8 if compact else 3.8),
                        chip=True,
                    )
                    if track > 0:
                        drawn_guard_tracks.add(track)
                    drawn_guard_bboxes.append((x1, y1, x2, y2))
                    continue
                if attackable:
                    color, width, dash = _MONSTER_USABLE, (1.8 if compact else 2.8), False
                elif extrapolated:
                    color, width, dash = _MONSTER_BRIDGED, (1.2 if compact else 2.2), True
                else:
                    color, width, dash = _MONSTER_BLOCKED, (1.2 if compact else 2.2), True
                if compact and not attackable:
                    color = QtGui.QColor(color)
                    color.setAlpha(95)
                if compact:
                    # 简洁模式只保留极简名称标签，不可攻击/外推怪不画标签减少干扰。
                    text = (name if name else f"#{track}") if attackable else ""
                else:
                    tag = f"#{track}" if track > 0 else "#-"
                    misses = int(item.get("misses", 0) or 0)
                    reason = str(item.get("gate_reason", "") or "")
                    text = f"{tag} {name} {float(item.get('score', 0.0)):.2f}"
                    if misses:
                        text += f" 漏检{misses}"
                    if not attackable and reason:
                        text += f" [{reason}]"
                self._halo_box(
                    painter,
                    QtCore.QRectF(sx(x1), sy(y1), (x2 - x1) * scale, (y2 - y1) * scale),
                    color,
                    text,
                    dash=dash,
                    width=width,
                    chip=not compact or attackable,
                )
            # active_guards 快照里存在、但 monsters 未带 is_guard 元数据/未列出的守卫也补画。
            for guard_item in guard_snapshots:
                raw_bbox = guard_item.get("bbox")
                if not raw_bbox or len(raw_bbox) != 4:
                    continue
                try:
                    x1, y1, x2, y2 = (float(v) for v in raw_bbox)
                except (TypeError, ValueError):
                    continue
                try:
                    gid = int(guard_item.get("track_id", 0) or 0)
                except (TypeError, ValueError):
                    gid = 0
                if gid > 0 and gid in drawn_guard_tracks:
                    continue
                if any(
                    max(
                        abs(x1 - box[0]),
                        abs(y1 - box[1]),
                        abs(x2 - box[2]),
                        abs(y2 - box[3]),
                    )
                    <= 6.0
                    for box in drawn_guard_bboxes
                ):
                    continue
                guard_name = str(
                    guard_item.get("display_name")
                    or guard_item.get("name")
                    or guard_item.get("guard_key")
                    or "?"
                )
                score = float(guard_item.get("score", 0.0) or 0.0)
                self._halo_box(
                    painter,
                    QtCore.QRectF(sx(x1), sy(y1), (x2 - x1) * scale, (y2 - y1) * scale),
                    _GUARD_COLOR,
                    f"守卫 {guard_name} {score:.2f}",
                    dash=False,
                    width=(2.8 if compact else 3.8),
                    chip=True,
                )

        # 战斗意图：锁定目标高亮 + 意图连线 + 走位旗标 + 贴边拒战警示。
        if intent_on and intent_anchor is not None:
            lock_color, lock_width, lock_style = _intent_line_style(intent_kind)
            target_id = None
            if isinstance(combat, dict):
                try:
                    raw_tid = combat.get("target_track_id")
                    target_id = int(raw_tid) if raw_tid is not None else None
                except (TypeError, ValueError):
                    target_id = None
            target_item = None
            guard_item = None
            if target_id is not None and target_id > 0:
                matched = []
                for item in fused:
                    if not isinstance(item, dict):
                        continue
                    try:
                        tid = int(item.get("track_id", 0) or 0)
                    except (TypeError, ValueError):
                        tid = 0
                    if tid == target_id:
                        matched.append(item)
                if matched:
                    # 守卫优先级高于普通怪。
                    target_item = max(
                        matched,
                        key=lambda it: (
                            _is_guard_target(it),
                            bool(it.get("attackable")),
                        ),
                    )
                if target_item is None:
                    for g_item in guard_snapshots:
                        try:
                            if int(g_item.get("track_id", 0) or 0) == target_id:
                                guard_item = g_item
                                break
                        except (TypeError, ValueError):
                            continue
            target_bbox = None
            target_center = None
            target_is_guard = False
            if target_item is not None:
                target_is_guard = _is_guard_target(target_item)
                raw_bbox = target_item.get("bbox")
                if raw_bbox and len(raw_bbox) == 4:
                    try:
                        target_bbox = tuple(float(v) for v in raw_bbox)
                    except (TypeError, ValueError):
                        target_bbox = None
                try:
                    if target_item.get("cx") is not None and target_item.get("cy") is not None:
                        target_center = (
                            float(target_item["cx"]),
                            float(target_item["cy"]),
                        )
                except (TypeError, ValueError):
                    target_center = None
            elif guard_item is not None:
                target_is_guard = True
                raw_bbox = guard_item.get("bbox")
                if raw_bbox and len(raw_bbox) == 4:
                    try:
                        target_bbox = tuple(float(v) for v in raw_bbox)
                    except (TypeError, ValueError):
                        target_bbox = None
                try:
                    if guard_item.get("screen_x") is not None and guard_item.get("screen_y") is not None:
                        target_center = (
                            float(guard_item["screen_x"]),
                            float(guard_item["screen_y"]),
                        )
                except (TypeError, ValueError):
                    target_center = None
            if target_center is None and target_bbox is not None:
                target_center = (
                    (target_bbox[0] + target_bbox[2]) * 0.5,
                    (target_bbox[1] + target_bbox[3]) * 0.5,
                )
            skill_name = str(combat.get("skill") or "") if isinstance(combat, dict) else ""
            if not skill_name and isinstance(reach, dict):
                skill_name = str(reach.get("skill") or "")
            if target_center is not None:
                color, width, style = _intent_line_style(
                    intent_kind, is_guard=target_is_guard
                )
                try:
                    ax0, ay0 = float(intent_anchor[0]), float(intent_anchor[1])
                    tcx, tcy = float(target_center[0]), float(target_center[1])
                    start_pt = QtCore.QPointF(sx(ax0), sy(ay0))
                    end_pt = QtCore.QPointF(sx(tcx), sy(tcy))
                    _paint_intent_arrow(painter, start_pt, end_pt, color, width, style)
                    label = _intent_lock_label(
                        intent_kind, skill_name, is_guard=target_is_guard
                    )
                    if label:
                        label_x = min(max(end_pt.x() + 8.0, 4.0), max(4.0, self.width() - 120.0))
                        label_y = max(4.0, end_pt.y() - 34.0)
                        _paint_intent_chip(painter, label_x, label_y, label, color)
                    if target_bbox is not None:
                        bx1, by1, bx2, by2 = target_bbox
                        rect = QtCore.QRectF(
                            sx(bx1) - 4.0,
                            sy(by1) - 4.0,
                            (bx2 - bx1) * scale + 8.0,
                            (by2 - by1) * scale + 8.0,
                        )
                        painter.save()
                        painter.setBrush(QtCore.Qt.NoBrush)
                        painter.setPen(QtGui.QPen(qcolor(SHADOW, 0.72), 4.2))
                        self._draw_lock_corners(painter, rect, 10.0)
                        painter.setPen(QtGui.QPen(color, 2.4))
                        self._draw_lock_corners(painter, rect, 10.0)
                        painter.restore()
                except (TypeError, ValueError):
                    pass

            # 走位目标标记：AoE 站位 / 聚怪站位（aoe_stand_x 为采集帧屏幕 x）。
            stand_x = combat.get("aoe_stand_x") if isinstance(combat, dict) else None
            if stand_x is not None and intent_kind in (
                "aoe_reposition",
                "cluster_lure",
                "cluster_settle",
            ):
                try:
                    stand_px = sx(float(stand_x))
                    ay0 = float(intent_anchor[1])
                    top_y = max(target.top() + 4.0, sy(ay0 - 140.0))
                    bottom_y = min(target.bottom() - 4.0, sy(ay0 + 30.0))
                    if bottom_y - top_y < 12.0:
                        top_y = max(target.top() + 4.0, bottom_y - 40.0)
                    stand_color = (
                        _INTENT_CLUSTER
                        if intent_kind in ("cluster_lure", "cluster_settle")
                        else _INTENT_STAND
                    )
                    painter.save()
                    pen = QtGui.QPen(stand_color, 1.6, QtCore.Qt.DashLine)
                    painter.setPen(pen)
                    painter.drawLine(
                        QtCore.QPointF(stand_px, top_y),
                        QtCore.QPointF(stand_px, bottom_y),
                    )
                    painter.setBrush(stand_color)
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.drawPolygon(
                        QtGui.QPolygonF(
                            [
                                QtCore.QPointF(stand_px - 5.0, top_y),
                                QtCore.QPointF(stand_px + 5.0, top_y),
                                QtCore.QPointF(stand_px, top_y + 9.0),
                            ]
                        )
                    )
                    painter.restore()
                    stand_label = (
                        "聚怪位"
                        if intent_kind in ("cluster_lure", "cluster_settle")
                        else "AoE站位"
                    )
                    _paint_intent_chip(
                        painter,
                        min(stand_px + 7.0, max(4.0, self.width() - 70.0)),
                        max(4.0, top_y),
                        stand_label,
                        stand_color,
                    )
                except (TypeError, ValueError):
                    pass

            # 贴边拒战警示：避免画面看着像发呆。
            if bool(combat.get("edge_guard_active")) if isinstance(combat, dict) else False:
                try:
                    ax0, ay0 = float(intent_anchor[0]), float(intent_anchor[1])
                    _paint_intent_chip(
                        painter,
                        sx(ax0) + 14.0,
                        max(4.0, sy(ay0) - 38.0),
                        "贴边拒战",
                        _INTENT_EDGE,
                        font_size=9,
                    )
                except (TypeError, ValueError):
                    pass

        # 主角色：YOLO 框为主；YOLO 漏检时 CV 框顶上（虚线，明确标注来源）。
        # 两个框都在时只画 YOLO 实体框 + CV 脚底十字，避免两条框线互相压着看不清。
        # player / cv_player 已由 _display_players 叠加「短暂保持」缓存，避免预览闪烁。
        player = yolo_player
        cv_bbox = None if cv_player is None else cv_player.get("bbox")
        cv_nametag = None if cv_player is None else cv_player.get("nametag_bbox")
        cv_feature = None if cv_player is None else cv_player.get("feature_bbox")
        yolo_has_box = player is not None and bool(player.get("bbox"))
        # CV 与本帧 YOLO 位置矛盾 = 至少一方认错人（实测是顶部系统横幅"Welcome to
        # Scania"被当成名牌，框直接画到画面顶边外）。这种框一律不画：
        # 宁可不显示 CV，也不要把一个假位置画成角色。
        cv_conflicted = bool(isinstance(cv_player, dict) and cv_player.get("conflicted"))
        if cv_conflicted:
            cv_bbox = cv_nametag = cv_feature = None

        if layers.get("yolo", True) and yolo_has_box:
            x1, y1, x2, y2 = (float(value) for value in player["bbox"])
            agree = None if cv_player is None else cv_player.get("facing_agree")
            yolo_text = "YOLO" if compact else (
                f"YOLO {facing_label(player.get('facing') or '—')}"
                + ("" if agree is None else f" 朝向一致={agree}")
            )
            self._halo_box(
                painter,
                QtCore.QRectF(sx(x1), sy(y1), (x2 - x1) * scale, (y2 - y1) * scale),
                _YOLO_PLAYER,
                yolo_text,
                chip=not compact,
            )
            feet = player.get("feet")
            facing = player.get("facing")
            if feet and not compact:
                point = QtCore.QPointF(sx(feet[0]), sy(feet[1]))
                painter.setBrush(_YOLO_PLAYER)
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawEllipse(point, 4.0, 4.0)
                painter.setBrush(QtCore.Qt.NoBrush)
                if facing in ("left", "right"):
                    direction = -1.0 if facing == "left" else 1.0
                    painter.setPen(QtGui.QPen(_YOLO_PLAYER, 2.0))
                    painter.drawLine(point, QtCore.QPointF(point.x() + direction * 22.0, point.y()))

        # CV 标定结果：主角色框 / 名牌框 / 特征框各自一色，等价于源码 lab 的
        # box(bbox)/box(last_feature_bbox) 叠加；YOLO 漏检时把它标成「兜底」。
        # 注意 CV 的 bbox 是 vendor 口气 (x, y, w, h)，YOLO 的是角点，不能混用。
        if layers.get("cv", True):
            if cv_bbox:
                bx, by, bw, bh = (float(value) for value in cv_bbox[:4])
                if cv_estimated:
                    source_low = str(cv_player.get("source") or "").lower()
                    tag = "CV 估算" if "estimate" in source_low else "CV 保留"
                    cv_color = _CV_ESTIMATE
                else:
                    tag = "CV 框" if yolo_has_box else "CV 兜底"
                    cv_color = _CV_PLAYER
                cv_text = tag if compact else f"{tag} {facing_label(cv_player.get('facing', '—'))}"
                self._halo_box(
                    painter,
                    QtCore.QRectF(sx(bx), sy(by), bw * scale, bh * scale),
                    cv_color,
                    cv_text,
                    dash=True,
                    chip=False if compact else True,
                )
            if cv_nametag:
                nx, ny, nw, nh = (float(value) for value in cv_nametag[:4])
                self._halo_box(
                    painter,
                    QtCore.QRectF(sx(nx), sy(ny), nw * scale, nh * scale),
                    _CV_NAMETAG,
                    "名牌",
                    chip=not compact,
                )
            if cv_feature:
                fx, fy, fw, fh = (float(value) for value in cv_feature[:4])
                self._halo_box(
                    painter,
                    QtCore.QRectF(sx(fx), sy(fy), fw * scale, fh * scale),
                    _CV_FEATURE,
                    "特征",
                    chip=not compact,
                )

        if not compact and cv_player is not None and not cv_conflicted and cv_player.get("feet"):
            fx, fy = (float(value) for value in cv_player["feet"])
            point = QtCore.QPointF(sx(fx), sy(fy))
            feet_color = _CV_ESTIMATE if cv_estimated else _CV_FEET
            # 源码 draw_predicted_feet：十字 + 圆环 + 深色描边，画在最后以免被框盖住。
            self._feet_marker(painter, point, feet_color)
            facing = cv_player.get("facing")
            if facing in ("left", "right"):
                direction = -1.0 if facing == "left" else 1.0
                painter.setPen(QtGui.QPen(feet_color, 2.0))
                painter.drawLine(point, QtCore.QPointF(point.x() + direction * 24.0, point.y()))
            painter.setFont(label_font)
            painter.setPen(feet_color)
            # 左右特征分接近 = 标定区域左右对称，CV 分不出朝向（会一直报同一侧），
            # 标成「弱」让用户一眼看出该重圈特征区域。
            margin = float(cv_player.get("facing_margin", 0.0) or 0.0)
            weak = " 弱" if margin < 0.03 else ""
            painter.drawText(
                QtCore.QPointF(point.x() + 12.0, point.y() + 20.0),
                f"脚底 {facing_label(facing or '—')}{weak}"
                f" 来源={cv_player.get('source', '—')}"
                f" ({fx:.0f},{fy:.0f})",
            )
        elif compact:
            # 简洁模式：无论 YOLO/CV 调试框是否勾选，都保留「最终生效脚底点 + 朝向箭头」。
            cv_ok = _cv_player_anchor_ok(cv_player)
            eff_feet = None
            eff_color = _YOLO_PLAYER
            eff_facing = None
            eff_source = ""
            if cv_ok and cv_player is not None and cv_player.get("feet"):
                eff_feet = cv_player.get("feet")
                eff_color = _CV_ESTIMATE if cv_estimated else _CV_FEET
                eff_facing = cv_player.get("facing")
                eff_source = f"CV 来源={cv_player.get('source', '—')}"
            elif player is not None and player.get("feet"):
                eff_feet = player.get("feet")
                eff_color = _YOLO_PLAYER
                eff_facing = player.get("facing")
                eff_source = "YOLO 脚底"
            if eff_feet is not None:
                fx, fy = float(eff_feet[0]), float(eff_feet[1])
                point = QtCore.QPointF(sx(fx), sy(fy))
                self._feet_marker(painter, point, eff_color)
                if eff_facing in ("left", "right"):
                    direction = -1.0 if eff_facing == "left" else 1.0
                    painter.setPen(QtGui.QPen(eff_color, 2.0))
                    painter.drawLine(
                        point, QtCore.QPointF(point.x() + direction * 24.0, point.y())
                    )
                # 长串来源仅在鼠标悬停脚底附近时显示，平时保持清爽。
                if (
                    self._hover_frame is not None
                    and math.hypot(self._hover_frame[0] - fx, self._hover_frame[1] - fy) <= 36.0
                ):
                    painter.setFont(label_font)
                    painter.setPen(eff_color)
                    painter.drawText(
                        QtCore.QPointF(point.x() + 12.0, point.y() + 20.0),
                        f"{eff_source} ({fx:.0f},{fy:.0f})",
                    )

        painter.setClipping(False)
        if self.manual_active and self._manual_pos is not None:
            point = self._manual_pos
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(_YOLO_PLAYER, 2.2))
            painter.drawEllipse(point, 7.0, 7.0)
            painter.drawLine(
                QtCore.QPointF(point.x() - 11.0, point.y()),
                QtCore.QPointF(point.x() + 11.0, point.y()),
            )
            painter.drawLine(
                QtCore.QPointF(point.x(), point.y() - 11.0),
                QtCore.QPointF(point.x(), point.y() + 11.0),
            )
            painter.setFont(theme_font(8, mono=True, bold=True))
            painter.setPen(_YOLO_PLAYER)
            painter.drawText(QtCore.QPointF(point.x() + 12.0, point.y() - 8.0), "人工")
        painter.end()

    @staticmethod
    def _draw_lock_corners(
        painter: QtGui.QPainter, rect: QtCore.QRectF, length: float = 10.0
    ) -> None:
        """锁定准星：矩形四角 L 形高亮角标。"""
        left, right = rect.left(), rect.right()
        top, bottom = rect.top(), rect.bottom()
        for cx0, cy0, sx0, sy0 in (
            (left, top, 1.0, 1.0),
            (right, top, -1.0, 1.0),
            (left, bottom, 1.0, -1.0),
            (right, bottom, -1.0, -1.0),
        ):
            painter.drawLine(
                QtCore.QPointF(cx0, cy0),
                QtCore.QPointF(cx0 + sx0 * length, cy0),
            )
            painter.drawLine(
                QtCore.QPointF(cx0, cy0),
                QtCore.QPointF(cx0, cy0 + sy0 * length),
            )

    @staticmethod
    def _halo_box(
        painter: QtGui.QPainter,
        rect: QtCore.QRectF,
        color: QtGui.QColor,
        label: str,
        *,
        dash: bool = False,
        width: float = 2.2,
        chip: bool = True,
    ) -> None:
        """源码 lab ``box()`` 的同款画法：黑描边打底 + 彩色线 + 框上方标签。

        实机背景有草地/树木/云，单根细彩线几乎看不见（用户反馈太细）；
        先铺一层半透明黑边加粗对比，标签用极简半透明底条避免压线看不清。
        """
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QPen(qcolor(SHADOW, 0.70), width + 2.4))
        painter.drawRect(rect)
        pen = QtGui.QPen(color, width)
        if dash:
            pen.setStyle(QtCore.Qt.DashLine)
        painter.setPen(pen)
        painter.drawRect(rect)
        if not label:
            return
        font = theme_font(9, mono=True)
        font.setBold(True)
        painter.setFont(font)
        anchor = QtCore.QPointF(rect.left() + 3.0, max(14.0, rect.top() - 5.0))
        if chip:
            metrics = painter.fontMetrics()
            width_px = metrics.horizontalAdvance(label)
            chip_rect = QtCore.QRectF(
                anchor.x() - 3.0,
                anchor.y() - metrics.ascent() - 2.0,
                width_px + 7.0,
                metrics.height() + 3.0,
            )
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(_OVERLAY_BG)
            painter.drawRoundedRect(chip_rect, 3.0, 3.0)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(color)
            painter.drawText(anchor, label)
            return
        painter.setPen(qcolor(SHADOW, 0.82))
        painter.drawText(anchor + QtCore.QPointF(1.0, 1.0), label)
        painter.setPen(color)
        painter.drawText(anchor, label)

    @staticmethod
    def _feet_marker(
        painter: QtGui.QPainter, point: QtCore.QPointF, color: QtGui.QColor | None = None
    ) -> None:
        """源码 ``draw_predicted_feet`` 的等价物：十字 + 圆环 + 深色描边。"""
        painter.setBrush(QtCore.Qt.NoBrush)
        dark = QtGui.QPen(qcolor(SHADOW, 0.78), 4.5)
        painter.setPen(dark)
        painter.drawLine(
            QtCore.QPointF(point.x() - 11.0, point.y()),
            QtCore.QPointF(point.x() + 11.0, point.y()),
        )
        painter.drawLine(
            QtCore.QPointF(point.x(), point.y() - 11.0),
            QtCore.QPointF(point.x(), point.y() + 11.0),
        )
        painter.drawEllipse(point, 9.0, 9.0)
        pen = QtGui.QPen(color if color is not None else _CV_FEET, 2.2)
        painter.setPen(pen)
        painter.drawLine(
            QtCore.QPointF(point.x() - 11.0, point.y()),
            QtCore.QPointF(point.x() + 11.0, point.y()),
        )
        painter.drawLine(
            QtCore.QPointF(point.x(), point.y() - 11.0),
            QtCore.QPointF(point.x(), point.y() + 11.0),
        )
        painter.drawEllipse(point, 9.0, 9.0)

    def _paint_status_compact(
        self,
        painter: QtGui.QPainter,
        snapshot: UIStateSnapshot,
        vision,
        fused_count: int,
        metrics,
        pill_h: float,
        gap_x: float,
        margin: float,
    ) -> None:
        """简洁模式：顶部仅 1 行紧凑状态条，异常/聚怪/瞬移活跃时动态追加高亮徽章。"""
        owner = str(snapshot.control_owner or "—")
        items: list[tuple[str, QtGui.QColor]] = [
            (f"掌权 {owner_label(owner)}", _OWNER_COLORS.get(owner, _TEXT))
        ]
        guard_item = _guard_capsule_item(snapshot)
        if guard_item is not None:
            items.append(guard_item)
        bar = snapshot.status_bar
        if bar is None or not bar.available:
            items.append(("HP·MP 未识别", _WARNING if bar is not None and bar.occluded else _MUTED))
        else:
            hp = "—" if bar.hp_pct is None else f"{bar.hp_pct:.0f}%"
            mp = "—" if bar.mp_pct is None else f"{bar.mp_pct:.0f}%"
            items.append((f"HP {hp} · MP {mp}", _DANGER if bar.occluded else _TEXT))
        combat = snapshot.combat or {}
        reason = ""
        if isinstance(combat, dict) and combat:
            reason = str(combat.get("reason", "") or "—")
            locked = " · 硬直" if combat.get("cast_locked") else ""
            items.append((f"打怪 {reason}{locked}", _OWNER_COLORS.get("Combat", _TEXT)))
            features = combat.get("features")
            if isinstance(features, dict) and features:
                if features.get("clustering_enabled"):
                    settle = float(features.get("clustering_settle_sec") or 0.0)
                    cool = float(features.get("clustering_cooldown_sec") or 0.0)
                    if reason == "cluster_settle" or settle > 0.0:
                        items.append((f"聚怪 等待聚拢 {settle:.1f}s", _WARNING))
                    elif cool > 0.0:
                        items.append((f"聚怪 冷却 {cool:.1f}s", _WARNING))
                    elif reason == "cluster_lure" or features.get("clustering_lure_active"):
                        items.append(("聚怪 走位中", _ACCENT))
                if features.get("teleport_enabled"):
                    cool = float(features.get("teleport_cooldown_sec") or 0.0)
                    if features.get("teleport_active") or reason == "combat:teleport_confirm_wait":
                        items.append(("瞬移 确认中", _ACCENT))
                    elif cool > 0.0:
                        items.append((f"瞬移 冷却 {cool:.1f}s", _WARNING))
        if vision is not None:
            age = (
                "—"
                if vision.batch_ts is None
                else f"{max(0.0, snapshot.ts - vision.batch_ts) * 1000.0:.0f}ms"
            )
            items.append(
                (
                    f"批次龄 {age}",
                    _TEXT if vision.usable_for_attack else _WARNING,
                )
            )
        if self._blank_since is not None:
            held = max(0.0, time.perf_counter() - self._blank_since) * 1000.0
            items.append((f"采集断流 {held:.0f}ms × {self.stall_count}", _DANGER))
        if "status_bar_occluded" in (snapshot.alerts or ()):
            items.append(("状态栏遮挡", _DANGER))
        x = margin
        y = margin
        for text, color in items:
            width = 9.0 * 2 + 6.0 + 5.0 + metrics.horizontalAdvance(text)
            if x > margin and x + width > self.width() - margin:
                break  # 窗口较窄时宁可不画末尾次要徽章，也绝不换行叠压画面
            rect = QtCore.QRectF(x, y, width, pill_h)
            radius = pill_h / 2.0
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(_OVERLAY_BG)
            painter.drawRoundedRect(rect, radius, radius)
            border = QtGui.QColor(color)
            border.setAlpha(110)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(border, 1.0))
            painter.drawRoundedRect(rect, radius, radius)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QtCore.QPointF(x + 9.0 + 3.0, y + pill_h / 2.0), 3.0, 3.0)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(_TEXT)
            baseline = y + pill_h / 2.0 + metrics.ascent() / 2.0 - 1.0
            painter.drawText(QtCore.QPointF(x + 9.0 + 6.0 + 5.0, baseline), text)
            x += width + gap_x

    def _paint_status(
        self,
        painter: QtGui.QPainter,
        snapshot: UIStateSnapshot,
        vision,
        fused_count: int,
    ) -> None:
        """左上/右上角：半透明紧凑胶囊角标（不遮挡画面中央游戏区域）。

        精简为关键信息：掌权层、HP/MP、打怪状态与当前技能、批次龄、YOLO/CV
        耗时、融合目标数；次要诊断（相机位移/光流内点/交接次数）不再常驻。
        """
        font = theme_font(9, mono=True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        dot_r = 3.0
        pad_x = 9.0
        pill_h = 21.0
        gap_x = 6.0
        gap_y = 5.0
        margin = 8.0
        compact = self.view_mode != "debug"

        owner = str(snapshot.control_owner or "—")
        owner_color = _OWNER_COLORS.get(owner, _TEXT)
        if compact:
            self._paint_status_compact(
                painter, snapshot, vision, fused_count, metrics, pill_h, gap_x, margin
            )
            return

        def pill_width(text: str) -> float:
            return pad_x * 2 + dot_r * 2 + 5.0 + metrics.horizontalAdvance(text)

        def draw_pill(x: float, y: float, text: str, color: QtGui.QColor) -> float:
            width = pill_width(text)
            rect = QtCore.QRectF(x, y, width, pill_h)
            radius = pill_h / 2.0
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(_OVERLAY_BG)
            painter.drawRoundedRect(rect, radius, radius)
            border = QtGui.QColor(color)
            border.setAlpha(110)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(border, 1.0))
            painter.drawRoundedRect(rect, radius, radius)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(
                QtCore.QPointF(x + pad_x + dot_r, y + pill_h / 2.0), dot_r, dot_r
            )
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(_TEXT)
            baseline = y + pill_h / 2.0 + metrics.ascent() / 2.0 - 1.0
            painter.drawText(
                QtCore.QPointF(x + pad_x + dot_r * 2 + 5.0, baseline), text
            )
            return width

        left_items: list[tuple[str, QtGui.QColor]] = [
            (f"掌权 {owner_label(owner)}", owner_color)
        ]
        guard_item = _guard_capsule_item(snapshot)
        if guard_item is not None:
            left_items.append(guard_item)
        bar = snapshot.status_bar
        if bar is None:
            left_items.append(("HP/MP 未配置或未识别", _MUTED))
        else:
            hp = "—" if bar.hp_pct is None else f"{bar.hp_pct:.0f}%"
            mp = "—" if bar.mp_pct is None else f"{bar.mp_pct:.0f}%"
            mood = _TEXT
            suffix = ""
            if bar.occluded:
                mood, suffix = _DANGER, " · 血条被遮挡"
            elif not bar.available:
                mood, suffix = _MUTED, " · 状态栏未识别"
            left_items.append((f"HP {hp} · MP {mp}{suffix}", mood))
        combat = snapshot.combat or {}
        if combat:
            reason = str(combat.get("reason", "") or "—")
            skill = str(combat.get("skill", "") or "—")
            locked = "硬直锁" if combat.get("cast_locked") else "可出招"
            left_items.append(
                (
                    f"打怪 {reason} · 技能 {skill} · {locked}",
                    _OWNER_COLORS.get("Combat", _TEXT),
                )
            )
            features = combat.get("features")
            if isinstance(features, dict) and features:
                if features.get("clustering_enabled"):
                    settle = float(features.get("clustering_settle_sec") or 0.0)
                    cool = float(features.get("clustering_cooldown_sec") or 0.0)
                    if reason == "cluster_settle" or settle > 0.0:
                        cluster_text, cluster_color = f"聚怪 等待聚拢 {settle:.1f}s", _WARNING
                    elif cool > 0.0:
                        cluster_text, cluster_color = f"聚怪 冷却 {cool:.1f}s", _WARNING
                    elif reason == "cluster_lure" or features.get("clustering_lure_active"):
                        cluster_text, cluster_color = (
                            "聚怪 走位中",
                            _OWNER_COLORS.get("Combat", _TEXT),
                        )
                    else:
                        cluster_text, cluster_color = "聚怪 待命", _MUTED
                    left_items.append((cluster_text, cluster_color))
                if features.get("teleport_enabled"):
                    cool = float(features.get("teleport_cooldown_sec") or 0.0)
                    tp_key = str(features.get("teleport_key") or "—")
                    if features.get("teleport_active") or reason == "combat:teleport_confirm_wait":
                        tp_text, tp_color = "瞬移 确认中", _OWNER_COLORS.get("Combat", _TEXT)
                    elif cool > 0.0:
                        tp_text, tp_color = f"瞬移 冷却 {cool:.1f}s", _WARNING
                    elif not features.get("teleport_available"):
                        tp_text, tp_color = "瞬移 不可用", _MUTED
                    else:
                        tp_text, tp_color = f"瞬移 就绪({tp_key})", _TEXT
                    left_items.append((tp_text, tp_color))
        if self._status:
            left_items.append((self._status, _MUTED))
        if self._blank_since is not None:
            held = max(0.0, time.perf_counter() - self._blank_since) * 1000.0
            left_items.append((f"采集断流 {held:.0f}ms × {self.stall_count}", _DANGER))

        right_items: list[tuple[str, QtGui.QColor]] = []
        if vision is not None:
            age = (
                "—"
                if vision.batch_ts is None
                else f"{max(0.0, snapshot.ts - vision.batch_ts) * 1000.0:.0f}ms"
            )
            right_items.append(
                (
                    f"批次龄 {age} · 可攻击{'是' if vision.usable_for_attack else '否'}"
                    f" · 桥接{'是' if vision.bridged else '否'}",
                    _TEXT if vision.usable_for_attack else _WARNING,
                )
            )
        perf = snapshot.perf
        right_items.append(
            (
                f"YOLO {perf.get('yolo_ms', 0.0):.1f}ms · CV {perf.get('cv_ms', 0.0):.1f}ms"
                f" · 融合目标 {fused_count}",
                _TEXT,
            )
        )

        # 左列逐行排布：单行超宽自动换行，避免横贯画面中央。
        left_x = margin
        left_y = margin
        row_limit = max(margin + 140.0, self.width() * 0.52)
        for text, color in left_items:
            width = pill_width(text)
            if left_x > margin and left_x + width > row_limit:
                left_x = margin
                left_y += pill_h + gap_y
            left_x += draw_pill(left_x, left_y, text, color) + gap_x
        right_y = margin
        for text, color in right_items:
            width = pill_width(text)
            draw_pill(max(margin, self.width() - margin - width), right_y, text, color)
            right_y += pill_h + gap_y


class HudWindow(QtWidgets.QMainWindow):
    """最小 HUD：拓扑/寻路页 + 视觉融合预览页，12Hz 只读刷新。"""

    def __init__(
        self,
        snapshot_provider,
        topology_provider,
        refresh_hz: float = 12.0,
        on_close=None,
        compiled_provider=None,
        offline_map_id: int | None = None,
        frame_provider=None,
        snapshot_frame_provider=None,
        minimap_geometry_provider=None,
        vision_status_provider=None,
        command_sink=None,
        penalty_provider=None,
        config_dir=None,
        manual=None,
        single_mode: bool = False,
    ) -> None:
        super().__init__()
        self._snapshot_provider = snapshot_provider
        self._topology_provider = topology_provider
        # HUD 与右侧守卫下拉共用同一份只读拓扑缓存：同一 map_id 只向 provider 取一次。
        self._topology_cache: dict[object, PlatformMap] = {}
        self._on_close = on_close
        self._compiled_provider = compiled_provider
        self._offline_map_id = offline_map_id
        self._frame_provider = frame_provider
        # 实时小地图 PiP 优先用「与最新快照同帧」的底图（对齐 minimap_view.inner_box），
        # 未注入时退回 frame_provider。
        self._snapshot_frame_provider = snapshot_frame_provider
        self._minimap_geometry_provider = minimap_geometry_provider
        self._vision_status_provider = vision_status_provider
        self._command_sink = command_sink
        self._penalty_provider = penalty_provider
        self._config_dir = config_dir
        self._ui_pref_path = (
            Path(config_dir) / "ui_preferences.json" if config_dir is not None else None
        )
        self._ui_prefs = self._read_ui_prefs()
        self._manual = manual
        self._single_mode = bool(single_mode)
        # 单机人工接管窗口态：控制台置顶不抢焦点，游戏保持前台接收键盘。
        self._single_manual_window = False
        self._single_manual_base_exstyle = 0
        self._render_enabled = True
        self._map_id: int | None = None
        self._topology: PlatformMap | None = None
        self._compiled: CompiledMap | None = None
        # 快照停滞检测：引擎每次发布都会换新对象；若一直读到同一份快照，
        # 说明采集/感知线程已经停了，UI 必须显式告警。
        self._last_snapshot = None
        self._last_snapshot_at = time.perf_counter()
        # 刷新降本：文本缓存（无变化不 setText）、面板 5Hz 节流、拓扑画布去重。
        self._label_text_cache: dict[int, str] = {}
        self._panel_refresh_at = 0.0
        self._panel_stale_text: str | None = None
        self._stale_shown: bool | None = None
        self._stale_text_cache: str | None = None
        self._canvas_key: tuple | None = None
        refresh_hz = min(15.0, max(10.0, float(refresh_hz)))

        self.setWindowTitle("Maplebot 控制台")
        apply_theme()
        self._panel_collapsed = False
        self._panel_last_width = 480

        self.canvas = TopologyCanvas()
        self.canvas.minimap_geometry_provider = self._minimap_geometry_provider
        self.vision_canvas = VisionCanvas()
        self._apply_ui_prefs_to_canvases()
        self.canvas.on_view_changed = self._save_ui_prefs
        self.canvas.penalty_provider = self._penalty_provider
        self.vision_canvas.set_manual_controller(manual)
        self.vision_canvas.on_manual_exit = self._end_manual
        self.vision_canvas.on_emergency = self._post_manual_emergency
        self.vision_canvas.on_click_through = self._set_single_click_through
        self.manual_button = QtWidgets.QPushButton("人工接管（键鼠）")
        self.manual_button.setObjectName("secondary")
        self.manual_button.setCheckable(True)
        self.manual_button.setFixedHeight(24)
        self.manual_button.setEnabled(manual is not None)
        # 不让按钮抢走画布焦点；否则点击“结束接管”会先触发 focusOut，再被按钮重新勾上。
        self.manual_button.setFocusPolicy(QtCore.Qt.NoFocus)
        self.manual_button.toggled.connect(self._toggle_manual)
        # 说明文案控件保留供状态同步/测试读取，但不再显示在界面上（用户要求去掉按钮注释）。
        self.manual_status = QtWidgets.QLabel(self._manual_idle_text())
        self.manual_status.setObjectName("summary")
        self.manual_status.setVisible(False)
        self.vision_label = QtWidgets.QLabel("—")
        self.vision_label.setObjectName("visionFooterLeft")
        self.vision_label.setTextFormat(QtCore.Qt.RichText)
        self.vision_label.setFont(theme_font(9))
        self.vision_label.setWordWrap(False)
        self.vision_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self.vision_hint_label = QtWidgets.QLabel("")
        self.vision_hint_label.setObjectName("visionFooterHint")
        self.vision_hint_label.setFont(theme_font(9))
        self.vision_hint_label.setWordWrap(False)
        self.vision_hint_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.vision_hint_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred
        )
        # 视觉页底栏：左侧融合目标摘要 + 右侧帧尺寸/缩放/操作提示（同一行）。
        self.vision_footer = QtWidgets.QFrame()
        self.vision_footer.setObjectName("visionFooter")
        self.vision_footer.setFixedHeight(28)
        vision_footer_layout = QtWidgets.QHBoxLayout(self.vision_footer)
        vision_footer_layout.setContentsMargins(10, 6, 10, 6)
        vision_footer_layout.setSpacing(SPACE_MD)
        vision_footer_layout.addWidget(self.vision_label, 1)
        vision_footer_layout.addWidget(self.vision_hint_label, 0)
        # 预览工具条：人工接管置首 + 简洁/调试预设 + 按需图层开关（状态写入本地 UI 偏好）。
        # 放入 Tab 栏右侧空白区，仅视觉融合预览页激活时显示。
        self.vision_toolbar_frame = QtWidgets.QFrame()
        self.vision_toolbar_frame.setObjectName("visionToolbar")
        self.vision_toolbar_frame.setFixedHeight(32)
        self.vision_toolbar_frame.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        vision_toolbar = QtWidgets.QHBoxLayout(self.vision_toolbar_frame)
        vision_toolbar.setContentsMargins(8, 3, 8, 3)
        vision_toolbar.setSpacing(6)
        vision_toolbar.addWidget(self.manual_button, 0, QtCore.Qt.AlignVCenter)
        vision_toolbar.addSpacing(SPACE_XS)
        vision_toolbar.addWidget(QtWidgets.QLabel("预览"))
        self.vision_mode_combo = QtWidgets.QComboBox()
        self.vision_mode_combo.addItem("简洁", "compact")
        self.vision_mode_combo.addItem("调试", "debug")
        self.vision_mode_combo.setToolTip(
            "简洁：极简怪物框 + 生效脚底点 + 精简攻击范围；调试：显示全部诊断叠加层"
        )
        self.vision_mode_combo.setMaximumWidth(88)
        self.vision_mode_combo.currentIndexChanged.connect(self._on_vision_mode_changed)
        vision_toolbar.addWidget(self.vision_mode_combo)
        self.vision_layer_checks: dict[str, QtWidgets.QCheckBox] = {}
        for key, title, tip in (
            ("attack_range", "攻击范围", "显示技能攻击/治疗判定范围框"),
            ("monsters", "怪物框", "显示融合后的怪物框与名称"),
            ("intent", "战斗意图", "显示锁定目标连线/准星、走位旗标与贴边拒战警示"),
            ("intent_ranges", "追击/聚怪框", "显示追击范围框与聚怪扫描窗（简洁模式默认关）"),
            ("yolo", "角色YOLO", "显示 YOLO 主角色框与脚底"),
            ("cv", "角色CV", "显示 CV 人物框、名牌框与特征框"),
            ("minimap", "小地图", "显示小地图内画布框与人物黄点"),
        ):
            box = QtWidgets.QCheckBox(title)
            box.setToolTip(tip)
            box.setFocusPolicy(QtCore.Qt.NoFocus)
            box.setChecked(self.vision_canvas.layer_visible(key))
            box.toggled.connect(lambda checked, name=key: self._on_vision_layer_toggled(name, checked))
            self.vision_layer_checks[key] = box
            vision_toolbar.addWidget(box)
        vision_toolbar.addStretch(1)
        self._sync_vision_toolbar()

        # 右侧配置面板先构建：它的顶栏 / 横幅 / 底部状态条会被取出合并为全局布局，
        # 避免 HUD 与控制面板各画一套重复状态区。
        self.panel = ControlPanel(
            snapshot_provider=self._snapshot_provider,
            command_sink=self._command_sink,
            penalty_provider=self._penalty_provider,
            topology_provider=self._lookup_topology,
            on_render_toggle=self.set_render_enabled,
            config_dir=self._config_dir,
            # 标定窗口必须复用引擎这一路帧：自开采集卡会抢设备导致预览断流。
            frame_provider=self._frame_provider,
        )
        self._header_bar = self.panel.take_header_bar()
        # 运行状态胶囊固定按两行高度预留，避免状态数量变化时顶栏高度跳动。
        self._header_bar.setMinimumHeight(58)
        self._banner = self.panel.take_banner()
        status_label = self.panel.take_status_label()
        # 测试/外部仍按原属性名读取连接行与停滞告警：与顶栏/横幅复用同一控件。
        self.link_label = self.panel._link_label
        self.stale_label = self.panel._stale_label

        header_layout = self.panel._header_layout
        # 单行顶栏：Maplebot + 地图/就绪徽章 + HP·MP 胶囊；右侧运行状态胶囊 +
        # 紧凑双行连接徽章 + 1px 分隔线 + 操作按钮。
        self.brand_label = QtWidgets.QLabel("Maplebot")
        self.brand_label.setObjectName("brand")
        header_layout.insertWidget(0, self.brand_label)
        self.brand_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed
        )
        header_layout.setAlignment(self.brand_label, QtCore.Qt.AlignVCenter)
        self.map_ready_label = QtWidgets.QLabel("地图 —", self._header_bar)
        self.map_ready_label.setObjectName("mapBadge")
        self.map_ready_label.setTextFormat(QtCore.Qt.RichText)
        self.map_ready_label.setFont(theme_font(9))
        self.map_ready_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed
        )
        self.map_ready_label.setToolTip("当前地图中文名/ID 与就绪状态（完整性能诊断见 Maplebot 悬停提示）")
        header_layout.insertWidget(1, self.map_ready_label)
        header_layout.setAlignment(self.map_ready_label, QtCore.Qt.AlignVCenter)
        self.vitals_label = QtWidgets.QLabel("HP — · MP —")
        self.vitals_label.setObjectName("vitalsCapsule")
        self.vitals_label.setToolTip("状态栏 HP/MP 读数（只读）")
        self.vitals_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed
        )
        header_layout.insertWidget(2, self.vitals_label)
        header_layout.setAlignment(self.vitals_label, QtCore.Qt.AlignVCenter)
        # 地图/就绪/性能诊断仍写入 top_label（读取兼容）并挂在品牌 Tooltip 上。
        self.top_label = QtWidgets.QLabel("等待感知数据…", self._header_bar)
        self.top_label.setObjectName("summary")
        self.top_label.setWordWrap(False)
        self.top_label.hide()
        self.run_label = _StatusCapsuleBar()
        self.run_label.setMinimumWidth(300)
        self.run_label.set_items([])
        link_block = self.panel._link_block
        header_layout.removeWidget(link_block)
        header_layout.insertStretch(4, 1)
        header_layout.insertWidget(5, self.run_label)
        header_layout.setAlignment(self.run_label, QtCore.Qt.AlignVCenter)
        header_layout.setAlignment(self.panel._owner_label, QtCore.Qt.AlignVCenter)
        header_layout.insertWidget(6, link_block)
        header_layout.setAlignment(link_block, QtCore.Qt.AlignVCenter)
        self._header_divider = self.panel._header_divider
        header_layout.removeWidget(self._header_divider)
        header_layout.insertWidget(7, self._header_divider, 0, QtCore.Qt.AlignVCenter)
        self.panel_toggle_button = QtWidgets.QPushButton("收起▸")
        self.panel_toggle_button.setObjectName("ghost")
        self.panel_toggle_button.setFocusPolicy(QtCore.Qt.NoFocus)
        self.panel_toggle_button.setToolTip("折叠/展开右侧配置面板，方便挂机时只看大画布")
        self.panel_toggle_button.clicked.connect(lambda: self._toggle_panel_collapsed())
        header_layout.addWidget(self.panel_toggle_button)

        self.bottom_label = QtWidgets.QLabel("—")
        self.bottom_label.setObjectName("bottomLabel")
        self.bottom_label.setTextFormat(QtCore.Qt.RichText)
        self.bottom_label.setFont(theme_font(9, mono=True))
        self.bottom_label.setWordWrap(False)
        self.bottom_label.setSizePolicy(
            QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Preferred
        )
        self.bottom_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        topology_tab = QtWidgets.QWidget()
        topology_layout = QtWidgets.QVBoxLayout(topology_tab)
        topology_layout.setContentsMargins(10, 10, 10, 10)
        topology_layout.setSpacing(6)
        topology_layout.addWidget(self.canvas, 1)

        vision_tab = QtWidgets.QWidget()
        vision_layout = QtWidgets.QVBoxLayout(vision_tab)
        vision_layout.setContentsMargins(8, 4, 8, 4)
        vision_layout.setSpacing(4)
        # 工具条成为画布正上方独立一行（固定 32px），不再塞进 Tab CornerWidget
        # 挤压 Tab 栏；天然只在视觉页显示。
        vision_layout.addWidget(self.vision_toolbar_frame, 0)
        self.vision_canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        vision_layout.addWidget(self.vision_canvas, 0)
        vision_layout.addWidget(self.vision_footer, 0)
        vision_layout.addStretch(1)
        self._vision_tab = vision_tab
        self._vision_layout = vision_layout
        self._vision_canvas_height = 0

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("mainTabs")
        self.tabs.setDocumentMode(True)
        # 关闭 Fusion 默认基线，避免深色界面上出现一条白色横线。
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setElideMode(QtCore.Qt.ElideNone)
        exp_tab = QtWidgets.QWidget()
        exp_layout = QtWidgets.QVBoxLayout(exp_tab)
        exp_layout.setContentsMargins(10, 10, 10, 10)
        exp_layout.setSpacing(6)
        # 经验历史落盘跟着 config_dir 走：生产在 config/exp_history.json，测试用临时目录隔离。
        self.exp_panel = ExpPanel(
            clock=time.perf_counter,
            history_path=(
                Path(self._config_dir) / "exp_history.json"
                if self._config_dir is not None
                else None
            ),
        )
        exp_layout.addWidget(self.exp_panel, 1)
        self.tabs.addTab(topology_tab, "拓扑 / 寻路")
        self.tabs.addTab(vision_tab, "视觉融合预览")
        self.tabs.addTab(exp_tab, "经验统计")
        # 工具条已在视觉页内画布上方；CornerWidget 保留为空。
        self.vision_toolbar_frame.setVisible(False)

        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.addWidget(self.tabs)
        self._splitter.addWidget(self.panel)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setSizes([880, 480])
        self._splitter.splitterMoved.connect(lambda *_: self._sync_vision_canvas_height())

        central = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._header_bar)
        root_layout.addWidget(self._banner)
        root_layout.addWidget(self._splitter, 1)
        footer = QtWidgets.QFrame()
        footer.setObjectName("bottomBar")
        footer_layout = QtWidgets.QHBoxLayout(footer)
        footer_layout.setContentsMargins(SPACE_MD, 4, SPACE_MD, 4)
        footer_layout.setSpacing(SPACE_MD)
        status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        status_label.setWordWrap(False)
        status_label.setTextInteractionFlags(QtCore.Qt.NoTextInteraction)
        footer_layout.addWidget(status_label, 1)
        footer_layout.addWidget(self.bottom_label, 0)
        root_layout.addWidget(footer)
        self.setCentralWidget(central)
        # 画布右键只产出世界坐标与边键，真正的编辑/落盘在配置面板里完成。
        self.canvas.on_add_waypoint = self.panel.add_waypoint
        self.canvas.on_delete_waypoint = self.panel.delete_waypoint_near
        self.canvas.on_toggle_edge = self.panel.toggle_edge
        self.canvas.edge_disabled_predicate = self.panel.is_edge_disabled
        # 默认高度贴合 16:9 预览画面 + 顶栏/底栏，避免视觉预览页下方出现大片空白。
        self.resize(1400, 700)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(int(round(1000.0 / refresh_hz)))
        self._timer.timeout.connect(self.refresh_once)
        self._timer.start()

        # 预览专用 30Hz 轻量定时器：只在视觉页可见且渲染开启时检查最新帧引用，
        # 有新帧才转图重绘；快照/文字/面板仍走 15Hz 的 refresh_once。
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setInterval(33)
        self._preview_timer.timeout.connect(self._refresh_preview_frame)
        self._preview_timer.start()

        self._manual_timer = QtCore.QTimer(self)
        self._manual_timer.setInterval(250)
        self._manual_timer.timeout.connect(self._manual_tick)
        self._manual_ending = False
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._update_vision_toolbar_visibility()

    @property
    def refresh_interval_ms(self) -> int:
        return self._timer.interval()

    # ---- 本地 UI 偏好（视觉图层 / 拓扑筛选，纯显示不碰业务） ----------------

    def _read_ui_prefs(self) -> dict:
        path = getattr(self, "_ui_pref_path", None)
        if path is None:
            return {}
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _apply_ui_prefs_to_canvases(self) -> None:
        prefs = self._ui_prefs if isinstance(self._ui_prefs, dict) else {}
        topo = prefs.get("topology")
        if isinstance(topo, dict):
            mode = topo.get("mode")
            if mode:
                self.canvas.set_view_mode(str(mode))
            actions = topo.get("actions")
            if isinstance(actions, dict):
                for action, visible in actions.items():
                    self.canvas.set_action_visible(str(action), bool(visible))
            show_pip = topo.get("show_minimap_pip")
            if isinstance(show_pip, bool):
                self.canvas.set_minimap_pip_visible(show_pip, notify=False)
            show_intent = topo.get("show_combat_intent")
            if isinstance(show_intent, bool):
                self.canvas.set_combat_intent_visible(show_intent, notify=False)
        vision = prefs.get("vision")
        if isinstance(vision, dict):
            mode = vision.get("mode")
            if mode:
                self.vision_canvas.set_view_mode(str(mode))
            layers = vision.get("layers")
            if isinstance(layers, dict):
                for name, visible in layers.items():
                    self.vision_canvas.set_layer(str(name), bool(visible))

    def _save_ui_prefs(self) -> None:
        path = getattr(self, "_ui_pref_path", None)
        if path is None:
            return
        data = {
            "topology": {
                "mode": self.canvas.view_mode,
                "actions": self.canvas.action_visibility,
                "show_minimap_pip": bool(self.canvas.show_minimap_pip),
                "show_combat_intent": bool(self.canvas.show_combat_intent),
            },
            "vision": {
                "mode": self.vision_canvas.view_mode,
                "layers": dict(self.vision_canvas.layers),
            },
        }
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
        except OSError:
            pass

    def _sync_vision_toolbar(self) -> None:
        combo = getattr(self, "vision_mode_combo", None)
        if combo is None:
            return
        combo.blockSignals(True)
        index = combo.findData(self.vision_canvas.view_mode)
        combo.setCurrentIndex(max(0, index))
        combo.blockSignals(False)
        for key, box in getattr(self, "vision_layer_checks", {}).items():
            box.blockSignals(True)
            box.setChecked(self.vision_canvas.layer_visible(key))
            box.blockSignals(False)

    def _on_vision_mode_changed(self, _index: int) -> None:
        mode = self.vision_mode_combo.currentData()
        self.vision_canvas.set_view_mode(str(mode or "compact"))
        self._sync_vision_toolbar()
        self._save_ui_prefs()

    def _on_vision_layer_toggled(self, name: str, checked: bool) -> None:
        self.vision_canvas.set_layer(name, bool(checked))
        self._save_ui_prefs()

    def _update_vision_toolbar_visibility(self, index: int | None = None) -> None:
        """预览工具条只跟随视觉融合预览页显示；其它页签不占 Tab 栏空间。"""
        current = self.tabs.currentIndex() if index is None else int(index)
        self.vision_toolbar_frame.setVisible(current == 1)

    def _update_vision_hint(self) -> None:
        """同步视觉页底栏右侧的帧尺寸/缩放/操作提示。"""
        self._set_label_text(self.vision_hint_label, self.vision_canvas.view_hint_text())

    def _sync_vision_canvas_height(self) -> None:
        """让预览画布按采集帧比例贴合窗口，消除四周大面积黑边。"""
        canvas = getattr(self, "vision_canvas", None)
        tab = getattr(self, "_vision_tab", None)
        layout = getattr(self, "_vision_layout", None)
        tabs = getattr(self, "tabs", None)
        if canvas is None or tab is None or layout is None:
            return
        if tabs is not None and tabs.currentIndex() != 1:
            return
        frame_width, frame_height = canvas.source_size()
        if frame_width <= 0 or frame_height <= 0:
            return
        margins = layout.contentsMargins()
        available_w = tab.width() - margins.left() - margins.right()
        footer_h = self.vision_footer.sizeHint().height()
        toolbar = getattr(self, "vision_toolbar_frame", None)
        toolbar_h = 0
        if toolbar is not None and not toolbar.isHidden():
            toolbar_h = toolbar.height() if toolbar.height() > 0 else toolbar.sizeHint().height()
        spacing = layout.spacing()
        spacing = spacing if spacing >= 0 else 0
        gaps = spacing * (2 if toolbar_h > 0 else 1)
        available_h = (
            tab.height()
            - margins.top()
            - margins.bottom()
            - footer_h
            - toolbar_h
            - gaps
        )
        if available_w <= 0 or available_h <= 0:
            return
        # 宽度交给布局自适应（不能固定宽度，否则会抬高窗口最小宽度触发“自动放大”循环）；
        # 只按当前宽度和帧比例固定高度，消除上下黑边。
        target_h = int(math.ceil(available_w * frame_height / float(frame_width)))
        target_h = max(120, min(target_h, available_h))
        if target_h == self._vision_canvas_height:
            return
        self._vision_canvas_height = target_h
        canvas.setFixedHeight(target_h)
        self._update_vision_hint()

    def _on_tab_changed(self, index: int) -> None:
        self._update_vision_toolbar_visibility(index)
        if index != 1 and self.manual_button.isChecked():
            self._end_manual()
        if index == 1:
            # 切到视觉页后由 12Hz 定时刷新拉一次最新帧（≤83ms）；这里不直接刷新，
            # 避免窗口布局未完成时提前绘制。
            self._sync_vision_canvas_height()
            QtCore.QTimer.singleShot(0, self._sync_vision_canvas_height)
            self.vision_canvas.update()
            self._update_vision_hint()
        if index == 2:
            # 经验页重新可见：立即用最新统计刷一次显示（隐藏期间仍按 1Hz 累计）。
            self.exp_panel.render_now()

    def _toggle_panel_collapsed(self, collapsed: bool | None = None) -> None:
        """折叠/展开右侧配置面板：挂机时收成一个开关按钮，留出整块大画布。"""
        target = (not self._panel_collapsed) if collapsed is None else bool(collapsed)
        if target == self._panel_collapsed:
            return
        self._panel_collapsed = target
        if target:
            sizes = self._splitter.sizes()
            if len(sizes) >= 2 and sizes[1] > 0:
                self._panel_last_width = int(sizes[1])
            self.panel.hide()
            self.panel_toggle_button.setText("展开◂")
        else:
            self.panel.show()
            total = max(1, self._splitter.width())
            width = max(430, min(self._panel_last_width, max(430, total - 360)))
            self._splitter.setSizes([max(320, total - width), width])
            self._sync_vision_canvas_height()
            self.panel_toggle_button.setText("收起▸")

    def nativeEvent(self, event_type, message):  # noqa: N802 - Qt 命名
        """单机接管时点击控制台不激活窗口（MA_NOACTIVATE），让游戏保持前台接收键盘。"""
        if self._single_manual_window:
            try:
                if bytes(event_type) == b"windows_generic_MSG":
                    msg = ctypes.cast(int(message), ctypes.POINTER(_WinMsg)).contents
                    if int(msg.message) == _WM_MOUSEACTIVATE:
                        return True, _MA_NOACTIVATE
            except Exception:
                pass
        return super().nativeEvent(event_type, message)

    def _enter_single_manual_window(self) -> None:
        """单机接管：控制台置顶并开启分层属性（方便鼠标穿透转发），不改变画面显示。"""
        if not self._single_mode or self._single_manual_window:
            return
        hwnd = int(self.winId())
        self._single_manual_base_exstyle = _get_exstyle(hwnd)
        self._single_manual_window = True
        # 置顶在前台游戏之上；分层属性先打开并保持完全不透明，后续只切换 TRASPARENT 位。
        _set_window_exstyle(hwnd, self._single_manual_base_exstyle | _WS_EX_LAYERED)
        _set_layered_alpha(hwnd, 255)
        _set_topmost(hwnd, True)

    def _exit_single_manual_window(self) -> None:
        if not self._single_mode or not self._single_manual_window:
            return
        hwnd = int(self.winId())
        self._single_manual_window = False
        ex = _get_exstyle(hwnd)
        _set_window_exstyle(hwnd, ex & ~(_WS_EX_LAYERED | _WS_EX_TRANSPARENT))
        _set_topmost(hwnd, False)
        # 结束接管后把控制台切回前台，方便继续点“恢复运行”等按钮。
        _focus_foreground_window(hwnd)

    def _set_single_click_through(self, active: bool) -> None:
        if not (self._single_mode and self._single_manual_window):
            return
        hwnd = int(self.winId())
        ex = _get_exstyle(hwnd)
        if active:
            ex |= _WS_EX_TRANSPARENT | _WS_EX_LAYERED
        else:
            ex &= ~_WS_EX_TRANSPARENT
        _set_window_exstyle(hwnd, ex)
        if active:
            # 分层属性需配合透明度保持整窗可见，只让鼠标命中穿透到下方游戏窗口。
            _set_layered_alpha(hwnd, 255)

    def _manual_idle_text(self) -> str:
        if self._manual is None:
            return "需要以 runtime --hud 启动才能人工接管"
        if self._single_mode:
            return "单机模式：点“人工接管”后游戏保持前台（键盘直接控制），控制台置顶；在预览画面点击/拖动/滚轮转发到游戏"
        return "点“人工接管”后，在预览画面内用键鼠直接控制游戏"

    def _toggle_manual(self, checked: bool) -> None:
        if checked:
            if self._manual is None:
                self._reset_manual_button()
                return
            if self._single_mode:
                # 先置顶再聚焦游戏，避免游戏窗口短暂盖住控制台。
                self._enter_single_manual_window()
            ok, reason = self._manual.begin()
            if not ok:
                if self._single_mode:
                    self._exit_single_manual_window()
                self._reset_manual_button()
                self.manual_status.setText(reason)
                get_bus().warn("manual", f"人工接管被拒绝：{reason}")
                return
            get_bus().info(
                "manual",
                "人工接管开始（单机预览页置顶操作：键盘直入前台游戏，鼠标经预览转发）"
                if self._single_mode
                else "人工接管开始（键鼠经 OVERRIDE 租约转发）",
            )
            if self._single_mode:
                self.vision_canvas.set_manual_active(True, single=True)
                self.manual_button.setText("结束接管")
                self.manual_status.setText(
                    "人工接管中：键盘直接控制游戏；在预览画面点击/拖动/滚轮转发到游戏；点“结束接管”退出"
                )
            else:
                self.vision_canvas.set_manual_active(True)
                self.vision_canvas.setFocus()
                self.manual_button.setText("结束接管（Esc）")
                self.manual_status.setText("人工接管中：在预览画面内用键鼠直接控制游戏，Esc 退出")
            self._manual_timer.start()
        else:
            self._end_manual()

    def _reset_manual_button(self) -> None:
        self.manual_button.blockSignals(True)
        self.manual_button.setChecked(False)
        self.manual_button.blockSignals(False)

    def _end_manual(self) -> None:
        if self._manual_ending:
            return
        was_active = self.manual_button.isChecked()
        self._manual_ending = True
        try:
            if self._manual is not None:
                self._manual.end()
            self._manual_timer.stop()
            self.vision_canvas.set_manual_active(False)
            if self._single_mode:
                self._exit_single_manual_window()
            self._reset_manual_button()
            self.manual_button.setText("人工接管（键鼠）")
            self.manual_status.setText(self._manual_idle_text())
            if was_active:
                get_bus().info(
                    "manual",
                    "人工接管结束（租约释放）" if self._single_mode else "人工接管结束（租约释放、全松键）",
                )
        finally:
            self._manual_ending = False

    def _manual_tick(self) -> None:
        if not self.manual_button.isChecked():
            self._manual_timer.stop()
            return
        if self._manual is None or not self._manual.renew():
            self._end_manual()
            self.manual_status.setText("人工接管已结束：租约失效或已急停")
            get_bus().warn("manual", "人工接管租约失效或已急停，自动释放")

    def _post_manual_emergency(self) -> None:
        get_bus().warn("manual", "人工接管中触发急停（F12）")
        try:
            if self._command_sink is not None:
                self._command_sink("emergency", {"reason": "manual"})
        except Exception:
            pass
        self._end_manual()

    def set_render_enabled(self, enabled: bool) -> None:
        """T6.1 省流开关：关掉后连采集帧引用都不再拉取。"""
        self._render_enabled = bool(enabled)
        self.vision_canvas.set_render_enabled(self._render_enabled)

    def _refresh_minimap_pip(self, snapshot, now: float) -> None:
        """左上角实时小地图：仅开关开启且处于拓扑/寻路页时才裁剪最新帧（只读）。"""
        if not self.canvas.show_minimap_pip:
            self.canvas.update_minimap_pip(None, None, now)
            return
        if self.tabs.currentIndex() != 0 or self.isMinimized():
            return
        if snapshot is None:
            self.canvas.update_minimap_pip(None, None, now)
            return
        view = getattr(snapshot, "minimap_view", None)
        inner_box = getattr(view, "inner_box", None) if view is not None else None
        frame_now = None
        if inner_box and self._render_enabled:
            provider = self._snapshot_frame_provider or self._frame_provider
            if provider is not None:
                try:
                    frame_now = provider()
                except Exception:
                    frame_now = None
        self.canvas.update_minimap_pip(snapshot, frame_now, now)

    def _refresh_preview_frame(self) -> bool:
        """30Hz 预览刷新：只在视觉页可见且渲染开启时拉最新帧，无新帧不重绘。"""
        if not self._render_enabled or self._frame_provider is None:
            return False
        if self.tabs.currentIndex() != 1 or self.isMinimized() or not self.isVisible():
            return False
        try:
            frame = self._frame_provider()
        except Exception:
            return False
        return self.vision_canvas.set_frame(frame)

    def _set_label_text(self, label: QtWidgets.QLabel, text: str) -> None:
        """只在文本变化时 setText，避免每次刷新触发无用的布局/重绘。"""
        key = id(label)
        if self._label_text_cache.get(key) == text:
            return
        self._label_text_cache[key] = text
        label.setText(text)

    def _set_top_info(self, text: str) -> None:
        """地图/就绪/性能诊断：写入隐藏 top_label（读取兼容）并挂到品牌 Tooltip。"""
        self._set_label_text(self.top_label, text)
        if self.brand_label.toolTip() != text:
            self.brand_label.setToolTip(text)

    def _set_map_badge(self, html: str) -> None:
        self._set_label_text(self.map_ready_label, html)

    @staticmethod
    def _format_map_badge(snapshot: UIStateSnapshot) -> str:
        map_id = snapshot.map_id if snapshot.map_id is not None else "—"
        map_name = _map_display_name(snapshot.map_id)
        ready = bool(snapshot.ready)
        tone = SUCCESS if ready else DANGER
        if map_name:
            return (
                f'<span style="color:{tone};">●</span>'
                f'<span style="color:{TEXT_STRONG};"> {map_name}</span>'
                f'<span style="color:{MUTED};"> {map_id}</span>'
            )
        return (
            f'<span style="color:{tone};">●</span>'
            f'<span style="color:{TEXT_STRONG};"> {map_id}</span>'
        )

    def _update_vitals(self, snapshot) -> None:
        """顶栏合并 HP·MP 胶囊：只读快照里的状态栏读数。"""
        bar = None if snapshot is None else snapshot.world.status_bar
        if bar is None:
            self._set_label_text(self.vitals_label, "HP — · MP —")
            self.vitals_label.setToolTip("状态栏未配置或未识别")
            return
        hp = "—" if bar.hp_pct is None else f"{bar.hp_pct:.0f}%"
        mp = "—" if bar.mp_pct is None else f"{bar.mp_pct:.0f}%"
        self._set_label_text(self.vitals_label, f"HP {hp} · MP {mp}")
        detail = f"HP {hp} / MP {mp}"
        if bar.occluded:
            detail += "（血条被遮挡）"
        elif not bar.available:
            detail += "（状态栏未识别）"
        self.vitals_label.setToolTip(detail)

    def _lookup_topology(self, map_id):
        if map_id is None:
            return None
        if map_id in self._topology_cache:
            return self._topology_cache[map_id]
        provider = self._topology_provider
        value = provider(map_id) if callable(provider) else None
        if value is not None:
            self._topology_cache[map_id] = value
        return value

    def refresh_once(self) -> None:
        """只做一次快照读取与重绘；不调用引擎计算接口。"""
        snapshot = self._snapshot_provider()
        now = time.perf_counter()
        snapshot_changed = snapshot is not self._last_snapshot
        if snapshot_changed:
            # 引擎每次发布都会换新对象；同一对象反复出现即说明快照没有更新。
            self._last_snapshot = snapshot
            self._last_snapshot_at = now
        stale_sec = None if snapshot is None else max(0.0, now - self._last_snapshot_at)
        self._update_stale(stale_sec)
        self._update_vitals(snapshot)
        stale_text = (
            snapshot_stale_text(stale_sec)
            if stale_sec is not None and stale_sec >= SNAPSHOT_STALE_SEC
            else ""
        )
        # 右侧面板降到 5Hz（明确限频，日志批量 flush/文本刷新控制在 ~200ms），
        # 仅在切图或停滞告警变化时立即刷新，避免随 15Hz 快照每帧全量重绘。
        map_changed = snapshot is not None and snapshot.map_id != self._map_id
        if (
            map_changed
            or stale_text != self._panel_stale_text
            or now - self._panel_refresh_at >= 0.2
        ):
            self._panel_stale_text = stale_text
            self._panel_refresh_at = now
            self.panel.refresh(snapshot, stale_sec=stale_sec)
        # 经验统计：1Hz 喂数据；仅在经验页可见时重绘文字/趋势（隐藏只累计不渲染）。
        exp_runtime = (snapshot.runtime or {}) if snapshot is not None else {}
        exp_override = (snapshot.override or {}) if snapshot is not None else {}
        exp_paused = bool(
            snapshot is None
            or (stale_sec is not None and stale_sec >= SNAPSHOT_STALE_SEC)
            or exp_runtime.get("paused")
            or exp_override.get("active")
            or exp_override.get("lease_active")
        )
        self.exp_panel.update_from_snapshot(
            snapshot,
            now,
            paused=exp_paused,
            render=(self.tabs.currentIndex() == 2),
        )
        if snapshot is None:
            self.vision_canvas.set_state(None, None, self._vision_status())
            self._update_vision_hint()
            if self._offline_map_id is None:
                self.canvas.update_minimap_pip(None, None, now)
                self._set_top_info("等待感知数据…")
                self._set_map_badge(
                    f'<span style="color:{MUTED};">○</span>'
                    f'<span style="color:{MUTED};"> 等待感知</span>'
                )
                self._set_label_text(self.link_label, "等待感知数据…")
                self.run_label.set_items([])
                return
            # 离线验收：没有引擎快照，只画编译产物。
            compiled = self._load_compiled(self._offline_map_id)
            self.canvas.set_state(None, None, compiled)
            self.canvas.set_minimap_static_map(self._offline_map_id)
            self._set_top_info(
                f"离线查看地图 ID={self._offline_map_id}"
                f" | 编译产物={'已加载' if compiled is not None else '未找到'}"
            )
            offline_name = _map_display_name(
                self._offline_map_id,
                fallback=(
                    str(getattr(compiled, "map_name", "") or "")
                    if compiled is not None
                    and getattr(compiled, "map_id", None) == self._offline_map_id
                    else ""
                ),
            )
            offline_label = (
                f"{offline_name} {self._offline_map_id}" if offline_name else str(self._offline_map_id)
            )
            self._set_map_badge(
                f'<span style="color:{ACCENT};">●</span>'
                f'<span style="color:{TEXT_STRONG};"> {offline_label} · 离线</span>'
            )
            self._set_label_text(self.bottom_label, "离线查看模式")
            self._set_label_text(self.link_label, "离线查看（未连接引擎）")
            self.run_label.set_items([])
            return
        if snapshot.map_id != self._map_id or (
            self._topology is None and snapshot.map_id is not None
        ):
            self._map_id = snapshot.map_id
            self._topology = self._lookup_topology(snapshot.map_id)
            self._compiled = self._load_compiled(snapshot.map_id)
            self._canvas_key = None
        # 拓扑画布只在快照/拓扑对象变化时重设，不再每个 15Hz tick 全量重绘。
        canvas_key = (id(snapshot), id(self._topology), id(self._compiled))
        if canvas_key != self._canvas_key:
            self._canvas_key = canvas_key
            self.canvas.set_state(snapshot, self._topology, self._compiled)
        self._set_top_info(self._format_top(snapshot))
        self._set_map_badge(self._format_map_badge(snapshot))
        self.run_label.set_items(self._run_status_items(snapshot))
        self._set_label_text(self.link_label, self._format_link(snapshot))
        self._set_label_text(self.bottom_label, self._format_bottom(snapshot, self._compiled))
        # 视觉页：只有当前在视觉页且渲染开启时才拉原帧转换，其他 Tab 不拷贝。
        on_vision_tab = self.tabs.currentIndex() == 1
        with_frame = bool(
            self._render_enabled
            and self._frame_provider is not None
            and on_vision_tab
            and not self.isMinimized()
        )
        frame = None
        if with_frame:
            try:
                frame = self._frame_provider()
            except Exception:
                frame = None
        self.vision_canvas.set_state(
            snapshot, frame, self._vision_status(), with_frame=with_frame
        )
        self._refresh_minimap_pip(snapshot, now)
        self._set_label_text(self.vision_label, self._format_vision(snapshot))
        self._sync_vision_canvas_height()
        self._update_vision_hint()

    def _update_stale(self, stale_sec: float | None) -> None:
        if stale_sec is not None and stale_sec >= SNAPSHOT_STALE_SEC:
            text = snapshot_stale_text(stale_sec)
            if self._stale_text_cache != text:
                self._stale_text_cache = text
                self.stale_label.setText(text)
            if self._stale_shown is not True:
                self._stale_shown = True
                self.stale_label.show()
        else:
            if self._stale_shown is not False:
                self._stale_shown = False
                self.stale_label.hide()
        self.panel._sync_banner()

    def _vision_status(self) -> str:
        if self._vision_status_provider is None:
            return ""
        try:
            return str(self._vision_status_provider() or "")
        except Exception:
            return ""

    def _run_status_items(
        self, snapshot: UIStateSnapshot
    ) -> list[tuple[str, QtGui.QColor]]:
        """顶栏运行状态胶囊：沿用原预览胶囊语义，不重复掌权/HP·MP。

        返回 ``[(文本, 颜色)]``，由 ``_StatusCapsuleBar`` 以原胶囊样式绘制。
        """
        items: list[tuple[str, QtGui.QColor]] = []
        guard_item = _guard_capsule_item(snapshot)
        if guard_item is not None:
            items.append(guard_item)
        combat = snapshot.combat or {}
        reason = ""
        if isinstance(combat, dict) and combat:
            reason = str(combat.get("reason", "") or "—")
            locked = " · 硬直" if combat.get("cast_locked") else ""
            items.append((f"打怪 {reason}{locked}", _OWNER_COLORS.get("Combat", _TEXT)))
            features = combat.get("features")
            if isinstance(features, dict) and features:
                if features.get("clustering_enabled"):
                    settle = float(features.get("clustering_settle_sec") or 0.0)
                    cool = float(features.get("clustering_cooldown_sec") or 0.0)
                    if reason == "cluster_settle" or settle > 0.0:
                        items.append((f"聚怪 等待聚拢 {settle:.1f}s", _WARNING))
                    elif cool > 0.0:
                        items.append((f"聚怪 冷却 {cool:.1f}s", _WARNING))
                    elif reason == "cluster_lure" or features.get("clustering_lure_active"):
                        items.append(("聚怪 走位中", _ACCENT))
                if features.get("teleport_enabled"):
                    cool = float(features.get("teleport_cooldown_sec") or 0.0)
                    if features.get("teleport_active") or reason == "combat:teleport_confirm_wait":
                        items.append(("瞬移 确认中", _ACCENT))
                    elif cool > 0.0:
                        items.append((f"瞬移 冷却 {cool:.1f}s", _WARNING))
        vision = snapshot.vision
        if vision is not None:
            age = (
                "—"
                if vision.batch_ts is None
                else f"{max(0.0, snapshot.ts - vision.batch_ts) * 1000.0:.0f}ms"
            )
            items.append(
                (f"批次龄 {age}", _TEXT if vision.usable_for_attack else _WARNING)
            )
        stall = self.vision_canvas.stall_text()
        if stall:
            items.append((stall, _DANGER))
        if "status_bar_occluded" in (snapshot.alerts or ()):
            items.append(("状态栏遮挡", _DANGER))
        status = self._vision_status()
        if status and (
            self.vision_canvas.view_mode == "debug"
            or any(word in status for word in ("降级", "缺失", "失败", "异常", "未启用", "不可用"))
        ):
            items.append((status, _MUTED))
        return items

    @staticmethod
    def _format_vision(snapshot: UIStateSnapshot) -> str:
        """视觉页底部精简信息：红/绿/灰状态点分段胶囊，提升扫读速度。

        ``text()`` 仍包含「融合目标 N（可攻击 M）」「玩家定位 YOLO+CV」「出招 允许/禁止」
        这些兼容片段，便于既有读取/断言；不混入拓扑与掌权信息。
        """
        vision = snapshot.vision
        player = snapshot.yolo_player
        cv_player = snapshot.cv_player
        fused = tuple(snapshot.world.monsters or ())
        attackable = sum(1 for item in fused if item.get("attackable"))
        usable = vision is not None and vision.usable_for_attack
        locate_parts = []
        if player is not None:
            locate_parts.append("YOLO")
        if cv_player is not None:
            locate_parts.append("CV")
        locate = "+".join(locate_parts) if locate_parts else "未定位"
        target_tone = SUCCESS if fused else MUTED
        locate_tone = SUCCESS if locate_parts else MUTED
        usable_tone = SUCCESS if usable else DANGER
        segments = (
            (target_tone, f"融合目标 {len(fused)}（可攻击 {attackable}）"),
            (locate_tone, f"玩家定位 {locate}"),
            (usable_tone, f"出招 {'允许' if usable else '禁止'}"),
        )
        rendered = []
        for tone, text in segments:
            rendered.append(
                f'<span style="color:{tone}; background-color:{soft_rgba(tone, 0.12)};">'
                f"● {text}</span>"
            )
        sep = f'<span style="color:{BORDER_STRONG};">│</span>'
        return sep.join(rendered)

    def _load_compiled(self, map_id: int | None) -> CompiledMap | None:
        """编译产物缺失/损坏时返回 None，不阻塞 HUD。"""
        if self._compiled_provider is None or map_id is None:
            return None
        try:
            return self._compiled_provider(int(map_id))
        except (OSError, ValueError, KeyError):
            return None

    @staticmethod
    def _format_top(snapshot: UIStateSnapshot) -> str:
        perf = snapshot.perf
        step = "—" if snapshot.measurement_step_px is None else f"{snapshot.measurement_step_px:.2f}px"
        map_name = _map_display_name(snapshot.map_id)
        map_text = (
            snapshot.map_id if snapshot.map_id is not None else "—"
        )
        if map_name:
            map_text = f"{map_name}({map_text})"
        return (
            f"地图={map_text}"
            f" | 就绪={'是' if snapshot.ready else '否'}"
            f" | 量化刻度={step}"
            f" | 小地图={perf.get('minimap_ms', 0.0):.2f}ms"
            f" | 观测延迟={perf.get('obs_lag', 0.0) * 1000.0:.1f}ms"
        )

    @staticmethod
    def _format_link(snapshot: UIStateSnapshot) -> str:
        """连接状态：共享内存与 Override 接管端口各占一行，紧凑徽章点样式着色。"""
        parts = link_status_parts(
            getattr(snapshot, "shm", None), getattr(snapshot, "override", None)
        )
        lines = []
        for text, level in parts:
            tone = _LINK_COLORS.get(level, theme_color("muted"))
            lines.append(
                f'<span style="color:{tone};">●</span>'
                f'<span style="color:{tone};"> {text}</span>'
            )
        return "<br>".join(lines)

    @staticmethod
    def _format_bottom(snapshot: UIStateSnapshot, compiled: CompiledMap | None = None) -> str:
        """全局底栏遥测条：等宽分区 + 柔和分隔符，非空按键用高亮徽章强调。"""
        world = snapshot.world
        keys = ",".join(snapshot.pressed_keys) or ""
        plat = world.plat_id if world.plat_id is not None else "无"
        rope = f" / 绳梯={world.rope_id}" if world.rope_id is not None else ""
        segments = [
            f"平台={plat}{rope}",
            f"坐标=({world.wx:.0f},{world.wy:.0f})",
            f"速度=({world.vx:.0f},{world.vy:.0f})",
        ]
        sep = f'<span style="color:{BORDER_STRONG};">&nbsp; │ &nbsp;</span>'
        body = sep.join(segments)
        if keys:
            key_text = html.escape(keys)
            key_badge = (
                f'<span style="color:{WARNING}; background-color:{soft_rgba(WARNING, 0.16)};">'
                f"&nbsp;按键={key_text}&nbsp;</span>"
            )
        else:
            key_badge = f'<span style="color:{MUTED};">按键=—</span>'
        return f'<span style="color:{TEXT};">{body}</span>{sep}{key_badge}'


    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._sync_vision_canvas_height()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt 命名
        self._end_manual()
        self._timer.stop()
        self._preview_timer.stop()
        if self._on_close is not None:
            self._on_close()
        super().closeEvent(event)


def build_engine(args: argparse.Namespace):
    from engine import PerceptionEngine
    from perception.capture_source import CaptureCardSource, WGCCaptureSource

    if args.source == "card":
        source = CaptureCardSource.from_profile()
    else:
        source = WGCCaptureSource(window_title=args.title, max_fps=args.max_fps)
    return PerceptionEngine(
        source=source,
        data_root=args.data_root,
        display_scale=args.display_scale,
        initial_map_id=args.map_id,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T2.6 最小拓扑 HUD（+T3.1 编译产物叠加层）")
    parser.add_argument("--source", choices=("card", "wgc"), default="card")
    parser.add_argument("--title", default="冒险岛怀旧服")
    parser.add_argument("--max-fps", type=float, default=60.0)
    parser.add_argument("--map-id", type=int, default=None, help="手动预绑定地图（OCR 失败时兜底）")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--display-scale", type=float, default=1.0)
    parser.add_argument("--refresh-hz", type=float, default=12.0)
    parser.add_argument("--seconds", type=float, default=0.0, help="运行 N 秒后自动关闭（0=不自动关）")
    parser.add_argument("--shot", default=None, help="关闭前保存一张 HUD 截图 PNG")
    parser.add_argument("--offscreen", action="store_true", help="无显示器环境（截图/自检）")
    parser.add_argument(
        "--compiled-root",
        default=None,
        help="编译产物目录（默认 data/compiled）；缺失时只画第 2 层拓扑",
    )
    parser.add_argument(
        "--offline-map-id",
        type=int,
        default=None,
        help="不启动引擎，单独查看该图的编译产物（肉眼验收拓扑用）",
    )
    args = parser.parse_args(argv)

    if args.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    compiled_root = Path(args.compiled_root) if args.compiled_root else DEFAULT_COMPILED_ROOT
    # 三级缓存：产物缺失/过期会自动重建并原子写回（T3.2），HUD 不需要手动重编译。
    try:
        topology_cache = TopologyCache(compiled_root=compiled_root)
    except (OSError, ValueError):
        topology_cache = None

    def compiled_provider(map_id: int) -> CompiledMap | None:
        if topology_cache is None:
            return None
        try:
            return topology_cache.load(int(map_id))
        except (OSError, ValueError, KeyError):
            return None

    engine = None
    if args.offline_map_id is not None:
        snapshot_provider = lambda: None  # noqa: E731 - 离线模式没有引擎快照
        topology_provider = lambda map_id: None  # noqa: E731
        on_close = None
        frame_provider = None
        snapshot_frame_provider = None
        minimap_geometry_provider = None
        vision_status_provider = None
    else:
        engine = build_engine(args)
        engine.start()
        snapshot_provider = engine.latest_snapshot
        topology_provider = engine.topology
        on_close = engine.stop
        frame_provider = engine.latest_frame
        snapshot_frame_provider = getattr(engine, "latest_snapshot_frame", None)
        minimap_geometry_provider = getattr(engine, "minimap_geometry", None)

        def vision_status_provider() -> str:
            """预览页状态行：实际推理执行器 + CV 标定/降级原因。"""
            parts: list[str] = []
            vision = engine.vision
            if vision is not None and vision.provider_note:
                parts.append(f"YOLO={vision.provider_note}")
            if engine.cv_error:
                parts.append(f"CV={engine.cv_error}")
            elif engine.cv is None:
                parts.append("CV=未启用")
            elif engine.cv.degraded_reason:
                parts.append(f"CV=降级（{engine.cv.degraded_reason}）")
            else:
                # 标定生效要在预览页看得见，否则用户分不清「没标定」和「标定了没命中」。
                parts.append(f"CV=已标定（{engine.cv.calibration_layout}）")
            return "  ".join(parts)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = HudWindow(
        snapshot_provider=snapshot_provider,
        topology_provider=topology_provider,
        refresh_hz=args.refresh_hz,
        on_close=on_close,
        compiled_provider=compiled_provider,
        offline_map_id=args.offline_map_id,
        frame_provider=frame_provider,
        snapshot_frame_provider=snapshot_frame_provider,
        minimap_geometry_provider=minimap_geometry_provider,
        vision_status_provider=vision_status_provider,
    )
    window.show()

    def finish() -> None:
        window.refresh_once()
        if args.shot:
            image = window.grab()
            ok = image.save(args.shot)
            print(f"[HUD] screenshot={'ok' if ok else 'failed'} -> {args.shot} {image.width()}x{image.height()}")
        window.close()
        app.quit()

    if args.seconds > 0:
        QtCore.QTimer.singleShot(int(args.seconds * 1000), finish)

    try:
        return app.exec()
    finally:
        if engine is not None:
            engine.stop()


if __name__ == "__main__":
    sys.exit(main())
