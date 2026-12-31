"""经验统计面板（独立 Tab）：当前经验进度 + 累计收益 + 分段收益 + 可缩放历史曲线。

- 顶部卡片：当前经验进度 / 累计获得（本次会话）/ 预计升级 / 会话时长；
- 效率卡片：本次平均（EXP/h）+ 最近 10 分钟 / 30 分钟 / 1 小时「获得的经验」
  （来自持久化分钟历史，跨重启生效；不再把这三项显示成 EXP/h）；
- 经验曲线：分钟制 ↔ 小时制缩放（按钮 / 滚轮），底部横向滚动条拖动查看最近 7 天，
  数据持久化到 ``config/exp_history.json``（缺失时间段补 0），关闭重开仍在；
- 刷新节流 1Hz；只在当前 Tab 可见时刷新文字/重绘趋势，切走时仅按 1Hz 喂数据；
- 数据源为 UIStateSnapshot.status_bar 的 exp_pct / exp_int，缺失时显示等待识别；
- 无 Qt 绘制依赖的统计逻辑在 world/exp_tracker.py，持久化历史在 world/exp_history.py。
"""

from __future__ import annotations

import math
import time
import weakref

from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets

from ui_tools import theme as T
from world.exp_history import DEFAULT_EXP_HISTORY_PATH, ExpHistory
from world.exp_tracker import ExpState, ExpTracker

# 缩放档位：(每个数据点的分钟跨度, 一屏显示的总秒数)。
# 前面是分钟制（每点 1 分钟），缩小越过 4 小时屏宽后切到小时制（每点 1 小时）。
_ZOOM_LEVELS: tuple[tuple[int, int], ...] = (
    (1, 15 * 60),
    (1, 30 * 60),
    (1, 60 * 60),
    (1, 2 * 3600),
    (1, 4 * 3600),
    (60, 6 * 3600),
    (60, 12 * 3600),
    (60, 24 * 3600),
    (60, 48 * 3600),
    (60, 72 * 3600),
    (60, 168 * 3600),
)
_DEFAULT_ZOOM_INDEX = 2


def _flush_history(history: ExpHistory) -> None:
    try:
        history.flush(force=True)
    except Exception:  # noqa: BLE001 - 退出兜底不应抛异常
        pass


def _level_span_minutes(index: int) -> tuple[int, int]:
    bucket_min, span_sec = _ZOOM_LEVELS[index]
    return bucket_min, max(bucket_min, int(round(span_sec / 60.0)))


class _TrendCanvas(QtWidgets.QWidget):
    """曲线画布：把绘制交给 ExpTrendChart，滚轮转发缩放。"""

    def __init__(self, chart: "ExpTrendChart") -> None:
        super().__init__(chart)
        self._chart = chart
        self.setMinimumHeight(150)
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        try:
            self._chart.paint_trend(painter, self.rect())
        finally:
            painter.end()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._chart.set_hover_pos(event.position())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._chart.set_hover_pos(None)
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta > 0:
            self._chart.zoom_in()
        elif delta < 0:
            self._chart.zoom_out()
        event.accept()


class ExpTrendChart(QtWidgets.QWidget):
    """经验曲线：分钟制 ↔ 小时制缩放 + 底部滚动条拖动查看最近 7 天历史。

    - 分钟制每个点 = 1 分钟获得的 EXP；小时制每个点 = 60 个分钟桶求和（每小时 EXP）；
    - 无数据的时间段补 0；
    - 滚动条拖到最右端时自动跟随「现在」，拖到左侧查看历史时位置固定。
    """

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        history: ExpHistory | None = None,
    ) -> None:
        super().__init__(parent)
        self.history = history
        self._now = time.time()
        self._zoom_index = _DEFAULT_ZOOM_INDEX
        self._follow = True
        self._syncing = False
        self._view_start_min: int | None = None
        self._range_start_min = 0
        self._range_end_min = 0
        self._view_span_min = 60
        self._bucket_min = 1
        self._values: list[float] = [0.0]
        self._hover_pos: QtCore.QPointF | None = None
        self._hover_index: int | None = None
        self._hover_text: str = ""
        self._hover_time: str = ""
        self._plot_rect: QtCore.QRectF | None = None
        self._plot_points: list[QtCore.QPointF] = []
        self.on_view_changed: Callable[[], None] | None = None

        self._canvas = _TrendCanvas(self)
        self._scroll = QtWidgets.QScrollBar(QtCore.Qt.Horizontal)
        self._scroll.setFixedHeight(12)
        self._scroll.setToolTip("拖动查看整段经验历史（保留最近 7 天）；拖到最右端自动跟随现在")
        self._scroll.valueChanged.connect(self._on_scroll)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._canvas, 1)
        bar_row = QtWidgets.QHBoxLayout()
        bar_row.setContentsMargins(14, 0, 14, 0)
        bar_row.addWidget(self._scroll, 1)
        layout.addLayout(bar_row, 0)
        self.setMinimumHeight(178)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._apply_view()

    # ---- 数据与视图 -----------------------------------------------------

    def set_history(self, history: ExpHistory | None) -> None:
        self.history = history
        self.refresh()

    def refresh(self, now_wall: float | None = None) -> None:
        if now_wall is not None:
            self._now = float(now_wall)
        if self.history is not None:
            self.history.prune(self._now)
        self._apply_view()
        self._canvas.update()
        self._notify()

    def _apply_view(self) -> None:
        g, span_min = _level_span_minutes(self._zoom_index)
        now_min = int(self._now // 60.0)
        # 右边界按整桶对齐：分钟制为当前分钟 +1，小时制为当前小时结束
        end_min = ((now_min // g) + 1) * g
        rng = self.history.minute_range() if self.history is not None else None
        if rng is None:
            first_min = end_min - span_min
        else:
            first_min = (min(rng[0], end_min - 1) // g) * g
        full_minutes = max(g, end_min - first_min)
        view_span = min(span_min, max(g, full_minutes))
        max_start = end_min - view_span
        if self._follow or self._view_start_min is None:
            start = max_start
        else:
            start = min(max(self._view_start_min, first_min), max_start)
            start = (start // g) * g
            start = min(max(start, first_min), max_start)
        self._bucket_min = g
        self._range_start_min = first_min
        self._range_end_min = end_min
        self._view_span_min = view_span
        self._view_start_min = start
        if self.history is not None and rng is not None:
            self._values = self.history.series(start, g, max(1, view_span // g))
        else:
            self._values = [0.0]
        self._syncing = True
        try:
            self._scroll.setRange(0, max(0, full_minutes - view_span))
            self._scroll.setPageStep(view_span)
            self._scroll.setSingleStep(g)
            self._scroll.setValue(start - first_min)
        finally:
            self._syncing = False

    def _notify(self) -> None:
        callback = self.on_view_changed
        if callable(callback):
            callback()

    # ---- 鼠标悬停十字准星 ------------------------------------------------

    def set_hover_pos(self, pos: QtCore.QPointF | None) -> None:
        """鼠标移动/离开时更新悬停位置并重绘十字准星与 Tooltip。"""
        if pos is not None:
            pos = QtCore.QPointF(pos)
        changed = (self._hover_pos is None) != (pos is None)
        if self._hover_pos is not None and pos is not None:
            changed = changed or abs(self._hover_pos.x() - pos.x()) > 0.4 or abs(
                self._hover_pos.y() - pos.y()
            ) > 0.4
        if not changed:
            return
        self._hover_pos = pos
        if pos is None:
            self._hover_index = None
            self._hover_text = ""
            self._hover_time = ""
        self._canvas.update()

    def hover_index(self) -> int | None:
        return self._hover_index

    def hover_text(self) -> str:
        return self._hover_text

    def _update_hover_index(self, pos: QtCore.QPointF) -> int | None:
        if self._plot_rect is None or not self._plot_points:
            return None
        plot = self._plot_rect
        if (
            pos.x() < plot.left()
            or pos.x() > plot.right()
            or pos.y() < plot.top()
            or pos.y() > plot.bottom()
        ):
            return None
        best_index = 0
        best_dist = float("inf")
        for index, point in enumerate(self._plot_points):
            dist = abs(point.x() - pos.x())
            if dist < best_dist:
                best_dist = dist
                best_index = index
        return best_index

    def _format_hover_point(self, index: int) -> tuple[str, str]:
        values = self._values
        if index < 0 or index >= len(values):
            return "", ""
        start = self._view_start_min or 0
        unit_min = self._bucket_min
        minute = start + index * unit_min
        if unit_min == 1:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(minute * 60))
            unit = "EXP/m"
        else:
            when = time.strftime("%Y-%m-%d %H时", time.localtime(minute * 60))
            unit = "EXP/h"
        value = values[index]
        detail = f"{when}\n本{'分钟' if unit_min == 1 else '小时'}获得 {value:,.0f} {unit}"
        return f"{when}", detail

    def _on_scroll(self, value: int) -> None:
        if self._syncing:
            return
        self._follow = int(value) >= self._scroll.maximum()
        self._view_start_min = self._range_start_min + int(value)
        self._apply_view()
        self._canvas.update()
        self._notify()

    # ---- 缩放 -----------------------------------------------------------

    @property
    def zoom_index(self) -> int:
        return self._zoom_index

    @property
    def can_zoom_in(self) -> bool:
        return self._zoom_index > 0

    @property
    def can_zoom_out(self) -> bool:
        return self._zoom_index < len(_ZOOM_LEVELS) - 1

    def set_zoom_index(self, index: int) -> bool:
        index = max(0, min(len(_ZOOM_LEVELS) - 1, int(index)))
        if index == self._zoom_index:
            return False
        centre_min: float | None = None
        if not self._follow and self._view_start_min is not None:
            centre_min = self._view_start_min + self._view_span_min / 2.0
        self._zoom_index = index
        if centre_min is not None:
            g, span_min = _level_span_minutes(index)
            self._view_start_min = int(round((centre_min - span_min / 2.0) / g)) * g
        self.refresh()
        return True

    def zoom_in(self) -> bool:
        return self.set_zoom_index(self._zoom_index - 1)

    def zoom_out(self) -> bool:
        return self.set_zoom_index(self._zoom_index + 1)

    # ---- 只读状态（供面板标签与自检） -----------------------------------

    @property
    def scroll_bar(self) -> QtWidgets.QScrollBar:
        return self._scroll

    @property
    def bucket_minutes(self) -> int:
        return self._bucket_min

    @property
    def view_span_minutes(self) -> int:
        return self._view_span_min

    @property
    def view_start_minute(self) -> int:
        return self._view_start_min or 0

    @property
    def values(self) -> list[float]:
        return list(self._values)

    @property
    def has_history(self) -> bool:
        return self.history is not None and self.history.minute_range() is not None

    @property
    def mean_value(self) -> float:
        values = self._values
        return sum(values) / len(values) if values else 0.0

    def scale_text(self) -> str:
        unit = "每分钟" if self._bucket_min == 1 else "每小时"
        span = self._view_span_min
        if span >= 1440:
            days = span / 1440.0
            span_text = f"{days:.1f} 天".replace(".0 天", " 天")
        elif self._bucket_min == 60 and span % 60 == 0:
            span_text = f"{span // 60} 小时"
        else:
            span_text = f"{span} 分钟"
        return f"{unit} · 最近 {span_text}"

    def mean_text(self) -> str:
        if not self.has_history:
            return "视图均 —"
        unit = "/m" if self._bucket_min == 1 else "/h"
        return f"视图均 {self.mean_value:,.0f}{unit}"

    # ---- 绘制 -----------------------------------------------------------

    @staticmethod
    def _nice_step(raw: float) -> float:
        if raw <= 0.0:
            return 1.0
        exponent = math.floor(math.log10(raw))
        base = 10.0 ** exponent
        fraction = raw / base
        for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
            if fraction <= nice + 1e-9:
                return nice * base
        return 10.0 * base

    @staticmethod
    def _fmt_exp_axis(value: float) -> str:
        if value >= 1e6:
            text = f"{value / 1e6:.1f}M"
        elif value >= 1e3:
            text = f"{value / 1e3:.1f}k"
        else:
            text = f"{value:.0f}"
        return text.replace(".0M", "M").replace(".0k", "k")

    def paint_trend(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        rect = rect.adjusted(2, 2, -2, -2)
        painter.setBrush(QtGui.QColor(T.CARD))
        painter.setPen(QtGui.QPen(QtGui.QColor(T.BORDER_SUBTLE), 1))
        painter.drawRoundedRect(rect, T.RADIUS_MD, T.RADIUS_MD)
        inner = rect.adjusted(14, 12, -14, -10)
        values = self._values
        if not self.has_history or not values:
            self._plot_rect = None
            self._plot_points = []
            self._hover_index = None
            self._hover_text = ""
            # 温和清晰的空状态引导：柔和圆环 + 主提示 + 次级说明 + 虚线基线。
            center_x = inner.center().x()
            center_y = inner.center().y()
            ring_rect = QtCore.QRectF(center_x - 17, center_y - 46, 34, 34)
            ring_pen = QtGui.QPen(QtGui.QColor(T.ACCENT), 2.0)
            ring_color = ring_pen.color()
            ring_color.setAlpha(150)
            ring_pen.setColor(ring_color)
            painter.setBrush(QtGui.QColor(T.ACCENT_SOFT if hasattr(T, "ACCENT_SOFT") else T.MUTED))
            painter.setPen(ring_pen)
            painter.drawEllipse(ring_rect)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
            painter.drawLine(
                QtCore.QPointF(center_x - 8, center_y - 29),
                QtCore.QPointF(center_x + 8, center_y - 29),
            )
            painter.setFont(T.font(10, weight=QtGui.QFont.DemiBold))
            painter.setPen(QtGui.QPen(QtGui.QColor(T.TEXT_STRONG), 1))
            painter.drawText(
                QtCore.QRectF(inner.left(), center_y - 4, inner.width(), 20),
                int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop),
                "暂无经验数据",
            )
            painter.setFont(T.font(9))
            painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
            painter.drawText(
                QtCore.QRectF(inner.left(), center_y + 18, inner.width(), 20),
                int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop),
                "开始获得经验后自动绘制曲线 · 最近 7 天记录保存在本地",
            )
            baseline_y = inner.bottom() - 16
            dash_pen = QtGui.QPen(QtGui.QColor(T.BORDER), 1, QtCore.Qt.DashLine)
            painter.setPen(dash_pen)
            painter.drawLine(
                QtCore.QPointF(inner.left() + 10, baseline_y),
                QtCore.QPointF(inner.right() - 10, baseline_y),
            )
            return
        label_font = QtGui.QFont(T.FONT_FAMILY_UI, 9)
        metrics = QtGui.QFontMetrics(label_font)
        max_value = max(values) if values else 0.0
        step = self._nice_step(max(1.0, max_value / 3.0))
        upper = step * 3.0
        tick_labels = [self._fmt_exp_axis(step * i) for i in range(4)]
        left_width = max(metrics.horizontalAdvance(text) for text in tick_labels) + 10
        plot = inner.adjusted(left_width, 8, -4, -18)
        if plot.width() <= 4 or plot.height() <= 4:
            return
        painter.setFont(label_font)
        # 横向网格 + 纵轴经验刻度
        for i, tick_text in enumerate(tick_labels):
            y = plot.bottom() - plot.height() * (i / 3.0)
            grid_color = QtGui.QColor(T.BORDER if i == 0 else T.BORDER_SUBTLE)
            painter.setPen(QtGui.QPen(grid_color, 1))
            painter.drawLine(
                QtCore.QPointF(plot.left(), y), QtCore.QPointF(plot.right(), y)
            )
            painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
            painter.drawText(
                QtCore.QRectF(inner.left(), y - 8, left_width - 8, 16),
                int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter),
                tick_text,
            )
        # 纵轴单位角标（每分钟 / 每小时获得的经验）
        painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
        painter.drawText(
            QtCore.QRectF(plot.right() - 64, inner.top(), 64, 12),
            int(QtCore.Qt.AlignRight | QtCore.Qt.AlignTop),
            "EXP/m" if self._bucket_min == 1 else "EXP/h",
        )
        count = len(values)
        span = max(1, count - 1)
        points: list[QtCore.QPointF] = []
        for index, value in enumerate(values):
            if count == 1:
                x = float(plot.right())
            else:
                x = plot.left() + plot.width() * index / span
            ratio = max(0.0, min(1.0, value / upper))
            y = plot.bottom() - plot.height() * ratio
            points.append(QtCore.QPointF(x, y))
        self._plot_rect = plot
        self._plot_points = points
        # 均值虚线
        mean_value = sum(values) / count
        if mean_value > 0.0:
            mean_y = plot.bottom() - plot.height() * max(0.0, min(1.0, mean_value / upper))
            mean_pen = QtGui.QPen(QtGui.QColor(T.MUTED), 1, QtCore.Qt.DashLine)
            mean_color = mean_pen.color()
            mean_color.setAlpha(150)
            mean_pen.setColor(mean_color)
            painter.setPen(mean_pen)
            painter.drawLine(
                QtCore.QPointF(plot.left(), mean_y),
                QtCore.QPointF(plot.right(), mean_y),
            )
        # 平滑曲线 + 渐变面积
        if count >= 2:
            curve = QtGui.QPainterPath()
            curve.moveTo(points[0])
            for i in range(count - 1):
                p0 = points[i - 1] if i > 0 else points[i]
                p1 = points[i]
                p2 = points[i + 1]
                p3 = points[i + 2] if i + 2 < count else p2
                c1 = QtCore.QPointF(
                    p1.x() + (p2.x() - p0.x()) / 6.0,
                    min(
                        max(p1.y() + (p2.y() - p0.y()) / 6.0, plot.top()),
                        plot.bottom(),
                    ),
                )
                c2 = QtCore.QPointF(
                    p2.x() - (p3.x() - p1.x()) / 6.0,
                    min(
                        max(p2.y() - (p3.y() - p1.y()) / 6.0, plot.top()),
                        plot.bottom(),
                    ),
                )
                curve.cubicTo(c1, c2, p2)
            area = QtGui.QPainterPath(curve)
            area.lineTo(points[-1].x(), float(plot.bottom()))
            area.lineTo(points[0].x(), float(plot.bottom()))
            area.closeSubpath()
            gradient = QtGui.QLinearGradient(0, plot.top(), 0, plot.bottom())
            top_color = QtGui.QColor(T.ACCENT)
            top_color.setAlpha(92)
            bottom_color = QtGui.QColor(T.ACCENT)
            bottom_color.setAlpha(6)
            gradient.setColorAt(0.0, top_color)
            gradient.setColorAt(1.0, bottom_color)
            painter.fillPath(area, gradient)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor(T.ACCENT), 2))
            painter.drawPath(curve)
        else:
            painter.setBrush(QtGui.QBrush(QtGui.QColor(T.ACCENT)))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawEllipse(points[0], 3.5, 3.5)
        self._paint_time_axis(painter, plot)
        self._paint_hover(painter, plot)

    def _paint_hover(self, painter: QtGui.QPainter, plot: QtCore.QRectF) -> None:
        """鼠标悬停：虚线十字准星 + 精确时间/收益 Tooltip。"""
        self._hover_index = None
        self._hover_text = ""
        self._hover_time = ""
        pos = self._hover_pos
        if pos is None or not self._plot_points:
            return
        index = self._update_hover_index(pos)
        if index is None:
            return
        self._hover_index = index
        point = self._plot_points[index]
        when_text, detail = self._format_hover_point(index)
        self._hover_time = when_text
        self._hover_text = detail
        # 竖向虚线准星（横向虚线在悬停点高度）
        cross_pen = QtGui.QPen(QtGui.QColor(T.MUTED), 1, QtCore.Qt.DashLine)
        cross_color = cross_pen.color()
        cross_color.setAlpha(190)
        cross_pen.setColor(cross_color)
        painter.setPen(cross_pen)
        painter.drawLine(
            QtCore.QPointF(point.x(), plot.top()),
            QtCore.QPointF(point.x(), plot.bottom()),
        )
        painter.drawLine(
            QtCore.QPointF(plot.left(), point.y()),
            QtCore.QPointF(plot.right(), point.y()),
        )
        # 高亮圆点
        painter.setPen(QtGui.QPen(QtGui.QColor(T.ACCENT), 1.6))
        painter.setBrush(QtGui.QColor(T.SURFACE_RAISED))
        painter.drawEllipse(point, 4.2, 4.2)
        painter.setBrush(QtCore.Qt.NoBrush)
        # Tooltip 卡片（自动避开右/上边界）
        title_font = T.font(9, weight=QtGui.QFont.DemiBold)
        value_font = T.font(9, mono=True)
        painter.setFont(title_font)
        title_metrics = painter.fontMetrics()
        painter.setFont(value_font)
        value_metrics = painter.fontMetrics()
        value_line = detail.split("\n")[-1] if "\n" in detail else detail
        box_w = max(
            title_metrics.horizontalAdvance(when_text),
            value_metrics.horizontalAdvance(value_line),
        ) + 20.0
        box_h = 40.0
        box_x = point.x() + 12.0
        if box_x + box_w > plot.right() - 2:
            box_x = point.x() - box_w - 12.0
        box_x = max(plot.left() + 2, box_x)
        box_y = point.y() - box_h - 10.0
        if box_y < plot.top() + 2:
            box_y = point.y() + 10.0
        box = QtCore.QRectF(box_x, box_y, box_w, box_h)
        painter.setPen(QtGui.QPen(QtGui.QColor(T.BORDER_STRONG), 1))
        painter.setBrush(QtGui.QColor(T.SURFACE_RAISED))
        painter.drawRoundedRect(box, T.RADIUS_SM, T.RADIUS_SM)
        painter.setFont(title_font)
        painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
        painter.drawText(
            QtCore.QRectF(box.left() + 10, box.top() + 4, box.width() - 20, 16),
            int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter),
            when_text,
        )
        painter.setFont(value_font)
        painter.setPen(QtGui.QPen(QtGui.QColor(T.TEXT_STRONG), 1))
        painter.drawText(
            QtCore.QRectF(box.left() + 10, box.top() + 20, box.width() - 20, 16),
            int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter),
            value_line,
        )

    def _paint_time_axis(self, painter: QtGui.QPainter, plot: QtCore.QRectF) -> None:
        count = len(self._values)
        if count <= 0:
            return
        start = self._view_start_min or 0
        unit_min = self._bucket_min
        span_min = count * unit_min
        max_labels = max(2, int(plot.width() // 78))
        painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
        if unit_min == 1:
            interval = 240
            for candidate in (1, 2, 5, 10, 15, 20, 30, 60, 120, 240):
                if span_min / candidate + 1 <= max_labels:
                    interval = candidate
                    break
            tick = ((start + interval - 1) // interval) * interval
            while tick < start + span_min:
                x = plot.left() + plot.width() * (tick - start) / span_min
                if x > plot.right() - 44:
                    break
                painter.drawText(
                    QtCore.QRectF(x - 32, plot.bottom() + 3, 64, 14),
                    int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop),
                    time.strftime("%H:%M", time.localtime(tick * 60)),
                )
                tick += interval
        else:
            start_hour = start // 60
            count_hour = count
            interval_h = 48
            for candidate in (1, 2, 3, 6, 12, 24, 48):
                if count_hour / candidate + 1 <= max_labels:
                    interval_h = candidate
                    break
            tick_hour = ((start_hour + interval_h - 1) // interval_h) * interval_h
            fmt = "%H:00" if count_hour <= 24 else "%m-%d %H时"
            while tick_hour < start_hour + count_hour:
                x = plot.left() + plot.width() * (tick_hour - start_hour) / count_hour
                if x > plot.right() - 44:
                    break
                painter.drawText(
                    QtCore.QRectF(x - 38, plot.bottom() + 3, 76, 14),
                    int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop),
                    time.strftime(fmt, time.localtime(tick_hour * 3600)),
                )
                tick_hour += interval_h
        painter.drawText(
            QtCore.QRectF(plot.right() - 48, plot.bottom() + 3, 48, 14),
            int(QtCore.Qt.AlignRight | QtCore.Qt.AlignTop),
            "现在",
        )


class ExpPanel(QtWidgets.QWidget):
    """经验统计页：当前经验进度 / 累计获得 / 分段收益 / 可缩放持久化历史曲线。"""

    _MIN_REFRESH_SEC = 1.0

    def __init__(
        self,
        clock=time.perf_counter,
        parent: QtWidgets.QWidget | None = None,
        *,
        wall_clock=time.time,
        history_path: Path | str | None = DEFAULT_EXP_HISTORY_PATH,
        history: ExpHistory | None = None,
    ) -> None:
        super().__init__(parent)
        self._clock = clock
        self._wall_clock = wall_clock
        self.tracker = ExpTracker()
        self.history = (
            history if history is not None else ExpHistory(history_path, clock=wall_clock)
        )
        self._last_total_exp: float | None = None
        self._last_feed = -1e9
        self._last_state: ExpState = self.tracker.snapshot(0.0)
        self._paused = False
        self._reset_confirm_until = 0.0
        self._metric_labels: dict[str, QtWidgets.QLabel] = {}
        self._build_ui()
        self._trend.refresh(float(self._wall_clock()))
        self._update_trend_labels()
        # 进程退出时兜底落盘（关闭面板时 closeEvent 也会刷一次并解绑）。
        self._history_finalizer = weakref.finalize(self, _flush_history, self.history)

    # ---- UI 构建 --------------------------------------------------------

    def _stat_block(
        self,
        title: str,
        key: str,
        *,
        hero: bool = False,
    ) -> QtWidgets.QWidget:
        """单个指标块：小标题 + 大数值（供 Hero 卡与效率卡复用）。"""
        block = QtWidgets.QWidget()
        block.setObjectName("row")
        layout = QtWidgets.QVBoxLayout(block)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        title_label = QtWidgets.QLabel(title)
        title_label.setProperty("muted", True)
        title_label.setFont(QtGui.QFont(T.FONT_FAMILY_UI, 11))
        value_label = QtWidgets.QLabel("—")
        value_label.setObjectName("expHeroValue" if hero else "expMetricValue")
        value_label.setFont(
            QtGui.QFont(
                T.FONT_FAMILY_MONO,
                18 if hero else 13,
                QtGui.QFont.DemiBold,
            )
        )
        value_label.setWordWrap(True)
        value_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        value_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        self._metric_labels[key] = value_label
        return block

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(T.SPACE_LG, T.SPACE_LG, T.SPACE_LG, T.SPACE_LG)
        root.setSpacing(T.SPACE_MD)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("经验统计")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        self._status_label = QtWidgets.QLabel("等待状态栏经验识别…（开始获得经验后自动统计）")
        self._status_label.setProperty("muted", True)
        self._status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self._status_label.setToolTip(
            "数据来自状态栏 EXP 识别（1Hz）；异常跳变自动过滤；暂停/接管/断流时自动冻结。"
        )
        header.addWidget(self._status_label, 1)
        self._pause_button = QtWidgets.QPushButton("暂停统计")
        self._pause_button.setObjectName("ghost")
        self._pause_button.setToolTip("冻结/恢复经验统计；恢复后从新样本重新计算，不补算暂停期间变化")
        self._pause_button.clicked.connect(self.toggle_suspended)
        header.addWidget(self._pause_button)
        self._reset_button = QtWidgets.QPushButton("重置统计")
        self._reset_button.setObjectName("ghost")
        self._reset_button.setToolTip("清空本次会话累计、分时效率与最近一周经验历史（需再次点击确认）")
        self._reset_button.clicked.connect(self._on_reset_clicked)
        header.addWidget(self._reset_button)
        root.addLayout(header)

        # 主卡片：当前经验进度 + 累计获得 + 会话时长
        hero = QtWidgets.QFrame()
        hero.setObjectName("expMetricCard")
        hero_layout = QtWidgets.QHBoxLayout(hero)
        hero_layout.setContentsMargins(T.SPACE_LG, T.SPACE_MD, T.SPACE_LG, T.SPACE_MD)
        hero_layout.setSpacing(T.SPACE_XL)
        current_block = self._stat_block("当前经验进度", "current", hero=True)
        hero_layout.addWidget(current_block, 3)
        hero_layout.addWidget(self._stat_block("累计获得（本次会话）", "total"), 1)
        hero_layout.addWidget(self._stat_block("预计升级", "eta"), 1)
        hero_layout.addWidget(self._stat_block("会话时长", "session"), 1)
        root.addWidget(hero)

        self._progress = QtWidgets.QProgressBar()
        self._progress.setObjectName("expProgress")
        self._progress.setRange(0, 1000)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(8)
        self._progress.setToolTip("当前等级经验进度（按状态栏百分比显示）")
        root.addWidget(self._progress)

        # 分段收益卡片：本次平均 EXP/h + 最近 10 分钟 / 30 分钟 / 1 小时「获得的经验」
        efficiency = QtWidgets.QFrame()
        efficiency.setObjectName("expMetricCard")
        eff_layout = QtWidgets.QVBoxLayout(efficiency)
        eff_layout.setContentsMargins(T.SPACE_LG, T.SPACE_MD, T.SPACE_LG, T.SPACE_MD)
        eff_layout.setSpacing(T.SPACE_SM)
        eff_title = QtWidgets.QLabel("效率与分段收益")
        eff_title.setProperty("muted", True)
        eff_layout.addWidget(eff_title)
        eff_row = QtWidgets.QHBoxLayout()
        eff_row.setSpacing(T.SPACE_XL)
        for label, key in (
            ("本次平均（EXP/h）", "avg"),
            ("近 10 分钟获得", "rate_10m"),
            ("近 30 分钟获得", "rate_30m"),
            ("近 1 小时获得", "rate_1h"),
        ):
            eff_row.addWidget(self._stat_block(label, key), 1)
        eff_layout.addLayout(eff_row)
        root.addWidget(efficiency)

        self._trend = ExpTrendChart(history=self.history)
        self._trend.setToolTip(
            "横轴为最近 7 天的实际时间（右端为现在，无数据的时间段显示 0），"
            "纵轴为每分钟/每小时获得的经验；滚轮或 放大/缩小 切换分钟制/小时制，"
            "拖动底部滚动条查看整段历史。"
        )
        self._trend.on_view_changed = self._update_trend_labels
        trend_header = QtWidgets.QHBoxLayout()
        trend_header.setSpacing(T.SPACE_SM)
        trend_title = QtWidgets.QLabel("经验曲线")
        trend_title.setProperty("muted", True)
        trend_header.addWidget(trend_title)
        trend_header.addStretch(1)
        self._trend_avg_label = QtWidgets.QLabel("视图均 —")
        self._trend_avg_label.setProperty("muted", True)
        trend_header.addWidget(self._trend_avg_label)
        self._trend_scale_label = QtWidgets.QLabel("每分钟 · 最近 60 分钟")
        self._trend_scale_label.setProperty("muted", True)
        trend_header.addWidget(self._trend_scale_label)
        self._trend_zoom_out_btn = QtWidgets.QPushButton("缩小")
        self._trend_zoom_out_btn.setObjectName("miniGhost")
        self._trend_zoom_out_btn.setToolTip("缩小：切到小时制并查看更长时间段")
        self._trend_zoom_out_btn.clicked.connect(lambda: self._trend.zoom_out())
        trend_header.addWidget(self._trend_zoom_out_btn)
        self._trend_zoom_in_btn = QtWidgets.QPushButton("放大")
        self._trend_zoom_in_btn.setObjectName("miniGhost")
        self._trend_zoom_in_btn.setToolTip("放大：切回分钟制查看更细粒度")
        self._trend_zoom_in_btn.clicked.connect(lambda: self._trend.zoom_in())
        trend_header.addWidget(self._trend_zoom_in_btn)
        root.addLayout(trend_header)
        root.addWidget(self._trend, 1)

    # ---- 数据接入 -------------------------------------------------------

    def update_from_snapshot(
        self,
        snapshot,
        now: float | None = None,
        *,
        paused: bool = False,
        render: bool = True,
    ) -> None:
        """从快照状态栏取经验读数；1Hz 节流，隐藏时 ``render=False`` 只累计不重绘。"""
        now = self._clock() if now is None else float(now)
        if now - self._last_feed < self._MIN_REFRESH_SEC:
            return
        self._last_feed = now
        bar = getattr(snapshot, "status_bar", None) if snapshot is not None else None
        exp_pct = getattr(bar, "exp_pct", None) if bar is not None else None
        exp_int = getattr(bar, "exp_int", None) if bar is not None else None
        occluded = bool(getattr(bar, "occluded", False)) if bar is not None else False
        effective_paused = bool(paused or occluded)
        self._paused = effective_paused
        self.tracker.update(
            level=None,
            exp_value=exp_int,
            exp_percent=exp_pct,
            max_exp=None,
            now=now,
            paused=effective_paused,
        )
        self._last_state = self.tracker.snapshot(now)
        self._record_history(self._last_state)
        if render:
            self._render(self._last_state)

    def _record_history(self, state: ExpState) -> None:
        """把本次会话新增的精确 EXP 收益按真实时间记入持久化分钟历史。"""
        total = state.total_gain_exp
        if total is None:
            self._last_total_exp = None
            return
        last = self._last_total_exp
        if last is not None and total > last + 1e-9:
            self.history.add(total - last, when=float(self._wall_clock()))
            self.history.flush(force=False)
        self._last_total_exp = total

    def render_now(self, now: float | None = None) -> None:
        """Tab 重新可见时立即用最新统计状态刷一次显示。"""
        now = self._clock() if now is None else float(now)
        self._last_state = self.tracker.snapshot(now)
        self._render(self._last_state)

    def reset_stats(self) -> None:
        self.tracker.reset()
        self.history.clear(save=True)
        self._last_total_exp = None
        self._last_feed = -1e9
        self._last_state = self.tracker.snapshot(self._clock())
        self._render(self._last_state)
        self._status_label.setText("统计已重置，等待新的经验样本…")

    def toggle_suspended(self) -> None:
        suspended = not self.tracker.suspended
        self.tracker.set_suspended(suspended, now=self._clock())
        self._pause_button.setText("恢复统计" if suspended else "暂停统计")
        self._last_state = self.tracker.snapshot(self._clock())
        self._render(self._last_state)

    # ---- 交互与显示 -----------------------------------------------------

    def _on_reset_clicked(self) -> None:
        now = self._clock()
        if now < self._reset_confirm_until:
            self._reset_confirm_until = 0.0
            self._reset_button.setText("重置统计")
            self.reset_stats()
            return
        self._reset_confirm_until = now + 3.0
        self._reset_button.setText("确认重置？")
        self._status_label.setText("再次点击「确认重置？」清空本次统计与最近一周历史；3 秒后自动取消")
        QtCore.QTimer.singleShot(3200, self._restore_reset_button)

    def _restore_reset_button(self) -> None:
        if self._clock() >= self._reset_confirm_until:
            self._reset_confirm_until = 0.0
            try:
                self._reset_button.setText("重置统计")
            except RuntimeError:
                pass

    def closeEvent(self, event) -> None:  # noqa: N802
        _flush_history(self.history)
        try:
            self._history_finalizer.detach()
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(event)

    @staticmethod
    def _fmt_duration(seconds: float | None) -> str:
        if seconds is None or seconds < 0:
            return "—"
        total = int(seconds)
        hours, rem = divmod(total, 3600)
        minutes, secs = divmod(rem, 60)
        if hours > 0:
            return f"{hours:d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    @staticmethod
    def _fmt_exp_rate(value: float | None) -> str:
        """效率显示精确 EXP 数字（EXP/h）。"""
        if value is None:
            return "—"
        return f"{value:,.0f} EXP/h"

    @staticmethod
    def _fmt_exp_gain(value: float | None) -> str:
        """分段收益显示「最近 N 分钟获得的经验」而不是速率。"""
        if value is None:
            return "—"
        if value <= 0.0:
            return "0 EXP"
        return f"+{value:,.0f} EXP"

    @staticmethod
    def _fmt_eta(seconds: float | None) -> str:
        if seconds is None or seconds < 0:
            return "—"
        if seconds < 60:
            return "约 <1 分钟"
        minutes = seconds / 60.0
        if minutes < 60:
            return f"约 {minutes:.0f} 分钟"
        hours = minutes / 60.0
        if hours < 24:
            return f"约 {hours:.1f} 小时"
        return f"约 {hours / 24.0:.1f} 天"

    def _update_trend_labels(self) -> None:
        self._trend_scale_label.setText(self._trend.scale_text())
        self._trend_avg_label.setText(self._trend.mean_text())
        self._trend_zoom_in_btn.setEnabled(self._trend.can_zoom_in)
        self._trend_zoom_out_btn.setEnabled(self._trend.can_zoom_out)

    def _render(self, state: ExpState, *, paused_override: bool | None = None) -> None:
        if self.tracker.suspended:
            status = "已暂停统计"
        elif state.paused or paused_override:
            status = "统计已冻结"
        elif state.waiting and not state.has_data:
            status = "等待状态栏经验识别…（开始获得经验后自动统计）"
        else:
            status = "实时统计中"
        self._status_label.setText(status)
        detail = f"{state.samples} 个样本 · 1Hz 刷新"
        if state.exp_value is None:
            detail += " · 等待经验数值 OCR 识别"
        self._status_label.setToolTip(detail)

        self._metric_labels["session"].setText(
            self._fmt_duration(state.session_sec) if state.has_data else "—"
        )
        if state.exp_value is not None and state.max_exp:
            current = f"{state.exp_value:,.0f}/{state.max_exp:,.0f}"
            if state.exp_percent is not None:
                current += f" ({state.exp_percent:.1f}%)"
        elif state.exp_value is not None:
            current = f"{state.exp_value:,.0f} EXP"
            if state.exp_percent is not None:
                current += f" ({state.exp_percent:.1f}%)"
        elif state.exp_percent is not None:
            current = f"{state.exp_percent:.1f}%"
        else:
            current = "—"
        self._metric_labels["current"].setText(current)
        if state.exp_percent is not None:
            value = int(round(max(0.0, min(100.0, state.exp_percent)) * 10.0))
        else:
            value = 0
        self._progress.setValue(value)
        # 累计获得：本次会话累计精确 EXP
        total = (
            "—"
            if state.total_gain_exp is None
            else f"+{state.total_gain_exp:,.0f} EXP"
        )
        self._metric_labels["total"].setText(total)
        self._metric_labels["eta"].setText(self._fmt_eta(state.eta_sec))
        # 分段收益：最近 10 分钟 / 30 分钟 / 1 小时「获得的经验」（含历史，跨重启）
        wall_now = float(self._wall_clock())
        gain_10 = self.history.window_gain(600.0, wall_now)
        gain_30 = self.history.window_gain(1800.0, wall_now)
        gain_1h = self.history.window_gain(3600.0, wall_now)
        self._metric_labels["rate_10m"].setText(self._fmt_exp_gain(gain_10))
        self._metric_labels["rate_30m"].setText(self._fmt_exp_gain(gain_30))
        self._metric_labels["rate_1h"].setText(self._fmt_exp_gain(gain_1h))
        self._metric_labels["avg"].setText(self._fmt_exp_rate(state.avg_rate_exp))
        for label in self._metric_labels.values():
            label.setToolTip(label.text())
        self._metric_labels["total"].setToolTip("本次会话累计获得的精确 EXP（不含历史会话）")
        self._metric_labels["rate_10m"].setToolTip(
            f"最近 10 分钟共获得 {gain_10:,.0f} EXP（折合 {gain_10 * 6:,.0f} EXP/h）"
        )
        self._metric_labels["rate_30m"].setToolTip(
            f"最近 30 分钟共获得 {gain_30:,.0f} EXP（折合 {gain_30 * 2:,.0f} EXP/h）"
        )
        self._metric_labels["rate_1h"].setToolTip(
            f"最近 1 小时共获得 {gain_1h:,.0f} EXP（折合 {gain_1h:,.0f} EXP/h）"
        )
        if state.avg_rate_exp is not None:
            self._metric_labels["avg"].setToolTip(
                f"本次会话平均 {state.avg_rate_exp:,.0f} EXP/h"
                f"（会话时长 {self._fmt_duration(state.session_sec)}）"
            )
        self._trend.refresh(wall_now)
        self._update_trend_labels()
