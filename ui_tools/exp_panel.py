"""经验统计面板（独立 Tab）：当前经验进度 + 累计收益 + 分时效率 + 趋势图。

参考 Maple_xfeat 的极简经验统计思路（当前 EXP / 每小时效率 / 累计收益），
把原先 9 张指标卡精简为「当前进度 / 累计获得 / 会话时长 / 4 项效率」，
去掉击杀统计、预计升级等不直观且暂无稳定数据源的复杂指标。

- 刷新节流 1Hz；只在当前 Tab 可见时刷新文字/重绘趋势，切走时仅按 1Hz 喂数据；
- 数据源为 UIStateSnapshot.status_bar 的 exp_pct / exp_int，缺失时显示等待识别；
- 无 Qt 绘制依赖的统计逻辑全部在 world/exp_tracker.py。
"""

from __future__ import annotations

import math
import time

from PySide6 import QtCore, QtGui, QtWidgets

from ui_tools import theme as T
from world.exp_tracker import ExpState, ExpTracker


class ExpTrendChart(QtWidgets.QWidget):
    """经验曲线（每分钟·左右滚动）：横轴时间，纵轴每分钟获得的经验（EXP/m）。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._values: list[float] = []
        self._end_wall = time.time()
        self.setMinimumHeight(160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def set_values(self, values: list[float], end_wall: float | None = None) -> None:
        self._values = [float(value) for value in values][-60:]
        self._end_wall = time.time() if end_wall is None else float(end_wall)
        self.update()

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

    def _time_ticks(self, span: int, plot_width: int) -> list[float]:
        """按整分钟刻度返回横轴时间点，避免标签随数据起点杂乱偏移。"""
        if span <= 0:
            return []
        max_labels = max(2, int(plot_width // 70))
        interval_min = 60
        for candidate in (1, 2, 5, 10, 15, 20, 30, 60):
            if span / candidate + 1 <= max_labels:
                interval_min = candidate
                break
        interval_sec = interval_min * 60.0
        first_epoch = self._end_wall - span * 60.0
        tick = math.ceil(first_epoch / interval_sec) * interval_sec
        ticks: list[float] = []
        while tick < self._end_wall - interval_sec * 0.35:
            ticks.append(tick)
            tick += interval_sec
        return ticks

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect().adjusted(2, 2, -2, -2)
        painter.setBrush(QtGui.QColor(T.CARD))
        painter.setPen(QtGui.QPen(QtGui.QColor(T.BORDER_SUBTLE), 1))
        painter.drawRoundedRect(rect, T.RADIUS_MD, T.RADIUS_MD)
        inner = rect.adjusted(14, 12, -14, -10)
        values = self._values
        if not values:
            painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
            painter.drawText(
                inner,
                QtCore.Qt.AlignCenter,
                "暂无经验曲线数据，开始获得经验后自动绘制",
            )
            return
        label_font = QtGui.QFont(T.FONT_FAMILY_UI, 9)
        metrics = QtGui.QFontMetrics(label_font)
        max_value = max(values)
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
            top_color = QtGui.QColor(T.WARNING)
            top_color.setAlpha(92)
            bottom_color = QtGui.QColor(T.WARNING)
            bottom_color.setAlpha(6)
            gradient.setColorAt(0.0, top_color)
            gradient.setColorAt(1.0, bottom_color)
            painter.fillPath(area, gradient)
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor(T.WARNING), 2))
            painter.drawPath(curve)
        else:
            painter.setBrush(QtGui.QBrush(QtGui.QColor(T.WARNING)))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawEllipse(points[0], 3.5, 3.5)
        # 横轴时间刻度（整分钟 + 现在）
        painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
        for tick_epoch in self._time_ticks(count - 1, plot.width()):
            offset_min = (tick_epoch - (self._end_wall - (count - 1) * 60.0)) / 60.0
            x = plot.left() + plot.width() * offset_min / span
            if x > plot.right() - 44:
                break
            painter.drawText(
                QtCore.QRectF(x - 35, plot.bottom() + 3, 70, 14),
                int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop),
                time.strftime("%H:%M", time.localtime(tick_epoch)),
            )
        painter.drawText(
            QtCore.QRectF(plot.right() - 48, plot.bottom() + 3, 48, 14),
            int(QtCore.Qt.AlignRight | QtCore.Qt.AlignTop),
            "现在",
        )


class ExpPanel(QtWidgets.QWidget):
    """经验统计页：当前经验进度 / 累计获得 / 会话时长 / 分时效率 / 趋势图。"""

    _MIN_REFRESH_SEC = 1.0

    def __init__(self, clock=time.perf_counter, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._clock = clock
        self.tracker = ExpTracker()
        self._last_feed = -1e9
        self._last_state: ExpState = self.tracker.snapshot(0.0)
        self._paused = False
        self._reset_confirm_until = 0.0
        self._metric_labels: dict[str, QtWidgets.QLabel] = {}
        self._build_ui()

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
        self._status_label = QtWidgets.QLabel("等待状态栏经验识别…")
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
        self._reset_button.setToolTip("清空本次会话累计、分时效率与经验曲线（需再次点击确认）")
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
        hero_layout.addWidget(self._stat_block("累计获得", "total"), 1)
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

        # 分时效率卡片：本次平均 + 10 分钟 / 30 分钟 / 1 小时（全部精确 EXP 数字）
        efficiency = QtWidgets.QFrame()
        efficiency.setObjectName("expMetricCard")
        eff_layout = QtWidgets.QVBoxLayout(efficiency)
        eff_layout.setContentsMargins(T.SPACE_LG, T.SPACE_MD, T.SPACE_LG, T.SPACE_MD)
        eff_layout.setSpacing(T.SPACE_SM)
        eff_title = QtWidgets.QLabel("效率（精确 EXP / 小时）")
        eff_title.setProperty("muted", True)
        eff_layout.addWidget(eff_title)
        eff_row = QtWidgets.QHBoxLayout()
        eff_row.setSpacing(T.SPACE_XL)
        for label, key in (
            ("本次平均", "avg"),
            ("近 10 分钟", "rate_10m"),
            ("近 30 分钟", "rate_30m"),
            ("近 1 小时", "rate_1h"),
        ):
            eff_row.addWidget(self._stat_block(label, key), 1)
        eff_layout.addLayout(eff_row)
        root.addWidget(efficiency)

        trend_header = QtWidgets.QHBoxLayout()
        trend_title = QtWidgets.QLabel("经验曲线（每分钟·左右滚动）")
        trend_title.setProperty("muted", True)
        trend_header.addWidget(trend_title)
        trend_header.addStretch(1)
        self._trend_avg_label = QtWidgets.QLabel("近60m均 —/m")
        self._trend_avg_label.setToolTip("最近 60 分钟平均每分钟获得的经验")
        trend_header.addWidget(self._trend_avg_label)
        root.addLayout(trend_header)
        self._trend = ExpTrendChart()
        self._trend.setToolTip(
            "横轴为最近 60 分钟的实际时间（右端为现在），纵轴为每分钟获得的经验（EXP/m）；虚线为区间均值"
        )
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
        if render:
            self._render(self._last_state)

    def render_now(self, now: float | None = None) -> None:
        """Tab 重新可见时立即用最新统计状态刷一次显示。"""
        now = self._clock() if now is None else float(now)
        self._last_state = self.tracker.snapshot(now)
        self._render(self._last_state)

    def reset_stats(self) -> None:
        self.tracker.reset()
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
        self._status_label.setText("再次点击「确认重置？」清空本次统计；3 秒后自动取消")
        QtCore.QTimer.singleShot(3200, self._restore_reset_button)

    def _restore_reset_button(self) -> None:
        if self._clock() >= self._reset_confirm_until:
            self._reset_confirm_until = 0.0
            try:
                self._reset_button.setText("重置统计")
            except RuntimeError:
                pass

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
        """效率统一显示精确 EXP 数字（EXP/h），不显示百分比。"""
        if value is None:
            return "—"
        return f"{value:,.0f} EXP/h"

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

    def _render(self, state: ExpState, *, paused_override: bool | None = None) -> None:
        if self.tracker.suspended:
            status = "已暂停统计"
        elif state.paused or paused_override:
            status = "统计已冻结"
        elif state.waiting and not state.has_data:
            status = "等待状态栏经验识别…"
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
        # 累计获得 / 分时效率 / 本次平均：只显示精确 EXP 数字，不显示百分比。
        total = (
            "—"
            if state.total_gain_exp is None
            else f"+{state.total_gain_exp:,.0f} EXP"
        )
        self._metric_labels["total"].setText(total)
        self._metric_labels["eta"].setText(self._fmt_eta(state.eta_sec))
        self._metric_labels["rate_10m"].setText(self._fmt_exp_rate(state.rate_exp_10m))
        self._metric_labels["rate_30m"].setText(self._fmt_exp_rate(state.rate_exp_30m))
        self._metric_labels["rate_1h"].setText(self._fmt_exp_rate(state.rate_exp_1h))
        self._metric_labels["avg"].setText(self._fmt_exp_rate(state.avg_rate_exp))
        for label in self._metric_labels.values():
            label.setToolTip(label.text())
        values = self.tracker.minute_gains()
        self._trend.set_values(values, time.time())
        if values:
            self._trend_avg_label.setText(f"近60m均 {sum(values) / len(values):,.0f}/m")
        else:
            self._trend_avg_label.setText("近60m均 —/m")
