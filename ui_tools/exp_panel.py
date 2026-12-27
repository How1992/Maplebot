"""经验统计面板（独立 Tab）：当前经验进度 + 累计收益 + 分时效率 + 趋势图。

参考 Maple_xfeat 的极简经验统计思路（当前 EXP / 每小时效率 / 累计收益），
把原先 9 张指标卡精简为「当前进度 / 累计获得 / 会话时长 / 4 项效率」，
去掉击杀统计、预计升级等不直观且暂无稳定数据源的复杂指标。

- 刷新节流 1Hz；只在当前 Tab 可见时刷新文字/重绘趋势，切走时仅按 1Hz 喂数据；
- 数据源为 UIStateSnapshot.status_bar 的 exp_pct / exp_int，缺失时显示等待识别；
- 无 Qt 绘制依赖的统计逻辑全部在 world/exp_tracker.py。
"""

from __future__ import annotations

import time

from PySide6 import QtCore, QtGui, QtWidgets

from ui_tools import theme as T
from world.exp_tracker import ExpState, ExpTracker


class ExpTrendChart(QtWidgets.QWidget):
    """迷你每小时获取经验趋势折线图（EXP/h）。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._values: list[float] = []
        self.setMinimumHeight(110)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def set_values(self, values: list[float]) -> None:
        self._values = list(values)[-180:]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect().adjusted(2, 2, -2, -2)
        painter.setBrush(QtGui.QColor(T.CARD))
        painter.setPen(QtGui.QPen(QtGui.QColor(T.BORDER_SUBTLE), 1))
        painter.drawRoundedRect(rect, T.RADIUS_MD, T.RADIUS_MD)
        inner = rect.adjusted(14, 14, -14, -14)
        if len(self._values) < 2:
            painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
            painter.drawText(inner, QtCore.Qt.AlignCenter, "暂无趋势数据，开始获得经验后自动绘制")
            return
        # 网格
        grid_pen = QtGui.QPen(QtGui.QColor(T.BORDER_SUBTLE), 1)
        painter.setPen(grid_pen)
        for ratio in (0.25, 0.5, 0.75):
            y = inner.top() + int(inner.height() * ratio)
            painter.drawLine(inner.left(), y, inner.right(), y)
        lo = 0.0
        hi = max(1.0, max(self._values))
        span = hi - lo
        points: list[QtCore.QPointF] = []
        count = len(self._values)
        for index, value in enumerate(self._values):
            x = inner.left() + inner.width() * index / max(1, count - 1)
            y = inner.bottom() - inner.height() * (value - lo) / span
            points.append(QtCore.QPointF(x, y))
        # 面积
        path = QtGui.QPainterPath()
        path.moveTo(points[0].x(), float(inner.bottom()))
        for point in points:
            path.lineTo(point)
        path.lineTo(points[-1].x(), float(inner.bottom()))
        path.closeSubpath()
        fill = QtGui.QColor(T.ACCENT)
        fill.setAlpha(42)
        painter.fillPath(path, fill)
        # 折线
        line_path = QtGui.QPainterPath()
        line_path.moveTo(points[0])
        for point in points[1:]:
            line_path.lineTo(point)
        painter.setPen(QtGui.QPen(QtGui.QColor(T.ACCENT), 2))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawPath(line_path)
        # 末端点
        painter.setBrush(QtGui.QBrush(QtGui.QColor(T.TEXT_STRONG)))
        painter.setPen(QtGui.QPen(QtGui.QColor(T.ACCENT), 1))
        painter.drawEllipse(points[-1], 3.5, 3.5)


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
        self._reset_button.setToolTip("清空本次会话累计、分时效率与每小时经验趋势图（需再次点击确认）")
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
        trend_title = QtWidgets.QLabel("每小时获取经验趋势")
        trend_title.setProperty("muted", True)
        trend_header.addWidget(trend_title)
        trend_header.addStretch(1)
        trend_unit = QtWidgets.QLabel("单位：EXP/h")
        trend_unit.setProperty("muted", True)
        trend_header.addWidget(trend_unit)
        root.addLayout(trend_header)
        self._trend = ExpTrendChart()
        self._trend.setToolTip(
            "按滚动 1 小时窗口统计的每小时经验获取量（EXP/h）；会话不足 1 小时时按会话至今折算"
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
        self._trend.set_values(self.tracker.hourly_trend())
