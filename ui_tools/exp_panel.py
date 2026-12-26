"""经验统计面板（独立 Tab）：指标卡 + 迷你趋势图 + 暂停/重置统计。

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
    """迷你累计收益趋势折线图。"""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._values: list[float] = []
        self.setMinimumHeight(120)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def set_values(self, values: list[float]) -> None:
        self._values = list(values)[-180:]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = self.rect().adjusted(10, 10, -10, -10)
        painter.setBrush(QtGui.QColor(T.CARD))
        painter.setPen(QtGui.QPen(QtGui.QColor(T.BORDER), 1))
        painter.drawRoundedRect(rect, T.RADIUS_MD, T.RADIUS_MD)
        inner = rect.adjusted(12, 12, -12, -12)
        if len(self._values) < 2:
            painter.setPen(QtGui.QPen(QtGui.QColor(T.MUTED), 1))
            painter.drawText(inner, QtCore.Qt.AlignCenter, "暂无趋势数据（至少需要 2 个有效样本）")
            return
        # 网格
        grid_pen = QtGui.QPen(QtGui.QColor(T.BORDER_SUBTLE), 1)
        painter.setPen(grid_pen)
        for ratio in (0.25, 0.5, 0.75):
            y = inner.top() + int(inner.height() * ratio)
            painter.drawLine(inner.left(), y, inner.right(), y)
        lo = min(self._values)
        hi = max(self._values)
        span = max(1e-6, hi - lo)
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
    """经验统计页：当前经验 / 累计收益 / 10m·30m·1h 效率 / 本次平均 / ETA / 击杀与趋势图。"""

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

    def _metric(self, grid: QtWidgets.QGridLayout, row: int, col: int, title: str, key: str) -> None:
        card = QtWidgets.QFrame()
        card.setObjectName("expMetricCard")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(T.SPACE_MD, T.SPACE_SM, T.SPACE_MD, T.SPACE_SM)
        layout.setSpacing(2)
        title_label = QtWidgets.QLabel(title)
        title_label.setProperty("muted", True)
        title_label.setFont(QtGui.QFont(T.FONT_FAMILY_UI, 11))
        value_label = QtWidgets.QLabel("—")
        value_label.setObjectName("expMetricValue")
        value_label.setFont(QtGui.QFont(T.FONT_FAMILY_MONO, 13, QtGui.QFont.DemiBold))
        value_label.setWordWrap(True)
        value_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        value_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        grid.addWidget(card, row, col)
        self._metric_labels[key] = value_label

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
        self._status_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        header.addWidget(self._status_label, 1)
        self._pause_button = QtWidgets.QPushButton("暂停统计")
        self._pause_button.setObjectName("ghost")
        self._pause_button.setToolTip("冻结/恢复经验统计；恢复后从新样本重新计算，不补算暂停期间变化")
        self._pause_button.clicked.connect(self.toggle_suspended)
        header.addWidget(self._pause_button)
        self._reset_button = QtWidgets.QPushButton("重置统计")
        self._reset_button.setObjectName("ghost")
        self._reset_button.setToolTip("清空本次会话累计、滑动窗口与趋势图（需再次点击确认）")
        self._reset_button.clicked.connect(self._on_reset_clicked)
        header.addWidget(self._reset_button)
        root.addLayout(header)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(T.SPACE_SM)
        self._metric(grid, 0, 0, "会话时长", "session")
        self._metric(grid, 0, 1, "当前经验", "current")
        self._metric(grid, 0, 2, "累计获得", "total")
        self._metric(grid, 1, 0, "10 分钟效率", "rate_10m")
        self._metric(grid, 1, 1, "30 分钟效率", "rate_30m")
        self._metric(grid, 1, 2, "1 小时效率", "rate_1h")
        self._metric(grid, 2, 0, "本次平均", "avg")
        self._metric(grid, 2, 1, "预计升级", "eta")
        self._metric(grid, 2, 2, "击杀统计", "kills")
        root.addLayout(grid)

        self._trend = ExpTrendChart()
        root.addWidget(self._trend, 1)

        hint = QtWidgets.QLabel(
            "数据来源：状态栏色条百分比（10Hz）+ 状态栏文字 OCR 精确 EXP 数值（1Hz）；"
            "10 分钟 / 30 分钟 / 1 小时效率、累计获得与本次平均均显示精确 EXP 数字。"
            " 扫描切图、暂停、接管或采集断流期间自动冻结统计，恢复后重置基线。"
        )
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        hint.setFont(QtGui.QFont(T.FONT_FAMILY_UI, 10))
        root.addWidget(hint)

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
    def _fmt_rate(value: float | None, unit: str) -> str:
        if value is None:
            return "—"
        if abs(value) >= 10000:
            return f"{value:,.0f} {unit}"
        if abs(value) >= 100:
            return f"{value:,.1f} {unit}"
        return f"{value:.2f} {unit}"

    @staticmethod
    def _fmt_exp_rate(value: float | None) -> str:
        """效率统一显示精确 EXP 数字（EXP/h），不再显示百分比。"""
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

    @staticmethod
    def _fmt_value(value: float | None) -> str:
        if value is None:
            return "—"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.1f}" if abs(value - round(value)) > 1e-6 else f"{value:.0f}"

    def _render(self, state: ExpState, *, paused_override: bool | None = None) -> None:
        if self.tracker.suspended:
            self._status_label.setText("统计已暂停（用户手动暂停，点击「恢复统计」继续）")
        elif state.paused or paused_override:
            self._status_label.setText("统计已冻结（脚本暂停/接管/采集断流中，恢复后重新建立基线）")
        elif state.waiting and not state.has_data:
            self._status_label.setText("等待状态栏经验识别…（未接入经验源时保持 —）")
        else:
            samples = f"{state.samples} 个样本"
            ocr_hint = "" if state.exp_value is not None else " · 等待经验数值 OCR 识别"
            self._status_label.setText(f"实时统计中 · {samples} · 1Hz 刷新{ocr_hint}")
        self._metric_labels["session"].setText(self._fmt_duration(state.session_sec))
        level_text = "" if state.level is None else f"Lv.{state.level} · "
        if state.exp_value is not None and state.max_exp:
            current = f"{level_text}{state.exp_value:,.0f}/{state.max_exp:,.0f}"
            if state.exp_percent is not None:
                current += f" ({state.exp_percent:.1f}%)"
        elif state.exp_value is not None:
            current = f"{level_text}{state.exp_value:,.0f} EXP"
            if state.exp_percent is not None:
                current += f" ({state.exp_percent:.1f}%)"
        elif state.exp_percent is not None:
            current = f"{level_text}{state.exp_percent:.1f}%"
        else:
            current = "—"
        self._metric_labels["current"].setText(current)
        # 累计获得 / 10m·30m·1h 效率 / 本次平均：只显示精确 EXP 数字，不显示百分比。
        total = (
            "—"
            if state.total_gain_exp is None
            else f"+{state.total_gain_exp:,.0f} EXP"
        )
        self._metric_labels["total"].setText(total)
        self._metric_labels["rate_10m"].setText(self._fmt_exp_rate(state.rate_exp_10m))
        self._metric_labels["rate_30m"].setText(self._fmt_exp_rate(state.rate_exp_30m))
        self._metric_labels["rate_1h"].setText(self._fmt_exp_rate(state.rate_exp_1h))
        self._metric_labels["avg"].setText(self._fmt_exp_rate(state.avg_rate_exp))
        self._metric_labels["eta"].setText(self._fmt_eta(state.eta_sec))
        if state.kills:
            self._metric_labels["kills"].setText(
                f"{state.kills} 只 · {self._fmt_rate(state.kills_per_hour, '只/h')}"
            )
            self._metric_labels["kills"].setStyleSheet("")
        else:
            # 暂无可靠击杀事件源时置灰，避免误读为“确实 0 击杀”。
            self._metric_labels["kills"].setText("0 只 · —")
            self._metric_labels["kills"].setStyleSheet(f"color:{T.MUTED};")
        for label in self._metric_labels.values():
            label.setToolTip(label.text())
        self._trend.set_values(self.tracker.trend())
