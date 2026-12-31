"""轻量 UI 复用组件：徽章 / 生效方式 Tag / 可折叠卡片 / 双列紧凑表单。

全部只依赖 PySide6 与主题令牌，不碰业务层，供 HUD 与控制面板共用。
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ui_tools.theme import FONT_SMALL, MUTED, RADIUS_LG, SPACE_LG, SPACE_MD, soft_rgba


def badge_style(color_hex: str) -> str:
    """彩色胶囊徽章样式：同色系文字 + 描边 + 半透明底色。"""
    tone = str(color_hex or MUTED)
    return (
        f"color:{tone}; font-weight:600; font-size:{FONT_SMALL + 1}px;"
        f" border:1px solid {tone}; border-radius:11px;"
        f" padding:3px 11px; background:{soft_rgba(tone, 0.14)};"
    )


class Badge(QtWidgets.QLabel):
    """彩色状态徽章（掌权层 / 提示）。"""

    def __init__(self, text: str = "—", color_hex: str = MUTED, parent=None) -> None:
        super().__init__(text, parent)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.set_badge(text, color_hex)

    def set_badge(self, text: str, color_hex: str = MUTED) -> None:
        self.setText(str(text))
        self.setStyleSheet(badge_style(color_hex))


class EffectTag(QtWidgets.QLabel):
    """生效方式小徽章：绿=即时生效 / 琥珀=重启生效。"""

    def __init__(self, effect: str | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.set_effect(effect)

    def set_effect(self, effect: str | None) -> None:
        effect = str(effect or "").strip().lower()
        if effect == "instant":
            self.setObjectName("tagInstant")
            self.setText("● 即时生效")
            self.setToolTip("保存后立即热重载生效")
            self.show()
        elif effect == "restart":
            self.setObjectName("tagRestart")
            self.setText("● 重启生效")
            self.setToolTip("保存后需重启程序才会切换")
            self.show()
        else:
            self.hide()
            return
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)


class Card(QtWidgets.QFrame):
    """统一卡片：14px 内边距 / 10px 圆角 / 低对比细线。

    - ``effect``：标题右侧的生效方式徽章（instant / restart）；
    - ``collapsible``：标题变为可折叠按钮，``expanded`` 控制默认展开状态；
    - ``body``：内容布局，调用方把表单/表格塞进来即可。
    """

    def __init__(
        self,
        title: str,
        hint: str = "",
        *,
        effect: str | None = None,
        collapsible: bool = False,
        expanded: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._title = str(title)
        self._collapsible = bool(collapsible)
        self._expanded = bool(expanded) if collapsible else True
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(SPACE_LG, SPACE_MD, SPACE_LG, SPACE_MD)
        outer.setSpacing(8)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.header_button: QtWidgets.QToolButton | None = None
        self.title_label: QtWidgets.QLabel | None = None
        if collapsible:
            button = QtWidgets.QToolButton()
            button.setObjectName("collapseHeader")
            button.setCheckable(True)
            button.setChecked(self._expanded)
            button.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
            )
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.toggled.connect(self._on_toggled)
            self.header_button = button
            header.addWidget(button, 1)
        else:
            title_label = QtWidgets.QLabel(self._title)
            title_label.setObjectName("cardTitle")
            self.title_label = title_label
            header.addWidget(title_label)
        self.effect_tag: EffectTag | None = None
        if effect:
            self.effect_tag = EffectTag(effect)
            header.addWidget(self.effect_tag)
        if not collapsible:
            header.addStretch(1)
        outer.addLayout(header)

        self._content = QtWidgets.QWidget()
        self._content.setObjectName("row")
        self.body = QtWidgets.QVBoxLayout(self._content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(8)
        if hint:
            note = QtWidgets.QLabel(hint)
            note.setObjectName("cardHint")
            note.setWordWrap(True)
            note.setSizePolicy(
                QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
            )
            self.body.addWidget(note)
        outer.addWidget(self._content)
        if collapsible:
            self._apply_expanded(self._expanded)

    @property
    def expanded(self) -> bool:
        return self._expanded

    def _on_toggled(self, checked: bool) -> None:
        self._expanded = bool(checked)
        self._apply_expanded(self._expanded)

    def _apply_expanded(self, expanded: bool) -> None:
        self._content.setVisible(bool(expanded))
        if self.header_button is not None:
            arrow = "▾" if expanded else "▸"
            self.header_button.setText(f"{arrow}  {self._title}")

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if self.header_button is not None and self.header_button.isChecked() != expanded:
            self.header_button.setChecked(expanded)
            return
        self._expanded = expanded
        self._apply_expanded(expanded)


class CompactForm(QtWidgets.QGridLayout):
    """双列紧凑表单：字段标签在上、控件在下，两个字段并排占一行。

    ``addRow(label, field)`` 自动按 2 列流式排布；``addRow(widget)`` 或
    ``full=True`` 占满整行（长文本路径 / 复选框等）。
    """

    def __init__(self) -> None:
        super().__init__()
        self.setContentsMargins(0, 0, 0, 0)
        self.setHorizontalSpacing(12)
        self.setVerticalSpacing(8)
        self._row = 0
        self._col = 0

    def _flush(self) -> None:
        if self._col > 0:
            self._row += 1
            self._col = 0

    def _add_cell(
        self,
        label: str | None,
        field: QtWidgets.QWidget,
        row: int,
        col: int,
        span: int,
    ) -> None:
        cell = QtWidgets.QWidget()
        cell.setObjectName("fieldCell")
        box = QtWidgets.QVBoxLayout(cell)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(3)
        text = "" if label is None else str(label)
        field.setProperty("fieldCaption", text)
        if text:
            caption = QtWidgets.QLabel(text)
            caption.setObjectName("fieldLabel")
            box.addWidget(caption)
        box.addWidget(field)
        self.addWidget(cell, row, col, 1, span)

    def addRow(
        self,
        label_or_widget,
        field: QtWidgets.QWidget | None = None,
        *,
        full: bool = False,
    ) -> None:
        if field is None:
            self._flush()
            self.addWidget(label_or_widget, self._row, 0, 1, 2)
            self._row += 1
            return
        if full:
            self._flush()
            self._add_cell(str(label_or_widget), field, self._row, 0, 2)
            self._row += 1
            return
        self._add_cell(str(label_or_widget), field, self._row, self._col, 1)
        self._col += 1
        if self._col >= 2:
            self._row += 1
            self._col = 0

    def finish(self) -> None:
        """结束流式排布（补一个仅占一列的末行），一般由布局自动处理。"""
        self._flush()
