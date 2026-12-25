"""T6.1 UI 统一深色主题：Fusion 调色板 + 组件化 QSS。

分层约定：
- 调色板负责 Fusion 绘制的基础控件（SpinBox 箭头、下拉箭头、菜单等）；
- QSS 负责卡片 / Tab / 表格 / 按钮 / 输入框 / 滚动条等外观细节；
- ``COLORS`` + ``color()`` 是唯一配色入口，其余 UI 文件不再硬编码色值；
- 应用级只应用一次，HUD、配置面板、回放窗口共用同一套配色。

卡片约定（QSS 无法给容器加内边距，由构建代码负责）：
- ``QFrame#card``：卡片底色 + 1px 边框 + 10px 圆角；
- ``QLabel#cardTitle``：区块标题（左侧 3px 强调竖条）；
- ``QLabel#cardHint``：11px 弱化说明；
- ``QWidget#row``：透明行容器（避免子控件继承全局底色盖住卡片）。
"""

from __future__ import annotations

from PySide6 import QtGui, QtWidgets

# ---- 颜色令牌 ---------------------------------------------------------------
BG = "#0e1116"
SURFACE = "#0b1016"
SURFACE_ALT = "#101821"
SURFACE_RAISED = "#18212c"
CARD = "#121922"
CARD_BORDER = "#212c39"
BORDER = "#26303c"
BORDER_STRONG = "#2d3a49"
TEXT = "#d8e0ea"
TEXT_STRONG = "#eef4fa"
MUTED = "#8fa0b3"
ACCENT = "#4d9fff"
SUCCESS = "#3fbf7f"
WARNING = "#ffb347"
DANGER = "#ff6b6b"
DISABLED = "#5c6a7a"
THEME_VERSION = "maplebot-dark-v2"

# ---- 尺寸令牌 ---------------------------------------------------------------
SPACE_XS = 4
SPACE_SM = 8
SPACE_MD = 12
SPACE_LG = 16
RADIUS_SM = 6
RADIUS_MD = 8
RADIUS_LG = 10
FONT_SMALL = 11
FONT_BASE = 12
FONT_TITLE = 13
CONTROL_HEIGHT = 28
TABLE_ROW_HEIGHT = 28
TABLE_HEADER_HEIGHT = 30

COLORS = {
    "bg": BG,
    "surface": SURFACE,
    "surface_alt": SURFACE_ALT,
    "surface_raised": SURFACE_RAISED,
    "card": CARD,
    "card_border": CARD_BORDER,
    "border": BORDER,
    "border_strong": BORDER_STRONG,
    "text": TEXT,
    "text_strong": TEXT_STRONG,
    "muted": MUTED,
    "accent": ACCENT,
    "success": SUCCESS,
    "warning": WARNING,
    "danger": DANGER,
    "disabled": DISABLED,
}


def color(name: str, default: str = TEXT) -> str:
    """按令牌名取色；未知令牌返回 default，避免样式写错就崩。"""
    return COLORS.get(str(name), default)


QSS = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Microsoft YaHei UI";
    font-size: 12px;
}}
QMainWindow, QDialog {{
    background-color: {BG};
}}
QLabel {{
    background: transparent;
    color: {TEXT};
}}

/* ---- 卡片 ---------------------------------------------------------- */
QFrame#card {{
    background: {CARD};
    border: 1px solid {CARD_BORDER};
    border-radius: {RADIUS_LG}px;
}}
QLabel#cardTitle {{
    color: {TEXT_STRONG};
    font-weight: 600;
    border-left: 3px solid {ACCENT};
    padding-left: {SPACE_SM}px;
    background: transparent;
}}
QLabel#cardHint {{
    color: {MUTED};
    font-size: {FONT_SMALL}px;
    background: transparent;
}}
QWidget#row {{
    background: transparent;
}}
QFrame#hline {{
    background: {BORDER};
    border: none;
    max-height: 1px;
}}

/* ---- Tab：下划线指示，去掉拥挤的胶囊感 ----------------------------- */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: {RADIUS_LG}px;
    background: #10151c;
    top: 0;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 8px 12px;
    margin-right: 2px;
    border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:hover {{
    color: {TEXT};
}}
QTabBar::tab:selected {{
    color: {TEXT_STRONG};
    border-bottom: 2px solid {ACCENT};
    font-weight: 600;
}}
QTabWidget#panelTabs QTabBar::tab {{
    padding: 7px 6px;
    font-size: 12px;
}}

/* ---- 按钮 ---------------------------------------------------------- */
QPushButton {{
    background: #1a232e;
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 6px 14px;
    min-height: 20px;
}}
QPushButton:hover {{
    background: #223040;
    border-color: #3d5470;
}}
QPushButton:pressed {{
    background: #141d27;
}}
QPushButton:disabled {{
    color: {DISABLED};
    background: #131920;
    border-color: #222b35;
}}
QPushButton#danger {{
    background: #8f2f2f;
    border-color: #b44646;
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#danger:hover {{
    background: #a83a3a;
}}
QPushButton#primary {{
    background: #1f6f4a;
    border-color: #2f9f6a;
    color: #eafff5;
    font-weight: 600;
}}
QPushButton#primary:hover {{
    background: #25845a;
}}
QPushButton#primary:disabled {{
    background: #131920;
    border-color: #222b35;
    color: {DISABLED};
}}
QPushButton#ghost {{
    background: transparent;
    border: 1px solid {BORDER};
    color: {MUTED};
}}
QPushButton#ghost:hover {{
    background: #161f29;
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QPushButton#ghostDanger {{
    background: transparent;
    border: 1px solid #5a2b2b;
    color: #ff8a8a;
}}
QPushButton#ghostDanger:hover {{
    background: #2a1a1a;
    border-color: #8f3a3a;
    color: #ffb0b0;
}}

/* ---- 输入 ---------------------------------------------------------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE};
    color: {TEXT_STRONG};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
    min-height: 20px;
    selection-background-color: #2f6ab3;
    selection-color: #ffffff;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {DISABLED};
    background: #121820;
}}
QComboBox::drop-down {{
    border: none;
    width: 18px;
}}
QComboBox QAbstractItemView {{
    background: #151d26;
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: #223040;
    selection-color: #ffffff;
    outline: none;
}}
QCheckBox {{
    color: {TEXT};
    spacing: 7px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid #3a4a5e;
    border-radius: 4px;
    background: {SURFACE};
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked {{
    background: {SUCCESS};
    border-color: {SUCCESS};
}}

/* ---- 表格 ---------------------------------------------------------- */
QTableWidget, QTableView, QListWidget, QTreeWidget {{
    background: {SURFACE};
    alternate-background-color: {SURFACE_ALT};
    color: {TEXT};
    gridline-color: #222c37;
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
    selection-background-color: #24405f;
    selection-color: #ffffff;
    outline: none;
}}
QTableWidget::item, QListWidget::item {{
    padding: 4px 6px;
}}
QHeaderView::section {{
    background: #141c25;
    color: #9fb0c0;
    border: none;
    border-right: 1px solid #222c37;
    border-bottom: 1px solid {BORDER};
    padding: 7px 8px;
    font-weight: 600;
}}
QTableCornerButton::section {{
    background: #141c25;
    border: none;
}}
QListWidget::item:selected, QTableWidget::item:selected {{
    background: #24405f;
    color: #ffffff;
}}

/* ---- 滚动区与滚动条 ------------------------------------------------- */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #2b3846;
    min-height: 26px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: #3a4a5e;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: #2b3846;
    min-width: 26px;
    border-radius: 4px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #3a4a5e;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}
QSplitter::handle {{
    background: #0b0f14;
}}
QSplitter::handle:horizontal {{
    width: 5px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: {TEXT};
}}
QProgressBar {{
    border: 1px solid {BORDER_STRONG};
    border-radius: 5px;
    background: {SURFACE};
    color: {TEXT};
    text-align: center;
    min-height: 16px;
}}
QProgressBar::chunk {{
    background: {SUCCESS};
    border-radius: 4px;
}}
QMenu {{
    background: #151d26;
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 7px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: #223040;
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}
QToolTip {{
    background: {SURFACE_RAISED};
    color: {TEXT_STRONG};
    border: 1px solid #3d5470;
    padding: 4px 6px;
}}
"""


def _build_palette() -> QtGui.QPalette:
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(BG))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(TEXT))
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(SURFACE))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(SURFACE_ALT))
    palette.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(SURFACE_RAISED))
    palette.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(TEXT_STRONG))
    palette.setColor(QtGui.QPalette.Text, QtGui.QColor(TEXT))
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor("#1a232e"))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(TEXT))
    palette.setColor(QtGui.QPalette.BrightText, QtGui.QColor("#ffffff"))
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(ACCENT))
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#ffffff"))
    palette.setColor(QtGui.QPalette.Link, QtGui.QColor(ACCENT))
    palette.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor(MUTED))
    for role in (
        QtGui.QPalette.WindowText,
        QtGui.QPalette.Text,
        QtGui.QPalette.ButtonText,
        QtGui.QPalette.ToolTipText,
    ):
        palette.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor(DISABLED))
    return palette


def apply_theme(app: QtWidgets.QApplication | None = None) -> None:
    """应用深色主题（幂等）。Fusion 保证下拉/微调箭头在深色下可见。"""
    target = app if app is not None else QtWidgets.QApplication.instance()
    if target is None:
        return
    if target.property("_maplebot_theme") == THEME_VERSION:
        return
    target.setStyle("Fusion")
    target.setFont(QtGui.QFont("Microsoft YaHei UI", 9))
    target.setPalette(_build_palette())
    target.setStyleSheet(QSS)
    target.setProperty("_maplebot_theme", THEME_VERSION)
