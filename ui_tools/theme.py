"""T6.1 UI 统一深色主题：Fusion 调色板 + 组件化 QSS。

分层约定：
- 调色板负责 Fusion 绘制的基础控件（SpinBox 箭头、下拉箭头、菜单等）；
- QSS 负责卡片 / Tab / 表格 / 按钮 / 输入框 / 滚动条等外观细节；
- 颜色令牌与 ``color()`` 是唯一配色入口，其余 UI 文件不再硬编码色值；
- 应用级只应用一次，HUD、配置面板、回放窗口共用同一套配色。

视觉层级（由深到浅）：``bg`` → ``surface`` → ``card`` → ``elevated``；
卡片靠微弱底色层级 + 低对比 1px 细线区分，不再满屏亮框。
"""

from __future__ import annotations

from PySide6 import QtGui, QtWidgets

# ---- 颜色令牌：背景分层 -----------------------------------------------------
BG = "#0d1116"
SURFACE = "#111821"
SURFACE_ALT = "#0f151d"
SURFACE_RAISED = "#1a2432"
CARD = "#141c26"
ELEVATED = "#1c2735"
CANVAS_BG = "#11151a"

# ---- 颜色令牌：边框 ---------------------------------------------------------
CARD_BORDER = "#202b38"
BORDER_SUBTLE = "#1c2632"
BORDER = "#242f3d"
BORDER_STRONG = "#2e3c4d"

# ---- 颜色令牌：文字三级 -----------------------------------------------------
TEXT_STRONG = "#eff4fa"
TEXT = "#d8e0ea"
MUTED = "#8fa0b3"
DISABLED = "#5c6a7a"

# ---- 颜色令牌：状态色 -------------------------------------------------------
ACCENT = "#4d9fff"
SUCCESS = "#3fbf7f"
WARNING = "#ffb347"
DANGER = "#ff6b6b"
GUARD = "#d946ef"
BORDER_FOCUS = ACCENT
WHITE = "#ffffff"

# 半透明底色（徽章 / Tag / 横幅）：QSS 与 setStyleSheet 都直接可用。
ACCENT_SOFT = "rgba(77, 159, 255, 0.16)"
SUCCESS_SOFT = "rgba(63, 191, 127, 0.16)"
WARNING_SOFT = "rgba(255, 179, 71, 0.16)"
DANGER_SOFT = "rgba(255, 107, 107, 0.15)"
MUTED_SOFT = "rgba(143, 160, 179, 0.14)"

# ---- 颜色令牌：画布悬浮层 / 交互态 ------------------------------------------
OVERLAY_BG = "#0b1016"
OVERLAY_BORDER = "#eef3fa"
SHADOW = "#000000"
DIVIDER = BORDER_SUBTLE
TAB_PANE_BG = "#10161e"
BTN_HOVER = "#223044"
BTN_PRESSED = "#16202c"
BTN_DISABLED_BG = "#121821"
INPUT_DISABLED_BG = "#11171f"
PRIMARY_BG = "#1c6e4b"
PRIMARY_HOVER = "#237d57"
PRIMARY_BORDER = "#2d9464"
PRIMARY_BORDER_HOVER = "#3aa878"
PRIMARY_PRESSED = "#155a3d"
DANGER_BG = "#b23a3a"
DANGER_HOVER = "#c44444"
DANGER_BORDER = "#c94a4a"
DANGER_BORDER_HOVER = "#dc5a5a"
DANGER_PRESSED = "#933030"
DANGER_TEXT = "#ffffff"
DANGER_SOFT_TEXT = "#ff8a8a"
DANGER_SOFT_TEXT_HOVER = "#ffb0b0"
STALE_TEXT = "#ff9a9a"
SELECTION_BG = "#21405f"
SELECTION_BG_ALT = "#223040"
SELECTION_TEXT = "#ffffff"
INPUT_SELECTION_BG = "#2f6ab3"
CHECK_BORDER = "#3a4a5e"
SCROLL_HANDLE = "#2b3846"
SCROLL_HANDLE_HOVER = "#3a4a5e"
TABLE_HEADER_TEXT = "#9fb0c0"

THEME_VERSION = "maplebot-dark-v4"

# ---- 字体栈 -----------------------------------------------------------------
FONT_FAMILY_UI = '"Microsoft YaHei UI", "Segoe UI"'
FONT_FAMILY_MONO = '"JetBrains Mono", "Cascadia Mono", "Consolas"'

# ---- 尺寸令牌 ---------------------------------------------------------------
SPACE_XS = 4
SPACE_SM = 8
SPACE_MD = 12
SPACE_LG = 14
SPACE_XL = 18
RADIUS_SM = 6
RADIUS_MD = 8
RADIUS_LG = 10
FONT_SMALL = 11
FONT_BASE = 12
FONT_TITLE = 13
CONTROL_HEIGHT = 30
TABLE_ROW_HEIGHT = 30
TABLE_HEADER_HEIGHT = 32
HEADER_HEIGHT = 50

# ---- 画布 / 业务语义色（集中收口，值保持与既有预览配色一致） ----------------
PLATFORM = "#4f7ea8"
PLATFORM_CURRENT = "#ffb347"
DECOR = "#5a6572"
ROPE = "#3fbf7f"
ROPE_CURRENT = "#7cfc9a"
# 梯子（WZ ladder l=1）与绳子分开配色：梯子用暖木色，绳子保持绿色。
LADDER = "#e0a458"
LADDER_CURRENT = "#ffd08a"
PLAYER = "#ffd23f"
VELOCITY = "#ff7043"
EFF_X = "#b06bff"

EDGE_COLORS = {
    "WALK": "#9aa7b4",
    "JUMP": "#ff9f43",
    "DROP": "#4da3ff",
    "DOWN_JUMP": "#ff5c8a",
    "CLIMB": "#3fbf7f",
    "CLIMB_DOWN": "#2f8f6b",
    # 绳抓/绳链/瞬移改为青蓝与靛蓝系，避免与守卫紫品红（GUARD）撞色。
    "ROPE_GRAB": "#22b8cf",
    "ROPE_CHAIN": "#5eead4",
    "TELEPORT": "#7c9cff",
}
MONSTER_USABLE = "#3fbf7f"
MONSTER_BRIDGED = "#8a97a6"
MONSTER_BLOCKED = "#c05a5a"
YOLO_PLAYER = "#ffd23f"
CV_PLAYER = "#4dd0e1"
CV_FEET = "#ff4d4f"
CV_FEATURE = "#ff70ff"
CV_NAMETAG = "#ff9f43"
CV_ESTIMATE = "#ffb428"
MINIMAP_BOX = "#3cf028"
MINIMAP_DOT = "#ffff00"
ATTACK_RANGE = "#6ea8ff"
# 战斗意图叠加：追击/聚怪/站位/锁定/贴边禁战（复用现有状态色体系）。
INTENT_CHASE = "#ff9f43"
INTENT_CLUSTER = "#b388ff"
INTENT_STAND = "#4dd0e1"
INTENT_LOCK = "#ffd166"
INTENT_EDGE_FORBID = DANGER
# 拓扑/寻路高亮语义色：活动路线、人工禁用边、失败惩罚边。
ROUTE_ACTIVE = "#ffd166"
EDGE_DISABLED = "#657384"
EDGE_PUNISHED = "#ffb347"

# 掌权层配色：Safety 红 / Event 黄 / Combat 橙 / Patrol 绿 / Override 青。
OWNER_COLORS = {
    "Safety": "#ff4d4f",
    "Event": "#ffd23f",
    "Guard": GUARD,
    "Combat": "#ff9f43",
    "Patrol": "#3fbf7f",
    "Override": "#4dd0e1",
    "Emergency": "#ff4d4f",
    "Idle": "#4da3ff",
}

# 连接状态配色：在线/已连接=绿、监听中=橙、未启用=灰、失败=红。
LINK_LEVEL_COLORS = {
    "ok": SUCCESS,
    "warn": "#ffb347",
    "off": "#8a97a6",
    "error": DANGER,
}

COLORS = {
    # 背景分层
    "bg": BG,
    "surface": SURFACE,
    "surface_alt": SURFACE_ALT,
    "surface_raised": SURFACE_RAISED,
    "elevated": ELEVATED,
    "card": CARD,
    "canvas_bg": CANVAS_BG,
    # 边框
    "card_border": CARD_BORDER,
    "border_subtle": BORDER_SUBTLE,
    "border": BORDER,
    "border_strong": BORDER_STRONG,
    "border_focus": BORDER_FOCUS,
    # 文字
    "text": TEXT,
    "text_strong": TEXT_STRONG,
    "muted": MUTED,
    "disabled": DISABLED,
    # 状态
    "accent": ACCENT,
    "accent_soft": ACCENT_SOFT,
    "success": SUCCESS,
    "success_soft": SUCCESS_SOFT,
    "warning": WARNING,
    "warning_soft": WARNING_SOFT,
    "danger": DANGER,
    "danger_soft": DANGER_SOFT,
    "muted_soft": MUTED_SOFT,
    "route_active": ROUTE_ACTIVE,
    "edge_disabled": EDGE_DISABLED,
    "edge_punished": EDGE_PUNISHED,
    "ladder": LADDER,
    "ladder_current": LADDER_CURRENT,
    "intent_chase": INTENT_CHASE,
    "intent_cluster": INTENT_CLUSTER,
    "intent_stand": INTENT_STAND,
    "intent_lock": INTENT_LOCK,
    "intent_edge_forbid": INTENT_EDGE_FORBID,
    "overlay_bg": OVERLAY_BG,
    "overlay_border": OVERLAY_BORDER,
    "divider": DIVIDER,
    "pause_neutral": ACCENT,
    "pause_warning": WARNING,
    "pause_danger": DANGER,
}


def color(name: str, default: str = TEXT) -> str:
    """按令牌名取色；未知令牌返回 default，避免样式写错就崩。"""
    return COLORS.get(str(name), default)


def soft_rgba(hex_color: str, alpha: float) -> str:
    """把 #rrggbb 颜色转成半透明 ``rgba(r,g,b,a)``，用于徽章/Tag 底色。"""
    value = str(hex_color or "").lstrip("#")
    if len(value) != 6:
        value = TEXT.lstrip("#")
    try:
        r, g, b = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        r, g, b = 216, 224, 234
    return f"rgba({r}, {g}, {b}, {max(0.0, min(1.0, float(alpha))):.2f})"


def qcolor(token: str, alpha: int | float | None = None) -> QtGui.QColor:
    """按令牌名或色值创建 ``QColor``；``alpha`` 为 0~1 时自动换算到 0~255。"""
    raw = COLORS.get(str(token), str(token))
    color = QtGui.QColor(raw)
    if alpha is not None:
        value = float(alpha)
        if 0.0 <= value <= 1.0:
            value *= 255.0
        color.setAlpha(max(0, min(255, int(round(value)))))
    return color


def font(
    size: int = 9,
    *,
    mono: bool = False,
    bold: bool = False,
    weight: QtGui.QFont.Weight | None = None,
) -> QtGui.QFont:
    """按主题字体栈创建 ``QFont``（UI 走 YaHei/Segoe，等宽走 JetBrains/Cascadia）。"""
    stack = FONT_FAMILY_MONO if mono else FONT_FAMILY_UI
    families = [part.strip().strip('"').strip("'") for part in stack.split(",") if part.strip()]
    result = QtGui.QFont(families[0] if families else "Segoe UI", size)
    if families:
        result.setFamilies(families)
    if weight is not None:
        result.setWeight(weight)
    if bold:
        result.setBold(True)
    return result


QSS = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: {FONT_FAMILY_UI};
    font-size: 12px;
}}
QMainWindow, QDialog {{
    background-color: {BG};
}}
QLabel {{
    background: transparent;
    color: {TEXT};
}}
QLabel#mono, QLabel#bottomLabel, QTextEdit#logView {{
    font-family: {FONT_FAMILY_MONO};
}}

/* ---- 全局顶栏 / 底栏 ------------------------------------------------- */
QFrame#headerBar {{
    background: {SURFACE};
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
QFrame#headerBar QLabel {{
    background: transparent;
}}
QLabel#brand {{
    color: {TEXT_STRONG};
    font-weight: 700;
    font-size: 12px;
    padding-right: 0px;
}}
QLabel#mapBadge {{
    background: {ELEVATED};
    color: {TEXT_STRONG};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 9px;
    padding: 1px 6px;
    font-size: 10px;
    font-weight: 600;
}}
QLabel#linkBadge {{
    color: {MUTED};
    font-size: 9px;
}}
QFrame#headerDivider {{
    background: {DIVIDER};
    border: none;
    min-width: 1px;
    max-width: 1px;
}}
QLabel#dirtyHint {{
    color: {WARNING};
    font-size: 11px;
    font-weight: 600;
    padding-right: 4px;
}}
QLabel#pill {{
    background: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
    padding: 3px 9px;
    font-size: 11px;
}}
QLabel#pillAccent {{
    background: {ACCENT_SOFT};
    color: {TEXT_STRONG};
    border: 1px solid {ACCENT};
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
}}
QFrame#headerBar QLabel#vitalsCapsule {{
    background: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 11px;
    padding: 2px 8px;
    font-size: 10px;
    font-weight: 600;
}}
QLabel#summary {{
    color: {MUTED};
    font-size: 11px;
}}
QLabel#pauseReason {{
    color: {MUTED};
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 4px;
    background: transparent;
}}
QLabel#staleBanner {{
    color: {STALE_TEXT};
    background: {DANGER_SOFT};
    border: 1px solid {soft_rgba(DANGER, 0.38)};
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QWidget#banner {{
    background: transparent;
}}
QFrame#bottomBar {{
    background: {SURFACE};
    border: none;
    border-top: 1px solid {BORDER_SUBTLE};
}}
QFrame#bottomBar QLabel {{
    background: transparent;
}}
QLabel#bottomLabel {{
    color: {MUTED};
    font-size: 11px;
}}
QFrame#visionToolbar {{
    background: {SURFACE_ALT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}
QFrame#visionToolbar QLabel {{
    color: {MUTED};
    font-size: {FONT_SMALL}px;
}}
QFrame#visionToolbar QPushButton {{
    padding: 0px 8px;
    min-height: 22px;
    max-height: 24px;
    font-size: {FONT_SMALL}px;
    border-radius: 6px;
}}
QFrame#visionToolbar QComboBox {{
    padding: 0px 5px;
    min-height: 20px;
    max-height: 24px;
    font-size: {FONT_SMALL}px;
    border-radius: 6px;
}}
QFrame#visionToolbar QComboBox::drop-down {{
    width: 15px;
}}
QFrame#visionToolbar QCheckBox {{
    color: {TEXT};
    font-size: {FONT_SMALL}px;
    spacing: 4px;
}}
QFrame#visionToolbar QCheckBox::indicator {{
    width: 13px;
    height: 13px;
    border-radius: 3px;
}}
QFrame#visionFooter {{
    background: {SURFACE_ALT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}
QFrame#visionFooter QLabel {{
    background: transparent;
    font-size: 10px;
}}
QLabel#visionFooterLeft {{
    color: {TEXT};
    font-size: 10px;
}}
QLabel#visionFooterHint {{
    color: {MUTED};
    font-size: 10px;
}}
QWidget#row {{
    background: transparent;
}}
QWidget#fieldCell {{
    background: transparent;
}}
QLabel#fieldLabel {{
    color: {MUTED};
    font-size: 11px;
}}

/* ---- 卡片 ---------------------------------------------------------- */
QFrame#card {{
    background: {CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_LG}px;
}}
QFrame#subPanel {{
    background: {SURFACE_ALT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}
QFrame#saveBar {{
    background: transparent;
    border: none;
    border-top: 1px solid {BORDER_SUBTLE};
}}
QLabel#cardTitle {{
    color: {TEXT_STRONG};
    font-weight: 600;
    border-left: 2px solid {ACCENT};
    padding-left: {SPACE_SM}px;
    background: transparent;
}}
QToolButton#collapseHeader {{
    background: transparent;
    border: none;
    color: {TEXT_STRONG};
    font-weight: 600;
    text-align: left;
    padding: 0px;
}}
QToolButton#collapseHeader:hover {{
    color: {ACCENT};
}}
QLabel#cardHint {{
    color: {MUTED};
    font-size: {FONT_SMALL}px;
    background: transparent;
}}
QLabel#tagInstant {{
    color: {SUCCESS};
    background: {SUCCESS_SOFT};
    border: 1px solid rgba(63, 191, 127, 0.35);
    border-radius: 8px;
    padding: 1px 7px;
    font-size: 10px;
}}
QLabel#tagRestart {{
    color: {WARNING};
    background: {WARNING_SOFT};
    border: 1px solid rgba(255, 179, 71, 0.35);
    border-radius: 8px;
    padding: 1px 7px;
    font-size: 10px;
}}
QFrame#hline {{
    background: {BORDER_SUBTLE};
    border: none;
    max-height: 1px;
}}

/* ---- Tab：主视图分段切换器 ------------------------------------------ */
QTabWidget::pane {{
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_LG}px;
    background: {TAB_PANE_BG};
    top: 0;
}}
QTabWidget#mainTabs::pane {{
    border: none;
    border-radius: 0px;
    background: transparent;
}}
QTabWidget#mainTabs QTabBar {{
    background: transparent;
}}
QTabWidget#mainTabs QTabBar::tab {{
    background: {CARD};
    color: {MUTED};
    padding: 6px 16px;
    margin: 2px 6px 6px 0px;
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}
QTabWidget#mainTabs QTabBar::tab:hover {{
    color: {TEXT};
    border-color: {BORDER_STRONG};
}}
QTabWidget#mainTabs QTabBar::tab:selected {{
    background: {ACCENT_SOFT};
    color: {TEXT_STRONG};
    border: 1px solid {ACCENT};
    font-weight: 600;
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
QTabWidget#panelTabs::pane, QTabWidget#subTabs::pane {{
    border: none;
    background: transparent;
}}
QTabWidget#panelTabs QTabBar::tab {{
    padding: 8px 4px;
    font-size: 12px;
    margin-right: 0px;
}}
QTabWidget#subTabs QTabBar::tab {{
    padding: 6px 10px;
    font-size: 11px;
}}

/* ---- 按钮：Primary / Secondary / Ghost / Danger --------------------- */
QPushButton {{
    background: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 0px 12px;
    min-height: 30px;
}}
QPushButton:hover {{
    background: {BTN_HOVER};
    border-color: {BORDER_STRONG};
}}
QPushButton:pressed {{
    background: {BTN_PRESSED};
}}
QPushButton:disabled {{
    color: {DISABLED};
    background: {BTN_DISABLED_BG};
    border-color: {BORDER_SUBTLE};
}}
QPushButton#primary {{
    background: {PRIMARY_BG};
    border-color: {PRIMARY_BORDER};
    color: #eafff5;
    font-weight: 600;
}}
QPushButton#primary:hover {{
    background: {PRIMARY_HOVER};
    border-color: {PRIMARY_BORDER_HOVER};
}}
QPushButton#primary:pressed {{
    background: {PRIMARY_PRESSED};
}}
QPushButton#primary:disabled {{
    background: {BTN_DISABLED_BG};
    border-color: {BORDER_SUBTLE};
    color: {DISABLED};
}}
QPushButton#quiet {{
    background: transparent;
    border: 1px solid transparent;
    color: {MUTED};
    padding: 0px 9px;
    min-height: 28px;
    font-weight: 500;
}}
QPushButton#quiet:hover {{
    background: {ELEVATED};
    border-color: {BORDER_SUBTLE};
    color: {TEXT};
}}
QPushButton#quiet:pressed {{
    background: {BTN_PRESSED};
}}
QPushButton#quiet:disabled {{
    color: {DISABLED};
    background: transparent;
    border-color: transparent;
}}
QPushButton#secondary {{
    background: transparent;
    border: 1px solid {BORDER_STRONG};
    color: {TEXT};
}}
QPushButton#secondary:hover {{
    background: {ELEVATED};
    border-color: {BORDER_FOCUS};
}}
QPushButton#ghost {{
    background: transparent;
    border: 1px solid {BORDER_SUBTLE};
    color: {MUTED};
}}
QPushButton#ghost:hover {{
    background: {ELEVATED};
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QPushButton#miniGhost {{
    background: transparent;
    border: 1px solid {BORDER_SUBTLE};
    color: {MUTED};
    border-radius: 6px;
    padding: 0px 8px;
    min-height: 20px;
    max-height: 20px;
    font-size: 11px;
}}
QPushButton#miniGhost:hover {{
    background: {ELEVATED};
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QPushButton#miniGhost:disabled {{
    color: {DISABLED};
    border-color: {BORDER_SUBTLE};
    background: transparent;
}}
QPushButton#danger {{
    background: {DANGER_BG};
    border-color: {DANGER_BORDER};
    color: {DANGER_TEXT};
    font-weight: 700;
    padding: 0px 14px;
}}
QPushButton#danger:hover {{
    background: {DANGER_HOVER};
    border-color: {DANGER_BORDER_HOVER};
}}
QPushButton#danger:pressed {{
    background: {DANGER_PRESSED};
}}
QPushButton#ghostDanger {{
    background: transparent;
    border: 1px solid {soft_rgba(DANGER, 0.42)};
    color: {DANGER_SOFT_TEXT};
}}
QPushButton#ghostDanger:hover {{
    background: {DANGER_SOFT};
    border-color: {DANGER};
    color: {DANGER_SOFT_TEXT_HOVER};
}}

/* ---- 输入 ---------------------------------------------------------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE};
    color: {TEXT_STRONG};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
    min-height: 20px;
    selection-background-color: {INPUT_SELECTION_BG};
    selection-color: {SELECTION_TEXT};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {DISABLED};
    background: {INPUT_DISABLED_BG};
}}
QComboBox::drop-down {{
    border: none;
    width: 18px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: {SELECTION_BG_ALT};
    selection-color: {SELECTION_TEXT};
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
    border: 1px solid {CHECK_BORDER};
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
    gridline-color: {BORDER_SUBTLE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
    selection-background-color: {SELECTION_BG};
    selection-color: {SELECTION_TEXT};
    outline: none;
}}
QTableWidget::item, QListWidget::item {{
    padding: 4px 6px;
}}
QHeaderView::section {{
    background: {CARD};
    color: {TABLE_HEADER_TEXT};
    border: none;
    border-right: 1px solid {BORDER_SUBTLE};
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding: 6px 8px;
    min-height: {TABLE_HEADER_HEIGHT - 12}px;
    font-weight: 600;
}}
QTableCornerButton::section {{
    background: {CARD};
    border: none;
}}
QListWidget::item:selected, QTableWidget::item:selected {{
    background: {SELECTION_BG};
    color: {SELECTION_TEXT};
}}

/* ---- 滚动区与滚动条 ------------------------------------------------- */
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {SCROLL_HANDLE};
    min-height: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {SCROLL_HANDLE_HOVER};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {SCROLL_HANDLE};
    min-width: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {SCROLL_HANDLE_HOVER};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}
QSplitter::handle {{
    background: {BG};
}}
QSplitter::handle:horizontal {{
    width: 6px;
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
    border: 1px solid {BORDER};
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
    background: {SURFACE_RAISED};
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
    background: {SELECTION_BG_ALT};
    color: {SELECTION_TEXT};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}
QToolTip {{
    background: {SURFACE_RAISED};
    color: {TEXT_STRONG};
    border: 1px solid {BORDER_STRONG};
    padding: 4px 6px;
}}

/* ---- 运行日志页 / 经验统计页 --------------------------------------- */
QTextEdit#logView {{
    font-family: {FONT_FAMILY_MONO};
    font-size: {FONT_SMALL}px;
    background: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
    padding: 4px;
}}
QLabel#sectionTitle {{
    color: {TEXT_STRONG};
    font-size: 14px;
    font-weight: 600;
    background: transparent;
}}
QFrame#expMetricCard {{
    background: {SURFACE_ALT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}
QLabel#expMetricValue {{
    color: {TEXT_STRONG};
    background: transparent;
}}
QLabel#expHeroValue {{
    color: {TEXT_STRONG};
    background: transparent;
}}
QLabel[muted="true"] {{
    color: {MUTED};
    font-size: 11px;
}}
QProgressBar#expProgress {{
    background: {SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 4px;
    min-height: 8px;
    max-height: 8px;
}}
QProgressBar#expProgress::chunk {{
    background: {ACCENT};
    border-radius: 3px;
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
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(ELEVATED))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(TEXT))
    palette.setColor(QtGui.QPalette.BrightText, QtGui.QColor(WHITE))
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(ACCENT))
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor(WHITE))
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
