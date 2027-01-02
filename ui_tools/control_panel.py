"""T6.1/T6.2 右侧配置区：五业务 Tab + 物理标定 Tab。

职责边界（与《UI架构》一致）：

- 只读状态：通过 ``snapshot_provider`` 拿 10~15Hz 的 ``UIStateSnapshot``，
  通过 ``penalty_provider`` 拿失败边惩罚表的只读副本；
- 写配置：只做小体积 JSON 的原子写（``ui_tools.config_io``），然后调用
  ``command_sink(kind, payload)`` 往 ``CommandInbox`` 投递一条指令；
- **绝不** import runtime/engine，也绝不调用 Navigator / StateEstimator / InputService。

「即时生效」分两类：
- 打怪/技能、安全阈值、事件、航点、禁用边：保存后立即 post reload 指令热生效；
- YOLO 模型、采集卡、状态栏 ROI、告警模板、硬件串口：保存后下次启动生效，
  面板上明确标注，避免误以为已经切换。
"""

from __future__ import annotations

import html
import math
import re
import time

from pathlib import Path
from typing import Any, Callable

from PySide6 import QtCore, QtGui, QtWidgets

from brain.buff import DEFAULT_PROFILE_PATH as DEFAULT_BUFF_PROFILE_PATH
from input.keymap import normalize_keys
from logbus import ERROR, WARN, get_bus
from planner.skill_catalog import (
    DEFAULT_BUFF_RENEW_LEAD_SEC,
    DEFAULT_CATALOG_PATH,
    SKILL_COLUMNS,
    SKILL_MODE_AOE,
    SKILL_MODE_COEXIST,
    SKILL_MODE_SINGLE,
    Catalog,
    build_buff_entries,
    build_combat_entries,
    job_has_teleport_skill,
    job_name,
)
from ui_tools.config_io import (
    CONFIG_DIR,
    DEFAULT_PHYSICS_PROFILE_PATH,
    edge_key_from_list,
    edge_key_to_list,
    load_character_profile,
    load_edge_blacklist,
    load_guard_profile_ui,
    load_hardware_profile,
    load_map_waypoints,
    read_json,
    save_character_profile,
    save_edge_blacklist,
    save_guard_profile,
    save_hardware_profile,
    save_map_waypoints,
    save_physics_profile,
    write_json_atomic,
)
from ui_tools.labels import (
    RESULT_LABELS,
    SNAPSHOT_STALE_SEC,
    action_label,
    active_clear_phase_label,
    buff_phase_label,
    calib_phase_label,
    guard_state_label,
    guard_strategy_label,
    guard_strategy_value,
    guard_timeout_action_label,
    guard_timeout_action_value,
    link_status_parts,
    owner_label,
    skill_mode_label,
    skill_mode_value,
    snapshot_stale_text,
)
from ui_tools.theme import (
    ACCENT,
    DANGER,
    HEADER_HEIGHT,
    LINK_LEVEL_COLORS,
    OWNER_COLORS,
    SPACE_MD,
    SPACE_SM,
    SPACE_XS,
    WARNING,
    apply_theme,
    color as theme_color,
    soft_rgba,
)
from ui_tools.widgets import Card, CompactForm, badge_style

_OWNER_COLORS = OWNER_COLORS
_TEXT = theme_color("text")
_MUTED = theme_color("muted")
_OK = theme_color("success")
_WARN = theme_color("warning")
_ERROR = theme_color("danger")

_PAUSE_REASONS = {
    "startup": "启动后待命（未自动巡逻/打怪，点“恢复运行”开始）",
    "standby": "待命（允许外部接管，不会自动巡逻/打怪）",
    "emergency:state_not_ready": "感知长时间未就绪（检查游戏窗口 / 采集卡 / 小地图）",
    "emergency:perception_stall": "感知线程心跳超时（采集断流或主循环卡死）",
    "emergency:exception": "主循环异常（具体见 last_error 日志）",
    "emergency:f12": "手动急停（F12）",
    "emergency:ui": "手动急停（界面按钮）",
    "emergency:patrol_exhausted": "巡逻航点全部不可达",
    "patrol_exhausted": "巡逻航点全部不可达，已停手（允许外部/人工接管）",
    "map_changed": "地图已切换，已停手（允许外部/人工接管，点“恢复运行”继续）",
    "pause:ui": "手动暂停（界面按钮）",
    "ui": "手动暂停（界面按钮）",
    "state_not_ready": "感知长时间未就绪，已停手（允许外部/人工接管，检查游戏窗口/采集卡/小地图）",
}


def _reason_text(reason: str) -> str:
    reason = str(reason or "").strip()
    if not reason:
        return "原因未知（可能是人工暂停或看门狗触发）"
    if reason.startswith("emergency:exception"):
        detail = reason.split("|", 1)[1].strip() if "|" in reason else ""
        return f"主循环异常：{detail}" if detail else "主循环异常（具体见控制台 Traceback）"
    return _PAUSE_REASONS.get(reason, reason)


def _as_float(text: Any, default: float = 0.0) -> float:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return float(default)


def _as_int(text: Any, default: int = 0) -> int:
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError):
        return int(default)


def _as_bool(text: Any) -> bool:
    return str(text).strip().lower() in ("1", "true", "yes", "on", "是")


def _rect_text(value: Any) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return ",".join(str(round(float(item), 4)) for item in value)
    return ""


def _rect_value(text: str) -> list[float] | None:
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if len(parts) != 4:
        return None
    try:
        return [float(part) for part in parts]
    except ValueError:
        return None


class ControlPanel(QtWidgets.QWidget):
    """右侧配置栏：业务五 Tab（打怪/地图/安全/守卫/系统）+ 子页签 + 保存/热重载。"""

    def __init__(
        self,
        *,
        snapshot_provider: Callable[[], Any] | None = None,
        command_sink: Callable[[str, dict], Any] | None = None,
        penalty_provider: Callable[[], dict] | None = None,
        topology_provider: Callable[[int | None], Any] | None = None,
        on_render_toggle: Callable[[bool], None] | None = None,
        config_dir: Path | str | None = None,
        frame_provider: Callable[[], Any] | None = None,
        log_bus: Any | None = None,
        skill_catalog_path: Path | str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        apply_theme()
        self._snapshot_provider = snapshot_provider
        self._sink = command_sink
        self._penalty_provider = penalty_provider
        self._topology_provider = topology_provider
        self._on_render_toggle = on_render_toggle
        self._frame_provider = frame_provider
        # 日志页：只读统一日志总线的增量，不碰引擎；测试可注入独立总线。
        self._log_bus = log_bus if log_bus is not None else get_bus()
        self._log_seq = 0
        self._log_last_key: tuple[int, str, str] | None = None
        self._config_dir = Path(config_dir) if config_dir is not None else CONFIG_DIR
        self._vision_path = self._config_dir / "vision_profile.json"
        self._capture_path = self._config_dir / "capture_profile.json"
        self._combat_path = self._config_dir / "combat_profile.json"
        self._safety_path = self._config_dir / "safety_profile.json"
        self._event_path = self._config_dir / "event_profile.json"
        self._waypoint_path = self._config_dir / "waypoints.json"
        self._blacklist_path = self._config_dir / "edge_blacklist.json"
        self._hardware_path = self._config_dir / "hardware_profile.json"
        self._physics_path = self._config_dir / "physics_profile.json"
        self._buff_path = self._config_dir / "buff_profile.json"
        self._character_path = self._config_dir / "character_profile.json"
        self._guard_path = self._config_dir / "guard_profile.json"
        self._skill_catalog_path = (
            Path(skill_catalog_path) if skill_catalog_path is not None else DEFAULT_CATALOG_PATH
        )
        self._catalog: Catalog | None = None
        self._catalog_error = ""
        self._character_profile: dict[str, Any] = load_character_profile(self._character_path)
        self._job_loading = False
        self._filling_tables = False
        self._skill_meta: list[dict[str, Any]] = []
        self._skill_default_ranges: list[tuple[float, float, float, float] | None] = []
        self._buff_meta: list[dict[str, Any]] = []
        self._map_id: int | None = None
        self._waypoints: list[dict[str, Any]] = []
        self._blacklist: set[tuple] = set()
        self._calibration_info: dict = {}
        self._last_calib_result = None
        self._last_penalty_at = 0.0
        self._last_owner = ""
        self._last_link_text = ""
        # 保存栏脏状态：{saveBar: 提示 QLabel}，修改字段后高亮、保存成功后清除。
        self._dirty_labels: dict[object, QtWidgets.QLabel] = {}
        self._button_save_bars: dict[object, QtWidgets.QFrame] = {}
        self._dirty_suppressed = False
        self._key_test_buttons: list[QtWidgets.QPushButton] = []
        self._perception_fields: dict[str, QtWidgets.QWidget] = {}
        self._capture_fields: dict[str, QtWidgets.QWidget] = {}
        self._combat_fields: dict[str, QtWidgets.QWidget] = {}
        self._skill_table: QtWidgets.QTableWidget
        self._safety_fields: dict[str, QtWidgets.QWidget] = {}
        self._alert_fields: dict[str, QtWidgets.QWidget] = {}
        self._hardware_fields: dict[str, QtWidgets.QWidget] = {}
        self._guard_fields: dict[str, QtWidgets.QWidget] = {}
        self._guard_detail_fields: dict[str, QtWidgets.QWidget] = {}
        self._guard_diag_labels: dict[str, QtWidgets.QLabel] = {}
        self._guard_rule_meta: list[dict[str, Any]] = []
        self._guard_detail_row = -1
        self._guard_profile_comment = ""
        self._guard_rope_hold_sec = 0.5
        self._guard_active_clear_timing = {
            "press_sec": 0.08,
            "gap_sec": 0.25,
            "cooldown_sec": 15.0,
        }
        self._guard_rope_evade_config: dict[str, Any] = {}
        self._guard_active_clear_config: dict[str, Any] = {}
        self._guard_active_clear_workflow: dict[str, Any] = {}
        self._guard_rope_ids: list[int] = []
        self._guard_clear_step_index = -1
        self._guard_clear_step_pages: dict[str, int] = {}
        self._guard_clear_loading = False
        self._guard_clear_editor_error = ""
        self._waypoint_table: QtWidgets.QTableWidget
        self._penalty_table: QtWidgets.QTableWidget
        self._blacklist_list: QtWidgets.QListWidget
        self._map_label = QtWidgets.QLabel("当前地图：—")
        self._map_label.setStyleSheet(f"color:{_MUTED}; font-size:11px;")

        self.setMinimumWidth(430)
        self._root_layout = QtWidgets.QVBoxLayout(self)
        self._root_layout.setContentsMargins(0, 0, 0, 0)
        self._root_layout.setSpacing(0)

        # 全局顶栏（HUD 会把它移到窗口最上方复用，消除重复状态区）：
        # 掌权徽章 + 连接摘要 + 恢复/待命/暂停/急停（指令仍只经 command_sink）。
        self._header_bar = QtWidgets.QFrame()
        self._header_bar.setObjectName("headerBar")
        self._header_bar.setMinimumHeight(HEADER_HEIGHT)
        self._header_layout = QtWidgets.QHBoxLayout(self._header_bar)
        self._header_layout.setContentsMargins(SPACE_MD, 6, SPACE_MD, 6)
        self._header_layout.setSpacing(5)
        self._owner_label = QtWidgets.QLabel("掌权=—")
        self._owner_label.setStyleSheet(badge_style(_MUTED))
        self._owner_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed
        )
        self._header_layout.addWidget(self._owner_label)
        # T7.1 连接状态：左边“连接：”标签，右边共享内存/外部接管两行并列显示。
        # 只读快照，不碰引擎。
        self._link_caption = QtWidgets.QLabel("连接：")
        self._link_caption.setObjectName("linkBadge")
        self._link_caption.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self._link_block = QtWidgets.QWidget()
        link_layout = QtWidgets.QHBoxLayout(self._link_block)
        link_layout.setContentsMargins(0, 0, 0, 0)
        link_layout.setSpacing(2)
        link_layout.addWidget(self._link_caption)
        # 顶栏空间有限：双行徽章点已足够表意，「连接：」仅保留控件与文本供兼容读取。
        self._link_caption.setVisible(False)
        self._link_label = QtWidgets.QLabel("—")
        self._link_label.setObjectName("linkBadge")
        self._link_label.setTextFormat(QtCore.Qt.RichText)
        self._link_label.setWordWrap(False)
        self._link_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self._link_label.setToolTip("共享内存出帧状态 / 外部接管端口连接状态")
        self._link_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred
        )
        link_layout.addWidget(self._link_label)
        # 两行连接块固定按内容宽度展示，避免顶栏空间紧张时被运行状态胶囊挤扁。
        self._link_block.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed
        )
        self._header_layout.addWidget(self._link_block, 1)
        # 1px 竖线分隔连接徽章与操作按钮区，避免信息与动作混成一片。
        self._header_divider = QtWidgets.QFrame()
        self._header_divider.setObjectName("headerDivider")
        self._header_divider.setFixedWidth(1)
        self._header_divider.setFixedHeight(26)
        self._header_divider.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed
        )
        self._resume_button = QtWidgets.QPushButton("恢复运行")
        self._resume_button.setObjectName("primary")
        self._standby_button = QtWidgets.QPushButton("待命")
        self._standby_button.setObjectName("quiet")
        self._pause_button = QtWidgets.QPushButton("暂停")
        self._pause_button.setObjectName("quiet")
        self._emergency_button = QtWidgets.QPushButton("急停")
        self._emergency_button.setObjectName("danger")
        self._resume_button.setToolTip("解除暂停/急停并重新开始巡逻")
        self._standby_button.setToolTip("不打怪/不巡逻，但允许 Gpctrk2 等外部接管鼠标")
        self._pause_button.setToolTip("全松键并停止移动，感知与统计继续运行")
        self._emergency_button.setToolTip("最高优先级：全松键、清路线、暂停引擎")
        for button in (
            self._resume_button,
            self._standby_button,
            self._pause_button,
            self._emergency_button,
        ):
            button.setFocusPolicy(QtCore.Qt.NoFocus)
        self._resume_button.clicked.connect(self._post_resume)
        self._standby_button.clicked.connect(self._post_standby)
        self._pause_button.clicked.connect(self._post_pause)
        self._emergency_button.clicked.connect(self._post_emergency)
        self._header_layout.addWidget(
            self._header_divider, 0, QtCore.Qt.AlignVCenter
        )
        for button in (
            self._resume_button,
            self._standby_button,
            self._pause_button,
            self._emergency_button,
        ):
            self._header_layout.addWidget(button)
        self._resume_button.setEnabled(False)
        self._standby_button.setEnabled(False)
        self._resume_requested_at: float | None = None

        # 顶栏正下方横幅区：暂停原因 + 快照停滞告警，平时隐藏不占高度。
        self._banner = QtWidgets.QWidget()
        self._banner.setObjectName("row")
        self._banner.setVisible(False)
        banner_layout = QtWidgets.QVBoxLayout(self._banner)
        banner_layout.setContentsMargins(SPACE_MD, 2, SPACE_MD, 4)
        banner_layout.setSpacing(4)
        self._pause_reason_label = QtWidgets.QLabel("")
        self._pause_reason_label.setObjectName("pauseReason")
        self._pause_reason_label.setWordWrap(True)
        # 宽度提示不可撑大右侧面板，否则长原因会把文字挤到窗口外。
        self._pause_reason_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self._pause_reason_level = "neutral"
        self._pause_reason_label.hide()
        banner_layout.addWidget(self._pause_reason_label)
        # 采集/感知线程停滞的红色告警：快照超过阈值没更新时必须显式可见。
        self._stale_label = QtWidgets.QLabel("")
        self._stale_label.setObjectName("staleBanner")
        self._stale_label.setWordWrap(True)
        self._stale_label.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self._stale_label.hide()
        banner_layout.addWidget(self._stale_label)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("panelTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setElideMode(QtCore.Qt.ElideNone)
        self.tabs.tabBar().setExpanding(True)
        self.tabs.addTab(self._build_combat_tab(), "打怪")
        self.tabs.addTab(self._build_map_tab(), "地图")
        self.tabs.addTab(self._build_safety_tab(), "安全")
        self._guard_tab = self._build_guard_tab()
        self.tabs.addTab(self._guard_tab, "守卫")
        self.tabs.addTab(self._build_system_tab(), "系统")

        self._root_layout.addWidget(self._header_bar)
        self._root_layout.addWidget(self._banner)
        self._root_layout.addWidget(self.tabs, 1)
        self.status = QtWidgets.QLabel("就绪：配置改动按“生效方式”提示")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(self._status_qss(_MUTED))
        self._root_layout.addWidget(self.status)

        self._load_all()
        self._apply_spin_suffixes()

    # ---- 供 HUD 复用顶栏 / 横幅 / 底栏（独立使用时保留在面板内） ---------

    def take_header_bar(self) -> QtWidgets.QWidget:
        """把顶栏从面板布局中取出，交给 HudWindow 合并为全局顶栏。"""
        self._root_layout.removeWidget(self._header_bar)
        return self._header_bar

    def take_banner(self) -> QtWidgets.QWidget:
        """取出暂停原因 / 停滞告警横幅（HUD 放在全局顶栏正下方）。"""
        self._root_layout.removeWidget(self._banner)
        return self._banner

    def take_status_label(self) -> QtWidgets.QLabel:
        """取出底部状态条标签（HUD 合并为全局底部 toast/status 栏）。"""
        self._root_layout.removeWidget(self.status)
        return self.status

    # ---- 指令与状态上报 -------------------------------------------------

    def _command(self, kind: str, payload: dict | None = None) -> None:
        if self._sink is None:
            return
        try:
            self._sink(kind, dict(payload or {}))
        except Exception as exc:  # UI 线程绝不因指令通道异常崩溃
            self._status(f"指令投递失败: {type(exc).__name__}: {exc}", _ERROR)

    @staticmethod
    def _status_qss(color: str) -> str:
        """底部状态条：纤细 toast 文案，按级别着色（底板由底栏统一提供）。"""
        return f"color:{color}; font-size:11px; padding:2px 0px; background:transparent;"

    def _status(self, text: str, color: str = _OK) -> None:
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setStyleSheet(self._status_qss(color))

    @staticmethod
    def _pause_level(
        pause_reason: str,
        last_error: str,
        *,
        standby_mode: bool,
        soft_mode: bool,
    ) -> str:
        """按暂停原因分级：neutral 蓝灰 / warning 琥珀 / danger 异常急停红。"""
        reason_key = str(pause_reason or "").strip().lower()
        error_key = str(last_error or "").strip().lower()
        if (
            error_key.startswith("emergency:")
            or reason_key.startswith("emergency:")
            or "exception" in error_key
        ):
            return "danger"
        if reason_key in ("startup", "standby") or standby_mode:
            return "neutral"
        if soft_mode or reason_key in (
            "pause:ui",
            "ui",
            "state_not_ready",
            "patrol_exhausted",
            "map_changed",
        ):
            return "warning"
        return "warning"

    def _apply_pause_reason_style(self, level: str) -> None:
        """暂停原因横幅：淡底色 + 左侧细竖条，按语义级别着色（token 全部来自 theme）。"""
        tones = {"neutral": ACCENT, "warning": WARNING, "danger": DANGER}
        key = level if level in tones else "neutral"
        tone = tones[key]
        self._pause_reason_level = key
        self._pause_reason_label.setProperty("pauseLevel", key)
        self._pause_reason_label.setStyleSheet(
            f"color:{tone}; background:{soft_rgba(tone, 0.12)};"
            f" border-left: 3px solid {tone}; border-radius: 4px;"
            f" padding: 4px 10px; font-size: 11px; font-weight: 600;"
        )

    @staticmethod
    def _link_html(shm: Any, override: Any) -> str:
        """连接摘要：共享内存与外部接管端口各占一行，用紧凑徽章点着色。"""
        colors = LINK_LEVEL_COLORS
        lines = []
        for text, level in link_status_parts(shm, override):
            tone = colors.get(level, _MUTED)
            lines.append(
                f'<span style="color:{tone}">●</span>'
                f'<span style="color:{tone}"> {html.escape(str(text))}</span>'
            )
        return "<br>".join(lines)

    @staticmethod
    def _link_tooltip(shm: Any, override: Any) -> str:
        shm_info = dict(shm or {})
        override_info = dict(override or {})
        shm_text = (
            f"共享内存：{'启用' if shm_info.get('enabled') else '未启用'}"
            f"  段名={shm_info.get('name', '—')}"
            f"  pid={shm_info.get('pid', 0)}"
            f"  槽={shm_info.get('slot_size', 0)}B"
            f"  seq={shm_info.get('seq', 0)}"
            f"  发布={shm_info.get('publishes', 0)}"
            f"  丢弃={shm_info.get('skipped', 0)}"
            f"  目标帧率={float(shm_info.get('target_fps') or 0.0):g}fps"
            f"  错误={shm_info.get('last_error') or '无'}"
            "\n  读取端：共享内存为单向写入协议，无法探测外部软件是否已对接"
        )
        override_text = (
            f"外部接管：{'启用' if override_info.get('enabled') else '未启用'}"
            f"  监听={'是' if override_info.get('listening') else '否'}"
            f"  端口={override_info.get('port', 0)}"
            f"  已连接={'是' if override_info.get('owner_connected') else '否'}"
            f"  租约={float(override_info.get('lease_ms') or 0.0):.0f}ms"
            f"  命令={override_info.get('commands', 0)}"
            f"  拒绝={override_info.get('rejected', 0)}"
        )
        return f"{shm_text}\n{override_text}"

    def _post_pause(self) -> None:
        self._resume_requested_at = None
        self._command("pause", {"reason": "ui"})
        self._status("已请求暂停（全松键）", _WARN)

    def _post_standby(self) -> None:
        self._resume_requested_at = None
        self._command("standby", {"reason": "ui"})
        self._status("已请求进入待命（不打怪，允许外部接管）", _WARN)

    def _post_resume(self) -> None:
        self._resume_requested_at = time.perf_counter()
        self._command("resume")
        self._status("已请求恢复运行，等待引擎确认…", _WARN)

    def _post_emergency(self) -> None:
        self._resume_requested_at = None
        self._command("emergency", {"reason": "ui"})
        self._status("已请求急停（全松键 + 清路线）", _ERROR)

    # ---- 构建控件助手 ---------------------------------------------------

    @staticmethod
    def _line(value: Any = "") -> QtWidgets.QLineEdit:
        return QtWidgets.QLineEdit("" if value is None else str(value))

    @staticmethod
    def _spin(value: float, low: float, high: float, step: float = 1.0, decimals: int = 2):
        widget = QtWidgets.QDoubleSpinBox()
        widget.setRange(low, high)
        widget.setDecimals(decimals)
        widget.setSingleStep(step)
        widget.setValue(float(value))
        return widget

    @staticmethod
    def _int_spin(value: int, low: int, high: int, step: int = 1):
        widget = QtWidgets.QSpinBox()
        widget.setRange(low, high)
        widget.setSingleStep(step)
        widget.setValue(int(value))
        return widget

    @staticmethod
    def _check(text: str, checked: bool) -> QtWidgets.QCheckBox:
        widget = QtWidgets.QCheckBox(text)
        widget.setChecked(bool(checked))
        return widget

    @staticmethod
    def _form() -> CompactForm:
        """双列紧凑表单：短数值控件两两并排，显著减少纵向滚动。"""
        return CompactForm()

    @staticmethod
    def _hint(text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setObjectName("cardHint")
        label.setWordWrap(True)
        label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        return label

    def _save_button(self, slot, text: str = "保存", kind: str = "") -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        if kind:
            button.setObjectName(kind)
        button.clicked.connect(slot)
        return button

    @staticmethod
    def _tab_page(title: str = "", layout: QtWidgets.QLayout | None = None) -> QtWidgets.QWidget:
        """页容器：去掉冗长大标题（生效方式改为卡片标题旁的统一徽章）。"""
        page = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(SPACE_MD, SPACE_MD, SPACE_MD, SPACE_MD)
        outer.setSpacing(SPACE_MD)
        if layout is not None:
            outer.addLayout(layout)
        return page

    @staticmethod
    def _card(
        title: str,
        hint: str = "",
        *,
        effect: str | None = None,
        collapsible: bool = False,
        expanded: bool = True,
    ) -> tuple[Card, QtWidgets.QVBoxLayout]:
        """卡片容器：返回 (卡片, 内容布局)；标题旁带即时/重启生效徽章，可折叠。"""
        card = Card(
            title, hint, effect=effect, collapsible=collapsible, expanded=expanded
        )
        return card, card.body

    @staticmethod
    def _footer(*buttons: QtWidgets.QWidget) -> QtWidgets.QHBoxLayout:
        """卡片底部按钮行：右对齐，主操作放最右。"""
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(SPACE_SM)
        row.addStretch(1)
        for button in buttons:
            row.addWidget(button)
        return row

    def _save_bar(self, *buttons: QtWidgets.QWidget, primary: QtWidgets.QWidget | None = None) -> QtWidgets.QFrame:
        """吸底保存操作条：未保存提示 + 次级按钮 + 主按钮（最右）。"""
        bar = QtWidgets.QFrame()
        bar.setObjectName("saveBar")
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(SPACE_MD, SPACE_SM, SPACE_MD, SPACE_SM)
        row.setSpacing(SPACE_SM)
        row.addStretch(1)
        dirty = QtWidgets.QLabel("● 未保存更改")
        dirty.setObjectName("dirtyHint")
        dirty.setToolTip("当前页有字段已修改但尚未保存")
        dirty.setVisible(False)
        row.addWidget(dirty)
        self._dirty_labels[bar] = dirty
        for button in buttons:
            row.addWidget(button)
            self._button_save_bars[button] = bar
        if primary is not None:
            row.addWidget(primary)
            self._button_save_bars[primary] = bar
        return bar

    @staticmethod
    def _scroll(page: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(page)
        return scroll

    def _scroll_with_save(
        self, page: QtWidgets.QWidget, save_bar: QtWidgets.QWidget
    ) -> QtWidgets.QWidget:
        """可滚动内容 + 吸底保存条，构成一个配置页。"""
        container = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self._scroll(page), 1)
        box.addWidget(save_bar)
        self._bind_dirty_tracking(page, save_bar)
        return container

    # ---- 保存栏脏状态 & SpinBox 单位后缀 -------------------------------

    def _bind_dirty_tracking(self, page: QtWidgets.QWidget, save_bar: QtWidgets.QFrame) -> None:
        """把页面内所有可编辑字段接到对应保存条的「未保存更改」提示。"""
        if save_bar not in self._dirty_labels:
            return

        def mark(*_args) -> None:
            self._mark_dirty(save_bar)

        for widget in page.findChildren(QtWidgets.QWidget):
            if isinstance(widget, QtWidgets.QLineEdit):
                widget.textEdited.connect(mark)
            elif isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                def spin_mark(*_args, _w=widget) -> None:
                    if self._dirty_suppressed or self._filling_tables:
                        return
                    if not (_w.hasFocus() or _w.underMouse()):
                        return
                    mark()

                widget.valueChanged.connect(spin_mark)
                widget.editingFinished.connect(spin_mark)
            elif isinstance(widget, QtWidgets.QComboBox):
                widget.activated.connect(mark)
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.clicked.connect(mark)
            elif isinstance(widget, QtWidgets.QTableWidget):
                widget.itemChanged.connect(mark)

    def _mark_dirty(self, save_bar: QtWidgets.QFrame | None) -> None:
        if save_bar is None or self._dirty_suppressed or self._filling_tables:
            return
        label = self._dirty_labels.get(save_bar)
        if label is not None and label.isHidden():
            label.setVisible(True)

    def _clear_dirty(self, save_bar: QtWidgets.QFrame | None) -> None:
        if save_bar is None:
            return
        label = self._dirty_labels.get(save_bar)
        if label is not None and not label.isHidden():
            label.setVisible(False)

    def _mark_saved_from_sender(self) -> None:
        """保存成功后清除本次点击按钮所属保存条的脏提示。"""
        bar = self._button_save_bars.get(self.sender())
        if bar is not None:
            self._clear_dirty(bar)

    def _is_dirty(self, save_bar: QtWidgets.QFrame) -> bool:
        label = self._dirty_labels.get(save_bar)
        return bool(label is not None and not label.isHidden())

    @staticmethod
    def _spin_caption(widget: QtWidgets.QWidget) -> str:
        caption = str(widget.property("fieldCaption") or "").strip()
        if caption:
            return caption
        parent = widget.parentWidget()
        if parent is None:
            return ""
        labels = [lab for lab in parent.findChildren(QtWidgets.QLabel) if lab.text().strip()]
        for label in labels:
            if label.objectName() == "fieldLabel":
                return label.text().strip()
        return labels[0].text().strip() if len(labels) == 1 else ""

    _SPIN_UNIT_SUFFIX = (
        ("px/s", " px/s"),
        ("px", " px"),
        ("ms", " ms"),
        ("毫秒", " ms"),
        ("秒", " s"),
        ("%", " %"),
        ("百分比", " %"),
        ("Hz", " Hz"),
        ("帧数", " 帧"),
        ("确认帧", " 帧"),
        ("稳定帧", " 帧"),
        ("帧", " 帧"),
        ("目标数", " 只"),
    )

    @classmethod
    def _suffix_for_caption(cls, caption: str) -> str:
        text = str(caption or "")
        if not text:
            return ""
        if text.strip() in ("目标 X", "目标 Y"):
            return " px"
        for token, suffix in cls._SPIN_UNIT_SUFFIX:
            if token in text:
                return suffix
        return ""

    @staticmethod
    def _strip_caption_unit(caption: str) -> str:
        text = str(caption or "")
        return re.sub(r"[（(]\s*(?:px/s|px|ms|s|秒|%|Hz)\s*[）)]\s*$", "", text).strip()

    def _apply_spin_suffixes(self) -> None:
        """统一数值 SpinBox 单位后缀（px / s / ms / % 等），并去掉标签尾部重复单位。"""
        suffix_map = {
            "秒": " s",
            "s": " s",
            "毫秒": " ms",
            "ms": " ms",
            "像素": " px",
            "px": " px",
            "空格": " ",
        }
        caption_special = {
            "采集宽度": " px",
            "采集高度": " px",
            "输入尺寸（imgsz）": " px",
            "采集帧率": " fps",
            "丢弃数量": " 个",
            "点击次数": " 次",
            "最大检测数": " 个",
        }
        for widget in self.findChildren(QtWidgets.QWidget):
            if not isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                continue
            caption = self._spin_caption(widget)
            existing = str(widget.suffix() or "").strip()
            desired = ""
            if existing:
                desired = suffix_map.get(existing, existing if existing.startswith(" ") else f" {existing}")
            else:
                desired = self._suffix_for_caption(caption)
            if caption in caption_special:
                desired = caption_special[caption]
            if desired:
                if desired != widget.suffix():
                    widget.setSuffix(desired)
            cleaned = self._strip_caption_unit(caption)
            if cleaned and cleaned != caption:
                widget.setProperty("fieldCaption", cleaned)
                parent = widget.parentWidget()
                if parent is not None:
                    for label in parent.findChildren(QtWidgets.QLabel):
                        if label.text().strip() == caption:
                            label.setText(cleaned)

    def _build_system_tab(self) -> QtWidgets.QWidget:
        """系统：低频配置收容到内嵌子 Tab（感知与采集 / 硬件与双机 / 物理与 CV 标定 / 运行日志）。"""
        self._system_tabs = QtWidgets.QTabWidget()
        self._system_tabs.setObjectName("subTabs")
        self._system_tabs.setDocumentMode(True)
        self._system_tabs.tabBar().setDrawBase(False)
        self._system_tabs.setUsesScrollButtons(False)
        self._system_tabs.setElideMode(QtCore.Qt.ElideNone)
        self._system_tabs.tabBar().setExpanding(True)
        self._system_tabs.addTab(self._build_perception_tab(), "感知与采集")
        self._system_tabs.addTab(self._build_hardware_tab(), "硬件与双机")
        self._system_tabs.addTab(self._build_calibration_tab(), "物理与 CV 标定")
        self._system_tabs.addTab(self._build_log_tab(), "运行日志")
        return self._system_tabs

    def _confirm(self, text: str, slot) -> None:
        """危险操作二次确认；取消时不触发任何指令。"""
        answer = QtWidgets.QMessageBox.question(
            self,
            "确认操作",
            text,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if answer == QtWidgets.QMessageBox.Yes:
            slot()

    @staticmethod
    def _polish_table(table: QtWidgets.QTableWidget) -> None:
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(30)

    @staticmethod
    def _fit_table_columns(table: QtWidgets.QTableWidget) -> None:
        table.resizeColumnsToContents()
        header = table.horizontalHeader()
        for column in range(table.columnCount()):
            if table.isColumnHidden(column):
                continue
            if header.sectionResizeMode(column) == QtWidgets.QHeaderView.Stretch:
                continue
            width = max(table.sizeHintForColumn(column), header.sectionSizeHint(column)) + 12
            table.setColumnWidth(column, max(26, width))

    # ---- Tab 1：感知与模型 ----------------------------------------------

    def _build_perception_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        model_card, model_body = self._card(
            "模型推理", "模型路径 / 执行器不能热插拔；保存后需重启程序才会切换。", effect="restart"
        )
        model_form = self._form()
        self._perception_fields = {
            "model_path": self._line(),
            "providers": self._line(),
            "imgsz": self._int_spin(800, 320, 1920, 32),
            "conf_threshold": self._spin(0.35, 0.01, 0.99, 0.01, 3),
            "nms_iou": self._spin(0.45, 0.01, 0.99, 0.01, 3),
            "max_det": self._int_spin(100, 1, 300),
            "hud_exclusion_rect": self._line(),
            "exclude_minimap": self._check("小地图区域从怪物推理中排除", True),
        }
        model_form.addRow(
            "模型路径（best.onnx / 模型目录 / best.pt）",
            self._perception_fields["model_path"],
            full=True,
        )
        model_form.addRow("推理执行器（逗号分隔）", self._perception_fields["providers"], full=True)
        model_form.addRow("输入尺寸（imgsz）", self._perception_fields["imgsz"])
        model_form.addRow("置信度阈值", self._perception_fields["conf_threshold"])
        model_form.addRow("重叠抑制 IoU", self._perception_fields["nms_iou"])
        model_form.addRow("最大检测数", self._perception_fields["max_det"])
        model_form.addRow(
            "HUD 排除区（x,y,w,h）", self._perception_fields["hud_exclusion_rect"], full=True
        )
        model_form.addRow(self._perception_fields["exclude_minimap"])
        model_body.addLayout(model_form)

        capture_card, capture_body = self._card(
            "采集卡", "采集设备句柄与分辨率下次启动生效。", effect="restart"
        )
        capture_form = self._form()
        self._capture_fields = {
            "device_index": self._int_spin(0, 0, 16),
            "backend": self._line("dshow"),
            "width": self._int_spin(1920, 320, 7680, 16),
            "height": self._int_spin(1080, 240, 4320, 16),
            "fps": self._int_spin(60, 1, 240),
            "roi": self._line(),
        }
        capture_form.addRow("设备序号", self._capture_fields["device_index"])
        capture_form.addRow("采集后端（dshow/msmf）", self._capture_fields["backend"])
        capture_form.addRow("采集宽度", self._capture_fields["width"])
        capture_form.addRow("采集高度", self._capture_fields["height"])
        capture_form.addRow("采集帧率", self._capture_fields["fps"])
        capture_form.addRow("采集区域 x,y,w,h", self._capture_fields["roi"], full=True)
        capture_body.addLayout(capture_form)

        preview_card, preview_body = self._card("预览与省流", effect="instant")
        self._render_check = self._check("挂机时关闭画面渲染（省流，仅影响预览）", False)
        self._render_check.toggled.connect(self._on_render_toggled)
        preview_body.addWidget(self._render_check)

        page.layout().addWidget(model_card)
        page.layout().addWidget(capture_card)
        page.layout().addWidget(preview_card)
        page.layout().addStretch(1)
        save_bar = self._save_bar(
            primary=self._save_button(self._save_perception, "保存感知/采集配置", "primary")
        )
        return self._scroll_with_save(page, save_bar)

    def _save_perception(self) -> None:
        try:
            vision = read_json(self._vision_path, {}) or {}
            vision.update(
                model_path=str(self._perception_fields["model_path"].text()).strip(),
                providers=[
                    item.strip()
                    for item in str(self._perception_fields["providers"].text()).split(",")
                    if item.strip()
                ],
                imgsz=int(self._perception_fields["imgsz"].value()),
                conf_threshold=float(self._perception_fields["conf_threshold"].value()),
                nms_iou=float(self._perception_fields["nms_iou"].value()),
                max_det=int(self._perception_fields["max_det"].value()),
                exclude_minimap=bool(self._perception_fields["exclude_minimap"].isChecked()),
            )
            rect = _rect_value(str(self._perception_fields["hud_exclusion_rect"].text()))
            if rect is not None:
                vision["hud_exclusion_rect"] = rect
            write_json_atomic(self._vision_path, vision)

            capture = read_json(self._capture_path, {}) or {}
            capture.update(
                device_index=int(self._capture_fields["device_index"].value()),
                backend=str(self._capture_fields["backend"].text()).strip() or "dshow",
                width=int(self._capture_fields["width"].value()),
                height=int(self._capture_fields["height"].value()),
                fps=int(self._capture_fields["fps"].value()),
            )
            roi = _rect_value(str(self._capture_fields["roi"].text()))
            if roi is not None:
                capture["roi"] = [int(round(value)) for value in roi]
            write_json_atomic(self._capture_path, capture)
        except Exception as exc:
            self._status(f"保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._mark_saved_from_sender()
        self._status("已保存感知/采集配置（模型与采集卡：下次启动生效）", _WARN)

    def _on_render_toggled(self, checked: bool) -> None:
        if self._on_render_toggle is not None:
            self._on_render_toggle(bool(checked))

    # ---- Tab 2：打怪与技能 ----------------------------------------------

    def _build_combat_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        job_card, job_body = self._card(
            "角色与职业", "选择职业后载入对应技能与 Buff；勾选常用开关与技能后填写按键。", effect="instant"
        )
        job_row = QtWidgets.QHBoxLayout()
        job_row.setSpacing(SPACE_SM)
        job_row.addWidget(QtWidgets.QLabel("职业"))
        self._job_combo = QtWidgets.QComboBox()
        self._job_combo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self._job_combo.currentIndexChanged.connect(self._on_job_changed)
        job_row.addWidget(self._job_combo, 1)
        job_body.addLayout(job_row)

        option_row = QtWidgets.QHBoxLayout()
        option_row.setSpacing(SPACE_SM)
        self._include_prev_check = self._check("含前置职业", True)
        self._include_prev_check.toggled.connect(self._on_job_option_changed)
        option_row.addWidget(self._include_prev_check)
        option_row.addWidget(QtWidgets.QLabel("续杯提前"))
        self._buff_lead_spin = self._spin(DEFAULT_BUFF_RENEW_LEAD_SEC, 0.0, 120.0, 0.5, 1)
        self._buff_lead_spin.setSuffix("秒")
        self._buff_lead_spin.setFixedWidth(78)
        option_row.addWidget(self._buff_lead_spin)
        self._load_job_button = self._save_button(self._on_load_job_clicked, "重新载入", "secondary")
        option_row.addWidget(self._load_job_button)
        option_row.addStretch(1)
        job_body.addLayout(option_row)
        # 法师系职业专属：瞬移开关 + 瞬移技能按键（勾选且填有效按键后保存即启用瞬移寻路/打怪）。
        self._teleport_row = QtWidgets.QWidget()
        self._teleport_row.setObjectName("row")
        teleport_layout = QtWidgets.QVBoxLayout(self._teleport_row)
        teleport_layout.setContentsMargins(0, 0, 0, 0)
        teleport_layout.setSpacing(4)
        teleport_top = QtWidgets.QHBoxLayout()
        teleport_top.setSpacing(SPACE_SM)
        self._teleport_enabled_check = self._check("启用法师瞬移寻路打怪", False)
        self._teleport_enabled_check.setToolTip(
            "仅法师系职业显示；勾选并填写有效的瞬移技能按键后保存即启用瞬移寻路与打怪"
        )
        self._teleport_enabled_check.toggled.connect(self._on_teleport_toggled)
        teleport_top.addWidget(self._teleport_enabled_check)
        teleport_top.addWidget(QtWidgets.QLabel("瞬移技能按键"))
        self._teleport_key_edit = self._line()
        self._teleport_key_edit.setPlaceholderText("如 e / q / r")
        self._teleport_key_edit.setFixedWidth(96)
        self._teleport_key_edit.setToolTip(
            "填写游戏内的瞬移技能键（单键，支持 shift→lshift 等别名）；"
            "留空且未勾选时仅关闭瞬移并保留原按键"
        )
        teleport_top.addWidget(self._teleport_key_edit)
        self._teleport_hint = QtWidgets.QLabel("勾选并填写按键后保存即生效")
        self._teleport_hint.setObjectName("summary")
        self._teleport_hint.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        teleport_top.addWidget(self._teleport_hint, 1)
        teleport_layout.addLayout(teleport_top)
        self._teleport_status_label = self._hint("瞬移运行态：等待快照…")
        self._teleport_status_label.setToolTip(
            "实时显示瞬移是否可用、冷却剩余与当前动作（来自只读运行快照）"
        )
        teleport_layout.addWidget(self._teleport_status_label)
        self._teleport_row.setVisible(False)
        job_body.addWidget(self._teleport_row)
        # 常用开关放首屏：安全锁 / 地图事件 / 打怪总开关。
        self._brain_fields = {
            "safety_enabled": self._check("安全锁", True),
            "event_enabled": self._check("地图事件", True),
            "combat_enabled": self._check("打怪", True),
        }
        switch_row = QtWidgets.QHBoxLayout()
        switch_row.setSpacing(SPACE_MD)
        for widget in self._brain_fields.values():
            switch_row.addWidget(widget)
        switch_row.addStretch(1)
        job_body.addLayout(switch_row)
        self._job_note = self._hint("正在读取技能目录…")
        self._job_note.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        job_body.addWidget(self._job_note)

        skill_card, skill_body = self._card(
            "技能列表",
            "主表只保留关键列；选中某行后在下方紧凑网格编辑四向射程 / 前摇 / 冷却 / 群攻目标数。",
            effect="instant",
        )
        self._skill_table = QtWidgets.QTableWidget(0, len(SKILL_COLUMNS))
        self._skill_table.setHorizontalHeaderLabels(
            ["启用", "技能名", "键", "模式", "前", "后", "上", "下", "前摇", "冷却", "优先", "群攻"]
        )
        header = self._skill_table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(24)
        # 逻辑上仍保留 12 列（采集/保存/测试沿用同一张表），低频编辑列只隐藏，
        # 统一在下方详情区编辑，窄栏里不再需要横向滚动条。
        for column in (4, 5, 6, 7, 8, 9, 11):
            self._skill_table.setColumnHidden(column, True)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self._skill_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._skill_table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self._skill_table.setMinimumHeight(160)
        self._polish_table(self._skill_table)
        self._skill_table.itemChanged.connect(self._on_skill_table_item_changed)
        self._skill_table.currentCellChanged.connect(self._on_skill_selection_changed)
        skill_body.addWidget(self._skill_table)

        detail = QtWidgets.QFrame()
        detail.setObjectName("subPanel")
        detail_layout = QtWidgets.QVBoxLayout(detail)
        detail_layout.setContentsMargins(SPACE_MD, SPACE_MD, SPACE_MD, SPACE_MD)
        detail_layout.setSpacing(6)
        detail_layout.addWidget(self._hint("选中技能详情（编辑四向射程 / 前摇 / 冷却 / 群攻最少目标）"))
        detail_form = self._form()
        self._skill_detail_fields: dict[int, QtWidgets.QWidget] = {
            4: self._spin(120.0, 0.0, 2000.0, 5.0, 1),
            5: self._spin(0.0, 0.0, 2000.0, 5.0, 1),
            6: self._spin(80.0, 0.0, 2000.0, 5.0, 1),
            7: self._spin(60.0, 0.0, 2000.0, 5.0, 1),
            8: self._spin(300.0, 0.0, 5000.0, 10.0, 0),
            9: self._spin(0.0, 0.0, 60000.0, 100.0, 0),
            11: self._int_spin(1, 1, 20),
        }
        detail_labels = {
            4: "前射程(px)",
            5: "后射程(px)",
            6: "上射程(px)",
            7: "下射程(px)",
            8: "前摇(ms)",
            9: "冷却(ms)",
            11: "群攻最少目标",
        }
        detail_tooltips = {
            4: "角色朝向前方的技能水平射程（px）；站在怪物左侧时决定能否命中",
            5: "角色身后方向的技能水平射程（px）；背对怪时仍可命中的范围",
            6: "技能判定框向上覆盖的高度（px）",
            7: "技能判定框向下覆盖的高度（px）",
            8: "出招后的硬直/前摇时长（ms），期间不会穿插其他按键",
            9: "技能冷却时长（ms）；普攻可设为 0，长冷却技能用于避免连按",
            11: "群攻技能最少的命中目标数；达到该数量才释放该技能",
        }
        detail_suffix = {4: " px", 5: " px", 6: " px", 7: " px", 8: " ms", 9: " ms", 11: " 个"}
        for column, widget in self._skill_detail_fields.items():
            if column in detail_suffix:
                widget.setSuffix(detail_suffix[column])
            widget.setToolTip(
                f"{detail_tooltips.get(column, '')}\n"
                f"同时对应技能表第 {column + 1} 列 · 范围 {widget.minimum():g}~{widget.maximum():g}"
            )
            if isinstance(widget, QtWidgets.QSpinBox):
                widget.valueChanged.connect(lambda value, c=column: self._write_skill_detail(c, value))
            else:
                widget.valueChanged.connect(lambda value, c=column: self._write_skill_detail(c, value))
            detail_form.addRow(detail_labels[column], widget)
        detail_layout.addLayout(detail_form)
        self._skill_target_note = self._hint(
            "当前技能无 target_names 限制（适配所有目标；仅对特定怪物生效的技能请配置白名单，否则无效目标会计入群攻门槛）"
        )
        self._skill_target_note.setWordWrap(True)
        detail_layout.addWidget(self._skill_target_note)
        skill_body.addWidget(detail)
        self._skill_count_label = self._hint("已启用 0 / 共 0")
        skill_body.addWidget(self._skill_count_label)
        skill_body.addLayout(
            self._footer(
                self._save_button(self._add_skill_row, "添加技能", "secondary"),
                self._save_button(self._delete_skill_row, "删除选中技能", "ghostDanger"),
            )
        )
        skill_body.addWidget(
            self._hint(
                "技能前摇（cast_lock_ms）与射程直接决定“会不会背对怪空放”；"
                "客户端 WZ 缺少范围的技能会标为 0，启用前需手填一次。"
                "技能可在配置中设置 target_names 白名单；留空表示适配所有目标（无目标过滤）。"
            )
        )

        param_card, param_body = self._card(
            "打怪参数", "高级微调，默认折叠；保存后立即热重载。", effect="instant", collapsible=True, expanded=False
        )
        form = self._form()
        specs = (
            ("stand_max_vy_px", 40.0, 0.0, 500.0, 1.0),
            ("min_targets", 1.0, 1.0, 20.0, 1.0),
            ("hold_attack_sec", 0.1, 0.0, 2.0, 0.01),
            ("lock_hold_sec", 0.15, 0.0, 3.0, 0.01),
            ("chase_budget_sec", 1.2, 0.0, 10.0, 0.1),
            ("chase_abort_cooldown_sec", 2.0, 0.0, 30.0, 0.1),
            ("chase_range_px", 320.0, 0.0, 2000.0, 10.0),
            ("key_ttl_sec", 0.15, 0.02, 1.0, 0.01),
            ("aoe_scan_step_px", 10.0, 1.0, 100.0, 1.0),
            ("aoe_scan_radius_px", 200.0, 0.0, 1000.0, 10.0),
        )
        self._combat_fields = {}
        labels = {
            "stand_max_vy_px": "站立最大竖直速度（px/s）",
            "min_targets": "触发攻击的最少目标数",
            "hold_attack_sec": "攻击保持窗口（秒）",
            "lock_hold_sec": "索敌锁定保持（秒）",
            "chase_budget_sec": "追怪时间预算（秒）",
            "chase_abort_cooldown_sec": "追怪放弃冷却（秒）",
            "chase_range_px": "追怪最大距离（px）",
            "key_ttl_sec": "按键请求有效期（秒）",
            "aoe_scan_step_px": "群攻站位扫描步长（px）",
            "aoe_scan_radius_px": "群攻站位扫描半径（px）",
        }
        combat_tooltips = {
            "stand_max_vy_px": "站在平台上判定为可攻击的最大竖直速度；过高会被视为腾空而暂停出招",
            "min_targets": "至少有几个可攻击目标落在技能框内才触发攻击",
            "hold_attack_sec": "攻击后保持索敌/面向的窗口时长，避免目标短暂抖动导致反复转身",
            "lock_hold_sec": "已锁定目标在丢失/遮挡后的保持时长，防止左右摇摆",
            "chase_budget_sec": "单次追击最多花费的时间，超时放弃并进入冷却，避免追怪掉台",
            "chase_abort_cooldown_sec": "追击超时放弃后的冷却时长，期间不再追击同一目标",
            "chase_range_px": "同平台允许追击目标的最大水平距离",
            "key_ttl_sec": "单帧按键请求的有效期；过大会让旧键位残留，过小会闪烁松键",
            "aoe_scan_step_px": "群攻站位扫描的步长，越小越精细但计算量更大",
            "aoe_scan_radius_px": "群攻站位扫描半径；以角色为中心左右寻找覆盖最多怪物的位置",
        }
        combat_suffix = {
            "stand_max_vy_px": " px/s",
            "hold_attack_sec": " 秒",
            "lock_hold_sec": " 秒",
            "chase_budget_sec": " 秒",
            "chase_abort_cooldown_sec": " 秒",
            "chase_range_px": " px",
            "key_ttl_sec": " 秒",
            "aoe_scan_step_px": " px",
            "aoe_scan_radius_px": " px",
        }
        for key, value, low, high, step in specs:
            widget = self._spin(value, low, high, step, 3 if step < 1 else 1)
            if key in combat_suffix:
                widget.setSuffix(combat_suffix[key])
            widget.setToolTip(
                f"{combat_tooltips.get(key, labels.get(key, key))}\n"
                f"配置键：combat.{key} · 范围 {low:g}~{high:g} · 步长 {step:g}"
            )
            self._combat_fields[key] = widget
            form.addRow(labels.get(key, key), widget)
        param_body.addLayout(form)

        cluster_card, cluster_body = self._card(
            "聚怪定位",
            "同平台内按滑窗寻找怪堆并走位到簇中心等待聚拢；保存后立即热重载。"
            "目标名称留空表示适配所有怪物。",
            effect="instant",
            collapsible=True,
            expanded=False,
        )
        self._cluster_fields = {
            "enabled": self._check("启用聚怪定位（Clustering）", True),
            "min_cluster_size": self._int_spin(3, 1, 20),
            "min_gain_targets": self._int_spin(1, 0, 20),
            "window_half_width_px": self._spin(180.0, 20.0, 800.0, 5.0, 1),
            "edge_margin_px": self._spin(36.0, 0.0, 500.0, 2.0, 1),
            "switch_hysteresis_px": self._spin(35.0, 0.0, 500.0, 5.0, 1),
            "dy_min_px": self._spin(-40.0, -500.0, 500.0, 5.0, 1),
            "dy_max_px": self._spin(80.0, -500.0, 500.0, 5.0, 1),
            "settle_hold_sec": self._spin(0.25, 0.0, 5.0, 0.05, 2),
            "lure_budget_sec": self._spin(2.2, 0.0, 15.0, 0.1, 2),
            "lure_cooldown_sec": self._spin(1.8, 0.0, 30.0, 0.1, 2),
            "use_teleport": self._check("走位聚怪时允许使用瞬移", True),
            "target_names": self._line(),
        }
        cluster_labels = {
            "min_cluster_size": "触发聚怪的最少目标数",
            "min_gain_targets": "换簇最少增益目标数",
            "window_half_width_px": "聚怪窗口半宽",
            "edge_margin_px": "平台边缘安全边距",
            "switch_hysteresis_px": "换簇滞后距离",
            "dy_min_px": "候选垂直下界",
            "dy_max_px": "候选垂直上界",
            "settle_hold_sec": "到点等待时长",
            "lure_budget_sec": "走位聚怪预算",
            "lure_cooldown_sec": "放弃后冷却时长",
            "target_names": "适配怪物名称（逗号分隔）",
        }
        cluster_suffix = {
            "min_cluster_size": " 只",
            "min_gain_targets": " 只",
            "window_half_width_px": " px",
            "edge_margin_px": " px",
            "switch_hysteresis_px": " px",
            "dy_min_px": " px",
            "dy_max_px": " px",
            "settle_hold_sec": " 秒",
            "lure_budget_sec": " 秒",
            "lure_cooldown_sec": " 秒",
        }
        cluster_tooltips = {
            "min_cluster_size": "窗口内可攻击怪物达到该数量才认为值得聚怪",
            "min_gain_targets": "切换到新簇至少多覆盖几只怪才换，避免来回摇摆",
            "window_half_width_px": "滑窗半宽，窗口总宽=2×该值；越大越容易把远处怪算进同簇",
            "edge_margin_px": "站位距平台左右边缘的安全距离，防止走位踩空掉台",
            "switch_hysteresis_px": "当前已选站位与新最优站位差距小于该值时不切换，防止抖动",
            "dy_min_px": "候选怪相对角色的垂直下界（主画面 dy 像素，负值向上）",
            "dy_max_px": "候选怪相对角色的垂直上界（必须不小于下界）",
            "settle_hold_sec": "到达簇中心原地等待聚拢的时长，结束后恢复正常出招",
            "lure_budget_sec": "单次聚怪走位的最长时间预算，超时放弃本次聚怪",
            "lure_cooldown_sec": "聚怪超时放弃后的冷却时长，期间不再触发聚怪",
        }
        cluster_form = self._form()
        cluster_form.addRow(self._cluster_fields["enabled"])
        for key in (
            "min_cluster_size",
            "min_gain_targets",
            "window_half_width_px",
            "edge_margin_px",
            "switch_hysteresis_px",
            "dy_min_px",
            "dy_max_px",
            "settle_hold_sec",
            "lure_budget_sec",
            "lure_cooldown_sec",
        ):
            widget = self._cluster_fields[key]
            if key in cluster_suffix:
                widget.setSuffix(cluster_suffix[key])
            widget.setToolTip(
                f"{cluster_tooltips.get(key, cluster_labels.get(key, key))}\n"
                f"配置键：combat.clustering.{key}"
            )
            cluster_form.addRow(cluster_labels[key], widget)
        cluster_form.addRow(
            cluster_labels["target_names"],
            self._cluster_fields["target_names"],
            full=True,
        )
        self._cluster_fields["target_names"].setPlaceholderText(
            "留空=适配所有怪物；多个名称用英文逗号分隔"
        )
        self._cluster_fields["target_names"].setToolTip(
            "按怪物名称白名单过滤聚怪候选；留空表示所有怪物都参与聚怪计算\n"
            "配置键：combat.clustering.target_names"
        )
        self._cluster_fields["use_teleport"].setToolTip(
            "聚怪走位时若已启用法师瞬移且蓝量达标，优先用瞬移快速接近簇中心\n"
            "配置键：combat.clustering.use_teleport"
        )
        cluster_form.addRow(self._cluster_fields["use_teleport"])
        cluster_body.addLayout(cluster_form)
        self._cluster_status_label = self._hint("聚怪运行态：等待快照…")
        self._cluster_status_label.setToolTip(
            "实时显示聚怪是否启用、走位/到点等待/失败冷却状态（来自只读运行快照）"
        )
        cluster_body.addWidget(self._cluster_status_label)

        buff_card, buff_body = self._card(
            "Buff 定时续杯",
            "Buff 在配置允许的导航状态内执行（默认可在移动/跳跃中补，绳索上不补）；"
            "被 Safety/Event/Combat 打断不计为已续杯，短冷却后重试。",
            effect="instant",
            collapsible=True,
            expanded=False,
        )
        self._buff_fields = {
            "enabled": self._check("启用 Buff 定时续杯", False),
            "stable_frames": self._int_spin(6, 1, 120),
            "max_vx_px": self._spin(25.0, 0.0, 500.0, 1.0, 1),
            "max_vy_px": self._spin(25.0, 0.0, 500.0, 1.0, 1),
            "min_gap_sec": self._spin(1.0, 0.0, 60.0, 0.1, 2),
            "retry_delay_sec": self._spin(2.0, 0.0, 120.0, 0.5, 1),
            "knockback_enabled": self._check("启用击退/受击恢复守卫", True),
            "knockback_guard_sec": self._spin(0.6, 0.0, 10.0, 0.1, 2),
            "knockback_stable_frames": self._int_spin(4, 1, 120),
        }
        buff_labels = {
            "stable_frames": "安全窗口稳定帧数",
            "max_vx_px": "安全窗口最大水平速度（px/s）",
            "max_vy_px": "安全窗口最大竖直速度（px/s）",
            "min_gap_sec": "Buff 最小间隔（秒）",
            "retry_delay_sec": "被打断后重试冷却（秒）",
            "knockback_guard_sec": "击退守卫时长（秒）",
            "knockback_stable_frames": "击退恢复稳定帧数",
        }
        buff_tooltips = {
            "stable_frames": "连续多少帧满足安全窗口（角色站稳且不在空中/绳上）才允许补 Buff",
            "max_vx_px": "安全窗口允许的最大水平速度（px/s），超过则等待站稳",
            "max_vy_px": "安全窗口允许的最大竖直速度（px/s），超过则等待落地",
            "min_gap_sec": "两次 Buff 施放之间的最小间隔（秒），防止连续补杯导致按键冲突",
            "retry_delay_sec": "Buff 被 Safety/Event/Combat 抢占打断后的短冷却重试时长（秒）",
            "knockback_guard_sec": "检测到速度/位置突变后暂停打怪与巡逻的守卫时长（秒）",
            "knockback_stable_frames": "击退守卫结束前需要连续稳定的帧数",
        }
        for key, widget in self._buff_fields.items():
            if key in buff_tooltips:
                widget.setToolTip(f"{buff_tooltips[key]}\n配置键：buff_profile.{key}")
        buff_body.addWidget(self._buff_fields["enabled"])
        buff_form = self._form()
        for key in ("stable_frames", "max_vx_px", "max_vy_px", "min_gap_sec", "retry_delay_sec"):
            buff_form.addRow(buff_labels[key], self._buff_fields[key])
        buff_body.addLayout(buff_form)
        self._buff_table = QtWidgets.QTableWidget(0, 7)
        buff_header = self._buff_table.horizontalHeader()
        self._buff_table.setHorizontalHeaderLabels(
            ["名称", "按键", "周期(秒)", "首延", "按住(s)", "硬直", "启用"]
        )
        buff_header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        buff_header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        buff_header.setStretchLastSection(False)
        buff_header.setMinimumSectionSize(24)
        self._buff_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self._buff_table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self._buff_table.setMinimumHeight(140)
        self._polish_table(self._buff_table)
        buff_body.addWidget(self._buff_table)
        buff_body.addLayout(
            self._footer(
                self._save_button(self._add_buff_row, "添加 Buff", "secondary"),
                self._save_button(self._delete_buff_row, "删除选中 Buff", "ghostDanger"),
            )
        )
        self._buff_status = self._hint("Buff 状态：—")
        buff_body.addWidget(self._buff_status)

        knockback_card, knockback_body = self._card(
            "击退 / 受击恢复",
            "检测到位置或速度突变时暂停打怪与巡逻，站稳后自动退出。",
            effect="instant",
            collapsible=True,
            expanded=False,
        )
        knockback_form = self._form()
        knockback_form.addRow(self._buff_fields["knockback_enabled"])
        knockback_form.addRow(
            buff_labels["knockback_guard_sec"], self._buff_fields["knockback_guard_sec"]
        )
        knockback_form.addRow(
            buff_labels["knockback_stable_frames"],
            self._buff_fields["knockback_stable_frames"],
        )
        knockback_body.addLayout(knockback_form)

        page.layout().addWidget(job_card)
        page.layout().addWidget(skill_card)
        page.layout().addWidget(param_card)
        page.layout().addWidget(cluster_card)
        page.layout().addWidget(buff_card)
        page.layout().addWidget(knockback_card)
        page.layout().addStretch(1)
        save_bar = self._save_bar(
            self._save_button(self._save_buff, "保存 Buff", "secondary"),
            primary=self._save_button(self._save_combat, "保存并热重载", "primary"),
        )
        return self._scroll_with_save(page, save_bar)

    @staticmethod
    def _labeled(text: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        box.setObjectName("row")
        layout = QtWidgets.QHBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACE_SM)
        label = QtWidgets.QLabel(text)
        label.setStyleSheet(f"color:{_MUTED};")
        layout.addWidget(label)
        layout.addWidget(widget, 1)
        return box

    def _save_combat(self) -> None:
        try:
            profile = read_json(self._combat_path, {}) or {}
            combat = profile.get("combat")
            if not isinstance(combat, dict):
                combat = {}
                profile["combat"] = combat
            for key, widget in self._combat_fields.items():
                value = float(widget.value())
                combat[key] = int(value) if key == "min_targets" else value
            clustering = combat.get("clustering")
            if not isinstance(clustering, dict):
                clustering = {}
            clustering.update(self._collect_clustering_ui())
            combat["clustering"] = clustering
            skills = self._collect_skills()
            enabled_count = sum(1 for item in skills if item.get("enabled", True))
            if not skills:
                self._status("至少保留一个技能，否则 Combat 无法加载", _ERROR)
                return
            if not enabled_count:
                self._status("至少勾选启用一个技能，否则 Combat 无法加载", _ERROR)
                return
            combat["skills"] = skills
            brain = profile.get("brain")
            if not isinstance(brain, dict):
                brain = {}
                profile["brain"] = brain
            for key, widget in self._brain_fields.items():
                brain[key] = bool(widget.isChecked())
            teleport_enabled, teleport_key = self._collect_teleport_ui()
            write_json_atomic(self._combat_path, profile)
            self._save_character_from_ui()
            self._save_teleport_settings(teleport_enabled, teleport_key)
        except ValueError as exc:
            self._status(f"保存失败: {exc}", _ERROR)
            return
        except Exception as exc:
            self._status(f"保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._mark_saved_from_sender()
        self._command("reload_combat")
        self._command("reload_teleport")
        teleport_text = ""
        if self._is_current_job_mage():
            teleport_text = (
                f"；法师瞬移已启用（按键 {teleport_key}）"
                if teleport_enabled
                else "；法师瞬移未启用"
            )
        self._status(
            f"已保存打怪与技能配置（启用 {enabled_count}/{len(skills)} 个技能{teleport_text}），已请求热重载",
            _OK,
        )

    def _is_current_job_mage(self) -> bool:
        job_id = self._current_job_id()
        if job_id is None and self._catalog is None:
            # 技能目录缺失时组合框只有占位项：退回已保存职业判断开关可见性。
            saved = self._character_profile.get("job_id")
            try:
                job_id = None if saved is None else int(saved)
            except (TypeError, ValueError):
                job_id = None
        if job_id is None:
            return False
        # 仅法师系且技能目录中确实拥有瞬移类移动技能的职业开放瞬移设置
        # （如牧师/冰雷/火毒等；一转魔法师 200 尚无瞬移技能）。
        return job_has_teleport_skill(job_id, job_name(job_id))

    def _physics_payload_for_mode(self) -> dict:
        """读取当前模式生效的 physics 配置（单机优先覆盖层，否则基础配置）。"""
        try:
            from mode_profile import calibration_target_path, normalize_mode

            hardware = load_hardware_profile(self._hardware_path)
            mode = normalize_mode(hardware.get("mode", "dual"))
            target = calibration_target_path(mode, self._config_dir, base_path=self._physics_path)
            payload = read_json(target, {}) or {}
            if isinstance(payload, dict) and isinstance(payload.get("teleport"), dict):
                return payload
        except Exception:
            pass
        base = read_json(self._physics_path, {}) or {}
        return base if isinstance(base, dict) else {}

    def _load_teleport_ui(self) -> None:
        """优先从 character_profile.mobility 载入位移开关/按键，缺省回退旧 teleport 段。"""
        teleport = None
        char_payload = load_character_profile(self._character_path)
        if isinstance(char_payload.get("mobility"), dict):
            teleport = char_payload.get("mobility")
        if not isinstance(teleport, dict):
            payload = self._physics_payload_for_mode()
            teleport = payload.get("teleport") if isinstance(payload, dict) else None
        enabled = bool(teleport.get("enabled", False)) if isinstance(teleport, dict) else False
        key = str(teleport.get("key") or "") if isinstance(teleport, dict) else ""
        self._teleport_enabled_check.blockSignals(True)
        self._teleport_enabled_check.setChecked(enabled)
        self._teleport_enabled_check.blockSignals(False)
        self._teleport_key_edit.setText(key)

    def _sync_teleport_visibility(self) -> None:
        """仅法师系职业显示瞬移设置；填按键需先勾选启用。"""
        mage = self._is_current_job_mage()
        self._teleport_row.setVisible(mage)
        self._teleport_key_edit.setEnabled(mage and self._teleport_enabled_check.isChecked())

    def _on_teleport_toggled(self, *_args) -> None:
        self._sync_teleport_visibility()

    def _collect_teleport_ui(self) -> tuple[bool, str]:
        """收集 UI 瞬移设置：只对法师系职业生效；启用但缺按键/按键非法则报错阻止保存。"""
        if not self._is_current_job_mage():
            return False, ""
        enabled = bool(self._teleport_enabled_check.isChecked())
        raw = self._teleport_key_edit.text().strip().lower()
        if not raw:
            if enabled:
                raise ValueError("已启用法师瞬移但未填写瞬移技能按键")
            return False, ""
        if any(sep in raw for sep in (",", "+", " ")):
            raise ValueError("瞬移技能按键必须是单个按键")
        try:
            key = next(iter(normalize_keys([raw])))
        except ValueError as exc:
            raise ValueError(f"瞬移技能按键无效: {raw}（{exc}）") from None
        return enabled, key

    def _load_clustering_ui(self, section: Any) -> None:
        """从 combat_profile.combat.clustering 载入聚怪定位参数到 UI。"""
        from world.targeting import ClusterParams

        fields = getattr(self, "_cluster_fields", None)
        if not fields:
            return
        try:
            params = ClusterParams.from_section(section if isinstance(section, dict) else None)
        except ValueError:
            params = ClusterParams.disabled()
        fields["enabled"].setChecked(bool(params.enabled))
        fields["min_cluster_size"].setValue(int(params.min_cluster_size))
        fields["min_gain_targets"].setValue(int(params.min_gain_targets))
        fields["window_half_width_px"].setValue(float(params.window_half_width_px))
        fields["edge_margin_px"].setValue(float(params.edge_margin_px))
        fields["switch_hysteresis_px"].setValue(float(params.switch_hysteresis_px))
        fields["dy_min_px"].setValue(float(params.dy_min_px))
        fields["dy_max_px"].setValue(float(params.dy_max_px))
        fields["settle_hold_sec"].setValue(float(params.settle_hold_sec))
        fields["lure_budget_sec"].setValue(float(params.lure_budget_sec))
        fields["lure_cooldown_sec"].setValue(float(params.lure_cooldown_sec))
        fields["use_teleport"].setChecked(bool(params.use_teleport))
        fields["target_names"].setText(", ".join(params.target_names))

    def _collect_clustering_ui(self) -> dict[str, Any]:
        """收集聚怪定位 UI 参数并做范围校验（保存前调用）。"""
        fields = self._cluster_fields
        window = float(fields["window_half_width_px"].value())
        if window <= 0.0:
            raise ValueError("聚怪窗口半宽必须大于 0")
        dy_min = float(fields["dy_min_px"].value())
        dy_max = float(fields["dy_max_px"].value())
        if dy_min > dy_max:
            raise ValueError("聚怪垂直下界不得大于上界")
        raw = fields["target_names"].text().replace("，", ",")
        names = [part.strip() for part in raw.split(",") if part.strip()]
        return {
            "enabled": bool(fields["enabled"].isChecked()),
            "min_cluster_size": int(fields["min_cluster_size"].value()),
            "window_half_width_px": window,
            "dy_min_px": dy_min,
            "dy_max_px": dy_max,
            "edge_margin_px": float(fields["edge_margin_px"].value()),
            "switch_hysteresis_px": float(fields["switch_hysteresis_px"].value()),
            "min_gain_targets": int(fields["min_gain_targets"].value()),
            "settle_hold_sec": float(fields["settle_hold_sec"].value()),
            "lure_budget_sec": float(fields["lure_budget_sec"].value()),
            "lure_cooldown_sec": float(fields["lure_cooldown_sec"].value()),
            "use_teleport": bool(fields["use_teleport"].isChecked()),
            "target_names": names,
        }

    def _save_teleport_settings(self, enabled: bool, key: str) -> None:
        """把位移开关/按键写入 character_profile.mobility（与物理/模式覆盖解耦）。"""
        payload = read_json(self._character_path, {}) or {}
        if not isinstance(payload, dict):
            payload = {}
        mobility = payload.get("mobility")
        if not isinstance(mobility, dict):
            mobility = {}
        if not mobility:
            # 旧角色配置尚无 mobility：从 physics.teleport 迁移几何参数，只替换开关/按键。
            base = read_json(self._physics_path, {}) or {}
            candidate = base.get("teleport") if isinstance(base, dict) else None
            if not isinstance(candidate, dict):
                default_payload = read_json(DEFAULT_PHYSICS_PROFILE_PATH, {}) or {}
                candidate = (
                    default_payload.get("teleport") if isinstance(default_payload, dict) else None
                )
            mobility = dict(candidate) if isinstance(candidate, dict) else {}
            mobility.setdefault("kind", "teleport")
        mobility = dict(mobility)
        mobility["enabled"] = bool(enabled)
        if key:
            mobility["key"] = str(key)
        elif enabled:
            raise ValueError("已启用法师瞬移但未填写瞬移技能按键")
        payload["mobility"] = mobility
        write_json_atomic(self._character_path, payload)
        self._character_profile = load_character_profile(self._character_path)

    def _init_job_selector(self) -> None:
        self._character_profile = load_character_profile(self._character_path)
        try:
            self._catalog = Catalog.load(self._skill_catalog_path)
            self._catalog_error = ""
        except Exception as exc:
            self._catalog = None
            self._catalog_error = f"{type(exc).__name__}: {exc}"
        self._job_loading = True
        self._job_combo.blockSignals(True)
        self._job_combo.clear()
        self._job_combo.addItem("请选择职业…", None)
        if self._catalog is not None:
            for jid, jname in self._catalog.jobs():
                self._job_combo.addItem(f"{jname}（{jid}）", jid)
        profile = self._character_profile
        saved_job = profile.get("job_id")
        index = self._job_combo.findData(saved_job) if saved_job is not None else -1
        self._job_combo.setCurrentIndex(index if index >= 0 else 0)
        self._job_combo.blockSignals(False)
        self._include_prev_check.blockSignals(True)
        self._include_prev_check.setChecked(bool(profile.get("include_previous_jobs", True)))
        self._include_prev_check.blockSignals(False)
        self._buff_lead_spin.blockSignals(True)
        self._buff_lead_spin.setValue(
            float(profile.get("buff_renew_lead_sec", DEFAULT_BUFF_RENEW_LEAD_SEC))
        )
        self._buff_lead_spin.blockSignals(False)
        self._load_teleport_ui()
        self._job_loading = False
        self._sync_teleport_visibility()
        if self._catalog is None:
            self._job_combo.setEnabled(False)
            self._load_job_button.setEnabled(False)
            self._job_note.setText(f"技能目录不可用：{self._catalog_error}")
            return
        self._load_job_button.setEnabled(True)
        if saved_job is not None and index >= 0:
            self._load_job_skills(manual=False)
        else:
            self._job_note.setText("请选择职业载入对应技能与 Buff")

    def _save_character_from_ui(self) -> None:
        profile = dict(self._character_profile)
        if self._catalog is not None:
            job_id = self._job_combo.currentData()
            if job_id is not None:
                profile["job_id"] = int(job_id)
                profile["job_name"] = job_name(int(job_id))
            else:
                profile["job_id"] = None
                profile["job_name"] = ""
        profile["include_previous_jobs"] = bool(self._include_prev_check.isChecked())
        profile["buff_renew_lead_sec"] = float(self._buff_lead_spin.value())
        save_character_profile(profile, self._character_path)
        self._character_profile = load_character_profile(self._character_path)

    def _current_job_id(self) -> int | None:
        if not hasattr(self, "_job_combo"):
            return None
        value = self._job_combo.currentData()
        try:
            return None if value is None else int(value)
        except (TypeError, ValueError):
            return None

    def _on_job_changed(self, *_args) -> None:
        if self._job_loading:
            return
        self._sync_teleport_visibility()
        if self._current_job_id() is None:
            self._job_note.setText("请选择职业载入对应技能与 Buff")
            return
        self._load_job_skills(manual=True)

    def _on_job_option_changed(self, *_args) -> None:
        if self._job_loading:
            return
        if self._catalog is not None and self._current_job_id() is not None:
            self._load_job_skills(manual=True)

    def _on_load_job_clicked(self) -> None:
        if self._catalog is None:
            self._status(f"技能目录不可用: {self._catalog_error}", _ERROR)
            return
        if self._current_job_id() is None:
            self._status("先选择职业", _WARN)
            return
        self._load_job_skills(manual=True)

    def _load_job_skills(self, *, manual: bool = True) -> None:
        if self._catalog is None or self._job_loading:
            return
        job_id = self._current_job_id()
        if job_id is None:
            return
        include_prev = bool(self._include_prev_check.isChecked())
        lead_sec = float(self._buff_lead_spin.value())
        entries = build_combat_entries(
            self._catalog,
            job_id,
            self._current_skills_loose(),
            include_previous=include_prev,
        )
        buffs = build_buff_entries(
            self._catalog,
            job_id,
            self._current_buffs_loose(),
            lead_sec=lead_sec,
            include_previous=include_prev,
        )
        self._job_loading = True
        try:
            self._fill_skill_table(entries)
            self._fill_buff_table(buffs)
        finally:
            self._job_loading = False
        counts = self._catalog.filtered_counts(job_id, include_prev)
        ignored = {
            key: counts.get(key, 0)
            for key in ("passive", "movement", "other")
            if counts.get(key, 0)
        }
        ignored_text = (
            "；忽略 "
            + "、".join(
                f"{ {'passive': '被动', 'movement': '移动', 'other': '其他'}.get(key, key) }{value}"
                for key, value in ignored.items()
            )
            if ignored
            else ""
        )
        self._job_note.setText(
            f"{job_name(job_id)}（{job_id}）· 技能 {len(entries)} 行 / Buff {len(buffs)} 行{ignored_text}"
        )
        self._update_skill_count()
        if manual:
            self._status(f"已载入职业「{job_name(job_id)}」", _WARN)

    def _on_skill_table_item_changed(self, item) -> None:
        if self._filling_tables:
            return
        if item is not None and item.column() == 0:
            self._update_skill_count()
        if (
            item is not None
            and item.column() in getattr(self, "_skill_detail_fields", {})
            and item.row() == self._skill_table.currentRow()
        ):
            self._sync_skill_detail_from_table(item.row())

    def _on_skill_selection_changed(self, current_row: int, *_args) -> None:
        if self._filling_tables:
            return
        self._sync_skill_detail_from_table(current_row)

    def _sync_skill_detail_from_table(self, row: int | None = None) -> None:
        """把选中行的隐藏列数值同步到下方详情编辑器。"""
        fields = getattr(self, "_skill_detail_fields", {})
        if not fields:
            return
        row = self._skill_table.currentRow() if row is None else row
        has_row = 0 <= row < self._skill_table.rowCount()
        for column, widget in fields.items():
            widget.blockSignals(True)
            if has_row:
                item = self._skill_table.item(row, column)
                text = "" if item is None else item.text().strip()
                value = _as_float(text, float(widget.value()))
                if isinstance(widget, QtWidgets.QSpinBox):
                    widget.setValue(int(round(value)))
                else:
                    widget.setValue(float(value))
            widget.setEnabled(has_row)
            widget.blockSignals(False)
        note = getattr(self, "_skill_target_note", None)
        if note is not None:
            names: list[str] = []
            meta_list = getattr(self, "_skill_meta", None)
            if has_row and isinstance(meta_list, list) and row < len(meta_list):
                raw = (meta_list[row] or {}).get("target_names") or []
                if isinstance(raw, (list, tuple)):
                    names = [str(item).strip() for item in raw if str(item).strip()]
                else:
                    names = [
                        part.strip()
                        for part in str(raw).replace("，", ",").split(",")
                        if part.strip()
                    ]
            if names:
                note.setText("目标过滤：仅作用于 " + "、".join(names) + "（target_names）")
            else:
                note.setText(
                    "当前技能无 target_names 限制（适配所有目标；仅对特定怪物生效的技能请配置白名单，否则无效目标会计入群攻门槛）"
                )

    def _write_skill_detail(self, column: int, value: float) -> None:
        """详情编辑器改值 → 写回技能表对应隐藏列（保存/采集仍读同一张表）。"""
        if self._filling_tables or not hasattr(self, "_skill_table"):
            return
        row = self._skill_table.currentRow()
        if row < 0 or row >= self._skill_table.rowCount():
            return
        item = self._skill_table.item(row, column)
        if item is None:
            item = QtWidgets.QTableWidgetItem("")
            self._skill_table.setItem(row, column, item)
        if column == 11:
            text = str(int(round(float(value))))
        else:
            number = float(value)
            text = str(int(round(number))) if abs(number - round(number)) < 1e-6 else f"{number:g}"
        self._filling_tables = True
        try:
            item.setText(text)
        finally:
            self._filling_tables = False

    @staticmethod
    def _check_item(checked: bool) -> QtWidgets.QTableWidgetItem:
        item = QtWidgets.QTableWidgetItem("")
        item.setFlags(
            QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsUserCheckable
        )
        item.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
        return item

    def _row_enabled(self, row: int) -> bool:
        item = self._skill_table.item(row, 0)
        return bool(item is not None and item.checkState() == QtCore.Qt.Checked)

    def _update_skill_count(self) -> None:
        if not hasattr(self, "_skill_count_label"):
            return
        total = self._skill_table.rowCount()
        enabled = sum(1 for row in range(total) if self._row_enabled(row))
        self._skill_count_label.setText(f"已启用 {enabled} / 共 {total}")
        color = _ERROR if total and enabled == 0 else _MUTED
        self._skill_count_label.setStyleSheet(f"color:{color};")

    def _collect_skills(self, *, strict: bool = True) -> list[dict[str, Any]]:
        skills: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        seen_keys: dict[str, str] = {}

        def fail(row: int, name: str, message: str) -> None:
            if strict:
                raise ValueError(f"第 {row + 1} 行 {name or '（空名）'}：{message}")

        for row in range(self._skill_table.rowCount()):
            def cell(column: int) -> str:
                item = self._skill_table.item(row, column)
                return "" if item is None else item.text().strip()

            def number(column: int, field: str, default: float) -> float:
                text = cell(column)
                if not text:
                    if strict and enabled:
                        fail(row, name, f"{field}缺失")
                    return float(default)
                try:
                    value = float(text)
                except ValueError:
                    if strict and enabled:
                        fail(row, name, f"{field}不是数字（{text!r}）")
                    return float(default)
                if not math.isfinite(value):
                    if strict and enabled:
                        fail(row, name, f"{field}不是有限数值")
                    return float(default)
                return value

            enabled = self._row_enabled(row)
            name = cell(1)
            if not name:
                continue
            if strict:
                if name in seen_names:
                    fail(row, name, "技能名重复")
                seen_names.add(name)
            key = cell(2).strip().lower()
            mode_text = cell(3)
            mode = skill_mode_value(mode_text) if mode_text else SKILL_MODE_SINGLE
            if strict and enabled and mode not in (
                SKILL_MODE_SINGLE,
                SKILL_MODE_AOE,
                SKILL_MODE_COEXIST,
            ):
                fail(row, name, f"模式非法（{mode_text}）")
            if key:
                try:
                    canonical = next(iter(normalize_keys([key])))
                except ValueError as exc:
                    if strict and enabled:
                        fail(row, name, str(exc))
                    canonical = key
                if strict and enabled:
                    if canonical in seen_keys:
                        fail(row, name, f"按键 {key} 与技能「{seen_keys[canonical]}」重复")
                    seen_keys[canonical] = name
            elif strict and enabled:
                fail(row, name, "已启用但未填写按键")
            reach_x = number(4, "前射程", 120.0 if strict else 0.0)
            behind_x = number(5, "后射程", 0.0)
            reach_y_up = number(6, "上射程", 80.0 if strict else 0.0)
            reach_y_down = number(7, "下射程", 60.0 if strict else 0.0)
            cast_lock = number(8, "前摇(毫秒)", 300.0 if strict else 0.0)
            cooldown = number(9, "冷却(毫秒)", 0.0)
            priority_text = cell(10)
            priority = _as_int(priority_text, 10) if priority_text else 10
            aoe_text = cell(11)
            aoe_min = _as_int(aoe_text, 1) if aoe_text else 1
            if strict and enabled:
                if min(reach_x, behind_x, reach_y_up, reach_y_down) < 0:
                    fail(row, name, "射程不得为负")
                if reach_x + behind_x + reach_y_up + reach_y_down <= 0:
                    fail(row, name, "射程缺失/无效（请填写四向射程或取消启用）")
                if cast_lock < 0 or cooldown < 0:
                    fail(row, name, "前摇/冷却不得为负")
                if priority_text and not priority_text.lstrip("-").isdigit():
                    fail(row, name, f"优先不是整数（{priority_text!r}）")
                if aoe_text and not aoe_text.lstrip("-").isdigit():
                    fail(row, name, f"群攻数不是整数（{aoe_text!r}）")
                if aoe_min < 1:
                    fail(row, name, "群攻数必须 ≥ 1")
            meta = dict(self._skill_meta[row]) if row < len(self._skill_meta) else {}
            entry: dict[str, Any] = dict(meta)
            entry.update(
                {
                    "name": name,
                    "key": key,
                    "enabled": bool(enabled),
                    "mode": mode or SKILL_MODE_SINGLE,
                    "reach_x_px": reach_x,
                    "behind_x_px": behind_x,
                    "reach_y_up_px": reach_y_up,
                    "reach_y_down_px": reach_y_down,
                    "cast_lock_ms": cast_lock,
                    "cooldown_ms": cooldown,
                    "priority": priority,
                    "aoe_min_targets": max(1, aoe_min),
                }
            )
            entry.setdefault("display_name", name)
            if meta.get("skill_id") is not None:
                entry["skill_id"] = meta["skill_id"]
            current_ranges = (reach_x, behind_x, reach_y_up, reach_y_down)
            defaults = (
                self._skill_default_ranges[row]
                if row < len(self._skill_default_ranges)
                else None
            )
            changed_ranges = defaults is not None and tuple(
                round(value, 3) for value in current_ranges
            ) != tuple(round(float(value), 3) for value in defaults)
            if changed_ranges or (
                meta.get("range_source") == "missing" and sum(current_ranges) > 0
            ):
                entry["range_source"] = "manual"
                entry["calibrated"] = True
            if "range_source" not in entry:
                entry["range_source"] = (
                    "manual" if sum(current_ranges) > 0 else "missing"
                )
            skills.append(entry)
        return skills

    def _current_skills_loose(self) -> list[dict[str, Any]]:
        try:
            return self._collect_skills(strict=False)
        except Exception:
            return []

    def _current_buffs_loose(self) -> list[dict[str, Any]]:
        try:
            return self._collect_buffs(strict=False)
        except Exception:
            return []

    def _add_skill_row(self) -> None:
        row = self._skill_table.rowCount()
        self._filling_tables = True
        self._skill_table.insertRow(row)
        defaults = (
            "new_skill",
            "ctrl",
            "单体",
            "120",
            "0",
            "80",
            "60",
            "300",
            "0",
            "10",
            "1",
        )
        self._skill_table.setItem(row, 0, self._check_item(True))
        for column, value in enumerate(defaults, start=1):
            self._skill_table.setItem(row, column, QtWidgets.QTableWidgetItem(value))
        self._skill_meta.append({})
        self._skill_default_ranges.append(None)
        self._filling_tables = False
        self._skill_table.setCurrentCell(row, 0)
        self._fit_table_columns(self._skill_table)
        self._update_skill_count()
        self._sync_skill_detail_from_table(row)

    def _delete_skill_row(self) -> None:
        row = self._skill_table.currentRow()
        if row >= 0:
            self._skill_table.removeRow(row)
            if row < len(self._skill_meta):
                self._skill_meta.pop(row)
            if row < len(self._skill_default_ranges):
                self._skill_default_ranges.pop(row)
            self._update_skill_count()
            self._sync_skill_detail_from_table()

    # ---- Buff 配置（T6.3） ----------------------------------------------

    def _add_buff_row(self) -> None:
        row = self._buff_table.rowCount()
        self._buff_table.insertRow(row)
        defaults = ("new_buff", "f1", "120", "3", "0.06", "0.6")
        for column, value in enumerate(defaults):
            self._buff_table.setItem(row, column, QtWidgets.QTableWidgetItem(value))
        self._buff_table.setItem(row, 6, self._check_item(True))
        self._buff_meta.append({})
        self._fit_table_columns(self._buff_table)

    def _delete_buff_row(self) -> None:
        row = self._buff_table.currentRow()
        if row >= 0:
            self._buff_table.removeRow(row)
            if row < len(self._buff_meta):
                self._buff_meta.pop(row)

    def _fill_buff_table(self, buffs: list[dict]) -> None:
        columns = (
            "name",
            "keys",
            "interval_sec",
            "first_delay_sec",
            "press_sec",
            "cast_lock_sec",
            "enabled",
        )
        self._buff_meta = []
        self._filling_tables = True
        try:
            self._buff_table.setRowCount(len(buffs))
            for row, item in enumerate(buffs):
                for column, key in enumerate(columns):
                    if key == "enabled":
                        self._buff_table.setItem(
                            row, column, self._check_item(bool(item.get("enabled")))
                        )
                        continue
                    if key == "keys":
                        value = ",".join(str(part) for part in (item.get("keys") or ()))
                    else:
                        value = item.get(key, "")
                    cell = QtWidgets.QTableWidgetItem(str(value))
                    if key == "name":
                        tip = []
                        if item.get("skill_id") is not None:
                            tip.append(f"技能ID={item.get('skill_id')}")
                        if item.get("buff_time_sec") is not None:
                            tip.append(f"客户端时长={item.get('buff_time_sec')}s")
                        if item.get("source"):
                            tip.append(f"来源={item.get('source')}")
                        cell.setToolTip(" · ".join(tip))
                    self._buff_table.setItem(row, column, cell)
                meta = {k: v for k, v in item.items() if k not in columns}
                self._buff_meta.append(meta)
        finally:
            self._filling_tables = False
        self._fit_table_columns(self._buff_table)

    def _buff_row_enabled(self, row: int) -> bool:
        item = self._buff_table.item(row, 6)
        if item is None:
            return False
        if item.flags() & QtCore.Qt.ItemIsUserCheckable:
            return item.checkState() == QtCore.Qt.Checked
        return item.text().strip().lower() in ("1", "true", "yes", "on", "是")

    def _collect_buffs(self, *, strict: bool = True) -> list[dict]:
        result: list[dict] = []
        seen_names: set[str] = set()
        seen_keys: dict[str, str] = {}

        def fail(name: str, message: str) -> None:
            if strict:
                raise ValueError(f"Buff {name}：{message}")

        for row in range(self._buff_table.rowCount()):
            def cell(column: int) -> str:
                item = self._buff_table.item(row, column)
                return "" if item is None else item.text().strip()

            name = cell(0)
            if not name:
                continue
            if strict:
                if name in seen_names:
                    fail(name, "名称重复")
                seen_names.add(name)
            keys = [
                part.lower()
                for part in cell(1).replace("，", ",").replace(" ", ",").split(",")
                if part
            ]
            enabled = self._buff_row_enabled(row)
            if keys:
                try:
                    canonical_set = normalize_keys(keys)
                except ValueError as exc:
                    fail(name, str(exc))
                    canonical_set = frozenset(keys)
                if strict:
                    for canonical in canonical_set:
                        if canonical in seen_keys:
                            fail(name, f"按键 {canonical} 与 Buff「{seen_keys[canonical]}」重复")
                        seen_keys[canonical] = name
            else:
                if strict and enabled:
                    fail(name, "已启用但未填写按键")
                # 未填按键的未启用候选 Buff 不写入配置（运行时要求 keys 非空）
                continue
            interval = _as_float(cell(2), 120.0)
            first_delay = _as_float(cell(3), 3.0)
            press = _as_float(cell(4), 0.06)
            cast_lock = _as_float(cell(5), 0.6)
            if strict:
                if interval <= 0:
                    fail(name, "interval_sec 必须为正")
                if first_delay < 0:
                    fail(name, "first_delay_sec 不得为负")
                if press < 0 or cast_lock < press:
                    fail(name, "cast_lock_sec 小于 press_sec")
            meta = dict(self._buff_meta[row]) if row < len(self._buff_meta) else {}
            entry: dict[str, Any] = dict(meta)
            entry.update(
                {
                    "name": name,
                    "keys": keys,
                    "interval_sec": interval,
                    "first_delay_sec": first_delay,
                    "press_sec": press,
                    "cast_lock_sec": cast_lock,
                    "enabled": enabled,
                }
            )
            entry.setdefault("display_name", name)
            result.append(entry)
        return result

    def _save_buff(self) -> None:
        try:
            profile = read_json(self._buff_path, {}) or {}
            if not profile:
                profile = read_json(DEFAULT_BUFF_PROFILE_PATH, {}) or {}
            window = profile.get("window")
            if not isinstance(window, dict):
                window = {"allowed_nav_states": ["IDLE", "SETTLE"], "require_platform": True}
                profile["window"] = window
            window["stable_frames"] = int(self._buff_fields["stable_frames"].value())
            window["max_vx_px"] = float(self._buff_fields["max_vx_px"].value())
            window["max_vy_px"] = float(self._buff_fields["max_vy_px"].value())
            knockback = profile.get("knockback")
            if not isinstance(knockback, dict):
                raise ValueError("buff_profile 缺少 knockback 段，先恢复默认配置")
            knockback["enabled"] = bool(self._buff_fields["knockback_enabled"].isChecked())
            knockback["guard_sec"] = float(
                self._buff_fields["knockback_guard_sec"].value()
            )
            knockback["stable_frames"] = int(
                self._buff_fields["knockback_stable_frames"].value()
            )
            profile["enabled"] = bool(self._buff_fields["enabled"].isChecked())
            profile["min_gap_sec"] = float(self._buff_fields["min_gap_sec"].value())
            profile["retry_delay_sec"] = float(
                self._buff_fields["retry_delay_sec"].value()
            )
            profile["buffs"] = self._collect_buffs()
            write_json_atomic(self._buff_path, profile)
            self._save_character_from_ui()
        except ValueError as exc:
            self._status(f"Buff 配置保存失败: {exc}", _ERROR)
            return
        except Exception as exc:
            self._status(f"Buff 配置保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._mark_saved_from_sender()
        self._command("reload_buff")
        self._status("Buff/击退配置已保存并请求热重载", _OK)

    # ---- 守卫配置（Guard Mob） -------------------------------------------

    _GUARD_RULE_COLUMNS = (
        "key",
        "display_name",
        "priority",
        "strategy",
        "prefer_skill_mode",
        "safe_dist_px",
        "on_timeout",
    )
    _GUARD_RULE_HEADERS = (
        "key",
        "显示名",
        "priority",
        "策略",
        "技能偏好",
        "safe_dist_px",
        "超时动作",
    )

    def _build_guard_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        diag_card, diag_body = self._card(
            "运行态诊断",
            "只读消费 snapshot.runtime['guard'] 与 snapshot.world.active_guards，不直接访问引擎。",
        )
        diag_form = self._form()
        self._guard_diag_labels = {}
        for key, caption in (
            ("state", "当前状态"),
            ("target", "锁定目标"),
            ("budget", "处置预算"),
            ("counts", "累计统计"),
            ("reason", "最近原因"),
            ("rope", "挂绳避险"),
            ("active_clear", "主动消除"),
            ("health", "识别状态"),
        ):
            label = QtWidgets.QLabel("等待快照…")
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self._guard_diag_labels[key] = label
            diag_form.addRow(caption, label, full=True)
        self._guard_diag_state_label = self._guard_diag_labels["state"]
        self._guard_diag_target_label = self._guard_diag_labels["target"]
        self._guard_diag_budget_label = self._guard_diag_labels["budget"]
        self._guard_diag_counts_label = self._guard_diag_labels["counts"]
        self._guard_diag_reason_label = self._guard_diag_labels["reason"]
        self._guard_diag_rope_label = self._guard_diag_labels["rope"]
        self._guard_diag_active_clear_label = self._guard_diag_labels["active_clear"]
        self._guard_diag_health_label = self._guard_diag_labels["health"]
        diag_body.addLayout(diag_form)

        global_card, global_body = self._card(
            "全局参数",
            "保存后经 reload_guard 指令热重载；enabled 默认关闭，确认模型/模板就绪后再开启。",
            effect="instant",
        )
        self._guard_fields = {
            "enabled": self._check("启用防挂机怪物守卫（Guard Mob）", False),
            "confirm_frames": self._int_spin(3, 1, 120),
            "clear_grace_sec": self._spin(0.8, 0.0, 30.0, 0.1, 2),
            "max_engage_sec": self._spin(18.0, 0.1, 600.0, 0.5, 2),
            "cooldown_after_timeout_sec": self._spin(4.0, 0.0, 300.0, 0.5, 2),
            "template_scan_hz": self._spin(2.0, 0.1, 30.0, 0.1, 2),
            "template_threshold": self._spin(0.75, 0.0, 1.0, 0.01, 2),
        }
        guard_labels = {
            "confirm_frames": "连续确认帧数",
            "clear_grace_sec": "目标消失宽限（秒）",
            "max_engage_sec": "单目标最大处置预算（秒）",
            "cooldown_after_timeout_sec": "超时降级后同目标冷却（秒）",
            "template_scan_hz": "模板扫描频率（Hz）",
            "template_threshold": "模板匹配阈值（0~1）",
        }
        guard_suffix = {
            "confirm_frames": " 帧",
            "clear_grace_sec": " 秒",
            "max_engage_sec": " 秒",
            "cooldown_after_timeout_sec": " 秒",
            "template_scan_hz": " Hz",
        }
        guard_form = self._form()
        guard_form.addRow(self._guard_fields["enabled"], full=True)
        for key in (
            "confirm_frames",
            "clear_grace_sec",
            "max_engage_sec",
            "cooldown_after_timeout_sec",
            "template_scan_hz",
            "template_threshold",
        ):
            widget = self._guard_fields[key]
            if key in guard_suffix:
                widget.setSuffix(guard_suffix[key])
            widget.setToolTip(
                f"配置键：guard_profile.{key} · 范围 {widget.minimum():g}~{widget.maximum():g}"
            )
            guard_form.addRow(guard_labels[key], widget)
        global_body.addLayout(guard_form)

        rules_card, rules_body = self._card(
            "守卫规则",
            "按 priority 从高到低锁定主目标；双击单元格编辑基础字段，选中行后在下方编辑扩展字段。",
            effect="instant",
        )
        self._guard_rules_table = QtWidgets.QTableWidget(0, len(self._GUARD_RULE_HEADERS))
        self._guard_table = self._guard_rules_table
        self._guard_rules_table.setHorizontalHeaderLabels(list(self._GUARD_RULE_HEADERS))
        header = self._guard_rules_table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(26)
        self._guard_rules_table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarAsNeeded
        )
        self._guard_rules_table.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollPerPixel
        )
        self._guard_rules_table.setAlternatingRowColors(True)
        self._guard_rules_table.setMinimumHeight(160)
        for column, width in (
            (0, 112),
            (2, 66),
            (3, 92),
            (4, 92),
            (5, 98),
            (6, 92),
        ):
            self._guard_rules_table.setColumnWidth(column, width)
        self._polish_table(self._guard_rules_table)
        self._guard_rules_table.currentCellChanged.connect(
            self._on_guard_selection_changed
        )
        rules_body.addWidget(self._guard_rules_table)

        detail = QtWidgets.QFrame()
        detail.setObjectName("subPanel")
        detail_layout = QtWidgets.QVBoxLayout(detail)
        detail_layout.setContentsMargins(SPACE_MD, SPACE_MD, SPACE_MD, SPACE_MD)
        detail_layout.setSpacing(8)
        detail_layout.addWidget(
            self._hint("选中规则详情：识别字段、模板与按步骤执行的消除流程")
        )
        detail_form = self._form()
        self._guard_detail_fields = {
            "yolo_classes": self._line(),
            "match_keywords": self._line(),
            "template_paths": self._line(),
        }
        self._guard_yolo_classes_edit = self._guard_detail_fields["yolo_classes"]
        self._guard_keywords_edit = self._guard_detail_fields["match_keywords"]
        self._guard_template_paths_edit = self._guard_detail_fields["template_paths"]
        self._guard_detail_fields["yolo_classes"].setPlaceholderText(
            "逗号分隔，如：守卫类别A, guard_class"
        )
        self._guard_detail_fields["match_keywords"].setPlaceholderText(
            "逗号分隔，如：关键词A, keyword"
        )
        self._guard_detail_fields["template_paths"].setPlaceholderText(
            "逗号分隔；优先保存相对项目根目录路径，可留空"
        )
        detail_form.addRow(
            "YOLO 类别（逗号分隔）", self._guard_detail_fields["yolo_classes"], full=True
        )
        detail_form.addRow(
            "匹配关键词（逗号分隔）", self._guard_detail_fields["match_keywords"], full=True
        )
        detail_form.addRow(
            "模板图片路径（逗号分隔）",
            self._guard_detail_fields["template_paths"],
            full=True,
        )
        detail_layout.addLayout(detail_form)
        template_buttons = QtWidgets.QHBoxLayout()
        template_buttons.setSpacing(SPACE_SM)
        self._guard_template_pick_button = self._save_button(
            self._pick_guard_template_images, "选择图片...", "secondary"
        )
        self._guard_template_pick_button.setMinimumWidth(92)
        self._guard_template_clear_button = self._save_button(
            self._clear_guard_templates, "清空模板", "ghost"
        )
        self._guard_template_clear_button.setMinimumWidth(64)
        template_buttons.addWidget(self._guard_template_pick_button)
        template_buttons.addWidget(self._guard_template_clear_button)
        template_buttons.addStretch(1)
        detail_layout.addLayout(template_buttons)
        self._build_guard_clear_steps_panel(detail_layout)
        rules_body.addWidget(detail)
        rules_body.addLayout(
            self._footer(
                self._save_button(self._add_guard_rule, "添加规则", "secondary"),
                self._save_button(self._delete_guard_rule, "删除选中规则", "ghostDanger"),
            )
        )
        rules_body.addWidget(
            self._hint(
                "策略：kill_priority / evade / alert_pause；"
                "技能偏好：single_only / aoe_only / coexist；"
                "超时动作：evade / alert_pause / resume_patrol。"
            )
        )

        page.layout().addWidget(diag_card)
        page.layout().addWidget(global_card)
        page.layout().addWidget(rules_card)
        page.layout().addStretch(1)
        self._guard_reload_button = self._save_button(
            self._reload_guard_form, "重新加载", "secondary"
        )
        self._guard_save_button = self._save_button(
            self._save_guard, "保存并热重载", "primary"
        )
        save_bar = self._save_bar(
            self._guard_reload_button, primary=self._guard_save_button
        )
        return self._scroll_with_save(page, save_bar)

    @staticmethod
    def _guard_split_list(value: Any) -> list[str]:
        raw = str(value or "").replace("，", ",")
        return [part.strip() for part in raw.split(",") if part.strip()]

    # ---- 守卫规则：可视化解步骤流（clear_steps） -------------------------

    def _build_guard_clear_steps_panel(self, parent_layout: QtWidgets.QVBoxLayout) -> None:
        flow = QtWidgets.QFrame()
        flow_layout = QtWidgets.QVBoxLayout(flow)
        flow_layout.setContentsMargins(0, SPACE_SM, 0, 0)
        flow_layout.setSpacing(8)
        flow_layout.addWidget(
            self._hint(
                "消除流程：按当前选中守卫规则独立保存 clear_steps；步骤按顺序执行，留空则回退旧版主动消除。"
            )
        )

        policy_form = self._form()
        self._guard_clear_before_kill_check = self._check(
            "击杀前先执行消除流程", False
        )
        policy_form.addRow(self._guard_clear_before_kill_check, full=True)
        self._guard_clear_post_clear_combo = QtWidgets.QComboBox()
        self._guard_clear_post_clear_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        for text, value in (
            ("继承", ""),
            ("优先击杀", "kill_priority"),
            ("规避", "evade"),
            ("停手", "alert_pause"),
        ):
            self._guard_clear_post_clear_combo.addItem(text, value)
        policy_form.addRow(
            "消除后策略", self._guard_clear_post_clear_combo, full=True
        )
        self._guard_clear_retry_cooldown_spin = self._spin(
            15.0, 0.0, 600.0, 0.5, 1
        )
        self._guard_clear_retry_cooldown_spin.setToolTip(
            "clear_steps 失败/超时后，同一 guard_key 在冷却期内不再重复启动消除流程"
        )
        self._guard_clear_retry_cooldown_spin.valueChanged.connect(
            self._on_guard_clear_editor_changed
        )
        policy_form.addRow(
            "失败重试冷却（秒）",
            self._guard_clear_retry_cooldown_spin,
            full=True,
        )
        flow_layout.addLayout(policy_form)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(SPACE_SM)
        preset_label = QtWidgets.QLabel("预设模板")
        preset_label.setMinimumWidth(56)
        preset_row.addWidget(preset_label)
        self._guard_clear_preset_combo = QtWidgets.QComboBox()
        self._guard_clear_preset_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self._guard_clear_preset_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self._guard_clear_preset_combo.setMinimumContentsLength(10)
        for text, value, tooltip in (
            (
                "无流程",
                "none",
                "清空当前规则的消除步骤（保留 clear_before_kill 复选框设置）。",
            ),
            (
                "点击模板 → 按键确认",
                "click_confirm",
                "预设 2 步：点击模板 → 按键确认。适用于点击交互物后再按确认键的流程。",
            ),
            (
                "走到目标 → 丢物 → 攻击至消失",
                "full_clear",
                "预设 6 步：走到目标 → 按键打开背包 → 点击页签 → 拖拽丢物 → 按键关闭背包 → 攻击至消失。"
                "可按需追加 wait_template 等待目标出现。",
            ),
        ):
            self._guard_clear_preset_combo.addItem(text, value)
            idx = self._guard_clear_preset_combo.count() - 1
            self._guard_clear_preset_combo.setItemData(
                idx, tooltip, QtCore.Qt.ToolTipRole
            )
        preset_row.addWidget(self._guard_clear_preset_combo, 1)
        self._guard_clear_preset_button = self._save_button(
            self._apply_guard_clear_preset, "应用预设", "secondary"
        )
        self._guard_clear_preset_button.setMinimumWidth(84)
        preset_row.addWidget(self._guard_clear_preset_button)
        flow_layout.addLayout(preset_row)
        self._guard_clear_preset_desc_label = self._hint(
            "选择预设后点击「应用预设」，只写入当前选中规则的 clear_steps。"
        )
        flow_layout.addWidget(self._guard_clear_preset_desc_label)
        self._guard_clear_preset_combo.currentIndexChanged.connect(
            self._on_guard_clear_preset_changed
        )

        test_row = QtWidgets.QHBoxLayout()
        test_row.setSpacing(SPACE_SM)
        test_row.addWidget(
            self._hint("测试将按当前步骤在游戏内执行（无需先保存）"), 1
        )
        self._guard_clear_test_button = self._save_button(
            self._test_guard_clear_steps, "测试步骤流程", "secondary"
        )
        self._guard_clear_test_btn = self._guard_clear_test_button
        self._guard_clear_test_button.setMinimumWidth(112)
        self._guard_clear_test_button.setToolTip(
            "直接按当前界面的步骤在游戏内执行一次（无需先保存）。"
            "执行期间暂停、急停、人工接管或 Safety 抢权会立即中断。"
        )
        test_row.addWidget(self._guard_clear_test_button)
        flow_layout.addLayout(test_row)

        self._guard_clear_steps_table = QtWidgets.QTableWidget(0, 4)
        self._guard_clear_table = self._guard_clear_steps_table
        self._guard_clear_steps_table.setHorizontalHeaderLabels(
            ["顺序", "类型", "参数摘要", "超时(s)"]
        )
        self._guard_clear_steps_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self._guard_clear_steps_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self._guard_clear_steps_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self._guard_clear_steps_table.setAlternatingRowColors(True)
        header = self._guard_clear_steps_table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        self._guard_clear_steps_table.setMinimumHeight(120)
        self._polish_table(self._guard_clear_steps_table)
        self._guard_clear_steps_table.currentCellChanged.connect(
            self._on_guard_clear_step_selected
        )
        flow_layout.addWidget(self._guard_clear_steps_table)

        step_types = (
            "move_to",
            "press_key",
            "wait_template",
            "click_template",
            "drag_item_drop",
            "attack_until_gone",
            "wait",
        )

        add_row = QtWidgets.QHBoxLayout()
        add_row.setSpacing(SPACE_SM)
        add_label = QtWidgets.QLabel("新增步骤类型")
        add_label.setMinimumWidth(72)
        add_row.addWidget(add_label)
        self._guard_clear_add_type_combo = QtWidgets.QComboBox()
        self._guard_clear_add_type_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        for step_type in step_types:
            self._guard_clear_add_type_combo.addItem(
                active_clear_phase_label(step_type), step_type
            )
        add_row.addWidget(self._guard_clear_add_type_combo, 1)
        self._guard_clear_add_button = self._save_button(
            self._add_guard_clear_step, "+ 添加步骤", "secondary"
        )
        self._guard_clear_add_button.setMinimumWidth(92)
        add_row.addWidget(self._guard_clear_add_button)
        flow_layout.addLayout(add_row)

        type_row = QtWidgets.QHBoxLayout()
        type_row.setSpacing(SPACE_SM)
        selected_label = QtWidgets.QLabel("选中步骤类型")
        selected_label.setMinimumWidth(72)
        type_row.addWidget(selected_label)
        self._guard_clear_step_type_combo = QtWidgets.QComboBox()
        self._guard_clear_step_type_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        for step_type in step_types:
            self._guard_clear_step_type_combo.addItem(
                active_clear_phase_label(step_type), step_type
            )
        self._guard_clear_step_type_combo.setEnabled(False)
        self._guard_clear_step_type_combo.currentIndexChanged.connect(
            self._on_guard_clear_step_type_changed
        )
        type_row.addWidget(self._guard_clear_step_type_combo, 1)
        flow_layout.addLayout(type_row)

        step_buttons = QtWidgets.QHBoxLayout()
        step_buttons.setSpacing(SPACE_SM)
        step_buttons.addStretch(1)
        self._guard_clear_up_button = self._save_button(
            lambda: self._move_guard_clear_step(-1), "上移", "ghost"
        )
        self._guard_clear_down_button = self._save_button(
            lambda: self._move_guard_clear_step(1), "下移", "ghost"
        )
        self._guard_clear_delete_button = self._save_button(
            self._delete_guard_clear_step, "删除步骤", "ghostDanger"
        )
        self._guard_clear_up_button.setMinimumWidth(64)
        self._guard_clear_down_button.setMinimumWidth(64)
        self._guard_clear_delete_button.setMinimumWidth(88)
        step_buttons.addWidget(self._guard_clear_up_button)
        step_buttons.addWidget(self._guard_clear_down_button)
        step_buttons.addWidget(self._guard_clear_delete_button)
        flow_layout.addLayout(step_buttons)

        self._guard_clear_editor_stack = QtWidgets.QStackedWidget()
        self._guard_clear_editor_stack.setMinimumHeight(230)
        blank = QtWidgets.QLabel("请选择或添加一个步骤后编辑参数")
        blank.setAlignment(QtCore.Qt.AlignCenter)
        blank.setStyleSheet(f"color:{_MUTED};")
        self._guard_clear_editor_stack.addWidget(blank)
        self._guard_clear_page_controls: dict[str, dict[str, QtWidgets.QWidget]] = {}
        self._guard_clear_step_pages: dict[str, int] = {}
        self._build_guard_clear_editor_pages()
        self._guard_clear_editor_stack.setEnabled(False)
        flow_layout.addWidget(self._guard_clear_editor_stack)
        parent_layout.addWidget(flow)

        self._guard_clear_before_kill_check.toggled.connect(
            self._on_guard_clear_editor_changed
        )
        self._guard_clear_post_clear_combo.currentIndexChanged.connect(
            self._on_guard_clear_editor_changed
        )
        self._on_guard_clear_preset_changed()

    def _build_guard_clear_editor_pages(self) -> None:
        stack = self._guard_clear_editor_stack
        pages = self._guard_clear_page_controls
        indices = self._guard_clear_step_pages

        def make_page(step_type: str):
            page = QtWidgets.QWidget()
            form = self._form()
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.addLayout(form)
            stack.addWidget(page)
            indices[step_type] = stack.indexOf(page)
            controls: dict[str, QtWidgets.QWidget] = {}
            pages[step_type] = controls
            return form, controls

        def add_template_row(form, controls, key: str, caption: str):
            edit = self._line()
            edit.setMinimumHeight(30)
            edit.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
            )
            pick = self._save_button(
                lambda _checked=False, line=edit: self._pick_clear_template_path(line),
                "选择图片...",
                "secondary",
            )
            pick.setMinimumWidth(92)
            pick.setMaximumWidth(104)
            clear = self._save_button(
                lambda _checked=False, line=edit: line.setText(""),
                "清空",
                "ghost",
            )
            clear.setMinimumWidth(52)
            clear.setMaximumWidth(60)
            container = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(container)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(SPACE_SM)
            row.addWidget(edit, 1)
            row.addWidget(pick)
            row.addWidget(clear)
            form.addRow(caption, container, full=True)
            controls[key] = edit
            edit.textChanged.connect(self._on_guard_clear_editor_changed)
            return edit

        def add_timeout(form, controls, default: float, *, key="timeout_sec", caption="超时（秒）"):
            spin = self._spin(default, 0.1, 600.0, 0.1, 2)
            spin.valueChanged.connect(self._on_guard_clear_editor_changed)
            form.addRow(caption, spin)
            controls[key] = spin
            return spin

        # move_to
        form, controls = make_page("move_to")
        map_edit = self._line()
        map_edit.setPlaceholderText("地图 ID，例如 100000000")
        map_edit.textChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("地图 ID", map_edit)
        controls["map_id"] = map_edit
        plat_edit = self._line()
        plat_edit.setPlaceholderText("平台 ID；留空表示不限平台（需校验 Y 容差）")
        plat_edit.textChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("目标平台 ID", plat_edit)
        controls["target_plat_id"] = plat_edit
        tx = self._spin(0.0, -100000.0, 100000.0, 1.0, 2)
        ty = self._spin(0.0, -100000.0, 100000.0, 1.0, 2)
        tol = self._spin(25.0, 0.0, 500.0, 1.0, 2)
        tx.valueChanged.connect(self._on_guard_clear_editor_changed)
        ty.valueChanged.connect(self._on_guard_clear_editor_changed)
        tol.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("目标 X", tx)
        form.addRow("目标 Y", ty)
        form.addRow("到达容差（px）", tol)
        controls["target_x"] = tx
        controls["target_y"] = ty
        controls["arrive_tol_px"] = tol
        settle_sec = self._spin(0.25, 0.0, 10.0, 0.05, 2)
        settle_vx = self._spin(15.0, 0.0, 1000.0, 1.0, 1)
        settle_vy = self._spin(25.0, 0.0, 1000.0, 1.0, 1)
        settle_sec.valueChanged.connect(self._on_guard_clear_editor_changed)
        settle_vx.valueChanged.connect(self._on_guard_clear_editor_changed)
        settle_vy.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("停稳确认（秒）", settle_sec)
        form.addRow("停稳水平速度≤（px/s）", settle_vx)
        form.addRow("停稳垂直速度≤（px/s）", settle_vy)
        controls["settle_sec"] = settle_sec
        controls["settle_vx_px"] = settle_vx
        controls["settle_vy_px"] = settle_vy
        add_timeout(form, controls, 10.0)
        self._guard_clear_fill_current_button = self._save_button(
            self._fill_guard_clear_move_to_current,
            "填入当前角色坐标",
            "secondary",
        )
        form.addRow("", self._guard_clear_fill_current_button, full=True)

        # press_key
        form, controls = make_page("press_key")
        key_edit = self._line()
        key_edit.setPlaceholderText("单键，例如 a / i / enter")
        key_edit.textChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("按键", key_edit)
        controls["key"] = key_edit
        press = self._spin(0.08, 0.001, 10.0, 0.01, 3)
        gap = self._spin(0.25, 0.0, 10.0, 0.01, 2)
        press.valueChanged.connect(self._on_guard_clear_editor_changed)
        gap.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("按住（秒）", press)
        form.addRow("间隔（秒）", gap)
        controls["press_sec"] = press
        controls["gap_sec"] = gap
        add_timeout(form, controls, 2.0)

        # wait_template
        form, controls = make_page("wait_template")
        add_template_row(form, controls, "template_path", "等待模板")
        threshold = self._spin(0.75, 0.0, 1.0, 0.01, 2)
        threshold.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("匹配阈值", threshold)
        controls["threshold"] = threshold
        add_timeout(form, controls, 3.0)

        # click_template
        form, controls = make_page("click_template")
        add_template_row(form, controls, "template_path", "点击模板")
        threshold = self._spin(0.75, 0.0, 1.0, 0.01, 2)
        threshold.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("匹配阈值", threshold)
        controls["threshold"] = threshold
        button_combo = QtWidgets.QComboBox()
        button_combo.addItem("左键", "left")
        button_combo.addItem("右键", "right")
        button_combo.currentIndexChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("鼠标按键", button_combo)
        controls["button"] = button_combo
        count = self._int_spin(1, 1, 100)
        count.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("点击次数", count)
        controls["count"] = count
        offset = self._line()
        offset.setPlaceholderText("dx,dy（可选，相对模板中心像素偏移）")
        offset.textChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("点击偏移", offset)
        controls["offset"] = offset
        add_timeout(form, controls, 3.0)

        # drag_item_drop
        form, controls = make_page("drag_item_drop")
        add_template_row(form, controls, "item_template", "物品模板")
        threshold = self._spin(0.75, 0.0, 1.0, 0.01, 2)
        threshold.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("匹配阈值", threshold)
        controls["threshold"] = threshold
        drag_dx = self._spin(160.0, -4095.0, 4095.0, 1.0, 1)
        drag_dy = self._spin(0.0, -4095.0, 4095.0, 1.0, 1)
        drag_dx.valueChanged.connect(self._on_guard_clear_editor_changed)
        drag_dy.valueChanged.connect(self._on_guard_clear_editor_changed)
        drag_dx.setToolTip("点击物品后，鼠标从物品位置水平移动的像素距离（正值向右）")
        drag_dy.setToolTip("点击物品后，鼠标从物品位置垂直移动的像素距离（正值向下）")
        form.addRow("水平移动距离（px）", drag_dx)
        form.addRow("垂直移动距离（px）", drag_dy)
        controls["drag_dx"] = drag_dx
        controls["drag_dy"] = drag_dy
        popup_delay = self._spin(0.10, 0.0, 5.0, 0.01, 2)
        popup_delay.valueChanged.connect(self._on_guard_clear_editor_changed)
        popup_delay.setToolTip("第二次点击后等待数量弹窗出现的时长（不识别弹窗模板时使用）")
        form.addRow("弹窗输入延迟（秒）", popup_delay)
        controls["popup_delay_sec"] = popup_delay
        add_template_row(
            form,
            controls,
            "quantity_popup_template",
            "数量弹窗模板（可选）",
        )
        drop_count = self._int_spin(1, 1, 999)
        drop_count.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("丢弃数量", drop_count)
        controls["drop_count"] = drop_count
        confirm = self._line()
        confirm.setPlaceholderText("例如 enter")
        confirm.textChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("弹窗确认键", confirm)
        controls["confirm_key"] = confirm
        add_timeout(form, controls, 5.0)

        # attack_until_gone
        form, controls = make_page("attack_until_gone")
        attack_key = self._line()
        attack_key.setPlaceholderText("例如 a")
        attack_key.textChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("攻击键", attack_key)
        controls["attack_key"] = attack_key
        add_template_row(form, controls, "target_template", "目标模板（可选）")
        threshold = self._spin(0.75, 0.0, 1.0, 0.01, 2)
        threshold.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("匹配阈值", threshold)
        controls["threshold"] = threshold
        missing = self._int_spin(4, 1, 120)
        missing.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("连续消失确认帧数", missing)
        controls["missing_frames"] = missing
        missing_sec = self._spin(0.8, 0.0, 60.0, 0.1, 2)
        missing_sec.valueChanged.connect(self._on_guard_clear_editor_changed)
        missing_sec.setToolTip(
            "目标模板消失需持续超过该时长才停手，避免攻击特效短暂遮挡导致提前结束"
        )
        form.addRow("消失确认时长（秒）", missing_sec)
        controls["missing_confirm_sec"] = missing_sec
        timeout_action = QtWidgets.QComboBox()
        timeout_action.addItem("失败并进入冷却", "fail")
        timeout_action.addItem("超时移交后置策略", "handover")
        timeout_action.currentIndexChanged.connect(
            self._on_guard_clear_editor_changed
        )
        form.addRow("步骤超时动作", timeout_action)
        controls["on_timeout"] = timeout_action
        press = self._spin(0.08, 0.001, 10.0, 0.01, 3)
        gap = self._spin(0.25, 0.0, 10.0, 0.01, 2)
        press.valueChanged.connect(self._on_guard_clear_editor_changed)
        gap.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("按住（秒）", press)
        form.addRow("间隔（秒）", gap)
        controls["press_sec"] = press
        controls["gap_sec"] = gap
        add_timeout(form, controls, 4.0)

        # wait
        form, controls = make_page("wait")
        duration = self._spin(1.0, 0.0, 600.0, 0.1, 2)
        duration.valueChanged.connect(self._on_guard_clear_editor_changed)
        form.addRow("持续时间（秒）", duration)
        controls["duration_sec"] = duration

        # 统一清内部控件高度/横向伸缩，避免不同步骤表单选项大小不一。
        for page_controls in pages.values():
            for widget in page_controls.values():
                if isinstance(
                    widget,
                    (
                        QtWidgets.QLineEdit,
                        QtWidgets.QComboBox,
                        QtWidgets.QSpinBox,
                        QtWidgets.QDoubleSpinBox,
                    ),
                ):
                    widget.setMinimumHeight(30)
                if isinstance(widget, (QtWidgets.QLineEdit, QtWidgets.QComboBox)):
                    widget.setSizePolicy(
                        QtWidgets.QSizePolicy.Expanding,
                        QtWidgets.QSizePolicy.Fixed,
                    )

    def _current_guard_rule_meta(self) -> dict[str, Any] | None:
        row = self._guard_detail_row
        if 0 <= row < len(self._guard_rule_meta):
            return self._guard_rule_meta[row]
        return None

    def _current_guard_clear_steps(self) -> list[dict[str, Any]] | None:
        meta = self._current_guard_rule_meta()
        if meta is None:
            return None
        steps = meta.setdefault("clear_steps", [])
        if not isinstance(steps, list):
            steps = [dict(step) for step in (steps or ()) if isinstance(step, dict)]
            meta["clear_steps"] = steps
        return steps

    @staticmethod
    def _guard_clear_float_text(value: float) -> str:
        try:
            return f"{float(value):g}"
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _guard_clear_pair_text(value: Any) -> str:
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                return f"{float(value[0]):g}, {float(value[1]):g}"
            except (TypeError, ValueError):
                return ""
        return ""

    @staticmethod
    def _guard_clear_parse_pair(text: str) -> list[float]:
        raw = str(text or "").replace("，", ",").strip()
        if not raw:
            return []
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if len(parts) != 2:
            raise ValueError(f"偏移必须是 dx,dy 两个数字: {text!r}")
        try:
            return [float(parts[0]), float(parts[1])]
        except ValueError as exc:
            raise ValueError(f"偏移必须是数字: {text!r}") from exc

    def _refresh_guard_clear_steps_table(self, select_index: int | None = None) -> None:
        table = self._guard_clear_steps_table
        steps = self._current_guard_clear_steps() or []
        if select_index is None:
            select_index = self._guard_clear_step_index
        self._guard_clear_loading = True
        try:
            table.blockSignals(True)
            table.setRowCount(len(steps))
            for row, step in enumerate(steps):
                order = QtWidgets.QTableWidgetItem(str(row + 1))
                type_item = QtWidgets.QTableWidgetItem(
                    active_clear_phase_label(str(step.get("type") or ""))
                )
                type_item.setToolTip(str(step.get("type") or ""))
                summary_item = QtWidgets.QTableWidgetItem(
                    self._guard_clear_step_summary(step)
                )
                timeout_value = step.get(
                    "duration_sec" if step.get("type") == "wait" else "timeout_sec",
                    0.0,
                )
                timeout_item = QtWidgets.QTableWidgetItem(
                    self._guard_clear_float_text(timeout_value)
                )
                for column, item in enumerate(
                    (order, type_item, summary_item, timeout_item)
                ):
                    item.setTextAlignment(QtCore.Qt.AlignCenter)
                    table.setItem(row, column, item)
            if not steps:
                self._guard_clear_step_index = -1
                table.clearSelection()
                table.blockSignals(False)
            else:
                selected = max(0, min(len(steps) - 1, int(select_index)))
                self._guard_clear_step_index = selected
                table.setCurrentCell(selected, 0)
                table.selectRow(selected)
                table.blockSignals(False)
        finally:
            self._guard_clear_loading = False
        if not steps:
            self._guard_clear_editor_stack.setEnabled(False)
            self._guard_clear_editor_stack.setCurrentIndex(0)
            self._guard_clear_step_type_combo.setEnabled(False)
            return
        self._load_guard_clear_step_editor(self._guard_clear_step_index)

    @staticmethod
    def _guard_clear_step_summary(step: dict[str, Any]) -> str:
        stype = str(step.get("type") or "")

        def _base(path_value: Any) -> str:
            text = str(path_value or "").strip()
            return Path(text).name if text else "未配置模板"

        if stype == "move_to":
            targets = step.get("targets_by_map") or {}
            parts: list[str] = []
            if isinstance(targets, dict):
                for map_key, target in list(targets.items())[:2]:
                    if not isinstance(target, dict):
                        continue
                    plat = target.get("target_plat_id")
                    plat_text = "不限平台" if plat is None else f"P{plat}"
                    parts.append(
                        f"地图 {map_key} {plat_text} "
                        f"x={ControlPanel._guard_clear_float_text(target.get('target_x', 0))} "
                        f"y={ControlPanel._guard_clear_float_text(target.get('target_y', 0))} "
                        f"容差{ControlPanel._guard_clear_float_text(target.get('arrive_tol_px', 25))} "
                        f"停稳{ControlPanel._guard_clear_float_text(step.get('settle_sec', 0.25))}s"
                    )
            return "；".join(parts) or "未配置目标地图"
        if stype == "press_key":
            return (
                f"按键 {step.get('key', '')} "
                f"按住{ControlPanel._guard_clear_float_text(step.get('press_sec', 0.08))}s "
                f"间隔{ControlPanel._guard_clear_float_text(step.get('gap_sec', 0.25))}s"
            )
        if stype == "wait_template":
            return (
                f"模板 {_base(step.get('template_path'))} "
                f"阈值{ControlPanel._guard_clear_float_text(step.get('threshold', 0.75))}"
            )
        if stype == "click_template":
            return (
                f"模板 {_base(step.get('template_path'))} "
                f"{step.get('button', 'left')} x{int(step.get('count', 1) or 1)} "
                f"阈值{ControlPanel._guard_clear_float_text(step.get('threshold', 0.75))}"
            )
        if stype == "drag_item_drop":
            return (
                f"物品 {_base(step.get('item_template'))} "
                f"移动({ControlPanel._guard_clear_float_text(step.get('drag_dx', 0.0))},"
                f"{ControlPanel._guard_clear_float_text(step.get('drag_dy', 0.0))})px "
                f"数量{int(step.get('drop_count', 1) or 1)} 确认{step.get('confirm_key', 'enter')}"
            )
        if stype == "attack_until_gone":
            target = str(step.get("target_template") or "").strip()
            target_text = _base(target) if target else "无目标模板"
            return (
                f"攻击 {step.get('attack_key', '')} {target_text} "
                f"消失{int(step.get('missing_frames', 4) or 4)}帧"
            )
        if stype == "wait":
            return f"持续 {ControlPanel._guard_clear_float_text(step.get('duration_sec', 0))}s"
        return stype

    def _load_guard_clear_step_editor(self, index: int) -> None:
        steps = self._current_guard_clear_steps() or []
        if index < 0 or index >= len(steps):
            self._guard_clear_editor_stack.setEnabled(False)
            self._guard_clear_editor_stack.setCurrentIndex(0)
            self._guard_clear_step_type_combo.setEnabled(False)
            return
        step = steps[index]
        stype = str(step.get("type") or "")
        page_index = self._guard_clear_step_pages.get(stype)
        controls = self._guard_clear_page_controls.get(stype) or {}
        if page_index is None or not controls:
            self._guard_clear_editor_stack.setEnabled(False)
            self._guard_clear_editor_stack.setCurrentIndex(0)
            self._guard_clear_step_type_combo.setEnabled(False)
            return
        self._guard_clear_loading = True
        try:
            for widget in controls.values():
                widget.blockSignals(True)
            if stype == "move_to":
                targets = step.get("targets_by_map") or {}
                if not isinstance(targets, dict):
                    targets = {}
                map_id = getattr(self, "_map_id", None)
                chosen_key = ""
                if map_id is not None and str(map_id) in targets:
                    chosen_key = str(map_id)
                elif targets:
                    chosen_key = str(next(iter(targets.keys())))
                target = targets.get(chosen_key) if chosen_key else {}
                if not isinstance(target, dict):
                    target = {}
                controls["map_id"].setText(chosen_key)
                plat_raw = target.get("target_plat_id")
                controls["target_plat_id"].setText(
                    "" if plat_raw is None else str(plat_raw)
                )
                controls["target_x"].setValue(
                    _as_float(target.get("target_x", 0.0), 0.0)
                )
                controls["target_y"].setValue(
                    _as_float(target.get("target_y", 0.0), 0.0)
                )
                controls["arrive_tol_px"].setValue(
                    _as_float(target.get("arrive_tol_px", 25.0), 25.0)
                )
                controls["settle_sec"].setValue(
                    _as_float(step.get("settle_sec", 0.25), 0.25)
                )
                controls["settle_vx_px"].setValue(
                    _as_float(step.get("settle_vx_px", 15.0), 15.0)
                )
                controls["settle_vy_px"].setValue(
                    _as_float(step.get("settle_vy_px", 25.0), 25.0)
                )
            elif stype == "press_key":
                controls["key"].setText(str(step.get("key") or ""))
                controls["press_sec"].setValue(
                    _as_float(step.get("press_sec", 0.08), 0.08)
                )
                controls["gap_sec"].setValue(
                    _as_float(step.get("gap_sec", 0.25), 0.25)
                )
            elif stype == "wait_template":
                controls["template_path"].setText(
                    str(step.get("template_path") or "")
                )
                controls["threshold"].setValue(
                    _as_float(step.get("threshold", 0.75), 0.75)
                )
            elif stype == "click_template":
                controls["template_path"].setText(
                    str(step.get("template_path") or "")
                )
                controls["threshold"].setValue(
                    _as_float(step.get("threshold", 0.75), 0.75)
                )
                button_value = str(step.get("button", "left") or "left")
                idx = controls["button"].findData(button_value)
                controls["button"].setCurrentIndex(max(0, idx))
                controls["count"].setValue(
                    max(1, _as_int(step.get("count", 1), 1))
                )
                controls["offset"].setText(
                    self._guard_clear_pair_text(step.get("offset"))
                )
            elif stype == "drag_item_drop":
                controls["item_template"].setText(
                    str(step.get("item_template") or "")
                )
                controls["threshold"].setValue(
                    _as_float(step.get("threshold", 0.75), 0.75)
                )
                controls["drag_dx"].setValue(
                    _as_float(step.get("drag_dx", 0.0), 0.0)
                )
                controls["drag_dy"].setValue(
                    _as_float(step.get("drag_dy", 0.0), 0.0)
                )
                controls["popup_delay_sec"].setValue(
                    _as_float(step.get("popup_delay_sec", 0.10), 0.10)
                )
                controls["quantity_popup_template"].setText(
                    str(step.get("quantity_popup_template") or "")
                )
                controls["drop_count"].setValue(
                    max(1, _as_int(step.get("drop_count", 1), 1))
                )
                controls["confirm_key"].setText(
                    str(step.get("confirm_key") or "enter")
                )
            elif stype == "attack_until_gone":
                controls["attack_key"].setText(
                    str(step.get("attack_key") or "")
                )
                controls["target_template"].setText(
                    str(step.get("target_template") or "")
                )
                controls["threshold"].setValue(
                    _as_float(step.get("threshold", 0.75), 0.75)
                )
                controls["missing_frames"].setValue(
                    max(1, _as_int(step.get("missing_frames", 4), 4))
                )
                controls["missing_confirm_sec"].setValue(
                    _as_float(step.get("missing_confirm_sec", 0.8), 0.8)
                )
                timeout_idx = controls["on_timeout"].findData(
                    str(step.get("on_timeout", "fail") or "fail")
                )
                controls["on_timeout"].setCurrentIndex(max(0, timeout_idx))
                controls["press_sec"].setValue(
                    _as_float(step.get("press_sec", 0.08), 0.08)
                )
                controls["gap_sec"].setValue(
                    _as_float(step.get("gap_sec", 0.25), 0.25)
                )
            elif stype == "wait":
                controls["duration_sec"].setValue(
                    _as_float(step.get("duration_sec", 1.0), 1.0)
                )
            if "timeout_sec" in controls:
                default_timeout = 10.0 if stype == "move_to" else 3.0
                controls["timeout_sec"].setValue(
                    _as_float(
                        step.get("timeout_sec", default_timeout),
                        default_timeout,
                    )
                )
            type_combo = self._guard_clear_step_type_combo
            type_combo.blockSignals(True)
            type_idx = type_combo.findData(stype)
            type_combo.setCurrentIndex(max(0, type_idx))
            type_combo.blockSignals(False)
        finally:
            for widget in controls.values():
                widget.blockSignals(False)
            self._guard_clear_loading = False
        self._guard_clear_editor_stack.setEnabled(True)
        self._guard_clear_editor_stack.setCurrentIndex(page_index)
        self._guard_clear_step_type_combo.setEnabled(True)

    def _sync_guard_clear_editor_to_model(self) -> None:
        if self._guard_clear_loading:
            return
        steps = self._current_guard_clear_steps()
        if steps is None:
            return
        index = self._guard_clear_step_index
        if index < 0 or index >= len(steps):
            return
        step = steps[index]
        stype = str(step.get("type") or "")
        controls = self._guard_clear_page_controls.get(stype) or {}
        if not controls:
            return
        self._guard_clear_editor_error = ""
        try:
            if stype == "move_to":
                map_key = str(controls["map_id"].text() or "").strip()
                plat_text = str(controls["target_plat_id"].text() or "").strip()
                if plat_text:
                    target_plat_id: int | None = int(float(plat_text))
                else:
                    target_plat_id = None
                targets = step.get("targets_by_map")
                if not isinstance(targets, dict):
                    targets = {}
                if map_key:
                    targets[map_key] = {
                        "target_plat_id": target_plat_id,
                        "target_x": float(controls["target_x"].value()),
                        "target_y": float(controls["target_y"].value()),
                        "arrive_tol_px": float(controls["arrive_tol_px"].value()),
                    }
                elif not targets:
                    map_key = str(getattr(self, "_map_id", "") or "")
                    if map_key:
                        targets[map_key] = {
                            "target_plat_id": target_plat_id,
                            "target_x": float(controls["target_x"].value()),
                            "target_y": float(controls["target_y"].value()),
                            "arrive_tol_px": float(controls["arrive_tol_px"].value()),
                        }
                step["targets_by_map"] = targets
                step["settle_sec"] = float(controls["settle_sec"].value())
                step["settle_vx_px"] = float(controls["settle_vx_px"].value())
                step["settle_vy_px"] = float(controls["settle_vy_px"].value())
            elif stype == "press_key":
                step["key"] = str(controls["key"].text() or "").strip().lower()
                step["press_sec"] = float(controls["press_sec"].value())
                step["gap_sec"] = float(controls["gap_sec"].value())
            elif stype == "wait_template":
                step["template_path"] = str(
                    controls["template_path"].text() or ""
                ).strip()
                step["threshold"] = float(controls["threshold"].value())
            elif stype == "click_template":
                step["template_path"] = str(
                    controls["template_path"].text() or ""
                ).strip()
                step["threshold"] = float(controls["threshold"].value())
                step["button"] = str(
                    controls["button"].currentData() or "left"
                )
                step["count"] = int(controls["count"].value())
                step["offset"] = self._guard_clear_parse_pair(
                    controls["offset"].text()
                )
            elif stype == "drag_item_drop":
                step["item_template"] = str(
                    controls["item_template"].text() or ""
                ).strip()
                step["threshold"] = float(controls["threshold"].value())
                step["drag_dx"] = float(controls["drag_dx"].value())
                step["drag_dy"] = float(controls["drag_dy"].value())
                step["popup_delay_sec"] = float(
                    controls["popup_delay_sec"].value()
                )
                step["quantity_popup_template"] = str(
                    controls["quantity_popup_template"].text() or ""
                ).strip()
                step["drop_count"] = int(controls["drop_count"].value())
                step["confirm_key"] = str(
                    controls["confirm_key"].text() or ""
                ).strip().lower()
            elif stype == "attack_until_gone":
                step["attack_key"] = str(
                    controls["attack_key"].text() or ""
                ).strip().lower()
                step["target_template"] = str(
                    controls["target_template"].text() or ""
                ).strip()
                step["threshold"] = float(controls["threshold"].value())
                step["missing_frames"] = int(controls["missing_frames"].value())
                step["missing_confirm_sec"] = float(
                    controls["missing_confirm_sec"].value()
                )
                step["on_timeout"] = str(
                    controls["on_timeout"].currentData() or "fail"
                )
                step["press_sec"] = float(controls["press_sec"].value())
                step["gap_sec"] = float(controls["gap_sec"].value())
            elif stype == "wait":
                step["duration_sec"] = float(controls["duration_sec"].value())
            if "timeout_sec" in controls:
                step["timeout_sec"] = float(controls["timeout_sec"].value())
        except ValueError as exc:
            # 偏移/平台等文本暂不合法时保留原值，保存时会拦截并提示错误。
            self._guard_clear_editor_error = str(exc)
            return

    @staticmethod
    def _guard_clear_step_default(step_type: str) -> dict[str, Any]:
        if step_type == "move_to":
            return {
                "type": "move_to",
                "timeout_sec": 10.0,
                "targets_by_map": {},
                "settle_sec": 0.25,
                "settle_vx_px": 15.0,
                "settle_vy_px": 25.0,
            }
        if step_type == "wait_template":
            return {
                "type": "wait_template",
                "timeout_sec": 3.0,
                "template_path": "",
                "threshold": 0.75,
            }
        if step_type == "click_template":
            return {
                "type": "click_template",
                "timeout_sec": 3.0,
                "template_path": "",
                "threshold": 0.75,
                "button": "left",
                "count": 1,
                "offset": [],
            }
        if step_type == "drag_item_drop":
            return {
                "type": "drag_item_drop",
                "timeout_sec": 5.0,
                "item_template": "",
                "threshold": 0.75,
                "drop_mode": "drag",
                "drop_norm_x": 0.5,
                "drop_norm_y": 0.5,
                "drop_offset": [],
                "drag_dx": 160.0,
                "drag_dy": 0.0,
                "popup_delay_sec": 0.10,
                "quantity_popup_template": "",
                "drop_count": 1,
                "confirm_key": "enter",
            }
        if step_type == "attack_until_gone":
            return {
                "type": "attack_until_gone",
                "timeout_sec": 4.0,
                "attack_key": "a",
                "target_template": "",
                "threshold": 0.75,
                "missing_frames": 4,
                "missing_confirm_sec": 0.8,
                "on_timeout": "fail",
                "press_sec": 0.08,
                "gap_sec": 0.25,
            }
        if step_type == "wait":
            return {"type": "wait", "duration_sec": 1.0}
        return {
            "type": "press_key",
            "timeout_sec": 2.0,
            "key": "a",
            "press_sec": 0.08,
            "gap_sec": 0.25,
        }

    def _on_guard_clear_step_type_changed(self, *_args) -> None:
        if self._guard_clear_loading:
            return
        steps = self._current_guard_clear_steps()
        if steps is None:
            return
        index = self._guard_clear_step_index
        if index < 0 or index >= len(steps):
            return
        new_type = str(
            self._guard_clear_step_type_combo.currentData() or ""
        )
        if not new_type:
            return
        current_type = str(steps[index].get("type") or "")
        if new_type == current_type:
            return
        self._guard_clear_editor_error = ""
        steps[index] = self._guard_clear_step_default(new_type)
        self._refresh_guard_clear_steps_table(index)
        self._status(
            f"步骤 {index + 1} 已切换类型为 {active_clear_phase_label(new_type)}",
            _OK,
        )

    def _on_guard_clear_editor_changed(self, *_args) -> None:
        if self._guard_clear_loading:
            return
        meta = self._current_guard_rule_meta()
        if meta is not None:
            meta["clear_before_kill"] = bool(
                self._guard_clear_before_kill_check.isChecked()
            )
            meta["post_clear_strategy"] = str(
                self._guard_clear_post_clear_combo.currentData() or ""
            )
            if hasattr(self, "_guard_clear_retry_cooldown_spin"):
                meta["active_clear_retry_cooldown_sec"] = float(
                    self._guard_clear_retry_cooldown_spin.value()
                )
        self._sync_guard_clear_editor_to_model()
        table = self._guard_clear_steps_table
        index = self._guard_clear_step_index
        steps = self._current_guard_clear_steps() or []
        if 0 <= index < len(steps) and 0 <= index < table.rowCount():
            step = steps[index]
            summary_item = table.item(index, 2)
            if summary_item is not None:
                summary_item.setText(self._guard_clear_step_summary(step))
            timeout_item = table.item(index, 3)
            if timeout_item is not None:
                timeout_value = step.get(
                    "duration_sec"
                    if step.get("type") == "wait"
                    else "timeout_sec",
                    0.0,
                )
                timeout_item.setText(
                    self._guard_clear_float_text(timeout_value)
                )

    def _on_guard_clear_step_selected(
        self, current_row: int, *_args
    ) -> None:
        if self._guard_clear_loading:
            return
        if current_row < 0 or current_row >= len(
            self._current_guard_clear_steps() or []
        ):
            self._guard_clear_step_index = -1
            self._guard_clear_editor_stack.setEnabled(False)
            self._guard_clear_editor_stack.setCurrentIndex(0)
            return
        self._sync_guard_clear_editor_to_model()
        self._guard_clear_step_index = int(current_row)
        self._load_guard_clear_step_editor(int(current_row))

    def _pick_clear_template_path(self, target_line: QtWidgets.QLineEdit) -> None:
        project_root = Path(__file__).resolve().parent.parent
        start_dir = project_root / "assets" / "templates" / "guard"
        path, _selected = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择步骤模板图片",
            str(start_dir if start_dir.exists() else project_root),
            "图片 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        chosen = Path(path)
        try:
            display = chosen.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            display = str(chosen)
        target_line.setText(display)
        self._status("已选择步骤模板图片（保存后生效）", _OK)

    def _fill_guard_clear_move_to_current(self) -> None:
        snapshot = None
        provider = getattr(self, "_snapshot_provider", None)
        if callable(provider):
            try:
                snapshot = provider()
            except Exception:
                snapshot = None
        world = getattr(snapshot, "world", None) if snapshot is not None else None
        if world is None:
            self._status("尚未取得感知快照，无法填入当前角色坐标", _WARN)
            return
        steps = self._current_guard_clear_steps()
        if not steps or self._guard_clear_step_index < 0:
            return
        step = steps[self._guard_clear_step_index]
        if str(step.get("type") or "") != "move_to":
            return
        controls = self._guard_clear_page_controls.get("move_to") or {}
        map_id = getattr(snapshot, "map_id", None)
        if map_id is None:
            map_id = getattr(self, "_map_id", None)
        plat_id = getattr(world, "plat_id", None)
        controls["map_id"].setText("" if map_id is None else str(map_id))
        controls["target_plat_id"].setText(
            "" if plat_id is None else str(plat_id)
        )
        controls["target_x"].setValue(
            _as_float(getattr(world, "wx", 0.0), 0.0)
        )
        controls["target_y"].setValue(
            _as_float(getattr(world, "wy", 0.0), 0.0)
        )
        self._sync_guard_clear_editor_to_model()
        self._refresh_guard_clear_steps_table(self._guard_clear_step_index)
        self._status("已填入当前角色坐标到 move_to 步骤", _OK)

    def _add_guard_clear_step(self) -> None:
        steps = self._current_guard_clear_steps()
        if steps is None:
            self._status("请先选中一条守卫规则", _WARN)
            return
        step_type = str(
            self._guard_clear_add_type_combo.currentData() or "move_to"
        )
        steps.append(self._guard_clear_step_default(step_type))
        self._refresh_guard_clear_steps_table(len(steps) - 1)
        self._status(
            f"已添加步骤：{active_clear_phase_label(step_type)}", _OK
        )

    def _delete_guard_clear_step(self) -> None:
        steps = self._current_guard_clear_steps()
        if steps is None or not steps:
            return
        index = self._guard_clear_step_index
        if index < 0 or index >= len(steps):
            index = self._guard_clear_steps_table.currentRow()
        if index < 0 or index >= len(steps):
            return
        steps.pop(index)
        self._refresh_guard_clear_steps_table(min(index, len(steps) - 1))

    def _move_guard_clear_step(self, delta: int) -> None:
        steps = self._current_guard_clear_steps()
        if steps is None or not steps:
            return
        index = self._guard_clear_step_index
        target = index + int(delta)
        if index < 0 or index >= len(steps) or target < 0 or target >= len(steps):
            return
        self._sync_guard_clear_editor_to_model()
        steps[index], steps[target] = steps[target], steps[index]
        self._refresh_guard_clear_steps_table(target)

    def _on_guard_clear_preset_changed(self, *_args) -> None:
        desc_label = getattr(self, "_guard_clear_preset_desc_label", None)
        if desc_label is None:
            return
        combo = getattr(self, "_guard_clear_preset_combo", None)
        preset = str(combo.currentData() or "none") if combo is not None else "none"
        descriptions = {
            "none": "清空当前规则的消除步骤（不修改「击杀前先执行」与「消除后策略」）。",
            "click_confirm": "2 步：点击模板 → 按键确认。适用于点击交互物后再按确认键的流程。",
            "full_clear": (
                "6 步：走到目标 → 打开背包 → 点击页签 → 拖拽丢物 → 关闭背包 → 攻击至消失。"
                "需要等待交互物出现时，可自行追加「等待模板出现」步骤。"
            ),
        }
        desc_label.setText(descriptions.get(preset, ""))

    def _test_guard_clear_steps(self) -> None:
        self._sync_guard_clear_editor_to_model()
        if self._guard_clear_editor_error:
            self._status(
                f"测试步骤流程校验失败: {self._guard_clear_editor_error}",
                _ERROR,
            )
            return
        row = self._guard_detail_row
        table = self._guard_rules_table
        if not (0 <= row < table.rowCount()):
            self._status("请先选中一条守卫规则", _WARN)
            return
        key_item = table.item(row, 0)
        guard_key = "" if key_item is None else key_item.text().strip()
        if not guard_key:
            self._status("当前规则缺少 key，无法测试步骤流程", _ERROR)
            return
        meta = (
            self._guard_rule_meta[row]
            if row < len(self._guard_rule_meta)
            else {}
        )
        raw_steps = [
            dict(step)
            for step in (meta.get("clear_steps") or ())
            if isinstance(step, dict)
        ]
        if not raw_steps:
            self._status("当前规则没有消除步骤，请先添加步骤或应用预设", _WARN)
            return
        try:
            from guard_profile import normalize_guard_profile

            normalized = normalize_guard_profile(
                {
                    "guards": [
                        {
                            "key": guard_key,
                            "clear_steps": raw_steps,
                        }
                    ]
                }
            )["guards"][0]["clear_steps"]
        except ValueError as exc:
            self._status(f"测试步骤流程校验失败: {exc}", _ERROR)
            return
        self._command(
            "test_guard_clear",
            {
                "guard_key": guard_key,
                "clear_steps": normalized,
            },
        )
        self._status(
            f"已发送步骤流测试指令（{len(normalized)} 步，规则 {guard_key}），请观察游戏窗口",
            _OK,
        )

    def _apply_guard_clear_preset(self) -> None:
        steps = self._current_guard_clear_steps()
        if steps is None:
            self._status("请先选中一条守卫规则", _WARN)
            return
        preset = str(self._guard_clear_preset_combo.currentData() or "none")
        if preset == "none":
            steps.clear()
        elif preset == "click_confirm":
            steps[:] = [
                {
                    "type": "click_template",
                    "timeout_sec": 3.0,
                    "template_path": "assets/templates/guard/clear_click_target.png",
                    "threshold": 0.75,
                    "button": "left",
                    "count": 1,
                    "offset": [],
                },
                {
                    "type": "press_key",
                    "timeout_sec": 2.0,
                    "key": "enter",
                    "press_sec": 0.08,
                    "gap_sec": 0.25,
                },
            ]
        elif preset == "full_clear":
            steps[:] = [
                {
                    "type": "move_to",
                    "timeout_sec": 15.0,
                    "targets_by_map": {},
                    "settle_sec": 0.25,
                    "settle_vx_px": 15.0,
                    "settle_vy_px": 25.0,
                },
                {
                    "type": "press_key",
                    "timeout_sec": 2.0,
                    "key": "i",
                    "press_sec": 0.08,
                    "gap_sec": 0.25,
                },
                {
                    "type": "click_template",
                    "timeout_sec": 3.0,
                    "template_path": "assets/templates/guard/clear_tab.png",
                    "threshold": 0.75,
                    "button": "left",
                    "count": 1,
                    "offset": [],
                },
                {
                    "type": "drag_item_drop",
                    "timeout_sec": 5.0,
                    "item_template": "assets/templates/guard/clear_item.png",
                    "threshold": 0.75,
                    "drop_mode": "drag",
                    "drop_norm_x": 0.8,
                    "drop_norm_y": 0.5,
                    "drop_offset": [],
                    "drag_dx": 200.0,
                    "drag_dy": 0.0,
                    "popup_delay_sec": 0.10,
                    "quantity_popup_template": "",
                    "drop_count": 1,
                    "confirm_key": "enter",
                },
                {
                    "type": "press_key",
                    "timeout_sec": 2.0,
                    "key": "i",
                    "press_sec": 0.08,
                    "gap_sec": 0.25,
                },
                {
                    "type": "attack_until_gone",
                    "timeout_sec": 5.0,
                    "attack_key": "a",
                    "target_template": "assets/templates/guard/clear_target_box.png",
                    "threshold": 0.75,
                    "missing_frames": 4,
                    "missing_confirm_sec": 0.8,
                    "on_timeout": "fail",
                    "press_sec": 0.08,
                    "gap_sec": 0.25,
                },
            ]
        else:
            return
        self._refresh_guard_clear_steps_table(0 if steps else -1)
        self._status(
            f"已应用消除流程预设（{len(steps)} 步），请按需修改模板路径/坐标后保存",
            _OK,
        )

    def _load_guard_form(self, *, show_status: bool = True) -> bool:
        try:
            data = load_guard_profile_ui(self._guard_path)
        except Exception as exc:
            self._status(f"守卫配置加载失败: {exc}", _ERROR)
            return False
        self._guard_profile_comment = str(data.get("_comment") or "")
        self._guard_fields["enabled"].setChecked(bool(data.get("enabled", False)))
        self._guard_fields["confirm_frames"].setValue(
            _as_int(data.get("confirm_frames", 3), 3)
        )
        self._guard_fields["clear_grace_sec"].setValue(
            _as_float(data.get("clear_grace_sec", 0.8), 0.8)
        )
        self._guard_fields["max_engage_sec"].setValue(
            _as_float(data.get("max_engage_sec", 18.0), 18.0)
        )
        self._guard_fields["cooldown_after_timeout_sec"].setValue(
            _as_float(data.get("cooldown_after_timeout_sec", 4.0), 4.0)
        )
        self._guard_fields["template_scan_hz"].setValue(
            _as_float(data.get("template_scan_hz", 2.0), 2.0)
        )
        self._guard_fields["template_threshold"].setValue(
            _as_float(data.get("template_threshold", 0.75), 0.75)
        )
        rope = data.get("rope_evade")
        rope = dict(rope) if isinstance(rope, dict) else {}
        self._guard_rope_evade_config = rope
        self._guard_rope_hold_sec = _as_float(rope.get("hold_sec", 0.5), 0.5)
        active = data.get("active_clear")
        active = dict(active) if isinstance(active, dict) else {}
        self._guard_active_clear_config = active
        workflow_raw = active.get("workflow")
        self._guard_active_clear_workflow = (
            dict(workflow_raw) if isinstance(workflow_raw, dict) else {}
        )
        self._guard_active_clear_timing = {
            "press_sec": _as_float(active.get("press_sec", 0.08), 0.08),
            "gap_sec": _as_float(active.get("gap_sec", 0.25), 0.25),
            "cooldown_sec": _as_float(active.get("cooldown_sec", 15.0), 15.0),
        }
        self._fill_guard_rules(data.get("guards") or [])
        if show_status:
            self._status("已从磁盘重新加载守卫配置（未保存修改已丢弃）", _OK)
        return True

    def _reload_guard_form(self) -> None:
        self._load_guard_form(show_status=True)

    def _refresh_guard_rope_options(
        self, selected_id: int | None = None, *, preserve_selection: bool = False
    ) -> None:
        combo = getattr(self, "_guard_rope_select", None)
        if combo is None:
            return
        if preserve_selection:
            data = combo.currentData()
            selected_id = int(data) if data is not None else None
        ropes: list[int] = []
        map_id = getattr(self, "_map_id", None)
        provider = self._topology_provider
        has_topology = False
        if provider is not None and map_id is not None:
            try:
                platform_map = provider(map_id)
            except Exception:
                platform_map = None
            if platform_map is not None:
                has_topology = True
                for rope in getattr(platform_map, "ropes", ()) or ():
                    rope_id = getattr(rope, "rope_id", None)
                    if rope_id is None:
                        continue
                    try:
                        ropes.append(int(rope_id))
                    except (TypeError, ValueError):
                        continue
        ropes = sorted(set(ropes))
        self._guard_rope_ids = ropes
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("自动", None)
        for rope_id in ropes:
            combo.addItem(f"绳 #{rope_id}", int(rope_id))
        if selected_id is not None:
            found = combo.findData(int(selected_id))
            if found >= 0:
                combo.setCurrentIndex(found)
            elif not has_topology:
                combo.addItem(f"绳 #{int(selected_id)}", int(selected_id))
                combo.setCurrentIndex(combo.count() - 1)
            else:
                # 当前地图拓扑不存在该手动绳：显示自动（运行时同样回退 auto）。
                combo.setCurrentIndex(0)
        else:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)
        self._sync_guard_extra_controls()

    def _sync_guard_extra_controls(self, *_args) -> None:
        if not self._guard_fields:
            return
        rope_enabled_widget = self._guard_fields.get("rope_enabled")
        rope_enabled = bool(
            rope_enabled_widget.isChecked()
            if rope_enabled_widget is not None and hasattr(rope_enabled_widget, "isChecked")
            else False
        )
        if "rope_select" in self._guard_fields:
            self._guard_fields["rope_select"].setEnabled(rope_enabled)
        if "rope_y_pct" in self._guard_fields:
            self._guard_fields["rope_y_pct"].setEnabled(rope_enabled)
        active_enabled_widget = self._guard_fields.get("active_clear_enabled")
        active_enabled = bool(
            active_enabled_widget.isChecked()
            if active_enabled_widget is not None
            and hasattr(active_enabled_widget, "isChecked")
            else False
        )
        attack_edit = self._guard_fields.get("active_clear_attack_key")
        inventory_edit = self._guard_fields.get("active_clear_inventory_key")
        attack = (
            str(attack_edit.text() if attack_edit is not None else "").strip().lower()
            or "a"
        )
        inventory = (
            str(inventory_edit.text() if inventory_edit is not None else "").strip().lower()
            or "i"
        )
        badge = getattr(self, "_guard_active_clear_badge", None)
        if badge is not None:
            if active_enabled:
                badge.setText(f"已启用 ({attack}/{inventory})")
                badge.setStyleSheet(badge_style(_OK))
            else:
                badge.setText("未启用")
                badge.setStyleSheet(badge_style(_MUTED))

    def _post_test_guard_clear(self) -> None:
        self._command("test_guard_clear", {})
        self._status("已发送实测主动消除流程指令（test_guard_clear）", _OK)

    def _fill_guard_rules(self, rules: list[dict[str, Any]]) -> None:
        table = self._guard_rules_table
        self._guard_rule_meta = []
        self._filling_tables = True
        try:
            table.blockSignals(True)
            table.setRowCount(len(rules))
            for row, rule in enumerate(rules):
                for column, key in enumerate(self._GUARD_RULE_COLUMNS):
                    raw_value = rule.get(key, "")
                    value = raw_value
                    if key == "safe_dist_px":
                        try:
                            value = f"{float(value):g}"
                        except (TypeError, ValueError):
                            value = str(value)
                    elif key == "strategy":
                        value = guard_strategy_label(str(raw_value))
                    elif key == "prefer_skill_mode":
                        value = skill_mode_label(str(raw_value))
                    elif key == "on_timeout":
                        value = guard_timeout_action_label(str(raw_value))
                    cell = QtWidgets.QTableWidgetItem(
                        "" if value is None else str(value)
                    )
                    if key in ("strategy", "prefer_skill_mode", "on_timeout"):
                        cell.setData(QtCore.Qt.UserRole, str(raw_value or ""))
                        cell.setToolTip(f"配置值：{raw_value}")
                    table.setItem(row, column, cell)
                meta = {
                    k: v
                    for k, v in dict(rule).items()
                    if k not in self._GUARD_RULE_COLUMNS
                }
                meta["yolo_classes"] = list(meta.get("yolo_classes") or [])
                meta["match_keywords"] = list(meta.get("match_keywords") or [])
                meta["template_paths"] = list(meta.get("template_paths") or [])
                meta["clear_before_kill"] = bool(
                    meta.get("clear_before_kill", False)
                )
                meta["post_clear_strategy"] = str(
                    meta.get("post_clear_strategy", "") or ""
                )
                meta["active_clear_retry_cooldown_sec"] = _as_float(
                    meta.get("active_clear_retry_cooldown_sec", 15.0), 15.0
                )
                meta["clear_steps"] = [
                    dict(step)
                    for step in (meta.get("clear_steps") or ())
                    if isinstance(step, dict)
                ]
                self._guard_rule_meta.append(meta)
            table.blockSignals(False)
        finally:
            self._filling_tables = False
        self._fit_table_columns(table)
        self._guard_detail_row = -1
        if rules:
            table.setCurrentCell(0, 0)
            self._on_guard_selection_changed(0)
        else:
            self._load_guard_detail_for_row(-1)

    def _sync_guard_detail_to_meta(self) -> None:
        row = self._guard_detail_row
        if not (0 <= row < len(self._guard_rule_meta)):
            return
        meta = self._guard_rule_meta[row]
        for key in ("yolo_classes", "match_keywords", "template_paths"):
            widget = self._guard_detail_fields.get(key)
            if widget is not None:
                meta[key] = self._guard_split_list(widget.text())
        if hasattr(self, "_guard_clear_before_kill_check"):
            meta["clear_before_kill"] = bool(
                self._guard_clear_before_kill_check.isChecked()
            )
        if hasattr(self, "_guard_clear_post_clear_combo"):
            meta["post_clear_strategy"] = str(
                self._guard_clear_post_clear_combo.currentData() or ""
            )
        if hasattr(self, "_guard_clear_retry_cooldown_spin"):
            meta["active_clear_retry_cooldown_sec"] = float(
                self._guard_clear_retry_cooldown_spin.value()
            )
        self._sync_guard_clear_editor_to_model()

    def _load_guard_detail_for_row(self, row: int) -> None:
        if not (0 <= row < len(self._guard_rule_meta)):
            self._guard_detail_row = -1
            for widget in self._guard_detail_fields.values():
                widget.setText("")
            self._guard_clear_loading = True
            try:
                if hasattr(self, "_guard_clear_before_kill_check"):
                    self._guard_clear_before_kill_check.setChecked(False)
                if hasattr(self, "_guard_clear_post_clear_combo"):
                    self._guard_clear_post_clear_combo.setCurrentIndex(0)
                self._guard_clear_steps_table.blockSignals(True)
                self._guard_clear_steps_table.setRowCount(0)
                self._guard_clear_steps_table.blockSignals(False)
            finally:
                self._guard_clear_loading = False
            self._guard_clear_step_index = -1
            self._guard_clear_editor_stack.setEnabled(False)
            self._guard_clear_editor_stack.setCurrentIndex(0)
            self._guard_clear_step_type_combo.setEnabled(False)
            return
        meta = self._guard_rule_meta[row]
        self._guard_detail_row = row
        for key in ("yolo_classes", "match_keywords", "template_paths"):
            widget = self._guard_detail_fields.get(key)
            if widget is not None:
                values = meta.get(key) or []
                widget.setText(", ".join(str(item) for item in values))
        self._guard_clear_loading = True
        try:
            self._guard_clear_before_kill_check.setChecked(
                bool(meta.get("clear_before_kill", False))
            )
            strategy = str(meta.get("post_clear_strategy", "") or "")
            combo = self._guard_clear_post_clear_combo
            idx = combo.findData(strategy)
            combo.setCurrentIndex(max(0, idx))
            meta["clear_before_kill"] = bool(
                self._guard_clear_before_kill_check.isChecked()
            )
            meta["post_clear_strategy"] = str(combo.currentData() or "")
            if hasattr(self, "_guard_clear_retry_cooldown_spin"):
                self._guard_clear_retry_cooldown_spin.setValue(
                    _as_float(
                        meta.get("active_clear_retry_cooldown_sec", 15.0),
                        15.0,
                    )
                )
        finally:
            self._guard_clear_loading = False
        self._guard_clear_step_index = -1
        self._refresh_guard_clear_steps_table(0)

    def _on_guard_selection_changed(self, current_row: int, *_args) -> None:
        if self._filling_tables:
            return
        self._sync_guard_detail_to_meta()
        self._load_guard_detail_for_row(int(current_row))

    def _add_guard_rule(self) -> None:
        self._sync_guard_detail_to_meta()
        table = self._guard_rules_table
        row = table.rowCount()
        table.insertRow(row)
        defaults = (
            "new_guard",
            "新守卫",
            "50",
            guard_strategy_label("alert_pause"),
            skill_mode_label("coexist"),
            "160",
            guard_timeout_action_label("evade"),
        )
        for column, value in enumerate(defaults):
            table.setItem(row, column, QtWidgets.QTableWidgetItem(value))
        self._guard_rule_meta.append(
            {
                "yolo_classes": [],
                "match_keywords": [],
                "template_paths": [],
                "clear_before_kill": False,
                "post_clear_strategy": "",
                "active_clear_retry_cooldown_sec": 15.0,
                "clear_steps": [],
            }
        )
        self._fit_table_columns(table)
        table.setCurrentCell(row, 0)
        self._guard_detail_row = -1
        self._load_guard_detail_for_row(row)

    def _delete_guard_rule(self) -> None:
        self._sync_guard_detail_to_meta()
        table = self._guard_rules_table
        row = table.currentRow()
        if not (0 <= row < table.rowCount()):
            return
        self._filling_tables = True
        try:
            table.removeRow(row)
            if row < len(self._guard_rule_meta):
                self._guard_rule_meta.pop(row)
        finally:
            self._filling_tables = False
        self._guard_detail_row = -1
        if table.rowCount() > 0:
            next_row = min(row, table.rowCount() - 1)
            table.setCurrentCell(next_row, 0)
            self._load_guard_detail_for_row(next_row)
        else:
            self._load_guard_detail_for_row(-1)

    def _pick_guard_template_images(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        start_dir = project_root / "assets" / "templates" / "guard"
        paths, _selected = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "选择守卫模板图片",
            str(start_dir if start_dir.exists() else project_root),
            "图片 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not paths:
            return
        existing = self._guard_split_list(
            self._guard_detail_fields["template_paths"].text()
        )
        for raw in paths:
            path = Path(raw)
            try:
                display = path.resolve().relative_to(project_root.resolve()).as_posix()
            except ValueError:
                display = str(path)
            if display not in existing:
                existing.append(display)
        self._guard_detail_fields["template_paths"].setText(", ".join(existing))
        self._status(f"已选择 {len(paths)} 张守卫模板图片（保存后生效）", _OK)

    def _clear_guard_templates(self) -> None:
        self._guard_detail_fields["template_paths"].setText("")
        self._status("已清空当前规则的模板图片路径（保存后生效）", _WARN)

    def _collect_guard_profile(self) -> dict[str, Any]:
        self._sync_guard_detail_to_meta()
        if self._guard_clear_editor_error:
            raise ValueError(
                f"消除流程步骤参数非法: {self._guard_clear_editor_error}"
            )
        table = self._guard_rules_table
        rules: list[dict[str, Any]] = []
        for row in range(table.rowCount()):
            def cell(column: int) -> str:
                item = table.item(row, column)
                return "" if item is None else item.text().strip()

            key = cell(0)
            if not any(cell(column) for column in range(len(self._GUARD_RULE_COLUMNS))):
                continue
            priority_text = cell(2)
            try:
                priority = int(float(priority_text or "0"))
            except (TypeError, ValueError):
                raise ValueError(f"第 {row + 1} 行 priority 必须是整数: {priority_text!r}")
            safe_text = cell(5)
            try:
                safe_dist = float(safe_text or "160")
            except (TypeError, ValueError):
                raise ValueError(f"第 {row + 1} 行 safe_dist_px 必须是数字: {safe_text!r}")
            meta = (
                dict(self._guard_rule_meta[row])
                if row < len(self._guard_rule_meta)
                else {}
            )
            rules.append(
                {
                    "key": key,
                    "display_name": cell(1) or key,
                    "priority": priority,
                    "strategy": guard_strategy_value(cell(3)),
                    "prefer_skill_mode": skill_mode_value(cell(4)),
                    "safe_dist_px": safe_dist,
                    "on_timeout": guard_timeout_action_value(cell(6)),
                    "yolo_classes": list(meta.get("yolo_classes") or []),
                    "match_keywords": list(meta.get("match_keywords") or []),
                    "template_paths": list(meta.get("template_paths") or []),
                    "clear_before_kill": bool(meta.get("clear_before_kill", False)),
                    "post_clear_strategy": str(
                        meta.get("post_clear_strategy", "") or ""
                    ),
                    "active_clear_retry_cooldown_sec": float(
                        meta.get("active_clear_retry_cooldown_sec", 15.0)
                        or 0.0
                    ),
                    "clear_steps": [
                        dict(step)
                        for step in (meta.get("clear_steps") or ())
                        if isinstance(step, dict)
                    ],
                }
            )
        rope_evade = dict(self._guard_rope_evade_config)
        if not rope_evade:
            rope_evade = {
                "enabled": False,
                "rope_mode": "auto",
                "rope_id": None,
                "y_pct": 75.0,
                "hold_sec": 0.5,
            }
        active_clear = dict(self._guard_active_clear_config)
        if not active_clear:
            active_clear = {
                "enabled": False,
                "attack_key": "a",
                "inventory_key": "i",
                "press_sec": 0.08,
                "gap_sec": 0.25,
                "cooldown_sec": 15.0,
                "active_clear_key_reset_absent_sec": 600.0,
                "workflow": {},
            }
        data: dict[str, Any] = {
            "enabled": bool(self._guard_fields["enabled"].isChecked()),
            "confirm_frames": int(self._guard_fields["confirm_frames"].value()),
            "clear_grace_sec": float(self._guard_fields["clear_grace_sec"].value()),
            "max_engage_sec": float(self._guard_fields["max_engage_sec"].value()),
            "cooldown_after_timeout_sec": float(
                self._guard_fields["cooldown_after_timeout_sec"].value()
            ),
            "template_scan_hz": float(self._guard_fields["template_scan_hz"].value()),
            "template_threshold": float(
                self._guard_fields["template_threshold"].value()
            ),
            "rope_evade": rope_evade,
            "active_clear": active_clear,
            "guards": rules,
        }
        if self._guard_profile_comment:
            data["_comment"] = self._guard_profile_comment
        return data

    def _save_guard(self) -> None:
        try:
            data = self._collect_guard_profile()
            save_guard_profile(data, self._guard_path)
        except ValueError as exc:
            self._status(f"守卫配置保存失败: {exc}", _ERROR)
            return
        except Exception as exc:
            self._status(f"守卫配置保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._guard_profile_comment = str(data.get("_comment") or self._guard_profile_comment)
        self._mark_saved_from_sender()
        self._command("reload_guard", {})
        self._status("守卫配置已保存并请求热重载", _OK)

    def _refresh_guard_status(self, snapshot) -> None:
        labels = self._guard_diag_labels
        if not labels:
            return
        if snapshot is None:
            for label in labels.values():
                if label.text() != "等待快照…":
                    label.setText("等待快照…")
            return
        runtime_info = getattr(snapshot, "runtime", None)
        runtime_info = runtime_info if isinstance(runtime_info, dict) else {}
        guard = runtime_info.get("guard")
        guard = guard if isinstance(guard, dict) else {}
        world = getattr(snapshot, "world", None)
        active_guards = [
            item
            for item in (getattr(world, "active_guards", None) or ())
            if isinstance(item, dict)
        ]
        raw_state = str(guard.get("state") or "IDLE").upper()
        state_label = guard_state_label(raw_state)
        if guard:
            state_text = (
                f"{state_label}（{raw_state}）" if state_label != raw_state else raw_state
            )
            if guard.get("enabled") is False:
                state_text = f"未启用 · {state_text}"
        elif active_guards:
            state_text = f"检测到 {len(active_guards)} 个守卫目标（等待运行态）"
        else:
            state_text = "等待快照…"

        target_name = str(guard.get("display_name") or "")
        target_key = str(guard.get("guard_key") or "")
        try:
            track_id = int(guard.get("track_id", 0) or 0)
        except (TypeError, ValueError):
            track_id = 0
        if not target_name and not target_key and active_guards:
            first = active_guards[0]
            target_name = str(first.get("display_name") or first.get("name") or "")
            target_key = str(first.get("guard_key") or "")
            try:
                track_id = int(first.get("track_id", 0) or 0)
            except (TypeError, ValueError):
                track_id = 0
        if target_name or target_key or track_id:
            target_text = f"{target_name or target_key or '—'}  #{track_id if track_id > 0 else '-'}"
            if target_key and target_name and target_key != target_name:
                target_text += f"（{target_key}）"
            if active_guards:
                target_text += f" · 活动守卫 {len(active_guards)}"
        elif active_guards:
            target_text = f"活动守卫 {len(active_guards)}"
        else:
            target_text = "未锁定（无目标）"

        try:
            elapsed = float(guard.get("elapsed_sec", 0.0) or 0.0)
        except (TypeError, ValueError):
            elapsed = 0.0
        try:
            remaining = float(guard.get("remaining_sec", 0.0) or 0.0)
        except (TypeError, ValueError):
            remaining = 0.0
        budget_text = f"已用 {elapsed:.1f}s · 剩余 {remaining:.1f}s"
        try:
            cleared = int(guard.get("cleared_count", 0) or 0)
        except (TypeError, ValueError):
            cleared = 0
        try:
            timeout_count = int(guard.get("timeout_count", 0) or 0)
        except (TypeError, ValueError):
            timeout_count = 0
        counts_text = f"累计消除 {cleared} 次 · 超时降级 {timeout_count} 次"
        reason = str(guard.get("last_reason") or "—")
        timeout_action = str(guard.get("last_timeout_action") or "")
        if timeout_action:
            reason += f" · 超时动作 {guard_timeout_action_label(timeout_action)}"
        template_text = "可用" if guard.get("template_available") else "不可用/未配置"
        error = str(guard.get("error") or "")
        health_text = f"模板 {template_text}"
        if "rules_count" in guard:
            try:
                health_text += f" · 规则 {int(guard.get('rules_count') or 0)} 条"
            except (TypeError, ValueError):
                pass
        health_text += f" · 错误：{error}" if error else " · 无错误"
        safe_rope_id = guard.get("safe_rope_id")
        rope_y_pct = guard.get("safe_rope_y_pct")
        rope_evading = bool(guard.get("rope_evading"))
        if rope_y_pct is None:
            rope_pct_text = "—"
        else:
            try:
                rope_pct_text = f"{float(rope_y_pct):g}%"
            except (TypeError, ValueError):
                rope_pct_text = str(rope_y_pct)
        if guard.get("enabled") is False:
            rope_state_text = "未启用"
        elif rope_evading:
            rope_state_text = "挂绳避险中"
        elif safe_rope_id is not None:
            rope_state_text = "已选绳待命"
        else:
            rope_state_text = "自动/未解析"
        rope_text = (
            f"安全绳 #{safe_rope_id} · Y位置 {rope_pct_text}"
            if safe_rope_id is not None
            else f"安全绳 自动 · Y位置 {rope_pct_text}"
        )
        rope_text += f" · {rope_state_text}"
        phase_raw = str(guard.get("active_clear_phase") or "IDLE")
        phase_label = active_clear_phase_label(phase_raw)
        phase_text = (
            f"{phase_label}（{phase_raw}）" if phase_label != phase_raw else phase_raw
        )
        active_source = str(guard.get("active_clear_source") or "")
        active_last = str(guard.get("active_clear_last_reason") or "")
        active_parts = [phase_text]
        raw_step_index = guard.get("active_clear_step_index")
        if raw_step_index is not None:
            try:
                step_index = int(raw_step_index)
            except (TypeError, ValueError):
                step_index = -1
            step_type = str(guard.get("active_clear_step_type") or "")
            if step_index >= 0 and step_type:
                active_parts.append(
                    f"步骤 {step_index + 1} {active_clear_phase_label(step_type)}"
                )
        if active_source:
            active_parts.append(f"来源 {active_source}")
        if active_last:
            active_parts.append(f"最近 {active_last}")
        active_text = " · ".join(active_parts)
        values = {
            "state": state_text,
            "target": target_text,
            "budget": budget_text,
            "counts": counts_text,
            "reason": reason,
            "rope": rope_text,
            "active_clear": active_text,
            "health": health_text,
        }
        for key, text in values.items():
            label = labels.get(key)
            if label is not None and label.text() != text:
                label.setText(text)

    # ---- Tab 3：地图与航点 ----------------------------------------------

    def _build_map_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        switch_card, switch_body = self._card(
            "手动切图", "手动切图用于 OCR 失败兜底；OCR 正常时会跟随实际地图纠正。", effect="instant"
        )
        switch_row = QtWidgets.QHBoxLayout()
        switch_row.setSpacing(SPACE_SM)
        switch_row.addWidget(QtWidgets.QLabel("地图 ID"))
        self._map_spin = QtWidgets.QSpinBox()
        self._map_spin.setRange(0, 999999999)
        switch_row.addWidget(self._map_spin, 1)
        switch_row.addWidget(self._save_button(self._post_set_map, "切换", "secondary"))
        switch_row.addWidget(self._save_button(self._post_follow_ocr, "跟随 OCR", "ghost"))
        switch_body.addLayout(switch_row)
        switch_body.addWidget(self._map_label)

        waypoint_card, waypoint_body = self._card(
            "巡逻航点", "双击单元格编辑；X 坐标与平台 ID 必填。", effect="instant"
        )
        self._waypoint_table = QtWidgets.QTableWidget(0, 4)
        self._waypoint_table.setHorizontalHeaderLabels(
            ["X 坐标", "平台 ID", "备注", "到达半径"]
        )
        self._waypoint_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        self._waypoint_table.setMinimumHeight(140)
        self._polish_table(self._waypoint_table)
        waypoint_body.addWidget(self._waypoint_table)
        waypoint_body.addLayout(
            self._footer(
                self._save_button(self._add_current_waypoint, "添加当前坐标", "secondary"),
                self._save_button(self._delete_selected_waypoint, "删除选中", "ghostDanger"),
            )
        )
        waypoint_body.addWidget(
            self._hint("也可在左侧拓扑画布右键“添加航点/切换禁用边”，等价于这里的编辑。")
        )

        penalty_card, penalty_body = self._card(
            "失败边惩罚", "只读；换图自动清空。", effect="instant", collapsible=True, expanded=False
        )
        self._penalty_table = QtWidgets.QTableWidget(0, 5)
        self._penalty_table.setHorizontalHeaderLabels(
            ["动作", "源平台", "目标平台", "绳梯", "失败次数"]
        )
        self._penalty_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._penalty_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        self._penalty_table.setMinimumHeight(100)
        self._polish_table(self._penalty_table)
        penalty_body.addWidget(self._penalty_table)
        clear_penalty = self._save_button(
            lambda: self._confirm("确定清空当前地图的失败边惩罚表？", self._clear_penalties),
            "清空惩罚表",
            "ghostDanger",
        )
        penalty_body.addLayout(self._footer(clear_penalty))

        blacklist_card, blacklist_body = self._card(
            "本图禁用边",
            "禁用的边会被 A* 完全跳过；保存后立即热重载。",
            effect="instant",
            collapsible=True,
            expanded=False,
        )
        self._blacklist_list = QtWidgets.QListWidget()
        self._blacklist_list.setMinimumHeight(80)
        blacklist_body.addWidget(self._blacklist_list)
        clear_edges = self._save_button(
            lambda: self._confirm("确定清空本图全部禁用边？", self._clear_blacklist),
            "清空本图禁用边",
            "ghostDanger",
        )
        blacklist_body.addLayout(
            self._footer(
                self._save_button(self._remove_selected_edge, "恢复选中边", "secondary"),
                clear_edges,
            )
        )

        page.layout().addWidget(switch_card)
        page.layout().addWidget(waypoint_card)
        page.layout().addWidget(penalty_card)
        page.layout().addWidget(blacklist_card)
        page.layout().addStretch(1)
        save_bar = self._save_bar(
            primary=self._save_button(self._save_waypoints, "保存并热重载", "primary")
        )
        return self._scroll_with_save(page, save_bar)

    # ---- Tab 4：安全与测谎 ----------------------------------------------

    def _build_safety_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        potion_card, potion_body = self._card("药水与死亡判定", effect="instant")
        potion_form = self._form()
        self._safety_fields = {
            "hp_potion_key": self._line("1"),
            "mp_potion_key": self._line("2"),
            "hp_potion_pct": self._spin(60.0, 0.0, 100.0, 1.0, 1),
            "mp_potion_pct": self._spin(30.0, 0.0, 100.0, 1.0, 1),
            "potion_cooldown_sec": self._spin(1.0, 0.0, 30.0, 0.1, 2),
            "status_occluded_grace_sec": self._spin(0.8, 0.0, 10.0, 0.1, 2),
            "dead_hp_pct": self._spin(0.5, 0.0, 100.0, 0.1, 2),
            "dead_confirm_sec": self._spin(1.0, 0.0, 10.0, 0.1, 2),
        }
        safety_labels = {
            "hp_potion_key": "HP 药键",
            "mp_potion_key": "MP 药键",
            "hp_potion_pct": "HP 触发百分比",
            "mp_potion_pct": "MP 触发百分比",
            "potion_cooldown_sec": "吃药冷却（秒）",
            "status_occluded_grace_sec": "血条遮挡宽限（秒）",
            "dead_hp_pct": "死亡判定 HP%",
            "dead_confirm_sec": "死亡确认（秒）",
        }
        for key, widget in self._safety_fields.items():
            potion_form.addRow(safety_labels.get(key, key), widget)
        potion_body.addLayout(potion_form)

        alert_card, alert_body = self._card(
            "弹窗告警", "测谎 / 掉线 / 登录 / 公告，按模板匹配识别。", effect="instant"
        )
        self._alert_fields = {
            "enabled": self._check("启用弹窗告警（测谎/掉线/登录/公告）", True),
            "scan_hz": self._spin(2.0, 0.2, 10.0, 0.2, 1),
            "threshold": self._spin(0.85, 0.3, 1.0, 0.01, 2),
        }
        alert_form = self._form()
        alert_form.addRow(self._alert_fields["enabled"])
        alert_form.addRow("扫描频率（Hz）", self._alert_fields["scan_hz"])
        alert_form.addRow("模板匹配阈值", self._alert_fields["threshold"])
        alert_body.addLayout(alert_form)
        self._lie_autoclick = self._check("测谎完成弹窗自动点击“确认”并恢复", True)
        alert_body.addWidget(self._lie_autoclick)

        status_card, status_body = self._card(
            "状态栏与重连",
            "状态栏读取区域 / 告警模板 / 外部接管端口下次启动生效；自动重连保存后热重载。",
            effect="restart",
            collapsible=True,
            expanded=False,
        )
        status_form = self._form()
        self._status_roi = self._line()
        status_form.addRow("状态栏读取区域 x,y,w,h", self._status_roi, full=True)
        status_body.addLayout(status_form)
        self._reconnect_auto = self._check("断线后自动执行登录步骤（否则只安全停手）", False)
        status_body.addWidget(self._reconnect_auto)

        event_card, event_body = self._card(
            "地图事件",
            "红点避人、定时解符文、高价值掉落拾取。",
            effect="instant",
            collapsible=True,
            expanded=False,
        )
        self._event_fields = {
            "enabled": self._check("地图事件总开关", True),
            "red_dot_enabled": self._check("红点避人（其他玩家停留）", True),
            "red_dot_trigger_sec": self._spin(3.0, 0.2, 60.0, 0.5, 1),
            "red_dot_pause_sec": self._spin(2.0, 0.2, 60.0, 0.5, 1),
            "rune_enabled": self._check("定时解符文", True),
            "rune_cooldown_sec": self._spin(60.0, 1.0, 3600.0, 5.0, 0),
            "drops_enabled": self._check("高价值掉落拾取", True),
        }
        event_form = self._form()
        event_form.addRow(self._event_fields["enabled"])
        event_form.addRow(self._event_fields["red_dot_enabled"])
        event_form.addRow("红点停留触发（秒）", self._event_fields["red_dot_trigger_sec"])
        event_form.addRow("红点停手时长（秒）", self._event_fields["red_dot_pause_sec"])
        event_form.addRow(self._event_fields["rune_enabled"])
        event_form.addRow("符文冷却（秒）", self._event_fields["rune_cooldown_sec"])
        event_form.addRow(self._event_fields["drops_enabled"])
        event_body.addLayout(event_form)

        page.layout().addWidget(potion_card)
        page.layout().addWidget(alert_card)
        page.layout().addWidget(status_card)
        page.layout().addWidget(event_card)
        page.layout().addStretch(1)
        save_bar = self._save_bar(
            primary=self._save_button(self._save_safety, "保存安全配置", "primary")
        )
        return self._scroll_with_save(page, save_bar)

    def _save_safety(self) -> None:
        try:
            profile = read_json(self._safety_path, {}) or {}
            safety = profile.get("safety")
            if not isinstance(safety, dict):
                safety = {}
                profile["safety"] = safety
            safety.update(
                hp_potion_key=str(self._safety_fields["hp_potion_key"].text()).strip(),
                mp_potion_key=str(self._safety_fields["mp_potion_key"].text()).strip(),
                hp_potion_pct=float(self._safety_fields["hp_potion_pct"].value()),
                mp_potion_pct=float(self._safety_fields["mp_potion_pct"].value()),
                potion_cooldown_sec=float(
                    self._safety_fields["potion_cooldown_sec"].value()
                ),
                status_occluded_grace_sec=float(
                    self._safety_fields["status_occluded_grace_sec"].value()
                ),
                dead_hp_pct=float(self._safety_fields["dead_hp_pct"].value()),
                dead_confirm_sec=float(self._safety_fields["dead_confirm_sec"].value()),
            )
            alerts = profile.get("alerts")
            if not isinstance(alerts, dict):
                alerts = {}
                profile["alerts"] = alerts
            alerts.update(
                enabled=bool(self._alert_fields["enabled"].isChecked()),
                scan_hz=float(self._alert_fields["scan_hz"].value()),
                threshold=float(self._alert_fields["threshold"].value()),
            )
            autoclick = safety.get("lie_detector_autoclick")
            if not isinstance(autoclick, dict):
                autoclick = {}
                safety["lie_detector_autoclick"] = autoclick
            autoclick["enabled"] = bool(self._lie_autoclick.isChecked())
            status_bar = profile.get("status_bar")
            if not isinstance(status_bar, dict):
                status_bar = {}
                profile["status_bar"] = status_bar
            roi = _rect_value(str(self._status_roi.text()))
            if roi is not None:
                status_bar["roi"] = [int(round(value)) for value in roi]
            reconnect = profile.get("reconnect")
            if not isinstance(reconnect, dict):
                reconnect = {}
                profile["reconnect"] = reconnect
            reconnect["auto_reconnect"] = bool(self._reconnect_auto.isChecked())
            write_json_atomic(self._safety_path, profile)

            event = read_json(self._event_path, {}) or {}
            event["enabled"] = bool(self._event_fields["enabled"].isChecked())
            red_dot = event.get("red_dot")
            if not isinstance(red_dot, dict):
                red_dot = {}
                event["red_dot"] = red_dot
            red_dot.update(
                enabled=bool(self._event_fields["red_dot_enabled"].isChecked()),
                trigger_sec=float(self._event_fields["red_dot_trigger_sec"].value()),
                pause_sec=float(self._event_fields["red_dot_pause_sec"].value()),
            )
            rune = event.get("rune")
            if not isinstance(rune, dict):
                rune = {}
                event["rune"] = rune
            rune.update(
                enabled=bool(self._event_fields["rune_enabled"].isChecked()),
                cooldown_sec=float(self._event_fields["rune_cooldown_sec"].value()),
            )
            drops = event.get("drops")
            if not isinstance(drops, dict):
                drops = {}
                event["drops"] = drops
            drops["enabled"] = bool(self._event_fields["drops_enabled"].isChecked())
            write_json_atomic(self._event_path, event)
        except Exception as exc:
            self._status(f"保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._mark_saved_from_sender()
        self._command("reload_safety")
        self._command("reload_event")
        self._status(
            "安全阈值/事件已保存并热重载；ROI/模板/接管端口需重启生效", _OK
        )

    # ---- Tab 5：硬件与双机 ----------------------------------------------

    def _build_hardware_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        transport_card, transport_body = self._card(
            "传输配置", "运行模式 / 串口 / 传输方式在下次启动生效。", effect="restart"
        )
        form = self._form()
        self._hardware_fields = {
            "mode": QtWidgets.QComboBox(),
            "single_window_title": self._line("冒险岛怀旧服"),
            "single_window_process": self._line(""),
            "wire_delay_ms": self._spin(2.0, 0.0, 20.0, 0.5, 2),
            "transport": QtWidgets.QComboBox(),
            "port": self._line("COM3"),
            "baudrate": self._int_spin(115200, 9600, 921600, 9600),
            "dry_run": self._check("空跑模式（不真正按键，仅联调）", False),
        }
        self._hardware_fields["mode"].addItem("双机（采集卡 + CH9329 串口）", "dual")
        self._hardware_fields["mode"].addItem("单机（本机窗口 + 本机键鼠）", "single")
        self._hardware_fields["transport"].addItem("CH9329 串口", "ch9329")
        self._hardware_fields["transport"].addItem("本机 HID（SendInput）", "sendinput")
        form.addRow("运行模式", self._hardware_fields["mode"])
        form.addRow("传输方式（双机用 CH9329）", self._hardware_fields["transport"])
        form.addRow("串口", self._hardware_fields["port"])
        form.addRow("波特率", self._hardware_fields["baudrate"])
        form.addRow("单机发包延迟模拟(ms)", self._hardware_fields["wire_delay_ms"])
        form.addRow("单机游戏窗口标题", self._hardware_fields["single_window_title"], full=True)
        form.addRow("单机进程名（可留空）", self._hardware_fields["single_window_process"], full=True)
        form.addRow(self._hardware_fields["dry_run"])
        transport_body.addLayout(form)
        pick_button = QtWidgets.QPushButton("选择本机游戏窗口…")
        pick_button.setObjectName("secondary")
        pick_button.setToolTip("单机模式：枚举本机可见窗口，选中后自动填入标题/进程名（保存后下次启动生效）")
        pick_button.clicked.connect(self._pick_single_window)
        transport_body.addWidget(pick_button)

        test_card, test_body = self._card(
            "人工单步测键", "经指令仲裁下发，暂停/急停中也可用。", effect="instant"
        )
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(SPACE_SM)
        for text, slot in (
            ("测左移 0.2s", lambda: self._post_test_keys(["left"], 0.2)),
            ("测跳跃", lambda: self._post_test_keys(["alt"], 0.08)),
            ("测全松键", self._post_release_all),
        ):
            button = QtWidgets.QPushButton(text)
            button.setObjectName("secondary")
            button.setToolTip("暂停/急停中也可用：临时接管 0.1~0.5s 后自动全松")
            button.clicked.connect(slot)
            self._key_test_buttons.append(button)
            buttons.addWidget(button)
        buttons.addStretch(1)
        test_body.addLayout(buttons)
        test_body.addWidget(
            self._hint(
                "单步测键会暂停巡逻/打怪 0.1~0.5s；暂停/急停中也可测键"
                "（临时解开仲裁器暂停，结束后自动恢复）。"
                "KMBOX/ESP32 预留，当前运行时只装配 CH9329 与 SendInput。"
            )
        )

        page.layout().addWidget(transport_card)
        page.layout().addWidget(test_card)
        page.layout().addStretch(1)
        save_bar = self._save_bar(
            primary=self._save_button(self._save_hardware, "保存硬件配置", "primary")
        )
        return self._scroll_with_save(page, save_bar)

    def _pick_single_window(self) -> None:
        """单机模式：枚举本机可见窗口，选中后填标题/进程（运行时按二者重新绑定窗口）。"""
        try:
            from vendor import ensure_paths

            ensure_paths()
            from src.core.window import WindowManager

            windows = WindowManager().list_visible_windows()
        except Exception as exc:
            self._status(f"枚举窗口失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        if not windows:
            self._status("未找到可选择的可见窗口", _ERROR)
            return
        labels = [
            f"{item.get('title', '')} | {item.get('process', '')} | "
            f"{int(item.get('width', 0))}x{int(item.get('height', 0))}"
            for item in windows
        ]
        choice, ok = QtWidgets.QInputDialog.getItem(
            self, "选择本机游戏窗口", "可见窗口（标题 | 进程 | 外框尺寸）:", labels, 0, False
        )
        if not ok or choice not in labels:
            return
        selected = windows[labels.index(choice)]
        self._hardware_fields["single_window_title"].setText(str(selected.get("title", "")))
        self._hardware_fields["single_window_process"].setText(str(selected.get("process", "")))
        self._status(
            f"已选择窗口: {selected.get('title', '')}（{selected.get('process') or '未知进程'}）；保存后下次启动生效",
            _WARN,
        )

    def _save_hardware(self) -> None:
        data = {
            "mode": str(self._hardware_fields["mode"].currentData()),
            "transport": str(self._hardware_fields["transport"].currentData()),
            "port": str(self._hardware_fields["port"].text()).strip() or "COM3",
            "baudrate": int(self._hardware_fields["baudrate"].value()),
            "dry_run": bool(self._hardware_fields["dry_run"].isChecked()),
            "wire_delay_ms": float(self._hardware_fields["wire_delay_ms"].value()),
            "single_window_title": str(self._hardware_fields["single_window_title"].text()).strip()
            or "冒险岛怀旧服",
            "single_window_process": str(self._hardware_fields["single_window_process"].text()).strip(),
        }
        try:
            save_hardware_profile(data, self._hardware_path)
        except Exception as exc:
            self._status(f"保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        mode = str(data.get("mode", "dual"))
        self._mark_saved_from_sender()
        self._status(
            f"硬件配置已保存（{'单机' if mode == 'single' else '双机'}模式；下次启动生效）", _WARN
        )

    def _post_test_keys(self, keys: list[str], hold_sec: float) -> None:
        self._command("test_keys", {"keys": list(keys), "hold_sec": float(hold_sec)})
        self._status(f"已发送测键 {keys} {hold_sec:.2f}s", _OK)

    def _post_release_all(self) -> None:
        self._command("release_all")
        self._status("已发送全松键", _OK)

    # ---- 物理标定（T6.2） -----------------------------------------------

    def _build_calibration_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()

        item_card, item_body = self._card(
            "标定项",
            "开始标定会自动暂停机器人，只接管方向/jump 键，结束后保持暂停。",
            effect="instant",
        )
        form = self._form()
        self._calib_walk = self._check("跑速与观测延迟（平地左右跑）", True)
        self._calib_jump = self._check("跳跃物理（原地跳两次）", True)
        form.addRow(self._calib_walk)
        form.addRow(self._calib_jump)
        self._calib_feet = self._spin(56.0, 0.0, 200.0, 1.0, 0)
        self._calib_feet.setToolTip("feet_offset")
        form.addRow("脚底偏移（手动确认，px）", self._calib_feet)
        self._calib_step = self._spin(10.0, 0.1, 100.0, 0.1, 2)
        self._calib_step.setToolTip("measurement_step_px")
        form.addRow("量化刻度（当前地图，px）", self._calib_step)
        item_body.addLayout(form)
        item_body.addLayout(
            self._footer(self._save_button(self._pick_current_step, "取当前地图刻度", "secondary"))
        )

        result_card, result_body = self._card("进度与结果")
        self._calib_progress = QtWidgets.QProgressBar()
        self._calib_progress.setRange(0, 100)
        self._calib_progress.setTextVisible(True)
        result_body.addWidget(self._calib_progress)
        self._calib_phase = self._hint("阶段：空闲")
        self._calib_live = self._hint("实时值：—")
        self._calib_result = self._hint("标定结果：—")
        self._calib_errors = QtWidgets.QLabel("")
        self._calib_errors.setWordWrap(True)
        self._calib_errors.setStyleSheet(f"color:{_ERROR};")
        for widget in (
            self._calib_phase,
            self._calib_live,
            self._calib_result,
            self._calib_errors,
        ):
            result_body.addWidget(widget)

        self._calib_start_button = QtWidgets.QPushButton("开始标定")
        self._calib_start_button.setObjectName("secondary")
        self._calib_cancel_button = QtWidgets.QPushButton("取消")
        self._calib_cancel_button.setObjectName("ghost")
        self._calib_apply_button = QtWidgets.QPushButton("应用结果")
        self._calib_apply_button.setObjectName("primary")
        self._calib_start_button.clicked.connect(self._post_start_calibration)
        self._calib_cancel_button.clicked.connect(self._post_cancel_calibration)
        self._calib_apply_button.clicked.connect(self._apply_calibration)
        result_body.addLayout(
            self._footer(
                self._calib_cancel_button,
                self._calib_apply_button,
                self._calib_start_button,
            )
        )
        self._calib_cancel_button.setEnabled(False)
        self._calib_apply_button.setEnabled(False)
        result_body.addWidget(
            self._hint(
                "确认结果后点“应用结果”→原子写 physics_profile.json→热重载，再手动恢复运行。"
                "feet_offset 无可靠观测量，需手动确认；measurement_step_px 默认取当前地图刻度。"
            )
        )

        # CV 人物定位标定：名牌 + 脚底 + 身体 + 特征四步走完，只保留一版标定。
        cv_card, cv_body = self._card(
            "CV 人物定位标定",
            "一个窗口四步：① 框图名牌 → ② 点脚底站立线 → ③ 框身体 → ④ 身体放大后圈特征多边形。"
            "保存会覆盖删除旧标定，并自动热加载 CV 模板；未标定时仍可打怪，只是少一路角色定位校验。",
            effect="instant",
        )
        self._cv_status = self._hint("状态：未标定（CV 走降级，靠 YOLO 主角色框）")
        cv_body.addWidget(self._cv_status)
        self._cv_open_button = QtWidgets.QPushButton("打开标定窗口")
        self._cv_open_button.setObjectName("secondary")
        self._cv_open_button.clicked.connect(self._open_player_calibration)
        cv_body.addLayout(self._footer(self._cv_open_button))
        self._refresh_cv_status()

        page.layout().addWidget(item_card)
        page.layout().addWidget(result_card)
        page.layout().addWidget(cv_card)
        page.layout().addStretch(1)
        return self._scroll(page)

    # ---- 日志页（只读统一日志总线） -------------------------------------

    _LOG_FILTERS = (("全部", 0), ("警告及以上", WARN), ("仅错误", ERROR))

    def _build_log_tab(self) -> QtWidgets.QWidget:
        page = self._tab_page()
        page.layout().setContentsMargins(SPACE_MD, SPACE_MD, SPACE_MD, SPACE_MD)
        toolbar = QtWidgets.QHBoxLayout()
        toolbar.setSpacing(SPACE_XS)
        toolbar.addWidget(QtWidgets.QLabel("级别"))
        self._log_filter = QtWidgets.QComboBox()
        for label, level in self._LOG_FILTERS:
            self._log_filter.addItem(label, level)
        self._log_filter.currentIndexChanged.connect(self._reload_log_view)
        toolbar.addWidget(self._log_filter)
        toolbar.addWidget(QtWidgets.QLabel("模块"))
        self._log_source_filter = QtWidgets.QComboBox()
        self._log_source_filter.setMinimumWidth(96)
        self._log_source_filter.addItem("全部模块", "")
        self._log_source_filter.setToolTip("按模块/标签筛选日志（随缓冲区来源动态更新）")
        self._log_source_filter.currentIndexChanged.connect(self._reload_log_view)
        toolbar.addWidget(self._log_source_filter)
        self._log_keyword = QtWidgets.QLineEdit()
        self._log_keyword.setPlaceholderText("关键词过滤…")
        self._log_keyword.setClearButtonEnabled(True)
        self._log_keyword.setMinimumWidth(80)
        self._log_keyword.setToolTip("实时按关键词筛选当前日志（匹配模块与内容，忽略大小写）")
        self._log_keyword.textChanged.connect(self._reload_log_view)
        toolbar.addWidget(self._log_keyword, 1)
        page.layout().addLayout(toolbar)

        toolbar2 = QtWidgets.QHBoxLayout()
        toolbar2.setSpacing(SPACE_XS)
        self._log_auto = QtWidgets.QCheckBox("自动滚动")
        self._log_auto.setChecked(True)
        self._log_auto.setToolTip("上滚查看历史时会自动暂停贴底；点「回到底部」恢复自动滚动")
        self._log_auto.toggled.connect(self._on_log_auto_toggled)
        toolbar2.addWidget(self._log_auto)
        toolbar2.addStretch(1)
        self._log_bottom_button = QtWidgets.QPushButton("回到底部")
        self._log_bottom_button.setObjectName("ghost")
        self._log_bottom_button.setVisible(False)
        self._log_bottom_button.setToolTip("恢复自动滚动并跳到最新日志")
        self._log_bottom_button.clicked.connect(self._log_scroll_to_bottom)
        toolbar2.addWidget(self._log_bottom_button)
        self._log_copy_button = QtWidgets.QPushButton("复制结果")
        self._log_copy_button.setObjectName("ghost")
        self._log_copy_button.setToolTip(
            "复制当前选中的日志；未选中时复制当前筛选结果到剪贴板"
        )
        self._log_export_button = QtWidgets.QPushButton("导出片段")
        self._log_export_button.setObjectName("ghost")
        self._log_export_button.setToolTip("把当前筛选出的日志另存为 UTF-8 文本文件")
        self._log_clear_button = QtWidgets.QPushButton("清空")
        self._log_clear_button.setObjectName("ghostDanger")
        self._log_clear_button.setToolTip("清空日志视图与内存缓冲（不删除磁盘日志文件，需再次点击确认）")
        self._log_open_button = QtWidgets.QPushButton("日志目录")
        self._log_open_button.setObjectName("ghost")
        self._log_open_button.setToolTip("打开日志落盘目录（不存在时自动创建）")
        self._log_copy_button.clicked.connect(self._copy_logs)
        self._log_export_button.clicked.connect(self._export_logs)
        self._log_clear_button.clicked.connect(self._on_clear_logs_clicked)
        self._log_open_button.clicked.connect(self._open_log_dir)
        for button in (
            self._log_copy_button,
            self._log_export_button,
            self._log_clear_button,
            self._log_open_button,
        ):
            button.setMinimumHeight(26)
        toolbar2.addWidget(self._log_copy_button)
        toolbar2.addWidget(self._log_export_button)
        toolbar2.addWidget(self._log_clear_button)
        toolbar2.addWidget(self._log_open_button)
        page.layout().addLayout(toolbar2)

        self._log_view = QtWidgets.QTextEdit()
        self._log_view.setObjectName("logView")
        self._log_view.setReadOnly(True)
        self._log_view.setLineWrapMode(QtWidgets.QTextEdit.NoWrap)
        self._log_view.document().setMaximumBlockCount(3000)
        self._log_view.setPlaceholderText(
            "运行后会显示启动信息、UI 指令、告警与异常；同样的内容同步写入 logs/。"
        )
        self._log_scroll_guard = False
        self._log_clear_confirm_until = 0.0
        self._log_view.verticalScrollBar().sliderMoved.connect(self._on_log_slider_moved)
        self._log_view.verticalScrollBar().valueChanged.connect(self._on_log_scroll_value)
        page.layout().addWidget(self._log_view, 1)
        log_dir = None if self._log_bus is None else self._log_bus.log_dir
        page.layout().addWidget(
            self._hint(
                f"落盘目录：{log_dir}（单文件 5MB 滚动，保留最近 5 份；最多保留 10 个日志文件，超出删最旧；相同日志 2 秒内自动折叠为 (xN)）"
                if log_dir is not None
                else "未配置落盘目录：需以 runtime --hud 启动，日志仍会显示在内存中（相同日志 2 秒内自动折叠）"
            )
        )
        return page

    def _log_min_level(self) -> int:
        try:
            return int(self._log_filter.currentData() or 0)
        except (TypeError, ValueError):
            return 0

    def _log_source(self) -> str:
        combo = getattr(self, "_log_source_filter", None)
        if combo is None:
            return ""
        return str(combo.currentData() or "")

    def _log_keyword_text(self) -> str:
        line = getattr(self, "_log_keyword", None)
        return "" if line is None else str(line.text() or "").strip().lower()

    def _log_accepts(self, entry) -> bool:
        if int(entry.level) < self._log_min_level():
            return False
        source = self._log_source()
        if source and entry.source != source:
            return False
        keyword = self._log_keyword_text()
        if keyword and keyword not in entry.message.lower() and keyword not in entry.source.lower():
            return False
        return True

    def _sync_log_sources(self) -> None:
        """把缓冲区出现过的模块补进筛选下拉框（保持当前选中项）。"""
        combo = getattr(self, "_log_source_filter", None)
        bus = self._log_bus
        if combo is None or bus is None:
            return
        existing = {str(combo.itemData(index) or "") for index in range(combo.count())}
        current = self._log_source()
        added = False
        for entry in bus.entries():
            if entry.source not in existing:
                existing.add(entry.source)
                combo.blockSignals(True)
                combo.addItem(entry.source, entry.source)
                added = True
                combo.blockSignals(False)
        if added:
            combo.blockSignals(True)
            index = combo.findData(current)
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)

    def _append_log_entry(self, entry, *, force: bool = False) -> None:
        view = getattr(self, "_log_view", None)
        if view is None:
            return
        if not force and not self._log_accepts(entry):
            return
        color = _ERROR if entry.level >= ERROR else (_WARN if entry.level >= WARN else _TEXT)
        head = f"{entry.stamp} [{entry.level_name:<5}] [{entry.source}] "
        body = "<br/>".join(
            html.escape(line) for line in str(entry.message).replace("\r", "").split("\n")
        )
        html_text = f'<span style="color:{color}">{html.escape(head)}{body}</span>'
        repeat = int(getattr(entry, "repeat_count", 1) or 1)
        base = str(entry.message)
        if repeat > 1 and " (x" in base:
            base = base.rsplit(" (x", 1)[0]
        fold_key = (int(entry.level), str(entry.source), base)
        scrollbar = view.verticalScrollBar()
        anchor = scrollbar.value()
        self._log_scroll_guard = True
        try:
            doc = view.document()
            cursor = view.textCursor()
            replace_last = (
                repeat > 1
                and getattr(self, "_log_last_key", None) == fold_key
                and doc.blockCount() > 0
            )
            if replace_last:
                # 相同日志连续折叠：原地替换最后一行（xN），不额外追加重复行。
                block = doc.lastBlock()
                cursor = QtGui.QTextCursor(block)
                cursor.movePosition(QtGui.QTextCursor.EndOfBlock, QtGui.QTextCursor.KeepAnchor)
                cursor.insertHtml(html_text)
            else:
                cursor.movePosition(QtGui.QTextCursor.End)
                if not doc.isEmpty():
                    cursor.insertBlock()
                cursor.insertHtml(html_text)
            self._log_last_key = fold_key
            if self._log_auto.isChecked():
                scrollbar.setValue(scrollbar.maximum())
            else:
                scrollbar.setValue(min(anchor, scrollbar.maximum()))
        finally:
            self._log_scroll_guard = False
        self._update_log_bottom_button()

    def _update_log_bottom_button(self) -> None:
        button = getattr(self, "_log_bottom_button", None)
        view = getattr(self, "_log_view", None)
        if button is None or view is None:
            return
        scrollbar = view.verticalScrollBar()
        show = scrollbar.maximum() > 0 and scrollbar.value() < scrollbar.maximum()
        button.setVisible(bool(show and not self._log_auto.isChecked()))

    def _on_log_slider_moved(self, value: int) -> None:
        view = getattr(self, "_log_view", None)
        if view is None:
            return
        scrollbar = view.verticalScrollBar()
        if value < scrollbar.maximum() and self._log_auto.isChecked():
            # 用户主动上滚查看历史：自动暂停贴底，显示「回到底部」。
            self._log_auto.blockSignals(True)
            self._log_auto.setChecked(False)
            self._log_auto.blockSignals(False)
        self._update_log_bottom_button()

    def _on_log_scroll_value(self, value: int) -> None:
        if getattr(self, "_log_scroll_guard", False):
            return
        self._update_log_bottom_button()

    def _on_log_auto_toggled(self, checked: bool) -> None:
        if checked:
            self._log_scroll_to_bottom()
        else:
            self._update_log_bottom_button()

    def _log_scroll_to_bottom(self) -> None:
        view = getattr(self, "_log_view", None)
        if view is None:
            return
        scrollbar = view.verticalScrollBar()
        self._log_scroll_guard = True
        try:
            scrollbar.setValue(scrollbar.maximum())
        finally:
            self._log_scroll_guard = False
        self._log_auto.blockSignals(True)
        self._log_auto.setChecked(True)
        self._log_auto.blockSignals(False)
        self._log_bottom_button.setVisible(False)

    def _refresh_logs(self) -> None:
        """按 seq 增量拉取；每帧没有新日志时只是一次整数比较。"""
        bus = self._log_bus
        if bus is None or getattr(self, "_log_view", None) is None:
            return
        latest = bus.latest_seq
        if latest <= self._log_seq:
            return
        self._sync_log_sources()
        for entry in bus.tail(self._log_seq, limit=0):
            self._append_log_entry(entry)
        self._log_seq = latest

    def _reload_log_view(self) -> None:
        """切换级别/模块/关键词过滤时用缓冲区重建，历史日志也能筛。"""
        view = getattr(self, "_log_view", None)
        if view is None or self._log_bus is None:
            return
        self._sync_log_sources()
        self._log_scroll_guard = True
        try:
            view.clear()
            self._log_last_key = None
            for entry in self._log_bus.entries():
                self._append_log_entry(entry)
        finally:
            self._log_scroll_guard = False
        self._log_seq = self._log_bus.latest_seq
        self._update_log_bottom_button()

    def _copy_logs(self) -> None:
        cursor = self._log_view.textCursor()
        if cursor.hasSelection():
            text = cursor.selectedText().replace("\u2029", "\n")
            scope = "选中日志"
        else:
            text = self._log_view.toPlainText()
            scope = "当前筛选结果"
        QtWidgets.QApplication.clipboard().setText(text)
        self._status(f"已复制{scope} {len(text.splitlines())} 行日志", _OK)

    def _export_logs(self) -> None:
        """把当前筛选结果导出为 UTF-8 文本，不改动日志缓冲与磁盘原日志。"""
        view = getattr(self, "_log_view", None)
        if view is None:
            return
        text = view.toPlainText()
        if not text.strip():
            self._status("当前没有可导出的日志", _WARN)
            return
        base_dir = None if self._log_bus is None else self._log_bus.log_dir
        target_dir = base_dir if base_dir is not None else self._config_dir / "logs"
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        default_path = target_dir / time.strftime("maplebot_export_%Y%m%d_%H%M%S.txt")
        path, _selected = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "导出当前筛选日志",
            str(default_path),
            "文本文件 (*.txt);;所有文件 (*)",
        )
        if not path:
            return
        try:
            content = text if text.endswith("\n") else text + "\n"
            Path(path).write_text(content, encoding="utf-8")
        except OSError as exc:
            self._status(f"导出日志失败：{type(exc).__name__}: {exc}", _ERROR)
            return
        self._status(f"已导出 {len(text.splitlines())} 行日志到 {path}", _OK)

    def _on_clear_logs_clicked(self) -> None:
        """清空为不可撤销操作：首次点击进入 3 秒确认态。"""
        now = time.perf_counter()
        if now < getattr(self, "_log_clear_confirm_until", 0.0):
            self._log_clear_confirm_until = 0.0
            self._log_clear_button.setText("清空")
            self._clear_logs()
            return
        self._log_clear_confirm_until = now + 3.0
        self._log_clear_button.setText("确认清空？")
        self._status("再次点击「确认清空？」清空日志视图与内存缓冲（日志文件保留）", _WARN)
        QtCore.QTimer.singleShot(3200, self._restore_log_clear_button)

    def _restore_log_clear_button(self) -> None:
        now = time.perf_counter()
        if now >= getattr(self, "_log_clear_confirm_until", 0.0):
            self._log_clear_confirm_until = 0.0
            button = getattr(self, "_log_clear_button", None)
            if button is not None:
                try:
                    button.setText("清空")
                except RuntimeError:
                    pass

    def _clear_logs(self) -> None:
        self._log_view.clear()
        self._log_last_key = None
        if self._log_bus is not None:
            # 同时清空内存缓冲，避免切换过滤条件时旧日志又“复活”；文件保留。
            self._log_bus.clear()
            self._log_seq = self._log_bus.latest_seq
        self._log_clear_confirm_until = 0.0
        button = getattr(self, "_log_clear_button", None)
        if button is not None:
            button.setText("清空")
        self._update_log_bottom_button()
        self._status("日志视图已清空（日志文件保留）", _MUTED)

    def _open_log_dir(self) -> None:
        directory = None if self._log_bus is None else self._log_bus.log_dir
        if directory is None:
            self._status("日志未配置落盘目录（需以 runtime --hud 启动）", _WARN)
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(directory.resolve()))
            )
        except Exception as exc:
            self._status(f"打开日志目录失败：{type(exc).__name__}: {exc}", _ERROR)

    def _open_player_calibration(self) -> None:
        try:
            from ui_tools.player_calibration import build_window

            # 复用引擎帧：标定窗口自开采集卡会抢设备，直接把主预览挤断流。
            window = build_window(
                frame_provider=self._frame_provider,
                on_saved=self._on_calibration_saved,
            )
            window.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
            window.destroyed.connect(self._refresh_cv_status)
            window.show()
            self._cv_window = window  # 持有引用，避免被 GC
            self._status("已打开 CV 人物定位标定窗口；保存后会自动热加载模板")
        except Exception as exc:
            self._status(f"打开标定窗口失败：{type(exc).__name__}: {exc}", _ERROR)

    def _on_calibration_saved(self) -> None:
        # 模板换了必须让引擎重建本地化器，否则预览里仍是旧标定（或一直降级）。
        self._command("reload_cv")
        self._refresh_cv_status()
        self._status("标定已保存：已请求热加载 CV 模板（只保留这一版）", _OK)

    def _refresh_cv_status(self) -> None:
        """读模板目录判断 CV 标定完整度，避免用户猜「哪一步没做」。"""
        import json

        try:
            from perception.cv_player import resolve_template_dir

            root = Path(__file__).resolve().parent.parent
            base = root / "assets" / "templates"
            resolved, layout = resolve_template_dir(base)
        except Exception as exc:
            self._cv_status.setText(f"状态：检查失败（{type(exc).__name__}）")
            return
        if resolved is None:
            self._cv_status.setText(
                "状态：未标定（CV 走降级，靠 YOLO 主角色框）— 点上面按钮框一次名牌+脚底"
            )
            return
        calibration = {}
        try:
            calibration = json.loads(
                (Path(resolved) / "player_calibration.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            calibration = {}
        marks = [
            ("名牌", (Path(resolved) / "player_nametag.png").is_file()),
            ("脚底", "nametag_feet_offset_y" in calibration),
            ("特征", (Path(resolved) / "player_profile.json").is_file()),
        ]
        summary = " ".join(f"{name}{'✓' if ok else '✗'}" for name, ok in marks)
        self._cv_status.setText(f"状态：已标定（{layout}）· {summary} · {resolved}")

    def _post_start_calibration(self) -> None:
        walk = bool(self._calib_walk.isChecked())
        jump = bool(self._calib_jump.isChecked())
        if not walk and not jump:
            self._status("至少勾选“跑速/延迟”或“跳跃物理”", _ERROR)
            return
        self._command("start_calibration", {"walk": walk, "jump": jump})
        self._status("已请求开始标定（机器人将自动暂停）", _WARN)

    def _post_cancel_calibration(self) -> None:
        self._command("cancel_calibration")
        self._status("已请求取消标定", _WARN)

    def _pick_current_step(self) -> None:
        snapshot = self._snapshot()
        step = None if snapshot is None else snapshot.measurement_step_px
        if step is None:
            self._status("当前快照没有 measurement_step_px，请先绑定地图", _WARN)
            return
        self._calib_step.setValue(float(step))
        self._status(f"已取当前地图刻度 {float(step):.2f}px", _OK)

    def _apply_calibration(self) -> None:
        info = self._calibration_info or {}
        result = dict(info.get("result") or {})
        if not result:
            self._status("还没有可应用的标定结果", _ERROR)
            return
        if info.get("active"):
            self._status("标定仍在进行，先等待完成或取消", _ERROR)
            return
        values = {
            key: result[key]
            for key in ("walk_speed", "obs_lag", "gravity", "jump_vy0", "safe_margin")
            if key in result
        }
        values["feet_offset"] = round(float(self._calib_feet.value()), 1)
        values["measurement_step_px"] = round(float(self._calib_step.value()), 2)
        from mode_profile import (
            calibration_target_path,
            materialize_effective_profile,
            normalize_mode,
        )

        hardware = load_hardware_profile(self._hardware_path)
        mode = normalize_mode(hardware.get("mode", "dual"))
        target = calibration_target_path(mode, self._config_dir, base_path=self._physics_path)
        try:
            save_physics_profile(values, target)
            if mode == "single":
                # 单机标定只写覆盖层，立即合并出生效 profile 供热重载读取；双机文件不变。
                materialize_effective_profile(
                    mode, base_path=self._physics_path, config_dir=self._config_dir
                )
        except Exception as exc:
            self._status(f"物理配置写入失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._command("reload_physics")
        label = "单机（mode_profiles/single.json）" if mode == "single" else "双机（physics_profile.json）"
        self._status(f"物理参数已写入{label}并请求热重载；确认后点“恢复运行”", _OK)

    def _refresh_buff(self, snapshot) -> None:
        info = (getattr(snapshot, "runtime", None) or {}).get("buff") or {}
        if not info:
            self._buff_status.setText("Buff 状态：—")
            return
        parts = ["启用" if info.get("enabled") else "关闭"]
        if info.get("active"):
            parts.append(
                f"正在补 {info.get('current', '')}（{buff_phase_label(str(info.get('phase', '')))}）"
            )
        parts.append(f"稳定 {int(info.get('stable_frames', 0))}/{int(info.get('stable_need', 0))}")
        if info.get("pending"):
            parts.append(f"待执行 {info['pending']}")
        if info.get("last_cast"):
            parts.append(f"上次完成 {info['last_cast']}")
        if info.get("last_failed"):
            parts.append(f"上次被打断 {info['last_failed']}")
        due = info.get("next_due_in") or {}
        if due:
            name, remaining = min(due.items(), key=lambda item: item[1])
            parts.append(f"最近到期 {name} {float(remaining):.0f}s")
        if info.get("knockback_hold"):
            parts.append("击退守卫中")
        self._buff_status.setText("Buff 状态：" + " | ".join(parts))

    def _refresh_feature_status(self, snapshot) -> None:
        """聚怪定位 / 法师瞬移运行态标签：只读 snapshot.combat，不反向触达引擎。"""
        combat = getattr(snapshot, "combat", None)
        combat = combat if isinstance(combat, dict) else {}
        features = combat.get("features")
        features = features if isinstance(features, dict) else {}
        reason = str(combat.get("reason") or "")
        cluster_label = getattr(self, "_cluster_status_label", None)
        if cluster_label is not None:
            if not features:
                cluster_text = "聚怪运行态：等待快照…"
            elif not features.get("clustering_enabled"):
                cluster_text = "聚怪运行态：未启用"
            elif reason == "cluster_settle" or float(features.get("clustering_settle_sec") or 0.0) > 0.0:
                settle = float(features.get("clustering_settle_sec") or 0.0)
                cluster_text = f"聚怪运行态：到达簇中心等待聚拢（剩余 {settle:.1f}s）"
            elif float(features.get("clustering_cooldown_sec") or 0.0) > 0.0:
                cooldown = float(features.get("clustering_cooldown_sec") or 0.0)
                cluster_text = f"聚怪运行态：失败冷却中（剩余 {cooldown:.1f}s）"
            elif reason == "cluster_lure" or features.get("clustering_lure_active"):
                cluster_text = f"聚怪运行态：走位聚怪中（原因 {reason or '—'}）"
            else:
                names = int(features.get("clustering_names") or 0)
                scope = "所有怪物" if names == 0 else f"{names} 个指定怪物"
                cluster_text = f"聚怪运行态：待命（未触发，适配 {scope}）"
            if cluster_label.text() != cluster_text:
                cluster_label.setText(cluster_text)
        tp_label = getattr(self, "_teleport_status_label", None)
        if tp_label is not None:
            if not features:
                tp_text = "瞬移运行态：等待快照…"
            elif not features.get("teleport_enabled"):
                tp_text = "瞬移运行态：未启用（勾选并填写按键后保存即生效）"
            elif not features.get("teleport_available"):
                tp_text = "瞬移运行态：已启用但当前不可用（蓝量不足/配置异常/地图不支持）"
            elif reason == "combat:teleport_confirm_wait" or features.get("teleport_active"):
                tp_text = "瞬移运行态：确认位移中…"
            elif float(features.get("teleport_cooldown_sec") or 0.0) > 0.0:
                cooldown = float(features.get("teleport_cooldown_sec") or 0.0)
                tp_text = f"瞬移运行态：冷却中（剩余 {cooldown:.1f}s）"
            else:
                key = str(features.get("teleport_key") or "—")
                tp_text = f"瞬移运行态：就绪（按键 {key}）"
            if tp_label.text() != tp_text:
                tp_label.setText(tp_text)

    def _refresh_calibration(self, snapshot) -> None:
        info = (getattr(snapshot, "runtime", None) or {}).get("calibration") or {}
        self._calibration_info = info
        active = bool(info.get("active"))
        phase = str(info.get("phase") or "idle")
        message = str(info.get("message") or "—")
        progress = int(max(0.0, min(1.0, float(info.get("progress", 0.0)))) * 100)
        self._calib_progress.setValue(progress)
        self._calib_phase.setText(f"阶段：{calib_phase_label(phase)} · {message}")
        live = info.get("live") or {}
        live_parts = []
        if "vx" in live:
            live_parts.append(f"跑速={float(live['vx']):.1f}px/s")
        if "obs_lag" in live:
            live_parts.append(f"观测延迟={float(live['obs_lag']) * 1000:.0f}ms")
        if "gravity" in live:
            live_parts.append(f"重力={float(live['gravity']):.0f}")
        if "jump_vy0" in live:
            live_parts.append(f"起跳初速={float(live['jump_vy0']):.0f}")
        self._calib_live.setText("实时值：" + ("，".join(live_parts) if live_parts else "—"))
        result = info.get("result")
        if result:
            parts = []
            for key, unit in (
                ("walk_speed", "px/s"),
                ("obs_lag", "s"),
                ("gravity", ""),
                ("jump_vy0", ""),
                ("safe_margin", "px"),
                ("measurement_step_px", "px"),
            ):
                if key in result:
                    parts.append(
                        f"{RESULT_LABELS.get(key, key)}={result[key]}{unit}"
                    )
            self._calib_result.setText("标定结果：" + "，".join(parts))
        else:
            self._calib_result.setText("标定结果：—")
        errors = info.get("errors") or []
        error_text = "；".join(str(item) for item in errors[-3:]) if errors else ""
        command_error = str(
            (getattr(snapshot, "runtime", None) or {}).get("last_command_error") or ""
        )
        if command_error and not active:
            prefix = f"指令失败：{command_error}"
            error_text = f"{error_text}；{prefix}" if error_text else prefix
        self._calib_errors.setText(error_text)
        self._calib_start_button.setEnabled(not active)
        self._calib_cancel_button.setEnabled(active)
        self._calib_apply_button.setEnabled(bool(result) and not active)
        if result is not None and result is not self._last_calib_result:
            self._last_calib_result = result
            step = result.get("measurement_step_px")
            if step is not None:
                self._calib_step.setValue(float(step))

    # ---- 地图/航点/禁用边 -----------------------------------------------

    def add_waypoint(self, x: float, y: float, plat_id: int | None) -> None:
        """拓扑画布右键入口：加入当前图的待保存航点列表。"""
        if self._map_id is None:
            self._status("当前没有绑定地图，无法添加航点", _WARN)
            return
        self._waypoints.append(
            {
                "x": round(float(x), 1),
                "y": round(float(y), 1),
                "plat_id": None if plat_id is None else int(plat_id),
                "label": "",
            }
        )
        self._fill_waypoint_table()
        self._status(f"已添加航点 x={x:.1f} plat={plat_id}（记得保存）", _WARN)

    def toggle_edge(self, key: tuple) -> None:
        """拓扑画布右键入口：切换某条边的禁用状态并立即落盘/热生效。"""
        if self._map_id is None:
            return
        if key in self._blacklist:
            self._blacklist.discard(key)
            action = "恢复"
        else:
            self._blacklist.add(key)
            action = "禁用"
        try:
            save_edge_blacklist(self._map_id, self._blacklist, self._blacklist_path)
        except Exception as exc:
            self._status(f"禁用边保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._fill_blacklist()
        self._command("reload_edge_blacklist", {"map_id": self._map_id})
        self._status(f"已{action}边 {key} 并热生效", _OK)

    def is_edge_disabled(self, key: tuple) -> bool:
        return key in self._blacklist

    def _post_set_map(self) -> None:
        value = int(self._map_spin.value())
        map_id = value if value > 0 else None
        self._command("set_map", {"map_id": map_id})
        self._status(f"已请求切图，地图 ID={map_id if map_id is not None else '跟随 OCR'}", _OK)

    def _post_follow_ocr(self) -> None:
        self._command("set_map", {"map_id": None})
        self._status("已恢复跟随小地图 OCR 识别地图", _OK)

    def delete_waypoint_near(
        self, wx: float, wy: float | None = None, tolerance_px: float = 24.0
    ) -> bool:
        """拓扑画布右键入口：删除离点击位置最近的待保存航点。"""
        best: tuple[float, int] | None = None
        for index, waypoint in enumerate(self._waypoints):
            try:
                dx = abs(float(waypoint["x"]) - float(wx))
            except (KeyError, TypeError, ValueError):
                continue
            dy = 0.0
            if wy is not None and waypoint.get("y") is not None:
                dy = abs(float(waypoint["y"]) - float(wy))
            distance = (dx * dx + dy * dy) ** 0.5
            if best is None or distance < best[0]:
                best = (distance, index)
        if best is None or best[0] > tolerance_px:
            self._status("点击位置附近没有航点（先在画布上添加）", _WARN)
            return False
        self._waypoints.pop(best[1])
        self._fill_waypoint_table()
        self._status("已删除最近航点（记得保存）", _WARN)
        return True

    def _add_current_waypoint(self) -> None:
        snapshot = self._snapshot()
        if snapshot is None or not snapshot.ready:
            self._status("还没有稳定坐标，先等状态估计就绪", _WARN)
            return
        world = snapshot.world
        self.add_waypoint(world.wx, world.wy, world.plat_id)

    def _delete_selected_waypoint(self) -> None:
        row = self._waypoint_table.currentRow()
        if 0 <= row < len(self._waypoints):
            self._waypoints.pop(row)
            self._fill_waypoint_table()

    def _save_waypoints(self) -> None:
        if self._map_id is None:
            self._status("当前没有绑定地图，无法保存航点", _WARN)
            return
        try:
            self._waypoints = self._table_waypoints()
            save_map_waypoints(self._map_id, self._waypoints, self._waypoint_path)
        except Exception as exc:
            self._status(f"航点保存失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._mark_saved_from_sender()
        self._command("reload_waypoints", {"map_id": self._map_id})
        self._status(f"已保存 {len(self._waypoints)} 个航点并请求热重载", _OK)

    def _table_waypoints(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for row in range(self._waypoint_table.rowCount()):
            def cell(column: int) -> str:
                item = self._waypoint_table.item(row, column)
                return "" if item is None else item.text().strip()

            if not cell(0):
                continue
            entry: dict[str, Any] = {"x": _as_float(cell(0), 0.0)}
            if cell(1):
                entry["plat_id"] = _as_int(cell(1), 0)
            if cell(2):
                entry["label"] = cell(2)
            if cell(3):
                entry["radius"] = _as_float(cell(3), 0.0)
            result.append(entry)
        return result

    def _clear_penalties(self) -> None:
        self._command("clear_penalties")
        self._status("已请求清空失败边惩罚表", _OK)

    def _remove_selected_edge(self) -> None:
        item = self._blacklist_list.currentItem()
        if item is None:
            return
        key = edge_key_from_list(item.data(QtCore.Qt.UserRole))
        if key is None:
            return
        self.toggle_edge(key)

    def _clear_blacklist(self) -> None:
        if self._map_id is None:
            return
        self._blacklist.clear()
        try:
            save_edge_blacklist(self._map_id, self._blacklist, self._blacklist_path)
        except Exception as exc:
            self._status(f"清空禁用边失败: {type(exc).__name__}: {exc}", _ERROR)
            return
        self._fill_blacklist()
        self._command("reload_edge_blacklist", {"map_id": self._map_id})
        self._status("已清空本图禁用边并热生效", _OK)

    # ---- 数据装载与刷新 -------------------------------------------------

    def _snapshot(self):
        if self._snapshot_provider is None:
            return None
        try:
            return self._snapshot_provider()
        except Exception:
            return None

    def _sync_banner(self) -> None:
        """暂停原因与停滞告警都隐藏时收起横幅，平时完全不占高度。"""
        visible = not (
            self._pause_reason_label.isHidden() and self._stale_label.isHidden()
        )
        self._banner.setVisible(visible)

    def _load_all(self) -> None:
        vision = read_json(self._vision_path, {}) or {}
        self._perception_fields["model_path"].setText(str(vision.get("model_path", "")))
        self._perception_fields["providers"].setText(
            ",".join(str(item) for item in (vision.get("providers") or ()))
        )
        self._perception_fields["imgsz"].setValue(_as_int(vision.get("imgsz", 800), 800))
        self._perception_fields["conf_threshold"].setValue(
            _as_float(vision.get("conf_threshold", 0.35), 0.35)
        )
        self._perception_fields["nms_iou"].setValue(
            _as_float(vision.get("nms_iou", 0.45), 0.45)
        )
        self._perception_fields["max_det"].setValue(_as_int(vision.get("max_det", 100), 100))
        self._perception_fields["hud_exclusion_rect"].setText(
            _rect_text(vision.get("hud_exclusion_rect"))
        )
        self._perception_fields["exclude_minimap"].setChecked(
            bool(vision.get("exclude_minimap", True))
        )

        capture = read_json(self._capture_path, {}) or {}
        self._capture_fields["device_index"].setValue(
            _as_int(capture.get("device_index", 0), 0)
        )
        self._capture_fields["backend"].setText(str(capture.get("backend", "dshow")))
        self._capture_fields["width"].setValue(_as_int(capture.get("width", 1920), 1920))
        self._capture_fields["height"].setValue(_as_int(capture.get("height", 1080), 1080))
        self._capture_fields["fps"].setValue(_as_int(capture.get("fps", 60), 60))
        self._capture_fields["roi"].setText(_rect_text(capture.get("roi")))

        combat = (read_json(self._combat_path, {}) or {}).get("combat") or {}
        for key, widget in self._combat_fields.items():
            widget.setValue(_as_float(combat.get(key, widget.value()), widget.value()))
        clustering = combat.get("clustering") if isinstance(combat, dict) else None
        self._load_clustering_ui(clustering if isinstance(clustering, dict) else None)
        brain = (read_json(self._combat_path, {}) or {}).get("brain") or {}
        for key, widget in self._brain_fields.items():
            widget.setChecked(bool(brain.get(key, widget.isChecked())))
        self._fill_skill_table(combat.get("skills") or [])

        safety_profile = read_json(self._safety_path, {}) or {}
        safety = safety_profile.get("safety") or {}
        for key, widget in self._safety_fields.items():
            if isinstance(widget, QtWidgets.QLineEdit):
                widget.setText(str(safety.get(key, widget.text())))
            else:
                widget.setValue(_as_float(safety.get(key, widget.value()), widget.value()))
        alerts = safety_profile.get("alerts") or {}
        self._alert_fields["enabled"].setChecked(bool(alerts.get("enabled", True)))
        self._alert_fields["scan_hz"].setValue(
            _as_float(alerts.get("scan_hz", 2.0), 2.0)
        )
        self._alert_fields["threshold"].setValue(
            _as_float(alerts.get("threshold", 0.85), 0.85)
        )
        autoclick = (safety_profile.get("safety") or {}).get("lie_detector_autoclick") or {}
        self._lie_autoclick.setChecked(bool(autoclick.get("enabled", True)))
        status_bar = safety_profile.get("status_bar") or {}
        self._status_roi.setText(_rect_text(status_bar.get("roi")))
        reconnect = safety_profile.get("reconnect") or {}
        self._reconnect_auto.setChecked(bool(reconnect.get("auto_reconnect", False)))

        event_profile = read_json(self._event_path, {}) or {}
        red_dot = event_profile.get("red_dot") or {}
        rune = event_profile.get("rune") or {}
        drops = event_profile.get("drops") or {}
        self._event_fields["enabled"].setChecked(bool(event_profile.get("enabled", True)))
        self._event_fields["red_dot_enabled"].setChecked(bool(red_dot.get("enabled", True)))
        self._event_fields["red_dot_trigger_sec"].setValue(
            _as_float(red_dot.get("trigger_sec", 3.0), 3.0)
        )
        self._event_fields["red_dot_pause_sec"].setValue(
            _as_float(red_dot.get("pause_sec", 2.0), 2.0)
        )
        self._event_fields["rune_enabled"].setChecked(bool(rune.get("enabled", True)))
        self._event_fields["rune_cooldown_sec"].setValue(
            _as_float(rune.get("cooldown_sec", 60.0), 60.0)
        )
        self._event_fields["drops_enabled"].setChecked(bool(drops.get("enabled", True)))

        hardware = load_hardware_profile(self._hardware_path)
        from mode_profile import effective_profile_dict, normalize_mode

        mode_index = self._hardware_fields["mode"].findData(str(hardware.get("mode", "dual")))
        self._hardware_fields["mode"].setCurrentIndex(max(0, mode_index))
        self._hardware_fields["single_window_title"].setText(
            str(hardware.get("single_window_title", "冒险岛怀旧服"))
        )
        self._hardware_fields["single_window_process"].setText(
            str(hardware.get("single_window_process", ""))
        )
        self._hardware_fields["wire_delay_ms"].setValue(
            _as_float(hardware.get("wire_delay_ms", 2.0), 2.0)
        )
        index = self._hardware_fields["transport"].findData(str(hardware["transport"]))
        self._hardware_fields["transport"].setCurrentIndex(max(0, index))
        self._hardware_fields["port"].setText(str(hardware["port"]))
        self._hardware_fields["baudrate"].setValue(int(hardware["baudrate"]))
        self._hardware_fields["dry_run"].setChecked(bool(hardware["dry_run"]))

        physics = effective_profile_dict(
            normalize_mode(hardware.get("mode", "dual")),
            base_path=self._physics_path,
            config_dir=self._config_dir,
        )
        self._calib_feet.setValue(_as_float(physics.get("feet_offset", 56.0), 56.0))
        self._calib_step.setValue(
            _as_float(physics.get("measurement_step_px", 10.0), 10.0)
        )

        buff = read_json(self._buff_path, {}) or {}
        if not buff:
            buff = read_json(DEFAULT_BUFF_PROFILE_PATH, {}) or {}
        window = buff.get("window") or {}
        knockback = buff.get("knockback") or {}
        self._buff_fields["enabled"].setChecked(bool(buff.get("enabled", False)))
        self._buff_fields["stable_frames"].setValue(
            _as_int(window.get("stable_frames", 6), 6)
        )
        self._buff_fields["max_vx_px"].setValue(
            _as_float(window.get("max_vx_px", 25.0), 25.0)
        )
        self._buff_fields["max_vy_px"].setValue(
            _as_float(window.get("max_vy_px", 25.0), 25.0)
        )
        self._buff_fields["min_gap_sec"].setValue(
            _as_float(buff.get("min_gap_sec", 1.0), 1.0)
        )
        self._buff_fields["retry_delay_sec"].setValue(
            _as_float(buff.get("retry_delay_sec", 2.0), 2.0)
        )
        self._buff_fields["knockback_enabled"].setChecked(
            bool(knockback.get("enabled", True))
        )
        self._buff_fields["knockback_guard_sec"].setValue(
            _as_float(knockback.get("guard_sec", 0.6), 0.6)
        )
        self._buff_fields["knockback_stable_frames"].setValue(
            _as_int(knockback.get("stable_frames", 4), 4)
        )
        self._fill_buff_table(buff.get("buffs") or [])

        self._load_guard_form(show_status=False)
        self._load_map(None)
        self._init_job_selector()

    def _fill_skill_table(self, skills: list[dict]) -> None:
        columns = SKILL_COLUMNS
        self._skill_meta = []
        self._skill_default_ranges = []
        self._filling_tables = True
        try:
            self._skill_table.setRowCount(len(skills))
            for row, skill in enumerate(skills):
                for column, key in enumerate(columns):
                    if key == "enabled":
                        self._skill_table.setItem(
                            row, column, self._check_item(bool(skill.get("enabled", True)))
                        )
                        continue
                    value = skill.get(key, "")
                    if key == "mode":
                        value = skill_mode_label(str(value))
                    elif key in (
                        "reach_x_px", "behind_x_px", "reach_y_up_px", "reach_y_down_px",
                        "cast_lock_ms", "cooldown_ms",
                    ):
                        try:
                            number = float(value)
                            value = str(int(number)) if number == int(number) else f"{number:g}"
                        except (TypeError, ValueError):
                            pass
                    cell = QtWidgets.QTableWidgetItem("" if value is None else str(value))
                    if key == "name":
                        tip_parts = []
                        if skill.get("skill_id") is not None:
                            tip_parts.append(f"技能ID={skill.get('skill_id')}")
                        if skill.get("kind"):
                            tip_parts.append(f"类别={skill.get('kind')}")
                        if skill.get("range_source"):
                            tip_parts.append(f"范围来源={skill.get('range_source')}")
                        if skill.get("source_node"):
                            tip_parts.append(str(skill.get("source_node")))
                        cell.setToolTip(" · ".join(tip_parts))
                    if key in (
                        "reach_x_px",
                        "behind_x_px",
                        "reach_y_up_px",
                        "reach_y_down_px",
                    ) and skill.get("range_source") == "missing":
                        cell.setForeground(QtGui.QBrush(QtGui.QColor(_WARN)))
                        cell.setToolTip("客户端技能目录缺少该技能范围，启用前请手填四向射程")
                    if key == "key" and skill.get("enabled", True) and not str(
                        skill.get("key") or ""
                    ).strip():
                        cell.setForeground(QtGui.QBrush(QtGui.QColor(_ERROR)))
                        cell.setToolTip("已启用但未填写游戏内按键，保存前必须填写")
                    self._skill_table.setItem(row, column, cell)
                meta = {k: v for k, v in skill.items() if k not in columns}
                self._skill_meta.append(meta)
                self._skill_default_ranges.append(
                    (
                        float(skill.get("reach_x_px") or 0.0),
                        float(skill.get("behind_x_px") or 0.0),
                        float(skill.get("reach_y_up_px") or 0.0),
                        float(skill.get("reach_y_down_px") or 0.0),
                    )
                )
        finally:
            self._filling_tables = False
        self._fit_table_columns(self._skill_table)
        if self._skill_table.rowCount() > 0:
            self._skill_table.setCurrentCell(0, 0)
        self._sync_skill_detail_from_table()
        self._update_skill_count()

    def _load_map(self, map_id: int | None) -> None:
        self._map_id = map_id
        if map_id is None:
            self._map_label.setText("当前地图：未绑定")
            self._waypoints = []
            self._blacklist = set()
        else:
            self._map_label.setText(f"当前地图：{map_id}")
            self._map_spin.setValue(int(map_id))
            self._waypoints = load_map_waypoints(map_id, self._waypoint_path)
            self._blacklist = set(load_edge_blacklist(map_id, self._blacklist_path))
        self._fill_waypoint_table()
        self._fill_blacklist()
        self._last_penalty_at = 0.0
        self._refresh_penalties()
        if hasattr(self, "_guard_rope_select"):
            self._refresh_guard_rope_options(preserve_selection=True)

    def _fill_waypoint_table(self) -> None:
        self._waypoint_table.setRowCount(len(self._waypoints))
        for row, waypoint in enumerate(self._waypoints):
            values = (
                waypoint.get("x", ""),
                waypoint.get("plat_id", ""),
                waypoint.get("label", ""),
                waypoint.get("radius", ""),
            )
            for column, value in enumerate(values):
                self._waypoint_table.setItem(
                    row, column, QtWidgets.QTableWidgetItem("" if value is None else str(value))
                )

    def _fill_blacklist(self) -> None:
        self._blacklist_list.clear()
        for key in sorted(self._blacklist, key=lambda item: (item[1] or -1, item[0], item[2] or -1)):
            action = action_label(key[0])
            rope = "" if key[3] is None else f"（绳梯 {key[3]}）"
            text = f"{action} 平台 {key[1]} → {key[2]}{rope}"
            item = QtWidgets.QListWidgetItem(text)
            item.setData(QtCore.Qt.UserRole, edge_key_to_list(key))
            self._blacklist_list.addItem(item)

    def _refresh_penalties(self) -> None:
        penalties = {}
        if self._penalty_provider is not None:
            try:
                penalties = dict(self._penalty_provider() or {})
            except Exception:
                penalties = {}
        self._penalty_table.setRowCount(len(penalties))
        for row, (key, count) in enumerate(
            sorted(penalties.items(), key=lambda item: str(item[0]))
        ):
            action, src, dst, rope = tuple(key)
            values = (action_label(action), src, dst, rope, count)
            for column, value in enumerate(values):
                self._penalty_table.setItem(
                    row,
                    column,
                    QtWidgets.QTableWidgetItem("" if value is None else str(value)),
                )

    def refresh(self, snapshot, stale_sec: float | None = None) -> None:
        """HudWindow 每次刷新调用；只更新显示，不触发任何引擎计算。"""
        self._refresh_logs()
        self._refresh_guard_status(snapshot)
        if snapshot is None:
            self._stale_label.hide()
            self._sync_banner()
            return
        if stale_sec is not None and stale_sec >= SNAPSHOT_STALE_SEC:
            self._stale_label.setText(snapshot_stale_text(stale_sec))
            self._stale_label.show()
        else:
            self._stale_label.hide()
        self._sync_banner()
        if snapshot.map_id != self._map_id:
            self._load_map(snapshot.map_id)
        now = time.perf_counter()
        self._refresh_calibration(snapshot)
        self._refresh_buff(snapshot)
        self._refresh_feature_status(snapshot)
        if now - self._last_penalty_at >= 1.0:
            self._last_penalty_at = now
            self._refresh_penalties()
        owner = str(getattr(snapshot, "control_owner", "") or "")
        # 暂停/待命以 runtime_state 为准：启动待命的 owner 是 Idle，
        # 但按钮与文案必须和真正的急停一样可“恢复运行”。
        runtime_info = getattr(snapshot, "runtime", None) or {}
        paused = bool(runtime_info.get("paused")) or owner == "Emergency"
        pause_reason = str(runtime_info.get("pause_reason") or "")
        standby_mode = bool(
            paused
            and pause_reason in ("startup", "standby")
            and not runtime_info.get("last_error")
        )
        # 自动软停手（航点全部不可达 / 感知未就绪）：bot 停手但仲裁器未冻结，外部可接管。
        soft_mode = bool(
            paused
            and pause_reason in ("patrol_exhausted", "state_not_ready", "map_changed")
            and not str(runtime_info.get("last_error") or "").startswith("emergency:")
        )
        state_key = (owner, paused, pause_reason, soft_mode)
        if state_key != self._last_owner:
            self._last_owner = state_key
            if pause_reason == "startup":
                self._owner_label.setText("待命 · 点恢复运行")
            elif pause_reason == "standby":
                self._owner_label.setText("待命 · 允许外部接管")
            elif soft_mode:
                self._owner_label.setText("已停手 · 允许外部接管")
            elif paused:
                self._owner_label.setText("已暂停")
            else:
                self._owner_label.setText(
                    f"掌权={owner_label(owner) if owner else '—'}"
                )
            badge = _OWNER_COLORS.get(owner, _MUTED)
            self._owner_label.setStyleSheet(badge_style(badge))
            self._pause_button.setEnabled(not paused)
            self._resume_button.setEnabled(paused)
            self._standby_button.setEnabled(not (paused and standby_mode))
            self._standby_button.setText("已待命" if standby_mode else "待命")
            self._standby_button.setToolTip(
                "当前已待命，Gpctrk2 可直接 start 接管"
                if standby_mode
                else "不打怪/不巡逻，但允许 Gpctrk2 等外部接管鼠标"
            )
            self._pause_button.setText("已暂停" if paused else "暂停")
            self._pause_button.setToolTip(
                "当前已暂停/急停，请先点“恢复运行”" if paused
                else "全松键并停止移动，感知与统计继续运行"
            )

        # 暂停原因与「恢复是否真正生效」：全部来自只读快照，不额外碰引擎。
        # T7.1 连接状态：共享内存出帧 + 外部接管端口（快照透传，不发起探测）。
        shm_info = getattr(snapshot, "shm", None)
        override_info = getattr(snapshot, "override", None)
        link_html = self._link_html(shm_info, override_info)
        if link_html != self._last_link_text:
            self._last_link_text = link_html
            self._link_label.setText(link_html)
            self._link_label.setToolTip(self._link_tooltip(shm_info, override_info))
        last_error = str(runtime_info.get("last_error") or "")
        last_exception = str(runtime_info.get("last_exception") or "")
        reason = str(
            last_error
            or runtime_info.get("pause_reason")
            or runtime_info.get("last_alarm")
            or ""
        )
        if last_exception and "exception" in last_error:
            reason_text = f"主循环异常：{last_exception}"
        else:
            reason_text = _reason_text(reason)
        if paused:
            self._pause_reason_label.setText(f"暂停原因：{reason_text}")
            level = self._pause_level(
                pause_reason,
                last_error,
                standby_mode=standby_mode,
                soft_mode=soft_mode,
            )
            self._apply_pause_reason_style(level)
            self._pause_reason_label.setToolTip(
                str(runtime_info.get("last_traceback") or reason or "")
            )
            self._pause_reason_label.show()
            if (
                self._resume_requested_at is not None
                and now - self._resume_requested_at >= 1.5
            ):
                self._status(f"恢复未生效：{reason_text}", _ERROR)
                self._resume_requested_at = None
        else:
            self._pause_reason_label.hide()
            if self._resume_requested_at is not None:
                self._status(f"已恢复运行（掌权={owner_label(owner) if owner else '—'}）", _OK)
                self._resume_requested_at = None
        if paused:
            suffix = "待命" if (standby_mode or soft_mode) else "急停中"
            self._map_label.setText(
                f"{self._map_label.text().split(' · ')[0]} · {suffix}"
                if self._map_id is not None
                else self._map_label.text()
            )
        elif self._map_id is not None and self._map_label.text().endswith(("· 急停中", "· 待命")):
            self._map_label.setText(f"当前地图：{self._map_id}")
        self._sync_banner()
