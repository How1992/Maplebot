"""运行时组合根（T3.5）：把六层串成一条固定步长主循环。

数据流（与《ARCHITECTURE.md》一致，单向）：

    PerceptionEngine（视觉线程，已有）
        → WorldState（第 2 层，快照）
        → Patrol（第 4 层，选航点）
        → PathPlanner（第 3 层，出 RoutePlan）
        → Navigator（第 5 层，出 KeyRequest(NAV)）
        → CommandArbiter（第 6 层，合成 desired_keys）
        → InputService → Transport（硬件）

为什么跑在视觉线程里而不是另起线程：
- 控制节拍必须跟观测节拍对齐，另起线程只会引入跨线程延迟与竞态；
- 钩子由 ``PerceptionEngine.add_tick_hook`` 注册，在每帧感知处理之后调用，
  拿到的就是本帧最新的 ``WorldState``；
- 发包仍然走 ``CommandArbiter``，急停走它的特权通道，不绕过第 6 层。

F12 急停：
- ``EmergencyHotkey`` 在系统层面注册热键，回调进 ``emergency_stop()``；
- 急停 = ``CommandArbiter.emergency_stop()``（立暂停旗 + 直连 key_up_all）+ 清空
  Navigator 路线，避免解除暂停后按旧 ``RouteStep`` 继续走。
"""

from __future__ import annotations

import json
import math
import inspect
import sys
import time
import traceback

from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain, load_brain, load_brain_profile
from brain.buff import BuffCast, BuffManager, load_buff_profile
from brain.combat import CombatDecision
from brain.event import EventManager
from brain.guard_handler import GuardHandler, GuardState
from guard_profile import normalize_guard_profile
from brain.override_guard import OverrideGuard
from brain.patrol import DEFAULT_WAYPOINT_PATH, Patrol, Waypoint, load_waypoints
from brain.safety import Safety
from brain.watchdog import (
    HeartbeatWatchdog,
    SafetyWatchdog,
    load_watchdog_params,
    occlusion_unstuck_params,
)
from world.phantom_filter import PhantomFilter
from contracts import COMBAT, EVENT, NAV, SAFETY, KeyRequest, RoutePlan, WorldState
from input.arbiter import CommandArbiter
from input.hotkey import EmergencyHotkey
from input.input_service import InputService
from input.keymap import CANONICAL_KEYS, normalize_keys
from input.transport import FocusLostError
from logbus import INFO, WARN, configure_logging, get_bus
from motion.character_actions import CharacterActions
from motion.knockback import KnockbackGuard, load_knockback_params
from motion.navigator import (
    CRESTING,
    EXEC,
    NavResult,
    Navigator,
    disabled_teleport_params,
    load_teleport_params,
)
from mobility_profile import (
    disabled_mobility_params,
    infer_config_dir,
    load_mobility_config,
    mobility_available,
    mobility_kind,
    teleport_compiled_capable,
)
from perception.guard_recognition import (
    ActiveClearTemplateMatcher,
    frame_px_to_abs,
)
from perception.shm_output import ShmFramePublisher
from planner.path_planner import PathPlanner, edge_key
from ui_tools.commands import CommandInbox, UICommand
from ui_tools.config_io import (
    DEFAULT_EDGE_BLACKLIST_PATH,
    load_edge_blacklist,
    load_hardware_profile,
    read_json,
)
from ui_tools.recording import DEFAULT_WINDOW_SEC, RingRecorder, prune_replays

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent / "config" / "physics_profile.json"
DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent / "config" / "combat_profile.json"
DEFAULT_SAFETY_PROFILE = Path(__file__).resolve().parent / "config" / "safety_profile.json"
DEFAULT_EVENT_PROFILE = Path(__file__).resolve().parent / "config" / "event_profile.json"
DEFAULT_WATCHDOG_PROFILE = Path(__file__).resolve().parent / "config" / "watchdog_profile.json"
DEFAULT_CALIBRATION_PROFILE = Path(__file__).resolve().parent / "config" / "calibration_profile.json"
DEFAULT_BUFF_PROFILE = Path(__file__).resolve().parent / "config" / "buff_profile.json"
DEFAULT_GUARD_PROFILE = Path(__file__).resolve().parent / "config" / "guard_profile.json"
DEFAULT_EDGE_BLACKLIST = DEFAULT_EDGE_BLACKLIST_PATH
_MAX_DT = 0.05          # 单帧 dt 上限（防止卡顿后一步跳太远）
_READY_TIMEOUT_SEC = 5.0
_SAFE_ROPE_MIN_LENGTH_PX = 60.0   # 过短的绳梯不作为挂绳避险目标
_MAX_COMMANDS_PER_TICK = 32
_MAX_KEY_TEST_SEC = 0.5
# 软停手原因：bot 停手但不冻结仲裁器，外部 Gpctrk2 / 人工接管仍可申请 OVERRIDE 租约。
_SOFT_PAUSE_REASONS = (
    "startup",
    "standby",
    "patrol_exhausted",
    "state_not_ready",
    "window_focus_lost",
)
# 寻路空中/爬绳步骤：EXEC/CRESTING 期间禁止 Combat 抢控制权（蓝图 T4.5：
# 仅当站稳、非起跳瞬间、非挂绳中才抢；绝不在寻路跳跃空中插队放技能）。
# DROP 的地面走边阶段由 _nav_busy_for 单独放行。
# 机动能力动作集合：以后新增闪现/冲刺只需加入这里，所有优先级/保护判断自动生效。
def _combat_action_lock_active(combat, now: float) -> bool:
    """Combat 是否仍处于不可被导航发键打断的进行中动作锁（前摇/瞬移相位）。"""
    if combat is None:
        return False
    fn = getattr(combat, "active_action_lock", None)
    if callable(fn):
        try:
            if bool(fn(now)):
                return True
        except Exception:
            pass
    # 瞬移按键/确认后的短保护窗也视为进行中动作锁：即使 preempt_starved 或关键步骤
    # 门禁把 nav_busy 置真，也必须保留 combat_action_lock_hold 让瞬移序列收尾，
    # 防止紧随其后的 TELEPORT 步骤因序列被打断而直接 teleport_failed。
    guard_fn = getattr(combat, "in_teleport_guard", None)
    if callable(guard_fn):
        try:
            if bool(guard_fn(now)):
                return True
        except Exception:
            pass
    fn = getattr(combat, "is_cast_locked", None)
    if callable(fn):
        try:
            return bool(fn(now))
        except Exception:
            return False
    return False


_MOBILITY_ACTIONS = frozenset({"TELEPORT"})
# 落地大位移动作：宽限期内即使 Navigator 已切到下一步 EXEC/ALIGN，也优先按该动作归类。
_KNOCKBACK_GRACE_ACTIONS = frozenset(
    {"JUMP", "DOWN_JUMP", "DROP", "TELEPORT", "ROPE_GRAB", "ROPE_CHAIN"}
)
_MOBILITY_ACTION_REASONS = frozenset(
    {
        "teleport",
        "teleport_hold",
        "teleport_pre_hold",
        "teleport_post_hold",
        "teleport_confirm_wait",
    }
)
_BASE_NAV_BUSY_ACTIONS = frozenset(
    {"JUMP", "DROP", "DOWN_JUMP", "ROPE_GRAB", "ROPE_CHAIN", "CLIMB", "CLIMB_DOWN"}
)
_NAV_BUSY_ACTIONS = _BASE_NAV_BUSY_ACTIONS | _MOBILITY_ACTIONS
_PRESERVABLE_ROUTE_ACTIONS = frozenset(
    {"WALK", "JUMP", "DROP", "DOWN_JUMP", "ROPE_GRAB", "CLIMB", "CLIMB_DOWN", "ROPE_CHAIN"}
) | _MOBILITY_ACTIONS
# ROPE_GRAB 进入起跑/对准发射窗的瞬态原因：即使站在地面也绝不允许 Combat 抢权打断。
# 注意不包含 ``grab_runup``：它从 EXEC 起就一路 walk 去起跳点，常是跨半张平台的长距离
# 赶路（实测 7.5s），全程锁死会让角色一路无视怪跑向航点；改为在
# ``_combat_may_preempt_runup`` 里按距起跳点 ``align_preempt_gap_px`` 门限放行远处。
_ROPE_RUNUP_PREEMPT_BLOCK_REASONS = frozenset(
    {"runup_start", "runup_align", "grab_slope_align"}
)
# 守卫消除后按最后已知位置搜寻的最大目标时效：超过后坐标已不代表守卫当前位置，
# 直接跳过搜寻（实机日志 234339 中 seen_age=17.68s 仍发起搜寻并刷 no_goal）。
_GUARD_SEARCH_MAX_SEEN_AGE_SEC = 10.0


def _rope_runup_preempt_blocked(step, nav_reason: str) -> bool:
    """ROPE_GRAB 起跑/对准发射瞬态禁止 Combat 抢权（含 monster_priority）。"""
    if str(getattr(step, "action", "") or "") != "ROPE_GRAB":
        return False
    return str(nav_reason or "") in _ROPE_RUNUP_PREEMPT_BLOCK_REASONS
# 关键寻路步骤：地面 ALIGN/EXEC 阶段允许打怪优先，但持续被 Combat 抢占超时后
# 必须临时禁止 monster_priority 抢权，强制放行 Navigator 完成动作。
_KEY_PREEMPT_ROUTE_ACTIONS = frozenset(
    {"ROPE_GRAB", "ROPE_CHAIN", "DOWN_JUMP", "TELEPORT"}
)
# monster_priority 也不能绕过 _combat_may_preempt_runup 的关键寻路动作。
_CRITICAL_PREEMPT_ROUTE_ACTIONS = _KEY_PREEMPT_ROUTE_ACTIONS | frozenset(
    {"CLIMB", "CLIMB_DOWN"}
)
# Navigator 因这些动作失败重规划后，击退守卫短暂豁免，避免失败掉落被误判为击退。
_KNOCKBACK_REPLAN_EXEMPT_REASONS = frozenset(
    {
        "grab_lost",
        "off_src_platform",
        "down_jump_stalled",
        "rope_grab_failed",
        "rope_grab_stalled",
        "rope_grab_timeout",
        "runup_failed",
        "grab_failed",
        "grab_jump_timeout",
        "grab_confirm_timeout",
        "grab_repeated_failed",
        "grab_off_platform",
        "down_jump_off_platform",
        "down_jump_failed",
        "down_jump_missed",
        "teleport_failed",
        "teleport_missed",
        "drop_failed",
        "jump_failed",
        "jump_missed",
        "chain_entry_failed",
        "chain_entry_missed",
        "chain_rope_lost",
        "chain_side_missed",
        "chain_exit_missed",
        "climb_grab_failed",
        "climb_stalled",
    }
)


def _payload_text(payload) -> str:
    """把 UI 指令 payload 压成单行 key=value 摘要（过长截断，避免日志刷屏）。"""
    if not isinstance(payload, dict) or not payload:
        return "-"
    parts: list[str] = []
    for key, value in payload.items():
        text = str(value).replace("\n", " ").replace(" ", "_")
        if len(text) > 48:
            text = text[:48] + "…"
        parts.append(f"{key}={text}")
    return ",".join(parts) or "-"


def _knockback_step_action(
    *,
    navigator_state: str,
    nav_reason: str,
    combat_reason: str,
    combat_teleport_guard: bool,
    mobility_teleport_guard: bool = False,
    step,
    recent_completed_action: str = "",
) -> str:
    """击退守卫用的动作归类：瞬移判定优先于 ALIGN→WALK 覆盖。

    - Combat 抢权执行瞬移时 Navigator 可能仍停在 ALIGN；先按 ALIGN 改写成 WALK
      会把 150px 瞬移位移误判为击退，因此瞬移优先返回 TELEPORT；
    - 计划内 JUMP/DOWN_JUMP/DROP/TELEPORT 等完成后会切到下一步 ALIGN/SETTLE，
      落地宽限期内用最近完成动作归类，避免合法落地大位移被击退守卫误判。
    """
    if nav_reason in _MOBILITY_ACTION_REASONS:
        if step is not None and step.action in _MOBILITY_ACTIONS:
            return step.action
        return "TELEPORT"
    if (
        str(combat_reason or "").startswith("combat:teleport")
        or combat_teleport_guard
        or mobility_teleport_guard
    ):
        return "TELEPORT"
    if (
        recent_completed_action
        and (
            str(recent_completed_action).upper() in _KNOCKBACK_GRACE_ACTIONS
            and navigator_state in ("ALIGN", "EXEC", "SETTLE", "IDLE")
        )
    ):
        # 步骤刚完成后的宽限期（含 landing_wait / align_* / 下跳后紧随的短 WALK EXEC / 秒切 IDLE）内，
        # 位移仍归因于刚完成的合法动作，避免下跳/跳跃落地位移被误判为击退。
        return str(recent_completed_action)
    if navigator_state == "ALIGN":
        return "WALK"
    return "" if step is None else step.action
# 这些导航结果说明角色已被下达/正在执行起跳、下跳、抓绳按键：此时即使是贴地帧也
# 不能让 Combat 插队（会覆盖按键导致起跳失效横走出台）。
# 惯性助跑的前段仍允许 Combat 先手清怪，但贴近起跳窗的最后一段由
# ``_combat_may_preempt_runup`` 单独保护，不能在起跳瞬间抢权。
# 其它地面阶段（对齐/步行/落点等待/落地）仍允许 Combat 优先出招。
_BASE_AIRBORNE_ACTION_REASONS = frozenset(
    {
        "jump",
        "jump_hold",
        "jump_confirm_wait",
        "stuck_jump",
        "stuck_jump_wait",
        "guard_block",
        "down_hold",
        "down_jump",
        "down_jump_hold",
        "grab_jump",
        "grab_jump_hold",
        "grab_confirm_wait",
        "grab_air",
        "grab_back",
        "climb",
        "climb_to_anchor",
        "climb_jump_hold",
        "climb_jump_wait",
        "climb_disembark",
        "crest_air",
        "crest_climb",
    }
)
_AIRBORNE_ACTION_REASONS = _BASE_AIRBORNE_ACTION_REASONS | _MOBILITY_ACTION_REASONS


def _nav_busy_for(step_action: str, nav_phase: str) -> bool:
    """寻路这一刻是否禁止 Combat 抢控制权（蓝图 T4.5：非空中/起跳瞬间/挂绳中）。

    DROP 的 EXEC 是「沿平台走到边缘」（实测 P16→P25 要走 560px 地面），角色仍站稳
    地面上，必须允许 Combat 打沿途的怪；只有离台进入 CRESTING 才屏蔽。
    """
    if step_action == "DROP":
        return nav_phase == CRESTING
    # 起跳/抓绳/攀爬/下跳的整段动作（含 ALIGN/助跑）默认连续执行：
    # Combat 出招会抢占移动键并让助跑超时失败；ALIGN 的长途走位由
    # ``_combat_may_preempt_runup`` 按距离门限单独放行，贴近起跳窗的微调阶段保持锁定。
    if step_action in ("JUMP", "ROPE_GRAB", "CLIMB", "CLIMB_DOWN", "DOWN_JUMP", "ROPE_CHAIN"):
        return nav_phase in ("ALIGN", "EXEC", "CRESTING")
    return step_action in _NAV_BUSY_ACTIONS and nav_phase in (EXEC, CRESTING)


# 运行日志走统一总线：UI 日志页与 logs/maplebot_*.log 共用同一份数据。
_LOG = get_bus()


def _face_lock_of(engine):
    """取 CV 适配层的锁朝向回调；模板缺失（降级）时返回 None，Combat 自动跳过。"""
    cv = getattr(engine, "cv", None)
    if cv is None or not getattr(cv, "available", False):
        return None
    return cv.lock_facing


class _IdleCombat:
    """``--no-combat`` 时的空 Combat：只保留 Brain 接口，Safety 仍可正常调度。"""

    last_reason = "combat_disabled"
    last_skill = ""
    cast_locked = False

    def is_cast_locked(self, now: float) -> bool:
        return False

    def update(self, world: WorldState, now: float, dt: float = 0.0) -> CombatDecision:
        return CombatDecision(False, None, "combat_disabled")

    def reset(self) -> None:
        pass

    def cooldown_remaining(self, now: float) -> dict[str, float]:
        return {}

    def reach_box(self) -> dict | None:
        return None


class BotRuntime:
    """固定步长主循环 + F12 急停 + 30s 现场录制。"""

    def __init__(
        self,
        engine,
        input_service: InputService,
        *,
        patrol: Patrol | None = None,
        planner_factory=None,
        recorder: RingRecorder | None = None,
        navigator: Navigator | None = None,
        hotkey: EmergencyHotkey | None = None,
        profile_path: Path | str | None = None,
        waypoint_path: Path | str | None = None,
        combat_profile_path: Path | str | None = None,
        brain: Brain | None = None,
        enable_combat: bool = True,
        safety_profile_path: Path | str | None = None,
        safety: Safety | None = None,
        enable_safety: bool = True,
        event_profile_path: Path | str | None = None,
        event: EventManager | None = None,
        enable_event: bool = True,
        watchdog_profile_path: Path | str | None = None,
        watchdog: SafetyWatchdog | None = None,
        heartbeat: HeartbeatWatchdog | None = None,
        enable_watchdog: bool = True,
        override_guard: OverrideGuard | None = None,
        enable_override: bool = True,
        enable_hotkey: bool = True,
        command_inbox: CommandInbox | None = None,
        edge_blacklist_path: Path | str | None = None,
        calibration_profile_path: Path | str | None = None,
        buff_profile_path: Path | str | None = None,
        enable_buff: bool = True,
        buff: BuffManager | None = None,
        guard_profile_path: Path | str | None = None,
        enable_guard: bool = True,
        guard_handler: GuardHandler | None = None,
        knockback: KnockbackGuard | None = None,
        clock=None,
        auto_start: bool = True,
        mode: str = "dual",
        base_physics_path: Path | str | None = None,
        config_dir: Path | str | None = None,
    ) -> None:
        self._engine = engine
        self._input = input_service
        self._arbiter = CommandArbiter(input_service)
        # 运行模式：dual 双机 / single 单机；单机标定覆盖层在 reload_physics 时重新合并。
        self._mode = "single" if str(mode).strip().lower() == "single" else "dual"
        self._base_physics_path = (
            Path(base_physics_path) if base_physics_path is not None else None
        )
        self._config_dir = Path(config_dir) if config_dir is not None else None
        # T6.1 UI→Engine 单向指令通道：UI 只 post，tick 内单线程 drain 执行。
        self._inbox = command_inbox if command_inbox is not None else CommandInbox()
        self.command_log: list[str] = []
        self._log_state: dict[str, str] = {}
        self.last_command_error = ""
        self._enable_combat = bool(enable_combat)
        self._enable_safety = bool(enable_safety)
        self._enable_event = bool(enable_event)
        self._edge_blacklist_path = (
            Path(edge_blacklist_path)
            if edge_blacklist_path is not None
            else DEFAULT_EDGE_BLACKLIST
        )
        self._calibration_profile_path = (
            Path(calibration_profile_path)
            if calibration_profile_path is not None
            else DEFAULT_CALIBRATION_PROFILE
        )
        self._calibration = None
        self._calibration_arbiter_was_paused = False
        self._calibration_keys: tuple[str, ...] = ()
        # T6.3 Buff / 击退守卫
        self._buff_profile_path = (
            Path(buff_profile_path) if buff_profile_path is not None else DEFAULT_BUFF_PROFILE
        )
        self._enable_buff = bool(enable_buff)
        self._buff = buff
        self._knockback = knockback
        self.buff_error = ""
        self._buff_active = False
        self._buff_cast: BuffCast | None = None
        self._buff_press_until = 0.0
        self._buff_until = 0.0
        self._knockback_hold = False
        if self._enable_buff and (self._buff is None or self._knockback is None):
            try:
                buff_profile = load_buff_profile(self._buff_profile_path)
                if self._buff is None:
                    self._buff = BuffManager(buff_profile)
                if self._knockback is None:
                    self._knockback = KnockbackGuard(
                        load_knockback_params(buff_profile["knockback"])
                    )
            except Exception as exc:
                self.buff_error = f"{type(exc).__name__}: {exc}"
        self._key_test: dict | None = None
        self.last_pause_reason = ""
        self.last_exception = ""
        self.last_traceback = ""
        self._profile_path = Path(profile_path) if profile_path is not None else DEFAULT_PROFILE_PATH
        self._waypoint_path = (
            Path(waypoint_path) if waypoint_path is not None else DEFAULT_WAYPOINT_PATH
        )
        self.teleport_error = ""
        self._teleport_params = self._load_teleport_config(self._profile_path)
        self._teleport_available = False
        # MP 低蓝禁用的迟滞状态：跌破 min_mp_pct 后锁定关闭，需回升到 resume 阈值才恢复。
        self._teleport_mp_blocked = False
        actions = CharacterActions(profile_path=self._profile_path, valid_keys=CANONICAL_KEYS)
        self._navigator = navigator if navigator is not None else Navigator(
            actions=actions,
            profile_path=self._profile_path,
            submit=self._arbiter.submit,
            teleport=self._teleport_params,
            valid_keys=CANONICAL_KEYS,
        )
        self._patrol = patrol if patrol is not None else Patrol(profile_path=self._profile_path)
        self._patrol.set_surface_lookup(self._patrol_surface_y)
        self._explicit_waypoints = patrol is not None
        # 当前地图的完整航点（多强连通地图按站立平台动态裁剪可达子集，不丢原始配置）。
        self._map_waypoints: list[Waypoint] = list(self._patrol.waypoints)
        self._planner_factory = planner_factory
        self._recorder = recorder if recorder is not None else RingRecorder(DEFAULT_WINDOW_SEC)
        # T4.5 四级抢占：Combat 可临时接管控制权，交还时强制重置导航瞬态。
        self._combat_profile_path = (
            Path(combat_profile_path) if combat_profile_path is not None else DEFAULT_COMBAT_PROFILE
        )
        # 静态背景装饰假阳性过滤（纯视觉/世界模型）：缺失或关闭时优雅降级放行。
        self.phantom_filter_error = ""
        self._phantom_filter: PhantomFilter | None = None
        try:
            self._phantom_filter = PhantomFilter(profile_path=self._combat_profile_path)
            self._phantom_filter.set_platform_lookup(self._phantom_platform_lookup)
        except Exception as exc:
            self.phantom_filter_error = f"{type(exc).__name__}: {exc}"
        self._safety_profile_path = (
            Path(safety_profile_path) if safety_profile_path is not None else DEFAULT_SAFETY_PROFILE
        )
        self._watchdog_profile_path = (
            Path(watchdog_profile_path)
            if watchdog_profile_path is not None
            else DEFAULT_WATCHDOG_PROFILE
        )
        # T5.4 看门狗：配置缺失只关闭看门狗，跑图/打怪主链照常。
        self._watchdog_params: dict | None = None
        self.watchdog_error = ""
        if enable_watchdog:
            try:
                self._watchdog_params = load_watchdog_params(path=self._watchdog_profile_path)
            except Exception as exc:
                self.watchdog_error = f"{type(exc).__name__}: {exc}"
        # 遮挡脱困（独立于 replans）：锚点持续丢失 + 小地图正常 + 位移停滞时触发。
        self._occlusion_unstuck_since: float | None = None
        self._occlusion_unstuck_until = 0.0
        self._occlusion_unstuck_ready_at = 0.0
        self._occlusion_unstuck_count = 0
        self._occlusion_unstuck_action = "idle"
        self._occlusion_unstuck_keys: tuple[str, ...] = ()
        self._occlusion_pos_samples: list[tuple[float, float, float]] = []
        self._anchor_diag_log_at = float("-inf")
        # 最近一次锚点时间轴重置时刻（pause/standby/resume/map_change 等）：用于识别
        # 待命期间发布、仍携带旧 anchor_lost_sec 的过期快照，避免恢复首帧误触发遮挡脱困。
        self._anchor_tracking_reset_at = float("-inf")
        self._anchor_diag_last_source = ""
        self._anchor_diag_last_action = ""
        self._last_anchor_diag: dict = {
            "anchor_source": "none",
            "anchor_lost_sec": 0.0,
            "cv_miss_reason": "",
            "occlusion_unstuck_action": "idle",
            "occlusion_unstuck_count": 0,
        }
        self._watchdog = watchdog
        if (
            self._watchdog is None
            and self._watchdog_params is not None
            and self._watchdog_params.get("enabled")
        ):
            try:
                self._watchdog = SafetyWatchdog(params=self._watchdog_params)
            except Exception as exc:
                self.watchdog_error = f"{type(exc).__name__}: {exc}"
        # T5.1 Safety：配置缺失只关闭安全锁，跑图/打怪主链照常。
        self._safety = safety
        self.safety_error = ""
        if self._safety is None and enable_safety:
            try:
                self._safety = Safety(
                    profile_path=self._safety_profile_path,
                    map_ready_provider=self._game_ready,
                    watchdog=self._watchdog,
                )
            except Exception as exc:
                self.safety_error = f"{type(exc).__name__}: {exc}"
        # T5.3 Event：地图事件缺失只关闭 Event，跑图/打怪主链照常。
        self._event_profile_path = (
            Path(event_profile_path) if event_profile_path is not None else DEFAULT_EVENT_PROFILE
        )
        self._event = event
        self.event_error = ""
        if self._event is None and enable_event:
            try:
                self._event = EventManager(profile_path=self._event_profile_path)
            except Exception as exc:
                self.event_error = f"{type(exc).__name__}: {exc}"
        self._brain = brain
        self.brain_error = ""
        if self._brain is None and enable_combat:
            try:
                self._brain = load_brain(
                    profile_path=self._combat_profile_path,
                    face_lock=_face_lock_of(engine),
                    safety=self._safety,
                    event=self._event,
                    buff=self._buff,
                )
            except Exception as exc:
                # 战斗配置缺失只关闭 Combat，跑图主链照常。
                self.brain_error = f"{type(exc).__name__}: {exc}"
        if self._brain is None and (
            (enable_safety and self._safety is not None)
            or (enable_event and self._event is not None)
        ):
            # --no-combat / 战斗配置失败时，Safety 与 Event 仍必须由 Brain 调度。
            try:
                section = load_brain_profile(self._combat_profile_path)
            except Exception:
                section = {
                    "safety_enabled": True,
                    "event_enabled": True,
                    "combat_enabled": False,
                    "handover_reset_nav": True,
                }
            section = dict(section)
            section["safety_enabled"] = bool(enable_safety and self._safety is not None)
            section["event_enabled"] = bool(enable_event and self._event is not None)
            section["combat_enabled"] = False
            self._brain = Brain(
                combat=_IdleCombat(),
                profile={"brain": section},
                safety=self._safety,
                event=self._event,
                buff=self._buff,
            )
        # 防挂机怪物守卫：独立配置与状态机，Brain 在 Safety/Event 后、Combat 前仲裁。
        self._guard_profile_path = (
            Path(guard_profile_path)
            if guard_profile_path is not None
            else DEFAULT_GUARD_PROFILE
        )
        self._guard_handler = guard_handler
        self.guard_error = ""
        if self._guard_handler is None and enable_guard:
            try:
                self._guard_handler = GuardHandler(
                    profile_path=self._guard_profile_path,
                    platform_bounds_provider=self._guard_platform_bounds,
                )
            except Exception as exc:
                self.guard_error = f"{type(exc).__name__}: {exc}"
        if self._brain is not None and self._guard_handler is not None:
            setter = getattr(self._brain, "set_guard", None)
            if callable(setter):
                setter(self._guard_handler)
        self._wire_guard_confirm_provider()
        self._guard_route_active = False
        self._guard_route_kind = ""
        self._guard_escape_retry_until = 0.0
        self._guard_chase_replan_until = 0.0
        self._guard_kill_hold_until = 0.0
        self._guard_last_state = None
        self._guard_nav_resume_pending = False
        self._guard_rope_evading = False
        self._guard_rope_hold = False
        self._guard_safe_rope_id: int | None = None
        self._guard_rope_target_y: float | None = None
        self._guard_rope_warned_map: str | None = None
        self._active_clear: dict | None = None
        self._active_clear_last_started_at = float("-inf")
        self._active_clear_last_result = ""
        self._active_clear_phase = "IDLE"
        self._active_clear_last_retries = 0
        self._active_clear_matcher = ActiveClearTemplateMatcher()
        self._current_frame = None
        # T5.1 OverrideGuard：只经 CommandArbiter 的 OVERRIDE 租约透传，不碰 InputService。
        self._override_guard = override_guard
        self.override_error = ""
        if self._override_guard is None and enable_override:
            try:
                self._override_guard = OverrideGuard(
                    self._arbiter,
                    profile_path=self._safety_profile_path,
                    geometry_provider=self.capture_geometry,
                )
            except Exception as exc:
                self.override_error = f"{type(exc).__name__}: {exc}"
        self._install_combat_bounds()
        self._inject_patrol_target_filter()
        self._override_was_active = False
        # 软停手（待命/航点不可达/感知未就绪）期间若外部接管过，租约释放后自动恢复。
        self._soft_lease_active = False
        if self._brain is not None and self._buff is None:
            # 注入的 Brain 若自带 BuffManager，runtime 复用它做状态展示/回写。
            self._buff = getattr(self._brain, "buff", None)
        self._engine_map_id: int | None = None
        self._planner: PathPlanner | None = None
        # 时钟可注入：单测里用假时钟推进，才能验证「0.4s 超时→重规划」这类时序逻辑。
        self._clock = clock if clock is not None else time.perf_counter
        if self._guard_handler is not None:
            clock_setter = getattr(self._guard_handler, "set_clock", None)
            if callable(clock_setter):
                clock_setter(self._clock)
        self._last_ts: float | None = None
        self._running = False
        self._paused = False
        self._ready_at: float | None = None
        self._last_status_report = float("-inf")
        self._last_status_report_state = ""
        self.last_error = ""
        self.hotkey_warning = ""
        self.plans = 0
        self._route_failures = 0
        # 同一 TELEPORT 边连续 teleport_failed 计数与临时禁用截止时刻：达到阈值后
        # 回退 ROPE_GRAB/CLIMB/WALK 等普通边，避免原地零间隔连炸。
        self._teleport_fail_streak: dict[tuple, dict] = {}
        self._teleport_edge_ban_until: dict[tuple, float] = {}
        self._teleport_banned_keys: frozenset = frozenset()
        # 短时连续 teleport_failed 熔断：临时禁用全部 TELEPORT 边回退普通边。
        self._teleport_recent_fail_times: list[float] = []
        self._teleport_global_ban_until = 0.0
        self._teleport_global_blocked = False
        # 同一条 DOWN_JUMP 边重复对齐超时/失败（含 step_timeout）的计数与临时禁用：
        # 连续失败后短期内绕行其它边，收口「重规划又回到同一下跳边」的循环。
        self._down_jump_fail_streak: dict[tuple, dict] = {}
        self._down_jump_edge_ban_until: dict[tuple, float] = {}
        # 最近一次可用状态栏 MP 百分比：热重载瞬移配置时用于同步/复位 MP 迟滞状态。
        self._last_mp_pct: float | None = None
        # 航点级连续重规划计数（不因中途单步成功而清零，只有航点推进才清零）：
        # 防止跨层多步路线反复「走两步→失败→重规划」在同一航点无限死循环。
        self._waypoint_replans = 0
        self._waypoint_start_pending = False
        self._last_reanchor_at = float("-inf")
        # 每个平台最近一次被重锚的时间：防止在几个平台之间被反复击退时原地打转。
        self._reanchor_platform_at: dict[int, float] = {}
        # 跨平台连续重锚时间窗：短时间多次重锚（相邻平台互踢）严格节流。
        self._reanchor_window: list[float] = []
        # 重锚后的短暂热点锁定：锁住当前平台/航点索引，防止同帧被 hotspot 覆盖。
        self._reanchor_lock_until = 0.0
        self._reanchor_lock_plat: int | None = None
        self._reanchor_lock_index: int | None = None
        # 重锚后的首次 _start_route 必须跳过 hotspot 改写（不依赖时钟同源，兼容测试注入）。
        self._reanchor_lock_pending = False
        # Navigator 刚报 finished/done 的同航点短暂防抖（以 Patrol 推进为优先）。
        self._finished_waypoint_index = -1
        self._finished_waypoint_until = 0.0
        self._finished_waypoint_at = 0.0
        self._finished_waypoint_x: float | None = None
        self._finished_waypoint_plat: int | None = None
        # 击退日志用上一帧世界坐标（用于记录本次触发实际位移 dx/dy）。
        self._last_obs_wx: float | None = None
        self._last_obs_wy: float | None = None
        # MP 持续偏低节流提醒。
        self._low_mp_since = 0.0
        self._low_mp_last_warn = float("-inf")
        self._low_mp_warn_cfg: dict | None = None
        # Navigator 失败重规划后的击退守卫豁免截止时刻。
        self._knockback_exempt_until = 0.0
        # 未落地前延长豁免的最大兜底截止时刻（防止无限豁免）。
        self._knockback_exempt_cap_until = 0.0
        # 当前关键寻路步骤被 Combat 持续抢占的累计时长与步骤标识。
        # _step_preempt_elapsed：单轮防抖/软上限计时（进入短禁抢窗后清零）；
        # _step_preempt_total：当前步骤累计被抢占总时长（只随步骤切换/重规划清零），
        # 用作 route_preempt_starved 硬超时判据，防止软上限反复清零使硬超时永远不触发。
        self._step_preempt_key: tuple | None = None
        self._step_preempt_elapsed = 0.0
        self._step_preempt_total = 0.0
        # 触发过 route_preempt_starved 的 ROPE_GRAB 步骤键：当步整个 grab_runup
        # 期间临时禁止 Combat 抢占，避免反复打断助跑拖成 step_timeout。
        self._grab_runup_preempt_lock_token: tuple | None = None
        # DOWN_JUMP ALIGN 抢断超时后的禁抢防抖截止时刻。
        self._down_align_guard_until = 0.0
        # TELEPORT ALIGN 抢断/交还后的短禁抢防抖截止时刻与当前步骤键。
        self._teleport_align_guard_until = 0.0
        self._teleport_align_guard_key: tuple | None = None
        # 上一控制帧的导航状态/动作：识别 ROPE_GRAB 刚退回 ALIGN 的下落瞬态。
        self._knockback_prev_nav_state = ""
        self._knockback_prev_step_action = ""
        # state_not_ready 自动恢复探测缓存，避免暂停期间每帧重复加载拓扑/航点。
        self._state_resume_probe_key: tuple | None = None
        # Combat 轻微交还(no_target/out_of_range)后的同平台 WALK 短暂停顿保护。
        self._combat_handover_walk_hold = False
        # 是否正在用空 COMBAT 请求兜住“Brain 已交还 Patrol、但 Combat 前摇/瞬移锁仍在”的窗口。
        self._combat_action_lock_hold = False
        self._last_patrol_index = -1
        self._nav_travel_until = 0.0
        # 航点推进计时日志：用于量化每段耗时（leg 耗时写 logs/maplebot_*.log）。
        self._wp_log_index = -1
        self._wp_log_at = 0.0
        self.ticks = 0
        self.last_combat_reason = ""
        # 战斗决策追踪：排查「一直朝一个方向空打」这类问题，只记变化 + 1s 心跳。
        self._combat_trace_reason = ""
        self._combat_trace_at = 0.0
        self._combat_trace_path = Path(__file__).resolve().parent / "logs" / "combat_trace.log"
        # 玩家框追踪：CV/YOLO 框「乱飞」时用它判断是哪一层认错人、vendor 有没有在拒绝。
        self._player_trace_at = 0.0
        self._player_trace_path = Path(__file__).resolve().parent / "logs" / "player_trace.log"
        self.hotkey = hotkey if hotkey is not None else (
            EmergencyHotkey(self.emergency_stop) if enable_hotkey else None
        )
        # T5.4 心跳兜底：感知线程长期不回调 tick 时，通过仲裁器急停。
        self._heartbeat = heartbeat
        if (
            self._heartbeat is None
            and self._watchdog_params is not None
            and self._watchdog_params.get("heartbeat", {}).get("enabled")
        ):
            try:
                self._heartbeat = HeartbeatWatchdog(
                    self._watchdog_params["heartbeat"],
                    on_stall=self._on_heartbeat_stall,
                    should_check=lambda: self._running and not self._paused,
                    clock=self._clock,
                )
            except Exception as exc:
                self.watchdog_error = f"{type(exc).__name__}: {exc}"
        self.alarms: list[str] = []
        self.last_alarm = ""
        # 测谎完成弹窗自动点击：同一次弹窗内节流，弹窗消失后自动复位。
        self._lie_click_count = 0
        self._lie_last_click_at = 0.0
        self._lie_click_exhausted = False
        if not auto_start:
            # 启动待命：感知采集、共享内存输出、外部接管服务照常启动，
            # 但本机巡逻/打怪不自动开始，等用户点“恢复运行”再接管。
            self._paused = True
            self.last_pause_reason = "startup"

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        _LOG.info("runtime", "主循环启动")
        self._engine.add_tick_hook(self.tick)
        if self.hotkey is not None:
            self.hotkey.start()
            # 热键注册失败/被占用必须让上层看见，否则急停等于没有。
            self.hotkey_warning = getattr(self.hotkey, "warning", "") or ""
        if self._override_guard is not None:
            try:
                self._override_guard.start()
            except OSError as exc:
                self.override_error = f"{type(exc).__name__}: {exc}"
        if self._heartbeat is not None:
            self._heartbeat.start()

    def stop(self) -> None:
        if self._running:
            _LOG.info("runtime", "主循环停止")
        self._running = False
        self._key_test = None
        self._finish_active_clear("stop", self._clock(), release=False)
        self._reset_guard_runtime_state(clear_plan=False)
        if self._buff_active:
            self._cancel_buff(self._clock(), "stop")
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        if self._calibration is not None and self._calibration.active:
            self._calibration.cancel("停止")
        self._calibration_keys = ()
        self._calibration_arbiter_was_paused = False
        if self.hotkey is not None:
            self.hotkey.stop()
        if self._heartbeat is not None:
            self._heartbeat.stop()
        if self._override_guard is not None:
            # 先释放接管租约并全松，再走急停，顺序不能反。
            self._override_guard.stop()
        self._arbiter.emergency_stop()

    # ---- 对外状态 -------------------------------------------------------

    @property
    def arbiter(self) -> CommandArbiter:
        return self._arbiter

    @property
    def navigator(self) -> Navigator:
        return self._navigator

    @property
    def patrol(self) -> Patrol:
        return self._patrol

    @property
    def recorder(self) -> RingRecorder:
        return self._recorder

    @property
    def command_inbox(self) -> CommandInbox:
        """T6.1：UI 只通过它 post 指令，不直接调用任何运行时方法。"""
        return self._inbox

    def penalties_snapshot(self) -> dict:
        """只读失败边惩罚表（UI 表格消费；返回副本）。"""
        planner = self._planner
        if planner is None:
            return {}
        try:
            return planner.penalties()
        except AttributeError:
            return {}

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def running(self) -> bool:
        return self._running

    def heavy_perception_enabled(self) -> bool:
        """是否允许跑 YOLO/CV/光流等重感知（性能方案三）。

        待命/暂停且没有外部接管时只保留采集、共享内存、小地图、状态栏与预览；
        Gpctrk2 接管（租约归属为空）时 bot 被冻结，也可停掉重感知；人工接管
        （owner=manual）保留视觉叠加；标定期间始终开启。
        """
        if self._calibration is not None and self._calibration.active:
            return True
        if self._arbiter.lease_active:
            return self._arbiter.override_owner == "manual"
        return not self._paused

    @property
    def map_id(self) -> int | None:
        return self._engine_map_id

    @property
    def brain(self) -> Brain | None:
        return self._brain

    @property
    def override_guard(self) -> OverrideGuard | None:
        return self._override_guard

    @property
    def guard_handler(self) -> GuardHandler | None:
        return self._guard_handler

    def guard_state(self) -> dict:
        handler = self._guard_handler
        if handler is None:
            state = {"enabled": False, "state": "IDLE"}
        else:
            state = dict(handler.state_dict())
        state["error"] = self.guard_error
        vision = getattr(self._engine, "vision", None)
        recognizer = getattr(vision, "guard_recognizer", None) if vision is not None else None
        info: dict = {}
        if recognizer is not None:
            getter = getattr(recognizer, "state", None)
            if callable(getter):
                try:
                    info = getter() or {}
                except Exception as exc:
                    if not state["error"]:
                        state["error"] = f"{type(exc).__name__}: {exc}"
        if info:
            state["template_available"] = bool(info.get("template_available", False))
            state["rules_count"] = int(info.get("rules", 0) or 0)
        else:
            profile = getattr(handler, "profile", {}) if handler is not None else {}
            guards = profile.get("guards") if isinstance(profile, dict) else ()
            state["template_available"] = False
            state["rules_count"] = len(guards or ())
        rope_cfg = self._guard_rope_config()
        safe_rope_id = self._guard_safe_rope_id
        if safe_rope_id is None and str(rope_cfg.get("rope_mode", "")) == "manual":
            safe_rope_id = rope_cfg.get("rope_id")
        try:
            rope_y_pct = float(rope_cfg.get("y_pct", 75.0))
        except (TypeError, ValueError):
            rope_y_pct = 75.0
        handler_rope_evading = bool(
            getattr(handler, "rope_evading", False) if handler is not None else False
        )
        state["safe_rope_id"] = safe_rope_id
        state["safe_rope_y_pct"] = rope_y_pct
        state["rope_evading"] = bool(
            self._guard_rope_evading or self._guard_rope_hold or handler_rope_evading
        )
        state["active_clear_phase"] = (
            str(self._active_clear.get("phase") or self._active_clear_phase or "IDLE")
            if self._active_clear is not None
            else "IDLE"
        )
        state["active_clear_source"] = (
            str(self._active_clear.get("source") or "")
            if self._active_clear is not None
            else ""
        )
        state["active_clear_last_reason"] = self._active_clear_last_result
        state["active_clear_retries"] = (
            int(self._active_clear.get("retries", 0) or 0)
            if self._active_clear is not None
            else int(getattr(self, "_active_clear_last_retries", 0) or 0)
        )
        active_clear = self._active_clear
        if active_clear is not None and active_clear.get("mode") == "steps":
            state["active_clear_step_index"] = int(
                active_clear.get("step_index", -1)
            )
            state["active_clear_step_type"] = str(
                active_clear.get("step_type") or ""
            )
        else:
            state["active_clear_step_index"] = -1
            state["active_clear_step_type"] = ""
        return state

    def capture_geometry(self) -> dict | None:
        """当前采集几何（窗口自动定位后 frame_origin 动态变化），采集源不支持时为 None。"""
        getter = getattr(self._engine, "capture_geometry", None)
        if not callable(getter):
            return None
        try:
            info = getter()
        except Exception:
            return None
        return info if isinstance(info, dict) else None

    @property
    def safety(self) -> Safety | None:
        return self._safety

    @property
    def event(self) -> EventManager | None:
        return self._event

    def event_state(self) -> dict:
        return {} if self._event is None else self._event.state()

    @property
    def watchdog(self) -> SafetyWatchdog | None:
        return self._watchdog

    @property
    def heartbeat(self) -> HeartbeatWatchdog | None:
        return self._heartbeat

    def watchdog_state(self) -> dict:
        if self._watchdog is None:
            return {}
        state = self._watchdog.state()
        if self._heartbeat is not None:
            state["heartbeat"] = self._heartbeat.state()
        return state

    def override_state(self) -> dict:
        """T5.1 接管态（UIStateSnapshot.override / 顶栏指示灯数据源）。"""
        guard = self._override_guard
        if guard is None:
            return {"enabled": False, "active": False, "lease_active": False}
        info = guard.state()
        info["lease_active"] = self._arbiter.lease_active
        return info

    def safety_state(self) -> dict:
        return {} if self._safety is None else self._safety.state()

    def _game_ready(self) -> bool:
        """T5.2 重连完成判据（可选）：世界状态就绪且状态栏血蓝条真实可见。"""
        snapshot = self._engine.latest_snapshot()
        if snapshot is None or not snapshot.ready:
            return False
        bar = getattr(snapshot, "status_bar", None)
        return bool(bar is not None and bar.available and not bar.occluded)

    def _state_not_ready_limit(self) -> float | None:
        if self._watchdog_params is None:
            return None
        heartbeat = self._watchdog_params.get("heartbeat") or {}
        if not heartbeat.get("enabled"):
            return None
        return max(0.0, float(heartbeat.get("state_not_ready_sec", 12.0)))

    def _map_resume_capable(self, map_id: int | None) -> bool:
        """切回有效地图时是否具备本地航点/自动航点与可规划拓扑。"""
        if map_id is None:
            return False
        try:
            mid = int(map_id)
        except (TypeError, ValueError):
            return False
        if mid <= 0:
            return False
        factory = self._planner_factory or (
            lambda target: PathPlanner.from_compiled_dir(
                target, profile_path=self._profile_path
            )
        )
        try:
            planner = factory(mid)
        except Exception:
            return False
        if planner is None:
            return False
        configured = load_waypoints(mid, self._waypoint_path)
        if not configured and not self._explicit_waypoints:
            compiled = getattr(planner, "compiled", None)
            if compiled is not None:
                try:
                    from planner.spawn_waypoints import auto_waypoints_for_map

                    items, _ = auto_waypoints_for_map(compiled, mid)
                    configured = list(items or [])
                except Exception:
                    configured = []
        if not configured and not (self._explicit_waypoints and self._map_waypoints):
            return False
        return True

    def _maybe_auto_resume_state_not_ready(self) -> bool:
        """state_not_ready 软停手后切回有有效航点/拓扑的 ready 地图时自动恢复。"""
        if self.last_pause_reason != "state_not_ready":
            return False
        if self._arbiter.lease_active:
            return False
        if str(self.last_error).startswith("emergency:"):
            return False
        snapshot = self._engine.latest_snapshot()
        if snapshot is None or not snapshot.ready or snapshot.map_id is None:
            return False
        try:
            mid = int(snapshot.map_id)
        except (TypeError, ValueError):
            return False
        key = (mid,)
        if key == self._state_resume_probe_key:
            return False
        self._state_resume_probe_key = key
        if not self._map_resume_capable(mid):
            return False
        self._ready_at = None
        _LOG.log_event(
            INFO,
            "runtime",
            "状态恢复且地图有有效航点/拓扑，自动恢复运行",
            reason="state_not_ready",
            map_id=mid,
        )
        self.resume()
        return True

    def _report_status_bar(self, world: WorldState, now: float) -> None:
        """状态栏诊断：识别成功只报一次；未识别每 60s 报一次几何信息。"""
        reader = getattr(self._engine, "status_bar", None)
        if reader is None:
            return
        bar = getattr(world, "status_bar", None)
        state = reader.state()
        if bar is not None and bar.available:
            key = "ok"
            if self._last_status_report_state != "ok":
                print(
                    f"[run] 状态栏识别: HP {bar.hp_pct}% MP {bar.mp_pct}%"
                    f" rects={state.get('rects')}"
                )
        else:
            key = "occluded" if (bar is not None and bar.occluded) else "unavailable"
            if now - self._last_status_report < 60.0:
                return
            print(
                f"[warn] 状态栏未识别({key}): reason={state.get('reason')}"
                f" rects={state.get('rects')} auto={state.get('auto')}"
                f" frame={state.get('frame_size')}"
            )
        self._last_status_report = now
        self._last_status_report_state = key

    def combat_state(self) -> dict:
        """T4.6 视觉监控页用：Brain 掌权层 + Combat 运行态（只读字典）。"""
        brain = self._brain
        if brain is None:
            return {}
        combat = brain.combat
        now = self._clock()
        feature_fn = getattr(combat, "runtime_state", None)
        features = feature_fn(now) if callable(feature_fn) else {}
        reach = combat.reach_box()
        state = {
            "owner": brain.owner,
            "reason": combat.last_reason,
            "skill": combat.last_skill,
            "cast_locked": combat.is_cast_locked(now),
            "cooldowns": combat.cooldown_remaining(now),
            "handovers": brain.handover_count,
            # T4.6：预览要把技能判定框画出来，几何必须与 Combat 实际判定一致。
            "reach": reach,
            # 聚怪定位 / 法师瞬移运行态（只读，面板展示状态标签用）。
            "features": features,
        }
        # 战斗意图只读快照（目标锁定/范围/站位/贴边禁战），UI 不得自行推算业务判定。
        intent_fn = getattr(combat, "intent_state", None)
        if callable(intent_fn):
            try:
                intent = intent_fn(now, reach=reach)
            except Exception:
                intent = None
            if isinstance(intent, dict):
                for key in (
                    "target_track_id",
                    "aoe_stand_x",
                    "cluster_world_x",
                    "edge_guard_active",
                    "intent_kind",
                    "ranges",
                ):
                    if key in intent:
                        state[key] = intent[key]
        return state

    def route_state(self) -> RoutePlan | None:
        """当前生效的规划路线只读副本（供拓扑画布高亮活动路线 + 步骤序号）。"""
        nav = getattr(self, "_navigator", None)
        plan = getattr(nav, "plan", None) if nav is not None else None
        steps = getattr(plan, "steps", None) if plan is not None else None
        if not steps:
            return None
        try:
            return RoutePlan(steps=list(steps))
        except Exception:
            return None

    def runtime_state(self) -> dict:
        """T6.1 面板用：暂停原因 / 最近告警 / 最近指令，全部只读。"""
        return {
            "mode": self._mode,
            "paused": self._paused,
            "pause_reason": self.last_pause_reason,
            "last_error": self.last_error,
            "last_exception": self.last_exception,
            "last_traceback": self.last_traceback[-2000:],
            "last_alarm": self.last_alarm,
            "last_command_error": self.last_command_error,
            "ticks": self.ticks,
            "commands": tuple(self.command_log[-5:]),
            "calibration": self.calibration_state(),
            "buff": self.buff_state(),
            "knockback": {
                "enabled": bool(self._knockback is not None and self._knockback.enabled),
                "hold": self._knockback_hold,
            },
            "watchdog": self.watchdog_state(),
            "guard": self.guard_state(),
            "anchor": dict(self._last_anchor_diag),
            "capture": self.capture_geometry(),
        }

    def control_state(self) -> tuple[str, str]:
        """给 HUD 顶栏用：(掌权者, 导航阶段)。"""
        if self._paused:
            # 启动/待命/自动软停手是“bot 不打但允许外部接管”；急停/暂停才是硬停。
            if (
                self.last_pause_reason in _SOFT_PAUSE_REASONS
                and not str(self.last_error).startswith("emergency:")
            ):
                return "Idle", self._navigator.state
            return "Emergency", self._navigator.state
        if self._arbiter.lease_active:
            # 外部接管期间：顶栏明确显示接管态，不显示 bot 的旧掌权者。
            return "Override", self._navigator.state
        if self._knockback_hold:
            return "Patrol", "KNOCKBACK"
        if self._buff_active:
            return "Patrol", "BUFF"
        if self._brain is not None:
            owner = self._brain.owner
            if owner == "Combat":
                return "Combat", "COMBAT"
            if owner == "Guard":
                return "Guard", "GUARD"
            return owner, self._navigator.state
        return "Patrol", self._navigator.state

    def export_replay(self, path) -> Path:
        return self._recorder.export(path)

    def _reset_anchor_tracking(self) -> None:
        """清空融合层锚点时间轴（暂停/急停/切图/接管恢复后重新累计丢失时长）。"""
        clock = getattr(self, "_clock", None)
        try:
            self._anchor_tracking_reset_at = (
                float(clock()) if callable(clock) else time.perf_counter()
            )
        except Exception:
            self._anchor_tracking_reset_at = time.perf_counter()
        engine = getattr(self, "_engine", None)
        try:
            fusion = getattr(engine, "fusion", None) if engine is not None else None
        except Exception:
            fusion = None
        reset_fn = getattr(fusion, "reset_anchor_tracking", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass

    # ---- 急停 / 恢复 ----------------------------------------------------

    def pause(self, reason: str = "ui") -> None:
        """UI 软暂停：全松键并清路线，但保留感知与热键；与 F12 急停共用安全边界。"""
        if self._paused:
            return
        self._paused = True
        self.last_pause_reason = str(reason)
        self._soft_lease_active = False
        _LOG.warn("runtime", f"暂停 reason={reason}")
        if self._buff_active:
            self._cancel_buff(self._clock(), "pause")
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        self._key_test = None
        self._finish_active_clear("pause", self._clock(), release=False)
        # 恢复后「状态未就绪」宽限必须重新计时，否则会拿暂停前的旧起点立刻再次急停。
        self._ready_at = None
        self._arbiter.emergency_stop()
        self._navigator.reset()
        self._reset_guard_runtime_state(clear_plan=False)
        if self._brain is not None:
            self._brain.reset()
        self._override_was_active = False
        self._last_ts = None
        self._reset_anchor_tracking()
        self._reset_occlusion_unstuck(now=self._clock(), reason="pause", log=False)

    def emergency_stop(self, reason: str = "f12") -> None:
        """F12 特权通道：立暂停旗 + 全松键 + 清路线，绝不留下按住的键。"""
        self._paused = True
        self.last_pause_reason = f"emergency:{reason}"
        self._soft_lease_active = False
        _LOG.error("runtime", f"急停 reason={reason}")
        self._key_test = None
        self._finish_active_clear("emergency", self._clock(), release=False)
        if self._buff_active:
            self._cancel_buff(self._clock(), f"emergency:{reason}")
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        if self._calibration is not None and self._calibration.active:
            self._calibration.cancel("急停")
            self._calibration_arbiter_was_paused = False
            self._calibration_keys = ()
        self._ready_at = None
        self._arbiter.emergency_stop()
        self._navigator.reset()
        self._reset_guard_runtime_state(clear_plan=False)
        if self._brain is not None:
            self._brain.reset()
        self._override_was_active = False
        self._last_ts = None
        self._reset_anchor_tracking()
        self._reset_occlusion_unstuck(now=self._clock(), reason="emergency", log=False)
        if reason == "exception" and self.last_exception:
            # 保留真实异常，否则界面只能看到“主循环异常”而无法定位。
            self.last_error = f"emergency:exception | {self.last_exception}"
        else:
            self.last_error = f"emergency:{reason}"

    def _soft_stop(self, reason: str, *, error: str = "") -> None:
        """软停手：bot 停手但不冻结仲裁器，外部 Gpctrk2 / 人工接管仍可申请 OVERRIDE。

        与 ``pause`` / ``emergency_stop`` 的区别：不把 ``arbiter.paused`` 置真，
        因此 ``OverrideGuard.start`` 不会被 ``paused`` 拒绝；同时在无租约时先全松键
        并清空仲裁器残留请求，绝不让 bot 的旧键位粘住。
        """
        if self._calibration is not None and self._calibration.active:
            self._cancel_calibration()
        self._paused = True
        self.last_pause_reason = str(reason)
        self.last_error = str(error or "")
        if self._buff_active:
            self._cancel_buff(self._clock(), f"soft:{reason}")
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        self._key_test = None
        self._finish_active_clear(f"soft:{reason}", self._clock(), release=False)
        self._ready_at = None
        if not self._arbiter.lease_active:
            # 先全松键，再解除仲裁器暂停；顺序不能反，否则会残留按下的键。
            self._arbiter.emergency_stop()
            self._arbiter.resume()
        self._navigator.reset()
        self._reset_guard_runtime_state(clear_plan=False)
        self._patrol.reset()
        if self._brain is not None:
            self._brain.reset()
        self._override_was_active = False
        self._soft_lease_active = bool(self._arbiter.lease_active)
        self._state_resume_probe_key = None
        self._last_ts = None
        self._reset_anchor_tracking()
        self._reset_occlusion_unstuck(now=self._clock(), reason=f"soft:{reason}", log=False)

    def standby(self, reason: str = "ui") -> None:
        """待命：不打怪/不巡逻、全松键，但仲裁器不冻结，允许 Gpctrk2 等外部接管。

        与 ``pause`` 的区别：``pause`` 会调用 ``arbiter.emergency_stop()``，
        外部 ``start`` 会被安全锁拒绝；待命只停 bot 自身，外部租约仍可申请。
        """
        self._soft_stop("standby")
        _LOG.info("runtime", "进入待命（允许外部/人工接管）")

    def resume(self) -> None:
        if not self._paused:
            return
        if self._calibration is not None and self._calibration.active:
            # 标定中恢复：先中止并全松，绝不把标定键留在按下状态。
            self._calibration.cancel("恢复运行，已中止标定")
            self._calibration_arbiter_was_paused = False
            self._calibration_keys = ()
            self._arbiter.emergency_stop()
        self._paused = False
        self._soft_lease_active = False
        self._key_test = None
        self._finish_active_clear("resume", self._clock(), release=False)
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        # 手动恢复 = 重新给「状态未就绪」宽限；并清掉上一次急停原因，避免界面显示旧原因。
        self._ready_at = None
        self._state_resume_probe_key = None
        self.last_error = ""
        self.last_pause_reason = ""
        _LOG.info("runtime", "恢复运行")
        self._arbiter.resume()
        self._navigator.reset()
        self._reset_guard_runtime_state(clear_plan=False)
        self._patrol.reset()
        if self._brain is not None:
            self._brain.reset()
        if self._heartbeat is not None:
            self._heartbeat.rearm()
        self._last_ts = None
        self._reset_anchor_tracking()
        self._reset_occlusion_unstuck(now=self._clock(), reason="resume", log=False)
        # 暂停/待命期间若游戏已换图（例如人工把角色走到别的图），恢复运行时以当前地图
        # 为新起点静默同步，不把“暂停期间的换图”当成运行中换图再次停手。
        try:
            snap_now = self._engine.latest_snapshot()
            cur_map = (
                getattr(snap_now, "map_id", None) if snap_now is not None else None
            )
        except Exception:
            cur_map = None
        if cur_map is not None and cur_map != self._engine_map_id:
            try:
                self._on_map_changed(
                    int(cur_map), self._clock(), stop_on_switch=False
                )
            except Exception:
                pass
        if self._mode == "single":
            # 从 HUD 点“恢复运行”时 HUD 是前台；单机键鼠只能注入前台窗口，自动把焦点还给游戏。
            try:
                self._input.ensure_focus()
            except Exception:
                pass

    def _on_heartbeat_stall(self, reason: str) -> None:
        """心跳线程回调：走仲裁器急停边界，绝不在感知卡死时继续按着键。"""
        self.alarms.append(f"watchdog:{reason}")
        self.alarms = self.alarms[-20:]
        self.last_alarm = f"watchdog:{reason}"
        _LOG.warn("watchdog", reason)
        self.emergency_stop(reason)

    # ---- T6.1 UI 指令（单消费者，仅在感知线程 tick 内执行） ----------------

    def _consume_commands(self) -> None:
        """先于暂停判断执行：否则急停后 UI 的 resume 永远进不来。"""
        inbox = self._inbox
        if inbox is None:
            return
        for command in inbox.drain(limit=_MAX_COMMANDS_PER_TICK):
            self.last_command_error = ""
            try:
                self._handle_command(command)
            except Exception as exc:  # 单条坏指令只记录，绝不停主链
                self.last_command_error = f"{command.kind}: {type(exc).__name__}: {exc}"
                self.command_log.append(f"{command.kind} FAILED ({self.last_command_error})")
                _LOG.error("command", self.last_command_error)
            else:
                self.command_log.append(command.kind)
                if str(command.kind).startswith("reload_"):
                    _LOG.log_event(
                        INFO,
                        "config",
                        "配置热重载成功",
                        command=command.kind,
                        payload=_payload_text(command.payload),
                    )
                else:
                    _LOG.info("command", command.kind)
        self.command_log = self.command_log[-20:]

    def _route_finish_grace_sec(self) -> float:
        patrol = self._patrol
        value = getattr(patrol, "route_finish_grace_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("route_finish_grace_sec", 0.6)))
        except (TypeError, ValueError):
            return 0.0

    def _route_finish_rejoin_px(self) -> float:
        patrol = self._patrol
        value = getattr(patrol, "route_finish_rejoin_px", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("route_finish_rejoin_px", 140.0)))
        except (TypeError, ValueError):
            return 0.0

    def _route_finish_combat_hold_sec(self) -> float:
        patrol = self._patrol
        value = getattr(patrol, "route_finish_combat_hold_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(
                0.0, float(params.get("route_finish_combat_hold_sec", 4.0))
            )
        except (TypeError, ValueError):
            return 0.0

    def _finished_waypoint_near(self, world: WorldState | None, now: float) -> bool:
        if self._finished_waypoint_index < 0:
            return False
        if int(self._finished_waypoint_index) != int(self._patrol.index):
            return False
        if float(now) - float(self._finished_waypoint_at) > self._route_finish_combat_hold_sec():
            return False
        waypoint = getattr(self._patrol, "current", None)
        if waypoint is None:
            return False
        if (
            waypoint.plat_id is not None
            and world is not None
            and world.plat_id is not None
            and int(world.plat_id) != int(waypoint.plat_id)
        ):
            return False
        radius = (
            float(waypoint.radius)
            if getattr(waypoint, "radius", None) is not None
            else float(getattr(self._patrol, "arrive_radius_px", 0.0) or 0.0)
        )
        if world is None:
            return True
        return abs(float(world.wx) - float(waypoint.x)) <= (
            radius + self._route_finish_rejoin_px() + 1e-6
        )

    def _finished_waypoint_grace_active(
        self, world: WorldState | None, now: float
    ) -> bool:
        return bool(
            self._finished_waypoint_until > float(now)
            and self._finished_waypoint_near(world, now)
        )

    def _note_navigation_finished(self, now: float, world: WorldState | None = None) -> None:
        """Navigator 刚报 IDLE/done：记录同航点短防抖并通知 Patrol 按已到达处理。"""
        grace = self._route_finish_grace_sec()
        if grace <= 0.0:
            return
        waypoint = getattr(self._patrol, "current", None)
        self._finished_waypoint_index = int(self._patrol.index)
        self._finished_waypoint_until = float(now) + grace
        self._finished_waypoint_at = float(now)
        self._finished_waypoint_x = (
            None if waypoint is None else float(waypoint.x)
        )
        self._finished_waypoint_plat = (
            None if waypoint is None else getattr(waypoint, "plat_id", None)
        )
        note_fn = getattr(self._patrol, "note_route_finished", None)
        if callable(note_fn):
            arrive_tol = max(
                float(getattr(self._navigator, "arrive_px", 0.0) or 0.0),
                self._route_finish_rejoin_px(),
            )
            try:
                note_fn(float(now), arrive_tol)
            except TypeError:
                note_fn(float(now))

    def _refresh_finished_route_grace(self, world: WorldState, now: float) -> None:
        """刚完成航点被 Combat 抢占期间持续冻结到点宽限，交还后不再回拉同航点 1 步 WALK。"""
        if not self._finished_waypoint_near(world, now):
            return
        grace = self._route_finish_grace_sec()
        if grace <= 0.0:
            return
        self._finished_waypoint_until = max(
            float(self._finished_waypoint_until), float(now) + grace
        )
        note_fn = getattr(self._patrol, "note_route_finished", None)
        if callable(note_fn):
            arrive_tol = max(
                float(getattr(self._navigator, "arrive_px", 0.0) or 0.0),
                self._route_finish_rejoin_px(),
            )
            try:
                note_fn(float(now), arrive_tol)
            except TypeError:
                note_fn(float(now))

    def _low_mp_warn_config(self) -> dict:
        cached = self._low_mp_warn_cfg
        if cached is not None:
            return cached
        cfg = {"sustain": 3.0, "interval": 30.0}
        try:
            payload = json.loads(
                Path(self._safety_profile_path).read_text(encoding="utf-8")
            )
            section = payload.get("safety") if isinstance(payload, dict) else None
            if isinstance(section, dict):
                cfg["sustain"] = max(0.0, float(section.get("low_mp_warn_sec", 3.0)))
                cfg["interval"] = max(
                    1.0, float(section.get("low_mp_warn_interval_sec", 30.0))
                )
        except Exception:
            pass
        self._low_mp_warn_cfg = cfg
        return cfg

    def _maybe_warn_low_mp(self, world: WorldState, now: float) -> None:
        """MP 持续低于喝药/瞬移阈值时节流提醒，便于排查蓝耗与蓝药库存。"""
        bar = getattr(world, "status_bar", None)
        if (
            bar is None
            or not bool(getattr(bar, "available", False))
            or bool(getattr(bar, "occluded", False))
        ):
            self._low_mp_since = 0.0
            return
        mp = getattr(bar, "mp_pct", None)
        if mp is None:
            self._low_mp_since = 0.0
            return
        try:
            mp_value = float(mp)
        except (TypeError, ValueError):
            self._low_mp_since = 0.0
            return
        thresholds: list[float] = []
        safety = self._safety
        if safety is not None:
            try:
                thr = getattr(safety, "_thresholds", {}).get("MP")
                if thr is not None:
                    thresholds.append(float(thr))
            except Exception:
                pass
        try:
            if mobility_kind(self._teleport_params) == "teleport":
                thresholds.append(float(self._teleport_params.get("min_mp_pct", 0.0)))
        except Exception:
            pass
        threshold = max(thresholds) if thresholds else 0.0
        if threshold <= 0.0 or mp_value >= threshold - 1e-9:
            self._low_mp_since = 0.0
            return
        if self._low_mp_since <= 0.0:
            self._low_mp_since = float(now)
        cfg = self._low_mp_warn_config()
        waited = float(now) - float(self._low_mp_since)
        if waited < float(cfg["sustain"]) - 1e-9:
            return
        if float(now) - float(self._low_mp_last_warn) < float(cfg["interval"]) - 1e-9:
            return
        self._low_mp_last_warn = float(now)
        message = (
            f"MP 持续偏低 mp_pct={mp_value:.1f}% < {threshold:.1f}%（持续 {waited:.1f}s）："
            "请检查蓝药库存或上调 MP 喝药阈值"
        )
        log_event = getattr(_LOG, "log_event", None)
        if callable(log_event):
            log_event(
                WARN,
                "safety",
                message,
                mp_pct=round(mp_value, 1),
                threshold_pct=round(threshold, 1),
                sustained_sec=round(waited, 1),
            )
        else:
            _LOG.warn("safety", message)

    def _potion_hold_log_fields(self, world: WorldState, decision) -> dict:
        """potion_hold 日志补充触发类型（HP/MP）与当前血蓝百分比。"""
        info: dict = {}
        safety = self._safety
        if safety is not None:
            state_fn = getattr(safety, "state", None)
            if callable(state_fn):
                try:
                    state = state_fn()
                except Exception:
                    state = {}
                if isinstance(state, dict):
                    raw = state.get("last_potion")
                    if isinstance(raw, dict) and raw:
                        info = raw
                    elif state.get("potion"):
                        info = {"kind": state.get("potion")}
            if not info:
                direct = getattr(safety, "last_potion_info", None)
                if isinstance(direct, dict):
                    info = dict(direct)
        kind = str(info.get("kind") or "").strip().upper()
        bar = getattr(world, "status_bar", None)
        hp = getattr(bar, "hp_pct", None) if bar is not None else None
        mp = getattr(bar, "mp_pct", None) if bar is not None else None
        if hp is None:
            hp = info.get("hp")
        if mp is None:
            mp = info.get("mp")

        def _fmt(value):
            try:
                return round(float(value), 1)
            except (TypeError, ValueError):
                return "-"

        fields = {
            "potion_kind": kind or "-",
            "hp_pct": _fmt(hp),
            "mp_pct": _fmt(mp),
        }
        if info.get("value") is not None:
            fields["potion_value_pct"] = _fmt(info.get("value"))
        if info.get("threshold") is not None:
            fields["potion_threshold_pct"] = _fmt(info.get("threshold"))
        return fields

    def _log_once(
        self,
        state_key: str,
        value: str,
        level: int,
        source: str,
        event: str,
        **fields,
    ) -> None:
        """关键状态转换日志：只有值变化时才写，避免高频循环刷屏。"""
        if self._log_state.get(state_key) == value:
            return
        self._log_state[state_key] = value
        logger = getattr(_LOG, "log_event", None)
        if callable(logger):
            logger(level, source, event, **fields)
        else:  # pragma: no cover - 兼容旧日志总线桩
            _LOG.info(source, event)

    def _sync_teleport_cooldown(self, now: float) -> None:
        """Combat ↔ Navigator 瞬移剩余冷却取最大值双向同步（避免交还后白按被吞的瞬移键）。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        nav = getattr(self, "_navigator", None)
        if combat is None or nav is None:
            return
        try:
            deadline_fn = getattr(nav, "teleport_cooldown_deadline", None)
            if callable(deadline_fn):
                # 用绝对截止时刻按当前 now 计算，避免 Combat 掌权期间 Navigator 未 update、
                # 内部 _now 冻结导致剩余冷却被误当成常量反复续期，交还后自等 teleport_cooldown_wait。
                nav_remaining = max(0.0, float(deadline_fn()) - float(now))
            else:
                remaining_fn = getattr(nav, "teleport_cooldown_remaining", None)
                nav_remaining = (
                    float(remaining_fn()) if callable(remaining_fn) else 0.0
                )
                nav_remaining = max(0.0, nav_remaining)
            setter = getattr(combat, "set_teleport_cooldown_remaining", None)
            if callable(setter) and nav_remaining > 0.0:
                setter(now, nav_remaining)
            remaining_fn = getattr(combat, "teleport_cooldown_remaining", None)
            combat_remaining = (
                float(remaining_fn(now)) if callable(remaining_fn) else 0.0
            )
            combat_remaining = max(0.0, combat_remaining)
            if combat_remaining > 0.0:
                deadline_setter = getattr(nav, "set_teleport_cooldown_deadline", None)
                if callable(deadline_setter):
                    deadline_setter(float(now) + combat_remaining)
                else:
                    setter = getattr(nav, "set_teleport_cooldown_remaining", None)
                    if callable(setter):
                        setter(combat_remaining)
        except Exception:
            # 冷却同步只是防重复按键的优化，任何桩对象/异常都不得影响主循环。
            pass

    def _can_preserve_route_on_handover(self, world: WorldState, decision) -> bool:
        """Combat 轻微交还或 Guard 结束且仍在原路线平台时保留 RoutePlan，避免重规划风暴。"""
        if decision is None or decision.handover_from not in ("Combat", "Guard"):
            return False
        if decision.handover_from == "Combat":
            combat_decision = getattr(decision, "combat", None)
            exit_reason = str(getattr(combat_decision, "reason", "") or "")
            if exit_reason not in (
                "out_of_range",
                "no_target",
                "turn_blocked",
                "edge_guard_blocked",
            ):
                return False
        nav = self._navigator
        plan = getattr(nav, "plan", None)
        if plan is None:
            return False
        step_fn = getattr(nav, "current_step", None)
        step = step_fn() if callable(step_fn) else None
        if step is None or world.plat_id is None:
            return False
        src = getattr(step, "src_plat_id", None)
        if src is not None and int(src) != int(world.plat_id):
            return False
        action = str(getattr(step, "action", "") or "")
        if action not in _PRESERVABLE_ROUTE_ACTIONS:
            return False
        launch = getattr(nav, "launch_in_progress", None)
        if callable(launch):
            try:
                if launch():
                    return False
            except Exception:
                return False
        return True

    def _check_stand_threshold_consistency(self) -> None:
        """检查 Combat 站稳阈值与瞬移配置稳定阈值是否一致，不一致只告警不擅自改。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        combat_vy = getattr(combat, "stand_max_vy_px", None)
        params = getattr(self, "_teleport_params", None)
        tp_vy = params.get("stand_max_vy_px") if isinstance(params, dict) else None
        if combat_vy is None or tp_vy is None:
            return
        try:
            a, b = float(combat_vy), float(tp_vy)
        except (TypeError, ValueError):
            return
        if abs(a - b) > 1e-6:
            self._log_once(
                "stand_vy_mismatch",
                f"{a:.3f}:{b:.3f}",
                WARN,
                "config",
                "站起来判定阈值不一致",
                combat=f"{a:.3f}",
                teleport=f"{b:.3f}",
            )

    def _log_feature_states(
        self,
        now: float,
        combat,
        decision=None,
        nav_reason: str = "",
    ) -> None:
        """聚怪定位 / 法师瞬移状态转换日志（仅状态变化时写，低频可排查）。"""
        state_fn = getattr(combat, "runtime_state", None)
        if not callable(state_fn):
            return
        try:
            info = state_fn(now)
        except Exception:
            return
        combat_decision = getattr(decision, "combat", None)
        reason = str(getattr(combat, "last_reason", "") or "")
        warning_fn = getattr(combat, "cluster_alignment_warning", None)
        warning = warning_fn() if callable(warning_fn) else ""
        if warning:
            self._log_once(
                "cluster_align_warning",
                str(warning),
                WARN,
                "cluster",
                "聚怪配置口径提示",
                detail=warning,
            )
        stand_x = getattr(combat_decision, "aoe_stand_x", None)
        cooldown_sec = float(info.get("clustering_cooldown_sec") or 0.0)
        settle_sec = float(info.get("clustering_settle_sec") or 0.0)
        if not info.get("clustering_enabled"):
            cluster_state = "off"
        elif reason == "cluster_settle" or settle_sec > 0.0:
            cluster_state = "settle"
        elif cooldown_sec > 0.0:
            cluster_state = "cooldown"
        elif reason == "cluster_lure":
            cluster_state = "lure"
        else:
            cluster_state = "idle"
        cluster_diag = str(info.get("clustering_diag") or "").strip()
        if not cluster_diag:
            cluster_diag = "-"
        cluster_extra: dict = {}
        raw_extra = info.get("clustering_diag_extra")
        if isinstance(raw_extra, dict):
            for key in ("delta", "max_walk", "tp_skip"):
                if key in raw_extra:
                    cluster_extra[key] = raw_extra[key]
        self._log_once(
            "cluster_state",
            f"{cluster_state}:{cluster_diag}",
            INFO,
            "cluster",
            "聚怪状态切换",
            state=cluster_state,
            reason=reason or "-",
            detail=cluster_diag,
            stand_x=None if stand_x is None else round(float(stand_x), 1),
            cooldown_sec=round(cooldown_sec, 2),
            target_names=info.get("clustering_names", 0),
            **cluster_extra,
        )
        teleport_reason = (
            reason if reason.startswith("combat:teleport") else str(nav_reason or "")
        )
        tp_cooldown = float(info.get("teleport_cooldown_sec") or 0.0)
        if not info.get("teleport_enabled"):
            tp_state = "off"
        elif not info.get("teleport_available"):
            tp_state = "unavailable"
        elif teleport_reason in ("combat:teleport_confirm_wait", "teleport_confirm_wait"):
            tp_state = "confirm"
        elif info.get("teleport_active") or teleport_reason in (
            "combat:teleport_hold",
            "teleport",
            "teleport_hold",
        ):
            tp_state = "active"
        elif tp_cooldown > 0.0:
            tp_state = "cooldown"
        else:
            tp_state = "ready"
        self._log_once(
            "teleport_state",
            tp_state,
            INFO,
            "teleport",
            "瞬移状态切换",
            state=tp_state,
            reason=teleport_reason or "-",
            key=info.get("teleport_key") or "-",
            available=bool(info.get("teleport_available")),
            cooldown_sec=round(tp_cooldown, 2),
        )

    def _handle_command(self, command: UICommand) -> None:
        payload = command.payload or {}
        kind = command.kind
        if kind == "pause":
            self.pause(str(payload.get("reason", "ui")))
        elif kind == "standby":
            self.standby(str(payload.get("reason", "ui")))
        elif kind == "resume":
            self.resume()
        elif kind == "emergency":
            self.emergency_stop(str(payload.get("reason", "ui")))
        elif kind == "set_map":
            map_id = payload.get("map_id")
            map_id = None if map_id is None else int(map_id)
            bind = getattr(self._engine, "bind_map", None)
            if map_id is None:
                resume_ocr = getattr(self._engine, "resume_ocr_follow", None)
                if callable(resume_ocr):
                    resume_ocr()
                    map_id = getattr(self._engine, "map_id", None)
                elif callable(bind):
                    bind(None)
            else:
                bind_manual = getattr(self._engine, "bind_map_manual", None)
                if callable(bind_manual):
                    bind_manual(map_id)
                elif callable(bind):
                    bind(map_id)
            self._sync_map(map_id)
        elif kind == "reload_waypoints":
            target = payload.get("map_id", self._engine_map_id)
            if target is not None:
                self._reload_waypoints(int(target))
        elif kind == "reload_combat":
            self._reload_brain()
        elif kind == "reload_safety":
            self._reload_safety()
        elif kind == "reload_event":
            self._reload_event()
        elif kind == "reload_edge_blacklist":
            target = payload.get("map_id", self._engine_map_id)
            if target is not None:
                self._reload_edge_blacklist(int(target))
        elif kind == "clear_penalties":
            if self._planner is not None:
                self._planner.reset_penalties()
        elif kind == "release_all":
            # 全松键特权边界：借用仲裁器急停+恢复，只清键不改运行状态。
            if self._calibration is not None and self._calibration.active:
                self._cancel_calibration()
            self._key_test = None
            self._finish_active_clear("release_all", self._clock(), release=False)
            self._arbiter.emergency_stop()
            if not self._paused:
                self._arbiter.resume()
        elif kind == "test_keys":
            if self._calibration is not None and self._calibration.active:
                raise ValueError("标定进行中，先取消标定再测键")
            keys = tuple(str(key).lower() for key in (payload.get("keys") or ()))
            hold = max(0.0, min(float(payload.get("hold_sec", 0.2)), _MAX_KEY_TEST_SEC))
            self._start_key_test(keys, hold)
        elif kind == "test_guard_clear":
            if self._calibration is not None and self._calibration.active:
                raise ValueError("标定进行中，先取消标定再实测主动消除")
            raw_steps = payload.get("clear_steps")
            clear_steps = None
            if isinstance(raw_steps, list) and raw_steps:
                normalized = normalize_guard_profile(
                    {
                        "guards": [
                            {
                                "key": "_manual_test",
                                "clear_steps": raw_steps,
                            }
                        ]
                    }
                )
                clear_steps = list(normalized["guards"][0]["clear_steps"])
            guard_key = str(payload.get("guard_key") or "").strip()
            started = self._start_active_clear(
                "manual",
                self._clock(),
                manual=True,
                guard_key=guard_key or None,
                track_id=0,
                clear_steps=clear_steps,
            )
            if not started:
                raise ValueError("主动消除流程正在执行或无法启动")
            self._pump_active_clear()
        elif kind == "start_calibration":
            self._start_calibration(payload)
        elif kind == "cancel_calibration":
            self._cancel_calibration()
        elif kind == "reload_physics":
            self._reload_physics()
        elif kind == "reload_teleport":
            self._reload_teleport()
        elif kind == "reload_cv":
            self._reload_cv()
        elif kind == "reload_buff":
            self._reload_buff()
        elif kind == "reload_guard":
            self._reload_guard()
        else:
            raise ValueError(f"未知指令: {kind}")

    def _start_key_test(self, keys: tuple[str, ...], hold_sec: float) -> None:
        # 暂停/急停中也允许测键：硬件自检本就该在开挂机前做。
        self._key_test = {"keys": keys, "until": self._clock() + hold_sec}

    def _pump_key_test(self) -> None:
        """人工测键：SAFETY 优先级压住 NAV/COMBAT，EMERGENCY/OVERRIDE 仍能压住它。

        暂停/急停状态下仲裁器本身是 paused，正常 submit 会被丢弃；测键窗口内
        临时解开仲裁器暂停，结束后立刻恢复，绝不改变 runtime 的暂停状态。
        """
        test = self._key_test
        if test is None:
            return
        if self._arbiter.paused and not test.get("released_pause"):
            self._arbiter.resume()
            test["released_pause"] = True
        now = self._clock()
        if now >= test["until"]:
            self._arbiter.submit(KeyRequest((), SAFETY, 0.0))
            self._arbiter.tick()
            if test.get("released_pause"):
                self._arbiter.emergency_stop()
            self._key_test = None
            self.command_log.append("test_keys done")
            return
        ttl = max(0.05, test["until"] - now + 0.1)
        self._arbiter.submit(KeyRequest(tuple(test["keys"]), SAFETY, ttl))
        self._arbiter.tick()

    # ---- 主动消除防挂机（Active Anti-AFK Clear） -------------------------

    def _active_clear_config(self) -> dict:
        handler = self._guard_handler
        if handler is None:
            return {}
        cfg = getattr(handler, "active_clear", None)
        if isinstance(cfg, dict) and cfg:
            return dict(cfg)
        profile = getattr(handler, "profile", None)
        if isinstance(profile, dict):
            return dict(profile.get("active_clear") or {})
        return {}

    def _active_clear_workflow_config(self) -> dict:
        workflow = self._active_clear_config().get("workflow")
        return dict(workflow) if isinstance(workflow, dict) else {}

    def _guard_clear_steps_for(self, guard_key) -> list[dict]:
        """取某条守卫规则的可视化步骤流；仅 clear_before_kill=true 且非空时生效。"""
        key = str(guard_key or "")
        if not key:
            return []
        handler = self._guard_handler
        if handler is None:
            return []
        rule = None
        getter = getattr(handler, "rule", None)
        if callable(getter):
            try:
                rule = getter(key)
            except Exception:
                rule = None
        if rule is None:
            profile = getattr(handler, "profile", None)
            if isinstance(profile, dict):
                for item in profile.get("guards") or ():
                    if (
                        isinstance(item, dict)
                        and str(item.get("key") or "") == key
                    ):
                        rule = item
                        break
        if rule is None:
            return []
        if isinstance(rule, dict):
            clear_before = bool(rule.get("clear_before_kill", False))
            raw_steps = rule.get("clear_steps") or ()
        else:
            clear_before = bool(getattr(rule, "clear_before_kill", False))
            raw_steps = getattr(rule, "clear_steps", ()) or ()
        if not clear_before:
            return []
        return [dict(step) for step in raw_steps if isinstance(step, dict)]

    @staticmethod
    def _active_clear_target_reached(
        world, target_x: float, target_y: float, tol: float, plat_id
    ) -> bool:
        if world is None:
            return False
        try:
            wx = float(getattr(world, "wx", 0.0))
            wy = float(getattr(world, "wy", 0.0))
        except (TypeError, ValueError):
            return False
        if abs(wx - float(target_x)) > float(tol):
            return False
        if getattr(world, "rope_id", None) is not None:
            return False
        if plat_id is not None:
            return getattr(world, "plat_id", None) == int(plat_id)
        # 未指定平台时必须同时校验 Y 容差，避免跨层同 X 被误判为已到点。
        return abs(wy - float(target_y)) <= float(tol)

    @staticmethod
    def _canonical_single_key(value, fallback: str) -> str:
        text = str(value or "").strip() or fallback
        try:
            keys = normalize_keys([text])
        except ValueError:
            return fallback
        return next(iter(keys)) if len(keys) == 1 else fallback

    def _active_clear_steps(self, cfg: dict) -> list[tuple[str, tuple[str, ...], float]]:
        attack = self._canonical_single_key(cfg.get("attack_key"), "a")
        inventory = self._canonical_single_key(cfg.get("inventory_key"), "i")
        try:
            press = max(0.001, float(cfg.get("press_sec", 0.08)))
        except (TypeError, ValueError):
            press = 0.08
        try:
            gap = max(0.0, float(cfg.get("gap_sec", 0.25)))
        except (TypeError, ValueError):
            gap = 0.25
        return [
            ("press_attack", (attack,), press),
            ("wait_gap_1", (), gap),
            ("press_inventory_open", (inventory,), press),
            ("wait_gap_2", (), gap),
            ("press_inventory_close", (inventory,), press),
        ]

    def _start_active_clear(
        self,
        source: str = "auto",
        now: float | None = None,
        *,
        manual: bool = False,
        guard_key: str | None = None,
        track_id: int | None = None,
        clear_steps: list[dict] | None = None,
    ) -> bool:
        moment = self._clock() if now is None else float(now)
        cfg = self._active_clear_config()
        handler = self._guard_handler
        if guard_key is None:
            guard_key = str(getattr(handler, "locked_key", "") or "")
        if track_id is None:
            track_id = int(getattr(handler, "locked_track_id", 0) or 0)
        if clear_steps is not None:
            rule_steps = [
                dict(step) for step in clear_steps if isinstance(step, dict)
            ]
        else:
            rule_steps = self._guard_clear_steps_for(guard_key)
        if not manual and not rule_steps and not bool(cfg.get("enabled", False)):
            return False
        if self._active_clear is not None:
            return False
        if not manual:
            if rule_steps and guard_key:
                checker = getattr(handler, "can_start_active_clear", None)
                if callable(checker):
                    try:
                        if not checker(str(guard_key), moment):
                            return False
                    except Exception:
                        pass
            try:
                cooldown = float(cfg.get("cooldown_sec", 15.0))
            except (TypeError, ValueError):
                cooldown = 15.0
            if moment - self._active_clear_last_started_at < cooldown - 1e-9:
                return False
        if rule_steps:
            attack = self._canonical_single_key(cfg.get("attack_key"), "a")
            inventory = self._canonical_single_key(cfg.get("inventory_key"), "i")
            total_timeout = 0.0
            for step in rule_steps:
                try:
                    total_timeout += float(
                        step.get("timeout_sec", step.get("duration_sec", 1.0))
                        or 0.0
                    )
                except (TypeError, ValueError):
                    total_timeout += 1.0
            budget = max(1.0, total_timeout) + 10.0
            first_type = str(rule_steps[0].get("type") or "")
            self._active_clear = {
                "source": str(source),
                "manual": bool(manual),
                "started_at": moment,
                "mode": "steps",
                "steps": [dict(step) for step in rule_steps],
                "step_index": 0,
                "step_type": first_type,
                "step_vars": {},
                "phase": first_type,
                "phase_started_at": moment,
                "subphase": "",
                "retries": 0,
                "last_pump_at": moment,
                "released_pause": False,
                "deadline": moment + budget,
                "guard_key": str(guard_key or ""),
                "track_id": int(track_id or 0),
                "guard_last_seen_at": moment,
                "guard_lost_at": None,
                "inventory_open": False,
                "mouse_held": False,
                "attack_key": attack,
                "inventory_key": inventory,
            }
            self._active_clear_phase = first_type
            self._active_clear_last_result = ""
            self._active_clear_last_retries = 0
            self._active_clear_last_started_at = moment
            _LOG.log_event(
                INFO,
                "guard",
                "主动消除流程开始",
                origin=source,
                manual=bool(manual),
                mode="steps",
                guard_key=str(guard_key or ""),
                track_id=int(track_id or 0),
                step_count=len(rule_steps),
                step_type=first_type,
            )
            self.command_log.append(f"active_clear start ({source})")
            return True
        workflow = cfg.get("workflow")
        if isinstance(workflow, dict) and bool(workflow.get("enabled", False)):
            attack = self._canonical_single_key(cfg.get("attack_key"), "a")
            inventory = self._canonical_single_key(cfg.get("inventory_key"), "i")
            try:
                nav_timeout = float(workflow.get("nav_timeout_sec", 10.0))
                ui_timeout = float(workflow.get("ui_step_timeout_sec", 2.5))
                wait_box_timeout = float(workflow.get("wait_box_timeout_sec", 3.0))
                break_timeout = float(workflow.get("break_timeout_sec", 4.0))
            except (TypeError, ValueError):
                nav_timeout, ui_timeout = 10.0, 2.5
                wait_box_timeout, break_timeout = 3.0, 4.0
            budget = (
                max(0.1, nav_timeout)
                + max(0.1, ui_timeout) * 4.0
                + max(0.0, wait_box_timeout)
                + max(0.1, break_timeout)
                + 20.0
            )
            self._active_clear = {
                "source": str(source),
                "manual": bool(manual),
                "started_at": moment,
                "mode": "workflow",
                "phase": "NAV_TO_TARGET",
                "phase_started_at": moment,
                "subphase": "",
                "retries": 0,
                "last_pump_at": moment,
                "released_pause": False,
                "deadline": moment + budget,
                "guard_key": str(guard_key or ""),
                "track_id": int(track_id or 0),
                "guard_last_seen_at": moment,
                "guard_lost_at": None,
                "inventory_open": False,
                "mouse_held": False,
                "attack_key": attack,
                "inventory_key": inventory,
            }
            self._active_clear_phase = "NAV_TO_TARGET"
            self._active_clear_last_result = ""
            self._active_clear_last_retries = 0
            self._active_clear_last_started_at = moment
            _LOG.log_event(
                INFO,
                "guard",
                "主动消除流程开始",
                origin=source,
                manual=bool(manual),
                mode="workflow",
                phase="NAV_TO_TARGET",
                attack_key=attack,
                inventory_key=inventory,
            )
            self.command_log.append(f"active_clear start ({source})")
            return True
        steps = self._active_clear_steps(cfg)
        total = sum(duration for _name, _keys, duration in steps)
        if total <= 0.0:
            return False
        self._active_clear = {
            "source": str(source),
            "manual": bool(manual),
            "started_at": moment,
            "mode": "macro",
            "steps": steps,
            "total": total,
            "phase": steps[0][0],
            "released_pause": False,
            "deadline": moment + max(total + 2.0, total * 2.0 + 1.0),
        }
        self._active_clear_phase = steps[0][0]
        self._active_clear_last_result = ""
        self._active_clear_last_retries = 0
        self._active_clear_last_started_at = moment
        _LOG.log_event(
            INFO,
            "guard",
            "主动消除流程开始",
            origin=source,
            manual=bool(manual),
            attack_key=steps[0][1][0] if steps[0][1] else "-",
            inventory_key=steps[2][1][0] if len(steps) > 2 and steps[2][1] else "-",
            total_sec=round(total, 2),
        )
        self.command_log.append(f"active_clear start ({source})")
        return True

    def _maybe_auto_start_active_clear(
        self,
        now: float,
        *,
        guard_key: str | None = None,
        track_id: int | None = None,
    ) -> bool:
        cfg = self._active_clear_config()
        rule_steps = self._guard_clear_steps_for(guard_key)
        if not rule_steps and not bool(cfg.get("enabled", False)):
            return False
        if self._active_clear is not None:
            return False
        if rule_steps and guard_key:
            checker = getattr(self._guard_handler, "can_start_active_clear", None)
            if callable(checker):
                try:
                    if not checker(str(guard_key), float(now)):
                        return False
                except Exception:
                    pass
        try:
            cooldown = float(cfg.get("cooldown_sec", 15.0))
        except (TypeError, ValueError):
            cooldown = 15.0
        if float(now) - self._active_clear_last_started_at < cooldown - 1e-9:
            return False
        return self._start_active_clear(
            "auto", now, manual=False, guard_key=guard_key, track_id=track_id
        )

    def _active_clear_phase_at(
        self, state: dict, moment: float
    ) -> tuple[str | None, tuple[str, ...], float]:
        elapsed = max(0.0, float(moment) - float(state["started_at"]))
        if elapsed >= float(state["total"]) - 1e-9:
            return None, (), 0.0
        cursor = 0.0
        for name, keys, duration in state["steps"]:
            if duration <= 1e-9:
                cursor += duration
                continue
            end = cursor + duration
            if elapsed < end - 1e-9:
                return name, tuple(keys), max(0.01, end - elapsed)
            cursor = end
        return None, (), 0.0

    def _active_clear_press_sec(self) -> float:
        try:
            return max(0.001, float(self._active_clear_config().get("press_sec", 0.08)))
        except (TypeError, ValueError):
            return 0.08

    def _active_clear_gap_sec(self) -> float:
        try:
            return max(0.0, float(self._active_clear_config().get("gap_sec", 0.25)))
        except (TypeError, ValueError):
            return 0.25

    def _current_map_id(self):
        mid = getattr(self, "_engine_map_id", None)
        if mid is None:
            mid = getattr(getattr(self, "_engine", None), "map_id", None)
        return mid

    def _active_clear_lease_active(self, moment: float) -> bool:
        arbiter = self._arbiter
        try:
            if bool(getattr(arbiter, "lease_active", False)):
                return True
        except Exception:
            pass
        checker = getattr(arbiter, "_lease_active", None)
        if callable(checker):
            try:
                return bool(checker(float(moment)))
            except Exception:
                return False
        return False

    def _active_clear_guard_diag(self, state: dict, moment: float) -> dict:
        """主动消除步骤日志用的守卫/进度诊断字段。"""
        handler = getattr(self, "_guard_handler", None)
        key = str(state.get("guard_key") or "")
        locked_key = (
            str(getattr(handler, "locked_key", "") or "") if handler is not None else ""
        )
        present = bool(key and locked_key == key)
        if present:
            lost_sec = 0.0
        else:
            lost_at = state.get("guard_lost_at")
            last_seen = state.get("guard_last_seen_at")
            base = lost_at if lost_at is not None else last_seen
            if base is None:
                base = state.get("started_at", moment)
            try:
                lost_sec = max(0.0, float(moment) - float(base))
            except (TypeError, ValueError):
                lost_sec = 0.0
        try:
            step_elapsed = max(
                0.0,
                float(moment) - float(state.get("phase_started_at", moment) or moment),
            )
        except (TypeError, ValueError):
            step_elapsed = 0.0
        return {
            "guard_key": key or "-",
            "guard_track_id": int(state.get("track_id", 0) or 0),
            "guard_present": present,
            "guard_lost_sec": round(lost_sec, 2),
            "step_elapsed_sec": round(step_elapsed, 2),
        }

    def _sync_active_clear_guard_tracking(
        self, state: dict | None, decision, now: float
    ) -> None:
        """主动消除期间同步守卫换轨/暂失视野：续接新 track_id 并只记录状态转换。"""
        if not isinstance(state, dict):
            return
        if state.get("mode") not in ("workflow", "steps") or state.get("search_only"):
            return
        key = str(state.get("guard_key") or "")
        if not key:
            return
        guard = getattr(decision, "guard", None) if decision is not None else None
        active = bool(getattr(guard, "active", False)) if guard is not None else False
        guard_key = str(getattr(guard, "guard_key", "") or "") if guard is not None else ""
        step_index = (
            int(state.get("step_index", -1) or -1)
            if state.get("mode") == "steps"
            else -1
        )
        step_type = str(state.get("step_type") or state.get("phase") or "-")
        retries = int(state.get("retries", 0) or 0)
        if active and guard_key == key:
            state["guard_last_seen_at"] = float(now)
            lost_at = state.get("guard_lost_at")
            if lost_at is not None:
                _LOG.log_event(
                    INFO,
                    "guard",
                    "主动消除守卫目标重新进入视野",
                    guard_key=key,
                    track_id=int(state.get("track_id", 0) or 0),
                    step_index=step_index,
                    step_type=step_type,
                    retries=retries,
                    lost_sec=round(max(0.0, float(now) - float(lost_at)), 2),
                )
                state["guard_lost_at"] = None
            target = getattr(guard, "target", None)
            new_tid = 0
            if isinstance(target, dict):
                try:
                    new_tid = int(target.get("track_id", 0) or 0)
                except (TypeError, ValueError):
                    new_tid = 0
            old_tid = int(state.get("track_id", 0) or 0)
            if new_tid > 0 and new_tid != old_tid:
                state["track_id"] = new_tid
                _LOG.log_event(
                    INFO,
                    "guard",
                    "主动消除守卫目标换轨续接",
                    guard_key=key,
                    old_track_id=old_tid,
                    new_track_id=new_tid,
                    step_index=step_index,
                    step_type=step_type,
                    retries=retries,
                    step_elapsed_sec=self._active_clear_guard_diag(
                        state, now
                    ).get("step_elapsed_sec", 0.0),
                )
            return
        if state.get("guard_lost_at") is None:
            state["guard_lost_at"] = float(now)
            diag = self._active_clear_guard_diag(state, now)
            _LOG.log_event(
                INFO,
                "guard",
                "主动消除期间守卫离开视野",
                guard_key=key,
                track_id=diag["guard_track_id"],
                step_index=step_index,
                step_type=step_type,
                retries=retries,
                step_elapsed_sec=diag["step_elapsed_sec"],
            )

    def _workflow_goto(
        self, state: dict, phase: str, moment: float, *, subphase: str = ""
    ) -> None:
        state["phase"] = str(phase)
        state["phase_started_at"] = float(moment)
        state["subphase"] = str(subphase)
        state["retries"] = 0
        self._active_clear_phase = str(phase)
        self._active_clear_last_retries = 0

    def _workflow_release_event_keys(self) -> None:
        try:
            self._arbiter.submit(KeyRequest((), EVENT, 0.0))
            if not getattr(self._arbiter, "paused", False) and not getattr(
                self._arbiter, "lease_active", False
            ):
                self._arbiter.tick()
        except Exception:
            pass

    def _workflow_submit_keys(self, keys, ttl: float) -> None:
        self._arbiter.submit(
            KeyRequest(tuple(keys), EVENT, max(0.05, float(ttl)))
        )
        if not getattr(self._arbiter, "paused", False) and not getattr(
            self._arbiter, "lease_active", False
        ):
            self._arbiter.tick()

    def _workflow_step_miss(self, state: dict, wf: dict, moment: float) -> bool:
        try:
            max_retries = max(0, int(wf.get("max_retries", 2)))
        except (TypeError, ValueError):
            max_retries = 2
        try:
            timeout = max(0.001, float(wf.get("ui_step_timeout_sec", 2.5)))
        except (TypeError, ValueError):
            timeout = 2.5
        elapsed = max(0.0, float(moment) - float(state.get("phase_started_at", moment)))
        interval = timeout / float(max_retries + 1)
        retries = (
            min(max_retries + 1, int((elapsed + 1e-9) / interval))
            if interval > 0.0
            else max_retries + 1
        )
        state["retries"] = max(int(state.get("retries", 0) or 0), int(retries))
        self._active_clear_last_retries = int(state["retries"])
        return elapsed >= timeout - 1e-9 or int(state["retries"]) > max_retries

    def _active_clear_match(
        self, frame, template_path: str, threshold: float = 0.75
    ) -> dict | None:
        path = str(template_path or "").strip()
        if not path or frame is None:
            return None
        matcher = getattr(self, "_active_clear_matcher", None)
        if matcher is None:
            try:
                matcher = ActiveClearTemplateMatcher()
            except Exception:
                return None
            self._active_clear_matcher = matcher
        try:
            result = matcher.match(frame, path, threshold=float(threshold))
        except Exception:
            return None
        return result if isinstance(result, dict) else None

    def _active_clear_note_match_score(
        self,
        step_vars: dict,
        frame,
        template_path: str,
        hit: dict | None = None,
    ) -> None:
        """把本次模板匹配最高分写入 step_vars['best_score']（含低于阈值分数）。"""
        if frame is None or not str(template_path or "").strip():
            return
        raw = None
        if isinstance(hit, dict) and hit.get("score") is not None:
            try:
                raw = float(hit.get("score"))
            except (TypeError, ValueError):
                raw = None
        if raw is None:
            matcher = getattr(self, "_active_clear_matcher", None)
            candidate = getattr(matcher, "last_score", None)
            if candidate is not None:
                try:
                    raw = float(candidate)
                except (TypeError, ValueError):
                    raw = None
        if raw is None:
            return
        try:
            prev = float(step_vars.get("best_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            prev = 0.0
        step_vars["best_score"] = round(max(prev, raw), 4)

    def _workflow_match(self, frame, template_path: str, wf: dict) -> dict | None:
        try:
            threshold = float(wf.get("template_threshold", 0.75))
        except (TypeError, ValueError):
            threshold = 0.75
        return self._active_clear_match(frame, template_path, threshold)

    def _workflow_drop_target_abs(
        self, wf: dict, frame, item_hit: dict, item_abs: tuple[int, int]
    ) -> tuple[int, int]:
        geometry = None
        getter = getattr(self, "capture_geometry", None)
        if callable(getter):
            try:
                geometry = getter()
            except Exception:
                geometry = None
        shape = getattr(frame, "shape", None)
        try:
            nx = max(0.0, min(1.0, float(wf.get("drop_norm_x", 0.5))))
            ny = max(0.0, min(1.0, float(wf.get("drop_norm_y", 0.5))))
        except (TypeError, ValueError):
            nx = ny = 0.5
        offset = wf.get("drop_offset") or []
        has_offset = isinstance(offset, (list, tuple)) and len(offset) >= 2
        default_norm = abs(nx - 0.5) < 1e-9 and abs(ny - 0.5) < 1e-9
        if has_offset and default_norm:
            try:
                dx = float(offset[0])
                dy = float(offset[1])
            except (TypeError, ValueError):
                dx = dy = 0.0
            cx = float(item_hit.get("cx", 0.0)) + dx
            cy = float(item_hit.get("cy", 0.0)) + dy
            return frame_px_to_abs(cx, cy, geometry, shape)
        if shape is not None and len(shape) >= 2:
            h = float(shape[0])
            w = float(shape[1])
            cx = nx * max(0.0, w - 1.0)
            cy = ny * max(0.0, h - 1.0)
            return frame_px_to_abs(cx, cy, geometry, shape)
        return (
            max(0, min(4095, int(round(nx * 4095.0)))),
            max(0, min(4095, int(round(ny * 4095.0)))),
        )

    def _pump_active_clear_workflow(
        self, state: dict, moment: float, world, frame
    ) -> None:
        wf = self._active_clear_workflow_config()
        phase = str(state.get("phase") or "NAV_TO_TARGET")
        state["phase"] = phase
        self._active_clear_phase = phase
        press = self._active_clear_press_sec()
        gap = self._active_clear_gap_sec()
        cfg = self._active_clear_config()
        inventory_key = self._canonical_single_key(cfg.get("inventory_key"), "i")
        if moment >= float(state.get("deadline", moment)) - 1e-9:
            self._finish_active_clear("timeout", moment)
            return

        if phase == "NAV_TO_TARGET":
            try:
                nav_timeout = max(0.001, float(wf.get("nav_timeout_sec", 10.0)))
            except (TypeError, ValueError):
                nav_timeout = 10.0
            if moment - float(state.get("phase_started_at", moment)) >= nav_timeout - 1e-9:
                _LOG.log_event(
                    WARN,
                    "guard",
                    "主动消除导航到点超时",
                    phase="NAV_TO_TARGET",
                    timeout_sec=round(nav_timeout, 2),
                )
                self._finish_active_clear("timeout", moment)
                return
            map_id = self._current_map_id()
            targets = wf.get("targets_by_map")
            target = None
            if isinstance(targets, dict):
                candidate = targets.get(str(map_id))
                if isinstance(candidate, dict):
                    target = candidate
            if (
                target is None
                or target.get("target_x") is None
                or target.get("target_y") is None
            ):
                _LOG.log_event(
                    WARN,
                    "guard",
                    "主动消除目标地图未配置",
                    map_id=str(map_id),
                    phase="NAV_TO_TARGET",
                )
                self._finish_active_clear("no_target", moment)
                return
            if world is None:
                self._workflow_release_event_keys()
                return
            try:
                tx = float(target.get("target_x"))
                ty = float(target.get("target_y"))
                tol = float(target.get("arrive_tol_px", 25.0))
            except (TypeError, ValueError):
                _LOG.log_event(
                    WARN,
                    "guard",
                    "主动消除目标点配置非法",
                    map_id=str(map_id),
                    phase="NAV_TO_TARGET",
                )
                self._finish_active_clear("bad_target", moment)
                return
            plat_raw = target.get("target_plat_id")
            try:
                plat_id = None if plat_raw is None else int(plat_raw)
            except (TypeError, ValueError):
                plat_id = None
            if self._active_clear_target_reached(
                world, tx, ty, tol, plat_id
            ):
                try:
                    self._arbiter.clear_priority(NAV)
                except Exception:
                    pass
                release_fn = getattr(self._navigator, "release_keys", None)
                if callable(release_fn):
                    try:
                        release_fn()
                    except Exception:
                        pass
                set_plan_fn = getattr(self._navigator, "set_plan", None)
                if callable(set_plan_fn):
                    try:
                        set_plan_fn(None)
                    except Exception:
                        pass
                self._workflow_goto(state, "OPEN_INVENTORY", moment)
                return
            try:
                self._arbiter.clear_priority(COMBAT)
            except Exception:
                pass
            if state.get("subphase") != "navigating":
                planner = getattr(self, "_planner", None)
                if planner is None:
                    resolver = getattr(self, "_planner_for", None)
                    if callable(resolver):
                        try:
                            planner = resolver(int(map_id or 0))
                        except Exception:
                            planner = None
                if planner is not None:
                    try:
                        if plat_id is not None and hasattr(planner, "plan_to_plat"):
                            plan = planner.plan_to_plat(world, plat_id, tx)
                        else:
                            plan = planner.plan(world, (tx, ty))
                    except Exception as exc:
                        _LOG.log_event(
                            WARN,
                            "guard",
                            "主动消除导航规划失败",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        plan = None
                    if plan is not None:
                        try:
                            self._navigator.set_plan(plan)
                        except Exception:
                            pass
                state["subphase"] = "navigating"
                state["nav_last_update"] = moment
            dt = max(0.0, moment - float(state.get("nav_last_update", moment)))
            dt = min(dt, _MAX_DT)
            state["nav_last_update"] = moment
            try:
                update_fn = self._navigator.update
                try:
                    update_fn(world, dt, now=moment)
                except TypeError:
                    update_fn(world, dt)
            except Exception as exc:
                _LOG.log_event(
                    WARN,
                    "guard",
                    "主动消除导航更新失败",
                    error=f"{type(exc).__name__}: {exc}",
                )
                self._finish_active_clear("nav_failed", moment)
                return
            if not getattr(self._arbiter, "paused", False) and not getattr(
                self._arbiter, "lease_active", False
            ):
                try:
                    self._arbiter.tick()
                except Exception:
                    pass
            return

        if phase == "OPEN_INVENTORY":
            try:
                timeout = max(0.001, float(wf.get("ui_step_timeout_sec", 2.5)))
            except (TypeError, ValueError):
                timeout = 2.5
            sub = str(state.get("subphase") or "")
            if sub == "":
                state["inventory_open"] = True
                self._workflow_submit_keys((inventory_key,), press + 0.05)
                state["subphase"] = "opening_press"
                state["key_release_at"] = moment + press
                return
            if sub == "opening_press":
                release_at = float(state.get("key_release_at", moment))
                if moment < release_at - 1e-9:
                    self._workflow_submit_keys(
                        (inventory_key,), release_at - moment + 0.05
                    )
                    return
                self._workflow_release_event_keys()
                state["subphase"] = "opening_wait"
                state["wait_started_at"] = moment
                return
            if sub == "opening_wait":
                anchor = str(wf.get("inventory_anchor_template") or "").strip()
                if anchor:
                    if self._workflow_match(frame, anchor, wf) is not None:
                        self._workflow_goto(state, "SELECT_TAB_ETC", moment)
                        return
                    elapsed = moment - float(state.get("phase_started_at", moment))
                    if elapsed >= timeout - 1e-9:
                        _LOG.log_event(
                            WARN,
                            "guard",
                            "背包打开确认超时",
                            phase="OPEN_INVENTORY",
                            reason="inventory_timeout",
                        )
                        self._finish_active_clear("inventory_timeout", moment)
                        return
                    self._workflow_release_event_keys()
                    return
                if (
                    moment - float(state.get("wait_started_at", moment))
                    >= gap - 1e-9
                ):
                    self._workflow_goto(state, "SELECT_TAB_ETC", moment)
                return
            self._workflow_release_event_keys()
            return

        if phase == "SELECT_TAB_ETC":
            tab_path = str(wf.get("tab_template") or "").strip()
            if not tab_path:
                self._workflow_goto(state, "DROP_ITEM", moment)
                return
            sub = str(state.get("subphase") or "")
            if sub == "tab_clicked":
                clicked_at = float(state.get("clicked_at", moment))
                if moment - clicked_at >= gap - 1e-9:
                    self._workflow_goto(state, "DROP_ITEM", moment)
                else:
                    self._workflow_release_event_keys()
                return
            hit = self._workflow_match(frame, tab_path, wf)
            if hit is None:
                if self._workflow_step_miss(state, wf, moment):
                    _LOG.log_event(
                        WARN,
                        "guard",
                        "切换背包页签超时",
                        phase="SELECT_TAB_ETC",
                        reason="tab_timeout",
                        retries=int(state.get("retries", 0) or 0),
                    )
                    self._finish_active_clear("tab_timeout", moment)
                    return
                self._workflow_release_event_keys()
                return
            geometry = None
            getter = getattr(self, "capture_geometry", None)
            if callable(getter):
                try:
                    geometry = getter()
                except Exception:
                    geometry = None
            ax, ay = frame_px_to_abs(
                float(hit.get("cx", 0.0)),
                float(hit.get("cy", 0.0)),
                geometry,
                getattr(frame, "shape", None),
            )
            try:
                clicked = self._arbiter.safety_click_at(
                    ax, ay, "left", 1, now=moment
                )
            except Exception:
                clicked = False
            if not clicked:
                if getattr(self._arbiter, "lease_active", False):
                    self._finish_active_clear("override", moment)
                    return
                if getattr(self._arbiter, "paused", False):
                    self._finish_active_clear("paused", moment, release=False)
                    return
                if self._workflow_step_miss(state, wf, moment):
                    self._finish_active_clear("tab_timeout", moment)
                    return
                self._workflow_release_event_keys()
                return
            state["subphase"] = "tab_clicked"
            state["clicked_at"] = moment
            try:
                self._arbiter.tick()
            except Exception:
                pass
            return

        if phase == "DROP_ITEM":
            sub = str(state.get("subphase") or "")
            item_path = str(wf.get("item_template") or "").strip()

            def _mouse_failed(reason: str) -> None:
                if getattr(self._arbiter, "lease_active", False):
                    self._finish_active_clear("override", moment)
                elif getattr(self._arbiter, "paused", False):
                    self._finish_active_clear("paused", moment, release=False)
                else:
                    self._finish_active_clear(reason, moment)

            if sub in ("", "want_item"):
                hit = self._workflow_match(frame, item_path, wf)
                if hit is None:
                    if self._workflow_step_miss(state, wf, moment):
                        _LOG.log_event(
                            WARN,
                            "guard",
                            "丢弃物品未找到",
                            phase="DROP_ITEM",
                            reason="missing_item",
                            retries=int(state.get("retries", 0) or 0),
                        )
                        self._finish_active_clear("missing_item", moment)
                        return
                    self._workflow_release_event_keys()
                    return
                geometry = None
                getter = getattr(self, "capture_geometry", None)
                if callable(getter):
                    try:
                        geometry = getter()
                    except Exception:
                        geometry = None
                item_abs = frame_px_to_abs(
                    float(hit.get("cx", 0.0)),
                    float(hit.get("cy", 0.0)),
                    geometry,
                    getattr(frame, "shape", None),
                )
                drop_abs = self._workflow_drop_target_abs(wf, frame, hit, item_abs)
                state["item_abs"] = [int(item_abs[0]), int(item_abs[1])]
                state["drop_abs"] = [int(drop_abs[0]), int(drop_abs[1])]
                state["item_hit"] = {
                    "cx": float(hit.get("cx", 0.0)),
                    "cy": float(hit.get("cy", 0.0)),
                }
                drop_mode = str(wf.get("drop_mode", "drag") or "drag")
                if drop_mode == "drag":
                    state["subphase"] = "drag_move_item"
                else:
                    state["subphase"] = "click_item"
                return

            if sub == "click_item":
                target = state.get("drop_abs") or [0, 0]
                try:
                    clicked = self._arbiter.safety_click_at(
                        int(target[0]), int(target[1]), "left", 1, now=moment
                    )
                except Exception:
                    clicked = False
                if not clicked:
                    _mouse_failed("drop_click_failed")
                    return
                try:
                    self._arbiter.tick()
                except Exception:
                    pass
                state["subphase"] = "after_drop"
                state["after_drop_at"] = moment
                return

            if sub == "drag_move_item":
                item_abs = state.get("item_abs") or [0, 0]
                try:
                    ok = self._arbiter.safety_mouse_move_abs(
                        int(item_abs[0]), int(item_abs[1]), now=moment
                    )
                except Exception:
                    ok = False
                if not ok:
                    _mouse_failed("drop_move_failed")
                    return
                state["subphase"] = "drag_down"
                return

            if sub == "drag_down":
                try:
                    ok = self._arbiter.safety_mouse_down("left", now=moment)
                except Exception:
                    ok = False
                if not ok:
                    _mouse_failed("drop_down_failed")
                    return
                state["mouse_held"] = True
                state["subphase"] = "drag_move_drop"
                return

            if sub == "drag_move_drop":
                target = state.get("drop_abs") or [0, 0]
                try:
                    ok = self._arbiter.safety_mouse_move_abs(
                        int(target[0]), int(target[1]), now=moment
                    )
                except Exception:
                    ok = False
                if not ok:
                    _mouse_failed("drop_move_failed")
                    return
                state["subphase"] = "drag_up"
                return

            if sub == "drag_up":
                try:
                    ok = self._arbiter.safety_mouse_up("left", now=moment)
                except Exception:
                    ok = False
                if not ok:
                    try:
                        self._arbiter.safety_mouse_up("left", force=True, now=moment)
                    except Exception:
                        pass
                    state["mouse_held"] = False
                    _mouse_failed("drop_up_failed")
                    return
                state["mouse_held"] = False
                state["subphase"] = "after_drop"
                state["after_drop_at"] = moment
                return

            if sub == "after_drop":
                popup_path = str(wf.get("quantity_popup_template") or "").strip()
                if popup_path:
                    hit = self._workflow_match(frame, popup_path, wf)
                    if hit is not None:
                        try:
                            count = max(1, int(wf.get("drop_count", 1)))
                        except (TypeError, ValueError):
                            count = 1
                        confirm = self._canonical_single_key(
                            wf.get("confirm_key"), "enter"
                        )
                        seq = [str(ch) for ch in str(count)] + [confirm]
                        state["popup_seq"] = seq
                        state["popup_index"] = 0
                        state["popup_hold_key"] = ""
                        state["subphase"] = "popup_keys"
                        return
                    try:
                        ui_timeout = max(
                            0.001, float(wf.get("ui_step_timeout_sec", 2.5))
                        )
                    except (TypeError, ValueError):
                        ui_timeout = 2.5
                    elapsed = moment - float(state.get("after_drop_at", moment))
                    if elapsed < ui_timeout - 1e-9:
                        self._workflow_release_event_keys()
                        return
                state["subphase"] = "close_pending"
                return

            if sub == "popup_keys":
                seq = list(state.get("popup_seq") or [])
                idx = int(state.get("popup_index", 0) or 0)
                hold_key = str(state.get("popup_hold_key") or "")
                if hold_key:
                    release_at = float(state.get("popup_release_at", moment) or 0.0)
                    if moment < release_at - 1e-9:
                        self._workflow_submit_keys(
                            (hold_key,), release_at - moment + 0.05
                        )
                        return
                    self._workflow_release_event_keys()
                    state["popup_hold_key"] = ""
                    state["popup_index"] = idx + 1
                    return
                if idx >= len(seq):
                    state["subphase"] = "close_pending"
                    return
                key = str(seq[idx] or "")
                if not key:
                    state["popup_index"] = idx + 1
                    return
                self._workflow_submit_keys((key,), press + 0.05)
                state["popup_hold_key"] = key
                state["popup_release_at"] = moment + press
                return

            if sub == "close_pending":
                state["inventory_open"] = False
                self._workflow_submit_keys((inventory_key,), press + 0.05)
                state["subphase"] = "close_press"
                state["key_release_at"] = moment + press
                return

            if sub == "close_press":
                release_at = float(state.get("key_release_at", moment))
                if moment < release_at - 1e-9:
                    self._workflow_submit_keys(
                        (inventory_key,), release_at - moment + 0.05
                    )
                    return
                self._workflow_release_event_keys()
                self._workflow_goto(state, "WAIT_BOX", moment)
                return
            self._workflow_goto(state, "DROP_ITEM", moment, subphase="want_item")
            return

        if phase == "WAIT_BOX":
            box_path = str(wf.get("box_template") or "").strip()
            if not box_path:
                self._workflow_goto(state, "BREAK_BOX", moment)
                return
            if self._workflow_match(frame, box_path, wf) is not None:
                state["box_missing_streak"] = 0
                self._workflow_goto(state, "BREAK_BOX", moment)
                return
            try:
                timeout = max(0.0, float(wf.get("wait_box_timeout_sec", 3.0)))
            except (TypeError, ValueError):
                timeout = 3.0
            if moment - float(state.get("phase_started_at", moment)) >= timeout - 1e-9:
                _LOG.log_event(
                    WARN,
                    "guard",
                    "等待破盒目标超时，继续破盒",
                    phase="WAIT_BOX",
                    timeout_sec=round(timeout, 2),
                )
                state["box_missing_streak"] = 0
                self._workflow_goto(state, "BREAK_BOX", moment)
                return
            self._workflow_release_event_keys()
            return

        if phase == "BREAK_BOX":
            try:
                break_timeout = max(0.001, float(wf.get("break_timeout_sec", 4.0)))
            except (TypeError, ValueError):
                break_timeout = 4.0
            if moment - float(state.get("phase_started_at", moment)) >= break_timeout - 1e-9:
                _LOG.log_event(
                    WARN,
                    "guard",
                    "破盒超时",
                    phase="BREAK_BOX",
                    timeout_sec=round(break_timeout, 2),
                )
                self._workflow_release_event_keys()
                self._workflow_goto(state, "HANDOVER_KILL", moment)
                return
            attack_key = str(
                state.get("attack_key")
                or self._canonical_single_key(cfg.get("attack_key"), "a")
            )
            box_path = str(wf.get("box_template") or "").strip()
            try:
                missing_frames = max(
                    1,
                    int(
                        wf.get(
                            "box_missing_frames",
                            wf.get("missing_frames", 4),
                        )
                    ),
                )
            except (TypeError, ValueError):
                missing_frames = 4
            if box_path and frame is not None:
                if self._workflow_match(frame, box_path, wf) is None:
                    streak = int(state.get("box_missing_streak", 0) or 0) + 1
                    state["box_missing_streak"] = streak
                    if streak >= missing_frames:
                        self._workflow_release_event_keys()
                        self._workflow_goto(state, "HANDOVER_KILL", moment)
                        return
                else:
                    state["box_missing_streak"] = 0
            attack_hold = bool(state.get("attack_holding"))
            release_at = float(state.get("attack_release_at", moment) or 0.0)
            if attack_hold:
                if moment < release_at - 1e-9:
                    self._workflow_submit_keys(
                        (attack_key,), release_at - moment + 0.05
                    )
                    return
                self._workflow_release_event_keys()
                state["attack_holding"] = False
                state["attack_next_at"] = moment + gap
                return
            next_at = float(state.get("attack_next_at", 0.0) or 0.0)
            if moment < next_at - 1e-9:
                self._workflow_release_event_keys()
                return
            self._workflow_submit_keys((attack_key,), press + 0.05)
            state["attack_holding"] = True
            state["attack_release_at"] = moment + press
            return

        if phase == "HANDOVER_KILL":
            self._workflow_release_event_keys()
            handler = self._guard_handler
            mark_done = getattr(handler, "mark_active_clear_done", None)
            if callable(mark_done):
                try:
                    mark_done(
                        str(state.get("guard_key") or ""),
                        int(state.get("track_id", 0) or 0),
                        moment,
                    )
                except Exception as exc:
                    _LOG.log_event(
                        WARN,
                        "guard",
                        "主动消除移交击杀失败",
                        error=f"{type(exc).__name__}: {exc}",
                    )
            state["phase"] = "HANDOVER_KILL"
            self._active_clear_phase = "HANDOVER_KILL"
            self._finish_active_clear("done", moment)
            return

        _LOG.log_event(
            WARN, "guard", "主动消除工作流相位非法", phase=str(phase)
        )
        self._finish_active_clear("invalid_phase", moment)

    # ---- per-guard clear_steps 通用步骤执行器 ----------------------------

    def _steps_set_step(self, state: dict, index: int, moment: float) -> bool:
        steps = state.get("steps") or []
        if index < 0 or index >= len(steps):
            return False
        step = steps[index]
        stype = str(step.get("type") or "")
        state["step_index"] = int(index)
        state["step_type"] = stype
        state["phase"] = stype
        state["phase_started_at"] = float(moment)
        state["subphase"] = ""
        state["retries"] = 0
        state["step_vars"] = {}
        self._active_clear_phase = stype
        self._active_clear_last_retries = 0
        return True

    def _steps_handover(self, state: dict, moment: float) -> None:
        self._workflow_release_event_keys()
        handler = self._guard_handler
        guard_key = str(state.get("guard_key") or "")
        if state.get("search_only"):
            # 追击最后已知位置的导航完成/超时，正常结束并恢复巡逻。
            state["step_type"] = ""
            state["phase"] = "HANDOVER_KILL"
            self._active_clear_phase = "HANDOVER_KILL"
            self._finish_active_clear("done", moment)
            return
        mark_done = getattr(handler, "mark_active_clear_done", None)
        if callable(mark_done):
            try:
                mark_done(
                    guard_key,
                    int(state.get("track_id", 0) or 0),
                    float(moment),
                )
            except Exception as exc:
                _LOG.log_event(
                    WARN,
                    "guard",
                    "主动消除步骤移交击杀失败",
                    error=f"{type(exc).__name__}: {exc}",
                )
        state["step_type"] = ""
        state["phase"] = "HANDOVER_KILL"
        self._active_clear_phase = "HANDOVER_KILL"
        self._finish_active_clear("done", moment)
        pending_fn = getattr(handler, "pending_chase_target", None)
        if callable(pending_fn):
            try:
                target = pending_fn(guard_key, moment)
            except Exception:
                target = None
            if isinstance(target, dict):
                self._start_guard_search_chase(guard_key, target, moment)

    def _start_guard_search_chase(
        self, guard_key: str, target: dict, moment: float
    ) -> bool:
        key = str(guard_key or "")
        if not key or not isinstance(target, dict):
            return False
        map_id = self._current_map_id()
        target_map = target.get("map_id")
        if (
            target_map is not None
            and map_id is not None
            and str(target_map) != str(map_id)
        ):
            return False
        try:
            tx = float(target.get("world_x"))
            ty = float(target.get("world_y"))
        except (TypeError, ValueError):
            return False
        plat_raw = target.get("plat_id")
        try:
            plat_id = None if plat_raw is None else int(plat_raw)
        except (TypeError, ValueError):
            plat_id = None
        map_key = str(map_id if map_id is not None else (target_map or ""))
        if not map_key:
            return False
        wf = self._active_clear_workflow_config()
        try:
            nav_timeout = max(
                0.1, float(wf.get("nav_timeout_sec", 10.0) or 10.0)
            )
        except (TypeError, ValueError):
            nav_timeout = 10.0
        # 发起搜寻前校验最后已知位置：过期目标或坐标落不到有效可达主平台时直接跳过，
        # 避免进入 move_to 后每 0.25s 空规划刷 no_goal（实机 234339 seen_age=17.68s）。
        try:
            seen_age = max(0.0, float(moment) - float(target.get("seen_at")))
        except (TypeError, ValueError):
            seen_age = None
        if seen_age is not None and seen_age > _GUARD_SEARCH_MAX_SEEN_AGE_SEC + 1e-9:
            _LOG.log_event(
                INFO,
                "guard",
                "跳过守卫搜寻：最后已知位置已过期",
                guard_key=key,
                reason="target_stale",
                seen_age_sec=round(seen_age, 2),
                max_seen_age_sec=round(_GUARD_SEARCH_MAX_SEEN_AGE_SEC, 2),
                world_x=round(tx, 1),
                world_y=round(ty, 1),
                plat_id=plat_id,
                map_id=map_key,
            )
            return False
        planner = getattr(self, "_planner", None)
        if planner is None:
            resolver = getattr(self, "_planner_for", None)
            if callable(resolver):
                try:
                    planner = resolver(int(map_id or 0))
                except Exception:
                    planner = None
        world = None
        try:
            snapshot = (
                self._engine.latest_snapshot()
                if getattr(self._engine, "latest_snapshot", None) is not None
                else None
            )
        except Exception:
            snapshot = None
        if snapshot is not None:
            world = getattr(snapshot, "world", None)
        resolved_plat, tx, ty, resolve_reason = self._resolve_guard_search_target(
            planner, world, tx, ty, plat_id
        )
        if resolved_plat is None:
            _LOG.log_event(
                INFO,
                "guard",
                "跳过守卫搜寻：目标坐标无有效可达平台",
                guard_key=key,
                reason=resolve_reason,
                world_x=round(tx, 1),
                world_y=round(ty, 1),
                plat_id=plat_id,
                map_id=map_key,
                seen_age_sec=None if seen_age is None else round(seen_age, 2),
            )
            return False
        plat_id = int(resolved_plat)
        step = {
            "type": "move_to",
            "timeout_sec": nav_timeout,
            "targets_by_map": {
                map_key: {
                    "target_plat_id": plat_id,
                    "target_x": tx,
                    "target_y": ty,
                    "arrive_tol_px": 30.0,
                }
            },
            "settle_sec": 0.2,
            "settle_vx_px": 15.0,
            "settle_vy_px": 25.0,
            "replan_interval_sec": 0.25,
            "search_no_goal_limit": 3,
            "search_no_goal_sec": 1.0,
        }
        prev_started_at = self._active_clear_last_started_at
        started = self._start_active_clear(
            "guard_chase",
            moment,
            manual=True,
            guard_key=key,
            track_id=0,
            clear_steps=[step],
        )
        # 搜寻导航不能占用主动消除失败/重试的启动冷却时间戳。
        self._active_clear_last_started_at = prev_started_at
        if not started or self._active_clear is None:
            return False
        self._active_clear["search_only"] = True
        _LOG.log_event(
            INFO,
            "guard",
            "消除完成后前往最后已知位置搜寻守卫",
            guard_key=key,
            world_x=round(tx, 1),
            world_y=round(ty, 1),
            plat_id=plat_id,
            timeout_sec=round(nav_timeout, 2),
        )
        return True

    def _resolve_guard_search_target(
        self,
        planner,
        world: WorldState | None,
        tx: float,
        ty: float,
        plat_id: int | None,
    ) -> tuple[int | None, float, float, str]:
        """把守卫最后已知坐标解析到可规划的主平台，返回 (plat_id, x, y, reason)。

        与 PathPlanner 的终点门禁同口径（goal_x_tolerance_px / y_gate_px）：守卫框
        中心换算的 world_y 往往偏离平台表面几十像素，精确 plan 会直接 no_goal；
        解析成功后把坐标贴到平台表面，并校验与当前所站平台处于同一连通分量。
        """
        if planner is None:
            return None, tx, ty, "no_planner"
        compiled = getattr(planner, "compiled", None)
        if compiled is None or not callable(getattr(compiled, "main_platforms", None)):
            return None, tx, ty, "no_compiled"
        try:
            y_gate = max(0.0, float(getattr(planner, "_y_gate", 50.0) or 50.0))
            x_tol = max(0.0, float(getattr(planner, "_goal_tol", 24.0) or 24.0))
        except (TypeError, ValueError):
            y_gate, x_tol = 50.0, 24.0
        platforms: list = []
        if plat_id is not None:
            getter = getattr(compiled, "platform", None)
            try:
                platform = getter(int(plat_id)) if callable(getter) else None
            except Exception:
                platform = None
            if platform is not None and bool(getattr(platform, "is_main", False)):
                platforms = [platform]
        if not platforms:
            try:
                platforms = list(compiled.main_platforms())
            except Exception:
                platforms = []
        candidates: list[tuple[float, object, float, float]] = []
        for platform in platforms:
            try:
                px_min = float(platform.x_min)
                px_max = float(platform.x_max)
                if not (px_min - x_tol <= tx <= px_max + x_tol):
                    continue
                clamped_x = min(max(tx, px_min), px_max)
                surface_y = float(platform.surface_y_at(clamped_x))
            except (AttributeError, TypeError, ValueError):
                continue
            delta = abs(surface_y - ty)
            if delta <= y_gate + 1e-9:
                candidates.append((delta, platform, clamped_x, surface_y))
        if not candidates:
            return None, tx, ty, "no_platform"
        candidates.sort(key=lambda item: (item[0], int(getattr(item[1], "plat_id", 0))))
        _delta, platform, clamped_x, surface_y = candidates[0]
        resolved_plat = int(platform.plat_id)
        component_of = getattr(planner, "component_of", None)
        if callable(component_of) and world is not None:
            try:
                start_comp = component_of(getattr(world, "plat_id", None))
                goal_comp = component_of(resolved_plat)
            except Exception:
                start_comp = goal_comp = None
            if start_comp is not None and goal_comp is not None and start_comp != goal_comp:
                return None, tx, ty, "different_component"
        return resolved_plat, float(clamped_x), float(surface_y), "ok"

    def _steps_advance(self, state: dict, moment: float) -> None:
        steps = state.get("steps") or []
        next_index = int(state.get("step_index", 0) or 0) + 1
        if next_index >= len(steps):
            self._steps_handover(state, moment)
            return
        self._steps_set_step(state, next_index, moment)

    @staticmethod
    def _steps_timeout_reached(state: dict, step: dict, moment: float) -> bool:
        try:
            timeout = float(step.get("timeout_sec", 0.0) or 0.0)
            elapsed = max(
                0.0,
                float(moment) - float(state.get("phase_started_at", moment)),
            )
        except (TypeError, ValueError):
            return False
        return timeout > 0.0 and elapsed >= timeout - 1e-9

    def _steps_fail_timeout(
        self, state: dict, step: dict, moment: float
    ) -> None:
        try:
            timeout = float(step.get("timeout_sec", 0.0) or 0.0)
        except (TypeError, ValueError):
            timeout = 0.0
        step_vars = state.get("step_vars") or {}
        template_hint = str(
            step_vars.get("active_template")
            or step.get("template_path")
            or step.get("item_template")
            or step.get("target_template")
            or ""
        )
        try:
            best_score = float(step_vars.get("best_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            best_score = 0.0
        _LOG.log_event(
            WARN,
            "guard",
            "主动消除步骤超时",
            origin=state.get("source", "-"),
            step_index=int(state.get("step_index", 0) or 0),
            step_type=str(step.get("type") or ""),
            timeout_sec=round(timeout, 2),
            retries=int(state.get("retries", 0) or 0),
            template=template_hint or "-",
            target_seen=bool(step_vars.get("target_seen", False)),
            best_score=round(best_score, 4),
            missing_streak=int(step_vars.get("missing_streak", 0) or 0),
            attacks_sent=int(step_vars.get("attacks_sent", 0) or 0),
            abandon_reason="search_no_goal_timeout"
            if state.get("search_only")
            else "step_timeout",
            **self._active_clear_guard_diag(state, moment),
        )
        self._workflow_release_event_keys()
        if state.get("search_only"):
            self._finish_active_clear("done", moment)
            return
        self._finish_active_clear("timeout", moment)

    def _steps_mouse_failed(
        self, state: dict, moment: float, reason: str
    ) -> None:
        del state
        if self._active_clear_lease_active(moment):
            self._finish_active_clear("override", moment)
        elif getattr(self._arbiter, "paused", False):
            self._finish_active_clear("paused", moment, release=False)
        else:
            self._finish_active_clear(reason, moment)

    def _active_clear_drag_target_abs(
        self, frame, hit: dict, step: dict, item_abs: tuple[int, int]
    ) -> tuple[int, int]:
        try:
            dx = float(step.get("drag_dx", 0.0) or 0.0)
            dy = float(step.get("drag_dy", 0.0) or 0.0)
        except (TypeError, ValueError):
            dx = dy = 0.0
        if abs(dx) > 1e-9 or abs(dy) > 1e-9:
            return self._active_clear_hit_abs(frame, hit, [dx, dy])
        # 未配置自定义拖拽距离时兼容旧版 drop_norm / drop_offset 落点。
        return self._workflow_drop_target_abs(step, frame, hit, item_abs)

    def _active_clear_hit_abs(
        self, frame, hit: dict, offset=None
    ) -> tuple[int, int]:
        geometry = None
        getter = getattr(self, "capture_geometry", None)
        if callable(getter):
            try:
                geometry = getter()
            except Exception:
                geometry = None
        cx = float(hit.get("cx", 0.0))
        cy = float(hit.get("cy", 0.0))
        if isinstance(offset, (list, tuple)) and len(offset) >= 2:
            try:
                cx += float(offset[0])
                cy += float(offset[1])
            except (TypeError, ValueError):
                pass
        return frame_px_to_abs(
            cx, cy, geometry, getattr(frame, "shape", None)
        )

    def _pump_step_move_to(
        self, state: dict, step: dict, moment: float, world
    ) -> None:
        map_id = self._current_map_id()
        targets = step.get("targets_by_map")
        target = None
        if isinstance(targets, dict):
            candidate = targets.get(str(map_id))
            if isinstance(candidate, dict):
                target = candidate
        if (
            target is None
            or target.get("target_x") is None
            or target.get("target_y") is None
        ):
            _LOG.log_event(
                WARN,
                "guard",
                "主动消除步骤目标地图未配置",
                map_id=str(map_id),
                step_index=int(state.get("step_index", 0) or 0),
                step_type="move_to",
            )
            self._finish_active_clear("no_target", moment)
            return
        if world is None:
            self._workflow_release_event_keys()
            return
        try:
            tx = float(target.get("target_x"))
            ty = float(target.get("target_y"))
            tol = float(target.get("arrive_tol_px", 25.0))
            plat_raw = target.get("target_plat_id")
            plat_id = None if plat_raw is None else int(plat_raw)
        except (TypeError, ValueError):
            self._finish_active_clear("bad_target", moment)
            return
        step_vars = state.setdefault("step_vars", {})
        in_range = self._active_clear_target_reached(
            world, tx, ty, tol, plat_id
        )
        if in_range:
            # 到点后先停住并松掉导航键，再等待角色在容差范围内真正停稳，
            # 避免高速掠过/仍在滑行时立刻进入下一步（例如开背包或点击模板）。
            if not step_vars.get("stop_issued"):
                try:
                    self._arbiter.clear_priority(NAV)
                except Exception:
                    pass
                release_fn = getattr(self._navigator, "release_keys", None)
                if callable(release_fn):
                    try:
                        release_fn()
                    except Exception:
                        pass
                set_plan_fn = getattr(self._navigator, "set_plan", None)
                if callable(set_plan_fn):
                    try:
                        set_plan_fn(None)
                    except Exception:
                        pass
                if not getattr(self._arbiter, "paused", False) and not getattr(
                    self._arbiter, "lease_active", False
                ):
                    try:
                        self._arbiter.tick()
                    except Exception:
                        pass
                step_vars["stop_issued"] = True
            try:
                settle_sec = max(
                    0.0, float(step.get("settle_sec", 0.25))
                )
                settle_vx = max(
                    0.0, float(step.get("settle_vx_px", 15.0))
                )
                settle_vy = max(
                    0.0, float(step.get("settle_vy_px", 25.0))
                )
            except (TypeError, ValueError):
                settle_sec, settle_vx, settle_vy = 0.25, 15.0, 25.0
            try:
                vx = float(getattr(world, "vx", 0.0) or 0.0)
                vy = float(getattr(world, "vy", 0.0) or 0.0)
            except (TypeError, ValueError):
                vx = vy = 0.0
            state["subphase"] = "settling"
            if abs(vx) <= settle_vx + 1e-9 and abs(vy) <= settle_vy + 1e-9:
                settle_since = step_vars.get("settle_since")
                if settle_since is None:
                    step_vars["settle_since"] = moment
                settled_for = moment - float(step_vars["settle_since"])
                if settled_for >= settle_sec - 1e-9:
                    _LOG.log_event(
                        INFO,
                        "guard",
                        "主动消除步骤已停稳",
                        step_index=int(state.get("step_index", 0) or 0),
                        step_type="move_to",
                        x=round(float(getattr(world, "wx", tx)), 1),
                        y=round(float(getattr(world, "wy", ty)), 1),
                        vx=round(vx, 1),
                        vy=round(vy, 1),
                        settle_sec=round(settle_sec, 2),
                    )
                    self._steps_advance(state, moment)
                    return
            else:
                step_vars["settle_since"] = None
            if self._steps_timeout_reached(state, step, moment):
                self._steps_fail_timeout(state, step, moment)
            return
        if step_vars.get("stop_issued") or step_vars.get("settle_since") is not None:
            # 停稳确认期间被击退/滑出容差范围：重新规划并清掉停稳计时。
            step_vars["settle_since"] = None
            step_vars["stop_issued"] = False
            step_vars["planned"] = False
        if self._steps_timeout_reached(state, step, moment):
            self._steps_fail_timeout(state, step, moment)
            return
        try:
            self._arbiter.clear_priority(COMBAT)
        except Exception:
            pass
        planner = getattr(self, "_planner", None)
        if planner is None:
            resolver = getattr(self, "_planner_for", None)
            if callable(resolver):
                try:
                    planner = resolver(int(map_id or 0))
                except Exception:
                    planner = None
        if not step_vars.get("planned"):
            retry_at = float(step_vars.get("plan_retry_at", 0.0) or 0.0)
            if moment < retry_at - 1e-9:
                self._workflow_release_event_keys()
                return
            plan = None
            plan_error = ""
            if planner is not None:
                try:
                    if plat_id is not None and hasattr(planner, "plan_to_plat"):
                        plan = planner.plan_to_plat(world, plat_id, tx)
                    else:
                        plan = planner.plan(world, (tx, ty))
                except Exception as exc:
                    plan_error = f"{type(exc).__name__}: {exc}"
                    plan = None
            plan_steps = (
                list(getattr(plan, "steps", None) or ())
                if plan is not None
                else []
            )
            if plan is not None and plan_steps:
                try:
                    self._navigator.set_plan(plan)
                except Exception:
                    pass
                step_vars["planned"] = True
                step_vars["nav_last_update"] = moment
                step_vars["plan_empty_logged"] = False
                step_vars["plan_empty_reason"] = ""
                step_vars["plan_empty_count"] = 0
                step_vars["plan_empty_since"] = None
                state["subphase"] = "navigating"
            else:
                # 被击退/武器击飞瞬间可能暂时无平台归属或不可达，规划结果为空；
                # 不能把 planned 置真原地死等，应按间隔持续重试直到重新可达。
                step_vars["planned"] = False
                if plan_error:
                    plan_reason = plan_error
                else:
                    stats_fn = getattr(planner, "stats", None)
                    stats = {}
                    if callable(stats_fn):
                        try:
                            stats = stats_fn() or {}
                        except Exception:
                            stats = {}
                    plan_reason = str(
                        stats.get("reason") or "empty_plan"
                    ) if isinstance(stats, dict) else "empty_plan"
                empty_count = int(step_vars.get("plan_empty_count", 0) or 0) + 1
                step_vars["plan_empty_count"] = empty_count
                if step_vars.get("plan_empty_since") is None:
                    step_vars["plan_empty_since"] = moment
                empty_since = float(
                    step_vars.get("plan_empty_since", moment) or moment
                )
                if state.get("search_only"):
                    try:
                        empty_limit = max(
                            1, int(step.get("search_no_goal_limit", 3) or 3)
                        )
                    except (TypeError, ValueError):
                        empty_limit = 3
                    try:
                        empty_limit_sec = max(
                            0.0,
                            float(step.get("search_no_goal_sec", 1.0) or 0.0),
                        )
                    except (TypeError, ValueError):
                        empty_limit_sec = 1.0
                    if (
                        empty_count >= empty_limit
                        or moment - empty_since >= empty_limit_sec - 1e-9
                    ):
                        _LOG.log_event(
                            WARN,
                            "guard",
                            "守卫最后已知位置暂无可达路线，结束搜寻",
                            guard_key=str(state.get("guard_key") or "-"),
                            reason=plan_reason,
                            empty_plan_count=empty_count,
                            elapsed_sec=round(max(0.0, moment - empty_since), 2),
                            map_id=str(map_id),
                            plat_id=getattr(world, "plat_id", None),
                        )
                        self._finish_active_clear("done", moment)
                        return
                if (
                    not step_vars.get("plan_empty_logged")
                    or step_vars.get("plan_empty_reason") != plan_reason
                ):
                    _LOG.log_event(
                        WARN,
                        "guard",
                        "主动消除步骤暂无可执行路线，等待重试",
                        step_index=int(state.get("step_index", 0) or 0),
                        step_type="move_to",
                        reason=plan_reason,
                        map_id=str(map_id),
                        plat_id=getattr(world, "plat_id", None),
                        world_x=round(float(getattr(world, "wx", 0.0) or 0.0), 1),
                        world_y=round(float(getattr(world, "wy", 0.0) or 0.0), 1),
                        target_x=round(tx, 1),
                        target_y=round(ty, 1),
                        **self._active_clear_guard_diag(state, moment),
                    )
                    step_vars["plan_empty_logged"] = True
                    step_vars["plan_empty_reason"] = plan_reason
                try:
                    interval = max(
                        0.0,
                        float(step.get("replan_interval_sec", 0.25) or 0.0),
                    )
                except (TypeError, ValueError):
                    interval = 0.25
                step_vars["plan_retry_at"] = moment + interval
                state["subphase"] = "waiting_plan"
                if not getattr(self._arbiter, "paused", False) and not getattr(
                    self._arbiter, "lease_active", False
                ):
                    try:
                        self._arbiter.tick()
                    except Exception:
                        pass
                return
        dt = max(
            0.0,
            moment - float(step_vars.get("nav_last_update", moment)),
        )
        dt = min(dt, _MAX_DT)
        step_vars["nav_last_update"] = moment
        nav_step = None
        step_getter = getattr(self._navigator, "current_step", None)
        if callable(step_getter):
            try:
                nav_step = step_getter()
            except Exception:
                nav_step = None
        try:
            update_fn = self._navigator.update
            try:
                nav_result = update_fn(world, dt, now=moment)
            except TypeError:
                nav_result = update_fn(world, dt)
        except Exception as exc:
            _LOG.log_event(
                WARN,
                "guard",
                "主动消除步骤导航更新失败",
                error=f"{type(exc).__name__}: {exc}",
            )
            self._finish_active_clear("nav_failed", moment)
            return
        nav_reason = str(getattr(nav_result, "reason", "") or "")
        actual_replan = bool(getattr(nav_result, "replan", False))
        nav_replan = actual_replan
        nav_finished = bool(getattr(nav_result, "finished", False))
        nav_state = str(getattr(nav_result, "state", "") or "")
        nav_idle_lost = bool(
            nav_state == "IDLE"
            and not nav_finished
            and getattr(self._navigator, "plan", None) is None
        )
        if actual_replan or nav_finished or nav_idle_lost:
            # 被怪击退/被抓绳失败/边超时后 Navigator 会返回 REPLAN 并清空内部路线；
            # 步骤执行器必须在这里重新规划到目标，不能停在原地等超时。
            if not nav_replan:
                # finished 仅表示这条临时路线走完但尚未到目标（例如落点被击退偏移）。
                nav_replan = True
            if nav_replan:
                state["retries"] = int(state.get("retries", 0) or 0) + 1
                self._active_clear_last_retries = int(state["retries"])
                _LOG.log_event(
                    WARN,
                    "guard",
                    "主动消除步骤导航重规划",
                    step_index=int(state.get("step_index", 0) or 0),
                    step_type="move_to",
                    reason=(
                        nav_reason
                        or ("route_finished" if nav_finished else "navigator_idle")
                    ),
                    retries=int(state["retries"]),
                    map_id=str(map_id),
                    world_x=round(float(getattr(world, "wx", 0.0) or 0.0), 1),
                    world_y=round(float(getattr(world, "wy", 0.0) or 0.0), 1),
                    target_x=round(tx, 1),
                    target_y=round(ty, 1),
                    **self._active_clear_guard_diag(state, moment),
                )
                if (
                    actual_replan
                    and nav_step is not None
                    and planner is not None
                    and nav_reason not in ("", "off_src_platform", "guard_block")
                ):
                    note_fn = getattr(planner, "note_failure", None)
                    if callable(note_fn):
                        try:
                            note_fn(nav_step)
                        except Exception:
                            pass
                try:
                    self._navigator.set_plan(None)
                except Exception:
                    pass
                try:
                    self._arbiter.clear_priority(NAV)
                except Exception:
                    pass
                step_vars["planned"] = False
                step_vars["nav_last_update"] = moment
                step_vars["stop_issued"] = False
                step_vars["settle_since"] = None
                state["subphase"] = "replanning"
        if not getattr(self._arbiter, "paused", False) and not getattr(
            self._arbiter, "lease_active", False
        ):
            try:
                self._arbiter.tick()
            except Exception:
                pass

    def _pump_step_press_key(
        self, state: dict, step: dict, moment: float
    ) -> None:
        if self._steps_timeout_reached(state, step, moment):
            self._steps_fail_timeout(state, step, moment)
            return
        key = str(step.get("key") or "")
        if not key:
            self._finish_active_clear("invalid_step", moment)
            return
        press = max(0.001, float(step.get("press_sec", 0.08)))
        gap = max(0.0, float(step.get("gap_sec", 0.25)))
        step_vars = state.setdefault("step_vars", {})
        sub = str(state.get("subphase") or "")
        if sub == "":
            self._workflow_submit_keys((key,), press + 0.05)
            state["subphase"] = "press"
            step_vars["release_at"] = moment + press
            return
        if sub == "press":
            release_at = float(step_vars.get("release_at", moment))
            if moment < release_at - 1e-9:
                self._workflow_submit_keys(
                    (key,), release_at - moment + 0.05
                )
                return
            self._workflow_release_event_keys()
            state["subphase"] = "gap"
            step_vars["gap_until"] = moment + gap
            if gap <= 0.0:
                self._steps_advance(state, moment)
            return
        if sub == "gap":
            if moment < float(step_vars.get("gap_until", moment)) - 1e-9:
                self._workflow_release_event_keys()
                return
            self._steps_advance(state, moment)
            return
        self._steps_advance(state, moment)

    def _pump_step_wait_template(
        self, state: dict, step: dict, moment: float, frame
    ) -> None:
        path = str(step.get("template_path") or "")
        threshold = float(step.get("threshold", 0.75))
        if self._active_clear_match(frame, path, threshold) is not None:
            self._steps_advance(state, moment)
            return
        state["retries"] = int(state.get("retries", 0) or 0) + 1
        self._active_clear_last_retries = int(state["retries"])
        if self._steps_timeout_reached(state, step, moment):
            self._steps_fail_timeout(state, step, moment)
            return
        self._workflow_release_event_keys()

    def _pump_step_click_template(
        self, state: dict, step: dict, moment: float, frame
    ) -> None:
        if self._steps_timeout_reached(state, step, moment):
            self._steps_fail_timeout(state, step, moment)
            return
        path = str(step.get("template_path") or "")
        threshold = float(step.get("threshold", 0.75))
        step_vars = state.setdefault("step_vars", {})
        step_vars["active_template"] = path
        hit = self._active_clear_match(frame, path, threshold)
        self._active_clear_note_match_score(step_vars, frame, path, hit)
        if hit is None:
            state["retries"] = int(state.get("retries", 0) or 0) + 1
            self._active_clear_last_retries = int(state["retries"])
            if self._steps_timeout_reached(state, step, moment):
                self._steps_fail_timeout(state, step, moment)
                return
            self._workflow_release_event_keys()
            return
        ax, ay = self._active_clear_hit_abs(
            frame, hit, step.get("offset")
        )
        button = str(step.get("button", "left") or "left")
        count = max(1, int(step.get("count", 1) or 1))
        try:
            clicked = self._arbiter.safety_click_at(
                ax, ay, button, count, now=moment
            )
        except Exception:
            clicked = False
        if not clicked:
            self._steps_mouse_failed(state, moment, "click_template_failed")
            return
        _LOG.log_event(
            INFO,
            "guard",
            "主动消除步骤执行点击模板",
            step_index=int(state.get("step_index", 0) or 0),
            step_type="click_template",
            abs_x=int(ax),
            abs_y=int(ay),
            button=button,
            count=int(count),
            score=round(float(hit.get("score", 0.0) or 0.0), 3),
            partial=bool(hit.get("partial", False)),
        )
        try:
            self._arbiter.tick()
        except Exception:
            pass
        self._steps_advance(state, moment)

    def _pump_step_drag_item_drop(
        self, state: dict, step: dict, moment: float, frame
    ) -> None:
        if self._steps_timeout_reached(state, step, moment):
            self._steps_fail_timeout(state, step, moment)
            return
        item_path = str(step.get("item_template") or "")
        threshold = float(step.get("threshold", 0.75))
        step_vars = state.setdefault("step_vars", {})
        sub = str(state.get("subphase") or "")

        if sub in ("", "want_item"):
            step_vars["active_template"] = item_path
            hit = self._active_clear_match(frame, item_path, threshold)
            self._active_clear_note_match_score(
                step_vars, frame, item_path, hit
            )
            if hit is None:
                state["retries"] = int(state.get("retries", 0) or 0) + 1
                self._active_clear_last_retries = int(state["retries"])
                if self._steps_timeout_reached(state, step, moment):
                    try:
                        best_score = float(
                            step_vars.get("best_score", 0.0) or 0.0
                        )
                    except (TypeError, ValueError):
                        best_score = 0.0
                    _LOG.log_event(
                        WARN,
                        "guard",
                        "主动消除步骤丢弃物品未找到",
                        step_index=int(state.get("step_index", 0) or 0),
                        step_type="drag_item_drop",
                        template=item_path or "-",
                        best_score=round(best_score, 4),
                        retries=int(state.get("retries", 0) or 0),
                    )
                    self._finish_active_clear("missing_item", moment)
                    return
                self._workflow_release_event_keys()
                return
            item_abs = self._active_clear_hit_abs(frame, hit)
            drop_abs = self._active_clear_drag_target_abs(
                frame, hit, step, item_abs
            )
            step_vars["item_abs"] = [int(item_abs[0]), int(item_abs[1])]
            step_vars["drop_abs"] = [int(drop_abs[0]), int(drop_abs[1])]
            step_vars["item_hit"] = {
                "cx": float(hit.get("cx", 0.0)),
                "cy": float(hit.get("cy", 0.0)),
                "score": float(hit.get("score", 0.0) or 0.0),
                "partial": bool(hit.get("partial", False)),
            }
            state["subphase"] = "click_item"
            return

        if sub == "click_item":
            # 第 1 次单击：点击物品模板所在位置。
            item_abs = step_vars.get("item_abs") or [0, 0]
            try:
                clicked = self._arbiter.safety_click_at(
                    int(item_abs[0]), int(item_abs[1]), "left", 1, now=moment
                )
            except Exception:
                clicked = False
            if not clicked:
                self._steps_mouse_failed(state, moment, "drop_item_click_failed")
                return
            try:
                self._arbiter.tick()
            except Exception:
                pass
            state["subphase"] = "move_to_drop"
            return

        if sub == "move_to_drop":
            # 从当前鼠标位置（物品）移动自定义距离到道具栏外。
            target = step_vars.get("drop_abs") or [0, 0]
            try:
                ok = self._arbiter.safety_mouse_move_abs(
                    int(target[0]), int(target[1]), now=moment
                )
            except Exception:
                ok = False
            if not ok:
                self._steps_mouse_failed(state, moment, "drop_move_failed")
                return
            state["subphase"] = "click_drop"
            return

        if sub == "click_drop":
            # 第 2 次单击：在目标位置点击，触发丢弃数量弹窗。
            target = step_vars.get("drop_abs") or [0, 0]
            try:
                clicked = self._arbiter.safety_click_at(
                    int(target[0]), int(target[1]), "left", 1, now=moment
                )
            except Exception:
                clicked = False
            if not clicked:
                self._steps_mouse_failed(state, moment, "drop_click_failed")
                return
            try:
                self._arbiter.tick()
            except Exception:
                pass
            state["subphase"] = "wait_popup"
            step_vars["after_drop_at"] = moment
            _LOG.log_event(
                INFO,
                "guard",
                "主动消除步骤拖拽丢弃点击完成",
                step_index=int(state.get("step_index", 0) or 0),
                step_type="drag_item_drop",
                item_abs=step_vars.get("item_abs"),
                drop_abs=step_vars.get("drop_abs"),
                item_score=round(
                    float((step_vars.get("item_hit") or {}).get("score", 0.0) or 0.0),
                    3,
                ),
                item_partial=bool(
                    (step_vars.get("item_hit") or {}).get("partial", False)
                ),
            )
            return

        if sub == "wait_popup":
            popup_path = str(
                step.get("quantity_popup_template") or ""
            ).strip()
            ready = False
            if popup_path:
                step_vars["active_template"] = popup_path
                hit = self._active_clear_match(
                    frame, popup_path, threshold
                )
                self._active_clear_note_match_score(
                    step_vars, frame, popup_path, hit
                )
                if hit is not None:
                    ready = True
                else:
                    state["retries"] = int(state.get("retries", 0) or 0) + 1
                    self._active_clear_last_retries = int(state["retries"])
                    if self._steps_timeout_reached(state, step, moment):
                        self._steps_fail_timeout(state, step, moment)
                        return
                    self._workflow_release_event_keys()
                    return
            else:
                # 默认不识别数量弹窗：短暂等待弹窗出现后直接逐键输入数量。
                try:
                    delay = max(
                        0.0, float(step.get("popup_delay_sec", 0.10) or 0.0)
                    )
                except (TypeError, ValueError):
                    delay = 0.10
                after_at = float(step_vars.get("after_drop_at", moment))
                if moment - after_at >= delay - 1e-9:
                    ready = True
                else:
                    self._workflow_release_event_keys()
                    return
            if ready:
                try:
                    count = max(1, int(step.get("drop_count", 1)))
                except (TypeError, ValueError):
                    count = 1
                confirm = self._canonical_single_key(
                    step.get("confirm_key"), "enter"
                )
                seq = [str(ch) for ch in str(count)] + [confirm]
                step_vars["popup_seq"] = seq
                step_vars["popup_index"] = 0
                step_vars["popup_hold_key"] = ""
                state["subphase"] = "popup_keys"
            return

        if sub == "popup_keys":
            seq = list(step_vars.get("popup_seq") or [])
            idx = int(step_vars.get("popup_index", 0) or 0)
            hold_key = str(step_vars.get("popup_hold_key") or "")
            if hold_key:
                release_at = float(
                    step_vars.get("popup_release_at", moment) or 0.0
                )
                if moment < release_at - 1e-9:
                    self._workflow_submit_keys(
                        (hold_key,), release_at - moment + 0.05
                    )
                    return
                self._workflow_release_event_keys()
                step_vars["popup_hold_key"] = ""
                step_vars["popup_index"] = idx + 1
                return
            if idx >= len(seq):
                self._steps_advance(state, moment)
                return
            key = str(seq[idx] or "")
            if not key:
                step_vars["popup_index"] = idx + 1
                return
            press = self._active_clear_press_sec()
            self._workflow_submit_keys((key,), press + 0.05)
            step_vars["popup_hold_key"] = key
            step_vars["popup_release_at"] = moment + press
            return

        self._steps_advance(state, moment)

    def _pump_step_attack_until_gone(
        self, state: dict, step: dict, moment: float, frame
    ) -> None:
        step_vars = state.setdefault("step_vars", {})
        attack_key = str(step.get("attack_key") or "a")
        target_template = str(step.get("target_template") or "")
        threshold = float(step.get("threshold", 0.75))
        try:
            missing_frames = max(1, int(step.get("missing_frames", 4)))
        except (TypeError, ValueError):
            missing_frames = 4
        press = max(0.001, float(step.get("press_sec", 0.08)))
        gap = max(0.0, float(step.get("gap_sec", 0.25)))
        elapsed = max(
            0.0,
            moment - float(state.get("phase_started_at", moment)),
        )
        if target_template and frame is not None:
            hit = self._active_clear_match(
                frame, target_template, threshold
            )
            raw_score = None
            if isinstance(hit, dict) and hit.get("score") is not None:
                try:
                    raw_score = float(hit.get("score"))
                except (TypeError, ValueError):
                    raw_score = None
            if raw_score is None:
                matcher = getattr(self, "_active_clear_matcher", None)
                candidate_score = getattr(matcher, "last_score", None)
                if candidate_score is not None:
                    try:
                        raw_score = float(candidate_score)
                    except (TypeError, ValueError):
                        raw_score = None
            if raw_score is not None:
                try:
                    prev_best = float(step_vars.get("best_score", 0.0) or 0.0)
                except (TypeError, ValueError):
                    prev_best = 0.0
                step_vars["best_score"] = round(
                    max(prev_best, raw_score), 4
                )
            if isinstance(hit, dict):
                step_vars["target_partial"] = bool(hit.get("partial", False))
                bbox = hit.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    try:
                        step_vars["last_bbox"] = [
                            round(float(bbox[0]), 1),
                            round(float(bbox[1]), 1),
                            round(float(bbox[2]), 1),
                            round(float(bbox[3]), 1),
                        ]
                    except (TypeError, ValueError):
                        pass
            if hit is None:
                streak = int(step_vars.get("missing_streak", 0) or 0) + 1
                step_vars["missing_streak"] = streak
                missing_since = step_vars.get("missing_since")
                if missing_since is None:
                    missing_since = moment
                    step_vars["missing_since"] = moment
                try:
                    missing_confirm_sec = max(
                        0.0,
                        float(step.get("missing_confirm_sec", 0.8) or 0.0),
                    )
                except (TypeError, ValueError):
                    missing_confirm_sec = 0.8
                # 必须曾经命中过目标模板，且连续缺失同时满足帧数和时长，
                # 避免攻击特效/受击闪白短暂遮挡导致只按一次就提前停手。
                if (
                    bool(step_vars.get("target_seen", False))
                    and streak >= missing_frames
                    and moment - float(missing_since)
                    >= missing_confirm_sec - 1e-9
                ):
                    self._workflow_release_event_keys()
                    step_vars["attack_holding"] = False
                    _LOG.log_event(
                        INFO,
                        "guard",
                        "攻击步骤确认目标已消失，停止攻击",
                        step_index=int(state.get("step_index", 0) or 0),
                        step_type="attack_until_gone",
                        missing_frames=int(streak),
                        missing_sec=round(
                            moment - float(missing_since), 2
                        ),
                    )
                    self._steps_advance(state, moment)
                    return
            else:
                step_vars["target_seen"] = True
                step_vars["missing_streak"] = 0
                step_vars["missing_since"] = None
        try:
            timeout = float(step.get("timeout_sec", 0.0) or 0.0)
        except (TypeError, ValueError):
            timeout = 0.0
        timeout_hit = timeout > 0.0 and elapsed >= timeout - 1e-9
        timeout_action = str(
            step.get("on_timeout", "fail") or "fail"
        ).strip().lower()
        if not target_template:
            if timeout_hit:
                self._workflow_release_event_keys()
                step_vars["attack_holding"] = False
                if timeout_action == "handover":
                    self._log_attack_timeout_handover(
                        state, step, moment, "no_target_template"
                    )
                    self._steps_handover(state, moment)
                    return
                self._steps_advance(state, moment)
                return
        elif timeout_hit:
            if timeout_action == "handover":
                self._workflow_release_event_keys()
                step_vars["attack_holding"] = False
                self._log_attack_timeout_handover(
                    state, step, moment, "timeout"
                )
                self._steps_handover(state, moment)
                return
            self._steps_fail_timeout(state, step, moment)
            return
        holding = bool(step_vars.get("attack_holding"))
        release_at = float(
            step_vars.get("attack_release_at", moment) or 0.0
        )
        if holding:
            if moment < release_at - 1e-9:
                self._workflow_submit_keys(
                    (attack_key,), release_at - moment + 0.05
                )
                return
            self._workflow_release_event_keys()
            step_vars["attack_holding"] = False
            step_vars["attack_next_at"] = moment + gap
            return
        next_at = float(step_vars.get("attack_next_at", 0.0) or 0.0)
        if moment < next_at - 1e-9:
            self._workflow_release_event_keys()
            return
        self._workflow_submit_keys((attack_key,), press + 0.05)
        step_vars["attack_holding"] = True
        step_vars["attack_release_at"] = moment + press
        step_vars["attacks_sent"] = int(step_vars.get("attacks_sent", 0) or 0) + 1

    def _log_attack_timeout_handover(
        self,
        state: dict,
        step: dict,
        moment: float,
        reason_text: str,
    ) -> None:
        del moment
        sv = state.get("step_vars") or {}
        try:
            best = float(sv.get("best_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            best = 0.0
        try:
            timeout = float(step.get("timeout_sec", 0.0) or 0.0)
        except (TypeError, ValueError):
            timeout = 0.0
        _LOG.log_event(
            WARN,
            "guard",
            "攻击步骤超时按配置移交后置策略",
            reason=reason_text,
            step_index=int(state.get("step_index", 0) or 0),
            step_type="attack_until_gone",
            timeout_sec=round(timeout, 2),
            target_seen=bool(sv.get("target_seen", False)),
            best_score=round(best, 4),
            target_partial=bool(sv.get("target_partial", False)),
            best_bbox=sv.get("last_bbox"),
            missing_streak=int(sv.get("missing_streak", 0) or 0),
            attacks_sent=int(sv.get("attacks_sent", 0) or 0),
        )

    def _pump_step_wait(
        self, state: dict, step: dict, moment: float
    ) -> None:
        try:
            duration = max(0.0, float(step.get("duration_sec", 0.0) or 0.0))
        except (TypeError, ValueError):
            duration = 0.0
        elapsed = max(
            0.0,
            moment - float(state.get("phase_started_at", moment)),
        )
        if elapsed >= duration - 1e-9:
            self._steps_advance(state, moment)
            return
        self._workflow_release_event_keys()

    def _pump_active_clear_steps(
        self, state: dict, moment: float, world, frame
    ) -> None:
        if moment >= float(state.get("deadline", moment)) - 1e-9:
            self._workflow_release_event_keys()
            self._finish_active_clear("timeout", moment)
            return
        steps = state.get("steps") or []
        idx = int(state.get("step_index", 0) or 0)
        if idx < 0 or idx >= len(steps):
            self._steps_handover(state, moment)
            return
        if "phase_started_at" not in state:
            state["phase_started_at"] = moment
        step = steps[idx]
        stype = str(step.get("type") or "")
        state["step_type"] = stype
        state["phase"] = stype
        self._active_clear_phase = stype
        if stype == "move_to":
            self._pump_step_move_to(state, step, moment, world)
        elif stype == "press_key":
            self._pump_step_press_key(state, step, moment)
        elif stype == "wait_template":
            self._pump_step_wait_template(state, step, moment, frame)
        elif stype == "click_template":
            self._pump_step_click_template(state, step, moment, frame)
        elif stype == "drag_item_drop":
            self._pump_step_drag_item_drop(state, step, moment, frame)
        elif stype == "attack_until_gone":
            self._pump_step_attack_until_gone(state, step, moment, frame)
        elif stype == "wait":
            self._pump_step_wait(state, step, moment)
        else:
            _LOG.log_event(
                WARN,
                "guard",
                "主动消除步骤类型非法",
                step_index=idx,
                step_type=stype,
            )
            self._workflow_release_event_keys()
            self._finish_active_clear("invalid_step", moment)

    def _pump_active_clear(
        self,
        now: float | None = None,
        *,
        world=None,
        frame=None,
    ) -> None:
        state = self._active_clear
        if state is None:
            self._active_clear_phase = "IDLE"
            return
        moment = self._clock() if now is None else float(now)
        mode = str(state.get("mode") or "")
        if mode in ("workflow", "steps"):
            if self._active_clear_lease_active(moment):
                self._finish_active_clear("override", moment)
                return
            if getattr(self._arbiter, "paused", False):
                self._finish_active_clear("paused", moment, release=False)
                return
            state["last_pump_at"] = moment
            if mode == "steps":
                self._pump_active_clear_steps(state, moment, world, frame)
            else:
                self._pump_active_clear_workflow(state, moment, world, frame)
            return
        if mode == "closing":
            if self._active_clear_lease_active(moment):
                self._finish_active_clear("override", moment)
                return
            if getattr(self._arbiter, "paused", False):
                self._finish_active_clear("paused", moment, release=False)
                return
            release_at = float(state.get("close_release_at", moment))
            if moment < release_at - 1e-9:
                key = str(state.get("inventory_key") or "i")
                try:
                    self._arbiter.submit(
                        KeyRequest(
                            (key,),
                            EVENT,
                            max(0.05, release_at - moment + 0.05),
                        )
                    )
                    if not self._active_clear_lease_active(moment):
                        self._arbiter.tick()
                except Exception:
                    pass
                return
            self._active_clear = None
            self._active_clear_phase = "IDLE"
            try:
                self._arbiter.clear_priority(EVENT)
                self._arbiter.submit(KeyRequest((), EVENT, 0.0))
                if not getattr(self._arbiter, "paused", False) and not self._active_clear_lease_active(moment):
                    self._arbiter.tick()
                if state.get("released_pause") and not self._active_clear_lease_active(moment):
                    self._arbiter.emergency_stop()
            except Exception:
                pass
            return
        if self._arbiter.lease_active:
            self._finish_active_clear("override", moment)
            return
        if moment >= float(state["deadline"]):
            self._finish_active_clear("timeout", moment)
            return
        if self._arbiter.paused and not state.get("released_pause"):
            self._arbiter.resume()
            state["released_pause"] = True
        phase, keys, remaining = self._active_clear_phase_at(state, moment)
        if phase is None:
            self._finish_active_clear("done", moment)
            return
        state["phase"] = phase
        self._active_clear_phase = phase
        ttl = max(0.05, remaining + 0.05)
        self._arbiter.submit(KeyRequest(tuple(keys), EVENT, ttl))
        self._arbiter.tick()

    def _finish_active_clear(
        self, reason: str, now: float | None = None, *, release: bool = True
    ) -> None:
        state = self._active_clear
        if state is None:
            self._active_clear_phase = "IDLE"
            return
        moment = self._clock() if now is None else float(now)
        if state.get("mode") == "closing":
            self._active_clear = None
            self._active_clear_phase = "IDLE"
            self._active_clear_last_result = str(reason)
            try:
                self._arbiter.clear_priority(EVENT)
                self._arbiter.submit(KeyRequest((), EVENT, 0.0))
                if not getattr(self._arbiter, "paused", False) and not self._active_clear_lease_active(moment):
                    self._arbiter.tick()
            except Exception:
                pass
            return
        prev_phase = str(state.get("phase") or self._active_clear_phase or "IDLE")
        retries = int(state.get("retries", 0) or 0)
        step_index = (
            int(state.get("step_index", -1))
            if state.get("mode") == "steps"
            else -1
        )
        step_type = (
            str(state.get("step_type") or "")
            if state.get("mode") == "steps"
            else ""
        )
        search_only = bool(state.get("search_only"))
        reason_text = str(reason)
        guard_key_for_failure = str(state.get("guard_key") or "")
        external_interrupt = (
            reason_text
            in (
                "override",
                "override_end",
                "paused",
                "pause",
                "emergency",
                "stop",
                "map_change",
                "release_all",
                "reload_guard",
                "resume",
                "safety",
                "event",
                "search_found",
            )
            or reason_text.startswith("soft:")
        )
        if (
            not search_only
            and reason_text != "done"
            and not external_interrupt
            and guard_key_for_failure
        ):
            mark_failed = getattr(
                self._guard_handler, "mark_active_clear_failed", None
            )
            if callable(mark_failed):
                try:
                    mark_failed(guard_key_for_failure, moment)
                except Exception:
                    pass
        mouse_held = bool(state.get("mouse_held"))
        mouse_forced_up = False
        # 任何非正常完成的中断都强制抬一次左键，覆盖点击/拖拽步骤中途被打断的情况。
        if mouse_held or str(reason) != "done":
            try:
                self._arbiter.safety_mouse_up("left", force=True, now=moment)
                mouse_forced_up = True
            except Exception:
                pass
            state["mouse_held"] = False
        self._active_clear_last_result = str(reason)
        self._active_clear_last_retries = retries
        duration = max(0.0, moment - float(state.get("started_at", moment)))
        try:
            guard_lost_at = state.get("guard_lost_at")
            guard_lost_sec = (
                0.0
                if guard_lost_at is None
                else max(0.0, moment - float(guard_lost_at))
            )
        except (TypeError, ValueError):
            guard_lost_sec = 0.0
        paused = bool(getattr(self._arbiter, "paused", False))
        lease = self._active_clear_lease_active(moment)
        skip_inventory = (
            (not release)
            or paused
            or lease
            or str(reason)
            in (
                "override",
                "override_end",
                "emergency",
                "stop",
                "pause",
                "resume",
                "map_change",
                "release_all",
                "reload_guard",
            )
            or str(reason).startswith("soft:")
        )
        level = INFO if reason == "done" else WARN
        if bool(state.get("inventory_open")) and not skip_inventory:
            # 非阻塞收尾：先按住背包键 press_sec，再在后续 _pump_active_clear
            # 中释放按键并清空 EVENT，避免同帧 submit 后马上 clear_priority 把按键吞掉。
            try:
                inv_key = self._canonical_single_key(
                    state.get("inventory_key")
                    or self._active_clear_config().get("inventory_key"),
                    "i",
                )
                hold = max(
                    0.05,
                    float(
                        state.get("press_sec")
                        or self._active_clear_config().get("press_sec", 0.08)
                        or 0.08
                    ),
                )
                self._active_clear = {
                    "source": state.get("source", "-"),
                    "manual": bool(state.get("manual", False)),
                    "started_at": state.get("started_at", moment),
                    "mode": "closing",
                    "reason": str(reason),
                    "phase": "CLOSE_INVENTORY",
                    "origin_phase": prev_phase,
                    "retries": retries,
                    "inventory_key": inv_key,
                    "close_started_at": moment,
                    "close_release_at": moment + hold,
                    "released_pause": bool(state.get("released_pause", False)),
                    "mouse_held": False,
                    "inventory_open": False,
                }
                self._active_clear_phase = "CLOSE_INVENTORY"
                self._arbiter.clear_priority(EVENT)
                self._arbiter.submit(
                    KeyRequest((inv_key,), EVENT, hold + 0.05)
                )
                if not paused and not lease:
                    self._arbiter.tick()
            except Exception:
                self._active_clear = None
                self._active_clear_phase = "IDLE"
            _LOG.log_event(
                level,
                "guard",
                "主动消除流程结束",
                origin=state.get("source", "-"),
                reason=str(reason),
                phase=prev_phase,
                retries=retries,
                duration_sec=round(duration, 2),
                mouse_forced_up=bool(mouse_forced_up),
                step_index=step_index,
                step_type=step_type or "-",
                guard_key=str(state.get("guard_key") or "-"),
                track_id=int(state.get("track_id", 0) or 0),
                guard_lost_sec=round(guard_lost_sec, 2),
                abandon_reason=(None if str(reason) == "done" else str(reason)),
                closing_inventory=True,
            )
            self.command_log.append(f"active_clear {reason}")
            return
        self._active_clear = None
        self._active_clear_phase = "IDLE"
        try:
            self._arbiter.clear_priority(EVENT)
            self._arbiter.submit(KeyRequest((), EVENT, 0.0))
            if not paused and not lease:
                self._arbiter.tick()
            if release and state.get("released_pause") and not lease:
                self._arbiter.emergency_stop()
        except Exception:
            pass
        _LOG.log_event(
            level,
            "guard",
            "主动消除流程结束",
            origin=state.get("source", "-"),
            reason=str(reason),
            phase=prev_phase,
            retries=retries,
            duration_sec=round(duration, 2),
            mouse_forced_up=bool(mouse_forced_up),
            step_index=step_index,
            step_type=step_type or "-",
            guard_key=str(state.get("guard_key") or "-"),
            track_id=int(state.get("track_id", 0) or 0),
            guard_lost_sec=round(guard_lost_sec, 2),
            abandon_reason=(None if str(reason) == "done" else str(reason)),
        )
        self.command_log.append(f"active_clear {reason}")

    def _reload_waypoints(self, map_id: int) -> None:
        configured = load_waypoints(map_id, self._waypoint_path)
        self._patrol.set_waypoints(configured)
        self._map_waypoints = list(configured)
        self._patrol.reset()
        self._navigator.reset()
        if self._brain is not None:
            self._brain.reset()
        self._last_patrol_index = -1
        self._route_failures = 0

    def _reload_brain(self) -> None:
        if self._buff_active:
            self._cancel_buff(self._clock(), "reload_combat")
        face_lock = _face_lock_of(self._engine)
        try:
            if self._enable_combat:
                brain = load_brain(
                    profile_path=self._combat_profile_path,
                    face_lock=face_lock,
                    safety=self._safety,
                    event=self._event,
                    buff=self._buff,
                )
            else:
                try:
                    section = load_brain_profile(self._combat_profile_path)
                except Exception:
                    section = {
                        "safety_enabled": True,
                        "event_enabled": True,
                        "combat_enabled": False,
                        "handover_reset_nav": True,
                    }
                section = dict(section)
                section["safety_enabled"] = bool(self._enable_safety and self._safety is not None)
                section["event_enabled"] = bool(self._enable_event and self._event is not None)
                section["combat_enabled"] = False
                brain = Brain(
                    combat=_IdleCombat(),
                    profile={"brain": section},
                    safety=self._safety,
                    event=self._event,
                    buff=self._buff,
                )
        except Exception as exc:
            self.brain_error = f"{type(exc).__name__}: {exc}"
            raise
        self._brain = brain
        self.brain_error = ""
        if self._guard_handler is not None:
            setter = getattr(self._brain, "set_guard", None)
            if callable(setter):
                setter(self._guard_handler)
        self._install_combat_bounds()
        self._navigator.reset_transient_state_on_resume(self._clock())
        self._last_patrol_index = -1
        self._route_failures = 0

    def _reload_guard(self) -> None:
        """热重载 guard_profile.json：更新状态机与视觉守卫识别适配层。"""
        old_handler = self._guard_handler
        old_enabled = bool(getattr(old_handler, "enabled", False))
        old_profile = (
            old_handler.profile
            if old_handler is not None and hasattr(old_handler, "profile")
            else None
        )
        old_state = getattr(old_handler, "state", None) if old_handler is not None else None
        guard_was_active = bool(self._guard_route_active) or (
            old_state is not None and old_state != GuardState.IDLE
        )
        try:
            if self._guard_handler is None:
                self._guard_handler = GuardHandler(
                    profile_path=self._guard_profile_path,
                    platform_bounds_provider=self._guard_platform_bounds,
                )
            else:
                self._guard_handler.reload(profile_path=self._guard_profile_path)
                self._guard_handler.set_platform_bounds_provider(
                    self._guard_platform_bounds
                )
            self.guard_error = ""
        except Exception as exc:
            self.guard_error = f"{type(exc).__name__}: {exc}"
            raise
        new_handler = self._guard_handler
        new_enabled = bool(getattr(new_handler, "enabled", False))
        new_profile = (
            new_handler.profile
            if new_handler is not None and hasattr(new_handler, "profile")
            else None
        )
        runtime_impact = (
            guard_was_active
            or old_enabled != new_enabled
            or (new_enabled and old_profile != new_profile)
        )
        if runtime_impact and self._active_clear is not None:
            self._finish_active_clear("reload_guard", self._clock(), release=False)
        self._guard_route_active = False
        self._guard_route_kind = ""
        self._guard_escape_retry_until = 0.0
        self._guard_chase_replan_until = 0.0
        self._guard_kill_hold_until = 0.0
        self._guard_last_state = None
        self._guard_nav_resume_pending = False
        self._guard_rope_evading = False
        self._guard_rope_hold = False
        self._guard_safe_rope_id = None
        self._guard_rope_target_y = None
        self._guard_rope_warned_map = None
        if self._brain is not None:
            setter = getattr(self._brain, "set_guard", None)
            if callable(setter):
                setter(self._guard_handler)
        vision = getattr(self._engine, "vision", None)
        reload_fn = getattr(vision, "reload_guard_profile", None)
        if callable(reload_fn):
            try:
                reload_fn(profile_path=self._guard_profile_path)
            except Exception as exc:
                self.guard_error = f"{type(exc).__name__}: {exc}"
        self._wire_guard_confirm_provider()
        if runtime_impact:
            self._navigator.reset_transient_state_on_resume(self._clock())
        self.command_log.append("reload_guard")

    def _reload_safety(self) -> None:
        try:
            safety = Safety(
                profile_path=self._safety_profile_path,
                map_ready_provider=self._game_ready,
                watchdog=self._watchdog,
            )
        except Exception as exc:
            self.safety_error = f"{type(exc).__name__}: {exc}"
            raise
        self._safety = safety
        self.safety_error = ""
        if self._brain is not None:
            self._brain.set_safety(safety)
            self._brain.reset()
        self._navigator.reset_transient_state_on_resume(self._clock())

    def _reload_event(self) -> None:
        try:
            event = EventManager(profile_path=self._event_profile_path)
        except Exception as exc:
            self.event_error = f"{type(exc).__name__}: {exc}"
            raise
        self._event = event
        self.event_error = ""
        if self._brain is not None:
            self._brain.set_event(event)
            self._brain.reset()
        self._navigator.reset_transient_state_on_resume(self._clock())

    def _reload_edge_blacklist(self, map_id: int) -> None:
        planner = self._planner
        if planner is None or getattr(planner, "map_id", None) != map_id:
            return
        keys = load_edge_blacklist(map_id, self._edge_blacklist_path)
        setter = getattr(planner, "set_disabled_edges", None)
        if callable(setter):
            setter(keys)
            # 黑名单变化后旧路线可能踩在禁用边上，强制下一帧重规划。
            self._navigator.set_plan(None)

    # ---- T6.3 Buff / 击退守卫 --------------------------------------------

    def buff_state(self) -> dict:
        now = self._clock()
        info = (
            self._buff.state(now)
            if self._buff is not None
            else {
                "enabled": False,
                "stable_frames": 0,
                "stable_need": 0,
                "last_cast": "",
                "last_failed": "",
                "pending": None,
                "next_due_in": {},
            }
        )
        phase = "press" if now < self._buff_press_until else "cast"
        info.update(
            active=self._buff_active,
            current="" if self._buff_cast is None else self._buff_cast.name,
            phase=phase if self._buff_active else "idle",
            knockback_hold=self._knockback_hold,
        )
        return info

    def _start_buff(self, cast: BuffCast, now: float) -> None:
        self._buff_cast = cast
        self._buff_active = True
        self._buff_press_until = float(now) + max(0.0, cast.press_sec)
        self._buff_until = float(now) + max(cast.press_sec, cast.cast_lock_sec)
        self._navigator.reset_transient_state_on_resume(now)
        self._last_patrol_index = -1
        self._route_failures = 0
        self._last_ts = None

    def _tick_buff(self, now: float, packet, world: WorldState) -> None:
        cast = self._buff_cast
        if cast is None:
            self._buff_active = False
            return
        keys = tuple(cast.keys) if now < self._buff_press_until else ()
        self._arbiter.submit(KeyRequest(keys, NAV, 0.2))
        self._arbiter.tick()
        result = NavResult("BUFF", keys, 0, 0, reason=f"buff:{cast.name}")
        self._record(packet, world, result, priority=NAV)
        if now >= self._buff_until:
            self._finish_buff(now)

    def _finish_buff(self, now: float) -> None:
        cast = self._buff_cast
        self._arbiter.submit(KeyRequest((), NAV, 0.0))
        self._arbiter.tick()
        if cast is not None and self._buff is not None:
            self._buff.complete(cast, now)
        self._buff_active = False
        self._buff_cast = None
        self._navigator.reset_transient_state_on_resume(now)
        self._last_patrol_index = -1
        self._route_failures = 0
        self._last_ts = None

    def _cancel_buff(self, now: float, reason: str = "") -> None:
        """被打断：全松键并把这次 Buff 记为失败（短冷却后重试）。"""
        cast = self._buff_cast
        self._arbiter.submit(KeyRequest((), NAV, 0.0))
        self._arbiter.tick()
        if cast is not None and self._buff is not None:
            self._buff.fail(cast, now, reason)
        self._buff_active = False
        self._buff_cast = None
        self._navigator.reset_transient_state_on_resume(now)
        self._last_patrol_index = -1
        self._route_failures = 0
        self._last_ts = None

    def _reload_buff(self) -> None:
        profile = load_buff_profile(self._buff_profile_path)
        new_buff = BuffManager(profile)
        new_guard = KnockbackGuard(load_knockback_params(profile["knockback"]))
        if self._buff_active:
            self._cancel_buff(self._clock(), "reload_buff")
        self._buff = new_buff
        self._knockback = new_guard
        self._knockback_hold = False
        setter = getattr(self._brain, "set_buff", None) if self._brain is not None else None
        if callable(setter):
            setter(new_buff)
        self.buff_error = ""

    # ---- T6.2 物理标定 --------------------------------------------------

    def calibration_state(self) -> dict:
        session = self._calibration
        if session is None:
            return {
                "active": False,
                "phase": "idle",
                "mode": "all",
                "message": "未开始标定",
                "progress": 0.0,
                "result": None,
                "errors": [],
            }
        return session.status(self._clock())

    def _start_calibration(self, payload: dict) -> None:
        from ui_tools.calibration import CalibrationSession, load_calibration_params

        if self._calibration is not None and self._calibration.active:
            raise ValueError("标定已在进行中")
        if self._arbiter.lease_active:
            raise ValueError("外部接管中，先结束接管再标定")
        walk = bool(payload.get("walk", True))
        jump = bool(payload.get("jump", True))
        if not walk and not jump:
            raise ValueError("至少选择跑速或跳跃标定")
        mode = "all" if walk and jump else ("walk" if walk else "jump")
        snapshot = self._engine.latest_snapshot()
        if snapshot is None or not snapshot.ready:
            raise ValueError("状态估计尚未就绪，先等小地图定位稳定")

        params = load_calibration_params(self._calibration_profile_path)
        physics = read_json(self._profile_path, {}) or {}
        step = snapshot.measurement_step_px
        if step is None:
            step = float(physics.get("measurement_step_px", 1.0))
        expected_vx = max(
            1.0,
            float(physics.get("walk_speed", 125.0))
            * float(physics.get("speed_pct", 100.0))
            / 100.0,
        )
        picker = None
        world = snapshot.world
        if walk:
            if world.rope_id is not None:
                raise ValueError("角色挂在绳梯上，请先走到宽平台中央")
            if world.plat_id is None:
                raise ValueError("未锁定平台，请站到平地上再标定")
            topology = getattr(self._engine, "topology", None)
            platform_map = topology(snapshot.map_id) if callable(topology) else None
            platform = platform_map.platform(world.plat_id) if platform_map is not None else None
            if platform is None:
                raise ValueError("当前地图没有平台拓扑，无法确认跑动空间")
            width = float(platform.width)
            min_width = float(params["walk"]["min_platform_width_px"])
            if width < min_width:
                raise ValueError(
                    f"当前平台仅 {width:.0f}px 宽，至少要 {min_width:.0f}px，请换底部大平地"
                )
            dy = abs(platform.surface_y_at(world.wx) - world.wy)
            max_dy = float(params["walk"]["stance_dy_max_px"])
            if dy > max_dy:
                raise ValueError(f"角色离平台表面 {dy:.0f}px，请站稳再标定")
            need = expected_vx * float(params["walk"]["hold_sec"]) * 1.15 + 25.0

            def picker(wx: float, preferred: int) -> int:
                for direction in (preferred, -preferred):
                    room = (
                        (platform.x_max - wx)
                        if direction > 0
                        else (wx - platform.x_min)
                    )
                    if room >= need:
                        return direction
                return 1 if (platform.x_max - wx) >= (wx - platform.x_min) else -1

        # 标定期间机器人必须停手：先暂停，再把仲裁器临时解给标定按键。
        self._key_test = None
        if not self._paused:
            self.pause("calibration")
        else:
            self._navigator.reset()
            if self._brain is not None:
                self._brain.reset()
        self._calibration_arbiter_was_paused = self._arbiter.paused
        if self._calibration_arbiter_was_paused:
            self._arbiter.resume()
        self._last_ts = None
        self._ready_at = None
        self._calibration_keys = ()
        self._calibration = CalibrationSession(
            params,
            profile=physics,
            measurement_step_px=float(step),
            mode=mode,
            direction_picker=picker,
            started_at=self._clock(),
        )
        self.command_log.append(f"calibration start mode={mode}")

    def _pump_calibration(self, packet) -> None:
        session = self._calibration
        if session is None:
            return
        now = self._clock()
        ts = float(packet.ts) if packet is not None else now
        wx = None if packet is None else packet.raw_wx
        wy = None if packet is None else packet.raw_wy
        keys = session.update(now, ts, wx, wy)
        if session.active:
            self._arbiter.submit(KeyRequest(tuple(keys), SAFETY, 0.2))
            self._arbiter.tick()
            self._calibration_keys = tuple(keys)
        else:
            self._finish_calibration()

    def _finish_calibration(self) -> None:
        """标定结束：全松、恢复仲裁器暂停态；runtime 保持暂停等用户确认结果。"""
        self._calibration_keys = ()
        self._arbiter.submit(KeyRequest((), SAFETY, 0.0))
        self._arbiter.tick()
        if self._calibration_arbiter_was_paused:
            self._arbiter.emergency_stop()
        self._calibration_arbiter_was_paused = False
        self._key_test = None
        self._last_ts = None
        self._ready_at = None
        self.command_log.append("calibration finished")

    def _cancel_calibration(self) -> None:
        session = self._calibration
        if session is None or not session.active:
            return
        session.cancel("已取消标定")
        self._finish_calibration()

    def _load_teleport_config(self, path: Path) -> dict:
        """读取角色机动能力配置（character_profile.mobility > mobility_profile > teleport 回退）。

        未配置/kind=none/不支持的位移能力：静默降级为无位移能力，不阻塞基础走跳爬。
        """
        self.teleport_error = ""
        try:
            config_dir = Path(self._config_dir) if self._config_dir is not None else infer_config_dir(path)
            params = load_mobility_config(
                profile_path=path,
                character_profile_path=config_dir / "character_profile.json",
                mobility_profile_path=config_dir / "mobility_profile.json",
            )
        except Exception as exc:
            self.teleport_error = f"{type(exc).__name__}: {exc}"
            _LOG.warn("teleport", f"mobility 配置无效，已关闭位移能力：{self.teleport_error}")
            return disabled_mobility_params()
        if mobility_kind(params) != "teleport":
            return params
        key = str(params.get("key") or "").strip().lower()
        if key:
            try:
                canonical = next(iter(normalize_keys([key])))
            except ValueError as exc:
                self.teleport_error = str(exc)
                _LOG.warn("teleport", f"mobility.key 非法，已关闭位移能力：{exc}")
                params = dict(params)
                params["enabled"] = False
                params["key"] = ""
                return params
            params = dict(params)
            params["key"] = canonical
        return params

    def _mp_potion_threshold(self) -> float | None:
        """安全层 MP 喝药阈值（%）；无安全层/未配置时返回 None。"""
        safety = getattr(self, "_safety", None)
        if safety is None:
            return None
        try:
            thresholds = getattr(safety, "_thresholds", None)
            if not isinstance(thresholds, dict):
                return None
            value = thresholds.get("MP")
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    def _teleport_resume_margin(self, params: dict) -> tuple[float, bool]:
        """瞬移 MP 迟滞回差；若喝药阈值低于 min_mp+margin，收紧到喝药线并告警。

        否则 MP 跌破 min_mp 关闭瞬移后，喝药只在更低的 mp_potion_pct 触发，
        可能出现「喝蓝始终拉不回恢复阈值」的迟滞死区。返回 (生效余量, 是否收紧)。
        """
        min_mp = float(params.get("min_mp_pct", 0.0) or 0.0)
        margin = max(0.0, float(params.get("mp_resume_margin_pct", 4.0) or 0.0))
        potion = BotRuntime._mp_potion_threshold(self)
        if potion is None or potion <= 0.0:
            return margin, False
        safe_margin = max(0.0, float(potion) - min_mp)
        if margin <= safe_margin + 1e-9:
            return margin, False
        BotRuntime._warn_mp_hysteresis(self, min_mp, margin, float(potion), safe_margin)
        return safe_margin, True

    def _warn_mp_hysteresis(
        self, min_mp: float, margin: float, potion: float, safe_margin: float
    ) -> None:
        message = (
            f"MP 喝药阈值倒挂：min_mp_pct={min_mp:.1f}% + mp_resume_margin_pct={margin:.1f}% "
            f"> mp_potion_pct={potion:.1f}%，瞬移恢复余量已按安全默认收紧到 {safe_margin:.1f}%"
        )
        log_once = getattr(self, "_log_once", None)
        if callable(log_once):
            log_once(
                "teleport_mp_hysteresis",
                f"{min_mp:.1f}:{margin:.1f}:{potion:.1f}",
                WARN,
                "teleport",
                message,
                min_mp_pct=round(min_mp, 1),
                resume_margin_pct=round(margin, 1),
                mp_potion_pct=round(potion, 1),
                safe_margin_pct=round(safe_margin, 1),
            )
        else:
            _LOG.warn("teleport", message)

    def _update_teleport_availability(self, world: WorldState) -> None:
        """按总开关与状态栏 MP 每帧更新 planner/navigator 的瞬移可用开关。

        状态栏不可用/被遮挡时按配置降级（不因拿不到 MP 就永久禁用）；蓝量达标恢复启用。
        """
        params = self._teleport_params
        kind = mobility_kind(params)
        available = mobility_available(params) and not self.teleport_error
        blocked = bool(getattr(self, "_teleport_mp_blocked", False))
        if available:
            bar = getattr(world, "status_bar", None)
            usable_bar = (
                bar is not None
                and bool(getattr(bar, "available", False))
                and not bool(getattr(bar, "occluded", False))
            )
            mp = getattr(bar, "mp_pct", None) if usable_bar else None
            if mp is not None:
                min_mp = float(params.get("min_mp_pct", 0.0) or 0.0)
                mp_value = float(mp)
                self._last_mp_pct = mp_value
                resume_margin, _ = BotRuntime._teleport_resume_margin(self, params)
                resume_mp = min_mp + resume_margin
                if blocked:
                    if mp_value >= resume_mp - 1e-9:
                        blocked = False
                elif mp_value < min_mp - 1e-9:
                    blocked = True
            # 迟滞回差：低于 min_mp 关闭后，必须回升到 min_mp + margin 才恢复，
            # 消除 MP 在临界值附近抖动导致的 unavailable <-> ready 反复切换。
            if blocked:
                available = False
        else:
            blocked = False
        self._teleport_mp_blocked = blocked
        self._teleport_available = available
        setter = getattr(self._navigator, "set_teleport_available", None)
        if callable(setter):
            setter(available)
        if self._planner is not None:
            planner_setter = getattr(self._planner, "set_mobility_available", None)
            if callable(planner_setter):
                planner_setter(kind, available)
            else:
                legacy = getattr(self._planner, "set_teleport_available", None)
                if callable(legacy):
                    legacy(available)
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        combat_setter = getattr(combat, "set_teleport_available", None)
        if callable(combat_setter):
            combat_setter(available)

    def _reload_physics(self) -> None:
        """应用新 physics_profile：全量重建运动/物理组件，保持暂停并等待用户恢复。"""
        if self._buff_active:
            self._cancel_buff(self._clock(), "reload_physics")
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        session = self._calibration
        if session is not None and session.active:
            session.cancel("应用新物理参数，已中止标定")
            self._finish_calibration()
        if self._mode == "single" and self._base_physics_path is not None:
            # 标定页只写 mode_profiles/single.json；热重载前重新合并出生效 profile。
            from mode_profile import materialize_effective_profile

            self._profile_path = materialize_effective_profile(
                self._mode,
                base_path=self._base_physics_path,
                config_dir=self._config_dir,
            )
        if not self._paused:
            self.pause("physics_reload")
        waypoints = list(getattr(self, "_map_waypoints", ()) or self._patrol.waypoints)
        self._teleport_params = self._load_teleport_config(self._profile_path)
        actions = CharacterActions(profile_path=self._profile_path, valid_keys=CANONICAL_KEYS)
        navigator = Navigator(
            actions=actions,
            profile_path=self._profile_path,
            submit=self._arbiter.submit,
            teleport=self._teleport_params,
            valid_keys=CANONICAL_KEYS,
        )
        navigator.set_teleport_available(self._teleport_available)
        patrol = Patrol(profile_path=self._profile_path)
        patrol.set_surface_lookup(self._patrol_surface_y)
        patrol.set_waypoints(waypoints)
        patrol.reset()
        self._navigator = navigator
        self._patrol = patrol
        self._map_waypoints = list(waypoints)
        self._planner = None
        # 新 Navigator 必须重新注入平台边界与瞬移配置，否则 WALK 瞬移加速/越界过滤失效。
        self._install_combat_bounds()
        self._last_patrol_index = -1
        self._route_failures = 0
        self._last_ts = None
        self._ready_at = None
        reload = getattr(self._engine, "reload_physics", None)
        if callable(reload):
            reload(self._profile_path)
        if self._brain is not None:
            self._brain.reset()
        self.command_log.append("reload_physics")

    def _reload_teleport(self) -> None:
        """仅热重载法师瞬移开关/按键/职业门禁：不暂停，不重建感知与状态估计。

        当「职业有瞬移技能 + 已启用 + 已设按键」的构图门禁发生变化时，
        TELEPORT 拓扑边的生成结果也会变化，因此必须丢弃旧 planner 并让当前路线重规划；
        仅改按键名称/冷却参数等不改变构图时，仍保留当前路线与冷却。
        """
        previous_graph = teleport_compiled_capable(self._teleport_params)
        if self._mode == "single" and self._base_physics_path is not None:
            from mode_profile import materialize_effective_profile

            self._profile_path = materialize_effective_profile(
                self._mode,
                base_path=self._base_physics_path,
                config_dir=self._config_dir,
            )
        self._teleport_params = self._load_teleport_config(self._profile_path)
        graph_changed = teleport_compiled_capable(self._teleport_params) != previous_graph
        nav_config_setter = getattr(self._navigator, "set_teleport_config", None)
        if callable(nav_config_setter):
            try:
                nav_config_setter(self._teleport_params)
            except ValueError as exc:
                self.teleport_error = str(exc)
        kind = mobility_kind(self._teleport_params)
        base_available = mobility_available(self._teleport_params) and not self.teleport_error
        # 热重载后按最近一次可用 MP 同步/复位迟滞状态：
        # 低蓝仍锁定时不能因重载瞬间绕过；配置改到恢复阈值以下/以上立即生效；
        # 位移能力关闭或职业不支持时清掉旧的 MP 阻塞标记，避免再次启用时被残留状态卡住。
        prev_blocked = bool(getattr(self, "_teleport_mp_blocked", False))
        blocked = False
        last_mp = getattr(self, "_last_mp_pct", None)
        if base_available and last_mp is not None:
            min_mp = float(self._teleport_params.get("min_mp_pct", 0.0) or 0.0)
            resume_margin, _ = BotRuntime._teleport_resume_margin(self, self._teleport_params)
            resume_mp = min_mp + resume_margin
            if prev_blocked:
                blocked = float(last_mp) < resume_mp - 1e-9
            else:
                blocked = float(last_mp) < min_mp - 1e-9
        self._teleport_mp_blocked = blocked
        available = base_available and not blocked
        self._teleport_available = available
        nav_setter = getattr(self._navigator, "set_teleport_available", None)
        if callable(nav_setter):
            nav_setter(available)
        self._apply_teleport_to_combat()
        if graph_changed:
            # 构图门禁改变：旧 planner 的边集与当前配置不一致，置空后下次规划重建；
            # 当前路线同步丢弃（保留瞬移冷却），下一帧按新拓扑重新选路。
            self._planner = None
            set_plan = getattr(self._navigator, "set_plan", None)
            if callable(set_plan):
                set_plan(None)
            release = getattr(self._navigator, "release_keys", None)
            if callable(release):
                release()
            self._last_patrol_index = -1
            self._route_failures = 0
            log_once = getattr(self, "_log_once", None)
            if callable(log_once):
                log_once(
                    "teleport_graph_gate",
                    f"{previous_graph}->{teleport_compiled_capable(self._teleport_params)}",
                    INFO,
                    "teleport",
                    "瞬移拓扑门禁变化，丢弃旧规划器与路线",
                    previous=previous_graph,
                    current=teleport_compiled_capable(self._teleport_params),
                    job_supported=bool(self._teleport_params.get("job_supports_teleport", False)),
                )
        elif self._planner is not None:
            planner_setter = getattr(self._planner, "set_mobility_available", None)
            if callable(planner_setter):
                planner_setter(kind, available)
            else:
                legacy = getattr(self._planner, "set_teleport_available", None)
                if callable(legacy):
                    legacy(available)
        fields = {
            "enabled": bool(self._teleport_params.get("enabled")),
            "key": self._teleport_params.get("key"),
            "available": available,
            "job_supported": bool(self._teleport_params.get("job_supports_teleport", False)),
            "error": self.teleport_error or "-",
        }
        log_once = getattr(self, "_log_once", None)
        if callable(log_once):
            log_once(
                "teleport_reload",
                f"{available}:{self._teleport_params.get('key')}:{self.teleport_error}",
                INFO,
                "teleport",
                "热重载瞬移配置",
                **fields,
            )
        else:  # 单测/桩对象没有 _log_once 时直接写总线
            _LOG.log_event(INFO, "teleport", "热重载瞬移配置", **fields)
        self.command_log.append("reload_teleport")

    def _reload_cv(self) -> None:
        """标定已保存：热加载 CV 人物模板（只换感知模板，不动运动/战斗状态）。"""
        reload = getattr(self._engine, "reload_cv", None)
        if callable(reload):
            reload()
        self.command_log.append("reload_cv")

    # ---- 主循环 ---------------------------------------------------------

    def _handle_focus_lost(self) -> None:
        """单机模式游戏窗口失去焦点：立即全松键并暂停，绝不把按键打进别的窗口。"""
        if self._paused and self.last_pause_reason == "window_focus_lost":
            return
        if self._arbiter.lease_active:
            # 外部接管中也必须立刻释放已按下的键并结束租约。
            self._arbiter.emergency_stop()
            self._arbiter.resume()
        self._soft_stop("window_focus_lost", error="window_focus_lost")
        alarm = "watchdog:window_focus_lost"
        self.alarms.append(alarm)
        self.alarms = self.alarms[-20:]
        self.last_alarm = alarm
        _LOG.warn("runtime", "单机游戏窗口失去焦点：已全松键并暂停；聚焦游戏窗口后手动点“恢复运行”")

    def tick(self, packet, frame) -> None:
        """每帧调用（视觉线程内）。任何异常都记录并停手，绝不带病发键。"""
        if not self._running:
            return
        try:
            # 指令必须先于暂停判断：暂停后 UI 仍要能把 resume 递进来。
            self._consume_commands()
            # 单机焦点守卫：
            # - OVERRIDE 租约生效（人工接管/外部接管）时主动把焦点切回游戏窗口
            #   （单机人工接管=冻结 bot 后在游戏窗口直接操作）；
            # - 运行态失焦（用户点了 HUD 等）则立即软停手全松键，不抢焦点打断用户操作；
            # - 双机 CH9329 无窗口焦点概念，整段跳过。
            if self._mode == "single":
                manual_preview = (
                    self._arbiter.lease_active
                    and getattr(self._arbiter, "override_owner", "") == "manual"
                )
                if manual_preview:
                    # 单机预览页人工接管：ManualController 接管时已切回前台 SendInput 并
                    # 聚焦游戏窗口（set_background_input(False) + ensure_focus），
                    # 这里不重复抢焦点，也不按失焦规则软停手（否则会打断人机接管）。
                    pass
                elif self._arbiter.lease_active:
                    if not self._input.focus_ok():
                        try:
                            self._input.ensure_focus()
                        except Exception:
                            pass
                elif not self._paused and not self._input.focus_ok():
                    self._handle_focus_lost()
                    return
            # 标定/测键都要先于暂停判断：暂停中仍允许人工采样与硬件自检。
            if self._calibration is not None and self._calibration.active:
                self._pump_calibration(packet)
            self._pump_key_test()
            self._current_frame = frame
            world_for_clear = None
            try:
                snap_for_clear = self._engine.latest_snapshot()
                if snap_for_clear is not None:
                    world_for_clear = getattr(snap_for_clear, "world", None)
            except Exception:
                world_for_clear = None
            if world_for_clear is None and packet is not None:
                world_for_clear = getattr(packet, "world", None)
            self._pump_active_clear(
                self._clock(), world=world_for_clear, frame=frame
            )
            if self._paused:
                # 待命/自动软停手下仲裁器未暂停，外部/人工 OVERRIDE 租约仍要出键盘；
                # 急停时 arbiter.paused=True，tick 只会下发空键位，不会误发。
                if self._arbiter.lease_active:
                    self._soft_lease_active = True
                    self._arbiter.tick()
                elif self._soft_lease_active:
                    # 自动软停手期间外部接管结束了：恢复 bot，继续巡逻/打怪。
                    self._soft_lease_active = False
                    if self.last_pause_reason in ("patrol_exhausted", "state_not_ready"):
                        _LOG.info(
                            "runtime",
                            f"外部接管结束，自动恢复（来自 {self.last_pause_reason}）",
                        )
                        self.resume()
                elif self._maybe_auto_resume_state_not_ready():
                    # 仅 state_not_ready 且无外部租约/非急停时，切回有效 ready 地图自动恢复。
                    pass
                return
            if self._heartbeat is not None:
                self._heartbeat.touch()
            self._tick(packet)
            self._collect_alarms()
        except FocusLostError:
            self._handle_focus_lost()
        except Exception as exc:  # 主循环任何异常（含发包/指令/测键）都必须停手
            detail = f"{type(exc).__name__}: {exc}"
            self.last_error = detail
            self.last_exception = detail
            self.last_traceback = traceback.format_exc()
            self.alarms.append(f"exception:{detail}")
            self.alarms = self.alarms[-20:]
            self.last_alarm = f"exception:{detail}"
            # 控制台必须看得到真实异常，否则界面只剩“主循环异常”。
            print(f"[error] runtime tick: {detail}")
            print(self.last_traceback)
            try:
                self.emergency_stop("exception")
            except Exception as stop_exc:  # 急停本身出错也不能让异常逃出感知线程
                print(f"[error] emergency_stop failed: {type(stop_exc).__name__}: {stop_exc}")

    @staticmethod
    def _route_step_preempt_token(step) -> tuple | None:
        if step is None:
            return None
        action = str(getattr(step, "action", "") or "")
        if action not in _KEY_PREEMPT_ROUTE_ACTIONS:
            return None

        def _num(name):
            try:
                return round(float(getattr(step, name, None)), 1)
            except (TypeError, ValueError):
                return None

        return (
            action,
            getattr(step, "src_plat_id", None),
            getattr(step, "dst_plat_id", None),
            _num("src_x"),
            _num("dst_x"),
            getattr(step, "rope_id", None),
        )

    def _route_preempt_max_sec(self) -> float:
        patrol = self._patrol
        value = getattr(patrol, "route_preempt_max_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("route_preempt_max_sec", 2.5)))
        except (TypeError, ValueError):
            return 0.0

    def _route_preempt_guard_sec(self) -> float:
        patrol = self._patrol
        value = getattr(patrol, "route_preempt_guard_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("route_preempt_guard_sec", 1.5)))
        except (TypeError, ValueError):
            return 0.0

    def _combat_preempt_locked(
        self,
        step,
        nav_reason: str,
        nav_state: str,
        now: float,
    ) -> bool:
        """当前寻路瞬态是否禁止 Combat 抢权（起跑/对齐防抖）。"""
        if _rope_runup_preempt_blocked(step, nav_reason):
            return True
        if BotRuntime._grab_runup_preempt_suppressed(self, step, nav_reason):
            return True
        action = str(getattr(step, "action", "") or "")
        if str(nav_state or "") == "ALIGN":
            if action == "DOWN_JUMP":
                try:
                    return float(now) < float(
                        getattr(self, "_down_align_guard_until", 0.0)
                    )
                except (TypeError, ValueError):
                    return False
            if action == "TELEPORT":
                try:
                    return float(now) < float(
                        getattr(self, "_teleport_align_guard_until", 0.0)
                    )
                except (TypeError, ValueError):
                    return False
        return False

    def _teleport_edge_ban_sec(self) -> float:
        patrol = self._patrol
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("teleport_fail_edge_ban_sec", 3.0)))
        except (TypeError, ValueError):
            return 3.0

    def _down_jump_edge_ban_sec(self) -> float:
        patrol = self._patrol
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("down_jump_fail_edge_ban_sec", 3.0)))
        except (TypeError, ValueError):
            return 3.0

    def _sync_teleport_edge_bans(self, now: float) -> None:
        """把仍生效的临时禁用瞬移边/DOWN_JUMP 边/全局瞬移熔断同步给当前规划器（过期自动解除）。"""
        blocked = float(now) < float(self._teleport_global_ban_until)
        active_tp = {
            key
            for key, until in self._teleport_edge_ban_until.items()
            if float(until) > float(now)
        }
        active_dj = {
            key
            for key, until in self._down_jump_edge_ban_until.items()
            if float(until) > float(now)
        }
        active = frozenset(active_tp | active_dj)
        if (
            not active
            and not blocked
            and not self._teleport_banned_keys
            and not self._teleport_global_blocked
        ):
            return
        if len(active_tp) != len(self._teleport_edge_ban_until):
            self._teleport_edge_ban_until = {
                key: until
                for key, until in self._teleport_edge_ban_until.items()
                if key in active_tp
            }
        if len(active_dj) != len(self._down_jump_edge_ban_until):
            self._down_jump_edge_ban_until = {
                key: until
                for key, until in self._down_jump_edge_ban_until.items()
                if key in active_dj
            }
        changed = active != self._teleport_banned_keys or blocked != self._teleport_global_blocked
        self._teleport_banned_keys = active
        self._teleport_global_blocked = blocked
        if not changed:
            return
        planner = self._planner
        if planner is None or getattr(planner, "map_id", None) != self._engine_map_id:
            return
        setter = getattr(planner, "set_runtime_disabled_edges", None)
        if callable(setter):
            try:
                setter(active)
            except Exception:
                pass
        blocked_setter = getattr(planner, "set_runtime_teleport_blocked", None)
        if callable(blocked_setter):
            try:
                blocked_setter(blocked)
            except Exception:
                pass

    def _record_teleport_failure(self, step, world: WorldState, now: float) -> None:
        """同一 TELEPORT 边连续 teleport_failed 达阈值 → 临时禁边；短时连续失败则全局熔断。"""
        if step is None or str(getattr(step, "action", "") or "") != "TELEPORT":
            return
        try:
            key = edge_key(step)
        except (TypeError, ValueError):
            return
        ban_sec = self._teleport_edge_ban_sec()
        if ban_sec > 0.0:
            recent = [
                t for t in self._teleport_recent_fail_times if float(now) - t <= 5.0
            ]
            recent.append(float(now))
            self._teleport_recent_fail_times = recent
            if len(recent) >= 2:
                # 任意 TELEPORT 边短时连续失败也熔断：避免不同边接力连炸拖满航点重试预算。
                self._teleport_global_ban_until = max(
                    self._teleport_global_ban_until, float(now) + ban_sec
                )
        wx = float(world.wx)
        prev = self._teleport_fail_streak.get(key)
        if prev is None or abs(wx - float(prev.get("wx", wx))) > 24.0:
            count = 1
        else:
            count = int(prev.get("count", 0)) + 1
        self._teleport_fail_streak[key] = {"count": count, "wx": wx}
        if count < 2 or ban_sec <= 0.0:
            return
        self._teleport_edge_ban_until[key] = max(
            float(self._teleport_edge_ban_until.get(key, 0.0)),
            float(now) + ban_sec,
        )
        self._log_once(
            "teleport_edge_ban",
            f"{key[0]}:{key[1]}->{key[2]}",
            WARN,
            "nav",
            "同一瞬移边连续失败，临时禁用并回退普通边",
            action=key[0],
            src_plat=key[1],
            dst_plat=key[2],
            failures=count,
            cooldown_sec=round(ban_sec, 2),
        )

    def _record_down_jump_failure(self, step, world: WorldState, now: float, reason: str) -> None:
        """DOWN_JUMP 对齐超时/失败收口：连续两次同边失败则临时禁边并开启对齐禁抢窗。

        典型场景：Combat 在 ``down_align_walk`` 阶段反复抢占 → 累计抢占总时长到达上限
        后 Navigator 仍报 ``step_timeout`` / ``down_jump_stalled``。只靠 planner 的失败
        加权仍可能再次选回同一条边；这里按边短时禁用以外的重规划，并给下一次尝试留
        出禁抢防抖窗，避免「重规划 → 立刻又被抢占 → 再超时」的原地循环。
        """
        if step is None or str(getattr(step, "action", "") or "") != "DOWN_JUMP":
            return
        try:
            key = edge_key(step)
        except (TypeError, ValueError):
            return
        wx = float(world.wx)
        prev = self._down_jump_fail_streak.get(key)
        if prev is None or abs(wx - float(prev.get("wx", wx))) > 32.0:
            count = 1
        else:
            count = int(prev.get("count", 0)) + 1
        self._down_jump_fail_streak[key] = {"count": count, "wx": wx}
        ban_sec = self._down_jump_edge_ban_sec()
        guard_sec = self._route_preempt_guard_sec()
        if guard_sec > 0.0:
            self._down_align_guard_until = max(
                self._down_align_guard_until, float(now) + guard_sec
            )
        if count < 2 or ban_sec <= 0.0:
            return
        self._down_jump_edge_ban_until[key] = max(
            float(self._down_jump_edge_ban_until.get(key, 0.0)),
            float(now) + ban_sec,
        )
        self._log_once(
            "down_jump_edge_ban",
            f"{key[1]}->{key[2]}",
            WARN,
            "nav",
            "同一下跳边连续对齐超时/失败，临时禁用并收口重规划",
            action=key[0],
            src_plat=key[1],
            dst_plat=key[2],
            failures=count,
            reason=reason,
            cooldown_sec=round(ban_sec, 2),
        )

    def _clear_teleport_fail_guards(self, *, clear_planner: bool = True) -> None:
        self._teleport_fail_streak.clear()
        self._teleport_edge_ban_until.clear()
        self._down_jump_fail_streak.clear()
        self._down_jump_edge_ban_until.clear()
        self._teleport_recent_fail_times.clear()
        self._teleport_global_ban_until = 0.0
        need_clear = bool(self._teleport_banned_keys) or bool(self._teleport_global_blocked)
        self._teleport_banned_keys = frozenset()
        self._teleport_global_blocked = False
        if need_clear and clear_planner:
            planner = self._planner
            setter = getattr(planner, "set_runtime_disabled_edges", None)
            if callable(setter):
                try:
                    setter(())
                except Exception:
                    pass
            blocked_setter = getattr(planner, "set_runtime_teleport_blocked", None)
            if callable(blocked_setter):
                try:
                    blocked_setter(False)
                except Exception:
                    pass

    def _step_preempt_starved(
        self,
        world: WorldState | None,
        *,
        step=None,
        nav_state: str | None = None,
    ) -> bool:
        """当前关键寻路步骤被 Combat 累计抢占超时，应临时禁止 monster_priority。"""
        navigator = self._navigator
        if step is None:
            step_fn = getattr(navigator, "current_step", None)
            if callable(step_fn):
                try:
                    step = step_fn()
                except Exception:
                    step = None
        token = self._route_step_preempt_token(step)
        if token is None or token != self._step_preempt_key:
            return False
        limit = self._route_preempt_max_sec()
        if limit <= 0.0 or self._step_preempt_total < limit - 1e-9:
            return False
        state = (
            str(getattr(navigator, "state", "") or "")
            if nav_state is None
            else str(nav_state)
        )
        if state not in ("ALIGN", "EXEC"):
            return False
        if world is None or world.plat_id is None or world.rope_id is not None:
            return False
        launch_fn = getattr(navigator, "launch_in_progress", None)
        if callable(launch_fn):
            try:
                if launch_fn():
                    return False
            except Exception:
                return False
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        try:
            max_vy = float(getattr(combat, "stand_max_vy_px", 40.0))
        except (TypeError, ValueError):
            max_vy = 40.0
        try:
            return abs(float(world.vy)) <= max_vy
        except (TypeError, ValueError):
            return False

    def _knockback_replan_grace_sec(self) -> float:
        navigator = self._navigator
        value = getattr(navigator, "replan_knockback_grace_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(navigator, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("replan_knockback_grace_sec", 0.5)))
        except (TypeError, ValueError):
            return 0.0

    def _knockback_replan_air_max_sec(self) -> float:
        """失败重规划后未落地期间延长豁免的最大兜底时长（从 replan 起算）。"""
        navigator = self._navigator
        value = getattr(navigator, "replan_knockback_air_max_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(navigator, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("replan_knockback_air_max_sec", 2.0)))
        except (TypeError, ValueError):
            return 0.0

    def _reanchor_hotspot_lock_sec(self) -> float:
        patrol = self._patrol
        value = getattr(patrol, "reanchor_hotspot_lock_sec", None)
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                pass
        params = getattr(patrol, "_params", {}) or {}
        try:
            return max(0.0, float(params.get("reanchor_hotspot_lock_sec", 1.0)))
        except (TypeError, ValueError):
            return 0.0

    def _reanchor_hotspot_lock_active(self, world: WorldState, now: float) -> bool:
        if float(now) >= float(self._reanchor_lock_until):
            return False
        patrol_index = getattr(self._patrol, "index", None)
        if (
            self._reanchor_lock_index is not None
            and patrol_index is not None
            and int(patrol_index) != int(self._reanchor_lock_index)
        ):
            return False
        if (
            self._reanchor_lock_plat is not None
            and world.plat_id is not None
            and int(world.plat_id) != int(self._reanchor_lock_plat)
        ):
            return False
        return True

    def _monster_first_preempt_allowed(self, world: WorldState | None, now: float) -> bool:
        """打怪优先于寻路：站稳且范围内有立即可出招目标时允许抢占地面路线步骤。"""
        if self._step_preempt_starved(world):
            return False
        if world is None or world.plat_id is None or world.rope_id is not None:
            return False
        navigator = self._navigator
        launch_fn = getattr(navigator, "launch_in_progress", None)
        try:
            if callable(launch_fn) and launch_fn():
                return False
        except Exception:
            return False
        result_fn = getattr(navigator, "result", None)
        nav_reason = ""
        if callable(result_fn):
            try:
                nav_reason = str(getattr(result_fn(), "reason", "") or "")
            except Exception:
                nav_reason = ""
        if nav_reason in _AIRBORNE_ACTION_REASONS:
            return False
        step_fn = getattr(navigator, "current_step", None)
        step = None
        if callable(step_fn):
            try:
                step = step_fn()
            except Exception:
                step = None
        if step is not None and _rope_runup_preempt_blocked(step, nav_reason):
            return False
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        try:
            stand_max_vy = float(getattr(combat, "stand_max_vy_px", 40.0))
        except (TypeError, ValueError):
            stand_max_vy = 40.0
        try:
            if abs(float(world.vy)) > stand_max_vy:
                return False
        except (TypeError, ValueError):
            return False
        ready_fn = getattr(combat, "has_ready_attack", None)
        if not callable(ready_fn):
            return False
        try:
            return bool(ready_fn(world, now))
        except Exception:
            return False

    def _grab_runup_preempt_suppressed(self, step, nav_reason: str) -> bool:
        """ROPE_GRAB 助跑阶段：已抢占超时或重试过则整段 grab_runup 禁止抢占。"""
        if str(getattr(step, "action", "") or "") != "ROPE_GRAB":
            return False
        if str(nav_reason or "") != "grab_runup":
            return False
        token = BotRuntime._route_step_preempt_token(step)
        locked = getattr(self, "_grab_runup_preempt_lock_token", None)
        if token is not None and locked == token:
            return True
        try:
            route_retries = max(0, int(getattr(self, "_route_failures", 0) or 0))
        except (TypeError, ValueError):
            route_retries = 0
        ctx = getattr(getattr(self, "_navigator", None), "_ctx", None)
        try:
            runup_retries = max(0, int(getattr(ctx, "runup_retries", 0) or 0))
        except (TypeError, ValueError):
            runup_retries = 0
        return route_retries >= 1 or runup_retries >= 1

    def _combat_may_preempt_runup(self, step, world: WorldState) -> bool:
        """起跳/抓绳/下跳/攀爬步骤是否允许 Combat 抢权。

        - 仅长距离地面行走（``align_walk`` / ``down_align_walk``，以及 EXEC 的
          ``grab_runup`` 远距赶路，距起跳点超过 ``align_preempt_gap_px``）、角色站稳时
          放行，避免移动途中被零散目标反复拽停；也避免横穿平台抓绳全程无视怪；
        - ``down_hold`` / ``align_tap`` / ``align_coast`` /
          ``align_brake`` / ``down_align_brake`` / ``runup_align`` 等起跳窗附近微调
          （或已发键瞬态/CRESTING）一律禁止抢权，防止起跳键被战斗取消；
        - 惯性 JUMP 助跑仍保留只保护 ``src_x`` 前 ``runup_guard_px`` 的语义。
        """
        if step is None:
            return True
        navigator = self._navigator
        nav_state = str(getattr(navigator, "state", "") or "")
        launch_fn = getattr(navigator, "launch_in_progress", None)
        launching = bool(callable(launch_fn) and launch_fn())
        result_fn = getattr(navigator, "result", None)
        nav_reason = ""
        if callable(result_fn):
            try:
                nav_reason = str(getattr(result_fn(), "reason", "") or "")
            except Exception:
                nav_reason = ""
        if launching or nav_state == CRESTING:
            return False
        action = str(getattr(step, "action", "") or "")
        if _rope_runup_preempt_blocked(step, nav_reason):
            return False
        if BotRuntime._grab_runup_preempt_suppressed(self, step, nav_reason):
            return False
        grounded = world.plat_id is not None and world.rope_id is None
        if grounded:
            brain = getattr(self, "_brain", None)
            combat = getattr(brain, "combat", None) if brain is not None else None
            try:
                max_vy = float(getattr(combat, "stand_max_vy_px", 40.0))
            except (TypeError, ValueError):
                max_vy = 40.0
            try:
                grounded = abs(float(world.vy)) <= max_vy
            except (TypeError, ValueError):
                grounded = False
        params = getattr(navigator, "_params", {}) or {}
        align_gap = float(params.get("align_preempt_gap_px", 0.0) or 0.0)

        def _far_from_takeoff() -> bool:
            if align_gap <= 0.0 or getattr(step, "src_x", None) is None:
                return False
            try:
                eff = float(getattr(world, "eff_x", world.wx))
                return abs(eff - float(step.src_x)) > align_gap
            except (TypeError, ValueError):
                return False

        if action in ("ROPE_GRAB", "ROPE_CHAIN", "CLIMB", "CLIMB_DOWN", "DOWN_JUMP"):
            # 只允许长距离足地行走对齐时抢权；grab_runup 是「从远处走向抓绳起跳窗」
            # 的长距离赶路段，同样按距起跳点门限放行远处（否者横穿平台全程被锁死、
            # 一路怪都不打），贴近起跳点/起跳发射窗仍禁止；down_hold/down_align_brake/
            # align_tap/align_coast/runup_align 等助跑或贴窗微调阶段全部禁止。
            if not grounded:
                return False
            if (
                action == "ROPE_GRAB"
                and nav_state == "EXEC"
                and nav_reason == "grab_runup"
            ):
                return _far_from_takeoff()
            if nav_state != "ALIGN":
                return False
            if nav_reason not in ("align_walk", "down_align_walk"):
                return False
            return _far_from_takeoff()
        if action == "JUMP" and nav_state == "ALIGN":
            if not grounded or nav_reason != "align_walk":
                return False
            return _far_from_takeoff()
        if action == "TELEPORT":
            # TELEPORT 步骤的 ALIGN 长距离走位/EXEC 瞬移序列属于关键路径：
            # 只允许在远离起跳点的普通 align_walk 时被 Combat 抢权；horizontal
            # walk_accel 正在发键、刚结束保护窗或已贴近 src_x/即将进 EXEC 时一律禁止，
            # 消除 ALIGN 乒乓与 preempt_starved。
            if not grounded or nav_state != "ALIGN" or nav_reason != "align_walk":
                return False
            active_fn = getattr(navigator, "walk_teleport_active", None)
            if callable(active_fn):
                try:
                    if active_fn():
                        return False
                except Exception:
                    return False
            guard_fn = getattr(navigator, "teleport_guard_remaining", None)
            if callable(guard_fn):
                try:
                    if float(guard_fn()) > 0.0:
                        return False
                except Exception:
                    return False
            return _far_from_takeoff()
        # 已发出起跳/抓绳/攀爬动作（ctx.jumped / ctx.grabbed）后，即使感知还没反映
        # 离台/挂绳，也绝不允许 Combat 插队覆盖按键（比枚举 reason 字符串更彻底）。
        if (
            (
                action in ("JUMP", "CLIMB", "CLIMB_DOWN", "ROPE_GRAB", "DOWN_JUMP")
                or action in _MOBILITY_ACTIONS
            )
            and nav_state == EXEC
            and launching
        ):
            return False
        if action != "JUMP" or step.is_static:
            return True
        if step.takeoff_range is None:
            return True
        if step.dst_x > step.src_x:
            direction = 1
        elif step.dst_x < step.src_x:
            direction = -1
        else:
            return True
        # 旧的保护距离取 runup_px=60 且贴窗口边缘计算：惯性助跑通常正好从
        # 「窗口边缘 - 60」开始，等于整段助跑全被锁死，途中遇怪也无法抢权。
        # 现在只保护「预判起跳点 src_x」前 runup_guard_px 的最后一小段，
        # 其余地面助跑阶段全部放行 Combat 先手清怪。
        guard = float(params.get("runup_guard_px", 8.0))
        eff = float(world.eff_x)
        target = float(step.src_x)
        if direction > 0:
            return eff < target - guard
        return eff > target + guard

    def _predict_world_for_nav(self, snapshot, world: WorldState, now: float) -> WorldState:
        """把快照世界状态外推到当前控制时刻（补偿 snapshot.ts 到 now 的滞后）。

        实测移动中真实坐标比 ``eff_x`` 还超前 ``vx × snapshot_age``（约 4~10px），
        窄台起跳窗/绳轴对齐若不补偿，会在起跳指令发出时人已滑出平台沿（P17→P16 反复掉层）。
        """
        ts = getattr(snapshot, "ts", None)
        if ts is None:
            return world
        # 上限取按键 TTL（state 完全过期的边界），不能用单帧 _MAX_DT：
        # 感知快照间隔实测可达 60~75ms，截到 50ms 会把外推量砍掉 3~4px，
        # 起跳窗刚好从「进窗起跳」变成「到沿才按，客户端来不及响应」（P17→P16 事故）。
        max_age = float(getattr(self._navigator, "_params", {}).get("key_ttl_sec", 0.0))
        try:
            age = max(0.0, min(float(now) - float(ts), max_age))
        except (TypeError, ValueError):
            return world
        dx = float(world.vx) * age
        dy = float(world.vy) * age
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            return world
        return replace(
            world,
            wx=float(world.wx) + dx,
            wy=float(world.wy) + dy,
            eff_x=float(world.eff_x) + dx,
        )

    def _collect_alarms(self) -> None:
        if self._safety is None:
            return
        for alarm in self._safety.pop_alarms():
            self.alarms.append(alarm)
            self.last_alarm = alarm
            print(f"[warn] watchdog: {alarm}")
        self.alarms = self.alarms[-20:]

    def _on_map_changed(
        self, map_id: int | None, now: float, *, stop_on_switch: bool = True
    ) -> None:
        """切图清理：即使新地图快照尚未 ready，也必须立即清空旧图计划与瞬态。"""
        old_map = self._engine_map_id
        if self._buff_active:
            self._cancel_buff(now, "map_change")
        self._knockback_hold = False
        self._knockback_exempt_until = 0.0
        self._knockback_exempt_cap_until = 0.0
        self._reanchor_lock_until = 0.0
        self._reanchor_lock_plat = None
        self._reanchor_lock_index = None
        self._reanchor_lock_pending = False
        self._finished_waypoint_index = -1
        self._finished_waypoint_until = 0.0
        self._finished_waypoint_at = 0.0
        self._finished_waypoint_x = None
        self._finished_waypoint_plat = None
        self._last_obs_wx = None
        self._last_obs_wy = None
        self._step_preempt_key = None
        self._step_preempt_elapsed = 0.0
        self._step_preempt_total = 0.0
        self._grab_runup_preempt_lock_token = None
        self._down_align_guard_until = 0.0
        self._teleport_align_guard_until = 0.0
        self._teleport_align_guard_key = None
        self._clear_teleport_fail_guards(clear_planner=False)
        self._knockback_prev_nav_state = ""
        self._knockback_prev_step_action = ""
        self._combat_handover_walk_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        self._finish_active_clear("map_change", now, release=False)
        self._reset_anchor_tracking()
        self._reset_occlusion_unstuck(now=now, reason="map_change", log=False)
        self._reset_guard_runtime_state(clear_plan=False)
        self._guard_rope_warned_map = None
        self._sync_map(map_id)
        if (
            stop_on_switch
            and old_map is not None
            and map_id is not None
            and int(map_id) != int(old_map)
            and getattr(self, "_map_waypoints", None)
        ):
            # 运行中换图（回城/被传送/进错图）即停手：回城后在新图继续巡逻只会空跑
            # （实机 18:29 回城后在 211040200 空转 5 分半无收益），等人工确认后点“恢复运行”。
            self._soft_stop("map_changed")
            _LOG.log_event(
                INFO,
                "runtime",
                "地图切换后停手（换图即停，等待人工恢复运行；允许外部接管）",
                old_map=int(old_map),
                new_map=int(map_id),
            )

    def _occlusion_unstuck_config(self) -> dict:
        params = getattr(self, "_watchdog_params", None)
        if not isinstance(params, dict) or not bool(params.get("enabled")):
            return occlusion_unstuck_params({"enabled": False})
        raw = params.get("occlusion_unstuck")
        cfg = occlusion_unstuck_params(raw if isinstance(raw, dict) else None)
        if not bool(cfg.get("enabled")):
            return cfg
        return cfg

    def _reset_occlusion_unstuck(
        self,
        *,
        now: float,
        reason: str,
        log: bool = False,
        anchor_source: str = "none",
        anchor_lost_sec: float = 0.0,
        cv_miss_reason: str = "",
    ) -> None:
        had_state = bool(
            getattr(self, "_occlusion_unstuck_action", "idle") != "idle"
            or int(getattr(self, "_occlusion_unstuck_count", 0) or 0) > 0
        )
        self._occlusion_unstuck_since = None
        self._occlusion_unstuck_until = 0.0
        self._occlusion_unstuck_ready_at = 0.0
        self._occlusion_unstuck_count = 0
        self._occlusion_unstuck_action = "idle"
        self._occlusion_unstuck_keys = ()
        samples = getattr(self, "_occlusion_pos_samples", None)
        if isinstance(samples, list):
            samples.clear()
        if log and had_state:
            _LOG.log_event(
                INFO,
                "watchdog",
                "视觉锚点恢复，清空遮挡脱困状态",
                reason=str(reason),
                anchor_source=str(anchor_source or "none"),
                anchor_lost_sec=round(float(anchor_lost_sec or 0.0), 2),
                cv_miss_reason=str(cv_miss_reason or "-"),
                occlusion_unstuck_action="idle",
                occlusion_unstuck_count=0,
            )

    def _log_anchor_diag(
        self,
        world,
        now: float,
        *,
        action: str | None = None,
        force: bool = False,
    ) -> None:
        source = str(getattr(world, "anchor_source", "none") or "none")
        try:
            lost_sec = max(0.0, float(getattr(world, "anchor_lost_sec", 0.0) or 0.0))
        except (TypeError, ValueError):
            lost_sec = 0.0
        miss_reason = str(getattr(world, "cv_miss_reason", "") or "-")
        current_action = str(
            action
            if action is not None
            else getattr(self, "_occlusion_unstuck_action", "idle")
        )
        count = int(getattr(self, "_occlusion_unstuck_count", 0) or 0)
        diag = {
            "anchor_source": source,
            "anchor_lost_sec": round(lost_sec, 2),
            "cv_miss_reason": miss_reason,
            "occlusion_unstuck_action": current_action,
            "occlusion_unstuck_count": count,
        }
        self._last_anchor_diag = diag
        last_at = float(getattr(self, "_anchor_diag_log_at", float("-inf")))
        changed = (
            source != getattr(self, "_anchor_diag_last_source", "")
            or current_action != getattr(self, "_anchor_diag_last_action", "")
        )
        abnormal = bool(
            source not in ("cv", "yolo")
            or lost_sec > 0.0
            or current_action != "idle"
        )
        if not force and not changed and (not abnormal or now - last_at < 1.0 - 1e-9):
            return
        if force and now - last_at < 0.2 - 1e-9:
            return
        self._anchor_diag_log_at = float(now)
        self._anchor_diag_last_source = source
        self._anchor_diag_last_action = current_action
        _LOG.log_event(
            INFO,
            "anchor",
            "锚点状态诊断",
            anchor_source=source,
            anchor_lost_sec=diag["anchor_lost_sec"],
            cv_miss_reason=miss_reason,
            occlusion_unstuck_action=current_action,
            occlusion_unstuck_count=count,
        )

    def _choose_occlusion_direction(self, world) -> str:
        try:
            wx = float(world.wx)
        except (TypeError, ValueError):
            return ""
        bounds = None
        plat_id = getattr(world, "plat_id", None)
        if plat_id is not None and callable(
            getattr(self, "_guard_platform_bounds", None)
        ):
            try:
                bounds = self._guard_platform_bounds(int(plat_id))
            except Exception:
                bounds = None
        edge_margin = 30.0
        try:
            cfg = self._occlusion_unstuck_config()
            edge_margin = max(0.0, float(cfg.get("edge_margin_px", 30.0)))
        except Exception:
            edge_margin = 30.0
        direction = ""
        patrol = getattr(self, "_patrol", None)
        waypoint = getattr(patrol, "current", None) if patrol is not None else None
        if waypoint is not None and getattr(waypoint, "x", None) is not None:
            try:
                delta = float(waypoint.x) - wx
                if abs(delta) > 8.0:
                    direction = "right" if delta > 0 else "left"
            except (TypeError, ValueError):
                direction = ""
        if bounds is not None:
            try:
                lo, hi = float(bounds[0]), float(bounds[1])
                center = (lo + hi) * 0.5
                if not direction:
                    direction = "right" if wx <= center else "left"
                # 靠近边缘时强制朝平台内侧，防坠台。
                if direction == "right" and wx >= hi - edge_margin:
                    direction = "left"
                elif direction == "left" and wx <= lo + edge_margin:
                    direction = "right"
            except (TypeError, ValueError, IndexError):
                pass
        return direction

    def _update_occlusion_unstuck(self, world, now: float) -> tuple[bool, tuple[str, ...]]:
        cfg = self._occlusion_unstuck_config()
        anchor_source = str(getattr(world, "anchor_source", "none") or "none")
        try:
            lost_sec = max(
                0.0, float(getattr(world, "anchor_lost_sec", 0.0) or 0.0)
            )
        except (TypeError, ValueError):
            lost_sec = 0.0
        cv_miss_reason = str(getattr(world, "cv_miss_reason", "") or "")
        if anchor_source in ("cv", "yolo"):
            self._reset_occlusion_unstuck(
                now=now,
                reason="anchor_recovered",
                log=True,
                anchor_source=anchor_source,
                anchor_lost_sec=0.0,
                cv_miss_reason=cv_miss_reason,
            )
            self._log_anchor_diag(world, now)
            return False, ()
        if not bool(cfg.get("enabled")):
            self._log_anchor_diag(world, now)
            return False, ()
        try:
            wx = float(world.wx)
            wy = float(world.wy)
        except (TypeError, ValueError):
            wx = wy = float("nan")
        minimap_valid = (
            getattr(world, "plat_id", None) is not None
            and math.isfinite(wx)
            and math.isfinite(wy)
        )
        if not minimap_valid:
            self._reset_occlusion_unstuck(
                now=now,
                reason="minimap_invalid",
                log=False,
            )
            self._log_anchor_diag(world, now, action="idle", force=True)
            return False, ()
        samples = getattr(self, "_occlusion_pos_samples", None)
        if not isinstance(samples, list):
            samples = []
            self._occlusion_pos_samples = samples
        samples.append((float(now), wx, wy))
        window = max(0.1, float(cfg.get("window_sec", 1.5)))
        cutoff = float(now) - window
        self._occlusion_pos_samples = [item for item in samples if item[0] >= cutoff]
        samples = self._occlusion_pos_samples
        xs = [item[1] for item in samples]
        ys = [item[2] for item in samples]
        span = max(max(xs) - min(xs), max(ys) - min(ys)) if samples else 0.0
        trigger_sec = max(0.0, float(cfg.get("trigger_sec", 1.5)))
        move_eps = max(0.0, float(cfg.get("move_eps_px", 12.0)))
        if lost_sec < trigger_sec - 1e-9:
            if self._occlusion_unstuck_since is None:
                self._occlusion_unstuck_since = float(now)
            if float(now) >= self._occlusion_unstuck_until:
                self._occlusion_unstuck_action = "idle"
                self._occlusion_unstuck_keys = ()
            self._log_anchor_diag(world, now)
            return False, ()
        if self._occlusion_unstuck_since is None:
            self._occlusion_unstuck_since = float(now)
        if span > move_eps + 1e-9:
            if float(now) >= self._occlusion_unstuck_until:
                self._occlusion_unstuck_action = "idle"
                self._occlusion_unstuck_keys = ()
            self._log_anchor_diag(world, now)
            return False, ()
        if float(now) < self._occlusion_unstuck_until - 1e-9:
            keys = tuple(self._occlusion_unstuck_keys)
            return bool(keys) or self._occlusion_unstuck_action == "resume_navigation", keys
        if float(now) < self._occlusion_unstuck_ready_at - 1e-9:
            self._occlusion_unstuck_action = "cooldown"
            self._occlusion_unstuck_keys = ()
            self._log_anchor_diag(world, now)
            return False, ()
        max_actions = max(1, int(cfg.get("max_actions", 2)))
        if int(self._occlusion_unstuck_count) >= max_actions:
            self._occlusion_unstuck_action = "max_reached"
            self._occlusion_unstuck_keys = ()
            self._log_anchor_diag(world, now)
            return False, ()
        route_exists = getattr(self._navigator, "plan", None) is not None
        if route_exists:
            action = "resume_navigation"
            keys: tuple[str, ...] = ()
        else:
            direction = self._choose_occlusion_direction(world)
            if not direction:
                self._occlusion_unstuck_action = "no_direction"
                self._log_anchor_diag(world, now, force=True)
                return False, ()
            action = f"move_{direction}"
            keys = (direction,)
        self._occlusion_unstuck_count = int(self._occlusion_unstuck_count) + 1
        hold = max(0.0, float(cfg.get("action_hold_sec", 0.35)))
        cooldown = max(0.0, float(cfg.get("cooldown_sec", 1.2)))
        self._occlusion_unstuck_until = float(now) + hold
        self._occlusion_unstuck_ready_at = self._occlusion_unstuck_until + cooldown
        self._occlusion_unstuck_action = action
        self._occlusion_unstuck_keys = keys
        self._log_anchor_diag(world, now, action=action, force=True)
        return True, keys

    def _tick(self, packet) -> None:
        now = self._clock()
        snapshot = self._engine.latest_snapshot()
        if snapshot is not None and snapshot.map_id != self._engine_map_id:
            # OCR 已切换 map_id 但新图尚未 ready（无底图/几何缺失）时也必须立刻切换，
            # 清空旧图 plan 并禁止继续执行旧地图航点动作。
            self._on_map_changed(snapshot.map_id, now)
            if self._paused:
                # 换图即停手：本帧不再评估/下发任何动作，下一帧直接走 paused 分支。
                return
        if snapshot is None or not snapshot.ready:
            if self._ready_at is None:
                self._ready_at = now
            elapsed = now - self._ready_at
            limit = self._state_not_ready_limit()
            if limit is not None and elapsed >= limit:
                self.alarms.append("watchdog:state_not_ready")
                self.last_alarm = "watchdog:state_not_ready"
                _LOG.warn(
                    "watchdog",
                    f"state_not_ready elapsed={elapsed:.1f}s，软停手（允许外部/人工接管）",
                )
                self._soft_stop("state_not_ready", error="state_not_ready")
            elif elapsed > _READY_TIMEOUT_SEC:
                self.last_error = "state_not_ready"
            return
        self._ready_at = None
        world = snapshot.world
        # 待命/暂停期间发布的快照（ts 早于最近一次锚点重置时刻）仍带着待命累计的
        # anchor_lost_sec：恢复首帧若直接消费它，会把待命耗时当作遮挡时长立即触发
        # 遮挡脱困（实机 234339/221434 日志）。旧快照的锚点丢失计时视为已重置为 0，
        # 等下一份 ts>=重置时刻的快照再按真实融合结果评估。
        try:
            snapshot_ts = float(getattr(snapshot, "ts", 0.0) or 0.0)
        except (TypeError, ValueError):
            snapshot_ts = 0.0
        reset_at = float(
            getattr(self, "_anchor_tracking_reset_at", float("-inf")) or float("-inf")
        )
        if snapshot_ts > 0.0 and reset_at > 0.0 and snapshot_ts < reset_at - 1e-9:
            world = replace(world, anchor_lost_sec=0.0)
        self._report_status_bar(world, now)
        try:
            self._trace_player(snapshot, now)
        except Exception:
            # 排障日志绝不允许把主循环带崩（上一次就是锚点格式写错导致急停）。
            pass

        dt = 0.0 if self._last_ts is None else min(max(now - self._last_ts, 0.0), _MAX_DT)
        self._last_ts = now
        self.ticks += 1

        if self._phantom_filter is not None:
            world = self._phantom_filter.filter(world, now)
        self._update_teleport_availability(world)
        self._maybe_warn_low_mp(world, now)
        self._sync_teleport_cooldown(now)
        self._check_stand_threshold_consistency()
        self._warn_unrestricted_skill_targets()
        self._warn_map_specific_skill_targets()
        self._warn_flash_hold_without_damage()
        self._warn_aoe_single_lockout()

        # 主动消除工作流运行时：仍让 Brain 评估 Safety/Event 抢权与安全吃药，
        # 其余 Combat/Patrol/规避移动指令一律暂停，由工作流独占 EVENT 通道。
        active_clear_state = self._active_clear
        if (
            active_clear_state is not None
            and active_clear_state.get("mode")
            in ("workflow", "steps", "closing")
        ):
            safety_or_event = False
            search_found = False
            workflow_decision = None
            if self._brain is not None:
                try:
                    workflow_decision = self._brain.update(
                        world, now, dt, nav_state="WORKFLOW", nav_busy=True
                    )
                except Exception:
                    workflow_decision = None
            if workflow_decision is not None:
                self._sync_active_clear_guard_tracking(
                    active_clear_state, workflow_decision, now
                )
            if (
                active_clear_state.get("search_only")
                and workflow_decision is not None
            ):
                found_guard = getattr(workflow_decision, "guard", None)
                if found_guard is not None and bool(
                    getattr(found_guard, "active", False)
                ):
                    found_key = str(
                        getattr(found_guard, "guard_key", "") or ""
                    )
                    if found_key == str(
                        active_clear_state.get("guard_key") or ""
                    ):
                        # 搜寻途中重新识别到已消除守卫：立即结束搜寻，
                        # 交还 Guard/Combat 直接进入 ENGAGING_KILL。
                        self._finish_active_clear("search_found", now)
                        search_found = True
            if workflow_decision is not None and str(
                getattr(workflow_decision, "owner", "")
            ) in ("Safety", "Event"):
                safety_or_event = True
                self._finish_active_clear(
                    str(workflow_decision.owner).lower(), now
                )
            if not safety_or_event and not search_found:
                try:
                    self._arbiter.clear_priority(COMBAT)
                    safety_req = (
                        getattr(workflow_decision, "safety_request", None)
                        if workflow_decision is not None
                        else None
                    )
                    if safety_req is not None:
                        self._arbiter.submit(safety_req)
                    self._arbiter.tick()
                except Exception:
                    pass
                return

        # T6.3 击退检测：突变且不在合法跳跃/爬绳/瞬移步骤中 → 进入恢复守卫。
        step = self._navigator.current_step()
        nav_reason = self._navigator.result().reason
        # ALIGN 阶段人还站在平台上（哪怕步骤是 JUMP/ROPE_GRAB），此时的速度突变就是
        # 被怪击退，也要照常触发守卫；否则会被打飞后继续执行旧步骤（P13→P14 事故）。
        # WALK 内的瞬移加速同样按 TELEPORT 忽略，避免 150px 位移误触发守卫。
        brain = self._brain
        combat = getattr(brain, "combat", None) if brain is not None else None
        combat_reason = str(getattr(combat, "last_reason", "") or "")
        guard_fn = getattr(combat, "in_teleport_guard", None)
        combat_teleport_guard = bool(callable(guard_fn) and guard_fn(now))
        nav_guard_fn = getattr(self._navigator, "teleport_guard_remaining", None)
        nav_teleport_guard = bool(callable(nav_guard_fn) and float(nav_guard_fn()) > 0.0)
        recent_action = ""
        recent_fn = getattr(self._navigator, "recent_completed_action", None)
        if callable(recent_fn):
            try:
                recent_action = str(recent_fn(now) or "")
            except Exception:
                recent_action = ""
        step_action = _knockback_step_action(
            navigator_state=self._navigator.state,
            nav_reason=nav_reason,
            combat_reason=combat_reason,
            combat_teleport_guard=combat_teleport_guard,
            mobility_teleport_guard=nav_teleport_guard,
            step=step,
            recent_completed_action=recent_action,
        )
        obs_dx = 0.0
        obs_dy = 0.0
        if self._last_obs_wx is not None and self._last_obs_wy is not None:
            obs_dx = float(world.wx) - float(self._last_obs_wx)
            obs_dy = float(world.wy) - float(self._last_obs_wy)
        self._last_obs_wx = float(world.wx)
        self._last_obs_wy = float(world.wy)
        try:
            stand_vy = float(getattr(combat, "stand_max_vy_px", 40.0))
        except (TypeError, ValueError):
            stand_vy = 40.0
        nav_state_now = str(getattr(self._navigator, "state", "") or "")
        cur_step_action = str(getattr(step, "action", "") or "")
        prev_nav_state = str(getattr(self, "_knockback_prev_nav_state", "") or "")
        prev_step_action = str(getattr(self, "_knockback_prev_step_action", "") or "")
        try:
            airborne_vy = abs(float(world.vy)) > stand_vy
        except (TypeError, ValueError):
            airborne_vy = True
        just_rope_align_fallback = bool(
            cur_step_action == "ROPE_GRAB"
            and nav_state_now == "ALIGN"
            and prev_step_action == "ROPE_GRAB"
            and prev_nav_state in ("EXEC", "CRESTING")
            and airborne_vy
        )
        # 抓绳起跳未成功（grab_not_launched）或刚从 ROPE_GRAB 退回 ALIGN 仍在空中：
        # 与失败重规划同口径短豁免，避免抓绳失败下落被击退守卫误判为击退。
        if nav_reason == "grab_not_launched" or just_rope_align_fallback:
            grab_grace = self._knockback_replan_grace_sec()
            if grab_grace > 0.0:
                self._knockback_exempt_until = max(
                    self._knockback_exempt_until, float(now) + grab_grace
                )
                grab_air_max = self._knockback_replan_air_max_sec()
                if grab_air_max > 0.0:
                    self._knockback_exempt_cap_until = max(
                        self._knockback_exempt_cap_until,
                        float(now) + grab_air_max,
                    )
        self._knockback_prev_nav_state = nav_state_now
        self._knockback_prev_step_action = cur_step_action
        knockback_exempt = float(now) < float(self._knockback_exempt_until)
        if (
            knockback_exempt
            and not self._knockback_hold
            and float(now) < float(self._knockback_exempt_cap_until)
        ):
            # 抓绳/下跳等失败重规划后角色可能仍在空中下落：豁免期届满前若仍未落地，
            # 逐帧顺延一个 grace 窗口，直到落地或达到最大兜底时长 cap。
            try:
                stand_vy = float(getattr(combat, "stand_max_vy_px", 40.0))
            except (TypeError, ValueError):
                stand_vy = 40.0
            airborne = (
                world.plat_id is None
                or world.rope_id is not None
                or abs(float(world.vy)) > stand_vy
            )
            grace = self._knockback_replan_grace_sec()
            if airborne and grace > 0.0:
                self._knockback_exempt_until = max(
                    self._knockback_exempt_until,
                    min(
                        float(self._knockback_exempt_cap_until),
                        float(now) + grace,
                    ),
                )
                knockback_exempt = float(now) < float(self._knockback_exempt_until)
        if knockback_exempt and not self._knockback_hold and self._knockback is not None:
            # 抓绳失败/站错平台等下跳失败重规划后，角色正掉落/失衡；豁免期内持续刷新
            # 击退守卫基线，避免失败位移被误判为 `knockback action= nav_state=IDLE`。
            reset_guard = getattr(self._knockback, "reset", None)
            if callable(reset_guard):
                reset_guard()
        if (
            not self._knockback_hold
            and self._knockback is not None
            and not knockback_exempt
            and not self._guard_rope_evading
            and self._guard_route_kind != "rope_evade"
        ):
            if self._knockback.observe(world, now, step_action):
                exempt_rem = round(
                    max(0.0, float(self._knockback_exempt_until) - float(now)), 3
                )
                self._knockback_exempt_until = 0.0
                self._knockback_exempt_cap_until = 0.0
                if self._buff_active:
                    self._cancel_buff(now, "knockback")
                self._knockback_hold = True
                self._log_once(
                    "knockback",
                    "hold",
                    WARN,
                    "knockback",
                    "击退守卫触发",
                    action=step_action,
                    recent_action=recent_action or "-",
                    nav_state=self._navigator.state,
                    wx=round(float(world.wx), 1),
                    dx=round(obs_dx, 1),
                    dy=round(obs_dy, 1),
                    vx=round(float(world.vx), 1),
                    vy=round(float(world.vy), 1),
                    exempt_rem=exempt_rem,
                    replan_grace=round(self._knockback_replan_grace_sec(), 3),
                )
                self._navigator.reset_transient_state_on_resume(now)
                self._sync_teleport_cooldown(now)
                self._last_patrol_index = -1
                self._route_failures = 0

        # T5.1 外部接管（OverrideGuard 租约）：接管期间 bot 完全停手，
        # 只让仲裁器维持租约与 OVERRIDE 透传；鼠标/点击由守卫经仲裁器发送。
        if self._arbiter.lease_active:
            if self._active_clear is not None:
                self._finish_active_clear("override", now)
            if not self._override_was_active:
                self._override_was_active = True
                _LOG.info("override", "接管租约生效：bot 冻结并清空路线/战斗瞬态")
                if self._buff_active:
                    self._cancel_buff(now, "override")
                self._knockback_hold = False
                self._navigator.reset_transient_state_on_resume(now)
                self._sync_teleport_cooldown(now)
                if self._brain is not None:
                    self._brain.reset()
                if self._guard_handler is not None:
                    self._guard_handler.reset_transient_state_on_resume(now)
                self._reset_guard_runtime_state(clear_plan=False)
                self._sync_teleport_cooldown(now)
                self._last_patrol_index = -1
                self._route_failures = 0
                self._reset_anchor_tracking()
                self._reset_occlusion_unstuck(
                    now=now, reason="override_start", log=False
                )
            self._arbiter.tick()
            return
        if self._override_was_active:
            # 接管结束：清掉接管前的旧路线与战斗瞬态，禁止续走旧 RouteStep。
            self._override_was_active = False
            _LOG.info("override", "接管租约结束：重置导航/Brain，重新规划")
            self._finish_active_clear("override_end", now, release=False)
            self._navigator.reset_transient_state_on_resume(now)
            if self._brain is not None:
                self._brain.reset()
            if self._guard_handler is not None:
                self._guard_handler.reset_transient_state_on_resume(now)
            self._reset_guard_runtime_state(clear_plan=False)
            self._sync_teleport_cooldown(now)
            self._last_patrol_index = -1
            self._route_failures = 0
            self._reset_anchor_tracking()
            self._reset_occlusion_unstuck(now=now, reason="override_end", log=False)

        # 测谎完成弹窗：模板命中后点“确认”，弹窗消失后 Safety 自动解除停手。
        self._maybe_autoclick_lie_detector(world, now)

        # 遮挡脱困：独立于 replans，锚点持续丢失且原地停滞时释放残留攻击键并推进路线/短移。
        occlusion_active = False
        occlusion_keys: tuple[str, ...] = ()
        if self._active_clear is None:
            try:
                occlusion_active, occlusion_keys = self._update_occlusion_unstuck(
                    world, now
                )
            except Exception:
                occlusion_active = False
                occlusion_keys = ()
        else:
            self._log_anchor_diag(world, now)

        # T4.5 四级抢占：Combat 可在站稳且有可攻击目标时临时接管控制权。
        # T6.3：Buff/Knockback 只改变传给 Brain 的导航状态，不新增优先级。
        nav_state = (
            "KNOCKBACK"
            if self._knockback_hold
            else ("BUFF" if self._buff_active else self._navigator.state)
        )
        step = self._navigator.current_step()
        nav_busy = _nav_busy_for(
            "" if step is None else step.action, self._navigator.state
        )
        # 打怪优先于寻路：只要站在平台上且当前技能范围内有立即可出招的怪，
        # 就允许 Combat 抢占对齐/助跑/抓绳/攀爬/下跳等一切未真正起跳的地面阶段，
        # 避免掉落到有怪平台后只顾着爬回旧航点而不清怪。
        nav_state_text = str(self._navigator.state)
        step_action = "" if step is None else str(getattr(step, "action", "") or "")
        nav_result_reason = nav_reason
        try:
            stand_max_vy = float(getattr(combat, "stand_max_vy_px", 40.0))
        except (TypeError, ValueError):
            stand_max_vy = 40.0
        launch_fn = getattr(self._navigator, "launch_in_progress", None)
        launching = bool(callable(launch_fn) and launch_fn())
        grounded_now = (
            world.plat_id is not None
            and world.rope_id is None
            and abs(float(world.vy)) <= stand_max_vy
            and nav_result_reason not in _AIRBORNE_ACTION_REASONS
            and not launching
        )
        combat_locked_before = _combat_action_lock_active(combat, now)
        # 关键寻路步骤被 Combat 持续抢占的累计时长：超过配置上限后临时禁止
        # monster_priority 抢权，强制放行 Navigator 完成抓绳/下跳/瞬移。
        preempt_token = self._route_step_preempt_token(step)
        if preempt_token != self._step_preempt_key:
            self._step_preempt_key = preempt_token
            self._step_preempt_elapsed = 0.0
            self._step_preempt_total = 0.0
        preempt_phase = bool(
            preempt_token is not None
            and nav_state_text in ("ALIGN", "EXEC")
            and grounded_now
        )
        # 跨平台离台路线遇仍在进行/刚收尾的战斗：本帧让 Combat 继续清怪，
        # 不计入 route_preempt_starved 抢占累计；仅当近期出招/前摇锁/追击预算
        # 全部结束（无有效战斗承诺）后才恢复离台步进，避免怪没死就拉绳换台。
        route_step_leaves_platform = self._step_leaves_platform(world, step)
        route_combat_suspend = bool(
            route_step_leaves_platform
            and preempt_phase
            and self._combat_engagement_active(float(now))
        )
        if route_combat_suspend:
            self._step_preempt_elapsed = 0.0
            self._step_preempt_total = 0.0
        preempt_limit = self._route_preempt_max_sec()
        # TELEPORT ALIGN align_walk 防抖：
        # 1) 新步骤开始时若 Combat 已掌权（上一步战斗延续），先用短禁抢窗让 Navigator
        #    走完对齐/水平瞬移，避免 Combat 连续抢占直接攒满 preempt 上限；
        # 2) 后续交还/超时也复用同一防抖截止时刻。
        teleport_align_walk_step = bool(
            preempt_token is not None
            and step_action == "TELEPORT"
            and nav_state_text == "ALIGN"
            and nav_result_reason == "align_walk"
        )
        if preempt_token != self._teleport_align_guard_key:
            if teleport_align_walk_step:
                self._teleport_align_guard_key = preempt_token
                if str(getattr(self._brain, "owner", "") or "") == "Combat":
                    guard_sec = self._route_preempt_guard_sec()
                    if guard_sec > 0.0:
                        self._teleport_align_guard_until = max(
                            self._teleport_align_guard_until,
                            float(now) + guard_sec,
                        )
                        self._step_preempt_elapsed = 0.0
            else:
                self._teleport_align_guard_key = None
        # TELEPORT ALIGN align_walk 的抢占软上限：累计抢占接近 limit-guard 时提前进入
        # 短禁抢防抖窗让 Navigator 继续对齐/水平瞬移，而不是攒满 2.5s 硬超时。
        if teleport_align_walk_step and preempt_phase and preempt_limit > 0.0:
            guard_sec = self._route_preempt_guard_sec()
            soft_limit = max(0.0, float(preempt_limit) - guard_sec)
            if guard_sec > 0.0 and soft_limit > 0.0 and self._step_preempt_elapsed >= soft_limit - 1e-9:
                self._teleport_align_guard_until = max(
                    self._teleport_align_guard_until,
                    float(now) + guard_sec,
                )
                self._step_preempt_elapsed = 0.0
        preempt_starved = bool(
            preempt_phase
            and preempt_limit > 0.0
            # 硬超时用当前步骤累计抢占总时长（软上限只清单轮 _step_preempt_elapsed）：
            # 否则反复进入短防抖窗会把计时永远清零，route_preempt_starved 永远不触发。
            and self._step_preempt_total >= preempt_limit - 1e-9
            # Combat 正处于瞬移按键/确认保护窗时先让该短序列结束，避免强行抢回
            # 打断瞬移导致紧接着的 TELEPORT 步骤直接 teleport_failed。
            and not combat_teleport_guard
            # 出招前摇/连招窗口不得被寻路硬超时打断（即使目标短暂闪白漏检）。
            and not combat_locked_before
        )
        if preempt_starved:
            monster_priority = False
            if (
                step_action == "ROPE_GRAB"
                and nav_result_reason == "grab_runup"
                and preempt_token is not None
            ):
                self._grab_runup_preempt_lock_token = preempt_token
            if step_action == "DOWN_JUMP" and nav_state_text == "ALIGN":
                guard_sec = self._route_preempt_guard_sec()
                if guard_sec > 0.0:
                    self._down_align_guard_until = max(
                        self._down_align_guard_until,
                        float(now) + guard_sec,
                    )
            if step_action == "TELEPORT" and nav_state_text == "ALIGN":
                guard_sec = self._route_preempt_guard_sec()
                if guard_sec > 0.0:
                    self._teleport_align_guard_until = max(
                        self._teleport_align_guard_until,
                        float(now) + guard_sec,
                    )
            self._log_once(
                "route_preempt_starved",
                str(preempt_token),
                WARN,
                "nav",
                "关键寻路步骤被战斗抢占超时，临时禁止 Combat 抢占",
                action=step_action,
                elapsed=round(float(self._step_preempt_total), 2),
                limit=round(float(preempt_limit), 2),
                nav_state=nav_state_text or "-",
                nav_reason=nav_result_reason or "-",
            )
        preempt_locked = self._combat_preempt_locked(
            step, nav_result_reason, nav_state_text, now
        )
        teleport_align_guard_hold = bool(
            step_action == "TELEPORT"
            and nav_state_text == "ALIGN"
            and preempt_locked
        )
        monster_priority = False
        if grounded_now and not preempt_starved and not preempt_locked:
            monster_priority = self._monster_first_preempt_allowed(world, now)
        # 爬绳/跳跃/瞬移/下跳/走边等关键寻路动作进行中：真正发射/空中/挂绳阶段禁止
        # Combat 追击/走位/瞬移带离路线；但仍站在平台上且尚未发射时，打怪优先。
        # 抓绳/下跳对齐期间仅允许原地出招，禁止 aoe_reposition/cluster_lure/chase
        # 等位移动作把角色拉离起跳窗。
        align_guard = bool(
            step_action in ("ROPE_GRAB", "DOWN_JUMP")
            and nav_state_text in ("ALIGN", "EXEC")
            and grounded_now
            and not route_combat_suspend
        )
        # ROPE_GRAB 的 grab_runup 助跑阶段：即使因「跨平台离台路线遇战斗承诺」触发
        # route_combat_suspend（此时 align_guard 会失效），也绝不允许 Combat 的瞬移/
        # 追击/AoE 走位把角色带离助跑（实机 01:31:25 grab_runup 中战斗瞬移，从 P4
        # x=1111 瞬移到 x=1275 掉到 P5 并触发 runup_reset）。只 root 位移，不屏蔽
        # 原地出招，保持「远距赶路允许清怪」的既有语义。
        grab_runup_rooted = bool(
            step_action == "ROPE_GRAB"
            and nav_state_text in ("ALIGN", "EXEC")
            and nav_result_reason == "grab_runup"
        )
        nav_rooted = (
            (
                step_action
                in ("ROPE_GRAB", "ROPE_CHAIN", "JUMP", "DOWN_JUMP", "CLIMB", "CLIMB_DOWN", "TELEPORT", "DROP")
                and nav_state_text in ("ALIGN", "EXEC", "CRESTING")
                and (
                    launching
                    or nav_state_text == CRESTING
                    or world.plat_id is None
                    or world.rope_id is not None
                    or not grounded_now
                )
            )
            or align_guard
            or grab_runup_rooted
            or preempt_starved
        )
        rooted_setter = getattr(combat, "set_nav_rooted", None)
        if callable(rooted_setter):
            rooted_setter(nav_rooted)
        # 移动途中（路线步骤 ALIGN/EXEC）：是否允许停步清怪由 Combat 配置决定；
        # 默认已改为打怪优先（travel_allow_single_attack=True）。
        traveling = (
            step is not None
            and nav_state_text in ("ALIGN", "EXEC", "SETTLE")
            and not route_combat_suspend
        )
        traveling_setter = getattr(combat, "set_traveling", None)
        if callable(traveling_setter):
            traveling_setter(traveling)
        # 路途遇怪优先打怪：只要角色确实站在平台上（不在空中/绳上），且导航没有正在
        # 执行起跳/下跳/抓绳按键（避免出招空键吞掉跳键），就放开 Combat 抢权。
        # 瞬移按键/确认窗（含 WALK 加速）即使步骤是 WALK，也绝不允许 Combat 抢权打断。
        if nav_result_reason in _AIRBORNE_ACTION_REASONS:
            nav_busy = True
        # 关键寻路动作（瞬移/下跳/抓绳/爬绳）：monster_priority 不得短路
        # _combat_may_preempt_runup 的近距离/保护窗限制，避免 align_tap/align_coast/
        # walk_accel 等贴窗微调阶段被 Combat 反复打断并打满 preempt 上限。
        runup_preempt_ok = self._combat_may_preempt_runup(step, world)
        if route_combat_suspend and not preempt_locked and not teleport_align_guard_hold:
            # 离台步骤因当前平台战斗被挂起：允许 Combat 在起跳/抓绳远距对齐段
            # 继续清怪（含靠近起跳点但尚未发射的地面阶段）。
            runup_preempt_ok = True
        critical_preempt_gated = step_action in _CRITICAL_PREEMPT_ROUTE_ACTIONS
        monster_priority_effective = bool(
            monster_priority and (runup_preempt_ok or not critical_preempt_gated)
        )
        if critical_preempt_gated and (not runup_preempt_ok or teleport_align_guard_hold):
            # 关键动作贴窗微调/保护窗/非对齐阶段：即使 _nav_busy_for 原本返回 False
            # （如 TELEPORT ALIGN），也必须禁止 Combat 打断导航。
            nav_busy = True
        # 新路线起跑宽限：给 Navigator 一段纯移动时间推进航点；
        # 但范围内已有可打怪时打怪优先，直接跳过移动宽限。
        if now < self._nav_travel_until:
            nav_busy = not (
                monster_priority_effective and not preempt_locked
            )
        elif (
            nav_busy
            and grounded_now
            and not preempt_locked
            and (monster_priority_effective or runup_preempt_ok)
        ):
            nav_busy = False
        # 显式以 Combat.can_attack(world) 作为最终站姿门禁：空中/挂绳/竖直速度过大时
        # 即使上面的助跑/宽限逻辑一时放行，也不允许 Combat 抢权把角色卡在空中停步。
        can_attack_fn = getattr(combat, "can_attack", None)
        if callable(can_attack_fn):
            try:
                if not bool(can_attack_fn(world)):
                    nav_busy = True
            except Exception:
                pass
        if preempt_starved:
            # 超时后必须无条件放开 Navigator；即使原本 nav_busy=False 的 TELEPORT/ROPE_CHAIN
            # ALIGN 阶段也不能再被 Combat 抢走。
            nav_busy = True
        if occlusion_active:
            # 锚点丢失脱困期间强制交还 Navigator，避免旧 Combat/Guard 锁把移动冻住。
            nav_busy = True
            self._combat_handover_walk_hold = False
        # 已发出的瞬移按键相位（pre/press/hold）必须由 Combat 收尾：短暂失锚/失速帧
        # 会让 grounded/can_attack 瞬时为假并翻转 nav_busy，Brain 便跳过 Combat.update
        # 让位 Patrol，release_control() 清掉瞬移相位 → 日志 active→ready 闪烁且瞬移键
        # 从未按下（实机 23:56:39.573→.588，anchor_source=none 15ms）。除强行让位场景
        # （抢占超时/遮挡脱困）外保持 Combat 继续推进已有瞬移相位。
        teleport_seq_fn = getattr(combat, "teleport_sequence_active", None)
        teleport_sequence = bool(callable(teleport_seq_fn) and teleport_seq_fn(now))
        if (
            nav_busy
            and teleport_sequence
            and not preempt_starved
            and not occlusion_active
        ):
            nav_busy = False
        decision = (
            self._brain.update(world, now, dt, nav_state=nav_state, nav_busy=nav_busy)
            if self._brain is not None
            else None
        )
        if occlusion_active:
            owner_now = str(getattr(decision, "owner", "") or "")
            if owner_now not in ("Safety", "Event"):
                try:
                    self._arbiter.clear_priority(COMBAT)
                    self._arbiter.clear_priority(EVENT)
                except Exception:
                    pass
                self._combat_action_lock_hold = False
                combat_locked_before = False
                if occlusion_keys:
                    request = KeyRequest(
                        tuple(occlusion_keys), NAV, self._navigator_ttl()
                    )
                    self._arbiter.submit(request)
                    self._arbiter.tick()
                    result = NavResult(
                        "OCCLUSION_UNSTUCK",
                        tuple(occlusion_keys),
                        0,
                        0,
                        reason=f"occlusion:{getattr(self, '_occlusion_unstuck_action', 'stuck')}",
                    )
                    self._record(packet, world, result, priority=NAV)
                    return
                decision = None
        if (
            decision is not None
            and decision.is_combat
            and preempt_phase
            and not preempt_starved
        ):
            delta_preempt = max(0.0, float(dt))
            self._step_preempt_elapsed += delta_preempt
            self._step_preempt_total += delta_preempt
        if decision is not None and decision.is_combat:
            self._refresh_finished_route_grace(world, now)
        if decision is not None and self._brain is not None:
            live_reason = str(
                getattr(getattr(self._brain, "combat", None), "last_reason", "") or ""
            )
            if live_reason:
                combat_decision = getattr(decision, "combat", None)
                skill = str(getattr(combat_decision, "skill", "") or "")
                stand_x = getattr(combat_decision, "aoe_stand_x", None)
                potion_fields: dict = {}
                log_value = live_reason
                if live_reason == "potion_hold":
                    potion_fields = self._potion_hold_log_fields(world, decision)
                    log_value = f"potion_hold:{potion_fields.get('potion_kind', '-')}"
                self._log_once(
                    "combat_action",
                    log_value,
                    INFO,
                    "combat",
                    "战斗动作切换",
                    reason=live_reason,
                    owner=decision.owner,
                    skill=skill or "-",
                    aoe_stand_x=None if stand_x is None else round(float(stand_x), 1),
                    handover_from=decision.handover_from or "-",
                    **potion_fields,
                )
            self._log_feature_states(
                now, getattr(self._brain, "combat", None), decision, nav_reason
            )
        # nav_busy 翻转时 Brain 会让 Combat 让位 Patrol 并跳过 Combat.update；但若技能前摇/
        # 瞬移按键相位仍在进行中，必须继续用空 COMBAT 请求锁住按键且不推进 Navigator，
        # 否则受击闪白漏检导致本帧无目标时，导航会在技能动画里误发下跳/起跳键并被游戏吞掉。
        hold_for_combat_lock = (
            decision is not None
            and str(getattr(decision, "owner", "")) == "Patrol"
            and combat_locked_before
        )
        if hold_for_combat_lock:
            self._combat_action_lock_hold = True
            if decision.safety_request is not None:
                self._arbiter.submit(decision.safety_request)
            self._arbiter.submit(KeyRequest(keys=(), priority=COMBAT, ttl=self._navigator_ttl()))
            self._arbiter.tick()
            priority = (
                decision.safety_request.priority
                if decision.safety_request is not None
                else COMBAT
            )
            self._record(
                packet,
                world,
                NavResult(self._navigator.state, (), 0, 0, reason="combat_action_lock"),
                priority=priority,
            )
            return
        if self._combat_action_lock_hold:
            # 前摇/瞬移锁结束：清掉兜底的 COMBAT 优先级请求，避免残留空键再压住 NAV 0.2s。
            self._arbiter.clear_priority(COMBAT)
            self._combat_action_lock_hold = False
        if decision is not None and decision.owner in ("Safety", "Event"):
            if self._active_clear is not None:
                self._finish_active_clear(str(decision.owner).lower(), now)
        if decision is not None and decision.handover_from == "Guard":
            self._clear_guard_route()
            self._reset_guard_rope_state(clear_plan=False)
            self._guard_last_state = None
            self._guard_nav_resume_pending = False
        if decision is not None and decision.handover_from and self._brain.handover_resets_nav:
            # 任何非 Patrol 层交还控制权默认清瞬态并重新规划；
            # 但 Combat 因够不到/无目标/转身失败轻微交还、角色仍在原路线平台时保留 RoutePlan，
            # 只松键并放行 NAV 继续，避免整条路线被无意义重置。
            exit_combat = getattr(decision, "combat", None)
            exit_reason = str(getattr(exit_combat, "reason", "") or "")
            if preempt_starved and decision.handover_from == "Combat" and not exit_reason:
                exit_reason = "preempt_starved"
            self._combat_handover_walk_hold = bool(
                decision.handover_from == "Combat"
                and exit_reason in ("no_target", "out_of_range")
                and self._combat_recently_engaged(now)
                and self._has_nearby_live_monster(world)
            )
            preserve_route = bool(
                preempt_starved and decision.handover_from == "Combat"
            ) or teleport_align_guard_hold or self._can_preserve_route_on_handover(world, decision)
            # TELEPORT ALIGN 刚由 Combat 交还（无论是否保留原路线）：短窗内禁止 Combat
            # 立刻用 combat:teleport_pre 反向抢回同一 TELEPORT 步骤，给 Navigator 留出
            # 完成对齐/水平瞬移并进入 EXEC 的干净窗口。
            if (
                decision.handover_from == "Combat"
                and step_action == "TELEPORT"
                and nav_state_text == "ALIGN"
            ):
                guard_sec = self._route_preempt_guard_sec()
                if guard_sec > 0.0:
                    self._teleport_align_guard_until = max(
                        self._teleport_align_guard_until,
                        float(now) + guard_sec,
                    )
                    self._step_preempt_elapsed = 0.0
            if preserve_route:
                release_fn = getattr(self._navigator, "release_keys", None)
                if callable(release_fn):
                    try:
                        release_fn()
                    except Exception:
                        pass
                self._log_once(
                    "handover_preserve_route",
                    f"{exit_reason}:{self._navigator.current_step().action if self._navigator.current_step() else '-'}",
                    INFO,
                    "nav",
                    "轻微交还保留当前路线继续导航",
                    from_layer=decision.handover_from,
                    reason=exit_reason or "-",
                )
            else:
                self._navigator.reset_transient_state_on_resume(now)
            # 交还重置会清导航瞬移冷却：立刻从 Combat 回灌剩余冷却，避免马上白按一次。
            self._sync_teleport_cooldown(now)
            # 交出层的最后一帧请求还带 key_ttl 残留（COMBAT/EVENT/SAFETY 都高于 NAV），
            # 不清掉会压住刚恢复的 NAV 最多 0.3s，表现为交还后停顿一下才动。
            for layer in (COMBAT, EVENT, SAFETY):
                self._arbiter.clear_priority(layer)
            if not preserve_route:
                self._last_patrol_index = -1
                self._route_failures = 0
        if decision is not None and decision.safety_request is not None:
            # 不掌权的安全动作（吃药）：按 SAFETY 优先级单独提交，掌权者不变。
            self._arbiter.submit(decision.safety_request)
        if (
            self._buff_active
            and decision is not None
            and (
                decision.is_combat
                or decision.is_guard
                or decision.owner in ("Safety", "Event")
            )
        ):
            # 被打断不算续杯：短冷却后回安全窗口重试。
            self._cancel_buff(now, f"preempted_by_{decision.owner}")
        if decision is not None and decision.is_guard:
            self._combat_handover_walk_hold = False
            self._tick_guard(packet, world, decision, now, dt)
            return
        if decision is not None and decision.is_combat:
            self._combat_handover_walk_hold = False
            self._tick_combat(packet, world, decision, now)
            return
        if decision is not None and decision.owner in ("Safety", "Event"):
            self._tick_stop(packet, world, decision)
            return

        # T6.3 击退守卫：期间不判到达、不重规划；退出时再次重置导航瞬态。
        if self._knockback_hold:
            ready = self._knockback is None or self._knockback.ready(now, world)
            if not ready:
                self._arbiter.submit(KeyRequest((), NAV, 0.2))
                self._arbiter.tick()
                result = NavResult("KNOCKBACK", (), 0, 0, reason="knockback_guard")
                self._record(packet, world, result, priority=NAV)
                return
            pre_step = self._navigator.current_step()
            on_route_plat = (
                pre_step is not None
                and world.plat_id is not None
                and getattr(pre_step, "src_plat_id", None) is not None
                and int(pre_step.src_plat_id) == int(world.plat_id)
            )
            self._navigator.reset_transient_state_on_resume(now)
            self._sync_teleport_cooldown(now)
            self._last_patrol_index = -1
            self._route_failures = 0
            self._knockback_hold = False
            if on_route_plat:
                # 仍在当前路线步骤的出发平台（例如计划内下跳后落到该步落脚平台）：
                # 不按平台重锚回旧航点，保留当前航点由 Planner 从当前位置续规划，
                # 避免多段跨平台路线被击退打断时反复退回几个已走过的航点。
                self._log_once(
                    "knockback",
                    "keep_route",
                    INFO,
                    "knockback",
                    "击退结束仍在路线当前平台，保留航点续规划",
                )
            else:
                self._maybe_reanchor_after_drop(world, now, "knockback_end")
            self._log_once(
                "knockback",
                "release",
                INFO,
                "knockback",
                "击退守卫结束，重置导航瞬态并重新规划",
            )

        # T6.3 Buff：非掌权动作，仅在 Patrol 掌权且安全窗口内执行。
        if self._buff_active:
            self._tick_buff(now, packet, world)
            return
        if decision is not None and decision.buff is not None:
            self._start_buff(decision.buff, now)
            self._tick_buff(now, packet, world)
            return

        if self._navigator.plan is None:
            if not self._start_route(world, packet):
                return  # 关键：切换/跳过航点后立刻返回，禁止继续用空路线覆盖
        step = self._navigator.current_step()
        if route_combat_suspend and self._navigator.plan is not None:
            # 离台路线仍需等待战斗承诺结束：本帧 Combat 未掌权（漏检/交还）时
            # 暂停 Navigator 步进，避免在怪未清完时继续向绳/边缘移动或起跳。
            self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
            self._arbiter.tick()
            self._record(
                packet,
                world,
                NavResult(
                    self._navigator.state, (), 0, 0, reason="route_combat_suspend"
                ),
                priority=NAV,
            )
            return
        # Combat 刚以 no_target/out_of_range 轻微交还、且刚真实出过招 + 附近确有
        # 可攻击/近期闪白怪：短暂停住同平台 WALK 起跑/瞬移，给感知闪白恢复留窗口。
        if self._combat_handover_walk_hold:
            if self._walk_teleport_suppression_active(world, now, step):
                self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
                self._arbiter.tick()
                self._record(
                    packet,
                    world,
                    NavResult(
                        self._navigator.state, (), 0, 0,
                        reason="combat_handover_walk_hold",
                    ),
                    priority=NAV,
                )
                return
            self._combat_handover_walk_hold = False
        # 已存在底层的跨平台路线时，若刚出招/刚瞬移（目标可能闪白漏检），
        # 在真正离开当前平台前也先停住等待，等 Combat 重新接管或保护窗结束。
        leaves_platform = self._step_leaves_platform(world, step)
        if (
            leaves_platform
            and self._navigator.state in ("ALIGN", "SETTLE", "EXEC")
            and self._combat_platform_hold_active(world, now, step=step)
        ):
            self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
            self._arbiter.tick()
            self._record(
                packet,
                world,
                NavResult(self._navigator.state, (), 0, 0, reason="combat_hold_wait"),
                priority=NAV,
            )
            return
        self._update_walk_teleport_suppression(world, now, step)
        nav_world = self._predict_world_for_nav(snapshot, world, now)
        if self._nav_update_accepts_now():
            result = self._navigator.update(nav_world, dt, now=now)
        else:
            result = self._navigator.update(nav_world, dt)
        action_text = "" if step is None else step.action
        step_text = "-"
        if result.step_total:
            # done/finished 时 Navigator 返回 step_index == len(steps)，展示时夹到末步，
            # 避免日志出现 step=N+1/N 的越界显示。
            display_index = max(
                0, min(int(result.step_index), int(result.step_total) - 1)
            )
            step_text = f"{display_index + 1}/{result.step_total}"
        self._log_once(
            "nav_reason",
            f"{result.state}:{result.reason}:{action_text}",
            INFO,
            "nav",
            "导航状态切换",
            state=result.state,
            reason=result.reason,
            action=action_text,
            step=step_text,
        )
        if getattr(result, "finished", False):
            self._note_navigation_finished(now, world)
        if result.replan:
            self._log_once(
                "nav_replan",
                f"{result.reason}:{action_text}",
                WARN,
                "nav",
                "导航重规划",
                reason=result.reason,
                action=action_text,
                attempt=self._route_failures + 1,
            )
            # 失败边回写给规划器：同一条边连续失败会被加权绕行，否则永远重规划同一条路。
            # 站错平台的重新规划不算这条边失败（是被击退/掉落，不该给边加权）。
            if step is not None and self._planner is not None and result.reason != "off_src_platform":
                self._planner.note_failure(step)
            if result.reason == "teleport_failed":
                self._record_teleport_failure(step, world, now)
            if (
                step is not None
                and str(getattr(step, "action", "") or "") == "DOWN_JUMP"
                and result.reason
                in (
                    "step_timeout",
                    "down_jump_failed",
                    "down_jump_stalled",
                    "down_jump_missed",
                    "down_jump_off_platform",
                )
            ):
                self._record_down_jump_failure(step, world, now, result.reason)
            if self._safety is not None:
                self._safety.note_replan(now)
            if result.reason in _KNOCKBACK_REPLAN_EXEMPT_REASONS:
                grace = self._knockback_replan_grace_sec()
                if grace > 0.0:
                    self._knockback_exempt_until = max(
                        self._knockback_exempt_until, float(now) + grace
                    )
                    air_max = self._knockback_replan_air_max_sec()
                    if air_max > 0.0:
                        self._knockback_exempt_cap_until = max(
                            self._knockback_exempt_cap_until, float(now) + air_max
                        )
            self._navigator.set_plan(None)
            if result.reason == "off_src_platform":
                self._maybe_reanchor_after_drop(world, now, "off_src_platform")
            self._route_failures += 1
            self._waypoint_replans += 1
            if self._waypoint_replans > self._patrol.max_route_attempts:
                # 同一个航点反复失败：跳过它，避免「规划→撞墙→再规划」死循环。
                # 用航点级计数而非单边计数：多步路线可能每步都有 next_step 把
                # 单边失败计数清零，却在同一航点上永远走不到（跨图自动航点实测）。
                self._patrol.skip_unreachable("too_many_replans")
                self._route_failures = 0
                self._waypoint_replans = 0
                self.last_error = "route_failed"
            self._last_patrol_index = self._patrol.index
        elif step is not None and (result.reason == "next_step" or result.finished):
            # 最后一步走完（reason=done/finished）同样算这次边成功：
            # 我们的路线大多是「一步到底」，只认 next_step 会让失败计数永久残留，
            # 表现为「跳明明成功了，失败次数还在涨、边一直被加权」。
            if self._planner is not None:
                self._planner.note_success(step)
            # 路线已有步骤成功通过：清掉瞬移边连续失败计数与临时禁用，恢复正常边选择。
            self._clear_teleport_fail_guards()
            if self._safety is not None:
                self._safety.note_progress(now)
            self._route_failures = 0
            self._grab_runup_preempt_lock_token = None

        self._arbiter.tick()
        priority = (
            decision.safety_request.priority
            if decision is not None and decision.safety_request is not None
            else NAV
        )
        self._record(packet, world, result, priority=priority)

    def _maybe_autoclick_lie_detector(self, world, now: float) -> None:
        """测谎完成弹窗自动点“确认”。

        只在安全层配置启用、告警命中且当前没有外部租约时执行；点击走
        ``CommandArbiter.safety_click_at`` 唯一出口。弹窗消失（告警清空）后
        Safety 不再掌权，巡逻/打怪自动恢复。
        """
        safety = self._safety
        cfg = getattr(safety, "lie_autoclick", None) if safety is not None else None
        if not cfg or not cfg.get("enabled"):
            return
        name = str(cfg.get("alert", "lie_detector_done"))
        alerts = tuple(getattr(world, "alerts", ()) or ())
        if name not in alerts:
            self._lie_click_count = 0
            self._lie_last_click_at = 0.0
            self._lie_click_exhausted = False
            return
        if self._lie_click_exhausted:
            return
        if now - self._lie_last_click_at < float(cfg.get("click_cooldown_sec", 1.0)):
            return
        watcher = getattr(self._engine, "alerts", None)
        match = (
            watcher.match_of(name)
            if watcher is not None and hasattr(watcher, "match_of")
            else None
        )
        if match is None:
            return
        latest_frame = getattr(self._engine, "latest_frame", None)
        frame = latest_frame() if callable(latest_frame) else None
        if frame is None or getattr(frame, "size", 0) == 0:
            return
        height, width = frame.shape[:2]
        ox, oy = cfg.get("button_offset", (0, 0))
        origin_x, origin_y = cfg.get("frame_origin", (0, 0))
        screen_w, screen_h = cfg.get("screen_size", (width, height))
        geometry = self.capture_geometry()
        if geometry is not None:
            origin = geometry.get("frame_origin") or geometry.get("origin")
            screen = geometry.get("screen_size")
            if origin is not None and len(origin) >= 2:
                origin_x, origin_y = int(origin[0]), int(origin[1])
            if screen is not None and len(screen) >= 2:
                screen_w, screen_h = int(screen[0]), int(screen[1])
        px = int(match[0]) + int(ox) + int(origin_x)
        py = int(match[1]) + int(oy) + int(origin_y)
        if screen_w <= 1 or screen_h <= 1 or not (0 <= px < screen_w and 0 <= py < screen_h):
            return
        abs_x = int(round(px / (screen_w - 1) * 4095))
        abs_y = int(round(py / (screen_h - 1) * 4095))
        if not self._arbiter.safety_click_at(
            abs_x,
            abs_y,
            str(cfg.get("button", "left")),
            int(cfg.get("click_count", 1)),
        ):
            return
        self._lie_click_count += 1
        self._lie_last_click_at = now
        if self._lie_click_count >= int(cfg.get("max_clicks", 5)):
            self._lie_click_exhausted = True
            self.last_alarm = "lie_detector:autoclick_exhausted"
            self.alarms.append(self.last_alarm)
            self.alarms = self.alarms[-20:]
            print("[warn] lie_detector autoclick: max clicks reached")

    def _guard_platform_bounds(self, plat_id: int):
        """守卫规避查询当前平台横向边界；无拓扑/无图时返回 None（按无边界处理）。"""
        engine = self._engine
        topology = getattr(engine, "topology", None)
        if not callable(topology):
            return None
        map_id = getattr(self, "_engine_map_id", None)
        if map_id is None:
            map_id = getattr(engine, "map_id", None)
        platform_map = topology(map_id) if map_id is not None else None
        if platform_map is None:
            return None
        platform = platform_map.platform(int(plat_id))
        if platform is None:
            return None
        return (platform.x_min, platform.x_max)

    def _current_platform_map(self, world=None):
        engine = self._engine
        topology = getattr(engine, "topology", None)
        map_id = getattr(self, "_engine_map_id", None)
        if map_id is None:
            map_id = getattr(engine, "map_id", None)
        if map_id is None and world is not None:
            map_id = getattr(world, "map_id", None)
        if callable(topology):
            try:
                return topology(map_id)
            except Exception:
                return None
        return getattr(engine, "topology_map", None)

    def _guard_rope_config(self) -> dict:
        handler = self._guard_handler
        if handler is None:
            return {}
        cfg = getattr(handler, "rope_evade", None)
        if isinstance(cfg, dict) and cfg:
            return dict(cfg)
        profile = getattr(handler, "profile", None)
        if isinstance(profile, dict):
            return dict(profile.get("rope_evade") or {})
        return {}

    def _warn_no_safe_rope(self, world, *, mode: str, requested) -> None:
        map_id = getattr(self, "_engine_map_id", None)
        if map_id is None:
            map_id = getattr(world, "map_id", None)
        warn_key = str(map_id)
        if self._guard_rope_warned_map == warn_key:
            return
        self._guard_rope_warned_map = warn_key
        _LOG.log_event(
            WARN,
            "guard",
            "当前地图无可用安全绳，降级水平避险/换平台",
            map_id=map_id,
            rope_mode=mode,
            rope_id=requested,
        )

    def _resolve_safe_rope(self, world, guard=None):
        """按拓扑与配置选择安全绳；manual 不存在时回退 auto，无可用绳返回 None。"""
        cfg = self._guard_rope_config()
        if not bool(cfg.get("enabled", False)):
            return None
        platform_map = self._current_platform_map(world)
        ropes = tuple(getattr(platform_map, "ropes", ()) or ())
        mode = str(cfg.get("rope_mode", "auto") or "auto").strip().lower()
        requested = cfg.get("rope_id")
        if not ropes:
            self._guard_safe_rope_id = None
            self._warn_no_safe_rope(world, mode=mode, requested=requested)
            return None
        if mode == "manual" and requested is not None:
            try:
                wanted = int(requested)
            except (TypeError, ValueError):
                wanted = -1
            for rope in ropes:
                if int(getattr(rope, "rope_id", -1)) == wanted:
                    self._guard_safe_rope_id = wanted
                    return rope
            # manual rope 不在当前拓扑：回退 auto，不直接失效。
        try:
            world_wx = float(getattr(world, "wx", 0.0) or 0.0)
            world_wy = float(getattr(world, "wy", 0.0) or 0.0)
        except (TypeError, ValueError):
            world_wx = 0.0
            world_wy = 0.0
        guard_wx = world_wx
        safe_min = 160.0
        target = getattr(guard, "target", None) if guard is not None else None
        if isinstance(target, dict):
            try:
                guard_wx = float(target.get("world_x", world_wx))
            except (TypeError, ValueError):
                guard_wx = world_wx
            try:
                safe_min = float(target.get("safe_dist_px", 160.0) or 160.0)
            except (TypeError, ValueError):
                safe_min = 160.0
        eligible = []
        for rope in ropes:
            try:
                y_top = float(getattr(rope, "y_top", 0.0))
                y_bottom = float(getattr(rope, "y_bottom", 0.0))
            except (TypeError, ValueError):
                continue
            if abs(y_bottom - y_top) < _SAFE_ROPE_MIN_LENGTH_PX:
                continue
            eligible.append(rope)
        non_ladders = [
            rope for rope in eligible if not bool(getattr(rope, "is_ladder", False))
        ]
        if non_ladders:
            eligible = non_ladders
        if not eligible:
            self._guard_safe_rope_id = None
            self._warn_no_safe_rope(world, mode=mode, requested=requested)
            return None
        scored = []
        for rope in eligible:
            try:
                rope_x = float(getattr(rope, "x", 0.0))
                y_top = float(getattr(rope, "y_top", 0.0))
                y_bottom = float(getattr(rope, "y_bottom", 0.0))
            except (TypeError, ValueError):
                continue
            lo, hi = (y_top, y_bottom) if y_top <= y_bottom else (y_bottom, y_top)
            vertical_gap = (
                0.0
                if lo <= world_wy <= hi
                else min(abs(world_wy - lo), abs(world_wy - hi))
            )
            access_cost = abs(rope_x - world_wx) + vertical_gap * 0.25
            guard_distance = abs(rope_x - guard_wx)
            guard_penalty = max(0.0, safe_min - guard_distance) * 3.0
            length = max(0.0, hi - lo)
            score = access_cost + guard_penalty - min(length, 600.0) * 0.05
            scored.append((score, int(getattr(rope, "rope_id", 0)), rope))
        if not scored:
            self._guard_safe_rope_id = None
            self._warn_no_safe_rope(world, mode=mode, requested=requested)
            return None
        scored.sort(key=lambda item: (item[0], item[1]))
        chosen = scored[0][2]
        self._guard_safe_rope_id = int(getattr(chosen, "rope_id", 0))
        return chosen

    def _rope_target_y(self, rope, y_pct: float) -> float:
        y_top = float(rope.y_top)
        y_bottom = float(rope.y_bottom)
        if y_bottom < y_top:
            y_top, y_bottom = y_bottom, y_top
        pct = min(95.0, max(5.0, float(y_pct)))
        target_y = y_top + (y_bottom - y_top) * (pct / 100.0)
        low = y_top + 4.0
        high = y_bottom - 4.0
        if high < low:
            return (y_top + y_bottom) * 0.5
        return min(max(target_y, low), high)

    def _plan_guard_rope_route(self, world: WorldState, guard, rope, target_y: float):
        planner = self._planner or self._planner_for(self._engine_map_id or 0)
        if planner is None or rope is None:
            return None
        rope_x = float(rope.x)
        for ty in (float(target_y), float(rope.y_top), float(rope.y_bottom)):
            try:
                plan = planner.plan(world, (rope_x, ty))
            except Exception:
                continue
            if plan is not None and getattr(plan, "steps", None):
                return plan
        return None

    def _reset_guard_rope_state(self, *, clear_plan: bool = False) -> None:
        self._guard_rope_evading = False
        self._guard_rope_hold = False
        self._guard_safe_rope_id = None
        self._guard_rope_target_y = None
        if clear_plan or self._guard_route_kind == "rope_evade":
            if self._guard_route_active or self._guard_route_kind:
                self._guard_route_active = False
                self._guard_route_kind = ""
                try:
                    self._navigator.set_plan(None)
                except Exception:
                    pass

    def _wire_guard_confirm_provider(self) -> None:
        """把 GuardHandler 的已确认 guard_key 只读列表接到视觉层模板漏检保持。"""
        vision = None
        try:
            vision = getattr(self._engine, "vision", None)
        except Exception:
            vision = None
        setter = getattr(vision, "set_confirmed_guard_provider", None)
        if not callable(setter):
            return
        handler = self._guard_handler
        provider = (
            getattr(handler, "confirmed_guard_keys", None)
            if handler is not None
            else None
        )
        setter(provider if callable(provider) else None)

    def _guard_kill_hold_sec(self) -> float:
        handler = self._guard_handler
        profile = getattr(handler, "profile", None) if handler is not None else None
        if isinstance(profile, dict):
            try:
                return max(0.0, float(profile.get("kill_hold_sec", 1.0)))
            except (TypeError, ValueError):
                return 1.0
        return 1.0

    def _reset_guard_runtime_state(self, *, clear_plan: bool = True) -> None:
        self._clear_guard_route()
        self._reset_guard_rope_state(clear_plan=clear_plan)
        self._guard_escape_retry_until = 0.0
        self._guard_chase_replan_until = 0.0
        self._guard_kill_hold_until = 0.0
        self._guard_last_state = None
        self._guard_nav_resume_pending = False

    def _clear_guard_route(self) -> None:
        if self._guard_route_active or self._guard_route_kind:
            self._guard_route_active = False
            self._guard_route_kind = ""
            self._navigator.set_plan(None)

    def _tick_guard(
        self, packet, world: WorldState, decision, now: float, dt: float
    ) -> None:
        """Guard 掌权：高优击杀复用 Combat 请求，规避/暂停/清场由守卫状态机出键。

        守卫不读写导航 `_step_preempt_elapsed` 预算；安全吃药请求仍以 SAFETY
        优先级同时提交，Override 租约则在本函数之前已整段短路。
        """
        guard = getattr(decision, "guard", None)
        if guard is None:
            self._arbiter.submit(KeyRequest((), COMBAT, self._navigator_ttl()))
            self._arbiter.tick()
            return
        workflow_cfg = self._active_clear_workflow_config()
        workflow_on = bool(workflow_cfg.get("enabled", False))
        guard_key = str(getattr(guard, "guard_key", "") or "")
        guard_target = getattr(guard, "target", None)
        track_id = 0
        if isinstance(guard_target, dict):
            try:
                track_id = int(guard_target.get("track_id", 0) or 0)
            except (TypeError, ValueError):
                track_id = 0
        rule_steps = (
            self._guard_clear_steps_for(guard_key) if guard_key else []
        )
        flow_active = bool(
            self._active_clear is not None
            and self._active_clear.get("mode")
            in ("workflow", "steps", "closing")
        )
        if flow_active:
            self._pump_active_clear(
                now, world=world, frame=getattr(self, "_current_frame", None)
            )
            if self._active_clear is not None:
                try:
                    self._arbiter.clear_priority(COMBAT)
                    if decision.safety_request is not None:
                        self._arbiter.submit(decision.safety_request)
                    self._arbiter.tick()
                except Exception:
                    pass
                return
        if guard_key and (rule_steps or workflow_on):
            done_fn = getattr(
                self._guard_handler, "is_active_clear_done", None
            )
            already_done = False
            if callable(done_fn):
                try:
                    already_done = bool(done_fn(guard_key, track_id))
                except Exception:
                    already_done = False
            if not already_done and self._maybe_auto_start_active_clear(
                now, guard_key=guard_key, track_id=track_id
            ):
                self._pump_active_clear(
                    now,
                    world=world,
                    frame=getattr(self, "_current_frame", None),
                )
                active_now = self._active_clear
                if active_now is not None and active_now.get("mode") in (
                    "workflow",
                    "steps",
                    "closing",
                ):
                    try:
                        self._arbiter.clear_priority(COMBAT)
                        if decision.safety_request is not None:
                            self._arbiter.submit(decision.safety_request)
                        self._arbiter.tick()
                    except Exception:
                        pass
                    return
        elif str(getattr(guard, "reason", "") or "").startswith("engage:"):
            if self._maybe_auto_start_active_clear(
                now, guard_key=guard_key, track_id=track_id
            ):
                self._pump_active_clear(
                    now, world=world, frame=getattr(self, "_current_frame", None)
                )
                active_now = self._active_clear
                if active_now is not None and active_now.get("mode") in (
                    "workflow",
                    "steps",
                    "closing",
                ):
                    try:
                        self._arbiter.clear_priority(COMBAT)
                        if decision.safety_request is not None:
                            self._arbiter.submit(decision.safety_request)
                        self._arbiter.tick()
                    except Exception:
                        pass
                    return
        state_name = getattr(guard.state, "value", str(guard.state))
        combat_decision = decision.combat
        guard_state_now = getattr(guard, "state", None)
        prev_guard_state = getattr(self, "_guard_last_state", None)
        self._guard_last_state = guard_state_now
        guard_nav_state = guard_state_now in (
            GuardState.ENGAGING_KILL,
            GuardState.CLEARING,
        )
        grounded_now = self._guard_grounded(world)
        # 守卫在爬绳/起跳途中刚接管时，Combat 的 not_grounded 会让两方都只发空键，
        # 把角色冻在绳上直到守卫超时。仅对此轮接管首次落地前的未完成步骤继续
        # 推进 Navigator，避免落地后被打飞时又去续跑旧的陈旧路线。
        if not guard_nav_state:
            self._guard_nav_resume_pending = False
        elif grounded_now:
            self._guard_nav_resume_pending = False
        elif (
            prev_guard_state
            not in (GuardState.ENGAGING_KILL, GuardState.CLEARING)
            and self._guard_navigation_in_progress(world)
        ):
            self._guard_nav_resume_pending = True
        if (
            guard_nav_state
            and not self._guard_route_active
            and not grounded_now
            and bool(getattr(self, "_guard_nav_resume_pending", False))
            and self._guard_navigation_in_progress(world)
        ):
            self._arbiter.clear_priority(COMBAT)
            if self._tick_guard_continue_navigation(
                packet, world, guard, now, dt
            ):
                return
        if guard_state_now == GuardState.ENGAGING_KILL and combat_decision is not None:
            reason_text = str(getattr(combat_decision, "reason", "") or "")
            if (
                getattr(combat_decision, "skill", None)
                or reason_text.startswith("cast:")
                or reason_text == "cast_lock"
            ):
                # 刚出招后给短暂原地击杀保持窗，避免 cast_lock 结束遇闪白立刻切追击。
                self._guard_kill_hold_until = max(
                    float(getattr(self, "_guard_kill_hold_until", 0.0) or 0.0),
                    float(now) + self._guard_kill_hold_sec(),
                )
        guard_kill_hold = bool(
            guard_state_now == GuardState.ENGAGING_KILL
            and float(now) < float(getattr(self, "_guard_kill_hold_until", 0.0) or 0.0) - 1e-9
        )
        rope_cfg = self._guard_rope_config()
        rope_enabled = bool(rope_cfg.get("enabled", False))
        guard_rope_active = bool(
            rope_enabled
            and (
                bool(getattr(guard, "need_rope_evade", False))
                or (
                    guard.state == GuardState.CLEARING
                    and self._guard_rope_evading
                )
            )
        )
        if guard_rope_active:
            safe_rope = self._resolve_safe_rope(world, guard)
            if safe_rope is not None:
                self._arbiter.clear_priority(COMBAT)
                if self._tick_guard_reposition(
                    packet,
                    world,
                    guard,
                    now,
                    dt,
                    kind="rope_evade",
                    rope=safe_rope,
                ):
                    return
            else:
                if self._guard_route_kind == "rope_evade":
                    self._clear_guard_route()
                self._reset_guard_rope_state()
        elif self._guard_rope_evading or self._guard_route_kind == "rope_evade":
            self._reset_guard_rope_state(clear_plan=True)
        keep_evade_route = bool(
            guard.state == GuardState.EVADING and guard.need_reposition
        )
        chase_grounded = self._guard_grounded(world)
        chase_target_valid = (
            bool(guard.target.get("position_valid", True))
            if isinstance(guard.target, dict)
            else True
        )
        nav_launch_fn = getattr(self._navigator, "launch_in_progress", None)
        nav_launching = bool(callable(nav_launch_fn) and nav_launch_fn())
        nav_state_now = str(getattr(self._navigator, "state", "") or "")
        chase_route_midair = bool(
            self._guard_route_active
            and self._guard_route_kind == "chase"
            and (
                not chase_grounded
                or nav_launching
                or nav_state_now == CRESTING
            )
        )
        keep_chase_route = bool(
            guard.state == GuardState.ENGAGING_KILL
            and (
                # 已生成的跨平台追击路线在跳跃/下跳/落地途中不得因单帧
                # not_grounded 或目标暂失被清空，否则反复重规划导致原地停顿。
                chase_route_midair
                or (
                    combat_decision is not None
                    and not combat_decision.active
                    and guard.target is not None
                    and chase_target_valid
                    and chase_grounded
                    and not guard_kill_hold
                )
            )
        )
        if guard_kill_hold and not guard.target:
            keep_chase_route = False
        if guard_kill_hold and guard.state == GuardState.ENGAGING_KILL:
            self._log_once(
                "guard_kill_hold",
                f"{guard_key}:{str(getattr(combat_decision, 'reason', '') or '-')}",
                INFO,
                "guard",
                "守卫击杀原地保持，暂缓跨平台追击",
                guard_key=guard_key or "-",
                reason=str(
                    getattr(combat_decision, "reason", "") or "-"
                ),
                remaining_sec=round(
                    max(
                        0.0,
                        float(getattr(self, "_guard_kill_hold_until", 0.0) or 0.0)
                        - float(now),
                    ),
                    2,
                ),
            )
        if not (keep_evade_route or keep_chase_route):
            self._clear_guard_route()
        if keep_evade_route:
            self._arbiter.clear_priority(COMBAT)
            if self._tick_guard_reposition(
                packet, world, guard, now, dt, kind="evade"
            ):
                return
        if keep_chase_route:
            # 清掉上一帧 COMBAT 残留请求，避免压住临时路线的 NAV 发键。
            self._arbiter.clear_priority(COMBAT)
            if self._tick_guard_reposition(
                packet, world, guard, now, dt, kind="chase"
            ):
                return
        request = decision.request
        if guard.state == GuardState.ENGAGING_KILL and combat_decision is not None:
            if request is None:
                request = KeyRequest(
                    keys=(), priority=COMBAT, ttl=self._navigator_ttl()
                )
            self._arbiter.submit(request)
            self._arbiter.tick()
            safety_obj = getattr(self, "_safety", None)
            if combat_decision.skill and safety_obj is not None:
                safety_obj.note_combat(now)
            if combat_decision.skill and getattr(self, "_navigator", None) is not None:
                brain_combat = getattr(
                    getattr(getattr(self, "_brain", None), "combat", None),
                    "attack_recovery_sec",
                    0.0,
                )
                try:
                    recovery = float(brain_combat or 0.0)
                except (TypeError, ValueError):
                    recovery = 0.0
                if recovery > 0.0:
                    self._navigator.block_jumps_for(recovery)
            result = NavResult(
                "GUARD", tuple(request.keys), 0, 0, reason=decision.reason
            )
            self.last_combat_reason = decision.reason
            self._trace_combat(decision, world, now)
            priority = (
                decision.safety_request.priority
                if decision.safety_request is not None
                else COMBAT
            )
            self._record(packet, world, result, priority=priority)
            return
        keys = tuple(getattr(guard, "keys", ()) or ())
        request = KeyRequest(keys=keys, priority=COMBAT, ttl=self._navigator_ttl())
        self._arbiter.submit(request)
        self._arbiter.tick()
        result = NavResult("GUARD", keys, 0, 0, reason=decision.reason)
        priority = (
            decision.safety_request.priority
            if decision.safety_request is not None
            else COMBAT
        )
        self._record(packet, world, result, priority=priority)
        self._log_once(
            "guard_state",
            f"{state_name}:{guard.guard_key}:{guard.reason}",
            INFO,
            "guard",
            "守卫处置状态",
            state=state_name,
            guard_key=guard.guard_key or "-",
            display_name=guard.display_name or "-",
            strategy=guard.strategy or "-",
            prefer_skill_mode=guard.prefer_skill_mode or "-",
            keys=",".join(keys) or "-",
            need_reposition=bool(guard.need_reposition),
            timed_out=bool(guard.timed_out),
            elapsed=round(float(guard.elapsed_sec or 0.0), 2),
        )

    def _tick_guard_rope_on_rope(
        self,
        packet,
        world: WorldState,
        guard,
        now: float,
        rope_id: int,
        target_y: float,
    ) -> bool:
        """已在目标安全绳上：按 up/down 爬到 Y%，到位空键保持不松脱。"""
        del guard, now
        delta_y = float(world.wy) - float(target_y)
        if abs(delta_y) > 10.0:
            self._guard_rope_hold = False
            direction = "up" if delta_y > 0.0 else "down"
            self._arbiter.clear_priority(COMBAT)
            self._arbiter.submit(
                KeyRequest(
                    (direction,),
                    COMBAT,
                    max(0.08, float(self._navigator_ttl())),
                )
            )
            self._arbiter.tick()
            result = NavResult(
                "GUARD", (direction,), 0, 0, reason="guard_rope_climb"
            )
            self._record(packet, world, result, priority=COMBAT)
            self._log_once(
                "guard_rope_action",
                f"climb:{direction}:{rope_id}:{round(target_y, 1)}",
                INFO,
                "guard",
                "守卫挂绳爬向目标Y",
                rope_id=rope_id,
                direction=direction,
                target_y=round(target_y, 1),
                wy=round(float(world.wy), 1),
            )
            return True
        self._guard_rope_hold = True
        self._arbiter.clear_priority(COMBAT)
        self._arbiter.submit(
            KeyRequest((), COMBAT, max(0.08, float(self._navigator_ttl())))
        )
        self._arbiter.tick()
        result = NavResult("GUARD", (), 0, 0, reason="guard_rope_hold")
        self._record(packet, world, result, priority=COMBAT)
        self._log_once(
            "guard_rope_action",
            f"hold:{rope_id}:{round(target_y, 1)}",
            INFO,
            "guard",
            "守卫挂绳保持",
            rope_id=rope_id,
            target_y=round(target_y, 1),
            wy=round(float(world.wy), 1),
        )
        return True

    def _guard_grounded(self, world: WorldState) -> bool:
        """角色是否站稳且不在击退保持中；与 Combat 站姿门禁同口径。"""
        if getattr(world, "plat_id", None) is None:
            return False
        if getattr(world, "rope_id", None) is not None:
            return False
        if bool(getattr(self, "_knockback_hold", False)):
            return False
        combat_obj = getattr(getattr(self, "_brain", None), "combat", None)
        try:
            stand_vy = float(
                getattr(combat_obj, "stand_max_vy_px", 40.0)
                if combat_obj is not None
                else 40.0
            )
        except (TypeError, ValueError):
            stand_vy = 40.0
        try:
            vy = abs(float(getattr(world, "vy", 0.0) or 0.0))
        except (TypeError, ValueError):
            vy = 0.0
        return vy <= stand_vy + 1e-9

    def _guard_navigation_in_progress(self, world: WorldState) -> bool:
        """Navigator 是否仍有未完成的跨层/空中步骤（攀爬、抓绳、跳跃等）。"""
        del world
        nav = self._navigator
        if getattr(nav, "plan", None) is None:
            return False
        getter = getattr(nav, "current_step", None)
        step = getter() if callable(getter) else None
        action = str(getattr(step, "action", "") or "")
        return action in _NAV_BUSY_ACTIONS

    def _tick_guard_continue_navigation(
        self, packet, world: WorldState, guard, now: float, dt: float
    ) -> bool:
        """守卫接管到非地面步骤时继续推进 Navigator，直到落地/离开绳索。"""
        del guard
        nav = self._navigator
        if getattr(nav, "plan", None) is None:
            return False
        if self._nav_update_accepts_now():
            result = nav.update(world, dt, now=now)
        else:
            result = nav.update(world, dt)
        self._arbiter.tick()
        self._record(packet, world, result, priority=NAV)
        if getattr(result, "replan", False) or getattr(result, "finished", False):
            self._guard_route_active = False
            self._guard_route_kind = ""
            nav.set_plan(None)
        return True

    def _tick_guard_reposition(
        self,
        packet,
        world: WorldState,
        guard,
        now: float,
        dt: float,
        *,
        kind: str = "evade",
        rope=None,
    ) -> bool:
        """守卫规避/挂绳/跨平台追击：请求 planner 生成临时路线并由 Navigator 执行。"""
        nav = self._navigator
        if kind == "rope_evade":
            safe_rope = rope if rope is not None else self._resolve_safe_rope(world, guard)
            if safe_rope is None:
                self._reset_guard_rope_state()
                return False
            rope_id = int(getattr(safe_rope, "rope_id", 0))
            self._guard_safe_rope_id = rope_id
            y_pct = float(self._guard_rope_config().get("y_pct", 75.0))
            target_y = self._rope_target_y(safe_rope, y_pct)
            self._guard_rope_target_y = target_y
            if self._knockback_hold:
                self._knockback_hold = False
                if self._knockback is not None:
                    self._knockback.reset()
            on_safe_rope = (
                getattr(world, "rope_id", None) is not None
                and int(getattr(world, "rope_id")) == rope_id
            )
            if on_safe_rope:
                if self._guard_route_active or self._guard_route_kind:
                    self._guard_route_active = False
                    self._guard_route_kind = ""
                    nav.set_plan(None)
                self._guard_rope_evading = True
                return self._tick_guard_rope_on_rope(
                    packet, world, guard, now, rope_id, target_y
                )
            self._guard_rope_hold = False
            if not self._guard_route_active or self._guard_route_kind != kind:
                if float(now) < float(self._guard_escape_retry_until):
                    return False
                if self._guard_route_active:
                    self._clear_guard_route()
                plan = self._plan_guard_rope_route(world, guard, safe_rope, target_y)
                if plan is None or not getattr(plan, "steps", None):
                    self._guard_escape_retry_until = float(now) + 1.0
                    self._guard_rope_evading = False
                    return False
                nav.set_plan(plan)
                self._guard_route_active = True
                self._guard_route_kind = kind
                self._guard_rope_evading = True
                _LOG.log_event(
                    INFO,
                    "guard",
                    "守卫挂绳避险请求临时路线",
                    guard_key=guard.guard_key or "-",
                    rope_id=rope_id,
                    y_pct=y_pct,
                    target_y=round(target_y, 1),
                    steps=len(plan.steps),
                    first_action=str(plan.steps[0].action),
                )
            if getattr(nav, "plan", None) is None:
                self._guard_route_active = False
                self._guard_route_kind = ""
                return False
            if self._nav_update_accepts_now():
                result = nav.update(world, dt, now=now)
            else:
                result = nav.update(world, dt)
            self._arbiter.tick()
            self._record(packet, world, result, priority=NAV)
            if getattr(result, "replan", False) or getattr(result, "finished", False):
                self._guard_route_active = False
                self._guard_route_kind = ""
                nav.set_plan(None)
            return True
        if not self._guard_route_active or self._guard_route_kind != kind:
            if float(now) < float(self._guard_escape_retry_until):
                return False
            if kind == "chase":
                if not self._guard_grounded(world):
                    # 击退/浮空瞬间不重复请求跨平台追击，等落地后再规划。
                    self._guard_chase_replan_until = max(
                        float(getattr(self, "_guard_chase_replan_until", 0.0) or 0.0),
                        float(now) + 0.5,
                    )
                    return False
                if float(now) < float(
                    getattr(self, "_guard_chase_replan_until", 0.0) or 0.0
                ) - 1e-9:
                    return False
            if self._guard_route_active:
                self._clear_guard_route()
            if kind == "chase":
                plan = self._plan_guard_chase_route(world, guard)
                event_text = "守卫跨平台追击请求临时路线"
            else:
                plan = self._plan_guard_escape_route(world, guard)
                event_text = "守卫规避请求临时换平台"
            if plan is None or not getattr(plan, "steps", None):
                self._guard_escape_retry_until = float(now) + 1.0
                return False
            nav.set_plan(plan)
            self._guard_route_active = True
            self._guard_route_kind = kind
            if kind == "chase":
                # 临时路线瞬完/下一帧重新进入时至少间隔 0.5s，避免日志与规划抖动刷屏。
                self._guard_chase_replan_until = max(
                    float(getattr(self, "_guard_chase_replan_until", 0.0) or 0.0),
                    float(now) + 0.5,
                )
            _LOG.log_event(
                INFO,
                "guard",
                event_text,
                guard_key=guard.guard_key or "-",
                steps=len(plan.steps),
                first_action=str(plan.steps[0].action),
            )
        if getattr(nav, "plan", None) is None:
            self._guard_route_active = False
            self._guard_route_kind = ""
            return False
        if self._nav_update_accepts_now():
            result = nav.update(world, dt, now=now)
        else:
            result = nav.update(world, dt)
        self._arbiter.tick()
        self._record(packet, world, result, priority=NAV)
        if getattr(result, "replan", False) or getattr(result, "finished", False):
            self._guard_route_active = False
            self._guard_route_kind = ""
            nav.set_plan(None)
        return True

    def _plan_guard_chase_route(self, world: WorldState, guard):
        """高优击杀但 Combat 够不到（异层/被阻挡）：用 planner 临时路线走跳爬/瞬移追击。"""
        planner = self._planner or self._planner_for(self._engine_map_id or 0)
        target = getattr(guard, "target", None)
        if planner is None or not isinstance(target, dict):
            return None
        if target.get("position_valid") is False:
            return None
        try:
            tx = float(target["world_x"])
            ty = float(target["world_y"])
        except (KeyError, TypeError, ValueError):
            return None
        try:
            plan = planner.plan(world, (tx, ty))
        except Exception:
            plan = None
        if plan is not None and getattr(plan, "steps", None):
            return plan
        # 守卫框中心换算/精灵高度误差可能让目标 Y 略偏离平台表面；精确 plan 无目标时
        # 回退到水平范围内垂直最近的平台，再走 plan_to_plat 追击，避免原地空等。
        compiled = getattr(planner, "compiled", None)
        main_platforms = getattr(compiled, "main_platforms", None)
        if not callable(main_platforms):
            return None
        best = None
        for platform in main_platforms():
            try:
                px_min = float(platform.x_min)
                px_max = float(platform.x_max)
            except (TypeError, ValueError):
                continue
            if not (px_min - 24.0 <= tx <= px_max + 24.0):
                continue
            try:
                clamped_x = min(max(tx, px_min), px_max)
                delta = abs(float(platform.surface_y_at(clamped_x)) - ty)
            except (TypeError, ValueError):
                continue
            if best is None or delta < best[0]:
                best = (delta, int(platform.plat_id))
        if best is None or best[0] > 160.0:
            return None
        try:
            fallback = planner.plan_to_plat(world, best[1], tx)
        except Exception:
            return None
        return fallback if fallback is not None and getattr(fallback, "steps", None) else None

    def _plan_guard_escape_route(self, world: WorldState, guard):
        """选择离守卫较远/易到达的其它主平台，交给 PathPlanner 出临时路线。"""
        planner = self._planner or self._planner_for(self._engine_map_id or 0)
        if planner is None or world.plat_id is None:
            return None
        compiled = getattr(planner, "compiled", None)
        platforms = getattr(compiled, "platforms", ()) if compiled is not None else ()
        try:
            guard_wx = float((guard.target or {}).get("world_x", world.wx))
        except (TypeError, ValueError):
            guard_wx = float(world.wx)
        candidates = []
        for platform in platforms:
            if not getattr(platform, "is_main", False):
                continue
            if int(platform.plat_id) == int(world.plat_id):
                continue
            center_x = (float(platform.x_min) + float(platform.x_max)) * 0.5
            center_y = (float(platform.y_min) + float(platform.y_max)) * 0.5
            score = (
                abs(center_x - guard_wx) * 0.5
                + abs(center_y - float(world.wy))
                + abs(center_x - float(world.wx)) * 0.2
            )
            candidates.append((score, platform))
        candidates.sort(key=lambda item: (item[0], int(item[1].plat_id)))
        for _score, platform in candidates[:6]:
            try:
                plan = planner.plan_to_plat(world, int(platform.plat_id))
            except Exception:
                continue
            if plan is not None and getattr(plan, "steps", None):
                return plan
        return None

    def _tick_combat(self, packet, world: WorldState, decision, now: float) -> None:
        """Combat 掌权：只提交 COMBAT 优先级的 KeyRequest，不驱动 Navigator。

        关键：**每帧都必须提交**，哪怕本帧没有任何键位。
        Arbitration 按优先级取值，若 Combat 在 CAST_LOCK 期间不提交，
        arbiter 里上一帧 NAV 的请求（ttl ≤0.2s）仍会生效，角色会在前摇中继续走动。
        提交空键的 COMBAT 请求可把 NAV 压住并保持全松。
        """
        ttl = self._navigator_ttl()
        request = decision.request
        if request is None:
            request = KeyRequest(keys=(), priority=COMBAT, ttl=ttl)
        self._arbiter.submit(request)
        self._arbiter.tick()
        combat = decision.combat
        if combat is not None and combat.skill and self._safety is not None:
            # 收益兜底：没有 EXP OCR 时，用「确实放出了技能」作为弱活动信号。
            # 注意技能名在 CombatDecision 上，BrainDecision 本身没有 skill 字段。
            self._safety.note_combat(now)
        if str(decision.reason).startswith("combat:cast:") and self._navigator is not None:
            # 出招后摇内禁止起跳/抓绳：起跳键会被攻击动画吞掉，导致还站在原台却按了方向键掉下层。
            brain_combat = getattr(getattr(self._brain, "combat", None), "attack_recovery_sec", 0.0)
            try:
                recovery = float(brain_combat or 0.0)
            except (TypeError, ValueError):
                recovery = 0.0
            if recovery > 0.0:
                self._navigator.block_jumps_for(recovery)
        result = NavResult("COMBAT", tuple(request.keys), 0, 0, reason=decision.reason)
        self.last_combat_reason = decision.reason
        self._trace_combat(decision, world, now)
        priority = (
            decision.safety_request.priority if decision.safety_request is not None else COMBAT
        )
        self._record(packet, world, result, priority=priority)

    def _trace_combat(self, decision, world: WorldState, now: float) -> None:
        """战斗决策变化写 ``logs/combat_trace.log``（排查空打/不转身用）。

        只在 reason 变化或每 1s 写一行心跳，记录：决策原因、实际按下的键、最近一只
        可攻击怪的 ``dx/dy/side`` 与「判定时用的角色朝向」，足以判断是不是朝向判据出错。
        """
        if decision.reason == self._combat_trace_reason and now - self._combat_trace_at < 1.0:
            return
        self._combat_trace_reason = decision.reason
        self._combat_trace_at = now
        monsters = [item for item in (world.monsters or ()) if item.get("attackable")]
        # 关键：要记的是 Combat 真正选中的那只（decision.combat.target_track_id），
        # 不是「最近的怪」——两者经常不是同一只，按最近怪排错会误判成朝向出错。
        track_id = 0
        if decision.combat is not None:
            track_id = int(getattr(decision.combat, "target_track_id", 0) or 0)
        chosen = None
        for item in world.monsters or ():
            if int(item.get("track_id", 0) or 0) == track_id:
                chosen = item
                break
        detail = f"none attackable={len(monsters)}"
        if chosen is not None:
            detail = (
                f"#{chosen.get('track_id')} {chosen.get('name')}"
                f" dx={float(chosen.get('dx', 0.0)):.0f}"
                f" dy={float(chosen.get('dy', 0.0)):.0f}"
                f" side={chosen.get('side')} facing={chosen.get('facing')}"
                f" attackable={chosen.get('attackable')} attackable_count={len(monsters)}"
            )
        keys = tuple(decision.request.keys) if decision.request is not None else ()
        # 时间戳只用墙钟：perf_counter 的小数部分与 strftime 的秒数不同源，混用会出现
        # 「同一秒里毫秒倒退」的假象（上一版日志就是这样）。
        stamp = time.time()
        line = (
            f"{time.strftime('%H:%M:%S', time.localtime(stamp))}"
            f".{int((stamp % 1) * 1000):03d}"
            f" reason={decision.reason} keys={keys} target={detail}\n"
        )
        try:
            self._combat_trace_path.parent.mkdir(parents=True, exist_ok=True)
            if (
                self._combat_trace_path.exists()
                and self._combat_trace_path.stat().st_size > 4_000_000
            ):
                self._combat_trace_path.write_text("", encoding="utf-8")
            with self._combat_trace_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError:
            pass

    def _trace_player(self, snapshot, now: float) -> None:
        """玩家框现场记录：``logs/player_trace.log``，5Hz。

        只记「框位 + 来源 + 是否真实命中 + 黄点世界坐标 + vendor 锚点/光流状态」，
        用于区分「CV 认错人」「YOLO 跳到别人身上」「HUD 保持框过期」三种乱飞原因。
        """
        if now - self._player_trace_at < 0.2:
            return
        self._player_trace_at = now

        def _feet(item):
            if not isinstance(item, dict):
                return "none"
            value = item.get("feet")
            try:
                return f"({float(value[0]):.0f},{float(value[1]):.0f})"
            except (TypeError, ValueError, IndexError):
                return "none"

        cv = snapshot.cv_player
        yolo = snapshot.yolo_player
        world = snapshot.world
        vision = getattr(snapshot, "vision", None)
        diag = {}
        try:
            adapter = getattr(self._engine, "cv", None)
            if adapter is not None:
                diag = adapter.diagnostics()
        except Exception:
            diag = {}
        minimap = getattr(snapshot, "minimap_view", None)
        dot = getattr(minimap, "dot", None)
        try:
            dot_text = f"({float(dot[0]):.0f},{float(dot[1]):.0f})" if dot is not None else "-"
        except (TypeError, ValueError, IndexError):
            dot_text = "-"
        cv_text = "none"
        if isinstance(cv, dict):
            cv_text = (
                f"{_feet(cv)} src={cv.get('source')} matched={cv.get('matched')}"
                f" fresh={cv.get('fresh')} conflict={cv.get('conflicted')}"
                f" gap={cv.get('cv_yolo_gap')}"
            )
        yolo_text = "none"
        if isinstance(yolo, dict):
            try:
                score = float(yolo.get("score", 0.0) or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            yolo_text = f"{_feet(yolo)} score={score:.2f} cls={yolo.get('cls')}"
        anchor = diag.get("guard_anchor")
        anchor_text = "-"
        if isinstance(anchor, (tuple, list)) and anchor:
            # vendor 的锚点结构是 ((screen_x, screen_y), (world_x, world_y), map_id)
            point = anchor[0]
            if isinstance(point, (tuple, list)) and len(point) >= 2:
                try:
                    anchor_text = f"({float(point[0]):.0f},{float(point[1]):.0f})"
                except (TypeError, ValueError):
                    anchor_text = "-"
        # vendor 的候选点校验：期望位置 vs 实际候选的残差，能直接看出「是不是在拒绝」。
        decision = diag.get("guard_decision")
        dec_text = "-"

        def _pair(source, key):
            value = source.get(key) if isinstance(source, dict) else None
            try:
                return f"({float(value[0]):.0f},{float(value[1]):.0f})"
            except (TypeError, ValueError, IndexError):
                return "-"

        if isinstance(decision, dict):
            dec_text = (
                f"cand={_pair(decision, 'candidate')} exp={_pair(decision, 'expected')}"
                f" res={_pair(decision, 'residual')}"
            )
        stamp = time.time()
        nav_step = self._navigator.current_step()
        nav_res = self._navigator.result()
        step_text = "-"
        if nav_step is not None:
            step_text = (
                f"{nav_step.action}:"
                f"{'' if nav_step.src_plat_id is None else nav_step.src_plat_id}"
                f"->{'' if nav_step.dst_plat_id is None else nav_step.dst_plat_id}"
                f"@{float(nav_step.dst_x):.0f}"
            )
        line = (
            f"{time.strftime('%H:%M:%S', time.localtime(stamp))}"
            f".{int((stamp % 1) * 1000):03d}"
            f" cv={cv_text}"
            f" | yolo={yolo_text}"
            f" | world=({float(world.wx):.0f},{float(world.wy):.0f})"
            f" v=({float(world.vx):.0f},{float(world.vy):.0f}) dot={dot_text}"
            f" | guard anchor={anchor_text} uncertain={diag.get('guard_uncertain')}"
            f" flow=epoch{diag.get('flow_epoch')}/valid={diag.get('flow_valid')}"
            f" jumps={diag.get('jump_rejections')} misses={diag.get('misses')}"
            f" | dec={dec_text}"
            f" nav={snapshot.nav_state if hasattr(snapshot, 'nav_state') else ''}"
            f" | step={step_text} keys={nav_res.keys} rsn={nav_res.reason}"
            f" bridged={getattr(vision, 'bridged', None)}\n"
        )
        try:
            self._player_trace_path.parent.mkdir(parents=True, exist_ok=True)
            if (
                self._player_trace_path.exists()
                and self._player_trace_path.stat().st_size > 12_000_000
            ):
                self._player_trace_path.write_text("", encoding="utf-8")
            with self._player_trace_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError:
            pass

    def _tick_stop(self, packet, world: WorldState, decision) -> None:
        """Safety / Event 掌权：每帧提交停手键位（空键），绝不驱动 Navigator。

        与 Combat 同理：必须每帧提交，否则仲裁器里上一帧 NAV 请求（ttl ≤0.2s）
        仍会生效，Safety 停手会有一小段「还在走」的窗口。
        """
        request = decision.request
        if request is None:
            priority = SAFETY if decision.owner == "Safety" else EVENT
            request = KeyRequest(keys=(), priority=priority, ttl=self._navigator_ttl())
        self._arbiter.submit(request)
        self._arbiter.tick()
        result = NavResult(str(decision.owner).upper(), tuple(request.keys), 0, 0, reason=decision.reason)
        self._record(packet, world, result, priority=request.priority)

    def _sync_map(self, map_id: int | None) -> None:
        if map_id == self._engine_map_id:
            return
        if self._buff_active:
            self._cancel_buff(self._clock(), "map_change")
        self._knockback_hold = False
        if self._knockback is not None:
            self._knockback.reset()
        old_map = self._engine_map_id
        self._engine_map_id = map_id
        self._log_state.pop("map", None)
        self._log_once(
            "map",
            str(map_id),
            INFO,
            "map",
            "地图切换",
            old_map=old_map,
            new_map=map_id,
        )
        self._navigator.reset()
        self._reset_anchor_tracking()
        self._reset_occlusion_unstuck(now=self._clock(), reason="map_change", log=False)
        if self._phantom_filter is not None:
            self._phantom_filter.reset()
        if self._brain is not None:
            # 换图清空战斗状态（冷却 / 前摇锁 / 目标锁定），避免跨图误判。
            self._brain.reset()
        # 先建规划器：无手写航点的地图需要从已编译拓扑 + 刷怪点数据自动生成航点。
        self._planner = None if map_id is None else self._make_planner(map_id)
        # 航点按 map_id 独立配置：换图自动换一组，不会拿上一张图的航点乱跑。
        # 构造时显式传入的航点（测试/程序化用法）在该图没有配置时保留，不被清空。
        configured = load_waypoints(map_id, self._waypoint_path) if map_id else []
        if not configured and map_id and not self._explicit_waypoints:
            # 无手写航点：优先按 spawn_profile 刷怪点猎区自动生成（换图零配置）。
            configured = self._spawn_auto_waypoints(map_id)
        if configured or not self._explicit_waypoints:
            self._patrol.set_waypoints(configured)
            self._map_waypoints = list(configured)
        self._patrol.reset()
        self._waypoint_replans = 0
        # 文件配置的航点（含 spawn 自动生成）是环形循环，换图首次进入路线前按角色当前位置
        # 就近选起点航点（循环旋转，不改变航点间衔接），避免从最远/跨层航点起步反复失败；
        # 构造时显式传入的航点（测试/程序化用法）保持调用方给定顺序。
        self._waypoint_start_pending = bool(configured and map_id and not self._explicit_waypoints)

    def _make_planner(self, map_id: int) -> PathPlanner | None:
        factory = self._planner_factory or (
            lambda mid: PathPlanner.from_compiled_dir(mid, profile_path=self._profile_path)
        )
        try:
            planner = factory(map_id)
        except (OSError, ValueError, KeyError) as exc:
            self.last_error = f"planner:{type(exc).__name__}: {exc}"
            self._log_once(
                "planner_error",
                str(map_id),
                WARN,
                "map",
                "拓扑/规划器加载失败",
                map_id=map_id,
                error=f"{type(exc).__name__}: {exc}",
            )
            return None
        self._log_state.pop("planner_error", None)
        # T6.1 禁用边：每张图的黑名单在 planner 建好后立刻注入。
        setter = getattr(planner, "set_disabled_edges", None)
        if callable(setter):
            try:
                setter(load_edge_blacklist(map_id, self._edge_blacklist_path))
            except (OSError, ValueError):
                pass
        mobility_setter = getattr(planner, "set_mobility_available", None)
        if callable(mobility_setter):
            mobility_setter(mobility_kind(self._teleport_params), self._teleport_available)
        teleport_setter = getattr(planner, "set_teleport_available", None)
        if callable(teleport_setter):
            teleport_setter(self._teleport_available)
        banned = getattr(self, "_teleport_banned_keys", frozenset())
        runtime_disabled_setter = getattr(planner, "set_runtime_disabled_edges", None)
        if banned and callable(runtime_disabled_setter):
            try:
                runtime_disabled_setter(banned)
            except Exception:
                pass
        if getattr(self, "_teleport_global_blocked", False):
            blocked_setter = getattr(planner, "set_runtime_teleport_blocked", None)
            if callable(blocked_setter):
                try:
                    blocked_setter(True)
                except Exception:
                    pass
        return planner

    def _spawn_auto_waypoints(self, map_id: int) -> list[Waypoint]:
        """无手写航点时按 spawn_profile + data/spawns/<map_id>.json 自动生成巡逻航点。

        换图零配置：任何有已编译拓扑与刷怪点数据的地图都能自动得到猎区航点；
        缺失/损坏时返回空列表并留日志，由主循环按 ``no_waypoint`` 优雅停手。
        """
        if self._explicit_waypoints:
            return []
        planner = self._planner
        compiled = getattr(planner, "compiled", None) if planner is not None else None
        if compiled is None:
            return []
        try:
            from planner.spawn_waypoints import auto_waypoints_for_map
        except Exception:
            return []
        items: list = []
        stats: dict = {}
        try:
            items, stats = auto_waypoints_for_map(compiled, int(map_id))
        except Exception as exc:  # 自动生成仅作兜底，任何异常都不得阻塞主循环
            stats = {"reason": f"error:{type(exc).__name__}"}
        waypoints: list[Waypoint] = []
        for item in items:
            try:
                waypoints.append(Waypoint.from_dict(item))
            except (KeyError, TypeError, ValueError):
                continue
        if waypoints:
            _LOG.info(
                "patrol",
                f"地图 {map_id} 无手写航点，按 spawn_profile 自动生成 {len(waypoints)} 个刷怪点航点 "
                f"stats={stats}",
            )
        else:
            self._log_once(
                "spawn_auto_wp",
                str(map_id),
                INFO,
                "patrol",
                "地图无手写航点且无可用刷怪点数据（按 no_waypoint 停手）",
                map_id=map_id,
                detail=str(stats.get("reason", "-")),
            )
        return waypoints

    def _planner_for(self, map_id: int) -> PathPlanner | None:
        # 同一张图复用同一个 planner，失败边惩罚表才不会每次规划都被清空。
        if self._planner is not None and self._planner.map_id == map_id:
            return self._planner
        self._planner = self._make_planner(map_id)
        return self._planner

    def _scope_patrol_to_reachable(self, world: WorldState) -> None:
        """多强连通分量地图：当前航点不可达时，按站立平台裁剪到可达航点子集。

        纯单向落差地图（如蚂蚁洞Ⅰ）上层只能下到下层、无法返回；若沿用固定航点顺序，
        从下层开始会连续跳过多个上层航点而误判「全部不可达」软停手。这里只在
        多强连通地图、且存在可达航点时切换到可达子集；单连通图与全部不可达保持原逻辑。
        """
        map_id = self._engine_map_id
        if map_id is None or world.plat_id is None or not self._map_waypoints:
            return
        planner = self._planner_for(int(map_id))
        if planner is None or not callable(getattr(planner, "scc_count", None)):
            return
        if planner.scc_count() <= 1:
            return
        reachable = planner.reachable_platforms(world.plat_id)
        if not reachable:
            return
        current = self._patrol.current
        if current is not None and (
            current.plat_id is None or int(current.plat_id) in reachable
        ):
            return
        subset = [
            waypoint
            for waypoint in self._map_waypoints
            if waypoint.plat_id is None or int(waypoint.plat_id) in reachable
        ]
        if not subset:
            return
        self._patrol.set_waypoints(subset)
        self._navigator.reset()
        self._last_patrol_index = -1
        self._route_failures = 0

    def _maybe_reanchor_after_drop(self, world: WorldState, now: float, trigger: str) -> bool:
        """掉落/击退落到新平台后重锚当前平台航点，避免死咬掉落后的上层航点硬爬回去。

        - 仅当角色站稳在新平台（plat_id 非空、非挂绳、速度平稳）时生效；
        - 只有新平台在航点列表里有同平台航点才重锚（找不到则保持原路线，由长途走位
          / 原地清怪抢权兜底）；
        - 两次重锚至少间隔 ``patrol.reanchor_cooldown_sec``，防止高低台反复跳变。
        """
        patrol = self._patrol
        if not getattr(patrol, "reanchor_on_drop", False):
            return False
        if world.plat_id is None or world.rope_id is not None:
            return False
        cooldown = float(getattr(patrol, "reanchor_cooldown_sec", 0.0) or 0.0)
        if float(now) - float(self._last_reanchor_at) < cooldown - 1e-9:
            return False
        plat_id = int(world.plat_id)
        repeat_cd = float(getattr(patrol, "reanchor_platform_cooldown_sec", 0.0) or 0.0)
        if repeat_cd > 0.0:
            last_same = float(self._reanchor_platform_at.get(plat_id, float("-inf")))
            if float(now) - last_same < repeat_cd - 1e-9:
                # 同一个平台刚重锚过：再被击退/掉落回来时不反复切回旧航点，避免局部循环。
                return False
        # 跨平台连续重锚节流：相邻两个平台 3~4s 内互踢连续重锚会跳过中间航点。
        burst_window = float(getattr(patrol, "reanchor_burst_window_sec", 0.0) or 0.0)
        burst_max = int(getattr(patrol, "reanchor_burst_max", 0) or 0)
        if burst_window > 0.0 and burst_max > 0:
            cutoff = float(now) - burst_window
            self._reanchor_window = [t for t in self._reanchor_window if t > cutoff]
            if len(self._reanchor_window) >= burst_max:
                self._log_once(
                    "reanchor_burst",
                    f"{trigger}:{plat_id}",
                    WARN,
                    "patrol",
                    "连续重锚过于频繁，暂时保留原航点按路径返回",
                    trigger=trigger,
                    plat_id=plat_id,
                    window_sec=round(burst_window, 1),
                    count=len(self._reanchor_window),
                )
                return False
        picker = getattr(patrol, "reanchor_to_platform", None)
        if not callable(picker):
            return False
        try:
            moved = bool(picker(world, float(now)))
        except TypeError:
            try:
                moved = bool(picker(world))
            except Exception:
                return False
        except Exception:
            return False
        if not moved:
            return False
        self._last_reanchor_at = float(now)
        self._reanchor_platform_at[plat_id] = float(now)
        lock_sec = self._reanchor_hotspot_lock_sec()
        if lock_sec > 0.0:
            self._reanchor_lock_until = float(now) + lock_sec
            self._reanchor_lock_plat = int(world.plat_id)
            self._reanchor_lock_index = int(patrol.index)
            self._reanchor_lock_pending = True
        if burst_window > 0.0:
            cutoff = float(now) - burst_window
            self._reanchor_window = [t for t in self._reanchor_window if t > cutoff]
        self._reanchor_window.append(float(now))
        self._waypoint_replans = 0
        self._route_failures = 0
        self._last_patrol_index = -1
        self._navigator.set_plan(None)
        self._log_once(
            "reanchor",
            f"{trigger}:{world.plat_id}:{patrol.index}",
            INFO,
            "patrol",
            "掉落到新平台：当前航点重锚到所在平台",
            trigger=trigger,
            plat_id=int(world.plat_id),
            waypoint_index=int(patrol.index),
        )
        return True

    def _start_route(self, world: WorldState, packet=None) -> bool:
        """空路线时选下一个航点并规划。返回 True 表示本帧可以继续执行。"""
        if self._waypoint_start_pending and world.plat_id is not None:
            picker = getattr(self._patrol, "select_start_index", None)
            if callable(picker):
                try:
                    picker(world)
                except Exception:
                    pass
            self._waypoint_start_pending = False
        self._scope_patrol_to_reachable(world)
        now = self._clock()
        allow_hotspot = not (
            self._reanchor_lock_pending
            or self._reanchor_hotspot_lock_active(world, now)
        )
        # 落地瞬间平台归属可能短暂为空（IDLE/done 后同平台到点）：若规划器可将当前
        # 位置投影回当前航点所在平台，则先用该平台信息让 Patrol 做热区/dwell/推进判定，
        # 避免先规划一条 1 步 WALK -> SETTLE -> IDLE 的无意义空路线。
        patrol_world = world
        planner = None
        if world.plat_id is None:
            planner = self._planner_for(self._engine_map_id or 0)
            project_fn = getattr(planner, "project", None)
            current_wp = self._patrol.current
            if (
                callable(project_fn)
                and current_wp is not None
                and current_wp.plat_id is not None
            ):
                try:
                    projected = project_fn(float(world.wx), float(world.wy), None)
                except Exception:
                    projected = None
                if projected is not None and int(projected[0]) == int(current_wp.plat_id):
                    patrol_world = replace(world, plat_id=int(projected[0]))
        try:
            decision = self._patrol.update(patrol_world, now, allow_hotspot=allow_hotspot)
        except TypeError:
            # 兼容离线测试桩/旧 Patrol 签名：不支持 allow_hotspot 时退回旧调用。
            decision = self._patrol.update(patrol_world, now)
        self._reanchor_lock_pending = False
        if decision.exhausted:
            if str(getattr(decision, "reason", "") or "") == "no_waypoint":
                self._log_once(
                    "no_waypoint",
                    str(self._engine_map_id),
                    WARN,
                    "patrol",
                    "当前地图未配置航点（no_waypoint）：停手等待配置/刷怪数据（允许外部接管）",
                    map_id=self._engine_map_id,
                )
            else:
                self._log_once(
                    "patrol_exhausted",
                    str(self._engine_map_id),
                    WARN,
                    "patrol",
                    "巡逻航点全部不可达（unreachable）：软停手（允许外部/人工接管）",
                    map_id=self._engine_map_id,
                )
            self._soft_stop("patrol_exhausted")
            return False
        waypoint = decision.waypoint
        if waypoint is None:
            return False
        if decision.reason == "dwell":
            # 已在航点热区内等到达防抖：这一帧不要为了补几像素去规划/点按方向键，
            # 否则打怪结束后会「原地左右走」（用户实测）。等够 arrive_hold_sec 自动推进。
            self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
            self._arbiter.tick()
            self._record(
                packet, world, NavResult("DWELL", (), 0, 0, reason="patrol_dwell")
            )
            return False
        if decision.reason == "travel" and self._finished_waypoint_grace_active(world, now):
            # Navigator 刚在本航点报 finished/done 的短防抖：即使测试桩/坐标滞后
            # 让 Patrol 暂时判 travel，也禁止同帧又生成 steps=1 WALK 空路线。
            self._log_once(
                "route_finish_debounce",
                str(self._patrol.index),
                INFO,
                "route",
                "航点刚完成，短防抖等待 Patrol 推进（跳过同航点 1 步空规划）",
                waypoint_index=self._patrol.index,
            )
            self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
            self._arbiter.tick()
            self._record(
                packet,
                world,
                NavResult("IDLE", (), 0, 0, reason="done_debounce"),
            )
            return False
        if self._patrol.index != self._wp_log_index:
            span = now - self._wp_log_at if self._wp_log_at > 0.0 else 0.0
            self._wp_log_index = self._patrol.index
            self._wp_log_at = now
            # 航点已推进/跳过：航点级重规划计数归零，重新给新航点尝试预算。
            self._waypoint_replans = 0
            _LOG.info(
                "patrol",
                f"航点#{self._patrol.index} plat={waypoint.plat_id} x={float(waypoint.x):.0f} "
                f"距上次={span:.1f}s 到达坐标=({world.wx:.0f},{world.wy:.0f})",
            )
        if planner is None:
            planner = self._planner_for(self._engine_map_id or 0)
        if planner is None:
            self._log_once(
                "planner_wait",
                str(self._engine_map_id),
                WARN,
                "map",
                "规划器不可用，等待拓扑重试",
                map_id=self._engine_map_id,
            )
            return False
        self._sync_teleport_edge_bans(now)
        plan = self._plan_to(planner, world, waypoint)
        self.plans += 1
        if not plan.steps:
            # 角色在空中/尚未归属平台（如起跳、下跳、被击退下落）时规划器没有起点
            # （T3.3 硬门禁 plat_id=None 不跨层投影），这是瞬态而不是航点不可达；
            # 直接跳过会把连续几帧空中状态误算成多个不可达航点，最终软停手。
            stats = getattr(planner, "stats", None)
            reason = str((stats() or {}).get("reason", "")) if callable(stats) else ""
            if reason == "no_start" and world.plat_id is None and world.rope_id is None:
                self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
                self._arbiter.tick()
                self._record(
                    packet, world, NavResult("IDLE", (), 0, 0, reason="no_start_wait")
                )
                return False
            # 不可达：切下一个航点后必须立刻 return，绝不能被外层空路线覆盖。
            self._patrol.skip_unreachable("unreachable")
            return False
        destination_leaves_platform = bool(
            waypoint.plat_id is not None
            and world.plat_id is not None
            and int(waypoint.plat_id) != int(world.plat_id)
        )
        if destination_leaves_platform and self._combat_engagement_active(float(now)):
            # 跨平台离台路线：刚出招/仍在战斗中先不生成计划，原地等 Combat 清完当前平台。
            self._arbiter.submit(KeyRequest((), NAV, self._navigator_ttl()))
            self._arbiter.tick()
            self._record(
                packet,
                world,
                NavResult("IDLE", (), 0, 0, reason="route_combat_suspend"),
                priority=NAV,
            )
            return False
        self._navigator.set_plan(plan)
        first_action = "" if not plan.steps else plan.steps[0].action
        self._log_once(
            "route_plan",
            f"{self._engine_map_id}:{self._patrol.index}:{len(plan.steps)}:{first_action}",
            INFO,
            "route",
            "路线规划成功",
            map_id=self._engine_map_id,
            waypoint_index=self._patrol.index,
            steps=len(plan.steps),
            first_action=first_action,
        )
        grace = float(getattr(self._patrol, "travel_grace_sec", 0.0) or 0.0)
        # 只在航点切换后的首次规划给纯移动宽限；同一航点反复重规划不再续期，
        # 避免规划抖动时 travel_grace 被无限延长、Combat 永久无法抢权。
        if grace > 0.0 and self._last_patrol_index != self._patrol.index:
            self._nav_travel_until = max(self._nav_travel_until, self._clock() + grace)
        self._last_patrol_index = self._patrol.index
        return True

    def _plan_to(self, planner: PathPlanner, world: WorldState, waypoint: Waypoint):
        # 到达判据是「进入航点热区半径」而非精确踩到 waypoint.x：把目标点收进
        # 热区近端（留 8px 余量），避免每次到点前都白走最后 100+px（长平台多航点
        # 会累积成十几秒纯步行，也减少可用瞬移推进的路段）。
        target_x = float(waypoint.x)
        radius = waypoint.radius if waypoint.radius is not None else float(
            getattr(self._patrol, "arrive_radius_px", 0.0) or 0.0
        )
        goal_tol = float(getattr(planner, "goal_x_tolerance_px", 0.0) or 0.0)
        arrive_tol = float(getattr(self._navigator, "arrive_px", 0.0) or 0.0)
        stop_tol = max(goal_tol, arrive_tol)
        if radius > 0.0 and waypoint.plat_id is not None:
            delta = target_x - float(world.wx)
            if abs(delta) > radius:
                # 目标点必须按「WALK 停步容差」收口：否则 Navigator 在目标 ±stop_tol
                # 内就判 done，角色实际停在 Patrol 热区之外，下一帧又为同一航点规划
                # 1 步 WALK->SETTLE->IDLE 空路线。热区比停步容差还窄时目标略越过中心，
                # 保证从当前侧首次进入停步容差时已经落在热区内。
                margin = min(4.0, max(0.0, radius * 0.25))
                if radius >= stop_tol:
                    # 常规热区（radius >= 停步容差）：最多向接近侧内收半径余量；
                    # 当热区仅与停步容差相等时保持航点中心，确保从路径落地后的
                    # 任意一侧首次进入停步容差都落在热区内，避免跨平台尾步从反侧
                    # 接近时停在热区外、下一帧又规划同航点 1 步 WALK。
                    max_inset = radius - stop_tol - margin
                    if max_inset > 0.0:
                        inset = min(max_inset, max(8.0, goal_tol + 8.0))
                        target_x -= math.copysign(max(0.0, inset), delta)
                else:
                    # 窄热区（radius < 停步容差）：目标略越过中心以抵消停步容差。
                    lead = max(0.0, stop_tol - radius + margin)
                    target_x += math.copysign(lead, delta)
        if waypoint.plat_id is not None:
            return planner.plan_to_plat(world, waypoint.plat_id, target_x)
        target_y = waypoint.y if waypoint.y is not None else world.wy
        return planner.plan(world, (target_x, target_y))

    def _record(self, packet, world: WorldState, result, priority: int = NAV) -> None:
        snapshot = self._engine.latest_snapshot()
        # 录下本帧真正提交给仲裁器的键位，回放时才能看到「当时按了什么」。
        request = KeyRequest(keys=tuple(result.keys), priority=priority, ttl=self._navigator_ttl())
        self._recorder.add(
            ts=float(packet.ts) if packet is not None else self._clock(),
            world=world,
            packet=packet,
            step=self._navigator.current_step(),
            nav_state=result.state,
            step_index=result.step_index,
            step_total=result.step_total,
            request=request,
            map_id=self._engine_map_id,
            perf=None if snapshot is None else snapshot.perf,
            reason=result.reason,
        )

    def _phantom_platform_lookup(self, world_x: float, foot_y: float) -> bool | None:
        """给静态背景假目标过滤查询 (world_x, foot_y) 是否落在真实平台上。"""
        engine = self._engine
        topology = getattr(engine, "topology", None)
        if not callable(topology):
            return None
        map_id = self._engine_map_id
        if map_id is None:
            map_id = getattr(engine, "map_id", None)
        platform_map = topology(map_id) if map_id is not None else None
        if platform_map is None:
            return None
        flt = self._phantom_filter
        if flt is None:
            return None
        margin = flt.platform_x_margin_px
        tol = flt.platform_y_tolerance_px
        for platform in getattr(platform_map, "platforms", ()):
            if world_x < platform.x_min - margin or world_x > platform.x_max + margin:
                continue
            try:
                surface = float(platform.surface_y_at(world_x))
            except (TypeError, ValueError):
                continue
            if abs(surface - foot_y) <= tol:
                return True
        return False

    def _patrol_surface_y(self, plat_id: int, x: float) -> float | None:
        """给 Patrol 动态聚怪定位查询候选航点平台表面 Y（只读拓扑，不触发感知）。"""
        engine = self._engine
        topology = getattr(engine, "topology", None)
        if not callable(topology):
            return None
        map_id = self._engine_map_id
        if map_id is None:
            map_id = getattr(engine, "map_id", None)
        platform_map = topology(map_id) if map_id is not None else None
        if platform_map is None:
            return None
        platform = platform_map.platform(int(plat_id))
        if platform is None:
            return None
        try:
            return float(platform.surface_y_at(float(x)))
        except (TypeError, ValueError):
            return None

    def _install_combat_bounds(self) -> None:
        """把当前平台横向边界查询注入 Combat 与 Navigator（过滤越界怪/瞬移落点检查）。"""
        engine = self._engine

        def bounds(plat_id: int):
            topology = getattr(engine, "topology", None)
            if not callable(topology):
                return None
            map_id = getattr(engine, "map_id", None)
            platform_map = topology(map_id) if map_id is not None else None
            if platform_map is None:
                return None
            platform = platform_map.platform(plat_id)
            if platform is None:
                return None
            return (platform.x_min, platform.x_max)

        brain = self._brain
        combat = getattr(brain, "combat", None) if brain is not None else None
        setter = getattr(combat, "set_platform_bounds", None)
        if callable(setter):
            setter(bounds)
        nav_setter = getattr(self._navigator, "set_platform_bounds", None)
        if callable(nav_setter):
            nav_setter(bounds)
        patrol_setter = getattr(self._patrol, "set_platform_bounds", None)
        if callable(patrol_setter):
            patrol_setter(bounds)

        def teleport_landing_safe(plat_id: int, target_x: float) -> bool:
            """水平瞬移落点安全检查：目标 x 处若上下 land_snap 内有其它平台则拒绝。

            实测 P16 右侧 x3185 向左瞬移 130px 会吸附到上方 P14/P15 小平台，
            导致角色站在小平台上打不到下方怪并卡在平台边缘；这里保守拒绝。
            """
            topology = getattr(engine, "topology", None)
            map_id = getattr(engine, "map_id", None)
            if not callable(topology) or map_id is None:
                return False
            platform_map = topology(map_id)
            if platform_map is None:
                return False
            platform = platform_map.platform(int(plat_id))
            if platform is None:
                return False
            try:
                tx = float(target_x)
                if tx < platform.x_min or tx > platform.x_max:
                    return False
                base_y = float(platform.surface_y_at(tx))
            except (TypeError, ValueError):
                return False
            try:
                snap = max(0.0, float(self._teleport_params.get("land_snap_px", 0.0)))
            except (TypeError, ValueError):
                snap = 0.0
            if snap <= 0.0:
                return True
            for other in getattr(platform_map, "platforms", ()):
                if other.plat_id == platform.plat_id:
                    continue
                if tx < other.x_min - 1e-6 or tx > other.x_max + 1e-6:
                    continue
                try:
                    oy = float(other.surface_y_at(tx))
                except (TypeError, ValueError):
                    continue
                # 只拒绝「上方」land_snap 内的其它平台：水平瞬移会吸附到上方小台导致站错层
                # （实测 P16 右侧 x3185 左移会吸附 P14/P15）；下方小平台不影响落点
                # （P16 等长平台连续，瞬移后仍落回原平台），不再无故阻断瞬移加速。
                if oy < base_y - 1e-6 and (base_y - oy) <= snap + 1e-6:
                    return False
            return True

        landing_setter = getattr(combat, "set_teleport_landing_check", None)
        if callable(landing_setter):
            landing_setter(teleport_landing_safe)
        nav_landing = getattr(self._navigator, "set_teleport_landing_check", None)
        if callable(nav_landing):
            nav_landing(teleport_landing_safe)
        self._apply_teleport_to_combat()

    def _combat_platform_hold_active(
        self, world: WorldState | None, now: float, step=None
    ) -> bool:
        """离台前短暂战斗保护：仅在即将真正发起离台动作、刚真实出过招且附近确实存在
        闪白/存活怪时等待；无怪或 ALIGN/SETTLE 阶段一律不提交空键 ``combat_hold_wait``。"""
        if world is None or world.plat_id is None or world.rope_id is not None:
            return False
        if step is None:
            return False
        nav = self._navigator
        nav_state = str(getattr(nav, "state", "") or "")
        launch_fn = getattr(nav, "launch_in_progress", None)
        launching = bool(callable(launch_fn) and launch_fn())
        # 已经发键离台/空中阶段不再拦停（否则会冻结导航按键）；只保护发射前 EXEC。
        if launching or nav_state != EXEC:
            return False
        action = str(getattr(step, "action", "") or "")
        if action == "WALK":
            dst = getattr(step, "dst_plat_id", None)
            if dst is None or int(dst) == int(world.plat_id):
                return False
        elif action == "DROP" or action in _NAV_BUSY_ACTIONS:
            pass
        else:
            return False
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "recently_engaged", None)
        if not callable(fn):
            return False
        try:
            if not bool(fn(now)):
                return False
        except Exception:
            return False
        return self._has_nearby_live_monster(world)

    def _inject_patrol_target_filter(self) -> None:
        """把当前启用技能的目标白名单同步给 Patrol 平台清怪保护。

        生产链路只认 YOLO 输出的类名；若某技能配置了 target_names，被它忽略的类名
        不应阻塞航点推进/清怪防抖，避免在航点附近因不可作用目标长时间原地罚站。
        未配置任何 target_names 时过滤恒放行，行为与旧逻辑一致。
        """
        setter = getattr(self._patrol, "set_target_filter", None)
        if callable(setter):
            try:
                setter(self._patrol_target_allowed)
            except Exception:
                pass
        recent_setter = getattr(self._patrol, "set_combat_recent_provider", None)
        if callable(recent_setter):
            try:
                recent_setter(self._combat_recently_engaged)
            except Exception:
                pass
        edge_setter = getattr(self._patrol, "set_combat_edge_blocked_provider", None)
        if callable(edge_setter):
            try:
                edge_setter(self._combat_edge_guard_blocked)
            except Exception:
                pass

    def _combat_edge_guard_blocked(self, now: float) -> bool:
        """Combat 最近一帧是否因贴边击退安全边距整轮拒战（供 Patrol 解除清怪空等）。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "edge_guard_blocking", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(float(now)))
        except Exception:
            return False

    def _combat_recently_engaged(self, now: float) -> bool:
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "recently_engaged", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(float(now)))
        except Exception:
            return False

    def _combat_engagement_active(self, now: float) -> bool:
        """Combat 是否仍有连续战斗承诺（施法/近期出招/追怪预算未耗尽）。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "engagement_active", None)
        if callable(fn):
            try:
                return bool(fn(float(now)))
            except Exception:
                return False
        lock_fn = getattr(combat, "active_action_lock", None)
        if callable(lock_fn):
            try:
                if bool(lock_fn(float(now))):
                    return True
            except Exception:
                pass
        return self._combat_recently_engaged(now)

    @staticmethod
    def _step_leaves_platform(world: WorldState, step) -> bool:
        """当前路线步骤是否会离开角色所在平台（非 WALK 或目标平台不同）。"""
        if step is None:
            return False
        action = str(getattr(step, "action", "") or "")
        if action != "WALK":
            return True
        dst = getattr(step, "dst_plat_id", None)
        return bool(
            dst is not None
            and world.plat_id is not None
            and int(dst) != int(world.plat_id)
        )

    def _patrol_target_allowed(self, name: str) -> bool:
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "any_skill_allows_name", None)
        if not callable(fn):
            return True
        try:
            return bool(fn(str(name or "")))
        except Exception:
            return True

    def _has_nearby_live_monster(self, world: WorldState | None) -> bool:
        """角色当前位置附近是否存在可攻击或刚受击闪白/漏检中的怪。"""
        patrol = self._patrol
        fn = getattr(patrol, "has_nearby_live_monster", None)
        if callable(fn):
            try:
                return bool(fn(world))
            except Exception:
                return False
        return False

    def _walk_teleport_suppression_active(
        self, world: WorldState | None, now: float, step
    ) -> bool:
        """当前是否应短暂禁止 Navigator 的同平台 WALK 瞬移加速。

        条件：当前只是同平台 WALK、刚真实出过招（recently_engaged）、且附近确有
        存活/闪白怪。空平台或无附近存活怪时返回 False，仍可全程瞬移赶路。
        """
        if world is None or world.plat_id is None or world.rope_id is not None:
            return False
        if step is None:
            return False
        action = str(getattr(step, "action", "") or "")
        if action == "WALK":
            dst = getattr(step, "dst_plat_id", None)
            if dst is not None and int(dst) != int(world.plat_id):
                return False
        elif action == "TELEPORT":
            # TELEPORT 步骤远距 align_walk 的水平瞬移加速与 Combat 共用同一冷却：
            # 刚出招且附近有怪时让 Combat 保留冷却用于聚怪/追击，避免 Nav 先耗掉
            # 冷却后 Combat 立刻 max_walk(tp_skip=cooldown) 空等。
            state = str(getattr(self._navigator, "state", "") or "")
            result_fn = getattr(self._navigator, "result", None)
            reason = ""
            if callable(result_fn):
                try:
                    reason = str(getattr(result_fn(), "reason", "") or "")
                except Exception:
                    reason = ""
            if state != "ALIGN" or reason != "align_walk":
                return False
        else:
            return False
        if not self._has_nearby_live_monster(world):
            return False
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "recently_engaged", None)
        if not callable(fn):
            return False
        # recently_engaged 内部已经把前摇锁 + hold_attack_post_lock_sec 扩展进窗口，
        # 这里直接用 now 判断即可，禁止再额外减一段 tail 造成双份缓冲叠加。
        try:
            return bool(fn(float(now)))
        except Exception:
            return False

    def _update_walk_teleport_suppression(
        self, world: WorldState | None, now: float, step
    ) -> None:
        setter = getattr(self._navigator, "set_walk_teleport_suppressed", None)
        if not callable(setter):
            return
        active = False
        try:
            active = self._walk_teleport_suppression_active(world, now, step)
        except Exception:
            active = False
        try:
            setter(active)
        except Exception:
            pass

    def _warn_map_specific_skill_targets(self) -> None:
        """按地图 target_names 白名单启动诊断：提醒仅对对应地图生效、优先独立 profile。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "skill_target_names", None)
        if not callable(fn):
            return
        try:
            raw = fn() or {}
        except Exception:
            return
        restricted = {
            str(name): tuple(names)
            for name, names in raw.items()
            if names
        }
        if not restricted:
            return
        detail = "、".join(
            f"{name}={'/'.join(names)}" for name, names in restricted.items()
        )
        self._log_once(
            "skill_target_names",
            detail,
            WARN,
            "combat",
            "检测到地图专用 target_names 白名单（仅对应地图目标生效）；全局默认请留空，按地图过滤请使用独立 --combat-profile",
            detail=detail,
        )

    def _warn_flash_hold_without_damage(self) -> None:
        """flash_hold_sec 开启但未配置 skill_damage_pct 时明确提示不按固定伤害空打。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "flash_hold_config_warning", None)
        if not callable(fn):
            return
        try:
            message = str(fn() or "")
        except Exception:
            return
        if message:
            self._log_once("flash_hold_no_damage", message, WARN, "combat", message)

    def _warn_unrestricted_skill_targets(self) -> None:
        """技能目标过滤诊断：启用技能未配置 target_names 时日志明确提示一次。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        fn = getattr(combat, "unrestricted_skill_names", None)
        if not callable(fn):
            return
        diag_fn = getattr(combat, "skill_config_diagnostics", None)
        if callable(diag_fn):
            try:
                diag = str(diag_fn() or "")
            except Exception:
                diag = ""
            if diag:
                self._log_once(
                    "skill_config_diag",
                    diag,
                    INFO,
                    "combat",
                    "启动诊断：当前启用技能配置",
                    detail=diag,
                )
        try:
            names = tuple(str(name) for name in fn())
        except Exception:
            return
        if not names:
            return
        joined = "、".join(names)
        self._log_once(
            "skill_target_unrestricted",
            joined,
            WARN,
            "combat",
            "当前技能无 target_names 限制（适配所有目标；若技能只对特定怪物生效请配置白名单，否则无效目标会计入 aoe_min_targets）",
            skills=joined,
        )

    def _warn_aoe_single_lockout(self) -> None:
        """启动诊断：高优先级 aoe_only 门槛=1 时提示低优先级单体可能无法收尾。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        book = getattr(combat, "skills", None) if combat is not None else None
        skills = tuple(getattr(book, "skills", ()) or ())
        if not skills:
            return
        aoe_ones = [
            skill
            for skill in skills
            if str(getattr(skill, "mode", "")) == "aoe_only"
            and int(getattr(skill, "aoe_min_targets", 0)) <= 1
        ]
        if not aoe_ones:
            return
        locked = [
            str(skill.name)
            for skill in skills
            if str(getattr(skill, "mode", "")) == "single_only"
            and any(int(skill.priority) < int(aoe.priority) for aoe in aoe_ones)
        ]
        if not locked:
            return
        detail = f"aoe_only门槛=1：{'、'.join(str(s.name) for s in aoe_ones)}；低优先级单体：{'、'.join(locked)}"
        self._log_once(
            "skill_aoe_single_lockout",
            detail,
            WARN,
            "combat",
            "启动诊断：高优先级 aoe_only 将 aoe_min_targets 设为 1，低优先级单体技能可能无法收尾，请确认优先级/门槛配置",
            detail=detail,
        )

    def _apply_teleport_to_combat(self) -> None:
        """把瞬移配置/可用性同步给 Combat（打怪位移加速用）。"""
        brain = getattr(self, "_brain", None)
        combat = getattr(brain, "combat", None) if brain is not None else None
        if combat is None:
            return
        config_setter = getattr(combat, "set_teleport_config", None)
        if callable(config_setter):
            config_setter(self._teleport_params)
        available_setter = getattr(combat, "set_teleport_available", None)
        if callable(available_setter):
            available_setter(self._teleport_available)

    def _nav_update_accepts_now(self) -> bool:
        """Navigator.update 是否接受外部时钟参数（真实 Navigator 支持，测试替身可能不支持）。"""
        nav = self._navigator
        cached = getattr(self, "_nav_now_cache", None)
        if cached is not None and cached[0] is nav:
            return cached[1]
        try:
            params = inspect.signature(nav.update).parameters
            accepts = "now" in params or any(
                item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()
            )
        except (TypeError, ValueError):
            accepts = False
        self._nav_now_cache = (nav, accepts)
        return accepts

    def _navigator_ttl(self) -> float:
        try:
            return float(self._navigator._params["key_ttl_sec"])  # noqa: SLF001
        except (AttributeError, KeyError):
            return 0.2

    # ---- 便捷入口 -------------------------------------------------------

    @classmethod
    def from_profile(cls, engine, input_service: InputService, map_id: int | None = None, **kwargs):
        """按 ``config/waypoints.json`` 的 ``map_id`` 组装配航点。"""
        target = map_id if map_id is not None else getattr(engine, "map_id", None)
        return cls(engine, input_service, patrol=Patrol(map_id=target, waypoint_path=kwargs.get("waypoint_path")), **kwargs)


# ---------------------------------------------------------------------------
# 可运行入口：python -m runtime
# ---------------------------------------------------------------------------


def _build_source(args, mode: str = "dual", hardware: dict | None = None):
    from perception.capture_source import (
        CaptureCardSource,
        WGCCaptureSource,
        load_capture_profile,
        resolve_single_window_handle,
    )

    if args.source == "card":
        return CaptureCardSource.from_profile()
    hardware = hardware or {}
    capture = load_capture_profile()
    expected = capture.get("window_size") or (1366, 768)
    title = args.title or hardware.get("single_window_title") or "冒险岛怀旧服"
    process = str(hardware.get("single_window_process") or "").strip() or "Maplestory_Classic.exe"
    hwnd = int(hardware.get("single_window_handle") or 0) or None
    if hwnd is None:
        hwnd = resolve_single_window_handle(
            process, title, (int(expected[0]), int(expected[1]))
        )
    return WGCCaptureSource(
        window_title=title,
        max_fps=float(args.max_fps),
        process_name=process,
        window_handle=hwnd,
        expected_size=(int(expected[0]), int(expected[1])),
    )


def _build_input(args, source=None, mode: str = "dual", hardware: dict | None = None) -> InputService:
    # T6.1：硬件页把配置写进 config/hardware_profile.json；命令行参数优先于文件默认值。
    profile = hardware if hardware is not None else load_hardware_profile()
    chosen = getattr(args, "transport", None)
    if chosen in (None, "auto"):
        transport = "sendinput" if mode == "single" else str(profile["transport"])
    else:
        transport = str(chosen)
    port = args.port or str(profile["port"])
    baudrate = getattr(args, "baudrate", None) or int(profile["baudrate"])
    dry = bool(args.dry or profile.get("dry_run"))
    args.transport, args.port, args.baudrate = transport, port, baudrate
    if dry and not args.dry:
        print("[warn] hardware_profile.dry_run=true：本次为空跑模式，不会真正按键")
    if transport == "sendinput":
        from input.transport_sendinput import SendInputTransport

        wire_ms = float(profile.get("wire_delay_ms", 2.0)) if mode == "single" else 0.0
        hwnd = None
        provider = None
        if source is not None and hasattr(source, "window_handle"):
            try:
                hwnd = int(source.window_handle or 0) or None
            except Exception:
                hwnd = None
            provider = lambda: getattr(source, "window_handle", 0) or None  # noqa: E731
        return InputService(
            SendInputTransport(
                dry_run=dry,
                wire_delay_sec=max(0.0, wire_ms) / 1000.0,
                target_hwnd=hwnd,
                window_provider=provider,
                require_target=bool(mode == "single" or provider is not None),
            )
        )
    from input.transport_hid import TransportCh9329

    return InputService(TransportCh9329(port=port, baudrate=baudrate, dry_run=dry))


def _save_replay(runtime: BotRuntime, log_dir: Path, map_id: int | None, tag: str) -> Path | None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{map_id or 'unknown'}_{stamp}_{tag}.jsonl"
    try:
        path = runtime.export_replay(log_dir / name)
        removed = prune_replays(log_dir, keep=path)
        print(f"[replay] 已保存 {len(runtime.recorder)} 帧 -> {path}")
        if removed:
            print(f"[replay] 已清理 {len(removed)} 个旧现场（最多保留 20 个）")
        return path
    except OSError as exc:
        print(f"[replay] 保存失败: {exc}")
        return None


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os
    import signal

    log_bus = configure_logging(Path(__file__).resolve().parent / "logs")
    log_bus.info("runtime", f"进程启动 argv={sys.argv[1:]}")
    # 性能方案一：OpenCV 默认按逻辑核数开线程（本机 28），小图光流/颜色转换会被
    # 线程池自旋拖到 4~5 个核；降为单线程后光流墙钟基本不变、CPU 大幅下降。
    try:
        import cv2

        requested = int(os.environ.get("MAPLEBOT_CV_THREADS", "1"))
        cv_threads = max(1, min(64, requested))
        cv2.setNumThreads(cv_threads)
        log_bus.info(
            "runtime",
            f"OpenCV 线程数 = {cv2.getNumThreads()}（MAPLEBOT_CV_THREADS 可覆盖）",
        )
    except Exception as exc:
        log_bus.warn("runtime", f"设置 OpenCV 线程数失败: {type(exc).__name__}: {exc}")

    parser = argparse.ArgumentParser(description="T3.5 运行时主循环（感知→巡航→寻路→运动→仲裁→硬件）")
    parser.add_argument("--mode", choices=("auto", "dual", "single"), default="auto")
    parser.add_argument("--source", choices=("auto", "card", "wgc"), default="auto")
    parser.add_argument("--title", default=None)
    parser.add_argument("--max-fps", type=float, default=60.0)
    parser.add_argument("--map-id", type=int, default=None, help="预绑定地图（OCR 失败时兜底）")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--display-scale", type=float, default=1.0)
    parser.add_argument("--transport", choices=("auto", "ch9329", "sendinput"), default="auto")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baudrate", type=int, default=None)
    parser.add_argument("--dry", action="store_true", help="硬件空跑：不真正发包（联调用）")
    parser.add_argument("--hud", action="store_true", help="同步打开只读 HUD 便于实机观察")
    parser.add_argument("--log-dir", default="logs/replays", help="现场 .jsonl 保存目录")
    parser.add_argument("--waypoints", default=None, help="航点文件（默认 config/waypoints.json）")
    parser.add_argument("--profile", default=None, help="physics_profile.json 路径")
    parser.add_argument("--seconds", type=float, default=0.0, help="运行 N 秒后自动收工（0=一直跑）")
    parser.add_argument("--no-hotkey", action="store_true", help="不注册 F12/Ctrl+F12 热键")
    parser.add_argument("--no-vision", action="store_true", help="不启用 T4.1 视觉适配层（回归阶段三跑图用）")
    parser.add_argument("--no-cv", action="store_true", help="不启用 T4.2 CV 人物定位（缺模板时本来就自动降级）")
    parser.add_argument("--no-combat", action="store_true", help="只跑图不打怪（关闭 T4.5 Combat 抢占）")
    parser.add_argument("--combat-profile", default=None, help="combat_profile.json 路径")
    parser.add_argument("--safety-profile", default=None, help="safety_profile.json 路径")
    parser.add_argument("--event-profile", default=None, help="event_profile.json 路径")
    parser.add_argument("--watchdog-profile", default=None, help="watchdog_profile.json 路径")
    parser.add_argument("--no-safety", action="store_true", help="关闭 T5.1 Safety 安全锁与状态栏读取")
    parser.add_argument("--no-event", action="store_true", help="关闭 T5.3 Event 地图事件（红点/符文/掉落）")
    parser.add_argument("--no-watchdog", action="store_true", help="关闭 T5.4 异常看门狗（软卡死/零击杀/心跳）")
    parser.add_argument("--no-override", action="store_true", help="关闭 T5.1 OverrideGuard 外部接管服务")
    parser.add_argument("--no-buff", action="store_true", help="关闭 T6.3 Buff 定时续杯与击退守卫")
    parser.add_argument(
        "--no-shm", action="store_true", help="关闭 LKVM v1 共享内存采集输出（UnifiedMonitor 测谎用）"
    )
    parser.add_argument("--shm-profile", default=None, help="shm_profile.json 路径")
    parser.add_argument("--no-mcp", action="store_true", help="关闭 MCP 诊断服务（AI 读取/受控操作）")
    parser.add_argument("--mcp-port", type=int, default=None, help="MCP 监听端口（默认取 mcp_profile.json）")
    parser.add_argument("--mcp-profile", default=None, help="mcp_profile.json 路径")
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="启动后立即巡逻/打怪；默认进入待命，需在控制面板点“恢复运行”",
    )
    parser.add_argument("--offscreen", action="store_true", help="无显示器环境（自检用）")
    args = parser.parse_args(argv)

    if args.offscreen:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from engine import PerceptionEngine
    from mode_profile import (
        materialize_effective_profile,
        normalize_mode,
        single_overlay_calibrated,
    )

    config_dir = Path(__file__).resolve().parent / "config"
    hardware = load_hardware_profile()
    mode = normalize_mode(args.mode if args.mode not in (None, "auto") else hardware.get("mode", "dual"))
    expected_source = "wgc" if mode == "single" else "card"
    if args.source in (None, "auto"):
        resolved_source = expected_source
    else:
        resolved_source = str(args.source)
        if resolved_source != expected_source:
            print(
                f"[warn] --source {resolved_source} 与运行模式 {mode} 不一致，按命令行调试参数执行"
            )
    if args.transport in (None, "auto"):
        resolved_transport = (
            "sendinput"
            if (mode == "single" or resolved_source == "wgc")
            else str(hardware.get("transport", "ch9329"))
        )
    else:
        resolved_transport = str(args.transport)
    args.mode = mode
    args.source = resolved_source
    args.transport = resolved_transport

    base_profile_path = Path(args.profile) if args.profile else DEFAULT_PROFILE_PATH
    effective_profile_path = materialize_effective_profile(
        mode, base_path=base_profile_path, config_dir=config_dir
    )
    if mode == "single" and not single_overlay_calibrated(config_dir):
        shared_lag = read_json(effective_profile_path, {}).get("obs_lag")
        print(
            f"[warn] 单机模式尚未做独立物理标定（config/mode_profiles/single.json 缺 obs_lag），"
            f"当前沿用共享 obs_lag={shared_lag}；请先到标定页跑一次单机标定并应用"
        )

    source = _build_source(args, mode=mode, hardware=hardware)
    service = _build_input(args, source=source, mode=mode, hardware=hardware)
    box: dict[str, BotRuntime] = {}

    # T7.1 LKVM v1 共享内存旁路：供 UnifiedMonitor 以「共享内存采集」读取原始画面。
    # 建段失败只降级（不影响采集/跑图/打怪），绝不让可选输出阻断主链路。
    shm_publisher = None
    if not args.no_shm:
        try:
            candidate = ShmFramePublisher(profile_path=args.shm_profile)
        except Exception as exc:
            print(f"[warn] LKVM 共享内存输出配置无效（不启用）: {type(exc).__name__}: {exc}")
        else:
            if candidate.enabled:
                shm_publisher = candidate
            else:
                print("[info] LKVM 共享内存输出已在 shm_profile.json 中关闭")

    def _state_provider():
        current = box.get("runtime")
        if current is None:
            return ("Idle", "IDLE", {})
        owner, nav_state = current.control_state()
        # 第三项：Brain/Combat/Safety/接管/连接运行态，供 HUD 顶栏与视觉监控页显示。
        return (
            owner,
            nav_state,
            {
                "combat": current.combat_state(),
                "override": current.override_state(),
                "runtime": current.runtime_state(),
                "route": current.route_state(),
                "shm": None if shm_publisher is None else shm_publisher.state(),
            },
        )

    def _heavy_enabled() -> bool:
        current = box.get("runtime")
        if current is None:
            return True
        checker = getattr(current, "heavy_perception_enabled", None)
        return True if not callable(checker) else bool(checker())

    engine = PerceptionEngine(
        source=source,
        data_root=args.data_root,
        display_scale=args.display_scale,
        initial_map_id=args.map_id,
        keys_provider=service.get_pressed_keys,
        state_provider=_state_provider,
        heavy_enabled_provider=_heavy_enabled,
        publish_hz=15.0,
        enable_vision=not args.no_vision,
        enable_cv=not args.no_cv,
        enable_status_bar=not args.no_safety,
        enable_alerts=not args.no_safety,
        safety_profile_path=args.safety_profile,
        shm_publisher=shm_publisher,
        physics_profile_path=effective_profile_path,
    )
    if engine.vision_error:
        # 视觉层降级必须看得见，否则「没打怪」会被误判成别的原因。
        print(f"[warn] 视觉层未启用: {engine.vision_error}")
    elif engine.vision is not None and engine.vision.provider_note:
        print(f"[run] YOLO 推理执行器: {engine.vision.provider_note}")
    if engine.cv_error:
        print(f"[warn] CV 人物定位未启用: {engine.cv_error}")
    elif engine.cv is not None and engine.cv.degraded_reason:
        # 缺模板是预期内的降级：CV 定位缺席，YOLO 主角色框照常工作。
        print(f"[info] CV 人物定位降级（不影响主链路）: {engine.cv.degraded_reason}")
    if engine.status_bar_error:
        print(f"[warn] 状态栏读取未启用（Safety 将无法吃药/遮挡停手）: {engine.status_bar_error}")
    elif engine.status_bar is not None and engine.status_bar.enabled:
        print("[run] 状态栏读取: HSV 10Hz 快通道已启用（OCR 未接时自动降级）")
    if engine.alerts_error:
        print(f"[warn] 弹窗告警未启用: {engine.alerts_error}")
    elif engine.alerts is not None and not engine.alerts.available:
        print(f"[info] 测谎/掉线弹窗模板缺失（降级）: {list(engine.alerts.missing)}")
    elif engine.alerts is not None and engine.alerts.available:
        print(f"[run] 弹窗告警模板: {list(engine.alerts.templates)}")
    if engine.rune_error:
        print(f"[warn] 符文检测未启用: {engine.rune_error}")
    elif engine.rune is not None and not engine.rune.available:
        print(f"[info] 小地图符文模板缺失（降级）: {engine.rune.reason}")
    elif engine.rune is not None and engine.rune.available:
        print("[run] 小地图符文模板已加载")

    def _vision_status() -> str:
        """预览页状态行：实际推理执行器 + CV 降级原因。"""
        parts: list[str] = []
        vision = engine.vision
        if vision is not None and vision.provider_note:
            parts.append(f"YOLO={vision.provider_note}")
        if engine.cv_error:
            parts.append(f"CV={engine.cv_error}")
        elif engine.cv is not None and engine.cv.degraded_reason:
            parts.append(f"CV={engine.cv.degraded_reason}")
        return "  ".join(parts)

    hotkey = None
    if not args.no_hotkey:
        from input.hotkey import EmergencyHotkey

        hotkey = EmergencyHotkey(lambda: None)  # 回调在 runtime 建好后替换
    runtime = BotRuntime(
        engine,
        service,
        profile_path=effective_profile_path,
        mode=mode,
        base_physics_path=base_profile_path,
        config_dir=config_dir,
        waypoint_path=args.waypoints,
        combat_profile_path=args.combat_profile,
        safety_profile_path=args.safety_profile,
        event_profile_path=args.event_profile,
        watchdog_profile_path=args.watchdog_profile,
        enable_combat=not args.no_combat,
        enable_safety=not args.no_safety,
        enable_event=not args.no_event,
        enable_watchdog=not args.no_watchdog,
        enable_override=not args.no_override,
        enable_buff=not args.no_buff,
        hotkey=hotkey,
        auto_start=args.autostart,
    )
    if runtime.brain_error:
        print(f"[warn] Combat 未启用（只跑图）: {runtime.brain_error}")
    if runtime.watchdog_error:
        print(f"[warn] 看门狗未启用: {runtime.watchdog_error}")
    elif runtime.watchdog is not None:
        print(f"[run] 异常看门狗已启用: {runtime.watchdog_state()}")
    if runtime.event_error:
        print(f"[warn] Event 未启用: {runtime.event_error}")
    elif runtime.event is not None and runtime.event.enabled:
        print("[run] Event 地图事件已启用（红点/符文/掉落，按 event_profile 配置）")
    if runtime.safety_error:
        print(f"[warn] Safety 未启用: {runtime.safety_error}")
    elif runtime.safety is not None:
        safety_state = runtime.safety.state()
        if safety_state.get("reconnect_error"):
            print(f"[warn] 断线重连未启用: {safety_state['reconnect_error']}")
        else:
            reconnect = safety_state.get("reconnect") or {}
            if reconnect.get("enabled"):
                print(
                    f"[run] 断线重连: {reconnect.get('step_total', 0)} 步"
                    f" auto={reconnect.get('auto_reconnect')}"
                )
    if runtime.override_error:
        print(f"[warn] OverrideGuard 未启用: {runtime.override_error}")
    if runtime.buff_error:
        print(f"[warn] Buff/击退守卫未启用: {runtime.buff_error}")
    elif runtime._buff is not None and runtime._buff.enabled:  # noqa: SLF001
        print("[run] Buff 定时续杯已启用（安全窗口内 NAV 优先级执行）")
        for item in runtime._buff.describe():  # noqa: SLF001
            if item["enabled"]:
                print(
                    f"      - {item['name']}: keys={list(item['keys'])}"
                    f" 每 {item['interval_sec']:.0f}s，首延迟 {item['first_delay_sec']:.0f}s"
                )
    box["runtime"] = runtime
    if hotkey is not None:
        # F12 = 收工：先急停全松键，再请求退出（退出路径会再兜一次 key_up_all 并存档）。
        hotkey._callback = lambda: _request_exit("f12")  # noqa: SLF001

    stop_flag = {"stop": False, "tag": "normal"}

    def _request_exit(tag: str) -> None:
        if not stop_flag["stop"]:
            stop_flag["tag"] = tag
        stop_flag["stop"] = True
        runtime.emergency_stop(tag)

    def _on_signal(signum, frame) -> None:
        _request_exit("signal")

    for name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), _on_signal)
            except (ValueError, OSError):
                pass

    log_dir = Path(args.log_dir)
    exit_code = 0
    mcp_server = None
    app = None
    try:
        runtime.start()
        engine.start()
        if shm_publisher is not None:
            shm_state = shm_publisher.state()
            if not shm_state["active"]:
                print(
                    f"[warn] LKVM 共享内存输出启动失败（不影响主链路）: "
                    f"{shm_publisher.last_error or engine.shm_error or 'unknown'}"
                )
            else:
                print(
                    f"[run] LKVM 共享内存输出: name={shm_state['name']!r} pid={shm_state['pid']} "
                    f"slot={shm_state['slot_size']}B @ {shm_state['target_fps']:g}fps"
                )
        # MCP 诊断服务：只读快照/日志 + 白名单指令（经 CommandInbox 单通道）。
        from ui_tools.mcp_server import McpServer, load_mcp_profile

        mcp_profile = load_mcp_profile(args.mcp_profile)
        if args.mcp_port is not None:
            mcp_profile["port"] = int(args.mcp_port)
        if args.no_mcp:
            mcp_profile["enabled"] = False
        if mcp_profile["enabled"]:
            mcp_server = McpServer(
                runtime_provider=lambda: box.get("runtime"),
                snapshot_provider=engine.latest_snapshot,
                frame_provider=engine.latest_frame,
                command_sink=runtime.command_inbox.post,
                engine=engine,
                log_bus=get_bus(),
                config_dir=Path(__file__).resolve().parent / "config",
                log_dir=log_dir,
                host=mcp_profile["host"],
                port=mcp_profile["port"],
                token=mcp_profile["token"],
                allow_commands=mcp_profile["allow_commands"],
                allow_test_keys=mcp_profile["allow_test_keys"],
                allow_frame=mcp_profile["allow_frame"],
            )
            if mcp_server.start():
                print(
                    f"[run] MCP 诊断服务: http://{mcp_server.host}:{mcp_server.port}/mcp "
                    "（只读快照/日志/画面 + 白名单指令）"
                )
            else:
                print(f"[warn] MCP 未启用: {mcp_server.error}")
                mcp_server = None
        if not args.autostart:
            print(
                "[run] 已进入待命状态：采集/共享内存/外部接管已启动；"
                "点控制面板“恢复运行”开始巡逻/打怪（或下次加 --autostart）"
            )
        time.sleep(0.15)  # 给热键线程一点时间完成注册，才能报到真实组合
        if runtime.hotkey_warning:
            print(f"[warn] {runtime.hotkey_warning}")
        elif runtime.hotkey is not None and runtime.hotkey.combination:
            print(f"[run] 急停热键 = {runtime.hotkey.combination}")
        guard = runtime.override_guard
        if guard is not None and guard.port:
            print(f"[run] OverrideGuard 监听 {guard.host}:{guard.port} (NDJSON, OVERRIDE=90 租约)")
        elif runtime.override_error:
            print(f"[warn] OverrideGuard 监听失败: {runtime.override_error}")
        configured = load_waypoints(args.map_id or engine.map_id, args.waypoints)
        capture_info = engine.capture_status()
        capture_note = capture_info.get("note") or capture_info.get("backend") or "unknown"
        print(f"[run] 采集源协商: {capture_note}（实测取帧见 MCP capture_status.pump_fps）")
        effective_lag = read_json(effective_profile_path, {}).get("obs_lag")
        print(
            f"[run] mode={mode} source={args.source} transport={args.transport}"
            f" obs_lag={effective_lag} dry={args.dry} hud={args.hud} 航点={len(configured)} 个"
        )
        if mode == "single":
            print(
                f"[run] 单机标定文件: {config_dir / 'mode_profiles' / 'single.json'}"
                f"（生效 profile: {effective_profile_path.name}）"
            )
        if not configured:
            print(
                "[warn] 当前地图没有配置航点（config/waypoints.json）；识别到地图后将优先按 "
                "spawn_profile 从 data/spawns 自动生成，仍无数据则按 no_waypoint 停手"
            )

        if args.hud:
            from PySide6 import QtCore, QtWidgets

            from input.manual_control import ManualController
            from perception.capture_source import load_capture_profile
            from planner.map_compiler import DEFAULT_COMPILED_ROOT, load_compiler_params
            from planner.topology_cache import TopologyCache
            from ui_tools.hud import HudWindow

            # HUD 拓扑缓存随配置/门派/瞬移开关变化自动重建：保存设置后无需重启，
            # 拓扑图上的 TELEPORT 边会按新的“职业+启用+按键”门禁立即显示/消失。
            watch_paths = [
                Path(effective_profile_path),
                config_dir / "character_profile.json",
                config_dir / "platform_profile.json",
            ]
            if mode == "single":
                watch_paths.append(config_dir / "mode_profiles" / "single.json")
            compiled_state: dict = {"signature": None, "cache": None}

            def _compiled_cache():
                signature = []
                for path in watch_paths:
                    try:
                        stat = path.stat()
                        signature.append((str(path), stat.st_mtime_ns, stat.st_size))
                    except OSError:
                        signature.append((str(path), 0, 0))
                sig = tuple(signature)
                if sig != compiled_state["signature"]:
                    try:
                        compiler_params = load_compiler_params(effective_profile_path)
                    except Exception:
                        compiler_params = None
                    compiled_state["cache"] = TopologyCache(
                        params=compiler_params, compiled_root=DEFAULT_COMPILED_ROOT
                    )
                    compiled_state["signature"] = sig
                return compiled_state["cache"]

            def compiled_provider(map_id: int):
                try:
                    cache = _compiled_cache()
                    return None if cache is None else cache.load(int(map_id))
                except (OSError, ValueError, KeyError):
                    return None

            capture = load_capture_profile()
            if args.source == "card":
                roi = capture.get("roi") or (0, 0, capture["width"], capture["height"])
                manual = ManualController(
                    runtime.arbiter,
                    frame_size=(int(roi[2]), int(roi[3])),
                    screen_size=(int(capture["width"]), int(capture["height"])),
                    frame_origin=(int(roi[0]), int(roi[1])),
                    geometry_provider=engine.capture_geometry,
                )
            else:
                win = capture.get("window_size") or (1366, 768)
                single_manual_callback = None
                if mode == "single":
                    def single_manual_callback(active: bool) -> bool:  # noqa: ANN001
                        # 本机游戏只响应前台 SendInput（后台 PostMessage 会被忽略）：
                        # 接管时保持前台直控，由 HUD 置顶悬浮展示预览并转发鼠标。
                        service.set_background_input(False)
                        if active:
                            return bool(service.ensure_focus())
                        return True
                manual = ManualController(
                    runtime.arbiter,
                    frame_size=(int(win[0]), int(win[1])),
                    screen_size=(int(win[0]), int(win[1])),
                    frame_origin=(0, 0),
                    geometry_provider=engine.capture_geometry,
                    input_mode_callback=single_manual_callback,
                )

            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
            window = HudWindow(
                snapshot_provider=engine.latest_snapshot,
                topology_provider=engine.topology,
                compiled_provider=compiled_provider,
                on_close=lambda: _request_exit("hud_closed"),
                frame_provider=engine.latest_frame,
                snapshot_frame_provider=engine.latest_snapshot_frame,
                minimap_geometry_provider=engine.minimap_geometry,
                refresh_hz=15.0,
                vision_status_provider=_vision_status,
                command_sink=runtime.command_inbox.post,
                penalty_provider=runtime.penalties_snapshot,
                manual=manual,
                config_dir=config_dir,
                single_mode=(mode == "single"),
            )
            window.show()

            timer = QtCore.QTimer()
            timer.setInterval(100)
            started = time.perf_counter()

            def _poll() -> None:
                elapsed = time.perf_counter() - started
                if stop_flag["stop"] or (args.seconds > 0 and elapsed >= args.seconds):
                    if not stop_flag["stop"]:
                        _request_exit("seconds")
                    window.close()
                    app.quit()

            timer.timeout.connect(_poll)
            timer.start()
            app.exec()
        else:
            started = time.perf_counter()
            while not stop_flag["stop"]:
                time.sleep(0.1)
                if args.seconds > 0 and time.perf_counter() - started >= args.seconds:
                    _request_exit("seconds")
    except KeyboardInterrupt:
        _request_exit("keyboard")
    except Exception as exc:  # 任何异常都必须收工并存档，绝不留下按住的键
        print(f"[error] {type(exc).__name__}: {exc}")
        exit_code = 1
        _request_exit("exception")
    finally:
        # 顺序很关键：先停 MCP 入口，再停主循环并全松键，最后存现场与释放采集/串口。
        if mcp_server is not None:
            try:
                mcp_server.stop()
            except Exception:
                pass
        try:
            runtime.stop()
        finally:
            try:
                service.key_up_all()
            finally:
                try:
                    service.close()
                finally:
                    try:
                        engine.stop()
                    finally:
                        # 兜底：即使 engine.stop 提前抛错，也必须写 pid=0 并释放命名段。
                        if shm_publisher is not None:
                            shm_publisher.stop()
        if shm_publisher is not None and shm_publisher.publishes == 0 and shm_publisher.last_error:
            print(f"[warn] LKVM 共享内存输出未发布任何帧: {shm_publisher.last_error}")
        _save_replay(runtime, log_dir, runtime.map_id or args.map_id, stop_flag["tag"])
        print(f"[exit] tag={stop_flag['tag']} plans={runtime.plans} ticks={runtime.ticks}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
