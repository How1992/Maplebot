"""第 5 层运动执行：把 ``RoutePlan`` 一步步走稳（T3.4）。

四段微状态机（每条 ``RouteStep`` 独立跑一遍）::

    ALIGN ──► EXEC ──► CRESTING ──► SETTLE ──► 下一条
      └──────────┴──────────┴──────────┴──► REPLAN（交回上层重规划）

职责边界：
- 只消费 ``WorldState``（第 2 层）与 ``RoutePlan``（第 3 层），只产出 ``KeyRequest(NAV)``；
- **不碰** ``InputService`` / 截图 / 硬件；发包由 ``submit`` 回调交给第 6 层仲裁器；
- 纯 Python、自累计时间（``update(world, dt)``），可离线单测与回放。

静态边 vs 惯性边（T3.4 核心分流）：
- ``is_static=True``（原地跳、贴绳爬）：``ALIGN`` 用 ``eff_x``（延迟补偿后的位置）判距离，
  先松键滑停，站稳后再用占空比点按微步靠近并停在起跳点，站稳后才进 ``EXEC``；
  JUMP/ROPE_GRAB 的 takeoff_range 很宽时只要已在安全窗内就原地起跳，不再硬走中点；
- ``is_static=False``（宽台助跑跳、斜跳抓绳）：``ALIGN`` 只保证在助跑侧，进 ``EXEC`` 后
  **不断方向键**，用 ``eff_x``（延迟补偿后的位置）判起跳窗，命中就叠加 jump 吃满惯性。

兜底（T3.4 验收项）：
- ``CRESTING`` 用有符号区间 ``dst_y - cresting_top ≤ wy ≤ dst_y + cresting_bottom`` 判到顶；
- 撞墙（``wall_window_sec`` 内位移 < ``wall_stuck_px``）先反向轻拉 ``wall_reverse_sec`` 再 REPLAN；
- 脱困跳发射后进入 ``STUCK_JUMP_WAIT`` 保护窗，窗内**禁止**松键与 REPLAN；
- ``watchdog_sec`` 无进展 → 脱困跳 + 保护窗 → REPLAN；``step_timeout_sec`` 单步总超时 → REPLAN。

所有阈值来自 ``config/physics_profile.json`` 的 ``navigator`` 段，代码零硬编码。
"""

from __future__ import annotations

import json
import math
import sys

from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import KeyRequest, RoutePlan, RouteStep, WorldState
from motion.character_actions import CharacterActions
from teleport_policy import (
    direction_pre_hold_sec,
    horizontal_teleport_direction,
    sample_cooldown_sec,
    sample_press_sec,
    up_post_hold_sec,
)
from mobility_profile import disabled_mobility_params, normalize_mobility_section

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"

# 爬绳对齐搜索偏移（相对绳轴，单位像素）：小地图定位存在量化误差，
# 单次绝对对齐可能停在绳轴外抓不到梯子；按偏移逐次试探直到真正挂上绳。
_CLIMB_SEARCH_OFFSETS = (0.0, -8.0, 8.0, -16.0, 16.0, -24.0, 24.0)
# 抓绳探测等待时间（秒）：按住上/下后多久没检测到挂绳/爬升就换下一个偏移。
_CLIMB_GRAB_PROBE_SEC = 0.28
# 向上瞬移边 takeoff_range 两端内缩的安全边距（px）：落点离目标平台边缘太近时
# 容易瞬移失败或落到中间小平台（如 P16→P9 落在 P9 右沿 18px 处、P16→P10 落在
# P10 左沿 18px 处随后滑落到 P12）。
_TELEPORT_ALIGN_MARGIN_PX = 60.0

# 状态名与 ``UIStateSnapshot.nav_state`` 完全一致。
IDLE = "IDLE"
ALIGN = "ALIGN"
EXEC = "EXEC"
CRESTING = "CRESTING"
SETTLE = "SETTLE"
REPLAN = "REPLAN"

_PHASES = frozenset({ALIGN, EXEC, CRESTING, SETTLE})

# 可能造成落地大位移的步骤动作：宽限期内即使紧接着完成一个很短的 WALK 步骤，
# 也要保留该落地动作归因，避免下一帧被击退守卫误判。
_LANDING_GRACE_ACTIONS = frozenset(
    {"JUMP", "DOWN_JUMP", "DROP", "TELEPORT", "ROPE_GRAB", "ROPE_CHAIN"}
)

_REQUIRED_KEYS = (
    "align_stop_px",
    "climb_align_px",
    "align_vx_stop_px",
    "align_tap_px",
    "tap_press_sec",
    "tap_release_sec",
    "runup_px",
    "jump_hold_sec",
    "down_hold_sec",
    "inertia_vx_floor_px",
    "grab_window_px",
    "cresting_top_px",
    "cresting_bottom_px",
    "cresting_dx_px",
    "settle_vx_px",
    "settle_frames",
    "wall_stuck_px",
    "wall_window_sec",
    "wall_reverse_sec",
    "stuck_jump_wait_sec",
    "watchdog_sec",
    "walk_stall_sec",
    "progress_px",
    "step_timeout_sec",
    "replan_cooldown_sec",
    "arrive_px",
    "key_ttl_sec",
)


def load_navigator_params(path: Path | str | None = None) -> dict:
    """读取 ``navigator`` 段全部阈值；缺字段直接报错，不兜底。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("navigator")
    if not isinstance(section, dict):
        raise ValueError("physics_profile 缺少 navigator 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"navigator 缺少字段: {missing}")
    params = {key: float(section[key]) for key in _REQUIRED_KEYS}
    # 可选字段：爬绳到端后的 disembark 收尾时长（老配置/测试夹具未写时用默认 0.3s）。
    params["climb_disembark_sec"] = float(section.get("climb_disembark_sec", 0.3))
    # 可选字段：贴边落台后的额外静置时长（给 Combat 先手击杀落点旁的怪）。
    params["edge_settle_sec"] = float(section.get("edge_settle_sec", 0.0))
    # 可选字段：落点有怪占位时的最大等待时长。
    params["landing_wait_sec"] = float(section.get("landing_wait_sec", 1.5))
    # 可选字段：起跳/抓绳前，身边该半径内仍有怪物时先等待 Combat 清理（防助跑中被受击吞跳）。
    params["mob_guard_radius_px"] = float(section.get("mob_guard_radius_px", 80.0))
    # 可选字段：起跳/抓绳发射后等待观测确认的总时长（覆盖感知/识别滞后，
    # 避免观测还没反映离地就误判“未起跳”而反向刹车、与真实空中状态脱节）。
    params["jump_confirm_sec"] = float(section.get("jump_confirm_sec", 0.35))
    # 可选字段：↓+跳 发出后等待观测确认离台的时长（需覆盖 125px 下落 + 感知滞后；
    # 过短会在角色刚起跳/下落途中误判 down_jump_failed 并重规划/误触发击退守卫）。
    params["down_jump_confirm_sec"] = float(section.get("down_jump_confirm_sec", 0.65))
    # 可选字段：惯性边按「预判起跳点 src_x」触发时，提前量覆盖一帧感知/按键延迟；
    # 避免等位置完全越过最优点后才按跳，也避免在窗口入口侧过早起跳。
    params["inertia_jump_lead_px"] = float(section.get("inertia_jump_lead_px", 10.0))
    # 可选字段：单点向上跳且起跳点贴近前进侧台沿时的提前触发量（覆盖按键/识别滞后）。
    params["edge_jump_lead_px"] = float(section.get("edge_jump_lead_px", 14.0))
    # 可选字段：惯性助跑最后保护距离（距预判起跳点该距离内禁止 Combat 抢占，
    # 避免起跳键被战斗取消/滑出台沿；保护圈外应放行 Combat 先手清怪）。
    params["runup_guard_px"] = float(section.get("runup_guard_px", 8.0))
    # 可选字段：抓绳/下跳/攀爬的 ALIGN 对齐走位阶段，离起跳点超过该距离时放行
    # Combat 原地出招（0 表示关闭）；贴近起跳点后重新锁定，避免长途对齐白走不攻击。
    params["align_preempt_gap_px"] = max(0.0, float(section.get("align_preempt_gap_px", 80.0)))
    # 可选字段：计划内跳跃/下跳/瞬移/抓绳落地后短暂把位移归类为原动作，
    # 避免落地大位移或切到下一步 ALIGN 的瞬间被击退守卫误判为被怪击退。
    params["landing_knockback_grace_sec"] = max(
        0.0, float(section.get("landing_knockback_grace_sec", 0.35))
    )
    # 下跳对齐参数：略放宽停止/点按窗并加入速度滞回，避免近窗反复 coast/brake/tap 震荡。
    params["down_align_stop_px"] = max(0.0, float(section.get("down_align_stop_px", 12.0)))
    params["down_align_tap_px"] = max(
        params["down_align_stop_px"], float(section.get("down_align_tap_px", 18.0))
    )
    params["down_align_vx_stop_px"] = max(
        0.0, float(section.get("down_align_vx_stop_px", 20.0))
    )
    params["down_align_vx_exit_px"] = max(
        params["down_align_vx_stop_px"],
        float(section.get("down_align_vx_exit_px", 34.0)),
    )
    # 制动距离系数：高速接近起跳窗时按 vx*lead_sec 提前松键滑停，
    # 覆盖按键/观测延迟；制动区只加 stop 容差，避免把点按区重复叠进提前量。
    params["down_align_brake_lead_sec"] = max(
        0.0, float(section.get("down_align_brake_lead_sec", 0.12))
    )
    # 下跳起跳速度门：位于宽起跳窗内、速度不超过该值且距窗两侧留足下落水平
    # 滑行余量时可直接起跳，不必死等 vx 降到 down_align_vx_stop_px 反复 coast/brake。
    params["down_jump_exec_vx_px"] = max(
        0.0, float(section.get("down_jump_exec_vx_px", 45.0))
    )
    params["down_jump_exec_drift_sec"] = max(
        0.0, float(section.get("down_jump_exec_drift_sec", 0.35))
    )
    # 可选：Navigator 因 grab_lost / off_src_platform / down_jump_stalled 重规划后，
    # 击退守卫短暂豁免，避免抓绳失败掉落的大位移被误判成被怪击退。
    params["replan_knockback_grace_sec"] = max(
        0.0, float(section.get("replan_knockback_grace_sec", 0.5))
    )
    # 失败重规划后未落地期间延长击退豁免的最大兜底时长（防止无限豁免）。
    params["replan_knockback_air_max_sec"] = max(
        0.0, float(section.get("replan_knockback_air_max_sec", 2.0))
    )
    # TELEPORT ALIGN 阶段机会瞬移单步上限与无进展门限：连续发起仍不缩短剩余距离时
    # 回退普通步行，避免被 preempt_starved / teleport_missed 拖死。
    params["teleport_align_max_walk_tp"] = max(
        0, int(section.get("teleport_align_max_walk_tp", 2))
    )
    params["teleport_align_min_progress_px"] = max(
        0.0, float(section.get("teleport_align_min_progress_px", 24.0))
    )
    # TELEPORT 宽起跳窗收尾速度门：安全窗本身已内缩留足余量，向上瞬移不受水平
    # 速度影响，速度不超过该值且在窗内即可直接起手，不再先 coast 滑停到静止。
    params["teleport_align_exec_vx_px"] = max(
        0.0, float(section.get("teleport_align_exec_vx_px", 70.0))
    )
    # 爬绳原地卡死时先退回对齐换偏移重试的次数，超过后交回上层加权换边。
    params["climb_stall_align_retries"] = max(
        0, int(section.get("climb_stall_align_retries", 1))
    )
    # 长距离 WALK 动态单步超时：按水平距离/步行速度估算并留余量，设最大上限；
    # 短步与其他动作仍沿用原 step_timeout_sec。
    params["walk_speed_px"] = max(
        1.0, float(profile.get("walk_speed", section.get("walk_speed_px", 132.6)))
    )
    params["step_timeout_walk_factor"] = max(
        1.0, float(section.get("step_timeout_walk_factor", 1.1))
    )
    params["step_timeout_walk_margin_sec"] = max(
        0.0, float(section.get("step_timeout_walk_margin_sec", 3.0))
    )
    params["step_timeout_walk_max_sec"] = max(
        params["step_timeout_sec"],
        float(section.get("step_timeout_walk_max_sec", 30.0)),
    )
    # 惯性助跑速度不足连续重试：每次重试把助跑起点额外后移，超过次数重规划而非无限蹭。
    params["runup_max_retries"] = max(
        0, int(section.get("runup_max_retries", 5))
    )
    params["runup_retry_extra_px"] = max(
        0.0, float(section.get("runup_retry_extra_px", 24.0))
    )
    # 惯性抓绳起跳高度容差：斜坡上若提前在低于计划起跳面的位置起跳会抓空，
    # 脚底比 step.src_y 低超过该容差时继续沿起跳方向压到等高再跳。
    params["rope_takeoff_height_tol_px"] = max(
        0.0, float(section.get("rope_takeoff_height_tol_px", 4.0))
    )
    # 长距离抓绳/爬绳动态单步超时用的保守攀爬速度（px/s）：ROPE_GRAB 步骤同时包含
    # 走向起跳点与整段绳高攀爬，固定 10s 容易在绳顶收尾前误触发 step_timeout。
    params["climb_speed_px"] = max(
        1.0, float(section.get("climb_speed_px", 60.0))
    )
    # 爬绳 disembark 单帧高度/平台抖动滞回帧数：避免 disembark_until 反复清零导致抖动。
    params["climb_disembark_miss_frames"] = max(
        0, int(section.get("climb_disembark_miss_frames", 3))
    )
    if params["settle_frames"] < 1:
        raise ValueError("navigator.settle_frames 必须 ≥ 1")
    if params["watchdog_sec"] <= 0 or params["step_timeout_sec"] <= 0:
        raise ValueError("watchdog_sec / step_timeout_sec 必须为正")
    return params


# 可选的法师瞬移配置：physics_profile.json 的 teleport 段；缺省=关闭。
# 实际渲染/校验统一走 mobility_profile.normalize_mobility_section，保证与角色配置同源。
def disabled_teleport_params() -> dict:
    return disabled_mobility_params()


def load_teleport_params(
    path: Path | str | None = None, *, section: dict | None = None
) -> dict:
    """读取可选 ``teleport`` 段（旧 physics_profile 只读兼容回退）；缺失返回 disabled。

    生产链路以 ``character_profile.json`` 的 ``mobility`` 段为唯一真源：
    runtime 用 ``mobility_profile.load_mobility_config`` 加载后经 ``Navigator(teleport=...)``
    注入；本函数仅供离线单测/旧配置夹具回退使用，避免双份配置漂移。
    """
    if section is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
        raw = profile.get("teleport")
    else:
        raw = section
    if raw is None:
        return disabled_teleport_params()
    if not isinstance(raw, dict):
        raise ValueError("physics_profile.teleport 必须是对象")
    return normalize_mobility_section(raw)


@dataclass(frozen=True)
class NavResult:
    """一帧输出，供引擎 / HUD / 回放消费。"""

    state: str
    keys: tuple[str, ...]
    step_index: int
    step_total: int
    finished: bool = False
    replan: bool = False
    reason: str = ""


@dataclass
class _StepCtx:
    """单条 ``RouteStep`` 的执行上下文。"""

    step: RouteStep
    index: int
    total: int
    phase: str = ALIGN
    elapsed: float = 0.0
    # 步骤开始时的横向位置：用于动态估算抓绳/爬绳单步超时（含走向起跳点距离）。
    start_wx: float | None = None
    jumped: bool = False
    jump_until: float = 0.0
    # 发射确认截止时刻：按键已发出但感知尚未反映离地/触绳时的等待宽限。
    takeoff_confirm_until: float = 0.0
    down_done: bool = False
    need_runup: bool = False
    runup_retries: int = 0
    # ROPE_GRAB 硬超时与连续原地起跳失败计数：防止 grab_jump_hold/grab_confirm_wait
    # 因状态残留或反复未挂绳长时间按住方向+跳+上。
    rope_deadline: float = 0.0
    rope_jump_started_at: float | None = None
    rope_jump_elapsed0: float = 0.0
    rope_jump_attempts: int = 0
    rope_same_spot_retries: int = 0
    rope_last_jump_pos: tuple[float, float] | None = None
    # 爬绳原地卡死后退回对齐换偏移的已用次数（有限重试，超过交回上层）。
    climb_stall_retries: int = 0
    tap_until: float = 0.0
    tap_on: bool = False
    tap_dir: int = 0
    down_slow: bool = False
    down_braking: bool = False
    reversed: bool = False
    reverse_until: float = 0.0
    guard_until: float = 0.0
    settle_hits: int = 0
    progress_x: float | None = None
    progress_ts: float = 0.0
    # 撞墙检测专用锚点：与无进展看门狗 progress_x/progress_ts 解耦，互不喂狗。
    stuck_x: float | None = None
    stuck_ts: float = 0.0
    # 源平台不一致（视觉瞬时滞后/瞬移落台滞后）的起始时刻：持续超过阈值才判 off_src。
    src_mismatch_at: float = 0.0
    grabbed: bool = False
    left_src: bool = False
    # 起跳发射瞬间的脚下高度：用于确认跳跃键是否真的把角色带离地面
    # （攻击后摇/受击会吞掉 jump 键，此时若直接进 CRESTING 继续按方向键会走出平台边缘）。
    jump_y0: float | None = None
    last_keys: tuple[str, ...] = ()
    # 爬绳抓取闭环：记录进入 EXEC 时的 Y 与探测截止时间，抓不到就换偏移重试。
    grab_y0: float | None = None
    grab_probe_deadline: float = 0.0
    # 向上 CLIMB 绳底高于台面（站按上够不到）时，探测超时后原地「跳+上」抓梯。
    climb_jump_at: float = 0.0
    climb_jump_tried: bool = False
    climb_search_idx: int = 0
    # 爬绳到端后继续按爬升方向收尾的截止时刻：防止绳端容差提前判定导致还挂在绳上就转 WALK。
    disembark_until: float = 0.0
    # 收尾期间单帧 Y/平台抖动导致 _climb_done 瞬态为 False 的连续命中计数。
    disembark_misses: int = 0
    # 落点有怪占位时的等待截止时刻：跳到/下跳到有怪蹲守的落点会被接触击退推下台，
    # 先原地等一会儿（怪巡逻走开或超时）再跳。
    landing_hold_until: float = 0.0
    # 进入 SETTLE 的时刻：贴边落台后多停一小会儿，给 Combat 抢在走位前击杀落点旁的怪。
    settle_entered: float = 0.0
    # ROPE_CHAIN 子状态机：当前第几根绳 + 阶段（entry_jump/entry_air/climb/side_jump/side_air/exit_jump/exit_air）
    chain_stage: int = 0
    chain_phase: str = "entry_jump"
    # 瞬移确认瞬态：起始坐标、按键时长截止与位移确认窗截止（TELEPORT 步骤 / WALK 加速共用）。
    tp_x0: float | None = None
    tp_y0: float | None = None
    tp_until: float = 0.0
    tp_confirm_until: float = 0.0
    # 瞬移按键相位机：pre(方向前置) -> press(方向+瞬移键) -> post(向上后置) -> confirm。
    tp_phase: str = ""
    tp_pre_until: float = 0.0
    tp_post_until: float = 0.0
    tp_press_sec: float = 0.0
    walk_tp_active: bool = False
    walk_tp_dir: int = 0
    # TELEPORT 步骤 ALIGN 阶段的机会瞬移计数/上次剩余距离/无进展停用标记。
    align_walk_tp_count: int = 0
    align_walk_tp_last_dist: float | None = None
    align_walk_tp_disabled: bool = False


class Navigator:
    """四段微状态机 + 兜底。``submit=None`` 时只产结果不发包（离线单测/回放）。"""

    def __init__(
        self,
        actions: CharacterActions | None = None,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        submit=None,
        *,
        teleport: dict | None = None,
        valid_keys: frozenset[str] | None = None,
    ) -> None:
        self._params = dict(params) if params is not None else load_navigator_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"navigator 缺少字段: {missing}")
        self._p = {
            key: float(value)
            for key, value in self._params.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        self._p.setdefault("climb_disembark_sec", 0.3)
        self._p.setdefault("edge_settle_sec", 0.0)
        self._p.setdefault("landing_wait_sec", 1.5)
        self._p.setdefault("mob_guard_radius_px", 80.0)
        self._p.setdefault("jump_confirm_sec", 0.35)
        self._p.setdefault("inertia_jump_lead_px", 10.0)
        self._p.setdefault("edge_jump_lead_px", 14.0)
        self._p.setdefault("runup_guard_px", 8.0)
        if teleport is None and isinstance(params, dict) and isinstance(params.get("teleport"), dict):
            teleport = params["teleport"]
        self._teleport = (
            load_teleport_params(section=teleport)
            if teleport is not None
            else load_teleport_params(profile_path)
        )
        self._teleport_enabled = bool(self._teleport["enabled"])
        self._teleport_available = self._teleport_enabled
        self._teleport_cooldown_until = 0.0
        # 统一瞬移位移识别窗：发键瞬间开启，覆盖按键序列与 guard_sec 余震宽限。
        self._teleport_guard_until = 0.0
        self._last_teleport_at = 0.0
        self._last_teleport_direction = ""
        self._teleport_landing_safe = None
        self._actions = (
            actions
            if actions is not None
            else CharacterActions(self._p["key_ttl_sec"], valid_keys=valid_keys)
        )
        self._submit = submit
        self._now = 0.0
        self._plan: RoutePlan | None = None
        self._ctx: _StepCtx | None = None
        self._last = NavResult(IDLE, (), 0, 0)
        # 最近完成的路线步骤动作与完成时刻：供击退守卫在落地宽限期内忽略合法大位移。
        self._last_completed_action = ""
        self._last_completed_at = 0.0
        # 攻击后摇锁：Combat 出招后的短时间内禁止起跳/抓绳（移动与对齐不受影响）。
        self._jump_block_until = 0.0
        # 同平台 WALK 机会瞬移抑制：刚出招且附近仍有存活/闪白怪时由组合根短暂置真，
        # 允许 Patrol 继续普通步行但禁止瞬移加速把角色从怪堆旁拉开。
        self._walk_teleport_suppressed = False
        # 平台边界查询（可选，(plat_id) -> (x_min, x_max)）：用于判断落点是否贴台沿。
        self._platform_bounds = None

    def set_platform_bounds(self, provider) -> None:
        """注入平台边界查询；None 表示不启用贴边落点判断。"""
        self._platform_bounds = provider

    def set_teleport_available(self, available: bool) -> None:
        """运行时瞬移可用开关（总开关/蓝量由组合根判定后注入）。"""
        self._teleport_available = bool(available) and self._teleport_enabled

    def set_teleport_landing_check(self, provider) -> None:
        """注入水平瞬移落点安全检查 ``provider(plat_id, target_x) -> bool``（避开其它小平台吸附）。"""
        self._teleport_landing_safe = provider if callable(provider) else None

    def recent_completed_action(self, now: float | None = None) -> str:
        """落地宽限期内返回最近完成的步骤动作，否则返回空串。

        用于击退守卫：DOWN_JUMP/DROP/JUMP/瞬移/抓绳完成后 Navigator 可能已切到
        下一步 ALIGN/SETTLE，但感知的大位移仍是该合法动作造成的，不能算被击退。
        """
        action = str(self._last_completed_action or "")
        if not action:
            return ""
        grace = max(0.0, float(self._p.get("landing_knockback_grace_sec", 0.0)))
        if grace <= 0.0:
            return ""
        current = self._now if now is None else float(now)
        if abs(current - float(self._last_completed_at)) <= grace + 1e-9:
            return action
        return ""

    def set_walk_teleport_suppressed(self, active: bool) -> None:
        """组合根注入：刚出招且附近有存活/闪白怪时短暂禁止同平台 WALK 机会瞬移。

        只抑制新发起的水平瞬移加速，不影响已按下按键的相位释放，也不影响普通行走。
        """
        self._walk_teleport_suppressed = bool(active)

    @property
    def walk_teleport_suppressed(self) -> bool:
        return bool(self._walk_teleport_suppressed)

    def walk_teleport_active(self) -> bool:
        """ALIGN/EXEC 水平机会式瞬移按键相位是否正在进行。"""
        ctx = self._ctx
        return bool(ctx is not None and ctx.walk_tp_active)

    def set_teleport_config(self, section: dict) -> None:
        """UI 热重载机动配置：保留当前路线与冷却，仅更新配置/开关。"""
        previous_enabled = self._teleport_enabled
        previous_available = self._teleport_available
        self._teleport = load_teleport_params(section=section)
        self._teleport_enabled = bool(self._teleport["enabled"])
        # 保留外部 MP/总开关判定的可用基态；由调用方紧接着 set_teleport_available 刷新。
        # 从关闭热重载为开启时先恢复可用，避免独立 Navigator 永远卡在不可用；
        # Runtime 紧接着会用 set_teleport_available 注入真实 MP/总开关结论。
        if self._teleport_enabled and not previous_enabled:
            self._teleport_available = True
        else:
            self._teleport_available = bool(previous_available and self._teleport_enabled)

    @property
    def teleport_available(self) -> bool:
        return self._teleport_available and self._teleport_enabled

    def teleport_cooldown_remaining(self) -> float:
        """瞬移冷却剩余秒数（按 Navigator 内部时间基准）。"""
        return max(0.0, self._teleport_cooldown_until - self._now)

    def teleport_cooldown_deadline(self) -> float:
        """瞬移冷却截止绝对时刻（与 runtime 时钟同源，Combat 掌权未 update 时也能正确递减）。"""
        return float(self._teleport_cooldown_until)

    def set_teleport_cooldown_deadline(self, deadline: float) -> None:
        value = float(deadline)
        if value > 0.0:
            self._teleport_cooldown_until = max(self._teleport_cooldown_until, value)

    def teleport_guard_remaining(self) -> float:
        """瞬移位移识别窗剩余秒数（按 Navigator 内部时间基准，供 Runtime 合并判定）。"""
        return max(0.0, self._teleport_guard_until - self._now)

    def in_teleport_guard(self, now: float | None = None) -> bool:
        """是否处于瞬移位移识别窗内；不传 now 时用 Navigator 内部时钟。"""
        current = self._now if now is None else float(now)
        return current < self._teleport_guard_until

    def last_teleport_direction(self) -> str:
        """最近一次瞬移方向：left / right / up；尚未瞬移返回空串。"""
        return self._last_teleport_direction

    @property
    def align_preempt_gap_px(self) -> float:
        """ALIGN 长途走位放行 Combat 抢权的距离门限（0=关闭）。"""
        return float(self._p.get("align_preempt_gap_px", 0.0))

    @property
    def replan_knockback_grace_sec(self) -> float:
        """Navigator 重规划后击退守卫的短暂豁免时长。"""
        return max(0.0, float(self._p.get("replan_knockback_grace_sec", 0.5)))

    @property
    def replan_knockback_air_max_sec(self) -> float:
        """失败重规划后未落地期间延长击退豁免的最大兜底时长。"""
        return max(0.0, float(self._p.get("replan_knockback_air_max_sec", 2.0)))

    @property
    def arrive_px(self) -> float:
        """WALK 步骤水平到点容差（供组合根对齐 Patrol 热区规划目标）。"""
        return max(0.0, float(self._p.get("arrive_px", 0.0)))

    def release_keys(self) -> None:
        """仅提交松键请求，不清路线；供 Combat 轻微交还时保留 RoutePlan 继续导航。"""
        self._submit_request(self._actions.release())

    def set_teleport_cooldown_remaining(self, seconds: float) -> None:
        """同步外部（Combat）瞬移剩余冷却，只延长不缩短。"""
        remaining = max(0.0, float(seconds))
        if remaining > 0.0:
            self._teleport_cooldown_until = max(
                self._teleport_cooldown_until, self._now + remaining
            )

    # ---- 对外状态 -------------------------------------------------------

    @property
    def state(self) -> str:
        return self._last.state

    @property
    def step_index(self) -> int:
        return self._last.step_index

    @property
    def plan(self) -> RoutePlan | None:
        return self._plan

    def current_step(self) -> RouteStep | None:
        return None if self._ctx is None else self._ctx.step

    def launch_in_progress(self) -> bool:
        """当前步骤是否已发出起跳/抓绳/攀爬动作（按键已下发、感知可能尚未反映离台）。"""
        ctx = self._ctx
        return ctx is not None and bool(ctx.jumped or ctx.grabbed)

    def result(self) -> NavResult:
        return self._last

    # ---- 计划生命周期 ---------------------------------------------------

    def set_plan(self, plan: RoutePlan | None) -> None:
        guard = 0.0 if self._ctx is None else self._ctx.guard_until
        # 路由走完立即规划下一条时，不得清掉仍在落地宽限期内的刚完成动作
        # （DOWN_JUMP→极短WALK→IDLE→set_plan 下一条），否则随后落地位移会被判击退。
        if plan is None or not plan.steps:
            self._last_completed_action = ""
            self._last_completed_at = 0.0
        self._plan = plan
        if plan is None or not plan.steps:
            self._ctx = None
            self._last = NavResult(IDLE, (), 0, 0)
            return
        self._ctx = self._make_ctx(plan, 0)
        self._ctx.guard_until = guard
        self._last = NavResult(ALIGN, (), 0, len(plan.steps))

    def reset(self) -> None:
        self._plan = None
        self._ctx = None
        self._last = NavResult(IDLE, (), 0, 0)
        self._last_completed_action = ""
        self._last_completed_at = 0.0
        self._now = 0.0
        self._jump_block_until = 0.0
        self._teleport_cooldown_until = 0.0
        self._teleport_guard_until = 0.0
        self._last_teleport_at = 0.0
        self._last_teleport_direction = ""

    def block_jumps_until(self, deadline: float) -> None:
        """Combat 出招后调用：deadline 之前禁止起跳/抓绳（攻击后摇会吞掉起跳键）。"""
        self._jump_block_until = max(self._jump_block_until, float(deadline))

    def block_jumps_for(self, seconds: float) -> None:
        """按 Navigator 自身时钟禁止起跳/抓绳/瞬移 ``seconds`` 秒。

        Runtime 的 ``clock()``（如 ``perf_counter``）与 Navigator 内部的累计 ``_now``
        不是同一时间基准，直接用外部绝对时间会永久阻塞跳跃/瞬移步骤；统一由本方法换算。
        """
        duration = max(0.0, float(seconds))
        if duration > 0.0:
            self._jump_block_until = max(self._jump_block_until, self._now + duration)

    def reset_transient_state_on_resume(self, now: float) -> None:
        """控制权交还后的恢复钩子（蓝图 T4.5 强制要求）。

        任何非 Patrol 层（Combat / Event / Safety）结束并交还控制权时必须调用：
        - 立即松键，清残留持键（技能键、方向键都不留给下一条路线）；
        - 丢弃当前 ``RoutePlan`` 与执行上下文，**禁止续走旧 RouteStep**
          —— 放完位移技能或被怪击退后，角色已经不在原计划的位置上，
          继续按旧边执行会直接掉台；
        - 时间基准用外部 ``now`` 续接，不复位 ``_now``，
          避免看门狗/保护窗因时间归零而瞬间误触发；
        - 未过期的瞬移冷却与位移识别窗必须保留（仅清已过期的），
          避免刚发出瞬移就被交还/重置后按冷却归零又白按一次。

        清空 ``plan`` 后，主循环下一帧会重新选航点并 REPLAN，即「强制重新对齐」。
        """
        self._submit_request(self._actions.release())
        self._plan = None
        self._ctx = None
        self._last = NavResult(IDLE, (), 0, 0)
        self._now = max(self._now, float(now))
        if self._teleport_cooldown_until <= self._now:
            self._teleport_cooldown_until = 0.0
        if self._teleport_guard_until <= self._now:
            self._teleport_guard_until = 0.0
        self._last_teleport_at = 0.0
        self._last_teleport_direction = ""

    def _make_ctx(self, plan: RoutePlan, index: int) -> _StepCtx:
        ctx = _StepCtx(step=plan.steps[index], index=index, total=len(plan.steps))
        ctx.progress_ts = self._now
        ctx.stuck_ts = self._now
        return ctx

    # ---- 每帧推进 -------------------------------------------------------

    def _sync_external_clock(self, now: float) -> None:
        """把外部绝对时钟的间隔补进 ``_now``，但不计入步骤超时与看门狗。

        Runtime 在 Combat 掌权期间不会调用 ``update``；若只靠累计 dt，出招期间的真实
        时间不会流逝，瞬移冷却与攻击后摇阻塞会顺延到交还之后（每轮出招后白等 0.3s+，
        实测显著压低瞬移频率）。这里把外部时钟多出来的间隔补到 ``_now`` 上：
        - 所有绝对截止时刻（冷却/后摇阻塞/保护窗/各阶段 until）与 ``_now`` 同一时间轴，
          ``_now`` 前移 gap 后它们自然流逝，**禁止再 -= gap**（否则双倍扣减）；
        - 仅 ``progress_ts``/``stuck_ts``/``settle_entered``/``src_mismatch_at`` 这类
          「相对起点」锚点同步前移，保持无进展看门狗只统计 Patrol 掌权时间。
        """
        try:
            gap = float(now) - self._now
        except (TypeError, ValueError):
            return
        if gap <= 1e-6:
            return
        self._now += gap
        ctx = self._ctx
        if ctx is not None:
            ctx.progress_ts += gap
            ctx.stuck_ts += gap
            ctx.settle_entered += gap
            if ctx.src_mismatch_at > 0.0:
                ctx.src_mismatch_at += gap

    def update(self, world: WorldState, dt: float, now: float | None = None) -> NavResult:
        dt = max(0.0, float(dt))
        self._now += dt
        if now is not None:
            self._sync_external_clock(now)
        ctx = self._ctx
        if ctx is None:
            self._last = NavResult(IDLE, (), 0, 0)
            return self._last
        if ctx.start_wx is None:
            try:
                ctx.start_wx = float(world.wx)
            except (TypeError, ValueError):
                ctx.start_wx = None

        ctx.elapsed += dt

        # 瞬移步骤可用性门禁：总开关关闭或 MP 不足（runtime 注入）立即 REPLAN 回退普通边。
        if ctx.step.action == "TELEPORT" and not self._teleport_usable():
            return self._replan(ctx, "teleport_unavailable")

        # 0) 站错平台保护：ALIGN / 刚起步（尚未离台）时若观测到的平台已经不是这一步的源平台，
        #    说明被打飞/击退落在别层，继续按旧步骤走会直接横穿当前平台掉下去（P13 被击退到
        #    P14 后仍执行 ROPE_GRAB 13->12，向左走下 P14 掉回 P16，多绕 40s）。
        if ctx.phase in (ALIGN, EXEC) and not (ctx.jumped or ctx.grabbed):
            src_plat = ctx.step.src_plat_id
            if (
                src_plat is not None
                and world.rope_id is None
                and world.plat_id is not None
                and world.plat_id != src_plat
            ):
                # 平台归属来自视觉，瞬移落台/切帧瞬间可能滞后一两帧报旧平台：持续
                # 不一致超过 0.12s 才判走错平台，避免单帧误报 off_src_platform 重规划。
                if ctx.src_mismatch_at <= 0.0:
                    ctx.src_mismatch_at = self._now
                elif self._now - ctx.src_mismatch_at >= 0.12:
                    return self._replan(ctx, "off_src_platform")
            else:
                ctx.src_mismatch_at = 0.0

        # 0.5) 落点占位等待：贴台沿的落点附近蹲着怪时先等最多 2.5s 再跳，
        #      否则一落地就重叠被接触击退推下台（P13 右沿、P12 左沿、P7 右沿、P0 右沿）。
        if (
            ctx.phase in (ALIGN, EXEC)
            and ctx.step.action in ("JUMP", "DOWN_JUMP", "ROPE_GRAB", "ROPE_CHAIN", "CLIMB", "CLIMB_DOWN")
            and not ctx.jumped
            and not ctx.grabbed
            and not ctx.need_runup
            and abs(float(world.vx)) <= self._p["align_vx_stop_px"]
            and (ctx.step.is_static or ctx.phase == ALIGN)
            and (
                self._landing_mob_near(world, ctx.step)
                or (
                    ctx.step.action != "DOWN_JUMP"
                    and ctx.phase == ALIGN
                    and self._nearby_mob(world)
                )
            )
        ):
            if ctx.landing_hold_until <= 0.0:
                ctx.landing_hold_until = self._now + self._p.get("landing_wait_sec", 1.5)
            if self._now < ctx.landing_hold_until:
                ctx.progress_x = None
                ctx.progress_ts = self._now
                ctx.stuck_x = None
                ctx.stuck_ts = self._now
                return self._emit(ctx, ALIGN, self._actions.release(), "landing_wait")

        # 1) 脱困跳保护窗：最高优先级，窗内禁止松键与 REPLAN。
        if self._now < ctx.guard_until:
            # WALK 的「无进展」跳不出结果（怪挡路/人物倒地时跳只会原地起跳），
            # 保护窗内保持松键等上层换路，绝不刷跳。
            if ctx.step.action == "WALK":
                return self._emit(ctx, EXEC, self._actions.release(), "walk_guard")
            return self._emit(ctx, EXEC, self._actions.jump(0), "stuck_jump_wait")

        # 2) 单步总超时：WALK/抓绳/爬绳按距离动态放宽（带上限），其余动作沿用固定阈值。
        if ctx.elapsed > self._step_timeout_for(ctx.step, ctx):
            return self._replan(ctx, "step_timeout")

        # 3) 撞墙：反拉一次后再 REPLAN（不能每帧重置反拉）。
        if ctx.phase in (ALIGN, EXEC) and ctx.reverse_until <= 0.0 and self._is_stuck(world, ctx):
            ctx.reversed = True
            ctx.reverse_until = self._now + self._p["wall_reverse_sec"]
        if ctx.reversed:
            if self._now < ctx.reverse_until:
                return self._emit(ctx, ctx.phase, self._actions.walk(-self._travel_dir(ctx.step)), "wall_reverse")
            return self._replan(ctx, "wall_stuck")

        # 4) 无进展看门狗：只有 JUMP/DROP 这类「跳一下可能越过障碍」的步骤才用
        #    脱困跳；WALK 卡住是怪挡路/人物倒地，爬绳卡住是没抓住，跳只会原地傻跳，
        #    一律立刻交回上层换路。
        if self._stalled(world, ctx):
            if ctx.step.action in ("CLIMB", "CLIMB_DOWN"):
                # 爬绳原地卡死（常见于挂绳但按上不移动）：有限次退回对齐并换一个
                # 超出对齐容差的搜索偏移重试，避免马上重规划又走回同一点原地空转。
                max_retries = int(self._p.get("climb_stall_align_retries", 1))
                next_idx: int | None = None
                if ctx.climb_stall_retries < max_retries:
                    min_gap = float(self._p["climb_align_px"]) + 1.0
                    for idx in range(ctx.climb_search_idx + 1, len(_CLIMB_SEARCH_OFFSETS)):
                        if abs(float(_CLIMB_SEARCH_OFFSETS[idx])) >= min_gap:
                            next_idx = idx
                            break
                if next_idx is not None:
                    ctx.climb_stall_retries += 1
                    ctx.climb_search_idx = next_idx
                    ctx.grabbed = False
                    ctx.grab_y0 = None
                    ctx.grab_probe_deadline = 0.0
                    ctx.climb_jump_at = 0.0
                    ctx.climb_jump_tried = False
                    ctx.disembark_until = 0.0
                    ctx.disembark_misses = 0
                    self._enter(ctx, ALIGN)
                    return self._emit(
                        ctx, ALIGN, self._actions.release(), "climb_align_retry"
                    )
            if ctx.step.action not in ("JUMP", "DROP"):
                return self._replan(ctx, f"{ctx.step.action.lower()}_stalled")
            ctx.guard_until = self._now + self._p["stuck_jump_wait_sec"]
            ctx.progress_x = world.wx
            ctx.progress_ts = self._now
            ctx.stuck_x = world.wx
            ctx.stuck_ts = self._now
            return self._emit(ctx, ctx.phase, self._actions.jump(self._travel_dir(ctx.step)), "stuck_jump")

        if ctx.phase == ALIGN:
            return self._tick_align(world, ctx)
        if ctx.phase == EXEC:
            return self._tick_exec(world, ctx)
        if ctx.phase == CRESTING:
            return self._tick_cresting(world, ctx)
        return self._tick_settle(world, ctx)

    def _hold_progress_timers(self, ctx: _StepCtx) -> None:
        """合规等待（攻击后摇/瞬移冷却/落点怪占位）期间暂停无进展看门狗与撞墙计时。

        这类等待是配置允许的正常停顿，不能记为无进展；单步总超时
        ``step_timeout_sec`` 仍照常运行，避免真正永久卡死时失去兜底。
        """
        ctx.progress_x = None
        ctx.progress_ts = self._now
        ctx.stuck_x = None
        ctx.stuck_ts = self._now

    # ---- ALIGN ----------------------------------------------------------

    def _tick_align(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        step = ctx.step
        # 攻击后摇中不起跳/不抓绳：原地等后摇结束（走路/对齐动作不受影响）。
        # TELEPORT 的后摇/冷却等待统一放在 EXEC 里（走位对齐期间照常靠近起跳窗，
        # 不再因一次出招原地干等 0.32s，长距离对齐段可正常行走/水平瞬移加速）。
        if (
            ctx.phase != EXEC
            and step.action in ("JUMP", "ROPE_GRAB", "ROPE_CHAIN")
            and not ctx.jumped
            and self._now < self._jump_block_until
        ):
            self._hold_progress_timers(ctx)
            return self._emit(ctx, ALIGN, self._actions.release(), "jump_recover_wait")
        # WALK 是「沿平台走到目标 x」，没有起跳点，不该先对齐再走。
        # 之前它会把 ALIGN 目标设成 edge 的 src_x（也就是身后），于是角色在起跳点
        # 附近左右点按、来回震荡，实测 4.6s 只挪了 30px。
        if step.action == "WALK":
            self._enter(ctx, EXEC)
            return self._tick_exec(world, ctx)
        # 下跳是原地动作：只要站在 takeoff_range 内就停下按 ↓+跳，
        # 不再走去区间中点（宽平台上一走就是几百像素）。
        if step.action == "DOWN_JUMP" and step.takeoff_range is not None:
            low, high = step.takeoff_range
            tol = self._p.get("down_align_stop_px", self._p["align_stop_px"])
            tap_zone = self._p.get("down_align_tap_px", self._p["align_tap_px"])
            vx_stop = self._p.get("down_align_vx_stop_px", self._p["align_vx_stop_px"])
            vx_exit = self._p.get("down_align_vx_exit_px", vx_stop * 2.0)
            brake_lead = self._p.get("down_align_brake_lead_sec", 0.12)
            pos = world.eff_x  # 延迟补偿后的位置：避免高速冲进区间后又滑出去
            abs_vx = abs(world.vx)
            # 速度滞回：降入 stop 阈值才算站稳，升破 exit 阈值才取消，防止临界抖动反复 coast/tap。
            if abs_vx <= vx_stop:
                ctx.down_slow = True
            elif abs_vx >= vx_exit:
                ctx.down_slow = False
            slow = ctx.down_slow
            # 优先在下一目标正上方下跳（支持连续 DOWN_JUMP 链）：直接落到后续落点附近，
            # 避免落在目标平台靠近边缘/刷怪点的位置——P12→P13 曾在 1682 下跳，落地正落在
            # P13 两只僵尸中间，一落地就被击退掉下左沿，绕路近 30~50s。
            preferred = self._down_jump_preferred(self._plan, ctx.index)
            inside = low <= pos <= high
            if preferred is None:
                if inside:
                    if slow or self._down_jump_exec_ok(pos, world.vx, low, high):
                        self._enter(ctx, EXEC)
                        return self._tick_exec(world, ctx)
                    ctx.down_braking = True
                    return self._emit(ctx, ALIGN, self._brake(ctx), "down_align_brake")
                # 瞄准窗口内侧：即使制动略早停住，只要进入窗口且站稳就可直接下跳，
                # 不必再为贴边界反复点按。
                target = min(high, low + tol) if pos < low else max(low, high - tol)
            else:
                target = preferred
                if inside and abs(target - pos) <= tol:
                    if slow or self._down_jump_exec_ok(pos, world.vx, low, high):
                        self._enter(ctx, EXEC)
                        return self._tick_exec(world, ctx)
                    ctx.down_braking = True
                    return self._emit(ctx, ALIGN, self._brake(ctx), "down_align_brake")
            err = target - pos
            if abs(err) <= tol and inside:
                if slow or self._down_jump_exec_ok(pos, world.vx, low, high):
                    self._enter(ctx, EXEC)
                    return self._tick_exec(world, ctx)
                ctx.down_braking = True
                return self._emit(ctx, ALIGN, self._brake(ctx), "down_align_brake")
            direction = _sign(err)
            # 点按脉冲进行中必须让完整按压/松开周期走完：不能因单帧 vx 升破 exit
            # 就强行 coast 重置，否则每次只挪不到 1px，末段十几像素要磨 1~2s。
            if ctx.tap_on:
                return self._emit(ctx, ALIGN, self._tap(direction, ctx), "align_tap")
            # 制动距离 ≈ vx * lead_sec：到目标剩余距离 <= stop 容差 + 制动距离时松键。
            brake_zone = tol + abs_vx * brake_lead
            if not slow:
                if ctx.down_braking or abs(err) <= brake_zone:
                    # 一旦开始制动就保持松键直到速度降入 stop：避免滑行减速后阈值缩小，
                    # 又重新全速走起来 → 再过冲 → 再制动 的往复震荡。
                    ctx.down_braking = True
                    return self._emit(ctx, ALIGN, self._brake(ctx), "align_coast")
                return self._emit(ctx, ALIGN, self._actions.walk(direction), "down_align_walk")
            ctx.down_braking = False
            if abs(err) <= tap_zone:
                return self._emit(ctx, ALIGN, self._tap(direction, ctx), "align_tap")
            return self._emit(ctx, ALIGN, self._actions.walk(direction), "down_align_walk")
        target_x = self._align_target(step, ctx)

        if step.action in ("CLIMB", "CLIMB_DOWN"):
            # 快速上/下绳：路过绳轴附近（±climb_align_px）时直接按住上/下抓，
            # 不必先刹停精确对准；容差不能再外扩，偏出绳轴十几像素按上抓不到，
            # 会白跑探测/换偏移甚至被怪击退。
            gap = target_x - world.eff_x
            if abs(gap) <= self._p["climb_align_px"] and abs(world.vx) <= 145.0:
                self._enter(ctx, EXEC)
                return self._tick_exec(world, ctx)

        if not step.is_static:
            # 连续 runup_insufficient 重试时把助跑起点额外后移，积累更多加速距离；
            # 仅 retries>0 时生效，正常首次助跑距离不变。
            if ctx.need_runup and ctx.runup_retries > 0:
                travel = self._travel_dir(step)
                if travel:
                    target_x -= (
                        travel
                        * float(ctx.runup_retries)
                        * max(0.0, float(self._p.get("runup_retry_extra_px", 24.0)))
                    )
            direction = _sign(target_x - float(world.eff_x))
            # 上次起跳时速度不足：先退回助跑起点，重新跑满再进 EXEC。
            if ctx.need_runup:
                # 与 takeoff_window_past / _in_takeoff_window 统一用延迟补偿位置 eff_x：
                # 用未补偿的 wx 会在高速/观测滞后时一边判已到助跑点进 EXEC、一边判
                # 已越过起跳窗退回 ALIGN，形成 EXEC↔ALIGN 同帧无限递归。
                if abs(target_x - float(world.eff_x)) <= self._p["align_stop_px"]:
                    ctx.need_runup = False
                    self._enter(ctx, EXEC)
                    # 同帧转换保护：本帧只切到 EXEC 并输出起步方向，下一帧再走 _tick_exec；
                    # 禁止在助跑起跑点同帧直接进 EXEC 判断速度不足又弹回 ALIGN。
                    run_dir = self._travel_dir(step) or direction
                    return self._emit(
                        ctx,
                        EXEC,
                        self._actions.walk(run_dir),
                        "runup_start",
                    )
                return self._emit(ctx, ALIGN, self._actions.walk(direction), "runup_align")
            # 惯性边：只要在助跑侧就立刻进 EXEC，保持方向键吃惯性。
            if self._on_approach_side(world, step):
                self._enter(ctx, EXEC)
                return self._tick_exec(world, ctx)
            return self._emit(ctx, ALIGN, self._actions.walk(direction), "align_walk")
        # 静态边用 eff_x（延迟补偿后的位置）判距离：小地图观测本身有滞后，
        # 用 wx 会把「其实已经到点」误判成还差十几像素，继续补点按就冲过头。
        pos = world.eff_x
        stop_px = self._align_stop_px(step)
        slow = abs(world.vx) <= self._p["align_vx_stop_px"]
        window = self._static_takeoff_window(step, stop_px)
        narrow = True
        if window is not None:
            safe_low, safe_high = window
            raw = step.takeoff_range
            # ROPE_GRAB 与窄窗 JUMP 一样必须严格对准窗口中点：
            # 跳抓的空中可抓高度带只有 ~0.2s，起跳点偏到窗口边缘时横移不够/过头都会抓空
            # （实测 P13→P10 绳子重试从 2 次涨到 3~4 次）。旧逻辑对宽窗“在窗内就跳”，
            # 常在安全窗边界提前起跳。
            narrow = raw is not None and (
                (raw[1] - raw[0]) <= 22.0 or step.action == "ROPE_GRAB"
            )
            if narrow and raw is not None:
                # 窄窗（常贴着平台沿）：窗宽 ≤22px 时旧逻辑退回中点 ±align_stop_px，
                # 起跳点可超出编译器验证窗十几像素（P8→P7 落到 P7 右沿）。
                # 现在严格停在原始窗口内；目标取窗口中点——不能贴窗边，因为窗口低沿
                # 往往离源平台沿只有 4px（P15 2196/窗 2200、P14 2020/窗 2024、P6 1244/窗 1248），
                # 往窗边对齐时刹车滑行会直接冲下源平台（P15→P14、P14→P13 现场掉层）。
                # 抓绳与窄窗跳一致：跳抓必须停在窗口正中（≈ 编译器 src_x），偏到任一侧
                # 边沿会「离绳太远横移不够」或「已越过绳轴、起跳方向背离绳」直接抓空
                # （实测按靠绳侧对齐时 P13→12 连续 3 分钟抓不住）。
                mid = (safe_low + safe_high) / 2.0
                target_x = mid
                in_window = safe_low - 1e-6 <= pos <= safe_high + 1e-6
                err = target_x - pos
                close = in_window and abs(err) <= stop_px
            else:
                # 宽窗/单点窗：编译器验证过的起跳窗很宽时不必每次都走到中点，
                # 已在安全窗内就地停稳起跳，在窗外只走到最近的窗边界。
                if safe_low <= pos <= safe_high:
                    err = 0.0
                    close = True
                else:
                    target_x = safe_low if pos < safe_low else safe_high
                    err = target_x - pos
                    close = False
        else:
            err = target_x - pos
            close = abs(err) <= stop_px
        wide_teleport = (
            window is not None and not narrow and step.action == "TELEPORT"
        )
        # 宽窗向上瞬移：安全窗两端已各内缩 60px 防落地贴边，距安全窗边界一个
        # tap 区内仍在有效起跳窗深处；且向上瞬移不受水平速度影响。满足时直接
        # 起手，不再先 coast 滑停 → 点按 40ms → 又 coast 的碎步循环。
        if wide_teleport and (
            close or abs(err) <= self._p["align_tap_px"]
        ):
            if slow or abs(float(world.vx)) <= float(
                self._p.get("teleport_align_exec_vx_px", 70.0)
            ):
                self._enter(ctx, EXEC)
                return self._tick_exec(world, ctx)
        if close and slow:
            self._enter(ctx, EXEC)
            return self._tick_exec(world, ctx)
        if close:
            # 已到位但仍有速度：松键滑停，绝不反向推。
            return self._emit(ctx, ALIGN, self._brake(ctx), "align_brake")
        if abs(err) <= self._p["align_tap_px"]:
            # 点按区：先松键滑停，站稳后再用占空比点按微步靠近。
            # 边滑边补点按会把 30/45ms 脉冲叠加成持续加速，冲过目标后反向再点，
            # 现场实测在抓绳点来回震荡 3s 才起跳。
            if not slow and not ctx.tap_on:
                return self._emit(ctx, ALIGN, self._brake(ctx), "align_coast")
            return self._emit(ctx, ALIGN, self._tap(_sign(err), ctx), "align_tap")
        if step.action == "TELEPORT":
            # 向上瞬移步的长距离对齐段（如 P16@168 → P10 起跳窗 @1332）：在平台内
            # 用水平瞬移加速走位，落点仍受 teleport_landing_safe 与平台边界保护；
            # 到窗前 1 个瞬移距离内自动退回普通行走/点按，由 EXEC 完成向上瞬移。
            tp = self._tick_walk_teleport(world, ctx, step, target_x=target_x, emit_state=ALIGN)
            if tp is not None:
                return tp
        return self._emit(ctx, ALIGN, self._actions.walk(_sign(err)), "align_walk")

    def _static_takeoff_window(
        self, step: RouteStep, margin: float
    ) -> tuple[float, float] | None:
        """静态 JUMP / ROPE_GRAB 的安全起跳窗。

        - 单点窗口（宽度 ≤2px）：按 ``align_stop_px`` 外扩（浮点坐标永远无法精确命中）；
        - 窄窗（≤22px）：只在编译器原始窗口内收极小余量，保证不会跳在验证窗之外；
        - 宽窗：两端各内缩 ``margin`` 留出观测/点按误差；太窄时退回 None 走中点逻辑。

        CLIMB/CLIMB_DOWN 必须对绳轴、DOWN_JUMP 在 ALIGN 里单独处理，都不走这里。
        """
        if step.action not in ("JUMP", "ROPE_GRAB", "ROPE_CHAIN", "TELEPORT") or step.takeoff_range is None:
            return None
        low, high = step.takeoff_range
        if step.action == "TELEPORT":
            raw_low, raw_high = low, high
            low = raw_low + _TELEPORT_ALIGN_MARGIN_PX
            high = raw_high - _TELEPORT_ALIGN_MARGIN_PX
            if low > high:
                low, high = raw_low, raw_high
        width = high - low
        if width <= 2.0:
            return (low - margin, high + margin)
        if width <= 22.0:
            inset = min(1.5, width * 0.12)
            return (low + inset, high - inset)
        safe_low = low + margin
        safe_high = high - margin
        if safe_low > safe_high:
            return None
        return safe_low, safe_high

    def _brake(self, ctx: _StepCtx) -> KeyRequest:
        """松键滑停并清掉点按相位，下次点按从「按下」重新开始。"""
        ctx.tap_on = False
        ctx.tap_until = 0.0
        ctx.tap_dir = 0
        return self._actions.release()

    def _tap(self, direction: int, ctx: _StepCtx) -> KeyRequest:
        """占空比点按：按下 tap_press / 松开 tap_release，小步靠近不超调。"""
        if ctx.tap_on and ctx.tap_dir not in (0, direction):
            # 目标方向已反转：立即放弃旧脉冲，避免反向点按越走越远。
            ctx.tap_on = False
            ctx.tap_until = 0.0
            ctx.tap_dir = 0
        if ctx.tap_until <= self._now:
            ctx.tap_on = not ctx.tap_on
            ctx.tap_dir = direction if ctx.tap_on else 0
            span = self._p["tap_press_sec"] if ctx.tap_on else self._p["tap_release_sec"]
            ctx.tap_until = self._now + span
        return self._actions.walk(ctx.tap_dir or direction) if ctx.tap_on else self._actions.release()

    def _nearby_mob(self, world: WorldState) -> bool:
        """角色脚底附近（含上方怪中心约 30px）是否有怪：有则先让 Combat 清理再起跳/攀爬。"""
        radius = float(self._p.get("mob_guard_radius_px", 80.0))
        for item in world.monsters or ():
            if not isinstance(item, dict):
                continue
            if item.get("attackable") is False:
                # 不可攻击/外推怪 Combat 不会出手，等它只会白耗 landing_wait_sec。
                continue
            try:
                dx = float(item.get("dx", 0.0))
                dy = float(item.get("dy", 0.0)) - 30.0
            except (TypeError, ValueError):
                continue
            if dx * dx + dy * dy <= radius * radius:
                return True
        return False

    def _landing_mob_near(self, world: WorldState, step: RouteStep) -> bool:
        """落点是否贴台沿、且落点附近蹲着怪（只看贴边落点，宽阔平台落点不拦）。"""
        if step.dst_plat_id is None or step.dst_x is None or step.dst_y is None:
            return False
        provider = self._platform_bounds
        if provider is not None:
            try:
                bounds = provider(step.dst_plat_id)
            except Exception:
                bounds = None
            if bounds is not None:
                try:
                    lo, hi = float(bounds[0]), float(bounds[1])
                except (TypeError, ValueError, IndexError):
                    lo, hi = 0.0, 0.0
                else:
                    width = hi - lo
                    edge_margin = min(float(step.dst_x) - lo, hi - float(step.dst_x))
                    if width > 280.0 and edge_margin > 60.0:
                        return False
        # 怪中心比台面高约 30px：屏幕 dy 正=怪在角色上方。
        dy0 = (float(world.wy) - float(step.dst_y)) + 30.0
        for item in world.monsters or ():
            if not isinstance(item, dict):
                continue
            if item.get("attackable") is False:
                continue
            try:
                tx = float(world.wx) + float(item.get("dx", 0.0))
                dy = float(item.get("dy", 0.0))
            except (TypeError, ValueError):
                continue
            if abs(tx - float(step.dst_x)) <= 40.0 and abs(dy - dy0) <= 28.0:
                return True
        return False



    def _down_jump_exec_ok(self, pos: float, vx: float, low: float, high: float) -> bool:
        """DOWN_JUMP 带速起跳许可：低速且距起跳窗两侧留足下落水平滑行余量。

        起跳窗很宽时，进窗即已满足落点安全，不必等速度降到静止再跳
        （旧逻辑每次都要 coast/brake 反复磨几帧，观感是小碎步卡顿）；窄窗或
        贴近窗边时余量不足仍退回制动，保持原先的安全边界。
        """
        speed = abs(float(vx))
        if speed > float(self._p.get("down_jump_exec_vx_px", 45.0)):
            return False
        drift = speed * float(self._p.get("down_jump_exec_drift_sec", 0.35))
        return (pos - low) >= drift and (high - pos) >= drift

    def _down_jump_preferred(self, plan: RoutePlan | None, index: int) -> float | None:
        """DOWN_JUMP 优先起跳 x：尽量对齐同平台后续步骤的目标落点。

        支持「DOWN_JUMP → DOWN_JUMP → WALK」链：后续平台的下跳目标若在本次起跳窗内，
        就直接在它正上方下跳；不在窗内则夹到最近的窗边界，让落点尽量深入/对齐后续目标。
        """
        if plan is None or index >= len(plan.steps):
            return None
        step = plan.steps[index]
        if step.action != "DOWN_JUMP" or step.takeoff_range is None:
            return None
        low, high = step.takeoff_range
        if index + 1 >= len(plan.steps):
            return None
        nxt = plan.steps[index + 1]
        if nxt.src_plat_id != step.dst_plat_id:
            return None
        if nxt.action == "WALK":
            if low <= nxt.dst_x <= high:
                return float(nxt.dst_x)
            return None
        if nxt.action == "DOWN_JUMP" and nxt.takeoff_range is not None:
            chain = self._down_jump_preferred(plan, index + 1)
            if chain is not None:
                return min(max(float(chain), low), high)
        return None

    def _align_stop_px(self, step: RouteStep) -> float:
        """对齐容差：爬绳要求更严——差 5px 按上/下就抓不到梯子（实测）。"""
        if step.action in ("CLIMB", "CLIMB_DOWN"):
            return self._p["climb_align_px"]
        return self._p["align_stop_px"]

    def _align_target(self, step: RouteStep, ctx: _StepCtx | None = None) -> float:
        if step.rope_id is not None and step.action in ("CLIMB", "CLIMB_DOWN"):
            offset = 0.0
            if ctx is not None:
                index = min(ctx.climb_search_idx, len(_CLIMB_SEARCH_OFFSETS) - 1)
                offset = _CLIMB_SEARCH_OFFSETS[index]
            return step.src_x + offset
        # 抓绳必须站在编译器验证过的 takeoff 区间内起跳，不能走到绳轴：
        # 绳轴可能在平台外（跨缺口抓绳），走过去会直接掉台。
        if step.takeoff_range is not None:
            low, high = step.takeoff_range
            if step.is_static:
                return (low + high) / 2.0
            direction = self._travel_dir(step)
            edge_lead = self._single_point_edge_lead(step, direction)
            if edge_lead is not None:
                # 单点贴边跳会提前 edge_lead 触发，起跑点要再往前留够 runup_px，
                # 否则缩短 runup_px 后实际助跑距离只剩几像素，无法满速。
                return float(step.src_x) - direction * (edge_lead + self._p["runup_px"])
            if direction > 0:
                return low - self._p["runup_px"]
            if direction < 0:
                # 向左助跑应从窗口右侧再退 runup_px 起跑；旧公式 low+runup
                # 对宽窗只剩几像素助跑距离（如 R3 窗口 316~375 时只退到 377）。
                return high + self._p["runup_px"]
            return step.src_x
        return step.src_x

    def _single_point_edge_lead(self, step: RouteStep, direction: int) -> float | None:
        """单点向上跳且起跳点贴前进侧台沿时返回提前触发量，否则 None。"""
        if step.action != "JUMP" or step.takeoff_range is None or direction == 0:
            return None
        low, high = step.takeoff_range
        if high - low > 2.0:
            return None
        if not (step.dst_y < step.src_y - 1.0):
            return None
        bounds = (
            self._platform_bounds(step.src_plat_id)
            if self._platform_bounds is not None
            else None
        )
        if bounds is None:
            return None
        edge_lead = float(self._p.get("edge_jump_lead_px", 14.0))
        edge_gap = (
            float(bounds[1]) - float(step.src_x)
            if direction > 0
            else float(step.src_x) - float(bounds[0])
        )
        if 0.0 <= edge_gap <= edge_lead:
            return edge_lead
        return None

    def takeoff_window_past(self, world: WorldState, direction: int, step: RouteStep) -> bool:
        """惯性边：是否已越过起跳窗（到落点一侧），需要回助跑点而不能继续朝落点走。"""
        if step.takeoff_range is None:
            return False
        low, high = step.takeoff_range
        # 与 _in_takeoff_window 保持同一套外扩口径：单点窗（如 JUMP 2→4 的 [640,640]）
        # 会按 align_stop_px 外扩 ±6，若这里仍按原始点判「已越过」，高速跑过时会先被判
        # past 而永远轮不到起跳（实机 12 次助跑全部在 640 前被拉回，16s 没过 P2）。
        tol = self._p["align_stop_px"]
        expand = tol if (high - low) <= 2.0 else 0.0
        if direction < 0:
            return float(world.eff_x) < low - expand
        if direction > 0:
            return float(world.eff_x) > high + expand
        return False

    def _on_approach_side(self, world: WorldState, step: RouteStep) -> bool:
        if step.takeoff_range is None:
            return True
        low, high = step.takeoff_range
        # 与 takeoff_window_past / _in_takeoff_window 同一 eff_x 基准，防止高速时
        # 一侧认为仍在起跳窗内、另一侧认为已越过而 ALIGN↔EXEC 反复切换。
        eff = float(world.eff_x)
        if self._travel_dir(step) > 0:
            return eff <= high
        return eff >= low

    # ---- EXEC -----------------------------------------------------------

    def _tick_exec(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        step = ctx.step
        action = step.action
        direction = self._travel_dir(step)
        arrive = self._p["arrive_px"]

        if action == "ROPE_CHAIN":
            return self._tick_rope_chain(world, ctx)

        if action == "TELEPORT":
            return self._tick_teleport(world, ctx)

        if action in ("CLIMB", "CLIMB_DOWN"):
            # 到顶/到底必须真正站上目标平台；还挂在绳上时继续按上/下，
            # 不能只凭 y 接近台面就松手（实测会挂在绳顶不动、反复重规划）。
            done = self._tick_climb_done(world, ctx, step, action == "CLIMB")
            if done is not None:
                return done
            if not ctx.grabbed:
                # 闭环确认真的挂上绳：world 报绳 id 匹配，或 Y 实际开始移动
                # （绳端贴着平台时平台归属优先，rope_id 会晚 1~2 帧才出现）。
                if world.rope_id == step.rope_id:
                    ctx.grabbed = True
                elif ctx.grab_y0 is None:
                    ctx.grab_y0 = float(world.wy)
                elif abs(float(world.wy) - ctx.grab_y0) >= 4.0:
                    ctx.grabbed = True
                if not ctx.grabbed:
                    # 向上爬绳且绳/梯底端高于台面几像素（如 105050100 P22→P20 rope10 底端
                    # 距台面 24px）：站着按上永远够不到。探测超时后改原地「跳+上」：
                    # jump_hold_sec 内按 alt+up，之后只按 up 等挂绳；仍抓不到再走原本
                    # 的换偏移/重规划逻辑。普通贴地梯子在探测期内就抓住了，不受影响。
                    if action == "CLIMB" and ctx.climb_jump_at > 0.0:
                        if self._now < ctx.climb_jump_at + self._p["jump_hold_sec"]:
                            return self._emit(ctx, EXEC, self._actions.jump_and_climb(), "climb_jump_hold")
                        if self._now < ctx.climb_jump_at + 0.5:
                            return self._emit(ctx, EXEC, self._actions.climb(True), "climb_jump_wait")
                        ctx.climb_jump_at = 0.0
                        ctx.grab_probe_deadline = 0.0
                        ctx.grab_y0 = None
                        ctx.climb_search_idx += 1
                        if ctx.climb_search_idx >= len(_CLIMB_SEARCH_OFFSETS):
                            return self._replan(ctx, "climb_grab_failed")
                        self._enter(ctx, ALIGN)
                        return self._emit(
                            ctx, ALIGN, self._actions.release(), "climb_align_retry"
                        )
                    if ctx.grab_probe_deadline <= 0.0:
                        ctx.grab_probe_deadline = self._now + _CLIMB_GRAB_PROBE_SEC
                    elif self._now >= ctx.grab_probe_deadline:
                        # 按了上/下但没挂上：向上爬绳先试一次原地跳+上（绳底悬空场景），
                        # 否则换下一个对齐偏移回 ALIGN 重试。
                        ctx.grab_probe_deadline = 0.0
                        ctx.grab_y0 = None
                        if action == "CLIMB" and not ctx.climb_jump_tried:
                            target_x = self._align_target(step, ctx)
                            if abs(float(world.wx) - float(target_x)) <= 12.0:
                                ctx.climb_jump_tried = True
                                ctx.climb_jump_at = self._now
                                return self._emit(ctx, EXEC, self._actions.jump_and_climb(), "climb_jump_hold")
                        ctx.climb_search_idx += 1
                        if ctx.climb_search_idx >= len(_CLIMB_SEARCH_OFFSETS):
                            return self._replan(ctx, "climb_grab_failed")
                        self._enter(ctx, ALIGN)
                        return self._emit(
                            ctx, ALIGN, self._actions.release(), "climb_align_retry"
                        )
            else:
                ctx.grab_probe_deadline = 0.0
            return self._emit(ctx, EXEC, self._actions.climb(action == "CLIMB"), "climb")

        if action == "WALK":
            if abs(world.wx - step.dst_x) <= arrive:
                # 跨平台 WALK（如 P15→P16 贴右缘）即使 x 已在容差内，也必须确认平台
                # 归属已切到 dst；否则平台粘滞会把角色留在源台，下一步 off_src_platform
                # 无限重规划。继续沿边方向往目标台内部走，待归属切换后再 SETTLE。
                cross_plat = (
                    step.src_plat_id is not None
                    and step.dst_plat_id is not None
                    and int(step.src_plat_id) != int(step.dst_plat_id)
                )
                if (
                    cross_plat
                    and world.plat_id is not None
                    and int(world.plat_id) == int(step.src_plat_id)
                ):
                    cross_dir = _sign(float(step.dst_x) - float(step.src_x)) or direction
                    return self._emit(ctx, EXEC, self._actions.walk(cross_dir), "walk_cross_plat")
                self._clear_walk_teleport(ctx)
                self._enter(ctx, SETTLE)
                return self._tick_settle(world, ctx)
            tp = self._tick_walk_teleport(world, ctx, step)
            if tp is not None:
                return tp
            # 用当前位置相对目标的真实方向走：前一步落点可能与计划 dst_x 有偏差
            # （例如宽 takeoff_range 的下跳/惯性跳），沿用计划方向会背向目标走。
            step_dir = _sign(step.dst_x - world.wx) or direction
            return self._emit(ctx, EXEC, self._actions.walk(step_dir), "walk")

        if action == "DROP":
            if world.wy > step.src_y + self._p["cresting_bottom_px"]:
                self._enter(ctx, CRESTING)
                return self._tick_cresting(world, ctx)
            return self._emit(ctx, EXEC, self._actions.walk(direction), "drop_walk")

        if action == "DOWN_JUMP":
            return self._tick_down_jump(world, ctx)

        if action == "ROPE_GRAB":
            return self._tick_rope_grab(world, ctx)

        # JUMP
        if not ctx.jumped:
            if self._now < self._jump_block_until:
                self._hold_progress_timers(ctx)
                return self._emit(ctx, EXEC, self._actions.release(), "jump_recover_wait")
            if step.is_static:
                if not self._in_takeoff_window(world, step):
                    self._enter(ctx, ALIGN)
                    return self._emit(
                        ctx, ALIGN, self._actions.release(), "align_wait"
                    )
            elif self.takeoff_window_past(world, direction, step):
                # 已经冲过起跳窗到另一侧：禁止继续朝落点方向走（会直接走出平台边缘），
                # 退回助跑起点重新加速再跳。
                ctx.need_runup = True
                self._enter(ctx, ALIGN)
                return self._emit(
                    ctx, ALIGN, self._actions.release(), "runup_reset"
                )
            elif not self._in_runup_jump_zone(world, step, direction):
                return self._emit(ctx, EXEC, self._actions.walk(direction), "runup")
            elif not self._has_runup_speed(world, step):
                # 已经站进起跳窗但速度不够：退回助跑起点，禁止从静止起跳
                # 去执行只验证过满速弧线的惯性边；连续失败给额外助跑余量，
                # 超过上限则 replan(runup_failed) 避免无限原地蹭。
                ctx.runup_retries += 1
                max_retries = int(self._p.get("runup_max_retries", 5))
                if max_retries > 0 and ctx.runup_retries > max_retries:
                    return self._replan(ctx, "runup_failed")
                ctx.need_runup = True
                self._enter(ctx, ALIGN)
                return self._emit(
                    ctx, ALIGN, self._actions.release(), "runup_insufficient"
                )
            ctx.jumped = True
            ctx.jump_y0 = float(world.wy)
            ctx.jump_until = self._now + self._p["jump_hold_sec"]
            ctx.takeoff_confirm_until = self._now + self._p["jump_confirm_sec"]
            return self._emit(ctx, EXEC, self._actions.walk_and_jump(direction), "jump")
        if self._now < ctx.jump_until:
            return self._emit(ctx, EXEC, self._actions.walk_and_jump(direction), "jump_hold")
        if not self._jump_takeoff_confirmed(world, ctx):
            if self._now < ctx.takeoff_confirm_until:
                # 按键已发出但感知尚未反映离地：保持空中方向键等待确认，
                # 不能在这里反向刹车（会把刚刚真实起跳的角色拉回/吞掉惯性）。
                return self._emit(ctx, EXEC, self._actions.walk(direction), "jump_confirm_wait")
            # 起跳键被攻击后摇/受击吞掉：立即松键退回 ALIGN，绝不进 CRESTING 继续按住
            # 方向键沿台面走出边缘（实测 P17→P16 / P16→P15 会因此反复掉层，单段耗时 7 分钟）。
            ctx.jumped = False
            ctx.jump_y0 = None
            ctx.jump_until = 0.0
            ctx.takeoff_confirm_until = 0.0
            ctx.need_runup = not step.is_static
            self._enter(ctx, ALIGN)
            brake = (
                self._actions.walk(-direction)
                if (not step.is_static and direction != 0)
                else self._actions.release()
            )
            return self._emit(ctx, ALIGN, brake, "jump_not_launched")
        self._enter(ctx, CRESTING)
        return self._tick_cresting(world, ctx)

    def _has_runup_speed(self, world: WorldState, step: RouteStep) -> bool:
        """惯性起跳要求速度方向与行进方向一致且达到下限，光有速度不够。"""
        direction = self._travel_dir(step)
        if direction == 0:
            return True
        return world.vx * direction >= self._p["inertia_vx_floor_px"]

    def _rope_takeoff_height_ok(self, world: WorldState, step: RouteStep) -> bool:
        """惯性抓绳起跳点脚底高度是否与计划起跳面一致（允许高于计划面）。"""
        try:
            wy = float(world.wy)
            src_y = float(step.src_y)
        except (TypeError, ValueError):
            return True
        tol = max(0.0, float(self._p.get("rope_takeoff_height_tol_px", 4.0)))
        return wy <= src_y + tol + 1e-9

    def _jump_takeoff_confirmed(self, world: WorldState, ctx: _StepCtx) -> bool:
        """起跳键是否真的把角色带离地面（向上初速或脚底实际抬升）。"""
        if (
            ctx.jump_y0 is not None
            and float(ctx.jump_y0) - float(world.wy) >= self._p["cresting_bottom_px"]
        ):
            return True
        return float(world.vy) <= -self._p["align_vx_stop_px"]

    # ---- 瞬移（跨平台 TELEPORT 步骤 / WALK 长距离加速） -------------------

    def _teleport_usable(self) -> bool:
        return bool(self._teleport_enabled and self._teleport_available)

    def _teleport_ready(self) -> bool:
        return self._teleport_usable() and self._now >= self._teleport_cooldown_until

    @staticmethod
    def _clear_walk_teleport(ctx: _StepCtx) -> None:
        ctx.walk_tp_active = False
        ctx.walk_tp_dir = 0
        ctx.tp_x0 = None
        ctx.tp_y0 = None
        ctx.tp_until = 0.0
        ctx.tp_confirm_until = 0.0
        ctx.tp_phase = ""
        ctx.tp_pre_until = 0.0
        ctx.tp_post_until = 0.0
        ctx.tp_press_sec = 0.0

    def _teleport_axes(self, step: RouteStep) -> tuple[int, int]:
        """跨平台 TELEPORT 边只允许向上瞬移：返回 (0, -1)；其余返回 (0, 0)。"""
        if not bool(self._teleport.get("vertical_enabled", False)):
            return 0, 0
        if float(self._teleport.get("vertical_up_dist_px", 0.0)) <= 0.0:
            return 0, 0
        if float(step.dst_y) < float(step.src_y) - 1e-6:
            return 0, -1
        return 0, 0

    def _begin_teleport_guard(self, direction: str, total_sec: float) -> None:
        """开启瞬移位移识别窗并记录最近方向（供 Runtime 击退守卫合并判定）。"""
        self._last_teleport_at = self._now
        self._last_teleport_direction = str(direction or "")
        self._teleport_guard_until = max(
            self._teleport_guard_until, self._now + max(0.0, float(total_sec))
        )

    def _tick_teleport(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        """跨平台向上 TELEPORT 边：方向前置→瞬移键→向上后置→CRESTING 等落台确认。"""
        step = ctx.step
        direction, vertical = self._teleport_axes(step)
        if vertical != -1:
            return self._replan(ctx, "teleport_invalid_step")
        key = str(self._teleport["key"])
        if not ctx.jumped:
            if not self._teleport_usable():
                return self._replan(ctx, "teleport_unavailable")
            if self._now < self._jump_block_until:
                self._hold_progress_timers(ctx)
                return self._emit(ctx, EXEC, self._actions.release(), "teleport_recover_wait")
            if self._now < self._teleport_cooldown_until:
                self._hold_progress_timers(ctx)
                return self._emit(ctx, EXEC, self._actions.release(), "teleport_cooldown_wait")
            # 站稳门禁：空中/挂绳中/垂直速度过大（刚起跳/下落/被击飞）时不发射向上瞬移，
            # 等角色真正落回平台站稳再按，避免瞬移键被吞后白跑确认窗与冷却。
            if not (
                world.plat_id is not None
                and world.rope_id is None
                and abs(float(world.vy)) <= float(self._teleport.get("stand_max_vy_px", 40.0))
            ):
                self._hold_progress_timers(ctx)
                return self._emit(ctx, EXEC, self._actions.release(), "teleport_stand_wait")
            ctx.jumped = True
            ctx.tp_x0 = float(world.wx)
            ctx.tp_y0 = float(world.wy)
            pre = direction_pre_hold_sec(self._teleport, vertical=True)
            press = sample_press_sec(self._teleport)
            post = up_post_hold_sec(self._teleport)
            confirm = float(self._teleport["confirm_sec"])
            ctx.tp_press_sec = press
            ctx.tp_pre_until = self._now + pre
            ctx.tp_until = self._now + pre + press
            ctx.tp_post_until = self._now + pre + press + post
            ctx.tp_confirm_until = self._now + pre + press + post + confirm
            ctx.tp_phase = "pre" if pre > 1e-9 else "press"
            if ctx.tp_phase == "press":
                self._teleport_cooldown_until = self._now + sample_cooldown_sec(self._teleport)
            self._begin_teleport_guard(
                "up", pre + press + post + float(self._teleport.get("guard_sec", 0.0))
            )
            if ctx.tp_phase == "pre":
                return self._emit(
                    ctx, EXEC, self._actions.direction_only(vertical=-1), "teleport_pre_hold"
                )
            return self._emit(
                ctx, EXEC, self._actions.teleport(key, vertical=-1), "teleport"
            )
        if ctx.tp_phase == "pre":
            if self._now < ctx.tp_pre_until:
                return self._emit(
                    ctx, EXEC, self._actions.direction_only(vertical=-1), "teleport_pre_hold"
                )
            ctx.tp_phase = "press"
            # 冷却从真正开始按瞬移键的时刻起算，与 Maple_xfeat 按键完成后计时口径一致。
            self._teleport_cooldown_until = self._now + sample_cooldown_sec(self._teleport)
            return self._emit(
                ctx, EXEC, self._actions.teleport(key, vertical=-1), "teleport"
            )
        if ctx.tp_phase == "press":
            if self._now < ctx.tp_until:
                return self._emit(
                    ctx, EXEC, self._actions.teleport(key, vertical=-1), "teleport_hold"
                )
            post = up_post_hold_sec(self._teleport)
            if post > 1e-9:
                ctx.tp_phase = "post"
                ctx.tp_post_until = self._now + post
                ctx.tp_confirm_until = max(
                    ctx.tp_confirm_until,
                    self._now + post + float(self._teleport["confirm_sec"]),
                )
                return self._emit(
                    ctx, EXEC, self._actions.direction_only(vertical=-1), "teleport_post_hold"
                )
            self._enter(ctx, CRESTING)
            return self._tick_cresting(world, ctx)
        if ctx.tp_phase == "post":
            if self._now < ctx.tp_post_until:
                return self._emit(
                    ctx, EXEC, self._actions.direction_only(vertical=-1), "teleport_post_hold"
                )
            self._enter(ctx, CRESTING)
            return self._tick_cresting(world, ctx)
        self._enter(ctx, CRESTING)
        return self._tick_cresting(world, ctx)

    def _tick_teleport_cresting(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        """CRESTING：按 min_confirm_dist_px 判位移确认；落到 dst 进 SETTLE，超时/落错平台重规划。"""
        step = ctx.step
        min_dist = float(self._teleport["min_confirm_dist_px"])
        x0 = float(ctx.tp_x0) if ctx.tp_x0 is not None else float(step.src_x)
        y0 = float(ctx.tp_y0) if ctx.tp_y0 is not None else float(step.src_y)
        moved = (
            abs(float(world.wx) - x0) >= min_dist
            or abs(float(world.wy) - y0) >= min_dist
        )
        if moved and world.plat_id == step.dst_plat_id:
            self._enter(ctx, SETTLE)
            return self._tick_settle(world, ctx)
        if moved and world.plat_id is not None and world.plat_id != step.dst_plat_id:
            # 平台归属来自视觉、瞬移落台瞬间可能滞后一两帧仍报旧平台：脚底高度已到目标
            # 平台高度时先继续等确认（确认窗到期仍不对再按 teleport_unsettled 重规划），
            # 避免一帧滞后误判 teleport_missed 打断整段路线。
            if abs(float(world.wy) - float(step.dst_y)) > 45.0:
                return self._replan(ctx, "teleport_missed")
        if self._now >= ctx.tp_confirm_until:
            # 确认窗超时统一重规划：未位移=teleport_failed；已位移但 plat_id 持续为 None
            # （迟迟没归属到 dst）也立即退出 wait，避免干等到 step_timeout_sec(10s)。
            reason = "teleport_unsettled" if moved else "teleport_failed"
            return self._replan(ctx, reason)
        return self._emit(ctx, CRESTING, self._actions.release(), "teleport_confirm_wait")

    def _tick_walk_teleport(
        self,
        world: WorldState,
        ctx: _StepCtx,
        step: RouteStep,
        *,
        target_x: float | None = None,
        emit_state: str = EXEC,
    ) -> NavResult | None:
        """同平台 WALK 水平瞬移机会加速；返回 None 表示本帧继续普通行走。

        与 Maple_xfeat walk_to_x 同逻辑：
        - 方向前置 → 瞬移键按住随机时长（→ 松开）；
        - 按键序列完成后立即恢复普通 WALK，不等待位移确认窗；
        - 触发门槛/落点安全判断统一走 ``teleport_policy.horizontal_teleport_direction``。
        ``target_x`` 非空时按该目标点算剩余距离（供 TELEPORT 步的 ALIGN 长距离对齐复用）。
        """
        tp = self._teleport
        target = float(step.dst_x) if target_x is None else float(target_x)
        if ctx.walk_tp_active:
            direction = ctx.walk_tp_dir or _sign(target - float(world.wx))
            if not self._teleport_usable():
                self._clear_walk_teleport(ctx)
                return None
            key = str(tp["key"])
            if ctx.tp_phase == "pre":
                if self._now < ctx.tp_pre_until:
                    return self._emit(
                        ctx,
                        emit_state,
                        self._actions.direction_only(direction=direction),
                        "teleport_pre_hold",
                    )
                ctx.tp_phase = "press"
                self._teleport_cooldown_until = self._now + sample_cooldown_sec(tp)
                return self._emit(
                    ctx, emit_state, self._actions.teleport(key, direction=direction), "teleport"
                )
            if ctx.tp_phase == "press" and self._now < ctx.tp_until:
                return self._emit(
                    ctx,
                    emit_state,
                    self._actions.teleport(key, direction=direction),
                    "teleport_hold",
                )
            # 水平瞬移无后置保持：瞬移键松开后立即回普通行走，由冷却阻断连按。
            self._clear_walk_teleport(ctx)
            return None
        if self._walk_teleport_suppressed:
            # 刚出招且附近仍有存活/闪白怪：允许普通步行，但不发起瞬移逃离怪堆。
            return None
        if not tp["walk_accel_enabled"] or not self._teleport_ready():
            return None
        if self._now < self._jump_block_until:
            return None
        # 站稳门禁：与 _tick_teleport() 对齐，腾空/被击飞瞬间不发起水平机会瞬移，
        # 未站稳直接回退普通行走，避免白耗冷却。
        if abs(float(world.vy)) > float(self._teleport.get("stand_max_vy_px", 40.0)):
            return None
        # 落地/静止判定用平台归属 + 非挂绳；不再用容易抖动误判的速度阈值。
        if world.plat_id is None or world.rope_id is not None:
            return None
        raw_eff = float(getattr(world, "eff_x", world.wx))
        cur_x = raw_eff if math.isfinite(raw_eff) else float(world.wx)
        remaining = target - cur_x
        if step.action == "TELEPORT" and emit_state == ALIGN:
            # TELEPORT 步骤 ALIGN 只用水平瞬移赶长距离；距起跳点 src_x 已接近
            # 一个瞬移步长（或即将进 EXEC）时禁止再发起机会式 walk_accel，
            # 避免刚按完水平瞬移立刻进 EXEC | teleport_cooldown_wait 自等冷却。
            dist_px = float(tp.get("horizontal_dist_px", 0.0) or 0.0)
            margin_px = float(tp.get("walk_prefer_margin_px", 0.0) or 0.0)
            tap_px = float(self._p.get("align_tap_px", 0.0) or 0.0)
            src_x = getattr(step, "src_x", None)
            near_remaining = (
                float(src_x) - cur_x if src_x is not None else remaining
            )
            # 同时看 src_x 与实际对齐目标 target_x 的剩余距离：只跳一次就落进
            # align_tap 区同样会导致进 EXEC 时还在 walk_accel 冷却里自等。
            if (
                dist_px > 0.0
                and min(abs(near_remaining), abs(float(remaining)))
                <= dist_px + margin_px + tap_px + 1e-9
            ):
                return None
            # 单步机会瞬移上限 + 无进展退避：连续发起仍停在原地时回退普通步行，
            # 避免把 TELEPORT ALIGN 拖成 preempt_starved / teleport_missed。
            if ctx.align_walk_tp_disabled:
                return None
            max_attempts = int(self._p.get("teleport_align_max_walk_tp", 2))
            if max_attempts > 0 and ctx.align_walk_tp_count >= max_attempts:
                ctx.align_walk_tp_disabled = True
                return None
            cur_dist = abs(float(remaining))
            if ctx.align_walk_tp_last_dist is not None:
                min_progress = float(
                    self._p.get("teleport_align_min_progress_px", 24.0)
                )
                if cur_dist >= float(ctx.align_walk_tp_last_dist) - min_progress + 1e-9:
                    ctx.align_walk_tp_disabled = True
                    return None
        bounds = (
            self._platform_bounds(world.plat_id)
            if self._platform_bounds is not None
            else None
        )
        direction = horizontal_teleport_direction(
            tp,
            current_x=cur_x,
            remaining=remaining,
            bounds=bounds,
            tolerance=0.0,
            prefer=False,
            speed_scale=1.0,
        )
        if direction == 0:
            return None
        if self._teleport_landing_safe is not None:
            # 与 horizontal_teleport_direction() 同一坐标基准：用已校验有限值的 eff_x（cur_x）。
            land_x = cur_x + direction * float(tp["horizontal_dist_px"])
            try:
                if not bool(self._teleport_landing_safe(int(world.plat_id), land_x)):
                    return None
            except Exception:
                return None
        key = str(tp["key"])
        pre = direction_pre_hold_sec(tp, vertical=False)
        press = sample_press_sec(tp)
        if step.action == "TELEPORT" and emit_state == ALIGN:
            ctx.align_walk_tp_count += 1
            ctx.align_walk_tp_last_dist = abs(float(remaining))
        ctx.walk_tp_active = True
        ctx.walk_tp_dir = direction
        ctx.tp_x0 = float(world.wx)
        ctx.tp_y0 = float(world.wy)
        ctx.tp_press_sec = press
        ctx.tp_pre_until = self._now + pre
        ctx.tp_until = self._now + pre + press
        ctx.tp_phase = "pre" if pre > 1e-9 else "press"
        if ctx.tp_phase == "press":
            self._teleport_cooldown_until = self._now + sample_cooldown_sec(tp)
        self._begin_teleport_guard(
            "right" if direction > 0 else "left",
            pre + press + float(tp.get("guard_sec", 0.0)),
        )
        if ctx.tp_phase == "pre":
            return self._emit(
                ctx,
                emit_state,
                self._actions.direction_only(direction=direction),
                "teleport_pre_hold",
            )
        return self._emit(
            ctx, emit_state, self._actions.teleport(key, direction=direction), "teleport"
        )

    def _tick_down_jump(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        """``↓ + 跳`` 下跳：先单独按住 ↓，再叠跳；离台后立刻松 ↓。"""
        step = ctx.step
        if not ctx.jumped:
            # 起跳前必须还站在源平台上（ALIGN 已确认在 takeoff_range 内）。
            if world.plat_id is not None and world.plat_id != step.src_plat_id:
                return self._replan(ctx, "down_jump_off_platform")
            ctx.jumped = True
            ctx.jump_until = self._now + self._p["down_hold_sec"]
            return self._emit(ctx, EXEC, self._actions.down(), "down_hold")
        if not ctx.down_done:
            if self._now < ctx.jump_until:
                return self._emit(ctx, EXEC, self._actions.down(), "down_hold")
            ctx.down_done = True
            # ↓+跳 按下后要等角色真正离台：观测本身有 ~0.1s 延迟，且 125px 落差下落
            # 需要 ~0.33s；确认窗过短会在下落途中误判失败并重规划/误触发击退守卫。
            ctx.jump_until = self._now + max(
                self._p["jump_hold_sec"], float(self._p.get("down_jump_confirm_sec", 0.65))
            )
            return self._emit(ctx, EXEC, self._actions.down_jump(), "down_jump")
        # 已经穿过台面：立刻松开 ↓，交给 CRESTING 等落台。
        if world.wy > step.src_y + self._p["cresting_bottom_px"] or world.plat_id != step.src_plat_id:
            self._enter(ctx, CRESTING)
            return self._tick_cresting(world, ctx)
        if self._now < ctx.jump_until:
            return self._emit(ctx, EXEC, self._actions.down_jump(), "down_jump_hold")
        return self._replan(ctx, "down_jump_failed")

    def _tick_rope_grab(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        step = ctx.step
        direction = self._travel_dir(step)
        step_timeout = self._step_timeout_for(step, ctx)
        # 整步硬超时（按 Navigator 时钟与步骤累计时长双保险）：超时必释放按键并交回
        # 上层重规划（runtime 会把该边记失败并加权绕行）。
        if ctx.rope_deadline <= 0.0:
            ctx.rope_deadline = self._now + step_timeout
        if (
            self._now >= ctx.rope_deadline - 1e-9
            or ctx.elapsed >= step_timeout - 1e-9
        ):
            return self._replan(ctx, "rope_grab_timeout")
        # 单次起跳（jump_hold + 确认窗）硬超时：任何状态下都不得无限保持 grab_jump_hold。
        max_attempt = max(
            float(self._p["jump_hold_sec"]),
            float(self._p.get("jump_confirm_sec", 0.35)),
        ) + max(0.1, float(self._p["tap_press_sec"]))
        if (
            ctx.jumped
            and ctx.rope_jump_started_at is not None
            and (
                self._now - ctx.rope_jump_started_at >= max_attempt - 1e-9
                or ctx.elapsed - ctx.rope_jump_elapsed0 >= max_attempt - 1e-9
            )
        ):
            return self._replan(ctx, "grab_jump_timeout")
        # 连续多次在同一小范围起跳仍未挂上绳：按失败处理并交回上层加权换边。
        same_spot_x = max(
            float(self._p["grab_window_px"]) * 2.0,
            float(self._p["align_tap_px"]) * 2.0,
        )
        same_spot_y = max(
            float(self._p["cresting_bottom_px"]) * 3.0,
            float(self._p["grab_window_px"]) * 2.0,
        )
        max_same_spot = max(2, int(self._p.get("runup_max_retries", 5)))
        if not ctx.jumped:
            if self._now < self._jump_block_until:
                self._hold_progress_timers(ctx)
                return self._emit(ctx, EXEC, self._actions.release(), "jump_recover_wait")
            # 抓绳统一按文档板块五的斜跳抓：从编译器验证过的有效起跳窗中点起跳，
            # 空中按住「方向 + 上」沿抛物线扫抓（水平/竖直解析式已校验过轨迹与遮挡）。
            if step.is_static:
                if not self._in_takeoff_window(world, step):
                    self._enter(ctx, ALIGN)
                    return self._emit(
                        ctx, ALIGN, self._actions.release(), "align_wait"
                    )
            elif self.takeoff_window_past(world, direction, step):
                ctx.need_runup = True
                self._enter(ctx, ALIGN)
                return self._emit(
                    ctx, ALIGN, self._actions.release(), "runup_reset"
                )
            elif not self._in_runup_jump_zone(world, step, direction):
                return self._emit(ctx, EXEC, self._actions.walk(direction), "grab_runup")
            elif not self._has_runup_speed(world, step):
                ctx.runup_retries += 1
                max_retries = int(self._p.get("runup_max_retries", 5))
                if max_retries > 0 and ctx.runup_retries > max_retries:
                    return self._replan(ctx, "runup_failed")
                ctx.need_runup = True
                self._enter(ctx, ALIGN)
                return self._emit(
                    ctx, ALIGN, self._actions.release(), "runup_insufficient"
                )
            if world.plat_id is not None and world.plat_id != step.src_plat_id:
                return self._replan(ctx, "grab_off_platform")
            if not step.is_static and not self._rope_takeoff_height_ok(world, step):
                # 斜坡/坡面平台：起跳窗可能包含比计划起跳面更低的位置，提前从低处
                # 起跳会导致弧线落点低于绳底抓空；继续沿行进方向走到等高再起跳。
                if self.takeoff_window_past(world, direction, step):
                    ctx.need_runup = True
                    self._enter(ctx, ALIGN)
                    return self._emit(ctx, ALIGN, self._actions.release(), "runup_reset")
                return self._emit(
                    ctx, EXEC, self._actions.walk(direction), "grab_slope_align"
                )
            pos = (float(world.wx), float(world.wy))
            if ctx.rope_last_jump_pos is None:
                ctx.rope_same_spot_retries = 1
            else:
                last_x, last_y = ctx.rope_last_jump_pos
                if (
                    abs(pos[0] - last_x) <= same_spot_x + 1e-9
                    and abs(pos[1] - last_y) <= same_spot_y + 1e-9
                ):
                    ctx.rope_same_spot_retries += 1
                else:
                    ctx.rope_same_spot_retries = 1
            if ctx.rope_same_spot_retries > max_same_spot:
                return self._replan(ctx, "grab_repeated_failed")
            ctx.rope_jump_attempts += 1
            ctx.rope_last_jump_pos = pos
            ctx.rope_jump_started_at = self._now
            ctx.rope_jump_elapsed0 = ctx.elapsed
            ctx.jumped = True
            ctx.jump_y0 = float(world.wy)
            ctx.jump_until = self._now + self._p["jump_hold_sec"]
            ctx.takeoff_confirm_until = self._now + self._p["jump_confirm_sec"]
            return self._emit(ctx, EXEC, self._actions.jump_and_grab(direction), "grab_jump")
        if world.rope_id is not None and world.rope_id == step.rope_id:
            ctx.grabbed = True
        if ctx.grabbed:
            done = self._tick_climb_done(world, ctx, step, step.dst_y <= step.src_y)
            if done is not None:
                return done
            # 抓到过又掉了（怪击退/滑脱）：人已落回源平台高度却还挂着 grabbed，
            # 会一直按上等满 step_timeout（10s）。这里立刻结束这一步。
            # 注意必须同时校验高度回到源平台：小地图定位在低绳段(如 rope7 y≈1267)
            # 会瞬时误报 plat_id=P12 且 rope_id=None，只按 plat_id 判断会在低绳段
            # 每帧误 replan，导致原地反复跳抓同一根绳 60s 上不去。
            if (
                world.plat_id is not None
                and world.rope_id != step.rope_id
                and abs(float(world.wy) - float(step.src_y)) <= 18.0
            ):
                return self._replan(ctx, "grab_lost")
            # 固定朝目标方向按住：到达绳顶/绳底后必须继续按，让游戏把人「走」上台面；
            # 按 y 比较实时换向会在台面下方几像素处上下摆动，永远上不了台。
            up = step.dst_y <= step.src_y
            return self._emit(ctx, EXEC, self._actions.climb(up), "climb_to_anchor")
        if self._now < ctx.jump_until:
            if (
                ctx.rope_jump_started_at is not None
                and self._now - ctx.rope_jump_started_at >= max_attempt - 1e-9
            ):
                return self._replan(ctx, "grab_jump_timeout")
            return self._emit(ctx, EXEC, self._actions.jump_and_grab(direction), "grab_jump_hold")
        if (
            not ctx.grabbed
            and world.rope_id != step.rope_id
            and not self._jump_takeoff_confirmed(world, ctx)
        ):
            if self._now < ctx.takeoff_confirm_until:
                if (
                    ctx.rope_jump_started_at is not None
                    and self._now - ctx.rope_jump_started_at >= max_attempt - 1e-9
                ):
                    return self._replan(ctx, "grab_confirm_timeout")
                # 与 JUMP 同理：给感知留出反映离地/挂绳的时间，期间保持空中扫抓键。
                return self._emit(
                    ctx, EXEC, self._actions.grab(direction), "grab_confirm_wait"
                )
            # 与 JUMP 同理：抓绳起跳键被后摇/受击吞掉时，不能进 CRESTING 继续按方向+上
            # 走出平台边缘（非垂直绳的空中扫抓会带方向键）。
            ctx.jumped = False
            ctx.jump_y0 = None
            ctx.jump_until = 0.0
            ctx.takeoff_confirm_until = 0.0
            ctx.rope_jump_started_at = None
            self._enter(ctx, ALIGN)
            brake = (
                self._actions.walk(-direction)
                if (not step.is_static and direction != 0)
                else self._actions.release()
            )
            return self._emit(ctx, ALIGN, brake, "grab_not_launched")
        # 空中继续按「方向 + 上」扫抓，不再要求先走到绳轴附近再跳。
        self._enter(ctx, CRESTING)
        return self._tick_cresting(world, ctx)

    # ---- ROPE_CHAIN -----------------------------------------------------

    def _tick_rope_chain(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        """悬空绳链 / 双绳侧跳（文档板块五）：
        平台斜跳抓绳 → 爬到 Launch-Y → 侧跳抓下一根绳 → 爬到出口高度 → 跳上目标平台。
        """
        step = ctx.step
        chain = step.chain
        if not chain:
            return self._replan(ctx, "chain_empty")
        stage = chain[min(ctx.chain_stage, len(chain) - 1)]
        phase = ctx.chain_phase or "entry_jump"
        tol = self._p["align_stop_px"]

        if phase == "entry_jump":
            first = chain[0]
            direction = first.entry_dir or _sign(first.x - world.wx) or self._travel_dir(step)
            vertical = bool(first.entry_vertical)
            if not ctx.jumped:
                if not step.is_static:
                    if self.takeoff_window_past(world, direction, step):
                        ctx.need_runup = True
                        self._enter(ctx, ALIGN)
                        return self._emit(ctx, ALIGN, self._actions.release(), "chain_runup_past")
                    if not self._in_runup_jump_zone(world, step, direction):
                        return self._emit(ctx, EXEC, self._actions.walk(direction), "chain_runup")
                    if float(world.vx) * direction < self._p["inertia_vx_floor_px"]:
                        ctx.need_runup = True
                        self._enter(ctx, ALIGN)
                        return self._emit(ctx, ALIGN, self._actions.release(), "chain_runup_slow")
                if self._now < self._jump_block_until:
                    self._hold_progress_timers(ctx)
                    return self._emit(ctx, ALIGN, self._actions.release(), "jump_recover_wait")
                ctx.jumped = True
                ctx.jump_y0 = float(world.wy)
                ctx.jump_until = self._now + self._p["jump_hold_sec"]
                ctx.takeoff_confirm_until = self._now + self._p["jump_confirm_sec"]
                req = (
                    self._actions.jump_and_climb()
                    if vertical
                    else self._actions.jump_and_grab(direction)
                )
                return self._emit(ctx, EXEC, req, "chain_entry_jump")
            if world.rope_id == first.rope_id:
                ctx.grabbed = True
                ctx.chain_stage = 0
                ctx.chain_phase = "climb"
                return self._tick_rope_chain(world, ctx)
            if self._now < ctx.jump_until:
                req = (
                    self._actions.jump_and_climb()
                    if vertical
                    else self._actions.jump_and_grab(direction)
                )
                return self._emit(ctx, EXEC, req, "chain_entry_hold")
            if not self._jump_takeoff_confirmed(world, ctx):
                if self._now < ctx.takeoff_confirm_until:
                    req = (
                        self._actions.climb(True)
                        if vertical
                        else self._actions.grab(direction)
                    )
                    return self._emit(ctx, EXEC, req, "chain_entry_confirm_wait")
                ctx.jumped = False
                ctx.jump_y0 = None
                ctx.jump_until = 0.0
                ctx.takeoff_confirm_until = 0.0
                ctx.need_runup = not step.is_static
                self._enter(ctx, ALIGN)
                brake = (
                    self._actions.walk(-direction)
                    if (not step.is_static and direction != 0)
                    else self._actions.release()
                )
                return self._emit(ctx, ALIGN, brake, "chain_not_launched")
            ctx.chain_phase = "entry_air"
            phase = "entry_air"

        if phase == "entry_air":
            first = chain[0]
            if world.rope_id == first.rope_id:
                ctx.grabbed = True
                ctx.chain_stage = 0
                ctx.chain_phase = "climb"
                return self._tick_rope_chain(world, ctx)
            if world.plat_id is None:
                ctx.left_src = True
            elif world.plat_id != step.src_plat_id:
                ctx.left_src = True
            if world.plat_id is not None and ctx.left_src:
                return self._replan(ctx, "chain_entry_missed")
            if (
                world.plat_id == step.src_plat_id
                and self._now >= ctx.jump_until + 0.22
                and abs(float(world.vy)) <= 25.0
            ):
                return self._replan(ctx, "chain_entry_failed")
            direction = first.entry_dir or _sign(first.x - world.wx)
            if first.entry_vertical:
                return self._emit(ctx, EXEC, self._actions.climb(True), "chain_entry_air_up")
            rope_x = first.x
            wx = float(world.wx)
            dir_ = direction
            if direction < 0 and wx < rope_x - 18.0:
                dir_ = 1
            elif direction > 0 and wx > rope_x + 18.0:
                dir_ = -1
            return self._emit(ctx, EXEC, self._actions.grab(dir_), "chain_entry_air")

        if phase == "climb":
            if ctx.chain_stage >= len(chain):
                return self._replan(ctx, "chain_stage_oob")
            stage = chain[ctx.chain_stage]
            if world.rope_id != stage.rope_id:
                if world.plat_id is not None or abs(float(world.wx) - stage.x) > 24.0:
                    return self._replan(ctx, "chain_rope_lost")
            err = float(world.wy) - float(stage.launch_y)
            if abs(err) > tol:
                # 当前 y > target_y 说明目标在上方，按上
                return self._emit(ctx, EXEC, self._actions.climb(err > 0.0), "chain_climb")
            ctx.jump_until = 0.0
            ctx.jump_y0 = None
            if ctx.chain_stage + 1 < len(chain):
                ctx.chain_phase = "side_jump"
            else:
                ctx.chain_phase = "exit_jump"
            return self._tick_rope_chain(world, ctx)

        if phase == "side_jump":
            target = chain[ctx.chain_stage + 1]
            direction = stage.launch_dir
            if ctx.jump_until <= 0.0:
                ctx.jump_y0 = float(world.wy)
                ctx.jump_until = self._now + self._p["jump_hold_sec"]
                ctx.takeoff_confirm_until = self._now + self._p["jump_confirm_sec"]
                return self._emit(
                    ctx, EXEC, self._actions.walk_and_jump(direction), "chain_side_jump"
                )
            if world.rope_id == target.rope_id:
                ctx.chain_stage += 1
                ctx.chain_phase = "climb"
                ctx.grabbed = True
                ctx.jump_until = 0.0
                ctx.jump_y0 = None
                ctx.takeoff_confirm_until = 0.0
                return self._tick_rope_chain(world, ctx)
            if self._now < ctx.jump_until:
                return self._emit(
                    ctx, EXEC, self._actions.walk_and_jump(direction), "chain_side_hold"
                )
            if not self._jump_takeoff_confirmed(world, ctx):
                if self._now < ctx.takeoff_confirm_until:
                    # 给感知留时间确认已离绳/触绳：期间按空中转向键靠近目标绳。
                    wx = float(world.wx)
                    near = abs(wx - target.x) <= 3.0 * tol
                    dir_ = direction
                    if direction < 0 and wx < target.x - 18.0:
                        dir_ = 1
                    elif direction > 0 and wx > target.x + 18.0:
                        dir_ = -1
                    req = self._actions.grab(dir_) if near else self._actions.walk(direction)
                    return self._emit(ctx, EXEC, req, "chain_side_confirm_wait")
                # 仍挂在源绳上：松开跳键下一帧重试侧跳
                ctx.jump_until = 0.0
                ctx.jump_y0 = None
                ctx.takeoff_confirm_until = 0.0
                return self._emit(ctx, EXEC, self._actions.release(), "chain_side_retry")
            ctx.chain_phase = "side_air"
            ctx.jump_until = 0.0
            ctx.jump_y0 = None
            ctx.takeoff_confirm_until = 0.0
            return self._tick_rope_chain(world, ctx)

        if phase == "side_air":
            if ctx.chain_stage + 1 >= len(chain):
                return self._replan(ctx, "chain_stage_oob")
            target = chain[ctx.chain_stage + 1]
            if world.rope_id == target.rope_id:
                ctx.chain_stage += 1
                ctx.chain_phase = "climb"
                ctx.grabbed = True
                return self._tick_rope_chain(world, ctx)
            if world.plat_id is not None:
                return self._replan(ctx, "chain_side_missed")
            direction = stage.launch_dir
            wx = float(world.wx)
            rope_x = target.x
            near = abs(wx - rope_x) <= 3.0 * tol
            dir_ = direction
            if direction < 0 and wx < rope_x - 18.0:
                dir_ = 1
            elif direction > 0 and wx > rope_x + 18.0:
                dir_ = -1
            req = self._actions.grab(dir_) if near else self._actions.walk(dir_)
            return self._emit(ctx, EXEC, req, "chain_side_air")

        if phase == "exit_jump":
            direction = stage.launch_dir
            if ctx.jump_until <= 0.0:
                ctx.jump_y0 = float(world.wy)
                ctx.jump_until = self._now + self._p["jump_hold_sec"]
                ctx.takeoff_confirm_until = self._now + self._p["jump_confirm_sec"]
                return self._emit(
                    ctx, EXEC, self._actions.walk_and_jump(direction), "chain_exit_jump"
                )
            if self._now < ctx.jump_until:
                return self._emit(
                    ctx, EXEC, self._actions.walk_and_jump(direction), "chain_exit_hold"
                )
            if not self._jump_takeoff_confirmed(world, ctx):
                if self._now < ctx.takeoff_confirm_until:
                    return self._emit(
                        ctx, EXEC, self._actions.walk(direction), "chain_exit_confirm_wait"
                    )
                ctx.jump_until = 0.0
                ctx.jump_y0 = None
                ctx.takeoff_confirm_until = 0.0
                return self._emit(ctx, EXEC, self._actions.release(), "chain_exit_retry")
            ctx.chain_phase = "exit_air"
            ctx.jump_until = 0.0
            ctx.jump_y0 = None
            ctx.takeoff_confirm_until = 0.0
            return self._tick_rope_chain(world, ctx)

        # exit_air
        direction = stage.launch_dir
        low = step.dst_y - self._p["cresting_top_px"]
        high = step.dst_y + self._p["cresting_bottom_px"]
        in_band = low <= float(world.wy) <= high
        descending = float(world.vy) >= -5.0
        if descending and (
            world.plat_id == step.dst_plat_id
            or (in_band and abs(float(world.wy) - step.dst_y) <= self._p["cresting_bottom_px"])
        ):
            self._enter(ctx, SETTLE)
            return self._tick_settle(world, ctx)
        if world.plat_id is None:
            ctx.left_src = True
        elif world.plat_id != step.dst_plat_id and ctx.left_src:
            return self._replan(ctx, "chain_exit_missed")
        return self._emit(ctx, EXEC, self._actions.walk(direction), "chain_exit_air")

    # ---- CRESTING -------------------------------------------------------

    def _tick_cresting(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        step = ctx.step
        if step.action == "TELEPORT":
            return self._tick_teleport_cresting(world, ctx)
        # 跳抓后进入 CRESTING 继续扫抓：这里也要认绳，否则会一直按上挂在绳上不爬。
        if step.action == "ROPE_GRAB" and world.rope_id is not None and world.rope_id == step.rope_id:
            ctx.grabbed = True
        climbing = step.action in ("CLIMB", "CLIMB_DOWN") or ctx.grabbed
        if climbing:
            # 已抓住绳/在爬绳：必须持续按上/下直到真正站上目标平台；
            # 只凭 y 进带就松手会让角色挂在绳顶不动，下一步 WALK 也走不了。
            done = self._tick_climb_done(world, ctx, step, step.dst_y <= step.src_y)
            if done is not None:
                return done
        else:
            low = step.dst_y - self._p["cresting_top_px"]
            high = step.dst_y + self._p["cresting_bottom_px"]
            in_band = low <= world.wy <= high
            on_target = (
                world.plat_id == step.dst_plat_id
                or abs(world.wy - step.dst_y) <= self._p["cresting_bottom_px"]
            )
            moved = self._progress_moved(world, ctx, self._p["cresting_dx_px"])
            # 必须「已落回目标平台」或「处于下落段且在落点带内」才算落地：
            # 上跳会先向上穿过 dst_y（此时 vy 仍为负、人还在空中），
            # 只按 y 进带就 SETTLE 会让下一步 ALIGN 在空中就开始横移而飞过平台。
            descending = float(world.vy) >= -5.0
            if descending and (
                world.plat_id == step.dst_plat_id or (in_band and (on_target or moved))
            ):
                self._enter(ctx, SETTLE)
                return self._tick_settle(world, ctx)
        # 记录「真的离台了」：只有离台后重新落到平台才算跳失败，
        # 否则起跳前几帧的吸附会被误判（单测也靠这个保持稳定）。
        if world.plat_id != step.src_plat_id:
            ctx.left_src = True
        # 落回起跳平台 = 这跳没过去：立刻换路，别顶着 CRESTING 状态横跑
        # （现场出现过 JUMP 失败后沿平台右跑 6s 的情况）。抓住绳的情况不算落台。
        if (
            ctx.left_src
            and not ctx.grabbed
            and world.plat_id is not None
            and world.plat_id == step.src_plat_id
            and world.plat_id != step.dst_plat_id
        ):
            return self._replan(ctx, f"{step.action.lower()}_failed")
        # 落到「既不是起跳平台也不是目标平台」的第三层：立刻重规划。
        # 否则会一直顶着 CRESTING 保持方向键横跑，走出平台边缘掉到下层甚至地图底部。
        if (
            ctx.left_src
            and not ctx.grabbed
            and world.plat_id is not None
            and step.action in ("JUMP", "DROP", "DOWN_JUMP")
            and world.plat_id != step.dst_plat_id
            and world.plat_id != step.src_plat_id
        ):
            return self._replan(ctx, f"{step.action.lower()}_missed")
        # 跳抓失败：已经落回任意平台却没抓到绳 → 立刻换路。
        if (
            step.action == "ROPE_GRAB"
            and not ctx.grabbed
            and ctx.left_src
            and world.plat_id is not None
        ):
            return self._replan(ctx, "grab_failed")
        # 抓到过绳又滑脱/被击落到别的平台：立刻换路，别顶着 CRESTING 按上等 10s 超时。
        if (
            step.action == "ROPE_GRAB"
            and ctx.grabbed
            and world.plat_id is not None
            and world.plat_id != step.dst_plat_id
            and world.rope_id != step.rope_id
            and abs(float(world.wy) - float(step.src_y)) <= 18.0
        ):
            return self._replan(ctx, "grab_lost")
        # 下跳落到别的平台：说明最近层判断与实机不符（例如被别的台面接住），
        # 不能继续按当前步骤等 10s 超时。
        if (
            step.action == "DOWN_JUMP"
            and ctx.left_src
            and world.plat_id is not None
            and world.plat_id != step.dst_plat_id
        ):
            return self._replan(ctx, "down_jump_missed")
        if step.action in ("CLIMB", "CLIMB_DOWN") or ctx.grabbed:
            return self._emit(ctx, CRESTING, self._actions.climb(step.dst_y < world.wy), "crest_climb")
        if step.action == "ROPE_GRAB" and not ctx.grabbed:
            # 起跳没抓到绳却落回源平台：放开 jumped 回 ALIGN 重新对准再试，
            # 避免在 CRESTING 里按方向键横走/来回拉（旧实现会在绳轴两侧震荡 10s）。
            if (
                world.plat_id == step.src_plat_id
                and abs(float(world.vy)) <= 25.0
                and self._now >= ctx.jump_until + 0.22
            ):
                ctx.jumped = False
                self._enter(ctx, ALIGN)
                return self._emit(
                    ctx, ALIGN, self._actions.release(), "grab_align_retry"
                )
            # 空中持续扫抓：按住方向 + 上；越过绳轴还没抓住就反向拉回绳轴，不能继续飞出平台。
            dir_ = self._travel_dir(step)
            rope_x = float(step.dst_x)
            wx = float(world.wx)
            if dir_ < 0 and wx < rope_x - 18.0:
                return self._emit(ctx, CRESTING, self._actions.grab(1), "grab_back")
            if dir_ > 0 and wx > rope_x + 18.0:
                return self._emit(ctx, CRESTING, self._actions.grab(-1), "grab_back")
            return self._emit(ctx, CRESTING, self._actions.grab(dir_), "grab_air")
        return self._emit(ctx, CRESTING, self._actions.walk(self._travel_dir(step)), "crest_air")

    # ---- SETTLE ---------------------------------------------------------

    def _tick_settle(self, world: WorldState, ctx: _StepCtx) -> NavResult:
        if abs(world.vx) <= self._p["settle_vx_px"]:
            ctx.settle_hits += 1
        else:
            ctx.settle_hits = 0
        delay = self._edge_settle_delay(ctx.step)
        if (
            ctx.settle_hits >= int(self._p["settle_frames"])
            and (delay <= 0.0 or self._now - ctx.settle_entered >= delay)
        ):
            return self._advance(ctx)
        return self._emit(ctx, SETTLE, self._actions.release(), "settle")

    def _edge_settle_delay(self, step: RouteStep) -> float:
        """贴边平台落台后的额外静置：给 Combat 时间先手击杀落点旁的怪再走位。"""
        extra = float(self._params.get("edge_settle_sec", 0.0))
        if extra <= 0.0 or step.action not in ("JUMP", "DROP", "DOWN_JUMP", "ROPE_GRAB"):
            return 0.0
        provider = self._platform_bounds
        if provider is None or step.dst_plat_id is None or step.dst_x is None:
            return 0.0
        try:
            bounds = provider(step.dst_plat_id)
        except Exception:
            bounds = None
        if bounds is None:
            return 0.0
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError):
            return 0.0
        width = hi - lo
        edge_margin = min(float(step.dst_x) - lo, hi - float(step.dst_x))
        if width <= 280.0 or edge_margin <= 60.0:
            return extra
        return 0.0

    def _advance(self, ctx: _StepCtx) -> NavResult:
        plan = self._plan
        assert plan is not None
        completed_action = str(getattr(ctx.step, "action", "") or "")
        previous_action = str(self._last_completed_action or "")
        grace = max(0.0, float(self._p.get("landing_knockback_grace_sec", 0.0)))
        # 下跳/跳跃/瞬移落地后常紧跟一个极短 WALK 步骤（几毫秒完成）：
        # 若直接覆盖最近完成动作，落地宽限期就丢失，下一帧会被击退守卫误判。
        keep_landing_grace = (
            previous_action in _LANDING_GRACE_ACTIONS
            and completed_action not in _LANDING_GRACE_ACTIONS
            and grace > 0.0
            and abs(float(self._now) - float(self._last_completed_at)) <= grace + 1e-9
        )
        if not keep_landing_grace:
            self._last_completed_action = completed_action
            self._last_completed_at = float(self._now)
        next_index = ctx.index + 1
        if next_index >= len(plan.steps):
            self._ctx = None
            # 必须同时清空 _plan：否则 runtime 会看到「有路线但无上下文」，
            # 既不再规划也不再推进，永久停在 IDLE（现场就是这么卡住 30s 的）。
            self._plan = None
            self._last = NavResult(IDLE, (), len(plan.steps), len(plan.steps), finished=True, reason="done")
            self._submit_request(self._actions.release())
            return self._last
        guard = ctx.guard_until
        self._ctx = self._make_ctx(plan, next_index)
        self._ctx.guard_until = guard
        return self._emit(self._ctx, ALIGN, self._actions.release(), "next_step")

    # ---- 兜底判定 -------------------------------------------------------

    def _progress_moved(self, world: WorldState, ctx: _StepCtx, threshold: float) -> bool:
        """爬绳阶段看 Y 位移，其余看 X 位移——挂绳时 x 恒定，用 x 会误判无进展。"""
        value = self._axis_value(world, ctx)
        if ctx.progress_x is None:
            ctx.progress_x = value
            return False
        if abs(value - ctx.progress_x) >= threshold:
            ctx.progress_x = value
            ctx.progress_ts = self._now
            return True
        return False

    def _stuck_moved(self, world: WorldState, ctx: _StepCtx, threshold: float) -> bool:
        """撞墙检测专用位移锚点：与 ``_progress_moved`` 的看门狗锚点相互独立。"""
        value = self._axis_value(world, ctx)
        if ctx.stuck_x is None:
            ctx.stuck_x = value
            return False
        if abs(value - ctx.stuck_x) >= threshold:
            ctx.stuck_x = value
            ctx.stuck_ts = self._now
            return True
        return False

    def _axis_value(self, world: WorldState, ctx: _StepCtx) -> float:
        """爬绳阶段看 Y 位移，其余看 X 位移——挂绳时 x 恒定，用 x 会误判无进展。

        注意 ALIGN 阶段（走到绳轴/下跳点）角色仍在地面横向移动，此时必须看 X；
        否则 CLIMB/DOWN_JUMP 在 ALIGN 走十几像素就会被 0.9s 看门狗误判卡死。
        """
        if world.rope_id is not None or ctx.grabbed:
            return world.wy
        if ctx.phase in (EXEC, CRESTING) and ctx.step.action in (
            "CLIMB",
            "CLIMB_DOWN",
            "DOWN_JUMP",
        ):
            return world.wy
        return world.wx

    def _is_stuck(self, world: WorldState, ctx: _StepCtx) -> bool:
        """撞墙：窗口内位移 < ``wall_stuck_px`` 且确实在推方向键。"""
        # 空中不判撞墙：垂直起跳/跳抓时 x 本来就不该变。
        if world.plat_id is None:
            return False
        # 已抓住绳梯：x 恒定是正常的，爬升进度由 ``_progress_moved`` 走 Y 轴。
        if world.rope_id is not None:
            return False
        if not self._pushing(ctx):
            return False
        if self._stuck_moved(world, ctx, self._p["wall_stuck_px"]):
            return False
        return self._now - ctx.stuck_ts >= self._p["wall_window_sec"]

    def _pushing(self, ctx: _StepCtx) -> bool:
        # TELEPORT 在 EXEC 等冷却/后摇时松键站立（冷却 0.6s > wall_window 0.5s），
        # 不是推墙，绝不能进撞墙检测。
        # DOWN_JUMP 在 EXEC 按 ↓+跳并非水平推墙：起跳确认由 down_jump_confirm_sec 的
        # down_jump_failed 负责；若让 wall_window(0.5s) 先触发会把已经起跳的下跳判成
        # wall_reverse/REPLAN，清掉落地归因并误触发击退守卫。
        if ctx.step.action in ("CLIMB", "CLIMB_DOWN", "WALK", "TELEPORT", "DOWN_JUMP"):
            return False
        # 只认 EXEC：静态边在 ALIGN 里是「点按+刹车」，本来就会停顿，
        # 把它当撞墙会误触发反拉，实测直接把角色从小台（P14/P16）推下去。
        return ctx.phase == EXEC

    def _stalled(self, world: WorldState, ctx: _StepCtx) -> bool:
        """无进展看门狗：``watchdog_sec`` 内位移 < ``progress_px``。

        WALK 用更长的 ``walk_stall_sec``：走路被怪挡一下很常见，太敏感会频繁换路。
        """
        if ctx.phase not in (ALIGN, EXEC, CRESTING):
            return False
        if self._progress_moved(world, ctx, self._p["progress_px"]):
            return False
        window = self._p["walk_stall_sec"] if ctx.step.action == "WALK" else self._p["watchdog_sec"]
        return self._now - ctx.progress_ts >= window

    # ---- 输出 -----------------------------------------------------------

    def _replan(self, ctx: _StepCtx, reason: str) -> NavResult:
        if self._now < ctx.guard_until:
            # 保护窗内绝不允许 REPLAN：松键会把脱困跳掐断。
            return self._emit(ctx, EXEC, self._actions.jump(0), "guard_block")
        self._plan = None
        self._ctx = None
        self._last = NavResult(REPLAN, (), ctx.index, ctx.total, replan=True, reason=reason)
        self._submit_request(self._actions.release())
        return self._last

    def _emit(self, ctx: _StepCtx, state: str, request: KeyRequest, reason: str) -> NavResult:
        ctx.last_keys = tuple(request.keys)
        self._submit_request(request)
        self._last = NavResult(
            state=state,
            keys=tuple(request.keys),
            step_index=ctx.index,
            step_total=ctx.total,
            reason=reason,
        )
        return self._last

    def _submit_request(self, request: KeyRequest) -> None:
        if self._submit is not None:
            self._submit(request)

    def _enter(self, ctx: _StepCtx, phase: str) -> None:
        if ctx.phase == phase:
            return
        ctx.phase = phase
        ctx.settle_hits = 0
        if phase == SETTLE:
            ctx.settle_entered = self._now
        ctx.progress_x = None
        ctx.progress_ts = self._now
        ctx.stuck_x = None
        ctx.stuck_ts = self._now
        ctx.reversed = False
        ctx.reverse_until = 0.0
        if phase == ALIGN:
            ctx.tap_on = False
            ctx.tap_until = 0.0
            ctx.tap_dir = 0
            ctx.down_slow = False
            ctx.down_braking = False
            ctx.climb_jump_at = 0.0
            ctx.climb_jump_tried = False
            ctx.jump_y0 = None
            ctx.takeoff_confirm_until = 0.0
            ctx.chain_stage = 0
            ctx.chain_phase = "entry_jump"
        if phase == EXEC and ctx.step.action == "TELEPORT":
            # 对齐期的水平瞬移相位不得带入纵向瞬移 EXEC。
            self._clear_walk_teleport(ctx)

    # ---- 小工具 ---------------------------------------------------------

    def _step_timeout_for(self, step: RouteStep, ctx: _StepCtx | None = None) -> float:
        """单步总超时：WALK/抓绳/爬绳按距离动态放宽并封顶，其他动作固定值。"""
        base = float(self._p["step_timeout_sec"])
        action = str(getattr(step, "action", "") or "")
        factor = max(1.0, float(self._p.get("step_timeout_walk_factor", 1.1)))
        margin = max(0.0, float(self._p.get("step_timeout_walk_margin_sec", 3.0)))
        cap = max(base, float(self._p.get("step_timeout_walk_max_sec", 30.0)))
        speed = max(1e-6, float(self._p.get("walk_speed_px", 132.6)))
        if action == "WALK":
            try:
                dist = abs(float(step.dst_x) - float(step.src_x))
            except (TypeError, ValueError):
                return base
            dynamic = dist / speed * factor + margin
            return min(cap, max(base, dynamic))
        if action in ("ROPE_GRAB", "ROPE_CHAIN", "CLIMB", "CLIMB_DOWN"):
            try:
                src_x = float(step.src_x)
                src_y = float(step.src_y)
                dst_y = float(step.dst_y)
            except (TypeError, ValueError):
                return base
            start_x = getattr(ctx, "start_wx", None) if ctx is not None else None
            horizontal = abs(src_x - start_x) if start_x is not None else 0.0
            vertical = abs(dst_y - src_y)
            climb_speed = max(1e-6, float(self._p.get("climb_speed_px", 60.0)))
            dynamic = (
                horizontal / speed + vertical / climb_speed
            ) * factor + margin
            return min(cap, max(base, dynamic))
        return base

    @staticmethod
    def _travel_dir(step: RouteStep) -> int:
        if step.action in ("CLIMB", "CLIMB_DOWN"):
            return 0
        return _sign(step.dst_x - step.src_x)

    def _tick_climb_done(self, world: WorldState, ctx: _StepCtx, step: RouteStep, up: bool):
        """爬绳到端收尾：先继续按爬升方向一小段，确保真正站上台面再转 SETTLE。

        绳端容差（rope_top_platform_px / cresting_bottom_px）可能在角色还挂在绳上时
        就判定到达；此时若直接松键进 WALK，方向键在绳上无效会原地卡死。
        额外按住爬升方向 ``climb_disembark_sec`` 让游戏把人「走」上台面。
        """
        if not self._climb_done(step, world):
            # 已进入 disembark 收尾后，单帧 Y/plat_id 轻微抖动不应立即清空截止时刻
            # 造成 climb_disembark <-> climb 反复重启；允许连续少量 miss 仍保持按上收尾。
            if ctx.disembark_until > 0.0 and self._now < ctx.disembark_until:
                ctx.disembark_misses += 1
                max_miss = int(self._p.get("climb_disembark_miss_frames", 3))
                if ctx.disembark_misses <= max_miss:
                    return self._emit(
                        ctx, CRESTING, self._actions.climb(up), "climb_disembark"
                    )
            ctx.disembark_until = 0.0
            ctx.disembark_misses = 0
            return None
        ctx.disembark_misses = 0
        if ctx.disembark_until <= 0.0:
            ctx.disembark_until = self._now + self._p["climb_disembark_sec"]
        if self._now < ctx.disembark_until:
            return self._emit(ctx, CRESTING, self._actions.climb(up), "climb_disembark")
        ctx.disembark_until = 0.0
        self._enter(ctx, SETTLE)
        return self._tick_settle(world, ctx)

    def _climb_done(self, step: RouteStep, world: WorldState) -> bool:
        """爬绳到顶/到底：已站上目标平台，或已到绳端台面高度。

        绳端脚底通常还差台面 2~8px（实测绳 2 顶部停在台面下方 7.6px），此时继续按
        上/下不会再移动；必须结束爬绳步骤，交给下一步 WALK 横向走下绳（规划器会在
        挂绳起步且目标就在锚定平台时补一条 WALK 尾步）。
        """
        if world.plat_id == step.dst_plat_id:
            return True
        return self._reached_level(step, world)

    def _reached_level(self, step: RouteStep, world: WorldState) -> bool:
        """爬绳是否已到绳端（距目标台面 ``cresting_bottom_px`` 内）。"""
        margin = self._p["cresting_bottom_px"]
        if step.dst_y < step.src_y:  # 向上爬：绳顶脚底略低于台面
            return world.wy <= step.dst_y + margin
        return world.wy >= step.dst_y - margin  # 向下爬

    def _in_runup_jump_zone(
        self, world: WorldState, step: RouteStep, direction: int
    ) -> bool:
        """惯性边助跑起跳区：朝编译器给出的预判起跳点 ``src_x`` 触发，
        提前 ``inertia_jump_lead_px`` 覆盖一帧感知/按键延迟。

        旧逻辑在窗口「入口侧」就起跳（``low+lead`` / ``high-lead``），
        对宽窗口会过早离地：跳平台落点偏近，对悬空绳链（如 P3→R13）则水平
        飞行过久、到绳轴时已落到绳底以下导致反复抓空。现在统一按窗口内
        余量最大的最优样本 ``src_x`` 触发（到点前 lead 像素起跳）。
        """
        if step.takeoff_range is None:
            return True
        low, high = step.takeoff_range
        width = high - low
        if width <= 2.0:
            # 单点惯性跳到平台边缘（如 P17→P16 起跳点距右沿仅 2px）：原 ±align_stop_px
            # 触发在感知/CV 滞后下按键到达时人已出沿，实测多次未起跳直接掉下。
            # 对「向上跳 + 起跳点贴前进方向台沿」提前 edge_jump_lead_px 触发。
            edge_lead = self._single_point_edge_lead(step, direction)
            if edge_lead is not None:
                eff = float(world.eff_x)
                target = float(step.src_x) - direction * edge_lead
                if direction > 0:
                    return target - 1e-6 <= eff <= float(step.src_x) + self._p["align_stop_px"]
                return float(step.src_x) - self._p["align_stop_px"] <= eff <= target + 1e-6
            return self._in_takeoff_window(world, step)
        lead = min(float(self._p.get("inertia_jump_lead_px", 10.0)), width * 0.6)
        eff = float(world.eff_x)
        target = min(max(float(step.src_x), low), high)
        if direction > 0:
            return max(low, target - lead) - 1e-6 <= eff <= high + 1e-6
        if direction < 0:
            return low - 1e-6 <= eff <= min(high, target + lead) + 1e-6
        return self._in_takeoff_window(world, step)

    def _in_takeoff_window(self, world: WorldState, step: RouteStep) -> bool:
        if step.takeoff_range is None:
            return True
        low, high = step.takeoff_range
        # 仅单点窗口（如 [640,640]）按 align_stop_px 外扩：严格比较浮点坐标永远无法命中；
        # 正常起跳窗（哪怕只有 10px）必须保持严格，否则晚跳几像素就会飞过目标平台。
        tol = self._p["align_stop_px"]
        expand = tol if (high - low) <= 2.0 else 0.0
        return low - expand <= world.eff_x <= high + expand  # 延迟补偿后的位置判起跳窗


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0
