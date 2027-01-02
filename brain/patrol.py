"""第 4 层 Patrol 最小版（T3.5）：热区航点循环 + 到达防抖 + 平台粘滞。

职责：
- 维护航点列表与当前索引，给出「下一个目标点」；
- 到达判定用**热区半径 + arrive_hold_sec 防抖**（站进热区后必须连续停留够久才算到达，
  防止路过边缘、被怪推一下就算到达）；
- **平台粘滞**：防抖期间 ``plat_id`` 必须仍是该航点的平台，一旦被撞飞/掉落就重新计时；
- **不可达跳过**：``skip_unreachable()`` 推进到下一个航点并**立即返回新航点**，
  调用方拿到返回值后必须立刻 return，绝不能让外层空路线把刚切好的航点覆盖掉。

本模块纯逻辑、无阻塞 IO、无时间源：``now`` 由调用方传入，便于单测与回放；
仅通过 logbus 追加结构化诊断日志（内存非阻塞）。
"""

from __future__ import annotations

import json
import math
import sys

from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import WorldState
from logbus import INFO, get_bus

_LOG = get_bus()

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"
DEFAULT_WAYPOINT_PATH = Path(__file__).resolve().parent.parent / "config" / "waypoints.json"

_REQUIRED_KEYS = (
    "arrive_radius_px",
    "arrive_hold_sec",
    "plat_y_tolerance_px",
    "max_consecutive_skip",
    "max_route_attempts",
)

_HOTSPOT_REQUIRED_KEYS = (
    "cluster_radius_px",
    "cluster_dy_px",
    "center_offset_px",
    "min_targets",
    "count_weight",
    "distance_weight",
    "switch_margin",
    "skip_cooldown_sec",
)


def _parse_hotspot(section: dict | None) -> dict:
    """解析可选 ``patrol.hotspot`` 段；缺段/关闭平滑回退禁用，开启但缺字段报错。"""
    if not isinstance(section, dict):
        return {"enabled": False}
    enabled = bool(section.get("enabled", False))
    missing = [key for key in _HOTSPOT_REQUIRED_KEYS if key not in section]
    if missing:
        if enabled:
            raise ValueError(f"patrol.hotspot 缺少字段: {missing}")
        return {"enabled": False}
    return {
        "enabled": enabled,
        "cluster_radius_px": max(1.0, float(section["cluster_radius_px"])),
        "cluster_dy_px": max(0.0, float(section["cluster_dy_px"])),
        "cluster_down_dy_px": max(
            0.0, float(section.get("cluster_down_dy_px", section["cluster_dy_px"]))
        ),
        "center_offset_px": float(section["center_offset_px"]),
        "min_targets": max(1, int(section["min_targets"])),
        "count_weight": float(section["count_weight"]),
        "distance_weight": max(0.0, float(section["distance_weight"])),
        "switch_margin": max(0.0, float(section["switch_margin"])),
        # 可选：热点改选的最大位移距离（0=不限制）；防止已走到平台远端后
        # 被另一侧新刷的怪簇吸回去跨半个平台折返。
        "max_switch_distance_px": max(
            0.0, float(section.get("max_switch_distance_px", 0.0))
        ),
        "skip_cooldown_sec": max(0.0, float(section["skip_cooldown_sec"])),
        "target_names": tuple(str(item) for item in (section.get("target_names") or ())),
    }


def load_waypoints(map_id: int | None, path: Path | str | None = None) -> list["Waypoint"]:
    """按 ``map_id`` 读取航点（``config/waypoints.json`` 的 ``maps[<id>].waypoints``）。

    航点与物理参数分文件存放：阈值属于标定，航点属于地图配置，换图只改这一份。
    文件缺失、地图未配置或条目非法时返回空列表——由上层报 ``no_waypoint`` 并停手，
    不在这里抛异常打断主循环。
    """
    if map_id is None:
        return []
    target = Path(path) if path is not None else DEFAULT_WAYPOINT_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entry = (payload.get("maps") or {}).get(str(int(map_id))) or {}
    result: list[Waypoint] = []
    for item in entry.get("waypoints") or ():
        try:
            result.append(Waypoint.from_dict(item))
        except (KeyError, TypeError, ValueError):
            continue
    return result


def load_patrol_params(path: Path | str | None = None) -> dict:
    """读取 ``patrol`` 段；缺字段直接报错，不兜底。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("patrol")
    if not isinstance(section, dict):
        raise ValueError("physics_profile 缺少 patrol 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"patrol 缺少字段: {missing}")
    params = {key: float(section[key]) for key in _REQUIRED_KEYS}
    params["waypoints"] = list(section.get("waypoints") or ())
    # 可选：每条新路线开始时强制走完的移动宽限（期间 Combat 不抢权），
    # 避免在单层高密度平台连续刷怪导致巡逻路线长期停滞。
    params["travel_grace_sec"] = max(0.0, float(section.get("travel_grace_sec", 0.0)))
    # 可选：全图刷怪点可达 + 按当前可见怪物簇动态择点（缺段/关闭回退原顺序巡逻）。
    params["hotspot"] = _parse_hotspot(section.get("hotspot"))
    # 可选：平台清怪判定（离开平台前必须清完）时，刚受击闪白/短暂漏检的目标仍算存活：
    # 观测年龄与漏检次数在阈值内的非可攻击目标继续阻止推进，避免怪没死就离开平台。
    params["platform_clear_obs_age_sec"] = max(
        0.0, float(section.get("platform_clear_obs_age_sec", 0.5))
    )
    params["platform_clear_max_misses"] = max(
        0, int(section.get("platform_clear_max_misses", 8))
    )
    # 平台清怪判定的垂直基准偏移：缺省沿用 hotspot.center_offset_px（关闭热点时也保留校准值）。
    raw_hotspot = section.get("hotspot") if isinstance(section.get("hotspot"), dict) else {}
    params["platform_clear_center_offset_px"] = float(
        section.get(
            "platform_clear_center_offset_px", raw_hotspot.get("center_offset_px", 0.0)
        )
    )
    # 平台清怪判定的横向范围：以角色当前位置为圆心该半径内的存活怪才算「需要先清掉」；
    # 长平台（宽度数千像素）远端怪在攻击范围外，不能阻塞本次离台推进，否则会在长平台被钉死。
    params["platform_clear_radius_px"] = max(
        1.0, float(section.get("platform_clear_radius_px", 420.0))
    )
    # 离台清怪防抖确认窗：连续确认当前平台无存活怪达到该时长才允许推进到下一平台。
    params["platform_clear_hold_sec"] = max(
        0.0, float(section.get("platform_clear_hold_sec", 0.2))
    )
    # 热区停留清怪的「无战斗活动」超时：只有连续该时长既无近期出招、也无活怪数量
    # 变化（击杀/新目标进入）时才强制推进；Combat 持续交战时不会到点被踢走。
    params["platform_clear_max_wait_sec"] = max(
        0.0, float(section.get("platform_clear_max_wait_sec", 3.5))
    )
    # 单点停留绝对硬上限：无论是否持续交战/杀怪，达到后都必须推进，防止死站。
    params["platform_clear_hard_max_sec"] = max(
        params["platform_clear_max_wait_sec"],
        float(section.get("platform_clear_hard_max_sec", 12.0)),
    )
    # 同平台相邻航点扫描时，近身仍有存活怪也短暂停留清怪（仍受 max_wait 上限约束）。
    params["same_platform_clear_guard"] = bool(
        section.get("same_platform_clear_guard", True)
    )
    # 垂直判定额外容差：怪物受击/击退瞬间轻微腾空时仍算同平台存活怪；
    # 默认收紧到 12px，避免邻层怪物误判为同平台存活怪阻塞离台。
    params["platform_clear_y_extra_px"] = max(
        0.0, float(section.get("platform_clear_y_extra_px", 12.0))
    )
    # 掉落/击退落到新平台后的重锚策略（可按配置关闭或调冷却防抖）。
    params["reanchor_on_drop"] = bool(section.get("reanchor_on_drop", True))
    params["reanchor_cooldown_sec"] = max(
        0.0, float(section.get("reanchor_cooldown_sec", 6.0))
    )
    # 跨平台连续重锚节流窗口：窗口内最多允许 N 次重锚，防止相邻平台互踢跳过航点。
    params["reanchor_burst_window_sec"] = max(
        0.0, float(section.get("reanchor_burst_window_sec", 15.0))
    )
    params["reanchor_burst_max"] = max(
        0, int(section.get("reanchor_burst_max", 2))
    )
    # 同一平台重复重锚冷却：防止被反复击退回同一平台时在几个平台间原地循环。
    params["reanchor_platform_cooldown_sec"] = max(
        0.0, float(section.get("reanchor_platform_cooldown_sec", 45.0))
    )
    # 掉落重锚只允许选择当前进度之后、前向步数不超过路线总长该比例的航点，
    # 避免多段路线被打断时被拉回已经走过的小索引旧航点形成局部绕圈。
    params["reanchor_max_forward_frac"] = max(
        0.0, float(section.get("reanchor_max_forward_frac", 0.25))
    )
    # 重锚成功后短暂锁定当前航点，防止同帧/紧接着的 hotspot 选点把它覆盖到别的平台航点。
    params["reanchor_hotspot_lock_sec"] = max(
        0.0, float(section.get("reanchor_hotspot_lock_sec", 1.0))
    )
    # 关键寻路步骤（抓绳/下跳/瞬移等）被 Combat 持续抢占超过该上限时，
    # runtime 临时禁止 monster_priority 抢权，强制放行 Navigator 完成当前步骤。
    params["route_preempt_max_sec"] = max(
        0.0, float(section.get("route_preempt_max_sec", 2.5))
    )
    # DOWN_JUMP 对齐被打断达到上限后的禁抢防抖窗口：避免下一次对齐又重新等满 2.5s。
    params["route_preempt_guard_sec"] = max(
        0.0, float(section.get("route_preempt_guard_sec", 1.5))
    )
    # 运行期熔断：同一条 TELEPORT 边连续失败 / 短时连败全局熔断的禁用时长，
    # 以及同一条 DOWN_JUMP 边重复对齐超时/失败时的临时禁用时长。显式配置化，
    # 不再依赖 runtime 内部隐藏默认值。
    params["teleport_fail_edge_ban_sec"] = max(
        0.0, float(section.get("teleport_fail_edge_ban_sec", 3.0))
    )
    params["down_jump_fail_edge_ban_sec"] = max(
        0.0, float(section.get("down_jump_fail_edge_ban_sec", 3.0))
    )
    # Navigator 报 IDLE/done 后的短到点确认宽限：平台归属/坐标滞后几十毫秒时
    # 仍按当前航点已到达处理，禁止立即重规划同航点 1 步空 WALK。
    params["route_finish_grace_sec"] = max(
        0.0, float(section.get("route_finish_grace_sec", 0.6))
    )
    # 刚完成航点被 Combat 短暂抢占后交还：只要未被明显推离/传送远离同平台航点，
    # 宽限期内仍按已到达 dwell/推进，不再生成同航点 1 步 WALK 回拉。
    params["route_finish_rejoin_px"] = max(
        0.0, float(section.get("route_finish_rejoin_px", 140.0))
    )
    params["route_finish_combat_hold_sec"] = max(
        0.0, float(section.get("route_finish_combat_hold_sec", 4.0))
    )
    return params


@dataclass(frozen=True)
class Waypoint:
    """热区航点：站在 ``plat_id`` 上、离 ``x`` 不超过 ``radius`` 就算到达。"""

    x: float
    plat_id: int | None = None
    y: float | None = None
    radius: float | None = None
    label: str = ""
    hold_sec: float | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Waypoint":
        return cls(
            x=float(data["x"]),
            plat_id=None if data.get("plat_id") is None else int(data["plat_id"]),
            y=None if data.get("y") is None else float(data["y"]),
            radius=None if data.get("radius") is None else float(data["radius"]),
            label=str(data.get("label", "")),
            hold_sec=None if data.get("hold_sec") is None else max(0.0, float(data["hold_sec"])),
        )

    def to_dict(self) -> dict:
        result = {
            "x": self.x,
            "plat_id": self.plat_id,
            "y": self.y,
            "radius": self.radius,
            "label": self.label,
        }
        if self.hold_sec is not None:
            result["hold_sec"] = self.hold_sec
        return result


@dataclass(frozen=True)
class PatrolDecision:
    """一帧的巡逻决策。"""

    waypoint: Waypoint | None
    index: int
    arrived: bool = False
    skipped: bool = False
    exhausted: bool = False
    reason: str = ""


class Patrol:
    """航点循环。``update`` 只做判定，不产生任何按键。"""

    def __init__(
        self,
        waypoints: list[Waypoint] | None = None,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        map_id: int | None = None,
        waypoint_path: Path | str | None = None,
    ) -> None:
        self._params = dict(params) if params is not None else load_patrol_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"patrol 缺少字段: {missing}")
        self._radius = float(self._params["arrive_radius_px"])
        self._hold = float(self._params["arrive_hold_sec"])
        self._ytol = float(self._params["plat_y_tolerance_px"])
        self._max_skip = int(self._params["max_consecutive_skip"])
        self._max_attempts = max(1, int(self._params["max_route_attempts"]))
        self._travel_grace = max(0.0, float(self._params.get("travel_grace_sec", 0.0)))
        self._clear_obs_age = max(0.0, float(self._params.get("platform_clear_obs_age_sec", 0.5)))
        self._clear_max_misses = max(
            0, int(self._params.get("platform_clear_max_misses", 8))
        )
        self._clear_center_offset = float(
            self._params.get("platform_clear_center_offset_px", 0.0)
        )
        self._clear_radius = max(1.0, float(self._params.get("platform_clear_radius_px", 420.0)))
        self._clear_hold = max(0.0, float(self._params.get("platform_clear_hold_sec", 0.2)))
        self._clear_max_wait = max(
            0.0, float(self._params.get("platform_clear_max_wait_sec", 3.5))
        )
        self._clear_hard_max = max(
            self._clear_max_wait,
            float(self._params.get("platform_clear_hard_max_sec", 12.0)),
        )
        self._clear_activity_at: float | None = None
        self._last_live_count = 0
        self._same_platform_clear_guard = bool(
            self._params.get("same_platform_clear_guard", True)
        )
        self._combat_recent_provider = None
        self._combat_edge_blocked_provider = None
        self._clear_y_extra = max(0.0, float(self._params.get("platform_clear_y_extra_px", 12.0)))
        self._reanchor_on_drop = bool(self._params.get("reanchor_on_drop", True))
        self._reanchor_cd = max(0.0, float(self._params.get("reanchor_cooldown_sec", 6.0)))
        self._reanchor_burst_window = max(
            0.0, float(self._params.get("reanchor_burst_window_sec", 15.0))
        )
        self._reanchor_burst_max = max(
            0, int(self._params.get("reanchor_burst_max", 2))
        )
        self._reanchor_hotspot_lock_sec = max(
            0.0, float(self._params.get("reanchor_hotspot_lock_sec", 1.0))
        )
        self._route_preempt_max_sec = max(
            0.0, float(self._params.get("route_preempt_max_sec", 2.5))
        )
        self._route_preempt_guard_sec = max(
            0.0, float(self._params.get("route_preempt_guard_sec", 1.5))
        )
        self._finish_grace_until = 0.0
        self._finish_grace_radius = 0.0
        self._finish_grace_index = -1
        self._last_reanchor_ts = float("-inf")
        self._reanchor_history: list[float] = []
        self._reanchor_platform_cd = max(
            0.0, float(self._params.get("reanchor_platform_cooldown_sec", 45.0))
        )
        self._reanchor_max_forward_frac = max(
            0.0, float(self._params.get("reanchor_max_forward_frac", 0.25))
        )
        # 可选目标过滤回调 (name: str) -> bool：由组合根注入当前技能可作用类名白名单，
        # 被技能忽略的怪（如未训练/不可伤害目标）不阻塞离台清怪保护。
        self._target_filter = None
        self._clear_since: float | None = None
        self._zone_since: float | None = None
        self._visited_at: dict[int, float] = {}
        self._hotspot = _parse_hotspot(self._params.get("hotspot"))
        self._surface_lookup = None
        self._bounds_lookup = None
        self._last_now = 0.0
        self._last_world: WorldState | None = None
        self._blocked_until: dict[int, float] = {}
        self._last_hotspot_reason = ""
        if waypoints is not None:
            source = list(waypoints)
        elif map_id is not None:
            source = load_waypoints(map_id, waypoint_path)
        else:
            source = [Waypoint.from_dict(item) for item in self._params.get("waypoints") or ()]
        self._waypoints: list[Waypoint] = list(source)
        self._index = 0
        self._dwell_since: float | None = None
        self._consecutive_skip = 0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def waypoints(self) -> tuple[Waypoint, ...]:
        return tuple(self._waypoints)

    @property
    def index(self) -> int:
        return self._index

    @property
    def current(self) -> Waypoint | None:
        if not self._waypoints:
            return None
        return self._waypoints[self._index]

    @property
    def exhausted(self) -> bool:
        """连续跳过太多次：说明这组航点都不可达，巡逻应先停手。"""
        return self._max_skip > 0 and self._consecutive_skip >= self._max_skip

    @property
    def max_route_attempts(self) -> int:
        """同一个航点最多容忍几次连续重规划（超过就跳过，防死循环）。"""
        return self._max_attempts

    @property
    def arrive_radius_px(self) -> float:
        """默认到达热区半径（航点未显式配置 radius 时使用）。"""
        return self._radius

    @property
    def travel_grace_sec(self) -> float:
        return self._travel_grace

    @property
    def hotspot_enabled(self) -> bool:
        return bool(self._hotspot.get("enabled"))

    @property
    def last_hotspot_reason(self) -> str:
        return self._last_hotspot_reason

    def set_surface_lookup(self, lookup) -> None:
        """注入候选航点的平台表面 Y 查询 ``lookup(plat_id, x) -> y | None``。

        由运行时从只读拓扑注入；缺失时回退航点自带 ``y`` 或当前平台高度，
        保持 Patrol 纯逻辑、不直接读地图文件。
        """
        self._surface_lookup = lookup if callable(lookup) else None

    def set_platform_bounds(self, lookup) -> None:
        """注入平台横向边界查询 ``lookup(plat_id) -> (x_min, x_max) | None``。"""
        self._bounds_lookup = lookup if callable(lookup) else None

    def set_waypoints(self, waypoints: list[Waypoint]) -> None:
        self._waypoints = list(waypoints)
        self.reset()

    def select_start_index(self, world: WorldState) -> bool:
        """按当前位置就近选起点航点：同平台优先，其次横向距离最近。

        用于换图/自动生成航点后的首个目标选择，避免从远端首个航点开始反复跨层
        失败；找不到同平台航点时退化为全图横向最近。返回是否真的切换了 index。
        """
        if not self._waypoints or world.plat_id is None:
            return False
        plat = int(world.plat_id)
        wx = float(world.wx)
        best: int | None = None
        best_key: tuple[float, int] | None = None
        for idx, wp in enumerate(self._waypoints):
            if wp.plat_id is not None and int(wp.plat_id) != plat:
                continue
            key = (abs(float(wp.x) - wx), idx)
            if best_key is None or key < best_key:
                best_key, best = key, idx
        if best is None:
            for idx, wp in enumerate(self._waypoints):
                key = (abs(float(wp.x) - wx), idx)
                if best_key is None or key < best_key:
                    best_key, best = key, idx
        if best is None or int(best) == self._index:
            if best is not None:
                self._index = int(best)
            return False
        self._index = int(best)
        self._dwell_since = None
        return True

    def reset(self) -> None:
        self._index = 0
        self._dwell_since = None
        self._clear_since = None
        self._zone_since = None
        self._clear_activity_at = None
        self._last_live_count = 0
        self._visited_at.clear()
        self._last_reanchor_ts = float("-inf")
        self._reanchor_history.clear()
        self._consecutive_skip = 0
        self._blocked_until.clear()
        self._last_hotspot_reason = ""
        self._finish_grace_until = 0.0
        self._finish_grace_radius = 0.0
        self._finish_grace_index = -1

    @property
    def reanchor_on_drop(self) -> bool:
        """掉落/击退落到新平台后是否允许把当前航点重锚到所在平台。"""
        return self._reanchor_on_drop

    def set_target_filter(self, provider) -> None:
        """注入目标白名单过滤回调；None 表示不过滤（旧行为）。"""
        self._target_filter = provider if callable(provider) else None

    def _monster_target_allowed(self, item: dict) -> bool:
        """热点白名单 + 组合根技能目标过滤双重校验。"""
        name = str(item.get("name", "") or "")
        names = self._hotspot.get("target_names") or ()
        if names and name not in names:
            return False
        if self._target_filter is not None:
            try:
                if not bool(self._target_filter(name)):
                    return False
            except Exception:
                pass
        return True

    @property
    def reanchor_platform_cooldown_sec(self) -> float:
        return float(self._reanchor_platform_cd)

    @property
    def reanchor_cooldown_sec(self) -> float:
        """两次掉落重锚之间的最小间隔（防高低台反复跳变）。"""
        return self._reanchor_cd

    @property
    def reanchor_burst_window_sec(self) -> float:
        return self._reanchor_burst_window

    @property
    def reanchor_burst_max(self) -> int:
        return self._reanchor_burst_max

    @property
    def reanchor_hotspot_lock_sec(self) -> float:
        return self._reanchor_hotspot_lock_sec

    @property
    def route_preempt_max_sec(self) -> float:
        """关键寻路步骤允许被 Combat 持续抢占的上限（0=关闭防饿死）。"""
        return self._route_preempt_max_sec

    @property
    def route_preempt_guard_sec(self) -> float:
        """DOWN_JUMP 对齐抢断超时后的禁抢防抖窗口。"""
        return self._route_preempt_guard_sec

    @property
    def route_finish_grace_sec(self) -> float:
        return max(0.0, float(self._params.get("route_finish_grace_sec", 0.6)))

    @property
    def route_finish_rejoin_px(self) -> float:
        return max(0.0, float(self._params.get("route_finish_rejoin_px", 140.0)))

    @property
    def route_finish_combat_hold_sec(self) -> float:
        return max(
            0.0, float(self._params.get("route_finish_combat_hold_sec", 4.0))
        )

    def note_route_finished(self, now: float, arrive_tolerance_px: float = 0.0) -> None:
        """Navigator 刚报 finished/done：短窗内把当前航点视作已到达，避免同航点重规划。"""
        grace = self.route_finish_grace_sec
        if grace <= 0.0:
            return
        self._finish_grace_until = float(now) + grace
        self._finish_grace_radius = max(0.0, float(arrive_tolerance_px))
        self._finish_grace_index = int(self._index)

    def _in_finish_grace(self, world: WorldState, waypoint: Waypoint, now: float) -> bool:
        if self._finish_grace_index != int(self._index):
            return False
        if float(now) > self._finish_grace_until + 1e-9:
            return False
        if waypoint.plat_id is not None:
            if world.plat_id is not None:
                if int(world.plat_id) != int(waypoint.plat_id):
                    return False
            else:
                surface_y = self._waypoint_surface_y(waypoint, world)
                if surface_y is None or abs(world.wy - surface_y) > self._ytol:
                    return False
        radius = (
            float(waypoint.radius)
            if waypoint.radius is not None
            else float(getattr(self, "arrive_radius_px", 0.0) or 0.0)
        )
        return abs(float(world.wx) - float(waypoint.x)) <= (
            radius + self._finish_grace_radius + 1e-6
        )

    def reanchor_to_platform(self, world: WorldState, now: float | None = None) -> bool:
        """掉落到新平台后：优先重锚到当前进度之后、前向距离合理的同平台航点。

        - 只做同平台匹配（绝不跨层强行找一个目标）；
        - 仅接受沿巡逻顺序前向步数不超过 ``reanchor_max_forward_frac * 路线长度`` 的候选，
          拒绝被拉回索引更小的旧航点，避免几个平台之间反复绕圈；
        - 最近已访问（``reanchor_platform_cooldown_sec`` 内）或无可接受候选时保持原航点，
          由调用方走路径回来；返回 True 表示已切换航点索引并重置计时；
        - 全局冷却 ``reanchor_cooldown_sec`` 与跨平台连续重锚窗口双重节流，
          防止相邻平台 3~4s 内互踢重锚跳过中间航点。
        """
        if not self._waypoints or world.plat_id is None or world.rope_id is not None:
            return False
        plat = int(world.plat_id)
        cur = self.current
        if cur is not None and cur.plat_id is not None and int(cur.plat_id) == plat:
            # 仍在当前目标航点所在平台（同平台被击退）：不重锚，避免在同平台相邻航点间来回跳变。
            return False
        wx = float(world.wx)
        ts = float(self._last_now if now is None else now)
        if ts - self._last_reanchor_ts < float(self._reanchor_cd) - 1e-9:
            return False
        if self._reanchor_burst_window > 0.0 and self._reanchor_burst_max > 0:
            cutoff = ts - float(self._reanchor_burst_window)
            self._reanchor_history = [t for t in self._reanchor_history if t > cutoff]
            if len(self._reanchor_history) >= self._reanchor_burst_max:
                return False
        total = len(self._waypoints)
        max_forward = max(1, int(math.floor(total * self._reanchor_max_forward_frac + 0.5)))
        visit_cutoff = ts - float(self._reanchor_platform_cd)
        candidates: list[tuple[int, float, int]] = []
        for idx, wp in enumerate(self._waypoints):
            if wp.plat_id is None or int(wp.plat_id) != plat:
                continue
            steps = (idx - self._index) % total
            if steps <= 0 or steps > max_forward:
                continue
            if self._visited_at.get(idx, float("-inf")) > visit_cutoff:
                # 只在冷却窗口内访问过（或前向距离过大绕回）的旧航点不拉回。
                continue
            candidates.append((steps, abs(float(wp.x) - wx), idx))
        if not candidates:
            return False
        best = min(candidates)[2]
        self._index = int(best)
        self._dwell_since = None
        self._clear_since = None
        self._zone_since = None
        self._clear_activity_at = None
        self._last_live_count = 0
        self._last_reanchor_ts = ts
        if self._reanchor_burst_window > 0.0:
            cutoff = ts - float(self._reanchor_burst_window)
            self._reanchor_history = [t for t in self._reanchor_history if t > cutoff]
            self._reanchor_history.append(ts)
        return True

    # ---- 动态聚怪定位 ---------------------------------------------------

    def _waypoint_surface_y(self, waypoint: Waypoint, world: WorldState) -> float | None:
        if waypoint.y is not None:
            return float(waypoint.y)
        if self._surface_lookup is not None and waypoint.plat_id is not None:
            try:
                value = self._surface_lookup(int(waypoint.plat_id), float(waypoint.x))
            except Exception:
                value = None
            if value is not None and math.isfinite(float(value)):
                return float(value)
        if waypoint.plat_id is not None and world.plat_id is not None:
            if int(waypoint.plat_id) == int(world.plat_id):
                return float(world.wy)
        return None

    def _visible_targets(self, world: WorldState) -> list[tuple[float, float]]:
        result: list[tuple[float, float]] = []
        for item in world.monsters or ():
            if not isinstance(item, dict):
                continue
            if not bool(item.get("attackable", False)):
                continue
            if not self._monster_target_allowed(item):
                continue
            try:
                dx = float(item.get("dx", 0.0))
                dy = float(item.get("dy", 0.0))
            except (TypeError, ValueError):
                continue
            # 世界 y 向下：dy = 玩家脚底 y - 目标中心 y，故目标脚底
            # = wy - dy + center_offset_px，可直接与候选平台表面 y 比较。
            offset = float(self._hotspot.get("center_offset_px", 0.0))
            result.append((float(world.wx) + dx, float(world.wy) - dy + offset))
        return result

    def _score_hotspots(
        self, world: WorldState, now: float
    ) -> dict[int, tuple[float, int, float]]:
        """按可见怪物簇密度给候选航点打分：score = count*w - distance*w2。"""
        targets = self._visible_targets(world)
        if not targets:
            return {}
        radius = float(self._hotspot["cluster_radius_px"])
        dy_tol = float(self._hotspot["cluster_dy_px"])
        down_tol = float(self._hotspot.get("cluster_down_dy_px", dy_tol))
        min_targets = int(self._hotspot["min_targets"])
        count_weight = float(self._hotspot["count_weight"])
        distance_weight = float(self._hotspot["distance_weight"])
        scores: dict[int, tuple[float, int, float]] = {}
        for idx, waypoint in enumerate(self._waypoints):
            if self._blocked_until.get(idx, 0.0) > now:
                continue
            surface_y = self._waypoint_surface_y(waypoint, world)
            if surface_y is None:
                continue
            count = 0
            for mx, my in targets:
                # 可命中垂直带是非对称的：上层不可命中（向上只留 dy_tol），
                # 下层在群攻 reach_y_down 内可跨层命中（向下放宽到 down_tol）。
                dy = my - surface_y
                if abs(mx - float(waypoint.x)) <= radius and -dy_tol <= dy <= down_tol:
                    count += 1
            if count < min_targets:
                continue
            distance = math.hypot(float(waypoint.x) - float(world.wx), surface_y - float(world.wy))
            score = count * count_weight - distance * distance_weight
            scores[idx] = (score, count, distance)
        return scores

    def _pick_hotspot(
        self,
        scores: dict[int, tuple[float, int, float]],
        exclude: int | None = None,
        max_distance_px: float = 0.0,
    ) -> int | None:
        limit = max(0.0, float(max_distance_px or 0.0))
        candidates = [
            idx
            for idx in scores
            if idx != exclude and (limit <= 0.0 or scores[idx][2] <= limit + 1e-9)
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda idx: (scores[idx][0], -scores[idx][2], -idx),
        )

    def _next_unblocked_index(self, start: int, now: float) -> int | None:
        total = len(self._waypoints)
        for offset in range(1, total + 1):
            idx = (start + offset) % total
            if self._blocked_until.get(idx, 0.0) <= now:
                return idx
        return None

    def _monster_alive_hint(self, item: dict) -> bool:
        """目标是否仍算存活：可攻击，或仅限近期闪白漏检（gate_reason=extrapolated）。

        明确排除已死亡/消散/过期/漏检超限的框，避免死亡怪或轨迹残影阻塞离台推进。
        """
        state = str(item.get("state", "") or "").strip().lower()
        gate = str(item.get("gate_reason", "") or "")
        if state in ("dying", "dead"):
            return False
        if gate in ("dying", "dead", "misses_exceeded", "stale_observation"):
            return False
        if bool(item.get("attackable", False)):
            return True
        if gate != "extrapolated":
            # 只有光流外推造成的短暂漏检才视为闪白存活线索；死亡/桥接/无锚点等不算。
            return False
        try:
            obs_age = float(item.get("obs_age", 1e9))
            misses = int(item.get("misses", 0))
        except (TypeError, ValueError):
            return False
        return obs_age <= self._clear_obs_age + 1e-9 and misses <= self._clear_max_misses

    def _alive_items_in_window(
        self,
        world: WorldState,
        *,
        surface: float,
        lo: float,
        hi: float,
        center_offset: float,
        y_tol: float,
    ) -> list[dict]:
        """在给定高度/横向窗口内筛选仍算存活的目标（含闪白漏检中）。"""
        result: list[dict] = []
        for item in world.monsters or ():
            if not isinstance(item, dict):
                continue
            if not self._monster_alive_hint(item):
                continue
            if not self._monster_target_allowed(item):
                continue
            try:
                dx = float(item.get("dx", 0.0))
                dy = float(item.get("dy", 0.0))
            except (TypeError, ValueError):
                continue
            foot_y = float(world.wy) - dy + center_offset
            if abs(foot_y - surface) > y_tol + 1e-6:
                continue
            monster_x = float(world.wx) + dx
            if monster_x < lo - 1e-6 or monster_x > hi + 1e-6:
                continue
            result.append(item)
        return result

    def _platform_alive_items(self, world: WorldState, waypoint: Waypoint) -> list[dict]:
        """返回当前平台上、清怪判定窗口内仍算存活的目标列表（含闪白漏检中）。"""
        if waypoint.plat_id is None:
            return []
        if world.plat_id is None or int(world.plat_id) != int(waypoint.plat_id):
            return []
        if world.rope_id is not None:
            return []
        surface = self._waypoint_surface_y(waypoint, world)
        if surface is None:
            surface = float(world.wy)
        center_offset = float(self._clear_center_offset)
        # 兼容 dy 基准差异 + 受击/击退瞬间轻微腾空：垂直容差按 platform_clear_y_extra_px 放宽。
        y_tol = max(float(self._ytol), abs(center_offset)) + float(self._clear_y_extra)
        bounds = None
        if self._bounds_lookup is not None:
            try:
                bounds = self._bounds_lookup(int(waypoint.plat_id))
            except Exception:
                bounds = None
        # 清怪判定横向窗口：
        # - 热点模式保持原语义（整平台边界，无边界查询时退化为热点簇半径）；
        # - 普通巡逻用「角色当前位置 ± platform_clear_radius_px」与平台边界取交集：
        #   长平台远端怪不在攻击/追击范围，不能阻塞离台推进否则会被钉死。
        if self._hotspot.get("enabled"):
            cluster_radius = max(0.0, float(self._hotspot.get("cluster_radius_px", 0.0)))
            lo = float(waypoint.x) - cluster_radius
            hi = float(waypoint.x) + cluster_radius
            if bounds is not None:
                try:
                    lo, hi = float(bounds[0]), float(bounds[1])
                except (TypeError, ValueError, IndexError):
                    pass
        else:
            clear_radius = max(1.0, float(self._clear_radius))
            near_lo = float(world.wx) - clear_radius
            near_hi = float(world.wx) + clear_radius
            if bounds is not None:
                try:
                    lo = max(float(bounds[0]), near_lo)
                    hi = min(float(bounds[1]), near_hi)
                except (TypeError, ValueError, IndexError):
                    lo, hi = near_lo, near_hi
            else:
                lo, hi = near_lo, near_hi
        return self._alive_items_in_window(
            world,
            surface=surface,
            lo=lo,
            hi=hi,
            center_offset=center_offset,
            y_tol=y_tol,
        )

    def set_combat_recent_provider(self, provider) -> None:
        """注入 Combat.recently_engaged(now) 只读查询，用于短窗抑制 hotspot 切走。"""
        self._combat_recent_provider = provider if callable(provider) else None

    def set_combat_edge_blocked_provider(self, provider) -> None:
        """注入 Combat.edge_guard_blocking 只读查询：贴边拒战时不再原地等清怪。"""
        self._combat_edge_blocked_provider = provider if callable(provider) else None

    def _combat_edge_blocked(self, now: float) -> bool:
        provider = self._combat_edge_blocked_provider
        if not callable(provider):
            return False
        try:
            return bool(provider(float(now)))
        except Exception:
            return False

    def _combat_recently_engaged(self, now: float) -> bool:
        provider = self._combat_recent_provider
        if not callable(provider):
            return False
        try:
            return bool(provider(float(now)))
        except Exception:
            return False

    def has_nearby_live_monster(self, world: WorldState | None) -> bool:
        """角色当前位置附近是否存在可攻击或刚闪白漏检中的怪（供离台等待门禁复用）。"""
        if world is None or world.plat_id is None or world.rope_id is not None:
            return False
        center_offset = float(self._clear_center_offset)
        y_tol = max(float(self._ytol), abs(center_offset)) + float(self._clear_y_extra)
        radius = max(1.0, float(self._clear_radius))
        wx = float(world.wx)
        return bool(
            self._alive_items_in_window(
                world,
                surface=float(world.wy),
                lo=wx - radius,
                hi=wx + radius,
                center_offset=center_offset,
                y_tol=y_tol,
            )
        )

    def _platform_monster_alive(self, world: WorldState, waypoint: Waypoint) -> bool:
        """当前所在热点平台上是否仍有存活怪（含闪白漏检中）；防止怪未清完就推进到下一平台。

        与 ``hotspot.enabled`` 无关：即使关闭动态热点巡逻，离开平台前的清怪保护也生效。
        """
        return bool(self._platform_alive_items(world, waypoint))

    def _platform_monster_flashing(self, world: WorldState, waypoint: Waypoint) -> bool:
        """当前平台附近是否存在刚受击闪白/漏检中的存活怪（同平台扫点推进前需等待恢复/补刀）。"""
        return any(
            not bool(item.get("attackable", False))
            for item in self._platform_alive_items(world, waypoint)
        )

    # ---- 每帧判定 -------------------------------------------------------

    def update(
        self, world: WorldState, now: float, *, allow_hotspot: bool = True
    ) -> PatrolDecision:
        """判定是否到达；到达则推进到下一个航点。

        开启 ``hotspot`` 后，在行进途中若当前可见怪物簇出现明显更密集的可达候选点，
        会切换目标（仅改目标索引，不产生任何按键）；没有可见目标时保持原顺序巡逻。
        ``allow_hotspot=False`` 用于掉落重锚后的短暂锁定，跳过本次热点改写。
        """
        self._last_now = float(now)
        self._last_world = world
        if self._blocked_until:
            expired = [idx for idx, until in self._blocked_until.items() if until <= now]
            for idx in expired:
                self._blocked_until.pop(idx, None)
        waypoint = self.current
        if waypoint is None:
            return PatrolDecision(None, self._index, exhausted=True, reason="no_waypoint")
        if self.exhausted:
            return PatrolDecision(waypoint, self._index, exhausted=True, reason="all_unreachable")
        # 下一个航点仍在同一平台时，允许沿平台继续推进扫点，不因脚下零散刷新怪
        # 长期钉死在同一热点（长平台会被单只刷新怪拖住 100s+）；
        # 但附近仍有刚交战闪白中的残血怪时必须停下等恢复/补刀，不得直接扫走。
        # 下一步要离开当前平台时，保持「本平台附近怪清完并连续确认一段时间」的保护。
        next_wp = (
            self._waypoints[(self._index + 1) % len(self._waypoints)]
            if len(self._waypoints) > 1
            else waypoint
        )
        same_platform_next = (
            waypoint.plat_id is not None
            and next_wp.plat_id is not None
            and int(next_wp.plat_id) == int(waypoint.plat_id)
        )
        alive_items = self._platform_alive_items(world, waypoint)
        live_monsters = bool(alive_items)
        live_count = len(alive_items)
        flashing_near = any(
            not bool(item.get("attackable", False)) for item in alive_items
        )
        inside_now = self._inside(world, waypoint) or self._in_finish_grace(
            world, waypoint, float(now)
        )
        if not inside_now:
            self._dwell_since = None
            self._clear_since = None
            self._zone_since = None
            self._clear_activity_at = None
            self._last_live_count = 0
            if (
                self.hotspot_enabled
                and allow_hotspot
                and not self._combat_recently_engaged(float(now))
            ):
                scores = self._score_hotspots(world, float(now))
                best = self._pick_hotspot(
                    scores,
                    max_distance_px=float(
                        self._hotspot.get("max_switch_distance_px", 0.0)
                    ),
                )
                if best is not None and best != self._index:
                    current = scores.get(self._index)
                    margin = float(self._hotspot["switch_margin"])
                    best_wp = self._waypoints[best]
                    current_plat_live = bool(
                        self._platform_alive_items(world, waypoint)
                        if waypoint.plat_id is not None
                        and world.plat_id is not None
                        and int(waypoint.plat_id) == int(world.plat_id)
                        else self.has_nearby_live_monster(world)
                    )
                    cross_platform_switch = bool(
                        best_wp.plat_id is not None
                        and world.plat_id is not None
                        and int(best_wp.plat_id) != int(world.plat_id)
                    )
                    # 当前平台仍有可见活怪时，不因另一层热点分更高就把航点切走。
                    if not (current_plat_live and cross_platform_switch) and (
                        current is None or scores[best][0] >= current[0] + margin
                    ):
                        self._index = best
                        self._last_hotspot_reason = f"switch:count={scores[best][1]}"
                        return PatrolDecision(
                            self.current,
                            self._index,
                            reason="hotspot_switch",
                        )
            return PatrolDecision(waypoint, self._index, reason="travel")
        if self._zone_since is None:
            self._zone_since = float(now)
            self._clear_activity_at = float(now)
            self._last_live_count = live_count
        zone_elapsed = float(now) - float(self._zone_since)
        # 无战斗活动超时（不是从进热区起的固定总时长）：近期真实出招、或活怪数量
        # 变化（击杀/新目标进入）都刷新活动时间；否则连续无活动达到
        # platform_clear_max_wait_sec 才强制推进。同时保留绝对硬上限，防止死站。
        engaged_now = self._combat_recently_engaged(float(now))
        if engaged_now or live_count != self._last_live_count:
            self._clear_activity_at = float(now)
        self._last_live_count = live_count
        activity_at = (
            float(self._clear_activity_at) if self._clear_activity_at is not None else float(now)
        )
        idle_elapsed = float(now) - activity_at
        hard_elapsed = float(now) - float(self._zone_since)
        force_advance = (live_monsters or flashing_near) and (
            (self._clear_max_wait > 0.0 and idle_elapsed >= self._clear_max_wait - 1e-9)
            or (self._clear_hard_max > 0.0 and hard_elapsed >= self._clear_hard_max - 1e-9)
        )
        # 贴边拒战：角色已在该航点热区内，但 Combat 因击退安全边距整轮拒战
        # （贴边 + 台内方向有怪 → 返回空目标）。此时同平台清怪等待永远等不到
        # 怪死（Combat 根本不出手），实机 211041400 P5 右端落点 (1674,94) 会原地
        # 空等 3.5s 以上直到 force_advance。
        # - 下一航点同平台：直接推进到同平台下一航点，由 Navigator 带角色走进台内；
        # - 下一航点跨平台（要离台）：优先切到同平台、离台沿更远的航点先走进台内；
        #   没有同平台备选航点则跳过清怪等待直接推进离台（否则同样永远等不到怪死）。
        if (
            not force_advance
            and inside_now
            and (live_monsters or flashing_near or engaged_now)
            and self._combat_edge_blocked(float(now))
        ):
            prev_index = int(self._index)
            if same_platform_next:
                next_index = (prev_index + 1) % len(self._waypoints)
                log_message = "贴边拒战，跳过清怪等待推进同平台下一航点"
            else:
                inner_index = self._edge_away_same_platform_index(waypoint, now)
                if inner_index is not None:
                    next_index = int(inner_index)
                    log_message = "贴边拒战，切换到同平台更靠台内的航点"
                else:
                    next_index = (prev_index + 1) % len(self._waypoints)
                    log_message = "贴边拒战且无同平台备选，跳过清怪等待推进离台"
            _LOG.log_event(
                INFO,
                "patrol",
                log_message,
                reason="edge_step_away",
                waypoint_index=prev_index,
                next_index=next_index,
                plat_id=waypoint.plat_id,
                live_count=live_count,
                world_x=round(float(world.wx), 1),
            )
            self._visited_at[prev_index] = float(now)
            self._dwell_since = None
            self._clear_since = None
            self._zone_since = None
            self._clear_activity_at = None
            self._last_live_count = 0
            self._consecutive_skip = 0
            self._index = next_index
            return PatrolDecision(
                self.current, self._index, arrived=True, reason="edge_step_away"
            )
        if not same_platform_next:
            if (live_monsters or engaged_now) and not force_advance:
                # 已进入热区但下一步要离台：仍有存活怪，或刚真实出招仍处于战斗宽限窗
                # （目标可能闪白/受击漏检）时保持 dwell 并清空防抖起点；
                # 清怪并安静一段时间后重新起算离台确认窗（最大等待计时 _zone_since 不重置）。
                self._dwell_since = None
                self._clear_since = None
                return PatrolDecision(waypoint, self._index, reason="dwell")
            if not force_advance:
                # arrive_hold_sec 与 platform_clear_hold_sec 从同一时刻并行计时（取较大值），
                # 绝不串行累加罚站；无怪离台只需满足两者中较长的一个。
                if self._dwell_since is None:
                    self._dwell_since = now
                if self._clear_since is None:
                    self._clear_since = now
                if now - self._clear_since < self._clear_hold:
                    return PatrolDecision(waypoint, self._index, reason="dwell")
        else:
            if (
                flashing_near
                or (self._same_platform_clear_guard and live_monsters)
                or engaged_now
            ) and not force_advance:
                # 同平台扫点但仍有存活/刚受击闪白漏检/战斗仍在进行：先短暂停留清怪，
                # 达到 platform_clear_max_wait_sec 上限后由 force_advance 强制推进。
                self._dwell_since = None
                self._clear_since = None
                return PatrolDecision(waypoint, self._index, reason="dwell")
            self._clear_since = None
        hold = waypoint.hold_sec if waypoint.hold_sec is not None else self._hold
        if not force_advance:
            if self._dwell_since is None:
                self._dwell_since = now
            if now - self._dwell_since < hold:
                return PatrolDecision(waypoint, self._index, reason="dwell")
        if force_advance:
            _LOG.log_event(
                INFO,
                "patrol",
                "平台清怪等待超时强制推进",
                reason="force_advance",
                zone_elapsed=round(float(zone_elapsed), 2),
                idle_elapsed=round(float(idle_elapsed), 2),
                live_count=live_count,
            )
        # 防抖满（或达到热区最大等待上限强制推进）：记录旧航点访问时间并推进
        self._visited_at[int(self._index)] = float(now)
        if len(self._visited_at) > len(self._waypoints) * 2 + 8:
            cutoff = float(now) - max(float(self._reanchor_platform_cd), 1.0) * 2.0
            self._visited_at = {
                k: v for k, v in self._visited_at.items() if v >= cutoff
            }
        self._dwell_since = None
        self._clear_since = None
        self._zone_since = None
        self._clear_activity_at = None
        self._last_live_count = 0
        self._consecutive_skip = 0
        if force_advance and live_monsters and waypoint.plat_id is not None:
            # 平台清怪等待超时但仍有存活怪时：若顺序下一航点会离开当前平台，
            # 优先转到同平台内更靠近剩余活怪的航点继续清怪，避免把没死的怪丢下
            # 直接跨层去下一个平台。
            next_index = (self._index + 1) % len(self._waypoints)
            next_wp = self._waypoints[next_index]
            cross_platform = (
                next_wp.plat_id is not None
                and int(next_wp.plat_id) != int(waypoint.plat_id)
            )
            if cross_platform:
                monster_xs: list[float] = []
                for item in alive_items:
                    try:
                        monster_xs.append(float(world.wx) + float(item.get("dx", 0.0)))
                    except (TypeError, ValueError):
                        continue
                target_x = (
                    min(monster_xs, key=lambda value: abs(value - float(world.wx)))
                    if monster_xs
                    else float(world.wx)
                )
                nearest_live_dist = (
                    abs(target_x - float(world.wx))
                    if monster_xs
                    else float("inf")
                )
                same_candidates: list[tuple[float, int]] = []
                # 仅当剩余活怪仍在本地清怪半径内才改走同平台航点；远端另一侧
                # 新刷出的落单怪不值得横穿平台折返（防止长平台被反复拖住）。
                if nearest_live_dist <= float(self._clear_radius) + 1e-9:
                    for idx, wp in enumerate(self._waypoints):
                        if idx == self._index or wp.plat_id is None:
                            continue
                        if int(wp.plat_id) != int(waypoint.plat_id):
                            continue
                        if self._blocked_until.get(idx, 0.0) > now:
                            continue
                        same_candidates.append((abs(float(wp.x) - target_x), idx))
                if same_candidates:
                    self._index = min(same_candidates)[1]
                    self._last_hotspot_reason = "force_clear_same_platform"
                    return PatrolDecision(
                        self.current,
                        self._index,
                        arrived=True,
                        reason="arrived_same_platform_clear",
                    )
        if self.hotspot_enabled and allow_hotspot:
            scores = self._score_hotspots(world, float(now))
            next_idx = self._pick_hotspot(
                scores,
                exclude=self._index,
                max_distance_px=float(
                    self._hotspot.get("max_switch_distance_px", 0.0)
                ),
            )
            if next_idx is not None:
                self._index = next_idx
                self._last_hotspot_reason = f"next:count={scores[next_idx][1]}"
                return PatrolDecision(
                    self.current, self._index, arrived=True, reason="arrived_hotspot"
                )
            unblocked = self._next_unblocked_index(self._index, float(now))
            if unblocked is not None:
                self._index = unblocked
                return PatrolDecision(self.current, self._index, arrived=True, reason="arrived")
        self._index = (self._index + 1) % len(self._waypoints)
        return PatrolDecision(self.current, self._index, arrived=True, reason="arrived")

    def _edge_away_same_platform_index(
        self, waypoint: Waypoint, now: float
    ) -> int | None:
        """贴边拒战时挑选同平台、离平台边缘更远的航点（跨平台离台前先走进台内）。

        依赖注入的平台边界查询 ``_bounds_lookup``；无边界数据时返回 None，
        由调用方退化为直接跳过清怪等待推进离台。
        """
        if waypoint.plat_id is None or self._bounds_lookup is None:
            return None
        try:
            bounds = self._bounds_lookup(int(waypoint.plat_id))
        except Exception:
            bounds = None
        if bounds is None:
            return None
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError):
            return None

        def _edge_gap(x: float) -> float:
            return min(float(x) - lo, hi - float(x))

        current_gap = _edge_gap(float(waypoint.x))
        blocked_until = getattr(self, "_blocked_until", {}) or {}
        candidates: list[tuple[float, int]] = []
        for idx, wp in enumerate(self._waypoints):
            if idx == int(self._index):
                continue
            if wp.plat_id is None or int(wp.plat_id) != int(waypoint.plat_id):
                continue
            try:
                if float(blocked_until.get(idx, 0.0)) > float(now):
                    continue
            except (TypeError, ValueError):
                pass
            gap = _edge_gap(float(wp.x))
            if gap <= current_gap + 1e-6:
                continue
            candidates.append((-gap, idx))
        if not candidates:
            return None
        return min(candidates)[1]

    def skip_unreachable(self, reason: str = "unreachable") -> PatrolDecision:
        """跳过当前航点，**返回新航点**；调用方拿到后必须立刻 return。"""
        if not self._waypoints:
            return PatrolDecision(None, 0, exhausted=True, reason="no_waypoint")
        self._dwell_since = None
        self._clear_since = None
        self._zone_since = None
        self._clear_activity_at = None
        self._last_live_count = 0
        if self.hotspot_enabled:
            now = self._last_now
            self._blocked_until[self._index] = now + float(self._hotspot["skip_cooldown_sec"])
            scores = (
                self._score_hotspots(self._last_world, now)
                if self._last_world is not None
                else {}
            )
            next_idx = self._pick_hotspot(
                scores,
                max_distance_px=float(
                    self._hotspot.get("max_switch_distance_px", 0.0)
                ),
            )
            if next_idx is None:
                next_idx = self._next_unblocked_index(self._index, now)
            self._consecutive_skip = 0
            if next_idx is None:
                return PatrolDecision(
                    self.current, self._index, skipped=True, exhausted=True, reason=reason
                )
            self._index = next_idx
            self._last_hotspot_reason = f"skip:{reason}"
            return PatrolDecision(
                self.current,
                self._index,
                skipped=True,
                exhausted=False,
                reason=reason,
            )
        self._index = (self._index + 1) % len(self._waypoints)
        self._consecutive_skip += 1
        return PatrolDecision(
            self.current,
            self._index,
            skipped=True,
            exhausted=self.exhausted,
            reason=reason,
        )

    # ---- 到达判据 -------------------------------------------------------

    def _inside(self, world: WorldState, waypoint: Waypoint) -> bool:
        radius = self._radius if waypoint.radius is None else float(waypoint.radius)
        if abs(world.wx - waypoint.x) > radius:
            return False
        # 平台粘滞：必须在目标平台上，防止「从上层掠过 x」被误判到达。
        if waypoint.plat_id is not None:
            if world.plat_id is not None:
                if world.plat_id != waypoint.plat_id:
                    return False
            else:
                # 下跳/落地瞬间平台归属可能短暂为空：用航点/拓扑表面 Y 复核高度，
                # 避免刚在热区落稳却又规划出同航点 1 步 WALK->SETTLE->IDLE 空路线。
                surface_y = self._waypoint_surface_y(waypoint, world)
                if surface_y is None or abs(world.wy - surface_y) > self._ytol:
                    return False
        elif waypoint.y is not None and abs(world.wy - waypoint.y) > self._ytol:
            return False
        return True
