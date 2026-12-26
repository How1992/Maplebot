"""第 4 层 Patrol 最小版（T3.5）：热区航点循环 + 到达防抖 + 平台粘滞。

职责：
- 维护航点列表与当前索引，给出「下一个目标点」；
- 到达判定用**热区半径 + arrive_hold_sec 防抖**（站进热区后必须连续停留够久才算到达，
  防止路过边缘、被怪推一下就算到达）；
- **平台粘滞**：防抖期间 ``plat_id`` 必须仍是该航点的平台，一旦被撞飞/掉落就重新计时；
- **不可达跳过**：``skip_unreachable()`` 推进到下一个航点并**立即返回新航点**，
  调用方拿到返回值后必须立刻 return，绝不能让外层空路线把刚切好的航点覆盖掉。

本模块纯逻辑、无 IO、无时间源：``now`` 由调用方传入，便于单测与回放。
"""

from __future__ import annotations

import json
import sys

from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import WorldState

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"
DEFAULT_WAYPOINT_PATH = Path(__file__).resolve().parent.parent / "config" / "waypoints.json"

_REQUIRED_KEYS = (
    "arrive_radius_px",
    "arrive_hold_sec",
    "plat_y_tolerance_px",
    "max_consecutive_skip",
    "max_route_attempts",
)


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
    return params


@dataclass(frozen=True)
class Waypoint:
    """热区航点：站在 ``plat_id`` 上、离 ``x`` 不超过 ``radius`` 就算到达。"""

    x: float
    plat_id: int | None = None
    y: float | None = None
    radius: float | None = None
    label: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "Waypoint":
        return cls(
            x=float(data["x"]),
            plat_id=None if data.get("plat_id") is None else int(data["plat_id"]),
            y=None if data.get("y") is None else float(data["y"]),
            radius=None if data.get("radius") is None else float(data["radius"]),
            label=str(data.get("label", "")),
        )

    def to_dict(self) -> dict:
        return {
            "x": self.x,
            "plat_id": self.plat_id,
            "y": self.y,
            "radius": self.radius,
            "label": self.label,
        }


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
    def travel_grace_sec(self) -> float:
        return self._travel_grace

    def set_waypoints(self, waypoints: list[Waypoint]) -> None:
        self._waypoints = list(waypoints)
        self.reset()

    def reset(self) -> None:
        self._index = 0
        self._dwell_since = None
        self._consecutive_skip = 0

    # ---- 每帧判定 -------------------------------------------------------

    def update(self, world: WorldState, now: float) -> PatrolDecision:
        """判定是否到达；到达则推进到下一个航点。"""
        waypoint = self.current
        if waypoint is None:
            return PatrolDecision(None, self._index, exhausted=True, reason="no_waypoint")
        if self.exhausted:
            return PatrolDecision(waypoint, self._index, exhausted=True, reason="all_unreachable")
        if not self._inside(world, waypoint):
            self._dwell_since = None
            return PatrolDecision(waypoint, self._index, reason="travel")
        if self._dwell_since is None:
            self._dwell_since = now
        if now - self._dwell_since < self._hold:
            return PatrolDecision(waypoint, self._index, reason="dwell")
        # 防抖满：到达并推进
        self._dwell_since = None
        self._consecutive_skip = 0
        self._index = (self._index + 1) % len(self._waypoints)
        return PatrolDecision(self.current, self._index, arrived=True, reason="arrived")

    def skip_unreachable(self, reason: str = "unreachable") -> PatrolDecision:
        """跳过当前航点，**返回新航点**；调用方拿到后必须立刻 return。"""
        if not self._waypoints:
            return PatrolDecision(None, 0, exhausted=True, reason="no_waypoint")
        self._index = (self._index + 1) % len(self._waypoints)
        self._dwell_since = None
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
            elif waypoint.y is not None and abs(world.wy - waypoint.y) > self._ytol:
                return False
            elif waypoint.y is None:
                return False
        elif waypoint.y is not None and abs(world.wy - waypoint.y) > self._ytol:
            return False
        return True
