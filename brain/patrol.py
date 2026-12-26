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
import math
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
    if not isinstance(section, dict) or not bool(section.get("enabled", False)):
        return {"enabled": False}
    missing = [key for key in _HOTSPOT_REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"patrol.hotspot 缺少字段: {missing}")
    return {
        "enabled": True,
        "cluster_radius_px": max(1.0, float(section["cluster_radius_px"])),
        "cluster_dy_px": max(0.0, float(section["cluster_dy_px"])),
        "center_offset_px": float(section["center_offset_px"]),
        "min_targets": max(1, int(section["min_targets"])),
        "count_weight": float(section["count_weight"]),
        "distance_weight": max(0.0, float(section["distance_weight"])),
        "switch_margin": max(0.0, float(section["switch_margin"])),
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
        self._hotspot = _parse_hotspot(self._params.get("hotspot"))
        self._surface_lookup = None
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

    def set_waypoints(self, waypoints: list[Waypoint]) -> None:
        self._waypoints = list(waypoints)
        self.reset()

    def reset(self) -> None:
        self._index = 0
        self._dwell_since = None
        self._consecutive_skip = 0
        self._blocked_until.clear()
        self._last_hotspot_reason = ""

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
        names = self._hotspot.get("target_names") or ()
        result: list[tuple[float, float]] = []
        for item in world.monsters or ():
            if not isinstance(item, dict):
                continue
            if not bool(item.get("attackable", False)):
                continue
            if names and str(item.get("name", "")) not in names:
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
                if abs(mx - float(waypoint.x)) <= radius and abs(my - surface_y) <= dy_tol:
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
    ) -> int | None:
        candidates = [idx for idx in scores if idx != exclude]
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

    # ---- 每帧判定 -------------------------------------------------------

    def update(self, world: WorldState, now: float) -> PatrolDecision:
        """判定是否到达；到达则推进到下一个航点。

        开启 ``hotspot`` 后，在行进途中若当前可见怪物簇出现明显更密集的可达候选点，
        会切换目标（仅改目标索引，不产生任何按键）；没有可见目标时保持原顺序巡逻。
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
        if not self._inside(world, waypoint):
            self._dwell_since = None
            if self.hotspot_enabled:
                scores = self._score_hotspots(world, float(now))
                best = self._pick_hotspot(scores)
                if best is not None and best != self._index:
                    current = scores.get(self._index)
                    margin = float(self._hotspot["switch_margin"])
                    if current is None or scores[best][0] >= current[0] + margin:
                        self._index = best
                        self._last_hotspot_reason = f"switch:count={scores[best][1]}"
                        return PatrolDecision(
                            self.current,
                            self._index,
                            reason="hotspot_switch",
                        )
            return PatrolDecision(waypoint, self._index, reason="travel")
        if self._dwell_since is None:
            self._dwell_since = now
        if now - self._dwell_since < self._hold:
            return PatrolDecision(waypoint, self._index, reason="dwell")
        # 防抖满：到达并推进
        self._dwell_since = None
        self._consecutive_skip = 0
        if self.hotspot_enabled:
            scores = self._score_hotspots(world, float(now))
            next_idx = self._pick_hotspot(scores, exclude=self._index)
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

    def skip_unreachable(self, reason: str = "unreachable") -> PatrolDecision:
        """跳过当前航点，**返回新航点**；调用方拿到后必须立刻 return。"""
        if not self._waypoints:
            return PatrolDecision(None, 0, exhausted=True, reason="no_waypoint")
        self._dwell_since = None
        if self.hotspot_enabled:
            now = self._last_now
            self._blocked_until[self._index] = now + float(self._hotspot["skip_cooldown_sec"])
            scores = (
                self._score_hotspots(self._last_world, now)
                if self._last_world is not None
                else {}
            )
            next_idx = self._pick_hotspot(scores)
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
            elif waypoint.y is not None and abs(world.wy - waypoint.y) > self._ytol:
                return False
            elif waypoint.y is None:
                return False
        elif waypoint.y is not None and abs(world.wy - waypoint.y) > self._ytol:
            return False
        return True
