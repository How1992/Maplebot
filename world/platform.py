"""第 2 层平台 / 绳梯归属（T2.5）。

输入 ``StateEstimator`` 产出的 ``WorldState``，输出填好 ``plat_id / rope_id`` 的
``WorldState``（== 吸附后坐标）。本步只做归属与粘滞防抖，不做寻路、不判可达性。

验收行为（《开发任务蓝图》T2.5）：
- 平台边缘容差 ±12~16px、Y ±15px 不闪断；
- 地面平走粘滞，不被路过矮装饰物抢走归属；
- 挂绳 1~2 帧对称防抖，且 ``wx / eff_x`` 锁死吸附到 ``rope.x``；
- 仅吸附 Y，X 不吸平台中点。

地图数据来自用户已解码的 ``data/maps/<map_id>.json``（footholds / ladders），
默认合并参数见 ``config/platform_profile.json``；ID 在每次加载时按
(最低 Y, 最左 X) 稳定排序生成，保证同一地图内帧间稳定。
"""

from __future__ import annotations

import json
import math
import threading

from dataclasses import dataclass, replace
from pathlib import Path

from contracts import WorldState

DEFAULT_PLATFORM_PROFILE = Path(__file__).resolve().parent.parent / "config" / "platform_profile.json"
DEFAULT_MAP_ROOT = Path(__file__).resolve().parent.parent / "data" / "maps"

_REQUIRED_KEYS = (
    "edge_tolerance_px",
    "y_tolerance_px",
    "slope_x_slack_px",
    "debounce_frames",
    "rope_x_tolerance_px",
    "rope_detect_x_tolerance_px",
    "rope_y_tolerance_px",
    "rope_top_platform_px",
    "rope_debounce_frames",
    "foothold_merge_gap_px",
    "foothold_merge_dy_px",
    "min_foothold_width_px",
)


def load_platform_profile(path: Path | str | None = None) -> dict:
    target = Path(path) if path is not None else DEFAULT_PLATFORM_PROFILE
    profile = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_KEYS if key not in profile]
    if missing:
        raise ValueError(f"platform_profile 缺少字段: {missing}")
    return profile


@dataclass(frozen=True)
class Platform:
    """一条可站立平台：若干 foothold 线段合并后的结果。"""

    plat_id: int
    segments: tuple[tuple[float, float, float, float], ...]
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    def surface_y_at(self, x: float) -> float:
        """平台表面在 x 处的 Y；斜坡按线段线性插值，越界取最近端点。"""
        if x <= self.x_min:
            return self._endpoint_y(self.segments[0], left=True)
        if x >= self.x_max:
            return self._endpoint_y(self.segments[-1], left=False)
        for segment in self.segments:
            x1, y1, x2, y2 = segment
            low, high = (x1, x2) if x1 <= x2 else (x2, x1)
            if low - 1e-6 <= x <= high + 1e-6:
                if abs(x2 - x1) < 1e-9:
                    return y1
                ratio = (x - x1) / (x2 - x1)
                return y1 + ratio * (y2 - y1)
        return self.y_max

    @staticmethod
    def _endpoint_y(segment: tuple[float, float, float, float], left: bool) -> float:
        x1, y1, x2, y2 = segment
        if x1 <= x2:
            return y1 if left else y2
        return y2 if left else y1


@dataclass(frozen=True)
class Rope:
    """一根绳/梯：垂直可攀爬段；``is_ladder`` 来自地图数据 ``l=1``（梯子）。"""

    rope_id: int
    x: float
    y_top: float
    y_bottom: float
    is_ladder: bool = False

    def contains(self, x: float, y: float, x_tol: float, y_tol: float) -> bool:
        return abs(x - self.x) <= x_tol and self.y_top - y_tol <= y <= self.y_bottom + y_tol


class PlatformMap:
    """一张地图的平台与绳梯集合（只读）。"""

    def __init__(self, map_id: int, platforms: list[Platform], ropes: list[Rope]) -> None:
        self.map_id = int(map_id)
        self.platforms = tuple(platforms)
        self.ropes = tuple(ropes)

    @classmethod
    def from_map_payload(
        cls,
        payload: dict,
        merge_gap: float = 20.0,
        merge_dy: float = 12.0,
        min_width: float = 2.0,
    ) -> "PlatformMap":
        segments: list[tuple[float, float, float, float]] = []
        for item in payload.get("footholds") or ():
            try:
                x1, y1 = float(item["x1"]), float(item["y1"])
                x2, y2 = float(item["x2"]), float(item["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            # 垂直侧墙不是可站立平台（与 T3.1 构图判据一致），直接跳过。
            if abs(x2 - x1) < max(0.0, float(min_width)):
                continue
            segments.append((x1, y1, x2, y2))

        groups = _merge_segments(segments, float(merge_gap), float(merge_dy))
        platforms: list[Platform] = []
        for group in groups:
            ordered = tuple(sorted((_normalize(seg) for seg in group), key=lambda seg: min(seg[0], seg[2])))
            xs = [value for seg in ordered for value in (seg[0], seg[2])]
            ys = [value for seg in ordered for value in (seg[1], seg[3])]
            platforms.append(
                Platform(
                    plat_id=-1,
                    segments=ordered,
                    x_min=min(xs),
                    x_max=max(xs),
                    y_min=min(ys),
                    y_max=max(ys),
                )
            )
        # 稳定 ID：先按最低 Y，再按最左 X 排序；同一地图重复加载结果一致。
        platforms.sort(key=lambda item: (round(item.y_min, 3), round(item.x_min, 3)))
        platforms = [
            Platform(index, item.segments, item.x_min, item.x_max, item.y_min, item.y_max)
            for index, item in enumerate(platforms)
        ]

        ropes: list[Rope] = []
        for item in payload.get("ladders") or ():
            try:
                x = float(item["x"])
                y1, y2 = float(item["y1"]), float(item["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            is_ladder = bool(item.get("l") or item.get("is_ladder"))
            ropes.append(Rope(-1, x, min(y1, y2), max(y1, y2), is_ladder))
        ropes.sort(key=lambda item: (round(item.x, 3), round(item.y_top, 3)))
        ropes = [
            Rope(index, item.x, item.y_top, item.y_bottom, item.is_ladder)
            for index, item in enumerate(ropes)
        ]
        return cls(int(payload.get("map_id", payload.get("id", 0)) or 0), platforms, ropes)

    @classmethod
    def load(
        cls,
        map_id: int,
        root: Path | str | None = None,
        merge_gap: float = 20.0,
        merge_dy: float = 12.0,
        min_width: float = 2.0,
    ) -> "PlatformMap":
        base = Path(root) if root is not None else DEFAULT_MAP_ROOT
        payload = json.loads((base / f"{int(map_id)}.json").read_text(encoding="utf-8"))
        return cls.from_map_payload(payload, merge_gap, merge_dy, min_width)

    def platform(self, plat_id: int | None) -> Platform | None:
        if plat_id is None:
            return None
        for item in self.platforms:
            if item.plat_id == plat_id:
                return item
        return None


def _normalize(segment: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = segment
    return (x1, y1, x2, y2) if x1 <= x2 else (x2, y2, x1, y1)


def _connected(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    gap: float,
    dy_tol: float,
) -> bool:
    """两条水平/斜坡 foothold 是否属于同一层（端点邻近或重叠且高度接近）。"""
    ax1, ay1, ax2, ay2 = _normalize(a)
    bx1, by1, bx2, by2 = _normalize(b)
    # 端点邻近（含 gap）。
    for ax, ay in ((ax1, ay1), (ax2, ay2)):
        for bx, by in ((bx1, by1), (bx2, by2)):
            if abs(ax - bx) <= gap and abs(ay - by) <= dy_tol:
                return True
    # 水平重叠：重叠区内高度差足够小也算同层（斜坡衔接）。
    low = max(ax1, bx1)
    high = min(ax2, bx2)
    if low <= high:
        def y_at(x: float, seg: tuple[float, float, float, float]) -> float:
            x1, y1, x2, y2 = seg
            if abs(x2 - x1) < 1e-9:
                return y1
            ratio = (x - x1) / (x2 - x1)
            return y1 + ratio * (y2 - y1)

        if abs(y_at(low, (ax1, ay1, ax2, ay2)) - y_at(low, (bx1, by1, bx2, by2))) <= dy_tol:
            return True
    return False


def _merge_segments(
    segments: list[tuple[float, float, float, float]],
    gap: float,
    dy_tol: float,
) -> list[list[tuple[float, float, float, float]]]:
    """并查集合并同层 foothold；O(n²) 在地图加载期执行一次。"""
    count = len(segments)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(count):
        for j in range(i + 1, count):
            if _connected(segments[i], segments[j], gap, dy_tol):
                union(i, j)
    groups: dict[int, list[tuple[float, float, float, float]]] = {}
    for index, segment in enumerate(segments):
        groups.setdefault(find(index), []).append(segment)
    return list(groups.values())


class PlatformTracker:
    """把 ``WorldState`` 归属到平台/绳梯，并做粘滞防抖。"""

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        map_root: Path | str | None = None,
        map_id: int | None = None,
    ) -> None:
        self._profile = dict(profile) if profile is not None else load_platform_profile(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._profile]
        if missing:
            raise ValueError(f"platform_profile 缺少字段: {missing}")
        p = self._profile
        self._edge_tolerance = float(p["edge_tolerance_px"])
        self._y_tolerance = float(p["y_tolerance_px"])
        # 斜坡判台时的小地图 x 量化余量（半格，16px 刻度取 8px）：
        # 斜坡上 x 估计偏半格会经斜率放大成 Y 误差，固定 y_tolerance 会误判脱台。
        self._slope_x_slack = float(p["slope_x_slack_px"])
        self._debounce = max(1, int(p["debounce_frames"]))
        self._rope_x_tolerance = float(p["rope_x_tolerance_px"])
        # 感知侧挂绳识别容差：小地图 x 量化误差 ±8px + 区间卡尔曼不拉格心，
        # 绳轴估计可偏离真实绳轴约 11px；与编译器几何容差 rope_x_tolerance_px 分开。
        self._rope_detect_x_tolerance = float(p["rope_detect_x_tolerance_px"])
        self._rope_y_tolerance = float(p["rope_y_tolerance_px"])
        self._rope_top_platform = float(p["rope_top_platform_px"])
        self._rope_debounce = max(1, int(p["rope_debounce_frames"]))
        self._merge_gap = float(p["foothold_merge_gap_px"])
        self._merge_dy = float(p["foothold_merge_dy_px"])
        self._min_width = float(p["min_foothold_width_px"])

        self._map_root = Path(map_root) if map_root is not None else DEFAULT_MAP_ROOT
        self._map: PlatformMap | None = None
        self._map_id: int | None = None
        self._lock = threading.Lock()
        self._plat_id: int | None = None
        self._rope_id: int | None = None
        self._plat_candidate: int | None = None
        self._plat_hits = 0
        self._plat_misses = 0
        self._rope_candidate: int | None = None
        self._rope_hits = 0
        self._rope_misses = 0
        self.last_error = ""
        self._cache: dict[int, tuple[float, PlatformMap]] = {}
        if map_id is not None:
            self.set_map(map_id)

    # ---- 对外状态 -------------------------------------------------------

    @property
    def map_id(self) -> int | None:
        return self._map_id

    @property
    def platform_map(self) -> PlatformMap | None:
        """只读地图引用：UI 侧只读取，不得修改（PlatformMap 内部均为不可变对象）。"""
        return self._map

    @property
    def plat_id(self) -> int | None:
        with self._lock:
            return self._plat_id

    @property
    def rope_id(self) -> int | None:
        with self._lock:
            return self._rope_id

    def diagnostics(self) -> dict:
        return {
            "map_id": self._map_id,
            "platforms": 0 if self._map is None else len(self._map.platforms),
            "ropes": 0 if self._map is None else len(self._map.ropes),
            "plat_id": self._plat_id,
            "rope_id": self._rope_id,
            "plat_candidate": self._plat_candidate,
            "plat_hits": self._plat_hits,
            "plat_misses": self._plat_misses,
            "rope_candidate": self._rope_candidate,
            "rope_hits": self._rope_hits,
            "rope_misses": self._rope_misses,
            "last_error": self.last_error,
        }

    # ---- 地图切换 -------------------------------------------------------

    def set_map(self, map_id: int | None, payload: dict | None = None) -> None:
        """切换地图并清空归属状态；地图缺失时降级为全 None，不阻塞主循环。"""
        with self._lock:
            self._reset_state()
            self.last_error = ""
            if map_id is None:
                self._map = None
                self._map_id = None
                return
            self._map_id = int(map_id)
            self._map = None
            try:
                if payload is not None:
                    self._map = PlatformMap.from_map_payload(
                        payload, self._merge_gap, self._merge_dy, self._min_width
                    )
                else:
                    path = self._map_root / f"{int(map_id)}.json"
                    mtime = path.stat().st_mtime
                    cached = self._cache.get(int(map_id))
                    if cached is not None and cached[0] == mtime:
                        self._map = cached[1]
                    else:
                        self._map = PlatformMap.load(
                            int(map_id), self._map_root, self._merge_gap, self._merge_dy, self._min_width
                        )
                        self._cache[int(map_id)] = (mtime, self._map)
            except (OSError, ValueError, KeyError) as exc:
                # 地图数据缺失/损坏：plat_id/rope_id 保持 None，记录原因。
                self._map = None
                self.last_error = f"{type(exc).__name__}: {exc}"

    def _reset_state(self) -> None:
        self._plat_id = None
        self._rope_id = None
        self._plat_candidate = None
        self._plat_hits = 0
        self._plat_misses = 0
        self._rope_candidate = None
        self._rope_hits = 0
        self._rope_misses = 0

    # ---- 每帧归属 -------------------------------------------------------

    def resolve(self, state: WorldState) -> WorldState:
        """返回填好 plat_id / rope_id 与吸附坐标的新 ``WorldState``（不修改入参）。"""
        with self._lock:
            if self._map is None:
                return replace(state, plat_id=None, rope_id=None)
            candidate = self._find_rope(state)
            if candidate is not None and self._rope_end_platform_wins(candidate, state):
                # 绳顶锚点与平台面重叠：小地图 y 量化误差约 ±10px，站在/走过绳顶
                # 时会被误判挂绳。此时平台优先，并清掉绳梯状态交给平台解析。
                self._rope_id = None
                self._rope_candidate = None
                self._rope_hits = 0
                self._rope_misses = 0
                rope = None
            else:
                rope = self._resolve_rope(state)
            if rope is not None:
                # 挂绳：wx / eff_x 锁死到绳轴，plat_id 清空；只吸附 X，不动 Y。
                return replace(
                    state,
                    plat_id=None,
                    rope_id=rope.rope_id,
                    wx=rope.x,
                    eff_x=rope.x,
                )
            platform = self._resolve_platform(state)
            if platform is None:
                return replace(state, plat_id=None, rope_id=None)
            # 仅吸附 Y：把 wy 贴到平台表面；X 保持原始值，绝不吸到平台中点。
            surface = self._platform_snap_y(platform, state)
            return replace(state, plat_id=platform.plat_id, rope_id=None, wy=surface)

    # ---- 绳梯 -----------------------------------------------------------

    def _rope_end_platform_wins(self, rope: Rope, state: WorldState) -> bool:
        """站在绳端锚定平台上（含 y 量化误差/已站平台粘滞）时平台优先。

        绳梯两端都可能锚定平台；小地图 y 量化误差实测可达 ~10px，站在平台面上
        走过绳点时不能把归属让给绳梯（否则会误规划 CLIMB/挂绳原地不动）。
        """
        if self._map is None:
            return False
        for platform in self._map.platforms:
            if not self._rope_anchored_on(rope, platform):
                continue
            if state.wx < platform.x_min - self._edge_tolerance:
                continue
            if state.wx > platform.x_max + self._edge_tolerance:
                continue
            if abs(state.wy - platform.surface_y_at(state.wx)) <= self._rope_top_platform:
                return True
        return False

    def _rope_anchored_on(self, rope: Rope, platform: Platform) -> bool:
        """绳顶端或底端是否锚定在该平台表面（绳端通常比台面高/低 2px）。"""
        surface = platform.surface_y_at(rope.x)
        return (
            abs(surface - rope.y_top) <= self._rope_y_tolerance
            or abs(surface - rope.y_bottom) <= self._rope_y_tolerance
        )

    def _rope_hit(self, rope: Rope, state: WorldState) -> bool:
        """绳梯命中判定。

        绳顶以上不再算「挂在绳上」：贴绳爬到顶后人物脚底会略高于绳顶（实测 5px），
        此时应判回平台，否则规划器一直以为人在绳中段，反复生成「爬到顶」的步骤。
        边界用 ``<=``：绳顶通常比锚定平台面低 2px（``y_top - 2 == 台面 y``），
        站在/走过平台上的绳顶锚点时必须判回平台，不能被绳梯抢走归属。
        """
        if state.wy <= rope.y_top - 2.0:
            return False
        return rope.contains(
            state.wx, state.wy, self._rope_detect_x_tolerance, self._rope_y_tolerance
        )

    def _find_rope(self, state: WorldState) -> Rope | None:
        assert self._map is not None
        candidate: Rope | None = None
        best_distance = math.inf
        for rope in self._map.ropes:
            if not self._rope_hit(rope, state):
                continue
            distance = abs(state.wx - rope.x)
            if distance < best_distance:
                candidate, best_distance = rope, distance
        return candidate

    def _resolve_rope(self, state: WorldState) -> Rope | None:
        assert self._map is not None
        candidate = self._find_rope(state)

        if self._rope_id is None:
            self._rope_misses = 0
            if candidate is None:
                self._rope_candidate = None
                self._rope_hits = 0
                return None
            if candidate.rope_id == self._rope_candidate:
                self._rope_hits += 1
            else:
                self._rope_candidate = candidate.rope_id
                self._rope_hits = 1
            if self._rope_hits >= self._rope_debounce:
                self._rope_id = candidate.rope_id
                self._rope_candidate = None
                self._rope_hits = 0
                # 上绳瞬间清平台归属，避免 HUD 同时亮两处。
                self._plat_id = None
                self._plat_candidate = None
                self._plat_hits = 0
                self._plat_misses = 0
                return candidate
            return None

        attached = next((item for item in self._map.ropes if item.rope_id == self._rope_id), None)
        if attached is None:
            self._rope_id = None
            return None
        if self._rope_hit(attached, state):
            self._rope_misses = 0
            return attached
        # 对称防抖：离开候选需连续 N 帧才真正脱绳。
        self._rope_misses += 1
        if self._rope_misses >= self._rope_debounce:
            self._rope_id = None
            self._rope_candidate = None
            self._rope_hits = 0
            self._rope_misses = 0
            return None
        return attached

    # ---- 平台 -----------------------------------------------------------

    def _resolve_platform(self, state: WorldState) -> Platform | None:
        assert self._map is not None
        current = self._map.platform(self._plat_id)

        # 粘滞优先：当前平台仍有效时，绝不因为别的平台 |Δy| 更小而改归属。
        if current is not None and self._platform_valid(current, state):
            self._plat_candidate = None
            self._plat_hits = 0
            self._plat_misses = 0
            return current

        best: Platform | None = None
        best_key: tuple[float, float] | None = None
        for platform in self._map.platforms:
            if not self._platform_valid(platform, state):
                continue
            key = (self._platform_distance(platform, state), -platform.width)
            if best_key is None or key < best_key:
                best, best_key = platform, key

        if self._plat_id is not None:
            # 当前平台失效：连续 N 帧确认后才切换或清空，防边缘抖动。
            self._plat_misses += 1
            if best is None:
                self._plat_candidate = None
                self._plat_hits = 0
                if self._plat_misses >= self._debounce:
                    self._plat_id = None
                    self._plat_misses = 0
                    return None
                return current
            if best.plat_id == self._plat_candidate:
                self._plat_hits += 1
            else:
                self._plat_candidate = best.plat_id
                self._plat_hits = 1
            if self._plat_hits >= self._debounce and self._plat_misses >= self._debounce:
                self._plat_id = best.plat_id
                self._plat_candidate = None
                self._plat_hits = 0
                self._plat_misses = 0
                return best
            return current

        # 首次接入同样按帧防抖，避免单帧野点直接锁错平台。
        if best is None:
            self._plat_candidate = None
            self._plat_hits = 0
            return None
        if best.plat_id == self._plat_candidate:
            self._plat_hits += 1
        else:
            self._plat_candidate = best.plat_id
            self._plat_hits = 1
        if self._plat_hits >= self._debounce:
            self._plat_id = best.plat_id
            self._plat_candidate = None
            self._plat_hits = 0
            self._plat_misses = 0
            return best
        return None

    def _platform_valid(self, platform: Platform, state: WorldState) -> bool:
        if state.wx < platform.x_min - self._edge_tolerance:
            return False
        if state.wx > platform.x_max + self._edge_tolerance:
            return False
        return self._platform_distance(platform, state) <= self._y_tolerance

    def _platform_surface_range(
        self, platform: Platform, wx: float
    ) -> tuple[float, float]:
        """平台在 ``[wx-slack, wx+slack]`` 内的 Y 范围（斜坡按线段插值取极值）。"""
        lo = max(platform.x_min, wx - self._slope_x_slack)
        hi = min(platform.x_max, wx + self._slope_x_slack)
        if lo > hi:
            y = platform.surface_y_at(wx)
            return y, y
        ys = [platform.surface_y_at(lo), platform.surface_y_at(hi)]
        for x1, y1, x2, y2 in platform.segments:
            for vx, vy in ((x1, y1), (x2, y2)):
                if lo <= vx <= hi:
                    ys.append(vy)
        return min(ys), max(ys)

    def _platform_distance(self, platform: Platform, state: WorldState) -> float:
        low, high = self._platform_surface_range(platform, state.wx)
        if state.wy < low:
            return low - state.wy
        if state.wy > high:
            return state.wy - high
        return 0.0

    def _platform_snap_y(self, platform: Platform, state: WorldState) -> float:
        low, high = self._platform_surface_range(platform, state.wx)
        return min(max(state.wy, low), high)
