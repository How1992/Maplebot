"""在线 A* 寻路（纯 Python，无 IO、无截图、无硬件依赖）。

输入：``CompiledMap``（离线编译器产物，``data/compiled/<map_id>.json``）+ ``WorldState`` + 目标点。
输出：``contracts.RoutePlan``（``RouteStep`` 序列）。

设计要点（《开发任务蓝图》T3.3 / 一-3）：
- **纯函数搜索**：``plan()`` 只读内存里的 ``CompiledMap``，不做任何文件/网络/硬件访问，
  所以能离线单测与回放。落盘读取只发生在 ``from_compiled_dir()`` 构造期一次。
- **``_project()`` Y 轴硬门禁**：``plat_id`` 为空或指向 ``decor`` 时，只允许吸附
  ``|平台表面 − wy| ≤ y_gate_px`` 的主平台，严禁跨层吸到头顶平台；门禁内找不到就返回
  不可达（空路线）——宁可不动也不掉台。
- **挂绳中段双出口**：``rope_id`` 非空时同时把「上爬到顶锚点」和「下爬到低锚点」作为
  起始候选，取总代价更小者；首步用一条 ``CLIMB`` / ``CLIMB_DOWN`` 表示从绳上爬到锚点。
- **失败边临时惩罚表**：同一条边连续失败达到阈值后加权绕行，成功清零，换图清空。
- **次级排序键**：代价相同时优先少爬绳（``CLIMB/CLIMB_DOWN/ROPE_GRAB`` 计数），再比跳数。
- **惯性边偏置**：``is_static=False``（需助跑）的边额外加 ``inertia_bias_px``，
  让「站立可达」的静态边优先生效，与 T3.4 的静态/惯性边分流一致。

所有阈值来自 ``config/physics_profile.json`` 的 ``path_planner`` 段，代码零硬编码，
缺字段直接报错。
"""

from __future__ import annotations

import heapq
import json
import math
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import RoutePlan, RouteStep, WorldState
from planner.map_compiler import (
    ACTION_CLIMB,
    ACTION_CLIMB_DOWN,
    ACTION_ROPE_CHAIN,
    ACTION_ROPE_GRAB,
    ACTION_TELEPORT,
    ACTION_WALK,
    DEFAULT_COMPILED_ROOT,
    CompiledEdge,
    CompiledMap,
    CompiledPlatform,
    CompiledRope,
    load_compiled,
)

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"

# 爬绳类动作：用于 A* 次级排序键（少爬绳偏好）。
CLIMB_ACTIONS = frozenset({ACTION_CLIMB, ACTION_CLIMB_DOWN, ACTION_ROPE_GRAB, ACTION_ROPE_CHAIN})

_REQUIRED_KEYS = (
    "y_gate_px",
    "edge_fail_penalty_px",
    "edge_fail_threshold",
    "edge_fail_max_stack",
    "goal_x_tolerance_px",
    "walk_min_px",
    "inertia_bias_px",
    "tie_break_epsilon_px",
    "max_expansions",
)


def load_planner_params(path: Path | str | None = None) -> dict:
    """读取 ``path_planner`` 段全部阈值；缺字段直接报错，不兜底。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("path_planner")
    if not isinstance(section, dict):
        raise ValueError("physics_profile 缺少 path_planner 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"path_planner 缺少字段: {missing}")
    params = {key: float(section[key]) for key in _REQUIRED_KEYS}
    if params["y_gate_px"] <= 0:
        raise ValueError(f"path_planner.y_gate_px 必须为正: {params['y_gate_px']}")
    if params["goal_x_tolerance_px"] < 0:
        raise ValueError("path_planner.goal_x_tolerance_px 不得为负")
    if int(params["edge_fail_threshold"]) < 1 or int(params["max_expansions"]) < 1:
        raise ValueError("edge_fail_threshold / max_expansions 必须 ≥ 1")
    return params


# 失败边惩罚表的键：同一条边的身份（动作 + 两端平台 + 绳梯）。
EdgeKey = tuple[str, int | None, int | None, int | None]


def edge_key(step: RouteStep | CompiledEdge) -> EdgeKey:
    return (step.action, step.src_plat_id, step.dst_plat_id, step.rope_id)


def edge_key_tuple(key) -> EdgeKey:
    """把任意 4 元组（例如从 JSON 读回的列表）归一成 ``EdgeKey``。"""
    action, src, dst, rope = tuple(key)
    return (
        str(action),
        None if src is None else int(src),
        None if dst is None else int(dst),
        None if rope is None else int(rope),
    )


@dataclass(frozen=True)
class _Start:
    """A* 起始候选：平台 + 走到该平台的初始代价 + 需要前置的步骤。"""

    plat_id: int
    cost: float
    prelude: tuple[RouteStep, ...]


class PathPlanner:
    """在线 A*：``WorldState`` + 目标点 → ``RoutePlan``。"""

    def __init__(
        self,
        compiled: CompiledMap,
        params: dict | None = None,
        profile_path: Path | str | None = None,
    ) -> None:
        self._compiled = compiled
        self._params = dict(params) if params is not None else load_planner_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"path_planner 缺少字段: {missing}")
        self._y_gate = float(self._params["y_gate_px"])
        self._fail_penalty = float(self._params["edge_fail_penalty_px"])
        self._fail_threshold = int(self._params["edge_fail_threshold"])
        self._fail_max_stack = int(self._params["edge_fail_max_stack"])
        self._goal_tol = float(self._params["goal_x_tolerance_px"])
        self._walk_min = float(self._params["walk_min_px"])
        self._inertia_bias = float(self._params["inertia_bias_px"])
        self._tie_eps = float(self._params["tie_break_epsilon_px"])
        self._max_expansions = int(self._params["max_expansions"])
        # 向上瞬移回溯惩罚（Maple_xfeat 同口径）：目标净高度低于源平台时按单位高度比例加价。
        self._teleport_backtrack_penalty = max(
            0.0, float(self._params.get("teleport_backtrack_penalty_px", 0.0))
        )
        self._teleport_backtrack_unit = max(
            1e-9, float(self._params.get("teleport_backtrack_unit_px", 125.0))
        )

        self._main_ids: frozenset[int] = frozenset()
        self._adjacency: dict[int, tuple[CompiledEdge, ...]] = {}
        self._failures: dict[EdgeKey, int] = {}
        # 同一 EdgeKey 可能有多条起跳变体（如同一根绳左右两侧 ROPE_GRAB）；
        # 记录精确到 src_x 的失败次数，使单侧失败后能立即切换到另一侧起跳点。
        self._variant_failures: dict[tuple[EdgeKey, float], int] = {}
        # T6.1 手动禁用边：UI 落盘的黑名单由组合根在此注入，A* 直接跳过。
        self._disabled: set[EdgeKey] = set()
        # 运行期临时禁用的边（如同一 TELEPORT 边连续失败后的回退），与人工黑名单分开，
        # 到期由组合根清除，不污染用户配置。
        self._runtime_disabled: set[EdgeKey] = set()
        # 瞬移连续失败熔断：短时内禁用全部 TELEPORT 边，回退普通边。
        self._runtime_teleport_blocked = False
        # 运行时位移能力开关：默认全部关闭，由组合根按总开关/MP 每帧更新；
        # 关闭时可选位移边在 A*/可达集/连通分量中统一过滤，无缝回退基础走跳爬。
        self._teleport_available = False
        self._enabled_actions: frozenset[str] | None = None
        self._filter_key = None
        self._rebuild()
        self._last_stats: dict = {}

    # ---- 构造 / 换图 -----------------------------------------------------

    @classmethod
    def from_compiled_dir(
        cls,
        map_id: int,
        root: Path | str | None = None,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        cache: "TopologyCache | None" = None,
    ) -> "PathPlanner":
        """从 ``data/compiled/<map_id>.json`` 装载；产物缺失/过期会自动重建（T3.2）。

        这是唯一的 IO 入口，``plan()`` 本身仍然只读内存。
        """
        from planner.topology_cache import TopologyCache

        if cache is None:
            compiler_params = None
            if profile_path is not None:
                try:
                    from planner.map_compiler import load_compiler_params

                    compiler_params = load_compiler_params(profile_path)
                except Exception:
                    compiler_params = None
            cache = TopologyCache(compiled_root=root, params=compiler_params)
        planner = cls(cache.load(map_id), params, profile_path)
        planner._cache = cache  # type: ignore[attr-defined]
        return planner

    def reload(self) -> None:
        """按当前缓存重新装载（地图或参数变化后手动刷新）。"""
        cache = getattr(self, "_cache", None)
        if cache is None:
            return
        self.set_map(cache.load(self._compiled.map_id))

    @property
    def compiled(self) -> CompiledMap:
        return self._compiled

    @property
    def map_id(self) -> int:
        return self._compiled.map_id

    @property
    def goal_x_tolerance_px(self) -> float:
        """水平到点容差：供组合根在航点热区近端规划时预留余量。"""
        return float(self._goal_tol)

    def set_map(self, compiled: CompiledMap) -> None:
        """换图：重建邻接表并清空失败边惩罚（蓝图要求换图恢复）。"""
        self._compiled = compiled
        self._rebuild()
        self._failures.clear()
        self._variant_failures.clear()
        self._runtime_disabled.clear()
        self._runtime_teleport_blocked = False

    def _rebuild(self) -> None:
        self._main_ids = frozenset(item.plat_id for item in self._compiled.main_platforms())
        adjacency: dict[int, list[CompiledEdge]] = {}
        for edge in self._compiled.edges:
            adjacency.setdefault(edge.src_plat_id, []).append(edge)
        self._adjacency = {
            key: tuple(sorted(items, key=lambda e: (e.action, e.dst_plat_id, e.rope_id or -1)))
            for key, items in adjacency.items()
        }
        self._component = self._build_components()
        self._scc = self._build_scc()
        self._filter_key = self._current_filter_key()

    def _current_filter_key(self):
        enabled = None if self._enabled_actions is None else tuple(sorted(self._enabled_actions))
        return (
            enabled,
            bool(self._teleport_available),
            tuple(sorted(self._disabled)),
            tuple(sorted(self._runtime_disabled)),
            bool(self._runtime_teleport_blocked),
        )

    def _edge_allowed(self, edge: CompiledEdge) -> bool:
        if self._disabled and edge_key(edge) in self._disabled:
            return False
        if self._runtime_disabled and edge_key(edge) in self._runtime_disabled:
            return False
        if edge.action == ACTION_TELEPORT:
            if self._runtime_teleport_blocked:
                return False
            if self._enabled_actions is not None:
                return ACTION_TELEPORT in self._enabled_actions
            return self._teleport_available
        return True

    def _refresh_graph_filters(self) -> None:
        key = self._current_filter_key()
        if key == self._filter_key:
            return
        self._filter_key = key
        self._component = self._build_components()
        self._scc = self._build_scc()

    def _build_components(self) -> dict[int, int]:
        """忽略方向的连通分量：跨分量直接判不可达，省掉一次 A* 全图搜索。"""
        parent: dict[int, int] = {plat_id: plat_id for plat_id in self._main_ids}

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for edge in self._compiled.edges:
            if not self._edge_allowed(edge):
                continue
            if edge.src_plat_id not in parent or edge.dst_plat_id not in parent:
                continue
            root_a, root_b = find(edge.src_plat_id), find(edge.dst_plat_id)
            if root_a != root_b:
                parent[root_b] = root_a
        return {plat_id: find(plat_id) for plat_id in parent}

    def component_of(self, plat_id: int | None) -> int | None:
        if plat_id is None:
            return None
        return self._component.get(int(plat_id))

    def components(self) -> dict[int, tuple[int, ...]]:
        """分量 → 平台列表，供 T3.5 判断航点是否与主区域连通。"""
        groups: dict[int, list[int]] = {}
        for plat_id, root in self._component.items():
            groups.setdefault(root, []).append(plat_id)
        return {root: tuple(sorted(items)) for root, items in groups.items()}

    def _build_scc(self) -> dict[int, int]:
        """有向图强连通分量（Kosaraju 迭代实现）：识别单向落差/分层地图。"""
        adjacency: dict[int, set[int]] = {plat_id: set() for plat_id in self._main_ids}
        reverse: dict[int, set[int]] = {plat_id: set() for plat_id in self._main_ids}
        for edge in self._compiled.edges:
            if not self._edge_allowed(edge):
                continue
            if edge.src_plat_id in adjacency and edge.dst_plat_id in adjacency:
                adjacency[edge.src_plat_id].add(edge.dst_plat_id)
                reverse[edge.dst_plat_id].add(edge.src_plat_id)
        order: list[int] = []
        seen: set[int] = set()
        for start in sorted(self._main_ids):
            if start in seen:
                continue
            stack = [(start, iter(sorted(adjacency[start])))]
            seen.add(start)
            while stack:
                node, iterator = stack[-1]
                nxt = next(iterator, None)
                if nxt is None:
                    order.append(node)
                    stack.pop()
                elif nxt not in seen:
                    seen.add(nxt)
                    stack.append((nxt, iter(sorted(adjacency[nxt]))))
        component: dict[int, int] = {}
        cid = 0
        for start in reversed(order):
            if start in component:
                continue
            stack = [start]
            component[start] = cid
            while stack:
                node = stack.pop()
                for nxt in reverse[node]:
                    if nxt not in component:
                        component[nxt] = cid
                        stack.append(nxt)
            cid += 1
        return component

    def scc_of(self, plat_id: int | None) -> int | None:
        if plat_id is None:
            return None
        return self._scc.get(int(plat_id))

    def scc_count(self) -> int:
        return len(set(self._scc.values()))

    def reachable_platforms(self, plat_id: int | None) -> frozenset[int]:
        """从 ``plat_id`` 沿有向边（跳过人工禁用边）可达的主平台集合（含自身）。"""
        if plat_id is None:
            return frozenset()
        start = int(plat_id)
        if start not in self._main_ids:
            return frozenset()
        seen = {start}
        stack = [start]
        while stack:
            node = stack.pop()
            for edge in self._adjacency.get(node, ()):
                dst = edge.dst_plat_id
                if dst not in self._main_ids or dst in seen:
                    continue
                if not self._edge_allowed(edge):
                    continue
                seen.add(dst)
                stack.append(dst)
        return frozenset(seen)

    # ---- 失败边临时惩罚表 ------------------------------------------------

    @staticmethod
    def _variant_key(step: RouteStep | CompiledEdge) -> tuple[EdgeKey, float]:
        return (edge_key(step), round(float(getattr(step, "src_x", 0.0) or 0.0), 1))

    def note_failure(self, step: RouteStep | CompiledEdge) -> int:
        """记录一次失败，返回该边累计失败次数。"""
        key = edge_key(step)
        count = self._failures.get(key, 0) + 1
        self._failures[key] = count
        vkey = self._variant_key(step)
        self._variant_failures[vkey] = self._variant_failures.get(vkey, 0) + 1
        return count

    def note_success(self, step: RouteStep | CompiledEdge) -> None:
        """该边成功通过：清零惩罚。"""
        self._failures.pop(edge_key(step), None)
        self._variant_failures.pop(self._variant_key(step), None)

    def reset_penalties(self) -> None:
        self._failures.clear()
        self._variant_failures.clear()

    def penalties(self) -> dict[EdgeKey, int]:
        return dict(self._failures)

    # ---- 手动禁用边（T6.1） ---------------------------------------------

    def set_disabled_edges(self, keys) -> int:
        """整体替换禁用边集合；返回实际纳入的条数。非法键交给 ``edge_key`` 归一。"""
        cleaned: set[EdgeKey] = set()
        for key in keys or ():
            try:
                cleaned.add(edge_key_tuple(key))
            except (TypeError, ValueError):
                continue
        self._disabled = cleaned
        self._refresh_graph_filters()
        return len(cleaned)

    def disable_edge(self, key) -> None:
        self._disabled.add(edge_key_tuple(key))
        self._refresh_graph_filters()

    def enable_edge(self, key) -> None:
        self._disabled.discard(edge_key_tuple(key))
        self._refresh_graph_filters()

    def clear_disabled_edges(self) -> None:
        self._disabled.clear()
        self._refresh_graph_filters()

    def set_runtime_disabled_edges(self, keys) -> int:
        """整体替换运行期临时禁用边集合（与人工黑名单独立）；返回实际纳入条数。"""
        cleaned: set[EdgeKey] = set()
        for key in keys or ():
            try:
                cleaned.add(edge_key_tuple(key))
            except (TypeError, ValueError):
                continue
        if cleaned == self._runtime_disabled:
            return len(cleaned)
        self._runtime_disabled = cleaned
        self._refresh_graph_filters()
        return len(cleaned)

    def clear_runtime_disabled_edges(self) -> None:
        if not self._runtime_disabled:
            return
        self._runtime_disabled.clear()
        self._refresh_graph_filters()

    def set_runtime_teleport_blocked(self, blocked: bool) -> None:
        """运行期短暂禁用全部 TELEPORT 边（连续失败熔断），到期由组合根解除。"""
        value = bool(blocked)
        if value == self._runtime_teleport_blocked:
            return
        self._runtime_teleport_blocked = value
        self._refresh_graph_filters()

    def set_teleport_available(self, available: bool) -> None:
        """运行时瞬移可用开关（总开关关闭 / 蓝量不足时为 False）。"""
        self._teleport_available = bool(available)
        self._refresh_graph_filters()

    def set_enabled_actions(self, actions) -> None:
        """通用可选动作集合（None=按各能力自身开关）；同步可达性/SCC/连通分量缓存。"""
        if actions is None:
            self._enabled_actions = None
        else:
            self._enabled_actions = frozenset(str(item) for item in actions)
        self._refresh_graph_filters()

    def set_mobility_available(self, kind: str, available: bool) -> None:
        """按机动能力类型更新可用性；未实现的位移类型按不可用处理。"""
        if str(kind or "").strip().lower() == "teleport":
            self._teleport_available = bool(available)
        else:
            self._teleport_available = False
        self._refresh_graph_filters()

    @property
    def teleport_available(self) -> bool:
        return self._teleport_available

    def disabled_edges(self) -> frozenset[EdgeKey]:
        return frozenset(self._disabled)

    def _penalty(self, edge: CompiledEdge) -> float:
        key = edge_key(edge)
        count = self._variant_failures.get(
            (key, round(float(edge.src_x), 1)), 0
        )
        if count <= 0 and not any(vkey[0] == key for vkey in self._variant_failures):
            # 兼容外部直接写入/旧逻辑只记录 key 级失败的情况。
            count = self._failures.get(key, 0)
        if count <= 0:
            return 0.0
        if edge.action in (
            ACTION_TELEPORT,
            "CLIMB",
            "CLIMB_DOWN",
            "DOWN_JUMP",
            ACTION_ROPE_GRAB,
        ):
            # 瞬移失败、爬绳/下跳连续卡死、抓绳反复起跳未挂上：首次失败即加权，
            # 及时让 A* 换边，避免同一位置反复重规划同一条失败边原地空转。
            stack = min(count, self._fail_max_stack)
            return self._fail_penalty * stack
        if count < self._fail_threshold:
            return 0.0
        stack = min(count - self._fail_threshold + 1, self._fail_max_stack)
        return self._fail_penalty * stack

    # ---- 对外主入口 -----------------------------------------------------

    def plan(
        self,
        state: WorldState,
        target: tuple[float, float],
        target_plat_id: int | None = None,
    ) -> RoutePlan:
        """从 ``state`` 走到目标点；不可达返回 ``RoutePlan(steps=[])``。"""
        tx, ty = float(target[0]), float(target[1])
        start = self._starts(state)
        self._last_stats = {"starts": [item.plat_id for item in start], "target": (tx, ty)}
        if not start:
            self._last_stats["reason"] = "no_start"
            return RoutePlan(steps=[])

        goals = self._goals(tx, ty, target_plat_id)
        if not goals:
            self._last_stats["reason"] = "no_goal"
            return RoutePlan(steps=[])

        # 连通分量快速判定：跨分量不可能有路径，直接判不可达，不进 A*。
        start_components = {self._component.get(item.plat_id) for item in start}
        goal_components = {self._component.get(plat_id) for plat_id in goals}
        if start_components.isdisjoint(goal_components):
            self._last_stats["reason"] = "different_component"
            self._last_stats["components"] = (
                sorted(c for c in start_components if c is not None),
                sorted(c for c in goal_components if c is not None),
            )
            return RoutePlan(steps=[])

        # 起终点同平台：一条 WALK 直接到点，不进搜索。
        # 约定：空 steps 只代表「不可达」，已经站在目标点上也要给一条 WALK，
        # 否则 T3.5 Patrol 会把「已到达」误判成「不可达」而切换航点。
        for item in start:
            if item.plat_id in goals and not item.prelude:
                distance = abs(tx - state.wx)
                self._last_stats["reason"] = "at_target" if distance < self._walk_min else "same_platform"
                self._last_stats["steps"] = 1
                return RoutePlan(steps=[self._walk_step(item.plat_id, state.wx, tx, ty)])

        found = self._astar(start, goals, state.wx)
        if found is None:
            self._last_stats["reason"] = "unreachable"
            return RoutePlan(steps=[])

        prelude, edges, land_x = found
        steps: list[RouteStep] = list(prelude)
        steps.extend(edge.to_route_step() for edge in edges)
        tail = self._tail_step(edges, land_x, tx, prelude=prelude)
        if tail is not None:
            steps.append(tail)
        self._last_stats["reason"] = "ok"
        self._last_stats["steps"] = len(steps)
        return RoutePlan(steps=steps)

    def plan_to_plat(self, state: WorldState, plat_id: int, x: float | None = None) -> RoutePlan:
        """走到指定平台的 x（默认平台中点），供 T3.5 航点使用。"""
        platform = self._compiled.platform(plat_id)
        if platform is None:
            return RoutePlan(steps=[])
        target_x = (platform.x_min + platform.x_max) / 2.0 if x is None else float(x)
        return self.plan(state, (target_x, platform.surface_y_at(target_x)), plat_id)

    def stats(self) -> dict:
        return dict(self._last_stats)

    # ---- 起点与终点 -----------------------------------------------------

    def _starts(self, state: WorldState) -> tuple[_Start, ...]:
        if state.rope_id is not None:
            rope_starts = self._rope_starts(state)
            if rope_starts:
                return rope_starts
            # 绳梯数据缺失时退回按位置投影，不直接判不可达。
        projected = self.project(state.wx, state.wy, state.plat_id)
        if projected is None:
            return ()
        plat_id, cost = projected
        return (_Start(plat_id, cost, ()),)

    def _rope_starts(self, state: WorldState) -> tuple[_Start, ...]:
        """挂绳中段：同时给出上行与下行两个出口，代价 = 沿绳爬行距离。"""
        rope = self._compiled.rope(state.rope_id)
        if rope is None:
            return ()
        starts: list[_Start] = []
        seen: set[int] = set()
        for anchor_y in (rope.y_top, rope.y_bottom):
            platform = self._anchor_platform(rope, anchor_y)
            if platform is None or platform.plat_id in seen:
                continue
            seen.add(platform.plat_id)
            target_y = platform.surface_y_at(rope.x)
            climb = abs(target_y - state.wy)
            up = target_y < state.wy
            step = RouteStep(
                action=ACTION_CLIMB if up else ACTION_CLIMB_DOWN,
                src_plat_id=None,
                dst_plat_id=platform.plat_id,
                src_x=rope.x,
                src_y=float(state.wy),
                dst_x=rope.x,
                dst_y=target_y,
                takeoff_range=(rope.x, rope.x),
                land_x_range=(rope.x, rope.x),
                launch_span=0.0,
                rope_id=rope.rope_id,
                is_static=True,
                cost=climb,
            )
            starts.append(_Start(platform.plat_id, climb, (step,)))
        return tuple(starts)

    def _anchor_platform(self, rope: CompiledRope, y: float) -> CompiledPlatform | None:
        best: CompiledPlatform | None = None
        best_delta = math.inf
        for platform in self._compiled.main_platforms():
            if not (platform.x_min - self._y_gate <= rope.x <= platform.x_max + self._y_gate):
                continue
            delta = abs(platform.surface_y_at(rope.x) - y)
            if delta <= self._y_gate and delta < best_delta:
                best, best_delta = platform, delta
        return best

    def _goals(self, tx: float, ty: float, target_plat_id: int | None) -> frozenset[int]:
        if target_plat_id is not None:
            platform = self._compiled.platform(target_plat_id)
            if platform is None or not platform.is_main:
                return frozenset()
            return frozenset({platform.plat_id})
        matched = set()
        for platform in self._compiled.main_platforms():
            if not (platform.x_min - self._goal_tol <= tx <= platform.x_max + self._goal_tol):
                continue
            if abs(platform.surface_y_at(tx) - ty) <= self._y_gate:
                matched.add(platform.plat_id)
        return frozenset(matched)

    def project(self, wx: float, wy: float, plat_id: int | None) -> tuple[int, float] | None:
        """投影到主平台，返回 ``(plat_id, 水平距离)``；不可达返回 None。

        硬门禁：``plat_id`` 为空或指向 ``decor`` 时，只吸 ``|表面 Y − wy| ≤ y_gate_px``
        的主平台。否则角色站在矮装饰物或空中时会被吸到头顶平台，直接掉台。
        """
        platform = self._compiled.platform(plat_id)
        if platform is not None and platform.is_main:
            return platform.plat_id, _outside_distance(platform, wx)

        best: tuple[int, float] | None = None
        best_key: tuple[float, float] | None = None
        for candidate in self._compiled.main_platforms():
            if not (candidate.x_min - self._y_gate <= wx <= candidate.x_max + self._y_gate):
                continue
            delta_y = abs(candidate.surface_y_at(wx) - wy)
            if delta_y > self._y_gate:
                continue
            key = (delta_y, _outside_distance(candidate, wx))
            if best_key is None or key < best_key:
                best_key = key
                best = (candidate.plat_id, key[1])
        return best

    # ---- A* -------------------------------------------------------------

    def _heuristic(self, plat_id: int, goal_points: Sequence[tuple[float, float]]) -> float:
        """多目标取最近：允许高估？不允许——取 min 保证可采纳（admissible）。"""
        platform = self._compiled.platform(plat_id)
        if platform is None:
            return 0.0
        best = math.inf
        for tx, ty in goal_points:
            x = min(max(tx, platform.x_min), platform.x_max)
            distance = math.hypot(x - tx, platform.surface_y_at(x) - ty)
            if distance < best:
                best = distance
        return 0.0 if math.isinf(best) else best

    def _astar(
        self,
        starts: Sequence[_Start],
        goals: frozenset[int],
        start_x: float | None = None,
    ) -> tuple[tuple[RouteStep, ...], tuple[CompiledEdge, ...], float] | None:
        """返回 ``(前置步骤, 边序列, 最后落点 x)``；不可达返回 None。

        ``start_x`` 用于给「从起始平台迈出的第一条边」加上走到起跳点的距离——
        否则同一平台上两条通往同一目标的边，A* 只按边代价挑，会选到远端起跳点，
        实测因此多走 280px 并撞进草垛。
        """
        goal_points: list[tuple[float, float]] = []
        for plat_id in sorted(goals):
            platform = self._compiled.platform(plat_id)
            if platform is not None:
                x = (platform.x_min + platform.x_max) / 2.0
                goal_points.append((x, platform.surface_y_at(x)))

        heap: list[tuple[float, int, int, float, int]] = []
        best: dict[int, float] = {}
        parents: dict[int, tuple[int, CompiledEdge] | None] = {}
        land_x: dict[int, float] = {}
        # 记录每个节点继承自哪个起始候选：挂绳中段起步时前置的 CLIMB 步骤
        # 必须跟着整条路径走，不能在「经边到达目标」时被丢掉。
        origin: dict[int, _Start] = {}
        # 次级排序键（少爬绳）：只有把爬绳数存进 best 才能在「代价几乎相同」时真正生效，
        # 否则浮点 f 永不相等，堆里的 rope_count 位等于摆设。
        best_rope: dict[int, int] = {}

        for item in starts:
            if item.plat_id not in self._main_ids:
                continue
            if item.cost >= best.get(item.plat_id, math.inf) - 1e-9:
                continue
            best[item.plat_id] = item.cost
            parents[item.plat_id] = None
            land_x[item.plat_id] = float("nan")
            origin[item.plat_id] = item
            best_rope[item.plat_id] = sum(1 for step in item.prelude if step.action in CLIMB_ACTIONS)
            heapq.heappush(
                heap,
                (item.cost + self._heuristic(item.plat_id, goal_points), 0, 0, item.cost, item.plat_id),
            )

        expansions = 0
        while heap:
            _, rope_count, hops, cost, plat_id = heapq.heappop(heap)
            if cost > best.get(plat_id, math.inf) + 1e-9:
                continue  # 过期条目
            expansions += 1
            if expansions > self._max_expansions:
                break
            if plat_id in goals:
                prelude = origin.get(plat_id, _Start(plat_id, 0.0, ())).prelude
                return prelude, tuple(self._reconstruct(plat_id, parents)), land_x.get(
                    plat_id, float("nan")
                )

            for edge in self._adjacency.get(plat_id, ()):
                if edge.dst_plat_id == plat_id:
                    continue
                if not self._edge_allowed(edge):
                    # 人工禁用或运行期不可用的可选位移边：统一跳过，自动回退基础路线。
                    continue
                extra = self._penalty(edge)
                if edge.action == ACTION_TELEPORT and edge.dst_y > edge.src_y + 1e-9:
                    # 向上瞬移落到净高度更低的平台属于回溯：按每单位高度比例追加惩罚。
                    backtrack = float(edge.dst_y) - float(edge.src_y)
                    extra += self._teleport_backtrack_penalty * (
                        1.0 + backtrack / self._teleport_backtrack_unit
                    )
                if not edge.is_static:
                    extra += self._inertia_bias
                if start_x is not None and parents.get(plat_id) is None:
                    extra += _approach_cost(edge, start_x)
                candidate = cost + edge.cost + extra
                next_rope = rope_count + (1 if edge.action in CLIMB_ACTIONS else 0)
                prev = best.get(edge.dst_plat_id, math.inf)
                prev_rope = best_rope.get(edge.dst_plat_id, 1 << 30)
                cheaper = candidate < prev - self._tie_eps
                # 次级排序键：代价几乎相同（差 ≤ epsilon）时优先少爬绳。
                # 代价可能因此比最优值多出不超过 epsilon，属可接受的偏好代价。
                similar_but_fewer_ropes = (
                    candidate <= prev + self._tie_eps and next_rope < prev_rope
                )
                if not (cheaper or similar_but_fewer_ropes):
                    continue
                best[edge.dst_plat_id] = candidate
                best_rope[edge.dst_plat_id] = next_rope
                parents[edge.dst_plat_id] = (plat_id, edge)
                land_x[edge.dst_plat_id] = edge.dst_x
                origin[edge.dst_plat_id] = origin.get(plat_id, _Start(plat_id, 0.0, ()))
                heapq.heappush(
                    heap,
                    (
                        candidate + self._heuristic(edge.dst_plat_id, goal_points),
                        next_rope,
                        hops + 1,
                        candidate,
                        edge.dst_plat_id,
                    ),
                )
        return None

    @staticmethod
    def _reconstruct(
        plat_id: int,
        parents: dict[int, tuple[int, CompiledEdge] | None],
    ) -> list[CompiledEdge]:
        chain: list[CompiledEdge] = []
        current = plat_id
        guard = 0
        while True:
            parent = parents.get(current)
            if parent is None:
                break
            prev, edge = parent
            chain.append(edge)
            current = prev
            guard += 1
            if guard > 10000:  # 防御性上限，正常不会触发
                break
        chain.reverse()
        return chain

    # ---- 输出组装 -------------------------------------------------------

    def _walk_step(self, plat_id: int, from_x: float, tx: float, ty: float) -> RouteStep:
        platform = self._compiled.platform(plat_id)
        src_y = platform.surface_y_at(from_x) if platform is not None else ty
        return RouteStep(
            action=ACTION_WALK,
            src_plat_id=plat_id,
            dst_plat_id=plat_id,
            src_x=float(from_x),
            src_y=float(src_y),
            dst_x=float(tx),
            dst_y=float(ty),
            takeoff_range=None,
            land_x_range=None,
            launch_span=abs(float(tx) - float(from_x)),
            rope_id=None,
            is_static=True,
            cost=abs(float(tx) - float(from_x)),
        )

    def _tail_step(
        self,
        edges: Sequence[CompiledEdge],
        land_x: float,
        tx: float,
        prelude: Sequence[RouteStep] = (),
    ) -> RouteStep | None:
        """落地后在同一平台走到目标点；距离小于 ``walk_min_px`` 不追加。

        挂绳起步且目标就在锚定平台时 A* 返回 ``edges=()``，只有前置的 CLIMB
        步骤；此时也必须按 prelude 的落点补 WALK 尾步，否则爬完绳就结束，
        下一步又从头规划同一条 CLIMB，角色挂在绳顶原地不动直到软停手。
        """
        if edges:
            last_plat_id = edges[-1].dst_plat_id
            x_from = edges[-1].dst_x if math.isnan(land_x) else land_x
        elif prelude:
            last = prelude[-1]
            last_plat_id = last.dst_plat_id
            x_from = last.dst_x
        else:
            return None
        platform = self._compiled.platform(last_plat_id)
        if platform is None:
            return None
        if abs(tx - x_from) < self._walk_min:
            return None
        if not (platform.x_min - self._goal_tol <= tx <= platform.x_max + self._goal_tol):
            return None
        return self._walk_step(platform.plat_id, x_from, tx, platform.surface_y_at(tx))


def _outside_distance(platform: CompiledPlatform, x: float) -> float:
    if x < platform.x_min:
        return platform.x_min - x
    if x > platform.x_max:
        return x - platform.x_max
    return 0.0


def _approach_cost(edge: CompiledEdge, start_x: float) -> float:
    """从 ``start_x`` 走到该边起跳点的水平距离（落在起跳窗内即为 0）。"""
    if edge.takeoff_range is None:
        return abs(start_x - edge.src_x)
    low, high = edge.takeoff_range
    if start_x < low:
        return low - start_x
    if start_x > high:
        return start_x - high
    return 0.0
