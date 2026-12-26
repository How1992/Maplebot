"""T3.1 离线地图编译器：foothold / 梯绳 → 主平台 + 六类有向边（纯 Python，无 IO）。

输入：``data/maps/<map_id>.json``（已导出的 foothold / ladders）。
输出：``data/compiled/<map_id>.json``（节点 + 边 + 参数快照），供 T3.3 PathPlanner 与 HUD 消费。

与第 2 层的 plat_id 对齐（关键，勿改）：
- 平台合并语义与 ID 排序（最低 Y → 最左 X）与 ``world/platform.py`` 的 ``PlatformMap``
  保持一致，编译产物的 ``plat_id`` 可直接对上运行时 ``WorldState.plat_id``；
  ``planner/self_test.py`` 会对真实地图逐条校验，防止两边漂移。
- 被剔除的装饰物**仍保留在 nodes 里**（``role="decor"``、不生成任何边），
  保证 ID 不发生重排，HUD 可灰显验收；T3.3 遇到 decor / 未知 plat_id 必须按「不在图内」处理。

参数来源（禁止在代码里硬编码阈值）：
- 物理量与全部边判据：``config/physics_profile.json``（``compiler`` 段）；
- 平台身份参数（合并缝隙 / 高度容差 / 绳梯容差）：``config/platform_profile.json``
  ——它们决定 plat_id 编号，必须与第 2 层同源，不能另起一套。

边模型（每条边都带 takeoff_range / land_x_range / launch_span，直接对应 ``RouteStep``）：
- ``WALK``  走下小台阶（0 < ΔY < drop_dy_min），无惩罚；
- ``JUMP``  起跳到另一平台（含上跳、平跳、**越边下跳**），固定惩罚 jump_penalty_px；
  普通跳跃不得从平台中间向下穿过自身台面（源平台参与轨迹遮挡），
  平台中部的下落只能走边缘 DROP 或明确的 ``↓ + 跳`` 下跳；
- ``DROP``  走出边缘自然下落（ΔY ≥ drop_dy_min），固定惩罚 drop_penalty_px；
- ``DOWN_JUMP``  站在非最底层平台上按 ``↓ + 跳`` 穿过台面，垂直落到**正下方最近**
  的可落脚平台（不穿两层），固定惩罚 drop_penalty_px + down_jump_penalty_px；
- ``CLIMB / CLIMB_DOWN``  绳梯两端都锚在主平台上时的上下爬；
- ``ROPE_GRAB``  从平台起跳或走出边缘、空中扫抓绳梯后再爬到锚点平台。
站立可达（``is_static=True``）优先；只有助跑才够得到时才生成惯性边。
被中层平台截断的下跳一律删边（只连最近落台）。

已知限制（验收时请在 HUD 上确认是否影响当前挂机图）：
- 绳顶不贴任何主平台的绳梯不生成上行边（没有「爬到绳顶再起跳」的复合动作，样本内 36/2592 根）；
- 落差超过 ``drop_dy_max_px`` 的下跳不建边，相关平台会显示为孤立（如 920011000 的 P34），
  需要时调大 ``physics_profile.json`` 的 ``compiler.drop_dy_max_px``；
- 下跳的截获检测按「全程按住方向键」的最大漂移轨迹判定，落点区间覆盖原地到最大漂移。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import RopeStage, RouteStep

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PHYSICS_PROFILE = _PROJECT_ROOT / "config" / "physics_profile.json"
DEFAULT_PLATFORM_PROFILE = _PROJECT_ROOT / "config" / "platform_profile.json"
DEFAULT_MAP_ROOT = _PROJECT_ROOT / "data" / "maps"
DEFAULT_COMPILED_ROOT = _PROJECT_ROOT / "data" / "compiled"

SCHEMA_VERSION = 3
# 编译算法版本：改动 build_platforms / classify_platforms / generate_edges 的任何语义都要 +1，
# 让旧产物在签名校验时自动失效重建（T3.2）。
COMPILER_VERSION = 18

# contracts.RouteStep.action 允许的取值。
ACTION_WALK = "WALK"
ACTION_JUMP = "JUMP"
ACTION_DROP = "DROP"
ACTION_DOWN_JUMP = "DOWN_JUMP"
ACTION_CLIMB = "CLIMB"
ACTION_CLIMB_DOWN = "CLIMB_DOWN"
ACTION_ROPE_GRAB = "ROPE_GRAB"
ACTION_ROPE_CHAIN = "ROPE_CHAIN"
ACTION_TELEPORT = "TELEPORT"

ROLE_MAIN = "main"
ROLE_DECOR = "decor"

# 物理量：physics_profile.json 顶层字段。
_PHYSICS_KEYS = (
    "gravity",
    "jump_vy0",
    "max_fall_speed",
    "walk_speed",
    "speed_pct",
    "push_accel",
    "obs_lag",
)
# 平台身份参数：platform_profile.json（与第 2 层同源）。
_PLATFORM_IDENTITY_KEYS = (
    "foothold_merge_gap_px",
    "foothold_merge_dy_px",
    "min_foothold_width_px",
    "rope_x_tolerance_px",
    "rope_y_tolerance_px",
    "rope_grab_reach_px",
)
# 编译判据：physics_profile.json 的 compiler 段。
_COMPILER_KEYS = (
    "min_main_width_px",
    "decor_ground_gap_min_px",
    "decor_ground_gap_max_px",
    "decor_min_overlap_px",
    "jump_rise_margin_px",
    "jump_land_margin_px",
    "jump_edge_redundancy_px",
    "jump_up_edge_redundancy_px",
    "jump_scan_step_px",
    "jump_penalty_px",
    "drop_dy_min_px",
    "drop_dy_max_px",
    "drop_trigger_px",
    "drop_land_margin_px",
    "drop_penalty_px",
    "down_jump_penalty_px",
    "inertia_runup_px",
    "takeoff_tolerance_px",
    "climb_penalty_px",
    "arc_sample_step_px",
    "arc_block_tolerance_px",
    "rope_chain_max_ropes",
)
# 可选 teleport 段中参与编译的字段（缺段=关闭，保持与旧行为一致）。
_TELEPORT_COMPILER_KEYS = (
    "enabled",
    "horizontal_dist_px",
    "vertical_enabled",
    "vertical_up_dist_px",
    "vertical_down_dist_px",
    "land_snap_px",
    "vertical_land_snap_px",
    "edge_penalty_px",
)

# 区间端点比较用的数值容差（不是物理阈值）。
_EPS = 1e-6


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompilerParams:
    """编译器全部参数；一律来自配置文件，不在代码里兜底默认值。"""

    gravity: float
    jump_vy0: float
    max_fall_speed: float
    walk_speed: float
    speed_pct: float
    push_accel: float
    # 空中水平加速度（实机静止起跳空中加速远小于地面 push_accel：
    # 实测 11→12 下落跳 0.67s 仅横移 ~67px，0.5*300*0.67²≈67px；旧模型用 1500
    # 高估到 88px，导致所有静态跳落点算偏 20px，落在平台沿被怪一碰就掉台）。
    air_accel: float
    obs_lag: float
    foothold_merge_gap_px: float
    foothold_merge_dy_px: float
    min_foothold_width_px: float
    rope_x_tolerance_px: float
    rope_y_tolerance_px: float
    rope_grab_reach_px: float
    min_main_width_px: float
    decor_ground_gap_min_px: float
    decor_ground_gap_max_px: float
    decor_min_overlap_px: float
    jump_rise_margin_px: float
    jump_land_margin_px: float
    jump_edge_redundancy_px: float
    jump_up_edge_redundancy_px: float
    jump_scan_step_px: float
    jump_penalty_px: float
    drop_dy_min_px: float
    drop_dy_max_px: float
    drop_trigger_px: float
    drop_land_margin_px: float
    drop_penalty_px: float
    down_jump_penalty_px: float
    inertia_runup_px: float
    takeoff_tolerance_px: float
    climb_penalty_px: float
    arc_sample_step_px: float
    arc_block_tolerance_px: float
    rope_chain_max_ropes: float
    # 可选法师瞬移（默认关闭）：开启后只叠加跨平台 TELEPORT 边，不删任何原有边。
    teleport_enabled: bool
    teleport_horizontal_dist_px: float
    teleport_vertical_enabled: bool
    teleport_vertical_up_dist_px: float
    teleport_vertical_down_dist_px: float
    teleport_land_snap_px: float
    teleport_vertical_land_snap_px: float
    teleport_edge_penalty_px: float

    @property
    def vx_max(self) -> float:
        return self.walk_speed * self.speed_pct / 100.0

    @property
    def lag_drift_px(self) -> float:
        """观测延迟期间角色真实位移：落点必须比这个值更靠台内。"""
        return self.vx_max * self.obs_lag

    @property
    def land_margin_px(self) -> float:
        """有效落点内缩：配置值不得小于视觉滞后漂移（obs_lag × vx_max）。"""
        return max(self.jump_land_margin_px, self.drop_land_margin_px, self.lag_drift_px)

    @property
    def apex_px(self) -> float:
        """起跳最高点（像素，向上为正）。"""
        return self.jump_vy0 * self.jump_vy0 / (2.0 * self.gravity)

    @property
    def max_rise_px(self) -> float:
        """允许上跳的最大高度：留出 jump_rise_margin_px 余量。"""
        return self.apex_px - self.jump_rise_margin_px

    def as_dict(self) -> dict:
        """全部编译参数（自动跟随 dataclass 字段，新增参数不会漏进签名）。"""
        return {item.name: getattr(self, item.name) for item in fields(self)}


def load_compiler_params(
    physics_path: Path | str | None = None,
    platform_path: Path | str | None = None,
) -> CompilerParams:
    """读取并校验编译参数；缺字段直接报错，不在代码里兜底默认值。"""
    physics = json.loads(Path(physics_path or DEFAULT_PHYSICS_PROFILE).read_text(encoding="utf-8"))
    platform = json.loads(Path(platform_path or DEFAULT_PLATFORM_PROFILE).read_text(encoding="utf-8"))
    compiler = physics.get("compiler")
    if not isinstance(compiler, dict):
        raise ValueError("physics_profile 缺少 compiler 段")
    missing = [key for key in _PHYSICS_KEYS if key not in physics]
    missing += [key for key in _PLATFORM_IDENTITY_KEYS if key not in platform]
    missing += [f"compiler.{key}" for key in _COMPILER_KEYS if key not in compiler]
    if missing:
        raise ValueError(f"编译参数缺少字段: {missing}")
    values = {key: float(physics[key]) for key in _PHYSICS_KEYS}
    values.update({key: float(platform[key]) for key in _PLATFORM_IDENTITY_KEYS})
    values.update({key: float(compiler[key]) for key in _COMPILER_KEYS})
    values["air_accel"] = float(compiler.get("air_accel", values["push_accel"]))
    # 可选 teleport 段：缺省或非对象（None）视为关闭；显式写了就必须字段齐全。
    teleport = physics.get("teleport")
    if teleport is None:
        teleport = {}
    elif not isinstance(teleport, dict):
        raise ValueError("physics_profile.teleport 必须是对象")
    if teleport:
        missing_tp = [key for key in _TELEPORT_COMPILER_KEYS if key not in teleport]
        if missing_tp:
            raise ValueError(f"teleport 缺少字段: {missing_tp}")
    values["teleport_enabled"] = bool(teleport.get("enabled", False))
    values["teleport_horizontal_dist_px"] = float(teleport.get("horizontal_dist_px", 0.0))
    values["teleport_vertical_enabled"] = bool(teleport.get("vertical_enabled", False))
    values["teleport_vertical_up_dist_px"] = float(teleport.get("vertical_up_dist_px", 0.0))
    values["teleport_vertical_down_dist_px"] = float(teleport.get("vertical_down_dist_px", 0.0))
    values["teleport_land_snap_px"] = float(teleport.get("land_snap_px", 0.0))
    values["teleport_vertical_land_snap_px"] = float(teleport.get("vertical_land_snap_px", 0.0))
    values["teleport_edge_penalty_px"] = float(teleport.get("edge_penalty_px", 0.0))
    params = CompilerParams(**values)
    if params.gravity <= 0 or params.vx_max <= 0 or params.push_accel <= 0 or params.max_fall_speed <= 0:
        raise ValueError(f"物理参数必须为正: gravity={params.gravity} vx_max={params.vx_max}")
    if params.jump_vy0 >= 0:
        raise ValueError(f"jump_vy0 必须为负（向上）: {params.jump_vy0}")
    if params.drop_dy_max_px < params.drop_dy_min_px:
        raise ValueError("drop_dy_max_px 不得小于 drop_dy_min_px")
    if params.obs_lag < 0 or params.down_jump_penalty_px < 0 or params.inertia_runup_px < 0:
        raise ValueError("obs_lag / down_jump_penalty_px / inertia_runup_px 不得为负")
    if params.takeoff_tolerance_px < 0:
        raise ValueError("takeoff_tolerance_px 不得为负")
    if params.jump_edge_redundancy_px < 0 or params.jump_up_edge_redundancy_px < 0:
        raise ValueError("jump_edge_redundancy_px / jump_up_edge_redundancy_px 不得为负")
    if params.rope_chain_max_ropes < 1:
        raise ValueError("rope_chain_max_ropes 必须 ≥ 1")
    if params.teleport_horizontal_dist_px < 0 or params.teleport_vertical_up_dist_px < 0:
        raise ValueError("teleport 水平/向上距离不得为负")
    if params.teleport_vertical_down_dist_px < 0 or params.teleport_edge_penalty_px < 0:
        raise ValueError("teleport 向下距离/边惩罚不得为负")
    if params.teleport_land_snap_px < 0 or params.teleport_vertical_land_snap_px < 0:
        raise ValueError("teleport 吸附容差不得为负")
    if params.teleport_enabled and params.teleport_horizontal_dist_px <= 0:
        raise ValueError("teleport 开启时 horizontal_dist_px 必须为正")
    if params.teleport_enabled and params.teleport_vertical_enabled and (
        params.teleport_vertical_up_dist_px <= 0 and params.teleport_vertical_down_dist_px <= 0
    ):
        raise ValueError("teleport 垂直开启时上下瞬移距离至少一个为正")
    return params


# ---------------------------------------------------------------------------
# 编译产物结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledPlatform:
    """一个节点：若干 foothold 合并后的可站立平台。

    ``role`` 为 ``decor`` 时表示被剔除的孤立矮装饰物：保留 ID、不生成任何边。
    """

    plat_id: int
    role: str
    decor_reason: str
    segments: tuple[tuple[float, float, float, float], ...]
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def is_main(self) -> bool:
        return self.role == ROLE_MAIN

    def surface_y_at(self, x: float) -> float:
        """平台表面在 x 处的 Y；斜坡按线段线性插值，越界取最近端点（不把斜坡平均成水平线）。"""
        if x <= self.x_min:
            return _endpoint_y(self.segments[0], left=True)
        if x >= self.x_max:
            return _endpoint_y(self.segments[-1], left=False)
        for x1, y1, x2, y2 in self.segments:
            low, high = (x1, x2) if x1 <= x2 else (x2, x1)
            if low - _EPS <= x <= high + _EPS:
                if abs(x2 - x1) < 1e-9:
                    return y1
                ratio = (x - x1) / (x2 - x1)
                return y1 + ratio * (y2 - y1)
        return self.y_max

    def to_dict(self) -> dict:
        return {
            "plat_id": self.plat_id,
            "role": self.role,
            "decor_reason": self.decor_reason,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "segments": [list(segment) for segment in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompiledPlatform":
        return cls(
            plat_id=int(data["plat_id"]),
            role=str(data["role"]),
            decor_reason=str(data.get("decor_reason", "")),
            segments=tuple(tuple(float(value) for value in segment) for segment in data["segments"]),
            x_min=float(data["x_min"]),
            x_max=float(data["x_max"]),
            y_min=float(data["y_min"]),
            y_max=float(data["y_max"]),
        )


@dataclass(frozen=True)
class CompiledRope:
    """一根绳 / 梯：垂直可攀爬段。``is_ladder`` 来自 WZ 的 ``l`` 字段（1=梯）。"""

    rope_id: int
    x: float
    y_top: float
    y_bottom: float
    is_ladder: bool

    def to_dict(self) -> dict:
        return {
            "rope_id": self.rope_id,
            "x": self.x,
            "y_top": self.y_top,
            "y_bottom": self.y_bottom,
            "is_ladder": self.is_ladder,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompiledRope":
        return cls(
            rope_id=int(data["rope_id"]),
            x=float(data["x"]),
            y_top=float(data["y_top"]),
            y_bottom=float(data["y_bottom"]),
            is_ladder=bool(data.get("is_ladder", False)),
        )


@dataclass(frozen=True)
class CompiledEdge:
    """一条有向边；字段与 ``contracts.RouteStep`` 一一对应。"""

    action: str
    src_plat_id: int
    dst_plat_id: int
    src_x: float
    src_y: float
    dst_x: float
    dst_y: float
    takeoff_range: tuple[float, float] | None
    land_x_range: tuple[float, float] | None
    launch_span: float | None
    rope_id: int | None
    is_static: bool
    cost: float
    chain: tuple[RopeStage, ...] = ()

    def to_route_step(self) -> RouteStep:
        return RouteStep(
            action=self.action,
            src_plat_id=self.src_plat_id,
            dst_plat_id=self.dst_plat_id,
            src_x=self.src_x,
            src_y=self.src_y,
            dst_x=self.dst_x,
            dst_y=self.dst_y,
            takeoff_range=self.takeoff_range,
            land_x_range=self.land_x_range,
            launch_span=self.launch_span,
            rope_id=self.rope_id,
            is_static=self.is_static,
            cost=self.cost,
            chain=self.chain,
        )

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "src_plat_id": self.src_plat_id,
            "dst_plat_id": self.dst_plat_id,
            "src_x": self.src_x,
            "src_y": self.src_y,
            "dst_x": self.dst_x,
            "dst_y": self.dst_y,
            "takeoff_range": None if self.takeoff_range is None else list(self.takeoff_range),
            "land_x_range": None if self.land_x_range is None else list(self.land_x_range),
            "launch_span": self.launch_span,
            "rope_id": self.rope_id,
            "is_static": self.is_static,
            "cost": self.cost,
            "chain": [stage.to_dict() for stage in self.chain],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompiledEdge":
        takeoff = data.get("takeoff_range")
        land = data.get("land_x_range")
        return cls(
            action=str(data["action"]),
            src_plat_id=int(data["src_plat_id"]),
            dst_plat_id=int(data["dst_plat_id"]),
            src_x=float(data["src_x"]),
            src_y=float(data["src_y"]),
            dst_x=float(data["dst_x"]),
            dst_y=float(data["dst_y"]),
            takeoff_range=None if takeoff is None else (float(takeoff[0]), float(takeoff[1])),
            land_x_range=None if land is None else (float(land[0]), float(land[1])),
            launch_span=None if data.get("launch_span") is None else float(data["launch_span"]),
            rope_id=None if data.get("rope_id") is None else int(data["rope_id"]),
            is_static=bool(data.get("is_static", True)),
            cost=float(data.get("cost", 0.0)),
            chain=tuple(RopeStage.from_dict(item) for item in (data.get("chain") or ())),
        )


@dataclass(frozen=True)
class CompiledMap:
    """一张地图的编译产物（只读）。

    ``signature`` 是产物有效性指纹：地图源文件 stat + 全部编译参数 + 编译器/格式版本。
    加载时签名不符即视为过期，必须重建（T3.2）。
    """

    map_id: int
    map_name: str
    platforms: tuple[CompiledPlatform, ...]
    ropes: tuple[CompiledRope, ...]
    edges: tuple[CompiledEdge, ...]
    params: dict
    schema_version: int = SCHEMA_VERSION
    signature: str = ""

    def platform(self, plat_id: int | None) -> CompiledPlatform | None:
        if plat_id is None:
            return None
        for item in self.platforms:
            if item.plat_id == plat_id:
                return item
        return None

    def rope(self, rope_id: int | None) -> CompiledRope | None:
        if rope_id is None:
            return None
        for item in self.ropes:
            if item.rope_id == rope_id:
                return item
        return None

    def main_platforms(self) -> tuple[CompiledPlatform, ...]:
        return tuple(item for item in self.platforms if item.is_main)

    def decor_platforms(self) -> tuple[CompiledPlatform, ...]:
        return tuple(item for item in self.platforms if not item.is_main)

    def edges_from(self, plat_id: int) -> tuple[CompiledEdge, ...]:
        return tuple(item for item in self.edges if item.src_plat_id == plat_id)

    def route_steps(self) -> list[RouteStep]:
        return [edge.to_route_step() for edge in self.edges]

    def unreachable_main(self, start_plat_id: int | None = None) -> tuple[int, ...]:
        """从起点（默认最宽主平台）出发、沿有向边走不到的 main 平台 ID。

        注意这是**有向**可达：竖井类地图从底层往上本来就可能走不通，
        验收连通性请优先看 ``components()`` 与 ``isolated_main()``。
        """
        mains = self.main_platforms()
        if not mains:
            return ()
        start = start_plat_id
        if start is None:
            start = max(mains, key=lambda item: item.width).plat_id
        adjacency: dict[int, list[int]] = {}
        for edge in self.edges:
            adjacency.setdefault(edge.src_plat_id, []).append(edge.dst_plat_id)
        seen = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for nxt in adjacency.get(current, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return tuple(item.plat_id for item in mains if item.plat_id not in seen)

    def components(self) -> tuple[tuple[int, ...], ...]:
        """忽略方向后的连通分量（按分量大小降序），用于判断地图是否被切成孤岛。"""
        mains = {item.plat_id for item in self.main_platforms()}
        adjacency: dict[int, set[int]] = {plat_id: set() for plat_id in mains}
        for edge in self.edges:
            if edge.src_plat_id in mains and edge.dst_plat_id in mains:
                adjacency[edge.src_plat_id].add(edge.dst_plat_id)
                adjacency[edge.dst_plat_id].add(edge.src_plat_id)
        seen: set[int] = set()
        groups: list[tuple[int, ...]] = []
        for plat_id in sorted(mains):
            if plat_id in seen:
                continue
            stack = [plat_id]
            seen.add(plat_id)
            group: list[int] = []
            while stack:
                current = stack.pop()
                group.append(current)
                for nxt in adjacency[current]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            groups.append(tuple(sorted(group)))
        groups.sort(key=len, reverse=True)
        return tuple(groups)

    def isolated_main(self) -> tuple[int, ...]:
        """一条边都没有的 main 平台（既出不去也进不来）。"""
        touched = {edge.src_plat_id for edge in self.edges} | {edge.dst_plat_id for edge in self.edges}
        return tuple(item.plat_id for item in self.main_platforms() if item.plat_id not in touched)

    def stats(self) -> dict:
        counts = Counter(edge.action for edge in self.edges)
        groups = self.components()
        return {
            "map_id": self.map_id,
            "platforms": len(self.platforms),
            "main": len(self.main_platforms()),
            "decor": len(self.decor_platforms()),
            "ropes": len(self.ropes),
            "edges": len(self.edges),
            "by_action": {action: counts.get(action, 0) for action in sorted(counts)},
            "components": len(groups),
            "largest_component": len(groups[0]) if groups else 0,
            "isolated": list(self.isolated_main()),
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "compiler_version": COMPILER_VERSION,
            "signature": self.signature,
            "map_id": self.map_id,
            "map_name": self.map_name,
            "params": dict(self.params),
            "platforms": [item.to_dict() for item in self.platforms],
            "ropes": [item.to_dict() for item in self.ropes],
            "edges": [item.to_dict() for item in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompiledMap":
        version = int(data.get("schema_version", 0))
        if version != SCHEMA_VERSION:
            raise ValueError(f"编译产物 schema 版本不符: {version} != {SCHEMA_VERSION}")
        return cls(
            map_id=int(data["map_id"]),
            map_name=str(data.get("map_name", "")),
            platforms=tuple(CompiledPlatform.from_dict(item) for item in data.get("platforms", ())),
            ropes=tuple(CompiledRope.from_dict(item) for item in data.get("ropes", ())),
            edges=tuple(CompiledEdge.from_dict(item) for item in data.get("edges", ())),
            params=dict(data.get("params") or {}),
            schema_version=version,
            signature=str(data.get("signature", "")),
        )


# ---------------------------------------------------------------------------
# 平台 / 绳梯构建（与 world/platform.py 的 PlatformMap 语义一致）
# ---------------------------------------------------------------------------


def _endpoint_y(segment: tuple[float, float, float, float], left: bool) -> float:
    x1, y1, x2, y2 = segment
    if x1 <= x2:
        return y1 if left else y2
    return y2 if left else y1


def _normalize(segment: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = segment
    return (x1, y1, x2, y2) if x1 <= x2 else (x2, y2, x1, y1)


def _connected(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    gap: float,
    dy_tol: float,
) -> bool:
    """两条 foothold 是否属于同一层（端点邻近或重叠且高度接近）。"""
    ax1, ay1, ax2, ay2 = _normalize(a)
    bx1, by1, bx2, by2 = _normalize(b)
    for ax, ay in ((ax1, ay1), (ax2, ay2)):
        for bx, by in ((bx1, by1), (bx2, by2)):
            if abs(ax - bx) <= gap and abs(ay - by) <= dy_tol:
                return True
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
    """并查集合并同层 foothold；顺序与 world/platform.py 一致（决定稳定 ID）。"""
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


def build_platforms(payload: dict, params: CompilerParams) -> list[CompiledPlatform]:
    """合并同层 foothold 并生成稳定 ID（先按最低 Y，再按最左 X）。"""
    segments: list[tuple[float, float, float, float]] = []
    for item in payload.get("footholds") or ():
        try:
            x1, y1 = float(item["x1"]), float(item["y1"])
            x2, y2 = float(item["x2"]), float(item["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        # 垂直侧墙不是可站立平台，直接跳过。
        if abs(x2 - x1) < max(0.0, params.min_foothold_width_px):
            continue
        segments.append((x1, y1, x2, y2))

    platforms: list[CompiledPlatform] = []
    for group in _merge_segments(segments, params.foothold_merge_gap_px, params.foothold_merge_dy_px):
        ordered = tuple(sorted((_normalize(seg) for seg in group), key=lambda seg: min(seg[0], seg[2])))
        xs = [value for seg in ordered for value in (seg[0], seg[2])]
        ys = [value for seg in ordered for value in (seg[1], seg[3])]
        platforms.append(
            CompiledPlatform(
                plat_id=-1,
                role=ROLE_MAIN,
                decor_reason="",
                segments=ordered,
                x_min=min(xs),
                x_max=max(xs),
                y_min=min(ys),
                y_max=max(ys),
            )
        )
    platforms.sort(key=lambda item: (round(item.y_min, 3), round(item.x_min, 3)))
    return [replace(item, plat_id=index) for index, item in enumerate(platforms)]


def build_ropes(payload: dict, params: CompilerParams) -> list[CompiledRope]:
    """构建绳 / 梯；ID 按 (x, y_top) 稳定排序，与 world/platform.py 一致。"""
    ropes: list[CompiledRope] = []
    for item in payload.get("ladders") or ():
        try:
            x = float(item["x"])
            y1, y2 = float(item["y1"]), float(item["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        ropes.append(
            CompiledRope(
                rope_id=-1,
                x=x,
                y_top=min(y1, y2),
                y_bottom=max(y1, y2),
                is_ladder=bool(item.get("l")),
            )
        )
    ropes.sort(key=lambda item: (round(item.x, 3), round(item.y_top, 3)))
    return [replace(item, rope_id=index) for index, item in enumerate(ropes)]


# ---------------------------------------------------------------------------
# 装饰物剔除
# ---------------------------------------------------------------------------


def _overlap_width(a: CompiledPlatform, b: CompiledPlatform) -> float:
    return min(a.x_max, b.x_max) - max(a.x_min, b.x_min)


def _touches_rope(platform: CompiledPlatform, ropes: Sequence[CompiledRope], params: CompilerParams) -> bool:
    for rope in ropes:
        if not (platform.x_min - params.rope_x_tolerance_px <= rope.x <= platform.x_max + params.rope_x_tolerance_px):
            continue
        if rope.y_top - params.rope_y_tolerance_px <= platform.y_max and platform.y_min <= rope.y_bottom + params.rope_y_tolerance_px:
            return True
    return False


def _has_upper_connection(
    platform: CompiledPlatform, others: Sequence[CompiledPlatform], params: CompilerParams
) -> bool:
    """正上方够得着的平台（可能是通往高处的垫脚石）存在时不剔除。"""
    for other in others:
        if other.plat_id == platform.plat_id or other.y_max >= platform.y_min:
            continue
        if _overlap_width(platform, other) < params.decor_min_overlap_px:
            continue
        if platform.y_min - other.y_max <= params.decor_ground_gap_max_px:
            return True
    return False


def _ground_below(
    platform: CompiledPlatform, others: Sequence[CompiledPlatform], params: CompilerParams
) -> CompiledPlatform | None:
    """正下方 decor_ground_gap_min~max 内的主地面（宽度达标）。"""
    best: CompiledPlatform | None = None
    best_gap = math.inf
    for other in others:
        if other.plat_id == platform.plat_id or other.width < params.min_main_width_px:
            continue
        if _overlap_width(platform, other) < params.decor_min_overlap_px:
            continue
        probe_x = min(max((platform.x_min + platform.x_max) / 2.0, other.x_min), other.x_max)
        gap = other.surface_y_at(probe_x) - platform.y_max
        if params.decor_ground_gap_min_px <= gap <= params.decor_ground_gap_max_px and gap < best_gap:
            best, best_gap = other, gap
    return best


def classify_platforms(
    platforms: Sequence[CompiledPlatform],
    ropes: Sequence[CompiledRope],
    params: CompilerParams,
) -> list[CompiledPlatform]:
    """标记孤立矮装饰物：宽度 < min_main_width、正下方贴着主地面、无绳梯且无上层连接。"""
    result: list[CompiledPlatform] = []
    for platform in platforms:
        if platform.width >= params.min_main_width_px:
            result.append(platform)
            continue
        ground = _ground_below(platform, platforms, params)
        if ground is None:
            result.append(platform)
            continue
        if _touches_rope(platform, ropes, params):
            result.append(platform)
            continue
        if _has_upper_connection(platform, platforms, params):
            result.append(platform)
            continue
        result.append(replace(platform, role=ROLE_DECOR, decor_reason="narrow_isolated_over_ground"))
    return result


# ---------------------------------------------------------------------------
# 运动学（解析解，全部来自配置）
# ---------------------------------------------------------------------------


def jump_air_time(dy: float, params: CompilerParams) -> float | None:
    """起跳后脚底落到 dy（向下为正）所需时间；够不到返回 None。

    下落速度达到 max_fall_speed 后按匀速处理。
    """
    vy0 = params.jump_vy0
    g = params.gravity
    vmax = params.max_fall_speed
    disc = vy0 * vy0 + 2.0 * g * dy
    if disc < 0.0:
        return None
    t_free = (-vy0 + math.sqrt(disc)) / g
    t_clamp = (vmax - vy0) / g
    if t_free <= t_clamp:
        return t_free
    y_clamp = vy0 * t_clamp + 0.5 * g * t_clamp * t_clamp
    return t_clamp + (dy - y_clamp) / vmax


def fall_time(dy: float, params: CompilerParams) -> float:
    """从静止自由下落 dy（>0）所需时间，终端速度封顶。"""
    if dy <= 0.0:
        return 0.0
    g = params.gravity
    vmax = params.max_fall_speed
    t_clamp = vmax / g
    y_clamp = 0.5 * g * t_clamp * t_clamp
    if dy <= y_clamp:
        return math.sqrt(2.0 * dy / g)
    return t_clamp + (dy - y_clamp) / vmax


def horizontal_reach(seconds: float, params: CompilerParams, from_rest: bool) -> float:
    """seconds 内可覆盖的水平距离；from_rest=True 表示从静止起步（空中加速）。"""
    vx = params.vx_max
    if not from_rest:
        return vx * seconds
    accel = params.air_accel if params.air_accel > 0 else params.push_accel
    t_acc = vx / accel
    if seconds <= t_acc:
        return 0.5 * accel * seconds * seconds
    return 0.5 * vx * t_acc + vx * (seconds - t_acc)


def horizontal_time(distance: float, params: CompilerParams, from_rest: bool) -> float:
    """覆盖给定水平距离所需时间（``horizontal_reach`` 的分段反解）。

    对应文档的「加速段 + 巡航段」：x(t)=½a t² (t≤t_acc)，
    x(t)=v_max·t − v_max²/(2a) (t>t_acc)。
    """
    dist = max(0.0, float(distance))
    if dist <= 0.0:
        return 0.0
    vx = params.vx_max
    if not from_rest:
        return dist / vx
    accel = params.air_accel if params.air_accel > 0 else params.push_accel
    t_acc = vx / accel
    dist_acc = 0.5 * accel * t_acc * t_acc
    if dist <= dist_acc:
        return math.sqrt(2.0 * dist / accel)
    return t_acc + (dist - dist_acc) / vx


def _vertical_offset(seconds: float, params: CompilerParams, jumping: bool) -> float:
    """seconds 时的竖直位移（向下为正）。"""
    g = params.gravity
    vmax = params.max_fall_speed
    vy0 = params.jump_vy0 if jumping else 0.0
    t_clamp = (vmax - vy0) / g
    if seconds <= t_clamp:
        return vy0 * seconds + 0.5 * g * seconds * seconds
    y_clamp = vy0 * t_clamp + 0.5 * g * t_clamp * t_clamp
    return y_clamp + vmax * (seconds - t_clamp)


def _trajectory(
    x0: float,
    y0: float,
    direction: int,
    seconds: float,
    params: CompilerParams,
    from_rest: bool,
    jumping: bool,
) -> list[tuple[float, float]]:
    """按 arc_sample_step_px 采样轨迹点（含起点与终点）。"""
    if seconds <= 0.0:
        return [(x0, y0)]
    step = max(params.arc_sample_step_px, _EPS)
    dt = step / params.vx_max
    count = max(2, int(math.ceil(seconds / dt)))
    points: list[tuple[float, float]] = []
    for index in range(count + 1):
        t = seconds * index / count
        points.append(
            (
                x0 + direction * horizontal_reach(t, params, from_rest),
                y0 + _vertical_offset(t, params, jumping),
            )
        )
    return points


def _first_crossing(
    points: Sequence[tuple[float, float]],
    candidates: Sequence[CompiledPlatform],
    tolerance: float,
) -> tuple[int, CompiledPlatform] | None:
    """轨迹自上而下穿过某平台表面的第一个交点（平台可从下方穿过，只算落到上面）。"""
    for index in range(1, len(points)):
        x0, y0 = points[index - 1]
        x1, y1 = points[index]
        for platform in candidates:
            # 双方向包络：向左跳跃/向左走下台时 x0 > x1，不能用朝向排序后的端点做排除。
            if max(x0, x1) < platform.x_min - tolerance or min(x0, x1) > platform.x_max + tolerance:
                continue
            if y0 < platform.surface_y_at(x0) - tolerance and y1 >= platform.surface_y_at(x1) - tolerance:
                return index, platform
    return None


# ---------------------------------------------------------------------------
# 边生成
# ---------------------------------------------------------------------------


def _sample_points(low: float, high: float, step: float) -> list[float]:
    if high <= low:
        return [low]
    count = max(1, int(math.ceil((high - low) / max(step, _EPS))))
    return [low + (high - low) * index / count for index in range(count + 1)]


def _longest_run(flags: Sequence[bool]) -> tuple[int, int] | None:
    """最长连续可行区间 [start, end]（含端点索引）。"""
    best: tuple[int, int] | None = None
    start: int | None = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        if not flag and start is not None:
            if best is None or index - 1 - start > best[1] - best[0]:
                best = (start, index - 1)
            start = None
    if start is not None and (best is None or len(flags) - 1 - start > best[1] - best[0]):
        best = (start, len(flags) - 1)
    return best


def _takeoff_window(platform: CompiledPlatform, margin: float) -> tuple[float, float] | None:
    low = platform.x_min + margin
    high = platform.x_max - margin
    return (low, high) if low <= high else None


def _land_window(platform: CompiledPlatform, margin: float) -> tuple[float, float] | None:
    low = platform.x_min + margin
    high = platform.x_max - margin
    return (low, high) if low <= high else None


def _land_margin(platform: CompiledPlatform, params: CompilerParams) -> float:
    """落点安全内缩：优先用 ``land_margin_px``（已含 obs_lag 漂移），
    但窄台最多只吃掉台宽的 1/4，否则整张图会因为小台无法内缩而断连。"""
    return min(params.land_margin_px, max(platform.width * 0.25, params.arc_block_tolerance_px))


def _jump_land_window(
    platform: CompiledPlatform, direction: int, params: CompilerParams
) -> tuple[float, float] | None:
    """跳跃落点窗口：进入侧（近边）只留普通落点余量，远边保留完整 ``_land_margin``。

    角色腾空后继续朝行进方向移动，``obs_lag`` 漂移只会把人带向远边；
    近边若也按整段漂移内缩，相邻小台的向上跳会被整段吃掉（实机蚂蚁洞Ⅰ P8→P7）。
    """
    margin = _land_margin(platform, params)
    near = min(params.jump_land_margin_px, margin)
    if direction > 0:
        low = platform.x_min + near
        high = platform.x_max - margin
    else:
        low = platform.x_min + margin
        high = platform.x_max - near
    return (low, high) if low <= high else None


def _blockers(
    mains: Sequence[CompiledPlatform],
    exclude: Iterable[int],
    x_low: float,
    x_high: float,
    y_low: float,
    y_high: float,
) -> list[CompiledPlatform]:
    excluded = set(exclude)
    return [
        item
        for item in mains
        if item.plat_id not in excluded
        and item.x_max >= x_low
        and item.x_min <= x_high
        and item.y_max >= y_low
        and item.y_min <= y_high
    ]


def _landing_span(
    x_takeoff: float,
    y_takeoff: float,
    dst: CompiledPlatform,
    direction: int,
    land: tuple[float, float],
    params: CompilerParams,
    from_rest: bool,
) -> tuple[float, float] | None:
    """从 (x_takeoff, y_takeoff) 起跳能落到 dst 落点窗口内的 x 区间；够不到返回 None。"""
    near_x = min(max(x_takeoff, land[0]), land[1])
    far_x = land[1] if direction > 0 else land[0]
    spans: list[float] = []
    for reference in (near_x, far_x):
        dy = dst.surface_y_at(reference) - y_takeoff
        if dy < -params.max_rise_px or dy > params.drop_dy_max_px:
            continue
        seconds = jump_air_time(dy, params)
        if seconds is None:
            continue
        spans.append(x_takeoff + direction * horizontal_reach(seconds, params, from_rest))
    if not spans:
        return None
    low, high = min(spans), max(spans)
    low = max(low, land[0])
    high = min(high, land[1])
    return (low, high) if low <= high else None


def _pair_viable(src: CompiledPlatform, dst: CompiledPlatform, params: CompilerParams) -> bool:
    """先按高度差与最大水平射程剪枝，避免 O(n²) 采样。"""
    if dst.y_min - src.y_max > params.drop_dy_max_px:
        return False
    if dst.y_max - src.y_min < -params.max_rise_px:
        return False
    gap = max(0.0, max(src.x_min - dst.x_max, dst.x_min - src.x_max))
    longest = jump_air_time(params.drop_dy_max_px, params)
    if longest is None:
        return False
    return gap <= params.vx_max * longest


def _jump_edge_from_run(
    src: CompiledPlatform,
    dst: CompiledPlatform,
    samples: Sequence[float],
    spans: Sequence[tuple[float, float] | None],
    run: tuple[int, int],
    from_rest: bool,
    params: CompilerParams,
) -> CompiledEdge:
    chosen = [index for index in range(run[0], run[1] + 1)]
    takeoff_range = (samples[chosen[0]], samples[chosen[-1]])
    lands = [value for index in chosen for value in spans[index] or ()]
    land_range = (min(lands), max(lands))
    # 落点取「中间起跳样本自己的 span 中心」，不再用跨样本并集中心：
    # 并集中心可能不属于任何一个具体起跳点的可达区间（此前实测偏差 0.8px）。
    x_takeoff = samples[chosen[len(chosen) // 2]]
    span_mid = spans[chosen[len(chosen) // 2]]
    assert span_mid is not None
    x_land = (span_mid[0] + span_mid[1]) / 2.0
    launch_span = abs(x_land - x_takeoff)
    return CompiledEdge(
        action=ACTION_JUMP,
        src_plat_id=src.plat_id,
        dst_plat_id=dst.plat_id,
        src_x=x_takeoff,
        src_y=src.surface_y_at(x_takeoff),
        dst_x=x_land,
        dst_y=dst.surface_y_at(x_land),
        takeoff_range=takeoff_range,
        land_x_range=land_range,
        launch_span=launch_span,
        rope_id=None,
        is_static=from_rest,
        cost=launch_span + params.jump_penalty_px,
    )


def _jump_edges(
    src: CompiledPlatform,
    dst: CompiledPlatform,
    direction: int,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> list[CompiledEdge]:
    # 目标整体高于源平台时，必须允许贴近台沿起跳（实机小台阶连跳）：
    # 普通跳跃仍保留较宽的边缘冗余，向上跳使用单独的更小冗余。
    upward = dst.y_max < src.y_min
    redundancy = params.jump_up_edge_redundancy_px if upward else params.jump_edge_redundancy_px
    edges = _jump_edges_with_redundancy(src, dst, direction, mains, params, redundancy)
    if edges or upward:
        return edges
    # 同层短缺口（如 105050100 P20↔P21 仅 49px）需要贴台沿满速助跑起跳：
    # 先用配置的宽冗余保留原有保守边；若无解，再用物理观测滞后漂移
    # lag_drift_px 作为最小安全冗余重试，避免把可跳过去的相邻平台判成断连。
    tight = max(0.0, float(params.lag_drift_px))
    if tight >= redundancy:
        return []
    return _jump_edges_with_redundancy(src, dst, direction, mains, params, tight)


def _jump_edges_with_redundancy(
    src: CompiledPlatform,
    dst: CompiledPlatform,
    direction: int,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
    redundancy: float,
) -> list[CompiledEdge]:
    takeoff = _takeoff_window(src, redundancy)
    land = _jump_land_window(dst, direction, params)
    if takeoff is None or land is None:
        return []
    samples = _sample_points(takeoff[0], takeoff[1], params.jump_scan_step_px)
    deferred: tuple[tuple[int, int], list[tuple[float, float] | None]] | None = None
    min_static_span = params.takeoff_tolerance_px
    # 优先助跑惯性跳（实测满速助跑水平射程约 68~72px，停稳起跳仅 49~52px，
    # 容错高约 20px），只有助跑不可行时才退回原地静态跳。
    for from_rest in (False, True):
        spans: list[tuple[float, float] | None] = []
        for x_takeoff in samples:
            y_takeoff = src.surface_y_at(x_takeoff)
            # 惯性边必须真的留有助跑距离：起跳点后方不足 inertia_runup_px 的样本
            # 直接不可用，否则 Navigator 从静止起跳只能飞出「短弧」，落点会掉台。
            if not from_rest:
                runup = x_takeoff - src.x_min if direction > 0 else src.x_max - x_takeoff
                if runup < params.inertia_runup_px:
                    spans.append(None)
                    continue
            span = _landing_span(x_takeoff, y_takeoff, dst, direction, land, params, from_rest)
            if span is None:
                spans.append(None)
                continue
            x_land = (span[0] + span[1]) / 2.0
            dy = dst.surface_y_at(x_land) - y_takeoff
            seconds = jump_air_time(dy, params)
            if seconds is None:
                spans.append(None)
                continue
            path = _trajectory(x_takeoff, y_takeoff, direction, seconds, params, from_rest, True)
            xs = [point[0] for point in path]
            ys = [point[1] for point in path]
            # 源平台必须参与遮挡检测（只排除目标平台）：
            # 普通跳跃不能从平台中间向下穿过自身台面——下落段仍落在源平台上时，
            # 实际会重新落回原平台，这条边是穿模假边。只有起跳点已越过平台边缘、
            # 下落段 x 在源平台范围外才允许往下跳；平台中部的下落必须走 DROP/边缘。
            blockers = _blockers(mains, (dst.plat_id,), min(xs), max(xs), min(ys), max(ys))
            if _first_crossing(path, blockers, params.arc_block_tolerance_px) is not None:
                spans.append(None)
                continue
            # Navigator 的静态起跳允许 ±takeoff_tolerance_px 对齐误差：
            # 偏移后的弧线也必须无遮挡，否则实机会在台边撞平台。
            if from_rest and params.takeoff_tolerance_px > 0.0:
                bad = False
                for offset in (-params.takeoff_tolerance_px, params.takeoff_tolerance_px):
                    shifted = _trajectory(
                        x_takeoff + offset, y_takeoff, direction, seconds, params, True, True
                    )
                    sxs = [point[0] for point in shifted]
                    sys_ = [point[1] for point in shifted]
                    sblock = _blockers(
                        mains, (dst.plat_id,), min(sxs), max(sxs), min(sys_), max(sys_)
                    )
                    if _first_crossing(shifted, sblock, params.arc_block_tolerance_px) is not None:
                        bad = True
                        break
                if bad:
                    spans.append(None)
                    continue
            spans.append(span)
        run = _longest_run([item is not None for item in spans])
        if run is None:
            continue
        if from_rest and (samples[run[1]] - samples[run[0]]) < min_static_span:
            # 静态起跳窗太窄：Navigator 对齐误差 ±takeoff_tolerance 可能让人停在
            # 台沿外。先记下，优先尝试更宽的惯性助跑边；惯性也不可行再回退静态。
            deferred = (run, spans)
            continue
        return [_jump_edge_from_run(src, dst, samples, spans, run, from_rest, params)]
    if deferred is not None:
        run, spans = deferred
        return [_jump_edge_from_run(src, dst, samples, spans, run, True, params)]
    return []


def _walk_drop_edges(
    src: CompiledPlatform,
    dst: CompiledPlatform,
    direction: int,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> list[CompiledEdge]:
    """走出边缘自然下落：小台阶记 WALK，其余记 DROP；被中层平台截断则删边。"""
    edge_x = src.x_max if direction > 0 else src.x_min
    edge_y = src.surface_y_at(edge_x)
    path = _trajectory(
        edge_x, edge_y, direction, fall_time(params.drop_dy_max_px, params), params, False, False
    )
    xs = [point[0] for point in path]
    ys = [point[1] for point in path]
    # 只连最近落台：先落到的平台不是 dst（被中层截断）或谁也落不到，都删边。
    candidates = _blockers(mains, (src.plat_id,), min(xs), max(xs), min(ys), max(ys))
    landing = _first_crossing(path, candidates, params.arc_block_tolerance_px)
    if landing is None or landing[1].plat_id != dst.plat_id:
        return []
    index, _ = landing
    x_far = path[index][0]
    dy = dst.surface_y_at(x_far) - edge_y
    if dy <= 0.0 or dy > params.drop_dy_max_px:
        return []
    land = _land_window(dst, _land_margin(dst, params))
    if land is None:
        return []
    low = min(edge_x, x_far)
    high = max(edge_x, x_far)
    low = max(low, land[0])
    high = min(high, land[1])
    if low > high:
        return []
    trigger_low = edge_x - direction * params.drop_trigger_px
    takeoff_range = (min(trigger_low, edge_x), max(trigger_low, edge_x))
    takeoff_range = (
        max(takeoff_range[0], src.x_min),
        min(takeoff_range[1], src.x_max),
    )
    x_land = (low + high) / 2.0
    action = ACTION_WALK if dy < params.drop_dy_min_px else ACTION_DROP
    span = abs(x_land - edge_x)
    cost = span + (params.drop_penalty_px if action == ACTION_DROP else 0.0)
    return [
        CompiledEdge(
            action=action,
            src_plat_id=src.plat_id,
            dst_plat_id=dst.plat_id,
            src_x=edge_x,
            src_y=edge_y,
            dst_x=x_land,
            dst_y=dst.surface_y_at(x_land),
            takeoff_range=takeoff_range,
            land_x_range=(low, high),
            launch_span=span,
            rope_id=None,
            is_static=False,
            cost=cost,
        )
    ]


def _down_jump_edges(
    src: CompiledPlatform,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> list[CompiledEdge]:
    """非最底层平台上的 ``↓ + 跳`` 下跳：垂直穿过台面，落到正下方最近一层。

    与 DROP 的区别：DROP 只能从左右边缘走出，本动作允许在平台中部任意 x 下落。
    约束：
    - 只连**最近**的下方平台（按平台表面 y 取最小者），不穿两层；
    - 落差必须在 ``[drop_dy_min_px, drop_dy_max_px]``（更小的落差走 WALK/边缘）；
    - 起跳 x 必须同时落在源平台与目标平台的安全内缩窗口内（``land_margin_px``，
      已含 ``obs_lag × vx_max`` 漂移）；垂直下落，所以起跳 x 就是落点 x。
    """
    src_margin = _land_margin(src, params)
    low = src.x_min + src_margin
    high = src.x_max - src_margin
    if low > high:
        return []
    samples = _sample_points(low, high, params.jump_scan_step_px)
    runs: list[list] = []  # [dst_plat, [x...]]
    current: list | None = None
    for x in samples:
        origin = src.surface_y_at(x)
        best: CompiledPlatform | None = None
        best_surface = math.inf
        best_safe = False
        for dst in mains:
            if dst.plat_id == src.plat_id:
                continue
            dst_margin = _land_margin(dst, params)
            # 障碍探测必须包含平台本体及其落点安全缓冲（范围外扩 dst_margin），
            # 否则窄台的边缘区会被误判成「正下方无平台」，生成穿到更下层的
            # DOWN_JUMP；实机在窗边按跳会落在中间窄台上，表现为意外掉台。
            if not (dst.x_min - dst_margin <= x <= dst.x_max + dst_margin):
                continue
            probe_x = min(max(x, dst.x_min), dst.x_max)
            surface = dst.surface_y_at(probe_x)
            gap = surface - origin
            if gap < params.drop_dy_min_px or gap > params.drop_dy_max_px:
                continue
            if surface < best_surface:
                best, best_surface = dst, surface
                best_safe = (
                    dst.x_min + dst_margin <= x <= dst.x_max - dst_margin
                )
        # 最近层存在但当前位置贴着它的边缘不安全：宁可这一段不生成下跳边，
        # 也不能越层直落到下方平台（落点会被中间层接住）。
        if best is None or not best_safe:
            current = None
            continue
        if current is not None and current[0].plat_id == best.plat_id:
            current[1].append(x)
        else:
            current = [best, [x]]
            runs.append(current)
    edges: list[CompiledEdge] = []
    for dst, xs in runs:
        x_mid = (xs[0] + xs[-1]) / 2.0
        takeoff_range = (xs[0], xs[-1])
        edges.append(
            CompiledEdge(
                action=ACTION_DOWN_JUMP,
                src_plat_id=src.plat_id,
                dst_plat_id=dst.plat_id,
                src_x=x_mid,
                src_y=src.surface_y_at(x_mid),
                dst_x=x_mid,
                dst_y=dst.surface_y_at(x_mid),
                takeoff_range=takeoff_range,
                land_x_range=takeoff_range,
                launch_span=0.0,
                rope_id=None,
                is_static=True,
                cost=params.drop_penalty_px + params.down_jump_penalty_px,
            )
        )
    return edges


def _bottom_platform(
    mains: Sequence[CompiledPlatform],
    rope: CompiledRope,
    params: CompilerParams,
) -> CompiledPlatform | None:
    """站在平台上按「上」就能抓住的绳梯（低绳）。

    判据（用户实测裁定）：绳底要么穿过平台面，要么悬在平台面上方不超过角色
    伸手高度 ``rope_grab_reach_px``；此时原地按上即可抓，不需要跳。
    绳底悬得更高（例如 70px 以上）就只能跳抓，交给 ``_grab_candidates``。
    """
    best: CompiledPlatform | None = None
    best_gap = math.inf
    for platform in mains:
        if not (platform.x_min - params.rope_x_tolerance_px <= rope.x <= platform.x_max + params.rope_x_tolerance_px):
            continue
        surface = platform.surface_y_at(rope.x)
        # 绳顶必须不高于该平台面：绳子要真的从这块平台往上延伸，
        # 光是「挂在平台下方」按上是抓不到的（x=675 的绳从 P17 底边垂下）。
        if rope.y_top > surface:
            continue
        gap = surface - rope.y_bottom  # >0：绳底悬在台面上方；≤0：绳底穿过台面
        if gap > params.rope_grab_reach_px:
            continue
        rank = abs(gap)
        if rank < best_gap:
            best, best_gap = platform, rank
    return best


def _anchor_platform(
    mains: Sequence[CompiledPlatform],
    rope: CompiledRope,
    y: float,
    params: CompilerParams,
) -> CompiledPlatform | None:
    """绳梯端点贴着的主平台（|ΔY| ≤ rope_y_tolerance 且 x 在平台范围内）。"""
    best: CompiledPlatform | None = None
    best_delta = math.inf
    for platform in mains:
        if not (platform.x_min - params.rope_x_tolerance_px <= rope.x <= platform.x_max + params.rope_x_tolerance_px):
            continue
        delta = abs(platform.surface_y_at(rope.x) - y)
        if delta <= params.rope_y_tolerance_px and delta < best_delta:
            best, best_delta = platform, delta
    return best


def _climb_edge(
    rope: CompiledRope,
    src: CompiledPlatform,
    dst: CompiledPlatform,
    action: str,
    params: CompilerParams,
) -> CompiledEdge:
    src_y = src.surface_y_at(rope.x)
    dst_y = dst.surface_y_at(rope.x)
    climb = abs(dst_y - src_y)
    low = max(rope.x - params.rope_x_tolerance_px, src.x_min)
    high = min(rope.x + params.rope_x_tolerance_px, src.x_max)
    # 绳轴允许在平台边缘外 rope_x_tolerance 内：落点必须夹回目标平台范围，
    # 否则会出现「爬到平台外面」的非法落点（全量校验会拦下来）。
    land_x = min(max(rope.x, dst.x_min), dst.x_max)
    return CompiledEdge(
        action=action,
        src_plat_id=src.plat_id,
        dst_plat_id=dst.plat_id,
        src_x=rope.x,
        src_y=src_y,
        dst_x=land_x,
        dst_y=dst_y,
        takeoff_range=(low, high) if low <= high else (rope.x, rope.x),
        land_x_range=(land_x, land_x),
        launch_span=0.0,
        rope_id=rope.rope_id,
        is_static=True,
        cost=climb + params.climb_penalty_px,
    )


def _rope_drop_platform(
    mains: Sequence[CompiledPlatform],
    rope: CompiledRope,
    params: CompilerParams,
) -> CompiledPlatform | None:
    """从绳底原地松手下落时第一个落到的平台（绳底悬空、不贴任何平台时用）。"""
    path = _trajectory(
        rope.x, rope.y_bottom, 0, fall_time(params.drop_dy_max_px, params), params, False, False
    )
    candidates = _blockers(
        mains, (), rope.x, rope.x, rope.y_bottom, rope.y_bottom + params.drop_dy_max_px
    )
    landing = _first_crossing(path, candidates, params.arc_block_tolerance_px)
    return None if landing is None else landing[1]


def _climb_drop_edge(
    rope: CompiledRope,
    src: CompiledPlatform,
    dst: CompiledPlatform,
    params: CompilerParams,
) -> CompiledEdge:
    """从绳顶锚点爬到绳底再松手落到下方平台（绳底悬空时的下行边）。"""
    src_y = src.surface_y_at(rope.x)
    dst_y = dst.surface_y_at(rope.x)
    climb = abs(rope.y_bottom - src_y)
    fall = abs(dst_y - rope.y_bottom)
    low = max(rope.x - params.rope_x_tolerance_px, src.x_min)
    high = min(rope.x + params.rope_x_tolerance_px, src.x_max)
    return CompiledEdge(
        action=ACTION_CLIMB_DOWN,
        src_plat_id=src.plat_id,
        dst_plat_id=dst.plat_id,
        src_x=rope.x,
        src_y=src_y,
        dst_x=rope.x,
        dst_y=dst_y,
        takeoff_range=(low, high) if low <= high else (rope.x, rope.x),
        land_x_range=(rope.x, rope.x),
        launch_span=0.0,
        rope_id=rope.rope_id,
        is_static=True,
        cost=climb + fall + params.climb_penalty_px,
    )


def _rope_x_time_window(
    x0: float,
    rope_x: float,
    direction: int,
    tolerance: float,
    params: CompilerParams,
    from_rest: bool,
) -> tuple[float, float] | None:
    """角色水平方向进入绳轴 ±tolerance 的时间区间（分段反解）。"""
    # 沿 direction 的前进距离 s(t) 单调递增；求 s 落在 [d_lo, d_hi] 的时间段。
    d_a = direction * (rope_x - tolerance - x0)
    d_b = direction * (rope_x + tolerance - x0)
    s_low = max(0.0, min(d_a, d_b))
    s_high = max(d_a, d_b)
    if s_high < s_low:
        return None
    return (
        horizontal_time(s_low, params, from_rest),
        horizontal_time(s_high, params, from_rest),
    )


def _earliest_y_in_window(
    y0: float,
    t_in: float,
    t_out: float,
    y_low: float,
    y_high: float,
    params: CompilerParams,
    jumping: bool,
) -> tuple[float, float] | None:
    """在 [t_in,t_out] 内求脚底首次进入 [y_low,y_high] 的时刻与高度。

    竖直轨迹为重力抛物线（jumping=True）或自由下落（False），用解析/二分求解，
    不依赖粗采样，保证抓绳高度窗判定精确。
    """
    if t_out < t_in:
        return None

    def y_at(t: float) -> float:
        return y0 + _vertical_offset(t, params, jumping)

    y_in = y_at(t_in)
    if y_low <= y_in <= y_high:
        return (t_in, y_in)
    if y_in < y_low:
        # 角色在绳窗上方（y 更小）：等下落段首次降到 y_low（抛物线先降后升，越过谷底后单调）。
        if y_at(t_out) < y_low:
            return None
        lo, hi = t_in, t_out
        for _ in range(28):
            mid = (lo + hi) / 2.0
            if y_at(mid) >= y_low:
                hi = mid
            else:
                lo = mid
        return (hi, y_low)
    # y_in > y_high：角色在绳窗下方，只有起跳上升段可能够到 y_high。
    if not jumping:
        return None
    t_apex = -params.jump_vy0 / params.gravity
    t_top = min(t_out, t_apex)
    if t_top <= t_in or y_at(t_top) > y_high:
        return None
    lo, hi = t_in, t_top
    for _ in range(28):
        mid = (lo + hi) / 2.0
        if y_at(mid) <= y_high:
            hi = mid
        else:
            lo = mid
    return (hi, y_high)


def _grab_candidates(
    src: CompiledPlatform,
    rope: CompiledRope,
    direction: int,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> list[tuple[float, float, bool]]:
    """返回可空中抓到该绳梯的 (起跳/走出点 x, 抓绳时脚底 y, is_static) 列表。

    文档板块五解析解：水平方向按加速段/巡航段分段积分反解进入绳轴容差带的时间窗，
    竖直方向用重力抛物线求该时间窗内首次落入 [y_top,y_bottom] 的时刻；再校验轨迹
    遮挡。先试站立起跳，再试助跑起跳，最后试走出边缘下落。
    只返回**连续**的起跳样本段：`takeoff_range` 必须是整段都抓得到的窗口，
    否则 Navigator 对到区间中点起跳可能正好落在抓不到的样本上。
    """
    y_low = rope.y_top - params.rope_y_tolerance_px
    y_high = rope.y_bottom + params.rope_y_tolerance_px

    def resolve(
        x_launch: float,
        y_launch: float,
        from_rest: bool,
        jumping: bool,
        t_cap: float,
    ) -> tuple[float, float] | None:
        span = _rope_x_time_window(
            x_launch, rope.x, direction, params.rope_x_tolerance_px, params, from_rest
        )
        if span is None:
            return None
        t_in, t_out = span[0], min(span[1], t_cap)
        if t_out < t_in:
            return None
        hit = _earliest_y_in_window(
            y_launch, t_in, t_out, y_low, y_high, params, jumping
        )
        if hit is None:
            return None
        t_catch, y_catch = hit
        path = _trajectory(
            x_launch, y_launch, direction, max(t_catch, 1e-6), params, from_rest, jumping
        )
        xs = [point[0] for point in path]
        ys = [point[1] for point in path]
        # 源平台必须参与遮挡：跳跃抓绳不能从平台中部穿过自身台面，
        # 到台面下方去「抓」一根实际够不到的绳。
        blockers = _blockers(mains, (), min(xs), max(xs), min(ys), max(ys))
        if _first_crossing(path, blockers, params.arc_block_tolerance_px) is not None:
            return None
        return (t_catch, y_catch)

    # 助跑边可把安全边距收窄到「观测滞后漂移 + 起跳容差」：
    # 原 20px 冗余会让 P3→R13 最低起跳样本停在 1480，而落地绳底窗口要求
    # 实际起跳 ≤ ~1488，预测误差下没余量；收窄到约 10px 后最低样本到 1470，
    # 既保留安全边距，又给满速惯性斜跳留出容错。
    inertia_margin = min(
        params.jump_edge_redundancy_px,
        params.takeoff_tolerance_px + params.obs_lag * params.vx_max,
    )
    static_window = _takeoff_window(src, params.jump_edge_redundancy_px)
    jump_cap = jump_air_time(params.drop_dy_max_px, params)
    if static_window is not None and jump_cap is not None:
        # 同理优先助跑斜跳（实测惯性跳水平容错约 +20px），助跑不可行才退回原地斜跳。
        for from_rest in (False, True):
            takeoff = static_window if from_rest else _takeoff_window(src, inertia_margin)
            if takeoff is None:
                continue
            samples = _sample_points(takeoff[0], takeoff[1], params.jump_scan_step_px)
            hits: list[tuple[float, float, bool] | None] = [None] * len(samples)
            for index, x_takeoff in enumerate(samples):
                # 斜跳抓绳必须在绳轴水平抓取容差带之外起跳：若起跳点已经在
                # 绳轴 ±rope_x_tolerance_px 内，本质是原地/绳下直跳，不是斜跳，
                # 会生成「在绳子底下起跳」的假斜跳边（如 P20→P17 的 1051 起跳）。
                if direction * (rope.x - x_takeoff) <= params.rope_x_tolerance_px:
                    continue
                if not from_rest:
                    runup = (
                        x_takeoff - src.x_min
                        if direction > 0
                        else src.x_max - x_takeoff
                    )
                    if runup < params.inertia_runup_px:
                        continue
                y_takeoff = src.surface_y_at(x_takeoff)
                found = resolve(x_takeoff, y_takeoff, from_rest, True, jump_cap)
                if found is not None:
                    hits[index] = (x_takeoff, found[1], from_rest)
            run = _longest_run([item is not None for item in hits])
            if run is not None:
                return [hits[index] for index in range(run[0], run[1] + 1) if hits[index] is not None]

    edge_x = src.x_max if direction > 0 else src.x_min
    edge_y = src.surface_y_at(edge_x)
    found = resolve(
        edge_x, edge_y, False, False, fall_time(params.drop_dy_max_px, params)
    )
    return [] if found is None else [(edge_x, found[1], False)]


def _optimal_grab_sample(
    grabs: Sequence[tuple[float, float, bool]],
    rope: CompiledRope,
    params: CompilerParams,
) -> tuple[float, float, bool]:
    """在连续有效样本中选「距抓绳上下边界余量最大」的起跳点作为预判起跳目标。"""
    y_low = rope.y_top - params.rope_y_tolerance_px
    y_high = rope.y_bottom + params.rope_y_tolerance_px
    return max(grabs, key=lambda item: min(item[1] - y_low, y_high - item[1]))


def _rope_edges(
    mains: Sequence[CompiledPlatform],
    ropes: Sequence[CompiledRope],
    params: CompilerParams,
) -> list[CompiledEdge]:
    edges: list[CompiledEdge] = []
    for rope in ropes:
        bottom = _bottom_platform(mains, rope, params)
        top = _anchor_platform(mains, rope, rope.y_top, params)
        if bottom is not None and top is not None and bottom.plat_id != top.plat_id:
            edges.append(_climb_edge(rope, bottom, top, ACTION_CLIMB, params))
            edges.append(_climb_edge(rope, top, bottom, ACTION_CLIMB_DOWN, params))
        elif top is not None:
            # 绳底悬空：下行 = 爬到绳底后松手落到正下方第一个平台。
            landing = _rope_drop_platform(mains, rope, params)
            if landing is not None and landing.plat_id != top.plat_id:
                edges.append(_climb_drop_edge(rope, top, landing, params))
        anchors = [item for item in (top, bottom) if item is not None]
        if not anchors:
            continue
        for src in mains:
            # 绳顶锚定平台仍只走下绳（CLIMB_DOWN 一步最快）；
            # 绳底锚定平台额外允许「惯性斜跳到绳身中上段再爬」：
            # 实测 R10 从下方跑到预测点斜跳可在 0.32s 抓到 y≈1457（比从绳底
            # 站立按上少爬约 70px），R3/R7 同理。原逻辑把两端锚定平台的
            # ROPE_GRAB 全跳过，导致只能从绳底慢慢爬、没有惯性跳选项。
            if top is not None and src.plat_id == top.plat_id:
                continue
            if (
                bottom is not None
                and src.plat_id == bottom.plat_id
                and (top is None or top.plat_id == bottom.plat_id)
            ):
                continue
            if bottom is None and any(src.plat_id == anchor.plat_id for anchor in anchors):
                continue
            for direction in (1, -1):
                grabs = _grab_candidates(src, rope, direction, mains, params)
                if not grabs:
                    continue
                xs = [item[0] for item in grabs]
                takeoff_range = (min(xs), max(xs))
                optimal = _optimal_grab_sample(grabs, rope, params)
                x_start = optimal[0]
                grab_y = optimal[1]
                is_static = all(item[2] for item in grabs)
                for anchor in anchors:
                    if anchor.plat_id == src.plat_id:
                        continue
                    dst_y = anchor.surface_y_at(rope.x)
                    climb = abs(dst_y - grab_y)
                    launch_span = abs(rope.x - x_start)
                    low = max(rope.x - params.rope_x_tolerance_px, anchor.x_min)
                    high = min(rope.x + params.rope_x_tolerance_px, anchor.x_max)
                    edges.append(
                        CompiledEdge(
                            action=ACTION_ROPE_GRAB,
                            src_plat_id=src.plat_id,
                            dst_plat_id=anchor.plat_id,
                            src_x=x_start,
                            src_y=src.surface_y_at(x_start),
                            dst_x=rope.x,
                            dst_y=dst_y,
                            takeoff_range=takeoff_range,
                            land_x_range=(low, high) if low <= high else (rope.x, rope.x),
                            launch_span=launch_span,
                            rope_id=rope.rope_id,
                            is_static=is_static,
                            cost=launch_span + climb + params.climb_penalty_px,
                        )
                    )
    return edges


# ---------------------------------------------------------------------------
# 悬空绳链 / 双绳侧跳（文档板块五）
# ---------------------------------------------------------------------------


def _push_horizontal_reach(seconds: float, params: CompilerParams) -> float:
    """绳上/脱绳侧跳的水平位移：x(t)=½a_push t² → 巡航段（a_push=push_accel）。"""
    v = params.vx_max
    accel = max(params.push_accel, _EPS)
    t_acc = v / accel
    if seconds <= t_acc:
        return 0.5 * accel * seconds * seconds
    return 0.5 * v * t_acc + v * (seconds - t_acc)


def _push_horizontal_time(distance: float, params: CompilerParams) -> float:
    dist = max(0.0, float(distance))
    if dist <= 0.0:
        return 0.0
    v = params.vx_max
    accel = max(params.push_accel, _EPS)
    t_acc = v / accel
    dist_acc = 0.5 * accel * t_acc * t_acc
    if dist <= dist_acc:
        return math.sqrt(2.0 * dist / accel)
    return t_acc + (dist - dist_acc) / v


def _push_trajectory(
    x0: float,
    y0: float,
    direction: int,
    seconds: float,
    params: CompilerParams,
) -> list[tuple[float, float]]:
    if seconds <= 0.0:
        return [(x0, y0)]
    dt = max(params.arc_sample_step_px, _EPS) / max(params.vx_max, _EPS)
    count = max(2, int(math.ceil(seconds / dt)))
    return [
        (
            x0 + direction * _push_horizontal_reach(seconds * i / count, params),
            y0 + _vertical_offset(seconds * i / count, params, True),
        )
        for i in range(count + 1)
    ]


def _chain_entry_options(
    src: CompiledPlatform,
    rope: CompiledRope,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> list[dict]:
    """平台 → 悬空绳：优先原地/贴绳垂直跳抓（绳轴在台内），否则解析斜跳抓。"""
    options: list[dict] = []
    tol_y = params.rope_y_tolerance_px
    if src.x_min <= rope.x <= src.x_max:
        y0 = src.surface_y_at(rope.x)
        cap = jump_air_time(params.drop_dy_max_px, params)
        hit = (
            None
            if cap is None
            else _earliest_y_in_window(
                y0, 0.0, cap, rope.y_top - tol_y, rope.y_bottom + tol_y, params, True
            )
        )
        if hit is not None:
            options.append(
                {
                    "vertical": True,
                    "dir": 0,
                    "x": rope.x,
                    "takeoff_range": (rope.x, rope.x),
                    "grab_y": hit[1],
                    "is_static": True,
                }
            )
    for direction in (1, -1):
        grabs = _grab_candidates(src, rope, direction, mains, params)
        if not grabs:
            continue
        xs = [item[0] for item in grabs]
        takeoff = (min(xs), max(xs))
        optimal = _optimal_grab_sample(grabs, rope, params)
        options.append(
            {
                "vertical": False,
                "dir": direction,
                "x": optimal[0],
                "takeoff_range": takeoff,
                "grab_y": optimal[1],
                "is_static": all(item[2] for item in grabs),
            }
        )
    return options


def _chain_exit_options(
    rope: CompiledRope,
    dst: CompiledPlatform,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> list[dict]:
    """绳 → 平台：起跳离开绳落到目标台的可行 launch_y / 落点窗。"""
    tol = params.rope_y_tolerance_px
    margin = _land_margin(dst, params)
    lo = dst.x_min + margin
    hi = dst.x_max - margin
    if lo > hi:
        lo = hi = (dst.x_min + dst.x_max) / 2.0
    samples = _sample_points(lo, hi, params.jump_scan_step_px)
    others = [item for item in mains if item.plat_id != dst.plat_id]
    options: list[dict] = []
    for direction in (1, -1):
        flags: list[bool] = []
        metas: list[dict] = []
        for lx in samples:
            if (lx - rope.x) * direction <= 0.0:
                flags.append(False)
                metas.append({})
                continue
            dx = abs(lx - rope.x)
            t = _push_horizontal_time(dx, params)
            if t <= 0.0:
                flags.append(False)
                metas.append({})
                continue
            land_y = dst.surface_y_at(lx)
            launch_y = land_y - _vertical_offset(t, params, True)
            if not (rope.y_top - tol <= launch_y <= rope.y_bottom + tol):
                flags.append(False)
                metas.append({})
                continue
            launch_y = min(max(launch_y, rope.y_top), rope.y_bottom)
            path = _push_trajectory(rope.x, launch_y, direction, t, params)
            if _first_crossing(path, others, params.arc_block_tolerance_px) is not None:
                flags.append(False)
                metas.append({})
                continue
            flags.append(True)
            metas.append(
                {"land_x": lx, "land_y": land_y, "launch_y": launch_y, "t": t}
            )
        run = _longest_run(flags)
        if run is None:
            continue
        chosen = metas[(run[0] + run[1]) // 2]
        options.append(
            {
                "land_x": chosen["land_x"],
                "land_y": chosen["land_y"],
                "land_x_range": (samples[run[0]], samples[run[1]]),
                "launch_y": chosen["launch_y"],
                "dir": direction,
                "t": chosen["t"],
            }
        )
    return options


def _rope_side_options(
    src_rope: CompiledRope,
    dst_rope: CompiledRope,
    params: CompilerParams,
) -> list[dict]:
    """双绳侧跳：用文档同一套公式求 Launch-Y 起跳窗与 Catch-Y 接绳窗。"""
    if src_rope.rope_id == dst_rope.rope_id:
        return []
    gap = dst_rope.x - src_rope.x
    if abs(gap) <= _EPS:
        return []
    direction = 1 if gap > 0 else -1
    t_star = _push_horizontal_time(abs(gap), params)
    dy = _vertical_offset(t_star, params, True)
    tol = params.rope_y_tolerance_px
    launch_low = max(src_rope.y_top + tol, dst_rope.y_top - dy + tol)
    launch_high = min(src_rope.y_bottom - tol, dst_rope.y_bottom - dy - tol)
    if launch_low > launch_high:
        return []
    return [
        {
            "dir": direction,
            "t": t_star,
            "dy": dy,
            "launch_low": launch_low,
            "launch_high": launch_high,
        }
    ]


def _rope_chain_edges(
    mains: Sequence[CompiledPlatform],
    ropes: Sequence[CompiledRope],
    params: CompilerParams,
) -> list[CompiledEdge]:
    """生成「平台→悬空绳(→侧跳悬空绳)→平台」的 ROPE_CHAIN 宏边。

    现有地图里 R1/R2/R9/R13 这类两端都没有平台锚点的悬空绳原先完全不参与寻路；
    文档板块五的解析公式把它们与平台、彼此之间接通（如 105050100 的 P0→R1→R2→P1、
    P7→R9→P1），由 Navigator 的 ROPE_CHAIN 状态机逐步执行。
    """
    max_ropes = max(1, int(round(params.rope_chain_max_ropes)))
    hanging = [
        rope
        for rope in ropes
        if _anchor_platform(mains, rope, rope.y_top, params) is None
        and _bottom_platform(mains, rope, params) is None
    ]
    if not hanging:
        return []
    entries: dict[tuple[int, int], list[dict]] = {}
    exits: dict[tuple[int, int], list[dict]] = {}
    for rope in hanging:
        for src in mains:
            options = _chain_entry_options(src, rope, mains, params)
            if options:
                entries[(rope.rope_id, src.plat_id)] = options
        for dst in mains:
            options = _chain_exit_options(rope, dst, mains, params)
            if options:
                exits[(rope.rope_id, dst.plat_id)] = options
    edges: list[CompiledEdge] = []

    def emit_chain(
        src: CompiledPlatform,
        dst: CompiledPlatform,
        entry: dict,
        stages: list[RopeStage],
        exit_opt: dict,
        cost: float,
    ) -> None:
        rope0 = stages[0]
        edges.append(
            CompiledEdge(
                action=ACTION_ROPE_CHAIN,
                src_plat_id=src.plat_id,
                dst_plat_id=dst.plat_id,
                src_x=entry["x"],
                src_y=src.surface_y_at(entry["x"]),
                dst_x=exit_opt["land_x"],
                dst_y=exit_opt["land_y"],
                takeoff_range=entry["takeoff_range"],
                land_x_range=exit_opt["land_x_range"],
                launch_span=abs(rope0.x - entry["x"]),
                rope_id=rope0.rope_id,
                is_static=entry["is_static"],
                cost=cost,
                chain=tuple(stages),
            )
        )

    for rope in hanging:
        for src in mains:
            src_entries = entries.get((rope.rope_id, src.plat_id), ())
            if not src_entries:
                continue
            for dst in mains:
                if dst.plat_id == src.plat_id:
                    continue
                for exit_opt in exits.get((rope.rope_id, dst.plat_id), ()):
                    for entry in src_entries:
                        climb = abs(exit_opt["launch_y"] - entry["grab_y"])
                        cost = (
                            abs(rope.x - entry["x"])
                            + climb
                            + abs(exit_opt["land_x"] - rope.x)
                            + params.climb_penalty_px
                        )
                        stage = RopeStage(
                            rope_id=rope.rope_id,
                            x=rope.x,
                            y_top=rope.y_top,
                            y_bottom=rope.y_bottom,
                            catch_y=entry["grab_y"],
                            launch_y=exit_opt["launch_y"],
                            launch_dir=exit_opt["dir"],
                            entry_vertical=entry["vertical"],
                            entry_dir=entry["dir"],
                        )
                        emit_chain(src, dst, entry, [stage], exit_opt, cost)

    if max_ropes >= 2:
        for rope_a in hanging:
            for rope_b in hanging:
                if rope_a.rope_id == rope_b.rope_id:
                    continue
                side_opts = _rope_side_options(rope_a, rope_b, params)
                if not side_opts:
                    continue
                for src in mains:
                    for entry in entries.get((rope_a.rope_id, src.plat_id), ()):
                        for dst in mains:
                            if dst.plat_id == src.plat_id:
                                continue
                            for exit_opt in exits.get((rope_b.rope_id, dst.plat_id), ()):
                                for side in side_opts:
                                    lo = side["launch_low"]
                                    hi = side["launch_high"]
                                    probes = [
                                        lo,
                                        hi,
                                        (lo + hi) / 2.0,
                                        min(max(entry["grab_y"], lo), hi),
                                        min(max(exit_opt["launch_y"] - side["dy"], lo), hi),
                                    ]
                                    best = None
                                    for launch_y in probes:
                                        catch_y = launch_y + side["dy"]
                                        path = _push_trajectory(
                                            rope_a.x, launch_y, side["dir"], side["t"], params
                                        )
                                        if (
                                            _first_crossing(
                                                path, mains, params.arc_block_tolerance_px
                                            )
                                            is not None
                                        ):
                                            continue
                                        climb_a = abs(launch_y - entry["grab_y"])
                                        climb_b = abs(exit_opt["launch_y"] - catch_y)
                                        cost = (
                                            abs(rope_a.x - entry["x"])
                                            + climb_a
                                            + abs(rope_b.x - rope_a.x)
                                            + climb_b
                                            + abs(exit_opt["land_x"] - rope_b.x)
                                            + 2.0 * params.climb_penalty_px
                                        )
                                        if best is None or cost < best[0]:
                                            best = (cost, launch_y, catch_y)
                                    if best is None:
                                        continue
                                    cost, launch_y, catch_y = best
                                    stages = [
                                        RopeStage(
                                            rope_id=rope_a.rope_id,
                                            x=rope_a.x,
                                            y_top=rope_a.y_top,
                                            y_bottom=rope_a.y_bottom,
                                            catch_y=entry["grab_y"],
                                            launch_y=launch_y,
                                            launch_dir=side["dir"],
                                            entry_vertical=entry["vertical"],
                                            entry_dir=entry["dir"],
                                        ),
                                        RopeStage(
                                            rope_id=rope_b.rope_id,
                                            x=rope_b.x,
                                            y_top=rope_b.y_top,
                                            y_bottom=rope_b.y_bottom,
                                            catch_y=catch_y,
                                            launch_y=exit_opt["launch_y"],
                                            launch_dir=exit_opt["dir"],
                                        ),
                                    ]
                                    emit_chain(src, dst, entry, stages, exit_opt, cost)
    return edges


def _safe_band(platform: CompiledPlatform, params: CompilerParams) -> tuple[float, float] | None:
    """平台落点安全内缩后的可站区间；太窄退回 ``None``。"""
    margin = _land_margin(platform, params)
    low = platform.x_min + margin
    high = platform.x_max - margin
    if low > high + _EPS:
        return None
    return (low, high)


def _platform_below(
    x: float, y: float, mains: Sequence[CompiledPlatform], params: CompilerParams
) -> CompiledPlatform | None:
    """点 ``(x, y)`` 正下方最近的（落入安全落点区的）主平台。"""
    best: CompiledPlatform | None = None
    best_y = math.inf
    for platform in mains:
        band = _safe_band(platform, params)
        if band is None or not (band[0] - _EPS <= x <= band[1] + _EPS):
            continue
        surface = platform.surface_y_at(x)
        if surface <= y + _EPS:
            continue
        if surface < best_y:
            best, best_y = platform, surface
    return best


def _platform_above(
    x: float, y: float, mains: Sequence[CompiledPlatform], params: CompilerParams
) -> CompiledPlatform | None:
    """点 ``(x, y)`` 正上方最近的主平台（只连相邻层，避免一瞬穿两层）。"""
    best: CompiledPlatform | None = None
    best_y = float("-inf")
    for platform in mains:
        band = _safe_band(platform, params)
        if band is None or not (band[0] - _EPS <= x <= band[1] + _EPS):
            continue
        surface = platform.surface_y_at(x)
        if surface >= y - _EPS:
            continue
        if surface > best_y:
            best, best_y = platform, surface
    return best


def _best_teleport_edge(
    runs: Sequence[Sequence[tuple[float, float]]],
    src: CompiledPlatform,
    dst: CompiledPlatform,
    params: CompilerParams,
) -> CompiledEdge | None:
    """从多段连续可用样本里挑容错最大的一段，生成一条静态 TELEPORT 边。"""
    best: CompiledEdge | None = None
    best_key: tuple[int, float] | None = None
    for run in runs:
        if not run:
            continue
        takeoff_low, takeoff_high = float(run[0][0]), float(run[-1][0])
        lands = [float(item[1]) for item in run]
        mid_src, mid_dst = run[len(run) // 2]
        src_x = float(mid_src)
        dst_x = float(mid_dst)
        src_y = float(src.surface_y_at(src_x))
        dst_y = float(dst.surface_y_at(dst_x))
        edge = CompiledEdge(
            action=ACTION_TELEPORT,
            src_plat_id=src.plat_id,
            dst_plat_id=dst.plat_id,
            src_x=src_x,
            src_y=src_y,
            dst_x=dst_x,
            dst_y=dst_y,
            takeoff_range=(min(takeoff_low, takeoff_high), max(takeoff_low, takeoff_high)),
            land_x_range=(min(lands), max(lands)),
            launch_span=abs(dst_x - src_x),
            rope_id=None,
            is_static=True,
            cost=abs(dst_x - src_x) + abs(dst_y - src_y) + float(params.teleport_edge_penalty_px),
        )
        key = (len(run), -edge.cost)
        if best_key is None or key > best_key:
            best, best_key = edge, key
    return best


def _teleport_horizontal_edge(
    src: CompiledPlatform,
    dst: CompiledPlatform,
    direction: int,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> CompiledEdge | None:
    """水平瞬移（固定距离）：按实测机制，角色水平移动 ``horizontal_dist_px`` 后，
    落在目标 x 处垂直距离最近的真实主平台上（可小幅上/下吸附，由
    ``land_snap_px`` 限制）；不生成远距离自由落体边。"""
    dist = float(params.teleport_horizontal_dist_px)
    if dist <= 0:
        return None
    snap = float(params.teleport_land_snap_px)
    src_band = _safe_band(src, params)
    dst_band = _safe_band(dst, params)
    if src_band is None or dst_band is None:
        return None
    samples = _sample_points(src_band[0], src_band[1], params.jump_scan_step_px)
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for x in samples:
        y0 = src.surface_y_at(x)
        x_land = x + direction * dist
        ok = False
        # 落点横坐标仍在源平台范围内：这是同平台移动，不生成跨平台 TELEPORT 边。
        if not (src.x_min - _EPS <= x_land <= src.x_max + _EPS):
            if dst_band[0] - _EPS <= x_land <= dst_band[1] + _EPS:
                nearest_id: int | None = None
                nearest_dy = float("inf")
                for platform in mains:
                    band = _safe_band(platform, params)
                    if band is None or not (band[0] - _EPS <= x_land <= band[1] + _EPS):
                        continue
                    dy = abs(platform.surface_y_at(x_land) - y0)
                    if dy <= snap + _EPS and dy < nearest_dy - _EPS:
                        nearest_id, nearest_dy = platform.plat_id, dy
                if nearest_id == dst.plat_id:
                    ok = True
        if ok:
            current.append((x, x_land))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return _best_teleport_edge(runs, src, dst, params)


def _teleport_vertical_edge(
    src: CompiledPlatform,
    dst: CompiledPlatform,
    direction: int,
    mains: Sequence[CompiledPlatform],
    params: CompilerParams,
) -> CompiledEdge | None:
    """垂直瞬移（固定距离、可穿过平台）：向上/下移动 ``reach`` 后，落到落点一侧
    最近的真实主平台。``direction=-1`` 向上、``+1`` 向下。"""
    reach = (
        float(params.teleport_vertical_up_dist_px)
        if direction < 0
        else float(params.teleport_vertical_down_dist_px)
    )
    if reach <= 0:
        return None
    if direction < 0 and dst.y_min >= src.y_max - _EPS:
        return None
    if direction > 0 and dst.y_max <= src.y_min + _EPS:
        return None
    src_band = _safe_band(src, params)
    dst_band = _safe_band(dst, params)
    if src_band is None or dst_band is None:
        return None
    low = max(src_band[0], dst_band[0])
    high = min(src_band[1], dst_band[1])
    if low > high + _EPS:
        return None
    samples = _sample_points(low, high, params.jump_scan_step_px)
    snap = float(params.teleport_vertical_land_snap_px)
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for x in samples:
        y0 = src.surface_y_at(x)
        target_y = y0 - reach if direction < 0 else y0 + reach
        best_id: int | None = None
        best_gap = float("inf")
        for platform in mains:
            band = _safe_band(platform, params)
            if band is None or not (band[0] - _EPS <= x <= band[1] + _EPS):
                continue
            sy = platform.surface_y_at(x)
            if direction < 0:
                if not (sy < y0 - _EPS):
                    continue
            else:
                if not (sy > y0 + _EPS):
                    continue
            gap = abs(sy - target_y)
            if gap <= snap + _EPS and gap < best_gap - _EPS:
                best_id, best_gap = platform.plat_id, gap
        if best_id == dst.plat_id:
            current.append((x, x))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return _best_teleport_edge(runs, src, dst, params)


def _teleport_edges(
    mains: Sequence[CompiledPlatform], params: CompilerParams
) -> list[CompiledEdge]:
    """跨平台 TELEPORT 并行边：只在 teleport_enabled 时生成，不删任何原有边。"""
    if not params.teleport_enabled:
        return []
    edges: list[CompiledEdge] = []
    for src in mains:
        for dst in mains:
            if src.plat_id == dst.plat_id:
                continue
            for direction in (1, -1):
                edge = _teleport_horizontal_edge(src, dst, direction, mains, params)
                if edge is not None:
                    edges.append(edge)
            if params.teleport_vertical_enabled:
                for direction in (-1, 1):
                    edge = _teleport_vertical_edge(src, dst, direction, mains, params)
                    if edge is not None:
                        edges.append(edge)
    return edges


def generate_edges(
    platforms: Sequence[CompiledPlatform],
    ropes: Sequence[CompiledRope],
    params: CompilerParams,
) -> list[CompiledEdge]:
    """在主平台之间生成六类有向边；装饰物不参与任何边。"""
    mains = [item for item in platforms if item.is_main]
    edges: list[CompiledEdge] = []
    for src in mains:
        for dst in mains:
            if src.plat_id == dst.plat_id or not _pair_viable(src, dst, params):
                continue
            for direction in (1, -1):
                edges.extend(_jump_edges(src, dst, direction, mains, params))
                edges.extend(_walk_drop_edges(src, dst, direction, mains, params))
        edges.extend(_down_jump_edges(src, mains, params))
    edges.extend(_rope_edges(mains, ropes, params))
    edges.extend(_rope_chain_edges(mains, ropes, params))
    edges.extend(_teleport_edges(mains, params))
    return edges


# ---------------------------------------------------------------------------
# 编译入口与落盘
# ---------------------------------------------------------------------------


def compile_map(
    payload: dict,
    params: CompilerParams,
    map_id: int | None = None,
    signature: str = "",
) -> CompiledMap:
    """由地图原始数据编译出节点 + 边。"""
    platforms = build_platforms(payload, params)
    ropes = build_ropes(payload, params)
    platforms = classify_platforms(platforms, ropes, params)
    edges = generate_edges(platforms, ropes, params)
    resolved_id = int(map_id if map_id is not None else payload.get("map_id", payload.get("id", 0)) or 0)
    return CompiledMap(
        map_id=resolved_id,
        map_name=str(payload.get("name", "")),
        platforms=tuple(platforms),
        ropes=tuple(ropes),
        edges=tuple(edges),
        params=params.as_dict(),
        signature=signature,
    )


def compute_signature(map_path: Path | str, params: CompilerParams) -> str:
    """编译产物有效性指纹。

    组成（任一变化即视为过期）：
    - 地图源文件 ``mtime_ns`` + ``size``（蓝图 T3.2 的「地图 JSON 修改时间」）；
    - **全部**编译参数：``CompilerParams`` 的每个 dataclass 字段
      （gravity / jump_vy0 / max_fall_speed / walk_speed / speed_pct / push_accel 等物理量，
      合并缝隙 / 高度容差 / 绳梯容差等平台身份参数，以及 compiler 段全部边判据阈值）；
    - ``COMPILER_VERSION`` 与 ``SCHEMA_VERSION``（代码或格式一变，旧产物立即失效）。
    """
    path = Path(map_path)
    try:
        stat = path.stat()
        source = {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    except OSError:
        source = {"mtime_ns": 0, "size": 0}
    payload = {
        "source": source,
        "params": params.as_dict(),
        "compiler_version": COMPILER_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compile_map_file(
    map_id: int,
    params: CompilerParams,
    map_root: Path | str | None = None,
    signature: str | None = None,
) -> CompiledMap:
    base = Path(map_root) if map_root is not None else DEFAULT_MAP_ROOT
    path = base / f"{int(map_id)}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if signature is None:
        signature = compute_signature(path, params)
    return compile_map(payload, params, int(map_id), signature=signature)


def save_compiled(compiled: CompiledMap, root: Path | str | None = None) -> Path:
    """原子写（临时文件 + os.replace），杜绝半个 JSON。"""
    base = Path(root) if root is not None else DEFAULT_COMPILED_ROOT
    base.mkdir(parents=True, exist_ok=True)
    target = base / f"{compiled.map_id}.json"
    temporary = base / f".{compiled.map_id}.json.tmp"
    temporary.write_text(
        json.dumps(compiled.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, target)
    return target


def load_compiled(path: Path | str) -> CompiledMap:
    return CompiledMap.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T3.1 离线地图编译器")
    parser.add_argument("--map-id", type=int, default=None, help="只编译一张图")
    parser.add_argument("--all", action="store_true", help="编译 map-root 下全部地图")
    parser.add_argument("--map-root", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--physics-profile", default=None)
    parser.add_argument("--platform-profile", default=None)
    parser.add_argument("--no-write", action="store_true", help="只打印统计，不落盘")
    args = parser.parse_args(argv)

    params = load_compiler_params(args.physics_profile, args.platform_profile)
    map_root = Path(args.map_root) if args.map_root else DEFAULT_MAP_ROOT
    out_root = Path(args.out_root) if args.out_root else DEFAULT_COMPILED_ROOT
    if args.all:
        ids = sorted(int(path.stem) for path in map_root.glob("*.json") if path.stem.lstrip("-").isdigit())
    elif args.map_id is not None:
        ids = [int(args.map_id)]
    else:
        parser.error("必须给 --map-id 或 --all")
        return 2

    failures = 0
    for map_id in ids:
        try:
            compiled = compile_map_file(map_id, params, map_root)
            stats = compiled.stats()
            if not args.no_write:
                save_compiled(compiled, out_root)
            print(
                f"[OK] {map_id} {compiled.map_name}: main={stats['main']} decor={stats['decor']}"
                f" ropes={stats['ropes']} edges={stats['edges']} {stats['by_action']}"
                f" components={stats['components']} largest={stats['largest_component']}"
                f" isolated={stats['isolated']}"
            )
        except Exception as exc:  # 单张图失败不影响其余图
            failures += 1
            print(f"[FAIL] {map_id}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
