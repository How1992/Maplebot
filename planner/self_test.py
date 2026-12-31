"""T3.1 离线地图编译器单元测试：不依赖游戏实机、不依赖截图与硬件。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m planner.self_test
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile

from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import RouteStep
from planner.map_compiler import (
    ACTION_CLIMB,
    ACTION_CLIMB_DOWN,
    ACTION_DOWN_JUMP,
    ACTION_DROP,
    ACTION_JUMP,
    ACTION_ROPE_GRAB,
    ACTION_TELEPORT,
    ACTION_WALK,
    DEFAULT_MAP_ROOT,
    ROLE_DECOR,
    ROLE_MAIN,
    CompiledMap,
    CompiledRope,
    _blockers,
    _first_crossing,
    _earliest_y_in_window,
    _grab_candidates,
    _jump_land_window,
    _land_margin,
    _rope_x_time_window,
    _sample_points,
    _trajectory,
    build_platforms,
    build_ropes,
    compile_map,
    compile_map_file,
    fall_time,
    horizontal_reach,
    horizontal_time,
    jump_air_time,
    load_compiler_params,
)

# planner 核心禁止依赖的模块：截图 / 硬件 IO / 其他层。
_FORBIDDEN_IMPORTS = {
    "input",
    "perception",
    "brain",
    "motion",
    "cv2",
    "numpy",
    "ctypes",
    "serial",
    "PySide6",
    "windows_capture",
}
# 编译核心额外禁止依赖第 2 层（plat_id 对齐靠自检校验，不靠运行时耦合）。
_CORE_FORBIDDEN_IMPORTS = _FORBIDDEN_IMPORTS | {"world"}

_REAL_MAPS = (104040000, 100000000, 920011000)


def _fh(x1: float, y1: float, x2: float, y2: float) -> dict:
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _payload(footholds: list[dict], ladders: list[dict] | None = None) -> dict:
    return {
        "map_id": 1,
        "name": "synthetic",
        "footholds": footholds,
        "ladders": list(ladders or ()),
    }


def _params(**overrides):
    """合成用例固定一套基准物理。

    实机 T2.4 标定会改写 ``physics_profile.json`` 的 walk_speed / gravity /
    jump_vy0 / obs_lag；几何用例的间距是按基准物理写的，不能跟着标定值漂移。
    """
    base = replace(
        load_compiler_params(),
        walk_speed=134.4,
        speed_pct=100.0,
        gravity=2020.0,
        jump_vy0=-564.0,
        obs_lag=0.182,
        # 传统合成用例默认不叠加可选位移边；瞬移用例显式打开几何参数。
        teleport_enabled=False,
        teleport_horizontal_dist_px=0.0,
        teleport_vertical_enabled=False,
        teleport_edge_penalty_px=0.0,
    )
    return replace(base, **overrides)


def _edges(cm: CompiledMap, action: str, src: int | None = None, dst: int | None = None):
    return [
        edge
        for edge in cm.edges
        if edge.action == action
        and (src is None or edge.src_plat_id == src)
        and (dst is None or edge.dst_plat_id == dst)
    ]


def _pid(compiled: CompiledMap, x: float, y: float) -> int:
    """按几何位置取 plat_id（ID 按 y 排序，不能在用例里写死）。"""
    for item in compiled.platforms:
        if item.x_min - 1e-6 <= x <= item.x_max + 1e-6 and abs(item.surface_y_at(x) - y) < 1e-6:
            return item.plat_id
    raise AssertionError(f"找不到平台 x={x} y={y}")


def merge_semantics() -> str:
    payload = _payload(
        [
            _fh(0, 100, 100, 100),  # 与下一条同高相邻 → 合并
            _fh(100, 100, 200, 100),
            _fh(250, 100, 300, 100),  # 缝隙 50 > merge_gap → 独立平台
            _fh(300, 100, 300, 200),  # 垂直侧墙 → 跳过
            _fh(400, 160, 500, 160),  # 高度不同 → 独立平台
        ]
    )
    platforms = build_platforms(payload, load_compiler_params())
    if len(platforms) != 3:
        raise AssertionError(f"应得到 3 个平台，实际 {len(platforms)}")
    first = platforms[0]
    if (first.x_min, first.x_max, first.y_min, len(first.segments)) != (0.0, 200.0, 100.0, 2):
        raise AssertionError(f"同高相邻 foothold 未正确合并: {first}")
    if [item.plat_id for item in platforms] != [0, 1, 2]:
        raise AssertionError("plat_id 未按 (y_min, x_min) 稳定编号")
    if platforms[2].y_min != 160.0 or platforms[1].x_min != 250.0:
        raise AssertionError("平台排序或范围错误")
    return "同高相邻合并=2 段、缝隙 50 独立、侧墙跳过、ID 稳定"


def decor_removal() -> str:
    payload = _payload(
        [
            _fh(0, 300, 800, 300),  # 主地面
            _fh(200, 250, 250, 250),  # 孤立矮台 → 剔除
            _fh(400, 250, 450, 250),  # 有绳梯连接 → 保留
            _fh(600, 250, 650, 250),  # 上方有平台 → 保留
            _fh(600, 190, 700, 190),
            _fh(900, 100, 950, 100),  # 下方无主地面 → 保留
        ],
        ladders=[{"x": 425, "y1": 150, "y2": 260, "l": 1}],
    )
    params = load_compiler_params()
    platforms = build_platforms(payload, params)
    ropes = build_ropes(payload, params)
    from planner.map_compiler import classify_platforms

    classified = {item.plat_id: item for item in classify_platforms(platforms, ropes, params)}
    decor = [item for item in classified.values() if item.role == ROLE_DECOR]
    if len(decor) != 1:
        raise AssertionError(f"应只剔除 1 个装饰物，实际 {[item.plat_id for item in decor]}")
    if decor[0].width >= params.min_main_width_px or decor[0].decor_reason != "narrow_isolated_over_ground":
        raise AssertionError(f"装饰物判据不符: {decor[0]}")
    if not decor[0].decor_reason:
        raise AssertionError("装饰物必须带剔除原因")
    kept = sorted(item.plat_id for item in classified.values() if item.role == ROLE_MAIN)
    if len(kept) != 5:
        raise AssertionError(f"应保留 5 个主平台，实际 {kept}")
    # 装饰物保留 ID（不重排），且不参与任何边。
    cm = compile_map(payload, params)
    if any(
        edge.src_plat_id == decor[0].plat_id or edge.dst_plat_id == decor[0].plat_id
        for edge in cm.edges
    ):
        raise AssertionError("装饰物不应参与任何边")
    return f"剔除 1 个孤立矮台（保留 plat_id={decor[0].plat_id}），其余 5 个主平台保留"


def walk_and_drop_edges() -> str:
    params = load_compiler_params()
    # 场景一：中间层截断 → 只连最近落台。
    blocked = compile_map(
        _payload(
            [
                _fh(0, 100, 200, 100),
                _fh(180, 120, 500, 120),  # ΔY=20 小台阶
                _fh(0, 200, 600, 200),  # 更深的落台，应被中层截断
            ]
        ),
        params,
    )
    if not _edges(blocked, ACTION_WALK, 0, 1):
        raise AssertionError("小台阶下行应生成 WALK 边")
    if _edges(blocked, ACTION_DROP, 0, 2):
        raise AssertionError("被中层平台截断的深层下跳必须删边")
    # 场景二：无中层 → 生成 DROP，且带固定惩罚。
    free = compile_map(
        _payload([_fh(0, 100, 200, 100), _fh(0, 200, 600, 200)]),
        params,
    )
    drops = _edges(free, ACTION_DROP, 0, 1)
    if len(drops) != 1:
        raise AssertionError(f"应生成 1 条 DROP 边，实际 {len(drops)}")
    drop = drops[0]
    if drop.cost < params.drop_penalty_px:
        raise AssertionError(f"DROP 未带固定惩罚: {drop.cost}")
    if drop.is_static:
        raise AssertionError("走出边缘下落是惯性边")
    if not (0.0 <= drop.land_x_range[0] <= drop.land_x_range[1] <= 600.0):
        raise AssertionError(f"落点区间越界: {drop.land_x_range}")
    if not (drop.takeoff_range[0] >= 0.0 and drop.takeoff_range[1] <= 200.0):
        raise AssertionError(f"起跳区间越界: {drop.takeoff_range}")
    return (
        f"WALK 小台阶=1 条；DROP 被截断删边；无中层时 DROP 代价 {drop.cost:.1f}"
        f"（含惩罚 {params.drop_penalty_px:g}）"
    )


def jump_edges() -> str:
    params = _params()
    flat = compile_map(
        _payload([_fh(0, 100, 200, 100), _fh(224, 100, 500, 100)]),
        params,
    )
    src = _pid(flat, 100, 100)
    dst = _pid(flat, 400, 100)
    jumps = _edges(flat, ACTION_JUMP, src, dst)
    if len(jumps) != 1:
        raise AssertionError(f"平跳应生成 1 条边，实际 {len(jumps)}")
    jump = jumps[0]
    if jump.is_static:
        raise AssertionError("助跑惯性跳可行时应优先生成惯性边（实测惯性水平容错更高）")
    if abs(jump.cost - (jump.launch_span + params.jump_penalty_px)) > 1e-6:
        raise AssertionError(f"JUMP 代价应为水平距离 + 固定惩罚: {jump.cost}")
    if not (20.0 <= jump.takeoff_range[0] <= jump.takeoff_range[1] <= 180.0):
        raise AssertionError(f"起跳区间未按边缘冗余收缩: {jump.takeoff_range}")
    land_bound = _jump_land_window(flat.platform(jump.dst_plat_id), 1, params)
    if land_bound is None or not (
        land_bound[0] - 1e-6
        <= jump.land_x_range[0]
        <= jump.land_x_range[1]
        <= land_bound[1] + 1e-6
    ):
        raise AssertionError(f"落点区间未按安全边距收缩: {jump.land_x_range} 安全窗={land_bound}")

    up = compile_map(
        _payload([_fh(0, 200, 300, 200), _fh(100, 150, 200, 150), _fh(100, 120, 200, 120)]),
        params,
    )
    low = _pid(up, 150, 200)
    mid = _pid(up, 150, 150)
    high = _pid(up, 150, 120)
    if not _edges(up, ACTION_JUMP, low, mid):
        raise AssertionError("上跳 50px 应生成 JUMP 边")
    if _edges(up, ACTION_JUMP, low, high):
        raise AssertionError(f"上跳 80px 超过最高点 {params.max_rise_px:.1f}px，不应生成边")
    return (
        f"平跳惯性边 takeoff={tuple(round(v) for v in jump.takeoff_range)}"
        f" land={tuple(round(v) for v in jump.land_x_range)}；"
        f"上跳 50px 可行 / 80px 拒绝（max_rise={params.max_rise_px:.1f}）"
    )


def _jump_crosses_source(compiled, edge, params) -> bool:
    """普通跳跃的下落段是否穿过源平台（穿模假边判定）。"""
    seconds = jump_air_time(float(edge.dst_y - edge.src_y), params)
    if seconds is None:
        return False
    direction = 1 if edge.dst_x > edge.src_x else -1
    path = _trajectory(
        edge.src_x, edge.src_y, direction, seconds, params, bool(edge.is_static), True
    )
    xs = [point[0] for point in path]
    ys = [point[1] for point in path]
    blockers = _blockers(
        compiled.platforms, (edge.dst_plat_id,), min(xs), max(xs), min(ys), max(ys)
    )
    hit = _first_crossing(path, blockers, params.arc_block_tolerance_px)
    return hit is not None and hit[1].plat_id == edge.src_plat_id


def jump_source_collision() -> str:
    params = load_compiler_params()
    # 上平台很宽、正下方一块更宽的下平台：
    # 平台中部起跳会落回自身台面 → 必须删边；只有靠近边缘、下落段已越过
    # 源平台边缘的 JUMP 才允许保留。
    payload = _payload([_fh(0, 0, 1000, 0), _fh(-100, 100, 1100, 100)])
    compiled = compile_map(payload, params)
    upper = _pid(compiled, 500, 0)
    lower = _pid(compiled, 500, 100)
    jumps = _edges(compiled, ACTION_JUMP, upper, lower)
    upper_platform = compiled.platform(upper)
    for edge in jumps:
        if _jump_crosses_source(compiled, edge, params):
            raise AssertionError(f"平台中部下跳穿模边仍存在: {edge}")
        if min(edge.src_x - upper_platform.x_min, upper_platform.x_max - edge.src_x) > 150:
            raise AssertionError(f"平台中部不应生成向下 JUMP: {edge}")
    if not _edges(compiled, ACTION_DROP, upper, lower):
        raise AssertionError("走出边缘的自然下落边不应被误删")

    checked = 0
    for map_id in _REAL_MAPS:
        real = compile_map_file(map_id, params)
        for edge in real.edges:
            if edge.action != ACTION_JUMP or edge.dst_y <= edge.src_y:
                continue
            checked += 1
            if _jump_crosses_source(real, edge, params):
                raise AssertionError(
                    f"{map_id}: 下跳穿过源平台 P{edge.src_plat_id}->P{edge.dst_plat_id}"
                )
    return (
        f"合成图中部下跳=0、边缘 DROP 保留；真实图 {len(_REAL_MAPS)} 张"
        f"下跳穿模=0（检查 {checked} 条向下 JUMP）"
    )


def rope_analytic_kinematics() -> str:
    """跳抓绳解析解：水平分段位移可逆，抵达绳轴时间窗与抓绳高度窗判定一致。"""
    params = load_compiler_params()
    for distance in (0.0, 10.0, 29.3, 40.0, 80.0, 200.0):
        for from_rest in (True, False):
            t = horizontal_time(distance, params, from_rest)
            got = horizontal_reach(t, params, from_rest)
            if abs(got - distance) > 1e-4:
                raise AssertionError(
                    f"horizontal_time 反解不一致 d={distance} rest={from_rest}: {got}"
                )
    span = _rope_x_time_window(100.0, 160.0, 1, params.rope_x_tolerance_px, params, True)
    if span is None or not (0.0 < span[0] < span[1]):
        raise AssertionError(f"应得到正向的绳轴容差时间窗，实际 {span}")
    # 台面在绳窗下方（y=300 > 260）：上升段首次进入绳窗应命中 y_high=260。
    hit = _earliest_y_in_window(300.0, 0.0, 0.8, 220.0, 260.0, params, True)
    if hit is None or abs(hit[1] - 260.0) > 1e-6:
        raise AssertionError(f"上升进入绳窗应命中 y_high=260，实际 {hit}")
    # 台面在绳窗上方：下降段首次落入绳窗应命中 y_low=220。
    hit_down = _earliest_y_in_window(120.0, 0.0, 1.2, 220.0, 260.0, params, True)
    if hit_down is None or abs(hit_down[1] - 220.0) > 1e-6:
        raise AssertionError(f"下降进入绳窗应命中 y_low=220，实际 {hit_down}")
    return f"水平反解互逆（6 距离×2 起步）；绳轴时间窗={tuple(round(v, 3) for v in span)}；高低窗进入高度精确"


def rope_edges() -> str:
    params = load_compiler_params()
    anchored = compile_map(
        _payload(
            [_fh(0, 300, 400, 300), _fh(0, 100, 400, 100)],
            ladders=[{"x": 200, "y1": 100, "y2": 300, "l": 1}],
        ),
        params,
    )
    bottom = _pid(anchored, 200, 300)
    top = _pid(anchored, 200, 100)
    climbs = _edges(anchored, ACTION_CLIMB)
    downs = _edges(anchored, ACTION_CLIMB_DOWN)
    if len(climbs) != 1 or climbs[0].src_plat_id != bottom or climbs[0].dst_plat_id != top:
        raise AssertionError(f"两端锚定应生成 1 条上行 CLIMB: {climbs}")
    if len(downs) != 1 or downs[0].src_plat_id != top or downs[0].dst_plat_id != bottom:
        raise AssertionError(f"两端锚定应生成 1 条下行 CLIMB_DOWN: {downs}")
    if downs[0].rope_id != 0 or not downs[0].is_static:
        raise AssertionError(f"CLIMB_DOWN 必须带 rope_id 且为静态边: {downs[0]}")

    hanging = compile_map(
        _payload(
            [_fh(0, 300, 400, 300), _fh(0, 100, 400, 100)],
            ladders=[{"x": 200, "y1": 100, "y2": 230, "l": 0}],
        ),
        params,
    )
    ground = _pid(hanging, 200, 300)
    upper = _pid(hanging, 200, 100)
    grabs = _edges(hanging, ACTION_ROPE_GRAB)
    if not grabs:
        raise AssertionError("绳底悬空时应生成空中扫抓 ROPE_GRAB")
    if any(edge.rope_id != 0 for edge in grabs):
        raise AssertionError("ROPE_GRAB 必须带 rope_id")
    if not _edges(hanging, ACTION_CLIMB_DOWN, upper, ground):
        raise AssertionError("绳底悬空时应生成「爬到绳底再松手」的 CLIMB_DOWN")
    if _edges(hanging, ACTION_CLIMB):
        raise AssertionError("绳底悬空时不应生成上行 CLIMB")

    # 低绳：绳底悬在台面上方 20px（伸手可及），按上就能抓，不需要跳。
    low = compile_map(
        _payload(
            [_fh(0, 300, 400, 300), _fh(0, 100, 400, 100)],
            ladders=[{"x": 200, "y1": 100, "y2": 280, "l": 0}],
        ),
        params,
    )
    low_ground = _pid(low, 200, 300)
    low_upper = _pid(low, 200, 100)
    if not _edges(low, ACTION_CLIMB, low_ground, low_upper):
        raise AssertionError("绳底悬在伸手高度内时应生成上行 CLIMB（原地按上）")
    low_grabs = _edges(low, ACTION_ROPE_GRAB, low_ground)
    if not low_grabs:
        raise AssertionError("低绳除原地 CLIMB 外应同时生成惯性斜跳抓绳选项（跳抓绳身中上段）")
    return (
        f"两端锚定：CLIMB/CLIMB_DOWN 各 1；绳底悬空：ROPE_GRAB={len(grabs)}"
        f"、下行改走松手落台；低绳（悬空 20px）：原地 CLIMB + 惯性抓绳={len(low_grabs)}"
    )


def params_driven() -> str:
    base = _params()
    payload = _payload([_fh(0, 100, 200, 100), _fh(230, 100, 500, 100)])
    default = _edges(compile_map(payload, base), ACTION_JUMP)[0]
    heavier = _edges(compile_map(payload, _params(jump_penalty_px=400.0)), ACTION_JUMP)[0]
    if abs((heavier.cost - default.cost) - 220.0) > 1e-6:
        raise AssertionError(f"惩罚未从配置读取: {default.cost} -> {heavier.cost}")

    with tempfile.TemporaryDirectory() as folder:
        broken = Path(folder) / "physics.json"
        profile = json.loads(
            (Path(__file__).resolve().parent.parent / "config" / "physics_profile.json").read_text(
                encoding="utf-8"
            )
        )
        profile.pop("compiler")
        broken.write_text(json.dumps(profile), encoding="utf-8")
        try:
            load_compiler_params(broken)
        except ValueError as exc:
            if "compiler" not in str(exc):
                raise AssertionError(f"缺 compiler 段应报错并点名: {exc}") from exc
        else:
            raise AssertionError("缺 compiler 段必须报错，不得兜底默认值")
    return f"JUMP 代价随 jump_penalty_px 变化（{default.cost:.1f} -> {heavier.cost:.1f}），缺字段直接报错"


def physics_driven() -> str:
    payload = _payload([_fh(0, 100, 200, 100), _fh(230, 100, 500, 100)])
    fast = compile_map(payload, _params())
    slow = compile_map(payload, _params(walk_speed=40.0))
    src = _pid(fast, 100, 100)
    dst = _pid(fast, 400, 100)
    if not _edges(fast, ACTION_JUMP, src, dst):
        raise AssertionError("默认移速下应能跳过 30px 缝隙")
    if _edges(slow, ACTION_JUMP, src, dst):
        raise AssertionError("移速降到 40px/s 后不应再能跳过该缝隙")
    heavy = compile_map(
        _payload([_fh(0, 200, 300, 200), _fh(100, 150, 200, 150)]),
        _params(gravity=6000.0),
    )
    low = _pid(heavy, 150, 200)
    high = _pid(heavy, 150, 150)
    if _edges(heavy, ACTION_JUMP, low, high):
        raise AssertionError("重力加大后最高点降低，不应还能上跳 50px")
    return "移速 / 重力改变后边集合随之变化（射程与最高点均由配置推导）"


def json_roundtrip() -> str:
    compiled = compile_map(
        _payload(
            [_fh(0, 300, 400, 300), _fh(0, 100, 400, 100), _fh(200, 250, 250, 250)],
            ladders=[{"x": 200, "y1": 100, "y2": 250, "l": 0}],
        ),
        load_compiler_params(),
    )
    restored = CompiledMap.from_dict(json.loads(json.dumps(compiled.to_dict(), ensure_ascii=False)))
    if restored.to_dict() != compiled.to_dict():
        raise AssertionError("编译产物 JSON 往返后不一致")
    steps = restored.route_steps()
    if not steps or not all(isinstance(step, RouteStep) for step in steps):
        raise AssertionError("边必须能无损转成 contracts.RouteStep")
    sample = steps[0]
    edge = restored.edges[0]
    if (
        sample.action != edge.action
        or sample.src_plat_id != edge.src_plat_id
        or sample.dst_plat_id != edge.dst_plat_id
        or sample.takeoff_range != edge.takeoff_range
        or sample.land_x_range != edge.land_x_range
        or sample.launch_span != edge.launch_span
        or sample.rope_id != edge.rope_id
        or sample.is_static != edge.is_static
        or sample.cost != edge.cost
    ):
        raise AssertionError("RouteStep 字段映射与编译边不一致")
    try:
        CompiledMap.from_dict({**compiled.to_dict(), "schema_version": 999})
    except ValueError:
        pass
    else:
        raise AssertionError("schema 版本不符必须报错")
    return f"JSON 往返一致，{len(steps)} 条边无损映射 RouteStep，schema 版本受检"


def plat_id_parity() -> str:
    """编译产物 plat_id 必须与第 2 层 PlatformMap 逐条一致（否则运行时对不上）。

    全量扫描 ``data/maps`` 下所有有 foothold 的地图（约 576 张，12s 内跑完）。
    """
    from world.platform import PlatformMap, load_platform_profile

    profile = load_platform_profile()
    params = load_compiler_params()
    checked = 0
    skipped = 0
    total_platforms = 0
    for path in sorted(DEFAULT_MAP_ROOT.glob("*.json")):
        map_id = path.stem
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not payload.get("footholds"):
            skipped += 1
            continue
        expected = PlatformMap.from_map_payload(
            payload,
            profile["foothold_merge_gap_px"],
            profile["foothold_merge_dy_px"],
            profile["min_foothold_width_px"],
        )
        platforms = build_platforms(payload, params)
        if len(platforms) != len(expected.platforms):
            raise AssertionError(f"{map_id}: 平台数量不一致 {len(platforms)} vs {len(expected.platforms)}")
        for mine, theirs in zip(platforms, expected.platforms):
            if (
                mine.plat_id != theirs.plat_id
                or mine.segments != theirs.segments
                or (mine.x_min, mine.x_max, mine.y_min, mine.y_max)
                != (theirs.x_min, theirs.x_max, theirs.y_min, theirs.y_max)
            ):
                raise AssertionError(f"{map_id}: plat_id={mine.plat_id} 与第 2 层不一致")
        ropes = build_ropes(payload, params)
        if len(ropes) != len(expected.ropes):
            raise AssertionError(f"{map_id}: 绳梯数量不一致")
        for mine, theirs in zip(ropes, expected.ropes):
            if (mine.rope_id, mine.x, mine.y_top, mine.y_bottom) != (
                theirs.rope_id,
                theirs.x,
                theirs.y_top,
                theirs.y_bottom,
            ):
                raise AssertionError(f"{map_id}: rope_id={mine.rope_id} 与第 2 层不一致")
        checked += 1
        total_platforms += len(platforms)
    return (
        f"全量 {checked} 张地图（跳过 {skipped} 张无 foothold）、"
        f"{total_platforms} 个平台与第 2 层 PlatformMap 完全对齐"
    )


def planner_imports() -> tuple:
    from planner.path_planner import PathPlanner, load_planner_params

    return PathPlanner, load_planner_params


def _state(x: float, y: float, plat_id: int | None = None, rope_id: int | None = None):
    from contracts import WorldState

    return WorldState(
        wx=x, wy=y, vx=0.0, vy=0.0, eff_x=x, plat_id=plat_id, rope_id=rope_id
    )


def planner_y_gate() -> str:
    """plat_id 为空 / decor 时严禁跨层吸到头顶平台。"""
    PathPlanner, _ = planner_imports()
    params = load_compiler_params()
    # 两层同 x 范围，上层 y=100、下层 y=300，中间无连接边。
    payload = _payload([_fh(0, 100, 400, 100), _fh(0, 300, 400, 300)])
    compiled = compile_map(payload, params)
    upper = _pid(compiled, 200, 100)
    lower = _pid(compiled, 200, 300)
    planner = PathPlanner(compiled)

    # plat_id 为空、站立 y 贴近下层：必须投影到下层，不能吸到头顶上层。
    projected = planner.project(200.0, 300.0, None)
    if projected is None or projected[0] != lower:
        raise AssertionError(f"plat_id=None 时应投影到下层 P{lower}，实际 {projected}")

    # 明确归到上层时尊重归属（不因 y 门禁被拒绝）。
    projected = planner.project(200.0, 100.0, upper)
    if projected is None or projected[0] != upper:
        raise AssertionError(f"plat_id 有效时应直接采用，实际 {projected}")

    # 站在半空（离两层都 > 门禁）：必须返回不可达，而不是硬吸一层。
    if planner.project(200.0, 180.0, None) is not None:
        raise AssertionError("离两层都超出 y 门禁时必须判不可达")

    # decor 平台等价于「未知」：同样只按 Y 门禁吸附。
    decor_payload = _payload(
        [_fh(0, 300, 800, 300), _fh(200, 250, 250, 250)]
    )
    decor_map = compile_map(decor_payload, params)
    decor = [item for item in decor_map.decor_platforms()]
    if not decor:
        raise AssertionError("用例应产生 1 个 decor 平台")
    ground = _pid(decor_map, 100, 300)
    projected = PathPlanner(decor_map).project(225.0, 300.0, decor[0].plat_id)
    if projected is None or projected[0] != ground:
        raise AssertionError(f"decor 起点应退化为按 Y 门禁投影到地面 P{ground}，实际 {projected}")

    # 站在 decor 上、目标也是头顶平台时，不能直接起跳（decor 无任何边）。
    plan = PathPlanner(decor_map).plan(_state(225.0, 300.0, decor[0].plat_id), (225.0, 250.0))
    if any(step.src_plat_id == decor[0].plat_id for step in plan.steps):
        raise AssertionError("decor 平台不得作为任何步骤的起点")
    return f"y_gate 生效：上层 P{upper}/下层 P{lower} 不串层，decor 起点退化为地面 P{ground}"


def planner_basic_path() -> str:
    """同一平台直达 / 跨平台跳跃 / 不可达三种情况。"""
    PathPlanner, _ = planner_imports()
    params = _params()
    payload = _payload(
        [
            _fh(0, 300, 400, 300),
            _fh(430, 300, 800, 300),
            _fh(0, 100, 200, 100),
        ]
    )
    compiled = compile_map(payload, params)
    left = _pid(compiled, 200, 300)
    right = _pid(compiled, 600, 300)
    planner = PathPlanner(compiled)

    plan = planner.plan(_state(100.0, 300.0, left), (300.0, 300.0))
    if len(plan.steps) != 1 or plan.steps[0].action != ACTION_WALK or plan.steps[0].dst_x != 300.0:
        raise AssertionError(f"同平台应只给一条 WALK，实际 {[(s.action, s.dst_x) for s in plan.steps]}")

    # 已经站在目标点上：仍要给一条 WALK（空 steps 只代表不可达）。
    plan = planner.plan(_state(300.0, 300.0, left), (300.0, 300.0))
    if len(plan.steps) != 1 or planner.stats().get("reason") != "at_target":
        raise AssertionError(f"已到达应给零距离 WALK 且标记 at_target，实际 {plan.steps}")

    plan = planner.plan(_state(380.0, 300.0, left), (600.0, 300.0))
    if not plan.steps or plan.steps[0].action != ACTION_JUMP:
        raise AssertionError(f"跨平台应给出 JUMP 起手，实际 {[s.action for s in plan.steps]}")
    if plan.steps[0].src_plat_id != left or plan.steps[-1].dst_plat_id != right:
        raise AssertionError("路径端点与平台不符")

    empty = planner.plan(_state(100.0, 300.0, left), (5000.0, -9000.0))
    if empty.steps:
        raise AssertionError("超远目标应判不可达并返回空路线")
    return f"同平台=1 条 WALK；跨平台起手 {plan.steps[0].action}；超远目标返回空"


def planner_rope_mid() -> str:
    """挂绳中段同时搜上行/下行，取代价更小者。"""
    PathPlanner, _ = planner_imports()
    params = load_compiler_params()
    payload = _payload(
        [_fh(0, 400, 600, 400), _fh(0, 100, 600, 100)],
        ladders=[{"x": 300, "y1": 100, "y2": 400, "l": 1}],
    )
    compiled = compile_map(payload, params)
    bottom = _pid(compiled, 300, 400)
    top = _pid(compiled, 300, 100)
    planner = PathPlanner(compiled)

    # 绳中偏上（y=150）：去顶部平台应选上爬（代价 50）。
    plan = planner.plan(_state(300.0, 150.0, None, rope_id=0), (300.0, 100.0), top)
    if not plan.steps or plan.steps[0].action != ACTION_CLIMB:
        raise AssertionError(f"偏上时应先 CLIMB，实际 {[s.action for s in plan.steps]}")
    if abs(plan.steps[0].dst_y - 100.0) > 1e-6:
        raise AssertionError("CLIMB 首步落点应是顶锚点")

    # 绳中偏下（y=350）：去顶部平台仍要向上，但去底部平台应选下爬。
    plan = planner.plan(_state(300.0, 350.0, None, rope_id=0), (300.0, 400.0), bottom)
    if not plan.steps or plan.steps[0].action != ACTION_CLIMB_DOWN:
        raise AssertionError(f"偏下且目标在底时应先 CLIMB_DOWN，实际 {[s.action for s in plan.steps]}")

    # 双出口都存在：两个方向的候选都在，且选了更近的一端。
    from planner.path_planner import PathPlanner as _P

    starts = _P(compiled)._starts(_state(300.0, 260.0, None, rope_id=0))
    if {item.plat_id for item in starts} != {top, bottom}:
        raise AssertionError(f"挂绳中段应同时给出上下两个出口，实际 {[i.plat_id for i in starts]}")
    nearest = min(starts, key=lambda item: item.cost).plat_id
    if nearest != bottom:
        raise AssertionError("y=260 时更近的出口应是底部平台")

    # 关键回归：经边到达目标时，首步的 CLIMB 前置步骤不能丢。
    plan = planner.plan(_state(300.0, 260.0, None, rope_id=0), (300.0, 400.0), bottom)
    actions = [step.action for step in plan.steps]
    if not actions or actions[0] not in {ACTION_CLIMB, ACTION_CLIMB_DOWN}:
        raise AssertionError(f"绳中起步首步必须是爬绳，实际 {actions}")
    return f"挂绳双出口 {sorted(i.plat_id for i in starts)}，近端=底部 P{bottom}，动作随方向切换"


def planner_rope_exit_tail() -> str:
    """挂绳起步且目标就在锚定平台：CLIMB 后必须补 WALK 尾步，否则爬完绳原地重规划。"""
    PathPlanner, _ = planner_imports()
    params = load_compiler_params()
    payload = _payload(
        [_fh(0, 400, 600, 400), _fh(0, 100, 600, 100)],
        ladders=[{"x": 300, "y1": 100, "y2": 400, "l": 1}],
    )
    compiled = compile_map(payload, params)
    bottom = _pid(compiled, 300, 400)
    top = _pid(compiled, 300, 100)
    planner = PathPlanner(compiled)

    up = planner.plan(_state(300.0, 150.0, None, rope_id=0), (500.0, 100.0), top)
    if [s.action for s in up.steps] != [ACTION_CLIMB, ACTION_WALK]:
        raise AssertionError(f"上爬出绳后应补 WALK 尾步，实际 {[s.action for s in up.steps]}")
    if up.steps[0].dst_plat_id != top or up.steps[1].src_plat_id != top:
        raise AssertionError(f"CLIMB 落点/WALK 平台错误: {up.steps}")
    if abs(up.steps[1].src_x - 300.0) > 1e-6 or abs(up.steps[1].dst_x - 500.0) > 1e-6:
        raise AssertionError(f"WALK 尾步应从绳轴 300 走到目标 500，实际 {up.steps[1]}")

    down = planner.plan(_state(300.0, 350.0, None, rope_id=0), (500.0, 400.0), bottom)
    if [s.action for s in down.steps] != [ACTION_CLIMB_DOWN, ACTION_WALK]:
        raise AssertionError(f"下爬出绳后应补 WALK 尾步，实际 {[s.action for s in down.steps]}")
    if down.steps[0].dst_plat_id != bottom or abs(down.steps[1].dst_x - 500.0) > 1e-6:
        raise AssertionError(f"下爬尾步错误: {down.steps}")
    return "挂绳→锚定平台目标：CLIMB/CLIMB_DOWN 后补 WALK 尾步(绳轴→目标)"


def planner_failure_penalty() -> str:
    """同一条边连续失败≥阈值后加权绕行；成功清零；换图清空。"""
    PathPlanner, _ = planner_imports()
    params = _params()
    # 两条并联路线：A→C 直达（短）与 A→B→C（长），失败后应绕行。
    payload = _payload(
        [
            _fh(0, 300, 200, 300),    # A
            _fh(230, 300, 390, 300),  # C（与 A 只隔 30px，可直达跳）
            _fh(0, 340, 400, 340),    # E 略低于 A/C，作为绕行中间层
        ]
    )
    compiled = compile_map(payload, params)
    a = _pid(compiled, 100, 300)
    c = _pid(compiled, 320, 300)
    # 用例里把惩罚放大，保证「绕行」一定比被惩罚的直达边便宜，判定才确定。
    from planner.path_planner import edge_key, load_planner_params as _load

    tuned = dict(_load())
    tuned["edge_fail_penalty_px"] = 500.0
    tuned["edge_fail_max_stack"] = 1.0
    planner = PathPlanner(compiled, tuned)

    direct = [e for e in compiled.edges if e.src_plat_id == a and e.dst_plat_id == c]
    if not direct:
        raise AssertionError("用例应存在 A→C 直达边")
    edge = min(direct, key=lambda item: item.cost)
    base = planner.plan(_state(100.0, 300.0, a), (320.0, 300.0), c)
    if not base.steps:
        raise AssertionError("基线应可达")
    base_route = [s.action for s in base.steps]

    from planner.path_planner import edge_key

    planner.note_failure(edge)
    if planner.penalties() != {edge_key(edge): 1}:
        raise AssertionError("失败计数未记录")

    threshold = int(planner._fail_threshold)  # noqa: SLF001
    for _ in range(threshold - 1):
        planner.note_failure(edge)
    penalized = planner.plan(_state(100.0, 300.0, a), (320.0, 300.0), c)
    if not penalized.steps:
        raise AssertionError("惩罚后仍应可达（只是绕行）")
    if [s.action for s in penalized.steps] == base_route:
        raise AssertionError(f"达到阈值后应改走其他边，实际仍是 {base_route}")

    planner.note_success(edge)
    if planner.penalties():
        raise AssertionError("成功一次必须清零")
    restored = planner.plan(_state(100.0, 300.0, a), (320.0, 300.0), c)
    if [s.action for s in restored.steps] != base_route:
        raise AssertionError("清零后应恢复原路线")

    planner.note_failure(edge)
    planner.set_map(compiled)
    if planner.penalties():
        raise AssertionError("换图必须清空失败边惩罚")
    return (
        f"基线 {'→'.join(base_route)}；失败 {threshold} 次后绕行为 "
        f"{'→'.join(s.action for s in penalized.steps)}；成功清零恢复；换图清空"
    )


def planner_stall_failure_prompt_penalty() -> str:
    """CLIMB/DOWN_JUMP 首次失败即加权并改走替代边，避免同位置反复卡死。"""
    from planner.map_compiler import CompiledEdge, CompiledMap, CompiledPlatform, CompiledRope
    from planner.path_planner import PathPlanner, load_planner_params

    def platform(pid: int, y: float) -> CompiledPlatform:
        return CompiledPlatform(
            plat_id=pid, role="main", decor_reason="",
            segments=((0.0, y, 300.0, y),), x_min=0.0, x_max=300.0, y_min=y, y_max=y,
        )

    def edge(action: str, cost: float, rope_id: int | None = None) -> CompiledEdge:
        return CompiledEdge(
            action=action, src_plat_id=0, dst_plat_id=1,
            src_x=100.0, src_y=0.0, dst_x=100.0, dst_y=300.0,
            takeoff_range=(80.0, 120.0), land_x_range=(80.0, 120.0),
            launch_span=0.0, rope_id=rope_id, is_static=True, cost=cost,
        )

    platforms = (platform(0, 0.0), platform(1, 300.0))
    ropes = (CompiledRope(rope_id=0, x=100.0, y_top=0.0, y_bottom=300.0, is_ladder=True),)
    edges = (
        edge("DOWN_JUMP", 100.0),
        edge("DROP", 200.0),
        edge("CLIMB_DOWN", 200.0, rope_id=0),
    )
    compiled = CompiledMap(
        map_id=1, map_name="stall-penalty", platforms=platforms, ropes=ropes,
        edges=edges, params={},
    )
    base_params = load_planner_params()
    tuned = dict(base_params)
    tuned["edge_fail_penalty_px"] = 500.0
    tuned["edge_fail_max_stack"] = 1.0
    planner = PathPlanner(compiled, tuned)
    for item in edges:
        if item.action not in ("CLIMB", "CLIMB_DOWN", "DOWN_JUMP"):
            continue
        planner.reset_penalties()
        if planner._penalty(item) != 0.0:  # noqa: SLF001
            raise AssertionError(f"{item.action} 未失败前不应有惩罚")
        planner.note_failure(item)
        if planner._penalty(item) <= 0.0:  # noqa: SLF001
            raise AssertionError(f"{item.action} 首次失败应立即产生惩罚，不等 edge_fail_threshold")

    # DOWN_JUMP 首次失败后应立即改选 DROP 替代边，而不是重复同一条下跳边。
    planner.reset_penalties()
    world = _state(100.0, 0.0, 0)
    base = planner.plan(world, (100.0, 300.0), 1)
    if not base.steps or base.steps[0].action != "DOWN_JUMP":
        raise AssertionError(f"基线应选 DOWN_JUMP: {[s.action for s in base.steps]}")
    down_edge = next(e for e in edges if e.action == "DOWN_JUMP")
    planner.note_failure(down_edge)
    alt = planner.plan(world, (100.0, 300.0), 1)
    if not alt.steps or alt.steps[0].action != "DROP":
        raise AssertionError(f"DOWN_JUMP 首次失败后应立即改走 DROP: {[s.action for s in alt.steps]}")
    return "CLIMB/CLIMB_DOWN/DOWN_JUMP 首次失败即加权；DOWN_JUMP 失败后立即改走 DROP 替代边"


def planner_approach_cost() -> str:
    """同平台两条通往同一目标的边：应选「走过去更近」的起跳点。

    现场症状：角色在 P5 中部，规划选了左侧 280px 的绳（图中草垛挡住），
    而右侧 90px 就有另一条路。根因是 A* 只看边代价、不看走到起跳点的距离。
    """
    from planner.map_compiler import CompiledEdge, CompiledMap, CompiledPlatform
    from planner.path_planner import PathPlanner

    def platform(pid: int, x: float, y: float) -> CompiledPlatform:
        return CompiledPlatform(
            plat_id=pid, role="main", decor_reason="",
            segments=((x, y, x + 400.0, y),), x_min=x, x_max=x + 400.0, y_min=y, y_max=y,
        )

    def edge(action: str, src: int, dst: int, sx: float, sy: float, dx: float, dy: float,
             cost: float, takeoff: tuple[float, float], rope: int | None) -> CompiledEdge:
        return CompiledEdge(
            action=action, src_plat_id=src, dst_plat_id=dst, src_x=sx, src_y=sy,
            dst_x=dx, dst_y=dy, takeoff_range=takeoff, land_x_range=(dx - 10, dx + 10),
            launch_span=abs(dx - sx), rope_id=rope, is_static=True, cost=cost,
        )

    platforms = (platform(0, 0.0, 0.0), platform(1, 0.0, -300.0), platform(2, 800.0, 0.0))
    # 左端起跳（x≈10）便宜但远；右端起跳（x≈190）稍贵但就在脚下。
    ends = [
        edge("ROPE_GRAB", 0, 1, 10.0, 0.0, 20.0, -300.0, 100.0, (0.0, 20.0), 3),
        edge("ROPE_GRAB", 0, 1, 190.0, 0.0, 180.0, -300.0, 110.0, (180.0, 200.0), 3),
        edge("JUMP", 1, 2, 20.0, -300.0, 810.0, 0.0, 100.0, (0.0, 40.0), None),
    ]
    compiled = CompiledMap(
        map_id=1, map_name="approach", platforms=platforms, ropes=(),
        edges=tuple(ends), params={},
    )
    planner = PathPlanner(compiled)
    plan = planner.plan(_state(195.0, 0.0, 0), (810.0, 0.0), 2)
    if not plan.steps:
        raise AssertionError("应可达")
    first = plan.steps[0]
    if abs(first.src_x - 190.0) > 1e-6:
        raise AssertionError(f"应选近端起跳点 src_x=190，实际 {first.src_x}")

    # 从左边出发时反过来应选 x=10 那条
    plan = planner.plan(_state(5.0, 0.0, 0), (810.0, 0.0), 2)
    if abs(plan.steps[0].src_x - 10.0) > 1e-6:
        raise AssertionError(f"从左侧出发应选 src_x=10，实际 {plan.steps[0].src_x}")
    return "站在 195 选近端 src=190；站在 5 选近端 src=10"


def planner_rope_variant_failure_fallback() -> str:
    """同一根绳左右两条起跳变体：单侧失败后应切换另一侧起跳点，不能反复选坏边。"""
    from planner.map_compiler import CompiledEdge, CompiledMap, CompiledPlatform
    from planner.path_planner import PathPlanner

    def platform(pid: int, x: float, y: float) -> CompiledPlatform:
        return CompiledPlatform(
            plat_id=pid, role="main", decor_reason="",
            segments=((x, y, x + 400.0, y),), x_min=x, x_max=x + 400.0, y_min=y, y_max=y,
        )

    def edge(sx: float, cost: float, takeoff: tuple[float, float]) -> CompiledEdge:
        return CompiledEdge(
            action="ROPE_GRAB", src_plat_id=0, dst_plat_id=1,
            src_x=sx, src_y=0.0, dst_x=180.0, dst_y=-300.0,
            takeoff_range=takeoff, land_x_range=(170.0, 190.0),
            launch_span=abs(180.0 - sx), rope_id=3, is_static=False, cost=cost,
        )

    compiled = CompiledMap(
        map_id=1,
        map_name="rope-variant",
        platforms=(platform(0, 0.0, 0.0), platform(1, 0.0, -300.0)),
        ropes=(),
        edges=(
            edge(10.0, 102.0, (0.0, 20.0)),
            edge(190.0, 100.0, (180.0, 200.0)),
        ),
        params={},
    )
    planner = PathPlanner(compiled)
    world = _state(100.0, 0.0, 0)
    plan = planner.plan(world, (180.0, -300.0), 1)
    if not plan.steps or abs(plan.steps[0].src_x - 190.0) > 1e-6:
        raise AssertionError(f"基线应选较便宜的右变体 src_x=190: {plan.steps}")
    planner.note_failure(plan.steps[0])
    switched = planner.plan(world, (180.0, -300.0), 1)
    if not switched.steps or abs(switched.steps[0].src_x - 10.0) > 1e-6:
        raise AssertionError(
            f"右侧起跳变体失败后应切换左侧变体 src_x=10: {switched.steps}"
        )
    return "同绳左右起跳变体按 src_x 独立计失败；右变体失败后立即切左变体"


def planner_climb_preference() -> str:
    """代价几乎相同时优先少爬绳（次级排序键必须真的能从 best 里生效）。"""
    from planner.map_compiler import CompiledEdge, CompiledMap, CompiledPlatform
    from planner.path_planner import PathPlanner

    def platform(pid: int, x: float, y: float) -> CompiledPlatform:
        return CompiledPlatform(
            plat_id=pid, role="main", decor_reason="",
            segments=((x, y, x + 200.0, y),), x_min=x, x_max=x + 200.0, y_min=y, y_max=y,
        )

    def edge(action: str, src: int, dst: int, sx: float, sy: float, dx: float, dy: float, cost: float):
        return CompiledEdge(
            action=action, src_plat_id=src, dst_plat_id=dst,
            src_x=sx, src_y=sy, dst_x=dx, dst_y=dy,
            takeoff_range=(sx - 20.0, sx + 20.0), land_x_range=(dx - 20.0, dx + 20.0),
            launch_span=abs(dx - sx), rope_id=0 if "CLIMB" in action else None,
            is_static=True, cost=cost,
        )

    platforms = (platform(0, 0.0, 0.0), platform(1, 300.0, 0.0), platform(2, 600.0, 0.0))
    # 方案 A：0→2 直达，0 次爬绳，代价 1000。
    # 方案 B：0→1 爬绳 + 1→2，1 次爬绳，代价 999.5（便宜 0.5，在 epsilon 内）。
    ropes = (CompiledRope(rope_id=0, x=100.0, y_top=0.0, y_bottom=0.0, is_ladder=True),)
    # 两条起手边的起跳窗都盖住出发点 x=100，使「走到起跳点」的邻近代价对两者相同，
    # 这样用例只考察爬绳次级键，不会被 plan_approach 的起跳点距离干扰。
    base_edges = [
        edge("JUMP", 0, 2, 100.0, 0.0, 700.0, 0.0, 1000.0),
        edge("CLIMB", 0, 1, 100.0, 0.0, 400.0, 0.0, 499.5),
        edge("JUMP", 1, 2, 500.0, 0.0, 700.0, 0.0, 500.0),
    ]
    compiled = CompiledMap(
        map_id=1, map_name="synthetic", platforms=platforms, ropes=ropes,
        edges=tuple(base_edges), params={},
    )
    planner = PathPlanner(compiled)
    state = _state(100.0, 0.0, 0)
    plan = planner.plan(state, (700.0, 0.0), 2)
    actions = [step.action for step in plan.steps]
    if "CLIMB" in actions:
        raise AssertionError(f"代价差 0.5px（≤epsilon）时应选少爬绳的直达方案，实际 {actions}")

    # 差距超过 epsilon（便宜 5px）时应改选爬绳方案，说明偏好没有硬压过代价。
    cheaper_rope = [
        edge("JUMP", 0, 2, 100.0, 0.0, 700.0, 0.0, 1000.0),
        edge("CLIMB", 0, 1, 100.0, 0.0, 400.0, 0.0, 495.0),
        edge("JUMP", 1, 2, 500.0, 0.0, 700.0, 0.0, 500.0),
    ]
    plan = PathPlanner(
        CompiledMap(map_id=1, map_name="synthetic", platforms=platforms, ropes=ropes,
                    edges=tuple(cheaper_rope), params={})
    ).plan(state, (700.0, 0.0), 2)
    if "CLIMB" not in [step.action for step in plan.steps]:
        raise AssertionError("代价优势超过 epsilon 时必须按代价选爬绳方案")
    return "差 0.5px 时选 0 次爬绳的直达；差 5px 时改选便宜 5px 的爬绳方案"


def planner_contract() -> str:
    """输出必须是 contracts.RouteStep 序列，且不修改入参状态。"""
    PathPlanner, _ = planner_imports()
    params = load_compiler_params()
    payload = _payload([_fh(0, 300, 400, 300), _fh(430, 300, 800, 300)])
    compiled = compile_map(payload, params)
    left = _pid(compiled, 200, 300)
    planner = PathPlanner(compiled)
    state = _state(380.0, 300.0, left)
    before = (state.wx, state.wy, state.plat_id, state.rope_id)
    plan = planner.plan(state, (600.0, 300.0))
    if (state.wx, state.wy, state.plat_id, state.rope_id) != before:
        raise AssertionError("plan() 不得修改入参 WorldState")
    for step in plan.steps:
        if not isinstance(step, RouteStep):
            raise AssertionError(f"步骤类型错误: {type(step)}")
        if step.action not in {
            "WALK", "JUMP", "DROP", "DOWN_JUMP", "CLIMB", "CLIMB_DOWN", "ROPE_GRAB", "ROPE_CHAIN",
        }:
            raise AssertionError(f"动作不在契约允许集合内: {step.action}")
        if step.dst_x is None or step.dst_y is None:
            raise AssertionError("步骤缺少落点")

    # 真实地图：从编译器产物装载并能寻到路（覆盖 from_compiled_dir 的 IO 入口）。
    import tempfile

    from planner.map_compiler import save_compiled

    with tempfile.TemporaryDirectory() as folder:
        real = compile_map_file(104040000, params)
        save_compiled(real, folder)
        loaded = PathPlanner.from_compiled_dir(104040000, folder)
        mains = loaded.compiled.main_platforms()
        start_plat = max(mains, key=lambda item: item.width)
        state = _state(start_plat.x_min + 40.0, start_plat.surface_y_at(start_plat.x_min + 40.0), start_plat.plat_id)
        target = max(
            (item for item in mains if item.plat_id != start_plat.plat_id),
            key=lambda item: item.width,
        )
        plan = loaded.plan_to_plat(state, target.plat_id)
        if not plan.steps:
            raise AssertionError("真实地图 104040000 从最大平台到另一大平台应可达")
        if plan.steps[-1].dst_plat_id != target.plat_id:
            raise AssertionError("终点平台不符")
    return (
        f"契约字段合法、入参只读；真实地图 104040000 走 {len(plan.steps)} 步到达 P{target.plat_id}"
    )


def _mini_payload() -> dict:
    """小型合成地图：两层平台 + 一根绳，够编译但很快。"""
    return {
        "map_id": 777,
        "name": "cache-fixture",
        "footholds": [
            _fh(0, 300, 400, 300),
            _fh(0, 100, 400, 100),
            _fh(600, 300, 900, 300),
        ],
        "ladders": [{"x": 200, "y1": 100, "y2": 300, "l": 1}],
    }


def _cache_fixture(folder: Path):
    from planner.topology_cache import TopologyCache

    maps = folder / "maps"
    out = folder / "compiled"
    maps.mkdir(parents=True, exist_ok=True)
    (maps / "777.json").write_text(json.dumps(_mini_payload()), encoding="utf-8")
    return TopologyCache(map_root=maps, compiled_root=out), maps, out


def cache_signature() -> str:
    """签名必须覆盖全部编译参数（不只 compiler 段），且地图源变化也算失效。"""
    from dataclasses import replace

    from planner.map_compiler import compute_signature

    base = load_compiler_params()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "1.json"
        path.write_text(json.dumps(_mini_payload()), encoding="utf-8")
        sig = compute_signature(path, base)
        if compute_signature(path, base) != sig:
            raise AssertionError("同样输入必须得到同样签名")

        # 物理量（影响边生成，但不在 compiler 段）也要进签名。
        for field, value in (
            ("walk_speed", base.walk_speed + 10.0),
            ("gravity", base.gravity + 500.0),
            ("jump_vy0", base.jump_vy0 - 10.0),
            ("max_fall_speed", base.max_fall_speed + 50.0),
            ("speed_pct", base.speed_pct + 10.0),
            ("push_accel", base.push_accel + 100.0),
            ("min_main_width_px", base.min_main_width_px + 10.0),
            ("drop_dy_max_px", base.drop_dy_max_px + 40.0),
            ("foothold_merge_gap_px", base.foothold_merge_gap_px + 5.0),
        ):
            changed = compute_signature(path, replace(base, **{field: value}))
            if changed == sig:
                raise AssertionError(f"{field} 变化未进入签名")

        # 地图源文件大小变化也要失效。
        path.write_text(json.dumps(_mini_payload()) + " ", encoding="utf-8")
        if compute_signature(path, base) == sig:
            raise AssertionError("地图源文件变化未进入签名")
    return "签名覆盖 6 项物理量 + 3 项平台/判据参数 + 地图源，同类输入稳定可复现"


def cache_three_levels() -> str:
    """内存 → 落盘 → 重建 三级命中顺序。"""
    from planner.topology_cache import TopologyCache

    with tempfile.TemporaryDirectory() as folder:
        cache, _maps, out = _cache_fixture(Path(folder))
        first = cache.load(777)
        if cache.counters["rebuilt"] != 1:
            raise AssertionError(f"首次加载应重建，实际 {cache.counters}")
        if not (out / "777.json").is_file():
            raise AssertionError("重建后必须落盘")
        if list(out.glob("*.tmp")):
            raise AssertionError("原子写后不应残留临时文件")

        # 新实例 → 命中落盘
        fresh = TopologyCache(map_root=cache._map_root, compiled_root=out)  # noqa: SLF001
        second = fresh.load(777)
        if fresh.counters["disk_hit"] != 1 or fresh.counters["rebuilt"]:
            raise AssertionError(f"第二次应命中落盘，实际 {fresh.counters}")
        if second.to_dict() != first.to_dict():
            raise AssertionError("落盘产物与重建结果不一致")

        # 同实例 → 命中内存（删掉落盘文件也不该影响）
        (out / "777.json").unlink()
        third = cache.load(777)
        if cache.counters["memory_hit"] != 1:
            raise AssertionError(f"第三次应命中内存，实际 {cache.counters}")
        if third is not first and third.to_dict() != first.to_dict():
            raise AssertionError("内存命中返回了不同内容")
    return "首次 rebuilt=1，二次 disk_hit=1，三次 memory_hit=1，无 .tmp 残留"


def cache_invalidation() -> str:
    """签名不符 / 损坏 / 缺文件 / schema 变化 / 地图变化 → 全部自动重建。"""
    import os

    from dataclasses import replace

    from planner.topology_cache import TopologyCache

    with tempfile.TemporaryDirectory() as folder:
        cache, maps, out = _cache_fixture(Path(folder))
        product = out / "777.json"
        cache.load(777)
        original = json.loads(product.read_text(encoding="utf-8"))

        def reload_and_count(**kwargs) -> int:
            fresh = TopologyCache(map_root=maps, compiled_root=out, **kwargs)
            fresh.load(777)
            return fresh.counters["rebuilt"]

        # 1) 篡改签名
        tampered = dict(original, signature="deadbeef")
        product.write_text(json.dumps(tampered), encoding="utf-8")
        if reload_and_count() != 1:
            raise AssertionError("签名不符必须重建")

        # 2) JSON 损坏
        product.write_text("{ broken", encoding="utf-8")
        if reload_and_count() != 1:
            raise AssertionError("产物损坏必须重建")

        # 3) 缺文件
        product.unlink()
        if reload_and_count() != 1:
            raise AssertionError("产物缺失必须重建")

        # 4) schema 版本不符
        product.write_text(json.dumps(dict(original, schema_version=1)), encoding="utf-8")
        if reload_and_count() != 1:
            raise AssertionError("schema 版本不符必须重建")

        # 5) 混入运行时状态（非法顶层键）→ 视为脏产物
        dirty = dict(original)
        dirty["player_pos"] = [1.0, 2.0]
        product.write_text(json.dumps(dirty), encoding="utf-8")
        if reload_and_count() != 1:
            raise AssertionError("混入运行时状态必须判脏并重建")

        # 6) 地图源变化（大小 + mtime）
        maps.joinpath("777.json").write_text(
            json.dumps(_mini_payload()) + "\n", encoding="utf-8"
        )
        os.utime(maps / "777.json", (1, 1))
        if reload_and_count() != 1:
            raise AssertionError("地图源变化必须重建")

        # 7) 参数变化（walk_speed）
        base = load_compiler_params()
        fresh = TopologyCache(
            params=replace(base, walk_speed=base.walk_speed + 20.0),
            map_root=maps,
            compiled_root=out,
        )
        fresh.load(777)
        if fresh.counters["rebuilt"] != 1:
            raise AssertionError("编译参数变化必须重建")
    return "篡改签名/损坏/缺失/schema/脏键/地图源/参数 共 7 类失效均触发重建"


def cache_parse_only() -> str:
    """产物只存解析结果，不得混入角色位置等运行时状态。"""
    with tempfile.TemporaryDirectory() as folder:
        cache, _maps, out = _cache_fixture(Path(folder))
        cache.load(777)
        payload = json.loads((out / "777.json").read_text(encoding="utf-8"))
        allowed = {
            "schema_version", "compiler_version", "signature", "map_id",
            "map_name", "params", "platforms", "ropes", "edges",
        }
        extra = set(payload) - allowed
        if extra:
            raise AssertionError(f"产物混入非解析结果字段: {sorted(extra)}")
        for platform in payload["platforms"]:
            if "wx" in platform or "wy" in platform:
                raise AssertionError("平台里混入了运行时坐标")
        if "signature" not in payload or len(payload["signature"]) != 64:
            raise AssertionError("产物必须带 sha256 签名")
    return "顶层键受限、平台无运行时坐标、签名齐全"


def planner_component_gate() -> str:
    """跨连通分量直接判不可达（不跑 A*）。"""
    PathPlanner, _ = planner_imports()
    params = load_compiler_params()
    # 左右两块互不相连：中间缝隙 300px，跳不过去。
    payload = _payload([_fh(0, 300, 300, 300), _fh(600, 300, 900, 300)])
    compiled = compile_map(payload, params)
    left = _pid(compiled, 150, 300)
    right = _pid(compiled, 750, 300)
    planner = PathPlanner(compiled)
    if planner.component_of(left) == planner.component_of(right):
        raise AssertionError("两块孤立平台不应同属一个分量")
    plan = planner.plan(_state(150.0, 300.0, left), (750.0, 300.0), right)
    if plan.steps:
        raise AssertionError("跨分量必须返回空路线")
    if planner.stats().get("reason") != "different_component":
        raise AssertionError(f"原因应为 different_component，实际 {planner.stats()}")

    # 真实地图 100000000 已知有 2 个分量、孤立平台 39：分量判定要与编译器统计一致。
    real = compile_map_file(100000000, params)
    real_planner = PathPlanner(real)
    comps = real_planner.components()
    if len(comps) != real.stats()["components"]:
        raise AssertionError(f"分量数不一致 {len(comps)} vs {real.stats()['components']}")
    isolated = real.stats()["isolated"]
    if isolated:
        target = isolated[0]
        main = max(real.main_platforms(), key=lambda item: item.width)
        plan = real_planner.plan(
            _state(main.x_min + 40.0, main.surface_y_at(main.x_min + 40.0), main.plat_id),
            (0.0, 0.0),
            target,
        )
        if plan.steps:
            raise AssertionError(f"孤立平台 P{target} 不应可达")
    return f"合成图跨分量判不可达；真实图 100000000 分量数={len(comps)}，孤立 {isolated} 不可达"


def real_map_edges() -> str:
    params = load_compiler_params()
    summary = []
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        mains = {item.plat_id for item in compiled.main_platforms()}
        decor = {item.plat_id for item in compiled.decor_platforms()}
        for edge in compiled.edges:
            if edge.src_plat_id not in mains or edge.dst_plat_id not in mains:
                raise AssertionError(f"{map_id}: 边端点不是主平台: {edge}")
            src = compiled.platform(edge.src_plat_id)
            dst = compiled.platform(edge.dst_plat_id)
            if edge.takeoff_range is None or edge.land_x_range is None:
                raise AssertionError(f"{map_id}: 边缺少起跳/落点区间: {edge}")
            if not (src.x_min - 1e-6 <= edge.takeoff_range[0] <= edge.takeoff_range[1] <= src.x_max + 1e-6):
                raise AssertionError(f"{map_id}: 起跳区间越出源平台: {edge}")
            if not (dst.x_min - 1e-6 <= edge.land_x_range[0] <= edge.land_x_range[1] <= dst.x_max + 1e-6):
                raise AssertionError(f"{map_id}: 落点区间越出目标平台: {edge}")
            if edge.action in (ACTION_JUMP, ACTION_DROP, ACTION_DOWN_JUMP) and edge.cost < params.jump_penalty_px:
                raise AssertionError(f"{map_id}: JUMP/DROP 代价低于固定惩罚: {edge}")
            if edge.rope_id is not None and compiled.rope(edge.rope_id) is None:
                raise AssertionError(f"{map_id}: rope_id 指向不存在的绳梯: {edge}")
        if decor & {edge.src_plat_id for edge in compiled.edges}:
            raise AssertionError(f"{map_id}: 装饰物参与了边")
        stats = compiled.stats()
        summary.append(
            f"{map_id}: main={stats['main']} decor={stats['decor']} edges={stats['edges']}"
            f" components={stats['components']} isolated={stats['isolated']}"
        )
    return "；".join(summary)


def module_purity() -> str:
    root = Path(__file__).resolve().parent
    problems: list[str] = []
    checked = 0
    for path in sorted(root.glob("*.py")):
        forbidden = _CORE_FORBIDDEN_IMPORTS if path.name == "map_compiler.py" else _FORBIDDEN_IMPORTS
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    problems.append(f"{path.name}: from {node.module}")
        checked += 1
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}，无截图/硬件/跨层依赖（编译核心不 import world）"


def _sign(value: float) -> int:
    return 1 if value > 0 else (-1 if value < 0 else 0)


def down_jump_edges() -> str:
    """``↓ + 跳`` 下跳：垂直、最近一层、不穿两层、落点在双方安全窗口内。"""
    params = load_compiler_params()
    compiled = compile_map(
        _payload([_fh(0, 100, 400, 100), _fh(0, 300, 600, 300)]), params
    )
    upper = _pid(compiled, 200, 100)
    lower = _pid(compiled, 200, 300)
    jumps = _edges(compiled, ACTION_DOWN_JUMP, upper, lower)
    if not jumps:
        raise AssertionError("非最底层平台应生成 DOWN_JUMP")
    low_platform = compiled.platform(lower)
    margin = _land_margin(low_platform, params)
    for edge in jumps:
        if abs(edge.src_x - edge.dst_x) > 1e-6:
            raise AssertionError(f"下跳必须垂直向下: src={edge.src_x} dst={edge.dst_x}")
        if not (low_platform.x_min + margin - 1e-6 <= edge.dst_x <= low_platform.x_max - margin + 1e-6):
            raise AssertionError("下跳落点未内缩到目标平台安全窗口")
        if edge.cost != params.drop_penalty_px + params.down_jump_penalty_px:
            raise AssertionError(f"下跳代价应为固定惩罚: {edge.cost}")
        if not edge.is_static:
            raise AssertionError("下跳必须是站立动作（静态边）")
    if _edges(compiled, ACTION_DOWN_JUMP, lower):
        raise AssertionError("最底层平台（正下方无平台）不应生成 DOWN_JUMP")

    # 中间还有一层：只能落到最近层，不能穿两层。
    stacked = compile_map(
        _payload(
            [
                _fh(0, 100, 400, 100),
                _fh(0, 250, 600, 250),
                _fh(0, 400, 800, 400),
            ]
        ),
        params,
    )
    top = _pid(stacked, 200, 100)
    mid = _pid(stacked, 200, 250)
    bottom = _pid(stacked, 200, 400)
    if not _edges(stacked, ACTION_DOWN_JUMP, top, mid):
        raise AssertionError("应下跳到最近的下层平台")
    if _edges(stacked, ACTION_DOWN_JUMP, top, bottom):
        raise AssertionError("下跳不得穿过中间层落到更底层")

    # 中间窄台边缘区：最近层存在但落点贴边时，不能越层生成到更下层的下跳边，
    # 否则实机按 ↓+跳 会被中间窄台接住（站在更下方目标窗边的误差导致意外掉台）。
    mid_block = compile_map(
        _payload(
            [
                _fh(0, 100, 600, 100),
                _fh(0, 250, 350, 250),
                _fh(0, 400, 800, 400),
            ]
        ),
        params,
    )
    b_top = _pid(mid_block, 150, 100)
    b_mid = _pid(mid_block, 300, 250)
    b_bottom = _pid(mid_block, 150, 400)
    mid_plat = mid_block.platform(b_mid)
    mid_margin = _land_margin(mid_plat, params)
    for edge in _edges(mid_block, ACTION_DOWN_JUMP, b_top, b_bottom):
        low, high = edge.takeoff_range
        if not (high < mid_plat.x_min - mid_margin or low > mid_plat.x_max + mid_margin):
            raise AssertionError(
                f"下跳边落入中间窄台边缘保护区: {edge.takeoff_range} "
                f"mid=[{mid_plat.x_min},{mid_plat.x_max}] margin={mid_margin}"
            )

    # 窄台：起跳点必须同时落在源平台与目标平台的安全窗口内。
    narrow = compile_map(
        _payload([_fh(0, 100, 400, 100), _fh(300, 300, 380, 300)]), params
    )
    up2 = _pid(narrow, 200, 100)
    low2 = _pid(narrow, 340, 300)
    narrow_edges = _edges(narrow, ACTION_DOWN_JUMP, up2, low2)
    if not narrow_edges:
        raise AssertionError("窄台正下方有平台时也应生成下跳（窗口夹在重叠区）")
    low2_platform = narrow.platform(low2)
    low2_margin = _land_margin(low2_platform, params)
    for edge in narrow_edges:
        low, high = edge.takeoff_range
        if not (
            low2_platform.x_min + low2_margin - 1e-6 <= low
            and high <= low2_platform.x_max - low2_margin + 1e-6
        ):
            raise AssertionError(f"窄台下跳起跳窗越出目标平台安全区: {edge.takeoff_range}")
    return f"垂直/最近层/不穿两层；窄台窗口={tuple(round(v) for v in narrow_edges[0].takeoff_range)}"


def landing_margins() -> str:
    """所有落地边的 dst_x / land_x_range 必须在安全内缩窗口内（含 obs_lag 漂移）。"""
    params = load_compiler_params()
    if params.land_margin_px + 1e-9 < params.vx_max * params.obs_lag:
        raise AssertionError(
            f"有效落点内缩 {params.land_margin_px} 小于 obs_lag×vx_max="
            f"{params.vx_max * params.obs_lag}"
        )
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        for edge in compiled.edges:
            if edge.action not in (ACTION_JUMP, ACTION_DROP, ACTION_WALK, ACTION_DOWN_JUMP):
                continue
            dst = compiled.platform(edge.dst_plat_id)
            margin = _land_margin(dst, params)
            if edge.action == ACTION_JUMP:
                # JUMP 落点近边（进入侧）只需普通落点余量；远边仍留完整 obs_lag 漂移余量。
                src = compiled.platform(edge.src_plat_id)
                window = _jump_land_window(dst, _sign(edge.dst_x - edge.src_x), params)
                if window is None:
                    raise AssertionError(f"{map_id}: JUMP 落点窗为空")
                bound_low, bound_high = window
            else:
                bound_low, bound_high = dst.x_min + margin, dst.x_max - margin
            if not (bound_low - 1e-6 <= edge.dst_x <= bound_high + 1e-6):
                raise AssertionError(f"{map_id}: {edge.action} 落点贴边: {edge.dst_x} 安全区=({bound_low},{bound_high})")
            if edge.land_x_range is not None:
                low, high = edge.land_x_range
                if not (
                    bound_low - 1e-6 <= low
                    and high <= bound_high + 1e-6
                ):
                    raise AssertionError(f"{map_id}: {edge.action} land_x_range 越出安全区: {edge.land_x_range}")
            if edge.action == ACTION_DOWN_JUMP:
                src = compiled.platform(edge.src_plat_id)
                src_margin = _land_margin(src, params)
                low, high = edge.takeoff_range
                if not (
                    src.x_min + src_margin - 1e-6 <= low
                    and high <= src.x_max - src_margin + 1e-6
                ):
                    raise AssertionError(f"{map_id}: 下跳起跳窗越出源平台安全区")
            checked += 1
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 条落地边全部内缩 ≥ {params.land_margin_px:.1f}px"


def fall_edges_from_edge() -> str:
    """DROP/WALK 只能从平台边缘起步，且第一个落台必须是目标平台。"""
    params = load_compiler_params()
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        mains = list(compiled.main_platforms())
        for edge in compiled.edges:
            if edge.action not in (ACTION_DROP, ACTION_WALK):
                continue
            src = compiled.platform(edge.src_plat_id)
            dst = compiled.platform(edge.dst_plat_id)
            if abs(edge.src_x - src.x_min) > 1e-6 and abs(edge.src_x - src.x_max) > 1e-6:
                raise AssertionError(f"{map_id}: DROP 起点不在边缘: {edge.src_x}")
            direction = _sign(edge.dst_x - edge.src_x)
            # 与编译器一致：按 drop_dy_max 一直模拟，取第一个落台，而不是截到 dst_y。
            seconds = fall_time(params.drop_dy_max_px, params)
            path = _trajectory(edge.src_x, edge.src_y, direction, seconds, params, False, False)
            xs = [point[0] for point in path]
            ys = [point[1] for point in path]
            # 与编译器同口径：源平台从边缘走出的第一步不算遮挡，取第一个落台必须是 dst；
            # 不要求「落到 dst 之后不再穿过更下层」——那是落台后的自由下落。
            others = _blockers(mains, (src.plat_id,), min(xs), max(xs), min(ys), max(ys))
            landing = _first_crossing(path, others, params.arc_block_tolerance_px)
            if landing is None or landing[1].plat_id != dst.plat_id:
                first = "None" if landing is None else f"P{landing[1].plat_id}"
                raise AssertionError(
                    f"{map_id}: DROP P{edge.src_plat_id}->P{edge.dst_plat_id} "
                    f"第一个落台是 {first}，被中途平台截断"
                )
            checked += 1
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 条 DROP/WALK 全部边缘起步、第一落台正确"


def rope_grab_reach() -> str:
    """ROPE_GRAB 必须能通过合法轨迹抓到绳（源平台参与遮挡），且起跳点在平台上。"""
    params = load_compiler_params()
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        mains = list(compiled.main_platforms())
        for edge in compiled.edges:
            if edge.action != ACTION_ROPE_GRAB:
                continue
            src = compiled.platform(edge.src_plat_id)
            rope = compiled.rope(edge.rope_id)
            if rope is None:
                raise AssertionError(f"{map_id}: ROPE_GRAB 指向不存在的绳 {edge.rope_id}")
            low, high = edge.takeoff_range
            if not (src.x_min - 1e-6 <= low <= high <= src.x_max + 1e-6):
                raise AssertionError(f"{map_id}: ROPE_GRAB 起跳窗越出源平台")
            if not (
                high <= rope.x - params.rope_x_tolerance_px
                or low >= rope.x + params.rope_x_tolerance_px
            ):
                raise AssertionError(
                    f"{map_id}: ROPE_GRAB P{edge.src_plat_id}->P{edge.dst_plat_id} "
                    f"起跳窗 {edge.takeoff_range} 落在绳轴 {rope.x} 抓取容差带内（假斜跳/绳下起跳）"
                )
            candidates = []
            for direction in (1, -1):
                candidates.extend(_grab_candidates(src, rope, direction, mains, params))
            matched = [
                item for item in candidates
                if abs(item[0] - edge.src_x) <= params.jump_scan_step_px + 1e-6
                and item[2] == edge.is_static
            ]
            if not matched:
                raise AssertionError(
                    f"{map_id}: ROPE_GRAB P{edge.src_plat_id}->P{edge.dst_plat_id} 的起跳点"
                    f"无法在合法轨迹中抓到绳"
                )
            checked += 1
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 条 ROPE_GRAB 全部可从平台内起跳抓到绳"


def inertia_runup() -> str:
    """惯性边必须有足够助跑距离；禁止生成「静止起跳必失败」的边。"""
    params = load_compiler_params()
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        for edge in compiled.edges:
            if edge.is_static or edge.action not in (ACTION_JUMP, ACTION_ROPE_GRAB):
                continue
            if edge.action == ACTION_ROPE_GRAB and edge.takeoff_range[1] - edge.takeoff_range[0] < 1.0:
                continue  # 走出边缘下落抓绳，不是助跑跳
            src = compiled.platform(edge.src_plat_id)
            direction = _sign(edge.dst_x - edge.src_x)
            if direction == 0:
                continue
            low, high = edge.takeoff_range
            runup = low - src.x_min if direction > 0 else src.x_max - high
            if runup < params.inertia_runup_px - 1e-6:
                raise AssertionError(
                    f"{map_id}: 惯性边 P{edge.src_plat_id}->P{edge.dst_plat_id} 助跑只有 {runup:.1f}px"
                )
            checked += 1
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 条惯性边助跑 ≥ {params.inertia_runup_px:.0f}px"


def planner_down_jump_priority() -> str:
    """下平台时优先走下跳/落下，不要有梯子就绕去慢慢下梯。"""
    PathPlanner, _ = planner_imports()
    params = _params()
    payload = _payload(
        [_fh(0, 100, 400, 100), _fh(0, 300, 600, 300)],
        ladders=[{"x": 200, "y1": 100, "y2": 300, "l": 1}],
    )
    compiled = compile_map(payload, params)
    top = _pid(compiled, 200, 100)
    bottom = _pid(compiled, 200, 300)
    downs = _edges(compiled, ACTION_CLIMB_DOWN, top, bottom)
    jumps = _edges(compiled, ACTION_DOWN_JUMP, top, bottom)
    if not downs or not jumps:
        raise AssertionError(
            f"用例应同时生成 CLIMB_DOWN 与 DOWN_JUMP: down={len(downs)} jump={len(jumps)}"
        )
    expected_down_cost = (
        abs(downs[0].dst_y - downs[0].src_y)
        + params.climb_penalty_px
        + params.climb_down_penalty_px
    )
    if abs(downs[0].cost - expected_down_cost) > 1e-6:
        raise AssertionError(
            f"CLIMB_DOWN 代价应含 climb_down_penalty_px: {downs[0].cost} != {expected_down_cost}"
        )
    planner = PathPlanner(compiled)
    plan = planner.plan_to_plat(_state(200.0, 100.0, top), bottom)
    actions = [step.action for step in plan.steps]
    if not actions or actions[0] != ACTION_DOWN_JUMP or ACTION_CLIMB_DOWN in actions:
        raise AssertionError(f"有梯子时下平台仍应优先 DOWN_JUMP，实际 {actions}")
    return (
        f"下平台优先={actions[0]}（梯子下代价 {downs[0].cost:.0f} > 下跳 {jumps[0].cost:.0f}）；"
        "CLIMB_DOWN 边仍保留作兜底"
    )


def down_jump_closure() -> str:
    """安全窗内的可下跳点必须落到最近层；最近层贴边区不得越层生成下跳边。"""
    params = load_compiler_params()
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        mains = list(compiled.main_platforms())
        by_src: dict[int, list] = {}
        for edge in compiled.edges:
            if edge.action == ACTION_DOWN_JUMP:
                by_src.setdefault(edge.src_plat_id, []).append(edge)
                if abs(edge.src_x - edge.dst_x) > 1e-6:
                    raise AssertionError(f"{map_id}: DOWN_JUMP 不垂直")
        for src in mains:
            margin = _land_margin(src, params)
            low = src.x_min + margin
            high = src.x_max - margin
            if low > high:
                continue
            for x in _sample_points(low, high, params.jump_scan_step_px):
                origin = src.surface_y_at(x)
                best = None
                best_surface = float("inf")
                best_safe = False
                for dst in mains:
                    if dst.plat_id == src.plat_id:
                        continue
                    dst_margin = _land_margin(dst, params)
                    # 最近层判定必须包含平台本体及边缘安全缓冲：平台边缘区虽然
                    # 不能作为安全落点，但角色在它正上方下跳仍会被它接住。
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
                if best is None:
                    continue
                covered = [
                    edge for edge in by_src.get(src.plat_id, ())
                    if edge.takeoff_range[0] - 1e-6 <= x <= edge.takeoff_range[1] + 1e-6
                ]
                if not best_safe:
                    if covered:
                        raise AssertionError(
                            f"{map_id}: P{src.plat_id} 在 x={x:.0f} 位于最近层 P{best.plat_id} "
                            f"边缘保护区却仍生成 DOWN_JUMP: {[e.dst_plat_id for e in covered]}"
                        )
                    continue
                if not any(edge.dst_plat_id == best.plat_id for edge in covered):
                    raise AssertionError(
                        f"{map_id}: P{src.plat_id} 在 x={x:.0f} 可下跳到 P{best.plat_id} 却无覆盖边"
                    )
                checked += 1
        for edge in by_src.get(mains[-1].plat_id, ()):
            raise AssertionError(f"{map_id}: 最底层不应有 DOWN_JUMP")
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 个安全下跳点全部覆盖、边缘保护区不越层"


def edge_uniqueness() -> str:
    """无自环；同 (action,src,dst,rope,方向) 的起跳区间不得重叠（允许下跳分段覆盖）。"""
    params = load_compiler_params()
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        for edge in compiled.edges:
            if edge.src_plat_id == edge.dst_plat_id:
                raise AssertionError(f"{map_id}: 自环边 {edge.action} P{edge.src_plat_id}")
        groups: dict[tuple, list] = {}
        for edge in compiled.edges:
            key = (
                edge.action, edge.src_plat_id, edge.dst_plat_id, edge.rope_id,
                _sign(edge.dst_x - edge.src_x),
            )
            groups.setdefault(key, []).append(edge)
        for key, items in groups.items():
            ranges = sorted(edge.takeoff_range for edge in items if edge.takeoff_range is not None)
            for index in range(1, len(ranges)):
                if ranges[index][0] < ranges[index - 1][1] - 1.0:
                    raise AssertionError(
                        f"{map_id}: {key[0]} P{key[1]}->P{key[2]} 起跳区间重叠: "
                        f"{ranges[index - 1]} / {ranges[index]}"
                    )
            checked += len(items)
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 条边无自环、无同向重叠"


def jump_takeoff_tolerance() -> str:
    """静态 JUMP 在 ±takeoff_tolerance_px 对齐误差下仍不得撞平台。"""
    params = load_compiler_params()
    checked = 0
    for map_id in _REAL_MAPS:
        compiled = compile_map_file(map_id, params)
        mains = list(compiled.main_platforms())
        for edge in compiled.edges:
            if edge.action != ACTION_JUMP or not edge.is_static:
                continue
            direction = _sign(edge.dst_x - edge.src_x)
            seconds = jump_air_time(edge.dst_y - edge.src_y, params)
            if seconds is None:
                raise AssertionError(f"{map_id}: JUMP 无飞行时间")
            for offset in (-params.takeoff_tolerance_px, params.takeoff_tolerance_px):
                path = _trajectory(
                    edge.src_x + offset, edge.src_y, direction, seconds, params, True, True
                )
                xs = [point[0] for point in path]
                ys = [point[1] for point in path]
                blockers = _blockers(
                    mains, (edge.dst_plat_id,), min(xs), max(xs), min(ys), max(ys)
                )
                if _first_crossing(path, blockers, params.arc_block_tolerance_px) is not None:
                    raise AssertionError(
                        f"{map_id}: JUMP P{edge.src_plat_id}->P{edge.dst_plat_id} "
                        f"在 {offset:+.0f}px 起跳误差下撞平台"
                    )
            checked += 1
    return f"真实图 {len(_REAL_MAPS)} 张共 {checked} 条静态 JUMP 通过 ±{params.takeoff_tolerance_px:.0f}px 容差"


def scc_production_map() -> str:
    """当前实机图必须全图强连通（任一平台可到其余所有平台），且无孤立平台。"""
    params = load_compiler_params()
    compiled = compile_map_file(104040000, params)
    mains = [item.plat_id for item in compiled.main_platforms()]
    adjacency = {plat_id: set() for plat_id in mains}
    for edge in compiled.edges:
        if edge.src_plat_id in adjacency and edge.dst_plat_id in adjacency:
            adjacency[edge.src_plat_id].add(edge.dst_plat_id)
    for start in mains:
        seen = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for nxt in adjacency[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        missing = set(mains) - seen
        if missing:
            raise AssertionError(f"104040000: P{start} 无法到达 {sorted(missing)}")
    stats = compiled.stats()
    if stats["isolated"]:
        raise AssertionError(f"104040000: 存在孤立平台 {stats['isolated']}")
    return f"104040000: {len(mains)} 个平台任意两点有向可达，孤立 0"


def ant_tunnel_uplink() -> str:
    """蚂蚁洞Ⅰ（105050000）：下层可跳台阶 + 抓绳 + 爬梯回到上层，全图强连通。"""
    params = load_compiler_params()
    compiled = compile_map_file(105050000, params)
    mains = [item.plat_id for item in compiled.main_platforms()]
    adjacency: dict[int, set[int]] = {plat_id: set() for plat_id in mains}
    for edge in compiled.edges:
        if edge.src_plat_id in adjacency and edge.dst_plat_id in adjacency:
            adjacency[edge.src_plat_id].add(edge.dst_plat_id)

    def reach(start: int) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            node = stack.pop()
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    unreachable_from_zero = sorted(set(mains) - reach(0))
    cannot_reach_zero = sorted(plat_id for plat_id in mains if 0 not in reach(plat_id))
    if unreachable_from_zero or cannot_reach_zero:
        raise AssertionError(
            f"105050000 未强连通: P0 不可达={unreachable_from_zero} 回不到 P0={cannot_reach_zero}"
        )
    chain = (
        (15, 14, {ACTION_JUMP}),
        (14, 13, {ACTION_JUMP}),
        (13, 12, {ACTION_ROPE_GRAB}),
        (12, 10, {ACTION_ROPE_GRAB}),
        (10, 8, {ACTION_CLIMB}),
        (8, 7, {ACTION_JUMP}),
    )
    for src, dst, actions in chain:
        if not any(
            edge.src_plat_id == src and edge.dst_plat_id == dst and edge.action in actions
            for edge in compiled.edges
        ):
            raise AssertionError(f"105050000 缺少上行链路 P{src}→P{dst} {sorted(actions)}")
    return f"105050000: {len(mains)} 个平台强连通，P15→P14→P13→抓绳P12→抓绳P10→梯P8→跳P7 链路齐全"


def teleport_edges() -> str:
    """只生成向上 TELEPORT 边：水平/向下图边不再生成，代价按成本系数计算。"""
    base = _params()
    enabled = replace(
        base,
        teleport_enabled=True,
        teleport_horizontal_dist_px=150.0,
        teleport_vertical_enabled=True,
        teleport_vertical_up_dist_px=130.0,
        teleport_vertical_down_dist_px=130.0,
        teleport_vertical_land_snap_px=18.0,
        teleport_edge_penalty_px=0.0,
        teleport_cost_scale=0.55,
        teleport_min_rise_px=75.0,
    )
    # 1) 水平位移不再生成跨平台 TELEPORT 边（只做同平台运行时加速）。
    horizontal_payload = _payload([_fh(0, 100, 300, 100), _fh(330, 100, 700, 100)])
    h_on = compile_map(horizontal_payload, enabled)
    h_off = compile_map(horizontal_payload, replace(enabled, teleport_vertical_enabled=False))
    if any(edge.action == ACTION_TELEPORT for edge in h_on.edges):
        raise AssertionError("水平瞬移不应再生成拓扑 TELEPORT 边")
    off_other = [edge.to_dict() for edge in h_off.edges if edge.action != ACTION_TELEPORT]
    on_other = [edge.to_dict() for edge in h_on.edges if edge.action != ACTION_TELEPORT]
    if off_other != on_other:
        raise AssertionError("开启瞬移不得删除或改动原有 JUMP/DROP/CLIMB 边")
    if any(edge.action == ACTION_TELEPORT for edge in h_off.edges):
        raise AssertionError("vertical_enabled=false 不应生成任何 TELEPORT 边")

    # 2) 垂直层距 125（落点误差 ≤18）：只生成相邻层向上边，不生成向下/跨两层边。
    vertical_payload = _payload(
        [
            _fh(0, 300, 200, 300),
            _fh(0, 175, 200, 175),
            _fh(0, 50, 200, 50),
        ]
    )
    v_on = compile_map(vertical_payload, enabled)
    v_off = compile_map(
        vertical_payload, replace(enabled, teleport_vertical_enabled=False)
    )
    p_bottom = _pid(v_on, 100, 300)
    p_mid = _pid(v_on, 100, 175)
    p_top = _pid(v_on, 100, 50)
    if any(e.action == ACTION_TELEPORT for e in v_off.edges):
        raise AssertionError("vertical_enabled=false 不应生成垂直瞬移边")
    # teleport_enabled 是构图门禁：未勾选启用/无按键/非法师职业时不得生成 TELEPORT 边。
    disabled_flag = compile_map(
        vertical_payload, replace(enabled, teleport_enabled=False)
    )
    if any(e.action == ACTION_TELEPORT for e in disabled_flag.edges):
        raise AssertionError("teleport_enabled=false 表示未启用瞬移/职业不支持，不得生成 TELEPORT 边")
    off_base = [e.to_dict() for e in v_off.edges if e.action != ACTION_TELEPORT]
    disabled_base = [e.to_dict() for e in disabled_flag.edges if e.action != ACTION_TELEPORT]
    if off_base != disabled_base:
        raise AssertionError("关闭瞬移门禁不得改动原有基础边")
    if not _edges(v_on, ACTION_TELEPORT, p_bottom, p_mid):
        raise AssertionError("相邻上层应生成向上瞬移边")
    if not _edges(v_on, ACTION_TELEPORT, p_mid, p_top):
        raise AssertionError("上层到再上层应生成向上瞬移边")
    if _edges(v_on, ACTION_TELEPORT, p_mid, p_bottom):
        raise AssertionError("不得生成向下瞬移边")
    if _edges(v_on, ACTION_TELEPORT, p_bottom, p_top):
        raise AssertionError("超过向上瞬移距离不得生成跨两层边")
    edge = _edges(v_on, ACTION_TELEPORT, p_bottom, p_mid)[0]
    s_plat = v_on.platform(p_bottom)
    d_plat = v_on.platform(p_mid)
    if edge.takeoff_range is None or edge.land_x_range is None:
        raise AssertionError(f"TELEPORT 边缺少起跳/落点区间: {edge}")
    if not (s_plat.x_min <= edge.takeoff_range[0] <= edge.takeoff_range[1] <= s_plat.x_max):
        raise AssertionError(f"瞬移起跳窗越出源平台: {edge}")
    if not (d_plat.x_min <= edge.land_x_range[0] <= edge.land_x_range[1] <= d_plat.x_max):
        raise AssertionError(f"瞬移落点窗越出目标平台: {edge}")
    if abs(edge.dst_x - edge.src_x) > 1e-6 or abs((edge.dst_y - edge.src_y) + 125.0) > 1e-6:
        raise AssertionError(f"向上瞬移应为正上方固定落点: {edge}")
    if edge.is_static is not True:
        raise AssertionError("TELEPORT 边应为静态边")
    if abs(edge.cost - 125.0 * 0.55) > 1e-6:
        raise AssertionError(f"向上瞬移成本应按系数 0.55 计算: {edge.cost}")
    if any(e.src_plat_id == e.dst_plat_id for e in v_on.edges if e.action == ACTION_TELEPORT):
        raise AssertionError("不得生成同平台自环 TELEPORT 边")
    return "仅门禁开启时生成向上 TELEPORT 边、无水平/向下图边、成本=125×0.55、起跳/落点区间合法"


def teleport_planner_fallback() -> str:
    """向上瞬移关闭/不可用时不可达；可用时 A* 规划 TELEPORT，关闭后自动回退不可达。"""
    PathPlanner, load_planner_params = planner_imports()
    enabled = replace(
        _params(),
        teleport_enabled=True,
        teleport_vertical_enabled=True,
        teleport_vertical_up_dist_px=130.0,
        teleport_vertical_down_dist_px=0.0,
        teleport_vertical_land_snap_px=18.0,
        teleport_edge_penalty_px=0.0,
        teleport_cost_scale=0.55,
        teleport_min_rise_px=75.0,
    )
    # 层距 130 超过普通跳升幅，只有向上瞬移可连。
    payload = _payload([_fh(0, 200, 200, 200), _fh(0, 70, 200, 70)])
    compiled = compile_map(payload, enabled)
    bottom = _pid(compiled, 100, 200)
    top = _pid(compiled, 100, 70)
    planner = PathPlanner(compiled, params=load_planner_params())
    world = _state(100.0, 200.0, bottom)
    plan = planner.plan(world, (100.0, 70.0), top)
    if plan.steps:
        raise AssertionError(f"未启用运行时瞬移开关时不应到达仅瞬移平台: {plan.steps}")
    planner.set_teleport_available(True)
    plan = planner.plan(world, (100.0, 70.0), top)
    actions = [step.action for step in plan.steps]
    if not actions or actions[0] != ACTION_TELEPORT:
        raise AssertionError(f"瞬移可用时应规划 TELEPORT: {actions}")
    tp_edge = _edges(compiled, ACTION_TELEPORT, bottom, top)[0]
    planner.note_failure(tp_edge)
    if planner._penalty(tp_edge) <= 0.0:  # noqa: SLF001
        raise AssertionError("TELEPORT 边首次失败后应立即产生惩罚，不等 edge_fail_threshold")
    planner.reset_penalties()
    planner.set_teleport_available(False)
    plan = planner.plan(world, (100.0, 70.0), top)
    if plan.steps:
        raise AssertionError("再次关闭瞬移开关后不应到达仅瞬移平台")
    return "瞬移不可用→不可达；可用→规划 TELEPORT 且首次失败即时惩罚；关闭→自动回退"


def teleport_reachability() -> str:
    """reachable_platforms 与 A* 同步过滤不可用 TELEPORT 边（不穿过仅瞬移连接的平台）。"""
    PathPlanner, load_planner_params = planner_imports()
    enabled = replace(
        _params(),
        teleport_enabled=True,
        teleport_vertical_enabled=True,
        teleport_vertical_up_dist_px=130.0,
        teleport_vertical_down_dist_px=0.0,
        teleport_vertical_land_snap_px=18.0,
        teleport_edge_penalty_px=0.0,
        teleport_cost_scale=0.55,
        teleport_min_rise_px=75.0,
    )
    payload = _payload([_fh(0, 200, 200, 200), _fh(0, 70, 200, 70)])
    compiled = compile_map(payload, enabled)
    bottom = _pid(compiled, 100, 200)
    top = _pid(compiled, 100, 70)
    if not _edges(compiled, ACTION_TELEPORT, bottom, top):
        raise AssertionError("测试图应有 bottom→top 的 TELEPORT 边")
    if any(
        edge.src_plat_id == bottom and edge.dst_plat_id == top and edge.action != ACTION_TELEPORT
        for edge in compiled.edges
    ):
        raise AssertionError("测试图不应存在 bottom→top 的非瞬移直达边")
    planner = PathPlanner(compiled, params=load_planner_params())
    if top in planner.reachable_platforms(bottom):
        raise AssertionError("瞬移不可用时不得穿过仅由 TELEPORT 连接的平台")
    planner.set_teleport_available(True)
    if top not in planner.reachable_platforms(bottom):
        raise AssertionError("瞬移可用时 reachable_platforms 应包含 top")
    planner.set_teleport_available(False)
    if top in planner.reachable_platforms(bottom):
        raise AssertionError("再次关闭瞬移后 reachable_platforms 应重新排除 top")
    return "reachable_platforms 与 A* 同步过滤不可用 TELEPORT 边（仅向上连接）"


def physics_profile_binding() -> str:
    """obs_lag 必须进入编译参数与签名；改它必须改变有效落点内缩。"""
    params = load_compiler_params()
    if params.obs_lag <= 0:
        raise AssertionError("obs_lag 必须被编译器读取且为正")
    if "obs_lag" not in params.as_dict():
        raise AssertionError("obs_lag 必须进入 CompilerParams（签名覆盖）")
    # 固定落点余量会盖住很短的滞后漂移，比较时用基准物理（obs_lag×vx_max 高于固定余量）。
    lagged = _params(obs_lag=0.182)
    no_lag = _params(obs_lag=0.0)
    if lagged.lag_drift_px <= no_lag.lag_drift_px:
        raise AssertionError("obs_lag 必须影响滞后漂移")
    if not (no_lag.land_margin_px < lagged.land_margin_px):
        raise AssertionError("obs_lag 变化必须影响有效落点内缩")
    return (
        f"obs_lag={params.obs_lag}s → 滞后漂移 {params.lag_drift_px:.1f}px，"
        f"有效内缩 {params.land_margin_px:.1f}px（基准 obs_lag=0.182 → {lagged.land_margin_px:.1f}px）"
    )


def planner_reachability() -> str:
    """强连通分量与有向可达平台：供运行时按站立平台裁剪多强连通地图的航点。"""
    from planner.path_planner import PathPlanner, edge_key

    params = _params()
    compiled = compile_map(
        _payload([_fh(0, 100, 400, 100), _fh(0, 400, 800, 400)]), params
    )
    planner = PathPlanner(compiled)
    if planner.scc_count() != 2:
        raise AssertionError(f"上下两层应形成 2 个强连通分量: {planner.scc_count()}")
    if planner.reachable_platforms(0) != frozenset({0, 1}):
        raise AssertionError(f"上层应可达下层: {planner.reachable_platforms(0)}")
    if planner.reachable_platforms(1) != frozenset({1}):
        raise AssertionError(f"下层不应可达上层: {planner.reachable_platforms(1)}")
    crossing = [
        edge for edge in compiled.edges if edge.src_plat_id == 0 and edge.dst_plat_id == 1
    ]
    if not crossing:
        raise AssertionError("合成图缺少上层到下层边")
    for edge in crossing:
        planner.disable_edge(edge_key(edge))
    if planner.reachable_platforms(0) != frozenset({0}):
        raise AssertionError("禁用跨层边后上层不应再可达下层")
    return "scc_count=2；上层可达 {0,1}、下层仅 {1}；禁用跨层边后仅 {0}"


def spawn_waypoints_generation() -> str:
    """方案A：刷怪点按平台吸附、按横向间距聚簇，生成合法巡逻航点。"""
    from planner.spawn_waypoints import build_zones, generate_waypoints, load_spawn_params

    params = _params()
    compiled = compile_map(
        _payload([_fh(0, 100, 400, 100), _fh(0, 400, 800, 400)]), params
    )
    spawn_params = load_spawn_params()
    spawns = [
        {"mob_id": 100100, "x": 150, "y": 80, "cy": 100, "fh": 0, "rx0": 0, "rx1": 0},
        {"mob_id": 100100, "x": 220, "y": 80, "cy": 100, "fh": 0, "rx0": 0, "rx1": 0},
        {"mob_id": 100101, "x": 380, "y": 80, "cy": 100, "fh": 0, "rx0": 0, "rx1": 0},
        {"mob_id": 120100, "x": 450, "y": 380, "cy": 400, "fh": 0, "rx0": 0, "rx1": 0},
        {"mob_id": 120100, "x": 760, "y": 380, "cy": 400, "fh": 0, "rx0": 0, "rx1": 0},
        {"mob_id": 120100, "x": 2000, "y": 999, "cy": 999, "fh": 0, "rx0": 0, "rx1": 0},
    ]
    zones, unsnapped = build_zones(compiled, spawns, spawn_params)
    if len(unsnapped) != 1:
        raise AssertionError(f"应只有 1 个悬空刷怪点未吸附，实际 {len(unsnapped)}")
    if len(zones) != 3:
        raise AssertionError(f"两平台应按间距聚成 3 个猎区，实际 {len(zones)}")
    waypoints, stats = generate_waypoints(compiled, spawns, spawn_params)
    if stats["unsnapped"] != 1 or len(waypoints) != 3:
        raise AssertionError(f"生成结果不符合预期: {stats} {waypoints}")
    for waypoint in waypoints:
        platform = compiled.platform(waypoint["plat_id"])
        if platform is None or not platform.is_main:
            raise AssertionError(f"航点指向无效平台: {waypoint}")
        margin = spawn_params.waypoint_edge_margin_px
        if not (
            platform.x_min + margin - 1e-6
            <= waypoint["x"]
            <= platform.x_max - margin + 1e-6
        ):
            raise AssertionError(f"航点 x 必须内缩在平台边缘内: {waypoint}")
        if not str(waypoint.get("label", "")).startswith("自动刷怪:"):
            raise AssertionError(f"航点标签应可识别为自动刷怪点: {waypoint}")
    return f"3 个猎区/航点，1 个悬空点被忽略，平台={sorted({w['plat_id'] for w in waypoints})}"


def cross_map_types_generic() -> str:
    """跨图泛化：多层梯绳图 + 低落差平地图 × 有/无瞬移 两套能力，编译/寻路/自动航点零报错零死锁。"""
    import json
    import tempfile
    from pathlib import Path as _Path

    from planner.path_planner import PathPlanner, load_planner_params
    from planner.spawn_waypoints import auto_waypoints_for_map

    base = _params()
    tp_on = replace(
        base,
        teleport_enabled=True,
        teleport_vertical_enabled=True,
        teleport_vertical_up_dist_px=130.0,
        teleport_vertical_land_snap_px=18.0,
        teleport_edge_penalty_px=60.0,
        teleport_cost_scale=0.55,
        teleport_min_rise_px=75.0,
    )
    tp_off = replace(tp_on, teleport_enabled=False)

    # 地图1：多层梯绳图（三段平台 + 两段两端锚定绳梯，层间距 180 跳不上去）。
    rope_payload = _payload(
        [
            _fh(0, 300, 500, 300),
            _fh(0, 120, 500, 120),
            _fh(0, -60, 500, -60),
        ],
        ladders=[
            {"x": 200, "y1": 120, "y2": 300, "l": 1},
            {"x": 350, "y1": -60, "y2": 120, "l": 1},
        ],
    )
    # 地图2：低落差平地图（长平台 + 低一档平台，无绳梯，只能走/跳/下落）。
    flat_payload = _payload(
        [
            _fh(0, 300, 1000, 300),
            _fh(600, 360, 1000, 360),
        ]
    )

    for name, payload in (("多层梯绳图", rope_payload), ("低落差平地图", flat_payload)):
        for label, params in (("有瞬移", tp_on), ("无瞬移", tp_off)):
            compiled = compile_map(payload, params)
            planner = PathPlanner(compiled, params=load_planner_params())
            planner.set_mobility_available("teleport", bool(params.teleport_enabled))
            mains = sorted(compiled.main_platforms(), key=lambda p: p.y_max)
            lower = mains[-1]
            if name == "多层梯绳图":
                start = _state(100.0, 300.0, lower.plat_id)
                target = (100.0, -60.0)
                plan = planner.plan(start, target, _pid(compiled, 100, -60))
            else:
                start = _state(200.0, 300.0, lower.plat_id)
                target = (800.0, 360.0)
                plan = planner.plan(start, target, _pid(compiled, 800, 360))
            if not plan.steps:
                raise AssertionError(f"{name}/{label}: 应给出可行路线（零孤立死锁）")
            if not params.teleport_enabled and any(
                step.action == ACTION_TELEPORT for step in plan.steps
            ):
                raise AssertionError(f"{name}/{label}: 无瞬移能力时不得规划 TELEPORT 步骤")
            if not planner.reachable_platforms(lower.plat_id):
                raise AssertionError(f"{name}/{label}: reachable_platforms 不应为空")

    # 自动航点：平地图按 spawn_profile 从刷怪点生成猎区航点；缺刷怪数据时优雅返回空。
    flat_compiled = compile_map(flat_payload, tp_on)
    with tempfile.TemporaryDirectory() as tmp:
        spawns = {
            "spawns": [
                {"mob_id": 100100, "x": 300, "cy": 300},
                {"mob_id": 100100, "x": 360, "cy": 300},
                {"mob_id": 120100, "x": 800, "cy": 360},
            ]
        }
        (_Path(tmp) / "1.json").write_text(json.dumps(spawns), encoding="utf-8")
        waypoints, stats = auto_waypoints_for_map(flat_compiled, 1, spawns_root=tmp)
        if not waypoints:
            raise AssertionError(f"有刷怪数据时应自动生成航点: {stats}")
        for wp in waypoints:
            platform = flat_compiled.platform(int(wp["plat_id"]))
            if platform is None or not platform.is_main:
                raise AssertionError(f"自动航点应落在主平台上: {wp}")
        missing, miss_stats = auto_waypoints_for_map(flat_compiled, 999999, spawns_root=tmp)
        if missing or miss_stats.get("reason") != "no_spawns":
            raise AssertionError(f"无刷怪数据时应优雅返回空: {missing} {miss_stats}")
    return "多层梯绳图/低落差平地图 × 有/无瞬移：编译与寻路均正常；自动航点生成与缺失降级正常"


_TESTS = (
    ("merge", merge_semantics),
    ("decor", decor_removal),
    ("walk_drop", walk_and_drop_edges),
    ("jump", jump_edges),
    ("jump_collision", jump_source_collision),
    ("jump_tolerance", jump_takeoff_tolerance),
    ("down_jump", down_jump_edges),
    ("down_jump_priority", planner_down_jump_priority),
    ("down_jump_closure", down_jump_closure),
    ("landing_margin", landing_margins),
    ("fall_from_edge", fall_edges_from_edge),
    ("rope_reach", rope_grab_reach),
    ("inertia_runup", inertia_runup),
    ("edge_unique", edge_uniqueness),
    ("scc", scc_production_map),
    ("ant_tunnel_uplink", ant_tunnel_uplink),
    ("physics_binding", physics_profile_binding),
    ("teleport_edges", teleport_edges),
    ("teleport_planner", teleport_planner_fallback),
    ("teleport_reach", teleport_reachability),
    ("rope", rope_edges),
    ("rope_analytic", rope_analytic_kinematics),
    ("params", params_driven),
    ("physics", physics_driven),
    ("json", json_roundtrip),
    ("parity", plat_id_parity),
    ("real_maps", real_map_edges),
    ("purity", module_purity),
    ("plan_y_gate", planner_y_gate),
    ("plan_basic", planner_basic_path),
    ("plan_rope", planner_rope_mid),
    ("plan_rope_tail", planner_rope_exit_tail),
    ("plan_penalty", planner_failure_penalty),
    ("plan_stall_penalty", planner_stall_failure_prompt_penalty),
    ("plan_climb_pref", planner_climb_preference),
    ("plan_approach", planner_approach_cost),
    ("plan_rope_variant", planner_rope_variant_failure_fallback),
    ("plan_contract", planner_contract),
    ("cache_signature", cache_signature),
    ("cache_levels", cache_three_levels),
    ("cache_invalidation", cache_invalidation),
    ("cache_parse_only", cache_parse_only),
    ("plan_component", planner_component_gate),
    ("planner_reachability", planner_reachability),
    ("spawn_waypoints", spawn_waypoints_generation),
    ("cross_map", cross_map_types_generic),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T3.1 离线地图编译器单元测试")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _TESTS:
        if args.only and name != args.only:
            continue
        try:
            print(f"[PASS] {name}: {test()}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
