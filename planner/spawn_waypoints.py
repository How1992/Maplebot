"""方案A：把 ``data/spawns/<map_id>.json`` 的刷怪点变成平台巡逻航点。

流程：
1. 读取 ``data/spawns/<map_id>.json`` 的怪物刷怪点；
2. 用离线编译器同一套平台合并结果，把刷怪点按 ``(x, cy)`` 投影到主平台；
3. 同一平台按横向间距聚成猎区（簇），每个猎区生成一个航点（``x`` 取簇中心并按平台边缘内缩）；
4. 用贪心最近邻给猎区排序，得到整张图的巡逻顺序；
5. 写入/合并到 ``config/waypoints.json``（有刷怪数据的地图覆盖为自动航点，其余地图保持原样）。
   多强连通分量地图保留全部航点，由运行时按角色所在可达区域自动裁剪。

所有阈值来自 ``config/spawn_profile.json``，缺字段直接报错。
运行：
    python -m planner.spawn_waypoints --dry-run
    python -m planner.spawn_waypoints
    python -m planner.spawn_waypoints --map-ids 104040000,105050000
"""

from __future__ import annotations

import argparse
import json
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from planner.map_compiler import (  # noqa: E402
    CompiledPlatform,
    DEFAULT_MAP_ROOT,
    build_platforms,
    build_ropes,
    classify_platforms,
    load_compiler_params,
)

DEFAULT_SPAWN_ROOT = _PROJECT_ROOT / "data" / "spawns"
DEFAULT_WAYPOINT_PATH = _PROJECT_ROOT / "config" / "waypoints.json"
DEFAULT_SPAWN_PROFILE = _PROJECT_ROOT / "config" / "spawn_profile.json"

_REQUIRED_KEYS = (
    "cluster_gap_px",
    "max_zone_width_px",
    "waypoint_edge_margin_px",
    "snap_y_tolerance_px",
    "max_waypoints_per_map",
)


@dataclass(frozen=True)
class SpawnParams:
    cluster_gap_px: float
    max_zone_width_px: float
    waypoint_edge_margin_px: float
    snap_y_tolerance_px: float
    max_waypoints_per_map: int

    def as_dict(self) -> dict:
        return {key: getattr(self, key) for key in _REQUIRED_KEYS}


def load_spawn_params(path: Path | str | None = None) -> SpawnParams:
    target = Path(path) if path is not None else DEFAULT_SPAWN_PROFILE
    payload = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"spawn_profile 缺少字段: {missing}")
    params = SpawnParams(
        cluster_gap_px=float(payload["cluster_gap_px"]),
        max_zone_width_px=float(payload["max_zone_width_px"]),
        waypoint_edge_margin_px=float(payload["waypoint_edge_margin_px"]),
        snap_y_tolerance_px=float(payload["snap_y_tolerance_px"]),
        max_waypoints_per_map=max(1, int(payload["max_waypoints_per_map"])),
    )
    if params.cluster_gap_px <= 0 or params.max_zone_width_px <= 0:
        raise ValueError("cluster_gap_px / max_zone_width_px 必须为正")
    if params.waypoint_edge_margin_px < 0 or params.snap_y_tolerance_px < 0:
        raise ValueError("waypoint_edge_margin_px / snap_y_tolerance_px 不得为负")
    return params


@dataclass(frozen=True)
class SpawnZone:
    plat_id: int
    x: float
    y: float
    spawn_count: int
    mob_ids: tuple[int, ...]

    def to_waypoint(self) -> dict:
        mobs = "/".join(str(mob_id) for mob_id in self.mob_ids[:2])
        if len(self.mob_ids) > 2:
            mobs += "等"
        return {
            "x": round(self.x, 1),
            "plat_id": self.plat_id,
            "label": f"自动刷怪:{mobs}",
        }


def _platforms_of(source) -> tuple[CompiledPlatform, ...]:
    """接受 ``CompiledMap`` 或平台序列；生成航点不需要编译全部边。"""
    if hasattr(source, "platforms"):
        return tuple(source.platforms)
    return tuple(source)


def _snap_platform(
    platforms: Iterable[CompiledPlatform],
    spawn: dict,
    tolerance: float,
) -> CompiledPlatform | None:
    x = float(spawn.get("x", 0.0))
    cy = float(spawn.get("cy", spawn.get("y", 0.0)))
    candidates: list[tuple[float, CompiledPlatform]] = []
    for platform in platforms:
        if not platform.is_main:
            continue
        if not (platform.x_min <= x <= platform.x_max):
            continue
        surface = platform.surface_y_at(x)
        diff = abs(surface - cy)
        if diff <= tolerance:
            candidates.append((diff, platform))
    if not candidates:
        # 刷怪点偶尔在平台端点外 1~2px：允许在平台横向范围内轻微外扩后重试。
        for platform in platforms:
            if not platform.is_main:
                continue
            if not (platform.x_min - tolerance <= x <= platform.x_max + tolerance):
                continue
            clamped_x = min(max(x, platform.x_min), platform.x_max)
            diff = abs(platform.surface_y_at(clamped_x) - cy)
            if diff <= tolerance:
                candidates.append((diff, platform))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], abs(item[1].x_min - x)))
    return candidates[0][1]


def snap_spawns(
    platforms: Iterable[CompiledPlatform],
    spawns: Iterable[dict],
    params: SpawnParams,
) -> tuple[dict[int, list[dict]], list[dict]]:
    """刷怪点 → 平台；返回 ``{plat_id: [spawn...]}`` 与未吸附清单。"""
    items_platforms = _platforms_of(platforms)
    by_platform: dict[int, list[dict]] = {}
    unsnapped: list[dict] = []
    for spawn in spawns:
        platform = _snap_platform(items_platforms, spawn, params.snap_y_tolerance_px)
        if platform is None:
            unsnapped.append(spawn)
            continue
        item = dict(spawn)
        item["_plat_id"] = platform.plat_id
        by_platform.setdefault(platform.plat_id, []).append(item)
    return by_platform, unsnapped


def _platform_map(platforms: Iterable[CompiledPlatform]) -> dict[int, CompiledPlatform]:
    return {platform.plat_id: platform for platform in _platforms_of(platforms)}


def _clamp_to_platform(platform: CompiledPlatform, x: float, margin: float) -> float:
    low = platform.x_min + margin
    high = platform.x_max - margin
    if low > high:
        return (platform.x_min + platform.x_max) / 2.0
    return min(max(x, low), high)


def build_zones(
    platforms: Iterable[CompiledPlatform],
    spawns: Iterable[dict],
    params: SpawnParams,
) -> tuple[list[SpawnZone], list[dict]]:
    platform_items = _platforms_of(platforms)
    by_platform, unsnapped = snap_spawns(platform_items, spawns, params)
    platforms_by_id = _platform_map(platform_items)
    zones: list[SpawnZone] = []
    for plat_id, items in sorted(by_platform.items()):
        platform = platforms_by_id[plat_id]
        ordered = sorted(items, key=lambda item: float(item.get("x", 0.0)))
        clusters: list[list[dict]] = []
        current: list[dict] = []
        cluster_start_x = 0.0
        for item in ordered:
            x = float(item.get("x", 0.0))
            if not current:
                current = [item]
                cluster_start_x = x
                continue
            last_x = float(current[-1].get("x", 0.0))
            if (
                x - last_x > params.cluster_gap_px
                or x - cluster_start_x > params.max_zone_width_px
            ):
                clusters.append(current)
                current = [item]
                cluster_start_x = x
            else:
                current.append(item)
        if current:
            clusters.append(current)
        for cluster in clusters:
            xs = [float(item.get("x", 0.0)) for item in cluster]
            center_x = sum(xs) / len(xs)
            center_x = _clamp_to_platform(platform, center_x, params.waypoint_edge_margin_px)
            mob_ids = tuple(sorted({int(item.get("mob_id", 0)) for item in cluster if item.get("mob_id")}))
            zones.append(
                SpawnZone(
                    plat_id=plat_id,
                    x=center_x,
                    y=platform.surface_y_at(center_x),
                    spawn_count=len(cluster),
                    mob_ids=mob_ids,
                )
            )
    return zones, unsnapped


def _limit_zones(
    zones: list[SpawnZone],
    platforms: dict[int, CompiledPlatform],
    limit: int,
) -> list[SpawnZone]:
    if len(zones) <= limit:
        return zones
    merged = list(zones)
    while len(merged) > limit:
        best_index: tuple[int, int] | None = None
        best_distance = float("inf")
        for index in range(len(merged) - 1):
            a, b = merged[index], merged[index + 1]
            if a.plat_id != b.plat_id:
                continue
            distance = abs(a.x - b.x)
            if distance < best_distance:
                best_distance = distance
                best_index = (index, index + 1)
        if best_index is None:
            break
        first, second = best_index
        a, b = merged[first], merged[second]
        platform = platforms[a.plat_id]
        total = a.spawn_count + b.spawn_count
        x = (a.x * a.spawn_count + b.x * b.spawn_count) / max(1, total)
        merged[first] = SpawnZone(
            plat_id=a.plat_id,
            x=x,
            y=platform.surface_y_at(x),
            spawn_count=total,
            mob_ids=tuple(sorted(set(a.mob_ids) | set(b.mob_ids))),
        )
        del merged[second]
    if len(merged) <= limit:
        return merged
    # 跨平台仍超限：保留刷怪数最多的猎区，避免配置无限膨胀。
    merged.sort(key=lambda zone: (-zone.spawn_count, zone.plat_id, zone.x))
    kept = merged[:limit]
    kept.sort(key=lambda zone: (zone.plat_id, zone.x))
    return kept


def order_zones(zones: list[SpawnZone]) -> list[SpawnZone]:
    """贪心最近邻排序，减少全图巡逻的来回跳层。"""
    if len(zones) <= 1:
        return list(zones)
    remaining = list(zones)
    remaining.sort(key=lambda zone: (zone.y, zone.x))
    ordered = [remaining.pop(0)]
    while remaining:
        last = ordered[-1]
        best_index = min(
            range(len(remaining)),
            key=lambda index: (
                abs(remaining[index].x - last.x) + 1.25 * abs(remaining[index].y - last.y)
            ),
        )
        ordered.append(remaining.pop(best_index))
    return ordered


def generate_waypoints(
    platforms: Iterable[CompiledPlatform],
    spawns: list[dict],
    params: SpawnParams,
) -> tuple[list[dict], dict]:
    platform_items = _platforms_of(platforms)
    zones, unsnapped = build_zones(platform_items, spawns, params)
    platforms_by_id = _platform_map(platform_items)
    limited = _limit_zones(zones, platforms_by_id, params.max_waypoints_per_map)
    ordered = order_zones(limited)
    waypoints = [zone.to_waypoint() for zone in ordered]
    stats = {
        "spawns": len(spawns),
        "unsnapped": len(unsnapped),
        "zones": len(zones),
        "waypoints": len(waypoints),
        "platforms": len({zone.plat_id for zone in zones}),
    }
    return waypoints, stats


def _load_spawns(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    spawns = payload.get("spawns") if isinstance(payload, dict) else None
    if not isinstance(spawns, list):
        raise ValueError(f"刷怪点文件格式错误: {path}")
    return [item for item in spawns if isinstance(item, dict)]


def auto_waypoints_for_map(
    compiled_map,
    map_id: int,
    *,
    spawns_root: Path | str | None = None,
    spawn_profile_path: Path | str | None = None,
) -> tuple[list[dict], dict]:
    """已编译拓扑 + ``data/spawns/<map_id>.json`` → 按 ``spawn_profile`` 自动生成航点。

    供运行时在「该图没有手写航点」时按刷怪数据自动兜底巡逻；任何缺失/损坏
    （无刷怪文件、刷怪点无法投影到主平台、spawn_profile 缺失）都优雅返回
    空列表与原因，不抛异常、不阻塞主循环。
    """
    root = Path(spawns_root) if spawns_root is not None else DEFAULT_SPAWN_ROOT
    spawn_file = root / f"{int(map_id)}.json"
    if not spawn_file.is_file():
        return [], {"reason": "no_spawns"}
    try:
        spawns = _load_spawns(spawn_file)
        if not spawns:
            return [], {"reason": "no_spawns"}
        params = load_spawn_params(spawn_profile_path)
        waypoints, stats = generate_waypoints(compiled_map, spawns, params)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [], {"reason": f"error:{type(exc).__name__}"}
    if not waypoints:
        return [], {"reason": "no_zone", **stats}
    return waypoints, stats


def _build_entry(task: tuple) -> dict:
    """单张地图：刷怪点 → 猎区 → 巡逻航点。"""
    map_id, spawn_file, map_file, spawn_params, compiler_params = task
    try:
        spawns = _load_spawns(Path(spawn_file))
        if not spawns:
            return {"map_id": map_id, "skipped": "no_spawns"}
        payload = json.loads(Path(map_file).read_text(encoding="utf-8"))
        platforms = classify_platforms(
            build_platforms(payload, compiler_params),
            build_ropes(payload, compiler_params),
            compiler_params,
        )
        zones, unsnapped = build_zones(platforms, spawns, spawn_params)
        if not zones:
            return {
                "map_id": map_id,
                "skipped": "no_zone",
                "stats": {"spawns": len(spawns), "unsnapped": len(unsnapped)},
            }
        platforms_by_id = _platform_map(platforms)
        limited = _limit_zones(zones, platforms_by_id, spawn_params.max_waypoints_per_map)
        ordered = order_zones(limited)
        waypoints = [zone.to_waypoint() for zone in ordered]
        stats = {
            "spawns": len(spawns),
            "unsnapped": len(unsnapped),
            "zones": len(zones),
            "waypoints": len(waypoints),
            "platforms": len({zone.plat_id for zone in limited}),
        }
        return {
            "map_id": map_id,
            "name": str(payload.get("name") or f"地图 {map_id}"),
            "waypoints": waypoints,
            "stats": stats,
            "capped": len(zones) > spawn_params.max_waypoints_per_map,
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"map_id": map_id, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="方案A：刷怪点生成全图巡逻航点")
    parser.add_argument("--spawns-root", default=str(DEFAULT_SPAWN_ROOT))
    parser.add_argument("--maps-root", default=str(DEFAULT_MAP_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_WAYPOINT_PATH))
    parser.add_argument("--spawn-profile", default=str(DEFAULT_SPAWN_PROFILE))
    parser.add_argument("--map-ids", default="", help="逗号分隔；留空处理 spawns-root 下全部地图")
    parser.add_argument("--dry-run", action="store_true", help="只输出统计，不写 waypoints.json")
    args = parser.parse_args(argv)

    spawn_params = load_spawn_params(args.spawn_profile)
    compiler_params = load_compiler_params()
    spawns_root = Path(args.spawns_root)
    if not spawns_root.is_dir():
        raise SystemExit(f"刷怪点目录不存在: {spawns_root}")

    if args.map_ids.strip():
        map_ids = sorted({int(item.strip()) for item in args.map_ids.split(",") if item.strip()})
    else:
        map_ids = []
        for path in sorted(spawns_root.glob("*.json")):
            try:
                map_ids.append(int(path.stem))
            except ValueError:
                continue

    waypoint_path = Path(args.out)
    if waypoint_path.is_file():
        payload = json.loads(waypoint_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit(f"waypoints 文件格式错误: {waypoint_path}")
    else:
        payload = {"_comment": "按 map_id 分组的巡逻航点。plat_id 与离线编译器产物一致；x 是平台上的目标横坐标；radius 可省略（默认取 patrol.arrive_radius_px）。", "maps": {}}
    maps_section = payload.setdefault("maps", {})
    if not isinstance(maps_section, dict):
        raise SystemExit("waypoints.maps 必须是对象")

    tasks = []
    for map_id in map_ids:
        spawn_file = spawns_root / f"{map_id}.json"
        if not spawn_file.is_file():
            continue
        tasks.append(
            (
                map_id,
                str(spawn_file),
                str(Path(args.maps_root) / f"{map_id}.json"),
                spawn_params,
                compiler_params,
            )
        )

    results = [_build_entry(task) for task in tasks]

    total_maps = 0
    total_waypoints = 0
    total_unsnapped = 0
    total_spawns = 0
    capped_maps = 0
    samples: dict[int, dict] = {}
    for result in results:
        map_id = int(result["map_id"])
        if result.get("error"):
            print(f"[warn] {map_id} 生成失败: {result['error']}")
            continue
        stats = result.get("stats") or {}
        if result.get("skipped") == "no_zone":
            total_unsnapped += int(stats.get("unsnapped", 0))
            continue
        waypoints = result.get("waypoints") or []
        if not waypoints:
            continue
        total_maps += 1
        total_waypoints += len(waypoints)
        total_spawns += int(stats.get("spawns", 0))
        total_unsnapped += int(stats.get("unsnapped", 0))
        if result.get("capped"):
            capped_maps += 1
        if map_id in (104040000, 105050000, 105040300, 101040000):
            samples[map_id] = {
                "spawns": stats.get("spawns"),
                "waypoints": len(waypoints),
                "zones": stats.get("zones"),
                "unsnapped": stats.get("unsnapped"),
                "platforms": stats.get("platforms"),
            }
        if not args.dry_run:
            existing = maps_section.get(str(map_id)) if isinstance(maps_section.get(str(map_id)), dict) else {}
            entry = dict(existing)
            entry.setdefault("name", result.get("name") or f"地图 {map_id}")
            entry["waypoints"] = waypoints
            entry["source"] = "spawn_auto"
            maps_section[str(map_id)] = entry

    if not args.dry_run:
        # 先写临时文件再整体替换，避免生成中途留下半个 waypoints.json。
        temporary = waypoint_path.with_suffix(waypoint_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(waypoint_path)

    print(
        f"[spawn_waypoints] 地图 {total_maps}，刷怪点 {total_spawns}，生成航点 {total_waypoints}，"
        f"未吸附刷怪点 {total_unsnapped}，超上限合并地图 {capped_maps}，"
        f"{'dry-run ' if args.dry_run else ''}-> {waypoint_path}"
    )
    if samples:
        print(f"[spawn_waypoints] 重点地图: {samples}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
