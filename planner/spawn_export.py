"""从客户端 WZ Map IMG 的 ``life`` 节点导出怪物刷怪点到 ``data/spawns``。

输入：客户端 ``Data/Map``（传统 WZ IMG，例如 BeiDou-Client）中的 ``Map/Map*/<map_id>.img``。
输出：``data/spawns/<map_id>.json``，供 ``planner.spawn_waypoints`` 生成方案 A 的全图刷怪航点。

只导出 ``life`` 中 ``type == "m"`` 的怪物刷怪点（NPC 不导出）；保留每个刷怪点坐标、
所在 foothold、刷怪活动范围，不能用旧的 classic-705 数据替代当前客户端。

运行：
    python -m planner.spawn_export
    python -m planner.spawn_export --client-map-root "P:\\BeiDou_Shapes_v4_Release\\BeiDou-Client\\Data\\Map"
    python -m planner.spawn_export --all
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from vendor import ensure_paths

ensure_paths()
from src.vision.wz_map_reader import WzMapReader  # noqa: E402

from planner.map_compiler import DEFAULT_MAP_ROOT  # noqa: E402

DEFAULT_CLIENT_MAP_ROOT = Path(r"P:\BeiDou_Shapes_v4_Release\BeiDou-Client\Data\Map")
DEFAULT_PARSER_ROOT = _PROJECT_ROOT / "vendor" / "player_localization" / "wz_python_tool"
DEFAULT_SPAWN_ROOT = _PROJECT_ROOT / "data" / "spawns"
SCHEMA_VERSION = 1


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def extract_mob_spawns(reader: WzMapReader, map_id: int) -> list[dict] | None:
    """读取单张地图 WZ IMG 的 ``life`` 怪物刷怪点；地图文件不存在返回 None。"""
    path = reader.map_path(int(map_id))
    if not Path(path).is_file():
        return None
    WzKey, WzImage, _decode_canvas = reader._load_backend()  # noqa: SLF001
    image = WzImage.from_bytes(
        Path(path).read_bytes(),
        key=WzKey(reader.iv),
        name=Path(path).name,
    )
    root = image.parse()
    if getattr(image, "truncated", False):
        raise ValueError(f"WZ IMG 数据不完整: {path}")
    life = WzMapReader._child(root, "life")  # noqa: SLF001
    spawns: list[dict] = []
    for node in WzMapReader._sorted_children(life):  # noqa: SLF001
        values = WzMapReader._scalars(node)  # noqa: SLF001
        if str(values.get("type", "")).strip().lower() != "m":
            continue
        mob_id = _as_int(values.get("id"))
        if mob_id <= 0:
            continue
        x = _as_int(values.get("x"))
        y = _as_int(values.get("y"), x)
        cy = _as_int(values.get("cy"), y)
        spawns.append(
            {
                "mob_id": mob_id,
                "x": x,
                "y": y,
                "cy": cy,
                "fh": _as_int(values.get("fh")),
                "rx0": _as_int(values.get("rx0"), x),
                "rx1": _as_int(values.get("rx1"), x),
            }
        )
    return spawns


def _map_ids_from_root(root: Path) -> list[int]:
    result: list[int] = []
    for path in sorted(root.glob("*.json")):
        try:
            result.append(int(path.stem))
        except ValueError:
            continue
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从客户端 WZ Map IMG 导出怪物刷怪点")
    parser.add_argument("--client-map-root", default=str(DEFAULT_CLIENT_MAP_ROOT))
    parser.add_argument("--maps-root", default=str(DEFAULT_MAP_ROOT), help="需要导出刷怪点的地图清单目录")
    parser.add_argument("--out", default=str(DEFAULT_SPAWN_ROOT))
    parser.add_argument("--parser-root", default=str(DEFAULT_PARSER_ROOT))
    parser.add_argument("--all", action="store_true", help="导出客户端全部地图，而不是仅 data/maps 中已有的地图")
    args = parser.parse_args(argv)

    client_map_root = Path(args.client_map_root)
    if not client_map_root.is_dir():
        raise SystemExit(f"客户端 Map 目录不存在: {client_map_root}")
    if not Path(args.parser_root).is_dir():
        raise SystemExit(f"WZ 解析器目录不存在: {args.parser_root}")

    reader = WzMapReader(str(client_map_root), parser_root=args.parser_root)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.all:
        map_ids = list(reader.list_map_ids())
    else:
        map_ids = _map_ids_from_root(Path(args.maps_root))

    written = 0
    total_spawns = 0
    empty_maps = 0
    missing_maps = 0
    samples: dict[int, int] = {}
    for map_id in map_ids:
        try:
            spawns = extract_mob_spawns(reader, map_id)
        except Exception as exc:
            print(f"[warn] {map_id} 读取失败: {type(exc).__name__}: {exc}")
            continue
        if spawns is None:
            missing_maps += 1
            continue
        if not spawns:
            empty_maps += 1
            continue
        payload = {
            "schema": SCHEMA_VERSION,
            "map_id": str(int(map_id)),
            "source": "BeiDou-Client WZ Map IMG life",
            "mob_spawn_count": len(spawns),
            "spawns": spawns,
        }
        target = out_root / f"{int(map_id)}.json"
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        written += 1
        total_spawns += len(spawns)
        if int(map_id) in (104040000, 105050000, 105040300, 101040000, 100000203):
            samples[int(map_id)] = len(spawns)

    print(
        f"[spawn_export] 扫描 {len(map_ids)} 张，写出 {written} 张（共 {total_spawns} 个刷怪点），"
        f"无怪图 {empty_maps}，客户端缺图 {missing_maps} -> {out_root}"
    )
    if samples:
        print(f"[spawn_export] 重点地图刷怪点数: {samples}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
