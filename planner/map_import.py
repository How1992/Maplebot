"""离线地图补齐（T3.1 数据前置）：把外部 WZ 导出补进 ``data/maps``。

为什么需要：``data/maps`` 是离线构图器的唯一输入；缺图的地图上 ``plat_id`` 恒为 None，
第 4 层 Combat 的站姿门禁会永远拦住出招（只能跑图不能打怪）。本模块把缺口补齐，
并且**绝不覆盖已有地图**（除非显式 ``--force``）。

数据源优先级（已在 578 张既有地图上交叉校验过字段顺序）：

1. ``classic-705-maps.json``：footholds + ladder_ropes + portals + miniMap + 名称/区域/VR，
   信息最全（有绳梯）；
2. ``out/data/map_footholds.csv`` + ``map_portals.csv`` + ``maps.json``：
   只有 footholds/portals，**没有绳梯几何**（out 里只有 ``ladder_rope_count`` 计数）；
3. 修炼场变体（``910060001~004`` 这类同布局副本）的绳梯从基图 ``<前缀>000`` 继承，
   前提是基图存在且绳梯数量与元数据一致。

产物格式与既有 ``data/maps/<id>.json`` 完全一致（footholds/portals/ladders/minimap/...），
写完立即用 :class:`world.platform.PlatformMap` 与 :func:`planner.map_compiler.compile_map_file`
各跑一遍，编译不过就回滚，绝不留下坏图。

运行：
    python -m planner.map_import --check                # 校验字段顺序（拿既有地图对照）
    python -m planner.map_import --missing --dry-run    # 列出缺口与数据源
    python -m planner.map_import --missing              # 真正写入
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP_ROOT = _PROJECT_ROOT / "data" / "maps"
DEFAULT_OUT = Path(r"D:\Xmapauto\out")
DEFAULT_CLASSIC = Path(r"C:\Users\Administrator\Desktop\map_assets\classic-705-maps.json")

# classic 的 foothold 是 9 元扁平数组：x1,y1,x2,y2,layer,group,index,prev,next
_CLASSIC_FOOTHOLD_FIELDS = 9


@dataclass
class ImportPlan:
    """一张地图的导入计划（写盘前可 dry-run 查看）。"""

    map_id: str
    record: dict
    source: str
    notes: list[str] = field(default_factory=list)

    @property
    def footholds(self) -> int:
        return len(self.record.get("footholds") or [])

    @property
    def ladders(self) -> int:
        return len(self.record.get("ladders") or [])

    @property
    def portals(self) -> int:
        return len(self.record.get("portals") or [])


# ---------------------------------------------------------------------------
# 数据源加载
# ---------------------------------------------------------------------------


def load_classic(path: Path = DEFAULT_CLASSIC) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("maps") or {}


def load_csv_rows(path: Path) -> dict[str, list[dict]]:
    """按 map_id 分组的 CSV 行。"""
    if not path.is_file():
        return {}
    grouped: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault(str(row["map_id"]), []).append(row)
    return grouped


def load_map_meta(path: Path) -> dict:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


# ---------------------------------------------------------------------------
# 字段转换
# ---------------------------------------------------------------------------


def footholds_from_classic(items: list) -> list[dict]:
    result: list[dict] = []
    for item in items or ():
        if not isinstance(item, (list, tuple)) or len(item) < _CLASSIC_FOOTHOLD_FIELDS:
            continue
        try:
            x1, y1, x2, y2 = (int(item[0]), int(item[1]), int(item[2]), int(item[3]))
            prev, nxt = int(item[7]), int(item[8])
        except (TypeError, ValueError):
            continue
        result.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "prev": prev, "next": nxt})
    return result


def footholds_from_csv(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    for row in rows:
        try:
            result.append(
                {
                    "x1": int(row["x1"]),
                    "y1": int(row["y1"]),
                    "x2": int(row["x2"]),
                    "y2": int(row["y2"]),
                    "prev": int(row.get("prev") or 0),
                    "next": int(row.get("next") or 0),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return result


def portals_from_classic(items: list) -> list[dict]:
    result: list[dict] = []
    for item in items or ():
        if not isinstance(item, dict):
            continue
        try:
            result.append(
                {
                    "x": int(item["x"]),
                    "y": int(item["y"]),
                    "pn": str(item.get("pn", "")),
                    "pt": int(item.get("pt", 0) or 0),
                    "tm": int(item.get("tm", 0) or 0),
                    "tn": str(item.get("tn", "")),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return result


def portals_from_csv(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    for row in rows:
        try:
            result.append(
                {
                    "x": int(row["x"]),
                    "y": int(row["y"]),
                    "pn": str(row.get("name") or ""),
                    "pt": int(row.get("type") or 0),
                    "tm": int(row.get("target_map") or 0),
                    "tn": str(row.get("target_portal") or ""),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return result


def ladders_from_classic(items: list) -> list[dict]:
    result: list[dict] = []
    for item in items or ():
        if not isinstance(item, dict):
            continue
        try:
            result.append(
                {
                    "x": int(item["x"]),
                    "y1": int(item["y1"]),
                    "y2": int(item["y2"]),
                    "l": int(item.get("l", 0) or 0),
                    "page": int(item.get("page", 0) or 0),
                    "uf": int(item.get("uf", 1) or 1),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return result


def minimap_from_classic(node: dict | None) -> dict | None:
    """classic ``miniMap`` → 工程 ``minimap`` 段（camelCase → snake_case）。"""
    if not isinstance(node, dict):
        return None
    canvas = node.get("canvas") or {}

    def _f(*keys: str) -> float | None:
        for key in keys:
            if key in node and node[key] not in (None, ""):
                try:
                    return float(node[key])
                except (TypeError, ValueError):
                    continue
        return None

    width = _f("width")
    height = _f("height")
    center_x = _f("centerX", "center_x")
    center_y = _f("centerY", "center_y")
    mag = _f("mag")
    if None in (width, height, center_x, center_y, mag):
        return None
    try:
        canvas_w = int(float(canvas.get("width")))
        canvas_h = int(float(canvas.get("height")))
    except (TypeError, ValueError):
        return None
    return {
        "width": float(width),
        "height": float(height),
        "center_x": float(center_x),
        "center_y": float(center_y),
        "mag": float(mag),
        "canvas_width": canvas_w,
        "canvas_height": canvas_h,
        "derived_from_bounds": False,
    }


def minimap_from_meta(entry: dict | None) -> dict | None:
    if not isinstance(entry, dict):
        return None
    try:
        return {
            "width": float(entry["width"]),
            "height": float(entry["height"]),
            "center_x": float(entry["center_x"]),
            "center_y": float(entry["center_y"]),
            "mag": float(entry["mag"]),
            "canvas_width": int(entry["canvas_w"]),
            "canvas_height": int(entry["canvas_h"]),
            "derived_from_bounds": bool(entry.get("derived", False)),
        }
    except (KeyError, TypeError, ValueError):
        return None


def donor_ladders(map_id: str, map_root: Path, expected: int) -> tuple[list[dict], str]:
    """修炼场变体：从同布局基图 ``<前缀>000`` 继承绳梯。"""
    if expected <= 0 or len(map_id) < 4:
        return [], ""
    donor_id = f"{map_id[:-3]}000"
    if donor_id == map_id:
        return [], ""
    donor_path = map_root / f"{donor_id}.json"
    if not donor_path.is_file():
        return [], f"绳梯缺数据（期望 {expected}，基图 {donor_id} 不存在）"
    try:
        donor = json.loads(donor_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], f"绳梯缺数据（基图 {donor_id} 读取失败）"
    ladders = donor.get("ladders") or []
    if len(ladders) != expected:
        return [], f"绳梯缺数据（基图 {donor_id} 有 {len(ladders)}，期望 {expected}，不继承）"
    return list(ladders), f"绳梯继承自基图 {donor_id}"


# ---------------------------------------------------------------------------
# 计划与校验
# ---------------------------------------------------------------------------


def _png_size(path: Path) -> tuple[int, int] | None:
    """只读 PNG 头拿尺寸：构图层严禁 import cv2 等截图/图像库（分层铁律）。"""
    try:
        with path.open("rb") as handle:
            header = handle.read(24)
    except OSError:
        return None
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return None
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    if width <= 0 or height <= 0:
        return None
    return width, height


def minimap_from_png(map_id: str, record: dict, out_root: Path) -> dict | None:
    """无可信小地图参数但确有底图时，按「底图尺寸 + VR 边界」推导（标记 derived）。"""
    candidates = (
        _PROJECT_ROOT / "data" / "client" / "minimap_images" / f"{map_id}.png",
        out_root / "minimaps" / f"{map_id}.png",
    )
    for path in candidates:
        if not path.is_file():
            continue
        size = _png_size(path)
        if size is None:
            continue
        width, height = size
        return {
            "width": float(record["world_w"]),
            "height": float(record["world_h"]),
            "center_x": float(-record["vr_left"]),
            "center_y": float(-record["vr_top"]),
            "mag": 1.0,
            "canvas_width": int(width),
            "canvas_height": int(height),
            "derived_from_bounds": True,
        }
    return None


def _overlap(candidate: list[dict], reference: list[dict]) -> float:
    """候选 foothold 集合被参考集合覆盖的比例（用于判断版本是否一致）。"""
    want = {(item["x1"], item["y1"], item["x2"], item["y2"]) for item in reference}
    got = {(item["x1"], item["y1"], item["x2"], item["y2"]) for item in candidate}
    if not want or not got:
        return 0.0
    return len(want & got) / len(want)


def build_plan(
    map_id: str,
    *,
    classic: dict,
    csv_footholds: dict,
    csv_portals: dict,
    map_meta: dict,
    minimap_meta: dict,
    map_root: Path,
    out_root: Path = DEFAULT_OUT,
) -> ImportPlan | None:
    """组装一张地图。

    取源裁决（已用 576 张既有地图实测）：
    - **footholds / portals 一律用 CSV**：实测 ``data/maps ⊆ map_footholds.csv``（100%），
      差额只是原管线过滤掉的极小装饰段；而 classic 是老客户端，部分地图仅 31% 重合；
    - **绳梯只有 classic 有**：必须用 foothold 重合率 ≥95% 作为版本一致的门槛，
      不一致就改从同布局基图继承，都没有就留空并记录告警；
    - **小地图参数**优先取工程内 ``minimap_meta.json``（与既有地图同源），其次 classic ``miniMap``。
    """
    meta = map_meta.get(map_id) or {}
    entry = classic.get(map_id)
    notes: list[str] = []

    footholds = footholds_from_csv(csv_footholds.get(map_id, []))
    if not footholds:
        # CSV 缺失时才退回 classic（并记录，提醒用户几何可能来自旧版本）。
        footholds = footholds_from_classic((entry or {}).get("footholds"))
        if footholds:
            notes.append("footholds 来自 classic-705（旧客户端，坐标可能偏移）")
    if not footholds:
        return None

    portals = portals_from_csv(csv_portals.get(map_id, []))
    if not portals and entry is not None:
        portals = portals_from_classic(entry.get("portals"))

    source = "out-csv"
    expected_ladders = int(meta.get("ladder_rope_count", 0) or 0)
    ladders: list[dict] = []
    if expected_ladders > 0 and entry is not None:
        classic_ladders = ladders_from_classic(entry.get("ladder_ropes"))
        classic_footholds = footholds_from_classic(entry.get("footholds"))
        agreement = _overlap(classic_footholds, footholds)
        if classic_ladders and agreement >= 0.95:
            ladders = classic_ladders
            notes.append(f"绳梯来自 classic（与当前客户端重合 {agreement:.0%}）")
            source = "out-csv+classic-ladder"
        else:
            notes.append(f"classic 绳梯不采用（重合仅 {agreement:.0%}）")
    if expected_ladders > 0 and not ladders:
        inherited, note = donor_ladders(map_id, map_root, expected_ladders)
        ladders = inherited
        if note:
            notes.append(note)
            if inherited:
                source = "out-csv+donor-ladder"
    if expected_ladders > 0 and not ladders and not any("绳梯" in note for note in notes):
        notes.append(f"绳梯缺数据（期望 {expected_ladders}）")

    minimap = minimap_from_meta(minimap_meta.get(map_id))
    if minimap is None and entry is not None:
        minimap = minimap_from_classic(entry.get("miniMap"))
    if entry is not None and _int(entry.get("vr_left")) is not None:
        vr_left = _int(entry.get("vr_left"))
        vr_top = _int(entry.get("vr_top"))
        vr_right = _int(entry.get("vr_right"))
        vr_bottom = _int(entry.get("vr_bottom"))
        name = str(entry.get("name") or meta.get("map_name") or map_id)
        region = str(entry.get("region") or meta.get("street") or "")
    else:
        vr_left = _int(meta.get("left"))
        vr_top = _int(meta.get("top"))
        vr_right = _int(meta.get("right"))
        vr_bottom = _int(meta.get("bottom"))
        name = str(meta.get("map_name") or map_id)
        region = str(meta.get("street") or "")

    if None in (vr_left, vr_top, vr_right, vr_bottom):
        notes.append("缺少 VR 边界，按 footholds 包围盒兜底")
        xs = [value for item in footholds for value in (item["x1"], item["x2"])]
        ys = [value for item in footholds for value in (item["y1"], item["y2"])]
        vr_left, vr_right = min(xs) - 200, max(xs) + 200
        vr_top, vr_bottom = min(ys) - 200, max(ys) + 200

    record = {
        "map_id": map_id,
        "name": name,
        "region": region,
        "description": str(meta.get("map_desc") or ""),
        "vr_left": vr_left,
        "vr_top": vr_top,
        "vr_right": vr_right,
        "vr_bottom": vr_bottom,
        "world_w": vr_right - vr_left,
        "world_h": vr_bottom - vr_top,
        "footholds": footholds,
        "portals": portals,
        "ladders": ladders,
        "geometry_ready": True,
        "client_meta": {"foothold_count": len(footholds)},
        "geometry_note": f"imported:{source}",
    }
    if minimap is not None:
        record["minimap"] = minimap
    else:
        derived = minimap_from_png(map_id, record, out_root)
        if derived is not None:
            record["minimap"] = derived
            notes.append("小地图按底图尺寸 + VR 边界推导（derived_from_bounds）")
        else:
            notes.append("无小地图参数（该图小地图定位会降级，仍可加载拓扑）")
    return ImportPlan(map_id=map_id, record=record, source=source, notes=notes)


def _int(value) -> int | None:
    try:
        if value in (None, ""):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def validate(record: dict, map_root: Path, *, compile_check: bool = True) -> list[str]:
    """写盘前校验：PlatformMap 能加载 + 编译器能过。返回问题列表。"""
    problems: list[str] = []
    import tempfile

    from world.platform import PlatformMap

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{record['map_id']}.json"
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        try:
            platform_map = PlatformMap.load(int(record["map_id"]), Path(tmp))
        except Exception as exc:
            return [f"PlatformMap 加载失败：{type(exc).__name__}: {exc}"]
        if not platform_map.platforms:
            problems.append("PlatformMap 无平台")
        if compile_check:
            try:
                from planner.map_compiler import compile_map_file, load_compiler_params

                params = load_compiler_params()
                compiled = compile_map_file(int(record["map_id"]), params, Path(tmp))
            except Exception as exc:
                problems.append(f"编译失败：{type(exc).__name__}: {exc}")
            else:
                edges = len(getattr(compiled, "edges", ()) or ())
                platforms = len(getattr(compiled, "platforms", ()) or ())
                if edges == 0 and platforms > 1:
                    problems.append("编译结果无可用边（可能全是孤立装饰）")
                elif edges == 0:
                    # 单平台小店/入口图（如 104000004）本就无边，能加载即合格。
                    pass
    return problems


def write_plan(plan: ImportPlan, map_root: Path, *, dry_run: bool = False, compile_check: bool = True) -> list[str]:
    problems = validate(plan.record, map_root, compile_check=compile_check)
    if problems:
        return problems
    if dry_run:
        return []
    map_root.mkdir(parents=True, exist_ok=True)
    target = map_root / f"{plan.map_id}.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan.record, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return []


def missing_ids(map_root: Path, out_root: Path) -> list[str]:
    have = {path.stem for path in map_root.glob("*.json")}
    candidates = {path.stem for path in (out_root / "mcp").glob("*.json")}
    return sorted(
        (name for name in candidates - have if name.lstrip("-").isdigit()),
        key=int,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="补齐 data/maps 缺失地图")
    parser.add_argument("--map-root", default=str(DEFAULT_MAP_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--classic", default=str(DEFAULT_CLASSIC))
    parser.add_argument("--ids", default=None, help="逗号分隔的指定地图")
    parser.add_argument("--missing", action="store_true", help="自动检测 out/mcp 相对于 data/maps 的缺口")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="允许覆盖已存在的地图")
    parser.add_argument("--no-compile-check", action="store_true", help="只校验 PlatformMap，不跑编译器")
    parser.add_argument("--check", action="store_true", help="对照既有地图校验 foothold 字段顺序")
    args = parser.parse_args(argv)

    map_root = Path(args.map_root)
    out_root = Path(args.out_root)
    classic = load_classic(Path(args.classic))
    csv_footholds = load_csv_rows(out_root / "data" / "map_footholds.csv")
    csv_portals = load_csv_rows(out_root / "data" / "map_portals.csv")
    map_meta = load_map_meta(out_root / "data" / "maps.json")
    minimap_meta = json.loads(
        (_PROJECT_ROOT / "data" / "client" / "minimap_meta.json").read_text(encoding="utf-8")
    ).get("maps") or {}

    if args.check:
        return _check_field_order(classic, map_root, csv_footholds)

    if args.ids:
        ids = [item.strip() for item in args.ids.split(",") if item.strip()]
    elif args.missing:
        ids = missing_ids(map_root, out_root)
    else:
        parser.error("需要 --ids 或 --missing")

    written = skipped = failed = 0
    for map_id in ids:
        target = map_root / f"{map_id}.json"
        if target.is_file() and not args.force:
            print(f"[skip] {map_id}: 已存在（--force 可覆盖）")
            skipped += 1
            continue
        plan = build_plan(
            map_id,
            classic=classic,
            csv_footholds=csv_footholds,
            csv_portals=csv_portals,
            map_meta=map_meta,
            minimap_meta=minimap_meta,
            map_root=map_root,
            out_root=out_root,
        )
        if plan is None:
            print(f"[skip] {map_id}: 无 foothold 数据（占位图/未导出）")
            skipped += 1
            continue
        problems = write_plan(
            plan, map_root, dry_run=args.dry_run, compile_check=not args.no_compile_check
        )
        if problems:
            print(f"[fail] {map_id}: {'；'.join(problems)}")
            failed += 1
            continue
        written += 1
        minimap_note = "有" if plan.record.get("minimap") else "无"
        extra = f" | {'；'.join(plan.notes)}" if plan.notes else ""
        print(
            f"[{'plan' if args.dry_run else 'ok'}] {map_id} {plan.record['name']} "
            f"({plan.source}) fh={plan.footholds} portal={plan.portals} "
            f"ladder={plan.ladders} minimap={minimap_note}{extra}"
        )
    print(f"\n汇总：写入 {written} / 跳过 {skipped} / 失败 {failed}（共 {len(ids)}）")
    return 1 if failed else 0


def _check_field_order(classic: dict, map_root: Path, csv_footholds: dict) -> int:
    """拿 data/maps 里已有的地图对照，判断哪个数据源与当前客户端一致。

    只看 foothold 四点集合的重合率：``classic-705`` 是老客户端导出，
    ``out/data/map_footholds.csv`` 来自当前客户端导出——两者可能坐标不同，
    必须用重合率裁决，**不能凭假设选源**。
    """
    stats = {"classic": [0, 0, 0.0], "csv": [0, 0, 0.0]}  # 对照数, 达标数, 平均重合

    def _ratio(existing: list, generated: list[dict]) -> float | None:
        want = {
            (int(item["x1"]), int(item["y1"]), int(item["x2"]), int(item["y2"]))
            for item in existing
            if isinstance(item, dict) and {"x1", "y1", "x2", "y2"} <= set(item)
        }
        got = {(item["x1"], item["y1"], item["x2"], item["y2"]) for item in generated}
        if not want or not got:
            return None
        return len(want & got) / len(want)

    for path in sorted(map_root.glob("*.json")):
        map_id = path.stem
        try:
            existing = json.loads(path.read_text(encoding="utf-8")).get("footholds") or []
        except (OSError, ValueError):
            continue
        for name, generated in (
            ("classic", footholds_from_classic((classic.get(map_id) or {}).get("footholds"))),
            ("csv", footholds_from_csv(csv_footholds.get(map_id, []))),
        ):
            if not generated:
                continue
            ratio = _ratio(existing, generated)
            if ratio is None:
                continue
            bucket = stats[name]
            bucket[0] += 1
            bucket[2] += ratio
            if ratio >= 0.95:
                bucket[1] += 1

    for name, (total, passed, accumulated) in stats.items():
        if total:
            print(
                f"{name}: 对照 {total} 张，重合≥95% 的 {passed} 张，"
                f"平均重合 {accumulated / total:.1%}"
            )
        else:
            print(f"{name}: 无可对照地图")
    winner = max(stats.items(), key=lambda item: (item[1][1], item[1][2] / max(1, item[1][0])))
    print(f"\n推荐数据源：{winner[0]}")
    return 0 if winner[1][1] else 1


if __name__ == "__main__":
    sys.exit(main())
