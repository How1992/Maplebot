"""T6.1 配置读写助手：原子落盘 + 航点 / 禁用边 / 硬件配置。

UI 只做小体积 JSON 的编辑与原子写；引擎侧通过 ``reload_*`` 指令重新读取，
不在 UI 线程碰任何引擎对象。所有写入走「同目录临时文件 + ``os.replace``」，
进程被杀也不会留下半截 JSON。
"""

from __future__ import annotations

import json
import os
import tempfile

from pathlib import Path
from typing import Any, Iterable

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_WAYPOINT_PATH = CONFIG_DIR / "waypoints.json"
DEFAULT_EDGE_BLACKLIST_PATH = CONFIG_DIR / "edge_blacklist.json"
DEFAULT_HARDWARE_PROFILE_PATH = CONFIG_DIR / "hardware_profile.json"
DEFAULT_PHYSICS_PROFILE_PATH = CONFIG_DIR / "physics_profile.json"
DEFAULT_CHARACTER_PROFILE_PATH = CONFIG_DIR / "character_profile.json"
DEFAULT_GUARD_PROFILE_PATH = CONFIG_DIR / "guard_profile.json"

_GUARD_DEFAULT_COMMENT = (
    "防挂机怪物守卫（Guard Mob）配置。enabled 默认关闭，确认模板/YOLO 类别就绪后再开启；"
    "guards[] 中的怪物名称、类别、关键词全部按当前模型/地图配置，生产代码不硬编码。"
)

# 禁用边的身份：与 planner.path_planner.EdgeKey 同构，但本模块保持纯 JSON，不 import 算法层。
EdgeKeyTuple = tuple[str, int | None, int | None, int | None]

_HARDWARE_DEFAULTS: dict[str, Any] = {
    "mode": "dual",
    "transport": "ch9329",
    "port": "COM3",
    "baudrate": 115200,
    "dry_run": False,
    "wire_delay_ms": 2.0,
    "single_window_title": "冒险岛怀旧服",
    "single_window_process": "",
    "single_window_handle": 0,
}


def read_json(path: Path | str, default: Any = None) -> Any:
    """读取 JSON；文件缺失或损坏时返回 ``default``（UI 展示不应被坏配置打断）。"""
    target = Path(path)
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json_atomic(path: Path | str, data: Any) -> Path:
    """临时文件 + ``os.replace`` 原子写；失败时清掉临时文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


# ---- 航点 -----------------------------------------------------------------


def load_map_waypoints(
    map_id: int | None, path: Path | str | None = None
) -> list[dict[str, Any]]:
    """读取某张图的航点原始字典列表（非法条目跳过，不抛异常）。"""
    if map_id is None:
        return []
    payload = read_json(path or DEFAULT_WAYPOINT_PATH, {}) or {}
    entry = (payload.get("maps") or {}).get(str(int(map_id))) or {}
    result: list[dict[str, Any]] = []
    for item in entry.get("waypoints") or ():
        if not isinstance(item, dict):
            continue
        try:
            waypoint = {
                "x": float(item["x"]),
                "plat_id": None if item.get("plat_id") is None else int(item["plat_id"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if item.get("y") is not None:
            waypoint["y"] = float(item["y"])
        if item.get("radius") is not None:
            waypoint["radius"] = float(item["radius"])
        if item.get("label"):
            waypoint["label"] = str(item["label"])
        result.append(waypoint)
    return result


def save_map_waypoints(
    map_id: int,
    waypoints: Iterable[dict[str, Any]],
    path: Path | str | None = None,
    *,
    name: str | None = None,
) -> Path:
    """写回某张图的航点，保留其它地图与文件头注释。"""
    target = Path(path) if path is not None else DEFAULT_WAYPOINT_PATH
    payload = read_json(target, {}) or {}
    if not isinstance(payload, dict):
        payload = {}
    maps = payload.get("maps")
    if not isinstance(maps, dict):
        maps = {}
        payload["maps"] = maps
    key = str(int(map_id))
    previous = maps.get(key) if isinstance(maps.get(key), dict) else {}
    entry: dict[str, Any] = {}
    final_name = name if name is not None else previous.get("name")
    if final_name:
        entry["name"] = str(final_name)
    entry["waypoints"] = [_clean_waypoint(item) for item in waypoints]
    maps[key] = entry
    payload.setdefault(
        "_comment",
        "按 map_id 分组的巡逻航点。plat_id 与离线编译器产物一致；x 是平台上的目标横坐标；"
        "radius 可省略（默认取 patrol.arrive_radius_px）。",
    )
    return write_json_atomic(target, payload)


def _clean_waypoint(item: dict[str, Any]) -> dict[str, Any]:
    waypoint: dict[str, Any] = {"x": round(float(item["x"]), 2)}
    if item.get("plat_id") is not None:
        waypoint["plat_id"] = int(item["plat_id"])
    if item.get("y") is not None:
        waypoint["y"] = round(float(item["y"]), 2)
    if item.get("radius") is not None:
        waypoint["radius"] = round(float(item["radius"]), 2)
    label = str(item.get("label") or "").strip()
    if label:
        waypoint["label"] = label
    return waypoint


# ---- 禁用边黑名单 ---------------------------------------------------------


def edge_key_to_list(key: EdgeKeyTuple) -> list[Any]:
    action, src, dst, rope = key
    return [str(action), src, dst, rope]


def edge_key_from_list(item: Any) -> EdgeKeyTuple | None:
    """``["WALK", 12, 13, null]`` → ``("WALK", 12, 13, None)``；非法返回 None。"""
    if not isinstance(item, (list, tuple)) or len(item) != 4:
        return None
    action, src, dst, rope = item
    try:
        return (
            str(action),
            None if src is None else int(src),
            None if dst is None else int(dst),
            None if rope is None else int(rope),
        )
    except (TypeError, ValueError):
        return None


def load_edge_blacklist(
    map_id: int | None, path: Path | str | None = None
) -> set[EdgeKeyTuple]:
    if map_id is None:
        return set()
    payload = read_json(path or DEFAULT_EDGE_BLACKLIST_PATH, {}) or {}
    items = (payload.get("maps") or {}).get(str(int(map_id))) or ()
    result: set[EdgeKeyTuple] = set()
    for item in items:
        key = edge_key_from_list(item)
        if key is not None:
            result.add(key)
    return result


def save_edge_blacklist(
    map_id: int,
    keys: Iterable[EdgeKeyTuple],
    path: Path | str | None = None,
) -> Path:
    target = Path(path) if path is not None else DEFAULT_EDGE_BLACKLIST_PATH
    payload = read_json(target, {}) or {}
    if not isinstance(payload, dict):
        payload = {}
    maps = payload.get("maps")
    if not isinstance(maps, dict):
        maps = {}
        payload["maps"] = maps
    cleaned = {edge_key_tuple(key) for key in keys}
    ordered = sorted(
        cleaned,
        key=lambda key: (
            key[0],
            -1 if key[1] is None else key[1],
            -1 if key[2] is None else key[2],
            -1 if key[3] is None else key[3],
        ),
    )
    if ordered:
        maps[str(int(map_id))] = [edge_key_to_list(key) for key in ordered]
    else:
        maps.pop(str(int(map_id)), None)
    payload.setdefault(
        "_comment",
        "T6.1 手动禁用的危险边（按 map_id）。键 = [动作, 源平台, 目标平台, 绳梯]；"
        "UI 保存后由 reload_edge_blacklist 热生效。",
    )
    return write_json_atomic(target, payload)


def edge_key_tuple(key: Iterable[Any]) -> EdgeKeyTuple:
    action, src, dst, rope = tuple(key)
    return (
        str(action),
        None if src is None else int(src),
        None if dst is None else int(dst),
        None if rope is None else int(rope),
    )


# ---- 防挂机怪物守卫配置（Guard Mob） -------------------------------------


def load_guard_profile_ui(path: Path | str | None = None) -> dict[str, Any]:
    """读取守卫配置并做完整 normalize；保留 ``_comment``，文件缺失回退默认关闭配置。"""
    from guard_profile import normalize_guard_profile

    target = Path(path) if path is not None else DEFAULT_GUARD_PROFILE_PATH
    raw = read_json(target, None)
    if raw is None:
        normalized = normalize_guard_profile({})
        normalized["_comment"] = _GUARD_DEFAULT_COMMENT
        return normalized
    if not isinstance(raw, dict):
        raise ValueError("守卫配置顶层必须是 JSON 对象")
    normalized = normalize_guard_profile(raw)
    comment = raw.get("_comment")
    if isinstance(comment, str) and comment.strip():
        normalized["_comment"] = comment
    return normalized


def save_guard_profile(
    data: dict[str, Any], path: Path | str | None = None
) -> Path:
    """校验并原子写守卫配置；非法类型/枚举/重复 key 抛可读 ValueError。"""
    from guard_profile import normalize_guard_profile

    if not isinstance(data, dict):
        raise ValueError("守卫配置必须是 JSON 对象")
    target = Path(path) if path is not None else DEFAULT_GUARD_PROFILE_PATH
    existing = read_json(target, {}) or {}
    comment = data.get("_comment")
    if not isinstance(comment, str) or not comment.strip():
        existing_comment = existing.get("_comment") if isinstance(existing, dict) else None
        comment = existing_comment if isinstance(existing_comment, str) else ""
    if not comment.strip():
        default_raw = (
            read_json(DEFAULT_GUARD_PROFILE_PATH, {})
            if target.resolve() != DEFAULT_GUARD_PROFILE_PATH.resolve()
            else {}
        )
        default_comment = (
            default_raw.get("_comment") if isinstance(default_raw, dict) else None
        )
        comment = (
            str(default_comment)
            if isinstance(default_comment, str) and default_comment.strip()
            else _GUARD_DEFAULT_COMMENT
        )
    normalized = normalize_guard_profile(data)
    payload: dict[str, Any] = {"_comment": comment}
    payload.update(normalized)
    return write_json_atomic(target, payload)


# ---- 物理标定结果 ---------------------------------------------------------

_PHYSICS_KEYS = frozenset(
    {
        "walk_speed",
        "obs_lag",
        "gravity",
        "jump_vy0",
        "safe_margin",
        "feet_offset",
        "measurement_step_px",
        "speed_pct",
    }
)


def save_physics_profile(
    values: dict[str, Any], path: Path | str | None = None
) -> Path:
    """把标定结果合并进 physics_profile.json（保留 compiler/navigator 等段）。"""
    target = Path(path) if path is not None else DEFAULT_PHYSICS_PROFILE_PATH
    payload = read_json(target, {}) or {}
    if not isinstance(payload, dict):
        payload = {}
    for key, value in values.items():
        if key not in _PHYSICS_KEYS or value is None:
            continue
        payload[key] = value
    if "walk_speed" in values or "jump_vy0" in values:
        # 至少跑速或跳跃完成即视为做过标定；UI 会同时写入手动确认项。
        payload["uncalibrated"] = False
    return write_json_atomic(target, payload)


# ---- 硬件配置 -------------------------------------------------------------

def load_hardware_profile(path: Path | str | None = None) -> dict[str, Any]:
    data = read_json(path or DEFAULT_HARDWARE_PROFILE_PATH, {}) or {}
    if not isinstance(data, dict):
        data = {}
    result = dict(_HARDWARE_DEFAULTS)
    for key, default in _HARDWARE_DEFAULTS.items():
        value = data.get(key, default)
        if isinstance(default, bool):
            result[key] = bool(value)
        elif isinstance(default, int):
            try:
                result[key] = int(value)
            except (TypeError, ValueError):
                result[key] = default
        elif isinstance(default, float):
            try:
                result[key] = float(value)
            except (TypeError, ValueError):
                result[key] = default
        else:
            result[key] = str(value)
    if str(result.get("mode", "dual")).strip().lower() not in ("dual", "single"):
        result["mode"] = "dual"
    return result


def save_hardware_profile(data: dict[str, Any], path: Path | str | None = None) -> Path:
    target = Path(path) if path is not None else DEFAULT_HARDWARE_PROFILE_PATH
    payload = dict(_HARDWARE_DEFAULTS)
    payload.update({key: value for key, value in data.items() if key in _HARDWARE_DEFAULTS})
    payload["_comment"] = "T6.1 硬件配置；串口/连接不能热插拔，修改后下次启动生效。"
    return write_json_atomic(target, payload)


_CHARACTER_DEFAULTS: dict[str, Any] = {
    "job_id": None,
    "job_name": "",
    "include_previous_jobs": True,
    "buff_renew_lead_sec": 5.0,
}


def load_character_profile(path: Path | str | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_CHARACTER_PROFILE_PATH
    raw = read_json(target, {}) or {}
    if not isinstance(raw, dict):
        raw = {}
    result = dict(_CHARACTER_DEFAULTS)
    try:
        result["job_id"] = None if raw.get("job_id") is None else int(raw["job_id"])
    except (TypeError, ValueError):
        result["job_id"] = None
    result["job_name"] = str(raw.get("job_name") or "").strip()
    result["include_previous_jobs"] = bool(raw.get("include_previous_jobs", True))
    try:
        lead = float(raw.get("buff_renew_lead_sec", _CHARACTER_DEFAULTS["buff_renew_lead_sec"]))
    except (TypeError, ValueError):
        lead = float(_CHARACTER_DEFAULTS["buff_renew_lead_sec"])
    result["buff_renew_lead_sec"] = max(0.0, min(120.0, lead))
    # 角色位移能力（瞬移等）与通用物理/模式覆盖解耦，随角色配置透传保存。
    if isinstance(raw.get("mobility"), dict):
        result["mobility"] = raw["mobility"]
    return result


def save_character_profile(data: dict[str, Any], path: Path | str | None = None) -> Path:
    target = Path(path) if path is not None else DEFAULT_CHARACTER_PROFILE_PATH
    payload = load_character_profile(target)
    for key in _CHARACTER_DEFAULTS:
        if key in data:
            payload[key] = data[key]
    payload["job_id"] = None if payload.get("job_id") is None else int(payload["job_id"])
    payload["job_name"] = str(payload.get("job_name") or "").strip()
    payload["include_previous_jobs"] = bool(payload.get("include_previous_jobs", True))
    payload["buff_renew_lead_sec"] = max(0.0, min(120.0, float(payload.get("buff_renew_lead_sec", 5.0))))
    if isinstance(data.get("mobility"), dict):
        payload["mobility"] = data["mobility"]
    return write_json_atomic(target, payload)
