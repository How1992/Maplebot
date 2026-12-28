"""角色位移能力（机动能力）配置加载：与通用物理/链路参数解耦。

优先级：
1. 显式传入的 ``section``（单测/热重载）；
2. ``character_profile.json`` 的 ``mobility`` 段；
3. 独立的 ``mobility_profile.json``；
4. 兼容回退到 ``physics_profile.json`` 的 ``teleport`` 段。

旧地图/旧物理段缺新几何字段时按 0 处理（不生成对应边），不在代码里写死距离门限。
"""

from __future__ import annotations

import json

from pathlib import Path

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_PHYSICS_PROFILE = DEFAULT_CONFIG_DIR / "physics_profile.json"
DEFAULT_CHARACTER_PROFILE = DEFAULT_CONFIG_DIR / "character_profile.json"
DEFAULT_MOBILITY_PROFILE = DEFAULT_CONFIG_DIR / "mobility_profile.json"

VALID_KINDS = ("none", "teleport")

_REQUIRED_KEYS = (
    "kind",
    "enabled",
    "key",
    "horizontal_dist_px",
    "vertical_enabled",
    "vertical_up_dist_px",
    "vertical_down_dist_px",
    "min_mp_pct",
    "cooldown_sec",
    "press_sec",
    "confirm_sec",
    "min_confirm_dist_px",
    "edge_penalty_px",
    "walk_accel_enabled",
    "walk_min_dist_px",
    "walk_edge_margin_px",
)

# 运行策略可选字段：旧配置/测试夹具缺省时按 Maple_xfeat 对应默认口径补齐；
# 真实 character_profile.json 会显式声明，便于后续调参。
_POLICY_FLOAT_DEFAULTS = {
    "walk_speed_scale_min": 0.8,
    "walk_prefer_margin_px": 8.0,
    "guard_sec": 0.35,
    "direction_pre_hold_sec": 0.025,
    "up_pre_hold_sec": 0.030,
    "up_post_hold_sec": 0.030,
    "vertical_prefer_min_rise_px": 75.0,
    "edge_cost_scale": 0.55,
    # MP 迟滞回差：低于 min_mp_pct 关闭瞬移后，回升到 min_mp_pct + 该余量才恢复。
    "mp_resume_margin_pct": 4.0,
}


def _read_dict(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def infer_config_dir(profile_path: Path | str | None) -> Path:
    """根据传入 profile 路径推断 config 目录（支持 mode_profiles/active_single.json）。"""
    if profile_path is None:
        return DEFAULT_CONFIG_DIR
    path = Path(profile_path).resolve()
    if path.parent.name == "mode_profiles":
        return path.parent.parent
    return path.parent


def disabled_mobility_params() -> dict:
    params = {
        "kind": "none",
        "enabled": False,
        "key": "",
        "horizontal_dist_px": 0.0,
        "vertical_enabled": False,
        "vertical_up_dist_px": 0.0,
        "vertical_down_dist_px": 0.0,
        "land_snap_px": 0.0,
        "vertical_land_snap_px": 0.0,
        "stand_max_vy_px": 0.0,
        "min_mp_pct": 0.0,
        "cooldown_sec": 0.0,
        "cooldown_min_sec": 0.0,
        "cooldown_max_sec": 0.0,
        "press_sec": 0.0,
        "press_min_sec": 0.0,
        "press_max_sec": 0.0,
        "confirm_sec": 0.0,
        "min_confirm_dist_px": 0.0,
        "edge_penalty_px": 0.0,
        "walk_accel_enabled": False,
        "walk_min_dist_px": 0.0,
        "walk_edge_margin_px": 0.0,
    }
    for key in _POLICY_FLOAT_DEFAULTS:
        params[key] = 0.0
    return params


def normalize_mobility_section(raw: dict | None) -> dict:
    """校验并归一化一段 mobility/teleport 配置；缺段返回 disabled。"""
    if not isinstance(raw, dict) or not raw:
        return disabled_mobility_params()
    # 旧 teleport 段无 kind，默认按 teleport 能力解析。
    data = dict(raw)
    if "kind" not in data:
        data["kind"] = "teleport"
    kind = str(data.get("kind") or "none").strip().lower()
    if kind not in VALID_KINDS:
        # 未实现的其他位移能力：保留配置字段但不生效、不阻塞主链路。
        result = disabled_mobility_params()
        result["kind"] = kind
        return result
    if kind == "none":
        return disabled_mobility_params()
    missing = [key for key in _REQUIRED_KEYS if key not in data]
    # 旧配置兼容：land_snap/vertical_land_snap/stand_max_vy 属后续新增几何/稳态字段。
    legacy_optional = {"land_snap_px", "vertical_land_snap_px", "stand_max_vy_px"}
    missing = [key for key in missing if key not in legacy_optional]
    if missing:
        raise ValueError(f"mobility 缺少字段: {missing}")
    enabled = bool(data["enabled"])
    key = str(data["key"] or "").strip().lower()
    if enabled and not key:
        raise ValueError("mobility.enabled=true 时 key 不能为空")
    cooldown_sec = float(data["cooldown_sec"])
    press_sec = float(data["press_sec"])
    params = {
        "kind": "teleport",
        "enabled": enabled,
        "key": key,
        "horizontal_dist_px": float(data["horizontal_dist_px"]),
        "vertical_enabled": bool(data["vertical_enabled"]),
        "vertical_up_dist_px": float(data["vertical_up_dist_px"]),
        "vertical_down_dist_px": float(data["vertical_down_dist_px"]),
        "land_snap_px": float(data.get("land_snap_px", 0.0)),
        "vertical_land_snap_px": float(data.get("vertical_land_snap_px", 0.0)),
        "stand_max_vy_px": float(data.get("stand_max_vy_px", 40.0)),
        "min_mp_pct": float(data["min_mp_pct"]),
        "cooldown_sec": cooldown_sec,
        "cooldown_min_sec": float(data.get("cooldown_min_sec", cooldown_sec)),
        "cooldown_max_sec": float(data.get("cooldown_max_sec", cooldown_sec)),
        "press_sec": press_sec,
        "press_min_sec": float(data.get("press_min_sec", press_sec)),
        "press_max_sec": float(data.get("press_max_sec", press_sec)),
        "confirm_sec": float(data["confirm_sec"]),
        "min_confirm_dist_px": float(data["min_confirm_dist_px"]),
        "edge_penalty_px": float(data["edge_penalty_px"]),
        "walk_accel_enabled": bool(data["walk_accel_enabled"]),
        "walk_min_dist_px": float(data["walk_min_dist_px"]),
        "walk_edge_margin_px": float(data["walk_edge_margin_px"]),
    }
    for key_name, default in _POLICY_FLOAT_DEFAULTS.items():
        params[key_name] = float(data.get(key_name, default))
    for field in (
        "horizontal_dist_px",
        "vertical_up_dist_px",
        "vertical_down_dist_px",
        "land_snap_px",
        "vertical_land_snap_px",
        "stand_max_vy_px",
        "min_mp_pct",
        "cooldown_sec",
        "cooldown_min_sec",
        "cooldown_max_sec",
        "press_sec",
        "press_min_sec",
        "press_max_sec",
        "confirm_sec",
        "min_confirm_dist_px",
        "edge_penalty_px",
        "walk_min_dist_px",
        "walk_edge_margin_px",
        *_POLICY_FLOAT_DEFAULTS.keys(),
    ):
        if params[field] < 0:
            raise ValueError(f"mobility.{field} 不得为负")
    if params["cooldown_max_sec"] < params["cooldown_min_sec"]:
        raise ValueError("mobility.cooldown_max_sec 不得小于 cooldown_min_sec")
    if params["press_max_sec"] < params["press_min_sec"]:
        raise ValueError("mobility.press_max_sec 不得小于 press_min_sec")
    if params["walk_speed_scale_min"] > 1.0:
        raise ValueError("mobility.walk_speed_scale_min 不得大于 1")
    if params["enabled"] and params["walk_accel_enabled"] and params["horizontal_dist_px"] > 0:
        # 允许最多一个平台安全边距的小幅过冲（落点仍由 walk_edge_margin_px 兜底），
        # 这样最后一段 100~150px 也能用瞬移推进，减少纯步行时间。
        min_walk = params["horizontal_dist_px"] - params["walk_edge_margin_px"]
        if params["walk_min_dist_px"] < min_walk:
            raise ValueError(
                "mobility.walk_min_dist_px 不得低于 horizontal_dist_px - walk_edge_margin_px"
            )
    return params


def job_supports_teleport(job_id, job_name: str = "") -> bool:
    """当前职业（含前置职业）是否拥有瞬移类移动技能。

    统一委托给 ``planner.skill_catalog.job_has_teleport_skill``：优先按技能目录
    判断，目录不可用时回退法师系职业判断；避免各处重复维护职业集合。
    """
    try:
        from planner.skill_catalog import job_has_teleport_skill

        return bool(job_has_teleport_skill(job_id, str(job_name or "")))
    except Exception:
        return False


def _tag_job_capability(params: dict, char_payload: dict) -> dict:
    result = dict(params)
    result["job_supports_teleport"] = job_supports_teleport(
        char_payload.get("job_id"), str(char_payload.get("job_name") or "")
    )
    return result


def load_mobility_config(
    *,
    profile_path: Path | str | None = None,
    character_profile_path: Path | str | None = None,
    mobility_profile_path: Path | str | None = None,
    section: dict | None = None,
) -> dict:
    """按优先级加载机动能力配置并归一化；文件加载时附带职业瞬移技能支持标记。"""
    if section is not None:
        return normalize_mobility_section(section)
    config_dir = infer_config_dir(profile_path)
    char_path = (
        Path(character_profile_path)
        if character_profile_path is not None
        else config_dir / "character_profile.json"
    )
    mob_path = (
        Path(mobility_profile_path)
        if mobility_profile_path is not None
        else config_dir / "mobility_profile.json"
    )
    char_payload = _read_dict(char_path)
    if isinstance(char_payload.get("mobility"), dict):
        return _tag_job_capability(
            normalize_mobility_section(char_payload["mobility"]), char_payload
        )
    mob_payload = _read_dict(mob_path)
    if isinstance(mob_payload.get("mobility"), dict):
        return _tag_job_capability(
            normalize_mobility_section(mob_payload["mobility"]), char_payload
        )
    if mob_payload and any(key in mob_payload for key in ("kind", "enabled", "horizontal_dist_px")):
        return _tag_job_capability(
            normalize_mobility_section(mob_payload), char_payload
        )
    phys_path = Path(profile_path) if profile_path is not None else DEFAULT_PHYSICS_PROFILE
    phys_payload = _read_dict(phys_path)
    return _tag_job_capability(
        normalize_mobility_section(phys_payload.get("teleport")), char_payload
    )


def mobility_kind(params: dict | None) -> str:
    if not isinstance(params, dict):
        return "none"
    if "kind" not in params:
        # 兼容旧 teleport 参数字典（单测/旧调用方未带 kind 字段）。
        return "teleport" if "horizontal_dist_px" in params else "none"
    kind = str(params.get("kind") or "none").strip().lower()
    return kind if kind in VALID_KINDS else "none"


def mobility_available(params: dict | None) -> bool:
    """能力是否真正可用：瞬移类型 + 已启用 + 按键已设置 + 当前职业拥有瞬移技能。"""
    return (
        isinstance(params, dict)
        and mobility_kind(params) == "teleport"
        and bool(params.get("enabled", False))
        and bool(str(params.get("key") or "").strip())
        and bool(params.get("job_supports_teleport", True))
    )


def teleport_compiled_capable(params: dict | None) -> bool:
    """拓扑/寻路是否应生成 TELEPORT 边：需职业有瞬移技能、已启用、按键已设置且向上几何有效。"""
    if not mobility_available(params):
        return False
    assert isinstance(params, dict)
    return bool(
        params.get("vertical_enabled", False)
        and float(params.get("vertical_up_dist_px", 0.0) or 0.0) > 0.0
    )
