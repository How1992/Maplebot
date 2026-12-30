"""防挂机怪物守卫（Guard Mob）配置加载与校验。

配置独立于战斗/安全/视觉配置，便于按地图/模型热重载：
``config/guard_profile.json``

- 全局参数缺省时按安全默认值补齐（``enabled=false``，不改变既有行为）；
- 单条守卫规则必须包含唯一 ``key``，其余字段做类型/枚举/normalize 校验；
- 生产代码不出现任何具体怪物名、坐标或平台 ID，全部来自本配置。
"""

from __future__ import annotations

import json

from pathlib import Path

DEFAULT_GUARD_PROFILE_PATH = (
    Path(__file__).resolve().parent / "config" / "guard_profile.json"
)

VALID_STRATEGIES = frozenset({"kill_priority", "evade", "alert_pause"})
VALID_SKILL_MODES = frozenset({"single_only", "aoe_only", "coexist"})
VALID_TIMEOUT_ACTIONS = frozenset({"evade", "alert_pause", "resume_patrol"})

_GLOBAL_DEFAULTS = {
    "enabled": False,
    "confirm_frames": 3,
    "clear_grace_sec": 0.8,
    "max_engage_sec": 18.0,
    "cooldown_after_timeout_sec": 4.0,
    "template_scan_hz": 2.0,
    "template_threshold": 0.75,
}
_RULE_DEFAULTS = {
    "display_name": "",
    "yolo_classes": (),
    "match_keywords": (),
    "priority": 0,
    "strategy": "alert_pause",
    "prefer_skill_mode": "coexist",
    "safe_dist_px": 160.0,
    "on_timeout": "evade",
}
_ROPE_EVADE_DEFAULTS = {
    "enabled": False,
    "rope_mode": "auto",
    "rope_id": None,
    "y_pct": 75.0,
    "hold_sec": 0.5,
}
_ACTIVE_CLEAR_DEFAULTS = {
    "enabled": False,
    "attack_key": "a",
    "inventory_key": "i",
    "press_sec": 0.08,
    "gap_sec": 0.25,
    "cooldown_sec": 15.0,
}
VALID_ROPE_MODES = frozenset({"auto", "manual"})


def _require_str_list(value, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"guard_profile.{field} 必须是字符串数组")
    result: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text:
            result.append(text)
    return result


def _non_negative_float(value, field: str, *, allow_zero: bool = True) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"guard_profile.{field} 必须是数字") from exc
    if allow_zero and number < 0.0:
        raise ValueError(f"guard_profile.{field} 不得为负")
    if not allow_zero and number <= 0.0:
        raise ValueError(f"guard_profile.{field} 必须为正")
    return number


def _bool_field(value, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"guard_profile.{field} 必须是布尔值")
    return value


def _sub_section(payload: dict, key: str) -> dict:
    raw = payload.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"guard_profile.{key} 必须是对象")
    return dict(raw)


def _single_key(value, field: str, *, required: bool) -> str:
    text = str(value if value is not None else "").strip()
    if not text:
        if required:
            raise ValueError(f"guard_profile.active_clear.{field} 不能为空")
        return ""
    from input.keymap import normalize_keys

    try:
        keys = normalize_keys([text])
    except ValueError as exc:
        raise ValueError(
            f"guard_profile.active_clear.{field} 非法键名: {text}"
        ) from exc
    if len(keys) != 1:
        raise ValueError(f"guard_profile.active_clear.{field} 必须是单个合法键名: {text}")
    return next(iter(keys))


def _normalize_rope_evade(payload: dict) -> dict:
    raw = _sub_section(payload, "rope_evade")
    enabled = _bool_field(
        raw.get("enabled", _ROPE_EVADE_DEFAULTS["enabled"]),
        "rope_evade.enabled",
    )
    rope_mode = str(
        raw.get("rope_mode", _ROPE_EVADE_DEFAULTS["rope_mode"]) or ""
    ).strip().lower()
    if rope_mode not in VALID_ROPE_MODES:
        raise ValueError(
            f"guard_profile.rope_evade.rope_mode 非法: {rope_mode}（可选 {sorted(VALID_ROPE_MODES)}）"
        )
    rope_id_raw = raw.get("rope_id", _ROPE_EVADE_DEFAULTS["rope_id"])
    if rope_mode == "manual":
        if rope_id_raw is None or isinstance(rope_id_raw, bool):
            raise ValueError(
                "guard_profile.rope_evade.manual 模式必须提供非负整数 rope_id"
            )
        try:
            if isinstance(rope_id_raw, float) and not rope_id_raw.is_integer():
                raise ValueError
            rope_id = int(rope_id_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"guard_profile.rope_evade.rope_id 必须是非负整数: {rope_id_raw!r}"
            ) from exc
        if rope_id < 0:
            raise ValueError(
                f"guard_profile.rope_evade.rope_id 必须是非负整数: {rope_id_raw!r}"
            )
    else:
        rope_id = None
    y_pct = _non_negative_float(
        raw.get("y_pct", _ROPE_EVADE_DEFAULTS["y_pct"]),
        "rope_evade.y_pct",
    )
    if y_pct < 5.0 or y_pct > 95.0:
        raise ValueError(
            f"guard_profile.rope_evade.y_pct 必须在 5.0~95.0 之间: {y_pct}"
        )
    hold_sec = _non_negative_float(
        raw.get("hold_sec", _ROPE_EVADE_DEFAULTS["hold_sec"]),
        "rope_evade.hold_sec",
    )
    return {
        "enabled": enabled,
        "rope_mode": rope_mode,
        "rope_id": rope_id,
        "y_pct": y_pct,
        "hold_sec": hold_sec,
    }


def _normalize_active_clear(payload: dict) -> dict:
    raw = _sub_section(payload, "active_clear")
    enabled = _bool_field(
        raw.get("enabled", _ACTIVE_CLEAR_DEFAULTS["enabled"]),
        "active_clear.enabled",
    )
    attack_key = _single_key(
        raw.get("attack_key", _ACTIVE_CLEAR_DEFAULTS["attack_key"]),
        "attack_key",
        required=enabled,
    )
    inventory_key = _single_key(
        raw.get("inventory_key", _ACTIVE_CLEAR_DEFAULTS["inventory_key"]),
        "inventory_key",
        required=enabled,
    )
    press_sec = _non_negative_float(
        raw.get("press_sec", _ACTIVE_CLEAR_DEFAULTS["press_sec"]),
        "active_clear.press_sec",
        allow_zero=False,
    )
    gap_sec = _non_negative_float(
        raw.get("gap_sec", _ACTIVE_CLEAR_DEFAULTS["gap_sec"]),
        "active_clear.gap_sec",
    )
    cooldown_sec = _non_negative_float(
        raw.get("cooldown_sec", _ACTIVE_CLEAR_DEFAULTS["cooldown_sec"]),
        "active_clear.cooldown_sec",
    )
    return {
        "enabled": enabled,
        "attack_key": attack_key,
        "inventory_key": inventory_key,
        "press_sec": press_sec,
        "gap_sec": gap_sec,
        "cooldown_sec": cooldown_sec,
    }


def normalize_guard_profile(raw: dict | None = None) -> dict:
    """把原始配置归一化为完整、可直接消费的字典；字段非法直接抛 ValueError。"""
    payload = dict(raw) if isinstance(raw, dict) else {}
    result: dict = {}
    enabled = payload.get("enabled", _GLOBAL_DEFAULTS["enabled"])
    if not isinstance(enabled, bool):
        raise ValueError("guard_profile.enabled 必须是布尔值")
    result["enabled"] = enabled
    try:
        confirm_frames = int(payload.get("confirm_frames", _GLOBAL_DEFAULTS["confirm_frames"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("guard_profile.confirm_frames 必须是整数") from exc
    if confirm_frames < 1:
        raise ValueError("guard_profile.confirm_frames 必须 ≥ 1")
    result["confirm_frames"] = confirm_frames
    result["clear_grace_sec"] = _non_negative_float(
        payload.get("clear_grace_sec", _GLOBAL_DEFAULTS["clear_grace_sec"]),
        "clear_grace_sec",
    )
    result["max_engage_sec"] = _non_negative_float(
        payload.get("max_engage_sec", _GLOBAL_DEFAULTS["max_engage_sec"]),
        "max_engage_sec",
        allow_zero=False,
    )
    result["cooldown_after_timeout_sec"] = _non_negative_float(
        payload.get(
            "cooldown_after_timeout_sec",
            _GLOBAL_DEFAULTS["cooldown_after_timeout_sec"],
        ),
        "cooldown_after_timeout_sec",
    )
    result["template_scan_hz"] = _non_negative_float(
        payload.get("template_scan_hz", _GLOBAL_DEFAULTS["template_scan_hz"]),
        "template_scan_hz",
        allow_zero=False,
    )
    threshold = _non_negative_float(
        payload.get("template_threshold", _GLOBAL_DEFAULTS["template_threshold"]),
        "template_threshold",
    )
    if threshold > 1.0:
        raise ValueError("guard_profile.template_threshold 不得超过 1.0")
    result["template_threshold"] = threshold
    result["rope_evade"] = _normalize_rope_evade(payload)
    result["active_clear"] = _normalize_active_clear(payload)

    raw_guards = payload.get("guards", [])
    if raw_guards is None:
        raw_guards = []
    if not isinstance(raw_guards, list):
        raise ValueError("guard_profile.guards 必须是数组")
    guards: list[dict] = []
    seen_keys: set[str] = set()
    for index, item in enumerate(raw_guards):
        if not isinstance(item, dict):
            raise ValueError(f"guard_profile.guards[{index}] 必须是对象")
        key = str(item.get("key", "") or "").strip()
        if not key:
            raise ValueError(f"guard_profile.guards[{index}] 缺少非空 key")
        if key in seen_keys:
            raise ValueError(f"guard_profile.guards key 重复: {key}")
        seen_keys.add(key)
        display_name = str(item.get("display_name", "") or key).strip() or key
        priority_raw = item.get("priority", _RULE_DEFAULTS["priority"])
        try:
            priority = int(priority_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"guard_profile.guards[{key}].priority 必须是整数") from exc
        strategy = str(item.get("strategy", _RULE_DEFAULTS["strategy"]) or "").strip().lower()
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"guard_profile.guards[{key}].strategy 非法: {strategy}（可选 {sorted(VALID_STRATEGIES)}）"
            )
        prefer_mode = str(
            item.get("prefer_skill_mode", _RULE_DEFAULTS["prefer_skill_mode"]) or ""
        ).strip().lower()
        if prefer_mode not in VALID_SKILL_MODES:
            raise ValueError(
                f"guard_profile.guards[{key}].prefer_skill_mode 非法: {prefer_mode}"
            )
        on_timeout = str(item.get("on_timeout", _RULE_DEFAULTS["on_timeout"]) or "").strip().lower()
        if on_timeout not in VALID_TIMEOUT_ACTIONS:
            raise ValueError(
                f"guard_profile.guards[{key}].on_timeout 非法: {on_timeout}（可选 {sorted(VALID_TIMEOUT_ACTIONS)}）"
            )
        template_paths = _require_str_list(item.get("template_paths"), f"guards[{key}].template_paths")
        template_path = str(item.get("template_path", "") or "").strip()
        if template_path and template_path not in template_paths:
            template_paths.append(template_path)
        guards.append(
            {
                "key": key,
                "display_name": display_name,
                "yolo_classes": _require_str_list(
                    item.get("yolo_classes"), f"guards[{key}].yolo_classes"
                ),
                "match_keywords": _require_str_list(
                    item.get("match_keywords"), f"guards[{key}].match_keywords"
                ),
                "priority": priority,
                "strategy": strategy,
                "prefer_skill_mode": prefer_mode,
                "safe_dist_px": _non_negative_float(
                    item.get("safe_dist_px", _RULE_DEFAULTS["safe_dist_px"]),
                    f"guards[{key}].safe_dist_px",
                ),
                "on_timeout": on_timeout,
                "template_paths": template_paths,
            }
        )
    result["guards"] = guards
    return result


def load_guard_profile(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取并校验 ``guard_profile.json``；显式传入 ``profile`` 时不读文件。"""
    if profile is not None:
        return normalize_guard_profile(profile)
    target = Path(path) if path is not None else DEFAULT_GUARD_PROFILE_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("guard_profile 顶层必须是对象")
    return normalize_guard_profile(payload)


def default_guard_profile() -> dict:
    """默认关闭的完整配置（缺失配置时的安全降级基线）。"""
    return normalize_guard_profile({"enabled": False, "guards": []})
