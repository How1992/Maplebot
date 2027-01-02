"""防挂机怪物守卫（Guard Mob）配置加载与校验。

配置独立于战斗/安全/视觉配置，便于按地图/模型热重载：
``config/guard_profile.json``

- 全局参数缺省时按安全默认值补齐（``enabled=false``，不改变既有行为）；
- 单条守卫规则必须包含唯一 ``key``，其余字段做类型/枚举/normalize 校验；
- 生产代码不出现任何具体怪物名、坐标或平台 ID，全部来自本配置。
"""

from __future__ import annotations

import json
import math

from pathlib import Path

DEFAULT_GUARD_PROFILE_PATH = (
    Path(__file__).resolve().parent / "config" / "guard_profile.json"
)

VALID_STRATEGIES = frozenset({"kill_priority", "evade", "alert_pause"})
VALID_SKILL_MODES = frozenset({"single_only", "aoe_only", "coexist"})
VALID_TIMEOUT_ACTIONS = frozenset({"evade", "alert_pause", "resume_patrol"})
VALID_POST_CLEAR_STRATEGIES = frozenset({"", "kill_priority", "evade", "alert_pause"})
VALID_DROP_MODES = frozenset({"drag", "click"})
VALID_CLEAR_STEP_TYPES = frozenset(
    {
        "move_to",
        "press_key",
        "wait_template",
        "click_template",
        "drag_item_drop",
        "attack_until_gone",
        "wait",
    }
)
VALID_CLICK_BUTTONS = frozenset({"left", "right"})
VALID_STEP_TIMEOUT_ACTIONS = frozenset({"fail", "handover"})

_GLOBAL_DEFAULTS = {
    "enabled": False,
    "confirm_frames": 3,
    "clear_grace_sec": 0.8,
    "max_engage_sec": 18.0,
    "cooldown_after_timeout_sec": 4.0,
    "template_scan_hz": 2.0,
    "template_threshold": 0.75,
    "template_miss_grace_sec": 4.0,
    "template_hold_min_yolo_score": 0.7,
    "kill_hold_sec": 1.0,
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
    "clear_before_kill": False,
    "post_clear_strategy": "",
    "active_clear_retry_cooldown_sec": 15.0,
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
    "active_clear_retry_cooldown_sec": 15.0,
    # key 级「已消除」标记在守卫长时间未再出现后失效的阈值（秒）。
    # 黑山老妖每次出现都必须重新走一次消除步骤；死亡框可能不带 guard_key，
    # 不能只依赖 dying/dead 观测来清标记。0 表示禁用过期重置。
    "active_clear_key_reset_absent_sec": 600.0,
}
_WORKFLOW_DEFAULTS = {
    "enabled": False,
    "targets_by_map": {},
    "inventory_anchor_template": "",
    "tab_template": "",
    "item_template": "",
    "quantity_popup_template": "",
    "box_template": "",
    "template_threshold": 0.75,
    "drop_mode": "drag",
    "drop_norm_x": 0.5,
    "drop_norm_y": 0.5,
    "drop_offset": [],
    "drop_count": 1,
    "confirm_key": "enter",
    "nav_timeout_sec": 10.0,
    "ui_step_timeout_sec": 2.5,
    "wait_box_timeout_sec": 3.0,
    "break_timeout_sec": 4.0,
    "max_retries": 2,
    "post_clear_strategy": "",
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
    if not math.isfinite(number):
        raise ValueError(f"guard_profile.{field} 必须是有限数字")
    if allow_zero and number < 0.0:
        raise ValueError(f"guard_profile.{field} 不得为负")
    if not allow_zero and number <= 0.0:
        raise ValueError(f"guard_profile.{field} 必须为正")
    return number


def _ratio_0_1(value, field: str) -> float:
    number = _non_negative_float(value, field)
    if number > 1.0:
        raise ValueError(f"guard_profile.{field} 必须在 0.0~1.0 之间")
    return number


def _normalize_offset(raw_offset, field: str) -> list[float]:
    if raw_offset is None:
        return []
    if not isinstance(raw_offset, (list, tuple)):
        raise ValueError(f"guard_profile.{field} 必须是 [dx, dy]")
    if len(raw_offset) == 0:
        return []
    if len(raw_offset) != 2:
        raise ValueError(f"guard_profile.{field} 必须是 [dx, dy]")
    try:
        offset = [float(raw_offset[0]), float(raw_offset[1])]
        if not all(math.isfinite(v) for v in offset):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"guard_profile.{field} 必须是有限数字 [dx, dy]"
        ) from exc
    return offset


def _finite_float(value, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"guard_profile.{field} 必须是数字") from exc
    if not math.isfinite(number):
        raise ValueError(f"guard_profile.{field} 必须是有限数字")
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


def _single_key(
    value, field: str, *, required: bool, prefix: str = "guard_profile.active_clear"
) -> str:
    text = str(value if value is not None else "").strip()
    if not text:
        if required:
            raise ValueError(f"{prefix}.{field} 不能为空")
        return ""
    from input.keymap import normalize_keys

    try:
        keys = normalize_keys([text])
    except ValueError as exc:
        raise ValueError(f"{prefix}.{field} 非法键名: {text}") from exc
    if len(keys) != 1:
        raise ValueError(f"{prefix}.{field} 必须是单个合法键名: {text}")
    return next(iter(keys))


def _positive_int(value, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"guard_profile.{field} 必须是整数")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"guard_profile.{field} 必须是整数") from exc
    if number < minimum:
        raise ValueError(f"guard_profile.{field} 必须 ≥ {minimum}")
    return number


def _validated_post_clear_strategy(value, field: str) -> str:
    text = str(value if value is not None else "").strip().lower()
    if text not in VALID_POST_CLEAR_STRATEGIES:
        raise ValueError(
            f"guard_profile.{field} 非法: {text}（可选 {sorted(VALID_POST_CLEAR_STRATEGIES)}）"
        )
    return text


def _normalize_targets_by_map(raw_value, field: str) -> dict[str, dict]:
    if raw_value is None:
        return {}
    if not isinstance(raw_value, dict):
        raise ValueError(f"guard_profile.{field} 必须是对象")
    result: dict[str, dict] = {}
    for raw_key, raw_target in raw_value.items():
        map_key = str(raw_key or "").strip()
        if not map_key:
            raise ValueError(f"guard_profile.{field} 地图键不能为空")
        if not isinstance(raw_target, dict):
            raise ValueError(
                f"guard_profile.{field}[{map_key}] 必须是对象"
            )
        plat_raw = raw_target.get("target_plat_id")
        if plat_raw is None:
            target_plat_id = None
        else:
            target_plat_id = _positive_int(
                plat_raw,
                f"{field}[{map_key}].target_plat_id",
                minimum=0,
            )
        if "target_x" not in raw_target or "target_y" not in raw_target:
            raise ValueError(
                f"guard_profile.{field}[{map_key}] 必须包含 target_x / target_y"
            )
        target_x = _finite_float(
            raw_target.get("target_x"),
            f"{field}[{map_key}].target_x",
        )
        target_y = _finite_float(
            raw_target.get("target_y"),
            f"{field}[{map_key}].target_y",
        )
        arrive_tol_px = _non_negative_float(
            raw_target.get("arrive_tol_px", 25.0),
            f"{field}[{map_key}].arrive_tol_px",
        )
        result[map_key] = {
            "target_plat_id": target_plat_id,
            "target_x": target_x,
            "target_y": target_y,
            "arrive_tol_px": arrive_tol_px,
        }
    return result


def _normalize_workflow_targets(raw_value) -> dict[str, dict]:
    return _normalize_targets_by_map(
        raw_value, "active_clear.workflow.targets_by_map"
    )


def _normalize_clear_steps(raw_steps, rule_key: str) -> list[dict]:
    if raw_steps is None:
        return []
    if not isinstance(raw_steps, (list, tuple)):
        raise ValueError(
            f"guard_profile.guards[{rule_key}].clear_steps 必须是数组"
        )
    steps: list[dict] = []
    for index, raw in enumerate(raw_steps):
        base = f"guards[{rule_key}].clear_steps[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"guard_profile.{base} 必须是对象")
        step_type = str(raw.get("type") or "").strip().lower()
        if step_type not in VALID_CLEAR_STEP_TYPES:
            raise ValueError(
                f"guard_profile.{base}.type 非法: {step_type!r}"
                f"（可选 {sorted(VALID_CLEAR_STEP_TYPES)}）"
            )
        if step_type == "wait":
            if "duration_sec" not in raw:
                raise ValueError(
                    f"guard_profile.{base}.duration_sec 不能为空"
                )
            duration_sec = _non_negative_float(
                raw.get("duration_sec"),
                f"{base}.duration_sec",
            )
            steps.append({"type": "wait", "duration_sec": duration_sec})
            continue
        if "timeout_sec" not in raw:
            raise ValueError(f"guard_profile.{base}.timeout_sec 不能为空")
        timeout_sec = _non_negative_float(
            raw.get("timeout_sec"),
            f"{base}.timeout_sec",
            allow_zero=False,
        )

        if step_type == "move_to":
            if "targets_by_map" not in raw:
                raise ValueError(
                    f"guard_profile.{base}.targets_by_map 不能为空"
                )
            settle_sec = _non_negative_float(
                raw.get("settle_sec", 0.25),
                f"{base}.settle_sec",
            )
            settle_vx_px = _non_negative_float(
                raw.get("settle_vx_px", 15.0),
                f"{base}.settle_vx_px",
            )
            settle_vy_px = _non_negative_float(
                raw.get("settle_vy_px", 25.0),
                f"{base}.settle_vy_px",
            )
            replan_interval_sec = _non_negative_float(
                raw.get("replan_interval_sec", 0.25),
                f"{base}.replan_interval_sec",
            )
            steps.append(
                {
                    "type": "move_to",
                    "timeout_sec": timeout_sec,
                    "targets_by_map": _normalize_targets_by_map(
                        raw.get("targets_by_map"),
                        f"{base}.targets_by_map",
                    ),
                    "settle_sec": settle_sec,
                    "settle_vx_px": settle_vx_px,
                    "settle_vy_px": settle_vy_px,
                    "replan_interval_sec": replan_interval_sec,
                }
            )
            continue

        if step_type == "press_key":
            key = _single_key(
                raw.get("key"),
                f"{base}.key",
                required=True,
                prefix="guard_profile",
            )
            press_sec = _non_negative_float(
                raw.get("press_sec", 0.08),
                f"{base}.press_sec",
                allow_zero=False,
            )
            gap_sec = _non_negative_float(
                raw.get("gap_sec", 0.25),
                f"{base}.gap_sec",
            )
            steps.append(
                {
                    "type": "press_key",
                    "timeout_sec": timeout_sec,
                    "key": key,
                    "press_sec": press_sec,
                    "gap_sec": gap_sec,
                }
            )
            continue

        if step_type == "wait_template":
            template_path = str(raw.get("template_path") or "").strip()
            if not template_path:
                raise ValueError(
                    f"guard_profile.{base}.template_path 不能为空"
                )
            threshold = _ratio_0_1(
                raw.get("threshold", 0.75), f"{base}.threshold"
            )
            steps.append(
                {
                    "type": "wait_template",
                    "timeout_sec": timeout_sec,
                    "template_path": template_path,
                    "threshold": threshold,
                }
            )
            continue

        if step_type == "click_template":
            template_path = str(raw.get("template_path") or "").strip()
            if not template_path:
                raise ValueError(
                    f"guard_profile.{base}.template_path 不能为空"
                )
            threshold = _ratio_0_1(
                raw.get("threshold", 0.75), f"{base}.threshold"
            )
            button = str(raw.get("button", "left") or "").strip().lower()
            if button not in VALID_CLICK_BUTTONS:
                raise ValueError(
                    f"guard_profile.{base}.button 非法: {button!r}"
                    f"（可选 {sorted(VALID_CLICK_BUTTONS)}）"
                )
            count = _positive_int(
                raw.get("count", 1), f"{base}.count", minimum=1
            )
            offset = _normalize_offset(raw.get("offset"), f"{base}.offset")
            steps.append(
                {
                    "type": "click_template",
                    "timeout_sec": timeout_sec,
                    "template_path": template_path,
                    "threshold": threshold,
                    "button": button,
                    "count": count,
                    "offset": offset,
                }
            )
            continue

        if step_type == "drag_item_drop":
            item_template = str(raw.get("item_template") or "").strip()
            if not item_template:
                raise ValueError(
                    f"guard_profile.{base}.item_template 不能为空"
                )
            threshold = _ratio_0_1(
                raw.get("threshold", 0.75), f"{base}.threshold"
            )
            drop_mode = str(
                raw.get("drop_mode", "drag") or ""
            ).strip().lower()
            if drop_mode not in VALID_DROP_MODES:
                raise ValueError(
                    f"guard_profile.{base}.drop_mode 非法: {drop_mode!r}"
                    f"（可选 {sorted(VALID_DROP_MODES)}）"
                )
            drop_norm_x = _ratio_0_1(
                raw.get("drop_norm_x", 0.5), f"{base}.drop_norm_x"
            )
            drop_norm_y = _ratio_0_1(
                raw.get("drop_norm_y", 0.5), f"{base}.drop_norm_y"
            )
            drop_offset = _normalize_offset(
                raw.get("drop_offset"), f"{base}.drop_offset"
            )
            drag_dx = _finite_float(
                raw.get("drag_dx", raw.get("move_dx", 0.0)),
                f"{base}.drag_dx",
            )
            drag_dy = _finite_float(
                raw.get("drag_dy", raw.get("move_dy", 0.0)),
                f"{base}.drag_dy",
            )
            popup_delay_sec = _non_negative_float(
                raw.get("popup_delay_sec", 0.10),
                f"{base}.popup_delay_sec",
            )
            quantity_popup_template = str(
                raw.get("quantity_popup_template") or ""
            ).strip()
            drop_count = _positive_int(
                raw.get("drop_count", 1), f"{base}.drop_count", minimum=1
            )
            confirm_key = _single_key(
                raw.get("confirm_key", "enter"),
                f"{base}.confirm_key",
                required=True,
                prefix="guard_profile",
            )
            steps.append(
                {
                    "type": "drag_item_drop",
                    "timeout_sec": timeout_sec,
                    "item_template": item_template,
                    "threshold": threshold,
                    "drop_mode": drop_mode,
                    "drop_norm_x": drop_norm_x,
                    "drop_norm_y": drop_norm_y,
                    "drop_offset": drop_offset,
                    "drag_dx": drag_dx,
                    "drag_dy": drag_dy,
                    "popup_delay_sec": popup_delay_sec,
                    "quantity_popup_template": quantity_popup_template,
                    "drop_count": drop_count,
                    "confirm_key": confirm_key,
                }
            )
            continue

        if step_type == "attack_until_gone":
            attack_key = _single_key(
                raw.get("attack_key"),
                f"{base}.attack_key",
                required=True,
                prefix="guard_profile",
            )
            target_template = str(raw.get("target_template") or "").strip()
            threshold = _ratio_0_1(
                raw.get("threshold", 0.75), f"{base}.threshold"
            )
            missing_frames = _positive_int(
                raw.get("missing_frames", 4),
                f"{base}.missing_frames",
                minimum=1,
            )
            missing_confirm_sec = _non_negative_float(
                raw.get("missing_confirm_sec", 0.8),
                f"{base}.missing_confirm_sec",
            )
            step_timeout_action = str(
                raw.get("on_timeout", "fail") or "fail"
            ).strip().lower()
            if step_timeout_action not in VALID_STEP_TIMEOUT_ACTIONS:
                raise ValueError(
                    f"guard_profile.{base}.on_timeout 非法: {step_timeout_action!r}"
                    f"（可选 {sorted(VALID_STEP_TIMEOUT_ACTIONS)}）"
                )
            press_sec = _non_negative_float(
                raw.get("press_sec", 0.08),
                f"{base}.press_sec",
                allow_zero=False,
            )
            gap_sec = _non_negative_float(
                raw.get("gap_sec", 0.25),
                f"{base}.gap_sec",
            )
            steps.append(
                {
                    "type": "attack_until_gone",
                    "timeout_sec": timeout_sec,
                    "attack_key": attack_key,
                    "target_template": target_template,
                    "threshold": threshold,
                    "missing_frames": missing_frames,
                    "missing_confirm_sec": missing_confirm_sec,
                    "on_timeout": step_timeout_action,
                    "press_sec": press_sec,
                    "gap_sec": gap_sec,
                }
            )
            continue

    return steps


def _normalize_active_clear_workflow(raw: dict) -> dict:
    workflow_raw = raw.get("workflow")
    if workflow_raw is None:
        raw_wf: dict = {}
    elif isinstance(workflow_raw, dict):
        raw_wf = dict(workflow_raw)
    else:
        raise ValueError("guard_profile.active_clear.workflow 必须是对象")
    enabled = _bool_field(
        raw_wf.get("enabled", _WORKFLOW_DEFAULTS["enabled"]),
        "active_clear.workflow.enabled",
    )
    threshold = _non_negative_float(
        raw_wf.get("template_threshold", _WORKFLOW_DEFAULTS["template_threshold"]),
        "active_clear.workflow.template_threshold",
    )
    if threshold > 1.0:
        raise ValueError(
            "guard_profile.active_clear.workflow.template_threshold 不得超过 1.0"
        )
    drop_mode = str(
        raw_wf.get("drop_mode", _WORKFLOW_DEFAULTS["drop_mode"]) or ""
    ).strip().lower()
    if drop_mode not in VALID_DROP_MODES:
        raise ValueError(
            f"guard_profile.active_clear.workflow.drop_mode 非法: {drop_mode}（可选 {sorted(VALID_DROP_MODES)}）"
        )
    drop_norm_x = _ratio_0_1(
        raw_wf.get("drop_norm_x", _WORKFLOW_DEFAULTS["drop_norm_x"]),
        "active_clear.workflow.drop_norm_x",
    )
    drop_norm_y = _ratio_0_1(
        raw_wf.get("drop_norm_y", _WORKFLOW_DEFAULTS["drop_norm_y"]),
        "active_clear.workflow.drop_norm_y",
    )
    drop_offset = _normalize_offset(
        raw_wf.get("drop_offset", _WORKFLOW_DEFAULTS["drop_offset"]),
        "active_clear.workflow.drop_offset",
    )
    drop_count = _positive_int(
        raw_wf.get("drop_count", _WORKFLOW_DEFAULTS["drop_count"]),
        "active_clear.workflow.drop_count",
        minimum=1,
    )
    confirm_key = _single_key(
        raw_wf.get("confirm_key", _WORKFLOW_DEFAULTS["confirm_key"]),
        "confirm_key",
        required=True,
        prefix="guard_profile.active_clear.workflow",
    )
    post_clear_strategy = _validated_post_clear_strategy(
        raw_wf.get(
            "post_clear_strategy", _WORKFLOW_DEFAULTS["post_clear_strategy"]
        ),
        "active_clear.workflow.post_clear_strategy",
    )
    max_retries = _positive_int(
        raw_wf.get("max_retries", _WORKFLOW_DEFAULTS["max_retries"]),
        "active_clear.workflow.max_retries",
        minimum=0,
    )
    result = {
        "enabled": enabled,
        "targets_by_map": _normalize_workflow_targets(
            raw_wf.get("targets_by_map", _WORKFLOW_DEFAULTS["targets_by_map"])
        ),
        "inventory_anchor_template": str(
            raw_wf.get(
                "inventory_anchor_template",
                _WORKFLOW_DEFAULTS["inventory_anchor_template"],
            )
            or ""
        ).strip(),
        "tab_template": str(
            raw_wf.get("tab_template", _WORKFLOW_DEFAULTS["tab_template"]) or ""
        ).strip(),
        "item_template": str(
            raw_wf.get("item_template", _WORKFLOW_DEFAULTS["item_template"]) or ""
        ).strip(),
        "quantity_popup_template": str(
            raw_wf.get(
                "quantity_popup_template",
                _WORKFLOW_DEFAULTS["quantity_popup_template"],
            )
            or ""
        ).strip(),
        "box_template": str(
            raw_wf.get("box_template", _WORKFLOW_DEFAULTS["box_template"]) or ""
        ).strip(),
        "template_threshold": threshold,
        "drop_mode": drop_mode,
        "drop_norm_x": drop_norm_x,
        "drop_norm_y": drop_norm_y,
        "drop_offset": drop_offset,
        "drop_count": drop_count,
        "confirm_key": confirm_key,
        "nav_timeout_sec": _non_negative_float(
            raw_wf.get("nav_timeout_sec", _WORKFLOW_DEFAULTS["nav_timeout_sec"]),
            "active_clear.workflow.nav_timeout_sec",
            allow_zero=False,
        ),
        "ui_step_timeout_sec": _non_negative_float(
            raw_wf.get("ui_step_timeout_sec", _WORKFLOW_DEFAULTS["ui_step_timeout_sec"]),
            "active_clear.workflow.ui_step_timeout_sec",
            allow_zero=False,
        ),
        "wait_box_timeout_sec": _non_negative_float(
            raw_wf.get("wait_box_timeout_sec", _WORKFLOW_DEFAULTS["wait_box_timeout_sec"]),
            "active_clear.workflow.wait_box_timeout_sec",
        ),
        "break_timeout_sec": _non_negative_float(
            raw_wf.get("break_timeout_sec", _WORKFLOW_DEFAULTS["break_timeout_sec"]),
            "active_clear.workflow.break_timeout_sec",
            allow_zero=False,
        ),
        "max_retries": max_retries,
        "post_clear_strategy": post_clear_strategy,
    }
    missing_raw = raw_wf.get(
        "box_missing_frames", raw_wf.get("missing_frames")
    )
    if missing_raw is not None:
        result["box_missing_frames"] = _positive_int(
            missing_raw,
            "active_clear.workflow.box_missing_frames",
            minimum=1,
        )
    return result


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
    retry_cooldown_sec = _non_negative_float(
        raw.get(
            "active_clear_retry_cooldown_sec",
            raw.get(
                "clear_retry_cooldown_sec",
                _ACTIVE_CLEAR_DEFAULTS["active_clear_retry_cooldown_sec"],
            ),
        ),
        "active_clear.active_clear_retry_cooldown_sec",
    )
    key_reset_absent_sec = _non_negative_float(
        raw.get(
            "active_clear_key_reset_absent_sec",
            _ACTIVE_CLEAR_DEFAULTS["active_clear_key_reset_absent_sec"],
        ),
        "active_clear.active_clear_key_reset_absent_sec",
    )
    return {
        "enabled": enabled,
        "attack_key": attack_key,
        "inventory_key": inventory_key,
        "press_sec": press_sec,
        "gap_sec": gap_sec,
        "cooldown_sec": cooldown_sec,
        "active_clear_retry_cooldown_sec": retry_cooldown_sec,
        "active_clear_key_reset_absent_sec": key_reset_absent_sec,
        "workflow": _normalize_active_clear_workflow(raw),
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
    result["template_miss_grace_sec"] = _non_negative_float(
        payload.get(
            "template_miss_grace_sec",
            _GLOBAL_DEFAULTS["template_miss_grace_sec"],
        ),
        "template_miss_grace_sec",
    )
    min_yolo = _non_negative_float(
        payload.get(
            "template_hold_min_yolo_score",
            _GLOBAL_DEFAULTS["template_hold_min_yolo_score"],
        ),
        "template_hold_min_yolo_score",
    )
    if min_yolo > 1.0:
        raise ValueError(
            "guard_profile.template_hold_min_yolo_score 不得超过 1.0"
        )
    result["template_hold_min_yolo_score"] = min_yolo
    result["kill_hold_sec"] = _non_negative_float(
        payload.get("kill_hold_sec", _GLOBAL_DEFAULTS["kill_hold_sec"]),
        "kill_hold_sec",
    )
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
        clear_before_kill = _bool_field(
            item.get("clear_before_kill", _RULE_DEFAULTS["clear_before_kill"]),
            f"guards[{key}].clear_before_kill",
        )
        post_clear_strategy = _validated_post_clear_strategy(
            item.get("post_clear_strategy", _RULE_DEFAULTS["post_clear_strategy"]),
            f"guards[{key}].post_clear_strategy",
        )
        retry_cooldown_sec = _non_negative_float(
            item.get(
                "active_clear_retry_cooldown_sec",
                _RULE_DEFAULTS["active_clear_retry_cooldown_sec"],
            ),
            f"guards[{key}].active_clear_retry_cooldown_sec",
        )
        clear_steps = _normalize_clear_steps(
            item.get("clear_steps"), key
        )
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
                "clear_before_kill": clear_before_kill,
                "post_clear_strategy": post_clear_strategy,
                "active_clear_retry_cooldown_sec": retry_cooldown_sec,
                "clear_steps": clear_steps,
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
