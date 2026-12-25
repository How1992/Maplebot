"""离线提取客户端职业技能目录到 data/skills/catalog.json（需要 UnityPy）。"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from planner.bundle_lite.source import BundleNodeSource  # noqa: E402
from planner.skill_catalog import SCHEMA_VERSION, job_name  # noqa: E402

DEFAULT_SOURCE = Path(
    os.environ.get("MAPLEBOT_CLIENT_SOURCE")
    or r"E:\冒险岛online\mxdclassic\Maplestory_Classic_Data\StreamingAssets\aa\w"
)
DEFAULT_OUTPUT = _PROJECT_ROOT / "data" / "skills" / "catalog.json"
DEFAULT_BODY_SHEET = "Character/00002000"
STRINGS_SHEET = "String/CN/Skill"

ATTACK_EVIDENCE = ("damage", "attackCount", "bulletCount")
BUFF_ACTIONS = frozenset({"alert", "alert2", "alert3", "alert4", "darksight"})
BUFF_STAT_KEYS = (
    "pad",
    "pdd",
    "mad",
    "mdd",
    "acc",
    "eva",
    "speed",
    "jump",
    "x",
    "y",
    "hp",
    "mp",
    "mhp",
    "mmp",
    "prop",
    "critical",
    "asr",
    "ter",
    "thaw",
    "damage",
    "mastery",
)
def _number(value: Any) -> float | int | None:
    if type(value) in (int, float) and math.isfinite(float(value)):
        return value
    if isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return None
        if math.isfinite(parsed):
            return int(parsed) if parsed.is_integer() else parsed
    return None


def _max_level(levels: Any) -> tuple[int | None, dict[str, Any]]:
    if not isinstance(levels, dict):
        return None, {}
    keys = [int(k) for k in levels if str(k).isdigit() and isinstance(levels[k], dict)]
    if not keys:
        return None, {}
    level = max(keys)
    return level, levels[str(level)]


def effect_duration_ms(effect: Any) -> float | None:
    if not isinstance(effect, dict):
        return None
    keys = [key for key in effect if str(key).isdigit()]
    if not keys:
        return None
    total = 0.0
    for key in keys:
        frame, seen = effect[key], {str(key)}
        while isinstance(frame, dict) and frame.get("$type") == "uol":
            target = frame.get("value")
            if not isinstance(target, str) or target in seen or target not in effect:
                return None
            seen.add(target)
            frame = effect[target]
        delay = frame.get("delay") if isinstance(frame, dict) else None
        if type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0:
            return None
        total += float(delay)
    return total if total > 0 else None


def skill_action(skill: dict[str, Any]) -> str | None:
    action = skill.get("action")
    if isinstance(action, dict):
        action = action.get("0")
    return action if isinstance(action, str) and action else None


def action_duration_ms(body: Any, action: str | None) -> float | None:
    frames = body.get(action) if isinstance(body, dict) and action else None
    return effect_duration_ms(frames) if isinstance(frames, dict) else None


def extract_range(data: dict[str, Any]) -> dict[str, list[float]] | None:
    lt, rb = data.get("lt"), data.get("rb")
    if not (isinstance(lt, dict) and isinstance(rb, dict)):
        return None
    lx, ly = _number(lt.get("x")), _number(lt.get("y"))
    rx, ry = _number(rb.get("x")), _number(rb.get("y"))
    if None in (lx, ly, rx, ry):
        return None
    if not (lx < rx and ly < ry):
        return None
    return {"lt": [float(lx), float(ly)], "rb": [float(rx), float(ry)]}


def classify_skill(data: dict[str, Any], action: str | None) -> str:
    time_sec = _number(data.get("time"))
    has_time = time_sec is not None and float(time_sec) > 0
    active_cost = "mpCon" in data or "hpCon" in data
    has_attack_evidence = any(key in data for key in ATTACK_EVIDENCE)
    has_mob = "mobCount" in data
    has_mastery = "mastery" in data
    has_magic = "mad" in data or "damage" in data

    if (
        "hp" in data
        and (has_mob or "mpCon" in data)
        and not has_attack_evidence
        and not has_magic
    ):
        return "heal"

    if has_time:
        if has_mob:
            return "debuff"
        if (
            active_cost
            and not has_attack_evidence
            and (action in BUFF_ACTIONS or action is None)
            and not (has_mastery and has_magic)
            and (any(key in data for key in BUFF_STAT_KEYS) or action in BUFF_ACTIONS)
        ):
            return "buff"
        if float(time_sec) <= 5.0 and (has_magic or has_mastery or has_attack_evidence):
            return "attack"
        if has_mob or "prop" in data:
            return "debuff"
        if has_attack_evidence or has_magic:
            return "attack"
        return "other"

    if any(key in data for key in ATTACK_EVIDENCE) or has_mob:
        return "attack"
    if has_magic and has_mastery:
        return "attack"
    if active_cost and "range" in data and not any(key in data for key in BUFF_STAT_KEYS):
        return "movement"
    if not active_cost and not has_magic:
        return "passive"
    if not active_cost and has_mastery:
        return "passive"
    return "other"


def _buff_stats(data: dict[str, Any]) -> dict[str, float | int] | None:
    stats: dict[str, float | int] = {}
    for key in BUFF_STAT_KEYS:
        if key in ("damage", "mastery"):
            continue
        value = _number(data.get(key))
        if value is not None:
            stats[key] = value
    return stats or None


def skill_rows(
    job_id: int,
    node: dict[str, Any],
    strings: dict[str, Any],
    body: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skills = node.get("skill") if isinstance(node, dict) else None
    if not isinstance(skills, dict):
        return rows
    for raw_id, skill in sorted(skills.items(), key=lambda item: int(item[0]) if str(item[0]).isdigit() else 0):
        if not str(raw_id).isdigit() or not isinstance(skill, dict):
            continue
        skill_id = int(raw_id)
        level, data = _max_level(skill.get("level"))
        if level is None:
            continue
        range_box = extract_range(data)
        effect_ms = effect_duration_ms(skill.get("effect"))
        action = skill_action(skill)
        action_ms = action_duration_ms(body, action)
        cooldown_raw = _number(data.get("cooltime"))
        cooldown_ms = (
            float(cooldown_raw) * 1000.0
            if cooldown_raw is not None and float(cooldown_raw) >= 0
            else None
        )
        timing_ms, timing_source = (
            (action_ms, "wz_action_1.1")
            if action_ms
            else (effect_ms, "wz_effect_1.1")
        )
        base_ms = max(cooldown_ms or 0.0, timing_ms or 0.0)
        interval_ms = math.ceil(base_ms * 1.1) if base_ms else None
        interval_source = None
        if base_ms:
            interval_source = (
                "wz_cooltime_1.1"
                if (cooldown_ms or 0.0) >= (timing_ms or 0.0)
                else timing_source
            )
        kind = classify_skill(data, action)
        strings_item = strings.get(str(skill_id)) if isinstance(strings, dict) else {}
        if not isinstance(strings_item, dict):
            strings_item = {}
        name = str(strings_item.get("Name") or "").strip() or f"技能{skill_id}"
        description = str(strings_item.get("Desc") or "")
        time_sec = _number(data.get("time"))
        cast_lock_ms = action_ms if action_ms else effect_ms
        cast_lock_source = "action" if action_ms else ("effect" if effect_ms else "default")
        rows.append(
            {
                "skill_id": skill_id,
                "key": "thunderbolt" if skill_id == 2201005 else f"wz_{skill_id}",
                "job_id": int(job_id),
                "job": job_name(job_id),
                "name": name,
                "description": description,
                "level": level,
                "kind": kind,
                "attack": kind == "attack",
                "range": range_box,
                "range_source": "wz" if range_box is not None else "missing",
                "runtime_supported": range_box is not None,
                "mob_count": _number(data.get("mobCount")),
                "damage": _number(data.get("damage")),
                "attack_count": _number(data.get("attackCount")),
                "bullet_count": _number(data.get("bulletCount")),
                "mastery": _number(data.get("mastery")),
                "mad": _number(data.get("mad")),
                "mp_cost": _number(data.get("mpCon")),
                "hp_cost": _number(data.get("hpCon")),
                "cooldown_ms": cooldown_ms,
                "cooldown_source": (
                    f"Skill/{job_id}/skill/{skill_id}/level/{level}/cooltime"
                    if cooldown_ms is not None
                    else None
                ),
                "effect_duration_ms": effect_ms,
                "effect_source": (
                    f"Skill/{job_id}/skill/{skill_id}/effect" if effect_ms is not None else None
                ),
                "action": action,
                "action_duration_ms": action_ms,
                "action_source": (
                    f"Character/00002000/{action}" if action_ms is not None else None
                ),
                "cast_lock_ms": cast_lock_ms,
                "cast_lock_source": cast_lock_source,
                "cast_interval_ms": interval_ms,
                "cast_interval_source": interval_source,
                "buff_time_sec": float(time_sec) if time_sec is not None and float(time_sec) > 0 else None,
                "buff_stats": _buff_stats(data) if kind == "buff" else None,
                "source_node": f"Skill/{job_id}/skill/{skill_id}/level/{level}",
            }
        )
    return rows


def extract(source: Path | str, output: Path | str, *, log=print) -> dict[str, Any]:
    source_path = Path(source)
    output_path = Path(output)
    assets = BundleNodeSource(source_path)
    try:
        strings = assets.node_root(STRINGS_SHEET)
        seed_loaded = False
        for seed in (220, 200, 0):
            try:
                assets.node_root(f"Skill/{seed}")
                seed_loaded = True
                break
            except FileNotFoundError:
                continue
        if not seed_loaded:
            raise FileNotFoundError("客户端 Bundle 中未找到任何 Skill/*.wzjson")
        job_ids = assets.skill_job_ids()
        if not job_ids:
            raise ValueError("客户端 Bundle 中未枚举到职业技能表")
        try:
            body = assets.node_root(DEFAULT_BODY_SHEET)
        except Exception as exc:
            log(f"[warn] 读取 {DEFAULT_BODY_SHEET} 失败: {exc}")
            body = {}
        rows: list[dict[str, Any]] = []
        for job_id in job_ids:
            try:
                node = assets.node_root(f"Skill/{job_id}")
            except FileNotFoundError:
                continue
            rows.extend(skill_rows(job_id, node, strings, body))
    finally:
        assets.close()

    kinds = Counter(str(row.get("kind")) for row in rows)
    payload = {
        "version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source_path.resolve()),
        "skill_count": len(rows),
        "job_count": len({row["job_id"] for row in rows}),
        "kinds": dict(sorted(kinds.items())),
        "skills": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_name(f".{output_path.name}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, output_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="提取客户端职业技能目录（离线，一次性）")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="客户端 StreamingAssets/aa/w 目录")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出 data/skills/catalog.json")
    args = parser.parse_args(argv)
    try:
        payload = extract(args.source, args.output)
    except Exception as exc:
        print(f"[error] 技能目录提取失败: {type(exc).__name__}: {exc}")
        return 1
    print(
        f"[ok] 已提取 {payload['skill_count']} 个技能（{payload['job_count']} 个职业）→ {args.output}"
    )
    print(f"     分类统计: {payload['kinds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
