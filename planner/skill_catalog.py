"""客户端技能目录读取与职业技能/Buff 条目映射。"""

from __future__ import annotations

import json

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = _PROJECT_ROOT / "data" / "skills" / "catalog.json"
SCHEMA_VERSION = 2

JOB_NAMES: dict[int, str] = {
    0: "新手",
    100: "战士", 110: "剑客", 111: "勇士", 112: "英雄",
    120: "准骑士", 121: "骑士", 122: "圣骑士",
    130: "枪战士", 131: "龙骑士", 132: "黑骑士",
    200: "魔法师", 210: "法师（火，毒）", 211: "巫师（火，毒）", 212: "魔导师（火，毒）",
    220: "法师（冰，雷）", 221: "巫师（冰，雷）", 222: "魔导师（冰，雷）",
    230: "牧师", 231: "祭司", 232: "主教",
    300: "弓箭手", 310: "猎人", 311: "射手", 312: "神射手",
    320: "弩弓手", 321: "游侠", 322: "箭神",
    400: "飞侠", 410: "刺客", 411: "无影人", 412: "隐士",
    420: "侠客", 421: "独行客", 422: "侠盗",
    500: "海盗", 510: "拳手", 511: "斗士", 512: "冲锋队长",
    520: "火枪手", 521: "大副", 522: "船长",
    1000: "初心者",
    1100: "魂骑士", 1110: "魂骑士", 1111: "魂骑士", 1112: "魂骑士",
    1200: "炎术士", 1210: "炎术士", 1211: "炎术士", 1212: "炎术士",
    1300: "风灵使者", 1310: "风灵使者", 1311: "风灵使者", 1312: "风灵使者",
    1400: "夜行者", 1410: "夜行者", 1411: "夜行者", 1412: "夜行者",
    1500: "奇袭者", 1510: "奇袭者", 1511: "奇袭者", 1512: "奇袭者",
}

JOB_PARENTS: dict[int, int] = {
    100: 0, 200: 0, 300: 0, 400: 0, 500: 0,
    110: 100, 120: 100, 130: 100,
    111: 110, 121: 120, 131: 130,
    112: 111, 122: 121, 132: 131,
    210: 200, 220: 200, 230: 200,
    211: 210, 221: 220, 231: 230,
    212: 211, 222: 221, 232: 231,
    310: 300, 320: 300,
    311: 310, 321: 320,
    312: 311, 322: 321,
    410: 400, 420: 400,
    411: 410, 421: 420,
    412: 411, 422: 421,
    510: 500, 520: 500,
    511: 510, 521: 520,
    512: 511, 522: 521,
    1100: 1000, 1110: 1100, 1111: 1110, 1112: 1111,
    1200: 1000, 1210: 1200, 1211: 1210, 1212: 1211,
    1300: 1000, 1310: 1300, 1311: 1310, 1312: 1311,
    1400: 1000, 1410: 1400, 1411: 1410, 1412: 1411,
    1500: 1000, 1510: 1500, 1511: 1510, 1512: 1511,
}

COMBAT_KINDS = frozenset({"attack", "heal", "debuff"})
BUFF_KIND = "buff"

SKILL_COLUMNS = (
    "enabled",
    "name",
    "key",
    "mode",
    "reach_x_px",
    "behind_x_px",
    "reach_y_up_px",
    "reach_y_down_px",
    "cast_lock_ms",
    "cooldown_ms",
    "priority",
    "aoe_min_targets",
)

SKILL_MODE_SINGLE = "single_only"
SKILL_MODE_AOE = "aoe_only"
SKILL_MODE_COEXIST = "coexist"

DEFAULT_CAST_LOCK_MS = 300.0
DEFAULT_BUFF_FIRST_DELAY_SEC = 3.0
DEFAULT_BUFF_PRESS_SEC = 0.06
DEFAULT_BUFF_CAST_LOCK_SEC = 0.6
DEFAULT_BUFF_RENEW_LEAD_SEC = 5.0
MIN_INTERVAL_SEC = 1.0


# 法师系职业（含牧师/祭司/主教与炎术士等魔法系分支）：这些职业才开放瞬移设置。
MAGE_JOB_IDS: frozenset[int] = frozenset(
    {200, 210, 211, 212, 220, 221, 222, 230, 231, 232, 1200, 1210, 1211, 1212}
)
_MAGE_NAME_HINTS = ("法师", "魔法师", "牧师", "祭司", "主教", "巫师", "魔导师", "炎术士")
TELEPORT_SKILL_NAME_HINTS = ("快速移动", "瞬间移动", "瞬移", "teleport")


def is_mage_job(job_id: int | str | None, name: str = "") -> bool:
    """判断是否法师相关职业（用于 UI 展示/启用瞬移设置）。"""
    try:
        value = int(job_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if value in MAGE_JOB_IDS:
        return True
    text = str(name or "").strip() or JOB_NAMES.get(value, "")
    return any(hint in text for hint in _MAGE_NAME_HINTS)


def job_has_teleport_skill(
    job_id: int | str | None,
    name: str = "",
    *,
    catalog_path: Path | str | None = None,
) -> bool:
    """判断职业（含前置职业）是否拥有瞬移类移动技能。

    优先从技能目录检查当前职业链的 ``movement`` 技能（牧师/冰雷/火毒等二转以上
    法师拥有「快速移动」，一转魔法师 200 没有）。技能目录不可用/损坏时回退到
    法师系职业判断，避免因可选目录缺失阻塞主链路。
    """
    try:
        value = int(job_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    try:
        catalog = Catalog.load(catalog_path)
    except Exception:
        return is_mage_job(value, name)
    try:
        rows = catalog.skills_for_job(value, include_previous=True, kinds=("movement",))
    except Exception:
        return is_mage_job(value, name)
    for row in rows:
        skill_name = str(row.get("name") or "").strip().lower()
        if not skill_name:
            continue
        if any(hint in skill_name for hint in TELEPORT_SKILL_NAME_HINTS):
            return True
    # 技能目录可用且该职业链没有瞬移类移动技能：明确判定为不支持（如战士/一转魔法师 200）。
    return False


def job_name(job_id: int | str | None) -> str:
    try:
        value = int(job_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return f"职业 {job_id}"
    return JOB_NAMES.get(value, f"职业 {value}")


def job_chain(job_id: int, include_previous: bool = True) -> tuple[int, ...]:
    try:
        current: int | None = int(job_id)
    except (TypeError, ValueError):
        return ()
    chain: list[int] = []
    seen: set[int] = set()
    while current is not None and current not in seen:
        seen.add(current)
        chain.append(current)
        if not include_previous:
            break
        current = JOB_PARENTS.get(current)
    return tuple(chain)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _clean_name(row: dict[str, Any]) -> str:
    raw = str(row.get("name") or "").strip()
    skill_id = _as_int(row.get("skill_id"), 0)
    if not raw or raw.isdigit():
        return f"技能{skill_id}"
    return raw


def _unique_name(base: str, skill_id: int, used: set[str]) -> str:
    name = base
    if name in used:
        name = f"{base}（{skill_id}）"
    index = 2
    while name in used:
        name = f"{base}（{skill_id}-{index}）"
        index += 1
    used.add(name)
    return name


@dataclass(frozen=True)
class Catalog:
    path: Path
    version: int
    source: str
    generated_at: str
    rows: tuple[dict[str, Any], ...]

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Catalog":
        target = Path(path) if path is not None else DEFAULT_CATALOG_PATH
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("技能目录格式错误：顶层必须是对象")
        version = _as_int(payload.get("version"), 0)
        if version < 1:
            raise ValueError("技能目录缺少版本号")
        raw_rows = payload.get("skills")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError("技能目录缺少 skills 数组")
        rows: list[dict[str, Any]] = []
        for item in raw_rows:
            if not isinstance(item, dict):
                continue
            if item.get("skill_id") is None or item.get("job_id") is None:
                continue
            rows.append(dict(item))
        if not rows:
            raise ValueError("技能目录没有有效技能条目")
        return cls(
            path=target,
            version=version,
            source=str(payload.get("source") or ""),
            generated_at=str(payload.get("generated_at") or ""),
            rows=tuple(rows),
        )

    def jobs(self) -> tuple[tuple[int, str], ...]:
        mapping: dict[int, str] = {}
        for row in self.rows:
            job_id = _as_int(row.get("job_id"), -1)
            if job_id < 0:
                continue
            name = str(row.get("job") or "").strip() or job_name(job_id)
            mapping.setdefault(job_id, name)
        return tuple(sorted(mapping.items(), key=lambda item: item[0]))

    def skills_for_job(
        self,
        job_id: int,
        *,
        include_previous: bool = True,
        kinds: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        allowed = frozenset(str(k) for k in kinds) if kinds is not None else None
        chain = job_chain(job_id, include_previous)
        chain_pos = {jid: index for index, jid in enumerate(chain)}
        matched: list[dict[str, Any]] = []
        seen: set[int] = set()
        for row in self.rows:
            jid = _as_int(row.get("job_id"), -1)
            if jid not in chain_pos:
                continue
            if allowed is not None and str(row.get("kind") or "") not in allowed:
                continue
            sid = _as_int(row.get("skill_id"), -1)
            if sid in seen:
                continue
            seen.add(sid)
            matched.append(row)
        matched.sort(
            key=lambda row: (
                chain_pos.get(_as_int(row.get("job_id"), -1), 99),
                -_as_int(row.get("skill_id"), 0),
            )
        )
        return matched

    def combat_rows(
        self, job_id: int, include_previous: bool = True
    ) -> list[dict[str, Any]]:
        return self.skills_for_job(
            job_id, include_previous=include_previous, kinds=COMBAT_KINDS
        )

    def buff_rows(self, job_id: int, include_previous: bool = True) -> list[dict[str, Any]]:
        rows = self.skills_for_job(
            job_id, include_previous=include_previous, kinds=(BUFF_KIND,)
        )
        return [row for row in rows if (_as_float(row.get("buff_time_sec"), 0.0) > 0.0)]

    def filtered_counts(self, job_id: int, include_previous: bool = True) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.skills_for_job(job_id, include_previous=include_previous):
            kind = str(row.get("kind") or "other")
            counts[kind] = counts.get(kind, 0) + 1
        return counts


def _skill_name(row: dict[str, Any]) -> str:
    return _clean_name(row)


def _range_box(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    box = row.get("range")
    if not isinstance(box, dict):
        return None
    lt, rb = box.get("lt"), box.get("rb")
    if not (isinstance(lt, (list, tuple)) and isinstance(rb, (list, tuple))):
        return None
    if len(lt) < 2 or len(rb) < 2:
        return None
    try:
        lx, ly, rx, ry = float(lt[0]), float(lt[1]), float(rb[0]), float(rb[1])
    except (TypeError, ValueError):
        return None
    if not all(value == value for value in (lx, ly, rx, ry)):  # NaN 防御
        return None
    if rx <= lx or ry <= ly:
        return None
    return (rx, -lx, -ly, ry)


def _default_mode(row: dict[str, Any]) -> str:
    mob_count = _as_int(row.get("mob_count"), 1)
    if mob_count >= 2:
        return SKILL_MODE_AOE
    return SKILL_MODE_SINGLE


def _catalog_cast_lock(row: dict[str, Any]) -> tuple[float, str]:
    for key, source in (("action_duration_ms", "action"), ("effect_duration_ms", "effect")):
        value = row.get(key)
        if value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number > 0:
                return number, source
    return DEFAULT_CAST_LOCK_MS, "default"


def _skill_from_row(row: dict[str, Any], name: str) -> dict[str, Any]:
    skill_id = _as_int(row.get("skill_id"), 0)
    box = _range_box(row)
    reach_x, behind_x, reach_y_up, reach_y_down = box if box else (0.0, 0.0, 0.0, 0.0)
    cast_lock_ms, cast_lock_source = _catalog_cast_lock(row)
    has_range = box is not None
    return {
        "enabled": False,
        "name": name,
        "key": "",
        "mode": _default_mode(row),
        "reach_x_px": round(reach_x, 3),
        "behind_x_px": round(behind_x, 3),
        "reach_y_up_px": round(reach_y_up, 3),
        "reach_y_down_px": round(reach_y_down, 3),
        "cast_lock_ms": round(cast_lock_ms, 3),
        "cooldown_ms": round(_as_float(row.get("cooldown_ms"), 0.0), 3),
        "priority": 10,
        "aoe_min_targets": 1,
        "skill_id": skill_id,
        "level": _as_int(row.get("level"), 0),
        "display_name": name,
        "kind": str(row.get("kind") or "attack"),
        "range_source": "wz" if has_range else "missing",
        "calibrated": False,
        "cast_lock_source": cast_lock_source,
        "source_node": str(row.get("source_node") or ""),
        "source": "wz",
        "mob_count": _as_int(row.get("mob_count"), 0),
    }


def _normalize_saved_skill(saved: dict[str, Any], fallback_name: str) -> dict[str, Any]:
    name = str(saved.get("name") or "").strip() or fallback_name
    entry = dict(saved)
    entry["name"] = name
    entry.setdefault("enabled", True)
    entry.setdefault("key", "")
    entry.setdefault("mode", SKILL_MODE_SINGLE)
    for key, default in (
        ("reach_x_px", 120.0),
        ("behind_x_px", 0.0),
        ("reach_y_up_px", 80.0),
        ("reach_y_down_px", 60.0),
        ("cast_lock_ms", DEFAULT_CAST_LOCK_MS),
        ("cooldown_ms", 0.0),
        ("priority", 10),
        ("aoe_min_targets", 1),
    ):
        if key not in entry or entry[key] is None:
            entry[key] = default
    return entry


def _merge_saved_skill(
    base: dict[str, Any], saved: dict[str, Any], catalog_box: tuple[float, float, float, float] | None
) -> dict[str, Any]:
    entry = dict(base)
    entry["enabled"] = bool(saved.get("enabled", True))
    entry["name"] = str(saved.get("name") or base["name"])
    entry["key"] = str(saved.get("key") or "").strip()
    if saved.get("mode") in (SKILL_MODE_SINGLE, SKILL_MODE_AOE, SKILL_MODE_COEXIST):
        entry["mode"] = saved["mode"]
    for key in (
        "reach_x_px",
        "behind_x_px",
        "reach_y_up_px",
        "reach_y_down_px",
        "cast_lock_ms",
        "cooldown_ms",
        "priority",
        "aoe_min_targets",
    ):
        if key in saved and saved[key] is not None:
            try:
                value = float(saved[key])
            except (TypeError, ValueError):
                continue
            entry[key] = int(value) if key in ("priority", "aoe_min_targets") else value
    saved_box = (
        _as_float(saved.get("reach_x_px"), 0.0),
        _as_float(saved.get("behind_x_px"), 0.0),
        _as_float(saved.get("reach_y_up_px"), 0.0),
        _as_float(saved.get("reach_y_down_px"), 0.0),
    )
    catalog_values = catalog_box if catalog_box is not None else (0.0, 0.0, 0.0, 0.0)
    if tuple(round(v, 3) for v in saved_box) != tuple(round(v, 3) for v in catalog_values):
        entry["range_source"] = "manual" if catalog_box is None else "calibrated"
        entry["calibrated"] = True
    if saved.get("calibrated"):
        entry["calibrated"] = True
        if catalog_box is None and saved_box != (0.0, 0.0, 0.0, 0.0):
            entry["range_source"] = "manual"
    for key, value in saved.items():
        if key not in entry:
            entry[key] = value
    for key in ("skill_id", "level", "kind", "display_name", "source_node"):
        if base.get(key) not in (None, ""):
            entry[key] = base[key]
    return entry


def build_combat_entries(
    catalog: Catalog,
    job_id: int,
    saved_skills: Sequence[dict[str, Any]] = (),
    *,
    include_previous: bool = True,
) -> list[dict[str, Any]]:
    rows = catalog.combat_rows(job_id, include_previous)
    by_sid: dict[int, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for item in saved_skills:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name:
            by_name.setdefault(name, item)
        try:
            sid = int(item["skill_id"]) if item.get("skill_id") is not None else None
        except (TypeError, ValueError):
            sid = None
        if sid is not None:
            by_sid.setdefault(sid, item)

    used_names: set[str] = set()
    entries: list[dict[str, Any]] = []
    used_saved_ids: set[int] = set()
    for row in rows:
        sid = _as_int(row.get("skill_id"), 0)
        saved = by_sid.get(sid) or by_name.get(_skill_name(row))
        if saved is not None:
            used_saved_ids.add(id(saved))
        name = _unique_name(_skill_name(row), sid, used_names)
        base = _skill_from_row(row, name)
        if saved is not None:
            entry = _merge_saved_skill(base, saved, _range_box(row))
            entry["name"] = name
            entry["display_name"] = name
            entries.append(entry)
        else:
            entries.append(base)

    for item in saved_skills:
        if not isinstance(item, dict) or id(item) in used_saved_ids:
            continue
        if item.get("skill_id") is not None:
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        normalized = _normalize_saved_skill(item, name)
        normalized["name"] = _unique_name(str(normalized["name"]), 0, used_names)
        entries.append(normalized)
    return entries


def _buff_defaults(row: dict[str, Any], lead_sec: float) -> dict[str, Any]:
    time_sec = _as_float(row.get("buff_time_sec"), 0.0)
    interval = max(MIN_INTERVAL_SEC, round(time_sec - max(0.0, float(lead_sec)), 3))
    cast_lock_ms, _ = _catalog_cast_lock(row)
    cast_lock = max(DEFAULT_BUFF_PRESS_SEC, round(cast_lock_ms / 1000.0, 3))
    if cast_lock <= DEFAULT_BUFF_PRESS_SEC:
        cast_lock = DEFAULT_BUFF_CAST_LOCK_SEC
    return {
        "interval_sec": interval,
        "first_delay_sec": DEFAULT_BUFF_FIRST_DELAY_SEC,
        "press_sec": DEFAULT_BUFF_PRESS_SEC,
        "cast_lock_sec": cast_lock,
    }


def _buff_from_row(row: dict[str, Any], name: str, lead_sec: float) -> dict[str, Any]:
    defaults = _buff_defaults(row, lead_sec)
    return {
        "name": name,
        "keys": [],
        "interval_sec": defaults["interval_sec"],
        "first_delay_sec": defaults["first_delay_sec"],
        "press_sec": defaults["press_sec"],
        "cast_lock_sec": defaults["cast_lock_sec"],
        "enabled": False,
        "skill_id": _as_int(row.get("skill_id"), 0),
        "buff_time_sec": round(_as_float(row.get("buff_time_sec"), 0.0), 3),
        "source": "wz",
        "display_name": name,
    }


def _merge_saved_buff(base: dict[str, Any], saved: dict[str, Any]) -> dict[str, Any]:
    entry = dict(base)
    entry["name"] = str(saved.get("name") or base["name"])
    keys = saved.get("keys")
    entry["keys"] = [str(k) for k in keys] if isinstance(keys, (list, tuple)) else []
    entry["enabled"] = bool(saved.get("enabled", False))
    for key in ("interval_sec", "first_delay_sec", "press_sec", "cast_lock_sec"):
        if key in saved and saved[key] is not None:
            try:
                entry[key] = float(saved[key])
            except (TypeError, ValueError):
                continue
    for key, value in saved.items():
        if key not in entry:
            entry[key] = value
    for key in ("skill_id", "buff_time_sec", "source", "display_name"):
        if base.get(key) not in (None, ""):
            entry[key] = base[key]
    if float(entry.get("cast_lock_sec", 0.0)) < float(entry.get("press_sec", 0.0)):
        entry["cast_lock_sec"] = float(entry.get("press_sec", 0.0))
    return entry


def build_buff_entries(
    catalog: Catalog,
    job_id: int,
    saved_buffs: Sequence[dict[str, Any]] = (),
    *,
    lead_sec: float = DEFAULT_BUFF_RENEW_LEAD_SEC,
    include_previous: bool = True,
) -> list[dict[str, Any]]:
    rows = catalog.buff_rows(job_id, include_previous)
    by_sid: dict[int, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for item in saved_buffs:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name:
            by_name.setdefault(name, item)
        try:
            sid = int(item["skill_id"]) if item.get("skill_id") is not None else None
        except (TypeError, ValueError):
            sid = None
        if sid is not None:
            by_sid.setdefault(sid, item)

    used_names: set[str] = set()
    used_saved_ids: set[int] = set()
    entries: list[dict[str, Any]] = []
    for row in rows:
        sid = _as_int(row.get("skill_id"), 0)
        saved = by_sid.get(sid) or by_name.get(_skill_name(row))
        if saved is not None:
            used_saved_ids.add(id(saved))
        name = _unique_name(_skill_name(row), sid, used_names)
        base = _buff_from_row(row, name, lead_sec)
        if saved is not None:
            entry = _merge_saved_buff(base, saved)
            entry["name"] = name
            entry["display_name"] = name
            entries.append(entry)
        else:
            entries.append(base)

    for item in saved_buffs:
        if not isinstance(item, dict) or id(item) in used_saved_ids:
            continue
        if item.get("skill_id") is not None:
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        entry = dict(item)
        entry.setdefault("keys", [])
        entry.setdefault("enabled", True)
        entry["name"] = _unique_name(name, 0, used_names)
        entries.append(entry)
    return entries
