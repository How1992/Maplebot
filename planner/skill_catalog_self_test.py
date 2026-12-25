"""planner.skill_catalog 自检。"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planner.skill_catalog import (
    Catalog,
    build_buff_entries,
    build_combat_entries,
    job_chain,
)


def _catalog() -> Catalog:
    return Catalog.load()


def catalog_samples() -> str:
    catalog = _catalog()
    if catalog.version < 2:
        raise AssertionError(f"目录版本应为 v2: {catalog.version}")
    if len(catalog.rows) < 500:
        raise AssertionError(f"目录技能数量异常: {len(catalog.rows)}")
    jobs = dict(catalog.jobs())
    if jobs.get(230) != "牧师" or jobs.get(220) != "法师（冰，雷）":
        raise AssertionError(f"职业名缺失: 230={jobs.get(230)} 220={jobs.get(220)}")

    rows_230 = {int(row["skill_id"]): row for row in catalog.combat_rows(230)}
    if 2301005 not in rows_230 or rows_230[2301005]["kind"] != "attack":
        raise AssertionError("牧师应包含攻击技能圣箭术")
    if rows_230[2301005]["range"] is not None:
        raise AssertionError("圣箭术按客户端数据应缺范围（需手填）")
    # 前置职业 200 的主动技能应一并带入
    if 2001004 not in rows_230:
        raise AssertionError("牧师职业链未包含前置魔法师技能")
    # 被动/移动不进入技能列表
    if any(row["name"] in ("快速移动", "魔力吸收") for row in rows_230.values()):
        raise AssertionError("被动/移动技能不应进入主动技能列表")

    buffs_230 = {int(row["skill_id"]): row for row in catalog.buff_rows(230)}
    for sid, seconds in ((2301003, 300.0), (2301004, 200.0), (2001002, 600.0)):
        if sid not in buffs_230:
            raise AssertionError(f"牧师 Buff 链缺少 {sid}")
        if abs(float(buffs_230[sid]["buff_time_sec"]) - seconds) > 1e-6:
            raise AssertionError(f"Buff {sid} 时长错误: {buffs_230[sid]['buff_time_sec']}")

    rows_220 = {int(row["skill_id"]): row for row in catalog.combat_rows(220)}
    if 2201005 not in rows_220 or rows_220[2201005]["range"] is None:
        raise AssertionError("法师冰雷应包含带 WZ 范围的雷电术")
    if 2201003 in rows_220 and rows_220[2201003]["kind"] != "debuff":
        raise AssertionError("缓速术应分类为 debuff，不参与主攻推荐")
    buffs_220 = {int(row["skill_id"]): row for row in catalog.buff_rows(220)}
    if 2201001 not in buffs_220 or abs(float(buffs_220[2201001]["buff_time_sec"]) - 200.0) > 1e-6:
        raise AssertionError("法师冰雷应包含 200 秒精神力 Buff")
    return (
        f"目录 {len(catalog.rows)} 技能 / {len(jobs)} 职业；"
        "牧师含圣箭术+前置魔法弹、Buff 神之保护/祝福/魔法盾；法师冰雷含雷电术/精神力"
    )


def job_chain_rules() -> str:
    if job_chain(232) != (232, 231, 230, 200, 0):
        raise AssertionError(f"主教转职链错误: {job_chain(232)}")
    if job_chain(232, include_previous=False) != (232,):
        raise AssertionError("关闭前置职业后应只返回当前职业")
    if job_chain(220) != (220, 200, 0):
        raise AssertionError(f"法师冰雷转职链错误: {job_chain(220)}")
    return "232→231→230→200→0，220→200→0，关闭开关仅当前职业"


def combat_entry_mapping() -> str:
    catalog = _catalog()
    entries = build_combat_entries(catalog, 230, [])
    by_sid = {int(item["skill_id"]): item for item in entries if item.get("skill_id") is not None}
    names = [item["name"] for item in entries]
    if len(names) != len(set(names)):
        raise AssertionError(f"技能名重复: {names}")
    arrow = by_sid[2301005]
    if arrow["enabled"] or arrow["key"] != "":
        raise AssertionError(f"新载入技能默认不应勾选: {arrow}")
    if arrow["range_source"] != "missing" or arrow["reach_x_px"] != 0.0:
        raise AssertionError(f"缺范围技能标记错误: {arrow}")
    heal = by_sid[2301002]
    if (heal["reach_x_px"], heal["behind_x_px"], heal["reach_y_up_px"], heal["reach_y_down_px"]) != (
        300.0, 300.0, 200.0, 200.0,
    ):
        raise AssertionError(f"群体治愈范围映射错误: {heal}")

    entries_220 = build_combat_entries(catalog, 220, [])
    thunder = next(item for item in entries_220 if item.get("skill_id") == 2201005)
    if (thunder["reach_x_px"], thunder["behind_x_px"], thunder["reach_y_up_px"], thunder["reach_y_down_px"]) != (
        170.0, 170.0, 70.0, 70.0,
    ):
        raise AssertionError(f"雷电术范围映射错误: {thunder}")
    if thunder["mode"] != "aoe_only" or thunder["cast_lock_ms"] != 525.0:
        raise AssertionError(f"雷电术默认模式/前摇错误: {thunder}")

    saved = [
        {
            "name": "圣箭术", "skill_id": 2301005, "key": "a", "enabled": True,
            "mode": "single_only", "reach_x_px": 120.0, "behind_x_px": 0.0,
            "reach_y_up_px": 80.0, "reach_y_down_px": 60.0, "cast_lock_ms": 800.0,
            "cooldown_ms": 0.0, "priority": 10, "aoe_min_targets": 1,
            "calibrated": True, "range_source": "manual",
        },
        {"name": "群体治愈", "skill_id": 2301002, "key": "s", "enabled": True, "priority": 5},
        {"name": "normal_attack", "key": "ctrl", "enabled": True, "priority": 1},
    ]
    merged = build_combat_entries(catalog, 230, saved)
    merged_by_sid = {int(item["skill_id"]): item for item in merged if item.get("skill_id") is not None}
    arrow_saved = merged_by_sid[2301005]
    if arrow_saved["key"] != "a" or arrow_saved["reach_x_px"] != 120.0:
        raise AssertionError(f"已保存按键/手填范围未保留: {arrow_saved}")
    if not arrow_saved["calibrated"] or arrow_saved["range_source"] != "manual":
        raise AssertionError(f"手填范围应标记为 manual/calibrated: {arrow_saved}")
    heal_saved = merged_by_sid[2301002]
    if heal_saved["key"] != "s" or not heal_saved["enabled"] or heal_saved["priority"] != 5:
        raise AssertionError(f"已保存启用/按键/优先未保留: {heal_saved}")
    if merged[-1]["name"] != "normal_attack" or merged[-1]["key"] != "ctrl":
        raise AssertionError(f"自定义技能未追加保留: {merged[-1]}")

    # 切换职业不叠加：其它职业的目录技能（带 skill_id）必须丢弃，只保留目录外自定义技能
    switched = build_combat_entries(catalog, 220, saved)
    switched_sids = {int(item["skill_id"]) for item in switched if item.get("skill_id") is not None}
    if 2301005 in switched_sids or 2301002 in switched_sids:
        raise AssertionError("切换职业后旧职业技能仍残留")
    expected_220 = {int(row["skill_id"]) for row in catalog.combat_rows(220)}
    if switched_sids != expected_220:
        raise AssertionError(f"切换职业后技能集合不正确: {switched_sids ^ expected_220}")
    if [item["name"] for item in switched].count("normal_attack") != 1:
        raise AssertionError("自定义技能应保留且不重复")
    names_switched = [item["name"] for item in switched]
    if len(names_switched) != len(set(names_switched)):
        raise AssertionError("切换职业后技能名重复")
    return "默认全部不勾选、缺范围标记、范围映射、按键/手填保留、切换职业不叠加"


def buff_entry_mapping() -> str:
    catalog = _catalog()
    buffs = build_buff_entries(catalog, 230, [], lead_sec=5.0)
    by_sid = {int(item["skill_id"]): item for item in buffs if item.get("skill_id") is not None}
    expectations = {2301003: 295.0, 2301004: 195.0, 2001002: 595.0}
    for sid, interval in expectations.items():
        item = by_sid[sid]
        if abs(float(item["interval_sec"]) - interval) > 1e-6:
            raise AssertionError(f"Buff {sid} 周期错误: {item['interval_sec']} != {interval}")
        if item["enabled"] or item["keys"]:
            raise AssertionError(f"新载入 Buff {sid} 应默认未启用且按键为空: {item}")
    # 提前量变化重算周期
    no_lead = build_buff_entries(catalog, 230, [], lead_sec=0.0)
    target = next(item for item in no_lead if item.get("skill_id") == 2301003)
    if abs(float(target["interval_sec"]) - 300.0) > 1e-6:
        raise AssertionError(f"提前量 0 时周期应等于时长: {target['interval_sec']}")

    saved = [
        {
            "name": "祝福",
            "skill_id": 2301004,
            "keys": ["2"],
            "interval_sec": 190.0,
            "first_delay_sec": 3.0,
            "press_sec": 0.06,
            "cast_lock_sec": 0.7,
            "enabled": True,
        },
        {
            "name": "宠物药",
            "keys": ["home"],
            "interval_sec": 1800.0,
            "first_delay_sec": 3.0,
            "press_sec": 0.06,
            "cast_lock_sec": 0.6,
            "enabled": True,
        },
    ]
    merged = build_buff_entries(catalog, 230, saved, lead_sec=5.0)
    merged_by_sid = {
        int(item["skill_id"]): item for item in merged if item.get("skill_id") is not None
    }
    bless = merged_by_sid[2301004]
    if bless["keys"] != ["2"] or not bless["enabled"] or bless["interval_sec"] != 190.0:
        raise AssertionError(f"已保存 Buff 按键/启用/周期未保留: {bless}")
    if merged[-1]["name"] != "宠物药" or merged[-1]["keys"] != ["home"]:
        raise AssertionError(f"自定义 Buff 未保留: {merged[-1]}")
    switched = build_buff_entries(catalog, 220, merged, lead_sec=5.0)
    switched_sids = {int(item["skill_id"]) for item in switched if item.get("skill_id") is not None}
    if 2301004 in switched_sids or 2301003 in switched_sids:
        raise AssertionError("切换职业后旧职业 Buff 仍残留")
    if switched[-1]["name"] != "宠物药":
        raise AssertionError("切换职业后自定义 Buff 应保留")
    return "Buff 周期=时长−提前量，按键/启用保留，切换职业不叠加，自定义 Buff 追加"


_TESTS = (
    ("catalog", catalog_samples),
    ("job_chain", job_chain_rules),
    ("combat_entries", combat_entry_mapping),
    ("buff_entries", buff_entry_mapping),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="技能目录与职业技能映射自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)
    failed = 0
    for name, test in _TESTS:
        if args.only and args.only != name:
            continue
        try:
            detail = test()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"[PASS] {name}: {detail}")
    if failed:
        print(f"[RESULT] {failed} 项失败")
        return 1
    print("[RESULT] 技能目录与职业技能映射自检全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
