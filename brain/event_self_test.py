"""T5.3 Event 自检：红点停留 / 符文冷却 / 掉落拾取 / 抢占顺序，全部离线。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.event_self_test

WorldState 使用合成红点/符文/掉落，不依赖游戏画面与硬件。
"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.combat import CombatDecision
from brain.event import EventManager
from contracts import COMBAT, EVENT, SAFETY, KeyRequest, WorldState

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "event_profile.json"


class _StubSafety:
    def __init__(self) -> None:
        self.active = False

    def update(self, world, now, dt=0.0):
        request = KeyRequest((), SAFETY, 0.2) if self.active else None
        return self.active, request, "stub_safety"

    def reset(self) -> None:
        self.active = False


class _StubEvent:
    def __init__(self) -> None:
        self.active = False

    def update(self, world, now, dt=0.0):
        request = KeyRequest((), EVENT, 0.2) if self.active else None
        return self.active, request, "stub_event"

    def reset(self) -> None:
        self.active = False


class _StubCombat:
    def __init__(self) -> None:
        self.active = False

    def update(self, world, now, dt=0.0):
        request = KeyRequest(("ctrl",), COMBAT, 0.1) if self.active else None
        return CombatDecision(self.active, request, "stub_combat")

    def reset(self) -> None:
        self.active = False


def _params(**overrides) -> dict:
    params = {
        "enabled": True,
        "key_ttl_sec": 0.2,
        "ttl_pad_sec": 0.02,
        "red_dot": {
            "enabled": True,
            "radius_x_px": 100.0,
            "radius_y_px": 80.0,
            "trigger_sec": 0.2,
            "pause_sec": 0.3,
            "cooldown_sec": 0.5,
            "action": "pause",
        },
        "rune": {
            "enabled": True,
            "trigger_radius_x_px": 60.0,
            "trigger_radius_y_px": 60.0,
            "confirm_frames": 2,
            "key": "up",
            "hold_sec": 0.05,
            "cooldown_sec": 1.0,
        },
        "drops": {
            "enabled": True,
            "valuable_class_ids": [10],
            "valuable_names": [],
            "min_score": 0.35,
            "max_age_sec": 10.0,
            "radius_x_px": 60.0,
            "radius_y_above_px": 50.0,
            "radius_y_below_px": 30.0,
            "confirm_frames": 2,
            "pickup_key": "z",
            "hold_sec": 0.05,
            "cooldown_sec": 0.5,
        },
    }
    params.update(overrides)
    return params


def _world(**overrides) -> WorldState:
    data = {
        "wx": 0.0,
        "wy": 0.0,
        "vx": 0.0,
        "vy": 0.0,
        "eff_x": 0.0,
        "plat_id": 1,
        "rope_id": None,
    }
    data.update(overrides)
    return WorldState(**data)


def _drop(**overrides) -> dict:
    item = {
        "cls": 10,
        "name": "金币",
        "score": 0.9,
        "bbox": (30.0, -10.0, 50.0, 10.0),
        "cx": 40.0,
        "cy": 0.0,
        "obs_ts": 0.0,
        "bridged": False,
        "state": "live",
        "kind": "drop",
    }
    item.update(overrides)
    return item


def red_dot_dwell_pause_and_retrigger() -> str:
    event = EventManager(params=_params())
    near = _world(red_dots=((50.0, 0.0),))
    if event.update(near, 0.0)[0]:
        raise AssertionError("红点刚出现不应立即触发")
    if event.update(near, 0.1)[0]:
        raise AssertionError("停留未满 trigger_sec 不应触发")
    active, request, reason = event.update(near, 0.25)
    if not active or request is None or request.keys:
        raise AssertionError(f"红点停留超时应全松停手: {active} {request} {reason}")
    if "red_pause" not in reason:
        raise AssertionError(f"停手原因错误: {reason}")
    if not event.update(near, 0.3)[0]:
        raise AssertionError("pause_sec 内应持续停手")
    if event.update(near, 0.6)[0]:
        raise AssertionError("冷却期内不应重复停手")
    if not event.update(near, 1.1)[0]:
        raise AssertionError("冷却结束且红点仍在应再次停手")
    return "dwell -> pause -> cooldown -> retrigger"


def red_dot_leaving_resets_dwell() -> str:
    event = EventManager(params=_params())
    near = _world(red_dots=((50.0, 0.0),))
    event.update(near, 0.0)
    event.update(near, 0.1)
    event.update(_world(red_dots=()), 0.15)
    event.update(near, 0.2)
    if event.update(near, 0.35)[0]:
        raise AssertionError("红点离开后停留计时必须清零")
    if not event.update(near, 0.45)[0]:
        raise AssertionError("重新停留满时长应触发")
    return "leave resets dwell"


def red_dot_channel_reserved() -> str:
    params = _params()
    params["red_dot"]["action"] = "channel"
    event = EventManager(params=params)
    near = _world(red_dots=((50.0, 0.0),))
    event.update(near, 0.0)
    active, request, reason = event.update(near, 0.25)
    if not active or request.keys or "channel_reserved" not in reason:
        raise AssertionError(f"换线应标记预留并安全停手: {active} {reason}")
    return reason


def rune_confirm_press_and_cooldown() -> str:
    event = EventManager(params=_params())
    near = _world(rune_pos=(30.0, 0.0))
    if event.update(near, 0.0)[0]:
        raise AssertionError("符文确认帧数未满不应触发")
    active, request, reason = event.update(near, 0.01)
    if not active or request is None or request.keys != ("up",):
        raise AssertionError(f"符文应按配置键: {active} {request} {reason}")
    if "rune" not in reason:
        raise AssertionError(f"符文原因错误: {reason}")
    if not event.update(near, 0.03)[0]:
        raise AssertionError("按住窗口内应保持按键")
    if event.update(near, 0.07)[0]:
        raise AssertionError("冷却期内不应重复解符文")
    if event.update(near, 1.08)[0]:
        raise AssertionError("冷却后仍需重新确认")
    if not event.update(near, 1.09)[0]:
        raise AssertionError("冷却结束且符文仍在应再次尝试")
    if event.update(_world(rune_pos=(300.0, 0.0)), 2.2)[0]:
        raise AssertionError("符文不在附近不应触发")
    return "confirm -> key -> cooldown"


def drop_pickup_and_filters() -> str:
    event = EventManager(params=_params())
    player = {"feet": (0.0, 0.0)}
    near = _world(drops=(_drop(),), yolo_player=player)
    if event.update(near, 0.0)[0]:
        raise AssertionError("掉落确认帧数未满不应拾取")
    active, request, reason = event.update(near, 0.01)
    if not active or request is None or request.keys != ("z",):
        raise AssertionError(f"高价值掉落应按拾取键: {active} {request} {reason}")
    if "drop" not in reason:
        raise AssertionError(f"掉落原因错误: {reason}")
    if not event.update(near, 0.03)[0]:
        raise AssertionError("拾取按住窗口内应保持按键")
    if event.update(near, 0.08)[0]:
        raise AssertionError("拾取后应立即交还，不应持续掌权")
    cases = (
        (_world(drops=(_drop(cls=11, name="杂物"),), yolo_player=player), "非高价值"),
        (_world(drops=(_drop(cx=200.0),), yolo_player=player), "距离过远"),
        (_world(drops=(_drop(bridged=True),), yolo_player=player), "桥接框"),
        (_world(drops=(_drop(obs_ts=-100.0),), yolo_player=player), "过期框"),
        (_world(drops=(_drop(),)), "缺人物脚底"),
    )
    for world, label in cases:
        if event.update(world, 0.2)[0]:
            raise AssertionError(f"{label}不应触发拾取")
    return "pickup key + filters"


def missing_player_feet_degrades() -> str:
    event = EventManager(params=_params())
    world = _world(
        drops=(_drop(),),
        yolo_player=None,
        cv_player={"feet": (100.0, 0.0), "fresh": False},
    )
    if event.update(world, 0.0)[0] or event.update(world, 0.02)[0]:
        raise AssertionError("脚底缺失/过期时掉落拾取必须降级")
    return "no fresh feet -> no pickup"


def disabled_and_empty_filters_degrade() -> str:
    params = _params(enabled=False)
    if EventManager(params=params).update(_world(red_dots=((0.0, 0.0),)), 1.0)[0]:
        raise AssertionError("enabled=false 必须全静默")
    params = _params()
    params["drops"]["valuable_class_ids"] = []
    params["drops"]["valuable_names"] = []
    event = EventManager(params=params)
    world = _world(drops=(_drop(),), yolo_player={"feet": (0.0, 0.0)})
    for moment in (0.0, 0.02, 0.5):
        if event.update(world, moment)[0]:
            raise AssertionError("掉落过滤器为空时不得拾取")
    return "disabled / empty filter -> no trigger"


def brain_priority_and_handover() -> str:
    safety = _StubSafety()
    event = _StubEvent()
    combat = _StubCombat()
    brain = Brain(
        combat=combat,
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": True,
                "combat_enabled": True,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
        event=event,
    )
    world = _world()
    safety.active = event.active = combat.active = True
    if brain.update(world, 0.0).owner != "Safety":
        raise AssertionError("Safety 必须压过 Event/Combat")
    safety.active = False
    if brain.update(world, 0.1).owner != "Event":
        raise AssertionError("Event 必须压过 Combat")
    event.active = False
    if brain.update(world, 0.2).owner != "Combat":
        raise AssertionError("Event 结束后应由 Combat 掌权")
    event.active = True
    decision = brain.update(world, 0.3)
    if decision.owner != "Event" or decision.handover_from != "Combat":
        raise AssertionError(f"Event 抢占 Combat 应标记交接: {decision}")
    event.active = False
    decision = brain.update(world, 0.4)
    if decision.handover_from != "Event":
        raise AssertionError(f"Event 结束必须交还并触发导航重置: {decision}")
    return "Safety > Event > Combat > Patrol"


_TESTS = (
    ("red_dot_dwell_pause_and_retrigger", red_dot_dwell_pause_and_retrigger),
    ("red_dot_leaving_resets_dwell", red_dot_leaving_resets_dwell),
    ("red_dot_channel_reserved", red_dot_channel_reserved),
    ("rune_confirm_press_and_cooldown", rune_confirm_press_and_cooldown),
    ("drop_pickup_and_filters", drop_pickup_and_filters),
    ("missing_player_feet_degrades", missing_player_feet_degrades),
    ("disabled_and_empty_filters_degrade", disabled_and_empty_filters_degrade),
    ("brain_priority_and_handover", brain_priority_and_handover),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.3 Event 自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)
    failures = 0
    for name, test in _TESTS:
        if args.only and name != args.only:
            continue
        try:
            print(f"[PASS] {name}: {test()}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
