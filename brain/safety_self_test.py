"""T5.1 Safety 自检：吃药不夺权 / 遮挡宽限停手 / 死亡确认 / 弹窗告警 / 降级沉默。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.safety_self_test

全部离线：WorldState 与 StatusBar 用合成数据，不碰游戏与硬件。
"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.safety import Safety, load_safety_params
from contracts import SAFETY, StatusBar, WorldState

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"


class _StubCombat:
    """只跑图不打怪：Brain 在 combat_enabled=false 时只调用 reset。"""

    def __init__(self) -> None:
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1


def _params(**overrides) -> dict:
    params = load_safety_params(_PROFILE)
    params.update(
        hp_potion_pct=60.0,
        mp_potion_pct=30.0,
        potion_cooldown_sec=1.0,
        potion_hold_sec=0.06,
        potion_ttl_pad_sec=0.02,
        potion_confirm_sec=0.0,
        key_ttl_sec=0.2,
        status_occluded_grace_sec=0.8,
        dead_hp_pct=0.5,
        dead_confirm_sec=1.0,
    )
    params.update(overrides)
    return params


def _brain(safety: Safety) -> Brain:
    profile = {
        "brain": {
            "safety_enabled": True,
            "event_enabled": False,
            "combat_enabled": False,
            "handover_reset_nav": True,
        }
    }
    return Brain(combat=_StubCombat(), profile=profile, safety=safety)


def _world(bar: StatusBar | None, alerts: tuple[str, ...] = ()) -> WorldState:
    return WorldState(
        wx=0.0,
        wy=0.0,
        vx=0.0,
        vy=0.0,
        eff_x=0.0,
        plat_id=1,
        rope_id=None,
        status_bar=bar,
        alerts=alerts,
    )


def _bar(hp: float | None, mp: float | None, *, occluded: bool = False) -> StatusBar:
    return StatusBar(
        ts=0.0,
        hp_pct=hp,
        mp_pct=mp,
        available=not occluded and hp is not None,
        occluded=occluded,
        source="hsv",
    )


def potion_does_not_take_ownership() -> str:
    params = _params()
    safety = Safety(params=params)
    brain = _brain(safety)
    world = _world(_bar(50.0, 80.0))
    first = brain.update(world, 0.0)
    if first.owner != "Patrol" or first.request is not None:
        raise AssertionError(f"吃药不应夺取控制权: {first}")
    if first.safety_request is None or first.safety_request.priority != SAFETY:
        raise AssertionError(f"吃药请求缺失或优先级错误: {first.safety_request}")
    expected_key = (str(params["hp_potion_key"]),)
    if first.safety_request.keys != expected_key:
        raise AssertionError(f"HP 药键位错误: {first.safety_request.keys} != {expected_key}")
    during = brain.update(world, 0.03)
    if during.safety_request is None:
        raise AssertionError("按住期内应持续续期")
    after = brain.update(world, 1.2)
    if after.safety_request is None:
        raise AssertionError("冷却结束且仍低血应再次吃药")
    return f"keys={first.safety_request.keys}, owner=Patrol"


def potion_requires_confirmation_and_never_at_zero() -> str:
    params = _params(potion_confirm_sec=0.3)
    safety = Safety(params=params)
    brain = _brain(safety)
    world = _world(_bar(50.0, 80.0))
    if brain.update(world, 0.0).safety_request is not None:
        raise AssertionError("低血未持续确认时间不应吃药")
    if brain.update(world, 0.29).safety_request is not None:
        raise AssertionError("确认时间未满不应吃药")
    if brain.update(world, 0.31).safety_request is None:
        raise AssertionError("确认时间满足后应吃药")
    zero = _world(_bar(0.0, 80.0))
    zero_safety = Safety(params=params)
    zero_brain = _brain(zero_safety)
    for moment in (0.0, 0.2, 0.5):
        decision = zero_brain.update(zero, moment)
        if decision.safety_request is not None:
            raise AssertionError("HP=0 时绝不能触发喝药")
    return "confirm 0.3s; hp=0 never potions"


def occlusion_grace_then_stop() -> str:
    safety = Safety(params=_params())
    brain = _brain(safety)
    hidden = _world(_bar(None, None, occluded=True))
    if brain.update(hidden, 0.0).owner != "Patrol":
        raise AssertionError("遮挡宽限内不应停手")
    if brain.update(hidden, 0.5).owner != "Patrol":
        raise AssertionError("遮挡 0.5s 仍应处于宽限")
    stopped = brain.update(hidden, 0.9)
    if stopped.owner != "Safety" or stopped.request is None:
        raise AssertionError(f"遮挡超宽限必须 Safety 停手: {stopped}")
    if stopped.request.keys:
        raise AssertionError(f"停手必须全松: {stopped.request.keys}")
    if "status_bar_occluded" not in stopped.reason:
        raise AssertionError(f"停手原因错误: {stopped.reason}")
    recovered = brain.update(_world(_bar(80.0, 80.0)), 1.0)
    if recovered.owner != "Patrol" or recovered.handover_from != "Safety":
        raise AssertionError(f"恢复后应交还 Patrol 并标记交接: {recovered}")
    return "stop_at=0.9s, resume=Patrol"


def dead_requires_confirmation() -> str:
    safety = Safety(params=_params())
    brain = _brain(safety)
    dead = _world(_bar(0.0, 50.0))
    if brain.update(dead, 0.0).owner != "Patrol":
        raise AssertionError("死亡首帧不应立刻停手（防误读）")
    stopped = brain.update(dead, 1.1)
    if stopped.owner != "Safety" or "dead" not in stopped.reason:
        raise AssertionError(f"HP=0 持续 1s 必须停手: {stopped}")
    return stopped.reason


def popup_alert_stops_immediately() -> str:
    safety = Safety(params=_params())
    brain = _brain(safety)
    stopped = brain.update(_world(_bar(80.0, 80.0), ("lie_detector",)), 0.0)
    if stopped.owner != "Safety" or "lie_detector" not in stopped.reason:
        raise AssertionError(f"测谎弹窗必须立即停手: {stopped}")
    recovered = brain.update(_world(_bar(80.0, 80.0)), 0.1)
    if recovered.owner != "Patrol":
        raise AssertionError("告警消失后应交还 Patrol")
    return stopped.reason


def no_status_bar_is_silent() -> str:
    safety = Safety(params=_params())
    brain = _brain(safety)
    for moment in (0.0, 1.0, 5.0):
        decision = brain.update(_world(None), moment)
        if decision.owner != "Patrol" or decision.safety_request is not None:
            raise AssertionError(f"状态栏未配置时必须静默降级: {decision}")
    return "silent"


def reset_clears_timers() -> str:
    safety = Safety(params=_params())
    brain = _brain(safety)
    hidden = _world(_bar(None, None, occluded=True))
    brain.update(hidden, 0.0)
    safety.reset()
    decision = brain.update(_world(_bar(80.0, 80.0)), 0.1)
    if decision.owner != "Patrol":
        raise AssertionError("重置后应清空遮挡计时")
    return "timers_cleared"


def emergency_popup_preempts_reconnect() -> str:
    """测谎弹窗必须优先于公告弹窗/重连：绝不能在上面继续按登录键。"""
    safety = Safety(params=_params())
    brain = _brain(safety)
    decision = brain.update(
        _world(_bar(80.0, 80.0), ("notice_popup", "lie_detector")), 0.0
    )
    if decision.owner != "Safety" or decision.request is None:
        raise AssertionError(f"测谎弹窗必须立即停手: {decision}")
    if decision.request.keys:
        raise AssertionError(f"测谎停手不得带任何按键: {decision.request.keys}")
    if "lie_detector" not in decision.reason:
        raise AssertionError(f"停手原因应指向测谎弹窗: {decision.reason}")
    return decision.reason


_TESTS = (
    ("potion_does_not_take_ownership", potion_does_not_take_ownership),
    ("potion_requires_confirmation_and_never_at_zero", potion_requires_confirmation_and_never_at_zero),
    ("occlusion_grace_then_stop", occlusion_grace_then_stop),
    ("dead_requires_confirmation", dead_requires_confirmation),
    ("popup_alert_stops_immediately", popup_alert_stops_immediately),
    ("emergency_popup_preempts_reconnect", emergency_popup_preempts_reconnect),
    ("no_status_bar_is_silent", no_status_bar_is_silent),
    ("reset_clears_timers", reset_clears_timers),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.1 Safety 自检")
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
