"""T5.4 看门狗自检：软卡死脱困 / 收益提醒 / 心跳兜底 / Safety 集成，全部离线。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.watchdog_self_test
"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.safety import Safety, load_safety_params
from brain.watchdog import HeartbeatWatchdog, SafetyWatchdog
from contracts import KeyRequest, StatusBar, WorldState

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _StubCombat:
    def reset(self) -> None:
        pass


def _soft(**overrides) -> dict:
    params = {
        "enabled": True,
        "window_sec": 0.2,
        "area_px": 20.0,
        "replan_threshold": 2,
        "min_samples": 5,
        "max_escapes": 2,
        "escape_hold_sec": 0.1,
        "escape_cooldown_sec": 0.2,
        "escape_keys_left": ["left", "alt"],
        "escape_keys_right": ["right", "alt"],
        "on_exhausted": "stop",
    }
    params.update(overrides)
    return params


def _zero(**overrides) -> dict:
    params = {
        "enabled": False,
        "remind_sec": 0.2,
        "cooldown_sec": 0.5,
        "consider_combat_casts": True,
    }
    params.update(overrides)
    return params


def _heartbeat(**overrides) -> dict:
    params = {
        "enabled": True,
        "tick_stall_sec": 0.2,
        "startup_grace_sec": 0.5,
        "check_interval_sec": 0.05,
        "state_not_ready_sec": 0.4,
    }
    params.update(overrides)
    return params


def _params(soft=None, zero=None, heartbeat=None, **overrides) -> dict:
    params = {
        "enabled": True,
        "key_ttl_sec": 0.2,
        "ttl_pad_sec": 0.02,
        "soft_stuck": _soft() if soft is None else soft,
        "zero_kill": _zero() if zero is None else zero,
        "heartbeat": _heartbeat() if heartbeat is None else heartbeat,
    }
    params.update(overrides)
    return params


def _world(x: float = 0.0, y: float = 0.0, bar: StatusBar | None = None) -> WorldState:
    return WorldState(
        wx=x,
        wy=y,
        vx=0.0,
        vy=0.0,
        eff_x=x,
        plat_id=1,
        rope_id=None,
        status_bar=bar,
    )


def _feed(event: SafetyWatchdog, times, x: float = 0.0, y: float = 0.0):
    result = (False, None, "")
    for moment in times:
        result = event.update(_world(x, y), moment)
    return result


def soft_stuck_escape_and_giveup() -> str:
    event = SafetyWatchdog(params=_params(zero=_zero(enabled=False)))
    event.note_replan(0.1)
    event.note_replan(0.15)
    active, request, reason = _feed(event, (0.0, 0.05, 0.1, 0.15, 0.2, 0.21))
    if not active or request is None or not request.keys:
        raise AssertionError(f"软卡死应触发脱困按键: {active} {request} {reason}")
    if request.priority != 80 or "soft_stuck:escape" not in reason:
        raise AssertionError(f"脱困必须走 SAFETY: {request} {reason}")
    if not event.update(_world(), 0.25)[0]:
        raise AssertionError("脱困按住窗口内应保持")
    if event.update(_world(), 0.35)[0]:
        raise AssertionError("脱困后冷却期内不应重复")

    # 第二轮脱困：重规划必须发生在冷却结束后的新窗口内。
    event.note_replan(0.52)
    event.note_replan(0.56)
    active, request, _ = _feed(event, (0.5, 0.55, 0.6, 0.65, 0.7, 0.71))
    if not active or not request.keys:
        raise AssertionError("第二次软卡死应再次脱困")
    event.update(_world(), 0.75)
    event.update(_world(), 0.85)

    # 第三轮超过 max_escapes：安全停机 + 告警。
    event.note_replan(1.05)
    event.note_replan(1.10)
    active, request, reason = _feed(event, (1.01, 1.06, 1.11, 1.16, 1.21, 1.26))
    if not active or request.keys or "giveup" not in reason:
        raise AssertionError(f"超过最大脱困次数应安全停机: {active} {request} {reason}")
    if "soft_stuck_giveup" not in event.pop_alarms():
        raise AssertionError("停机必须产生告警")
    return "escape x2 -> giveup stop + alarm"


def soft_stuck_requires_replans_and_area() -> str:
    event = SafetyWatchdog(params=_params(zero=_zero(enabled=False)))
    active, _, _ = _feed(event, (0.0, 0.05, 0.1, 0.15, 0.2, 0.21))
    if active:
        raise AssertionError("没有重规划信号不应判软卡死")
    event.note_replan(0.1)
    event.note_replan(0.15)
    active, _, _ = _feed(event, (0.22, 0.23, 0.24, 0.25, 0.26, 0.27), x=200.0)
    if active:
        raise AssertionError("位置大幅移动不应判软卡死")
    return "needs replans + small area"


def progress_resets_soft_stuck() -> str:
    event = SafetyWatchdog(params=_params(zero=_zero(enabled=False)))
    event.note_replan(0.1)
    event.note_replan(0.15)
    _feed(event, (0.0, 0.05, 0.1, 0.15))
    event.note_progress(0.16)
    event.note_replan(0.18)
    event.note_replan(0.24)
    active, _, _ = _feed(event, (0.16, 0.2, 0.24, 0.28, 0.32, 0.36, 0.4, 0.42))
    if not active:
        raise AssertionError("有进展后重新积累小范围停留仍应能触发")
    return "progress clears counters"


def zero_kill_reminder() -> str:
    event = SafetyWatchdog(params=_params(soft=_soft(enabled=False), zero=_zero(enabled=True)))
    event.update(_world(), 0.0)
    event.update(_world(), 0.21)
    if "zero_kill_remind" not in event.pop_alarms():
        raise AssertionError("长时间无收益应提醒")
    event.note_combat(0.25)
    event.update(_world(), 0.3)
    if "zero_kill_remind" in event.pop_alarms():
        raise AssertionError("刚刚放过技能不应立即提醒")
    event.update(_world(), 0.72)
    if "zero_kill_remind" not in event.pop_alarms():
        raise AssertionError("战斗活动后超过提醒窗应再次提醒")

    bar1 = StatusBar(ts=0.0, exp_int=100, available=True)
    bar2 = StatusBar(ts=0.0, exp_int=200, available=True)
    exp_event = SafetyWatchdog(params=_params(soft=_soft(enabled=False), zero=_zero(enabled=True)))
    exp_event.update(_world(bar=bar1), 0.0)
    exp_event.update(_world(bar=bar2), 0.1)
    exp_event.update(_world(bar=bar2), 0.29)
    if "zero_kill_remind" in exp_event.pop_alarms():
        raise AssertionError("EXP 增长后提醒窗应重置")
    exp_event.update(_world(bar=bar2), 0.31)
    if "zero_kill_remind" not in exp_event.pop_alarms():
        raise AssertionError("EXP 停止增长超窗应提醒")
    return "no reward -> remind; exp growth resets; cooldown"


def heartbeat_stall_and_rearm() -> str:
    clock = _Clock()
    calls: list[str] = []
    beat = HeartbeatWatchdog(
        _heartbeat(),
        on_stall=calls.append,
        clock=clock,
    )
    if beat.check_once(0.4):
        raise AssertionError("启动宽限内不应触发")
    clock.value = 0.51
    if not beat.check_once(0.51):
        raise AssertionError("首次心跳超时前应触发一次")
    if calls != ["perception_stall"]:
        raise AssertionError(f"回调内容错误: {calls}")
    if beat.check_once(0.7):
        raise AssertionError("同一次超时只能触发一次")
    clock.value = 0.8
    beat.rearm()
    clock.value = 0.95
    if beat.check_once(0.95):
        raise AssertionError("rearm 后应重新计时")
    clock.value = 1.01
    if not beat.check_once(1.01):
        raise AssertionError("rearm 后超时应再次触发")

    paused = HeartbeatWatchdog(
        _heartbeat(),
        on_stall=calls.append,
        should_check=lambda: False,
        clock=clock,
    )
    clock.value = 10.0
    if paused.check_once(10.0):
        raise AssertionError("暂停态不应触发心跳急停")
    return "grace -> stall once -> rearm -> stall; pause gated"


def safety_integration_and_handover() -> str:
    watchdog = SafetyWatchdog(params=_params(zero=_zero(enabled=False)))
    safety = Safety(params=load_safety_params(_PROFILE), reconnect=None, watchdog=watchdog)
    # 用最简 Brain 验证 Safety 优先级与交还标记。
    brain = Brain(
        combat=_StubCombat(),
        profile={
            "brain": {
                "safety_enabled": True,
                "event_enabled": False,
                "combat_enabled": False,
                "handover_reset_nav": True,
            }
        },
        safety=safety,
    )
    safety.note_replan(0.1)
    safety.note_replan(0.15)
    owner = None
    for moment in (0.0, 0.05, 0.1, 0.15, 0.2, 0.21):
        decision = brain.update(_world(), moment)
        owner = decision.owner
    if owner != "Safety":
        raise AssertionError(f"软卡死应由 Safety 掌权: {owner}")
    if decision.request is None or not decision.request.keys:
        raise AssertionError("脱困必须带方向+跳跃键")
    decision = brain.update(_world(), 0.32)
    if decision.owner != "Patrol" or decision.handover_from != "Safety":
        raise AssertionError(f"脱困结束必须交还并重置导航: {decision}")
    return "Safety escape -> Patrol handover"


def disabled_degrades() -> str:
    event = SafetyWatchdog(params=_params(enabled=False))
    if event.update(_world(), 10.0)[0] or event.pop_alarms():
        raise AssertionError("总开关关闭时必须完全静默")
    beat = HeartbeatWatchdog(_heartbeat(enabled=False), on_stall=lambda _: None)
    if beat.check_once(10.0):
        raise AssertionError("心跳关闭时不得触发")
    return "disabled = noop"


_TESTS = (
    ("soft_stuck_escape_and_giveup", soft_stuck_escape_and_giveup),
    ("soft_stuck_requires_replans_and_area", soft_stuck_requires_replans_and_area),
    ("progress_resets_soft_stuck", progress_resets_soft_stuck),
    ("zero_kill_reminder", zero_kill_reminder),
    ("heartbeat_stall_and_rearm", heartbeat_stall_and_rearm),
    ("safety_integration_and_handover", safety_integration_and_handover),
    ("disabled_degrades", disabled_degrades),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.4 看门狗自检")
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
