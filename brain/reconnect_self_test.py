"""T5.2 ReconnectGuard 自检：两帧确认 / 登录步骤 / 安全停机 / 公告弹窗 / 交还重置。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.reconnect_self_test

全部离线：WorldState.alerts 用合成告警，不依赖游戏画面与硬件。
"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.brain import Brain
from brain.reconnect import ReconnectGuard, load_reconnect_params
from brain.safety import Safety, load_safety_params
from contracts import WorldState

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"


class _StubCombat:
    def reset(self) -> None:
        pass


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def _world(alerts: tuple[str, ...]) -> WorldState:
    return WorldState(
        wx=0.0,
        wy=0.0,
        vx=0.0,
        vy=0.0,
        eff_x=0.0,
        plat_id=1,
        rope_id=None,
        alerts=alerts,
    )


def _params(**overrides) -> dict:
    params = load_reconnect_params(_PROFILE)
    params.update(
        enabled=True,
        confirm_frames=2,
        trigger_alerts=("disconnected", "login_screen"),
        dismiss_alerts=("notice_popup",),
        dismiss_keys=("enter",),
        dismiss_hold_sec=0.06,
        dismiss_cooldown_sec=2.0,
        auto_reconnect=True,
        stop_hold_sec=0.1,
        clear_confirm_frames=3,
        finish_hold_sec=0.5,
        finish_timeout_sec=5.0,
        resume_after_fail=True,
        map_ready_required=False,
        key_ttl_sec=0.2,
        ttl_pad_sec=0.02,
    )
    if "steps" not in overrides:
        params["steps"] = [
            {"name": "press", "keys": ("enter",), "hold_sec": 0.05, "wait_sec": 0.2, "timeout_sec": 1.0},
            {"name": "wait", "keys": (), "hold_sec": 0.0, "wait_sec": 0.2, "timeout_sec": 1.0},
        ]
    params.update(overrides)
    return params


def _safety_params() -> dict:
    return load_safety_params(_PROFILE)


def _brain(safety: Safety) -> Brain:
    return Brain(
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


def two_frame_confirm_and_single_frame_reset() -> str:
    guard = ReconnectGuard(params=_params())
    alert = _world(("disconnected",))
    first = guard.update(alert, 0.0)
    if first[0] or "confirming" not in first[2]:
        raise AssertionError(f"单帧不应激活: {first}")
    # 单帧误检后必须重新计数。
    if guard.update(_world(()), 0.02)[0]:
        raise AssertionError("告警消失后不应保持激活")
    if guard.update(alert, 0.04)[0]:
        raise AssertionError("重新出现一帧不应立即激活")
    active, request, reason = guard.update(alert, 0.06)
    if not active or request is None or request.keys:
        raise AssertionError(f"两帧确认后应先全松: {active} {request} {reason}")
    if "stop_hold" not in reason:
        raise AssertionError(f"确认后应进入 stop_hold: {reason}")
    return "confirm=2 frames, single-frame reset"


def auto_steps_then_recover() -> str:
    guard = ReconnectGuard(params=_params())
    alert = _world(("disconnected",))
    guard.update(alert, 0.0)
    guard.update(alert, 0.01)
    active, request, reason = guard.update(alert, 0.12)
    if not active or request.keys != ("enter",):
        raise AssertionError(f"登录步骤未下发按键: {request} {reason}")
    if "press" not in reason:
        raise AssertionError(f"步骤状态错误: {reason}")
    active, request, _ = guard.update(alert, 0.18)
    if not active or request.keys:
        raise AssertionError("按住结束后必须全松等下一步")
    guard.update(alert, 0.38)
    _, _, reason = guard.update(alert, 0.59)
    if "finishing" not in reason:
        raise AssertionError(f"所有步骤执行完应进入 finishing: {reason}")
    for moment in (0.60, 0.62, 0.64):
        active, request, reason = guard.update(_world(()), moment)
        if not active or request.keys:
            raise AssertionError(f"等地图就绪期间必须全松停手: {active} {request} {reason}")
    active, request, reason = guard.update(_world(()), 1.10)
    if active or request is not None or "recovered" not in reason:
        raise AssertionError(f"告警稳定消失后应交还: {active} {request} {reason}")
    return "steps executed, recovered after clear"


def safe_stop_when_auto_disabled() -> str:
    guard = ReconnectGuard(params=_params(auto_reconnect=False))
    alert = _world(("login_screen",))
    guard.update(alert, 0.0)
    guard.update(alert, 0.01)
    active, request, reason = guard.update(alert, 0.12)
    if not active or request.keys or "hold" not in reason:
        raise AssertionError(f"关闭自动重连应安全停机: {active} {request} {reason}")
    guard.update(_world(()), 0.2)
    guard.update(_world(()), 0.62)
    guard.update(_world(()), 0.64)
    active, _, reason = guard.update(_world(()), 0.66)
    if active:
        raise AssertionError(f"告警消失并稳定后应恢复: {reason}")
    return "auto_reconnect=false -> hold until clear"


def step_timeout_fails_safe() -> str:
    steps = [
        {
            "name": "slow",
            "keys": ("enter",),
            "hold_sec": 0.05,
            "wait_sec": 0.5,
            "timeout_sec": 0.55,
        }
    ]
    guard = ReconnectGuard(params=_params(steps=steps))
    alert = _world(("disconnected",))
    guard.update(alert, 0.0)
    guard.update(alert, 0.01)
    guard.update(alert, 0.12)
    active, request, reason = guard.update(alert, 0.70)
    if not active or request.keys or "failed" not in reason:
        raise AssertionError(f"步骤超时应安全停机: {active} {request} {reason}")
    if "step_timeout" not in reason:
        raise AssertionError(f"失败原因错误: {reason}")
    # 告警仍在：必须持续停手，绝不按任何键。
    active, request, _ = guard.update(alert, 0.9)
    if not active or request.keys:
        raise AssertionError("失败后告警未消失不得恢复")
    for moment in (1.2, 1.22, 1.24):
        active, request, _ = guard.update(_world(()), moment)
        if not active:
            raise AssertionError("清除确认未满不得恢复")
    active, _, reason = guard.update(_world(()), 1.45)
    if active:
        raise AssertionError(f"告警消失稳定后应恢复: {reason}")
    return "timeout -> failed -> resume after clear"


def dismiss_notice_popup() -> str:
    guard = ReconnectGuard(params=_params())
    notice = _world(("notice_popup",))
    guard.update(notice, 0.0)
    active, request, reason = guard.update(notice, 0.01)
    if not active or request.keys != ("enter",) or "dismiss:press" not in reason:
        raise AssertionError(f"公告弹窗应按配置键: {active} {request} {reason}")
    active, request, _ = guard.update(notice, 0.03)
    if not active or request.keys != ("enter",):
        raise AssertionError("按住窗口内应保持按键")
    active, request, reason = guard.update(notice, 0.1)
    if not active or request.keys or "dismiss:wait" not in reason:
        raise AssertionError(f"按住结束后应等待冷却: {active} {request} {reason}")
    for moment in (0.12, 0.14):
        active, _, _ = guard.update(_world(()), moment)
        if not active:
            raise AssertionError("清除确认未满不得恢复")
    active, _, reason = guard.update(_world(()), 0.16)
    if active or "dismiss:cleared" not in reason:
        raise AssertionError(f"公告消失后应恢复: {active} {reason}")
    return "notice popup dismissed, then recovered"


def map_ready_gate() -> str:
    ready = {"value": False}
    guard = ReconnectGuard(
        params=_params(map_ready_required=True),
        map_ready_provider=lambda: ready["value"],
    )
    alert = _world(("disconnected",))
    guard.update(alert, 0.0)
    guard.update(alert, 0.01)
    guard.update(alert, 0.12)
    guard.update(alert, 0.18)
    guard.update(alert, 0.38)
    guard.update(alert, 0.59)
    for moment in (0.60, 0.62, 0.64):
        active, _, _ = guard.update(_world(()), moment)
        if not active:
            raise AssertionError("地图未就绪且清除确认未满时不得交还")
    active, _, reason = guard.update(_world(()), 1.10)
    if not active or "finishing" not in reason:
        raise AssertionError(f"地图未就绪时不得交还: {active} {reason}")
    ready["value"] = True
    active, _, reason = guard.update(_world(()), 1.12)
    if active:
        raise AssertionError(f"地图就绪后应恢复: {reason}")
    return "map_ready_required gates recovery"


def brain_handover_after_recover() -> str:
    guard = ReconnectGuard(params=_params())
    safety = Safety(params=_safety_params(), reconnect=guard)
    brain = _brain(safety)
    alert = _world(("disconnected",))
    if brain.update(alert, 0.0).owner != "Patrol":
        raise AssertionError("单帧确认前不应夺权")
    decision = brain.update(alert, 0.01)
    if decision.owner != "Safety":
        raise AssertionError(f"确认后应由 Safety 掌权: {decision.owner}")
    for moment in (0.12, 0.18, 0.38, 0.59):
        decision = brain.update(alert, moment)
        if decision.owner != "Safety":
            raise AssertionError("重连步骤期间必须保持 Safety 掌权")
    for moment in (0.60, 0.62, 0.64):
        if brain.update(_world(()), moment).owner != "Safety":
            raise AssertionError("等地图就绪期间必须保持 Safety 掌权")
    decision = brain.update(_world(()), 1.10)
    if decision.owner != "Patrol" or decision.handover_from != "Safety":
        raise AssertionError(f"恢复后必须交还 Patrol 并触发导航重置: {decision}")
    if safety.state().get("reconnect", {}).get("state") != "idle":
        raise AssertionError("恢复后重连状态应回到 idle")
    return "Safety -> Patrol handover with reset flag"


def alert_watcher_feeds_reconnect() -> str:
    """端到端离线链路：模板告警跨帧保持 → ReconnectGuard 连续帧确认 → 恢复。"""
    import tempfile

    import cv2
    import numpy as np

    from contracts import ObservationPacket
    from perception.alerts import AlertWatcher, load_alert_params

    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
    template = frame[30:50, 40:100].copy()
    clean = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "disconnected.png"
        cv2.imwrite(str(path), template)
        alert_params = load_alert_params(_PROFILE)
        alert_params.update(
            enabled=True,
            scan_hz=10.0,
            threshold=0.9,
            release_scans=2,
            templates={"disconnected": str(path)},
        )
        clock = _Clock()
        watcher = AlertWatcher(params=alert_params, clock=clock)
        guard = ReconnectGuard(
            params=_params(
                clear_confirm_frames=3,
                finish_hold_sec=0.3,
                finish_timeout_sec=5.0,
                steps=[
                    {
                        "name": "press",
                        "keys": ("enter",),
                        "hold_sec": 0.05,
                        "wait_sec": 0.1,
                        "timeout_sec": 1.0,
                    }
                ],
            )
        )
        active_seen = False
        moment = 0.0
        step = 1.0 / 60.0
        while moment <= 0.5:
            clock.value = moment
            packet = ObservationPacket(ts=moment, raw_wx=None, raw_wy=None)
            watcher.observe(packet, frame)
            world = _world(tuple(packet.alerts))
            active, _, _ = guard.update(world, moment)
            active_seen = active_seen or active
            moment += step
        if not active_seen:
            raise AssertionError("告警跨帧保持失败：重连从未激活")
        recovered = False
        while moment <= 2.5:
            clock.value = moment
            packet = ObservationPacket(ts=moment, raw_wx=None, raw_wy=None)
            watcher.observe(packet, clean)
            world = _world(tuple(packet.alerts))
            active, _, reason = guard.update(world, moment)
            if not active and "recovered" in reason:
                recovered = True
                break
            moment += step
        if not recovered:
            raise AssertionError("弹窗消失后未恢复")
        return f"alert-watcher -> reconnect recovered at t={moment:.2f}s"


_TESTS = (
    ("two_frame_confirm_and_single_frame_reset", two_frame_confirm_and_single_frame_reset),
    ("auto_steps_then_recover", auto_steps_then_recover),
    ("safe_stop_when_auto_disabled", safe_stop_when_auto_disabled),
    ("step_timeout_fails_safe", step_timeout_fails_safe),
    ("dismiss_notice_popup", dismiss_notice_popup),
    ("map_ready_gate", map_ready_gate),
    ("brain_handover_after_recover", brain_handover_after_recover),
    ("alert_watcher_feeds_reconnect", alert_watcher_feeds_reconnect),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.2 ReconnectGuard 自检")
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
