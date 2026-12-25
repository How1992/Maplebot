"""T1.5 按键自检：验证急停不粘键（CH9329 实机或 dry-run 状态机）。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m input.self_test --port COM3
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m input.self_test --dry-run
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import EMERGENCY, NAV, KeyRequest
from input.arbiter import CommandArbiter
from input.input_service import InputService
from input.transport_hid import TransportCh9329

_TICK = 1.0 / 60.0
_RELEASE_GRACE = 0.10


def _tick_for(arbiter: CommandArbiter, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        arbiter.tick()
        time.sleep(_TICK)


def _hold(arbiter: CommandArbiter, service: InputService, keys: tuple[str, ...], seconds: float):
    arbiter.resume()
    arbiter.submit(KeyRequest(keys, NAV, seconds + 0.2))
    started = time.monotonic()
    _tick_for(arbiter, seconds)
    held = service.pressed_keys
    arbiter.submit(KeyRequest((), NAV, 0.0))
    arbiter.tick()
    return held, time.monotonic() - started


def left_02(arbiter: CommandArbiter, service: InputService) -> str:
    held, elapsed = _hold(arbiter, service, ("left",), 0.2)
    if held != frozenset({"left"}):
        raise AssertionError(f"按住期间键位异常: {sorted(held)}")
    if service.pressed_keys:
        raise AssertionError(f"松开后仍有残留: {sorted(service.pressed_keys)}")
    return f"hold={elapsed:.3f}s, release=clean"


def jump(arbiter: CommandArbiter, service: InputService) -> str:
    held, elapsed = _hold(arbiter, service, ("alt",), 0.08)
    if held != frozenset({"alt"}):
        raise AssertionError(f"跳跃期间键位异常: {sorted(held)}")
    if service.pressed_keys:
        raise AssertionError(f"跳跃后仍有残留: {sorted(service.pressed_keys)}")
    return f"hold={elapsed:.3f}s, release=clean"


def key_f(arbiter: CommandArbiter, service: InputService) -> str:
    held, elapsed = _hold(arbiter, service, ("f",), 0.08)
    if held != frozenset({"f"}):
        raise AssertionError(f"按 F 期间键位异常: {sorted(held)}")
    if service.pressed_keys:
        raise AssertionError(f"按 F 后仍有残留: {sorted(service.pressed_keys)}")
    return f"hold={elapsed:.3f}s, release=clean"


def f12_release(arbiter: CommandArbiter, service: InputService) -> str:
    arbiter.resume()
    arbiter.submit(KeyRequest(("left",), NAV, 5.0))
    arbiter.tick()
    if service.pressed_keys != frozenset({"left"}):
        raise AssertionError("急停前未能按住左移")
    started = time.monotonic()
    arbiter.submit(KeyRequest((), EMERGENCY, 0.0))
    latency = time.monotonic() - started
    if service.pressed_keys:
        raise AssertionError(f"急停后仍有残留: {sorted(service.pressed_keys)}")
    if not arbiter.paused:
        raise AssertionError("急停后未进入暂停态")
    return f"release={latency * 1000:.1f}ms, paused=yes"


def concurrent_stop(arbiter: CommandArbiter, service: InputService) -> str:
    arbiter.resume()
    samples: list[tuple[float, frozenset[str]]] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            arbiter.submit(KeyRequest(("left",), NAV, 3.5))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                arbiter.tick()
                samples.append((time.monotonic(), service.pressed_keys))
                time.sleep(_TICK)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=worker, name="left-hold")
    thread.start()
    time.sleep(1.0)
    if service.pressed_keys != frozenset({"left"}):
        raise AssertionError(f"第 1 秒时未按住左移: {sorted(service.pressed_keys)}")
    started = time.monotonic()
    arbiter.submit(KeyRequest((), EMERGENCY, 0.0))
    latency = time.monotonic() - started
    if service.pressed_keys:
        raise AssertionError(f"急停瞬间仍有残留: {sorted(service.pressed_keys)}")
    thread.join(timeout=5.0)
    if thread.is_alive():
        raise AssertionError("左移线程未退出")
    if errors:
        raise AssertionError(f"左移线程异常: {errors[0]}")
    if latency > _RELEASE_GRACE:
        raise AssertionError(f"急停响应过慢: {latency * 1000:.1f}ms > {_RELEASE_GRACE * 1000:.0f}ms")
    after = [keys for moment, keys in samples if moment > started + 0.02]
    if any(after):
        raise AssertionError(f"急停后又被重新按下: {sorted(set().union(*after))}")
    return f"hold=3.0s, stop_at=1.0s, release={latency * 1000:.1f}ms, tail={len(after)} frames clean"


_TESTS = (
    ("left_02", left_02),
    ("jump", jump),
    ("key_f", key_f),
    ("f12_release", f12_release),
    ("concurrent_stop", concurrent_stop),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T1.5 按键自检")
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--dry-run", action="store_true", help="不打开串口，只验证状态机")
    parser.add_argument("--yes", action="store_true", help="跳过真实按键确认")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)

    if not args.dry_run and not args.yes:
        input("将向游戏机发送真实按键，确认游戏窗口已就绪后回车继续（Ctrl+C 取消）...")

    transport = TransportCh9329(args.port, baudrate=args.baudrate, dry_run=args.dry_run)
    service = InputService(transport)
    arbiter = CommandArbiter(service)
    failures = 0
    try:
        for name, test in _TESTS:
            if args.only and name != args.only:
                continue
            try:
                detail = test(arbiter, service)
                print(f"[PASS] {name}: {detail}")
            except Exception as exc:
                failures += 1
                print(f"[FAIL] {name}: {exc}")
    finally:
        arbiter.emergency_stop()
        service.close()
    final = service.pressed_keys
    print(f"final pressed: {sorted(final)}")
    if final:
        failures += 1
        print("[FAIL] 退出时仍有按键残留")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
