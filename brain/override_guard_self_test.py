"""T5.1 OverrideGuard 自检：环回 TCP 协议 / TTL 夹紧 / 抢占 / 看门狗 / 移动合并。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m brain.override_guard_self_test

全部走 127.0.0.1 临时端口，不依赖游戏与硬件。
"""

from __future__ import annotations

import json
import socket
import sys
import time

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.override_guard import OverrideGuard, load_override_params
from contracts import NAV, KeyRequest
from input.arbiter import CommandArbiter
from input.input_service import InputService
from input.transport import Transport

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _Gateway:
    """模拟 CommandArbiter 的租约接口（同名方法）。"""

    def __init__(self, clock: _Clock) -> None:
        self._clock = clock
        self.active = False
        self.paused = False
        self.deadline = 0.0
        self.acquisitions: list[float] = []
        self.renews: list[float] = []
        self.releases = 0
        self.moves: list[tuple[int, int]] = []
        self.abs_moves: list[tuple[int, int]] = []
        self.buttons: list[tuple[str, str]] = []
        self.wheels: list[int] = []
        self.clicks: list[tuple[str, int]] = []
        self.release_all_count = 0
    def acquire_override(self, ttl: float) -> None:
        self.acquisitions.append(ttl)
        self.active = True
        self.deadline = self._clock() + ttl

    def renew_override(self, ttl: float) -> bool:
        if not self.active:
            return False
        self.renews.append(ttl)
        self.deadline = self._clock() + ttl
        return True

    def release_override(self) -> None:
        self.releases += 1
        self.active = False

    def override_mouse_move(self, dx: int, dy: int) -> bool:
        if not self.active:
            return False
        self.moves.append((dx, dy))
        return True

    def override_mouse_move_abs(self, x: int, y: int) -> bool:
        if not self.active:
            return False
        self.abs_moves.append((x, y))
        return True

    def override_mouse_down(self, button: str) -> bool:
        if not self.active:
            return False
        self.buttons.append(("down", button))
        return True

    def override_mouse_up(self, button: str) -> bool:
        if not self.active:
            return False
        self.buttons.append(("up", button))
        return True

    def override_wheel(self, steps: int) -> bool:
        if not self.active:
            return False
        self.wheels.append(steps)
        return True

    def override_click(self, button: str, count: int) -> bool:
        if not self.active:
            return False
        self.clicks.append((button, count))
        return True

    def override_release_all(self) -> bool:
        if not self.active:
            return False
        self.release_all_count += 1
        return True

    @property
    def lease_active(self) -> bool:
        return self.active and self._clock() < self.deadline


def _params(**overrides) -> dict:
    params = load_override_params(_PROFILE)
    params.update(
        enabled=True,
        host="127.0.0.1",
        port=0,
        default_ttl_ms=2000,
        min_ttl_ms=500,
        max_ttl_ms=30000,
        watchdog_ms=10,
        move_interval_ms=10,
        max_move_px=4096,
        max_line_bytes=8192,
        frame_size=(1366, 768),
        screen_size=(1920, 1080),
        frame_origin=(277, 167),
    )
    params.update(overrides)
    return params


def _connect(port: int) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
    sock.settimeout(1.0)
    return sock


def _send(sock: socket.socket, payload: dict) -> None:
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))


def _recv(sock: socket.socket) -> dict:
    buffer = b""
    while b"\n" not in buffer:
        chunk = sock.recv(4096)
        if not chunk:
            raise AssertionError("服务端提前关闭连接")
        buffer += chunk
    line = buffer.split(b"\n", 1)[0]
    return json.loads(line.decode("utf-8"))


def _call(sock: socket.socket, payload: dict) -> dict:
    _send(sock, payload)
    return _recv(sock)


def _guard(clock: _Clock | None = None):
    clock = clock if clock is not None else _Clock()
    gateway = _Gateway(clock)
    return OverrideGuard(gateway, params=_params(), clock=clock), gateway, clock


def protocol_and_move_coalescing() -> str:
    clock = _Clock()
    gw = _Gateway(clock)
    guard = OverrideGuard(gw, params=_params(), clock=clock)
    port = guard.start()
    a = b = None
    try:
        a = _connect(port)
        b = _connect(port)
        started = _call(a, {"op": "start", "ttl_ms": 100})
        if not started.get("ok") or started.get("lease_ms") != 500:
            raise AssertionError(f"TTL 下限夹紧错误: {started}")
        if gw.acquisitions != [0.5]:
            raise AssertionError(f"未向仲裁器申请租约: {gw.acquisitions}")

        rejected = _call(b, {"op": "move_px", "dx": 5, "dy": 0})
        if rejected.get("error") != "not_owner":
            raise AssertionError(f"非 owner 控制未被拒绝: {rejected}")

        _send(a, {"op": "move_px", "dx": 5, "dy": -2, "noreply": True})
        a.settimeout(0.15)
        try:
            a.recv(64)
            raise AssertionError("noreply 命令不应返回响应")
        except socket.timeout:
            pass
        a.settimeout(1.0)
        time.sleep(0.05)
        if gw.moves != [(5, -2)]:
            raise AssertionError(f"移动未合并冲刷: {gw.moves}")

        heartbeat = _call(a, {"op": "heartbeat", "ttl_ms": 1000})
        if not heartbeat.get("ok") or not gw.renews:
            raise AssertionError(f"心跳续期失败: {heartbeat}")

        click = _call(a, {"op": "click", "button": "right", "count": 2})
        if not click.get("ok") or gw.clicks != [("right", 2)]:
            raise AssertionError(f"点击透传失败: {click} {gw.clicks}")

        release_all = _call(a, {"op": "release_all"})
        if not release_all.get("ok") or gw.release_all_count != 1:
            raise AssertionError(f"release_all 未透传: {release_all}")

        down = _call(a, {"op": "mouse_down", "button": "left"})
        up = _call(a, {"op": "mouse_up", "button": "left"})
        wheel = _call(a, {"op": "wheel", "delta": -2})
        abs_move = _call(a, {"op": "move_abs", "x": 2048, "y": 1024})
        frame_abs = _call(a, {"op": "move_frame_abs", "x": 357, "y": 229})
        if not (
            down.get("ok")
            and up.get("ok")
            and wheel.get("ok")
            and abs_move.get("ok")
            and frame_abs.get("ok")
        ):
            raise AssertionError(
                f"鼠标全功能透传失败: {down} {up} {wheel} {abs_move} {frame_abs}"
            )
        if gw.buttons != [("down", "left"), ("up", "left")]:
            raise AssertionError(f"按下/抬起未透传: {gw.buttons}")
        if gw.wheels != [-2] or gw.abs_moves != [(2048, 1024), (1353, 1503)]:
            raise AssertionError(
                f"滚轮/绝对定位/帧坐标映射未透传: {gw.wheels} {gw.abs_moves}"
            )

        ended = _call(a, {"op": "end"})
        if not ended.get("ok") or gw.releases != 1 or guard.active:
            raise AssertionError(f"end 未释放租约: {ended} releases={gw.releases}")
        return f"port={port}, clamp=500ms, moves={len(gw.moves)}"
    finally:
        for sock in (a, b):
            if sock is not None:
                sock.close()
        guard.stop()


def ttl_expiry_watchdog() -> str:
    clock = _Clock()
    gw = _Gateway(clock)
    guard = OverrideGuard(gw, params=_params(), clock=clock)
    port = guard.start()
    sock = None
    try:
        sock = _connect(port)
        _call(sock, {"op": "start", "ttl_ms": 1000})
        clock.value = 1.2
        time.sleep(0.06)
        if guard.active or gw.releases < 1:
            raise AssertionError(f"TTL 过期未触发看门狗全松: active={guard.active} releases={gw.releases}")
        state = guard.state()
        if state["last_release"] != "ttl_expired":
            raise AssertionError(f"释放原因错误: {state}")
        return "ttl_expired -> release"
    finally:
        if sock is not None:
            sock.close()
        guard.stop()


def preemption_and_disconnect() -> str:
    clock = _Clock()
    gw = _Gateway(clock)
    guard = OverrideGuard(gw, params=_params(), clock=clock)
    port = guard.start()
    a = b = None
    try:
        a = _connect(port)
        b = _connect(port)
        _call(a, {"op": "start", "ttl_ms": 2000})
        _call(b, {"op": "start", "ttl_ms": 2000})
        if gw.acquisitions != [2.0, 2.0]:
            raise AssertionError(f"start 抢占应重新申请租约: {gw.acquisitions}")
        stolen = _call(a, {"op": "move_px", "dx": 1, "dy": 1})
        if stolen.get("error") != "not_owner":
            raise AssertionError(f"旧 owner 应被拒绝: {stolen}")
        b.close()
        b = None
        time.sleep(0.1)
        if guard.active or gw.releases < 1:
            raise AssertionError("owner 断开未释放租约")
        return "preempt + disconnect -> release"
    finally:
        for sock in (a, b):
            if sock is not None:
                sock.close()
        guard.stop()


def bad_messages_rejected() -> str:
    clock = _Clock()
    gw = _Gateway(clock)
    guard = OverrideGuard(gw, params=_params(), clock=clock)
    port = guard.start()
    sock = None
    try:
        sock = _connect(port)
        sock.sendall(b"not-json\n")
        bad = _recv(sock)
        if bad.get("error") != "bad_json":
            raise AssertionError(f"非法 JSON 未拒绝: {bad}")
        unknown = _call(sock, {"op": "teleport"})
        if unknown.get("error") != "unknown_op":
            raise AssertionError(f"未知命令未拒绝: {unknown}")
        clamped = _call(sock, {"op": "start", "ttl_ms": 999999})
        if clamped.get("lease_ms") != 30000:
            raise AssertionError(f"TTL 上限夹紧错误: {clamped}")
        gw.paused = True
        paused = _call(sock, {"op": "start", "ttl_ms": 2000})
        if paused.get("error") != "paused":
            raise AssertionError(f"急停暂停态应拒绝接管: {paused}")
        return "bad_json / unknown_op / clamp=30000ms / paused_rejected"
    finally:
        if sock is not None:
            sock.close()
        guard.stop()


class _RecordingTransport(Transport):
    def __init__(self) -> None:
        self.pressed = frozenset()
        self.moves: list[tuple[int, int]] = []
        self.abs_moves: list[tuple[int, int]] = []
        self.buttons: list[tuple[str, str]] = []
        self.wheels: list[int] = []
        self.clicks: list[tuple[str, int]] = []

    def keyboard(self, keys) -> None:
        self.pressed = frozenset(keys)

    def mouse_move(self, dx: int, dy: int) -> None:
        self.moves.append((dx, dy))

    def mouse_move_abs(self, x: int, y: int) -> None:
        self.abs_moves.append((x, y))

    def mouse_down(self, button: str = "left") -> None:
        self.buttons.append(("down", button))

    def mouse_up(self, button: str = "left") -> None:
        self.buttons.append(("up", button))

    def wheel(self, steps: int) -> None:
        self.wheels.append(steps)

    def click(self, button: str = "left", count: int = 1) -> None:
        self.clicks.append((button, count))

    def key_up_all(self) -> None:
        self.pressed = frozenset()

    def close(self) -> None:
        self.key_up_all()


def real_arbiter_end_to_end() -> str:
    """真实仲裁器 + 真实守卫：租约冻结 NAV、鼠标走唯一出口、end 后恢复。"""
    transport = _RecordingTransport()
    arbiter = CommandArbiter(InputService(transport, press_delay=(0.0, 0.0)))
    guard = OverrideGuard(arbiter, params=_params(), clock=time.monotonic)
    port = guard.start()
    sock = None
    try:
        sock = _connect(port)
        _call(sock, {"op": "start", "ttl_ms": 2000})
        if not arbiter.lease_active:
            raise AssertionError("守卫 start 未拿到仲裁器租约")
        arbiter.submit(KeyRequest(("left",), NAV, 5.0))
        arbiter.tick()
        if transport.pressed:
            raise AssertionError(f"租约期间 NAV 不应生效: {transport.pressed}")
        _call(sock, {"op": "move_px", "dx": 7, "dy": -4})
        time.sleep(0.05)
        if transport.moves != [(7, -4)]:
            raise AssertionError(f"鼠标未经仲裁器下发: {transport.moves}")
        _call(sock, {"op": "click", "button": "left", "count": 1})
        if transport.clicks != [("left", 1)]:
            raise AssertionError(f"点击未经仲裁器下发: {transport.clicks}")
        _call(sock, {"op": "mouse_down", "button": "left"})
        _call(sock, {"op": "move_px", "dx": 3, "dy": 0})
        _call(sock, {"op": "mouse_up", "button": "left"})
        _call(sock, {"op": "wheel", "delta": 2})
        _call(sock, {"op": "move_abs", "x": 2048, "y": 1024})
        time.sleep(0.05)
        if transport.buttons != [("down", "left"), ("up", "left")]:
            raise AssertionError(f"拖动按下/抬起未下发: {transport.buttons}")
        if transport.wheels != [2]:
            raise AssertionError(f"滚轮未下发: {transport.wheels}")
        if transport.abs_moves != [(2048, 1024)]:
            raise AssertionError(f"绝对定位未下发: {transport.abs_moves}")
        _call(sock, {"op": "end"})
        if arbiter.lease_active:
            raise AssertionError("end 后租约未释放")
        arbiter.submit(KeyRequest(("left",), NAV, 1.0))
        arbiter.tick()
        if transport.pressed != frozenset({"left"}):
            raise AssertionError("end 后控制权未恢复")
        return "lease freezes NAV, move/abs/button/wheel/click via arbiter, resume ok"
    finally:
        if sock is not None:
            sock.close()
        guard.stop()


def dynamic_geometry_provider() -> str:
    """窗口自动定位后 move_frame_abs 必须实时跟随动态 origin，失效时回退静态值。"""
    clock = _Clock()
    gw = _Gateway(clock)
    state = {
        "info": {
            "frame_size": (1366, 768),
            "screen_size": (1920, 1080),
            "frame_origin": (281, 128),
        }
    }

    def provider():
        info = state["info"]
        if isinstance(info, Exception):
            raise info
        return info

    guard = OverrideGuard(gw, params=_params(), clock=clock, geometry_provider=provider)
    port = guard.start()
    sock = None
    try:
        sock = _connect(port)
        _call(sock, {"op": "start", "ttl_ms": 2000})

        moved = _call(sock, {"op": "move_frame_abs", "x": 357, "y": 229})
        expected = (
            round((281 + 357) / (1920 - 1) * 4095),
            round((128 + 229) / (1080 - 1) * 4095),
        )
        if not moved.get("ok") or gw.abs_moves != [expected]:
            raise AssertionError(f"动态 origin 映射错误: {moved} {gw.abs_moves} 期望 {expected}")

        state["info"] = {
            "frame_size": (1366, 768),
            "screen_size": (1920, 1080),
            "frame_origin": (100, 50),
        }
        _call(sock, {"op": "move_frame_abs", "x": 357, "y": 229})
        expected = (
            round((100 + 357) / (1920 - 1) * 4095),
            round((50 + 229) / (1080 - 1) * 4095),
        )
        if gw.abs_moves[-1] != expected:
            raise AssertionError(f"窗口移动后未跟随新 origin: {gw.abs_moves} 期望 {expected}")

        # provider 返回 None / 抛异常都必须回退到静态帧几何，不能丢控制。
        state["info"] = None
        _call(sock, {"op": "move_frame_abs", "x": 357, "y": 229})
        if gw.abs_moves[-1] != (1353, 1503):
            raise AssertionError(f"provider=None 未回退静态映射: {gw.abs_moves[-1]}")
        state["info"] = RuntimeError("geometry unavailable")
        _call(sock, {"op": "move_frame_abs", "x": 357, "y": 229})
        if gw.abs_moves[-1] != (1353, 1503):
            raise AssertionError(f"provider 异常未回退静态映射: {gw.abs_moves[-1]}")

        _call(sock, {"op": "end"})
        return "动态 origin 实时映射；provider 失效回退静态几何"
    finally:
        if sock is not None:
            sock.close()
        guard.stop()


_TESTS = (
    ("protocol_and_move_coalescing", protocol_and_move_coalescing),
    ("ttl_expiry_watchdog", ttl_expiry_watchdog),
    ("preemption_and_disconnect", preemption_and_disconnect),
    ("bad_messages_rejected", bad_messages_rejected),
    ("real_arbiter_end_to_end", real_arbiter_end_to_end),
    ("dynamic_geometry_provider", dynamic_geometry_provider),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.1 OverrideGuard 自检")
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
