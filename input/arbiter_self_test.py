"""T5.1 仲裁器接管通道自检：OVERRIDE 租约冻结 / 鼠标点击唯一出口 / 续期与过期。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m input.arbiter_self_test
"""

from __future__ import annotations

import sys
import time

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import COMBAT, NAV, OVERRIDE, SAFETY, KeyRequest
from input.arbiter import CommandArbiter
from input.input_service import InputService
from input.transport import Transport


class _RecordingTransport(Transport):
    def __init__(self) -> None:
        self.pressed = frozenset()
        self.history: list[frozenset[str]] = []
        self.moves: list[tuple[int, int]] = []
        self.abs_moves: list[tuple[int, int]] = []
        self.buttons: list[tuple[str, str]] = []
        self.wheels: list[int] = []
        self.clicks: list[tuple[str, int]] = []
        self.release_all_count = 0

    def keyboard(self, keys) -> None:
        self.pressed = frozenset(keys)
        self.history.append(self.pressed)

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
        self.release_all_count += 1

    def close(self) -> None:
        self.key_up_all()


def _arbiter() -> tuple[CommandArbiter, _RecordingTransport]:
    transport = _RecordingTransport()
    return CommandArbiter(InputService(transport, press_delay=(0.0, 0.0))), transport


def priority_composition() -> str:
    arbiter, transport = _arbiter()
    arbiter.submit(KeyRequest(("left",), NAV, 1.0))
    arbiter.tick()
    if transport.pressed != frozenset({"left"}):
        raise AssertionError(f"NAV 未下发: {transport.pressed}")
    arbiter.submit(KeyRequest(("ctrl",), COMBAT, 1.0))
    arbiter.tick()
    if transport.pressed != frozenset({"ctrl"}):
        raise AssertionError(f"COMBAT 未压过 NAV: {transport.pressed}")
    arbiter.submit(KeyRequest(("right",), NAV, 1.0))
    arbiter.tick()
    if transport.pressed != frozenset({"ctrl"}):
        raise AssertionError(f"低优先级不应压过高优先级: {transport.pressed}")
    return "NAV < COMBAT"


def clear_priority_releases_stale_layer() -> str:
    """层交还控制权时清掉旧优先级残留：COMBAT 的 TTL 不应继续压住 NAV。"""
    arbiter, transport = _arbiter()
    arbiter.submit(KeyRequest(("right",), NAV, 1.0), now=0.0)
    arbiter.submit(KeyRequest((), COMBAT, 0.2), now=0.0)
    arbiter.tick(now=0.0)
    if transport.pressed:
        raise AssertionError(f"COMBAT 空键应压住 NAV，实际 {transport.pressed}")
    arbiter.clear_priority(COMBAT)
    arbiter.tick(now=0.01)
    if transport.pressed != frozenset({"right"}):
        raise AssertionError(f"清掉 COMBAT 后 NAV 应立即生效，实际 {transport.pressed}")
    arbiter.clear_priority(COMBAT)  # 重复清理不报错
    return "清掉 COMBAT 残留后 NAV 立即生效，不必等满 TTL"


def override_freezes_all_lower_layers() -> str:
    arbiter, transport = _arbiter()
    arbiter.submit(KeyRequest(("left",), NAV, 5.0))
    arbiter.tick()
    arbiter.acquire_override(0.5)
    if transport.pressed:
        raise AssertionError("申请租约必须全松键")
    arbiter.submit(KeyRequest(("right",), NAV, 5.0))
    arbiter.submit(KeyRequest(("x",), SAFETY, 5.0))
    arbiter.tick()
    if transport.pressed:
        raise AssertionError(f"租约期间 NAV/SAFETY 不应生效: {transport.pressed}")
    arbiter.submit(KeyRequest(("f",), OVERRIDE, 0.5))
    arbiter.tick()
    if transport.pressed != frozenset({"f"}):
        raise AssertionError(f"OVERRIDE 应透传: {transport.pressed}")
    arbiter.override_release_all()
    if transport.pressed:
        raise AssertionError("release_all 应清空键位但保留租约")
    if not arbiter.lease_active:
        raise AssertionError("release_all 不应释放租约")
    arbiter.release_override()
    if arbiter.lease_active or transport.pressed:
        raise AssertionError("release_override 应结束租约并全松")
    return "lease freezes NAV/SAFETY, OVERRIDE passes"


def mouse_and_click_need_lease() -> str:
    arbiter, transport = _arbiter()
    if (
        arbiter.override_mouse_move(3, 4)
        or arbiter.override_mouse_move_abs(2048, 1024)
        or arbiter.override_mouse_down("left")
        or arbiter.override_mouse_up("left")
        or arbiter.override_wheel(1)
        or arbiter.override_click("left", 1)
    ):
        raise AssertionError("无租约时鼠标全通道必须拒绝")
    if transport.moves or transport.clicks or transport.abs_moves or transport.buttons or transport.wheels:
        raise AssertionError("无租约时不应触达硬件")
    arbiter.acquire_override(0.5)
    if not arbiter.override_mouse_move(5, -3):
        raise AssertionError("租约内鼠标移动被拒绝")
    if not arbiter.override_mouse_move_abs(2048, 1024):
        raise AssertionError("租约内绝对定位被拒绝")
    if not arbiter.override_mouse_down("left") or not arbiter.override_mouse_up("left"):
        raise AssertionError("租约内按下/抬起被拒绝")
    if not arbiter.override_wheel(-2):
        raise AssertionError("租约内滚轮被拒绝")
    if not arbiter.override_click("right", 2):
        raise AssertionError("租约内点击被拒绝")
    if (
        transport.moves != [(5, -3)]
        or transport.abs_moves != [(2048, 1024)]
        or transport.buttons != [("down", "left"), ("up", "left")]
        or transport.wheels != [-2]
        or transport.clicks != [("right", 2)]
    ):
        raise AssertionError(
            f"鼠标通道透传错误: {transport.moves} {transport.abs_moves} "
            f"{transport.buttons} {transport.wheels} {transport.clicks}"
        )
    if not arbiter.renew_override(0.5):
        raise AssertionError("租约内续期失败")
    return "move/abs/down/up/wheel/click gated by lease"


def lease_expiry_and_renew() -> str:
    arbiter, transport = _arbiter()
    arbiter.acquire_override(0.05)
    time.sleep(0.1)
    if arbiter.lease_active:
        raise AssertionError("租约应已过期")
    if arbiter.renew_override(0.5):
        raise AssertionError("过期后不得续期")
    if arbiter.override_mouse_move(1, 1):
        raise AssertionError("过期后鼠标通道必须关闭")
    arbiter.tick()
    if transport.pressed:
        raise AssertionError("过期后不应残留键位")
    return "expired -> renew=False"


def emergency_stop_is_privileged() -> str:
    arbiter, transport = _arbiter()
    arbiter.acquire_override(0.5)
    arbiter.submit(KeyRequest(("f",), OVERRIDE, 0.5))
    arbiter.tick()
    if transport.pressed != frozenset({"f"}):
        raise AssertionError("OVERRIDE 键未按下")
    arbiter.emergency_stop()
    if not arbiter.paused or arbiter.lease_active or transport.pressed:
        raise AssertionError("急停应暂停、清租约并全松")
    if arbiter.override_mouse_move(1, 1):
        raise AssertionError("急停后鼠标通道必须关闭")
    arbiter.resume()
    if arbiter.paused:
        raise AssertionError("resume 未恢复")
    return "emergency clears lease"


def _decode_hid_frame(frame: bytes) -> tuple[int, bytes]:
    if len(frame) < 6 or frame[0] != 0x57 or frame[1] != 0xAB:
        raise AssertionError(f"CH9329 帧头错误: {frame!r}")
    command, length = frame[3], frame[4]
    if len(frame) != 6 + length:
        raise AssertionError(f"CH9329 帧长度错误: {frame!r}")
    if frame[-1] != (sum(frame[:-1]) & 0xFF):
        raise AssertionError(f"CH9329 校验和错误: {frame!r}")
    return command, bytes(frame[5 : 5 + length])


def ch9329_mouse_all_functions() -> str:
    """CH9329 鼠标报文：按下保持、相对移动、滚轮、绝对定位、抬起。"""
    from input.transport_hid import TransportCh9329

    transport = TransportCh9329("COM_SELFTEST", dry_run=True)
    frames: list[bytes] = []
    transport._send = frames.append  # noqa: SLF001 - 离线抓帧
    try:
        transport.mouse_down("left")
        transport.mouse_move(10, -5)
        transport.wheel(-2)
        transport.mouse_move_abs(2048, 1024)
        transport.mouse_up("left")
    finally:
        transport.close()
    expected = [
        (0x05, bytes((0x01, 0x01, 0x00, 0x00, 0x00))),  # 按下：mask=left，零位移
        (0x05, bytes((0x01, 0x01, 0x0A, 0xFB, 0x00))),  # 相对移动保留 mask
        (0x05, bytes((0x01, 0x01, 0x00, 0x00, 0xFE))),  # 滚轮 -2
        (0x04, bytes((0x02, 0x01, 0x00, 0x08, 0x00, 0x04, 0x00))),  # 绝对 2048,1024
        (0x05, bytes((0x01, 0x00, 0x00, 0x00, 0x00))),  # 抬起
    ]
    got = [_decode_hid_frame(frame) for frame in frames[: len(expected)]]
    if got != expected:
        raise AssertionError(f"CH9329 鼠标帧不正确:\n{got}\n!=\n{expected}")
    return "down/move/wheel/abs/up 五类鼠标报文与按键保持全部正确"


def safety_click_is_gated() -> str:
    """安全层内部点击：无租约可用，外部租约/急停期间必须拒绝。"""
    arbiter, transport = _arbiter()
    if not arbiter.safety_click_at(2048, 1024, "left", 1):
        raise AssertionError("无租约时安全点击被拒绝")
    if transport.abs_moves != [(2048, 1024)] or transport.clicks != [("left", 1)]:
        raise AssertionError(
            f"安全点击未透传: abs={transport.abs_moves} clicks={transport.clicks}"
        )
    arbiter.acquire_override(0.5)
    if arbiter.safety_click_at(1000, 1000, "left", 1):
        raise AssertionError("外部租约期间安全点击必须拒绝")
    if len(transport.abs_moves) != 1 or len(transport.clicks) != 1:
        raise AssertionError("外部租约期间不应触达硬件")
    arbiter.emergency_stop()
    if arbiter.safety_click_at(1000, 1000, "left", 1):
        raise AssertionError("急停期间安全点击必须拒绝")
    return "safety click allowed idle, rejected under lease/emergency"


def manual_control_preview() -> str:
    """预览页人工接管：OVERRIDE 租约、键盘/鼠标转发、急停拒绝、结束全松。"""
    from input.manual_control import ManualController

    arbiter, transport = _arbiter()
    manual = ManualController(
        arbiter,
        frame_size=(1366, 768),
        screen_size=(1920, 1080),
        frame_origin=(277, 167),
    )
    ok, reason = manual.begin()
    if not ok or not arbiter.lease_active:
        raise AssertionError(f"人工接管未拿到租约: {ok} {reason}")
    manual.set_keys(("right", "ctrl"))
    arbiter.tick()
    if transport.pressed != frozenset({"right", "ctrl"}):
        raise AssertionError(f"人工键盘未透传: {transport.pressed}")
    if not manual.mouse_frame_abs(357, 229):
        raise AssertionError("人工鼠标绝对定位被拒绝")
    if transport.abs_moves != [(1353, 1503)]:
        raise AssertionError(f"帧坐标映射错误: {transport.abs_moves}")
    if not manual.mouse_down("left") or not manual.mouse_up("left"):
        raise AssertionError("人工鼠标按下/抬起被拒绝")
    if not manual.click("right", 1) or not manual.wheel(2):
        raise AssertionError("人工点击/滚轮被拒绝")
    manual.end()
    if arbiter.lease_active or transport.pressed:
        raise AssertionError("结束人工接管后应释放租约并全松")
    arbiter.emergency_stop()
    if manual.begin()[0]:
        raise AssertionError("急停期间人工接管必须被拒绝")
    return "租约/键鼠转发/急停拒绝/结束全松"


def manual_vs_external_lease() -> str:
    """人工接管与 Gpctrk2 共用 OVERRIDE 租约：互斥、抢占后立即失效、不误释放。"""
    from input.manual_control import ManualController

    arbiter, transport = _arbiter()
    manual = ManualController(
        arbiter,
        frame_size=(1366, 768),
        screen_size=(1920, 1080),
        frame_origin=(277, 167),
    )
    # 外部 Gpctrk2 先持有租约：人工接管不得抢占
    arbiter.acquire_override(1.0)
    ok, reason = manual.begin()
    if ok or "Gpctrk2" not in reason:
        raise AssertionError(f"外部接管期间人工接管应被拒绝: {ok} {reason}")
    arbiter.release_override()

    # 人工接管先持有租约，外部 start 抢占（OverrideGuard.start 语义）
    ok, reason = manual.begin()
    if not ok:
        raise AssertionError(f"人工接管应能拿到租约: {reason}")
    manual.set_keys(("right",))
    arbiter.tick()
    if transport.pressed != frozenset({"right"}):
        raise AssertionError(f"人工按键未下发: {transport.pressed}")
    arbiter.acquire_override(1.0)  # 模拟 Gpctrk2 start 抢占
    if manual.renew():
        raise AssertionError("被外部抢占后人工接管不得续期成功")
    if manual.mouse_frame_abs(100, 100) or manual.mouse_down("left"):
        raise AssertionError("被外部抢占后人工接管不得继续驱动鼠标")
    manual.end()
    if not arbiter.lease_active:
        raise AssertionError("人工接管结束不得误释放外部租约")
    arbiter.release_override()
    return "外部占用时拒绝人工；人工被抢占后续期/鼠标失效且不误释放外部租约"


def manual_dynamic_geometry() -> str:
    """人工接管鼠标映射跟随采集源动态 origin；provider 失效回退静态参数。"""
    from input.manual_control import ManualController

    arbiter, transport = _arbiter()
    geometry = {
        "frame_size": (1366, 768),
        "screen_size": (1920, 1080),
        "frame_origin": (281, 128),
    }
    manual = ManualController(
        arbiter,
        frame_size=(1366, 768),
        screen_size=(1920, 1080),
        frame_origin=(277, 167),
        geometry_provider=lambda: geometry,
    )
    ok, reason = manual.begin()
    if not ok:
        raise AssertionError(f"人工接管未拿到租约: {reason}")
    if not manual.mouse_frame_abs(357, 229):
        raise AssertionError("人工鼠标绝对定位被拒绝")
    expected = (
        round((281 + 357) / (1920 - 1) * 4095),
        round((128 + 229) / (1080 - 1) * 4095),
    )
    if transport.abs_moves != [expected]:
        raise AssertionError(f"动态 origin 映射错误: {transport.abs_moves} 期望 {expected}")
    geometry["frame_origin"] = (100, 50)
    manual.mouse_frame_abs(357, 229)
    expected = (
        round((100 + 357) / (1920 - 1) * 4095),
        round((50 + 229) / (1080 - 1) * 4095),
    )
    if transport.abs_moves[-1] != expected:
        raise AssertionError(f"窗口移动后未跟随新 origin: {transport.abs_moves} 期望 {expected}")
    manual.end()

    fallback = ManualController(
        arbiter,
        frame_size=(1366, 768),
        screen_size=(1920, 1080),
        frame_origin=(277, 167),
        geometry_provider=lambda: None,
    )
    if not fallback.begin()[0]:
        raise AssertionError("回退场景人工接管未拿到租约")
    fallback.mouse_frame_abs(357, 229)
    if transport.abs_moves[-1] != (1353, 1503):
        raise AssertionError(f"provider 失效未回退静态映射: {transport.abs_moves[-1]}")
    fallback.end()
    return "动态 origin 跟随；provider 失效回退静态几何"


_TESTS = (
    ("priority_composition", priority_composition),
    ("clear_priority", clear_priority_releases_stale_layer),
    ("override_freezes_all_lower_layers", override_freezes_all_lower_layers),
    ("mouse_and_click_need_lease", mouse_and_click_need_lease),
    ("ch9329_mouse", ch9329_mouse_all_functions),
    ("safety_click", safety_click_is_gated),
    ("manual_control", manual_control_preview),
    ("manual_owner", manual_vs_external_lease),
    ("manual_geometry", manual_dynamic_geometry),
    ("lease_expiry_and_renew", lease_expiry_and_renew),
    ("emergency_stop_is_privileged", emergency_stop_is_privileged),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.1 仲裁器接管通道自检")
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
