"""单机模式自检：键位协议等价、焦点守卫、客户区尺寸校验、双机/单机标定隔离。

运行：P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m single_mode_self_test
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent


def _test_keymap_and_local_transport() -> str:
    import input.transport_sendinput as ts
    from input.keymap import CANONICAL_KEYS, build_keyboard_report, normalize_keys
    from input.transport_sendinput import LocalHidTransport, SendInputTransport

    if set(CANONICAL_KEYS) != set(ts.LOCAL_KEYS):
        raise AssertionError("本地后端键位表必须与共享 keymap 完全一致")
    if LocalHidTransport is not SendInputTransport:
        raise AssertionError("LocalHidTransport 别名丢失")
    normalized = normalize_keys(["ctrl", "shift", "alt", "win", "lctrl", "rctrl", "a", "0", "f12"])
    expected = frozenset({"lctrl", "lshift", "lalt", "lwin", "rctrl", "a", "0", "f12"})
    if normalized != expected:
        raise AssertionError(f"键位别名归一化错误: {sorted(normalized)}")
    try:
        normalize_keys(["no_such_key"])
        raise AssertionError("未知键位未报错")
    except ValueError:
        pass
    try:
        build_keyboard_report(["a", "b", "c", "d", "e", "f", "g"])
        raise AssertionError("7KRO 未报错")
    except ValueError:
        pass
    transport = SendInputTransport(dry_run=True)
    transport.keyboard(["left"])
    transport.keyboard(["left", "alt"])
    if transport.pressed_keys != frozenset({"left", "lalt"}):
        raise AssertionError(f"差量按住集合错误: {transport.pressed_keys}")
    transport.keyboard(["ctrl", "f"])
    if transport.pressed_keys != frozenset({"lctrl", "f"}):
        raise AssertionError(f"别名键位未生效: {transport.pressed_keys}")
    started = time.perf_counter()
    transport.click("left")
    cost = time.perf_counter() - started
    if not (0.025 <= cost < 0.08):
        raise AssertionError(f"click 应按 CH9329 保持约 30ms，实际 {cost * 1000:.1f}ms")
    transport.key_up_all()
    if transport.pressed_keys:
        raise AssertionError("key_up_all 后仍有残留")
    sent = []
    transport._send_events = lambda events, **_kwargs: sent.extend(events)  # type: ignore[method-assign]
    transport.key_up_all()
    mouse_flags = [int(e.mi.dwFlags) for e in sent if e.type == ts.INPUT_MOUSE]
    if mouse_flags:
        raise AssertionError(
            f"未按住鼠标键时全松不应补发鼠标 up（会把 RIGHTUP 当右键点击）: {mouse_flags}"
        )
    sent.clear()
    transport.mouse_down("right")
    sent.clear()
    transport.key_up_all()
    mouse_flags = [int(e.mi.dwFlags) for e in sent if e.type == ts.INPUT_MOUSE]
    if mouse_flags != [ts.MOUSEEVENTF_RIGHTUP]:
        raise AssertionError(f"按住右键时全松应只补发 RIGHTUP: {mouse_flags}")
    return f"keymap 一致 / 别名 / 6KRO / click={cost * 1000:.0f}ms / 全松干净且未按键不补发鼠标 UP"


def _test_focus_guard() -> str:
    import input.transport_sendinput as ts
    from input.transport import FocusLostError
    from input.transport_sendinput import SendInputTransport

    state = {"fg": 999}
    original = (ts._is_window, ts._get_foreground_window, ts._focus_window)
    ts._is_window = lambda hwnd: True
    ts._get_foreground_window = lambda: int(state["fg"])
    try:
        transport = SendInputTransport(dry_run=True, target_hwnd=123, require_target=True)
        ts._focus_window = lambda hwnd: False
        try:
            transport.keyboard(["left"])
            raise AssertionError("失焦时未拒绝注入")
        except FocusLostError:
            pass
        if transport.pressed_keys or transport.focus_ok():
            raise AssertionError("失焦拒绝注入后状态异常")

        def _focus_ok(hwnd: int) -> bool:
            state["fg"] = int(hwnd)
            return True

        ts._focus_window = _focus_ok
        if not transport.ensure_focus() or not transport.focus_ok():
            raise AssertionError("ensure_focus 未恢复前台")
        transport.keyboard(["left"])
        state["fg"] = 999
        transport.key_up_all()
        if transport.pressed_keys:
            raise AssertionError("失焦急停后仍有残留")
        unbound = SendInputTransport(dry_run=True, require_target=True)
        if unbound.focus_ok() or unbound.ensure_focus():
            raise AssertionError("单机未绑定窗口时不应放行注入")
    finally:
        ts._is_window, ts._get_foreground_window, ts._focus_window = original
    return "失焦拒发 / 自动聚焦恢复 / 未绑定窗口拒发 / 全松干净"


def _test_mode_calibration_isolation() -> str:
    from mode_profile import (
        calibration_target_path,
        effective_profile_dict,
        materialize_effective_profile,
        mode_overlay_path,
        single_overlay_calibrated,
    )
    from ui_tools.config_io import read_json, save_physics_profile

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        base = root / "physics_profile.json"
        shutil.copy(ROOT / "config" / "physics_profile.json", base)
        base_lag = read_json(base)["obs_lag"]
        if materialize_effective_profile("dual", base_path=base, config_dir=root) != base:
            raise AssertionError("双机模式不应生成合并覆盖层")
        target = calibration_target_path("single", config_dir=root, base_path=base)
        if target != mode_overlay_path("single", root):
            raise AssertionError("单机标定应写入 mode_profiles/single.json")
        save_physics_profile({"obs_lag": 0.061, "walk_speed": 132.6}, target)
        if read_json(base)["obs_lag"] != base_lag:
            raise AssertionError("单机标定污染了双机基础 physics_profile")
        materialize_effective_profile("single", base_path=base, config_dir=root)
        single = effective_profile_dict("single", base_path=base, config_dir=root)
        dual = effective_profile_dict("dual", base_path=base, config_dir=root)
        if single["obs_lag"] != 0.061 or single["gravity"] != dual["gravity"]:
            raise AssertionError(f"单机合并配置错误: {single['obs_lag']} / {single['gravity']}")
        if dual["obs_lag"] != base_lag:
            raise AssertionError("双机生效配置被单机覆盖层影响")
        if not single_overlay_calibrated(root):
            raise AssertionError("单机标定状态识别失败")
        return f"双机 obs_lag={base_lag:.3f} 不变 / 单机覆盖={single['obs_lag']:.3f}"


def _test_runtime_focus_and_reload() -> str:
    from contracts import NAV as NAV_PRIO
    from input.arbiter import CommandArbiter, KeyRequest
    from input.input_service import InputService
    from input.transport import FocusLostError, Transport
    from mode_profile import materialize_effective_profile
    from ui_tools.config_io import read_json, save_physics_profile
    from ui_tools.panel_self_test import _runtime

    class _FocusTransport(Transport):
        def __init__(self) -> None:
            self.pressed = frozenset()
            self.focus = False
            self.can_focus = False
            self.releases = 0
            self.ensure_calls = 0

        def focus_ok(self) -> bool:
            return self.focus

        def ensure_focus(self) -> bool:
            self.ensure_calls += 1
            return self.can_focus

        def keyboard(self, keys) -> None:
            self.pressed = frozenset(keys)

        def mouse_move(self, dx, dy) -> None:
            pass

        def click(self, button="left", count=1) -> None:
            pass

        def key_up_all(self) -> None:
            self.pressed = frozenset()
            self.releases += 1

        def close(self) -> None:
            self.key_up_all()

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        runtime, _inbox, _old, _nav, _clock, _engine = _runtime(tmp)
        runtime._mode = "single"
        transport = _FocusTransport()
        service = InputService(transport, press_delay=(0.0, 0.0))
        runtime._input = service
        runtime._arbiter = CommandArbiter(service)
        runtime.resume()
        runtime.tick(None, None)
        if not runtime.paused or runtime.last_pause_reason != "window_focus_lost":
            raise AssertionError(f"失焦未软停手: {runtime.last_pause_reason}")
        if runtime.last_alarm != "watchdog:window_focus_lost" or transport.releases < 1:
            raise AssertionError("失焦未告警/全松键")
        transport.can_focus = True
        transport.focus = True
        runtime.resume()
        runtime.tick(None, None)
        if runtime.paused:
            raise AssertionError("重新聚焦后应能恢复运行")
        # 单机预览页人工接管（owner=manual）：后台消息注入，不抢前台焦点、不失焦软停。
        transport.focus = False
        transport.can_focus = True
        runtime._arbiter.acquire_override(1.0, owner="manual")
        before_ensure = transport.ensure_calls
        runtime.tick(None, None)
        if runtime.paused or transport.ensure_calls != before_ensure:
            raise AssertionError("单机预览人工接管期间不应抢焦点或失焦软停")
        runtime._arbiter.release_override("manual")
        # 外部接管（owner 为空）：仍允许自动把焦点切回游戏窗口。
        transport.focus = False
        transport.can_focus = True
        runtime._arbiter.acquire_override(1.0, owner="")
        before_ensure = transport.ensure_calls
        runtime.tick(None, None)
        if transport.ensure_calls <= before_ensure or runtime.paused:
            raise AssertionError("外部接管期间应尝试把焦点切回游戏")
        runtime._arbiter.release_override("")

        class _RaiseTransport(_FocusTransport):
            def keyboard(self, keys) -> None:
                raise FocusLostError("lost")

        bad = _RaiseTransport()
        bad.focus = True
        bad_service = InputService(bad, press_delay=(0.0, 0.0))
        runtime._input = bad_service
        runtime._arbiter = CommandArbiter(bad_service)
        runtime.resume()
        original_tick = runtime._tick
        runtime._tick = lambda packet: (
            runtime._arbiter.submit(KeyRequest(("left",), NAV_PRIO, 1.0)),
            runtime._arbiter.tick(),
        )
        runtime.tick(None, None)
        runtime._tick = original_tick
        if not runtime.paused or runtime.last_pause_reason != "window_focus_lost":
            raise AssertionError("FocusLostError 未被安全处理")
        if runtime.last_exception:
            raise AssertionError(f"失焦不应记为异常急停: {runtime.last_exception}")

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        base = tmp / "physics_profile.json"
        shutil.copy(ROOT / "config" / "physics_profile.json", base)
        active = materialize_effective_profile("single", base_path=base, config_dir=tmp)
        runtime, _inbox, _old, _nav, _clock, _engine = _runtime(tmp)
        runtime._mode = "single"
        runtime._base_physics_path = base
        runtime._config_dir = tmp
        runtime._profile_path = active
        save_physics_profile({"obs_lag": 0.055}, tmp / "mode_profiles" / "single.json")
        runtime._reload_physics()
        if read_json(active)["obs_lag"] != 0.055:
            raise AssertionError("single 模式 reload_physics 未重新合并覆盖层")
        if read_json(base)["obs_lag"] == 0.055:
            raise AssertionError("single reload 污染了双机基础标定")
    return "失焦软停/恢复可行/失焦异常兜底/单机热重载隔离"


def _test_wgc_geometry_and_wiring() -> str:
    import runtime as rt
    from perception.capture_source import WGCCaptureSource
    from types import SimpleNamespace as NS

    class _Manager:
        hwnd = 888

        def get_client_rect(self):
            return {"left": 100, "top": 50, "width": 1366, "height": 768}

    source = object.__new__(WGCCaptureSource)
    source._window_mgr = _Manager()
    source._expected_size = (1366, 768)
    source._size_error = ""
    source._max_fps = 60.0
    source._capture = NS(backend="wgc")
    geometry = source.geometry()
    if geometry["frame_size"] != (1366, 768) or geometry["frame_origin"] != (0, 0):
        raise AssertionError(f"单机采集几何错误: {geometry}")
    if geometry["window_handle"] != 888 or not geometry["locked"]:
        raise AssertionError(f"单机窗口信息错误: {geometry}")

    class _Capture:
        backend = "wgc"
        frame_seq = 1

        def capture_frame(self, copy=False, include_overlay=False):
            return np.zeros((1080, 1920, 3), np.uint8)

        def frame_metadata(self, frame):
            return (1, time.perf_counter())

    bad = object.__new__(WGCCaptureSource)
    bad._window_mgr = _Manager()
    bad._expected_size = (1366, 768)
    bad._size_error = ""
    bad._max_fps = 60.0
    bad._capture = _Capture()
    bad._closed = False
    bad._last_seq = -1
    bad._last_obs_lag = 0.0
    bad._frame_event = threading.Event()
    bad._frame_event.set()
    bad._close_lock = threading.Lock()
    try:
        bad.get_frame()
        raise AssertionError("客户区尺寸不匹配未拒绝")
    except RuntimeError as exc:
        if "尺寸不匹配" not in str(exc):
            raise AssertionError(f"尺寸校验异常文案错误: {exc}")

    class _Source:
        window_handle = 4567

    from input.transport_sendinput import SendInputTransport
    from input.transport_hid import TransportCh9329

    args = NS(transport="auto", port=None, baudrate=None, dry=True)
    single = rt._build_input(
        args,
        source=_Source(),
        mode="single",
        hardware={"transport": "ch9329", "port": "COM3", "baudrate": 115200,
                  "dry_run": False, "wire_delay_ms": 2.0},
    )._transport
    if not isinstance(single, SendInputTransport):
        raise AssertionError("单机模式未装配本地 HID 后端")
    if abs(single._wire_delay_sec - 0.002) > 1e-9 or single._current_hwnd() != 4567:
        raise AssertionError("单机后端 wire_delay/窗口绑定错误")
    if not single._require_target:
        raise AssertionError("单机后端未开启窗口绑定校验")
    dual = rt._build_input(
        NS(transport="auto", port=None, baudrate=None, dry=True),
        mode="dual",
        hardware={"transport": "ch9329", "port": "COM3", "baudrate": 115200,
                  "dry_run": True, "wire_delay_ms": 2.0},
    )._transport
    if not isinstance(dual, TransportCh9329):
        raise AssertionError("双机模式未保持 CH9329 后端")
    return "几何/尺寸校验/单机接线(本地HID+2ms+焦点绑定)/双机保持CH9329"


def _test_background_preview_injection() -> str:
    """单机预览页人工接管：PostMessage 后台注入（不抢焦点/不动系统光标/SendInput 静默）。"""
    import ctypes
    import input.transport_sendinput as ts
    from input.arbiter import CommandArbiter
    from input.input_service import InputService
    from input.manual_control import ManualController
    from input.transport_sendinput import SendInputTransport

    posts: list[tuple[int, int, int, int]] = []
    send_calls: list[int] = []
    original = (
        ts._post_message,
        ts._client_rect_screen,
        ts._client_to_screen,
        ts._is_window,
        ts._get_foreground_window,
        ts._focus_window,
    )
    ts._post_message = lambda hwnd, msg, wparam, lparam: (
        posts.append((int(hwnd), int(msg), int(wparam), int(lparam))),
        True,
    )[1]
    ts._client_rect_screen = lambda hwnd: (100, 50, 1366, 768)
    ts._client_to_screen = lambda hwnd, x, y: (100 + int(x), 50 + int(y))
    ts._is_window = lambda hwnd: True
    ts._get_foreground_window = lambda: 999
    ts._focus_window = lambda hwnd: False
    try:
        transport = SendInputTransport(dry_run=False, target_hwnd=123, require_target=True)

        def _fake_send(count, array, size):
            send_calls.append(int(count))
            return int(count)

        transport._send_input = _fake_send
        service = InputService(transport, press_delay=(0.0, 0.0))
        arbiter = CommandArbiter(service)
        order: list[bool] = []

        def _on_mode(active: bool) -> None:
            service.set_background_input(active)
            order.append(bool(active))

        manual = ManualController(
            arbiter,
            frame_size=(1366, 768),
            screen_size=(1366, 768),
            frame_origin=(0, 0),
            geometry_provider=lambda: {
                "frame_size": (1366, 768),
                "screen_size": (1366, 768),
                "frame_origin": (0, 0),
            },
            input_mode_callback=_on_mode,
        )
        ok, reason = manual.begin()
        if not ok:
            raise AssertionError(f"人工接管申请失败: {reason}")
        if order != [True] or not transport._background_input or not transport.focus_ok():
            raise AssertionError("人工接管未切入后台注入/后台仍受前台焦点限制")
        posts.clear()
        sends_before = len(send_calls)

        # 键盘差量：前台在别处（999）也必须能用且不抛 FocusLostError
        manual.set_keys(["left"])
        arbiter.tick()
        downs = [p for p in posts if p[1] == ts.WM_KEYDOWN]
        scan = int(ctypes.windll.user32.MapVirtualKeyW(0x25, 0))
        expected_lp = 1 | ((scan & 0xFF) << 16) | (1 << 24)
        if len(downs) != 1 or downs[0][0] != 123 or downs[0][2] != 0x25:
            raise AssertionError(f"后台 keydown 报文错误: {downs}")
        if downs[0][3] != expected_lp:
            raise AssertionError(f"后台 keydown lparam 错误: {downs[0][3]:#x} != {expected_lp:#x}")
        manual.set_keys([])
        arbiter.tick()
        ups = [p for p in posts if p[1] == ts.WM_KEYUP]
        if len(ups) != 1 or ups[0][2] != 0x25:
            raise AssertionError(f"后台 keyup 报文错误: {ups}")
        if ups[0][3] != (expected_lp | (1 << 30) | (1 << 31)):
            raise AssertionError(f"后台 keyup lparam 错误: {ups[0][3]:#x}")

        # 鼠标绝对定位：0~4095 → 目标客户区 1366x768
        posts.clear()
        manual.mouse_frame_abs(1365, 767)
        moves = [p for p in posts if p[1] == ts.WM_MOUSEMOVE]
        if not moves or moves[-1][3] != ((767 << 16) | 1365):
            raise AssertionError(f"后台绝对鼠标坐标映射错误: {moves[-1:]}")
        manual.mouse_frame_abs(683, 384)
        moves = [p for p in posts if p[1] == ts.WM_MOUSEMOVE]
        mx = moves[-1][3] & 0xFFFF
        my = (moves[-1][3] >> 16) & 0xFFFF
        if abs(mx - 683) > 1 or abs(my - 384) > 1:
            raise AssertionError(f"后台鼠标中心映射偏差过大: {(mx, my)}")

        # 按下/抬起/点击/滚轮
        posts.clear()
        manual.mouse_frame_abs(100, 200)
        manual.mouse_down("left")
        manual.mouse_up("left")
        down = [p for p in posts if p[1] == ts.WM_LBUTTONDOWN]
        up = [p for p in posts if p[1] == ts.WM_LBUTTONUP]
        expected_xy = (200 << 16) | 100
        if len(down) != 1 or down[0][2] != ts.MK_LBUTTON or down[0][3] != expected_xy:
            raise AssertionError(f"后台左键按下错误: {down}")
        if len(up) != 1 or up[0][2] != 0 or up[0][3] != expected_xy:
            raise AssertionError(f"后台左键抬起错误: {up}")

        posts.clear()
        started = time.perf_counter()
        manual.click("right")
        cost = time.perf_counter() - started
        rdown = [p for p in posts if p[1] == ts.WM_RBUTTONDOWN]
        rup = [p for p in posts if p[1] == ts.WM_RBUTTONUP]
        if len(rdown) != 1 or len(rup) != 1 or not (0.025 <= cost < 0.08):
            raise AssertionError(f"后台点击报文/保持时长错误: {len(rdown)}/{len(rup)} {cost * 1000:.1f}ms")

        posts.clear()
        manual.wheel(2)
        wheels = [p for p in posts if p[1] == ts.WM_MOUSEWHEEL]
        if len(wheels) != 1 or ((wheels[0][2] >> 16) & 0xFFFF) != 240:
            raise AssertionError(f"后台滚轮报文错误: {wheels}")
        wheel_x = wheels[0][3] & 0xFFFF
        wheel_y = (wheels[0][3] >> 16) & 0xFFFF
        if (wheel_x, wheel_y) != (200, 250):
            raise AssertionError(f"后台滚轮应使用屏幕坐标: {(wheel_x, wheel_y)}")

        if len(send_calls) != sends_before:
            raise AssertionError(f"后台注入期间不应调用 SendInput: {send_calls[sends_before:]}")

        # 结束接管：先向游戏补发全松，再恢复前台焦点守卫
        posts.clear()
        manual.set_keys(["left"])
        arbiter.tick()
        manual.mouse_down("left")
        manual.end()
        if transport._background_input or order != [True, False]:
            raise AssertionError(f"人工接管结束未恢复前台模式: {order}")
        key_ups = [p for p in posts if p[1] == ts.WM_KEYUP and p[2] == 0x25]
        btn_ups = [p for p in posts if p[1] == ts.WM_LBUTTONUP]
        if not key_ups or not btn_ups:
            raise AssertionError("退出后台模式前未向游戏补发全松")
        if transport.focus_ok():
            raise AssertionError("退出后台模式后应恢复失焦守卫")
        return "后台键鼠消息/坐标映射/全松/不调用SendInput/不抢焦点全部正确"
    finally:
        (
            ts._post_message,
            ts._client_rect_screen,
            ts._client_to_screen,
            ts._is_window,
            ts._get_foreground_window,
            ts._focus_window,
        ) = original


def _test_post_message_real_window() -> str:
    """真实隐藏窗口验证 PostMessageW 签名（含 bit31 的 keyup lparam 不溢出）。"""
    import ctypes
    from ctypes import wintypes
    import input.transport_sendinput as ts

    if sys.platform != "win32":
        return "非 Windows 跳过"
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(
        LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )
    user32.DefWindowProcW.argtypes = (
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )
    user32.DefWindowProcW.restype = LRESULT

    @WNDPROC
    def _proc(hwnd, msg, wparam, lparam):
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt", wintypes.POINT),
        ]

    kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    user32.RegisterClassExW.argtypes = (ctypes.POINTER(_WNDCLASSEXW),)
    user32.RegisterClassExW.restype = wintypes.ATOM
    user32.CreateWindowExW.argtypes = (
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    )
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = (wintypes.HWND,)
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.UnregisterClassW.argtypes = (wintypes.LPCWSTR, wintypes.HINSTANCE)
    user32.UnregisterClassW.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = (
        ctypes.POINTER(_MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.UINT,
    )
    user32.PeekMessageW.restype = wintypes.BOOL

    hinst = kernel32.GetModuleHandleW(None)
    class_name = f"MaplebotSelfTest_{os.getpid()}"
    wc = _WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
    wc.lpfnWndProc = _proc
    wc.hInstance = hinst
    wc.lpszClassName = class_name
    if not user32.RegisterClassExW(ctypes.byref(wc)):
        raise AssertionError("RegisterClassExW 失败")
    hwnd = None
    try:
        hwnd = user32.CreateWindowExW(
            0,
            class_name,
            "maplebot_selftest",
            0,
            0,
            0,
            0,
            0,
            ctypes.c_void_p(-3),  # HWND_MESSAGE：消息专用隐藏窗口
            None,
            hinst,
            None,
        )
        if not hwnd:
            raise AssertionError("CreateWindowExW 失败")
        posted = [
            (ts.WM_KEYDOWN, 0x25, 0x014B0001),
            (ts.WM_KEYUP, 0x25, 0xC14B0001),
            (ts.WM_MOUSEMOVE, 0, (300 << 16) | 200),
            (ts.WM_MOUSEWHEEL, 120 << 16, (400 << 16) | 300),
        ]
        for msg, wp, lp in posted:
            if not ts._post_message(int(hwnd), msg, wp, lp):
                raise AssertionError(f"PostMessageW 失败: msg={msg:#x}")
        received = []
        msg_struct = _MSG()
        while user32.PeekMessageW(ctypes.byref(msg_struct), hwnd, 0, 0, 1):  # PM_REMOVE
            received.append(
                (int(msg_struct.message), int(msg_struct.wParam), int(msg_struct.lParam))
            )
        if received != posted:
            raise AssertionError(f"后台消息回读不一致: {received} != {posted}")
        return f"真实隐藏窗口收到 {len(received)} 条后台消息（含高位 lparam）"
    finally:
        if hwnd:
            user32.DestroyWindow(hwnd)
        user32.UnregisterClassW(class_name, hinst)


def _test_single_preview_manual_callback() -> str:
    """单机前台接管契约：回调成功才进入租约；聚焦失败必须回滚租约与状态。"""
    from input.arbiter import CommandArbiter
    from input.input_service import InputService
    from input.manual_control import ManualController
    from input.transport import Transport

    class _NullTransport(Transport):
        def keyboard(self, keys) -> None:
            pass

        def mouse_move(self, dx, dy) -> None:
            pass

        def click(self, button="left", count=1) -> None:
            pass

        def key_up_all(self) -> None:
            pass

        def close(self) -> None:
            pass

    service = InputService(_NullTransport(), press_delay=(0.0, 0.0))
    arbiter = CommandArbiter(service)
    events: list[bool] = []

    def _reject(active: bool) -> bool:
        events.append(bool(active))
        return False

    manual = ManualController(arbiter, input_mode_callback=_reject)
    ok, reason = manual.begin()
    if ok or not reason:
        raise AssertionError("聚焦游戏失败时人工接管必须返回失败与原因")
    if events != [True, False] or manual.active or arbiter.lease_active:
        raise AssertionError(f"聚焦失败后状态/租约未回滚: {events} / {manual.active} / {arbiter.lease_active}")

    events.clear()

    def _accept(active: bool) -> bool:
        events.append(bool(active))
        return True

    manual2 = ManualController(arbiter, input_mode_callback=_accept)
    ok, reason = manual2.begin()
    if not ok or events != [True] or not manual2.lease_active:
        raise AssertionError(f"聚焦成功后未进入租约: ok={ok} reason={reason} events={events}")
    manual2.end()
    if events != [True, False] or arbiter.lease_active:
        raise AssertionError(f"结束接管未释放租约/模式: {events} / {arbiter.lease_active}")
    return "聚焦失败回滚租约 / 聚焦成功进入接管 / 结束释放"


def main() -> int:
    tests = (
        ("keymap_local_transport", _test_keymap_and_local_transport),
        ("focus_guard", _test_focus_guard),
        ("mode_calibration_isolation", _test_mode_calibration_isolation),
        ("runtime_focus_and_reload", _test_runtime_focus_and_reload),
        ("wgc_geometry_and_wiring", _test_wgc_geometry_and_wiring),
        ("background_preview_injection", _test_background_preview_injection),
        ("post_message_real_window", _test_post_message_real_window),
        ("single_preview_manual_callback", _test_single_preview_manual_callback),
    )
    failed = 0
    for name, fn in tests:
        try:
            detail = fn()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"[PASS] {name}: {detail}")
    print(f"[RESULT] single mode self-test: {'PASS' if failed == 0 else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
