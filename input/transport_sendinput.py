"""单机本地键鼠后端（Win32 SendInput）：与 CH9329 串口后端保持同一套键位/时序语义。

单机与双机兼容的关键（与 CH9329 等价）：
- 键位表由 ``input/keymap`` 唯一派生：相同的键名/别名、6KRO 上限、未知键报错；
- 内部维护“期望按住集合”，按差量同步（与 InputService 的差量语义叠加后一致）；
- ``click`` 与 CH9329 一样按下保持 30ms；``key_up_all`` 全量补发释放键位，鼠标只释放
  实际按下的按键（未按键时补发 RIGHTUP 会被游戏当成一次右键点击）；
- ``wire_delay_sec``：模拟串口帧发送 + HID 轮询耗时（默认 2ms，单机模式由配置开启），
  避免单机本地直出比双机快一截导致参数在双机上出现时序偏差；
- 焦点守卫：绑定本机游戏窗口后，注入前必须确认目标窗口在前台；不在前台则尝试安全聚焦，
  仍失败则抛 ``FocusLostError`` 拒绝注入（运行时据此暂停并全松键，绝不把按键打进聊天/桌面）；
- 鼠标绝对定位（0~4095）映射到**目标窗口客户区**而不是整张桌面；点击前确保光标在客户区内。
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from ctypes import wintypes
from typing import Callable, Iterable

from input.keymap import CANONICAL_KEYS, LOCAL_KEYS, build_keyboard_report
from input.transport import FocusLostError, Transport

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800

_ABS_MAX = 4095
_ABS_NORM = 65535
_WHEEL_DELTA = 120
_CLICK_HOLD = 0.03
_DEFAULT_WIRE_DELAY_SEC = 0.002

_ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

_MOUSE_FLAGS = {
    "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
}


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


# ---------------------------------------------------------------------------
# Win32 辅助（模块级函数便于单测注入替身）
# ---------------------------------------------------------------------------


def _is_window(hwnd: int) -> bool:
    try:
        return bool(ctypes.windll.user32.IsWindow(int(hwnd)))
    except Exception:
        return False


def _get_foreground_window() -> int:
    try:
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def _focus_window(hwnd: int) -> bool:
    """安全聚焦目标窗口（AttachThreadInput，避免模拟 Alt 导致角色误跳）。"""
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        if not user32.IsWindow(int(hwnd)):
            return False
        if int(user32.GetForegroundWindow() or 0) == int(hwnd):
            return True
        if user32.IsIconic(int(hwnd)):
            user32.ShowWindow(int(hwnd), 9)  # SW_RESTORE
        else:
            user32.ShowWindow(int(hwnd), 5)  # SW_SHOW
        current_tid = kernel32.GetCurrentThreadId()
        fg = int(user32.GetForegroundWindow() or 0)
        fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
        target_tid = int(user32.GetWindowThreadProcessId(int(hwnd), None) or 0)
        attached: list[int] = []
        for tid in (fg_tid, target_tid):
            if tid and tid != current_tid and tid not in attached:
                user32.AttachThreadInput(current_tid, tid, True)
                attached.append(tid)
        try:
            user32.BringWindowToTop(int(hwnd))
            user32.SetForegroundWindow(int(hwnd))
            user32.SetFocus(int(hwnd))
        finally:
            for tid in attached:
                user32.AttachThreadInput(current_tid, tid, False)
        return int(user32.GetForegroundWindow() or 0) == int(hwnd)
    except Exception:
        return False


def _client_rect_screen(hwnd: int) -> tuple[int, int, int, int] | None:
    """目标窗口客户区在屏幕上的 (left, top, width, height)。"""
    try:
        user32 = ctypes.windll.user32
        rect = (ctypes.c_long * 4)()
        if not user32.GetClientRect(int(hwnd), ctypes.byref(rect)):
            return None
        width = int(rect[2] - rect[0])
        height = int(rect[3] - rect[1])
        if width <= 0 or height <= 0:
            return None
        point = (ctypes.c_long * 2)(0, 0)
        if not user32.ClientToScreen(int(hwnd), ctypes.byref(point)):
            return None
        return int(point[0]), int(point[1]), width, height
    except Exception:
        return None


def _get_cursor_pos() -> tuple[int, int]:
    try:
        point = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
            return int(point.x), int(point.y)
    except Exception:
        pass
    return 0, 0


def _set_cursor_pos(x: int, y: int) -> bool:
    try:
        return bool(ctypes.windll.user32.SetCursorPos(int(x), int(y)))
    except Exception:
        return False


WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_MOUSEWHEEL = 0x020A
MK_LBUTTON = 0x0001
MK_RBUTTON = 0x0002
MK_MBUTTON = 0x0010

_BG_BUTTONS = {
    "left": (WM_LBUTTONDOWN, WM_LBUTTONUP, MK_LBUTTON),
    "right": (WM_RBUTTONDOWN, WM_RBUTTONUP, MK_RBUTTON),
    "middle": (WM_MBUTTONDOWN, WM_MBUTTONUP, MK_MBUTTON),
}


_POST_MSG_CONFIGURED = False


def _post_message(hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
    """后台窗口消息（人工预览注入用；不依赖前台焦点，不移动真实光标）。"""
    global _POST_MSG_CONFIGURED
    try:
        user32 = ctypes.windll.user32
        if not _POST_MSG_CONFIGURED:
            user32.PostMessageW.argtypes = (
                wintypes.HWND,
                wintypes.UINT,
                wintypes.WPARAM,
                wintypes.LPARAM,
            )
            user32.PostMessageW.restype = wintypes.BOOL
            _POST_MSG_CONFIGURED = True
        bits = ctypes.sizeof(wintypes.WPARAM) * 8
        mask = (1 << bits) - 1
        wp = int(wparam) & mask
        lp = int(lparam) & mask
        if lp >= (1 << (bits - 1)):
            lp -= 1 << bits
        return bool(user32.PostMessageW(int(hwnd), int(msg), wp, lp))
    except Exception:
        return False


def _client_to_screen(hwnd: int, x: int, y: int) -> tuple[int, int]:
    try:
        point = (ctypes.c_long * 2)(int(x), int(y))
        if ctypes.windll.user32.ClientToScreen(int(hwnd), ctypes.byref(point)):
            return int(point[0]), int(point[1])
    except Exception:
        pass
    return int(x), int(y)


def _virtual_screen_rect() -> tuple[int, int, int, int]:
    try:
        user32 = ctypes.windll.user32
        left = int(user32.GetSystemMetrics(76))    # SM_XVIRTUALSCREEN
        top = int(user32.GetSystemMetrics(77))     # SM_YVIRTUALSCREEN
        width = int(user32.GetSystemMetrics(78))   # SM_CXVIRTUALSCREEN
        height = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        if width > 0 and height > 0:
            return left, top, width, height
    except Exception:
        pass
    return 0, 0, 1920, 1080


def _key_event(key: str, up: bool) -> "_INPUT":
    vk, extended = LOCAL_KEYS[key]
    scan = int(ctypes.windll.user32.MapVirtualKeyW(int(vk), 0))
    flags = KEYEVENTF_SCANCODE
    if up:
        flags |= KEYEVENTF_KEYUP
    if extended:
        flags |= KEYEVENTF_EXTENDEDKEY
    event = _INPUT(type=INPUT_KEYBOARD)
    event.ki = _KEYBDINPUT(0, scan, flags, 0, 0)
    return event


def _mouse_event(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> "_INPUT":
    event = _INPUT(type=INPUT_MOUSE)
    event.mi = _MOUSEINPUT(dx, dy, data, flags, 0, 0)
    return event


class SendInputTransport(Transport):
    """单机本地 HID 后端（CH9329 等价语义 + 焦点守卫）。"""

    def __init__(
        self,
        dry_run: bool = False,
        wire_delay_sec: float = _DEFAULT_WIRE_DELAY_SEC,
        target_hwnd: int | None = None,
        window_provider: Callable[[], int | None] | None = None,
        require_target: bool = False,
    ) -> None:
        if sys.platform != "win32":
            raise RuntimeError("SendInputTransport 仅支持 Windows")
        self._dry_run = dry_run
        self._wire_delay_sec = max(0.0, float(wire_delay_sec))
        self._target_hwnd = int(target_hwnd) if target_hwnd else None
        self._window_provider = window_provider
        # 单机模式必须绑定到游戏窗口才允许注入，避免启动瞬间窗口未就绪时把按键打进桌面。
        self._require_target = bool(require_target)
        self._io_lock = threading.RLock()
        self._pressed: set[str] = set()
        self._mouse_mask = 0
        self._abs_x = _ABS_MAX // 2
        self._abs_y = _ABS_MAX // 2
        # 单机预览页人工接管：True 时改走 PostMessage 后台注入（HUD 可保持前台焦点）。
        self._background_input = False
        self._bg_x: int | None = None
        self._bg_y: int | None = None
        self._closed = False
        self._send_input = ctypes.windll.user32.SendInput
        self._send_input.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
        self._send_input.restype = wintypes.UINT

    # ---- 只读状态 / 窗口绑定 --------------------------------------------

    @property
    def pressed_keys(self) -> frozenset[str]:
        with self._io_lock:
            return frozenset(self._pressed)

    def bind_window(self, hwnd: int | None) -> None:
        with self._io_lock:
            self._target_hwnd = int(hwnd) if hwnd else None
            self._window_provider = None

    def set_background_input(self, active: bool) -> None:
        """人工接管进入/退出后台窗口消息注入（不抢焦点、不移动系统光标）。"""
        with self._io_lock:
            active = bool(active)
            if active == self._background_input:
                return
            if not active:
                # 退出后台模式前必须先把已发出的按键在目标窗口松开，避免游戏侧粘键。
                if self._pressed or self._mouse_mask:
                    self._post_release_all()
            self._background_input = active
            self._bg_x = None
            self._bg_y = None

    def _current_hwnd(self) -> int | None:
        provider = self._window_provider
        if callable(provider):
            try:
                value = provider()
            except Exception:
                return None
            return int(value) if value else None
        return self._target_hwnd

    def focus_ok(self) -> bool:
        if self._background_input:
            # 后台消息注入不要求游戏前台（预览窗保持焦点即可）。
            return True
        hwnd = self._current_hwnd()
        if hwnd is None:
            return not self._require_target
        return _is_window(hwnd) and _get_foreground_window() == hwnd

    def ensure_focus(self) -> bool:
        """尝试安全聚焦目标窗口（用于从 HUD 点“恢复运行”后自动把焦点还给游戏）。"""
        with self._io_lock:
            if self._background_input:
                return True
            hwnd = self._current_hwnd()
            if hwnd is None:
                return not self._require_target
            if not _is_window(hwnd):
                return False
            if _get_foreground_window() == hwnd:
                return True
            _focus_window(hwnd)
            return _get_foreground_window() == hwnd

    def _ensure_target(self) -> None:
        if self._background_input:
            return
        hwnd = self._current_hwnd()
        if hwnd is None:
            if self._require_target:
                raise FocusLostError("尚未绑定到目标游戏窗口，已拒绝注入")
            return
        if not _is_window(hwnd):
            raise FocusLostError("目标游戏窗口已关闭")
        if _get_foreground_window() == hwnd:
            return
        if _focus_window(hwnd) and _get_foreground_window() == hwnd:
            return
        raise FocusLostError("目标游戏窗口不在前台，已拒绝注入")

    def _client_rect(self) -> tuple[int, int, int, int] | None:
        hwnd = self._current_hwnd()
        if hwnd is None:
            return None
        return _client_rect_screen(hwnd)

    def _ensure_cursor_in_client(self) -> None:
        rect = self._client_rect()
        if rect is None:
            return
        left, top, width, height = rect
        x, y = _get_cursor_pos()
        if not (left <= x < left + width and top <= y < top + height):
            _set_cursor_pos(left + width // 2, top + height // 2)

    # ---- 后台窗口消息注入（单机预览页人工接管，不依赖前台焦点） ----------

    def _bg_client_size(self) -> tuple[int, int]:
        rect = self._client_rect()
        if rect is not None:
            return max(1, int(rect[2])), max(1, int(rect[3]))
        return 1366, 768

    def _bg_pos(self) -> tuple[int, int]:
        width, height = self._bg_client_size()
        if self._bg_x is None or self._bg_y is None:
            self._bg_x, self._bg_y = width // 2, height // 2
        self._bg_x = max(0, min(width - 1, int(self._bg_x)))
        self._bg_y = max(0, min(height - 1, int(self._bg_y)))
        return self._bg_x, self._bg_y

    @staticmethod
    def _mouse_lparam(x: int, y: int) -> int:
        return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)

    def _post(self, msg: int, wparam: int = 0, lparam: int = 0) -> None:
        if self._dry_run:
            return
        hwnd = self._current_hwnd()
        if not hwnd:
            return
        _post_message(hwnd, msg, wparam, lparam)

    def _post_key(self, key: str, up: bool) -> None:
        vk, extended = LOCAL_KEYS[key]
        try:
            scan = int(ctypes.windll.user32.MapVirtualKeyW(int(vk), 0))
        except Exception:
            scan = 0
        lparam = 1 | ((scan & 0xFF) << 16)
        if extended:
            lparam |= 1 << 24
        if up:
            lparam |= (1 << 30) | (1 << 31)
        self._post(WM_KEYUP if up else WM_KEYDOWN, vk, lparam)

    def _post_mouse_move(self) -> None:
        x, y = self._bg_pos()
        self._post(WM_MOUSEMOVE, self._mouse_mask, self._mouse_lparam(x, y))

    def _post_release_all(self, mouse_mask: int | None = None) -> None:
        for key in sorted(set(self._pressed) | set(CANONICAL_KEYS)):
            self._post_key(key, up=True)
        x, y = self._bg_pos()
        mask = self._mouse_mask if mouse_mask is None else int(mouse_mask)
        # 只补发确实按下的鼠标键，避免无按键关闭/退出时把 RIGHTUP 当成右键点击。
        for _button, (_down, up_msg, bit) in _BG_BUTTONS.items():
            if mask & bit:
                self._post(up_msg, 0, self._mouse_lparam(x, y))
        self._pressed.clear()
        self._mouse_mask = 0

    # ---- 键盘 ------------------------------------------------------------

    def keyboard(self, keys: Iterable[str]) -> None:
        target, _report = build_keyboard_report(keys)
        with self._io_lock:
            self._ensure_open()
            if target == self._pressed:
                return
            release = self._pressed - target
            press = target - self._pressed
            if self._background_input:
                for key in sorted(release):
                    self._post_key(key, up=True)
                for key in sorted(press):
                    self._post_key(key, up=False)
            else:
                events = [_key_event(key, up=True) for key in sorted(release)]
                events += [_key_event(key, up=False) for key in sorted(press)]
                if events:
                    self._ensure_target()
                    self._deliver(events)
            self._pressed = set(target)

    # ---- 鼠标 ------------------------------------------------------------

    def _deliver_abs_screen(self, sx: int, sy: int) -> None:
        vx, vy, vw, vh = _virtual_screen_rect()
        nx = int(round((sx - vx) * _ABS_NORM / max(1, vw - 1)))
        ny = int(round((sy - vy) * _ABS_NORM / max(1, vh - 1)))
        nx = max(0, min(_ABS_NORM, nx))
        ny = max(0, min(_ABS_NORM, ny))
        _set_cursor_pos(sx, sy)
        self._deliver([_mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, nx, ny)])

    def mouse_move(self, dx: int, dy: int) -> None:
        with self._io_lock:
            self._ensure_open()
            if self._background_input:
                x, y = self._bg_pos()
                width, height = self._bg_client_size()
                self._bg_x = max(0, min(width - 1, x + int(dx)))
                self._bg_y = max(0, min(height - 1, y + int(dy)))
                self._post_mouse_move()
                return
            self._ensure_target()
            rect = self._client_rect()
            if rect is None:
                if dx or dy:
                    self._deliver([_mouse_event(MOUSEEVENTF_MOVE, int(dx), int(dy))])
                return
            left, top, width, height = rect
            x, y = _get_cursor_pos()
            tx = max(left, min(left + width - 1, x + int(dx)))
            ty = max(top, min(top + height - 1, y + int(dy)))
            self._deliver_abs_screen(tx, ty)

    def mouse_move_abs(self, x: int, y: int) -> None:
        """0~4095 归一化绝对定位（与 CH9329 约定一致；绑定窗口时映射到客户区）。"""
        with self._io_lock:
            self._ensure_open()
            nx = max(0, min(_ABS_MAX, int(x)))
            ny = max(0, min(_ABS_MAX, int(y)))
            self._abs_x, self._abs_y = nx, ny
            if self._background_input:
                width, height = self._bg_client_size()
                self._bg_x = int(round(nx * max(0, width - 1) / _ABS_MAX))
                self._bg_y = int(round(ny * max(0, height - 1) / _ABS_MAX))
                self._post_mouse_move()
                return
            self._ensure_target()
            rect = self._client_rect()
            if rect is None:
                sx = int(round(nx * _ABS_NORM / _ABS_MAX))
                sy = int(round(ny * _ABS_NORM / _ABS_MAX))
                self._deliver([_mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, sx, sy)])
                return
            left, top, width, height = rect
            sx = left + int(round(nx * max(0, width - 1) / _ABS_MAX))
            sy = top + int(round(ny * max(0, height - 1) / _ABS_MAX))
            self._deliver_abs_screen(sx, sy)

    def mouse_down(self, button: str = "left") -> None:
        key = str(button).lower()
        flags = _MOUSE_FLAGS.get(key)
        if flags is None:
            raise ValueError(f"未知鼠标按键: {button}")
        with self._io_lock:
            self._ensure_open()
            if self._background_input:
                down_msg, _up_msg, bit = _BG_BUTTONS[key]
                self._mouse_mask |= bit
                self._post_mouse_move()
                x, y = self._bg_pos()
                self._post(down_msg, self._mouse_mask, self._mouse_lparam(x, y))
                return
            self._ensure_target()
            self._ensure_cursor_in_client()
            self._deliver([_mouse_event(flags[0])])
            self._mouse_mask |= _BG_BUTTONS[key][2]

    def mouse_up(self, button: str = "left") -> None:
        key = str(button).lower()
        flags = _MOUSE_FLAGS.get(key)
        if flags is None:
            raise ValueError(f"未知鼠标按键: {button}")
        with self._io_lock:
            self._ensure_open()
            if self._background_input:
                _down_msg, up_msg, bit = _BG_BUTTONS[key]
                self._mouse_mask &= ~bit
                x, y = self._bg_pos()
                self._post(up_msg, self._mouse_mask, self._mouse_lparam(x, y))
                return
            # 松开按键永远允许（即使焦点刚丢失也不能留粘键）。
            self._deliver([_mouse_event(flags[1])])
            self._mouse_mask &= ~_BG_BUTTONS[key][2]

    def wheel(self, steps: int) -> None:
        value = int(steps)
        if value == 0:
            return
        with self._io_lock:
            self._ensure_open()
            if self._background_input:
                x, y = self._bg_pos()
                hwnd = self._current_hwnd() or 0
                sx, sy = _client_to_screen(int(hwnd), x, y)
                delta = value * _WHEEL_DELTA
                self._post(
                    WM_MOUSEWHEEL,
                    ((delta & 0xFFFF) << 16),
                    self._mouse_lparam(sx, sy),
                )
                return
            self._ensure_target()
            self._ensure_cursor_in_client()
            self._deliver([_mouse_event(MOUSEEVENTF_WHEEL, data=value * _WHEEL_DELTA)])

    def click(self, button: str = "left", count: int = 1) -> None:
        key = str(button).lower()
        flags = _MOUSE_FLAGS.get(key)
        if flags is None:
            raise ValueError(f"未知鼠标按键: {button}")
        with self._io_lock:
            self._ensure_open()
            if self._background_input:
                down_msg, up_msg, bit = _BG_BUTTONS[key]
                for _ in range(max(1, int(count))):
                    self._mouse_mask |= bit
                    x, y = self._bg_pos()
                    self._post(down_msg, self._mouse_mask, self._mouse_lparam(x, y))
                    time.sleep(_CLICK_HOLD)
                    self._mouse_mask &= ~bit
                    self._post(up_msg, self._mouse_mask, self._mouse_lparam(x, y))
                return
            self._ensure_target()
            self._ensure_cursor_in_client()
            bit = _BG_BUTTONS[key][2]
            for _ in range(max(1, int(count))):
                self._mouse_mask |= bit
                self._deliver([_mouse_event(flags[0])])
                time.sleep(_CLICK_HOLD)  # 与 CH9329 一致的按下保持时长
                self._mouse_mask &= ~bit
                self._deliver([_mouse_event(flags[1])])

    def key_up_all(self) -> None:
        with self._io_lock:
            if self._closed:
                return
            if self._background_input:
                try:
                    self._post_release_all()
                except Exception:
                    pass
                return
            # 防御性全量释放：不信任历史 _pressed，所有映射键位补发 keyup；
            # 鼠标只对实际按下的键补发 up，避免未按键关闭 UI 时 RIGHTUP 被游戏
            # 当成一次右键点击。
            mouse_mask = self._mouse_mask
            keys = sorted(set(self._pressed) | set(CANONICAL_KEYS))
            events = [_key_event(key, up=True) for key in keys]
            for button, (_down_flag, up_flag) in _MOUSE_FLAGS.items():
                if mouse_mask & _BG_BUTTONS[button][2]:
                    events.append(_mouse_event(up_flag))
            try:
                self._send_events(events, best_effort=True, wire_delay=0.0)
            except Exception:
                pass
            finally:
                self._pressed.clear()
                self._mouse_mask = 0
            # 单机失焦/急停时前台可能已经不是游戏窗口（例如刚点过 HUD）：
            # SendInput 的抬起进了别的窗口，再向绑定的游戏窗口补投递抬起消息，
            # 避免游戏侧残留粘键（对不响应窗口消息的游戏也无副作用）。
            hwnd = self._current_hwnd()
            if hwnd is not None and _is_window(hwnd) and _get_foreground_window() != hwnd:
                try:
                    self._post_release_all(mouse_mask=mouse_mask)
                except Exception:
                    pass

    def close(self) -> None:
        with self._io_lock:
            if self._closed:
                return
            self.key_up_all()
            self._closed = True

    # ---- 底层发包 --------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("transport 已关闭")

    def _deliver(self, events: list["_INPUT"]) -> None:
        self._send_events(events, best_effort=False, wire_delay=self._wire_delay_sec)

    def _send_events(
        self,
        events: list["_INPUT"],
        *,
        best_effort: bool = False,
        wire_delay: float = 0.0,
    ) -> None:
        if self._dry_run or not events:
            return
        if wire_delay > 0.0:
            time.sleep(wire_delay)
        array = (_INPUT * len(events))(*events)
        sent = self._send_input(len(events), array, ctypes.sizeof(_INPUT))
        if sent != len(events) and not best_effort:
            raise OSError(f"SendInput 只注入 {sent}/{len(events)} 个事件")


# 单机模式的正式类名（保留 SendInputTransport 旧名兼容）
LocalHidTransport = SendInputTransport
