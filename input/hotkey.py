"""F12 全局急停热键（Windows RegisterHotKey，独立线程）。

为什么不用 ``GetAsyncKeyState`` 轮询：
- 主循环在视觉线程里跑，轮询会引入额外分支与抖动；
- ``RegisterHotKey`` 由系统在按键瞬间投递 ``WM_HOTKEY``，即使游戏窗口在前台也能收到，
  而且不会在暂停期间漏按键。

本模块只负责「按下时回调」，全松键与暂停由 ``BotRuntime.emergency_stop`` 处理
（走 ``CommandArbiter`` 的特权通道，不在这里直接碰 ``InputService``）。

**注册失败必须显式报出来**：实测本机 F12 已被其它程序占用
（``ERROR_HOTKEY_ALREADY_REGISTERED = 1409``），如果只是静默失败，急停就等于没有。
因此这里会依次尝试 ``F12`` → ``Ctrl+F12``，并把最终绑定组合与错误码暴露给上层。

``dry_run=True`` 时不注册系统热键，只暴露 ``trigger()`` 供单元测试调用。
"""

from __future__ import annotations

import ctypes
import sys
import threading

from ctypes import wintypes
from typing import Callable

VK_F12 = 0x7B
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012
_HOTKEY_ID = 0xB12
_ERROR_HOTKEY_ALREADY_REGISTERED = 1409


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


def _describe(modifiers: int, vk: int) -> str:
    parts = []
    if modifiers & _MOD_CONTROL:
        parts.append("Ctrl")
    if modifiers & _MOD_ALT:
        parts.append("Alt")
    if modifiers & _MOD_SHIFT:
        parts.append("Shift")
    name = {VK_F12: "F12"}.get(vk, f"vk=0x{vk:02X}")
    return "+".join(parts + [name])


class EmergencyHotkey:
    """急停热键监听；``start()`` 幂等，``stop()`` 唤醒并退出监听线程。"""

    def __init__(
        self,
        callback: Callable[[], None],
        vk: int = VK_F12,
        dry_run: bool = False,
        allow_fallback: bool = True,
    ) -> None:
        self._callback = callback
        self._vk = int(vk)
        self._dry_run = bool(dry_run)
        self._allow_fallback = bool(allow_fallback)
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._stop = threading.Event()
        self._registered = False
        self._modifiers = 0
        self._active_vk = self._vk
        self.trigger_count = 0
        self.last_error = ""
        self.warning = ""

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def registered(self) -> bool:
        return self._registered

    @property
    def combination(self) -> str:
        """实际绑定成功的组合，例如 ``F12`` / ``Ctrl+F12``；未绑定为空串。"""
        return _describe(self._modifiers, self._active_vk) if self._registered else ""

    def start(self) -> None:
        if self._dry_run or self.running:
            return
        if sys.platform != "win32":
            self.last_error = "not_windows"
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="emergency-hotkey", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(1.0)
        self._thread = None
        self._thread_id = None
        self._registered = False

    def trigger(self) -> None:
        """手动触发一次（系统热键 / 测试 / UI 按钮共用）。"""
        self.trigger_count += 1
        self._callback()

    # ---- 监听线程 -------------------------------------------------------

    def _candidates(self) -> list[tuple[int, int]]:
        primary = (0, self._vk)
        if not self._allow_fallback:
            return [primary]
        return [primary, (_MOD_CONTROL, self._vk)]

    def _run(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        try:
            self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        except Exception:
            self._thread_id = None
        for modifiers, vk in self._candidates():
            ctypes.set_last_error(0)
            ok = user32.RegisterHotKey(None, _HOTKEY_ID, modifiers | _MOD_NOREPEAT, vk)
            error = ctypes.get_last_error()
            if ok:
                self._registered = True
                self._modifiers = modifiers
                self._active_vk = vk
                if modifiers:
                    self.warning = (
                        f"F12 已被其它程序占用（错误码 {_ERROR_HOTKEY_ALREADY_REGISTERED}），"
                        f"急停改用 {self.combination}"
                    )
                break
            self.last_error = f"register_failed:{error}"
            if error != _ERROR_HOTKEY_ALREADY_REGISTERED:
                break
        if not self._registered:
            word = "占用" if "1409" in self.last_error else "注册失败"
            self.warning = f"急停热键{word}（{self.last_error}）：只能靠 UI 按钮或程序内调用急停"
            return
        message = _MSG()
        try:
            while not self._stop.is_set():
                got = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
                if got <= 0:
                    break
                if message.message == _WM_HOTKEY and int(message.wParam) == _HOTKEY_ID:
                    self.trigger()
        finally:
            try:
                user32.UnregisterHotKey(None, _HOTKEY_ID)
            except Exception:
                pass
            self._registered = False
