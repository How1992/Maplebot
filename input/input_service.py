"""第 6 层按键执行服务：把仲裁后的期望键位差量同步到硬件。

锁闭环铁律：修改 _pressed 与调用 transport.keyboard() 必须在同一把可重入 RLock 内；
急停线程插队时，硬件状态与内存状态必须绝对一致。
"""

from __future__ import annotations

import random
import threading
import time
from typing import Iterable

from input.transport import Transport


class InputService:
    def __init__(
        self,
        transport: Transport,
        press_delay: tuple[float, float] = (0.004, 0.012),
    ) -> None:
        self._transport = transport
        self._io_lock = threading.RLock()
        self._pressed: frozenset[str] = frozenset()
        self._closed = False
        self._press_delay = press_delay

    @property
    def pressed_keys(self) -> frozenset[str]:
        with self._io_lock:
            return self._pressed

    def focus_ok(self) -> bool:
        """单机焦点守卫：双机 CH9329 恒为 True；单机本地后端检查目标窗口是否前台。"""
        checker = getattr(self._transport, "focus_ok", None)
        if not callable(checker):
            return True
        try:
            return bool(checker())
        except Exception:
            return False

    def ensure_focus(self) -> bool:
        """单机模式尝试把游戏窗口切回前台（双机恒为 True）。"""
        checker = getattr(self._transport, "ensure_focus", None)
        if not callable(checker):
            return True
        try:
            return bool(checker())
        except Exception:
            return False

    def set_background_input(self, active: bool) -> None:
        """单机预览页人工接管：切换本地后端的后台窗口消息注入。"""
        setter = getattr(self._transport, "set_background_input", None)
        if callable(setter):
            try:
                setter(bool(active))
            except Exception:
                pass

    def get_pressed_keys(self) -> frozenset[str]:
        """线程安全的只读按键快照：在线主循环取走后作为参数传给 world/StateEstimator.update()。

        world/ 只消费本快照，不读 ``_pressed`` 私有字段，也不使用 Win32 GetAsyncKeyState，
        因此离线回放可以复用同一入口。
        """
        with self._io_lock:
            return self._pressed

    def apply(self, desired_keys: Iterable[str]) -> None:
        """把期望键位集合同步到硬件；集合未变化时不下发。"""
        target = frozenset(str(key).lower() for key in desired_keys)
        with self._io_lock:
            self._ensure_open()
            if target == self._pressed:
                return
            pressed_now = target - self._pressed
            self._transport.keyboard(target)
            self._pressed = target
            if pressed_now and self._press_delay[1] > 0:
                time.sleep(random.uniform(*self._press_delay))

    def mouse_move(self, dx: int, dy: int) -> None:
        with self._io_lock:
            self._ensure_open()
            self._transport.mouse_move(dx, dy)

    def mouse_move_abs(self, x: int, y: int) -> None:
        """绝对定位（0~4095 归一化）。"""
        with self._io_lock:
            self._ensure_open()
            self._transport.mouse_move_abs(x, y)

    def mouse_down(self, button: str = "left") -> None:
        with self._io_lock:
            self._ensure_open()
            self._transport.mouse_down(button)

    def mouse_up(self, button: str = "left") -> None:
        with self._io_lock:
            self._ensure_open()
            self._transport.mouse_up(button)

    def wheel(self, steps: int) -> None:
        with self._io_lock:
            self._ensure_open()
            self._transport.wheel(steps)

    def click(self, button: str = "left", count: int = 1) -> None:
        with self._io_lock:
            self._ensure_open()
            self._transport.click(button, count)

    def key_up_all(self) -> None:
        """急停边界：全松硬件并清空内存状态，允许在已关闭状态下调用。"""
        with self._io_lock:
            try:
                self._transport.key_up_all()
            finally:
                self._pressed = frozenset()

    def close(self) -> None:
        with self._io_lock:
            if self._closed:
                return
            try:
                self._transport.close()
            finally:
                self._pressed = frozenset()
                self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("InputService 已关闭")
