"""CH9329 硬件注入后端；KMBOX 暂留 TODO 占位。

链路（双机）：脚本机 USB → CH343 → TTL UART → CH9329F → 游戏机 USB HID。
本机实测：COM3（VID 1A86 / PID 55D3），115200 8N1，地址 0x00（出厂默认 9600）。

协议帧：57 AB <addr> <cmd> <len> <data...> <sum8>，sum8 为前面所有字节累加取低 8 位。
所有收发与重连都在 _link_lock 内完成；key_up_all() 只发全零键盘帧且不得抛异常。
"""

from __future__ import annotations

import threading
import time
from typing import Iterable

import serial

from input.keymap import (
    HID_KEYS as _HID_KEYS,
    HID_MODIFIERS as _HID_MODIFIERS,
    MODIFIER_ALIASES as _MODIFIER_ALIASES,
    build_keyboard_report,
)
from input.transport import Transport

_FRAME_HEAD = (0x57, 0xAB)
_CMD_KB_GENERAL = 0x02
_CMD_MS_ABS = 0x04
_CMD_MS_REL = 0x05

_REL_STEP = 127
_ABS_MAX = 4095
_CLICK_HOLD = 0.03
_REPLY_TIMEOUT = 0.05
_WRITE_TIMEOUT = 0.2

_MOUSE_BUTTONS = {"left": 0x01, "right": 0x02, "middle": 0x04}


def _frame(command: int, data: bytes, address: int = 0x00) -> bytes:
    body = bytes((*_FRAME_HEAD, address, command, len(data))) + data
    return body + bytes((sum(body) & 0xFF,))


def _split_delta(value: int):
    while value:
        step = max(-_REL_STEP, min(_REL_STEP, value))
        yield step
        value -= step


def _signed_byte(value: int) -> int:
    return value & 0xFF


class TransportCh9329(Transport):
    """CH9329F 串口 HID 后端，默认按实测参数 115200 / 地址 0x00。"""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        address: int = 0x00,
        dry_run: bool = False,
        timeout: float = _REPLY_TIMEOUT,
    ) -> None:
        self._port = port
        self._baudrate = baudrate
        self._address = address
        self._dry_run = dry_run
        self._timeout = timeout
        self._link_lock = threading.RLock()
        self._pressed: set[str] = set()
        # 鼠标按键状态必须跨报文保持：相对移动/滚轮/绝对定位都要带上当前 mask，
        # 否则拖动过程中一个“按钮=0”的移动报文会把按住键悄悄松开。
        self._mouse_mask = 0
        self._abs_x = _ABS_MAX // 2
        self._abs_y = _ABS_MAX // 2
        self._link: serial.Serial | None = None
        self._closed = False
        if not dry_run:
            with self._link_lock:
                self._ensure_link()

    @property
    def pressed_keys(self) -> frozenset[str]:
        with self._link_lock:
            return frozenset(self._pressed)

    def keyboard(self, keys: Iterable[str]) -> None:
        target, report = build_keyboard_report(keys)
        with self._link_lock:
            if target == self._pressed:
                return
            self._send(_frame(_CMD_KB_GENERAL, report, self._address))
            self._pressed = set(target)

    def mouse_move(self, dx: int, dy: int) -> None:
        with self._link_lock:
            self._ensure_open()
            steps_x = list(_split_delta(int(dx))) or [0]
            steps_y = list(_split_delta(int(dy))) or [0]
            if steps_x == [0] and steps_y == [0]:
                return
            total = max(len(steps_x), len(steps_y))
            steps_x += [0] * (total - len(steps_x))
            steps_y += [0] * (total - len(steps_y))
            for step_x, step_y in zip(steps_x, steps_y):
                payload = bytes(
                    (0x01, self._mouse_mask, _signed_byte(step_x), _signed_byte(step_y), 0x00)
                )
                self._send(_frame(_CMD_MS_REL, payload, self._address))

    def mouse_move_abs(self, x: int, y: int) -> None:
        """绝对定位：x/y 为 0~4095 归一化坐标（CH9329 命令 0x04）。"""
        with self._link_lock:
            self._ensure_open()
            self._abs_x = max(0, min(_ABS_MAX, int(x)))
            self._abs_y = max(0, min(_ABS_MAX, int(y)))
            self._send_abs()

    def mouse_down(self, button: str = "left") -> None:
        mask = self._button_mask(button)
        with self._link_lock:
            self._ensure_open()
            self._mouse_mask |= mask
            self._send_buttons()

    def mouse_up(self, button: str = "left") -> None:
        mask = self._button_mask(button)
        with self._link_lock:
            self._ensure_open()
            self._mouse_mask &= ~mask
            self._send_buttons()

    def wheel(self, steps: int) -> None:
        """滚轮：正数向上/远离用户，负数向下，单位一格。"""
        with self._link_lock:
            self._ensure_open()
            for step in _split_delta(int(steps)):
                payload = bytes((0x01, self._mouse_mask, 0x00, 0x00, _signed_byte(step)))
                self._send(_frame(_CMD_MS_REL, payload, self._address))

    @staticmethod
    def _button_mask(button: str) -> int:
        key = str(button).lower()
        if key not in _MOUSE_BUTTONS:
            raise ValueError(f"未知鼠标按键: {button}")
        return _MOUSE_BUTTONS[key]

    def _send_buttons(self) -> None:
        """零位移按键报文：只改按键状态，不移动光标。"""
        payload = bytes((0x01, self._mouse_mask, 0x00, 0x00, 0x00))
        self._send(_frame(_CMD_MS_REL, payload, self._address))

    def _send_abs(self) -> None:
        payload = bytes(
            (
                0x02,
                self._mouse_mask,
                self._abs_x & 0xFF,
                (self._abs_x >> 8) & 0xFF,
                self._abs_y & 0xFF,
                (self._abs_y >> 8) & 0xFF,
                0x00,
            )
        )
        self._send(_frame(_CMD_MS_ABS, payload, self._address))

    def click(self, button: str = "left", count: int = 1) -> None:
        mask = self._button_mask(button)
        with self._link_lock:
            self._ensure_open()
            for _ in range(max(1, count)):
                self._mouse_mask |= mask
                self._send_buttons()
                time.sleep(_CLICK_HOLD)
                self._mouse_mask &= ~mask
                self._send_buttons()

    def key_up_all(self) -> None:
        with self._link_lock:
            if self._closed:
                return
            for _ in range(2):
                try:
                    self._send(_frame(_CMD_KB_GENERAL, bytes(8), self._address))
                    break
                except Exception:
                    continue
            try:
                self._send(_frame(_CMD_MS_REL, bytes((0x01, 0x00, 0x00, 0x00, 0x00)), self._address))
            except Exception:
                pass
            self._pressed.clear()
            self._mouse_mask = 0

    def close(self) -> None:
        with self._link_lock:
            if self._closed:
                return
            self.key_up_all()
            if self._link is not None:
                try:
                    self._link.close()
                except Exception:
                    pass
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("transport 已关闭")

    def _ensure_link(self) -> None:
        if self._link is None or not self._link.is_open:
            self._link = serial.Serial(
                self._port,
                baudrate=self._baudrate,
                timeout=self._timeout,
                write_timeout=_WRITE_TIMEOUT,
            )
            self._link.reset_input_buffer()

    def _reconnect(self) -> None:
        if self._link is not None:
            try:
                self._link.close()
            except Exception:
                pass
        self._link = None
        time.sleep(0.05)
        self._ensure_link()

    def _send(self, frame: bytes) -> None:
        with self._link_lock:
            self._ensure_open()
            if self._dry_run:
                return
            try:
                self._ensure_link()
                self._link.write(frame)
                self._link.flush()
            except serial.SerialException:
                self._reconnect()
                self._link.write(frame)
                self._link.flush()
            self._drain_replies()

    def _drain_replies(self) -> None:
        if self._link is None:
            return
        try:
            pending = self._link.in_waiting
            if pending:
                self._link.read(pending)
        except Exception:
            pass


class TransportKmBox(Transport):
    def __init__(self, host: str, port: int) -> None:
        self._host = host
        self._port = port
        self._link_lock = threading.RLock()

    def keyboard(self, keys: Iterable[str]) -> None:
        raise NotImplementedError("KMBOX 后端待实现")

    def mouse_move(self, dx: int, dy: int) -> None:
        raise NotImplementedError("KMBOX 后端待实现")

    def click(self, button: str = "left", count: int = 1) -> None:
        raise NotImplementedError("KMBOX 后端待实现")

    def key_up_all(self) -> None:
        raise NotImplementedError("KMBOX 后端待实现")

    def close(self) -> None:
        raise NotImplementedError("KMBOX 后端待实现")
