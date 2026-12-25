"""共享键位表：CH9329 串口与单机本地 HID 后端必须接受同一套键名/别名并做同样的校验。

为什么必须共享：
- 单机模式要求与双机参数完全兼容；如果两套键表不一致（例如 CH9329 支持 ``lctrl``、
  ``capslock`` 而本地后端缺键，或别名处理不同），单机调好的技能键/组合键到双机就会报错
  或行为不同。
- 本模块是唯一事实源：键名归一化、6KRO 上限校验、HID 键盘报告生成、Win32 虚拟键码映射
  全部从这里派生。
"""

from __future__ import annotations

from typing import Iterable

# HID 修饰键位（CH9329 报告第 0 字节）
HID_MODIFIERS: dict[str, int] = {
    "lctrl": 0x01,
    "lshift": 0x02,
    "lalt": 0x04,
    "lwin": 0x08,
    "rctrl": 0x10,
    "rshift": 0x20,
    "ralt": 0x40,
    "rwin": 0x80,
}
MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "lctrl",
    "shift": "lshift",
    "alt": "lalt",
    "win": "lwin",
}

HID_KEYS: dict[str, int] = {
    "enter": 0x28,
    "esc": 0x29,
    "backspace": 0x2A,
    "tab": 0x2B,
    "space": 0x2C,
    "capslock": 0x39,
    "insert": 0x49,
    "home": 0x4A,
    "pageup": 0x4B,
    "delete": 0x4C,
    "end": 0x4D,
    "pagedown": 0x4E,
    "right": 0x4F,
    "left": 0x50,
    "down": 0x51,
    "up": 0x52,
}
HID_KEYS.update({chr(ord("a") + index): 0x04 + index for index in range(26)})
HID_KEYS.update({str(digit): 0x1E + (digit - 1) % 10 for digit in range(1, 10)})
HID_KEYS["0"] = 0x27
HID_KEYS.update({f"f{index}": 0x3A + index - 1 for index in range(1, 13)})

CANONICAL_KEYS = frozenset(HID_KEYS) | frozenset(HID_MODIFIERS)

# Win32 虚拟键码（本地 SendInput 后端用 MapVirtualKeyW 转扫描码）
_LOCAL_VKS: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "lalt": 0xA4,
    "ralt": 0xA5,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "esc": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "capslock": 0x14,
}
_LOCAL_VKS.update({chr(code): code - 0x20 for code in range(ord("a"), ord("z") + 1)})
_LOCAL_VKS.update({str(digit): 0x30 + digit for digit in range(10)})
_LOCAL_VKS.update({f"f{index}": 0x6F + index for index in range(1, 13)})

# 需要 KEYEVENTF_EXTENDEDKEY 的键（与标准键盘扫描码一致）
_EXTENDED_KEYS = frozenset(
    {
        "left",
        "right",
        "up",
        "down",
        "insert",
        "delete",
        "home",
        "end",
        "pageup",
        "pagedown",
        "rctrl",
        "ralt",
        "lwin",
        "rwin",
    }
)

LOCAL_KEYS: dict[str, tuple[int, bool]] = {
    key: (_LOCAL_VKS[key], key in _EXTENDED_KEYS) for key in CANONICAL_KEYS
}


def normalize_keys(keys: Iterable[str]) -> frozenset[str]:
    """归一化键名（小写 + 修饰键别名），未知键位直接报错（两个后端同一词汇表）。"""
    target = {MODIFIER_ALIASES.get(str(key).strip().lower(), str(key).strip().lower()) for key in keys}
    unknown = target - CANONICAL_KEYS
    if unknown:
        raise ValueError(f"未知键位: {sorted(unknown)}")
    return frozenset(target)


def build_keyboard_report(keys: Iterable[str]) -> tuple[frozenset[str], bytes]:
    """按 CH9329 8 字节 HID 报告格式生成（[修饰键, 0x00, 键码×6]），并做 6KRO 上限校验。"""
    target = normalize_keys(keys)
    modifiers = 0
    codes: list[int] = []
    for key in sorted(target):
        if key in HID_MODIFIERS:
            modifiers |= HID_MODIFIERS[key]
        else:
            codes.append(HID_KEYS[key])
    if len(codes) > 6:
        raise ValueError(f"单帧最多 6 个非修饰键，收到 {len(codes)} 个")
    report = bytes((modifiers, 0x00, *codes, *([0x00] * (6 - len(codes)))))
    return target, report
