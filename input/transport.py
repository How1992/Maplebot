"""第 6 层硬件适配接口：所有键鼠注入后端必须实现本接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable


class FocusLostError(RuntimeError):
    """单机模式目标游戏窗口不在前台：拒绝注入，调用方应暂停并全松键。"""


class Transport(ABC):
    """键鼠注入通道。

    keyboard(keys) 的 keys 是「期望按住的完整键位集合」，实现方负责与上一次
    状态做差量同步；key_up_all() 是急停边界，任何情况下都不得抛异常，且调用后
    硬件上不允许残留按下的键。
    """

    def focus_ok(self) -> bool:
        """窗口焦点守卫：双机 HID 无需焦点返回 True；单机后端检查目标窗口是否前台。"""
        return True

    def ensure_focus(self) -> bool:
        """尝试把目标窗口切回前台；双机后端无需焦点恒返回 True。"""
        return True

    def set_background_input(self, active: bool) -> None:
        """单机预览页人工接管：切到后台窗口消息注入（不抢前台焦点）；默认无操作。"""
        return None

    @abstractmethod
    def keyboard(self, keys: Iterable[str]) -> None:
        """把硬件按键状态同步为 keys。"""

    @abstractmethod
    def mouse_move(self, dx: int, dy: int) -> None:
        """相对移动鼠标。"""

    def mouse_move_abs(self, x: int, y: int) -> None:
        """绝对定位鼠标：``x/y`` 为 0~4095 归一化坐标（CH9329 约定）。

        默认后端不支持时抛 ``NotImplementedError``。
        """
        raise NotImplementedError("当前传输后端不支持绝对鼠标")

    def mouse_down(self, button: str = "left") -> None:
        """按下并保持鼠标键（拖动用）；默认后端不支持。"""
        raise NotImplementedError("当前传输后端不支持鼠标按下保持")

    def mouse_up(self, button: str = "left") -> None:
        """抬起鼠标键；默认后端不支持。"""
        raise NotImplementedError("当前传输后端不支持鼠标抬起")

    def wheel(self, steps: int) -> None:
        """滚轮：正数向上/远离用户，负数向下，单位为一格；默认后端不支持。"""
        raise NotImplementedError("当前传输后端不支持滚轮")

    @abstractmethod
    def click(self, button: str = "left", count: int = 1) -> None:
        """点击鼠标按键，button 取 left / right / middle。"""

    @abstractmethod
    def key_up_all(self) -> None:
        """释放全部按键；禁止抛异常。"""

    @abstractmethod
    def close(self) -> None:
        """释放资源，内部先执行 key_up_all。"""
