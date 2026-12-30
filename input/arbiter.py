"""第 6 层优先级仲裁器：把多模块的 KeyRequest 合成唯一 desired_keys。

优先级：EMERGENCY(100) > OVERRIDE(90) > SAFETY(80) > EVENT(70) > COMBAT(50) > NAV(20)。
每帧剔除过期 ttl 后取最高优先级请求，经 InputService 差量下发。

OVERRIDE 互斥租约期间冻结其余所有层（含 EVENT/SAFETY）并清零残留，只透传 OVERRIDE；
租约释放后各层必须重新申请。EMERGENCY 走特权通道直连 InputService.key_up_all()，
不等待仲裁锁、不受租约影响。
"""

from __future__ import annotations

import threading
import time

from contracts import EMERGENCY, OVERRIDE, KeyRequest
from input.input_service import InputService


class CommandArbiter:
    def __init__(self, input_service: InputService) -> None:
        self._input = input_service
        self._lock = threading.RLock()
        self._entries: dict[int, tuple[KeyRequest, float]] = {}
        self._override_deadline = 0.0
        # 租约归属：外部 OverrideGuard 使用默认空串，人工接管使用 "manual"。
        # 只有归属者能续期/释放/动作，避免两套接管互相抢租约或误释放。
        self._override_owner = ""
        self._paused = False
        self._desired: frozenset[str] = frozenset()

    @property
    def desired_keys(self) -> frozenset[str]:
        with self._lock:
            return self._desired

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def lease_active(self) -> bool:
        with self._lock:
            return self._lease_active(time.monotonic())

    @property
    def override_owner(self) -> str:
        with self._lock:
            return self._override_owner if self._lease_active(time.monotonic()) else ""

    def submit(self, request: KeyRequest, now: float | None = None) -> None:
        if request.priority == EMERGENCY:
            self.emergency_stop()
            return
        moment = time.monotonic() if now is None else now
        with self._lock:
            if self._paused:
                return
            if self._lease_active(moment) and request.priority < OVERRIDE:
                return
            self._entries[request.priority] = (request, moment + max(0.0, request.ttl))

    def clear_priority(self, priority: int) -> None:
        """丢弃指定优先级的残留请求（层交还控制权时调用）。

        Combat/Safety/Event 每帧提交的 KeyRequest 带 ``key_ttl_sec`` 有效期；
        交还 Patrol 后若不清理，旧请求会继续压住 NAV 最多一个 TTL，表现为
        到位/抓绳前停顿 0.2s 才动，或带着上一层的方向键多滑一段。
        """
        with self._lock:
            self._entries.pop(int(priority), None)

    def tick(self, now: float | None = None) -> frozenset[str]:
        """每帧调用：剔除过期请求，合成并差量下发期望键位。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            self._prune(moment)
            desired = frozenset() if self._paused else self._compose(moment)
            self._desired = desired
            self._input.apply(desired)
            return desired

    def acquire_override(
        self, ttl: float, now: float | None = None, *, owner: str = ""
    ) -> None:
        moment = time.monotonic() if now is None else now
        with self._lock:
            self._entries.clear()
            self._override_deadline = moment + max(0.0, ttl)
            self._override_owner = str(owner or "")
            self._desired = frozenset()
            self._input.key_up_all()

    def renew_override(
        self, ttl: float, now: float | None = None, *, owner: str | None = None
    ) -> bool:
        """心跳续期：只在租约仍有效时延长，过期后必须重新 acquire。

        ``owner`` 非空时要求当前租约归属一致，防止被抢占者继续续期。
        """
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            if owner is not None and self._override_owner != str(owner):
                return False
            self._override_deadline = moment + max(0.0, ttl)
            return True

    def override_remaining(self, now: float | None = None) -> float:
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return 0.0
            return max(0.0, self._override_deadline - moment)

    def override_mouse_move(self, dx: int, dy: int, now: float | None = None) -> bool:
        """接管租约内的鼠标通道：仍由仲裁器统一出口，OverrideGuard 不直连 InputService。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._input.mouse_move(int(dx), int(dy))
            return True

    def override_mouse_move_abs(self, x: int, y: int, now: float | None = None) -> bool:
        """接管租约内的绝对定位通道（0~4095 归一化）。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._input.mouse_move_abs(int(x), int(y))
            return True

    def override_mouse_down(self, button: str = "left", now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._input.mouse_down(str(button))
            return True

    def override_mouse_up(self, button: str = "left", now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._input.mouse_up(str(button))
            return True

    def override_wheel(self, steps: int, now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._input.wheel(int(steps))
            return True

    def override_click(
        self, button: str = "left", count: int = 1, now: float | None = None
    ) -> bool:
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._input.click(button, max(1, int(count)))
            return True

    def safety_click_at(
        self, x: int, y: int, button: str = "left", count: int = 1,
        now: float | None = None,
    ) -> bool:
        """安全层内部鼠标点击：绝对定位 + 点击，仍由仲裁器唯一出口。

        外部 OVERRIDE 租约或急停期间直接拒绝，避免和安全停手抢鼠标。
        x/y 为 CH9329 绝对坐标 0~4095。
        """
        moment = time.monotonic() if now is None else now
        with self._lock:
            if self._paused or self._lease_active(moment):
                return False
            self._input.mouse_move_abs(int(x), int(y))
            self._input.click(str(button), max(1, int(count)))
            return True

    def safety_mouse_move_abs(
        self, x: int, y: int, now: float | None = None
    ) -> bool:
        """受保护绝对定位通道（0~4095）：暂停/OVERRIDE 租约期间拒绝。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            if self._paused or self._lease_active(moment):
                return False
            self._input.mouse_move_abs(int(x), int(y))
            return True

    def safety_mouse_down(
        self, button: str = "left", now: float | None = None
    ) -> bool:
        """受保护鼠标按下通道：暂停/OVERRIDE 租约期间拒绝。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            if self._paused or self._lease_active(moment):
                return False
            self._input.mouse_down(str(button))
            return True

    def safety_mouse_up(
        self,
        button: str = "left",
        *,
        force: bool = False,
        now: float | None = None,
    ) -> bool:
        """受保护鼠标抬起通道；force=True 用于中止/急停/接管边界强制防粘键。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not force and (self._paused or self._lease_active(moment)):
                return False
            self._input.mouse_up(str(button))
            return True

    def override_release_all(self, now: float | None = None) -> bool:
        """接管期间的全松：清残留键位但保留租约（release_all 协议命令）。"""
        moment = time.monotonic() if now is None else now
        with self._lock:
            if not self._lease_active(moment):
                return False
            self._entries.clear()
            self._desired = frozenset()
            self._input.key_up_all()
            return True

    def release_override(self, owner: str | None = None) -> None:
        with self._lock:
            if owner is not None and self._override_owner != str(owner):
                # 已被抢占领：不能把别人的租约一起释放掉。
                return
            self._override_deadline = 0.0
            self._override_owner = ""
            self._entries.clear()
            self._desired = frozenset()
            self._input.key_up_all()

    def emergency_stop(self) -> None:
        """特权通道：先立暂停旗，再直连 InputService 全松，最后清空仲裁状态。"""
        self._paused = True
        with self._lock:
            self._entries.clear()
            self._override_deadline = 0.0
            self._override_owner = ""
            self._desired = frozenset()
            self._input.key_up_all()

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._entries.clear()
            self._desired = frozenset()

    def _lease_active(self, now: float) -> bool:
        return self._override_deadline > now

    def _prune(self, now: float) -> None:
        for priority in [key for key, (_, deadline) in self._entries.items() if deadline <= now]:
            del self._entries[priority]
        if self._override_deadline and now >= self._override_deadline:
            self._override_deadline = 0.0
            self._override_owner = ""
            self._entries.clear()

    def _compose(self, now: float) -> frozenset[str]:
        if self._lease_active(now):
            entry = self._entries.get(OVERRIDE)
        else:
            entry = max(self._entries.values(), key=lambda item: item[0].priority, default=None)
        return frozenset(entry[0].keys) if entry else frozenset()
