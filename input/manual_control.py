"""预览页人工接管：把 HUD 的键盘/鼠标事件转成 OVERRIDE 租约内的仲裁请求。

设计边界：

- 所有输入仍经 ``CommandArbiter``；本模块是 UI 侧的薄控制器，不直连
  ``InputService``/CH9329，也不 import perception/planner；
- ``begin`` 申请 OVERRIDE 租约并冻结 bot；``end`` 释放租约并全松；
- 硬暂停（``arbiter.paused``）期间拒绝接管，待命/运行状态允许；
- 键位以 OVERRIDE ``KeyRequest`` 周期刷新，鼠标走仲裁器的绝对/按键通道。
"""

from __future__ import annotations

from contracts import OVERRIDE, KeyRequest


class ManualController:
    """HUD 预览页人工键鼠接管的仲裁器适配层。"""

    def __init__(
        self,
        arbiter,
        *,
        frame_size: tuple[int, int] = (1366, 768),
        screen_size: tuple[int, int] = (1920, 1080),
        frame_origin: tuple[int, int] = (0, 0),
        ttl_sec: float = 1.0,
        key_ttl_sec: float = 0.3,
        geometry_provider=None,
        input_mode_callback=None,
    ) -> None:
        self._arbiter = arbiter
        self._frame_w = max(2, int(frame_size[0]))
        self._frame_h = max(2, int(frame_size[1]))
        self._screen_w = max(2, int(screen_size[0]))
        self._screen_h = max(2, int(screen_size[1]))
        self._origin_x = int(frame_origin[0])
        self._origin_y = int(frame_origin[1])
        self._ttl = max(0.05, float(ttl_sec))
        self._key_ttl = max(0.05, float(key_ttl_sec))
        self._geometry_provider = geometry_provider
        # 单机模式由 runtime 注入：接管期间切到后台窗口消息注入（不依赖前台焦点）。
        self._input_mode_callback = input_mode_callback
        self._background_active = False
        self._active = False
        self._keys: frozenset[str] = frozenset()

    def _notify_input_mode(self, active: bool) -> bool:
        if active == self._background_active:
            return True
        self._background_active = active
        callback = self._input_mode_callback
        if callable(callback):
            try:
                result = callback(bool(active))
            except Exception:
                return True
            # 单机模式回调负责把游戏切回前台；明确返回 False 表示无法进入接管态。
            # 保持 _background_active 已切换，begin() 回滚时会再通知一次 False 做清理。
            if result is False:
                return False
        return True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def lease_active(self) -> bool:
        return self._owns_lease()

    def _owns_lease(self) -> bool:
        """租约是否仍归人工接管所有（被 Gpctrk2 的 start 抢占后必须立即失效）。"""
        return bool(
            self._active
            and self._arbiter.lease_active
            and getattr(self._arbiter, "override_owner", "") == "manual"
        )

    def begin(self) -> tuple[bool, str]:
        """申请 OVERRIDE 租约；返回 (是否成功, 失败原因)。"""
        if bool(getattr(self._arbiter, "paused", False)):
            return False, "急停/暂停中禁止人工接管，请先点“待命”或“恢复运行”"
        if self._arbiter.lease_active:
            # 外部 Gpctrk2 已持有 OVERRIDE 租约：不抢它的租约，避免两套输入打架。
            return False, "外部接管（Gpctrk2）正在进行，请先结束外部接管再人工接管"
        self._arbiter.acquire_override(self._ttl, owner="manual")
        if not self._notify_input_mode(True):
            self._arbiter.release_override("manual")
            self._notify_input_mode(False)
            return False, "无法聚焦游戏窗口，请确认单机游戏窗口已打开且未最小化"
        self._active = True
        self._keys = frozenset()
        self._push_keys()
        return True, ""

    def end(self) -> None:
        if not self._active:
            self._notify_input_mode(False)
            return
        self._active = False
        self._keys = frozenset()
        # 只释放自己的租约：若已被 Gpctrk2 抢占，绝不能误释放对方租约。
        self._arbiter.release_override("manual")
        self._notify_input_mode(False)

    def renew(self) -> bool:
        """HUD 定时器调用：续租 + 刷新当前按键 TTL；租约失效/被抢占返回 False。"""
        if not self._active:
            return False
        if not self._arbiter.renew_override(self._ttl, owner="manual"):
            self._active = False
            self._keys = frozenset()
            self._notify_input_mode(False)
            return False
        self._push_keys()
        return True

    def set_keys(self, keys) -> None:
        self._keys = frozenset(str(key).lower() for key in (keys or ()) if str(key))
        if self._owns_lease():
            self._push_keys()

    def mouse_frame_abs(self, x: float, y: float) -> bool:
        """预览帧坐标 → 副机桌面绝对坐标；与 move_frame_abs 使用同一几何。"""
        if not self._owns_lease():
            return False
        frame_w, frame_h, screen_w, screen_h, origin_x, origin_y = self._mapping_geometry()
        px = max(0, min(frame_w - 1, int(round(float(x)))))
        py = max(0, min(frame_h - 1, int(round(float(y)))))
        screen_x = max(0, min(screen_w - 1, origin_x + px))
        screen_y = max(0, min(screen_h - 1, origin_y + py))
        abs_x = int(round(screen_x / (screen_w - 1) * 4095))
        abs_y = int(round(screen_y / (screen_h - 1) * 4095))
        return bool(self._arbiter.override_mouse_move_abs(abs_x, abs_y))

    def _mapping_geometry(self) -> tuple[int, int, int, int, int, int]:
        """优先读取采集源实时几何（窗口自动定位后可动态变化），失败回退构造参数。"""
        provider = self._geometry_provider
        if callable(provider):
            try:
                info = provider()
            except Exception:
                info = None
            if isinstance(info, dict):
                origin = info.get("frame_origin") or info.get("origin")
                frame = info.get("frame_size")
                screen = info.get("screen_size")
                try:
                    if origin is not None and len(origin) >= 2:
                        self._origin_x, self._origin_y = int(origin[0]), int(origin[1])
                    if frame is not None and len(frame) >= 2:
                        self._frame_w = max(2, int(frame[0]))
                        self._frame_h = max(2, int(frame[1]))
                    if screen is not None and len(screen) >= 2:
                        self._screen_w = max(2, int(screen[0]))
                        self._screen_h = max(2, int(screen[1]))
                except (TypeError, ValueError):
                    pass
        return (
            self._frame_w,
            self._frame_h,
            self._screen_w,
            self._screen_h,
            self._origin_x,
            self._origin_y,
        )

    def mouse_down(self, button: str = "left") -> bool:
        return bool(self._owns_lease() and self._arbiter.override_mouse_down(str(button)))

    def mouse_up(self, button: str = "left") -> bool:
        return bool(self._owns_lease() and self._arbiter.override_mouse_up(str(button)))

    def click(self, button: str = "left", count: int = 1) -> bool:
        return bool(self._owns_lease() and self._arbiter.override_click(str(button), int(count)))

    def wheel(self, steps: int) -> bool:
        return bool(self._owns_lease() and self._arbiter.override_wheel(int(steps)))

    def _push_keys(self) -> None:
        if not self._owns_lease():
            return
        self._arbiter.submit(
            KeyRequest(keys=tuple(sorted(self._keys)), priority=OVERRIDE, ttl=self._key_ttl)
        )
