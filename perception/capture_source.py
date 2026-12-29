"""第 1 层统一采集接口：只取帧 + 打单调时间戳，不做任何业务决策。

契约（T2.1）：
- ``get_frame() -> (frame, ts)``；``ts`` 必须是取帧瞬间的 ``time.perf_counter()``；
- 采集卡 / 共享内存 / WGC 都实现本接口，下游只认 ``CaptureSource``；
- 视觉线程禁 sleep：无新帧时阻塞在帧事件上，由采集侧唤醒。

WGC 实现直接复用 vendor 源码基线 ``src/vision/capture.py`` 的捕获链路，
只做适配，不改写源码（源码内部命名不进入本工程契约）。
"""

from __future__ import annotations

import json
import threading
import time

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from logbus import get_bus
from perception.window_locator import WindowLocator

PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "capture_profile.json"
_LOG = get_bus()

_BACKEND_FLAGS = {"msmf": "CAP_MSMF", "dshow": "CAP_DSHOW"}
# 实测（C1-1 USB3 Video，1920x1080@60 YUY2）两个后端各有一处缺陷：
# - DSHOW：read() 会周期性超时 1000ms 并输出**全黑帧**（用户看到的预览闪黑）；
# - MSMF ：不出黑帧，但设备会短暂断流，连续读失败后整条采集线程退出（更糟）。
# 因此默认 dshow，并由 HUD 侧对黑帧做「保持上一张有效画面」兜底；
# 若某台机器上 MSMF 更稳，改 capture_profile.json 的 backend 即可切换。


def load_capture_profile(path: Path | str | None = None) -> dict:
    """读取采集配置（后端、设备、协商分辨率、游戏客户区 ROI）。"""
    target = Path(path) if path is not None else PROFILE_PATH
    data = json.loads(target.read_text(encoding="utf8"))
    roi = data.get("roi")
    if roi is not None:
        if len(roi) != 4:
            raise ValueError(f"capture_profile.roi 应为 [x, y, w, h]: {roi}")
        roi = tuple(int(value) for value in roi)
    window_size = data.get("window_size")
    if window_size is not None:
        if len(window_size) != 2:
            raise ValueError(f"capture_profile.window_size 应为 [w, h]: {window_size}")
        window_size = (int(window_size[0]), int(window_size[1]))
    backend = str(data.get("backend", "msmf")).lower()
    if backend not in _BACKEND_FLAGS:
        raise ValueError(f"capture_profile.backend 只能是 {sorted(_BACKEND_FLAGS)}: {backend}")
    return {
        "device_index": int(data.get("device_index", 0)),
        "backend": backend,
        "width": int(data.get("width", 1920)),
        "height": int(data.get("height", 1080)),
        "fps": float(data.get("fps", 60.0)),
        "roi": roi,
        # 采集卡全屏信号里自动定位 1366×768 游戏客户区；旧位置 roi 仅作检测未锁定时的兜底。
        "auto_detect_window": bool(data.get("auto_detect_window", False)),
        "window_size": window_size,
        "detect_min_score": float(data.get("detect_min_score", 0.55)),
        "detect_min_peak": float(data.get("detect_min_peak", 0.08)),
        "detect_min_margin": float(data.get("detect_min_margin", 0.06)),
        "geometry_retry_attempts": max(1, int(data.get("geometry_retry_attempts", 4))),
        "geometry_retry_interval_sec": max(
            0.0, float(data.get("geometry_retry_interval_sec", 0.2))
        ),
    }


class CaptureSource(ABC):
    """统一采集接口。同一实现返回的 ts 必须全局唯一且单调递增。"""

    @abstractmethod
    def get_frame(self) -> tuple[np.ndarray, float] | None:
        """阻塞等待下一帧，返回 ``(frame, ts)``；关闭后返回 ``None``。

        实现不得用 sleep 轮询：没有新帧时应阻塞在事件/队列上。
        """

    @abstractmethod
    def close(self) -> None:
        """幂等关闭：唤醒阻塞中的 ``get_frame`` 并释放底层资源。"""

    @property
    def obs_lag(self) -> float:
        """最近一帧从采集侧发布到消费侧取到的间隔（秒）；无样本为 0.0。"""
        return 0.0

    @property
    def backend(self) -> str:
        """当前实际生效的采集后端名称，供 HUD 与排障显示。"""
        return "unknown"


def wait_for_window_geometry(window_mgr, attempts: int = 4, interval_sec: float = 0.2) -> dict | None:
    """启动时有限次轮询游戏窗口客户区几何，避免 WGC 首帧因窗口尚未就绪直接降级 GDI。"""
    count = max(1, int(attempts))
    interval = max(0.0, float(interval_sec))
    rect = None
    for index in range(count):
        try:
            if not getattr(window_mgr, "hwnd", 0):
                window_mgr.find_game_window()
            rect = window_mgr.get_client_rect()
        except Exception:
            rect = None
        if (
            isinstance(rect, dict)
            and int(rect.get("width", 0) or 0) > 0
            and int(rect.get("height", 0) or 0) > 0
        ):
            return rect
        if index + 1 < count and interval > 0.0:
            threading.Event().wait(interval)
    return None


def resolve_single_window_handle(
    process_name: str,
    window_title: str,
    expected_size: tuple[int, int] | None = None,
) -> int | None:
    """按进程名优先解析单机游戏窗口句柄，避免被 IDE 等含“冒险岛”标题的窗口抢匹配。

    vendor 的 ``WindowManager.find_game_window`` 按 EnumWindows 顺序“先到先得”，
    当 IDE 窗口标题里带“冒险岛”且排在前面时会误选整屏窗口导致客户区尺寸校验失败。
    这里由项目侧先精确按进程名（如 BeiDou.exe）与期望客户区尺寸挑选句柄，
    再交给 ``select_window`` 绑定；找不到时返回 None 回退旧逻辑。
    """
    import ctypes
    import ctypes.wintypes as wt

    try:
        import psutil
    except Exception:  # pragma: no cover - psutil 缺失时退化为标题/尺寸匹配
        psutil = None

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    target_proc = (process_name or "").strip().lower()
    target_title = (window_title or "").strip()
    want = (
        (int(expected_size[0]), int(expected_size[1]))
        if expected_size is not None
        else None
    )
    found = {"hwnd": 0, "best": 3}

    WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def _cb(hwnd, lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        title_len = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(max(1, title_len + 1))
        if title_len > 0:
            user32.GetWindowTextW(hwnd, buf, title_len + 1)
        title = buf.value.strip()
        pid = wt.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        pname = ""
        if psutil is not None:
            try:
                pname = psutil.Process(int(pid.value)).name().lower()
            except Exception:
                pname = ""
        rect = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        size_ok = want is None or (width, height) == want
        proc_ok = bool(target_proc) and pname == target_proc
        proc_loose = bool(target_proc) and target_proc in pname
        title_ok = bool(target_title) and title == target_title
        rank = 3
        if proc_ok and size_ok:
            rank = 0
        elif proc_ok:
            rank = 1
        elif title_ok and size_ok:
            rank = 2
        elif proc_loose and size_ok:
            rank = 2
        if rank < found["best"]:
            found["best"] = rank
            found["hwnd"] = int(hwnd)
            if rank == 0:
                return False
        return True

    try:
        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:
        return None
    return found["hwnd"] or None


class WGCCaptureSource(CaptureSource):
    """单机窗口采集：包装 vendor 的 ``ScreenCapture``（客户区裁剪，WGC 不可用时回退 GDI）。

    与双机采集卡保持同一逻辑帧空间：只取游戏客户区、不带标题栏/桌面边缘；
    ``expected_size`` 用于严格校验客户区尺寸（默认来自 capture_profile.window_size 1366×768），
    不匹配时拒绝继续出帧，避免模板坐标/比例尺在单机模式下悄悄偏移。
    """

    def __init__(
        self,
        window_title: str = "冒险岛怀旧服",
        max_fps: float = 60.0,
        *,
        process_name: str = "Maplestory_Classic.exe",
        window_handle: int | None = None,
        expected_size: tuple[int, int] | None = None,
    ) -> None:
        from vendor import ensure_paths

        ensure_paths()
        from src.core.window import WindowManager
        from src.vision.capture import ScreenCapture

        self._max_fps = float(max_fps)
        self._expected_size = (
            (int(expected_size[0]), int(expected_size[1])) if expected_size else None
        )
        self._size_error = ""
        self._window_mgr = WindowManager(
            target_process_name=process_name or "Maplestory_Classic.exe",
            target_window_title=window_title,
        )
        if window_handle:
            self._window_mgr.select_window(int(window_handle))
        else:
            # 启动即尝试绑定一次窗口：焦点守卫/鼠标映射需要 hwnd，找不到时由 require_target 兜底拒绝注入。
            try:
                self._window_mgr.find_game_window()
            except Exception:
                pass
        # 启动首次取窗口几何：有限次短重试等待窗口完成创建/还原，仍失败则明确记录原因。
        profile: dict = {}
        try:
            profile = load_capture_profile()
        except Exception:
            profile = {}
        attempts = int(profile.get("geometry_retry_attempts", 4))
        interval = float(profile.get("geometry_retry_interval_sec", 0.2))
        geometry = wait_for_window_geometry(self._window_mgr, attempts, interval)
        if geometry is None:
            message = (
                f"启动取游戏窗口几何失败：已重试 {attempts} 次（间隔 {interval:g}s），"
                "窗口可能尚未就绪/最小化或客户区尺寸为 0"
            )
            _LOG.warn("capture", message)
            print(f"[warn] {message}")
        self._capture = ScreenCapture(
            window_mgr=self._window_mgr,
            use_async_thread=True,
            prefer_wgc=True,
            max_fps=max_fps,
        )
        self._frame_event = threading.Event()
        self._capture.set_timing_callback(self._on_frame_published)
        self._last_seq = -1
        self._last_obs_lag = 0.0
        self._closed = False
        self._close_lock = threading.Lock()

    def _on_frame_published(
        self, backend: str, acquire_ms: float, publish_ms: float, cycle_ms: float
    ) -> None:
        # 采集线程只置位事件，颜色转换与取帧解耦，避免拖慢发布节奏。
        self._frame_event.set()

    def get_frame(self) -> tuple[np.ndarray, float] | None:
        while not self._closed:
            self._frame_event.wait()
            self._frame_event.clear()
            if self._closed:
                return None
            frame = self._capture.capture_frame(copy=False, include_overlay=False)
            ts = time.perf_counter()
            if frame is None:
                continue
            seq = int(self._capture.frame_seq)
            if seq == self._last_seq:
                # 事件被重复置位时没有新帧，继续阻塞等待，不做忙等。
                continue
            metadata = self._capture.frame_metadata(frame)
            self._last_obs_lag = max(0.0, ts - metadata[1]) if metadata else 0.0
            self._last_seq = seq
            if self._expected_size is not None:
                height, width = int(frame.shape[0]), int(frame.shape[1])
                if (width, height) != self._expected_size:
                    expected_w, expected_h = self._expected_size
                    message = (
                        f"单机游戏窗口客户区尺寸不匹配: 实际 {width}x{height}，"
                        f"要求 {expected_w}x{expected_h}（与双机 ROI 保持一致，避免坐标/模板偏移）；"
                        "请把游戏窗口调成该客户区尺寸后重启或重新选择窗口"
                    )
                    self._size_error = message
                    _LOG.error("capture", message)
                    print(f"[error] {message}")
                    raise RuntimeError(message)
            # 采集侧复用最新帧引用，消费侧持有独立副本；ts 在拷贝前取。
            return frame.copy(), ts
        return None

    @property
    def obs_lag(self) -> float:
        return self._last_obs_lag

    @property
    def backend(self) -> str:
        return f"wgc:{getattr(self._capture, 'backend', 'unknown')}"

    @property
    def window_handle(self) -> int:
        hwnd = getattr(self._window_mgr, "hwnd", 0)
        return int(hwnd) if hwnd else 0

    @property
    def expected_size(self) -> tuple[int, int] | None:
        return self._expected_size

    @property
    def frame_size(self) -> tuple[int, int] | None:
        rect = self._client_rect()
        if rect is not None:
            return int(rect["width"]), int(rect["height"])
        return self._expected_size

    @property
    def capture_fps(self) -> float:
        return self._max_fps

    def negotiate_note(self) -> str:
        size = self.frame_size or (0, 0)
        return f"wgc:{getattr(self._capture, 'backend', 'unknown')} {size[0]}x{size[1]}@{self._max_fps:g}"

    def _client_rect(self) -> dict | None:
        try:
            rect = self._window_mgr.get_client_rect()
        except Exception:
            return None
        return rect if isinstance(rect, dict) and rect.get("width") and rect.get("height") else None

    def geometry(self) -> dict:
        """单机采集几何：逻辑帧=客户区，frame_origin=(0,0)，供人工接管/绝对鼠标映射。"""
        rect = self._client_rect()
        hwnd = self.window_handle
        if rect is not None:
            left, top = int(rect["left"]), int(rect["top"])
            width, height = int(rect["width"]), int(rect["height"])
        elif self._expected_size is not None:
            left, top = 0, 0
            width, height = self._expected_size
        else:
            left, top, width, height = 0, 0, 0, 0
        return {
            "screen_size": (width, height),
            "frame_size": (width, height),
            "frame_origin": (0, 0),
            "roi": (0, 0, width, height),
            "auto_detect": False,
            "locked": bool(hwnd and rect is not None),
            "window_score": 1.0 if hwnd and rect is not None else 0.0,
            "window_state": {
                "window_handle": hwnd,
                "client_screen_rect": (
                    {"left": left, "top": top, "width": width, "height": height}
                    if rect is not None
                    else None
                ),
                "expected_size": list(self._expected_size) if self._expected_size else None,
                "size_error": self._size_error,
            },
            "window_handle": hwnd,
            "backend": self.backend,
        }

    @property
    def last_capture_error(self) -> str:
        return self._size_error or str(getattr(self._capture, "last_capture_error", ""))

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._frame_event.set()
            try:
                self._capture.release()
            finally:
                self._frame_event.set()


class CaptureCardSource(CaptureSource):
    """采集卡（UVC）实现：副机画面经采集卡进入本机。

    ``roi`` 用于从整屏信号中裁出游戏客户区（副机游戏窗口化时必填）；
    传 ``None`` 则原样返回整帧。采集卡链路无法测得发布时刻，
    ``obs_lag`` 恒为 0.0，由 T2.4 的延迟标定统一补偿。

    后端选择：``backend`` 默认 MSMF，打不开时自动回退另一个后端；
    ``device_index`` 打不开时自动扫描 0~3 —— 换 USB 口后 Windows 枚举顺序会变
    （实测采集卡在 DSHOW 下从 index 1 变成 0），写死索引会静默打开错误设备。
    实际生效的后端与索引见 :attr:`backend` / :attr:`device_index`。
    """

    @classmethod
    def from_profile(
        cls, path: Path | str | None = None, **overrides
    ) -> "CaptureCardSource":
        """按 ``config/capture_profile.json`` 构造；关键字参数可覆盖单项配置。"""
        profile = load_capture_profile(path)
        profile.update(overrides)
        return cls(**profile)

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1920,
        height: int = 1080,
        fps: float = 60.0,
        roi: tuple[int, int, int, int] | None = None,
        backend: str = "msmf",
        auto_detect_window: bool = False,
        window_size: tuple[int, int] | None = None,
        detect_min_score: float = 0.55,
        detect_min_peak: float = 0.08,
        detect_min_margin: float = 0.06,
    ) -> None:
        import cv2
        self._cv2 = cv2
        self._closed = False
        self._roi = roi
        self._failures = 0
        # 采集卡偶发读失败（设备重协商/瞬断）常见，30 帧太浅：连续约 2s 读不到
        # 才判定设备失效。否则一次抖动就让泵线程收工，整轮变成 0 帧。
        self._fail_limit = 120
        self._backend_name = ""
        self._device_index = int(device_index)
        self._cap = self._open(int(device_index), str(backend).lower())
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        self._cap.set(cv2.CAP_PROP_FPS, float(fps))
        # 只有 DSHOW 认这个属性（MSMF 下设最小缓冲反而更容易丢帧/长阻塞，实测）。
        if self._backend_name == "dshow":
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame_size = (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._negotiated_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if roi is not None:
            x, y, w, h = roi
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > self._frame_size[0] or y + h > self._frame_size[1]:
                self._cap.release()
                raise ValueError(f"roi={roi} 超出采集尺寸 {self._frame_size}")
        self._geometry_lock = threading.Lock()
        self._auto_detect = bool(auto_detect_window)
        self._window_locked = False
        self._detected_roi: tuple[int, int, int, int] | None = None
        self._window_state: dict = {}
        self._locator: WindowLocator | None = None
        self._last_detect_warn = 0.0
        if self._auto_detect:
            if window_size is not None:
                target = (int(window_size[0]), int(window_size[1]))
            elif roi is not None:
                target = (int(roi[2]), int(roi[3]))
            else:
                target = (1366, 768)
            if (
                target[0] <= 0
                or target[1] <= 0
                or target[0] > self._frame_size[0]
                or target[1] > self._frame_size[1]
            ):
                self._cap.release()
                raise ValueError(f"window_size={target} 超出采集尺寸 {self._frame_size}")
            self._window_size = target
            self._locator = WindowLocator(
                target[0],
                target[1],
                min_score=float(detect_min_score),
                min_peak=float(detect_min_peak),
                min_margin=float(detect_min_margin),
            )
        else:
            self._window_size = None

    def _open(self, index: int, backend: str):
        """按「配置后端 → 回退后端」× 「配置索引 → 0~3」顺序打开，返回可用句柄。"""
        cv2 = self._cv2
        order = [backend] + [name for name in _BACKEND_FLAGS if name != backend]
        # 配置索引优先；其余索引顺带兜底（换口后枚举顺序会变）。
        indexes = [int(index)] + [i for i in range(4) if i != int(index)]
        attempted: list[str] = []
        for name in order:
            flag = getattr(cv2, _BACKEND_FLAGS[name])
            for candidate in indexes:
                attempted.append(f"{name}#{candidate}")
                cap = cv2.VideoCapture(candidate, flag)
                if cap.isOpened():
                    self._backend_name = name
                    self._device_index = candidate
                    return cap
                cap.release()
        raise RuntimeError(f"采集卡打开失败，已尝试: {', '.join(attempted)}")

    def get_frame(self) -> tuple[np.ndarray, float] | None:
        # cv2.read() 内部阻塞到下一帧，天然满足「视觉线程禁 sleep」。
        while not self._closed:
            ok, frame = self._cap.read()
            ts = time.perf_counter()
            if self._closed:
                # 关闭时 read 可能刚返回一帧迟到的画面，直接丢弃。
                return None
            if ok and frame is not None:
                self._failures = 0
                if self._locator is not None:
                    self._update_window_location(frame)
                roi = self._effective_roi()
                if roi is not None:
                    x, y, w, h = roi
                    frame = frame[y : y + h, x : x + w]
                return frame, ts
            self._failures += 1
            if self._failures >= self._fail_limit:
                # 拔线/设备失效：有限次重试后按关闭处理，避免空转。
                return None
        return None

    # ---- 游戏窗口自动定位（方案 A 坐标几何） -----------------------------

    def _update_window_location(self, frame: np.ndarray) -> None:
        """在采集线程内更新自动窗口位置；仅记录日志，不阻塞取帧。"""
        locator = self._locator
        if locator is None:
            return
        state = locator.update(frame)
        rect = state.get("rect")
        locked = bool(state.get("locked"))
        score = float(state.get("score", 0.0) or 0.0)
        with self._geometry_lock:
            if locked and rect is not None:
                self._detected_roi = tuple(int(v) for v in rect)
            self._window_locked = locked
            self._window_state = dict(state)
        if state.get("just_lost"):
            _LOG.warn(
                "capture",
                "游戏窗口位置校验失败，开始重新定位（期间沿用上一次位置）",
            )
            print("[warn] 游戏窗口位置校验失败，开始重新定位（期间沿用上一次位置）")
        if state.get("just_locked") and rect is not None:
            x, y, w, h = (int(v) for v in rect)
            message = (
                f"自动定位游戏窗口: origin=({x},{y}) size={w}x{h} "
                f"score={score:.3f}（采集={self._frame_size[0]}x{self._frame_size[1]}）"
            )
            _LOG.info("capture", message)
            print(f"[run] {message}")
        elif not locked and state.get("error"):
            now = time.monotonic()
            with self._geometry_lock:
                should_warn = now - self._last_detect_warn >= 5.0
                if should_warn:
                    self._last_detect_warn = now
            if should_warn:
                fallback = self._roi
                _LOG.warn(
                    "capture",
                    f"游戏窗口自动定位未命中（{state.get('error')}），"
                    f"暂用兜底 ROI={fallback} 继续尝试",
                )

    def _effective_roi(self) -> tuple[int, int, int, int] | None:
        with self._geometry_lock:
            if self._window_locked and self._detected_roi is not None:
                return self._detected_roi
        return self._roi

    def geometry(self) -> dict:
        """当前采集几何快照（供方案 A / 人工接管 / 安全点击动态映射使用）。"""
        with self._geometry_lock:
            locked = bool(self._window_locked)
            detected = self._detected_roi
            state = dict(self._window_state)
        roi = detected if (locked and detected is not None) else self._roi
        if roi is None:
            roi = (0, 0, self._frame_size[0], self._frame_size[1])
        x, y, w, h = (int(v) for v in roi)
        return {
            "screen_size": (self._frame_size[0], self._frame_size[1]),
            "frame_size": (w, h),
            "frame_origin": (x, y),
            "roi": (x, y, w, h),
            "auto_detect": bool(self._auto_detect),
            "locked": locked,
            "window_score": round(float(state.get("score", 0.0) or 0.0), 3),
            "window_state": state,
        }

    @property
    def backend(self) -> str:
        """实际生效的后端与设备索引，例如 ``card:MSMF#0``。"""
        return f"card:{self._backend_name.upper()}#{self._device_index}"

    @property
    def device_index(self) -> int:
        """实际打开成功的设备索引（可能与配置值不同，换口后枚举顺序会变）。"""
        return self._device_index

    @property
    def frame_size(self) -> tuple[int, int]:
        """采集设备协商到的实际分辨率 (width, height)。"""
        return self._frame_size

    @property
    def capture_fps(self) -> float:
        return float(self._cap.get(self._cv2.CAP_PROP_FPS))

    def negotiate_note(self) -> str:
        """一行启动自检信息：后端#索引、协商分辨率与帧率。"""
        width, height = self._frame_size
        return (
            f"{self._backend_name}#{self._device_index} "
            f"{width}x{height}@{self._negotiated_fps:.0f}"
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cap.release()
