"""第 1 层采集旁路输出（T7.1）：LKVM v1 共享内存帧发布器。

协议与 ``shm_minimal_demo_shared``（AGENT_SHM_GUIDE）严格对齐：

- 64 字节头 ``struct.Struct("<4sIIIIIIIQQI12x")``：
  ``magic=b"LKVM" / version=1 / slot_size / active_slot / width / height /
  fmt_code=1(BGR) / data_len / seq / timestamp_ns / writer_pid / 12B 保留``；
- 段总大小 ``64 + 2 * slot_size``，双槽交替：先写非活跃槽像素，再切换头
  发布 ``active_slot`` 与 ``seq``，读取侧可据此做无锁防撕裂读取；
- 优雅退出前把 ``writer_pid`` 写 0，再 close/unlink（Windows 上最后一个句柄
  关闭即销毁命名段）。

为什么发布「原始干净 BGR」：

- 本旁路挂在 ``PerceptionEngine.process_frame`` 的**最前面**，拿到的就是采集侧
  原图（ROI 裁切后），尚未经过 YOLO 类别排除、MOT/融合、HUD 叠加或任何涂灰屏蔽；
- 写入分辨率即采集帧分辨率，不缩放、不 letterbox、不补边，与 OverrideGuard
  控鼠坐标空间一致。

为什么不在采集线程里直接拷贝：

- ``submit`` 只保存最新帧引用并唤醒独立写线程，内存拷贝发生在写线程内；
  新帧覆盖旧帧（latest-wins），宁可丢中间帧，也不拖慢 60Hz 取帧泵与
  StateEstimator/Navigator；
- 发布行为与 runtime 的暂停/接管状态完全无关：只要采集还在出帧就持续发布，
  避免 UnifiedMonitor 因「共享内存断流」释放控鼠。
"""

from __future__ import annotations

import json
import os
import re
import struct
import threading
import time

from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "shm_profile.json"

# 协议命名规则：禁止 Global\ 前缀，只允许会话内可见的裸名字。
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")
_SLOT_ALIGN = 4096


def load_shm_profile(path: Path | str | None = None) -> dict:
    """读取 ``config/shm_profile.json``；字段非法直接报错，不静默兜底。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    name = str(data.get("name", "LocalKVM_Frame_v1")).strip()
    if not _NAME_PATTERN.match(name):
        raise ValueError(f"shm_profile.name 非法（需匹配 {_NAME_PATTERN.pattern}）: {name!r}")
    profile = {
        "enabled": bool(data.get("enabled", True)),
        "name": name,
        "max_width": int(data.get("max_width", 1920)),
        "max_height": int(data.get("max_height", 1080)),
        "max_bpp": int(data.get("max_bpp", 3)),
        "publish_fps": float(data.get("publish_fps", 30.0)),
    }
    LkvmShmWriter.validate_allocation(
        profile["max_width"], profile["max_height"], profile["max_bpp"]
    )
    if profile["publish_fps"] < 0.0:
        raise ValueError(f"shm_profile.publish_fps 不能为负: {profile['publish_fps']}")
    return profile


def _align_slot(raw: int) -> int:
    return max(LkvmShmWriter.MIN_SLOT_SIZE, ((int(raw) + _SLOT_ALIGN - 1) // _SLOT_ALIGN) * _SLOT_ALIGN)


def _pid_alive(pid: int) -> bool:
    """判断 PID 是否仍存活，仅用于区分「活写入者占用」与崩溃残留。"""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # 必须显式声明 64 位 HANDLE 原型，否则默认 c_int 会截断句柄。
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.GetExitCodeProcess.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        )
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, int(pid)
        )
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


class LkvmShmWriter:
    """LKVM v1 双缓冲共享内存写入器（同步接口，由写线程串行调用）。"""

    SHM_MAGIC = b"LKVM"
    SHM_VERSION = 1
    HEADER_SIZE = 64
    HEADER_STRUCT = struct.Struct("<4sIIIIIIIQQI12x")

    FMT_BGR = 1

    MIN_SLOT_SIZE = 6144
    MAX_SLOT_SIZE = 64 * 1024 * 1024
    MIN_DIM = 64
    MAX_WIDTH = 4096
    MAX_HEIGHT = 2160

    def __init__(
        self,
        name: str = "LocalKVM_Frame_v1",
        max_width: int = 1920,
        max_height: int = 1080,
        max_bpp: int = 3,
    ) -> None:
        self.name = str(name).strip()
        if not _NAME_PATTERN.match(self.name):
            raise ValueError(f"共享内存名非法（需匹配 {_NAME_PATTERN.pattern}）: {self.name!r}")
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.max_bpp = int(max_bpp)
        self.slot_size = self.validate_allocation(
            self.max_width, self.max_height, self.max_bpp
        )
        self.total_size = self.HEADER_SIZE + 2 * self.slot_size
        self.pid = os.getpid()
        self.seq = 0
        self.active_slot = 1  # 首帧写入 slot 0
        self.closed = False

        self._shm: SharedMemory | None = self._create_mapping()
        self._write_header(
            slot=0, w=0, h=0, fmt_code=self.FMT_BGR, data_len=0, seq=0, ts_ns=0, pid=self.pid
        )

    # ---- 校验与建段 -----------------------------------------------------

    @classmethod
    def validate_allocation(cls, max_width: int, max_height: int, max_bpp: int) -> int:
        """校验分配尺寸并返回对齐后的单槽字节数（6144 ~ 64 MiB）。"""
        width, height, bpp = int(max_width), int(max_height), int(max_bpp)
        if not (cls.MIN_DIM <= width <= cls.MAX_WIDTH):
            raise ValueError(f"max_width 超出协议范围 {cls.MIN_DIM}~{cls.MAX_WIDTH}: {width}")
        if not (cls.MIN_DIM <= height <= cls.MAX_HEIGHT):
            raise ValueError(f"max_height 超出协议范围 {cls.MIN_DIM}~{cls.MAX_HEIGHT}: {height}")
        if not (1 <= bpp <= 4):
            raise ValueError(f"max_bpp 只支持 1~4: {bpp}")
        slot_size = _align_slot(width * height * bpp)
        if not (cls.MIN_SLOT_SIZE <= slot_size <= cls.MAX_SLOT_SIZE):
            raise ValueError(f"slot_size 超出协议范围 {cls.MIN_SLOT_SIZE}~{cls.MAX_SLOT_SIZE}: {slot_size}")
        return slot_size

    def _existing_writer_pid(self) -> int | None:
        """读取同名段的 writer_pid；段不存在返回 None，头非法按崩溃残留（0）。"""
        try:
            existing = SharedMemory(name=self.name, create=False)
        except FileNotFoundError:
            return None
        except OSError as exc:
            # 存在但无权限（完整性级别不一致）：按残留处理，让重建给出明确错误。
            return 0 if getattr(exc, "winerror", None) == 5 else None
        try:
            raw = bytes(existing.buf[: self.HEADER_SIZE])
        except (ValueError, TypeError, BufferError):
            raw = b""
        finally:
            try:
                existing.close()
            except OSError:
                pass
            try:
                existing.unlink()
            except OSError:
                pass
        if len(raw) != self.HEADER_SIZE:
            return 0
        fields = self.HEADER_STRUCT.unpack(raw)
        if fields[0] != self.SHM_MAGIC or int(fields[1]) != self.SHM_VERSION:
            return 0
        return int(fields[10])

    def _create_mapping(self) -> SharedMemory:
        try:
            return SharedMemory(name=self.name, create=True, size=self.total_size)
        except FileExistsError:
            pid = self._existing_writer_pid()
            if pid is not None and pid != self.pid and _pid_alive(pid):
                raise RuntimeError(
                    f"共享内存 {self.name!r} 正被 pid={pid} 占用，本进程不改写他人写入端"
                )
            # 启动时同名残留（上次崩溃/未清理）：释放后按协议重建。
        try:
            return SharedMemory(name=self.name, create=True, size=self.total_size)
        except FileExistsError as exc:
            raise RuntimeError(
                f"共享内存 {self.name!r} 仍有其它进程句柄占用，无法重建；先关闭读取端再启动"
            ) from exc

    # ---- 发布 -----------------------------------------------------------

    def _write_header(
        self,
        slot: int,
        w: int,
        h: int,
        fmt_code: int,
        data_len: int,
        seq: int,
        ts_ns: int,
        pid: int,
    ) -> None:
        shm = self._shm
        if shm is None:
            raise RuntimeError("Writer is closed")
        shm.buf[: self.HEADER_SIZE] = self.HEADER_STRUCT.pack(
            self.SHM_MAGIC,
            self.SHM_VERSION,
            self.slot_size,
            int(slot),
            int(w),
            int(h),
            int(fmt_code),
            int(data_len),
            int(seq),
            int(ts_ns),
            int(pid),
        )

    def publish_bgr(self, frame: np.ndarray) -> int:
        """发布一帧 BGR：先写非活跃槽像素，再切头（active_slot/seq/时间戳）。"""
        if self._shm is None:
            raise RuntimeError("Writer is closed")
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) BGR array, got {None if frame is None else frame.shape}")
        if frame.dtype != np.uint8 or not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame, dtype=np.uint8)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if not (self.MIN_DIM <= width <= self.MAX_WIDTH):
            raise ValueError(f"帧宽超出协议范围 {self.MIN_DIM}~{self.MAX_WIDTH}: {width}")
        if not (self.MIN_DIM <= height <= self.MAX_HEIGHT):
            raise ValueError(f"帧高超出协议范围 {self.MIN_DIM}~{self.MAX_HEIGHT}: {height}")
        data_len = width * height * 3
        if data_len > self.slot_size:
            raise ValueError(
                f"帧 {width}x{height} 需 {data_len} 字节，超出槽容量 {self.slot_size}；"
                "请调大 shm_profile 的 max_width/max_height"
            )

        # 1. 先写非活跃槽，活跃槽继续对外提供上一帧完整画面。
        next_slot = 0 if self.seq == 0 else (1 - self.active_slot)
        offset = self.HEADER_SIZE + next_slot * self.slot_size
        self._shm.buf[offset : offset + data_len] = frame.data.cast("B")

        # 2. 像素写完后再切头发布；Python 侧无法插原子屏障，但写序保序且读取侧
        #    有单帧/双帧头复核（H1/H2 对比），足以避免撕裂。
        self.seq += 1
        self.active_slot = next_slot
        self._write_header(
            slot=next_slot,
            w=width,
            h=height,
            fmt_code=self.FMT_BGR,
            data_len=data_len,
            seq=self.seq,
            ts_ns=time.perf_counter_ns(),
            pid=self.pid,
        )
        return self.seq

    def close(self) -> None:
        """优雅退出：先把 writer_pid 写 0，再释放句柄并 unlink（幂等）。"""
        if self.closed:
            return
        self.closed = True
        shm = self._shm
        self._shm = None
        if shm is None:
            return
        try:
            shm.buf[: self.HEADER_SIZE] = self.HEADER_STRUCT.pack(
                self.SHM_MAGIC,
                self.SHM_VERSION,
                self.slot_size,
                self.active_slot,
                0,
                0,
                self.FMT_BGR,
                0,
                self.seq,
                time.perf_counter_ns(),
                0,
            )
        except (ValueError, TypeError, BufferError):
            pass
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except (FileNotFoundError, OSError):
                pass


class ShmFramePublisher:
    """采集帧 → LKVM 共享内存的异步旁路（latest-wins，绝不阻塞采集线程）。

    ``writer`` 可注入（单测用假写入器），缺省按 profile 懒创建真实
    :class:`LkvmShmWriter`；建段失败只记录 :attr:`last_error`，不影响主链路。
    """

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        writer: Any = None,
        clock=time.perf_counter,
    ) -> None:
        self._profile = dict(profile) if profile is not None else load_shm_profile(profile_path)
        self._writer = writer
        self._configured = bool(writer is not None or self._profile.get("enabled", True))
        self._fps = max(0.0, float(self._profile.get("publish_fps", 0.0)))
        self._clock = clock
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._last_publish = 0.0
        self.publishes = 0
        self.skipped = 0
        self.last_error = ""

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        """配置是否启用（不代表建段成功，后者看 ``state()['active']``）。"""
        return self._configured

    @property
    def name(self) -> str:
        return str(self._profile.get("name", "LocalKVM_Frame_v1"))

    def state(self) -> dict:
        writer = self._writer
        closed = writer is None or bool(getattr(writer, "closed", False))
        return {
            "enabled": self._configured,
            "active": bool(self._thread is not None and self._thread.is_alive()),
            "name": self.name,
            "pid": 0 if closed else int(getattr(writer, "pid", 0)),
            "slot_size": 0 if writer is None else int(getattr(writer, "slot_size", 0)),
            "publishes": int(self.publishes),
            "skipped": int(self.skipped),
            "seq": 0 if writer is None else int(getattr(writer, "seq", 0)),
            "target_fps": self._fps,
            "last_error": self.last_error,
        }

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> bool:
        """建段并启动写线程；失败只记录，不抛异常（可选旁路优雅降级）。"""
        if not self._configured or self._closed:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        if self._writer is None:
            try:
                self._writer = LkvmShmWriter(
                    name=self.name,
                    max_width=int(self._profile["max_width"]),
                    max_height=int(self._profile["max_height"]),
                    max_bpp=int(self._profile["max_bpp"]),
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                return False
        self._stop.clear()
        self._wake.clear()
        self._thread = threading.Thread(
            target=self._run, name="shm-frame-publisher", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """停写线程并写 pid=0 释放命名段；幂等，可在任何 finally 里重复调用。"""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._wake.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            self._latest = None
        writer = self._writer
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                if not self.last_error:
                    self.last_error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        self.stop()

    # ---- 采集线程入口 ---------------------------------------------------

    def submit(self, frame: np.ndarray | None) -> bool:
        """只保存最新帧引用并唤醒写线程；绝不做内存拷贝或等待。"""
        if frame is None or self._closed:
            return False
        thread = self._thread
        if thread is None or not thread.is_alive():
            return False
        with self._lock:
            if self._latest is not None:
                self.skipped += 1
            self._latest = frame
        self._wake.set()
        return True

    # ---- 写线程 ---------------------------------------------------------

    def _run(self) -> None:
        interval = 0.0 if self._fps <= 0.0 else 1.0 / self._fps
        while not self._stop.is_set():
            self._wake.wait(0.1)
            self._wake.clear()
            if self._stop.is_set():
                break
            if interval > 0.0 and self._last_publish > 0.0:
                remain = interval - (self._clock() - self._last_publish)
                if remain > 0.0:
                    # 节流等待期间新帧继续覆盖 latest，醒来取到的永远是最新帧。
                    if self._stop.wait(remain):
                        break
                    self._wake.clear()
            with self._lock:
                frame = self._latest
                self._latest = None
            if frame is None:
                continue
            try:
                self._writer.publish_bgr(frame)  # type: ignore[union-attr]
            except Exception as exc:
                # 单帧失败不能杀死写线程；记录后继续，由 state()/退出日志暴露。
                self.last_error = f"{type(exc).__name__}: {exc}"
                continue
            self.publishes += 1
            self._last_publish = self._clock()
