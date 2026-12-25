"""第 1 层取帧泵：把采集帧转成 ``ObservationPacket`` 并分发给下游。

T2.1 范围内只填 ``ts``；小地图 / YOLO / CV 字段由 T2.2、T4.1、T4.2 逐步接入。
本模块不做任何业务判断；视觉线程阻塞在 ``CaptureSource.get_frame()`` 上，
全程不 sleep 轮询。
"""

from __future__ import annotations

import threading
import time

from typing import Callable

import numpy as np

from contracts import ObservationPacket
from perception.capture_source import CaptureSource
from perception.timing import PerceptionTimings

FrameConsumer = Callable[[ObservationPacket, np.ndarray], None]


class PerceptionPump:
    """单线程取帧泵：每帧构造 ``ObservationPacket(ts=...)`` 并分发给订阅者。"""

    def __init__(
        self,
        source: CaptureSource,
        timings: PerceptionTimings | None = None,
        name: str = "perception-pump",
    ) -> None:
        self._source = source
        self._timings = timings if timings is not None else PerceptionTimings()
        self._name = name
        self._consumers: tuple[FrameConsumer, ...] = ()
        self._consumer_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames = 0
        self._fps_mark = time.perf_counter()
        self._fps = 0.0
        self.last_error = ""

    @property
    def source(self) -> CaptureSource:
        return self._source

    @property
    def timings(self) -> PerceptionTimings:
        return self._timings

    @property
    def fps(self) -> float:
        """最近一个 0.5s 窗口的取帧率，仅用于诊断显示。"""
        return self._fps

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def add_consumer(self, consumer: FrameConsumer) -> None:
        """订阅每帧 ``(packet, frame)``；消费者不得修改 packet（只读契约）。"""
        with self._consumer_lock:
            self._consumers = self._consumers + (consumer,)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._source.close()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                got = self._source.get_frame()
                if got is None:
                    break
                frame, ts = got
                self._timings.obs_lag = self._source.obs_lag
                packet = ObservationPacket(ts=ts, raw_wx=None, raw_wy=None)
                with self._consumer_lock:
                    consumers = self._consumers
                for consumer in consumers:
                    consumer(packet, frame)
                self._count_frame()
        except Exception as exc:
            # 泵线程异常不能被静默吞掉：记录后退出，由自检/HUD 暴露。
            self.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._source.close()

    def _count_frame(self) -> None:
        self._frames += 1
        now = time.perf_counter()
        elapsed = now - self._fps_mark
        if elapsed >= 0.5:
            self._fps = self._frames / elapsed
            self._frames = 0
            self._fps_mark = now
