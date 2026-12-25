"""T6.1 UI→Engine 单向指令通道。

线程模型（与《UI架构》一致）：

- UI 线程只调用 :meth:`CommandInbox.post`，它只拿一把小锁往有界队列里塞一条指令，
  **绝不阻塞、绝不回调引擎**；
- 引擎侧（``BotRuntime.tick``，感知线程）每帧 :meth:`CommandInbox.drain` 取走指令，
  单消费者串行执行，因此命令处理永远和主循环在同一线程，不需要额外加锁。

本模块不 import 任何层、不碰硬件与画面，可被 UI 与 runtime 共同依赖。
"""

from __future__ import annotations

import threading
import time

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class UICommand:
    """一条 UI 指令；``payload`` 只放可 JSON 化的简单值。"""

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = 0.0


class CommandInbox:
    """有界线程安全收件箱：满时丢最旧指令并计数，保证 post() 恒定 O(1)。"""

    def __init__(self, maxlen: int = 256) -> None:
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.Lock()
        self._items: deque[UICommand] = deque()
        self.posted = 0
        self.dropped = 0

    def post(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        ts: float | None = None,
    ) -> bool:
        """UI 线程调用；返回 False 表示队列已满、最旧指令被丢弃。"""
        command = UICommand(
            kind=str(kind),
            payload=dict(payload or {}),
            ts=time.perf_counter() if ts is None else float(ts),
        )
        with self._lock:
            dropped = len(self._items) >= self._maxlen
            if dropped:
                self._items.popleft()
                self.dropped += 1
            self._items.append(command)
            self.posted += 1
        return not dropped

    def drain(self, limit: int | None = None) -> list[UICommand]:
        """引擎线程调用：取走当前积压（可按上限分桶），保持投递顺序。"""
        with self._lock:
            count = len(self._items) if limit is None else min(len(self._items), max(0, int(limit)))
            result = [self._items.popleft() for _ in range(count)]
        return result

    def clear(self) -> int:
        with self._lock:
            count = len(self._items)
            self._items.clear()
        return count

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "pending": len(self._items),
                "posted": self.posted,
                "dropped": self.dropped,
                "maxlen": self._maxlen,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __bool__(self) -> bool:
        return True
