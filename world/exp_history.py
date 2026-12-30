"""经验历史分钟桶（纯 Python、可持久化、保留最近 7 天）。

- 键为本地 epoch 分钟（``int(wall_clock() // 60)``），值为该分钟获得的 EXP；
- 只落盘有收益的分钟（稀疏存储），没有数据的分钟在查询/绘图时补 0；
- JSON 原子写（同目录临时文件 + ``os.replace``）；``flush(force=False)`` 默认按最小
  间隔节流，避免 1Hz 刷新频繁写盘；
- 不依赖 Qt，可注入 ``clock`` 与临时路径独立单元测试。

坐标约定：
- 「分钟桶」= ``epoch 秒 // 60``，总共保留 ``retention_days * 24 * 60`` 个桶；
- 「小时桶」= 60 个连续分钟桶，绘图按小时聚合时由 :meth:`series` 一次扫描完成。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time

from pathlib import Path

MINUTE_SEC = 60.0
HOUR_MINUTES = 60
DEFAULT_RETENTION_DAYS = 7.0
DEFAULT_EXP_HISTORY_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "exp_history.json"
)
_SAVE_INTERVAL_SEC = 5.0


class ExpHistory:
    """最近 N 天「每分钟获得 EXP」历史；可持久化到 JSON。"""

    def __init__(
        self,
        path: Path | str | None = DEFAULT_EXP_HISTORY_PATH,
        *,
        retention_days: float = DEFAULT_RETENTION_DAYS,
        clock=time.time,
        save_interval_sec: float = _SAVE_INTERVAL_SEC,
    ) -> None:
        self.path = None if path is None else Path(path)
        self.retention_minutes = max(1, int(round(float(retention_days) * 24.0 * 60.0)))
        self._clock = clock
        self._save_interval = max(0.0, float(save_interval_sec))
        self._buckets: dict[int, float] = {}
        self._dirty = False
        self._last_save: float | None = None
        self._load()

    # ---- 持久化 ---------------------------------------------------------

    def _load(self) -> None:
        self._buckets = {}
        if self.path is None:
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        minutes = payload.get("minutes") if isinstance(payload, dict) else None
        if not isinstance(minutes, dict):
            return
        for key, value in minutes.items():
            try:
                minute = int(key)
                gain = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(gain) and gain > 0.0:
                self._buckets[minute] = self._buckets.get(minute, 0.0) + gain
        self.prune()

    def flush(self, *, force: bool = True) -> bool:
        """写盘；``force=False`` 时按 ``save_interval_sec`` 节流。返回是否实际写入。"""
        if self.path is None:
            return False
        if not self._dirty and not force:
            return False
        now = float(self._clock())
        if (
            not force
            and self._last_save is not None
            and now - self._last_save < self._save_interval
        ):
            return False
        payload = {
            "version": 1,
            "retention_days": self.retention_minutes / (24.0 * 60.0),
            "minutes": {
                str(minute): round(gain, 3)
                for minute, gain in sorted(self._buckets.items())
            },
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            )
            temp_path = Path(handle.name)
            try:
                with handle:
                    json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, self.path)
            except Exception:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        except OSError:
            return False
        self._dirty = False
        self._last_save = now
        return True

    # ---- 写入 -----------------------------------------------------------

    def prune(self, now: float | None = None) -> int:
        """删除超过保留期（默认 7 天）的分钟桶；返回删除条数。"""
        moment = float(self._clock()) if now is None else float(now)
        cutoff = int(moment // MINUTE_SEC) - self.retention_minutes + 1
        stale = [minute for minute in self._buckets if minute < cutoff]
        for minute in stale:
            del self._buckets[minute]
        if stale:
            self._dirty = True
        return len(stale)

    def add(self, gain: float, when: float | None = None) -> int | None:
        """把一次收益累加到 ``when``（epoch 秒）所在的分钟桶；无效收益返回 None。"""
        try:
            value = float(gain)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
        moment = float(self._clock()) if when is None else float(when)
        minute = int(moment // MINUTE_SEC)
        self._buckets[minute] = self._buckets.get(minute, 0.0) + value
        self._dirty = True
        if self._buckets and min(self._buckets) <= minute - self.retention_minutes:
            self.prune()
        return minute

    def clear(self, *, save: bool = True) -> None:
        """清空全部历史（用于「重置统计」）。"""
        self._buckets.clear()
        self._dirty = True
        if save:
            self.flush(force=True)

    # ---- 查询 -----------------------------------------------------------

    @staticmethod
    def minute_of(moment: float) -> int:
        return int(float(moment) // MINUTE_SEC)

    def bucket(self, minute: int) -> float:
        return self._buckets.get(int(minute), 0.0)

    def minute_range(self) -> tuple[int, int] | None:
        """返回 (最早分钟, 最晚分钟)；无数据返回 None。"""
        if not self._buckets:
            return None
        return min(self._buckets), max(self._buckets)

    def total(self) -> float:
        return sum(self._buckets.values())

    def window_gain(self, window_sec: float, now: float | None = None) -> float:
        """最近 ``window_sec`` 秒内获得的 EXP 合计（按整分钟桶，含当前分钟）。"""
        moment = float(self._clock()) if now is None else float(now)
        current = int(moment // MINUTE_SEC)
        span_minutes = max(1, int(round(float(window_sec) / MINUTE_SEC)))
        start = current - span_minutes + 1
        return sum(
            gain for minute, gain in self._buckets.items() if start <= minute <= current
        )

    def series(self, start_minute: int, bucket_minutes: int, count: int) -> list[float]:
        """返回从 ``start_minute`` 起连续 ``count`` 个桶的 EXP 合计。

        ``bucket_minutes=1`` 为每分钟一个点；``60`` 为每小时一个点。
        无数据的桶补 0；要求 ``start_minute`` 与 ``bucket_minutes`` 对齐
        （绘图侧按整桶对齐，避免跨桶错位）。
        """
        bucket = max(1, int(bucket_minutes))
        count = max(0, int(count))
        if count <= 0:
            return []
        start = int(start_minute)
        values = [0.0] * count
        end = start + bucket * count
        for minute, gain in self._buckets.items():
            if minute < start or minute >= end:
                continue
            index = (minute - start) // bucket
            if 0 <= index < count:
                values[index] += gain
        return values
