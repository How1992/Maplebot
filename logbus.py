"""统一日志总线：引擎线程写、UI 线程读、可选按会话落盘。

设计边界（与六层架构一致）：

- 本模块不依赖 perception/world/planner/brain/motion/input 任何一层，
  只提供线程安全的环形缓冲与文件输出，属于横切基础设施；
- 引擎线程只追加，不做格式化与 IO 阻塞：``log`` 内部持锁追加，
  文件写失败自动降级为“仅内存日志”，绝不影响主循环；
- UI 线程按 ``seq`` 增量拉取（``tail``），只读，不回调引擎；
- ``install_stdout_tee`` 只复制 ``print`` 的整行到总线，控制台输出保持不变；
  不接管 stderr，避免第三方库告警刷屏。

典型用法：

    from logbus import configure_logging, get_bus

    configure_logging(Path(__file__).resolve().parent / "logs")  # 进程启动一次
    get_bus().warn("runtime", "暂停 reason=ui")

    # UI 侧
    for entry in get_bus().tail(after_seq):
        ...
"""

from __future__ import annotations

import sys
import threading
import time
import traceback

from collections import deque
from dataclasses import dataclass
from pathlib import Path

INFO = 10
WARN = 20
ERROR = 30

_LEVEL_NAMES = {INFO: "INFO", WARN: "WARN", ERROR: "ERROR"}
_DEFAULT_CAPACITY = 1000
_DEFAULT_MAX_BYTES = 5 * 1024 * 1024
_DEFAULT_BACKUPS = 5
# 落盘目录内日志文件（含滚动备份）总数上限；超出按修改时间删除最旧的。
_DEFAULT_MAX_FILES = 10


@dataclass(frozen=True)
class LogEntry:
    """一条日志；``seq`` 单调递增，UI 用它做增量游标。"""

    seq: int
    ts: float
    level: int
    source: str
    message: str
    repeat_count: int = 1  # >1 表示与上一条同源同内容，UI 应原地替换折叠行而不是追加

    @property
    def stamp(self) -> str:
        local = time.localtime(self.ts)
        return (
            time.strftime("%m-%d %H:%M:%S", local)
            + f".{int((self.ts % 1) * 1000):03d}"
        )

    @property
    def level_name(self) -> str:
        return _LEVEL_NAMES.get(self.level, "INFO")


class LogBus:
    """线程安全日志环形缓冲 + 按会话落盘（大小滚动）。"""

    def __init__(
        self,
        capacity: int = _DEFAULT_CAPACITY,
        log_dir: Path | str | None = None,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        backups: int = _DEFAULT_BACKUPS,
        max_files: int = _DEFAULT_MAX_FILES,
        dedup_window_sec: float = 2.0,
    ) -> None:
        self._lock = threading.RLock()
        self._entries: deque[LogEntry] = deque(maxlen=max(100, int(capacity)))
        self._seq = 0
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._max_bytes = max(64 * 1024, int(max_bytes))
        self._backups = max(1, int(backups))
        self._max_files = max(1, int(max_files))
        self._dedup_window_sec = max(0.0, float(dedup_window_sec))
        self._last_key: tuple[int, str, str] | None = None
        self._last_base = ""
        self._last_ts = 0.0
        self._repeat = 1
        self._pending_repeat: tuple[LogEntry, int] | None = None
        self._throttle_last: dict[str, float] = {}
        self._path: Path | None = None
        self._handle = None
        self._file_error = ""
        self._closed = False

    # ---- 只读状态 -------------------------------------------------------

    @property
    def log_dir(self) -> Path | None:
        with self._lock:
            return self._log_dir

    @property
    def path(self) -> Path | None:
        """当前会话日志文件；未配置落盘或尚未写入时为 None。"""
        with self._lock:
            return self._path

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def file_error(self) -> str:
        """落盘失败原因（空串表示正常）。"""
        with self._lock:
            return self._file_error

    def entries(self) -> tuple[LogEntry, ...]:
        """当前缓冲区的全部日志（UI 切换过滤条件时重建用）。"""
        with self._lock:
            return tuple(self._entries)

    def tail(self, after_seq: int = 0, limit: int = 500) -> tuple[LogEntry, ...]:
        """取 seq 大于 ``after_seq`` 的日志，最多 ``limit`` 条。"""
        with self._lock:
            if not self._entries:
                return ()
            picked = [entry for entry in self._entries if entry.seq > int(after_seq)]
        if limit > 0:
            picked = picked[-int(limit):]
        return tuple(picked)

    # ---- 写入 -----------------------------------------------------------

    def configure(self, log_dir: Path | str | None) -> None:
        """设置/切换落盘目录；传 None 关闭落盘。"""
        with self._lock:
            self._close_handle_locked()
            self._log_dir = Path(log_dir) if log_dir is not None else None
            self._path = None
            self._file_error = ""
            self._prune_old_files_locked()

    def log(self, level: int, source: str, message: str) -> LogEntry | None:
        text = str(message or "").strip()
        if not text or self._closed:
            return None
        level = ERROR if level >= ERROR else (WARN if level >= WARN else INFO)
        source = str(source or "-")[:32]
        now = time.time()
        with self._lock:
            key = (level, source, text)
            if (
                self._dedup_window_sec > 0.0
                and self._last_key == key
                and now - self._last_ts <= self._dedup_window_sec
            ):
                self._repeat += 1
                self._last_ts = now
                self._seq += 1
                entry = LogEntry(
                    seq=self._seq,
                    ts=now,
                    level=level,
                    source=source,
                    message=f"{self._last_base} (x{self._repeat})",
                    repeat_count=self._repeat,
                )
                # 合并到同一条逻辑日志：替换缓冲末条而不是不断追加重复行。
                if self._entries and self._entries[-1].source == source:
                    self._entries[-1] = entry
                else:
                    self._entries.append(entry)
                self._pending_repeat = (
                    LogEntry(
                        seq=0,
                        ts=now,
                        level=level,
                        source=source,
                        message=self._last_base,
                    ),
                    self._repeat,
                )
                return entry
            if self._last_key is not None and self._repeat > 1:
                self._pending_repeat = (
                    LogEntry(
                        seq=0,
                        ts=self._last_ts,
                        level=self._last_key[0],
                        source=self._last_key[1],
                        message=self._last_base,
                    ),
                    self._repeat,
                )
            self._seq += 1
            entry = LogEntry(
                seq=self._seq,
                ts=now,
                level=level,
                source=source,
                message=text,
            )
            self._last_key = key
            self._last_base = text
            self._last_ts = now
            self._repeat = 1
            self._entries.append(entry)
            self._flush_repeat_summary_locked()
            self._write_locked(entry)
        return entry

    def log_event(self, level: int, source: str, event: str, **fields) -> LogEntry | None:
        """结构化事件日志：``事件摘要 | key=value ...``（None 值自动省略）。"""
        parts = [str(event or "").strip()]
        detail: list[str] = []
        for key, value in fields.items():
            if value is None:
                continue
            detail.append(f"{key}={value}")
        if detail:
            parts.append(" | ".join(detail))
        return self.log(level, source, " ".join(part for part in parts if part))

    def throttled(
        self,
        level: int,
        source: str,
        key: str,
        message: str,
        *,
        min_interval_sec: float = 5.0,
    ) -> LogEntry | None:
        """按 key 节流采样输出：同一 key 在 min_interval_sec 内只记一次。"""
        now = time.time()
        throttle_key = f"{source}:{key}"
        with self._lock:
            last = self._throttle_last.get(throttle_key)
            if last is not None and now - last < max(0.0, float(min_interval_sec)):
                return None
            self._throttle_last[throttle_key] = now
        return self.log(level, source, message)

    def info(self, source: str, message: str) -> LogEntry | None:
        return self.log(INFO, source, message)

    def warn(self, source: str, message: str) -> LogEntry | None:
        return self.log(WARN, source, message)

    def error(self, source: str, message: str) -> LogEntry | None:
        return self.log(ERROR, source, message)

    def clear(self) -> None:
        """清空内存环形缓冲（不动文件，游标继续单调递增）。"""
        with self._lock:
            self._entries.clear()
            self._last_key = None
            self._last_base = ""
            self._repeat = 1
            self._pending_repeat = None
            self._throttle_last.clear()

    def close(self) -> None:
        with self._lock:
            self._flush_repeat_summary_locked()
            self._closed = True
            self._close_handle_locked()

    # ---- 落盘 -----------------------------------------------------------

    def _flush_repeat_summary_locked(self) -> None:
        """重复日志合并后，在写入下一条不同日志前补写一条 ``(xN)`` 汇总。"""
        pending = self._pending_repeat
        self._pending_repeat = None
        if pending is None:
            return
        base_entry, repeat = pending
        if repeat <= 1 or self._log_dir is None:
            return
        summary = LogEntry(
            seq=0,
            ts=base_entry.ts,
            level=base_entry.level,
            source=base_entry.source,
            message=f"{base_entry.message} (x{repeat})",
        )
        self._write_locked(summary)

    def _write_locked(self, entry: LogEntry) -> None:
        if self._log_dir is None:
            return
        if self._handle is None:
            self._open_handle_locked()
        if self._handle is None:
            return
        line = (
            f"{entry.stamp} [{entry.level_name:<5}] [{entry.source}] {entry.message}\n"
        )
        try:
            self._handle.write(line)
            self._handle.flush()
            if self._handle.tell() >= self._max_bytes:
                self._rotate_locked()
        except OSError as exc:
            # 落盘失败只降级，绝不让日志拖垮引擎线程。
            self._file_error = f"{type(exc).__name__}: {exc}"
            self._close_handle_locked()

    def _open_handle_locked(self) -> None:
        try:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            if self._path is None:
                stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                self._path = self._log_dir / f"maplebot_{stamp}.log"
            self._handle = self._path.open("a", encoding="utf-8")
            self._file_error = ""
            self._prune_old_files_locked()
        except OSError as exc:
            self._handle = None
            self._file_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _file_mtime(path: Path) -> float:
        try:
            return float(path.stat().st_mtime)
        except OSError:
            return 0.0

    def _prune_old_files_locked(self) -> None:
        """日志文件总数超过 ``max_files`` 时，按修改时间从旧到新删除多余文件。

        统计范围是落盘目录里的 ``maplebot_*.log*``（含滚动备份 ``.log.1``…）。
        当前正在写的日志文件受保护，永不删除。
        """
        if self._log_dir is None:
            return
        try:
            files = [path for path in self._log_dir.glob("maplebot_*.log*") if path.is_file()]
        except OSError:
            return
        excess = len(files) - self._max_files
        if excess <= 0:
            return
        protected = self._path
        removable = [path for path in files if path != protected]
        removable.sort(key=lambda path: (self._file_mtime(path), path.name))
        for path in removable[:excess]:
            try:
                path.unlink()
            except OSError:
                continue

    def _rotate_locked(self) -> None:
        """``xxx.log`` → ``xxx.log.1`` … 保留 ``backups`` 份。"""
        self._close_handle_locked()
        if self._path is None:
            return
        try:
            oldest = Path(f"{self._path}.{self._backups}")
            if oldest.exists():
                oldest.unlink()
            for index in range(self._backups - 1, 0, -1):
                src = Path(f"{self._path}.{index}")
                if src.exists():
                    src.replace(Path(f"{self._path}.{index + 1}"))
            if self._path.exists():
                self._path.replace(Path(f"{self._path}.1"))
        except OSError as exc:
            self._file_error = f"{type(exc).__name__}: {exc}"
        self._open_handle_locked()

    def _close_handle_locked(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None


class _NullStream:
    """pythonw 等无控制台环境下代替 stdout，保证 print 不抛异常。"""

    encoding = "utf-8"

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        raise OSError("日志空输出流没有文件描述符")


class _TeeStream:
    """把 ``print`` 的整行转发进日志总线；原控制台行为不变。"""

    def __init__(self, stream, bus: LogBus, source: str = "stdout") -> None:
        self._stream = stream
        self._bus = bus
        self._source = source
        self._buffer = ""

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8") or "utf-8"

    def write(self, text: str) -> int:
        try:
            self._stream.write(text)
        except Exception:
            pass
        self._buffer += str(text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._stream.fileno()

    def _emit(self, line: str) -> None:
        text = line.rstrip("\r").strip()
        if not text:
            return
        low = text.lower()
        if "[error]" in low or "traceback" in low:
            level = ERROR
        elif "[warn]" in low:
            level = WARN
        else:
            level = INFO
        self._bus.log(level, self._source, text)


_BUS = LogBus()
_TEE_INSTALLED = False
_EXCEPTHOOK_INSTALLED = False


def get_bus() -> LogBus:
    """进程内单例：引擎与 UI 共用同一个日志缓冲区。"""
    return _BUS


def install_stdout_tee(bus: LogBus | None = None) -> bool:
    """首次调用时接管 ``sys.stdout``；重复调用无副作用。"""
    global _TEE_INSTALLED
    if _TEE_INSTALLED:
        return False
    target = bus if bus is not None else _BUS
    stream = sys.stdout if sys.stdout is not None else _NullStream()
    if isinstance(stream, _TeeStream):
        _TEE_INSTALLED = True
        return False
    sys.stdout = _TeeStream(stream, target, "stdout")
    _TEE_INSTALLED = True
    return True


def install_excepthook(bus: LogBus | None = None) -> bool:
    """未捕获异常也写 ERROR，避免 pythonw 下无处可查。"""
    global _EXCEPTHOOK_INSTALLED
    if _EXCEPTHOOK_INSTALLED:
        return False
    target = bus if bus is not None else _BUS
    previous = sys.excepthook

    def _hook(exc_type, exc, tb) -> None:
        try:
            detail = "".join(traceback.format_exception(exc_type, exc, tb)).strip()
            target.error("exception", detail)
        finally:
            previous(exc_type, exc, tb)

    sys.excepthook = _hook
    _EXCEPTHOOK_INSTALLED = True
    return True


def configure_logging(log_dir: Path | str | None = None) -> LogBus:
    """进程启动时调用一次：配置落盘目录 + 接管 print / 未捕获异常。"""
    bus = get_bus()
    if log_dir is not None:
        bus.configure(log_dir)
    install_stdout_tee(bus)
    install_excepthook(bus)
    return bus
