"""T7.1 LKVM v1 共享内存输出自检：协议头 / 双槽发布 / 非阻塞 / 接管续帧 / 退出清理。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.shm_output_self_test

全部离线执行：不依赖游戏实机、不依赖 UnifiedMonitor（读取端用 ``SharedMemory``
按协议逐字段解析，等价于消费端 ``LocalKVMShmClient`` 的校验方式）。
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket, UIStateSnapshot, VisionView, WorldState
from engine import PerceptionEngine
from input.input_service import InputService
from input.transport import Transport
from perception.capture_source import CaptureSource
from perception.shm_output import LkvmShmWriter, ShmFramePublisher
from runtime import BotRuntime

_HEADER = LkvmShmWriter.HEADER_STRUCT
_HEADER_SIZE = LkvmShmWriter.HEADER_SIZE


def _unique_name(tag: str) -> str:
    stamp = int(time.perf_counter_ns() % 1_000_000_000)
    return f"LocalKVM_SelfTest_{os.getpid()}_{tag}_{stamp}"


def _read_header(shm: SharedMemory) -> tuple:
    return _HEADER.unpack(bytes(shm.buf[:_HEADER_SIZE]))


def _read_slot(shm: SharedMemory, slot_size: int, slot: int, data_len: int, shape) -> np.ndarray:
    offset = _HEADER_SIZE + int(slot) * int(slot_size)
    raw = bytes(shm.buf[offset : offset + int(data_len)])
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


def _wait_until(predicate, timeout: float = 2.0, message: str = "等待超时") -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message)


def _frame(width: int, height: int, value: int) -> np.ndarray:
    frame = np.empty((height, width, 3), np.uint8)
    frame[:, :, 0] = value % 251
    frame[:, :, 1] = (value * 3) % 251
    frame[:, :, 2] = (value * 7) % 251
    return frame


# ---------------------------------------------------------------------------
# 1) 64 字节头字段
# ---------------------------------------------------------------------------


def header_layout() -> str:
    name = _unique_name("header")
    width, height = 320, 240
    writer = LkvmShmWriter(name=name, max_width=width, max_height=height, max_bpp=3)
    reader = None
    try:
        frame = _frame(width, height, 17)
        writer.publish_bgr(frame)
        reader = SharedMemory(name=name, create=False)
        fields = _read_header(reader)
        magic, version, slot_size, active_slot, w, h, fmt, data_len, seq, ts_ns, pid = fields

        if magic != b"LKVM":
            raise AssertionError(f"magic 错误: {magic!r}")
        if int(version) != 1:
            raise AssertionError(f"version 应为 1，实际 {version}")
        if int(slot_size) != writer.slot_size:
            raise AssertionError(f"slot_size 不一致: {slot_size} vs {writer.slot_size}")
        if int(slot_size) < LkvmShmWriter.MIN_SLOT_SIZE:
            raise AssertionError("slot_size 小于 6144")
        if int(slot_size) % 4096 != 0:
            raise AssertionError("slot_size 未按 4096 对齐")
        if int(active_slot) != 0:
            raise AssertionError(f"首帧应发布到 slot 0，实际 {active_slot}")
        if int(w) != width or int(h) != height:
            raise AssertionError(f"分辨率错误: {w}x{h}")
        if int(fmt) != 1:
            raise AssertionError(f"fmt_code 应为 BGR=1，实际 {fmt}")
        if int(data_len) != width * height * 3:
            raise AssertionError(f"data_len 错误: {data_len}")
        if int(seq) != 1:
            raise AssertionError(f"seq 应从 1 开始，实际 {seq}")
        if int(ts_ns) <= 0:
            raise AssertionError("timestamp_ns 必须为正的单调纳秒")
        if int(pid) != os.getpid():
            raise AssertionError(f"writer_pid 应为 {os.getpid()}，实际 {pid}")
        if bytes(reader.buf[52:64]) != b"\x00" * 12:
            raise AssertionError("12 字节保留区必须清零")
    finally:
        if reader is not None:
            reader.close()
        writer.close()
    return (
        f"magic/version/slot={writer.slot_size}/slot0/{width}x{height}/BGR/"
        f"len={width * height * 3}/seq=1/pid 全部符合"
    )


# ---------------------------------------------------------------------------
# 2) 双槽交替、seq 递增与像素逐字节一致
# ---------------------------------------------------------------------------


def double_slot_alternation() -> str:
    name = _unique_name("slots")
    width, height = 256, 128
    writer = LkvmShmWriter(name=name, max_width=width, max_height=height, max_bpp=3)
    reader = None
    frames: list[np.ndarray] = []
    try:
        reader = SharedMemory(name=name, create=False)
        for index in range(3):
            frame = _frame(width, height, 40 + index)
            frames.append(frame)
            writer.publish_bgr(frame)
            fields = _read_header(reader)
            if int(fields[3]) != index % 2:
                raise AssertionError(f"第 {index + 1} 帧应写 slot {index % 2}，实际 {fields[3]}")
            if int(fields[8]) != index + 1:
                raise AssertionError(f"seq 未严格递增: {fields[8]}")
            payload = _read_slot(
                reader, writer.slot_size, int(fields[3]), int(fields[7]), (height, width, 3)
            )
            if not np.array_equal(payload, frame):
                raise AssertionError(f"第 {index + 1} 帧像素与写入不一致")
        # 第三次覆盖 slot 0 后，slot 1 必须仍保留第二次的完整帧（未互相踩踏）。
        stale = _read_slot(reader, writer.slot_size, 1, width * height * 3, (height, width, 3))
        if not np.array_equal(stale, frames[1]):
            raise AssertionError("双缓冲旧槽被破坏，存在撕裂/踩踏风险")
    finally:
        if reader is not None:
            reader.close()
        writer.close()
    return "slot 0/1/0 交替、seq=1..3、像素逐字节一致、旧槽保留上一帧"


# ---------------------------------------------------------------------------
# 3) latest-wins：submit 绝不阻塞采集线程
# ---------------------------------------------------------------------------


class _BlockingWriter:
    """假写入器：第一帧卡在 publish_bgr 内，验证 submit 不会等待拷贝。"""

    def __init__(self) -> None:
        self.name = "FakeShm"
        self.pid = os.getpid()
        self.slot_size = 65536
        self.seq = 0
        self.closed = False
        self.started = threading.Event()
        self.gate = threading.Event()
        self.published: list[int] = []

    def publish_bgr(self, frame: np.ndarray) -> int:
        self.started.set()
        self.gate.wait(5.0)
        self.published.append(int(frame[0, 0, 0]))
        self.seq += 1
        return self.seq

    def close(self) -> None:
        self.closed = True


def latest_wins_nonblocking() -> str:
    writer = _BlockingWriter()
    publisher = ShmFramePublisher(
        profile={"enabled": True, "name": "FakeShmStream", "publish_fps": 0.0},
        writer=writer,
    )
    try:
        if not publisher.start():
            raise AssertionError("假写入器启动失败")
        if not publisher.submit(_frame(64, 64, 1)):
            raise AssertionError("首帧提交失败")
        if not writer.started.wait(1.0):
            raise AssertionError("写线程未取到首帧")
        started = time.perf_counter()
        publisher.submit(_frame(64, 64, 2))
        publisher.submit(_frame(64, 64, 3))
        elapsed = time.perf_counter() - started
        if elapsed > 0.05:
            raise AssertionError(f"写线程阻塞时 submit 耗时 {elapsed * 1000:.1f}ms，会拖慢采集")
        writer.gate.set()
        _wait_until(lambda: len(writer.published) >= 2, 2.0, "被阻塞的写线程未继续发布")
        if writer.published[-1] != 3:
            raise AssertionError(f"latest-wins 失效，最后发布的是 {writer.published[-1]}")
        if publisher.skipped < 1:
            raise AssertionError("中间帧未被计为 skipped")
    finally:
        writer.gate.set()
        publisher.stop()
    return f"阻塞期间 submit={elapsed * 1000:.2f}ms，丢弃中间帧后发布最新帧，skipped={publisher.skipped}"


# ---------------------------------------------------------------------------
# 4) Override 接管期间持续出帧（runtime 早退不影响采集旁路）
# ---------------------------------------------------------------------------


class _NullTransport(Transport):
    def __init__(self) -> None:
        self.history: list[frozenset[str]] = []

    def keyboard(self, keys) -> None:
        self.history.append(frozenset(keys))

    def mouse_move(self, dx: int, dy: int) -> None:
        pass

    def click(self, button: str = "left", count: int = 1) -> None:
        pass

    def key_up_all(self) -> None:
        self.history.append(frozenset())

    def close(self) -> None:
        self.key_up_all()


class _IdleSource(CaptureSource):
    def __init__(self) -> None:
        self.closed = False

    def get_frame(self):
        return None

    def close(self) -> None:
        self.closed = True


def override_keeps_publishing() -> str:
    name = _unique_name("override")
    width, height = 192, 128
    publisher = ShmFramePublisher(
        profile={
            "enabled": True,
            "name": name,
            "max_width": width,
            "max_height": height,
            "max_bpp": 3,
            "publish_fps": 0.0,
        }
    )
    engine = PerceptionEngine(
        source=_IdleSource(),
        shm_publisher=publisher,
        enable_vision=False,
        enable_cv=False,
        enable_status_bar=False,
        enable_alerts=False,
        enable_rune=False,
        enable_fusion=False,
        enable_mot=False,
    )
    runtime = BotRuntime(
        engine,
        InputService(_NullTransport()),
        enable_combat=False,
        enable_safety=False,
        enable_event=False,
        enable_watchdog=False,
        enable_override=False,
        enable_hotkey=False,
        enable_buff=False,
    )
    reader = None
    try:
        if not publisher.start():
            raise AssertionError(f"共享内存建段失败: {publisher.last_error}")
        runtime.start()
        # 注入「世界已就绪」快照，让 tick 真正走到租约早退分支（而不是未就绪分支）。
        ready = UIStateSnapshot(
            ts=time.perf_counter(),
            control_owner="Override",
            pressed_keys=(),
            world=WorldState(0.0, 0.0, 0.0, 0.0, 0.0, None, None),
            route=None,
            nav_state="IDLE",
            perf={},
            alerts=(),
            map_id=None,
            ready=True,
        )
        engine.latest_snapshot = lambda: ready  # type: ignore[method-assign]
        runtime.arbiter.acquire_override(10.0)
        if not runtime.arbiter.lease_active:
            raise AssertionError("OVERRIDE 租约未生效")

        total = 6
        last_frame = None
        for index in range(total):
            last_frame = _frame(width, height, 60 + index)
            packet = ObservationPacket(ts=time.perf_counter(), raw_wx=None, raw_wy=None)
            # 采集线程（此处用主线程模拟）先入队旁路，再跑 runtime 主循环。
            engine.process_frame(packet, last_frame)
            runtime.tick(packet, last_frame)
            _wait_until(
                lambda: publisher.publishes >= index + 1,
                2.0,
                f"接管期间第 {index + 1} 帧未发布（疑似断流）",
            )
        if not runtime.arbiter.lease_active:
            raise AssertionError("测试过程中租约提前失效")
        if runtime.control_state()[0] != "Override":
            raise AssertionError(f"接管态显示错误: {runtime.control_state()}")

        reader = SharedMemory(name=name, create=False)
        fields = _read_header(reader)
        if int(fields[8]) != total:
            raise AssertionError(f"seq 应为 {total}，实际 {fields[8]}")
        if int(fields[4]) != width or int(fields[5]) != height:
            raise AssertionError(f"接管期间分辨率漂移: {fields[4]}x{fields[5]}")
        if fields[0] != b"LKVM" or int(fields[1]) != 1:
            raise AssertionError("接管期间帧格式漂移")
        payload = _read_slot(
            reader, publisher.state()["slot_size"], int(fields[3]), int(fields[7]), (height, width, 3)
        )
        if last_frame is None or not np.array_equal(payload, last_frame):
            raise AssertionError("接管期间发布的不是原始采集帧")
    finally:
        if reader is not None:
            reader.close()
        runtime.stop()
        engine.stop()
        publisher.stop()
    return f"租约生效期间连续发布 {total} 帧，控制权显示 Override，画面为原始 BGR"


# ---------------------------------------------------------------------------
# 5) 启动同名占用保护：活写入者不被静默接管
# ---------------------------------------------------------------------------


def reopen_guard() -> str:
    from perception.shm_output import _pid_alive

    if not _pid_alive(os.getpid()):
        raise AssertionError("当前进程应判存活")
    if _pid_alive(0):
        raise AssertionError("pid=0 不能判存活")

    name = _unique_name("guard")
    holder = SharedMemory(name=name, create=True, size=_HEADER_SIZE + 2 * 4096)
    try:
        # 伪造合法头：writer_pid 指向当前进程（存活），并保持句柄占用同名段。
        holder.buf[: _HEADER_SIZE] = _HEADER.pack(
            b"LKVM", 1, 4096, 0, 64, 64, 1, 64 * 64 * 3, 1, 1, os.getpid()
        )
        try:
            LkvmShmWriter(name=name, max_width=64, max_height=64, max_bpp=3)
        except RuntimeError as exc:
            if "占用" not in str(exc):
                raise AssertionError(f"错误信息未说明占用原因: {exc}")
        else:
            raise AssertionError("同名段被存活写入者占用时不应静默接管")
    finally:
        holder.close()

    # 占用句柄释放后，同名段可正常重建（无残留）。
    writer = LkvmShmWriter(name=name, max_width=64, max_height=64, max_bpp=3)
    writer.close()
    return "活写入者占用时拒绝接管；句柄释放后同名可重建"


# ---------------------------------------------------------------------------
# 6) 退出清理：pid=0、命名段销毁、同名可立即重建
# ---------------------------------------------------------------------------


def cleanup_on_exit() -> str:
    name = _unique_name("cleanup")
    width, height = 160, 96
    publisher = ShmFramePublisher(
        profile={
            "enabled": True,
            "name": name,
            "max_width": width,
            "max_height": height,
            "max_bpp": 3,
            "publish_fps": 0.0,
        }
    )
    reader = None
    try:
        if not publisher.start():
            raise AssertionError(f"共享内存建段失败: {publisher.last_error}")
        publisher.submit(_frame(width, height, 90))
        _wait_until(lambda: publisher.publishes >= 1, 2.0, "首帧未发布")
        reader = SharedMemory(name=name, create=False)
        publisher.stop()
        fields = _read_header(reader)
        if int(fields[10]) != 0:
            raise AssertionError(f"退出时 writer_pid 必须写 0，实际 {fields[10]}")
        if int(fields[8]) != 1:
            raise AssertionError(f"退出时 seq 不应被清零，实际 {fields[8]}")
    finally:
        if reader is not None:
            reader.close()
        publisher.stop()

    try:
        leftover = SharedMemory(name=name, create=False)
    except OSError:
        leftover = None
    if leftover is not None:
        leftover.close()
        raise AssertionError("退出后命名段仍可访问，unlink/close 未完成")

    # 同名可立即重建：不能因启动时残留而 FileExistsError。
    writer = LkvmShmWriter(name=name, max_width=width, max_height=height, max_bpp=3)
    writer.close()
    return "退出写 pid=0、句柄关闭后段自动销毁、同名可立即重建"


def light_mode_skips_heavy_observers() -> str:
    """待命/轻载：跳过 YOLO/CV，保留采集与预览；恢复时重置旧批次。"""

    class _CountingVision:
        def __init__(self) -> None:
            self.observes = 0
            self.resets: list[str] = []

        def observe(self, packet, frame) -> None:
            self.observes += 1
            view = VisionView(frame_id=self.observes)
            packet.vision = view

        def reset(self, reason: str = "reset") -> None:
            self.resets.append(str(reason))

    class _CountingCv:
        def __init__(self) -> None:
            self.observes = 0
            self.resets: list[str] = []

        def observe(self, packet, frame, *, context=None) -> None:
            self.observes += 1

        def reset(self, reason: str = "reset") -> None:
            self.resets.append(str(reason))

    vision = _CountingVision()
    cv = _CountingCv()
    heavy = {"value": False}
    engine = PerceptionEngine(
        source=_IdleSource(),
        vision=vision,
        cv_player=cv,
        enable_fusion=False,
        enable_mot=False,
        enable_status_bar=False,
        enable_alerts=False,
        enable_rune=False,
        heavy_enabled_provider=lambda: heavy["value"],
    )
    frame = _frame(64, 64, 20)
    packet = ObservationPacket(ts=1.0, raw_wx=None, raw_wy=None)
    engine.process_frame(packet, frame)
    if vision.observes or cv.observes:
        raise AssertionError("轻载模式不应调用 YOLO/CV observe")
    if not engine.light_mode:
        raise AssertionError("轻载模式标志未置位")
    if vision.resets != ["standby"] or cv.resets != ["standby"]:
        raise AssertionError(f"进入轻载必须重置批次: {vision.resets} {cv.resets}")
    if packet.vision is None or packet.vision.reset_reason != "standby":
        raise AssertionError("轻载帧必须带 reset_reason=standby")
    heavy["value"] = True
    restored = ObservationPacket(ts=2.0, raw_wx=None, raw_wy=None)
    engine.process_frame(restored, frame)
    if vision.observes != 1 or cv.observes != 1:
        raise AssertionError("恢复重载后应重新调用 YOLO/CV observe")
    if engine.light_mode:
        raise AssertionError("恢复重载后轻载标志未清除")
    if vision.resets[-1] != "resume" or cv.resets[-1] != "resume":
        raise AssertionError(f"退出轻载必须重置旧批次: {vision.resets} {cv.resets}")
    return "轻载跳过 YOLO/CV 并重置批次；恢复后重新观测"


_TESTS = (
    ("header", header_layout),
    ("double_slot", double_slot_alternation),
    ("nonblocking", latest_wins_nonblocking),
    ("override_stream", override_keeps_publishing),
    ("reopen_guard", reopen_guard),
    ("cleanup", cleanup_on_exit),
    ("light_mode", light_mode_skips_heavy_observers),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T7.1 LKVM v1 共享内存输出自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _TESTS:
        if args.only and name != args.only:
            continue
        try:
            detail = test()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
