"""经验历史分钟桶自检：累计/窗口/小时聚合、7 天保留、持久化回读与坏文件容错。"""

from __future__ import annotations

import json
import tempfile

from pathlib import Path

from world.exp_history import ExpHistory

_BASE = 1_700_000_040.0  # 整分钟对齐（% 60 == 0）
_MINUTE = 60.0


def _minute_of(epoch_sec: float) -> int:
    return int(epoch_sec // _MINUTE)


def add_window_and_series() -> str:
    now = _BASE
    history = ExpHistory(None, clock=lambda: now)
    m0 = _minute_of(now)  # 当前分钟
    # 当前分钟 100、5 分钟前 400、20 分钟前 600、50 分钟前 900、4 小时前 1500
    history.add(100.0, when=_BASE)
    history.add(400.0, when=_BASE - 5 * _MINUTE)
    history.add(300.0, when=_BASE - 5 * _MINUTE)  # 同一分钟累加
    history.add(600.0, when=_BASE - 20 * _MINUTE)
    history.add(900.0, when=_BASE - 50 * _MINUTE)
    history.add(1500.0, when=_BASE - 240 * _MINUTE)
    history.add(0.0, when=_BASE)  # 非正收益忽略
    history.add(-5.0, when=_BASE)
    history.add(float("nan"), when=_BASE)
    if history.bucket(m0) != 100.0:
        raise AssertionError(f"同一分钟应累加: {history.bucket(m0)}")
    if history.window_gain(600.0, now) != 800.0:
        raise AssertionError(f"近 10 分钟应含当前分钟与 5 分钟前: {history.window_gain(600.0, now)}")
    if history.window_gain(1800.0, now) != 1400.0:
        raise AssertionError(f"近 30 分钟应含 20 分钟前: {history.window_gain(1800.0, now)}")
    if history.window_gain(3600.0, now) != 2300.0:
        raise AssertionError(f"近 1 小时应含 50 分钟前: {history.window_gain(3600.0, now)}")
    if history.window_gain(24 * 3600.0, now) != 3800.0:
        raise AssertionError(f"近 24 小时应含 4 小时前: {history.window_gain(24 * 3600.0, now)}")
    # 分钟序列：从当前分钟往回 10 分钟（升序），缺失分钟补 0
    minutes = history.series(m0 - 9, 1, 10)
    expected = [0.0] * 10
    expected[9] = 100.0
    expected[4] = 700.0  # 5 分钟前 = m0-5 → index 4
    if minutes != expected:
        raise AssertionError(f"分钟序列/补 0 错误: {minutes} != {expected}")
    # 小时聚合：与整点小时对齐的 60 个分钟桶求和（_BASE 为某小时第 14 分钟，
    # 4 小时前的收益落在 hour_start-240 那一小时，中间两个整小时无数据补 0）
    hour_start = (m0 // 60) * 60
    hours = history.series(hour_start - 240, 60, 5)
    if hours != [1500.0, 0.0, 0.0, 1500.0, 800.0] or sum(hours) != history.total():
        raise AssertionError(f"小时聚合/空小时补 0 错误: {hours}")
    if history.minute_range() != (m0 - 240, m0):
        raise AssertionError(f"分钟范围错误: {history.minute_range()}")
    if history.total() != 3800.0:
        raise AssertionError(f"总计错误: {history.total()}")
    return "分钟累加、10m/30m/1h/24h 窗口、分钟序列补 0、小时聚合正确"


def retention_seven_days() -> str:
    now = _BASE + 10 * 24 * 3600.0
    clock_ref = [now]
    history = ExpHistory(None, retention_days=7.0, clock=lambda: clock_ref[0])
    now_min = _minute_of(now)
    history.add(111.0, when=now - 7 * 24 * 3600.0 - 180.0)  # 超过 7 天
    history.add(222.0, when=now - 7 * 24 * 3600.0 + 120.0)  # 7 天内
    pruned = history.prune(now)
    if history.bucket(now_min - 7 * 24 * 60 - 3) != 0.0 or pruned != 1:
        raise AssertionError(f"超过 7 天的分钟桶应被清理: pruned={pruned}")
    if history.bucket(now_min - 7 * 24 * 60 + 2) != 222.0:
        raise AssertionError("7 天内的分钟桶应保留")
    history.add(333.0, when=now)
    if history.total() != 555.0:
        raise AssertionError(f"7 天保留合计错误: {history.total()}")
    # 时钟推进 8 天后写入：add 会按当前时钟触发清理，旧桶全部过期
    later = now + 8 * 24 * 3600.0
    clock_ref[0] = later
    history.add(444.0, when=later)
    if history.bucket(now_min) != 0.0 or history.total() != 444.0:
        raise AssertionError(f"add 后应清理过期分钟: {history.total()}")
    return "7 天保留：过期分钟清理、期内保留正确"


def persistence_roundtrip() -> str:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "exp_history.json"
        now = _BASE + 300.0
        first = ExpHistory(path, clock=lambda: now)
        first.add(1234.5, when=_BASE - 120.0)
        first.add(6789.0, when=_BASE)
        if not first.flush(force=True):
            raise AssertionError("force=True 应写入文件")
        if first.flush(force=False):
            raise AssertionError("刚写完且无新数据不应重复写入")
        first.add(10.0, when=_BASE)
        if first.flush(force=False):
            raise AssertionError("达到最小间隔前节流不应写入")
        # 新实例回读（模拟程序重开）：读到的是已落盘版本
        second = ExpHistory(path, clock=lambda: now)
        if second.total() != 1234.5 + 6789.0:
            raise AssertionError(f"回读数据不完整: {second.total()}")
        if second.bucket(_minute_of(_BASE)) != 6789.0:
            raise AssertionError(f"节流期间未刷新的增量不应提前落盘: {second.bucket(_minute_of(_BASE))}")
        if not first.flush(force=True):
            raise AssertionError("force=True 应落盘新增量")
        if ExpHistory(path, clock=lambda: now).bucket(_minute_of(_BASE)) != 6799.0:
            raise AssertionError("同一分钟应合并保存")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("retention_days") != 7.0 or "minutes" not in payload:
            raise AssertionError(f"落盘格式错误: {payload}")
        # 损坏文件容错：不抛异常，按空历史启动
        path.write_text("{not-json", encoding="utf-8")
        broken = ExpHistory(path, clock=lambda: now)
        if broken.total() != 0.0:
            raise AssertionError("损坏历史文件应按空历史处理")
        broken.add(50.0, when=_BASE)
        broken.flush(force=True)
        if ExpHistory(path, clock=lambda: now).total() != 50.0:
            raise AssertionError("损坏文件应可被新数据覆盖写回")
        # 旧于保留期的数据在读取时即被丢弃
        stale_path = Path(name) / "stale.json"
        old_minute = _minute_of(now) - 8 * 24 * 60
        stale_path.write_text(
            json.dumps({"version": 1, "minutes": {str(old_minute): 999.0, str(_minute_of(_BASE)): 5.0}}),
            encoding="utf-8",
        )
        loaded = ExpHistory(stale_path, clock=lambda: now)
        if loaded.total() != 5.0:
            raise AssertionError(f"加载时应丢弃超过 7 天的数据: {loaded.total()}")
        # 禁用持久化（path=None）不落盘
        disabled = ExpHistory(None, clock=lambda: now)
        disabled.add(7.0, when=_BASE)
        if disabled.flush(force=True) or disabled.total() != 7.0:
            raise AssertionError("path=None 时不应写盘且内存统计正常")
    return "持久化原子写/回读/节流、坏文件容错、加载清理过期、path=None 禁用正确"


def clear_history() -> str:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "exp_history.json"
        history = ExpHistory(path, clock=lambda: _BASE)
        history.add(10.0, when=_BASE)
        history.flush(force=True)
        history.clear(save=True)
        if history.total() != 0.0 or history.minute_range() is not None:
            raise AssertionError("clear 后内存应为空")
        if ExpHistory(path, clock=lambda: _BASE).total() != 0.0:
            raise AssertionError("clear 后落盘文件应为空")
    return "clear 清空内存与落盘文件"


TESTS = (
    ("add_window_series", add_window_and_series),
    ("retention", retention_seven_days),
    ("persistence", persistence_roundtrip),
    ("clear", clear_history),
)


def main() -> int:
    failed = 0
    for name, fn in TESTS:
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    print(f"RESULT {len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
