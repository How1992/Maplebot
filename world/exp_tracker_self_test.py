"""经验统计核心自检：累计、升级、滑动窗口、异常跳变过滤、暂停与重置。"""

from __future__ import annotations

from world.exp_tracker import ExpTracker


def accumulation_and_rates() -> str:
    tracker = ExpTracker()
    # 初始基线 5% = 50/1000 EXP
    tracker.update(level=1, exp_value=50.0, max_exp=1000.0, exp_percent=5.0, now=0.0)
    tracker.update(level=1, exp_value=51.0, max_exp=1000.0, exp_percent=5.1, now=10.0)
    state = tracker.snapshot(10.0)
    if abs(state.total_gain_pct - 0.1) > 1e-6 or abs(state.total_gain_exp - 1.0) > 1e-6:
        raise AssertionError(f"累计收益错误: {state}")
    if any(
        value is not None
        for value in (
            state.rate_pct_10m,
            state.rate_exp_10m,
            state.rate_pct_30m,
            state.rate_exp_30m,
            state.rate_pct_1h,
            state.rate_exp_1h,
        )
    ):
        raise AssertionError(f"窗口样本不足时必须返回 None: {state}")
    if state.avg_rate_pct is None or abs(state.avg_rate_pct - 36.0) > 1e-6:
        raise AssertionError(f"平均百分比效率错误: {state.avg_rate_pct}")
    if state.avg_rate_exp is None or abs(state.avg_rate_exp - 360.0) > 1e-6:
        raise AssertionError(f"平均 EXP 效率错误: {state.avg_rate_exp}")
    # 线性增长 0.01%/s = 36%/h = 360 EXP/h，持续到 1 小时以上验证 10m/30m/1h 窗口
    for second in range(20, 3621, 10):
        pct = 5.0 + second * 0.01
        exp = 50.0 + second * 0.1
        tracker.update(
            level=1,
            exp_value=exp,
            max_exp=1000.0,
            exp_percent=pct,
            now=float(second),
        )
        if second == 620:
            mid = tracker.snapshot(float(second))
            if mid.rate_pct_10m is None or abs(mid.rate_pct_10m - 36.0) > 1e-6:
                raise AssertionError(f"10 分钟滑动窗口效率错误: {mid.rate_pct_10m}")
            if mid.rate_exp_10m is None or abs(mid.rate_exp_10m - 360.0) > 1e-6:
                raise AssertionError(f"10 分钟 EXP 效率错误: {mid.rate_exp_10m}")
            if mid.rate_pct_30m is not None or mid.rate_pct_1h is not None:
                raise AssertionError("30m/1h 窗口时间跨度不足时必须返回 None")
        if second == 1820:
            half = tracker.snapshot(float(second))
            if half.rate_pct_30m is None or abs(half.rate_pct_30m - 36.0) > 1e-6:
                raise AssertionError(f"30 分钟滑动窗口效率错误: {half.rate_pct_30m}")
            if half.rate_exp_30m is None or abs(half.rate_exp_30m - 360.0) > 1e-6:
                raise AssertionError(f"30 分钟 EXP 效率错误: {half.rate_exp_30m}")
            if half.rate_pct_1h is not None:
                raise AssertionError("1h 窗口时间跨度不足时必须返回 None")
    state = tracker.snapshot(3620.0)
    if state.rate_pct_1h is None or abs(state.rate_pct_1h - 36.0) > 1e-6:
        raise AssertionError(f"1 小时滑动窗口效率错误: {state.rate_pct_1h}")
    if state.rate_exp_1h is None or abs(state.rate_exp_1h - 360.0) > 1e-6:
        raise AssertionError(f"1 小时 EXP 效率错误: {state.rate_exp_1h}")
    if state.eta_sec is None or state.eta_sec <= 0:
        raise AssertionError("应基于斜率估算升级 ETA")
    # OCR 慢通道空窗：短时缺失 exp_value 不应丢失精确 EXP 增量基线
    gap = ExpTracker()
    gap.update(level=1, exp_value=100.0, max_exp=1000.0, exp_percent=10.0, now=0.0)
    gap.update(exp_percent=10.5, now=1.0)  # 只有百分比，OCR 暂时缺失
    gap.update(level=1, exp_value=110.0, max_exp=1000.0, exp_percent=11.0, now=2.0)
    gap_state = gap.snapshot(2.0)
    if gap_state.total_gain_exp is None or abs(gap_state.total_gain_exp - 10.0) > 1e-6:
        raise AssertionError(f"OCR 空窗期间精确 EXP 增量丢失: {gap_state.total_gain_exp}")
    return "累计/10m·30m·1h滑窗/短窗None/ETA/平均效率/OCR空窗精确累计正确"


def level_up_and_glitch_filter() -> str:
    tracker = ExpTracker(confirm_frames=2)
    tracker.update(level=1, exp_value=100.0, max_exp=1000.0, exp_percent=10.0, now=0.0)
    # 单帧 OCR 乱跳（10%→99% 超过单步上限 25%）：第一帧先挂起不计入
    tracker.update(level=1, exp_value=990.0, max_exp=1000.0, exp_percent=99.0, now=1.0)
    state = tracker.snapshot(1.0)
    if state.total_gain_pct not in (None, 0.0):
        raise AssertionError(f"单帧异常跳变不应计入收益: {state.total_gain_pct}")
    # 下一帧恢复：挂起样本被丢弃，仍不产生收益
    tracker.update(level=1, exp_value=100.0, max_exp=1000.0, exp_percent=10.0, now=2.0)
    if (tracker.snapshot(2.0).total_gain_pct or 0.0) != 0.0:
        raise AssertionError("回归正常值不应累计异常收益")
    # 连续两帧一致的跳变确认后接受（10%→20%）
    tracker.update(level=1, exp_value=600.0, max_exp=1000.0, exp_percent=60.0, now=3.0)
    tracker.update(level=1, exp_value=600.0, max_exp=1000.0, exp_percent=60.0, now=4.0)
    state = tracker.snapshot(4.0)
    if state.exp_percent != 60.0:
        raise AssertionError(f"连续两帧一致的跳变应确认接受: {state.exp_percent}")

    # 合理升级（98%→2%，等级 +1）：按 old_remaining + new_exp 累计
    up = ExpTracker(confirm_frames=2)
    up.update(level=1, exp_value=980.0, max_exp=1000.0, exp_percent=98.0, now=0.0)
    up.update(level=2, exp_value=20.0, max_exp=1000.0, exp_percent=2.0, now=1.0)
    state = up.snapshot(1.0)
    expected_pct = (100.0 - 98.0) + 2.0
    if state.total_gain_pct is None or abs(state.total_gain_pct - expected_pct) > 1e-6:
        raise AssertionError(f"升级累计百分比错误: {state.total_gain_pct} 期望 {expected_pct}")
    if state.total_gain_exp is None or abs(state.total_gain_exp - 40.0) > 1e-6:
        raise AssertionError(f"升级累计经验错误: {state.total_gain_exp}")
    if state.level != 2:
        raise AssertionError(f"等级未更新: {state.level}")
    return "单帧异常跳变过滤、两帧确认接受、升级跨级累计正确"


def pause_resume_and_reset() -> str:
    tracker = ExpTracker(confirm_frames=2)
    tracker.update(level=1, exp_value=100.0, max_exp=1000.0, exp_percent=10.0, now=0.0)
    tracker.update(level=1, exp_value=200.0, max_exp=1000.0, exp_percent=20.0, now=10.0)
    before = tracker.snapshot(10.0)
    # 引擎暂停/接管期间冻结：不累计时长与收益
    tracker.update(level=1, exp_value=500.0, max_exp=1000.0, exp_percent=50.0, now=20.0, paused=True)
    paused = tracker.snapshot(20.0)
    if paused.session_sec != before.session_sec or paused.total_gain_pct != before.total_gain_pct:
        raise AssertionError(f"暂停期间统计不应变化: {paused}")
    # 恢复后第一帧只做新基线，不结算暂停前后差值
    tracker.update(level=1, exp_value=510.0, max_exp=1000.0, exp_percent=51.0, now=30.0)
    resumed = tracker.snapshot(30.0)
    if abs(resumed.total_gain_pct - before.total_gain_pct) > 1e-6:
        raise AssertionError(f"恢复后不应计入暂停期间跳变: {resumed.total_gain_pct}")
    # 用户手动暂停统计
    tracker.set_suspended(True, now=31.0)
    tracker.update(level=1, exp_value=600.0, max_exp=1000.0, exp_percent=60.0, now=40.0)
    if abs(tracker.snapshot(40.0).total_gain_pct - before.total_gain_pct) > 1e-6:
        raise AssertionError("用户暂停统计期间不应计入收益")
    tracker.set_suspended(False, now=41.0)
    tracker.update(level=1, exp_value=610.0, max_exp=1000.0, exp_percent=61.0, now=50.0)
    tracker.record_kill(3)
    after = tracker.snapshot(50.0)
    if after.kills != 3 or after.kills_per_hour is None:
        raise AssertionError(f"击杀统计错误: {after.kills}/{after.kills_per_hour}")
    tracker.reset()
    fresh = tracker.snapshot(50.0)
    if fresh.has_data or fresh.total_gain_pct is not None or fresh.kills != 0:
        raise AssertionError(f"重置后应清空全部统计: {fresh}")
    return "暂停/恢复重置基线、用户暂停冻结、击杀统计与 reset 正确"


def no_data_and_percent_only() -> str:
    tracker = ExpTracker()
    empty = tracker.snapshot(0.0)
    if empty.has_data or not empty.waiting:
        raise AssertionError(f"未接入经验源时应为等待状态: {empty}")
    # 只有百分比（无 level/exp_value/max_exp）也应正常统计
    tracker.update(exp_percent=10.0, now=1.0)
    tracker.update(exp_percent=12.5, now=11.0)
    state = tracker.snapshot(11.0)
    if state.total_gain_pct is None or abs(state.total_gain_pct - 2.5) > 1e-6:
        raise AssertionError(f"仅百分比模式累计错误: {state}")
    if state.total_gain_exp is not None:
        raise AssertionError("无经验数值输入时累计经验应保持 None")
    # 98%→2% 且无 level 字段：识别为合理升级
    up = ExpTracker(confirm_frames=2)
    up.update(exp_percent=98.0, now=0.0)
    up.update(exp_percent=2.0, now=1.0)
    state = up.snapshot(1.0)
    expected = (100.0 - 98.0) + 2.0
    if state.total_gain_pct is None or abs(state.total_gain_pct - expected) > 1e-6:
        raise AssertionError(f"仅百分比模式升级累计错误: {state.total_gain_pct}")
    return "等待识别态、仅百分比统计与无等级升级识别正确"


def cross_level_without_max_exp() -> str:
    """无 max_exp/level 时连续确认的低 exp_value 必须重建基线，不能卡死在旧高值。"""
    tracker = ExpTracker(confirm_frames=2)
    tracker.update(exp_value=180000.0, now=0.0)
    tracker.update(exp_value=3000.0, exp_percent=2.0, now=1.0)  # 单帧先挂起，不计负收益
    first = tracker.snapshot(1.0)
    if first.total_gain_exp not in (None, 0.0):
        raise AssertionError(f"单帧跨级回落不应计负收益: {first.total_gain_exp}")
    # 第二帧 exp_value 一致、百分比允许 HSV 小幅抖动（2.0→2.1）也应确认重建基线
    tracker.update(exp_value=3000.0, exp_percent=2.1, now=2.0)
    rebased = tracker.snapshot(2.0)
    if rebased.total_gain_exp not in (None, 0.0):
        raise AssertionError(f"基线重建不应计负收益: {rebased.total_gain_exp}")
    if tracker._baseline is None or tracker._baseline.exp_value != 3000.0:  # noqa: SLF001
        raise AssertionError(f"基线应重建到 3000，而不是卡死旧高值: {tracker._baseline}")
    tracker.update(exp_value=3120.0, now=3.0)
    after = tracker.snapshot(3.0)
    if after.total_gain_exp is None or abs(after.total_gain_exp - 120.0) > 1e-6:
        raise AssertionError(f"重建基线后应从 3000 正常累计增量: {after.total_gain_exp}")
    return "无 max_exp/level 跨级连续确认后重建基线并继续累计"


def slow_ocr_levelup_race() -> str:
    """OCR 空窗期间百分比升级，不得用旧高 exp_value 覆盖新样本；低值回来后正常接管。"""
    tracker = ExpTracker(confirm_frames=2)
    tracker.update(exp_value=180000.0, exp_percent=98.0, now=0.0)
    tracker.update(exp_percent=2.0, now=1.0)  # OCR 慢通道空窗 + 合理升级
    state = tracker.snapshot(1.0)
    if tracker._baseline is None or tracker._baseline.exp_value is not None:  # noqa: SLF001
        raise AssertionError(f"升级帧不应回填旧高 exp_value: {tracker._baseline}")
    if abs(state.total_gain_pct - 4.0) > 1e-6:
        raise AssertionError(f"升级跨级百分比累计错误: {state.total_gain_pct}")
    tracker.update(exp_value=3000.0, exp_percent=2.0, now=2.0)  # 真实低值回来
    taken = tracker.snapshot(2.0)
    if taken.exp_value != 3000.0 or taken.total_gain_exp not in (None, 0.0):
        raise AssertionError(f"真实低 exp_value 应正常接管而非异常回落: {taken}")
    tracker.update(exp_value=3200.0, exp_percent=2.0, now=3.0)
    after = tracker.snapshot(3.0)
    if after.total_gain_exp is None or abs(after.total_gain_exp - 200.0) > 1e-6:
        raise AssertionError(f"升级后低值基线应正常累计: {after.total_gain_exp}")
    return "OCR 空窗升级竞态修复：低 exp_value 正常接管并继续累计"


def high_freq_point_sampling() -> str:
    """高频 update 时窗口/趋势队列按 point_interval_sec 采样，避免 1h 参考点被提前挤出。"""
    tracker = ExpTracker(point_interval_sec=1.0, confirm_frames=1)
    tracker.update(exp_value=100.0, exp_percent=1.0, now=0.0)
    for step in range(1, 31):  # 3 秒内 30 次高频调用
        now = step * 0.1
        tracker.update(exp_value=100.0 + step, exp_percent=1.0 + step * 0.01, now=now)
    point_count = len(tracker._points)  # noqa: SLF001
    if point_count > 5:
        raise AssertionError(f"高频调用应按 1s 采样，不应写满 30 个点: {point_count}")
    if tracker._points.maxlen is None or tracker._points.maxlen < 3600:  # noqa: SLF001
        raise AssertionError(f"1h 窗口队列容量不足: {tracker._points.maxlen}")  # noqa: SLF001
    return f"3s 内 30 次 update 仅采样 {point_count} 点，1h 容量={tracker._points.maxlen}"


def minute_gain_buckets() -> str:
    """每分钟经验曲线：按会话分钟分桶累加 EXP，含当前未满 1 分钟的部分。"""
    tracker = ExpTracker(confirm_frames=1)
    tracker.update(exp_value=0.0, now=0.0)
    # 第 1 分钟获得 60 EXP
    for second in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0):
        tracker.update(exp_value=second, now=second)
    first = tracker.minute_gains()
    if len(first) != 1 or abs(first[0] - 60.0) > 1e-6:
        raise AssertionError(f"第 1 分钟应统计 60 EXP: {first}")
    # 第 2 分钟提速到 2 EXP/s，共获得 120 EXP
    for second in (70.0, 80.0, 90.0, 100.0, 110.0, 120.0):
        tracker.update(exp_value=60.0 + (second - 60.0) * 2.0, now=second)
    two = tracker.minute_gains()
    if len(two) != 2 or abs(two[0] - 60.0) > 1e-6 or abs(two[1] - 120.0) > 1e-6:
        raise AssertionError(f"第 2 分钟应单独统计 120 EXP: {two}")
    # 第 3 分钟仅过去一半、获得 60 EXP，也应计入当前分钟
    tracker.update(exp_value=240.0, now=150.0)
    three = tracker.minute_gains()
    if len(three) != 3 or abs(three[2] - 60.0) > 1e-6:
        raise AssertionError(f"当前未满 1 分钟应计入当前分钟: {three}")
    recent = tracker.minute_gains(window=2)
    if (
        len(recent) != 2
        or abs(recent[0] - 120.0) > 1e-6
        or abs(recent[1] - 60.0) > 1e-6
    ):
        raise AssertionError(f"每分钟统计 window 未按最近分钟截取: {recent}")
    # 长时间无收益后应滚动为最近 60 分钟窗口（缺失分钟补 0）
    tracker.update(exp_value=240.0, now=3960.0)
    rolled = tracker.minute_gains()
    if len(rolled) != 60 or any(value != 0.0 for value in rolled):
        raise AssertionError(f"60 分钟滚动窗口未正确补零/滑出旧数据: {len(rolled)} {rolled[:4]}")
    return "每分钟经验曲线：按会话分钟分桶、跨分钟不串桶、当前分钟与 60m 滚动窗口正确"


def ocr_exp_digit_misread_filter() -> str:
    """复现截图 bug：EXP OCR 多位误读（532325→5598685）不得被计成几百万收益。

    百分比来自色条填充（连续可信），EXP 整数来自 OCR：用 exp_value/exp_percent 推出的
    每级所需经验必须与既有估计一致，且单步 EXP 增量必须与同帧百分比增量吻合。
    """
    tracker = ExpTracker(confirm_frames=2)
    # 建立每级上限估计：532325 / 46.10% ≈ 1,154,718 EXP
    tracker.update(exp_value=532325.0, exp_percent=46.10, now=0.0)
    tracker.update(exp_value=532825.0, exp_percent=46.15, now=1.0)
    # 单帧 OCR 多读一位：5598685 / 46.15% ≈ 12.1M，与估计矛盾 → 沿用上次可信值与 0 收益
    tracker.update(exp_value=5598685.0, exp_percent=46.15, now=2.0)
    spike = tracker.snapshot(2.0)
    if spike.total_gain_exp is None or abs(spike.total_gain_exp - 500.0) > 1e-6:
        raise AssertionError(f"单帧多位误读不应计入收益: {spike.total_gain_exp}")
    if tracker._baseline is None or tracker._baseline.exp_value != 532825.0:  # noqa: SLF001
        raise AssertionError(f"误读帧应沿用上次可信 EXP: {tracker._baseline}")
    # 恢复正常读数后继续正常累计
    tracker.update(exp_value=533325.0, exp_percent=46.20, now=3.0)
    after = tracker.snapshot(3.0)
    if after.total_gain_exp is None or abs(after.total_gain_exp - 1000.0) > 1e-6:
        raise AssertionError(f"误读帧后应继续正常累计: {after.total_gain_exp}")
    if after.avg_rate_exp is None or after.avg_rate_exp > 5_000_000:
        raise AssertionError(f"效率不应出现几千万 EXP/h: {after.avg_rate_exp}")
    gains = tracker.minute_gains()
    if not gains or abs(sum(gains) - 1000.0) > 1e-6:
        raise AssertionError(f"分钟曲线不得出现几百万假尖峰: {gains}")
    # 中等幅度数字误读（+9%，仍在每级上限容差内）：由「增量必须与百分比增量吻合」拦截
    tracker.update(exp_value=580000.0, exp_percent=46.20, now=4.0)
    mid = tracker.snapshot(4.0)
    if mid.total_gain_exp is None or abs(mid.total_gain_exp - 1000.0) > 1e-6:
        raise AssertionError(f"与百分比不吻合的增量不应计入: {mid.total_gain_exp}")
    tracker.update(exp_value=533825.0, exp_percent=46.25, now=5.0)
    recovered = tracker.snapshot(5.0)
    if recovered.total_gain_exp is None or abs(recovered.total_gain_exp - 1500.0) > 1e-6:
        raise AssertionError(f"异常帧后应恢复累计: {recovered.total_gain_exp}")
    # 持续多帧误读：即使被确认成新基线也不得计收益（只能重建基线）
    stubborn = ExpTracker(confirm_frames=2)
    stubborn.update(exp_value=532325.0, exp_percent=46.10, now=0.0)
    for step in range(1, 12):
        stubborn.update(exp_value=5598685.0, exp_percent=46.10, now=float(step))
    st = stubborn.snapshot(12.0)
    if st.total_gain_exp not in (None, 0.0):
        raise AssertionError(f"持续误读也不能计成几百万收益: {st.total_gain_exp}")
    return "OCR 多位/中等误读拦截、持续误读仅重建基线、效率与分钟曲线无假尖峰"


TESTS = (
    ("accumulation_rates", accumulation_and_rates),
    ("levelup_glitch", level_up_and_glitch_filter),
    ("pause_reset", pause_resume_and_reset),
    ("no_data_percent", no_data_and_percent_only),
    ("cross_level_no_max", cross_level_without_max_exp),
    ("slow_ocr_levelup", slow_ocr_levelup_race),
    ("high_freq_sampling", high_freq_point_sampling),
    ("minute_gains", minute_gain_buckets),
    ("ocr_exp_misread", ocr_exp_digit_misread_filter),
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
