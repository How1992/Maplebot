"""经验统计核心（纯 Python、无 Qt / 无 IO）：累计收益、滑动窗口效率、ETA、击杀统计。

输入接口由组合根/UI 桥接层喂入：

    tracker.update(level=None, exp_value=None, exp_percent=None, max_exp=None,
                   now=..., paused=False)

- ``exp_percent`` 来自状态栏血蓝条 HSV/OCR 百分比；
- ``exp_value`` / ``max_exp`` / ``level`` 为可选精确值，缺失时自动退化为仅按百分比统计；
- 任何单帧异常跳变（如 OCR 抖动、瞬移式乱跳）需连续 ``confirm_frames`` 帧确认才计入；
- ``paused=True``、用户 ``set_suspended(True)``、接管/断流期间冻结累计与滑动窗口；
- 不读取文件、不依赖 Qt，可独立单元测试。
"""

from __future__ import annotations

import math
import time

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ExpState:
    """供 UI 渲染的只读统计快照。"""

    has_data: bool
    suspended: bool
    paused: bool
    waiting: bool
    level: int | None
    exp_value: float | None
    max_exp: float | None
    exp_percent: float | None
    session_sec: float
    total_gain_exp: float | None
    total_gain_pct: float | None
    rate_exp_10m: float | None
    rate_exp_30m: float | None
    rate_exp_1h: float | None
    rate_pct_10m: float | None
    rate_pct_30m: float | None
    rate_pct_1h: float | None
    avg_rate_exp: float | None
    avg_rate_pct: float | None
    eta_sec: float | None
    kills: int
    kills_per_hour: float | None
    samples: int


def _percent_looks_like_level_up(old: float | None, new: float | None) -> bool:
    """无 level 字段时，用「高百分比骤降到低百分比」判定合理升级跨级。"""
    return (
        old is not None
        and new is not None
        and old >= 50.0
        and new <= 30.0
        and new < old - 1e-6
    )


@dataclass(frozen=True)
class _Sample:
    level: int | None
    exp_value: float | None
    exp_percent: float | None
    max_exp: float | None


class ExpTracker:
    """经验/效率统计器；所有时间基于调用方传入的 ``now``（秒，单调时钟）。"""

    def __init__(
        self,
        *,
        window_short_sec: float = 600.0,
        window_mid_sec: float = 1800.0,
        window_long_sec: float = 3600.0,
        max_step_pct: float = 25.0,
        max_step_exp_ratio: float = 0.5,
        confirm_frames: int = 2,
        min_average_sec: float = 1.0,
        trend_limit: int = 240,
        point_interval_sec: float = 1.0,
    ) -> None:
        self.window_short_sec = float(window_short_sec)
        self.window_mid_sec = float(window_mid_sec)
        self.window_long_sec = float(window_long_sec)
        self.max_step_pct = float(max_step_pct)
        self.max_step_exp_ratio = float(max_step_exp_ratio)
        self.confirm_frames = max(1, int(confirm_frames))
        self.min_average_sec = float(min_average_sec)
        self.trend_limit = max(10, int(trend_limit))
        # 窗口/趋势队列按秒级最小间隔采样：高频 update() 不会把 1 小时参考点提前挤出队列。
        self.point_interval_sec = max(0.05, float(point_interval_sec))
        self.reset()

    # ---- 控制 -----------------------------------------------------------

    def reset(self) -> None:
        self._last_now: float | None = None
        self._active_sec = 0.0
        self._paused = False
        self._suspended = False
        self._baseline: _Sample | None = None
        self._pending: _Sample | None = None
        self._pending_count = 0
        self._total_exp: float | None = None
        self._total_pct: float | None = None
        self._level: int | None = None
        self._exp_value: float | None = None
        self._max_exp: float | None = None
        self._exp_pct: float | None = None
        self._kills = 0
        self._last_point_sec: float | None = None
        # 必须保留覆盖最长窗口（1 小时）的历史样本，否则 1h 滑动窗口永远缺参考点。
        needed = int(math.ceil(self.window_long_sec / self.point_interval_sec))
        self._points: deque[tuple[float, float | None, float | None]] = deque(
            maxlen=max(1024, needed + self.trend_limit * 4 + 16)
        )
        self._samples = 0
        self._waiting = True

    def set_suspended(self, suspended: bool, *, now: float | None = None) -> None:
        """用户手动暂停/恢复统计；恢复时重置基线，不把暂停期间的跳变算收益。"""
        suspended = bool(suspended)
        if suspended == self._suspended:
            return
        self._suspended = suspended
        if now is not None:
            self._last_now = float(now)
        self._reset_baseline()

    @property
    def suspended(self) -> bool:
        return self._suspended

    def record_kill(self, count: int = 1) -> None:
        """击杀计数接口（视觉/怪物死亡事件可按需注入）。"""
        try:
            value = int(count)
        except (TypeError, ValueError):
            return
        if value > 0:
            self._kills += value

    # ---- 输入 -----------------------------------------------------------

    def update(
        self,
        level: int | None = None,
        exp_value: float | None = None,
        exp_percent: float | None = None,
        max_exp: float | None = None,
        now: float | None = None,
        paused: bool = False,
    ) -> ExpState:
        now = time.monotonic() if now is None else float(now)
        dt = 0.0 if self._last_now is None else max(0.0, now - float(self._last_now))
        self._last_now = now
        paused = bool(paused) or self._suspended
        if paused:
            if not self._paused:
                # 暂停瞬间重置基线；恢复后第一帧只做新基线，不结算跨暂停跳变。
                self._reset_baseline()
            self._paused = True
            return self.snapshot(now)
        if self._paused:
            self._paused = False
            self._reset_baseline()
            dt = 0.0
        if self._baseline is not None:
            self._active_sec += dt

        sample = _Sample(
            level=None if level is None else int(level),
            exp_value=None if exp_value is None else float(exp_value),
            exp_percent=None if exp_percent is None else float(exp_percent),
            max_exp=None if max_exp is None else float(max_exp),
        )
        if sample.level is None and sample.exp_value is None and sample.exp_percent is None:
            return self.snapshot(now)
        if sample.exp_percent is not None:
            if not math.isfinite(sample.exp_percent) or not (-1.0 <= sample.exp_percent <= 101.0):
                return self.snapshot(now)
            sample = _Sample(
                sample.level,
                sample.exp_value,
                max(0.0, min(100.0, sample.exp_percent)),
                sample.max_exp,
            )
        if sample.exp_value is not None and (
            not math.isfinite(sample.exp_value) or sample.exp_value < 0.0
        ):
            return self.snapshot(now)
        if sample.max_exp is not None and (
            not math.isfinite(sample.max_exp) or sample.max_exp <= 0.0
        ):
            sample = _Sample(sample.level, sample.exp_value, sample.exp_percent, None)
        # OCR 慢通道短暂空窗时保留上次精确 EXP 基线，避免丢弃增量基准；
        # 但若当帧百分比/等级已明确发生合理升级（98%→2%），绝不能用旧高值覆盖新样本，
        # 否则等真实低 exp_value 回来会被误判成异常回落而卡死基线。
        level_raised = (
            sample.level is not None
            and self._baseline is not None
            and self._baseline.level is not None
            and sample.level > self._baseline.level
        )
        pct_level_up = (
            self._baseline is not None
            and _percent_looks_like_level_up(
                self._baseline.exp_percent, sample.exp_percent
            )
        )
        if (
            self._baseline is not None
            and sample.exp_value is None
            and self._baseline.exp_value is not None
            and not level_raised
            and not pct_level_up
        ):
            sample = _Sample(
                sample.level if sample.level is not None else self._baseline.level,
                self._baseline.exp_value,
                sample.exp_percent
                if sample.exp_percent is not None
                else self._baseline.exp_percent,
                sample.max_exp if sample.max_exp is not None else self._baseline.max_exp,
            )

        self._waiting = False
        if self._baseline is None:
            self._accept(sample, exp_gain=None, pct_gain=None)
            return self.snapshot(now)

        assessment = self._assess(self._baseline, sample)
        if assessment[0] in ("normal", "levelup"):
            _, exp_gain, pct_gain = assessment
            self._pending = None
            self._pending_count = 0
            self._accept(sample, exp_gain=exp_gain, pct_gain=pct_gain)
            return self.snapshot(now)

        # 异常跳变（OCR 抖动/瞬移式乱跳）：连续 confirm_frames 帧一致才接受；
        # 若稳定低于旧基线（如跨级后只有 exp_value 无 max_exp/level），重建基线不计负收益。
        if self._pending is not None and self._same_sample(self._pending, sample):
            self._pending_count += 1
        else:
            self._pending = sample
            self._pending_count = 1
        if self._pending_count >= self.confirm_frames:
            res = self._assess(self._baseline, sample, confirmed=True)
            self._pending = None
            self._pending_count = 0
            if res[0] in ("levelup", "normal", "confirmed", "rebased"):
                _, exp_gain, pct_gain = res
                self._accept(sample, exp_gain=exp_gain, pct_gain=pct_gain)
        return self.snapshot(now)

    # ---- 样本判定与累计 -------------------------------------------------

    @staticmethod
    def _same_sample(a: _Sample, b: _Sample) -> bool:
        def same(x, y, tol: float) -> bool:
            if x is None or y is None:
                return x is None and y is None
            return abs(x - y) <= tol

        # 百分比来自色条 HSV，跨级确认期间会有小数级抖动；精确 exp_value 仍要求一致。
        return (
            a.level == b.level
            and same(a.exp_value, b.exp_value, 1e-6)
            and same(a.exp_percent, b.exp_percent, 1.0)
            and same(a.max_exp, b.max_exp, 1.0)
        )

    def _reset_baseline(self) -> None:
        self._baseline = None
        self._pending = None
        self._pending_count = 0

    def _assess(
        self, old: _Sample, new: _Sample, *, confirmed: bool = False
    ) -> tuple[str, float | None, float | None]:
        """比较新旧样本，返回 (类型, exp 增量, pct 增量)。"""
        level_up = (
            old.level is not None
            and new.level is not None
            and new.level > old.level
        )
        old_pct = old.exp_percent
        new_pct = new.exp_percent
        old_val = old.exp_value
        new_val = new.exp_value
        pct_drop = (
            old_pct is not None and new_pct is not None and new_pct < old_pct - 1e-6
        )
        val_drop = (
            old_val is not None and new_val is not None and new_val < old_val - 1e-6
        )
        # 无等级字段时，合理升级：从高百分比掉到低百分比（如 98% → 2%）。
        if not level_up and pct_drop:
            if _percent_looks_like_level_up(old_pct, new_pct):
                level_up = True
            elif old.max_exp and old_val is not None and new_val is not None:
                old_ratio = old_val / old.max_exp
                new_ratio = new_val / old.max_exp
                if old_ratio >= 0.5 and new_ratio <= 0.3:
                    level_up = True

        if level_up:
            exp_gain: float | None = None
            if old_val is not None and (old_max := old.max_exp):
                remaining = max(0.0, old_max - old_val)
                if new_val is not None:
                    exp_gain = remaining + new_val
                elif new.exp_percent is not None and new.max_exp:
                    exp_gain = remaining + new.max_exp * new.exp_percent / 100.0
            elif new_pct is not None and old_pct is not None:
                exp_gain = None
            pct_gain: float | None = None
            if old_pct is not None and new_pct is not None:
                pct_gain = max(0.0, 100.0 - old_pct) + new_pct
            return "levelup", exp_gain, pct_gain

        # 非升级的负向跳变：单帧按异常过滤；连续 confirm_frames 帧稳定低于旧基线时
        # 允许重建基线（不计负收益），避免跨级且 max_exp/level 缺失时基线永久卡在高值。
        if pct_drop or val_drop:
            if confirmed:
                return "rebased", None, None
            return "abnormal", None, None

        exp_gain = None
        if old_val is not None and new_val is not None:
            exp_gain = new_val - old_val
        pct_gain = None
        if old_pct is not None and new_pct is not None:
            pct_gain = new_pct - old_pct

        # 单步增幅超过合理上限：需确认帧才计入。
        abnormal = False
        if not confirmed:
            if pct_gain is not None and pct_gain > self.max_step_pct:
                abnormal = True
            if exp_gain is not None and old.max_exp:
                if exp_gain > self.max_step_exp_ratio * old.max_exp:
                    abnormal = True
            elif exp_gain is not None and pct_gain is None and exp_gain > 0.0:
                # 只有绝对值时无法按比例判定，放宽为不拦截。
                pass
        if abnormal:
            return "abnormal", None, None
        return ("confirmed" if confirmed else "normal"), exp_gain, pct_gain

    def _accept(
        self,
        sample: _Sample,
        *,
        exp_gain: float | None,
        pct_gain: float | None,
    ) -> None:
        self._baseline = sample
        self._samples += 1
        if sample.level is not None:
            self._level = sample.level
        if sample.exp_value is not None:
            self._exp_value = sample.exp_value
        if sample.max_exp is not None:
            self._max_exp = sample.max_exp
        if sample.exp_percent is not None:
            self._exp_pct = sample.exp_percent
        if exp_gain is not None or (
            self._total_exp is None and sample.exp_value is not None
        ):
            self._total_exp = (self._total_exp or 0.0) + max(0.0, exp_gain or 0.0)
        if pct_gain is not None or (
            self._total_pct is None and sample.exp_percent is not None
        ):
            self._total_pct = (self._total_pct or 0.0) + max(0.0, pct_gain or 0.0)
        if (
            self._last_point_sec is None
            or self._active_sec - self._last_point_sec >= self.point_interval_sec - 1e-9
        ):
            self._points.append((self._active_sec, self._total_exp, self._total_pct))
            self._last_point_sec = self._active_sec

    # ---- 输出与计算 -----------------------------------------------------

    def _rate(
        self, window_sec: float, *, metric: str
    ) -> float | None:
        points = list(self._points)
        if len(points) < 2 or self._active_sec <= 0.0:
            return None
        total = self._total_exp if metric == "exp" else self._total_pct
        if total is None:
            return None
        target = self._active_sec - float(window_sec)
        ref: tuple[float, float | None, float | None] | None = None
        for point in points:
            if point[0] <= target + 1e-6:
                ref = point
            else:
                break
        # 没有覆盖完整窗口的历史样本时如实返回 None，避免用不足窗口的数据伪装。
        if ref is None or ref[0] > target + 1e-6:
            return None
        ref_total = ref[1] if metric == "exp" else ref[2]
        if ref_total is None:
            return None
        span = self._active_sec - ref[0]
        if span <= 0.0:
            return None
        return (total - ref_total) / span * 3600.0

    def _average_rate(self, *, metric: str) -> float | None:
        if self._active_sec < self.min_average_sec:
            return None
        total = self._total_exp if metric == "exp" else self._total_pct
        if total is None:
            return None
        return total / self._active_sec * 3600.0

    def snapshot(self, now: float | None = None) -> ExpState:
        rate_exp_10m = self._rate(self.window_short_sec, metric="exp")
        rate_exp_30m = self._rate(self.window_mid_sec, metric="exp")
        rate_exp_1h = self._rate(self.window_long_sec, metric="exp")
        rate_pct_10m = self._rate(self.window_short_sec, metric="pct")
        rate_pct_30m = self._rate(self.window_mid_sec, metric="pct")
        rate_pct_1h = self._rate(self.window_long_sec, metric="pct")
        avg_exp = self._average_rate(metric="exp")
        avg_pct = self._average_rate(metric="pct")

        eta_sec: float | None = None
        pct_rate = rate_pct_1h if rate_pct_1h is not None else rate_pct_10m
        if pct_rate is None or pct_rate <= 0.0:
            pct_rate = avg_pct
        if self._exp_pct is not None and pct_rate is not None and pct_rate > 0.0:
            remaining = max(0.0, 100.0 - self._exp_pct)
            eta_sec = remaining / pct_rate * 3600.0
        elif (
            self._exp_value is not None
            and self._max_exp is not None
            and self._max_exp > 0.0
        ):
            exp_rate = (
                rate_exp_1h
                if rate_exp_1h is not None
                else (rate_exp_10m if rate_exp_10m is not None else avg_exp)
            )
            if exp_rate is not None and exp_rate > 0.0:
                remaining = max(0.0, self._max_exp - self._exp_value)
                eta_sec = remaining / exp_rate * 3600.0

        kills_per_hour = None
        if self._active_sec >= self.min_average_sec:
            kills_per_hour = self._kills / self._active_sec * 3600.0

        return ExpState(
            has_data=self._baseline is not None or self._samples > 0,
            suspended=self._suspended,
            paused=self._paused,
            waiting=self._waiting,
            level=self._level,
            exp_value=self._exp_value,
            max_exp=self._max_exp,
            exp_percent=self._exp_pct,
            session_sec=float(self._active_sec),
            total_gain_exp=self._total_exp,
            total_gain_pct=self._total_pct,
            rate_exp_10m=rate_exp_10m,
            rate_exp_30m=rate_exp_30m,
            rate_exp_1h=rate_exp_1h,
            rate_pct_10m=rate_pct_10m,
            rate_pct_30m=rate_pct_30m,
            rate_pct_1h=rate_pct_1h,
            avg_rate_exp=avg_exp,
            avg_rate_pct=avg_pct,
            eta_sec=eta_sec,
            kills=self._kills,
            kills_per_hour=kills_per_hour,
            samples=self._samples,
        )

    def trend(self, limit: int = 180) -> list[float]:
        """返回最近累计收益点（优先精确 EXP 数值，其次百分比），用于迷你趋势图。"""
        points = list(self._points)[-max(2, int(limit)):]
        values: list[float] = []
        for _, total_exp, total_pct in points:
            value = total_exp if total_exp is not None else total_pct
            if value is not None:
                values.append(float(value))
        return values

    def hourly_trend(self, limit: int = 180) -> list[float]:
        """返回最近「每小时获取经验」趋势点（EXP/h，精确 EXP 数值）。

        每个历史点按滚动 1 小时窗口计算 ``增量 / 时间跨度 * 3600``；
        会话不足 1 小时时以最早的有效样本为起点按会话至今折算，
        避免前 1 小时没有趋势数据。
        """
        points = [
            (float(t), float(total_exp))
            for t, total_exp, _ in self._points
            if total_exp is not None
        ]
        if len(points) < 2:
            return []
        window_sec = self.window_long_sec
        left = 0
        values: list[float] = []
        for index in range(1, len(points)):
            now, total = points[index]
            target = now - window_sec
            while left + 1 < index and points[left + 1][0] <= target + 1e-6:
                left += 1
            ref_t, ref_total = points[left]
            span = now - ref_t
            if span <= 0.0:
                continue
            values.append(max(0.0, (total - ref_total) / span * 3600.0))
        if limit > 0:
            values = values[-int(limit):]
        return values
