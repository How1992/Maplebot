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
        # 每级所需经验自校准 + 与百分比增量交叉校验（拦截 OCR 多位/错位误读，如 532325）
        estimate_min_pct: float = 5.0,
        max_exp_est_tol: float = 0.35,
        pct_consistency_tol: float = 3.0,
        recalibrate_frames: int = 5,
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
        self.estimate_min_pct = max(0.5, float(estimate_min_pct))
        self.max_exp_est_tol = max(0.05, float(max_exp_est_tol))
        self.pct_consistency_tol = max(0.5, float(pct_consistency_tol))
        self.recalibrate_frames = max(1, int(recalibrate_frames))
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
        self._minute_buckets: dict[int, float] = {}
        self._last_point_sec: float | None = None
        # 每级所需经验估计（由 exp_value / exp_percent 一致样本自校准），用于交叉校验；
        # 用户重置统计时清空，暂停/恢复不动（同一等级通常不变）。
        self._max_exp_est: float | None = None
        self._mismatch_value: float | None = None
        self._mismatch_count = 0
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

        # 精确 EXP 与百分比/等级上限交叉校验：拦截 OCR 多位/错位误读造成的假收益。
        sample = self._screen_exp_value(self._baseline, sample)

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
        self._mismatch_value = None
        self._mismatch_count = 0

    # ---- 每级所需经验估计与精确 EXP 交叉校验 -----------------------------

    def _implied_max_exp(self, sample: _Sample) -> float | None:
        """由同一样本的 exp_value / exp_percent 反推该等级所需总经验；样本信息不足返回 None。"""
        if (
            sample.exp_value is None
            or sample.exp_percent is None
            or sample.exp_value <= 0.0
            or sample.exp_percent < self.estimate_min_pct
        ):
            return None
        return sample.exp_value * 100.0 / float(sample.exp_percent)

    def _update_max_exp_est(self, sample: _Sample) -> None:
        implied = self._implied_max_exp(sample)
        if implied is None or not math.isfinite(implied) or implied <= 0.0:
            return
        est = self._max_exp_est
        if est is None or abs(implied / est - 1.0) > self.max_exp_est_tol:
            # 首次建立，或换了等级上限（连续确认后的重建基线）
            self._max_exp_est = implied
        else:
            # 同等级内小幅平滑，降低百分比读数分辨率带来的噪声
            self._max_exp_est = est * 0.8 + implied * 0.2

    def _screen_exp_value(self, baseline: _Sample, sample: _Sample) -> _Sample:
        """交叉校验精确 EXP：拦截 OCR 多位/错位误读（百分比来自色条填充，连续可信）。

        若样本的 exp_value/exp_percent 推出的每级上限与既有估计偏离超过容差，说明这一帧
        精确数字不可信：沿用基线数值（百分比仍按本帧更新），本次不产生任何收益。
        连续 ``recalibrate_frames`` 帧保持同一异常值时才放行（由 ``_assess`` 的单步上限
        转成重建基线、同样不计收益），避免误读被永久锁死后无法自愈。
        """
        if sample.exp_value is None or baseline.exp_value is None:
            return sample
        if (
            self._mismatch_value is not None
            and baseline.exp_value is not None
            and abs(baseline.exp_value - self._mismatch_value)
            <= max(1.0, abs(self._mismatch_value) * 0.01)
        ):
            # 上一次异常值已被确认并重建为基线（校准完成），清空跟踪
            self._mismatch_value = None
            self._mismatch_count = 0
        delta = sample.exp_value - baseline.exp_value
        if delta <= 1e-6:
            # 不变/回落交给 _assess 判定（升级或重建基线，不会凭空产生正收益）
            self._mismatch_value = None
            self._mismatch_count = 0
            return sample
        if (
            sample.level is not None
            and baseline.level is not None
            and sample.level > baseline.level
        ):
            self._mismatch_value = None
            self._mismatch_count = 0
            return sample
        est = self._max_exp_est or self._implied_max_exp(baseline) or baseline.max_exp
        candidate_est = self._implied_max_exp(sample)
        if not est or est <= 0.0 or candidate_est is None:
            return sample
        if abs(candidate_est / est - 1.0) <= self.max_exp_est_tol:
            self._mismatch_value = None
            self._mismatch_count = 0
            return sample
        if (
            self._mismatch_value is not None
            and abs(sample.exp_value - self._mismatch_value)
            <= max(1.0, abs(self._mismatch_value) * 0.01)
        ):
            self._mismatch_count += 1
        else:
            self._mismatch_value = float(sample.exp_value)
            self._mismatch_count = 1
        if self._mismatch_count >= self.recalibrate_frames:
            # 连续多帧保持同一异常值：放行给 _assess 按单步上限转成重建基线（不计收益），
            # 等基线确实切过去后由上面的「校准完成」分支清空计数。
            return sample
        return _Sample(
            sample.level, baseline.exp_value, sample.exp_percent, sample.max_exp
        )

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

        # 单步精确 EXP 增量不可能超过一个等级所需的量：超过单步上限（或与同帧百分比增量
        # 明显矛盾）一律按异常处理；即使连续确认也只能重建基线，绝不能把误读计成收益。
        est_max = self._max_exp_est or old.max_exp or self._implied_max_exp(old)
        if est_max is not None and est_max > 0.0 and exp_gain is not None:
            if exp_gain > self.max_step_exp_ratio * est_max:
                return ("rebased" if confirmed else "abnormal"), None, None
            if pct_gain is not None:
                expected_pct = exp_gain / est_max * 100.0
                pct_tol = max(self.pct_consistency_tol, abs(expected_pct) * 0.25)
                if abs(expected_pct - pct_gain) > pct_tol:
                    return ("rebased" if confirmed else "abnormal"), None, None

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
        self._update_max_exp_est(sample)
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
        if exp_gain is not None and exp_gain > 0.0:
            bucket_index = int(max(0.0, self._active_sec - 1e-9) // 60.0)
            self._minute_buckets[bucket_index] = (
                self._minute_buckets.get(bucket_index, 0.0) + exp_gain
            )
            cutoff = bucket_index - 240
            if cutoff > 0:
                for key in [k for k in self._minute_buckets if k < cutoff]:
                    del self._minute_buckets[key]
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

    def minute_gains(self, window: int = 60) -> list[float]:
        """返回最近 window 分钟内每分钟获得的经验（EXP），含当前未满 1 分钟的部分。"""
        if not self._minute_buckets:
            return []
        window = max(1, int(window))
        current = int(max(0.0, self._active_sec - 1e-9) // 60.0)
        start = max(0, current - window + 1)
        return [self._minute_buckets.get(index, 0.0) for index in range(start, current + 1)]
