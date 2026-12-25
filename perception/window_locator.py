"""采集卡全屏信号中的 1366×768 游戏客户区自动定位。

背景：采集卡以 1920×1080 输出副机整屏，旧方案用固定 ROI（如 [277,167,1366,768]）
裁出游戏客户区。客户端更新后窗口不再固定在旧位置，固定 ROI 会把桌面/任务栏裁进画面，
并让方案 A（采集帧坐标 → 屏幕绝对坐标）的 offset 系统性偏移。

本模块只做纯图像矩形定位（不依赖游戏 UI 布局、不依赖状态栏/小地图标定）：

1. **粗定位**：半分辨率下用边界对比度（相邻列/行 BGR 绝对差之和）积分图搜索所有
   1366×768 候选矩形；取四边“最弱一边”的对比度作为得分，避免内部纹理干扰；
2. **精定位**：在半分辨率最优候选附近 ±3px 用全分辨率逐候选重算，得到像素级边界；
3. **置信门槛**：边界对比度 + 边界相对邻近平行线的峰值 + 与次优候选的差值，
   过滤纯色桌面/壁纸/随机噪声等误匹配；
4. **运行时跟踪**：锁定后低频校验四条边界，连续失败才重新全屏定位；
   新位置需连续两次一致确认才切换，防单帧闪跳。
"""

from __future__ import annotations

import math
import threading
import time

from typing import Any

import numpy as np

try:  # 采集模块已依赖 cv2；缺失时退化为全分辨率 numpy 搜索
    import cv2
except Exception:  # pragma: no cover - 仅用于极端精简环境
    cv2 = None

_CONTRAST_CAP = 120
_DEFAULT_MIN_SCORE = 0.55
_DEFAULT_MIN_PEAK = 0.08
_DEFAULT_MIN_MARGIN = 0.06
_SIDE_NAMES = ("left", "right", "top", "bottom")


def _line_score(a: np.ndarray, b: np.ndarray, cap: int) -> float:
    """两条并行线/两行像素之间的平均截断对比度（0~1，越大越像窗口边界）。"""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    if diff.ndim == 2:
        diff = diff.sum(axis=1)
    if diff.size == 0:
        return 0.0
    return float(np.minimum(diff, cap).mean()) / float(cap)


def _side_line(
    frame: np.ndarray,
    side: str,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    offset: int = 0,
    cap: int = _CONTRAST_CAP,
) -> float | None:
    """计算矩形某一边（或偏移 ``offset`` 像素的平行线）对比度；出界返回 None。"""
    fh, fw = frame.shape[:2]
    if side == "left":
        j = x - 1 + offset
        if j < 0 or j + 1 >= fw or y < 0 or y + h > fh:
            return None
        return _line_score(frame[y : y + h, j], frame[y : y + h, j + 1], cap)
    if side == "right":
        j = x + w - 1 + offset
        if j < 0 or j + 1 >= fw or y < 0 or y + h > fh:
            return None
        return _line_score(frame[y : y + h, j], frame[y : y + h, j + 1], cap)
    if side == "top":
        i = y - 1 + offset
        if i < 0 or i + 1 >= fh or x < 0 or x + w > fw:
            return None
        return _line_score(frame[i, x : x + w], frame[i + 1, x : x + w], cap)
    if side == "bottom":
        i = y + h - 1 + offset
        if i < 0 or i + 1 >= fh or x < 0 or x + w > fw:
            return None
        return _line_score(frame[i, x : x + w], frame[i + 1, x : x + w], cap)
    return None


def measure_window(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    cap: int = _CONTRAST_CAP,
    peak_offset: int = 2,
) -> dict[str, Any]:
    """计算一个候选矩形的四边边界得分、峰值与置信指标（全分辨率）。"""
    x, y, w, h = (int(v) for v in rect)
    sides: dict[str, float | None] = {}
    peaks: dict[str, float | None] = {}
    for side in _SIDE_NAMES:
        base = _side_line(frame, side, x, y, w, h, offset=0, cap=cap)
        sides[side] = base
        if base is None:
            peaks[side] = None
            continue
        neighbors = []
        for off in (-peak_offset, peak_offset):
            value = _side_line(frame, side, x, y, w, h, offset=off, cap=cap)
            if value is not None:
                neighbors.append(value)
        peaks[side] = base - max(neighbors) if neighbors else base
    valid_sides = [v for v in sides.values() if v is not None]
    valid_peaks = [v for v in peaks.values() if v is not None]
    if not valid_sides:
        return {
            "rect": (x, y, w, h),
            "sides": sides,
            "peaks": peaks,
            "min_side": 0.0,
            "min_peak": 0.0,
            "valid_sides": 0,
        }
    return {
        "rect": (x, y, w, h),
        "sides": sides,
        "peaks": peaks,
        "min_side": min(valid_sides),
        "min_peak": min(valid_peaks) if valid_peaks else 0.0,
        "valid_sides": len(valid_sides),
    }


def _coarse_score_map(
    small: np.ndarray,
    tw: int,
    th: int,
    *,
    cap: int = _CONTRAST_CAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """半分辨率边界得分图；返回 ``(score_map, xs, ys)``。"""
    h, w = small.shape[:2]
    if h <= th or w <= tw or h < 2 or w < 2:
        return np.empty((0, 0), np.float32), np.arange(0), np.arange(0)
    if cv2 is not None:
        dcol = cv2.absdiff(small[:, 1:], small[:, :-1]).sum(axis=2)
        np.minimum(dcol, cap, out=dcol)
        drow = cv2.absdiff(small[1:], small[:-1]).sum(axis=2)
        np.minimum(drow, cap, out=drow)
    else:  # pragma: no cover
        a = small.astype(np.int16)
        dcol = np.minimum(np.abs(a[:, 1:] - a[:, :-1]).sum(axis=2), cap)
        drow = np.minimum(np.abs(a[1:] - a[:-1]).sum(axis=2), cap)
    dcol = dcol.astype(np.int32, copy=False)
    drow = drow.astype(np.int32, copy=False)
    c_rows = np.zeros((h + 1, w - 1), np.int32)
    np.cumsum(dcol, axis=0, dtype=np.int32, out=c_rows[1:])
    r_cols = np.zeros((h - 1, w + 1), np.int32)
    np.cumsum(drow, axis=1, dtype=np.int32, out=r_cols[:, 1:])
    xs = np.arange(0, w - tw + 1)
    ys = np.arange(0, h - th + 1)
    den_h = float(th * cap)
    den_w = float(tw * cap)

    lj = np.clip(xs - 1, 0, w - 2)
    left = (c_rows[ys + th][:, lj] - c_rows[ys][:, lj]).astype(np.float32) / den_h
    left[:, xs <= 0] = np.inf
    rj = np.clip(xs + tw - 1, 0, w - 2)
    right = (c_rows[ys + th][:, rj] - c_rows[ys][:, rj]).astype(np.float32) / den_h
    right[:, xs + tw >= w] = np.inf

    ti = np.clip(ys - 1, 0, h - 2)
    top = (r_cols[ti][:, xs + tw] - r_cols[ti][:, xs]).astype(np.float32) / den_w
    top[ys <= 0, :] = np.inf
    bi = np.clip(ys + th - 1, 0, h - 2)
    bottom = (r_cols[bi][:, xs + tw] - r_cols[bi][:, xs]).astype(np.float32) / den_w
    bottom[ys + th >= h, :] = np.inf

    score = np.minimum(np.minimum(left, right), np.minimum(top, bottom))
    valid_count = (
        (xs > 0).astype(np.int8)[None, :]
        + (xs + tw < w).astype(np.int8)[None, :]
        + (ys > 0).astype(np.int8)[:, None]
        + (ys + th < h).astype(np.int8)[:, None]
    )
    # 至少 3 条真实屏幕内部边界才接受（窗口贴屏幕角落时走静态 ROI 兜底，避免误配）。
    score = np.where(valid_count >= 3, score, -1.0).astype(np.float32)
    return score, xs, ys


def _top_candidates(
    score_map: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    top_k: int = 5,
    suppress: int = 10,
) -> list[tuple[int, int, float]]:
    """从粗得分图取互不相邻的前 K 个候选 ``[(x, y, score), ...]``。"""
    out: list[tuple[int, int, float]] = []
    if score_map.size == 0 or not len(xs) or not len(ys):
        return out
    work = score_map.copy()
    ny, nx = work.shape
    for _ in range(top_k):
        idx = int(np.argmax(work))
        iy, ix = divmod(idx, nx)
        value = float(work[iy, ix])
        if not math.isfinite(value) or value <= 0.0:
            break
        out.append((int(xs[ix]), int(ys[iy]), value))
        y0, y1 = max(0, iy - suppress), min(ny, iy + suppress + 1)
        x0, x1 = max(0, ix - suppress), min(nx, ix + suppress + 1)
        work[y0:y1, x0:x1] = -1.0
    return out


def locate_window(
    frame: np.ndarray,
    window_w: int,
    window_h: int,
    *,
    cap: int = _CONTRAST_CAP,
    min_score: float = _DEFAULT_MIN_SCORE,
    min_peak: float = _DEFAULT_MIN_PEAK,
    min_margin: float = _DEFAULT_MIN_MARGIN,
    max_candidates: int = 5,
) -> dict[str, Any] | None:
    """在 ``frame`` 中定位 ``window_w × window_h`` 矩形。

    返回包含 ``rect=(x,y,w,h)``、``score``、``min_peak``、``margin`` 等字段的
    字典；没有满足置信门槛的候选时返回 None。
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if getattr(frame, "ndim", 0) not in (2, 3):
        return None
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    tw, th = int(window_w), int(window_h)
    if tw <= 0 or th <= 0 or fw < tw or fh < th:
        return None
    if fw == tw and fh == th:
        measure = measure_window(frame, (0, 0, tw, th), cap=cap)
        measure.update({"score": 1.0, "margin": 1.0})
        return measure

    even = (
        fw % 2 == 0
        and fh % 2 == 0
        and tw % 2 == 0
        and th % 2 == 0
        and cv2 is not None
    )
    scale = 2 if even else 1
    if scale == 2:
        small = cv2.resize(frame, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA)
        tw_s, th_s = tw // 2, th // 2
    else:
        small = frame
        tw_s, th_s = tw, th
    score_map, xs, ys = _coarse_score_map(small, tw_s, th_s, cap=cap)
    candidates = _top_candidates(score_map, xs, ys, top_k=max_candidates)
    if not candidates:
        return None
    coarse_best = candidates[0][2]
    coarse_second = candidates[1][2] if len(candidates) > 1 else 0.0
    margin = coarse_best - coarse_second
    if margin < min_margin:
        return None

    best: dict[str, Any] | None = None
    for cx, cy, cscore in candidates:
        group_best: dict[str, Any] | None = None
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                x = cx * scale + dx
                y = cy * scale + dy
                if x < 0 or y < 0 or x + tw > fw or y + th > fh:
                    continue
                measure = measure_window(frame, (x, y, tw, th), cap=cap)
                if measure["valid_sides"] < 3:
                    continue
                if group_best is None or measure["min_side"] > group_best["min_side"]:
                    group_best = measure
        if group_best is None:
            continue
        # 优先选择同时满足对比度与峰值门槛的候选；峰值门槛专门过滤随机噪声/高纹理背景。
        if (
            group_best["min_side"] >= min_score
            and group_best["min_peak"] >= min_peak
        ):
            best = group_best
            best["coarse_score"] = float(cscore)
            best["score"] = float(best["min_side"])
            best["margin"] = float(margin)
            break
    return best


class WindowLocator:
    """带锁定/校验/重搜状态的窗口位置跟踪器（只在采集线程调用 ``update``）。"""

    def __init__(
        self,
        window_w: int,
        window_h: int,
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
        min_peak: float = _DEFAULT_MIN_PEAK,
        min_margin: float = _DEFAULT_MIN_MARGIN,
        verify_interval: float = 0.4,
        lost_confirm: int = 3,
        retry_interval: float = 0.15,
        confirm_count: int = 2,
        clock=time.monotonic,
    ) -> None:
        self.window_w = max(2, int(window_w))
        self.window_h = max(2, int(window_h))
        self._min_score = float(min_score)
        self._min_peak_threshold = float(min_peak)
        self._min_margin = float(min_margin)
        self._verify_interval = max(0.05, float(verify_interval))
        self._lost_confirm = max(1, int(lost_confirm))
        self._retry_interval = max(0.02, float(retry_interval))
        self._confirm_count = max(1, int(confirm_count))
        self._clock = clock

        self._lock = threading.Lock()
        self._rect: tuple[int, int, int, int] | None = None
        self._locked = False
        self._score = 0.0
        self._peak = 0.0
        self._searching = False
        self._last_verify = float("-inf")
        self._last_search = float("-inf")
        self._lost_failures = 0
        self._pending_rect: tuple[int, int, int, int] | None = None
        self._pending_hits = 0
        self._attempts = 0
        self.last_error = ""
        self.search_count = 0
        self.lock_count = 0
        self.lost_events = 0
        self.last_search_ms = 0.0
        self.just_locked = False
        self.just_lost = False

    # ---- 只读状态 -------------------------------------------------------

    @property
    def locked(self) -> bool:
        with self._lock:
            return self._locked

    @property
    def rect(self) -> tuple[int, int, int, int] | None:
        with self._lock:
            return self._rect

    @property
    def score(self) -> float:
        with self._lock:
            return self._score

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "locked": self._locked,
                "searching": self._searching,
                "rect": list(self._rect) if self._rect is not None else None,
                "score": round(self._score, 3),
                "min_peak": round(self._peak, 3),
                "attempts": self._attempts,
                "locks": self.lock_count,
                "lost_events": self.lost_events,
                "last_search_ms": round(self.last_search_ms, 1),
                "error": self.last_error,
                "just_locked": self.just_locked,
                "just_lost": self.just_lost,
            }

    # ---- 状态机 ---------------------------------------------------------

    def update(self, frame: np.ndarray) -> dict[str, Any]:
        """每帧调用；返回状态快照（含 ``just_locked`` / ``just_lost`` 事件位）。"""
        now = float(self._clock())
        with self._lock:
            self.just_locked = False
            self.just_lost = False
            rect = self._rect
            locked = self._locked

        if locked and rect is not None:
            if now - self._last_verify < self._verify_interval:
                return self.state()
            self._last_verify = now
            measure = measure_window(frame, rect)
            floor = max(0.28, min(0.55, self._score * 0.58))
            ok = measure["valid_sides"] >= 3 and measure["min_side"] >= floor
            if ok:
                with self._lock:
                    self._lost_failures = 0
                return self.state()
            with self._lock:
                self._lost_failures += 1
                lost_now = self._lost_failures >= self._lost_confirm
                if lost_now:
                    self._locked = False
                    self._searching = True
                    self._lost_failures = 0
                    self.lost_events += 1
                    self.just_lost = True
                    self._pending_rect = None
                    self._pending_hits = 0
                    self._last_search = float("-inf")
            return self.state()

        # 未锁定 / 重新搜索：限频全屏定位，连续两次一致才确认新位置。
        if now - self._last_search < self._retry_interval:
            return self.state()
        self._last_search = now
        started = time.perf_counter()
        match = locate_window(
            frame,
            self.window_w,
            self.window_h,
            min_score=self._min_score,
            min_peak=self._min_peak_threshold,
            min_margin=self._min_margin,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with self._lock:
            self._attempts += 1
            self.search_count += 1
            self.last_search_ms = elapsed_ms
        if match is None:
            with self._lock:
                self.last_error = "no_confident_candidate"
            return self.state()

        rect = tuple(int(v) for v in match["rect"])
        with self._lock:
            self.last_error = ""
            if self._pending_rect is not None and all(
                abs(int(a) - int(b)) <= 2 for a, b in zip(self._pending_rect, rect)
            ):
                self._pending_hits += 1
            else:
                self._pending_rect = rect
                self._pending_hits = 1
            self._rect = rect
            self._score = float(match["score"])
            self._peak = float(match.get("min_peak", 0.0))
            if self._pending_hits >= self._confirm_count:
                self._locked = True
                self._searching = False
                self._lost_failures = 0
                self._last_verify = now
                self.lock_count += 1
                self.just_locked = True
        return self.state()
