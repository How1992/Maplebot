"""第 1 层帧间桥接（T4.1）：光流估计全局相机位移，维护「批次帧 → 当前帧」短窗偏移。

重置铁律（蓝图 T4.1 / 对照表 五-2，必须随代码保留）：

1. 累计偏移只在两个 YOLO 关键帧之间的短窗内有效：新批次到达即把关键帧切到该批次帧，
   更早的累计链整体丢弃（等效于清零重置），严禁长窗累积漂移；
2. 镜头大跳变（单帧位移 > ``camera_jump_px``）→ 清零累计偏移，本帧判不可用于攻击判定；
3. 光流内点率过低（< ``min_inlier_ratio``）→ 清零累计偏移，本帧判不可用于攻击判定；
4. 切图 / 瞬移（上层调用 :meth:`InterframeBridge.reset`）→ 清零累计偏移并丢弃上一帧参考；
5. 累计偏移超过 ``max_offset_px``、或批次帧已滑出历史窗 → 视为过期批次，由上层直接丢弃。

位移口径：``delta`` 是**画面内容位移**（光流方向），框位直接叠加该值即可对齐到本帧；
相机右移时内容左移，符号相反，使用方不要二次取反。

采样点必须排除小地图与底部 HUD 矩形：它们是静态 UI，位移恒为 0，
会把相机位移的中位数拉偏。全部阈值来自 ``config/vision_profile.json`` 的 ``flow`` 段。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from perception.minimap_geometry import half_up

_PRESETS = {
    "ultrafast": "DISOPTICAL_FLOW_PRESET_ULTRAFAST",
    "fast": "DISOPTICAL_FLOW_PRESET_FAST",
    "medium": "DISOPTICAL_FLOW_PRESET_MEDIUM",
}
_REQUIRED_KEYS = (
    "width",
    "preset",
    "grid_step",
    "inlier_tolerance_px",
    "min_inlier_ratio",
    "camera_jump_px",
    "max_offset_px",
)


@dataclass(frozen=True)
class BridgeStep:
    """一帧的桥接结果；``valid=False`` 时上层必须判该帧不可用于攻击判定。"""

    delta_x: float = 0.0
    delta_y: float = 0.0
    inlier_ratio: float = 0.0
    valid: bool = False
    reason: str = ""


class InterframeBridge:
    """低分辨率 DIS 光流 → 全局相机位移中位数 + 内点率。

    ``flow`` 可注入（单测用假光流），接口与 ``cv2.DISOpticalFlow`` 一致：
    ``calc(prev, next, None) -> (h, w, 2)``。
    """

    def __init__(self, params: dict, *, history_frames: int = 32, flow=None) -> None:
        missing = [key for key in _REQUIRED_KEYS if key not in params]
        if missing:
            raise ValueError(f"vision_profile.flow 缺少字段: {missing}")
        self._width = max(16, int(params["width"]))
        self._grid_step = max(1, int(params["grid_step"]))
        self._inlier_tolerance = float(params["inlier_tolerance_px"])
        self._min_inlier_ratio = float(params["min_inlier_ratio"])
        self._camera_jump_px = float(params["camera_jump_px"])
        self._max_offset_px = float(params["max_offset_px"])
        self._history: deque[tuple[int, float, float, float]] = deque(
            maxlen=max(2, int(history_frames) + 2)
        )
        self._flow = flow if flow is not None else self._create_flow(str(params["preset"]))
        self._prev_gray: np.ndarray | None = None
        self._cum_x = 0.0
        self._cum_y = 0.0
        self.last_step = BridgeStep(reason="init")

    # ---- 构造辅助 -------------------------------------------------------

    @staticmethod
    def _create_flow(preset: str):
        name = _PRESETS.get(preset)
        if name is None:
            raise ValueError(f"未知的 flow.preset: {preset}（可选 {sorted(_PRESETS)}）")
        return cv2.DISOpticalFlow_create(getattr(cv2, name))

    # ---- 每帧更新 -------------------------------------------------------

    def update(
        self,
        frame_id: int,
        ts: float,
        frame: np.ndarray,
        exclusions: tuple[tuple[int, int, int, int], ...] = (),
    ) -> BridgeStep:
        """吃一帧，产出本帧相机位移；不可信时清零累计偏移并给出原因。"""
        gray = self._to_gray(frame)
        if gray is None:
            return self._invalidate("no_frame", frame_id, ts, clear_reference=True)
        previous = self._prev_gray
        if previous is None or previous.shape != gray.shape:
            self._prev_gray = gray
            return self._invalidate("flow_unavailable", frame_id, ts)

        width = int(gray.shape[1])
        full_width = int(frame.shape[1])
        scale = width / float(full_width)
        sample = self._sample_points(gray.shape, exclusions, scale)
        if sample is None:
            self._prev_gray = gray
            return self._invalidate("no_samples", frame_id, ts)
        try:
            flow = self._flow.calc(previous, gray, None)
        except Exception:
            self._prev_gray = gray
            return self._invalidate("flow_error", frame_id, ts)
        self._prev_gray = gray

        ys, xs = sample
        vectors = flow[ys, xs]
        median = np.median(vectors, axis=0)
        distance = np.linalg.norm(vectors - median, axis=1)
        tolerance = self._inlier_tolerance * scale
        inlier_ratio = float(np.mean(distance <= tolerance)) if distance.size else 0.0
        if inlier_ratio < self._min_inlier_ratio:
            return self._invalidate("low_inliers", frame_id, ts, inlier_ratio=inlier_ratio)

        delta_x = float(median[0]) / scale
        delta_y = float(median[1]) / scale
        if max(abs(delta_x), abs(delta_y)) > self._camera_jump_px:
            return self._invalidate(
                "camera_jump",
                frame_id,
                ts,
                inlier_ratio=inlier_ratio,
                delta_x=delta_x,
                delta_y=delta_y,
            )

        self._cum_x += delta_x
        self._cum_y += delta_y
        self._history.append((int(frame_id), float(ts), self._cum_x, self._cum_y))
        self.last_step = BridgeStep(delta_x, delta_y, inlier_ratio, True, "")
        return self.last_step

    def offset_for(self, batch_frame_id: int) -> tuple[float, float] | None:
        """批次帧 → 当前帧的累计偏移；批次帧不在短窗内或偏移越界时返回 None。

        命中即执行关键帧切换：更早的累计链整体丢弃（重置铁律 1）。
        """
        entry = None
        for item in self._history:
            if item[0] == int(batch_frame_id):
                entry = item
                break
        if entry is None:
            return None
        offset_x = self._cum_x - entry[2]
        offset_y = self._cum_y - entry[3]
        if max(abs(offset_x), abs(offset_y)) > self._max_offset_px:
            self.reset("offset_overflow")
            return None
        while self._history and self._history[0][0] < int(batch_frame_id):
            self._history.popleft()
        return offset_x, offset_y

    def reset(self, reason: str = "reset") -> None:
        """切图 / 瞬移 / 偏移越界：清零累计偏移并丢弃上一帧参考，禁止跨事件桥接。"""
        self._prev_gray = None
        self._cum_x = 0.0
        self._cum_y = 0.0
        self._history.clear()
        self.last_step = BridgeStep(reason=str(reason))

    # ---- 内部 -----------------------------------------------------------

    def _invalidate(
        self,
        reason: str,
        frame_id: int,
        ts: float,
        *,
        inlier_ratio: float = 0.0,
        delta_x: float = 0.0,
        delta_y: float = 0.0,
        clear_reference: bool = False,
    ) -> BridgeStep:
        if clear_reference:
            self._prev_gray = None
        # 清零累计偏移，只保留本帧作为新的原点：跳变之前的批次一律取不到偏移。
        self._cum_x = 0.0
        self._cum_y = 0.0
        self._history.clear()
        self._history.append((int(frame_id), float(ts), 0.0, 0.0))
        self.last_step = BridgeStep(delta_x, delta_y, inlier_ratio, False, reason)
        return self.last_step

    def _to_gray(self, frame: np.ndarray) -> np.ndarray | None:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        if width <= self._width:
            return gray
        scale = self._width / float(width)
        size = (self._width, max(1, half_up(height * scale)))
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    def _sample_points(
        self,
        shape: tuple[int, ...],
        exclusions: tuple[tuple[int, int, int, int], ...],
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """等距网格采样，并剔除落在排除矩形（小地图 / 底部 HUD）内的采样点。"""
        height, width = int(shape[0]), int(shape[1])
        step = self._grid_step
        ys = np.arange(step // 2, height, step)
        xs = np.arange(step // 2, width, step)
        if ys.size == 0 or xs.size == 0:
            return None
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        keep = np.ones(grid_y.shape, bool)
        for rect_x, rect_y, rect_w, rect_h in exclusions:
            x0, y0 = rect_x * scale, rect_y * scale
            x1, y1 = (rect_x + rect_w) * scale, (rect_y + rect_h) * scale
            keep &= ~(
                (grid_x >= x0) & (grid_x < x1) & (grid_y >= y0) & (grid_y < y1)
            )
        if not bool(keep.any()):
            return None
        return grid_y[keep], grid_x[keep]
