"""第 1 层状态栏读取器（T5.1）：HP/MP 颜色条填充率 + 可选低频 OCR。

设计（对照表五-3）：

- **快通道**：``scan_hz``（默认 10Hz）对底部 HUD ROI 做 HSV 阈值，按颜色条
  填充面积比读 HP/MP 百分比，近零延迟，供第 4 层 Safety 吃药判定；
- **慢通道**：可选 OCR 在独立后台线程按 ``ocr_hz`` 运行（latest-wins），
  只用于校准精确百分比与 EXP 整数；未接 OCR 时自动降级，不影响快通道；
- **异常/遮挡降级**：
  * ROI 从未读到过颜色条 → ``available=False, occluded=False``（配置缺失/分辨率
    不匹配属于「降级」，绝不能让 Safety 误停手）；
  * 读到过颜色条、本帧 HP/MP 两条同时消失 → ``occluded=True``（弹窗遮挡），
    由 Safety 在宽限后接管停手；
  * HP 空、MP 有颜色 → 视为 HP=0（死亡判定），不算遮挡；
- OCR 结果必须通过区间校验与「与 HSV 偏差不超过阈值」的交叉校验，
  数字插入/误读一律丢弃，保留上一次有效值。

ROI 全部使用归一化坐标 ``[nx, ny, nw, nh]``，随分辨率自适应；未配置时在
``auto_band``（默认画面下部 38%）内自动探测颜色条。自动探测优先用「同一行
相对布局」：在 ROI 内找长条连通域，按相对宽高/长宽比/填充率过滤，再按颜色
归类成 HP/MP/EXP——条的位置、宽度都由当帧画面决定，所以换客户端皮肤或
分辨率不需要重新标定；找不到合格布局时退回旧的条组拆分与历史几何缓存。
自动矩形用逐列占用率算填充率（对高光/边框行更稳），显式
``hp_bar / mp_bar`` 仍按标定矩形做面积填充率。本模块不做任何业务决策。
"""

from __future__ import annotations

import json
import threading
import time

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from contracts import ObservationPacket, StatusBar
from perception.minimap_geometry import half_up

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"

# 单个 OCR 周期（1Hz）内精确 EXP 数值的相对跳变上限：EXP 是「当前等级已获得经验」，
# 一帧内不可能涨到 8 倍以上（超过 8*last + 10 万），否则视为 OCR 多位/错位误读。
_EXP_MAX_JUMP_RATIO = 8.0
_EXP_MAX_JUMP_SLACK = 100_000

_REQUIRED_KEYS = (
    "enabled",
    "scan_hz",
    "ocr_hz",
    "roi",
    "auto_band",
    "hp_bar",
    "mp_bar",
    "exp_bar",
    "hp_hsv",
    "mp_hsv",
    "exp_hsv",
    "min_bar_pixels",
    "detect_min_pixels",
    "min_bar_height_px",
    "max_bar_height_px",
    "min_bar_width_ratio",
    "auto_min_sub_width_ratio",
    "group_min_fill_ratio",
    "bar_border_px",
    "pair_max_gap_px",
    "pair_min_overlap_ratio",
    "pair_max_left_shift_ratio",
    "empty_both_occluded",
    "ocr_enabled",
    "ocr_max_age_sec",
    "ocr_max_deviation_pct",
    "exp_max_jump",
)


def load_status_bar_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``safety_profile.status_bar`` 段；缺字段直接报错，不兜底。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("status_bar")
    if not isinstance(section, dict):
        raise ValueError("safety_profile 缺少 status_bar 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"safety_profile.status_bar 缺少字段: {missing}")
    params = dict(section)
    params["scan_hz"] = float(params["scan_hz"])
    params["ocr_hz"] = float(params["ocr_hz"])
    if params["scan_hz"] <= 0 or params["ocr_hz"] <= 0:
        raise ValueError("status_bar.scan_hz / ocr_hz 必须为正")
    return params


def _hsv_range(pair) -> tuple[np.ndarray, np.ndarray]:
    low, high = pair
    return (
        np.array([int(value) for value in low], np.uint8),
        np.array([int(value) for value in high], np.uint8),
    )


def _hsv_ranges(value) -> list[tuple[np.ndarray, np.ndarray]]:
    """支持单区间 ``[lo, hi]`` 与多区间 ``[[lo,hi], [lo,hi]]``。

    红色在 HSV 色环上跨越 0/180，必须用两段阈值才能覆盖不同 HUD 皮肤：
    有的红色是 0~15，有的是 165~180。
    """
    if not value:
        return []
    first = value[0]
    if isinstance(first, (int, float)):
        return [_hsv_range(value)]
    # 单个区间：[[h,s,v], [h,s,v]]；多区间：[[[...]], [[...]]]
    if first and isinstance(first[0], (int, float)):
        return [_hsv_range(value)]
    return [_hsv_range(pair) for pair in value if pair]


def _norm_rect(value, width: int, height: int) -> tuple[int, int, int, int] | None:
    """归一化 ``[nx, ny, nw, nh]`` → 像素矩形；非法值按未配置处理。"""
    if value is None:
        return None
    try:
        nx, ny, nw, nh = (float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= nx < 1.0 and 0.0 <= ny < 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
        return None
    x = max(0, min(width - 1, half_up(nx * width)))
    y = max(0, min(height - 1, half_up(ny * height)))
    w = max(1, min(width - x, half_up(nw * width)))
    h = max(1, min(height - y, half_up(nh * height)))
    return x, y, w, h


class StatusBarReader:
    """HP/MP/EXP 状态栏读取器；``ocr_reader`` 为可选注入的慢通道。"""

    def __init__(
        self,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        ocr_reader: Callable[[np.ndarray], dict | None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._params = dict(params) if params is not None else load_status_bar_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"status_bar 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._scan_interval = 1.0 / float(self._params["scan_hz"])
        self._ocr_interval = 1.0 / float(self._params["ocr_hz"])
        self._min_pixels = max(1, int(self._params["min_bar_pixels"]))
        self._detect_min_pixels = max(1, int(self._params["detect_min_pixels"]))
        self._min_bar_height = max(1, int(self._params["min_bar_height_px"]))
        self._max_bar_height = max(self._min_bar_height, int(self._params["max_bar_height_px"]))
        self._min_bar_width_ratio = max(0.0, float(self._params["min_bar_width_ratio"]))
        self._auto_min_sub_width_ratio = max(
            0.0, float(self._params["auto_min_sub_width_ratio"])
        )
        self._group_min_fill = max(0.0, min(1.0, float(self._params["group_min_fill_ratio"])))
        self._border = max(0, int(self._params["bar_border_px"]))
        self._pair_max_gap = max(0, int(self._params["pair_max_gap_px"]))
        self._pair_min_overlap = max(0.0, min(1.0, float(self._params["pair_min_overlap_ratio"])))
        self._pair_max_left_shift = max(0.0, float(self._params["pair_max_left_shift_ratio"]))
        self._empty_both_occluded = bool(self._params["empty_both_occluded"])
        self._ocr_max_age = max(0.0, float(self._params["ocr_max_age_sec"]))
        self._ocr_max_deviation = max(0.0, float(self._params["ocr_max_deviation_pct"]))
        self._exp_max_jump = max(0, int(self._params["exp_max_jump"]))
        self._clock = clock

        self._ranges = {
            "hp": _hsv_ranges(self._params["hp_hsv"]),
            "mp": _hsv_ranges(self._params["mp_hsv"]),
            "exp": _hsv_ranges(self._params["exp_hsv"]),
        }
        self._explicit = {
            "hp": self._params["hp_bar"],
            "mp": self._params["mp_bar"],
            "exp": self._params["exp_bar"],
        }
        self._auto = {"hp": None, "mp": None, "exp": None}
        # 相对布局探测到的矩形就是色条内框，不再二次内缩；旧条组探测才需要边框内缩。
        self._precise_auto = {"hp": False, "mp": False, "exp": False}
        self._layout_mode = ""
        self._ever_seen = {"hp": False, "mp": False}
        self._frame_size: tuple[int, int] | None = None
        self._last_rects: dict[str, tuple[int, int, int, int] | None] = {
            "hp": None,
            "mp": None,
            "exp": None,
        }
        self._last_reason = "init"

        self._last_scan = float("-inf")
        self.latest: StatusBar | None = None

        # 慢通道：OCR 独立线程 + latest-wins，绝不阻塞 60Hz 视觉线程。
        # 未显式注入 ocr_reader 且配置开启时，使用默认状态栏文字 OCR（精确 EXP 整数）。
        if ocr_reader is not None:
            self._ocr_reader = ocr_reader if bool(self._params["ocr_enabled"]) else None
        elif bool(self._params["ocr_enabled"]):
            from perception.status_bar_ocr import StatusBarOcrReader

            self._ocr_reader = StatusBarOcrReader(
                scale=float(self._params.get("ocr_scale", 3.0))
            )
        else:
            self._ocr_reader = None
        self._ocr_lock = threading.Lock()
        self._ocr_wake = threading.Event()
        self._ocr_stop = threading.Event()
        self._ocr_pending: np.ndarray | None = None
        self._ocr_values: dict | None = None
        self._last_ocr_exp: int | None = None
        self._last_ocr_submit = float("-inf")
        self._ocr_thread: threading.Thread | None = None
        self.last_error = ""

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def ocr_enabled(self) -> bool:
        return self._ocr_reader is not None

    @property
    def available(self) -> bool:
        return bool(self.latest is not None and self.latest.available)

    def state(self) -> dict:
        bar = self.latest
        return {
            "enabled": self._enabled,
            "available": False if bar is None else bar.available,
            "occluded": False if bar is None else bar.occluded,
            "hp_pct": None if bar is None else bar.hp_pct,
            "mp_pct": None if bar is None else bar.mp_pct,
            "exp_int": None if bar is None else bar.exp_int,
            "ocr": self.ocr_enabled,
            "reason": self._last_reason,
            "frame_size": self._frame_size,
            "rects": dict(self._last_rects),
            "layout": self._layout_mode,
            "auto": {
                key: None if env is None else tuple(env)
                for key, env in self._auto.items()
            },
        }

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        if self._ocr_reader is None:
            return
        if self._ocr_thread is not None and self._ocr_thread.is_alive():
            return
        self._ocr_stop.clear()
        self._ocr_thread = threading.Thread(
            target=self._ocr_loop, name="status-bar-ocr", daemon=True
        )
        self._ocr_thread.start()

    def stop(self) -> None:
        self._ocr_stop.set()
        self._ocr_wake.set()
        if self._ocr_thread is not None:
            self._ocr_thread.join(timeout=2.0)

    # ---- 视觉线程入口 ---------------------------------------------------

    def observe(self, packet: ObservationPacket, frame) -> StatusBar | None:
        """视觉线程每帧调用；按 ``scan_hz`` 节流，只写 ``packet.status_bar``。"""
        if not self._enabled or frame is None or getattr(frame, "size", 0) == 0:
            return None
        now = self._clock()
        if now - self._last_scan < self._scan_interval:
            # 节流帧也要带上最近一次读数：否则 Safety 会在 60Hz 里看到 status_bar=None，
            # 把 10Hz 采样误判成「状态栏消失」。
            if self.latest is not None:
                packet.status_bar = self.latest
            return self.latest
        self._last_scan = now
        bar = self.read(frame, now)
        self.latest = bar
        packet.status_bar = bar
        if bar.occluded and "status_bar_occluded" not in packet.alerts:
            packet.alerts.append("status_bar_occluded")
        self._submit_ocr(frame, now)
        return bar

    def read(self, frame, now: float | None = None) -> StatusBar:
        """解析一帧；公开给单测与离线回放直接调用。"""
        moment = self._clock() if now is None else float(now)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if self._frame_size != (width, height):
            # 分辨率切换后旧的自动探测像素坐标全部失效，必须重新探测。
            self._frame_size = (width, height)
            self._auto = {"hp": None, "mp": None, "exp": None}
        auto = self._auto_pair(frame, width, height)
        hp_pct, hp_seen, hp_has_rect = self._measure(
            frame, "hp", self._explicit["hp"], width, height, auto
        )
        mp_pct, mp_seen, mp_has_rect = self._measure(
            frame, "mp", self._explicit["mp"], width, height, auto
        )
        self._ever_seen["hp"] = self._ever_seen["hp"] or hp_seen
        self._ever_seen["mp"] = self._ever_seen["mp"] or mp_seen

        occluded = False
        if not hp_seen and not mp_seen and self._empty_both_occluded:
            # 只有「曾经读到过/显式配置过」才把双空判为遮挡；否则是配置缺失。
            configured = self._explicit["hp"] is not None or self._explicit["mp"] is not None
            if configured or self._ever_seen["hp"] or self._ever_seen["mp"]:
                occluded = True

        # 空条读 0% 的前提是「该条的几何已知」；几何缺失时不能把 MP 误读成 0，
        # 否则会触发无意义的蓝药连点。
        hp_value = hp_pct if hp_seen else (0.0 if (mp_seen and hp_has_rect) else None)
        mp_value = mp_pct if mp_seen else (0.0 if (hp_seen and mp_has_rect) else None)
        available = hp_seen or mp_seen
        if occluded:
            self._last_reason = "occluded"
        elif not available:
            self._last_reason = "unavailable"

        exp_pct, _, _ = self._measure(frame, "exp", self._explicit["exp"], width, height, auto)

        values = self._fresh_ocr(moment)
        source = "hsv" if available else "unavailable"
        if values is not None:
            ocr_hp = values.get("hp_pct")
            ocr_mp = values.get("mp_pct")
            # 交叉校验：与 HSV 偏差过大视为数字插入/误读，整条 OCR 结果不采信。
            if ocr_hp is not None and hp_seen and abs(ocr_hp - hp_pct) > self._ocr_max_deviation:
                ocr_hp = None
            if ocr_mp is not None and mp_seen and abs(ocr_mp - mp_pct) > self._ocr_max_deviation:
                ocr_mp = None
            if ocr_hp is not None:
                hp_value = ocr_hp
                source = "hsv+ocr"
            if ocr_mp is not None:
                mp_value = ocr_mp
                source = "hsv+ocr"

        return StatusBar(
            ts=moment,
            hp_pct=None if hp_value is None else round(float(hp_value), 2),
            mp_pct=None if mp_value is None else round(float(mp_value), 2),
            exp_pct=None if exp_pct is None else round(float(exp_pct), 2),
            exp_int=None if values is None else values.get("exp_int"),
            available=available,
            occluded=occluded,
            source=source,
        )

    # ---- 快通道：HSV 填充率 ---------------------------------------------

    def _measure(
        self,
        frame,
        key: str,
        explicit_value,
        width: int,
        height: int,
        auto: dict,
    ) -> tuple[float | None, bool, bool]:
        explicit = _norm_rect(explicit_value, width, height)
        rect = explicit or auto.get(key)
        self._last_rects[key] = rect
        if rect is None:
            if key != "exp":
                self._last_reason = "no_geometry"
            return None, False, False
        x, y, w, h = rect
        if w <= 0 or h <= 0:
            return None, False, False
        # 相对布局探测到的矩形就是色条内框，显式矩形也由用户精确标定：都不内缩；
        # 只有旧条组探测的矩形带 1px 边框，需要按 bar_border_px 内缩。
        precise = explicit is not None or self._precise_auto.get(key, False)
        border = 0 if precise else min(self._border, max(0, (min(w, h) - 1) // 2))
        x0, y0 = x + border, y + border
        x1, y1 = x + w - border, y + h - border
        if x1 <= x0 or y1 <= y0:
            return None, False, False
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None, False, False
        mask = self._mask(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), key)
        pixels = int(cv2.countNonZero(mask))
        if pixels < self._min_pixels:
            if key != "exp":
                self._last_reason = "empty"
            return 0.0, False, True
        if key != "exp":
            self._last_reason = "ok"
        if precise:
            # 满条时上下高光/边框行颜色不纯，面积比会把 100% 读成七八成；
            # 逐列占用率只看「这一列有没有填充」，对条高变化更稳。
            ratio = self._column_ratio(mask)
        else:
            ratio = pixels / float(max(1, (x1 - x0) * (y1 - y0)))
        return max(0.0, min(100.0, ratio * 100.0)), True, True

    @staticmethod
    def _column_ratio(mask: np.ndarray) -> float:
        """最右侧连续填充列的占比（0~1）；容忍 4 列以内的零星亮点。"""
        if mask.size == 0:
            return 0.0
        occupied = mask.mean(axis=0) >= 64.0
        positions = np.flatnonzero(occupied)
        if positions.size == 0:
            return 0.0
        rightmost = int(positions[-1]) + 1
        run = 0
        for index in range(rightmost):
            if occupied[index]:
                run = 0
            else:
                run += 1
                if run >= 4:
                    rightmost = index - run + 1
                    break
        return max(0.0, min(1.0, rightmost / float(mask.shape[1])))

    def _mask(self, hsv: np.ndarray, key: str) -> np.ndarray:
        mask = None
        for low, high in self._ranges[key]:
            part = cv2.inRange(hsv, low, high)
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        if mask is None:
            return np.zeros(hsv.shape[:2], np.uint8)
        return mask

    def _auto_pair(self, frame, width: int, height: int) -> dict:
        """自动几何总入口：相对布局 → 历史几何 → 旧条组探测（逐级降级）。"""
        need_hp = self._explicit["hp"] is None
        need_mp = self._explicit["mp"] is None
        need_exp = self._explicit["exp"] is None
        self._precise_auto = {"hp": False, "mp": False, "exp": False}
        if not (need_hp or need_mp or need_exp):
            return {}
        layout = self._relative_layout(frame, width, height)
        if layout:
            self._layout_mode = "relative"
            result: dict[str, tuple[int, int, int, int]] = {}
            for key, rect in layout.items():
                if key == "hp" and not need_hp:
                    continue
                if key == "mp" and not need_mp:
                    continue
                if key == "exp" and not need_exp:
                    continue
                self._auto[key] = [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]]
                self._precise_auto[key] = True
                result[key] = rect
            if result:
                return result
        needed = [key for key, need in (("hp", need_hp), ("mp", need_mp)) if need]
        cached = self._cached_pair(need_hp, need_mp)
        if cached and all(key in cached for key in needed):
            self._layout_mode = "cached"
            return cached
        self._layout_mode = "legacy"
        result = dict(cached)
        for key, rect in self._legacy_pair(frame, width, height).items():
            result.setdefault(key, rect)
        return result

    def _relative_layout(self, frame, width: int, height: int) -> dict:
        """同一行相对布局：换客户端皮肤/分辨率不用重新标定。

        参考外部实现（Maple_xfeat）的状态栏读取思路：

        1. 在 ROI（``roi`` 或 ``auto_band``）内按灰度阈值取连通域；
        2. 按相对宽高、长宽比 ≥4、矩形填充率 ≥``group_min_fill_ratio`` 筛长条；
        3. 把 y 中心接近的条聚成一行，行内按颜色像素归类成 HP/MP/EXP；
        4. 颜色无法判定的（空条）按从左到右补位，但整行一条颜色都没有时不猜。

        先试配置的 ``roi``（状态栏粗定位），没找到再用整个 ``auto_band``；
        兼容 HUD 高度/位置随客户端版本变化的场景。
        """
        bands: list[tuple[int, int, int, int]] = []
        roi = _norm_rect(self._params["roi"], width, height)
        if roi is not None:
            bands.append(roi)
        try:
            ny0, ny1 = (float(value) for value in self._params["auto_band"])
            y0 = max(0, min(height - 1, half_up(ny0 * height)))
            y1 = max(y0 + 1, min(height, half_up(ny1 * height)))
            fallback = (0, y0, width, y1 - y0)
            if fallback not in bands:
                bands.append(fallback)
        except (TypeError, ValueError):
            pass
        for band in bands:
            layout = self._layout_in_band(frame, band, width, height)
            if layout:
                return layout
        return {}

    def _layout_in_band(self, frame, band, width: int, height: int) -> dict:
        bx, by, bw, bh = band
        crop = frame[by : by + bh, bx : bx + bw]
        if crop.size == 0:
            return {}
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        masks = {key: self._mask(hsv, key) for key in ("hp", "mp", "exp")}
        # 亮灰空条 + 本身较暗的彩色填充都要算进条体，否则深色填充会让连通域
        # 只剩空条部分，宽度和填充率都会失真。
        bright = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) > 60).astype(np.uint8)
        for mask in masks.values():
            bright |= (mask > 0).astype(np.uint8)
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
        min_width = max(40, int(width * 0.03))
        # 条高上限必须遵守配置的 max_bar_height_px；此前按整个探测带高度的 60%
        # 放宽，会把底部 HUD 面板/聊天区的大亮块误判成 HP 条，覆盖正确几何并
        # 读出 HP=0 触发 Safety 死亡停手。
        max_height = self._max_bar_height
        boxes: list[tuple[tuple[int, int, int, int], dict[str, int]]] = []
        for index in range(1, count):
            x, y, w, h, area = (int(value) for value in stats[index])
            if h < self._min_bar_height or h > max_height:
                continue
            if w < min_width or w < 4 * h:
                continue
            if area / float(max(1, w * h)) < self._group_min_fill:
                continue
            counts = {
                key: int(cv2.countNonZero(mask[y : y + h, x : x + w]))
                for key, mask in masks.items()
            }
            boxes.append(((bx + x, by + y, w, h), counts))
        if len(boxes) < 2:
            return {}
        rows: list[list[tuple[tuple[int, int, int, int], dict[str, int]]]] = []
        for box in sorted(boxes, key=lambda item: item[0][1] + item[0][3] / 2.0):
            center_y = box[0][1] + box[0][3] / 2.0
            for row in rows:
                first = row[0][0]
                tolerance = max(4.0, min(box[0][3], first[3]) * 0.6)
                if abs(center_y - (first[1] + first[3] / 2.0)) <= tolerance:
                    row.append(box)
                    break
            else:
                rows.append([box])
        rows = [row for row in rows if len(row) >= 2]
        if not rows:
            return {}
        rows.sort(
            key=lambda row: (sum(sum(box[1].values()) for box in row), row[0][0][1])
        )
        row = sorted(rows[-1], key=lambda item: item[0][0])[:3]
        assigned: dict[str, tuple[int, int, int, int]] = {}
        used: set[int] = set()
        for key in ("hp", "mp", "exp"):
            best = -1
            for index, (_rect, counts) in enumerate(row):
                if index in used or counts[key] < self._detect_min_pixels:
                    continue
                if best < 0 or counts[key] > row[best][1][key]:
                    best = index
            if best >= 0:
                assigned[key] = row[best][0]
                used.add(best)
        remaining = [rect for index, (rect, _counts) in enumerate(row) if index not in used]
        for key in ("hp", "mp", "exp"):
            if key not in assigned and remaining and used:
                assigned[key] = remaining.pop(0)
        if "hp" not in assigned or "mp" not in assigned:
            return {}
        return assigned

    def _legacy_pair(self, frame, width: int, height: int) -> dict:
        """旧版自动探测：找“HUD 条组”，再按分隔线拆成血/蓝条。

        这个游戏的 HUD 既可能是上下叠放，也可能是 HP/MP/EXP 同一行并排，
        旧版「单色最长横条 + 上下相邻」会直接失效。做法：

        1. 在底部 ``auto_band`` 内找“亮色薄横条组”连通域：
           宽 ≥ ``min_bar_width_ratio``、高 3~24px、长宽比 ≥4、矩形填充率 ≥
           ``group_min_fill_ratio``；
        2. 组内必须同时含红/蓝填充像素，否则不是血蓝条组；
        3. 用组的上/下边框的暗色分隔列（或左右边框的暗色分隔行）拆成子条；
        4. 按子条内的红/蓝像素数分别归类为 HP/MP。

        找不到合格组时复用上一次几何（区分 HP=0 与状态栏消失），
        从未读到过则返回空字典，按“未配置”静默降级。EXP 永不自动探测。
        """
        need_hp = self._explicit["hp"] is None
        need_mp = self._explicit["mp"] is None
        if not need_hp and not need_mp:
            return {}
        band = self._band_rect(width, height)
        if band is None:
            return {}
        bx, by, bw, bh = band
        hsv = cv2.cvtColor(frame[by : by + bh, bx : bx + bw], cv2.COLOR_BGR2HSV)
        hp_mask = self._mask(hsv, "hp")
        mp_mask = self._mask(hsv, "mp")
        value = hsv[:, :, 2]
        sat = hsv[:, :, 1]
        bright = ((value > 90) & ((sat < 70) | (sat > 80))).astype(np.uint8) * 255
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
        min_group_width = max(30, int(width * self._min_bar_width_ratio))
        best = None
        for index in range(1, count):
            x, y, w, h, area = (int(item) for item in stats[index])
            if w < min_group_width or h < self._min_bar_height or h > self._max_bar_height:
                continue
            if w < 4 * h or area / float(max(1, w * h)) < self._group_min_fill:
                continue
            hp_count = int(cv2.countNonZero(hp_mask[y : y + h, x : x + w]))
            mp_count = int(cv2.countNonZero(mp_mask[y : y + h, x : x + w]))
            if hp_count < self._detect_min_pixels or mp_count < self._detect_min_pixels:
                continue
            score = w * h
            if best is None or score > best[0]:
                best = (score, index, x, y, w, h)
        if best is None:
            fallback = self._fallback_pair(
                stats, count, hp_mask, mp_mask, bx, by, width
            )
            if fallback is not None:
                rects = fallback
            else:
                return self._cached_pair(need_hp, need_mp)
        else:
            _, _index, gx, gy, gw, gh = best
            sub_rects = self._split_group(
                bright[gy : gy + gh, gx : gx + gw], bx + gx, by + gy, gw, gh, width
            )
            if len(sub_rects) < 2:
                return self._cached_pair(need_hp, need_mp)
            candidates = []
            for rect in sub_rects:
                rx, ry, rw, rh = rect
                lx, ly = rx - bx, ry - by
                hp_count = int(cv2.countNonZero(hp_mask[ly : ly + rh, lx : lx + rw]))
                mp_count = int(cv2.countNonZero(mp_mask[ly : ly + rh, lx : lx + rw]))
                candidates.append((rect, hp_count, mp_count))
            hp_index = max(range(len(candidates)), key=lambda i: candidates[i][1])
            mp_index = max(range(len(candidates)), key=lambda i: candidates[i][2])
            if hp_index == mp_index:
                return self._cached_pair(need_hp, need_mp)
            if candidates[hp_index][1] < self._detect_min_pixels:
                return self._cached_pair(need_hp, need_mp)
            if candidates[mp_index][2] < self._detect_min_pixels:
                return self._cached_pair(need_hp, need_mp)
            rects = {"hp": candidates[hp_index][0], "mp": candidates[mp_index][0]}
        result: dict[str, tuple[int, int, int, int]] = {}
        for key in ("hp", "mp"):
            if (key == "hp" and not need_hp) or (key == "mp" and not need_mp):
                continue
            rect = rects[key]
            env = self._auto[key]
            if env is None:
                env = [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]]
            else:
                env = [
                    min(env[0], rect[0]),
                    min(env[1], rect[1]),
                    max(env[2], rect[0] + rect[2]),
                    max(env[3], rect[1] + rect[3]),
                ]
            self._auto[key] = env
            result[key] = (env[0], rect[1], max(1, env[2] - env[0]), rect[3])
        return result

    def _fallback_pair(
        self,
        stats,
        count: int,
        hp_mask: np.ndarray,
        mp_mask: np.ndarray,
        band_x: int,
        band_y: int,
        width: int,
    ) -> dict | None:
        """退化路径：红/蓝条是分离连通域时，按相邻布局配对。

        真实 HUD 通常由外框把 HP/MP 连成一个条组；但某些分辨率/皮肤下
        两条各自独立。此时按“同一行且水平相邻”或“同一列且垂直相邻”
        配对。注意：分离连通域只能看到已填充部分，百分比依赖历史最大宽度。
        """
        min_width = max(30, int(width * self._min_bar_width_ratio))
        bars = []
        for index in range(1, count):
            x, y, w, h, area = (int(item) for item in stats[index])
            if w < min_width or h < self._min_bar_height or h > self._max_bar_height:
                continue
            if w < 4 * h or area / float(max(1, w * h)) < self._group_min_fill:
                continue
            hp_count = int(cv2.countNonZero(hp_mask[y : y + h, x : x + w]))
            mp_count = int(cv2.countNonZero(mp_mask[y : y + h, x : x + w]))
            if hp_count < self._detect_min_pixels and mp_count < self._detect_min_pixels:
                continue
            bars.append(((band_x + x, band_y + y, w, h), hp_count, mp_count))
        best = None
        for i in range(len(bars)):
            for j in range(i + 1, len(bars)):
                a, b = bars[i], bars[j]
                if a[1] >= self._detect_min_pixels and b[2] >= self._detect_min_pixels:
                    hp_rect, mp_rect = a[0], b[0]
                elif b[1] >= self._detect_min_pixels and a[2] >= self._detect_min_pixels:
                    hp_rect, mp_rect = b[0], a[0]
                else:
                    continue
                hx, hy, hw, hh = hp_rect
                mx, my, mw, mh = mp_rect
                gap_x = max(hx, mx) - min(hx + hw, mx + mw)
                gap_y = max(hy, my) - min(hy + hh, my + mh)
                overlap_x = min(hx + hw, mx + mw) - max(hx, mx)
                overlap_y = min(hy + hh, my + mh) - max(hy, my)
                horizontal = overlap_y >= 0.5 * min(hh, mh) and gap_x <= self._pair_max_gap
                vertical = overlap_x >= 0.5 * min(hw, mw) and gap_y <= self._pair_max_gap
                if not horizontal and not vertical:
                    continue
                score = abs((hx + hw * 0.5) - (mx + mw * 0.5)) + abs(
                    (hy + hh * 0.5) - (my + mh * 0.5)
                )
                if best is None or score < best[0]:
                    best = (score, hp_rect, mp_rect)
        if best is None:
            return None
        return {"hp": best[1], "mp": best[2]}

    def _cached_pair(self, need_hp: bool, need_mp: bool) -> dict:
        hp = self._cached_rect("hp")
        mp = self._cached_rect("mp")
        result = {}
        if need_hp and hp is not None:
            result["hp"] = hp
        if need_mp and mp is not None:
            result["mp"] = mp
        return result

    def _split_group(
        self,
        mask: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        frame_width: int,
    ) -> list[tuple[int, int, int, int]]:
        """按条组边框上的暗色分隔线拆子条，支持横向/纵向布局。"""
        min_sub = max(20, int(frame_width * self._auto_min_sub_width_ratio))

        def _runs(line: np.ndarray) -> list[tuple[int, int]]:
            cuts = []
            for index in range(2, len(line) - 2):
                if not line[index] and line[max(0, index - 3) : index].any() and line[
                    index + 1 : index + 4
                ].any():
                    cuts.append(index)
            if not cuts:
                return []
            grouped = []
            start = prev = cuts[0]
            for cut in cuts[1:]:
                if cut <= prev + 1:
                    prev = cut
                else:
                    grouped.append((start + prev) // 2)
                    start = prev = cut
            grouped.append((start + prev) // 2)
            boundaries = [0] + grouped + [len(line)]
            return [
                (boundaries[i], boundaries[i + 1])
                for i in range(len(boundaries) - 1)
                if boundaries[i + 1] - boundaries[i] >= min_sub
            ]

        # 横向布局：在上/下边框找暗色分隔列。
        for row in (0, height - 1):
            runs = _runs(mask[row] > 0)
            if len(runs) >= 2:
                return [(x + start, y, end - start, height) for start, end in runs]
        # 纵向布局：在左/右边框找暗色分隔行。
        for col in (0, width - 1):
            runs = _runs(mask[:, col] > 0)
            if len(runs) >= 2:
                return [(x, y + start, width, end - start) for start, end in runs]
        # 兜底：等分（仅当宽度足够容纳两条）。
        if width >= 2 * min_sub:
            half = width // 2
            return [(x, y, half, height), (x + half, y, width - half, height)]
        return []

    def _cached_rect(self, key: str) -> tuple[int, int, int, int] | None:
        env = self._auto[key]
        if env is None:
            return None
        return env[0], env[1], max(1, env[2] - env[0]), max(1, env[3] - env[1])

    def _band_rect(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        roi = _norm_rect(self._params["roi"], width, height)
        if roi is not None:
            return roi
        try:
            ny0, ny1 = (float(value) for value in self._params["auto_band"])
        except (TypeError, ValueError):
            return None
        y0 = max(0, min(height - 1, half_up(ny0 * height)))
        y1 = max(y0 + 1, min(height, half_up(ny1 * height)))
        return 0, y0, width, y1 - y0

    def _detect_rect(
        self, mask: np.ndarray, offset_x: int, offset_y: int
    ) -> tuple[int, int, int, int] | None:
        """在掩码里找「最长/最厚的一条横条」，返回像素矩形。"""
        if mask.size == 0:
            return None
        counts = mask.sum(axis=1)
        rows = np.flatnonzero(counts >= self._detect_min_pixels)
        if rows.size == 0:
            return None
        splits = np.where(np.diff(rows) > 1)[0]
        runs = np.split(rows, splits + 1)
        best = max(runs, key=lambda run: int(counts[run].sum()))
        y0, y1 = int(best[0]), int(best[-1])
        sub = mask[y0 : y1 + 1]
        cols = np.flatnonzero(sub.any(axis=0))
        if cols.size == 0:
            return None
        x0, x1 = int(cols[0]), int(cols[-1])
        return offset_x + x0, offset_y + y0, x1 - x0 + 1, y1 - y0 + 1

    # ---- 慢通道：OCR ----------------------------------------------------

    @property
    def _ocr_roi(self):
        # 状态栏文字区域与色条粗定位 roi 可分开标定：roi 覆盖 HP/MP/EXP 色条，
        # ocr_roi 覆盖同一行文字（含 EXP 精确数值），未配置时回退 roi。
        value = self._params.get("ocr_roi")
        return value if value is not None else self._params["roi"]

    def _submit_ocr(self, frame, now: float) -> None:
        if self._ocr_reader is None or now - self._last_ocr_submit < self._ocr_interval:
            return
        self._last_ocr_submit = now
        height, width = int(frame.shape[0]), int(frame.shape[1])
        roi = _norm_rect(self._ocr_roi, width, height)
        crop = frame if roi is None else frame[roi[1] : roi[1] + roi[3], roi[0] : roi[0] + roi[2]]
        if crop.size == 0:
            return
        with self._ocr_lock:
            self._ocr_pending = crop.copy()
        self._ocr_wake.set()

    def _ocr_loop(self) -> None:
        while not self._ocr_stop.is_set():
            frame = self._take_ocr()
            if frame is None:
                self._ocr_wake.wait(0.2)
                self._ocr_wake.clear()
                continue
            try:
                raw = self._ocr_reader(frame)
                values = self._validate_ocr(raw)
                if values is not None:
                    with self._ocr_lock:
                        self._ocr_values = values
            except Exception as exc:  # OCR 失败只降级，绝不影响快通道
                self.last_error = f"{type(exc).__name__}: {exc}"

    def _take_ocr(self):
        with self._ocr_lock:
            frame = self._ocr_pending
            self._ocr_pending = None
        return frame

    def _validate_ocr(self, raw) -> dict | None:
        if not isinstance(raw, dict):
            return None
        values: dict = {"ts": self._clock()}
        try:
            hp_int = None if raw.get("hp_int") is None else int(raw["hp_int"])
            mp_int = None if raw.get("mp_int") is None else int(raw["mp_int"])
            hp_max = None if raw.get("hp_max") is None else int(raw["hp_max"])
            mp_max = None if raw.get("mp_max") is None else int(raw["mp_max"])
            exp_int = None if raw.get("exp_int") is None else int(raw["exp_int"])
        except (TypeError, ValueError):
            return None
        if hp_int is not None and hp_max is not None and hp_max > 0 and 0 <= hp_int <= hp_max:
            values["hp_pct"] = hp_int * 100.0 / hp_max
        if mp_int is not None and mp_max is not None and mp_max > 0 and 0 <= mp_int <= mp_max:
            values["mp_pct"] = mp_int * 100.0 / mp_max
        if exp_int is not None and exp_int >= 0:
            last_exp = self._last_ocr_exp
            digit_error = (
                last_exp is not None
                and last_exp > 0
                and exp_int > last_exp * _EXP_MAX_JUMP_RATIO + _EXP_MAX_JUMP_SLACK
            )
            if (
                last_exp is not None
                and abs(exp_int - last_exp) > self._exp_max_jump
            ) or digit_error:
                # 数字插入/跳变：丢弃本次读数，保留上一次有效 EXP。
                exp_int = last_exp
            else:
                self._last_ocr_exp = exp_int
            values["exp_int"] = exp_int
        return values if len(values) > 1 else None

    def _fresh_ocr(self, now: float) -> dict | None:
        if self._ocr_reader is None:
            return None
        with self._ocr_lock:
            values = self._ocr_values
        if values is None or now - values["ts"] > self._ocr_max_age:
            return None
        return values
