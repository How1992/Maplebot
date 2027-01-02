"""第 1 层小地图定位适配层（T2.2 + T2.3）。

内部调用 vendor 源码基线 ``src/vision/tracker.py`` 的 MinimapTracker 与
``src/vision/minimap_canvas.py`` 的 match_opaque_viewport，不改写源码；
对外只写主方案契约 ``ObservationPacket`` 的 ``raw_wx / raw_wy / red_dots / portals /
rune_pos / minimap_view``，vendor 的 TrackerResult 命名与类型不越出本模块。

实现铁律（参考实现可借鉴点对照表，必须随代码保留）：

1. Half-Up 取整（五-6①）：所有尺寸缩放一律 ``int(math.floor(x + 0.5))``
   （见 ``minimap_geometry.half_up``），禁用 Python ``round()``——银行家舍入在 1.5x DPI 缩放、
   画布尺寸 ``n % 4 == 3`` 时会产生 1px 模板偏移与系统性横向偏差。
2. 假黄点抑制（五-6③）：减去静态 canvas BGR 背景（WZ miniMap.canvas 不含人物黄点、
   传送门与玩家标记）+ 目标面积/形状评分，滤掉黄色地砖与 NPC 任务灯泡。
   背景解释不了的黄色像素才算动态候选；被背景解释的黄色一律不采信。
3. EMA 只用于速度，不得用于坐标（五-6④）：世界坐标一律取当帧原始亚像素读数
   （vendor 的 ``subpixel_pos``），其 ``smoothed_norm_pos`` 只参与速度估计。
4. 卷轴逆解（一-1②）：``canvas_w > visible_w + 5`` 才判为可卷轴，用完整 Canvas 灰度模板匹配
   逆解 offset；``offset == 0`` 是合法匹配结果，必须用独立布尔 ``matched_x / matched_y`` 判定，
   不能用「offset 为 0」反推「没匹配上」。
5. 滚动 3 帧共识（五-6②）：卷轴跳变需连续 3 帧一致才接受，防单帧误配。
6. 匹配失败几何兜底（一-1③）：黄点位于视口左 45% 以内 offset=0、右 55% 以外 offset=满幅、
   中间 10% 线性插值；不崩、不抛异常。
7. 记录 offset / match_score / match_reason 供回放排错（一-1⑥），写入 ``ObservationPacket.minimap_view``。
8. 降级规则（用户裁定）：缺少兼容 canvas 底图的地图**不报错阻塞主流程**，
   自动跳过假黄点抑制与卷轴逆解，并在 ``match_reason`` 记录原因。
"""

from __future__ import annotations

import json
import math
import time

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from contracts import MinimapView, ObservationPacket
from perception.minimap_geometry import MinimapGeometry, half_up
from perception.timing import PerceptionTimings

# vendor 黄点 HSV 门限（与 tracker.detect 一致），本模块只用于抑制与补救扫描。
_YELLOW_LOW = np.array([22, 80, 185], np.uint8)
_YELLOW_HIGH = np.array([32, 255, 255], np.uint8)
# 候选窗口半径：质心周围 11x11 足以覆盖 4~7px 黄点及其描边。
_DOT_WINDOW = 5
# 一-1②：视口比画布小超过该值才判为可卷轴。
_SCROLL_MARGIN = 5
# 五-6②：卷轴跳变需连续 3 帧一致才接受。
_CONSENSUS_FRAMES = 3
# 一-1③：几何兜底的 45% / 55% 分界。
_FALLBACK_LOW = 0.45
_FALLBACK_HIGH = 0.55
# 判定「被静态背景解释」的颜色容差（采集卡噪声 + 缩放混色）。
_BACKGROUND_TOLERANCE = 28
# 候选黄点中动态像素占比低于该值即判定为静态假黄点。
_DYNAMIC_RATIO = 0.5
# 补救扫描沿用 vendor 的候选尺寸与面积/密度门限。
_RESCUE_AREA_RANGE = (5, 60)
_RESCUE_MIN_DENSITY = 0.28
# 与 vendor legacy 一致：连通域略大于标准黄点（抗锯齿/与同色地形粘连）时，
# 在组件内按允许尺寸滑窗提取候选，并施加轻微惩罚避免压过完整标准黄点。
_RESCUE_EXTRACT_MAX_AREA = 120
_RESCUE_EXTRACT_MAX_SIZE = (24, 16)
_RESCUE_EXTRACT_PENALTY = 0.08
# 组件本身紧凑（抗锯齿只多 1~2px）时用整个组件外扩 1px 重算质心，避免滑窗切线偏置。
_RESCUE_COMPACT_MAX_SIZE = (10, 10)
# 与 vendor outlined 算法的歧义余量一致：最优与次优分差小于该值即放弃。
_AMBIGUITY_MARGIN = 0.04
# 连续丢点达到该帧数时清掉 vendor 缓存的内画布框，强制下一帧重新框选。
# 切图/加载瞬间 minimap 面板尚未完全展开时，vendor 可能缓存一个偏窄的框
# （例如 146 宽而真实画布 177 宽），玩家走到被裁掉的右侧区域后黄点永远落不到
# 框内；vendor 的缓存校验只看子框背景匹配，不会发现框偏窄。这里在适配层兜底：
# 连续丢点就要求重新框选（不改 vendor 源码）。
_INNER_BOX_REFRESH_MISSES = 3
_BASE_CLIENT_HEIGHT = 768.0
# 小地图黄点 → 脚底的标定文件；缺文件或缺字段按 0 处理（行为与修正前一致）。
_PHYSICS_PROFILE = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"
_DOT_Y_OFFSET_KEY = "minimap_dot_y_offset_px"


def load_dot_y_offset_px(path: Path | str | None = None) -> float:
    """读取「小地图黄点 → 脚底」的 Y 偏移（世界像素）。

    黄点画在角色身体中心、foothold 是脚底，实测该偏差为常数（射手训练场I 两个
    高度点分别 +43px / +46.5px）。缺失或非法时按 0 处理，保持旧行为。
    """
    target = Path(path) if path is not None else _PHYSICS_PROFILE
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0
    value = data.get(_DOT_Y_OFFSET_KEY, 0.0)
    try:
        offset = float(value)
    except (TypeError, ValueError):
        return 0.0
    return offset if math.isfinite(offset) else 0.0


class MinimapAdapter:
    """把 vendor MinimapTracker 的读数适配成主方案 ``ObservationPacket`` 字段。"""

    def __init__(
        self,
        timings: PerceptionTimings | None = None,
        display_scale: float = 1.0,
        resolution_adaptive: bool = False,
        yellow_algorithm: str = "outlined",
        enable_template_tracking: bool = False,
        manual_inner_box: tuple[int, int, int, int] | None = None,
        geometry_provider: Callable[[int, float], MinimapGeometry | None] | None = None,
        map_name: object | None = None,
        background_tolerance: int = _BACKGROUND_TOLERANCE,
        dynamic_ratio: float = _DYNAMIC_RATIO,
        dot_y_offset_px: float | None = None,
        rune_detector=None,
    ) -> None:
        from vendor import ensure_paths

        ensure_paths()
        from src.vision.tracker import MinimapTracker

        self._timings = timings if timings is not None else PerceptionTimings()
        self._display_scale = float(display_scale)
        self._effective_scale = float(display_scale)
        self._resolution_adaptive = bool(resolution_adaptive)
        self._geometry_provider = geometry_provider
        self._map_name = map_name
        self._manual_inner_box = manual_inner_box
        self._background_tolerance = int(background_tolerance)
        self._dynamic_ratio = float(dynamic_ratio)
        self._rune = rune_detector
        self._dot_y_offset = (
            load_dot_y_offset_px() if dot_y_offset_px is None else float(dot_y_offset_px)
        )

        self._tracker = MinimapTracker(
            search_roi=(0, 0, 720, 540),
            enable_template_tracking=bool(enable_template_tracking),
        )
        self._tracker.set_yellow_dot_algorithm(yellow_algorithm)
        self._tracker.set_minimap_display_scale(self._effective_scale, adaptive=self._resolution_adaptive)
        if manual_inner_box is not None:
            self._tracker.set_manual_inner_box(manual_inner_box)

        self._geometry: MinimapGeometry | None = None
        self._map_id: int | None = None
        self._follow_ocr = True
        self._frame_shape: tuple[int, int] | None = None
        self._inner_box: tuple[int, int, int, int] | None = None
        self._subpixel: tuple[float, float] | None = None
        self._yellow_confidence = 0.0
        self._dot_miss_frames = 0
        self._background_suppression = False
        self._accepted_offset: tuple[int, int] | None = None
        self._pending_offset: tuple[int, int] | None = None
        self._pending_hits = 0
        self._static_rejects = 0
        self._rescues = 0
        self.last_error = ""
        self.last_view = MinimapView()

    # ---- 对外状态 -------------------------------------------------------

    @property
    def map_id(self) -> int | None:
        return self._map_id

    @property
    def geometry(self) -> MinimapGeometry | None:
        """只读：当前使用的小地图几何（HUD 小地图浮窗/电子围栏做世界坐标换算复用同一份口径）。"""
        return self._geometry

    @property
    def inner_box(self) -> tuple[int, int, int, int] | None:
        """当前帧锁定的纯净内画布 (x, y, w, h)，帧坐标系。"""
        return self._inner_box

    @property
    def subpixel(self) -> tuple[float, float] | None:
        """内画布坐标系下的黄点亚像素质心（未经任何平滑）。"""
        return self._subpixel

    @property
    def yellow_confidence(self) -> float:
        return self._yellow_confidence

    @property
    def measurement_step_px(self) -> float | None:
        """当前地图每个小地图像素对应的世界单位（供 StateEstimator 覆盖量化刻度）。"""
        return None if self._geometry is None else float(self._geometry.step_x)

    @property
    def geometry_steps(self) -> tuple[float, float] | None:
        """(step_x, step_y)：供 CV world_camera 上下文与参考 locator 对齐。"""
        geometry = self._geometry
        if geometry is None:
            return None
        return (float(geometry.step_x), float(geometry.step_y))

    @property
    def dot_y_offset_px(self) -> float:
        """黄点中心 → 脚底世界 Y 的固定偏移；构造 CV 黄点世界坐标时要扣掉。"""
        return float(self._dot_y_offset)

    @property
    def background_suppression(self) -> bool:
        """本帧是否执行了静态 canvas 背景扣除。"""
        return self._background_suppression

    @property
    def static_rejects(self) -> int:
        return self._static_rejects

    @property
    def rescues(self) -> int:
        return self._rescues

    # ---- 地图与几何 -----------------------------------------------------

    def set_map(self, map_id: int | None) -> None:
        """切换地图：清空上一张图的画布框、轨迹与卷轴共识，并按 map_id 取几何。"""
        if map_id == self._map_id:
            return
        self._map_id = map_id
        self._tracker.reset_map_calibration()
        self._geometry = None
        self._subpixel = None
        self._inner_box = None
        self._reset_consensus()
        if self._rune is not None and hasattr(self._rune, "reset"):
            self._rune.reset()
        if map_id is not None and self._geometry_provider is not None:
            self._geometry = self._geometry_provider(int(map_id), self._effective_scale)
            self._feed_geometry()
        if self._manual_inner_box is not None:
            self._tracker.set_manual_inner_box(self._manual_inner_box)

    def _feed_geometry(self) -> None:
        geometry = self._geometry
        # 降级规则：无兼容底图时不把 canvas 喂给 vendor，保留纯几何探测。
        if geometry is None or not geometry.canvas_ready:
            return
        self._tracker.set_expected_canvas_image(
            geometry.canvas_grays[0],
            identity=(geometry.map_id, geometry.display_scale),
            image_variants=geometry.canvas_grays,
            opaque_mask=geometry.opaque_mask,
        )

    def _sync_map(self) -> None:
        if self._map_name is None or not self._follow_ocr:
            return
        self.set_map(getattr(self._map_name, "map_id", None))

    def set_follow_ocr(self, enabled: bool) -> None:
        """手动锁图时暂停跟随 OCR；恢复后再由 ``_sync_map`` 接管。"""
        self._follow_ocr = bool(enabled)

    def _adapt_frame(self, shape: tuple[int, ...]) -> None:
        size = (int(shape[0]), int(shape[1]))
        if size == self._frame_shape:
            return
        self._frame_shape = size
        if not self._resolution_adaptive:
            return
        scale = self._display_scale * (size[0] / _BASE_CLIENT_HEIGHT)
        if abs(scale - self._effective_scale) <= 1e-6:
            return
        self._effective_scale = scale
        self._tracker.set_minimap_display_scale(scale, adaptive=True)
        self._reset_consensus()
        if self._map_id is not None and self._geometry_provider is not None:
            self._geometry = self._geometry_provider(int(self._map_id), scale)
            self._feed_geometry()

    def _reset_consensus(self) -> None:
        self._accepted_offset = None
        self._pending_offset = None
        self._pending_hits = 0

    # ---- 每帧观测 -------------------------------------------------------

    def observe(self, packet: ObservationPacket, frame: np.ndarray) -> None:
        """作为 ``PerceptionPump`` 消费者：把本帧小地图结果写回 packet 的第 1 层字段。"""
        started = time.perf_counter()
        view = MinimapView()
        self.last_view = view
        packet.minimap_view = view
        packet.raw_wx = packet.raw_wy = None
        packet.red_dots = []
        packet.portals = []
        # 规则 3：传送门蓝圈只进 portals；rune_pos 只认符文专用检测，绝不由蓝圈填充。
        packet.rune_pos = None
        self._background_suppression = False
        try:
            if frame is None or frame.size == 0:
                view.match_reason = "no_frame"
                return
            self._sync_map()
            self._adapt_frame(frame.shape)
            result = self._tracker.detect(frame)
            self._yellow_confidence = float(getattr(result, "yellow_confidence", 0.0))
            inner_box = result.inner_box
            if inner_box is None:
                view.match_reason = "no_inner_box"
                self._inner_box = None
                self._subpixel = None
                return
            self._inner_box = tuple(int(value) for value in inner_box)
            view.inner_box = self._inner_box
            x, y, width, height = self._inner_box
            crop = frame[y:y + height, x:x + width]

            geometry = self._geometry
            offset = None
            if geometry is None:
                view.match_reason = "no_geometry"
            else:
                offset = self._resolve_scroll(crop, geometry, result.subpixel_pos, view)

            # 五-6③ 假黄点抑制：减去静态 canvas BGR 背景 + 目标面积/形状评分。
            static = self._static_mask(crop, geometry, offset)
            subpixel = result.subpixel_pos
            if static is not None:
                self._background_suppression = True
                if subpixel is not None and not self._yellow_is_dynamic(crop, subpixel, static):
                    self._static_rejects += 1
                    subpixel = None
                if subpixel is None:
                    # vendor 命中静态假黄点，或因多候选歧义直接放弃时，
                    # 只在背景解释不了的黄色像素里按面积/形状重新评选。
                    subpixel = self._rescue_dynamic_yellow(crop, static)
                    if subpixel is not None:
                        self._rescues += 1
            # 五-6④ 坐标只用当帧原始亚像素读数；vendor 的 EMA 仅服务速度估计。
            self._subpixel = (float(subpixel[0]), float(subpixel[1])) if subpixel is not None else None
            # 预览叠加拿这个点画黄点圈（源码 preview 用 tr.subpixel_pos）。
            view.dot = self._subpixel

            # 连续丢点 + 已绑定画布：强制下一帧重新框选小地图内画布，
            # 修复切图/加载期缓存偏窄内框导致玩家走到右侧后黄点被裁掉的问题。
            if self._subpixel is None:
                self._dot_miss_frames += 1
                if (
                    self._manual_inner_box is None
                    and self._dot_miss_frames >= _INNER_BOX_REFRESH_MISSES
                    and geometry is not None
                    and geometry.canvas_ready
                ):
                    self._dot_miss_frames = 0
                    self._inner_box = None
                    self._tracker.set_manual_inner_box(None)
                    # 重新框选内画布后裁切尺寸会变，旧卷轴 offset 共识不再可信。
                    self._reset_consensus()
            else:
                self._dot_miss_frames = 0

            if offset is not None and geometry is not None and self._subpixel is not None:
                packet.raw_wx, packet.raw_wy = geometry.world(
                    self._subpixel[0] + offset[0], self._subpixel[1] + offset[1]
                )
                # 小地图黄点画在角色身体中心，而 foothold 是世界脚底坐标：
                # 脚底 Y = 黄点 Y + 偏移。实测该偏差为常数（射手训练场I：平地 +43px、
                # 上层平台 +46.5px，高度差 780px 只变 3.5px → 常数而非比例尺误差）。
                # 不修正会让 plat_id 恒为 None、CRESTING 判据整体偏 44px。
                packet.raw_wy += self._dot_y_offset
            packet.red_dots = self._markers_to_world(result.other_players, geometry, offset)
            packet.portals = self._markers_to_world(result.portals, geometry, offset)
            # T5.3 符文：只认小地图专用模板检测，绝不混入传送门蓝圈。
            if self._rune is not None and geometry is not None and offset is not None:
                try:
                    local = self._rune.detect(crop)
                except Exception as exc:  # 符文检测失败不得拖垮小地图定位
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    local = None
                if local is not None:
                    packet.rune_pos = geometry.world(
                        float(local[0]) + offset[0], float(local[1]) + offset[1]
                    )
        except Exception as exc:
            # 感知异常不得杀死 60Hz 取帧泵；记录后本帧不产出坐标。
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._subpixel = None
            packet.raw_wx = packet.raw_wy = None
            packet.red_dots = []
            packet.portals = []
            packet.rune_pos = None
            view.match_reason = "exception"
        finally:
            self._timings.minimap_ms = (time.perf_counter() - started) * 1000.0

    # ---- 卷轴逆解（T2.3） -----------------------------------------------

    def _resolve_scroll(
        self,
        crop: np.ndarray,
        geometry: MinimapGeometry,
        dot: tuple[float, float] | None,
        view: MinimapView,
    ) -> tuple[int, int] | None:
        """求视口在完整 Canvas 上的 offset；不可得时返回 None（上层降级）。"""
        canvas_width, canvas_height = geometry.size
        height, width = crop.shape[:2]
        scroll_x = canvas_width > width + _SCROLL_MARGIN
        scroll_y = canvas_height > height + _SCROLL_MARGIN
        if not scroll_x and not scroll_y:
            # 一-1②：两轴都不滚动时 offset 确定为 0，无需底图。
            view.scroll_offset_x = view.scroll_offset_y = 0.0
            view.matched_x = view.matched_y = True
            view.match_reason = "no_scroll"
            self._reset_consensus()
            return 0, 0
        if not geometry.canvas_ready:
            # 降级规则：无兼容底图 → 跳过卷轴逆解，不报错。
            view.match_reason = f"canvas_unavailable:{geometry.canvas_reason}"
            return None

        matched = self._match_offset(crop, geometry)
        if matched is not None:
            score, px, py = matched
            view.match_score = score
            offset, accepted = self._accept_offset((px, py))
            # 一-1②：offset==0 也可能是合法匹配结果，用独立布尔标记，不靠数值反推。
            view.matched_x = view.matched_y = True
            view.match_reason = "matched" if accepted else "consensus_pending"
            view.scroll_offset_x, view.scroll_offset_y = float(offset[0]), float(offset[1])
            return offset

        if dot is None:
            view.match_reason = "no_dot_for_fallback"
            return self._accepted_offset
        # 一-1③：匹配失败走几何兜底，不崩。
        offset_x = self._fallback_axis(dot[0], width, canvas_width) if scroll_x else 0
        offset_y = self._fallback_axis(dot[1], height, canvas_height) if scroll_y else 0
        view.matched_x = view.matched_y = False
        view.match_reason = "fallback_geometry"
        view.scroll_offset_x, view.scroll_offset_y = float(offset_x), float(offset_y)
        return offset_x, offset_y

    def _match_offset(
        self, crop: np.ndarray, geometry: MinimapGeometry
    ) -> tuple[float, int, int] | None:
        """完整 Canvas 灰度模板匹配逆解 offset（vendor match_opaque_viewport）。"""
        if geometry.opaque_mask is None or not geometry.canvas_grays:
            return None
        from src.vision.minimap_canvas import match_opaque_viewport

        canvas_width, canvas_height = geometry.size
        height, width = crop.shape[:2]
        viewport = crop[:min(height, canvas_height), :min(width, canvas_width)]
        if viewport.size == 0:
            return None
        for gray in geometry.canvas_grays:
            found = match_opaque_viewport(viewport, gray, geometry.opaque_mask, geometry.display_scale)
            if found is not None:
                score, (px, py) = found
                return float(score), int(px), int(py)
        return None

    def _accept_offset(self, candidate: tuple[int, int]) -> tuple[tuple[int, int], bool]:
        """五-6②：跳变需连续 ``_CONSENSUS_FRAMES`` 帧一致才接受；期间沿用旧 offset。"""
        if self._accepted_offset is None or candidate == self._accepted_offset:
            self._accepted_offset = candidate
            self._pending_offset = None
            self._pending_hits = 0
            return candidate, True
        if candidate == self._pending_offset:
            self._pending_hits += 1
        else:
            self._pending_offset = candidate
            self._pending_hits = 1
        if self._pending_hits >= _CONSENSUS_FRAMES:
            self._accepted_offset = candidate
            self._pending_offset = None
            self._pending_hits = 0
            return candidate, True
        return self._accepted_offset, False

    @staticmethod
    def _fallback_axis(dot: float, visible: int, canvas: int) -> int:
        """一-1③：黄点左 45% 以内 offset=0、右 55% 以外 offset=满幅、中间 10% 线性插值。"""
        full = max(0, canvas - visible)
        if full <= 0 or visible <= 0:
            return 0
        ratio = dot / float(visible)
        if ratio <= _FALLBACK_LOW:
            return 0
        if ratio >= _FALLBACK_HIGH:
            return full
        span = _FALLBACK_HIGH - _FALLBACK_LOW
        return half_up(full * (ratio - _FALLBACK_LOW) / span)

    # ---- 背景扣除与假黄点抑制 -------------------------------------------

    def _static_mask(
        self,
        crop: np.ndarray,
        geometry: MinimapGeometry | None,
        offset: tuple[int, int] | None,
    ) -> np.ndarray | None:
        """返回与 crop 同尺寸的布尔掩膜：True 表示该像素被静态 canvas 背景解释。"""
        if geometry is None or offset is None or not geometry.canvas_ready or crop.size == 0:
            return None
        if geometry.canvas_bgr is None or geometry.opaque_mask is None:
            return None
        height, width = crop.shape[:2]
        canvas_width, canvas_height = geometry.size
        ox, oy = int(offset[0]), int(offset[1])
        if ox < 0 or oy < 0:
            return None
        w2 = min(width, canvas_width - ox)
        h2 = min(height, canvas_height - oy)
        if w2 <= 0 or h2 <= 0:
            return None
        region = crop[:h2, :w2]
        background = geometry.canvas_bgr[oy:oy + h2, ox:ox + w2]
        opaque = geometry.opaque_mask[oy:oy + h2, ox:ox + w2] > 0
        difference = cv2.absdiff(region, background).max(axis=2)
        static = np.zeros((height, width), bool)
        static[:h2, :w2] = opaque & (difference <= self._background_tolerance)
        return static

    def _yellow_is_dynamic(
        self, crop: np.ndarray, subpixel: tuple[float, float], static: np.ndarray
    ) -> bool:
        """候选黄点是否无法被静态背景解释（动态标记）。"""
        x0 = max(0, int(math.floor(subpixel[0])) - _DOT_WINDOW)
        y0 = max(0, int(math.floor(subpixel[1])) - _DOT_WINDOW)
        x1 = min(crop.shape[1], x0 + 2 * _DOT_WINDOW + 1)
        y1 = min(crop.shape[0], y0 + 2 * _DOT_WINDOW + 1)
        window = crop[y0:y1, x0:x1]
        if window.size == 0:
            return False
        yellow = cv2.inRange(cv2.cvtColor(window, cv2.COLOR_BGR2HSV), _YELLOW_LOW, _YELLOW_HIGH) > 0
        total = int(np.count_nonzero(yellow))
        if total == 0:
            return False
        dynamic = int(np.count_nonzero(yellow & ~static[y0:y1, x0:x1]))
        return dynamic / total >= self._dynamic_ratio

    @staticmethod
    def _rescue_dot_score(component: np.ndarray, width: int, height: int, area: int) -> float:
        symmetry = max(
            0.0,
            (
                1.0 - float(np.mean(component != np.fliplr(component)))
                + 1.0 - float(np.mean(component != np.flipud(component)))
            )
            * 0.5,
        )
        area_fit = max(0.0, 1.0 - abs(area - 22.0) / 22.0)
        square_fit = 1.0 - abs(width - height) / max(1.0, float(max(width, height)))
        density = area / float(max(1, width * height))
        density_fit = max(0.0, 1.0 - abs(density - 0.64) / 0.50)
        return area_fit + square_fit + density_fit + symmetry

    def _rescue_dynamic_yellow(
        self, crop: np.ndarray, static: np.ndarray
    ) -> tuple[float, float] | None:
        """在背景解释不了的黄色像素里，按目标面积/形状评分重新找黄点。

        除了完整标准尺寸连通域，还按 vendor legacy 的做法支持「略大组件滑窗提取」：
        小地图亮色地形上的黄点会带 1~2px 抗锯齿光晕（实测 8x6、area 28），
        outlined 的黑描边射线门限会拒绝它，若只认 (4..7) 标准尺寸就会漏检。
        """
        yellow = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), _YELLOW_LOW, _YELLOW_HIGH)
        mask = yellow.copy()
        mask[static] = 0
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        sizes = getattr(self._tracker, "yellow_candidate_sizes", frozenset())
        scored: list[tuple[float, float, float]] = []
        crop_h, crop_w = crop.shape[:2]
        for index in range(1, count):
            x0, y0, width, height, area = (int(value) for value in stats[index])
            if area < _RESCUE_AREA_RANGE[0]:
                continue
            component = labels[y0:y0 + height, x0:x0 + width] == index
            best: tuple[float, float, float] | None = None
            extracted_box: tuple[int, int, int, int] | None = None
            if (width, height) in sizes and area <= _RESCUE_AREA_RANGE[1]:
                density = area / float(width * height)
                if density >= _RESCUE_MIN_DENSITY:
                    best = (
                        self._rescue_dot_score(component, width, height, area),
                        float(centroids[index][0]),
                        float(centroids[index][1]),
                    )
            elif (
                (width, height) not in sizes
                and area <= _RESCUE_EXTRACT_MAX_AREA
                and width <= _RESCUE_EXTRACT_MAX_SIZE[0]
                and height <= _RESCUE_EXTRACT_MAX_SIZE[1]
            ):
                for cw, ch in sorted(sizes):
                    if cw > width or ch > height:
                        continue
                    for oy in range(0, height - ch + 1):
                        for ox in range(0, width - cw + 1):
                            window = component[oy:oy + ch, ox:ox + cw]
                            area_w = int(np.count_nonzero(window))
                            if not (_RESCUE_AREA_RANGE[0] <= area_w <= _RESCUE_AREA_RANGE[1]):
                                continue
                            density = area_w / float(cw * ch)
                            if density < _RESCUE_MIN_DENSITY:
                                continue
                            score = (
                                self._rescue_dot_score(window, cw, ch, area_w)
                                - _RESCUE_EXTRACT_PENALTY
                            )
                            if best is None or score > best[0]:
                                ys, xs = np.nonzero(window)
                                best = (
                                    score,
                                    float(x0 + ox + np.mean(xs)),
                                    float(y0 + oy + np.mean(ys)),
                                )
                                extracted_box = (
                                    x0 + ox,
                                    y0 + oy,
                                    x0 + ox + cw,
                                    y0 + oy + ch,
                                )
            if best is not None:
                if extracted_box is not None:
                    # 滑窗质心会切掉抗锯齿边缘造成亚像素偏移（小地图 1px≈16 世界像素）：
                    # 用「原始黄色掩膜 + 外扩 1px」重算质心，保留完整光晕。
                    if (
                        width <= _RESCUE_COMPACT_MAX_SIZE[0]
                        and height <= _RESCUE_COMPACT_MAX_SIZE[1]
                    ):
                        bx1, by1, bx2, by2 = x0, y0, x0 + width, y0 + height
                    else:
                        bx1, by1, bx2, by2 = extracted_box
                    ex1, ey1 = max(0, bx1 - 1), max(0, by1 - 1)
                    ex2, ey2 = min(crop_w, bx2 + 1), min(crop_h, by2 + 1)
                    region = yellow[ey1:ey2, ex1:ex2] > 0
                    rys, rxs = np.nonzero(region)
                    if rxs.size:
                        best = (
                            best[0],
                            float(ex1 + np.mean(rxs)),
                            float(ey1 + np.mean(rys)),
                        )
                scored.append(best)
        if not scored:
            return None
        scored.sort(reverse=True)
        # 与 vendor 一致：最优与次优过于接近时判为歧义，宁可不输出也不误判。
        if len(scored) > 1 and scored[0][0] - scored[1][0] < _AMBIGUITY_MARGIN:
            return None
        return scored[0][1], scored[0][2]

    # ---- 世界换算 -------------------------------------------------------

    @staticmethod
    def _markers_to_world(
        markers,
        geometry: MinimapGeometry | None,
        offset: tuple[int, int] | None,
    ) -> list[tuple[float, float]]:
        if geometry is None or offset is None:
            return []
        return [geometry.world(float(x) + offset[0], float(y) + offset[1]) for x, y in markers or ()]
