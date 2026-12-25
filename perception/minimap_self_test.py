"""T2.2 / T2.3 小地图适配层自检：half-up 取整 / 内画布锁定 / 亚像素稳定 / 假黄点抑制 /
卷轴逆解与 3 帧共识 / 几何兜底 / 无底图降级 / 传送门与符文拆分 / 真实地图数据接入。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.minimap_self_test
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.minimap_self_test --live --source card --ocr --data-root data
"""

from __future__ import annotations

import argparse
import base64
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket
from perception.capture_source import CaptureCardSource, WGCCaptureSource
from perception.map_name import MapNameAdapter
from perception.minimap import MinimapAdapter
from perception.minimap_geometry import MinimapGeometry, half_up
from perception.pump import PerceptionPump
from perception.timing import PerceptionTimings

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MAP_ID = 100000000
_CANVAS_W, _CANVAS_H = 210, 94
_CANVAS_X = 6
_CANVAS_Y = 72
_CLIENT_W, _CLIENT_H = 1366, 768
_WORLD_W, _WORLD_H = 840.0, 376.0
_CENTER = (100.0, 50.0)
_DOT_ORIGIN = 4  # _draw_dot 以 (x+3, y+3) 为圆心


def _draw_dot(image: np.ndarray, x: int, y: int) -> None:
    """黑色描边 + 黄色核心，模拟实机带描边的角色黄点。

    实机黄点带抗锯齿，连通域密度低于 1.0；纯方块（密度 1.0）会被 vendor 的
    outlined 算法按密度上限直接淘汰，因此这里用圆点还原真实形状。
    """
    center = (x + 3, y + 3)
    black = (0, 0, 0, 255) if image.shape[2] == 4 else (0, 0, 0)
    yellow = (0, 220, 255, 255) if image.shape[2] == 4 else (0, 220, 255)
    cv2.circle(image, center, 4, black, -1)
    cv2.circle(image, center, 3, yellow, -1)


def _expected_centroid(x: int, y: int) -> tuple[float, float]:
    """按 vendor 黄点 HSV 门限计算合成黄点的理论质心（内画布坐标）。"""
    patch = np.zeros((16, 16, 3), np.uint8)
    _draw_dot(patch, _DOT_ORIGIN, _DOT_ORIGIN)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([22, 80, 185], np.uint8), np.array([32, 255, 255], np.uint8))
    ys, xs = np.nonzero(mask)
    return float(xs.mean()) - _DOT_ORIGIN + x, float(ys.mean()) - _DOT_ORIGIN + y


def _make_canvas(
    static_dots: tuple[tuple[int, int], ...] = (),
    width: int = _CANVAS_W,
    textured: bool = False,
) -> np.ndarray:
    """暗色小地图画布（BGRA，alpha 全不透明），可预置静态黄色地砖。

    ``textured=True`` 时按固定种子铺随机灰块，保证卷轴逆解的模板匹配在 X 方向唯一。
    """
    canvas = np.zeros((_CANVAS_H, width, 4), np.uint8)
    canvas[:, :, :3] = (45, 40, 38)
    canvas[:, :, 3] = 255
    if textured:
        rng = np.random.default_rng(20261213)
        for start in range(0, width, 20):
            value = int(rng.integers(60, 200))
            canvas[10:60, start:start + 18, :3] = (value, value, value)
    canvas[70:78, 10:max(11, width - 10), :3] = (150, 150, 150)
    for x, y in static_dots:
        _draw_dot(canvas, x, y)
    return canvas


def _payload(
    canvas_bgra: np.ndarray | None = None,
    world: tuple[float, float] = (_WORLD_W, _WORLD_H),
    center: tuple[float, float] = _CENTER,
    mag: float = 0.0,
    canvas_size: tuple[int, int] = (_CANVAS_W, _CANVAS_H),
) -> dict:
    mini = {
        "width": world[0],
        "height": world[1],
        "centerX": center[0],
        "centerY": center[1],
        "magnification": mag,
    }
    if canvas_bgra is not None:
        ok, buffer = cv2.imencode(".png", canvas_bgra)
        if not ok:
            raise AssertionError("canvas PNG 编码失败")
        mini["canvasWidth"] = int(canvas_bgra.shape[1])
        mini["canvasHeight"] = int(canvas_bgra.shape[0])
        mini["canvas"] = base64.b64encode(buffer.tobytes()).decode("ascii")
    else:
        mini["canvasWidth"] = int(canvas_size[0])
        mini["canvasHeight"] = int(canvas_size[1])
    return {"id": _MAP_ID, "miniMap": mini}


def _render(
    canvas_bgr: np.ndarray,
    canvas_y: int = _CANVAS_Y,
    dots: tuple[tuple[int, int], ...] = (),
    header_rows: int = 2,
    markers: tuple[tuple[int, int], ...] = (),
) -> np.ndarray:
    """合成一张游戏客户区画面：小地图面板 + 1~3 行标题栏 + 内画布 + 动态标记。"""
    frame = np.full((_CLIENT_H, _CLIENT_W, 3), (205, 190, 150), np.uint8)
    height, width = canvas_bgr.shape[:2]
    panel_width = _CANVAS_X + width + 8
    panel_height = canvas_y + height + 8
    cv2.rectangle(frame, (0, 0), (panel_width, panel_height), (236, 236, 236), -1)
    row_height = max(8, (canvas_y - 6) // max(1, header_rows))
    for row in range(header_rows):
        top = 3 + row * row_height
        cv2.rectangle(frame, (3, top), (panel_width - 3, top + row_height - 3), (205, 190, 160), -1)
        cv2.rectangle(frame, (10, top + 4), (90, top + row_height - 8), (60, 60, 70), -1)
    cv2.rectangle(
        frame,
        (_CANVAS_X - 1, canvas_y - 1),
        (_CANVAS_X + width, canvas_y + height),
        (255, 255, 255),
        1,
    )
    frame[canvas_y:canvas_y + height, _CANVAS_X:_CANVAS_X + width] = canvas_bgr
    for x, y in dots:
        _draw_dot(frame, _CANVAS_X + x, canvas_y + y)
    for x, y in markers:
        # 传送门蓝圈：B>180、G>130、R<100。
        cv2.circle(frame, (_CANVAS_X + x, canvas_y + y), 3, (255, 160, 60), -1)
    return frame


def _adapter(geometry: MinimapGeometry | None = None, **kwargs) -> MinimapAdapter:
    provider = (lambda map_id, scale: geometry) if geometry is not None else None
    # 显式注入 0：几何期望值与 physics_profile 的脚底修正解耦，
    # 配置里的 minimap_dot_y_offset_px 一改，这里的世界换算断言也不会跟着红。
    # 「修正本身是否生效」由 dot_offset_applied 单测单独覆盖。
    kwargs.setdefault("dot_y_offset_px", 0.0)
    adapter = MinimapAdapter(geometry_provider=provider, **kwargs)
    if geometry is not None:
        adapter.set_map(_MAP_ID)
    return adapter


def _observe(adapter: MinimapAdapter, frame: np.ndarray) -> tuple[ObservationPacket, MinimapAdapter]:
    packet = ObservationPacket(ts=time.perf_counter(), raw_wx=None, raw_wy=None)
    adapter.observe(packet, frame)
    if adapter.last_error:
        raise AssertionError(f"适配层异常: {adapter.last_error}")
    return packet, adapter


# ---- T2.2 ---------------------------------------------------------------


def half_up_scaling() -> str:
    if half_up(2.5) != 3 or half_up(3.5) != 4 or half_up(0.4999) != 0:
        raise AssertionError("half_up 语义错误")
    # 1.5x DPI、画布宽 n % 4 == 3：207 * 1.5 = 310.5，round() 会得 310。
    canvas = np.zeros((4, 207, 4), np.uint8)
    canvas[:, :, 3] = 255
    geometry = MinimapGeometry.from_map_payload(_payload(canvas, world=(828.0, 16.0)), 1.5)
    if geometry.size[0] != 311:
        raise AssertionError(f"half-up 期望 311，实际 {geometry.size[0]}（round()={round(207 * 1.5)}）")
    return f"half_up(2.5)=3, half_up(3.5)=4, 207@1.5x -> {geometry.size[0]} (round()={round(207 * 1.5)})"


def lock_inner_canvas() -> str:
    details = []
    for rows, canvas_y in ((1, 72), (2, 92), (3, 112)):
        geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()))
        frame = _render(geometry.canvas_bgr, canvas_y, dots=((100, 50),), header_rows=rows)
        adapter = _adapter(geometry)
        _observe(adapter, frame)
        box = adapter.inner_box
        if box is None:
            raise AssertionError(f"{rows} 行标题栏未锁定内画布")
        error = max(
            abs(box[0] - _CANVAS_X),
            abs(box[1] - canvas_y),
            abs(box[2] - _CANVAS_W),
            abs(box[3] - _CANVAS_H),
        )
        if error > 2:
            raise AssertionError(f"{rows} 行标题栏内画布偏差 {error}px: {box}")
        # 预览要按源码画「小地图框 + 黄点圈」，黄点位置必须随包带出去。
        view = adapter.last_view
        if view.dot is None:
            raise AssertionError(f"{rows} 行标题栏未给出黄点亚像素位置")
        if abs(view.dot[0] - 100) > 4 or abs(view.dot[1] - 50) > 4:
            raise AssertionError(f"{rows} 行标题栏黄点位置偏差过大: {view.dot}")
        details.append(f"rows={rows} box={box} dot={view.dot}")
    # 无几何（未加载 WZ）时退回 vendor 几何探测，同样必须锁定纯净内画布。
    adapter = _adapter(None)
    frame = _render(_make_canvas()[:, :, :3], dots=((100, 50),), header_rows=2)
    _observe(adapter, frame)
    if adapter.inner_box is None:
        raise AssertionError("无几何兜底未锁定内画布")
    details.append(f"no-geometry box={adapter.inner_box}")

    # 1.5x DPI：整帧放大 1.5 倍，几何按 1.5 缩放（half-up），内画布仍须锁定。
    dpi_geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()), 1.5)
    scaled = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
    dpi_adapter = _adapter(dpi_geometry, resolution_adaptive=True)
    _observe(dpi_adapter, scaled)
    box = dpi_adapter.inner_box
    if box is None:
        raise AssertionError("1.5x DPI 未锁定内画布")
    expected = (_CANVAS_X * 1.5, _CANVAS_Y * 1.5, _CANVAS_W * 1.5, _CANVAS_H * 1.5)
    error = max(abs(box[index] - expected[index]) for index in range(4))
    if error > 4:
        raise AssertionError(f"1.5x DPI 内画布偏差 {error:.1f}px: {box} vs {expected}")
    details.append(f"dpi1.5 box={box} geometry={dpi_geometry.size}")
    return "; ".join(details)


def centroid_stable() -> str:
    geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()))
    adapter = _adapter(geometry)
    frame = _render(geometry.canvas_bgr, dots=((100, 50),))
    samples = []
    for _ in range(5):
        _observe(adapter, frame)
        if adapter.subpixel is None:
            raise AssertionError("静止黄点未检出")
        samples.append(adapter.subpixel)
    spread = max(
        max(abs(sample[0] - samples[0][0]) for sample in samples),
        max(abs(sample[1] - samples[0][1]) for sample in samples),
    )
    if spread > 0.01:
        raise AssertionError(f"静止黄点亚像素抖动 {spread:.4f}px")
    moved_frame = _render(geometry.canvas_bgr, dots=((112, 50),))
    _observe(adapter, moved_frame)
    delta = adapter.subpixel[0] - samples[0][0]
    if abs(delta - 12.0) > 1.0:
        raise AssertionError(f"坐标被 EMA 滞后: Δx={delta:.2f}px，期望≈12")
    return f"static_spread={spread:.4f}px, step_delta={delta:.2f}px（坐标取原始读数）"


def false_yellow_suppressed() -> str:
    static_pos = (40, 30)
    dynamic_pos = (120, 55)
    geometry = MinimapGeometry.from_map_payload(
        _payload(_make_canvas(static_dots=(static_pos,)))
    )
    adapter = _adapter(geometry)

    static_only = _render(geometry.canvas_bgr)
    packet, _ = _observe(adapter, static_only)
    if adapter.subpixel is not None or packet.raw_wx is not None:
        raise AssertionError(f"静态黄色地砖被误判为角色黄点: {adapter.subpixel}")
    if adapter.static_rejects < 1:
        raise AssertionError("静态假黄点未被背景扣除拦截（vendor 未检出或门控未生效）")

    both = _render(geometry.canvas_bgr, dots=(dynamic_pos,))
    packet, _ = _observe(adapter, both)
    if adapter.subpixel is None:
        raise AssertionError("真实黄点被静态背景误杀")
    expected = _expected_centroid(*dynamic_pos)
    if abs(adapter.subpixel[0] - expected[0]) > 1.5 or abs(adapter.subpixel[1] - expected[1]) > 1.5:
        raise AssertionError(f"输出落在假黄点: {adapter.subpixel}，期望≈{expected}")
    if not adapter.background_suppression:
        raise AssertionError("未执行静态 canvas 背景扣除")
    return (
        f"static_only=rejected, static+dynamic=real_dot, "
        f"rejects={adapter.static_rejects}, rescues={adapter.rescues}"
    )


def washed_out_dot_rescued() -> str:
    """亮色地形上无黑描边、连通域 8x6 的淡黄点：outlined 拒绝后必须靠滑窗补救检出。"""
    cx, cy = 120, 48
    canvas = _make_canvas()
    # 预置亮色岩石背景（静态底图），让黄点周围没有可判定的暗描边。
    canvas[cy - 12:cy + 12, cx - 12:cx + 12, :3] = (160, 195, 210)
    geometry = MinimapGeometry.from_map_payload(_payload(canvas))
    frame = _render(geometry.canvas_bgr)
    # 画 8x6 无黑描边淡黄点（B 偏高、S<235，模拟亮背景抗锯齿，略大于标准 4..7）。
    shape = np.array(
        [
            [0, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 1, 0],
        ],
        np.uint8,
    )
    ys, xs = np.nonzero(shape)
    top = _CANVAS_Y + cy - 3
    left = _CANVAS_X + cx - 4
    frame[top + ys, left + xs] = (60, 250, 250)
    adapter = _adapter(geometry)
    packet, _ = _observe(adapter, frame)
    if adapter.subpixel is None or packet.raw_wx is None:
        raise AssertionError("亮背景 8x6 淡黄点漏检（补救滑窗未生效）")
    exp_x = left - _CANVAS_X + float(xs.mean())
    exp_y = top - _CANVAS_Y + float(ys.mean())
    if abs(adapter.subpixel[0] - exp_x) > 2.0 or abs(adapter.subpixel[1] - exp_y) > 2.0:
        raise AssertionError(f"补救黄点位置偏差: {adapter.subpixel} vs {(exp_x, exp_y)}")
    if adapter.rescues < 1:
        raise AssertionError("应由补救扫描检出（vendor outlined 无黑描边应拒绝）")
    return f"8x6 无描边淡黄点检出 ({adapter.subpixel[0]:.1f},{adapter.subpixel[1]:.1f})，rescues={adapter.rescues}"


# ---- T2.3 ---------------------------------------------------------------


def world_conversion() -> str:
    geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()))
    adapter = _adapter(geometry)
    packet, _ = _observe(adapter, _render(geometry.canvas_bgr, dots=((100, 50),)))
    view = packet.minimap_view
    if view is None or view.match_reason != "no_scroll" or not (view.matched_x and view.matched_y):
        raise AssertionError(f"静态地图应判定为 no_scroll: {view}")
    if view.scroll_offset_x != 0.0 or view.scroll_offset_y != 0.0:
        raise AssertionError("静态地图 offset 应为 0")
    subpixel = adapter.subpixel
    manual = (
        (subpixel[0] + 0.5) * _WORLD_W / _CANVAS_W - _CENTER[0],
        subpixel[1] * _WORLD_H / _CANVAS_H - _CENTER[1],
    )
    if abs(packet.raw_wx - manual[0]) > 1e-6 or abs(packet.raw_wy - manual[1]) > 1e-6:
        raise AssertionError(f"世界换算未按 (x+0.5)×step − center 执行: {(packet.raw_wx, packet.raw_wy)}")
    return f"no_scroll world=({packet.raw_wx:.3f}, {packet.raw_wy:.3f}), reason={view.match_reason}"


def dot_offset_applied() -> str:
    """脚底修正：小地图黄点画在身体中心，raw_wy 必须整体加上配置的偏移量。"""
    geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()))
    frame = _render(geometry.canvas_bgr, dots=((100, 50),))
    base, _ = _observe(_adapter(geometry), frame)
    shifted, _ = _observe(_adapter(geometry, dot_y_offset_px=44.0), frame)
    if base.raw_wy is None or shifted.raw_wy is None or base.raw_wx is None:
        raise AssertionError("应产出世界坐标")
    if abs(shifted.raw_wy - base.raw_wy - 44.0) > 1e-6:
        raise AssertionError(f"脚底修正未生效: {base.raw_wy} -> {shifted.raw_wy}")
    if abs(shifted.raw_wx - base.raw_wx) > 1e-6:
        raise AssertionError("脚底修正只作用于 Y，不得影响 X")
    return f"raw_wy {base.raw_wy:.1f} -> {shifted.raw_wy:.1f}（+44），X 不变"


def scroll_consensus() -> str:
    wide = _make_canvas(width=_CANVAS_W * 2, textured=True)
    geometry = MinimapGeometry.from_map_payload(_payload(wide, world=(_WORLD_W * 2, _WORLD_H)))
    adapter = _adapter(geometry)

    def frame_at(offset_x: int) -> np.ndarray:
        viewport = geometry.canvas_bgr[:, offset_x:offset_x + _CANVAS_W]
        return _render(viewport, dots=((60, 40),))

    packet, _ = _observe(adapter, frame_at(0))
    view = packet.minimap_view
    if view is None or view.match_reason != "matched" or not view.matched_x:
        raise AssertionError(f"首次匹配应直接接受: {view}")
    if view.scroll_offset_x != 0.0:
        raise AssertionError(f"offset==0 是合法匹配结果，应记为 matched: {view}")
    if view.match_score <= 0.0:
        raise AssertionError("未记录 match_score")

    # 单帧跳变：必须继续沿用旧 offset。
    packet, _ = _observe(adapter, frame_at(120))
    view = packet.minimap_view
    if view is None or view.match_reason != "consensus_pending" or view.scroll_offset_x != 0.0:
        raise AssertionError(f"单帧跳变未被 3 帧共识拦住: {view}")
    _observe(adapter, frame_at(120))
    packet, _ = _observe(adapter, frame_at(120))
    view = packet.minimap_view
    if view is None or view.match_reason != "matched" or view.scroll_offset_x != 120.0:
        raise AssertionError(f"连续 3 帧一致后应接受新 offset: {view}")
    if packet.raw_wx is None:
        raise AssertionError("卷轴逆解后应产出世界坐标")
    expected = geometry.world(adapter.subpixel[0] + 120, adapter.subpixel[1])
    if abs(packet.raw_wx - expected[0]) > 1e-6 or abs(packet.raw_wy - expected[1]) > 1e-6:
        raise AssertionError(f"卷轴世界换算不一致: {(packet.raw_wx, packet.raw_wy)} vs {expected}")
    return (
        f"first=mached(0), jump1=consensus_pending(0), jump3=matched(120), "
        f"score={view.match_score:.3f}"
    )


def fallback_geometry() -> str:
    wide = _make_canvas(width=_CANVAS_W * 2, textured=True)
    geometry = MinimapGeometry.from_map_payload(_payload(wide, world=(_WORLD_W * 2, _WORLD_H)))
    adapter = _adapter(geometry, manual_inner_box=(_CANVAS_X, _CANVAS_Y, _CANVAS_W, _CANVAS_H))
    noise = np.random.default_rng(7).integers(40, 200, size=(_CANVAS_H, _CANVAS_W, 3), dtype=np.uint8)
    full = _CANVAS_W * 2 - _CANVAS_W

    cases = ((40, 0.0), (170, float(full)), (105, None))
    details = []
    for dot_x, expected in cases:
        _observe(adapter, _render(noise, dots=((dot_x, 50),)))
        view = adapter.last_view
        if view.match_reason != "fallback_geometry" or view.matched_x:
            raise AssertionError(f"匹配失败应走几何兜底: {view}")
        if expected is None:
            centroid = adapter.subpixel[0]
            ratio = centroid / _CANVAS_W
            expected = half_up(full * (ratio - 0.45) / 0.10)
        if abs(view.scroll_offset_x - expected) > 1.0:
            raise AssertionError(f"几何兜底 offset 不符: {view.scroll_offset_x} vs {expected}")
        details.append(f"dot_x={dot_x}->offset={view.scroll_offset_x:.0f}")
    return ", ".join(details) + f"（full={full}）"


def degrade_without_canvas() -> str:
    geometry = MinimapGeometry.from_map_payload(_payload(None))
    if geometry.canvas_ready or geometry.canvas_reason != "no_canvas_image":
        raise AssertionError(f"无底图应标记 canvas_ready=False: {geometry.canvas_reason}")
    adapter = _adapter(geometry)
    frame = _render(_make_canvas()[:, :, :3], dots=((100, 50),))
    packet, _ = _observe(adapter, frame)
    if adapter.background_suppression:
        raise AssertionError("无底图时不应执行背景扣除")
    view = packet.minimap_view
    if view is None or view.match_reason != "no_scroll" or packet.raw_wx is None:
        raise AssertionError(f"静态地图无底图也应产出世界坐标: {view} raw={packet.raw_wx}")

    wide = MinimapGeometry.from_map_payload(
        _payload(None, world=(_WORLD_W * 2, _WORLD_H), canvas_size=(_CANVAS_W * 2, _CANVAS_H))
    )
    wide_adapter = _adapter(wide, manual_inner_box=(_CANVAS_X, _CANVAS_Y, _CANVAS_W, _CANVAS_H))
    packet, _ = _observe(wide_adapter, frame)
    view = packet.minimap_view
    if view is None or not view.match_reason.startswith("canvas_unavailable"):
        raise AssertionError(f"卷轴地图无底图应降级并记录原因: {view}")
    if packet.raw_wx is not None or wide_adapter.background_suppression:
        raise AssertionError("降级后不得输出世界坐标或执行背景扣除")
    return f"static_ok, scroll_degraded reason={view.match_reason}"


def portals_split() -> str:
    geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()))
    adapter = _adapter(geometry)
    packet, _ = _observe(
        adapter, _render(geometry.canvas_bgr, dots=((100, 50),), markers=((150, 30),))
    )
    if not packet.portals:
        raise AssertionError("传送门蓝圈应写入 packet.portals")
    if packet.rune_pos is not None:
        raise AssertionError("传送门蓝圈不得写入 rune_pos")
    return f"portals={len(packet.portals)}, rune_pos={packet.rune_pos}"


def scale_crosscheck() -> str:
    # mag=4 → 2**mag=16，但解码尺寸给出 840/210=4：两条路径不一致，以解码尺寸为准。
    geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas(), mag=4.0))
    if not geometry.scale_mismatch or geometry.scale_source != "decoded":
        raise AssertionError("2**mag 与解码尺寸不一致时应标记 mismatch 并以解码尺寸为准")
    if abs(geometry.step_x - 4.0) > 1e-9:
        raise AssertionError(f"step 应取解码尺寸路径: {geometry.step_x}")
    matched = MinimapGeometry.from_map_payload(_payload(_make_canvas(), world=(3360.0, 1504.0), mag=4.0))
    if matched.scale_mismatch or abs(matched.step_x - 16.0) > 1e-9:
        raise AssertionError("两条路径一致时不应标记 mismatch")
    return f"mismatch=decoded({geometry.step_x:.2f} vs 16), consistent={matched.step_x:.2f}"


def data_dir_geometry() -> str:
    root = _PROJECT_ROOT / "data"
    # 尺寸断言改成「与 minimap_meta 一致」，换客户端导出数据后不用改测试。
    import json as _json

    meta = _json.loads((root / "client" / "minimap_meta.json").read_text(encoding="utf-8"))
    entries = meta.get("maps") or {}

    def _expected(map_id: int) -> tuple[int, int]:
        entry = entries.get(str(map_id)) or {}
        return int(entry["canvas_w"]), int(entry["canvas_h"])

    compatible = MinimapGeometry.from_data_dir(100000004, root, 1.0)
    if compatible is None or not compatible.canvas_ready:
        raise AssertionError("兼容地图应具备 canvas 底图")
    if compatible.size != _expected(100000004) or compatible.meta_source != "minimap_meta":
        raise AssertionError(f"兼容地图几何不符: size={compatible.size} source={compatible.meta_source}")
    width, height = _expected(100000004)
    scaled = MinimapGeometry.from_data_dir(100000004, root, 1.5)
    if scaled is None or scaled.size != (half_up(width * 1.5), half_up(height * 1.5)):
        raise AssertionError(f"1.5x 缩放应走 half-up: {None if scaled is None else scaled.size}")

    # 100000000 实测：只要底图尺寸与元数据 canvas 一致就必须放行（否则卷轴图
    # canvas_ready=False → 坐标恒为 None）。compatible 标记只作为提示：
    # 旧导出标 False、新客户端导出标 True，两种都不能拒绝底图。
    scroll = MinimapGeometry.from_data_dir(100000000, root, 1.0)
    if scroll is None or not scroll.canvas_ready:
        raise AssertionError(
            f"底图尺寸与元数据一致时必须放行（reason={None if scroll is None else scroll.canvas_reason}）"
        )
    if scroll.canvas_reason not in ("", "canvas_meta_incompatible_advisory"):
        raise AssertionError(f"compatible 标记不应拒绝底图: {scroll.canvas_reason}")
    if scroll.size != _expected(100000000):
        raise AssertionError(f"尺寸不符: {scroll.size}")
    if not scroll.scale_mismatch:
        raise AssertionError("100000000 的 2**mag 与解码尺寸应判定为不一致")

    adapter = MinimapAdapter(geometry_provider=lambda mid, scale: compatible)
    adapter.set_map(100000004)
    if adapter.measurement_step_px is None or abs(adapter.measurement_step_px - compatible.step_x) > 1e-9:
        raise AssertionError("MinimapAdapter 未暴露地图比例尺，StateEstimator 无法自动覆盖刻度")

    if MinimapGeometry.from_data_dir(999999999, root, 1.0) is not None:
        raise AssertionError("无元数据地图应返回 None")
    return (
        f"compatible=100000004 size={compatible.size} ready=True step={compatible.step_x:.3f}; "
        f"scroll=100000000 ready={scroll.canvas_ready} reason={scroll.canvas_reason or '-'}; "
        f"1.5x={scaled.size}"
    )


def live_minimap(args: argparse.Namespace) -> str:
    if args.source == "card":
        source = CaptureCardSource.from_profile()
    else:
        source = WGCCaptureSource(window_title=args.title, max_fps=args.max_fps)
    timings = PerceptionTimings()
    map_name = MapNameAdapter() if args.ocr else None
    provider = None
    if args.data_root:
        root = Path(args.data_root)

        def provider(map_id: int, scale: float):
            return MinimapGeometry.from_data_dir(map_id, root, scale)

    adapter = MinimapAdapter(timings=timings, geometry_provider=provider, map_name=map_name)
    pump = PerceptionPump(source, timings)
    box_history: list[tuple[int, int, int, int]] = []
    samples: list[tuple[float, float]] = []
    reasons: set[str] = set()
    raw_seen = False
    first = threading.Event()

    def consume(packet: ObservationPacket, frame: np.ndarray) -> None:
        first.set()
        if map_name is not None:
            map_name.request(frame)
        if adapter.inner_box is not None:
            box_history.append(adapter.inner_box)
        if adapter.subpixel is not None:
            samples.append(adapter.subpixel)
        view = adapter.last_view
        if view.match_reason:
            reasons.add(view.match_reason)
        if packet.raw_wx is not None:
            nonlocal raw_seen
            raw_seen = True

    if map_name is not None:
        map_name.start()
    pump.add_consumer(adapter.observe)
    pump.add_consumer(consume)
    pump.start()
    try:
        if not first.wait(args.startup_timeout):
            raise AssertionError(f"{args.startup_timeout:g}s 内无帧")
        time.sleep(args.seconds)
    finally:
        pump.stop()
        pump.join(3.0)
        if map_name is not None:
            map_name.close()
    if adapter.last_error:
        raise AssertionError(f"适配层异常: {adapter.last_error}")
    if not box_history:
        raise AssertionError("实机未锁定内画布")
    # OCR 命中后几何才就位，内画布框会被裁到 Canvas 尺寸；只要求稳定期内不再跳变。
    tail = box_history[-60:] if len(box_history) >= 60 else box_history
    if len(set(tail)) > 1:
        raise AssertionError(f"稳定期内画布框跳变: {sorted(set(tail))}")
    if not samples:
        raise AssertionError("实机未检出黄点")
    xs = [item[0] for item in samples]
    ys = [item[1] for item in samples]
    return (
        f"map_id={adapter.map_id} boxes={sorted(set(box_history))}, frames={len(samples)}, "
        f"subpixel_x=[{min(xs):.2f},{max(xs):.2f}], subpixel_y=[{min(ys):.2f},{max(ys):.2f}], "
        f"minimap_ms={timings.minimap_ms:.2f}, reasons={sorted(reasons)}, raw_world={raw_seen}, "
        f"suppression={adapter.background_suppression}"
    )


def truncated_inner_box_heals() -> str:
    """切图加载期缓存了偏窄内框导致右侧黄点被裁掉时，连续丢点后应自动重框选恢复。"""
    geometry = MinimapGeometry.from_map_payload(_payload(_make_canvas()))
    dot = (180, 50)
    frame = _render(geometry.canvas_bgr, _CANVAS_Y, dots=(dot,))
    adapter = _adapter(geometry)
    _observe(adapter, frame)
    if adapter.inner_box is None or adapter.inner_box[2] < _CANVAS_W - 4:
        raise AssertionError(f"初始内框异常: {adapter.inner_box}")
    if adapter.subpixel is None:
        raise AssertionError("完整内框下应检出黄点")
    # 模拟 vendor 缓存了偏窄内框（x 仍对齐，右侧 70px 被裁掉）。
    adapter._tracker.cached_inner_box = (_CANVAS_X, _CANVAS_Y, 140, _CANVAS_H)
    for _ in range(3):
        _observe(adapter, frame)
        if adapter.subpixel is not None:
            raise AssertionError("偏窄内框不应检出框外黄点")
    packet, _ = _observe(adapter, frame)
    if adapter.inner_box is None or adapter.inner_box[2] < _CANVAS_W - 4:
        raise AssertionError(f"连续丢点后未重新框选完整内框: {adapter.inner_box}")
    if packet.minimap_view.dot is None:
        raise AssertionError("重框选后应恢复检测右侧黄点")
    return f"窄框 140 -> 连续丢点自愈 -> 完整内框 {adapter.inner_box[2]}、黄点恢复"


_OFFLINE_TESTS = (
    ("half_up", half_up_scaling),
    ("inner_canvas", lock_inner_canvas),
    ("truncated_box", truncated_inner_box_heals),
    ("centroid", centroid_stable),
    ("false_yellow", false_yellow_suppressed),
    ("washed_dot", washed_out_dot_rescued),
    ("world", world_conversion),
    ("dot_offset", dot_offset_applied),
    ("scroll_consensus", scroll_consensus),
    ("fallback_geometry", fallback_geometry),
    ("degrade", degrade_without_canvas),
    ("portals_split", portals_split),
    ("scale_crosscheck", scale_crosscheck),
    ("data_dir", data_dir_geometry),
)
_LIVE_TEST = ("live_minimap", live_minimap)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T2.2 / T2.3 小地图适配层自检")
    parser.add_argument("--live", action="store_true", help="追加实机采集验收")
    parser.add_argument("--source", choices=("wgc", "card"), default="card")
    parser.add_argument("--title", default="冒险岛怀旧服")
    parser.add_argument("--max-fps", type=float, default=60.0)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--startup-timeout", type=float, default=10.0)
    parser.add_argument("--ocr", action="store_true", help="实机启用地图名 OCR → map_id")
    parser.add_argument("--data-root", default=None, help="实机按 map_id 加载 data/ 地图几何")
    parser.add_argument(
        "--only",
        choices=[name for name, _ in _OFFLINE_TESTS] + [_LIVE_TEST[0]],
        default=None,
    )
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
        if args.only and name != args.only:
            continue
        try:
            print(f"[PASS] {name}: {test()}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")

    live_name, live_test = _LIVE_TEST
    if args.live or args.only == live_name:
        try:
            print(f"[PASS] {live_name}: {live_test(args)}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {live_name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
