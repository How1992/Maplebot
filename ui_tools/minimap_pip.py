"""拓扑画布左上角实时小地图浮窗（PiP）与电子围栏（Geofence）预置接口。

本模块只放**纯数据与坐标换算**，不依赖 Qt、渲染主链或引擎，方便离线单测/复用：
- ``GeofenceZone``：电子围栏区域占位（归一化顶点，只读数据结构；本期不参与任何业务决策）；
- 小地图图像像素 ↔ 归一化 [0..1] ↔ 游戏世界坐标 的换算（复用 ``MinimapGeometry`` 口径，
  缺信息时显式返回 ``None``）；
- 实时帧裁剪 / 通道转换辅助（严格只读，不修改传入的帧数组）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# 与 perception.minimap_geometry 的 X 轴格心偏移保持一致（原生 canvas 像素）。
NATIVE_CELL_CENTER = 0.5
# 裁剪后小于该边长视为无效（防止零宽高 / 退化为噪声）。
_MIN_CROP_SIDE = 4


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


@dataclass(frozen=True)
class GeofenceZone:
    """电子围栏区域（占位模型，归一化坐标；本期不参与挂机决策）。

    - ``kind``：``allow``（允许区）/ ``forbid``（禁入区），仅影响叠加绘制配色；
    - ``shape``：``rect``（``points_norm`` 可为 2 个对角点或 4 个顶点）/ ``polygon``（≥3 顶点）；
    - ``points_norm``：小地图归一化坐标列表 ``[(nx, ny), ...]``，范围 0..1（左上为原点）。
    """

    zone_id: str
    name: str = ""
    kind: str = "forbid"
    shape: str = "rect"
    points_norm: tuple[tuple[float, float], ...] = ()
    enabled: bool = True

    def __post_init__(self) -> None:
        kind = str(self.kind or "forbid").strip().lower()
        if kind not in ("allow", "forbid"):
            kind = "forbid"
        points: list[tuple[float, float]] = []
        for item in self.points_norm or ():
            try:
                x = _to_float(item[0])
                y = _to_float(item[1])
            except (TypeError, IndexError):
                continue
            if x is not None and y is not None:
                points.append((x, y))
        shape = str(self.shape or "").strip().lower()
        if shape not in ("rect", "polygon"):
            shape = "rect" if len(points) <= 4 else "polygon"
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "points_norm", tuple(points))
        object.__setattr__(self, "enabled", bool(self.enabled))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GeofenceZone | None":
        """由字典构造（未来配置文件/界面保存用）；关键字段缺失返回 None。"""
        if not isinstance(data, Mapping):
            return None
        zone_id = str(data.get("zone_id") or data.get("id") or "").strip()
        if not zone_id:
            return None
        raw_points = data.get("points_norm") or data.get("points") or ()
        points: list[tuple[float, float]] = []
        if isinstance(raw_points, Iterable):
            for item in raw_points:
                if not isinstance(item, (list, tuple, np.ndarray)) or len(item) < 2:
                    continue
                x = _to_float(item[0])
                y = _to_float(item[1])
                if x is not None and y is not None:
                    points.append((x, y))
        return cls(
            zone_id=zone_id,
            name=str(data.get("name") or ""),
            kind=str(data.get("kind") or "forbid"),
            shape=str(data.get("shape") or "rect"),
            points_norm=tuple(points),
            enabled=bool(data.get("enabled", True)),
        )

    def polygon_norm(self) -> tuple[tuple[float, float], ...]:
        """展开成可直接绘制的归一化多边形顶点（rect 统一按左上→右上→右下→左下）。"""
        pts = self.points_norm
        if self.shape == "rect":
            if len(pts) == 2:
                x0, x1 = sorted((pts[0][0], pts[1][0]))
                y0, y1 = sorted((pts[0][1], pts[1][1]))
                return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            if len(pts) >= 4:
                return tuple(pts[:4])
            return ()
        return tuple(pts) if len(pts) >= 3 else ()


def coerce_geofences(zones: Iterable[Any]) -> tuple[GeofenceZone, ...]:
    """把外部传入的围栏列表规整成只读元组（接受 GeofenceZone / dict，非法项跳过）。"""
    result: list[GeofenceZone] = []
    for zone in zones or ():
        if isinstance(zone, GeofenceZone):
            result.append(zone)
        elif isinstance(zone, Mapping):
            parsed = GeofenceZone.from_dict(zone)
            if parsed is not None:
                result.append(parsed)
    return tuple(result)


# ---- 归一化 <-> 浮窗像素 --------------------------------------------------


def _rect_parts(image_rect: Sequence[float] | None) -> tuple[float, float, float, float] | None:
    if image_rect is None:
        return None
    try:
        left, top, width, height = (
            float(image_rect[0]),
            float(image_rect[1]),
            float(image_rect[2]),
            float(image_rect[3]),
        )
    except (TypeError, ValueError, IndexError):
        return None
    if not all(v == v for v in (left, top, width, height)):
        return None
    if width <= 0.0 or height <= 0.0:
        return None
    return left, top, width, height


def pip_pos_to_norm(
    px: float, py: float, image_rect: Sequence[float] | None
) -> tuple[float, float] | None:
    """小地图浮窗（图像区）屏幕像素 → 归一化坐标（夹到 [0..1]）；无效矩形/坐标返回 None。"""
    parts = _rect_parts(image_rect)
    x = _to_float(px)
    y = _to_float(py)
    if parts is None or x is None or y is None:
        return None
    left, top, width, height = parts
    nx = min(1.0, max(0.0, (x - left) / width))
    ny = min(1.0, max(0.0, (y - top) / height))
    return nx, ny


def norm_to_pip_pos(
    nx: float, ny: float, image_rect: Sequence[float] | None
) -> tuple[float, float] | None:
    """归一化坐标 → 小地图浮窗（图像区）屏幕像素（允许超出图像区的越界值，便于判越界）。"""
    parts = _rect_parts(image_rect)
    x = _to_float(nx)
    y = _to_float(ny)
    if parts is None or x is None or y is None:
        return None
    left, top, width, height = parts
    return left + x * width, top + y * height


# ---- 归一化 <-> 游戏世界坐标（复用 MinimapGeometry 口径） --------------------


def _viewport_parts(viewport_px: Sequence[float] | None) -> tuple[float, float] | None:
    if viewport_px is None:
        return None
    try:
        width = float(viewport_px[0])
        height = float(viewport_px[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (width > 0.0 and height > 0.0):
        return None
    if width != width or height != height:
        return None
    return width, height


def _scroll_parts(scroll_offset: Sequence[float] | None) -> tuple[float, float]:
    if scroll_offset is None:
        return 0.0, 0.0
    try:
        sx = float(scroll_offset[0])
        sy = float(scroll_offset[1])
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0
    if sx != sx or sy != sy:
        return 0.0, 0.0
    return sx, sy


def norm_to_world(
    nx: float,
    ny: float,
    geometry: Any,
    *,
    viewport_px: Sequence[float] | None,
    scroll_offset: Sequence[float] | None = (0.0, 0.0),
) -> tuple[float, float] | None:
    """小地图可见视口内的归一化坐标 → 游戏世界坐标。

    口径与 ``MinimapAdapter`` 一致：``canvas_x = scroll_offset_x + nx * 视口宽``，
    再调 ``geometry.world(canvas_x, canvas_y)``。缺几何/视口/有限值时返回 None。
    """
    x = _to_float(nx)
    y = _to_float(ny)
    viewport = _viewport_parts(viewport_px)
    world_fn = getattr(geometry, "world", None)
    if x is None or y is None or viewport is None or not callable(world_fn):
        return None
    sx, sy = _scroll_parts(scroll_offset)
    canvas_x = sx + x * viewport[0]
    canvas_y = sy + y * viewport[1]
    try:
        wx, wy = world_fn(canvas_x, canvas_y)
    except Exception:
        return None
    wx_f = _to_float(wx)
    wy_f = _to_float(wy)
    if wx_f is None or wy_f is None:
        return None
    return wx_f, wy_f


def world_to_norm(
    wx: float,
    wy: float,
    geometry: Any,
    *,
    viewport_px: Sequence[float] | None,
    scroll_offset: Sequence[float] | None = (0.0, 0.0),
) -> tuple[float, float] | None:
    """游戏世界坐标 → 小地图可见视口归一化坐标（纯几何逆变换，不扣黄点脚底偏移）。

    结果可能超出 [0..1]（目标在视口外），由调用方决定是否裁剪；缺几何参数返回 None。
    """
    x = _to_float(wx)
    y = _to_float(wy)
    viewport = _viewport_parts(viewport_px)
    if x is None or y is None or viewport is None:
        return None
    step_x = _to_float(getattr(geometry, "step_x", None))
    step_y = _to_float(getattr(geometry, "step_y", None))
    center_x = _to_float(getattr(geometry, "center_x", None))
    center_y = _to_float(getattr(geometry, "center_y", None))
    display_scale = _to_float(getattr(geometry, "display_scale", 1.0))
    if (
        step_x is None
        or step_y is None
        or center_x is None
        or center_y is None
        or display_scale is None
        or abs(step_x) < 1e-9
        or abs(step_y) < 1e-9
    ):
        return None
    canvas_x = (x + center_x) / step_x - NATIVE_CELL_CENTER * display_scale
    canvas_y = (y + center_y) / step_y
    sx, sy = _scroll_parts(scroll_offset)
    nx = (canvas_x - sx) / viewport[0]
    ny = (canvas_y - sy) / viewport[1]
    if nx != nx or ny != ny:
        return None
    return nx, ny


# ---- 实时帧裁剪 / 通道转换（只读） ------------------------------------------


def crop_frame_for_minimap(frame: Any, inner_box: Sequence[float] | None) -> np.ndarray | None:
    """按 ``minimap_view.inner_box=(x, y, w, h)`` 从实时帧只读裁剪小地图区域。

    越界自动夹回帧范围；非法/过小/非数组一律返回 None（不抛异常、不改原帧）。
    """
    if frame is None or not isinstance(frame, np.ndarray):
        return None
    if frame.ndim not in (2, 3) or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        return None
    if inner_box is None:
        return None
    try:
        x = float(inner_box[0])
        y = float(inner_box[1])
        width = float(inner_box[2])
        height = float(inner_box[3])
    except (TypeError, ValueError, IndexError):
        return None
    if not all(v == v for v in (x, y, width, height)):
        return None
    if width <= 0.0 or height <= 0.0:
        return None
    frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(frame_w, int(round(x + width)))
    y2 = min(frame_h, int(round(y + height)))
    if x2 - x1 < _MIN_CROP_SIDE or y2 - y1 < _MIN_CROP_SIDE:
        return None
    return frame[y1:y2, x1:x2]


def to_rgb_array(crop: Any) -> np.ndarray | None:
    """把裁剪出的灰度/BGR/BGRA 数组转成连续 uint8 RGB 副本（不改原数组）。"""
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        return None
    arr = crop
    if arr.ndim == 2:
        rgb = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, 2::-1]
    elif arr.ndim == 3 and arr.shape[2] == 3:
        rgb = arr[:, :, ::-1]
    else:
        return None
    try:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    except (TypeError, ValueError):
        return None


# ---- 地图中文名查表（只读取本地地图表，缺失回退编号） -------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_MAP_TABLE_PATHS = (
    _PROJECT_ROOT / "data" / "client" / "local_maps.json",
    _PROJECT_ROOT / "config" / "local_maps.json",
)


@lru_cache(maxsize=1)
def map_name_table() -> dict[int, str]:
    """读取本地地图表的 map_id -> 中文名 映射（只读；文件缺失/损坏返回空表）。"""
    for path in _LOCAL_MAP_TABLE_PATHS:
        try:
            if not path.is_file():
                continue
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(entries, list):
            continue
        table: dict[int, str] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            map_id = entry.get("map_id")
            if map_id is None:
                continue
            try:
                key = int(map_id)
            except (TypeError, ValueError):
                continue
            name = str(
                entry.get("name_cn") or entry.get("map_name") or entry.get("name_en") or ""
            ).strip()
            if name:
                table[key] = name
        if table:
            return table
    return {}


def map_display_name(map_id: Any, fallback: str = "") -> str:
    """返回地图中文名（如 死亡之林Ⅳ）；未知地图回退 fallback 或空串。"""
    if map_id is None:
        return str(fallback or "").strip()
    try:
        key = int(map_id)
    except (TypeError, ValueError):
        return str(fallback or "").strip()
    name = map_name_table().get(key, "")
    if name:
        return name
    return str(fallback or "").strip()
