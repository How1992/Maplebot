"""小地图几何：地图元数据 + 静态 canvas 底图 + 世界换算参数。

T2.2 / T2.3 消费本结构；数据来源为工程内已解码的地图数据：
- ``data/maps/<map_id>.json``：当前客户端 WZJS 解码结果（``minimap`` 段 + 拓扑）；
- ``data/client/minimap_meta.json``：classic-705 权威小地图参数（``note`` 注明其优先级）
  与「与当前客户端尺寸兼容」标记；
- ``data/client/minimap_images/<map_id>.png``：静态 canvas 底图。

降级规则（用户裁定）：缺少兼容 canvas 底图的地图**不得报错阻塞主流程**，
``canvas_ready=False`` + ``canvas_reason`` 交由上层自动跳过假黄点抑制与卷轴逆解。

取整铁律（参考实现可借鉴点对照表 五-6①）：
小地图尺寸缩放一律用 half-up ``int(math.floor(x + 0.5))``，禁用 Python ``round()``——
银行家舍入在 1.5x DPI 缩放、画布尺寸 ``n % 4 == 3`` 时会产生 1px 模板偏移与系统性横向偏差。
"""

from __future__ import annotations

import base64
import json
import math

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 画布合成底色：透明区域在实机上落在小地图面板的暗色底上，取中性暗底做灰度变体。
_BACKGROUND = 80
_BACKGROUND_DARK = 20
# 五-6④：X 方向加 +0.5 原生格心居中（原生 canvas 像素）。
_NATIVE_CELL_CENTER = 0.5
# 两条换算路径（Canvas 解码尺寸 vs 2**mag）相对偏差超过该值即记为不一致。
_SCALE_MISMATCH_TOLERANCE = 0.01


def half_up(value: float) -> int:
    """Half-up 取整（五-6①）：全工程尺寸缩放唯一允许的取整方式。"""
    return int(math.floor(value + 0.5))


def _number(meta: dict, *names: str, default: float = 0.0) -> float:
    """兼容两种命名：data 文件的 snake_case 与 WZ 读取器的 camelCase。"""
    for name in names:
        if name in meta and meta[name] is not None:
            try:
                return float(meta[name])
            except (TypeError, ValueError):
                continue
    return default


@dataclass(frozen=True)
class MinimapGeometry:
    """当前地图的小地图几何：世界换算参数 + 可选静态 canvas 底图。

    - ``step_x / step_y``：每个**显示比例后**画布像素对应的世界单位。
    - ``canvas_bgr``：显示比例后的静态画布（BGR，已合成到中性底色）。WZ miniMap.canvas
      不含人物黄点、传送门与玩家标记，因此既是「假黄点抑制」的静态背景（五-6③），
      也是卷轴逆解的匹配底图（一-1②）。缺失或不兼容时为 ``None``。
    - ``canvas_ready`` / ``canvas_reason``：底图可用性与降级原因。
    - ``scale_source`` / ``scale_mismatch``：Canvas 解码尺寸优先（一-1④），
      ``2 ** mag`` 仅作交叉校验（五-6④）。
    """

    map_id: int
    display_scale: float
    world_width: float
    world_height: float
    center_x: float
    center_y: float
    mag: float
    canvas_width: int
    canvas_height: int
    step_x: float
    step_y: float
    scale_source: str
    scale_mismatch: bool
    meta_source: str
    canvas_bgr: np.ndarray | None = None
    canvas_grays: tuple[np.ndarray, ...] = ()
    opaque_mask: np.ndarray | None = None
    canvas_ready: bool = False
    canvas_reason: str = ""

    @property
    def size(self) -> tuple[int, int]:
        """显示比例后的画布尺寸 (width, height)。"""
        return (
            half_up(self.canvas_width * self.display_scale),
            half_up(self.canvas_height * self.display_scale),
        )

    def world(self, canvas_x: float, canvas_y: float) -> tuple[float, float]:
        """Canvas 像素（显示比例后）→ 世界坐标：×step − centerX/Y。

        五-6④：X 方向先加 +0.5 原生格心再换算；换算路径以 Canvas 解码尺寸为准。
        """
        return (
            (canvas_x + _NATIVE_CELL_CENTER * self.display_scale) * self.step_x - self.center_x,
            canvas_y * self.step_y - self.center_y,
        )

    # ---- 构造 -----------------------------------------------------------

    @classmethod
    def build(
        cls,
        map_id: int,
        meta: dict,
        display_scale: float = 1.0,
        canvas_image: np.ndarray | None = None,
        meta_source: str = "payload",
        canvas_compatible: bool = True,
        canvas_reason: str = "",
    ) -> "MinimapGeometry":
        """由归一化前的小地图元数据 + 可选 canvas 图像构造几何。"""
        scale = float(display_scale)
        world_width = _number(meta, "width")
        world_height = _number(meta, "height")
        center_x = _number(meta, "center_x", "centerX")
        center_y = _number(meta, "center_y", "centerY")
        mag = _number(meta, "mag", "magnification")
        canvas_width = int(_number(meta, "canvas_width", "canvasWidth", "canvas_w"))
        canvas_height = int(_number(meta, "canvas_height", "canvasHeight", "canvas_h"))
        if not math.isfinite(scale) or not 0.25 <= scale <= 8.0:
            raise ValueError(f"小地图显示比例无效: {display_scale}")
        if min(world_width, world_height) <= 0:
            raise ValueError("小地图世界尺寸无效")
        if min(canvas_width, canvas_height) <= 0:
            raise ValueError("小地图 canvas 尺寸无效")

        # 五-6①：尺寸缩放只用 half-up，禁用 round()。
        size = (half_up(canvas_width * scale), half_up(canvas_height * scale))
        step_x = world_width / size[0]
        step_y = world_height / size[1]
        # 一-1④ / 五-6④：Canvas 解码尺寸优先；2 ** mag 只做交叉校验。
        scale_mismatch = False
        if mag > 0:
            expected = 2.0 ** mag
            scale_mismatch = (
                abs(step_x - expected) / expected > _SCALE_MISMATCH_TOLERANCE
                or abs(step_y - expected) / expected > _SCALE_MISMATCH_TOLERANCE
            )

        canvas_bgr = None
        grays: tuple[np.ndarray, ...] = ()
        opaque = None
        ready = False
        reason = canvas_reason
        if canvas_image is None:
            reason = reason or "no_canvas_image"
        elif canvas_image.shape[:2] != (canvas_height, canvas_width):
            # 尺寸对不上说明底图与元数据不是同一张，绝不能拿去做模板匹配。
            reason = "canvas_size_mismatch"
        else:
            # 尺寸一致即为同一张底图：``minimap_meta.compatible`` 只是另一路数据的
            # 交叉标记（实测会误判——100000000 的底图 448×86 与 PNG 完全一致却被标
            # incompatible，导致卷轴图 canvas_ready=False → 坐标恒为 None）。
            # 因此该标记降级为提示，不再拒绝底图。
            if not canvas_compatible:
                reason = reason or "canvas_meta_incompatible_advisory"
            if canvas_image.ndim == 2:
                bgr = cv2.cvtColor(canvas_image, cv2.COLOR_GRAY2BGR)
                alpha = np.ones(canvas_image.shape[:2], np.float32)
            else:
                bgr = np.ascontiguousarray(canvas_image[:, :, :3])
                alpha = (
                    canvas_image[:, :, 3].astype(np.float32) / 255.0
                    if canvas_image.shape[2] == 4
                    else np.ones(canvas_image.shape[:2], np.float32)
                )

            def composite(background: int) -> np.ndarray:
                blended = bgr.astype(np.float32) * alpha[..., None] + background * (1.0 - alpha[..., None])
                resized = cv2.resize(blended, size, interpolation=cv2.INTER_LINEAR)
                return np.floor(resized + 0.5).astype(np.uint8)

            canvas_bgr = composite(_BACKGROUND)
            grays = tuple(
                cv2.cvtColor(composite(background), cv2.COLOR_BGR2GRAY)
                for background in (_BACKGROUND, _BACKGROUND_DARK)
            )
            opaque = cv2.resize(
                (alpha >= 0.98).astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST
            )
            ready = True
            # compatible=False 只是提示：底图已按尺寸校验通过，照常参与匹配。
            reason = "" if canvas_compatible else "canvas_meta_incompatible_advisory"

        return cls(
            map_id=int(map_id),
            display_scale=scale,
            world_width=world_width,
            world_height=world_height,
            center_x=center_x,
            center_y=center_y,
            mag=mag,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            step_x=step_x,
            step_y=step_y,
            scale_source="decoded",
            scale_mismatch=scale_mismatch,
            meta_source=meta_source,
            canvas_bgr=canvas_bgr,
            canvas_grays=grays,
            opaque_mask=opaque,
            canvas_ready=ready,
            canvas_reason=reason,
        )

    @classmethod
    def from_map_payload(cls, payload: dict, display_scale: float = 1.0) -> "MinimapGeometry":
        """由 WZ 地图数据（``miniMap`` 段 + 可选 base64 canvas）构造几何。"""
        mini = payload.get("miniMap") or {}
        encoded = mini.get("canvas")
        image = None
        if isinstance(encoded, str) and encoded:
            try:
                raw = base64.b64decode(encoded.split(",")[-1], validate=True)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            except (ValueError, cv2.error):
                image = None
        return cls.build(
            int(payload.get("id", payload.get("map_id", 0)) or 0),
            mini,
            display_scale,
            canvas_image=image,
            meta_source="map_payload",
        )

    @classmethod
    def from_data_dir(
        cls,
        map_id: int,
        data_root: Path | str,
        display_scale: float = 1.0,
    ) -> "MinimapGeometry | None":
        """由工程地图数据目录构造几何；该图完全没有元数据时返回 None（上层降级）。

        优先级：``minimap_meta.json``（classic-705 权威参数）> ``maps/<id>.json`` 的 ``minimap`` 段。
        """
        root = Path(data_root)
        meta_entry = None
        meta_path = root / "client" / "minimap_meta.json"
        if meta_path.is_file():
            try:
                meta_entry = (json.loads(meta_path.read_text(encoding="utf-8")).get("maps") or {}).get(str(int(map_id)))
            except (OSError, ValueError):
                meta_entry = None

        map_payload = None
        map_path = root / "maps" / f"{int(map_id)}.json"
        if map_path.is_file():
            try:
                map_payload = json.loads(map_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                map_payload = None

        if meta_entry:
            meta, meta_source = meta_entry, "minimap_meta"
        elif map_payload and (map_payload.get("minimap") or {}):
            meta, meta_source = map_payload["minimap"], "map_json"
        else:
            return None

        image = None
        image_path = root / "client" / "minimap_images" / f"{int(map_id)}.png"
        if image_path.is_file():
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                return cls.build(int(map_id), meta, display_scale, None, meta_source, False, "canvas_unreadable")
        compatible = bool(meta_entry.get("compatible", False)) if meta_entry else False
        reason = "" if image is not None else "no_canvas_image"
        if image is not None and not compatible:
            reason = "canvas_incompatible"
        return cls.build(
            int(map_id),
            meta,
            display_scale,
            canvas_image=image,
            meta_source=meta_source,
            canvas_compatible=compatible,
            canvas_reason=reason,
        )
