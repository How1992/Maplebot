"""CV 人物**特征**标定（补齐 T4.2 的第二阶段：人物多边形特征）。

为什么必须有：对照表 二-2 要求「6 分区重叠空间分解 + 一致性投票聚类，6 部件遮挡 4 个
仍可重构脚底位置」；蓝图 T4.2 的验收「朝向零迟滞零抖动（强置信 0.75 立即翻转）」
依赖多部件投票合成分。只有名牌时部件数不够，既不满足冗余度，也容易误翻转。

产物（与 vendor web lab 完全同构，只保留一版 ``sets/manual``）：

    sets/manual/
      player_nametag.png              名牌（同一次标定一起写）
      player_body.png                 身体矩形原图
      player_feature_right.png        朝向特征（**裁到多边形外接框**，mask 外置零）
      player_feature_left.png         镜像
      player_feature_mask_right.png   多边形填充 mask（0/255）
      player_feature_mask_left.png    镜像
      player_profile.json             feet 偏移 / 特征偏移 / 局部多边形 / mask 像素数
      player_calibration.json         脚底相对名牌顶边的偏移（适配层补 vendor 的 0）

``player_profile.json`` 会被 vendor ``scale_profile`` 按特征图缩放，因此字段一律
用**特征图局部像素坐标**，不写世界坐标，也不写客户端分辨率。

纯算法部分（校验 / 资产生成 / profile / 保存）不依赖 Qt，可离线单测。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ui_tools.nametag_calibration import CropBox, validate_box

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_DIR = PROJECT_ROOT / "assets" / "templates"

MIN_BODY = (16, 20)
MAX_BODY = (512, 768)
MIN_POLYGON_POINTS = 3
MAX_POLYGON_POINTS = 64
MIN_POLYGON_AREA = 40.0
MIN_MASK_PIXELS = 80
MIN_FEATURE_STD = 4.0

FACING_RIGHT = "right"
FACING_LEFT = "left"


@dataclass(frozen=True)
class FeatureSpec:
    """一次特征标定：身体矩形 + 身体内多边形 + 标定时的朝向。"""

    body: CropBox
    polygon: tuple[tuple[int, int], ...]
    facing: str = FACING_RIGHT

    def local_polygon(self) -> tuple[tuple[int, int], ...]:
        """多边形转成身体矩形内的局部坐标（vendor profile 用这个口径）。"""
        return tuple((int(round(x)) - self.body.x, int(round(y)) - self.body.y) for x, y in self.polygon)

    def feature_bbox(self) -> CropBox:
        """多边形在身体框内的外接矩形。

        vendor lab 就是 `cv2.boundingRect(polygon)` 后**把特征裁成这块小图**
        （``feature=whole[fy:fy+fh,fx:fx+fw]``），不是整身图挖空。裁小才算对：
        模板尺寸 = 特征尺寸，profile 的 feature_w/h 与多边形局部坐标才有意义。
        """
        local = self.local_polygon()
        xs = [point[0] for point in local]
        ys = [point[1] for point in local]
        left, top = min(xs), min(ys)
        return CropBox(left, top, max(1, max(xs) - left + 1), max(1, max(ys) - top + 1))


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def feature_symmetry_note(frame: np.ndarray | None, spec: FeatureSpec) -> str:
    """特征区域左右几乎对称时提醒：这种模板分不出左右朝向。

    源码判朝向 = 右模板分 vs 左模板分取高者（左模板就是右模板的水平镜像）。
    如果圈的区域本身镜像后几乎一样（整个帽子/整块身体），两边分数会几乎相等，
    ``current_facing`` 就会一直停在初始值（用户实测「预览一直显示右」）。
    """
    if frame is None or spec.body is None:
        return ""
    import cv2  # 局部导入：纯算法模块只在真正跑校验时才拉 OpenCV

    body = spec.body
    crop = frame[body.y : body.y2, body.x : body.x2]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = np.zeros(gray.shape, np.uint8)
    points = np.array([[int(x), int(y)] for x, y in spec.local_polygon()], np.int32)
    cv2.fillPoly(mask, [points], 255)
    if cv2.countNonZero(mask) < 40:
        return ""
    inside = gray[mask > 0].astype(np.float32)
    mirrored = cv2.flip(gray, 1)[mask > 0].astype(np.float32)
    if float(np.mean(np.abs(inside - mirrored))) < 10.0:
        return "特征区域左右几乎对称，左右朝向可能分不清；建议只圈帽子/头发等不对称部位"
    return ""


def validate_feature_spec(
    frame: np.ndarray | None,
    spec: FeatureSpec | None,
    *,
    min_body: tuple[int, int] = MIN_BODY,
    max_body: tuple[int, int] = MAX_BODY,
) -> list[str]:
    """返回问题列表；空列表表示可以保存。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return ["没有可用画面"]
    if spec is None:
        return ["还没有框选人物"]
    problems = validate_box(frame, spec.body, min_size=min_body, max_size=max_body)
    if problems:
        return problems
    if spec.facing not in (FACING_RIGHT, FACING_LEFT):
        problems.append(f"标定朝向非法：{spec.facing}")
    points = spec.polygon
    if len(points) < MIN_POLYGON_POINTS:
        return [f"多边形至少 {MIN_POLYGON_POINTS} 个顶点（当前 {len(points)}）"]
    if len(points) > MAX_POLYGON_POINTS:
        return [f"多边形最多 {MAX_POLYGON_POINTS} 个顶点（当前 {len(points)}）"]

    height, width = frame.shape[:2]
    for x, y in points:
        if not (0 <= x < width and 0 <= y < height):
            return [f"多边形顶点越界：({x},{y})"]
        if not (spec.body.x <= x <= spec.body.x2 and spec.body.y <= y <= spec.body.y2):
            return [f"多边形顶点 ({x},{y}) 超出身体框 {spec.body.w}×{spec.body.h}"]

    if _self_intersects(points):
        return ["多边形自相交，请重新圈选"]

    mask = _polygon_mask(spec, spec.body.w, spec.body.h)
    area = float(np.count_nonzero(mask))
    if area < MIN_POLYGON_AREA:
        return [f"多边形面积过小（{area:.0f} px < {MIN_POLYGON_AREA:.0f}）"]
    if area < MIN_MASK_PIXELS:
        return [f"多边形内有效像素过少（{area:.0f} < {MIN_MASK_PIXELS}）"]

    patch = frame[spec.body.y : spec.body.y2, spec.body.x : spec.body.x2]
    gray = _gray(patch)
    inside = gray[mask > 0]
    if inside.size and float(inside.std()) < MIN_FEATURE_STD:
        return ["特征区域内纹理过于平坦（纯色衣服/背景），换一个特征更明显的位置"]
    return problems


def _gray(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 2:
        return patch
    bgr = patch[:, :, :3].astype(np.float32)
    return (bgr[:, :, 0] * 0.114 + bgr[:, :, 1] * 0.587 + bgr[:, :, 2] * 0.299).astype(np.uint8)


def _fill_mask(points: list[tuple[int, int]], width: int, height: int) -> np.ndarray:
    import cv2

    mask = np.zeros((int(height), int(width)), np.uint8)
    if points:
        cv2.fillPoly(mask, [np.array(points, np.int32)], 255)
    return mask


def _polygon_mask(spec: FeatureSpec, width: int, height: int) -> np.ndarray:
    """身体框坐标系下的 mask（校验用：面积/像素数）。"""
    return _fill_mask(spec.local_polygon(), width, height)


def _self_intersects(points: tuple[tuple[int, int], ...]) -> bool:
    def cross(a, b, c) -> int:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def between(a, b, c) -> bool:
        return (
            min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
        )

    total = len(points)
    segments = [(points[i], points[(i + 1) % total]) for i in range(total)]
    for i in range(total):
        for j in range(i + 1, total):
            if j == i or (j + 1) % total == i or (i + 1) % total == j:
                continue
            a, b = segments[i]
            c, d = segments[j]
            d1, d2 = cross(c, d, a), cross(c, d, b)
            d3, d4 = cross(a, b, c), cross(a, b, d)
            if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
                return True
            if d1 == 0 and between(c, d, a):
                return True
            if d2 == 0 and between(c, d, b):
                return True
            if d3 == 0 and between(a, b, c):
                return True
            if d4 == 0 and between(a, b, d):
                return True
    return False


# ---------------------------------------------------------------------------
# 资产生成
# ---------------------------------------------------------------------------


def build_feature_assets(frame: np.ndarray, spec: FeatureSpec) -> dict[str, np.ndarray]:
    """生成 body / feature / mask 五张图（左=右镜像）；特征裁到多边形外接框。

    与 vendor lab 完全同构：``feature=whole[fy:fy+fh,fx:fx+fw]``，mask 外像素置 0，
    标定朝向是 left 时先整体镜像再配对左右，保证 ``_right`` 永远是「朝右那一侧」。
    """
    problems = validate_feature_spec(frame, spec)
    if problems:
        raise ValueError("；".join(problems))
    body = frame[spec.body.y : spec.body.y2, spec.body.x : spec.body.x2]
    if body.ndim == 2:
        body = np.stack([body] * 3, axis=-1)
    body = np.ascontiguousarray(body[:, :, :3].copy())

    box = spec.feature_bbox()
    local = [(x - box.x, y - box.y) for x, y in spec.local_polygon()]
    mask = _fill_mask(local, box.w, box.h)
    feature = np.ascontiguousarray(body[box.y : box.y2, box.x : box.x2].copy())
    feature[mask == 0] = 0

    if spec.facing == FACING_LEFT:
        feature = np.ascontiguousarray(feature[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])

    return {
        "player_body.png": body,
        "player_feature_right.png": np.ascontiguousarray(feature),
        "player_feature_left.png": np.ascontiguousarray(feature[:, ::-1]),
        "player_feature_mask_right.png": np.ascontiguousarray(mask),
        "player_feature_mask_left.png": np.ascontiguousarray(mask[:, ::-1]),
    }


def build_feature_profile(
    spec: FeatureSpec,
    *,
    feet_y: float | None = None,
) -> dict:
    """vendor ``player_profile.json``：字段口径严格对齐 ``player_localization_lab/calibration.py``。

    - ``offset_from_feet_y``：特征底边 → 脚底线（帧坐标先换成身体局部坐标）；
    - ``offset_from_center_x``：特征中心 → 身体中心，朝左时取反（vendor 用
      ``px = fx + tw/2 + (-dx if facing=='right' else dx)`` 还原脚底 x）；
    - ``feature_polygon_*``：**特征图局部坐标**，另一侧用 ``feature_w-1-x`` 镜像。
    """
    box = spec.feature_bbox()
    local = [(x - box.x, y - box.y) for x, y in spec.local_polygon()]
    mirror = [(box.w - 1 - x, y) for x, y in local]
    right_polygon, left_polygon = (
        (local, mirror) if spec.facing == FACING_RIGHT else (mirror, local)
    )
    center_x = box.x + box.w / 2.0 - spec.body.w / 2.0
    calib_facing = FACING_LEFT if spec.facing == FACING_LEFT else FACING_RIGHT
    offset_x = center_x if calib_facing == FACING_RIGHT else -center_x
    if feet_y is not None:
        feet_local = float(feet_y) - float(spec.body.y)
        offset_feet = feet_local - float(box.y + box.h)
    else:
        # 没有脚底点位时退回 lab 的口径：身体框底边就是脚底线。
        offset_feet = float(spec.body.h - box.y - box.h)
    mask_right = _fill_mask(
        right_polygon if calib_facing == FACING_RIGHT else mirror, box.w, box.h
    )
    return {
        "char_w": int(spec.body.w),
        "char_h": int(spec.body.h),
        "feature_w": int(box.w),
        "feature_h": int(box.h),
        "offset_from_feet_y": int(max(0.0, round(offset_feet))),
        "offset_from_center_x": float(offset_x),
        "calibrated_facing": calib_facing,
        "feature_shape": "polygon",
        "feature_polygon_right": [[int(x), int(y)] for x, y in right_polygon],
        "feature_polygon_left": [[int(x), int(y)] for x, y in left_polygon],
        "feature_mask_pixels": int(np.count_nonzero(mask_right)),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_player_calibration(
    frame: np.ndarray,
    name_crop: CropBox,
    feet: tuple[float, float] | None,
    spec: FeatureSpec | None,
    template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
) -> dict:
    """一次保存整份标定：名牌 + 脚底偏移 + 身体/特征/掩膜 + profile。

    **只保留一版**：``write_calibration_set`` 会先删掉 ``sets/`` 下所有旧版本，
    所以重新标定即覆盖删除前一版（用户裁定），不存在「哪一版生效」的歧义。
    ``spec is None`` 时退化成只保存名牌 + 脚底，vendor 会跳过两段式特征。
    """
    from ui_tools.nametag_calibration import (
        NAMETAG_NAME,
        feet_offset_from_nametag,
        validate_crop,
        validate_feet,
        write_calibration_set,
    )

    problems = validate_crop(frame, name_crop)
    if problems:
        raise ValueError("；".join(problems))
    problems = validate_feet(frame, feet, name_crop)
    if problems:
        raise ValueError("；".join(problems))

    assets = {
        NAMETAG_NAME: np.ascontiguousarray(
            frame[name_crop.y : name_crop.y2, name_crop.x : name_crop.x2].copy()
        )
    }
    profile = None
    if spec is not None:
        problems = validate_feature_spec(frame, spec)
        if problems:
            raise ValueError("；".join(problems))
        assets.update(build_feature_assets(frame, spec))
        profile = build_feature_profile(spec, feet_y=None if feet is None else feet[1])

    client_size = (int(frame.shape[1]), int(frame.shape[0]))
    feet_payload = {
        "nametag_feet_offset_y": float(feet_offset_from_nametag(name_crop, feet) or 0.0),
        "feet_point": [int(round(feet[0])), int(round(feet[1]))],
        "nametag_box": {
            "x": int(name_crop.x),
            "y": int(name_crop.y),
            "w": int(name_crop.w),
            "h": int(name_crop.h),
        },
    }
    info = write_calibration_set(
        template_dir,
        assets,
        client_size=client_size,
        profile=profile,
        feet=feet_payload,
        kind="player",
    )
    info["client_size"] = client_size
    return info


# ---------------------------------------------------------------------------
# 验证
# ---------------------------------------------------------------------------


def verify_feature_set(template_dir: Path | str, frame: np.ndarray, *, runs: int = 2) -> dict:
    """跑一次本地化器，报告是否加载到两段式特征 + 命中来源（多部件联合才算过）。"""
    from ui_tools.nametag_calibration import load_localizer

    localizer, error = load_localizer(template_dir)
    if localizer is None:
        return {"ok": False, "error": error}
    two_stage = getattr(localizer, "two_stage_profile", None)
    source = ""
    found = False
    elapsed = 0.0
    for _ in range(max(1, int(runs))):
        import time

        started = time.perf_counter()
        try:
            found, _feet, _bbox = localizer.detect_player(frame)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        elapsed = max(elapsed, (time.perf_counter() - started) * 1000.0)
        source = str(getattr(localizer, "last_player_source", "") or "")
        if found:
            break
    return {
        "ok": True,
        "two_stage": isinstance(two_stage, dict),
        "found": found,
        "source": source,
        "joint": "joint" in source or "feature" in source,
        "elapsed_ms": elapsed,
    }



