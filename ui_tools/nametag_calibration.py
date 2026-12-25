"""CV 人物定位·名牌标定器（补齐 T4.2 当时跳过的标定步骤）。
背景：Unity 客户端没有 WZ 资源，T4.2 直接走了「缺模板自动降级」——只靠 YOLO 的
7/8/9 主角色框与朝向定位。本模块提供名牌/脚底的**数据层**（校验、单一版本落盘、
vendor 加载验证、放大镜），四步一体的窗口在 ``ui_tools.player_calibration``。

产物布局（与 vendor web lab 一致，适配层已兼容，但**只保留一版**）：

    assets/templates/
      current.json                      {"set": "manual", nametag/feet/feature 标记}
      sets/manual/
        player_nametag.png              框出来的名牌（原像素）
        player_calibration.json         脚底相对名牌顶边的偏移（适配层消费）
        player_template_sources.json    kind/client_size/scale_rule/sha256
        __source_<W>x<H>_<sha12>.png    不可变原始副本（vendor 校验用）

三条硬约束（来自 vendor ``PlayerLocalizer``）：

1. ``client_size`` 必须等于**采集帧尺寸**（我们是 ROI 裁出的 1366×768），
   ``scale_rule='height'`` 之后按帧高自动缩放；
2. 只框名字本身，**不含下方勋章/称号**，否则模板匹配会被称号污染；
3. 尺寸限制 48×8 ~ 600×55 px，且必须含有效字形（纯色/纯背景会被拒绝）。

运行方式：

    python -m ui_tools.nametag_calibration                 # 四步标定窗口（采集卡实时画面）
    python -m ui_tools.nametag_calibration --image shot.png  # 离线截图

纯算法部分（校验/保存/验证）不依赖 Qt，可离线单测。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_DIR = PROJECT_ROOT / "assets" / "templates"
# 只保留一版标定（用户裁定）：固定目录名，重新标定前先删掉 sets/ 下的旧版本，
# 不学 vendor web lab「每次新建版本、旧版本留作回滚」的做法。
SINGLE_VERSION = "manual"
NAMETAG_NAME = "player_nametag.png"
PROFILE_NAME = "player_profile.json"
CALIBRATION_NAME = "player_calibration.json"
MANIFEST_NAME = "player_template_sources.json"
# 脚底点到名牌顶边的合理间距：超出即提示点错（名牌在脚下方 ~0~20px，
# 也有客户端把名字画在头顶上方，此时约为身体高度，故门限放到 120px）。
MAX_FEET_GAP = 120.0

# vendor 侧的建议区间：太小没有字形信息，太大必然把角色/称号圈进来。
MIN_SIZE = (48, 8)
MAX_SIZE = (600, 55)
MIN_GRAY_STD = 4.0
# vendor ``NameplateIdentity`` 只在 ``w >= 2h`` 时才解析字形，这里提前给同口径提示。
MIN_ASPECT = 2.0
_NAMEPLATE_IDENTITY: object | None = None


@dataclass(frozen=True)
class CropBox:
    """框选结果（帧像素坐标，x/y 为左上角）。"""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def size(self) -> tuple[int, int]:
        return (self.w, self.h)

    def clipped(self, width: int, height: int) -> "CropBox":
        x1 = max(0, min(int(self.x), width))
        y1 = max(0, min(int(self.y), height))
        x2 = max(x1, min(int(self.x2), width))
        y2 = max(y1, min(int(self.y2), height))
        return CropBox(x1, y1, x2 - x1, y2 - y1)

    @classmethod
    def from_points(cls, start: tuple[float, float], end: tuple[float, float]) -> "CropBox":
        x1, y1 = start
        x2, y2 = end
        left, right = sorted((int(round(x1)), int(round(x2))))
        top, bottom = sorted((int(round(y1)), int(round(y2))))
        return cls(left, top, max(0, right - left), max(0, bottom - top))


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def validate_box(
    frame: np.ndarray | None,
    crop: CropBox | None,
    *,
    min_size: tuple[int, int] = MIN_SIZE,
    max_size: tuple[int, int] = MAX_SIZE,
    require_texture: bool = False,
) -> list[str]:
    """**通用矩形**校验：有画面、框不越界、尺寸在区间内、（可选）不是纯色块。

    身体框也走这里——不能套名牌的字形判据，否则纯色衣服/大光效会被误判成
    「字形占比过高」。
    """
    problems: list[str] = []
    if frame is None or getattr(frame, "size", 0) == 0:
        return ["没有可用画面"]
    height, width = frame.shape[:2]
    if crop is None:
        return ["还没有框选区域"]
    if crop.w <= 0 or crop.h <= 0:
        return ["框选区域为空"]
    if crop.x < 0 or crop.y < 0 or crop.x2 > width or crop.y2 > height:
        return [f"框选超出画面（画面 {width}×{height}）"]
    if crop.w < min_size[0] or crop.h < min_size[1]:
        problems.append(f"太小：至少 {min_size[0]}×{min_size[1]} px（当前 {crop.w}×{crop.h}）")
    if crop.w > max_size[0] or crop.h > max_size[1]:
        problems.append(f"太大：最多 {max_size[0]}×{max_size[1]} px（当前 {crop.w}×{crop.h}）")
    if problems:
        return problems
    if require_texture:
        patch = frame[crop.y : crop.y2, crop.x : crop.x2]
        gray = patch if patch.ndim == 2 else _to_gray(patch)
        if float(gray.astype(np.float32).std()) < MIN_GRAY_STD:
            problems.append("区域过于平坦（整块纯色），换一块真正有内容的位置")
    return problems


def validate_crop(
    frame: np.ndarray | None,
    crop: CropBox | None,
    *,
    min_size: tuple[int, int] = MIN_SIZE,
    max_size: tuple[int, int] = MAX_SIZE,
) -> list[str]:
    """名牌框**阻塞性**校验：几何 + 宽高比。只返回必须修的问题。

    历史上这里用「偏离中位数 ≥18 的像素占比」估算墨迹率，并把 >70% 判成
    「把角色/称号框进来了」。真实截图里名字背后是高对比地形/技能光效时，
    该占比轻松到 78%，于是怎么框都被拒（用户实测 78.3%）。这类启发式已删除：
    字形能否解析交给 vendor 的 ``NameplateIdentity``，且只做**非阻塞提示**
    （见 :func:`nametag_glyph_note`）——运行时没有字形也会退回多部件匹配。
    """
    problems = validate_box(frame, crop, min_size=min_size, max_size=max_size)
    if problems:
        return problems
    if crop.w < crop.h * MIN_ASPECT:
        return [
            f"名牌过窄：宽度至少要是高度的 {MIN_ASPECT:g} 倍"
            f"（当前 {crop.w}×{crop.h}，源码按 w≥2h 解析字形）"
        ]
    # 纯色块放到宽高比之后判：先给结构性原因，免得「太窄」被误报成「过于平坦」。
    return validate_box(frame, crop, min_size=min_size, max_size=max_size, require_texture=True)


def nametag_glyph_note(frame: np.ndarray | None, crop: CropBox | None) -> str:
    """非阻塞提示：vendor 没能在框里解析出字形时说明原因（**仍允许保存**）。

    名字带颜色/描边/特效时 ``NameplateIdentity`` 会返回 ``gray=None``，但运行时
    依然能用多部件灰度匹配定位，因此这里只提示、不拦人。
    """
    if frame is None or crop is None or crop.w <= 0 or crop.h <= 0:
        return ""
    problem = _glyph_problem(frame[crop.y : crop.y2, crop.x : crop.x2])
    if not problem:
        return ""
    return problem + "；仍可保存，只是运行时不做字形校验"


def _nameplate_identity():
    """惰性加载 vendor 的 ``NameplateIdentity``（vendor 不可用时返回 None）。"""
    global _NAMEPLATE_IDENTITY
    if _NAMEPLATE_IDENTITY is None:
        try:
            from vendor import ensure_paths

            ensure_paths()
            from src.vision.player_name_identity import NameplateIdentity

            _NAMEPLATE_IDENTITY = NameplateIdentity
        except Exception:
            _NAMEPLATE_IDENTITY = False
    return _NAMEPLATE_IDENTITY or None


def _glyph_problem(patch: np.ndarray) -> str:
    """返回字形问题描述；空串表示通过。vendor 不可用时不阻塞（离线环境）。"""
    identity_class = _nameplate_identity()
    if identity_class is None:
        return ""
    image = patch if patch.ndim == 3 else np.stack([patch] * 3, axis=-1)
    try:
        identity = identity_class(np.ascontiguousarray(image[:, :, :3]))
    except Exception:
        return ""
    if identity.gray is None:
        return (
            "没有有效名字字形：只框名字本体（第一个字到最后一个字），"
            "别把人物、称号/公会、宠物或遮挡一起框进来"
        )
    return ""


def _to_gray(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 2:
        return patch
    bgr = patch[:, :, :3].astype(np.float32)
    return (bgr[:, :, 0] * 0.114 + bgr[:, :, 1] * 0.587 + bgr[:, :, 2] * 0.299).astype(np.uint8)


# ---------------------------------------------------------------------------
# 保存
# ---------------------------------------------------------------------------


def feet_offset_from_nametag(
    nametag: CropBox | None, feet: tuple[float, float] | None
) -> float | None:
    """脚底线相对名牌框顶边的偏移（帧像素，向下为正）。

    vendor ``_load_player_templates`` 把「名牌/勋章条模式」的脚底直接钉在名牌
    顶边（``feet_offset_y = 0``），源码不改写的前提下，真实脚底与顶边的差值只能
    在适配层补：这正是本字段的唯一用途。
    """
    if nametag is None or feet is None:
        return None
    return float(feet[1]) - float(nametag.y)


def validate_feet(
    frame: np.ndarray | None,
    feet: tuple[float, float] | None,
    nametag: CropBox | None,
) -> list[str]:
    """脚底点位校验；不抛异常，直接给 UI 显示。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return ["没有可用画面"]
    if nametag is None:
        return ["还没有框选名牌：先完成第 ① 步"]
    if feet is None:
        return ["还没有标脚底：在画面上点一下角色两脚之间的站立线"]
    height, width = frame.shape[:2]
    x, y = float(feet[0]), float(feet[1])
    if not (0 <= x < width and 0 <= y < height):
        return [f"脚底点超出画面（画面 {width}×{height}）"]
    gap = feet_offset_from_nametag(nametag, feet) or 0.0
    if abs(gap) > MAX_FEET_GAP:
        return [
            f"脚底点离名牌顶边 {abs(gap):.0f}px，超过 {MAX_FEET_GAP:.0f}px 上限，"
            "确认是否点到了别的位置"
        ]
    return []


def write_calibration_set(
    template_dir: Path | str,
    assets: dict[str, np.ndarray],
    *,
    client_size: tuple[int, int],
    profile: dict | None = None,
    feet: dict | None = None,
    kind: str = "player",
) -> dict:
    """写入**唯一一版**标定产物，并原子更新 ``current.json`` 指针。

    与 web lab 的差异（用户裁定）：lab 每次保存新建 ``sets/<uuid>`` 并保留旧版本，
    这里只保留一版——写盘前清空 ``sets/`` 下所有旧目录（含它们的 ``__source_``
    原始副本），所以重新标定即覆盖删除前一版，不会出现「生效的是哪一版」的歧义。

    ``client_size`` 必须是**采集帧尺寸**：vendor 按帧高比缩放模板与 profile，
    也是脚底偏移换算的基准。
    """
    import shutil

    import cv2

    base = Path(template_dir)
    sets_root = base / "sets"
    if sets_root.is_dir():
        for stale in sets_root.iterdir():
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
            else:
                stale.unlink(missing_ok=True)
    target = sets_root / SINGLE_VERSION
    target.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for name, image in assets.items():
        png = target / name
        tmp = target / f".{name}.tmp.png"
        if not cv2.imwrite(str(tmp), image):
            raise OSError(f"写入模板失败: {tmp}")
        os.replace(tmp, png)
        saved.append(name)
    if not saved:
        raise ValueError("没有可保存的标定图像")

    if profile is not None:
        _atomic_json(target / PROFILE_NAME, profile)
    if feet is not None:
        payload = dict(feet)
        payload.setdefault("version", 1)
        payload.setdefault("client_size", [int(client_size[0]), int(client_size[1])])
        payload.setdefault("updated", datetime.now().isoformat(timespec="seconds"))
        _atomic_json(target / CALIBRATION_NAME, payload)

    # 先写图与 profile，再登记来源：record_sources 会把 player_profile.json 的
    # sha 记进 feature 组，保证「几何配置改了但图没换」这种半更新被 vendor 拒绝。
    _record_sources(target, saved, client_size)
    pointer = {
        "version": 1,
        "set": SINGLE_VERSION,
        "kind": kind,
        "updated": datetime.now().isoformat(timespec="seconds"),
        "client_size": [int(client_size[0]), int(client_size[1])],
        "nametag": NAMETAG_NAME in saved,
        "feature": profile is not None,
        "feet": feet is not None,
    }
    _atomic_json(base / "current.json", pointer)
    return {
        "dir": target,
        "pngs": saved,
        "manifest": target / MANIFEST_NAME,
        "pointer": base / "current.json",
        "client_size": (int(client_size[0]), int(client_size[1])),
        "profile": None if profile is None else target / PROFILE_NAME,
        "calibration": None if feet is None else target / CALIBRATION_NAME,
    }


def save_nametag(
    frame: np.ndarray,
    crop: CropBox,
    template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
    *,
    client_size: tuple[int, int] | None = None,
) -> dict:
    """只存名牌（第 ②③④ 步没做完时的退路）：清空旧标定后写唯一一版。"""
    problems = validate_crop(frame, crop)
    if problems:
        raise ValueError("；".join(problems))
    size = (
        tuple(client_size)
        if client_size is not None
        else (int(frame.shape[1]), int(frame.shape[0]))
    )
    patch = frame[crop.y : crop.y2, crop.x : crop.x2]
    info = write_calibration_set(
        template_dir,
        {NAMETAG_NAME: patch},
        client_size=(int(size[0]), int(size[1])),
        kind="name",
    )
    info["png"] = info["dir"] / NAMETAG_NAME
    info["crop"] = crop
    info["client_size"] = (int(size[0]), int(size[1]))
    return info


def _record_sources(directory: Path, names: list[str], size: tuple[int, int]) -> dict:
    """优先调用 vendor 的 record_sources：它会补齐 __source_ 副本与字节校验。"""
    try:
        from vendor import ensure_paths

        ensure_paths()
        from src.vision.template_resolution import record_sources

        return record_sources(
            directory,
            names,
            size=size,
            rule="height",
            kind="screenshot",
            pixel_scale=1.0,
        )
    except Exception:
        # vendor 不可用时退回最小 manifest（适配层读取只要求这些字段）。
        fallback = {
            "version": 1,
            "assets": {
                name: {
                    "kind": "screenshot",
                    "client_size": [int(size[0]), int(size[1])],
                    "scale_rule": "height",
                    "pixel_scale": 1.0,
                    "sha256": _sha256(directory / name),
                }
                for name in names
                if (directory / name).is_file()
            },
        }
        _atomic_json(directory / MANIFEST_NAME, fallback)
        return fallback


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 验证（真正跑一次 vendor 本地化器）
# ---------------------------------------------------------------------------


def load_localizer(template_dir: Path | str):
    """按适配层同款路径加载 vendor ``PlayerLocalizer``；失败返回 (None, 原因)。"""
    from vendor import ensure_paths

    ensure_paths()
    from src.vision.player_localizer import PlayerLocalizer

    try:
        return PlayerLocalizer(template_dir=str(template_dir)), ""
    except Exception as exc:  # pragma: no cover - 依赖 vendor 内部行为
        return None, f"{type(exc).__name__}: {exc}"


def verify_nametag(
    template_dir: Path | str,
    frame: np.ndarray,
    *,
    runs: int = 3,
) -> dict:
    """在给定画面上跑本地化器，返回命中情况与耗时，供 UI 直接显示。"""
    localizer, error = load_localizer(template_dir)
    if localizer is None:
        return {"ok": False, "error": error, "found": False}
    best: dict = {"ok": True, "found": False, "elapsed_ms": 0.0, "source": "", "score": None}
    for _ in range(max(1, int(runs))):
        started = time.perf_counter()
        try:
            found, feet, bbox = localizer.detect_player(frame)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "found": False}
        elapsed = (time.perf_counter() - started) * 1000.0
        if found and not best["found"]:
            best.update(
                found=True,
                feet=feet,
                bbox=bbox,
                source=str(getattr(localizer, "last_player_source", "") or ""),
                score=getattr(localizer, "last_player_score", None),
            )
        best["elapsed_ms"] = max(best["elapsed_ms"], elapsed)
    return best


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


def _qimage(bgr: np.ndarray):
    from PySide6 import QtGui

    if bgr.ndim == 2:
        bgr = np.stack([bgr] * 3, axis=-1)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    height, width = rgb.shape[:2]
    return QtGui.QImage(rgb.data, width, height, 3 * width, QtGui.QImage.Format_RGB888).copy()


class Magnifier:
    """跟随鼠标的放大镜：偏离光标一段距离（不挡视线），滚轮调倍率。

    偏移不是随手取的：圆形镜片半径 ``radius`` + 安全间隙 ``gap``，
    默认把圆心放在光标右上方，靠近窗口边缘时自动翻到另一侧，
    保证镜片永远**不覆盖光标本身**——否则放大的正是被自己遮住的那块。
    """

    MIN_ZOOM = 2.0
    MAX_ZOOM = 12.0
    STEP = 1.0

    def __init__(self, radius: int = 88, gap: int = 56, zoom: float = 6.0) -> None:
        self.radius = int(radius)
        self.gap = int(gap)
        self.zoom = float(min(self.MAX_ZOOM, max(self.MIN_ZOOM, zoom)))
        self.position: tuple[float, float] | None = None

    # ---- 交互 -----------------------------------------------------------

    def set_position(self, x: float, y: float) -> None:
        self.position = (float(x), float(y))

    def clear(self) -> None:
        self.position = None

    def wheel(self, delta: int) -> float:
        """滚轮向上放大、向下缩小；返回新倍率（已钳位）。"""
        step = self.STEP if delta > 0 else -self.STEP
        self.zoom = min(self.MAX_ZOOM, max(self.MIN_ZOOM, self.zoom + step))
        return self.zoom

    # ---- 几何 -----------------------------------------------------------

    def center(self, widget_width: int, widget_height: int) -> tuple[float, float] | None:
        """镜片圆心（控件坐标）；离光标至少 ``radius + gap``。"""
        if self.position is None:
            return None
        x, y = self.position
        r, gap = self.radius, self.gap
        cx = x + r + gap
        cy = y - r - gap * 0.5
        if cx + r > widget_width - 4:
            cx = x - r - gap
        if cy - r < 4:
            cy = y + r + gap * 0.5
        cx = max(r + 4.0, min(cx, widget_width - r - 4.0))
        cy = max(r + 4.0, min(cy, widget_height - r - 4.0))
        # 窗口太窄时钳位会把镜片推回来压住光标；这种时候宁可不画——
        # 放大的正是被自己遮住的那块画面，没有意义。
        if ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5 < r + 4.0:
            return None
        return (cx, cy)

    def covers_cursor(self, widget_width: int, widget_height: int) -> bool:
        """自检用：镜片是否压住光标。"""
        center = self.center(widget_width, widget_height)
        if center is None or self.position is None:
            return False
        dx = center[0] - self.position[0]
        dy = center[1] - self.position[1]
        return (dx * dx + dy * dy) ** 0.5 < self.radius

    # ---- 绘制 -----------------------------------------------------------

    def paint(self, painter, qimage, cursor_frame: tuple[float, float], widget_size: tuple[int, int]) -> None:
        from PySide6 import QtCore, QtGui

        if qimage is None or self.position is None:
            return
        center = self.center(*widget_size)
        if center is None:
            return
        radius = float(self.radius)
        source = (2.0 * radius) / self.zoom
        sx = cursor_frame[0] - source / 2.0
        sy = cursor_frame[1] - source / 2.0

        painter.save()
        path = QtGui.QPainterPath()
        path.addEllipse(QtCore.QPointF(*center), radius, radius)
        painter.setClipPath(path)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, False)  # 放大看像素，别糊
        painter.drawImage(
            QtCore.QRectF(center[0] - radius, center[1] - radius, radius * 2, radius * 2),
            qimage,
            QtCore.QRectF(sx, sy, source, source),
        )
        painter.restore()

        painter.setPen(QtGui.QPen(QtGui.QColor("#4dd0e1"), 2.0))
        painter.drawEllipse(QtCore.QPointF(*center), radius, radius)
        # 十字准线：标定时靠它对准名字/轮廓边缘。实心红色加粗——细虚线在放大后的
        # 像素噪声里几乎看不见（用户反馈），这里宁可显眼也不要「优雅」。
        pen = QtGui.QPen(QtGui.QColor("#ff2d2d"), 2.6)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(
            QtCore.QPointF(center[0] - radius * 0.92, center[1]),
            QtCore.QPointF(center[0] + radius * 0.92, center[1]),
        )
        painter.drawLine(
            QtCore.QPointF(center[0], center[1] - radius * 0.92),
            QtCore.QPointF(center[0], center[1] + radius * 0.92),
        )
        # 中心点：对准的正是光标所指的那个像素。
        painter.setBrush(QtGui.QColor("#ff2d2d"))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(QtCore.QPointF(*center), 2.0, 2.0)
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.setPen(QtGui.QColor("#ffd23f"))
        painter.setFont(QtGui.QFont("Consolas", 9))
        painter.drawText(
            QtCore.QRectF(center[0] - radius, center[1] + radius - 18, radius * 2, 16),
            QtCore.Qt.AlignCenter,
            f"×{self.zoom:g}",
        )




# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def grab_from_capture(frame_provider=None, *, allow_own_source: bool = True) -> np.ndarray | None:
    """抓一帧。

    **有注入 provider 时只用它，绝不回退到自开采集卡**：同一台采集卡被第二个
    ``cv2.VideoCapture`` 打开会把已经在跑的那一路挤断（实测表现为主 HUD 预览断流）。
    ``allow_own_source=False`` 用于「引擎在跑，但这一帧没拿到」的场合——宁可返回 None
    让界面提示等待，也不能去抢设备。
    """
    if frame_provider is not None:
        try:
            result = frame_provider()
        except Exception:
            return None
        return result[0] if isinstance(result, tuple) else result
    if not allow_own_source:
        return None
    try:
        from perception.capture_source import CaptureCardSource

        source = CaptureCardSource.from_profile()
    except Exception:
        return None
    try:
        for _ in range(10):
            got = source.get_frame()
            if got is not None:
                return got[0] if isinstance(got, tuple) else got
        return None
    finally:
        try:
            source.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CV 人物定位标定器（名牌 + 脚底 + 身体 + 特征）")
    parser.add_argument("--image", default=None, help="离线截图路径（不打采集卡）")
    parser.add_argument("--template-dir", default=str(DEFAULT_TEMPLATE_DIR), help="模板根目录")
    parser.add_argument("--headless-verify", action="store_true", help="只验证现有模板，不开窗口")
    args = parser.parse_args(argv)

    if args.headless_verify:
        frame = None
        if args.image:
            import cv2

            frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if frame is None:
            frame = grab_from_capture()
        if frame is None:
            print("[fail] 拿不到画面：--image 无效且采集卡不可用")
            return 2
        result = verify_nametag(args.template_dir, frame)
        print(f"[verify] {result}")
        return 0 if result.get("found") else 1

    from PySide6 import QtWidgets

    from ui_tools.player_calibration import build_window

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = build_window(
        template_dir=Path(args.template_dir),
        image_path=Path(args.image) if args.image else None,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
