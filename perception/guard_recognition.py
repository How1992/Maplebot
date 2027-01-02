"""第 1 层守卫识别适配：YOLO 独立类别标记 + 可插拔轻量 CV 模板钩子。

设计约束：
- 只产出检测元数据（``is_guard / guard_key / guard_priority``），不做任何处置决策；
- 守卫列表、类别名、关键词、模板路径、阈值与扫描频率全部来自
  ``config/guard_profile.json``，生产代码不硬编码怪物名；
- 模板钩子是可选的：未配置模板/图片缺失/未提供 matcher 时静默返回空，
  不引入额外扫描开销，也不影响既有 YOLO 帧率与攻击门禁。
"""

from __future__ import annotations

import time

from pathlib import Path

import cv2
import numpy as np

from guard_profile import default_guard_profile, load_guard_profile

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _imread_gray(path: str):
    """兼容中文/Unicode 路径的灰度模板读取；失败返回 None 不抛异常。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except cv2.error:
        return None


# ---- 遮挡容忍模板匹配：整图 NCM 被角色/怪/绳梯等局部遮挡拉低时的分块回退 ----------
_OCCLUSION_GRID = 3               # 遮挡回退分块网格 3x3（边长不足时退化为 2x2 / 1xN）
_OCCLUSION_MIN_SIDE = 12            # 退化为 2x2 所需的最小模板边长
_OCCLUSION_GRID3_MIN_SIDE = 15      # 拆 3x3 所需的最小模板边长（单块 ≥5px）
_OCCLUSION_FULL_MARGIN = 0.45       # 整图最佳分低于阈值但高于 threshold-margin 才回退
_OCCLUSION_PATCH_MIN_SCORE = 0.76   # 单个可见分块命中阈值（分块小、遮少，需更严格）
_OCCLUSION_MIN_VISIBLE_RATIO = 0.34  # 可见分块面积占比下限（3x3 网格至少可见一整行/列 3 块）
_OCCLUSION_PATCH_MIN_STD = 6.0      # 纯色分块/纯色画面块无可判别性，跳过且不计面积
_OCCLUSION_PATCH_MIN_IMAGE_STD = 8.0  # 命中区域也要有纹理，防止纯色遮挡块伪命中
_OCCLUSION_ORIGIN_TOL_PX = 8.0      # 分块反推原点一致性容差（像素）


def _textured_std(region) -> float:
    if region is None or getattr(region, "size", 0) < 9:
        return 0.0
    try:
        value = float(region.std())
    except Exception:
        return 0.0
    return value if np.isfinite(value) else 0.0


def match_template_occlusion_tolerant(
    gray, template, threshold: float, *, allow_partial: bool = True
):
    """整模板匹配 + 局部遮挡分块回退。

    返回 ``(hit, full_score)``：``hit`` 为 ``None`` 或
    ``(score, (x1, y1, x2, y2), partial, visible_ratio)``；``full_score`` 为整图
    ``TM_CCOEFF_NORMED`` 最佳分（便于调用方记录诊断分，可为 None）。

    - 整图分数 ≥ threshold：直接命中（partial=False, visible_ratio=1.0）；
    - 整图分数落在 ``[threshold - margin, threshold)``：目标多半仍在场，只是被
      玩家/怪物/绳梯挡住一部分，整图相关度被拉低。此时把模板拆成 3x3（边长不足退化
      为 2x2 / 1xN）分块，各自在全帧搜索：仅“模板分块本身有纹理、自身分数达标、且命中区域不是
      纯色块”的可见分块计入面积；按反推原点聚类，取面积最大的同簇，簇内可见面积
      占可用面积比 ≥ 下限即判定目标存在，``score`` 取簇内按面积加权的平均相似度，
      位置取簇内原点中位数。
    - 整图分数低于 ``threshold - margin``：不回退（避免噪声误命中）。
    """
    th, tw = template.shape[:2]
    height, width = gray.shape[:2]
    if th <= 0 or tw <= 0 or th > height or tw > width:
        return None, None
    try:
        matched = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return None, None
    if matched.size == 0:
        return None, None
    _, full_raw, _, full_loc = cv2.minMaxLoc(matched)
    full_score = float(full_raw)
    if not np.isfinite(full_score):
        return None, None
    x1 = float(full_loc[0])
    y1 = float(full_loc[1])
    limit = float(threshold)
    if full_score >= limit - 1e-9:
        return (full_score, (x1, y1, x1 + tw, y1 + th), False, 1.0), full_score
    if not allow_partial or full_score < limit - _OCCLUSION_FULL_MARGIN - 1e-9:
        return None, full_score
    if th >= _OCCLUSION_GRID3_MIN_SIDE:
        rows = _OCCLUSION_GRID
    elif th >= _OCCLUSION_MIN_SIDE:
        rows = 2
    else:
        rows = 1
    if tw >= _OCCLUSION_GRID3_MIN_SIDE:
        cols = _OCCLUSION_GRID
    elif tw >= _OCCLUSION_MIN_SIDE:
        cols = 2
    else:
        cols = 1
    if rows * cols < 2:
        return None, full_score
    usable = 0.0
    found: list[tuple[float, float, float, float]] = []  # (origin_x, origin_y, area, score)
    for row in range(rows):
        py0 = (th * row) // rows
        py1 = (th * (row + 1)) // rows
        for col in range(cols):
            px0 = (tw * col) // cols
            px1 = (tw * (col + 1)) // cols
            patch = template[py0:py1, px0:px1]
            if patch.size == 0 or patch.shape[0] > height or patch.shape[1] > width:
                continue
            if float(patch.std()) < _OCCLUSION_PATCH_MIN_STD:
                continue
            area = float((py1 - py0) * (px1 - px0))
            usable += area
            try:
                part = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            if part.size == 0:
                continue
            _, part_raw, _, part_loc = cv2.minMaxLoc(part)
            part_score = float(part_raw)
            if not np.isfinite(part_score) or part_score < _OCCLUSION_PATCH_MIN_SCORE:
                continue
            fx = int(part_loc[0])
            fy = int(part_loc[1])
            region = gray[fy:fy + patch.shape[0], fx:fx + patch.shape[1]]
            if _textured_std(region) < _OCCLUSION_PATCH_MIN_IMAGE_STD:
                # 命中区域是纯色遮挡块（如角色挡在目标前）：OpenCV 对零方差窗口
                # 的 NCM 数值无意义，必须剔除，避免“遮挡块反而命中”。
                continue
            found.append((float(fx - px0), float(fy - py0), area, part_score))
    if usable <= 0.0 or not found:
        return None, full_score
    # 按原点聚类：同一簇原点差 ≤ 容差；取可见面积最大的簇。
    clusters: list[list[tuple[float, float, float, float]]] = []
    for item in found:
        for cluster in clusters:
            if abs(cluster[0][0] - item[0]) <= _OCCLUSION_ORIGIN_TOL_PX and abs(
                cluster[0][1] - item[1]
            ) <= _OCCLUSION_ORIGIN_TOL_PX:
                cluster.append(item)
                break
        else:
            clusters.append([item])
    best_cluster = max(clusters, key=lambda group: sum(entry[2] for entry in group))
    visible = sum(entry[2] for entry in best_cluster)
    ratio = visible / usable
    if ratio < _OCCLUSION_MIN_VISIBLE_RATIO - 1e-9:
        return None, full_score
    weighted = sum(entry[2] * entry[3] for entry in best_cluster)
    xs = sorted(entry[0] for entry in best_cluster)
    ys = sorted(entry[1] for entry in best_cluster)
    ox = float(xs[len(xs) // 2])
    oy = float(ys[len(ys) // 2])
    ox = min(max(ox, 0.0), float(width - tw))
    oy = min(max(oy, 0.0), float(height - th))
    score = weighted / visible
    return (score, (ox, oy, ox + tw, oy + th), True, ratio), full_score


class GuardTemplateMatcher:
    """轻量 CV 模板匹配钩子：按 ``template_scan_hz`` 节流，无模板时完全惰性。"""

    def __init__(
        self,
        profile: dict,
        *,
        image_loader=None,
        clock=time.perf_counter,
    ) -> None:
        self._clock = clock
        self._image_loader = image_loader if image_loader is not None else self._load_image
        self._threshold = float(profile.get("template_threshold", 0.75))
        self._interval = 1.0 / max(0.001, float(profile.get("template_scan_hz", 2.0)))
        self._templates: dict[str, list[tuple[str, object]]] = {}
        self._last_scan = float("-inf")
        self._cached_results: list[dict] = []
        self._set_rules(profile)

    @property
    def available(self) -> bool:
        return any(items for items in self._templates.values())

    def set_profile(self, profile: dict) -> None:
        self._threshold = float(profile.get("template_threshold", 0.75))
        self._interval = 1.0 / max(0.001, float(profile.get("template_scan_hz", 2.0)))
        self._set_rules(profile)
        self._last_scan = float("-inf")
        self._cached_results = []

    def _set_rules(self, profile: dict) -> None:
        templates: dict[str, list[tuple[str, object]]] = {}
        if not profile.get("enabled"):
            self._templates = {}
            return
        for rule in profile.get("guards") or ():
            key = str(rule.get("key") or "")
            items: list[tuple[str, object]] = []
            for raw_path in rule.get("template_paths") or ():
                path = Path(str(raw_path))
                if not path.is_absolute():
                    path = _PROJECT_ROOT / path
                if not path.is_file():
                    continue
                try:
                    image = self._image_loader(str(path))
                except Exception:
                    image = None
                if image is None or getattr(image, "size", 0) == 0:
                    continue
                if getattr(image, "ndim", 2) == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                items.append((str(path), image))
            if key and items:
                templates[key] = items
        self._templates = templates

    @staticmethod
    def _load_image(path: str):
        return _imread_gray(path)

    def match(self, frame, *, now: float, ts: float, frame_id: int, profile: dict) -> list[dict]:
        if not self.available or frame is None or getattr(frame, "size", 0) == 0:
            return []
        moment = float(now)
        if moment < self._last_scan - 1e-9:
            # 回放/离线时间基回退：重置节流与保持缓存，避免用未来扫描时间空窗。
            self._last_scan = float("-inf")
            self._cached_results = []
        if moment - self._last_scan < self._interval - 1e-9:
            return [dict(item, template_held=True) for item in self._cached_results]
        self._last_scan = moment
        if getattr(frame, "ndim", 2) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        results: list[dict] = []
        for rule in profile.get("guards") or ():
            key = str(rule.get("key") or "")
            for _path, template in self._templates.get(key, ()):
                th, tw = template.shape[:2]
                if th > gray.shape[0] or tw > gray.shape[1]:
                    continue
                result, _raw_full = match_template_occlusion_tolerant(
                    gray, template, self._threshold
                )
                if result is None:
                    continue
                score, (x1, y1, x2, y2), partial, visible_ratio = result
                results.append(
                    {
                        "cls": -1,
                        "name": str(rule.get("display_name") or key),
                        "score": float(score),
                        "bbox": (float(x1), float(y1), float(x2), float(y2)),
                        "cx": (float(x1) + float(x2)) * 0.5,
                        "cy": (float(y1) + float(y2)) * 0.5,
                        "w": float(tw),
                        "h": float(th),
                        "obs_ts": float(ts),
                        "frame_id": int(frame_id),
                        "bridged": False,
                        "state": "live",
                        "is_guard": True,
                        "guard_key": key,
                        "guard_priority": int(rule.get("priority", 0) or 0),
                        "source": "guard_template",
                        "template_held": False,
                        # 遮挡回退命中标记：真值表示整图 NCM 不足阈值、由可见分块拼出。
                        "template_partial": bool(partial),
                        "template_visible_ratio": round(float(visible_ratio), 3),
                    }
                )
        self._cached_results = [dict(item) for item in results]
        return results


class ActiveClearTemplateMatcher:
    """主动消除工作流按需模板匹配：懒加载灰度模板并缓存，失败静默返回 None。"""

    # 消解步骤每帧都会调用匹配：整图失败后的分块回退开销较大，未命中时短时缓存，
    # 避免“箱子消失后”每帧重复分块搜索拖慢主循环。
    PARTIAL_RETRY_INTERVAL_SEC = 0.15

    def __init__(self, *, image_loader=None) -> None:
        self._image_loader = image_loader if image_loader is not None else self._load_image
        self._templates: dict[str, object | None] = {}
        self._partial_next_at: dict[str, float] = {}
        self.last_score: float | None = None

    @staticmethod
    def _load_image(path: str):
        return _imread_gray(path)

    def clear_cache(self) -> None:
        self._templates.clear()
        self._partial_next_at.clear()

    def _template(self, template_path: str):
        key = str(template_path or "").strip()
        if not key:
            return None
        if key in self._templates:
            return self._templates[key]
        path = Path(key)
        if not path.is_absolute():
            path = _PROJECT_ROOT / path
        image = None
        if path.is_file():
            try:
                image = self._image_loader(str(path))
            except Exception:
                image = None
            if image is not None and getattr(image, "size", 0) > 0:
                if getattr(image, "ndim", 2) == 3:
                    try:
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    except cv2.error:
                        image = None
            else:
                image = None
        self._templates[key] = image
        return image

    def match(
        self,
        frame,
        template_path: str,
        *,
        threshold: float = 0.75,
    ) -> dict | None:
        self.last_score = None
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        template = self._template(template_path)
        if template is None:
            return None
        try:
            gray = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if getattr(frame, "ndim", 2) == 3
                else frame
            )
            th, tw = template.shape[:2]
            if th <= 0 or tw <= 0 or th > gray.shape[0] or tw > gray.shape[1]:
                return None
            key = str(template_path or "").strip()
            now = time.monotonic()
            allow_partial = now >= float(self._partial_next_at.get(key, 0.0) or 0.0)
            result, raw_full = match_template_occlusion_tolerant(
                gray,
                template,
                float(threshold),
                allow_partial=allow_partial,
            )
            self.last_score = raw_full
            if result is None:
                if (
                    allow_partial
                    and raw_full is not None
                    and raw_full >= float(threshold) - _OCCLUSION_FULL_MARGIN - 1e-9
                ):
                    self._partial_next_at[key] = now + float(
                        self.PARTIAL_RETRY_INTERVAL_SEC
                    )
                return None
            self._partial_next_at.pop(key, None)
            score, (x1, y1, x2, y2), partial, visible_ratio = result
            self.last_score = float(score)
            return {
                "score": float(score),
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "cx": (float(x1) + float(x2)) * 0.5,
                "cy": (float(y1) + float(y2)) * 0.5,
                "w": float(tw),
                "h": float(th),
                # 遮挡回退命中标记：角色/怪挡在目标前时整图 NCM 不够阈值，
                # 由可见分块拼出位置与置信度（partial=True）。
                "partial": bool(partial),
                "visible_ratio": round(float(visible_ratio), 3),
            }
        except cv2.error:
            return None


def frame_px_to_abs(
    cx: float,
    cy: float,
    geometry: dict | None,
    frame_shape: tuple[int, ...] | None,
) -> tuple[int, int]:
    """把采集帧像素坐标映射为 CH9329/SendInput 0~4095 绝对坐标。"""
    origin_x, origin_y = 0.0, 0.0
    frame_w = frame_h = None
    screen_w = screen_h = None
    if isinstance(geometry, dict):
        origin = geometry.get("frame_origin") or geometry.get("origin")
        if origin is not None:
            try:
                origin_x, origin_y = float(origin[0]), float(origin[1])
            except (TypeError, ValueError, IndexError):
                origin_x, origin_y = 0.0, 0.0
        frame_size = geometry.get("frame_size")
        if frame_size is not None:
            try:
                frame_w, frame_h = float(frame_size[0]), float(frame_size[1])
            except (TypeError, ValueError, IndexError):
                frame_w = frame_h = None
        screen = geometry.get("screen_size")
        if screen is not None:
            try:
                screen_w, screen_h = float(screen[0]), float(screen[1])
            except (TypeError, ValueError, IndexError):
                screen_w = screen_h = None
    if (frame_w is None or frame_h is None) and frame_shape is not None:
        try:
            frame_h = float(frame_shape[0])
            frame_w = float(frame_shape[1])
        except (TypeError, ValueError, IndexError):
            frame_w = frame_h = None
    if screen_w is None or screen_h is None:
        screen_w = frame_w if frame_w is not None else 0.0
        screen_h = frame_h if frame_h is not None else 0.0
    if screen_w <= 1.0 or screen_h <= 1.0:
        return 0, 0
    px = float(cx) + origin_x
    py = float(cy) + origin_y
    abs_x = int(round(px / (screen_w - 1.0) * 4095.0))
    abs_y = int(round(py / (screen_h - 1.0) * 4095.0))
    return max(0, min(4095, abs_x)), max(0, min(4095, abs_y))


class GuardRecognizer:
    """守卫识别适配层；配置缺失/关闭/无模板时静默降级为空操作。"""

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        template_matcher=None,
        clock=time.perf_counter,
    ) -> None:
        self._clock = clock
        self._template_matcher = template_matcher
        self.last_error = ""
        self._raw_profile: dict = default_guard_profile()
        self._profile: dict = self._raw_profile
        self._class_map: dict[str, tuple[str, int]] = {}
        self._keyword_map: list[tuple[str, str, int]] = []
        self._guard_keys: set[str] = set()
        # 同时配置 YOLO 类别/关键词与模板图片的规则：必须双确认才能作为守卫目标。
        self._dual_confirm_keys: set[str] = set()
        self._template_interval = 1.0 / max(
            0.001, float(self._profile.get("template_scan_hz", 2.0))
        )
        self._last_template_scan = float("-inf")
        self._template_cache: list[dict] = []
        try:
            if profile is not None:
                self._raw_profile = load_guard_profile(profile=profile)
            else:
                self._raw_profile = load_guard_profile(profile_path)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._raw_profile = default_guard_profile()
        if (
            self._template_matcher is None
            and self._raw_profile.get("enabled")
            and any(
                bool(rule.get("template_paths"))
                for rule in self._raw_profile.get("guards") or ()
            )
        ):
            self._template_matcher = GuardTemplateMatcher(
                self._raw_profile, clock=clock
            )
        self._apply_profile(self._raw_profile)

    @property
    def profile(self) -> dict:
        return self._profile

    @property
    def enabled(self) -> bool:
        return bool(self._profile.get("enabled"))

    @property
    def available(self) -> bool:
        return bool(self._profile.get("enabled") and self._profile.get("guards"))

    def _apply_profile(self, profile: dict) -> None:
        self._profile = profile
        self._class_map = {}
        self._guard_keys = set()
        self._dual_confirm_keys = set()
        keywords: list[tuple[str, str, int]] = []
        if profile.get("enabled"):
            for rule in profile.get("guards") or ():
                key = str(rule.get("key") or "")
                priority = int(rule.get("priority", 0) or 0)
                if not key:
                    continue
                self._guard_keys.add(key)
                has_yolo_match = bool(
                    rule.get("yolo_classes") or rule.get("match_keywords")
                )
                if has_yolo_match and bool(rule.get("template_paths")):
                    self._dual_confirm_keys.add(key)
                for value in rule.get("yolo_classes") or ():
                    name = str(value or "").strip().lower()
                    if name and (name not in self._class_map or priority > self._class_map[name][1]):
                        self._class_map[name] = (key, priority)
                for value in rule.get("match_keywords") or ():
                    keyword = str(value or "").strip().lower()
                    if keyword:
                        keywords.append((keyword, key, priority))
        keywords.sort(key=lambda item: (-len(item[0]), -item[2]))
        self._keyword_map = keywords
        self._template_interval = 1.0 / max(
            0.001, float(profile.get("template_scan_hz", 2.0))
        )
        self._last_template_scan = float("-inf")
        self._template_cache = []
        if isinstance(self._template_matcher, GuardTemplateMatcher):
            self._template_matcher.set_profile(profile)

    def reload(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
    ) -> dict:
        """热重载守卫配置；失败时保持旧配置并记录 last_error。"""
        try:
            if profile is not None:
                normalized = load_guard_profile(profile=profile)
            else:
                normalized = load_guard_profile(profile_path)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self._profile
        has_templates = bool(normalized.get("enabled")) and any(
            bool(rule.get("template_paths"))
            for rule in normalized.get("guards") or ()
        )
        if has_templates and self._template_matcher is None:
            self._template_matcher = GuardTemplateMatcher(
                normalized, clock=self._clock
            )
        self._raw_profile = normalized
        self.last_error = ""
        self._apply_profile(normalized)
        return self._profile

    def _match_meta(self, *, cls: int, name: str) -> tuple[str, int] | None:
        if not self.available:
            return None
        normalized = str(name or "").strip().lower()
        if normalized and normalized in self._class_map:
            return self._class_map[normalized]
        numeric = str(int(cls)) if isinstance(cls, int) or str(cls).lstrip("-").isdigit() else ""
        if numeric and numeric in self._class_map:
            return self._class_map[numeric]
        for keyword, key, priority in self._keyword_map:
            if keyword in normalized:
                return key, priority
        return None

    def requires_template_confirmation(self, guard_key: str) -> bool:
        """该守卫规则是否同时配置了 YOLO 匹配与模板图片（需双确认）。"""
        return str(guard_key or "") in self._dual_confirm_keys

    def match_item(self, item: dict, class_names: dict[int, str] | None = None) -> dict | None:
        """按 YOLO 类别名/关键词匹配一条检测；返回守卫元数据或 None。"""
        try:
            cls = int(item.get("cls", -1))
        except (TypeError, ValueError):
            cls = -1
        name = str(item.get("name") or "")
        if class_names and (not name or name.startswith("cls")):
            name = str(class_names.get(cls, name))
        meta = self._match_meta(cls=cls, name=name)
        if meta is None:
            return None
        return {"is_guard": True, "guard_key": meta[0], "guard_priority": meta[1]}

    def tag_item(self, item: dict, class_names: dict[int, str] | None = None) -> dict:
        meta = self.match_item(item, class_names)
        if meta:
            item.update(meta)
        return item

    def template_matches(
        self,
        frame,
        *,
        ts: float,
        frame_id: int,
        now: float | None = None,
    ) -> list[dict]:
        """可插拔模板钩子；未配置/未启用/无模板时立即返回空列表。

        模板扫描按 ``template_scan_hz`` 节流，低扫描频率的两次扫描之间返回
        ``template_held=True`` 的帧间保持副本，避免 confirm_frames 在扫描空窗被清零。
        """
        if not self.available:
            self._template_cache = []
            return []
        matcher = self._template_matcher
        if matcher is None:
            self._template_cache = []
            return []
        moment = self._clock() if now is None else float(now)
        if moment < self._last_template_scan - 1e-9:
            # 回放/离线时间基回退：不能沿用旧扫描计时。
            self._last_template_scan = float("-inf")
            self._template_cache = []
            if isinstance(matcher, GuardTemplateMatcher):
                matcher._last_scan = float("-inf")  # noqa: SLF001
                matcher._cached_results = []  # noqa: SLF001
        if moment - self._last_template_scan < self._template_interval - 1e-9:
            return [dict(item, template_held=True) for item in self._template_cache]
        self._last_template_scan = moment
        try:
            if isinstance(matcher, GuardTemplateMatcher):
                raw = matcher.match(
                    frame,
                    now=moment,
                    ts=ts,
                    frame_id=frame_id,
                    profile=self._profile,
                )
            elif callable(matcher):
                try:
                    raw = matcher(frame, self._profile, moment)
                except TypeError:
                    raw = matcher(frame)
            else:
                detect = getattr(matcher, "match", None) or getattr(matcher, "detect", None)
                if callable(detect):
                    try:
                        raw = detect(frame, profile=self._profile, now=moment)
                    except TypeError:
                        raw = detect(frame)
                else:
                    raw = []
            normalized: list[dict] = []
            for item in raw or ():
                if not isinstance(item, dict):
                    continue
                enriched = dict(item)
                enriched.setdefault("source", "guard_template")
                enriched["template_held"] = bool(enriched.get("template_held", False))
                if "obs_ts" not in enriched:
                    enriched["obs_ts"] = float(ts)
                if "frame_id" not in enriched:
                    enriched["frame_id"] = int(frame_id)
                if not enriched.get("is_guard") and str(
                    enriched.get("guard_key", "") or ""
                ) in self._guard_keys:
                    enriched["is_guard"] = True
                normalized.append(enriched)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            normalized = []
        self._template_cache = [dict(item) for item in normalized]
        return normalized

    def state(self) -> dict:
        return {
            "enabled": self.enabled,
            "rules": len(self._profile.get("guards") or ()),
            "class_names": len(self._class_map),
            "keywords": len(self._keyword_map),
            "template_available": bool(
                isinstance(self._template_matcher, GuardTemplateMatcher)
                and self._template_matcher.available
            ),
            "last_error": self.last_error,
        }
