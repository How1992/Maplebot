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

from guard_profile import default_guard_profile, load_guard_profile

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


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
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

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
                try:
                    matched = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
                except cv2.error:
                    continue
                if matched.size == 0:
                    continue
                _, score, _, location = cv2.minMaxLoc(matched)
                score = float(score)
                if score < self._threshold:
                    continue
                x1 = float(location[0])
                y1 = float(location[1])
                x2 = x1 + float(tw)
                y2 = y1 + float(th)
                results.append(
                    {
                        "cls": -1,
                        "name": str(rule.get("display_name") or key),
                        "score": score,
                        "bbox": (x1, y1, x2, y2),
                        "cx": (x1 + x2) * 0.5,
                        "cy": (y1 + y2) * 0.5,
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
                    }
                )
        self._cached_results = [dict(item) for item in results]
        return results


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
        keywords: list[tuple[str, str, int]] = []
        if profile.get("enabled"):
            for rule in profile.get("guards") or ():
                key = str(rule.get("key") or "")
                priority = int(rule.get("priority", 0) or 0)
                if not key:
                    continue
                self._guard_keys.add(key)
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
