"""第 1 层小地图符文标记检测（T5.3）：模板匹配 → 视口局部坐标。

- 只在**小地图内画布裁剪**里匹配符文图标模板，输出视口局部 ``(cx, cy)``；
  ``MinimapAdapter`` 负责加卷轴 offset 并换算成世界坐标写入 ``packet.rune_pos``；
- 低频扫描（``scan_hz``，默认 4Hz），扫描间隔内返回上一次结果，
  避免 60Hz 主循环里 `rune_pos` 闪烁导致 Event 的连续帧确认失败；
- 模板缺失 / 未启用是**预期降级**：``available=False``、``detect()`` 恒 None，
  不抛异常、不阻塞小地图定位主链。
"""

from __future__ import annotations

import json
import time

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_PATH = _PROJECT_ROOT / "config" / "vision_profile.json"

_DEFAULT_PARAMS = {
    "enabled": False,
    "template_path": "",
    "threshold": 0.8,
    "scan_hz": 4.0,
}


def load_rune_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``vision_profile.rune`` 段；缺失段按「未启用」降级，不抛异常。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        try:
            profile = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return dict(_DEFAULT_PARAMS)
    section = profile.get("rune")
    if not isinstance(section, dict):
        return dict(_DEFAULT_PARAMS)
    params = dict(_DEFAULT_PARAMS)
    params.update(section)
    params["enabled"] = bool(params["enabled"])
    params["threshold"] = float(params["threshold"])
    params["scan_hz"] = float(params["scan_hz"])
    if params["scan_hz"] <= 0:
        raise ValueError("rune.scan_hz 必须为正")
    return params


class RuneTemplateDetector:
    """小地图符文模板匹配器；无模板时静默降级。"""

    def __init__(
        self,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        loader: Callable[[str], np.ndarray | None] | None = None,
    ) -> None:
        self._params = dict(params) if params is not None else load_rune_params(profile_path)
        self._enabled = bool(self._params["enabled"])
        self._threshold = float(self._params["threshold"])
        self._clock = clock
        self._interval = 1.0 / max(0.001, float(self._params["scan_hz"]))
        self._loader = loader if loader is not None else self._load_image
        self._template: np.ndarray | None = None
        self._last_scan = float("-inf")
        self._last: tuple[float, float] | None = None
        self.last_score = 0.0
        self.last_error = ""
        self.reason = "disabled"
        if self._enabled:
            self._load_template()

    # ---- 只读状态 -------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._template is not None

    def state(self) -> dict:
        return {
            "enabled": self._enabled,
            "available": self.available,
            "reason": self.reason,
            "score": self.last_score,
        }

    def reset(self) -> None:
        """切图：丢弃缓存命中，避免用旧图位置换算新图世界坐标。"""
        self._last = None
        self._last_scan = float("-inf")
        self.last_score = 0.0

    # ---- 视觉线程入口 ---------------------------------------------------

    def detect(self, crop, now: float | None = None) -> tuple[float, float] | None:
        """在视口裁剪里找符文中心；扫描间隔内返回缓存结果。"""
        if self._template is None or crop is None or getattr(crop, "size", 0) == 0:
            return None
        moment = self._clock() if now is None else float(now)
        if moment - self._last_scan < self._interval:
            return self._last
        self._last_scan = moment
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        template = self._template
        if template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
            self._last = None
            return None
        try:
            result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        except cv2.error as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._last = None
            return None
        if result.size == 0:
            self._last = None
            return None
        _, score, _, location = cv2.minMaxLoc(result)
        self.last_score = float(score)
        if score < self._threshold:
            self._last = None
            return None
        height, width = template.shape[:2]
        self._last = (float(location[0]) + width * 0.5, float(location[1]) + height * 0.5)
        return self._last

    # ---- 模板加载 -------------------------------------------------------

    def _load_template(self) -> None:
        raw_path = str(self._params.get("template_path") or "")
        if not raw_path:
            self.reason = "no_template_path"
            return
        path = Path(raw_path)
        if not path.is_absolute():
            path = _PROJECT_ROOT / path
        if not path.is_file():
            self.reason = f"template_missing:{path.name}"
            return
        try:
            image = self._loader(str(path))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.reason = "template_load_error"
            return
        if image is None or getattr(image, "size", 0) == 0:
            self.reason = "template_empty"
            return
        self._template = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.reason = "ready"

    @staticmethod
    def _load_image(path: str) -> np.ndarray | None:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
