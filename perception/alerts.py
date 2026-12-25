"""第 1 层轻量弹窗告警（T5.1）：测谎弹窗 / 掉线框模板匹配。

- 只在低频率（``scan_hz``，默认 2Hz）对整帧灰度图做 ``TM_CCOEFF_NORMED``，
  匹配分数超过阈值就把告警名追加进 ``ObservationPacket.alerts``；
- **跨帧保持**：新 packet 每帧都是空的，本模块把「当前活跃告警」每帧写回，
  否则 2Hz 扫描帧之间会被下游误判为告警消失，连续帧确认永远无法成立；
  告警需连续 ``release_scans`` 次未命中才释放，防单次漏匹配抖动；
- 模板文件缺失是**预期降级**：``available=False``、不报错、不阻塞感知主链，
  Safety 只看 ``alerts``，没有模板就等于没有该类告警；
- 模板路径相对工程根目录，由 ``config/safety_profile.json`` 的 ``alerts.templates`` 配置；
  用户截一张弹窗截图丢进 ``config/templates/`` 即可启用，无需改代码。
"""

from __future__ import annotations

import json
import time

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from contracts import ObservationPacket

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_PATH = _PROJECT_ROOT / "config" / "safety_profile.json"

_REQUIRED_KEYS = ("enabled", "scan_hz", "threshold", "templates")


def load_alert_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``safety_profile.alerts`` 段；缺字段直接报错。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("alerts")
    if not isinstance(section, dict):
        raise ValueError("safety_profile 缺少 alerts 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"safety_profile.alerts 缺少字段: {missing}")
    params = dict(section)
    params["scan_hz"] = float(params["scan_hz"])
    if params["scan_hz"] <= 0:
        raise ValueError("alerts.scan_hz 必须为正")
    return params


class AlertWatcher:
    """弹窗模板匹配器；无模板时静默降级。"""

    def __init__(
        self,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        loader: Callable[[str], np.ndarray | None] | None = None,
    ) -> None:
        self._params = dict(params) if params is not None else load_alert_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"alerts 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._interval = 1.0 / float(self._params["scan_hz"])
        self._threshold = float(self._params["threshold"])
        self._release_scans = max(1, int(self._params.get("release_scans", 2)))
        self._clock = clock
        self._loader = loader if loader is not None else self._load_image
        self._last_scan = float("-inf")
        self._templates: dict[str, np.ndarray] = {}
        self._active: set[str] = set()
        self._miss: dict[str, int] = {}
        self.missing: list[str] = []
        self.last_scores: dict[str, float] = {}
        # 最近一次命中框 (x, y, w, h)：测谎完成弹窗需要据此算「确认」按钮的点击坐标。
        self.last_matches: dict[str, tuple[int, int, int, int]] = {}
        self.last_error = ""
        if self._enabled:
            self._load_templates()

    # ---- 只读状态 -------------------------------------------------------

    @property
    def available(self) -> bool:
        return bool(self._templates)

    @property
    def templates(self) -> tuple[str, ...]:
        return tuple(sorted(self._templates))

    def state(self) -> dict:
        return {
            "enabled": self._enabled,
            "available": self.available,
            "templates": self.templates,
            "missing": tuple(self.missing),
            "scores": dict(self.last_scores),
            "matches": dict(self.last_matches),
            "active": tuple(sorted(self._active)),
        }

    def match_of(self, name: str) -> tuple[int, int, int, int] | None:
        """返回指定模板最近一次命中的 (x, y, w, h)，未命中返回 None。"""
        return self.last_matches.get(str(name))

    # ---- 视觉线程入口 ---------------------------------------------------

    def observe(self, packet: ObservationPacket, frame) -> list[str]:
        """每帧调用：节流扫描，但**每帧都把当前活跃告警写回 packet.alerts**。

        2Hz 扫描帧之间如果清空 alerts，下游（Safety/ReconnectGuard）会把
        「扫描间隔」误判成「告警消失」，连续帧确认永远无法成立。
        告警需要连续 ``release_scans`` 次扫描未命中才释放，防单次漏匹配抖动。
        """
        if not self._enabled or not self._templates:
            return []
        if frame is None or getattr(frame, "size", 0) == 0:
            self._write_alerts(packet)
            return sorted(self._active)
        now = self._clock()
        if now - self._last_scan < self._interval:
            # 扫描间隔内也要把活跃告警写回，否则下游会把采样间隔当成「告警消失」。
            self._write_alerts(packet)
            return sorted(self._active)
        self._last_scan = now
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        for name, template in self._templates.items():
            if template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
                continue
            try:
                result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            except cv2.error as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                continue
            if result.size:
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                score = float(max_val)
            else:
                score = 0.0
                max_loc = (0, 0)
            self.last_scores[name] = score
            if score >= self._threshold:
                self._active.add(name)
                self._miss[name] = 0
                # max_loc 是左上角；下游据此加按钮偏移后点击。
                self.last_matches[name] = (
                    int(max_loc[0]),
                    int(max_loc[1]),
                    int(template.shape[1]),
                    int(template.shape[0]),
                )
            else:
                misses = self._miss.get(name, 0) + 1
                if misses >= self._release_scans:
                    self._active.discard(name)
                    self._miss[name] = 0
                else:
                    self._miss[name] = misses
        self._write_alerts(packet)
        return sorted(self._active)

    def _write_alerts(self, packet: ObservationPacket) -> None:
        for name in sorted(self._active):
            if name not in packet.alerts:
                packet.alerts.append(name)

    # ---- 模板加载 -------------------------------------------------------

    def _load_templates(self) -> None:
        for name, raw_path in dict(self._params["templates"]).items():
            path = Path(str(raw_path))
            if not path.is_absolute():
                path = _PROJECT_ROOT / path
            if not path.is_file():
                self.missing.append(str(name))
                continue
            try:
                image = self._loader(str(path))
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.missing.append(str(name))
                continue
            if image is None or getattr(image, "size", 0) == 0:
                self.missing.append(str(name))
                continue
            self._templates[str(name)] = self._to_gray(image)

    @staticmethod
    def _load_image(path: str) -> np.ndarray | None:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
