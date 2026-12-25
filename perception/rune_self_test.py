"""T5.3 小地图符文模板检测自检：命中中心 / 扫描节流缓存 / 缺模板降级。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.rune_self_test
"""

from __future__ import annotations

import sys
import tempfile

from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perception.rune import RuneTemplateDetector, load_rune_params

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "vision_profile.json"


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def _noise(seed: int, height: int = 80, width: int = 120) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _params(template_path: str, **overrides) -> dict:
    params = {
        "enabled": True,
        "template_path": template_path,
        "threshold": 0.9,
        "scan_hz": 10.0,
    }
    params.update(overrides)
    return params


def hit_and_throttle_cache() -> str:
    crop = _noise(1)
    template = crop[20:34, 30:44].copy()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rune.png"
        cv2.imwrite(str(path), template)
        clock = _Clock()
        detector = RuneTemplateDetector(params=_params(str(path)), clock=clock)
        if not detector.available:
            raise AssertionError(f"模板应加载成功: {detector.state()}")
        center = detector.detect(crop, 0.0)
        if center is None or abs(center[0] - 37.0) > 1.0 or abs(center[1] - 27.0) > 1.0:
            raise AssertionError(f"符文中心错误: {center}")
        # 扫描间隔内必须返回缓存，否则 60Hz 主循环里 rune_pos 会闪烁。
        clock.value = 0.05
        cached = detector.detect(crop, 0.05)
        if cached != center:
            raise AssertionError(f"节流帧应返回缓存: {cached} != {center}")
        # 切图必须清缓存，否则旧图位置会被换算成新图世界坐标。
        detector.reset()
        clock.value = 0.06
        if detector.detect(_noise(2), 0.06) is not None:
            raise AssertionError("reset 后不得沿用旧命中")
        clock.value = 0.15
        missing = detector.detect(_noise(2), 0.15)
        if missing is not None:
            raise AssertionError(f"无关画面不应命中: {missing}")
        return f"center={center}, throttle cached"


def missing_template_degrades() -> str:
    missing = str(Path(tempfile.gettempdir()) / "definitely_missing_rune.png")
    detector = RuneTemplateDetector(params=_params(missing), clock=_Clock())
    if detector.available:
        raise AssertionError("缺模板不应 available")
    if "missing" not in detector.reason:
        raise AssertionError(f"降级原因错误: {detector.reason}")
    if detector.detect(_noise(3), 0.0) is not None:
        raise AssertionError("缺模板时 detect 必须返回 None")
    return f"available=False reason={detector.reason}"


def disabled_is_noop() -> str:
    detector = RuneTemplateDetector(params=_params("", enabled=False), clock=_Clock())
    if detector.available or detector.detect(_noise(4), 0.0) is not None:
        raise AssertionError("未启用时不应检测")
    return "disabled=noop"


def profile_section_optional() -> str:
    params = load_rune_params(profile={"vision": {}})
    if params["enabled"]:
        raise AssertionError("缺少 rune 段应降级为未启用")
    params = load_rune_params(_PROFILE)
    if not params["enabled"] or params["scan_hz"] <= 0:
        raise AssertionError(f"真实 vision_profile.rune 解析失败: {params}")
    return "missing section -> disabled; real profile parsed"


_TESTS = (
    ("hit_and_throttle_cache", hit_and_throttle_cache),
    ("missing_template_degrades", missing_template_degrades),
    ("disabled_is_noop", disabled_is_noop),
    ("profile_section_optional", profile_section_optional),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.3 符文检测自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)
    failures = 0
    for name, test in _TESTS:
        if args.only and name != args.only:
            continue
        try:
            print(f"[PASS] {name}: {test()}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
