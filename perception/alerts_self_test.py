"""T5.1 弹窗告警自检：测谎模板命中 / 模板缺失优雅降级 / 扫描节流。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.alerts_self_test
"""

from __future__ import annotations

import sys
import tempfile

from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket
from perception.alerts import AlertWatcher, load_alert_params

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def _params(templates: dict, **overrides) -> dict:
    params = load_alert_params(_PROFILE)
    params.update(enabled=True, scan_hz=100.0, threshold=0.9, release_scans=2, templates=templates)
    params.update(overrides)
    return params


def _noise(seed: int = 0, height: int = 120, width: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _packet() -> ObservationPacket:
    return ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)


def template_hit_and_cross_frame_hold() -> str:
    frame = _noise(1)
    template = frame[30:50, 40:100].copy()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lie_detector.png"
        cv2.imwrite(str(path), template)
        clock = _Clock()
        watcher = AlertWatcher(
            params=_params({"lie_detector": str(path)}, scan_hz=10.0), clock=clock
        )
        if not watcher.available:
            raise AssertionError("模板应加载成功")
        packet = _packet()
        hits = watcher.observe(packet, frame)
        if hits != ["lie_detector"] or "lie_detector" not in packet.alerts:
            raise AssertionError(f"命中模板未写告警: hits={hits} alerts={packet.alerts}")
        match = watcher.match_of("lie_detector")
        if match != (40, 30, 60, 20):
            raise AssertionError(f"命中位置错误: {match}")
        # 扫描间隔内的帧也必须透传活跃告警，否则「连续帧确认」会永远失败。
        clock.value = 0.05
        packet2 = _packet()
        returned = watcher.observe(packet2, frame)
        if returned != ["lie_detector"] or "lie_detector" not in packet2.alerts:
            raise AssertionError(f"节流帧丢失活跃告警: {returned} {packet2.alerts}")
        # 连续 release_scans 次未命中才释放。
        other = _noise(3)
        clock.value = 0.15
        packet3 = _packet()
        watcher.observe(packet3, other)
        if "lie_detector" not in packet3.alerts:
            raise AssertionError("首次漏匹配不应立刻清除告警")
        clock.value = 0.26
        packet4 = _packet()
        watcher.observe(packet4, other)
        if packet4.alerts:
            raise AssertionError(f"连续漏匹配后应清除告警: {packet4.alerts}")
        return "hit + throttled carry + release after 2 misses"


def negative_frame_no_alert() -> str:
    frame = _noise(2)
    template = frame[30:50, 40:100].copy()
    other = _noise(3)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lie_detector.png"
        cv2.imwrite(str(path), template)
        watcher = AlertWatcher(params=_params({"lie_detector": str(path)}), clock=_Clock())
        packet = _packet()
        hits = watcher.observe(packet, other)
        if hits or packet.alerts:
            raise AssertionError(f"无关画面不应报弹窗: {packet.alerts}")
        return "no_false_positive"


def missing_template_degrades() -> str:
    missing = str(Path(tempfile.gettempdir()) / "definitely_missing_lie_detector.png")
    watcher = AlertWatcher(params=_params({"lie_detector": missing}), clock=_Clock())
    if watcher.available or watcher.missing != ["lie_detector"]:
        raise AssertionError(f"缺模板应降级: available={watcher.available} missing={watcher.missing}")
    packet = _packet()
    if watcher.observe(packet, _noise(4)):
        raise AssertionError("降级后不应产生告警")
    return "available=False, missing=1"


def disabled_watcher_noop() -> str:
    watcher = AlertWatcher(params=_params({}, enabled=False), clock=_Clock())
    if watcher.available:
        raise AssertionError("关闭时不应加载模板")
    if watcher.observe(_packet(), _noise(5)):
        raise AssertionError("关闭时不应扫描")
    return "disabled=noop"


_TESTS = (
    ("template_hit_and_cross_frame_hold", template_hit_and_cross_frame_hold),
    ("negative_frame_no_alert", negative_frame_no_alert),
    ("missing_template_degrades", missing_template_degrades),
    ("disabled_watcher_noop", disabled_watcher_noop),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.1 弹窗告警自检")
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
