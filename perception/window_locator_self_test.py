"""采集卡全屏信号 1366×768 游戏窗口自动定位自检（纯合成图，不依赖采集卡）。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.window_locator_self_test
"""

from __future__ import annotations

import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from perception.window_locator import WindowLocator, locate_window

_SCREEN_W, _SCREEN_H = 1920, 1080
_WIN_W, _WIN_H = 1366, 768


def _game_content() -> np.ndarray:
    """低内部纹理的游戏画面：只有外边界与桌面形成强对比，避免内部产生伪边界。"""
    content = np.empty((_WIN_H, _WIN_W, 3), np.uint8)
    xs = np.linspace(0, 40, _WIN_W, dtype=np.float32)
    ys = np.linspace(0, 30, _WIN_H, dtype=np.float32)
    base = np.empty((_WIN_H, _WIN_W, 3), np.float32)
    base[..., 0] = 55 + xs[None, :]
    base[..., 1] = 145 + ys[:, None]
    base[..., 2] = 65 + (xs[None, :] * 0.5 + ys[:, None] * 0.3)
    return np.clip(base, 0, 255).astype(np.uint8)


def _synthetic_scene(
    origin: tuple[int, int], content: np.ndarray | None = None
) -> np.ndarray:
    """蓝色桌面 + 任务栏 + 指定位置嵌入 1366×768 游戏窗口。"""
    frame = np.empty((_SCREEN_H, _SCREEN_W, 3), np.uint8)
    xs = np.linspace(0, 60, _SCREEN_W, dtype=np.float32)
    ys = np.linspace(0, 35, _SCREEN_H, dtype=np.float32)
    frame[..., 0] = np.clip(200 - ys[:, None], 0, 255).astype(np.uint8)
    frame[..., 1] = np.clip(110 + xs[None, :] * 0.2, 0, 255).astype(np.uint8)
    frame[..., 2] = 35
    frame[_SCREEN_H - 40 :, :] = (190, 80, 20)  # 任务栏
    x, y = origin
    frame[y : y + _WIN_H, x : x + _WIN_W] = (
        content if content is not None else _game_content()
    )
    return frame


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def locate_exact_positions() -> str:
    """任意窗口原点都应被像素级定位；配置的兜底静态 ROI 不再限制位置。"""
    content = _game_content()
    for origin in ((277, 167), (281, 128), (100, 50), (450, 240)):
        frame = _synthetic_scene(origin, content)
        match = locate_window(frame, _WIN_W, _WIN_H)
        if match is None:
            raise AssertionError(f"origin={origin} 未定位到窗口")
        rect = tuple(int(v) for v in match["rect"])
        if rect != (origin[0], origin[1], _WIN_W, _WIN_H):
            raise AssertionError(f"origin={origin} 定位结果错误: {rect}")
        if match["score"] < 0.55 or match["min_peak"] < 0.08:
            raise AssertionError(f"origin={origin} 置信度异常: {match}")
    return "4 个窗口位置均像素级命中"


def reject_flat_and_noise() -> str:
    """纯色桌面/随机噪声不能误锁成窗口（否则方案 A 会锁到错误 origin）。"""
    flat = np.full((_SCREEN_H, _SCREEN_W, 3), 120, np.uint8)
    if locate_window(flat, _WIN_W, _WIN_H) is not None:
        raise AssertionError("纯色帧不应定位到窗口")
    rng = np.random.default_rng(20261218)
    noise = rng.integers(0, 256, (_SCREEN_H, _SCREEN_W, 3), dtype=np.uint8)
    if locate_window(noise, _WIN_W, _WIN_H) is not None:
        raise AssertionError("随机噪声帧不应定位到窗口")
    return "纯色与随机噪声均正确拒绝"


def state_machine_lock_and_relock() -> str:
    """未锁 → 两次一致确认锁定 → 窗口移动后失锁并在新位置重锁。"""
    clock = _Clock()
    locator = WindowLocator(_WIN_W, _WIN_H, clock=clock)
    content = _game_content()
    frame_a = _synthetic_scene((281, 128), content)
    frame_b = _synthetic_scene((100, 200), content)

    first = locator.update(frame_a)
    if first["locked"] or first["just_locked"]:
        raise AssertionError(f"单帧不应直接锁定: {first}")
    clock.now += 0.2
    second = locator.update(frame_a)
    if not second["locked"] or not second["just_locked"]:
        raise AssertionError(f"两次一致确认后应锁定: {second}")
    if locator.rect != (281, 128, _WIN_W, _WIN_H):
        raise AssertionError(f"锁定位置错误: {locator.rect}")

    # 窗口移动到新位置：校验连续失败 lost_confirm 次后失锁。
    lost = None
    for _ in range(4):
        clock.now += 0.5
        lost = locator.update(frame_b)
        if lost["just_lost"]:
            break
    if lost is None or not lost["just_lost"] or lost["locked"]:
        raise AssertionError(f"窗口移动后未触发失锁重搜: {lost}")
    if lost["lost_events"] != 1:
        raise AssertionError(f"失锁事件计数错误: {lost}")

    # 新位置需要两次一致确认才重新锁定。
    clock.now += 0.2
    pending = locator.update(frame_b)
    if pending["locked"]:
        raise AssertionError(f"重新定位单帧不应立即锁定: {pending}")
    clock.now += 0.2
    relocked = locator.update(frame_b)
    if not relocked["locked"] or not relocked["just_locked"]:
        raise AssertionError(f"新位置未成功重锁: {relocked}")
    if locator.rect != (100, 200, _WIN_W, _WIN_H):
        raise AssertionError(f"重锁位置错误: {locator.rect}")
    return "确认锁定 → 移动失锁 → 新位置重锁"


_TESTS = (
    ("locate_exact_positions", locate_exact_positions),
    ("reject_flat_and_noise", reject_flat_and_noise),
    ("state_machine_lock_and_relock", state_machine_lock_and_relock),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="游戏窗口自动定位自检")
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
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
