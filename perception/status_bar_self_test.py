"""T5.1 状态栏读取器自检：HSV 填充率 / 遮挡降级 / 死亡区分 / OCR 交叉校验。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.status_bar_self_test

不依赖游戏实机：全部用合成 BGR 帧，颜色与默认 HSV 门限一致。
"""

from __future__ import annotations

import sys
import time

from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket
from perception.status_bar import StatusBarReader, load_status_bar_params

_PROFILE = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"
_WIDTH = 400
_HEIGHT = 300
_HP_COLOR = (0, 0, 255)  # BGR 纯红
_MP_COLOR = (255, 0, 0)  # BGR 纯蓝
_HP_RECT = (20, 240, 200, 12)
_MP_RECT = (20, 258, 200, 12)


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def _params(**overrides) -> dict:
    profile = load_status_bar_params(_PROFILE)
    profile.update(
        roi=None,
        hp_bar=[0.05, 0.8, 0.5, 0.04],
        mp_bar=[0.05, 0.86, 0.5, 0.04],
        exp_bar=None,
        scan_hz=10.0,
        ocr_enabled=False,
    )
    profile.update(overrides)
    return profile


def _frame() -> np.ndarray:
    return np.full((_HEIGHT, _WIDTH, 3), 30, np.uint8)


def _draw_bar(frame, rect, pct: float, color) -> None:
    x, y, w, h = rect
    filled = int(round(w * max(0.0, min(100.0, pct)) / 100.0))
    if filled > 0:
        frame[y : y + h, x : x + filled] = color


def _packet() -> ObservationPacket:
    return ObservationPacket(ts=0.0, raw_wx=None, raw_wy=None)


def hsv_fill_ratio() -> str:
    frame = _frame()
    _draw_bar(frame, _HP_RECT, 50.0, _HP_COLOR)
    _draw_bar(frame, _MP_RECT, 25.0, _MP_COLOR)
    bar = StatusBarReader(params=_params(), clock=_Clock()).read(frame, 0.0)
    if not bar.available or bar.occluded:
        raise AssertionError(f"可见状态栏应 available 且不 occluded: {bar}")
    if abs((bar.hp_pct or 0.0) - 50.0) > 0.5:
        raise AssertionError(f"HP 填充率错误: {bar.hp_pct}")
    if abs((bar.mp_pct or 0.0) - 25.0) > 0.5:
        raise AssertionError(f"MP 填充率错误: {bar.mp_pct}")
    if bar.source != "hsv":
        raise AssertionError(f"source 应为 hsv: {bar.source}")
    return f"hp={bar.hp_pct:.1f}% mp={bar.mp_pct:.1f}%"


def occlusion_after_seen() -> str:
    reader = StatusBarReader(params=_params(), clock=_Clock())
    frame = _frame()
    _draw_bar(frame, _HP_RECT, 80.0, _HP_COLOR)
    _draw_bar(frame, _MP_RECT, 80.0, _MP_COLOR)
    reader.read(frame, 0.0)
    bar = reader.read(_frame(), 0.1)
    if not bar.occluded or bar.available:
        raise AssertionError(f"两条同时消失应判遮挡: {bar}")
    if bar.hp_pct is not None or bar.mp_pct is not None:
        raise AssertionError(f"遮挡时不应给出百分比: {bar}")
    return "occluded=True, pct=None"


def hp_zero_is_not_occlusion() -> str:
    reader = StatusBarReader(params=_params(), clock=_Clock())
    frame = _frame()
    _draw_bar(frame, _MP_RECT, 30.0, _MP_COLOR)
    bar = reader.read(frame, 0.0)
    if bar.occluded:
        raise AssertionError(f"HP 空、MP 有色应判 HP=0（死亡），不是遮挡: {bar}")
    if bar.hp_pct != 0.0 or abs((bar.mp_pct or 0.0) - 30.0) > 0.5:
        raise AssertionError(f"HP=0 / MP 读数错误: {bar}")
    return "hp=0.0, mp=30.0"


def never_seen_degrades() -> str:
    params = _params(hp_bar=None, mp_bar=None, roi=None)
    reader = StatusBarReader(params=params, clock=_Clock())
    packet = _packet()
    reader.observe(packet, _frame())
    bar = packet.status_bar
    if bar is None:
        raise AssertionError("节流/降级也必须写 packet.status_bar")
    if bar.available or bar.occluded:
        raise AssertionError(f"从未读到颜色条应静默降级: {bar}")
    return "available=False, occluded=False"


def auto_detect_bottom_band() -> str:
    params = _params(hp_bar=None, mp_bar=None, roi=None, auto_band=[0.7, 1.0])
    frame = _frame()
    _draw_bar(frame, _HP_RECT, 100.0, _HP_COLOR)
    _draw_bar(frame, _MP_RECT, 100.0, _MP_COLOR)
    bar = StatusBarReader(params=params, clock=_Clock()).read(frame, 0.0)
    if not bar.available:
        raise AssertionError(f"自动探测应找到底部血蓝条: {bar}")
    if (bar.hp_pct or 0.0) < 95.0 or (bar.mp_pct or 0.0) < 95.0:
        raise AssertionError(f"满条自动探测读数异常: {bar}")
    return f"hp={bar.hp_pct:.0f}% mp={bar.mp_pct:.0f}%"


def throttle_keeps_last_reading() -> str:
    clock = _Clock()
    reader = StatusBarReader(params=_params(), clock=clock)
    frame50 = _frame()
    _draw_bar(frame50, _HP_RECT, 50.0, _HP_COLOR)
    _draw_bar(frame50, _MP_RECT, 50.0, _MP_COLOR)
    first = _packet()
    reader.observe(first, frame50)
    frame100 = _frame()
    _draw_bar(frame100, _HP_RECT, 100.0, _HP_COLOR)
    _draw_bar(frame100, _MP_RECT, 100.0, _MP_COLOR)
    clock.value = 0.05
    second = _packet()
    reader.observe(second, frame100)
    clock.value = 0.2
    third = _packet()
    reader.observe(third, frame100)
    if abs((second.status_bar.hp_pct or 0.0) - 50.0) > 0.5:
        raise AssertionError(f"节流帧应沿用上一次读数: {second.status_bar}")
    if abs((third.status_bar.hp_pct or 0.0) - 100.0) > 0.5:
        raise AssertionError(f"节流到期应刷新读数: {third.status_bar}")
    return "throttled=50%, refreshed=100%"


def ocr_cross_check_and_jump_reject() -> str:
    clock = _Clock()
    calls = {"exp": 12345, "hp_int": 400}
    params = _params(ocr_enabled=True, ocr_hz=100.0, ocr_max_deviation_pct=15.0, exp_max_jump=1000)

    def fake_ocr(frame):
        return {"hp_int": calls["hp_int"], "hp_max": 1000, "exp_int": calls["exp"]}

    reader = StatusBarReader(params=params, ocr_reader=fake_ocr, clock=clock)
    reader.start()
    try:
        frame = _frame()
        _draw_bar(frame, _HP_RECT, 50.0, _HP_COLOR)
        _draw_bar(frame, _MP_RECT, 50.0, _MP_COLOR)
        clock.value = 0.0
        reader.observe(_packet(), frame)
        time.sleep(0.08)
        clock.value = 0.2
        bar = reader.read(frame, 0.2)
        if abs((bar.hp_pct or 0.0) - 40.0) > 0.1 or bar.source != "hsv+ocr":
            raise AssertionError(f"OCR 精确值应在偏差内覆盖 HSV: {bar}")
        if bar.exp_int != 12345:
            raise AssertionError(f"EXP 整数读取错误: {bar.exp_int}")

        # 偏差过大（90% vs HSV 50%）必须丢弃 OCR，保留 HSV。
        calls["hp_int"] = 900
        calls["exp"] = 999999  # 同时触发 EXP 跳变剔除，应保留上一次有效值
        clock.value = 0.4
        reader.observe(_packet(), frame)
        time.sleep(0.08)
        clock.value = 0.6
        bar = reader.read(frame, 0.6)
        if abs((bar.hp_pct or 0.0) - 50.0) > 0.5:
            raise AssertionError(f"OCR 偏差过大仍被采信: {bar}")
        if bar.exp_int != 12345:
            raise AssertionError(f"EXP 跳变未保留上次有效值: {bar.exp_int}")
        return "ocr=40% adopted, anomaly rejected, exp kept"
    finally:
        reader.stop()


def status_bar_ocr_parse() -> str:
    """状态栏 OCR 文本解析：精确 EXP 整数与常见数字形近字纠正。"""
    from perception.status_bar_ocr import parse_status_bar_text

    raw = (
        [
            [[[0, 0], [1, 0], [1, 1], [0, 1]], "HP[209/690] ", 0.99],
            [[[0, 0], [1, 0], [1, 1], [0, 1]], "MP[1059/2260] ", 0.98],
            [[[0, 0], [1, 0], [1, 1], [0, 1]], "EXP 174555[61.13%]", 0.96],
        ],
        [0.1, 0.2, 0.3],
    )
    values = parse_status_bar_text(raw)
    if values != {
        "exp_int": 174555,
        "hp_int": 209,
        "hp_max": 690,
        "mp_int": 1059,
        "mp_max": 2260,
    }:
        raise AssertionError(f"状态栏 OCR 解析错误: {values}")
    # RapidOCR 2x 放大时会把 EXP 误认成 EXR、数字 5 误认成 S，仍应纠正出精确值
    fuzzy = [[[[0, 0], [1, 0], [1, 1], [0, 1]], "EXR 17455S[61.13%]", 0.95]]
    fz = parse_status_bar_text(fuzzy)
    if not fz or fz.get("exp_int") != 174555:
        raise AssertionError(f"EXP 形近字纠正失败: {fz}")
    return "exp=174555 hp=209/690 mp=1059/2260（含形近字纠正）"


def exp_yellow_green_bar() -> str:
    """新客户端 EXP 条是黄绿渐变（OpenCV Hue≈31~33），不能因阈值偏绿读成 0%。"""
    exp_rect = (200, 240, 120, 12)
    params = _params(
        hp_bar=None,
        mp_bar=None,
        exp_bar=[0.5, 0.8, 0.3, 0.04],
    )
    frame = _frame()
    frame[exp_rect[1] : exp_rect[1] + exp_rect[3], exp_rect[0] : exp_rect[0] + exp_rect[2]] = (
        200,
        200,
        200,
    )
    _draw_bar(frame, exp_rect, 60.0, (0, 238, 222))  # 实测客户端 EXP 填充色（BGR）
    bar = StatusBarReader(params=params, clock=_Clock()).read(frame, 0.0)
    if bar.exp_pct is None or abs(bar.exp_pct - 60.0) > 2.0:
        raise AssertionError(f"黄绿 EXP 条读数错误: {bar}")
    return f"exp={bar.exp_pct:.1f}%"


def missing_mp_geometry_is_none_not_zero() -> str:
    params = _params(mp_bar=None, roi=None)
    frame = _frame()
    _draw_bar(frame, _HP_RECT, 80.0, _HP_COLOR)
    bar = StatusBarReader(params=params, clock=_Clock()).read(frame, 0.0)
    if abs((bar.hp_pct or 0.0) - 80.0) > 0.5:
        raise AssertionError(f"HP 读数错误: {bar}")
    if bar.mp_pct is not None:
        raise AssertionError(f"MP 几何未知时不得误读为 0: {bar}")
    return "hp=80.0, mp=None"


def relative_layout_side_by_side() -> str:
    """同一行 HP/MP/EXP 相对布局：按当帧画面定位，不依赖标定矩形。"""
    params = _params(hp_bar=None, mp_bar=None, exp_bar=None, roi=[0.0, 0.8, 1.0, 0.2])
    frame = _frame()
    bars = (
        ((40, 260, 90, 12), 100.0, _HP_COLOR),
        ((136, 260, 90, 12), 50.0, _MP_COLOR),
        ((232, 260, 90, 12), 25.0, (0, 255, 0)),
    )
    for rect, pct, color in bars:
        x, y, w, h = rect
        frame[y : y + h, x : x + w] = (200, 200, 200)  # 空条是亮灰色，和真实 HUD 一致
        _draw_bar(frame, rect, pct, color)
    reader = StatusBarReader(params=params, clock=_Clock())
    bar = reader.read(frame, 0.0)
    state = reader.state()
    if state.get("layout") != "relative":
        raise AssertionError(f"应走相对布局探测: {state.get('layout')} rects={state.get('rects')}")
    for name, value, expected in (
        ("hp", bar.hp_pct, 100.0),
        ("mp", bar.mp_pct, 50.0),
        ("exp", bar.exp_pct, 25.0),
    ):
        if value is None or abs(value - expected) > 2.0:
            raise AssertionError(f"{name} 读数错误: {value} != {expected}")
    return f"hp={bar.hp_pct:.0f}% mp={bar.mp_pct:.0f}% exp={bar.exp_pct:.0f}%"


def auto_pair_rejects_unrelated_bars() -> str:
    params = _params(hp_bar=None, mp_bar=None, roi=None, auto_band=[0.2, 1.0])
    frame = _frame()
    # 相距很远的红/蓝横条：不能当成成对血蓝条。
    _draw_bar(frame, (20, 80, 200, 12), 100.0, _HP_COLOR)
    _draw_bar(frame, (20, 270, 200, 12), 100.0, _MP_COLOR)
    packet = _packet()
    StatusBarReader(params=params, clock=_Clock()).observe(packet, frame)
    if packet.status_bar is None or packet.status_bar.available:
        raise AssertionError(f"不相邻的红蓝条必须拒绝自动探测: {packet.status_bar}")
    return "pair_rejected"


def auto_hp_zero_after_calibration() -> str:
    params = _params(hp_bar=None, mp_bar=None, roi=None, auto_band=[0.7, 1.0])
    reader = StatusBarReader(params=params, clock=_Clock())
    full = _frame()
    _draw_bar(full, _HP_RECT, 100.0, _HP_COLOR)
    _draw_bar(full, _MP_RECT, 100.0, _MP_COLOR)
    first = reader.read(full, 0.0)
    if not first.available:
        raise AssertionError(f"首次自动探测失败: {first}")
    dead = _frame()
    _draw_bar(dead, _MP_RECT, 30.0, _MP_COLOR)
    bar = reader.read(dead, 0.1)
    if bar.occluded or bar.hp_pct != 0.0 or abs((bar.mp_pct or 0.0) - 30.0) > 0.5:
        raise AssertionError(f"自动模式 HP=0 应复用几何而非判遮挡: {bar}")
    return "hp=0.0, mp=30.0 (auto cached geometry)"


def ocr_exp_digit_insertion_reject() -> str:
    """EXP OCR 多位误读（532325→5598685）应按误读丢弃，保留上一次有效值。"""
    params = _params(ocr_enabled=True, exp_max_jump=100000000)
    reader = StatusBarReader(params=params, clock=_Clock())
    first = reader._validate_ocr({"exp_int": 532325})  # noqa: SLF001
    if not first or first.get("exp_int") != 532325:
        raise AssertionError(f"首个有效 EXP 应接受: {first}")
    spike = reader._validate_ocr({"exp_int": 5598685})  # noqa: SLF001
    if not spike or spike.get("exp_int") != 532325:
        raise AssertionError(f"多位误读应保留上次有效值: {spike}")
    normal = reader._validate_ocr({"exp_int": 534000})  # noqa: SLF001
    if not normal or normal.get("exp_int") != 534000:
        raise AssertionError(f"正常增长应接受: {normal}")
    return "exp digit-insertion rejected, last valid kept"


_TESTS = (
    ("hsv_fill_ratio", hsv_fill_ratio),
    ("occlusion_after_seen", occlusion_after_seen),
    ("hp_zero_is_not_occlusion", hp_zero_is_not_occlusion),
    ("never_seen_degrades", never_seen_degrades),
    ("auto_detect_bottom_band", auto_detect_bottom_band),
    ("relative_layout_side_by_side", relative_layout_side_by_side),
    ("status_bar_ocr_parse", status_bar_ocr_parse),
    ("exp_yellow_green_bar", exp_yellow_green_bar),
    ("missing_mp_geometry_is_none_not_zero", missing_mp_geometry_is_none_not_zero),
    ("auto_pair_rejects_unrelated_bars", auto_pair_rejects_unrelated_bars),
    ("auto_hp_zero_after_calibration", auto_hp_zero_after_calibration),
    ("throttle_keeps_last_reading", throttle_keeps_last_reading),
    ("ocr_cross_check_and_jump_reject", ocr_cross_check_and_jump_reject),
    ("ocr_exp_digit_insertion_reject", ocr_exp_digit_insertion_reject),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T5.1 状态栏读取器自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)
    failures = 0
    for name, test in _TESTS:
        if args.only and name != args.only:
            continue
        try:
            detail = test()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
