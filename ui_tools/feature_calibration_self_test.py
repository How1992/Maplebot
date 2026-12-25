"""人物特征标定自检：多边形校验 / 裁到外接框的资产 / profile 口径 / vendor 加载 / 四步 UI。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.feature_calibration_self_test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui_tools.feature_calibration import (
    FACING_LEFT,
    FACING_RIGHT,
    FeatureSpec,
    build_feature_assets,
    build_feature_profile,
    save_player_calibration,
    validate_feature_spec,
    verify_feature_set,
)
from ui_tools.nametag_calibration import SINGLE_VERSION, CropBox


def _frame(width: int = 1366, height: int = 768) -> np.ndarray:
    """深色背景 + 有纹理的「人物」+ 脚下的名牌（名牌顶边 y=366，脚底 y=364）。"""
    frame = np.full((height, width, 3), (30, 36, 44), np.uint8)
    y, x, h, w = 300, 640, 64, 40
    rng = np.random.default_rng(7)
    frame[y : y + h, x : x + w] = rng.integers(60, 220, size=(h, w, 3), dtype=np.uint8)
    frame[y + 8 : y + 20, x + 10 : x + 30] = (240, 230, 210)  # 脸部高光
    tag_y, tag_x = 366, 640
    frame[tag_y : tag_y + 16, tag_x : tag_x + 120] = (18, 20, 24)
    for index in range(6):
        left = tag_x + 6 + index * 19
        frame[tag_y + 4 : tag_y + 12, left : left + 12] = (235, 240, 245)
        frame[tag_y + 6 : tag_y + 10, left + 3 : left + 6] = (18, 20, 24)
    return frame


def _name_box() -> CropBox:
    return CropBox(640, 366, 120, 16)


def _feet() -> tuple[int, int]:
    return (660, 364)


def _spec(facing: str = FACING_RIGHT) -> FeatureSpec:
    return FeatureSpec(
        body=CropBox(640, 300, 40, 64),
        polygon=((648, 306), (672, 306), (672, 356), (648, 356)),
        facing=facing,
    )


# 多边形外接框（身体局部坐标 → 特征局部坐标）：x=8,y=6,w=25,h=51
_FEATURE_SIZE = (25, 51)


def rejects_bad_specs() -> str:
    frame = _frame()
    cases = [
        (None, "还没有框选人物"),
        (FeatureSpec(body=CropBox(640, 300, 4, 4), polygon=((641, 301), (643, 301), (643, 303)), facing="right"), "太小"),
        (FeatureSpec(body=CropBox(640, 300, 40, 64), polygon=((648, 306), (650, 306)), facing="right"), "至少 3 个顶点"),
        (FeatureSpec(body=CropBox(640, 300, 40, 64), polygon=((648, 306), (672, 306), (900, 356)), facing="right"), "超出身体框"),
        (
            FeatureSpec(
                body=CropBox(640, 300, 40, 64),
                polygon=((648, 306), (672, 356), (672, 306), (648, 356)),
                facing="right",
            ),
            "自相交",
        ),
    ]
    for spec, expect in cases:
        problems = validate_feature_spec(frame, spec)
        if not problems:
            raise AssertionError(f"{expect} 应被拒绝")
        if not any(expect in problem for problem in problems):
            raise AssertionError(f"拒绝原因应是「{expect}」: {problems}")
    # 纯色身体
    flat = np.full((768, 1366, 3), 40, np.uint8)
    problems = validate_feature_spec(flat, _spec())
    if not any("平坦" in problem for problem in problems):
        raise AssertionError(f"纯色区应判纹理不足: {problems}")
    return "空/过小/顶点不足/越界/自相交/纯色全部拒绝"


def accepts_good_spec() -> str:
    problems = validate_feature_spec(_frame(), _spec())
    if problems:
        raise AssertionError(f"合法特征不应报错: {problems}")
    return "40×64 身体 + 4 顶点多边形通过"


def assets_crop_and_mask() -> str:
    """源码口径：特征图 = 多边形外接框裁出来的小图，不是整身挖空。"""
    frame = _frame()
    assets = build_feature_assets(frame, _spec(FACING_RIGHT))
    names = set(assets)
    for expected in (
        "player_body.png",
        "player_feature_right.png",
        "player_feature_left.png",
        "player_feature_mask_right.png",
        "player_feature_mask_left.png",
    ):
        if expected not in names:
            raise AssertionError(f"缺少产物 {expected}")
    body = assets["player_body.png"]
    right = assets["player_feature_right.png"]
    left = assets["player_feature_left.png"]
    mask_r = assets["player_feature_mask_right.png"]
    if body.shape != (64, 40, 3):
        raise AssertionError(f"身体图必须是整框原图: {body.shape}")
    if right.shape != (*_FEATURE_SIZE[::-1], 3) or mask_r.shape != _FEATURE_SIZE[::-1]:
        raise AssertionError(f"特征必须裁到多边形外接框 {_FEATURE_SIZE}: {right.shape} {mask_r.shape}")
    if np.array_equal(right, left):
        raise AssertionError("左右特征必须互为镜像")
    if not np.array_equal(left, np.ascontiguousarray(right[:, ::-1])):
        raise AssertionError("左图必须是右图的水平翻转")
    if mask_r.max() != 255 or int(np.count_nonzero(mask_r)) < 100:
        raise AssertionError("mask 必须是 0/255 且有足够像素")
    outside = right[mask_r == 0]
    if outside.size and outside.max() != 0:
        raise AssertionError("mask 外的像素必须置零（否则背景会污染特征模板）")
    return (
        f"特征裁到 {_FEATURE_SIZE[0]}×{_FEATURE_SIZE[1]}，左右镜像，mask 外置零"
        f"（mask 像素 {int(np.count_nonzero(mask_r))}）"
    )


def profile_fields() -> str:
    spec_right = _spec(FACING_RIGHT)
    profile = build_feature_profile(spec_right, feet_y=_feet()[1])
    required = {
        "char_w", "char_h", "feature_w", "feature_h", "offset_from_feet_y",
        "offset_from_center_x", "calibrated_facing", "feature_shape",
        "feature_polygon_right", "feature_polygon_left", "feature_mask_pixels", "created_at",
    }
    missing = required - set(profile)
    if missing:
        raise AssertionError(f"profile 缺字段: {missing}")
    if profile["calibrated_facing"] != "right" or profile["feature_shape"] != "polygon":
        raise AssertionError(f"朝向/形状字段错误: {profile}")
    if (profile["feature_w"], profile["feature_h"]) != _FEATURE_SIZE:
        raise AssertionError(f"feature_w/h 必须是外接框尺寸: {profile['feature_w']}×{profile['feature_h']}")
    # 特征底边 306+51=357 → 脚底 364：偏移 7
    if profile["offset_from_feet_y"] != 7:
        raise AssertionError(f"offset_from_feet_y 应 = 脚底 364 − 特征底边 357 = 7: {profile['offset_from_feet_y']}")
    # 特征中心 x = 8+25/2 = 20.5，身体中心 20 → +0.5
    if abs(float(profile["offset_from_center_x"]) - 0.5) > 1e-6:
        raise AssertionError(f"offset_from_center_x 错误: {profile['offset_from_center_x']}")
    if profile["feature_polygon_right"][0] != [0, 0]:
        raise AssertionError(f"多边形必须是特征局部坐标（左上角为 0,0）: {profile['feature_polygon_right'][0]}")
    if profile["feature_polygon_left"][0][0] != _FEATURE_SIZE[0] - 1:
        raise AssertionError(f"左侧多边形应水平镜像: {profile['feature_polygon_left'][0]}")
    # 标定朝左时，right 侧要镜像回去
    profile_left = build_feature_profile(_spec(FACING_LEFT), feet_y=_feet()[1])
    if profile_left["feature_polygon_right"][0][0] != _FEATURE_SIZE[0] - 1:
        raise AssertionError("标定朝左时 right 侧应镜像")
    if profile_left["offset_from_center_x"] >= 0:
        raise AssertionError("标定朝左时 offset_from_center_x 必须取反")
    return "profile 齐全：外接框尺寸 / 脚底偏移 7 / 中心偏移 0.5 / 特征局部多边形"


def writes_single_set_and_vendor_loads() -> str:
    from perception.cv_player import resolve_template_dir

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "templates"
        frame = _frame()
        info = save_player_calibration(frame, _name_box(), _feet(), _spec(), base)
        target = base / "sets" / SINGLE_VERSION
        for name in (
            "player_nametag.png",
            "player_body.png",
            "player_feature_right.png",
            "player_feature_left.png",
            "player_feature_mask_right.png",
            "player_feature_mask_left.png",
            "player_profile.json",
            "player_calibration.json",
        ):
            if not (target / name).is_file():
                raise AssertionError(f"缺少落盘文件 {name}")
        profile = json.loads((target / "player_profile.json").read_text(encoding="utf-8"))
        if profile["feature_mask_pixels"] <= 0 or profile["offset_from_feet_y"] != 7:
            raise AssertionError(f"profile 内容错误: {profile}")
        calibration = json.loads((target / "player_calibration.json").read_text(encoding="utf-8"))
        if abs(float(calibration["nametag_feet_offset_y"]) + 2.0) > 1e-6:
            raise AssertionError(f"脚底偏移应 = 364 − 366 = −2: {calibration}")
        pointer = json.loads((base / "current.json").read_text(encoding="utf-8"))
        if not (pointer.get("nametag") and pointer.get("feature") and pointer.get("feet")):
            raise AssertionError(f"current.json 必须标出名牌/脚底/特征: {pointer}")
        if len(list((base / "sets").iterdir())) != 1:
            raise AssertionError("标定只能保留一版")
        # manifest 必须按截图登记（换分辨率时 vendor 才能按帧高缩放）
        manifest = json.loads((target / "player_template_sources.json").read_text(encoding="utf-8"))
        entry = manifest["assets"]["player_feature_right.png"]
        if entry["kind"] != "screenshot" or entry["client_size"] != [1366, 768]:
            raise AssertionError(f"特征必须按截图来源登记: {entry}")
        if not entry.get("geometry_sha256"):
            raise AssertionError("feature 组必须记录 player_profile.json 的 sha")
        resolved, layout = resolve_template_dir(base)
        if resolved is None:
            raise AssertionError(f"适配层应识别特征模板: {layout}")
        result = verify_feature_set(target, frame, runs=1)
        if not result.get("ok"):
            raise AssertionError(f"本地化器加载失败: {result}")
        if not result.get("two_stage"):
            raise AssertionError(f"vendor 未加载到两段式特征（profile 不可用）: {result}")
    return (
        f"落盘 + vendor two_stage 加载成功（found={result.get('found')} "
        f"src={result.get('source') or '—'}）"
    )


def gui_four_steps() -> str:
    """离屏走完 ①②③④：框名牌 → 点脚底 → 框身体 → 身体放大视图圈特征 → 保存。"""
    from PySide6 import QtCore, QtWidgets

    import cv2

    from ui_tools.player_calibration import STEP_FEET, STEP_NAME, STEP_POLYGON, build_window

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "shot.png"
        cv2.imwrite(str(shot), _frame())
        window = build_window(template_dir=Path(tmp) / "templates", image_path=shot)
        try:
            window.show()
            app.processEvents()
            logic = window.canvas.logic
            if logic.step != STEP_NAME:
                raise AssertionError("初始应在第 ① 步")
            # ① 框名牌
            logic.press(QtCore.QPointF(*logic.to_widget(640, 366)))
            logic.move(QtCore.QPointF(*logic.to_widget(760, 382)))
            logic.release(QtCore.QPointF(*logic.to_widget(760, 382)))
            if window.marks.nametag is None or logic.step != STEP_FEET:
                raise AssertionError("框完名牌应自动进入标脚底")
            # ② 点脚底
            logic.press(QtCore.QPointF(*logic.to_widget(*_feet())))
            if window.marks.feet != _feet():
                raise AssertionError(f"脚底坐标错误: {window.marks.feet}")
            # ③ 框身体
            logic.press(QtCore.QPointF(*logic.to_widget(640, 300)))
            logic.move(QtCore.QPointF(*logic.to_widget(680, 364)))
            logic.release(QtCore.QPointF(*logic.to_widget(680, 364)))
            if window.marks.body is None or logic.step != STEP_POLYGON:
                raise AssertionError("框完身体应切到身体放大视图")
            # ④ 圈特征：画布已换成身体截图，坐标要按身体局部换算
            logic._layout()
            for fx, fy in ((648, 306), (672, 306), (672, 356), (648, 356)):
                logic.press(QtCore.QPointF(*logic.to_widget(fx, fy)))
            if len(window.marks.polygon) != 4:
                raise AssertionError(f"应记录 4 个顶点: {window.marks.polygon}")
            if not window.grab().isNull():
                pass
            window._validate()  # noqa: SLF001
            if "四步全部通过" not in window._status.text():  # noqa: SLF001
                raise AssertionError(f"四步完成应通过校验: {window._status.text()}")  # noqa: SLF001
            # 右键退点
            logic.press(QtCore.QPointF(*logic.to_widget(648, 356)), right=True)
            if len(window.marks.polygon) != 3:
                raise AssertionError("右键应退掉最后一个顶点")
            logic.press(QtCore.QPointF(*logic.to_widget(648, 356)))
            window._save()  # noqa: SLF001
            if "已覆盖保存" not in window._status.text():  # noqa: SLF001
                raise AssertionError(f"保存应成功: {window._status.text()}")  # noqa: SLF001
            if window.grab().isNull():
                raise AssertionError("窗口离屏渲染失败")
            target = Path(tmp) / "templates" / "sets" / SINGLE_VERSION
            profile = json.loads((target / "player_profile.json").read_text(encoding="utf-8"))
            if profile["offset_from_feet_y"] != 7:
                raise AssertionError(f"UI 保存的 profile 偏移错误: {profile['offset_from_feet_y']}")
        finally:
            window.close()
            app.processEvents()
    return "框名牌 → 点脚底 → 框身体 → 身体放大圈 4 点 → 保存全链路通过"


_OFFLINE_TESTS = (
    ("rejects", rejects_bad_specs),
    ("accepts", accepts_good_spec),
    ("assets", assets_crop_and_mask),
    ("profile", profile_fields),
    ("write", writes_single_set_and_vendor_loads),
    ("gui", gui_four_steps),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="人物特征标定自检（离线）")
    parser.add_argument("--only", choices=[name for name, _ in _OFFLINE_TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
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
