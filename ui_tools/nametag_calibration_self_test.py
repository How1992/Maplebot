"""CV 名牌标定自检：校验规则 / 单一版本落盘 / 脚底偏移 / 适配层激活 / 离屏框选。

覆盖的是「合并后的统一标定窗口」里与名牌相关的部分；人物特征的四步全流程见
``ui_tools.feature_calibration_self_test``。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.nametag_calibration_self_test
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

from ui_tools.nametag_calibration import (
    SINGLE_VERSION,
    CropBox,
    Magnifier,
    feet_offset_from_nametag,
    nametag_glyph_note,
    save_nametag,
    validate_crop,
    validate_feet,
    verify_nametag,
)

from perception.capture_source import CaptureCardSource as _REAL_SOURCE


# ---------------------------------------------------------------------------
# 合成画面：名牌 + 一块有纹理的身体（脚底在名牌顶边上方 4px）
# ---------------------------------------------------------------------------


def _frame(width: int = 1366, height: int = 768) -> np.ndarray:
    """深色背景 + 一块像名牌的浅色文字区 + 有纹理的身体（含字形起伏）。"""
    frame = np.full((height, width, 3), (28, 34, 40), np.uint8)
    rng = np.random.default_rng(3)
    frame[60:176, 640:700] = rng.integers(50, 200, size=(116, 60, 3), dtype=np.uint8)
    y, x = 180, 640
    frame[y : y + 16, x : x + 120] = (18, 20, 24)
    for index in range(6):
        left = x + 6 + index * 19
        frame[y + 4 : y + 12, left : left + 12] = (235, 240, 245)
        frame[y + 6 : y + 10, left + 3 : left + 6] = (18, 20, 24)
    return frame


def _tag_crop() -> CropBox:
    return CropBox(x=640, y=180, w=120, h=16)


def _feet() -> tuple[int, int]:
    """脚底站立线：名牌顶边上方 4px（客户端名字画在脚下，符合 vendor 口径）。"""
    return (670, 176)


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def rejects_bad_crops() -> str:
    frame = _frame()
    cases = [
        (None, "还没有框选"),
        (CropBox(0, 0, 0, 0), "为空"),
        (CropBox(-5, 10, 60, 12), "超出画面"),
        (CropBox(10, 10, 40, 8), "太小"),
        (CropBox(10, 10, 700, 40), "太大"),
        # 源码 NameplateIdentity 只在 w≥2h 时解析字形，过窄的框等于白框。
        (CropBox(100, 100, 60, 40), "过窄"),
    ]
    for crop, expect in cases:
        problems = validate_crop(frame, crop)
        if not problems:
            raise AssertionError(f"{crop} 应被拒绝（{expect}）")
        if not any(expect in problem for problem in problems):
            raise AssertionError(f"{crop} 拒绝原因应是「{expect}」: {problems}")
    # 纯色区域：字形占比过低
    flat = np.full((768, 1366, 3), 30, np.uint8)
    problems = validate_crop(flat, CropBox(100, 100, 120, 20))
    if not problems:
        raise AssertionError("纯色区域必须被拒绝")
    return "空框/越界/过小/过大/纯色全部拒绝"


def accepts_good_crop() -> str:
    problems = validate_crop(_frame(), _tag_crop())
    if problems:
        raise AssertionError(f"合法名牌框不应报错: {problems}")
    return "120×16 名牌框通过校验"


def accepts_busy_background() -> str:
    """回归：名字背后是高对比地形/光效时，不能误报「字形占比过高」。

    旧实现用「偏离中位数 ≥18 的像素占比」当墨迹率，真实截图里这个值到 78%
    就会怎么框都被拒（用户实测）。判据已换成 vendor 的 ``NameplateIdentity``。
    """
    frame = np.full((768, 1366, 3), (24, 28, 34), np.uint8)
    rng = np.random.default_rng(11)
    frame[170:200, 620:790] = rng.integers(0, 255, size=(30, 170, 3), dtype=np.uint8)
    for index in range(6):
        left = 648 + index * 19
        frame[181:191, left : left + 12] = (238, 242, 246)
        frame[184:188, left + 4 : left + 7] = (240, 244, 248)
    problems = validate_crop(frame, CropBox(640, 180, 120, 16))
    if problems:
        raise AssertionError(f"高对比背景下合法名字不应被拒: {problems}")
    return "高对比背景不再误判「字形占比过高」"


def glyph_note_is_advisory() -> str:
    """字形解析不出来只提示、不拦截；正常白字名牌不应有提示。"""
    frame = _frame()
    if nametag_glyph_note(frame, _tag_crop()):
        raise AssertionError("正常白字名牌不应有字形提示")
    coloured = frame.copy()
    tag = _tag_crop()
    patch = coloured[tag.y : tag.y2, tag.x : tag.x2]
    patch[:] = (20, 40, 120)  # 深蓝底
    for index in range(6):
        left = 6 + index * 19
        patch[4:12, left : left + 12] = (0, 220, 255)  # 高饱和黄字
    problems = validate_crop(coloured, tag)
    if problems:
        raise AssertionError(f"彩色名字不应被拦截: {problems}")
    note = nametag_glyph_note(coloured, tag)
    if not note:
        raise AssertionError("彩色名字应给出「运行时不做字形校验」的提示")
    return "白字无提示；彩色名字只提示不拦截"


def clipped_box() -> str:
    box = CropBox.from_points((900.0, 700.0), (20.0, 10.0))
    if (box.x, box.y, box.w, box.h) != (20, 10, 880, 690):
        raise AssertionError(f"反向拖拽应规范化为左上+宽高: {box}")
    clipped = CropBox(-10, -10, 100, 100).clipped(1366, 768)
    if (clipped.x, clipped.y) != (0, 0):
        raise AssertionError(f"越界框应被裁剪: {clipped}")
    return "反向拖拽与越界裁剪正确"


def feet_point_rules() -> str:
    """脚底：必须有、必须在画面内、不能离名牌顶边太远（点错保护）。"""
    frame = _frame()
    tag = _tag_crop()
    if not validate_feet(frame, None, tag):
        raise AssertionError("缺脚底应报错")
    if validate_feet(frame, _feet(), tag):
        raise AssertionError(f"合法脚底不应报错: {validate_feet(frame, _feet(), tag)}")
    if not validate_feet(frame, (5000, 10), tag):
        raise AssertionError("越界脚底应报错")
    if not validate_feet(frame, (670, 400), tag):
        raise AssertionError("离名牌顶边 220px 的脚底应判为点错")
    if not validate_feet(frame, _feet(), None):
        raise AssertionError("没框名牌时脚底无意义，应报错")
    if abs(feet_offset_from_nametag(tag, _feet()) - (-4.0)) > 1e-6:
        raise AssertionError("脚底偏移必须 = 脚底 y − 名牌顶边 y")
    return "脚底点位：缺失/越界/过远/缺名牌全部拒绝，偏移 −4px 正确"


# ---------------------------------------------------------------------------
# 保存产物
# ---------------------------------------------------------------------------


def saves_layout() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "templates"
        frame = _frame()
        info = save_nametag(frame, _tag_crop(), base)
        target = base / "sets" / SINGLE_VERSION
        for path in (info["png"], info["manifest"], info["pointer"], target / "player_nametag.png"):
            if not Path(path).is_file():
                raise AssertionError(f"缺少产物: {path}")
        pointer = json.loads((base / "current.json").read_text(encoding="utf-8"))
        if pointer.get("set") != SINGLE_VERSION:
            raise AssertionError(f"current.json 指针错误: {pointer}")
        if pointer.get("client_size") != [1366, 768]:
            raise AssertionError(f"client_size 必须等于采集帧尺寸: {pointer}")
        manifest = json.loads(info["manifest"].read_text(encoding="utf-8"))
        entry = manifest["assets"]["player_nametag.png"]
        if entry["kind"] != "screenshot" or entry["scale_rule"] != "height":
            raise AssertionError(f"manifest 字段错误: {entry}")
        if entry["client_size"] != [1366, 768]:
            raise AssertionError(f"manifest client_size 错误: {entry}")
        if not entry.get("sha256"):
            raise AssertionError("manifest 必须记录 sha256")
        # 裁剪出来的图必须真的只有名牌那么大
        import cv2

        png = cv2.imread(str(info["png"]), cv2.IMREAD_COLOR)
        if png.shape[:2] != (16, 120):
            raise AssertionError(f"模板尺寸错误: {png.shape}")
        sources = list(target.glob("*__source_*.png"))
        if not sources:
            raise AssertionError("vendor record_sources 应留下不可变原始副本")
    return "sets/manual/ + manifest + current.json + __source_ 副本齐全"


def keeps_single_set() -> str:
    """用户裁定：标定的数据只能保留一版，重新标定即覆盖删除前一版。"""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "templates"
        frame = _frame()
        save_nametag(frame, _tag_crop(), base)
        first = sorted(p.name for p in (base / "sets").iterdir())
        save_nametag(frame, CropBox(640, 180, 110, 16), base)
        second = sorted(p.name for p in (base / "sets").iterdir())
        if first != second or len(second) != 1:
            raise AssertionError(f"重新标定后必须只剩一版: {first} -> {second}")
        import cv2

        png = cv2.imread(str(base / "sets" / SINGLE_VERSION / "player_nametag.png"))
        if png.shape[1] != 110:
            raise AssertionError(f"重新标定必须覆盖旧图: {png.shape}")
        # 旧 __source_ 副本也不能残留（否则 manifest 之外还有「上一版」的图）
        sources = list((base / "sets" / SINGLE_VERSION).glob("*__source_*.png"))
        if len(sources) != 1:
            raise AssertionError(f"旧版本原图应被清掉: {[p.name for p in sources]}")
    return "重新标定后 sets/ 只剩一版，旧图与旧 __source_ 副本全部删除"


def adapter_activates() -> str:
    """保存后配接层必须从「降级」翻成「可用」——这是补标定的真正目的。"""
    from perception.cv_player import CvPlayerAdapter, resolve_template_dir

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "templates"
        frame = _frame()
        # 未标定：降级
        resolved, layout = resolve_template_dir(base if base.exists() else Path(tmp) / "nope")
        if resolved is not None:
            raise AssertionError("未标定不应解析出模板目录")
        if "templates_missing" not in layout:
            raise AssertionError(f"降级原因错误: {layout}")
        adapter = CvPlayerAdapter(
            profile={"cv_player": {"template_dir": "t", "inference_interval_sec": 0.0,
                                   "max_result_age_sec": 0.5, "attack_lock_sec": 0.45}},
            project_root=Path(tmp),
        )
        if adapter.available:
            raise AssertionError("缺模板时必须降级")
        # 标定：可用
        save_nametag(frame, _tag_crop(), base)
        resolved, layout = resolve_template_dir(base)
        if resolved is None or layout != "lab_set":
            raise AssertionError(f"标定后应解析为 lab_set: {resolved} / {layout}")
        adapter = CvPlayerAdapter(
            profile={"cv_player": {"template_dir": "templates", "inference_interval_sec": 0.0,
                                   "max_result_age_sec": 0.5, "attack_lock_sec": 0.45}},
            project_root=Path(tmp),
        )
        if not adapter.available:
            raise AssertionError(f"标定后适配层应可用: {adapter.degraded_reason}")
        if not adapter.reload():
            raise AssertionError("reload() 必须能在标定后热加载模板")
    return "缺模板降级 -> 标定后 available=True，reload() 热加载成功"


def verify_runs() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "templates"
        frame = _frame()
        save_nametag(frame, _tag_crop(), base)
        result = verify_nametag(base / "sets" / SINGLE_VERSION, frame, runs=2)
        if not result.get("ok"):
            raise AssertionError(f"本地化器应能加载: {result}")
        if "elapsed_ms" not in result:
            raise AssertionError(f"必须报告耗时: {result}")
        # 合成图不保证命中，但必须给出明确结果而不是崩
        if result.get("found") and not result.get("bbox"):
            raise AssertionError(f"命中时必须给 bbox: {result}")
    return f"本地化器可加载并跑完（found={result['found']}, {result['elapsed_ms']:.1f}ms）"


# ---------------------------------------------------------------------------
# 离屏 UI
# ---------------------------------------------------------------------------


def _count_color(image, rgb: tuple[int, int, int], tolerance: int = 24) -> int:
    """数离屏截图里接近指定 RGB 的像素数（断言「镜片真的画出来了」）。"""
    from PySide6 import QtGui

    if image.format() not in (
        QtGui.QImage.Format_RGB32,
        QtGui.QImage.Format_ARGB32,
        QtGui.QImage.Format_ARGB32_Premultiplied,
    ):
        image = image.convertToFormat(QtGui.QImage.Format_RGB32)
    rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine()
    )
    pixels = rows[:, : image.width() * 4].reshape(image.height(), image.width(), 4)
    # RGB32 小端字节序：B G R A
    return int(
        np.count_nonzero(
            (np.abs(pixels[..., 2].astype(np.int16) - rgb[0]) <= tolerance)
            & (np.abs(pixels[..., 1].astype(np.int16) - rgb[1]) <= tolerance)
            & (np.abs(pixels[..., 0].astype(np.int16) - rgb[2]) <= tolerance)
        )
    )


def magnifier_follows_cursor() -> str:
    """放大镜：跟随光标但不遮挡、滚轮调倍率并钳位、离屏真的画出来。"""
    from PySide6 import QtCore, QtWidgets

    from ui_tools.player_calibration import build_window

    glass = Magnifier()
    if not (Magnifier.MIN_ZOOM <= glass.zoom <= Magnifier.MAX_ZOOM):
        raise AssertionError(f"默认倍率越界: {glass.zoom}")
    if glass.wheel(120) <= Magnifier.MIN_ZOOM:
        raise AssertionError("滚轮向上必须放大")
    for _ in range(64):
        glass.wheel(120)
    if glass.zoom != Magnifier.MAX_ZOOM:
        raise AssertionError(f"放大必须钳位 {Magnifier.MAX_ZOOM}: {glass.zoom}")
    for _ in range(64):
        glass.wheel(-120)
    if glass.zoom != Magnifier.MIN_ZOOM:
        raise AssertionError(f"缩小必须钳位 {Magnifier.MIN_ZOOM}: {glass.zoom}")

    # 四角 + 边框中点 + 中心：任何位置镜片都不能压住光标
    for width, height in ((720, 460), (1920, 1080)):
        spots = [
            (8, 8), (width - 8, 8), (8, height - 8), (width - 8, height - 8),
            (width // 2, height // 2), (width // 2, 8), (8, height // 2),
        ]
        for x, y in spots:
            glass.set_position(x, y)
            if glass.covers_cursor(width, height):
                raise AssertionError(f"镜片压住光标: ({x},{y}) @ {width}×{height}")

    # 跟随：光标移动，圆心必须同步移动
    glass.set_position(600.0, 400.0)
    first = glass.center(1280, 800)
    glass.set_position(700.0, 400.0)
    second = glass.center(1280, 800)
    if first is None or second is None or abs(second[0] - first[0]) < 50:
        raise AssertionError(f"圆心未跟随光标: {first} -> {second}")

    import cv2

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "shot.png"
        cv2.imwrite(str(shot), _frame())
        window = build_window(template_dir=Path(tmp) / "templates", image_path=shot)
        try:
            window.show()
            app.processEvents()
            canvas = window.canvas
            blank = _count_color(window.grab().toImage(), (77, 208, 225))
            canvas.logic.move(QtCore.QPointF(*canvas.logic.to_widget(700, 300)))
            app.processEvents()
            if canvas.logic.magnifier.position is None:
                raise AssertionError("悬停未设置放大镜位置")
            drawn = _count_color(window.grab().toImage(), (77, 208, 225))
            if drawn - blank < 150:
                raise AssertionError(f"画布上没有出现放大镜圆环: {blank} -> {drawn}")
            # 十字必须是红色且够粗（用户反馈细虚线看不清）
            red = _count_color(window.grab().toImage(), (255, 45, 45), tolerance=30)
            if red < 150:
                raise AssertionError(f"红色十字不可见或太细: {red}px")
            canvas.logic.leave()
            app.processEvents()
            if canvas.logic.magnifier.position is not None:
                raise AssertionError("离开画布后放大镜必须消失")
            if _count_color(window.grab().toImage(), (77, 208, 225)) - blank > 60:
                raise AssertionError("离开画布后仍残留镜片")
        finally:
            window.close()
            app.processEvents()
    return "跟随光标不遮挡 + 滚轮钳位 2~12 倍 + 红色粗十字离屏可见"


def gui_name_and_feet() -> str:
    """离屏走完 ①②：框名牌 → 自动进标脚底 → 点站立线 → 存名牌+脚底（无特征）。"""
    from PySide6 import QtCore, QtWidgets

    import cv2

    from ui_tools.player_calibration import STEP_BODY, STEP_FEET, STEP_NAME, build_window

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        shot = Path(tmp) / "shot.png"
        cv2.imwrite(str(shot), _frame())
        window = build_window(template_dir=Path(tmp) / "templates", image_path=shot)
        try:
            window.show()
            app.processEvents()
            canvas = window.canvas
            logic = canvas.logic
            if not logic.has_frame:
                raise AssertionError("图片模式下应立刻有画面")
            if logic.step != STEP_NAME:
                raise AssertionError(f"初始应在第 ① 步: {logic.step}")
            canvas.logic.press(QtCore.QPointF(*logic.to_widget(640, 180)))
            canvas.logic.move(QtCore.QPointF(*logic.to_widget(760, 196)))
            canvas.logic.release(QtCore.QPointF(*logic.to_widget(760, 196)))
            box = window.marks.nametag
            if box is None or abs(box.x - 640) > 2 or abs(box.w - 120) > 3:
                raise AssertionError(f"框选坐标换算错误: {box}")
            if logic.step != STEP_FEET:
                raise AssertionError(f"框完名牌应自动进入标脚底: {logic.step}")
            if "名牌" not in window._status.text() and "脚底" not in window._status.text():
                raise AssertionError(f"状态行应提示下一步: {window._status.text()}")  # noqa: SLF001
            # ② 标脚底：按下即确定并进入第 ③ 步
            logic.press(QtCore.QPointF(*logic.to_widget(*_feet())))
            if window.marks.feet != _feet():
                raise AssertionError(f"脚底坐标错误: {window.marks.feet}")
            if logic.step != STEP_BODY:
                raise AssertionError(f"标完脚底应进入框身体: {logic.step}")
            if window.grab().isNull():
                raise AssertionError("窗口离屏渲染失败")
            # 只存名牌 + 脚底（没框身体）：退路必须可用
            window._save()  # noqa: SLF001
            if "已覆盖保存" not in window._status.text():  # noqa: SLF001
                raise AssertionError(f"保存应成功: {window._status.text()}")  # noqa: SLF001
            payload = json.loads(
                (Path(tmp) / "templates" / "sets" / SINGLE_VERSION / "player_calibration.json")
                .read_text(encoding="utf-8")
            )
            if abs(float(payload["nametag_feet_offset_y"]) + 4.0) > 1e-6:
                raise AssertionError(f"脚底偏移应写入 −4px: {payload}")
            pointer = json.loads((Path(tmp) / "templates" / "current.json").read_text(encoding="utf-8"))
            if not pointer.get("feet") or not pointer.get("nametag"):
                raise AssertionError(f"current.json 必须标出名牌与脚底: {pointer}")
        finally:
            window.close()
            app.processEvents()
    return "框图名牌 → 自动标脚底 → 存名牌+脚底，偏移落盘正确"


def provider_never_steals_device() -> str:
    """回归：注入 provider 时绝不能回退去自开采集卡（会挤断主预览）。"""
    import ui_tools.nametag_calibration as module

    # 1) 无 provider 且禁止自开：必须直接返回 None，而不是去 open 设备
    if module.grab_from_capture(None, allow_own_source=False) is not None:
        raise AssertionError("禁止自开时不得返回画面")

    opened: list[str] = []
    original = module.CaptureCardSource if hasattr(module, "CaptureCardSource") else None
    try:
        import perception.capture_source as capture_module

        class _Boom:
            @classmethod
            def from_profile(cls, *args, **kwargs):
                opened.append("opened")
                raise RuntimeError("不应打开采集卡")

        capture_module.CaptureCardSource = _Boom  # type: ignore[attr-defined]
        frame = module.grab_from_capture(lambda: None, allow_own_source=True)
        if frame is not None:
            raise AssertionError("provider 返回 None 时应如实返回 None")
        if opened:
            raise AssertionError("有 provider 时绝不允许再打开采集卡")
    finally:
        if original is not None:
            module.CaptureCardSource = original  # noqa: SLF001
        import perception.capture_source as capture_module

        capture_module.CaptureCardSource = _REAL_SOURCE  # type: ignore[attr-defined]

    # 2) 窗口层：provider 给 None 时只提示等待，不打开设备
    from PySide6 import QtWidgets

    from ui_tools.player_calibration import build_window

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = build_window(template_dir=Path(tempfile.mkdtemp()), frame_provider=lambda: None)
    try:
        window._grab()  # noqa: SLF001
        text = window._status.text()  # noqa: SLF001
        if "等待引擎画面" not in text:
            raise AssertionError(f"应提示等待引擎画面: {text}")
        if opened:
            raise AssertionError("窗口层也不得打开采集卡")
    finally:
        window.close()
        app.processEvents()
    return "provider 返回 None 时零设备占用，仅提示等待"


_OFFLINE_TESTS = (
    ("rejects", rejects_bad_crops),
    ("accepts", accepts_good_crop),
    ("busy_bg", accepts_busy_background),
    ("glyph_note", glyph_note_is_advisory),
    ("clip", clipped_box),
    ("feet", feet_point_rules),
    ("layout", saves_layout),
    ("single_set", keeps_single_set),
    ("adapter", adapter_activates),
    ("verify", verify_runs),
    ("provider", provider_never_steals_device),
    ("magnifier", magnifier_follows_cursor),
    ("gui", gui_name_and_feet),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CV 名牌标定器自检（离线）")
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
