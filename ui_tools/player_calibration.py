"""CV 人物定位标定器：一个窗口走完全部四步，只产出一版标定。

四步（合并原「名牌标定」与「人物特征标定」两个窗口，并补上源码里隐含的脚底线）：

1. **框图名牌**：只框名字本体（不含下方勋章/称号），名牌顶边尽量贴近脚底线；
2. **标脚底**：在画面上点一下角色两脚之间的站立线。vendor ``player_localizer``
   把「名牌/勋章条模式」的脚底直接钉在名牌顶边（``feet_offset_y = 0``），源码
   不改写的前提下，真实脚底与顶边的差值只能在适配层补——这个点位就是那个差值；
3. **框身体**：从头顶框到脚底，框底对齐第 2 步标出的站立线（身体框底边 = 脚底线，
   这是 ``player_profile.json`` 里 ``offset_from_feet_y`` 的基准）；
4. **圈特征**：画布切到**身体截图放大视图**（与 vendor lab 一致：单独画布 +
   最高 5 倍），左键逐点圈住帽子等稳定特征，**3~64 个顶点**（源码口径），
   右键退点，不需要重复点起点；圈完保存。

只保留一版标定（用户裁定）：保存时先删 ``sets/`` 下所有旧版本，再写
``sets/manual``，所以重新标定即覆盖删除前一版。

交互细节：
- 放大镜跟随鼠标，圆心离光标 ``radius+gap`` 并对边缘自动翻面，滚轮调倍率；
- 采集帧只走注入的 ``frame_provider``，绝不自己打开采集卡（会挤断主 HUD 预览）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ui_tools.feature_calibration import (
    FACING_LEFT,
    FACING_RIGHT,
    MAX_BODY,
    MIN_BODY,
    FeatureSpec,
    feature_symmetry_note,
    save_player_calibration,
    validate_feature_spec,
    verify_feature_set,
)
from ui_tools.nametag_calibration import (
    DEFAULT_TEMPLATE_DIR,
    CropBox,
    Magnifier,
    grab_from_capture,
    nametag_glyph_note,
    validate_box,
    validate_crop,
    validate_feet,
    verify_nametag,
)

STEP_NAME = 0
STEP_FEET = 1
STEP_BODY = 2
STEP_POLYGON = 3
STEP_TITLES = ("① 框图名牌", "② 标脚底", "③ 框身体", "④ 圈特征")
MAX_BODY_ZOOM = 5.0  # vendor lab: 圈多边形阶段画布最高放大 5 倍
MIN_POLYGON_POINTS = 3
MAX_POLYGON_POINTS = 64


@dataclass
class CalibrationMarks:
    """一次标定的全部标记（帧像素坐标）。"""

    nametag: CropBox | None = None
    feet: tuple[int, int] | None = None
    body: CropBox | None = None
    polygon: list[tuple[int, int]] = field(default_factory=list)
    facing: str = FACING_RIGHT

    def clear(self) -> None:
        self.nametag = None
        self.feet = None
        self.body = None
        self.polygon = []
        self.facing = FACING_RIGHT

    def clear_step(self, step: int) -> None:
        if step == STEP_NAME:
            # 名牌是整份标定的锚点：清它等于清全部，免得留下互相矛盾的旧标记。
            self.nametag = None
            self.feet = None
            self.body = None
            self.polygon = []
        elif step == STEP_FEET:
            self.feet = None
        elif step == STEP_BODY:
            self.body = None
            self.polygon = []
        else:
            self.polygon = []


def _qimage(bgr: np.ndarray):
    from PySide6 import QtGui

    if bgr.ndim == 2:
        bgr = np.stack([bgr] * 3, axis=-1)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    height, width = rgb.shape[:2]
    return QtGui.QImage(rgb.data, width, height, 3 * width, QtGui.QImage.Format_RGB888).copy()


class CanvasLogic:
    """画布逻辑（不依赖窗口，便于离屏单测）：整帧模式 / 身体放大模式。"""

    def __init__(self, widget) -> None:
        self.widget = widget
        self.marks = CalibrationMarks()
        self.step = STEP_NAME
        self.frame: np.ndarray | None = None
        self._frame_image = None
        self._body_image = None
        self.scale = 1.0
        self.offset = (0.0, 0.0)
        self.magnifier = Magnifier()
        self._drag_start: tuple[float, float] | None = None
        self.on_changed = None
        self.on_step_changed = None
        widget.setMinimumSize(720, 460)
        widget.setMouseTracking(True)

    # ---- 画面 -----------------------------------------------------------

    def set_frame(self, frame: np.ndarray | None) -> None:
        self.frame = frame
        self._frame_image = None if frame is None else _qimage(frame)
        self._refresh_body_image()
        self.widget.update()

    def _refresh_body_image(self) -> None:
        body = self.body_crop()
        if body is None or self.frame is None or self.step != STEP_POLYGON:
            self._body_image = None
            return
        patch = self.frame[body.y : body.y2, body.x : body.x2]
        self._body_image = None if patch.size == 0 else _qimage(patch)

    @property
    def has_frame(self) -> bool:
        return self._frame_image is not None

    @property
    def display_image(self):
        """当前阶段真正显示的图：整帧，或第 ④ 步的身体截图。"""
        if self.step == STEP_POLYGON and self._body_image is not None:
            return self._body_image
        return self._frame_image

    @property
    def origin(self) -> tuple[int, int]:
        """显示图左上角在整帧里的坐标（身体放大模式 = 身体框左上角）。"""
        body = self.body_crop()
        if self.step == STEP_POLYGON and body is not None:
            return (body.x, body.y)
        return (0, 0)

    def body_crop(self) -> CropBox | None:
        box = self.marks.body
        if box is None or self.frame is None:
            return None
        height, width = self.frame.shape[:2]
        clipped = box.clipped(width, height)
        return None if clipped.w <= 0 or clipped.h <= 0 else clipped

    # ---- 阶段 -----------------------------------------------------------

    def set_step(self, step: int) -> None:
        step = max(STEP_NAME, min(STEP_POLYGON, int(step)))
        self.step = step
        self._drag_start = None
        self._refresh_body_image()
        if self.on_step_changed is not None:
            self.on_step_changed(step)
        self.widget.update()

    def notify(self) -> None:
        if self.on_changed is not None:
            self.on_changed()

    # ---- 坐标换算 -------------------------------------------------------

    def _display_size(self) -> tuple[int, int]:
        image = self.display_image
        if image is None or image.isNull():
            return (0, 0)
        return (image.width(), image.height())

    def _layout(self) -> None:
        disp_w, disp_h = self._display_size()
        if disp_w <= 0 or disp_h <= 0:
            return
        width, height = self.widget.width(), self.widget.height()
        scale = min(width / disp_w, height / disp_h)
        if self.step == STEP_POLYGON:
            # 身体截图本来就只有几十像素，放大上限 5 倍（与 lab 一致），
            # 再大只会把噪点糊成色块。
            scale = min(scale, MAX_BODY_ZOOM)
        self.scale = max(1e-6, scale)
        self.offset = (
            (width - disp_w * self.scale) / 2.0,
            (height - disp_h * self.scale) / 2.0,
        )

    def to_frame(self, point) -> tuple[float, float]:
        self._layout()
        ox, oy = self.origin
        return (
            (point.x() - self.offset[0]) / self.scale + ox,
            (point.y() - self.offset[1]) / self.scale + oy,
        )

    def to_widget(self, frame_x: float, frame_y: float) -> tuple[float, float]:
        ox, oy = self.origin
        return (
            (float(frame_x) - ox) * self.scale + self.offset[0],
            (float(frame_y) - oy) * self.scale + self.offset[1],
        )

    # ---- 事件 -----------------------------------------------------------

    def press(self, point, right: bool = False) -> None:
        if not self.has_frame:
            return
        self.magnifier.set_position(point.x(), point.y())
        frame_x, frame_y = self.to_frame(point)
        if self.step == STEP_POLYGON:
            if right:
                if self.marks.polygon:
                    self.marks.polygon.pop()
                    self.widget.update()
                    self.notify()
                return
            if len(self.marks.polygon) >= MAX_POLYGON_POINTS:
                return
            self.marks.polygon.append((int(round(frame_x)), int(round(frame_y))))
            self.widget.update()
            self.notify()
            return
        if right:
            return
        if self.step == STEP_FEET:
            # 第一步没有任何实际意义：脚底就是一个点，按下即确定并进入下一步。
            self.marks.feet = (int(round(frame_x)), int(round(frame_y)))
            self.set_step(STEP_BODY)
            self.notify()
            return
        self._drag_start = (frame_x, frame_y)
        self._apply_drag(frame_x, frame_y)

    def move(self, point) -> None:
        self.magnifier.set_position(point.x(), point.y())
        if self._drag_start is not None:
            frame_x, frame_y = self.to_frame(point)
            self._apply_drag(frame_x, frame_y)
        self.widget.update()

    def _apply_drag(self, frame_x: float, frame_y: float) -> None:
        if self._drag_start is None:
            return
        box = CropBox.from_points(self._drag_start, (frame_x, frame_y))
        if self.step == STEP_NAME:
            self.marks.nametag = box
        elif self.step == STEP_BODY:
            self.marks.body = box
        self.widget.update()

    def release(self, point) -> None:
        if self._drag_start is None:
            return
        frame_x, frame_y = self.to_frame(point)
        self._apply_drag(frame_x, frame_y)
        self._drag_start = None
        box = self.marks.nametag if self.step == STEP_NAME else self.marks.body
        if box is not None and (box.w < 4 or box.h < 4):
            self.marks.clear_step(self.step)
        self.notify()
        # 自动推进：框完名牌去标脚底，框完身体进身体放大视图圈特征。
        if self.step == STEP_NAME and self.marks.nametag is not None:
            self.set_step(STEP_FEET)
        elif self.step == STEP_BODY and self.marks.body is not None:
            self.set_step(STEP_POLYGON)

    def wheel(self, delta: int) -> float:
        zoom = self.magnifier.wheel(delta)
        self.widget.update()
        return zoom

    def leave(self) -> None:
        self.magnifier.clear()
        self.widget.update()

    # ---- 绘制 -----------------------------------------------------------

    def paint(self, painter) -> None:
        from PySide6 import QtCore, QtGui

        painter.fillRect(self.widget.rect(), QtGui.QColor("#11161c"))
        image = self.display_image
        if image is None or self.frame is None:
            painter.setPen(QtGui.QColor("#8a97a6"))
            painter.drawText(
                self.widget.rect(), QtCore.Qt.AlignCenter, "没有画面：点「抓取画面」或检查采集卡"
            )
            return
        self._layout()
        disp_w, disp_h = self._display_size()
        target = QtCore.QRectF(
            self.offset[0], self.offset[1], disp_w * self.scale, disp_h * self.scale
        )
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        painter.drawImage(target, image)
        painter.setFont(QtGui.QFont("Consolas", 8))

        marks = self.marks
        if self.step != STEP_POLYGON:
            if marks.nametag is not None:
                self._rect(painter, marks.nametag, QtGui.QColor("#ffd23f"), "名牌")
            if marks.body is not None:
                self._rect(painter, marks.body, QtGui.QColor("#4dd0e1"), "身体")
            if marks.feet is not None:
                self._cross(painter, marks.feet)
        else:
            body = self.body_crop()
            if body is not None:
                self._rect(painter, body, QtGui.QColor("#4dd0e1"), "身体（放大）")
            self._polygon(painter)

        self._paint_magnifier(painter)

    def _rect(self, painter, box: CropBox, color, label: str) -> None:
        from PySide6 import QtCore, QtGui

        x1, y1 = self.to_widget(box.x, box.y)
        x2, y2 = self.to_widget(box.x2, box.y2)
        painter.setPen(QtGui.QPen(color, 1.6))
        painter.drawRect(QtCore.QRectF(x1, y1, x2 - x1, y2 - y1))
        painter.setPen(color)
        painter.drawText(QtCore.QPointF(x1, max(10.0, y1 - 4)), f"{label} {box.w}×{box.h}")

    def _cross(self, painter, feet: tuple[int, int]) -> None:
        from PySide6 import QtCore, QtGui

        fx, fy = self.to_widget(feet[0], feet[1])
        painter.setPen(QtGui.QPen(QtGui.QColor("#ff2d2d"), 2.0))
        painter.drawLine(QtCore.QPointF(fx - 10, fy), QtCore.QPointF(fx + 10, fy))
        painter.drawLine(QtCore.QPointF(fx, fy - 10), QtCore.QPointF(fx, fy + 10))
        painter.setPen(QtGui.QColor("#ff8a80"))
        painter.drawText(QtCore.QPointF(fx + 12, fy - 6), "脚底")

    def _polygon(self, painter) -> None:
        from PySide6 import QtCore, QtGui

        points = self.marks.polygon
        if not points:
            return
        polygon = QtGui.QPolygonF(
            [QtCore.QPointF(*self.to_widget(x, y)) for x, y in points]
        )
        if len(points) >= 3:
            painter.setBrush(QtGui.QColor(255, 112, 255, 40))
            painter.setPen(QtGui.QPen(QtGui.QColor("#ff70ff"), 2.0))
            painter.drawPolygon(polygon)
        else:
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor("#ff70ff"), 2.0))
            painter.drawPolyline(polygon)
        painter.setBrush(QtGui.QColor("#fff000"))
        painter.setPen(QtCore.Qt.NoPen)
        for x, y in points:
            painter.drawRect(
                QtCore.QRectF(*self.to_widget(x, y), 0, 0).adjusted(-3, -3, 3, 3)
            )
        painter.setBrush(QtCore.Qt.NoBrush)

    def _paint_magnifier(self, painter) -> None:
        image = self.display_image
        if self.magnifier.position is None or image is None:
            return
        # 放大镜按**显示图坐标**取图（第 ④ 步的显示图是身体截图），
        # 与 to_widget 同一套换算反解：disp = (widget - offset) / scale。
        disp_x = (self.magnifier.position[0] - self.offset[0]) / self.scale
        disp_y = (self.magnifier.position[1] - self.offset[1]) / self.scale
        self.magnifier.paint(
            painter,
            image,
            (disp_x, disp_y),
            (self.widget.width(), self.widget.height()),
        )


def build_window(
    *,
    template_dir: Path = DEFAULT_TEMPLATE_DIR,
    image_path: Path | None = None,
    frame_provider=None,
    on_saved=None,
):
    """构造 CV 人物定位标定窗口（PySide6 延迟导入，纯算法单测不需要 Qt）。"""
    from PySide6 import QtCore, QtGui, QtWidgets

    class Canvas(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.logic = CanvasLogic(self)

        def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
            painter = QtGui.QPainter(self)
            try:
                self.logic.paint(painter)
            finally:
                painter.end()

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() not in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
                return
            self.logic.press(event.position(), right=event.button() == QtCore.Qt.RightButton)

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            self.logic.move(event.position())

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if event.button() == QtCore.Qt.LeftButton:
                self.logic.release(event.position())

        def wheelEvent(self, event) -> None:  # noqa: N802
            # 只改放大镜倍率，不动底图比例：改底图会让框选坐标跟着漂。
            self.logic.wheel(event.angleDelta().y())

        def leaveEvent(self, event) -> None:  # noqa: N802
            self.logic.leave()

    class Window(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("CV 人物定位标定 · 名牌 → 脚底 → 身体 → 特征（只保留一版）")
            self.resize(1180, 800)
            self._template_dir = Path(template_dir)
            self._provider = frame_provider
            self._on_saved = on_saved
            self._frame: np.ndarray | None = None
            self._frozen = image_path is not None
            self._timer: QtCore.QTimer | None = None

            central = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(central)
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(6)

            bar = QtWidgets.QHBoxLayout()
            self._freeze_button = QtWidgets.QPushButton("冻结画面")
            self._freeze_button.clicked.connect(self._toggle_freeze)
            self._grab_button = QtWidgets.QPushButton("重新抓帧")
            self._grab_button.clicked.connect(self._grab)
            self._undo_button = QtWidgets.QPushButton("上一步")
            self._undo_button.clicked.connect(self._undo_step)
            self._reset_button = QtWidgets.QPushButton("重画本步")
            self._reset_button.clicked.connect(self._reset_step)
            self._facing = QtWidgets.QComboBox()
            self._facing.addItems(["朝右（right）", "朝左（left）"])
            self._facing.currentIndexChanged.connect(self._facing_changed)
            self._save_button = QtWidgets.QPushButton("保存并验证")
            self._save_button.setObjectName("primary")
            self._save_button.clicked.connect(self._save)
            self._dir_button = QtWidgets.QPushButton("打开模板目录")
            self._dir_button.setObjectName("ghost")
            self._dir_button.clicked.connect(self._open_dir)
            for widget in (
                self._freeze_button,
                self._grab_button,
                self._undo_button,
                self._reset_button,
                QtWidgets.QLabel("标定朝向"),
                self._facing,
                self._save_button,
                self._dir_button,
            ):
                bar.addWidget(widget)
            bar.addStretch(1)
            self._coord = QtWidgets.QLabel("框选：—")
            bar.addWidget(self._coord)
            layout.addLayout(bar)

            step_bar = QtWidgets.QHBoxLayout()
            self._step_buttons: list[QtWidgets.QPushButton] = []
            for index, title in enumerate(STEP_TITLES):
                button = QtWidgets.QPushButton(title)
                button.setCheckable(True)
                button.clicked.connect(lambda _=False, value=index: self._goto_step(value))
                step_bar.addWidget(button)
                self._step_buttons.append(button)
            step_bar.addStretch(1)
            layout.addLayout(step_bar)

            self.canvas = Canvas()
            self.canvas.logic.on_changed = self._validate
            self.canvas.logic.on_step_changed = self._on_step_changed
            layout.addWidget(self.canvas, 1)

            self._status = QtWidgets.QLabel("等待画面…")
            self._status.setWordWrap(True)
            layout.addWidget(self._status)
            self.setCentralWidget(central)
            self._on_step_changed(STEP_NAME)

            if image_path is not None:
                import cv2

                frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if frame is None:
                    self._set_status(f"读不到图片：{image_path}", error=True)
                else:
                    self._set_frame(frame)
                    self._set_status(f"已载入 {image_path.name}：先拖框住名字本体")
            else:
                self._grab()
                self._timer = QtCore.QTimer(self)
                self._timer.timeout.connect(self._grab)
                self._timer.start(200)

        # ---- 画面 -------------------------------------------------------

        @property
        def marks(self) -> CalibrationMarks:
            return self.canvas.logic.marks

        def _toggle_freeze(self) -> None:
            self._frozen = not self._frozen
            self._freeze_button.setText("继续预览" if self._frozen else "冻结画面")
            if self._timer is None:
                return
            if self._frozen:
                self._timer.stop()
            else:
                self._timer.start(200)

        def _grab(self) -> None:
            if self._frozen:
                return
            frame = grab_from_capture(
                self._provider,
                # 引擎在跑时这帧没拿到就等下一拍，绝不去抢采集卡设备。
                allow_own_source=self._provider is None,
            )
            if frame is None:
                hint = (
                    "等待引擎画面…（主程序若未启动 HUD 预览，请先用 --image 离线标定）"
                    if self._provider is not None
                    else "抓不到画面：检查采集卡是否被其他程序占用"
                )
                self._set_status(hint, error=True)
                return
            self._set_frame(frame)

        def _set_frame(self, frame: np.ndarray) -> None:
            first = self._frame is None
            self._frame = frame
            self.canvas.logic.set_frame(frame)
            if first:
                self._validate()
            else:
                height, width = frame.shape[:2]
                self._coord.setText(f"画面 {width}×{height}")

        # ---- 步骤 -------------------------------------------------------

        def _goto_step(self, step: int) -> None:
            blocked = (
                (step > STEP_NAME and self.marks.nametag is None)
                or (step > STEP_FEET and self.marks.feet is None)
                or (step > STEP_BODY and self.marks.body is None)
            )
            if blocked:
                # 按钮是 checkable：被点的那一下会自己勾上，这里必须按真实步骤复位。
                missing = (
                    "① 框图名牌"
                    if self.marks.nametag is None
                    else "② 标脚底"
                    if self.marks.feet is None
                    else "③ 框身体"
                )
                self._on_step_changed(self.canvas.logic.step)
                self._set_status(f"先完成 {missing}", error=True)
                return
            self.canvas.logic.set_step(step)
            self._validate()

        def _undo_step(self) -> None:
            self._goto_step(max(STEP_NAME, self.canvas.logic.step - 1))
            self._validate()

        def _reset_step(self) -> None:
            step = self.canvas.logic.step
            self.marks.clear_step(step)
            self.canvas.logic.set_frame(self._frame)  # 身体截图可能已过期
            self.canvas.logic.set_step(step)
            self._validate()

        def _facing_changed(self, index: int) -> None:
            self.marks.facing = FACING_RIGHT if index == 0 else FACING_LEFT
            self._validate()

        def _on_step_changed(self, step: int) -> None:
            for index, button in enumerate(self._step_buttons):
                button.setChecked(index == step)
            self._facing.setEnabled(step == STEP_POLYGON)
            self._set_status(self._step_hint(step))

        def _step_hint(self, step: int) -> str:
            if step == STEP_NAME:
                return (
                    "① 拖框只框「名字本体」（不含下方勋章/称号/公会），名牌顶边尽量贴近脚底线。"
                    "限制 48×8 ~ 600×55；放大镜跟随鼠标，滚轮调倍率。"
                )
            if step == STEP_FEET:
                return (
                    "② 在画面上点一下角色「两脚之间的站立线」（贴着地面那一行）。"
                    "vendor 源码把名牌模式的脚底钉在名牌顶边，这里量出的偏差写进适配层。"
                )
            if step == STEP_BODY:
                return (
                    "③ 拖框从「头顶框到脚底」，框底压在第 ② 步标的站立线上；"
                    "身体框底边就是特征 profile 的脚底基准。"
                )
            return (
                f"④ 画布已切到身体截图放大视图（最高 5 倍）：左键沿轮廓逐点圈住帽子等稳定特征，"
                f"{MIN_POLYGON_POINTS}~{MAX_POLYGON_POINTS} 个顶点，右键退点，"
                "不需要重复点起点；选好朝向再保存。"
            )

        # ---- 校验 / 保存 ------------------------------------------------

        def _spec(self) -> FeatureSpec | None:
            if self.marks.body is None or len(self.marks.polygon) < MIN_POLYGON_POINTS:
                return None
            return FeatureSpec(
                body=self.marks.body,
                polygon=tuple(self.marks.polygon),
                facing=self.marks.facing,
            )

        def _validate(self) -> None:
            marks = self.marks
            if self._frame is None:
                return
            if marks.nametag is None:
                # 还没开始：显示当前步骤的操作说明，不要一开窗就飘红。
                self._set_status(self._step_hint(self.canvas.logic.step))
                return
            self._coord.setText(
                f"名牌 {marks.nametag.w}×{marks.nametag.h}"
                + (f" · 脚底 {marks.feet[0]},{marks.feet[1]}" if marks.feet else "")
                + (f" · 身体 {marks.body.w}×{marks.body.h}" if marks.body is not None else "")
                + f" · 顶点 {len(marks.polygon)}/{MAX_POLYGON_POINTS}"
            )
            problems = validate_crop(self._frame, marks.nametag)
            if problems:
                self._set_status("；".join(problems), error=True)
                return
            # 字形无法解析只是提示（名字带颜色/描边/特效），不拦保存。
            note = nametag_glyph_note(self._frame, marks.nametag)
            suffix = f" · 注意：{note}" if note else ""
            if marks.feet is None:
                self._set_status(self._step_hint(STEP_FEET) + suffix)
                return
            problems = validate_feet(self._frame, marks.feet, marks.nametag)
            if problems:
                self._set_status("；".join(problems), error=True)
                return
            if marks.body is None:
                self._set_status("名牌 + 脚底已就绪：接着 ③ 框身体（框底对齐脚底线）" + suffix)
                return
            problems = validate_box(
                self._frame, marks.body, min_size=MIN_BODY, max_size=MAX_BODY
            )
            if problems:
                self._set_status("；".join(problems), error=True)
                return
            if len(marks.polygon) < MIN_POLYGON_POINTS:
                self._set_status(
                    f"身体已框好：左键圈特征（当前 {len(marks.polygon)} 个顶点，"
                    f"{MIN_POLYGON_POINTS}~{MAX_POLYGON_POINTS} 个，右键退点）" + suffix
                )
                return
            spec = self._spec()
            problems = validate_feature_spec(self._frame, spec)
            if problems:
                self._set_status("；".join(problems), error=True)
                return
            warn = feature_symmetry_note(self._frame, spec)
            if warn:
                self._set_status("四步全部通过，可以保存（会覆盖旧标定）· 注意：" + warn + suffix)
                return
            self._set_status("四步全部通过，可以保存（会覆盖旧标定）" + suffix)

        def _save(self) -> None:
            if self._frame is None:
                self._set_status("没有画面可保存", error=True)
                return
            marks = self.marks
            problems = validate_crop(self._frame, marks.nametag)
            problems = problems or validate_feet(self._frame, marks.feet, marks.nametag)
            if problems:
                self._set_status("；".join(problems), error=True)
                return
            spec = self._spec()
            if marks.body is not None and spec is None:
                self._set_status(
                    f"身体框已选但没圈特征：至少 {MIN_POLYGON_POINTS} 个顶点（右键可退点）",
                    error=True,
                )
                return
            try:
                info = save_player_calibration(
                    self._frame,
                    marks.nametag,
                    marks.feet,
                    spec,
                    self._template_dir,
                )
            except Exception as exc:
                self._set_status(f"保存失败：{type(exc).__name__}: {exc}", error=True)
                return
            set_dir = info["dir"]
            result = (
                verify_feature_set(set_dir, self._frame)
                if spec is not None
                else verify_nametag(set_dir, self._frame)
            )
            if not result.get("ok"):
                self._set_status(f"已保存但本地化器加载失败：{result.get('error')}", error=True)
                return
            joint = "多部件联合命中" if result.get("joint") else "仅单部件命中"
            parts = ["名牌", "脚底偏移", "特征两段式" if spec is not None else "无特征"]
            self._set_status(
                f"已覆盖保存 {set_dir}（{' + '.join(parts)}） | "
                f"two_stage={result.get('two_stage', spec is None)} | "
                f"found={result.get('found')} src={result.get('source') or '—'}（{joint}）"
            )
            if self._on_saved is not None:
                try:
                    self._on_saved()
                except Exception:
                    pass

        def _open_dir(self) -> None:
            target = self._template_dir / "sets"
            target.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target)))

        def _set_status(self, text: str, *, error: bool = False) -> None:
            color = "#ff6b6b" if error else "#9fb0c0"
            self._status.setStyleSheet(f"color:{color};")
            self._status.setText(text)

    return Window()
