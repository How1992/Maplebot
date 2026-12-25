"""离线回放器：把 ``.jsonl`` 现场逐帧放回 HUD（T3.4 现场录制配套）。

用法：
    python -m ui_tools.replay data/replays/scene.jsonl
    python -m ui_tools.replay scene.jsonl --compiled-root data/compiled

窗口只读：拖进度条 / 空格播放 / 左右方向键单帧步进，画布复用 HUD 的 ``TopologyCanvas``，
不启动引擎、不碰游戏与硬件。
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from contracts import UIStateSnapshot, WorldState
from ui_tools.hud import TopologyCanvas
from ui_tools.labels import action_label, nav_state_label
from ui_tools.recording import load_frames
from ui_tools.theme import SPACE_MD, SPACE_SM, apply_theme, color as theme_color
from world.platform import PlatformMap

DEFAULT_MAP_ROOT = _PROJECT_ROOT / "data" / "maps"


def frame_to_snapshot(frame: dict) -> UIStateSnapshot:
    """把一帧记录还原成只读快照，供画布与文本面板复用同一套渲染。"""
    world = WorldState(
        wx=float(frame.get("wx", 0.0)),
        wy=float(frame.get("wy", 0.0)),
        vx=float(frame.get("vx", 0.0)),
        vy=float(frame.get("vy", 0.0)),
        eff_x=float(frame.get("eff_x", frame.get("wx", 0.0))),
        plat_id=frame.get("plat_id"),
        rope_id=frame.get("rope_id"),
    )
    perf = {
        key: float(frame[key])
        for key in ("minimap_ms", "yolo_ms", "cv_ms", "obs_lag")
        if key in frame
    }
    return UIStateSnapshot(
        ts=float(frame.get("ts", 0.0)),
        control_owner="Nav",
        pressed_keys=tuple(frame.get("keys", ())),
        world=world,
        route=None,
        nav_state=str(frame.get("nav_state", "")),
        perf=perf,
        alerts=(),
        map_id=frame.get("map_id"),
        ready=True,
    )


class ReplayWindow(QtWidgets.QMainWindow):
    """进度条 + 文本面板 + 拓扑画布；只读。"""

    def __init__(self, frames: list[dict], topology_provider=None, fps: float = 10.0) -> None:
        super().__init__()
        if not frames:
            raise ValueError("回放数据为空")
        self._frames = frames
        self._topology_provider = topology_provider
        self._index = 0
        self._playing = False
        self.setWindowTitle(f"Maplebot 回放 · {len(frames)} 帧")
        apply_theme()

        central = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(SPACE_MD, SPACE_SM, SPACE_MD, SPACE_MD)
        layout.setSpacing(SPACE_SM)

        info_card = QtWidgets.QFrame()
        info_card.setObjectName("card")
        info_box = QtWidgets.QVBoxLayout(info_card)
        info_box.setContentsMargins(SPACE_MD, SPACE_SM, SPACE_MD, SPACE_SM)
        self.info = QtWidgets.QLabel("—")
        self.info.setFont(QtGui.QFont("Consolas", 10))
        self.info.setStyleSheet(f"color:{theme_color('text_strong')};")
        self.info.setWordWrap(True)
        info_box.addWidget(self.info)

        self.detail = QtWidgets.QLabel("—")
        self.detail.setFont(QtGui.QFont("Consolas", 9))
        self.detail.setStyleSheet(f"color:{theme_color('muted')};")
        self.detail.setWordWrap(True)
        detail_card = QtWidgets.QFrame()
        detail_card.setObjectName("card")
        detail_box = QtWidgets.QVBoxLayout(detail_card)
        detail_box.setContentsMargins(SPACE_MD, 6, SPACE_MD, 6)
        detail_box.addWidget(self.detail)
        self.canvas = TopologyCanvas()

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, len(frames) - 1)
        self.slider.valueChanged.connect(self._on_slide)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(SPACE_SM)
        buttons.addStretch(1)
        self.play_button = QtWidgets.QPushButton("播放")
        self.play_button.setObjectName("primary")
        self.play_button.clicked.connect(self.toggle_play)
        self.play_button.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space))
        prev_button = QtWidgets.QPushButton("◀ 上一帧")
        prev_button.setObjectName("ghost")
        prev_button.clicked.connect(lambda: self.step(-1))
        next_button = QtWidgets.QPushButton("下一帧 ▶")
        next_button.setObjectName("ghost")
        next_button.clicked.connect(lambda: self.step(1))
        buttons.addWidget(self.play_button)
        buttons.addWidget(prev_button)
        buttons.addWidget(next_button)
        buttons.addStretch(1)
        self.save_button = QtWidgets.QPushButton("另存为…")
        self.save_button.setObjectName("ghost")
        self.save_button.clicked.connect(self._save_copy)
        buttons.addWidget(self.save_button)

        layout.addWidget(info_card)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.slider)
        layout.addLayout(buttons)
        layout.addWidget(detail_card)
        self.setCentralWidget(central)
        self.resize(1100, 700)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(int(1000.0 / max(1.0, fps)))
        self._timer.timeout.connect(self._tick)
        self._show(0)

    # ---- 对外 -----------------------------------------------------------

    @property
    def index(self) -> int:
        return self._index

    @property
    def frame(self) -> dict:
        return self._frames[self._index]

    def step(self, delta: int) -> None:
        self._show(max(0, min(len(self._frames) - 1, self._index + delta)))

    def toggle_play(self) -> None:
        self._playing = not self._playing
        self.play_button.setText("暂停" if self._playing else "播放")
        if self._playing:
            self._timer.start()
        else:
            self._timer.stop()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 - Qt 命名
        self._timer.stop()
        super().closeEvent(event)

    # ---- 内部 -----------------------------------------------------------

    def _tick(self) -> None:
        if self._index >= len(self._frames) - 1:
            self.toggle_play()
            return
        self.step(1)

    def _on_slide(self, value: int) -> None:
        if value != self._index:
            self._show(value)

    def _show(self, index: int) -> None:
        self._index = index
        if self.slider.value() != index:
            self.slider.blockSignals(True)
            self.slider.setValue(index)
            self.slider.blockSignals(False)
        frame = self._frames[index]
        snapshot = frame_to_snapshot(frame)
        topology = None
        if self._topology_provider is not None and snapshot.map_id is not None:
            try:
                topology = self._topology_provider(snapshot.map_id)
            except (OSError, ValueError, KeyError):
                topology = None
        self.canvas.set_state(snapshot, topology)
        self.info.setText(self._format_info(index, frame))
        self.detail.setText(self._format_detail(frame))

    @staticmethod
    def _format_info(index: int, frame: dict) -> str:
        keys = ",".join(frame.get("keys", ())) or "—"
        return (
            f"[{index + 1}] 时间={float(frame.get('ts', 0.0)):.3f}s"
            f" | 地图={frame.get('map_id', '—')}"
            f" | 导航={nav_state_label(str(frame.get('nav_state') or '—'))}"
            f" | 步骤={frame.get('step_index', 0) + 1}/{frame.get('step_total', 0)}"
            f" | 动作={action_label(str(frame.get('step_action') or '—'))}"
            f" | 按键={keys}"
            f" | 原因={frame.get('reason', '')}"
        )

    @staticmethod
    def _format_detail(frame: dict) -> str:
        return (
            f"坐标=({float(frame.get('wx', 0.0)):.1f},{float(frame.get('wy', 0.0)):.1f})"
            f" 速度=({float(frame.get('vx', 0.0)):.1f},{float(frame.get('vy', 0.0)):.1f})"
            f" 延迟补偿X={float(frame.get('eff_x', 0.0)):.1f}"
            f" 平台={frame.get('plat_id') if frame.get('plat_id') is not None else '—'}"
            f" 绳梯={frame.get('rope_id') if frame.get('rope_id') is not None else '—'}"
            f"  | 小地图={float(frame.get('minimap_ms', 0.0)):.2f}ms"
            f" 观测延迟={float(frame.get('obs_lag', 0.0)) * 1000.0:.1f}ms"
            f"  | 匹配={frame.get('match_reason', '—')}"
        )

    def _save_copy(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "另存现场", "scene.jsonl", "JSON Lines (*.jsonl)"
        )
        if not path:
            return
        import json

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for frame in self._frames:
                handle.write(json.dumps(frame, ensure_ascii=False, sort_keys=True))
                handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T3.4 现场回放器")
    parser.add_argument("path", help=".jsonl 现场文件")
    parser.add_argument("--compiled-root", default=None, help="拓扑来源（默认 data/compiled）")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--shot", default=None, help="截图后退出（自检用）")
    args = parser.parse_args(argv)

    import os

    if args.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    frames = load_frames(args.path)
    if not frames:
        print(f"[FAIL] {args.path} 没有可用帧")
        return 1

    def topology_provider(map_id: int) -> PlatformMap | None:
        path = DEFAULT_MAP_ROOT / f"{int(map_id)}.json"
        return PlatformMap.load(int(map_id), DEFAULT_MAP_ROOT) if path.is_file() else None

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = ReplayWindow(frames, topology_provider, args.fps)
    window.show()
    if args.shot:
        window.grab().save(args.shot)
        print(f"[replay] {len(frames)} 帧, screenshot -> {args.shot}")
        window.close()
        return 0
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
