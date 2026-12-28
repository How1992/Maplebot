"""T4.1 视觉自检：YOLO 解码 / 帧间桥接重置铁律 / 异步批次写包，全部离线、不依赖实机。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.vision_self_test

自检不加载真实 ONNX（注入假会话与假检测器），也不读真实画面；
但会读 ``config/vision_profile.json``，顺带校验配置文件本身是否完整。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket, VisionView
from perception.interframe_bridge import InterframeBridge
from perception.vision import VisionAdapter
from perception.yolo import Detection, DetectionBatch, YoloDetector, load_vision_profile

_NUM_CLASSES = 10


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------


class _FakeClock:
    """可控时钟：``advance`` 推进，``__call__`` 供适配层读取。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _FakeSession:
    """假 ONNX 会话：输入固定 800x800，输出由测试给定。"""

    def __init__(self, output: np.ndarray) -> None:
        self._output = output
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 800, 800])]

    def run(self, output_names, feed):
        self.calls += 1
        if "images" not in feed:
            raise AssertionError("未按输入名喂张量")
        return [self._output]


class _StubDetector:
    """假检测器：可选闸门阻塞，用于验证「视觉线程不等待推理」。"""

    def __init__(self, detections=(), gate: threading.Event | None = None) -> None:
        self._detections = tuple(detections)
        self._gate = gate
        self.calls = 0

    def detect(self, frame: np.ndarray) -> DetectionBatch:
        self.calls += 1
        if self._gate is not None:
            self._gate.wait(5.0)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        return DetectionBatch(
            detections=self._detections,
            infer_ms=1.5,
            frame_size=(width, height),
            class_names={0: "蜗牛", 8: "主角色_右", 10: "金币"},
        )


class _FakeFlow:
    """假光流：整幅（或分区）返回固定位移，结果完全确定。"""

    def __init__(self, left: tuple[float, float], right: tuple[float, float] | None = None) -> None:
        self._left = left
        self._right = right if right is not None else left

    def calc(self, previous, current, flow=None):
        height, width = current.shape[:2]
        field = np.zeros((height, width, 2), np.float32)
        half = width // 2
        field[:, :half, 0] = self._left[0]
        field[:, :half, 1] = self._left[1]
        field[:, half:, 0] = self._right[0]
        field[:, half:, 1] = self._right[1]
        return field


class _SpreadFlow:
    """假光流：位移随列线性发散，中位数附近几乎没有内点（内点率必然过低）。"""

    def calc(self, previous, current, flow=None):
        height, width = current.shape[:2]
        field = np.zeros((height, width, 2), np.float32)
        field[:, :, 0] = np.linspace(-60.0, 60.0, width, dtype=np.float32)[None, :]
        return field


def _texture(width: int = 640, height: int = 360, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    return cv2.GaussianBlur(base, (5, 5), 0)


def _translated(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        frame,
        matrix,
        (frame.shape[1], frame.shape[0]),
        borderMode=cv2.BORDER_REPLICATE,
    )


def _profile(**overrides) -> dict:
    """读真实配置（顺带校验字段完整），再把模型路径指到临时文件，避免依赖外部模型。"""
    profile = load_vision_profile()
    profile.update(overrides)
    return profile


def _detector_with_meta(profile: dict, folder: str, output: np.ndarray) -> YoloDetector:
    meta = Path(folder) / "model_meta.json"
    meta.write_text(
        json.dumps({"imgsz": [800, 800], "nc": _NUM_CLASSES, "names": {"0": "蜗牛", "8": "主角色_右"}}),
        encoding="utf-8",
    )
    profile["model_path"] = str(Path(folder) / "best.onnx")
    profile["meta_path"] = str(meta)
    return YoloDetector(profile, session=_FakeSession(output))


def _make_output(boxes) -> np.ndarray:
    """boxes: ``(cls, score, cx, cy, w, h)``，坐标为 letterbox 像素。"""
    output = np.zeros((1, 4 + _NUM_CLASSES, len(boxes)), np.float32)
    for index, (cls, score, cx, cy, width, height) in enumerate(boxes):
        output[0, 0, index] = cx
        output[0, 1, index] = cy
        output[0, 2, index] = width
        output[0, 3, index] = height
        output[0, 4 + int(cls), index] = score
    return output


def _result_frame_id(adapter: VisionAdapter) -> int | None:
    with adapter._lock:  # noqa: SLF001
        result = adapter._result  # noqa: SLF001
    return None if result is None else int(result[1])


def _wait_result_frame(adapter: VisionAdapter, frame_id: int, timeout: float = 5.0) -> None:
    """等推理线程把指定帧的结果落库（不依赖「恰好轮到第几次」这种时序假设）。"""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if _result_frame_id(adapter) == int(frame_id):
            return
        time.sleep(0.005)
    raise AssertionError(f"推理线程未在超时内产出第 {frame_id} 帧的批次")


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("等待条件超时")


def _packet(ts: float) -> ObservationPacket:
    return ObservationPacket(ts=float(ts), raw_wx=None, raw_wy=None)


# ---------------------------------------------------------------------------
# 契约
# ---------------------------------------------------------------------------


def contract_defaults() -> str:
    view = VisionView()
    if view.batch_ts is not None or view.batch_frame_id is not None:
        raise AssertionError("未挂载批次时 batch_ts / batch_frame_id 必须为 None")
    if view.bridged or view.usable_for_attack or view.camera_dx or view.camera_dy:
        raise AssertionError("默认视觉段必须全部为「不可用于攻击判定」的零值")
    packet = _packet(1.0)
    if packet.vision is not None or packet.monsters or packet.drops or packet.yolo_player:
        raise AssertionError("未接入视觉时 packet 不得带视觉字段")
    return "VisionView 默认零值 + packet 无视觉字段"


# ---------------------------------------------------------------------------
# 检测器：letterbox / 解码 / NMS
# ---------------------------------------------------------------------------


def letterbox_roundtrip() -> str:
    frame = _texture(640, 360)
    with tempfile.TemporaryDirectory() as folder:
        profile = _profile()
        detector = _detector_with_meta(profile, folder, _make_output([]))
        geometry = detector.letterbox(640, 360)
        if (geometry.new_width, geometry.new_height) != (800, 450):
            raise AssertionError(f"letterbox 尺寸错误: {geometry}")
        if geometry.left != 0 or geometry.top != 175:
            raise AssertionError(f"letterbox 填充错误: {geometry}")
        # 帧坐标 (300,150)-(340,210) → letterbox → 解码后必须回到原处。
        cx = 320 * geometry.ratio + geometry.left
        cy = 180 * geometry.ratio + geometry.top
        output = _make_output([(0, 0.9, cx, cy, 40 * geometry.ratio, 60 * geometry.ratio)])
        detector = _detector_with_meta(profile, folder, output)
        batch = detector.detect(frame)
    if len(batch.detections) != 1:
        raise AssertionError(f"应解出 1 个框: {batch.detections}")
    box = batch.detections[0]
    if abs(box.x1 - 300) > 1.0 or abs(box.y1 - 150) > 1.0 or abs(box.x2 - 340) > 1.0 or abs(box.y2 - 210) > 1.0:
        raise AssertionError(f"坐标还原偏差过大: {box}")
    if batch.class_names.get(0) != "蜗牛":
        raise AssertionError("类别名必须来自 model_meta.json")
    return f"800x450/top=175，坐标还原误差 ≤1px，infer_ms={batch.infer_ms:.1f}"


def decode_and_nms() -> str:
    frame = _texture(640, 360)
    with tempfile.TemporaryDirectory() as folder:
        profile = _profile()
        detector = _detector_with_meta(profile, folder, _make_output([]))
        geometry = detector.letterbox(640, 360)
        # 两个同类高重叠框（应被 NMS 合并）+ 一个异类框（保留）+ 一个低置信框（丢弃）。
        boxes = [
            (0, 0.90, 400, 400, 100, 100),
            (0, 0.80, 405, 402, 100, 100),
            (1, 0.85, 100, 100, 60, 60),
            (2, 0.10, 300, 300, 50, 50),
        ]
        detector = _detector_with_meta(profile, folder, _make_output(boxes))
        batch = detector.detect(frame)
    classes = sorted(item.cls for item in batch.detections)
    if classes != [0, 1]:
        raise AssertionError(f"NMS / 置信度过滤结果错误: {classes}")
    scores = [item.score for item in batch.detections]
    if scores != sorted(scores, reverse=True):
        raise AssertionError(f"结果必须按置信度降序: {scores}")
    return f"保留 {classes}，低置信与同类重叠框已剔除"


def cross_class_nms_and_anchor_orientation() -> str:
    """跨类高重叠抑制（live+dying）与 anchors<4+nc 的稳健版式判断。"""
    import tempfile
    from pathlib import Path
    frame = _texture(640, 360)
    with tempfile.TemporaryDirectory() as folder:
        meta = Path(folder) / "model_meta.json"
        meta.write_text(
            json.dumps({"imgsz": [800, 800], "nc": 18, "names": {"0": "活怪", "17": "死亡怪物"}}),
            encoding="utf-8",
        )
        profile = _profile()
        profile["model_path"] = str(Path(folder) / "best.onnx")
        profile["meta_path"] = str(meta)
        output = np.zeros((1, 4 + 18, 6), np.float32)
        detector = YoloDetector(profile, session=_FakeSession(output))
        geometry = detector.letterbox(640, 360)
        # 1) live(0) 与 dying(17) 高度重叠：跨类抑制保留高置信活怪框。
        xyxy = np.array(
            [[100.0, 100.0, 200.0, 200.0], [102.0, 101.0, 202.0, 201.0], [300.0, 100.0, 350.0, 150.0]],
            np.float32,
        )
        conf = np.array([0.90, 0.85, 0.70], np.float32)
        cls = np.array([0, 17, 1], np.int64)
        keep = detector._nms(xyxy, conf, cls)  # noqa: SLF001
        if keep != [0, 2]:
            raise AssertionError(f"live+dying 高重叠跨类抑制错误: keep={keep}")
        # 2) anchors=6 < 4+nc=22：必须按 4+nc 判轴，仍能解出 1 个框。
        output[0, 0, 0] = 400.0
        output[0, 1, 0] = 400.0
        output[0, 2, 0] = 100.0
        output[0, 3, 0] = 100.0
        output[0, 4 + 0, 0] = 0.90
        dets = detector._postprocess(output, geometry, 640, 360)  # noqa: SLF001
        if len(dets) != 1 or dets[0].cls != 0:
            raise AssertionError(f"anchors<4+nc 版式解码错误: {dets}")
    return "live+dying 跨类 NMS 保留高分框；anchors=6<4+nc 仍正确解码"


# ---------------------------------------------------------------------------
# 适配层：角色映射 / 排除区 / 异步 / 过期 / 切图
# ---------------------------------------------------------------------------


def _attach_once(adapter: VisionAdapter, frame: np.ndarray, clock: _FakeClock):
    """跑两帧：第一帧让桥接建立参考并产出批次，第二帧把批次挂上 packet。"""
    first = _packet(clock.now)
    adapter.observe(first, frame)
    _wait_result_frame(adapter, 1)
    clock.advance(0.02)
    second = _packet(clock.now)
    adapter.observe(second, frame)
    return second


def role_mapping_and_exclusions() -> str:
    frame = _texture(640, 360)
    profile = _profile()
    detections = (
        Detection(0, 0.9, 90, 90, 110, 130),      # 正常怪：保留
        Detection(1, 0.9, 90, 330, 110, 350),      # 底部 HUD：排除
        Detection(0, 0.9, 100, 250, 300, 355),     # 中心在 HUD 外、43% 框体落入 HUD：排除
        Detection(2, 0.9, 40, 40, 60, 60),         # 小地图内：排除
        Detection(15, 0.6, 290, 100, 310, 160),    # 玩家（右）
        Detection(14, 0.95, 500, 100, 520, 160),   # 玩家（左，分更高）
        Detection(42, 0.99, 200, 200, 220, 240),   # 未声明类别：丢弃
    )
    adapter = VisionAdapter(
        profile,
        detector=_StubDetector(detections),
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        minimap_box_provider=lambda: (10, 10, 120, 90),
        clock=_FakeClock(),
    )
    adapter.start()
    try:
        packet = _attach_once(adapter, frame, adapter._clock)  # noqa: SLF001
    finally:
        adapter.stop()
    if [item["cls"] for item in packet.monsters] != [0]:
        raise AssertionError(f"怪物角色映射/排除区错误: {packet.monsters}")
    player = packet.yolo_player
    if player is None or player["facing"] != "left" or player["cls"] != 14:
        raise AssertionError(f"玩家应取最高分且朝向正确: {player}")
    if player["feet"] != (player["cx"], player["bbox"][3]):
        raise AssertionError("feet 必须是框底中心")
    view = packet.vision
    if view is None or not view.usable_for_attack or view.batch_ts is None:
        raise AssertionError(f"真实命中 + 桥接可信的帧必须可用于攻击判定: {view}")
    if view.batch_frame_id != 1 or view.frame_id != 2:
        raise AssertionError(f"批次帧号配对错误: {view}")
    if any(item["obs_ts"] != view.batch_ts for item in packet.monsters):
        raise AssertionError("obs_ts 必须是批次所属帧的取帧时刻")
    return "怪 1 只（排除区/未知类别已滤），玩家取最高分，obs_ts 对齐批次帧"


def drops_partition_and_exclusions() -> str:
    frame = _texture(640, 360)
    profile = _profile(drop_class_ids=[20])
    detections = (
        Detection(0, 0.9, 90, 90, 110, 130),      # 怪
        Detection(20, 0.9, 200, 100, 220, 130),   # 掉落：保留
        Detection(20, 0.9, 90, 330, 110, 350),    # 底部 HUD：排除
    )
    adapter = VisionAdapter(
        profile,
        detector=_StubDetector(detections),
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        clock=_FakeClock(),
    )
    adapter.start()
    try:
        packet = _attach_once(adapter, frame, adapter._clock)  # noqa: SLF001
    finally:
        adapter.stop()
    if [item["cls"] for item in packet.drops] != [20]:
        raise AssertionError(f"掉落类别分区错误: {packet.drops}")
    if [item["cls"] for item in packet.monsters] != [0]:
        raise AssertionError(f"掉落不应混入怪物列表: {packet.monsters}")
    if packet.drops and packet.drops[0].get("kind") != "drop":
        raise AssertionError("掉落项缺少 kind=drop 标记")
    return "drop class partitioned, HUD exclusion still applied"


def class_roles_from_model_meta() -> str:
    """17 类新模型：按 model_meta.json 的类别名自动认出 14/15/16 是玩家。

    训练集扩类后玩家 id 会整体后移；旧配置把 7/8/9 当玩家，新模型里它们是怪物，
    表现就是「怪物还能识别、YOLO 主角色=无」。
    """
    from perception.yolo import resolve_class_roles

    profile = _profile()
    names = {index: f"怪{index}" for index in range(14)}
    names.update({14: "主角色_左", 15: "主角色_右", 16: "主角色_中"})
    roles = resolve_class_roles(profile, names)
    if roles["source"] != "model_meta":
        raise AssertionError(f"应优先按模型类别名分配角色: {roles['source']}")
    if roles["monsters"] != frozenset(range(14)):
        raise AssertionError(f"怪物类错误: {sorted(roles['monsters'])}")
    if roles["player"] != {14: "left", 15: "right", 16: "center"}:
        raise AssertionError(f"玩家朝向类错误: {roles['player']}")
    # 没有类别名（元数据缺失/旧模型）时退回显式配置，保持旧行为
    fallback = resolve_class_roles(profile, {})
    if fallback["source"] != "profile" or fallback["player"] != {14: "left", 15: "right", 16: "center"}:
        raise AssertionError(f"回退路径错误: {fallback}")
    # 类别名里没有玩家类时不得乱猜成「除掉落外全是怪」
    no_player = resolve_class_roles(profile, {0: "蜗牛", 1: "蓝蜗牛"})
    if no_player["source"] != "profile":
        raise AssertionError(f"认不出玩家类时必须回退显式配置: {no_player}")
    return "17 类模型自动认出玩家 14/15/16；缺元数据/认不出时回退显式配置"


def player_gate_nearest() -> str:
    """主角色「就近优先 + 距离门限」：通用朝向类会命中别的玩家，不能按最高分跳过去。"""
    profile = _profile()
    adapter = VisionAdapter(profile, detector=_StubDetector(()), clock=_FakeClock())
    if adapter._player_gate_min != 220.0:  # noqa: SLF001
        raise AssertionError(f"门限下限应来自配置 220: {adapter._player_gate_min}")
    near = {"cx": 300.0, "cy": 130.0, "score": 0.55}
    far = {"cx": 1180.0, "cy": 300.0, "score": 0.95}
    # 冷启动没有锚点：只能按分数选（此时没有任何「之前在哪」的信息）。
    if adapter._pick_player([near, far], 1000.0) is not far:  # noqa: SLF001
        raise AssertionError("无锚点时应退回按分数选")
    adapter.reset("map_change")
    if adapter._player_anchor is not None:  # noqa: SLF001
        raise AssertionError("reset 必须清掉主角色锚点")
    # 锚定在近处玩家身上后，远处高分候选不得抢走主角色。
    if adapter._pick_player([near], 1000.0) is not near:  # noqa: SLF001
        raise AssertionError("单候选应被接受并锚定")
    if adapter._pick_player([near, far], 1000.05) is not near:  # noqa: SLF001
        raise AssertionError("必须就近优先，不能被高分远端候选抢走")
    # 近处消失、只剩远端：视为没有主角色（宁可无框，不跳框）。
    if adapter._pick_player([far], 1000.10) is not None:  # noqa: SLF001
        raise AssertionError("全部超出就近门限时必须返回 None")
    # 遮挡超过 1s 后锚点过期：重新按分数锚定（否则永远无框）。
    if adapter._pick_player([far], 1001.50) is not far:  # noqa: SLF001
        raise AssertionError("锚点过期后必须重新锚定")
    return "冷启动按分数；锚定后就近优先；全部超门限返回 None；遮挡 >1s 重新锚定"


def async_latest_wins() -> str:
    frame = _texture(640, 360)
    # 本用例验证「每帧都提交」的 latest-wins 语义，显式关闭生产配置里的推理节流。
    profile = _profile(inference_interval_sec=0.0)
    gate = threading.Event()
    stub = _StubDetector((Detection(0, 0.9, 100, 100, 120, 140),), gate=gate)
    clock = _FakeClock()
    adapter = VisionAdapter(
        profile,
        detector=stub,
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        clock=clock,
    )
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), frame)  # 第 1 帧被推理线程取走
        _wait_until(lambda: stub.calls >= 1)        # 并卡在闸门上
        clock.advance(0.02)
        adapter.observe(_packet(clock.now), frame)  # 视觉线程必须立刻返回（不等待推理）
        if stub.calls != 1:
            raise AssertionError(f"闸门关闭期间只应提交 1 次: {stub.calls}")
        gate.set()
        _wait_result_frame(adapter, 2)  # 第 2 帧结果落库（latest-wins）
        clock.advance(0.02)
        packet = _packet(clock.now)
        adapter.observe(packet, frame)
    finally:
        adapter.stop()
    view = packet.vision
    if view is None or view.batch_frame_id != 2:
        raise AssertionError(f"latest-wins 失效，应挂第 2 帧的批次: {view}")
    if not packet.monsters:
        raise AssertionError("批次应已写入 packet.monsters")
    return f"视觉线程未阻塞，latest-wins 生效（挂载批次帧={view.batch_frame_id}）"


def stale_batch_timebase() -> str:
    """_is_stale 必须用 packet.ts 与 batch.ts 比较，而非墙钟/自由时钟。"""
    profile = _profile(max_batch_age_sec=0.5)
    clock = _FakeClock(2000.0)
    adapter = VisionAdapter(
        profile,
        detector=_StubDetector(()),
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        clock=clock,
    )
    adapter._frame_id = 2  # noqa: SLF001
    batch = SimpleNamespace(frame_id=1, ts=1000.0)
    if adapter._is_stale(batch, packet_ts=1000.2):  # noqa: SLF001
        raise AssertionError("wall-clock 与 packet.ts 不同基时不得误判过期")
    if not adapter._is_stale(batch, packet_ts=1000.8):  # noqa: SLF001
        raise AssertionError("packet.ts - batch.ts 超 max_batch_age 应判过期")
    return "stale 判定统一使用 packet.ts 时间基"


def stale_batch_discarded() -> str:
    frame = _texture(640, 360)
    profile = _profile(max_batch_age_sec=0.5)
    stub = _StubDetector((Detection(0, 0.9, 100, 100, 120, 140),))
    clock = _FakeClock()
    adapter = VisionAdapter(
        profile,
        detector=stub,
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        clock=clock,
    )
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), frame)
        _wait_result_frame(adapter, 1)
        clock.advance(0.9)  # 批次已超过 max_batch_age_sec
        packet = _packet(clock.now)
        adapter.observe(packet, frame)
    finally:
        adapter.stop()
    view = packet.vision
    if view is None or view.reset_reason != "stale_batch" or view.usable_for_attack:
        raise AssertionError(f"过期批次必须丢弃并判不可攻击: {view}")
    if packet.monsters or packet.yolo_player:
        raise AssertionError("过期批次不得写入任何框")
    if adapter.dropped != 1:
        raise AssertionError(f"丢弃计数错误: {adapter.dropped}")
    return "超龄批次丢弃、零框、不可用于攻击判定"


def bridge_rebase_keeps_recent_batch() -> str:
    """光流重置后旧批次不在新短窗：仍新鲜时应保框标红，不得整帧清空闪空框。"""
    frame = _texture(640, 360)
    profile = _profile(inference_interval_sec=999.0)
    stub = _StubDetector((Detection(0, 0.9, 100, 100, 120, 140),))
    clock = _FakeClock()
    adapter = VisionAdapter(
        profile,
        detector=stub,
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        clock=clock,
    )
    adapter.start()
    try:
        first = _attach_once(adapter, frame, clock)
        if not first.monsters or not first.vision.usable_for_attack:
            raise AssertionError(f"前置批次应可用: {first.vision}")
        adapter._bridge.reset("low_inliers")  # noqa: SLF001
        clock.advance(0.02)
        adapter.observe(_packet(clock.now), frame)  # 重置帧：flow_unavailable
        clock.advance(0.02)
        packet = _packet(clock.now)
        adapter.observe(packet, frame)  # 偏移取不到，但批次仍新鲜
    finally:
        adapter.stop()
    view = packet.vision
    if view is None or view.reset_reason != "batch_rebased":
        raise AssertionError(f"重置后应标记 batch_rebased: {view}")
    if view.usable_for_attack:
        raise AssertionError("重基准帧不得用于攻击判定")
    if not packet.monsters:
        raise AssertionError("新鲜批次不得整帧清空怪物框（会造成空框闪烁）")
    if adapter.dropped != 0:
        raise AssertionError(f"新鲜批次不应计入丢弃: {adapter.dropped}")
    return "光流重置后新鲜批次保留红框（不可攻击），不清空闪现"


def map_change_drops_inflight() -> str:
    frame = _texture(640, 360)
    profile = _profile()
    gate = threading.Event()
    stub = _StubDetector((Detection(0, 0.9, 100, 100, 120, 140),), gate=gate)
    clock = _FakeClock()
    adapter = VisionAdapter(
        profile,
        detector=stub,
        bridge=InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"])),
        clock=clock,
    )
    adapter.start()
    try:
        adapter.observe(_packet(clock.now), frame)  # 提交旧图帧，推理被闸门挡住
        _wait_until(lambda: stub.calls >= 1)
        adapter.reset("map_change")
        gate.set()
        _wait_result_frame(adapter, 1)  # 切图前提交的在途结果已落库（旧 epoch）
        clock.advance(0.02)
        first = _packet(clock.now)
        adapter.observe(first, frame)
        clock.advance(0.02)
        second = _packet(clock.now)
        adapter.observe(second, frame)
    finally:
        adapter.stop()
    if first.vision is None or first.vision.reset_reason != "map_change":
        raise AssertionError(f"切图帧必须标记 map_change: {first.vision}")
    if first.vision.usable_for_attack or first.monsters:
        raise AssertionError("切图帧不得产出任何框，也不可用于攻击判定")
    # 切图后新提交的批次可以正常挂载，但切图前那一帧的批次绝不能再出现。
    view = second.vision
    if view is not None and view.batch_frame_id == 1:
        raise AssertionError("切图前提交的在途批次不得污染当前帧")
    if adapter.dropped < 1:
        raise AssertionError("在途旧批次必须被计入丢弃")
    return "切图：旧批次与在途结果全部丢弃，重置帧零框"


# ---------------------------------------------------------------------------
# 帧间桥接
# ---------------------------------------------------------------------------


def bridge_translation() -> str:
    profile = _profile()
    bridge = InterframeBridge(profile["flow"], history_frames=int(profile["max_bridge_frames"]))
    base = _texture(640, 360)
    first = bridge.update(1, 1.0, base)
    if first.valid or first.reason != "flow_unavailable":
        raise AssertionError(f"首帧没有参考，必须判 flow_unavailable: {first}")
    moved = _translated(base, 12.0, -6.0)
    step = bridge.update(2, 1.02, moved)
    if not step.valid:
        raise AssertionError(f"平移帧应可信: {step}")
    if abs(step.delta_x - 12.0) > 2.0 or abs(step.delta_y + 6.0) > 2.0:
        raise AssertionError(f"相机位移估计偏差过大: {step}")
    if step.inlier_ratio < float(profile["flow"]["min_inlier_ratio"]):
        raise AssertionError(f"内点率过低: {step}")
    offset = bridge.offset_for(1)
    if offset is None or abs(offset[0] - step.delta_x) > 1e-6:
        raise AssertionError(f"批次帧偏移应为累计位移: {offset}")
    return f"delta=({step.delta_x:.1f},{step.delta_y:.1f})，内点率={step.inlier_ratio:.2f}"


def bridge_reset_rules() -> str:
    profile = _profile()
    params = profile["flow"]
    # 1) 镜头大跳变：清零累计偏移，且跳变前的批次取不到偏移。
    bridge = InterframeBridge(params, history_frames=30, flow=_FakeFlow((5.0, 0.0)))
    bridge.update(1, 1.0, _texture(320, 180))
    bridge.update(2, 1.02, _texture(320, 180, seed=8))
    if bridge.offset_for(1) is None:
        raise AssertionError("正常累积阶段应能取到偏移")
    bridge.reset("teleport")
    if bridge.offset_for(1) is not None:
        raise AssertionError("reset 后旧批次必须取不到偏移")
    jump = InterframeBridge(params, history_frames=30, flow=_FakeFlow((200.0, 0.0)))
    jump.update(1, 1.0, _texture(320, 180))
    step = jump.update(2, 1.02, _texture(320, 180))
    if step.valid or step.reason != "camera_jump":
        raise AssertionError(f"大跳变必须判 camera_jump: {step}")
    if jump.offset_for(1) is not None:
        raise AssertionError("跳变后旧批次必须取不到偏移（禁止跨事件桥接）")

    # 2) 内点率过低：位移随列发散，中位数附近几乎没有内点。
    spread = InterframeBridge(params, history_frames=30, flow=_SpreadFlow())
    spread.update(1, 1.0, _texture(320, 180))
    step = spread.update(2, 1.02, _texture(320, 180))
    if step.valid or step.reason != "low_inliers":
        raise AssertionError(f"内点率过低必须重置: {step}")

    # 3) 累计偏移越界：超过 max_offset_px 视为过期批次。
    tight = dict(params)
    tight["max_offset_px"] = 8.0
    overflow = InterframeBridge(tight, history_frames=30, flow=_FakeFlow((5.0, 0.0)))
    overflow.update(1, 1.0, _texture(320, 180))
    overflow.update(2, 1.02, _texture(320, 180))
    overflow.update(3, 1.04, _texture(320, 180))
    if overflow.offset_for(1) is not None:
        raise AssertionError("累计偏移越界必须判过期并重置")
    return "camera_jump / low_inliers / offset_overflow 三类重置均生效"


def bridge_rebase_on_new_batch() -> str:
    profile = _profile()
    bridge = InterframeBridge(
        profile["flow"], history_frames=30, flow=_FakeFlow((5.0, 0.0))
    )
    frame = _texture(320, 180)
    for index in range(1, 6):
        bridge.update(index, 1.0 + 0.02 * index, frame)
    long_offset = bridge.offset_for(1)
    if long_offset is None or abs(long_offset[0] - 20.0) > 1e-6:
        raise AssertionError(f"长窗偏移应等于累计位移: {long_offset}")
    short_offset = bridge.offset_for(4)
    if short_offset is None or abs(short_offset[0] - 5.0) > 1e-6:
        raise AssertionError(f"新关键帧偏移应只覆盖短窗: {short_offset}")
    if bridge.offset_for(2) is not None:
        raise AssertionError("关键帧切换后，更早的累计链必须整体丢弃")
    return "新批次到达即切换关键帧，旧累计链丢弃（无长窗漂移）"


def provider_selection() -> str:
    """执行器选择：DirectML 可用则优先且带 options；不可用则退回 CPU 并记录回退。"""
    import sys
    import types as _types

    from perception.yolo import YoloDetector

    created: list[list] = []

    def _install(available: list[str]):
        module = _types.ModuleType("onnxruntime")

        class _Session:
            def __init__(self, path, providers):
                created.append(list(providers))
                self._providers = [p if isinstance(p, str) else p[0] for p in providers]

            def get_inputs(self):
                return [SimpleNamespace(name="images", shape=[1, 3, 800, 800])]

            def get_providers(self):
                return self._providers

        module.get_available_providers = lambda: list(available)
        module.InferenceSession = _Session
        previous = sys.modules.get("onnxruntime")
        sys.modules["onnxruntime"] = module
        return previous

    previous = sys.modules.get("onnxruntime")
    try:
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "best.onnx"
            model.write_bytes(b"x")
            profile = _profile()
            profile["model_path"] = str(model)
            profile["providers"] = ["DmlExecutionProvider", "CPUExecutionProvider"]
            profile["provider_options"] = {"DmlExecutionProvider": {"device_id": 0}}

            # 场景 A：只有 CPU 可用 → 跳过 DML，退回 CPU 且不抛异常。
            sys.modules["onnxruntime"] = None
            previous = _install(["CPUExecutionProvider"])
            created.clear()
            fallback = YoloDetector(profile)
            if fallback.active_providers != ("CPUExecutionProvider",):
                raise AssertionError(f"应退回 CPU: {fallback.active_providers}")
            if fallback.provider_fallback != ("DmlExecutionProvider",):
                raise AssertionError(f"回退项未记录: {fallback.provider_fallback}")
            if "已退回" not in fallback.provider_note:
                raise AssertionError(f"回退提示缺失: {fallback.provider_note}")
            if created[-1] != ["CPUExecutionProvider"]:
                raise AssertionError(f"不可用执行器不应传给 ort: {created[-1]}")

            # 场景 B：DML 可用 → 优先选中，并把 device_id 作为 options 传入。
            sys.modules["onnxruntime"] = None
            previous = _install(["DmlExecutionProvider", "CPUExecutionProvider"])
            created.clear()
            prefer = YoloDetector(profile)
            if prefer.active_providers != ("DmlExecutionProvider", "CPUExecutionProvider"):
                raise AssertionError(f"应优先 DML: {prefer.active_providers}")
            if prefer.provider_fallback:
                raise AssertionError(f"可用时不应记录回退: {prefer.provider_fallback}")
            if created[-1][0] != ("DmlExecutionProvider", {"device_id": 0}):
                raise AssertionError(f"provider options 未传递: {created[-1]}")
            if created[-1][1] != "CPUExecutionProvider":
                raise AssertionError(f"CPU 兜底应保持字符串形式: {created[-1]}")
    finally:
        if previous is None:
            sys.modules.pop("onnxruntime", None)
        else:
            sys.modules["onnxruntime"] = previous
    return "DML 可用时优先并传 device_id；不可用时退回 CPU 并记录回退"


_OFFLINE_TESTS = (
    ("contract", contract_defaults),
    ("letterbox", letterbox_roundtrip),
    ("decode_nms", decode_and_nms),
    ("cross_nms_orientation", cross_class_nms_and_anchor_orientation),
    ("roles", role_mapping_and_exclusions),
    ("class_roles", class_roles_from_model_meta),
    ("player_gate", player_gate_nearest),
    ("drops", drops_partition_and_exclusions),
    ("async", async_latest_wins),
    ("stale_timebase", stale_batch_timebase),
    ("stale", stale_batch_discarded),
    ("bridge_rebased_keep", bridge_rebase_keeps_recent_batch),
    ("map_reset", map_change_drops_inflight),
    ("bridge_flow", bridge_translation),
    ("bridge_resets", bridge_reset_rules),
    ("bridge_rebase", bridge_rebase_on_new_batch),
    ("providers", provider_selection),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4.1 视觉自检（离线）")
    parser.add_argument("--only", choices=[name for name, _ in _OFFLINE_TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
        if args.only and name != args.only:
            continue
        try:
            detail = test()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
