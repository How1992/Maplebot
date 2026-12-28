"""第 1 层 YOLO(ONNX) 推理（T4.1）：letterbox 预处理 + 解码 + 按类 NMS。

本模块只做「一帧图像 → 一批检测框」：不含线程、不含时间基、不做任何业务决策；
异步推理线程在 ``perception/vision.py``，帧间桥接在 ``perception/interframe_bridge.py``。

约定：
- 输入帧是采集侧原样的 BGR 图（ROI 裁切后），输出坐标一律换算回**该帧像素坐标系**；
- 模型输出是 ultralytics 的裸张量 ``[1, 4 + nc, anchors]``（**不含 NMS**），
  因此解码与 NMS 在本模块内完成；
- 阈值与类别角色映射全部来自 ``config/vision_profile.json``，缺字段直接报错，不兜底默认值；
- 尺寸缩放一律 half-up（对照表 五-6①），禁用 Python ``round()``。
"""

from __future__ import annotations

import ast
import json
import time

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from perception.minimap_geometry import half_up

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "vision_profile.json"

_REQUIRED_KEYS = (
    "model_path",
    "meta_path",
    "providers",
    "imgsz",
    "conf_threshold",
    "nms_iou",
    "max_det",
    "monster_class_ids",
    "player_facing",
    "hud_exclusion_rect",
    "exclude_minimap",
    "inference_interval_sec",
    "max_batch_age_sec",
    "max_bridge_frames",
    "attack_bridge_tolerance_px",
    "flow",
)
_REQUIRED_FLOW_KEYS = (
    "width",
    "preset",
    "grid_step",
    "inlier_tolerance_px",
    "min_inlier_ratio",
    "camera_jump_px",
    "max_offset_px",
)
# ultralytics letterbox 的填充色（灰）；与训练侧一致，不要改。
_PAD_VALUE = 114


def load_vision_profile(path: Path | str | None = None) -> dict:
    """读取视觉配置；缺字段直接报错，不在代码里兜底默认值。"""
    target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    profile = json.loads(target.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_KEYS if key not in profile]
    if missing:
        raise ValueError(f"vision_profile 缺少字段: {missing}")
    flow = profile.get("flow")
    if not isinstance(flow, dict):
        raise ValueError("vision_profile.flow 必须是对象")
    missing_flow = [key for key in _REQUIRED_FLOW_KEYS if key not in flow]
    if missing_flow:
        raise ValueError(f"vision_profile.flow 缺少字段: {missing_flow}")
    return profile


# 角色关键词：WZ_YOLO_Generator 的固定命名是「怪物名… + 主角色_左/右/中（+ 掉落物）」。
_PLAYER_HINTS = ("主角色", "player")
_PLAYER_TAGS = (("left", ("左", "left")), ("right", ("右", "right")), ("center", ("中", "center")))
_DROP_HINTS = ("掉落", "drop")
_DYING_HINTS = ("死亡", "尸体", "dying", "dead", "corpse")
_NON_MONSTER_HINTS = ("宠物", "pet", "npc", "传送门", "portal", "血条", "ui")


def resolve_class_roles(profile: dict, class_names: dict[int, str] | None) -> dict:
    """按模型自带类别名分配「怪物 / 掉落 / 死亡怪物 / 玩家左右中」，换模型不必手改 class id。

    为什么必须自动：训练集换一份（例如从 10 类扩到 17 类），玩家类的 id 会整体后移。
    旧配置把 7/8/9 当玩家，新模型里 7/8/9 却是怪物——实测表现是「怪物还能识别，
    但 YOLO 主角色=无」，而且那几类怪物还会被当成玩家吞掉。
    新模型还多出「死亡怪物」类（18 类）：必须识别为 dying 而不是 live 怪，
    否则战斗会把尸体当活怪打（空挥/浪费技能）。

    类别名来自 ``YoloDetector.class_names``（优先 model_meta.json，其次 ONNX 内嵌
    metadata）；认不出玩家类时退回 ``vision_profile.json`` 的显式 id，保持旧行为。
    """
    monsters = frozenset(int(value) for value in profile["monster_class_ids"])
    drops = frozenset(int(value) for value in (profile.get("drop_class_ids") or ()))
    dying = frozenset(int(value) for value in (profile.get("dying_class_ids") or ()))
    player = {int(key): str(value) for key, value in dict(profile["player_facing"]).items()}
    if not class_names:
        return {
            "monsters": monsters,
            "drops": drops,
            "dying": dying,
            "player": player,
            "source": "profile",
        }
    named_monsters: set[int] = set()
    named_drops: set[int] = set()
    named_dying: set[int] = set()
    named_player: dict[int, str] = {}
    for cls, name in class_names.items():
        text = str(name or "").strip()
        lowered = text.lower()
        if any(hint in lowered for hint in _DROP_HINTS):
            named_drops.add(int(cls))
            continue
        if any(hint in lowered for hint in _PLAYER_HINTS):
            facing = "center"
            for tag, keys in _PLAYER_TAGS:
                if any(key in lowered for key in keys):
                    facing = tag
                    break
            named_player[int(cls)] = facing
            continue
        if any(hint in lowered for hint in _NON_MONSTER_HINTS):
            continue
        if any(hint in lowered for hint in _DYING_HINTS):
            named_dying.add(int(cls))
            continue
        named_monsters.add(int(cls))
    if not named_player:
        # 类别名里完全没有玩家类：说明这不是同一套命名，退回显式配置而不是乱猜。
        return {
            "monsters": monsters,
            "drops": drops,
            "dying": dying,
            "player": player,
            "source": "profile",
        }
    return {
        "monsters": frozenset(named_monsters),
        "drops": frozenset(named_drops),
        "dying": frozenset(named_dying),
        "player": named_player,
        "source": "model_meta",
    }


def resolve_model_file(model_path: Path) -> Path:
    """把用户填的模型路径解析成实际 ONNX 文件（换模型不必记死路径格式）。

    支持：
    - ``.../best.onnx``：直接使用；
    - ``.../best.pt``：自动改找同目录同名的 ``.onnx``；
    - 模型运行目录（含 ``weights/best.onnx``，或直接含 ``best.onnx``）；
    - 模型根目录（如 ``D:/Xmapauto/moxing``）：取最新修改的 ``*.onnx``。
    """
    path = Path(str(model_path))
    if path.is_file():
        if path.suffix.lower() == ".onnx":
            return path
        if path.suffix.lower() == ".pt":
            candidate = path.with_suffix(".onnx")
            if candidate.is_file():
                return candidate
        return path
    if not path.is_dir():
        return path
    direct = (
        path / "weights" / "best.onnx",
        path / "weights" / "last.onnx",
        path / "best.onnx",
        path / "last.onnx",
    )
    for candidate in direct:
        if candidate.is_file():
            return candidate
    for pattern in ("weights/*.onnx", "*.onnx", "**/weights/best.onnx", "**/*.onnx"):
        found = sorted(
            (item for item in path.glob(pattern) if item.is_file()),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if found:
            return found[0]
    return path


@dataclass(frozen=True)
class Detection:
    """一个检测框（帧像素坐标系，左上角原点）。"""

    cls: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def shifted(self, dx: float, dy: float, width: int, height: int) -> "Detection":
        """整体平移并裁到帧内（桥接用；位移只服务渲染连续性）。"""
        return Detection(
            cls=self.cls,
            score=self.score,
            x1=min(max(self.x1 + dx, 0.0), float(width)),
            y1=min(max(self.y1 + dy, 0.0), float(height)),
            x2=min(max(self.x2 + dx, 0.0), float(width)),
            y2=min(max(self.y2 + dy, 0.0), float(height)),
        )


@dataclass(frozen=True)
class DetectionBatch:
    """一帧的推理结果；``infer_ms`` 含预处理与后处理，直接喂 HUD 三路耗时条。"""

    detections: tuple[Detection, ...]
    infer_ms: float
    frame_size: tuple[int, int]
    class_names: dict[int, str]


@dataclass(frozen=True)
class _Letterbox:
    """letterbox 几何：缩放比 + 左/上填充（还原坐标时用）。"""

    ratio: float
    left: int
    top: int
    new_width: int
    new_height: int


class YoloDetector:
    """ONNX 检测器。``session`` 可注入（单测用假会话，不依赖模型文件）。

    ``providers`` 按配置顺序尝试，不可用的执行器自动跳过并记录到 ``provider_fallback``；
    实际生效的执行器见 ``active_providers``。DirectML 缺失时退回 CPU，不会启动失败。
    """

    def __init__(self, profile: dict, *, session=None) -> None:
        self._conf = float(profile["conf_threshold"])
        self._iou = float(profile["nms_iou"])
        self._cross_iou = float(profile.get("cross_class_nms_iou", self._iou))
        self._max_det = max(1, int(profile["max_det"]))
        self._model_path = resolve_model_file(Path(str(profile["model_path"])))
        self._imgsz_fallback = int(profile["imgsz"])
        self._missing_providers: tuple[str, ...] = ()
        self._session = session if session is not None else self._create_session(profile)
        self._onnx_meta = self._read_model_metadata(self._session)
        if str(self._onnx_meta.get("end2end", "")).strip().lower() in ("true", "1"):
            raise ValueError(
                "ONNX 模型为端到端 NMS 导出（end2end=True），当前只支持裸输出；"
                "请用 end2end=False 重新导出"
            )
        self._input_name, self._imgsz = self._resolve_input(self._session)
        # 预处理复用缓冲：避免每帧分配 800×800 canvas 与 23MB float32 张量。
        self._canvas: np.ndarray | None = None
        self._tensor: np.ndarray | None = None
        self._canvas_geometry: tuple[int, int, int, int] | None = None
        self._class_names = self._load_class_names(str(profile.get("meta_path") or ""))
        meta_nc = self._load_meta_nc(str(profile.get("meta_path") or ""))
        if meta_nc is None and self._class_names:
            meta_nc = len(self._class_names)
        self._expected_channels = 4 + int(meta_nc) if meta_nc and int(meta_nc) > 0 else None
        self.active_providers: tuple[str, ...] = tuple(
            str(name) for name in (getattr(self._session, "get_providers", lambda: ())() or ())
        )
        self.last_error = ""

    # ---- 只读状态 -------------------------------------------------------

    @property
    def imgsz(self) -> int:
        return self._imgsz

    @property
    def model_path(self) -> str:
        """解析后的实际 ONNX 路径（支持从模型目录 / .pt 自动定位）。"""
        return str(self._model_path)

    @property
    def provider_fallback(self) -> tuple[str, ...]:
        """配置里要求但当前环境不可用、已被跳过的执行器。"""
        return self._missing_providers

    @property
    def provider_note(self) -> str:
        """一行人类可读的执行器状态，供启动日志与 HUD 显示。"""
        active = "+".join(self.active_providers) or "unknown"
        if not self._missing_providers:
            return active
        return f"{active}（缺少 {'/'.join(self._missing_providers)}，已退回）"

    # ---- 构造辅助 -------------------------------------------------------

    def _create_session(self, profile: dict):
        if not self._model_path.is_file():
            raise FileNotFoundError(f"ONNX 模型不存在: {self._model_path}")
        import onnxruntime as ort

        wanted = [str(item) for item in profile["providers"]]
        available = set(ort.get_available_providers())
        usable = [name for name in wanted if name in available]
        self._missing_providers = tuple(name for name in wanted if name not in available)
        if not usable:
            # 配置里的执行器一个都没有：退回 CPU，绝不因为换后端而启动失败。
            usable = ["CPUExecutionProvider"]
            self._missing_providers = tuple(wanted) or ("CPUExecutionProvider",)
        options = profile.get("provider_options") or {}
        providers: list = []
        for name in usable:
            entry = options.get(name) if isinstance(options, dict) else None
            providers.append((name, dict(entry)) if isinstance(entry, dict) and entry else name)
        session_kwargs: dict = {}
        session_cfg = profile.get("session_options") or {}
        make_options = getattr(ort, "SessionOptions", None)
        if callable(make_options):
            try:
                sess_options = make_options()
                intra = int(session_cfg.get("intra_op_num_threads", 2))
                sess_options.intra_op_num_threads = max(1, intra)
                sess_options.inter_op_num_threads = 1
                session_kwargs["sess_options"] = sess_options
            except Exception:
                session_kwargs = {}
        return ort.InferenceSession(str(self._model_path), providers=providers, **session_kwargs)

    def _resolve_input(self, session) -> tuple[str, int]:
        inputs = session.get_inputs()
        if not inputs:
            raise ValueError("ONNX 模型没有输入张量")
        shape = list(inputs[0].shape)
        imgsz = None
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            imgsz = int(shape[2])
        if imgsz is None:
            # 动态尺寸模型：优先读 ONNX 内嵌 metadata 的 imgsz，再退配置兜底。
            imgsz = self._parse_meta_imgsz((self._onnx_meta or {}).get("imgsz"))
        return str(inputs[0].name), imgsz if imgsz is not None else self._imgsz_fallback

    @staticmethod
    def _read_model_metadata(session) -> dict:
        """读取 ONNX 内嵌 metadata（Ultralytics 导出会写 names/imgsz/end2end）。"""
        getter = getattr(session, "get_modelmeta", None)
        if not callable(getter):
            return {}
        try:
            meta = getter()
            raw = getattr(meta, "custom_metadata_map", None)
        except Exception:
            return {}
        return {str(key): str(value) for key, value in dict(raw or {}).items()}

    @staticmethod
    def _parse_meta_imgsz(value) -> int | None:
        if not value:
            return None
        for parser in (ast.literal_eval, json.loads):
            try:
                parsed = parser(str(value))
            except Exception:
                continue
            if isinstance(parsed, (list, tuple)) and parsed:
                try:
                    number = int(parsed[0])
                except (TypeError, ValueError):
                    continue
                if number > 0:
                    return number
            elif isinstance(parsed, (int, float)) and int(parsed) > 0:
                return int(parsed)
        return None

    @property
    def class_names(self) -> dict[int, str]:
        """模型自带类别名（model_meta.json 或 ONNX 内嵌 metadata）；缺失时为空 dict。"""
        return dict(self._class_names)

    @staticmethod
    def _parse_names_payload(names) -> dict[int, str]:
        if isinstance(names, dict):
            result: dict[int, str] = {}
            for key, value in names.items():
                try:
                    result[int(key)] = str(value)
                except (TypeError, ValueError):
                    continue
            return result
        if isinstance(names, (list, tuple)):
            return {index: str(value) for index, value in enumerate(names)}
        return {}

    def _meta_candidates(self, meta_path: str) -> list[Path]:
        candidates: list[Path] = []
        if meta_path:
            candidates.append(Path(meta_path))
        candidates.append(self._model_path.with_name("model_meta.json"))
        seen: set[str] = set()
        unique: list[Path] = []
        for target in candidates:
            key = str(target)
            if key in seen:
                continue
            seen.add(key)
            unique.append(target)
        return unique

    def _load_meta_nc(self, meta_path: str) -> int | None:
        """从模型元数据读取类别总数 ``nc``（orientation 判定优先于锚点数）。"""
        for target in self._meta_candidates(meta_path):
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict):
                try:
                    nc = int(payload.get("nc", 0))
                except (TypeError, ValueError):
                    nc = 0
                if nc > 0:
                    return nc
        return None

    def _load_class_names(self, meta_path: str) -> dict[int, str]:
        """类别名来源：显式 meta_path → 模型旁 model_meta.json → ONNX 内嵌 metadata。"""
        for target in self._meta_candidates(meta_path):
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict):
                result = self._parse_names_payload(payload.get("names"))
                if result:
                    return result
        embedded = (self._onnx_meta or {}).get("names")
        if embedded:
            for parser in (ast.literal_eval, json.loads):
                try:
                    parsed = parser(str(embedded))
                except Exception:
                    continue
                result = self._parse_names_payload(parsed)
                if result:
                    return result
        return {}

    # ---- 推理 -----------------------------------------------------------

    def detect(self, frame: np.ndarray) -> DetectionBatch:
        """一帧 → 一批检测框；异常交给调用方（适配层负责不让泵线程死掉）。"""
        started = time.perf_counter()
        height, width = int(frame.shape[0]), int(frame.shape[1])
        tensor, geometry = self._preprocess(frame)
        outputs = self._session.run(None, {self._input_name: tensor})
        detections = self._postprocess(outputs[0], geometry, width, height)
        return DetectionBatch(
            detections=detections,
            infer_ms=(time.perf_counter() - started) * 1000.0,
            frame_size=(width, height),
            class_names=dict(self._class_names),
        )

    def letterbox(self, width: int, height: int) -> _Letterbox:
        """等比缩放 + 居中填充到 ``imgsz`` 正方形（half-up 取整）。"""
        imgsz = self._imgsz
        ratio = min(imgsz / float(height), imgsz / float(width))
        new_width = max(1, min(imgsz, half_up(width * ratio)))
        new_height = max(1, min(imgsz, half_up(height * ratio)))
        # 与 ultralytics 一致：填充取「居中 − 0.1」再取整，避免 .5 被银行家舍入带偏。
        left = half_up((imgsz - new_width) / 2.0 - 0.1)
        top = half_up((imgsz - new_height) / 2.0 - 0.1)
        return _Letterbox(ratio, left, top, new_width, new_height)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, _Letterbox]:
        height, width = int(frame.shape[0]), int(frame.shape[1])
        geometry = self.letterbox(width, height)
        imgsz = self._imgsz
        if (
            self._canvas is None
            or self._tensor is None
            or self._canvas.shape != (imgsz, imgsz, 3)
            or self._tensor.shape != (1, 3, imgsz, imgsz)
        ):
            self._canvas = np.full((imgsz, imgsz, 3), _PAD_VALUE, np.uint8)
            self._tensor = np.empty((1, 3, imgsz, imgsz), np.float32)
            self._canvas_geometry = None
        canvas = self._canvas
        tensor = self._tensor
        geometry_key = (geometry.new_width, geometry.new_height, geometry.left, geometry.top)
        if geometry_key != self._canvas_geometry:
            # 画面比例变化时才重置画布；常规固定比例下每帧只覆盖有效区域。
            canvas.fill(_PAD_VALUE)
            self._canvas_geometry = geometry_key
        resized = cv2.resize(
            frame, (geometry.new_width, geometry.new_height), interpolation=cv2.INTER_LINEAR
        )
        canvas[
            geometry.top : geometry.top + geometry.new_height,
            geometry.left : geometry.left + geometry.new_width,
        ] = resized
        # 直接写入复用的 NCHW float32 张量：BGR→RGB 同时归一化，跳过临时数组。
        plane = tensor[0]
        plane[0] = canvas[:, :, 2]
        plane[1] = canvas[:, :, 1]
        plane[2] = canvas[:, :, 0]
        plane /= 255.0
        return tensor, geometry

    def _postprocess(
        self,
        output,
        geometry: _Letterbox,
        width: int,
        height: int,
    ) -> tuple[Detection, ...]:
        raw = np.asarray(output, dtype=np.float32)
        if raw.ndim == 3:
            raw = raw[0]
        if raw.ndim != 2:
            return ()
        rows, cols = raw.shape
        if rows < 5 and cols < 5:
            return ()
        # 兼容两种导出版式：[4+nc, anchors]（Ultralytics 默认）与 [anchors, 4+nc]。
        # 有模型类别数 nc 时按 4+nc 精确判轴，避免 anchors < 4+nc 时被大小关系误导转置。
        expected = self._expected_channels
        if expected is not None and expected >= 5:
            if rows == expected and cols != expected:
                raw = raw.T
            elif cols == expected:
                pass
            elif cols < 5 <= rows:
                raw = raw.T
            elif rows < cols:
                raw = raw.T
        else:
            if cols < 5 <= rows:
                raw = raw.T
            elif rows < cols:
                raw = raw.T
        if raw.shape[0] == 0 or raw.shape[1] < 5:
            return ()
        boxes = raw[:, :4]
        scores = raw[:, 4:]
        cls = scores.argmax(axis=1)
        conf = scores.max(axis=1)
        mask = conf >= self._conf
        if not bool(mask.any()):
            return ()
        boxes, cls, conf = boxes[mask], cls[mask], conf[mask]
        xyxy = np.empty((boxes.shape[0], 4), np.float32)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
        keep = self._nms(xyxy, conf, cls)
        if not keep:
            return ()
        ratio = geometry.ratio
        xyxy[:, 0] = (xyxy[:, 0] - geometry.left) / ratio
        xyxy[:, 1] = (xyxy[:, 1] - geometry.top) / ratio
        xyxy[:, 2] = (xyxy[:, 2] - geometry.left) / ratio
        xyxy[:, 3] = (xyxy[:, 3] - geometry.top) / ratio
        np.clip(xyxy[:, 0], 0.0, float(width), out=xyxy[:, 0])
        np.clip(xyxy[:, 2], 0.0, float(width), out=xyxy[:, 2])
        np.clip(xyxy[:, 1], 0.0, float(height), out=xyxy[:, 1])
        np.clip(xyxy[:, 3], 0.0, float(height), out=xyxy[:, 3])
        return tuple(
            Detection(
                cls=int(cls[index]),
                score=float(conf[index]),
                x1=float(xyxy[index, 0]),
                y1=float(xyxy[index, 1]),
                x2=float(xyxy[index, 2]),
                y2=float(xyxy[index, 3]),
            )
            for index in keep
        )

    def _nms(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> list[int]:
        """按类贪心 NMS + 可选跨类高重叠抑制；返回置信度降序、截断 ``max_det`` 的下标。"""
        keep: list[int] = []
        for value in np.unique(cls):
            index = np.nonzero(cls == value)[0]
            index = index[np.argsort(-conf[index])]
            while index.size:
                current = int(index[0])
                keep.append(current)
                if index.size == 1:
                    break
                rest = index[1:]
                ious = _iou(xyxy[current], xyxy[rest])
                index = rest[ious <= self._iou]
        keep.sort(key=lambda item: -float(conf[item]))
        if self._cross_iou <= 0.0 or len(keep) <= 1:
            return keep[: self._max_det]
        final: list[int] = []
        for current in keep:
            if final:
                ious = _iou(xyxy[current], xyxy[np.asarray(final, dtype=np.intp)])
                if bool(np.any(ious >= self._cross_iou)):
                    continue
            final.append(current)
            if len(final) >= self._max_det:
                break
        return final


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    union = area + areas - inter
    return inter / np.maximum(union, 1e-6)
