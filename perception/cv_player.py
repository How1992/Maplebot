"""第 1 层 CV 人物定位适配层（T4.2）。

内部调用 vendor 源码基线 ``src/vision/player_localizer.py`` 的 ``PlayerLocalizer``，
不改写源码；对外只写主方案契约 ``ObservationPacket.cv_player``。

职责：
- 脚底 ``(cx, cy)`` + bbox + 朝向（vendor 内置双门限滞后与攻击动作锁）；
- 与同一帧的 ``ObservationPacket.yolo_player`` 互证朝向：YOLO 为主、CV 兜底，
  本层只输出双方朝向与 ``facing_agree``，不做业务裁决；
- **缺模板优雅降级**：模板目录不存在/为空时 ``available=False``，``cv_player`` 恒为 None，
  绝不阻塞 YOLO 主链路与预览面板（已实测 vendor 缺模板时 0.2ms 返回未命中）。

线程模型（感知不阻塞控制）：
- 与 YOLO 同构：视觉线程只提交帧（latest-wins）并取最新结果，定位在独立线程内完成；
- 结果带「被定位那一帧」的取帧时刻 ``obs_ts``，超龄直接丢弃；切图用 epoch 丢弃在途结果；
- :meth:`CvPlayerAdapter.lock_facing` 供第 4 层 Combat 锁朝向：能立刻拿到本地化器就立刻加锁，
  否则登记为待应用请求，由工作线程在下一次定位前应用——**调用方永不被阻塞**。
"""

from __future__ import annotations

import json
import math
import threading
import time

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import cv2

from contracts import ObservationPacket
from logbus import get_bus
from perception.minimap_geometry import half_up
from perception.timing import PerceptionTimings
from perception.yolo import load_vision_profile

_REQUIRED_KEYS = (
    "template_dir",
    "inference_interval_sec",
    "max_result_age_sec",
    "attack_lock_sec",
)
# 判定「模板目录可用」的标志文件：三者任一存在即认为该目录含标定产物。
_TEMPLATE_MARKERS = ("player_nametag.png", "player_feature_right.png", "player_body.png")
# 屏幕顶部系统横幅（如 "Welcome to Scania!"）会被名牌匹配误认成玩家，
# 顶部这一段整行排除；脚底落在这么高也不可能是可见角色。
_TOP_EXCLUSION_RATIO = 0.036
# 标定器额外写的脚底补丁（vendor 不认这个文件，只在适配层消费）。
_CALIBRATION_FILE = "player_calibration.json"
# vendor 自带的排障日志（名牌诊断/黄点不一致/锚点重建），接进总线才看得见。
_LOG = get_bus()


@dataclass(frozen=True)
class _Job:
    epoch: int
    frame_id: int
    ts: float
    frame: np.ndarray
    # 与参考 lab 一致：每帧把 HUD/小地图等 UI 区域送给源码排除，避免人物匹配误命中。
    regions: tuple[dict, ...] = ()
    # 与小地图/世界同帧的上下文；world_camera 模式靠它做背景光流 + 镜头反推连续跟随。
    context: dict | None = None


@dataclass(frozen=True)
class _CvResult:
    """一次定位结果；``ts`` 是**被定位那一帧**的取帧时刻。"""

    epoch: int
    frame_id: int
    ts: float
    found: bool
    feet: tuple[float, float] | None
    bbox: tuple[int, int, int, int] | None
    facing: str
    source: str
    fresh: bool
    matched: bool
    elapsed_ms: float
    # 预览叠加需要「标定框」本身，而不是只有脚底：
    # ``feature_bbox`` 是 vendor 自己给的朝向特征框，``nametag_bbox`` 由标定数据换算。
    feature_bbox: tuple[int, int, int, int] | None = None
    nametag_bbox: tuple[float, float, float, float] | None = None
    # (右, 左) 特征分：两者接近 = 特征左右对称，朝向只能靠 YOLO 兜底。
    facing_scores: tuple[float, float] = (0.0, 0.0)
    # vendor 的瞬移/重定位不确定标志：为 True 时估算位置不可信，不得当攻击锚点。
    conflicted: bool = False


def resolve_template_dir(base: Path) -> tuple[Path | None, str]:
    """解析模板目录，兼容 web lab 的 ``current.json → sets/<version>`` 版本化布局。

    返回 ``(目录, 布局说明)``；找不到可用模板时返回 ``(None, 原因)``。
    """
    if not base.is_dir():
        return None, f"templates_missing:{base}"
    if any((base / name).is_file() for name in _TEMPLATE_MARKERS):
        return base, "direct"
    pointers = [base / "current.json"] + sorted(base.glob("*/current.json"))
    for pointer in pointers:
        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        version = payload.get("set") if isinstance(payload, dict) else None
        if not isinstance(version, str) or not version:
            continue
        target = pointer.parent / "sets" / version
        if any((target / name).is_file() for name in _TEMPLATE_MARKERS):
            return target, "lab_set"
    return None, f"templates_missing:{base}"


class CvPlayerAdapter:
    """CV 人物定位 → ``ObservationPacket.cv_player``。

    ``localizer`` / ``clock`` 可注入（离线单测不依赖模板与真实时间）。
    """

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        timings: PerceptionTimings | None = None,
        localizer=None,
        clock=None,
        project_root: Path | str | None = None,
        minimap_box_provider=None,
        context_provider=None,
    ) -> None:
        config = dict(profile) if profile is not None else load_vision_profile(profile_path)
        section = config.get("cv_player")
        if not isinstance(section, dict):
            raise ValueError("vision_profile 缺少 cv_player 段")
        missing = [key for key in _REQUIRED_KEYS if key not in section]
        if missing:
            raise ValueError(f"vision_profile.cv_player 缺少字段: {missing}")

        self._timings = timings if timings is not None else PerceptionTimings()
        # 排除区（与参考 lab 一致）：HUD 归一化带 + 小地图内画布框 + 可选外部基准区。
        # 只影响源码人物匹配，不改 ObservationPacket/WorldState 语义。
        self._hud_exclusion_rect = config.get("hud_exclusion_rect")
        self._exclude_minimap = bool(config.get("exclude_minimap", False))
        raw_base = section.get("recognition_exclusion_regions")
        if raw_base is None:
            raw_base = config.get("recognition_exclusion_regions")
        self._base_exclusion_regions = tuple(
            dict(item) for item in (raw_base or ()) if isinstance(item, dict)
        )
        self._minimap_box_provider = minimap_box_provider
        self._held_minimap_box: tuple[int, int, int, int] | None = None
        # 参考源码的跟随核心：遮挡期靠与小地图同帧的上下文
        # （world/steps/map_id/world_screen_scale/horizontal_moving）外推屏幕位置，
        # 并拒绝与黄点/镜头运动不符的误匹配。
        self._context_provider = context_provider
        # 跟随模式与「有没有上下文」解耦：源码默认 legacy（拍黄点世界位移），
        # world_camera 还会用背景光流反推镜头，属实验特性，需显式开启。
        self._localization_mode = str(section.get("player_localization_mode", "legacy"))
        self._clock = clock if clock is not None else time.perf_counter
        self._interval = max(0.0, float(section["inference_interval_sec"]))
        self._max_age = float(section["max_result_age_sec"])
        self._lock_sec = float(section["attack_lock_sec"])
        # 跳变门禁：单帧位移超过「最大速度 × dt + 余量」判为误匹配并丢弃。
        # vendor 的投票拒绝依赖 world 上下文，本层再做一道独立兜底（遮挡期误匹配
        # 会把框甩到很远甚至画面外）。老配置不写也能跑。
        self._max_step_speed = float(section.get("max_step_speed_px_per_sec", 900.0))
        self._max_step_min = float(section.get("max_step_min_px", 90.0))
        # CV 框与同帧 YOLO 框的允许偏差：超过说明至少一方认错了人，
        # CV 仍可画（虚线），但不再当融合/攻击锚点（payload.conflicted）。
        self._cv_yolo_max_gap = float(section.get("cv_yolo_max_gap_px", 80.0))
        # 脚底不可能高于这条线：顶部是系统横幅/聊天区，名牌匹配会在那里误命中。
        self._min_feet_y = float(section.get("min_feet_y_px", 28.0))
        self._last_feet: tuple[float, float] | None = None
        self._last_feet_ts = 0.0
        self.jump_rejections = 0
        root = (
            Path(project_root)
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )
        self._root = root
        self._template_rel = str(section["template_dir"])
        self._template_dir, self._template_layout = resolve_template_dir(
            self._root / self._template_rel
        )
        self._localizer = localizer if localizer is not None else self._create_localizer()
        # 脚底修正：vendor 把「名牌/勋章条模式」的脚底钉在名牌顶边，
        # 真实脚底与顶边的偏差由标定器写进 player_calibration.json。
        self._feet_offset_y = 0.0
        self._feet_client_height = 0.0
        self._load_calibration()

        self._frame_id = 0
        self._epoch = 0
        self._generation = 0
        self._seen_generation = 0
        self._result: _CvResult | None = None
        # 最近一次有效结果做短时零阶保持：异步结果约 30Hz 产出，但每帧都要能挂到
        # ObservationPacket，避免 12Hz 快照恰好落在“没有新结果”的帧上导致框卡顿。
        self._last_output: _CvResult | None = None
        self._hold_age = (
            max(0.05, min(0.20, self._interval * 4.0)) if self._interval > 0.0 else 0.05
        )
        self._pending: _Job | None = None
        self._pending_lock: tuple[str | None, float] | None = None
        self._pending_reset = False
        self._state_lock = threading.Lock()
        # vendor 本地化器有状态（朝向滞后、攻击锁、镜头反推），所有调用必须串行。
        self._localizer_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_submit = 0.0
        self.last_error = ""
        self.last_miss_reason = ""
        self.batches = 0
        self.dropped = 0
        self.misses = 0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def available(self) -> bool:
        """模板与本地化器是否就绪；False 时本层整体降级。"""
        return self._localizer is not None

    @property
    def degraded_reason(self) -> str:
        """降级原因（可用时为空串），供 HUD 顶栏与日志显示。"""
        if self._localizer is not None:
            return ""
        return self._template_layout if self._template_dir is None else "localizer_unavailable"

    @property
    def template_dir(self) -> Path | None:
        return self._template_dir

    @property
    def calibration_layout(self) -> str:
        """模板布局标签（``direct`` / ``lab_set``），供预览页显示「已标定」。"""
        return self._template_layout

    @property
    def frame_id(self) -> int:
        return self._frame_id

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        if self._localizer is None or (self._thread is not None and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vision-cv", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        self.stop()

    def reset(self, reason: str = "reset") -> None:
        """切图 / 瞬移：丢弃在途结果并重置 vendor 的跟踪状态。"""
        self._held_minimap_box = None
        with self._state_lock:
            self._epoch += 1
            self._pending = None
            self._result = None
            self._last_output = None
            self._pending_reset = True
        if self._localizer is not None and self._localizer_lock.acquire(blocking=False):
            try:
                self._apply_pending_reset()
            finally:
                self._localizer_lock.release()

    # ---- 每帧观测（视觉线程） -------------------------------------------

    def observe(
        self,
        packet: ObservationPacket,
        frame: np.ndarray,
        map_id: int | None = None,
        *,
        context: dict | None = None,
    ) -> None:
        packet.cv_player = None
        self._frame_id += 1
        if self._localizer is None:
            # 降级模式：不起线程、不提交帧，cv_player 恒为 None。
            return
        try:
            # 先取已完成结果再提交本帧：挂载的结果必然来自更早的帧。
            self._poll(packet)
            if frame is not None and frame.size:
                regions = self._frame_exclusion_regions(frame)
                ctx = dict(context) if isinstance(context, dict) else self._resolve_context(packet, map_id)
                self._submit(self._frame_id, float(packet.ts), frame, regions, ctx)
        except Exception as exc:
            # 感知异常不得杀死 60Hz 取帧泵：记录后本帧不产出 cv_player。
            self.last_error = f"{type(exc).__name__}: {exc}"
            packet.cv_player = None

    # ---- 对外能力（供第 4 层 / 第 2 层） --------------------------------

    def lock_facing(self, facing: str | None = None, duration_sec: float | None = None) -> bool:
        """技能前摇期间锁朝向（vendor ``lock_facing_during_attack`` 的适配封装）。

        返回 True 表示已立即加锁；False 表示本地化器正忙，请求已登记，
        由工作线程在下一次定位前应用（降级模式下恒为 False）。
        """
        if self._localizer is None:
            return False
        duration = self._lock_sec if duration_sec is None else float(duration_sec)
        with self._state_lock:
            self._pending_lock = (facing, duration)
        if not self._localizer_lock.acquire(blocking=False):
            return False
        try:
            self._apply_pending_lock()
        finally:
            self._localizer_lock.release()
        return True

    def is_fresh(self) -> bool:
        """最近一次定位是否新鲜（vendor ``player_localization_is_fresh`` 的适配封装）。"""
        if self._localizer is None:
            return False
        if not self._localizer_lock.acquire(blocking=False):
            result = self._result
            return bool(result.fresh) if result is not None else False
        try:
            return bool(self._localizer.player_localization_is_fresh(self._clock()))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        finally:
            self._localizer_lock.release()

    # ---- 内部 -----------------------------------------------------------

    def _create_localizer(self):
        if self._template_dir is None:
            return None
        try:
            from vendor import ensure_paths

            ensure_paths()
            from src.vision.player_localizer import PlayerLocalizer

            # 遮挡跟框依赖与小地图同帧的上下文（黄点世界位移 → 屏幕外推）；
            # 跟随模式由配置显式指定，默认与独立包一致走 legacy。
            # 兼容配置写 world_camera_estimate（映射到 vendor 的 world_camera 模式）。
            mode_text = str(self._localization_mode or "legacy").strip().lower()
            vendor_mode = (
                "world_camera"
                if mode_text in ("world_camera", "world_camera_estimate")
                else "legacy"
            )
            localizer_config = {
                "player_localization_mode": vendor_mode,
                "player_name_matching_enabled": True,
                "player_feature_matching_enabled": True,
                "enable_two_stage_feature": True,
                "player_flow_resize_mode": "two_stage",
                "player_feature_identity_policy": "balanced",
            }
            localizer = PlayerLocalizer(
                template_dir=str(self._template_dir), config=localizer_config
            )
            self._relax_single_player_guard(localizer)
            return localizer
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._template_layout = "localizer_unavailable"
            return None

    @staticmethod
    def _relax_single_player_guard(localizer) -> None:
        """单机场景放宽 vendor 的「黄点/镜头一致性」守卫。

        vendor 的 MinimapPlayerGuard 是多人抢位安全机制：镜头背景光流一旦断裂
        （跳跃/下落/战斗特效），就拒绝候选并进入 3 票重定位（实测每 1~2s 触发一次，
        单次停手 1s+，整圈多耗 60s+）。本项目单机只有本角色一个真实玩家且按名字
        身份识别，故在适配层放宽：镜头断层不再置 uncertain，候选在新鲜黄点上下文
        下直接放行，避免持续性重定位停顿。
        """
        guard = getattr(localizer, "_minimap_player_guard", None)
        if guard is None:
            return
        orig_accepts = guard.accepts

        def relaxed_accepts(screen, context, now, frame_width):
            if orig_accepts(screen, context, now, frame_width):
                return True
            # 单机放宽：只要小地图黄点上下文新鲜且同图，就接受候选屏幕坐标。
            if guard.fresh(context, now) and context.get("world") is not None:
                guard.last_decision = dict(
                    mode="single_relaxed",
                    candidate=tuple(screen),
                    residual=None,
                )
                return True
            return False

        guard.accepts = relaxed_accepts
        guard.note_motion_gap = lambda context, now: False

    # ---- 标定读取 -------------------------------------------------------

    def _load_calibration(self) -> None:
        """读标定补丁：脚底偏移 + 名牌框（预览里要按标定位置画名牌框）。"""
        self._feet_offset_y = 0.0
        self._feet_client_height = 0.0
        self._nametag_box: tuple[float, float, float, float] | None = None
        self._nametag_feet_dx = 0.0
        if self._template_dir is None:
            return
        path = Path(self._template_dir) / _CALIBRATION_FILE
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            offset = float(payload.get("nametag_feet_offset_y", 0.0))
            client = payload.get("client_size") or [0, 0]
            height = float(client[1])
        except (OSError, ValueError, TypeError, IndexError):
            return
        if not math.isfinite(offset):
            return
        self._feet_offset_y = offset
        self._feet_client_height = height if math.isfinite(height) and height > 0 else 0.0
        box = payload.get("nametag_box") or {}
        feet_point = payload.get("feet_point") or []
        try:
            self._nametag_box = (
                float(box["x"]),
                float(box["y"]),
                float(box["w"]),
                float(box["h"]),
            )
            # 脚底 x 与名牌框左边的相对位置也在标定时固定下来（脚不一定在正中）。
            self._nametag_feet_dx = float(feet_point[0]) - float(box["x"])
        except (KeyError, TypeError, ValueError, IndexError):
            self._nametag_box = None
            self._nametag_feet_dx = 0.0

    def _calibration_scale(self, frame: np.ndarray | None) -> float:
        """标定分辨率 → 当前帧高度的等比换算（与模板缩放同一口径）。"""
        if frame is None or self._feet_client_height <= 0:
            return 1.0
        height = float(frame.shape[0])
        if height <= 0:
            return 1.0
        return height / self._feet_client_height

    def _feet_offset(self, frame: np.ndarray | None) -> float:
        if self._feet_offset_y == 0.0:
            return 0.0
        return self._feet_offset_y * self._calibration_scale(frame)

    def _nametag_rect(
        self, feet: tuple[float, float] | None, frame: np.ndarray | None, dy: float
    ) -> tuple[float, float, float, float] | None:
        """按标定关系反推名牌框（帧坐标，左上+宽高）。

        ``nametag_feet_offset_y = feet_y − nametag_top``、``feet_dx = feet_x − box.x``
        都是标定时量出来的常量，换分辨率时与模板一起按帧高等比缩放。
        """
        if self._nametag_box is None or feet is None:
            return None
        _, _, width, height = self._nametag_box
        scale = self._calibration_scale(frame)
        left = float(feet[0]) - self._nametag_feet_dx * scale
        top = float(feet[1]) - dy
        return (left, top, width * scale, height * scale)

    def reload(self) -> bool:
        """标定保存后热加载：重新解析模板目录、重建本地化器与脚底偏移。

        返回是否可用；调用方（引擎）在标定窗口保存后触发，用户不必重启主程序。
        """
        was_running = self._thread is not None and self._thread.is_alive()
        self.stop()
        self._template_dir, self._template_layout = resolve_template_dir(
            self._root / self._template_rel
        )
        self._localizer = self._create_localizer()
        self._load_calibration()
        with self._state_lock:
            self._epoch += 1
            self._pending = None
            self._result = None
            self._last_output = None
            self._pending_reset = False
        if was_running and self._localizer is not None:
            self.start()
        return self._localizer is not None

    def _feature_bbox(
        self, bbox: tuple[int, int, int, int] | None, dy: float
    ) -> tuple[int, int, int, int] | None:
        """vendor 的朝向特征框（``last_feature_bbox``，帧坐标 x/y/w/h）。

        源码预览就是这么画的（``box(self.detector.last_feature_bbox, ..., 'FEATURE')``）：
        特征框是「确实匹配上了帽子」的证据，比单纯相信脚底更可信。
        该字段不是每帧都刷新，所以先跟本帧主角色框做相交判定，不相交就是上一帧残留。
        """
        raw = getattr(self._localizer, "last_feature_bbox", None)
        if not raw or len(raw) != 4 or bbox is None:
            return None
        try:
            x, y, w, h = (float(value) for value in raw)
            bx, by, bw, bh = (float(value) for value in bbox)
        except (TypeError, ValueError):
            return None
        y += dy
        pad = 12.0
        if x + w < bx - pad or x > bx + bw + pad or y + h < by - pad or y > by + bh + pad:
            return None
        return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))

    @staticmethod
    def _vendor_log(message: str) -> None:
        """把 vendor 的排障日志转进总线（它自己已限频，不会刷屏）。"""
        try:
            _LOG.info("cv", str(message))
        except Exception:
            pass

    def _refresh_facing(self, frame: np.ndarray, feet: tuple[float, float]) -> None:
        """驱动 vendor 的朝向判定（集成层必须自己调，源码包内没有调用方）。

        关键发现：``player_localizer._detect_facing_direction`` 在源码包里**只定义、
        从未被调用**（独立包没有主检测器，注释说由继承它的主检测器负责）。
        我们不调它，``current_facing`` 就永远停在初始值 "right"——这正是
        「预览一直显示右、不会显示左」的根因，与标定无关。
        """
        hook = getattr(self._localizer, "_detect_facing_direction", None)
        if hook is None:
            return
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            hook(gray, (float(feet[0]), float(feet[1])))
        except Exception:
            # 朝向判定失败绝不能影响定位主链路：vendor 内部同样以 current_facing 兜底。
            pass

    def _facing_scores(self) -> tuple[float, float]:
        """vendor 的 (右, 左) 特征匹配分；拿不到时给 (0, 0)。"""
        raw = getattr(self._localizer, "last_facing_scores", None)
        try:
            right, left = float(raw[0]), float(raw[1])
        except (TypeError, ValueError, IndexError):
            return (0.0, 0.0)
        return (right, left)

    def _resolve_context(self, packet: ObservationPacket, map_id: int | None) -> dict | None:
        """构造 vendor 侧上下文；外部 provider 优先，否则由 packet + map_id 现建。

        源码的 ``MinimapPlayerGuard.retained_screen`` / 投票拒绝都读这份上下文：
        没有它，遮挡期间既不外推跟随，也不拒绝远离期望位置的误匹配——框会飞到画面外。
        """
        if self._context_provider is not None:
            try:
                raw = self._context_provider()
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
            else:
                if isinstance(raw, dict):
                    return dict(raw)
        if packet.raw_wx is None or packet.raw_wy is None or map_id is None:
            return None
        # 主视角与游戏世界 1:1（相机跟随角色），所以 world_screen_scale=1；
        # 暂不提供镜头偏移（camera_epoch=0 / offset=(0,0)）——纯世界位移外推。
        return {
            "world": (float(packet.raw_wx), float(packet.raw_wy)),
            "map_id": int(map_id),
            "world_basis": f"map:{int(map_id)}",
            "world_screen_scale": 1.0,
            "camera_epoch": 0,
            "camera_offset": (0.0, 0.0),
            "frame_at": float(packet.ts),
            "observed_at": float(packet.ts),
            "fresh": True,
            "climbing": False,
        }

    def _jump_rejected(self, feet: tuple[float, float] | None, ts: float) -> bool:
        """跳变门禁：位移超过「最大速度 × dt + 余量」判为误匹配。

        遮挡期 CV 容易匹配到别人的名牌/墙上残片，vendor 的拒绝依赖上下文；这里再加
        一道与上下文无关的硬兜底——宁可这一帧没有锚点，也不让框跳到画面外。
        """
        if feet is None:
            return False
        x, y = float(feet[0]), float(feet[1])
        with self._state_lock:
            last = self._last_feet
            last_ts = self._last_feet_ts
        if last is None:
            with self._state_lock:
                self._last_feet = (x, y)
                self._last_feet_ts = float(ts)
            return False
        dt = max(0.0, float(ts) - last_ts)
        limit = max(self._max_step_min, self._max_step_speed * dt)
        if math.hypot(x - last[0], y - last[1]) > limit:
            self.jump_rejections += 1
            return True
        with self._state_lock:
            self._last_feet = (x, y)
            self._last_feet_ts = float(ts)
        return False

    def _in_frame(self, feet: tuple[float, float], frame: np.ndarray, margin: float = 2.0) -> bool:
        """脚底必须落在有效画面区：帧内、且不高于顶部横幅带。"""
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) < 2:
            return True
        height, width = float(shape[0]), float(shape[1])
        try:
            x, y = float(feet[0]), float(feet[1])
        except (TypeError, ValueError, IndexError):
            return False
        if y < self._min_feet_y:
            return False
        return -margin <= x <= width + margin and y <= height + margin

    def diagnostics(self) -> dict:
        """只读诊断（排障用）：vendor 的锚点/拒绝判定与镜头光流状态。"""
        localizer = self._localizer
        if localizer is None:
            return {"available": False}
        guard = getattr(localizer, "_minimap_player_guard", None)
        motion = getattr(localizer, "_player_background_motion", None)
        try:
            offset = tuple(round(float(value), 1) for value in getattr(motion, "offset", (0.0, 0.0)))
        except (TypeError, ValueError):
            offset = (0.0, 0.0)
        return {
            "available": True,
            "guard_anchor": getattr(guard, "anchor", None),
            "guard_uncertain": bool(getattr(guard, "uncertain", False)),
            "guard_decision": getattr(guard, "last_decision", None),
            "flow_epoch": getattr(motion, "epoch", None),
            "flow_valid": getattr(motion, "valid", None),
            "flow_offset": offset,
            "jump_rejections": int(self.jump_rejections),
            "misses": int(self.misses),
            "batches": int(self.batches),
        }

    def _poll(self, packet: ObservationPacket) -> None:
        # result.ts / output.ts 来自采集帧 packet.ts；必须与当前帧同一时间基比较
        # （与 perception/vision.py::_is_stale 一致），不能在存在时钟偏移时混减墙钟。
        try:
            now = float(packet.ts)
        except (TypeError, ValueError):
            now = float("nan")
        if not math.isfinite(now) or now <= 0.0:
            now = float(self._clock())
        with self._state_lock:
            result = self._result
            generation = self._generation
        if result is not None and generation != self._seen_generation:
            self._seen_generation = generation
            if result.epoch != self._epoch:
                self.dropped += 1
                self._last_output = None
            elif (now - result.ts) > self._max_age:
                self.dropped += 1
                self._last_output = None
            else:
                self._timings.cv_ms = float(result.elapsed_ms)
                self.batches += 1
                if not result.found:
                    self.misses += 1
                    self._last_output = None
                else:
                    self._last_output = result
        output = self._last_output
        if output is not None:
            if output.epoch != self._epoch or (now - output.ts) > self._hold_age:
                output = None
        if output is None:
            return
        yolo = packet.yolo_player
        yolo_facing = None if yolo is None else yolo.get("facing")
        agree = None
        if yolo_facing in ("left", "right"):
            # 「中」朝向无法与 CV 的左右互证，记为未知而不是冲突。
            agree = bool(yolo_facing == output.facing)
        # 同帧互证位置：两者差太远说明至少一方认错了人。CV 框照画（虚线），
        # 但标 conflicted，融合/攻击范围不会拿它当锚点（与 vendor 冲突态同语义）。
        gap = None
        conflicted = bool(output.conflicted)
        yolo_feet = None if not isinstance(yolo, dict) else yolo.get("feet")
        if output.feet is not None and yolo_feet is not None:
            try:
                gap = math.hypot(
                    float(output.feet[0]) - float(yolo_feet[0]),
                    float(output.feet[1]) - float(yolo_feet[1]),
                )
            except (TypeError, ValueError, IndexError):
                gap = None
            if gap is not None and gap > self._cv_yolo_max_gap:
                conflicted = True
        packet.cv_player = {
            "feet": output.feet,
            "bbox": output.bbox,
            "feature_bbox": output.feature_bbox,
            "nametag_bbox": output.nametag_bbox,
            "facing_scores": output.facing_scores,
            "facing_margin": abs(output.facing_scores[0] - output.facing_scores[1]),
            "facing": output.facing,
            "source": output.source,
            "fresh": output.fresh,
            "matched": output.matched,
            "conflicted": conflicted,
            "cv_yolo_gap": gap,
            "obs_ts": float(output.ts),
            "frame_id": int(output.frame_id),
            "yolo_facing": yolo_facing,
            "facing_agree": agree,
        }

    def _frame_exclusion_regions(self, frame: np.ndarray) -> tuple[dict, ...]:
        """构造当前帧的 CV 识别排除区（HUD 底栏 + 小地图内画布 + 配置基准区）。"""
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) < 2:
            return ()
        height, width = int(shape[0]), int(shape[1])
        if height <= 0 or width <= 0:
            return ()
        regions: list[dict] = []
        for item in self._base_exclusion_regions:
            try:
                x, y, w, h = (float(item[key]) for key in ("x", "y", "w", "h"))
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
                continue
            regions.append(
                {
                    "x": int(round(x)),
                    "y": int(round(y)),
                    "w": int(round(w)),
                    "h": int(round(h)),
                    "player": bool(item.get("player", True)),
                    "monster": bool(item.get("monster", False)),
                }
            )
        rect = self._hud_exclusion_rect
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            try:
                nx, ny, nw, nh = (float(value) for value in rect)
            except (TypeError, ValueError):
                nx = ny = nw = nh = 0.0
            if all(math.isfinite(value) for value in (nx, ny, nw, nh)) and nw > 0 and nh > 0:
                x = half_up(nx * width)
                y = half_up(ny * height)
                w = half_up(nw * width)
                h = half_up(nh * height)
                if w > 0 and h > 0:
                    regions.append(
                        {"x": x, "y": y, "w": w, "h": h, "player": True, "monster": False}
                    )
        # 顶部系统横幅（"Welcome to Scania!" 之类）与名牌模板很像，会整块命中：
        # 把顶部窄带从玩家匹配区域里排除（脚底也不可能落在这里）。
        top = max(8, half_up(height * _TOP_EXCLUSION_RATIO))
        regions.append({"x": 0, "y": 0, "w": width, "h": top, "player": True, "monster": False})
        if self._exclude_minimap:
            box = None
            if self._minimap_box_provider is not None:
                try:
                    box = self._minimap_box_provider()
                except Exception:
                    box = None
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    bx, by, bw, bh = (int(round(float(value))) for value in box)
                except (TypeError, ValueError):
                    bx = by = bw = bh = 0
                if bw > 0 and bh > 0:
                    self._held_minimap_box = (bx, by, bw, bh)
            # 小地图短暂漏检时沿用最近有效框，避免 vendor 因排除区签名抖动重置跟踪。
            if self._held_minimap_box is not None:
                box = self._held_minimap_box
            if box is not None:
                regions.append(
                    {
                        "x": int(box[0]),
                        "y": int(box[1]),
                        "w": int(box[2]),
                        "h": int(box[3]),
                        "player": True,
                        "monster": False,
                    }
                )
        return tuple(regions)

    def _submit(
        self,
        frame_id: int,
        ts: float,
        frame: np.ndarray,
        regions: tuple[dict, ...] = (),
        context: dict | None = None,
    ) -> None:
        now = self._clock()
        if self._interval > 0.0 and now - self._last_submit < self._interval:
            return
        self._last_submit = now
        with self._state_lock:
            self._pending = _Job(
                self._epoch,
                frame_id,
                ts,
                frame,
                tuple(dict(r) for r in regions),
                None if context is None else dict(context),
            )
        self._wake.set()

    def _take(self) -> _Job | None:
        with self._state_lock:
            job = self._pending
            self._pending = None
        if job is None:
            return None
        return _Job(
            job.epoch,
            job.frame_id,
            job.ts,
            job.frame.copy(),
            tuple(dict(r) for r in job.regions),
            None if job.context is None else dict(job.context),
        )

    def _apply_pending_lock(self) -> None:
        """调用方必须已持有 ``_localizer_lock``。"""
        with self._state_lock:
            request = self._pending_lock
            self._pending_lock = None
        if request is None or self._localizer is None:
            return
        facing, duration = request
        try:
            self._localizer.lock_facing_during_attack(facing, duration)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _apply_pending_reset(self) -> None:
        """调用方必须已持有 ``_localizer_lock``；本地化器正忙时由工作线程补做。"""
        with self._state_lock:
            pending = self._pending_reset
            self._pending_reset = False
        if not pending or self._localizer is None:
            return
        try:
            self._localizer.reset_player_tracking()
            if hasattr(self._localizer, "player_location_context_getter"):
                self._localizer.player_location_context_getter = None
            # 切图/瞬移后「上一帧脚底」不再可信，跳变门禁必须重新锚定。
            with self._state_lock:
                self._last_feet = None
                self._last_feet_ts = 0.0
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self._take()
            if job is None:
                self._wake.wait(0.2)
                self._wake.clear()
                continue
            try:
                with self._localizer_lock:
                    self._apply_pending_reset()
                    self._apply_pending_lock()
                    if not callable(getattr(self._localizer, "player_location_log_fn", None)):
                        # vendor 的名牌诊断/黄点不一致/锚点重建日志默认关着，
                        # 不接出来就永远不知道「为什么这一帧没框」。
                        try:
                            self._localizer.player_location_log_fn = self._vendor_log
                        except Exception:
                            pass
                    set_exclusions = getattr(self._localizer, "set_exclusion_regions", None)
                    if callable(set_exclusions):
                        try:
                            set_exclusions([dict(region) for region in job.regions])
                        except Exception as exc:
                            self.last_error = f"{type(exc).__name__}: {exc}"
                    if job.context is not None:
                        try:
                            # 与参考 locator 相同：detect_player 内部通过 getter 读取
                            # 本帧的 world/steps/map_id 上下文，驱动背景光流与镜头反推。
                            self._localizer.player_location_context_getter = (
                                lambda context=job.context: context
                            )
                        except Exception as exc:
                            self.last_error = f"{type(exc).__name__}: {exc}"
                    started = time.perf_counter()
                    found, feet, bbox = self._localizer.detect_player(job.frame)
                    if found and feet is not None:
                        # 源码包内没有任何地方调用朝向判定，必须由我们（主检测器角色）驱动，
                        # 否则 current_facing 永远停在初始 "right"。用补丁前的原始脚底做搜索中心。
                        self._refresh_facing(job.frame, (float(feet[0]), float(feet[1])))
                    elapsed = (time.perf_counter() - started) * 1000.0
                    # 脚底补丁：脚底与 bbox 一起平移，保持「框底 = 脚底」不变。
                    dy = self._feet_offset(job.frame)
                    if dy:
                        if feet is not None:
                            feet = (float(feet[0]), float(feet[1]) + dy)
                        if bbox is not None:
                            bbox = (bbox[0], bbox[1] + dy, bbox[2], bbox[3])
                    # 跳变门禁（与上下文无关的硬兜底）：误匹配会让框飞很远，宁可丢这一帧。
                    source = str(getattr(self._localizer, "last_player_source", ""))
                    if found and (feet is None or not self._in_frame(feet, job.frame)):
                        # 脚底落到帧外不可能是真实角色（名牌→脚底换算或误匹配）。
                        found, feet, bbox = False, None, None
                        source = "out_of_frame"
                    elif found and self._jump_rejected(
                        None if feet is None else (float(feet[0]), float(feet[1])), job.ts
                    ):
                        found, feet, bbox = False, None, None
                        source = "jump_rejected"
                    result = _CvResult(
                        epoch=job.epoch,
                        frame_id=job.frame_id,
                        ts=job.ts,
                        found=bool(found),
                        feet=None if feet is None else (float(feet[0]), float(feet[1])),
                        bbox=None if bbox is None else tuple(int(value) for value in bbox),
                        facing=str(getattr(self._localizer, "current_facing", "")),
                        source=source,
                        fresh=bool(self._localizer.player_localization_is_fresh()),
                        matched=bool(
                            getattr(self._localizer, "last_player_matched_this_frame", False)
                        ),
                        conflicted=bool(
                            getattr(self._localizer, "player_localization_conflicted", False)
                        ),
                        elapsed_ms=elapsed,
                        # vendor 在 _match_facing_feature 里记录朝向特征框（帧坐标），
                        # 预览要按源码的做法把它单独画出来（FEATURE 框）。
                        feature_bbox=self._feature_bbox(bbox, dy),
                        # vendor 的左右特征得分（右, 左）：两者接近说明特征区域左右对称，
                        # 单靠 CV 分不清朝向，需要 YOLO 朝向类兜底（见 monster_fusion.anchor）。
                        facing_scores=self._facing_scores(),
                        nametag_bbox=self._nametag_rect(feet, job.frame, dy) if found else None,
                    )
                    miss_reason = ""
                    if not result.found:
                        report = getattr(
                            self._localizer, "last_nameplate_diagnostics", None
                        )
                        counts = (
                            report.get("counts")
                            if isinstance(report, dict)
                            else None
                        )
                        reasons = {}
                        if isinstance(counts, dict):
                            for key, value in counts.items():
                                if str(key) in (
                                    "scan",
                                    "glyph_candidates",
                                    "glyph_verified",
                                ):
                                    continue
                                try:
                                    count = int(value or 0)
                                except (TypeError, ValueError):
                                    count = 0
                                if count > 0:
                                    reasons[str(key)] = count
                        if reasons:
                            top = sorted(
                                reasons.items(), key=lambda item: (-item[1], item[0])
                            )[:4]
                            miss_reason = ",".join(
                                f"{key}:{val}" for key, val in top
                            )
                        else:
                            miss_reason = str(source or "no_match")
                    self.last_miss_reason = miss_reason
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                continue
            with self._state_lock:
                self._result = result
                self._generation += 1
