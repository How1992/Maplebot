"""第 1 层视觉适配层（T4.1）：YOLO 异步推理线程 + 帧间桥接 → ``ObservationPacket``。

线程模型（感知不阻塞控制）：
- 视觉线程（取帧泵）只做：提交帧（latest-wins，只存引用）、取最新结果、跑一次低分辨率光流、
  把结果写进 ``ObservationPacket``；**绝不等待推理**；
- 推理线程独立跑 ONNX（``providers`` 可配置），只保留最新一份结果；
  晚到批次按 ``frame_id`` / ``ts`` 判过期后直接丢弃，不污染当前帧；
- 切图 / 瞬移（:meth:`VisionAdapter.reset`）立即丢弃旧批次与在途结果，并清零桥接累计偏移。

渲染连续性与攻击判定解耦（一-4 / 五-2）：
- ``VisionView.bridged`` 只说明框位被光流位移过；
- ``VisionView.usable_for_attack`` 只在「真实模型命中 + 本帧桥接可信」时为 True，
  重置帧（镜头大跳变 / 内点率过低 / 切图 / 瞬移 / 过期批次）一律为 False；
- 攻击新鲜度由第 2 层按 ``obs_ts`` 判定，本层不做任何业务决策。

性能说明：``runtime`` 启动时会把 ``cv2.setNumThreads`` 降为
``MAPLEBOT_CV_THREADS``（默认 1）：本机实测 OpenCV 默认 28 线程在线程池自旋上
空耗约 4 个核，降为单线程后 DIS 光流墙钟不变、CPU 大幅下降。本模块自身不改
进程级开关，直接引用/离线测试由调用方决定。
"""

from __future__ import annotations

import math
import threading
import time

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from contracts import ObservationPacket, VisionView
from logbus import INFO, get_bus
from perception.guard_recognition import GuardRecognizer
from perception.interframe_bridge import InterframeBridge
from perception.minimap_geometry import half_up
from perception.timing import PerceptionTimings
from perception.yolo import (
    Detection,
    DetectionBatch,
    YoloDetector,
    load_vision_profile,
    resolve_class_roles,
)

_VISION_LOG = get_bus()


@dataclass(frozen=True)
class _Job:
    epoch: int
    frame_id: int
    ts: float
    frame: np.ndarray


@dataclass(frozen=True)
class _Batch:
    """一份已完成的推理结果；``ts`` 是**被推理那一帧**的取帧时刻。"""

    frame_id: int
    ts: float
    detections: tuple[Detection, ...]
    frame_size: tuple[int, int]
    class_names: dict[int, str]
    infer_ms: float


class VisionAdapter:
    """把 YOLO 批次 + 帧间桥接结果写进 ``ObservationPacket`` 的第 1 层字段。

    ``detector`` / ``bridge`` / ``clock`` 均可注入（离线单测不依赖模型文件与真实时间）。
    """

    def __init__(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        timings: PerceptionTimings | None = None,
        detector=None,
        bridge=None,
        guard_recognizer=None,
        minimap_box_provider=None,
        clock=None,
    ) -> None:
        self._profile = dict(profile) if profile is not None else load_vision_profile(profile_path)
        self._timings = timings if timings is not None else PerceptionTimings()
        self._detector = detector if detector is not None else YoloDetector(self._profile)
        self._guard_recognizer = guard_recognizer
        self.guard_error = ""
        if self._guard_recognizer is None:
            try:
                self._guard_recognizer = GuardRecognizer(
                    clock=clock if clock is not None else time.perf_counter
                )
            except Exception as exc:
                self._guard_recognizer = None
                self.guard_error = f"{type(exc).__name__}: {exc}"
        self._bridge = (
            bridge
            if bridge is not None
            else InterframeBridge(
                self._profile["flow"], history_frames=int(self._profile["max_bridge_frames"])
            )
        )
        self._minimap_box_provider = minimap_box_provider
        self._clock = clock if clock is not None else time.perf_counter
        self._interval = max(0.0, float(self._profile["inference_interval_sec"]))
        self._max_age = float(self._profile["max_batch_age_sec"])
        self._max_bridge_frames = int(self._profile["max_bridge_frames"])
        # 位移在此容差内视为「未桥接」：YOLO 异步必然滞后于当前帧，
        # 若要求零位移则永远无法触发攻击；超过容差则只渲染不判攻击。
        self._attack_tolerance = max(0.0, float(self._profile["attack_bridge_tolerance_px"]))
        self._hud_rect = tuple(float(value) for value in self._profile["hud_exclusion_rect"])
        self._exclude_minimap = bool(self._profile["exclude_minimap"])
        self._exclusion_overlap_ratio = max(
            0.0, min(1.0, float(self._profile.get("exclusion_overlap_ratio", 0.35)))
        )
        # 类角色自动解析：类别名来自模型旁边的 model_meta.json，换新模型不用手改 id。
        roles = resolve_class_roles(self._profile, getattr(self._detector, "class_names", None))
        self._monster_ids = frozenset(roles["monsters"])
        self._drop_ids = frozenset(roles["drops"])
        self._dying_ids = frozenset(roles.get("dying") or ())
        self._player_facing = dict(roles["player"])
        self.role_source = str(roles["source"])
        # 主角色「就近优先」门禁：主角色类只是通用朝向类，别的玩家也会命中。
        # 老配置不写也能跑（默认 220px 起、900px/s 上限）。
        self._player_gate_min = max(0.0, float(self._profile.get("player_gate_min_px", 220.0)))
        self._player_gate_speed = max(
            0.0, float(self._profile.get("player_gate_speed_px_per_sec", 900.0))
        )
        self._player_anchor: tuple[float, float] | None = None
        self._player_anchor_ts = 0.0
        # 双确认诊断日志限频：按 guard_key + confirmed 状态每秒最多一条。
        self._dual_confirm_log_at: dict[str, float] = {}
        # 已确认守卫（GuardHandler ENGAGING_KILL/CLEARING 宽限期）的模板漏检保持宽限。
        self._confirmed_guard_provider = None
        self._guard_template_hold_state: dict[str, dict] = {}

        self._frame_id = 0
        self._epoch = 0
        self._generation = 0
        self._seen_generation = 0
        self._result: tuple[int, int, float, DetectionBatch] | None = None
        self._pending: _Job | None = None
        self._batch: _Batch | None = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_submit = 0.0
        self._pending_reset_reason = ""
        self.last_error = ""
        self.batches = 0
        self.dropped = 0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def frame_id(self) -> int:
        return self._frame_id

    @property
    def provider_note(self) -> str:
        """实际生效的推理执行器（含回退说明），供启动日志与 HUD 显示。"""
        return str(getattr(self._detector, "provider_note", ""))

    @property
    def guard_recognizer(self) -> GuardRecognizer | None:
        return self._guard_recognizer

    def set_confirmed_guard_provider(self, provider) -> None:
        """注入 GuardHandler.confirmed_guard_keys 只读回调，用于已确认守卫的模板漏检保持。"""
        self._confirmed_guard_provider = provider if callable(provider) else None

    def _confirmed_guard_keys(self) -> set[str]:
        provider = getattr(self, "_confirmed_guard_provider", None)
        if not callable(provider):
            return set()
        try:
            return {str(key) for key in (provider() or ()) if str(key or "")}
        except Exception:
            return set()

    def _guard_profile_value(self, key: str, default: float) -> float:
        recognizer = getattr(self, "_guard_recognizer", None)
        profile = getattr(recognizer, "profile", None) if recognizer is not None else None
        if isinstance(profile, dict) and key in profile:
            try:
                return float(profile[key])
            except (TypeError, ValueError):
                return default
        return default

    def reload_guard_profile(
        self,
        profile: dict | None = None,
        profile_path: Path | str | None = None,
    ) -> dict | None:
        """热重载守卫识别配置；识别器缺失时尝试补建。"""
        if self._guard_recognizer is None:
            try:
                self._guard_recognizer = GuardRecognizer(
                    profile=profile, profile_path=profile_path
                )
            except Exception as exc:
                self.guard_error = f"{type(exc).__name__}: {exc}"
                return None
            return self._guard_recognizer.profile
        return self._guard_recognizer.reload(profile=profile, profile_path=profile_path)

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vision-yolo", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        self.stop()

    def reset(self, reason: str = "reset") -> None:
        """切图 / 瞬移：丢弃旧批次与在途结果，清零桥接累计偏移，下一帧判不可用于攻击判定。"""
        with self._lock:
            self._epoch += 1
            self._pending = None
            self._result = None
        self._batch = None
        self._bridge.reset(reason)
        self._pending_reset_reason = str(reason)
        # 切图/瞬移后上一帧主角色位置不再可信：就近门禁必须重新锚定。
        self._player_anchor = None
        self._player_anchor_ts = 0.0
        hold_state = getattr(self, "_guard_template_hold_state", None)
        if isinstance(hold_state, dict):
            hold_state.clear()

    # ---- 每帧观测（视觉线程） -------------------------------------------

    def observe(self, packet: ObservationPacket, frame: np.ndarray) -> None:
        view = VisionView()
        packet.vision = view
        packet.monsters = []
        packet.drops = []
        packet.yolo_player = None
        self._frame_id += 1
        view.frame_id = self._frame_id
        try:
            if frame is None or frame.size == 0:
                view.reset_reason = "no_frame"
                return
            exclusions = self._exclusions(frame.shape)
            # 先取「已完成的最新批次」再提交本帧：挂载的批次必然来自更早的帧，
            # 批次归属与本帧 ts 严格区分，测试与回放都能稳定复现。
            self._poll()
            reset_reason = self._pending_reset_reason
            self._pending_reset_reason = ""
            step = self._bridge.update(self._frame_id, float(packet.ts), frame, exclusions)
            view.flow_inlier_ratio = step.inlier_ratio
            self._submit(self._frame_id, float(packet.ts), frame)
            if reset_reason:
                # 重置帧：旧批次已清空，本帧不产出任何框，也不可用于攻击判定。
                view.reset_reason = reset_reason
                return
            if not step.valid:
                # 桥接不可信：框位不位移、只供 HUD 显示，本帧不可用于攻击判定。
                view.reset_reason = step.reason
                self._attach(packet, view, False, exclusions)
                self._append_template_guards(packet, frame)
                return
            self._attach(packet, view, True, exclusions)
            self._append_template_guards(packet, frame)
        except Exception as exc:
            # 感知异常不得杀死 60Hz 取帧泵：记录后本帧不产出任何框。
            self.last_error = f"{type(exc).__name__}: {exc}"
            view.reset_reason = "exception"
            packet.monsters = []
            packet.yolo_player = None

    # ---- 内部 -----------------------------------------------------------

    def _attach(
        self,
        packet: ObservationPacket,
        view: VisionView,
        bridge_valid: bool,
        exclusions: tuple[tuple[int, int, int, int], ...],
    ) -> None:
        batch = self._batch
        if batch is None:
            view.reset_reason = view.reset_reason or "no_batch"
            return
        if self._is_stale(batch, float(packet.ts)):
            self._drop_batch(view)
            return
        if not bridge_valid:
            view.batch_ts = batch.ts
            view.batch_frame_id = batch.frame_id
            view.bridged = False
            view.usable_for_attack = False
            self._write(packet, batch, (0.0, 0.0), False, exclusions)
            return
        # 取不到偏移：光流刚因抖动/低内点率/大跳变重置过，旧批次帧不在新短窗里。
        # 真正过期（超过 max_batch_age）才丢弃；否则以零位移保留旧框并标不可攻击，
        # 等下一批 YOLO 结果重新对齐——避免整帧清空怪物框造成“红框/空框”交替闪烁。
        resolved = self._bridge.offset_for(batch.frame_id)
        if resolved is None:
            if self._is_stale(batch, float(packet.ts)):
                self._drop_batch(view)
                return
            view.batch_ts = batch.ts
            view.batch_frame_id = batch.frame_id
            view.bridged = False
            view.usable_for_attack = False
            view.reset_reason = "batch_rebased"
            self._write(packet, batch, (0.0, 0.0), False, exclusions)
            return
        view.batch_ts = batch.ts
        view.batch_frame_id = batch.frame_id
        view.camera_dx, view.camera_dy = resolved
        displacement = max(abs(resolved[0]), abs(resolved[1]))
        view.bridged = displacement > 0.0
        # 只有位移在容差内才算「未桥接」：大位移帧禁止用于攻击判定。
        view.usable_for_attack = displacement <= self._attack_tolerance
        self._write(packet, batch, resolved, view.bridged, exclusions)
        self.batches += 1

    def _drop_batch(self, view: VisionView) -> None:
        self._batch = None
        self.dropped += 1
        view.reset_reason = "stale_batch"

    def _is_stale(self, batch: _Batch, packet_ts: float | None = None) -> bool:
        if self._frame_id - batch.frame_id > self._max_bridge_frames:
            return True
        # 与批次取帧时刻同一时间基（packet.ts），不能用墙钟时钟与采集时间相减。
        now = float(packet_ts) if packet_ts is not None else float(self._clock())
        return (now - batch.ts) > self._max_age

    def _write(
        self,
        packet: ObservationPacket,
        batch: _Batch,
        offset: tuple[float, float],
        bridged: bool,
        exclusions: tuple[tuple[int, int, int, int], ...],
    ) -> None:
        width, height = batch.frame_size
        monsters: list[dict] = []
        drops: list[dict] = []
        players: list[dict] = []
        for detection in batch.detections:
            box = (
                detection.shifted(offset[0], offset[1], width, height)
                if bridged
                else detection
            )
            if box.width <= 0.0 or box.height <= 0.0:
                continue
            if _inside(box.cx, box.cy, exclusions) or (
                self._exclusion_overlap_ratio > 0.0
                and _overlap_ratio(box, exclusions) >= self._exclusion_overlap_ratio
            ):
                # 五-2：小地图与底部 HUD 矩形必须从怪物推理区域排除；
                # 中心点不在排除区但大面积框体落入时同样排除，防止 UI 元素漏进 MOT。
                continue
            item = {
                "cls": int(box.cls),
                "name": batch.class_names.get(int(box.cls), f"cls{int(box.cls)}"),
                "score": float(box.score),
                "bbox": (box.x1, box.y1, box.x2, box.y2),
                "cx": box.cx,
                "cy": box.cy,
                "w": box.width,
                "h": box.height,
                "obs_ts": float(batch.ts),
                "frame_id": int(batch.frame_id),
                "bridged": bool(bridged),
                "state": "live",
            }
            if box.cls in self._dying_ids:
                # 五-2：死亡怪物单独标 state=dying，供渲染与追踪；融合层门禁禁止对其出招。
                monsters.append(dict(item, state="dying"))
                continue
            guard_meta = (
                self._guard_recognizer.match_item(item, batch.class_names)
                if self._guard_recognizer is not None
                else None
            )
            if guard_meta is not None:
                # 守卫独立类别：打上只读元数据后仍进入世界层怪物框集合。
                item.update(guard_meta)
                item["guard_source"] = "yolo"
                monsters.append(item)
                continue
            if box.cls in self._monster_ids:
                monsters.append(item)
                continue
            if box.cls in self._drop_ids:
                drops.append(dict(item, kind="drop"))
                continue
            facing = self._player_facing.get(box.cls)
            if facing is None:
                # 未在配置里声明角色的类别一律丢弃，不猜语义。
                continue
            players.append(dict(item, facing=facing, feet=(box.cx, box.y2)))
        packet.monsters = monsters
        packet.drops = drops
        packet.yolo_player = self._pick_player(players, float(batch.ts))

    @staticmethod
    def _template_confirms_item(match: dict, item: dict) -> bool:
        """模板框与 YOLO 守卫框是否指向同一目标（按目标尺寸动态容差且 <=80px）。"""
        held = bool(match.get("template_held", False))
        try:
            mb = match.get("bbox")
            ib = item.get("bbox")
            if (
                isinstance(mb, (list, tuple))
                and len(mb) >= 4
                and isinstance(ib, (list, tuple))
                and len(ib) >= 4
            ):
                mx1, my1, mx2, my2 = (float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3]))
                bx1, by1, bx2, by2 = (float(ib[0]), float(ib[1]), float(ib[2]), float(ib[3]))
                span = max(
                    abs(bx2 - bx1),
                    abs(by2 - by1),
                    abs(mx2 - mx1),
                    abs(my2 - my1),
                    80.0,
                )
                margin = min(
                    80.0 if held else 48.0,
                    max(32.0 if held else 20.0, (0.6 if held else 0.35) * span),
                )
                return not (
                    mx2 < bx1 - margin
                    or mx1 > bx2 + margin
                    or my2 < by1 - margin
                    or my1 > by2 + margin
                )
            ix = float(item.get("cx", 0.0))
            iy = float(item.get("cy", 0.0))
            mx = float(match.get("cx", 0.0))
            my = float(match.get("cy", 0.0))
            span = max(
                abs(float(item.get("w", 0.0) or 0.0)),
                abs(float(item.get("h", 0.0) or 0.0)),
                abs(float(match.get("w", 0.0) or 0.0)),
                abs(float(match.get("h", 0.0) or 0.0)),
                80.0,
            )
            limit = min(
                80.0 if held else 48.0,
                max(32.0 if held else 20.0, (0.5 if held else 0.35) * span),
            )
            return math.hypot(mx - ix, my - iy) <= limit
        except (TypeError, ValueError, IndexError):
            return False

    @staticmethod
    def _guard_position_continuous(item: dict, previous: dict) -> bool:
        """YOLO 框与上一已确认位置是否连续（按目标尺寸动态门限，上限 180px）。"""
        try:
            cx = float(item.get("cx", 0.0))
            cy = float(item.get("cy", 0.0))
            px = float(previous.get("cx", cx))
            py = float(previous.get("cy", cy))
            bbox = item.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                bw = abs(float(bbox[2]) - float(bbox[0]))
                bh = abs(float(bbox[3]) - float(bbox[1]))
            else:
                bw = abs(float(item.get("w", 0.0) or 0.0))
                bh = abs(float(item.get("h", 0.0) or 0.0))
            pw = abs(float(previous.get("w", 0.0) or 0.0))
            ph = abs(float(previous.get("h", 0.0) or 0.0))
            span = max(bw, bh, pw, ph, 80.0)
            limit = max(64.0, min(180.0, 0.8 * span))
            return math.hypot(cx - px, cy - py) <= limit + 1e-9
        except (TypeError, ValueError, IndexError):
            return False

    @staticmethod
    def _guard_item_geometry(item: dict) -> tuple[float, float, float, float]:
        try:
            cx = float(item.get("cx", 0.0))
            cy = float(item.get("cy", 0.0))
        except (TypeError, ValueError):
            cx = cy = 0.0
        bbox = item.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                w = abs(float(bbox[2]) - float(bbox[0]))
                h = abs(float(bbox[3]) - float(bbox[1]))
                return cx, cy, w, h
            except (TypeError, ValueError):
                pass
        try:
            w = abs(float(item.get("w", 0.0) or 0.0))
            h = abs(float(item.get("h", 0.0) or 0.0))
        except (TypeError, ValueError):
            w = h = 0.0
        return cx, cy, w, h

    def _log_dual_confirm(
        self,
        *,
        guard_key: str,
        yolo_score: float | None,
        template_score: float | None,
        template_held: bool,
        confirmed: bool,
        template_grace: bool = False,
        template_partial: bool = False,
    ) -> None:
        """限频记录双确认命中详情，便于复核真守卫漏检/误检。"""
        clock = getattr(self, "_clock", None)
        try:
            now = float(clock()) if callable(clock) else time.monotonic()
        except Exception:
            now = time.monotonic()
        cache = getattr(self, "_dual_confirm_log_at", None)
        if not isinstance(cache, dict):
            cache = {}
            self._dual_confirm_log_at = cache
        state_key = f"{guard_key}:{int(bool(confirmed))}"
        last = cache.get(state_key)
        if last is not None and now - float(last) < 1.0 - 1e-9:
            return
        cache[state_key] = now
        try:
            yolo_value = None if yolo_score is None else round(float(yolo_score), 3)
            template_value = (
                None if template_score is None else round(float(template_score), 3)
            )
            _VISION_LOG.log_event(
                INFO,
                "vision",
                "守卫双确认命中",
                guard_key=str(guard_key or "-"),
                yolo_score=yolo_value,
                template_score=template_value,
                template_held=bool(template_held),
                template_grace=bool(template_grace),
                template_partial=bool(template_partial),
                confirmed=bool(confirmed),
            )
        except Exception:
            pass

    def _append_template_guards(self, packet: ObservationPacket, frame: np.ndarray) -> None:
        """可选轻量 CV 模板守卫钩子：双确认规则要求 YOLO 与模板同时命中。"""
        recognizer = self._guard_recognizer
        if recognizer is None or frame is None or frame.size == 0:
            return
        view = packet.vision
        # 节流/回放统一使用 packet.ts（与桥接/批次时效同时间基），不混用墙钟。
        matches: list[dict] = []
        if view is None or not view.reset_reason:
            matches = recognizer.template_matches(
                frame,
                ts=float(packet.ts),
                frame_id=int(self._frame_id),
                now=float(packet.ts),
            )
        existing = list(packet.monsters or [])
        kept: list[dict] = []
        changed = False
        confirmed_keys = self._confirmed_guard_keys()
        grace_sec = max(
            0.0, self._guard_profile_value("template_miss_grace_sec", 4.0)
        )
        min_yolo_score = self._guard_profile_value(
            "template_hold_min_yolo_score", 0.7
        )
        hold_state = getattr(self, "_guard_template_hold_state", None)
        if not isinstance(hold_state, dict):
            hold_state = {}
            self._guard_template_hold_state = hold_state
        for item in existing:
            if not isinstance(item, dict):
                kept.append(item)
                continue
            if item.get("is_guard") and str(item.get("source") or "") != "guard_template":
                key = str(item.get("guard_key") or "")
                requires = getattr(
                    recognizer, "requires_template_confirmation", None
                )
                if callable(requires) and requires(key):
                    same_key = [
                        match
                        for match in matches
                        if str(match.get("guard_key") or "") == key
                    ]
                    confirming = [
                        match
                        for match in same_key
                        if self._template_confirms_item(match, item)
                    ]

                    def _match_score(match: dict) -> float:
                        try:
                            return float(match.get("score", 0.0) or 0.0)
                        except (TypeError, ValueError):
                            return 0.0

                    matched = (
                        max(confirming, key=_match_score) if confirming else None
                    )
                    if matched is None:
                        best = max(same_key, key=_match_score) if same_key else None
                        allow_grace = False
                        grace_age = 0.0
                        try:
                            yolo_score = float(item.get("score", 0.0) or 0.0)
                        except (TypeError, ValueError):
                            yolo_score = 0.0
                        previous = hold_state.get(key)
                        if (
                            key in confirmed_keys
                            and grace_sec > 0.0
                            and yolo_score >= min_yolo_score - 1e-9
                            and isinstance(previous, dict)
                        ):
                            try:
                                grace_age = float(packet.ts) - float(
                                    previous.get("ts", float("-inf"))
                                )
                            except (TypeError, ValueError):
                                grace_age = float("inf")
                            if (
                                0.0 <= grace_age <= grace_sec + 1e-9
                                and self._guard_position_continuous(item, previous)
                            ):
                                allow_grace = True
                        if allow_grace:
                            self._log_dual_confirm(
                                guard_key=key,
                                yolo_score=item.get("score"),
                                template_score=(best or {}).get("score"),
                                template_held=bool(
                                    (best or {}).get("template_held", False)
                                ),
                                template_partial=bool(
                                    (best or {}).get("template_partial", False)
                                ),
                                confirmed=True,
                                template_grace=True,
                            )
                            item = dict(
                                item,
                                template_confirmed=True,
                                template_grace=True,
                                template_miss_grace_sec=round(grace_age, 2),
                            )
                            # 宽限保持期间按当前帧位置滚动连续基准（保留首次确认时间戳
                            # 以限制总宽限时长），避免镜头/走位移动在长宽限内误判跳变。
                            cx, cy, width, height = self._guard_item_geometry(item)
                            hold_state[key] = {
                                "ts": previous.get("ts", float("-inf")),
                                "cx": cx,
                                "cy": cy,
                                "w": width,
                                "h": height,
                            }
                            changed = True
                        else:
                            self._log_dual_confirm(
                                guard_key=key,
                                yolo_score=item.get("score"),
                                template_score=(best or {}).get("score"),
                                template_held=bool(
                                    (best or {}).get("template_held", False)
                                ),
                                template_partial=bool(
                                    (best or {}).get("template_partial", False)
                                ),
                                confirmed=False,
                            )
                            # 首次确认或宽限已过期：YOLO 单独命中必须丢弃，防误触发。
                            changed = True
                            continue
                    else:
                        self._log_dual_confirm(
                            guard_key=key,
                            yolo_score=item.get("score"),
                            template_score=matched.get("score"),
                            template_held=bool(matched.get("template_held", False)),
                            template_partial=bool(matched.get("template_partial", False)),
                            confirmed=True,
                        )
                        item = dict(item, template_confirmed=True)
                        changed = True
                        try:
                            confirmed_at = float(
                                matched.get("obs_ts", packet.ts) or packet.ts
                            )
                        except (TypeError, ValueError):
                            confirmed_at = float(packet.ts)
                        cx, cy, width, height = self._guard_item_geometry(item)
                        hold_state[key] = {
                            "ts": confirmed_at,
                            "cx": cx,
                            "cy": cy,
                            "w": width,
                            "h": height,
                        }
            kept.append(item)
        if changed:
            packet.monsters = kept
        if not matches:
            return
        existing = list(packet.monsters or [])
        existing_guards = [
            item for item in existing if isinstance(item, dict) and item.get("is_guard")
        ]
        fresh: list[dict] = []
        for match in matches:
            key = str(match.get("guard_key") or "")
            requires = getattr(recognizer, "requires_template_confirmation", None)
            if callable(requires) and requires(key):
                # 双确认规则的模板结果只用于确认已有 YOLO 守卫，不单独创建守卫目标。
                continue
            duplicate = False
            for item in existing_guards:
                if str(item.get("guard_key") or "") != key:
                    continue
                try:
                    dist = math.hypot(
                        float(match.get("cx", 0.0)) - float(item.get("cx", 0.0)),
                        float(match.get("cy", 0.0)) - float(item.get("cy", 0.0)),
                    )
                except (TypeError, ValueError):
                    continue
                if dist <= 32.0:
                    duplicate = True
                    break
            if not duplicate:
                fresh.append(match)
        if fresh:
            packet.monsters = existing + fresh

    def _pick_player(self, players: list[dict], ts: float) -> dict | None:
        """主角色候选的选择：**就近优先**，离上一帧太远的一律不认。

        主角色类只是「左/右/中」通用朝向类，不是身份类——画面里别的玩家、相似 NPC
        也能命中。按最高分选会直接跳到别人身上（实测框飞到画面外）。
        """
        if not players:
            return None
        prev = self._player_anchor
        anchor_ts = self._player_anchor_ts
        # 锚点只在 1s 内有效：角色被遮挡超过 1s 后「就近」已无意义，
        # 继续用旧锚点做门限只会把重新出现的位置也一并拒绝。
        if prev is not None and float(ts) - anchor_ts > 1.0:
            prev = None
        if prev is not None:
            gate = max(
                self._player_gate_min,
                self._player_gate_speed * max(0.0, float(ts) - anchor_ts),
            )
            near = [
                item
                for item in players
                if math.hypot(item["cx"] - prev[0], item["cy"] - prev[1]) <= gate
            ]
            if not near:
                # 全都离上一帧太远：本批视为没有主角色（宁可无框，不要跳框）。
                return None
            chosen = max(near, key=lambda item: item["score"])
        else:
            chosen = max(players, key=lambda item: item["score"])
        self._player_anchor = (float(chosen["cx"]), float(chosen["cy"]))
        self._player_anchor_ts = float(ts)
        return chosen

    def _exclusions(self, shape: tuple[int, ...]) -> tuple[tuple[int, int, int, int], ...]:
        height, width = int(shape[0]), int(shape[1])
        nx, ny, nw, nh = self._hud_rect
        rects = [
            (
                half_up(nx * width),
                half_up(ny * height),
                half_up(nw * width),
                half_up(nh * height),
            )
        ]
        if self._exclude_minimap and self._minimap_box_provider is not None:
            try:
                box = self._minimap_box_provider()
            except Exception:
                box = None
            if box is not None and len(box) == 4:
                rects.append(tuple(int(value) for value in box))
        return tuple(rects)

    def _poll(self) -> None:
        with self._lock:
            result = self._result
            generation = self._generation
        if result is None or generation == self._seen_generation:
            return
        self._seen_generation = generation
        epoch, frame_id, ts, batch = result
        if epoch != self._epoch:
            # 切图前提交、切图后才返回的批次：一律丢弃，不污染当前帧。
            self.dropped += 1
            return
        self._batch = _Batch(
            frame_id=int(frame_id),
            ts=float(ts),
            detections=tuple(batch.detections),
            frame_size=tuple(batch.frame_size),
            class_names=dict(batch.class_names),
            infer_ms=float(batch.infer_ms),
        )
        self._timings.yolo_ms = float(batch.infer_ms)

    def _submit(self, frame_id: int, ts: float, frame: np.ndarray) -> None:
        now = self._clock()
        if self._interval > 0.0 and now - self._last_submit < self._interval:
            return
        self._last_submit = now
        with self._lock:
            self._pending = _Job(self._epoch, frame_id, ts, frame)
        self._wake.set()

    def _take(self) -> _Job | None:
        with self._lock:
            job = self._pending
            self._pending = None
        if job is None:
            return None
        # 采集帧虽不被下游改写，仍按「取走即拷贝」的约定隔离，推理线程与视觉线程互不影响。
        return _Job(job.epoch, job.frame_id, job.ts, job.frame.copy())

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self._take()
            if job is None:
                self._wake.wait(0.2)
                self._wake.clear()
                continue
            try:
                batch = self._detector.detect(job.frame)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                continue
            with self._lock:
                self._result = (job.epoch, job.frame_id, job.ts, batch)
                self._generation += 1


def _inside(x: float, y: float, rects: tuple[tuple[int, int, int, int], ...]) -> bool:
    for rect_x, rect_y, rect_w, rect_h in rects:
        if rect_x <= x < rect_x + rect_w and rect_y <= y < rect_y + rect_h:
            return True
    return False


def _overlap_ratio(box, rects: tuple[tuple[int, int, int, int], ...]) -> float:
    """框体落入任一排除区的最大面积占比（同一次并行排除多个矩形时取最大）。"""
    area = max(0.0, float(box.x2 - box.x1)) * max(0.0, float(box.y2 - box.y1))
    if area <= 1e-6:
        return 0.0
    best = 0.0
    for rect_x, rect_y, rect_w, rect_h in rects:
        ix1 = max(float(box.x1), float(rect_x))
        iy1 = max(float(box.y1), float(rect_y))
        ix2 = min(float(box.x2), float(rect_x + rect_w))
        iy2 = min(float(box.y2), float(rect_y + rect_h))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        best = max(best, inter / area)
    return best
