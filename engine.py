"""组合根：把 T2.1~T2.5 串成一条感知→状态链，并按 10~15Hz 发布只读快照。

线程模型（《UI架构》/《六层详解》）：
- 采集 + 小地图 + OCR 请求 + 状态估计 + 平台归属全部在 ``PerceptionPump`` 的视觉线程内完成；
- 本类只把结果打包成不可变 ``UIStateSnapshot``，HUD 线程按 10~15Hz 读取最新一份；
- UI 侧只调用 ``latest_snapshot()`` / ``topology()`` 两个只读入口，不参与任何计算。

地图绑定（T2.6）：
- ``map_id`` 来自小地图 OCR（``MapNameAdapter``），确认后调用 ``bind_map()``；
- 绑定时同步 ``platform_tracker.set_map(map_id)`` 与
  ``estimator.set_measurement_step(geometry.step_x)``，并重置滤波器；
- OCR 失败（None）不会清掉手动/上次绑定的地图，避免 HUD 闪断。
"""

from __future__ import annotations

import math
import time

from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

from contracts import UIStateSnapshot, VisionView, WorldState
from perception.alerts import AlertWatcher
from perception.capture_source import CaptureCardSource, CaptureSource
from perception.cv_player import CvPlayerAdapter
from perception.map_name import MapNameAdapter
from perception.minimap import MinimapAdapter
from perception.minimap_geometry import MinimapGeometry, half_up
from perception.pump import PerceptionPump
from perception.rune import RuneTemplateDetector
from perception.status_bar import StatusBarReader
from perception.timing import PerceptionTimings
from perception.vision import VisionAdapter
from world.platform import PlatformMap, PlatformTracker
from world.monster_fusion import MonsterFusion
from world.monster_tracker import MonsterTracker
from world.state_estimator import StateEstimator

DATA_ROOT = Path(__file__).resolve().parent / "data"
DEFAULT_PUBLISH_HZ = 12.0
_MIN_PUBLISH_HZ = 10.0
_MAX_PUBLISH_HZ = 15.0
# YOLO 玩家框按小地图世界位移做逐帧补偿的上限：超过视为切图/瞬移/误检，不修正。
# 关键帧只比当前帧早 30~150ms（走路 ≤21px），给到 64px 已足够；
# 之前 180px 会把框直接拽到别处（黄点重定位跳一格就能拉出上百像素）。
_YOLO_PLAYER_MOTION_LIMIT_PX = 64.0


class SnapshotPublisher:
    """按固定频率把最新世界状态固化成只读快照（latest-wins）。"""

    def __init__(self, hz: float = DEFAULT_PUBLISH_HZ) -> None:
        hz = float(hz)
        if not _MIN_PUBLISH_HZ <= hz <= _MAX_PUBLISH_HZ:
            raise ValueError(f"快照频率必须在 {_MIN_PUBLISH_HZ:g}~{_MAX_PUBLISH_HZ:g}Hz: {hz}")
        self._interval = 1.0 / hz
        self._latest: UIStateSnapshot | None = None
        self._last_ts: float | None = None
        self.count = 0

    def maybe_publish(
        self, ts: float, build: Callable[[], UIStateSnapshot]
    ) -> UIStateSnapshot | None:
        last = self._last_ts
        # ts 回退（新会话/回放重置）时立即发布。
        if last is not None and ts >= last and ts - last < self._interval:
            return self._latest
        self._last_ts = ts
        self._latest = build()
        self.count += 1
        return self._latest

    def force_next(self) -> None:
        """下一帧强制发布快照（切图等关键状态变化立即同步给 runtime/UI）。"""
        self._last_ts = None

    def latest(self) -> UIStateSnapshot | None:
        return self._latest


class PerceptionEngine:
    """感知组合根：采集 → 坐标 → 状态估计 → 平台归属 → 只读快照。"""

    def __init__(
        self,
        source: CaptureSource | None = None,
        *,
        data_root: Path | str | None = None,
        display_scale: float = 1.0,
        keys_provider: Callable[[], Iterable[str]] | None = None,
        publish_hz: float = DEFAULT_PUBLISH_HZ,
        initial_map_id: int | None = None,
        recorder=None,
        state_provider=None,
        vision: VisionAdapter | None = None,
        enable_vision: bool = True,
        cv_player: CvPlayerAdapter | None = None,
        enable_cv: bool = True,
        fusion: MonsterFusion | None = None,
        enable_fusion: bool = True,
        tracker: MonsterTracker | None = None,
        enable_mot: bool = True,
        status_bar: StatusBarReader | None = None,
        enable_status_bar: bool = True,
        alerts: AlertWatcher | None = None,
        enable_alerts: bool = True,
        safety_profile_path: Path | str | None = None,
        rune_detector: RuneTemplateDetector | None = None,
        enable_rune: bool = True,
        shm_publisher=None,
        heavy_enabled_provider=None,
        physics_profile_path: Path | str | None = None,
    ) -> None:
        self._data_root = Path(data_root) if data_root is not None else DATA_ROOT
        self._timings = PerceptionTimings()
        self._source = source if source is not None else CaptureCardSource.from_profile()
        self._pump = PerceptionPump(self._source, self._timings)
        self._map_name = MapNameAdapter()
        # T5.3 小地图符文模板检测：缺模板/未配置时静默降级（rune_pos 恒 None）。
        self._rune = rune_detector
        self.rune_error = ""
        if self._rune is None and enable_rune:
            try:
                self._rune = RuneTemplateDetector()
            except Exception as exc:
                self.rune_error = f"{type(exc).__name__}: {exc}"
        self._minimap = MinimapAdapter(
            timings=self._timings,
            display_scale=display_scale,
            geometry_provider=self._geometry_for,
            map_name=self._map_name,
            rune_detector=self._rune,
        )
        self._physics_profile_path = physics_profile_path
        self._estimator = StateEstimator(profile_path=physics_profile_path)
        self._platforms = PlatformTracker()
        self._keys_provider = keys_provider or (lambda: frozenset())
        self._publisher = SnapshotPublisher(publish_hz)
        self._recorder = recorder
        # 运行时把「当前掌权者 / 导航阶段」注入进来，HUD 顶栏才能显示真实状态。
        self._state_provider = state_provider
        # 性能方案三：待命/暂停且无接管时停掉 YOLO/CV/光流等重感知，保留采集/SHM/预览。
        self._heavy_enabled_provider = heavy_enabled_provider
        self._light_mode = False
        # T4.1 视觉适配层：模型/配置缺失时降级为「无视觉」，绝不阻塞已验收的感知主链。
        self._vision = vision
        self.vision_error = ""
        if self._vision is None and enable_vision:
            try:
                self._vision = VisionAdapter(
                    timings=self._timings,
                    minimap_box_provider=lambda: self._minimap.inner_box,
                )
            except Exception as exc:
                self.vision_error = f"{type(exc).__name__}: {exc}"
        # T4.2 CV 人物定位：模板缺失时由适配层自行降级（cv_player 恒为 None），不阻塞主链。
        self._cv = cv_player
        self.cv_error = ""
        if self._cv is None and enable_cv:
            try:
                self._cv = CvPlayerAdapter(
                    timings=self._timings,
                    minimap_box_provider=lambda: self._minimap.inner_box,
                    context_provider=lambda: self._cv_context,
                )
            except Exception as exc:
                self.cv_error = f"{type(exc).__name__}: {exc}"
        # T4.3 打怪坐标系融合：配置缺失时降级为「不融合」，跑图主链不受影响。
        self._fusion = fusion
        self.fusion_error = ""
        if self._fusion is None and enable_fusion:
            try:
                self._fusion = MonsterFusion()
            except Exception as exc:
                self.fusion_error = f"{type(exc).__name__}: {exc}"
        # T4.4 MOT：给怪物框稳定 track_id 与 misses；缺失时退化为直接用当帧检测。
        self._tracker = tracker
        self.mot_error = ""
        if self._tracker is None and enable_mot:
            try:
                self._tracker = MonsterTracker()
            except Exception as exc:
                self.mot_error = f"{type(exc).__name__}: {exc}"
        # T5.1 状态栏读取 + 弹窗告警：配置/模板缺失时自动降级，绝不阻塞感知主链。
        self._status_bar = status_bar
        self.status_bar_error = ""
        if self._status_bar is None and enable_status_bar:
            try:
                self._status_bar = StatusBarReader(profile_path=safety_profile_path)
            except Exception as exc:
                self.status_bar_error = f"{type(exc).__name__}: {exc}"
        self._alerts = alerts
        self.alerts_error = ""
        if self._alerts is None and enable_alerts:
            try:
                self._alerts = AlertWatcher(profile_path=safety_profile_path)
            except Exception as exc:
                self.alerts_error = f"{type(exc).__name__}: {exc}"
        # T7.1 LKVM 共享内存旁路（供 UnifiedMonitor 测谎）：外部注入；不注入则完全不启用。
        self._shm = shm_publisher
        self.shm_error = ""
        self._bound_map_id: int | None = None
        self._ocr_follow = True
        self._last_keys: frozenset[str] = frozenset()
        self._world: WorldState | None = None
        self._last_packet = None
        self._last_frame = None
        self._last_frame_ts: float | None = None
        self._frame_seq = 0
        self._snapshot_frame = None
        self._cv_context: dict | None = None
        # 最近约 3 秒的小地图原始世界坐标（ts, raw_wx, raw_wy），供 YOLO 玩家框补偿
        # 关键帧到当前帧之间的角色自身位移（光流桥接只补了相机位移）。
        self._world_samples: deque[tuple[float, float, float]] = deque(maxlen=180)
        self._started = False
        self._stopped = False
        self._pump.add_consumer(self.process_frame)
        if initial_map_id is not None:
            self.bind_map(initial_map_id)

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._map_name.start()
        if self._vision is not None:
            self._vision.start()
        if self._cv is not None:
            self._cv.start()
        if self._status_bar is not None:
            self._status_bar.start()
        if self._shm is not None and not self._shm.start():
            # 可选旁路：建段失败（同名活写入者/权限不足）只记录，不阻塞采集主链。
            self.shm_error = self._shm.last_error
        self._pump.start()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self._pump.stop()
            self._pump.join(3.0)
            if self._vision is not None:
                self._vision.stop()
            if self._cv is not None:
                self._cv.stop()
            if self._status_bar is not None:
                self._status_bar.stop()
            self._map_name.close()
        finally:
            # 任何退出路径都必须释放命名段：先写 writer_pid=0，再 close/unlink。
            if self._shm is not None:
                self._shm.stop()

    def close(self) -> None:
        self.stop()

    def add_tick_hook(self, hook) -> None:
        """注册主循环钩子：``hook(packet, frame)`` 在每帧感知处理之后被调用。

        运行时组合根（``BotRuntime``）用它把「感知 → 规划 → 运动 → 仲裁」串成同一条
        固定步长主循环，既不用另起线程，也保证钩子看到的是本帧刚更新的世界状态。
        """
        self._pump.add_consumer(hook)

    @property
    def light_mode(self) -> bool:
        """当前是否处于轻载感知（待命/暂停且无重感知需求）。"""
        return self._light_mode

    def heavy_enabled(self) -> bool:
        """调用上层注入的轻载策略；未注入或回调异常时保持正常重感知。"""
        provider = self._heavy_enabled_provider
        if provider is None:
            return True
        try:
            return bool(provider())
        except Exception:
            return True

    def _reset_heavy(self, reason: str) -> None:
        """进入/退出轻载时丢弃 YOLO/CV/MOT 残留批次，避免恢复后误用旧框。"""
        if self._vision is not None:
            self._vision.reset(reason)
        if self._cv is not None:
            self._cv.reset(reason)
        self._cv_context = None
        if self._tracker is not None:
            self._tracker.reset()

    # ---- 只读入口（HUD 线程只允许调这两个） -----------------------------

    def latest_snapshot(self) -> UIStateSnapshot | None:
        return self._publisher.latest()

    def topology(self, map_id: int | None) -> PlatformMap | None:
        """返回与快照 map_id 对应的只读地图；不匹配时返回 None。"""
        if map_id != self._bound_map_id:
            return None
        return self._platforms.platform_map

    @property
    def map_id(self) -> int | None:
        return self._bound_map_id

    @property
    def measurement_step_px(self) -> float:
        return self._estimator.measurement_step_px

    @property
    def measurement_step_source(self) -> str:
        return self._estimator.measurement_step_source

    @property
    def vision(self) -> VisionAdapter | None:
        """T4.1 视觉适配层；模型/配置缺失时为 None（``vision_error`` 说明原因）。"""
        return self._vision

    @property
    def cv(self) -> CvPlayerAdapter | None:
        """T4.2 CV 人物定位适配层；模板缺失时其 ``available`` 为 False（自动降级）。"""
        return self._cv

    @property
    def fusion(self) -> MonsterFusion | None:
        """T4.3 打怪坐标系融合；配置缺失时为 None（``fusion_error`` 说明原因）。"""
        return self._fusion

    @property
    def tracker(self) -> MonsterTracker | None:
        """T4.4 MOT 追踪；配置缺失时为 None（``mot_error`` 说明原因）。"""
        return self._tracker

    @property
    def status_bar(self) -> StatusBarReader | None:
        """T5.1 状态栏读取器；配置缺失时为 None（``status_bar_error`` 说明原因）。"""
        return self._status_bar

    @property
    def alerts(self) -> AlertWatcher | None:
        """T5.1 弹窗告警；模板缺失时 ``available=False``（自动降级）。"""
        return self._alerts

    @property
    def rune(self) -> RuneTemplateDetector | None:
        """T5.3 小地图符文检测；模板缺失时 ``available=False``（自动降级）。"""
        return self._rune

    def notify_vision_reset(self, reason: str = "teleport") -> None:
        """切图 / 瞬移时由上层调用：立即丢弃旧批次并清零桥接累计偏移。"""
        if self._vision is not None:
            self._vision.reset(reason)
        if self._cv is not None:
            self._cv.reset(reason)
        if self._tracker is not None:
            # 跨图残留轨迹会串轨，必须一并清空。
            self._tracker.reset()

    def capture_geometry(self) -> dict | None:
        """当前采集几何快照（采集卡自动定位窗口后为动态 origin；无该能力返回 None）。"""
        getter = getattr(self._source, "geometry", None)
        if not callable(getter):
            return None
        try:
            info = getter()
        except Exception:
            return None
        return info if isinstance(info, dict) else None

    def capture_status(self) -> dict:
        """采集源诊断：后端/设备、协商分辨率与帧率、取帧泵实测帧率。

        采集卡在 DSHOW 下可协商 30/60fps，协商值不一定等于实际到帧节奏；
        ``pump_fps`` 是取帧泵最近 0.5s 窗口的实测值，用来识别「掉帧/半速」。
        """
        source = self._source
        note = ""
        note_getter = getattr(source, "negotiate_note", None)
        if callable(note_getter):
            try:
                note = str(note_getter())
            except Exception:
                note = ""
        negotiated = None
        fps_getter = getattr(source, "capture_fps", None)
        if callable(fps_getter):
            try:
                negotiated = round(float(fps_getter()), 2)
            except Exception:
                negotiated = None
        frame_size = getattr(source, "frame_size", None)
        return {
            "backend": str(getattr(source, "backend", "unknown")),
            "note": note,
            "device_index": getattr(source, "device_index", None),
            "frame_size": list(frame_size) if frame_size else None,
            "negotiated_fps": negotiated,
            "pump_fps": round(float(self._pump.fps), 1),
            "pump_alive": bool(self._pump.is_alive),
            "pump_error": str(getattr(self._pump, "last_error", "")),
            "frame_seq": int(self._frame_seq),
            "frame_age_ms": (
                None
                if self._last_frame_ts is None
                else round(max(0.0, time.perf_counter() - self._last_frame_ts) * 1000.0, 1)
            ),
        }

    def latest_frame(self, max_width: int = 0):
        """只读入口：返回最近一帧（预览面板底图），无帧时返回 None。

        ``max_width=0`` 按原始分辨率返回引用：预缩小再放大是预览模糊的主因。
        采集侧每帧都是新缓冲、引擎只替换引用，因此交引用不涉及跨线程改写；
        需要缩小副本时传正的 ``max_width``。
        """
        return self._fit_frame(self._last_frame, max_width)

    def latest_snapshot_frame(self, max_width: int = 0):
        """只读入口：返回与最新 UIStateSnapshot 同帧的底图，保证预览框与画面同帧对齐。"""
        frame = self._snapshot_frame if self._snapshot_frame is not None else self._last_frame
        return self._fit_frame(frame, max_width)

    def minimap_geometry(self, map_id: int | None = None) -> MinimapGeometry | None:
        """只读入口：当前小地图几何（与感知同一份 step_x / 卷轴偏移口径）。

        仅供 HUD 小地图浮窗 / 电子围栏做归一化↔世界坐标换算，不参与任何业务决策；
        地图不一致或几何未就绪时返回 None。
        """
        adapter = self._minimap
        try:
            current = getattr(adapter, "map_id", None)
            if map_id is not None and current is not None and int(current) != int(map_id):
                return None
            geometry = getattr(adapter, "geometry", None)
        except Exception:
            return None
        return geometry if isinstance(geometry, MinimapGeometry) else None

    @staticmethod
    def _fit_frame(frame, max_width: int = 0):
        if frame is None:
            return None
        if max_width <= 0:
            return frame
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if width <= max_width:
            return frame
        import cv2

        scale = max_width / float(width)
        size = (int(max_width), max(1, half_up(height * scale)))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    # ---- 地图绑定 -------------------------------------------------------

    def bind_map(self, map_id: int | None) -> None:
        """按 map_id 同步平台地图与量化刻度；重复绑定同一张图不重置状态。"""
        if map_id == self._bound_map_id:
            return
        self._bound_map_id = None if map_id is None else int(map_id)
        self._platforms.set_map(self._bound_map_id)
        self._minimap.set_map(self._bound_map_id)
        if self._vision is not None:
            # 切图：晚到的旧图批次一律丢弃，不污染当前帧。
            self._vision.reset("map_change")
        if self._cv is not None:
            self._cv.reset("map_change")
        if self._tracker is not None:
            self._tracker.reset()
        step = self._minimap.measurement_step_px
        if step is not None:
            # T2.3 的几何是每图比例尺的唯一事实源，优先于 profile 占位值。
            self._estimator.set_measurement_step(step, source="map")
        self._estimator.reset()
        # 切图后下一帧立即发布带新 map_id 的快照，避免 runtime 在 10~15Hz 发布间隔内
        # 继续用旧 map_id 航点规划/执行旧动作。
        publisher = getattr(self, "_publisher", None)
        if publisher is not None:
            publisher.force_next()

    def bind_map_manual(self, map_id: int | None) -> None:
        """控制面板手动切图：暂停 OCR 自动跟随，避免下一帧被旧 OCR 结果绑回去。"""
        self._ocr_follow = False
        self._minimap.set_follow_ocr(False)
        self.bind_map(map_id)

    def resume_ocr_follow(self) -> None:
        """恢复“跟随 OCR”：立刻按当前 OCR 结果绑定（尚无结果时等下一轮 OCR）。"""
        self._ocr_follow = True
        self._minimap.set_follow_ocr(True)
        self.bind_map(getattr(self._map_name, "map_id", None))

    def reload_physics(self, profile_path: Path | str | None = None) -> None:
        """T6.2 标定应用：按新 physics_profile 重建状态估计器。

        当前地图几何刻度（``measurement_step_px`` 的 map 来源）必须保留，
        否则标定写回的 profile 兜底值会错误覆盖每图比例尺。
        """
        step = self._estimator.measurement_step_px
        source = self._estimator.measurement_step_source
        self._estimator = StateEstimator(profile_path=profile_path)
        if source == "map":
            self._estimator.set_measurement_step(step, source="map")
        self._estimator.reset()

    def reload_cv(self) -> None:
        """T4.2 标定应用：重新加载 CV 人物模板（标定窗口保存后热生效）。

        模板只影响感知：不重建运动/物理组件，也不打断当前巡逻与战斗。
        """
        if self._cv is None:
            try:
                self._cv = CvPlayerAdapter(
                    timings=self._timings,
                    minimap_box_provider=lambda: self._minimap.inner_box,
                    context_provider=lambda: self._cv_context,
                )
            except Exception as exc:
                self.cv_error = f"{type(exc).__name__}: {exc}"
                return
            self.cv_error = "" if self._cv.available else self._cv.degraded_reason
            self._cv.start()
            return
        try:
            available = self._cv.reload()
        except Exception as exc:
            self.cv_error = f"{type(exc).__name__}: {exc}"
            return
        self.cv_error = "" if available else self._cv.degraded_reason

    def _geometry_for(self, map_id: int, scale: float) -> MinimapGeometry | None:
        try:
            return MinimapGeometry.from_data_dir(map_id, self._data_root, scale)
        except (OSError, ValueError, KeyError):
            return None

    # ---- 每帧处理（视觉线程内） -----------------------------------------

    def _remember_world_sample(self, packet) -> None:
        raw_x, raw_y = getattr(packet, "raw_wx", None), getattr(packet, "raw_wy", None)
        if raw_x is None or raw_y is None:
            return
        try:
            self._world_samples.append((float(packet.ts), float(raw_x), float(raw_y)))
        except (TypeError, ValueError):
            return

    def _world_sample_at(self, ts: float):
        """取离目标时间最近的原始世界坐标样本；超过 150ms 视为不可用。"""
        best = None
        best_dt = 0.15
        for sample in reversed(self._world_samples):
            dt = abs(sample[0] - ts)
            if dt < best_dt:
                best = sample
                best_dt = dt
                if dt <= 1e-6:
                    break
        return best

    def _adjust_yolo_player_motion(self, packet) -> None:
        """参考 ``world_camera`` 思路：把 YOLO 玩家框从关键帧补到当前帧。

        参考全局相机位移桥接只修正了静止背景（相机）位移；玩家自己的世界位移
        （走路/跳跃）没算进去，所以 YOLO 玩家框会拖尾。这里用同帧小地图世界坐标
        差值 Δworld = world(当前) − world(YOLO 关键帧) 叠加到玩家框上，与光流
        相机位移相加即为当前帧屏幕位置（世界/屏幕 1:1，与 CV context 同口径）。
        """
        player = getattr(packet, "yolo_player", None)
        if not isinstance(player, dict):
            return
        bbox = player.get("bbox")
        feet = player.get("feet")
        obs_ts = player.get("obs_ts")
        raw_x, raw_y = getattr(packet, "raw_wx", None), getattr(packet, "raw_wy", None)
        if (
            not bbox
            or len(bbox) != 4
            or not feet
            or len(feet) != 2
            or obs_ts is None
            or raw_x is None
            or raw_y is None
        ):
            return
        try:
            sample = self._world_sample_at(float(obs_ts))
            if sample is None:
                return
            dx = float(raw_x) - float(sample[1])
            dy = float(raw_y) - float(sample[2])
            if not (math.isfinite(dx) and math.isfinite(dy)):
                return
            if (
                abs(dx) > _YOLO_PLAYER_MOTION_LIMIT_PX
                or abs(dy) > _YOLO_PLAYER_MOTION_LIMIT_PX
            ):
                return
            if abs(dx) < 0.25 and abs(dy) < 0.25:
                return
            x1, y1, x2, y2 = (float(value) for value in bbox[:4])
            fx, fy = (float(value) for value in feet[:2])
        except (TypeError, ValueError):
            return
        player["bbox"] = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
        player["feet"] = (fx + dx, fy + dy)
        for key, delta in (("cx", dx), ("cy", dy)):
            value = player.get(key)
            if isinstance(value, (int, float)):
                player[key] = float(value) + delta
        player["world_motion_dx"] = dx
        player["world_motion_dy"] = dy

    def _build_cv_context(self, packet, frame, keys: frozenset[str]) -> dict | None:
        """构造与参考 locator 同帧的小地图/镜头上下文（供 CV world_camera 模式）。

        口径：world 必须用黄点中心世界坐标（扣除 raw_wy 上的脚底固定修正），
        steps 用当前显示比例后的 (step_x, step_y)，与参考 locator 完全一致。
        """
        raw_x = packet.raw_wx
        raw_y = packet.raw_wy
        steps = getattr(self._minimap, "geometry_steps", None)
        inner_box = self._minimap.inner_box
        map_id = self._bound_map_id if self._bound_map_id is not None else self._minimap.map_id
        fresh = False
        if raw_x is not None and raw_y is not None and steps is not None and inner_box is not None:
            try:
                fresh = bool(
                    math.isfinite(float(raw_x))
                    and math.isfinite(float(raw_y))
                    and float(steps[0]) > 0.0
                    and float(steps[1]) > 0.0
                )
            except (TypeError, ValueError):
                fresh = False
        if not fresh:
            return None
        dot_world = (
            float(raw_x),
            float(raw_y) - float(getattr(self._minimap, "dot_y_offset_px", 0.0)),
        )
        map_value = int(map_id or 0)
        step_x, step_y = float(steps[0]), float(steps[1])
        return {
            "fresh": True,
            "world": dot_world,
            "observed_at": float(packet.ts),
            "frame_at": float(packet.ts),
            "map_id": map_value,
            "world_basis": (
                "maplebot",
                map_value,
                tuple(inner_box or ()),
                round(step_x, 6),
                round(step_y, 6),
            ),
            "steps": (step_x, step_y),
            "camera_bounds": {},
            "alignment_age_ms": 0.0,
            "same_frame": True,
            "input_frame_seq": 0,
            "world_frame_seq": 0,
            # 当前采集为经典客户端 1366×768 基线；参考 render_scale_context 默认结果。
            "world_screen_scale": 1.0,
            "world_screen_scale_base": 1.0,
            "world_screen_scale_correction": 1.0,
            "world_screen_scale_auto": True,
            "horizontal_moving": ("left" in keys or "right" in keys),
        }

    def process_frame(self, packet, frame) -> None:
        if self._shm is not None:
            # 插桩点必须最先：此处 frame 是采集原图，未经 YOLO 排除/涂灰与 HUD 叠加，
            # 分辨率即采集分辨率（与 OverrideGuard 控鼠坐标空间一致）。
            # submit 只入队引用（latest-wins），拷贝在独立写线程，绝不阻塞本帧。
            self._shm.submit(frame)
        self._map_name.request(frame)
        self._minimap.observe(packet, frame)
        detected = self._minimap.map_id
        if self._ocr_follow and detected is not None and detected != self._bound_map_id:
            self.bind_map(detected)
        self._remember_world_sample(packet)
        keys = frozenset(str(key).lower() for key in (self._keys_provider() or ()))
        self._last_keys = keys
        if self.heavy_enabled():
            if self._light_mode:
                self._light_mode = False
                self._reset_heavy("resume")
            if self._vision is not None:
                # 只写 ObservationPacket 的第 1 层字段；推理在独立线程，不阻塞本帧。
                self._vision.observe(packet, frame)
                self._adjust_yolo_player_motion(packet)
            if self._cv is not None:
                # 排在 YOLO 之后：CV 需要读本帧 yolo_player 做朝向互证。
                self._cv_context = self._build_cv_context(packet, frame, keys)
                self._cv.observe(packet, frame, context=self._cv_context)
                packet.cv_miss_reason = str(
                    getattr(self._cv, "last_miss_reason", "") or ""
                )
        else:
            # 轻载模式：只跑采集、SHM、小地图、状态栏、告警与预览；
            # 停掉 YOLO/CV/光流，恢复时由 _reset_heavy 清掉暂停前残留批次。
            if not self._light_mode:
                self._light_mode = True
                self._reset_heavy("standby")
            packet.monsters = []
            packet.drops = []
            packet.yolo_player = None
            packet.cv_player = None
            if self._vision is not None:
                view = VisionView()
                view.reset_reason = "standby"
                packet.vision = view
        if self._alerts is not None:
            # 测谎/掉线弹窗告警只写 packet.alerts，不做任何业务判断。
            self._alerts.observe(packet, frame)
        if self._status_bar is not None:
            self._status_bar.observe(packet, frame)
        world = self._estimator.update(packet, keys)
        world = self._platforms.resolve(world)
        if self._fusion is not None:
            # 第 2 层融合：把怪物框换算成人怪相对坐标（不改动定位与平台归属）。
            tracked = self._tracker.update(packet) if self._tracker is not None else None
            world = self._fusion.resolve(world, packet, tracked)
        # T5.1/T5.3：状态栏、告警与事件观测只透传给第 4 层，不参与滤波与平台归属。
        world.status_bar = packet.status_bar
        world.alerts = tuple(packet.alerts)
        world.red_dots = tuple(packet.red_dots or ())
        world.rune_pos = packet.rune_pos
        world.drops = tuple(dict(item) for item in (packet.drops or ()))
        world.yolo_player = packet.yolo_player
        world.cv_player = packet.cv_player
        self._world = world
        self._last_packet = packet
        self._last_frame = frame
        self._last_frame_ts = float(packet.ts)
        self._frame_seq += 1
        published_before = self._publisher.count
        self._publisher.maybe_publish(packet.ts, self._build_snapshot)
        if self._publisher.count != published_before:
            # 预览底图与快照使用同一帧引用：预览框不再画在“更新的一帧”上导致拖尾。
            self._snapshot_frame = frame
        self._record(packet, world)

    def _record(self, packet, world) -> None:
        """常驻 30s 环形缓冲：每帧记一条，出问题可一键导出 ``.jsonl`` 现场。"""
        if self._recorder is None:
            return
        snapshot = self._publisher.latest()
        self._recorder.add(
            ts=packet.ts,
            world=world,
            packet=packet,
            step=None,
            nav_state="IDLE" if snapshot is None else snapshot.nav_state,
            step_index=0,
            step_total=0,
            request=None,
            map_id=self._bound_map_id,
            perf=self._timings.snapshot(),
        )

    def export_replay(self, path) -> Path | None:
        """把环形缓冲导出成 ``.jsonl``；未配置录制器时返回 None。"""
        if self._recorder is None:
            return None
        return self._recorder.export(path)

    def _build_snapshot(self) -> UIStateSnapshot:
        packet = self._last_packet
        world = self._world
        if world is None:
            world = WorldState(0.0, 0.0, 0.0, 0.0, 0.0, None, None)
        # 快照必须与引擎内部状态彻底解耦：WorldState 可变，这里做浅拷贝并复制列表。
        frozen_world = replace(
            world,
            monsters=list(world.monsters),
            active_guards=[dict(item) for item in (world.active_guards or ())],
        )
        owner, nav_state = "Idle", "IDLE"
        extra: dict = {}
        if self._state_provider is not None:
            try:
                result = self._state_provider()
                owner, nav_state = result[0], result[1]
                # 第三项可选：Brain/Combat 运行态，用于 T4.6 视觉监控页。
                if len(result) >= 3 and isinstance(result[2], dict):
                    extra = result[2]
            except Exception:
                owner, nav_state = "Idle", "IDLE"
        return UIStateSnapshot(
            ts=float(packet.ts) if packet is not None else time.perf_counter(),
            control_owner=str(owner),
            pressed_keys=tuple(sorted(self._last_keys)),
            world=frozen_world,
            route=extra.get("route"),
            nav_state=str(nav_state),
            perf=self._timings.snapshot(),
            alerts=tuple(packet.alerts) if packet is not None else (),
            map_id=self._bound_map_id,
            ready=bool(self._estimator.ready),
            measurement_step_px=self._estimator.measurement_step_px,
            # 视觉预览用：第 1 层原始观测（只读拷贝，UI 不得回写）。
            vision=packet.vision if packet is not None else None,
            detections=tuple(dict(item) for item in packet.monsters) if packet is not None else (),
            yolo_player=None if packet is None or packet.yolo_player is None else dict(packet.yolo_player),
            cv_player=None if packet is None or packet.cv_player is None else dict(packet.cv_player),
            minimap_view=packet.minimap_view if packet is not None else None,
            frame_size=self._frame_size(),
            combat=extra.get("combat"),
            status_bar=packet.status_bar if packet is not None else None,
            override=extra.get("override"),
            runtime=extra.get("runtime"),
            shm=extra.get("shm"),
        )

    def _frame_size(self) -> tuple[int, int] | None:
        frame = self._last_frame
        if frame is None:
            return None
        return int(frame.shape[1]), int(frame.shape[0])
