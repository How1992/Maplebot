"""第 2 层 MOT 多目标跟踪（T4.4）：给每个怪物框稳定的 ``track_id`` 与新鲜度。

为什么需要：YOLO 在受击闪白、技能特效遮挡、死亡消散期会漏检，
直接用单帧检测会让「可攻击目标」疯狂跳变（打尸体 / 空挥 / 在两只怪间抖）。
本层把逐帧检测串成轨迹，用 ``misses`` 与 ``obs_ts`` 表达「多久没被真实命中」。

铁律（蓝图 T4.4 / 对照表 一-4、一-5、五-2）：

1. **渲染连续性 ≠ 攻击判定**：掉帧时按阻尼外推维持框位（``extrapolated=True``），
   但 ``obs_ts`` 只在**真实模型命中**时刷新，外推帧一律 ``is_fresh=False``；
2. **失活回收双条件**：已确认轨迹超 ``recycle_buffer_sec`` 未更新即回收；
   从未命中的新轨迹连续 ``recycle_misses`` 次漏检即回收（防误检残留）；
3. **衰减外推**：``decay = max(decay_floor, 1 - decay_base * dt)``，速度逐帧衰减，
   长时间漏检不会把框推出画面；
4. **关联门限**：中心距 ≤ ``assoc_distance_px``，且（IoU ≥ ``assoc_min_iou``
   或中心距 ≤ ``assoc_close_distance_px``）——近距离优先，避免两只怪贴脸时串轨。

命名红线：本模块的轨迹类型叫 ``MobTrack``，禁止沿用参考实现的 ``TrackedMob``。
纯 Python 无 IO，可离线单测与回放。
"""

from __future__ import annotations

import json

from dataclasses import dataclass, field
from pathlib import Path

from contracts import ObservationPacket

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

_REQUIRED_KEYS = (
    "assoc_distance_px",
    "assoc_close_distance_px",
    "assoc_min_iou",
    "velocity_alpha",
    "decay_base",
    "decay_floor",
    "recycle_buffer_sec",
    "recycle_misses",
    "new_track_grace_sec",
)


def load_mot_params(path: Path | str | None = None) -> dict:
    """读取 ``combat_profile.mot`` 段；缺字段直接报错，不兜底默认值。"""
    target = Path(path) if path is not None else DEFAULT_COMBAT_PROFILE
    profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("mot")
    if not isinstance(section, dict):
        raise ValueError("combat_profile 缺少 mot 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"combat_profile.mot 缺少字段: {missing}")
    params = {key: float(section[key]) for key in _REQUIRED_KEYS}
    if params["recycle_misses"] < 1:
        raise ValueError("mot.recycle_misses 必须 ≥ 1")
    if params["recycle_buffer_sec"] <= 0:
        raise ValueError("mot.recycle_buffer_sec 必须为正")
    params["dying_recycle_sec"] = max(
        0.0,
        float(section.get("dying_recycle_sec", min(params["recycle_buffer_sec"] * 0.5, 0.5))),
    )
    return params


@dataclass
class MobTrack:
    """一条怪物轨迹（内部可变；对外只输出字典快照）。"""

    track_id: int
    cls: int
    name: str
    score: float
    bbox: tuple[float, float, float, float]
    cx: float
    cy: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0
    obs_ts: float = 0.0
    frame_id: int = 0
    hits: int = 0
    misses: int = 0
    last_ts: float = 0.0
    bridged: bool = False
    state: str = "live"
    is_guard: bool = False
    guard_key: str = ""
    guard_priority: int = 0

    @property
    def time_since_update(self) -> float:
        return 0.0 if self.last_ts <= 0.0 else max(0.0, self._now - self.last_ts)

    _now: float = field(default=0.0, repr=False)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "cls": self.cls,
            "name": self.name,
            "score": self.score,
            "bbox": self.bbox,
            "cx": self.cx,
            "cy": self.cy,
            "w": self.w,
            "h": self.h,
            "vx": self.vx,
            "vy": self.vy,
            "obs_ts": self.obs_ts,
            "frame_id": self.frame_id,
            "hits": self.hits,
            "misses": self.misses,
            "time_since_update": self.time_since_update,
            "bridged": self.bridged,
            "extrapolated": self.misses > 0,
            "state": self.state,
            "is_guard": self.is_guard,
            "guard_key": self.guard_key,
            "guard_priority": self.guard_priority,
        }


class MonsterTracker:
    """贪心关联 + 阻尼外推 + 双条件回收。``params`` 可注入（离线单测）。"""

    def __init__(
        self,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        dying_ids=None,
    ) -> None:
        self._p = dict(params) if params is not None else load_mot_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._p]
        if missing:
            raise ValueError(f"combat_profile.mot 缺少字段: {missing}")
        self._assoc = float(self._p["assoc_distance_px"])
        self._close = float(self._p["assoc_close_distance_px"])
        self._min_iou = float(self._p["assoc_min_iou"])
        self._alpha = min(max(float(self._p["velocity_alpha"]), 0.0), 1.0)
        self._decay_base = float(self._p["decay_base"])
        self._decay_floor = float(self._p["decay_floor"])
        self._buffer = float(self._p["recycle_buffer_sec"])
        self._recycle_misses = int(self._p["recycle_misses"])
        self._grace = float(self._p["new_track_grace_sec"])
        self._dying_buffer = max(
            0.0,
            float(self._p.get("dying_recycle_sec", min(self._buffer * 0.5, 0.5))),
        )
        self._dying_ids = frozenset(int(value) for value in (dying_ids or ()))
        self._tracks: list[MobTrack] = []
        self._next_id = 1
        self._last_batch_frame_id: int | None = None
        self._last_batch_ts: float | None = None
        self.recycled = 0
        self.created = 0

    # ---- 只读状态 -------------------------------------------------------

    @property
    def tracks(self) -> tuple[MobTrack, ...]:
        return tuple(self._tracks)

    def reset(self) -> None:
        """切图 / 瞬移：丢弃全部轨迹，避免跨图串轨。"""
        self._tracks.clear()
        self._last_batch_frame_id = None
        self._last_batch_ts = None

    # ---- 每帧更新 -------------------------------------------------------

    def update(self, packet: ObservationPacket) -> list[dict]:
        """吃一帧检测结果，返回全部存活轨迹（含外推框）的字典快照。"""
        ts = float(packet.ts)
        detections = [item for item in (packet.monsters or ()) if _valid(item)]
        batch_kind = self._classify_batch(packet, detections)
        if batch_kind == "rebased":
            # 光流重基准/无效旧帧：零位移旧框不是新命中，只外推拖延 misses，不得续命。
            for track in self._tracks:
                self._predict(track, ts)
                track.misses += 1
                track._now = ts
            self._recycle(ts)
            return [track.to_dict() for track in self._tracks]
        if batch_kind == "same":
            # 同一批次正常复用帧（60Hz 桥接帧，20Hz YOLO）：既不是漏检也不给真实命中续命。
            # 只推进 _now、用本帧桥接后的框位同步几何，misses/hits/obs_ts/last_ts 全部不动。
            for track in self._tracks:
                track._now = ts
            pairs = self._associate(detections)
            matched_dets: set[int] = set()
            for track_index, det_index, _distance in pairs:
                track = self._tracks[track_index]
                item = detections[det_index]
                matched_dets.add(det_index)
                if _is_template_guard(item) and _is_fresh_template_scan(track, item):
                    # 模板扫描独立于 YOLO 批次：只有真实新扫描命中才刷新该守卫轨，
                    # 保持帧（template_held）与普通 YOLO 轨都不刷新 hits/obs_ts/misses。
                    self._apply(track, item, ts)
                else:
                    self._apply_same_batch(track, item, ts)
            # 模板守卫是当前帧独立扫描结果：same 批次复用帧也允许新建轨迹；
            # 普通 YOLO 新框仍必须等新批次，避免桥接复用帧误建重复轨。
            for det_index, item in enumerate(detections):
                if det_index in matched_dets:
                    continue
                if _is_template_guard(item):
                    self._tracks.append(self._spawn(item, ts))
            self._recycle(ts)
            return [track.to_dict() for track in self._tracks]
        self._remember_batch(packet)
        for track in self._tracks:
            self._predict(track, ts)

        pairs = self._associate(detections)
        matched_tracks = set()
        matched_dets: set[int] = set()
        for track_index, det_index, _distance in pairs:
            track = self._tracks[track_index]
            item = detections[det_index]
            if _is_template_guard(item) and not _is_fresh_template_scan(track, item):
                # 模板守卫帧间保持：几何同步但不误刷 hits/obs_ts/last_ts。
                self._apply_same_batch(track, item, ts)
            else:
                self._apply(track, item, ts)
            matched_tracks.add(track_index)
            matched_dets.add(det_index)

        for index, track in enumerate(self._tracks):
            if index in matched_tracks:
                continue
            track.misses += 1
            track._now = ts

        for index, item in enumerate(detections):
            if index in matched_dets:
                continue
            self._tracks.append(self._spawn(item, ts))

        self._recycle(ts)
        return [track.to_dict() for track in self._tracks]

    def _classify_batch(self, packet: ObservationPacket, detections: list[dict]) -> str:
        """把本帧批次分为 rebased / same / new 三种语义。"""
        vision = packet.vision
        if vision is None:
            return self._classify_without_meta(packet, detections)
        reason = str(getattr(vision, "reset_reason", "") or "")
        if reason:
            return "rebased"
        batch_fid = getattr(vision, "batch_frame_id", None)
        batch_ts = getattr(vision, "batch_ts", None)
        if batch_fid is None and batch_ts is None:
            return self._classify_without_meta(packet, detections)
        if batch_fid is not None and self._last_batch_frame_id is not None:
            if int(batch_fid) < self._last_batch_frame_id:
                return "rebased"
        if batch_ts is not None and self._last_batch_ts is not None:
            if float(batch_ts) < self._last_batch_ts - 1e-9:
                return "rebased"
        same_fid = (
            batch_fid is not None
            and self._last_batch_frame_id is not None
            and int(batch_fid) == self._last_batch_frame_id
        )
        same_ts = (
            batch_ts is not None
            and self._last_batch_ts is not None
            and abs(float(batch_ts) - self._last_batch_ts) <= 1e-9
        )
        return "same" if (same_fid or same_ts) else "new"

    def _classify_without_meta(self, packet: ObservationPacket, detections: list[dict]) -> str:
        """vision 缺失 batch 元数据时保留旧的 obs_ts 回退判断。"""
        if detections and self._last_batch_ts is not None:
            obs_list = [float(item.get("obs_ts", packet.ts)) for item in detections]
            if max(obs_list) <= self._last_batch_ts + 1e-9:
                return "rebased"
        return "new"

    def _apply_same_batch(self, track: MobTrack, item: dict, ts: float) -> None:
        """同批次复用帧：仅同步桥接后的几何与渲染标记，不刷新命中/时效统计。"""
        track.cx = float(item["cx"])
        track.cy = float(item["cy"])
        track.bbox = tuple(float(value) for value in item["bbox"])
        track.w = float(item.get("w", track.w))
        track.h = float(item.get("h", track.h))
        track.score = float(item.get("score", track.score))
        track.bridged = bool(item.get("bridged", False))
        if bool(item.get("is_guard", False)):
            track.is_guard = True
            track.guard_key = str(item.get("guard_key", track.guard_key) or track.guard_key)
            track.guard_priority = int(
                item.get("guard_priority", track.guard_priority) or track.guard_priority
            )
        track._now = ts

    def _remember_batch(self, packet: ObservationPacket) -> None:
        vision = packet.vision
        if vision is not None:
            batch_fid = getattr(vision, "batch_frame_id", None)
            batch_ts = getattr(vision, "batch_ts", None)
            if batch_fid is not None:
                self._last_batch_frame_id = int(batch_fid)
            if batch_ts is not None:
                self._last_batch_ts = float(batch_ts)
            return
        detections = [item for item in (packet.monsters or ()) if _valid(item)]
        if detections:
            self._last_batch_ts = max(float(item.get("obs_ts", packet.ts)) for item in detections)

    # ---- 预测 / 更新 ----------------------------------------------------

    def _predict(self, track: MobTrack, ts: float) -> None:
        """阻尼外推：速度按 decay 衰减，长时间漏检也不会飞出画面。"""
        track._now = ts
        dt = ts - track.last_ts if track.last_ts > 0.0 else 0.0
        if dt <= 0.0:
            return
        decay = max(self._decay_floor, 1.0 - self._decay_base * dt)
        track.vx *= decay
        track.vy *= decay
        track.cx += track.vx * dt
        track.cy += track.vy * dt
        track.bbox = (
            track.cx - track.w * 0.5,
            track.cy - track.h * 0.5,
            track.cx + track.w * 0.5,
            track.cy + track.h * 0.5,
        )

    def _apply(self, track: MobTrack, item: dict, ts: float) -> None:
        """关联成功：更新位置/速度/命中时间，misses 清零。"""
        dt = ts - track.last_ts if track.last_ts > 0.0 else 0.0
        cx = float(item["cx"])
        cy = float(item["cy"])
        if dt > 1e-3:
            measured_vx = (cx - track.cx) / dt
            measured_vy = (cy - track.cy) / dt
            track.vx = self._alpha * measured_vx + (1.0 - self._alpha) * track.vx
            track.vy = self._alpha * measured_vy + (1.0 - self._alpha) * track.vy
        track.cx, track.cy = cx, cy
        track.bbox = tuple(float(value) for value in item["bbox"])
        track.w = float(item.get("w", track.w))
        track.h = float(item.get("h", track.h))
        track.score = float(item.get("score", track.score))
        incoming_cls = int(item.get("cls", track.cls))
        incoming_state = self._item_state(item)
        # 跨类死亡框关联时保留原活怪类别身份，后续闪帧同类别 live 仍归入该 dying 轨迹，
        # 不会另建一条可攻击的新 live 轨迹。
        if incoming_state == "live" or incoming_cls == track.cls:
            track.cls = incoming_cls
            track.name = str(item.get("name", track.name))
        track.bridged = bool(item.get("bridged", False))
        if bool(item.get("is_guard", False)) or track.is_guard:
            track.is_guard = True
            track.guard_key = str(item.get("guard_key", track.guard_key) or track.guard_key)
            track.guard_priority = int(
                item.get("guard_priority", track.guard_priority) or track.guard_priority
            )
        # 死亡态单向收敛：已经 dying/dead 的轨迹不得因闪帧/误检 live 复活。
        rank = {"live": 0, "dying": 1, "dead": 2}
        if rank.get(incoming_state, 0) > rank.get(track.state, 0):
            track.state = incoming_state
        elif track.state not in ("dying", "dead"):
            track.state = incoming_state
        # 铁律 1：obs_ts 只认真实模型命中；外推帧绝不刷新。
        track.obs_ts = float(item.get("obs_ts", ts))
        track.frame_id = int(item.get("frame_id", 0))
        track.hits += 1
        track.misses = 0
        track.last_ts = ts
        track._now = ts

    def _spawn(self, item: dict, ts: float) -> MobTrack:
        self.created += 1
        track = MobTrack(
            track_id=self._next_id,
            cls=int(item["cls"]),
            name=str(item.get("name", "")),
            score=float(item.get("score", 0.0)),
            bbox=tuple(float(value) for value in item["bbox"]),
            cx=float(item["cx"]),
            cy=float(item["cy"]),
            w=float(item.get("w", 0.0)),
            h=float(item.get("h", 0.0)),
            obs_ts=float(item.get("obs_ts", ts)),
            frame_id=int(item.get("frame_id", 0)),
            hits=1,
            misses=0,
            last_ts=ts,
            bridged=bool(item.get("bridged", False)),
            state=self._item_state(item),
            is_guard=bool(item.get("is_guard", False)),
            guard_key=str(item.get("guard_key", "") or ""),
            guard_priority=int(item.get("guard_priority", 0) or 0),
            _now=ts,
        )
        self._next_id += 1
        return track

    def _item_state(self, item: dict) -> str:
        state = str(item.get("state", "live") or "live").strip().lower()
        if state not in ("live", "dying", "dead"):
            state = "live"
        if state == "live":
            try:
                if int(item.get("cls", -1)) in self._dying_ids:
                    return "dying"
            except (TypeError, ValueError):
                pass
        return state

    # ---- 关联 -----------------------------------------------------------

    def _associate(self, detections: list[dict]) -> list[tuple[int, int, float]]:
        """贪心最近优先；返回 (轨迹下标, 检测下标, 距离)。"""
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self._tracks):
            for det_index, item in enumerate(detections):
                item_cls = int(item["cls"])
                same_cls = track.cls == item_cls
                item_is_guard = bool(item.get("is_guard", False))
                if item_is_guard != bool(track.is_guard):
                    continue
                if item_is_guard and str(item.get("guard_key", "") or "") != track.guard_key:
                    continue
                item_state = self._item_state(item)
                cross_dying = (
                    not same_cls
                    and item_state in ("dying", "dead")
                    and track.state not in ("dying", "dead")
                )
                if not same_cls and not cross_dying:
                    # 类别不同不关联：不同怪种贴在一起时也不串轨。
                    continue
                distance = _distance(track.cx, track.cy, float(item["cx"]), float(item["cy"]))
                if distance > self._assoc:
                    continue
                iou = _iou(track.bbox, tuple(float(value) for value in item["bbox"]))
                if iou < self._min_iou and distance > self._close:
                    continue
                # 跨类死亡框只接受高 IoU 或贴脸重叠，避免把旁边不同种类误并。
                if cross_dying and iou < self._min_iou and distance > self._close:
                    continue
                candidates.append((distance, track_index, det_index))
        candidates.sort()
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        pairs: list[tuple[int, int, float]] = []
        for distance, track_index, det_index in candidates:
            if track_index in used_tracks or det_index in used_dets:
                continue
            used_tracks.add(track_index)
            used_dets.add(det_index)
            pairs.append((track_index, det_index, distance))
        return pairs

    # ---- 回收 -----------------------------------------------------------

    def _recycle(self, ts: float) -> None:
        """双条件回收。

        - 已确认轨迹（``hits >= 2``）：只要 ``recycle_buffer_sec`` 内有更新就保留，
          给受击闪白/特效遮挡留足容忍；
        - 只命中过一次的新框：需同时满足「连续漏检 ≥ ``recycle_misses``」与
          「距首次命中已过 ``new_track_grace_sec``」才回收——前者防误检残留，
          后者保证 50ms 级别的闪白不会把真怪删掉。
        """
        alive: list[MobTrack] = []
        for track in self._tracks:
            age = ts - track.last_ts
            if track.state in ("dying", "dead"):
                # 死亡态不等同活怪，缩短保留时间并绝不允许继续被攻击。
                if age > self._dying_buffer:
                    self.recycled += 1
                    continue
                alive.append(track)
                continue
            if track.hits >= 2:
                if age > self._buffer:
                    self.recycled += 1
                    continue
            elif track.misses >= self._recycle_misses and age > self._grace:
                self.recycled += 1
                continue
            alive.append(track)
        self._tracks = alive


def _is_template_guard(item: dict) -> bool:
    return str(item.get("source", "") or "") == "guard_template"


def _is_fresh_template_scan(track: MobTrack, item: dict) -> bool:
    if bool(item.get("template_held", False)):
        return False
    try:
        obs_ts = float(item.get("obs_ts", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return obs_ts > track.obs_ts + 1e-9


def _valid(item: dict) -> bool:
    try:
        return (
            item.get("bbox") is not None
            and len(item["bbox"]) == 4
            and float(item.get("score", 0.0)) >= 0.0
            and item.get("cx") is not None
            and item.get("cy") is not None
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def _distance(x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    return (dx * dx + dy * dy) ** 0.5


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0
