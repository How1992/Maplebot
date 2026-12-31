"""第 2 层打怪坐标系融合（T4.3）：把第 1 层的怪物框换算成人怪相对关系。

职责边界：
- 只消费 ``ObservationPacket``（怪物框 / 玩家框 / 视觉段）与 ``WorldState``，
  输出填好相对坐标的 ``WorldState.monsters``；
- **不做**索敌决策、不提交 ``KeyRequest``、不碰 ``input/``（Combat 属 T4.5）；
- 纯 Python 无 IO，可离线单测与回放。

坐标口径（主画面像素，原点左上，Y 向下）::

    role_feet = (feet_x, feet_y)          角色脚底（CV 优先，YOLO 兜底）
    monster   = (cx, cy)                  怪物框中心
    dx = cx - feet_x                      正 = 画面右侧
    dy = feet_y - cy                      正 = 角色**上方**

``dx/dy`` 保留屏幕符号（便于 HUD 与排错），语义分类另给两个字段：

- ``side``：朝向已知时为 ``front`` / ``back``，朝向未知时退化为 ``right`` / ``left``；
- ``height``：``above`` / ``level`` / ``below``（阈值来自 ``combat_profile.fusion``）。

攻击门禁（``attackable``，任一不满足即 False，原因写 ``gate_reason``）：

1. 帧级：``ObservationPacket.vision.usable_for_attack``
   —— T4.1 已内含「光流位移 ≤ ``attack_bridge_tolerance_px``」的容差判定，
   **微动帧照常放行**；本层不再重复用框级 ``bridged`` 判死，否则会把
   0 < 位移 ≤ 容差 的可攻击帧误杀（``bridged`` 仅作渲染/诊断标记）；
2. 时效：``packet.ts - obs_ts <= max_obs_age_sec``；
3. 漏检：MOT 轨迹的 ``misses <= max_misses``（T4.4，防打尸体/空挥）；
4. 锚点：能拿到角色脚底与朝向（拿不到就没法算身前身后，不得攻击）。

``is_fresh`` 只认真实模型命中：光流外推帧（``extrapolated=True``）不刷新 ``obs_ts``，
自然在门禁 2 上过期。
"""

from __future__ import annotations

import json
import math

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from contracts import ObservationPacket, WorldState

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

_REQUIRED_FUSION_KEYS = (
    "lateral_deadband_px",
    "above_min_px",
    "below_min_px",
    "max_obs_age_sec",
    "max_misses",
    "require_usable_for_attack",
)

FRONT = "front"
BACK = "back"
RIGHT = "right"
LEFT = "left"
CENTER = "center"
ABOVE = "above"
LEVEL = "level"
BELOW = "below"
# CV 左右特征分差低于该值 = 特征区域左右对称，CV 分不出朝向，改用 YOLO 朝向类兜底。
WEAK_FACING_MARGIN = 0.03


def load_combat_profile(path: Path | str | None = None) -> dict:
    """读取战斗配置；缺段缺字段直接报错，不在代码里兜底默认值。"""
    target = Path(path) if path is not None else DEFAULT_COMBAT_PROFILE
    profile = json.loads(target.read_text(encoding="utf-8"))
    fusion = profile.get("fusion")
    if not isinstance(fusion, dict):
        raise ValueError("combat_profile 缺少 fusion 段")
    missing = [key for key in _REQUIRED_FUSION_KEYS if key not in fusion]
    if missing:
        raise ValueError(f"combat_profile.fusion 缺少字段: {missing}")
    return profile


@dataclass(frozen=True)
class MonsterTarget:
    """主画面像素坐标下的一只怪 + 人怪相对关系。"""

    cls: int
    name: str
    score: float
    bbox: tuple[float, float, float, float]
    cx: float
    cy: float
    dx: float
    dy: float
    side: str
    height: str
    distance: float
    obs_ts: float
    frame_id: int
    obs_age: float
    bridged: bool
    attackable: bool
    gate_reason: str
    player_source: str
    facing: str
    track_id: int = 0
    misses: int = 0
    is_fresh: bool = False
    extrapolated: bool = False
    state: str = "live"
    is_guard: bool = False
    guard_key: str = ""
    guard_priority: int = 0

    def to_dict(self) -> dict[str, Any]:
        """写入 ``WorldState.monsters`` 的字典形态（契约要求 list[dict]）。"""
        return {
            "track_id": self.track_id,
            "cls": self.cls,
            "name": self.name,
            "score": self.score,
            "bbox": self.bbox,
            "cx": self.cx,
            "cy": self.cy,
            "dx": self.dx,
            "dy": self.dy,
            "side": self.side,
            "height": self.height,
            "distance": self.distance,
            "obs_ts": self.obs_ts,
            "frame_id": self.frame_id,
            "obs_age": self.obs_age,
            "misses": self.misses,
            "is_fresh": self.is_fresh,
            "extrapolated": self.extrapolated,
            "state": self.state,
            "bridged": self.bridged,
            "attackable": self.attackable,
            "gate_reason": self.gate_reason,
            "player_source": self.player_source,
            "facing": self.facing,
            "is_guard": self.is_guard,
            "guard_key": self.guard_key,
            "guard_priority": self.guard_priority,
        }

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "MonsterTarget":
        """由 ``WorldState.monsters`` 的字典还原（第 4 层 Combat 消费用）。"""
        return cls(
            cls=int(item["cls"]),
            name=str(item.get("name", "")),
            score=float(item.get("score", 0.0)),
            bbox=tuple(float(value) for value in item["bbox"]),
            cx=float(item["cx"]),
            cy=float(item["cy"]),
            dx=float(item.get("dx", 0.0)),
            dy=float(item.get("dy", 0.0)),
            side=str(item.get("side", CENTER)),
            height=str(item.get("height", LEVEL)),
            distance=float(item.get("distance", 0.0)),
            obs_ts=float(item.get("obs_ts", 0.0)),
            frame_id=int(item.get("frame_id", 0)),
            obs_age=float(item.get("obs_age", 0.0)),
            bridged=bool(item.get("bridged", False)),
            attackable=bool(item.get("attackable", False)),
            gate_reason=str(item.get("gate_reason", "")),
            player_source=str(item.get("player_source", "none")),
            facing=str(item.get("facing", "unknown")),
            track_id=int(item.get("track_id", 0)),
            misses=int(item.get("misses", 0)),
            is_fresh=bool(item.get("is_fresh", False)),
            extrapolated=bool(item.get("extrapolated", False)),
            state=str(item.get("state", "live") or "live").strip().lower(),
            is_guard=bool(item.get("is_guard", False)),
            guard_key=str(item.get("guard_key", "") or ""),
            guard_priority=int(item.get("guard_priority", 0) or 0),
        )


@dataclass(frozen=True)
class _Anchor:
    """角色锚点：脚底坐标 + 朝向 + 来源。"""

    feet_x: float
    feet_y: float
    facing: str  # left / right / center / unknown
    source: str  # cv / yolo


class MonsterFusion:
    """把一帧的怪物框融合成带相对坐标的 ``WorldState.monsters``。

    ``profile`` 可注入（单测构造）；缺配置时构造抛 ``ValueError``，
    由上层决定是否降级为「不融合」。
    """

    def __init__(self, profile: dict | None = None, profile_path: Path | str | None = None) -> None:
        data = dict(profile) if profile is not None else load_combat_profile(profile_path)
        fusion = data["fusion"]
        missing = [key for key in _REQUIRED_FUSION_KEYS if key not in fusion]
        if missing:
            raise ValueError(f"combat_profile.fusion 缺少字段: {missing}")
        self._deadband = float(fusion["lateral_deadband_px"])
        self._above = float(fusion["above_min_px"])
        self._below = float(fusion["below_min_px"])
        self._max_age = float(fusion["max_obs_age_sec"])
        self._max_misses = int(fusion["max_misses"])
        self._require_usable = bool(fusion["require_usable_for_attack"])
        # 角色静止时的锚点保留窗（可选，缺省 0 关闭）：出招/受击特效短暂遮住角色，
        # 或 CV/YOLO 同时漏检主角色时，只要小地图世界坐标未移动且画面未位移，
        # 上一帧真实匹配的脚底锚点仍然成立，避免整帧 no_player_anchor 导致停手。
        self._retain_sec = max(0.0, float(fusion.get("anchor_retain_sec", 0.0)))
        self._retain_move_px = max(0.0, float(fusion.get("anchor_retain_move_px", 0.0)))
        # 遮挡期短期预测：无真实 CV/YOLO 命中时按小地图世界位移外推屏幕脚底锚点。
        self._predict_sec = max(
            0.0, float(fusion.get("anchor_predict_sec", 0.0))
        )
        self._predict_max_delta_px = max(
            0.0, float(fusion.get("anchor_predict_max_delta_px", 240.0))
        )
        self._retained_anchor: tuple[float, float, float, float, float, str, str] | None = None
        self._last_real_anchor_ts: float | None = None
        self._anchor_lost_sec = 0.0
        self._anchor_source = "none"
        # 自身角色/技能特效被怪物模型误检：检测框中心落在角色脚底上方自身身高核心区
        # （dx 极窄、dy≈角色中心高度）时禁止攻击，避免清完怪后对着自己原地空挥。
        # 三个键缺省为 0 = 关闭，保持旧配置兼容。
        self._self_half_width = max(
            0.0, float(fusion.get("self_overlap_half_width_px", 0.0) or 0.0)
        )
        self._self_dy_min = float(fusion.get("self_overlap_dy_min_px", 0.0) or 0.0)
        self._self_dy_max = float(fusion.get("self_overlap_dy_max_px", 0.0) or 0.0)
        self._self_overlap_enabled = bool(
            self._self_half_width > 0.0 and self._self_dy_max > self._self_dy_min
        )

    def reset_anchor_tracking(self) -> None:
        """暂停/急停/换图/接管恢复后清空锚点时间轴，避免恢复首帧累计暂停时长。"""
        self._retained_anchor = None
        self._last_real_anchor_ts = None
        self._anchor_lost_sec = 0.0
        self._anchor_source = "none"

    # ---- 每帧融合 -------------------------------------------------------

    def resolve(
        self,
        world: WorldState,
        packet: ObservationPacket,
        tracked: list[dict] | None = None,
    ) -> WorldState:
        """返回填好 ``monsters`` 的 ``WorldState``（不改动其余字段）。

        ``tracked`` 为 T4.4 ``MonsterTracker.update()`` 的输出（带 track_id/misses）；
        不传时退化为直接用当帧原始检测（无 MOT，fresh 仅看时效）。
        """
        anchor = self._anchor_for_world(world, packet)
        anchor_source = self._display_anchor_source(anchor)
        self._anchor_source = anchor_source
        targets = self._targets(packet, tracked, anchor)
        return replace(
            world,
            monsters=[item.to_dict() for item in targets],
            active_guards=self.active_guards(targets, world),
            anchor_source=anchor_source,
            anchor_lost_sec=round(self._anchor_lost_sec, 3),
            cv_miss_reason=str(getattr(packet, "cv_miss_reason", "") or ""),
        )

    @staticmethod
    def _display_anchor_source(anchor: "_Anchor | None") -> str:
        if anchor is None:
            return "none"
        source = str(anchor.source or "none")
        lowered = source.lower()
        if source.startswith("predicted"):
            return "world_predicted"
        if source.startswith("rooted"):
            return "rooted"
        if lowered == "yolo" or ("yolo" in lowered and "cv" not in lowered):
            return "yolo"
        return "cv"

    @staticmethod
    def active_guards(targets: list[MonsterTarget], world: WorldState) -> list[dict[str, Any]]:
        """稳定的守卫只读快照：含元数据、屏幕坐标/相对位移、世界坐标与置信度。"""
        snapshots: list[dict[str, Any]] = []
        for target in targets:
            if not target.is_guard:
                continue
            state = str(target.state or "live").strip().lower()
            if state in ("dying", "dead"):
                continue
            snapshots.append(
                {
                    "track_id": target.track_id,
                    "guard_key": target.guard_key,
                    "guard_priority": int(target.guard_priority),
                    "name": target.name,
                    "cls": target.cls,
                    "score": float(target.score),
                    "bbox": target.bbox,
                    "screen_x": float(target.cx),
                    "screen_y": float(target.cy),
                    "dx": float(target.dx),
                    "dy": float(target.dy),
                    "distance": float(target.distance),
                    "world_x": float(world.wx) + float(target.dx),
                    "world_y": float(world.wy) - float(target.dy),
                    "facing": target.facing,
                    "side": target.side,
                    "height": target.height,
                    "is_fresh": bool(target.is_fresh),
                    "attackable": bool(target.attackable),
                    "gate_reason": target.gate_reason,
                    "obs_age": float(target.obs_age),
                    "state": state,
                }
            )
        snapshots.sort(key=lambda item: (-int(item["guard_priority"]), float(item["distance"])))
        return snapshots

    def targets(
        self,
        packet: ObservationPacket,
        tracked: list[dict] | None = None,
    ) -> list[MonsterTarget]:
        """一帧的全部怪物目标（含不可攻击的，``attackable`` 标记原因）。"""
        return self._targets(packet, tracked, self.anchor(packet))

    def _anchor_for_world(
        self, world: WorldState, packet: ObservationPacket
    ) -> _Anchor | None:
        """真实 CV/YOLO → 静止保留 → 小地图位移短期预测 → none 的锚点解析链。"""
        ts = float(packet.ts)
        anchor = self.anchor(packet)
        try:
            wx_now = float(world.wx)
            wy_now = float(world.wy)
        except (TypeError, ValueError):
            wx_now = wy_now = float("nan")
        minimap_valid = (
            getattr(world, "plat_id", None) is not None
            and math.isfinite(wx_now)
            and math.isfinite(wy_now)
        )
        if anchor is not None:
            self._last_real_anchor_ts = ts
            self._anchor_lost_sec = 0.0
            self._retained_anchor = (
                wx_now,
                wy_now,
                float(anchor.feet_x),
                float(anchor.feet_y),
                ts,
                str(anchor.facing),
                str(anchor.source),
            )
            return anchor
        if self._last_real_anchor_ts is None:
            self._last_real_anchor_ts = ts
        self._anchor_lost_sec = max(0.0, ts - self._last_real_anchor_ts)
        if self._retained_anchor is None:
            return None
        wx, wy, feet_x, feet_y, at, facing, source = self._retained_anchor
        age = ts - at
        if age < 0.0:
            return None
        usable, _reason = self._frame_gate(packet)
        if not usable:
            return None
        if (
            self._retain_sec > 0.0
            and age <= self._retain_sec + 1e-9
            and abs(wx_now - wx) <= self._retain_move_px + 1e-9
            and abs(wy_now - wy) <= self._retain_move_px + 1e-9
        ):
            return _Anchor(
                feet_x=feet_x,
                feet_y=feet_y,
                facing=facing,
                source=f"rooted:{source}",
            )
        if (
            self._predict_sec > 0.0
            and age <= self._predict_sec + 1e-9
            and minimap_valid
        ):
            delta_x = wx_now - wx if math.isfinite(wx_now) else 0.0
            delta_y = wy_now - wy if math.isfinite(wy_now) else 0.0
            max_delta = self._predict_max_delta_px
            if max_delta <= 0.0 or (
                abs(delta_x) <= max_delta + 1e-9
                and abs(delta_y) <= max_delta + 1e-9
            ):
                return _Anchor(
                    feet_x=feet_x + delta_x,
                    feet_y=feet_y + delta_y,
                    facing=facing,
                    source="predicted:minimap",
                )
        return None

    def _targets(
        self,
        packet: ObservationPacket,
        tracked: list[dict] | None,
        anchor: _Anchor | None,
    ) -> list[MonsterTarget]:
        usable, usable_reason = self._frame_gate(packet)
        items = packet.monsters if tracked is None else tracked
        targets: list[MonsterTarget] = []
        for item in items or ():
            try:
                target = self._build(item, packet, anchor, usable, usable_reason)
            except (KeyError, TypeError, ValueError):
                # 单条脏数据不得让整帧融合失败。
                continue
            targets.append(target)
        # 稳定的次级排序：可攻击优先、分高优先、距离近优先（同输入同输出，便于回放）。
        targets.sort(key=lambda t: (not t.attackable, -t.score, t.distance))
        return targets

    # ---- 锚点 -----------------------------------------------------------

    @staticmethod
    def anchor(packet: ObservationPacket) -> _Anchor | None:
        """角色锚点：CV 优先（带攻击锁与双门限朝向），YOLO 兜底。

        朝向再补一层兜底（实机日志暴露）：CV 的左右特征分如果几乎相等
        （`facing_margin < WEAK_FACING_MARGIN`），说明标定的特征区域左右对称
        （例如圈了整个帽子），CV 永远分不出左右、会一直报同一个方向。
        这时改用 YOLO 的「主角色_左/右」类给朝向，脚底仍用 CV 的。
        """
        cv_player = packet.cv_player or {}
        feet = cv_player.get("feet")
        player = packet.yolo_player or {}
        yolo_facing = str(player.get("facing") or "")
        # CV 锚点可用性：
        # - world_camera 模式的「黄点+镜头估算」(world_camera_estimate) 由小地图世界位移
        #   与背景光流逐帧推进，是参考源码在遮挡/移动时保持连续跟随的正式输出；
        #   在 YOLO 主角色框漏检时允许它当锚点，否则会频繁 no_player_anchor → 全红框、
        #   Combat 交还 Patrol、攻击断档。
        # - retained / feature_pending / 不新鲜 / 冲突态(瞬移重定位)仍拒绝，防止用旧位置空挥。
        cv_source = str(cv_player.get("source") or "").lower()
        cv_conflicted = bool(cv_player.get("conflicted", False))
        is_world_estimate = cv_source == "world_camera_estimate" and not cv_conflicted
        cv_stale = cv_conflicted or (
            not is_world_estimate
            and (
                cv_player.get("fresh") is False
                or cv_player.get("matched") is False
                or any(
                    token in cv_source for token in ("estimate", "retained", "feature_pending")
                )
            )
        )
        if feet is not None and len(feet) == 2 and not cv_stale:
            facing = str(cv_player.get("facing") or "unknown")
            margin = float(cv_player.get("facing_margin", 0.0) or 0.0)
            if margin < WEAK_FACING_MARGIN and yolo_facing in ("left", "right"):
                return _Anchor(
                    feet_x=float(feet[0]),
                    feet_y=float(feet[1]),
                    facing=yolo_facing,
                    source="cv_feet+yolo_facing",
                )
            return _Anchor(
                feet_x=float(feet[0]),
                feet_y=float(feet[1]),
                facing=facing,
                source="cv",
            )
        feet = player.get("feet")
        if feet is not None and len(feet) == 2:
            return _Anchor(
                feet_x=float(feet[0]),
                feet_y=float(feet[1]),
                facing=str(player.get("facing") or "unknown"),
                source="yolo",
            )
        return None

    # ---- 门禁 -----------------------------------------------------------

    def _frame_gate(self, packet: ObservationPacket) -> tuple[bool, str]:
        """帧级攻击门禁：视觉段不可攻击时不放行任何目标。"""
        if not self._require_usable:
            return True, ""
        vision = packet.vision
        if vision is None:
            return False, "no_vision"
        if not vision.usable_for_attack:
            return False, vision.reset_reason or "frame_unusable"
        return True, ""

    def _build(
        self,
        item: dict,
        packet: ObservationPacket,
        anchor: _Anchor | None,
        usable: bool,
        usable_reason: str,
    ) -> MonsterTarget:
        cx = float(item["cx"])
        cy = float(item["cy"])
        obs_ts = float(item["obs_ts"])
        obs_age = max(0.0, float(packet.ts) - obs_ts)
        bridged = bool(item.get("bridged", False))
        misses = int(item.get("misses", 0))
        extrapolated = bool(item.get("extrapolated", False))
        state = str(item.get("state", "live")).strip().lower()
        # is_fresh 只认真实模型命中：外推帧不刷新 obs_ts，自然在时效门禁上过期；
        # dying/dead 尸体框永远不判新鲜，不能对外继续表现为活怪。
        is_fresh = (
            state not in ("dying", "dead")
            and (not extrapolated)
            and obs_age <= self._max_age
            and misses <= self._max_misses
        )
        is_guard = bool(item.get("is_guard", False))
        guard_key = str(item.get("guard_key", "") or "")
        guard_priority = int(item.get("guard_priority", 0) or 0)

        if anchor is None:
            # 没有角色锚点：用画面坐标占位，dx/dy 记为 0 并显式标记不可攻击。
            target = MonsterTarget(
                cls=int(item["cls"]),
                name=str(item.get("name", "")),
                score=float(item.get("score", 0.0)),
                bbox=tuple(float(v) for v in item["bbox"]),
                cx=cx,
                cy=cy,
                dx=0.0,
                dy=0.0,
                side=CENTER,
                height=LEVEL,
                distance=0.0,
                obs_ts=obs_ts,
                frame_id=int(item.get("frame_id", 0)),
                obs_age=obs_age,
                bridged=bridged,
                attackable=False,
                gate_reason="no_player_anchor",
                player_source="none",
                facing="unknown",
                track_id=int(item.get("track_id", 0)),
                misses=misses,
                is_fresh=False,
                extrapolated=extrapolated,
                state=state,
                is_guard=is_guard,
                guard_key=guard_key,
                guard_priority=guard_priority,
            )
            return target

        dx = cx - anchor.feet_x
        dy = anchor.feet_y - cy
        reason = usable_reason
        if usable and extrapolated:
            # 光流外推框只用于渲染连续性，严禁触发攻击（五-2）。
            reason = "extrapolated"
        if usable and not reason and state in ("dying", "dead"):
            # 五-2：死亡怪物只渲染/消散，不吸引单体或 AoE 技能。
            reason = "dying"
        if (
            usable
            and not reason
            and not is_guard
            and self._self_overlap_enabled
            and abs(dx) <= self._self_half_width
            and self._self_dy_min <= dy <= self._self_dy_max
        ):
            # 角色自身/施法特效误检为怪：中心几乎与角色脚底重合且高度等于角色自身中心。
            reason = "player_self_overlap"
        if usable and not reason and obs_age > self._max_age:
            reason = "stale_observation"
        if usable and not reason and misses > self._max_misses:
            reason = "misses_exceeded"
        attackable = usable and not reason and is_fresh
        return MonsterTarget(
            cls=int(item["cls"]),
            name=str(item.get("name", "")),
            score=float(item.get("score", 0.0)),
            bbox=tuple(float(v) for v in item["bbox"]),
            cx=cx,
            cy=cy,
            dx=dx,
            dy=dy,
            side=self._side(dx, anchor.facing),
            height=self._height(dy),
            distance=(dx * dx + dy * dy) ** 0.5,
            obs_ts=obs_ts,
            frame_id=int(item.get("frame_id", 0)),
            obs_age=obs_age,
            bridged=bridged,
            attackable=attackable,
            gate_reason=reason,
            player_source=anchor.source,
            facing=anchor.facing,
            track_id=int(item.get("track_id", 0)),
            misses=misses,
            is_fresh=is_fresh,
            extrapolated=extrapolated,
            state=state,
            is_guard=is_guard,
            guard_key=guard_key,
            guard_priority=guard_priority,
        )

    def _side(self, dx: float, facing: str) -> str:
        """身前/身后：朝向已知按朝向判，未知退化为左右，侧向死区内记 center。"""
        if abs(dx) <= self._deadband:
            return CENTER
        if facing == "right":
            return FRONT if dx > 0 else BACK
        if facing == "left":
            return FRONT if dx < 0 else BACK
        return RIGHT if dx > 0 else LEFT

    def _height(self, dy: float) -> str:
        if dy > self._above:
            return ABOVE
        if dy < -self._below:
            return BELOW
        return LEVEL

    # ---- 诊断 -----------------------------------------------------------

    @staticmethod
    def summary(targets: list[MonsterTarget]) -> dict[str, int]:
        """「身前几只、身后几只、头顶几只」——供 HUD 与验收直读。"""
        counts = {
            FRONT: 0,
            BACK: 0,
            RIGHT: 0,
            LEFT: 0,
            CENTER: 0,
            ABOVE: 0,
            LEVEL: 0,
            BELOW: 0,
        }
        for target in targets:
            if target.side in counts:
                counts[target.side] += 1
            if target.height in counts:
                counts[target.height] += 1
        counts["total"] = len(targets)
        counts["attackable"] = sum(1 for target in targets if target.attackable)
        counts["fresh"] = sum(1 for target in targets if target.is_fresh)
        return counts
