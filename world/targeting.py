"""第 2 层索敌判定（T4.3 产出，供 T4.5 Combat 消费）：纯函数、无状态、无 IO。

这里只回答两个问题：
1. 某只怪是否落在技能判定框内（``in_box``）；
2. 当前该锁哪一只（``select_target``）。

**不做**按键、不做抢占、不做锁定保持计时——那些是第 4 层 Combat（T4.5）的职责。
把判定与执行拆开，T4.5 只需「拿到目标 → 提交 COMBAT KeyRequest」，本模块可离线单测。

坐标口径与 ``world.monster_fusion`` 一致：``dx`` 正 = 画面右侧，
``dy`` 正 = 角色上方；朝向已知时 ``side`` 为 front/back。
"""

from __future__ import annotations

import json
import math

from dataclasses import dataclass
from pathlib import Path

from world.monster_fusion import BACK, FRONT, MonsterTarget

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

_REQUIRED_TARGETING_KEYS = (
    "reach_x_px",
    "behind_x_px",
    "reach_y_up_px",
    "reach_y_down_px",
    "min_score",
    "score_weight",
    "front_weight",
    "distance_weight",
)


@dataclass(frozen=True)
class SkillBox:
    """技能判定框：前方/后方水平射程 + 上/下垂直容差（主画面像素）。"""

    reach_x: float
    behind_x: float
    reach_y_up: float
    reach_y_down: float

    @classmethod
    def from_profile(cls, profile: dict) -> "SkillBox":
        section = profile.get("targeting")
        if not isinstance(section, dict):
            raise ValueError("combat_profile 缺少 targeting 段")
        missing = [key for key in _REQUIRED_TARGETING_KEYS if key not in section]
        if missing:
            raise ValueError(f"combat_profile.targeting 缺少字段: {missing}")
        return cls(
            reach_x=float(section["reach_x_px"]),
            behind_x=float(section["behind_x_px"]),
            reach_y_up=float(section["reach_y_up_px"]),
            reach_y_down=float(section["reach_y_down_px"]),
        )


@dataclass(frozen=True)
class TargetingWeights:
    """索敌打分权重（全部来自配置）。"""

    min_score: float
    score_weight: float
    front_weight: float
    distance_weight: float

    @classmethod
    def from_profile(cls, profile: dict) -> "TargetingWeights":
        section = profile.get("targeting")
        if not isinstance(section, dict):
            raise ValueError("combat_profile 缺少 targeting 段")
        missing = [key for key in _REQUIRED_TARGETING_KEYS if key not in section]
        if missing:
            raise ValueError(f"combat_profile.targeting 缺少字段: {missing}")
        return cls(
            min_score=float(section["min_score"]),
            score_weight=float(section["score_weight"]),
            front_weight=float(section["front_weight"]),
            distance_weight=float(section["distance_weight"]),
        )


def forward_distance(target: MonsterTarget) -> float:
    """相对角色朝向的前方距离（正 = 身前，负 = 身后）。

    朝向未知（``center``/``unknown``）时无法判定前后，退化为目标到角色的水平距离
    ``abs(target.dx)``（不再区分身前/身后）。这样即使 CV 掉线、YOLO 只给「中」，
    也仍能用水平距离参与判定。
    """
    if target.facing == "right":
        return target.dx
    if target.facing == "left":
        return -target.dx
    return abs(target.dx)


def in_box(target: MonsterTarget, box: SkillBox) -> bool:
    """目标是否落在技能判定框内（前后射程 + 上下容差）。"""
    forward = forward_distance(target)
    if target.facing in ("right", "left"):
        if forward > box.reach_x or forward < -box.behind_x:
            return False
        # 侧向死区内（|dx| 很小）时，前/后都视为命中。
    else:
        if abs(target.dx) > box.reach_x:
            return False
    if target.dy > box.reach_y_up:
        return False
    if target.dy < -box.reach_y_down:
        return False
    return True


def utility(target: MonsterTarget, box: SkillBox, weights: TargetingWeights) -> float:
    """索敌打分：置信度为主，身前与近距离加分（权重全配置化）。"""
    front_bonus = weights.front_weight if target.side in (FRONT,) else 0.0
    span = max(1.0, float(box.reach_x))
    distance_penalty = weights.distance_weight * min(1.0, target.distance / span)
    return weights.score_weight * target.score + front_bonus - distance_penalty


def select_target(
    targets: list[MonsterTarget],
    box: SkillBox,
    weights: TargetingWeights,
) -> MonsterTarget | None:
    """在当前可攻击目标里选出最该打的一只；没有合格目标时返回 None。

    门禁叠加：只接受 ``attackable=True``（T4.3 已保证非桥接/未过期/有角色锚点）
    且置信度 ≥ ``min_score`` 且落在技能框内的目标。
    """
    best: MonsterTarget | None = None
    best_score = float("-inf")
    for target in targets:
        if not target.attackable:
            continue
        if target.score < weights.min_score:
            continue
        if not in_box(target, box):
            continue
        score = utility(target, box, weights)
        # 同分时按 (距近, 分高, cls) 稳定决出，避免帧间抖动。
        if score > best_score or (
            score == best_score
            and best is not None
            and (target.distance, -target.score, target.cls)
            < (best.distance, -best.score, best.cls)
        ):
            best = target
            best_score = score
    return best


def choose_facing(target: MonsterTarget) -> int:
    """朝目标转向的方向：1 = 右，-1 = 左，0 = 不动（已在死区内）。"""
    if target.dx > 0:
        return 1
    if target.dx < 0:
        return -1
    return 0


def load_targeting(profile_path: Path | str | None = None) -> tuple[SkillBox, TargetingWeights]:
    """一次性读出技能框与权重（便于引擎/Combat 构造时注入）。"""
    target = Path(profile_path) if profile_path is not None else DEFAULT_COMBAT_PROFILE
    profile = json.loads(target.read_text(encoding="utf-8"))
    return SkillBox.from_profile(profile), TargetingWeights.from_profile(profile)


# ---------------------------------------------------------------------------
# 同平台一维聚怪定位（Clustering / Cluster Lure）：纯函数、无状态、无 IO
# ---------------------------------------------------------------------------

_CLUSTER_DEFAULTS: dict[str, object] = {
    "enabled": True,
    "min_cluster_size": 3,
    "window_half_width_px": 180.0,
    # dy 正=目标中心在角色脚底上方；该垂直带应落在启用技能
    # [-reach_y_down_px, +reach_y_up_px] 内，否则聚拢后可能打不到。
    # Combat.cluster_alignment_warning() 会给出只读校验提示。
    "dy_min_px": -40.0,
    "dy_max_px": 80.0,
    "edge_margin_px": 36.0,
    "switch_hysteresis_px": 35.0,
    "min_gain_targets": 1,
    "settle_hold_sec": 0.25,
    "lure_budget_sec": 2.2,
    "lure_cooldown_sec": 1.8,
    "lure_switch_guard_sec": 0.2,
    "max_walk_cooldown_sec": 0.5,
    "prefer_over_single": False,
    "use_teleport": True,
    "target_names": (),
}


@dataclass(frozen=True)
class ClusterParams:
    """聚怪定位配置（全部来自 ``combat_profile.combat.clustering``）。"""

    enabled: bool = True
    min_cluster_size: int = 3
    window_half_width_px: float = 180.0
    dy_min_px: float = -40.0
    dy_max_px: float = 80.0
    edge_margin_px: float = 36.0
    switch_hysteresis_px: float = 35.0
    min_gain_targets: int = 1
    settle_hold_sec: float = 0.25
    lure_budget_sec: float = 2.2
    lure_cooldown_sec: float = 1.8
    use_teleport: bool = True
    target_names: tuple[str, ...] = ()
    # 刚进入 cluster_lure 且目标/距离未实质变化时，禁止在保护窗内切去 aoe_reposition。
    lure_switch_guard_sec: float = 0.2
    # abs(delta) > cluster_lure_max_walk_px 放弃聚怪时的短冷却（不拉满 lure_cooldown_sec）。
    max_walk_cooldown_sec: float = 0.5
    # 可控开关：单体技能可出招但 AoE 未达门槛/附近有有效簇时优先走位聚怪。
    prefer_over_single: bool = False

    @classmethod
    def disabled(cls) -> "ClusterParams":
        return cls(enabled=False)

    @classmethod
    def from_section(cls, section: dict | None) -> "ClusterParams":
        """解析 clustering 段；缺失/非对象 → disabled（老配置平滑回退）。"""
        if not isinstance(section, dict):
            return cls.disabled()
        data = dict(_CLUSTER_DEFAULTS)
        data.update(section)
        try:
            names = data.get("target_names") or ()
            if isinstance(names, str):
                names = (names,)
            elif not isinstance(names, (list, tuple, set)):
                names = ()
            params = cls(
                enabled=bool(data["enabled"]),
                min_cluster_size=max(1, int(data["min_cluster_size"])),
                window_half_width_px=float(data["window_half_width_px"]),
                dy_min_px=float(data["dy_min_px"]),
                dy_max_px=float(data["dy_max_px"]),
                edge_margin_px=max(0.0, float(data["edge_margin_px"])),
                switch_hysteresis_px=max(0.0, float(data["switch_hysteresis_px"])),
                min_gain_targets=max(0, int(data["min_gain_targets"])),
                settle_hold_sec=max(0.0, float(data["settle_hold_sec"])),
                lure_budget_sec=max(0.0, float(data["lure_budget_sec"])),
                lure_cooldown_sec=max(0.0, float(data["lure_cooldown_sec"])),
                lure_switch_guard_sec=max(
                    0.0, float(data.get("lure_switch_guard_sec", 0.2))
                ),
                max_walk_cooldown_sec=max(
                    0.0, float(data.get("max_walk_cooldown_sec", 0.5))
                ),
                prefer_over_single=bool(data.get("prefer_over_single", False)),
                use_teleport=bool(data["use_teleport"]),
                target_names=tuple(
                    str(name) for name in names if str(name).strip()
                ),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"combat_profile.combat.clustering 字段非法: {exc}") from None
        if params.window_half_width_px <= 0.0:
            raise ValueError("clustering.window_half_width_px 必须为正")
        if params.dy_min_px > params.dy_max_px:
            raise ValueError("clustering.dy_min_px 不得大于 dy_max_px")
        return params

    @classmethod
    def from_profile(cls, profile: dict) -> "ClusterParams":
        if not isinstance(profile, dict):
            return cls.disabled()
        section = profile.get("clustering")
        combat = profile.get("combat")
        if section is None and isinstance(combat, dict):
            # 兼容传入 combat 段（含 clustering）的调用方。
            section = combat.get("clustering")
        return cls.from_section(section)


@dataclass(frozen=True)
class ClusterPlan:
    """聚怪定位结果：目标站位（主画面/世界）、窗口内有效怪数与综合分。"""

    stand_x: float
    world_x: float
    count: int
    member_ids: tuple[int, ...]
    center_x: float
    score: float


def load_clustering_params(profile_path: Path | str | None = None) -> ClusterParams:
    """读取 combat_profile.combat.clustering；缺失/损坏段平滑回退 disabled。"""
    target = Path(profile_path) if profile_path is not None else DEFAULT_COMBAT_PROFILE
    try:
        profile = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ClusterParams.disabled()
    if not isinstance(profile, dict):
        return ClusterParams.disabled()
    section = profile.get("clustering")
    combat = profile.get("combat")
    if section is None and isinstance(combat, dict):
        section = combat.get("clustering")
    return ClusterParams.from_section(section)


def _cluster_eligible(
    targets: list[MonsterTarget],
    params: ClusterParams,
    *,
    player_wx: float,
    plat_bounds: tuple[float, float] | None,
) -> list[MonsterTarget]:
    """严格过滤聚怪候选怪：可攻击/新鲜/非外推/垂直带内/名称白名单/同平台。"""
    names = set(params.target_names) if params.target_names else None
    use_platform_filter = (
        plat_bounds is not None
        and math.isfinite(player_wx)
        and math.isfinite(plat_bounds[0])
        and math.isfinite(plat_bounds[1])
        and plat_bounds[0] <= player_wx <= plat_bounds[1]
    )
    result: list[MonsterTarget] = []
    for target in targets:
        if target.attackable is not True:
            continue
        if target.is_fresh is not True:
            continue
        if target.extrapolated is not False:
            continue
        if not (params.dy_min_px <= target.dy <= params.dy_max_px):
            continue
        if names is not None and target.name not in names:
            continue
        if use_platform_filter:
            lo, hi = plat_bounds  # type: ignore[misc]
            mob_wx = player_wx + float(target.dx)
            if not (lo <= mob_wx <= hi):
                continue
        result.append(target)
    return result


def _cluster_windows(
    ordered: list[MonsterTarget], half_width: float
) -> list[list[MonsterTarget]]:
    """双指针滑窗：返回所有宽度 ≤ 2*half_width 的最大密度簇（左右锚定各扫一遍）。"""
    max_span = 2.0 * float(half_width)
    count = len(ordered)
    windows: list[list[MonsterTarget]] = []
    right = 0
    for left in range(count):
        if right < left:
            right = left
        while (
            right + 1 < count
            and float(ordered[right + 1].cx) - float(ordered[left].cx) <= max_span + 1e-9
        ):
            right += 1
        windows.append(ordered[left : right + 1])
    left = 0
    for right in range(count):
        while float(ordered[right].cx) - float(ordered[left].cx) > max_span + 1e-9:
            left += 1
        windows.append(ordered[left : right + 1])
    return windows


def _cluster_stand(
    center_cx: float,
    player_cx: float,
    player_wx: float,
    params: ClusterParams,
    bounds: tuple[float, float] | None,
) -> tuple[float, float]:
    """把簇中心换算到世界坐标并按平台安全边距钳位；返回 (stand_x, world_x)。"""
    raw_world = player_wx + (center_cx - player_cx)
    if bounds is None:
        return center_cx, raw_world
    lo, hi = bounds
    margin = float(params.edge_margin_px)
    if hi - lo < 2.0 * margin:
        # 平台比两侧安全边距还窄：退回平台中点，避免算出越界/反向区间。
        safe_lo = safe_hi = (lo + hi) / 2.0
    else:
        safe_lo = lo + margin
        safe_hi = hi - margin
    world_x = min(max(raw_world, safe_lo), safe_hi)
    stand_x = player_cx + (world_x - player_wx)
    return stand_x, world_x


def find_best_cluster(
    targets: list[MonsterTarget],
    player_cx: float,
    player_wx: float,
    params: ClusterParams,
    *,
    plat_bounds: tuple[float, float] | None = None,
    prev_world_x: float | None = None,
) -> ClusterPlan | None:
    """同平台一维聚怪定位：过滤候选 → 滑窗找簇 → 钳位站位 → 重统计 → 滞后选优。"""
    if not params.enabled:
        return None
    if not math.isfinite(player_cx) or not math.isfinite(player_wx):
        return None
    bounds: tuple[float, float] | None = None
    if plat_bounds is not None:
        try:
            lo, hi = float(plat_bounds[0]), float(plat_bounds[1])
        except (TypeError, ValueError, IndexError):
            lo = hi = float("nan")
        if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
            bounds = (lo, hi)

    eligible = _cluster_eligible(
        list(targets or ()), params, player_wx=float(player_wx), plat_bounds=bounds
    )
    if len(eligible) < params.min_cluster_size:
        return None
    ordered = sorted(eligible, key=lambda item: float(item.cx))
    plans: list[ClusterPlan] = []
    seen_members: set[tuple[tuple[int, ...], float]] = set()
    for window in _cluster_windows(ordered, params.window_half_width_px):
        if len(window) < params.min_cluster_size:
            continue
        raw_center = sum(float(item.cx) for item in window) / len(window)
        stand_x, world_x = _cluster_stand(
            raw_center, float(player_cx), float(player_wx), params, bounds
        )
        # 钳位后重新统计站位 ±window_half_width 内实际命中的有效怪。
        members = [
            item
            for item in eligible
            if abs(float(item.cx) - stand_x) <= params.window_half_width_px + 1e-9
        ]
        count = len(members)
        if count < params.min_cluster_size:
            continue
        member_key = tuple(sorted(int(item.track_id) for item in members))
        if (member_key, round(stand_x, 3)) in seen_members:
            continue
        seen_members.add((member_key, round(stand_x, 3)))
        center_x = sum(float(item.cx) for item in members) / count
        score = float(count) * 10.0
        score -= min(1.0, abs(stand_x - float(player_cx)) / 2000.0) * 0.4
        if bounds is not None:
            lo, hi = bounds
            half = max(1.0, (hi - lo) / 2.0)
            center = (lo + hi) / 2.0
            score += (1.0 - min(1.0, abs(world_x - center) / half)) * 0.2
        plans.append(
            ClusterPlan(
                stand_x=float(stand_x),
                world_x=float(world_x),
                count=int(count),
                member_ids=member_key,
                center_x=float(center_x),
                score=float(score),
            )
        )
    if not plans:
        return None
    best = max(plans, key=lambda item: (item.count, item.score))
    if prev_world_x is not None and math.isfinite(prev_world_x):
        near = [
            item
            for item in plans
            if abs(item.world_x - float(prev_world_x)) <= params.switch_hysteresis_px
        ]
        if near:
            closest = min(
                near,
                key=lambda item: (abs(item.world_x - float(prev_world_x)), -item.score),
            )
            if best is closest:
                return best
            if best.count - closest.count < params.min_gain_targets:
                return closest
            return best
    return best
