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
