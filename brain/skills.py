"""第 4 层技能模型（T4.5）：多技能独立射程 + 模式 + 冷却 + 前摇锁。

设计要点（蓝图 T4.5 / 对照表 五-4）：

- 每个技能**独立**建模：``reach_x / behind_x / reach_y_up / reach_y_down`` 与 ``cast_lock_ms``；
- 三种模式：``coexist``（单体/AoE 共存，按 priority 选）、``single_only``（只打单体）、
  ``aoe_only``（框内目标数 ≥ ``aoe_min_targets`` 才用）；
- **一维扫描线**求最优 AoE 站位：在角色水平方向 ± ``aoe_scan_radius_px`` 内按步长扫描，
  选「框内可攻击目标数最多」的站位，平局取离当前站位最近的；
- 纯函数 + 一个小状态类（冷却表由调用方持有），无 IO、无按键。

本模块**不产生任何 KeyRequest**：选完技能后由第 4 层 Combat 组装并提交。
"""

from __future__ import annotations

import json
import math

from dataclasses import dataclass
from pathlib import Path

from world.monster_fusion import MonsterTarget
from world.targeting import SkillBox

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

MODE_COEXIST = "coexist"
MODE_SINGLE = "single_only"
MODE_AOE = "aoe_only"
_MODES = frozenset({MODE_COEXIST, MODE_SINGLE, MODE_AOE})

_REQUIRED_SKILL_KEYS = (
    "name",
    "key",
    "mode",
    "reach_x_px",
    "behind_x_px",
    "reach_y_up_px",
    "reach_y_down_px",
    "cast_lock_ms",
    "cooldown_ms",
    "priority",
    "aoe_min_targets",
)


@dataclass(frozen=True)
class SkillSpec:
    """一个技能：独立射程 + 模式 + 前摇/冷却。"""

    name: str
    key: str
    mode: str
    box: SkillBox
    cast_lock_sec: float
    cooldown_sec: float
    priority: int
    aoe_min_targets: int
    target_names: tuple[str, ...] = ()

    def allows_name(self, name: str) -> bool:
        """按目标类名判断是否在可选白名单内；空列表表示适配所有目标。"""
        if not self.target_names:
            return True
        return str(name or "") in self.target_names

    def allows(self, target) -> bool:
        """可选目标名白名单：群体治愈只对亡灵怪生效，避免把蛇类计入 AoE 门槛。"""
        return self.allows_name(str(getattr(target, "name", "") or ""))

    @classmethod
    def from_dict(cls, data: dict) -> "SkillSpec":
        missing = [key for key in _REQUIRED_SKILL_KEYS if key not in data]
        if missing:
            raise ValueError(f"技能 {data.get('name', '?')} 缺少字段: {missing}")
        mode = str(data["mode"])
        if mode not in _MODES:
            raise ValueError(f"技能 {data['name']} 的 mode 非法: {mode}（可选 {sorted(_MODES)}）")
        cast_lock = float(data["cast_lock_ms"])
        cooldown = float(data["cooldown_ms"])
        if cast_lock < 0 or cooldown < 0:
            raise ValueError(f"技能 {data['name']} 的 cast_lock_ms / cooldown_ms 不得为负")
        return cls(
            name=str(data["name"]),
            key=str(data["key"]),
            mode=mode,
            box=SkillBox(
                reach_x=float(data["reach_x_px"]),
                behind_x=float(data["behind_x_px"]),
                reach_y_up=float(data["reach_y_up_px"]),
                reach_y_down=float(data["reach_y_down_px"]),
            ),
            cast_lock_sec=cast_lock / 1000.0,
            cooldown_sec=cooldown / 1000.0,
            priority=int(data["priority"]),
            aoe_min_targets=max(1, int(data["aoe_min_targets"])),
            target_names=tuple(
                str(name) for name in (data.get("target_names") or ()) if str(name).strip()
            ),
        )


@dataclass(frozen=True)
class SkillChoice:
    """一次选技结果：用哪个技能、框内有哪些可攻击目标。"""

    skill: SkillSpec
    targets: tuple[MonsterTarget, ...]

    @property
    def solo(self) -> MonsterTarget | None:
        """框内最该打的那只（分高优先、距离近优先）。"""
        if not self.targets:
            return None
        return max(self.targets, key=lambda t: (t.score, -t.distance))

    @property
    def aoe_ready(self) -> bool:
        """框内可攻击目标数是否达到该技能的群攻门槛 ``aoe_min_targets``。"""
        return len(self.targets) >= max(1, int(self.skill.aoe_min_targets))

    @property
    def acts_as_aoe(self) -> bool:
        """本次出招是否按群攻逻辑处理（决定站位/朝向/走位/聚怪分支）。

        - ``aoe_only``：恒为 True；
        - ``coexist``：框内目标数达到 ``aoe_min_targets`` 时按群攻，否则按单体回退
          （单怪时仍能出手，不会因群攻门槛卡死）；
        - ``single_only``：恒为 False。
        """
        if self.skill.mode == MODE_AOE:
            return True
        if self.skill.mode == MODE_COEXIST:
            return self.aoe_ready
        return False

    @property
    def mode_rank(self) -> int:
        """同优先级内的选技排序权重：达标群攻 > 单体 > 未达标共存回退。"""
        if self.acts_as_aoe:
            return 2
        if self.skill.mode == MODE_SINGLE:
            return 1
        return 0


class SkillBook:
    """技能表 + 选技 + AoE 站位求解。冷却表由调用方持有（本类无状态）。"""

    def __init__(self, skills: list[SkillSpec]) -> None:
        if not skills:
            raise ValueError("技能表不能为空")
        names = [skill.name for skill in skills]
        if len(set(names)) != len(names):
            raise ValueError(f"技能名重复: {names}")
        # 高优先级在前，同优先级保持配置顺序（稳定）。
        self._skills = sorted(skills, key=lambda s: -s.priority)

    @classmethod
    def from_profile(cls, profile: dict) -> "SkillBook":
        section = profile.get("combat")
        if not isinstance(section, dict):
            raise ValueError("combat_profile 缺少 combat 段")
        raw = section.get("skills")
        if not isinstance(raw, list) or not raw:
            raise ValueError("combat_profile.combat.skills 必须是非空数组")
        # UI 可把未勾选启用的候选技能也留在配置里（enabled=false）；旧配置无该字段默认启用。
        active = [
            item
            for item in raw
            if not isinstance(item, dict) or item.get("enabled", True) is not False
        ]
        if not active:
            raise ValueError("combat_profile.combat.skills 没有启用的技能")
        return cls([SkillSpec.from_dict(item) for item in active])

    # ---- 只读 -----------------------------------------------------------

    @property
    def skills(self) -> tuple[SkillSpec, ...]:
        return tuple(self._skills)

    def get(self, name: str) -> SkillSpec | None:
        for skill in self._skills:
            if skill.name == name:
                return skill
        return None

    # ---- 选技 -----------------------------------------------------------

    def candidates(
        self,
        targets: list[MonsterTarget],
        now: float,
        cooldowns: dict[str, float],
    ) -> list[SkillChoice]:
        """列出当前可用（冷却好、框内目标数达标）的技能。

        排序：优先级降序 → 同优先级内「已达群攻门槛的群攻/共存技能 > 单体技能 >
        未达群攻门槛的共存技能回退」→ 配置顺序。这样命中数 ≥ ``aoe_min_targets`` 时
        同优先级默认优先群攻，单怪或群攻未达标时自动回退到可用单攻/共存技能。
        """
        result: list[SkillChoice] = []
        for skill in self._skills:
            if now < cooldowns.get(skill.name, 0.0):
                continue
            inside = tuple(
                target
                for target in targets
                if target.attackable
                and skill.allows(target)
                and in_skill_box(target, skill.box)
            )
            if len(inside) < _required_targets(skill):
                continue
            if skill.mode == MODE_AOE and len(inside) < skill.aoe_min_targets:
                continue
            if skill.mode == MODE_SINGLE and len(inside) < 1:
                continue
            result.append(SkillChoice(skill=skill, targets=inside))
        result.sort(key=lambda item: (-int(item.skill.priority), -item.mode_rank))
        return result

    def select(
        self,
        targets: list[MonsterTarget],
        now: float,
        cooldowns: dict[str, float],
    ) -> SkillChoice | None:
        """选优先级最高且达标的技能；没有可用技能返回 None。"""
        candidates = self.candidates(targets, now, cooldowns)
        return candidates[0] if candidates else None


def _required_targets(skill: SkillSpec) -> int:
    if skill.mode == MODE_AOE:
        return max(1, skill.aoe_min_targets)
    return 1


def in_skill_box(target: MonsterTarget, box: SkillBox) -> bool:
    """技能框判定（与 ``targeting.in_box`` 同口径，但按目标自身朝向）。"""
    forward = target.dx if target.facing == "right" else (-target.dx if target.facing == "left" else abs(target.dx))
    if target.facing in ("right", "left"):
        if forward > box.reach_x or forward < -box.behind_x:
            return False
    elif abs(target.dx) > box.reach_x:
        return False
    if target.dy > box.reach_y_up or target.dy < -box.reach_y_down:
        return False
    return True


@dataclass(frozen=True)
class AoeStand:
    """AoE 最优站位：站到 ``x`` 并朝 ``facing`` 可让 ``count`` 只可攻击目标入框。"""

    x: float
    count: int
    facing: str = ""  # "left" / "right"；空串表示朝向未知（无需转身）


def _facing_count(
    attackable: list[MonsterTarget], box: SkillBox, x: float, facing: str
) -> int:
    """按指定朝向统计站位 ``x`` 的框内可攻击目标数。"""
    count = 0
    for target in attackable:
        dx = target.cx - x
        forward = dx if facing == "right" else -dx
        if forward > box.reach_x or forward < -box.behind_x:
            continue
        if target.dy > box.reach_y_up or target.dy < -box.reach_y_down:
            continue
        count += 1
    return count


def _aoe_best_facing(
    targets: list[MonsterTarget], box: SkillBox, x: float
) -> tuple[int, str]:
    """站位 ``x`` 的 (框内目标数, 最优朝向)：同时评估朝左/朝右取较优者。

    走过怪群时原地转身（或边走边转身）同样能覆盖更多目标，不能只用当前朝向
    打分；平局优先保持当前朝向，避免无意义转身。朝向未知（center/unknown）时
    退化为对称水平距离（与 ``in_skill_box`` 同口径），返回空朝向表示无需转身。
    """
    attackable = [target for target in targets if target.attackable]
    if not attackable:
        return 0, ""
    if not any(target.facing in ("right", "left") for target in attackable):
        count = sum(
            1
            for target in attackable
            if abs(target.cx - x) <= box.reach_x
            and -box.reach_y_down <= target.dy <= box.reach_y_up
        )
        return count, ""
    right = _facing_count(attackable, box, x, "right")
    left = _facing_count(attackable, box, x, "left")
    if left > right:
        return left, "left"
    if right > left:
        return right, "right"
    current = attackable[0].facing
    return right, current if current in ("left", "right") else "right"


def best_aoe_stand(
    targets: list[MonsterTarget],
    box: SkillBox,
    player_x: float,
    *,
    step_px: float,
    radius_px: float,
    x_min: float | None = None,
    x_max: float | None = None,
) -> AoeStand:
    """一维扫描线：在角色水平 ±radius 内按 step 扫描，找框内目标数最多的站位。

    只用目标的水平/垂直偏移做判定（站位改变只影响水平方向），
    平局取离当前站位最近的 x，避免左右来回抽搐。

    - ``x_min`` / ``x_max``：当前平台可站立的水平边界（可选）。传入时扫描候选
      钳制在平台内，避免把最优站位算到台外/贴边导致白走一段；
    - 朝向：对每个候选站位同时评估朝左/朝右并取较优者（平局保持当前朝向），
      返回值带 ``facing`` 供调用方在到达后先转身再出招。
    """
    candidates = [player_x]
    radius = max(0.0, float(radius_px))
    step = max(1.0, float(step_px))
    steps = int(radius // step)
    for index in range(-steps, steps + 1):
        x = player_x + index * step
        if x_min is not None and x < x_min:
            continue
        if x_max is not None and x > x_max:
            continue
        candidates.append(x)
    best_x = player_x
    best_count = -1
    best_delta = float("inf")
    best_facing = ""
    for x in candidates:
        count, facing = _aoe_best_facing(targets, box, x)
        delta = abs(x - player_x)
        if count > best_count or (count == best_count and delta < best_delta):
            best_x, best_count, best_delta, best_facing = x, count, delta, facing
    count = max(0, best_count)
    return AoeStand(x=best_x, count=count, facing=best_facing if count > 0 else "")


def load_skill_book(path: Path | str | None = None) -> SkillBook:
    target = Path(path) if path is not None else DEFAULT_COMBAT_PROFILE
    return SkillBook.from_profile(json.loads(target.read_text(encoding="utf-8")))
