"""第 4 层 Combat 决策（T4.5）：站稳 → 索敌 → 选技 → 出招 / 走位。

职责边界（严格遵守单向数据流与第 6 层唯一出口）：

- **只消费** ``WorldState``（融合后的 ``monsters`` 带 ``attackable``/``dx``/``dy``）；
- **只产出** ``KeyRequest(priority=COMBAT)``，由 :class:`brain.brain.Brain` 交给
  ``CommandArbiter``；本模块不 import ``input/``、不碰 ``InputService``；
- 纯 Python 无 IO，时间由调用方传入，可离线单测与回放。

攻击链路的硬约束：

1. **站姿门禁**：必须 ``plat_id`` 有值、``rope_id`` 为空、``|vy| <= stand_max_vy_px``
   —— 绝不在空中/挂绳/起跳瞬间插队放技能；
2. **只打可攻击目标**：``target.attackable`` 由 T4.3/T4.4 保证（非桥接大位移、
   未过期、misses 未超限、非光流外推）；
3. **CAST_LOCK**：出招后的 ``cast_lock_ms`` 内不提交任何移动键，并锁朝向
   （可选回调，对接 ``CvPlayerAdapter.lock_facing``）；
4. **hold-attack 宽限**：有效目标短暂消失时保持控制权不清算，
   防单帧漏检导致停手/来回切换；
5. **锁定保持**：选中目标后 ``lock_hold_sec`` 内不换目标，防高频切目标。

技能键位/冷却/前摇/站位扫描参数全部来自 ``combat_profile.json``。
"""

from __future__ import annotations

import json
import math

from dataclasses import dataclass
from pathlib import Path

from contracts import COMBAT, KeyRequest, WorldState
from world.monster_fusion import MonsterTarget
from world.targeting import (
    ClusterParams,
    find_best_cluster,
    load_clustering_params,
)
from brain.skills import (
    MODE_AOE,
    MODE_COEXIST,
    MODE_SINGLE,
    AoeStand,
    SkillBook,
    SkillChoice,
    SkillSpec,
    best_aoe_stand,
    in_skill_box,
    load_skill_book,
)
from teleport_policy import (
    complete_runtime_cfg,
    direction_pre_hold_sec,
    horizontal_teleport_direction,
    sample_cooldown_sec,
    sample_press_sec,
)

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

_REQUIRED_KEYS = (
    "stand_max_vy_px",
    "min_targets",
    "hold_attack_sec",
    "lock_hold_sec",
    "chase_budget_sec",
    "chase_abort_cooldown_sec",
    "chase_range_px",
    "key_ttl_sec",
    "aoe_scan_step_px",
    "aoe_scan_radius_px",
    "cast_lock_poll_sec",
)

KEY_LEFT = "left"
KEY_RIGHT = "right"


def load_combat_params(path: Path | str | None = None) -> dict:
    """读取 ``combat_profile.combat`` 段的标量参数；缺字段直接报错。"""
    target = Path(path) if path is not None else DEFAULT_COMBAT_PROFILE
    profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("combat")
    if not isinstance(section, dict):
        raise ValueError("combat_profile 缺少 combat 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"combat_profile.combat 缺少字段: {missing}")
    params = {key: float(section[key]) for key in _REQUIRED_KEYS}
    # AoE 走位预算/冷却为可选配置：未显式配置时由 Combat 回退到追怪同名字段，
    # 真实 combat_profile.json 显式声明这两个字段。
    for key in ("aoe_reposition_budget_sec", "aoe_reposition_cooldown_sec", "aoe_reposition_max_walk_px", "cluster_lure_max_walk_px"):
        value = section.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            params[key] = float(value)
    # 追怪垂直带（可选）：dy 正=目标中心在角色脚底上方。同层怪的 dy 约 15~45px，
    # 相邻上下层约 ±(层间距-怪物半高)，用窄带把追怪限制在同一平台，避免追到隔壁层摔落。
    for key in (
        "chase_dy_min_px",
        "chase_dy_max_px",
        "stationary_chase_range_px",
        "attack_recovery_sec",
        "edge_knockback_margin_px",
        "edge_guard_oneshot_max_px",
        "departure_quiet_sec",
        "hold_attack_post_lock_sec",
        "teleport_landing_margin_px",
        "teleport_min_gain_targets",
        "teleport_eval_flash_window_sec",
    ):
        value = section.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            params[key] = float(value)
    params["min_targets"] = max(1, int(params["min_targets"]))
    # 行进途中遇怪策略：默认允许为范围内任意有效目标停步清怪（打怪优先于寻路），
    # 仍可通过配置关闭以恢复“仅群攻达标才停步”。
    params["travel_allow_single_attack"] = bool(
        section.get("travel_allow_single_attack", True)
    )
    params["travel_stop_min_targets"] = max(
        1, int(section.get("travel_stop_min_targets", 1))
    )
    # 可选：出招后闪白/角色被特效遮挡时的「盲续放」参数（缺段=关闭）。
    blind = section.get("blind_recast")
    if isinstance(blind, dict):
        params["blind_recast"] = dict(blind)
    # 可选：闪白漏检辅助选技（单体可选但群攻框内有近期闪白目标时改选群攻；缺省关闭）。
    params["flash_assist_enabled"] = bool(section.get("flash_assist_enabled", False))
    for key in ("flash_assist_max_obs_age_sec", "flash_assist_max_misses", "flash_hold_sec"):
        value = section.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            params[key] = float(value)
    oneshot_names = section.get("edge_guard_oneshot_names")
    if isinstance(oneshot_names, (list, tuple)):
        params["edge_guard_oneshot_names"] = [str(item) for item in oneshot_names]
    if params["key_ttl_sec"] <= 0:
        raise ValueError("combat.key_ttl_sec 必须为正")
    return params


@dataclass(frozen=True)
class CombatDecision:
    """一帧决策结果；``active=False`` 表示交还 Patrol。"""

    active: bool
    request: KeyRequest | None
    reason: str
    target_track_id: int | None = None
    skill: str = ""
    aoe_stand_x: float | None = None
    cast_locked: bool = False


def normalize_intent_kind(
    reason: str,
    *,
    guard_focus: bool = False,
    edge_guard_active: bool = False,
) -> str:
    """把 Combat 决策 reason 归一化为 UI 意图类型（纯只读映射）。"""
    raw = str(reason or "").strip()
    low = raw.lower()
    if low == "edge_guard_blocked":
        return "edge_blocked"
    if low.startswith("cast:") or low == "cast_lock":
        return "cast"
    if low.startswith("turn_") or low.startswith("aoe_turn_") or low == "turn_blocked":
        return "turn"
    if low.startswith("chase"):
        return "guard" if guard_focus else "chase"
    if low == "aoe_reposition":
        return "aoe_reposition"
    if low == "cluster_lure":
        return "cluster_lure"
    if low == "cluster_settle":
        return "cluster_settle"
    if low.startswith("combat:teleport"):
        return "teleport"
    if low in ("hold_attack", "hold_attack_empty", "teleport_eval", "potion_hold"):
        kind = "guard" if guard_focus else "hold"
    else:
        kind = "guard" if guard_focus else "idle"
    if edge_guard_active and kind in ("idle", "hold"):
        return "edge_blocked"
    return kind


class Combat:
    """Combat 状态机。``face_lock`` 为可选回调 ``(facing, duration_sec) -> None``。"""

    def __init__(
        self,
        skills: SkillBook | None = None,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        face_lock=None,
    ) -> None:
        self._params = dict(params) if params is not None else load_combat_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"combat_profile.combat 缺少字段: {missing}")
        self._skills = skills if skills is not None else load_skill_book(profile_path)
        self._face_lock = face_lock
        # 当前平台横向边界查询（可选）：(plat_id) -> (x_min, x_max) | None。
        # 由组合根注入，用于过滤相邻平台的怪，避免追怪时走出当前平台边缘摔落。
        self._platform_bounds = None
        self._p = {
            key: float(value)
            for key, value in self._params.items()
            if key not in ("edge_guard_oneshot_names", "clustering")
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
        # 出招后的动作后摇时长（秒）：期间禁止起跳/抓绳，否则起跳键会被出招动画吞掉。
        self.attack_recovery_sec = float(self._params.get("attack_recovery_sec", 0.78))
        # 被击退安全边距：目标在一侧时，若反方向平台余量不足该值则不接战，
        # 交给 Patrol 先往目标方向走离边缘（防止在 P7 右缘被僵尸击退掉台）。
        self.edge_knockback_margin_px = float(self._params.get("edge_knockback_margin_px", 0.0))
        # 贴着平台边缘但近身处是一击必杀怪（刺蘑菇 300HP，普攻 310+）：
        # 仍然立刻开打秒掉，站着让 Patrol 往内走反而会迎面撞上被推下台
        # （P12 落地被刺蘑菇往左推下左沿、P8 绳顶被刺蘑菇往右推下右沿）。
        # 多段血量的无魂蘑菇不在此列，仍按边距策略先走离边缘。
        names = self._params.get("edge_guard_oneshot_names")
        self.edge_guard_oneshot_names = frozenset(
            str(item) for item in names
        ) if isinstance(names, (list, tuple)) else frozenset()
        self.edge_guard_oneshot_max_px = float(
            self._params.get("edge_guard_oneshot_max_px", 0.0)
        )
        # 转身参数：技能只打前方，怪在身后必须先转身再出招（老配置不写也能跑）。
        self._p["turn_deadband_px"] = float(self._params.get("turn_deadband_px", 12.0))
        # 0.45s 覆盖常见攻击后摇，同时避免 0.8s 才放弃转身造成明显发呆；
        # 超时后短封禁 0.35s 并交还 Patrol，由走位自然转向。
        self._p["turn_max_sec"] = float(self._params.get("turn_max_sec", 0.45))
        self._p["turn_block_sec"] = float(self._params.get("turn_block_sec", 0.35))
        # 追怪方向粘滞：避免左右两边各有一只怪时每帧翻方向（左右抽）。
        self._p["chase_hold_sec"] = float(self._params.get("chase_hold_sec", 0.35))
        # AoE 走位预算/冷却：老配置或测试夹具未写时复用追怪参数（全部来自配置，无硬编码）。
        self._p["aoe_reposition_budget_sec"] = float(
            self._params.get("aoe_reposition_budget_sec", self._p["chase_budget_sec"])
        )
        self._p["aoe_reposition_cooldown_sec"] = float(
            self._params.get("aoe_reposition_cooldown_sec", self._p["chase_abort_cooldown_sec"])
        )

        self._cooldowns: dict[str, float] = {}
        self._cast_lock_until = 0.0
        self._potion_hold = False
        self._nav_rooted = False
        self._traveling = False
        self._last_attack_at = float("-inf")
        # 最近一次真实出招的前摇锁时长与最近一次看到目标的时间：
        # hold_attack 有效宽限 = max(hold_attack_sec, cast_lock_sec + post_lock_hold)，
        # 但延长段仅在有近期目标/闪白漏检线索时生效，避免空平台长时间站桩。
        self._last_cast_lock_sec = 0.0
        self._last_target_seen_at = float("-inf")
        self._hold_post_lock_sec = max(
            0.0, float(self._params.get("hold_attack_post_lock_sec", 0.25))
        )
        # 空落点评估窗的闪白线索窗口：只认极短窗（<=0.25s），避免 0.75s 的
        # _last_target_seen_at 长时间拖住已确认无目标的瞬移落点评估。
        self._teleport_eval_flash_sec = max(
            0.0, float(self._params.get("teleport_eval_flash_window_sec", 0.25))
        )
        self._teleport_landing_margin_px = max(
            0.0, float(self._params.get("teleport_landing_margin_px", 0.0))
        )
        self._locked_track_id: int | None = None
        self._lock_until = 0.0
        self._chase_until = 0.0
        self._chase_abort_until = 0.0
        self._chase_track_id = 0
        self._chase_hold_until = 0.0
        self._aoe_until = 0.0
        self._aoe_abort_until = 0.0
        self._turn_started_at = 0.0
        self._aoe_turn_started_at = 0.0
        self._turn_block_until = 0.0
        self._last_skill = ""
        self.last_reason = ""
        # 最近一帧决策（只读意图快照用：target/skill/aoe_stand_x/reason）。
        self.last_decision: CombatDecision | None = None
        # 贴边击退安全边距导致「整轮拒战」的最近时刻（-inf=未触发）。
        # Patrol 据此跳过同平台清怪等待，避免在贴边航点上空耗 platform_clear_max_wait_sec。
        self._edge_guard_blocked_at = float("-inf")
        self._edge_guard_hit = False
        # 法师瞬移（打怪位移加速）：配置/可用性由组合根注入；缺省关闭。
        self._teleport_cfg: dict = {}
        self._teleport_enabled = False
        self._teleport_available = False
        self._teleport_cooldown_until = 0.0
        self._teleport_active = False
        self._teleport_phase = ""
        self._teleport_pre_until = 0.0
        self._teleport_until = 0.0
        self._teleport_confirm_until = 0.0
        self._teleport_press_sec = 0.0
        self._teleport_x0 = 0.0
        self._teleport_dir = 0
        # 瞬移位移识别窗截止时刻：发键时覆盖按键序列，结束后额外保留 guard_sec 宽限，
        # 防止感知滞后把一次瞬移的大位移拆成多帧到位时误触发击退守卫。
        self._teleport_guard_until = 0.0
        # 瞬移按键序列结束后的短期有效出招评估窗：落地后目标短暂离开微调区时
        # 先完成一次出招评估，不立刻交还 Patrol 造成「瞬移-交还」乒乓。
        self._teleport_eval_until = 0.0
        self._teleport_eval_empty_since = 0.0
        # 瞬移按键序列起点：结束时把这段执行+落地评估时间顺延回 AoE/聚怪/追怪预算，
        # 防止「瞬移刚结束预算恰好到期」误把聚怪拉入失败冷却。
        self._teleport_pause_started_at = 0.0
        self._last_teleport_at = float("-inf")
        self._last_teleport_direction = ""
        self._teleport_landing_safe = None
        # 同平台一维聚怪定位（默认关闭）：配置可选，缺段平滑回退 disabled。
        custom_cluster = self._params.get("clustering")
        if isinstance(custom_cluster, dict):
            self._cluster_params = ClusterParams.from_section(custom_cluster)
        else:
            self._cluster_params = load_clustering_params(profile_path)
        self._apply_cluster_effectiveness()
        self._cluster_world_x: float | None = None
        self._cluster_until = 0.0
        self._cluster_settle_until = 0.0
        self._cluster_abort_until = 0.0
        # 刚进入 cluster_lure 时的目标/站位快照，用于短窗内阻止切去 aoe_reposition。
        self._cluster_lure_started_at = 0.0
        self._cluster_lure_stand_x = 0.0
        self._cluster_lure_player_cx = 0.0
        self._cluster_lure_target_ids: tuple[tuple[int, str, bool], ...] = ()
        # 最近一次聚怪跳过/中止原因（nav_rooted/no_ready_aoe/no_cluster/max_walk/single_override...）
        self._cluster_diag_reason = ""
        self._cluster_diag_extra: dict = {}
        # 最近一次 _teleport_toward 被拒绝的原因（cooldown/recovery/landing_unsafe/bounds...）
        self._teleport_diag_reason = ""
        # 出招后受击闪白/角色被技能特效遮挡时目标会短暂不可攻击：
        # 仅在原地未移动且按估算伤害尚未击杀时允许续放同一技能，避免空挥尸体。
        blind = self._params.get("blind_recast")
        blind = blind if isinstance(blind, dict) else {}
        self._blind_enabled = bool(blind.get("enabled", False))
        self._blind_window = max(0.0, float(blind.get("window_sec", 1.2)))
        self._blind_max_casts = max(0, int(blind.get("max_casts", 3)))
        self._blind_move_tol = max(0.0, float(blind.get("move_tolerance_px", 20.0)))
        raw_damage = blind.get("skill_damage_pct")
        self._skill_damage_pct: dict[str, float] = (
            {str(k): float(v) for k, v in raw_damage.items()}
            if isinstance(raw_damage, dict)
            else {}
        )
        self._damage: dict[int, float] = {}
        self._damage_at: dict[int, float] = {}
        self._blind_ids: tuple[int, ...] = ()
        self._blind_skill_name = ""
        self._blind_x = 0.0
        self._blind_y = 0.0
        self._blind_plat: int | None = None
        self._blind_until = 0.0
        self._blind_count = 0
        # 闪白延长等待的绝对截止时刻：与前摇锁并行计时（取 max），绝不串行叠加。
        self._flash_hold_until = 0.0
        # 闪白漏检辅助选技：单体可选但群攻框内还有近期闪白漏检目标时改选群攻，
        # 不新增空放（仍需 ≥1 个可攻击目标）也不改变单次施法节奏。
        self._flash_assist_enabled = bool(self._params.get("flash_assist_enabled", False))
        self._flash_assist_max_age = max(
            0.0, float(self._params.get("flash_assist_max_obs_age_sec", 0.75))
        )
        self._flash_assist_max_misses = max(
            0, int(self._params.get("flash_assist_max_misses", 8))
        )
        # 闪白延长等待：仅当技能配置了逐技能估算伤害且累计伤害 < 100% 时才延长等待，
        # 未知伤害不无条件保留命中目标（否则每次出招都会无差别罚站，拖慢离台）。
        self._flash_hold_sec = max(0.0, float(self._params.get("flash_hold_sec", 0.0)))
        # 行进途中的战斗策略（配置化）：默认遇怪优先清怪（打怪优先于寻路），
        # 仅当配置显式关闭时回退为“至少怪簇达标才停步”。
        self._travel_allow_single = bool(self._params.get("travel_allow_single_attack", True))
        self._travel_stop_min = max(1, int(self._params.get("travel_stop_min_targets", 1)))
        # 防挂机守卫高优目标焦点：由 Brain/GuardHandler 每帧注入；None=常规打怪。
        self._guard_focus: dict | None = None

    # ---- 只读状态 -------------------------------------------------------

    @property
    def skills(self) -> SkillBook:
        return self._skills

    @property
    def stand_max_vy_px(self) -> float:
        """站稳判定阈值（与 runtime 放行 Combat 抢权共用同一配置来源）。"""
        return float(self._p["stand_max_vy_px"])

    def can_attack(self, world: WorldState) -> bool:
        """只读站姿门禁：与 Combat 内部出招判定同源，供 runtime 判断是否允许抢权。"""
        return self._grounded(world)

    def has_ready_attack(self, world: WorldState, now: float) -> bool:
        """当前是否存在立即可出招的范围内有效目标（只读，供寻路让位于打怪）。

        仅统计站稳、可攻击且落在任一冷却就绪技能框内、满足技能目标白名单与
        aoe_min_targets 门槛的目标；纯只读不推进任何状态。
        """
        if not self._grounded(world):
            return False
        targets = self._targets(world)
        if not targets:
            return False
        for skill in self._skills.skills:
            if now < self._cooldowns.get(skill.name, 0.0):
                continue
            inside = [
                target
                for target in targets
                if target.attackable and skill.allows(target) and in_skill_box(target, skill.box)
            ]
            if not inside:
                continue
            if skill.mode in (MODE_AOE, MODE_COEXIST):
                min_targets = 1 if skill.mode == MODE_COEXIST else max(0, int(skill.aoe_min_targets))
                if len(inside) >= min_targets:
                    return True
            elif skill.mode == MODE_SINGLE and len(inside) >= 1:
                return True
        return False

    def set_platform_bounds(self, provider) -> None:
        """注入当前平台边界查询；None 表示关闭同平台过滤（兼容单测）。"""
        self._platform_bounds = provider

    def set_potion_hold(self, active: bool) -> None:
        """安全层正在吃药时暂停起手新技能，确保药键在非施法动作期稳定生效。"""
        self._potion_hold = bool(active)

    def set_nav_rooted(self, active: bool) -> None:
        """寻路关键动作（爬绳/跳跃/瞬移/下跳/走边）进行中：允许原地出招清怪，
        但禁止战斗位移（追击/AoE 走位/瞬移）把角色带离路线，避免抓绳助跑被打断。"""
        self._nav_rooted = bool(active)

    def set_guard_focus(self, focus: dict | None) -> None:
        """注入/清除守卫高优目标焦点（None=恢复常规打怪）。

        焦点只含只读选择条件（guard_key/track_id/prefer_skill_mode），不产生按键；
        切换焦点时清掉常规目标锁定，避免旧怪锁残留导致守卫打不到。
        """
        if not isinstance(focus, dict):
            if self._guard_focus is not None:
                self._clear_target()
                self._chase_track_id = 0
                self._chase_hold_until = 0.0
            self._guard_focus = None
            return
        new_key = (
            str(focus.get("guard_key") or ""),
            int(focus.get("track_id", 0) or 0),
        )
        old_key = None
        if self._guard_focus is not None:
            old_key = (
                str(self._guard_focus.get("guard_key") or ""),
                int(self._guard_focus.get("track_id", 0) or 0),
            )
        self._guard_focus = dict(focus)
        if new_key != old_key:
            self._clear_target()
            self._chase_track_id = 0
            self._chase_hold_until = 0.0
            self._aoe_until = 0.0
            self._turn_started_at = 0.0
            self._aoe_turn_started_at = 0.0

    def set_traveling(self, active: bool) -> None:
        """寻路移动途中（Navigator 正在执行路线）：是否愿意停步出招由配置决定。

        ``travel_allow_single_attack``（默认 True）为真时框内有目标就停下清掉；
        为假时至少需要 ``max(2, travel_stop_min_targets)`` 只目标（有价值的怪簇）才停步。
        """
        self._traveling = bool(active)

    def _travel_allows(self, choice: SkillChoice) -> bool:
        """行进途中是否允许为当前选技停下出招。"""
        if self._travel_allow_single:
            return len(choice.targets) >= self._travel_stop_min
        return len(choice.targets) >= max(2, self._travel_stop_min)

    def set_teleport_landing_check(self, provider) -> None:
        """注入水平瞬移落点安全检查 ``provider(plat_id, target_x) -> bool``。

        用于避开目标 x 处上下 80px 内存在其它小平台（如 P14/P15 压在 P16 上方），
        否则水平瞬移会吸附到小平台导致卡台/打不到下方怪。
        """
        self._teleport_landing_safe = provider if callable(provider) else None

    def set_teleport_config(self, params: dict | None) -> None:
        """注入法师瞬移配置（与 Navigator 同一份 teleport 段）；缺字段/None 关闭。"""
        required = (
            "enabled",
            "key",
            "horizontal_dist_px",
            "min_confirm_dist_px",
            "press_sec",
            "confirm_sec",
            "cooldown_sec",
            "walk_edge_margin_px",
        )
        if not isinstance(params, dict) or any(key not in params for key in required):
            self._teleport_cfg = {}
            self._teleport_enabled = False
            self._teleport_available = False
            self._clear_teleport_active()
            self._teleport_guard_until = 0.0
            return
        cfg = complete_runtime_cfg(params)
        cfg["enabled"] = bool(params["enabled"])
        cfg["key"] = str(params["key"]).strip().lower()
        for key in (
            "horizontal_dist_px",
            "min_confirm_dist_px",
            "press_sec",
            "press_min_sec",
            "press_max_sec",
            "confirm_sec",
            "cooldown_sec",
            "cooldown_min_sec",
            "cooldown_max_sec",
            "walk_edge_margin_px",
            "walk_min_dist_px",
            "walk_speed_scale_min",
            "walk_prefer_margin_px",
            "guard_sec",
            "direction_pre_hold_sec",
            "up_pre_hold_sec",
            "up_post_hold_sec",
        ):
            if key in cfg:
                cfg[key] = max(0.0, float(cfg[key]))
        self._teleport_cfg = cfg
        self._teleport_enabled = bool(
            cfg["enabled"] and cfg["key"] and params.get("job_supports_teleport", True)
        )
        self._teleport_available = self._teleport_enabled
        # 热重载只更新配置：禁用时清当前瞬移动作，否则保留冷却/保护窗语义。
        if not self._teleport_enabled:
            self._clear_teleport_active()
            self._teleport_guard_until = 0.0

    def set_teleport_available(self, available: bool) -> None:
        """运行时可用开关（总开关/MP 不足时关闭；由组合根每帧注入）。"""
        self._teleport_available = bool(available) and self._teleport_enabled

    @property
    def clustering_params(self) -> ClusterParams:
        return self._cluster_params

    def _clustering_useful(self) -> bool:
        """当前技能组合是否能从聚怪走位获益。

        纯群攻且 ``aoe_min_targets<=1`` 时框内遇 1 只即可出手，聚怪只会产生
        「走到怪堆中心 → 仍无更优出手 → max_walk 冷却」的空循环；此时强制禁用
        聚怪（配置即使误开也不执行），仅保留按技能框/追怪正常推进。
        """
        skills = tuple(self._skills.skills)
        if not skills:
            return False
        return any(
            skill.mode in (MODE_SINGLE, MODE_COEXIST)
            or int(skill.aoe_min_targets) >= 2
            for skill in skills
        )

    def _apply_cluster_effectiveness(self) -> None:
        if self._cluster_params.enabled and not self._clustering_useful():
            self._cluster_params = ClusterParams.disabled()

    def set_clustering_params(self, params) -> None:
        """注入聚怪参数（ClusterParams / 完整 profile / clustering 段）；便于热重载与单测。"""
        if isinstance(params, ClusterParams):
            self._cluster_params = params
        elif isinstance(params, dict):
            if "clustering" in params and isinstance(params.get("clustering"), dict):
                self._cluster_params = ClusterParams.from_section(params["clustering"])
            elif isinstance(params.get("combat"), dict) and isinstance(
                params["combat"].get("clustering"), dict
            ):
                self._cluster_params = ClusterParams.from_section(
                    params["combat"]["clustering"]
                )
            else:
                self._cluster_params = ClusterParams.from_section(params)
        else:
            self._cluster_params = ClusterParams.disabled()
        self._apply_cluster_effectiveness()
        self._clear_cluster_transient()
        self._cluster_abort_until = 0.0
        self._cluster_diag_reason = ""
        self._cluster_diag_extra = {}

    def _clear_cluster_transient(self) -> None:
        """清聚类走位瞬态（锁点/预算/到点等待），保留失败冷却由调用方决定。"""
        self._cluster_world_x = None
        self._cluster_until = 0.0
        self._cluster_settle_until = 0.0
        self._cluster_lure_started_at = 0.0
        self._cluster_lure_stand_x = 0.0
        self._cluster_lure_player_cx = 0.0
        self._cluster_lure_target_ids = ()

    @property
    def last_skill(self) -> str:
        """最近一次出招的技能名（空串表示还没放过招）。"""
        return self._last_skill

    @property
    def cast_locked(self) -> bool:
        """最近一次 update 时前摇锁是否仍生效；实时判定用 ``is_cast_locked(now)``。"""
        return self._cast_lock_until > 0.0

    def is_cast_locked(self, now: float) -> bool:
        """按当前时钟判断是否处于出招前摇锁内。"""
        return now < self._cast_lock_until

    def active_action_lock(self, now: float) -> bool:
        """是否有不可被导航发键打断的进行中动作锁（前摇或瞬移按键相位）。

        Brain 在 nav_busy=True 时通常跳过 Combat.update 以禁止新起手；
        但已经发出的技能/瞬移仍在游戏动画中，必须继续由 Combat 锁住控制权，
        否则目标受击闪白导致 nav_busy 放行后 Navigator 会误发下跳/起跳键并被吞。
        """
        return bool(now < self._cast_lock_until or self._teleport_active)

    def in_teleport_guard(self, now: float) -> bool:
        """是否处于瞬移位移屏蔽窗（含确认完成后的短暂余震宽限）。"""
        return now < self._teleport_guard_until

    def teleport_sequence_active(self, now: float) -> bool:
        """瞬移按键相位（方向前置/按压/保持）是否进行中；进行中不得被 nav_busy 让位打断。"""
        del now
        return bool(self._teleport_active)

    def recently_engaged(self, now: float) -> bool:
        """近期是否真实出过招：供组合根在目标闪白时暂缓离台。

        只基于真实出招时间 ``_last_attack_at``（窗口取 ``departure_quiet_sec``），
        常规赶路/走位瞬移不得触发离台冻结，否则跑图节奏会被 ``combat_hold_wait`` 拖死。
        ``cast_lock + post_lock`` 延长段仅在确有近期真实存活/闪白线索时生效，
        避免空平台无目标时额外拖长离台等待与 WALK 瞬移抑制。
        """
        if "departure_quiet_sec" in self._p:
            quiet = max(0.0, float(self._p["departure_quiet_sec"]))
        else:
            quiet = max(
                0.0,
                float(self._p.get("hold_attack_sec", 0.0)) + float(self.attack_recovery_sec),
            )
        last_attack = float(self._last_attack_at)
        if last_attack != last_attack or last_attack < -1e12:  # NaN 或初始 -inf
            return False
        base_quiet = max(0.0, float(quiet))
        if (float(now) - last_attack) <= base_quiet + 1e-9:
            return True
        if self._last_cast_lock_sec <= 0.0 or not self._recent_hold_clue(now):
            return False
        extended = max(
            base_quiet,
            float(self._last_cast_lock_sec) + float(self._hold_post_lock_sec),
        )
        return (float(now) - last_attack) <= extended + 1e-9

    def engagement_active(self, now: float) -> bool:
        """当前是否处于应优先清怪的连续战斗承诺窗口。

        组合根在跨平台离台路线上用它判断是否继续让 Combat 先清怪：
        - 前摇/瞬移动作锁或近期真实出招（含目标闪白宽限）；
        - 追怪/AoE 走位/聚怪预算尚未耗尽。
        追怪预算耗尽、进入放弃冷却或交还后由 release_control 清空，返回 False，
        让路线恢复推进，避免无上限死追。
        """
        if self.recently_engaged(now) or self.active_action_lock(now):
            return True
        if self._chase_until > 0.0 and float(now) <= self._chase_until + 1e-9:
            return True
        if self._aoe_until > 0.0 and float(now) <= self._aoe_until + 1e-9:
            return True
        if self._cluster_until > 0.0 and float(now) <= self._cluster_until + 1e-9:
            return True
        return False

    def teleport_cooldown_remaining(self, now: float) -> float:
        """瞬移物理冷却剩余秒数（供组合根与 Navigator 同步，避免交还后白按）。"""
        return max(0.0, self._teleport_cooldown_until - float(now))

    def last_teleport_direction(self) -> str:
        """最近一次瞬移方向：left / right；尚未瞬移返回空串。"""
        return self._last_teleport_direction

    def set_teleport_cooldown_remaining(self, now: float, seconds: float) -> None:
        """同步外部（Navigator）瞬移剩余冷却，只延长不缩短。"""
        remaining = max(0.0, float(seconds))
        if remaining > 0.0:
            self._teleport_cooldown_until = max(
                self._teleport_cooldown_until, float(now) + remaining
            )

    def cluster_alignment_warning(self) -> str:
        """聚怪垂直带 / AoE 门槛与当前启用技能射程口径的只读校验提示。"""
        params = self._cluster_params
        if not params.enabled:
            return ""
        skills = tuple(self._skills.skills)
        if not skills:
            return ""
        covering = [
            skill
            for skill in skills
            if params.dy_min_px >= -skill.box.reach_y_down - 1e-6
            and params.dy_max_px <= skill.box.reach_y_up + 1e-6
        ]
        warnings: list[str] = []
        if not covering:
            ranges = "、".join(
                f"{skill.name}[-{skill.box.reach_y_down:.0f},{skill.box.reach_y_up:.0f}]"
                for skill in skills
            )
            warnings.append(
                f"聚怪垂直带[{params.dy_min_px:.0f},{params.dy_max_px:.0f}]超出启用技能垂直射程({ranges})，"
                "聚拢后可能打不到；请调整 clustering.dy_min_px/dy_max_px 或技能 reach_y_up/down"
            )
        low_targets = [
            f"{skill.name}={skill.aoe_min_targets}"
            for skill in skills
            if skill.mode in (MODE_AOE, MODE_COEXIST)
            and skill.aoe_min_targets < params.min_cluster_size
        ]
        if low_targets:
            warnings.append(
                f"AoE 技能触发门槛低于聚怪最少目标数 {params.min_cluster_size}（{'、'.join(low_targets)}），"
                "原地少量目标就会直接出招，聚怪可能很少触发"
            )
        return "；".join(warnings)

    def cooldown_remaining(self, now: float) -> dict[str, float]:
        return {
            name: max(0.0, deadline - now)
            for name, deadline in self._cooldowns.items()
            if deadline > now
        }

    def unrestricted_skill_names(self) -> tuple[str, ...]:
        """未配置 target_names 限制的启用技能名单（供日志/UI 诊断告警）。"""
        return tuple(
            skill.name for skill in self._skills.skills if not skill.target_names
        )

    def flash_hold_config_warning(self) -> str:
        """flash_hold_sec 开启但缺少 skill_damage_pct 配置时的启动诊断提示。"""
        if self._flash_hold_sec <= 0.0:
            return ""
        missing = [
            skill.name
            for skill in self._skills.skills
            if float(self._skill_damage_pct.get(skill.name, 0.0) or 0.0) <= 0.0
        ]
        if not missing:
            return ""
        return (
            f"flash_hold_sec={self._flash_hold_sec:g}s 已开启，但未配置 skill_damage_pct"
            f"（缺少：{'、'.join(missing)}）；不会写死伤害百分比预估击杀，"
            "闪白延长等待对该技能不生效，避免空打尸体"
        )

    def skill_target_names(self) -> dict[str, tuple[str, ...]]:
        """各启用技能的 target_names 白名单（只读诊断）。"""
        return {skill.name: tuple(skill.target_names) for skill in self._skills.skills}

    def skill_config_diagnostics(self) -> str:
        """启动诊断：逐个启用技能输出 mode / aoe_min_targets / target_names 是否为空。"""
        parts = []
        for skill in self._skills.skills:
            names = "空" if not skill.target_names else "、".join(skill.target_names)
            parts.append(
                f"{skill.name}(mode={skill.mode}, aoe_min_targets={skill.aoe_min_targets}, "
                f"target_names={names})"
            )
        return "；".join(parts)

    def any_skill_allows_name(self, name: str) -> bool:
        """是否至少有一个启用技能可作用于该 YOLO 目标类名（供 Patrol 清怪保护过滤）。"""
        return any(skill.allows_name(name) for skill in self._skills.skills)

    def runtime_state(self, now: float) -> dict:
        """聚怪定位 / 法师瞬移的只读运行态（供 UI 快照展示，不触发任何计算）。"""
        params = self._cluster_params
        cfg = self._teleport_cfg or {}
        return {
            "teleport_enabled": bool(self._teleport_enabled),
            "teleport_available": bool(self._teleport_available),
            "teleport_key": str(cfg.get("key") or ""),
            "teleport_active": bool(self._teleport_active),
            "teleport_cooldown_sec": round(max(0.0, self._teleport_cooldown_until - now), 2),
            "teleport_guard": bool(now < self._teleport_guard_until),
            "teleport_last_direction": self._last_teleport_direction,
            "clustering_enabled": bool(params.enabled),
            "clustering_min_size": int(params.min_cluster_size),
            "clustering_names": len(params.target_names),
            "clustering_lure_active": self._cluster_world_x is not None,
            "clustering_settle_sec": round(max(0.0, self._cluster_settle_until - now), 2),
            "clustering_budget_sec": round(max(0.0, self._cluster_until - now), 2),
            "clustering_cooldown_sec": round(max(0.0, self._cluster_abort_until - now), 2),
            "clustering_diag": str(self._cluster_diag_reason or "-"),
            "clustering_diag_extra": dict(self._cluster_diag_extra),
            "clustering_prefer_over_single": bool(params.prefer_over_single),
            "skill_target_unrestricted": list(self.unrestricted_skill_names()),
            "skill_target_names": {
                name: list(names) for name, names in self.skill_target_names().items()
            },
        }

    def intent_state(self, now: float, reach: dict | None = None) -> dict:
        """只读战斗意图快照（供 UI 绘制目标锁定/范围框/站位/贴边禁战，不触发任何决策）。

        ``aoe_stand_x`` 坐标系：**采集帧/主画面屏幕 x（cx 轴）像素坐标**，与
        ``MonsterTarget.cx``、UI 预览 ``sx()`` 同一坐标系；``cluster_world_x`` 是
        游戏世界坐标 X（与 ``world.wx`` 同轴）。
        """
        decision = self.last_decision
        reason = str(decision.reason if decision is not None else "")
        guard_focus = self._guard_focus is not None
        edge_active = bool(self.edge_guard_blocking(now))
        kind = normalize_intent_kind(
            reason, guard_focus=guard_focus, edge_guard_active=edge_active
        )
        target_track_id: int | None = None
        aoe_stand_x: float | None = None
        if decision is not None:
            target_track_id = decision.target_track_id
            aoe_stand_x = decision.aoe_stand_x
        if target_track_id is None and guard_focus:
            try:
                cand = int((self._guard_focus or {}).get("track_id", 0) or 0)
            except (TypeError, ValueError):
                cand = 0
            target_track_id = cand if cand > 0 else None
        if aoe_stand_x is not None:
            try:
                aoe_stand_x = float(aoe_stand_x)
            except (TypeError, ValueError):
                aoe_stand_x = None
        cluster_x = self._cluster_world_x
        if cluster_x is not None:
            try:
                cluster_x = float(cluster_x)
            except (TypeError, ValueError):
                cluster_x = None
        box = reach if isinstance(reach, dict) else self.reach_box()
        params = self._p
        chase_limit = float(params.get("chase_range_px", 0.0) or 0.0)
        chase_stationary = float(
            params.get("stationary_chase_range_px", chase_limit) or chase_limit
        )
        dy_min, dy_max = self._chase_dy_band()
        cluster = self._cluster_params
        return {
            "target_track_id": target_track_id,
            "aoe_stand_x": aoe_stand_x,
            "cluster_world_x": cluster_x,
            "edge_guard_active": edge_active,
            "intent_kind": kind,
            "ranges": {
                "reach": box,
                "chase": {
                    "range_x": chase_limit,
                    "stationary_range_x": chase_stationary,
                    "dy_min": float(dy_min),
                    "dy_max": float(dy_max),
                },
                "cluster": {
                    "enabled": bool(cluster.enabled),
                    "window_half_width": float(cluster.window_half_width_px),
                    "dy_min": float(cluster.dy_min_px),
                    "dy_max": float(cluster.dy_max_px),
                },
                "edge_knockback_margin_px": float(self.edge_knockback_margin_px),
            },
        }

    def reach_box(self) -> dict | None:
        """当前（或最近出招）技能的判定框，供 T4.6 预览叠「攻击范围」。

        优先最近一次真正出招的技能；还没放过招就取表里优先级最高的那个——
        预览里看到的框就是 Combat 判断「怪在不在框内」用的同一组数值。
        """
        skills = tuple(self._skills.skills)
        if not skills:
            return None
        chosen = next((item for item in skills if item.name == self._last_skill), skills[0])
        box = chosen.box
        return {
            "skill": chosen.name,
            "key": chosen.key,
            "reach_x": float(box.reach_x),
            "behind_x": float(box.behind_x),
            "up": float(box.reach_y_up),
            "down": float(box.reach_y_down),
        }

    def reset(self) -> None:
        """急停 / 人工接管 / 换图：清前摇锁、锁定、追怪预算与冷却，绝不带着旧状态回 Patrol。"""
        self._cast_lock_until = 0.0
        self._last_attack_at = float("-inf")
        self._last_cast_lock_sec = 0.0
        self._last_target_seen_at = float("-inf")
        self._locked_track_id = None
        self._lock_until = 0.0
        self._chase_until = 0.0
        self._chase_abort_until = 0.0
        self._chase_track_id = 0
        self._chase_hold_until = 0.0
        self._aoe_until = 0.0
        self._aoe_abort_until = 0.0
        self._turn_started_at = 0.0
        self._aoe_turn_started_at = 0.0
        self._turn_block_until = 0.0
        self._last_skill = ""
        self._edge_guard_blocked_at = float("-inf")
        self._edge_guard_hit = False
        self._cooldowns.clear()
        self._clear_teleport_active()
        self._teleport_cooldown_until = 0.0
        self._teleport_guard_until = 0.0
        self._last_teleport_at = float("-inf")
        self._last_teleport_direction = ""
        self._clear_cluster_transient()
        self._cluster_abort_until = 0.0
        self._cluster_diag_reason = ""
        self._cluster_diag_extra = {}
        self._teleport_diag_reason = ""
        self._damage.clear()
        self._damage_at.clear()
        self._clear_blind()
        self._guard_focus = None
        self.last_reason = ""
        self.last_decision = None

    def _clear_blind(self) -> None:
        """清盲续放记忆（交还/换点/超窗/估算已击杀）。"""
        self._blind_ids = ()
        self._blind_skill_name = ""
        self._blind_plat = None
        self._blind_until = 0.0
        self._blind_count = 0
        self._flash_hold_until = 0.0

    def release_control(self) -> None:
        """正常交还 Patrol：只清瞬态，保留技能冷却、前摇锁与防抖截止时刻。

        保留 ``_cooldowns`` / ``_chase_abort_until`` / ``_aoe_abort_until`` /
        ``_turn_block_until``：交还后这些计时仍须生效，否则冷却被清空，
        追怪/转身/AoE 防抖形同虚设（交还当帧就会再次触发）。
        也保留 ``_cast_lock_until`` / ``_last_attack_at`` 按时间自然过期：
        单帧识别闪烁或 nav_busy 抖动交还 Patrol 后马上回到 Combat 时，
        出招动画/前摇仍在，不能误判为硬直已结束而立刻再次出招。
        """
        self._locked_track_id = None
        self._lock_until = 0.0
        self._chase_until = 0.0
        self._chase_track_id = 0
        self._chase_hold_until = 0.0
        self._aoe_until = 0.0
        self._turn_started_at = 0.0
        self._aoe_turn_started_at = 0.0
        # 瞬移确认窗属瞬态清掉；瞬移冷却按物理冷却保留（与技能冷却一致）。
        self._clear_teleport_active()
        # 聚怪走位瞬态清掉，但保留失败冷却 _cluster_abort_until 防抖。
        self._clear_cluster_transient()
        # 交还 Patrol 后不再跨掌权周期盲续放（伤害记忆保留，短时重新接战仍可累计）。
        self._clear_blind()
        self._guard_focus = None
        self._last_target_seen_at = float("-inf")
        self.last_decision = None

    # ---- 每帧决策 -------------------------------------------------------

    def update(self, world: WorldState, now: float, dt: float = 0.0) -> CombatDecision:
        """返回本帧是否掌权、以及要提交的键位（可能为空键=只锁不按）。"""
        # 每帧重新判定贴边拒战标记：仅当本帧 _targets 真的因安全边距清空才刷新时刻。
        self._edge_guard_hit = False
        # 前摇锁到期即清零，避免只读属性 cast_locked 在首次出招后永远为 True。
        if self._cast_lock_until > 0.0 and now >= self._cast_lock_until:
            self._cast_lock_until = 0.0
        # 0.5) 法师瞬移按压/位移确认窗：期间保持掌权，不重复连按也不被其它动作打断。
        tp_wait = self._tick_teleport_confirm(world, now)
        if tp_wait is not None:
            return tp_wait
        # 1) 站姿门禁：空中 / 挂绳 / 起跳瞬间一律不出招。
        if not self._grounded(world):
            self._clear_target()
            return self._decision(False, None, "not_grounded")

        targets = self._targets(world)
        if self._edge_guard_hit:
            self._edge_guard_blocked_at = float(now)
        if any(self._alive_target_clue(target) for target in targets):
            # 只认真实存活线索；dying/dead/过期/漏检超限框不得刷新目标时间与评估窗。
            self._last_target_seen_at = float(now)
            self._teleport_eval_empty_since = 0.0

        # 2) CAST_LOCK：前摇期间只锁朝向，不提交移动键。
        # 注意必须先于“无目标交还”判断：群体治愈命中后怪会闪白/受击帧短暂漏检，
        # 若前摇内因 targets 为空直接交还 Patrol，角色会只打一两下就离开平台。
        if self._in_cast_lock(now):
            target = self._locked_or_best(targets) if targets else None
            if target is not None and not self._facing_mismatch(target):
                self._lock_facing(target, now)
            return self._decision(
                True,
                None,
                "cast_lock",
                target=target,
                skill=self._last_skill,
                cast_locked=True,
            )
        if self._edge_guard_hit:
            # 贴边击退安全边距整轮拒战：显式交还 Patrol 走离边缘，不能进入
            # hold_attack_empty / flash_hold_active / teleport_eval 原地罚站
            # （Combat 不会出手，Patrol 又在等同平台清怪 → 实机 P5 右端卡 5~7s）。
            # 只有硬性前摇锁 cast_lock 允许压过本分支（动画不可打断）。
            self._clear_target()
            return self._decision(False, None, "edge_guard_blocked")
        if self._potion_hold:
            # 安全层吃药窗口：不开始新技能，避免药键与技能键同帧竞争导致被游戏吞掉。
            return self._decision(True, None, "potion_hold")
        if self._blind_enabled:
            blind = self._try_blind_recast(world, targets, now)
            if blind is not None:
                return blind

        if not targets:
            # 没有任何融合目标：在 hold-attack 宽限内继续掌权原地等受击闪白恢复。
            if self._in_hold_attack(now) or self._flash_hold_active(world, now):
                return self._decision(True, None, "hold_attack_empty")
            if self._in_teleport_eval(now):
                # 瞬移按键刚结束：给感知/目标位置一个短期有效出招评估窗；
                # 若连续确认无目标且无闪白漏检线索，允许提前退出评估窗交还 Patrol。
                if self._teleport_eval_confirmed_empty(now):
                    self._end_teleport_eval()
                else:
                    return self._decision(True, None, "teleport_eval")
            self._clear_target()
            return self._decision(False, None, "no_target")

        # 3) 选技（含冷却与框内目标数校验）。技能框垂直范围已按实机校准
        #    （上方只到 reach_y_up=120，上方相邻层的 dy≈155 不入框；下方相邻层
        #    dy≈-95 可命中），因此不再用「同层目标存在」粗筛，避免被远处同层怪
        #    误导而对不可命中的上层怪反复空放。
        choice = self._select_skill(targets, now)
        aoe_stand: AoeStand | None = None
        if choice is not None and not choice.acts_as_aoe and self._guard_focus is None:
            # 闪白漏检辅助：框内其实有 ≥aoe_min_targets 只（其中部分刚受击闪白不可攻击）时
            # 直接改选群攻，避免被漏检误导切单体/漏怪。
            if self._flash_assist_enabled:
                assisted = self._flash_assisted_aoe_choice(targets, now)
                if assisted is not None:
                    choice = assisted
        if choice is not None and not choice.acts_as_aoe:
            # 单群配合（可控开关）：单体(SINGLE_ONLY, 如 reach=280 魔法双击)可出招，
            # 但附近存在有效怪簇且 AoE 可用/未达门槛时，允许优先走位聚怪；AoE 不可用/
            # 冷却/无簇/冷却期则由 _cluster_lure 返回 None，继续回退原单体/站位流程。
            # 守卫高优击杀时不做常规聚怪，直接围绕守卫目标选技/走位。
            if self._cluster_params.enabled and not self._nav_rooted and self._guard_focus is None:
                if self._cluster_params.prefer_over_single:
                    cluster_override = self._cluster_lure(world, targets, now)
                    if cluster_override is not None:
                        return cluster_override
                else:
                    self._cluster_diag_reason = "single_override"
            # 单体/群攻配合：只有 1 只进框时不要立刻单体，先检查是否能通过
            # 走位或聚怪让群攻覆盖 >= aoe_min_targets 只（典型：旁边还有可被群攻覆盖的怪）。
            preferred = self._prefer_aoe_position(world, targets, now)
            if preferred is not None:
                pref_decision, pref_choice, pref_stand = preferred
                if pref_decision is not None:
                    return pref_decision
                if pref_choice is not None:
                    choice = pref_choice
                    aoe_stand = pref_stand
            if (
                self._traveling
                and choice is not None
                and not self._travel_allows(choice)
                and not self._in_teleport_eval(now)
                and self._guard_focus is None
            ):
                # 移动途中配置为不停步时：交还 Patrol 继续沿路线推进。
                return self._decision(False, None, "out_of_range")
        if choice is None:
            # 刚出招且按估算仍有存活目标（闪白漏检中）：原地等待恢复，不移动也不交还 Patrol。
            # 注意必须先于 traveling 早退：多数战斗发生在移动途中（Navigator 仍在 EXEC），
            # 若先判 traveling 会直接把刚打完/闪白中的怪交给 Patrol 走掉。
            if self._flash_hold_active(world, now):
                return self._decision(True, None, "hold_attack")
            # 瞬移落地后的短期评估窗内继续走常规评估（追怪/微调/出招），不提前交还；
            # 窗口结束后仍移动途中才按 traveling 策略退出；守卫焦点期间永不早退。
            traveling_exit = (
                self._traveling
                and not self._in_teleport_eval(now)
                and self._guard_focus is None
            )
            if traveling_exit and self._in_hold_attack(now):
                # 移动途中刚出招后的 hold-attack 宽限/补刀窗口同样不得被截断（保留原地续打）。
                return self._decision(True, None, "hold_attack")
            # 3.2) 同平台一维聚怪定位：原地无达标技能时，先走位到怪堆中心等待聚拢。
            # 行进途中不再被 traveling 早退一刀切屏蔽：只要非导航锁定（关键发射阶段由
            # runtime 注入 _nav_rooted）且预算/冷却/平台边界允许，同样允许聚怪。
            cluster = self._cluster_lure(world, targets, now)
            if cluster is not None:
                return cluster
            if traveling_exit and self._travel_allow_single and not self._nav_rooted:
                # 移动途中允许为同平台有效目标短追（含纯群攻 aoe_min_targets==1），
                # 不得因聚怪返回 None 就直接交还 Navigator；nav_rooted 关键发射窗仍禁止。
                chase = self._chase(world, targets, now)
                if chase is not None:
                    return chase
            if traveling_exit:
                # 聚怪不可用/冷却/无合格簇：移动途中不追怪/不 AoE 微调，交还 Patrol 推进。
                self._clear_target()
                return self._decision(False, None, "out_of_range")
            # 3.2b) 聚怪刚进入冷却（settle 到期/预算耗尽/放弃）时，同一波未出手期间
            #       不再立刻接力 AoE 走位，避免「聚怪 1.2s + AoE 走位 0.6s」串行空走；
            #       直接回退追怪或交还 Patrol 正常推进。
            cluster_abort_locking = (
                self._cluster_params.enabled and now < self._cluster_abort_until
            )
            if cluster_abort_locking:
                self._aoe_until = 0.0
            else:
                # 3.5) AoE 聚怪走位：原地因目标数不足被过滤时，若挪到扫描出的最优站位
                #      能达到 aoe_min_targets，先走位再出招（不再依赖 select 原地先达标）。
                for pending in self._aoe_pending_choices(targets, now):
                    reposition, _ = self._reposition_for_aoe(world, targets, pending, now)
                    if reposition is not None:
                        return reposition
                self._aoe_until = 0.0
            # 4) 框内无目标：先尝试追怪（带预算与冷却），否则 hold-attack 宽限。
            chase = self._chase(world, targets, now)
            if chase is not None:
                return chase
            if self._in_hold_attack(now):
                return self._decision(True, None, "hold_attack")
            if self._in_teleport_eval(now):
                return self._decision(True, None, "teleport_eval")
            self._clear_target()
            return self._decision(False, None, "out_of_range")

        # 5) 群攻技能（aoe_only 或已达门槛的 coexist）：对称框（reach_x == behind_x）
        # 原地已满足 aoe_min_targets 就立刻出招，不再为了多 1~2 只目标持续走位（实机 30%
        # 时间耗在 aoe_reposition）；非对称框仍保留原站位/朝向对齐逻辑。
        skill = choice.skill
        is_aoe = bool(choice.acts_as_aoe)
        symmetric_aoe = (
            is_aoe
            and abs(float(skill.box.reach_x) - float(skill.box.behind_x)) < 1e-6
        )
        if is_aoe and not symmetric_aoe:
            reposition, aoe_stand = self._reposition_for_aoe(world, targets, choice, now)
            if reposition is not None:
                return reposition
        elif is_aoe and symmetric_aoe:
            # 对称 AoE 原地已达标（2+只）通常立刻出招；仅当附近有 3+ 只可群攻目标、
            # 且存在更优站位时，允许在预算/冷却内先短距离聚拢再群攻，提高单次 AoE 击杀数。
            eligible_count = sum(
                1 for t in targets if t.attackable and skill.allows(t)
            )
            if eligible_count >= max(3, int(skill.aoe_min_targets) + 1):
                reposition, aoe_stand = self._reposition_for_aoe(
                    world, targets, choice, now, align_facing=False
                )
                if reposition is not None:
                    return reposition
            else:
                self._aoe_until = 0.0
        elif not is_aoe:
            self._aoe_until = 0.0

        target = self._pick_target(choice, targets, now)
        if target is None:
            self._clear_target()
            return self._decision(False, None, "no_attackable_in_box")

        # 4.5) 先转身再出招：技能只打前方，怪在身后时直接出招就是朝空气挥。
        # AoE 已按最优站位朝向对齐时不再按单目标反向转身，避免把刚转好的
        # 群体朝向又扭回去（非对称框下会丢掉另一侧目标）。
        aligned_facing = (
            aoe_stand is not None
            and aoe_stand.facing in (KEY_LEFT, KEY_RIGHT)
            and self._current_facing(targets) == aoe_stand.facing
        )
        # 对称 AoE（如群体治愈 reach_x == behind_x）前后都能命中，不必为了目标
        # 在背后先转身；只有非对称 AoE 才需要转身对齐朝向。
        if not aligned_facing and not symmetric_aoe:
            turn = self._turn_request(target, now)
            if turn is not None:
                return turn

        # 先落前摇锁再锁朝向：锁定时长要覆盖整个 cast_lock 窗口。
        self._cast_lock_until = now + skill.cast_lock_sec
        if not self._facing_mismatch(target):
            # 只有「确实朝着目标」才锁朝向。锁是告诉 CV「现在朝这边」而不是真的转角色，
            # 对着身后的怪硬锁会把 CV 的朝向判据也带偏（正是「一直空挥不转身」的成因）。
            self._lock_facing(target, now)
        self._last_attack_at = now
        self._last_cast_lock_sec = float(skill.cast_lock_sec)
        # 已出现有效目标并出招：立即终止瞬移落地评估窗，不再白等。
        self._end_teleport_eval()
        self._last_skill = skill.name
        self._cooldowns[skill.name] = now + skill.cooldown_sec
        self._lock_target(target, now)
        self._record_cast_memory(skill, choice.targets, world, now)
        request = KeyRequest(keys=(skill.key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return self._decision(
            True, request, f"cast:{skill.name}", target=target, skill=skill.name
        )

    def _select_skill(
        self, targets: list[MonsterTarget], now: float
    ) -> SkillChoice | None:
        """常规按 SkillBook.select 选技；守卫焦点存在时优先匹配 prefer_skill_mode。"""
        candidates = self._skills.candidates(targets, now, self._cooldowns)
        if not candidates:
            return None
        if self._guard_focus is not None:
            preferred = str(self._guard_focus.get("prefer_skill_mode") or "").strip()
            if preferred in (MODE_SINGLE, MODE_AOE, MODE_COEXIST):
                for choice in candidates:
                    if choice.skill.mode == preferred:
                        return choice
        return candidates[0]

    # ---- 闪白漏检辅助选技 -----------------------------------------------

    def _flash_assisted_aoe_choice(
        self, targets: list[MonsterTarget], now: float
    ) -> SkillChoice | None:
        """单体可选但群攻框内有近期闪白漏检目标时，改选群攻/共存技能。"""
        for skill in self._skills.skills:
            if skill.mode not in (MODE_AOE, MODE_COEXIST):
                continue
            if now < self._cooldowns.get(skill.name, 0.0):
                continue
            inside_attackable: list[MonsterTarget] = []
            flashed = 0
            for target in targets:
                if not skill.allows(target) or not in_skill_box(target, skill.box):
                    continue
                if target.attackable:
                    inside_attackable.append(target)
                elif (
                    target.gate_reason == "extrapolated"
                    and target.obs_age <= self._flash_assist_max_age
                    and target.misses <= self._flash_assist_max_misses
                ):
                    flashed += 1
            if not inside_attackable:
                continue
            if len(inside_attackable) + flashed < skill.aoe_min_targets:
                continue
            return SkillChoice(skill=skill, targets=tuple(inside_attackable))
        return None

    # ---- 盲续放（闪白 / 角色特效遮挡） -----------------------------------

    def _prune_damage(self, now: float) -> None:
        cutoff = now - 4.0
        for tid in [key for key, at in self._damage_at.items() if at < cutoff]:
            self._damage.pop(tid, None)
            self._damage_at.pop(tid, None)

    def _in_teleport_eval(self, now: float) -> bool:
        """瞬移按键结束后的短期出招评估窗是否仍生效。"""
        return float(now) < self._teleport_eval_until

    def _end_teleport_eval(self) -> None:
        """立即结束瞬移落地评估窗（已出招或确认空落点提前交还）。"""
        self._teleport_eval_until = 0.0
        self._teleport_eval_empty_since = 0.0

    def _teleport_eval_confirmed_empty(self, now: float) -> bool:
        """评估窗内连续确认无目标且无闪白线索时返回 True（提前退出，减少无效停顿）。

        首帧只记起点（保持落地当帧短暂评估，不误伤瞬移后一帧感知滞后），
        之后按 ``cast_lock_poll_sec`` 的两倍节拍确认空落点。
        """
        # 只在当前/极短闪白线索窗内保留评估窗；不能拿较长的 _last_target_seen_at
        # 拖住已确认无目标的空落点评估，否则会无谓站桩等待。
        last_seen = float(self._last_target_seen_at)
        clue_window = min(
            float(self._teleport_eval_flash_sec), float(self._flash_assist_max_age)
        )
        if last_seen == last_seen and last_seen > -1e12:
            if (float(now) - last_seen) <= clue_window + 1e-9:
                self._teleport_eval_empty_since = 0.0
                return False
        if self._teleport_eval_empty_since <= 0.0:
            self._teleport_eval_empty_since = float(now)
            return False
        confirm = max(0.0, 2.0 * float(self._p.get("cast_lock_poll_sec", 0.0)))
        return (float(now) - self._teleport_eval_empty_since) >= confirm - 1e-9

    def _flash_hold_active(self, world: WorldState, now: float) -> bool:
        """闪白延长等待是否生效：仅原地、刚出招、且按已配置伤害估算仍有存活目标。

        有效截止时刻与前摇锁并行（``max(cast_lock_sec, flash_hold_sec)``），
        不在前摇结束后再串行叠一段原地空等。
        """
        if self._flash_hold_sec <= 0.0 or not self._blind_ids:
            return False
        if self._flash_hold_until <= 0.0 or now > self._flash_hold_until:
            self._clear_blind()
            return False
        if self._blind_plat is None or world.plat_id != self._blind_plat:
            self._clear_blind()
            return False
        if (
            abs(float(world.wx) - self._blind_x) > self._blind_move_tol
            or abs(float(world.wy) - self._blind_y) > self._blind_move_tol
        ):
            self._clear_blind()
            return False
        return True

    def _record_cast_memory(
        self,
        skill: SkillSpec,
        cast_targets: tuple[MonsterTarget, ...],
        world: WorldState,
        now: float,
    ) -> None:
        """正常出招后记录各目标累计估算伤害，供闪白/遮挡时判断能否盲续放/延长等待。

        未知伤害（未配置 ``skill_damage_pct``）不写入必存活目标：无法判断是否已击杀时
        不能无条件保留全部命中目标，否则每次出招都会无差别原地罚站、拖慢离台与巡逻。
        """
        if not (self._blind_enabled or self._flash_hold_sec > 0.0):
            return
        self._prune_damage(now)
        dmg = float(self._skill_damage_pct.get(skill.name, 0.0))
        detail_known = dmg > 0.0
        survivors: list[int] = []
        for target in cast_targets:
            tid = int(target.track_id)
            if tid <= 0:
                continue
            if detail_known:
                total = self._damage.get(tid, 0.0) + dmg
                self._damage[tid] = total
                self._damage_at[tid] = now
                if total < 100.0:
                    survivors.append(tid)
            # detail_known=False：不把未知是否存活的目标写入 _blind_ids。
        self._blind_ids = tuple(survivors)
        self._blind_skill_name = skill.name if survivors else ""
        self._blind_x = float(world.wx)
        self._blind_y = float(world.wy)
        self._blind_plat = world.plat_id
        self._blind_until = now + self._blind_window
        self._blind_count = 0
        # 闪白等待与前摇锁并行计时：取两者较大值作为绝对截止时刻，绝不串行叠加。
        if survivors and self._flash_hold_sec > 0.0:
            self._flash_hold_until = now + max(skill.cast_lock_sec, self._flash_hold_sec)
        else:
            self._flash_hold_until = 0.0

    def _try_blind_recast(
        self, world: WorldState, targets: list[MonsterTarget], now: float
    ) -> CombatDecision | None:
        """目标因闪白/遮挡短暂不可攻击时，原地续放同一技能直到估算击杀。"""
        if not self._blind_ids:
            return None
        if now > self._blind_until or self._blind_count >= self._blind_max_casts:
            self._clear_blind()
            return None
        if self._blind_plat is None or world.plat_id != self._blind_plat:
            self._clear_blind()
            return None
        if (
            abs(float(world.wx) - self._blind_x) > self._blind_move_tol
            or abs(float(world.wy) - self._blind_y) > self._blind_move_tol
        ):
            self._clear_blind()
            return None
        skill = self._skills.get(self._blind_skill_name)
        if skill is None or now < self._cooldowns.get(skill.name, 0.0):
            return None
        # 技能框内可攻击目标已恢复到不少于预期存活数时交回常规流程（刷新真实目标与伤害记忆）；
        # 若只剩更少目标可见（受击闪白/特效遮挡漏检），继续按原技能盲续放，避免切成单体或停手。
        visible_in_box = 0
        for target in targets:
            if target.attackable and skill.allows(target) and in_skill_box(target, skill.box):
                visible_in_box += 1
        if visible_in_box >= len(self._blind_ids):
            return None
        dmg = float(self._skill_damage_pct.get(skill.name, 0.0))
        if dmg <= 0.0:
            # 没有该技能的伤害估算时不做盲续放（只保留 flash_hold 的等待语义）。
            return None
        survivors: list[int] = []
        for tid in self._blind_ids:
            total = self._damage.get(tid, 0.0) + dmg
            self._damage[tid] = total
            self._damage_at[tid] = now
            if total < 100.0:
                survivors.append(tid)
        self._blind_ids = tuple(survivors)
        self._blind_count += 1
        self._blind_until = now + self._blind_window
        self._cast_lock_until = now + skill.cast_lock_sec
        self._last_attack_at = now
        self._last_cast_lock_sec = float(skill.cast_lock_sec)
        self._end_teleport_eval()
        self._last_skill = skill.name
        self._cooldowns[skill.name] = now + skill.cooldown_sec
        request = KeyRequest(keys=(skill.key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return self._decision(True, request, f"cast:{skill.name}", skill=skill.name)

    # ---- 判定辅助 -------------------------------------------------------

    def _grounded(self, world: WorldState) -> bool:
        """站稳：有平台、不在绳上、垂直速度足够小（排除起跳/下落瞬间）。"""
        if world.plat_id is None:
            return False
        if world.rope_id is not None:
            return False
        return abs(float(world.vy)) <= self._p["stand_max_vy_px"]

    def _alive_target_clue(self, target: MonsterTarget) -> bool:
        """是否构成有效存活目标线索（供 hold_attack / 瞬移空落点评估窗刷新）。"""
        if str(target.state or "live").strip().lower() in ("dying", "dead"):
            return False
        if target.obs_age > self._flash_assist_max_age:
            return False
        if target.misses > self._flash_assist_max_misses:
            return False
        if target.attackable:
            return True
        if target.gate_reason == "extrapolated":
            clue_window = min(self._flash_assist_max_age, self._teleport_eval_flash_sec)
            return target.obs_age <= clue_window + 1e-9
        return False

    def _targets(self, world: WorldState) -> list[MonsterTarget]:
        """索敌不按当前平台横向边界过滤：隔壁/上下层小平台（P13/P14/P15 等）的怪
        只要落在技能判定框（reach_x / behind_x / reach_y_up / reach_y_down）内就允许出招。
        是否真的在框内由 ``SkillBook.select`` 的 ``in_skill_box`` 判定。

        守卫焦点激活时只保留匹配的守卫目标，避免常规怪抢技能/切换锁定。

        贴边接战保护（``edge_knockback_margin_px``）：角色处在平台某侧安全边距
        以内时，只要同层还存在「受击会把角色往近侧台沿推」的怪，本轮整体不接战
        （返回空列表交给 Patrol 先走离边缘）。注意不能只把那只危险怪过滤掉：
        AoE 仍会命中它、它也能主动贴上来碰人——实机 211041400 绳 3 顶落 P3 左沿
        66px 处，目标列表只剩左侧怪被允许，右侧怪被过滤但照样把角色往左推下台。
        """
        all_targets: list[MonsterTarget] = []
        for item in world.monsters or ():
            try:
                all_targets.append(MonsterTarget.from_dict(item))
            except (KeyError, TypeError, ValueError):
                continue
        bounds = self._current_platform_bounds(world)
        if (
            all_targets
            and bounds is not None
            and self._guard_focus is None
            and self.edge_knockback_margin_px > 0.0
        ):
            lo, hi = bounds
            # 安全边距按平台半宽收紧：窄平台站在中间时仍允许接战，避免永远不进攻。
            margin = self._knockback_safe_margin(lo, hi)
            wx = float(world.wx)
            near_left = (wx - lo) < margin
            near_right = (hi - wx) < margin
            if (near_left or near_right) and self._edge_threat_present(
                all_targets, near_left=near_left, near_right=near_right
            ):
                self._edge_guard_hit = True
                return []
        result = all_targets
        focus = self._guard_focus
        if focus is not None:
            key = str(focus.get("guard_key") or "")
            track_id = int(focus.get("track_id", 0) or 0)
            focused: list[MonsterTarget] = []
            for target in result:
                if not target.is_guard:
                    continue
                if key and target.guard_key and target.guard_key != key:
                    continue
                if (
                    track_id > 0
                    and target.track_id > 0
                    and target.track_id != track_id
                ):
                    continue
                focused.append(target)
            return focused
        return result

    def _edge_threat_present(
        self,
        targets: list[MonsterTarget],
        *,
        near_left: bool,
        near_right: bool,
    ) -> bool:
        """是否存在会把角色往近侧台沿推的怪（贴边整轮不接战的判据）。

        - 贴左沿（near_left）：右侧 dx>12 的怪受击会把角色往左推下台；
        - 贴右沿（near_right）：左侧 dx<-12 的怪同理；
        - 与角色重叠 |dx|<=12 的怪推离方向不确定，贴边时同样按威胁处理；
        - 只统计同层附近（追击垂直带略放宽）的怪，避免上下层平台怪误拦；
        - 保留近身一击必杀例外（刺蘑菇）：贴脸秒掉比退让更安全。
        """
        dy_min, dy_max = self._chase_dy_band()
        dy_min -= 15.0
        dy_max += 15.0
        for target in targets:
            if not target.attackable:
                continue
            if not (dy_min <= target.dy <= dy_max):
                continue
            if (
                self.edge_guard_oneshot_max_px > 0.0
                and target.name in self.edge_guard_oneshot_names
                and abs(target.dx) <= self.edge_guard_oneshot_max_px
            ):
                continue
            if abs(target.dx) <= 12.0:
                return True
            if near_left and target.dx > 12.0:
                return True
            if near_right and target.dx < -12.0:
                return True
        return False

    def _knockback_safe_margin(self, lo: float, hi: float) -> float:
        """贴边接战的击退安全边距：配置值按平台半宽收紧。

        ``edge_knockback_margin_px`` 应大于一次接触击退位移（实机 211041400 绳 3
        顶落 P3 左沿仅 62px，被右侧怪碰一下即掉台）。窄平台半宽不足时取半宽，
        这样站在平台中点（wx-lo == half_width）仍可正常接战，不会整张平台挂机。
        """
        configured = max(0.0, float(self.edge_knockback_margin_px))
        if configured <= 0.0:
            return 0.0
        half_width = max(0.0, (float(hi) - float(lo)) * 0.5)
        return min(configured, half_width)

    def edge_guard_blocking(
        self, now: float | None = None, *, max_age_sec: float = 0.4
    ) -> bool:
        """最近一帧是否因贴边击退安全边距整轮拒战（Patrol 据此跳过原地等清怪）。"""
        stamp = float(self._edge_guard_blocked_at)
        if stamp == float("-inf"):
            return False
        if now is None:
            return True
        try:
            return (float(now) - stamp) <= max(0.0, float(max_age_sec)) + 1e-9
        except (TypeError, ValueError):
            return False

    def _current_platform_bounds(self, world: WorldState) -> tuple[float, float] | None:
        provider = self._platform_bounds
        if provider is None or world.plat_id is None:
            return None
        try:
            value = provider(world.plat_id)
        except Exception:
            return None
        if value is None:
            return None
        try:
            lo, hi = value
            return float(lo), float(hi)
        except (TypeError, ValueError):
            return None

    def _in_cast_lock(self, now: float) -> bool:
        return now < self._cast_lock_until

    def _in_hold_attack(self, now: float) -> bool:
        """出招后保持掌权窗口：基础 hold_attack_sec + 前摇锁后最小缓冲（需近期目标线索）。

        - 基础窗口按 ``hold_attack_sec`` 及时交还；
        - 超出基础窗口的 ``cast_lock + post_lock`` 延长段必须确有近期真实存活/
          闪白漏检线索，空平台无目标时不再额外等待 post_lock。
        """
        last_attack = float(self._last_attack_at)
        if last_attack != last_attack or last_attack < -1e12:
            return False
        base_sec = max(0.0, float(self._p["hold_attack_sec"]))
        cast_lock_sec = max(0.0, float(self._last_cast_lock_sec))
        elapsed = float(now) - last_attack
        has_clue = self._recent_hold_clue(now)
        if not has_clue:
            # 无近期存活/闪白线索：前摇硬锁本身由 _in_cast_lock 保证；
            # 锁结束后不再无条件拖满 hold_attack_sec，立即交还 Patrol 继续路线。
            return elapsed <= min(base_sec, cast_lock_sec) + 1e-9
        if elapsed <= base_sec + 1e-9:
            return True
        if cast_lock_sec <= 0.0:
            return False
        extended_sec = max(
            base_sec,
            cast_lock_sec + float(self._hold_post_lock_sec),
        )
        return elapsed <= extended_sec + 1e-9

    def _recent_hold_clue(self, now: float) -> bool:
        """是否存在近期真实存活/闪白漏检线索（用于 post_lock 延长门禁）。"""
        last_seen = float(self._last_target_seen_at)
        if last_seen != last_seen or last_seen < -1e12:
            return False
        base_sec = max(0.0, float(self._p.get("hold_attack_sec", 0.0)))
        clue_window = max(
            float(self._p.get("cast_lock_poll_sec", 0.0)) * 2.0,
            float(self._teleport_eval_flash_sec),
        )
        clue_window = min(base_sec, max(0.0, clue_window))
        return (float(now) - last_seen) <= clue_window + 1e-9

    def _facing_mismatch(self, target: MonsterTarget) -> bool:
        """目标是否在角色「背后」（水平方向与当前朝向相反，且超出转身死区）。

        朝向未知（center/unknown）时不做判断：此时无法安全转身，交给技能框兜底。
        """
        facing = target.facing
        if facing not in ("left", "right"):
            return False
        if abs(target.dx) < self._p["turn_deadband_px"]:
            return False
        return (target.dx > 0) != (facing == "right")

    def _turn_request(self, target: MonsterTarget, now: float) -> CombatDecision | None:
        """出招前先转身：按方向键把角色转向目标，转过来才允许出招。

        为什么不能只靠 ``lock_facing_during_attack``：那个锁只是告诉 CV「现在朝这边」，
        并不会真的转角色；一旦对着身后的怪出招，锁还会把 CV 的朝向判据一起带偏，
        于是下一帧仍判「朝前」，形成「永远朝一个方向空挥、怪就在身后也不转身」。

        转身失败（多半是攻击后摇里方向键无效）时**绝不继续出招**：这一轮放弃并让出
        控制权 ``turn_block_sec``，走位本身会把角色转过去，比朝空气挥强得多。
        """
        if not self._facing_mismatch(target):
            self._turn_started_at = 0.0
            return None
        if now < self._turn_block_until:
            return self._decision(False, None, "turn_blocked", target=target)
        if self._turn_started_at <= 0.0:
            self._turn_started_at = now
        elif now - self._turn_started_at > self._p["turn_max_sec"]:
            self._turn_started_at = 0.0
            self._turn_block_until = now + self._p["turn_block_sec"]
            return self._decision(False, None, "turn_blocked", target=target)
        key = KEY_RIGHT if target.dx > 0 else KEY_LEFT
        request = KeyRequest(keys=(key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return self._decision(True, request, f"turn_{key}", target=target)

    def _locked_or_best(self, targets: list[MonsterTarget]) -> MonsterTarget | None:
        attackable = [t for t in targets if t.attackable]
        if not attackable:
            return None
        if self._locked_track_id is not None:
            for target in attackable:
                if target.track_id == self._locked_track_id:
                    return target
        return max(attackable, key=lambda t: (t.score, -t.distance))

    def _pick_target(
        self, choice: SkillChoice, targets: list[MonsterTarget], now: float
    ) -> MonsterTarget | None:
        """优先用锁定目标（仍需在框内且可攻击），否则挑分最高/最近的。"""
        inside = choice.targets
        if self._locked_track_id is not None and now < self._lock_until:
            for target in inside:
                if target.track_id == self._locked_track_id:
                    return target
        if not inside:
            return None
        return max(inside, key=lambda t: (t.score, -t.distance))

    def _lock_target(self, target: MonsterTarget, now: float) -> None:
        if target.track_id <= 0:
            # 没有 MOT id（未启用追踪）时退化为按帧选择，不做锁定保持。
            self._locked_track_id = None
            self._lock_until = 0.0
            return
        if target.track_id != self._locked_track_id:
            self._locked_track_id = target.track_id
            self._lock_until = now + self._p["lock_hold_sec"]

    def _clear_target(self) -> None:
        self._locked_track_id = None
        self._lock_until = 0.0
        self._aoe_until = 0.0
        self._aoe_turn_started_at = 0.0

    def _lock_facing(self, target: MonsterTarget | None, now: float) -> None:
        """技能前摇锁朝向：交给 CV 适配层，缺失时静默跳过（不影响出招）。"""
        if self._face_lock is None or target is None:
            return
        facing = "right" if target.dx > 0 else ("left" if target.dx < 0 else None)
        if facing is None:
            return
        try:
            self._face_lock(facing, max(0.0, self._cast_lock_until - now) or self._p["cast_lock_poll_sec"])
        except Exception:
            # 锁朝向失败绝不能阻断出招（CV 层可降级）。
            pass

    # ---- 追怪 / AoE 走位 -------------------------------------------------

    def _chase(self, world: WorldState, targets: list[MonsterTarget], now: float) -> CombatDecision | None:
        """框内无目标但在追击范围内：朝最近目标走（带预算与冷却）。

        两条硬约束（都是实机日志暴露的问题）：
        1. **垂直过滤**：只追当前层能打到的怪。日志里出现过 ``dy=268`` 的楼上花蘑菇，
           追它只会一直往墙/平台边缘走；上下容差直接用技能的 ``reach_y_up/down`` + 余量。
        2. **方向粘滞**：默认每帧重选最近怪，左右两边各有一只时会左右抽。这里对同一只
           目标保持 ``chase_hold_sec``，期间不换目标、不翻方向。
        """
        if self._nav_rooted and self._guard_focus is None:
            return None
        # 没有可用单体/共存回退技能时（纯群攻流派）默认不追击零散单怪：追过去也只能原地站桩/
        # 空耗时间，交给 Patrol 继续移动到下一个 ≥aoe_min_targets 的怪簇更高效。
        # 例外：群攻 aoe_min_targets==1 且冷却就绪时单怪也能一击命中，框外几十像素值得短追；
        # 守卫焦点必须追击，不能被流派限制拦下。
        if (
            self._guard_focus is None
            and not any(
                skill.mode in (MODE_SINGLE, MODE_COEXIST) for skill in self._skills.skills
            )
            and not self._has_ready_single_target_aoe(now)
        ):
            return None
        if now < self._chase_abort_until:
            return None
        dy_min, dy_max = self._chase_dy_band()
        bounds = self._current_platform_bounds(world)
        attackable = []
        for t in targets:
            if not t.attackable or not (dy_min <= t.dy <= dy_max):
                continue
            # 追怪仍限制在当前平台范围内：跨平台怪只允许原地框内输出，不能追过去（会走空/掉台）。
            if bounds is not None:
                lo, hi = bounds
                world_x = float(world.wx) + t.dx
                if world_x < lo - 24.0 or world_x > hi + 24.0:
                    continue
            attackable.append(t)
        if not attackable:
            self._chase_track_id = 0
            return None
        chosen = None
        if self._chase_track_id > 0 and now < self._chase_hold_until:
            chosen = next((t for t in attackable if t.track_id == self._chase_track_id), None)
        if chosen is None:
            chosen = min(attackable, key=lambda t: t.distance)
            self._chase_track_id = chosen.track_id
            self._chase_hold_until = now + self._p["chase_hold_sec"]
        chase_limit = float(self._p["chase_range_px"])
        if not self._traveling:
            # 驻点清怪（Patrol 原地等待清怪时）：同平台范围已由 bounds 限制，
            # 允许追击比行进途中更远的目标，避免 320px 外的残怪导致原地空等
            # 3.5s 后被迫离台。
            chase_limit = max(
                chase_limit,
                float(self._p.get("stationary_chase_range_px", chase_limit) or chase_limit),
            )
        if chosen.distance > chase_limit:
            return None
        if self._chase_until <= 0.0:
            self._chase_until = now + self._p["chase_budget_sec"]
        if now > self._chase_until:
            # 预算耗尽：放弃追击并进入冷却，避免贴着空气墙来回抽搐。
            self._chase_until = 0.0
            self._chase_track_id = 0
            self._chase_abort_until = now + self._p["chase_abort_cooldown_sec"]
            return self._decision(False, None, "chase_budget_exhausted")
        if abs(chosen.dx) < self._p["turn_deadband_px"]:
            # 正上方/正下方（水平偏移在死区内）：不硬按某个方向原地蹭，
            # 保持掌权原地等目标移动，由上面的追击预算兜底防永久停摆。
            return self._decision(True, None, "chase_aligned", target=chosen)
        tp = self._teleport_toward(
            world,
            chosen.dx,
            now,
            target=chosen,
            prefer_teleport=True,
            tolerance=float(self._p["turn_deadband_px"]),
        )
        if tp is not None:
            return tp
        key = KEY_RIGHT if chosen.dx > 0 else KEY_LEFT
        request = KeyRequest(keys=(key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return self._decision(True, request, "chase", target=chosen)

    def _has_ready_single_target_aoe(self, now: float) -> bool:
        """纯群攻流派兜底：存在 aoe_min_targets<=1 且冷却就绪的群攻技能。"""
        return any(
            skill.mode == MODE_AOE
            and int(skill.aoe_min_targets) <= 1
            and float(now) >= float(self._cooldowns.get(skill.name, 0.0))
            for skill in self._skills.skills
        )

    def _chase_dy_band(self) -> tuple[float, float]:
        """追击的垂直带 (min, max)；配置优先，未配置时回退旧口径（框 + 24px 余量）。"""
        if "chase_dy_min_px" in self._p and "chase_dy_max_px" in self._p:
            return self._p["chase_dy_min_px"], self._p["chase_dy_max_px"]
        box = self.reach_box()
        limit = 96.0 if not box else max(float(box["up"]), float(box["down"])) + 24.0
        return -limit, limit

    def _aoe_pending_choices(
        self, targets: list[MonsterTarget], now: float
    ) -> list[SkillChoice]:
        """原地选不出群攻时，列出可尝试聚怪走位的群攻/共存技能候选。

        只收因 ``aoe_min_targets`` 门槛被过滤、且冷却已就绪的技能；当前框内
        已达标的不收（那是 ``select()`` 的正常路径）。
        """
        pending: list[SkillChoice] = []
        for skill in self._skills.skills:
            if skill.mode not in (MODE_AOE, MODE_COEXIST):
                continue
            if now < self._cooldowns.get(skill.name, 0.0):
                continue
            inside = tuple(
                target
                for target in targets
                if target.attackable
                and skill.allows(target)
                and in_skill_box(target, skill.box)
            )
            if len(inside) >= skill.aoe_min_targets:
                continue
            pending.append(SkillChoice(skill=skill, targets=inside))
        return pending

    def _aoe_turn_request(
        self,
        targets: list[MonsterTarget],
        choice: SkillChoice,
        stand: AoeStand,
        now: float,
    ) -> CombatDecision | None:
        """到达 AoE 最优站位但朝向不对：先发转身方向键再出招。

        与 ``_turn_request`` 共用转身超时/封禁计时（转不动时封禁并让权），
        避免朝反方向空放技能或原地反复按方向键。朝向未知时不猜朝向硬转。
        """
        desired = stand.facing
        if desired not in (KEY_LEFT, KEY_RIGHT):
            self._aoe_turn_started_at = 0.0
            return None
        current = self._current_facing(targets)
        if current not in (KEY_LEFT, KEY_RIGHT):
            self._aoe_turn_started_at = 0.0
            return None
        if current == desired:
            self._aoe_turn_started_at = 0.0
            return None
        if now < self._turn_block_until:
            return None
        if self._aoe_turn_started_at <= 0.0:
            self._aoe_turn_started_at = now
        elif now - self._aoe_turn_started_at > self._p["turn_max_sec"]:
            self._aoe_turn_started_at = 0.0
            self._turn_block_until = now + self._p["turn_block_sec"]
            return None
        request = KeyRequest(keys=(desired,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return self._decision(
            True,
            request,
            f"aoe_turn_{desired}",
            skill=choice.skill.name,
            aoe_stand_x=stand.x,
        )

    def _current_facing(self, targets: list[MonsterTarget]) -> str:
        """当前角色朝向（取任一可攻击目标携带的朝向；未知返回 unknown）。"""
        for target in targets:
            if target.attackable and target.facing in ("left", "right"):
                return target.facing
        return "unknown"

    def _reposition_for_aoe(
        self,
        world: WorldState,
        targets: list[MonsterTarget],
        choice: SkillChoice,
        now: float,
        *,
        align_facing: bool = True,
    ) -> tuple[CombatDecision | None, AoeStand | None]:
        """AoE 站位不足时先走位：扫描最优站位，朝它移动一帧；到站后对齐朝向。

        与 ``_chase()`` 对称的预算与冷却兜底：``best_aoe_stand()`` 可能给出当前
        平台不可达的站位（受同高隔壁平台或空气墙影响），不能一直顶着平台边缘空走。
        扫描范围同时受当前平台边界钳位；预算耗尽后进入 ``aoe_reposition_cooldown_sec``
        冷却，冷却期内跳过 AoE 走位微调，回退为原地正常出手/常规决策。

        返回 ``(decision, stand)``：decision 非空表示本帧已产出走位/转身动作；
        为 None 时 stand 可能仍非空（已到站/已最优），供调用方判断朝向是否对齐。
        """
        if self._nav_rooted:
            return None, None
        if now < self._aoe_abort_until:
            self._aoe_until = 0.0
            return None, None
        player_cx = _player_cx(targets)
        if player_cx is None:
            self._aoe_until = 0.0
            return None, None
        eligible = [t for t in targets if choice.skill.allows(t)]
        bounds = self._current_platform_bounds(world)
        x_min = x_max = None
        if bounds is not None:
            lo, hi = bounds
            wx = float(world.wx)
            # 平台边界是世界坐标，扫描线在主画面坐标上进行，按角色当前偏移换算。
            # 刚切图/wx 尚未同步时 wx 可能落在当前平台范围外：放弃钳位退回无边界
            # 扫描，避免拿错位的边界把全部候选站位钳掉（滚动镜头大图尤其要防）。
            if math.isfinite(wx) and math.isfinite(player_cx) and lo <= wx <= hi:
                offset = player_cx - wx
                # 与 world/targeting.py::_cluster_stand() 同口径的安全边距钳位：
                # 防止走位贴到平台边缘后被怪击退掉台；平台窄于两侧边距时退回中点。
                # 同时叠加贴边击退安全边距（edge_knockback_margin_px），避免在关闭
                # 聚怪/仅跑 aoe_reposition 时把角色往台沿引；两套走位共用同一安全边界。
                margin = max(
                    0.0, float(getattr(self._cluster_params, "edge_margin_px", 0.0) or 0.0)
                )
                margin = max(margin, self._knockback_safe_margin(lo, hi))
                if hi - lo < 2.0 * margin:
                    mid = (lo + hi) / 2.0
                    safe_lo = safe_hi = mid
                else:
                    safe_lo = lo + margin
                    safe_hi = hi - margin
                x_min = safe_lo + offset
                x_max = safe_hi + offset
        stand = best_aoe_stand(
            eligible,
            choice.skill.box,
            player_cx,
            step_px=self._p["aoe_scan_step_px"],
            radius_px=self._p["aoe_scan_radius_px"],
            x_min=x_min,
            x_max=x_max,
        )
        if self._cluster_lure_switch_guard_active(world, targets, now, stand_x=stand.x):
            # 刚进入聚怪走位且目标/距离未发生实质变化（仅 track_id 抖动或最优站位
            # 变化小于阈值）：短窗内不要切去 AoE 走位，避免两套走位来回拉扯。
            return None, None
        required = max(1, choice.skill.aoe_min_targets)
        if stand.count <= len(choice.targets) or stand.count < required:
            self._aoe_until = 0.0
            self._aoe_turn_started_at = 0.0
            return None, stand  # 当前站位已是最优 / 挪位也达不到门槛，走常规决策
        delta = stand.x - player_cx
        arrived = abs(delta) < self._p["aoe_scan_step_px"]
        # 到站（或 AoE 正在转身）：朝向与最优站位朝向不一致时，先发转身键再出招。
        # AoE 转身计时独立于单目标转身计时，避免单目标转身未结束就误进 AoE 转身。
        # 转身过程中按方向键可能带来少量位移，期间不回头重新走位，避免走-转震荡。
        if arrived or self._aoe_turn_started_at > 0.0:
            if align_facing:
                turn = self._aoe_turn_request(targets, choice, stand, now)
                if turn is not None:
                    return turn, stand
            if arrived:
                self._aoe_until = 0.0
                self._aoe_turn_started_at = 0.0
                return None, stand
        if self._aoe_until <= 0.0:
            self._aoe_until = now + self._p["aoe_reposition_budget_sec"]
        if now > self._aoe_until:
            if self._teleport_active or self._in_teleport_eval(now):
                # 瞬移执行 / 落地评估窗内不判定 AoE 走位预算耗尽，避免把聚怪拉入失败冷却。
                return None, stand
            # 预算耗尽：放弃本次 AoE 走位并进入自身冷却，本帧回退为原地正常出手/决策。
            # 不再把聚怪拉进完整 lure_cooldown_sec 强连坐；聚怪有自己的预算/冷却，
            # 避免 AoE 走位失败后整段时间聚怪完全无法触发。
            self._aoe_until = 0.0
            self._aoe_abort_until = now + self._p["aoe_reposition_cooldown_sec"]
            return None, stand
        tp = self._teleport_toward(
            world,
            delta,
            now,
            skill=choice.skill.name,
            aoe_stand_x=stand.x,
            prefer_teleport=True,
            tolerance=max(1.0, float(self._p["aoe_scan_step_px"])),
            targets=targets,
            min_targets=required,
        )
        if tp is not None:
            return tp, stand
        max_walk = float(self._p.get("aoe_reposition_max_walk_px", float("inf")))
        if abs(delta) > max_walk + 1e-9:
            # 远距离走位太慢且瞬移当前不可用：直接放弃本次 AoE 走位并进入冷却，
            # 先按原地可达技能出手/交给追怪，避免在平台上长距离空走。
            self._aoe_until = 0.0
            self._aoe_abort_until = now + self._p["aoe_reposition_cooldown_sec"]
            return None, None
        key = KEY_RIGHT if delta > 0 else KEY_LEFT
        request = KeyRequest(keys=(key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return (
            self._decision(
                True, request, "aoe_reposition", skill=choice.skill.name, aoe_stand_x=stand.x
            ),
            stand,
        )

    # ---- 法师瞬移（打怪位移加速） ---------------------------------------

    def _clear_teleport_active(self) -> None:
        self._teleport_active = False
        self._teleport_phase = ""
        self._teleport_pre_until = 0.0
        self._teleport_until = 0.0
        self._teleport_confirm_until = 0.0
        self._teleport_press_sec = 0.0
        self._teleport_x0 = 0.0
        self._teleport_dir = 0
        self._teleport_pause_started_at = 0.0
        self._teleport_eval_until = 0.0
        self._teleport_eval_empty_since = 0.0

    def _extend_action_budgets(self, delta: float) -> None:
        """把瞬移执行/落地评估占用的时间顺延回进行中的走位预算。"""
        if delta <= 0.0:
            return
        for attr in ("_aoe_until", "_cluster_until", "_chase_until"):
            current = float(getattr(self, attr, 0.0) or 0.0)
            if current > 0.0:
                setattr(self, attr, current + float(delta))

    def _teleport_toward(
        self,
        world: WorldState,
        dx: float,
        now: float,
        *,
        target: MonsterTarget | None = None,
        skill: str = "",
        aoe_stand_x: float | None = None,
        prefer_teleport: bool = False,
        tolerance: float = 0.0,
        targets: list[MonsterTarget] | None = None,
        min_targets: int = 0,
        cluster_lure: bool = False,
    ) -> CombatDecision | None:
        """追怪 / AoE 走位距离足够远时，用一次同平台水平瞬移替代逐帧走路。

        触发判定统一走 ``motion.teleport_policy.horizontal_teleport_direction``：
        - 普通追击：``|dx| > walk_min_dist_px``（默认 2 × 瞬移距离）；
        - 聚怪/AoE（``prefer_teleport=True``）：放宽到
          ``horizontal_dist_px + max(walk_prefer_margin_px, tolerance)``，
          且预测落点不得越过目标超过 ``tolerance``。
        发起前还会校验落点处目标（或目标簇）仍处于技能射程/追击可达预期内，
        不可收益的瞬移直接返回 None 回退走路，避免「瞬移后立刻 out_of_range 交还」。
        """
        self._teleport_diag_reason = "ok"
        if self._nav_rooted:
            self._teleport_diag_reason = "nav_rooted"
            return None
        cfg = self._teleport_cfg
        if not cfg or not self._teleport_enabled:
            self._teleport_diag_reason = "disabled"
            return None
        if not self._teleport_available:
            self._teleport_diag_reason = "unavailable"
            return None
        if now < self._teleport_cooldown_until:
            self._teleport_diag_reason = "cooldown"
            return None
        # 攻击后摇动画期间按键会被游戏吞掉：直接回退常规走位，白放瞬移只会干等确认窗。
        if now < self._last_attack_at + self.attack_recovery_sec:
            self._teleport_diag_reason = "recovery"
            return None
        bounds = self._current_platform_bounds(world)
        if bounds is None:
            self._teleport_diag_reason = "bounds"
            return None
        wx = float(world.wx)
        lo, hi = bounds
        if not (lo <= wx <= hi):
            self._teleport_diag_reason = "bounds"
            return None
        raw_eff = float(getattr(world, "eff_x", wx))
        cur_x = raw_eff if math.isfinite(raw_eff) else wx
        direction = horizontal_teleport_direction(
            cfg,
            current_x=cur_x,
            remaining=float(dx),
            bounds=bounds,
            tolerance=float(tolerance),
            prefer=bool(prefer_teleport),
            speed_scale=1.0,
        )
        if direction == 0:
            dist_cfg = float(cfg.get("horizontal_dist_px", 0.0) or 0.0)
            edge_margin = float(cfg.get("walk_edge_margin_px", 0.0) or 0.0)
            sign_dx = 1 if float(dx) > 0 else (-1 if float(dx) < 0 else 0)
            predicted = cur_x + sign_dx * dist_cfg
            if (
                sign_dx == 0
                or predicted < lo + edge_margin - 1e-9
                or predicted > hi - edge_margin + 1e-9
            ):
                self._teleport_diag_reason = "bounds"
            else:
                self._teleport_diag_reason = "distance"
            return None
        distance = float(cfg["horizontal_dist_px"])
        if not self._teleport_landing_worthwhile(
            direction,
            distance,
            target=target,
            skill_name=skill,
            targets=targets,
            min_targets=min_targets,
            cluster_lure=cluster_lure,
        ):
            self._teleport_diag_reason = "landing_low_value"
            return None
        if self._teleport_landing_safe is not None:
            # 与 horizontal_teleport_direction() 同一坐标基准：用已校验有限值的 eff_x（cur_x）。
            land_x = cur_x + direction * distance
            try:
                if not bool(self._teleport_landing_safe(int(world.plat_id), land_x)):
                    self._teleport_diag_reason = "landing_unsafe"
                    return None
            except Exception:
                self._teleport_diag_reason = "landing_unsafe"
                return None
        key = KEY_RIGHT if direction > 0 else KEY_LEFT
        pre = direction_pre_hold_sec(cfg, vertical=False)
        press = sample_press_sec(cfg)
        self._teleport_active = True
        self._teleport_phase = "pre" if pre > 1e-9 else "press"
        self._teleport_dir = direction
        self._teleport_x0 = wx
        self._teleport_pre_until = now + pre
        self._teleport_until = now + pre + press
        self._teleport_press_sec = press
        self._teleport_confirm_until = 0.0
        self._teleport_pause_started_at = float(now)
        self._last_teleport_at = now
        self._last_teleport_direction = "right" if direction > 0 else "left"
        guard_sec = float(cfg.get("guard_sec", 0.0))
        self._teleport_guard_until = max(
            self._teleport_guard_until, now + pre + press + guard_sec
        )
        if self._teleport_phase == "press":
            self._teleport_cooldown_until = now + sample_cooldown_sec(cfg)
            request = KeyRequest(
                keys=(key, str(cfg["key"])), priority=COMBAT, ttl=self._p["key_ttl_sec"]
            )
            return self._decision(
                True,
                request,
                "combat:teleport",
                target=target,
                skill=skill,
                aoe_stand_x=aoe_stand_x,
            )
        request = KeyRequest(keys=(key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        return self._decision(
            True,
            request,
            "combat:teleport_pre",
            target=target,
            skill=skill,
            aoe_stand_x=aoe_stand_x,
        )

    def _teleport_landing_worthwhile(
        self,
        direction: int,
        distance: float,
        *,
        target: MonsterTarget | None = None,
        skill_name: str = "",
        targets: list[MonsterTarget] | None = None,
        min_targets: int = 0,
        cluster_lure: bool = False,
    ) -> bool:
        """校验瞬移落点是否值得发起：目标/目标簇在落点附近仍处于射程或可达预期内。

        预测落点会先扣除 ``teleport_landing_margin_px`` 的保守余量（覆盖方向前置/按压
        期间的位移抖动与安全边距），并按 ``spec.allows(item)`` 只统计该技能真正可作用
        的目标，避免对无效目标或无收益落点发起瞬移。
        - 追击目标：落点后必须更靠近目标，且目标落入任一技能框或仍在追击可达范围内；
        - AoE/聚怪：按保守落点重算技能框内有效可攻击目标数，必须达到所需门槛。
        """
        margin = max(0.0, float(getattr(self, "_teleport_landing_margin_px", 0.0) or 0.0))
        advance = max(0.0, float(distance) - margin)
        if target is not None:
            try:
                old_dx = float(target.dx)
                dy = float(target.dy)
                facing = str(target.facing)
            except (TypeError, ValueError):
                return True
            new_dx = old_dx - float(direction) * advance
            if abs(new_dx) >= abs(old_dx) - 1e-6:
                return False
            for spec in self._skills.skills:
                if spec.allows(target) and _offset_in_box(spec.box, new_dx, dy, facing):
                    return True
            chase_range = float(self._p.get("chase_range_px", 0.0) or 0.0)
            # new_dx 已按扣过 margin 的保守落点计算，这里不得再重复扣 margin，
            # 否则目标明明在 chase_range 内仍会被误判 landing_low_value。
            return chase_range > 0.0 and abs(new_dx) <= chase_range + 1e-6
        spec = self._skills.get(skill_name) if skill_name else None
        if spec is None or not targets:
            return True
        player_cx = _player_cx(targets)
        if player_cx is None:
            return True
        required = int(min_targets)
        if required <= 0:
            required = (
                max(1, int(spec.aoe_min_targets))
                if spec.mode in (MODE_AOE, MODE_COEXIST)
                else 1
            )
        # 收益门槛：落点必须比当前站位多命中至少 min_gain 个有效目标（默认 +1），
        # 避免「瞬移到落点后命中数不增反降/持平」白耗蓝量与冷却。
        min_gain = max(1, int(self._p.get("teleport_min_gain_targets", 1)))
        box = spec.box

        def _count_at(center_x: float) -> int:
            total = 0
            for item in targets:
                if not item.attackable or not spec.allows(item):
                    continue
                dy = float(item.dy)
                if dy > box.reach_y_up or dy < -box.reach_y_down:
                    continue
                dx = float(item.cx) - center_x
                right_ok = dx <= box.reach_x and dx >= -box.behind_x
                left_ok = (-dx) <= box.reach_x and (-dx) >= -box.behind_x
                if right_ok or left_ok:
                    total += 1
            return total

        current_count = _count_at(float(player_cx))
        landing_x = float(player_cx) + float(direction) * advance
        count = _count_at(landing_x)
        if count >= required and count >= current_count + min_gain:
            return True
        # 边界：保守落点先扣了 margin，目标可能刚好被挤出技能框；但按实际落点
        # （cur_x + direction * distance）仍有可作用目标处于 chase_range 内时，
        # 瞬移确实在向怪堆靠近且有效命中数有增加，不应仅因保守 margin 放弃。
        chase_range = float(self._p.get("chase_range_px", 0.0) or 0.0)
        if cluster_lure and chase_range > 0.0:
            actual_landing_x = float(player_cx) + float(direction) * float(distance)
            actual_count = _count_at(actual_landing_x)
            if actual_count >= required and actual_count >= current_count + min_gain:
                return True
            if required <= 1 and actual_count > current_count:
                for item in targets:
                    if not item.attackable or not spec.allows(item):
                        continue
                    dy = float(item.dy)
                    if dy > box.reach_y_up or dy < -box.reach_y_down:
                        continue
                    if abs(float(item.cx) - actual_landing_x) <= chase_range + 1e-6:
                        return True
        return False

    def _tick_teleport_confirm(
        self, world: WorldState, now: float
    ) -> CombatDecision | None:
        """处理瞬移按键相位机：方向前置 → 方向+瞬移键；按键完成立即恢复常规决策。"""
        if not self._teleport_active:
            return None
        cfg = self._teleport_cfg
        if not cfg or not self._teleport_enabled or not self._teleport_available:
            self._clear_teleport_active()
            return None
        key = KEY_RIGHT if self._teleport_dir > 0 else KEY_LEFT
        if self._teleport_phase == "pre":
            if now < self._teleport_pre_until:
                request = KeyRequest(
                    keys=(key,), priority=COMBAT, ttl=self._p["key_ttl_sec"]
                )
                return self._decision(True, request, "combat:teleport_pre_hold")
            self._teleport_phase = "press"
            self._teleport_cooldown_until = now + sample_cooldown_sec(cfg)
            self._teleport_until = max(self._teleport_until, now + float(self._teleport_press_sec))
            guard_sec = float(cfg.get("guard_sec", 0.0))
            self._teleport_guard_until = max(
                self._teleport_guard_until,
                now + float(self._teleport_press_sec) + guard_sec,
            )
            request = KeyRequest(
                keys=(key, str(cfg["key"])), priority=COMBAT, ttl=self._p["key_ttl_sec"]
            )
            return self._decision(True, request, "combat:teleport")
        if now < self._teleport_until:
            request = KeyRequest(
                keys=(key, str(cfg["key"])), priority=COMBAT, ttl=self._p["key_ttl_sec"]
            )
            return self._decision(True, request, "combat:teleport_hold")
        # 按键序列结束：直接交回常规追怪/攻击决策，不再等待位移确认窗；
        # 冷却 + 位移识别窗防止连按和击退误判。同时开启短期有效出招评估窗：
        # 落地后目标短暂离开微调区时先完成一次出招评估，不立刻交还造成瞬移-交还乒乓。
        # 瞬移执行 + 落地评估占用的时间顺延回走位预算，避免刚落地就判预算耗尽把聚怪拉冷。
        pause_start = float(self._teleport_pause_started_at or 0.0)
        paused = max(0.0, float(now) - pause_start) if pause_start > 0.0 else 0.0
        self._clear_teleport_active()
        confirm_sec = max(0.0, float(cfg.get("confirm_sec", 0.0)))
        if confirm_sec > 0.0:
            self._teleport_eval_until = max(self._teleport_eval_until, now + confirm_sec)
            self._teleport_eval_empty_since = float(now)
            # 隔离瞬移前的目标线索：瞬移前刚见过怪不代表落点有怪，否则空落点会白等满 confirm_sec。
            # 落地当帧仍保留 empty_since 首帧保护（不立即交还）。
            self._last_target_seen_at = float("-inf")
        self._extend_action_budgets(paused + confirm_sec)
        return None

    # ---- 同平台一维聚怪定位（Clustering / Cluster Lure） ----------------

    def _has_ready_aoe(self, now: float) -> bool:
        """当前是否至少有一个冷却就绪的群攻/共存技能（聚怪的前置条件）。"""
        for skill in self._skills.skills:
            if skill.mode not in (MODE_AOE, MODE_COEXIST):
                continue
            if now >= self._cooldowns.get(skill.name, 0.0):
                return True
        return False

    def _prefer_aoe_position(
        self, world: WorldState, targets: list[MonsterTarget], now: float
    ) -> tuple[CombatDecision | None, SkillChoice | None, AoeStand | None] | None:
        """当前只能出单体时，为已就绪群攻寻找更优站位/聚怪机会。

        返回 ``(decision, choice, stand)``：
        - decision 非空：本帧先执行群攻走位/聚怪；
        - choice 非空：已到最优群攻位，直接改出群攻；
        - None：没有值得等待的群攻机会，调用方继续原单体决策。
        """
        if self._nav_rooted:
            return None
        pending = self._aoe_pending_choices(targets, now)
        if not pending:
            return None
        for pending_choice in pending:
            reposition, stand = self._reposition_for_aoe(
                world, targets, pending_choice, now
            )
            if reposition is not None:
                return reposition, None, None
            if (
                stand is not None
                and stand.count >= max(1, pending_choice.skill.aoe_min_targets)
                and stand.count > len(pending_choice.targets)
            ):
                skill = pending_choice.skill
                inside = tuple(
                    target
                    for target in targets
                    if target.attackable
                    and skill.allows(target)
                    and in_skill_box(target, skill.box)
                )
                return None, SkillChoice(skill=skill, targets=inside), stand
        # 注意：单体优先时只做「同一平台内可到达的最优 AoE 站位」走位；
        # 不在这里接力 cluster_lure（聚怪已有独立预算/冷却，且小平台边缘会来回拉扯）。
        return None

    def _cluster_lure(
        self, world: WorldState, targets: list[MonsterTarget], now: float
    ) -> CombatDecision | None:
        """原地无达标技能时走位到怪堆中心等待聚拢；到点 settle，超预算进冷却。

        前置要求：至少一个 AoE 技能的冷却已就绪。只有单体技能或 AoE 全在冷却时，
        聚拢后也打不出 AoE，直接跳过避免白白走位/原地空等。
        """
        self._cluster_diag_extra = {}
        if self._nav_rooted:
            self._cluster_diag_reason = "nav_rooted"
            return None
        params = self._cluster_params
        if not params.enabled:
            # 早退分支同样清理聚怪瞬态，避免 _cluster_lure_started_at / 锁点残留
            # 影响后续刚开启聚怪时的切簇保护窗判断。
            self._clear_cluster_transient()
            self._cluster_diag_reason = "disabled"
            return None
        if now < self._cluster_abort_until:
            self._cluster_diag_reason = "cooldown"
            return None
        if self._teleport_active or self._in_teleport_eval(now):
            # 瞬移执行 / 落地评估窗内不启动/结算聚怪走位，避免预算/到点判罚误拉失败冷却。
            self._clear_cluster_transient()
            self._cluster_diag_reason = "teleport_guard"
            return None
        if not self._has_ready_aoe(now):
            self._clear_cluster_transient()
            self._cluster_diag_reason = "no_ready_aoe"
            return None
        player_cx = _player_cx(targets)
        if player_cx is None:
            self._cluster_diag_reason = "no_player"
            return None
        plat_bounds = self._current_platform_bounds(world)
        plan = find_best_cluster(
            targets,
            player_cx,
            float(world.wx),
            params,
            plat_bounds=plat_bounds,
            prev_world_x=self._cluster_world_x,
        )
        if plan is None:
            self._cluster_diag_reason = "no_cluster"
            self._clear_cluster_transient()
            return None
        self._mark_cluster_lure_started(targets, player_cx, float(plan.stand_x), now)
        delta = float(plan.stand_x) - float(player_cx)
        arrive_tol = max(float(self._p["turn_deadband_px"]), 16.0)
        if abs(delta) <= arrive_tol:
            self._cluster_world_x = float(plan.world_x)
            if self._cluster_settle_until <= 0.0:
                self._cluster_settle_until = now + float(params.settle_hold_sec)
            if now < self._cluster_settle_until:
                self._cluster_diag_reason = "settle"
                return self._decision(
                    True, None, "cluster_settle", aoe_stand_x=float(plan.stand_x)
                )
            # 到点等待到期：清锁并进入短暂再触发冷却，避免原地仍无达标技能时
            # 下一帧又命中同一簇反复 cluster_lure → cluster_settle 空等。
            self._clear_cluster_transient()
            self._cluster_abort_until = now + float(params.lure_cooldown_sec)
            self._cluster_diag_reason = "settle_expired"
            return None
        self._cluster_world_x = float(plan.world_x)
        if self._cluster_until <= 0.0:
            self._cluster_until = now + float(params.lure_budget_sec)
        if now > self._cluster_until:
            # 走位预算耗尽：放弃本次聚怪并进入失败冷却，避免顶着平台边缘空走。
            self._clear_cluster_transient()
            self._cluster_abort_until = now + float(params.lure_cooldown_sec)
            self._cluster_diag_reason = "budget"
            return None
        if params.use_teleport:
            tp_spec = next(
                (
                    skill
                    for skill in self._skills.skills
                    if skill.mode in (MODE_AOE, MODE_COEXIST)
                    and now >= self._cooldowns.get(skill.name, 0.0)
                ),
                None,
            )
            tp_skill = tp_spec.name if tp_spec is not None else ""
            tp_min = max(1, int(tp_spec.aoe_min_targets)) if tp_spec is not None else 1
            if tp_spec is not None:
                # 当前站位已命中的可作用目标数：瞬移后只要还能增加命中数即可发起，
                # 门槛从强制 aoe_min_targets 放宽为 min(aoe_min, max(1, 当前命中+1))。
                current_hits = sum(
                    1
                    for item in targets
                    if item.attackable
                    and tp_spec.allows(item)
                    and in_skill_box(item, tp_spec.box)
                )
                tp_min = min(tp_min, max(1, int(current_hits) + 1))
            tp = self._teleport_toward(
                world,
                delta,
                now,
                skill=tp_skill,
                aoe_stand_x=float(plan.stand_x),
                prefer_teleport=True,
                tolerance=arrive_tol,
                targets=targets,
                min_targets=tp_min,
                cluster_lure=True,
            )
            if tp is not None:
                self._cluster_diag_reason = "teleport"
                return tp
        max_walk = float(self._p.get("cluster_lure_max_walk_px", float("inf")))
        if abs(delta) > max_walk + 1e-9:
            # 聚怪目标较远但瞬移不可用：放弃本次聚怪，只进入短冷却避免拖满整段
            # lure_cooldown_sec 造成后续有近距离簇时仍被长时间锁死。
            self._clear_cluster_transient()
            tp_skip = (
                str(self._teleport_diag_reason or "-")
                if params.use_teleport
                else "use_teleport_off"
            )
            cooldown_sec = float(params.max_walk_cooldown_sec)
            if tp_skip == "cooldown":
                # 瞬移只是暂时冷却（多数是 Navigator 刚用瞬移赶路）：只退避到瞬移恢复，
                # 不罚满 max_walk_cooldown_sec，避免“赶路瞬移→聚怪撞冷却→长冷却→再赶路”循环。
                cooldown_sec = min(
                    cooldown_sec, self.teleport_cooldown_remaining(now)
                )
            if cooldown_sec > 0.0:
                self._cluster_abort_until = now + cooldown_sec
            self._cluster_diag_reason = "max_walk"
            self._cluster_diag_extra = {
                "delta": round(float(delta), 1),
                "max_walk": (
                    round(float(max_walk), 1)
                    if math.isfinite(float(max_walk))
                    else "inf"
                ),
                "tp_skip": tp_skip,
            }
            return None
        key = KEY_RIGHT if delta > 0 else KEY_LEFT
        request = KeyRequest(keys=(key,), priority=COMBAT, ttl=self._p["key_ttl_sec"])
        self._cluster_diag_reason = "lure"
        return self._decision(
            True, request, "cluster_lure", aoe_stand_x=float(plan.stand_x)
        )

    @staticmethod
    def _cluster_target_signature(
        targets: list[MonsterTarget],
    ) -> tuple[tuple[int, str, bool], ...]:
        return tuple(
            sorted((int(t.track_id), str(t.name), bool(t.attackable)) for t in targets)
        )

    def _mark_cluster_lure_started(
        self,
        targets: list[MonsterTarget],
        player_cx: float,
        stand_x: float,
        now: float,
    ) -> None:
        if self._cluster_lure_started_at > 0.0:
            return
        self._cluster_lure_started_at = float(now)
        self._cluster_lure_stand_x = float(stand_x)
        self._cluster_lure_player_cx = float(player_cx)
        self._cluster_lure_target_ids = self._cluster_target_signature(targets)

    def _cluster_lure_switch_guard_active(
        self,
        world: WorldState,
        targets: list[MonsterTarget],
        now: float,
        *,
        stand_x: float | None = None,
    ) -> bool:
        """刚进入 cluster_lure 且目标/距离未实质变化时，短窗内禁止切去 aoe_reposition。"""
        guard = max(0.0, float(self._cluster_params.lure_switch_guard_sec))
        if guard <= 0.0 or self._cluster_lure_started_at <= 0.0:
            return False
        if float(now) - self._cluster_lure_started_at >= guard - 1e-9:
            return False
        player_cx = _player_cx(targets)
        if player_cx is None:
            return False
        move_tol = max(
            float(self._cluster_params.switch_hysteresis_px),
            float(self._p.get("turn_deadband_px", 12.0)),
        )
        if abs(float(player_cx) - self._cluster_lure_player_cx) > move_tol + 1e-9:
            return False
        if self._cluster_target_signature(targets) == self._cluster_lure_target_ids:
            return True
        # 仅目标 track_id/attackable 瞬态抖动：若新的最优站位与进入聚怪时偏差
        # 仍在换簇滞后阈值内，继续按聚怪走，不立刻切去 aoe_reposition。
        if stand_x is None:
            return False
        return (
            abs(float(stand_x) - float(self._cluster_lure_stand_x))
            <= move_tol + 1e-9
        )

    # ---- 输出 -----------------------------------------------------------

    def _decision(
        self,
        active: bool,
        request: KeyRequest | None,
        reason: str,
        *,
        target: MonsterTarget | None = None,
        skill: str = "",
        aoe_stand_x: float | None = None,
        cast_locked: bool = False,
    ) -> CombatDecision:
        self.last_reason = reason
        decision = CombatDecision(
            active=active,
            request=request,
            reason=reason,
            target_track_id=None if target is None else target.track_id,
            skill=skill,
            aoe_stand_x=aoe_stand_x,
            cast_locked=cast_locked,
        )
        self.last_decision = decision
        return decision


def _player_cx(targets: list[MonsterTarget]) -> float | None:
    """由任一目标反推角色主画面 x（`cx - dx`），无目标时 None。"""
    for target in targets:
        return target.cx - target.dx
    return None


def _offset_in_box(box, dx: float, dy: float, facing: str) -> bool:
    """给定相对偏移与朝向判断是否落在技能判定框内（与 ``in_skill_box`` 同口径）。"""
    forward = dx if facing == "right" else (-dx if facing == "left" else abs(dx))
    if facing in ("right", "left"):
        if forward > box.reach_x or forward < -box.behind_x:
            return False
    elif abs(dx) > box.reach_x:
        return False
    return -box.reach_y_down <= dy <= box.reach_y_up
