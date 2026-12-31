"""T4.3 打怪坐标系融合自检：相对坐标 / 分类 / 门禁 / 索敌 / 范围朝向，全部离线。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m world.fusion_self_test

不依赖游戏实机、不加载 ONNX、不读配置以外的任何文件。
"""

from __future__ import annotations

import argparse
import ast
import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket, VisionView, WorldState
from world.monster_fusion import (
    ABOVE,
    BACK,
    BELOW,
    CENTER,
    FRONT,
    LEFT,
    LEVEL,
    RIGHT,
    MonsterFusion,
    MonsterTarget,
    load_combat_profile,
)
from world.targeting import (
    SkillBox,
    TargetingWeights,
    choose_facing,
    forward_distance,
    in_box,
    select_target,
)

_MAP_ID = 104040000


# ---------------------------------------------------------------------------
# 测试夹具
# ---------------------------------------------------------------------------


def _profile() -> dict:
    """固定测试配置（不依赖 config/combat_profile.json 的具体数值）。"""
    return {
        "fusion": {
            "lateral_deadband_px": 6.0,
            "above_min_px": 24.0,
            "below_min_px": 24.0,
            "max_obs_age_sec": 0.5,
            "max_misses": 20,
            "require_usable_for_attack": True,
        },
        "targeting": {
            "reach_x_px": 260.0,
            "behind_x_px": 80.0,
            "reach_y_up_px": 140.0,
            "reach_y_down_px": 100.0,
            "min_score": 0.35,
            "score_weight": 1.0,
            "front_weight": 0.35,
            "distance_weight": 0.3,
        },
    }


def _fusion(profile: dict | None = None) -> MonsterFusion:
    return MonsterFusion(profile=profile or _profile())


def _monster(cx: float, cy: float, *, score: float = 0.9, obs_ts: float = 9.98, cls: int = 0, bridged: bool = False) -> dict:
    return {
        "cls": cls,
        "name": f"mob{cls}",
        "score": score,
        "bbox": (cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0),
        "cx": cx,
        "cy": cy,
        "w": 40.0,
        "h": 60.0,
        "obs_ts": obs_ts,
        "frame_id": 1,
        "bridged": bridged,
        "state": "live",
    }


def _packet(
    monsters,
    *,
    ts: float = 10.0,
    usable: bool = True,
    reset_reason: str = "",
    yolo_facing: str | None = "right",
    yolo_feet=(600.0, 400.0),
    cv=None,
) -> ObservationPacket:
    packet = ObservationPacket(ts=ts, raw_wx=None, raw_wy=None)
    packet.vision = VisionView(
        frame_id=2,
        batch_ts=ts - 0.02,
        batch_frame_id=1,
        usable_for_attack=usable,
        reset_reason=reset_reason,
    )
    packet.monsters = list(monsters)
    if yolo_feet is not None:
        packet.yolo_player = {
            "cls": 8,
            "facing": yolo_facing,
            "feet": yolo_feet,
            "bbox": (yolo_feet[0] - 20, yolo_feet[1] - 60, yolo_feet[0] + 20, yolo_feet[1]),
            "score": 0.9,
            "obs_ts": ts - 0.02,
            "frame_id": 1,
            "bridged": False,
            "state": "live",
        }
    packet.cv_player = cv
    return packet


def _world() -> WorldState:
    return WorldState(wx=1000.0, wy=500.0, vx=0.0, vy=0.0, eff_x=1000.0, plat_id=3, rope_id=None)


def _box() -> tuple[SkillBox, TargetingWeights]:
    profile = _profile()["targeting"]
    return SkillBox.from_profile(_profile()), TargetingWeights.from_profile({"targeting": profile})


# ---------------------------------------------------------------------------
# 相对坐标与分类
# ---------------------------------------------------------------------------


def relative_coords() -> str:
    packet = _packet([_monster(700.0, 300.0)])
    world = _fusion().resolve(_world(), packet)
    if len(world.monsters) != 1:
        raise AssertionError(f"应融合出 1 只怪: {world.monsters}")
    item = world.monsters[0]
    if abs(item["dx"] - 100.0) > 1e-6:
        raise AssertionError(f"dx 应为 100（右为正）: {item['dx']}")
    if abs(item["dy"] - 100.0) > 1e-6:
        raise AssertionError(f"dy 应为 100（上为正）: {item['dy']}")
    if item["side"] != FRONT:
        raise AssertionError(f"朝向 right + dx>0 应为 front: {item['side']}")
    if item["height"] != ABOVE:
        raise AssertionError(f"dy=100 应为 above: {item['height']}")
    if abs(item["distance"] - (100.0**2 + 100.0**2) ** 0.5) > 1e-6:
        raise AssertionError("distance 应为欧氏距离")
    return f"dx={item['dx']:.0f} dy={item['dy']:.0f} side={item['side']} height={item['height']}"


def side_classification() -> str:
    cases = [
        ("right", 120.0, FRONT),
        ("right", -120.0, BACK),
        ("left", -120.0, FRONT),
        ("left", 120.0, BACK),
        ("center", 120.0, RIGHT),
        ("center", -120.0, LEFT),
        ("right", 3.0, CENTER),
    ]
    fusion = _fusion()
    details = []
    for facing, dx, expected in cases:
        packet = _packet(
            [_monster(600.0 + dx, 400.0)],
            yolo_facing=facing,
        )
        item = fusion.resolve(_world(), packet).monsters[0]
        if item["side"] != expected:
            raise AssertionError(f"facing={facing} dx={dx} 期望 {expected}，实际 {item['side']}")
        details.append(f"{facing}/{dx:+.0f}->{expected}")
    return "，".join(details)


def height_classification() -> str:
    fusion = _fusion()
    cases = [(600.0, 300.0, ABOVE), (600.0, 400.0, LEVEL), (600.0, 480.0, BELOW)]
    details = []
    for cx, cy, expected in cases:
        packet = _packet([_monster(cx, cy)])
        item = fusion.resolve(_world(), packet).monsters[0]
        if item["height"] != expected:
            raise AssertionError(f"cy={cy} 期望 {expected}，实际 {item['height']}")
        details.append(f"dy={item['dy']:+.0f}->{expected}")
    return "，".join(details)


def anchor_priority() -> str:
    fusion = _fusion()
    # CV 优先（左右特征分差距足够大 -> 直接信 CV 朝向）
    cv = {
        "feet": (500.0, 420.0),
        "facing": "left",
        "fresh": True,
        "source": "nametag_text",
        "facing_margin": 0.42,
    }
    packet = _packet([_monster(400.0, 400.0)], cv=cv)
    item = fusion.resolve(_world(), packet).monsters[0]
    if item["player_source"] != "cv" or item["facing"] != "left":
        raise AssertionError(f"应优先使用 CV 锚点: {item}")
    if item["side"] != FRONT:
        raise AssertionError(f"CV 朝左且 dx<0 应为 front: {item['side']}")
    # CV 左右特征分几乎相等（特征区域左右对称）-> 朝向改用 YOLO 类兜底，脚底仍用 CV
    weak = dict(cv, facing_margin=0.004, facing="right")
    packet = _packet([_monster(400.0, 400.0)], cv=weak, yolo_facing="left")
    item = fusion.resolve(_world(), packet).monsters[0]
    if item["player_source"] != "cv_feet+yolo_facing" or item["facing"] != "left":
        raise AssertionError(f"左右分几乎相等时应改用 YOLO 朝向: {item}")
    # CV 缺失 → YOLO 兜底
    packet = _packet([_monster(700.0, 400.0)])
    item = fusion.resolve(_world(), packet).monsters[0]
    if item["player_source"] != "yolo":
        raise AssertionError(f"CV 缺失应降级到 YOLO: {item['player_source']}")
    # world_camera 模式的逐帧黄点+镜头估算可作锚点（参考源码连续跟随输出），
    # 避免 YOLO 漏检玩家时频繁 no_player_anchor → 全红框/Combat 交还 Patrol。
    estimate = dict(cv, matched=False, source="world_camera_estimate", fresh=False)
    packet = _packet([_monster(700.0, 400.0)], cv=estimate)
    item = fusion.resolve(_world(), packet).monsters[0]
    if item["player_source"] != "cv" or not item["attackable"]:
        raise AssertionError(f"world_camera_estimate 应可作为锚点: {item}")
    # 冲突态/保留/不新鲜框仍不得作为攻击锚点：回退到 YOLO 主角色框
    for bad_cv in (
        dict(estimate, conflicted=True),
        dict(cv, matched=False, source="retained", fresh=True),
        dict(cv, matched=False, source="feature_pending", fresh=True),
        dict(cv, fresh=False),
    ):
        packet = _packet([_monster(700.0, 400.0)], cv=bad_cv)
        item = fusion.resolve(_world(), packet).monsters[0]
        if item["player_source"] != "yolo":
            raise AssertionError(f"冲突/保留/不新鲜 CV 必须回退 YOLO: {bad_cv} -> {item}")
    # 两者都没有 → 不可攻击且说明原因
    packet = _packet([_monster(700.0, 400.0)], yolo_feet=None)
    item = fusion.resolve(_world(), packet).monsters[0]
    if item["attackable"] or item["gate_reason"] != "no_player_anchor":
        raise AssertionError(f"无角色锚点必须判不可攻击: {item}")
    return "cv 优先 / world_camera_estimate 可锚定 / 冲突保留不新鲜回退 YOLO / 全缺 no_player_anchor"


# ---------------------------------------------------------------------------
# 门禁：桥接帧、过期帧、帧级不可用
# ---------------------------------------------------------------------------


def gate_usable_frame() -> str:
    packet = _packet([_monster(700.0, 400.0)])
    item = _fusion().resolve(_world(), packet).monsters[0]
    if not item["attackable"] or item["gate_reason"]:
        raise AssertionError(f"正常帧应可攻击: {item}")
    return f"attackable=True reasons='' obs_age={item['obs_age'] * 1000:.0f}ms"


def gate_bridged_frame() -> str:
    # 帧级不可用（镜头大跳变）→ 禁攻，并透出帧级原因。
    packet = _packet([_monster(700.0, 400.0)], usable=False, reset_reason="camera_jump")
    item = _fusion().resolve(_world(), packet).monsters[0]
    if item["attackable"]:
        raise AssertionError("帧级不可攻击时严禁放行任何目标")
    if item["gate_reason"] != "camera_jump":
        raise AssertionError(f"应透出帧级原因: {item['gate_reason']}")
    # 微动容差：框级 bridged=True 但帧级 usable=True（位移 ≤ 容差）必须放行，
    # 否则 T4.1 的 attack_bridge_tolerance_px 会被本层误杀。
    packet = _packet([_monster(700.0, 400.0, bridged=True)])
    item = _fusion().resolve(_world(), packet).monsters[0]
    if not item["attackable"]:
        raise AssertionError(f"微动桥接帧（≤容差）不得被误杀: {item}")
    if not item["bridged"]:
        raise AssertionError("bridged 标记必须保留（渲染侧要区分虚线框）")
    if not item["is_fresh"]:
        raise AssertionError("微动桥接帧应判为新鲜")
    return "帧级 camera_jump 禁攻；微动 bridged=True + usable=True 正常放行"


def gate_extrapolated() -> str:
    """光流外推框：只渲染不判攻击（五-2 渲染连续性 ≠ 攻击判定）。"""
    item = _monster(700.0, 400.0)
    item["extrapolated"] = True
    item["misses"] = 1
    target = _fusion().resolve(_world(), _packet([item])).monsters[0]
    if target["attackable"] or target["gate_reason"] != "extrapolated":
        raise AssertionError(f"外推框必须禁攻: {target}")
    if target["is_fresh"]:
        raise AssertionError("外推框不得判为新鲜")
    if not target["extrapolated"]:
        raise AssertionError("extrapolated 标记必须透出")
    return "extrapolated=True -> attackable=False / is_fresh=False"


def gate_dying_not_fresh() -> str:
    """dying / dead 框即使其余字段新鲜，is_fresh 也必须为 False。"""
    for state in ("dying", "dead"):
        item = _monster(700.0, 400.0)
        item["state"] = state
        target = _fusion().resolve(_world(), _packet([item])).monsters[0]
        if target["is_fresh"]:
            raise AssertionError(f"state={state} 不得判 is_fresh=True: {target}")
        if target["attackable"] or target["gate_reason"] != "dying":
            raise AssertionError(f"state={state} 必须禁攻并标记 dying: {target}")
    return "dying/dead -> is_fresh=False / attackable=False"


def gate_misses() -> str:
    """misses 超过阈值即禁攻（防打尸体 / 空挥）。"""
    ok = _monster(700.0, 400.0)
    ok["misses"] = 20
    item = _fusion().resolve(_world(), _packet([ok])).monsters[0]
    if not item["attackable"]:
        raise AssertionError(f"misses=20（阈值）应仍可攻击: {item}")
    bad = _monster(700.0, 400.0)
    bad["misses"] = 21
    item = _fusion().resolve(_world(), _packet([bad])).monsters[0]
    if item["attackable"] or item["gate_reason"] != "misses_exceeded":
        raise AssertionError(f"misses=21 必须禁攻: {item}")
    return "misses≤20 放行，>20 判 misses_exceeded"


def gate_stale_observation() -> str:
    packet = _packet([_monster(700.0, 400.0, obs_ts=9.2)], ts=10.0)  # obs_age=0.8 > 0.5
    item = _fusion().resolve(_world(), packet).monsters[0]
    if item["attackable"] or item["gate_reason"] != "stale_observation":
        raise AssertionError(f"过期观测必须禁攻: {item}")
    if abs(item["obs_age"] - 0.8) > 1e-6:
        raise AssertionError(f"obs_age 计算错误: {item['obs_age']}")
    return f"obs_age={item['obs_age']:.2f}s -> stale_observation"


def gate_without_vision() -> str:
    packet = _packet([_monster(700.0, 400.0)])
    packet.vision = None
    item = _fusion().resolve(_world(), packet).monsters[0]
    if item["attackable"] or item["gate_reason"] != "no_vision":
        raise AssertionError(f"无视觉段必须禁攻: {item}")
    return "无 VisionView 时判 no_vision"


# ---------------------------------------------------------------------------
# 索敌与范围/朝向
# ---------------------------------------------------------------------------


def select_basic() -> str:
    box, weights = _box()
    fusion = _fusion()
    monsters = [_monster(700.0, 400.0, score=0.6), _monster(720.0, 400.0, score=0.95)]
    targets = fusion.targets(_packet(monsters))
    best = select_target(targets, box, weights)
    if best is None:
        raise AssertionError("应有可选目标")
    if abs(best.score - 0.95) > 1e-9:
        raise AssertionError(f"应优先高分目标: {best.score}")
    return f"选中 score={best.score:.2f} side={best.side}"


def select_none_when_empty() -> str:
    box, weights = _box()
    if select_target([], box, weights) is not None:
        raise AssertionError("无怪时必须返回 None（不得抢占控制权）")
    targets = _fusion().targets(_packet([_monster(700.0, 400.0)], usable=False))
    if select_target(targets, box, weights) is not None:
        raise AssertionError("全部禁攻时必须返回 None")
    return "空集合 / 全禁攻 均返回 None"


def select_respects_range() -> str:
    box, weights = _box()
    fusion = _fusion()
    # 超出前方射程（dx=400 > reach_x=260）
    far = fusion.targets(_packet([_monster(1000.0, 400.0)]))
    if select_target(far, box, weights) is not None:
        raise AssertionError("超出前方射程不得选中")
    # 超出后方射程（背后 dx=-200 但 behind_x=80）
    back = fusion.targets(
        _packet([_monster(400.0, 400.0)], yolo_facing="right")
    )
    if select_target(back, box, weights) is not None:
        raise AssertionError("超出后方射程不得选中")
    # 头顶过高（dy=300 > reach_y_up=140）
    high = fusion.targets(_packet([_monster(700.0, 100.0)]))
    if select_target(high, box, weights) is not None:
        raise AssertionError("超出上方容差不得选中")
    # 脚下过深（dy=-200 < -reach_y_down=-100）
    low = fusion.targets(_packet([_monster(700.0, 600.0)]))
    if select_target(low, box, weights) is not None:
        raise AssertionError("超出下方容差不得选中")
    return "前/后/上/下 四向越界均拒绝"


def select_prefers_front() -> str:
    box, weights = _box()
    fusion = _fusion()
    # 同分同距离：一只在前（dx=+100），一只在后（dx=-100）
    front = fusion.targets(_packet([_monster(700.0, 400.0, score=0.8)]))[0]
    back = fusion.targets(_packet([_monster(500.0, 400.0, score=0.8)]))[0]
    if front.side != FRONT or back.side != BACK:
        raise AssertionError(f"分类错误: {front.side} / {back.side}")
    targets = fusion.targets(
        _packet([_monster(500.0, 400.0, score=0.8), _monster(700.0, 400.0, score=0.8)])
    )
    best = select_target(targets, box, weights)
    if best is None or best.side != FRONT:
        raise AssertionError(f"同分应优先身前目标: {None if best is None else best.side}")
    return "同分同距时身前优先"


def facing_and_forward() -> str:
    box, weights = _box()
    fusion = _fusion()
    right_target = fusion.targets(_packet([_monster(700.0, 400.0)], yolo_facing="right"))[0]
    left_target = fusion.targets(_packet([_monster(500.0, 400.0)], yolo_facing="left"))[0]
    if forward_distance(right_target) != 100.0:
        raise AssertionError(f"朝右前方距离应为 +100: {forward_distance(right_target)}")
    if forward_distance(left_target) != 100.0:
        raise AssertionError(f"朝左时左侧目标前方距离应为 +100: {forward_distance(left_target)}")
    if choose_facing(right_target) != 1 or choose_facing(left_target) != -1:
        raise AssertionError("转向方向判定错误")
    zero = fusion.targets(_packet([_monster(600.0, 400.0)]))[0]
    if choose_facing(zero) != 0:
        raise AssertionError("正上方目标不应转向")
    if not in_box(right_target, box):
        raise AssertionError("身前 100px 应在技能框内")
    return "朝右/朝左 前方距离与转向方向正确"


def min_score_filter() -> str:
    box, weights = _box()
    fusion = _fusion()
    targets = fusion.targets(_packet([_monster(700.0, 400.0, score=0.2)]))
    if select_target(targets, box, weights) is not None:
        raise AssertionError("低于 min_score 的目标不得选中")
    return "低置信度目标被 min_score 过滤"


# ---------------------------------------------------------------------------
# 契约与纯度
# ---------------------------------------------------------------------------


def world_preserved() -> str:
    world = _world()
    packet = _packet([_monster(700.0, 400.0)])
    fused = _fusion().resolve(world, packet)
    for field in ("wx", "wy", "vx", "vy", "eff_x", "plat_id", "rope_id"):
        if getattr(fused, field) != getattr(world, field):
            raise AssertionError(f"融合不得改动 WorldState.{field}")
    if not isinstance(fused.monsters[0], dict):
        raise AssertionError("WorldState.monsters 必须是 list[dict]")
    return "融合只填 monsters，其余字段原样保留"


def summary_counts() -> str:
    fusion = _fusion()
    monsters = [
        _monster(700.0, 400.0),   # front / level
        _monster(500.0, 400.0),   # back  / level
        _monster(600.0, 200.0),   # center（|dx|<=6）/ above
    ]
    targets = fusion.targets(_packet(monsters))
    counts = MonsterFusion.summary(targets)
    if counts["total"] != 3:
        raise AssertionError(f"total 错误: {counts}")
    if counts[FRONT] != 1 or counts[BACK] != 1 or counts[CENTER] != 1:
        raise AssertionError(f"前后分类计数错误: {counts}")
    if counts[ABOVE] != 1 or counts[LEVEL] != 2:
        raise AssertionError(f"高度分类计数错误: {counts}")
    if counts["attackable"] != 3:
        raise AssertionError(f"可攻击计数错误: {counts}")
    return f"front={counts[FRONT]} back={counts[BACK]} above={counts[ABOVE]} total={counts['total']}"


def config_loads() -> str:
    profile = load_combat_profile()
    if not isinstance(profile.get("fusion"), dict) or not isinstance(profile.get("targeting"), dict):
        raise AssertionError("combat_profile 必须同时含 fusion 与 targeting 段")
    box = SkillBox.from_profile(profile)
    weights = TargetingWeights.from_profile(profile)
    if box.reach_x <= 0 or weights.score_weight <= 0:
        raise AssertionError("配置值必须为正")
    try:
        MonsterFusion(profile={"fusion": {"lateral_deadband_px": 1}})
    except ValueError as exc:
        if "缺少字段" not in str(exc):
            raise AssertionError(f"缺字段应报「缺少字段」: {exc}")
    else:
        raise AssertionError("缺字段必须报错，不得兜底默认值")
    return "真实配置可加载；缺字段直接报错"


def purity() -> str:
    """world/ 只能依赖 contracts 与标准库，不得出现截图/硬件/跨层依赖。"""
    package = Path(__file__).resolve().parent
    forbidden = {"perception", "motion", "brain", "input", "planner", "engine"}
    problems: list[str] = []
    checked = 0
    for path in sorted(package.glob("*.py")):
        if path.name == "__init__.py" or path.name.endswith("self_test.py"):
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    problems.append(f"{path.name}: from {node.module}")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}, 无跨层/硬件依赖"


def anchor_minimap_prediction_ttl() -> str:
    """YOLO+CV 同时丢失时按小地图 Δwx/Δwy 短 TTL 预测，超 TTL 回到 no_player_anchor。"""
    from dataclasses import replace

    profile = _profile()
    profile["fusion"] = dict(
        profile["fusion"],
        anchor_retain_sec=2.0,
        anchor_retain_move_px=12.0,
        anchor_predict_sec=1.2,
        anchor_predict_max_delta_px=240.0,
    )
    fusion = MonsterFusion(profile=profile)
    world = WorldState(
        wx=1000.0, wy=500.0, vx=0.0, vy=0.0, eff_x=1000.0, plat_id=3, rope_id=None
    )
    real_packet = _packet(
        [_monster(700.0, 400.0, obs_ts=9.98)], ts=10.0, yolo_feet=(600.0, 400.0)
    )
    fused = fusion.resolve(world, real_packet)
    if fused.anchor_source != "yolo" or abs(fused.anchor_lost_sec) > 1e-9:
        raise AssertionError(f"真实 YOLO 锚点状态错误: {fused.anchor_source} {fused.anchor_lost_sec}")
    # 0.3s 后 CV/YOLO 全丢，小地图向 (60,-10) 移动：预测脚底 (660,390)。
    moved_world = replace(
        world, wx=1060.0, wy=490.0, eff_x=1060.0, cv_miss_reason="glyph_rejected:2"
    )
    lost_packet = _packet(
        [_monster(760.0, 410.0, obs_ts=10.28)],
        ts=10.3,
        yolo_feet=None,
        cv=None,
    )
    lost_packet.cv_miss_reason = "glyph_rejected:2"
    predicted = fusion.resolve(moved_world, lost_packet)
    item = predicted.monsters[0]
    if predicted.anchor_source != "world_predicted":
        raise AssertionError(f"短 TTL 内应标 world_predicted: {predicted.anchor_source}")
    if item["player_source"] != "predicted:minimap":
        raise AssertionError(f"预测锚点 source 应为 predicted:minimap: {item}")
    if not item["attackable"]:
        raise AssertionError(f"短 TTL 预测内应允许攻击: {item}")
    if abs(item["dx"] - 100.0) > 1e-6 or abs(item["dy"] + 20.0) > 1e-6:
        raise AssertionError(f"小地图位移预测坐标错误: dx={item['dx']} dy={item['dy']}")
    if abs(predicted.anchor_lost_sec - 0.3) > 1e-6:
        raise AssertionError(f"anchor_lost_sec 应为 0.3: {predicted.anchor_lost_sec}")
    if predicted.cv_miss_reason != "glyph_rejected:2":
        raise AssertionError(f"cv_miss_reason 未透传: {predicted.cv_miss_reason}")
    # 超过 1.2s TTL：回到 none / no_player_anchor，禁止攻击与守卫误锁。
    expired_packet = _packet(
        [_monster(760.0, 410.0, obs_ts=11.48)],
        ts=11.5,
        yolo_feet=None,
        cv=None,
    )
    expired = fusion.resolve(moved_world, expired_packet)
    expired_item = expired.monsters[0]
    if (
        expired.anchor_source != "none"
        or expired_item["player_source"] != "none"
        or expired_item["attackable"]
        or expired_item["gate_reason"] != "no_player_anchor"
    ):
        raise AssertionError(
            f"超 TTL 应回退 none/no_player_anchor: src={expired.anchor_source} "
            f"player={expired_item['player_source']} gate={expired_item['gate_reason']}"
        )
    if expired.anchor_lost_sec < 1.2:
        raise AssertionError(f"超 TTL anchor_lost_sec 应持续累计: {expired.anchor_lost_sec}")
    # 超过画面位移上限也不预测（防镜头/小地图异常造成大幅漂移）。
    far_world = replace(world, wx=1300.0, wy=500.0, eff_x=1300.0)
    far_packet = _packet(
        [_monster(760.0, 410.0, obs_ts=10.28)],
        ts=10.3,
        yolo_feet=None,
        cv=None,
    )
    far_fused = MonsterFusion(profile=profile)
    far_fused.resolve(world, real_packet)
    far_result = far_fused.resolve(far_world, far_packet)
    if far_result.anchor_source != "none" or far_result.monsters[0]["attackable"]:
        raise AssertionError(
            f"超过预测位移上限不得外推: {far_result.anchor_source} "
            f"{far_result.monsters[0]['gate_reason']}"
        )
    # 真实 YOLO 恢复：anchor_lost_sec 清零。
    back_packet = _packet(
        [_monster(700.0, 400.0, obs_ts=11.68)],
        ts=11.7,
        yolo_feet=(601.0, 400.0),
    )
    back = fusion.resolve(moved_world, back_packet)
    if back.anchor_source != "yolo" or back.anchor_lost_sec != 0.0:
        raise AssertionError(f"真实锚点恢复应清零丢失时长: {back.anchor_source} {back.anchor_lost_sec}")
    return "短 TTL 内按小地图 Δwx/Δwy 预测；超 TTL/位移上限回 none；真实命中清零 anchor_lost_sec"


def gate_player_self_overlap() -> str:
    """角色自身/施法特效被误检为怪：中心落在脚底上方自身核心区时不可攻击。"""
    profile = _profile()
    profile["fusion"].update(
        {
            "self_overlap_half_width_px": 14.0,
            "self_overlap_dy_min_px": 22.0,
            "self_overlap_dy_max_px": 62.0,
        }
    )
    fusion = MonsterFusion(profile=profile)
    # 玩家脚底 (600,400)，误检框中心 (601,358)：dx=1, dy=42。
    phantom = fusion.resolve(
        _world(),
        _packet([_monster(601.0, 358.0)], ts=10.0, yolo_feet=(600.0, 400.0)),
    )
    item = phantom.monsters[0]
    if item["attackable"] or item["gate_reason"] != "player_self_overlap":
        raise AssertionError(f"自身位置误检应判 player_self_overlap 不可攻击: {item}")
    # 同高但离开角色身体核心区的真怪仍可攻击。
    real = fusion.resolve(
        _world(),
        _packet([_monster(720.0, 358.0)], ts=10.0, yolo_feet=(600.0, 400.0)),
    )
    if not real.monsters[0]["attackable"]:
        raise AssertionError(f"正常位置真怪不应被自身重叠门禁误伤: {real.monsters[0]}")
    # 守卫即使与角色重合也不能被当作自身误检过滤。
    guard_box = _monster(601.0, 358.0)
    guard_box.update({"is_guard": True, "guard_key": "guard_test", "guard_priority": 1})
    guard = fusion.resolve(
        _world(),
        _packet([guard_box], ts=10.0, yolo_feet=(600.0, 400.0)),
    )
    if not guard.monsters[0]["attackable"]:
        raise AssertionError(f"守卫目标应跳过自身重叠门禁: {guard.monsters[0]}")
    return "自身位置误检不可攻击；正常真怪与守卫不受影响"


_OFFLINE_TESTS = (
    ("relative", relative_coords),
    ("side", side_classification),
    ("height", height_classification),
    ("anchor", anchor_priority),
    ("anchor_predict", anchor_minimap_prediction_ttl),
    ("gate_ok", gate_usable_frame),
    ("gate_bridged", gate_bridged_frame),
    ("gate_extrapolated", gate_extrapolated),
    ("gate_dying", gate_dying_not_fresh),
    ("gate_self_overlap", gate_player_self_overlap),
    ("gate_misses", gate_misses),
    ("gate_stale", gate_stale_observation),
    ("gate_no_vision", gate_without_vision),
    ("select_basic", select_basic),
    ("select_empty", select_none_when_empty),
    ("select_range", select_respects_range),
    ("select_front", select_prefers_front),
    ("facing", facing_and_forward),
    ("min_score", min_score_filter),
    ("world", world_preserved),
    ("summary", summary_counts),
    ("config", config_loads),
    ("purity", purity),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4.3 打怪坐标系融合自检（离线）")
    parser.add_argument("--only", choices=[name for name, _ in _OFFLINE_TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
        if args.only and name != args.only:
            continue
        try:
            print(f"[PASS] {name}: {test()}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
