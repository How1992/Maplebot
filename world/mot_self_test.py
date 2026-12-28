"""T4.4 MOT 自检：关联 / 外推 / 双条件回收 / 新鲜度门禁 / 切图重置，全部离线。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m world.mot_self_test

不依赖游戏实机、不加载 ONNX；mob 框用合成数据构造。
"""

from __future__ import annotations

import argparse
import ast
import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket, VisionView, WorldState
from world.monster_fusion import MonsterFusion
from world.monster_tracker import MonsterTracker, load_mot_params

_FRAME = 1.0 / 60.0


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------


def _mot_params() -> dict:
    return {
        "assoc_distance_px": 65.0,
        "assoc_close_distance_px": 32.0,
        "assoc_min_iou": 0.05,
        "velocity_alpha": 0.35,
        "decay_base": 3.0,
        "decay_floor": 0.2,
        "recycle_buffer_sec": 0.4,
        "recycle_misses": 3,
        "new_track_grace_sec": 0.1,
    }


def _tracker() -> MonsterTracker:
    return MonsterTracker(params=_mot_params())


def _monster(cx: float, cy: float = 400.0, *, cls: int = 0, score: float = 0.9, ts: float = 1.0) -> dict:
    return {
        "cls": cls,
        "name": f"mob{cls}",
        "score": score,
        "bbox": (cx - 20.0, cy - 30.0, cx + 20.0, cy + 30.0),
        "cx": cx,
        "cy": cy,
        "w": 40.0,
        "h": 60.0,
        "obs_ts": ts,
        "frame_id": 1,
        "bridged": False,
        "state": "live",
    }


def _packet(monsters, ts: float, *, usable: bool = True) -> ObservationPacket:
    packet = ObservationPacket(ts=float(ts), raw_wx=None, raw_wy=None)
    packet.vision = VisionView(
        frame_id=int(ts * 60),
        batch_ts=ts - 0.02,
        batch_frame_id=int(ts * 60) - 1,
        usable_for_attack=usable,
    )
    packet.monsters = list(monsters)
    packet.yolo_player = {
        "cls": 8,
        "facing": "right",
        "feet": (600.0, 400.0),
        "bbox": (580.0, 340.0, 620.0, 400.0),
        "score": 0.9,
        "obs_ts": ts - 0.02,
        "frame_id": 1,
        "bridged": False,
        "state": "live",
    }
    return packet


def _world() -> WorldState:
    return WorldState(wx=1000.0, wy=500.0, vx=0.0, vy=0.0, eff_x=1000.0, plat_id=3, rope_id=None)


# ---------------------------------------------------------------------------
# 关联
# ---------------------------------------------------------------------------


def spawn_and_associate() -> str:
    tracker = _tracker()
    first = tracker.update(_packet([_monster(700.0)], 1.0))
    if len(first) != 1 or first[0]["track_id"] != 1:
        raise AssertionError(f"首帧应新建 track_id=1: {first}")
    # 同一只怪右移 30px（<65px 关联门限）→ 必须沿用同一 track_id
    second = tracker.update(_packet([_monster(730.0)], 1.0 + _FRAME))
    if len(second) != 1 or second[0]["track_id"] != 1:
        raise AssertionError(f"30px 位移应关联回同一轨迹: {second}")
    if second[0]["hits"] != 2:
        raise AssertionError(f"命中计数错误: {second[0]['hits']}")
    if tracker.created != 1:
        raise AssertionError(f"不应重复建轨: created={tracker.created}")
    return "同目标 30px 位移复用 track_id=1，hits=2"


def split_targets() -> str:
    tracker = _tracker()
    tracks = tracker.update(
        _packet([_monster(300.0), _monster(900.0)], 1.0)
    )
    if len(tracks) != 2:
        raise AssertionError(f"两只远距目标应建两条轨迹: {tracks}")
    ids = {item["track_id"] for item in tracks}
    if len(ids) != 2:
        raise AssertionError(f"track_id 必须唯一: {ids}")
    return f"远距双目标 -> track_ids={sorted(ids)}"


def class_isolation() -> str:
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0, cls=0)], 1.0))
    # 不同类别、位置相同：不得串轨
    tracks = tracker.update(_packet([_monster(700.0, cls=3)], 1.0 + _FRAME))
    ids = sorted(item["track_id"] for item in tracks)
    if len(ids) != 2:
        raise AssertionError(f"不同类别不得关联到同一轨迹: {tracks}")
    return f"同位置不同 cls -> 两条轨迹 {ids}"


def blink_keeps_id() -> str:
    """受击闪白：连续 3 帧漏检后恢复，track_id 必须不变。"""
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    for index in range(1, 4):
        tracks = tracker.update(_packet([], 1.0 + index * _FRAME))
        if len(tracks) != 1:
            raise AssertionError(f"第 {index} 帧漏检不应立刻删轨: {tracks}")
        if tracks[0]["misses"] != index:
            raise AssertionError(f"misses 计数错误: {tracks[0]['misses']}")
        if not tracks[0]["extrapolated"]:
            raise AssertionError("漏检帧必须标记 extrapolated（只渲染不判攻击）")
        if tracks[0]["obs_ts"] != 1.0:
            raise AssertionError("漏检帧不得刷新 obs_ts")
    tracks = tracker.update(_packet([_monster(700.0)], 1.0 + 4 * _FRAME))
    if tracks[0]["track_id"] != 1 or tracks[0]["misses"] != 0:
        raise AssertionError(f"闪白恢复后应沿用 track_id 并清零 misses: {tracks}")
    if tracks[0]["extrapolated"]:
        raise AssertionError("恢复帧不应标记外推")
    return "闪白 3 帧后恢复：track_id 不变、misses 归零"


# ---------------------------------------------------------------------------
# 外推与回收
# ---------------------------------------------------------------------------


def extrapolation_moves_and_freezes_obs() -> str:
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    # 建立速度：下一帧右移 12px
    tracker.update(_packet([_monster(712.0)], 1.0 + _FRAME))
    # 轨迹对象会被后续 _predict 原地修改，先取数值快照
    before_cx = tracker.tracks[0].cx
    obs_ts = tracker.tracks[0].obs_ts
    # 再漏检一帧：框位应继续外推、obs_ts 不得刷新
    tracks = tracker.update(_packet([], 1.0 + 2 * _FRAME))
    after = tracks[0]
    if after["obs_ts"] != obs_ts:
        raise AssertionError("外推帧不得刷新 obs_ts（只认真实命中）")
    if not after["extrapolated"]:
        raise AssertionError("漏检帧必须标记 extrapolated")
    if after["cx"] <= before_cx:
        raise AssertionError(f"应按速度外推（向右）: {before_cx:.2f} -> {after['cx']:.2f}")
    return f"extrapolated=True，obs_ts 冻结，cx {before_cx:.1f}->{after['cx']:.1f}"


def decay_slows_extrapolation() -> str:
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    tracker.update(_packet([_monster(720.0)], 1.0 + _FRAME))  # 建立明显速度
    vx0 = tracker.tracks[0].vx
    steps = []
    for index in range(2, 8):
        tracks = tracker.update(_packet([], 1.0 + index * _FRAME))
        steps.append(abs(tracks[0]["vx"]))
    if steps[0] >= abs(vx0):
        raise AssertionError(f"速度应逐帧衰减: {vx0} -> {steps}")
    if steps[-1] > steps[0]:
        raise AssertionError(f"速度不得回升: {steps}")
    return f"vx {abs(vx0):.1f} -> {steps[0]:.1f} -> {steps[-1]:.1f}（单调衰减）"


def recycle_new_track() -> str:
    """只命中过一次的新框：连续漏检 ≥3 且超过 grace 窗才回收（防误检残留）。"""
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    # 前 3 帧漏检（50ms）在 grace 窗内：不得删
    ts = 1.0
    for _ in range(3):
        ts += _FRAME
        tracks = tracker.update(_packet([], ts))
        if not tracks:
            raise AssertionError("grace 窗内不得回收（闪白容忍）")
    # 继续漏检到超过 0.1s：连续 3 次 + 超过 grace → 回收
    for _ in range(6):
        ts += _FRAME
        tracks = tracker.update(_packet([], ts))
    if tracks:
        raise AssertionError(f"误检残留应被回收: {tracks}")
    if tracker.recycled != 1:
        raise AssertionError(f"回收计数错误: {tracker.recycled}")
    return "新轨迹 grace 窗内保留，连续 3 次漏检且超 0.1s 后回收"


def recycle_confirmed_by_time() -> str:
    """已确认轨迹（hits≥2）：容忍闪白，超 0.4s 未更新才回收。"""
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    tracker.update(_packet([_monster(700.0)], 1.0 + _FRAME))  # hits=2
    # 0.2s 内（12 帧）漏检：不得回收
    ts = 1.0
    for _ in range(12):
        ts += _FRAME
        tracks = tracker.update(_packet([], ts))
    if not tracks:
        raise AssertionError("已确认轨迹在 0.2s 内漏检不应回收")
    # 再推进到超过 0.4s
    for _ in range(20):
        ts += _FRAME
        tracks = tracker.update(_packet([], ts))
    if tracks:
        raise AssertionError(f"超过 recycle_buffer_sec 必须回收: {tracks}")
    return "已确认轨迹 0.2s 保留 / >0.4s 回收"


def death_disappears() -> str:
    """死亡消散：轨迹回收后不再出现在输出里，也就不会成为可攻击目标。"""
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    tracker.update(_packet([_monster(700.0)], 1.0 + _FRAME))
    ts = 1.0 + _FRAME
    for _ in range(40):
        ts += _FRAME
        tracks = tracker.update(_packet([], ts))
    if tracks:
        raise AssertionError("消散后轨迹应彻底消失")
    fusion = MonsterFusion(
        profile={
            "fusion": {
                "lateral_deadband_px": 6.0,
                "above_min_px": 24.0,
                "below_min_px": 24.0,
                "max_obs_age_sec": 0.5,
                "max_misses": 20,
                "require_usable_for_attack": True,
            }
        }
    )
    packet = _packet([], ts)
    fused = fusion.resolve(_world(), packet, tracks)
    if fused.monsters:
        raise AssertionError(f"回收后不得再有可攻击目标: {fused.monsters}")
    return "轨迹回收后 WorldState.monsters 为空（不打尸体）"


# ---------------------------------------------------------------------------
# 端到端：tracker -> fusion 门禁
# ---------------------------------------------------------------------------


def _fusion_full() -> MonsterFusion:
    return MonsterFusion(
        profile={
            "fusion": {
                "lateral_deadband_px": 6.0,
                "above_min_px": 24.0,
                "below_min_px": 24.0,
                "max_obs_age_sec": 0.5,
                "max_misses": 20,
                "require_usable_for_attack": True,
            }
        }
    )


def fusion_consumes_tracks() -> str:
    tracker = _tracker()
    fusion = _fusion_full()
    ts = 1.0
    tracks = tracker.update(_packet([_monster(700.0)], ts))
    fused = fusion.resolve(_world(), _packet([_monster(700.0)], ts), tracks)
    item = fused.monsters[0]
    if not item["attackable"] or not item["is_fresh"]:
        raise AssertionError(f"真实命中帧应可攻击: {item}")
    if item["track_id"] != 1:
        raise AssertionError(f"track_id 必须透传到 WorldState: {item}")
    if item["misses"] != 0:
        raise AssertionError(f"misses 应透传: {item}")
    return "track_id / misses / is_fresh 已透传到 WorldState.monsters"


def fusion_blocks_extrapolated() -> str:
    tracker = _tracker()
    fusion = _fusion_full()
    ts = 1.0
    tracker.update(_packet([_monster(700.0)], ts))
    ts += _FRAME
    tracker.update(_packet([], ts))
    tracks = tracker.update(_packet([], ts + _FRAME))
    packet = _packet([], ts + _FRAME)
    fused = fusion.resolve(_world(), packet, tracks)
    if not fused.monsters:
        raise AssertionError("外推框应保留（渲染连续性）")
    item = fused.monsters[0]
    if item["attackable"] or item["gate_reason"] != "extrapolated":
        raise AssertionError(f"外推框必须禁攻: {item}")
    if item["is_fresh"]:
        raise AssertionError("外推框不得判新鲜")
    return "外推框保留但 attackable=False / is_fresh=False"


def fusion_blocks_stale() -> str:
    """真实命中但已超时效：obs_age > 0.5s 必须禁攻。"""
    tracker = _tracker()
    fusion = _fusion_full()
    tracker.update(_packet([_monster(700.0)], 1.0))
    tracks = tracker.update(_packet([_monster(700.0)], 1.0 + _FRAME))
    late = _packet([], 1.0 + 0.9)  # 距最近命中 0.9s
    fused = fusion.resolve(_world(), late, tracks)
    item = fused.monsters[0]
    if item["attackable"] or item["gate_reason"] != "stale_observation":
        raise AssertionError(f"超时目标必须禁攻: {item}")
    return f"obs_age={item['obs_age']:.2f}s -> stale_observation"


def live_to_dying_cross_class() -> str:
    """live→dying 跨类应续原 track_id，死亡态不复活且缩短回收。"""
    tracker = MonsterTracker(params=_mot_params(), dying_ids={9})
    first = tracker.update(_packet([_monster(700.0, cls=0)], 1.0))
    if len(first) != 1:
        raise AssertionError(f"首帧应建 1 条活怪轨迹: {first}")
    dying_det = _monster(700.0, cls=9)  # state=live 但 cls 属于 dying_ids
    second = tracker.update(_packet([dying_det], 1.0 + _FRAME))
    if len(second) != 1 or second[0]["track_id"] != first[0]["track_id"]:
        raise AssertionError(f"dying 类应关联旧 live 轨迹而不是裂轨: {second}")
    if second[0]["state"] != "dying" or tracker.created != 1:
        raise AssertionError(f"跨类关联后应单向转 dying 且不新建轨迹: {second} created={tracker.created}")
    # 闪帧又识别为 live：死亡态单向收敛，不得复活
    back_live = _monster(700.0, cls=0)
    third = tracker.update(_packet([back_live], 1.0 + 2 * _FRAME))
    if third[0]["state"] != "dying":
        raise AssertionError(f"dying 轨迹不得复活为 live: {third}")
    # 另一个不带 dying_ids 的 tracker：item state=dying 也应能跨类关联
    plain = _tracker()
    plain.update(_packet([_monster(700.0, cls=0)], 1.0))
    item_dying = _monster(700.0, cls=9)
    item_dying["state"] = "dying"
    linked = plain.update(_packet([item_dying], 1.0 + _FRAME))
    if len(linked) != 1 or linked[0]["track_id"] != 1 or linked[0]["state"] != "dying":
        raise AssertionError(f"item.state=dying 应跨类关联旧轨迹: {linked}")
    # dying_recycle_sec 默认取 recycle_buffer 一半(测试参数 0.2s)，早于活怪 0.4s 回收
    aged = tracker.update(_packet([], 1.0 + 2 * _FRAME + 0.21))
    if aged or tracker.recycled != 1:
        raise AssertionError(f"dying 轨迹应按更短保留窗回收: aged={aged} recycled={tracker.recycled}")
    return "live→dying 续 track_id、死亡态不复活、dying 轨迹缩短回收"


def _batch_packet(detections, packet_ts: float, *, batch_ts: float, batch_fid: int, reset_reason: str = "") -> ObservationPacket:
    packet = _packet(detections, packet_ts)
    packet.vision.batch_ts = float(batch_ts)
    packet.vision.batch_frame_id = int(batch_fid)
    packet.vision.reset_reason = reset_reason
    return packet


def same_batch_reuse_keeps_freshness() -> str:
    """60Hz 复用同一 YOLO 批次：既不算漏检也不续命，融合仍可攻击。"""
    tracker = _tracker()
    first = tracker.update(_batch_packet([_monster(700.0, ts=1.0)], 1.0, batch_ts=1.0, batch_fid=1))
    if first[0]["hits"] != 1 or first[0]["misses"] != 0:
        raise AssertionError(f"首帧命中计数错误: {first}")
    packet = None
    tracks = first
    for step in range(1, 4):
        packet = _batch_packet(
            [_monster(700.0, ts=1.0)],
            1.0 + step * _FRAME,
            batch_ts=1.0,
            batch_fid=1,
        )
        tracks = tracker.update(packet)
        if tracks[0]["misses"] != 0 or tracks[0]["extrapolated"]:
            raise AssertionError(f"同批次桥接帧不得变成漏检/外推: step={step} {tracks}")
        if tracks[0]["hits"] != 1 or abs(tracks[0]["obs_ts"] - 1.0) > 1e-9:
            raise AssertionError(f"同批次桥接帧不得刷新命中统计: step={step} {tracks}")
    fused = _fusion_full().resolve(_world(), packet, tracks)
    target = fused.monsters[0]
    if not target["attackable"] or target["gate_reason"]:
        raise AssertionError(f"同批次复用帧在 max_obs_age 内应保持可攻击: {target}")
    if not target["is_fresh"] or target["extrapolated"]:
        raise AssertionError(f"同批次复用帧应保持 fresh 且非外推: {target}")
    # batch_rebased 即使坐标相同也必须记为漏检
    rebased_packet = _batch_packet(
        [_monster(700.0, ts=1.0)], 1.0 + 4 * _FRAME, batch_ts=1.0, batch_fid=1, reset_reason="batch_rebased"
    )
    rebased = tracker.update(rebased_packet)
    if rebased[0]["misses"] != 1 or not rebased[0]["extrapolated"]:
        raise AssertionError(f"batch_rebased 必须 misses+1/extrapolated: {rebased}")
    if rebased[0]["hits"] != 1 or abs(rebased[0]["obs_ts"] - 1.0) > 1e-9:
        raise AssertionError(f"batch_rebased 不得刷新 hits/obs_ts: {rebased}")
    return "同批次复用不增 misses/不续命且融合可攻击；batch_rebased 正常累计漏检"


def reset_accepts_lower_batch_fid() -> str:
    """reset 清空上一批 frame/ts，切图后 frame_id 重新从 1 开始不得误判 stale。"""
    tracker = _tracker()
    tracker.update(_batch_packet([_monster(700.0, ts=1.0)], 1.0, batch_ts=1.0, batch_fid=10))
    tracker.reset()
    packet = _batch_packet([_monster(700.0, ts=1.1)], 1.1, batch_ts=1.1, batch_fid=1)
    tracks = tracker.update(packet)
    if len(tracks) != 1 or tracks[0]["misses"] != 0 or tracks[0]["hits"] != 1:
        raise AssertionError(f"reset 后较小 frame_id 新批次应正常接纳: {tracks}")
    if tracks[0]["extrapolated"]:
        raise AssertionError(f"reset 后新批次不得被标外推: {tracks}")
    return "reset 清空批次游标，新 batch_frame_id=1 正常接纳"


def reset_clears() -> str:
    tracker = _tracker()
    tracker.update(_packet([_monster(700.0)], 1.0))
    if not tracker.tracks:
        raise AssertionError("应先有轨迹")
    tracker.reset()
    if tracker.tracks:
        raise AssertionError("reset 必须清空轨迹（切图防串轨）")
    tracks = tracker.update(_packet([_monster(700.0)], 2.0))
    if tracks[0]["track_id"] != 2:
        raise AssertionError(f"reset 后 track_id 应继续递增而非复用: {tracks[0]['track_id']}")
    return "切图清空轨迹，track_id 不复用"


# ---------------------------------------------------------------------------
# 契约 / 纯度
# ---------------------------------------------------------------------------


def config_loads() -> str:
    params = load_mot_params()
    tracker = MonsterTracker(params=params)
    if tracker is None:
        raise AssertionError("真实配置应可构造")
    try:
        MonsterTracker(params={"assoc_distance_px": 1})
    except ValueError as exc:
        if "缺少字段" not in str(exc):
            raise AssertionError(f"缺字段应报「缺少字段」: {exc}")
    else:
        raise AssertionError("缺字段必须报错，不得兜底默认值")
    return "真实配置可加载；缺字段直接报错"


def purity() -> str:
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


_OFFLINE_TESTS = (
    ("spawn", spawn_and_associate),
    ("split", split_targets),
    ("class", class_isolation),
    ("blink", blink_keeps_id),
    ("extrapolate", extrapolation_moves_and_freezes_obs),
    ("decay", decay_slows_extrapolation),
    ("recycle_new", recycle_new_track),
    ("recycle_time", recycle_confirmed_by_time),
    ("death", death_disappears),
    ("dying_cross", live_to_dying_cross_class),
    ("same_batch", same_batch_reuse_keeps_freshness),
    ("reset_batch", reset_accepts_lower_batch_fid),
    ("fusion_ok", fusion_consumes_tracks),
    ("fusion_extrapolated", fusion_blocks_extrapolated),
    ("fusion_stale", fusion_blocks_stale),
    ("reset", reset_clears),
    ("config", config_loads),
    ("purity", purity),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4.4 MOT 自检（离线）")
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
