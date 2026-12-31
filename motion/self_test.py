"""T3.4 运动执行单元测试：不依赖游戏、不依赖截图与硬件。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m motion.self_test
"""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import NAV, KeyRequest, RoutePlan, RouteStep, WorldState
from motion.character_actions import CharacterActions
from motion.navigator import (
    ALIGN,
    CRESTING,
    EXEC,
    IDLE,
    REPLAN,
    SETTLE,
    Navigator,
    load_navigator_params,
    load_teleport_params,
)

_DT = 1.0 / 60.0
# motion 核心禁止依赖的模块：硬件 / 截图 / 其他层。
_FORBIDDEN_IMPORTS = {
    "input",
    "perception",
    "brain",
    "planner",
    "world",
    "cv2",
    "numpy",
    "ctypes",
    "serial",
    "PySide6",
    "windows_capture",
}


def _params(**overrides) -> dict:
    base = load_navigator_params()
    base.update(overrides)
    return base


def _jump_step(
    src_x: float = 100.0,
    src_y: float = 300.0,
    dst_x: float = 260.0,
    dst_y: float = 300.0,
    takeoff: tuple[float, float] | None = (80.0, 120.0),
    land: tuple[float, float] | None = (240.0, 280.0),
    is_static: bool = True,
    action: str = "JUMP",
    rope_id: int | None = None,
    src_plat: int | None = 0,
    dst_plat: int | None = 1,
) -> RouteStep:
    return RouteStep(
        action=action,
        src_plat_id=src_plat,
        dst_plat_id=dst_plat,
        src_x=src_x,
        src_y=src_y,
        dst_x=dst_x,
        dst_y=dst_y,
        takeoff_range=takeoff,
        land_x_range=land,
        launch_span=abs(dst_x - src_x),
        rope_id=rope_id,
        is_static=is_static,
        cost=0.0,
    )


def _world(
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    plat_id: int | None = 0,
    rope_id: int | None = None,
    eff_x: float | None = None,
) -> WorldState:
    return WorldState(
        wx=x,
        wy=y,
        vx=vx,
        vy=vy,
        eff_x=x if eff_x is None else eff_x,
        plat_id=plat_id,
        rope_id=rope_id,
    )


def _drive(nav: Navigator, world_fn, frames: int, dt: float = _DT):
    """连续喂 ``frames`` 帧；``world_fn(step_index, frame)`` 给出当前世界状态。"""
    result = nav.result()
    for index in range(frames):
        result = nav.update(world_fn(result.step_index, index), dt)
        if result.state in (IDLE, REPLAN):
            break
    return result


def _teleport_cfg(**overrides) -> dict:
    """测试用瞬移配置：以真实配置为底，固定相位/冷却便于确定性断言。"""
    cfg = load_teleport_params()
    cfg.update(
        enabled=True,
        key="e",
        horizontal_dist_px=150.0,
        vertical_enabled=True,
        vertical_up_dist_px=150.0,
        vertical_down_dist_px=0.0,
        stand_max_vy_px=40.0,
        min_mp_pct=30.0,
        cooldown_sec=0.6,
        cooldown_min_sec=0.6,
        cooldown_max_sec=0.6,
        press_sec=0.05,
        press_min_sec=0.05,
        press_max_sec=0.05,
        confirm_sec=0.25,
        min_confirm_dist_px=40.0,
        edge_penalty_px=0.0,
        walk_accel_enabled=True,
        walk_min_dist_px=260.0,
        walk_edge_margin_px=30.0,
        walk_speed_scale_min=0.8,
        walk_prefer_margin_px=8.0,
        guard_sec=0.35,
        direction_pre_hold_sec=0.0,
        up_pre_hold_sec=0.0,
        up_post_hold_sec=0.0,
    )
    cfg.update(overrides)
    return cfg


def _teleport_step(
    *,
    src_x: float = 200.0,
    src_y: float = 300.0,
    dst_x: float = 200.0,
    dst_y: float = 150.0,
    takeoff: tuple[float, float] = (190.0, 210.0),
    land: tuple[float, float] = (190.0, 210.0),
    src_plat: int = 0,
    dst_plat: int = 1,
) -> RouteStep:
    return RouteStep(
        action="TELEPORT",
        src_plat_id=src_plat,
        dst_plat_id=dst_plat,
        src_x=src_x,
        src_y=src_y,
        dst_x=dst_x,
        dst_y=dst_y,
        takeoff_range=takeoff,
        land_x_range=land,
        launch_span=abs(dst_x - src_x),
        rope_id=None,
        is_static=True,
        cost=0.0,
    )


# ---------------------------------------------------------------------------
# 动作原语
# ---------------------------------------------------------------------------


def actions_contract() -> str:
    """只产 NAV KeyRequest，绝不触碰 InputService。"""
    actions = CharacterActions(ttl=0.2)
    cases = {
        "walk_left": actions.walk(-1),
        "walk_right": actions.walk(1),
        "walk_stop": actions.walk(0),
        "release": actions.release(),
        "jump": actions.jump(1),
        "walk_jump": actions.walk_and_jump(-1),
        "climb_up": actions.climb(True),
        "climb_down": actions.climb(False),
        "grab": actions.grab(),
    }
    for name, request in cases.items():
        if not isinstance(request, KeyRequest):
            raise AssertionError(f"{name} 未返回 KeyRequest")
        if request.priority != NAV:
            raise AssertionError(f"{name} 优先级应为 NAV({NAV})，实际 {request.priority}")
        if request.ttl != 0.2:
            raise AssertionError(f"{name} ttl 未按配置")
    if cases["walk_left"].keys != ("left",) or cases["walk_right"].keys != ("right",):
        raise AssertionError("方向键名必须与第 6 层一致")
    if cases["walk_jump"].keys != ("left", "alt"):
        raise AssertionError(f"惯性跳应同时按住方向与跳，实际 {cases['walk_jump'].keys}")
    if cases["walk_stop"].keys or cases["release"].keys:
        raise AssertionError("停下/松开必须发空集合")

    # 源码层面确认没有 import input.*
    tree = ast.parse(
        (Path(__file__).resolve().parent / "character_actions.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    raise AssertionError(f"character_actions 不得 import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in _FORBIDDEN_IMPORTS:
                raise AssertionError(f"character_actions 不得 from {node.module}")
    return f"{len(cases)} 个原语全部 NAV 优先级、键名一致、无 input.* 依赖"


# ---------------------------------------------------------------------------
# 静态边 / 惯性边
# ---------------------------------------------------------------------------


def static_edge_alignment() -> str:
    """静态边：必须先微步点按降速、停在起跳点，站稳才跳。"""
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=True)]))
    x, vx = 40.0, 0.0
    seen_release = False
    jumped = False
    for _ in range(400):
        result = nav.update(_world(x, 300.0, vx=vx), _DT)
        keys = result.keys
        if "right" in keys:
            vx = min(60.0, vx + 300.0 * _DT)
        elif "left" in keys:
            vx = max(-60.0, vx - 300.0 * _DT)
        else:
            vx *= 0.75  # 松键滑停
            seen_release = True
        x += vx * _DT
        if result.state == EXEC and "alt" in keys:
            jumped = True
            break
        if result.state in (IDLE, REPLAN):
            break
    if not jumped:
        raise AssertionError(f"静态边站稳后应进 EXEC 并起跳（x={x:.0f} vx={vx:.0f}）")
    if not seen_release:
        raise AssertionError("静态边靠近过程应出现松键刹停")
    return f"从 x=40 点按靠近到 x={x:.0f}，松动刹停后 EXEC 起跳"


def static_edge_brakes_first() -> str:
    """静态边已到点但还有速度：必须先松键滑停，不能带着速度起跳。"""
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=True)]))
    result = nav.update(_world(100.0, 300.0, vx=80.0), _DT)
    if result.state != ALIGN or result.keys:
        raise AssertionError(f"到位但未站稳时应 ALIGN+松键，实际 {result.state} {result.keys}")
    result = nav.update(_world(100.0, 300.0, vx=0.0), _DT)
    if result.state != EXEC:
        raise AssertionError(f"速度降下来后应进 EXEC，实际 {result.state}")
    return "到位但 vx=80 时先松键滑停，vx 归零后才进 EXEC"


def static_align_uses_eff_x() -> str:
    """静态边用延迟补偿后的 eff_x 判距离：wx 滞后时也不该继续补点按冲过头。"""
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=True)]))
    # wx=92 按旧逻辑离目标 100 还差 8px（会继续点按），eff_x=100 已到位。
    result = nav.update(_world(92.0, 300.0, vx=0.0, eff_x=100.0), _DT)
    if result.state != EXEC or "alt" not in result.keys:
        raise AssertionError(f"应按 eff_x 判到位并起跳，实际 {result.state} {result.keys}")
    return "wx=92 滞后但 eff_x=100 到位 → 直接 EXEC 起跳"


def static_tap_brakes_before_press() -> str:
    """静态边在点按区里还没慢下来时必须先松键滑停，绝不能边滑边补点按。"""
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=True)]))
    # 安全窗低沿 86 外侧、距目标 16px（在点按区 24px 内）但 vx=134：必须先松键滑停。
    result = nav.update(_world(78.0, 300.0, vx=134.0, eff_x=78.0), _DT)
    if result.state != ALIGN or result.keys:
        raise AssertionError(f"点按区内高速时应先松键滑停，实际 {result.state} {result.keys}")
    result = nav.update(_world(80.0, 300.0, vx=60.0, eff_x=80.0), _DT)
    if result.state != ALIGN or result.keys:
        raise AssertionError(f"未降到 align_vx_stop_px 前不得点按，实际 {result.state} {result.keys}")
    result = nav.update(_world(82.0, 300.0, vx=0.0, eff_x=82.0), _DT)
    if result.state != ALIGN or result.reason != "align_tap" or "right" not in result.keys:
        raise AssertionError(
            f"速度降下来后应点按靠近，实际 {result.state}/{result.reason} {result.keys}"
        )
    return "点按区内高速先松键滑停，vx<=阈值后才开始点按"


def static_takeoff_range_shortcut() -> str:
    """静态 ROPE_GRAB 对准编译器有效起跳窗中点，用「方向+跳+上」斜跳抓绳。"""
    params = _params()
    step = _jump_step(
        src_x=680.0, src_y=-325.0, dst_x=708.0, dst_y=-565.0,
        takeoff=(650.0, 710.0), land=(698.0, 718.0),
        is_static=True, action="ROPE_GRAB", rope_id=3,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    # 偏窗内一侧时应向窗口中点 680 对齐，而不是走到绳轴 708 再垂直跳。
    result = nav.update(_world(658.0, -325.0, vx=0.0, eff_x=658.0), _DT)
    if result.state != ALIGN or "right" not in result.keys:
        raise AssertionError(f"应朝起跳窗中点对齐，实际 {result.state} {result.keys}")
    nav2 = Navigator(params=params)
    nav2.set_plan(RoutePlan(steps=[step]))
    result = nav2.update(_world(680.0, -325.0, vx=0.0, eff_x=680.0), _DT)
    if (
        result.state != EXEC
        or "alt" not in result.keys
        or "up" not in result.keys
        or "right" not in result.keys
    ):
        raise AssertionError(f"窗中点站稳应斜跳抓绳（右+跳+上），实际 {result.state} {result.keys}")
    return "ROPE_GRAB 对准有效起跳窗中点 680，右+跳+上斜跳抓绳"


def inertia_edge_keeps_direction() -> str:
    """惯性边：ALIGN 不停，EXEC 持续按方向键，进窗后叠加 jump。"""
    nav = Navigator(params=_params())
    step = _jump_step(
        is_static=False, takeoff=(600.0, 700.0), src_x=600.0, dst_x=800.0, dst_y=280.0
    )
    nav.set_plan(RoutePlan(steps=[step]))
    x, wy, vy = 420.0, 300.0, 0.0
    states = []
    jumped = False
    for _ in range(400):
        x += 2.0
        if jumped:  # 起跳后向上抬升且仍在上跳段，让起跳确认与 CRESTING 可观测
            wy -= 4.0
            vy = -50.0
        result = nav.update(_world(x, wy, vx=120.0, vy=vy, eff_x=x + 6.0), _DT)
        if "alt" in result.keys:
            jumped = True
        states.append(result.state)
        if result.state == CRESTING:
            break
    if ALIGN in states:
        raise AssertionError("惯性边不应在 ALIGN 停顿等站定")
    if EXEC not in states:
        raise AssertionError("惯性边应进 EXEC 助跑")
    if not jumped:
        raise AssertionError("进起跳窗后应叠加 jump")
    if CRESTING not in states:
        raise AssertionError(f"起跳后应进入 CRESTING，实际 {sorted(set(states))}")
    return "惯性边：不进 ALIGN 停顿，EXEC 助跑 → 进窗叠加 jump → CRESTING"


# ---------------------------------------------------------------------------
# 登顶区间
# ---------------------------------------------------------------------------


def cresting_band() -> str:
    """CRESTING 用有符号区间 dst_y-24 ~ dst_y+8 判到顶。"""
    params = _params()
    top = params["cresting_top_px"]
    bottom = params["cresting_bottom_px"]

    def run(wy: float, plat_id: int | None, vx: float = 0.0):
        nav = Navigator(params=params)
        # 惯性跳：起跳窗就在脚下，dst_y=200
        step = _jump_step(
            is_static=False, src_x=680.0, dst_x=800.0, dst_y=200.0,
            takeoff=(680.0, 760.0), land=(780.0, 820.0),
        )
        nav.set_plan(RoutePlan(steps=[step]))
        nav.update(_world(700.0, 300.0, vx=120.0, eff_x=700.0), _DT)  # ALIGN→EXEC 助跑
        nav.update(_world(710.0, 300.0, vx=120.0, eff_x=710.0), _DT)  # 进窗起跳
        for _ in range(8):  # 等 jump_hold 结束、进入 CRESTING
            result = nav.update(_world(720.0, 260.0, vx=120.0), _DT)
            if result.state == CRESTING:
                break
        return nav, nav.update(_world(760.0, wy, vx=vx, plat_id=plat_id), _DT)

    nav, result = run(200.0 - top - 1.0, None)  # 高于上界
    if result.state != CRESTING:
        raise AssertionError(f"高于上界 {top}px 时应仍在 CRESTING，实际 {result.state}")

    nav, result = run(200.0 + bottom + 1.0, None)  # 低于下界
    if result.state != CRESTING:
        raise AssertionError(f"低于下界 {bottom}px 时应仍在 CRESTING，实际 {result.state}")

    nav, result = run(200.0 - top + 1.0, 1)  # 进入区间
    if result.state != SETTLE:
        raise AssertionError(f"进入 [{200 - top}, {200 + bottom}] 且落对平台应转 SETTLE，实际 {result.state}")
    return f"区间 [{200 - top:.0f}, {200 + bottom:.0f}]：上下界各 1px 外出仍 CRESTING，入界转 SETTLE"


# ---------------------------------------------------------------------------
# 兜底
# ---------------------------------------------------------------------------


def wall_reverse_then_replan() -> str:
    """撞墙：先反拉 wall_reverse_sec，再 REPLAN（不能每帧重置反拉）。"""
    params = _params()
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=False, takeoff=(600.0, 700.0))]))
    reversed_frames = 0
    result = None
    for _ in range(300):
        # 角色卡在 500 不动
        result = nav.update(_world(500.0, 300.0, vx=0.0, eff_x=500.0), _DT)
        if result.reason == "wall_reverse":
            reversed_frames += 1
            if "left" not in result.keys:
                raise AssertionError(f"撞墙反拉应往反方向，实际 {result.keys}")
        if result.state == REPLAN:
            break
    if reversed_frames == 0:
        raise AssertionError("撞墙后应先反拉")
    if result is None or result.state != REPLAN or result.reason != "wall_stuck":
        raise AssertionError(f"反拉结束后应 REPLAN(wall_stuck)，实际 {None if result is None else result.reason}")
    expected = params["wall_reverse_sec"] / _DT
    if not (expected - 4 <= reversed_frames <= expected + 4):
        raise AssertionError(f"反拉帧数应约 {expected:.0f}，实际 {reversed_frames}")
    return f"撞墙 → 反拉 {reversed_frames} 帧（约 {params['wall_reverse_sec']:g}s）→ REPLAN(wall_stuck)"


def stuck_jump_guard() -> str:
    """脱困跳发射后进入保护窗：窗内禁止松键、禁止 REPLAN。

    用「跳出去但一直没落地」的 JUMP 步骤复现：只有 JUMP/DROP 这类步骤才会
    用脱困跳自救；WALK/爬绳卡住必须直接换路（见 walk_climb_stall_replans）。
    """
    params = _params()
    nav = Navigator(params=params)
    step = _jump_step(action="JUMP", takeoff=(80.0, 120.0), dst_x=260.0, dst_y=-100.0)
    nav.set_plan(RoutePlan(steps=[step]))
    guard_frames = 0
    saw_jump = False
    airborne = False
    for _ in range(400):
        result = nav.update(
            _world(100.0, 280.0 if airborne else 300.0, vx=0.0), _DT
        )
        if "alt" in result.keys:
            airborne = True
        if result.reason == "stuck_jump":
            saw_jump = True
            if "alt" not in result.keys:
                raise AssertionError(f"脱困跳必须带 alt，实际 {result.keys}")
            continue
        if saw_jump:
            if result.state == REPLAN:
                raise AssertionError("保护窗内不允许 REPLAN（会把脱困跳掐断）")
            if result.reason != "stuck_jump_wait":
                break  # 保护窗正常结束
            guard_frames += 1
            if guard_frames > params["stuck_jump_wait_sec"] / _DT + 4:
                break
    if not saw_jump:
        raise AssertionError("起跳后卡住应发射脱困跳")
    expected = params["stuck_jump_wait_sec"] / _DT
    if not (expected - 3 <= guard_frames <= expected + 4):
        raise AssertionError(f"保护窗应持续约 {expected:.0f} 帧，实际 {guard_frames}")
    return f"脱困跳后保护窗 {guard_frames} 帧持续按住 alt，窗内无 REPLAN"


def walk_climb_stall_replans() -> str:
    """WALK / 爬绳卡住时不许原地傻跳，必须直接交回上层换路。"""
    params = _params()
    for action, reason in (("CLIMB", "climb_stalled"), ("WALK", "walk_stalled")):
        nav = Navigator(params=params)
        step = _jump_step(action=action, rope_id=0 if action == "CLIMB" else None,
                          src_x=300.0, dst_x=300.0 if action == "CLIMB" else 500.0,
                          src_y=300.0, dst_y=-100.0 if action == "CLIMB" else 300.0,
                          takeoff=None)
        nav.set_plan(RoutePlan(steps=[step]))
        result = None
        jumped = False
        for _ in range(int((params["walk_stall_sec"] + 1.0) / _DT)):
            result = nav.update(_world(300.0, 300.0, vx=0.0, rope_id=0), _DT)
            if "alt" in result.keys:
                jumped = True
            if result.replan:
                break
        if jumped:
            raise AssertionError(f"{action} 卡住时不应按跳（现场表现就是原地傻跳）")
        if result is None or not result.replan:
            raise AssertionError(f"{action} 卡住应 REPLAN，实际 {result}")
        if result.reason != reason:
            raise AssertionError(f"{action} 重规划原因应为 {reason}，实际 {result.reason}")
    return "WALK / CLIMB 卡住均直接 REPLAN，全程不跳"


def walk_long_step_dynamic_timeout() -> str:
    """长距离 WALK 按距离动态放宽超时（带上限）；真卡死仍按 walk_stall_sec 退出。"""
    from dataclasses import replace

    params = _params()
    step = RouteStep(
        action="WALK", src_plat_id=0, dst_plat_id=0,
        src_x=0.0, src_y=300.0, dst_x=2516.0, dst_y=300.0,
        is_static=True, cost=2516.0,
    )
    nav = Navigator(params=params)
    expected = 2516.0 / params["walk_speed_px"] * params["step_timeout_walk_factor"] + params["step_timeout_walk_margin_sec"]
    expected = min(params["step_timeout_walk_max_sec"], max(params["step_timeout_sec"], expected))
    limit = nav._step_timeout_for(step)  # noqa: SLF001
    if abs(limit - expected) > 1e-6 or limit <= 10.0:
        raise AssertionError(f"2516px WALK 动态超时应为 {expected:.2f}s，实际 {limit:.2f}s")
    maxed = nav._step_timeout_for(replace(step, dst_x=10000.0))  # noqa: SLF001
    if abs(maxed - params["step_timeout_walk_max_sec"]) > 1e-6:
        raise AssertionError(f"超长 WALK 应封顶 {params['step_timeout_walk_max_sec']}s，实际 {maxed}")
    for action in ("JUMP", "DOWN_JUMP", "ROPE_GRAB", "CLIMB", "TELEPORT"):
        fixed = nav._step_timeout_for(replace(step, action=action))  # noqa: SLF001
        if abs(fixed - params["step_timeout_sec"]) > 1e-6:
            raise AssertionError(f"{action} 必须保持固定 step_timeout_sec: {fixed}")

    # 持续移动 12s（>10s 固定超时）但仍在动态窗口内：不误报 step_timeout。
    nav.set_plan(RoutePlan(steps=[step]))
    x = 0.0
    result = None
    speed = float(params["walk_speed_px"])
    for _ in range(int(12.0 / _DT)):
        x += speed * _DT
        result = nav.update(_world(x, 300.0, vx=speed, eff_x=x, plat_id=0), _DT)
        if result.replan:
            raise AssertionError(f"长距离 WALK 12s 仍在动态超时内，不应重规划: {result.reason}")
    if result is None or result.state == SETTLE:
        raise AssertionError(f"12s 时不应已完成 2516px 长步: {result}")

    # 同一条长 WALK 真正卡死：仍应按 walk_stall_sec 触发 walk_stalled。
    stuck = Navigator(params=params)
    stuck.set_plan(RoutePlan(steps=[step]))
    result = None
    for _ in range(int((params["walk_stall_sec"] + 1.0) / _DT)):
        result = stuck.update(_world(0.0, 300.0, vx=0.0, plat_id=0), _DT)
        if result.replan:
            break
    if result is None or not result.replan or result.reason != "walk_stalled":
        raise AssertionError(f"长 WALK 卡死应触发 walk_stalled，实际 {result}")
    return (
        f"2516px WALK 动态超时 {limit:.2f}s（上限 {params['step_timeout_walk_max_sec']}s）；"
        "移动 12s 不误报 step_timeout，真卡死 walk_stall_sec 内 REPLAN(walk_stalled)；其他动作保持固定超时"
    )


def watchdog_and_timeout() -> str:
    """0.9s 无进展看门狗（JUMP 卡在空中）与 10s 单步总超时。"""
    params = _params()
    # 看门狗：起跳后一直不落地（只有 JUMP/DROP 才会走脱困跳自救）
    nav = Navigator(params=params)
    step = _jump_step(action="JUMP", takeoff=(80.0, 120.0), dst_x=260.0, dst_y=-100.0)
    nav.set_plan(RoutePlan(steps=[step]))
    ticks = 0
    hit = False
    airborne = False
    for _ in range(300):
        ticks += 1
        result = nav.update(
            _world(100.0, 280.0 if airborne else 300.0, vx=0.0), _DT
        )
        if "alt" in result.keys:
            airborne = True
        if result.reason == "stuck_jump":
            hit = True
            break
    if not hit:
        raise AssertionError("起跳后卡住应触发无进展看门狗")
    expected = params["watchdog_sec"] / _DT + params["jump_hold_sec"] / _DT
    if ticks > expected + 8:
        raise AssertionError(f"看门狗应在约 {expected:.0f} 帧触发，实际 {ticks}")

    # 单步总超时：一直在动（骗过看门狗与撞墙）但永远到不了
    nav = Navigator(params=_params(step_timeout_sec=1.0))
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=False, takeoff=(600.0, 700.0))]))
    x = 0.0
    result = None
    for _ in range(200):
        x += 40.0 * _DT
        result = nav.update(_world(x, 300.0, vx=40.0, eff_x=x), _DT)
        if result.state == REPLAN:
            break
    if result is None or result.state != REPLAN or result.reason != "step_timeout":
        raise AssertionError(f"1s 单步超时应 REPLAN(step_timeout)，实际 {None if result is None else result.reason}")
    return f"脱困跳看门狗 {expected:.0f} 帧触发；单步超时 1s 触发 REPLAN"


def submit_goes_through_callback() -> str:
    """所有 KeyRequest 必须经 submit 回调（交给仲裁器），Navigator 不自己发包。"""
    sent: list[KeyRequest] = []
    nav = Navigator(params=_params(), submit=sent.append)
    nav.set_plan(RoutePlan(steps=[_jump_step(is_static=True)]))
    for _ in range(10):
        nav.update(_world(100.0, 300.0, vx=0.0), _DT)
    if not sent:
        raise AssertionError("应当把 KeyRequest 提交给 submit 回调")
    if any(item.priority != NAV for item in sent):
        raise AssertionError("提交的请求优先级必须是 NAV")
    return f"10 帧提交 {len(sent)} 个 KeyRequest，全部 NAV 优先级"


def plan_progress_and_finish() -> str:
    """多步路线能依次推进并在最后返回 finished。"""
    nav = Navigator(params=_params())
    steps = [
        RouteStep(action="WALK", src_plat_id=0, dst_plat_id=0, src_x=0.0, src_y=300.0,
                  dst_x=120.0, dst_y=300.0, is_static=True, cost=120.0),
        RouteStep(action="WALK", src_plat_id=0, dst_plat_id=0, src_x=120.0, src_y=300.0,
                  dst_x=240.0, dst_y=300.0, is_static=True, cost=120.0),
    ]
    nav.set_plan(RoutePlan(steps=steps))
    x = 0.0
    seen = []
    for _ in range(600):
        x = min(240.0, x + 2.0)
        result = nav.update(_world(x, 300.0), _DT)
        if result.finished:
            break
        seen.append((result.step_index, result.state))
    if not nav.result().finished:
        raise AssertionError("两步走完后应 finished")
    if {item[0] for item in seen} != {0, 1}:
        raise AssertionError(f"应经过两条 step，实际 {sorted({i for i, _ in seen})}")
    return f"{len(seen)} 帧走完 2 步并 finished"


def jsonl_roundtrip() -> str:
    """30s 环形录制 → .jsonl → 回放读回，逐帧一致。"""
    from ui_tools.recording import RingRecorder, load_frames

    recorder = RingRecorder(window_sec=2.0)
    nav = Navigator(params=_params())
    steps = [
        RouteStep(action="WALK", src_plat_id=0, dst_plat_id=0, src_x=0.0, src_y=300.0,
                  dst_x=120.0, dst_y=300.0, is_static=True, cost=120.0),
        RouteStep(action="WALK", src_plat_id=0, dst_plat_id=0, src_x=120.0, src_y=300.0,
                  dst_x=240.0, dst_y=300.0, is_static=True, cost=120.0),
    ]
    nav.set_plan(RoutePlan(steps=steps))
    ts = 100.0
    x = 0.0
    for _ in range(240):  # 4s > 2s 窗口，验证环形淘汰
        ts += _DT
        x = min(240.0, x + 2.0)
        result = nav.update(_world(x, 300.0), _DT)
        recorder.add(
            ts=ts,
            world=_world(x, 300.0),
            step=nav.current_step(),
            nav_state=result.state,
            step_index=result.step_index,
            step_total=result.step_total,
            request=KeyRequest(keys=result.keys, priority=NAV, ttl=0.2),
            map_id=104040000,
            perf={"minimap_ms": 1.5, "obs_lag": 0.165},
            reason=result.reason,
        )

    if len(recorder) >= 240:
        raise AssertionError(f"环形缓冲未淘汰旧帧: {len(recorder)}")
    if recorder.window_span() > 2.0 + _DT * 2:
        raise AssertionError(f"窗口超界: {recorder.window_span():.2f}s")

    required = ("ts", "wx", "wy", "eff_x", "nav_state", "step_index", "keys", "map_id", "obs_lag", "reason")
    with tempfile.TemporaryDirectory() as folder:
        path = recorder.export(Path(folder) / "replay" / "scene.jsonl")
        if not path.is_file():
            raise AssertionError("导出文件不存在")
        frames = load_frames(path)
        if len(frames) != len(recorder):
            raise AssertionError(f"读回帧数不一致 {len(frames)} vs {len(recorder)}")
        if frames != recorder.frames():
            raise AssertionError("读回的帧内容与内存不一致")
        missing = [key for key in required if key not in frames[0]]
        if missing:
            raise AssertionError(f"回放帧缺少字段 {missing}")

        # 坏行不能毁掉整份现场
        broken = Path(folder) / "broken.jsonl"
        broken.write_text(
            path.read_text(encoding="utf-8") + "\n{ broken line\n\n", encoding="utf-8"
        )
        if len(load_frames(broken)) != len(frames):
            raise AssertionError("损坏行应被跳过而不是中断解析")

        # 现场目录数量上限：保留最近 20 个，超出删最旧，keep 指定的文件受保护。
        from ui_tools.recording import prune_replays

        keep_dir = Path(folder) / "prune"
        keep_dir.mkdir()
        base_time = 1_700_000_000.0
        for index in range(24):
            item = keep_dir / f"scene_{index:02d}.jsonl"
            item.write_text("{}\n", encoding="utf-8")
            os.utime(item, (base_time + index, base_time + index))
        kept = keep_dir / "scene_00.jsonl"  # 故意把最旧的设为 keep，验证保护
        removed = prune_replays(keep_dir, 20, keep=kept)
        remaining = sorted(path.name for path in keep_dir.glob("*.jsonl"))
        if len(remaining) != 20 or len(removed) != 4:
            raise AssertionError(f"现场保留数量错误: {len(remaining)} / removed={len(removed)}")
        if kept.name not in remaining:
            raise AssertionError("keep 指定的现场文件不得被删除")
        if "scene_01.jsonl" in remaining or "scene_04.jsonl" in remaining:
            raise AssertionError(f"最旧现场未被删除: {remaining}")
        if "scene_23.jsonl" not in remaining:
            raise AssertionError(f"最新现场不应被删除: {remaining}")
    return f"环形窗口 {recorder.window_span():.1f}s / {len(recorder)} 帧，.jsonl 往返逐帧一致，坏行可跳过；现场最多保留 20 个"


def module_purity() -> str:
    """motion 核心不得 import 硬件/截图/其他层。"""
    root = Path(__file__).resolve().parent
    problems: list[str] = []
    checked = 0
    for path in sorted(root.glob("*.py")):
        if path.name.endswith("self_test.py"):
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in _FORBIDDEN_IMPORTS:
                    problems.append(f"{path.name}: from {node.module}")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}，无硬件/截图/跨层依赖"


def down_jump_key_sequence() -> str:
    """下跳必须先按 ↓，再叠跳；离台后立刻松 ↓。"""
    params = _params()
    step = _jump_step(
        src_x=100.0, src_y=300.0, dst_x=100.0, dst_y=420.0,
        takeoff=(80.0, 120.0), land=(80.0, 120.0),
        is_static=True, action="DOWN_JUMP",
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    seen_down_only = False
    seen_both = False
    for frame in range(30):
        result = nav.update(_world(100.0, 300.0, vx=0.0, plat_id=0), _DT)
        if result.keys == ("down",):
            seen_down_only = True
        if "down" in result.keys and "alt" in result.keys:
            seen_both = True
            break
    if not seen_down_only:
        raise AssertionError("下跳必须先单独按住 ↓（down_hold_sec）")
    if not seen_both:
        raise AssertionError("↓ 预按后必须叠加跳键")
    if nav.result().keys[0] != "down":
        raise AssertionError(f"↓+跳 的按键集合应同时含 down/alt，实际 {nav.result().keys}")
    # 起跳确认窗内观测尚未反映下落时，wall_window(0.5s) 不得先触发 wall_reverse/REPLAN。
    wall_window = float(params["wall_window_sec"])
    confirm = float(params.get("down_jump_confirm_sec", 0.65))
    probe_sec = min(confirm - 0.03, wall_window + 0.06)
    for _ in range(max(1, int(probe_sec / _DT))):
        waiting = nav.update(_world(100.0, 300.0, vx=0.0, plat_id=0), _DT)
        if waiting.state == REPLAN or "wall" in waiting.reason:
            raise AssertionError(
                f"下跳确认窗内不得先触发撞墙兜底: state={waiting.state} reason={waiting.reason}"
            )
    # 下跳只能在 takeoff_range 内执行；即使只超出几像素（旧 ±align_stop_px 容差）
    # 也必须先对齐回窗内，否则窗边会落到中间的窄台/平台边缘。
    edge_step = _jump_step(
        src_x=100.0, src_y=300.0, dst_x=100.0, dst_y=420.0,
        takeoff=(80.0, 100.0), land=(80.0, 120.0),
        is_static=True, action="DOWN_JUMP",
    )
    edge_nav = Navigator(params=params)
    edge_nav.set_plan(RoutePlan(steps=[edge_step]))
    world = _world(106.0, 300.0, vx=0.0, vy=0.0, plat_id=0)
    for _ in range(5):
        res = edge_nav.update(world, 0.016)
        if "down" in res.keys or "alt" in res.keys:
            raise AssertionError(f"下跳在起跳窗外被触发: keys={res.keys} reason={res.reason}")
    result = nav.update(_world(100.0, 320.0, vx=0.0, plat_id=None), _DT)
    if "down" in result.keys:
        raise AssertionError(f"离台后必须松开 ↓，实际 {result.keys}")
    if result.state != CRESTING:
        raise AssertionError(f"离台后应进 CRESTING，实际 {result.state}")
    # 下跳对齐速度滞回：站稳判定有 enter/exit 回差，临界区间内不反复 brake/tap 震荡。
    hy = Navigator(params=params)
    hy.set_plan(RoutePlan(steps=[step]))
    first = hy.update(_world(75.0, 300.0, vx=0.0, plat_id=0), _DT)
    if first.state != ALIGN or first.reason != "align_tap" or "right" not in first.keys:
        raise AssertionError(f"静止在点按区内应开始点按靠近，实际 {first.state}/{first.reason} {first.keys}")
    held = hy.update(_world(75.5, 300.0, vx=26.0, plat_id=0), _DT)
    if held.state != ALIGN or held.reason != "align_tap" or "right" not in held.keys:
        raise AssertionError(
            f"vx=26 处于 stop(20) 与 exit(34) 回差内应沿用站稳态继续点按，实际 "
            f"{held.state}/{held.reason} {held.keys}"
        )
    # 高速接近起跳窗时按速度提前松键制动，避免冲过边界后再反向走回来。
    approach = Navigator(params=params)
    approach.set_plan(RoutePlan(steps=[step]))
    braking = approach.update(_world(66.0, 300.0, vx=132.0, plat_id=0), _DT)
    if braking.state != ALIGN or braking.reason != "align_coast" or braking.keys:
        raise AssertionError(
            f"高速距起跳窗 14px 时应提前松键滑停，实际 {braking.state}/{braking.reason} {braking.keys}"
        )
    # 制动一旦开始必须保持滑停到低速：不能因滑行降速后阈值缩小又重新走起来。
    still_braking = approach.update(_world(68.0, 300.0, vx=80.0, plat_id=0), _DT)
    if still_braking.reason != "align_coast" or still_braking.keys:
        raise AssertionError(
            f"制动滑行途中应保持松键而不是重新加速，实际 {still_braking.reason} {still_braking.keys}"
        )
    # 进入起跳窗且已站稳：直接进入 ↓+跳 下发，不再贴边反复点按。
    enter = approach.update(_world(84.0, 300.0, vx=8.0, plat_id=0), _DT)
    if enter.state != EXEC or "down" not in enter.keys:
        raise AssertionError(f"进窗站稳应直接进入下跳 EXEC，实际 {enter.state}/{enter.reason} {enter.keys}")
    return "先 ↓ 0.08s → 叠跳 → 离台松 ↓ 进 CRESTING；下跳对齐速度滞回并提前制动保持滑停"


def climb_ends_at_rope_top() -> str:
    """爬绳到绳端即结束（绳端脚底比台面低 2~8px），随后由 WALK 尾步横向走下绳。"""
    params = _params()
    climb = _jump_step(
        src_x=675.0, src_y=215.0, dst_x=675.0, dst_y=-85.0,
        takeoff=(675.0, 675.0), land=(675.0, 675.0),
        is_static=True, action="CLIMB", rope_id=2,
        src_plat=None, dst_plat=17,
    )
    walk = RouteStep(
        action="WALK", src_plat_id=17, dst_plat_id=17,
        src_x=675.0, src_y=-85.0, dst_x=336.0, dst_y=-85.0,
        is_static=True, cost=339.0,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[climb, walk]))
    # 绳顶下方 15px：继续按上爬升。
    climbing = nav.update(_world(675.0, -70.0, vx=0.0, plat_id=None, rope_id=2), _DT)
    if climbing.state != EXEC or "up" not in climbing.keys:
        raise AssertionError(
            f"未到绳端应继续按上，实际 {climbing.state}/{climbing.reason} {climbing.keys}"
        )
    # 到绳端（距台面 7.6px，仍在绳上）：先继续按上收尾 disembark 确保站上台面，再 SETTLE 松键。
    top = nav.update(_world(675.0, -77.4, vx=0.0, plat_id=None, rope_id=2), _DT)
    if top.reason != "climb_disembark" or "up" not in top.keys:
        raise AssertionError(f"到绳端应先按上收尾，实际 {top.state}/{top.reason} {top.keys}")
    settled = None
    for _ in range(int(params["climb_disembark_sec"] / _DT) + 8):
        frame = nav.update(_world(675.0, -77.4, vx=0.0, plat_id=None, rope_id=2), _DT)
        if frame.state == SETTLE:
            settled = frame
            break
    if settled is None or settled.keys:
        raise AssertionError(f" disembark 后应 SETTLE 松键，实际 {None if settled is None else settled.reason}")
    # SETTLE 完成后进入 WALK 尾步：即使还挂在绳上也要横向按左走下绳。
    walk_result = None
    for _ in range(8):
        walk_result = nav.update(_world(675.0, -77.4, vx=0.0, plat_id=None, rope_id=2), _DT)
        if walk_result.state == EXEC and walk_result.reason == "walk":
            break
    if walk_result is None or walk_result.state != EXEC or "left" not in walk_result.keys:
        detail = None if walk_result is None else (walk_result.state, walk_result.reason, walk_result.keys)
        raise AssertionError(f"爬完绳应接 WALK 横向走下绳，实际 {detail}")
    return "绳端(-77.4)结束 CLIMB → disembark 按上 → SETTLE → WALK 左移下绳"


def rope_grab_climb_ends_at_rope_top() -> str:
    """抓绳爬升到绳端即转 SETTLE，交给下一步 WALK 横向下绳；未到绳端继续按上。"""
    params = _params()
    step = _jump_step(
        src_x=336.0, src_y=-85.0, dst_x=336.0, dst_y=-325.0,
        takeoff=(336.0, 336.0), land=(336.0, 336.0),
        is_static=True, action="ROPE_GRAB", rope_id=1,
        src_plat=17, dst_plat=11,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    result = nav.update(_world(336.0, -85.0, vx=0.0, plat_id=17), _DT)
    if "alt" not in result.keys or "up" not in result.keys:
        raise AssertionError(f"应从起跳点抓绳起跳，实际 {result.state}/{result.reason} {result.keys}")
    # 跳起后等 jump_hold 结束进 CRESTING 扫抓。
    for _ in range(8):
        result = nav.update(_world(336.0, -110.0, vx=0.0, plat_id=None), _DT)
        if result.state == CRESTING:
            break
    if result.state != CRESTING:
        raise AssertionError(f"起跳后应进 CRESTING，实际 {result.state}")
    grabbed = nav.update(_world(336.0, -300.0, vx=0.0, plat_id=None, rope_id=1), _DT)
    if grabbed.reason != "crest_climb" or "up" not in grabbed.keys:
        raise AssertionError(f"抓住绳后应持续按上爬升，实际 {grabbed.state}/{grabbed.reason} {grabbed.keys}")
    # 距台面 24.7px（未到绳端）：继续按上。
    climbing = nav.update(_world(336.0, -300.0, vx=0.0, plat_id=None, rope_id=1), _DT)
    if climbing.state != CRESTING or "up" not in climbing.keys:
        raise AssertionError(
            f"未到绳端应继续按上，实际 {climbing.state}/{climbing.reason} {climbing.keys}"
        )
    # 到绳端（距台面 0.7px）：先 disembark 继续按上收尾，再转 SETTLE 松键。
    top = nav.update(_world(336.0, -324.3, vx=0.0, plat_id=None, rope_id=1), _DT)
    if top.reason != "climb_disembark" or "up" not in top.keys:
        raise AssertionError(f"到绳端应先按上收尾，实际 {top.state}/{top.reason} {top.keys}")
    settled = None
    for _ in range(int(params["climb_disembark_sec"] / _DT) + 8):
        frame = nav.update(_world(336.0, -324.3, vx=0.0, plat_id=None, rope_id=1), _DT)
        if frame.state == SETTLE:
            settled = frame
            break
    if settled is None or settled.keys:
        raise AssertionError(f"disembark 后应 SETTLE 松键，实际 {None if settled is None else settled.reason}")
    return "抓绳未到绳端继续按上，到绳端(-324.3) disembark 按上 → SETTLE 松键"


def rope_grab_takeoff_window() -> str:
    """抓绳必须从 takeoff 区间起跳，不能走到平台外的绳轴。"""
    params = _params()
    step = _jump_step(
        src_x=110.0, src_y=300.0, dst_x=300.0, dst_y=100.0,
        takeoff=(90.0, 130.0), land=(300.0, 300.0),
        is_static=True, action="ROPE_GRAB", rope_id=7,
    )
    nav = Navigator(params=params)
    target = nav._align_target(step)
    if abs(target - 110.0) > 1e-6:
        raise AssertionError(f"抓绳对齐目标应是 takeoff 中点 110，实际 {target}")
    nav.set_plan(RoutePlan(steps=[step]))
    jumped_at = None
    for frame in range(60):
        x = 60.0 + frame * 1.0
        result = nav.update(_world(x, 300.0, vx=0.0, plat_id=0), _DT)
        if "alt" in result.keys:
            jumped_at = x
            if "up" not in result.keys:
                raise AssertionError(f"抓绳起跳必须同时按上，实际 {result.keys}")
            break
    if jumped_at is None:
        raise AssertionError("进入 takeoff 区间后应起跳抓绳")
    if jumped_at > 136.0:
        raise AssertionError(f"起跳点越过 takeoff 区间：{jumped_at}")
    # 空中未抓到时进 CRESTING 扫抓；随后抓住绳必须立刻切爬升，不能一直按上挂着。
    in_air = nav.update(_world(110.0, 290.0, plat_id=None, eff_x=110.0), _DT)
    for _ in range(24):
        if in_air.state == CRESTING:
            break
        in_air = nav.update(_world(110.0, 290.0, plat_id=None, eff_x=110.0), _DT)
    if in_air.state != CRESTING:
        raise AssertionError(f"空中应进 CRESTING 扫抓，实际 {in_air.state}")
    grabbed = nav.update(
        _world(110.0, 290.0, plat_id=None, rope_id=7, eff_x=110.0), _DT
    )
    if "up" not in grabbed.keys or grabbed.reason != "crest_climb":
        raise AssertionError(f"抓住绳后应切爬升，实际 {grabbed.keys}/{grabbed.reason}")
    return f"对齐目标=110（不是绳轴 300），起跳 x={jumped_at:.0f} 且含 up；抓住后 crest_climb"


def inertia_speed_guard() -> str:
    """惯性边站进起跳窗但速度不足时，必须先退回助跑起点。"""
    params = _params()
    step = _jump_step(
        src_x=600.0, src_y=300.0, dst_x=800.0, dst_y=280.0,
        takeoff=(600.0, 700.0), land=(780.0, 820.0), is_static=False,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    first = nav.update(_world(650.0, 300.0, vx=0.0, eff_x=650.0), _DT)
    if first.state != ALIGN or first.reason != "runup_insufficient":
        raise AssertionError(
            f"速度不足时应先松键退回 ALIGN(runup_insufficient)，实际 {first}"
        )
    # 下一帧在 ALIGN 中再输出向左走回助跑起点，禁止同帧递归。
    second = nav.update(_world(650.0, 300.0, vx=0.0, eff_x=650.0), _DT)
    if second.state != ALIGN or "left" not in second.keys:
        raise AssertionError(f"下一帧应向左退回助跑起点，实际 {second}")
    # 退回 540（low - runup）后向右助跑，速度满 120 且方向一致才允许起跳。
    x = 650.0
    vx = 0.0
    keys: set[str] = set()
    jumped_at = None
    for _ in range(400):
        if "right" in keys:
            x += 2.0
            vx = 120.0
        elif "left" in keys:
            x -= 2.0
            vx = -120.0
        result = nav.update(_world(x, 300.0, vx=vx, eff_x=x), _DT)
        keys = set(result.keys)
        if "alt" in result.keys:
            jumped_at = x
            break
    if jumped_at is None:
        raise AssertionError("退回助跑后应重新满速起跳")
    if jumped_at < 600.0 - 1e-6:
        raise AssertionError(f"未进入起跳窗就跳了：{jumped_at}")
    return f"650 静止 → ALIGN 左退 → 540 起跑 → x={jumped_at:.0f} 满速起跳"


def jump_not_launched_guard() -> str:
    """起跳键被吞时不得进入 CRESTING 沿台面走出边缘，应松键退回 ALIGN。"""
    params = _params()
    nav = Navigator(params=params)
    step = _jump_step(
        src_x=100.0, src_y=300.0, dst_x=260.0, dst_y=280.0,
        takeoff=(80.0, 120.0), is_static=True,
    )
    nav.set_plan(RoutePlan(steps=[step]))
    saw_jump = False
    guarded = None
    for _ in range(45):
        # 位置与高度始终不变：模拟攻击后摇/受击吞掉 alt，角色实际没有离地
        result = nav.update(_world(100.0, 300.0, vx=0.0, vy=0.0), _DT)
        if "alt" in result.keys:
            saw_jump = True
        if result.reason == "jump_not_launched":
            guarded = result
            if result.state != ALIGN:
                raise AssertionError(f"未起跳应退回 ALIGN，实际 {result.state}")
            if any(key in result.keys for key in ("left", "right")):
                raise AssertionError(f"未起跳时禁止继续按方向键走出平台：{result.keys}")
            break
    if not saw_jump:
        raise AssertionError("应至少发出一次起跳请求")
    if guarded is None:
        raise AssertionError("起跳键被吞后应识别 jump_not_launched 并松开方向键")
    return "起跳未离地 → ALIGN 松键重试（不再进入 CRESTING 沿台面走出边缘）"


def knockback_ignores_air_actions() -> str:
    """所有腾空类动作都必须被击退守卫忽略，尤其是新增的 DOWN_JUMP。"""
    from motion.knockback import KnockbackGuard, load_knockback_params

    profile = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "buff_profile.json").read_text(
            encoding="utf-8"
        )
    )
    params = load_knockback_params(profile["knockback"])
    required = {
        "JUMP",
        "DROP",
        "DOWN_JUMP",
        "CLIMB",
        "CLIMB_DOWN",
        "ROPE_GRAB",
        "ROPE_CHAIN",
        "TELEPORT",
    }
    missing = required - params.ignore_actions
    if missing:
        raise AssertionError(f"击退守卫缺少腾空动作 {sorted(missing)}，会把下跳误判为击退")
    guard = KnockbackGuard(params)
    guard.observe(_world(600.0, -565.0, vx=0.0, vy=0.0, plat_id=5), 10.0, "DOWN_JUMP")
    if guard.observe(_world(600.0, -555.0, vx=0.0, vy=400.0, plat_id=5), 10.1, "DOWN_JUMP"):
        raise AssertionError("DOWN_JUMP 下落帧被误判为击退")
    return f"ignore_actions={sorted(params.ignore_actions)}；DOWN_JUMP 下落不触发"


def knockback_release_cooldown_guard() -> str:
    """守卫释放后经历最小复入冷却，避免下落途中 19ms 内二次触发。"""
    from motion.knockback import KnockbackGuard, load_knockback_params

    profile = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "buff_profile.json").read_text(
            encoding="utf-8"
        )
    )
    params = load_knockback_params(profile["knockback"])
    if params.release_cooldown_sec < 0.4 - 1e-9:
        raise AssertionError(
            f"真实配置 release_cooldown_sec 应 >= 0.4s，实际 {params.release_cooldown_sec}"
        )
    # 强制释放路径（force_exit）：释放后 19ms/30ms 速度仍大也不得复入。
    guard = KnockbackGuard(params)
    guard.observe(_world(600.0, 0.0, vx=0.0, vy=0.0, plat_id=None), 10.0, "WALK")
    if not guard.observe(
        _world(600.0, 40.0, vx=0.0, vy=400.0, plat_id=None), 10.1, "WALK"
    ):
        raise AssertionError("首次速度突变（伴随超过噪声门限的位移）应触发击退守卫")
    if guard.ready(10.14, _world(600.0, 40.0, vx=0.0, vy=400.0, plat_id=None)):
        raise AssertionError("守卫窗刚结束不应立即放行")
    if not guard.ready(10.40, _world(600.0, 40.0, vx=0.0, vy=400.0, plat_id=None)):
        raise AssertionError("force_exit_sec 到期应强制释放")
    if guard.release_cooldown_remaining(10.41) <= 0.4 - 1e-9:
        raise AssertionError("守卫释放后应开启最小复入冷却")
    if guard.observe(
        _world(600.0, 80.0, vx=0.0, vy=670.0, plat_id=None), 10.419, "WALK"
    ):
        raise AssertionError("释放后 19ms 下落中不得二次触发 knockback")
    if guard.observe(
        _world(600.0, 120.0, vx=0.0, vy=557.7, plat_id=None), 10.43, "WALK"
    ):
        raise AssertionError("复入冷却内 30ms 下落中不得二次触发 knockback")
    if not guard.observe(
        _world(600.0, 160.0, vx=0.0, vy=557.7, plat_id=None), 10.87, "WALK"
    ):
        raise AssertionError("复入冷却结束后新的速度突变应正常触发")
    # 正常站稳释放路径同样开启复入冷却。
    stable = KnockbackGuard(params)
    stable.observe(_world(600.0, 0.0, vx=0.0, vy=0.0, plat_id=5), 1.0, "WALK")
    if not stable.observe(
        _world(600.0, 40.0, vx=0.0, vy=400.0, plat_id=5), 1.1, "WALK"
    ):
        raise AssertionError("站稳路径首次突变应触发守卫")
    if not stable.ready(1.14, _world(600.0, 40.0, vx=0.0, vy=0.0, plat_id=5)):
        raise AssertionError("窗内站稳 1 帧应释放守卫")
    if stable.observe(
        _world(600.0, 80.0, vx=0.0, vy=500.0, plat_id=5), 1.16, "WALK"
    ):
        raise AssertionError("站稳释放后的复入冷却内不得立即二次触发")
    return (
        f"release_cooldown_sec={params.release_cooldown_sec:g}s；"
        "force_exit/站稳释放后 19ms/30ms 不二次触发，冷却后恢复正常"
    )


def knockback_y_quantization_jitter_ignored() -> str:
    """小地图 y 量化抖动（单帧 dy≈±20.6 或 dx=0 时的 vy≈±300）不得误触发 knockback。"""
    from motion.knockback import KnockbackGuard, load_knockback_params

    profile = json.loads(
        (Path(__file__).resolve().parent.parent / "config" / "buff_profile.json").read_text(
            encoding="utf-8"
        )
    )
    params = load_knockback_params(profile["knockback"])
    guard = KnockbackGuard(params)
    t = 10.0
    x = 1500.0
    y = 94.0
    guard.observe(_world(x, y, vx=0.0, vy=0.0, plat_id=5), t, "WALK")
    # 复现实机 234339 三种误触发形态：dx=0/dy=0 但 vy=314；dy=-20.6 伴随 vy=-310；
    # 平地行走 dx=24.5 同时 y 单格抖动 dy=-20.6、vy=-330。
    jitter_cases = (
        (0.0, 0.0, -72.9, 314.1),
        (0.0, -20.6, 0.0, -310.2),
        (24.5, -20.6, 0.0, -330.2),
        (0.0, -20.6, 0.0, -322.0),
        (11.8, 0.0, 0.0, -278.3),
    )
    for dx, dy, vx, vy in jitter_cases:
        t += 0.2
        x += dx
        y += dy
        if guard.observe(_world(x, y, vx=vx, vy=vy, plat_id=5), t, "WALK"):
            raise AssertionError(
                f"量化抖动不应触发击退: dx={dx} dy={dy} vx={vx} vy={vy}"
            )
    # 真实击退：速度尖峰且同帧位移超过量化噪声门限 → 仍正常触发。
    t += 0.6
    if not guard.observe(
        _world(x + 10.0, y + 48.0, vx=0.0, vy=520.0, plat_id=5), t, "WALK"
    ):
        raise AssertionError("超过量化噪声位移的垂直速度突变应触发击退")
    return "dy≈20.6/dx=0 的 vy 尖峰均被噪声门限过滤；真实击退（dy=48,vy=520）仍触发"


def teleport_action_contract() -> str:
    """瞬移原语：方向键 + 瞬移键的完整集合、NAV 优先级、键名必须通过 CANONICAL_KEYS 校验。"""
    from input.keymap import CANONICAL_KEYS

    actions = CharacterActions(ttl=0.2, valid_keys=CANONICAL_KEYS)
    right = actions.teleport("e", direction=1)
    left = actions.teleport("e", direction=-1)
    up = actions.teleport("e", vertical=-1)
    down = actions.teleport("e", vertical=1)
    if right.keys != ("right", "e") or left.keys != ("left", "e"):
        raise AssertionError(f"水平瞬移键集合错误: {right.keys} / {left.keys}")
    if up.keys != ("up", "e") or down.keys != ("down", "e"):
        raise AssertionError(f"垂直瞬移键集合错误: {up.keys} / {down.keys}")
    for request in (right, left, up, down):
        if request.priority != NAV or request.ttl != 0.2:
            raise AssertionError(f"瞬移请求优先级/ttl 错误: {request}")
    if actions.direction_only(vertical=-1).keys != ("up",):
        raise AssertionError("方向前置/后置按键原语应只含方向键")
    try:
        actions.teleport("not_a_key")
    except ValueError:
        pass
    else:
        raise AssertionError("非法瞬移键位必须报错")
    return "right/left/up/down + e 完整键集合、方向单键原语、NAV 优先级、非法键拒绝"


def teleport_step_success() -> str:
    """TELEPORT 边：ALIGN 对准→EXEC 向上瞬移→CRESTING 确认位移→落到 dst 进 SETTLE→完成。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    world = _world(200.0, 300.0, plat_id=0)
    launched = nav.update(world, _DT)
    if launched.reason != "teleport" or launched.state != EXEC:
        raise AssertionError(f"进窗站稳后应发向上瞬移: {launched}")
    if launched.keys != ("up", "e"):
        raise AssertionError(f"向上瞬移键集合错误: {launched.keys}")
    confirm = None
    for _ in range(10):
        frame = nav.update(world, _DT)
        if frame.reason == "teleport_confirm_wait":
            confirm = frame
            break
    if confirm is None or confirm.state != CRESTING or confirm.keys:
        raise AssertionError(f"按压结束应松键等待位移确认: {confirm}")
    landed = _world(200.0, 150.0, plat_id=1)
    finished = None
    for _ in range(20):
        frame = nav.update(landed, _DT)
        if frame.finished:
            finished = frame
            break
    if finished is None:
        raise AssertionError("瞬移成功落到 dst 后应完成该步骤")
    # 非向上 TELEPORT 步骤（旧缓存/手写路线）必须立即重规划，不尝试水平或向下瞬移。
    stale = Navigator(params=_params(), teleport=_teleport_cfg())
    stale.set_plan(
        RoutePlan(
            steps=[
                _teleport_step(
                    src_x=200.0,
                    src_y=300.0,
                    dst_x=350.0,
                    dst_y=300.0,
                    land=(340.0, 360.0),
                )
            ]
        )
    )
    stale_res = stale.update(world, _DT)
    if not stale_res.replan or stale_res.reason != "teleport_invalid_step":
        raise AssertionError(f"水平 TELEPORT 图步骤应被拒绝并重规划: {stale_res}")
    return "ALIGN→EXEC(up+e)→确认窗松键→落到 dst 完成；非向上 TELEPORT 步骤立即重规划"


def teleport_confirm_timeout() -> str:
    """确认窗超时仍未位移（受击/后摇/蓝空/卡墙）→ REPLAN 回退普通边。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    world = _world(200.0, 300.0, plat_id=0)
    launched = False
    replan = None
    for _ in range(40):
        result = nav.update(world, _DT)
        if result.reason in ("teleport", "teleport_hold"):
            launched = True
        if result.replan:
            replan = result
            break
    if not launched:
        raise AssertionError("应先发出瞬移按键")
    if replan is None or replan.reason != "teleport_failed":
        raise AssertionError(f"确认窗超时未位移应 REPLAN(teleport_failed): {replan}")
    if nav.plan is not None:
        raise AssertionError("REPLAN 后必须清空旧路线")
    return "确认窗超时未位移 → REPLAN(teleport_failed) 并清空旧路线"


def teleport_unavailable_replans() -> str:
    """MP 不足/总开关不可用时，导航中的 TELEPORT 步骤必须立即 REPLAN，不按瞬移键。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_teleport_available(False)
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    result = nav.update(_world(200.0, 300.0, plat_id=0), _DT)
    if not result.replan or result.reason != "teleport_unavailable":
        raise AssertionError(f"瞬移不可用时应立即 REPLAN: {result}")
    if "e" in result.keys or nav.plan is not None:
        raise AssertionError("不可用时不得发瞬移键，且必须清空旧路线")
    return "瞬移不可用 → 立即 REPLAN(teleport_unavailable)"


def teleport_reset_clears_transient() -> str:
    """reset / 交还重置必须清理瞬移确认窗、起始坐标与冷却，恢复后可立即重新瞬移。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    first = nav.update(_world(200.0, 300.0, plat_id=0), _DT)
    if first.reason != "teleport":
        raise AssertionError(f"首帧应发瞬移: {first}")
    nav.reset_transient_state_on_resume(5.0)
    if nav.plan is not None or nav.state != IDLE:
        raise AssertionError("交还重置应丢弃旧路线并回 IDLE")
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    again = nav.update(_world(200.0, 300.0, plat_id=0), _DT)
    if again.reason != "teleport":
        raise AssertionError(f"重置后瞬移确认窗/冷却应已清理，可立即再次瞬移: {again}")
    nav.reset()
    if nav._teleport_cooldown_until != 0.0:  # noqa: SLF001
        raise AssertionError("reset 应清零瞬移冷却")
    return "交还重置/ reset 清理瞬移瞬态与冷却，恢复后可立即再次瞬移"


def sync_external_clock_single_decrement() -> str:
    """_sync_external_clock(now) 只前移 _now：冷却/保护窗剩余恰好减少 gap（禁止双倍扣减）。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    world = _world(200.0, 300.0, plat_id=0)
    first = nav.update(world, _DT)
    if first.reason != "teleport":
        raise AssertionError(f"首帧应发向上瞬移: {first}")
    cd0 = nav.teleport_cooldown_remaining()
    gd0 = nav.teleport_guard_remaining()
    if cd0 <= 0.3 or gd0 <= 0.05:
        raise AssertionError(f"发射后冷却/保护窗应足够做 0.3s 断言: cd={cd0} gd={gd0}")
    ctx = nav._ctx  # noqa: SLF001
    if ctx is None:
        raise AssertionError("发射后应保留步骤上下文")
    progress0 = ctx.progress_ts
    stuck0 = ctx.stuck_ts
    gap = 0.3
    nav._sync_external_clock(nav._now + gap)  # noqa: SLF001
    cd1 = nav.teleport_cooldown_remaining()
    gd1 = nav.teleport_guard_remaining()
    if abs((cd0 - cd1) - gap) > 1e-6:
        raise AssertionError(
            f"冷却应恰好减少 {gap:.2f}s（双倍扣减会变成 {2 * gap:.2f}s）: {cd0:.3f}->{cd1:.3f}"
        )
    if abs((gd0 - gd1) - gap) > 1e-6:
        raise AssertionError(
            f"位移识别窗应恰好减少 {gap:.2f}s: {gd0:.3f}->{gd1:.3f}"
        )
    if abs((ctx.progress_ts - progress0) - gap) > 1e-6 or abs((ctx.stuck_ts - stuck0) - gap) > 1e-6:
        raise AssertionError(
            f"相对锚点应同步前移 {gap:.2f}s: progress {progress0:.3f}->{ctx.progress_ts:.3f} "
            f"stuck {stuck0:.3f}->{ctx.stuck_ts:.3f}"
        )
    return "外部时钟补 gap 后冷却/保护窗剩余恰好减少 gap，相对锚点同步前移（无双重扣减）"


def teleport_stand_gate() -> str:
    """TELEPORT 发射前站稳门禁：空中/挂绳/|vy| 过大时等待 teleport_stand_wait，不发射。"""
    world = _world(200.0, 300.0, plat_id=0)
    cases = (
        ("in_air", _world(200.0, 290.0, plat_id=None)),
        ("on_rope", _world(200.0, 300.0, plat_id=0, rope_id=2)),
        ("vy_fall", _world(200.0, 300.0, vy=180.0, plat_id=0)),
        ("vy_rise", _world(200.0, 300.0, vy=-120.0, plat_id=0)),
    )
    for name, bad_world in cases:
        nav = Navigator(params=_params(), teleport=_teleport_cfg())
        nav.set_plan(RoutePlan(steps=[_teleport_step()]))
        waited = nav.update(bad_world, _DT)
        if waited.reason != "teleport_stand_wait" or waited.state != EXEC:
            raise AssertionError(f"{name} 未站稳时应等待 teleport_stand_wait: {waited}")
        if "e" in waited.keys or waited.keys:
            raise AssertionError(f"{name} 等待期间必须松键不发射瞬移: {waited.keys}")
        launched = None
        for _ in range(5):
            frame = nav.update(world, _DT)
            if frame.reason == "teleport" and frame.keys == ("up", "e"):
                launched = frame
                break
        if launched is None:
            raise AssertionError(f"{name} 落回平台站稳后应正常发射向上瞬移")
    return "空中/挂绳/垂直速度过大等待 teleport_stand_wait 不发射，站稳后正常发射"


def teleport_reset_keeps_active_windows() -> str:
    """交还重置保留未过期的瞬移冷却/位移识别窗，仅清已过期的。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    world = _world(200.0, 300.0, plat_id=0)
    first = nav.update(world, _DT)
    if first.reason != "teleport":
        raise AssertionError(f"首帧应发瞬移: {first}")
    cd0 = nav.teleport_cooldown_remaining()
    gd0 = nav.teleport_guard_remaining()
    if cd0 <= 0.2 or gd0 <= 0.05:
        raise AssertionError(f"发射后应有未过期冷却/保护窗: cd={cd0} gd={gd0}")
    shift = 0.1
    nav.reset_transient_state_on_resume(nav._now + shift)  # noqa: SLF001
    if nav.plan is not None or nav.state != IDLE:
        raise AssertionError("交还重置应丢弃旧路线并回 IDLE")
    cd1 = nav.teleport_cooldown_remaining()
    gd1 = nav.teleport_guard_remaining()
    if abs(cd1 - (cd0 - shift)) > 1e-6:
        raise AssertionError(f"未过期冷却应保留剩余 {cd0 - shift:.3f}s，实际 {cd1:.3f}s")
    if abs(gd1 - (gd0 - shift)) > 1e-6:
        raise AssertionError(f"未过期位移识别窗应保留剩余 {gd0 - shift:.3f}s，实际 {gd1:.3f}s")
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    blocked = nav.update(world, _DT)
    if blocked.reason != "teleport_cooldown_wait" or "e" in blocked.keys:
        raise AssertionError(f"保留冷却期内重置后不得立刻白按瞬移: {blocked}")
    nav.reset_transient_state_on_resume(nav._now + 5.0)  # noqa: SLF001
    if nav.teleport_cooldown_remaining() != 0.0 or nav.teleport_guard_remaining() != 0.0:
        raise AssertionError("已过期的冷却/位移识别窗应被清零")
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    ready = nav.update(world, _DT)
    if ready.reason != "teleport":
        raise AssertionError(f"过期重置后应可立即再次瞬移: {ready}")
    return "交还重置保留未过期冷却/位移识别窗（不白按），过期后清零可立即瞬移"


def walk_teleport_accel() -> str:
    """WALK 长距离瞬移加速：全部条件满足才触发；贴边/距离不足/速度大/无边界/MP 不足均不触发。"""
    params = _params()
    cfg = _teleport_cfg()
    step = RouteStep(
        action="WALK",
        src_plat_id=0,
        dst_plat_id=0,
        src_x=100.0,
        src_y=300.0,
        dst_x=600.0,
        dst_y=300.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=500.0,
        rope_id=None,
        is_static=True,
        cost=500.0,
    )

    def make_nav(bounds=(0.0, 800.0), teleport=None, with_bounds: bool = True):
        nav = Navigator(params=params, teleport=teleport or cfg)
        if with_bounds:
            nav.set_platform_bounds(lambda plat_id: bounds if plat_id == 0 else None)
        nav.set_plan(RoutePlan(steps=[step]))
        return nav

    nav = make_nav()
    first = nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if first.reason != "teleport" or first.keys != ("right", "e"):
        raise AssertionError(f"长距离 WALK 应触发瞬移加速: {first}")
    held = nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if held.reason != "teleport_hold":
        raise AssertionError(f"press_sec 内应保持按住: {held}")
    moved = nav.update(_world(280.0, 300.0, plat_id=0), 0.08)
    if moved.reason != "walk" or moved.keys != ("right",):
        raise AssertionError(f"位移确认成功后应回普通 WALK: {moved}")
    cooling = nav.update(_world(280.0, 300.0, plat_id=0), _DT)
    if cooling.reason != "walk" or "e" in cooling.keys:
        raise AssertionError(f"冷区内不应再次瞬移: {cooling}")
    refired = None
    for _ in range(50):
        frame = nav.update(_world(280.0, 300.0, plat_id=0), 0.02)
        if frame.reason == "teleport":
            refired = frame
            break
    if refired is None:
        raise AssertionError("冷却结束后满足条件应可再次瞬移加速")

    # 贴近平台边缘（瞬移终点距边缘 < walk_edge_margin_px）严格不触发。
    edge_nav = make_nav(bounds=(0.0, 250.0))
    edge = edge_nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if edge.reason != "walk" or "e" in edge.keys:
        raise AssertionError(f"贴边时不得瞬移: {edge}")

    # 剩余距离不足 walk_min_dist_px。
    near_nav = make_nav()
    near = near_nav.update(_world(400.0, 300.0, plat_id=0), _DT)
    if near.reason != "walk" or "e" in near.keys:
        raise AssertionError(f"距离不足时不得瞬移: {near}")

    # 挂绳中不触发同平台瞬移（Maple_xfeat 仅在地面平台行走时介入）。
    rope_nav = make_nav()
    rope_res = rope_nav.update(
        _world(100.0, 300.0, plat_id=0, rope_id=3), _DT
    )
    if rope_res.reason != "walk" or "e" in rope_res.keys:
        raise AssertionError(f"挂绳中不得瞬移: {rope_res}")

    # 站稳门禁：|vy| 超过 stand_max_vy_px（腾空/被击飞瞬间）不得发起水平机会瞬移。
    air_nav = make_nav()
    air_res = air_nav.update(_world(100.0, 300.0, plat_id=0, vy=120.0), _DT)
    if air_res.reason != "walk" or "e" in air_res.keys:
        raise AssertionError(f"|vy|>stand_max_vy_px 时不得触发水平瞬移: {air_res}")

    # 查询不到平台边界时保守不瞬移。
    no_bounds_nav = make_nav(with_bounds=False)
    no_bounds = no_bounds_nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if no_bounds.reason != "walk" or "e" in no_bounds.keys:
        raise AssertionError(f"无平台边界信息时不得瞬移: {no_bounds}")

    # MP 不足（runtime 注入不可用）禁止瞬移。
    mp_nav = make_nav()
    mp_nav.set_teleport_available(False)
    mp_res = mp_nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if mp_res.reason != "walk" or "e" in mp_res.keys:
        raise AssertionError(f"MP 不足时 WALK 不应瞬移: {mp_res}")

    # 瞬移未生效（确认窗超时）→ 立即退回普通 WALK 并进入冷却不连按。
    fail_nav = make_nav()
    launched = fail_nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if launched.reason != "teleport":
        raise AssertionError("应先触发一次瞬移")
    fallback = None
    for _ in range(40):
        frame = fail_nav.update(_world(100.0, 300.0, plat_id=0), _DT)
        if frame.reason == "walk":
            fallback = frame
            break
    if fallback is None or fallback.keys != ("right",):
        raise AssertionError(f"瞬移未生效应退回普通 WALK: {fallback}")
    still_cooling = fail_nav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if still_cooling.reason != "walk":
        raise AssertionError("瞬移失败后应进入短暂冷却，不得连按")
    return "WALK 瞬移满足全部条件才触发；贴边/距离不足/挂绳/无边界/MP 不足均不触发，按键后立即恢复行走"


def teleport_phase_timing() -> str:
    """按键相位机：方向前置→瞬移键→向上后置→确认；WALK 水平瞬移按键后立即恢复行走。"""
    params = _params()
    cfg = _teleport_cfg(
        direction_pre_hold_sec=0.025,
        up_pre_hold_sec=0.03,
        up_post_hold_sec=0.03,
        press_min_sec=0.055,
        press_max_sec=0.075,
        cooldown_min_sec=0.55,
        cooldown_max_sec=0.60,
    )
    nav = Navigator(params=params, teleport=cfg)
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    world = _world(200.0, 300.0, plat_id=0)
    first = nav.update(world, _DT)
    if first.reason != "teleport_pre_hold" or first.keys != ("up",):
        raise AssertionError(f"向上瞬移应先只按上方向键: {first}")
    if nav.teleport_guard_remaining() <= 0.0:
        raise AssertionError("发键后应开启瞬移位移识别窗")
    reasons: list[str] = []
    keys_by_reason: dict[str, tuple[str, ...]] = {}
    cooldown_checked = False
    for _ in range(20):
        frame = nav.update(world, _DT)
        reasons.append(frame.reason)
        keys_by_reason[frame.reason] = frame.keys
        if frame.reason == "teleport" and not cooldown_checked:
            remaining = nav.teleport_cooldown_remaining()
            if not (0.55 - 1e-6 <= remaining <= 0.60 + 1e-6):
                raise AssertionError(f"冷却未落在配置随机区间: {remaining}")
            cooldown_checked = True
        if frame.reason == "teleport_confirm_wait":
            break
    if "teleport" not in reasons or keys_by_reason.get("teleport") != ("up", "e"):
        raise AssertionError(f"前置结束后应发 up+e，实际 reasons={reasons}")
    if not cooldown_checked:
        raise AssertionError("进入瞬移按键阶段时应设置随机冷却")
    if "teleport_hold" not in reasons or keys_by_reason.get("teleport_hold") != ("up", "e"):
        raise AssertionError(f"按压阶段应保持 up+e，实际 reasons={reasons}")
    if "teleport_post_hold" not in reasons or keys_by_reason.get("teleport_post_hold") != ("up",):
        raise AssertionError(f"向上按键结束后应仅保持上方向键，实际 reasons={reasons}")
    if "teleport_confirm_wait" not in reasons or keys_by_reason.get("teleport_confirm_wait") != ():
        raise AssertionError(f"后置结束后应松键进入确认窗，实际 reasons={reasons}")

    # 同平台 WALK 水平瞬移：方向前置 -> right+e -> 按住 -> 立即回普通 walk。
    walk_step = RouteStep(
        action="WALK",
        src_plat_id=0,
        dst_plat_id=0,
        src_x=100.0,
        src_y=300.0,
        dst_x=600.0,
        dst_y=300.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=500.0,
        rope_id=None,
        is_static=True,
        cost=500.0,
    )
    wnav = Navigator(params=params, teleport=cfg)
    wnav.set_platform_bounds(lambda plat_id: (0.0, 800.0) if plat_id == 0 else None)
    wnav.set_plan(RoutePlan(steps=[walk_step]))
    pre = wnav.update(_world(100.0, 300.0, plat_id=0), _DT)
    if pre.reason != "teleport_pre_hold" or pre.keys != ("right",):
        raise AssertionError(f"WALK 水平瞬移应先只按右方向键: {pre}")
    press = None
    hold_seen = False
    back_to_walk = None
    walk_reasons: list[str] = []
    for _ in range(30):
        frame = wnav.update(_world(100.0, 300.0, plat_id=0), _DT)
        walk_reasons.append(frame.reason)
        if frame.reason == "teleport" and frame.keys == ("right", "e"):
            press = frame
        elif frame.reason == "teleport_hold" and frame.keys == ("right", "e"):
            hold_seen = True
        if frame.reason == "walk":
            back_to_walk = frame
            break
    if press is None or not hold_seen or back_to_walk is None or back_to_walk.keys != ("right",):
        raise AssertionError(f"WALK 水平瞬移按键后应直接回 walk: {back_to_walk}")
    if "teleport_confirm_wait" in walk_reasons:
        raise AssertionError("WALK 水平瞬移未触发确认等待，不应出现 confirm_wait")
    if wnav.teleport_guard_remaining() <= 0.0:
        raise AssertionError("WALK 水平瞬移结束后 guard_sec 窗口应仍生效")
    return "相位机先后顺序 up→up+e→up→松键确认；WALK 水平瞬移按键序列后直接恢复 walk 且 guard 仍生效"


def teleport_waits_no_false_stall() -> str:
    """TELEPORT 在 EXEC 等冷却/后摇超过 wall_window/watchdog 时不得误判撞墙或无进展。"""
    params = _params()
    wall = float(params.get("wall_window_sec", 0.5))
    watchdog = float(params.get("watchdog_sec", 0.9))
    wait_sec = max(wall, watchdog) + 0.4
    dt = 0.05
    frame_count = int(wait_sec / dt) + 2
    forbidden = {"wall_reverse", "wall_stuck", "teleport_stalled", "step_timeout"}
    world = _world(200.0, 300.0, plat_id=0)

    def run_wait(nav: Navigator, configure) -> list[str]:
        nav.set_plan(RoutePlan(steps=[_teleport_step()]))
        first = nav.update(world, _DT)
        if first.reason != "teleport":
            raise AssertionError(f"首帧应进 EXEC 发瞬移: {first}")
        ctx = nav._ctx  # noqa: SLF001
        if ctx is None:
            raise AssertionError("缺少步骤上下文")
        ctx.jumped = False
        configure(nav)
        reasons: list[str] = []
        for _ in range(frame_count):
            res = nav.update(world, dt)
            reasons.append(res.reason)
            if res.replan or res.reason in forbidden:
                raise AssertionError(f"合规等待被误判: {res.reason}")
        return reasons

    nav = Navigator(params=params, teleport=_teleport_cfg(cooldown_sec=wait_sec + 1.0))
    reasons = run_wait(
        nav, lambda item: setattr(item, "_teleport_cooldown_until", item._now + wait_sec)
    )
    if "teleport_cooldown_wait" not in reasons:
        raise AssertionError(f"EXEC 冷却等待应输出 teleport_cooldown_wait: {set(reasons)}")
    nav2 = Navigator(params=params, teleport=_teleport_cfg())
    reasons2 = run_wait(
        nav2, lambda item: setattr(item, "_jump_block_until", item._now + wait_sec)
    )
    if "teleport_recover_wait" not in reasons2:
        raise AssertionError(f"EXEC 后摇等待应输出 teleport_recover_wait: {set(reasons2)}")
    return f"TELEPORT EXEC 等待冷却/后摇 {wait_sec:.1f}s 无 wall_reverse/teleport_stalled"


def teleport_unsettled_replans() -> str:
    """已位移但 plat_id 持续 None 超过确认窗 → 立即 REPLAN(teleport_unsettled)，不等 step_timeout。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    world = _world(200.0, 300.0, plat_id=0)
    if nav.update(world, _DT).reason != "teleport":
        raise AssertionError("首帧应发瞬移")
    for _ in range(10):
        frame = nav.update(world, _DT)
        if frame.reason == "teleport_confirm_wait":
            break
    else:
        raise AssertionError("应进入 confirm_wait")
    airborne = WorldState(
        wx=200.0, wy=150.0, vx=0.0, vy=0.0, eff_x=200.0, plat_id=None, rope_id=None
    )
    replan = None
    elapsed = 0.0
    for _ in range(30):
        frame = nav.update(airborne, 0.02)
        elapsed += 0.02
        if frame.replan:
            replan = frame
            break
    if replan is None or replan.reason != "teleport_unsettled":
        raise AssertionError(f"位移达标但 plat_id=None 超时应 REPLAN(teleport_unsettled): {replan}")
    if elapsed > 0.5:
        raise AssertionError(f"确认窗超时应立即重规划，不应等 step_timeout: {elapsed:.2f}s")
    if nav.plan is not None:
        raise AssertionError("REPLAN 后必须清空旧路线")
    return "位移达标但 plat_id 持续 None → 确认窗超时立即 REPLAN(teleport_unsettled)"


def teleport_config_reload() -> str:
    """UI 热重载瞬移开关/按键：enabled/key 立即生效且不重建导航器。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg(enabled=False, key="e"))
    if nav.teleport_available:
        raise AssertionError("enabled=false 时瞬移应不可用")
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    blocked = nav.update(_world(200.0, 300.0, plat_id=0), _DT)
    if not blocked.replan or blocked.reason != "teleport_unavailable":
        raise AssertionError(f"关闭态应回退重规划: {blocked}")
    nav.set_teleport_config(_teleport_cfg(enabled=True, key="q"))
    if not nav.teleport_available:
        raise AssertionError("热重载 enabled=true 后瞬移应可用")
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    fired = nav.update(_world(200.0, 300.0, plat_id=0), _DT)
    if fired.reason != "teleport" or fired.keys != ("up", "q"):
        raise AssertionError(f"热重载后应按新按键发瞬移: {fired}")
    return "热重载瞬移开关/按键立即生效（up+q）"


def teleport_cooldown_sync() -> str:
    """暴露瞬移剩余冷却读写接口，供 runtime 在 Combat ↔ Navigator 间同步。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[_teleport_step()]))
    fired = nav.update(_world(200.0, 300.0, plat_id=0), _DT)
    if fired.reason != "teleport":
        raise AssertionError(f"首帧应发瞬移: {fired}")
    remaining = nav.teleport_cooldown_remaining()
    if remaining <= 0.3:
        raise AssertionError(f"瞬移冷却剩余异常: {remaining}")
    other = Navigator(params=_params(), teleport=_teleport_cfg())
    other.set_teleport_cooldown_remaining(remaining)
    other.set_plan(RoutePlan(steps=[_teleport_step()]))
    wait = other.update(_world(200.0, 300.0, plat_id=0), _DT)
    if wait.reason != "teleport_cooldown_wait" or "e" in wait.keys:
        raise AssertionError(f"同步冷却后应等待而不是再次按瞬移: {wait}")
    if other.teleport_cooldown_remaining() <= 0.0:
        raise AssertionError("冷却等待后剩余冷却应递减但未清零")
    return f"瞬移剩余冷却同步 {remaining:.2f}s 后先等待不重复按键"


def mob_guard_ignores_unattackable() -> str:
    """落点等待只把可攻击怪当作 Combat 会清掉的目标；不可攻击/外推怪不白等。"""
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    world = _world(200.0, 300.0, plat_id=0)
    world.monsters = [
        {"dx": 10.0, "dy": 35.0, "attackable": False, "extrapolated": True}
    ]
    if nav._nearby_mob(world):  # noqa: SLF001
        raise AssertionError("不可攻击/外推怪不应触发 landing_wait")
    world.monsters = [{"dx": 10.0, "dy": 35.0, "attackable": True}]
    if not nav._nearby_mob(world):  # noqa: SLF001
        raise AssertionError("可攻击近身怪应触发 landing_wait 等待 Combat 先清怪")
    return "mob_guard 仅对可攻击怪等待，不可攻击目标不造成防僵持白等"


def runup_effx_no_align_exec_recursion() -> str:
    """高速观测滞后：need_runup 与 takeoff_window_past 必须同用 eff_x，禁止同帧无限递归。"""
    step = _jump_step(
        action="ROPE_GRAB",
        src_x=640.0,
        src_y=300.0,
        dst_x=800.0,
        dst_y=150.0,
        takeoff=(640.0, 640.0),
        land=(790.0, 810.0),
        is_static=False,
        rope_id=1,
    )
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[step]))
    nav._ctx.need_runup = True  # noqa: SLF001
    # wx 在助跑起跑点(624=640-runup16)，vx=150 经延迟补偿后 eff_x=654 已越过单点窗外扩边界646。
    world = _world(624.0, 300.0, vx=150.0, eff_x=654.0, plat_id=0)
    result = nav.update(world, _DT)
    if result.reason != "runup_align":
        raise AssertionError(f"应退回助跑对齐而非递归/抖动: {result}")
    if result.keys != ("left",):
        raise AssertionError(f"越过起跳窗后应向左退回助跑点: {result}")
    return "need_runup/takeoff_window_past/对齐方向统一 eff_x，高速滞后不再 ALIGN↔EXEC 递归"


def runup_static_and_past_converges() -> str:
    """非静态 ROPE_GRAB/JUMP 在助跑点静止或刚越窗：无 RecursionError，状态收敛不乒乓。"""
    params = _params()
    runup = float(params["runup_px"])
    for action in ("ROPE_GRAB", "JUMP"):
        step = _jump_step(
            action=action,
            src_x=640.0,
            src_y=300.0,
            dst_x=800.0,
            dst_y=150.0,
            takeoff=(640.0, 640.0),
            land=(790.0, 810.0),
            is_static=False,
            rope_id=1 if action == "ROPE_GRAB" else None,
        )
        # 1) 助跑点静止(vx=0)：本帧只切 EXEC 输出起步方向，下一帧保持 EXEC 行走，不弹回 ALIGN。
        nav = Navigator(params=params)
        nav.set_plan(RoutePlan(steps=[step]))
        nav._ctx.need_runup = True  # noqa: SLF001
        rest = _world(640.0 - runup, 300.0, vx=0.0, eff_x=640.0 - runup, plat_id=0)
        first = nav.update(rest, _DT)
        if first.state != EXEC or first.reason != "runup_start":
            raise AssertionError(f"{action} 助跑点静止应切 EXEC runup_start: {first}")
        second = nav.update(rest, _DT)
        if second.state != EXEC:
            raise AssertionError(f"{action} 助跑起步下一帧应保持 EXEC 行走: {second}")
        # 2) 刚越过起跳窗且静止：退回 ALIGN 后稳定输出回退行走，不递归、不乒乓。
        past_nav = Navigator(params=params)
        past_nav.set_plan(RoutePlan(steps=[step]))
        past_nav._ctx.need_runup = True  # noqa: SLF001
        past = _world(650.0, 300.0, vx=0.0, eff_x=650.0, plat_id=0)
        for _ in range(3):
            res = past_nav.update(past, _DT)
            if res.state != ALIGN:
                raise AssertionError(f"{action} 刚越窗后应稳定在 ALIGN 回退: {res}")
        # 3) 正在起跳窗内但静止(vx=0)：弹回 ALIGN 后下一帧回退助跑，不反复 ALIGN↔EXEC。
        inside_nav = Navigator(params=params)
        inside_nav.set_plan(RoutePlan(steps=[step]))
        inside = _world(640.0, 300.0, vx=0.0, eff_x=640.0, plat_id=0)
        first_inside = inside_nav.update(inside, _DT)
        if first_inside.state != ALIGN or first_inside.reason != "runup_insufficient":
            raise AssertionError(
                f"{action} 窗内速度不足应先 ALIGN runup_insufficient: {first_inside}"
            )
        for _ in range(2):
            again = inside_nav.update(inside, _DT)
            if again.state != ALIGN:
                raise AssertionError(f"{action} 速度不足后应保持 ALIGN 回退对齐: {again}")
    return "非静态 ROPE_GRAB/JUMP 助跑点静止/越窗/窗内静止均无递归且状态收敛"


def runup_insufficient_retries_then_replan() -> str:
    """连续助跑速度不足：重试带额外后移，超过上限 replan(runup_failed)，不无限原地蹭。"""
    params = _params(runup_max_retries=3, runup_retry_extra_px=20.0)
    step = _jump_step(
        action="ROPE_GRAB",
        src_x=640.0,
        src_y=300.0,
        dst_x=800.0,
        dst_y=150.0,
        takeoff=(640.0, 640.0),
        land=(790.0, 810.0),
        is_static=False,
        rope_id=1,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    x = 560.0
    keys: tuple[str, ...] = ()
    replan = None
    result = None
    for _ in range(3000):
        if "right" in keys:
            x += 60.0 * _DT
            vx = 20.0  # 始终远低于 inertia_vx_floor_px
        elif "left" in keys:
            x -= 60.0 * _DT
            vx = -20.0
        else:
            vx = 0.0
        result = nav.update(_world(x, 300.0, vx=vx, eff_x=x, plat_id=0), _DT)
        keys = tuple(result.keys)
        if result.replan:
            replan = result
            break
    if replan is None or replan.reason != "runup_failed":
        raise AssertionError(
            f"连续助跑速度不足应有限次后 replan(runup_failed)，实际 {result}"
        )
    return "连续 runup_insufficient 带重试后移并在超上限后 replan(runup_failed)，无递归"


def climb_disembark_jitter_hysteresis() -> str:
    """绳顶单帧高度抖动不得清零 disembark_until，也不得在 climb_disembark/climb 间乒乓。"""
    params = _params()
    climb = _jump_step(
        src_x=675.0,
        src_y=215.0,
        dst_x=675.0,
        dst_y=-85.0,
        takeoff=(675.0, 675.0),
        land=(675.0, 675.0),
        is_static=True,
        action="CLIMB",
        rope_id=2,
        src_plat=None,
        dst_plat=17,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[climb]))
    nav.update(_world(675.0, -70.0, vx=0.0, plat_id=None, rope_id=2), _DT)
    top = nav.update(_world(675.0, -77.4, vx=0.0, plat_id=None, rope_id=2), _DT)
    if top.reason != "climb_disembark" or "up" not in top.keys:
        raise AssertionError(f"绳顶应进入 disembark: {top}")
    until_before = float(nav._ctx.disembark_until)  # noqa: SLF001
    # 单帧抖动跌出绳端容差：应保持 disembark 按上，且截止时刻不被清零。
    jitter = nav.update(_world(675.0, -70.0, vx=0.0, plat_id=None, rope_id=2), _DT)
    if jitter.reason != "climb_disembark" or "up" not in jitter.keys:
        raise AssertionError(f"单帧绳端抖动不应退出 disembark: {jitter}")
    if abs(float(nav._ctx.disembark_until) - until_before) > 1e-9:  # noqa: SLF001
        raise AssertionError(
            f"单帧抖动不得重置 disembark_until: {until_before} -> {nav._ctx.disembark_until}"  # noqa: SLF001
        )
    settled = None
    for _ in range(int(params["climb_disembark_sec"] / _DT) + 8):
        frame = nav.update(_world(675.0, -77.4, vx=0.0, plat_id=None, rope_id=2), _DT)
        if frame.state == SETTLE:
            settled = frame
            break
    if settled is None:
        raise AssertionError("抖动恢复后应正常完成 disembark 并进入 SETTLE")
    return "绳顶单帧高度抖动保持 disembark_until 直至到期 SETTLE，不再 disembark↔climb 乒乓"


def teleport_align_walk_tp_limit() -> str:
    """TELEPORT ALIGN 机会瞬移：无进展即停用；有进展也受单步次数上限；WALK 不受限。"""
    cfg = _teleport_cfg(
        horizontal_dist_px=130.0,
        walk_min_dist_px=105.0,
        walk_edge_margin_px=25.0,
        walk_accel_enabled=True,
        cooldown_sec=0.2,
        cooldown_min_sec=0.2,
        cooldown_max_sec=0.2,
    )
    step = _teleport_step(src_x=400.0, takeoff=(390.0, 410.0))

    def make_nav():
        nav = Navigator(
            params=_params(
                teleport_align_max_walk_tp=2, teleport_align_min_progress_px=24.0
            ),
            teleport=cfg,
        )
        nav.set_platform_bounds(lambda plat_id: (0.0, 800.0) if plat_id == 0 else None)
        nav.set_plan(RoutePlan(steps=[step]))
        return nav

    # 1) 角色位置不变（瞬移未缩短距离）：第二次机会被无进展保护拦下，回退普通步行。
    stuck = make_nav()
    launches = 0
    saw_align_walk = False
    for frame in range(160):
        res = stuck.update(_world(0.0, 300.0, plat_id=0), _DT)
        if res.reason == "teleport":
            launches += 1
        if frame > 20 and res.reason == "align_walk":
            saw_align_walk = True
    if launches != 1:
        raise AssertionError(f"原地无进展时只应发起 1 次机会瞬移，实际 {launches}")
    if not saw_align_walk:
        raise AssertionError("无进展停用后应回退普通 align_walk")

    # 2) 每次瞬移都有显著进展：受单步最大机会瞬移次数 2 限制。
    moving = make_nav()
    x = 0.0
    launches = 0
    for _ in range(160):
        res = moving.update(_world(x, 300.0, plat_id=0), _DT)
        if res.reason == "teleport":
            launches += 1
            x += 130.0
    if launches != 2:
        raise AssertionError(f"有进展时单步最多 2 次机会瞬移，实际 {launches}")

    # 3) 普通 WALK 步骤机会瞬移不受此上限影响。
    walk_step = RouteStep(
        action="WALK",
        src_plat_id=0,
        dst_plat_id=0,
        src_x=0.0,
        src_y=300.0,
        dst_x=1000.0,
        dst_y=300.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=1000.0,
        rope_id=None,
        is_static=True,
        cost=1000.0,
    )
    walk_nav = Navigator(
        params=_params(
            teleport_align_max_walk_tp=2, teleport_align_min_progress_px=24.0
        ),
        teleport=cfg,
    )
    walk_nav.set_platform_bounds(lambda plat_id: (0.0, 1200.0) if plat_id == 0 else None)
    walk_nav.set_plan(RoutePlan(steps=[walk_step]))
    walk_launches = 0
    for _ in range(160):
        res = walk_nav.update(_world(0.0, 300.0, plat_id=0), _DT)
        if res.reason == "teleport":
            walk_launches += 1
    if walk_launches <= 2:
        raise AssertionError(f"普通 WALK 机会瞬移不应被 TELEPORT ALIGN 上限限制: {walk_launches}")
    return (
        f"无进展仅 1 次后回退步行；有进展单步封顶 2 次；普通 WALK 仍发起 {walk_launches} 次"
    )


def climb_stall_align_retry_then_replan() -> str:
    """CLIMB 原地卡死先退回对齐换偏移重试一次，仍失败则有限次 replan(climb_stalled)。"""
    params = _params(climb_stall_align_retries=1)
    step = _jump_step(
        action="CLIMB",
        rope_id=0,
        src_x=300.0,
        dst_x=300.0,
        src_y=300.0,
        dst_y=-100.0,
        takeoff=None,
    )
    nav = Navigator(params=params)
    nav.set_plan(RoutePlan(steps=[step]))
    saw_align_retry = False
    result = None
    for _ in range(300):
        result = nav.update(_world(300.0, 300.0, vx=0.0, rope_id=0), _DT)
        if result.state == ALIGN and result.reason == "climb_align_retry":
            saw_align_retry = True
            if result.keys:
                raise AssertionError(f"退回对齐重试必须先松键: {result.keys}")
        if result.replan:
            break
    if not saw_align_retry:
        raise AssertionError("CLIMB 卡死应先退回对齐换偏移重试，而不是立即重规划")
    if result is None or not result.replan or result.reason != "climb_stalled":
        raise AssertionError(f"对齐重试仍卡死应有限次 REPLAN(climb_stalled)，实际 {result}")
    # 同一 Navigator 重复设置同一卡死计划也不得递归/死循环，一次重试后仍退出。
    nav.set_plan(RoutePlan(steps=[step]))
    retries = 0
    result = None
    for _ in range(300):
        result = nav.update(_world(300.0, 300.0, vx=0.0, rope_id=0), _DT)
        if result.reason == "climb_align_retry":
            retries += 1
        if result.replan:
            break
    if retries != 1 or result is None or not result.replan or result.reason != "climb_stalled":
        raise AssertionError(f"重复 CLIMB 卡死应有界退出，实际 retries={retries} {result}")
    return "CLIMB 卡死先退回对齐换偏移 1 次，仍失败有限次 REPLAN(climb_stalled)，无递归"


def teleport_align_near_takeoff_no_walk_accel() -> str:
    """TELEPORT 步骤 ALIGN 距起跳点 src_x 接近一个瞬移步长时禁用机会式 walk_accel。"""
    cfg = _teleport_cfg(
        horizontal_dist_px=130.0,
        walk_min_dist_px=105.0,
        walk_edge_margin_px=25.0,
        walk_accel_enabled=True,
    )
    step = _teleport_step(src_x=200.0, takeoff=(190.0, 210.0))

    def make_nav():
        nav = Navigator(params=_params(), teleport=cfg)
        nav.set_platform_bounds(lambda plat_id: (0.0, 800.0) if plat_id == 0 else None)
        nav.set_plan(RoutePlan(steps=[step]))
        return nav

    # 距 src_x 剩余 100px <= horizontal_dist + margin：禁止触发 walk_accel，不预支 CD。
    near = make_nav()
    near_res = near.update(_world(100.0, 300.0, plat_id=0), _DT)
    if near_res.reason != "align_walk" or "e" in near_res.keys:
        raise AssertionError(f"距起跳点接近瞬移步长时不得发起 walk_accel: {near_res}")
    if near.teleport_cooldown_remaining() > 0.0:
        raise AssertionError("禁止 walk_accel 后不得提前进入瞬移冷却")
    if near.walk_teleport_active():
        raise AssertionError("近起跳点时不应启动水平瞬移按键相位")

    # 剩余 150px 落在 align_tap 扩展门限内(130+8+18=156)：会一跳落进点按区，也禁止。
    tap_zone = make_nav()
    tap_res = tap_zone.update(_world(50.0, 300.0, plat_id=0), _DT)
    if tap_res.reason != "align_walk" or "e" in tap_res.keys:
        raise AssertionError(
            f"剩余距离落入 dist+margin+align_tap 门限内不得发起 walk_accel: {tap_res}"
        )

    # 远距离（剩余 200px）仍保留长距离加速能力。
    far = make_nav()
    far_res = far.update(_world(0.0, 300.0, plat_id=0), _DT)
    if far_res.reason != "teleport" or "e" not in far_res.keys:
        raise AssertionError(f"长距离 ALIGN 仍应允许 walk_accel 加速: {far_res}")
    if not far.walk_teleport_active():
        raise AssertionError("触发 walk_accel 后 active 标志应为真")
    return "TELEPORT ALIGN 近 src_x 禁止 walk_accel 不预支 CD；远距离仍正常加速"


def teleport_align_wide_window_fast_exec() -> str:
    """宽窗向上瞬移：安全窗内（含边界外一个 tap 区）带速即可起手，不再反复 coast 碎步。"""
    step = _teleport_step(
        src_x=300.0, src_y=300.0, dst_x=300.0, dst_y=150.0,
        takeoff=(100.0, 500.0), land=(100.0, 500.0),
    )
    # 安全窗 = 100+60+6 ~ 500-60-6 = [166, 434]；在窗内 vx=50 直接起手。
    nav = Navigator(params=_params(), teleport=_teleport_cfg())
    nav.set_plan(RoutePlan(steps=[step]))
    fast = nav.update(_world(170.0, 300.0, vx=50.0, eff_x=170.0, plat_id=0), _DT)
    if fast.state != EXEC or fast.reason != "teleport" or "e" not in fast.keys:
        raise AssertionError(f"宽窗内低速应直接瞬移起手: {fast}")
    # 安全窗外一个 tap 区（仍在原始窗内深处）低速同样起手，不再点按。
    nav2 = Navigator(params=_params(), teleport=_teleport_cfg())
    nav2.set_plan(RoutePlan(steps=[step]))
    near = nav2.update(_world(150.0, 300.0, vx=40.0, eff_x=150.0, plat_id=0), _DT)
    if near.state != EXEC or near.reason != "teleport" or "e" not in near.keys:
        raise AssertionError(f"安全窗外一个 tap 区低速应直接瞬移起手: {near}")
    # 窗内但速度过高（> teleport_align_exec_vx_px）仍先松键滑停一帧再起手。
    nav3 = Navigator(params=_params(), teleport=_teleport_cfg())
    nav3.set_plan(RoutePlan(steps=[step]))
    hot = nav3.update(_world(200.0, 300.0, vx=200.0, eff_x=200.0, plat_id=0), _DT)
    if hot.state != ALIGN or hot.keys or "e" in hot.keys:
        raise AssertionError(f"宽窗内高速仍应先制动不瞬移: {hot}")
    cooled = nav3.update(_world(204.0, 300.0, vx=60.0, eff_x=204.0, plat_id=0), _DT)
    if cooled.state != EXEC or cooled.reason != "teleport" or "e" not in cooled.keys:
        raise AssertionError(f"制动降到速度门以下应直接瞬移起手: {cooled}")
    return "宽窗向上瞬移窗内/窗边低速即起手，高速先制动一帧后起手，不再 coast→tap 碎步循环"


def down_jump_align_skips_street_mob_wait() -> str:
    """DOWN_JUMP 去下跳点途中不因路边怪 landing_wait，仅落点附近有怪才等。"""
    step = _jump_step(
        src_x=100.0, src_y=300.0, dst_x=100.0, dst_y=420.0,
        takeoff=(80.0, 300.0), land=(80.0, 300.0),
        is_static=True, action="DOWN_JUMP",
    )
    street = {"dx": 10.0, "dy": 0.0}
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[step]))
    world = _world(20.0, 300.0, vx=0.0, eff_x=20.0, plat_id=0)
    world.monsters = (street,)
    res = nav.update(world, _DT)
    if res.reason != "down_align_walk" or "right" not in res.keys:
        raise AssertionError(f"离下跳点还远时路边怪不应触发 landing_wait: {res}")
    # 已在窗内且落点正下方有怪：仍进入 landing_wait 等 Combat 清理。
    drop_mob = {"dx": 0.0, "dy": -90.0}
    nav2 = Navigator(params=_params())
    nav2.set_plan(RoutePlan(steps=[step]))
    world2 = _world(100.0, 300.0, vx=0.0, eff_x=100.0, plat_id=0)
    world2.monsters = (drop_mob,)
    wait = nav2.update(world2, _DT)
    if wait.reason != "landing_wait" or wait.keys:
        raise AssertionError(f"落点附近有怪仍应 landing_wait: {wait}")
    return "DOWN_JUMP 途中路过怪不再停；落点正下方有怪保留 landing_wait"


def down_jump_align_fast_exec_with_margin() -> str:
    """DOWN_JUMP 宽窗内低速且两侧留足下落滑行余量时直接下跳，贴边仍需制动。"""
    step = _jump_step(
        src_x=100.0, src_y=300.0, dst_x=100.0, dst_y=420.0,
        takeoff=(80.0, 300.0), land=(80.0, 300.0),
        is_static=True, action="DOWN_JUMP",
    )
    nav = Navigator(params=_params())
    nav.set_plan(RoutePlan(steps=[step]))
    run = nav.update(_world(160.0, 300.0, vx=40.0, eff_x=160.0, plat_id=0), _DT)
    if run.state != EXEC or run.reason != "down_hold" or "down" not in run.keys:
        raise AssertionError(f"窗中低速且余量足够应直接下跳: {run}")
    edge = Navigator(params=_params())
    edge.set_plan(RoutePlan(steps=[step]))
    bumped = edge.update(_world(85.0, 300.0, vx=40.0, eff_x=85.0, plat_id=0), _DT)
    if bumped.state != ALIGN or bumped.keys or bumped.reason != "down_align_brake":
        raise AssertionError(f"贴窗边余量不足仍应先制动: {bumped}")
    return "DOWN_JUMP 窗中低速带余量直接 ↓+跳；贴边先制动"


_TESTS = (
    ("actions", actions_contract),
    ("teleport_cooldown_sync", teleport_cooldown_sync),
    ("mob_guard", mob_guard_ignores_unattackable),
    ("teleport_action", teleport_action_contract),
    ("teleport_wait_stall", teleport_waits_no_false_stall),
    ("teleport_unsettled", teleport_unsettled_replans),
    ("teleport_reload", teleport_config_reload),
    ("teleport_step", teleport_step_success),
    ("teleport_failed", teleport_confirm_timeout),
    ("teleport_unavailable", teleport_unavailable_replans),
    ("teleport_reset", teleport_reset_clears_transient),
    ("teleport_reset_active", teleport_reset_keeps_active_windows),
    ("teleport_stand_gate", teleport_stand_gate),
    ("clock_sync_single", sync_external_clock_single_decrement),
    ("teleport_phase", teleport_phase_timing),
    ("walk_teleport", walk_teleport_accel),
    ("teleport_align_accel", teleport_align_near_takeoff_no_walk_accel),
    ("teleport_align_exec", teleport_align_wide_window_fast_exec),
    ("down_jump_street_mob", down_jump_align_skips_street_mob_wait),
    ("down_jump_exec_vx", down_jump_align_fast_exec_with_margin),
    ("teleport_align_limit", teleport_align_walk_tp_limit),
    ("runup_effx_recursion", runup_effx_no_align_exec_recursion),
    ("runup_static_converge", runup_static_and_past_converges),
    ("runup_retry_replan", runup_insufficient_retries_then_replan),
    ("climb_disembark_hysteresis", climb_disembark_jitter_hysteresis),
    ("static_align", static_edge_alignment),
    ("static_brake", static_edge_brakes_first),
    ("static_eff_x", static_align_uses_eff_x),
    ("static_tap", static_tap_brakes_before_press),
    ("static_window", static_takeoff_range_shortcut),
    ("inertia", inertia_edge_keeps_direction),
    ("inertia_guard", inertia_speed_guard),
    ("jump_not_launched", jump_not_launched_guard),
    ("down_jump_keys", down_jump_key_sequence),
    ("climb_done", climb_ends_at_rope_top),
    ("rope_grab_takeoff", rope_grab_takeoff_window),
    ("rope_climb_done", rope_grab_climb_ends_at_rope_top),
    ("knockback_air", knockback_ignores_air_actions),
    ("knockback_release_cooldown", knockback_release_cooldown_guard),
    ("knockback_jitter", knockback_y_quantization_jitter_ignored),
    ("cresting", cresting_band),
    ("wall", wall_reverse_then_replan),
    ("guard", stuck_jump_guard),
    ("stall_replan", walk_climb_stall_replans),
    ("walk_long_timeout", walk_long_step_dynamic_timeout),
    ("climb_stall_align_retry", climb_stall_align_retry_then_replan),
    ("watchdog", watchdog_and_timeout),
    ("submit", submit_goes_through_callback),
    ("progress", plan_progress_and_finish),
    ("jsonl", jsonl_roundtrip),
    ("purity", module_purity),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T3.4 运动执行单元测试")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _TESTS:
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
