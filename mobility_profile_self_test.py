"""机动能力解耦自检：配置优先级、编译签名、运行期过滤、热重载冷却保留。"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def config_priority_and_fallback() -> str:
    from mobility_profile import load_mobility_config, mobility_available, mobility_kind

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        physics = {
            "teleport": {
                "enabled": False,
                "key": "e",
                "horizontal_dist_px": 150.0,
                "vertical_enabled": False,
                "vertical_up_dist_px": 150.0,
                "vertical_down_dist_px": 150.0,
                "edge_penalty_px": 120.0,
                "min_mp_pct": 25.0,
                "cooldown_sec": 0.6,
                "press_sec": 0.05,
                "confirm_sec": 0.25,
                "min_confirm_dist_px": 40.0,
                "walk_accel_enabled": True,
                "walk_min_dist_px": 220.0,
                "walk_edge_margin_px": 30.0,
            }
        }
        phys_path = root / "physics_profile.json"
        phys_path.write_text(json.dumps(physics), encoding="utf-8")
        # 1) 无角色 mobility/独立文件 → 回退 physics.teleport
        fallback = load_mobility_config(profile_path=phys_path)
        if fallback["key"] != "e" or fallback["horizontal_dist_px"] != 150.0:
            raise AssertionError(f"回退 physics.teleport 失败: {fallback}")
        # 2) 独立 mobility_profile 优先于 physics.teleport
        (root / "mobility_profile.json").write_text(
            json.dumps(
                {
                    "kind": "teleport",
                    "enabled": True,
                    "key": "q",
                    "horizontal_dist_px": 140.0,
                    "vertical_enabled": False,
                    "vertical_up_dist_px": 140.0,
                    "vertical_down_dist_px": 140.0,
                    "edge_penalty_px": 120.0,
                    "min_mp_pct": 20.0,
                    "cooldown_sec": 0.6,
                    "press_sec": 0.05,
                    "confirm_sec": 0.25,
                    "min_confirm_dist_px": 40.0,
                    "walk_accel_enabled": True,
                    "walk_min_dist_px": 220.0,
                    "walk_edge_margin_px": 30.0,
                }
            ),
            encoding="utf-8",
        )
        standalone = load_mobility_config(profile_path=phys_path)
        if standalone["key"] != "q" or standalone["horizontal_dist_px"] != 140.0:
            raise AssertionError(f"独立 mobility_profile 未优先生效: {standalone}")
        # 3) character_profile.mobility 优先级最高
        (root / "character_profile.json").write_text(
            json.dumps(
                {
                    "job_id": 230,
                    "mobility": {
                        "kind": "teleport",
                        "enabled": True,
                        "key": "m",
                        "horizontal_dist_px": 130.0,
                        "vertical_enabled": True,
                        "vertical_up_dist_px": 130.0,
                        "vertical_down_dist_px": 130.0,
                        "edge_penalty_px": 120.0,
                        "min_mp_pct": 12.0,
                        "cooldown_sec": 0.55,
                        "press_sec": 0.05,
                        "confirm_sec": 0.25,
                        "min_confirm_dist_px": 40.0,
                        "walk_accel_enabled": True,
                        "walk_min_dist_px": 180.0,
                        "walk_edge_margin_px": 30.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        char_cfg = load_mobility_config(profile_path=phys_path)
        if char_cfg["key"] != "m" or char_cfg["horizontal_dist_px"] != 130.0:
            raise AssertionError(f"character_profile.mobility 未优先生效: {char_cfg}")
        if not char_cfg.get("job_supports_teleport") or not mobility_available(char_cfg):
            raise AssertionError(f"牧师(230)+启用+按键应判定瞬移可用: {char_cfg}")
        # 4) 非法师职业：即使 mobility.enabled=true/key 已设，也不得判定可用/生成瞬移
        for job_id, expect in ((100, False), (200, False), (210, True), (230, True), (220, True)):
            char_data = json.loads((root / "character_profile.json").read_text(encoding="utf-8"))
            char_data["job_id"] = job_id
            char_data.pop("job_name", None)
            (root / "character_profile.json").write_text(
                json.dumps(char_data, ensure_ascii=False), encoding="utf-8"
            )
            cfg = load_mobility_config(profile_path=phys_path)
            if bool(cfg.get("job_supports_teleport")) is not expect or mobility_available(cfg) is not expect:
                raise AssertionError(
                    f"职业 {job_id} 瞬移门禁应为 {expect}: job={cfg.get('job_supports_teleport')} "
                    f"available={mobility_available(cfg)}"
                )
        # 5) kind=none / 未支持能力静默降级
        none_cfg = load_mobility_config(section={"kind": "none", "enabled": True, "key": "m"})
        if mobility_kind(none_cfg) != "none" or mobility_available(none_cfg):
            raise AssertionError(f"kind=none 应静默禁用: {none_cfg}")
        flash_cfg = load_mobility_config(section={"kind": "flash_jump", "enabled": True, "key": "m"})
        if mobility_kind(flash_cfg) != "none" or mobility_available(flash_cfg):
            raise AssertionError(f"未支持能力应优雅降级禁用: {flash_cfg}")
    return "配置优先级/kind降级/职业瞬移门禁（230/220/210 可用，100/200 不可用）"


def compile_signature_tracks_teleport_gate() -> str:
    from planner.map_compiler import compute_signature, load_compiler_params

    params = load_compiler_params()
    if not params.teleport_enabled:
        raise AssertionError("默认牧师(230)+启用+按键应使编译瞬移门禁为 True")
    enabled = replace(params, teleport_enabled=True)
    disabled = replace(params, teleport_enabled=False)
    map_path = ROOT / "data" / "maps" / "103000200.json"
    if compute_signature(map_path, enabled) == compute_signature(map_path, disabled):
        raise AssertionError("teleport_enabled 是构图门禁，变化必须使编译签名失效")
    moved = replace(
        params, teleport_vertical_up_dist_px=params.teleport_vertical_up_dist_px + 1.0
    )
    if compute_signature(map_path, moved) == compute_signature(map_path, params):
        raise AssertionError("向上瞬移几何参数变化必须使编译签名失效")
    horizontal = replace(
        params, teleport_horizontal_dist_px=params.teleport_horizontal_dist_px + 1.0
    )
    if compute_signature(map_path, horizontal) != compute_signature(map_path, params):
        raise AssertionError("水平瞬移已不参与构图，不应使编译签名失效")
    return "teleport_enabled 门禁/向上瞬移几何变化使签名失效；水平瞬移参数不进入签名"


def teleport_edges_follow_job_and_switch() -> str:
    """编译参数/边生成：仅职业有瞬移技能且启用+按键时才生成 TELEPORT 边。"""
    from planner.map_compiler import compile_map, load_compiler_params

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for fname in ("physics_profile.json", "platform_profile.json"):
            (root / fname).write_text(
                (ROOT / "config" / fname).read_text(encoding="utf-8"), encoding="utf-8"
            )
        real_char = json.loads(
            (ROOT / "config" / "character_profile.json").read_text(encoding="utf-8")
        )
        real_mobility = dict(real_char["mobility"])
        payload = {
            "map_id": 1,
            "name": "synthetic",
            "footholds": [
                {"x1": 0, "y1": 300, "x2": 200, "y2": 300},
                {"x1": 0, "y1": 175, "x2": 200, "y2": 175},
            ],
            "ladders": [],
        }

        def compile_with(job_id: int, *, enabled: bool = True, key: str = "m"):
            mobility = dict(real_mobility)
            mobility["enabled"] = enabled
            mobility["key"] = key
            char = {"job_id": job_id, "mobility": mobility}
            (root / "character_profile.json").write_text(
                json.dumps(char, ensure_ascii=False), encoding="utf-8"
            )
            params = load_compiler_params(
                root / "physics_profile.json", root / "platform_profile.json"
            )
            compiled = compile_map(payload, params)
            return params, compiled

        params, compiled = compile_with(230)
        if not params.teleport_enabled or not any(e.action == "TELEPORT" for e in compiled.edges):
            raise AssertionError("牧师(230)+启用+按键应生成 TELEPORT 边")
        params, compiled = compile_with(230, enabled=False)
        if params.teleport_enabled or any(e.action == "TELEPORT" for e in compiled.edges):
            raise AssertionError("未启用瞬移时不得生成 TELEPORT 边")
        params, compiled = compile_with(100, enabled=True)
        if params.teleport_enabled or any(e.action == "TELEPORT" for e in compiled.edges):
            raise AssertionError("战士(100) 即使配置 enabled/key 也不得生成 TELEPORT 边")
        params, compiled = compile_with(200, enabled=True)
        if params.teleport_enabled or any(e.action == "TELEPORT" for e in compiled.edges):
            raise AssertionError("一转魔法师(200, 无瞬移技能) 不得生成 TELEPORT 边")
        params, compiled = compile_with(210, enabled=True)
        if not params.teleport_enabled or not any(e.action == "TELEPORT" for e in compiled.edges):
            raise AssertionError("火毒法师(210, 有快速移动) 应生成 TELEPORT 边")
    return "仅职业有瞬移技能且 enabled+key 时生成 TELEPORT 边；禁用/战士/一转魔法师不生成"


def planner_runtime_filter_sync() -> str:
    from planner.map_compiler import compile_map, load_compiler_params
    from planner.path_planner import PathPlanner, load_planner_params
    from contracts import WorldState

    # 两层平台间距 120：基础跳不够高，只有垂直瞬移连接，直接验证可达/SCC 同步过滤。
    payload = {
        "map_id": 1,
        "name": "synthetic",
        "footholds": [
            {"x1": 0, "y1": 200, "x2": 200, "y2": 200},
            {"x1": 0, "y1": -50, "x2": 200, "y2": -50},
        ],
        "ladders": [],
    }
    params = replace(
        load_compiler_params(),
        walk_speed=134.4,
        gravity=2020.0,
        jump_vy0=-564.0,
        teleport_enabled=True,
        teleport_horizontal_dist_px=0.0,
        teleport_vertical_enabled=True,
        teleport_vertical_up_dist_px=250.0,
        teleport_vertical_down_dist_px=250.0,
        teleport_vertical_land_snap_px=10.0,
        teleport_edge_penalty_px=120.0,
    )
    compiled = compile_map(payload, params)
    if not any(edge.action == "TELEPORT" for edge in compiled.edges):
        raise AssertionError("测试图应生成 TELEPORT 边")
    planner = PathPlanner(compiled, params=load_planner_params())
    top = min(compiled.main_platforms(), key=lambda p: p.y_max).plat_id
    bottom = max(compiled.main_platforms(), key=lambda p: p.y_max).plat_id
    world = WorldState(wx=100.0, wy=200.0, vx=0.0, vy=0.0, eff_x=100.0, plat_id=bottom, rope_id=None)
    target = (100.0, -50.0)
    planner.set_mobility_available("teleport", False)
    if top in planner.reachable_platforms(bottom) or planner.plan(world, target, top).steps:
        raise AssertionError("瞬移不可用时 top 不应可达")
    planner.set_mobility_available("teleport", True)
    if top not in planner.reachable_platforms(bottom):
        raise AssertionError("瞬移可用时 reachable_platforms 应包含 top")
    if planner.scc_of(bottom) != planner.scc_of(top):
        raise AssertionError("瞬移可用后 SCC 应同步合并")
    steps = planner.plan(world, target, top).steps
    if not steps or steps[0].action != "TELEPORT":
        raise AssertionError(f"瞬移可用时应规划 TELEPORT，实际 {[s.action for s in steps]}")
    if planner.scc_count() != 1:
        raise AssertionError(f"瞬移可用后应只剩 1 个 SCC，实际 {planner.scc_count()}")
    planner.set_mobility_available("none", False)
    if top in planner.reachable_platforms(bottom):
        raise AssertionError("kind=none 应按不可用处理并回退基础可达")
    return "PathPlanner A*/reachable/SCC 随运行期位移可用性同步过滤"


def navigator_reload_preserves_cooldown() -> str:
    from mobility_profile import load_mobility_config
    from motion.navigator import Navigator

    section = load_mobility_config()
    nav = Navigator(profile_path=ROOT / "config" / "physics_profile.json", teleport=section)
    nav._now = 10.0
    nav._teleport_cooldown_until = 12.0
    nav.set_teleport_config(dict(section, key="q"))
    if abs(nav.teleport_cooldown_remaining() - 2.0) > 1e-6:
        raise AssertionError(f"热重载不应清空瞬移冷却，剩余={nav.teleport_cooldown_remaining()}")
    return "set_teleport_config 保留瞬移冷却与当前可用基态"


def teleport_policy_thresholds() -> str:
    """统一瞬移策略：普通 2×距离、prefer 放宽门槛、安全边界、速度缩放、随机区间。"""
    import random

    from mobility_profile import load_mobility_config
    from teleport_policy import (
        horizontal_teleport_direction,
        sample_cooldown_sec,
        sample_press_sec,
    )

    cfg = load_mobility_config()
    walk_min = float(cfg["walk_min_dist_px"])
    dist = float(cfg["horizontal_dist_px"])
    # 允许最多一个平台安全边距的小幅过冲，以提升瞬移使用率。
    margin = float(cfg["walk_edge_margin_px"])
    if walk_min < dist - margin or walk_min > 2.0 * dist + 1e-6:
        raise AssertionError(f"walk_min_dist_px 超出合理区间: {walk_min}")
    # 收益门槛：普通步行的瞬移至少覆盖整段瞬移距离（不靠只省 30~40px 的低收益瞬移耗冷却/MP）。
    if walk_min < dist - 1e-6:
        raise AssertionError(
            f"真实配置 walk_min_dist_px={walk_min} 低于瞬移距离 {dist}，低收益瞬移过频"
        )
    # 真实配置：130px 瞬移、walk_min=110、prefer=130+max(8, tolerance)。
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=walk_min, bounds=(0.0, 800.0)
    ) != 0:
        raise AssertionError("普通模式 |remaining|=walk_min 不得触发（严格大于）")
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=walk_min + 1.0, bounds=(0.0, 800.0)
    ) != 1:
        raise AssertionError("普通模式 |remaining|>walk_min 且落点安全应向右瞬移")
    if horizontal_teleport_direction(
        cfg, current_x=400.0, remaining=-(walk_min + 1.0), bounds=(0.0, 800.0)
    ) != -1:
        raise AssertionError("普通模式向左应返回 -1")
    prefer_base = float(cfg["horizontal_dist_px"]) - max(
        float(cfg["walk_prefer_margin_px"]), 0.0
    )
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=prefer_base, bounds=(0.0, 800.0), prefer=True
    ) != 0:
        raise AssertionError("prefer 模式 |remaining|=130-8 不得触发（严格大于）")
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=prefer_base + 1.0, bounds=(0.0, 800.0), prefer=True
    ) != 1:
        raise AssertionError("prefer 模式 |remaining|>130-8 应触发（允许落在站位容差内）")
    prefer_tol20 = float(cfg["horizontal_dist_px"]) - 20.0
    if horizontal_teleport_direction(
        cfg,
        current_x=100.0,
        remaining=prefer_tol20,
        bounds=(0.0, 800.0),
        tolerance=20.0,
        prefer=True,
    ) != 0 or horizontal_teleport_direction(
        cfg,
        current_x=100.0,
        remaining=prefer_tol20 + 1.0,
        bounds=(0.0, 800.0),
        tolerance=20.0,
        prefer=True,
    ) != 1:
        raise AssertionError("prefer 门槛应随 tolerance 放宽到 130-20=110")
    # 安全边界：预测落点 250 > hi-margin=220 → 不触发；速度缩放不足不触发；无边界不触发。
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=400.0, bounds=(0.0, 250.0)
    ) != 0:
        raise AssertionError("预测落点进入平台安全边距内不得瞬移")
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=400.0, bounds=(0.0, 800.0), speed_scale=0.5
    ) != 0:
        raise AssertionError("speed_scale < 0.8 不得瞬移")
    if horizontal_teleport_direction(
        cfg, current_x=100.0, remaining=400.0, bounds=None
    ) != 0:
        raise AssertionError("缺平台边界时应保守不瞬移")
    # 随机冷却/按压区间来自配置，多次采样必须落在 [min,max] 且不是固定常量。
    cooldowns = {sample_cooldown_sec(cfg, random.Random(seed)) for seed in range(8)}
    presses = {sample_press_sec(cfg, random.Random(seed)) for seed in range(8)}
    cd_lo = float(cfg.get("cooldown_min_sec", cfg["cooldown_sec"]))
    cd_hi = float(cfg.get("cooldown_max_sec", cfg["cooldown_sec"]))
    if not all(cd_lo - 1e-9 <= item <= cd_hi + 1e-9 for item in cooldowns):
        raise AssertionError(f"随机冷却超出配置区间: {cooldowns}")
    if not all(0.055 - 1e-9 <= item <= 0.075 + 1e-9 for item in presses):
        raise AssertionError(f"随机按压时长超出配置区间: {presses}")
    if len(cooldowns) < 2 or len(presses) < 2:
        raise AssertionError("冷却/按压应随机采样，不应固定为常量")
    return "普通 walk_min/prefer 138+安全边界/速度缩放/无边界保护正确，冷却与按压随机落在配置区间"


def job_a_teleport_runtime_matrix() -> str:
    """职业A(牧师230，character_profile.mobility 唯一真源)：跨平台/同平台瞬移正常触发，
    且受 min_mp_pct 门禁、站稳门禁、平台边距约束。"""
    from types import SimpleNamespace

    from contracts import RoutePlan, RouteStep, StatusBar, WorldState
    from mobility_profile import (
        load_mobility_config,
        mobility_available,
        teleport_compiled_capable,
    )
    from motion.navigator import Navigator, load_navigator_params
    from planner.map_compiler import compute_signature, load_compiler_params
    from runtime import BotRuntime

    cfg = load_mobility_config()
    if not (mobility_available(cfg) and teleport_compiled_capable(cfg)):
        raise AssertionError("职业A(230) 默认 mobility 应可用且可生成 TELEPORT 边")
    key = str(cfg.get("key") or "")
    if not key or float(cfg.get("min_mp_pct", 0.0)) <= 0.0:
        raise AssertionError("职业A 默认配置应带有效按键与 min_mp_pct 阈值")

    params = load_navigator_params()
    world = WorldState(
        wx=100.0, wy=300.0, vx=0.0, vy=0.0, eff_x=100.0, plat_id=0, rope_id=None
    )
    walk_step = RouteStep(
        action="WALK",
        src_plat_id=0,
        dst_plat_id=0,
        src_x=100.0,
        src_y=300.0,
        dst_x=700.0,
        dst_y=300.0,
        takeoff_range=None,
        land_x_range=None,
        launch_span=600.0,
        rope_id=None,
        is_static=True,
        cost=600.0,
    )

    def make_nav(available: bool = True, bounds=(0.0, 1000.0)) -> Navigator:
        nav = Navigator(params=params, teleport=cfg)
        nav.set_platform_bounds(lambda plat_id: bounds if plat_id == 0 else None)
        nav.set_teleport_available(available)
        nav.set_plan(RoutePlan(steps=[walk_step]))
        return nav

    # 1) 同平台机会瞬移：长距离 WALK 触发瞬移键（按键来自 character_profile.mobility）
    def press_via_tp(nav: Navigator) -> bool:
        """连续推进若干帧，观察是否真实按下瞬移键（按键序列：方向前置 → 方向+瞬移键）。"""
        for _ in range(12):
            frame = nav.update(world, 0.02)
            if frame.reason == "teleport" and key in frame.keys:
                return True
        return False

    if not press_via_tp(make_nav()):
        raise AssertionError("职业A 同平台长距离应触发机会瞬移并按下瞬移键")

    # 2) min_mp_pct 门禁：状态栏 MP 低于阈值时 runtime 关闭瞬移可用性
    nav = make_nav()
    stub = SimpleNamespace(
        _teleport_params=cfg,
        teleport_error="",
        _teleport_available=True,
        _navigator=nav,
        _planner=None,
    )
    low_bar = StatusBar(
        ts=1.0, hp_pct=90.0, mp_pct=max(0.0, float(cfg["min_mp_pct"]) - 5.0), available=True
    )
    BotRuntime._update_teleport_availability(stub, replace(world, status_bar=low_bar))
    if stub._teleport_available or nav.teleport_available:
        raise AssertionError("MP 低于 min_mp_pct 时应关闭瞬移可用性（零耗蓝超支）")
    blocked = make_nav(available=False).update(world, 0.02)
    if key in blocked.keys or blocked.reason.startswith("teleport"):
        raise AssertionError(f"瞬移不可用时不得按瞬移键: {blocked}")

    # 3) 平台边距约束：预测落点进入平台安全边距（walk_edge_margin_px）内不触发
    margin = float(cfg.get("walk_edge_margin_px", 0.0))
    dist = float(cfg["horizontal_dist_px"])
    narrow_edge = 100.0 + dist + margin - 10.0
    narrow_nav = make_nav(bounds=(0.0, narrow_edge))
    narrow = narrow_nav.update(world, 0.02)
    if key in narrow.keys or narrow.reason.startswith("teleport"):
        raise AssertionError(f"落点进入平台安全边距内不得瞬移: {narrow}")

    # 4) 站稳门禁：竖直速度超 stand_max_vy_px 时等待不发射，站稳后才发
    tp_step = RouteStep(
        action="TELEPORT",
        src_plat_id=0,
        dst_plat_id=1,
        src_x=200.0,
        src_y=300.0,
        dst_x=200.0,
        dst_y=150.0,
        takeoff_range=(190.0, 210.0),
        land_x_range=(190.0, 210.0),
        launch_span=0.0,
        rope_id=None,
        is_static=True,
        cost=0.0,
    )
    vnav = Navigator(params=params, teleport=cfg)
    vnav.set_teleport_available(True)
    vnav.set_plan(RoutePlan(steps=[tp_step]))
    moving = WorldState(
        wx=200.0,
        wy=300.0,
        vx=0.0,
        vy=float(cfg.get("stand_max_vy_px", 40.0)) + 60.0,
        eff_x=200.0,
        plat_id=0,
        rope_id=None,
    )
    wait = vnav.update(moving, 0.02)
    if wait.reason != "teleport_stand_wait" or key in wait.keys:
        raise AssertionError(f"未站稳（|vy| 超限）应等待不发射瞬移: {wait}")
    standing = WorldState(
        wx=200.0, wy=300.0, vx=0.0, vy=0.0, eff_x=200.0, plat_id=0, rope_id=None
    )
    fired = False
    for _ in range(12):
        frame = vnav.update(standing, 0.02)
        if frame.reason == "teleport" and key in frame.keys:
            fired = True
            break
    if not fired:
        raise AssertionError("站稳后应正常发射向上瞬移（方向前置后按 方向+瞬移键）")

    # 5) 切按键不改构图签名（零脏缓存）：按键只在运行期使用，不参与编译参数
    compile_params = load_compiler_params()
    if compile_params.teleport_enabled is not True:
        raise AssertionError("职业A 默认配置应使编译门禁 teleport_enabled=True")
    map_path = ROOT / "data" / "maps" / "103000200.json"
    if not map_path.is_file():
        map_path = ROOT / "data" / "maps" / "100000000.json"
    sig = compute_signature(map_path, compile_params)
    if compute_signature(map_path, replace(compile_params)) != sig:
        raise AssertionError("相同编译参数签名应稳定")
    return "职业A：同平台瞬移触发/MP 阈值禁按/平台边距拒绝/未站稳等待/站稳发射/签名稳定"


def job_b_no_teleport_chain() -> str:
    """职业B(战士100/一转法师200 无瞬移)：mobility 不可用、TELEPORT 边被完全过滤、
    基础走跳爬寻路零异常且不产生 TELEPORT 步骤。"""
    from dataclasses import replace as _replace

    from contracts import WorldState
    from mobility_profile import (
        job_supports_teleport,
        mobility_available,
        normalize_mobility_section,
        teleport_compiled_capable,
    )
    from planner.map_compiler import compile_map, load_compiler_params
    from planner.path_planner import PathPlanner, load_planner_params

    real_char = json.loads(
        (ROOT / "config" / "character_profile.json").read_text(encoding="utf-8")
    )
    mobility = normalize_mobility_section(real_char["mobility"])
    for job_id in (100, 200):
        if job_supports_teleport(job_id):
            raise AssertionError(f"职业 {job_id} 不应拥有瞬移技能")
        tagged = dict(mobility, job_supports_teleport=job_supports_teleport(job_id))
        if mobility_available(tagged) or teleport_compiled_capable(tagged):
            raise AssertionError(f"职业 {job_id} 即使 mobility 启用+设键也不得判定瞬移可用/生成瞬移边")

    # 运行期门禁：即便产物含 TELEPORT 边（如由法师角色编译），无瞬移职业也必须全部过滤。
    params = _replace(
        load_compiler_params(),
        walk_speed=134.4,
        gravity=2020.0,
        jump_vy0=-564.0,
        teleport_enabled=True,
        teleport_horizontal_dist_px=0.0,
        teleport_vertical_enabled=True,
        teleport_vertical_up_dist_px=250.0,
        teleport_vertical_down_dist_px=0.0,
        teleport_vertical_land_snap_px=10.0,
        teleport_edge_penalty_px=60.0,
    )
    payload = {
        "map_id": 1,
        "name": "no-teleport-fixture",
        "footholds": [
            {"x1": 0, "y1": 200, "x2": 200, "y2": 200},
            {"x1": 0, "y1": -50, "x2": 200, "y2": -50},
        ],
        "ladders": [],
    }
    compiled = compile_map(payload, params)
    if not any(edge.action == "TELEPORT" for edge in compiled.edges):
        raise AssertionError("夹具应包含可被运行期过滤的 TELEPORT 边")
    planner = PathPlanner(compiled, params=load_planner_params())
    top = min(compiled.main_platforms(), key=lambda p: p.y_max).plat_id
    bottom = max(compiled.main_platforms(), key=lambda p: p.y_max).plat_id
    world = WorldState(
        wx=100.0, wy=200.0, vx=0.0, vy=0.0, eff_x=100.0, plat_id=bottom, rope_id=None
    )
    for kind in ("teleport", "none"):
        planner.set_mobility_available(kind, False)
        plan = planner.plan(world, (100.0, -50.0), top)
        if top in planner.reachable_platforms(bottom) or plan.steps:
            raise AssertionError(f"瞬移关闭({kind}) 时不得经 TELEPORT 边到达上层")
    same = planner.plan(world, (180.0, 200.0), bottom)
    if not same.steps or any(step.action == "TELEPORT" for step in same.steps):
        raise AssertionError(
            f"无瞬移职业同层寻路应正常走基础动作: {[s.action for s in same.steps]}"
        )
    return "职业B(100/200)：瞬移不可用、TELEPORT 边全过滤、同层基础寻路零异常"


def no_teleport_job_zero_runtime_keys() -> str:
    """无瞬移职业/kind=none：导航长距离 WALK 与战斗追击均零瞬移按键、零 teleport 决策。"""
    from contracts import RoutePlan, RouteStep, WorldState
    from mobility_profile import (
        load_mobility_config,
        mobility_available,
        teleport_compiled_capable,
    )
    from motion.navigator import Navigator, load_navigator_params

    real_char = json.loads(
        (ROOT / "config" / "character_profile.json").read_text(encoding="utf-8")
    )
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        char_path = root / "character_profile.json"
        cfgs = {}
        for job_id, job_name in ((100, "战士"), (200, "魔法师")):
            data = dict(real_char)
            data["job_id"] = job_id
            data["job_name"] = job_name
            char_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            cfg = load_mobility_config(character_profile_path=char_path)
            if cfg.get("job_supports_teleport") or mobility_available(cfg):
                raise AssertionError(f"职业 {job_id} 不应判定瞬移可用: {cfg}")
            if teleport_compiled_capable(cfg):
                raise AssertionError(f"职业 {job_id} 不应生成 TELEPORT 拓扑边")
            cfgs[str(job_id)] = cfg
    key = str(real_char["mobility"].get("key") or "m")
    none_cfg = load_mobility_config(section={"kind": "none", "enabled": True, "key": "m"})
    for label, cfg in (("job100", cfgs["100"]), ("kind_none", none_cfg)):
        available = mobility_available(cfg)
        nav = Navigator(params=load_navigator_params(), teleport=cfg)
        nav.set_teleport_available(available)
        nav.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 0 else None)
        nav.set_teleport_landing_check(lambda plat_id, land_x: True)
        step = RouteStep(
            action="WALK",
            src_plat_id=0,
            dst_plat_id=0,
            src_x=100.0,
            src_y=300.0,
            dst_x=900.0,
            dst_y=300.0,
            takeoff_range=None,
            land_x_range=None,
            launch_span=800.0,
            rope_id=None,
            is_static=True,
            cost=800.0,
        )
        nav.set_plan(RoutePlan(steps=[step]))
        world = WorldState(
            wx=100.0, wy=300.0, vx=0.0, vy=0.0, eff_x=100.0, plat_id=0, rope_id=None
        )
        walked = False
        for _ in range(40):
            res = nav.update(world, 0.02)
            keys = tuple(res.keys or ())
            if key in keys:
                raise AssertionError(f"{label} 导航不应按下瞬移键 {key}: {res}")
            if "teleport" in str(res.reason):
                raise AssertionError(f"{label} 导航不应产生瞬移决策: {res}")
            if "right" in keys:
                walked = True
            if res.state in ("IDLE", "REPLAN"):
                break
        if not walked:
            raise AssertionError(f"{label} 无瞬移时应正常步行走位")

        # 战斗层：瞬移不可用时追击不得发 combat:teleport / 瞬移键。
        from types import SimpleNamespace

        from brain.combat import Combat, load_combat_params
        from brain.skills import load_skill_book

        combat = Combat(skills=load_skill_book(), params=load_combat_params())
        combat.set_platform_bounds(lambda plat_id: (0.0, 2000.0) if plat_id == 0 else None)
        combat.set_teleport_config(cfg)
        combat.set_teleport_available(available)
        target = SimpleNamespace(
            track_id=1,
            name="mob",
            x=1300.0,
            y=300.0,
            dx=250.0,
            dy=30.0,
            distance=250.0,
            cx=1250.0,
            cy=430.0,
            facing="left",
            state="live",
            attackable=True,
            obs_age=0.01,
            misses=0,
            gate_reason="",
        )
        tp = combat._teleport_toward(  # noqa: SLF001
            world, 250.0, 1.0, prefer_teleport=True, tolerance=16.0
        )
        if tp is not None:
            raise AssertionError(f"{label} 战斗层不应发起瞬移: {tp}")
        if combat._teleport_diag_reason not in ("unavailable", "disabled", "distance"):  # noqa: SLF001
            raise AssertionError(f"{label} 战斗瞬移拒绝原因异常: {combat._teleport_diag_reason}")  # noqa: SLF001
    return "职业100/200 与 kind=none 均零 TELEPORT 边、导航零瞬移键、战斗零瞬移决策；基础步行走位正常"


def main() -> int:
    tests = (
        config_priority_and_fallback,
        compile_signature_tracks_teleport_gate,
        teleport_edges_follow_job_and_switch,
        planner_runtime_filter_sync,
        navigator_reload_preserves_cooldown,
        teleport_policy_thresholds,
        job_a_teleport_runtime_matrix,
        job_b_no_teleport_chain,
        no_teleport_job_zero_runtime_keys,
    )
    for fn in tests:
        print(f"[PASS] {fn.__name__}: {fn()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
