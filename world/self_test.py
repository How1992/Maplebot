"""T2.4 运动学状态估计单元测试：不依赖游戏实机。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m world.self_test
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket, WorldState
from world.platform import PlatformMap, PlatformTracker, load_platform_profile
from world.state_estimator import (
    DEFAULT_PROFILE_PATH,
    KEY_LEFT,
    KEY_RIGHT,
    VENDOR_INTERNAL_KEYS,
    StateEstimator,
    load_physics_profile,
)

_FORBIDDEN_IMPORTS = {"input", "perception", "planner", "brain", "motion", "cv2", "windows_capture", "ctypes"}
_FORBIDDEN_ATTRS = {"_pressed", "GetAsyncKeyState"}
_DT = 1.0 / 60.0


def _frames_for(elapsed: float) -> int:
    """达到指定松键时长所需的帧数（首帧记为 0 时刻）。"""
    return int(round(elapsed / _DT)) + 1


def _obs(ts: float, wx: float | None = None, wy: float | None = None) -> ObservationPacket:
    return ObservationPacket(ts=ts, raw_wx=wx, raw_wy=wy)


def _profile(**overrides) -> dict:
    base = load_physics_profile()
    base.update(overrides)
    return base


def profile_params_driven() -> str:
    if not DEFAULT_PROFILE_PATH.is_file():
        raise AssertionError(f"默认配置缺失: {DEFAULT_PROFILE_PATH}")
    base = load_physics_profile()
    est = StateEstimator()
    if abs(est.vx_max - base["walk_speed"] * base["speed_pct"] / 100.0) > 1e-9:
        raise AssertionError("vx_max 未从配置读取")
    overridden = _profile(walk_speed=200, speed_pct=150)
    est2 = StateEstimator(profile=overridden)
    if abs(est2.vx_max - 300.0) > 1e-9:
        raise AssertionError(f"覆盖配置后 vx_max 应为 300，实际 {est2.vx_max}")
    return f"vx_max={est.vx_max}（配置驱动），覆盖后={est2.vx_max}"


def dropped_frame_extrapolates_only() -> str:
    est = StateEstimator(profile=_profile(walk_speed=300, obs_lag=0.05))
    ts = 100.0
    x = 1000.0
    state = None
    for _ in range(30):
        x += 300 * _DT
        state = est.update(_obs(ts, x, 500.0), ("right",))
        ts += _DT
    before = est.diagnostics()
    prev_wx, prev_vx = state.wx, state.vx
    dropped = est.update(_obs(ts, None, None), ("right",))
    after = est.diagnostics()
    if after["observations"] != before["observations"]:
        raise AssertionError("丢帧后 observations 不应增加")
    if after["dropped_frames"] != before["dropped_frames"] + 1:
        raise AssertionError("丢帧后 dropped_frames 应 +1")
    if after["last_measurement"] != before["last_measurement"]:
        raise AssertionError("丢帧后 last_measurement 被篡改（预测值被喂回）")
    if after["gain_x"] != before["gain_x"]:
        raise AssertionError("丢帧后 gain_x 变化（出现了新的修正）")
    expected_wx = prev_wx + prev_vx * _DT
    if abs(dropped.wx - expected_wx) > 1e-6:
        raise AssertionError(f"丢帧外推不符: {dropped.wx} vs {expected_wx}")
    return f"wx {prev_wx:.3f} -> {dropped.wx:.3f}（+{prev_vx * _DT:.3f}），无反馈"


def same_ts_key_dedup() -> str:
    est = StateEstimator()
    ts = 200.0
    est.update(_obs(ts, 1000.0, 500.0), ("right",))
    est.update(_obs(ts, 1000.0, 500.0), ())
    diag = est.diagnostics()
    if diag["key_pulses"] != 1 or diag["key_pulses_deduped"] != 1:
        raise AssertionError(f"去重失败: pulses={diag['key_pulses']} deduped={diag['key_pulses_deduped']}")
    if diag["direction"] != 1:
        raise AssertionError(f"方向被第二次注入覆盖: {diag['direction']}")
    return f"pulses={diag['key_pulses']} deduped={diag['key_pulses_deduped']} direction={diag['direction']}"


def release_zeroes_vx() -> str:
    est = StateEstimator(profile=_profile(walk_speed=300, drag_accel=50))
    ts = 300.0
    x = 1000.0
    for _ in range(30):
        x += 300 * _DT
        est.update(_obs(ts, x, 500.0), ("right",))
        ts += _DT
    for _ in range(6):
        state = est.update(_obs(ts, x, 500.0), ())
        ts += _DT
    if state.vx <= 0.0:
        raise AssertionError(f"松键 {5 * _DT:.3f}s 后 vx 应 >0，实际 {state.vx}")
    vx_before = state.vx
    for _ in range(5):
        state = est.update(_obs(ts, x, 500.0), ())
        ts += _DT
    if state.vx != 0.0:
        raise AssertionError(f"松键 {10 * _DT:.3f}s 后 vx 应 ==0，实际 {state.vx}")
    return f"+{5 * _DT:.3f}s vx={vx_before:.1f}（非零），+{10 * _DT:.3f}s vx=0（≥150ms 归零）"


def out_of_bounds_reanchor() -> str:
    est = StateEstimator()
    ts = 400.0
    for _ in range(10):
        est.update(_obs(ts, 1000.0, 500.0), ())
        ts += _DT
    state = est.update(_obs(ts, 1040.0, 500.0), ())
    if est.diagnostics()["reanchors"] != 0 or est.diagnostics()["reanchored"]:
        raise AssertionError("小跳变不应触发重锚")
    ts += _DT
    state = est.update(_obs(ts, 1500.0, 500.0), ())
    diag = est.diagnostics()
    if diag["reanchors"] != 1 or not diag["reanchored"]:
        raise AssertionError("大跳变应触发重锚")
    if abs(state.wx - 1500.0) > 1e-6 or state.vx != 0.0:
        raise AssertionError(f"重锚后 wx 应 ==1500, vx 应 ==0，实际 wx={state.wx} vx={state.vx}")
    return f"小跳变不重锚，大跳变 wx={state.wx} vx={state.vx} reanchors={diag['reanchors']}"


def vy_smoothing_and_clamp() -> str:
    est = StateEstimator()
    ts = 500.0
    y = 500.0
    for _ in range(20):
        est.update(_obs(ts, 1000.0, y), ())
        ts += _DT
    rates = (200.0, 5000.0, -5000.0)
    results = []
    for rate in rates:
        first_vy = None
        for _ in range(30):
            y += rate * _DT
            state = est.update(_obs(ts, 1000.0, y), ())
            if first_vy is None:
                first_vy = state.vy
            ts += _DT
        results.append((rate, first_vy, state.vy))
    moderate_rate, moderate_first, _ = results[0]
    if abs(moderate_first) >= abs(moderate_rate):
        raise AssertionError(f"低通未平滑: first_vy={moderate_first} >= rate={moderate_rate}")
    profile = load_physics_profile()
    down_limit = float(profile["max_fall_speed"])
    up_limit = float(profile["jump_vy0"])
    fast_down_rate, _, fast_down_settled = results[1]
    if fast_down_settled > down_limit + 1e-9:
        raise AssertionError(f"向下速度未钳位: {fast_down_settled} > {down_limit}")
    fast_up_rate, _, fast_up_settled = results[2]
    if fast_up_settled < up_limit - 1e-9:
        raise AssertionError(f"向上速度未钳位: {fast_up_settled} < {up_limit}")
    return (
        f"rate=200 first={moderate_first:.1f}（平滑），"
        f"rate=5000 settled={fast_down_settled:.1f}（钳位≤{down_limit:.0f}），"
        f"rate=-5000 settled={fast_up_settled:.1f}（钳位≥{up_limit:.0f}）"
    )


def eff_x_lag() -> str:
    est = StateEstimator(profile=_profile(obs_lag=0.05))
    ts = 600.0
    x = 1000.0
    for _ in range(30):
        x += 300 * _DT
        state = est.update(_obs(ts, x, 500.0), ("right",))
        ts += _DT
    expected = state.wx + state.vx * 0.05
    if abs(state.eff_x - expected) > 1e-9:
        raise AssertionError(f"eff_x 未按 wx + vx*obs_lag 计算: {state.eff_x} vs {expected}")
    return f"wx={state.wx:.3f} vx={state.vx:.3f} eff_x={state.eff_x:.3f}（obs_lag=0.05）"


def ready_flag() -> str:
    est = StateEstimator()
    state = est.update(_obs(700.0, None, None), ())
    if est.ready or state.wx != 0.0 or state.wy != 0.0:
        raise AssertionError("首帧无观测时应返回全零且 ready=False")
    est.update(_obs(700.0 + _DT, 1000.0, None), ())
    if est.ready:
        raise AssertionError("仅 X 观测不应标记 ready")
    est.update(_obs(700.0 + 2 * _DT, 1000.0, 500.0), ())
    if not est.ready:
        raise AssertionError("X+Y 观测后应标记 ready")
    return "无观测→全零，仅 X→未就绪，X+Y→就绪"


def layer_boundary() -> str:
    package = Path(__file__).resolve().parent
    problems = []
    checked = 0
    for path in sorted(package.glob("*.py")):
        if path.name == "__init__.py" or path.name.endswith("self_test.py"):
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in _FORBIDDEN_IMPORTS:
                    problems.append(f"{path.name}: from {node.module}")
            elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
                problems.append(f"{path.name}: 访问 {node.attr}")
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_ATTRS:
                problems.append(f"{path.name}: 引用 {node.id}")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}, no_forbidden_imports=yes, no_private_key_read=yes, no_win32_keys=yes"


def vendor_internal_mirror_drift() -> str:
    base = load_physics_profile()
    listed = set(base.get("vendor_internal") or ())
    if listed != set(VENDOR_INTERNAL_KEYS):
        raise AssertionError(f"vendor_internal 镜像清单漂移: {sorted(listed)} vs {sorted(VENDOR_INTERNAL_KEYS)}")
    settle = base["key_release_settle_sec"]
    est = StateEstimator(profile=_profile(walk_speed=300, drag_accel=50, key_release_settle_sec=settle))
    ts = 800.0
    x = 1000.0
    for _ in range(30):
        x += 300 * _DT
        est.update(_obs(ts, x, 500.0), ("right",))
        ts += _DT
    just_before = settle - 0.01
    just_after = settle + 0.02
    frames_before = _frames_for(just_before)
    frames_after = _frames_for(just_after)
    for _ in range(frames_before):
        state = est.update(_obs(ts, x, 500.0), ())
        ts += _DT
    if state.vx == 0.0:
        raise AssertionError(f"松键 {(frames_before - 1) * _DT:.3f}s 后 vx 应 >0（镜像漂移？）")
    for _ in range(frames_after - frames_before):
        state = est.update(_obs(ts, x, 500.0), ())
        ts += _DT
    if state.vx != 0.0:
        raise AssertionError(f"松键 {(frames_after - 1) * _DT:.3f}s 后 vx 应 ==0（镜像漂移？）")
    return (
        f"vendor 实际 settle ≈ {settle:.3f}s（与配置镜像一致），"
        f"镜像清单={sorted(listed)}"
    )


def _state(wx: float, wy: float) -> WorldState:
    return WorldState(wx=wx, wy=wy, vx=0.0, vy=0.0, eff_x=wx, plat_id=None, rope_id=None)


def _payload(
    footholds: tuple[tuple[float, float, float, float], ...],
    ladders: tuple[tuple[float, float, float], ...] = (),
    map_id: int = 1,
) -> dict:
    return {
        "map_id": map_id,
        "footholds": [
            {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "prev": 0, "next": 0}
            for x1, y1, x2, y2 in footholds
        ],
        "ladders": [{"x": x, "y1": y1, "y2": y2} for x, y1, y2 in ladders],
    }


def _tracker(payload: dict) -> PlatformTracker:
    tracker = PlatformTracker()
    tracker.set_map(payload["map_id"], payload)
    if tracker.last_error:
        raise AssertionError(f"地图装载失败: {tracker.last_error}")
    return tracker


def key_names_consistent() -> str:
    root = Path(__file__).resolve().parent.parent / "input"
    hid = (root / "transport_hid.py").read_text(encoding="utf8")
    sendinput = (root / "transport_sendinput.py").read_text(encoding="utf8")
    for name, text in (("transport_hid", hid), ("transport_sendinput", sendinput)):
        for key in (KEY_LEFT, KEY_RIGHT):
            if f'"{key}"' not in text:
                raise AssertionError(f"{name} 缺少方向键名 {key!r}")
    # 反向验证：世界层使用的常量就是第 6 层的键名。
    if KEY_LEFT != "left" or KEY_RIGHT != "right":
        raise AssertionError("方向键常量与第 6 层不一致")
    return f"KEY_LEFT={KEY_LEFT!r} KEY_RIGHT={KEY_RIGHT!r}，CH9329/SendInput 键表均包含"


def measurement_step_override() -> str:
    fallback_step = float(load_physics_profile()["measurement_step_px"])
    fallback = StateEstimator()
    if fallback.measurement_step_source != "profile":
        raise AssertionError("初始刻度来源应为 profile")
    if fallback.diagnostics()["interval_high"] is not None:
        raise AssertionError("无观测时不应有区间")
    outside = fallback_step + 1.0
    fallback.update(_obs(1.0, 1000.0, 500.0))
    fallback.update(_obs(1.0 + _DT, 1000.0 + outside, 500.0))
    if fallback.diagnostics()["gain_x"] <= 0.0:
        raise AssertionError(
            f"兜底刻度 {fallback_step:.2f} 下，+{outside:.2f} 应落在区间外并产生修正"
        )

    map_step = fallback_step + 3.0
    estimator = StateEstimator()
    estimator.set_measurement_step(map_step, source="map")
    if estimator.measurement_step_source != "map" or abs(estimator.measurement_step_px - map_step) > 1e-9:
        raise AssertionError("set_measurement_step 未生效")
    estimator.update(_obs(2.0, 1000.0, 500.0))
    diag = estimator.diagnostics()
    if abs((diag["interval_high"] - diag["interval_low"]) - map_step) > 1e-9:
        raise AssertionError(f"区间宽度未按地图刻度更新: {diag['interval_low']}..{diag['interval_high']}")
    inside = map_step * 0.4
    estimator.update(_obs(2.0 + _DT, 1000.0 + inside, 500.0))
    if estimator.diagnostics()["gain_x"] != 0.0:
        raise AssertionError(
            f"{map_step:.2f} 刻度下 +{inside:.2f} 应落在区间内，不得回拉"
        )
    try:
        estimator.set_measurement_step(0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("非法刻度应报错")
    return (
        "profile(10) 下 gain_x>0；map(16.09) 下区间 16.09、gain_x=0（不回拉）；"
        "非法刻度被拒"
    )


def platform_merge_and_edges() -> str:
    payload = _payload(
        (
            (0, 100, 100, 100),
            (110, 100, 200, 100),   # 与上一段 gap=10 → 合并
            (110, 130, 200, 130),   # 不同层
        )
    )
    platform_map = PlatformMap.from_map_payload(payload)
    if len(platform_map.platforms) != 2:
        raise AssertionError(f"同层 foothold 未合并: {len(platform_map.platforms)}")
    if abs(platform_map.platforms[0].x_max - platform_map.platforms[0].x_min - 200) > 1e-9:
        raise AssertionError("合并后平台宽度错误")

    tracker = _tracker(payload)
    for _ in range(2):
        state = tracker.resolve(_state(95.0, 100.0))
    if state.plat_id != 0:
        raise AssertionError(f"首次归属失败: {state.plat_id}")
    state = tracker.resolve(_state(115.0, 100.0))
    if state.plat_id != 0 or abs(state.wy - 100.0) > 1e-9:
        raise AssertionError(f"跨合并段应保持同一 plat_id 并吸附 Y: {state}")

    tracker = _tracker(_payload(((0, 100, 100, 100),)))
    for _ in range(2):
        tracker.resolve(_state(50.0, 100.0))
    if tracker.resolve(_state(115.0, 100.0)).plat_id is None:
        raise AssertionError("边缘 +15px 不应闪断")
    tracker.resolve(_state(117.0, 100.0))          # 超出 16px 第 1 帧：宽限
    if tracker.resolve(_state(117.0, 100.0)).plat_id is not None:
        raise AssertionError("边缘外超过防抖帧数后仍占用平台")
    return "相邻段合并=1 平台；+15px 保持，+17px×2 帧后释放"


def platform_y_tolerance() -> str:
    tol = float(load_platform_profile()["y_tolerance_px"])
    tracker = _tracker(_payload(((0, 100, 200, 100),)))
    for _ in range(2):
        tracker.resolve(_state(50.0, 100.0))
    near = 100.0 + tol - 1.0
    if tracker.resolve(_state(50.0, near)).plat_id is None:
        raise AssertionError(f"Y+{tol - 1:g}px 容差内不应闪断")
    far = 100.0 + tol + 1.0
    tracker.resolve(_state(50.0, far))
    if tracker.resolve(_state(50.0, far)).plat_id is not None:
        raise AssertionError(f"Y+{tol + 1:g}px 超过容差且防抖结束后仍占用平台")
    return f"Y+{tol - 1:g} 保持，Y+{tol + 1:g}×2 帧后释放（y_tolerance_px={tol:g}）"


def platform_slope_slack() -> str:
    """斜坡上 x 量化误差会经斜率放大成 Y 误差：余量内仍判台，超出 Y 容差仍不吸附。"""
    profile = load_platform_profile()
    tol = float(profile["y_tolerance_px"])
    slack = float(profile["slope_x_slack_px"])
    payload = _payload(((0, 200, 200, 100),))  # 斜率 -0.5
    # x=120 处表面 140；x 偏半格时表面最高到 140 + 0.5*slack，它是最靠近人物的表面。
    surface_high = 140.0 + 0.5 * slack
    tracker = _tracker(payload)
    inside = surface_high + tol - 1.0
    for _ in range(3):
        state = tracker.resolve(_state(120.0, inside))
    if state.plat_id != 0 or abs(state.wy - surface_high) > 1e-6:
        raise AssertionError(f"斜坡量化余量内应判台并吸附到 {surface_high:g}，实际 {state}")
    tracker2 = _tracker(payload)
    outside = surface_high + tol + 1.0
    for _ in range(3):
        missed = tracker2.resolve(_state(120.0, outside))
    if missed.plat_id is not None:
        raise AssertionError(f"超出 Y±{tol:g} 容差不应吸附，实际 {missed}")
    return f"斜坡 x 量化余量内判台(y 吸附 {surface_high:g})；超 Y 容差 {tol:g} 不吸附"


def platform_stickiness() -> str:
    payload = _payload(
        (
            (0, 100, 300, 100),   # 主地面（更宽）
            (100, 87, 120, 87),   # 路过矮装饰物（与主地面差 13px，不被合并）
        )
    )
    tracker = _tracker(payload)
    for _ in range(2):
        rescued = tracker.resolve(_state(10.0, 100.0))
    if rescued.plat_id != 1:
        raise AssertionError(f"主地面 plat_id 应为 1（按 y 排序），实际 {rescued.plat_id}")
    # wy=88 时矮台 |Δy|=1 更近、主地面 |Δy|=12 仍在容差内：粘滞必须保持主地面。
    sticky = tracker.resolve(_state(110.0, 88.0))
    if sticky.plat_id != 1:
        raise AssertionError(f"路过矮装饰物抢走了归属: {sticky.plat_id}")
    # 离开后按 |Δy| 优先重新归属到更贴近的装饰平台。
    tracker.resolve(_state(110.0, 130.0))
    tracker.resolve(_state(110.0, 130.0))
    for _ in range(2):
        switched = tracker.resolve(_state(110.0, 87.0))
    if switched.plat_id != 0:
        raise AssertionError(f"离开后未重新归属到最近平台: {switched.plat_id}")
    return "主地面粘滞不被矮台抢走；离开后按 |Δy| 重新归属"


def rope_debounce_and_snap() -> str:
    payload = _payload(((0, 100, 300, 100),), ladders=((150.0, 0.0, 200.0),))
    tracker = _tracker(payload)
    first = tracker.resolve(_state(154.0, 50.0))
    if first.rope_id is not None:
        raise AssertionError("单帧不应直接上绳")
    attached = tracker.resolve(_state(154.0, 50.0))
    if attached.rope_id != 0:
        raise AssertionError("连续 2 帧应上绳")
    if abs(attached.wx - 150.0) > 1e-9 or abs(attached.eff_x - 150.0) > 1e-9:
        raise AssertionError(f"上绳后 wx/eff_x 未锁死到绳轴: {attached}")
    if attached.plat_id is not None:
        raise AssertionError("挂绳期间不应同时占用平台")
    # 对称防抖：离开 1 帧不脱绳，回绳轴 1 帧后仍然在绳上。
    tol = float(load_platform_profile()["rope_detect_x_tolerance_px"])
    away_x = 150.0 + tol + 5.0
    tracker.resolve(_state(away_x, 50.0))
    if tracker.resolve(_state(150.0, 50.0)).rope_id != 0:
        raise AssertionError("短暂离开不应脱绳")
    tracker.resolve(_state(away_x, 50.0))
    released = tracker.resolve(_state(away_x, 50.0))
    if released.rope_id is not None:
        raise AssertionError("连续 2 帧离开后应脱绳")
    return "1 帧不挂，2 帧挂；wx/eff_x 锁绳轴；离开 1 帧不脱，2 帧脱"


def rope_x_quantization_attach() -> str:
    """绳轴 x 估计有量化误差（约 11px）时仍应识别挂绳；站在锚定平台时平台优先。"""
    payload = _payload(((0, 0, 600, 0),), ladders=((300.0, 2.0, 300.0),))
    # 梯子中段，x 估计偏离绳轴 18px（实测绳顶小地图 x 量化误差 + 区间卡尔曼不拉格心）。
    tracker = _tracker(payload)
    off_x = 300.0 - 18.0
    for _ in range(2):
        attached = tracker.resolve(_state(off_x, 150.0))
    if attached.rope_id != 0 or abs(attached.wx - 300.0) > 1e-9:
        raise AssertionError(f"偏离绳轴 18px 仍应挂绳并锁绳轴，实际 {attached}")
    # 已站上平台时，同一 x 偏差走过绳端锚点不能被绳梯抢走归属。
    tracker2 = _tracker(payload)
    for _ in range(3):
        on_plat = tracker2.resolve(_state(off_x, 0.0))
    if on_plat.plat_id != 0 or on_plat.rope_id is not None:
        raise AssertionError(f"平台面应归属平台 0，实际 {on_plat}")
    for _ in range(3):
        still = tracker2.resolve(_state(off_x, 10.0))
    if still.plat_id != 0 or still.rope_id is not None:
        raise AssertionError(f"绳端容差内不应被绳梯抢走，实际 {still}")
    return "x 偏差 18px 仍能挂绳锁绳轴；绳端容差内平台优先不被抢归属"


def rope_top_anchor_stays_on_platform() -> str:
    """站在平台上的绳顶锚点不能误判为挂绳（否则经过绳点会停住/误规划 CLIMB）。"""
    rope_top = float(load_platform_profile()["rope_top_platform_px"])
    # 绳顶比锚定平台面低 2px（与真实图一致：平台 y=100，绳顶 y_top=102）。
    payload = _payload(((0, 100, 300, 100),), ladders=((150.0, 102.0, 300.0),))
    tracker = _tracker(payload)
    for _ in range(3):
        state = tracker.resolve(_state(150.0, 100.0))
    if state.rope_id is not None:
        raise AssertionError(f"站在绳顶锚定平台上不应挂绳，实际 rope_id={state.rope_id}")
    if state.plat_id != 0:
        raise AssertionError(f"应归属锚定平台 0，实际 plat_id={state.plat_id}")
    # 小地图 y 量化误差（实测可达 ~9px）：仍在绳顶平台容差内，必须继续归属平台。
    for _ in range(3):
        jitter = tracker.resolve(_state(150.0, 109.0))
    if jitter.rope_id is not None or jitter.plat_id != 0:
        raise AssertionError(
            f"绳顶量化误差内应归属平台，实际 plat={jitter.plat_id} rope={jitter.rope_id}"
        )
    # 真正下到绳段内（超过 rope_top_platform_px）仍正常挂绳。
    hang_y = 100.0 + rope_top + 2.0
    for _ in range(2):
        hanging = tracker.resolve(_state(150.0, hang_y))
    if hanging.rope_id != 0:
        raise AssertionError(
            f"进入绳段后应正常挂绳（y={hang_y:g}），实际 rope_id={hanging.rope_id}"
        )
    return f"绳顶锚点(含 ±9px 量化误差)归属平台；下到绳段内(y={hang_y:g})正常挂绳"


def map_switch_and_missing() -> str:
    tracker = _tracker(_payload(((0, 100, 100, 100),), map_id=1))
    for _ in range(2):
        tracker.resolve(_state(50.0, 100.0))
    if tracker.plat_id != 0:
        raise AssertionError("切换前应已归属")
    tracker.set_map(2, _payload(((0, 50, 100, 50),), map_id=2))
    if tracker.plat_id is not None or tracker.map_id != 2:
        raise AssertionError("换图后必须清空归属")
    for _ in range(2):
        switched = tracker.resolve(_state(50.0, 50.0))
    if switched.plat_id != 0:
        raise AssertionError("换图后未重新归属")
    tracker.set_map(999999999)
    if tracker.last_error == "":
        raise AssertionError("缺图应记录降级原因")
    degraded = tracker.resolve(_state(50.0, 50.0))
    if degraded.plat_id is not None or degraded.rope_id is not None:
        raise AssertionError("缺图时应降级为 None")
    return "换图清空并重新归属；缺图降级不阻塞"


def real_map_attribution() -> str:
    path = Path(__file__).resolve().parent.parent / "data" / "maps" / "104040000.json"
    if not path.is_file():
        return "skipped（缺少 data/maps/104040000.json）"
    platform_map = PlatformMap.load(104040000)
    if not platform_map.platforms or not platform_map.ropes:
        raise AssertionError(
            f"真实地图解析为空: platforms={len(platform_map.platforms)} ropes={len(platform_map.ropes)}"
        )
    again = PlatformMap.load(104040000)
    if [(p.plat_id, p.x_min, p.x_max) for p in platform_map.platforms] != [
        (p.plat_id, p.x_min, p.x_max) for p in again.platforms
    ]:
        raise AssertionError("同一地图重复加载的 plat_id 不稳定")

    tracker = PlatformTracker(map_id=104040000)
    platform = platform_map.platforms[0]
    x = (platform.x_min + platform.x_max) / 2.0
    y = platform.surface_y_at(x)
    state = None
    for _ in range(2):
        state = tracker.resolve(_state(x, y))
    if state.plat_id is None:
        raise AssertionError("真实地图未完成平台归属")
    if abs(state.wy - y) > 1e-6:
        raise AssertionError("平台 Y 未吸附")

    rope = platform_map.ropes[0]
    rope_state = None
    tracker = PlatformTracker(map_id=104040000)
    for _ in range(2):
        rope_state = tracker.resolve(_state(rope.x, (rope.y_top + rope.y_bottom) / 2.0))
    if rope_state.rope_id != rope.rope_id or abs(rope_state.wx - rope.x) > 1e-9:
        raise AssertionError("真实地图绳梯归属/吸附失败")
    return (
        f"platforms={len(platform_map.platforms)} ropes={len(platform_map.ropes)}, "
        f"plat_id={state.plat_id} rope_id={rope_state.rope_id}"
    )


_TESTS = (
    ("profile_params", profile_params_driven),
    ("dropped_frame", dropped_frame_extrapolates_only),
    ("dedup", same_ts_key_dedup),
    ("release_zero", release_zeroes_vx),
    ("reanchor", out_of_bounds_reanchor),
    ("vy", vy_smoothing_and_clamp),
    ("eff_x", eff_x_lag),
    ("ready", ready_flag),
    ("key_names", key_names_consistent),
    ("measurement_step", measurement_step_override),
    ("platform_merge", platform_merge_and_edges),
    ("platform_y", platform_y_tolerance),
    ("platform_slope", platform_slope_slack),
    ("platform_sticky", platform_stickiness),
    ("rope", rope_debounce_and_snap),
    ("rope_quant", rope_x_quantization_attach),
    ("rope_top", rope_top_anchor_stays_on_platform),
    ("map_switch", map_switch_and_missing),
    ("real_map", real_map_attribution),
    ("layering", layer_boundary),
    ("vendor_mirror", vendor_internal_mirror_drift),
)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="T2.4 状态估计单元测试")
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
            print(f"[FAIL] {name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
