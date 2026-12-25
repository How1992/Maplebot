"""obs_lag / vx_max 实机测量（T3.1 配套小工具，不进主循环）。

用途：进 T3.3 跑图前把真实物理参数回填进 ``config/physics_profile.json``。
采集卡链路拿不到采集发布时刻（``CaptureSource.obs_lag`` 恒 0），所以这里用
「按键下发 → 观测位移起点」的实测延迟作为 ``obs_lag``（延迟补偿 ``eff_x`` 用的就是它）。

用法（项目根目录）：
    python -m ui_tools.measure_physics --map-id 104040000 --port COM3
    python -m ui_tools.measure_physics --map-id 104040000 --port COM3 --write

流程（每个 trial，左右交替，避免跑出平台）：
1. 静置 ``--baseline`` 秒，确认角色不动（小地图坐标稳定）；
2. 下发方向键并按住 ``--hold`` 秒，记录下发时刻 ``t_press``（与 packet.ts 同一 perf_counter 时钟）；
3. 松键后继续采样 ``--tail`` 秒；
4. 对稳态窗口做最小二乘直线拟合：斜率 = ``vx_max``；
   拟合直线与 baseline 的交点时刻 − ``t_press`` = 按键→观测位移起点延迟（``obs_lag``）。

``--write`` 只改 ``walk_speed``（保持 ``speed_pct=100``）与 ``obs_lag`` 两个键，其余字段不动。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from input.input_service import InputService
from input.transport import Transport
from contracts import WorldState
from perception.capture_source import CaptureCardSource, CaptureSource, WGCCaptureSource
from perception.minimap import MinimapAdapter
from perception.minimap_geometry import MinimapGeometry
from perception.pump import PerceptionPump
from perception.timing import PerceptionTimings
from world.platform import PlatformTracker

DEFAULT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "physics_profile.json"
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


class _Recorder:
    """线程安全地收集 (ts, raw_wx) 观测序列。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: list[tuple[float, float]] = []

    def add(self, ts: float, wx: float) -> None:
        with self._lock:
            self._samples.append((float(ts), float(wx)))

    def snapshot(self) -> list[tuple[float, float]]:
        with self._lock:
            return list(self._samples)


def build_source(args: argparse.Namespace) -> CaptureSource:
    if args.source == "card":
        return CaptureCardSource.from_profile()
    return WGCCaptureSource(window_title=args.title, max_fps=args.max_fps)


def build_transport(args: argparse.Namespace) -> Transport:
    if args.transport == "sendinput":
        from input.transport_sendinput import SendInputTransport

        return SendInputTransport()
    from input.transport_hid import TransportCh9329

    return TransportCh9329(port=args.port, dry_run=args.transport == "dry")


def _fit(points: list[tuple[float, float]]) -> tuple[float, float]:
    """最小二乘直线 x = slope * t + intercept。"""
    if len(points) < 3:
        raise ValueError(f"稳态窗口样本不足: {len(points)}")
    t_mean = statistics.fmean(t for t, _ in points)
    x_mean = statistics.fmean(x for _, x in points)
    sxx = sum((t - t_mean) ** 2 for t, _ in points)
    sxy = sum((t - t_mean) * (x - x_mean) for t, x in points)
    if sxx <= 0.0:
        raise ValueError("稳态窗口时间跨度为 0")
    slope = sxy / sxx
    return slope, x_mean - slope * t_mean


def _slope_of(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    t_mean = statistics.fmean(t for t, _ in points)
    x_mean = statistics.fmean(x for _, x in points)
    sxx = sum((t - t_mean) ** 2 for t, _ in points)
    if sxx <= 0.0:
        return 0.0
    return sum((t - t_mean) * (x - x_mean) for t, x in points) / sxx


def _trim_trailing_slowdown(
    window: list[tuple[float, float]], step_px: float
) -> list[tuple[float, float]]:
    """砍掉结尾「停住/减速」的样本。

    角色撞墙或到平台边提前停住时，结尾会是一段近似零位移的平台，那段样本会把拟合
    斜率拉低（实测把 126px/s 压到 111px/s，obs_lag 也跟着乱跳）。
    判据：比较前 60% 与后 20% 的斜率，尾部斜率不足头部 40% 就砍掉末尾 10% 再判，
    最多迭代 4 次。小地图黄点是亚像素质心、逐帧位移只有 ~2px，所以不能用跳格阈值判。
    """
    for _ in range(10):
        if len(window) < 12:
            break
        head = window[: int(len(window) * 0.6)]
        tail = window[int(len(window) * 0.8):]
        head_slope = abs(_slope_of(head))
        tail_slope = abs(_slope_of(tail))
        if head_slope < 1e-6 or tail_slope >= 0.4 * head_slope:
            break
        window = window[: int(len(window) * 0.9)]
    return window


def _lag_by_grid(
    samples: list[tuple[float, float]],
    t_press: float,
    t_release: float,
    baseline: float,
    slope: float,
    search: tuple[float, float] = (-0.05, 0.60),
    step: float = 0.002,
) -> float:
    """用分段直线模型网格搜索延迟，避免「截距反推」把斜率误差放大。

    模型：``t < t_press + lag`` 时停在 baseline，之后以 slope 匀速离开。
    截距反推法要从稳态窗口外推回按键时刻，窗口越长外推越远、斜率误差被放大得越狠
    （实测 hold=1s 得 136ms、hold=2s 得 220ms，同一台机器同一位置）。网格搜索直接
    在所有样本上算残差，延迟估计与窗口长度无关。
    """
    points = [item for item in samples if t_press - 0.2 <= item[0] <= t_release]
    if len(points) < 8 or abs(slope) < 1e-6:
        raise ValueError("样本不足或速度为零，无法估计延迟")
    low, high = search
    best_lag = low
    best_sse = math.inf
    lag = low
    while lag <= high + 1e-9:
        start = t_press + lag
        sse = 0.0
        for ts, x in points:
            predicted = baseline if ts < start else baseline + slope * (ts - start)
            diff = x - predicted
            sse += diff * diff
        if sse < best_sse:
            best_sse, best_lag = sse, lag
        lag += step
    return best_lag


def analyse(
    samples: list[tuple[float, float]],
    t_press: float,
    t_release: float,
    baseline_sec: float,
    settle_sec: float,
    step_px: float,
    expected_vx: float = 125.0,
    min_vx_ratio: float = 0.3,
    lag_bounds: tuple[float, float] = (-0.05, 0.60),
    direction: int = 1,
) -> dict:
    """由一次试验的观测序列算出 vx_max 与 obs_lag。

    ``expected_vx`` 取 ``physics_profile.json`` 的 ``walk_speed×speed_pct/100``，
    用于判「角色到底动没动」；``lag_bounds`` 是允许的延迟区间（秒）。

    ``direction``：+1 向右、-1 向左。向左时拟合斜率本身为负，必须乘方向才是速度大小，
    否则「按左走」会被误判成「没移动」。
    """
    base = [x for t, x in samples if t_press - baseline_sec <= t < t_press]
    if len(base) < 3:
        raise ValueError("baseline 样本不足（角色可能正在移动或小地图没定位到）")
    baseline = statistics.median(base)
    spread = max(base) - min(base)
    if spread > 2.0 * step_px:
        raise ValueError(f"baseline 不稳定（幅度 {spread:.1f}px > 2×刻度 {step_px:.1f}px），请先让角色站定")
    window = [item for item in samples if t_press + settle_sec <= item[0] <= t_release - 0.02]
    window = _trim_trailing_slowdown(window, step_px)
    slope, intercept = _fit(window)
    vx = slope * (1 if direction >= 0 else -1)
    # 合理性校验：速度过小说明键位根本没生效（被切走窗口/dry 通道/角色被挡），
    # 此时 lag 会被放大成几秒的荒谬值，绝不能写回配置。
    min_vx = min_vx_ratio * expected_vx
    if vx < min_vx:
        raise ValueError(
            f"角色几乎没有移动（vx={vx:.2f}px/s < {min_vx:.1f}px/s）："
            "确认游戏窗口在前台、键位通道生效、角色没被挡住"
        )
    lag = _lag_by_grid(samples, t_press, t_release, baseline, slope, lag_bounds)
    low, high = lag_bounds
    if not low <= lag <= high:
        raise ValueError(
            f"obs_lag={lag * 1000.0:.0f}ms 超出合理区间 [{low * 1000:.0f}, {high * 1000:.0f}]ms，"
            "疑似小地图跳格或按键与观测不同步"
        )
    return {
        "vx": vx,
        "lag": lag,
        "baseline": baseline,
        "spread": spread,
        "samples": len(window),
    }


def write_profile(path: Path, walk_speed: float, obs_lag: float) -> None:
    """只更新 walk_speed / obs_lag 两个键，其余字段与顺序保持不变。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["walk_speed"] = round(float(walk_speed), 1)
    data["obs_lag"] = round(float(obs_lag), 3)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def plan_trial(
    tracker: PlatformTracker,
    live: dict,
    args: argparse.Namespace,
    expected_vx: float,
    preferred: int,
) -> tuple[str, float, str]:
    """挑一次 trial 的方向与按住时长。

    返回 ``(按键名, 按住秒数, 提示语)``；不合格时抛 ``ValueError``（消息直接给用户看）。

    - 挂在绳梯上直接拒绝；
    - 按 x 找脚下平台（不用 ``WorldState.plat_id``：实测该图小地图 Y 与 foothold 表面
      可差几十像素，生产侧严格容差不该在标定工具里挡路）；
    - 两个方向都算可用空间，优先 ``preferred``，不够就自动换另一侧；
    - 空间仍不够时自动缩短按住时长，短于 ``--min-hold`` 才拒绝。
    """
    rook = live.get("rope_id")
    if rook is not None:
        raise ValueError(f"角色挂在绳梯 R{rook} 上，请先走到平地（按方向键会离开绳梯掉下去）")
    wx, wy = live.get("x"), live.get("y")
    platform_map = tracker.platform_map
    if wx is None or wy is None or platform_map is None:
        raise ValueError("还没有稳定坐标，请站定几秒再测")
    wx, wy = float(wx), float(wy)

    edge = float(tracker._edge_tolerance)  # noqa: SLF001 - 工具侧只读借用同一容差
    best = None
    for platform in platform_map.platforms:
        if not (platform.x_min - edge <= wx <= platform.x_max + edge):
            continue
        surface = platform.surface_y_at(wx)
        if surface < wy - float(args.stance_dy_max):
            continue  # 平台在头顶，不算脚下
        delta = abs(wy - surface)
        if best is None or delta < best[0]:
            best = (delta, platform)
    if best is None:
        raise ValueError("脚下没有找到平台：角色可能在半空/正在跳，请站到地面再测")
    delta, platform = best
    if delta > float(args.stance_dy_max):
        raise ValueError(
            f"角色离最近平台 P{platform.plat_id} 表面还有 {delta:.0f}px（上限 "
            f"{args.stance_dy_max:g}px），像是在空中；请站稳再测"
        )
    notice = ""
    if delta > 15.0:
        # 生产侧 y_tolerance_px 是 15：超过就说明该图小地图 Y 与 foothold 存在系统性偏差。
        notice = (
            f"小地图 Y 与平台表面差 {delta:.0f}px（> 15px）：该图 plat_id 归属会一直失败，"
            "测量可继续，但这个坐标偏差要单独排查"
        )

    # 每个方向能容纳的按住时长（留 15% 余量，避免正好踩到平台边）。
    options: list[tuple[float, int, float]] = []
    for direction in (1, -1):
        room = (platform.x_max - wx) if direction > 0 else (wx - platform.x_min)
        capacity = room / max(expected_vx * 1.15, 1.0)
        options.append((capacity, direction, room))

    # 平台总宽也要够：实测在 199px 宽的窄台上测，每次都撞两端，vx 被压到 111（真值 126）。
    if platform.width < float(args.min_platform_width):
        raise ValueError(
            f"当前平台 P{platform.plat_id} 只有 {platform.width:.0f}px 宽"
            f"（要求 ≥ {args.min_platform_width:g}px）：窄台上角色会撞边停住，"
            "斜率和延迟都会被带偏，请换更宽的平台（如底部大平地）"
        )
    preferred_option = next(item for item in options if item[1] == preferred)
    other_option = next(item for item in options if item[1] != preferred)
    if preferred_option[0] >= float(args.min_hold):
        capacity, direction, room = preferred_option
    else:
        capacity, direction, room = other_option
        if capacity >= float(args.min_hold):
            notice = (notice + "；" if notice else "") + (
                f"原方向只剩 {preferred_option[2]:.0f}px，已自动改向"
                f"{'右' if direction > 0 else '左'}（剩 {room:.0f}px）"
            )
    if capacity < float(args.min_hold):
        raise ValueError(
            f"当前在 P{platform.plat_id}（宽 {platform.width:.0f}px），左右最多只剩 "
            f"{max(item[0] for item in options) * expected_vx:.0f}px 可跑，少于最短 {args.min_hold:g}s "
            f"所需 {args.min_hold * expected_vx:.0f}px。请换更长的平台（如底部大平地）"
        )
    hold = min(float(args.hold), capacity)
    return ("right" if direction > 0 else "left"), hold, notice



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="obs_lag / vx_max 实机测量")
    parser.add_argument("--map-id", type=int, required=True, help="当前所在地图（决定小地图比例尺）")
    parser.add_argument("--source", choices=("card", "wgc"), default="card")
    parser.add_argument("--title", default="冒险岛怀旧服")
    parser.add_argument("--max-fps", type=float, default=60.0)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--display-scale", type=float, default=1.0)
    parser.add_argument("--transport", choices=("ch9329", "sendinput", "dry"), default="ch9329")
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--direction", choices=("right", "left"), default="right")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument(
        "--alternate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="逐次交替方向（默认）；关掉则始终按 --direction，用于排查转身延迟",
    )
    parser.add_argument("--hold", type=float, default=1.0, help="按住方向键的秒数")
    parser.add_argument("--baseline", type=float, default=0.4, help="按键前静置采样秒数")
    parser.add_argument("--settle", type=float, default=0.25, help="按键后丢弃的加速段秒数")
    parser.add_argument("--tail", type=float, default=0.4, help="松键后继续采样秒数")
    parser.add_argument("--profile", default=None, help="physics_profile.json 路径")
    parser.add_argument("--write", action="store_true", help="把均值写回 physics_profile.json")
    parser.add_argument(
        "--min-vx-ratio",
        type=float,
        default=0.3,
        help="测得的 vx 低于「配置 walk_speed×speed_pct×该比例」即判该 trial 无效（防键位没生效）",
    )
    parser.add_argument("--max-lag", type=float, default=0.60, help="允许的最大 obs_lag（秒）")
    parser.add_argument(
        "--stance-dy-max",
        type=float,
        default=80.0,
        help="起步时角色与脚下平台表面的最大允许高差（px），超了按「悬空」处理",
    )
    parser.add_argument(
        "--min-hold",
        type=float,
        default=0.6,
        help="平台空间不足时允许自动缩短到的下限（秒），再短就拒绝",
    )
    parser.add_argument(
        "--min-platform-width",
        type=float,
        default=400.0,
        help="脚下平台最小总宽（px）；窄台会让角色撞边停住，把 vx 和 lag 一起带偏",
    )
    args = parser.parse_args(argv)

    data_root = Path(args.data_root) if args.data_root else DATA_ROOT
    profile_path = Path(args.profile) if args.profile else DEFAULT_PROFILE
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    expected_vx = float(profile["walk_speed"]) * float(profile["speed_pct"]) / 100.0
    recorder = _Recorder()
    timings = PerceptionTimings()
    minimap = MinimapAdapter(
        timings=timings,
        display_scale=args.display_scale,
        geometry_provider=lambda map_id, scale: MinimapGeometry.from_data_dir(map_id, data_root, scale),
    )
    minimap.set_map(args.map_id)
    if minimap.measurement_step_px is None:
        print(f"[FAIL] map_id={args.map_id} 没有小地图几何，无法换算世界坐标")
        return 1
    step_px = float(minimap.measurement_step_px)

    source = build_source(args)
    pump = PerceptionPump(source, timings)
    # 平台归属：用来拦「挂在绳上」「站在小台子上 1 秒就会跑出边缘」这两种必然测坏的情况。
    tracker = PlatformTracker(map_id=args.map_id)
    live: dict[str, object] = {"plat_id": None, "rope_id": None, "x": None, "y": None}

    def consume(packet, frame) -> None:
        minimap.observe(packet, frame)
        if packet.raw_wx is None:
            return
        recorder.add(packet.ts, packet.raw_wx)
        world = tracker.resolve(
            WorldState(
                wx=float(packet.raw_wx),
                wy=float(packet.raw_wy) if packet.raw_wy is not None else 0.0,
                vx=0.0,
                vy=0.0,
                eff_x=float(packet.raw_wx),
                plat_id=None,
                rope_id=None,
            )
        )
        live["plat_id"], live["rope_id"], live["x"], live["y"] = (
            world.plat_id,
            world.rope_id,
            world.wx,
            world.wy,
        )

    pump.add_consumer(consume)
    service = InputService(build_transport(args))
    results: list[dict] = []
    capture_lags: list[float] = []
    try:
        pump.start()
        print(f"[INFO] map_id={args.map_id} step={step_px:.2f}px，等待小地图定位…")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and len(recorder.snapshot()) < 10:
            time.sleep(0.05)
        if len(recorder.snapshot()) < 10:
            print("[FAIL] 10s 内没有拿到小地图坐标：确认游戏窗口/采集卡与 map_id 是否正确")
            return 1

        # 起步自检：先确认角色有落脚平台，避免整段 trial 白跑。
        try:
            plan_trial(tracker, live, args, expected_vx, 1 if args.direction == "right" else -1)
        except ValueError as exc:
            print(f"[FAIL] 起步位置不合格：{exc}")
            return 1

        last_key: str | None = None
        for index in range(max(1, int(args.trials))):
            if args.alternate:
                preferred = 1 if (args.direction == "right") == (index % 2 == 0) else -1
            else:
                preferred = 1 if args.direction == "right" else -1
            try:
                key, hold, notice = plan_trial(tracker, live, args, expected_vx, preferred)
            except ValueError as exc:
                print(f"[SKIP] trial {index + 1}: {exc}")
                continue
            if notice:
                print(f"[WARN] {notice}")
            # 角色上一段行走的朝向决定了本次是否需要转身动画（排查 obs_lag 左右不对称用）。
            turned = None if last_key is None else (key != last_key)
            service.key_up_all()
            time.sleep(0.15)  # 让上一次松键彻底生效
            mark = len(recorder.snapshot())  # 本次 trial 的采样起点
            time.sleep(args.baseline)  # 按键前静置，供 baseline 判定
            service.apply((key,))
            t_press = time.perf_counter()
            time.sleep(hold)
            service.key_up_all()
            t_release = time.perf_counter()
            last_key = key
            time.sleep(args.tail)
            # 从 trial 起点取，绝不使用负索引（样本不足 200 时会切掉 baseline）。
            samples = recorder.snapshot()[mark:]
            capture_lags.append(float(source.obs_lag))
            try:
                result = analyse(
                    samples,
                    t_press,
                    t_release,
                    args.baseline,
                    min(float(args.settle), hold * 0.4),
                    step_px,
                    expected_vx=expected_vx,
                    min_vx_ratio=args.min_vx_ratio,
                    lag_bounds=(-0.10, args.max_lag),
                    direction=1 if key == "right" else -1,
                )
            except ValueError as exc:
                print(f"[SKIP] trial {index + 1} ({key} {hold:.2f}s): {exc}")
                continue
            result["key"] = key
            result["turned"] = turned
            result["hold"] = hold
            results.append(result)
            print(
                f"[trial {index + 1}] dir={key} hold={hold:.2f}s vx={result['vx']:.2f}px/s"
                f" obs_lag={result['lag'] * 1000.0:.1f}ms"
                f" 转身={'—' if turned is None else ('是' if turned else '否')}"
                f" baseline={result['baseline']:.1f}px 幅度={result['spread']:.1f}px"
                f" 稳态样本={result['samples']}"
            )
    finally:
        service.key_up_all()
        service.close()
        pump.stop()
        pump.join(3.0)

    if not results:
        print("[FAIL] 没有有效 trial，未写回任何参数")
        return 1

    # 用中位数而非均值：小地图黄点按 ~step_px 量化，单次 lag 估计天然带 ±step/(2·vx) 噪声。
    vx_mid = statistics.median(item["vx"] for item in results)
    lag_mid = statistics.median(item["lag"] for item in results)
    vx_spread = max(item["vx"] for item in results) - min(item["vx"] for item in results)
    lag_spread = max(item["lag"] for item in results) - min(item["lag"] for item in results)
    quantum_ms = step_px / max(vx_mid, 1.0) * 1000.0
    print(
        f"[summary] trials={len(results)} vx_max={vx_mid:.2f}px/s（极差 {vx_spread:.2f}）"
        f" obs_lag={lag_mid * 1000.0:.1f}ms（极差 {lag_spread * 1000.0:.1f}）"
        f" 采集侧 obs_lag={statistics.fmean(capture_lags) * 1000.0:.1f}ms"
    )
    print(
        f"[note] 小地图量化 {step_px:.1f}px/格 → 单次 lag 估计误差约 ±{quantum_ms / 2:.0f}ms，"
        f"请以多次 trial 的中位数为准"
    )
    # 转身/方向分组：用来判断 obs_lag 的左右不对称是「转身动画」还是采集/发包本身。
    turned_lags = [item["lag"] for item in results if item.get("turned")]
    straight_lags = [item["lag"] for item in results if item.get("turned") is False]
    if turned_lags and straight_lags:
        print(
            f"[diag] 转身组 lag={statistics.median(turned_lags) * 1000.0:.1f}ms(n={len(turned_lags)})"
            f" vs 同向组 lag={statistics.median(straight_lags) * 1000.0:.1f}ms(n={len(straight_lags)})"
        )
    for direction in ("right", "left"):
        group = [
            item["lag"] for item in results
            if item["key"] == direction and item.get("turned") is False
        ]
        if group:
            print(
                f"[diag] 同向 {direction}: lag={statistics.median(group) * 1000.0:.1f}ms(n={len(group)})"
            )
    # 起步抖动：干净平地实测 1.8~3.1px，有怪/地形干扰时会到 7~12px。
    # 抖动大说明角色在按键前就不是静止的，斜率和截距都会被带偏，禁止写回。
    jitter = statistics.median(item["spread"] for item in results)
    if jitter > 0.25 * step_px:
        print(
            f"[WARN] 起步抖动中位数 {jitter:.1f}px > 0.25×刻度 {step_px / 4:.1f}px："
            "该位置可能有怪碰/地形滑动（干净平地实测 1.8~3.1px），本次不写回，请换更干净的平地复测"
        )
        return 1
    # 一致性闸门按极差判：超过 2 个量化台阶就认为当次测量不可信。
    inconsistent = len(results) > 1 and (
        vx_spread > 0.25 * vx_mid or lag_spread > 0.20
    )
    if inconsistent:
        print("[WARN] 各 trial 极差过大（vx 或 obs_lag 不稳定），本次不写回，请重测")
        return 1
    final_lag = max(0.0, lag_mid)
    if args.write:
        write_profile(profile_path, vx_mid, final_lag)
        print(
            f"[write] {profile_path} -> walk_speed={round(vx_mid, 1)}"
            f" obs_lag={round(final_lag, 3)}（speed_pct 保持不变）"
        )
    else:
        print(f"[hint] 加 --write 可回填 walk_speed={round(vx_mid, 1)} obs_lag={round(final_lag, 3)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
