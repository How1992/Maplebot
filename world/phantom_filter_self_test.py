"""静态背景假目标过滤器自检（纯逻辑、无 IO 依赖）。"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import WorldState  # noqa: E402
from world.phantom_filter import PhantomFilter  # noqa: E402

PARAMS = {
    "enabled": True,
    "platform_check_enabled": False,
    "center_offset_px": 30.0,
    "platform_y_tolerance_px": 22.0,
    "platform_x_margin_px": 12.0,
    "confirm_sec": 0.8,
    "static_span_px": 6.0,
    "move_confirm_px": 12.0,
    "forget_sec": 2.0,
    "max_tracks": 32,
}


def _world(wx: float, monsters: list[dict]) -> WorldState:
    return WorldState(wx=wx, wy=200.0, vx=0.0, vy=0.0, eff_x=wx, plat_id=0, rope_id=None, monsters=monsters)


def _item(tid: int, dx: float, dy: float = 30.0) -> dict:
    return {"track_id": tid, "name": "小幽灵", "dx": dx, "dy": dy, "attackable": True}


def static_phantom_filtered() -> str:
    flt = PhantomFilter(PARAMS)
    # 背景装饰：世界坐标固定（wx=1000+dx，dx 随移动补偿），0.8s 后隐藏。
    w0 = _world(1000.0, [_item(1, 50.0)])
    if flt.filter(w0, 0.0).monsters:
        raise AssertionError("新轨迹未确认前不应放行，否则会立刻打背景")
    w1 = _world(1100.0, [_item(1, -50.0)])  # 世界坐标仍 950（中心）
    if flt.filter(w1, 0.9).monsters:
        raise AssertionError("跨度≤6px 的静态轨迹满确认窗后应过滤")
    return "候选期隐藏、静态背景满窗过滤"


def real_moving_kept_and_revive() -> str:
    flt = PhantomFilter(PARAMS)
    flt.filter(_world(1000.0, [_item(2, 0.0)]), 0.0)
    # 移动 20px 立即判真怪；之后即使暂时站住也保持放行。
    if not flt.filter(_world(1000.0, [_item(2, 20.0)]), 0.1).monsters:
        raise AssertionError("位移超过 move_confirm_px 应立即放行真怪")
    if not flt.filter(_world(1000.0, [_item(2, 20.0)]), 1.2).monsters:
        raise AssertionError("已确认真怪不应因静止被隐藏")
    # 另有久站真怪：满窗时判静态，但后续移动应立即恢复放行。
    flt.filter(_world(1000.0, [_item(3, 100.0)]), 0.0)
    if flt.filter(_world(1000.0, [_item(3, 103.0)]), 0.9).monsters:
        raise AssertionError("0.9s 内仅动 3px 的未知轨迹应先按静态隐藏")
    if not flt.filter(_world(1000.0, [_item(3, 118.0)]), 1.0).monsters:
        raise AssertionError("静态轨迹后续大位移应恢复为真怪")
    return "真怪移动立即放行、久站误伤可恢复"


def fallback_without_track_id_or_disabled() -> str:
    flt = PhantomFilter(PARAMS)
    no_id = {"name": "小幽灵", "dx": 10.0, "dy": 30.0, "attackable": True}
    if not flt.filter(_world(1000.0, [no_id]), 0.0).monsters:
        raise AssertionError("无 track_id 的降级目标应原样放行")
    disabled = PhantomFilter({"enabled": False})
    if not disabled.filter(_world(1000.0, [_item(4, 0.0)]), 0.0).monsters:
        raise AssertionError("关闭过滤器应原样放行")
    return "无 track_id / 关闭开关优雅降级放行"


def platform_geometry_filter() -> str:
    """有平台查询时：脚底不在真实平台上的背景假目标立即过滤，真怪立即放行。"""
    params = dict(PARAMS, platform_check_enabled=True)
    flt = PhantomFilter(params)
    flt.set_platform_lookup(lambda x, y: abs(y - 200.0) <= 5.0)
    # 中心 y = wy + dy；脚底 = 中心 - 30。dy=30 时脚底=wy=200 → 真怪。
    real = _item(10, 0.0, 30.0)
    if not flt.filter(_world(0.0, [real]), 0.0).monsters:
        raise AssertionError("脚底落在真实平台的检测应立即放行")
    # dy=330 时中心 530 → 脚底 500，不在平台 → 背景装饰假阳性立即过滤。
    fake = _item(11, 0.0, 330.0)
    if flt.filter(_world(0.0, [fake]), 0.0).monsters:
        raise AssertionError("脚底不在任何真实平台的背景假目标应被过滤")
    flt.set_platform_lookup(lambda x, y: None)
    if flt.filter(_world(0.0, [fake]), 0.0).monsters:
        raise AssertionError("平台查询不可用时应回退轨迹过滤（候选期隐藏）")
    return "平台几何立即过滤背景、放行真怪；查询不可用回退轨迹过滤"


def main() -> int:
    tests = (
        static_phantom_filtered,
        real_moving_kept_and_revive,
        fallback_without_track_id_or_disabled,
        platform_geometry_filter,
    )
    for fn in tests:
        print(f"[PASS] {fn.__name__}: {fn()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
