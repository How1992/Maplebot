"""法师瞬移运行策略（纯逻辑）：水平机会瞬移判定、按键时序与随机冷却。

本模块只做纯计算，不 import 导航/战斗/输入/硬件，供 ``Navigator`` 与 ``Combat``
共用，保证两边使用完全一致的阈值口径：

- 普通行走/追击：剩余距离超过 ``walk_min_dist_px``（默认 2 × 瞬移距离）；
- 聚怪/群攻优先：剩余距离超过 ``horizontal_dist_px + max(walk_prefer_margin_px, tolerance)``，
  且预测落点不能越过目标超过 ``tolerance``；
- 预测落点必须留在当前平台安全边界内（左右各留 ``walk_edge_margin_px``）；
- 瞬移按键与冷却从配置区间随机采样；
- 方向前置/后置与冷却全部来自 mobility 配置，不在状态机里写死。
"""

from __future__ import annotations

import random


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def complete_runtime_cfg(raw: dict | None) -> dict:
    """把旧版/局部 teleport 字典补全成运行期策略配置（真实配置已带全字段时不变）。"""
    cfg = dict(raw or {})
    dist = max(0.0, _as_float(cfg.get("horizontal_dist_px"), 0.0))
    cfg.setdefault("walk_speed_scale_min", 0.8)
    cfg.setdefault("walk_prefer_margin_px", 8.0)
    cfg.setdefault("walk_edge_margin_px", 0.0)
    cfg.setdefault("walk_min_dist_px", 2.0 * dist)
    cfg.setdefault("walk_accel_enabled", True)
    cfg.setdefault("guard_sec", 0.35)
    cfg.setdefault("direction_pre_hold_sec", 0.025)
    cfg.setdefault("up_pre_hold_sec", 0.030)
    cfg.setdefault("up_post_hold_sec", 0.030)
    press = max(0.0, _as_float(cfg.get("press_sec"), 0.0))
    cfg.setdefault("press_min_sec", press)
    cfg.setdefault("press_max_sec", press)
    cooldown = max(0.0, _as_float(cfg.get("cooldown_sec"), 0.0))
    cfg.setdefault("cooldown_min_sec", cooldown)
    cfg.setdefault("cooldown_max_sec", cooldown)
    return cfg


def _sample_range(lo: float, hi: float, rng=None) -> float:
    low = max(0.0, float(lo))
    high = max(0.0, float(hi))
    if low > high:
        low, high = high, low
    if high - low <= 1e-12:
        return low
    source = rng if rng is not None else random
    return float(source.uniform(low, high))


def sample_cooldown_sec(cfg: dict, rng=None) -> float:
    """采样一次瞬移冷却（秒）：优先 cooldown_min/max，老配置回退 cooldown_sec。"""
    fallback = _as_float(cfg.get("cooldown_sec"), 0.0)
    lo = _as_float(cfg.get("cooldown_min_sec"), fallback)
    hi = _as_float(cfg.get("cooldown_max_sec"), fallback)
    return _sample_range(lo, hi, rng)


def sample_press_sec(cfg: dict, rng=None) -> float:
    """采样一次瞬移键按住时长（秒）：优先 press_min/max，老配置回退 press_sec。"""
    fallback = _as_float(cfg.get("press_sec"), 0.0)
    lo = _as_float(cfg.get("press_min_sec"), fallback)
    hi = _as_float(cfg.get("press_max_sec"), fallback)
    return _sample_range(lo, hi, rng)


def direction_pre_hold_sec(cfg: dict, *, vertical: bool = False) -> float:
    """方向键前置按住时长（秒）：向上瞬移与水平瞬移可分别配置。"""
    key = "up_pre_hold_sec" if vertical else "direction_pre_hold_sec"
    return max(0.0, _as_float(cfg.get(key), 0.0))


def up_post_hold_sec(cfg: dict) -> float:
    """向上瞬移发出按键后的上方向后置保持时长（秒）。"""
    return max(0.0, _as_float(cfg.get("up_post_hold_sec"), 0.0))


def horizontal_teleport_direction(
    cfg: dict,
    *,
    current_x: float,
    remaining: float,
    bounds: tuple[float, float] | None,
    tolerance: float = 0.0,
    prefer: bool = False,
    speed_scale: float = 1.0,
) -> int:
    """判断是否触发一次同平台水平瞬移；返回 +1/-1 方向，0 表示不触发。

    与 Maple_xfeat ``walk_to_x`` 判定同口径：
    - 普通模式要求 ``|remaining| > walk_min_dist_px``（默认 2 × 瞬移距离）；
    - ``prefer=True`` 时门槛放宽到 ``distance + max(prefer_margin, tolerance)``，
      并要求预测落点不越过目标超过 ``tolerance``；
    - 预测落点必须仍在平台安全边界内；拿不到平台边界时保守不瞬移。
    """
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return 0
    dist = _as_float(cfg.get("horizontal_dist_px"), 0.0)
    if dist <= 0.0:
        return 0
    try:
        rem = float(remaining)
        cur_x = float(current_x)
        speed = float(speed_scale)
    except (TypeError, ValueError):
        return 0
    if abs(rem) <= 1e-9:
        return 0
    min_scale = _as_float(cfg.get("walk_speed_scale_min"), 0.8)
    if speed + 1e-9 < min_scale:
        return 0
    tol = max(0.0, float(tolerance))
    prefer_margin = max(0.0, _as_float(cfg.get("walk_prefer_margin_px"), 8.0))
    if prefer:
        # 聚怪/AoE 走位允许落在目标站位 ±max(tolerance, prefer_margin) 内：
        # 例如 130px 瞬移、tolerance=16 时，剩余 115px 也可直接瞬移过去
        # （最多越过站位 15px，仍在到站容差内），减少“差一点只走路”的低频瞬移。
        tol_eff = max(tol, prefer_margin)
        threshold = max(0.0, dist - tol_eff)
    else:
        tol_eff = tol
        threshold = _as_float(cfg.get("walk_min_dist_px"), 2.0 * dist)
    if abs(rem) <= threshold + 1e-9:
        return 0
    if bounds is None:
        return 0
    try:
        lo, hi = sorted((float(bounds[0]), float(bounds[1])))
    except (TypeError, ValueError, IndexError):
        return 0
    margin = max(0.0, _as_float(cfg.get("walk_edge_margin_px"), 0.0))
    direction = 1 if rem > 0.0 else -1
    predicted = cur_x + direction * dist
    if predicted < lo + margin - 1e-9 or predicted > hi - margin + 1e-9:
        return 0
    if prefer:
        target = cur_x + rem
        if direction > 0 and predicted > target + tol_eff + 1e-9:
            return 0
        if direction < 0 and predicted < target - tol_eff - 1e-9:
            return 0
    return direction
