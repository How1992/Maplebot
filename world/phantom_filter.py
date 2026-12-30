"""静态背景装饰假阳性过滤（纯视觉/世界模型层，不读内存）。

旧版地图背景/装饰层里画有与真怪同款的幽灵贴图，YOLO 会把它们当怪物检出并标为
可攻击，导致机器人对着背景空挥、追着假目标跑。本模块提供两道纯视觉防线：

1. **平台几何校验（主）**：真怪脚下必然落在已编译的真实平台上；把检测中心按
   ``center_offset_px`` 换算到脚底世界坐标，若该点不在任何真实平台表面容差内，
   直接判为背景装饰。平台查询由运行时从只读拓扑注入，缺失时自动降级。
2. **轨迹位移校验（兜底）**：没有平台查询时，按 ``track_id`` 观察世界坐标跨度，
   静止不动超过 ``confirm_sec`` 的轨迹隐藏；已判静态的轨迹后续大位移可恢复。

阈值全部来自配置；``enabled=False`` 或缺少配置时由上层优雅降级为原样放行。
"""

from __future__ import annotations

import json
import math

from dataclasses import dataclass, replace
from pathlib import Path

from contracts import WorldState

DEFAULT_COMBAT_PROFILE = Path(__file__).resolve().parent.parent / "config" / "combat_profile.json"

_REQUIRED_KEYS = (
    "enabled",
    "platform_check_enabled",
    "center_offset_px",
    "platform_y_tolerance_px",
    "platform_x_margin_px",
    "confirm_sec",
    "static_span_px",
    "move_confirm_px",
    "forget_sec",
    "max_tracks",
)


def _normalize(data: dict) -> dict:
    missing = [key for key in _REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"combat_profile.phantom_filter 缺少字段: {missing}")
    return {
        "enabled": bool(data["enabled"]),
        "platform_check_enabled": bool(data["platform_check_enabled"]),
        "center_offset_px": float(data["center_offset_px"]),
        "platform_y_tolerance_px": max(0.0, float(data["platform_y_tolerance_px"])),
        "platform_x_margin_px": max(0.0, float(data["platform_x_margin_px"])),
        "confirm_sec": max(0.0, float(data["confirm_sec"])),
        "static_span_px": max(0.0, float(data["static_span_px"])),
        "move_confirm_px": max(0.0, float(data["move_confirm_px"])),
        "forget_sec": max(0.0, float(data["forget_sec"])),
        "max_tracks": max(1, int(data["max_tracks"])),
    }


def load_phantom_params(profile_path: Path | str | None = None) -> dict:
    """读取 ``combat_profile.phantom_filter``；缺段返回 disabled（老配置兼容）。"""
    target = Path(profile_path) if profile_path is not None else DEFAULT_COMBAT_PROFILE
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"enabled": False}
    section = payload.get("phantom_filter") if isinstance(payload, dict) else None
    if not isinstance(section, dict) or not bool(section.get("enabled", False)):
        return {"enabled": False}
    return _normalize(section)


@dataclass
class _TrackState:
    ref_x: float
    ref_y: float
    first_ts: float
    last_ts: float
    max_span: float = 0.0
    state: str = "candidate"


class PhantomFilter:
    """按平台几何/轨迹位移过滤静态背景假目标。"""

    def __init__(self, params: dict | None = None, profile_path: Path | str | None = None) -> None:
        if params is None:
            data = load_phantom_params(profile_path)
        else:
            data = dict(params)
            if data.get("enabled", False):
                data = _normalize(data)
        self._enabled = bool(data.get("enabled", False))
        self._platform_check = bool(data.get("platform_check_enabled", False))
        self._center_offset = float(data.get("center_offset_px", 30.0))
        self._y_tolerance = float(data.get("platform_y_tolerance_px", 0.0))
        self._x_margin = float(data.get("platform_x_margin_px", 0.0))
        self._confirm = float(data.get("confirm_sec", 0.0))
        self._static_span = float(data.get("static_span_px", 0.0))
        self._move_confirm = float(data.get("move_confirm_px", 0.0))
        self._forget = float(data.get("forget_sec", 0.0))
        self._max_tracks = int(data.get("max_tracks", 1))
        self._tracks: dict[int, _TrackState] = {}
        self._platform_lookup = None
        self.kept = 0
        self.filtered = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def center_offset_px(self) -> float:
        return self._center_offset

    @property
    def platform_y_tolerance_px(self) -> float:
        return self._y_tolerance

    @property
    def platform_x_margin_px(self) -> float:
        return self._x_margin

    def set_platform_lookup(self, lookup) -> None:
        """注入 ``lookup(world_x, foot_y) -> True/False/None``；None=拓扑不可用。"""
        self._platform_lookup = lookup if callable(lookup) else None

    def reset(self) -> None:
        self._tracks.clear()

    def filter(self, world: WorldState, now: float) -> WorldState:
        """返回过滤后的世界状态副本（不修改入参）。"""
        if not self._enabled:
            return world
        if self._forget > 0.0 and self._tracks:
            stale = [tid for tid, st in self._tracks.items() if now - st.last_ts > self._forget]
            for tid in stale:
                self._tracks.pop(tid, None)
        raw_monsters = world.monsters or ()
        use_platform = self._platform_check and self._platform_lookup is not None
        kept_items: list[dict] = []
        filtered_count = 0
        for item in raw_monsters:
            if not isinstance(item, dict):
                continue
            if bool(item.get("is_guard", False)) or str(item.get("guard_key", "") or ""):
                # 守卫目标（防挂机机制怪）即使长时间静止也不能当背景假阳性过滤。
                kept_items.append(item)
                continue
            try:
                tid = int(item.get("track_id", 0) or 0)
            except (TypeError, ValueError):
                tid = 0
            if tid <= 0:
                # 没有稳定轨迹 ID（MOT 关闭/降级）：不擅自过滤，原样放行。
                kept_items.append(item)
                continue
            try:
                wx = float(world.wx) + float(item.get("dx", 0.0))
                # 世界 y 向下：融合 dy = 玩家脚底 y - 目标框中心 y（目标在上方为正），
                # 故目标中心 world_y = wy - dy；脚底再 + center_offset_px。
                wy = float(world.wy) - float(item.get("dy", 0.0))
                foot_y = wy + self._center_offset
            except (TypeError, ValueError):
                kept_items.append(item)
                continue
            on_platform: bool | None = None
            if use_platform:
                try:
                    on_platform = self._platform_lookup(wx, foot_y)
                except Exception:
                    on_platform = None
                if on_platform is False:
                    filtered_count += 1
                    continue
                if on_platform is True:
                    # 平台几何成立：立即放行，不因“确认窗”延迟真怪响应。
                    kept_items.append(item)
                    continue
            st = self._tracks.get(tid)
            if st is None:
                if len(self._tracks) >= self._max_tracks:
                    oldest = min(self._tracks, key=lambda key: self._tracks[key].last_ts)
                    self._tracks.pop(oldest, None)
                st = _TrackState(ref_x=wx, ref_y=wy, first_ts=now, last_ts=now)
                self._tracks[tid] = st
            else:
                st.last_ts = now
                span = math.hypot(wx - st.ref_x, wy - st.ref_y)
                if span > st.max_span:
                    st.max_span = span
            if st.state != "dynamic":
                if st.max_span >= self._move_confirm:
                    st.state = "dynamic"
                elif now - st.first_ts >= self._confirm:
                    st.state = "dynamic" if st.max_span > self._static_span else "static"
            if st.state == "dynamic":
                kept_items.append(item)
            else:
                filtered_count += 1
        self.kept = len(kept_items)
        self.filtered = filtered_count
        if filtered_count == 0 and len(kept_items) == len(raw_monsters):
            return world
        return replace(world, monsters=kept_items)
