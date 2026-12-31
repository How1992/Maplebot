"""T6.3 受击/击退恢复守卫（第 5 层辅助）。

检测「位置或速度突变」且当前不在合法 JUMP/DROP/CLIMB/ROPE 步骤中：
- 进入可配置的 ``guard_sec`` 守卫窗，期间 runtime 不驱动 Navigator；
- 守卫窗结束后还要求角色在平台上、``vx/vy`` 稳定连续 N 帧才算恢复；
- runtime 在进入和退出守卫时都会调用
  ``Navigator.reset_transient_state_on_resume(now)``，强制重新对位/重规划。

本模块纯逻辑，不 import 导航/输入/画面，阈值全部来自 ``buff_profile.knockback``。
"""

from __future__ import annotations

from dataclasses import dataclass

_REQUIRED = (
    "enabled",
    "vx_spike_px",
    "vy_spike_px",
    "max_step_px",
    "guard_sec",
    "stable_vx_px",
    "stable_vy_px",
    "stable_frames",
    "ignore_actions",
)


@dataclass(frozen=True)
class KnockbackParams:
    enabled: bool
    vx_spike_px: float
    vy_spike_px: float
    max_step_px: float
    guard_sec: float
    stable_vx_px: float
    stable_vy_px: float
    stable_frames: int
    ignore_actions: frozenset[str]
    force_exit_sec: float = 1.0
    # 守卫释放后的最小复入冷却：角色可能仍在落地/下滑，短时间内不得二次触发。
    release_cooldown_sec: float = 0.45
    # 速度尖峰的位移佐证门限（px）：小地图 y 坐标按像素量化（单格约 20px），单帧
    # 抖动经短窗差分会被放大成 ±300px/s 的 vy 尖峰；速度尖峰必须伴随超过该噪声
    # 门限的同帧位移才判为击退，避免平地行走/施法时被误触发。
    vertical_jitter_px: float = 32.0


def load_knockback_params(section: dict) -> KnockbackParams:
    """从 ``buff_profile.knockback`` 解析并校验。"""
    if not isinstance(section, dict):
        raise ValueError("knockback 必须是对象")
    missing = [key for key in _REQUIRED if key not in section]
    if missing:
        raise ValueError(f"knockback 缺少字段: {missing}")
    ignore = section["ignore_actions"]
    if not isinstance(ignore, list) or not ignore:
        raise ValueError("knockback.ignore_actions 必须是非空数组")
    frames = int(section["stable_frames"])
    if frames < 1:
        raise ValueError("knockback.stable_frames 必须 ≥ 1")
    if float(section["guard_sec"]) < 0:
        raise ValueError("knockback.guard_sec 不得为负")
    return KnockbackParams(
        enabled=bool(section["enabled"]),
        vx_spike_px=float(section["vx_spike_px"]),
        vy_spike_px=float(section["vy_spike_px"]),
        max_step_px=float(section["max_step_px"]),
        guard_sec=float(section["guard_sec"]),
        stable_vx_px=float(section["stable_vx_px"]),
        stable_vy_px=float(section["stable_vy_px"]),
        stable_frames=frames,
        ignore_actions=frozenset(str(item).upper() for item in ignore),
        force_exit_sec=max(0.2, float(section.get("force_exit_sec", 1.0))),
        release_cooldown_sec=max(0.0, float(section.get("release_cooldown_sec", 0.45))),
        vertical_jitter_px=max(0.0, float(section.get("vertical_jitter_px", 32.0))),
    )


class KnockbackGuard:
    def __init__(self, params: KnockbackParams) -> None:
        self._p = params
        self._last: tuple[float, float, float, float, float] | None = None
        self._until = 0.0
        self._stable = 0
        self._ready_since = 0.0
        self._reenter_until = 0.0

    @property
    def enabled(self) -> bool:
        return self._p.enabled

    def reset(self) -> None:
        self._last = None
        self._until = 0.0
        self._stable = 0
        self._ready_since = 0.0
        self._reenter_until = 0.0

    def active(self, now: float) -> bool:
        return self._p.enabled and now < self._until

    def release_cooldown_remaining(self, now: float) -> float:
        """守卫释放后的复入冷却剩余秒数（供测试/诊断）。"""
        return max(0.0, float(self._reenter_until) - float(now))

    def observe(self, world, now: float, step_action: str = "") -> bool:
        """检测一次击退突变；返回 True 表示刚触发守卫。"""
        if not self._p.enabled:
            return False
        previous = self._last
        self._last = (
            float(world.wx),
            float(world.wy),
            float(now),
            float(world.vx),
            float(world.vy),
        )
        if now < self._until or now < self._reenter_until:
            # 守卫窗内或刚释放的复入冷却内：只刷新基线，不把落地下滑再次判成击退。
            return False
        if str(step_action or "").upper() in self._p.ignore_actions:
            return False
        if world.rope_id is not None or previous is None:
            return False
        last_x, last_y, last_ts, _, _ = previous
        dt = max(1e-3, float(now) - float(last_ts))
        # dt 过大（卡顿）时不能用位移判定，避免一帧跨屏误触发。
        max_step = self._p.max_step_px
        step_ok = dt <= 0.25
        dx = abs(float(world.wx) - last_x)
        dy = abs(float(world.wy) - last_y)
        # 仅速度尖峰不足以判击退：小地图 y 量化抖动（单格约 20px）经短窗差分会被放大成
        # ±300px/s 的 vy 尖峰，但同帧没有超过量化噪声的纵向位移（实机 234339 多次
        # dx=0/dy=±20.6 或单纯 vy≈±300 的误触发）；真实击退会伴随超过 jitter 门限的
        # 位移，或下一帧继续累计位移被 move_jump 捕获。
        jitter = self._p.vertical_jitter_px
        speed_spike = (
            abs(float(world.vx)) > self._p.vx_spike_px and dx > jitter
        ) or (
            abs(float(world.vy)) > self._p.vy_spike_px and dy > jitter
        )
        step_spike = step_ok and (dx > max_step or dy > max_step)
        if not (speed_spike or step_spike):
            return False
        self._until = float(now) + self._p.guard_sec
        self._stable = 0
        return True

    def ready(self, now: float, world) -> bool:
        """守卫窗结束且角色站稳平台后返回 True；调用方每帧调用一次。"""
        if not self._p.enabled:
            return True
        if now < self._until:
            self._stable = 0
            self._ready_since = 0.0
            return False
        if self._ready_since <= 0.0:
            self._ready_since = float(now)
        # 超时强制放行：平台识别因小地图 Y 量化抖动长期报 None 时，
        # 不能永远卡在 KNOCKBACK 不动（现场 45s 死锁）。
        if float(now) - self._ready_since >= self._p.force_exit_sec:
            self._stable = 0
            self._ready_since = 0.0
            self._reenter_until = max(
                self._reenter_until, float(now) + self._p.release_cooldown_sec
            )
            return True
        if world.rope_id is not None or world.plat_id is None:
            self._stable = 0
            return False
        if (
            abs(float(world.vx)) > self._p.stable_vx_px
            or abs(float(world.vy)) > self._p.stable_vy_px
        ):
            self._stable = 0
            return False
        self._stable += 1
        if self._stable >= self._p.stable_frames:
            self._stable = 0
            self._ready_since = 0.0
            self._reenter_until = max(
                self._reenter_until, float(now) + self._p.release_cooldown_sec
            )
            return True
        return False
