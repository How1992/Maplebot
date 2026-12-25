"""第 1 层三路耗时统计：直接供 HUD 的 ``UIStateSnapshot.perf`` 消费。

口径：
- ``minimap_ms / yolo_ms / cv_ms`` 为各支路最近一次耗时（毫秒），
  对应支路尚未接入时保持 0.0 占位（T2.1 只搭架子，由 T2.2 / T4.1 / T4.2 填充）；
- ``obs_lag`` 为采集侧发布到消费侧取到的滞后（秒），与
  ``physics_profile.json`` 的 ``obs_lag`` 同单位，T2.4 延迟补偿直接消费。

每个字段只有单一线程写入，``snapshot()`` 只做只读拷贝，HUD 按 10~15Hz 拉取。
"""

from __future__ import annotations

from dataclasses import dataclass

PERF_KEYS = ("minimap_ms", "yolo_ms", "cv_ms", "obs_lag")


@dataclass
class PerceptionTimings:
    """各感知支路最近一次耗时；未接入的支路为 0.0。"""

    minimap_ms: float = 0.0
    yolo_ms: float = 0.0
    cv_ms: float = 0.0
    obs_lag: float = 0.0

    def snapshot(self) -> dict[str, float]:
        """返回可直接放进 ``UIStateSnapshot.perf`` 的只读快照。"""
        return {
            "minimap_ms": self.minimap_ms,
            "yolo_ms": self.yolo_ms,
            "cv_ms": self.cv_ms,
            "obs_lag": self.obs_lag,
        }
