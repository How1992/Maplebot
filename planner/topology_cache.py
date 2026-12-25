"""拓扑三级缓存与失效重建（T3.2）。

三级顺序（蓝图 T3.2 / 一-7）：
1. **进程内存**：同一 ``TopologyCache`` 实例内按 map_id 命中，零 IO；
2. **落盘产物**：``data/compiled/<map_id>.json``，只接受签名一致的产物；
3. **重新编译**：读 ``data/maps/<map_id>.json`` 重建，原子写回后进内存。

失效判据（任一命中即弃用重建，不阻塞主流程）：
- 地图源文件 ``mtime_ns`` / ``size`` 变化；
- 任何影响构图与边生成的参数变化
  （``CompilerParams`` 全部字段：gravity / jump_vy0 / max_fall_speed / walk_speed /
  speed_pct / push_accel + 合并与绳梯容差 + ``compiler`` 段全部边判据）；
- ``COMPILER_VERSION`` / ``SCHEMA_VERSION`` 变化；
- 产物 JSON 损坏、缺 ``signature`` 字段、或签名对不上。

落盘只存解析结果（平台 / 绳梯 / 边 / 参数快照），绝不写角色位置或运行时状态。
"""

from __future__ import annotations

import json
import sys

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planner.map_compiler import (
    DEFAULT_COMPILED_ROOT,
    DEFAULT_MAP_ROOT,
    SCHEMA_VERSION,
    CompiledMap,
    CompilerParams,
    compile_map,
    compute_signature,
    load_compiler_params,
    save_compiled,
)

# 产物 JSON 里允许出现的顶层键：出现别的键说明混入了运行时状态。
_ALLOWED_KEYS = frozenset(
    {
        "schema_version",
        "compiler_version",
        "signature",
        "map_id",
        "map_name",
        "params",
        "platforms",
        "ropes",
        "edges",
    }
)


class TopologyCache:
    """map_id → ``CompiledMap``，带签名校验与自动重建。"""

    def __init__(
        self,
        params: CompilerParams | None = None,
        map_root: Path | str | None = None,
        compiled_root: Path | str | None = None,
    ) -> None:
        self._params = params if params is not None else load_compiler_params()
        self._map_root = Path(map_root) if map_root is not None else DEFAULT_MAP_ROOT
        self._compiled_root = (
            Path(compiled_root) if compiled_root is not None else DEFAULT_COMPILED_ROOT
        )
        self._memory: dict[int, tuple[str, CompiledMap]] = {}
        self.counters = {"memory_hit": 0, "disk_hit": 0, "rebuilt": 0}
        self.last_reason: dict[int, str] = {}

    @property
    def params(self) -> CompilerParams:
        return self._params

    def expected_signature(self, map_id: int) -> str:
        return compute_signature(self._map_path(map_id), self._params)

    def load(self, map_id: int) -> CompiledMap:
        """三级加载：内存 → 落盘 → 重建。失败时抛原始异常（由调用方决定降级）。"""
        map_id = int(map_id)
        expected = self.expected_signature(map_id)

        cached = self._memory.get(map_id)
        if cached is not None and cached[0] == expected:
            self.counters["memory_hit"] += 1
            self.last_reason[map_id] = "memory"
            return cached[1]

        compiled = self._load_disk(map_id, expected)
        if compiled is None:
            compiled = self._rebuild(map_id, expected)
        else:
            self.counters["disk_hit"] += 1
            self.last_reason[map_id] = "disk"

        self._memory[map_id] = (expected, compiled)
        return compiled

    def invalidate(self, map_id: int | None = None) -> None:
        """手动失效（内存层）；不影响落盘产物，下次 load 会重新校验。"""
        if map_id is None:
            self._memory.clear()
            self.last_reason.clear()
        else:
            self._memory.pop(int(map_id), None)
            self.last_reason.pop(int(map_id), None)

    def _map_path(self, map_id: int) -> Path:
        return self._map_root / f"{int(map_id)}.json"

    def _product_path(self, map_id: int) -> Path:
        return self._compiled_root / f"{int(map_id)}.json"

    def _load_disk(self, map_id: int, expected: str) -> CompiledMap | None:
        path = self._product_path(map_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # 损坏 → 重建
        if not isinstance(payload, dict):
            return None
        if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
            return None
        if str(payload.get("signature", "")) != expected:
            return None
        if not set(payload) <= _ALLOWED_KEYS:
            return None  # 混入运行时状态 → 视为脏产物
        try:
            return CompiledMap.from_dict(payload)
        except (KeyError, TypeError, ValueError):
            return None

    def _rebuild(self, map_id: int, expected: str) -> CompiledMap:
        map_path = self._map_path(map_id)
        payload = json.loads(map_path.read_text(encoding="utf-8"))
        compiled = compile_map(payload, self._params, map_id, signature=expected)
        save_compiled(compiled, self._compiled_root)
        self.counters["rebuilt"] += 1
        self.last_reason[map_id] = "rebuilt"
        return compiled
