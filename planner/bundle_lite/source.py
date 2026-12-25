"""只读访问客户端 Bundle 中的 WZJS / TextAsset 节点。"""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path

from .stream_bundle import load_bundle
from .text_json import parse_text_json
from .wzjs import decode_wzjs


class BundleNodeSource:
    def __init__(self, source: Path):
        self.source = Path(source)
        if not self.source.is_dir():
            raise ValueError(f"客户端 Bundle 目录不存在: {self.source}")
        self.json_envs: dict[str, object] = {}
        self.bundle_envs: dict[Path, object] = {}
        self.bundle_inventory: dict[Path, set[str]] = {}
        self.bundle_stats: dict[Path, tuple[int, int]] = {}
        self.nodes: dict[str, dict] = {}
        self.node_sources: dict[str, dict] = {}

    def close(self) -> None:
        for env in self.bundle_envs.values():
            owner = getattr(env, "stream_owner", None)
            if owner:
                try:
                    owner.close()
                except OSError:
                    pass
        self.json_envs.clear()
        self.bundle_envs.clear()
        self.bundle_inventory.clear()
        self.bundle_stats.clear()

    def _find_env(self, pattern: str, resource: str):
        try:
            import UnityPy  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "缺少离线技能提取依赖 UnityPy：请在用于提取的 Python 环境安装 "
                "UnityPy（如 pip install UnityPy），运行时主程序不需要该依赖"
            ) from exc
        candidates = sorted(
            self.source.glob(pattern), key=lambda p: p.stat().st_size, reverse=True
        )
        for path in candidates:
            path = path.resolve()
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if path in self.bundle_stats and stamp != self.bundle_stats[path]:
                raise ValueError(f"提取期间客户端资源包发生变化: {path.name}")
            if path in self.bundle_inventory and resource not in self.bundle_inventory[path]:
                continue
            env = self.bundle_envs.get(path)
            if env is None:
                env = load_bundle(path)
                self.bundle_inventory[path] = set(env.container)
                self.bundle_stats[path] = stamp
            if resource in env.container:
                if path not in self.bundle_envs:
                    self.bundle_envs[path] = env
                return env
            if path not in self.bundle_envs:
                owner = getattr(env, "stream_owner", None)
                if owner:
                    owner.close()
                del env
                gc.collect()
        raise FileNotFoundError(f"在 {pattern} 中找不到客户端资源: {resource}")

    def node_root(self, sheet: str) -> dict:
        if sheet not in self.nodes:
            text_asset = sheet.startswith("String/")
            suffix = "json" if text_asset else "wzjson"
            path = f"Assets/WzAssets/Json/{sheet}.{suffix}"
            env = self.json_envs.get(path)
            if env is None:
                env = self._find_env("json_*.bundle", path)
                self.json_envs[path] = env
            obj = env.container[path].deref()
            if text_asset:
                if obj.type.name != "TextAsset":
                    raise TypeError(f"客户端资源类型不是 TextAsset: {path}")
                script = obj.read().m_Script
                raw = (
                    script.encode("utf-8", "surrogateescape")
                    if isinstance(script, str)
                    else bytes(script)
                )
                self.nodes[sheet], notes = parse_text_json(raw)
            else:
                raw = obj.get_raw_data()
                self.nodes[sheet] = decode_wzjs(raw)
                notes = []
            self.node_sources[sheet] = {
                "asset_path": path,
                "format": "TextAsset" if text_asset else "WZJS",
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "normalization_notes": notes,
            }
        return self.nodes[sheet]

    def skill_job_ids(self) -> list[int]:
        found: set[int] = set()
        prefix = "Assets/WzAssets/Json/Skill/"
        for env in self.bundle_envs.values():
            for path in env.container:
                if not path.startswith(prefix) or not path.endswith(".wzjson"):
                    continue
                name = path[len(prefix):-len(".wzjson")]
                if name.isdigit():
                    found.add(int(name))
        return sorted(found)
