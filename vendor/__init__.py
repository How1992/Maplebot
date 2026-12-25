"""源码基线加载引导：vendor 内源码保持原样，只把其包路径加入 sys.path。"""

from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent / "player_localization"


def ensure_paths() -> None:
    """幂等地把源码基线根目录与 wzpy 目录加入 sys.path。"""
    for path in (BASE, BASE / "wz_python_tool"):
        entry = str(path)
        if entry not in sys.path:
            sys.path.insert(0, entry)
