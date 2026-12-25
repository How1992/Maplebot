"""运行模式与按模式隔离的物理标定（单机/双机共享玩法参数，隔离链路延迟标定）。

为什么必须隔离：
- 双机链路 = 串口 CH9329 + 游戏机渲染 + HDMI + 采集卡，实测 obs_lag ≈ 0.186s；
- 单机链路 = 本机窗口 WGC + 本地 HID，延迟明显更小；
- ``obs_lag`` 会进入 StateEstimator 的延迟补偿与地图编译器的落点安全内缩，
  两个模式共用一个值必然有一个模式补偿错误（换模式就出现偏差）。
- 因此：``physics_profile.json`` 继续作为共享基础配置（双机标定直接写它，保持旧行为）；
  单机标定写入 ``config/mode_profiles/single.json`` 覆盖层，运行时合并生成
  ``config/mode_profiles/active_single.json`` 供所有组件读取；双机路径永远不读单机覆盖层。
"""

from __future__ import annotations

import copy
import json
import os
import tempfile

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "config"
MODE_DUAL = "dual"
MODE_SINGLE = "single"
VALID_MODES = (MODE_DUAL, MODE_SINGLE)


def normalize_mode(value) -> str:
    text = str(value or "").strip().lower()
    if text in ("single", "wgc", "单机"):
        return MODE_SINGLE
    return MODE_DUAL


def mode_overlay_path(mode: str, config_dir: Path | str | None = None) -> Path:
    root = Path(config_dir) if config_dir is not None else CONFIG_DIR
    return root / "mode_profiles" / f"{normalize_mode(mode)}.json"


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json_atomic(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _deep_merge(base: dict, overlay: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def calibration_target_path(
    mode: str,
    config_dir: Path | str | None = None,
    base_path: Path | str | None = None,
) -> Path:
    """当前模式的标定结果写入目标：双机写基础 physics_profile，单机写 single 覆盖层。"""
    root = Path(config_dir) if config_dir is not None else CONFIG_DIR
    base = Path(base_path) if base_path is not None else root / "physics_profile.json"
    if normalize_mode(mode) == MODE_SINGLE:
        return mode_overlay_path(mode, root)
    return base


def materialize_effective_profile(
    mode: str,
    *,
    base_path: Path | str | None = None,
    config_dir: Path | str | None = None,
) -> Path:
    """返回当前模式的生效 physics_profile 路径。

    - 双机：直接返回基础 physics_profile.json（零改动、零额外文件）；
    - 单机：基础配置 + ``mode_profiles/single.json`` 覆盖层合并后原子写入
      ``mode_profiles/active_single.json`` 并返回它。
    """
    root = Path(config_dir) if config_dir is not None else CONFIG_DIR
    base = Path(base_path) if base_path is not None else root / "physics_profile.json"
    if normalize_mode(mode) != MODE_SINGLE:
        return base
    merged = _read_json(base)
    overlay = mode_overlay_path(MODE_SINGLE, root)
    if overlay.is_file():
        merged = _deep_merge(merged, _read_json(overlay))
    active = root / "mode_profiles" / "active_single.json"
    return _write_json_atomic(active, merged)


def single_overlay_calibrated(config_dir: Path | str | None = None) -> bool:
    """单机覆盖层是否已写入过 obs_lag（用于启动时提示尚未标定）。"""
    overlay = mode_overlay_path(MODE_SINGLE, config_dir)
    if not overlay.is_file():
        return False
    payload = _read_json(overlay)
    return "obs_lag" in payload


def effective_profile_dict(
    mode: str,
    *,
    base_path: Path | str | None = None,
    config_dir: Path | str | None = None,
) -> dict:
    """只读方式得到当前模式的生效物理配置（不落盘）。"""
    root = Path(config_dir) if config_dir is not None else CONFIG_DIR
    base = Path(base_path) if base_path is not None else root / "physics_profile.json"
    merged = _read_json(base)
    if normalize_mode(mode) == MODE_SINGLE:
        overlay = mode_overlay_path(MODE_SINGLE, root)
        if overlay.is_file():
            merged = _deep_merge(merged, _read_json(overlay))
    return merged
