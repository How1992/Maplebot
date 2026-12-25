"""30 秒环形录制与 ``.jsonl`` 回放（T3.4 配套，供阶段三排错验收）。

引擎侧每帧调用 :meth:`RingRecorder.add` 压入一条记录；环形缓冲按时间窗淘汰，
内存恒定。出问题时一键 :meth:`RingRecorder.export` 导出 ``.jsonl``，再用
``ui_tools/replay.py`` 或 :func:`load_frames` 逐帧回看各层数值。

每帧记录字段（对齐《开发任务蓝图》T3.4 验收要求）::

    ts / wx / wy / vx / vy / eff_x / plat_id / rope_id
    nav_state / step_index / step_total / step_action
    keys / key_priority / key_ttl
    map_id / minimap_ms / yolo_ms / cv_ms / obs_lag / reason
    vision_frame_id / vision_batch_ts / vision_batch_frame_id / camera_dx / camera_dy
    flow_inlier_ratio / vision_bridged / usable_for_attack / vision_reset_reason
    monster_count / yolo_facing / cv_facing / cv_facing_agree
    fused_count / attackable_count / before / behind / overhead / gate_reasons

只记「解析结果 + 运行时快照」，不存截图，导出的文件可直接进回归库。
"""

from __future__ import annotations

import json
import sys
import threading

from collections import deque
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import KeyRequest, ObservationPacket, RouteStep, WorldState

DEFAULT_WINDOW_SEC = 30.0
# 现场 .jsonl 目录保留数量上限：退出保存 / MCP 导出后自动删除更旧的文件。
DEFAULT_MAX_REPLAY_FILES = 20


def prune_replays(
    directory: Path | str,
    max_files: int = DEFAULT_MAX_REPLAY_FILES,
    *,
    keep: Path | str | None = None,
) -> list[Path]:
    """把 ``directory`` 里的 ``*.jsonl`` 限制为最近 ``max_files`` 个，删除最旧的。

    ``keep`` 指定的文件（通常是刚导出的现场）永不删除；删除失败只跳过，不抛异常。
    返回实际删除的文件列表。
    """
    folder = Path(directory)
    limit = max(1, int(max_files))
    try:
        files = [path for path in folder.glob("*.jsonl") if path.is_file()]
    except OSError:
        return []
    excess = len(files) - limit
    if excess <= 0:
        return []
    protected = Path(keep) if keep is not None else None

    def _mtime(path: Path) -> tuple[float, str]:
        try:
            return (float(path.stat().st_mtime), path.name)
        except OSError:
            return (0.0, path.name)

    removable = [path for path in files if protected is None or path != protected]
    removable.sort(key=_mtime)
    removed: list[Path] = []
    for path in removable[:excess]:
        try:
            path.unlink()
        except OSError:
            continue
        removed.append(path)
    return removed


class RingRecorder:
    """定长环形缓冲：按时间窗自动淘汰旧帧。"""

    def __init__(self, window_sec: float = DEFAULT_WINDOW_SEC) -> None:
        window = float(window_sec)
        if window <= 0:
            raise ValueError(f"window_sec 必须为正: {window_sec}")
        self._window = window
        self._frames: deque[dict] = deque()
        self._lock = threading.Lock()
        self.count = 0

    # ---- 写入 -----------------------------------------------------------

    def add(
        self,
        *,
        ts: float,
        world: WorldState | None = None,
        packet: ObservationPacket | None = None,
        step: RouteStep | None = None,
        nav_state: str = "",
        step_index: int = 0,
        step_total: int = 0,
        request: KeyRequest | None = None,
        map_id: int | None = None,
        perf: dict | None = None,
        reason: str = "",
    ) -> dict:
        """压入一帧；返回该帧字典（测试可直接断言）。"""
        frame: dict = {"ts": float(ts)}
        if world is not None:
            frame.update(
                wx=float(world.wx),
                wy=float(world.wy),
                vx=float(world.vx),
                vy=float(world.vy),
                eff_x=float(world.eff_x),
                plat_id=world.plat_id,
                rope_id=world.rope_id,
            )
            # T4.3 融合结果：可攻击数与身前/身后/头顶分布，回放时一眼看出为何没出手。
            fused = list(world.monsters or ())
            frame["fused_count"] = len(fused)
            frame["attackable_count"] = sum(1 for item in fused if item.get("attackable"))
            frame["before"] = sum(1 for item in fused if item.get("side") == "front")
            frame["behind"] = sum(1 for item in fused if item.get("side") == "back")
            frame["overhead"] = sum(1 for item in fused if item.get("height") == "above")
            frame["gate_reasons"] = sorted(
                {str(item.get("gate_reason", "")) for item in fused if item.get("gate_reason")}
            )
        if packet is not None:
            frame["raw_wx"] = packet.raw_wx
            frame["raw_wy"] = packet.raw_wy
            frame["red_dots"] = len(packet.red_dots)
            view = packet.minimap_view
            frame["scroll_offset_x"] = None if view is None else view.scroll_offset_x
            frame["scroll_offset_y"] = None if view is None else view.scroll_offset_y
            frame["match_reason"] = "" if view is None else view.match_reason
            # T4.1 视觉段：纯追加字段，回放时才能看清「框位是否被桥接过、能不能用于攻击判定」。
            vision = packet.vision
            if vision is not None:
                frame["vision_frame_id"] = vision.frame_id
                frame["vision_batch_ts"] = vision.batch_ts
                frame["vision_batch_frame_id"] = vision.batch_frame_id
                frame["camera_dx"] = vision.camera_dx
                frame["camera_dy"] = vision.camera_dy
                frame["flow_inlier_ratio"] = vision.flow_inlier_ratio
                frame["vision_bridged"] = vision.bridged
                frame["usable_for_attack"] = vision.usable_for_attack
                frame["vision_reset_reason"] = vision.reset_reason
            frame["monster_count"] = len(packet.monsters)
            player = packet.yolo_player
            frame["yolo_facing"] = None if player is None else player.get("facing")
            cv_player = packet.cv_player
            frame["cv_facing"] = None if cv_player is None else cv_player.get("facing")
            frame["cv_facing_agree"] = (
                None if cv_player is None else cv_player.get("facing_agree")
            )
        frame["nav_state"] = nav_state
        frame["step_index"] = int(step_index)
        frame["step_total"] = int(step_total)
        if step is not None:
            frame["step_action"] = step.action
            frame["step_src"] = step.src_plat_id
            frame["step_dst"] = step.dst_plat_id
        if request is not None:
            frame["keys"] = list(request.keys)
            frame["key_priority"] = request.priority
            frame["key_ttl"] = request.ttl
        if map_id is not None:
            frame["map_id"] = int(map_id)
        if perf:
            for key in ("minimap_ms", "yolo_ms", "cv_ms", "obs_lag"):
                if key in perf:
                    frame[key] = perf[key]
        frame["reason"] = reason

        with self._lock:
            self._frames.append(frame)
            self.count += 1
            cutoff = frame["ts"] - self._window
            while self._frames and self._frames[0]["ts"] < cutoff:
                self._frames.popleft()
        return frame

    # ---- 读取 / 导出 ----------------------------------------------------

    def frames(self) -> list[dict]:
        with self._lock:
            return list(self._frames)

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    def export(self, path: Path | str) -> Path:
        """导出 ``.jsonl``（每行一帧）；父目录不存在会自动创建。"""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        frames = self.frames()
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for frame in frames:
                handle.write(json.dumps(frame, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
        return target

    def window_span(self) -> float:
        frames = self.frames()
        if len(frames) < 2:
            return 0.0
        return frames[-1]["ts"] - frames[0]["ts"]


def load_frames(path: Path | str) -> list[dict]:
    """读取 ``.jsonl``；空行与损坏行跳过，不让一行坏数据毁掉整份现场。"""
    frames: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                frame = json.loads(line)
            except ValueError:
                continue
            if isinstance(frame, dict) and "ts" in frame:
                frames.append(frame)
    frames.sort(key=lambda item: item["ts"])
    return frames
