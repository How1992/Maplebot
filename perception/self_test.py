"""T2.1 采集自检：时间基 / 帧泵 / 耗时占位 / 分层约束。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.self_test
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.self_test --live
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m perception.self_test --live --source card
"""

from __future__ import annotations

import argparse
import ast
import sys
import threading
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import ObservationPacket
from perception.capture_source import CaptureSource
from perception.pump import PerceptionPump
from perception.timing import PERF_KEYS, PerceptionTimings

_FORBIDDEN_IMPORTS = {"world", "planner", "motion", "brain", "input"}


class _QueueSource(CaptureSource):
    """测试桩：按队列吐帧，队列空即返回 None（泵自然退出）。"""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._closed = False
        self.emitted: list[float] = []

    def get_frame(self) -> tuple[np.ndarray, float] | None:
        if self._closed or not self._frames:
            return None
        ts = time.perf_counter()
        self.emitted.append(ts)
        return self._frames.pop(0), ts

    def close(self) -> None:
        self._closed = True


class _IdleSource(CaptureSource):
    """测试桩：永远没有帧，用于验证 close 能唤醒阻塞中的取帧线程。"""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._closed = False

    def get_frame(self) -> tuple[np.ndarray, float] | None:
        self._event.wait()
        return None

    def close(self) -> None:
        self._closed = True
        self._event.set()


def timing_placeholders() -> str:
    timings = PerceptionTimings()
    snapshot = timings.snapshot()
    if tuple(snapshot) != PERF_KEYS:
        raise AssertionError(f"快照键序与契约不符: {tuple(snapshot)}")
    if any(value != 0.0 for value in snapshot.values()):
        raise AssertionError(f"未接入支路必须是 0.0 占位: {snapshot}")
    timings.minimap_ms = 1.5
    timings.obs_lag = 0.032
    if timings.snapshot()["minimap_ms"] != 1.5 or timings.snapshot()["obs_lag"] != 0.032:
        raise AssertionError("写入后快照未同步")
    return f"keys={PERF_KEYS}, placeholders=0.0, write-through=ok"


def packet_ts() -> str:
    frames = [np.full((6, 6, 3), index, dtype=np.uint8) for index in range(8)]
    source = _QueueSource(frames)
    timings = PerceptionTimings()
    pump = PerceptionPump(source, timings)
    seen: list[tuple[ObservationPacket, np.ndarray]] = []
    pump.add_consumer(lambda packet, frame: seen.append((packet, frame)))
    pump.start()
    pump.join(2.0)
    if pump.is_alive:
        raise AssertionError("帧泵未在 2s 内退出")
    if pump.last_error:
        raise AssertionError(f"帧泵异常: {pump.last_error}")
    if len(seen) != len(frames):
        raise AssertionError(f"丢帧: 收到 {len(seen)}/{len(frames)}")
    ts = [packet.ts for packet, _ in seen]
    if any(later <= earlier for earlier, later in zip(ts, ts[1:])):
        raise AssertionError(f"ts 非严格单调递增: {ts}")
    if any(packet.ts != emitted for (packet, _), emitted in zip(seen, source.emitted)):
        raise AssertionError("ObservationPacket.ts 与取帧瞬间时间戳不一致")
    for packet, _ in seen:
        if packet.raw_wx is not None or packet.raw_wy is not None:
            raise AssertionError("T2.1 尚不应产出坐标")
        if packet.monsters or packet.drops or packet.alerts:
            raise AssertionError("第 1 层采集泵不得产出业务字段")
    return f"frames={len(ts)}, ts_strict_monotonic=yes, packet_only_ts=yes"


def close_wakes_idle() -> str:
    source = _IdleSource()
    pump = PerceptionPump(source)
    pump.start()
    time.sleep(0.2)
    if not pump.is_alive:
        raise AssertionError("空闲时取帧线程不应退出（应阻塞等待帧事件）")
    started = time.perf_counter()
    pump.stop()
    pump.join(2.0)
    elapsed = time.perf_counter() - started
    if pump.is_alive:
        raise AssertionError("close 未能唤醒阻塞中的取帧线程")
    return f"blocked_while_idle=yes, close_wake={elapsed * 1000:.1f}ms"


def dot_y_offset() -> str:
    """小地图黄点 → 脚底的 Y 偏移读取与应用（缺失必须按 0，保持旧行为）。"""
    import json as _json
    import tempfile

    from perception.minimap import load_dot_y_offset_px

    if load_dot_y_offset_px() < 0.0:
        raise AssertionError("默认配置的 minimap_dot_y_offset_px 不应为负")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "p.json"
        path.write_text(_json.dumps({"minimap_dot_y_offset_px": 44}), encoding="utf-8")
        if load_dot_y_offset_px(path) != 44.0:
            raise AssertionError("偏移读取失败")
        path.write_text(_json.dumps({}), encoding="utf-8")
        if load_dot_y_offset_px(path) != 0.0:
            raise AssertionError("缺字段必须按 0（旧行为）")
        path.write_text(_json.dumps({"minimap_dot_y_offset_px": "abc"}), encoding="utf-8")
        if load_dot_y_offset_px(path) != 0.0:
            raise AssertionError("非法值必须按 0")
        path.write_text("{bad json", encoding="utf-8")
        if load_dot_y_offset_px(path) != 0.0:
            raise AssertionError("损坏文件必须按 0")
        if load_dot_y_offset_px(Path(folder) / "missing.json") != 0.0:
            raise AssertionError("缺文件必须按 0")
    return f"默认={load_dot_y_offset_px():.0f}px，缺字段/非法/损坏/缺文件均按 0"


def layer_boundary() -> str:
    package = Path(__file__).resolve().parent
    problems: list[str] = []
    checked = 0
    for path in sorted(package.glob("*.py")):
        if path.name == "__init__.py" or path.name.endswith("self_test.py"):
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _FORBIDDEN_IMPORTS:
                        problems.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    problems.append(f"{path.name}: from {node.module}")
            elif isinstance(node, ast.Call) and _is_sleep_call(node.func):
                problems.append(f"{path.name}: 视觉线程禁用 sleep 轮询")
    if problems:
        raise AssertionError("; ".join(problems))
    return f"modules={checked}, no_business_imports=yes, no_sleep=yes"


def _is_sleep_call(func: ast.expr) -> bool:
    if isinstance(func, ast.Attribute):
        return func.attr == "sleep" and isinstance(func.value, ast.Name) and func.value.id == "time"
    return isinstance(func, ast.Name) and func.id == "sleep"


def _parse_roi(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = [int(part) for part in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi 格式应为 x,y,w,h")
    return parts[0], parts[1], parts[2], parts[3]


def _build_live_source(args: argparse.Namespace):
    if args.source == "card":
        from perception.capture_source import CaptureCardSource

        overrides = {}
        if args.device is not None:
            overrides["device_index"] = args.device
        if args.width is not None:
            overrides["width"] = args.width
        if args.height is not None:
            overrides["height"] = args.height
        if args.roi is not None:
            overrides["roi"] = _parse_roi(args.roi)
        return CaptureCardSource.from_profile(**overrides)
    from perception.capture_source import WGCCaptureSource

    return WGCCaptureSource(window_title=args.title, max_fps=args.max_fps)


def live_capture(args: argparse.Namespace) -> str:
    source = _build_live_source(args)
    timings = PerceptionTimings()
    pump = PerceptionPump(source, timings)
    samples: list[tuple[float, float]] = []
    shapes: set[tuple[int, ...]] = set()
    first_frame = threading.Event()

    def consume(packet: ObservationPacket, frame: np.ndarray) -> None:
        first_frame.set()
        samples.append((packet.ts, source.obs_lag))
        shapes.add(frame.shape)

    pump.add_consumer(consume)
    pump.start()
    try:
        if not first_frame.wait(args.startup_timeout):
            detail = getattr(source, "last_capture_error", "") or "未发现可捕获的游戏窗口"
            raise AssertionError(f"{args.startup_timeout:g}s 内无帧：{detail}")
        time.sleep(args.seconds)
    finally:
        pump.stop()
        pump.join(3.0)
    if pump.last_error:
        raise AssertionError(f"帧泵异常: {pump.last_error}")
    if len(samples) < 2:
        raise AssertionError("样本不足以评估帧率")
    ts = [packet_ts for packet_ts, _ in samples]
    if any(later <= earlier for earlier, later in zip(ts, ts[1:])):
        raise AssertionError("ts 非严格单调递增")
    span = ts[-1] - ts[0]
    fps = (len(ts) - 1) / span if span > 0 else 0.0
    gaps = sorted(later - earlier for earlier, later in zip(ts, ts[1:]))
    p95_gap = gaps[min(len(gaps) - 1, int(len(gaps) * 0.95))]
    lags = sorted(lag for _, lag in samples)
    avg_lag = sum(lags) / len(lags)
    if fps < args.min_fps:
        raise AssertionError(f"帧率 {fps:.1f} 低于验收线 {args.min_fps:g}")
    return (
        f"backend={source.backend}, frames={len(ts)}, fps={fps:.1f}, "
        f"p95_gap={p95_gap * 1000:.1f}ms, "
        f"obs_lag_avg={avg_lag * 1000:.1f}ms, obs_lag_max={lags[-1] * 1000:.1f}ms, "
        f"shape={sorted(shapes)}"
    )


def map_name_fuzzy_fallback() -> str:
    """地图名 OCR：精确优先；仅“唯一明显接近”时允许模糊兜底，歧义/乱码拒绝。"""
    import json
    import tempfile

    from vendor import ensure_paths

    ensure_paths()
    from src.vision.asset_downloader import AssetDownloader
    from src.vision.map_resolver import MapResolver

    entries = [
        {"map_id": 105050000, "name_cn": "蚂蚁洞Ⅰ", "name_en": "", "street": "迷宫",
         "ocr_aliases": ["迷宫蚂蚁洞Ⅰ"], "mob_ids": []},
        {"map_id": 105050100, "name_cn": "蚂蚁洞Ⅱ", "name_en": "", "street": "迷宫",
         "ocr_aliases": ["迷宫蚂蚁洞Ⅱ"], "mob_ids": []},
        {"map_id": 250010501, "name_cn": "迷雾森林", "name_en": "", "street": "武陵",
         "ocr_aliases": [], "mob_ids": []},
        {"map_id": 677000010, "name_cn": "迷雾森林", "name_en": "", "street": "迷你地图",
         "ocr_aliases": [], "mob_ids": []},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "local_maps.json"
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        resolver = MapResolver(
            downloader=AssetDownloader(output_dir=tmp, allow_online=False),
            local_maps_file=str(path),
            custom_mobs_file=str(Path(tmp) / "custom_mobs.json"),
        )
        exact = resolver.resolve_map_id_by_name("蚂蚁洞Ⅰ")
        fuzzy = resolver.resolve_map_id_by_name("蚂蚊洞I")
        ambiguous = resolver.resolve_map_id_by_name("迷失森林")
        garbage = resolver.resolve_map_id_by_name("蚂救润1")
    if exact is None or exact["map_id"] != 105050000:
        raise AssertionError(f"精确名称应命中 105050000: {exact}")
    if fuzzy is None or fuzzy["map_id"] != 105050000:
        raise AssertionError(f"单字 OCR 误读应唯一模糊命中 105050000: {fuzzy}")
    if ambiguous is not None:
        raise AssertionError(f"同名/歧义地图不得模糊猜测: {ambiguous}")
    if garbage is not None:
        raise AssertionError(f"差异过大的乱码不得强行匹配: {garbage}")
    return "精确命中/单字误读唯一模糊命中/歧义与乱码拒绝 全部通过"


def map_name_roman_suffix_ocr_fix() -> str:
    """标题末尾 Ⅳ 被 OCR 读成 IF/1F 时应纠正为 Ⅳ，不能被模糊匹配误判成 Ⅰ。"""
    import json
    import tempfile

    from perception.map_name import MapNameAdapter, _fix_roman_suffix_ocr

    if _fix_roman_suffix_ocr("死亡之林IF") != "死亡之林Ⅳ":
        raise AssertionError("IF 尾部噪声应纠正为 Ⅳ")
    if _fix_roman_suffix_ocr("死亡之林1F") != "死亡之林Ⅳ":
        raise AssertionError("1F 尾部噪声应纠正为 Ⅳ")
    if _fix_roman_suffix_ocr("死亡之林IF") == "死亡之林Ⅰ":
        raise AssertionError("不得把 Ⅳ 噪声纠正成 Ⅰ")
    entries = [
        {"map_id": 211041100, "name_cn": "死亡之林Ⅰ", "name_en": "", "street": "神秘岛",
         "ocr_aliases": [], "mob_ids": []},
        {"map_id": 211041200, "name_cn": "死亡之林Ⅱ", "name_en": "", "street": "神秘岛",
         "ocr_aliases": [], "mob_ids": []},
        {"map_id": 211041300, "name_cn": "死亡之林Ⅲ", "name_en": "", "street": "神秘岛",
         "ocr_aliases": [], "mob_ids": []},
        {"map_id": 211041400, "name_cn": "死亡之林Ⅳ", "name_en": "", "street": "神秘岛",
         "ocr_aliases": [], "mob_ids": []},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "local_maps.json"
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        adapter = MapNameAdapter(local_maps_file=str(path))
        for raw in ("死亡之林IF", "死亡之林1F", "死亡之林IV", "死亡之林Ⅳ"):
            name, info = adapter._resolve_ocr_name(raw)  # noqa: SLF001
            if not info or int(info["map_id"]) != 211041400:
                raise AssertionError(
                    f"{raw!r} 应命中 死亡之林Ⅳ/211041400，实际 {name!r}/{info}"
                )
        name, info = adapter._resolve_ocr_name("死亡之林Ⅰ")  # noqa: SLF001
        if not info or int(info["map_id"]) != 211041100:
            raise AssertionError(f"精确 Ⅰ 不应受 Ⅳ 纠正影响: {name!r}/{info}")
    return "IF/1F/IV/Ⅳ 均命中死亡之林Ⅳ，精确 Ⅰ 保持命中 Ⅰ"


def map_name_banner_noise_filter() -> str:
    """OCR 横幅噪声过滤：纯英文噪声丢弃；含本地正式名称的复合串保留并精确命中直接切图。"""
    import json
    import tempfile

    from perception.map_name import MapNameAdapter, _is_banner_noise

    entries = [
        {"map_id": 103000105, "name_cn": "地铁一号线<第4地区>", "name_en": "",
         "street": "废弃都市", "ocr_aliases": [], "mob_ids": []},
        {"map_id": 103000100, "name_cn": "地铁售票处", "name_en": "",
         "street": "废弃都市", "ocr_aliases": ["地铁售票"], "mob_ids": []},
    ]
    if not _is_banner_noise("WelcometoScania") or not _is_banner_noise("EweleometoScania"):
        raise AssertionError("Welcome/Scania 英文横幅应识别为噪声")
    if _is_banner_noise("地铁售票处"):
        raise AssertionError("正常中文地图名不应被误判为噪声")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "local_maps.json"
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        adapter = MapNameAdapter(local_maps_file=str(path))
        for noise in ("WelcometoScania", "EweleometoScania", "WelcometoS"):
            cleaned, info = adapter._resolve_ocr_name(noise)  # noqa: SLF001
            if cleaned is not None or info is not None:
                raise AssertionError(f"纯英文噪声应过滤: {noise} -> {cleaned}/{info}")
        cleaned, info = adapter._resolve_ocr_name(  # noqa: SLF001
            "地铁售票处废弃都市地铁地图WelcometoSca"
        )
        if cleaned != "地铁售票处" or not info or int(info["map_id"]) != 103000100:
            raise AssertionError(f"含正式名称的噪声复合串应选用本地正式名: {cleaned}/{info}")
        cleaned, info = adapter._resolve_ocr_name("地铁一号线<第4地区>")  # noqa: SLF001
        if cleaned != "地铁一号线<第4地区>" or not info or int(info["map_id"]) != 103000105:
            raise AssertionError(f"正常精确地图名应保留: {cleaned}/{info}")

        # 1) 本地正式名称精确命中不同 map_id：首帧直接切换，不等第二次确认。
        adapter._map_id = 103000105  # noqa: SLF001
        adapter._map_name = "地铁一号线<第4地区>"  # noqa: SLF001
        _, info_booth = adapter._resolve_ocr_name("地铁售票处")  # noqa: SLF001
        adapter._commit("地铁售票处", info_booth)  # noqa: SLF001
        if adapter.map_id != 103000100:
            raise AssertionError(f"精确正式名称命中新图应立即切图，实际 {adapter.map_id}")
        # 2) 非精确别名仍走两次确认，且纯英文噪声不会清空候选计数。
        adapter2 = MapNameAdapter(local_maps_file=str(path))
        adapter2._map_id = 103000105  # noqa: SLF001
        _, info_alias = adapter2._resolve_ocr_name("地铁售票")  # noqa: SLF001
        adapter2._commit("地铁售票", info_alias)  # noqa: SLF001
        if adapter2.map_id != 103000105 or adapter2._candidate_hits != 1:  # noqa: SLF001
            raise AssertionError("非精确别名首帧应只计候选，不应立即切图")
        adapter2._commit("WelcometoScania", None)  # noqa: SLF001
        if adapter2._candidate_hits != 1:  # noqa: SLF001
            raise AssertionError("纯英文噪声帧不得清空已累积的新地图候选")
        adapter2._commit("地铁售票", info_alias)  # noqa: SLF001
        if adapter2.map_id != 103000100:
            raise AssertionError(f"两次命中后应切到新图，实际 {adapter2.map_id}")

        # 3) 模拟完整 _recognize：1x 读到 WelcometoScania 噪声，3x 读到含噪声复合串。
        adapter3 = MapNameAdapter(local_maps_file=str(path))
        adapter3._map_id = 103000105  # noqa: SLF001
        adapter3._map_name = "地铁一号线<第4地区>"  # noqa: SLF001
        adapter3._resolver.extract_map_name_from_frame = lambda frame: "WelcometoScania"  # noqa: SLF001
        adapter3._resolver._extract_map_name_timed = (  # noqa: SLF001
            lambda frame, high_precision=False, pass_name="": "地铁售票处废弃都市地铁地图WelcometoSca"
        )
        adapter3._precision_at = 0.0  # noqa: SLF001
        adapter3._recognize(np.zeros((10, 10, 3), dtype=np.uint8), epoch=adapter3._title_epoch)  # noqa: SLF001
        if adapter3.map_id != 103000100:
            raise AssertionError(f"noise→3x 兜底应在首轮切图，实际 {adapter3.map_id}")
    return "纯英文噪声过滤；复合串提取本地正式名；正式名首帧直切；噪声不清候选；_recognize 兜底切图"


def map_name_ocr_log_dedup() -> str:
    """OCR 地图日志：1x 漏字与 3x 救回交替复识别不再刷原文，只在真正切图时写一条汇总。"""
    import contextlib
    import io
    import json
    import tempfile

    from logbus import get_bus
    from perception.map_name import MapNameAdapter

    entries = [
        {"map_id": 103000105, "name_cn": "地铁一号线<第4地区>", "name_en": "",
         "street": "废弃都市", "ocr_aliases": [], "mob_ids": []},
    ]
    bus = get_bus()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "local_maps.json"
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        adapter = MapNameAdapter(local_maps_file=str(path))

        def fake_1x(frame):
            adapter._on_ocr_pass_log(  # noqa: SLF001
                ["庞弃都市地铁", "地铁一号线<第地区>"], "地铁一号线<第地区>", "1"
            )
            return "地铁一号线<第地区>"

        def fake_3x(frame, high_precision=False, pass_name=""):
            adapter._on_ocr_pass_log(  # noqa: SLF001
                ["废弃都市地铁", "地铁一号线<第4地区>"], "地铁一号线<第4地区>", "切图3x"
            )
            return "地铁一号线<第4地区>"

        adapter._resolver.extract_map_name_from_frame = fake_1x  # noqa: SLF001
        adapter._resolver._extract_map_name_timed = fake_3x  # noqa: SLF001
        before = len([e for e in bus.entries() if e.source == "map_ocr"])
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for _ in range(15):
                adapter._precision_at = 0.0  # noqa: SLF001 强制每轮都走 1x→3x 交替
                adapter._recognize(frame, epoch=adapter._title_epoch)  # noqa: SLF001
        stdout_text = buf.getvalue()
        if "OCR地图原文" in stdout_text or "OCR地图选用" in stdout_text:
            raise AssertionError(f"默认不应逐趟打印 OCR 原文到 stdout: {stdout_text!r}")
        if adapter.map_id != 103000105:
            raise AssertionError(f"3x 救回应确认正确地图: {adapter.map_id}")
        added = [e for e in bus.entries() if e.source == "map_ocr"][before:]
        # 仅首趟切图 1 条 + 未命中限频日志至多 1 条；绝不随 15 趟循环线性增长
        if len(added) > 2:
            raise AssertionError(f"复识别日志未去重: {[e.message for e in added]}")

        # 未识别前持续乱码：未命中日志也受 60s 限频约束
        adapter2 = MapNameAdapter(local_maps_file=str(path))

        def fake_garbage(frame):
            adapter2._on_ocr_pass_log(["???"], "???", "1")  # noqa: SLF001
            return "???"

        adapter2._resolver.extract_map_name_from_frame = fake_garbage  # noqa: SLF001
        before2 = len([e for e in bus.entries() if e.source == "map_ocr"])
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(20):
                adapter2._commit("???", None)  # noqa: SLF001
                adapter2._next_at = 0.0  # noqa: SLF001 绕过退避连调
        added2 = [e for e in bus.entries() if e.source == "map_ocr"][before2:]
        if len(added2) > 1:
            raise AssertionError(f"持续未命中应限频为 60s 最多一条: {len(added2)} 条")
    return "1x漏字/3x救回交替复识别 15 趟不再刷原文，仅首趟 1 条；持续未命中 60s 限频"


def capture_geometry_retry_helper() -> str:
    """GPU 捕获启动窗口几何有限次重试：前两次 None，第三次返回尺寸；始终失败有界退出。"""
    from perception.capture_source import wait_for_window_geometry

    class _Stub:
        def __init__(self, ok_at: int | None) -> None:
            self.hwnd = 0
            self.calls = 0
            self.ok_at = ok_at

        def find_game_window(self):
            self.hwnd = 9307112
            return self.hwnd

        def get_client_rect(self):
            self.calls += 1
            if self.ok_at is not None and self.calls >= self.ok_at:
                return {"width": 1366, "height": 768}
            return None

    ok = _Stub(3)
    rect = wait_for_window_geometry(ok, attempts=4, interval_sec=0.0)
    if rect != {"width": 1366, "height": 768} or ok.calls != 3:
        raise AssertionError(f"有限重试应命中窗口几何: rect={rect} calls={ok.calls}")
    bad = _Stub(None)
    if wait_for_window_geometry(bad, attempts=4, interval_sec=0.0) is not None or bad.calls != 4:
        raise AssertionError(f"持续失败应有限次退出: calls={bad.calls}")
    return "窗口几何重试 4 次：第 3 次成功返回；始终失败有界返回 None"


def template_occlusion_fallback() -> str:
    """角色/怪局部遮挡使整图 NCM 掉到阈值以下时，3x3 分块回退仍可命中；目标消失不误命中。"""
    import tempfile

    import cv2

    from perception.guard_recognition import (
        ActiveClearTemplateMatcher,
        match_template_occlusion_tolerant,
    )

    rng = np.random.default_rng(7)
    # 结构化模板：4x4 明暗方块（每象限都有判别特征），模拟 箱子/守卫 小模板
    template = np.zeros((40, 28), dtype=np.uint8)
    for gy in range(4):
        for gx in range(4):
            template[gy * 10:(gy + 1) * 10, gx * 7:(gx + 1) * 7] = 40 + int(
                rng.integers(0, 190)
            )
    template = cv2.GaussianBlur(template, (3, 3), 0)

    frame = np.full((200, 260), 90, dtype=np.uint8)
    frame = np.clip(
        frame.astype(np.int32)
        + np.random.default_rng(11).integers(-12, 13, size=frame.shape),
        0,
        255,
    ).astype(np.uint8)
    origin_x, origin_y = 150, 96
    frame[origin_y:origin_y + 40, origin_x:origin_x + 28] = template

    # 1) 无遮挡：整图直接命中，bbox 精确
    hit, raw = match_template_occlusion_tolerant(frame, template, 0.7)
    if hit is None or hit[2] or hit[0] < 0.95:
        raise AssertionError(f"无遮挡应整图命中: hit={hit} raw={raw}")
    if abs(hit[1][0] - origin_x) > 1.5 or abs(hit[1][1] - origin_y) > 1.5:
        raise AssertionError(f"无遮挡 bbox 错位: {hit[1]}")

    # 2) 模拟角色挡在目标前：覆盖目标左侧约 57% 宽度（只剩右侧一列可见）
    #    3x3 分块回退：可见整列 3/9 块，占比 0.357 ≥ 0.34 阈值 → 仍应命中
    occluded = frame.copy()
    occluded[origin_y - 4:origin_y + 44, origin_x - 6:origin_x + 16] = 230
    hit2, raw2 = match_template_occlusion_tolerant(occluded, template, 0.7)
    if raw2 is None or raw2 >= 0.7:
        raise AssertionError(f"遮挡后整图分数应低于阈值: raw={raw2} hit={hit2}")
    if hit2 is None or not hit2[2]:
        raise AssertionError(f"遮挡后应走 3x3 分块回退命中: hit={hit2} raw={raw2}")
    if hit2[3] < 0.34 or hit2[0] < 0.76:
        raise AssertionError(f"分块可见占比/置信度不足: {hit2}")
    if abs(hit2[1][0] - origin_x) > 6.0 or abs(hit2[1][1] - origin_y) > 6.0:
        raise AssertionError(f"遮挡回退 bbox 偏差过大: {hit2[1]}")
    # 覆盖超 2/3（只剩极窄一条）时仍应判不足、不得硬凑命中
    too_much = frame.copy()
    too_much[origin_y - 4:origin_y + 44, origin_x - 6:origin_x + 22] = 230
    if match_template_occlusion_tolerant(too_much, template, 0.7)[0] is not None:
        raise AssertionError("遮挡超过 2/3 时不应回退命中")

    # 3) 目标消失（箱子被清掉）：不得命中
    removed = frame.copy()
    removed[origin_y:origin_y + 40, origin_x:origin_x + 28] = 90
    hit3, raw3 = match_template_occlusion_tolerant(removed, template, 0.7)
    if hit3 is not None:
        raise AssertionError(f"目标消失不应命中: hit={hit3} raw={raw3}")

    # 4) ActiveClearTemplateMatcher 走同一回退，且未命中仍保留整图诊断分
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "box.png"
        cv2.imwrite(str(path), template)
        matcher = ActiveClearTemplateMatcher()
        hit_m = matcher.match(occluded, str(path), threshold=0.7)
        if hit_m is None or not hit_m.get("partial") or hit_m["score"] < 0.76:
            raise AssertionError(f"消除步骤模板遮挡回退失败: {hit_m}")
        if matcher.match(removed, str(path), threshold=0.7) is not None:
            raise AssertionError("消除步骤目标消失不应命中")
        if matcher.last_score is None:
            raise AssertionError("未命中时应保留整图最佳分 last_score 供诊断")
    return "整图命中正常；遮挡 57% 时 3x3 分块回退命中(bbox 偏差<6px)；遮挡>2/3 与目标消失不误命中"


_OFFLINE_TESTS = (
    ("timing", timing_placeholders),
    ("packet_ts", packet_ts),
    ("close_wake", close_wakes_idle),
    ("dot_y_offset", dot_y_offset),
    ("layering", layer_boundary),
    ("map_name_fuzzy", map_name_fuzzy_fallback),
    ("map_name_roman_suffix", map_name_roman_suffix_ocr_fix),
    ("map_name_noise", map_name_banner_noise_filter),
    ("map_name_log_dedup", map_name_ocr_log_dedup),
    ("capture_geometry_retry", capture_geometry_retry_helper),
    ("template_occlusion", template_occlusion_fallback),
)
_LIVE_TEST = ("live_60hz", live_capture)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T2.1 采集自检")
    parser.add_argument("--live", action="store_true", help="追加真实 60Hz 采集验收")
    parser.add_argument("--source", choices=("wgc", "card"), default="wgc", help="live 验收使用的采集通道")
    parser.add_argument("--title", default="冒险岛怀旧服")
    parser.add_argument("--device", type=int, default=None, help="覆盖 capture_profile.json 的采集卡设备序号")
    parser.add_argument("--width", type=int, default=None, help="覆盖 capture_profile.json 的协商宽度")
    parser.add_argument("--height", type=int, default=None, help="覆盖 capture_profile.json 的协商高度")
    parser.add_argument("--roi", default=None, help="覆盖 capture_profile.json 的裁切区域 x,y,w,h")
    parser.add_argument("--max-fps", type=float, default=60.0)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--min-fps", type=float, default=55.0)
    parser.add_argument("--startup-timeout", type=float, default=10.0)
    parser.add_argument(
        "--only",
        choices=[name for name, _ in _OFFLINE_TESTS] + [_LIVE_TEST[0]],
        default=None,
    )
    args = parser.parse_args(argv)

    failures = 0
    for name, test in _OFFLINE_TESTS:
        if args.only and name != args.only:
            continue
        try:
            detail = test()
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {name}: {exc}")

    live_name, live_test = _LIVE_TEST
    if args.live or args.only == live_name:
        try:
            detail = live_test(args)
            print(f"[PASS] {live_name}: {detail}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {live_name}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
