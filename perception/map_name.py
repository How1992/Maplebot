"""第 1 层地图名 OCR 适配层（T2.2）：调用 vendor ``map_resolver.py``，输出 map_id。

实现参考 ``player_localization_standalone_withguide/player_localization_lab/auto_map.py``：

- 视觉线程只做 4Hz 的标题区域签名哨兵（``stable_title_signature``）：标题蓝底文字带
  发生可见变化（切图/弹窗遮挡结束）才立即触发复识别，稳定的已确认地图不反复烧 OCR；
- 只把 ``title_bounds`` 检测出的紧凑小地图标题裁剪交给 OCR（resolver 内部
  ``map_title_bounds`` 置为恒等），避免把整帧或小地图画布送进 OCR，也避免主线程
  与后台线程共享采集缓冲；
- 候选 MapID 连续命中 ``confirm_hits`` 次才提交；OCR 失败/乱码只清候选，不清已确认
  地图，避免 HUD 地图绑定闪断；
- 1x 原图未命中时按需调用 vendor 的高精度兜底（3x 放大 + 白字提纯）：源码默认优先
  OneOCR（二进制资源不随源码分发，缺失时回退 RapidOCR），RapidOCR 在 12~14px
  点阵标题上容易把“蚂蚁洞Ⅰ”读成“妈蚊润I”，白字提纯可稳定救回。

线程约束：``request`` 在视觉线程 60Hz 调用，只做轻量裁剪/签名比较；阻塞 OCR 在
``map-name-ocr`` 后台线程执行；OCR 引擎本身仍由 vendor 跑在独立子进程中。
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time

from pathlib import Path

import cv2
import numpy as np

from logbus import get_bus

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 用户已解码的地图表（名称/别名 → MapID）；缺失时退回 config 下的同名表。
_DEFAULT_LOCAL_MAPS = _PROJECT_ROOT / "data" / "client" / "local_maps.json"
_FALLBACK_LOCAL_MAPS = _PROJECT_ROOT / "config" / "local_maps.json"
_DEFAULT_CUSTOM_MOBS = _PROJECT_ROOT / "config" / "custom_map_mobs.json"
_ASSET_CACHE = Path(tempfile.gettempdir()) / "maplebot-asset-cache"
_TITLE_CHECK_SEC = 0.25
_TITLE_CHANGE_THRESHOLD = 4.0


def _is_banner_noise(text: str | None) -> bool:
    """是否包含地图标题外的英文横幅噪声（WelcometoScania / EweleometoScania 等）。"""
    if not text:
        return False
    ascii_text = re.sub(r"[^a-z]", "", str(text).lower())
    return "welcome" in ascii_text or "scania" in ascii_text


# 点阵标题末尾的罗马数字 Ⅳ 常被 OCR 读成 IF/1F/LF 或 1V/LV（第二笔 V 少了左边）。
# 这些噪声串交给 vendor normalize_name 时，单独的 I 会被当成罗马数字 1，导致
# “死亡之林IF”被模糊匹配成“死亡之林Ⅰ”；这里在进入 resolver 前先纠正尾部数字。
_ROMAN_OCR_SUFFIX_FIXES = {
    "IF": "Ⅳ",
    "1F": "Ⅳ",
    "LF": "Ⅳ",
    "|F": "Ⅳ",
    "丨F": "Ⅳ",
    "IV": "Ⅳ",
    "1V": "Ⅳ",
    "LV": "Ⅳ",
    "|V": "Ⅳ",
    "丨V": "Ⅳ",
}


def _fix_roman_suffix_ocr(text: str) -> str:
    """纠正地图标题末尾被 OCR 误读的罗马数字（如 Ⅳ 被读成 IF/1F）。"""
    stripped = str(text or "").strip()
    if not stripped:
        return stripped
    match = re.search(r"(?<=[\u4e00-\u9fff])\s*([A-Za-z0-9|丨]{1,3})\s*$", stripped)
    if not match:
        return stripped
    mapped = _ROMAN_OCR_SUFFIX_FIXES.get(match.group(1).upper())
    if not mapped:
        return stripped
    return stripped[: match.start()] + mapped


def title_bounds(frame: np.ndarray) -> tuple[int, int, int, int]:
    """参考源码 ``auto_map.title_bounds``：只框小地图标题蓝条，不含滚动地图画布。"""
    h, w = frame.shape[:2]
    sample = frame[: min(h, 180), : min(w, 600)]
    if sample.size == 0:
        return 0, 0, min(w, 520), min(h, 140)
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(
        hsv, np.array([85, 20, 85], np.uint8), np.array([115, 155, 245], np.uint8)
    )
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(blue, 8)
    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        # 与源码一致：紧凑蓝底标题条（两行标题约 2.08:1）才作为标题区域。
        if (
            x <= 30 and y <= 45 and 120 <= bw <= 550 and 30 <= bh <= 140
            and 2.3 <= bw / bh <= 10 and area >= bw * bh * 0.45
            and x + bw < sample.shape[1] and y + bh < sample.shape[0]
        ):
            candidates.append((int(area), int(x), int(y), int(bw), int(bh)))
    if candidates:
        _, x, y, bw, bh = max(candidates)
        return max(0, x - 2), max(0, y - 2), min(w, x + bw + 2), min(h, y + bh + 2)
    return 0, 0, min(w, 520), min(h, 140)


class MapNameAdapter:
    """小地图标题 OCR → 地图名 → map_id（后台线程）。"""

    def __init__(
        self,
        local_maps_file: str | None = None,
        ocr_roi: dict | None = None,
        interval: float = 1.0,
        confirmed_interval: float = 10.0,
        confirm_hits: int = 2,
        precision_cooldown: float = 30.0,
    ) -> None:
        from vendor import ensure_paths

        ensure_paths()
        from src.vision.asset_downloader import AssetDownloader
        from src.vision.map_resolver import MapResolver
        from src.vision.map_title_review import stable_title_signature

        self._title_bounds = title_bounds
        self._stable_title_signature = stable_title_signature
        self._resolver = MapResolver(
            # 只用本地 WZ/本地地图表；输出目录放系统临时目录，避免写入 vendor 源码树。
            downloader=AssetDownloader(output_dir=str(_ASSET_CACHE), allow_online=False),
            ocr_roi=ocr_roi,
            local_maps_file=str(
                local_maps_file
                or (_DEFAULT_LOCAL_MAPS if _DEFAULT_LOCAL_MAPS.is_file() else _FALLBACK_LOCAL_MAPS)
            ),
            custom_mobs_file=str(_DEFAULT_CUSTOM_MOBS),
        )
        # 与参考源码一致：后续 OCR 只接收标题栏裁剪，resolver 内不再二次找框。
        self._resolver.map_title_bounds = (
            lambda image: (0, 0, int(image.shape[1]), int(image.shape[0]))
        )
        # vendor 按「(选用名, tag)」去重打印 OCR 原文：本例 1x 固定漏字（<第地区>）而 3x
        # 救回（<第4地区>），tag/选用名每趟都在 1x 与 切图3x 之间交替，绕过去重导致
        # 每次复识别都打印 4 行原文/选用。这里接管逐趟日志：默认不逐趟打印，只在
        # 确认/切换地图时统一写一条日志（MAPLEBOT_OCR_DEBUG=1 可恢复逐趟原文输出）。
        self._resolver._log_ocr_result_if_changed = self._on_ocr_pass_log
        self._ocr_debug = os.environ.get("MAPLEBOT_OCR_DEBUG", "").strip().lower() in (
            "1", "true", "yes",
        )
        self._last_ocr_pass: tuple[list[str], str, str] | None = None
        self._last_debug_pass_key: tuple[str, str] | None = None
        self._last_map_log_key: tuple[int, str] | None = None
        self._last_unmatched_log_at = 0.0
        self._interval = float(interval)
        self._confirmed_interval = float(confirmed_interval)
        if self._interval <= 0.0 or self._confirmed_interval <= 0.0:
            raise ValueError("map_name interval / confirmed_interval 必须为正")
        self._confirm_hits = max(1, int(confirm_hits))
        self._precision_cooldown = float(precision_cooldown)

        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[np.ndarray, int] | None = None
        self._latest_crop: np.ndarray | None = None
        self._title_epoch = 0
        self._check_at = 0.0
        self._next_at = 0.0
        self._last_signature: np.ndarray | None = None
        self._last_bounds = (0, 0, 0, 0)
        self._inflight = False
        self._thread: threading.Thread | None = None

        self._map_id: int | None = None
        self._map_name = ""
        self._candidate_id: int | None = None
        self._candidate_hits = 0
        self._precision_at = 0.0
        self._failures = 0
        self.unmatched_name = ""
        self.last_ocr_ms = 0.0
        self.last_error = ""

    # ---- 对外状态 -------------------------------------------------------

    @property
    def map_id(self) -> int | None:
        with self._lock:
            return self._map_id

    @property
    def map_name(self) -> str:
        with self._lock:
            return self._map_name

    @property
    def ocr_backend(self) -> str:
        engine = getattr(self._resolver, "ocr", None)
        return str(getattr(engine, "backend_name", "pending"))

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="map-name-ocr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        self.stop()
        self._resolver.close_ocr()

    def request(self, frame: np.ndarray) -> None:
        """视觉线程入口：4Hz 标题签名哨兵 + 到点提交最新标题裁剪（latest-wins）。"""
        if frame is None or frame.size == 0:
            return
        now = time.perf_counter()
        if now - self._check_at >= _TITLE_CHECK_SEC or self._last_signature is None:
            self._check_at = now
            bounds = self._title_bounds(frame)
            h, w = frame.shape[:2]
            x1 = max(0, min(int(bounds[0]), w - 1))
            y1 = max(0, min(int(bounds[1]), h - 1))
            x2 = max(x1 + 1, min(int(bounds[2]), w))
            y2 = max(y1 + 1, min(int(bounds[3]), h))
            # 裁剪成独立小块：视觉线程与后台 OCR 线程不再共享采集帧缓冲。
            crop = np.array(frame[y1:y2, x1:x2], copy=True)
            try:
                signature = self._stable_title_signature(crop)
            except Exception:
                signature = None
            changed = self._last_signature is None
            if not changed and signature is not None and self._last_signature is not None:
                if signature.shape != self._last_signature.shape:
                    changed = True
                else:
                    diff = np.abs(
                        signature.astype(np.float32) - self._last_signature.astype(np.float32)
                    )
                    changed = float(np.mean(diff)) > _TITLE_CHANGE_THRESHOLD
            if changed:
                if self._last_signature is not None:
                    # 标题区域可见变化（切图/弹窗遮挡结束）：作废旧候选并尽快复识别。
                    with self._lock:
                        self._candidate_id = None
                        self._candidate_hits = 0
                    self._title_epoch += 1
                    self._failures = 0
                    self._precision_at = 0.0
                    self._next_at = (
                        min(self._next_at, now + 0.35)
                        if self._next_at > 0.0
                        else now + 0.35
                    )
                if signature is not None:
                    self._last_signature = signature.copy()
            self._last_bounds = (x1, y1, x2, y2)
            self._latest_crop = crop
        if self._latest_crop is None or self._inflight or now < self._next_at:
            return
        with self._lock:
            if self._pending is not None:
                return
            self._pending = (self._latest_crop, self._title_epoch)
            self._latest_crop = None
        self._inflight = True
        self._next_at = now + max(0.2, self._interval)
        self._wake.set()

    # ---- 后台线程 -------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            item = self._take()
            if item is None:
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            crop, epoch = item
            try:
                self._recognize(crop, epoch)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                self._inflight = False

    def _take(self) -> tuple[np.ndarray, int] | None:
        with self._lock:
            item = self._pending
            self._pending = None
        return item

    def _find_local_name_in_text(self, text: str) -> str | None:
        """从带噪声的 OCR 文本中提取最长本地地图正式名称（最长唯一命中优先）。"""
        try:
            norm_text = self._resolver.normalize_name(text)
        except Exception:
            return None
        if not norm_text:
            return None
        matches: list[tuple[int, str, int]] = []
        try:
            entries = self._resolver.load_local_maps()
        except Exception:
            return None
        for entry in entries or []:
            map_id = entry.get("map_id")
            if map_id is None:
                continue
            for field in ("name_cn", "map_name", "name_en"):
                canonical = str(entry.get(field) or "").strip()
                if not canonical:
                    continue
                try:
                    norm_name = self._resolver.normalize_name(canonical)
                except Exception:
                    continue
                if len(norm_name) >= 2 and norm_name in norm_text:
                    matches.append((len(norm_name), canonical, int(map_id)))
        if not matches:
            return None
        longest = max(item[0] for item in matches)
        top = [item for item in matches if item[0] == longest]
        ids = {item[2] for item in top}
        if len(ids) != 1:
            return None
        # 本地表正式名称优先，返回正式中文名（若只命中英文名则返回原文）。
        top.sort(key=lambda item: (item[1] == "", item[1]))
        return top[0][1]

    def _resolve_ocr_name(self, raw: str | None) -> tuple[str | None, dict | None]:
        """清洗 OCR 文本并解析 map_id：过滤 Welcome/Scania 横幅噪声，保留本地正式名称优先。"""
        if not raw:
            return None, None
        text = str(raw).strip()
        if not text:
            return None, None
        text = _fix_roman_suffix_ocr(text)
        if not _is_banner_noise(text):
            return text, self._resolver.resolve_map_id_by_name(text)
        canonical = self._find_local_name_in_text(text)
        if canonical:
            info = self._resolver.resolve_map_id_by_name(canonical)
            if info is not None:
                return canonical, info
        # 去掉英文横幅噪声后若仍残留中文，仅当本地地图表能命中时才保留；
        # 纯英文噪声（WelcometoScania / EweleometoScania）直接过滤为 None。
        cleaned = re.sub(r"[A-Za-z]+", "", text).strip()
        if cleaned and re.search(r"[\u4e00-\u9fa5]", cleaned):
            info = self._resolver.resolve_map_id_by_name(cleaned)
            if info is not None:
                return cleaned, info
        return None, None

    def _is_exact_local_name(self, name: str | None, map_id: int) -> bool:
        """name 是否精确等于该 map_id 在本地表中的正式名称（用于首帧直接切图）。"""
        if not name:
            return False
        try:
            target = self._resolver.normalize_name(name)
            entries = self._resolver.load_local_maps()
        except Exception:
            return False
        if not target:
            return False
        for entry in entries or []:
            if entry.get("map_id") is None or int(entry["map_id"]) != int(map_id):
                continue
            for field in ("name_cn", "map_name", "name_en"):
                canonical = str(entry.get(field) or "").strip()
                if not canonical:
                    continue
                try:
                    if self._resolver.normalize_name(canonical) == target:
                        return True
                except Exception:
                    continue
        return False

    def _recognize(self, frame: np.ndarray, epoch: int | None = None) -> None:
        started = time.perf_counter()

        def _stale() -> bool:
            if epoch is not None and epoch != self._title_epoch:
                now = time.perf_counter()
                self._next_at = min(self._next_at, now + 0.2) if self._next_at > 0.0 else now + 0.2
                return True
            return False

        if _stale():
            return
        raw_name = self._resolver.extract_map_name_from_frame(frame)
        name, info = self._resolve_ocr_name(raw_name)
        if _stale():
            return
        if info is None and self._allow_precision():
            refined_raw = self._resolver._extract_map_name_timed(
                frame, high_precision=True, pass_name="fallback3x"
            )
            if refined_raw:
                refined_name, refined_info = self._resolve_ocr_name(refined_raw)
                if refined_info is not None:
                    name, info = refined_name, refined_info
                    # 1x 标题 OCR 可能持续漏字导致主识别失败；精确兜底已给出有效候选时，
                    # 在候选尚未确认前解除 30s 精度冷却，让后续帧继续用 3x 确认，避免
                    # “命中 1 次 → 1x 失败清候选 → 等 30s”永远无法达到 confirm_hits。
                    if int(refined_info["map_id"]) != self._map_id:
                        self._precision_at = 0.0
        self.last_ocr_ms = (time.perf_counter() - started) * 1000.0
        if _stale():
            return
        self._commit(name if name is not None else raw_name, info)

    def _allow_precision(self) -> bool:
        now = time.perf_counter()
        if now < self._precision_at:
            return False
        self._precision_at = now + self._precision_cooldown
        return True

    def _on_ocr_pass_log(
        self, raw_lines: list[str], selected: str, tag: str = ""
    ) -> None:
        """接管 vendor 的逐趟 OCR 原文日志：记录最近一次供汇总，默认不打印。"""
        lines = list(raw_lines or [])
        self._last_ocr_pass = (lines, str(selected or ""), str(tag or ""))
        if not self._ocr_debug:
            return
        # 调试模式同样走统一日志总线并按「选用名+tag」去重，避免 1x/3x 交替刷屏。
        key = (str(selected or ""), str(tag or ""))
        if key == self._last_debug_pass_key:
            return
        self._last_debug_pass_key = key
        get_bus().info("map_ocr_debug", f"OCR原文[{tag}]: {lines} -> {selected!r}")

    def _commit(self, name: str | None, info: dict | None) -> None:
        now = time.perf_counter()
        if not info:
            noise = _is_banner_noise(name)
            with self._lock:
                # 纯英文横幅噪声不破坏已累积的新地图候选，避免噪声帧把确认计数反复清零；
                # 真实乱码/未命中仍按原逻辑清候选。
                if not noise:
                    self._candidate_id = None
                    self._candidate_hits = 0
            self.unmatched_name = name or ""
            self._failures += 1
            # 未命中日志限频：最多每 60 秒一条，避免周期性复识别的漏字反复刷屏。
            if now - self._last_unmatched_log_at >= 60.0:
                self._last_unmatched_log_at = now
                if not noise:
                    get_bus().info(
                        "map_ocr",
                        f"本次 OCR 未命中本地地图表: {self.unmatched_name!r}"
                        "（已确认地图保持不变，继续按周期复核）",
                    )
            if noise:
                self._next_at = now + min(self._interval, 0.75)
            elif self._map_id is not None:
                # 已确认地图时，漏字导致的 1x 偶发未命中按复核周期再查即可（切图有标题
                # 签名哨兵 4Hz 兜底），不再进入 3s 短退避反复烧 OCR。
                self._next_at = now + self._confirmed_interval
            else:
                # 尚未识别到地图：失败退避，避免弹窗遮挡/非地图画面时持续烧 OCR。
                backoff = self._interval * (2 ** min(max(self._failures - 1, 0), 3))
                self._next_at = now + min(3.0, backoff)
            return
        self.unmatched_name = ""
        self._failures = 0
        candidate = int(info["map_id"])
        with self._lock:
            current = self._map_id
        if candidate == current:
            with self._lock:
                self._candidate_id = None
                self._candidate_hits = 0
                if not self._map_name and info.get("chinese_name"):
                    self._map_name = str(info.get("chinese_name"))
            self._next_at = now + self._confirmed_interval
            return
        with self._lock:
            if candidate == self._candidate_id:
                self._candidate_hits += 1
            else:
                self._candidate_id = candidate
                self._candidate_hits = 1
            hits = self._candidate_hits
        exact_hit = self._is_exact_local_name(name, candidate)
        if hits < self._confirm_hits and not exact_hit:
            # 候选 MapID 需要隔一帧再确认一次，避免单帧误识别导致切图；
            # 本地地图表正式名称精确命中时直接切图，避免新地图首帧命中后
            # 被后续噪声明细/漏检拖到旧地图继续执行航点。
            self._next_at = now + min(self._interval, 0.75)
            return
        with self._lock:
            self._map_id = candidate
            self._map_name = str(info.get("chinese_name") or name or "")
            self._candidate_id = None
            self._candidate_hits = 0
        log_key = (candidate, self._map_name)
        if log_key != self._last_map_log_key:
            self._last_map_log_key = log_key
            via_3x = bool(self._last_ocr_pass and self._last_ocr_pass[2] == "切图3x")
            extra = ""
            if self._ocr_debug and self._last_ocr_pass is not None:
                extra = f"，原文={self._last_ocr_pass[0]}"
            get_bus().info(
                "map_ocr",
                f"地图识别: {self._map_name} -> {candidate}"
                f"（{'3x精识别兜底' if via_3x else '常规识别'}）{extra}",
            )
        self._next_at = now + self._confirmed_interval
