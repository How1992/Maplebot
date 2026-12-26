"""底部状态栏文字 OCR（慢通道）：读取精确 EXP 数值与 HP/MP 数字。

- 仅由 ``StatusBarReader`` 的独立 OCR 线程调用，不阻塞视觉/控制主循环；
- OCR 引擎复用 vendor 的共享独立进程（RapidOCR/OneOCR），首次调用才惰性启动；
- 文本解析（``parse_status_bar_text``）是纯函数，可脱离 OCR 引擎做单元测试。
"""

from __future__ import annotations

import re

from typing import Any

import cv2

# OCR 在点阵小字上容易把数字误认成近似字形（如 S→5、O→0、l→1），解析时纠正。
_OCR_DIGIT_TRANSLATE = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "Q": "0",
        "l": "1",
        "I": "1",
        "|": "1",
        "i": "1",
        "S": "5",
        "s": "5",
        "B": "8",
    }
)


def _to_int(token: Any) -> int | None:
    text = str(token or "").translate(_OCR_DIGIT_TRANSLATE)
    digits = re.sub(r"[^0-9]", "", text)
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _extract_texts(raw: Any) -> list[str]:
    """兼容 RapidOCR/OneOCR 的多种返回结构，提取全部识别文本。"""
    if raw is None:
        return []
    data = raw
    if isinstance(raw, tuple) and raw:
        data = raw[0]
    if data is None:
        return []
    if isinstance(data, str):
        return [data]
    if isinstance(data, dict):
        if isinstance(data.get("txts"), (list, tuple)):
            return [str(item) for item in data["txts"] if item]
        text = data.get("text") or data.get("txt")
        return [str(text)] if text else []
    texts: list[str] = []
    try:
        iterator = list(data)
    except TypeError:
        return []
    for item in iterator:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            texts.append(str(item[1]))
        elif isinstance(item, dict):
            text = item.get("text") or item.get("txt")
            if text:
                texts.append(str(text))
    return texts


def parse_status_bar_text(raw: Any) -> dict[str, int] | None:
    """从 OCR 结果解析 HP/MP 当前值/上限与 EXP 精确整数。

    返回形如 ``{"exp_int": 174555, "hp_int": 209, "hp_max": 690, ...}``；
    解析不到任何有效字段返回 None。
    """
    texts = _extract_texts(raw)
    if not texts:
        return None
    text = " ".join(texts)
    compact = re.sub(r"\s+", "", text)
    values: dict[str, int] = {}
    exp_match = re.search(r"EX[A-Z]?[.:]?\s*([0-9OoDIl|SsBg]{3,12})", text)
    if exp_match is None:
        exp_match = re.search(r"EX[A-Z]?[.:]?([0-9OoDIl|SsBg]{3,12})", compact)
    if exp_match is not None:
        exp_int = _to_int(exp_match.group(1))
        if exp_int is not None:
            values["exp_int"] = exp_int
    for label in ("HP", "MP"):
        match = re.search(
            rf"{label}[^0-9OoIl|]{0,4}([0-9OoIl|S]{{1,9}})\s*/\s*([0-9OoIl|S]{{1,9}})",
            text,
            re.IGNORECASE,
        )
        if match is None:
            match = re.search(
                rf"{label}[^0-9OoIl|]{{0,4}}([0-9OoIl|S]{{1,9}})/([0-9OoIl|S]{{1,9}})",
                compact,
                re.IGNORECASE,
            )
        if match is None:
            continue
        current = _to_int(match.group(1))
        maximum = _to_int(match.group(2))
        if current is not None and maximum is not None and maximum > 0:
            key = label.lower()
            values[f"{key}_int"] = current
            values[f"{key}_max"] = maximum
    return values or None


class StatusBarOcrReader:
    """可注入 ``StatusBarReader`` 的 OCR callable；首次调用才加载 vendor 共享 OCR。"""

    def __init__(self, *, scale: float = 3.0) -> None:
        self._scale = max(1.0, float(scale))
        self._engine = None
        self.last_text = ""
        self.last_error = ""

    def _ocr_engine(self):
        if self._engine is None:
            from vendor import ensure_paths

            ensure_paths()
            from src.vision.ocr_process import get_shared_ocr

            self._engine = get_shared_ocr()
        return self._engine

    def __call__(self, frame) -> dict[str, int] | None:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        image = frame
        if self._scale > 1.0:
            image = cv2.resize(
                frame, None, fx=self._scale, fy=self._scale, interpolation=cv2.INTER_CUBIC
            )
        try:
            raw = self._ocr_engine()(image)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        values = parse_status_bar_text(raw)
        if values is not None:
            self.last_text = " ".join(_extract_texts(raw))[:200]
        return values
