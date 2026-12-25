"""解析 Unity TextAsset JSON / JSONC。"""

from __future__ import annotations

import codecs
import json
from typing import Any


def _decode(raw: bytes) -> tuple[str, list[str]]:
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig"), ["Decoded UTF-8 BOM"]
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        raise ValueError("UTF-32 TextAsset is not supported")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16"), ["Decoded UTF-16 BOM"]
    return raw.decode("utf-8"), []


def _reject_constant(value: str) -> Any:
    raise ValueError(f"Non-JSON numeric constant: {value}")


def _without_comments(text: str) -> tuple[str, int, int]:
    chars = list(text)
    i = 0
    in_string = False
    line_comments = block_comments = 0
    while i < len(text):
        char = text[i]
        if in_string:
            if char == "\\":
                i += 2
                continue
            if char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif text.startswith("//", i):
            line_comments += 1
            while i < len(text) and text[i] not in "\r\n":
                chars[i] = " "
                i += 1
            continue
        elif text.startswith("/*", i):
            block_comments += 1
            start = i
            end = text.find("*/", i + 2)
            if end == -1:
                raise json.JSONDecodeError("Unterminated block comment", text, start)
            end += 2
            while i < end:
                if text[i] not in "\r\n":
                    chars[i] = " "
                i += 1
            continue
        i += 1
    return "".join(chars), line_comments, block_comments


def _without_trailing_commas(text: str) -> tuple[str, int]:
    chars = list(text)
    i = 0
    in_string = False
    previous = ""
    count = 0
    while i < len(text):
        char = text[i]
        if in_string:
            if char == "\\":
                i += 2
                continue
            if char == '"':
                in_string = False
                previous = char
        elif char == '"':
            in_string = True
        elif char == ",":
            following = i + 1
            while following < len(text) and text[following] in " \t\r\n":
                following += 1
            if (
                previous
                and previous not in "[{,:"
                and following < len(text)
                and text[following] in "]}"
            ):
                chars[i] = " "
                count += 1
            previous = char
        elif char not in " \t\r\n":
            previous = char
        i += 1
    return "".join(chars), count


def parse_text_json(raw: bytes) -> tuple[Any, list[str]]:
    """Return (decoded JSON value, normalization notes)."""
    text, notes = _decode(raw)
    try:
        return json.loads(text, parse_constant=_reject_constant), notes
    except json.JSONDecodeError:
        normalized, line_comments, block_comments = _without_comments(text)
        normalized, trailing_commas = _without_trailing_commas(normalized)
        if not (line_comments or block_comments or trailing_commas):
            raise
    if line_comments:
        notes.append(f"Removed {line_comments} line comment(s)")
    if block_comments:
        notes.append(f"Removed {block_comments} block comment(s)")
    if trailing_commas:
        notes.append(f"Removed {trailing_commas} trailing comma(s)")
    return json.loads(normalized, parse_constant=_reject_constant), notes
