"""解码客户端 WZJS v5/v6 数据。"""

from __future__ import annotations

import math
import struct
from typing import Any


class WzjsError(ValueError):
    """Invalid, truncated or unsupported WZJS data; nothing is silently skipped."""


class _Reader:
    def __init__(self, raw: bytes):
        self.raw = raw
        self.base = raw.find(b"WZJS", 144, min(len(raw), 4096))
        if self.base < 144:
            raise WzjsError("WZJS signature / 144-byte index header not found")
        self.header = struct.unpack_from("<36i", raw, self.base - 144)
        self.size = self.header[35]
        if self.size < 8 or self.base + self.size > len(raw):
            raise WzjsError("WZJS declared size is outside the supplied payload")
        version = self.unpack("i", 4)[0]
        if version not in (5, 6):
            raise WzjsError(f"Unsupported WZJS version {version}; expected 5 or 6")
        if any(n < 0 for n in self.header):
            raise WzjsError("Negative WZJS pool offset or count")
        if self.header[1] != 8:
            raise WzjsError(f"Unexpected node-table offset {self.header[1]}")

    def span(self, offset: int, size: int) -> memoryview:
        if offset < 0 or size < 0 or offset + size > self.size:
            raise WzjsError(f"WZJS range {offset}+{size} exceeds payload {self.size}")
        return memoryview(self.raw)[self.base + offset:self.base + offset + size]

    def unpack(self, fmt: str, offset: int) -> tuple:
        layout = struct.Struct("<" + fmt)
        return layout.unpack(self.span(offset, layout.size))

    def strings(self, at: int) -> list[str]:
        count, data_at, indexes_at = self.header[at:at + 3]
        offsets = self.unpack(f"{count + 1}i", indexes_at)
        if offsets[0] != 0 or any(a > b for a, b in zip(offsets, offsets[1:])):
            raise WzjsError(f"Invalid string offsets in pool {at}")
        if offsets[-1] < 0 or data_at + offsets[-1] > indexes_at:
            raise WzjsError(f"String data overlaps its indexes in pool {at}")
        data = self.span(data_at, offsets[-1])
        try:
            return [bytes(data[a:b]).decode("utf-8") for a, b in zip(offsets, offsets[1:])]
        except UnicodeDecodeError as exc:
            raise WzjsError(f"Invalid UTF-8 in string pool {at}") from exc

    def values(self, at: int, fmt: str) -> list[Any]:
        count, offset = self.header[at:at + 2]
        layout = struct.Struct("<" + fmt)
        rows = layout.iter_unpack(self.span(offset, count * layout.size))
        if len(fmt) == 1:
            return [row[0] for row in rows]
        return list(rows)


def _json_float(value: float) -> float | dict:
    if math.isfinite(value):
        return value
    return {"$type": "nonfinite_float", "value": str(value)}


def decode_wzjs(raw: bytes) -> dict:
    """Return the root's children as JSON-compatible dictionaries."""
    r = _Reader(raw)
    h = r.header
    count = h[0]
    if not count:
        raise WzjsError("WZJS node table is empty")
    names, paths, strings = r.strings(26), r.strings(29), r.strings(32)
    for at in (6, 20, 22, 24):
        if h[at]:
            raise WzjsError(f"Unsupported nonempty value pool at header word {at}")
    values = {
        3: r.values(4, "B"),
        5: r.values(8, "h"),
        6: r.values(10, "i"),
        7: r.values(12, "q"),
        8: r.values(14, "f"),
        9: r.values(18, "d"),
        14: r.values(16, "ff"),
        11: strings,
        12: strings,
    }
    nodes = list(struct.iter_unpack("<8i", r.span(h[1], count * 32)))
    child_order = r.unpack(f"{h[2]}i", h[3])
    if h[2] != count - 1 or sorted(child_order) != list(range(1, count)):
        raise WzjsError("Child index table is not a permutation of non-root nodes")
    if nodes[0][0] != 2 or nodes[0][5] != -1:
        raise WzjsError("WZJS root must be an object with parent -1")
    decoded: list[Any] = [None] * count
    for i in range(count - 1, -1, -1):
        kind, name_id, value_id, first_child, child_count, parent, path_id, sorted_at = nodes[i]
        if not 0 <= name_id < len(names) or not 0 <= path_id < len(paths):
            raise WzjsError(f"Invalid name/path reference in node {i}")
        if i and not 0 <= parent < i:
            raise WzjsError(f"Invalid parent reference in node {i}")
        if child_count < 0:
            raise WzjsError(f"Negative child count in node {i}")
        if kind in (2, 18, 19):
            if value_id != -1:
                raise WzjsError(f"Unexpected object value in node {i}")
            result: dict[str, Any] = {}
            if kind in (18, 19):
                result["$type"] = "canvas" if kind == 18 else "canvas_link"
            if child_count:
                if first_child <= i or first_child + child_count > count:
                    raise WzjsError(f"Invalid child range in node {i}")
                if sorted_at < 0 or sorted_at + child_count > len(child_order):
                    raise WzjsError(f"Invalid sorted child range in node {i}")
                ordered = child_order[sorted_at:sorted_at + child_count]
                if set(ordered) != set(range(first_child, first_child + child_count)):
                    raise WzjsError(f"Child tables disagree for node {i}")
                for child in ordered:
                    if nodes[child][5] != i:
                        raise WzjsError(f"Parent and child tables disagree for node {child}")
                    name = names[nodes[child][1]]
                    if name in result:
                        raise WzjsError(
                            f"Duplicate/reserved child name {name!r} at {paths[path_id]}"
                        )
                    result[name] = decoded[child]
            elif first_child != -1:
                raise WzjsError(f"Empty object has a child pointer in node {i}")
            decoded[i] = result
        else:
            if child_count or first_child != -1:
                raise WzjsError(f"Scalar node {i} unexpectedly has children")
            pool = values.get(kind)
            if pool is None:
                raise WzjsError(f"Unsupported WZJS node type {kind} at {paths[path_id]}")
            if not 0 <= value_id < len(pool):
                raise WzjsError(f"Invalid value reference in node {i}, type {kind}")
            value = pool[value_id]
            if kind == 3:
                if value not in (0, 1):
                    raise WzjsError(f"Invalid Boolean value {value} at {paths[path_id]}")
                value = bool(value)
            elif kind == 14:
                value = {"x": _json_float(value[0]), "y": _json_float(value[1])}
            elif kind == 12:
                value = {"$type": "uol", "value": value}
            elif kind in (8, 9):
                value = _json_float(value)
            decoded[i] = value
    return decoded[0]
