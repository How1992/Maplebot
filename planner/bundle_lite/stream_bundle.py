"""按需读取 UnityFS Bundle（仅离线提取使用）。"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
import hashlib
import io
from pathlib import Path
import time

import UnityPy
from UnityPy.helpers.CompressionHelper import decompress_lz4
from UnityPy.streams import EndianBinaryReader

from .shield_bundle import open_bundle_stream

MAX_BLOCK = 16 * 1024 * 1024
MAX_READ = 64 * 1024 * 1024
CACHE_BYTES = 8 * 1024 * 1024
IO_BYTES_PER_SECOND = 32 * 1024 * 1024


def source_digest(path):
    """Hash original bytes for provenance without saturating the source disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            started = time.monotonic()
            data = stream.read(1024 * 1024)
            if not data:
                break
            digest.update(data)
            time.sleep(max(0, len(data) / IO_BYTES_PER_SECOND - (time.monotonic() - started)))
    return digest.hexdigest()


def decompress(data, size, flags):
    if not 0 <= size <= MAX_BLOCK:
        raise ValueError("Bundle block exceeds the low-memory reader limit")
    mode = flags & 63
    if mode == 0:
        result = data
    elif mode in (2, 3):
        result = decompress_lz4(data, size)
    else:
        raise ValueError(f"Unsupported UnityFS compression {mode}; refusing whole-bundle fallback")
    if len(result) != size:
        raise ValueError("Invalid UnityFS block size")
    return result


class BundleStream:
    def __init__(self, path):
        self.file = open_bundle_stream(path)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.bytes_read = 0
        self.blocks_decoded = 0
        try:
            r = EndianBinaryReader(self.file)
            if r.read_string_to_null() != "UnityFS":
                raise ValueError("Low-memory loader requires UnityFS")
            version = r.read_u_int()
            r.read_string_to_null()
            engine = r.read_string_to_null()
            size, packed, unpacked, flags = (
                r.read_long(),
                r.read_u_int(),
                r.read_u_int(),
                r.read_u_int(),
            )
            if size != r.Length or flags & ~0x2FF:
                raise ValueError("Unsupported UnityFS size/flags")
            if version < 7 or not engine.startswith(("2021.", "2022.", "2023.", "6000.")):
                raise ValueError(f"Unsupported UnityFS version {version}/{engine}")
            if packed > MAX_BLOCK or unpacked > MAX_BLOCK:
                raise ValueError("Bundle metadata exceeds reader limit")
            r.align_stream(16)
            start = r.Position
            if flags & 0x80:
                r.Position = size - packed
            info = EndianBinaryReader(decompress(r.read_bytes(packed), unpacked, flags))
            data_start = start if flags & 0x80 else r.Position
            if flags & 0x200:
                data_start = (data_start + 15) & ~15
            info.read_bytes(16)
            count = info.read_int()
            if not 0 <= count <= info.Length // 10:
                raise ValueError("Invalid UnityFS block count")
            self.blocks, self.starts = [], []
            offset, logical = data_start, 0
            for _ in range(count):
                raw_size, compressed, block_flags = (
                    info.read_u_int(),
                    info.read_u_int(),
                    info.read_u_short(),
                )
                if not 0 < raw_size <= MAX_BLOCK or not 0 < compressed <= MAX_BLOCK:
                    raise ValueError("Bundle block exceeds reader limit")
                if offset + compressed > (size - packed if flags & 0x80 else size):
                    raise ValueError("Bundle block outside source file")
                self.starts.append(logical)
                self.blocks.append((offset, compressed, raw_size, block_flags))
                offset += compressed
                logical += raw_size
            self.length = logical
            count = info.read_int()
            if not 0 <= count <= info.Length // 21:
                raise ValueError("Invalid UnityFS directory count")
            self.nodes = []
            for _ in range(count):
                at, length, node_flags = info.read_long(), info.read_long(), info.read_u_int()
                name = info.read_string_to_null()
                if at < 0 or length < 0 or at + length > logical:
                    raise ValueError("Bundle member outside block stream")
                self.nodes.append((name, at, length, node_flags))
        except BaseException:
            self.close()
            raise

    def block(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        offset, packed, size, flags = self.blocks[index]
        self.file.seek(offset)
        data = decompress(self.file.read(packed), size, flags)
        self.bytes_read += packed
        self.blocks_decoded += 1
        time.sleep(packed / IO_BYTES_PER_SECOND)
        while self.cache and self.cache_bytes + len(data) > CACHE_BYTES:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= len(old)
        if len(data) <= CACHE_BYTES:
            self.cache[index] = data
            self.cache_bytes += len(data)
        return data

    def read_at(self, at, size):
        if size < 0 or size > MAX_READ or at < 0 or at + size > self.length:
            raise ValueError("Bundle read outside bounds or over 64 MiB")
        result = bytearray()
        while size:
            index = bisect_right(self.starts, at) - 1
            data = self.block(index)
            local = at - self.starts[index]
            take = min(size, len(data) - local)
            result.extend(data[local:local + take])
            at, size = at + take, size - take
        return bytes(result)

    def close(self):
        self.cache.clear()
        self.cache_bytes = 0
        self.file.close()


class MemberStream(io.RawIOBase):
    def __init__(self, owner, start, size):
        self.owner, self.start, self.size, self.position = owner, start, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        position = offset + (
            self.position if whence == 1 else self.size if whence == 2 else 0
        )
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        size = (
            max(0, self.size - self.position)
            if size < 0
            else min(size, max(0, self.size - self.position))
        )
        result = self.owner.read_at(self.start + self.position, size)
        self.position += len(result)
        return result


def load_bundle(path):
    owner = BundleStream(path)
    try:
        env = UnityPy.Environment(path=str(Path(path).parent))
        for name, at, size, flags in owner.nodes:
            env.load_file(MemberStream(owner, at, size), name=name)
        env.stream_owner = owner
        return env
    except BaseException:
        owner.close()
        raise
