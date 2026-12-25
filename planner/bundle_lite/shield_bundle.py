"""只读解密 Addressable Shield 前缀。"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import struct

SHIELD_MAGIC = bytes.fromhex("a4acef29")
MAX_PREFIX = 16 * 1024 * 1024


class ShieldBundleStream(io.RawIOBase):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.position = 0
        try:
            source.seek(0)
            header = source.read(12)
            if len(header) != 12 or header[:4] != SHIELD_MAGIC:
                raise ValueError("Addressable Shield 文件头不完整")
            plain_size, cipher_size = struct.unpack_from("<II", header, 4)
            if not 0 < plain_size <= MAX_PREFIX or cipher_size != (plain_size // 16 + 1) * 16:
                raise ValueError("Addressable Shield 前缀长度无效或超过读取上限")
            self.tail_offset = 12 + cipher_size + 80
            physical_size = source.seek(0, os.SEEK_END)
            if self.tail_offset > physical_size:
                raise ValueError("Addressable Shield 文件被截断")
            source.seek(12)
            ciphertext = source.read(cipher_size)
            material = source.read(48)
            expected = source.read(32)
            digest = hashlib.sha256(header)
            digest.update(ciphertext)
            digest.update(material)
            if not hmac.compare_digest(digest.digest(), expected):
                raise ValueError("Addressable Shield 校验失败，资源文件可能损坏")
            try:
                from Crypto.Cipher import AES
                from Crypto.Util.Padding import unpad
            except ImportError as exc:
                raise RuntimeError(
                    "缺少新版 Bundle 解码依赖，请安装 pycryptodome 或重新安装 requirements.txt"
                ) from exc
            try:
                self.prefix = unpad(
                    AES.new(material[:32], AES.MODE_CBC, material[32:]).decrypt(ciphertext), 16
                )
            except ValueError as exc:
                raise ValueError("Addressable Shield 解码失败：无效的 AES 填充") from exc
            if len(self.prefix) != plain_size or not self.prefix.startswith(b"UnityFS\0"):
                raise ValueError("Addressable Shield 解码结果不是有效的 UnityFS 前缀")
            self.size = plain_size + physical_size - self.tail_offset
        except BaseException:
            self.close()
            raise

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        self._checkClosed()
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END):
            raise ValueError("Invalid seek mode")
        position = offset + (
            self.position if whence == os.SEEK_CUR else self.size if whence == os.SEEK_END else 0
        )
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        available = max(0, self.size - self.position)
        size = available if size is None or size < 0 else min(size, available)
        if not size:
            return b""
        head = self.prefix[self.position:self.position + size]
        tail_size = size - len(head)
        if tail_size:
            self.source.seek(
                self.tail_offset + self.position + len(head) - len(self.prefix)
            )
            tail = self.source.read(tail_size)
            if len(tail) != tail_size:
                raise ValueError("Addressable Shield 源文件在读取期间被截断")
            head += tail
        self.position += len(head)
        return head

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.source.close()
        super().close()


def open_bundle_stream(path):
    source = open(path, "rb")
    try:
        magic = source.read(4)
        source.seek(0)
        return ShieldBundleStream(source) if magic == SHIELD_MAGIC else source
    except BaseException:
        source.close()
        raise
