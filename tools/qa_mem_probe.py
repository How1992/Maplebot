"""单机 QA 真值探针：只读 BeiDou.exe 内存，用于校准 EXP/h、击杀、平台与定位。

仅限单机测试阶段的辅助校验工具；不 import 生产包，不参与挂机运行链路。
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import struct
import subprocess
import time
from collections import Counter, deque

BASE = 0x400000
OFF_UL = 0x7EBF98
OFF_CTX = 0x7E7918
OFF_POOL = 0x7EBFA4
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
_k32.OpenProcess.restype = wt.HANDLE
_k32.ReadProcessMemory.argtypes = [
    wt.HANDLE,
    wt.LPCVOID,
    wt.LPVOID,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
_k32.ReadProcessMemory.restype = wt.BOOL
_k32.CloseHandle.argtypes = [wt.HANDLE]


def _find_pid() -> int:
    out = subprocess.check_output(
        ["tasklist", "/FI", "IMAGENAME eq BeiDou.exe", "/FO", "CSV", "/NH"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).decode("gbk", "ignore")
    for row in out.splitlines():
        parts = [p.strip('"') for p in row.split('","')]
        if len(parts) >= 2 and parts[0].lower() == "beidou.exe":
            return int(parts[1])
    raise RuntimeError("未找到 BeiDou.exe 进程")


def _rotr32(v: int, n: int) -> int:
    v &= 0xFFFFFFFF
    n &= 31
    return ((v >> n) | (v << (32 - n))) & 0xFFFFFFFF if n else v


def _rotl32(v: int, n: int) -> int:
    v &= 0xFFFFFFFF
    n &= 31
    return ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF if n else v


def _dec_i32(raw: bytes):
    key, enc, csum = struct.unpack_from("<III", raw, 0)
    if ((_rotr32(key ^ 0xBAADF00D, 5) + enc) & 0xFFFFFFFF) != csum:
        return None
    val = (_rotl32(enc, 5) ^ key) & 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def _dec_i16(raw: bytes):
    b0, b1, c0, c1 = raw[0], raw[1], raw[2], raw[3]
    csum = struct.unpack_from("<I", raw, 4)[0]
    cs = (_rotr32(b0 ^ 0xBAADF00D, 5) + c0) & 0xFFFFFFFF
    cs = (_rotr32(b1 ^ cs, 5) + c1) & 0xFFFFFFFF
    if cs != csum:
        return None
    val = (b0 ^ c0) | ((b1 ^ c1) << 8)
    return val - 0x10000 if val >= 0x8000 else val


def _dec_u8(raw: bytes):
    b0, c0 = raw[0], raw[1]
    csum = struct.unpack_from("<I", raw, 2)[0]
    if ((_rotr32(b0 ^ 0xBAADF00D, 5) + c0) & 0xFFFFFFFF) != csum:
        return None
    return (b0 ^ c0) & 0xFF


class MemReader:
    def __init__(self, pid: int):
        self.pid = int(pid)
        self.h = _k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, self.pid)
        if not self.h:
            raise OSError(f"OpenProcess failed: {ctypes.get_last_error()}")

    def close(self) -> None:
        if self.h:
            _k32.CloseHandle(self.h)
            self.h = None

    def read(self, addr: int, size: int) -> bytes:
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t(0)
        if not _k32.ReadProcessMemory(
            self.h, ctypes.c_void_p(addr), buf, size, ctypes.byref(got)
        ):
            raise OSError(f"ReadProcessMemory 0x{addr:08X} failed: {ctypes.get_last_error()}")
        return buf.raw

    def u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read(addr, 4))[0]

    def i32(self, addr: int) -> int:
        return struct.unpack("<i", self.read(addr, 4))[0]

    def snapshot(self) -> dict:
        ul = self.u32(BASE + OFF_UL)
        ctx = self.u32(BASE + OFF_CTX)
        pool = self.u32(BASE + OFF_POOL)
        cd = self.u32(ctx + 0x20B8)
        wx = self.i32(ul + 0x116C)
        wy = self.i32(ul + 0x1170)
        action = self.i32(ul + 0x570)
        name = self.read(cd + 4, 13).split(b"\0")[0].decode("gbk", "ignore")
        state = {
            "t": time.time(),
            "name": name,
            "level": _dec_u8(self.read(cd + 0x33, 6)),
            "job": _dec_i16(self.read(cd + 0x39, 8)),
            "hp": _dec_i16(self.read(cd + 0x61, 8)),
            "mp": _dec_i16(self.read(cd + 0x71, 8)),
            "max_hp": _dec_i32(self.read(ctx + 0x211C, 12)),
            "max_mp": _dec_i32(self.read(ctx + 0x2128, 12)),
            "exp": _dec_i32(self.read(cd + 0x91, 12)),
            "map_id": _dec_i32(self.read(cd + 0xD1, 12)),
            "x": wx,
            "y": wy,
            "action": action,
            "facing": "left" if (action & 1) else "right",
            "mobs": [],
        }
        cnt = self.i32(pool + 0x24)
        head = self.u32(pool + 0x28)
        hdr = (head - 0x10) & 0xFFFFFFFF
        seen = set()
        for _ in range(min(512, max(0, cnt)) + 5):
            if hdr == 0 or hdr in seen:
                break
            seen.add(hdr)
            try:
                mob = self.u32(hdr + 0x14)
                nxt = self.u32(hdr + 0x04)
                uid = _dec_i32(self.read(mob + 0x17C, 12))
                tptr = self.u32(mob + 0x188)
                mx = self.i32(mob + 0x510)
                my = self.i32(mob + 0x514)
                hp_pct = self.i32(mob + 0x520)
                tid = _dec_i32(self.read(tptr + 0x0C, 12)) if tptr else None
                max_hp = _dec_i32(self.read(tptr + 0x7C, 12)) if tptr else None
                state["mobs"].append(
                    {
                        "uid": uid,
                        "tid": tid,
                        "x": mx,
                        "y": my,
                        "hp_pct": hp_pct,
                        "max_hp": max_hp,
                    }
                )
            except Exception:
                break
            hdr = nxt
        return state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=0.0, help="0=一直采样")
    ap.add_argument("--jsonl", default="", help="可选：逐样本写 JSONL")
    args = ap.parse_args()
    pid = args.pid or _find_pid()
    reader = MemReader(pid)
    print(f"[probe] pid={pid} interval={args.interval}s", flush=True)
    out = open(args.jsonl, "a", encoding="utf-8") if args.jsonl else None
    start_t = time.time()
    base_exp = None
    last_exp = None
    last_t = None
    window = deque(maxlen=max(2, int(round(600 / args.interval))))
    seen_uids: set[int] = set()
    last_map = None
    kills = 0
    kills_total = 0
    teleports = 0
    last_pos = None
    try:
        while True:
            now = time.time()
            try:
                st = reader.snapshot()
            except Exception as exc:
                print(f"[probe] read_error={exc}", flush=True)
                time.sleep(args.interval)
                continue
            exp = st["exp"]
            if exp is None:
                time.sleep(args.interval)
                continue
            if last_map != st["map_id"]:
                seen_uids.clear()
                last_map = st["map_id"]
            uids = {int(m["uid"]) for m in st["mobs"] if m.get("uid") is not None}
            if seen_uids:
                disappeared = seen_uids - uids
                if len(disappeared) <= 20:
                    kills += len(disappeared)
                    kills_total += len(disappeared)
            seen_uids = uids
            if last_pos is not None:
                jump = abs(st["x"] - last_pos[0]) + abs(st["y"] - last_pos[1])
                if jump >= 90:
                    teleports += 1
            last_pos = (st["x"], st["y"])
            if base_exp is None:
                base_exp = exp
            last_exp = exp
            last_t = now
            window.append((now, exp, kills_total))
            elapsed = now - start_t
            if len(window) >= 2:
                t0, e0, k0 = window[0]
                dt = now - t0
                exp_rate = (exp - e0) * 3600.0 / dt if dt > 0 else 0.0
                kill_rate = (kills_total - k0) * 3600.0 / dt if dt > 0 else 0.0
            else:
                exp_rate = kill_rate = 0.0
            by_tid = Counter(m.get("tid") for m in st["mobs"])
            line = (
                f"[probe] t={elapsed:6.1f}s map={st['map_id']} lv={st['level']} "
                f"exp={exp} d={exp-base_exp} exp/h={exp_rate:8.0f} "
                f"kills={kills_total} kill/h={kill_rate:7.0f} "
                f"pos=({st['x']},{st['y']}) act={st['action']} face={st['facing']} "
                f"hp={st['hp']}/{st['max_hp']} mp={st['mp']}/{st['max_mp']} "
                f"mobs={len(st['mobs'])} {dict(by_tid)} teleports~{teleports}"
            )
            print(line, flush=True)
            if out is not None:
                st["exp_rate"] = exp_rate
                st["kill_rate"] = kill_rate
                st["kills_total"] = kills_total
                st["teleports"] = teleports
                out.write(json.dumps(st, ensure_ascii=False) + "\n")
                out.flush()
            if args.seconds and elapsed >= args.seconds:
                break
            time.sleep(max(0.05, args.interval))
    finally:
        if out is not None:
            out.close()
        reader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
