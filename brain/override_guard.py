"""第 4 层 OverrideGuard（T5.1）：外部测谎/人工接管的互斥租约服务。

协议（对照表五-1，环回 TCP NDJSON，一行一条命令）::

    start       {"op":"start","ttl_ms":2000}        # 申请租约，TTL 夹紧 500~30000ms
    heartbeat   {"op":"heartbeat","ttl_ms":2000}    # 续期；过期后必须重新 start
    move_px     {"op":"move_px","dx":12,"dy":-3}    # 相对移动，单合并线程冲刷
    move_abs    {"op":"move_abs","x":2048,"y":1024} # 绝对定位（0~4095 归一化）
  move_frame_abs {"op":"move_frame_abs","x":357,"y":229} # 1366x768 采集帧坐标，服务端映射到屏幕绝对
    mouse_down  {"op":"mouse_down","button":"left"} # 按下并保持（拖动）
    mouse_up    {"op":"mouse_up","button":"left"}   # 抬起
    wheel       {"op":"wheel","delta":1}            # 滚轮，正数向上
    click       {"op":"click","button":"left","count":1}
    release_all {"op":"release_all"}                # 全松键位但保留租约
    end         {"op":"end"}                        # 释放租约，bot 恢复
    noreply:true 的请求静默执行，不写响应

铁律：

- **不持有** ``InputService``、**不直连**硬件；所有控制都经注入的仲裁器网关
  （``acquire_override / renew_override / release_override / override_mouse_move /
  override_click / override_release_all``）走 OVERRIDE(90) 租约；
- 非 owner socket 一律拒绝控制命令，只有 ``start`` 允许抢占移交；
- 看门狗每 ``watchdog_ms`` 检查 TTL 过期 / 仲裁器租约丢失 / owner 断开，
  任一发生立即全松并释放租约，防「接管后粘键」；
- 60Hz ``move_px`` 只进累加器，由单一线程按 ``move_interval_ms`` 合并冲刷，
  不在 socket 线程里直接发包。

``move_abs / mouse_down / mouse_up / wheel`` 都经仲裁器 OVERRIDE 通道下发：
- 绝对定位坐标是 0~4095 归一化值（CH9329 约定）；
- 按下/抬起使用零位移按键报文，拖动时按键状态跨报文保持；
- 滚轮单命令夹紧 ±127 格，正数向上。
"""

from __future__ import annotations

import json
import socket
import threading
import time

from pathlib import Path
from typing import Any

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent.parent / "config" / "safety_profile.json"

_REQUIRED_KEYS = (
    "enabled",
    "host",
    "port",
    "default_ttl_ms",
    "min_ttl_ms",
    "max_ttl_ms",
    "watchdog_ms",
    "move_interval_ms",
    "max_move_px",
    "max_line_bytes",
)

_BUTTONS = frozenset({"left", "right", "middle"})


def load_override_params(
    path: Path | str | None = None, *, profile: dict | None = None
) -> dict:
    """读取 ``safety_profile.override`` 段；缺字段直接报错。"""
    if profile is None:
        target = Path(path) if path is not None else DEFAULT_PROFILE_PATH
        profile = json.loads(target.read_text(encoding="utf-8"))
    section = profile.get("override")
    if not isinstance(section, dict):
        raise ValueError("safety_profile 缺少 override 段")
    missing = [key for key in _REQUIRED_KEYS if key not in section]
    if missing:
        raise ValueError(f"safety_profile.override 缺少字段: {missing}")
    params = dict(section)
    for key in (
        "port",
        "default_ttl_ms",
        "min_ttl_ms",
        "max_ttl_ms",
        "watchdog_ms",
        "move_interval_ms",
        "max_move_px",
        "max_line_bytes",
    ):
        params[key] = int(params[key])
    if params["min_ttl_ms"] <= 0 or params["max_ttl_ms"] < params["min_ttl_ms"]:
        raise ValueError("override TTL 区间非法")
    return params


class OverrideGuard:
    """环回 TCP 接管服务。``gateway`` 为 ``CommandArbiter``（鸭子类型）。"""

    def __init__(
        self,
        gateway: Any,
        params: dict | None = None,
        profile_path: Path | str | None = None,
        *,
        clock=time.monotonic,
        geometry_provider=None,
    ) -> None:
        self._gateway = gateway
        # 采集卡自动定位窗口时，frame_origin/frame_size 会随窗口移动变化；
        # 提供 provider 时每次 move_frame_abs 都读取实时几何，失败回退静态参数。
        self._geometry_provider = geometry_provider
        self._params = dict(params) if params is not None else load_override_params(profile_path)
        missing = [key for key in _REQUIRED_KEYS if key not in self._params]
        if missing:
            raise ValueError(f"override 缺少字段: {missing}")
        self._enabled = bool(self._params["enabled"])
        self._host = str(self._params["host"])
        self._requested_port = int(self._params["port"])
        self._default_ttl = int(self._params["default_ttl_ms"])
        self._min_ttl = int(self._params["min_ttl_ms"])
        self._max_ttl = int(self._params["max_ttl_ms"])
        self._watchdog_sec = max(0.005, float(self._params["watchdog_ms"]) / 1000.0)
        self._move_interval = max(0.005, float(self._params["move_interval_ms"]) / 1000.0)
        self._max_move = max(1, int(self._params["max_move_px"]))
        self._max_line = max(256, int(self._params["max_line_bytes"]))
        frame = self._params.get("frame_size") or (1366, 768)
        screen = self._params.get("screen_size") or (1920, 1080)
        origin = self._params.get("frame_origin") or (0, 0)
        self._frame_w = max(2, int(frame[0]))
        self._frame_h = max(2, int(frame[1]))
        self._screen_w = max(2, int(screen[0]))
        self._screen_h = max(2, int(screen[1]))
        self._origin_x = int(origin[0])
        self._origin_y = int(origin[1])
        self._clock = clock

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._server: socket.socket | None = None
        self._port = 0
        self._conns: set[socket.socket] = set()
        self._owner: socket.socket | None = None
        self._active = False
        self._deadline = 0.0
        self._pending_dx = 0
        self._pending_dy = 0
        self._threads: list[threading.Thread] = []

        self.commands = 0
        self.rejected = 0
        self.releases = 0
        self.last_release_reason = ""
        self.last_error = ""

    # ---- 只读状态 -------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def port(self) -> int:
        return self._port

    @property
    def host(self) -> str:
        return self._host

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active and self._clock() < self._deadline

    def state(self) -> dict:
        with self._lock:
            moment = self._clock()
            remaining = max(0.0, self._deadline - moment) if self._active else 0.0
            return {
                "enabled": self._enabled,
                "listening": self._server is not None,
                "port": self._port,
                "active": self._active and moment < self._deadline,
                "owner_connected": self._owner is not None,
                "lease_ms": round(remaining * 1000.0, 1),
                "commands": self.commands,
                "rejected": self.rejected,
                "releases": self.releases,
                "last_release": self.last_release_reason,
            }

    # ---- 生命周期 -------------------------------------------------------

    def start(self) -> int:
        """启动服务；``port=0`` 时由系统分配并返回真实端口。"""
        if not self._enabled:
            return 0
        with self._lock:
            if self._server is not None:
                return self._port
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.bind((self._host, self._requested_port))
                server.listen(4)
                server.settimeout(0.2)
            except OSError:
                server.close()
                raise
            self._server = server
            self._port = int(server.getsockname()[1])
            self._stop.clear()
            self._threads = [
                threading.Thread(target=self._accept_loop, name="override-accept", daemon=True),
                threading.Thread(target=self._watchdog_loop, name="override-watchdog", daemon=True),
                threading.Thread(target=self._move_loop, name="override-move", daemon=True),
            ]
            for thread in self._threads:
                thread.start()
            return self._port

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            server = self._server
            self._server = None
            conns = list(self._conns)
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass
        self._release_lease("guard_stop")
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._threads = []
        self._port = 0

    # ---- 网络线程 -------------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            server = self._server
            if server is None:
                return
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self._lock:
                self._conns.add(conn)
            threading.Thread(
                target=self._client_loop, args=(conn,), name="override-client", daemon=True
            ).start()

    def _client_loop(self, conn: socket.socket) -> None:
        buffer = b""
        try:
            while not self._stop.is_set():
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    if line.strip():
                        try:
                            self._handle_line(conn, line)
                        except Exception as exc:
                            # 单条命令异常不能拖垮整个接管服务。
                            self.last_error = f"{type(exc).__name__}: {exc}"
                            self._reply(conn, {"ok": False, "error": "internal"})
                if len(buffer) > self._max_line:
                    self._reply(conn, {"ok": False, "error": "line_too_long"})
                    break
        except OSError as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._drop_conn(conn)

    def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(self._watchdog_sec)
            moment = self._clock()
            with self._lock:
                active = self._active
                deadline = self._deadline
            if not active:
                continue
            if moment >= deadline:
                self._release_lease("ttl_expired")
                continue
            try:
                lease_lost = not bool(self._gateway.lease_active)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                lease_lost = True
            if lease_lost:
                # 急停 / 外部释放会清掉仲裁器租约：守卫必须同步失效，不能继续吞输入。
                self._release_lease("arbiter_lost")

    def _move_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(self._move_interval)
            with self._lock:
                dx, dy = self._pending_dx, self._pending_dy
                self._pending_dx = 0
                self._pending_dy = 0
                active = self._active and self._clock() < self._deadline
            if active and (dx or dy):
                try:
                    self._gateway.override_mouse_move(dx, dy)
                except Exception as exc:
                    self.last_error = f"{type(exc).__name__}: {exc}"

    # ---- 命令处理 -------------------------------------------------------

    def _handle_line(self, conn: socket.socket, line: bytes) -> None:
        try:
            message = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_json"})
            return
        if not isinstance(message, dict):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_message"})
            return
        op = str(message.get("op") or message.get("cmd") or "").strip().lower()
        noreply = bool(message.get("noreply"))
        if op == "start":
            self._cmd_start(conn, message, noreply)
        elif op == "heartbeat":
            self._cmd_heartbeat(conn, message, noreply)
        elif op == "move_px":
            self._cmd_move(conn, message, noreply)
        elif op == "move_abs":
            self._cmd_move_abs(conn, message, noreply)
        elif op == "move_frame_abs":
            self._cmd_move_frame_abs(conn, message, noreply)
        elif op == "mouse_down":
            self._cmd_mouse_button(conn, message, noreply, down=True)
        elif op == "mouse_up":
            self._cmd_mouse_button(conn, message, noreply, down=False)
        elif op == "wheel":
            self._cmd_wheel(conn, message, noreply)
        elif op == "click":
            self._cmd_click(conn, message, noreply)
        elif op == "release_all":
            self._cmd_release_all(conn, noreply)
        elif op == "end":
            self._cmd_end(conn, noreply)
        else:
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "unknown_op"})

    def _cmd_start(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        if bool(getattr(self._gateway, "paused", False)):
            # 急停暂停态不允许外部接管绕过 F12，必须先人工 resume。
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "paused"}, noreply)
            return
        ttl_ms = self._clamp_ttl(message.get("ttl_ms"))
        with self._lock:
            self._owner = conn
            self._active = True
            self._deadline = self._clock() + ttl_ms / 1000.0
            self._pending_dx = 0
            self._pending_dy = 0
            self.commands += 1
        try:
            self._gateway.acquire_override(ttl_ms / 1000.0)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._release_lease("acquire_failed")
            self._reply(conn, {"ok": False, "error": "lease_failed"}, noreply)
            return
        self._reply(conn, {"ok": True, "lease_ms": ttl_ms}, noreply)

    def _cmd_heartbeat(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        if not self._is_owner(conn):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "not_owner"}, noreply)
            return
        moment = self._clock()
        with self._lock:
            if not self._active or moment >= self._deadline:
                expired = True
                ttl_ms = 0
            else:
                expired = False
                ttl_ms = self._clamp_ttl(message.get("ttl_ms"))
        if expired:
            self._release_lease("ttl_expired")
            self._reply(conn, {"ok": False, "error": "not_active"}, noreply)
            return
        if not self._gateway.renew_override(ttl_ms / 1000.0):
            self._release_lease("lease_lost")
            self._reply(conn, {"ok": False, "error": "not_active"}, noreply)
            return
        with self._lock:
            self._deadline = moment + ttl_ms / 1000.0
            self.commands += 1
        self._reply(conn, {"ok": True, "lease_ms": ttl_ms}, noreply)

    def _cmd_move(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        if not self._require_owner_active(conn, noreply):
            return
        try:
            dx = int(message.get("dx", 0))
            dy = int(message.get("dy", 0))
        except (TypeError, ValueError):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_move"}, noreply)
            return
        dx = max(-self._max_move, min(self._max_move, dx))
        dy = max(-self._max_move, min(self._max_move, dy))
        with self._lock:
            self._pending_dx = max(-self._max_move, min(self._max_move, self._pending_dx + dx))
            self._pending_dy = max(-self._max_move, min(self._max_move, self._pending_dy + dy))
            self.commands += 1
        self._reply(conn, {"ok": True}, noreply)

    def _cmd_move_abs(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        if not self._require_owner_active(conn, noreply):
            return
        try:
            x = int(message.get("x", 0))
            y = int(message.get("y", 0))
        except (TypeError, ValueError):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_move"}, noreply)
            return
        x = max(0, min(4095, x))
        y = max(0, min(4095, y))
        ok = bool(self._gateway.override_mouse_move_abs(x, y))
        with self._lock:
            self.commands += 1
        self._reply(conn, {"ok": ok}, noreply)

    def _cmd_move_frame_abs(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        """采集帧坐标绝对定位：Gpctrk2 直接发目标在 1366×768 帧内的坐标。

        服务端按 ``frame_origin + frame_size + screen_size`` 映射到 CH9329 的
        0~4095 屏幕绝对坐标，避免客户端写死桌面几何。
        """
        if not self._require_owner_active(conn, noreply):
            return
        try:
            x = int(message.get("x", 0))
            y = int(message.get("y", 0))
        except (TypeError, ValueError):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_move"}, noreply)
            return
        frame_w, frame_h, screen_w, screen_h, origin_x, origin_y = self._mapping_geometry()
        x = max(0, min(frame_w - 1, x))
        y = max(0, min(frame_h - 1, y))
        screen_x = max(0, min(screen_w - 1, origin_x + x))
        screen_y = max(0, min(screen_h - 1, origin_y + y))
        abs_x = int(round(screen_x / (screen_w - 1) * 4095))
        abs_y = int(round(screen_y / (screen_h - 1) * 4095))
        ok = bool(self._gateway.override_mouse_move_abs(abs_x, abs_y))
        with self._lock:
            self.commands += 1
        self._reply(conn, {"ok": ok}, noreply)

    def _mapping_geometry(self) -> tuple[int, int, int, int, int, int]:
        """读取实时采集几何；provider 缺失/异常时回退 safety_profile 静态值。"""
        frame_w, frame_h = self._frame_w, self._frame_h
        screen_w, screen_h = self._screen_w, self._screen_h
        origin_x, origin_y = self._origin_x, self._origin_y
        provider = self._geometry_provider
        if callable(provider):
            try:
                info = provider()
            except Exception:
                info = None
            if isinstance(info, dict):
                origin = info.get("frame_origin") or info.get("origin")
                frame = info.get("frame_size")
                screen = info.get("screen_size")
                try:
                    if origin is not None and len(origin) >= 2:
                        origin_x, origin_y = int(origin[0]), int(origin[1])
                    if frame is not None and len(frame) >= 2:
                        frame_w = max(2, int(frame[0]))
                        frame_h = max(2, int(frame[1]))
                    if screen is not None and len(screen) >= 2:
                        screen_w = max(2, int(screen[0]))
                        screen_h = max(2, int(screen[1]))
                except (TypeError, ValueError):
                    frame_w, frame_h = self._frame_w, self._frame_h
                    screen_w, screen_h = self._screen_w, self._screen_h
                    origin_x, origin_y = self._origin_x, self._origin_y
        return frame_w, frame_h, screen_w, screen_h, origin_x, origin_y

    def _cmd_mouse_button(
        self, conn: socket.socket, message: dict, noreply: bool, *, down: bool
    ) -> None:
        if not self._require_owner_active(conn, noreply):
            return
        button = str(message.get("button", "left")).lower()
        if button not in _BUTTONS:
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_button"}, noreply)
            return
        method = (
            self._gateway.override_mouse_down
            if down
            else self._gateway.override_mouse_up
        )
        ok = bool(method(button))
        with self._lock:
            self.commands += 1
        self._reply(conn, {"ok": ok}, noreply)

    def _cmd_wheel(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        if not self._require_owner_active(conn, noreply):
            return
        try:
            delta = int(message.get("delta", 0))
        except (TypeError, ValueError):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_wheel"}, noreply)
            return
        delta = max(-127, min(127, delta))
        ok = bool(self._gateway.override_wheel(delta))
        with self._lock:
            self.commands += 1
        self._reply(conn, {"ok": ok}, noreply)

    def _cmd_click(self, conn: socket.socket, message: dict, noreply: bool) -> None:
        if not self._require_owner_active(conn, noreply):
            return
        button = str(message.get("button", "left")).lower()
        if button not in _BUTTONS:
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "bad_button"}, noreply)
            return
        try:
            count = max(1, int(message.get("count", 1)))
        except (TypeError, ValueError):
            count = 1
        ok = bool(self._gateway.override_click(button, count))
        with self._lock:
            self.commands += 1
        self._reply(conn, {"ok": ok}, noreply)

    def _cmd_release_all(self, conn: socket.socket, noreply: bool) -> None:
        if not self._require_owner_active(conn, noreply):
            return
        with self._lock:
            self._pending_dx = 0
            self._pending_dy = 0
            self.commands += 1
        ok = bool(self._gateway.override_release_all())
        self._reply(conn, {"ok": ok}, noreply)

    def _cmd_end(self, conn: socket.socket, noreply: bool) -> None:
        if not self._is_owner(conn):
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "not_owner"}, noreply)
            return
        with self._lock:
            self.commands += 1
        self._release_lease("end")
        self._reply(conn, {"ok": True}, noreply)

    # ---- 内部 -----------------------------------------------------------

    def _clamp_ttl(self, raw) -> int:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = self._default_ttl
        return max(self._min_ttl, min(self._max_ttl, value))

    def _is_owner(self, conn: socket.socket) -> bool:
        with self._lock:
            return self._owner is conn

    def _require_owner_active(self, conn: socket.socket, noreply: bool) -> bool:
        with self._lock:
            owner = self._owner is conn
            active = self._active and self._clock() < self._deadline
        if not owner:
            self.rejected += 1
            self._reply(conn, {"ok": False, "error": "not_owner"}, noreply)
            return False
        if not active:
            self._reply(conn, {"ok": False, "error": "not_active"}, noreply)
            return False
        return True

    def _release_lease(self, reason: str) -> None:
        with self._lock:
            if not self._active and self._owner is None:
                return
            self._active = False
            self._deadline = 0.0
            self._owner = None
            self._pending_dx = 0
            self._pending_dy = 0
            self.releases += 1
            self.last_release_reason = reason
        try:
            self._gateway.release_override()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _drop_conn(self, conn: socket.socket) -> None:
        with self._lock:
            self._conns.discard(conn)
            owner = self._owner is conn
        if owner:
            self._release_lease("disconnected")
        try:
            conn.close()
        except OSError:
            pass

    @staticmethod
    def _reply(conn: socket.socket, payload: dict, noreply: bool = False) -> None:
        if noreply:
            return
        try:
            conn.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError:
            pass
