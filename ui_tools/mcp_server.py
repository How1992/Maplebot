"""Maplebot MCP 诊断服务：让 AI 客户端只读/受控操作运行中的软件。

架构边界（与六层架构一致）：

- 本模块运行在 ``runtime --hud`` 进程内的后台线程，**只消费只读快照 / 日志总线**，
  绝不直接调用 Engine 的计算方法，也不碰 InputService/CH9329；
- 操作类工具只能向 ``CommandInbox`` 投递白名单指令，由引擎在主循环内单线程执行，
  与右侧控制面板走同一条通道；
- 默认只监听 ``127.0.0.1``，可选 Bearer Token；绑定额外网卡需自行改 mcp_profile.json。

协议：MCP Streamable HTTP（POST /mcp，JSON-RPC 2.0），零第三方依赖。
另附 ``ui_tools.mcp_bridge`` 把 stdio 客户端代理到本服务，兼容只支持 command 的客户端。
"""

from __future__ import annotations

import base64
import hmac
import json
import math
import threading
import time
import traceback

from dataclasses import fields, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from logbus import ERROR, INFO, WARN, get_bus

SERVER_NAME = "maplebot-diagnostics"
SERVER_VERSION = "1.0.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
_SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_MCP_PROFILE = _CONFIG_DIR / "mcp_profile.json"

_CONFIG_FILES = {
    "physics_profile": "physics_profile.json",
    "combat_profile": "combat_profile.json",
    "safety_profile": "safety_profile.json",
    "event_profile": "event_profile.json",
    "watchdog_profile": "watchdog_profile.json",
    "buff_profile": "buff_profile.json",
    "calibration_profile": "calibration_profile.json",
    "hardware_profile": "hardware_profile.json",
    "capture_profile": "capture_profile.json",
    "vision_profile": "vision_profile.json",
    "shm_profile": "shm_profile.json",
    "platform_profile": "platform_profile.json",
    "waypoints": "waypoints.json",
    "edge_blacklist": "edge_blacklist.json",
    "local_maps": "local_maps.json",
    "mcp_profile": "mcp_profile.json",
}

_ALLOWED_COMMANDS = {
    "resume": set(),
    "standby": set(),
    "pause": set(),
    "emergency": set(),
    "set_map": {"map_id"},
    "reload_waypoints": {"map_id"},
    "reload_combat": set(),
    "reload_safety": set(),
    "reload_event": set(),
    "reload_edge_blacklist": {"map_id"},
    "clear_penalties": set(),
    "release_all": set(),
    "reload_physics": set(),
    "reload_cv": set(),
    "reload_buff": set(),
    "test_keys": {"keys", "hold_sec"},
}

_ALLOWED_KEYS = (
    set("abcdefghijklmnopqrstuvwxyz0123456789")
    | {f"f{index}" for index in range(1, 13)}
    | {
        "left",
        "right",
        "up",
        "down",
        "space",
        "enter",
        "ctrl",
        "shift",
        "alt",
        "insert",
        "delete",
        "home",
        "end",
        "pageup",
        "pagedown",
    }
)


def load_mcp_profile(path: Path | str | None = None) -> dict:
    """读取 mcp_profile.json；缺失/损坏时用安全默认值（只监听本机）。"""
    data: dict = {}
    try:
        raw = Path(path or DEFAULT_MCP_PROFILE).read_text(encoding="utf-8")
        value = json.loads(raw)
        if isinstance(value, dict):
            data = value
    except (OSError, ValueError):
        data = {}
    profile = {
        "enabled": bool(data.get("enabled", True)),
        "host": str(data.get("host", DEFAULT_HOST) or DEFAULT_HOST),
        "port": int(data.get("port", DEFAULT_PORT) or DEFAULT_PORT),
        "token": str(data.get("token", "") or ""),
        "allow_commands": bool(data.get("allow_commands", True)),
        "allow_test_keys": bool(data.get("allow_test_keys", True)),
        "allow_frame": bool(data.get("allow_frame", True)),
    }
    profile["port"] = min(65535, max(1, profile["port"]))
    return profile


def _jsonable(value: Any) -> Any:
    """把契约 dataclass / tuple / Path 转成可 JSON 化的结构。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(value)


def _safe(call: Callable[[], Any], default: Any = None) -> Any:
    try:
        return call()
    except Exception:
        return default


def _text_content(payload: Any) -> list[dict]:
    text = payload if isinstance(payload, str) else json.dumps(
        _jsonable(payload), ensure_ascii=False, indent=2, default=str
    )
    return [{"type": "text", "text": text}]


_TOOLS: list[dict] = [
    {
        "name": "get_status",
        "description": (
            "读取 Maplebot 当前运行状态：运行/待命/急停、暂停原因、掌权层、地图、"
            "坐标/速度/平台、实际按住键位、外部接管与共享内存状态。诊断第一步先调它。"
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_logs",
        "description": (
            "按 seq 增量读取运行日志，与控制面板“日志”页、logs/maplebot_*.log 同源。"
            "先用 after_seq=0 取历史，再用返回的 latest_seq 继续增量。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "after_seq": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "只返回 seq 大于该值的日志，默认 0",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "最多返回条数，默认 200",
                },
                "level": {
                    "type": "string",
                    "enum": ["INFO", "WARN", "ERROR"],
                    "description": "最低级别，默认 INFO",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_diagnostics",
        "description": (
            "读取完整诊断现场：last_error/异常栈、alarms、指令日志、看门狗、Buff/击退、"
            "标定、接管、Safety/Event、引擎各子模块降级原因与日志文件路径。"
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_snapshot",
        "description": (
            "读取最新 UIStateSnapshot：世界坐标、平台/绳梯、怪物、路线、战斗、状态栏、"
            "性能耗时。默认不返回原始 detections 以控制体积。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_detections": {"type": "boolean", "default": False},
                "include_route": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_frame",
        "description": "读取最近一帧游戏画面（PNG）用于视觉诊断；无画面时返回错误。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_width": {
                    "type": "integer",
                    "minimum": 320,
                    "maximum": 1920,
                    "default": 960,
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "get_config",
        "description": "读取 config/ 下的 JSON 配置（白名单），用于核对参数、标定与航点。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": sorted(_CONFIG_FILES)},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "send_command",
        "description": (
            "向软件投递一条 UI 指令（与右侧控制面板同一通道，下一帧执行）。"
            "白名单：resume/standby/pause/emergency/set_map/reload_*/clear_penalties/"
            "release_all/test_keys。test_keys 会真实按键但被限制在 0.5s 内。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": sorted(_ALLOWED_COMMANDS)},
                "payload": {"type": "object", "default": {}},
            },
            "required": ["kind"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_replay",
        "description": "把最近 30 秒环形缓冲导出为现场 .jsonl，便于逐帧回放定位。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "description": "文件名标记，默认 mcp"},
            },
            "additionalProperties": False,
        },
    },
]


class McpServer:
    """MCP Streamable HTTP 服务；线程安全，可重复 start/stop。"""

    def __init__(
        self,
        *,
        runtime_provider: Callable[[], Any],
        snapshot_provider: Callable[[], Any],
        command_sink: Callable[[str, dict], Any],
        engine: Any = None,
        frame_provider: Callable[..., Any] | None = None,
        log_bus=None,
        config_dir: Path | str | None = None,
        log_dir: Path | str | None = None,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        token: str = "",
        allow_commands: bool = True,
        allow_test_keys: bool = True,
        allow_frame: bool = True,
    ) -> None:
        self._runtime_provider = runtime_provider
        self._snapshot_provider = snapshot_provider
        self._command_sink = command_sink
        self._engine = engine
        self._frame_provider = frame_provider
        self._log = log_bus if log_bus is not None else get_bus()
        self._config_dir = Path(config_dir) if config_dir is not None else _CONFIG_DIR
        self._log_dir = Path(log_dir) if log_dir is not None else Path("logs/replays")
        self._host = str(host or DEFAULT_HOST)
        self._port = int(port or DEFAULT_PORT)
        self._token = str(token or "")
        self._allow_commands = bool(allow_commands)
        self._allow_test_keys = bool(allow_test_keys)
        self._allow_frame = bool(allow_frame)
        self._http: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._error = ""
        self._requests = 0
        self._tool_calls = 0
        self._started_at = 0.0

    # ---- 生命周期 -------------------------------------------------------

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def error(self) -> str:
        return self._error

    @property
    def started(self) -> bool:
        return self._http is not None

    def start(self) -> bool:
        if self._http is not None:
            return True
        try:
            http = ThreadingHTTPServer((self._host, self._port), _McpHandler)
        except OSError as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return False
        http.daemon_threads = True
        http.allow_reuse_address = True
        http.app = self  # type: ignore[attr-defined]
        self._http = http
        self._port = int(http.server_address[1])
        self._thread = threading.Thread(target=http.serve_forever, name="mcp-server", daemon=True)
        self._thread.start()
        self._started_at = time.perf_counter()
        self._error = ""
        self._log.info("mcp", f"MCP 诊断服务已启动 http://{self._host}:{self._port}/mcp")
        return True

    def stop(self) -> None:
        http = self._http
        self._http = None
        if http is not None:
            try:
                http.shutdown()
            except Exception:
                pass
            try:
                http.server_close()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if self._started_at:
            self._log.info("mcp", "MCP 诊断服务已停止")
            self._started_at = 0.0

    def state(self) -> dict:
        return {
            "started": self.started,
            "host": self._host,
            "port": self._port,
            "url": f"http://{self._host}:{self._port}/mcp",
            "token_required": bool(self._token),
            "allow_commands": self._allow_commands,
            "allow_test_keys": self._allow_test_keys,
            "allow_frame": self._allow_frame,
            "tool_count": len(_TOOLS),
            "requests": self._requests,
            "tool_calls": self._tool_calls,
            "error": self._error,
        }

    # ---- JSON-RPC 分发 --------------------------------------------------

    def handle_payload(self, payload: Any) -> Any:
        """处理一条或一批 JSON-RPC 消息；通知返回 None。"""
        if isinstance(payload, list):
            responses = []
            for item in payload:
                response = self._handle_message(item)
                if response is not None:
                    responses.append(response)
            return responses or None
        return self._handle_message(payload)

    def _handle_message(self, message: Any) -> dict | None:
        if not isinstance(message, dict):
            return _error_response(None, -32600, "Invalid Request")
        if "method" not in message:
            return None  # 客户端回给服务端的响应，忽略
        with_add = message
        self._requests += 1
        method = str(with_add.get("method") or "")
        has_id = "id" in with_add and with_add.get("id") is not None
        msg_id = with_add.get("id")
        if method.startswith("notifications/"):
            return None
        try:
            result = self._dispatch(method, with_add.get("params") or {})
        except _RpcError as exc:
            return _error_response(msg_id, exc.code, exc.message) if has_id else None
        except Exception as exc:
            self._log.error(
                "mcp",
                f"{method} 失败: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            )
            return (
                _error_response(msg_id, -32603, f"{type(exc).__name__}: {exc}")
                if has_id
                else None
            )
        if not has_id:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def _dispatch(self, method: str, params: Any) -> Any:
        if method == "initialize":
            requested = str((params or {}).get("protocolVersion") or "")
            version = requested if requested in _SUPPORTED_VERSIONS else _SUPPORTED_VERSIONS[-1]
            return {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "这是 Maplebot 的只读诊断 + 受控操作接口。排查顺序建议："
                    "get_status → get_diagnostics → get_logs；需要看画面时 get_frame；"
                    "需要现场逐帧回放时 save_replay。所有操作类指令经 CommandInbox "
                    "由引擎主循环执行，不会绕过 CommandArbiter/InputService。"
                ),
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": _TOOLS}
        if method == "tools/call":
            if not isinstance(params, dict):
                raise _RpcError(-32602, "tools/call 参数必须是对象")
            name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise _RpcError(-32602, "arguments 必须是对象")
            return self._call_tool(name, arguments)
        if method == "resources/list":
            return {"resources": []}
        if method == "prompts/list":
            return {"prompts": []}
        raise _RpcError(-32601, f"Method not found: {method}")

    def _call_tool(self, name: str, arguments: dict) -> dict:
        handler = {
            "get_status": self._tool_get_status,
            "get_logs": self._tool_get_logs,
            "get_diagnostics": self._tool_get_diagnostics,
            "get_snapshot": self._tool_get_snapshot,
            "get_frame": self._tool_get_frame,
            "get_config": self._tool_get_config,
            "send_command": self._tool_send_command,
            "save_replay": self._tool_save_replay,
        }.get(name)
        if handler is None:
            raise _RpcError(-32602, f"未知工具: {name}")
        self._tool_calls += 1
        try:
            content = handler(arguments)
        except Exception as exc:
            self._log.error("mcp", f"工具 {name} 失败: {type(exc).__name__}: {exc}")
            return {
                "content": _text_content(f"{type(exc).__name__}: {exc}"),
                "isError": True,
            }
        return {"content": content, "isError": False}

    # ---- 只读数据源 -----------------------------------------------------

    def _runtime(self):
        return self._runtime_provider()

    def _snapshot(self):
        return self._snapshot_provider()

    def _snapshot_age(self, snapshot) -> float | None:
        if snapshot is None:
            return None
        try:
            return max(0.0, time.perf_counter() - float(snapshot.ts))
        except (TypeError, ValueError):
            return None

    def _log_file(self) -> str | None:
        path = getattr(self._log, "path", None)
        return None if path is None else str(path)

    # ---- 工具实现 -------------------------------------------------------

    def _tool_get_status(self, arguments: dict) -> list[dict]:
        runtime = self._runtime()
        snapshot = self._snapshot()
        if runtime is None:
            raise RuntimeError("运行时尚未就绪（引擎还没创建 BotRuntime）")
        owner, nav_state = _safe(runtime.control_state, ("Idle", "IDLE"))
        world = getattr(snapshot, "world", None) if snapshot is not None else None
        data = {
            "running": bool(getattr(runtime, "running", False)),
            "paused": bool(getattr(runtime, "paused", False)),
            "pause_reason": str(getattr(runtime, "last_pause_reason", "") or ""),
            "control_owner": owner,
            "nav_state": nav_state,
            "map_id": getattr(snapshot, "map_id", None) if snapshot is not None else getattr(
                runtime, "map_id", None
            ),
            "ready": bool(getattr(snapshot, "ready", False)) if snapshot is not None else False,
            "snapshot_age_sec": self._snapshot_age(snapshot),
            "frame_size": _jsonable(getattr(snapshot, "frame_size", None)),
            "pressed_keys": _jsonable(getattr(snapshot, "pressed_keys", ())),
            "world": None
            if world is None
            else {
                "wx": world.wx,
                "wy": world.wy,
                "vx": world.vx,
                "vy": world.vy,
                "eff_x": world.eff_x,
                "plat_id": world.plat_id,
                "rope_id": world.rope_id,
                "monsters": len(getattr(world, "monsters", ()) or ()),
            },
            "combat": _jsonable(getattr(snapshot, "combat", None)),
            "alerts": _jsonable(getattr(snapshot, "alerts", ())),
            "override": _jsonable(getattr(snapshot, "override", None)),
            "shm": _jsonable(getattr(snapshot, "shm", None)),
            "runtime": _jsonable(getattr(snapshot, "runtime", None)),
            "capture": _jsonable(_safe(lambda: runtime.capture_geometry(), None)),
            "capture_status": _jsonable(
                _safe(
                    lambda: getattr(
                        self._engine or getattr(runtime, "_engine", None),
                        "capture_status",
                        lambda: None,
                    )(),
                    None,
                )
            ),
            "last_error": str(getattr(runtime, "last_error", "") or ""),
            "last_alarm": str(getattr(runtime, "last_alarm", "") or ""),
            "last_command_error": str(getattr(runtime, "last_command_error", "") or ""),
            "ticks": int(getattr(runtime, "ticks", 0) or 0),
            "alarms": _jsonable(list(getattr(runtime, "alarms", ()) or ())[-10:]),
            "logs": {
                "latest_seq": getattr(self._log, "latest_seq", 0),
                "file": self._log_file(),
            },
            "mcp": self.state(),
        }
        return _text_content(data)

    def _tool_get_logs(self, arguments: dict) -> list[dict]:
        after_seq = max(0, int(arguments.get("after_seq") or 0))
        limit = min(500, max(1, int(arguments.get("limit") or 200)))
        level_name = str(arguments.get("level") or "INFO").upper()
        min_level = {"INFO": INFO, "WARN": WARN, "ERROR": ERROR}.get(level_name, INFO)
        entries = [
            entry
            for entry in self._log.tail(after_seq, limit=0)
            if int(entry.level) >= min_level
        ][-limit:]
        return _text_content(
            {
                "latest_seq": getattr(self._log, "latest_seq", 0),
                "after_seq": after_seq,
                "count": len(entries),
                "file": self._log_file(),
                "file_error": getattr(self._log, "file_error", ""),
                "entries": [
                    {
                        "seq": entry.seq,
                        "time": entry.stamp,
                        "level": entry.level_name,
                        "source": entry.source,
                        "message": entry.message,
                    }
                    for entry in entries
                ],
            }
        )

    def _tool_get_diagnostics(self, arguments: dict) -> list[dict]:
        runtime = self._runtime()
        engine = self._engine or getattr(runtime, "_engine", None)
        snapshot = self._snapshot()
        data: dict[str, Any] = {
            "logs": {
                "latest_seq": getattr(self._log, "latest_seq", 0),
                "file": self._log_file(),
                "file_error": getattr(self._log, "file_error", ""),
            },
            "snapshot": {
                "available": snapshot is not None,
                "age_sec": self._snapshot_age(snapshot),
                "ready": bool(getattr(snapshot, "ready", False)) if snapshot is not None else False,
            },
        }
        if runtime is None:
            data["runtime_error"] = "运行时尚未就绪（引擎还没创建 BotRuntime）"
        else:
            data["runtime"] = {
                "running": bool(getattr(runtime, "running", False)),
                "paused": bool(getattr(runtime, "paused", False)),
                "control": _jsonable(_safe(runtime.control_state, ("Idle", "IDLE"))),
                "state": _jsonable(_safe(runtime.runtime_state, {})),
                "override": _jsonable(_safe(runtime.override_state, {})),
                "safety": _jsonable(_safe(runtime.safety_state, {})),
                "event": _jsonable(_safe(runtime.event_state, {})),
                "alarms": _jsonable(list(getattr(runtime, "alarms", ()) or ())),
                "command_log": _jsonable(list(getattr(runtime, "command_log", ()) or ())),
                "inbox": _jsonable(
                    _safe(lambda: runtime.command_inbox.stats(), {})
                ),
                "errors": {
                    "brain": getattr(runtime, "brain_error", ""),
                    "watchdog": getattr(runtime, "watchdog_error", ""),
                    "safety": getattr(runtime, "safety_error", ""),
                    "event": getattr(runtime, "event_error", ""),
                    "override": getattr(runtime, "override_error", ""),
                    "buff": getattr(runtime, "buff_error", ""),
                    "hotkey": getattr(runtime, "hotkey_warning", ""),
                },
            }
        if engine is None:
            data["engine"] = {"available": False}
        else:
            alerts = _safe(lambda: getattr(engine, "alerts", None))
            rune = _safe(lambda: getattr(engine, "rune", None))
            vision = _safe(lambda: getattr(engine, "vision", None))
            cv = _safe(lambda: getattr(engine, "cv", None))
            status_bar = _safe(lambda: getattr(engine, "status_bar", None))
            data["engine"] = {
                "available": True,
                "map_id": getattr(engine, "map_id", None),
                "light_mode": bool(getattr(engine, "light_mode", False)),
                "measurement_step_px": getattr(engine, "measurement_step_px", None),
                "measurement_step_source": getattr(engine, "measurement_step_source", ""),
                "errors": {
                    "vision": getattr(engine, "vision_error", ""),
                    "cv": getattr(engine, "cv_error", ""),
                    "status_bar": getattr(engine, "status_bar_error", ""),
                    "alerts": getattr(engine, "alerts_error", ""),
                    "rune": getattr(engine, "rune_error", ""),
                    "shm": getattr(engine, "shm_error", ""),
                },
                "vision_provider": getattr(vision, "provider_note", "") if vision is not None else "",
                "cv_degraded": getattr(cv, "degraded_reason", "") if cv is not None else "",
                "alerts": {
                    "available": bool(getattr(alerts, "available", False)) if alerts is not None else False,
                    "templates": _jsonable(getattr(alerts, "templates", ())) if alerts is not None else (),
                    "missing": _jsonable(getattr(alerts, "missing", ())) if alerts is not None else (),
                },
                "rune_reason": getattr(rune, "reason", "") if rune is not None else "",
                "status_bar": _jsonable(_safe(status_bar.state, {})) if status_bar is not None else {},
                "capture": _jsonable(_safe(lambda: engine.capture_geometry(), None)),
                "capture_status": _jsonable(
                    _safe(
                        getattr(engine, "capture_status", lambda: None),
                        None,
                    )
                ),
            }
        return _text_content(data)

    def _tool_get_snapshot(self, arguments: dict) -> list[dict]:
        snapshot = self._snapshot()
        if snapshot is None:
            return _text_content(
                {"available": False, "note": "引擎尚未发布快照（可能还没取到第一帧）"}
            )
        data = _jsonable(snapshot)
        if not isinstance(data, dict):
            data = {"available": True, "snapshot": data}
        if not arguments.get("include_detections"):
            data.pop("detections", None)
        if not arguments.get("include_route", True):
            data.pop("route", None)
        data["available"] = True
        data["age_sec"] = self._snapshot_age(snapshot)
        return _text_content(data)

    def _tool_get_frame(self, arguments: dict) -> list[dict]:
        if not self._allow_frame:
            raise RuntimeError("服务端已禁用画面读取（mcp_profile.allow_frame=false）")
        if self._frame_provider is None:
            raise RuntimeError("没有画面来源（frame_provider 未注入）")
        width = min(1920, max(320, int(arguments.get("max_width") or 960)))
        frame = self._frame_provider(width)
        if frame is None or getattr(frame, "size", 0) == 0:
            raise RuntimeError("引擎尚未产出画面（采集断流或未启动）")
        import cv2

        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("PNG 编码失败")
        height, width_px = int(frame.shape[0]), int(frame.shape[1])
        return [
            {
                "type": "image",
                "data": base64.b64encode(encoded.tobytes()).decode("ascii"),
                "mimeType": "image/png",
            },
            {
                "type": "text",
                "text": json.dumps(
                    {"width": width_px, "height": height, "format": "png"},
                    ensure_ascii=False,
                ),
            },
        ]

    def _tool_get_config(self, arguments: dict) -> list[dict]:
        name = str(arguments.get("name") or "")
        filename = _CONFIG_FILES.get(name)
        if filename is None:
            raise ValueError(f"配置名不在白名单: {name}")
        path = self._config_dir / filename
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise RuntimeError(f"读取失败 {path}: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError(f"JSON 解析失败 {path}: {exc}") from exc
        return _text_content({"name": name, "path": str(path), "content": value})

    def _tool_send_command(self, arguments: dict) -> list[dict]:
        if not self._allow_commands:
            raise RuntimeError("服务端已禁用指令投递（mcp_profile.allow_commands=false）")
        kind = str(arguments.get("kind") or "")
        allowed = _ALLOWED_COMMANDS.get(kind)
        if allowed is None:
            raise ValueError(f"指令不在白名单: {kind}")
        raw_payload = arguments.get("payload") or {}
        if not isinstance(raw_payload, dict):
            raise ValueError("payload 必须是对象")
        payload = {key: raw_payload[key] for key in allowed if key in raw_payload}
        if kind == "test_keys":
            if not self._allow_test_keys:
                raise RuntimeError("服务端已禁用测键（mcp_profile.allow_test_keys=false）")
            keys = payload.get("keys") or []
            if not isinstance(keys, (list, tuple)) or not keys:
                raise ValueError("test_keys.keys 必须是非空数组")
            if len(keys) > 6:
                raise ValueError("test_keys 最多 6 个非修饰键")
            normalized = []
            for key in keys:
                name = str(key).lower()
                if name not in _ALLOWED_KEYS:
                    raise ValueError(f"不支持的键位: {key}")
                normalized.append(name)
            payload["keys"] = normalized
            payload["hold_sec"] = min(0.5, max(0.0, float(payload.get("hold_sec", 0.2))))
        if kind in ("set_map", "reload_waypoints", "reload_edge_blacklist"):
            if "map_id" in payload and payload["map_id"] is not None:
                payload["map_id"] = int(payload["map_id"])
        if len(json.dumps(payload, ensure_ascii=False)) > 4096:
            raise ValueError("payload 过大")
        accepted = bool(self._command_sink(kind, payload))
        if kind in ("emergency", "pause", "standby", "resume", "release_all"):
            self._log.warn("mcp", f"AI 指令 {kind} payload={payload}")
        else:
            self._log.info("mcp", f"AI 指令 {kind} payload={payload}")
        return _text_content(
            {
                "accepted": accepted,
                "kind": kind,
                "payload": payload,
                "note": "指令已进入 CommandInbox，将在感知线程下一帧执行；随后用 get_status 复核。",
            }
        )

    def _tool_save_replay(self, arguments: dict) -> list[dict]:
        runtime = self._runtime()
        if runtime is None:
            raise RuntimeError("运行时尚未就绪")
        tag = str(arguments.get("tag") or "mcp").strip() or "mcp"
        safe_tag = "".join(ch for ch in tag if ch.isalnum() or ch in ("-", "_"))[:32] or "mcp"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        map_id = getattr(runtime, "map_id", None) or "unknown"
        path = self._log_dir / f"{map_id}_{stamp}_mcp_{safe_tag}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = runtime.export_replay(path)
        try:
            from ui_tools.recording import prune_replays

            prune_replays(self._log_dir, keep=saved)
        except Exception:
            pass
        frames = _safe(lambda: len(runtime.recorder), 0)
        self._log.info("mcp", f"AI 导出回放 {saved} frames={frames}")
        return _text_content(
            {
                "path": str(saved),
                "frames": frames,
                "note": "可直接用回放器逐帧查看；文件已落在日志目录。",
            }
        )


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _error_response(msg_id: Any, code: int, message: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": int(code), "message": str(message)},
    }


class _McpHandler(BaseHTTPRequestHandler):
    server_version = f"{SERVER_NAME}/{SERVER_VERSION}"
    protocol_version = "HTTP/1.1"

    # 默认日志会打到 stderr 且不含业务价值，直接静默。
    def log_message(self, format: str, *args) -> None:  # noqa: A002 - 覆盖基类签名
        return

    def _app(self) -> McpServer:
        return self.server.app  # type: ignore[attr-defined]

    def _authorized(self) -> bool:
        token = self._app()._token  # noqa: SLF001
        if not token:
            return True
        header = str(self.headers.get("Authorization") or "")
        return hmac.compare_digest(header, f"Bearer {token}")

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 命名
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "server": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "mcp": self._app().state(),
                },
            )
            return
        # Streamable HTTP 的服务端主动 SSE 流是可选的；不提供时规范允许 405。
        self._send_json(
            405,
            {"ok": False, "error": "只支持 POST /mcp（stdio 客户端请用 ui_tools.mcp_bridge）"},
            extra_headers={"Allow": "POST"},
        )

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 命名
        path = self.path.split("?", 1)[0]
        if path not in ("/mcp", "/mcp/"):
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        if not self._authorized():
            self._send_json(401, {"ok": False, "error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, {"ok": False, "error": "empty body"})
            return
        if length > 4 * 1024 * 1024:
            self._send_json(413, {"ok": False, "error": "body too large"})
            return
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(200, _error_response(None, -32700, "Parse error"))
            return
        response = self._app().handle_payload(payload)
        if response is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_json(200, response)

    def _send_json(self, status: int, payload: Any, extra_headers: dict | None = None) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)
