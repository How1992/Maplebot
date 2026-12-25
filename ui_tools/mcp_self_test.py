"""MCP 诊断服务自检：JSON-RPC / tools / 图片 / 指令白名单 / stdio 代理，全部本机离屏。

在项目根目录运行：
    P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe -m ui_tools.mcp_self_test
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
import urllib.request

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from contracts import UIStateSnapshot, WorldState
from logbus import LogBus
from ui_tools.mcp_bridge import forward_line
from ui_tools.mcp_server import McpServer, load_mcp_profile


def _snapshot() -> UIStateSnapshot:
    return UIStateSnapshot(
        ts=__import__("time").perf_counter(),
        control_owner="Patrol",
        pressed_keys=("right",),
        world=WorldState(1000.0, 500.0, 125.0, 0.0, 1010.0, 17, None),
        route=None,
        nav_state="EXEC",
        perf={"yolo_ms": 14.0, "cv_ms": 2.0, "obs_lag": 0.02},
        alerts=(),
        map_id=104040000,
        ready=True,
        frame_size=(1366, 768),
        runtime={"paused": False, "last_error": ""},
    )


class _FakeInbox:
    def __init__(self) -> None:
        self.items: list[tuple[str, dict]] = []

    def post(self, kind, payload=None, **kwargs) -> bool:
        self.items.append((str(kind), dict(payload or {})))
        return True

    def stats(self) -> dict:
        return {"pending": len(self.items), "posted": len(self.items), "dropped": 0}


class _FakeRuntime:
    def __init__(self) -> None:
        self.running = True
        self.paused = False
        self.last_pause_reason = ""
        self.last_error = "emergency:state_not_ready"
        self.last_alarm = "watchdog:state_not_ready"
        self.last_command_error = ""
        self.ticks = 123
        self.alarms = ["watchdog:state_not_ready"]
        self.command_log = ["resume"]
        self.map_id = 104040000
        self.brain_error = ""
        self.watchdog_error = ""
        self.safety_error = ""
        self.event_error = ""
        self.override_error = ""
        self.buff_error = ""
        self.hotkey_warning = ""
        self.command_inbox = _FakeInbox()
        self.recorder = [1, 2, 3]
        self.replay_path: Path | None = None

    def control_state(self):
        return "Patrol", "EXEC"

    def runtime_state(self):
        return {"paused": False, "ticks": self.ticks}

    def override_state(self):
        return {"active": False}

    def safety_state(self):
        return {"enabled": True}

    def event_state(self):
        return {"enabled": True}

    def export_replay(self, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"ts": 1}\n', encoding="utf-8")
        self.replay_path = target
        return target


class _FakeEngine:
    vision_error = ""
    cv_error = ""
    status_bar_error = ""
    alerts_error = ""
    rune_error = ""
    shm_error = ""
    map_id = 104040000
    measurement_step_px = 16.0
    measurement_step_source = "map"
    alerts = None
    rune = None
    vision = None
    cv = None
    status_bar = None

    def latest_snapshot(self):
        return _snapshot()

    def latest_frame(self, max_width: int = 0):
        return np.full((90, 160, 3), 40, np.uint8)


def _post(url: str, message, token: str = "") -> tuple[int, dict | list | None]:
    data = json.dumps(message, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        body = response.read()
        return response.status, (json.loads(body) if body else None)


def _get(url: str) -> tuple[int, dict]:
    request = urllib.request.Request(url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def _call_tool(url: str, name: str, arguments: dict | None = None) -> dict:
    status, body = _post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        },
    )
    if status != 200 or not isinstance(body, dict):
        raise AssertionError(f"tools/call {name} HTTP 失败: {status} {body}")
    return body["result"]


def _tool_json(result: dict) -> dict:
    if result.get("isError"):
        raise AssertionError(f"工具返回错误: {result['content']}")
    return json.loads(result["content"][0]["text"])


def mcp_roundtrip() -> str:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        (root / "physics_profile.json").write_text(
            json.dumps({"walk_speed": 125}), encoding="utf-8"
        )
        bus = LogBus(capacity=100)
        bus.info("test", "hello mcp")
        runtime = _FakeRuntime()
        engine = _FakeEngine()
        server = McpServer(
            runtime_provider=lambda: runtime,
            snapshot_provider=engine.latest_snapshot,
            frame_provider=engine.latest_frame,
            command_sink=runtime.command_inbox.post,
            engine=engine,
            log_bus=bus,
            config_dir=root,
            log_dir=root / "replays",
            port=0,
        )
        if not server.start():
            raise AssertionError(f"MCP 服务启动失败: {server.error}")
        url = f"http://127.0.0.1:{server.port}/mcp"
        try:
            status, init = _post(
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "selftest", "version": "1"},
                    },
                },
            )
            if status != 200 or init["result"]["serverInfo"]["name"] != "maplebot-diagnostics":
                raise AssertionError(f"initialize 响应异常: {status} {init}")
            if "tools" not in init["result"]["capabilities"]:
                raise AssertionError("initialize 未声明 tools 能力")

            status, listed = _post(
                url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
            )
            names = {tool["name"] for tool in listed["result"]["tools"]}
            expected = {
                "get_status",
                "get_logs",
                "get_diagnostics",
                "get_snapshot",
                "get_frame",
                "get_config",
                "send_command",
                "save_replay",
            }
            if not expected.issubset(names):
                raise AssertionError(f"工具缺失: {expected - names}")

            status_data = _tool_json(_call_tool(url, "get_status"))
            if status_data["control_owner"] != "Patrol" or status_data["map_id"] != 104040000:
                raise AssertionError(f"get_status 数据错误: {status_data}")
            if status_data["world"]["wx"] != 1000.0:
                raise AssertionError(f"世界坐标未透传: {status_data['world']}")
            if not status_data["mcp"]["started"]:
                raise AssertionError("get_status 未报告 MCP 自身状态")

            logs = _tool_json(_call_tool(url, "get_logs", {"after_seq": 0, "limit": 50}))
            if not any(item["message"] == "hello mcp" for item in logs["entries"]):
                raise AssertionError(f"日志未读出: {logs}")

            diag = _tool_json(_call_tool(url, "get_diagnostics"))
            if diag["runtime"]["errors"]["brain"] != "" or diag["engine"]["available"] is not True:
                raise AssertionError(f"诊断数据不完整: {diag}")

            snap = _tool_json(_call_tool(url, "get_snapshot", {}))
            if snap.get("available") is not True or "detections" in snap:
                raise AssertionError(f"快照默认裁剪错误: {snap}")
            snap_full = _tool_json(
                _call_tool(url, "get_snapshot", {"include_detections": True})
            )
            if "detections" not in snap_full:
                raise AssertionError("include_detections 未生效")

            frame = _call_tool(url, "get_frame", {"max_width": 320})
            if frame["isError"] or frame["content"][0]["type"] != "image":
                raise AssertionError(f"画面未返回图片: {frame}")
            raw = base64.b64decode(frame["content"][0]["data"])
            if not raw.startswith(b"\x89PNG"):
                raise AssertionError("画面不是 PNG")

            config = _tool_json(_call_tool(url, "get_config", {"name": "physics_profile"}))
            if config["content"]["walk_speed"] != 125:
                raise AssertionError(f"配置读取错误: {config}")

            sent = _tool_json(_call_tool(url, "send_command", {"kind": "resume"}))
            if not sent["accepted"] or runtime.command_inbox.items[-1][0] != "resume":
                raise AssertionError("resume 指令未进入 CommandInbox")
            rejected = _call_tool(url, "send_command", {"kind": "start_calibration"})
            if not rejected["isError"]:
                raise AssertionError("非白名单指令必须被拒绝")
            bad_keys = _call_tool(
                url, "send_command", {"kind": "test_keys", "payload": {"keys": ["quote"]}}
            )
            if not bad_keys["isError"]:
                raise AssertionError("不支持的键位必须被拒绝")
            good_keys = _tool_json(
                _call_tool(
                    url,
                    "send_command",
                    {"kind": "test_keys", "payload": {"keys": ["right"], "hold_sec": 9}},
                )
            )
            if good_keys["payload"]["hold_sec"] != 0.5:
                raise AssertionError(f"hold_sec 未夹紧: {good_keys}")

            replay = _tool_json(_call_tool(url, "save_replay", {"tag": "selftest"}))
            if not Path(replay["path"]).exists():
                raise AssertionError(f"回放未落盘: {replay}")

            status_code, body = _post(
                url, {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
            if status_code != 202 or body is not None:
                raise AssertionError(f"通知应返回 202 空响应: {status_code} {body}")

            health_status, health = _get(f"http://127.0.0.1:{server.port}/health")
            if health_status != 200 or health.get("ok") is not True:
                raise AssertionError(f"health 异常: {health}")

            bridged = forward_line(
                json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
                port=server.port,
            )
            if not isinstance(bridged, dict) or bridged.get("id") != 7:
                raise AssertionError(f"stdio 代理转发失败: {bridged}")

            profile = load_mcp_profile(root / "missing_mcp_profile.json")
            if not profile["enabled"] or profile["host"] != "127.0.0.1":
                raise AssertionError(f"MCP 默认配置不安全: {profile}")
        finally:
            server.stop()
            bus.close()
    return (
        "initialize/tools/日志/诊断/快照/PNG/配置/指令白名单/回放/通知/health/stdio 代理全部通过"
    )


_TESTS = (("mcp_roundtrip", mcp_roundtrip),)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCP 诊断服务自检")
    parser.add_argument("--only", choices=[name for name, _ in _TESTS], default=None)
    args = parser.parse_args(argv)
    failed = 0
    for name, test in _TESTS:
        if args.only and args.only != name:
            continue
        try:
            detail = test()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            import traceback

            traceback.print_exc()
        else:
            print(f"[PASS] {name}: {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
