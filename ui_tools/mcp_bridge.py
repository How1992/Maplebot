"""stdio ↔ Maplebot MCP HTTP 代理（零依赖）。

用途：只支持 command/stdio 的 MCP 客户端（如桌面 AI 客户端）通过本进程，
把 stdin 的每一行 JSON-RPC 原样转发到运行中 Maplebot 的 ``/mcp``，再把响应写回 stdout。

约束：stdout 只允许协议数据；连接失败等诊断信息一律写 stderr。

启动示例（MCP 客户端配置）：
    command = P:\\trae\\Maplebot\\.venv\\Scripts\\python.exe
    args    = -m ui_tools.mcp_bridge --port 8765
    cwd     = P:\\trae\\Maplebot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_TIMEOUT = 60.0


def forward_message(
    message,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    token: str = "",
    timeout: float = DEFAULT_TIMEOUT,
) -> dict | list | None:
    """把一条 JSON-RPC 消息转发到 HTTP 服务；通知（202 空响应）返回 None。"""
    url = f"http://{host}:{int(port)}/mcp"
    data = json.dumps(message, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json, text/event-stream",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    # 桌面环境常见系统代理：显式禁用，否则 127.0.0.1 也可能被代理劫持。
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=max(1.0, float(timeout))) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        if body:
            try:
                return json.loads(body.decode("utf-8"))
            except ValueError:
                pass
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}") from exc
    if not body:
        return None
    return json.loads(body.decode("utf-8"))


def forward_line(
    line: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    token: str = "",
    timeout: float = DEFAULT_TIMEOUT,
) -> dict | list | None:
    return forward_message(
        json.loads(line), host=host, port=port, token=token, timeout=timeout
    )


def _error_for(message, exc: Exception) -> dict | None:
    """请求（带 id）必须回错误；通知没有 id，不回。"""
    if isinstance(message, dict) and message.get("id") is not None:
        return {
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {
                "code": -32603,
                "message": f"Maplebot MCP 服务不可达: {type(exc).__name__}: {exc}",
            },
        }
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="stdio ↔ Maplebot MCP 代理")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--token", default=os.environ.get("MAPLEBOT_MCP_TOKEN", ""))
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    args = parser.parse_args(argv)

    # Windows 控制台默认编码不是 UTF-8，直接按字节读写，避免中文工具参数乱码。
    stdin = getattr(sys.stdin, "buffer", sys.stdin)
    stdout = getattr(sys.stdout, "buffer", sys.stdout)
    for raw in stdin:
        if isinstance(raw, bytes):
            line = raw.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw).strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            error = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
            stdout.write(json.dumps(error, ensure_ascii=False).encode("utf-8") + b"\n")
            stdout.flush()
            continue
        try:
            response = forward_message(
                message,
                host=args.host,
                port=args.port,
                token=args.token,
                timeout=args.timeout,
            )
        except Exception as exc:
            print(f"[mcp-bridge] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            response = _error_for(message, exc)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
            stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
