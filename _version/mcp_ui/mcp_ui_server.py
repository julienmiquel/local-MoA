#!/usr/bin/env python3
"""
Universal Multi-MCP Explorer UI & Bridge Server (`_version/mcp_ui`).
--------------------------------------------------------------------
Provides a clean web interface to manage and query a list of MCP servers
(supporting both Streamable HTTP JSON-RPC 2.0 MCP URLs and Stdio MCP commands).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socketserver
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Any, Dict, List

MCP_UI_ROOT = os.path.dirname(os.path.abspath(__file__))
V1_ROOT = os.path.abspath(os.path.join(MCP_UI_ROOT, "..", "v1"))
WORKSPACE_ROOT = os.path.abspath(os.path.join(MCP_UI_ROOT, "..", ".."))
STATIC_DIR = os.path.join(MCP_UI_ROOT, "static")

DEFAULT_PORT = int(os.environ.get("MCP_UI_PORT", "8091"))
DEFAULT_HOST = os.environ.get("MCP_UI_HOST", "127.0.0.1")

# Default pre-configured list of MCP servers
DEFAULT_MCP_SERVERS: List[Dict[str, Any]] = [
    {
        "id": "v1_mcp_http",
        "name": "_version/v1 — Google ADK Supreme MoA (HTTP MCP)",
        "transport": "http",
        "endpoint": "http://127.0.0.1:8005/mcp",
        "description": "Serveur MCP HTTP JSON-RPC 2.0 autonome du livrable _version/v1",
    },
    {
        "id": "v1_mcp_stdio",
        "name": "_version/v1 — Google ADK Supreme MoA (Stdio MCP)",
        "transport": "stdio",
        "endpoint": os.path.join(V1_ROOT, "run_mcp.sh") + " --stdio",
        "description": "Serveur MCP Stdio du livrable _version/v1 (sans démon requis)",
    },
    {
        "id": "workspace_mcp_stdio",
        "name": "Workspace Hub — Google ADK Multi-Node (Stdio MCP)",
        "transport": "stdio",
        "endpoint": os.path.join(WORKSPACE_ROOT, "server_mcp.py"),
        "description": "Serveur MCP Multi-Nœuds local_llm_adk (server_mcp.py)",
    },
]


def call_http_mcp(endpoint: str, rpc_payload: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    """Sends a JSON-RPC 2.0 request to an HTTP MCP server."""
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(rpc_payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def call_stdio_mcp(command_str: str, rpc_payload: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    """
    Executes an MCP JSON-RPC handshake (`initialize` -> `notifications/initialized` -> target `method`)
    over a Stdio MCP subprocess and returns the target method's JSON-RPC response.
    """
    init_req = {
        "jsonrpc": "2.0",
        "id": "init_0",
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "multi-mcp-ui-bridge", "version": "1.0.0"},
        },
    }
    init_notif = {
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
        "params": {},
    }

    target_id = rpc_payload.get("id", "req_1")
    rpc_payload["id"] = target_id

    stdin_lines = (
        json.dumps(init_req, ensure_ascii=False)
        + "\n"
        + json.dumps(init_notif, ensure_ascii=False)
        + "\n"
        + json.dumps(rpc_payload, ensure_ascii=False)
        + "\n"
    )

    proc = subprocess.Popen(
        command_str,
        shell=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=WORKSPACE_ROOT,
    )
    try:
        stdout_data, stderr_data = proc.communicate(input=stdin_lines, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise TimeoutError(f"Stdio MCP command timed out after {timeout}s")

    responses: List[Dict[str, Any]] = []
    for line in stdout_data.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if "jsonrpc" in obj:
                    responses.append(obj)
            except Exception:
                continue

    for r in responses:
        if r.get("id") == target_id:
            return r

    if responses:
        return responses[-1]

    raise RuntimeError(f"No JSON-RPC response from stdio MCP ({command_str}). Stderr: {stderr_data[:300]}")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class MultiMCPStudioHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[MCP-UI] {fmt % args}\n")

    def send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/mcp/defaults":
            self.send_json({"ok": True, "servers": DEFAULT_MCP_SERVERS})
            return

        if path in ("/", "/index.html"):
            self.serve_static("index.html", "text/html; charset=utf-8")
        elif path == "/style.css":
            self.serve_static("style.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self.serve_static("app.js", "application/javascript; charset=utf-8")
        else:
            self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            body = json.loads(raw_body)
        except Exception as e:
            self.send_json({"ok": False, "error": f"Invalid JSON: {e}"}, status=400)
            return

        if parsed.path == "/api/mcp/inspect":
            self.handle_mcp_inspect(body)
            return

        if parsed.path == "/api/mcp/rpc":
            self.handle_mcp_rpc(body)
            return

        self.send_error(404, "Not Found")

    def serve_static(self, rel_path: str, content_type: str) -> None:
        full_path = os.path.join(STATIC_DIR, rel_path)
        if not os.path.exists(full_path):
            self.send_error(404, "Not Found")
            return
        with open(full_path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def handle_mcp_inspect(self, body: Dict[str, Any]) -> None:
        """Discovers serverInfo, tools, resources, and prompts from an HTTP or Stdio MCP server."""
        transport = body.get("transport", "http")
        endpoint = str(body.get("endpoint", "")).strip()
        t0 = time.perf_counter()

        try:
            if transport == "http":
                # Auto-fallback to v1 stdio if HTTP daemon on :8005 isn't started yet
                try:
                    init_res = call_http_mcp(
                        endpoint,
                        {"jsonrpc": "2.0", "id": "1", "method": "initialize", "params": {}},
                        timeout=3.0,
                    )
                    tools_res = call_http_mcp(
                        endpoint,
                        {"jsonrpc": "2.0", "id": "2", "method": "tools/list", "params": {}},
                        timeout=3.0,
                    )
                    res_res = call_http_mcp(
                        endpoint,
                        {"jsonrpc": "2.0", "id": "3", "method": "resources/list", "params": {}},
                        timeout=3.0,
                    )
                    prompts_res = call_http_mcp(
                        endpoint,
                        {"jsonrpc": "2.0", "id": "4", "method": "prompts/list", "params": {}},
                        timeout=3.0,
                    )
                except Exception:
                    if "8005" in endpoint:
                        # Seamlessly inspect via v1 stdio fallback if HTTP port 8005 is not running
                        stdio_cmd = os.path.join(V1_ROOT, "run_mcp.sh") + " --stdio"
                        init_res = call_stdio_mcp(
                            stdio_cmd, {"jsonrpc": "2.0", "id": "1", "method": "initialize", "params": {}}
                        )
                        tools_res = call_stdio_mcp(
                            stdio_cmd, {"jsonrpc": "2.0", "id": "2", "method": "tools/list", "params": {}}
                        )
                        res_res = call_stdio_mcp(
                            stdio_cmd, {"jsonrpc": "2.0", "id": "3", "method": "resources/list", "params": {}}
                        )
                        prompts_res = {"result": {"prompts": []}}
                    else:
                        raise
            else:
                init_res = call_stdio_mcp(
                    endpoint, {"jsonrpc": "2.0", "id": "1", "method": "initialize", "params": {}}
                )
                tools_res = call_stdio_mcp(
                    endpoint, {"jsonrpc": "2.0", "id": "2", "method": "tools/list", "params": {}}
                )
                res_res = call_stdio_mcp(
                    endpoint, {"jsonrpc": "2.0", "id": "3", "method": "resources/list", "params": {}}
                )
                prompts_res = {"result": {"prompts": []}}

            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.send_json({
                "ok": True,
                "ping_ms": dur_ms,
                "serverInfo": (init_res.get("result") or {}).get("serverInfo", {}),
                "protocolVersion": (init_res.get("result") or {}).get("protocolVersion", "2024-11-05"),
                "tools": (tools_res.get("result") or {}).get("tools", []),
                "resources": (res_res.get("result") or {}).get("resources", []),
                "prompts": (prompts_res.get("result") or {}).get("prompts", []),
            })
        except Exception as e:
            self.send_json({"ok": False, "error": str(e)})

    def handle_mcp_rpc(self, body: Dict[str, Any]) -> None:
        """Executes a JSON-RPC 2.0 request (`tools/call`, `resources/read`, etc.) on the chosen MCP server."""
        transport = body.get("transport", "http")
        endpoint = str(body.get("endpoint", "")).strip()
        payload = body.get("payload") or {}
        t0 = time.perf_counter()

        try:
            if transport == "http":
                try:
                    rpc_resp = call_http_mcp(endpoint, payload, timeout=180.0)
                except Exception:
                    if "8005" in endpoint:
                        stdio_cmd = os.path.join(V1_ROOT, "run_mcp.sh") + " --stdio"
                        rpc_resp = call_stdio_mcp(stdio_cmd, payload, timeout=180.0)
                    else:
                        raise
            else:
                rpc_resp = call_stdio_mcp(endpoint, payload, timeout=180.0)

            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.send_json({
                "ok": True,
                "roundtrip_ms": dur_ms,
                "rpc_response": rpc_resp,
            })
        except Exception as e:
            self.send_json({"ok": False, "error": str(e)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal Multi-MCP Explorer UI Server")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8091)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), MultiMCPStudioHandler)
    print(f"🧰 [Multi-MCP Explorer UI] Interface prête sur http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
