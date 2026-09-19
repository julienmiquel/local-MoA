#!/usr/bin/env python3
"""
Universal A2A Protocol Web Studio & Proxy Server.
-------------------------------------------------
Provides a modern graphical interface to discover, inspect, and query `_version/v1`
(`http://127.0.0.1:8000`) or ANY other A2A-compliant agent server on the network.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socketserver
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Any, Dict

UI_ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(UI_ROOT, "static")
DEFAULT_UI_PORT = int(os.environ.get("A2A_UI_PORT", "8090"))
DEFAULT_UI_HOST = os.environ.get("A2A_UI_HOST", "127.0.0.1")


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class A2AStudioHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[A2A-UI] {fmt % args}\n")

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
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/api/proxy/discover":
            target = (query.get("target", ["http://127.0.0.1:8000"])[0]).rstrip("/")
            self.handle_proxy_discover(target)
            return

        if path == "/api/status":
            self.send_json({
                "status": "ok",
                "ui_service": "Universal A2A Web Studio",
                "default_a2a_target": "http://127.0.0.1:8000",
            })
            return

        # Serve static UI files
        if path in ("/", "/index.html"):
            self.serve_static_file("index.html", "text/html; charset=utf-8")
        elif path == "/style.css":
            self.serve_static_file("style.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self.serve_static_file("app.js", "application/javascript; charset=utf-8")
        else:
            rel = path.lstrip("/")
            candidate = os.path.join(STATIC_DIR, rel)
            if os.path.exists(candidate) and os.path.isfile(candidate):
                mtype, _ = mimetypes.guess_type(candidate)
                self.serve_static_file(rel, mtype or "application/octet-stream")
            else:
                self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/proxy/rpc":
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                body = json.loads(raw_body)
            except Exception as e:
                self.send_json({"ok": False, "error": f"Invalid JSON body: {e}"}, status=400)
                return
            self.handle_proxy_rpc(body)
            return

        self.send_error(404, "Not Found")

    def serve_static_file(self, rel_path: str, content_type: str) -> None:
        full_path = os.path.join(STATIC_DIR, rel_path)
        if not os.path.exists(full_path):
            self.send_error(404, f"File not found: {rel_path}")
            return
        with open(full_path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def handle_proxy_discover(self, target: str) -> None:
        """Discovers any A2A server via /.well-known/agent.json, /.well-known/agent-card.json, or JSON-RPC."""
        t0 = time.perf_counter()
        card_data = None
        card_source = None
        last_err = None

        discovery_paths = [
            "/.well-known/agent.json",
            "/.well-known/agent-card.json",
        ]

        for dpath in discovery_paths:
            url = f"{target}{dpath}"
            try:
                req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    card_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    card_source = url
                    break
            except Exception as e:
                last_err = str(e)

        # Fallback: try JSON-RPC agent/card method
        if card_data is None:
            try:
                rpc_payload = json.dumps({
                    "jsonrpc": "2.0",
                    "id": "discover_1",
                    "method": "agent/card",
                    "params": {},
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{target}/",
                    data=rpc_payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    rpc_resp = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if "result" in rpc_resp and isinstance(rpc_resp["result"], dict):
                        card_data = rpc_resp["result"]
                        card_source = f"{target}/ (JSON-RPC agent/card)"
            except Exception as e:
                last_err = str(e)

        # Optional health probe
        health_data = None
        try:
            with urllib.request.urlopen(f"{target}/health", timeout=2.0) as hresp:
                health_data = json.loads(hresp.read().decode("utf-8", errors="replace"))
        except Exception:
            health_data = None

        ping_ms = round((time.perf_counter() - t0) * 1000, 1)

        if card_data is not None:
            self.send_json({
                "ok": True,
                "target": target,
                "discovery_url": card_source,
                "ping_ms": ping_ms,
                "agent_card": card_data,
                "health": health_data,
            })
        else:
            self.send_json({
                "ok": False,
                "target": target,
                "ping_ms": ping_ms,
                "error": f"Unable to discover A2A AgentCard at {target} ({last_err})",
            })

    def handle_proxy_rpc(self, body: Dict[str, Any]) -> None:
        """Forwards a JSON-RPC 2.0 request to any target A2A server."""
        target = str(body.get("target", "http://127.0.0.1:8000")).rstrip("/")
        payload = body.get("payload", {})
        rpc_endpoint = f"{target}/"

        raw_req = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            rpc_endpoint,
            data=raw_req,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                raw_resp = resp.read().decode("utf-8", errors="replace")
                roundtrip_ms = round((time.perf_counter() - t0) * 1000, 1)
                parsed_resp = json.loads(raw_resp)
                self.send_json({
                    "ok": True,
                    "target": target,
                    "roundtrip_ms": roundtrip_ms,
                    "rpc_response": parsed_resp,
                })
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="replace")
            self.send_json({
                "ok": False,
                "target": target,
                "error": f"HTTP {he.code}: {err_body[:300]}",
            })
        except Exception as e:
            self.send_json({
                "ok": False,
                "target": target,
                "error": f"Connection to {target} failed: {e}",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal A2A Web Studio Server")
    parser.add_argument("--host", default=DEFAULT_UI_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_UI_PORT, help="Bind port (default: 8090)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), A2AStudioHandler)
    print(f"🎨 [A2A Web Studio] Interface graphique prête sur http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur A2A Web Studio.")
        server.server_close()


if __name__ == "__main__":
    main()
