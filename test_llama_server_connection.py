#!/usr/bin/env python3
"""
Test & Diagnostic Suite for local/remote llama.cpp / LM Studio / OpenAI-compatible LLM Servers.

Features:
- L3/L4 Network Connectivity (ICMP Ping, TCP Socket handshake)
- SSL/TLS verification with auto-fallback to plaintext HTTP
- Discovery of server endpoints (/health, /props, /slots, /v1/models)
- Inference testing (/v1/chat/completions, /completion, streaming, TTFT, tokens/sec)
- Port scanner for common LLM server ports
- Continuous watch mode with auto-retry
"""

import argparse
import json
import os
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


def print_status(icon: str, message: str, color: str = Colors.CYAN):
    print(f" {color}{icon}{Colors.ENDC} {message}")


def print_header(title: str):
    print(f"\n{Colors.BOLD}{Colors.HEADER}=== {title} ==={Colors.ENDC}")


class LlamaServerDiagnostic:
    def __init__(
        self,
        base_url: str,
        timeout: float = 5.0,
        insecure: bool = True,
        auto_fallback: bool = True,
    ):
        self.raw_url = base_url.strip()
        parsed = urllib.parse.urlparse(self.raw_url)
        self.scheme = parsed.scheme if parsed.scheme else "http"
        self.host = parsed.hostname if parsed.hostname else "127.0.0.1"
        self.port = parsed.port if parsed.port else (443 if self.scheme == "https" else 80)
        self.path = parsed.path.rstrip("/")
        self.timeout = timeout
        self.insecure = insecure
        self.auto_fallback = auto_fallback
        self.active_base_url = f"{self.scheme}://{self.host}:{self.port}"
        self.detected_models: List[str] = []
        self.server_type: str = "unknown"

    def test_ping(self) -> Tuple[bool, float, str]:
        """Test ICMP ping to the host."""
        try:
            cmd = ["ping", "-c", "2", "-W", "1000", self.host]
            t0 = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0)
            latency_ms = (time.time() - t0) * 500  # avg estimate
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if "round-trip" in line or "rtt" in line:
                        parts = line.split("=")[-1].strip().split("/")
                        if len(parts) >= 2:
                            try:
                                latency_ms = float(parts[1])
                            except ValueError:
                                pass
                return True, latency_ms, f"Host {self.host} is reachable ({latency_ms:.1f}ms RTT)"
            else:
                return False, 0.0, f"Host {self.host} is not responding to ICMP ping"
        except Exception as e:
            return False, 0.0, f"Ping error: {e}"

    def test_tcp_socket(self, host: Optional[str] = None, port: Optional[int] = None) -> Tuple[bool, float, str]:
        """Test TCP socket connection on host:port."""
        target_host = host or self.host
        target_port = port or self.port
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        t0 = time.perf_counter()
        try:
            err = s.connect_ex((target_host, target_port))
            latency = (time.perf_counter() - t0) * 1000
            if err == 0:
                return True, latency, f"Port {target_port} is OPEN ({latency:.1f}ms handshake)"
            else:
                err_msg = os.strerror(err) if err else "Connection refused"
                return False, latency, f"Port {target_port} is CLOSED / REFUSED (errno {err}: {err_msg})"
        except socket.timeout:
            return False, self.timeout * 1000, f"Port {target_port} connection TIMED OUT (> {self.timeout}s)"
        except Exception as e:
            return False, 0.0, f"Socket error on port {target_port}: {e}"
        finally:
            s.close()

    def _create_ssl_context(self) -> ssl.SSLContext:
        """Create SSL context handling self-signed certs if insecure."""
        if self.insecure:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            return ctx
        return ssl.create_default_context()

    def http_request(
        self,
        endpoint: str,
        method: str = "GET",
        data: Optional[Dict[str, Any]] = None,
        base_url_override: Optional[str] = None,
        timeout_override: Optional[float] = None,
    ) -> Tuple[int, Optional[Any], str]:
        """Execute HTTP/HTTPS request with error reporting."""
        base = base_url_override or self.active_base_url
        url = f"{base.rstrip('/')}/{endpoint.lstrip('/')}"
        headers = {"User-Agent": "local-llm-diagnostic/1.0"}
        body_bytes = None
        if data is not None:
            headers["Content-Type"] = "application/json"
            body_bytes = json.dumps(data).encode("utf-8")

        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        ctx = self._create_ssl_context() if url.startswith("https://") else None
        timeout = timeout_override or self.timeout

        try:
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as response:
                status_code = response.getcode()
                raw_content = response.read().decode("utf-8", errors="replace")
                try:
                    json_data = json.loads(raw_content)
                    return status_code, json_data, "OK"
                except json.JSONDecodeError:
                    return status_code, raw_content, "OK (Non-JSON response)"
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            try:
                err_json = json.loads(err_body)
                return e.code, err_json, f"HTTP Error {e.code}: {e.reason}"
            except Exception:
                return e.code, err_body, f"HTTP Error {e.code}: {e.reason}"
        except urllib.error.URLError as e:
            return 0, None, f"URL Error: {e.reason}"
        except socket.timeout:
            return 0, None, f"Request timed out (> {timeout}s)"
        except Exception as e:
            return 0, None, f"Request exception: {e}"

    def check_protocol_and_fallback(self) -> Tuple[bool, str]:
        """Verify scheme (HTTPS vs HTTP) and automatically fall back if needed."""
        print_status("🔍", f"Probing {self.active_base_url} ...")
        code, data, msg = self.http_request("/health")
        if code in (200, 404, 400):
            print_status("✓", f"Connected successfully via {self.scheme.upper()} (Status {code})", Colors.GREEN)
            return True, self.active_base_url

        # If HTTPS failed, try HTTP
        if self.scheme == "https" and self.auto_fallback:
            fallback_url = f"http://{self.host}:{self.port}"
            print_status("⚠️", f"HTTPS request failed ({msg}). Testing HTTP fallback ({fallback_url}) ...", Colors.WARNING)
            fb_code, fb_data, fb_msg = self.http_request("/health", base_url_override=fallback_url)
            if fb_code in (200, 404, 400) or (fb_code == 0 and "timed out" not in fb_msg and "refused" not in fb_msg):
                print_status("✓", f"Fallback to HTTP succeeded! Using: {fallback_url}", Colors.GREEN)
                self.scheme = "http"
                self.active_base_url = fallback_url
                return True, fallback_url

        # Check root endpoint '/'
        code_root, _, msg_root = self.http_request("/")
        if code_root in (200, 301, 302, 404):
            print_status("✓", f"Root endpoint '/' reachable (Status {code_root})", Colors.GREEN)
            return True, self.active_base_url

        return False, msg

    def discover_endpoints(self) -> Dict[str, Any]:
        """Probe standard endpoints to identify llama.cpp / LM Studio configuration."""
        results = {}

        # 1. /health
        code, data, msg = self.http_request("/health")
        results["health"] = {"status_code": code, "data": data, "message": msg}
        if code == 200:
            print_status("✓", f"Endpoint /health : 200 OK -> {data}", Colors.GREEN)
        else:
            print_status("ℹ️", f"Endpoint /health : {code} ({msg})", Colors.CYAN)

        # 2. /props (llama.cpp server properties)
        code, data, msg = self.http_request("/props")
        results["props"] = {"status_code": code, "data": data, "message": msg}
        if code == 200 and isinstance(data, dict):
            self.server_type = "llama.cpp-native"
            model_path = data.get("default_generation_settings", {}).get("model", "unknown")
            print_status("✓", f"Endpoint /props (llama.cpp) : Model = {model_path}", Colors.GREEN)

        # 3. /slots (llama.cpp slots)
        code, data, msg = self.http_request("/slots")
        results["slots"] = {"status_code": code, "data": data, "message": msg}
        if code == 200 and isinstance(data, list):
            print_status("✓", f"Endpoint /slots : {len(data)} slot(s) available", Colors.GREEN)

        # 4. /v1/models (OpenAI compatibility)
        code, data, msg = self.http_request("/v1/models")
        results["models"] = {"status_code": code, "data": data, "message": msg}
        if code == 200 and isinstance(data, dict) and "data" in data:
            models_list = [m.get("id", "unnamed") for m in data.get("data", [])]
            self.detected_models = models_list
            print_status("✓", f"Endpoint /v1/models : {len(models_list)} model(s) loaded -> {models_list}", Colors.GREEN)
        else:
            print_status("ℹ️", f"Endpoint /v1/models : Status {code} ({msg})", Colors.CYAN)

        return results

    def test_openai_chat_completion(
        self,
        prompt: str = "Réponds en un seul mot: 'Connecté'",
        model: Optional[str] = None,
        stream: bool = False,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Test chat completion via /v1/chat/completions."""
        target_model = model or (self.detected_models[0] if self.detected_models else "local-model")
        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": "You are a helpful test assistant. Be concise."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 64,
            "temperature": 0.1,
            "stream": stream,
        }

        print_status("🚀", f"Testing /v1/chat/completions (model='{target_model}', stream={stream}) ...")
        t0 = time.perf_counter()

        if not stream:
            code, data, msg = self.http_request("/v1/chat/completions", method="POST", data=payload, timeout_override=30.0)
            elapsed = time.perf_counter() - t0
            if code == 200 and isinstance(data, dict):
                try:
                    content = data["choices"][0]["message"]["content"]
                    usage = data.get("usage", {})
                    completion_tokens = usage.get("completion_tokens", len(content.split()))
                    speed = (completion_tokens / elapsed) if elapsed > 0 else 0
                    metrics = {
                        "elapsed_seconds": elapsed,
                        "completion_tokens": completion_tokens,
                        "tokens_per_second": speed,
                        "usage": usage,
                    }
                    print_status("✓", f"Chat Response ({elapsed:.2f}s, {speed:.1f} tok/s): \"{content.strip()}\"", Colors.GREEN)
                    return True, content, metrics
                except (KeyError, IndexError) as e:
                    return False, f"Malformed response: {data} ({e})", {"elapsed": elapsed}
            else:
                return False, f"Inference failed (Code {code}: {msg}) Data: {data}", {"elapsed": elapsed}
        else:
            # Streaming test
            url = f"{self.active_base_url.rstrip('/')}/v1/chat/completions"
            headers = {"User-Agent": "local-llm-diagnostic/1.0", "Content-Type": "application/json"}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            ctx = self._create_ssl_context() if url.startswith("https://") else None

            chunks_received = 0
            full_text = []
            ttft = 0.0
            try:
                with urllib.request.urlopen(req, context=ctx, timeout=30.0) as resp:
                    print(f" {Colors.CYAN} Streaming response: {Colors.ENDC}", end="", flush=True)
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                                delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if delta:
                                    if chunks_received == 0:
                                        ttft = (time.perf_counter() - t0) * 1000
                                    chunks_received += 1
                                    full_text.append(delta)
                                    print(delta, end="", flush=True)
                            except json.JSONDecodeError:
                                pass
                    print()
                elapsed = time.perf_counter() - t0
                combined = "".join(full_text)
                speed = (len(combined.split()) / elapsed) if elapsed > 0 else 0
                metrics = {
                    "elapsed_seconds": elapsed,
                    "ttft_ms": ttft,
                    "chunks": chunks_received,
                    "tokens_per_second_approx": speed,
                }
                print_status("✓", f"Stream complete (TTFT: {ttft:.1f}ms, Total: {elapsed:.2f}s)", Colors.GREEN)
                return True, combined, metrics
            except Exception as e:
                print()
                return False, f"Streaming error: {e}", {"elapsed": time.perf_counter() - t0}

    def test_native_llama_completion(self, prompt: str = "Hello llama.cpp") -> Tuple[bool, str]:
        """Test native llama.cpp /completion endpoint."""
        payload = {"prompt": prompt, "n_predict": 16, "temperature": 0.2}
        print_status("🚀", f"Testing native llama.cpp endpoint /completion ...")
        t0 = time.perf_counter()
        code, data, msg = self.http_request("/completion", method="POST", data=payload, timeout_override=15.0)
        elapsed = time.perf_counter() - t0
        if code == 200 and isinstance(data, dict):
            content = data.get("content", "")
            tps = data.get("timings", {}).get("predicted_per_second", 0)
            print_status("✓", f"Native Completion ({elapsed:.2f}s, {tps:.1f} tok/s): \"{content.strip()}\"", Colors.GREEN)
            return True, content
        else:
            print_status("ℹ️", f"Native /completion not supported or error ({code}: {msg})", Colors.CYAN)
            return False, msg

    def scan_ports(self, ports: Optional[List[int]] = None) -> List[int]:
        """Scan common LLM serving ports on the target host."""
        scan_list = ports or [1234, 8080, 11434, 8000, 5000, 8081, 8008, 9000, 3000]
        print_header(f"Port Scan on {self.host} ({len(scan_list)} ports)")
        open_ports = []
        for p in scan_list:
            is_open, lat, desc = self.test_tcp_socket(port=p)
            if is_open:
                print_status("✓", f"Port {p:5d} : OPEN ({lat:.1f}ms)", Colors.GREEN)
                open_ports.append(p)
            else:
                print_status("✗", f"Port {p:5d} : Closed / Refused", Colors.FAIL)
        return open_ports

    def print_troubleshooting_guide(self, reason: str):
        """Print actionable advice for fixing connection issues."""
        print_header("Diagnostic & Troubleshooting Recommendations")
        print(f"{Colors.WARNING}Problem detected:{Colors.ENDC} {reason}\n")
        print(f"{Colors.BOLD}Step 1: Check host binding (--host 0.0.0.0){Colors.ENDC}")
        print("  • By default, llama-server / LM Studio only binds to 127.0.0.1 (local machine only).")
        print("  • llama.cpp CLI: ensure you pass `--host 0.0.0.0 --port 1234`")
        print("  • LM Studio: in Local Server tab, enable 'Serve on Local Network' and ensure CORS is enabled.")
        print()
        print(f"{Colors.BOLD}Step 2: Check protocol (HTTP vs HTTPS){Colors.ENDC}")
        print("  • Unless you passed `--ssl-cert-file` to llama-server, use `http://` instead of `https://`:")
        print(f"    👉 http://{self.host}:{self.port}/")
        print()
        print(f"{Colors.BOLD}Step 3: Check Firewall on {self.host}{Colors.ENDC}")
        print(f"  • macOS: System Settings -> Network -> Firewall (allow incoming for llama-server/LM Studio)")
        print(f"  • Linux: sudo ufw allow {self.port}/tcp")
        print(f"  • Windows: Windows Defender Firewall -> Inbound Rules -> Allow port {self.port}")
        print()
        print(f"{Colors.BOLD}Step 4: Check if a model is loaded in memory{Colors.ENDC}")
        print("  • Ensure a GGUF model is selected and loaded before querying /v1/chat/completions.")


def main():
    parser = argparse.ArgumentParser(description="Test and diagnose llama.cpp / LM Studio server connection.")
    parser.add_argument("--url", default="https://192.168.86.250:1234/", help="Target server URL (default: https://192.168.86.250:1234/)")
    parser.add_argument("--timeout", type=float, default=3.0, help="Socket and HTTP timeout in seconds (default: 3.0)")
    parser.add_argument("--insecure", action="store_true", default=True, help="Allow self-signed SSL certificates")
    parser.add_argument("--no-fallback", action="store_false", dest="auto_fallback", help="Disable auto-fallback from HTTPS to HTTP")
    parser.add_argument("--prompt", default="Test de connexion. Réponds en 5 mots maximum.", help="Prompt for inference test")
    parser.add_argument("--stream", action="store_true", help="Use streaming mode for chat completion test")
    parser.add_argument("--scan", action="store_true", help="Scan common LLM ports on target host")
    parser.add_argument("--watch", action="store_true", help="Retry test every 5s until server becomes available")
    parser.add_argument("--json", action="store_true", help="Output raw JSON diagnostic report")

    args = parser.parse_args()

    diag = LlamaServerDiagnostic(
        base_url=args.url,
        timeout=args.timeout,
        insecure=args.insecure,
        auto_fallback=args.auto_fallback,
    )

    if args.scan:
        open_ports = diag.scan_ports()
        if open_ports:
            print(f"\n{Colors.GREEN}Found open ports:{Colors.ENDC} {open_ports}")
        else:
            print(f"\n{Colors.FAIL}No common LLM ports open on {diag.host}.{Colors.ENDC}")
        return

    iteration = 0
    while True:
        iteration += 1
        if args.watch:
            print_header(f"Watch Mode - Check #{iteration} at {time.strftime('%H:%M:%S')}")

        print_header(f"Target: {args.url}")

        # Step 1: Ping
        print_header("1. Network Reachability (ICMP)")
        ping_ok, ping_lat, ping_msg = diag.test_ping()
        if ping_ok:
            print_status("✓", ping_msg, Colors.GREEN)
        else:
            print_status("✗", ping_msg, Colors.FAIL)

        # Step 2: TCP Socket
        print_header("2. TCP Port Connectivity")
        tcp_ok, tcp_lat, tcp_msg = diag.test_tcp_socket()
        if tcp_ok:
            print_status("✓", tcp_msg, Colors.GREEN)
        else:
            print_status("✗", tcp_msg, Colors.FAIL)
            diag.print_troubleshooting_guide(f"Cannot open TCP connection to {diag.host}:{diag.port}")
            if args.watch:
                time.sleep(5)
                continue
            sys.exit(1)

        # Step 3: Protocol negotiation & HTTP
        print_header("3. Protocol & HTTP Health Check")
        proto_ok, effective_url = diag.check_protocol_and_fallback()
        if not proto_ok:
            print_status("✗", f"Failed to negotiate HTTP/HTTPS communication: {effective_url}", Colors.FAIL)
            diag.print_troubleshooting_guide("TCP port open but HTTP handshake failed.")
            if args.watch:
                time.sleep(5)
                continue
            sys.exit(1)

        # Step 4: Endpoint Discovery
        print_header("4. LLM API Endpoint Discovery")
        endpoints_data = diag.discover_endpoints()

        # Step 5: Inference Test
        print_header("5. Inference & Generation Test")
        chat_ok, chat_resp, metrics = diag.test_openai_chat_completion(
            prompt=args.prompt,
            stream=args.stream,
        )

        # Native completion test
        diag.test_native_llama_completion()

        print_header("Diagnostic Summary")
        if chat_ok:
            print(f"{Colors.BOLD}{Colors.GREEN}✅ SUCCESS: Server at {effective_url} is fully operational!{Colors.ENDC}")
        else:
            print(f"{Colors.WARNING}⚠️ PARTIAL SUCCESS: Server reached, but inference returned an error: {chat_resp}{Colors.ENDC}")

        if not args.watch:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
