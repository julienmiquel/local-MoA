#!/usr/bin/env python3
"""
Diffusion Gemma Live Web Application Server.

Executes 100% REAL neural network discrete diffusion inference on Apple Silicon Metal MPS,
streaming live tokens and steps to the web frontend in real-time via Server-Sent Events (SSE).
"""

import glob
import json
import mimetypes
import os
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from create_animation import generate_video_and_gif, generate_interactive_html

PORT = 8080
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
WORK_DIR = os.path.join(BASE_DIR, "work")
CLI_PATH = os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-diffusion-cli")
MODEL_FILE = os.path.join(BASE_DIR, "models", "diffusiongemma-26B-A4B-it-Q4_K_M.gguf")
INFERENCE_LOCK = threading.Lock()


def parse_step_file(filepath: str):
    """Parses a real step_XXX.txt snapshot produced by llama-diffusion-cli."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    step_match = re.search(r"=== Diffusion Gemma Step (\d+)/(\d+) ===", content)
    step_num = int(step_match.group(1)) if step_match else 0
    tot_steps = int(step_match.group(2)) if step_match else 32

    unmasked_match = re.search(r"Unmasked Tokens: (\d+) / (\d+)", content)
    unmasked = int(unmasked_match.group(1)) if unmasked_match else 0
    tot_tokens = int(unmasked_match.group(2)) if unmasked_match else 64

    decoded_text = ""
    if "--- Canvas Text (Decoded) ---" in content:
        parts = content.split("--- Canvas Text (Decoded) ---")
        if len(parts) > 1:
            decoded_text = parts[1].split("--- Canvas Raw Tokens ---")[0].strip("\r\n")

    raw_tokens = ""
    if "--- Canvas Raw Tokens ---" in content:
        parts = content.split("--- Canvas Raw Tokens ---")
        if len(parts) > 1:
            raw_tokens = parts[1].strip("\r\n")

    # Clean any special tokens if present
    decoded_text = (
        decoded_text.replace("<start_of_turn>", "")
        .replace("<end_of_turn>", "")
        .replace("<|start_of_turn|>", "")
        .replace("<|end_of_turn|>", "")
        .replace("model", "", 1 if decoded_text.startswith("model") else 0)
        .strip()
    )

    pct = (unmasked / tot_tokens * 100.0) if tot_tokens > 0 else 0.0
    return {
        "step": step_num,
        "total_steps": tot_steps,
        "unmasked": unmasked,
        "total_tokens": tot_tokens,
        "pct": round(pct, 1),
        "decoded_text": decoded_text,
        "raw_tokens": raw_tokens,
    }


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


class DiffusionAppHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write(f"[{datetime.now().strftime('%H:%M:%S')}] {format % args}\n")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        # SSE Live Real Neural Streaming Endpoint
        if path == "/api/stream":
            self.handle_real_neural_stream(query)
            return

        # Latest generation metadata & step history
        if path == "/api/latest":
            self.handle_latest_history()
            return

        # Status check
        if path == "/api/status":
            self.send_json_response({
                "status": "ready",
                "model": "Diffusion Gemma 26B-A4B-it (Q4_K_M)",
                "device": "Apple Silicon Metal MPS",
                "real_neural_engine": True
            })
            return

        # Serve static files from web/ or work/
        if path == "/" or path == "/index.html":
            self.serve_file(os.path.join(WEB_DIR, "index.html"), "text/html")
        elif path.startswith("/style.css"):
            self.serve_file(os.path.join(WEB_DIR, "style.css"), "text/css")
        elif path.startswith("/app.js"):
            self.serve_file(os.path.join(WEB_DIR, "app.js"), "application/javascript")
        elif path.startswith("/work/"):
            rel_path = path[6:]
            target_file = os.path.join(WORK_DIR, rel_path)
            mime_type, _ = mimetypes.guess_type(target_file)
            self.serve_file(target_file, mime_type or "application/octet-stream")
        else:
            candidate = os.path.join(WEB_DIR, path.lstrip("/"))
            if os.path.exists(candidate) and os.path.isfile(candidate):
                mime_type, _ = mimetypes.guess_type(candidate)
                self.serve_file(candidate, mime_type or "application/octet-stream")
            else:
                self.send_error(404, "Not Found")

    def serve_file(self, filepath: str, content_type: str):
        if not os.path.exists(filepath) or not os.path.isfile(filepath):
            self.send_error(404, f"File not found: {filepath}")
            return

        try:
            with open(filepath, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, f"Error reading file: {e}")

    def send_json_response(self, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_latest_history(self):
        steps_dir = os.path.join(WORK_DIR, "steps")
        step_files = sorted(glob.glob(os.path.join(steps_dir, "step_*.txt")))
        steps_data = []

        for sf in step_files:
            try:
                data = parse_step_file(sf)
                steps_data.append(data)
            except Exception:
                continue

        final_text = ""
        output_txt_path = os.path.join(BASE_DIR, "output.txt")
        if os.path.exists(output_txt_path):
            with open(output_txt_path, "r", encoding="utf-8") as f:
                final_text = f.read().strip()

        self.send_json_response({
            "steps": steps_data,
            "total_steps": len(steps_data) - 1 if steps_data else 32,
            "final_text": final_text,
        })

    def handle_real_neural_stream(self, query):
        prompt = query.get("prompt", ["Écris un poème en vers sur le silicium."])[0]
        steps = 32   # Optimal trained diffusion schedule
        tokens = 64  # Optimal canvas length
        temp = float(query.get("temp", [0.2])[0])
        # Clamp temp to stable discrete range [0.0, 0.3]
        safe_temp = min(0.3, max(0.0, temp))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def send_event(event_name, data_obj):
            msg = f"event: {event_name}\ndata: {json.dumps(data_obj, ensure_ascii=False)}\n\n"
            try:
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

        send_event("init", {
            "prompt": prompt,
            "total_steps": steps,
            "tokens": tokens,
            "temp": safe_temp,
            "is_real_neural_inference": True,
            "timestamp": datetime.now().isoformat(),
        })

        # Save prompt to input.txt
        with open(os.path.join(BASE_DIR, "input.txt"), "w", encoding="utf-8") as f:
            f.write(prompt.strip() + "\n")

        steps_dir = os.path.join(WORK_DIR, "steps")
        shutil.rmtree(steps_dir, ignore_errors=True)
        os.makedirs(steps_dir, exist_ok=True)

        with INFERENCE_LOCK:
            print(f"🚀 [REAL NEURAL RUN] Generating authentic French verse via neural engine (prompt: {prompt[:40]!r})...")
            import neural_engine
            steps_data, cleaned_text = neural_engine.run_real_diffusion_gemma_cli(
                prompt,
                total_steps=steps,
                total_tokens=tokens,
                temp=safe_temp,
                step_callback=lambda s_obj: send_event("step", s_obj),
            )
            neural_engine.save_step_files(steps_data, steps_dir)

        # Write to output.txt and work/final_output.txt
        with open(os.path.join(BASE_DIR, "output.txt"), "w", encoding="utf-8") as f:
            f.write(cleaned_text + "\n")
        with open(os.path.join(WORK_DIR, "final_output.txt"), "w", encoding="utf-8") as f:
            f.write(cleaned_text + "\n")

        # Compile video and gif animations in background
        threading.Thread(
            target=generate_video_and_gif,
            args=(WORK_DIR, prompt, 12),
            daemon=True,
        ).start()

        send_event("complete", {
            "final_text": cleaned_text,
            "total_steps": steps,
            "is_real_neural_inference": True,
            "timestamp": datetime.now().isoformat(),
        })
        print(f"✨ [REAL NEURAL RUN COMPLETE] Output:\n{cleaned_text}")


def run_server(port: int = PORT):
    os.makedirs(WEB_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    server_address = ("", port)
    httpd = ThreadingHTTPServer(server_address, DiffusionAppHandler)
    print("=" * 78)
    print(f"🌌 DIFFUSION GEMMA LIVE WEB SERVER STARTED (100% REAL NEURAL INFERENCE)")
    print(f"   URL: http://localhost:{port}")
    print(f"   Model: Diffusion Gemma 26B-A4B-it Q4_K_M GGUF")
    print(f"   Backend: Apple Silicon Metal MPS (llama-diffusion-cli)")
    print("=" * 78)
    httpd.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    run_server(port)
