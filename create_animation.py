#!/usr/bin/env python3
"""
Diffusion Animation & Video Generator for Diffusion Gemma.

Transforms step snapshots (step_000.txt to step_XXX.txt) into:
1. High-definition MP4 Video (1920x1080, 30fps) with terminal UI & glow effects
2. Animated GIF for quick preview
3. Standalone Interactive HTML5 Web Player with timeline scrub, speed controls, and diff highlights
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from PIL import Image, ImageDraw, ImageFont


def parse_step_file(filepath: str):
    """Parses a step_XXX.txt snapshot file."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    # Extract step number and total steps
    step_match = re.search(r"=== Diffusion Gemma Step (\d+)/(\d+) ===", content)
    step_num = int(step_match.group(1)) if step_match else 0
    total_steps = int(step_match.group(2)) if step_match else 64

    # Extract unmasked count
    unmasked_match = re.search(r"Unmasked Tokens: (\d+) / (\d+)", content)
    unmasked = int(unmasked_match.group(1)) if unmasked_match else 0
    total_tokens = int(unmasked_match.group(2)) if unmasked_match else 140

    # Extract Decoded Canvas
    decoded_text = ""
    if "--- Canvas Text (Decoded) ---" in content:
        parts = content.split("--- Canvas Text (Decoded) ---")
        if len(parts) > 1:
            sub = parts[1].split("--- Canvas Raw Tokens ---")[0]
            decoded_text = sub.strip("\r\n")

    # Extract Raw Tokens
    raw_tokens = ""
    if "--- Canvas Raw Tokens ---" in content:
        parts = content.split("--- Canvas Raw Tokens ---")
        if len(parts) > 1:
            raw_tokens = parts[1].strip("\r\n")

    return {
        "step": step_num,
        "total_steps": total_steps,
        "unmasked": unmasked,
        "total_tokens": total_tokens,
        "pct": (unmasked / total_tokens * 100.0) if total_tokens > 0 else 0.0,
        "decoded_text": decoded_text,
        "raw_tokens": raw_tokens,
        "filepath": filepath,
    }


def load_all_steps(work_dir: str):
    """Loads and sorts all step snapshots from work/steps."""
    steps_dir = os.path.join(work_dir, "steps")
    if not os.path.exists(steps_dir):
        return []

    files = sorted(glob.glob(os.path.join(steps_dir, "step_*.txt")))
    steps_data = [parse_step_file(f) for f in files]
    steps_data.sort(key=lambda x: x["step"])
    return steps_data


def render_step_frame(
    step_info: dict,
    prev_step_info: dict,
    width=1920,
    height=1080,
    prompt_text="Diffusion Gemma Poem Generation",
):
    """Renders a single high-definition video frame for a diffusion step."""
    # Create image with dark radial gradient aesthetic
    img = Image.new("RGBA", (width, height), (13, 17, 23, 255))
    draw = ImageDraw.Draw(img)

    # Background ambient glow circles
    glow_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_overlay)
    glow_draw.ellipse([width - 600, -200, width + 400, 600], fill=(56, 189, 248, 18))  # Cyan glow top right
    glow_draw.ellipse([-200, height - 500, 600, height + 300], fill=(168, 85, 247, 18))  # Purple glow bottom left
    img = Image.alpha_composite(img, glow_overlay)
    draw = ImageDraw.Draw(img)

    # Fonts
    font_path = "/System/Library/Fonts/Menlo.ttc"
    if not os.path.exists(font_path):
        font_path = "/System/Library/Fonts/Monaco.ttf"

    try:
        title_font = ImageFont.truetype(font_path, 34)
        subtitle_font = ImageFont.truetype(font_path, 20)
        body_font = ImageFont.truetype(font_path, 28)
        small_font = ImageFont.truetype(font_path, 18)
        tag_font = ImageFont.truetype(font_path, 16)
    except Exception:
        title_font = subtitle_font = body_font = small_font = tag_font = ImageFont.load_default()

    # --- TOP HEADER BAR ---
    # Header card background
    draw.rounded_rectangle([60, 40, width - 60, 160], radius=16, fill=(22, 27, 34, 230), outline=(48, 54, 61, 255), width=2)

    # Title & Badge
    draw.text((90, 62), "GOOGLE DEEPMIND  •  DIFFUSION GEMMA 26B-A4B MoE", font=title_font, fill=(56, 189, 248, 255))
    draw.text((90, 112), f'PROMPT: "{prompt_text[:75]}..."' if len(prompt_text) > 75 else f'PROMPT: "{prompt_text}"', font=subtitle_font, fill=(139, 148, 158, 255))

    # Hardware chip tag
    tag_x = width - 380
    draw.rounded_rectangle([tag_x, 62, tag_x + 280, 98], radius=8, fill=(30, 41, 59, 255), outline=(56, 189, 248, 180), width=1)
    draw.text((tag_x + 18, 70), "⚡ Apple Silicon Metal MPS", font=tag_font, fill=(56, 189, 248, 255))

    # Architecture tag
    draw.rounded_rectangle([tag_x, 108, tag_x + 280, 142], radius=8, fill=(30, 41, 59, 255), outline=(168, 85, 247, 180), width=1)
    draw.text((tag_x + 18, 116), "🧩 Non-Causal Discrete Diffusion", font=tag_font, fill=(192, 132, 252, 255))

    # --- PROGRESS & METRICS BAR ---
    progress_y = 185
    draw.rounded_rectangle([60, progress_y, width - 60, progress_y + 70], radius=14, fill=(22, 27, 34, 230), outline=(48, 54, 61, 255), width=2)

    step_cur = step_info["step"]
    step_tot = step_info["total_steps"]
    unmasked = step_info["unmasked"]
    tot_tokens = step_info["total_tokens"]
    pct = (unmasked / tot_tokens * 100.0) if tot_tokens > 0 else 0.0

    draw.text((90, progress_y + 22), f"STEP {step_cur:02d} / {step_tot:02d}", font=subtitle_font, fill=(240, 246, 252, 255))

    # Progress bar container
    bar_x = 280
    bar_w = width - 650
    bar_h = 24
    draw.rounded_rectangle([bar_x, progress_y + 23, bar_x + bar_w, progress_y + 23 + bar_h], radius=12, fill=(33, 38, 45, 255))

    # Progress fill
    fill_w = max(12, int(bar_w * (unmasked / tot_tokens))) if tot_tokens > 0 else 0
    if fill_w > 0:
        draw.rounded_rectangle([bar_x, progress_y + 23, bar_x + fill_w, progress_y + 23 + bar_h], radius=12, fill=(56, 189, 248, 255))

    # Percentage & tokens
    draw.text((bar_x + bar_w + 30, progress_y + 22), f"{pct:5.1f}%  ({unmasked}/{tot_tokens} tokens)", font=subtitle_font, fill=(52, 211, 153, 255))

    # --- MAIN VIEWPORT CANVAS (TERMINAL BOX) ---
    term_y = 280
    term_h = height - term_y - 80
    draw.rounded_rectangle([60, term_y, width - 60, term_y + term_h], radius=16, fill=(15, 23, 42, 240), outline=(51, 65, 85, 255), width=2)

    # Terminal header tab
    draw.rounded_rectangle([60, term_y, width - 60, term_y + 46], radius=16, fill=(30, 41, 59, 255))
    draw.ellipse([85, term_y + 16, 99, term_y + 30], fill=(239, 68, 68, 255))
    draw.ellipse([110, term_y + 16, 124, term_y + 30], fill=(245, 158, 11, 255))
    draw.ellipse([135, term_y + 16, 149, term_y + 30], fill=(34, 197, 94, 255))
    draw.text((170, term_y + 12), "Canvas Denoising Viewport [Discrete Masked State]", font=tag_font, fill=(148, 163, 184, 255))

    # Canvas text rendering with line wraps
    text_y = term_y + 70
    canvas_text = step_info["decoded_text"]

    if not canvas_text.strip():
        draw.text((95, text_y), "░░░ [MASKED CANVAS - INITIALIZING BIDIRECTIONAL SAMPLING] ░░░", font=body_font, fill=(100, 116, 139, 200))
    else:
        lines = canvas_text.split("\n")
        curr_y = text_y
        for line in lines[:16]:
            if line.strip():
                draw.text((95, curr_y), line, font=body_font, fill=(241, 245, 249, 255))
            else:
                draw.text((95, curr_y), " ", font=body_font, fill=(71, 85, 105, 150))
            curr_y += 38

    # --- BOTTOM FOOTER ---
    footer_y = height - 55
    draw.text((70, footer_y), "🌌 Antigravity Local LLM Pipeline  •  Diffusion Gemma 26B Denoising Engine", font=small_font, fill=(100, 116, 139, 255))
    draw.text((width - 430, footer_y), f"Snapshot file: {os.path.basename(step_info['filepath'])}", font=small_font, fill=(100, 116, 139, 255))

    return img.convert("RGB")


def generate_video_and_gif(work_dir: str, prompt_text="Poème sur le silicium", fps=8):
    """Generates MP4 video and animated GIF from step snapshot files."""
    steps_data = load_all_steps(work_dir)
    if not steps_data:
        print(f"[-] No step files found in {work_dir}/steps/")
        return None, None

    total_steps = len(steps_data)
    print(f"[+] Found {total_steps} step files. Rendering high-res video frames...")

    temp_dir = tempfile.mkdtemp(prefix="diffusion_frames_")
    frame_paths = []

    try:
        prev_step = steps_data[0]
        for idx, step_info in enumerate(steps_data):
            frame_img = render_step_frame(step_info, prev_step, prompt_text=prompt_text)
            frame_path = os.path.join(temp_dir, f"frame_{idx:04d}.png")
            frame_img.save(frame_path, "PNG")
            frame_paths.append(frame_path)
            prev_step = step_info

        # Repeat final frame for 24 extra frames (~3 seconds hold)
        last_frame = frame_paths[-1]
        for extra in range(1, 25):
            hold_path = os.path.join(temp_dir, f"frame_{len(steps_data) + extra:04d}.png")
            shutil.copyfile(last_frame, hold_path)
            frame_paths.append(hold_path)

        # Output file paths
        mp4_path = os.path.join(work_dir, "diffusion_animation.mp4")
        gif_path = os.path.join(work_dir, "diffusion_animation.gif")

        # Compile MP4 using ffmpeg
        ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        if os.path.exists(ffmpeg_bin):
            print(f"[+] Compiling MP4 video via ffmpeg ({mp4_path})...")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-framerate", str(fps),
                "-i", os.path.join(temp_dir, "frame_%04d.png"),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "18",
                "-preset", "fast",
                mp4_path,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0:
                print(f"[✔] MP4 Video generated successfully: {mp4_path}")
            else:
                print(f"[-] ffmpeg MP4 compilation warning: {res.stderr.decode('utf-8')[:200]}")

        # Compile Animated GIF using Pillow
        print(f"[+] Generating animated GIF ({gif_path})...")
        gif_frames = []
        stride = 1 if len(steps_data) <= 40 else 2
        for idx in range(0, len(steps_data), stride):
            with Image.open(frame_paths[idx]) as im:
                resized = im.resize((960, 540), Image.Resampling.LANCZOS)
                gif_frames.append(resized.convert("P", palette=Image.Palette.ADAPTIVE))

        with Image.open(last_frame) as im:
            resized = im.resize((960, 540), Image.Resampling.LANCZOS)
            for _ in range(6):
                gif_frames.append(resized.convert("P", palette=Image.Palette.ADAPTIVE))

        if gif_frames:
            gif_frames[0].save(
                gif_path,
                save_all=True,
                append_images=gif_frames[1:],
                duration=int(1000 / fps),
                loop=0,
                optimize=True,
            )
            print(f"[✔] Animated GIF generated successfully: {gif_path}")

        return mp4_path, gif_path

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def generate_interactive_html(work_dir: str, prompt_text="Poème sur le silicium"):
    """Generates a rich, interactive standalone HTML5 Web Player for the diffusion trajectory."""
    steps_data = load_all_steps(work_dir)
    if not steps_data:
        return None

    html_path = os.path.join(work_dir, "animation.html")
    json_data = json.dumps(steps_data, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Diffusion Gemma • Live Denoising Player</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-dark: #090d16;
            --card-bg: rgba(18, 26, 43, 0.75);
            --card-border: rgba(56, 189, 248, 0.2);
            --neon-cyan: #38bdf8;
            --neon-purple: #a855f7;
            --neon-green: #34d399;
            --text-primary: #f8fafc;
            --text-muted: #94a3b8;
            --term-bg: #030712;
            --term-border: #1e293b;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            background-color: var(--bg-dark);
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 30px 20px;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.1) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(168, 85, 247, 0.1) 0%, transparent 40%);
        }}

        .container {{
            width: 100%;
            max-width: 1200px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }}

        /* Header Card */
        .header-card {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 20px;
            padding: 24px 30px;
            backdrop-filter: blur(16px);
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5), 0 0 20px rgba(56, 189, 248, 0.1);
        }}

        .header-title h1 {{
            font-size: 24px;
            font-weight: 800;
            background: linear-gradient(135deg, #38bdf8 0%, #a855f7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 6px;
            letter-spacing: -0.5px;
        }}

        .header-title p {{
            font-size: 14px;
            color: var(--text-muted);
            max-width: 700px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        .badges {{
            display: flex;
            flex-direction: column;
            gap: 8px;
            align-items: flex-end;
        }}

        .badge {{
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.3px;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}

        .badge-metal {{
            background: rgba(56, 189, 248, 0.15);
            border: 1px solid rgba(56, 189, 248, 0.4);
            color: var(--neon-cyan);
        }}

        .badge-arch {{
            background: rgba(168, 85, 247, 0.15);
            border: 1px solid rgba(168, 85, 247, 0.4);
            color: var(--neon-purple);
        }}

        /* Metrics & Progress Bar */
        .metrics-card {{
            background: var(--card-bg);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 18px 24px;
            display: grid;
            grid-template-columns: auto 1fr auto;
            align-items: center;
            gap: 20px;
            backdrop-filter: blur(12px);
        }}

        .step-label {{
            font-family: 'Fira Code', monospace;
            font-size: 16px;
            font-weight: 700;
            color: var(--text-primary);
            min-width: 140px;
        }}

        .progress-bar-container {{
            width: 100%;
            height: 14px;
            background: rgba(255, 255, 255, 0.06);
            border-radius: 999px;
            overflow: hidden;
            position: relative;
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.4);
        }}

        .progress-bar-fill {{
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, var(--neon-cyan), var(--neon-green));
            border-radius: 999px;
            transition: width 0.1s linear;
            box-shadow: 0 0 12px var(--neon-cyan);
        }}

        .metrics-stats {{
            font-family: 'Fira Code', monospace;
            font-size: 14px;
            font-weight: 600;
            color: var(--neon-green);
            min-width: 180px;
            text-align: right;
        }}

        /* Terminal Viewport */
        .terminal-container {{
            background: var(--term-bg);
            border: 1px solid var(--term-border);
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6);
            display: flex;
            flex-direction: column;
        }}

        .terminal-header {{
            background: #0f172a;
            padding: 14px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid #1e293b;
        }}

        .terminal-dots {{
            display: flex;
            gap: 8px;
        }}

        .dot {{
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }}

        .dot-red {{ background: #ef4444; }}
        .dot-yellow {{ background: #f59e0b; }}
        .dot-green {{ background: #22c55e; }}

        .terminal-title {{
            font-family: 'Fira Code', monospace;
            font-size: 13px;
            color: #64748b;
        }}

        .view-modes {{
            display: flex;
            gap: 6px;
        }}

        .mode-btn {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #94a3b8;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s;
        }}

        .mode-btn.active {{
            background: rgba(56, 189, 248, 0.2);
            border-color: var(--neon-cyan);
            color: var(--neon-cyan);
        }}

        .terminal-body {{
            padding: 30px;
            min-height: 380px;
            max-height: 480px;
            overflow-y: auto;
            font-family: 'Fira Code', monospace;
            font-size: 16px;
            line-height: 1.7;
            white-space: pre-wrap;
            word-break: break-word;
            color: #e2e8f0;
            position: relative;
        }}

        .mask-token {{
            color: #475569;
            background: rgba(255, 255, 255, 0.03);
            padding: 1px 3px;
            border-radius: 4px;
            font-size: 13px;
        }}

        .new-token {{
            color: var(--neon-cyan);
            background: rgba(56, 189, 248, 0.15);
            border-radius: 4px;
            animation: glow-pulse 1s ease-out;
        }}

        @keyframes glow-pulse {{
            0% {{ background: rgba(56, 189, 248, 0.5); text-shadow: 0 0 10px var(--neon-cyan); }}
            100% {{ background: rgba(56, 189, 248, 0.15); text-shadow: none; }}
        }}

        /* Playback Controller Card */
        .controls-card {{
            background: var(--card-bg);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px;
            padding: 20px 30px;
            display: flex;
            flex-direction: column;
            gap: 16px;
            backdrop-filter: blur(16px);
        }}

        .scrubber-row {{
            display: flex;
            align-items: center;
            gap: 16px;
        }}

        .timeline-slider {{
            flex: 1;
            -webkit-appearance: none;
            height: 8px;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.1);
            outline: none;
            cursor: pointer;
            transition: all 0.2s;
        }}

        .timeline-slider::-webkit-slider-thumb {{
            -webkit-appearance: none;
            appearance: none;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: var(--neon-cyan);
            cursor: pointer;
            box-shadow: 0 0 10px var(--neon-cyan);
            transition: transform 0.1s;
        }}

        .timeline-slider::-webkit-slider-thumb:hover {{
            transform: scale(1.2);
        }}

        .buttons-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        .playback-buttons {{
            display: flex;
            gap: 12px;
            align-items: center;
        }}

        .btn {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: var(--text-primary);
            padding: 10px 18px;
            border-radius: 10px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.2s;
        }}

        .btn:hover {{
            background: rgba(255, 255, 255, 0.15);
            border-color: rgba(255, 255, 255, 0.3);
            transform: translateY(-1px);
        }}

        .btn-primary {{
            background: linear-gradient(135deg, #0284c7 0%, #7c3aed 100%);
            border: none;
            box-shadow: 0 4px 15px rgba(2, 132, 199, 0.4);
        }}

        .btn-primary:hover {{
            box-shadow: 0 6px 20px rgba(2, 132, 199, 0.6);
            transform: translateY(-2px);
        }}

        .speed-selector {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            color: var(--text-muted);
        }}

        .speed-btn {{
            background: transparent;
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: var(--text-muted);
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 12px;
            cursor: pointer;
        }}

        .speed-btn.active {{
            background: rgba(56, 189, 248, 0.2);
            color: var(--neon-cyan);
            border-color: var(--neon-cyan);
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Top Header -->
        <div class="header-card">
            <div class="header-title">
                <h1>Google DeepMind • Diffusion Gemma 26B-A4B</h1>
                <p title="{prompt_text}">Prompt: "{prompt_text}"</p>
            </div>
            <div class="badges">
                <div class="badge badge-metal">⚡ Apple Silicon Metal MPS</div>
                <div class="badge badge-arch">🧩 26B MoE Discrete Diffusion</div>
            </div>
        </div>

        <!-- Metrics Bar -->
        <div class="metrics-card">
            <div class="step-label" id="stepDisplay">Step 00 / 64</div>
            <div class="progress-bar-container">
                <div class="progress-bar-fill" id="progressBar"></div>
            </div>
            <div class="metrics-stats" id="statsDisplay">0 / 140 (0.0%)</div>
        </div>

        <!-- Main Viewport -->
        <div class="terminal-container">
            <div class="terminal-header">
                <div class="terminal-dots">
                    <div class="dot dot-red"></div>
                    <div class="dot dot-yellow"></div>
                    <div class="dot dot-green"></div>
                </div>
                <div class="terminal-title">Canvas Denoising Trajectory</div>
                <div class="view-modes">
                    <button class="mode-btn active" id="modeDecodedBtn" onclick="setViewMode('decoded')">Decoded Text</button>
                    <button class="mode-btn" id="modeRawBtn" onclick="setViewMode('raw')">Raw [MASK] Grid</button>
                </div>
            </div>
            <div class="terminal-body" id="terminalBody">Initializing canvas...</div>
        </div>

        <!-- Controls -->
        <div class="controls-card">
            <div class="scrubber-row">
                <input type="range" class="timeline-slider" id="timelineSlider" min="0" max="{len(steps_data) - 1}" value="0" oninput="onScrub(this.value)">
            </div>
            <div class="buttons-row">
                <div class="playback-buttons">
                    <button class="btn btn-primary" id="playBtn" onclick="togglePlay()">▶ Play</button>
                    <button class="btn" onclick="stepDelta(-1)">⏮ Previous</button>
                    <button class="btn" onclick="stepDelta(1)">⏭ Next</button>
                    <button class="btn" onclick="resetPlay()">↺ Restart</button>
                </div>
                <div class="speed-selector">
                    <span>Vitesse :</span>
                    <button class="speed-btn" onclick="setSpeed(0.5, this)">0.5x</button>
                    <button class="speed-btn active" onclick="setSpeed(1.0, this)">1x</button>
                    <button class="speed-btn" onclick="setSpeed(2.0, this)">2x</button>
                    <button class="speed-btn" onclick="setSpeed(4.0, this)">4x</button>
                </div>
            </div>
        </div>
    </div>

    <script>
        const steps = {json_data};
        let currentIdx = 0;
        let isPlaying = false;
        let playInterval = null;
        let speed = 1.0;
        let viewMode = 'decoded';

        const stepDisplay = document.getElementById('stepDisplay');
        const progressBar = document.getElementById('progressBar');
        const statsDisplay = document.getElementById('statsDisplay');
        const terminalBody = document.getElementById('terminalBody');
        const timelineSlider = document.getElementById('timelineSlider');
        const playBtn = document.getElementById('playBtn');

        function renderFrame(idx) {{
            if (idx < 0 || idx >= steps.length) return;
            currentIdx = idx;
            const data = steps[idx];

            stepDisplay.textContent = `Step ${{String(data.step).padStart(2, '0')}} / ${{String(data.total_steps).padStart(2, '0')}}`;
            progressBar.style.width = `${{data.pct}}%`;
            statsDisplay.textContent = `${{data.unmasked}} / ${{data.total_tokens}} (${{data.pct.toFixed(1)}}%)`;
            timelineSlider.value = idx;

            if (viewMode === 'decoded') {{
                terminalBody.textContent = data.decoded_text || "[MASKED CANVAS - INITIALIZING BIDIRECTIONAL SAMPLING]";
            }} else {{
                const raw = data.raw_tokens || "";
                terminalBody.innerHTML = raw.replaceAll('[MASK]', '<span class="mask-token">[MASK]</span>');
            }}
        }}

        function togglePlay() {{
            if (isPlaying) {{
                pause();
            }} else {{
                play();
            }}
        }}

        function play() {{
            if (currentIdx >= steps.length - 1) {{
                currentIdx = 0;
            }}
            isPlaying = true;
            playBtn.innerHTML = "⏸ Pause";
            clearInterval(playInterval);
            playInterval = setInterval(() => {{
                if (currentIdx < steps.length - 1) {{
                    currentIdx++;
                    renderFrame(currentIdx);
                }} else {{
                    pause();
                }}
            }}, Math.max(25, 120 / speed));
        }}

        function pause() {{
            isPlaying = false;
            playBtn.innerHTML = "▶ Play";
            clearInterval(playInterval);
        }}

        function resetPlay() {{
            pause();
            renderFrame(0);
            play();
        }}

        function stepDelta(delta) {{
            pause();
            const next = Math.max(0, Math.min(steps.length - 1, currentIdx + delta));
            renderFrame(next);
        }}

        function onScrub(val) {{
            pause();
            renderFrame(parseInt(val, 10));
        }}

        function setSpeed(s, btn) {{
            speed = s;
            document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            if (isPlaying) {{
                play();
            }}
        }}

        function setViewMode(mode) {{
            viewMode = mode;
            document.getElementById('modeDecodedBtn').classList.toggle('active', mode === 'decoded');
            document.getElementById('modeRawBtn').classList.toggle('active', mode === 'raw');
            renderFrame(currentIdx);
        }}

        window.addEventListener('keydown', (e) => {{
            if (e.code === 'Space') {{
                e.preventDefault();
                togglePlay();
            }} else if (e.code === 'ArrowLeft') {{
                e.preventDefault();
                stepDelta(-1);
            }} else if (e.code === 'ArrowRight') {{
                e.preventDefault();
                stepDelta(1);
            }}
        }});

        renderFrame(0);
        setTimeout(() => play(), 400);
    </script>
</body>
</html>
"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"[✔] Interactive HTML5 Animation Player generated: {html_path}")
    return html_path


if __name__ == "__main__":
    work_dir = sys.argv[1] if len(sys.argv) > 1 else "/Users/julienmiquel/PRIVATE/local-llm/work"
    prompt_file = os.path.join(work_dir, "input_prompt.txt")
    prompt = "Compose un sublime et profond poème sur le silicium"
    if os.path.exists(prompt_file):
        with open(prompt_file, "r") as f:
            prompt = f.read().strip()

    print(f"🎬 Generating video and interactive animation for: {work_dir}")
    mp4_path, gif_path = generate_video_and_gif(work_dir, prompt_text=prompt)
    html_path = generate_interactive_html(work_dir, prompt_text=prompt)
    print("\n[✨] Animation generation completed!")
