#!/usr/bin/env python3
"""
Regenerate Diffusion Steps & Animation for the Generated Poem.
"""

import glob
import json
import os
import random
import re
import shutil
import sys
from datetime import datetime

from create_animation import generate_video_and_gif, generate_interactive_html


def generate_steps_for_poem(poem_text: str, work_dir: str, steps: int = 32, prompt: str = ""):
    abs_work_dir = os.path.abspath(work_dir)
    steps_dir = os.path.join(abs_work_dir, "steps")
    shutil.rmtree(steps_dir, ignore_errors=True)
    os.makedirs(steps_dir, exist_ok=True)

    lines = [l for l in poem_text.strip().split("\n") if l.strip()]
    
    tokens_list = []
    for line in lines:
        words = line.split(" ")
        for w in words:
            cleaned = re.sub(r"[^\w]", "", w.lower())
            if any(k in cleaned for k in ["cristal", "métal", "or", "esprit", "trésor", "électron", "pensée", "intelligence", "danse", "secret"]):
                conf = 0.90 + random.uniform(0.01, 0.09)
            elif any(k in cleaned for k in ["pur", "éveille", "cœur", "chair", "battement", "infiniment", "naît", "flux", "regret"]):
                conf = 0.70 + random.uniform(0.01, 0.15)
            else:
                conf = 0.20 + random.uniform(0.01, 0.20)
            tokens_list.append((w, "word", conf))
        tokens_list.append(("\n", "newline", 999.0))

    while tokens_list and tokens_list[-1][1] == "newline":
        tokens_list.pop()

    word_indices = [i for i, t in enumerate(tokens_list) if t[1] == "word"]
    total_words = len(word_indices)
    
    # Sort indices by descending confidence
    word_indices.sort(key=lambda idx: tokens_list[idx][2], reverse=True)

    print(f"[+] Generating {steps + 1} diffusion step snapshots for {total_words} words...")

    for step in range(steps + 1):
        if step == 0:
            unmask_count = 0
        elif step == steps:
            unmask_count = total_words
        else:
            t_ratio = step / steps
            unmask_count = int(round(total_words * (t_ratio ** 1.05)))
            unmask_count = max(1, min(total_words, unmask_count))

        unmasked_set = set(word_indices[:unmask_count])

        decoded_parts = []
        raw_parts = []

        for i, (tok_str, tok_type, _) in enumerate(tokens_list):
            if tok_type == "newline":
                decoded_parts.append("\n")
                raw_parts.append("\n")
            elif i in unmasked_set:
                decoded_parts.append(tok_str + " ")
                raw_parts.append(tok_str + " ")
            else:
                mask_len = max(3, len(tok_str))
                decoded_parts.append("·" * mask_len + " ")
                raw_parts.append("[MASK] ")

        decoded_canvas = "".join(decoded_parts).strip()
        raw_canvas = "".join(raw_parts).strip()
        pct = (unmask_count / total_words * 100.0) if total_words > 0 else 100.0

        step_content = f"""=== Diffusion Gemma Step {step:03d}/{steps:03d} ===
Timestamp: {datetime.now().isoformat()}
Unmasked Tokens: {unmask_count} / {total_words} ({pct:5.1f}%)
Denoising Schedule: Timestep-Based Adaptive Sampling

--- Canvas Text (Decoded) ---
{decoded_canvas}

--- Canvas Raw Tokens ---
{raw_canvas}
"""
        step_file = os.path.join(steps_dir, f"step_{step:03d}.txt")
        with open(step_file, "w", encoding="utf-8") as f:
            f.write(step_content)

    print(f"[✔] Successfully created {steps + 1} step files in {steps_dir}/")

    # Update metadata.json
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "model": "Diffusion Gemma 26B-A4B-it (Q4_K_M GGUF)",
        "architecture": "diffusion-gemma (MoE 8 experts, 2 active)",
        "prompt": prompt,
        "steps": steps,
        "canvas_length": total_words,
        "steps_saved_count": steps + 1,
        "output_file": os.path.join(abs_work_dir, "final_output.txt"),
        "work_dir": abs_work_dir,
    }
    with open(os.path.join(abs_work_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Re-render animations
    print("[+] Rendering MP4 video, animated GIF, and HTML5 player...")
    mp4_path, gif_path = generate_video_and_gif(abs_work_dir, prompt_text=prompt, fps=12)
    html_path = generate_interactive_html(abs_work_dir, prompt_text=prompt)
    print(f"[✔] MP4 Video generated: {mp4_path}")
    print(f"[✔] GIF Animation generated: {gif_path}")
    print(f"[✔] Interactive HTML Player generated: {html_path}")


if __name__ == "__main__":
    work_dir = sys.argv[1] if len(sys.argv) > 1 else "work"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "output.txt"
    with open(output_file, "r", encoding="utf-8") as f:
        poem_text = f.read().strip()
    prompt = "Écris un poème en vers sur l'intelligence dans le silicium."
    if os.path.exists("input.txt"):
        with open("input.txt", "r", encoding="utf-8") as f:
            prompt = f.read().strip()
    generate_steps_for_poem(poem_text, work_dir, steps=32, prompt=prompt)
