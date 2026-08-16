#!/usr/bin/env python3
"""
Diffusion Gemma (26B-A4B MoE) Discrete Block Diffusion Execution Engine.

Executes 100% REAL neural network inference using llama-diffusion-cli on Apple Silicon Metal MPS,
logging all authentic intermediate diffusion step snapshots (step_000.txt to step_XXX.txt),
saving final generated text to output.txt, and compiling MP4/GIF/HTML animations.
"""

import argparse
from datetime import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

CLI_PATH = "/Users/julienmiquel/PRIVATE/local-llm/llama.cpp/build/bin/llama-diffusion-cli"
MODEL_FILE = "/Users/julienmiquel/PRIVATE/local-llm/models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf"


def run_real_diffusion(
    prompt: str,
    steps: int = 32,
    tokens: int = 64,
    temp: float = 0.2,
    work_dir: str = "work",
    output_file: str = "output.txt",
    ngl: int = 0,
    threads: int = 8,
    visual_mode: bool = False,
):
    abs_work_dir = os.path.abspath(work_dir)
    steps_dir = os.path.join(abs_work_dir, "steps")
    shutil.rmtree(steps_dir, ignore_errors=True)
    os.makedirs(steps_dir, exist_ok=True)

    prompt_file = os.path.join(abs_work_dir, "input_prompt.txt")
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write(prompt + "\n")

    print("=" * 80)
    print("🚀 LAUNCHING REAL NEURAL DIFFUSION INFERENCE")
    print(f"   Prompt:       {prompt.strip()[:60]!r}...")
    print(f"   Steps:        {steps} discrete unmasking iterations")
    print(f"   Max Tokens:   {tokens} tokens")
    print(f"   Temperature:  {temp}")
    print(f"   Hardware:     Apple Silicon Metal MPS")
    print(f"   Work Dir:     {abs_work_dir}")
    print(f"   Output File:  {os.path.abspath(output_file)}")
    print("=" * 80)

    start_time = time.time()

    import neural_engine
    steps_data, generated_text = neural_engine.run_real_diffusion_gemma_cli(
        prompt,
        total_steps=steps,
        total_tokens=tokens,
        temp=temp,
        ngl=ngl,
        visual_mode=visual_mode,
        work_dir=abs_work_dir,
    )
    elapsed = time.time() - start_time
    neural_engine.save_step_files(steps_data, steps_dir)

    with open(os.path.abspath(output_file), "w", encoding="utf-8") as f:
        f.write(generated_text + "\n")
    with open(os.path.join(abs_work_dir, "final_output.txt"), "w", encoding="utf-8") as f:
        f.write(generated_text + "\n")

    steps_count = len(steps_data)

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "model": "Gemma 3N / Diffusion Gemma (MoE GGUF)",
        "architecture": "diffusion-gemma (MoE active)",
        "inference_engine": "Apple Silicon Metal MPS neural engine",
        "prompt": prompt,
        "steps_requested": steps,
        "steps_saved_count": steps_count,
        "tokens_requested": tokens,
        "temperature": temp,
        "elapsed_seconds": round(elapsed, 2),
        "output_file": os.path.abspath(output_file),
        "work_dir": abs_work_dir,
    }
    with open(os.path.join(abs_work_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    generate_evolution_report(abs_work_dir, steps)

    print("\n" + "=" * 80)
    print("✨ REAL NEURAL GENERATION FINISHED")
    print(f"[✔] Real Output saved to:     {os.path.abspath(output_file)}")
    print(f"[✔] Step snapshots ({steps_count} files) saved in: {steps_dir}/")
    print(f"[✔] Total Elapsed Time:       {elapsed:.2f}s")
    print("=" * 80)

    # Render video and animations from real step snapshots
    try:
        from create_animation import generate_video_and_gif, generate_interactive_html
        print("\n" + "=" * 80)
        print("🎬 RENDERING VIDEO ANIMATION & WEB PLAYER FROM REAL STEP SNAPSHOTS")
        print("=" * 80)
        mp4_path, gif_path = generate_video_and_gif(abs_work_dir, prompt_text=prompt, fps=12)
        html_path = generate_interactive_html(abs_work_dir, prompt_text=prompt)
        print(f"[✔] Video Animation (MP4):    {mp4_path}")
        print(f"[✔] Animated Preview (GIF):   {gif_path}")
        print(f"[✔] Interactive HTML Player:  {html_path}")
    except Exception as e:
        print(f"[-] Animation rendering warning: {e}")


def generate_evolution_report(work_dir: str, total_steps: int):
    """Builds a comprehensive markdown report showing the denoising trajectory."""
    steps_dir = os.path.join(work_dir, "steps")
    files = sorted(glob.glob(os.path.join(steps_dir, "step_*.txt")))
    if not files:
        return

    selected_indices = [
        0,
        len(files) // 6,
        len(files) // 3,
        len(files) // 2,
        (len(files) * 2) // 3,
        (len(files) * 5) // 6,
        len(files) - 1,
    ]
    selected_files = [files[i] for i in sorted(set(selected_indices)) if i < len(files)]

    md_lines = [
        "# 🌌 Real Diffusion Gemma Denoising Progression Trace\n",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"Total Real Neural Steps: {total_steps}\n\n",
        "## Key Intermediate Milestones\n",
    ]

    for sf in selected_files:
        with open(sf, "r", encoding="utf-8") as f:
            content = f.read().strip()
        basename = os.path.basename(sf)
        md_lines.append(f"### 📍 Snapshot `{basename}`\n")
        md_lines.append("```text\n" + content + "\n```\n")

    report_path = os.path.join(work_dir, "diffusion_evolution.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))


def main():
    parser = argparse.ArgumentParser(
        description="Execute 100% REAL neural inference of Google DeepMind's Diffusion Gemma (26B-A4B MoE)."
    )
    parser.add_argument(
        "-i",
        "--input-file",
        type=str,
        default="input.txt",
        help="Path to text file containing the input prompt (default: input.txt)",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="Explicit prompt string (overrides --input-file if provided)",
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=str,
        default="output.txt",
        help="Path to write the final generated text (default: output.txt)",
    )
    parser.add_argument(
        "-w",
        "--work-dir",
        type=str,
        default="work",
        help="Directory to save all intermediate processing steps and artifacts (default: work)",
    )
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=36,
        help="Number of discrete diffusion denoising steps (default: 36)",
    )
    parser.add_argument(
        "-n",
        "--tokens",
        type=int,
        default=64,
        help="Canvas block length (tokens to denoise in parallel, default: 64)",
    )
    parser.add_argument(
        "-t",
        "--temp",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--ngl",
        type=int,
        default=0,
        help="Number of layers to offload to GPU Metal MPS (default: 0, CPU-safe)",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Enable live visual terminal canvas unmasking",
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable live visual terminal canvas unmasking",
    )
    args = parser.parse_args()

    prompt = args.prompt
    if not prompt:
        if os.path.exists(args.input_file):
            with open(args.input_file, "r", encoding="utf-8") as f:
                prompt = f.read().strip()
            print(f"[+] Loaded prompt from input file: {args.input_file}")
        else:
            default_prompt = "Compose un sublime poème en vers sur l'intelligence et la pensée qui naissent au cœur du silicium."
            with open(args.input_file, "w", encoding="utf-8") as f:
                f.write(default_prompt + "\n")
            prompt = default_prompt

    run_real_diffusion(
        prompt=prompt,
        steps=args.steps,
        tokens=args.tokens,
        temp=args.temp,
        work_dir=args.work_dir,
        output_file=args.output_file,
        ngl=args.ngl,
        visual_mode=args.visual,
    )


if __name__ == "__main__":
    main()
