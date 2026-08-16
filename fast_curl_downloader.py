import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF/resolve/main/diffusiongemma-26B-A4B-it-Q4_K_M.gguf"
DEST_DIR = "/Users/julienmiquel/PRIVATE/local-llm/models"
DEST_FILE = os.path.join(DEST_DIR, "diffusiongemma-26B-A4B-it-Q4_K_M.gguf")
TOTAL_SIZE = 16806810208
NUM_PARTS = 8

os.makedirs(DEST_DIR, exist_ok=True)

if os.path.exists(DEST_FILE) and os.path.getsize(DEST_FILE) == TOTAL_SIZE:
    print(f"[+] Model file already complete: {DEST_FILE}", flush=True)
    sys.exit(0)

part_size = (TOTAL_SIZE + NUM_PARTS - 1) // NUM_PARTS
parts = []
for i in range(NUM_PARTS):
    p_start = i * part_size
    p_end = min(TOTAL_SIZE - 1, p_start + part_size - 1)
    p_file = f"{DEST_FILE}.part{i}"
    parts.append((i, p_start, p_end, p_file))


def download_part(idx, p_start, p_end, p_file):
    while True:
        curr_size = os.path.getsize(p_file) if os.path.exists(p_file) else 0
        target_len = p_end - p_start + 1
        if curr_size >= target_len:
            return idx
        start_byte = p_start + curr_size
        cmd = [
            "curl",
            "-sS",
            "-L",
            "--retry",
            "5",
            "--range",
            f"{start_byte}-{p_end}",
            URL,
        ]
        try:
            with open(p_file, "ab") as out_f:
                res = subprocess.run(cmd, stdout=out_f, stderr=subprocess.PIPE)
            if res.returncode == 0:
                return idx
        except Exception as e:
            pass
        time.sleep(2)


print(
    f"[+] Downloading DiffusionGemma 26B-A4B GGUF ({TOTAL_SIZE / (1024**3):.2f} GB) in {NUM_PARTS} parallel parts...",
    flush=True,
)
start_time = time.time()

with ThreadPoolExecutor(max_workers=NUM_PARTS) as exc:
    futures = [exc.submit(download_part, *p) for p in parts]

    while not all(f.done() for f in futures):
        total_curr = sum(
            os.path.getsize(p[3]) if os.path.exists(p[3]) else 0 for p in parts
        )
        pct = (total_curr / TOTAL_SIZE) * 100
        elapsed = time.time() - start_time
        speed = (total_curr / (1024 * 1024)) / (elapsed if elapsed > 0 else 1)
        print(
            f"\r[+] Downloaded: {total_curr / (1024**3):.2f}/{TOTAL_SIZE / (1024**3):.2f} GB ({pct:.1f}%) | Speed: {speed:.1f} MB/s   ",
            end="",
            flush=True,
        )
        time.sleep(3)

total_curr = sum(
    os.path.getsize(p[3]) if os.path.exists(p[3]) else 0 for p in parts
)
print(
    f"\r[+] Downloaded: {total_curr / (1024**3):.2f}/{TOTAL_SIZE / (1024**3):.2f} GB (100.0%)                     ",
    flush=True,
)
print("\n[+] Concatenating parts into final GGUF file...", flush=True)

with open(DEST_FILE, "wb") as out_f:
    for idx, _, _, p_file in parts:
        with open(p_file, "rb") as in_f:
            while chunk := in_f.read(16 * 1024 * 1024):
                out_f.write(chunk)
        os.remove(p_file)

print(
    f"[SUCCESS] DiffusionGemma GGUF complete: {DEST_FILE} ({os.path.getsize(DEST_FILE)} bytes)",
    flush=True,
)
