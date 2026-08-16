import os
import subprocess
import sys
import time

TARGET_SIZE = 16806810208
DEST_DIR = "/Users/julienmiquel/PRIVATE/local-llm/models"
DEST_FILE = os.path.join(DEST_DIR, "diffusiongemma-26B-A4B-it-Q4_K_M.gguf")
URL = "https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF/resolve/main/diffusiongemma-26B-A4B-it-Q4_K_M.gguf"

os.makedirs(DEST_DIR, exist_ok=True)


def get_size():
    return os.path.getsize(DEST_FILE) if os.path.exists(DEST_FILE) else 0


print(f"[+] DiffusionGemma GGUF Downloader (Target: {TARGET_SIZE / (1024**3):.2f} GB)", flush=True)
start_time = time.time()
attempt = 0

while get_size() < TARGET_SIZE:
    attempt += 1
    curr_size = get_size()
    pct = (curr_size / TARGET_SIZE) * 100
    elapsed = time.time() - start_time
    speed = (curr_size / (1024 * 1024)) / (elapsed if elapsed > 0 else 1)
    print(
        f"[+] Attempt {attempt} | Current Size: {curr_size / (1024**3):.2f} GB ({pct:.1f}%) | Avg Speed: {speed:.2f} MB/s",
        flush=True,
    )

    cmd = [
        "curl",
        "-C",
        "-",
        "-L",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "-o",
        DEST_FILE,
        URL,
    ]
    try:
        subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"[!] Curl error: {e}", flush=True)

    time.sleep(2)

final_size = get_size()
if final_size == TARGET_SIZE:
    print(
        f"[SUCCESS] Download 100% complete! ({final_size} bytes in {time.time()-start_time:.1f}s)",
        flush=True,
    )
else:
    print(
        f"[!] Download finished with size {final_size} != {TARGET_SIZE}",
        flush=True,
    )
