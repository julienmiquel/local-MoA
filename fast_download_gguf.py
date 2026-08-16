import os
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF/resolve/main/diffusiongemma-26B-A4B-it-Q4_K_M.gguf"
DEST_DIR = "/Users/julienmiquel/PRIVATE/local-llm/models"
DEST_FILE = os.path.join(DEST_DIR, "diffusiongemma-26B-A4B-it-Q4_K_M.gguf")
TEMP_FILE = DEST_FILE + ".downloading"

os.makedirs(DEST_DIR, exist_ok=True)

if os.path.exists(DEST_FILE) and os.path.getsize(DEST_FILE) > 15000000000:
    print(f"[+] File already complete ({os.path.getsize(DEST_FILE)} bytes): {DEST_FILE}", flush=True)
    sys.exit(0)

ssl_ctx = ssl._create_unverified_context()


def get_file_info(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, context=ssl_ctx) as resp:
        size = int(resp.headers.get("Content-Length", 0))
        final_url = resp.geturl()
        return size, final_url


total_size, cdn_url = get_file_info(URL)
print(f"[+] Target total size: {total_size / (1024**3):.2f} GB ({total_size} bytes)", flush=True)

CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB per chunk for fast completion and no timeouts
num_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE

if not os.path.exists(TEMP_FILE) or os.path.getsize(TEMP_FILE) != total_size:
    print(f"[+] Allocating temporary file ({total_size} bytes)...", flush=True)
    with open(TEMP_FILE, "wb") as f:
        f.truncate(total_size)

TRACKER_FILE = DEST_FILE + ".progress"
done_chunks = set()
if os.path.exists(TRACKER_FILE):
    with open(TRACKER_FILE, "r") as tf:
        done_chunks = set(int(x) for x in tf.read().split() if x.isdigit())
print(f"[+] Resuming: {len(done_chunks)}/{num_chunks} chunks already downloaded.", flush=True)


def download_chunk(idx, start, end):
    if idx in done_chunks:
        return idx, start, b""
    headers = {"Range": f"bytes={start}-{end}"}
    req = urllib.request.Request(cdn_url, headers=headers)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:
                data = resp.read()
                if len(data) == (end - start + 1):
                    return idx, start, data
        except Exception as e:
            time.sleep(1 + attempt)
    raise RuntimeError(f"Failed chunk {idx} after retries")


print(f"[+] Starting parallel download ({num_chunks} chunks, 16 workers)...", flush=True)
start_time = time.time()
downloaded = len(done_chunks) * CHUNK_SIZE

with open(TEMP_FILE, "r+b") as f_out:
    with open(TRACKER_FILE, "a") as tf:
        with ThreadPoolExecutor(max_workers=16) as exc:
            futures = []
            for i in range(num_chunks):
                if i in done_chunks:
                    continue
                start = i * CHUNK_SIZE
                end = min(total_size - 1, start + CHUNK_SIZE - 1)
                futures.append(exc.submit(download_chunk, i, start, end))

            for future in as_completed(futures):
                idx, start, data = future.result()
                if data:
                    f_out.seek(start)
                    f_out.write(data)
                    tf.write(f"{idx}\n")
                    tf.flush()
                    downloaded += len(data)
                pct = min(100.0, (downloaded / total_size) * 100)
                elapsed = time.time() - start_time
                speed = (downloaded / (1024 * 1024)) / (elapsed if elapsed > 0 else 1)
                print(
                    f"\r[+] Downloaded: {downloaded/(1024**3):.2f}/{total_size/(1024**3):.2f} GB ({pct:.1f}%) | Speed: {speed:.1f} MB/s   ",
                    end="",
                    flush=True,
                )

print("\n[+] Renaming temporary file to destination...", flush=True)
os.rename(TEMP_FILE, DEST_FILE)
if os.path.exists(TRACKER_FILE):
    os.remove(TRACKER_FILE)
print(f"[+] ALL DONE! Model downloaded to: {DEST_FILE}", flush=True)
