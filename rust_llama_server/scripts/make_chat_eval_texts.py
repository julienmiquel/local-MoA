#!/usr/bin/env python3
"""Build CHAT-FORMATTED dev / holdout texts for the Gemma-4 quantization hill climb.

Why: gemma-4-26B-A4B-it scores PPL in the thousands on raw prose with llama-perplexity (template-locked instruct
model), so KLD on raw wikitext is meaningless. Inside its own template the model is in distribution:

    <|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>{answer}<turn|>\n

(same strings as `format_chat_prompt` for ModelFamily::Gemma4 in main.rs, reasoning off). Needs the locally patched
llama-perplexity (LLAMA_PERPLEXITY_PARSE_SPECIAL=1) so the control tokens are parsed.

dev_chat.txt     = the ORIGINAL model's greedy answers (served by llamaserver.rust, temperature 0, seed 42) to the
                   `dev42` prompts, plus chat-wrapped prose pairs from the DEV 40 % of wikitext-2 test.
holdout_chat.txt = chat-wrapped prose pairs from the HOLDOUT 60 % of wikitext-2 test only (human text in the model
                   turn; sealed holdout suites are never read).

Usage: make_chat_eval_texts.py --prose <wiki_test_prose.txt> --out-dir <dir> --server http://127.0.0.1:8099
       --model 'unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M' [--suite dev42] [--max-tokens 192] [--n-pairs 40]
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
HARNESS = REPO_ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
PROMPT_KEYS = ("instruction", "prompt", "question", "input", "text")
CONTINUE_INSTRUCTION = "Continue the following encyclopedia article in the same style, without commentary:\n\n"


def turn(user: str, model: str) -> str:
    return f"<|turn>user\n{user.strip()}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>{model.strip()}<turn|>\n"


def suite_prompts(name: str) -> list[str]:
    if name.startswith(("holdout", "pholdout")):
        raise SystemExit("refusing to read a sealed holdout suite")
    sys.path.insert(0, str(HARNESS))
    import moa_lab  # type: ignore  # noqa: WPS433 (repo-local harness module)

    out: list[str] = []
    for it in moa_lab.load_suite(name):
        if not isinstance(it, dict):
            continue
        for k in PROMPT_KEYS:
            v = it.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
                break
    return out


def ask(server: str, model: str, prompt: str, max_tokens: int) -> str:
    u = urlparse(server)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=600)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 42, "stream": False}
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8", errors="replace"))
    conn.close()
    if "choices" not in data:
        raise RuntimeError(f"server error: {data}")
    return data["choices"][0]["message"]["content"]


def prose_pairs(text: str, min_chars: int = 400, max_chars: int = 1400) -> list[tuple[str, str]]:
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= min_chars and not p.strip().startswith("=")]
    pairs = []
    for i in range(0, len(paras) - 1, 2):
        a, b = paras[i][:max_chars], paras[i + 1][:max_chars]
        pairs.append((a, b))
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prose", type=Path, required=True, help="detokenized wikitext-2 test prose")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--server", default="http://127.0.0.1:8099")
    p.add_argument("--model", default="unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M")
    p.add_argument("--suite", default="dev42")
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--n-pairs", type=int, default=40, help="prose pairs per slice")
    p.add_argument("--dev-fraction", type=float, default=0.40)
    p.add_argument("--skip-generation", action="store_true", help="reuse <out-dir>/dev_answers.json")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    prose = a.prose.read_text(encoding="utf-8", errors="replace")
    cut = int(len(prose) * a.dev_fraction)
    nl = prose.find("\n", cut)
    cut = nl if nl > 0 else cut
    dev_pairs = prose_pairs(prose[:cut])[: a.n_pairs]
    hold_pairs = prose_pairs(prose[cut:])[: a.n_pairs]

    answers_path = a.out_dir / "dev_answers.json"
    if a.skip_generation and answers_path.exists():
        answers = json.loads(answers_path.read_text())
    else:
        prompts = suite_prompts(a.suite)
        answers = []
        t0 = time.time()
        for i, pr in enumerate(prompts, 1):
            ans = ask(a.server, a.model, pr, a.max_tokens)
            answers.append({"prompt": pr, "answer": ans})
            print(f"  [{i}/{len(prompts)}] {len(ans)} chars  ({time.time() - t0:.0f}s)", flush=True)
        answers_path.write_text(json.dumps(answers, indent=1, ensure_ascii=False))

    dev_text = "".join(turn(x["prompt"], x["answer"]) for x in answers) + \
        "".join(turn(CONTINUE_INSTRUCTION + u, m) for u, m in dev_pairs)
    hold_text = "".join(turn(CONTINUE_INSTRUCTION + u, m) for u, m in hold_pairs)
    (a.out_dir / "dev_chat.txt").write_text(dev_text, encoding="utf-8")
    (a.out_dir / "holdout_chat.txt").write_text(hold_text, encoding="utf-8")
    print(f"dev_chat.txt     : {len(dev_text) / 1024:.0f} KiB ({len(answers)} Q/A turns + {len(dev_pairs)} prose pairs)")
    print(f"holdout_chat.txt : {len(hold_text) / 1024:.0f} KiB ({len(hold_pairs)} prose pairs)")


if __name__ == "__main__":
    main()
