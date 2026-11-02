#!/usr/bin/env python3
"""Build the DEV / HOLDOUT perplexity texts for the quantization hill climb (G3 discipline).

dev.txt     = first 40 % of wikitext-2 test (EN) + the `dev42` suite prompt texts (FR/EN workload slice, prompts
              only, exported through the harness's own `moa_lab.load_suite`, never answers).
holdout.txt = remaining 60 % of wikitext-2 test only. The sealed holdout suites are NOT read (every access to
              them is traced by holdout_policy and would spend the seal on a perplexity text).

Usage: make_eval_texts.py --wikitext <wiki.test.raw> --out-dir <dir> [--suite dev42] [--no-suite]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
HARNESS = REPO_ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"

PROMPT_KEYS = ("instruction", "prompt", "question", "input", "text")


def suite_prompts(name: str) -> list[str]:
    sys.path.insert(0, str(HARNESS))
    try:
        import moa_lab  # type: ignore  # noqa: WPS433 (harness module, repo-local)
    except Exception as e:  # pragma: no cover - diagnostic
        print(f"warning: cannot import moa_lab from {HARNESS}: {e}", file=sys.stderr)
        return []
    if name.startswith("holdout") or name.startswith("pholdout"):
        raise SystemExit("refusing to read a holdout suite as perplexity text (sealed partition)")
    items = moa_lab.load_suite(name)
    out: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        for k in PROMPT_KEYS:
            v = it.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
                break
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wikitext", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--suite", default="dev42")
    p.add_argument("--no-suite", action="store_true")
    p.add_argument("--dev-fraction", type=float, default=0.40)
    a = p.parse_args()

    raw = a.wikitext.read_text(encoding="utf-8", errors="replace")
    cut = int(len(raw) * a.dev_fraction)
    # cut on a paragraph boundary so no sentence is shared between the two slices
    nl = raw.find("\n\n", cut)
    cut = nl if nl > 0 else cut
    dev_wiki, holdout_wiki = raw[:cut], raw[cut:]

    prompts = [] if a.no_suite else suite_prompts(a.suite)
    suite_text = "\n\n".join(prompts)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = a.out_dir / "dev.txt"
    hold = a.out_dir / "holdout.txt"
    # prompts FIRST: llama-perplexity scores the first --chunks x ctx tokens, so the FR/EN workload slice must be
    # inside that window (wikitext alone is ~130k tokens, far more than the 8k scored on dev)
    dev.write_text((suite_text + "\n\n" if suite_text else "") + dev_wiki, encoding="utf-8")
    hold.write_text(holdout_wiki, encoding="utf-8")
    print(f"dev.txt     : {dev.stat().st_size / 1024:.0f} KiB  (wikitext {len(dev_wiki) / 1024:.0f} KiB + {len(prompts)} '{a.suite}' prompts "
          f"{len(suite_text) / 1024:.0f} KiB)")
    print(f"holdout.txt : {hold.stat().st_size / 1024:.0f} KiB  (wikitext remainder only)")


if __name__ == "__main__":
    main()
