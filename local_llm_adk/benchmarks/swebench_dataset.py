#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official SWE-bench Verified Dataset Loader, Parser & Stratified Dev/Holdout Suite Builder.
=========================================================================================
Integrates the official `princeton-nlp/SWE-bench_Verified` benchmark (500 human-validated
real-world GitHub software engineering issues across 12 major Python repositories:
`astropy/astropy`, `django/django`, `matplotlib/matplotlib`, `mwaskom/seaborn`,
`pallets/flask`, `psf/requests`, `pydata/xarray`, `pylint-dev/pylint`,
`pytest-dev/pytest`, `scikit-learn/scikit-learn`, `sphinx-doc/sphinx`, `sympy/sympy`).

Scientific Rigor Guarantees (`moa-scientific-rigor` G1 & G3):
  1. G1 (Zero Answer Leak):
     - Candidate `instruction` ONLY contains the repository name, instance ID, base commit,
       version, and the pure GitHub `problem_statement`.
     - Gold `patch`, `test_patch`, `modified_files`, `modified_entities`, `FAIL_TO_PASS`,
       and `hints_text` are NEVER included in `instruction`.
  2. G3 (Strict Dev / Holdout Partition):
     - Every instance `swebench:<instance_id>` is deterministically assigned to `dev` (~70%)
       or `holdout` (~30%) via SHA-256 salted with `moa-holdout-v1`.
     - Stratified suites (`swebench_smoke5`, `swebench_dev24`, `swebench_dev48`,
       `swebench_dev_all`, `swebench_holdout30`, `swebench_holdout60`, `swebench_holdout_all`)
       balance both repository and human-verified difficulty (`<15 min fix`, `15 min - 1 hour`,
       `1-4 hours`, `>4 hours`).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
OFFICIAL_SWEBENCH_VERIFIED_PATH = DATA_DIR / "official_swebench_verified_500.json"

HF_SWEBENCH_VERIFIED_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=princeton-nlp/SWE-bench_Verified&config=default&split=test"
)

HOLDOUT_SALT = "moa-holdout-v1"
HOLDOUT_FRACTION_PCT = 30


@dataclass
class SWEBenchVerifiedTask:
    """Standardized representation of an official SWE-bench Verified instance."""
    instance_id: str
    repo: str
    base_commit: str
    version: str
    difficulty: str
    created_at: str
    problem_statement: str
    instruction: str
    modified_files: List[str] = field(default_factory=list)
    modified_entities: List[str] = field(default_factory=list)
    added_code_lines: List[str] = field(default_factory=list)
    removed_code_lines: List[str] = field(default_factory=list)
    fail_to_pass: List[str] = field(default_factory=list)
    pass_to_pass_count: int = 0
    gold_patch: str = ""
    test_patch: str = ""
    partition: str = "dev"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def partition_of_swebench(item_id: str) -> str:
    """Deterministic 70% dev / 30% holdout split using the repo-wide HOLDOUT_SALT."""
    h = hashlib.sha256(f"{HOLDOUT_SALT}:{item_id}".encode("utf-8")).hexdigest()
    return "holdout" if (int(h[:8], 16) % 100) < HOLDOUT_FRACTION_PCT else "dev"


def parse_unified_diff(patch_text: str) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Extracts (modified_files, modified_entities, added_code_lines, removed_code_lines)
    from a unified git diff (`patch`).
    """
    modified_files: List[str] = []
    modified_entities: List[str] = []
    added_lines: List[str] = []
    removed_lines: List[str] = []

    if not patch_text:
        return modified_files, modified_entities, added_lines, removed_lines

    file_re = re.compile(r"^\+\+\+\s+b/(.+)$")
    hunk_re = re.compile(r"^@@\s+-[0-9,]+\s+\+[0-9,]+\s+@@\s*(.*)$")
    def_class_re = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")

    for raw_line in patch_text.splitlines():
        m_file = file_re.match(raw_line)
        if m_file:
            fpath = m_file.group(1).strip()
            if fpath and fpath != "/dev/null" and fpath not in modified_files:
                modified_files.append(fpath)
            continue

        m_hunk = hunk_re.match(raw_line)
        if m_hunk:
            ctx = m_hunk.group(1).strip()
            m_ent = def_class_re.match(ctx)
            if m_ent:
                ent = m_ent.group(1)
                if ent not in modified_entities:
                    modified_entities.append(ent)
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            code_ln = raw_line[1:].strip()
            m_ent = def_class_re.match(code_ln)
            if m_ent:
                ent = m_ent.group(1)
                if ent not in modified_entities:
                    modified_entities.append(ent)
            if code_ln and not code_ln.startswith("#"):
                added_lines.append(code_ln)
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            code_ln = raw_line[1:].strip()
            m_ent = def_class_re.match(code_ln)
            if m_ent:
                ent = m_ent.group(1)
                if ent not in modified_entities:
                    modified_entities.append(ent)
            if code_ln and not code_ln.startswith("#"):
                removed_lines.append(code_ln)

    return modified_files, modified_entities[:12], added_lines[:80], removed_lines[:80]


def build_candidate_instruction(
    instance_id: str,
    repo: str,
    base_commit: str,
    version: str,
    problem_statement: str,
) -> str:
    """
    Constructs the pure, zero-leak engineering prompt for the candidate architecture.
    Strictly excludes `patch`, `test_patch`, `modified_files`, `modified_entities`, and `FAIL_TO_PASS`.
    """
    clean_stmt = (problem_statement or "").strip()
    if len(clean_stmt) > 4500:
        clean_stmt = clean_stmt[:4500] + "\n...[truncated]..."

    return (
        f"[SWE-bench Verified — Instance: `{instance_id}` | Repository: `{repo}` "
        f"| Base Commit: `{base_commit[:12]}` | Version: `{version}`]\n\n"
        f"### Issue Description\n"
        f"{clean_stmt}\n\n"
        f"### Required Engineering Deliverable\n"
        f"1. **Root Cause & Localization**: Identify the exact file path(s) in `{repo}` and the "
        f"target class/function/method name(s) where the bug resides, and explain the root cause.\n"
        f"2. **Executable Python Patch**: Provide an AST-valid ` ```python ` block implementing "
        f"the corrected function(s)/method(s)/class(es) with all necessary edge-case guards.\n"
        f"3. **Unit Test Verification**: Include a self-contained `def test_...():` regression test "
        f"with `assert` statements that reproduces the failure and verifies your fix."
    )


def build_judge_gold_reference(task: Dict[str, Any]) -> str:
    """
    Constructs the structured ground-truth reference passed ONLY to the blind Judge (`Judge.score()`),
    never to the candidate model.
    """
    mod_files = ", ".join(task.get("modified_files") or []) or "N/A"
    mod_ents = ", ".join(task.get("modified_entities") or []) or "N/A"
    f2p = ", ".join((task.get("fail_to_pass") or [])[:6]) or "N/A"
    patch_excerpt = (task.get("gold_patch") or "").strip()
    if len(patch_excerpt) > 2400:
        patch_excerpt = patch_excerpt[:2400] + "\n...[gold patch truncated]..."
    return (
        f"Repository: {task.get('repo')}\n"
        f"Instance ID: {task.get('instance_id')} (Difficulty: {task.get('difficulty')})\n"
        f"Target Modified File(s): {mod_files}\n"
        f"Target Modified AST Symbol(s): {mod_ents}\n"
        f"FAIL_TO_PASS Unit Test(s): {f2p}\n"
        f"Official Gold Commit Diff:\n{patch_excerpt}"
    )


def _parse_json_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return [val.strip()]
    return []


def download_and_build_swebench_verified(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Downloads all 500 official rows of `princeton-nlp/SWE-bench_Verified` from HuggingFace
    and caches the parsed bundle in `data/official_swebench_verified_500.json`.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if OFFICIAL_SWEBENCH_VERIFIED_PATH.exists() and not force_refresh:
        with open(OFFICIAL_SWEBENCH_VERIFIED_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached.get("tasks", [])) >= 500:
            return cached

    all_rows: List[Dict[str, Any]] = []
    batch_size = 100
    for offset in range(0, 500, batch_size):
        url = f"{HF_SWEBENCH_VERIFIED_ROWS_URL}&offset={offset}&length={batch_size}"
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                rows = [r["row"] for r in payload.get("rows", []) if "row" in r]
                all_rows.extend(rows)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"Failed to fetch SWE-bench_Verified offset={offset}: {last_err}")

    tasks: List[Dict[str, Any]] = []
    repo_counts: Dict[str, int] = {}
    diff_counts: Dict[str, int] = {}
    part_counts: Dict[str, int] = {"dev": 0, "holdout": 0}

    for row in all_rows:
        inst_id = str(row["instance_id"])
        repo = str(row["repo"])
        base_commit = str(row.get("base_commit", ""))
        version = str(row.get("version", ""))
        difficulty = str(row.get("difficulty") or "15 min - 1 hour")
        created_at = str(row.get("created_at", ""))
        prob_stmt = str(row.get("problem_statement", ""))
        gold_patch = str(row.get("patch", ""))
        test_patch = str(row.get("test_patch", ""))

        mod_files, mod_entities, added_lines, removed_lines = parse_unified_diff(gold_patch)
        f2p = _parse_json_list(row.get("FAIL_TO_PASS"))
        p2p = _parse_json_list(row.get("PASS_TO_PASS"))

        item_id = f"swebench:{inst_id}"
        part = partition_of_swebench(item_id)

        instruction = build_candidate_instruction(
            instance_id=inst_id,
            repo=repo,
            base_commit=base_commit,
            version=version,
            problem_statement=prob_stmt,
        )

        task_obj = SWEBenchVerifiedTask(
            instance_id=inst_id,
            repo=repo,
            base_commit=base_commit,
            version=version,
            difficulty=difficulty,
            created_at=created_at,
            problem_statement=prob_stmt,
            instruction=instruction,
            modified_files=mod_files,
            modified_entities=mod_entities,
            added_code_lines=added_lines,
            removed_code_lines=removed_lines,
            fail_to_pass=f2p,
            pass_to_pass_count=len(p2p),
            gold_patch=gold_patch,
            test_patch=test_patch,
            partition=part,
        )
        tasks.append(task_obj.to_dict())
        repo_counts[repo] = repo_counts.get(repo, 0) + 1
        diff_counts[difficulty] = diff_counts.get(difficulty, 0) + 1
        part_counts[part] = part_counts.get(part, 0) + 1

    bundle = {
        "dataset_name": "Official SWE-bench Verified (princeton-nlp/SWE-bench_Verified)",
        "source_url": "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified",
        "version": "1.0-verified-500",
        "holdout_salt": HOLDOUT_SALT,
        "statistics": {
            "total_tasks": len(tasks),
            "dev_tasks": part_counts["dev"],
            "holdout_tasks": part_counts["holdout"],
            "distinct_repositories": len(repo_counts),
            "repositories": dict(sorted(repo_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "difficulties": diff_counts,
        },
        "tasks": tasks,
    }

    with open(OFFICIAL_SWEBENCH_VERIFIED_PATH, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)

    return bundle


def load_swebench_suite_items(suite_name: str, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Returns standardized `moa_lab` item dicts for the requested SWE-bench Verified suite:
      - `swebench_smoke5`     : 5 dev tasks across 5 distinct repos (rapid sanity check)
      - `swebench_dev24`      : 24 dev tasks stratified by (repo, difficulty)
      - `swebench_dev48`      : 48 dev tasks stratified by (repo, difficulty)
      - `swebench_dev_all`    : All ~350 dev tasks
      - `swebench_holdout30`  : 30 holdout tasks stratified by (repo, difficulty)
      - `swebench_holdout60`  : 60 holdout tasks stratified by (repo, difficulty)
      - `swebench_holdout_all`: All ~150 holdout tasks
      - `swebench_verified500`: All 500 SWE-bench Verified tasks
    """
    import random

    bundle = download_and_build_swebench_verified(force_refresh=False)
    raw_tasks = bundle.get("tasks", [])

    all_items: List[Dict[str, Any]] = []
    for idx, t in enumerate(raw_tasks):
        inst_id = t["instance_id"]
        repo_short = t["repo"].split("/")[-1]
        all_items.append({
            "id": f"swebench:{inst_id}",
            "index": idx,
            "dataset": f"swebench_{repo_short}",
            "category": "CODE",
            "instruction": t["instruction"],
            "reference": build_judge_gold_reference(t),
            "expected_keywords": [],
            "swebench_meta": {
                "instance_id": inst_id,
                "repo": t["repo"],
                "base_commit": t["base_commit"],
                "version": t["version"],
                "difficulty": t["difficulty"],
                "modified_files": t["modified_files"],
                "modified_entities": t["modified_entities"],
                "added_code_lines": t["added_code_lines"],
                "removed_code_lines": t["removed_code_lines"],
                "fail_to_pass": t["fail_to_pass"],
                "partition": t["partition"],
            },
        })

    if suite_name == "swebench_verified500":
        return all_items

    dev_pool = [it for it in all_items if it["swebench_meta"]["partition"] == "dev"]
    ho_pool = [it for it in all_items if it["swebench_meta"]["partition"] == "holdout"]

    if suite_name == "swebench_dev_all":
        return dev_pool
    if suite_name == "swebench_holdout_all":
        return ho_pool

    def _stratified_swebench(pool: List[Dict[str, Any]], k: int, rng_seed: int) -> List[Dict[str, Any]]:
        if k >= len(pool):
            return list(pool)
        rng = random.Random(rng_seed)
        # Group by repo first, and inside each repo sort/interleave by difficulty
        by_repo: Dict[str, List[Dict[str, Any]]] = {}
        for it in pool:
            by_repo.setdefault(it["dataset"], []).append(it)
        for r_items in by_repo.values():
            rng.shuffle(r_items)
            r_items.sort(key=lambda x: x["swebench_meta"]["difficulty"])

        # Round-robin across repositories to ensure all 12 repos are represented
        repos_order = sorted(by_repo.keys(), key=lambda r: (-len(by_repo[r]), r))
        selected: List[Dict[str, Any]] = []
        round_idx = 0
        while len(selected) < k:
            added_in_round = False
            for r in repos_order:
                if round_idx < len(by_repo[r]):
                    selected.append(by_repo[r][round_idx])
                    added_in_round = True
                    if len(selected) >= k:
                        break
            if not added_in_round:
                break
            round_idx += 1
        return sorted(selected, key=lambda x: x["index"])

    if suite_name == "swebench_smoke5":
        return _stratified_swebench(dev_pool, 5, seed)
    if suite_name == "swebench_dev24":
        return _stratified_swebench(dev_pool, 24, seed)
    if suite_name == "swebench_dev48":
        return _stratified_swebench(dev_pool, 48, seed)
    if suite_name == "swebench_holdout30":
        return _stratified_swebench(ho_pool, 30, seed)
    if suite_name == "swebench_holdout60":
        return _stratified_swebench(ho_pool, 60, seed)

    raise ValueError(f"Unknown SWE-bench suite: {suite_name}")


if __name__ == "__main__":
    bundle = download_and_build_swebench_verified(force_refresh=False)
    print(json.dumps(bundle["statistics"], indent=2, ensure_ascii=False))
