#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Helper CLI Script for the Local `deepswe` Skill (`skills/deepswe/SKILL.md`).
Allows quick validation of MoA architectures on filtered slices of the Official DeepSWE dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
venv_python = os.path.join(BASE_DIR, ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "_version", "v1"))

from local_llm_adk.benchmarks.deepswe_dataset import load_official_deepswe_tasks
from run_official_deepswe_moa_validation import execute_task_across_architectures
from tri_tier_epistemic_shard import TriTierEpistemicShard


def main():
    parser = argparse.ArgumentParser(description="Validate MoA Architectures on Official DeepSWE Tasks")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of DeepSWE tasks to run (default: 5)")
    parser.add_argument("--repo", type=str, default="", help="Filter tasks by repository name (e.g. pandas, tinygrad)")
    parser.add_argument("--track", type=str, choices=["all", "r2e", "v11"], default="all", help="Filter by DeepSWE track")
    args = parser.parse_args()

    tasks = load_official_deepswe_tasks()
    if args.repo:
        tasks = [t for t in tasks if args.repo.lower() in t.repo_name.lower()]
    if args.track == "r2e":
        tasks = [t for t in tasks if "R2E-Gym" in t.source_dataset]
    elif args.track == "v11":
        tasks = [t for t in tasks if "deep-swe v1.1" in t.source_dataset]

    tasks = tasks[: max(1, args.limit)]
    print(f"🔍 Validation DeepSWE sur {len(tasks)} tâche(s) sélectionnée(s)...")

    fd, shard_path = tempfile.mkstemp(suffix="_deepswe_cli.db")
    os.close(fd)
    shard = TriTierEpistemicShard(db_path=shard_path)

    for idx, task in enumerate(tasks, 1):
        res = execute_task_across_architectures(task, shard)
        m00 = res["M00_Baseline_FlatMoA"]
        v5c = res["TopoSupremeOmega_M100_System3_v5 [COLD]"]
        v5w = res["TopoSupremeOmega_M100_System3_v5 [WARM]"]
        print(
            f"[{idx}/{len(tasks)}] {task.task_id} ({task.repo_name})\n"
            f"   • M00 Baseline        : Qualité={m00.quality_score:5.1f} | Composite={m00.composite_score:6.2f} | AST={m00.ast_valid}\n"
            f"   • TopoSupreme_v5 COLD : Qualité={v5c.quality_score:5.1f} | Composite={v5c.composite_score:6.2f} | Sandbox={v5c.sandbox_executed}\n"
            f"   • TopoSupreme_v5 WARM : Qualité={v5w.quality_score:5.1f} | Composite={v5w.composite_score:6.2f} | Latence={v5w.latency_seconds:.5f}s"
        )

    try:
        os.remove(shard_path)
    except Exception:
        pass


if __name__ == "__main__":
    main()
