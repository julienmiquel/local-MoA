#!/usr/bin/env python3
"""
Sequential Benchmark Runner for the 4 Reference Targets on 808 Prompts
------------------------------------------------------------------------
Order of execution requested by user: 3, 4, 2, 1
1. Ref #3: topo_google_adk_supreme_qwen38_moa (Hybrid MoA with neutral personas)
2. Ref #4: topo_supreme_omega_m100_system3_v5 (RSI System-3 Cold-Start)
3. Ref #2: model:qwen2.5:3b (SLM 3B Baseline)
4. Ref #1: model:qwen3.8:27b-q4_K_M (Sovereign 27B Dense Upper Bound)

Harness: moa_bench.py (strict Gemini 3.8 Flash judge, zero leakage, ITT scoring)
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "bin", "python")
if os.path.exists(VENV_PYTHON) and os.path.abspath(sys.executable) != os.path.abspath(VENV_PYTHON):
    os.execv(VENV_PYTHON, [VENV_PYTHON] + sys.argv)

BENCH_SCRIPT = os.path.join(BASE_DIR, ".agents", "skills", "moa-bench-harness", "scripts", "moa_bench.py")
COMPARE_SCRIPT = os.path.join(BASE_DIR, ".agents", "skills", "moa-bench-harness", "scripts", "compare_runs.py")
INDEX_BUILDER = os.path.join(BASE_DIR, "build_rapport_index.py")
LOG_PATH = os.path.join(BASE_DIR, "work", "sequential_references_808.log")

TARGETS = [
    {
        "step": 1,
        "ref_num": 3,
        "name": "Ref #3 — topo_google_adk_supreme_qwen38_moa",
        "type": "arch",
        "target": "topo_google_adk_supreme_qwen38_moa",
        "run_id": "ref3_topo_google_adk_supreme_qwen38_moa_808",
    },
    {
        "step": 2,
        "ref_num": 4,
        "name": "Ref #4 — topo_supreme_omega_m100_system3_v5",
        "type": "arch",
        "target": "topo_supreme_omega_m100_system3_v5",
        "run_id": "ref4_topo_supreme_omega_m100_system3_v5_808",
    },
    {
        "step": 3,
        "ref_num": 2,
        "name": "Ref #2 — model:qwen2.5:3b (SLM 3B Baseline)",
        "type": "model",
        "target": "qwen2.5:3b",
        "run_id": "ref2_mono_qwen25_3b_808",
    },
    {
        "step": 4,
        "ref_num": 1,
        "name": "Ref #1 — model:qwen3.8:27b-q4_K_M (Sovereign 27B Upper Bound)",
        "type": "model",
        "target": "qwen3.8:27b-q4_K_M",
        "run_id": "ref1_mono_qwen38_27b_808",
    },
]


def log(msg: str) -> None:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{now_str}] {msg}"
    print(formatted, flush=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")


def run_target(t: dict) -> bool:
    log(f"▶ Démarrage Étape {t['step']}/4 : {t['name']} (Run ID: {t['run_id']})")
    cmd = [
        VENV_PYTHON,
        BENCH_SCRIPT,
        "run",
        f"--{t['type']}",
        t["target"],
        "--suite",
        "s808",
        "--run-id",
        t["run_id"],
        "--judge",
        "gemini",
        "--workers",
        "1",
    ]
    log(f"  Commande: {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    dur_min = (time.perf_counter() - t0) / 60.0
    if proc.returncode == 0:
        log(f"✓ Étape {t['step']}/4 terminée avec succès en {dur_min:.1f} minutes !")
        return True
    else:
        log(f"✗ Échec à l'étape {t['step']}/4 (code retour: {proc.returncode})")
        return False


def compile_final_report() -> None:
    log("📊 Compilation du rapport comparatif final et synchronisation de l'index...")
    today = datetime.date.today().isoformat()
    report_file = os.path.join(BASE_DIR, "output", f"rapport_comparatif_4_references_stables_808_{today}.md")
    
    # Run compare_runs between Candidates and Sovereign Baseline (#1)
    compare_cmd = [
        VENV_PYTHON,
        COMPARE_SCRIPT,
        "--baseline",
        "ref1_mono_qwen38_27b_808",
        "--candidate",
        "ref3_topo_google_adk_supreme_qwen38_moa_808",
        "--candidate",
        "ref4_topo_supreme_omega_m100_system3_v5_808",
        "--candidate",
        "ref2_mono_qwen25_3b_808",
        "--report",
        report_file,
        "--title",
        "Comparatif 4 Références Stables AlpacaEval 808 (MoA Corrigé vs Baselines Mono-Modèles & RSI)",
    ]
    subprocess.run(compare_cmd)
    subprocess.run([VENV_PYTHON, INDEX_BUILDER])
    log(f"✓ Rapport final généré et indexé : {os.path.relpath(report_file, BASE_DIR)}")


def main():
    log("🚀 ==========================================================================")
    log("🚀 LANCEMENT DE LA SÉQUENCE DES 4 RÉFÉRENCES STABLES (Corpus AlpacaEval 808)")
    log("🚀 Ordre : 3 (MoA 27B+3B), 4 (RSI System3 Cold), 2 (SLM 3B), 1 (Dense 27B)")
    log("🚀 ==========================================================================")

    for t in TARGETS:
        ok = run_target(t)
        if not ok:
            log(f"⚠️ Alerte : Interruption ou échec lors de {t['name']}. Poursuite des suivantes...")

    compile_final_report()
    log("🎉 TOUTES LES ÉTAPES SONT TERMINÉES !")


if __name__ == "__main__":
    main()
