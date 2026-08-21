#!/usr/bin/env python3
"""
Official AlpacaEval Full Dataset (805 Instructions) Benchmark Runner.
---------------------------------------------------------------------
Executes the #1 champion architecture (Topo CoT 2 : Speculative CoT-Scaffold Cascaded MoA)
via OllamaMixtureOfAgents on the official tatsu-lab/alpaca_eval dataset (805 instructions).
Persists progressive outputs into output/official_alpaca_eval_predictions_topo_cot_2.json.
"""

import json
import os
import sys
import time
import urllib.request
from datetime import datetime
from typing import Any, Dict, List

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.models.ollama import OllamaMixtureOfAgents

OFFICIAL_DATASET_URL = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/raw/main/alpaca_eval.json"
DATASET_CACHE_PATH = "data/official_alpaca_eval_805.json"
OUTPUT_PREDICTIONS_PATH = "output/official_alpaca_eval_predictions_topo_cot_2.json"
PROGRESS_SUMMARY_PATH = "output/official_alpaca_eval_progress.json"


def download_official_dataset() -> List[Dict[str, Any]]:
    """Downloads and caches the official 805-instruction AlpacaEval dataset."""
    os.makedirs(os.path.dirname(DATASET_CACHE_PATH), exist_ok=True)
    if os.path.exists(DATASET_CACHE_PATH):
        print(f"📖 Chargement du dataset officiel depuis le cache local : {DATASET_CACHE_PATH}")
        with open(DATASET_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"🌐 Téléchargement du dataset officiel AlpacaEval depuis {OFFICIAL_DATASET_URL}...")
    req = urllib.request.Request(OFFICIAL_DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    with open(DATASET_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ Dataset officiel sauvegardé ({len(data)} instructions) dans : {DATASET_CACHE_PATH}")
    return data


def load_existing_predictions() -> List[Dict[str, Any]]:
    """Loads existing predictions if resuming a previous run."""
    if os.path.exists(OUTPUT_PREDICTIONS_PATH):
        try:
            with open(OUTPUT_PREDICTIONS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_predictions(predictions: List[Dict[str, Any]], total: int, elapsed: float):
    """Progressively saves results to avoid losing work."""
    os.makedirs(os.path.dirname(OUTPUT_PREDICTIONS_PATH), exist_ok=True)
    with open(OUTPUT_PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    summary = {
        "architecture": "topo_cot_2_speculative_scaffold_moa",
        "completed": len(predictions),
        "total": total,
        "completion_percent": round((len(predictions) / max(1, total)) * 100.0, 2),
        "total_elapsed_seconds": round(elapsed, 2),
        "avg_latency_per_instruction_s": round(elapsed / max(1, len(predictions)), 2),
        "last_updated": datetime.now().isoformat(),
    }
    with open(PROGRESS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def main():
    print("=" * 90)
    print("🚀 EXÉCUTION DU DATASET OFFICIEL COMPLET ALPACAEVAL (805 INSTRUCTIONS)")
    print("=" * 90)

    # 1. Download/load official AlpacaEval dataset
    dataset = download_official_dataset()
    total_instructions = len(dataset)
    print(f"📊 Nombre total d'instructions à traiter : {total_instructions}")

    # 2. Instantiate Topo CoT 2 Champion via OllamaMixtureOfAgents
    print("\n👑 Instanciation de l'architecture Topo CoT 2 via OllamaMixtureOfAgents :")
    moa = OllamaMixtureOfAgents.from_moa("topo_cot_2_speculative_scaffold_moa")
    print(f"   • MoA Backend ID: {moa.moa_id}")
    print(f"   • Modèle : {moa.model}")

    # 3. Check for existing progress (resumable runner)
    predictions = load_existing_predictions()
    processed_instructions = {p.get("instruction", "") for p in predictions}
    print(f"   • Déjà traitées précédemment : {len(predictions)} / {total_instructions}")

    # 4. Sequential inference on Metal MPS
    t0_global = time.perf_counter()
    count_new = 0

    print("\n⚡ Début de l'inférence sur Apple Silicon Metal MPS :")
    for idx, item in enumerate(dataset, 1):
        instruction = item.get("instruction", "")
        if not instruction or instruction in processed_instructions:
            continue

        dataset_origin = item.get("dataset", "alpaca_eval")
        t_start = time.perf_counter()

        # Direct invocation via OllamaMixtureOfAgents
        response_text = moa.invoke(instruction)
        lat = round(time.perf_counter() - t_start, 2)

        pred_entry = {
            "instruction": instruction,
            "output": response_text,
            "generator": "topo_cot_2_speculative_scaffold_moa",
            "dataset": dataset_origin,
            "latency_seconds": lat,
            "output_length": len(response_text),
            "timestamp": datetime.now().isoformat(),
        }
        predictions.append(pred_entry)
        processed_instructions.add(instruction)
        count_new += 1

        elapsed_total = time.perf_counter() - t0_global
        avg_lat = elapsed_total / count_new
        remaining = (total_instructions - len(predictions)) * avg_lat

        print(
            f"[{len(predictions)}/{total_instructions}] "
            f"({lat:.2f}s | Moy: {avg_lat:.2f}s | Reste estimé: {remaining/60:.1f}m) : "
            f"{instruction[:65]}...",
            flush=True,
        )

        # Periodic progressive save every 2 instructions
        if count_new % 2 == 0 or len(predictions) == total_instructions:
            save_predictions(predictions, total_instructions, elapsed_total)

    total_time = time.perf_counter() - t0_global
    save_predictions(predictions, total_instructions, total_time)

    print("\n" + "=" * 90)
    print("✨ EXÉCUTION DU DATASET OFFICIEL ALPACAEVAL TERMINÉE !")
    print(f"• Instructions totales : {len(predictions)} / {total_instructions}")
    print(f"• Temps total          : {total_time/60:.2f} minutes")
    print(f"• Latence moyenne      : {total_time/max(1, count_new):.2f}s par instruction")
    print(f"• Prédictions sauvées  : {OUTPUT_PREDICTIONS_PATH}")
    print("=" * 90)


if __name__ == "__main__":
    main()
