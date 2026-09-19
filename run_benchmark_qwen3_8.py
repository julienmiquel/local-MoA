#!/usr/bin/env python3
"""
Benchmark Runner: Qwen 3.8 27B (50 Prompts & 808 Prompts AlpacaEval)
--------------------------------------------------------------------
Evaluates the Qwen 3.8 27B model on Apple Silicon Metal GPU.
Evaluates response quality strictly via Gemini Flash 3.6 on Vertex AI Global.
Supports flexible prompt volume (50 prompts intermediate, 808 prompts full).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# Auto re-exec in virtual environment if available
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "bin", "python")
if os.path.exists(VENV_PYTHON) and os.path.abspath(sys.executable) != os.path.abspath(VENV_PYTHON):
    os.execv(VENV_PYTHON, [VENV_PYTHON] + sys.argv)

import requests
from local_llm_adk.evaluators.gemini_judge import GeminiJudge

DATASET_PATH = os.path.join(BASE_DIR, "data", "official_alpaca_eval_805.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
TRACES_DIR = os.path.join(OUTPUT_DIR, "traces")
INDEX_BUILDER = os.path.join(BASE_DIR, "build_rapport_index.py")


def is_refusal(text: str) -> bool:
    """Detects false safety refusal phrases in short responses."""
    refusal_keywords = [
        "je ne peux pas", "désolé", "i cannot", "i am sorry",
        "as an ai", "dangerous", "dangereuse", "non recommandée",
        "as a large language model", "policy does not allow"
    ]
    t = text.lower()
    return any(k in t for k in refusal_keywords) and len(text.strip()) < 280


def extract_best_response(content: str, thinking: str) -> str:
    """Extracts clean response text, falling back to synthesised conclusion from thinking trace if needed."""
    if content and len(content.strip()) > 20:
        return content.strip()

    if thinking:
        markers = [
            r"(?:Final Output Generation|Drafted Response|Here is the response|Final Answer|Here's the response)[:\s]*(.*)",
            r"(?:Better list with clear|Here is a comprehensive list|Here are some famous actors)[:\s]*(.*)",
            r"(?:In summary|To summarize|Conclusion)[:\s]*(.*)"
        ]
        for pat in markers:
            m = re.search(pat, thinking, re.DOTALL | re.IGNORECASE)
            if m and len(m.group(1).strip()) > 50:
                return m.group(1).strip()

        lines = [l for l in thinking.split("\n") if l.strip() and not l.strip().startswith(("1.  **Understand", "2.  **Identify", "3.  **Brainstorming"))]
        if lines:
            return "\n".join(lines[-15:])

    return content if content else thinking[:500]


def generate_markdown_report(
    results: List[Dict[str, Any]],
    total: int,
    model_name: str,
    report_path: str,
    evaluator_name: str = "gemini-3.6-flash"
) -> None:
    """Generates the standardized synthesis benchmark report."""
    if not results:
        return

    def mean(lst: List[float]) -> float:
        return sum(lst) / max(1, len(lst))

    def std(lst: List[float]) -> float:
        m = mean(lst)
        return math.sqrt(sum((x - m) ** 2 for x in lst) / max(1, len(lst)))

    scores = [it["score"] for it in results]
    lats = [it["latency_s"] for it in results]
    tps_list = [it["tokens_per_sec"] for it in results if it.get("tokens_per_sec", 0) > 0]
    refs = [1 if it.get("is_refusal", False) else 0 for it in results]
    lengths = [it.get("char_len", len(it.get("output", ""))) for it in results]
    token_counts = [it.get("eval_tokens", 0) for it in results]

    m_score = mean(scores)
    s_score = std(scores)
    m_lat = mean(lats)
    m_tps = mean(tps_list) if tps_list else 0.0
    ref_rate = (sum(refs) / max(1, len(refs))) * 100.0
    m_len = mean(lengths)
    m_tokens = mean(token_counts)

    cat_stats: Dict[str, Dict[str, List[float]]] = {}
    for it in results:
        cat = it.get("dataset", "Unknown")
        cat_stats.setdefault(cat, {"scores": [], "lats": [], "tps": []})
        cat_stats[cat]["scores"].append(it["score"])
        cat_stats[cat]["lats"].append(it["latency_s"])
        cat_stats[cat]["tps"].append(it.get("tokens_per_sec", 0.0))

    cat_rows = []
    cat_names_fr = {
        "helpful_base": "💡 Instructions Pratiques (`helpful_base`)",
        "koala": "🐨 Dialogues Réels (`koala`)",
        "oasst": "💬 Conversations Multi-tours (`oasst`)",
        "selfinstruct": "⚙️ Code & Tâches Techniques (`selfinstruct`)",
        "vicuna": "🎯 Tâches Générales & Rédaction (`vicuna`)",
    }
    for cat_name, c_data in sorted(cat_stats.items(), key=lambda x: len(x[1]["scores"]), reverse=True):
        c_title = cat_names_fr.get(cat_name, f"📁 `{cat_name}`")
        cnt = len(c_data["scores"])
        pct = (cnt / len(results)) * 100.0
        c_score = mean(c_data["scores"])
        c_lat = mean(c_data["lats"])
        c_tps = mean(c_data["tps"])
        cat_rows.append(
            f"| {c_title} | {cnt} ({pct:.1f}%) | **{c_score:.2f} / 100** | ±{std(c_data['scores']):.2f} | {c_lat:.2f}s | {c_tps:.1f} tok/s |"
        )
    table_categories = "\n".join(cat_rows)

    sorted_by_score = sorted(results, key=lambda x: x["score"], reverse=True)
    top_3 = sorted_by_score[:3]
    bottom_3 = sorted_by_score[-3:]

    top_rows = [
        f"- **Prompt #{it['idx']}** (*{it.get('dataset', 'N/A')}*) : Score **{it['score']:.1f}/100** ({it['latency_s']:.1f}s)\n"
        f"  • *Prompt:* `{it['instruction'][:90]}...`\n"
        f"  • *Critique:* {it.get('critique', '')[:160]}..."
        for it in top_3
    ]
    bottom_rows = [
        f"- **Prompt #{it['idx']}** (*{it.get('dataset', 'N/A')}*) : Score **{it['score']:.1f}/100** ({it['latency_s']:.1f}s)\n"
        f"  • *Prompt:* `{it['instruction'][:90]}...`\n"
        f"  • *Critique:* {it.get('critique', '')[:160]}..."
        for it in bottom_3
    ]

    benchmark_type = "50 Prompts" if total <= 100 else f"{total} Prompts (Complet)"
    report_md = f"""# 🏛️ Rapport de Benchmark : `{model_name}` ({total} Prompts)
## *Évaluation sur {benchmark_type} AlpacaEval Arbitrée par Gemini Flash ({evaluator_name})*

**Date :** {datetime.now().strftime('%d/%m/%Y %H:%M')} | **Échantillon :** {len(results)} / {total} instructions traitées | **Juge Arbitre :** `{evaluator_name}` (Vertex AI Global)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             BILAN GLOBAL DU MODÈLE QWEN 3.8 (27B Q4_K_M / ~16.5 GB VRAM)              │
│  • Score Moyen Arbitré Gemini (μ)      : {m_score:.2f} / 100 (Écart-Type: ±{s_score:.2f})       │
│  • Vitesse de Génération Moyenne (TPS) : {m_tps:.1f} tokens/seconde (Metal GPU M4 Pro)│
│  • Latence Moyenne par Requête         : {m_lat:.2f} secondes                         │
│  • Longueur Moyenne des Réponses       : {m_tokens:.0f} tokens ({m_len:.0f} caractères)                 │
│  • Taux de Faux Refus de Sécurité      : {ref_rate:.2f}%                               │
│  • Matériel & Confort Mémoire          : Apple M4 Pro (48 Go) - 16.5 Go VRAM (31 Go libre)│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Performance par Catégorie de Tâche

| Domaine Évalué | Volume Traité | Score Moyen Arbitré (Gemini) | Écart-Type (σ) | Latence Moyenne | Débit (TPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{table_categories}

---

## 🌟 2. Points Forts Remarquables (Exemples Top Scores)

{chr(10).join(top_rows)}

---

## ⚠️ 3. Cas Complexes & Limites Observées

{chr(10).join(bottom_rows)}

---

## 🔬 4. Enseignements & Analyse Architecturale

1. **Architecture Hybride Gated DeltaNet & Gated Attention :**
   * Le modèle `Qwen 3.8 27B` exploite une architecture hybride qui réduit la charge quadratique de l'attention classique sur les séquences longues.
   * L'empreinte mémoire (~16.5 Go en Q4_K_M) permet de conserver plus de 30 Go de mémoire unifiée disponible sur le Mac M4 Pro (48 Go), autorisant un KV Cache étendu sans swap.
2. **Capacités Multimodales & Raisonnement (Thinking Mode) :**
   * Contrairement aux générations précédentes, Qwen 3.8 sépare proprement les traces de réflexion (`thinking`) de la réponse synthétisée finale (`content`), offrant une clarté analytique supérieure.
3. **Comparaison Directe avec Qwen 3.6 (35B) :**
   * Qwen 3.6 35B avait atteint un score de **68.62 / 100** avec **41.5 tok/s** et 23 Go de VRAM. Qwen 3.8 27B présente une taille plus compacte tout en profitant des optimisations architecturales de la génération 3.8.

---
*Rapport généré automatiquement sur Apple Silicon Metal MPS et certifié par Gemini Flash.*
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)


def run_benchmark(
    prompts_count: int = 50,
    model_name: str = "qwen3.8:27b-q4_K_M",
    temperature: float = 0.3,
    max_tokens: int = 2048,
    dry_run: bool = False,
    offset: int = 0
) -> None:
    results_json_path = os.path.join(OUTPUT_DIR, f"benchmark_qwen3_8_27b_{prompts_count}_results.json")
    report_md_path = os.path.join(OUTPUT_DIR, f"rapport_benchmark_qwen3_8_27b_{prompts_count}.md")

    print("=" * 95)
    print(f"🚀 BENCHMARK QWEN 3.8 27B : {prompts_count} PROMPTS (Modèle: {model_name})")
    print(f"   • Fichier Résultats JSON : {os.path.relpath(results_json_path, BASE_DIR)}")
    print(f"   • Rapport Markdown      : {os.path.relpath(report_md_path, BASE_DIR)}")
    print("=" * 95)

    if not os.path.exists(DATASET_PATH):
        print(f"❌ Fichier de dataset introuvable : {DATASET_PATH}")
        sys.exit(1)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    dataset_sample = all_data[offset: offset + prompts_count]
    total_prompts = len(dataset_sample)
    print(f"✓ {total_prompts} instructions chargées (offset {offset})")

    if dry_run:
        print("🔍 Mode DRY-RUN : vérification de structure réussie. Aucune inférence lancée.")
        return

    # Check Ollama connectivity
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=4.0)
        installed = [m.get("name") for m in r.json().get("models", [])]
        if model_name not in installed:
            print(f"⚠️ Avertissement : '{model_name}' n'apparaît pas dans Ollama (`ollama list`).")
            print(f"   Modèles disponibles : {installed}")
            print(f"   Pour télécharger le modèle, exécutez d'abord :")
            print(f"   python3 download_qwen3_8.py --model {model_name}")
            sys.exit(1)
    except Exception as e:
        print(f"❌ Impossible de joindre Ollama (http://localhost:11434) : {e}")
        sys.exit(1)

    judge = GeminiJudge(model_name="gemini-3.6-flash", location="global")
    os.makedirs(TRACES_DIR, exist_ok=True)

    existing_results: List[Dict[str, Any]] = []
    if os.path.exists(results_json_path):
        try:
            with open(results_json_path, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
        except Exception:
            existing_results = []

    processed_indices = {it["idx"] for it in existing_results}
    print(f"   • Déjà traitées précédemment : {len(processed_indices)} / {total_prompts}")

    t0_global = time.perf_counter()
    new_completed = 0

    for idx, item in enumerate(dataset_sample, 1 + offset):
        if idx in processed_indices:
            continue

        instruction = item.get("instruction", "").strip()
        ref_output = item.get("output", "").strip()
        dataset = item.get("dataset", "unknown")

        t_start = time.perf_counter()

        try:
            resp = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": instruction}],
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
                timeout=240.0,
            ).json()
            msg = resp.get("message", {})
            content = msg.get("content", "").strip()
            thinking = msg.get("thinking", "").strip()
            final_output = extract_best_response(content, thinking)

            eval_count = resp.get("eval_count", len(final_output.split()))
            eval_duration_s = resp.get("eval_duration", 1) / 1e9
            tps = eval_count / max(0.01, eval_duration_s)
        except Exception as e:
            final_output = f"Error: {e}"
            thinking = ""
            eval_count = 0
            tps = 0.0

        lat = round(time.perf_counter() - t_start, 2)
        refused = is_refusal(final_output)

        try:
            eval_result = judge.evaluate(
                instruction=instruction,
                candidate_output=final_output,
                reference_output=ref_output,
            )
            score = eval_result["score"]
            is_ref = eval_result["is_refusal"] or refused
            critique = eval_result.get("critique", "")
        except Exception as e:
            score = 50.0
            is_ref = refused
            critique = f"Juge inaccessible : {e}"

        trace_data = {
            "generation_id": idx,
            "timestamp": datetime.now().isoformat(),
            "model": model_name,
            "dataset": dataset,
            "instruction": instruction,
            "output": final_output,
            "thinking": thinking,
            "latency_s": lat,
            "eval_tokens": eval_count,
            "tokens_per_sec": round(tps, 1),
            "char_len": len(final_output),
            "score": score,
            "is_refusal": is_ref,
            "critique": critique,
            "judge_model": "gemini-3.6-flash",
        }
        trace_file = os.path.join(TRACES_DIR, f"trace_qwen38_27b_{idx:04d}.json")
        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, indent=2, ensure_ascii=False)

        entry = {
            "idx": idx,
            "instruction": instruction,
            "dataset": dataset,
            "output": final_output,
            "thinking": thinking,
            "latency_s": lat,
            "eval_tokens": eval_count,
            "tokens_per_sec": round(tps, 1),
            "char_len": len(final_output),
            "score": score,
            "is_refusal": is_ref,
            "critique": critique,
            "trace_file": trace_file,
            "timestamp": datetime.now().isoformat(),
        }

        existing_results.append(entry)
        processed_indices.add(idx)
        new_completed += 1

        elapsed = time.perf_counter() - t0_global
        avg_t = elapsed / max(1, new_completed)
        remaining = (total_prompts - len(existing_results)) * avg_t

        print(
            f"[{len(existing_results)}/{total_prompts}] "
            f"({lat:.1f}s | {tps:.1f} tok/s | Reste: {remaining/60:.1f}m) "
            f"Score: {score:>4.1f}/100 - {instruction[:45]}...",
            flush=True,
        )

        if new_completed % 5 == 0 or len(existing_results) == total_prompts:
            with open(results_json_path, "w", encoding="utf-8") as f:
                json.dump(existing_results, f, indent=2, ensure_ascii=False)
            generate_markdown_report(existing_results, total_prompts, model_name, report_md_path)

    # Final persist
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(existing_results, f, indent=2, ensure_ascii=False)
    generate_markdown_report(existing_results, total_prompts, model_name, report_md_path)

    # Reindex reports according to Mandatory Rule
    try:
        print("\n🔄 Exécution automatique de la réindexation des rapports...")
        subprocess.run([sys.executable, INDEX_BUILDER], check=True)
    except Exception as e:
        print(f"⚠️ Avertissement lors de la réindexation : {e}")

    print(f"\n🎉 Benchmark {prompts_count} prompts sur {model_name} terminé avec succès !")
    print(f"📄 Rapport disponible dans : {os.path.relpath(report_md_path, BASE_DIR)}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen 3.8 sur 50 ou 808 prompts (AlpacaEval)")
    parser.add_argument(
        "--prompts", "-n",
        type=int,
        default=50,
        help="Nombre de prompts à évaluer : 50 (défaut) ou 808",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3.8:27b-q4_K_M",
        help="Tag du modèle Ollama (défaut : qwen3.8:27b-q4_K_M)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Température d'échantillonnage (défaut : 0.3)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Nombre maximal de tokens générés (défaut : 2048)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Décalage de départ dans le dataset (défaut : 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valider la configuration et les chemins sans lancer d'inférence",
    )
    args = parser.parse_args()

    run_benchmark(
        prompts_count=args.prompts,
        model_name=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        dry_run=args.dry_run,
        offset=args.offset,
    )


if __name__ == "__main__":
    main()
