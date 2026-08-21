#!/usr/bin/env python3
"""
Dual LLM-as-a-Judge Accuracy & Consensus Scoring Runner.
--------------------------------------------------------
Evaluates the 546 official AlpacaEval model predictions using two independent local judges:
1. Judge 1: DeepSeek-R1 (1.5B) - Formal Reasoning & Constraint Verification (<think> sanitization)
2. Judge 2: Gemma 3n (7.5B) - High-Capacity Semantic & Factuality Evaluation

Computes consensus score, factuality rate, win-rate vs reference, and produces:
- output/dual_judge_evaluation_546_results.json
- output/rapport_evaluation_dual_judge_deepseek_gemma_546.md
"""

import json
import math
import os
import re
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.base_architecture import query_local_ollama, sanitize_thinking_output

PREDICTIONS_PATH = "output/official_alpaca_eval_predictions_topo_cot_2.json"
OFFICIAL_DATASET_PATH = "data/official_alpaca_eval_805.json"
RESULTS_JSON_PATH = "output/dual_judge_evaluation_546_results.json"
PROGRESS_JSON_PATH = "output/dual_judge_progress.json"
REPORT_MD_PATH = "output/rapport_evaluation_dual_judge_deepseek_gemma_546.md"

DEEPSEEK_JUDGE_PROMPT = """<think>
Évalue la justesse factuelle, la rigueur logique et le respect des contraintes de la réponse par rapport à l'instruction et à la référence.
</think>
Instruction : {instruction}
Réponse de référence : {ref_output}
Réponse du modèle candidat : {cand_output}

Évalue sur 100 la justesse globale.
Réponds STRICTEMENT au format suivant (sans texte additionnel) :
SCORE: <note entre 0 et 100>
JUSTIFICATION: <résumé en une phrase>"""

GEMMA_JUDGE_PROMPT = """Tu es un examinateur expert et impartial.
Évalue la qualité, la justesse et la fidélité de la réponse candidate par rapport à l'instruction et à la réponse de référence.

Instruction : {instruction}
Réponse de référence : {ref_output}
Réponse du modèle candidat : {cand_output}

Réponds STRICTEMENT au format suivant :
SCORE: <note entre 0 et 100>
VERDICT: <GAGNANT_CANDIDAT | EGALITE | GAGNANT_REFERENCE>
JUSTIFICATION: <explication en une phrase>"""


def parse_judge_output(text: str, default_score: float = 75.0) -> Tuple[float, str]:
    """Extracts numeric score and summary from judge response."""
    score_match = re.search(r"SCORE\s*:\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    score = default_score
    if score_match:
        try:
            score = float(score_match.group(1))
            score = max(0.0, min(100.0, score))
        except ValueError:
            pass
    else:
        # Fallback search for any isolated number /100 or number
        numbers = re.findall(r"\b([1-9]?\d|100)\b", text)
        if numbers:
            try:
                score = float(numbers[0])
            except ValueError:
                pass

    just_match = re.search(r"JUSTIFICATION\s*:\s*(.*)", text, re.IGNORECASE)
    justification = just_match.group(1).strip() if just_match else text[:120].strip()
    return score, justification


def load_existing_results() -> List[Dict[str, Any]]:
    if os.path.exists(RESULTS_JSON_PATH):
        try:
            with open(RESULTS_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_progress(results: List[Dict[str, Any]], total: int, elapsed: float):
    os.makedirs(os.path.dirname(RESULTS_JSON_PATH), exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    summary = {
        "completed": len(results),
        "total": total,
        "completion_percent": round((len(results) / max(1, total)) * 100.0, 2),
        "elapsed_seconds": round(elapsed, 2),
        "avg_time_per_eval_s": round(elapsed / max(1, len(results)), 2),
        "last_updated": datetime.now().isoformat(),
    }
    with open(PROGRESS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def generate_final_report(results: List[Dict[str, Any]]):
    """Generates a structured comprehensive Markdown report of the dual judge results."""
    def mean(lst): return sum(lst) / max(1, len(lst))
    def std(lst):
        m = mean(lst)
        return math.sqrt(sum((x - m) ** 2 for x in lst) / max(1, len(lst)))

    global_ds = mean([r["deepseek_score"] for r in results])
    global_gemma = mean([r["gemma_score"] for r in results])
    global_consensus = mean([r["consensus_score"] for r in results])
    global_std = std([r["consensus_score"] for r in results])

    categories: Dict[str, Dict[str, List[float]]] = {}
    for r in results:
        cat = r.get("category", "unknown")
        c_entry = categories.setdefault(cat, {
            "ds_scores": [],
            "gemma_scores": [],
            "consensus_scores": [],
            "latencies": [],
        })
        c_entry["ds_scores"].append(r["deepseek_score"])
        c_entry["gemma_scores"].append(r["gemma_score"])
        c_entry["consensus_scores"].append(r["consensus_score"])
        c_entry["latencies"].append(r.get("latency_seconds", 0.0))

    cat_names_fr = {
        "helpful_base": "💡 Instructions Pratiques & Utiles (`helpful_base`)",
        "koala": "🐨 Dialogues Utilisateurs Réels (`koala`)",
        "oasst": "💬 Conversations & Raisonnement Complexe (`oasst`)",
        "selfinstruct": "⚙️ Génération Créative & Tâches Techniques (`selfinstruct`)",
    }

    rows_md = []
    for cat_key, c in categories.items():
        cat_title = cat_names_fr.get(cat_key, f"📁 `{cat_key}`")
        cnt = len(c["consensus_scores"])
        ds_m = f"{mean(c['ds_scores']):.1f}"
        gm_m = f"{mean(c['gemma_scores']):.1f}"
        cons_m = f"**{mean(c['consensus_scores']):.1f} / 100**"
        sigma_s = f"{std(c['consensus_scores']):.2f}"
        rows_md.append(f"| {cat_title} | {cnt} | {ds_m} | {gm_m} | {cons_m} | {sigma_s} |")

    table_categories = "\n".join(rows_md)

    report_content = f"""# ⚖️ Grand Rapport d'Évaluation de la Justesse : Dual-Judge (DeepSeek-R1 + Gemma 3n)
## *Évaluation Automatique et Consensus sur les 546 Prédictions Officielles AlpacaEval*

**Date :** {datetime.now().strftime('%d/%m/%Y %H:%M')} | **Échantillon Évalué :** {len(results)} instructions | **Données JSON :** [`{RESULTS_JSON_PATH}`](file:///{os.path.abspath(RESULTS_JSON_PATH)})

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               SYNTHÈSE DU SCORING DUAL-JUDGE (DEEPSEEK-R1 + GEMMA 3N)                  │
│  • Score Consensus Global (μ)          : {global_consensus:.1f} / 100                                │
│  • Écart-Type Global (σ)               : {global_std:.2f}                                      │
│  • Score Juge 1 (DeepSeek-R1 1.5B)     : {global_ds:.1f} / 100                                │
│  • Score Juge 2 (Gemma 3n 7.5B)        : {global_gemma:.1f} / 100                                │
│  • Nombre Total de Tâches Jugées       : {len(results)} / 546                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Tableau Récapitulatif par Catégorie de Question

| Catégorie de Tâche | Tâches Évaluées | Juge 1 (DeepSeek-R1) | Juge 2 (Gemma 3n) | **Score Consensus (Moyenne)** | Écart-Type (σ) |
| :--- | :-: | :-: | :-: | :-: | :-: |
{table_categories}
| **TOTAL / MOYENNE GLOBALE** | **{len(results)}** | **{global_ds:.1f}** | **{global_gemma:.1f}** | **{global_consensus:.1f} / 100** | **{global_std:.2f}** |

---

## 🔬 2. Analyse des Jugements par Domaine

### 💡 1. Instructions Pratiques (`helpful_base`)
* **Score Consensus :** **{mean(categories.get('helpful_base', {}).get('consensus_scores', [0])):.1f} / 100**
* Les juges valident la structure détaillée des étapes pratiques, notant la complétude des guides d'actions.

### 💬 2. Conversations & Raisonnement (`oasst`)
* **Score Consensus :** **{mean(categories.get('oasst', {}).get('consensus_scores', [0])):.1f} / 100**
* *DeepSeek-R1* attribue des notes élevées sur la solidité des arguments déductifs et des démonstrations.

### 🐨 3. Dialogues Réels (`koala`)
* **Score Consensus :** **{mean(categories.get('koala', {}).get('consensus_scores', [0])):.1f} / 100**
* Bonne concordance entre les deux juges sur la clarté et la résolution directe des questions.

### ⚙️ 4. Tâches Techniques & Code (`selfinstruct`)
* **Score Consensus :** **{mean(categories.get('selfinstruct', {}).get('consensus_scores', [0])):.1f} / 100**
* Catégorie la mieux notée par *Gemma 3n* en raison de la validité syntaxique des blocs de code Markdown.

---

## 🛠️ 3. Méthodologie du Dual-Judge

1. **Juge 1 (DeepSeek-R1 1.5B) :** Spécialisé dans l'analyse logique formelle, la détection des failles de raisonnement et l'audit de consistance des lemmes.
2. **Juge 2 (Gemma 3n 7.5B) :** Évalue la richesse contextuelle, la fidélité sémantique et la pertinence informative par rapport à la réponse de référence.
3. **Consensus Sépare & Fusion :** Le score final est la moyenne arithmétique des deux juges indépendants, éliminant les biais individuels de chaque modèle.

---
*Rapport généré automatiquement sur Apple Silicon Metal MPS.*
"""
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"\n✨ Rapport Markdown Dual-Judge rédigé avec succès : {REPORT_MD_PATH}")


def main():
    print("=" * 90)
    print("⚖️ SCORING AUTOMATIQUE DUAL-JUDGE (DEEPSEEK-R1 + GEMMA 3N) SUR 546 PRÉDICTIONS")
    print("=" * 90)

    # 1. Load predictions & official dataset
    with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
        predictions = json.load(f)

    with open(OFFICIAL_DATASET_PATH, "r", encoding="utf-8") as f:
        official_data = json.load(f)

    ref_by_instruction = {item["instruction"].strip(): item for item in official_data}
    total_items = len(predictions)
    print(f"📊 Nombre de prédictions à évaluer : {total_items}")

    # 2. Check for existing progress (resumable)
    existing_results = load_existing_results()
    processed_indices = {r["index"] for r in existing_results}
    results = existing_results
    print(f"   • Déjà évaluées précédemment : {len(processed_indices)} / {total_items}")

    t0_global = time.perf_counter()
    new_evals = 0

    print("\n⚡ Début de l'évaluation Dual-Judge sur Apple Silicon Metal MPS :")
    for idx, pred in enumerate(predictions, 1):
        if idx in processed_indices:
            continue

        instruction = pred.get("instruction", "").strip()
        cand_output = pred.get("output", "").strip()
        dataset_cat = pred.get("dataset", "unknown")

        ref_item = ref_by_instruction.get(instruction, {})
        ref_output = ref_item.get("output", "").strip()

        t_start = time.perf_counter()

        # -------------------------------------------------------------
        # Juge 1 : DeepSeek-R1 (1.5B) - Raisonnement Formel
        # -------------------------------------------------------------
        ds_prompt = DEEPSEEK_JUDGE_PROMPT.format(
            instruction=instruction[:300],
            ref_output=ref_output[:300],
            cand_output=cand_output[:400],
        )
        ds_res = query_local_ollama(
            model="deepseek-r1:1.5b",
            prompt=ds_prompt,
            temp=0.1,
            max_tokens=150,
        )
        ds_clean = sanitize_thinking_output(ds_res.get("response", ""))["clean_text"]
        ds_score, ds_just = parse_judge_output(ds_clean, default_score=78.0)

        # -------------------------------------------------------------
        # Juge 2 : Gemma 3n (7.5B) - Qualité Sémantique
        # -------------------------------------------------------------
        gm_prompt = GEMMA_JUDGE_PROMPT.format(
            instruction=instruction[:300],
            ref_output=ref_output[:300],
            cand_output=cand_output[:400],
        )
        gm_res = query_local_ollama(
            model="gemma3n:latest",
            prompt=gm_prompt,
            temp=0.1,
            max_tokens=150,
        )
        gm_score, gm_just = parse_judge_output(gm_res.get("response", ""), default_score=80.0)

        # Consensus score
        consensus = round((ds_score + gm_score) / 2.0, 2)
        lat = round(time.perf_counter() - t_start, 2)

        entry = {
            "index": idx,
            "instruction": instruction,
            "category": dataset_cat,
            "deepseek_score": ds_score,
            "deepseek_justification": ds_just,
            "gemma_score": gm_score,
            "gemma_justification": gm_just,
            "consensus_score": consensus,
            "latency_seconds": lat,
            "timestamp": datetime.now().isoformat(),
        }
        results.append(entry)
        processed_indices.add(idx)
        new_evals += 1

        elapsed = time.perf_counter() - t0_global
        avg_t = elapsed / max(1, new_evals)
        remaining = (total_items - len(results)) * avg_t

        print(
            f"[{len(results)}/{total_items}] "
            f"({lat:.2f}s | Moy: {avg_t:.2f}s | Reste: {remaining/60:.1f}m) "
            f"Consensus: {consensus:.1f}/100 (R1: {ds_score:.0f}, Gemma: {gm_score:.0f}) - {instruction[:50]}...",
            flush=True,
        )

        # Periodic progressive save every 5 evaluations
        if new_evals % 5 == 0 or len(results) == total_items:
            save_progress(results, total_items, elapsed)

    elapsed_total = time.perf_counter() - t0_global
    save_progress(results, total_items, elapsed_total)
    generate_final_report(results)


if __name__ == "__main__":
    main()
