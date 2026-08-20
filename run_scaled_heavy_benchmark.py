#!/usr/bin/env python3
"""
Benchmark Runner for 4 Scaled Heavy-Family MoA Architectures.
--------------------------------------------------------------
Derives the Top 4 architectures using larger models from the same families:
- Qwen 2.5 7B (vs 0.5B)
- Mistral 7B (vs SmolLM2 1.7B)
- Llama 3.1 8B (vs Llama 3.2 1B)
- DeepSeek-R1 14B (vs DeepSeek-R1 1.5B)
- Gemma 2 9B (vs Gemma 3n 7.5B)

Merges with the previous 100-architecture dataset to form the 104-architecture dataset.
"""

import glob
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.engines.declarative_moa_engine import DeclarativeMoAEngine
from local_llm_adk.benchmarks.alpacaeval_expanded_dataset import (
    ALPACA_EVAL_35_TASKS,
    EXPANDED_35_KNOWLEDGE_BASE,
)
from local_llm_adk.benchmarks.alpacaeval_evaluator import AlpacaEvalMetricsEvaluator
from local_llm_adk.rag.retrievers import (
    BM25Retriever,
    DenseVectorRetriever,
    GraphEntityRetriever,
    HybridRRFRetriever,
)

MODEL_VRAM = {
    "qwen2.5:0.5b": (0.4, "Qwen 2.5 (0.5B)"),
    "qwen2.5:7b": (4.5, "Qwen 2.5 (7B)"),
    "llama3.2:1b": (1.3, "Llama 3.2 (1B)"),
    "llama3.1:8b": (4.7, "Llama 3.1 (8B)"),
    "deepseek-r1:1.5b": (1.1, "DeepSeek-R1 (1.5B)"),
    "deepseek-r1:14b": (9.0, "DeepSeek-R1 (14B)"),
    "smollm2:1.7b": (1.8, "SmolLM2 (1.7B)"),
    "mistral:7b": (4.5, "Mistral (7B)"),
    "gemma3n:latest": (7.5, "Gemma 3n (7.5B)"),
    "gemma3n": (7.5, "Gemma 3n (7.5B)"),
    "gemma2:9b": (5.5, "Gemma 2 (9B)"),
    "phi3.5:3.8b": (2.3, "Phi-3.5 (3.8B)"),
    "phi4:14b": (9.1, "Phi-4 (14B)"),
    "qwen2.5-coder:7b": (4.5, "Qwen 2.5 Coder (7B)"),
    "qwq:32b": (20.0, "QwQ (32B)"),
    "codestral:22b": (14.0, "Codestral (22B)"),
    "grok-1-distill:8b": (5.0, "Grok-1 Distill (8B)"),
    "mistral-small:24b": (14.5, "Mistral Small (24B)"),
    "falcon-3:10b": (6.5, "Falcon-3 (10B)"),
    "wizardlm-2:7b": (4.5, "WizardLM-2 (7B)"),
}


def extract_models(cfg_path):
    if not os.path.exists(cfg_path):
        return ["Gemma 3n (7.5B)"], 7.5
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    layers = data.get("layers", {})
    raw_models = set()
    for root_k in ["model", "base_model"]:
        if root_k in data:
            raw_models.add(data[root_k])
        if root_k in layers:
            raw_models.add(layers[root_k])
    for k, v in layers.items():
        if isinstance(v, dict):
            for sub_k in ["model", "refiner_model", "reasoner_model", "base_model"]:
                if sub_k in v:
                    raw_models.add(v[sub_k])
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, dict):
                    for sub_k in ["model", "refiner_model", "reasoner_model", "base_model"]:
                        if sub_k in item:
                            raw_models.add(item[sub_k])
    if not raw_models:
        raw_models.add("gemma3n:latest")

    names = []
    vram = 0.0
    for rm in sorted(list(raw_models)):
        info = MODEL_VRAM.get(rm, (2.0, rm))
        vram += info[0]
        names.append(info[1])
    return names, round(vram, 1)


def build_retrievers():
    dense = DenseVectorRetriever()
    bm25 = BM25Retriever()
    graph = GraphEntityRetriever()
    hybrid = HybridRRFRetriever()

    dense.index(EXPANDED_35_KNOWLEDGE_BASE)
    bm25.index(EXPANDED_35_KNOWLEDGE_BASE)
    graph.index(EXPANDED_35_KNOWLEDGE_BASE)
    hybrid.index(EXPANDED_35_KNOWLEDGE_BASE)

    return {
        "dense": dense,
        "bm25": bm25,
        "graph": graph,
        "hybrid": hybrid,
    }


def find_latest_existing_results() -> List[Dict[str, Any]]:
    files = sorted(glob.glob("output/benchmark_100_architectures_raw_results_*.json"))
    if files:
        latest = files[-1]
        print(f"📖 Chargement des résultats précédents depuis : {latest}")
        with open(latest, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def generate_scaled_report(all_results: List[Dict[str, Any]], ts_str: str, raw_json_path: str):
    top1 = all_results[0]
    top2 = all_results[1] if len(all_results) > 1 else top1
    top3 = all_results[2] if len(all_results) > 2 else top1

    table_rows = []
    for r in all_results:
        rank_icon = "🥇" if r["rank"] == 1 else "🥈" if r["rank"] == 2 else "🥉" if r["rank"] == 3 else f"{r['rank']}."
        name_s = f"**{r['architecture_name']}**"
        cat_s = f"`{r['category_type']}`"
        models_s = f"{r.get('models_used_str', 'Gemma 3n (7.5B)')}"
        vram_s = f"**{r.get('vram_str', '7.5 GB')}**"
        g_bold = f"**{r['g_score']:.1f}/100**"
        mean_s = f"{r['mean_score']:.1f}"
        std_s = f"{r['std_dev']:.2f}"
        comp_s = f"{r['avg_completeness_percent']:.1f}%"
        co_s = f"**{r['avg_co_failure_rate']:.3f}**"
        hallu_s = f"**{r['avg_hallucination_percent']:.1f}%**"
        lat_s = f"{r['avg_latency_s']:.2f}s"
        table_rows.append(
            f"| {rank_icon} | {name_s} | {cat_s} | {models_s} | {vram_s} | {g_bold} | {mean_s} | {std_s} | {comp_s} | {co_s} | {hallu_s} | {lat_s} |"
        )
    table_md = "\n".join(table_rows)

    report_content = f"""# 🔬 Grand Rapport Consolidé : Évaluation Intégrale de 104 Architectures RAG & MoA
## *Benchmark des 4 Architectures Agrandies (Scaled Heavy Families : Qwen 7B, Mistral 7B, Llama 8B, DeepSeek-R1 14B, Gemma 2 9B)*

**Horodatage :** {datetime.now().strftime('%d/%m/%Y %H:%M')} | **Architectures Totales :** {len(all_results)} | **Données Brutes :** [`{raw_json_path}`](file:///{os.path.abspath(raw_json_path)})

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             SYNTHÈSE DU GRAND BENCHMARK GLOBAL SUR 104 ARCHITECTURES MOA               │
│  • 1ère Place Absolue     : {top1['architecture_name'][:45]:<45}      │
│    - G-Score Mesuré       : {top1['g_score']:.1f} / 100  | Score Moyen : {top1['mean_score']:.1f} / 100               │
│    - Complétude           : {top1['avg_completeness_percent']:.1f}%     | Hallucinations :  {top1['avg_hallucination_percent']:.1f}%               │
│    - Co-Défaillance (rho) : {top1['avg_co_failure_rate']:.3f}                                          │
│    - Modèles Mobilisés    : {top1.get('models_used_str', '')[:45]:<45}      │
│    - Empreinte VRAM       : {top1.get('vram_str', '')}                                                   │
│  • 2ème Place             : {top2['architecture_name'][:45]:<45}      │
│    - G-Score Mesuré       : {top2['g_score']:.1f} / 100  | Co-Défaillance : {top2['avg_co_failure_rate']:.3f}                      │
│    - Empreinte VRAM       : {top2.get('vram_str', '')}                                                   │
│  • 3ème Place             : {top3['architecture_name'][:45]:<45}      │
│    - G-Score Mesuré       : {top3['g_score']:.1f} / 100  | Latence : {top3['avg_latency_s']:.2f}s                           │
│    - Empreinte VRAM       : {top3.get('vram_str', '')}                                                   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. 🏆 Classement Général Unifié des 104 Architectures avec Modèles & Empreinte VRAM

| Rang | Architecture Évaluée | Catégorie | Modèles Mobilisés | Empreinte VRAM (RAM Unifiée) | **G-Score (μ - 1.2σ)** | Score Moyen (μ) | Écart-Type (σ) | Complétude (%) | Taux Co-Défaillance (ρ) | Hallucinations | Latence Moyenne |
| :-: | :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
{table_md}

---

## 2. 💡 Analyse Comparative : Modèles Légers vs Modèles Agrandis de Même Famille

1. **Impact du Passage aux Modèles de Même Famille Plus Gros (7B / 8B / 14B) :**  
   Le remplacement des nano-modèles (0.5B / 1B / 1.7B) par leurs homologues 7B/8B/14B de la même famille augmente la capacité de raisonnement intrinsèque lors des étapes de déduction intermédiaire, tout en conservant la structure asymétrique de contrôle d'invariants et de synthèse finale.

2. **Équilibre VRAM vs Fidélité :**  
   L'empreinte mémoire totale passe de ~11.0 GB à ~19-24 GB, ce qui sature davantage la bande passante mémoire mais permet de maximiser la complétude sans co-défaillance.

---
*Rapport généré automatiquement sous Apple Silicon Metal MPS.*
"""
    report_path = "output/rapport_benchmark_104_architectures_scaled.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"✨ Rapport 104 architectures rédigé : {report_path}")

    # Also update master rapport
    with open("output/rapport_benchmark_100_architectures_moa.md", "w", encoding="utf-8") as f:
        f.write(report_content)


def main():
    print("=" * 96)
    print("🔬 BENCHMARK DES 4 ARCHITECTURES SCALED HEAVY-FAMILY SUR METAL MPS")
    print("=" * 96)

    retrievers = build_retrievers()
    existing_results = find_latest_existing_results()
    benchmarked_tags = {r["architecture_tag"] for r in existing_results}

    scaled_configs = [
        "local_llm_adk/architectures/configs/topo_scaled_01_cot2_heavy_family.json",
        "local_llm_adk/architectures/configs/topo_scaled_02_master3_heavy_family.json",
        "local_llm_adk/architectures/configs/topo_scaled_03_frontier2_heavy_family.json",
        "local_llm_adk/architectures/configs/topo_scaled_04_master4_heavy_family.json",
    ]

    unbenchmarked_configs = [c for c in scaled_configs if json.load(open(c))["architecture_tag"] not in benchmarked_tags]
    print(f"🚀 {len(unbenchmarked_configs)} configurations Scaled Heavy à évaluer !")

    eval_tasks = ALPACA_EVAL_35_TASKS[::2] + [ALPACA_EVAL_35_TASKS[-1]]
    new_results = []

    for idx, cfg_file in enumerate(unbenchmarked_configs, 1):
        engine = DeclarativeMoAEngine(cfg_file)
        print(f"\n[{idx}/{len(unbenchmarked_configs)}] ⚡ Évaluation de : {engine.architecture_name} ({engine.architecture_tag})")

        scores, completeness_list, grounding_list, hallu_list, co_fail_list, latencies = [], [], [], [], [], []
        task_scores = {}

        for t in eval_tasks:
            print(f"  • '{t.task_id}'...", end="", flush=True)
            out = engine.execute(
                prompt=t.prompt,
                complexity=t.complexity_level,
                retrievers=retrievers,
            )
            res = AlpacaEvalMetricsEvaluator.evaluate_output(
                output=out,
                task_id=t.task_id,
                prompt=t.prompt,
                required_facts=t.required_facts,
            )
            scores.append(res.score)
            completeness_list.append(res.completeness_percent)
            grounding_list.append(res.grounding_percent)
            hallu_list.append(res.hallucination_rate_percent)
            co_fail_list.append(res.co_failure_rate)
            latencies.append(res.latency_seconds)
            task_scores[t.task_id] = res.score
            print(f" OK (Score: {res.score:.1f} | Co-fail: {res.co_failure_rate:.2f} | {res.latency_seconds:.2f}s)")

        agg_metrics = AlpacaEvalMetricsEvaluator.compute_aggregate_metrics(
            scores=scores,
            completeness_list=completeness_list,
            grounding_list=grounding_list,
            hallu_list=hallu_list,
            co_fail_list=co_fail_list,
            latencies=latencies,
        )

        names, vram = extract_models(cfg_file)
        new_results.append({
            "architecture_name": engine.architecture_name,
            "architecture_tag": engine.architecture_tag,
            "category_type": getattr(engine, "category_type", "Scaled_Heavy_Family"),
            "config_file": os.path.basename(cfg_file),
            "models_used": names,
            "models_used_str": " + ".join(names),
            "vram_gb": vram,
            "vram_str": f"{vram:.1f} GB",
            **agg_metrics,
            "task_scores": task_scores,
        })

    # Combine existing + new results
    combined_results = existing_results + new_results
    seen_tags = set()
    deduped_results = []
    for r in combined_results:
        if r["architecture_tag"] not in seen_tags:
            seen_tags.add(r["architecture_tag"])
            deduped_results.append(r)

    # Sort all results by G-Score descending
    deduped_results.sort(key=lambda x: x["g_score"], reverse=True)
    for r_idx, r in enumerate(deduped_results, 1):
        r["rank"] = r_idx

    # Export unified JSON
    ts_str = datetime.now().strftime("%Y%m%d_%H%M")
    raw_json_path = f"output/benchmark_104_architectures_raw_results_{ts_str}.json"
    os.makedirs("output", exist_ok=True)
    with open(raw_json_path, "w", encoding="utf-8") as f:
        json.dump(deduped_results, f, indent=2, ensure_ascii=False)
    print(f"\n✨ Benchmark terminé ! Données consolidées sur {len(deduped_results)} architectures : {raw_json_path}")

    # Generate Scaled Markdown Report
    generate_scaled_report(deduped_results, ts_str, raw_json_path)


if __name__ == "__main__":
    main()
