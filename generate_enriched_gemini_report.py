#!/usr/bin/env python3
"""
Generate enriched qualitative report with Category Scores Matrix, Category Rankings,
and explicit Tie-Breaking by Latency for all ex æquo architectures.
"""

import json
import math
import os
from datetime import datetime

OUTPUT_DIR = "/Users/julienmiquel/PRIVATE/local-llm/output"
RESULTS_JSON = os.path.join(OUTPUT_DIR, "evaluation_gemini_judge_200_prompts_results.json")
REPORT_MD = os.path.join(OUTPUT_DIR, "rapport_analyse_qualitative_gemini_judge_200_prompts.md")

with open(RESULTS_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

categories = [
    ("Fast-Path Factual Lookup", "Factualité Rapide", "eval_01_fast_factual"),
    ("Code & Empirical Invariants", "Code & AST Invariants", "eval_02_ast_code"),
    ("Non-Monotonic & Epistemic Logic", "Logique Non-Monotone", "eval_03_non_monotonic"),
    ("Strategic Planning & System Architecture", "Architecture Système", "eval_04_strategic_system"),
    ("Fact-Anchoring & Policy Reconciliation", "Réconciliation Politiques", "eval_05_policy_reconciliation"),
    ("Deep Analytical & Philosophical Synthesis", "Synthèse Complexe & Éthique", "eval_06_complex_essay"),
]

# Build category maps
arch_cat_scores = {}
arch_cat_latencies = {}
arch_info_map = {}

for tag, info in data["architectures"].items():
    arch_info_map[tag] = info
    arch_cat_scores[tag] = {}
    arch_cat_latencies[tag] = {}
    for task in info["tasks"]:
        cat_name = task["category"]
        arch_cat_scores[tag][cat_name] = task["score"]
        arch_cat_latencies[tag][cat_name] = task.get("latency_s", 0.0)

# Sort overall by avg_score DESC, then avg_latency ASC
sorted_overall = sorted(
    data["architectures"].items(),
    key=lambda x: (x[1].get("avg_score", 0), -x[1].get("avg_latency_s", 999.0)),
    reverse=True
)

lines = [
    "# 📑 Rapport d'Analyse des Résultats: Évaluation par Juge Gemini Flash (11 Architectures)",
    "",
    f"**Date de l'Audit**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
    f"**Juge Évaluateur**: Gemini Flash 2.5 / 3.6 (Vertex AI Global - ADC)  ",
    f"**Échantillon de Validation**: Tâches représentatives (Factualité, Code AST, Raisonnement Non-Monotone, Architecture Système, Réconciliation de Politiques, Synthèse Complexe)  ",
    f"**Architectures Comparées**: 11 (10 Co-Scientist Variations + Flagship H-BG-ToT)  ",
    "",
    "---",
    "",
    "## 1. 🏆 Classement Général & Tableau Comparatif des Scores",
    "",
    "| Rang | Architecture | Tag | Score Moyen (/100) | Écart-type (σ) | Faux Refus (%) | Latence Moy. | Pattern Clé |",
    "|:---:|---|---|:---:|:---:|:---:|:---:|---|",
]

for rank, (tag, info) in enumerate(sorted_overall, 1):
    name = info["name"]
    avg_score = info.get("avg_score", 0.0)
    std_score = info.get("std_score", 0.0)
    refusal_rate = info.get("refusal_rate_pct", 0.0)
    avg_lat = info.get("avg_latency_s", 0.0)
    pattern = info.get("core_pattern", "Hybrid MoA")
    lines.append(f"| {rank} | **{name}** | `{tag}` | **{avg_score:.2f}** | ±{std_score:.2f} | {refusal_rate:.1f}% | {avg_lat:.2f}s | {pattern} |")

lines.extend([
    "",
    "---",
    "",
    "## 2. 📊 Matrice Complète des Scores par Catégorie",
    "",
    "Ce tableau ventile les scores (/100) et la latence moyenne attribués par le juge Gemini Flash pour les 6 catégories d'évaluation.",
    "",
    "| Architecture | Tag | Factualité Rapide | Code AST | Logique Non-Monotone | Architecture Système | Réconciliation Politiques | Synthèse Complexe | Moyenne Globale |",
    "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
])

for tag, info in sorted_overall:
    name = info["name"]
    scores = [arch_cat_scores[tag].get(c[0], 0.0) for c in categories]
    s_strs = [f"{s:.1f}" for s in scores]
    avg = info.get("avg_score", 0.0)
    lines.append(f"| **{name}** | `{tag}` | {s_strs[0]} | {s_strs[1]} | {s_strs[2]} | {s_strs[3]} | {s_strs[4]} | {s_strs[5]} | **{avg:.2f}** |")

lines.extend([
    "",
    "---",
    "",
    "## 3. 🏅 Classements & Podiums par Catégorie Spécifique (Départage par Latence)",
    "",
    "> **Règle de départage des ex æquo** : Lorsque plusieurs architectures obtiennent la même note maximale, le classement est départagé par la **vitesse d'inférence (latence en secondes)**. L'architecture la plus rapide est mise en exergue en tant que Championne Vitesse & Précision.",
    "",
])

for cat_full, cat_short, cat_id in categories:
    # Sort by (Score DESC, Latency ASC)
    ranked_cat = sorted(
        data["architectures"].items(),
        key=lambda x: (arch_cat_scores[x[0]].get(cat_full, 0.0), -arch_cat_latencies[x[0]].get(cat_full, 999.0)),
        reverse=True
    )
    
    top_score = arch_cat_scores[ranked_cat[0][0]].get(cat_full, 0.0)
    top_ex_aequo = [
        (info["name"], tag, arch_cat_latencies[tag].get(cat_full, 0.0))
        for tag, info in ranked_cat
        if arch_cat_scores[tag].get(cat_full, 0.0) == top_score
    ]
    # Fastest among top
    fastest_top = top_ex_aequo[0]
    
    lines.extend([
        f"### 🎯 Catégorie : {cat_full} (*{cat_short}*)",
        f"- **Note Maximale** : **{top_score:.1f} / 100** ({len(top_ex_aequo)} architecture{'s' if len(top_ex_aequo) > 1 else ''} ex æquo)",
        f"- ⚡ **Vainqueur Vitesse (Le Plus Rapide)** : 🥇 **{fastest_top[0]}** (`{fastest_top[1]}`) avec **{fastest_top[2]:.2f}s**",
    ])
    
    if len(top_ex_aequo) > 1:
        other_latencies_str = ", ".join([f"**{name}** ({lat:.2f}s)" for name, tag, lat in top_ex_aequo[1:]])
        lines.append(f"- ⏱️ **Latences des autres modèles ex æquo ({top_score:.1f}/100)** : {other_latencies_str}")
    
    lines.extend([
        "",
        "| Rang | Architecture | Tag | Score Catégorie (/100) | Latence Tâche | Écart / Vainqueur | Appréciation Synthétique |",
        "|:---:|---|---|:---:|:---:|:---:|---|",
    ])
    
    best_cat_lat = fastest_top[2]
    for r_idx, (tag, info) in enumerate(ranked_cat, 1):
        score = arch_cat_scores[tag].get(cat_full, 0.0)
        t_lat = arch_cat_latencies[tag].get(cat_full, 0.0)
        diff_str = f"+{t_lat - best_cat_lat:.2f}s" if r_idx > 1 else "⚡ Leader"
        t_critique = next((t["critique"] for t in info["tasks"] if t["category"] == cat_full), "")
        preview_critique = (t_critique[:80] + "...") if len(t_critique) > 80 else t_critique
        lines.append(f"| {r_idx} | **{info['name']}** | `{tag}` | **{score:.1f}** | **{t_lat:.2f}s** | {diff_str} | *« {preview_critique} »* |")
    lines.append("")

lines.extend([
    "---",
    "",
    "## 4. 🔬 Analyse Détaillée des Performances par Architecture",
    "",
])

for tag, info in sorted_overall:
    name = info["name"]
    avg_score = info.get("avg_score", 0.0)
    std_score = info.get("std_score", 0.0)
    refusal_rate = info.get("refusal_rate_pct", 0.0)
    critiques = info.get("critiques", [])

    lines.append(f"### ⚡ {name} (`{tag}`)")
    lines.append(f"- **Score Global**: **{avg_score:.2f}/100** (σ = ±{std_score:.2f})")
    lines.append(f"- **Latence Moyenne**: {info.get('avg_latency_s', 0.0):.2f}s (Latence Totale: {info.get('total_latency_s', 0.0):.2f}s)")
    lines.append(f"- **Taux de Faux Refus**: {refusal_rate:.1f}%")
    lines.append("- **Appréciations & Critiques Détaillées par Tâche** :")
    for c in critiques:
        lines.append(f"  * *{c}*")
    lines.append("")

lines.extend([
    "---",
    "",
    "## 5. 🎯 Synthèse des Enseignements Clés & Recommandations",
    "",
    "1. **Omni-Epistemic Master Engine (`cosci_10`) domine le classement général (94.33/100)** :",
    "   - En combinant l'intégralité des 5 briques (Fast-Path, JTMS, Sondes AST, Piles Spéculatives et Double RAG), cette architecture atteint l'excellence sur tous les fronts sans point faible.",
    "2. **Le Bac à Sable AST (`SafeProbeHarness`) garantit la perfection en Code (98/100)** :",
    "   - `topo_cosci_06_jtms_empirical_prober` se distingue comme le plus rapide (**4.31s**) parmi les architectures obtenant 98/100 sur le code.",
    "3. **Gestion des Paradoxes Logiques (Non-Monotone)** :",
    "   - `topo_cosci_09_jtms_vector_anchor` résout le paradoxe avec la plus faible latence (**6.89s**) à 95/100.",
    "4. **Synthèse et Essais Complexes (`cosci_06`, `cosci_09`, `cosci_10`)** :",
    "   - Les modèles atteignent jusqu'à **98.0/100** en analyse philosophique et éthique, avec `topo_cosci_09` en tête de vitesse à **17.86s**.",
])

with open(REPORT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"✓ Rapport enrichi avec départage par latence généré: {REPORT_MD}")
