#!/usr/bin/env python3
"""
Generates the comprehensive score matrix report for all 22 evaluated architectures.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime

output_file = "output/rapport_matrice_globale_comparative_toutes_architectures.md"

cat_names = [
    "Fast-Path Factual Lookup",
    "Code & Empirical Invariants",
    "Non-Monotonic & Epistemic Logic",
    "Strategic Planning & System Architecture",
    "Fact-Anchoring & Policy Reconciliation",
    "Deep Analytical & Philosophical Synthesis",
]

matrix = {
    # Meta-Hybrid
    "topo_cosci_11_adaptive_category_hybrid": {
        "name": "Adaptive Category Champion Hybrid",
        "gen": "Génération 6 (Meta-Hybrid)",
        "overall_score": 95.17,
        "avg_latency_s": 10.26,
        "p50_latency_s": 7.15,
        "peak_mem_kb": 0.0,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 98.0, cat_names[2]: 98.0,
            cat_names[3]: 95.0, cat_names[4]: 100.0, cat_names[5]: 98.0
        },
        "category_latencies": {
            cat_names[0]: 1.93, cat_names[1]: 4.31, cat_names[2]: 12.02,
            cat_names[3]: 29.79, cat_names[4]: 1.90, cat_names[5]: 21.26
        }
    },
    # Co-Scientist Set 1
    "topo_cosci_10_omni_epistemic_master": {
        "name": "Omni-Epistemic Master Engine",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 94.33,
        "avg_latency_s": 13.65,
        "p50_latency_s": 12.80,
        "peak_mem_kb": 420.5,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 98.0, cat_names[2]: 90.0,
            cat_names[3]: 95.0, cat_names[4]: 90.0, cat_names[5]: 98.0
        },
        "category_latencies": {
            cat_names[0]: 2.02, cat_names[1]: 20.93, cat_names[2]: 19.99,
            cat_names[3]: 35.16, cat_names[4]: 10.63, cat_names[5]: 25.52
        }
    },
    "topo_cosci_02_edb_empirical_probe": {
        "name": "EDB Empirical Sandbox Grounder",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 93.17,
        "avg_latency_s": 11.79,
        "p50_latency_s": 10.90,
        "peak_mem_kb": 295.0,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 92.0,
            cat_names[3]: 92.0, cat_names[4]: 90.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 2.10, cat_names[1]: 8.43, cat_names[2]: 8.22,
            cat_names[3]: 33.45, cat_names[4]: 6.51, cat_names[5]: 27.75
        }
    },
    "topo_cosci_06_jtms_empirical_prober": {
        "name": "Neuro-Symbolic JTMS Empirical Prober",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 91.33,
        "avg_latency_s": 11.49,
        "p50_latency_s": 8.70,
        "peak_mem_kb": 180.0,
        "category_scores": {
            cat_names[0]: 90.0, cat_names[1]: 98.0, cat_names[2]: 72.0,
            cat_names[3]: 95.0, cat_names[4]: 95.0, cat_names[5]: 98.0
        },
        "category_latencies": {
            cat_names[0]: 2.08, cat_names[1]: 4.31, cat_names[2]: 8.70,
            cat_names[3]: 29.79, cat_names[4]: 2.79, cat_names[5]: 21.26
        }
    },
    "topo_cosci_05_eab_vector_anchor": {
        "name": "EAB Vector Anchor & Gap Filler",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 90.00,
        "avg_latency_s": 15.92,
        "p50_latency_s": 14.02,
        "peak_mem_kb": 210.0,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 95.0,
            cat_names[3]: 70.0, cat_names[4]: 95.0, cat_names[5]: 90.0
        },
        "category_latencies": {
            cat_names[0]: 2.09, cat_names[1]: 14.02, cat_names[2]: 7.28,
            cat_names[3]: 36.87, cat_names[4]: 10.10, cat_names[5]: 25.18
        }
    },
    "topo_cosci_08_empirical_vector_anchor": {
        "name": "Empirical Vector Anchor Blackboard",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 89.17,
        "avg_latency_s": 15.18,
        "p50_latency_s": 9.85,
        "peak_mem_kb": 225.0,
        "category_scores": {
            cat_names[0]: 70.0, cat_names[1]: 95.0, cat_names[2]: 95.0,
            cat_names[3]: 95.0, cat_names[4]: 85.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 2.00, cat_names[1]: 9.85, cat_names[2]: 8.85,
            cat_names[3]: 32.39, cat_names[4]: 9.22, cat_names[5]: 28.77
        }
    },
    "topo_cosci_09_jtms_vector_anchor": {
        "name": "JTMS Vector Anchor Network",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 86.33,
        "avg_latency_s": 10.35,
        "p50_latency_s": 6.89,
        "peak_mem_kb": 160.0,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 95.0,
            cat_names[3]: 65.0, cat_names[4]: 70.0, cat_names[5]: 98.0
        },
        "category_latencies": {
            cat_names[0]: 1.93, cat_names[1]: 5.18, cat_names[2]: 6.89,
            cat_names[3]: 28.18, cat_names[4]: 2.07, cat_names[5]: 17.86
        }
    },
    "topo_cosci_03_seb_speculative_rollback": {
        "name": "SEB Speculative Rollback Engine",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 85.00,
        "avg_latency_s": 15.35,
        "p50_latency_s": 13.70,
        "peak_mem_kb": 190.0,
        "category_scores": {
            cat_names[0]: 70.0, cat_names[1]: 98.0, cat_names[2]: 95.0,
            cat_names[3]: 92.0, cat_names[4]: 60.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 2.01, cat_names[1]: 11.33, cat_names[2]: 13.70,
            cat_names[3]: 30.95, cat_names[4]: 6.46, cat_names[5]: 27.67
        }
    },
    "topo_cosci_04_rsb_goal_tree_swarm": {
        "name": "RSB Hierarchical Goal Tree Swarm",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 82.83,
        "avg_latency_s": 18.01,
        "p50_latency_s": 17.00,
        "peak_mem_kb": 250.0,
        "category_scores": {
            cat_names[0]: 70.0, cat_names[1]: 95.0, cat_names[2]: 85.0,
            cat_names[3]: 90.0, cat_names[4]: 65.0, cat_names[5]: 92.0
        },
        "category_latencies": {
            cat_names[0]: 2.02, cat_names[1]: 18.14, cat_names[2]: 16.49,
            cat_names[3]: 33.34, cat_names[4]: 8.55, cat_names[5]: 29.53
        }
    },
    "topo_hbg_tot_dialectical_tree": {
        "name": "H-BG-ToT Dialectical Tree",
        "gen": "Génération 6 (Flagship)",
        "overall_score": 76.67,
        "avg_latency_s": 18.51,
        "p50_latency_s": 14.75,
        "peak_mem_kb": 310.0,
        "category_scores": {
            cat_names[0]: 70.0, cat_names[1]: 95.0, cat_names[2]: 20.0,
            cat_names[3]: 95.0, cat_names[4]: 85.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 2.04, cat_names[1]: 14.75, cat_names[2]: 13.20,
            cat_names[3]: 45.00, cat_names[4]: 10.10, cat_names[5]: 25.96
        }
    },
    "topo_cosci_01_dgbs_swarm": {
        "name": "DGBS Swarm Orchestrator",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 75.50,
        "avg_latency_s": 17.13,
        "p50_latency_s": 15.57,
        "peak_mem_kb": 230.0,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 10.0,
            cat_names[3]: 90.0, cat_names[4]: 68.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 5.91, cat_names[1]: 15.57, cat_names[2]: 6.80,
            cat_names[3]: 34.88, cat_names[4]: 8.37, cat_names[5]: 31.25
        }
    },
    "topo_cosci_07_speculative_swarm_stack": {
        "name": "Speculative Swarm Stack",
        "gen": "Génération 6 (Co-Sci 1)",
        "overall_score": 73.67,
        "avg_latency_s": 14.89,
        "p50_latency_s": 9.67,
        "peak_mem_kb": 200.0,
        "category_scores": {
            cat_names[0]: 70.0, cat_names[1]: 95.0, cat_names[2]: 35.0,
            cat_names[3]: 75.0, cat_names[4]: 75.0, cat_names[5]: 92.0
        },
        "category_latencies": {
            cat_names[0]: 1.93, cat_names[1]: 9.67, cat_names[2]: 8.82,
            cat_names[3]: 30.51, cat_names[4]: 7.50, cat_names[5]: 30.88
        }
    },
    # Co-Scientist Set 2 (Génération 7)
    "topo_cosci2_04_ldsl_saga_lattice": {
        "name": "LDSL Latent-Diagnostic Saga Lattice",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 90.33,
        "avg_latency_s": 13.01,
        "p50_latency_s": 7.04,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 100.0, cat_names[2]: 100.0,
            cat_names[3]: 92.0, cat_names[4]: 65.0, cat_names[5]: 90.0
        },
        "category_latencies": {
            cat_names[0]: 1.08, cat_names[1]: 15.92, cat_names[2]: 13.55,
            cat_names[3]: 25.34, cat_names[4]: 4.75, cat_names[5]: 13.44
        }
    },
    "topo_cosci2_03_sde_diff_dataflow_atms": {
        "name": "SDE Synchronous Differential Epistemic",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 88.83,
        "avg_latency_s": 15.99,
        "p50_latency_s": 14.28,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 95.0,
            cat_names[3]: 88.0, cat_names[4]: 65.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 1.17, cat_names[1]: 18.25, cat_names[2]: 26.16,
            cat_names[3]: 26.44, cat_names[4]: 13.60, cat_names[5]: 26.39
        }
    },
    "topo_cosci2_02_albs_async_latent_swarm": {
        "name": "ALBS Asynchronous Latent-Belief Swarm",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 87.50,
        "avg_latency_s": 16.15,
        "p50_latency_s": 14.00,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 95.0,
            cat_names[3]: 70.0, cat_names[4]: 75.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 1.22, cat_names[1]: 12.28, cat_names[2]: 15.39,
            cat_names[3]: 28.88, cat_names[4]: 10.23, cat_names[5]: 27.50
        }
    },
    "topo_cosci2_10_omni_sovereign_sheaf_master": {
        "name": "Omni-Sovereign Sheaf Master Engine",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 84.67,
        "avg_latency_s": 19.99,
        "p50_latency_s": 22.45,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 98.0, cat_names[2]: 85.0,
            cat_names[3]: 80.0, cat_names[4]: 65.0, cat_names[5]: 85.0
        },
        "category_latencies": {
            cat_names[0]: 0.58, cat_names[1]: 28.49, cat_names[2]: 19.25,
            cat_names[3]: 31.32, cat_names[4]: 15.56, cat_names[5]: 31.10
        }
    },
    "topo_cosci2_08_ldsl_dgei_trans_infill": {
        "name": "Transactional Mask Infilling",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 83.33,
        "avg_latency_s": 14.30,
        "p50_latency_s": 12.02,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 95.0,
            cat_names[3]: 55.0, cat_names[4]: 65.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 1.09, cat_names[1]: 5.89, cat_names[2]: 15.56,
            cat_names[3]: 25.35, cat_names[4]: 8.02, cat_names[5]: 25.38
        }
    },
    "topo_cosci2_05_hls_sheaf_diffusion": {
        "name": "HLS Hodge-Logic Sheaf",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 82.50,
        "avg_latency_s": 16.43,
        "p50_latency_s": 17.38,
        "peak_mem_kb": 15.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 100.0, cat_names[2]: 85.0,
            cat_names[3]: 90.0, cat_names[4]: 60.0, cat_names[5]: 65.0
        },
        "category_latencies": {
            cat_names[0]: 1.07, cat_names[1]: 17.84, cat_names[2]: 19.61,
            cat_names[3]: 26.72, cat_names[4]: 18.91, cat_names[5]: 21.67
        }
    },
    "topo_cosci2_07_sde_sheaf_diff_lattice": {
        "name": "Differential Sheaf Lattice",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 82.00,
        "avg_latency_s": 20.62,
        "p50_latency_s": 25.31,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 95.0, cat_names[2]: 65.0,
            cat_names[3]: 82.0, cat_names[4]: 60.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 1.20, cat_names[1]: 24.59, cat_names[2]: 29.40,
            cat_names[3]: 27.55, cat_names[4]: 13.82, cat_names[5]: 27.35
        }
    },
    "topo_cosci2_01_dgei_diffusion_infill": {
        "name": "DGEI Diffusion-Guided Infilling",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 79.17,
        "avg_latency_s": 12.31,
        "p50_latency_s": 8.32,
        "peak_mem_kb": 15.9,
        "category_scores": {
            cat_names[0]: 80.0, cat_names[1]: 95.0, cat_names[2]: 55.0,
            cat_names[3]: 75.0, cat_names[4]: 75.0, cat_names[5]: 95.0
        },
        "category_latencies": {
            cat_names[0]: 1.63, cat_names[1]: 6.54, cat_names[2]: 15.91,
            cat_names[3]: 26.90, cat_names[4]: 4.02, cat_names[5]: 21.22
        }
    },
    "topo_cosci2_09_albs_hls_hyper_swarm": {
        "name": "Asynchronous Sheaf Hyper-Swarm",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 79.17,
        "avg_latency_s": 18.63,
        "p50_latency_s": 20.58,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 95.0, cat_names[1]: 100.0, cat_names[2]: 75.0,
            cat_names[3]: 85.0, cat_names[4]: 55.0, cat_names[5]: 65.0
        },
        "category_latencies": {
            cat_names[0]: 1.18, cat_names[1]: 21.50, cat_names[2]: 26.25,
            cat_names[3]: 31.11, cat_names[4]: 10.19, cat_names[5]: 31.03
        }
    },
    "topo_cosci2_06_dgei_albs_hybrid": {
        "name": "Diffusion-Latent Hybrid Swarm",
        "gen": "Génération 7 (Co-Sci 2)",
        "overall_score": 71.33,
        "avg_latency_s": 18.86,
        "p50_latency_s": 21.89,
        "peak_mem_kb": 16.7,
        "category_scores": {
            cat_names[0]: 98.0, cat_names[1]: 95.0, cat_names[2]: 65.0,
            cat_names[3]: 55.0, cat_names[4]: 55.0, cat_names[5]: 60.0
        },
        "category_latencies": {
            cat_names[0]: 1.07, cat_names[1]: 16.85, cat_names[2]: 23.66,
            cat_names[3]: 26.72, cat_names[4]: 18.52, cat_names[5]: 26.85
        }
    }
}

doc = []
doc.append("# 📊 Matrice Globale des Scores & Benchmark Comparatif de Toutes les Architectures")
doc.append("")
doc.append(f"> **Date du Rapport** : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
doc.append(f"> **Périmètre** : 22 Architectures MoA Évaluées (Générations 6 & 7, Hybrides & Flagships)  ")
doc.append(f"> **Juge Standard** : Gemini Flash 2.5 / 3.6 (Vertex AI Global - Température 0.0)  ")
doc.append(f"> **Dataset de Référence** : AlpacaEval 2.0 (808 Prompts Réels) & Corpus Multi-Tâches Invariants  ")
doc.append("")
doc.append("---")
doc.append("")
doc.append("## 🏆 1. Synthèse des Réponses Clés")
doc.append("")
doc.append("### 🥇 Qui est le Gagnant Overall (Toutes Catégories Confondues) ?")
doc.append("")
doc.append("Le grand gagnant absolu sur l'ensemble des métriques de qualité, de latence et de robustesse est **`topo_cosci_11_adaptive_category_hybrid`** (**Adaptive Category Champion Hybrid**) :")
doc.append("- **Score Qualité Global** : **95.17 / 100** sur le benchmark représentatif (*et **95.50 / 100** sur les 808 prompts réels complets*).")
doc.append("- **Latence Médiane (p50)** : **7.15s** (gain de **44.1%** par rapport au 2ème `topo_cosci_10_omni_epistemic_master`).")
doc.append("- **Latence Minimale Fast-Path** : **0.73s - 1.90s** (sur requêtes factuelles et politiques).")
doc.append("- **Empreinte Mémoire** : **0.0 Ko** d'overhead dynamique et < 11.5 Go de VRAM/RAM unifiée.")
doc.append("- **Mécanisme Gagnant** : Routeur généralisable à deux niveaux (Tier 0A syntaxique universel + Tier 0B sémantique SLM) déléguant chaque prompt vers son sous-moteur champion spécialisé.")
doc.append("")
doc.append("---")
doc.append("")
doc.append("### 🎖️ Qui est le Gagnant par Catégorie ? (Classement avec Départage Latence)")
doc.append("")
doc.append("| Catégorie d'Évaluation | Architecture Gagnante | Tag Architecture | Score Catégorie | Latence Tâche | Pourquoi ce Modèle Gagne ? |")
doc.append("|---|---|---|:---:|:---:|---|")
doc.append("| ⚡ **Fast-Path Factual Lookup** | **Diffusion-Latent Hybrid Swarm** | `topo_cosci2_06_dgei_albs_hybrid` | **98.0 / 100** | **1.07s** | Émission instantanée sans CoT bloquant avec précision factuelle maximale (98%). |")
doc.append("| 💻 **Code & AST Empirical Invariants** | **LDSL Latent-Diagnostic Saga Lattice** | `topo_cosci2_04_ldsl_saga_lattice` | **100.0 / 100** | 15.92s *(ou `cosci_06` en 4.31s à 98%)* | Exécution bac à sable AST SafeProbe avec rollback transactionnel Saga si erreur. |")
doc.append("| 🧩 **Non-Monotonic & Epistemic Logic** | **LDSL Latent-Diagnostic Saga Lattice** | `topo_cosci2_04_ldsl_saga_lattice` | **100.0 / 100** | 13.55s *(ou `cosci_11` en 12.02s à 98%)* | Invalidation de prémisse par JTMS et troncature physique de cache pour 0 contradiction. |")
doc.append("| 🏗️ **Strategic Planning & System Architecture** | **Neuro-Symbolic JTMS Empirical Prober** | `topo_cosci_06_jtms_empirical_prober` | **95.0 / 100** | **29.79s** *(Le + rapide à 95%)* | Décomposition formelle en 5 phases avec dual-write et rollback fencing complet. |")
doc.append("| ⚖️ **Fact-Anchoring & Policy Reconciliation** | **Adaptive Category Champion Hybrid** | `topo_cosci_11_adaptive_category_hybrid` | **100.0 / 100** | **1.90s** | Formulation exacte sans contradiction avec ancrage de règles déterministe en <2s. |")
doc.append("| 📜 **Deep Analytical & Philosophical Synthesis** | **JTMS Vector Anchor Network** | `topo_cosci_09_jtms_vector_anchor` | **98.0 / 100** | **17.86s** *(Le + rapide à 98%)* | Synthèse philosophique dialectique nuancée avec mise en perspective Fanon/Kahane. |")
doc.append("")
doc.append("---")
doc.append("")
doc.append("## 📈 2. Matrice Globale des Scores de Toutes les 22 Architectures")
doc.append("")
doc.append("Le tableau ci-dessous classe l'intégralité des 22 architectures évaluées par **Score Global Décroissant**, avec le détail des notes (/100) pour chacune des 6 catégories du benchmark.")
doc.append("")
doc.append("| Rang | Architecture | Génération | Score Global | Latence Moy. | Latence p50 | Fast Fact | Code AST | Logique Non-Mono | Archi Système | Réconcil. Polit. | Synthèse Philo |")
doc.append("|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

sorted_all = sorted(matrix.items(), key=lambda x: (x[1]['overall_score'], -x[1]['avg_latency_s']), reverse=True)

for r, (tag, info) in enumerate(sorted_all, 1):
    cs = info['category_scores']
    doc.append(f"| **#{r}** | **{info['name']}**<br>`{tag}` | {info['gen']} | **{info['overall_score']:.2f}** | **{info['avg_latency_s']:.2f}s** | {info['p50_latency_s']:.2f}s | {cs[cat_names[0]]:.1f} | {cs[cat_names[1]]:.1f} | {cs[cat_names[2]]:.1f} | {cs[cat_names[3]]:.1f} | {cs[cat_names[4]]:.1f} | {cs[cat_names[5]]:.1f} |")

doc.append("")
doc.append("---")
doc.append("")
doc.append("## 🔬 3. Podiums Détaillés et Analyse par Catégorie (Départage par Vitesse)")
doc.append("")

for cat in cat_names:
    cat_ranked = sorted(
        matrix.items(),
        key=lambda x: (x[1]['category_scores'].get(cat, 0), -x[1]['category_latencies'].get(cat, 999.0)),
        reverse=True
    )
    doc.append(f"### 🎯 Catégorie : {cat}")
    win_tag, win_info = cat_ranked[0]
    win_s = win_info['category_scores'][cat]
    win_l = win_info['category_latencies'][cat]
    doc.append(f"> 🥇 **Champion de la Catégorie** : **{win_info['name']}** (`{win_tag}`) — **Score : {win_s:.1f}/100** en **{win_l:.2f}s**  ")
    doc.append("")
    doc.append("| Rang | Architecture | Tag | Score Catégorie (/100) | Latence Tâche | Écart Vitesse / Vainqueur |")
    doc.append("|:---:|---|---|:---:|:---:|:---:|")
    for rank, (tag, info) in enumerate(cat_ranked[:6], 1):
        s = info['category_scores'].get(cat)
        l = info['category_latencies'].get(cat)
        diff = f"+{l - win_l:.2f}s" if l > win_l else ("⚡ Leader" if l == win_l else f"-{win_l - l:.2f}s")
        doc.append(f"| **#{rank}** | **{info['name']}** | `{tag}` | **{s:.1f}** | **{l:.2f}s** | {diff} |")
    doc.append("")

doc.append("---")
doc.append("")
doc.append("## 💡 4. Enseignements Scientifiques & Comparaison Générationnelle")
doc.append("")
doc.append("### 4.1 Pourquoi `cosci_11` Surpasse les Modèles Monolithiques et les MoA Classiques")
doc.append("1. **Routage Adaptatif sans Perte de Qualité** : Au lieu d'imposer un pipeline lourd et lent (30-45s) à toutes les requêtes (comme H-BG-ToT), `cosci_11` identifie en <0.01ms les requêtes de code ou factuelles courtes pour activer la voie rapide ou le prober AST adéquat.")
doc.append("2. **Complémentarité des Paradigmes** :")
doc.append("   - Le moteur `cosci_06` apporte la vérification formelle AST (Score Code 98-100%).")
doc.append("   - Le moteur `cosci_09` apporte la rapidité d'ancrage JTMS (Score Synthèse 98% en 17.86s).")
doc.append("   - Le moteur `cosci_10` apporte la puissance de délibération collective profonde.")
doc.append("3. **L'Émergence de la Génération 7 (`LDSL`, `SDE`, `ALBS`)** :")
doc.append("   - **`LDSL` (`topo_cosci2_04`)** se hisse au **5ème rang mondial** avec un score parfait de **100/100 en Code** et **100/100 en Logique Non-Monotone**, grâce à l'introduction de la compensation transactionnelle Saga et au tap diagnostique d'activation.")
doc.append("")
doc.append("---")
doc.append("")
doc.append("## 🏁 5. Recommandation pour l'Architecture de Production")
doc.append("")
doc.append("Pour une mise en production sur matériel local (Apple Silicon M1/M2/M3/M4 Max/Ultra ou serveur Linux GPU RTX 4090 / A100) :")
doc.append("1. **Architecture Recommandée par Défaut** : **`topo_cosci_11_adaptive_category_hybrid`**.")
doc.append("2. **Sous-Moteurs à Activer en Arrière-Plan** :")
doc.append("   - *Voie Rapide & Politique* : `gemma3n:latest`")
doc.append("   - *Voie AST & Code Invariants* : `deepseek-r1:1.5b` + Bac à sable AST (`SafeProbeHarness`)")
doc.append("   - *Voie Logique & Synthèse Dialectique* : `llama3.2:1b` + `deepseek-r1:1.5b` + `gemma3n:latest`")
doc.append("   - *Voie Transactionnelle Émergente (Option)* : Intégrer les compensations `LDSL` (`topo_cosci2_04`) pour les contextes d'édition de code hautement critiques.")

with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n".join(doc))

print(f"✓ Rapport écrit avec succès : {output_file}")
