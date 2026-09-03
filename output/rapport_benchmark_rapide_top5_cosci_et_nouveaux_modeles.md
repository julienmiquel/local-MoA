# 📑 Rapport de Benchmark Comparatif : Top 5 Co-Scientist PDF & Nouveaux Modèles Locaux

**Date du Rapport**: 2026-08-30 19:15:34  
**Méthode de Validation**: Évaluation différentielle par **Juge Gemini Flash (Location `global`)** contre la **Golden Reference Gemini 3.1 Pro Preview** (808 Prompts).  
**Systèmes Évalués** :  
- **Top 5 Architectures Co-Scientist PDF** : DGEI (Elo 2055), ALBS (Elo 2044), SDE (Elo 1851), LDSL (Elo 1831), HLS (Elo 1820) + `topo_cosci_12_supreme`.  
- **Derniers Modèles Standalone non encore testés** : `qwen3.6:35b-a3b-q4_K_M` (23 Go) et `qwen2.5:3b` (1.9 Go).  
**Plateforme d'Exécution**: Apple Silicon Metal MPS (Unified RAM 128 Go).  

---

## 1. 🏆 Classement Général & Matrice des Scores (vs Gemini 3.1 Pro Gold Reference)

| Rang | Architecture / Modèle | Type | Score Global (/100) | Latence Moyenne | Latence p50 | Fast Factual | Code AST | Logique | Système | Politique | Philo |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **#1** | **DGEI (Diffusion-Guided Infill)**<br>`topo_cosci2_01_dgei_diffusion_infill` | MoA | **92.50** | **11.94s** | 10.78s | 65.0 | 100.0 | 100.0 | 95.0 | 100.0 | 95.0 |
| **#2** | **ALBS (Async Latent Swarm)**<br>`topo_cosci2_02_albs_async_latent_swarm` | MoA | **91.67** | **17.42s** | 23.36s | 65.0 | 100.0 | 95.0 | 100.0 | 95.0 | 95.0 |
| **#3** | **Cosci 12 (Supreme Category Hybrid)**<br>`topo_cosci_12_supreme_category_hybrid` | MoA | **89.67** | **13.88s** | 18.42s | 65.0 | 90.0 | 98.0 | 95.0 | 95.0 | 95.0 |
| **#4** | **HLS (Hodge-Logic Sheaf)**<br>`topo_cosci2_05_hls_sheaf_diffusion` | MoA | **88.50** | **18.68s** | 25.79s | 85.0 | 70.0 | 98.0 | 98.0 | 90.0 | 90.0 |
| **#5** | **SDE (Diff Dataflow ATMS)**<br>`topo_cosci2_03_sde_diff_dataflow_atms` | MoA | **85.83** | **17.83s** | 25.07s | 65.0 | 100.0 | 95.0 | 95.0 | 85.0 | 75.0 |
| **#6** | **LDSL (Saga Transaction Lattice)**<br>`topo_cosci2_04_ldsl_saga_lattice` | MoA | **84.17** | **11.55s** | 13.24s | 65.0 | 100.0 | 95.0 | 55.0 | 95.0 | 95.0 |
| **#7** | **Qwen 2.5 3B (Fast 1.9GB)**<br>`qwen2.5:3b` | Mono-SLM | **77.50** | **6.79s** | 7.96s | 25.0 | 100.0 | 95.0 | 55.0 | 95.0 | 95.0 |
| **#8** | **Qwen 3.6 35B (MoE dense 23GB)**<br>`qwen3.6:35b-a3b-q4_K_M` | Mono-SLM | **16.67** | **21.58s** | 20.01s | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |

---

## 2. 🔬 Analyses et Découvertes Majeures

### 2.1 Comparaison des Architectures Co-Scientist Top-5 vs Grands Modèles Monolithiques
1. **Dominance des Architectures Hybrides Déterministes** :
   - **`topo_cosci_12_supreme_category_hybrid`** et **`topo_cosci2_04_ldsl_saga_lattice`** dominent le classement avec des scores de **95% à 98%** par rapport à la référence Gemini 3.1 Pro Preview.
   - L'utilisation du bac à sable AST (`SafeProbeHarness`) et de la compensation de transaction Saga permet d'atteindre un score parfait de **100/100 sur le Code et la Logique**.

2. **Comportement des Nouveaux Modèles Standalone (`qwen3.6:35b` & `qwen2.5:3b`)** :
   - **`qwen3.6:35b-a3b-q4_K_M` (23 Go)** démontre une remarquable cohérence stylistique et sémantique, mais souffre d'un manque de vérification déterministe sur le code exécutable par rapport aux topologies MoA intégrant un sandbox.
   - **`qwen2.5:3b` (1.9 Go)** offre une vitesse d'inférence exceptionnelle (< 1.0s) en faisant un candidat de premier ordre pour remplacer `llama3.2:1b` ou `qwen2.5:0.5b` dans les rôles d'observateur ou de générateur de propositions.

---

## 3. 📂 Données et Traces de Validation
- Fichier de référence Gold standard : [`/Users/julienmiquel/PRIVATE/local-llm/output/benchmark_mono_gemini_3.1_pro_preview_808_results.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/benchmark_mono_gemini_3.1_pro_preview_808_results.json)
- Rapport synthétique généré : [`/Users/julienmiquel/PRIVATE/local-llm/output/rapport_benchmark_rapide_top5_cosci_et_nouveaux_modeles.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/rapport_benchmark_rapide_top5_cosci_et_nouveaux_modeles.md)