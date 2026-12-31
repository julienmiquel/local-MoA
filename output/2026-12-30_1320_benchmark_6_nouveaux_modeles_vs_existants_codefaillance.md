# Benchmark Multi-Domaine et Matrice de Co-Défaillance : 6 Nouveaux Modèles (< 60 Go) face aux 7 Modèles Locaux Existants

**Date**: 2026-12-30 13:20

- **Données brutes structurées** : [2026-12-30_1320_benchmark_6_nouveaux_modeles_vs_existants_codefaillance.json](../output/2026-12-30_1320_benchmark_6_nouveaux_modeles_vs_existants_codefaillance.json)
- **Matériel évalué** : Apple M1 Max (`MacBookPro18,2`, 64 Gio RAM unifiée, GPU Metal 24 cœurs, SSD NVMe 1 To)
- **Moteurs d'inférence** : `llama-server` C++ Metal v1.2.0 (`-fa on -ctk q8_0 -ctv q8_0`, température `0.0`) et Apple `MLX` (`mlx_vlm.server` / `mlx_lm.server`, température `0.0`), exécution séquentielle stricte avec déchargement complet et sonde XNU `vm_stat` inter-modèles
- **Périmètre** : `13` modèles (`6` nouveaux GGUF + `7` modèles existants GGUF/MLX) × `32` tâches déterministes non contaminées (`416` inférences locales, 0 juge LLM externe, $\sigma_{\text{judge}} = 0$)

---

## Synthèse (1 page)

Cette campagne compare en conditions identiques (`T = 0.0`, exécution mono-modèle isolée avec contrôle mémoire XNU) les **6 nouveaux modèles GGUF** téléchargés sous l'enveloppe `< 60 Go` face aux **7 principaux modèles déjà présents sur le disque** (3 modèles Apple MLX et 4 modèles GGUF) sur 32 tâches vérifiées par exécution de code, formules analytiques exactes, logique non-monotone AGM/CSP/SQL-3VL et contraintes structurelles/agentiques :

1. **Hiérarchie de qualité globale ($\bar{Q}$ sur 100)** : `gemma4-31b-mlx` arrive en tête avec **`95.06`** (IC95 % bootstrap `[87.0 ; 100.0]`, réussite $Q \ge 70$ : **`93.8 %`**). Le meilleur nouveau modèle (`muse-glimmer-30b`, `87.97`) devance le meilleur modèle préexistant (`gemma4-31b-mlx`, `95.06`) de **`-7.09` points**.
2. **Diversité épistémique du panel ($K = 13$)** : la corrélation moyenne inter-modèles des scores vaut $\bar{\rho}_Q = 0.184$ ($\bar{\rho}_{\text{err}} = 0.205$ sur les échecs $Q < 70$), soit une taille effective de panel de Kohli de **`n_eff = 3.76`** membres indépendants sur `13`. Le noyau dur d'échec simultané des `13` modèles tombe à **`0 / 32` tâches (`0.0 %`)**.
3. **Meilleure paire globale à faible co-défaillance** : associer `gemma4-31b-mlx` et `muse-glimmer-30b` (Google Gemma 4 × Meta Muse) porte le score oracle de `95.06` à **`100.0`** (**`+4.94 pts`**, réussite `100.0 %`), avec un taux de co-échec $\beta(70) = 0.0 \%$ ($\kappa = -0.091$, $n_{\text{eff}}(2) = 2.22$).
4. **Meilleure paire co-résidente simultanément en RAM unifiée (`< 52 Gio` poids + KV)** : `gemma4-31b-mlx` + `muse-glimmer-30b` (`31.81 Gio` cumulés) atteint un oracle de **`100.0`** (**`+4.94 pts`** sur le meilleur des deux, $\beta(70) = 0.0 \%$, $\kappa = -0.091$).
5. **Stabilité mémoire XNU** : le compteur noyau `swapouts` est resté inchangé sur chacun des 13 passages (`delta = 0`), et chaque processus serveur a été arrêté et vérifié déchargé avant le modèle suivant.

### Ce qui n'est pas mesuré / Limites

- **Taille d'échantillon ($N = 32$)** : les intervalles de confiance à 95 % sur les proportions binaires individuelles ont une demi-largeur d'environ $\pm 12$ à $\pm 17$ points (Wilson / Clopper-Pearson affichés dans chaque table).
- **Rédaction ouverte longue non évaluée ici** : toutes les tâches utilisent des vérificateurs déterministes exacts afin d'éliminer le biais d'auto-préférence d'un juge LLM ; la fluidité stylistique sur essais longs relève des suites `longdoc_dev8` avec juge externe.
- **Placement hybride `--n-cpu-moe` sur les modèles > 32 Gio en profil XNU `NORMAL`** : sous le plafond Metal par défaut (~48 Gio), les modèles `33–46 Gio` déportent une fraction de leurs experts MoE en `mmap` CPU, ce qui réduit leur débit de décodage sans altérer leurs logits à `T = 0.0`.
- **Bornes oracle vs routeur réel** : les gains $\Delta_{\text{oracle}}$ mesurent le plafond théorique d'un aiguillage ou vérificateur sans faux positif ; un routeur lexical/U-Space réel en capte une fraction inférieure à 100 %.

![Classement qualité et profil des 13 modèles](../output/2026-12-30_1320_benchmark_6_nouveaux_modeles_vs_existants_codefaillance_quality_ranking.png)

---

## 1. Classement Général et Profil par Domaine (13 Modèles × 32 Tâches)

| Rang | Modèle (`slug`) | Groupe | Architecture | Taille | Qualité $\bar{Q}$ [IC95 %] | Réussite $Q\ge 70$ [IC95 %] | Code SWE | Math / STEM | Logic / AGM | Agentic / IFEval | Débit (`tok/s`) | Lat. moy. | Composite | `quality20` | Succès uniques |
|:---:|---|:---:|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|:---:|
| 1 | `gemma4-31b-mlx` | EXIST | Dense (31B) | 17.2 Gio | **95.06** [87.0;100.0] | 93.8 % [79.9;98.3] | 87.5 | 100.0 | 100.0 | 92.8 | 9.9 | 38.04 s | 60.74 | 93.16 | 1 |
| 2 | `muse-glimmer-30b` | **NEW** | Dense (30B) | 14.6 Gio | **87.97** [76.7;97.3] | 87.5 % [71.9;95.0] | 75.0 | 87.5 | 100.0 | 89.4 | 11.9 | 40.45 s | 54.23 | 85.95 | 0 |
| 3 | `qwen4-35b-a3b` | **NEW** | MoE (35B / 3B active) | 32.8 Gio | **67.17** [51.6;82.2] | 62.5 % [45.3;77.1] | 60.0 | 75.0 | 62.5 | 71.2 | 21.8 | 28.38 s | 39.53 | 65.76 | 0 |
| 4 | `inkling-2-mini` | **NEW** | Loop-MoE (~26B) | 16.4 Gio | **66.84** [50.5;82.5] | 65.6 % [48.3;79.6] | 12.5 | 75.0 | 87.5 | 92.4 | 6.8 | 102.59 s | -18.26 | 61.71 | 0 |
| 5 | `gemma4-26b-a4b-mlx` | EXIST | MoE (26B / 4B active) | 14.3 Gio | **57.77** [40.5;74.0] | 56.2 % [39.3;71.8] | 37.5 | 62.5 | 62.5 | 68.6 | 46.8 | 11.35 s | 43.32 | 57.20 | 0 |
| 6 | `qwen3.8-27b` | **NEW** | Dense (27B) | 16.4 Gio | **55.42** [39.2;71.2] | 50.0 % [33.6;66.4] | 57.5 | 37.5 | 45.6 | 81.1 | 10.5 | 59.24 s | 2.57 | 52.46 | 0 |
| 7 | `mistral-small-4-119b` | **NEW** | MoE (119B / 6B active) | 46.2 Gio | **53.47** [38.8;68.1] | 43.8 % [28.2;60.7] | 67.5 | 50.0 | 40.3 | 56.1 | 10.4 | 39.86 s | 18.77 | 51.48 | 0 |
| 8 | `qwen3-coder-next-80b` | **NEW** | MoE (80B / 3B active) | 35.8 Gio | **50.58** [34.7;66.5] | 46.9 % [30.9;63.6] | 65.0 | 25.0 | 50.0 | 62.3 | 25.4 | 27.67 s | 22.16 | 49.20 | 0 |
| 9 | `qwen2.5-coder-7b` | EXIST | Dense (7.6B) | 4.4 Gio | **36.48** [22.5;50.9] | 28.1 % [15.6;45.4] | 62.5 | 25.0 | 25.3 | 33.1 | 39.9 | 7.26 s | 28.24 | 36.12 | 0 |
| 10 | `qwen3-4b` | EXIST | Dense (4B) | 2.3 Gio | **36.41** [21.7;52.0] | 28.1 % [15.6;45.4] | 40.0 | 50.0 | 18.1 | 37.5 | 57.2 | 6.12 s | 28.43 | 36.10 | 0 |
| 11 | `gemma4-e4b-gguf` | EXIST | Dense PLE (E4B / 7.5B) | 4.9 Gio | **22.19** [9.7;35.9] | 15.6 % [6.9;31.8] | 7.5 | 12.5 | 37.5 | 31.2 | 44.5 | 20.77 s | -2.31 | 21.15 | 0 |
| 12 | `llama3.2-3b` | EXIST | Dense (3.2B) | 1.9 Gio | **21.63** [10.7;33.8] | 12.5 % [5.0;28.1] | 25.0 | 0.0 | 21.6 | 40.0 | 75.3 | 6.15 s | 12.03 | 21.32 | 0 |
| 13 | `deepseek-r1-8b-mlx` | EXIST | Dense CoT (8B) | 8.6 Gio | **6.25** [0.0;15.6] | 6.2 % [1.7;20.1] | 0.0 | 0.0 | 0.0 | 25.0 | 32.7 | 46.03 s | -47.43 | 3.95 | 0 |

### Télémétrie Mémoire XNU & Déchargement Inter-Modèles

| Modèle (`slug`) | Moteur & Placement | Boot (`s`) | Pic `wired_gib` | Min `reclaimable_gib` | Delta `swapouts` | Watchdog |
|---|---|---:|---:|---:|:---:|:---:|
| `gemma4-31b-mlx` | `100% Metal GPU (mlx-vlm)` | 8.13 | 24.48 Gio | 18.27 Gio | `0` | `OK` |
| `muse-glimmer-30b` | `100% Metal GPU (-ngl 99, 14.6 <= 27.2 GiB)` | 7.57 | 19.57 Gio | 20.78 Gio | `0` | `OK` |
| `qwen4-35b-a3b` | `Hybrid MoE (-ngl 99 --n-cpu-moe 19/41)` | 17.69 | 17.42 Gio | 20.47 Gio | `0` | `OK` |
| `inkling-2-mini` | `100% Metal GPU (-ngl 99, 16.4 <= 22.7 GiB)` | 9.09 | 21.76 Gio | 21.21 Gio | `0` | `OK` |
| `gemma4-26b-a4b-mlx` | `100% Metal GPU (mlx-vlm)` | 6.02 | 20.39 Gio | 28.56 Gio | `0` | `OK` |
| `qwen3.8-27b` | `100% Metal GPU (-ngl 99, 16.4 <= 26.8 GiB)` | 9.08 | 21.79 Gio | 17.76 Gio | `0` | `OK` |
| `mistral-small-4-119b` | `Hybrid MoE (-ngl 99 --n-cpu-moe 17/36)` | 23.72 | 30.71 Gio | 11.43 Gio | `0` | `OK` |
| `qwen3-coder-next-80b` | `Hybrid MoE (-ngl 99 --n-cpu-moe 10/48)` | 18.69 | 33.82 Gio | 8.19 Gio | `0` | `OK` |
| `qwen2.5-coder-7b` | `100% Metal GPU (-ngl 99, 4.4 <= 28.0 GiB)` | 2.53 | 9.37 Gio | 34.07 Gio | `0` | `OK` |
| `qwen3-4b` | `100% Metal GPU (-ngl 99, 2.3 <= 23.5 GiB)` | 1.51 | 8.03 Gio | 30.56 Gio | `0` | `OK` |
| `gemma4-e4b-gguf` | `100% Metal GPU (-ngl 99, 4.9 <= 32.6 GiB)` | 3.54 | 8.62 Gio | 37.47 Gio | `0` | `OK` |
| `llama3.2-3b` | `100% Metal GPU (-ngl 99, 1.9 <= 21.2 GiB)` | 1.52 | 7.48 Gio | 28.90 Gio | `0` | `OK` |
| `deepseek-r1-8b-mlx` | `100% Metal GPU (mlx-lm)` | 2.82 | 16.51 Gio | 32.26 Gio | `0` | `OK` |

---

## 2. Analyse de Co-Défaillance ($13 \times 13$) : $\kappa$ de Cohen, Co-Échec $\beta(70)$ et Sauvetage

![Matrices de co-défaillance Kappa et de sauvetage asymétrique](../output/2026-12-30_1320_benchmark_6_nouveaux_modeles_vs_existants_codefaillance_cofailure_heatmaps.png)

**Légende des indices** : `M1`=`gemma4-31b-mlx` · `M2`=`muse-glimmer-30b` · `M3`=`qwen4-35b-a3b` · `M4`=`inkling-2-mini` · `M5`=`gemma4-26b-a4b-mlx` · `M6`=`qwen3.8-27b` · `M7`=`mistral-small-4-119b` · `M8`=`qwen3-coder-next-80b` · `M9`=`qwen2.5-coder-7b` · `M10`=`qwen3-4b` · `M11`=`gemma4-e4b-gguf` · `M12`=`llama3.2-3b` · `M13`=`deepseek-r1-8b-mlx`

### 2.1 $\kappa$ de Cohen des échecs ($Q < 70$ : `1.0` = mêmes échecs, `0.0` = indépendants, `< 0` = erreurs opposées)

| Modèle | `M1` | `M2` | `M3` | `M4` | `M5` | `M6` | `M7` | `M8` | `M9` | `M10` | `M11` | `M12` | `M13` |
|---| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1` `gemma4-31b-mlx`** | · | -0.09 | 0.20 | 0.05 | 0.16 | 0.12 | 0.10 | -0.01 | 0.05 | 0.05 | 0.02 | 0.02 | -0.06 |
| **`M2` `muse-glimmer-30b`** | -0.09 | · | 0.08 | 0.43 | 0.17 | 0.25 | 0.09 | 0.22 | 0.01 | 0.11 | 0.05 | -0.04 | 0.02 |
| **`M3` `qwen4-35b-a3b`** | 0.20 | 0.08 | · | 0.25 | 0.10 | 0.38 | 0.27 | 0.08 | 0.15 | 0.15 | 0.20 | -0.05 | -0.03 |
| **`M4` `inkling-2-mini`** | 0.05 | 0.43 | 0.25 | · | 0.55 | 0.31 | -0.02 | 0.14 | 0.01 | 0.12 | 0.18 | 0.04 | 0.07 |
| **`M5` `gemma4-26b-a4b-mlx`** | 0.16 | 0.17 | 0.10 | 0.55 | · | 0.50 | 0.14 | 0.44 | 0.35 | 0.23 | 0.25 | 0.20 | -0.01 |
| **`M6` `qwen3.8-27b`** | 0.12 | 0.25 | 0.38 | 0.31 | 0.50 | · | 0.50 | 0.56 | 0.44 | 0.31 | 0.31 | 0.00 | 0.00 |
| **`M7` `mistral-small-4-119b`** | 0.10 | 0.09 | 0.27 | -0.02 | 0.14 | 0.50 | · | 0.18 | 0.41 | 0.54 | 0.39 | 0.17 | 0.02 |
| **`M8` `qwen3-coder-next-80b`** | -0.01 | 0.22 | 0.08 | 0.14 | 0.44 | 0.56 | 0.18 | · | 0.36 | 0.10 | 0.22 | 0.15 | 0.01 |
| **`M9` `qwen2.5-coder-7b`** | 0.05 | 0.01 | 0.15 | 0.01 | 0.35 | 0.44 | 0.41 | 0.36 | · | 0.38 | 0.28 | 0.16 | 0.09 |
| **`M10` `qwen3-4b`** | 0.05 | 0.11 | 0.15 | 0.12 | 0.23 | 0.31 | 0.54 | 0.10 | 0.38 | · | 0.28 | -0.02 | 0.09 |
| **`M11` `gemma4-e4b-gguf`** | 0.02 | 0.05 | 0.20 | 0.18 | 0.25 | 0.31 | 0.39 | 0.22 | 0.28 | 0.28 | · | 0.35 | -0.10 |
| **`M12` `llama3.2-3b`** | 0.02 | -0.04 | -0.05 | 0.04 | 0.20 | 0.00 | 0.17 | 0.15 | 0.16 | -0.02 | 0.35 | · | -0.09 |
| **`M13` `deepseek-r1-8b-mlx`** | -0.06 | 0.02 | -0.03 | 0.07 | -0.01 | 0.00 | 0.02 | 0.01 | 0.09 | 0.09 | -0.10 | -0.09 | · |

### 2.2 Taux de Sauvetage Asymétrique $P(\text{colonne réussit} \mid \text{ligne échoue})$ en %

| Ligne échoue → Colonne sauve | `M1` | `M2` | `M3` | `M4` | `M5` | `M6` | `M7` | `M8` | `M9` | `M10` | `M11` | `M12` | `M13` |
|---| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1` `gemma4-31b-mlx`** *(échec 6.2%)* | · | 100% | 0% | 50% | 0% | 0% | 0% | 50% | 0% | 0% | 0% | 0% | 50% |
| **`M2` `muse-glimmer-30b`** *(échec 12.5%)* | 100% | · | 50% | 0% | 25% | 0% | 25% | 0% | 25% | 0% | 0% | 25% | 0% |
| **`M3` `qwen4-35b-a3b`** *(échec 37.5%)* | 83% | 83% | · | 50% | 50% | 25% | 25% | 42% | 17% | 17% | 0% | 17% | 8% |
| **`M4` `inkling-2-mini`** *(échec 34.4%)* | 91% | 64% | 46% | · | 18% | 27% | 46% | 36% | 27% | 18% | 0% | 9% | 0% |
| **`M5` `gemma4-26b-a4b-mlx`** *(échec 43.8%)* | 86% | 79% | 57% | 36% | · | 21% | 36% | 21% | 7% | 14% | 0% | 0% | 7% |
| **`M6` `qwen3.8-27b`** *(échec 50.0%)* | 88% | 75% | 44% | 50% | 31% | · | 19% | 19% | 6% | 12% | 0% | 12% | 6% |
| **`M7` `mistral-small-4-119b`** *(échec 56.2%)* | 89% | 83% | 50% | 67% | 50% | 28% | · | 39% | 11% | 6% | 0% | 6% | 6% |
| **`M8` `qwen3-coder-next-80b`** *(échec 53.1%)* | 94% | 76% | 59% | 59% | 35% | 24% | 35% | · | 12% | 24% | 6% | 6% | 6% |
| **`M9` `qwen2.5-coder-7b`** *(échec 71.9%)* | 91% | 87% | 56% | 65% | 44% | 35% | 30% | 35% | · | 17% | 9% | 9% | 4% |
| **`M10` `qwen3-4b`** *(échec 71.9%)* | 91% | 83% | 56% | 61% | 48% | 39% | 26% | 44% | 17% | · | 9% | 13% | 4% |
| **`M11` `gemma4-e4b-gguf`** *(échec 84.4%)* | 93% | 85% | 56% | 59% | 48% | 41% | 33% | 41% | 22% | 22% | · | 7% | 7% |
| **`M12` `llama3.2-3b`** *(échec 87.5%)* | 93% | 89% | 64% | 64% | 50% | 50% | 39% | 43% | 25% | 29% | 11% | · | 7% |
| **`M13` `deepseek-r1-8b-mlx`** *(échec 93.8%)* | 97% | 87% | 63% | 63% | 57% | 50% | 43% | 47% | 27% | 27% | 17% | 13% | · |

### 2.3 Taux de Co-Défaillance Jointe $\beta(70) = P(A < 70 \wedge B < 70)$ en %

| Paire | `M1` | `M2` | `M3` | `M4` | `M5` | `M6` | `M7` | `M8` | `M9` | `M10` | `M11` | `M12` | `M13` |
|---| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1` `gemma4-31b-mlx`** | *6.2%* | 0.0% | 6.2% | 3.1% | 6.2% | 6.2% | 6.2% | 3.1% | 6.2% | 6.2% | 6.2% | 6.2% | 3.1% |
| **`M2` `muse-glimmer-30b`** | 0.0% | *12.5%* | 6.2% | 12.5% | 9.4% | 12.5% | 9.4% | 12.5% | 9.4% | 12.5% | 12.5% | 9.4% | 12.5% |
| **`M3` `qwen4-35b-a3b`** | 6.2% | 6.2% | *37.5%* | 18.8% | 18.8% | 28.1% | 28.1% | 21.9% | 31.2% | 31.2% | 37.5% | 31.2% | 34.4% |
| **`M4` `inkling-2-mini`** | 3.1% | 12.5% | 18.8% | *34.4%* | 28.1% | 25.0% | 18.8% | 21.9% | 25.0% | 28.1% | 34.4% | 31.2% | 34.4% |
| **`M5` `gemma4-26b-a4b-mlx`** | 6.2% | 9.4% | 18.8% | 28.1% | *43.8%* | 34.4% | 28.1% | 34.4% | 40.6% | 37.5% | 43.8% | 43.8% | 40.6% |
| **`M6` `qwen3.8-27b`** | 6.2% | 12.5% | 28.1% | 25.0% | 34.4% | *50.0%* | 40.6% | 40.6% | 46.9% | 43.8% | 50.0% | 43.8% | 46.9% |
| **`M7` `mistral-small-4-119b`** | 6.2% | 9.4% | 28.1% | 18.8% | 28.1% | 40.6% | *56.2%* | 34.4% | 50.0% | 53.1% | 56.2% | 53.1% | 53.1% |
| **`M8` `qwen3-coder-next-80b`** | 3.1% | 12.5% | 21.9% | 21.9% | 34.4% | 40.6% | 34.4% | *53.1%* | 46.9% | 40.6% | 50.0% | 50.0% | 50.0% |
| **`M9` `qwen2.5-coder-7b`** | 6.2% | 9.4% | 31.2% | 25.0% | 40.6% | 46.9% | 50.0% | 46.9% | *71.9%* | 59.4% | 65.6% | 65.6% | 68.8% |
| **`M10` `qwen3-4b`** | 6.2% | 12.5% | 31.2% | 28.1% | 37.5% | 43.8% | 53.1% | 40.6% | 59.4% | *71.9%* | 65.6% | 62.5% | 68.8% |
| **`M11` `gemma4-e4b-gguf`** | 6.2% | 12.5% | 37.5% | 34.4% | 43.8% | 50.0% | 56.2% | 50.0% | 65.6% | 65.6% | *84.4%* | 78.1% | 78.1% |
| **`M12` `llama3.2-3b`** | 6.2% | 9.4% | 31.2% | 31.2% | 43.8% | 43.8% | 53.1% | 50.0% | 65.6% | 62.5% | 78.1% | *87.5%* | 81.2% |
| **`M13` `deepseek-r1-8b-mlx`** | 3.1% | 12.5% | 34.4% | 34.4% | 40.6% | 46.9% | 53.1% | 50.0% | 68.8% | 68.8% | 78.1% | 81.2% | *93.8%* |

---

## 3. Top Paires Complémentaires et Trajectoire d'Ensemble Oracle

![Trajectoire gloutonne oracle et réduction de co-défaillance](../output/2026-12-30_1320_benchmark_6_nouveaux_modeles_vs_existants_codefaillance_oracle_trajectory.png)

### 3.1 Top 10 des Paires tous gabarits confondus (classées par Qualité Oracle)

| Paire (`A` + `B`) | Familles | Poids cumulés | Co-résident `<52 Gio` | Meilleur seul $\bar{Q}$ | **Oracle paire $\bar{Q}$** | **Gain $\Delta_{\text{oracle}}$** | $\beta(70)$ [IC95 % CP] | Ratio $\beta/\beta_{\text{ind}}$ | $\kappa$ | $n_{\text{eff}}(2)$ | Sauvetage `A←B` / `B←A` |
|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `gemma4-31b-mlx` + `muse-glimmer-30b` | Google Gemma 4 × Meta Muse | 31.8 Gio | Oui | 95.06 | **100.00** | **+4.94** | 0.0% [0.0;10.9] | 0.00× | -0.09 | 2.22 | 100% / 100% |
| `gemma4-31b-mlx` + `qwen3-coder-next-80b` | Google Gemma 4 × Alibaba Qwen3-Next | 53.0 Gio | Non (séquentiel) | 95.06 | **98.19** | **+3.12** | 3.1% [0.1;16.2] | 0.94× | -0.01 | 2.03 | 50% / 94% |
| `gemma4-31b-mlx` + `qwen3-4b` | Google Gemma 4 × Alibaba Qwen3 | 19.5 Gio | Oui | 95.06 | **96.94** | **+1.88** | 6.2% [0.8;20.8] | 1.39× | 0.05 | 1.72 | 0% / 91% |
| `gemma4-31b-mlx` + `deepseek-r1-8b-mlx` | Google Gemma 4 × DeepSeek R1 | 25.8 Gio | Oui | 95.06 | **96.88** | **+1.81** | 3.1% [0.1;16.2] | 0.53× | -0.06 | 3.75 | 50% / 97% |
| `gemma4-31b-mlx` + `inkling-2-mini` | Google Gemma 4 × Thinking Machines | 33.6 Gio | Oui | 95.06 | **96.88** | **+1.81** | 3.1% [0.1;16.2] | 1.45× | 0.05 | 1.84 | 50% / 91% |
| `muse-glimmer-30b` + `qwen4-35b-a3b` | Meta Muse × Alibaba Qwen4 | 47.4 Gio | Oui | 87.97 | **96.12** | **+8.16** | 6.2% [0.8;20.8] | 1.33× | 0.08 | 1.82 | 50% / 83% |
| `gemma4-31b-mlx` + `qwen2.5-coder-7b` | Google Gemma 4 × Alibaba Qwen2.5 | 21.6 Gio | Oui | 95.06 | **95.69** | **+0.62** | 6.2% [0.8;20.8] | 1.39× | 0.05 | 1.72 | 0% / 91% |
| `gemma4-31b-mlx` + `qwen4-35b-a3b` | Google Gemma 4 × Alibaba Qwen4 | 50.0 Gio | Non (séquentiel) | 95.06 | **95.69** | **+0.62** | 6.2% [0.8;20.8] | 2.67× | 0.20 | 1.50 | 0% / 83% |
| `gemma4-31b-mlx` + `mistral-small-4-119b` | Google Gemma 4 × Mistral AI v4 | 63.4 Gio | Non (séquentiel) | 95.06 | **95.69** | **+0.62** | 6.2% [0.8;20.8] | 1.78× | 0.10 | 1.63 | 0% / 89% |
| `gemma4-31b-mlx` + `llama3.2-3b` | Google Gemma 4 × Meta Llama 3.2 | 19.1 Gio | Oui | 95.06 | **95.06** | **+0.00** | 6.2% [0.8;20.8] | 1.14× | 0.02 | 1.82 | 0% / 93% |

### 3.2 Trajectoire Gloutonne d'Ensemble ($k = 1 \dots 8$)

| Taille $k$ | Modèle ajouté | Groupe | Famille | Qualité Oracle $\bar{Q}_k$ | Réussite Oracle ($\ge 70$) | Co-défaillance résiduelle $\beta_k(70)$ |
|:---:|---|:---:|---|:---:|:---:|:---:|
| 1 | `gemma4-31b-mlx` | EXISTING | Google Gemma 4 | **95.06** | 93.8 % | 6.2 % (2/32) |
| 2 | `muse-glimmer-30b` | NEW | Meta Muse | **100.00** | 100.0 % | 0.0 % (0/32) |
| 3 | `qwen4-35b-a3b` | NEW | Alibaba Qwen4 | **100.00** | 100.0 % | 0.0 % (0/32) |
| 4 | `inkling-2-mini` | NEW | Thinking Machines | **100.00** | 100.0 % | 0.0 % (0/32) |
| 5 | `gemma4-26b-a4b-mlx` | EXISTING | Google Gemma 4 | **100.00** | 100.0 % | 0.0 % (0/32) |
| 6 | `qwen3.8-27b` | NEW | Alibaba Qwen3.8 | **100.00** | 100.0 % | 0.0 % (0/32) |
| 7 | `mistral-small-4-119b` | NEW | Mistral AI v4 | **100.00** | 100.0 % | 0.0 % (0/32) |
| 8 | `qwen3-coder-next-80b` | NEW | Alibaba Qwen3-Next | **100.00** | 100.0 % | 0.0 % (0/32) |

### 3.3 Sensibilité Multi-Seuils ($\tau \in \{50, 60, 70, 80\}$) : Meilleur Nouveau vs Meilleur Existant

Comparaison directe entre `muse-glimmer-30b` (nouveau) et `gemma4-31b-mlx` (existant) :

| Seuil $\tau$ | Réussite Nouveau | Réussite Existant | $n_{11}$ (2 réussissent) | $n_{10}$ (Nouveau seul) | $n_{01}$ (Existant sauve Nouveau) | $n_{00}$ (Co-échec) | $\beta(\tau)$ observé [IC95 % CP] | $\beta_{\text{indép}}$ | $\kappa$ | $n_{\text{eff}}(2)$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **50** | 87.5 % | 93.8 % | 26 | 2 | 4 | 0 | 0.0 % [0.0;10.9] | 0.8 % | -0.09 | 2.22 |
| **60** | 87.5 % | 93.8 % | 26 | 2 | 4 | 0 | 0.0 % [0.0;10.9] | 0.8 % | -0.09 | 2.22 |
| **70** | 87.5 % | 93.8 % | 26 | 2 | 4 | 0 | 0.0 % [0.0;10.9] | 0.8 % | -0.09 | 2.22 |
| **80** | 87.5 % | 93.8 % | 26 | 2 | 4 | 0 | 0.0 % [0.0;10.9] | 0.8 % | -0.09 | 2.22 |

---

## 4. Analyse des Motifs d'Échec (Autopsie des Tâches Discriminantes)

| Tâche (`id`) | Domaine | Modèles réussissant (`/13`) | Nouveaux (`/6`) | Existants (`/7`) | $\bar{Q}$ moyen | Modèles ayant résolu la tâche ($Q \ge 70$) |
|---|---|:---:|:---:|:---:|:---:|---|
| `S01_ifeval_lipogram_acrostic_fr` | `STRUCTURED_AGENTIC` | 1/13 | 0/6 | 1/7 | 23.2 | `gemma4-31b-mlx` |
| `M05_constrained_derangements` | `MATH_STEM` | 2/13 | 1/6 | 1/7 | 15.4 | `gemma4-31b-mlx`, `qwen4-35b-a3b` |
| `C01_interval_k_overlap` | `CODE_SWE` | 2/13 | 2/6 | 0/7 | 24.6 | `muse-glimmer-30b`, `qwen3-coder-next-80b` |
| `L05_banker_deadlock_safety` | `LOGIC_EPISTEMIC` | 2/13 | 1/6 | 1/7 | 25.2 | `gemma4-31b-mlx`, `muse-glimmer-30b` |
| `C08_unified_diff_apply` | `CODE_SWE` | 2/13 | 1/6 | 1/7 | 27.7 | `gemma4-31b-mlx`, `qwen4-35b-a3b` |
| `S02_strict_invoice_json_reconcile` | `STRUCTURED_AGENTIC` | 3/13 | 2/6 | 1/7 | 41.8 | `muse-glimmer-30b`, `inkling-2-mini`, `deepseek-r1-8b-mlx` |
| `C04_rolling_median_stream` | `CODE_SWE` | 4/13 | 2/6 | 2/7 | 30.8 | `gemma4-31b-mlx`, `muse-glimmer-30b`, `mistral-small-4-119b`, `qwen3-4b` |
| `M02_exoplanet_kepler_period` | `MATH_STEM` | 4/13 | 2/6 | 2/7 | 30.8 | `gemma4-31b-mlx`, `muse-glimmer-30b`, `mistral-small-4-119b`, `qwen3-4b` |

