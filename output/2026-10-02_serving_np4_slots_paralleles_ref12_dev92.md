# 📊 Serving llama-server -np 4 : workers 1/2/4 sur ref12 (dev92)

**Date**: 2026-10-02

Comparaison appariée sur la suite `dev92` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.40) — arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+2.49, ΔObjectif=+0.41 (n=92, σ=2.40) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+0.51, ΔObjectif=-6.36 (n=92, σ=2.40) → REJECT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 2.40 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `np4srv_w1_unified_7b_gemma3n_e2_dev92` | arch:topo_unified_7b_gemma3n_e2_router | 92/92 | 77.05 | **71.99** | 69.13 | 5.55 | 4.42 | 11.18 | 174 | 256 | 1.0 | 0/0/0 |
| `np4srv_w2_unified_7b_gemma3n_e2_dev92` | arch:topo_unified_7b_gemma3n_e2_router | 92/92 | 79.54 | **72.39** | 67.97 | 10.07 | 7.71 | 19.49 | 176 | — | — | 0/0/0 |
| `np4srv_w4_unified_7b_gemma3n_e2_dev92` | arch:topo_unified_7b_gemma3n_e2_router | 92/92 | 77.56 | **65.63** | 59.58 | 18.01 | 14.74 | 36.41 | 179 | — | — | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `np4srv_w2_unified_7b_gemma3n_e2_dev92` (arch:topo_unified_7b_gemma3n_e2_router) | 92 | +2.49 [-0.23, 5.50] | +0.41 [-2.46, 3.45] | 2.40 | 0.4121 | +4.52 | 0.0→0.0 | 27/45/20 | **INCONCLUSIVE → agrandir la suite** |
| `np4srv_w4_unified_7b_gemma3n_e2_dev92` (arch:topo_unified_7b_gemma3n_e2_router) | 92 | +0.51 [-1.95, 3.05] | -6.36 [-9.41, -3.42] | 2.40 | 1.0000 | +12.46 | 0.0→0.0 | 23/48/21 | **REJECT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 59 | **`np4srv_w2_unified_7b_gemma3n_e2_dev92`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **66.01** | 75.69 | 8.19 s | `np4srv_w1_unified_7b_gemma3n_e2_dev92` (65.96) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 11 | **`np4srv_w2_unified_7b_gemma3n_e2_dev92`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **92.02** | 95.45 | 12.09 s | `np4srv_w1_unified_7b_gemma3n_e2_dev92` (88.73) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 19 | **`np4srv_w4_unified_7b_gemma3n_e2_dev92`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **80.47** | 83.32 | 14.93 s | `np4srv_w2_unified_7b_gemma3n_e2_dev92` (78.58) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 3 | **`np4srv_w1_unified_7b_gemma3n_e2_dev92`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **88.42** | 89.33 | 18.22 s | `np4srv_w2_unified_7b_gemma3n_e2_dev92` (86.80) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 59 | **25.42 %** (15/59) | 3.11 % | 0.800 | **1.15** | **79.41** | **70.79** |
| **`CODE`** | 11 | **0.00 %** (0/11) | 0.00 % | 0.333 | **1.80** | **95.45** | **92.93** |
| **`RESEARCH`** | 19 | **21.05 %** (4/19) | 0.93 % | 1.000 | **1.00** | **84.63** | **82.92** |
| **`LONG_DOC`** | 3 | **0.00 %** (0/3) | 0.00 % | 0.000 | **3.00** | **90.00** | **88.69** |
| **`GLOBAL`** | 92 | **20.65 %** (19/92) | 1.60 % | 0.834 | **1.12** | **82.75** | **76.52** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +3.4 (n=14), `koala` +2.0 (n=19), `oasst` +5.5 (n=22), `selfinstruct` +1.0 (n=29), `vicuna` -1.0 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:496` | 92 → 50 | 12.3 → 29.7 | The assessment covers relevant R concepts well with practical coding questions and answers. However, the response cuts off abruptly mid-sentence at Question 6,  |
| `alpaca:341` | 95 → 75 | 9.7 → 19.5 | The response clearly outlines standard methods like sample and population variance. However, point 3 contains a mathematically incorrect formula, stating that v |
| `alpaca:414` | 58 → 45 | 8.5 → 11.5 | Instead of writing an original plot in Neal Stephenson's dense, systems-oriented style, the candidate directly lifts the title and core MacGuffin from Stephenso |
| `alpaca:609` | 88 → 75 | 3.9 → 5.8 | The list contains many genre classics, but it suffers from notable factual errors: 'The Postmortal' is a dystopian sci-fi novel by Drew Magary (not James S. A.  |
| `alpaca:722` | 88 → 75 | 0.8 → 3.1 | The suggestions fulfill the prompt, but several names feel robotic or awkward (e.g., 'AcquaintanceAllyChat', 'PalPalGroup') rather than natural and appealing fo |

Meilleurs gains : `alpaca:327` 15→88, `alpaca:647` 35→92, `alpaca:290` 45→88


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -0.3 (n=14), `koala` +0.6 (n=19), `oasst` +0.4 (n=22), `selfinstruct` +1.2 (n=29), `vicuna` -0.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:314` | 90 → 35 | 2.0 → 7.1 | While the candidate correctly answers 'yes', its technical explanation contains major factual errors. It completely reverses metallurgical facts by claiming the |
| `alpaca:496` | 92 → 55 | 12.3 → 57.7 | The assessment is well-structured across multiple core R competencies, but the response cuts off abruptly at the end of question 8 without providing the answer. |
| `alpaca:40` | 70 → 45 | 3.1 → 7.3 | The response contains major historical inaccuracies, most notably claiming that the British (rather than Samuel de Champlain and the French) established Quebec  |
| `alpaca:235` | 45 → 25 | 17.7 → 43.2 | The response suffers from severe mathematical blunders (conflating 0.3 * 10^8 with 3e-2) and cuts off abruptly before actually calculating the error bounds. |
| `alpaca:5` | 88 → 68 | 3.1 → 13.5 | The candidate correctly mentions essential safety fundamentals like the claw grip and using a sharp knife on a stable board. However, several points are confusi |

Meilleurs gains : `alpaca:280` 35→85, `alpaca:617` 25→65, `alpaca:25` 25→60


## Reproductibilité

- `np4srv_w1_unified_7b_gemma3n_e2_dev92` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261002-03` — données : `output/moa_runs/np4srv_w1_unified_7b_gemma3n_e2_dev92`
- `np4srv_w2_unified_7b_gemma3n_e2_dev92` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261002-03` — données : `output/moa_runs/np4srv_w2_unified_7b_gemma3n_e2_dev92`
- `np4srv_w4_unified_7b_gemma3n_e2_dev92` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261002-03` — données : `output/moa_runs/np4srv_w4_unified_7b_gemma3n_e2_dev92`

## Addendum — Débit agrégé vs latence individuelle (H-20261002-03)

Banc : `llama-server` dédié (port 8089, `-np 4 -c 32768` soit 8 192 tokens/slot, `--models-max 2`, Metal M4 Pro 48 Go), même architecture `topo_unified_7b_gemma3n_e2_router` (ref12), même suite `dev92` (92/92, 0 repli), seule variable : nombre de requêtes concurrentes (`--workers`).

| Workers | Latence moy. / p50 / p90 (s) | Temps total (s) | Débit (items/min) | Gain débit vs w1 | ΔQ [IC95] | ΔObjCat [IC95] | Décision |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 5,55 / 4,42 / 11,18 | 513 | 10,8 | — | — | — | référence |
| 2 | 10,07 / 7,71 / 19,49 | 471 | 11,7 | **+9 %** | +2,49 [−0,23 ; 5,50] | +0,41 [−2,46 ; 3,45] | INCONCLUSIVE |
| 4 | 18,01 / 14,74 / 36,41 | 427 | 12,9 | **+20 %** | +0,51 [−1,95 ; 3,05] | **−6,36 [−9,41 ; −3,42]** | **REJECT** |

**Conclusion** :
1. La qualité est inchangée (aucun ΔQ significatif) : le batching continu n'altère pas les sorties.
2. Le débit agrégé ne progresse que de +9 % (w2) à +20 % (w4) alors que la latence individuelle est multipliée par 1,8× à 3,2× : sur Apple Silicon, le décodage d'un 7B Q4 est déjà limité par la bande passante mémoire (≈ 47 tok/s), et les slots parallèles se partagent cette bande passante au lieu de l'additionner.
3. Sous l'objectif par catégorie (SLA 5 s pour `FAST_GENERAL`), `-np 4` est **REJECT** (−6,36 ObjCat) et `-np 2` **neutre**. **Recommandation production : conserver `-np 1`** pour un usage interactif mono-utilisateur ; `-np 2` n'a d'intérêt que pour du traitement batch hors-ligne (+9 % de débit).
4. vLLM n'a pas été testé : non installé, sans backend Metal sur macOS (CPU seul) et espace disque critique (9,2 Go libres) — gain attendu négatif face à llama.cpp Metal.
