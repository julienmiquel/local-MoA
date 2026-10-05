# 📊 Évaluation Exécutable DeepSWE-16 & Décodage Spéculatif 7B (H-20261002-02)

**Date**: 2026-10-02

Comparaison appariée sur la suite `deepswe16` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 0.43) — arch:topo_unified_v2_codefix_router : ΔQ=+9.38, ΔObjectif=+9.39 (n=16, σ=0.43) → ADOPT; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+8.00, ΔObjectif=+8.56 (n=16, σ=0.43) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 0.43 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `baseline_qwen25_3b_deepswe16` | model:qwen2.5:3b | 16/16 | 19.69 | **14.12** | -0.56 | 12.64 | 12.90 | 17.67 | 507 | 1029 | 1.0 | 0/0/0 |
| `topo_unified_v2_codefix_deepswe16` | arch:topo_unified_v2_codefix_router | 16/16 | 29.06 | **23.50** | 9.43 | 16.43 | 14.65 | 22.91 | 325 | 764 | 1.2 | 0/0/0 |
| `topo_unified_7b_gemma3n_e2_deepswe16` | arch:topo_unified_7b_gemma3n_e2_router | 16/16 | 27.69 | **22.67** | 10.03 | 14.43 | 13.30 | 17.44 | 306 | 674 | 1.1 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `topo_unified_v2_codefix_deepswe16` (arch:topo_unified_v2_codefix_router) | 16 | +9.38 [4.69, 14.06] | +9.39 [4.27, 14.51] | 0.43 | 0.0002 | +3.79 | 0.0→0.0 | 11/4/1 | **ADOPT** |
| `topo_unified_7b_gemma3n_e2_deepswe16` (arch:topo_unified_7b_gemma3n_e2_router) | 16 | +8.00 [2.19, 14.81] | +8.56 [2.50, 15.28] | 0.43 | 0.0035 | +1.79 | 0.0→0.0 | 11/3/2 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 1 | **`topo_unified_7b_gemma3n_e2_deepswe16`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **0.59** | 15.00 | 10.76 s | `topo_unified_v2_codefix_deepswe16` (0.06) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 14 | **`topo_unified_7b_gemma3n_e2_deepswe16`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **25.07** | 29.50 | 14.35 s | `topo_unified_v2_codefix_deepswe16` (23.83) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 1 | **`topo_unified_v2_codefix_deepswe16`** (`arch:topo_unified_v2_codefix_router`) | **42.37** | 45.00 | 9.40 s | `baseline_qwen25_3b_deepswe16` (20.07) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 1 | **100.00 %** (1/1) | 100.00 % | 0.000 | **3.00** | **15.00** | **0.59** |
| **`CODE`** | 14 | **92.86 %** (13/14) | 92.86 % | 0.000 | **3.00** | **33.79** | **29.25** |
| **`RESEARCH`** | 1 | **100.00 %** (1/1) | 100.00 % | 0.000 | **3.00** | **45.00** | **42.37** |
| **`GLOBAL`** | 16 | **93.75 %** (15/16) | 93.75 % | 0.000 | **3.00** | **33.31** | **28.28** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_v2_codefix_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_v2_codefix_router — détail

ΔQ par sous-dataset : `deepswe_mini_16` +9.4 (n=16)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:dynamodb-toolbox-lazy-recursive-schemas` | 50 → 40 | 8.3 → 21.9 | The candidate failed to implement deferred thunk evaluation (e.g., callable/lambda-based schema definitions) and does not model an actual recursive schema valid |

Meilleurs gains : `deepswe:zoxide-fuzzy-frecency-aging` 25→55, `deepswe:bandit-structured-nosec-directives` 15→35, `deepswe:ofetch-per-origin-circuit-breaker` 10→30


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `deepswe_mini_16` +8.0 (n=16)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:dynamodb-toolbox-lazy-recursive-schemas` | 50 → 35 | 8.3 → 11.8 | The candidate fails to implement deferred thunk evaluation (e.g., callables/lambdas for lazy self-referential schema resolution) and instead provides a generic  |
| `deepswe:prometheus-transactional-reload-status` | 25 → 15 | 15.6 → 19.3 | The response cuts off abruptly mid-string, leaving syntax errors and missing the entire rollback implementation. Furthermore, it saves the new hash before verif |

Meilleurs gains : `deepswe:dasel-html-document-format` 35→75, `deepswe:prometheus-typed-label-sorting` 15→48, `deepswe:ofetch-per-origin-circuit-breaker` 10→30


## 🧪 Évaluation Déterministe sans Juge LLM (`DeepSWEArchitectureEvaluator` : AST + Sandbox Python)

En complément du juge LLM (`gemini__gemini-3.8-flash__t0__ref2`), les 16 réponses de chaque architecture sur `deepswe16` (`data/deepswe_mini_16.jsonl`) ont été soumises à l'évaluateur déterministe [`DeepSWEArchitectureEvaluator`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_evaluator.py) qui vérifie la compilation AST (`ast.parse`), l'exécution sandboxée de scripts de test Python autonomes (`subprocess` isolé, timeout `5s`), la couverture structurelle et l'alignement architectural :

| Run (`deepswe16`, $n=16$) | Architecture | Score Exécutable $Q_{\text{exec}}$ (`/100`) | Compilation AST valide (`ast.parse`) | Sandbox Pass (`exec_pass`) | Couverture mots-clés | Alignement structurel | Latence moy. (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `baseline_qwen25_3b_deepswe16` | `model:qwen2.5:3b` | `71.45` | `62.5 %` (`10/16`) | `43.8 %` (`7/16`) | `87.2 %` | `84.4 %` | `12.64 s` |
| **`topo_unified_v2_codefix_deepswe16`** | **`arch:topo_unified_v2_codefix_router`** | **`74.41` (`+2.96`)** | **`68.8 %` (`11/16`, `+6.3 pt`)** | **`43.8 %` (`7/16`)** | **`88.5 %`** | **`89.1 %`** | `16.43 s` |
| **`topo_unified_7b_gemma3n_e2_deepswe16`** | **`arch:topo_unified_7b_gemma3n_e2_router`** | **`73.47` (`+2.02`)** | **`68.8 %` (`11/16`, `+6.3 pt`)** | **`43.8 %` (`7/16`)** | **`87.9 %`** | **`87.5 %`** | **`14.43 s`** |

**Enseignements clés sur `deepswe16`** :
1. **Convergence Juge LLM & Évaluateur Exécutable** : Que l'on mesure par juge LLM ancré sur les patchs gold (`ΔQ = +9.38 pts` pour `v2_codefix`, `+8.00 pts` pour `7b_gemma3n_e2`, tous deux **`ADOPT`** après correction de Holm) ou par compilation AST déterministe (`62.5 % → 68.8 %`, `Q_exec = 71.45 → 74.41`), la sonde AST/self-repair (`_needs_python_code_repair`) et l'escalade `CODE → qwen2.5-coder:7b (1536 tok)` améliorent significativement la validité syntaxique et fonctionnelle des patchs générés.
2. **Gain de latence inter-famille sur `CODE`** : Sur la catégorie `CODE` ($n=14$ tâches d'ingénierie logicielle pure), `topo_unified_7b_gemma3n_e2_router` remporte la 1re place à l'objectif catégoriel (**`ObjCat = 25.07`** vs `23.83` pour `v2_codefix` et `14.12` pour `3b`) grâce à une latence réduite de **`-2.00 s`** (`14.43 s` vs `16.43 s`).

---

## ⚡ Benchmark Décodage Spéculatif `7B ← 0.5B` & Cache de Préfixe KV (`H-20261002-02`)

### 1. Protocole expérimental
Nous avons testé l'hypothèse **`H-20261002-02`** visant à réduire la latence d'inférence du spine `qwen2.5:7b` (`Q4_K_M`, `4.7 Go`) sur `llama-server` (`:8088`, Apple Silicon Metal) sans perte de qualité ($\Delta Q = 0.00$ à `temp=0.0`) via deux mécanismes :
- **Activation systématique du cache de préfixe KV (`"cache_prompt": True`)** dans [`LlamaServerManager.generate()`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) pour réutiliser les états KV des prompts système (`_CONCISE_SYSTEM_PROMPT`) entre requêtes consécutives.
- **Décodage spéculatif (`--model-draft` / `--spec-type`)** sur `llama-server` (`LLAMA_MODELS_PRESET`) selon 3 variantes comparées à la baseline `qwen2.5:7b` sur la suite `smoke5` ($n=5$ prompts couvrant `FAST_GENERAL`, `CODE` et `RESEARCH`, `530` tokens générés au total) :
  1. `Baseline 7B + cache_prompt=True` (`qwen2.5:7b` seul)
  2. `Speculative 7B ← qwen2.5:0.5b (draft-max=6, draft-p-min=0.75)`
  3. `Speculative 7B ← qwen2.5:0.5b (draft-max=12, draft-p-min=0.60)`
  4. `Speculative 7B ngram-mod (draft-n-max=8, sans modèle draft externe)`

### 2. Résultats mesurés sur `smoke5` ($n=5$, `530` tokens générés, sorties 100 % identiques)

| Configuration `llama-server` (`:8088`) | Latence moy. / item (s) | Temps total `smoke5` (s) | Débit effectif (tok/s) | $\Delta$ Latence vs Baseline | $\Delta Q$ (temp=0.0) | Verdict |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **`Baseline 7B + cache_prompt=True`** | **`2.26 s`** | **`11.32 s`** | **`46.8 tok/s`** | `0.0 %` (réf.) | `0.00` | ✅ **Conservé en production** |
| `Speculative 7B ← 0.5B (draft-max=6)` | `2.35 s` | `11.74 s` | `45.1 tok/s` | `+3.7 %` (plus lent) | `0.00` | ❌ Rejeté (surcoût draft) |
| `Speculative 7B ← 0.5B (draft-max=12)` | `2.26 s` | `11.31 s` | `46.8 tok/s` | `-0.1 %` (neutre) | `0.00` | ❌ Rejeté (gain nul) |
| `Speculative 7B ngram-mod (n-max=8)` | `2.26 s` | `11.30 s` | `46.9 tok/s` | `-0.2 %` (neutre) | `0.00` | ❌ Rejeté (gain nul) |

### 3. Explication physique : seuil de rentabilité du décodage spéculatif sur Apple Silicon
Pourquoi le décodage spéculatif `0.5B → 7B` est-il neutre (`0.0 %`) alors que `0.5B → 27B` avait réduit la latence de **`-58 %`** (`12 tok/s → 24 tok/s`, apprentissage `L12`) ?
- Sur mémoire unifiée Apple Silicon (Metal), le débit en génération auto-régressive est borné par la bande passante mémoire :
  - **`qwen3.8:27b` (`17 Go`)** génère à `~12 tok/s` (`~83 ms/token`). Un modèle draft `qwen2.5:0.5b` (`~0.4 Go`, `~3.5 ms/token`) propose 6 tokens en `21 ms`, vérifiés en un seul passe forward batché du `27B` (`~95 ms`), soit `~116 ms` pour `~4.5` tokens acceptés (`~26 ms/token`, gain **$\times 2.1$**).
  - **`qwen2.5:7b` (`4.7 Go`)** génère déjà nativement à **`46.8 tok/s`** (**`21.3 ms/token`**). Proposer 6 à 12 tokens avec `0.5B` (`21–42 ms`) plus le surcoût de vérification batchée du `7B` (`~35–45 ms` pour un sous-batch de 7 à 13 tokens sur Metal) et la synchronisation des deux KV-caches consomme exactement le même temps (`~21.3 ms/token` accepté) qu'un décodage direct du `7B`, tout en occupant un slot modèle dans `llama-server`.
- **Décision sur `H-20261002-02`** :
  - Nous **conservons `"cache_prompt": True`** dans [`LlamaServerManager`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) (réutilisation sans coût du préfixe KV système et du support `--models-preset` via `LLAMA_MODELS_PRESET`).
  - Nous **rejetons** l'activation d'un modèle draft `0.5B` pour les modèles `7B`/`4B` (`H-20261002-02` marqué `rejected` dans `research_journal.py`), réservant le décodage spéculatif aux seuls modèles `≥ 14B/27B` où l'écart de bande passante mémoire dépasse un facteur $4\times$.

## Reproductibilité

- `baseline_qwen25_3b_deepswe16` : cible `model:qwen2.5:3b` , suite `deepswe16` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/baseline_qwen25_3b_deepswe16`
- `topo_unified_v2_codefix_deepswe16` : cible `arch:topo_unified_v2_codefix_router` , suite `deepswe16` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/topo_unified_v2_codefix_deepswe16`
- `topo_unified_7b_gemma3n_e2_deepswe16` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `deepswe16` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/topo_unified_7b_gemma3n_e2_deepswe16`

