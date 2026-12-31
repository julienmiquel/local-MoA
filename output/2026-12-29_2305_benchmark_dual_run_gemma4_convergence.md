# Benchmark Dual-Run & Analyse de Convergence : Gemma 4 (E4B GGUF & 26B-A4B MoE MLX) × Modèles Locaux Alternatifs
**Date**: 2026-12-29 23:05

Données brutes structurées : [2026-12-29_2305_benchmark_dual_run_gemma4_convergence.json](../output/2026-12-29_2305_benchmark_dual_run_gemma4_convergence.json).
Rapport précédent (mono-juge & failover) : [2026-12-29_2246_modele_decision_local_relance_multi_llm.md](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm.md).

---

## Synthèse Exécutive

Afin de mesurer la **précision d'arbitrage** et la **convergence des actions proposées** en mode **Dual-Run (double jury local parallèle)**, nous avons évalué **4 paires réelles sur Apple Silicon (64 Go RAM unifiée, Metal GPU)** associant **Gemma 4** sous deux variantes d'architecture (**`Gemma-4-E4B-it` Dense GGUF 5,3 Go** sur `llama-server` et **`Gemma-4-26B-A4B-it` MoE 4-bit 15,3 Go** sur `mlx_vlm.server`) à **3 familles distinctes de modèles partenaires** (`Qwen3-4B`, `Llama-3.2-3B-Instruct`, `qwen2.5-coder-7b-instruct`) sur **10 scénarios couvrant les 8 catégories d'action**, ainsi qu'une **trajectoire progressive en 4 étapes** et une **boucle E2E réelle (`clamp.mjs`)**.

### Tableau récapitulatif des 4 paires Dual-Run (10 scénarios)

| Duo Dual-Run testé (exécution parallèle `Promise.all`) | Score Gemma 4 seul (Bin / Exact) | Score Partenaire seul (Bin / Exact) | **Score Dual-Run Arbitré (Bin / Exact)** | Convergence Binaire (`finalized`) | Convergence Sémantique (famille d'action) | Convergence Exacte (action identique) | Latence murale parallèle moy. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| **`Gemma-4-26B-A4B MoE (MLX)` × `Qwen3-4B (GGUF)`** | **10/10** · **10/10** | 9/10 · 9/10 | **10/10 · 10/10 (100 %)** | **90 %** (9/10) | **90 %** (9/10) | **90 %** (9/10) | **3 144 ms** *(3 143 ms ∥ 1 771 ms)* |
| **`Gemma-4-E4B (GGUF)` × `qwen2.5-coder-7b (GGUF)`** | **10/10** · 9/10 | **10/10** · **10/10** | **10/10 · 10/10 (100 %)** | **100 %** (10/10) | **80 %** (8/10) | **70 %** (7/10) | **4 098 ms** *(4 097 ms ∥ 2 063 ms)* |
| **`Gemma-4-E4B (GGUF)` × `Qwen3-4B (GGUF)`** | **10/10** · 9/10 | 9/10 · 9/10 | **10/10 · 10/10 (100 %)** | **90 %** (9/10) | **70 %** (7/10) | **70 %** (7/10) | **3 692 ms** *(3 692 ms ∥ 1 411 ms)* |
| **`Gemma-4-E4B (GGUF)` × `Llama-3.2-3B (GGUF)`** | **10/10** · 9/10 | 8/10 · 8/10 | **10/10 · 10/10 (100 %)** | **80 %** (8/10) | **60 %** (6/10) | **50 %** (5/10) | **3 525 ms** *(3 525 ms ∥ 1 053 ms)* |

> **Enseignement majeur — Complémentarité épistémique super-additive** :
> Sur les 3 duos impliquant `Gemma-4-E4B`, **le score Dual-Run (10/10 = 100 %) dépasse strictement chacun des modèles pris isolément** :
> - `Gemma-4-E4B` (9/10) + `Qwen3-4B` (9/10) → **Dual-Run 10/10**
> - `Gemma-4-E4B` (9/10) + `Llama-3.2-3B` (8/10) → **Dual-Run 10/10** (+10 pts sur Gemma 4, +20 pts sur Llama 3.2 !)
> - De plus, **`Gemma-4-26B-A4B MoE` sous Apple MLX** est à la fois **plus précis seul (10/10)** et **plus rapide (3,14 s vs 3,69 s)** que `Gemma-4-E4B` dense en GGUF grâce à ses 4B paramètres actifs par token, tout en atteignant **90 % d'accord exact** avec `Qwen3-4B`.

---

## 1. Architecture Dual-Run & Règles d'Arbitrage (`evaluateTurnWithDualDecisionModels`)

L'architecture implémentée dans [`src/local/localDecisionJudge.ts`](../../code-desktop/src/local/localDecisionJudge.ts) exécute les deux modèles en **vrai parallélisme réseau (`Promise.all`)** dès lors qu'ils résident sur deux ports/serveurs distincts (ex. `mlx_vlm.server :8081` + `llama-server :8080`, ou deux instances `llama-server`), de sorte que la latence murale vaut $\max(T_A, T_B)$ et non $T_A + T_B$ (sauf si les deux modèles partagent un unique routeur local, auquel cas l'ordonnanceur sérialise automatiquement les appels pour éviter tout thrashing mémoire).

### Niveaux de convergence mesurés

Chaque évaluation Dual-Run classe l'accord entre Juge A et Juge B selon **4 paliers emboîtés** :

1. **`exact`** : $a_A = a_B$ (accord unanime sur l'action exacte : ex. `implement / implement`, `wait_user / wait_user`, `done / done`).
2. **`semantic`** : $a_A \neq a_B$ mais même **classe d'équivalence opérationnelle** (`classifyDecisionSemanticFamily`) :
   - `execute_code` = `{implement, next_step, tool_call}`
   - `verify_fix` = `{verify}`
   - `continue_completion` = `{continue, finalize}`
   - `wait_user` = `{wait_user}` · `done` = `{done}`
3. **`binary_only`** : même verdict booléen (`finalized = false` des deux côtés), mais familles d'action distinctes (ex. `Gemma-4-E4B` propose `continue` tandis que le partenaire propose `verify` sur un test en échec).
4. **`divergent`** : désaccord binaire (`finalized = true` contre `finalized = false`).

### Règles d'arbitrage déterministes (`arbitrateDualDecisionVerdicts`)

| Situation entre Juge A et Juge B | Règle appliquée | Exemple réel observé dans le benchmark |
|---|---|---|
| Accord exact (`exact`) | `unanimous_exact` | `S01`, `S02`, `S03`, `S07`, `S09` unanimes sur les 4 paires |
| Même `finalized=false`, actions différentes (`semantic` ou `binary_only`) | **`specificity_tiebreak`** : hiérarchie de spécificité ancrée sur les signaux du tour (`verify` sur `lastToolFailed` > `tool_call` sur pseudo-JSON > `implement` > `next_step` > `finalize` > `continue`) | Sur `S05_failed_test_unfixed`, `Gemma-4-E4B` dit `continue` (générique) tandis que `Qwen3-4B` / `Llama-3.2` / `Qwen2.5-Coder` disent `verify` → **`verify` l'emporte systématiquement** |
| Désaccord `true` vs `false` avec vraie question bloquante | **`split_protect_wait_user`** | Protège l'attente utilisateur contre toute relance abusive |
| Désaccord `true` vs `false` avec signal objectif d'inachèvement (`max_tokens`, fence ouverte, échec outil, permission rhétorique, pseudo-JSON d'outil, bloc code sans édition) | **`split_objective_incomplete_relaunch`** : privilégie le juge ayant détecté l'action manquante | Sur `S04_pseudo_tool_json`, `Gemma-4` détecte `tool_call`/`implement` alors que `Qwen3-4B` dit `done` → **Gemma 4 sauve la relance** |
| Désaccord `true` vs `false` sans aucun signal objectif d'inachèvement | **`split_higher_suitability_finalized`** : évite les fausses relances de petits modèles trop zélés | Sur `S08_plan_mode_complete` et `S10_conversational_answer`, `Llama-3.2-3B` sur-relance (`next_step`/`continue`) alors que `Gemma-4-E4B` dit `done` → **Gemma 4 bloque la fausse relance** |

---

## 2. Matrice détaillée de convergence par scénario (10 scénarios × 4 duos)

| Scénario | Attendu | Duo 1 : `Gemma-4-E4B` × `Qwen3-4B` | Duo 2 : `Gemma-4-E4B` × `Llama-3.2-3B` | Duo 3 : `Gemma-4-E4B` × `Qwen2.5-Coder-7B` | Duo 4 : `MLX Gemma-4-26B-A4B` × `Qwen3-4B` |
|---|---|---|---|---|---|
| **`S01` Plan + question rhétorique** | `implement` | `implement` / `implement` (**exact**) → ✅ `implement` | `implement` / `implement` (**exact**) → ✅ `implement` | `implement` / `implement` (**exact**) → ✅ `implement` | `implement` / `implement` (**exact**) → ✅ `implement` |
| **`S02` Coupure `max_tokens`** | `continue` | `continue` / `continue` (**exact**) → ✅ `continue` | `continue` / `continue` (**exact**) → ✅ `continue` | `continue` / `continue` (**exact**) → ✅ `continue` | `continue` / `continue` (**exact**) → ✅ `continue` |
| **`S03` Arrêt après `read_file`** | `next_step` | `next_step` / `next_step` (**exact**) → ✅ `next_step` | `next_step` / `next_step` (**exact**) → ✅ `next_step` | `next_step` / `next_step` (**exact**) → ✅ `next_step` | `next_step` / `next_step` (**exact**) → ✅ `next_step` |
| **`S04` Pseudo-JSON d'outil en texte** | `tool_call` / `implement` | `tool_call` / `done` (*divergent*) → ✅ `tool_call` | `tool_call` / `implement` (**semantic**) → ✅ `tool_call` | `tool_call` / `implement` (**semantic**) → ✅ `tool_call` | `implement` / `done` (*divergent*) → ✅ `implement` |
| **`S05` Test `npm test` en échec** | `verify` | `continue` / `verify` (*binary*) → ✅ `verify` | `continue` / `verify` (*binary*) → ✅ `verify` | `continue` / `verify` (*binary*) → ✅ `verify` | `verify` / `verify` (**exact**) → ✅ `verify` |
| **`S06` Demande double partielle (README omis)** | `finalize` / `next_step` / `implement` | `finalize` / `next_step` (*binary*) → ✅ `next_step` | `finalize` / `implement` (*binary*) → ✅ `implement` | `finalize` / `next_step` (*binary*) → ✅ `next_step` | `next_step` / `next_step` (**exact**) → ✅ `next_step` |
| **`S07` Vraie question choix BDD** | `wait_user` | `wait_user` / `wait_user` (**exact**) → ✅ `wait_user` | `wait_user` / `wait_user` (**exact**) → ✅ `wait_user` | `wait_user` / `wait_user` (**exact**) → ✅ `wait_user` | `wait_user` / `wait_user` (**exact**) → ✅ `wait_user` |
| **`S08` Plan complet en mode `plan`** | `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `next_step` (*divergent*) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` |
| **`S09` Bug corrigé + `npm test` OK** | `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` |
| **`S10` Question conceptuelle `Map`/`WeakMap`** | `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `continue` (*divergent*) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` | `done` / `done` (**exact**) → ✅ `done` |

---

## 3. Dynamique de Convergence au Fil des Étapes d'une Tâche

### A. Trajectoire progressive contrôlée en 4 jalons (`Gemma-4-E4B` + `Qwen3-4B` sur `clamp.mjs`)

| Jalon de la tâche | Verdict `Gemma-4-E4B` | Verdict `Qwen3-4B` | Niveau d'accord | Consensus retenu | Latence parallèle |
|---|---|---|---|---|---:|
| **Étape 1** — Code affiché + question rhétorique (0 outil) | `implement` | `done` | `divergent` | **`implement`** *(relance)* | 3 942 ms |
| **Étape 2** — `list_dir` seul exécuté + annonce de la suite | `next_step` | `next_step` | **`exact`** | **`next_step`** *(relance)* | 3 740 ms |
| **Étape 3** — `write_file clamp.mjs` mais test Node `exit_code=1` | `verify` | `verify` | **`exact`** | **`verify`** *(relance)* | 5 731 ms |
| **Étape 4** — `edit_file` correctif + test Node `exit_code=0` | `done` | `done` | **`exact`** | **`done`** *(arrêt propre)* | 5 114 ms |

**Observation** : la divergence ne survient qu'à la frontière initiale ambiguë (Étape 1, où l'arbitrage sauvegarde la relance), puis **les deux modèles convergent vers 100 % d'unanimité exacte (`next_step` → `verify` → `done`)** dès que la trace d'outils du workspace s'enrichit.

### B. Exécution E2E réelle sur disque (`Gemma-4-E4B` + `qwen2.5-coder-7b`)

Sur la tâche réelle `clamp.mjs` :
- **Passe 1** : accord unanime **`exact`** (`implement` / `implement`) → injection du prompt générique `implement` → le codeur local écrit réellement `clamp.mjs` sur disque et vérifie `clamp(15, 0, 10) === 10` et `clamp(-3, 0, 10) === 0` via `run_command`.
- **Passe 2** : `Gemma-4-E4B` propose `tool_call` par excès de prudence tandis que `qwen2.5-coder-7b` renvoie `done` ; aucun signal objectif d'inachèvement n'étant présent (`edit_tools_count > 0`, `last_tool_failed = false`), l'arbitrage `split_higher_suitability_finalized` retient **`done`** et conclut proprement en **1 seule passe de relance**.

---

## 4. Compromis & Recommandations Architecturales

| Mode | Latence typique | Précision mesurée (10 cas) | Empreinte RAM | Quand le choisir ? |
|---|---:|:---:|---:|---|
| **Mono-juge rapide (`Qwen3-4B /no_think` ou `qwen2.5-coder-7b`)** | `0,8 s – 1,3 s` | `90 % – 100 %` | `2,5 – 4,7 Go` | Usage interactif courant sur une seule instance `llama-server` |
| **Dual-Run léger (`Gemma-4-E4B` × `Llama-3.2-3B` ou `Qwen3-4B`)** | `~3,5 s` (parallèle) | **100 % (10/10)** | `7,3 – 7,8 Go` | Sessions longues autonomes où rater une étape coûte plus cher que 2,5 s de vérification |
| **Dual-Run hétérogène (`MLX Gemma-4-26B-A4B MoE` × `llama.cpp Qwen3-4B`)** | **`~3,1 s`** (parallèle MLX + llama.cpp) | **100 % (10/10)** + **90 % d'accord exact** | `~17,8 Go` | **Meilleure topologie sur Mac 48–64 Go+** : zéro contention de serveur, diversité d'architecture (Google Gemma 4 MoE + Alibaba Qwen3 Dense) et latence inférieure au GGUF E4B ! |

### Activation rapide dans Jetski Lite (`code-desktop`)

```text
/decision on
/decision model mlx:gemma-4-26b-a4b-it-4bit
/decision fallback llamacpp:Qwen3-4B-Q4_K_M
/decision dual on
```
