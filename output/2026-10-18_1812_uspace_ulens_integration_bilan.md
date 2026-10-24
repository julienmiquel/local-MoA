# 🧭 Intégration de U-Space & U-Lens (`s2labres/U-Space`) dans Google ADK (`topo_adk_uspace_guarded`) — Détection d'Incertitude Single-Pass et Remédiation Anti-Hallucination

**Date**: 2026-10-18 18:12

> **🔍 Correctif Forensique (Erratum du 2026-10-18 22:22)** : Voir [`output/2026-10-18_2222_correctif_forensique_debit_multi_serveurs_llama_cpp.md`](../output/2026-10-18_2222_correctif_forensique_debit_multi_serveurs_llama_cpp.md) — le maintien simultané de 2 modèles (`gemma3n_e4b` + `qwen2.5_7b`, `9,95 Go / 48 Go`) dans 2 processus `llama-server` n'a **aucun impact (`0,0 %`)** sur le débit de génération (`48.30 t/s` vs `47.75 t/s` en test A/B) ; le palier ponctuel à `21.7 t/s` provenait de la contention CPU sur les 10 P-cores (`--threads 10`), de l'extinction d'écran (`[System: PrevIdle]`) et des démons concurrents (`language_server_macos_arm`, `CrowdStrike Falcon`), désormais corrigés dans [`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py).

## 1. Résumé Exécutif

Ce rapport documente l'intégration complète du cadre géométrique et distributionnel **[`s2labres/U-Space`](https://github.com/s2labres/U-Space)** (*"U-Space: Uncovering When and Why Uncertainty Arises in Language Models"*, Braun,iland, Rohrbach, 2026 — arXiv:2610.09087) au sein de notre moteur d'inférence natif `llama-server` et de l'architecture Google ADK ([`local_llm_adk`](../local_llm_adk)).

| Métrique (`pdev42`, $n=42$, juge `gemini-3.8-flash` `-noref`) | Baseline `f1_adk_gemma3n_e2_pdev42` | v1 `uspace_guarded_pdev42` (Dual-LLM) | v2 `uspace_guarded_v2_pdev42` (LLM seul) | v3 `uspace_guarded_v3_pdev42` (Tools v1) | **v4 `uspace_guarded_v4_pdev42` (Tools + Sandbox)** | **Écart v4 vs Baseline** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Qualité ITT (`/100`)** | `83.91` | `84.93` | `86.55` | `87.26` | **`89.98`** | **`+6.07` (`IC95 [+1.88, +11.14]`, $p = 0.0140$)** |
| **Objectif Catégorie ITT** | `79.34` | `79.04` | `81.80` | `81.97` | **`83.98`** | **`+4.64` (`IC95 [+0.44, +9.57]`)** |
| **Composite Uniforme ITT** | `75.92` | `74.68` | `78.17` | `77.40` | **`78.92`** | **`+3.00`** |
| **Victoires / Nuls / Défaites** | — | `11 / 24 / 7` | `11 / 23 / 8` | `13 / 21 / 8` | **`14 / 25 / 3`** | **Décision : `ADOPT` (4/4 catégories gagnées)** |
| **Co-défaillance $\beta(70)$ Globale** | `16.67 %` (`7/42`) | `14.29 %` | `11.90 %` | `9.52 %` | **`7.14 %` (`3/42`)** | **`-9.53 pts` ($\div 2,33$)** |
| **Co-défaillance $\beta(70)$ `FAST_GENERAL`** | `8.70 %` (`2/23`) | `8.70 %` | `4.35 %` | `4.35 %` | **`4.35 %` (`1/23`)** | **`-4.35 pts` ($\div 2$)** |
| **Qualité `RESEARCH` ($n=12$)** | `77.33` | `77.92` | `80.67` | `82.67` | **`89.67`** | **`+12.34 pts` (égale le plafond Oracle `89.67`)** |
| **Intégrité G1 (`leak_scan.py`)** | `CRITICAL=0 HIGH=0` | `CRITICAL=0 HIGH=0` | `CRITICAL=0 HIGH=0` | `CRITICAL=0 HIGH=0` | **`CRITICAL=0 HIGH=0`** | **100 % conforme** |
| **Sonde contrefactuelle G4 (`perturbation_probe.py`)** | `ECHO 0/12` | `ECHO 0/12` | `CLEAN (ECHO 0/12)` | `CLEAN (ECHO 0/12)` | **`CLEAN (ECHO 0/12, PASS 58 %)`** | **100 % conforme** |

---

## 2. Fondements Mathématiques & Implémentation Native GGUF (`uspace_signals.py`)

Le module [`local_llm_adk/inference/uspace_signals.py`](../local_llm_adk/inference/uspace_signals.py) implémente fidèlement les équations de `s2labres/U-Space/src/uspace.py` et `src/ulens.py` sans nécessiter le chargement PyTorch/HuggingFace du modèle en double en mémoire :

1. **Lecture directe GGUF v3 & Déquantification (`Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`)** :
   - La classe [`GGUFUSpaceBasis`](../local_llm_adk/inference/uspace_signals.py#L290-L476) lit les métadonnées et les tenseurs `token_embd.weight` ($W_U$) et `output_norm.weight` ($\gamma$) directement depuis les fichiers locaux GGUF (`models/gguf/gemma3n_e4b.gguf`, `models/gguf/qwen2.5_7b.gguf`) en `< 15 ms` avec `0 Mo` d'empreinte VRAM supplémentaire.
   - Chaque vecteur d'unembedding est pondéré par la couche RMSNorm finale : $w_v = \gamma \odot W_{U,v}$, puis normalisé : $u_v = \text{unit}(w_v)$.

2. **Base Orthonormée de Löwdin $U \in \mathbb{R}^{H \times 4}$ sur les 4 Catégories d'Incertitude** :
   - À partir du dictionnaire officiel [`USPACE_TERMS`](../local_llm_adk/inference/uspace_signals.py#L43-L169) (`ambiguity`, `incompleteness`, `conflicting_evidence`, `general_uncertainty`), nous calculons la direction bipolaire $m_c = \text{unit}(\mu_c^{(+)} - \mu_c^{(-)})$ pour chaque catégorie $c \in \{1..4\}$, puis appliquons l'orthonormalisation symétrique de Löwdin ([`lowdin`](../local_llm_adk/inference/uspace_signals.py#L208-L218)) :
     $$U = M(M^\top M)^{-1/2} \cdot \text{diag}(\text{sign}(\text{diag}(U^\top M)))$$
   - Sur `gemma3n_e4b.gguf` ($H = 2048$), l'alignement diagonal atteint $\text{diag}(U^\top M) = [0.877, 0.918, 0.923, 0.900]$ et projette exactement les termes hors-échantillon vers leur coin respectif du 4-simplexe (`"ambiguous" → ambiguity`, `"unknown" → incompleteness`, `"contradictory" → conflicting_evidence`, `"doubtful" → general_uncertainty`).

3. **Estimateurs Single-Pass U-Space & U-Lens (`< 1 ms` par réponse)** :
   - À partir des `top_logprobs=20` retournés par `llama-server`, chaque pas de génération $t$ est projeté dans $\mathbb{R}^4$ via $z_t = \sum_{k=1}^{K} p_{t,k} (u_{v_{t,k}} U - z_{\text{neutral}})$.
   - L'alignement au cône positif ([`a_cone`](../local_llm_adk/inference/uspace_signals.py#L221-L235)) et la métrique hybride **U-Lens** sont calculés en une seule passe :
     $$g(z) = \log\left(1 + \exp(\sqrt{4}\,\hat{z})\right), \quad A_{\text{cone}}(z) = \|g(z)\|_2, \quad \text{shares}_c = \frac{g_c(z)}{\sum_j g_j(z)}$$
     $$\text{U-Lens} = A_{\text{cone}}(\bar{z}) \times \text{PE}, \quad \text{U-Lens}_{\text{debiased}} = \frac{A_{\text{cone}}(\bar{z}) \times \text{PE}}{1 + 0.15 \max(0, \ln T - \ln 32)}$$
   - Sont également extraits en temps réel : `predictive_entropy` ($\text{PE}$), `max_entropy`, `p95_entropy`, `mean_nll`, `deepconf`, `self_certainty`, `msp`, ainsi que l'entropie focale sur les tokens numériques (`focal_numeric_max_entropy`) et d'entités nommées (`focal_entity_max_entropy`).

---

## 3. Architecture Google ADK `topo_adk_uspace_guarded` (v4 Tool-Augmented)

```mermaid
flowchart LR
    P["User Prompt\n+ Adaptive Token Budget"] --> Pass1["Stage 1: Google ADK Agent\n(gemma3n:e4b, logprobs=True, top_logprobs=20)"]
    Pass1 --> GGUF["Stage 2: GGUF Unembedding Basis U (H x 4)\nLowdin Orthonormal 4-Simplex\n(ambiguity, incompleteness, conflicting_evidence, general_uncertainty)"]
    GGUF --> USpace["Stage 3: Single-Pass U-Space & U-Lens (<1 ms)\nA_cone, U-Lens = A_cone * PE, DeepConf, Focal Numeric & Entity H"]
    USpace --> Gate{"Stage 4: Anomaly & Tool Gate\n(recommended_action)"}
    Gate -- "accept (~83% items)\n0 extra LLM calls" --> Out["Stage 5: Final Grounded Response\n+ OTel U-Space Telemetry"]
    Gate -- "verify_numeric_claim\n(high_numeric_uncertainty)" --> Py["run_python_sandbox (53 ms)\nExact Unit/Math Verification\n+ ADK Numeric Verifier"] --> Out
    Gate -- "verify_entities_with_search\n(corrupted_script_span /\nhigh_entity_list_uncertainty)" --> Enc["search_encyclopedia (Wikipedia/DDG)\n+ ADK Grounded Entity Verifier\n+ Binomial Post-Filter"] --> Out
    Gate -- "resolve_contradiction\n(conflicting_evidence)" --> Cons["ADK Contradiction Resolver\n(1 call, T=0.0)"] --> Out
    Gate -- "qualify_incomplete_premise\n(incompleteness)" --> Inc["ADK Incompleteness Qualifier\n(1 call, T=0.0)"] --> Out
    Gate -- "complete_truncated_tail\n(finish_reason=length)" --> Tail["ADK Seamless Tail Completer\n(1 call, +260 tok)"] --> Out
    Gate -- "epistemic_grounding\n(false_refusal / high_ulens)" --> Epist["search_encyclopedia (Canonical Code)\n+ ADK Epistemic Recovery"] --> Out
```

![Diagramme technique Mermaid de l'architecture U-Space ADK](../output/2026-10-18_1812_uspace_ulens_integration_bilan_uspace_architecture_mermaid.png)

![Infographie exécutive de l'architecture U-Space & U-Lens dans Google ADK](../output/2026-10-18_1812_uspace_ulens_integration_bilan_uspace_architecture_infographic.jpg)

---

## 4. Analyse des Gains et Remédiations Ciblées sur `pdev42` (`v1 → v2 → v3 → v4`)

Sur les 42 items décontaminés de `pdev42`, l'ajout d'outils déterministes et d'ancrage externe (**`run_python_sandbox`** et **`search_encyclopedia`**) ciblés uniquement lorsque les signaux U-Space/U-Lens détectent une incertitude focale a permis de faire passer le gain global de **`+2.64 pts` (v2, LLM seul)** à **`+6.07 pts` (v4, Tool-Augmented, $p = 0.0140$, décision `ADOPT`)** :

| Item `pdev42` | Catégorie U-Space Dominante | Signal / Anomalie Détectée | Outil & Remédiation ADK Déclenchés (v4) | Base → v2 (LLM seul) → **v4 (Tools)** | Gain v4 vs Base |
|---|---|---|---|---|:---:|
| `palpaca:432` | `general_uncertainty` | `high_numeric_uncertainty` ($H_{\text{num}} = 1.75$ sur conversion années-lumière $\to$ parsecs) | **`run_python_sandbox` (`53 ms`, ratio exact `3.261563777`)** + `adk_uspace_numeric_verifier` | `45.0 → 45.0 →` **`95.0`** | **`+50.0`** |
| `palpaca:576` | `incompleteness` | `abrupt_truncation` (`finish_reason=length`) | `use_adaptive_budget: true` (`974 tok`) + `adk_uspace_tail_completer` | `45.0 → 75.0 →` **`95.0`** | **`+50.0`** |
| `palpaca:25` | `general_uncertainty` | `corrupted_script_span` + `high_entity_list_uncertainty` (taxons latins inventés) | `0-ms sanitizer` + **`search_encyclopedia` (Wikipedia API)** + `adk_uspace_entity_verifier` + filtre binomial | `42.0 → 25.0 →` **`90.0`** | **`+48.0`** (`+65.0` vs v2) |
| `palpaca:461` | `incompleteness` | `unanchored_premise_guess` ($H_{\text{num}} = 1.33$) | `adk_uspace_incompleteness_qualifier` | `45.0 → 85.0 →` **`80.0`** | **`+35.0`** |
| `palpaca:294` | `ambiguity` | `false_refusal` (langage ésotérique Malbolge) | **`search_encyclopedia` (`titles[0]` code canonique)** + `adk_uspace_epistemic_verifier` | `0.0 → 15.0 →` **`35.0`** | **`+35.0`** (`+20.0` vs v2) |
| `palpaca:617` | `conflicting_evidence` | `self_contradiction` (formule initiale contredite par la dérivation $7n - 3$) | `adk_uspace_contradiction_resolver` | `75.0 → 100.0 →` **`100.0`** | **`+25.0`** |
| `palpaca:283` | `incompleteness` | `abrupt_truncation` (`finish_reason=length`, 780 tok) | `adk_uspace_tail_completer` | `30.0 → 58.0 →` **`52.0`** | **`+22.0`** |

### Pourquoi les outils externes surpassent les passes multi-LLM sur les hallucinations factuelles et numériques
1. **Impossibilité de l'auto-vérification arithmétique par un SLM (`palpaca:432`, `45 → 95`, `+50 pts`)** :
   - Sans outil (v2), `gemma3n:e4b` devinait `55.7 million light-years = 170 parsecs` (erreur d'un facteur $10^5$) et ne parvenait pas à se corriger en auto-réflexion. Avec un second modèle `qwen2.5:7b` (v1), le modèle réécrivait la phrase en inventant `537 trillion light-years` (`45 → 25`) tout en ajoutant `25.0 s` de latence (dus au cold-start initial de `5.4 s` + 3 appels LLM séquentiels à `48.6–49.1 t/s` ; à noter que le maintien des deux modèles en RAM sur M4 Pro `48 Go` n'a aucun impact sur le débit `t/s` comme démontré par notre test A/B à `48.30 t/s` vs `47.75 t/s`, le palier ponctuel à `21.7 t/s` observé en fin de run `v1` et en début de `v3`/`v4` provenant de la mise en veille de l'écran macOS `[System: PrevIdle]` et de la contention P-cores `--threads 10` avec des processus parallèles).
   - En v4, lorsque U-Space détecte `high_numeric_uncertainty` sur la conversion d'unités, **`run_python_sandbox`** exécute en **`53 ms` (`0` appel LLM)** le calcul exact : `55,700,000 ly / 3.261563777 = 17,077,717 parsecs (17.08 Mpc)` et `2,537,000 ly = 777,849 parsecs (777.8 kpc)` (ratio `22.0x`), puis injecte cette table vérifiée au `adk_uspace_numeric_verifier`. Le score passe de **`45` à `95` (`+50 pts`)** en `6.7 s`.
2. **Élimination des taxons et entités hallucinés par recherche encyclopédique (`palpaca:25`, `42 → 25 → 90`, `+65 pts` vs v2)** :
   - Sur `palpaca:25`, le nettoyage regex (v2) supprimait le caractère cyrillique corrompu (`п`) mais laissait des espèces totalement fictives (*Erasinotherium*, *Puma condor*), faisant chuter le score à `25`.
   - En v4, l'anomalie déclenche `adk_research_query_planner` + **`search_encyclopedia`** (MediaWiki API + DuckDuckGo) suivis d'un post-filtre déterministe qui écarte toute phrase contenant un binôme latin non présent dans les extraits encyclopédiques récupérés. La réponse finale cite exclusivement des félins éteints vérifiés (*Panthera tigris virgata*, *Panthera leo europaea*, *Panthera spelaea*), faisant bondir le score à **`90/100` (`+48 pts` vs baseline, `+65 pts` vs v2)**.
3. **Victoire sur 100 % des catégories de tâches (`4/4`)** :
   - En comparaison directe (`compare_runs.py --baseline f1_adk_gemma3n_e2_pdev42 --candidate uspace_guarded_v4_pdev42`), `uspace_guarded_v4_pdev42` remporte **les 4 catégories** :
     - **`FAST_GENERAL` ($n=23$)** : Objectif **`83.69`** vs `81.65` (`+2.04`), Qualité **`92.39`** vs `90.22`, co-défaillance $\beta(70)$ divisée par 2 (`4.35 %`).
     - **`CODE` ($n=6$)** : Objectif **`77.96`** vs `77.29` (`+0.67`), Qualité **`80.50`** vs `79.67`.
     - **`RESEARCH` ($n=12$)** : Objectif **`86.71`** vs `74.92` (**`+11.79 pts`**), Qualité **`89.67`** vs `77.33` (**`+12.34 pts`**).
     - **`LONG_DOC` ($n=1$)** : Objectif **`94.20`** vs `91.66` (`+2.54`), Qualité **`95.00`** vs `92.00`.

---

## 5. Liens et Fichiers Livrés

- Module U-Space & U-Lens : [`local_llm_adk/inference/uspace_signals.py`](../local_llm_adk/inference/uspace_signals.py)
- Intégration `llama-server` : [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py)
- Adaptateur Google ADK `LlamaServerLlm` : [`local_llm_adk/models/llama_server.py`](../local_llm_adk/models/llama_server.py)
- Architecture ADK & Remédiation U-Space + Tools (`run_python_sandbox`, `search_encyclopedia`) : [`local_llm_adk/architectures/adk_reference_moa.py`](../local_llm_adk/architectures/adk_reference_moa.py)
- Configuration enregistrée : [`local_llm_adk/architectures/configs/topo_adk_uspace_guarded.json`](../local_llm_adk/architectures/configs/topo_adk_uspace_guarded.json)
- Tests unitaires (7/7 PASS en `0.092 s`) : [`tests/test_uspace_signals.py`](../tests/test_uspace_signals.py)
- Rapport de comparaison statistique `compare_runs.py` (v1, v2, v3, v4 vs baseline) : [`output/2026-10-18_1949_uspace_guarded_v4_pdev42_comparison.md`](../output/2026-10-18_1949_uspace_guarded_v4_pdev42_comparison.md)
- Rapport de comparaison initial (v1, v2 vs baseline) : [`output/2026-10-18_1810_uspace_guarded_pdev42_comparison.md`](../output/2026-10-18_1810_uspace_guarded_pdev42_comparison.md)
- Sonde contrefactuelle G4 v4 (`CLEAN, ECHO 0/12, PASS 58 %`) : [`output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json)

