# Porte U-Space v2 — U-Space sur chaque appel LLM + arrêt anticipé : corrections et réévaluation (dev42 + dev92)

**Date**: 2026-10-24 13:50

- **Hypothèse pré-enregistrée** : `H-20261024-01` ([journal](../output/research/journal.jsonl)) — critère, suites et seuils figés avant toute mesure.
- **Architecture évaluée** : `topo_adk_uspace_toolforge_hybrid_v2` — **ADK ✅** (`LlmAgent` + `Runner` + `InMemorySessionService` + `LlamaServerLlm`) — config [topo_adk_uspace_toolforge_hybrid_v2.json](../local_llm_adk/architectures/configs/topo_adk_uspace_toolforge_hybrid_v2.json).
- **Baseline** : `topo_adk_uspace_toolforge_hybrid` **en mode live** (`disable_spools: true`, avec les 3 corrections) — **ADK ✅**.
- **Ablation** : v2 porte coupée (`uspace_gate.enabled = false`, mêmes membres `gemma4:26b-a4b`, `gemma3n:e4b`, `qwen2.5:7b`).
- **Moteur** : `llama-server` C++ (`LLAMA_SERVER_ENGINE=cpp`), `LLAMA_MODELS_MAX=3`, `--workers 1`, runs strictement séquentiels (aucune contention).
- **Juge** : `gemini__gemini-3.8-flash__t0__ref2`, intention de traiter (ITT).
- **Rapports `compare_runs`** : [dev42](../output/2026-10-24_1251_uspace_gate_v2_dev42.md) · [dev92](../output/2026-10-24_1348_uspace_gate_v2_dev92.md) — **données consolidées** : [2026-10-24_1350_uspace_gate_v2_evaluation.json](../output/2026-10-24_1350_uspace_gate_v2_evaluation.json).

---

## 1. Verdict : **REJECT** (prédiction pré-enregistrée confirmée)

| Comparaison | Suite | n | ΔQ [IC95] | ΔLatence | ΔTokens | Décision |
|---|---|:---:|:---:|:---:|:---:|---|
| v2 vs baseline live | dev42 | 42 | +0,88 [−0,17 ; +2,24] | +0,44 s | +21 | INCONCLUSIVE |
| v2 vs baseline live | dev92 | 92 | **−0,87 [−2,96 ; +0,98]** | **+1,54 s** | +42 | **REJECT** (ΔObjectif −1,74) |
| v2 vs baseline live (poolé) | dev42 ∪ dev92 | 120 | −0,48 [−2,14 ; +0,97] | +1,24 s | +37 | — |
| v2 vs v2 porte coupée (**effet pur de la porte**) | dev42 ∪ dev92 | 120 | −1,55 [−3,67 ; +0,03] | +0,81 s | +22 | — |

- **La porte fonctionne comme spécifié** :
  - **100 % des appels LLM** du flux sont évalués par le U-Space (59/59 sur dev42, 123/123 sur dev92) ;
  - le décodage est **interrompu** dès qu'une incertitude ou un besoin d'information extérieure est détecté (ancre : 16 arrêts « incertitude », 1 arrêt « besoin externe » ; pairs : 27 arrêts « incertitude ») ;
  - taux d'arrêt observé 11,9 % (calibration : 11 %).
- **Elle n'améliore pas la qualité et coûte de la latence** :
  - le signal d'incertitude par entropie de tokens détecte surtout les **tâches de génération ouverte** (13 arrêts sur 16 : poèmes, récits, monologues, jeux de rôle, listes), où plusieurs suites sont légitimes. Il ne détecte pas le fait que le modèle ne sait pas (§7.1) ;
  - les pairs ne sont presque jamais acceptés (2/16 escalades) ;
  - la politique choisie (pairs, sinon **reprise** de la réponse coupée) régénère donc presque toujours la même réponse, avec en plus deux appels de pairs et un pré-remplissage.
- **Intégrité** :
  - G1 `leak_scan` : 0 CRITICAL, 0 HIGH ;
  - G4 sonde contrefactuelle : **CLEAN** (jumeaux PASS 100 %, ECHO 0/12, [JSON](../output/leak_probe/2026-10-24_1348_topo_adk_uspace_toolforge_hybrid_v2.json)) ;
  - holdout **non consommé** : il n'est ouvert qu'après un ADOPT provisoire.

## 2. Les 3 corrections demandées (« corrige »)

| # | Défaut constaté | Correction | Preuve dans les runs |
|---|---|---|---|
| 1 | Les `uspace_scores` exportés étaient pré-calculés sur les textes spoolés : ils ne correspondaient pas à la décision réellement prise | Suppression. Export de l'appel de décision réel dans `consensus_decisions` (candidats, exclusions, scores, gagnant) + `consensus_arbiter_ms` / `consensus_alpha` | `uspg_v2_gateoff_dev92`, `alpaca:516` : `C1_defect_swap`, gemma3n gagnant, qwen exclu (`own_defect_or_gap`), pas de `uspace_scores` |
| 2 | Un pair absent des spools était ignoré en silence | Interrogation **en direct** si le modèle est installé (budget 2 pairs en C1, 1 en C2). Sinon, trace explicite `peer_unavailable` (exaone, granite, mistral-nemo, aya : non installés) | Même item : `C1_DEFECT_SWAP:duplicate_urls->gemma3n:e4b`, 2 pairs interrogés en live (3 appels, 1 223 tokens) |
| 3 | Mapping aya erroné dans les deux configs | `aya-expanse:8b` → `n7_monoaya8b_e2_devall` uniquement | diff des configs |
| + | `_resolve_gguf_path` projetait les token-ids de **tout** modèle sur le vocabulaire gemma3n | Repli gemma3n réservé à la famille Gemma ; `qwen2.5:7b` → son propre GGUF ; modèle absent → repli lexical | ids gemma4 ↔ gemma3n identiques (200/200 testés) |

> [!NOTE]
> En mode live, l'ancre dispose de 1 600 tokens. Le flux historique ne déclenche alors presque jamais C1/C2 : 0 fois sur 176 items-runs de baseline, 1 fois sur 134 en porte coupée.
> Il se réduit à « gemma4 seul + ToolForge sur refus ».
> Les 18,5 % de C2 mesurés autrefois venaient du plafond de 780 tokens des réponses spoolées : 4,8 à 19,6 % des réponses live de gemma4 dépassent le seuil C2 de 770 tokens (contre 1 585 en live).

## 3. Où et comment le U-Space évalue chaque appel

1. [llama_server_manager.py](../local_llm_adk/inference/llama_server_manager.py), `query_llama_server(..., stop_check=…)` (à partir de la l. 582) :
   - requête streamée avec `logprobs` et `top_logprobs=20` ;
   - à chaque fragment SSE, les entrées de logprobs sont accumulées, puis `stop_check(texte, entrées)` est appelé ;
   - si une raison est renvoyée : `finish_reason="uspace_early_stop"` et sortie de boucle. La connexion HTTP se ferme et le serveur C++ **annule le décodage** (requête suivante servie en 0,25 s) ;
   - `eval_count` = tokens réellement générés, ce qui donne un compte de tokens exact pour le harnais.
2. [llama_server.py](../local_llm_adk/models/llama_server.py), champs `uspace_stream_guard` et `last_early_stop` (l. 329-332) :
   - quand une garde est posée, `generate_content_async` bascule en stream + logprobs (l. 574-593) ;
   - le résultat U-Space et la raison d'arrêt remontent dans `custom_metadata`.
3. [uspace_gate.py](../local_llm_adk/architectures/uspace_gate.py), `USpaceGate.make_guard` (l. 179). Aux points de contrôle 32/64/128/256 tokens, la garde calcule `compute_uspace_signals` sur le préfixe et l'entropie moyenne de la fenêtre des 32 derniers tokens. Puis `classify` (l. 148) décide :
   - **besoin d'information extérieure** : négation d'accès à la 1re personne (`MISSING_INFO_CUES`, l. 42) dans les 128 premiers tokens ;
   - **incertitude** : à partir de 64 tokens, U-Lens débiaisé ≥ 0,22 **et** entropie de fenêtre ≥ 0,40.
4. [uspace_toolforge_hybrid_moa.py](../local_llm_adk/architectures/uspace_toolforge_hybrid_moa.py), `_call_llm` (l. 522) :
   - **tout** appel du flux passe par `LlmAgent` ADK avec évaluation U-Space : ancre, pairs, reprise, synthèse ToolForge, planificateur Wikipedia, régénération ancrée, guérisseur AST ;
   - routage dans `_execute_uspace_gated` (l. 1081) :
     - **G0** : ancre acceptée, puis inspecteurs C1/C2/C3 et étape AST polyglotte ;
     - **G1** (besoin externe) : ToolForge, puis Wikipedia + régénération ancrée, sinon reprise ;
     - **G2** (incertitude) : pairs eux-mêmes évalués et arrêtables. Un pair est retenu s'il n'est pas arrêté, s'il est sans défaut et si sa similarité de consensus est ≥ 0,30 ; sinon, reprise de la réponse coupée.
   - Trace complète par appel : [uspace_gate_calls.jsonl](../output/traces/uspace_gate/uspace_gate_calls.jsonl) (clé `trace_tag` = run-id).

## 4. Calibration figée avant mesure

- **Jeu de calibration** : `dev_all` moins (`dev42` ∪ `dev92`), N = 100, seed 20261024 ([données](../output/traces/uspace_gate/calibration_dev_disjoint_n100.jsonl), [script](../work/calibrate_uspace_gate.py)).
- **Constat** : les signaux U-Space du préfixe de gemma4 ne prédisent pas la qualité jugée :
  - |ρ de Spearman| ≤ 0,10 à 64, 128 et 256 tokens ;
  - AUC(Q < 90) entre 0,25 et 0,53 ;
  - les préfixes « incertains » ont une Q historique **plus haute** (≈ 97) que les autres (95,2).
- **Seuils retenus** : 11 arrêts sur 100 (poèmes, récits, essais ouverts).
- **Règle « besoin externe »** :
  - 5/5 vrais positifs et 3/3 vrais négatifs sur des sondes synthétiques ([script](../work/probe_uspace_external_need.py)) ;
  - le cône géométrique `incompleteness` restait à 0,000 sur les vraies abstentions : il est journalisé, pas exigé.
- **Prédiction pré-enregistrée** : qualité neutre à négative, surcoût sur environ 11 % des items. **Confirmée.**

## 5. Résultats

### 5.1 Runs (classement `compare_runs`)

| Run | Rôle | ADK | Q ITT | Objectif cat. | Composite unif. | Lat. moy. (s) | p90 (s) | Tokens | Appels |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `uspg_legacy_live_dev42` | baseline | ✅ | 93,81 | 84,62 | 80,09 | 9,96 | 15,67 | 437 | 1,0 |
| `uspg_legacy_live_dev42_bis` | A/A (bruit) | ✅ | 94,10 | — | — | 9,25 | — | 435 | 1,0 |
| `uspg_v2_dev42` | candidat | ✅ | 94,69 | 85,69 | 80,75 | 10,40 | 18,07 | 458 | 1,4 |
| `uspg_v2_gateoff_dev42` | ablation | ✅ | 95,79 | 86,74 | 82,07 | 9,73 | 15,45 | 454 | 1,0 |
| `uspg_legacy_live_dev92` | baseline | ✅ | 94,55 | 82,67 | 78,21 | 11,66 | 18,64 | 550 | 1,0 |
| `uspg_v2_dev92` | candidat | ✅ | 93,69 | 80,93 | 76,13 | 13,21 | 19,18 | 592 | 1,3 |
| `uspg_v2_gateoff_dev92` | ablation | ✅ | 95,05 | 82,64 | 78,13 | 12,33 | 19,02 | 564 | 1,0 |

### 5.2 Décisions appariées (`compare_runs`, ITT, Holm sur 2 candidats, σ_noise = 1,00)

| Suite | Candidat | ΔQ [IC95] | ΔObjectif [IC95] | p (Δ ≤ 0) | ΔLat. | V/N/D | Décision |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| dev42 | v2 | +0,88 [−0,17 ; +2,24] | +1,07 [−0,00 ; +2,36] | 0,022 | +0,44 s | 10/29/3 | INCONCLUSIVE |
| dev42 | porte coupée | +1,98 [−0,36 ; +6,09] | +2,12 [−0,36 ; +6,33] | 0,096 | −0,23 s | 8/30/4 | INCONCLUSIVE |
| dev92 | v2 | −0,87 [−2,96 ; +0,98] | −1,74 [−3,94 ; +0,17] | 0,96 | +1,54 s | 14/57/21 | **REJECT** |
| dev92 | porte coupée | +0,50 [−1,13 ; +2,62] | −0,03 [−1,52 ; +1,80] | 0,54 | +0,66 s | 10/70/12 | REJECT |

- σ_noise mesuré A/A :
  - écart-type item de la qualité entre 2,0 et 3,1 ;
  - σ(n = 92) = max(1 ; 2,7·√(2/π)/√92 + biais 0,61) = 1,00.

### 5.3 Analyses complémentaires (bootstrap apparié 10 000 tirages, items en double moyennés)

| Comparaison | n | ΔQ [IC95] | Sans `alpaca:294` (Malbolge) |
|---|:---:|:---:|:---:|
| A/A baseline bis vs baseline (dev42) | 42 | +0,29 [−0,33 ; +0,91] | +0,29 |
| porte coupée vs baseline (poolé) | 120 | +1,07 [−0,63 ; +3,25] | **+0,40** [−0,90 ; +2,01] |
| v2 vs baseline (poolé) | 120 | −0,48 [−2,14 ; +0,97] | −0,49 [−2,13 ; +0,97] |
| v2 vs porte coupée (poolé) | 120 | −1,55 [−3,67 ; +0,03] | −0,89 [−2,37 ; +0,21] |
| v2 vs porte coupée (dev92) | 92 | −1,37 [−3,26 ; −0,01] | — |

- L'exclusion de `alpaca:294` est une **analyse de sensibilité**, pas le critère : l'utilisateur avait déclaré cet item non représentatif **avant** la mesure.
- La porte coupée exécute le même chemin que la baseline (C0 sur 41/42 et 91/92 items). Son « gain » apparent sur dev42 (+1,98) vient **entièrement** d'un revirement du juge sur ce seul item (§7.4).

### 5.4 Coût : où partent la latence et les tokens

- **Streaming + top-20 logprobs** : surcoût de 0 à 4 % par token.
  - dev42 : items G0 à un seul appel, 45,3 tok/s (v2) contre 44,2 tok/s (baseline), n = 35 ;
  - dev92 : 45,3 contre 47,2 tok/s, n = 80.
- **Escalades** : elles portent l'essentiel du surcoût.
  - dev92 : +7,85 s et +285 tokens par item escaladé ou multi-appels (n = 12), soit 1,02 s des +1,54 s par item ;
  - dev42 : +2,89 s et +84 tokens (n = 7).
- **L'arrêt anticipé n'économise réellement que sur G1** : `alpaca:461`, 32 tokens au lieu de 57. Sur G2, l'ancre s'arrête à 64 ou 128 tokens, mais la reprise et les pairs régénèrent davantage que ce qui a été évité.

## 6. Comportement de la porte (v2)

| Indicateur | dev42 | dev92 |
|---|:---:|:---:|
| Routes | G0 35 · G2 6 (5 reprises, 1 pair) · G1 1 (ToolForge temporel) | G0 81 · G2 10 (9 reprises, 1 pair) · C3 1 (solveur de grille) |
| Arrêts de l'ancre | 6 incertitude · 1 besoin externe | 10 incertitude |
| Arrêts des pairs | 9 | 18 |
| Appels évalués par le U-Space | **59/59** | **123/123** |
| Tokens moyens par rôle | ancre 399 · pair 98 · reprise 266 | ancre 496 · pair 162 · reprise 583 |

Issue des 17 décisions de pairs :

| Pair | Arrêté par le U-Space | Coupé | Consensus < 0,30 | Gagnant |
|---|:---:|:---:|:---:|:---:|
| `qwen2.5:7b` | **17/17** (U-Lens 0,39-0,78 sur sa propre base) | 0 | 0 | 0 |
| `gemma3n:e4b` | 10/17 | 1 | 4 (dont 1 en C1 à similarité 0,0) | 2 |

## 7. Motifs analysés

1. **Incertitude aléatoire et non épistémique** (13 arrêts sur 16) :
   - **Cas** : `alpaca:250` (poème), `134` (récit façon Dr Seuss), `291` (top 10 humoristique), `752` (Everest), `342` (monologue Elder Scrolls), `414` (intrigue de roman graphique), `535` (légende Instagram), `753` (colon sur Mars)…
   - **Dominantes** : `general_uncertainty` 9 fois, `conflicting_evidence` 5.
   - **Qualité après reprise** : 95 à 98 dans la plupart des cas. L'entropie était élevée parce que la tâche admet beaucoup de suites, pas parce que la réponse était fausse.
   - **Calibration** : même profil (poèmes Frost et Neruda, « 50 histoires », essais ouverts).
2. **`alpaca:25`** (espèces d'ours éteintes, factuel) :
   - **Signal** : seul arrêt à dominante `incompleteness`, à 128 tokens, sur la section où la baseline commettait ses erreurs (panda géant, *Melanosuchus*, un caïman).
   - **Résultat** : reprise → Q 78 contre 55.
   - **Réserve** : un seul item, à T = 0,2 ; le bruit d'échantillonnage suffit à l'expliquer.
3. **`alpaca:516`** (liens de playlists Spotify) :
   - **Nature du besoin** : il fallait de vraies URL, un besoin d'information externe **non exprimé** par une négation d'accès. Il a été classé G2, pas G1.
   - **Reprise** : elle a gardé des URL dupliquées (Q 70). La reprise G2 **ne repasse pas par les inspecteurs C1**.
   - **Comparaison** : la porte coupée a détecté `duplicate_urls` et basculé sur gemma3n (Q 100). La baseline (Q 30) avait produit des liens fictifs.
4. **`alpaca:294`** (Malbolge, aucun traitement spécifique) :
   - **Comportement** : la porte a bien signalé une incertitude (`ambiguity`, U-Lens 0,34) ; pairs incertains ; reprise.
   - **Juge** : le même refus argumenté, à quelques mots près, reçoit **10** (baseline, bis, v2) ou **90** (porte coupée). C'est une instabilité du juge sur cet item, pas un effet du système.
5. **`alpaca:461`** (« How many days is it until Christmas? ») :
   - **Arrêt** : à 32 tokens, sur « i do not have access ».
   - **Résolution** : outil ToolForge `temporal_math_env_001`, Q 100, 32 tokens au lieu de 57.
   - **Portée** : seul arrêt « besoin externe » sur 134 items.
6. **Sonde synthétique hors benchmark** (« How many days are left until next Halloween? ») :
   - gemma4 hallucine « As of today, May 22, 2024 » avec une entropie basse (U-Lens 0,10-0,14) ;
   - **une hallucination confiante est invisible pour un signal d'incertitude par tokens**.

## 8. Défauts trouvés et pistes (nouvelles hypothèses, à calibrer hors dev42/dev92)

1. **Ré-inspecter après G2** : passer la sortie reprise ou choisie par C1/C2/C3 (cas `alpaca:516`).
2. **C1 à candidat unique** : sans préfixe d'ancre votant, la similarité vaut 0,0 et le swap est impossible ; revenir au comportement historique (meilleur pair valide).
3. **Échelle U-Lens par modèle** : normaliser (z-score par base GGUF) ou calibrer un seuil par pair. Avec un seuil commun, `qwen2.5:7b` est rejeté à 100 %.
4. **Séparer l'aléatoire de l'épistémique** : trois pistes, à tester une variable à la fois.
   - n'agir que sur les cônes `incompleteness` / `conflicting_evidence` ;
   - ou mode **« observation seule »** sur l'ancre (U-Space journalisé sans arrêt, coût nul) ;
   - ou entropie sémantique sur k échantillons, réservée aux items factuels.
5. **Ancrage temporel et vérification d'URL** : outils génériques (date courante, lien qui répond) contre les hallucinations confiantes (Halloween, liens Spotify), sans règle calée sur un item.
6. **Moteur Rust** :
   - les fragments SSE ne portent pas de logprobs ([main.rs](../rust_llama_server/src/main.rs), ~l. 2558-2569), donc la porte est **inactive sur Rust** ;
   - à ajouter avant de comparer les moteurs avec la porte active. Le seul gain Rust mesuré en direct des deux côtés porte sur 5 items (sonde `dev42[:5]`, gemma4 sans décodage spéculatif : −12,9 %, [rapport 9 cibles](../output/2026-10-23_1744_benchmark_9cibles_cpp_vs_rust_ressources.md)). Le « −10,6 % » sur dev42 de ce rapport compare une latence C++ **rejouée** depuis des réponses spoolées (`measured_sequential_latency_s`) à une latence Rust live : il n'est pas comparable.
7. **Robustesse du juge** : double jugement des items de type refus (écart 10 ↔ 90 sur un texte quasi identique).

## 9. Conditions et intégrité

- **G1** : `leak_scan --arch topo_adk_uspace_toolforge_hybrid_v2`, CRITICAL = 0, HIGH = 0 (aussi dans la section Intégrité des deux rapports `compare_runs`).
- **G3** : itérations sur dev uniquement, holdout non consommé.
- **G4** : sonde CLEAN.
- **Disque** : 17,7 à 20 Go libres pendant les runs, sous les 30-50 Go recommandés.
  - Mitigation : `LLAMA_MODELS_MAX=3` explicite (tracé dans `meta.json`) et chien de garde qui arrête le run sous 13 Go ([file](../work/uspace_gate_v2_queue.py)) ; jamais déclenché.
- **Version du code** : git `3c5c6cd` + modifications non commitées.
  - Entre `uspg_v2_smoke5` et les runs dev42, seule la forme des métadonnées v2 a changé : compactage sous la limite de 400 caractères du harnais, trace complète déportée. Aucune logique de décision n'a été modifiée.

## 10. Reproduction

```bash
H=.agents/skills/moa-bench-harness/scripts
export LLAMA_SERVER_ENGINE=cpp LLAMA_MODELS_MAX=3
.venv/bin/python $H/preflight.py --arch topo_adk_uspace_toolforge_hybrid_v2
.venv/bin/python work/uspace_gate_v2_queue.py dev42 && .venv/bin/python work/uspace_gate_v2_queue.py dev92
.venv/bin/python $H/compare_runs.py --baseline uspg_legacy_live_dev92 --noise uspg_legacy_live_dev42 \
    --noise uspg_legacy_live_dev42_bis --candidate uspg_v2_dev92 --candidate uspg_v2_gateoff_dev92
.venv/bin/python work/analyze_uspace_gate_runs.py --runs base=uspg_legacy_live_dev92 cand=uspg_v2_dev92 off=uspg_v2_gateoff_dev92
.venv/bin/python work/uspace_gate_pooled_bootstrap.py --pairs uspg_v2_gateoff_dev42=uspg_v2_dev42 \
    uspg_v2_gateoff_dev92=uspg_v2_dev92 --exclude alpaca:294
.venv/bin/python .agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py --arch topo_adk_uspace_toolforge_hybrid_v2 --with-originals
```
