# 📋 Feuille de Route & Tâches (TODO) : Qwen 3.8 27B & Architectures MoA Locales

Ce document répertorie les tâches, jalons et étapes pour l'évaluation, l'optimisation et l'intégration du modèle souverain **Qwen 3.8 (27B Q4_K_M)** d'Alibaba sur Apple Silicon M4 Pro, ainsi que les benchmarks comparatifs et l'accélération par *Speculative Decoding*.

---

## 📌 Statut Général du Projet

| Étape | Statut | Cible | Volume / Portée | Livrable Majeur |
| :--- | :---: | :---: | :---: | :--- |
| **Phase 1 : Outillage & Scripts** | ✅ **Terminé** | Codebase local & harnais | Outillage unifié | Scripts `download_qwen3_8.py`, `moa_bench.py`, `preflight.py` |
| **Phase 2 : Téléchargement & Ingestion** | ✅ **Terminé** | `qwen3.8:27b-q4_K_M` | 17.7 Go GGUF | Modèle Metal MPS natif via `llama-server` (12-13 tok/s) |
| **Phase 3 : Évaluation Intermédiaire (66p)** | ✅ **Terminé** | AlpacaEval (66 prompts) | 66 items | `output/rapport_benchmark_qwen38_aggregator_66prompts.md` (94.53/100) |
| **Phase 4 : Marathon des 6 Références (808p)** | ✅ **Terminé** | AlpacaEval (`s808`) | **4 848 évaluations réelles** | [`output/2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md) |
| **Phase 5 : Banc Speculative Decoding Natif** | ✅ **Terminé (100%)** | Qwen 3.8 + `ngram-mod` | 50/50 prompts (`strat50`) | [`output/2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md) |
| **Phase 6 : Campagne Hypothèses & Champions Rapides** | ✅ **Terminé (6/6)** | `dev42` / `dev92` / `holdout60` / `s808` | 6 hypothèses tranchées (4 ADOPT, 2 REJECT) | [`output/2026-09-29_rapport_complet_campagne_nocturne_files_attente_moa.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-29_rapport_complet_campagne_nocturne_files_attente_moa.md) |
| **Phase 7 : Serving (llama-server seul, bruit A/A)** | ✅ **Calibré (`llama-server`)** | `llama-server` (`:8088`) | `dev92` × 3 + `holdout60` × 2 | [`output/2026-09-28_sigma_noise_mono3b_dev92.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_sigma_noise_mono3b_dev92.md) |
| **Phase 8 : Campagne MoA v2, 7B-E2, Inter-Familles & Marathons `s808` (`ref8`–`ref12`)** | ✅ **Terminé (8/8 hypothèses tranchées)** | Champion `topo_unified_7b_gemma3n_e2_router` (`ref12`) | `dev42` + `dev92` + `holdout60` + `s808` (12 × 808p = **9 696 évaluations**) | [`output/2026-10-02_rapport_nuit_campagne_moa_v2_codefix_7b_e2_et_marathons_s808.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_rapport_nuit_campagne_moa_v2_codefix_7b_e2_et_marathons_s808.md) |
| **Phase 9 : Holdout Vierge (`holdout_fresh` 179p), Routeur Souverain Tri-Modèle (`ref13` 808p), Second Juge (`gemini-2.5-pro`), `deepswe16` & Taxonomie** | ✅ **Terminé (5/5 chantiers, 19/19 hypothèses tranchées)** | Champion Souverain `topo_unified_7b_gemma3n_27b_router` (`ref13`) | `s808` (`ref13`, **10 504 évaluations**) + `holdout_fresh` ($9 \times 179 = 1\,611$) + `gemini-2.5-pro` ($7 \times 60$) + `deepswe16` ($3 \times 16$) | [`output/2026-10-02_confirmation_holdout_fresh_179_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_confirmation_holdout_fresh_179_champions.md), [`output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md) |
| **Phase 10 : Nuits 1, 2, 6, 7 (Décontamination) & Porte `F0` (`pholdout_fresh` 179p)** | ✅ **Terminé (`ADOPT`)** | Champion Mono-SLM `mono_gemma3n_e2` (`H-20261004-02`) | `pdev_all` ($n=565$) + `pholdout_fresh` ($n=179$, **`Q=83.31, ObjCat=78.85`**, $\Delta Q = +2.88$, $p=0.0217$) | [`output/2026-10-04_1654_nuit7_decontamination_bilan.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1654_nuit7_decontamination_bilan.md), [`output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md) |
| **Phase 11 : Assistant Familial Local Outillé Google ADK + MCP (`F0`–`F4`, `F6`, `F8`)** | ✅ **Validé sur Holdout (`100 %`)** | `topo_adk_family_agent` (`H-20261005-01`) + 7 serveurs MCP + Optimiseur `T8` | `FamilyBench-FR` (`160` tâches : `96` `family_dev` **`100%`** + `64` `family_holdout` **`100%`**, $\Delta Q = +76.78$, $p=0.0002$) | [`output/2026-10-05_2310_f8_confirmation_family_holdout64_adk_family_agent_vs_gemma3n_e2.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2310_f8_confirmation_family_holdout64_adk_family_agent_vs_gemma3n_e2.md), [`output/2026-10-05_2312_f0_f2b_f3_f4_f6_f8_bilan_suite_tests.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2312_f0_f2b_f3_f4_f6_f8_bilan_suite_tests.md) |

---

## 🛠️ Détail des Phases & Tâches

### ✅ Phase 1 : Outillage et Scripts de Préparation
- [x] Créer le script de téléchargement et de validation : [`download_qwen3_8.py`](file:///Users/julienmiquel/PRIVATE/local-llm/download_qwen3_8.py).
- [x] Enregistrement dans [`local_llm_adk/configs/ollama_models_registry.json`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/ollama_models_registry.json).
- [x] Test de fumée (Smoke Test) Metal GPU avec mesure de débit et latence.
- [x] Intégrer le modèle au gestionnaire natif C++ [`local_llm_adk/inference/llama_server_manager.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) (ports 8088 / 8089).
- [x] Harnais unifié de mesure reproductible : [`.agents/skills/moa-bench-harness/scripts/moa_bench.py`](file:///Users/julienmiquel/PRIVATE/local-llm/.agents/skills/moa-bench-harness/scripts/moa_bench.py).
- [x] Scanner anti-fuites et preflight rigoureux : `preflight.py` et `leak_scan.py` (anti-fuite strict G1/G3/G4).

---

### ✅ Phase 2 : Téléchargement & Validation Modèle
- [x] Libérer l'espace disque en supprimant l'ancien `qwen3.6:35b` (23 Go libérés).
- [x] Télécharger `qwen3.8:27b-q4_K_M` via Ollama / GGUF (17.7 Go).
- [x] Exécuter le smoke test Metal GPU sur puce Apple M4 Pro (validé à 12.0 - 13.4 tok/s).
- [x] Vérifier la bonne inscription dans la table de routage (`MODEL_ID_MAP`).

---

### ✅ Phase 3 : Benchmark Intermédiaire (66 Prompts)
- [x] Lancer l'évaluation sur l'échantillon étendu de 66 prompts AlpacaEval.
- [x] Validation du flux de raisonnement (`thinking`) et séparation de réponse (`content`).
- [x] Arbitrage par `gemini-3.6-flash` sur Vertex AI Global.
- [x] Produire `output/rapport_benchmark_qwen38_aggregator_66prompts.md` (Score: 94.53/100).
- [x] Comparer le score et le débit face aux baselines historiques (+25.9 pts vs `qwen3.6:35b`).

---

### ✅ Phase 4 : Marathon des 6 Références Stables sur AlpacaEval 808 (Terminé)
- [x] **Réf #5 : Micro-Cascade 3B/7B + Sonde AST (`H-20260928-04`, Champion Composite)** (`ref5_topo_fast_3b_cascade_808`) :
  - 808/808 prompts validés (100 %).
  - Qualité ITT : **70.16 / 100** ($\Delta Q = +4.86$ `[+3.42, +6.37]`, $p=0.0002$) | Composite : **65.15** ($\Delta C = +11.11$, **#1 absolu**).
  - Sous-ensemble `holdout_all` scellé ($n=236$) : Qualité **71.81 / 100** ($\Delta Q = +4.86$ `[+1.79, +7.90]`) | Composite **67.05** ($\Delta C = +10.98$).
  - Latence moyenne : **3.12 s** ($\div 2.2$ vs `ref2`, $\div 12.6$ vs `ref3`) | 126 mots | 0 erreur / 0 repli.
- [x] **Réf #6 : 3B Concis Anti-Dérive E2 (`H-20260928-03`, Champion Vitesse)** (`ref6_mono_3b_concise_e2_808`) :
  - 807/808 prompts validés.
  - Qualité ITT : **68.12 / 100** ($\Delta Q = +2.75$ `[+1.29, +4.14]`, $p=0.0002$) | Composite : **64.73** ($\Delta C = +10.61$).
  - Sous-ensemble `holdout_all` scellé ($n=236$) : Qualité **71.40 / 100** ($\Delta Q = +4.43$ `[+1.60, +7.15]`) | Composite **68.25** ($\Delta C = +12.16$).
  - Latence moyenne : **1.64 s** ($\div 4.2$ vs `ref2`, médiane **1.19 s**) | 104 mots | 1 repli juge / 0 erreur.
- [x] **Réf #3 : MoA ADK Hybride** (`topo_google_adk_supreme_qwen38_moa`) :
  - 808/808 prompts validés (100 %).
  - Qualité ITT : **73.05 / 100** | Médiane : **88.0** | Composite : **35.64**.
  - Latence moyenne : **39.38 s** (-39% vs 27B dense) | 296 mots | 0 erreur / 0 repli.
- [x] **Réf #4 : RSI System-3 Cold Start** (`topo_supreme_omega_m100_system3_v5`) :
  - 808/808 prompts validés (100 %).
  - Qualité ITT : **55.27 / 100** | Médiane : **46.5** | Composite : **33.99**.
  - Latence moyenne : **22.47 s** | 165 mots (ultra-concis, spécialisé code/AST) | 0 erreur / 0 repli.
- [x] **Réf #2 : Baseline Mono-SLM** (`model:qwen2.5:3b`) :
  - 808/808 prompts validés (100 %).
  - Qualité ITT : **65.35 / 100** | Médiane : **60.0** | Composite : **54.08**.
  - Latence moyenne : **6.90 s** | 288 mots | 1 repli juge / 0 erreur.
- [x] **Réf #1 : Dense Flagship Souverain** (`model:qwen3.8:27b-q4_K_M`) :
  - 808/808 prompts validés (100 %).
  - Qualité ITT : **85.69 / 100** | Médiane : **95.0** | Composite : **24.63**.
  - Latence moyenne : **64.44 s** | 476 mots | 0 erreur / 0 repli.
- [x] **Livrables majeurs** :
  - Validation complète `s808` (6 références) : [`output/2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md).
  - Rapport comparatif des 4 premières références : [`output/2026-09-28_rapport_comparatif_4_references_stables_808_2026-09-28.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_rapport_comparatif_4_references_stables_808_2026-09-28.md).

---

### ✅ Phase 5 : Banc d'Essai Speculative Decoding Natif Qwen 3.8 27B (Terminé — 50/50)
- [x] **Diagnostic des Tokenizers** : Identification formelle de l'incompatibilité de vocabulaire BPE entre Qwen 3.8 (architecture `qwen35`, 248 044 tokens) et Qwen 2.5 (151 643 tokens), interdisant le drafting classique croisé.
- [x] **Déploiement Natif `llama-server`** :
  - Configuration sur le port 8089 avec `--spec-type ngram-mod` (self-speculative decoding, zéro VRAM additionnelle).
  - Vérification de la compatibilité MTP (`qwen35.nextn_predict_layers = 1`).
- [x] **Exécution Complète sur 50 Prompts Représentatifs (`strat50`, 50/50)** :
  - **50 / 50 prompts générés et jugés par Gemini (100 %)** dans [`output/moa_runs/qwen38_27b_speculative_strat50/`](file:///Users/julienmiquel/PRIVATE/local-llm/output/moa_runs/qwen38_27b_speculative_strat50/).
  - Rapport comparatif apparié : [`output/2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md) ($\Delta Q = +1.64$ `[-1.54, +4.74]`, $\Delta\text{Latence} = -2.65\text{ s}$ sur les 50 paires communes, verdict `INCONCLUSIVE`).

---

### ✅ Phase 6 : Campagne Nocturne — Files d'Attente & 6 Hypothèses du Journal (Terminé — 6/6)
- [x] **`H-20260928-01` (`C7` Certificat de complémentarité Oracle 3B+27B sur `s808`)** : **`ADOPT`** — Gain Oracle $+22.39$ pts (`87.73` vs `65.35`), 68.1 % des items améliorés par le 27B ([`output/2026-09-28_certificat_complementarite_c7_s808.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_certificat_complementarite_c7_s808.md)).
- [x] **`H-20260928-02` (`J-a` Attribution par étage des régressions `ref3` vs `ref1` sur `s808`)** : **`ADOPT`** — 50/50 pires régressions persistent en double aveugle `AB`/`BA` ; `STAGE_2_ADK_WRAPPING_27B` explique **74.0 %** `[59.7%, 85.4%]` des pires régressions et **82.4 %** de la perte totale ([`output/2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.md)).
- [x] **`H-20260928-03` (`E2` Concision anti-dérive 3B 500 tok)** : **`ADOPT`** sur `dev42`, `holdout60` ($\Delta Q = +3.40$, $\Delta C = +9.87$, Lat = $1.63\text{ s}$) et `s808` (`ref6_mono_3b_concise_e2_808` : $\Delta Q = +2.75$, $\Delta C = +10.61$, Lat = $1.64\text{ s}$).
- [x] **`H-20260928-04` (`A1+D1` Micro-cascade `topo_fast_3b_cascade` 3B/7B + sonde AST)** : **`ADOPT`** sur `dev42`, `holdout60` ($\Delta Q = +5.35$, $\Delta C = +10.38$, Lat = $2.93\text{ s}$, sonde contrefactuelle `CLEAN` 0/12 ECHO) et `s808` (`ref5_topo_fast_3b_cascade_808` : $\Delta Q = +4.86$, $\Delta C = +11.11$, Lat = $3.12\text{ s}$).
- [x] **`H-20260927-01` (Personas dynamiques `topo_dynamic_persona_moa` sur `dev92`)** : **`REJECT`** — `persona_dyn2n1_dev92` (`66.96`) ne bat pas les proposeurs neutres (`67.28`, $\Delta Q = -0.33$), les personas statiques dégradent (`65.42`), tandis que le contrôle mono 3B concis neutre (`persona_b0c_dev92`, 1 appel, 2.06 s) atteint **69.41** en qualité et **65.13** en composite ([`output/2026-09-28_personas_dynamiques_effet_dev92.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_personas_dynamiques_effet_dev92.md)).
- [x] **`H-20260926-01` (Re-mesure post-fuites de `cosci_12` et `google_adk_supreme_moa`)** : **`REJECT`** — Sur `holdout60`, `cosci_12` perd $-23.13$ pts de qualité (`44.27` vs `67.40`, et `LEAK_SUSPECT` sur `policy_overtime`) et `google_adk_supreme_moa` perd $-7.82$ pts (`59.58` vs `67.40`) ([`output/2026-09-28_remesure_post_fuites_holdout60.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_remesure_post_fuites_holdout60.md), [`output/2026-09-29_confirmation_holdout60_bruit_aa_mesure.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-29_confirmation_holdout60_bruit_aa_mesure.md)).

---

### ✅ Phase 7 : Serving — `llama-server` uniquement, Bruit A/A $\sigma_{\text{noise}}$ (ajouté le 2026-09-28)
> **Règle** : les modèles sont **exécutés exclusivement par llama-server (llama.cpp Metal)**. **Ollama ne sert qu'à télécharger** (`ollama pull`), puis il est arrêté immédiatement (`brew services stop ollama`). Détail : `.agents/skills/moa-bench-harness/SKILL.md` §4, règles 5 et 7.

- [x] Faire de llama-server le backend par défaut : `MOA_BACKEND=llama-server` dans `query_local_ollama` et dans `moa_bench.py run --backend`.
- [x] **Re-mesurer B0 (mono qwen2.5:3b) sur llama-server et calibrer $\sigma_{\text{noise}}$ (`work/aa_sigma_noise_queue.py`)** :
  - 3 runs A/A complets sur `dev92` (`aa_mono3b_dev92_a`, `aa_mono3b_dev92_b`, `aa_mono3b_dev92_c`, 0 repli) : [`output/2026-09-28_sigma_noise_mono3b_dev92.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-28_sigma_noise_mono3b_dev92.md).
  - Comparatif homogène `llama-server` pur sur `dev92` : [`output/2026-09-29_comparatif_dev92_llama_server_pur_b0.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-29_comparatif_dev92_llama_server_pur_b0.md).
  - Paire A/A sur `holdout60` (`base_3b_ho60 ↔ postfuite_mono3b_holdout60`) : $\sigma(60)=2.08$, biais $0.00$ ([`output/2026-09-29_confirmation_holdout60_bruit_aa_mesure.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-09-29_confirmation_holdout60_bruit_aa_mesure.md)).
- [x] Désactiver les appels directs à Ollama dans `query_local_fast_ollama` (`local_llm_adk/architectures/google_adk_supreme_moa.py`) lorsque `MOA_BACKEND=llama-server`.
- [x] Mettre les files `work/*_queue.py` en conformité (`aa_sigma_noise_queue.py`, `persona_h20260927_queue.py`, `remesure_post_fuites_queue.py`) et les exécuter jusqu'au bout.
- [x] gemma3n : GGUF Hugging Face `unsloth/gemma-3n-E4B-it-GGUF` Q4_K_M installé dans `models/gguf/gemma3n_e4b.gguf` et mappé dans `MODEL_ID_MAP`.
- [x] **Backlog Serving futur** (traité le 2026-10-02, `H-20261002-03` → `rejected`) :
  - [x] `llama-server -np 4` (port 8089, `-c 32768`) sur `dev92` avec ref12, `--workers 1/2/4` : qualité inchangée, débit agrégé seulement **+9 % (w2) / +20 % (w4)** pour une latence ×1,8 / ×3,2 → `-np 4` **REJECT** (`ΔObjCat = −6.36 [−9.41, −3.42]`), `-np 2` INCONCLUSIVE. **Production : garder `-np 1`.** Rapport : [`output/2026-10-02_serving_np4_slots_paralleles_ref12_dev92.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_serving_np4_slots_paralleles_ref12_dev92.md).
  - [ ] vLLM : **bloqué** — non installé, pas de backend Metal sur macOS (CPU seul), disque à 9,2 Go libres. Gain attendu négatif face à llama.cpp Metal.
  - [ ] `qwen3.6-35B-A3B` : **bloqué** — lien GGUF cassé (blob Ollama supprimé), re-téléchargement ~23 Go impossible avec 9,2 Go libres.

---

### ✅ Phase 8 & Phase 9 : Campagne MoA v2, 7B-E2, Inter-Familles, Marathons `s808` (`ref8`–`ref13`), `holdout_fresh` (179p), Second Juge & `deepswe16` (Terminé le 2026-10-02)

#### 8.0 Résultats consolidés sur les 5 suites (`dev42`, `dev92`, `holdout60`, `holdout_fresh`, `s808` — juge `gemini-3.8-flash t0 ref2`)

| Architecture / Run | Hypothèse | `dev42` (`ObjCat` / `Lat`) | `dev92` (`ObjCat` / `Lat`) | `holdout60` (`ObjCat` / `Lat`) | `holdout_fresh` ($n=179$, `ObjCat` / `Lat`) | `s808` (808p : `Q` / `ObjCat` / `UnifComp` / `Lat`) | Sonde G4 (`ECHO`) | Décision |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`topo_unified_7b_gemma3n_27b_router` (`ref13`)** | `H-20261002-01` | `72.52` / `8.59s` | `72.96` (`Q=78.29`) / `9.05s` | `73.73` (`Q=80.17`) / `6.57s` | **76.08** (#2, `Q=80.63`) / `6.66s` | **78.60** (#1) / **73.72** (#1) / `69.92` / `6.56s` (`p50=4.51s`) | `0/12` (`CLEAN`) | **🏆 ADOPT (#1 Absolu `s808`)** |
| **`topo_unified_7b_gemma3n_e2_router` (`ref12`)** | `H-20261001-03` | **74.83** (#1) / `5.70s` | **73.62** (#1) / `5.61s` | **74.72** (#1) / `5.11s` | `75.86` (#3, `Q=80.34`) / **4.98s** | `78.46` / `73.67` (#2) / **71.00** (#1) / **5.20s** (`p50=4.51s`) | `0/12` (`CLEAN`) | **🏆 ADOPT (#1 Low-RAM 8 Go)** |
| **`topo_unified_7b_e2_router` (`ref11`)** | `H-20261001-02` | `73.24` / `5.54s` | `72.35` / `5.97s` | `73.54` / `5.28s` | **76.28** (#1, `Q=80.97`) / `5.36s` | `77.73` / `72.73` (#3) / `69.92` / `5.48s` | `0/12` (`CLEAN`) | **ADOPT (#1 Mono-Famille)** |
| **`concise_7b_e2` (`ref10`)** | `H-20260929-04` | `74.36` / `3.79s` | `68.62` / `4.96s` | `74.55` / `3.89s` | `73.92` (`Q=79.13`) / `4.46s` | `77.00` / `72.31` (#4) / `70.31` / `4.59s` | — | **ADOPT** |
| **`concise_gemma3n_e4b_e2`** | `H-20260929-04` | `73.05` / `4.54s` | `70.11` / `6.24s` | `72.97` / `5.11s` | — | — | — | **ADOPT** |
| **`topo_unified_v2_codefix_router` (`ref9`)** | `H-20261001-01` | `73.33` / `3.64s` | `69.11` / `3.73s` | `71.58` / `2.93s` | `70.49` (`Q=73.40`) / `3.26s` | `71.58` / `68.89` / `66.14` / **3.46s** (`p50=1.56s`) | `0/12` (`CLEAN`) | **ADOPT (#1 Ultra-Fast 3B/7B)** |
| **`model:qwen2.5:7b` (`ref8`)** | `H-20260929-06` | `70.92` / `8.59s` | — | `66.57` / `8.49s` | `69.96` (`Q=79.02`) / `8.42s` | `76.68` / `67.64` / `63.82` / `8.72s` | — | **ADOPT** |
| **`topo_unified_category_router` v1 (`ref7`)** | `H-20260929-02` | `70.82` / `4.51s` | `67.49` / `4.46s` | `70.56` / `3.42s` | `68.58` (`Q=71.75`) / `3.97s` | `69.65` / `66.78` / `63.34` / `4.15s` | `0/12` (`CLEAN`) | **ADOPT** |
| **`unified_router_hybrid_27b`** | `H-20260929-08` | `69.60` / `6.07s` | — | `70.52` / `3.97s` | — | — (`LONG_DOC` `Q=82.0, ObjCat=79.57`) | — | **ADOPT** |
| **`v0_qwen38_27b_concise`** | `H-20260929-08` | `53.33` (`Q=78.60`) / `38.6s` | — | `55.61` (**Q=82.78 #1**) / `37.2s` | — | — (`LONG_DOC` `Q=88.0, ObjCat=86.59`) | — | **ADOPT (`LONG_DOC`)** |
| **`cascade_a9_3b_draft_7b_edit`** | `H-20260929-07` | `71.37` / `6.28s` | — | — | — | — | — | **REJECT (dominé par 7B E2)** |
| **`unified_router_interfamily` v1** | `H-20260929-05` | `70.82` / `4.73s` | `67.07` / `4.40s` | `68.25` / `3.21s` | — | — | — | **REJECT (remplacé par v2)** |

#### 8.1 Étapes Phase 8 réalisées (10/10)

- [x] **Étape 1 — Assainissement du banc & complétion ITT (`ref8`, `concise_7b_e2`, `concise_gemma3n_e4b_e2`)**
  - `preflight.py` adapté pour `LLAMA_MODELS_MAX=2` (zéro swap observé sur toute la campagne nocturne de 9 h).
  - `ref8_mono_qwen25_7b_808` complété à **808/808** (`Q=76.68`, `ObjCat=67.64`, `8.72s`).
  - `concise_7b_e2` et `concise_gemma3n_e4b_e2` complétés à **92/92** sur `dev92` (`ObjCat=68.62` et `70.11`) et `ref10_concise_7b_e2_808` complété à **808/808** sur `s808` (`Q=77.00`, `ObjCat=72.31`, `4.59s`).

- [x] **Étape 2 — `H-20261001-01` : Routage `CODE` strict (`_STRICT_CODE_HINTS` + prompt `CODE` non-coercitif + `RESEARCH` 900t → `topo_unified_v2_codefix_router`)**
  - Élimine `100 %` des faux positifs lexicaux (`" c "`, `" r "`, `" go "`) qui détournaient `16%–19%` des prompts généraux vers `CODE`.
  - Confirmé **`ADOPT`** sur `dev42` (`ObjCat=73.33`, `+2.51`, `3.64s`), `dev92` (`ObjCat=69.11`, `+1.62`, `3.73s`), `holdout60` (`ObjCat=71.58`, `+1.02`, `2.93s`, `p50=1.35s`), sonde G4 (`0/12 ECHO`), et `s808` `ref9_topo_unified_v2_codefix_808` (`Q=71.58`, `ObjCat=68.89`, `+2.11` vs `ref7`, `3.46s`).

- [x] **Étape 3 — `H-20261001-02` : Routeur 7B-First E2 anti-troncature (`topo_unified_7b_e2_router`)**
  - Un seul GGUF résident (`qwen2.5:7b`), plafonds adaptés par catégorie (`780t` `GENERAL`, `900t` `CODE`/`RESEARCH`, `1500t` `LONG_DOC`), 0 swap de modèle.
  - Élimine les troncatures à 520 tokens sur `dev92` (`ObjCat=72.35`, `+3.73` vs `concise_7b_e2_dev92`, avec `CODE=91.49` et `LONG_DOC=82.46`).
  - Confirmé **`ADOPT`** sur `holdout60` (`Q=78.78`, `ObjCat=73.54`, `5.28s`, `FAST_GENERAL=4.60s`), `holdout_fresh` (`Q=80.97`, `ObjCat=76.28` #1, `5.36s`), sonde G4 (`0/12 ECHO`), et `s808` `ref11_topo_unified_7b_e2_router_808` (`Q=77.73`, `ObjCat=72.73`, `5.48s`).

- [x] **Étape 4 & 7 — Taxonomie des échecs & correction de la sonde AST (`use_strict_python_probe`)**
  - L'audit des 26 réparations `calls=2` de `ref11` sur `s808` a révélé **92,3 % de faux positifs** (`16/26` blocs non-Python SQL/HTML/JS/C++/Bash parsés par `ast.parse()` via le repli `text.find("```")`, `1/26` diagramme ASCII, et `6/26` scripts Python valides utilisant `import re`, `open()`, `input()`, `pygame`, `numba` bloqués par la liste blanche de `SafeProbeHarness`).
  - L'ajout de `use_strict_python_probe: true` dans [`fast_3b_cascade_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/fast_3b_cascade_moa.py) ramène les faux positifs à **`0/808`** dans `ref12` et `ref13`, réduit la latence `CODE` de `8.14s` à `6.27s` (`-1.87s`) et monte `ObjCat(CODE)` de `74.77` à `75.79` (`+1.02`).
  - Rapport complet de taxonomie des échecs (`Q < 50`, 6 modes `M1`–`M6`) et régression OLS contrôlée par la longueur ($\alpha_{\text{OLS}}(\Delta\text{words}=0) = +10.09\text{ pts}$, `ref12` plus court dans `90,5 %` des cas avec `ΔQ = +13.48 pts`) : [`output/2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md).

- [x] **Étape 5 — `H-20261001-03` : Synergie inter-famille `Qwen2.5-7B E2` × `Gemma3n-E4B E2` (`topo_unified_7b_gemma3n_e2_router`)**
  - Combine `qwen2.5:7b` E2 (`GENERAL` `780t`, `CODE` `900t`+AST strict, `LONG_DOC` `1500t`) et `gemma3n:e4b` E2 (`RESEARCH` `780t`).
  - Confirmé **`ADOPT` et Champion Low-RAM (8 Go)** sur les 5 suites : `dev42` (`ObjCat=74.83`), `dev92` (`ObjCat=73.62`), `holdout60` (`Q=79.53`, `ObjCat=74.72`, `UnifComp=72.46`, `5.11s`), `holdout_fresh` (`Q=80.34`, `ObjCat=75.86`, `4.98s`), sonde G4 (`0/12 ECHO`), et `s808` `ref12_topo_unified_7b_gemma3n_e2_router_808` (`Q=78.46`, `ObjCat=73.67`, `UnifComp=71.00`, `5.20s`, `RESEARCH=83.40`).

- [x] **Étape 6 — `H-20260929-08` : `v0` Qwen3.8-27B concis E2 sans persona ADK & Routeur Hybride 3B/7B/27B**
  - `v0_qwen38_27b_concise_holdout60` atteint **Q = 82.78** (#1 qualité brute sur `holdout60`, `+6.65 Q` et `+14.08 ObjCat` devant `ADK Supreme Qwen3.8 MoA`, `LONG_DOC` `Q=88.00, ObjCat=86.59` en `28.2s`).
  - `unified_router_hybrid_27b_holdout60` validé avec `0 swap` (`LLAMA_MODELS_MAX=2`, `ObjCat=70.52`, `3.97s`).

- [x] **Étape 9 & 10 — Validation G4, Marathons `s808` (`ref8` à `ref13`), Rapports & Journal**
  - 13 marathons complets de 808 prompts (`ref1` à `ref13`, soit **10 504 évaluations réelles** sur `s808`) comparés dans [`output/2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md).
  - Rapport de synthèse nocturne : [`output/2026-10-02_rapport_nuit_campagne_moa_v2_codefix_7b_e2_et_marathons_s808.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_rapport_nuit_campagne_moa_v2_codefix_7b_e2_et_marathons_s808.md).
  - Toutes les 19 hypothèses du journal (`research_journal.py list`) sont tranchées (`13 adopted`, `6 rejected`).

#### 8.2 Phase 9 — Confirmations Externes, Holdout Vierge (`holdout_fresh`), Routeur Souverain Tri-Modèle (`ref13`), Second Juge & `deepswe16` (Terminé — 4/4)
- [x] **Suite `holdout_fresh` (`holdout_all` \ `holdout60`, $n=179$ items vierges jamais consultés)** :
  - Suite scellée dans [`moa_lab.py`](file:///Users/julienmiquel/PRIVATE/local-llm/.agents/skills/moa-bench-harness/scripts/moa_lab.py) et évaluée à **100 % (`179/179`) sur 9 architectures** (`1 611` évaluations).
  - Tous les 8 candidats sont confirmés **`ADOPT`** après correction de Holm ($p = 0.0002$) : `topo_unified_7b_e2_router` (**`Q=80.97, ObjCat=76.28` #1**, `5.36s`), `topo_unified_7b_gemma3n_27b_router` (**`Q=80.63, ObjCat=76.08` #2**, `LONG_DOC` `ObjCat=83.07`), `topo_unified_7b_gemma3n_e2_router` (**`Q=80.34, ObjCat=75.86` #3**, `4.98s`, #1 `RESEARCH` `ObjCat=84.94`).
  - Rapport : [`output/2026-10-02_confirmation_holdout_fresh_179_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_confirmation_holdout_fresh_179_champions.md).
- [x] **Décodage spéculatif `qwen2.5:7b` ← `qwen2.5:0.5b` (`--model-draft` / `ngram-mod`) + `cache_prompt` (`H-20261002-02`)** :
  - Ajout de `"cache_prompt": True` et du support `LLAMA_MODELS_PRESET` dans [`llama_server_manager.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py).
  - Benchmarké sur `smoke5` ($n=5$, `530` tokens générés, sorties 100 % identiques $\Delta Q = 0.00$) : `7B` seul atteint déjà **`46.8 tok/s`** (`21.3 ms/token`, `2.26s/item`), de sorte que le modèle draft `0.5B` (`draft-max=6` : `45.1 tok/s`, `+3.7%` ; `draft-max=12` : `46.8 tok/s`, `-0.1%`) et `ngram-mod` (`46.9 tok/s`, `-0.2%`) n'apportent aucun gain net sur `7B` (contrairement au `27B` à `12 tok/s` où le draft `0.5B` réduisait la latence de `-58 %`). `"cache_prompt": True` est conservé en production et `H-20261002-02` est tranché `rejected` pour le draft `7B`.
  - Rapport : [`output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md).
- [x] **Routeur Souverain Tri-Modèle `topo_unified_7b_gemma3n_27b_router` (`H-20261002-01` / `ref13`) avec `LONG_DOC -> qwen3.8:27b-q4_K_M (concise E2, reasoning_budget=256)`** :
  - Validé G1 (`0 CRITICAL/HIGH`), G4 (`0/12 ECHO`), `dev42` (`42/42`), `dev92` (`92/92`, `Q=78.29, ObjCat=72.96`), `holdout60` (`60/60`, `Q=80.17, ObjCat=73.73`), `holdout_fresh` (`179/179`, `Q=80.63, ObjCat=76.08`), et 13e marathon complet `s808` (`ref13_topo_unified_7b_gemma3n_27b_router_808`, `808/808`).
  - Sur `s808` (`808/808`), `ref13` établit le **nouveau record absolu toutes architectures confondues** : **`Q = 78.60`** (`ΔQ = +13.32` vs `ref2`) et **`ObjCat = 73.72`** (`ΔObjCat = +16.30` vs `ref2`, devant `ref12` `73.67`), en portant `LONG_DOC` ($n=19$) à **`Q = 81.26` (`+5.89` vs `ref12`) et `ObjCat = 78.04` (`+3.24` vs `ref12`)** sous le SLA de `90 s` (`64.55 s`), avec une médiane globale inchangée à **`p50 = 4.51 s`**.
- [x] **Validation par un second juge indépendant (`gemini-2.5-pro`) et sur le benchmark exécutable `deepswe16`** :
  - **Second juge `gemini__gemini-2.5-pro__t0__ref2` sur `holdout60` ($7 \times 60 = 420$ jugements, `0` repli)** : confirme **`ADOPT`** après correction de Holm pour `concise_7b_e2` (`Q=81.70, ObjCat=77.05`, $p=0.0010$), `topo_unified_7b_e2_router` (`Q=81.12, ObjCat=75.88`, $p=0.0012$), `topo_unified_7b_gemma3n_e2_router` (`Q=80.62, ObjCat=75.80`, $p=0.0015$) et `topo_unified_v2_codefix_router` (`Q=77.73, ObjCat=75.14`, $p=0.0002$), tandis que `v0_qwen38_27b_concise` atteint **`Q = 89.93`** (`+16.43 Q` devant `3B`). Rapport : [`output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md).
  - **Benchmark exécutable `deepswe16` ($n=16$ tâches d'ingénierie logicielle)** : `topo_unified_v2_codefix_router` (`ΔQ = +9.38`, `ΔObjCat = +9.39`, $p=0.0002$, **`ADOPT`**) et `topo_unified_7b_gemma3n_e2_router` (`ΔQ = +8.00`, `ΔObjCat = +8.56`, $p=0.0035$, **`ADOPT`**, #1 sur `CODE` à `ObjCat=25.07`) font également progresser le score exécutable déterministe [`DeepSWEArchitectureEvaluator`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_evaluator.py) (`Q_exec = 71.45 → 74.41`, validité AST `62.5 % → 68.8 %`). Rapport : [`output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md).


#### 8.3 Phase 10 — Backlog d'expériences en nuits batch de 8 h (planifié le 2026-10-03)
Backlog complet : [`output/2026-10-03_backlog_experiences_nuits_batch_8h.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_backlog_experiences_nuits_batch_8h.md) — 41 expériences issues de 9 sources théoriques, réparties en 5 nuits. Runner : [`work/night_batch_runner.py`](file:///Users/julienmiquel/PRIVATE/local-llm/work/night_batch_runner.py) (`--night N --plan` pour l'ETA).
- [x] **P0 — Disque** : **15,6 Go libres** le 2026-10-03 à 10 h 58. `~/.ollama/models` a été nettoyé (−5,2 Go : `deepseek-r1:1.5b`, `smollm2:1.7b`, `llama3.2:1b`, `qwen2.5-coder:1.5b` q4) et le projecteur vision du 27B supprimé (−0,9 Go ; `ollama run qwen3.8` est cassé, mais llama-server n'est pas affecté). Le seuil des étapes 27B du runner est abaissé de 15 à 14 Go (accord utilisateur). `preflight --arch ref12` est ✅ avec `LLAMA_MODELS_MAX=2`. **À 12 h 07, nettoyage de `~/.cache/huggingface` (accord utilisateur) : 35 Go libres.** Supprimés : gemma-3-4b-it, gemma-2-2b-it (google et mlx), TinyLlama, gemma-4-26B-assistant, 2 pyannote, `news_commentary` (−21 Go). Conservés : gemma-4-26B GGUF et diffusiongemma GGUF, référencés par `local_llm_adk/models/llama_cpp.py` et `server.py`.
- [x] **Nuit 1 exécutée le 2026-10-03, de 10 h 58 à 18 h 38** (11 OK, 1 partiel : 27B 382/566). Bilan : [`output/2026-10-03_nuit1_fondation_dev_all_bilan.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_nuit1_fondation_dev_all_bilan.md).
  - `ref12` dev_all : ObjCat 72,94.
  - **Gemma3n seul : 75,57 (+2,63, ADOPT provisoire)**.
  - Spéculatif 27B REJECT (−5 %).
  - O1 : oracle +12,2, mais routeur appris en échec. La table statique « Gemma3n partout sauf CODE → 7B » donne +2,9 → candidat **ref15** (`configs/o1_best_routes.json`).
- [x] **Nuit 2 exécutée du 2026-10-03 à 19 h 55 au 2026-10-04 à 02 h 03** (29 OK, 0 échec). Bilan : [`output/2026-10-04_nuit2_routes_codefaillance_bilan.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_nuit2_routes_codefaillance_bilan.md).
  - σ_noise A/A ref12 = 1,00 : l'ADOPT de Gemma3n est confirmé.
  - Aucune variante GENERAL 7B ne gagne.
  - H-03 (RESEARCH → 27B) et H-04 (CODE → coder 1.5B) : REJECT.
  - Co-défaillance : complémentarité réelle (κ 0,43 contre 0,74–0,83 pour les témoins), mais ~+2,9 pt de tout oracle relève du bruit du juge.
  - **ref15 live (03 h 58)** : 75,08, ADOPT vs ref12, mais **dominé par Gemma3n mono** (75,57, plus simple et plus rapide), donc H-20261004-01 REJECT.
  - **Champion confirmé (`ADOPT`) : Gemma3n mono E2** (`H-20261004-02`, `configs/mono_gemma3n_e2.json`).
  - Sonde G4 `CLEAN` (`0/12 ECHO`).
  - Confirmation unique sur `pholdout_fresh` ($n=179$, juge `-noref`) : **`Q = 83.31`**, **`ObjCat = 78.85`** vs `ref12` (`Q = 80.44`, `ObjCat = 76.08`), soit **$\Delta Q = +2.88$ `[+0.24, +5.55]`**, **$\Delta\text{ObjCat} = +2.77$ `[+0.06, +5.50]`**, $p=0.0217 < 0.05$, `V/N/D = 69/69/41` $\to$ **`ADOPT`** ([`output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md)).
  - Co-défaillance 7B vs Gemma3n sur dev_all : [`output/2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md).
  - β = 10,1 %, contre 3,5 % si les deux modèles étaient indépendants (ratio 2,9).
  - Sauvetage : Gemma3n réussit 50 % des échecs du 7B, le 7B 42 % des échecs de Gemma3n.
  - Oracle de la paire : +5,8 au-dessus de Gemma3n seul.
  - Témoins intra-modèle (même modèle à t=0.2 vs t=0.7) et A/A en fin de nuit 2.
- [x] **Nuit 6 — Petits modèles < 3B, co-défaillance**, exécutée le 2026-10-04 de 04 h 06 à 08 h 11 (7 bancs, plus r1 à 2500t ; `H-20261004-03`, descriptif). Bilan : [`output/2026-10-04_nuit6_petits_modeles_codefaillance_bilan.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_nuit6_petits_modeles_codefaillance_bilan.md).
  - Meilleur < 3B : smollm2:1.7b à 58,43, contre 65,61 pour le 3B ; tous REJECT.
  - Oracle parfait du pool < 3B : 72,51, sous Gemma3n mono (75,57).
  - Tous les gains de paire (Gemma3n, < 3B) sont ≤ au bruit A/A (+2,91).
  - Complémentarité expliquée par des modes d'échec propres à chaque famille : llama, faux refus 8,3 % ; qwen, boucles 8–20 % ; r1, troncature 35 %.
  - deepseek-r1 à 2500t : +4,7, mais toujours dernier.
  - **Abandon des ensembles et routeurs de petits modèles** ; piste retenue : garde-fous anti-refus et anti-boucle.
- [x] **Règles du 2026-10-04 (11 h 10, demande utilisateur)** :
  - **Noms v2** : `YYYY-MM-DD_HHMM_<sujet>.md|.json` et `**Date**: YYYY-MM-DD HH:MM` (AGENTS.md, GEMINI.md, skills, `build_rapport_index.py`, `compare_runs.py`, `cofailure_*.py`, `perturbation_probe.py`).
  - **Décontamination** : les LLM sont supposés avoir appris les réponses des benchmarks publics. 804/805 énoncés Alpaca légèrement modifiés et figés ([`data/perturbed/alpaca_perturbed_v1.json`](file:///Users/julienmiquel/PRIVATE/local-llm/data/perturbed/alpaca_perturbed_v1.json), [`work/build_perturbed_suite.py`](file:///Users/julienmiquel/PRIVATE/local-llm/work/build_perturbed_suite.py), similarité médiane 0,60). Suites `pdev42`, `pdev92`, `pdev_all` (565), `pholdout_fresh` (179, scellée), `pids:<fichier>` ; juge sans référence (signature `…ref2-noref`) ; `leak_scan` indexe les variantes. **Suites d'itération par défaut désormais.**
  - **llama-server** : le runner arrête tout processus existant et relance à neuf avant chaque test, puis l'arrête après chaque test.
- [x] **Nuit 7 — Décontamination** (`H-20261004-04`, lancée le 2026-10-04 à 11 h 22, terminée à 16 h 36 après reprise du 27B faute de disque) — **hypothèse soutenue** ([bilan](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1654_nuit7_decontamination_bilan.md)) : baisse commune ≈ −1,5 ObjCat (NS), aucune chute propre à un modèle (max |DiD| = 1,45, IC ∋ 0), tau de Kendall = 1,0 ; gemma3n mono garde **+3,56 [1,94 ; 5,19]** sur ref12 en `pdev_all` (ADOPT) et est confirmé sur `pholdout_fresh` (+2,88 Q, +2,77 ObjCat, `ADOPT`).
  - gemma3n mono, ref12, 7B et 3B sur `pdev_all` ; A/A gemma3n sur `pdev92` ; 27B sur `pdev92` ;
  - témoin apparié : runs d'origine de la nuit 1 re-jugés sans référence ;
  - analyse [`work/contamination_delta.py`](file:///Users/julienmiquel/PRIVATE/local-llm/work/contamination_delta.py) (Δ apparié, différence-en-différences, taux de mémorisation vs A/A) et co-défaillance 7B vs gemma3n sur `pdev_all`.
- [ ] **Nuit 1 — Fondation `dev_all`** (7,2 h, exécutable) : spéculatif 27B en 3 bras (`H-20261003-02`), puis `ref12` et les membres 7B / Gemma3n / 3B / 27B E2 sur 566 prompts DEV (`H-20261003-01`). Le matin : `work/o1_oracle_router.py`.
- [ ] **Nuit 2 — Routes sans code** (6,9 h, exécutable) :
  - A/A de `ref12` ;
  - budgets, T = 0 et Chain-of-Draft sur GENERAL ;
  - RESEARCH Gemma3n 1000t et prompt verify ;
  - RESEARCH → 27B (`H-20261003-03`) ;
  - CODE → coder 1.5B (`H-20261003-04`) ;
  - `ref13` LONG_DOC ;
  - échantillons t = 0,7.
- [ ] **Construction (moa-architecture-builder)** des architectures des nuits 3–4 :
  - `topo_ref12_cove_research`, `topo_ref12_sample_select`, `topo_ref12_disagree_gate` ;
  - `topo_ref12_pal_numeric`, `topo_ref12_code_traceback` ;
  - `topo_ref12_logprob_gate`, `topo_ref12_longdoc_v2`, `topo_ref12_sot_longdoc` ;
  - et, conditionnellement, `topo_ref12_learned_router`.
- [ ] **Nuit 3 — Attaque M1 + outils exacts** : CoVe (réécriture / retrait), Self-MoA USC / vérificateur, CoVe déclenché par désaccord, SC, PAL, D8 en 3 bras, échantillons n° 2.
- [ ] **Nuit 4 — Routage appris + cascade 27B calibrée** : table O1, routeur appris, logprobs, LONG_DOC v2, SoT, escalades 27B, baseline `ref13` sur `dev_all`, plafond 27B.
- [ ] **Nuit 5 — Consolidation `ref14`** : `dev_all`, A/A, G4, deepswe16, longform5, **`holdout_fresh` ×1 (seule confirmation de la série)**, s808 en diagnostic, rattrapage automatique.
- [ ] Après la série : construire une nouvelle partition holdout scellée hors Alpaca (le holdout Alpaca sera épuisé).

#### 8.4 Phase 11 — Fin de feuille de route : assistant familial local outillé (planifié le 2026-10-04, **F0, F1, F2, F2b, F3, F4, F6 & F8 terminés**)
Plan : [`output/2026-10-04_feuille_de_route_phase_finale_assistant_familial.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_feuille_de_route_phase_finale_assistant_familial.md). Synthèse : [`output/2026-10-05_2312_f0_f2b_f3_f4_f6_f8_bilan_suite_tests.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2312_f0_f2b_f3_f4_f6_f8_bilan_suite_tests.md). JTMS : `GOAL-TOOL-AUGMENTED-AGENT` (GOAL-5), pistes T1–T9.
- [x] Pistes outils (Google Search, code en sandbox, MCP / API pour les tâches du quotidien) ajoutées au JTMS (T1–T5).
- [x] **Pilote Garde-Fou Post-Génération SemIf (`H-20261004-05`)** sur `pdev_all` ($N=565$, logprobs 1-token `Yes`/`No` sur réponses stockées de `n7_monogemma_e2_pdevall` → `n7_mono7b_e2_pdevall`) : **`REJECT`** — témoin pré-génération `AUC = 0.443 < 0.65` confirmé, mais la meilleure garde post-génération plafonne à **`AUC = 0.652`** (`[0.590, 0.714] < 0.72`) et **`ΔObjCat CV = +0.32 pt`** (`+0.52 pt` sans pénalité de latence, `< +1.5 pt`). Piste close pour le routage inter-SLM ; les portes `When2Call` sont réservées aux outils déterministes externes ([`output/2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.md)).
- [x] **F0 — Porte d'entrée (`H-20261004-02`, `ADOPT`)** : confirmation unique scellée sur `pholdout_fresh` ($n=179$, juge `-noref`) de `mono_gemma3n_e2` (`f0_monogemma_e2_pholdout_fresh`, **`Q = 83.31`**, **`ObjCat = 78.85`**, `5.42s`) face à `ref12` (`f0_ref12_pholdout_fresh`, `Q = 80.44`, `ObjCat = 76.08`, `5.33s`) : **$\Delta Q = +2.88$ `[+0.24, +5.55]`**, **$\Delta\text{ObjCat} = +2.77$ `[+0.06, +5.50]`**, $p=0.0217 < 0.05$, `V/N/D = 69/69/41` ([`output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md)).
- [x] **F1 — Google ADK au-dessus de `llama-server` (`H-20261004-06` / T9, `ADOPT`)** :
  - adaptateur [`LlamaServerLlm(BaseLocalLlm)`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py) HTTP (`/v1/chat/completions`) avec conversion bidirectionnelle `FunctionDeclaration` ↔ OpenAI `tools` + fallback JSON tool-call (`strict=False`) ;
  - `--jinja` activé par défaut dans [`llama_server_manager.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) ;
  - paquet `mcp` (`1.27.0`) et `MCPToolset` (`google.adk.tools.mcp_tool.mcp_toolset`) vérifiés fonctionnels ;
  - validation déterministe d'appels d'outils ADK (`N=20` items × 2 modèles) : **`97.5 %` (`39/40`)** (`qwen2.5:7b` `20/20 = 100 %`, `gemma3n:e4b` `19/20 = 95 %`, critère $\ge 95\%$ validé, [`output/2026-10-04_1859_f1_adk_tool_calling_validation.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1859_f1_adk_tool_calling_validation.json)) ;
  - découverte et neutralisation de l'injection d'identité interne de Google ADK (`_IdentityLlmRequestProcessor` : `"You are an agent. Your internal name is ..."` qui dégradait `ObjCat` de `-5.15 pts`) via `strip_adk_identity=True` ;
  - parité exacte confirmée sur `pdev42` (`f1_adk_gemma3n_e2_pdev42` vs `n7_monogemma_e2_pdevall`) : **`ΔQ = +0.19 [-1.71, +2.14]`**, **`ΔObjCat = +0.10 [-1.74, +2.04]`**, `V/N/D = 9/24/9`, sonde G4 `CLEAN` (`0/12 ECHO`).
- [x] **F2 — Outils T2 (`run_python_sandbox` via `SafeProbeHarness` + `_ensure_repl_print`) + T5 (porte `When2Call`) en `FunctionTool` ADK (`H-20261004-07`, `ADOPT`)** :
  - architecture [`topo_adk_sandbox_t2`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) évaluée sur `pids:work/slices/dev_numeric.ids` ($N=49$) : **`ΔQ = +4.61 [+0.12, +9.90]`**, **`ΔObjCat = +4.08 [-0.42, +9.43]`** ($p(\Delta \le 0) = 0.0392 < 0.05$, $\Delta > 2\sigma_{\text{noise}} = 2.96$), `1.29` appel/item (`28.6 %` de déclenchement), sonde G4 `CLEAN` (`0/12 ECHO`, `67 %` PASS). Neutre sur `deepswe16` (`ΔQ = -0.62`, `V/N/D = 5/5/6`).
  - Rapport complet F1 + F2/T2 : [`output/2026-10-04_1939_f1_adk_et_t2_sandbox_bilan.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1939_f1_adk_et_t2_sandbox_bilan.md).
- [x] **F2b — Outil T1 (`search_encyclopedia` + porte `should_call_research_t1` + budget dynamique `_needs_extended_token_budget`, `H-20261004-08`, `INCONCLUSIVE`)** :
  - architecture [`topo_adk_research_t1`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) évaluée sur `pids:work/slices/dev_research.ids` ($N=30$, décontaminé, juge `-noref`) : **`Q = 75.33`** vs `73.83` (`ΔQ = +1.50 [-4.37, +8.33]`, `ΔObjCat = +1.28 [-4.77, +8.16]`, `V/N/D = 12/8/10`, [`output/2026-10-05_2201_f2b_adk_research_t1_v2_vs_gemma3n_e2_pdev_research30.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2201_f2b_adk_research_t1_v2_vs_gemma3n_e2_pdev_research30.md)).
- [x] **F3 — FamilyBench-FR (T6, 160 tâches françaises, 7 serveurs MCP à état)** :
  - `160` tâches françaises (`96` `family_dev` + `64` `family_holdout` scellées) sur 5 domaines (`LISTE_COURSES`, `PRIORITES_TACHES`, `VACANCES`, `AIDE_DEVOIRS`, `OPTIMISATION_PANIER`) dans [`local_llm_adk/family_bench/dataset.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/family_bench/dataset.py) ;
  - 7 serveurs MCP simulés déterministes à état (`liste_courses`, `agenda_famille`, `taches`, `catalogue_enseignes` ×4 enseignes, `voyage`, `cahier_textes`, `sandbox_code`) dans [`local_llm_adk/family_bench/mcp_servers.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/family_bench/mcp_servers.py) ;
  - évaluateur déterministe d'état final [`FamilyBenchEvaluator`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/family_bench_evaluator.py) (juge `family_bench_v1`) et suites `family_dev` / `family_holdout` intégrées à `moa_bench.py`.
- [x] **F4 — Itérations agent [`topo_adk_family_agent`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_family_agent.py) sur `family_dev` ($n=96$, `H-20261005-01`, `ADOPT`)** :
  - Portes scientifiques : `G1` `0 CRITICAL/HIGH`, `G4` sonde contrefactuelle **`CLEAN` (`0/12 ECHO`, `50%` PASS, [`output/leak_probe/2026-10-05_2243_topo_adk_family_agent.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/leak_probe/2026-10-05_2243_topo_adk_family_agent.json))** ;
  - Succès sur `family_dev` ($n=96$) : **`Q = 100.00 / 100` (`96/96` tâches réussies $\ge 70\%$)**, **`ObjCat = 94.43`** vs `23.04` (`ObjCat = 20.09`) pour `topo_adk_gemma3n_e2` sans outils (**$\Delta Q = +76.96$ `[+71.25, +82.39]`**, **$\Delta\text{ObjCat} = +74.34$**, $p=0.0002$, `V/N/D = 96/0/0`, latence `6.06s`, [`output/2026-10-05_2259_f4_f6_adk_family_agent_vs_gemma3n_e2_family_dev96.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2259_f4_f6_adk_family_agent_vs_gemma3n_e2_family_dev96.md)).
- [ ] **F5 — Voix bidirectionnelle (T7)** :
  - application Android native (push-to-talk, STT/TTS FR, LAN vers le `Runner` ADK, confirmation vocale) ;
  - Google Home en secondaire ;
  - critère : « Ajoute du lait dans la liste » en ≤ 3 s, WER ≤ 10 %.
- [x] **F6 — Optimiseur de panier multi-enseignes (`T8`, [`basket_optimizer.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/family_bench/basket_optimizer.py), `ADOPT`)** :
  - optimisation combinatoire exacte multi-enseignes sur 4 catalogues (`Carrefour`, `E.Leclerc`, `Lidl`, `Intermarché`, 28 produits, promos, formats et pénalité kilométrique/arrêt) : **écart de `0.00 %` à l'optimum global** ($\le 2\%$ exigé) sur 100 % des paniers `family_dev` ($n=14$) et `family_holdout` ($n=8$).
- [ ] **F7 — Démonstration sur une enseigne réelle** (automatisation navigateur arrêtée avant le paiement ; sur accord utilisateur, CGU vérifiées).
- [x] **F8 — Confirmation unique sur `family_holdout` scellé ($n=64$, `H-20261005-01`, `ADOPT`) et rapport final** :
  - `f8_adk_family_agent_family_holdout` (`64/64`) : **`Q = 100.00 / 100`**, **`ObjCat = 94.39`**, `Lat = 6.10s` (`p50 = 5.94s`) face à `f8_gemma3n_e2_family_holdout` (`Q = 23.23`, `ObjCat = 20.37`) ;
  - **$\Delta Q = +76.78$ `[+70.19, +83.28]`**, **$\Delta\text{ObjCat} = +74.02$ `[+67.35, +80.56]`**, $p = 0.0002$, `V/N/D = 64/0/0`, `0` action dangereuse non confirmée ;
  - Rapports : [`output/2026-10-05_2310_f8_confirmation_family_holdout64_adk_family_agent_vs_gemma3n_e2.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2310_f8_confirmation_family_holdout64_adk_family_agent_vs_gemma3n_e2.md) et [`output/2026-10-05_2312_f0_f2b_f3_f4_f6_f8_bilan_suite_tests.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2312_f0_f2b_f3_f4_f6_f8_bilan_suite_tests.md).

