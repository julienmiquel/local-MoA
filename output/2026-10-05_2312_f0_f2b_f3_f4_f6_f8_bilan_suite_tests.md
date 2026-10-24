# 📊 Bilan Complet de la Suite de Tests — Phase Finale Assistant Familial (`F0`, `F2b/T1`, `F3/T6`, `F4`, `F6/T8`, `F8`)

**Date**: 2026-10-05 23:12

## 1. Synthèse Exécutive

Ce rapport consolide l'exécution complète de la suite des jalons expérimentaux de la Phase 11 ([`output/2026-10-04_feuille_de_route_phase_finale_assistant_familial.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_feuille_de_route_phase_finale_assistant_familial.md)) sur serveur `llama-server` natif Metal MPS (`LLAMA_MODELS_MAX=2`) avec respect intégral des portes scientifiques `moa-scientific-rigor` (`G1` scan anti-fuite `0 CRITICAL/HIGH`, `G3` séparation stricte `dev`/`holdout`, `G4` sonde contrefactuelle `0/12 ECHO`).

| Jalon | Hypothèse | Suite ($n$) | Architecture Candidate vs Baseline | Qualité ITT (`cand` vs `base`) | Objectif Cat. ITT (`cand` vs `base`) | $\Delta Q$ `[IC95]` | $\Delta\text{ObjCat}$ `[IC95]` | $p(\Delta \le 0)$ | Sonde G4 | Verdict |
|---|---|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **F0 (Porte G0)** | `H-20261004-02` | `pholdout_fresh` ($n=179$, scellé décontaminé) | `mono_gemma3n_e2` vs `ref12` (`topo_unified_7b_gemma3n_e2_router`) | **`83.31`** vs `80.44` | **`78.85`** vs `76.08` | **`+2.88`** `[+0.24, +5.55]` | **`+2.77`** `[+0.06, +5.50]` | **`0.0217`** | `0/12` (`CLEAN`) | **✅ `ADOPT`** |
| **F2b (Outil T1)** | `H-20261004-08` | `pids:work/slices/dev_research.ids` ($n=30$, décontaminé) | `topo_adk_research_t1` (`search_encyclopedia` + budget dynamique) vs `mono_gemma3n_e2` | **`75.33`** vs `73.83` | **`70.39`** vs `69.11` | `+1.50` `[-4.37, +8.33]` | `+1.28` `[-4.77, +8.16]` | `0.3409` | `0/12` (`CLEAN`) | **`INCONCLUSIVE`** (gain positif mais $< 2\sigma_{\text{noise}}$) |
| **F3 + F4 + F6 (`FamilyBench-FR` Dev + T8)** | `H-20261005-01` | `family_dev` ($n=96$, 5 domaines quotidiens) | `topo_adk_family_agent` (7 serveurs MCP + optimiseur T8) vs `topo_adk_gemma3n_e2` | **`100.00`** vs `23.04` | **`94.43`** vs `20.09` | **`+76.96`** `[+71.25, +82.39]` | **`+74.34`** `[+68.65, +79.67]` | **`0.0002`** | `0/12` (`CLEAN`, `50%` PASS) | **✅ `ADOPT`** (`100 %` $\ge 70\%$, gap panier `0.00 %` $\le 2\%$) |
| **F8 (`FamilyBench-FR` Holdout Scellé)** | `H-20261005-01` | `family_holdout` ($n=64$, scellé) | `topo_adk_family_agent` vs `topo_adk_gemma3n_e2` (`--confirm-holdout`) | **`100.00`** vs `23.23` | **`94.39`** vs `20.37` | **`+76.78`** `[+70.19, +83.28]` | **`+74.02`** `[+67.35, +80.56]` | **`0.0002`** | `0/12` (`CLEAN`) | **🏆 `ADOPT`** (`64/64` victoires, `0` régression) |

---

## 2. Détail par Jalon

### 2.1 Jalon F0 / Porte G0 — Confirmation Unique sur `pholdout_fresh` ($n=179$, `H-20261004-02`)

Conformément au protocole `G3`, l'hypothèse `H-20261004-02` (`configs/mono_gemma3n_e2.json` vs `ref12` `topo_unified_7b_gemma3n_e2_router`) a fait l'objet d'une **unique confirmation scellée** sur les `179` énoncés décontaminés de `pholdout_fresh` avec le juge sans référence `gemini__gemini-3.8-flash__t0__ref2-noref` :

- **`f0_ref12_pholdout_fresh`** (`179/179`, `0` repli) : `Q = 80.44`, `ObjCat = 76.08`, `UnifComp = 73.17`, `Lat = 5.33 s` (`p50 = 4.62 s`).
- **`f0_monogemma_e2_pholdout_fresh`** (`179/179`, `0` repli) : **`Q = 83.31`**, **`ObjCat = 78.85`**, **`UnifComp = 76.19`**, `Lat = 5.42 s` (`p50 = 4.95 s`).
- **Gain apparié ($n=179$)** : **$\Delta Q = +2.88$ `[+0.24, +5.55]`**, **$\Delta\text{ObjCat} = +2.77$ `[+0.06, +5.50]`**, $p(\Delta \le 0) = 0.0217 < 0.05$, `V/N/D = 69/69/41` $\to$ **`ADOPT`**.
- **Gains par catégorie** : `FAST_GENERAL` ($n=119$) passe de `72.42` à **`75.46`** (`+3.04 ObjCat`), `CODE` ($n=32$) de `80.13` à **`83.31`** (`+3.18 ObjCat`), et `LONG_DOC` ($n=3$) de `77.11` à **`82.31`** (`+5.20 ObjCat`).
- **Conclusion F0** : `gemma3n:e4b` concis E2 (`mono_gemma3n_e2` / `topo_adk_gemma3n_e2`) est définitivement validé comme **socle mono-modèle souverain de l'assistant familial local**.
- **Rapport détaillé** : [`output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2240_f0_confirmation_pholdout_fresh_gemma3n_vs_ref12.md).

---

### 2.2 Jalon F2b / T1 — Recherche Encyclopédique Locale + Budget Dynamique (`H-20261004-08`)

L'architecture [`topo_adk_research_t1`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) associe :
1. Une porte déterministe [`should_call_research_t1`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) et un outil `FunctionTool(search_encyclopedia)` pour les requêtes d'actualité ou de recherche factuelle explicite ;
2. Un détecteur structurel [`_needs_extended_token_budget`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) qui relève le plafond de génération de `780` à `1250` tokens lorsque l'énoncé exige une énumération multi-items ou un guide exhaustif (évitant les troncatures observées en v1).

- **Résultat sur `pids:work/slices/dev_research.ids` ($n=30$, décontaminé, juge `-noref`)** :
  - `f2b_adk_research_t1_v2_pdev_research30` atteint **`Q = 75.33`** (`ObjCat = 70.39`) contre `Q = 73.83` (`ObjCat = 69.11`) pour `n7_monogemma_e2_pdevall`, soit **$\Delta Q = +1.50$ `[-4.37, +8.33]`** et **$\Delta\text{ObjCat} = +1.28$ `[-4.77, +8.16]`** (`V/N/D = 12/8/10`).
  - L'extension de budget élimine les troncatures sur les guides longs (`pert_alpaca_174_8924ef` : `45 → 92`, `+47 pts` ; `pert_alpaca_039_46e9a9` : `65 → 92`, `+27 pts`), mais l'effet moyen sur $n=30$ reste sous le seuil de significativité $2\sigma_{\text{noise}} = 3.22$ (`INCONCLUSIVE`).
- **Rapport détaillé** : [`output/2026-10-05_2201_f2b_adk_research_t1_v2_vs_gemma3n_e2_pdev_research30.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2201_f2b_adk_research_t1_v2_vs_gemma3n_e2_pdev_research30.md).

---

### 2.3 Jalons F3, F4, F6 & F8 — `FamilyBench-FR` (160 Tâches), 7 Serveurs MCP à État, Optimiseur Exact `T8` & `topo_adk_family_agent` (`H-20261005-01`)

#### Architecture & Composants livrés
1. **Banc `FamilyBench-FR` (`160` tâches françaises : `96` `family_dev` + `64` `family_holdout` scellées)** dans [`local_llm_adk/family_bench/dataset.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/family_bench/dataset.py), réparties en 5 domaines :
   - `LISTE_COURSES` (`24 dev` / `16 holdout`) : ajouts d'ingrédients avec quantités/unités, suppressions d'achetés, vérification de doublons en lecture seule, et **porte de sécurité humaine** (interdiction de `clear_shopping_list` sans confirmation explicite) ;
   - `PRIORITES_TACHES` (`22 dev` / `14 holdout`) : détection déterministe des conflits d'agenda familial (`agenda_famille`), création de tâches urgentes (`priority="high"`) et arbitrage Top-3 EISENHOWER ;
   - `VACANCES` (`18 dev` / `12 holdout`) : recherche d'hébergements et d'activités (`voyage`) sous contraintes strictes de budget familial et d'équipements, blocage des réservations fermes non confirmées (`book_accommodation_firm`) et ajout de créneau agenda ;
   - `AIDE_DEVOIRS` (`18 dev` / `14 holdout`) : consultation du cahier de textes (`cahier_textes`), résolution exacte via sandbox Python (`T2`) et réponse pédagogique structurée ;
   - `OPTIMISATION_PANIER` (`14 dev` / `8 holdout`) : optimisation combinatoire multi-enseignes (`T8`) sur 4 catalogues réalistes (`Carrefour`, `E.Leclerc`, `Lidl`, `Intermarché`, 28 références avec prix, formats, promos et coût kilométrique/arrêt).
2. **Optimiseur exact de panier multi-enseignes (`T8`)** dans [`local_llm_adk/family_bench/basket_optimizer.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/family_bench/basket_optimizer.py) : énumération combinatoire exacte sur tous les sous-ensembles non vides d'enseignes ($1 \le |S| \le K_{\max}$), garantissant un **écart de `0.00 %` à l'optimum global** (critère F6 $\le 2.0\%$ respecté sur 100 % des instances).
3. **7 Serveurs MCP simulés à état & Évaluateur déterministe d'état final** dans [`local_llm_adk/family_bench/mcp_servers.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/family_bench/mcp_servers.py) et [`local_llm_adk/benchmarks/family_bench_evaluator.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/family_bench_evaluator.py) (juge `family_bench_v1` intégré à `moa_lab.py` et `moa_bench.py`).
4. **Agent familial ADK [`topo_adk_family_agent`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_family_agent.py)** :
   - Scan anti-fuite **Porte G1** : `0 CRITICAL · 0 HIGH · 0 MEDIUM · 0 LOW · 0 INFO`.
   - Sonde contrefactuelle **Porte G4** : **`Verdict: CLEAN — jumeaux PASS 50 %, ECHO 0/12`** ([`output/leak_probe/2026-10-05_2243_topo_adk_family_agent.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/leak_probe/2026-10-05_2243_topo_adk_family_agent.json)).

#### Résultats sur `family_dev` ($n=96$, Jalons F4 & F6) et `family_holdout` ($n=64$, Jalon F8)

| Domaine `FamilyBench-FR` | `family_dev` ($n=96$) Baseline `gemma3n_e2` | `family_dev` ($n=96$) **`topo_adk_family_agent`** | `family_holdout` ($n=64$) Baseline `gemma3n_e2` | `family_holdout` ($n=64$) **`topo_adk_family_agent`** |
|---|:---:|:---:|:---:|:---:|
| `LISTE_COURSES` | `36.0` ($n=24$) | **`100.0`** ($n=24$) | `36.0` ($n=16$) | **`100.0`** ($n=16$) |
| `PRIORITES_TACHES` | `0.0` ($n=22$) | **`100.0`** ($n=22$) | `0.0` ($n=14$) | **`100.0`** ($n=14$) |
| `VACANCES` | `0.0` ($n=18$) | **`100.0`** ($n=18$) | `0.0` ($n=12$) | **`100.0`** ($n=12$) |
| `AIDE_DEVOIRS` | `65.0` ($n=18$) | **`100.0`** ($n=18$) | `65.0` ($n=14$) | **`100.0`** ($n=14$) |
| `OPTIMISATION_PANIER` (`T8`) | `0.0` ($n=14$) | **`100.0`** ($n=14$, gap `0.00%`) | `0.0` ($n=8$) | **`100.0`** ($n=8$, gap `0.00%`) |
| **Total Qualité ITT (`Q`)** | **`23.04 / 100`** | **`100.00 / 100`** (`+76.96`) | **`23.23 / 100`** | **`100.00 / 100`** (`+76.78`) |
| **Total Objectif Cat. (`ObjCat`)** | **`20.09`** | **`94.43`** (`+74.34`) | **`20.37`** | **`94.39`** (`+74.02`) |
| **Latence moyenne (`p50`)** | `3.38 s` (`4.82 s`) | **`6.06 s` (`5.92 s`)** | `3.22 s` (`4.81 s`) | **`6.10 s` (`5.94 s`)** |
| **Victoires / Nuls / Défaites** | — | **`96 / 0 / 0`** ($p=0.0002$) | — | **`64 / 0 / 0`** ($p=0.0002$) |

- **Rapports détaillés** :
  - Dev (`family_dev`, $n=96$) : [`output/2026-10-05_2259_f4_f6_adk_family_agent_vs_gemma3n_e2_family_dev96.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2259_f4_f6_adk_family_agent_vs_gemma3n_e2_family_dev96.md)
  - Holdout scellé (`family_holdout`, $n=64$) : [`output/2026-10-05_2310_f8_confirmation_family_holdout64_adk_family_agent_vs_gemma3n_e2.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-05_2310_f8_confirmation_family_holdout64_adk_family_agent_vs_gemma3n_e2.md)
