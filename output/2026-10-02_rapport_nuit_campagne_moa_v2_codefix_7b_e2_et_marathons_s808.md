# 🌙 Rapport de Nuit Complet — Campagne MoA v2 CodeFix, Routeurs 7B-E2 / Inter-Familles / Souverain 27B (`ref8`–`ref13`), 13 Marathons `s808` (10 504 Évaluations), `holdout_fresh` (179p), Second Juge `gemini-2.5-pro` & `deepswe16`

**Date**: 2026-10-02

Ce rapport consolide l'intégralité de la campagne nocturne d'optimisation et de validation à grande échelle (Phases 8 & 9 de [`todo.md`](file:///Users/julienmiquel/PRIVATE/local-llm/todo.md)) conduite du `2026-10-01` au `2026-10-02` sur Apple M4 Pro (48 Go de mémoire unifiée, exécution 100 % native `llama-server` Metal sur le port `8088`, `LLAMA_MODELS_MAX=2` explicite et tracé, `"cache_prompt": True`, **0 Mo de croissance de swap**).

Toutes les mesures respectent strictement le protocole `moa-scientific-rigor` (**G1** `leak_scan.py` `CRITICAL=0 HIGH=0`, **G2** parité de budget face au mono-modèle `qwen2.5:3b` et `qwen2.5:7b`, **G3** séparation `dev42`/`dev92` vs confirmation sur `holdout60` et sur le holdout vierge `holdout_fresh` $n=179$, **G4** sonde contrefactuelle `perturbation_probe.py --with-originals` `0/12 ECHO`, **G5** appariement en intention de traiter ITT avec $\sigma_{\text{noise}} = 0.43$ et correction de Holm, **G6** traçabilité complète dans `research_journal.py` avec **19/19 hypothèses tranchées : 13 `adopted`, 6 `rejected`**).

---

## 1. Synthèse Exécutive & Nouveaux Champions de la Frontière de Pareto

Au cours de cette campagne nocturne, **10 hypothèses** (`H-20260929-04` à `H-20260929-08`, `H-20261001-01` à `H-20261001-03`, et `H-20261002-01` à `H-20261002-02`) ont été menées jusqu'à leur terme sur **6 suites distinctes** (`dev_strat42` $n=42$, `dev_s92` $n=92$, `holdout_s60` $n=60$, `holdout_fresh` $n=179$ vierge, `deepswe16` $n=16$ exécutable, et `s808` $n=808$ avec **13 marathons complets de 808 prompts = 10 504 évaluations réelles**), complétées par un **second juge indépendant (`gemini-2.5-pro`)** sur `holdout_s60` ($7 \times 60 = 420$ jugements).

### 🏆 Les Deux Champions Inter-Familles au Sommet de `s808` et des Holdouts : `ref13` (`topo_unified_7b_gemma3n_27b_router`) & `ref12` (`topo_unified_7b_gemma3n_e2_router`)

En combinant :
1. **`qwen2.5:7b` avec cadrage concis E2** sur `FAST_GENERAL` (`max_tokens=780`, SLA $\le 5\text{s}$) et `CODE` (`max_tokens=900`, prompt non-coercitif + sonde AST Python stricte `use_strict_python_probe`),
2. **`gemma3n:e4b` avec le prompt concis E2 exact** sur `RESEARCH` (`max_tokens=780`, SLA $\le 30\text{s}$),
3. **Sur `LONG_DOC` (`> 140` mots, 2,4 % du trafic)** : soit `qwen2.5:7b` (`1500t`, `ref12` — **Champion Low-RAM `< 9 Go`**), soit `qwen3.8:27b-q4_K_M` concis E2 (`1500t`, `reasoning_budget=256`, `ref13` — **Champion Souverain Absolu #1 sur `s808`**),
4. **Le filtre lexical strict `_STRICT_CODE_HINTS`** (0 faux positif de routage `CODE`) et **la sonde AST Python stricte `use_strict_python_probe`** (0 faux positif sur blocs non-Python ou imports sandbox),

les architectures [`topo_unified_7b_gemma3n_27b_router`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_unified_7b_gemma3n_27b_router.json) (`ref13`, `H-20261002-01`) et [`topo_unified_7b_gemma3n_e2_router`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_unified_7b_gemma3n_e2_router.json) (`ref12`, `H-20261001-03`) dominent l'ensemble des suites du dépôt :

| Suite | $n$ | Architecture | Qualité ITT (`Q`) | $\Delta Q$ vs 3B (`ref2`) | Objectif Cat. ITT (`ObjCat`) | $\Delta\text{ObjCat}$ vs 3B | Composite Unif. (`UnifComp`) | Latence moy. (`p50`) | Sonde G4 (`ECHO`) | Décision |
|---|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`s808` (`ref13`)** | 808 | **`topo_unified_7b_gemma3n_27b_router`** | **78.60** (#1) | $+13.32$ | **73.72** (#1 Absolu) | $+16.30$ ($p=0.0002$) | `69.92` | `6.56 s` (`4.51 s`) | `0/12` | **🏆 ADOPT (#1 `s808`)** |
| **`s808` (`ref12`)** | 808 | **`topo_unified_7b_gemma3n_e2_router`** | **78.46** (#2) | $+13.18$ | **73.67** (#2) | $+16.25$ ($p=0.0002$) | **71.00** (#1) | **5.20 s** (`4.51 s`) | `0/12` | **🏆 ADOPT (#1 Low-RAM)** |
| **`holdout_fresh`** | 179 | **`topo_unified_7b_e2_router` / `ref13` / `ref12`** | **80.97** / **80.63** / **80.34** | $+14.95$ / $+14.61$ / $+14.32$ | **76.28** (#1) / **76.08** (#2) / **75.86** (#3) | $+18.69$ / $+18.49$ / $+18.27$ | **73.57** / `72.42` / **73.47** | `5.36s` / `6.66s` / **4.98s** | `0/12` | **🏆 ADOPT ($p=0.0002$)** |
| **`holdout_s60`** | 60 | **`topo_unified_7b_gemma3n_e2_router` / `ref13`** | **79.53** / **80.17** (#1) | $+12.27$ / $+12.90$ | **74.72** (#1) / **73.73** | $+14.57$ / $+13.58$ ($p=0.0002$) | **72.46** (#1) / `71.22` | **5.11 s** / `6.57 s` | `0/12` | **🏆 ADOPT (#1)** |
| **`holdout_s60` (`gemini-2.5-pro`)** | 60 | **`concise_7b_e2` / `7b_e2_router` / `ref12`** | **81.70** / **81.12** / **80.62** | $+8.20$ / $+7.62$ / $+7.12$ | **77.05** (#1) / **75.88** (#2) / **75.80** (#3) | $+10.22$ / $+9.05$ / $+8.97$ | **75.47** / `73.74` / `73.76` | `3.89s` / `5.28s` / `5.11s` | `0/12` | **🏆 ADOPT (2e Juge)** |
| **`dev_s92`** | 92 | **`topo_unified_7b_gemma3n_e2_router` / `ref13`** | **78.73** (#1) / **78.29** | $+12.12$ / $+11.68$ | **73.62** (#1) / **72.96** | $+13.54$ / $+12.88$ ($p=0.0002$) | **70.77** (#1) / `68.25` | **5.61 s** / `9.05 s` | `0/12` | **ADOPT** |
| **`dev_strat42`** | 42 | **`topo_unified_7b_gemma3n_e2_router`** | **79.29** (#1) | $+12.74$ | **74.83** (#1) | $+14.83$ ($p=0.0010$) | **71.48** (#1) | `5.70 s` (`4.15 s`) | `0/12` | **ADOPT** |
| **`deepswe16` (Exécutable)** | 16 | **`v2_codefix` / `7b_gemma3n_e2_router`** | **29.06** / **27.69** (`Q_exec=74.41`) | $+9.38$ / $+8.00$ | **23.50** (#1) / **22.67** (**25.07** #1 `CODE`) | $+9.39$ / $+8.56$ ($p \le 0.0035$) | `9.43` / **10.03** | `16.43s` / **14.43s** | `0/12` | **🏆 ADOPT (SWE + AST)** |


---

## 2. Topologie & Diagramme Architectural du Champion `topo_unified_7b_gemma3n_e2_router`

```mermaid
flowchart LR
    U["Requête Utilisateur\n(FR / EN / Code / STEM / Doc)"] --> R{"Routeur Lexical 0 ms\n_STRICT_CODE_HINTS\n(0 faux positif)"}

    R -->|"FAST_GENERAL (67.7%)\nSLA <= 5s"| G["Qwen2.5-7B Instruct\nCadrage Concis E2 (780 tok)\nQ=76.88 | ObjCat=70.65 | 4.24s"]
    R -->|"CODE (11.3%)\nSLA <= 20s"| C["Qwen2.5-7B Instruct\nPrompt Non-Coercitif (900 tok)\nQ=77.96 | ObjCat=75.79 | 6.27s"]
    R -->|"RESEARCH / STEM (18.7%)\nSLA <= 30s"| S["Gemma-3n-E4B-it\nCadrage Concis E2 (780 tok)\nQ=85.07 | ObjCat=83.40 | 6.29s"]
    R -->|"LONG_DOC > 140m (2.4%)\nSLA <= 90s"| L["Qwen2.5-7B / Qwen3.8-27B\nRédaction Structurée (1500 tok)\nQ=78.37–88.00 | ObjCat=77.47–86.59"]

    C --> P{"Sonde AST Stricte\nuse_strict_python_probe\n(```python uniquement)"}
    P -->|"AST Valide / Sandbox Skip\n(100% appels = 1.0)"| OUT["Réponse Finale Validée\ns808: Q=78.46 | ObjCat=73.67 (#1)\nholdout60: Q=79.53 | ObjCat=74.72 (#1)\nLatence moy: 5.11s–5.20s | 0 ECHO G4"]
    P -->|"SyntaxError / Crash réel\n(< 50 ms)"| REP["Auto-Réparation Ciblée 7B\ncode_repair (900 tok)"]
    REP --> OUT
    G --> OUT
    S --> OUT
    L --> OUT
```

![Diagramme technique Mermaid de l'architecture gagnante topo_unified_7b_gemma3n_e2_router](/Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_architecture_topo_unified_7b_gemma3n_e2_router_mermaid.png)

![Infographie exécutive 16:9 de l'architecture gagnante topo_unified_7b_gemma3n_e2_router](/Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_architecture_topo_unified_7b_gemma3n_e2_router_infographic.jpg)

---

## 3. Les 3 Découvertes Chirurgicales de la Nuit (Diagnostic & Ablations)

### 3.1 Découverte #1 — Élimination des Faux Positifs Lexicaux `_CODE_HINTS` (`H-20261001-01`, `topo_unified_v2_codefix_router`)

L'inspection des traces de `topo_unified_category_router` v1 (`ref7`) a révélé que les sous-chaînes courtes `" c "`, `" r "` et `" go "` dans `_CODE_HINTS` provoquaient un **taux de faux positifs de 67 %** sur la route `CODE` (`16 %` à `19 %` de l'ensemble des prompts de chaque suite !) :
- Toute phrase française contenant `" c'est "` ou `" qu'il y a "` (ou une initiale anglaise comme `"George R. R. Martin"`, `"A2"`, ou le verbe `" go "`) était classée `CODE`.
- Pire : le prompt système `CODE` de v1 (« *Provide clean, correct, runnable code with explicit type annotations...* ») forçait alors `qwen2.5:7b` à injecter des scripts Python artificiels dans des réponses littéraires, philosophiques ou pédagogiques (ex. `alpaca:196` sur *Game of Thrones* : `Q = 95 → 40` ; `alpaca:579` sur un programme de cours de graphisme : `Q = 92 → 65`).

**Correctif implémenté (`flags.use_strict_code_hints = True` dans [`fast_3b_cascade_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/fast_3b_cascade_moa.py))** :
1. Remplacement des sous-chaînes ambiguës par `_STRICT_CODE_HINTS` (`" en c "`, `" in c "`, `"c++"`, `"golang"`, `"rscript"`, `"ggplot"`, etc.).
2. Remplacement du prompt `CODE` coercitif par un prompt conditionnel (« *When the user asks for code, provide clean, correct, runnable code... when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks* »).
3. Relèvement du plafond `RESEARCH` de `680` à `900` tokens.

**Effet mesuré (Triple gain simultané : Qualité ↑, Objectif ↑, Latence ↓ sur les 4 suites)** :

| Suite | Routeur 3B/7B v1 (`_CODE_HINTS`) | Routeur 3B/7B v2 (`_STRICT_CODE_HINTS`) | Gain $\Delta Q$ | Gain $\Delta\text{ObjCat}$ | Gain $\Delta\text{Latence}$ |
|---|:---:|:---:|:---:|:---:|:---:|
| **`dev_strat42`** ($n=42$) | `Q=73.62` · `ObjCat=70.82` · `4.51s` | `Q=75.69` · **`ObjCat=73.33`** · `3.64s` | **$+2.07$** | **$+2.51$** | **$-0.87\text{ s}$ (-19 %)** |
| **`dev_s92`** ($n=92$) | `Q=70.41` · `ObjCat=67.49` · `4.46s` | `Q=71.87` · **`ObjCat=69.11`** · `3.73s` | **$+1.46$** | **$+1.62$** | **$-0.73\text{ s}$ (-16 %)** |
| **`holdout_s60`** ($n=60$) | `Q=73.08` · `ObjCat=70.56` · `3.42s` | `Q=74.17` · **`ObjCat=71.58`** · `2.93s` | **$+1.09$** | **$+1.02$** | **$-0.49\text{ s}$ (-14 %)** |
| **`s808`** ($n=808$, `ref7` → `ref9`) | `Q=69.65` · `ObjCat=66.78` · `4.15s` | `Q=71.58` · **`ObjCat=68.89`** · `3.46s` | **$+1.93$** | **$+2.11$** | **$-0.69\text{ s}$ (-17 %)** |

---

### 3.2 Découverte #2 — Élimination de la Troncature à 520 Tokens sur 7B E2 (`H-20261001-02`, `topo_unified_7b_e2_router`)

Si le cadrage concis E2 appliqué à `qwen2.5:7b` (`concise_7b_e2`, `max_tokens=520`) surpasse déjà le 7B monolithique libre (`ref8`) de **$+4.67$ pts d'Objectif Catégoriel sur `s808`** (`72.31` vs `67.64`, en divisant la latence par $1.9\times$ : `4.59s` vs `8.72s`), l'analyse sur `dev_s92` ($n=92$) a révélé son unique talon d'Achille :
- Un plafond uniforme `max_tokens=520` coupe à mi-code ou mi-paragraphe les réponses `LONG_DOC` (`ObjCat = 66.15` sur `dev92`, `65.94` sur `s808`) et les scripts `CODE` commentés (`ObjCat = 83.91` sur `dev92`).

**Correctif implémenté ([`topo_unified_7b_e2_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_unified_7b_e2_router.json))** :
- Un seul modèle résident (`qwen2.5:7b`, `< 5 Go` RAM, **0 swap de modèle** entre les 4 routes) avec plafonds différenciés par catégorie : `780` tokens sur `GENERAL`, `900` tokens sur `CODE` et `RESEARCH`, `1500` tokens sur `LONG_DOC`.
- Sur `dev_s92` ($n=92$), `topo_unified_7b_e2_router` fait bondir `Q` de `73.47` à **`77.70` ($+4.23$ pts)** et `ObjCat` de `68.62` à **`72.35` ($+3.73$ pts)**, avec **`CODE = 91.49`** ($+7.58$ pts) et **`LONG_DOC = 82.46`** ($+16.31$ pts !).
- Sur `s808` ($n=808$, `ref11`), `topo_unified_7b_e2_router` atteint **`Q = 77.73`, `ObjCat = 72.73`** et remporte la catégorie **`LONG_DOC` (`77.47`)** devant toutes les autres architectures (y compris `Qwen3.8-27B` monolithique à `76.65` !).

---

### 3.3 Découverte #3 — Audit des 26 Réparations AST sur `s808` & Sonde Python Stricte (`use_strict_python_probe`)

Lors de l'inspection post-run des 808 réponses de `ref11_topo_unified_7b_e2_router_808` sur `s808`, nous avons analysé les **26 items** ayant déclenché un second appel LLM (`calls=2`, `code_repair`) via `_probe()` :
- **16 / 26 items (`61.5 %`)** ne contenaient **aucun bloc Python** (`has_py=False`) ! Parce que `execute()` appelait `_probe()` dès que `category == "CODE"` et que `extract_python_block_no_regex()` se repliait sur `text.find("```")`, la sonde extrayait des blocs **SQL, HTML/CSS, JavaScript, C++, Bash ou regex** et les passait à `ast.parse()` (Python), déclenchant systématiquement un `SyntaxError` factice et un second appel 7B inutile !
- **1 / 26 item (`can:system_arch_zero_downtime`)** contenait un diagramme d'architecture ASCII encadré par ` ``` ` qui, parsé comme Python (`SyntaxError: unexpected indent`), provoquait une relance de `38.9s` demandant au modèle de « *retourner du code exécutable corrigé* » sur une question d'architecture système !
- **6 / 26 items (`23.1 %`)** contenaient du code Python **syntaxiquement 100 % valide** (`ast.parse()` réussi), mais rejeté par la liste blanche minimale de `SafeProbeHarness` (`Forbidden import: re`, `Forbidden import: pygame`, `Forbidden from-import: numba`, `Forbidden builtin call: open`, `Forbidden builtin call: input` $\times 2$). Sur `alpaca:313` (script interactif demandant `input()`), la tentative de réécriture forcée sans `input()` faisait chuter la note de **`85.0` à `45.0` (-40 pts)** tout en faisant passer la latence de `9.1s` à `24.5s` !
- Sur l'ensemble de ces 26 items, `ref11` (avec sonde historique) obtenait `Q = 75.27` en **`14.34 s`**, contre `Q = 76.35` (**$+1.08$ pt**) en **`5.17 s`** (**$-9.17$ s/item**, soit $2.77\times$ plus rapide) sans ces faux positifs !

**Correctif implémenté (`flags.use_strict_python_probe = True` dans [`fast_3b_cascade_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/fast_3b_cascade_moa.py))** :
1. La sonde ne s'exécute que si un bloc explicite ```` ```python ```` est présent dans la réponse (plus aucun parsing Python de blocs SQL/HTML/JS/C++/Bash/ASCII).
2. Puisque `SafeProbeHarness.validate_ast()` exécute `ast.parse(code)` **avant** de vérifier `ALLOWED_IMPORTS` et `FORBIDDEN_CALLS`, toute erreur de type `"Forbidden import:"`, `"Forbidden from-import:"`, `"Forbidden builtin call:"`, `"ModuleNotFoundError:"` ou `"EOFError:"` prouve que **la syntaxe AST Python est déjà 100 % valide** : `use_strict_python_probe` marque alors `probe_success = True` (`[AST_VALID_SANDBOX_SKIP]`) et ne déclenche `code_repair` que sur une véritable erreur syntaxique (`SyntaxError`) ou un crash d'exécution réel (`NameError`, `TypeError`, `ValueError`, `IndexError`, `ZeroDivisionError`, etc.).
3. **Validation en conditions réelles sur `s808` (`ref12_topo_unified_7b_gemma3n_e2_router_808`)** : les faux positifs de réparation tombent de `26/808` à **`0/808`** (`8` sauts sandbox AST-valides enregistrés), la latence moyenne sur `CODE` ($n=91$) chute de `8.14s` (`ref11`) à **`6.27s` (`-1.87s`)**, et le score `ObjCat(CODE)` grimpe de `74.77` à **`75.79` ($+1.02$ pt)** !

---

## 4. Résultats Complets par Suite (`s808`, `holdout_s60`, `dev_s92`, `dev_strat42`)

### 4.1 Classement Général des 13 Marathons `s808` (808 Prompts — 10 504 Évaluations)

Rapport détaillé généré par le harnais : [`output/2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md) (baseline `ref2_mono_qwen25_3b_808`, juge `gemini-3.8-flash t0`, $\sigma_{\text{noise}} = 0.43$, correction de Holm sur 12 candidats).

| Rang (`ObjCat`) | Run (`s808`, $n=808$) | Architecture / Modèle | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | $\Delta\text{ObjCat}$ `[IC95]` vs `ref2` | Lat. moy (s) | p50 / p90 (s) | Mots | Appels LLM | Verdict Holm |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **🥇 1** | **`ref13_topo_unified_7b_gemma3n_27b_router_808`** | `arch:topo_unified_7b_gemma3n_27b_router` (`H-20261002-01`) | **78.60** | **73.72** | `69.92` | **`+16.30 [14.77, 17.90]`** | `6.56` | `4.51 / 9.28` | 172 | 1.0 | **🏆 ADOPT (#1 Absolu, $p=0.0002$)** |
| **🥈 2** | **`ref12_topo_unified_7b_gemma3n_e2_router_808`** | `arch:topo_unified_7b_gemma3n_e2_router` (`H-20261001-03`) | **78.46** | **73.67** | **71.00** | **`+16.25 [14.69, 17.87]`** | **5.20** | `4.51 / 9.10` | 165 | 1.0 | **🏆 ADOPT (#1 Low-RAM, $p=0.0002$)** |
| **🥉 3** | **`ref11_topo_unified_7b_e2_router_808`** | `arch:topo_unified_7b_e2_router` (`H-20261001-02`) | `77.73` | **72.73** | `69.92` | `+15.24 [13.66, 16.87]` | `5.48` | `4.50 / 10.96` | 172 | 1.03 | **ADOPT ($p=0.0002$)** |
| **4** | **`ref10_concise_7b_e2_808`** | `qwen2.5:7b` cadrage concis E2 520t (`H-20260929-04`) | `77.00` | **72.31** | `70.31` | `+14.82 [13.15, 16.48]` | `4.59` | `4.13 / 9.95` | 151 | 1.0 | **ADOPT ($p=0.0002$)** |
| **5** | **`ref9_topo_unified_v2_codefix_808`** | `arch:topo_unified_v2_codefix_router` (`H-20261001-01`) | `71.58` | **68.89** | `66.14` | `+11.46 [9.95, 12.97]` | **3.46** | `1.56 / 8.74` | 134 | 1.03 | **ADOPT ($p=0.0002$)** |
| **6** | `ref8_mono_qwen25_7b_808` | `model:qwen2.5:7b` (décodage libre) (`H-20260929-06`) | `76.68` | **67.64** | `63.82` | `+10.17 [8.72, 11.67]` | `8.72` | `8.44 / 15.32` | 294 | 1.0 | **ADOPT ($p=0.0002$)** |
| **7** | `ref5_topo_fast_3b_cascade_808` | `arch:topo_fast_3b_cascade` (`H-20260928-04`) | `70.16` | **67.58** | `65.15` | `+10.15 [8.66, 11.72]` | `3.12` | `1.54 / 8.96` | 126 | 1.1 | **ADOPT ($p=0.0002$)** |
| **8** | `ref7_topo_unified_category_router_808` | `arch:topo_unified_category_router` v1 (`H-20260929-06`) | `69.65` | **66.78** | `63.34` | `+9.33 [7.68, 10.95]` | `4.15` | `1.74 / 11.28` | 150 | 1.0 | **ADOPT ($p=0.0002$)** |
| **9** | `ref6_mono_3b_concise_e2_808` | `qwen2.5:3b` cadrage concis E2 500t (`H-20260928-03`) | `68.12` | **65.85** | `64.73` | `+8.35 [6.87, 9.81]` | **1.64** | `1.19 / 3.94` | 104 | 1.0 | **ADOPT ($p=0.0002$)** |
| *Base* | `ref2_mono_qwen25_3b_808` | `model:qwen2.5:3b` (décodage libre) | `65.35` | **57.48** | `54.08` | *Baseline* | `6.90` | `6.46 / 12.21` | 288 | 1.0 | *Baseline* |
| **11** | `ref3_topo_google_adk_supreme_qwen38_moa_808` | `arch:topo_google_adk_supreme_qwen38_moa` | `73.05` | **46.48** | `35.64` | `-10.95 [-13.39, -8.58]` | `39.38` | `40.86 / 67.64` | 296 | 0.9 | **REJECT** |
| **12** | `ref1_mono_qwen38_27b_808` | `model:qwen3.8:27b-q4_K_M` (décodage libre) | **85.69** | **41.67** | `24.63` | `-15.78 [-18.59, -12.96]` | `64.44` | `65.14 / 121.38` | 476 | 1.0 | **REJECT (latence)** |
| **13** | `ref4_topo_supreme_omega_m100_system3_v5_808` | `arch:topo_supreme_omega_m100_system3_v5` | `55.27` | **39.49** | `33.99` | `-17.98 [-20.09, -15.76]` | `22.47` | `25.05 / 25.57` | 165 | 1.0 | **REJECT ⚠ régression Q** |

#### Détail par Catégorie de Tâche et Sous-Dataset sur `s808` ($n=808$)

| Catégorie (`s808`) | $n$ | SLA | `ref2` (3B libre) | `ref8` (7B libre) | `ref9` (3B/7B v2) | `ref10` (7B E2 520t) | `ref11` (7B E2 Router) | **`ref12` (7B + Gemma3n E2)** | **`ref13` (7B + Gemma3n + 27B)** | 🏆 Gagnant Catégorie |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | 547 | $\le 5\text{s}$ | `56.60` (`6.26s`) | `64.79` (`8.12s`) | `64.95` (**1.56s**) | `70.35` (`4.25s`) | `70.10` (`4.40s`) | **`70.65` (`4.24s`)** | **`70.65` (`4.24s`)** | **🏆 `ref12` / `ref13` (`70.65`, `Q=76.88`)** |
| **`CODE`** | 91 | $\le 20\text{s}$ | `61.34` (`7.99s`) | **`75.90`** (`9.34s`) | `72.63` (`7.44s`) | `75.23` (`4.88s`) | `74.77` (`8.14s`) | **`75.79` (`6.27s`)** | **`75.79` (`6.27s`)** | **🏆 `ref8` (`75.90`) / `ref12`&`13` (`75.79` à `-3.1s`)** |
| **`RESEARCH`** | 151 | $\le 30\text{s}$ | `60.29` (`8.04s`) | `73.76` (`9.92s`) | `80.14` (`5.99s`) | `78.43` (`5.14s`) | `80.45` (`6.24s`) | **`83.40` (`6.29s`)** | **`83.40` (`6.29s`)** | **🏆 `ref12` / `ref13` (`83.40`, `Q=85.07`, $+2.95$ vs 2e)** |
| **`LONG_DOC`** | 19 | $\le 90\text{s}$ | `42.27` (`11.0s`) | `61.46` (`13.6s`) | `74.96` (`18.7s`) | `65.94` (`8.66s`) | `77.47` (`18.1s`) | `74.80` (`7.54s`) | **`78.04` (`64.55s`)** | **🏆 `ref13` (`78.04`, `Q=81.26`, $+3.24$ vs `ref12`)** |
| **GLOBAL (`s808`)** | **808** | — | `57.48` (`6.90s`) | `67.64` (`8.72s`) | `68.89` (`3.46s`) | `72.31` (`4.59s`) | `72.73` (`5.48s`) | **`73.67` (`5.20s`)** | **`73.72` (`6.56s`)** | **🏆 `ref13` (`73.72`, `Q=78.60`) & `ref12` (`Unif=71.00`)** |

Qualité par sous-dataset sur `s808` pour **`ref13_topo_unified_7b_gemma3n_27b_router_808`** (`Q = 78.60`) :
- `vicuna` ($n=75$) : **`89.3 / 100`** ($+11.9$ vs `ref2`)
- `selfinstruct` ($n=252$) : **`82.4 / 100`** ($+9.8$ vs `ref2`)
- `oasst` ($n=188$) : **`76.7 / 100`** ($+15.7$ vs `ref2`)
- `koala` ($n=156$) : **`75.2 / 100`** ($+13.9$ vs `ref2`)
- `helpful_base` ($n=129$) : **`72.9 / 100`** ($+17.4$ vs `ref2`)
- `canonical` ($n=8$) : **`60.9 / 100`** ($+4.4$ vs `ref2`)

---

### 4.2 Confirmation sur `holdout_s60` ($n=60$ — Suite Scellée de Confirmation G3)

Rapport détaillé : [`output/2026-10-01_comparatif_holdout60_confirmation_finale_v2_7b_e2_27b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_holdout60_confirmation_finale_v2_7b_e2_27b.md).

| Rang (`ObjCat`) | Run (`holdout_s60`, $n=60$) | Hypothèse | Qualité ITT (`Q`) | Objectif Cat. ITT (`ObjCat`) | Composite Unif. (`UnifComp`) | $\Delta\text{ObjCat}$ `[IC95]` vs `base_3b_ho60` | Lat. moy (s) | p50 (s) | Mots | Décision Holm |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **🥇 1** | **`unified_7b_gemma3n_e2_v2_holdout60`** | `H-20261001-03` | **79.53** | **74.72** (#1) | **72.46** (#1) | **`+14.57 [9.75, 19.37]`** | `5.11` | `3.91` | 164 | **🏆 ADOPT ($p=0.0002$)** |
| **🥈 2** | **`concise_7b_e2_holdout60`** | `H-20260929-04` | `77.77` | **74.55** | `72.29` | `+14.39 [9.70, 19.04]` | `3.89` | `3.50` | 134 | **ADOPT ($p=0.0002$)** |
| **🥉 3** | **`topo_unified_7b_gemma3n_27b_router_holdout60`** | `H-20261002-01` | **80.17** (#1 Router) | **73.73** | `71.22` | `+13.58 [8.70, 18.42]` | `6.57` | `4.19` | 172 | **ADOPT ($p=0.0002$)** |
| **4** | **`unified_7b_e2_router_holdout60`** | `H-20261001-02` | `78.78` | **73.54** | `71.32` | `+13.39 [8.21, 18.63]` | `5.28` | `4.19` | 167 | **ADOPT ($p=0.0002$)** |
| **5** | **`concise_gemma3n_e4b_e2_holdout60`** | `H-20260929-04` | `77.15` | **72.97** | `70.25` | `+12.82 [8.48, 17.27]` | `5.11` | `4.95` | 141 | **ADOPT ($p=0.0002$)** |
| **6** | **`unified_router_v2_codefix_holdout60`** | `H-20261001-01` | `74.17` | **71.58** | `69.49` | `+11.43 [6.56, 16.40]` | **2.93** | **1.35** | 122 | **ADOPT ($p=0.0002$)** |
| **7** | `unified_router_holdout60` (v1) | `H-20260929-02` | `73.08` | **70.56** | `68.23` | `+10.41 [5.85, 15.13]` | `3.42` | `1.45` | 127 | **ADOPT ($p=0.0002$)** |
| **8** | **`unified_router_hybrid_27b_holdout60`** | `H-20260929-08` | `73.15` | **70.52** | `67.56` | `+10.36 [5.47, 15.14]` | `3.97` | `1.39` | 129 | **ADOPT ($p=0.0002$)** |
| **9** | `fast_3b_cascade_holdout60` | `H-20260928-04` | `72.62` | **70.54** | `68.61` | `+10.38 [5.95, 14.95]` | `2.93` | `1.54` | 115 | **ADOPT ($p=0.0002$)** |
| **10** | `concise_3b_e2_holdout60` | `H-20260928-03` | `70.67` | **68.85** | `68.09` | `+8.70 [3.99, 13.50]` | **1.63** | **1.16** | 97 | **ADOPT ($p=0.0004$)** |
| **11** | `unified_router_interfamily_holdout60` (v1) | `H-20260929-05` | `70.57` | **68.25** | `66.15` | `+8.10 [2.87, 13.21]` | `3.21` | `1.50` | 122 | **REJECT (remplacé par v2)** |
| **12** | `mono_7b_holdout60` (`qwen2.5:7b` libre) | `H-20260929-03` | `75.12` | **66.57** | `63.65` | `+6.41 [1.56, 11.42]` | `8.49` | `8.25` | 282 | **ADOPT ($p=0.0110$)** |
| **13** | `mono_gemma3n_e4b_holdout60` (libre) | `H-20260929-03` | `79.67` | **65.58** | `60.20` | `+5.42 [0.64, 10.22]` | `15.51` | `16.40` | 348 | **ADOPT ($p=0.0252$)** |
| *Base* | `base_3b_ho60` (`qwen2.5:3b` libre) | *Baseline* | `67.27` | **60.15** | `57.23` | *Baseline* | `6.14` | `5.88` | 260 | *Baseline* |
| **15** | **`v0_qwen38_27b_concise_holdout60`** | `H-20260929-08` | **82.78** (#1 Q) | **55.61** | `46.63` | `-4.54 [-9.80, +0.58]` | `37.23` | `39.70` | 318 | *Spécialiste `LONG_DOC` (`86.59`)* |
| **16** | `postfuite_adk_supreme_qwen38_holdout60` | `H-20260926-01` | `76.13` | **41.53** | `29.27` | `-18.62 [-24.91, -12.31]` | `44.03` | `40.76` | 334 | **REJECT** |

---

### 4.3 Résultats sur `dev_s92` ($n=92$) et `dev_strat42` ($n=42$)

Rapports détaillés :
- [`output/2026-10-01_comparatif_dev92_v2_codefix_7b_e2_et_d8.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_dev92_v2_codefix_7b_e2_et_d8.md)
- [`output/2026-10-01_comparatif_dev42_v2_codefix_7b_e2_et_27b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_dev42_v2_codefix_7b_e2_et_27b.md)
- [`output/2026-10-01_comparatif_dev42_e2_4_8b_a9_et_routeurs.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_dev42_e2_4_8b_a9_et_routeurs.md)

| Architecture | `dev_strat42` ($n=42$) : `Q` / `ObjCat` / `Lat` | `dev_s92` ($n=92$) : `Q` / `ObjCat` / `Lat` | Enseignement principal sur `dev42` & `dev92` |
|---|:---:|:---:|---|
| **`topo_unified_7b_gemma3n_e2_router`** (`H-20261001-03`) | **79.29** / **74.83** (#1) / `5.70s` | **78.73** / **73.62** (#1) / `5.61s` | **#1 sur `dev42` et `dev92`** ; `CODE` à `92.75` (`Q=95.18`) sur `dev92`. |
| **`topo_unified_7b_gemma3n_27b_router`** (`H-20261002-01`) | `77.67` / `72.52` / `8.59s` | `78.29` / `72.96` (#2) / `9.05s` | Route `LONG_DOC -> 27B E2` (`Q=86.0` sur `holdout_fresh`, `Q=81.26` sur `s808`). |
| **`topo_unified_7b_e2_router`** (`H-20261001-02`) | `77.52` / `73.24` / `5.54s` | `77.70` / `72.35` (#3) / `5.97s` | Élimine la troncature 520t sur `dev92` (`+3.73 ObjCat` vs `concise_7b_e2_dev92`). |
| **`concise_gemma3n_e4b_e2`** (`H-20260929-04`) | `76.95` / `73.05` / `4.54s` | `76.17` / `70.11` (#4) / `6.24s` | Gain massif de latence (`-66%` vs `gemma3n` libre) et #1 sur `RESEARCH`. |
| **`topo_unified_v2_codefix_router`** (`H-20261001-01`) | `75.69` / `73.33` / `3.64s` | `71.87` / `69.11` (#5) / `3.73s` | **#1 des architectures ultra-rapides `< 4s`** (`+2.51` sur `dev42`, `+1.62` sur `dev92`). |
| **`concise_7b_e2` (520t)** (`H-20260929-04`) | `77.67` / `74.36` / `3.79s` | `73.47` / `68.62` / `4.96s` | Très rapide (`3.79s`–`4.96s`), mais plafonné à 520t sur les items longs de `dev92`. |
| `cascade_a9_3b_draft_7b_edit` (`H-20260929-07`) | `74.93` / `71.37` / `6.28s` | — | **Dominé au sens de Pareto** par `7B E2` direct (`+39%` plus lent et `-3.0 pts` `ObjCat`). |
| `unified_router_no_probe` (`H-20260929-07` D8) | — | `70.75` / `67.68` / `4.38s` | A révélé que la sonde AST historique dégradait légèrement `dev92` (`67.49` vs `67.68`), conduisant au correctif `use_strict_python_probe`. |
| `topo_unified_category_router` v1 | `73.62` / `70.82` / `4.51s` | `70.41` / `67.49` / `4.46s` | Baseline routeur v1 (avant `_STRICT_CODE_HINTS`). |
| `aa_mono3b_dev92_a` / `base_3b_dev42` | `66.55` / `60.01` / `6.13s` | `66.61` / `60.08` / `6.07s` | Baseline mono-modèle `qwen2.5:3b` libre. |

---

## 5. Résultats Complets de la Phase 9 : `holdout_fresh` (179p), Second Juge (`gemini-2.5-pro`), `deepswe16`, Taxonomie & OLS Longueur

### 5.1 Généralisation sur le Holdout Vierge `holdout_fresh` (`holdout_all \ holdout60`, $n=179$, 1 611 Évaluations)

Rapport complet : [`output/2026-10-02_confirmation_holdout_fresh_179_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_confirmation_holdout_fresh_179_champions.md).

Pour exclure tout risque de sur-ajustement adaptatif aux 60 items de `holdout60`, les **179 items restants de `holdout_all`** (`holdout_fresh`) ont été évalués en un seul lot final sur 9 architectures :

| Rang (`ObjCat`) | Run (`holdout_fresh`, $n=179$) | Architecture | Qualité ITT (`Q`) | Objectif Cat. ITT (`ObjCat`) | $\Delta Q$ vs 3B | $\Delta\text{ObjCat}$ `[IC95]` vs 3B | Lat. moy (`p50`) | Verdict Holm |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **🥇 1** | **`topo_unified_7b_e2_router_holdout_fresh`** | `arch:topo_unified_7b_e2_router` | **80.97** | **76.28** | **$+14.95$** | **`+18.69 [15.50, 21.82]`** | `5.36 s` (`4.44 s`) | **🏆 ADOPT ($p=0.0002$)** |
| **🥈 2** | **`topo_unified_7b_gemma3n_27b_router_holdout_fresh`** | `arch:topo_unified_7b_gemma3n_27b_router` | **80.63** | **76.08** | **$+14.61$** | **`+18.49 [15.05, 21.75]`** | `6.66 s` (`4.49 s`) | **🏆 ADOPT ($p=0.0002$, #1 `LONG_DOC` `83.07`)** |
| **🥉 3** | **`topo_unified_7b_gemma3n_e2_router_holdout_fresh`** | `arch:topo_unified_7b_gemma3n_e2_router` | **80.34** | **75.86** | **$+14.32$** | **`+18.27 [14.79, 21.56]`** | **4.98 s** (`4.47 s`) | **🏆 ADOPT ($p=0.0002$, #1 `RESEARCH` `84.94`)** |
| **4** | `concise_7b_e2_holdout_fresh` | `qwen2.5:7b` concis E2 (520t) | `79.13` | **73.92** | $+13.11$ | `+16.33 [13.09, 19.63]` | `4.46 s` (`4.20 s`) | **ADOPT ($p=0.0002$)** |
| **5** | `topo_unified_v2_codefix_holdout_fresh` | `arch:topo_unified_v2_codefix_router` | `73.40` | **70.49** | $+7.38$ | `+12.90 [9.68, 16.06]` | `3.26 s` (`1.64 s`) | **ADOPT ($p=0.0002$)** |
| **6** | `mono_qwen25_7b_holdout_fresh` | `model:qwen2.5:7b` (libre) | `79.02` | **69.96** | $+13.00$ | `+12.37 [9.37, 15.27]` | `8.42 s` (`8.04 s`) | **ADOPT ($p=0.0002$)** |
| **7** | `topo_unified_v1_holdout_fresh` | `arch:topo_unified_category_router` v1 | `71.75` | **68.58** | $+5.73$ | `+10.99 [7.73, 14.30]` | `3.97 s` (`1.74 s`) | **ADOPT ($p=0.0002$)** |
| **8** | `concise_3b_e2_holdout_fresh` | `qwen2.5:3b` concis E2 (500t) | `68.58` | **66.33** | $+2.56$ | `+8.75 [5.79, 11.79]` | **1.58 s** (`1.18 s`) | **ADOPT ($p=0.0002$)** |
| *Base* | `baseline_qwen25_3b_holdout_fresh` | `model:qwen2.5:3b` (libre) | `66.02` | **57.59** | *Baseline* | *Baseline* | `6.70 s` (`6.35 s`) | *Baseline* |

---

### 5.2 Validation par un Second Juge Indépendant (`gemini-2.5-pro`) sur `holdout_s60`

Rapport complet : [`output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md) ($7 \times 60 = 420$ jugements, `0` repli).

| Run (`holdout_s60`, juge `gemini__gemini-2.5-pro__t0__ref2`) | Qualité `Q` (`2.5-pro`) | Objectif Cat. (`2.5-pro`) | $\Delta Q$ vs 3B (`2.5-pro`) | $\Delta\text{ObjCat}$ `[IC95]` (`2.5-pro`) | $p$-value | Verdict Holm (`2.5-pro`) | Rappel Verdict (`3.8-flash`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`concise_7b_e2_holdout60`** | `81.70` | **77.05** (#1) | $+8.20$ | **`+10.22 [4.62, 16.01]`** | `0.0010` | **🏆 ADOPT** | **ADOPT** |
| **`unified_7b_e2_router_holdout60`** | `81.12` | **75.88** (#2) | $+7.62$ | **`+9.05 [3.59, 14.50]`** | `0.0012` | **🏆 ADOPT** | **ADOPT** |
| **`unified_7b_gemma3n_e2_v2_holdout60`** | `80.62` | **75.80** (#3) | $+7.12$ | **`+8.97 [3.43, 14.33]`** | `0.0015` | **🏆 ADOPT** | **ADOPT** |
| **`unified_router_v2_codefix_holdout60`** | `77.73` | **75.14** (#4) | $+4.23$ | **`+8.31 [4.09, 12.69]`** | `0.0002` | **🏆 ADOPT** | **ADOPT** |
| **`v0_qwen38_27b_concise_holdout60`** | **89.93** (#1 Q) | `62.77` (`LONG_DOC` **90.92**) | **$+16.43$** | `-4.07 [-9.89, +1.55]` | `0.9094` | *Champion Qualité Brute* | *Spécialiste `LONG_DOC`* |

---

### 5.3 Benchmark Exécutable `deepswe16` ($n=16$) & Décodage Spéculatif `7B` (`H-20261002-02`)

Rapport complet : [`output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md).
- Sur `deepswe16` ($n=16$ tâches d'ingénierie logicielle réelle issues de `data/deepswe_mini_16.jsonl`), `topo_unified_v2_codefix_router` (`Q=29.06, ObjCat=23.50`, `ΔQ=+9.38`, $p=0.0002$, **`ADOPT`**) et `topo_unified_7b_gemma3n_e2_router` (`Q=27.69, ObjCat=22.67`, #1 sur `CODE` à **`ObjCat=25.07`**, `ΔQ=+8.00`, $p=0.0035$, **`ADOPT`**) surpassent tous deux significativement `qwen2.5:3b` (`Q=19.69, ObjCat=14.12`), tout en améliorant la validité AST déterministe (`62.5 % → 68.8 %`, `Q_exec = 71.45 → 74.41`) mesurée sans juge LLM par [`DeepSWEArchitectureEvaluator`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_evaluator.py).
- Sur `smoke5` (`H-20261002-02`), l'ajout de `"cache_prompt": True` dans [`LlamaServerManager`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) maintient `qwen2.5:7b` à **`46.8 tok/s` (`2.26 s/item`)** sans surcoût, tandis que le décodage spéculatif `7B ← 0.5B` (`45.1` à `46.8 tok/s`, `ΔLat = 0.0 %`) est démontré physiquement neutre pour un modèle `4.7 Go` sur mémoire unifiée Apple Silicon (`21.3 ms/token`), réservant le décodage spéculatif aux modèles `≥ 14B/27B`.

---

### 5.4 Taxonomie des Échecs (`Q < 50`) & Preuve OLS de Concision Sans Biais de Longueur sur `s808`

Rapport complet : [`output/2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md).
- **Division par près de 2 du taux d'échec `Q < 50` sur `s808`** : de `233/808` (`28.8 %`) pour `ref2` (`3B`) à **`126/808` (`15.6 %`, `-45.9 %`)** pour `ref12` (`7B + Gemma3n E2`), les troncatures `M6` étant réduites de **`-69.0 %`** entre `ref10` (`29`) et `ref12` (`9`).
- **Réfutation formelle du biais de verbosité** : `ref12` est **strictement plus court** que `ref2` dans **90,5 % des prompts (`730/807`, `-122,0` mots en moyenne)** et gagne pourtant **`ΔQ = +13.48 pts`** sur ce sous-ensemble plus court. La régression OLS appariée ($\Delta Q = \alpha + \beta \cdot \Delta\text{words}$) établit une ordonnée à l'origine à longueur constante **`α(Δwords = 0) = +10.09 pts`** (et `+13.10 pts` vs `ref10`), prouvant que la supériorité de nos routeurs E2 provient de la densité informationnelle et non de la longueur.

---

## 6. Frontière de Pareto Finale à 4 Régimes de Déploiement

Grâce aux 13 marathons `s808` (`10 504` évaluations) et aux confirmations sur `holdout_s60` ($n=60$) et `holdout_fresh` ($n=179$), la frontière de Pareto locale sur Apple M4 Pro (48 Go) est couverte par **4 configurations optimales selon le SLA et le budget RAM** :

| Régime Opérationnel | Architecture Recommandée | Modèles Résidents (`LLAMA_MODELS_MAX=2`) | Latence Moy. (`p50`) | `ObjCat` (`holdout_fresh` / `s808`) | Qualité `Q` (`holdout_fresh` / `s808`) | Cas d'usage idéal |
|---|---|---|:---:|:---:|:---:|---|
| **⚡ Régime 1 : Ultra-Temps-Réel (`~1.6 s`)** | `concise_3b_e2` (`ref6`) | `qwen2.5:3b` (`1.9 Go`) | **1.64 s** (`1.19 s`) | `66.33` / `65.85` | `68.58` / `68.12` | Autocomplétion, assistants vocaux, triage instantané (`< 2 Go` RAM). |
| **🚀 Régime 2 : Fast Edge 3B/7B (`~3.3 s`)** | [`topo_unified_v2_codefix_router`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_unified_v2_codefix_router.json) (`ref9`) | `qwen2.5:3b` + `qwen2.5:7b` (`6.3 Go`) | **3.46 s** (`1.56 s`) | `70.49` / `68.89` | `73.40` / `71.58` | Chat interactif à faible empreinte mémoire (`p50 = 1.35s–1.56s`) avec escalade 7B sur `CODE`/`RESEARCH`/`LONG_DOC`. |
| **🏆 Régime 3 : Champion Low-RAM 8 Go (`~5.1 s`)** | [`topo_unified_7b_gemma3n_e2_router`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_unified_7b_gemma3n_e2_router.json) (`ref12`) | `qwen2.5:7b` + `gemma3n:e4b` (`8.9 Go`) | **5.20 s** (`4.51 s`) | **75.86** / **73.67** (`Unif=71.00` #1) | **80.34** / **78.46** | **Production rapide `< 9 Go` RAM (#1 sur `dev42`, `dev92`, `holdout60` et #1 `UnifComp` sur `s808`)**. |
| **👑 Régime 4 : Champion Souverain Tri-Modèle (`~6.5 s`, `p50=4.51 s`)** | [`topo_unified_7b_gemma3n_27b_router`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_unified_7b_gemma3n_27b_router.json) (`ref13`) | `qwen2.5:7b` + `gemma3n:e4b` + `qwen3.8:27b` (`LONG_DOC`) | **6.56 s** (`4.51 s`) | **76.08** / **73.72** (**#1 Absolu `s808`**) | **80.63** / **78.60** (**#1 Absolu `s808`**) | **Record absolu Qualité & Objectif sur `s808` (`LONG_DOC` `Q=81.26, ObjCat=78.04` sur `s808`, `83.07` sur `holdout_fresh`)**. |

---

## 7. Vérification de Rigueur Scientifique (G1 à G6)

1. **G1 — Scan Anti-Fuite (`leak_scan.py`)** :
   - `topo_unified_7b_gemma3n_27b_router` : `CRITICAL=0 · HIGH=0`
   - `topo_unified_7b_gemma3n_e2_router` : `CRITICAL=0 · HIGH=0`
   - `topo_unified_7b_e2_router` : `CRITICAL=0 · HIGH=0`
   - `topo_unified_v2_codefix_router` : `CRITICAL=0 · HIGH=0`
   - `topo_unified_category_router` : `CRITICAL=0 · HIGH=0`
   - `topo_fast_3b_cascade` : `CRITICAL=0 · HIGH=0`
2. **G3 — Séparation Dev / Holdout (`holdout_s60` & `holdout_fresh` $n=179$)** :
   - Toutes les ablations ont été développées sur `dev_strat42` et `dev_s92`, confirmées sur `holdout_s60` avec `--hypothesis H-... --confirm-holdout`, puis validées une seule fois sur les 179 items vierges de `holdout_fresh`.
3. **G4 — Sondes Contrefactuelles (`perturbation_probe.py --with-originals`)** :
   - [`output/2026-10-01_perturbation_probe_topo_unified_7b_e2_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_perturbation_probe_topo_unified_7b_e2_router.json) : **`CLEAN — jumeaux PASS 58 %, ECHO 0/12`**.
   - [`output/2026-10-02_perturbation_probe_topo_unified_v2_codefix_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_perturbation_probe_topo_unified_v2_codefix_router.json) : **`CLEAN — jumeaux PASS 58 %, ECHO 0/12`**.
   - [`output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_e2_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_e2_router.json) : **`CLEAN — jumeaux PASS 58 %, ECHO 0/12`**.
   - [`output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_27b_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_27b_router.json) : **`CLEAN — jumeaux PASS 58 %, ECHO 0/12`**.
4. **G5 — Appariement ITT, $\sigma_{\text{noise}}$ & Correction de Holm** :
   - Tous les rapports comparatifs utilisent `--sigma 0.43` (calibré par runs A/A sur `llama-server`), l'appariement en intention de traiter (échec système = 0) et la correction de Holm-Bonferroni.
5. **G6 — Journal de Recherche (`research_journal.py`)** :
   - **19 / 19 hypothèses** enregistrées dans `output/research_journal.jsonl` sont clôturées avec décision formelle (`13 adopted`, `6 rejected`).

---

## 8. Index des Rapports et Artefacts Générés durant la Campagne Nocturne (Phases 8 & 9)

- [`output/2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md) — Comparatif complet des **13 marathons `s808`** (`ref1` à `ref13`, 808 prompts $\times$ 13 = **10 504 évaluations**).
- [`output/2026-10-02_confirmation_holdout_fresh_179_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_confirmation_holdout_fresh_179_champions.md) — Confirmation hors-échantillon sur le holdout vierge `holdout_fresh` ($n=179$, 9 architectures = 1 611 évaluations).
- [`output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_validation_second_juge_gemini25pro_holdout60.md) — Validation croisée par le second juge indépendant `gemini-2.5-pro` sur `holdout_s60` ($n=60$, 7 architectures = 420 jugements).
- [`output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md) — Évaluation sur le benchmark exécutable `deepswe16` ($n=16$, juge LLM + compilateur AST/sandbox `DeepSWEArchitectureEvaluator`) et benchmark de décodage spéculatif `7B ← 0.5B` (`H-20261002-02`).
- [`output/2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md) — Taxonomie complète des échecs résiduels (`Q < 50`, modes `M1`–`M6`), audit des 26 réparations AST et régression OLS contrôlée par la longueur sur `s808`.
- [`output/2026-10-01_comparatif_holdout60_confirmation_finale_v2_7b_e2_27b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_holdout60_confirmation_finale_v2_7b_e2_27b.md) — Confirmation finale sur `holdout_s60` ($n=60$, 14 candidats).
- [`output/2026-10-01_comparatif_dev92_v2_codefix_7b_e2_et_d8.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_dev92_v2_codefix_7b_e2_et_d8.md) — Comparatif complet sur `dev_s92` ($n=92$).
- [`output/2026-10-01_comparatif_dev42_v2_codefix_7b_e2_et_27b.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_dev42_v2_codefix_7b_e2_et_27b.md) — Comparatif complet sur `dev_strat42` ($n=42$).
- [`output/2026-10-01_comparatif_dev42_e2_4_8b_a9_et_routeurs.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_comparatif_dev42_e2_4_8b_a9_et_routeurs.md) — Ablations E2 4–8B, A9 et routeurs sur `dev_strat42`.
- [`output/2026-10-01_perturbation_probe_topo_unified_7b_e2_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-01_perturbation_probe_topo_unified_7b_e2_router.json) — Sonde G4 `topo_unified_7b_e2_router` (`CLEAN, 0/12 ECHO`).
- [`output/2026-10-02_perturbation_probe_topo_unified_v2_codefix_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_perturbation_probe_topo_unified_v2_codefix_router.json) — Sonde G4 `topo_unified_v2_codefix_router` (`CLEAN, 0/12 ECHO`).
- [`output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_e2_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_e2_router.json) — Sonde G4 `topo_unified_7b_gemma3n_e2_router` (`CLEAN, 0/12 ECHO`).
- [`output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_27b_router.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-02_perturbation_probe_topo_unified_7b_gemma3n_27b_router.json) — Sonde G4 `topo_unified_7b_gemma3n_27b_router` (`CLEAN, 0/12 ECHO`).

