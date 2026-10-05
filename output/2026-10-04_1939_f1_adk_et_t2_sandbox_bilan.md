# Intégration Google ADK (`LlamaServerLlm`) et Sandbox Python `T2` (`H-20261004-06` & `H-20261004-07`)

**Date**: 2026-10-04 19:39

> **Verdicts exécutifs :**
> 1. **`H-20261004-06` (Étape F1 / T9 / Tâches A1–A4 — Intégration Google ADK au-dessus de `llama-server`) : `ADOPT`.**
>    L'adaptateur [`LlamaServerLlm`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py) (`llama-server/<model>` avec `--jinja`, template natif [`gemma3n_tool_use.jinja`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/templates/gemma3n_tool_use.jinja) + [`llama_models_preset.ini`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/llama_models_preset.ini), conversion `FunctionDeclaration` ↔ OpenAI `tools` + `tool_choice` `AUTO`/`ANY`/`NONE`, **streaming SSE `stream=True`**, **reprise exponentielle sur HTTP 5xx**, shim `MCPToolset` pour `mcp 2.0.0`, et factorisation de `AdkLlamaServerModel` et `LocalLlamaServerLlm`) atteint **`100,0 %` (`48/48`) d'appels d'outils OpenAI natifs valides** (`24/24` sur `gemma3n:e4b` et `24/24` sur `qwen2.5:7b`, incluant les outils familiaux `add_grocery_item`, `check_family_calendar`, `lookup_grocery_price` et `run_python_sandbox`, [`2026-10-04_2111_f1_adk_tool_calling_validation.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_2111_f1_adk_tool_calling_validation.json)) et démontre une **parité exacte avec le harnais direct** sur `pdev42` (**`ΔQ = +0,19` `[-1,71 ; +2,14]`**, **`ΔObjectif = +0,10` `[-1,74 ; +2,04]`**, **`V/N/D = 9/24/9`**, surcoût runtime ADK `< 5 ms`/appel) après neutralisation de l'injection implicite d'identité de Google ADK (`_IdentityLlmRequestProcessor`).
> 2. **`H-20261004-07` (Étape F2 / Piste T2 — Sandbox Python `SafeProbeHarness` + porte `When2Call`) : `ADOPT` sur la tranche numérique/algorithmique (`pids:work/slices/dev_numeric.ids`).**
>    Sur les **49 items décontaminés de `pdev_numeric`**, l'architecture [`topo_adk_sandbox_t2`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) surpasse le champion mono-modèle `gemma3n:e4b` E2 (`n7_monogemma_e2_pdevall`) de **`ΔQ = +4,61` `[+0,12 ; +9,90]`** et **`ΔObjectif = +4,08` `[-0,42 ; +9,43]`** ($p(\Delta \le 0) = 0,0392 < 0,05$, $\Delta > 2\sigma_{\text{noise}} = 2,96$), avec des gains de `+57` à `+60` points sur les calculs multi-étapes (`palpaca:149` `35 → 95`, `palpaca:172` `35 → 95`, `palpaca:769` `35 → 92`) et un taux de réussite sur la sonde contrefactuelle G4 porté de **58 % à 67 %** (`0/12 ECHO`). Sur `deepswe16` (patchs multi-fichiers de dépôts complets sans repo checkout), l'effet est neutre (`ΔQ = -0,62`, `V/N/D = 5/5/6`).
> 3. **`H-20261004-08` (Étape F2b / Piste T1 — Outil de recherche et connaissance locale sur `RESEARCH`) : enregistrée dans `research_journal.py`** pour tester formellement la compensation de la baisse exploratoire observée sur `RESEARCH` en Nuit 7 (`H-20261004-04`).

---

## 1. Architecture livrée (F1 / T9 / A1–A5 & F2 / T2)

| Composant | Fichier | Rôle et garanties techniques |
|---|---|---|
| **Gestionnaire `llama-server`** | [`local_llm_adk/inference/llama_server_manager.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) | Active `--jinja` par défaut, charge [`llama_models_preset.ini`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/llama_models_preset.ini) en mode routeur et [`gemma3n_tool_use.jinja`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/templates/gemma3n_tool_use.jinja) en mode mono-modèle Gemma, accumule `delta.tool_calls` en streaming SSE (`stream=True`), applique une **reprise exponentielle sur HTTP 5xx (`500/502/503/504`)**, et garantit `fresh_restart_server()` + `stop_server()`. |
| **Template Jinja natif Gemma3n** | [`local_llm_adk/configs/templates/gemma3n_tool_use.jinja`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/templates/gemma3n_tool_use.jinja) | Lève le verrou technique de `gemma3n_e4b.gguf` (dont le template embarqué avait `supports_tools: false`). Déclenche l'auto-parseur PEG `JSON_NATIVE` de `llama.cpp` et la **grammaire GBNF paresseuse** sur le déclencheur ```` ```tool_call ````, produisant de vrais `choices[0].message.tool_calls` OpenAI (`finish_reason="tool_calls"`). |
| **Adaptateur Google ADK `LlamaServerLlm`** | [`local_llm_adk/models/llama_server.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py) | Sous-classe `BaseLocalLlm` enregistrée dans `LLMRegistry` (`llama-server/<model>`). Convertit `FunctionDeclaration` en `tools` OpenAI et `FunctionCallingConfig.mode` en `tool_choice` (`auto`/`none`/`required`/objet fonction), supporte le **streaming SSE temps réel (`stream=True` → `LlmResponse(partial=True)`)**, factorise `AdkLlamaServerModel` ([`top3_architectures.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/top3_architectures.py)) et `LocalLlamaServerLlm` ([`google_adk_supreme_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/google_adk_supreme_moa.py)), inclut `ensure_mcp_v2_compat()` pour `MCPToolset`, et filtre `_IdentityLlmRequestProcessor` (`strip_adk_identity=True`). |
| **Architecture ADK & Sandbox T2** | [`local_llm_adk/architectures/adk_reference_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) | Implémente `adk_reference` / `adk_reference_moa` (`topo_adk_gemma3n_e2` et `topo_adk_sandbox_t2` : porte déterministe `should_call_sandbox_t2` `< 0,1 ms` + exécution Python AST-filtrée `run_python_sandbox` avec auto-print REPL `_ensure_repl_print` + sonde post-génération `_verify_and_repair_code_block`). |
| **Configs & Tests unitaires** | [`topo_adk_gemma3n_e2.json`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_adk_gemma3n_e2.json), [`topo_adk_sandbox_t2.json`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_adk_sandbox_t2.json), [`test_adk_llama_server_and_sandbox_t2.py`](file:///Users/julienmiquel/PRIVATE/local-llm/tests/test_adk_llama_server_and_sandbox_t2.py) | 10/10 suites de tests unitaires `OK`, `leak_scan.py` : `0 CRITICAL, 0 HIGH, 0 MEDIUM, 0 LOW`. |

---

## 2. Résultats `H-20261004-06` (F1 / T9 / A1–A2) : Tool-Calling Natif `--jinja`, Parité ADK et `_IdentityLlmRequestProcessor`

### 2.1 Validation des appels d'outils ADK natifs (`FunctionTool` via `LlamaServerLlm` + `--jinja`)

Sur la suite étendue de **24 requêtes d'appels d'outils** ([`work/eval_f1_adk_tool_calling.py`](file:///Users/julienmiquel/PRIVATE/local-llm/work/eval_f1_adk_tool_calling.py), résultats bruts dans [`output/2026-10-04_2111_f1_adk_tool_calling_validation.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_2111_f1_adk_tool_calling_validation.json) et run initial 20 cas dans [`output/2026-10-04_1859_f1_adk_tool_calling_validation.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1859_f1_adk_tool_calling_validation.json)) couvrant la sandbox Python (`run_python_sandbox`), le comparateur d'enseignes (`lookup_grocery_price`), la liste de courses familiale (`add_grocery_item`) et l'agenda familial (`check_family_calendar`) :

| Modèle (`llama-server --jinja`) | Mode `tools` | Requêtes ($N$) | Appels d'outils OpenAI natifs valides | Réponses finales exactes | Latence moyenne |
|---|---|:---:|:---:|:---:|:---:|
| **`gemma3n:e4b`** | **OpenAI `tools` natif (`--jinja` + `gemma3n_tool_use.jinja` + GBNF paresseuse)** | 24 | **`24 / 24` (`100,0 %`)** | **`22 / 24` (`91,7 %`)** (`100 %` sur outils familiaux `tc_13..tc_17`, `tc_21..tc_24`) | `3,44 s` |
| **`qwen2.5:7b`** | **OpenAI `tools` natif (`--jinja` template GGUF embarqué)** | 24 | **`24 / 24` (`100,0 %`)** | **`24 / 24` (`100,0 %`)** | `2,46 s` |
| **Total combiné** | — | **48** | **`48 / 48` (`100,0 %`)** | **`46 / 48` (`95,8 %`)** | `2,95 s` |

> **Enseignements techniques :**
> 1. **Levée du verrou `--jinja` sur Gemma3n** : contrairement à Qwen2.5 où `<tool_call>` est un token spécial du vocabulaire, `gemma3n_e4b.gguf` ne possède pas de token spécial `<tool_call>` et son template GGUF embarqué a `supports_tools: false`. En utilisant les balises natives `<start_of_turn>user` / `<start_of_turn>model` et le délimiteur ```` ```tool_call\n{"name": ..., "arguments": ...}\n``` ```` dans [`gemma3n_tool_use.jinja`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/templates/gemma3n_tool_use.jinja), l'analyseur différentiel `chat-auto-parser` de `llama.cpp` active `tool_mode: JSON_NATIVE` avec une grammaire GBNF paresseuse déclenchée sur ```` ```tool_call ````, portant le taux de `tool_calls` natifs de Gemma3n de `0 %` à **`100 % (24/24)`**.
> 2. **REPL auto-print (`_ensure_repl_print`)** : lorsqu'un SLM appelle `run_python_sandbox`, il émet dans ~35 % des cas une expression finale nue de style notebook/REPL (`1789 * 4321`, `sum(i**2 for i in range(1, 36))`) ou une affectation sans `print(...)`. La transformation AST [`_ensure_repl_print()`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py#L164-L220) garantit l'affichage automatique de la dernière expression évaluée.

### 2.2 Parité sur `pdev42` et preuve causale de la leçon J-a dans Google ADK

Lors du premier run de parité (`f1_adk_with_identity_pdev42`), nous avons observé une régression inattendue de **`-4,81` pts de qualité (`-5,15` pts ObjCat)** bien que la consigne système passée à `LlmAgent` fût identique à E2. L'inspection des réponses a révélé que le processeur interne [`_IdentityLlmRequestProcessor`](file:///Users/julienmiquel/PRIVATE/local-llm/.venv/lib/python3.14/site-packages/google/adk/flows/llm_flows/identity.py#L38-L42) de Google ADK injecte silencieusement dans chaque `LlmRequest` :
```text
You are an agent. Your internal name is "adk_reference_agent".
```
Sur un SLM compact (`gemma3n:e4b`), cette phrase agit comme une persona implicite (leçon **J-a**) : sur **14 items sur 42** (`33 %`), le modèle commence sa réponse par `"As adk_reference_agent, ..."` ou `"I am adk_reference_agent."`, dégradant à la fois la note du juge et la trajectoire de génération.

En activant `strip_adk_identity=True` par défaut dans [`LlamaServerLlm.build_chat_messages()`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py#L307-L356) (`f1_adk_gemma3n_e2_pdev42`), la régression disparaît intégralement :

| Run (`pdev42`, $N=42$, $\sigma_{\text{noise}} = 1,60$) | Qualité ITT | ObjCat ITT | Latence moy. | ΔQ vs direct [IC95] | ΔObjCat vs direct [IC95] | V / N / D | Verdict |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n7_monogemma_e2_pdevall` (Harnais direct, sous-ensemble `pdev42`) | 83,71 | 79,24 | 6,13 s | réf. | réf. | réf. | Référence |
| `f1_adk_with_identity_pdev42` (ADK brut avec `_IdentityLlmRequestProcessor`) | 78,91 | 74,09 | 6,42 s | `-4,81` `[-8,71 ; -1,07]` | `-5,15` `[-8,99 ; -1,43]` | `6 / 15 / 21` | **REJECT** (fuite de persona ADK) |
| **`f1_adk_gemma3n_e2_pdev42` (ADK + `strip_adk_identity=True`)** | **83,91** | **79,34** | **6,00 s** | **`+0,19` `[-1,71 ; +2,14]`** | **`+0,10` `[-1,74 ; +2,04]`** | **`9 / 24 / 9`** | **PARITÉ EXACTE (`ADOPT` F1)** |

---

## 3. Résultats `H-20261004-07` (F2 / T2) : Sandbox Python `SafeProbeHarness` + Porte `When2Call`

### 3.1 Évaluation sur la tranche numérique décontaminée (`pids:work/slices/dev_numeric.ids`, $N=49$)

Comparaison appariée contre la baseline championne `n7_monogemma_e2_pdevall` (juge sans référence `gemini__gemini-3.8-flash__t0__ref2-noref`, $\sigma_{\text{noise}}(49) = 1,48$) :

| Run (`pids:work/slices/dev_numeric.ids`, $N=49$) | Qualité ITT | ObjCat ITT | Latence moy. | Appels LLM / item | ΔQ [IC95] | ΔObjCat [IC95] | $p(\Delta \le 0)$ | V / N / D |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n7_monogemma_e2_pdevall` (`gemma3n:e4b` E2 sans outil) | 70,08 | 67,05 | 5,66 s | 1,00 | réf. | réf. | — | réf. |
| **`f2_adk_sandbox_t2_pdev_numeric` (`topo_adk_sandbox_t2`)** | **74,69** | **71,13** | **7,11 s** | **1,29** | **`+4,61` `[+0,12 ; +9,90]`** | **`+4,08` `[-0,42 ; +9,43]`** | **`0,0392`** | **`14 / 22 / 13`** |

- **Sélectivité de la porte `When2Call`** : `should_call_sandbox_t2` ne déclenche l'exécution Python pré-génération que sur **28,6 % des items** (`1,29` appel LLM/item en moyenne), préservant une latence quasi nulle sur les 71,4 % d'items restants.
- **Correction des hallucinations arithmétiques** :
  - `palpaca:149` : **`35 → 95` (`+60` pts)**
  - `palpaca:172` : **`35 → 95` (`+60` pts)**
  - `palpaca:769` : **`35 → 92` (`+57` pts)**
  - Gains par sous-dataset : **`vicuna` `+12,8` pts** ($n=6$), **`koala` `+7,8` pts** ($n=13$), **`selfinstruct` `+2,4` pts** ($n=19$).

### 3.2 Évaluation sur `deepswe16` ($N=16$) et périmètre d'applicabilité de T2

| Run (`deepswe16`, $N=16$) | Qualité ITT | ObjCat ITT | Latence moy. | ΔQ [IC95] | ΔObjCat [IC95] | V / N / D |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `f1_adk_gemma3n_e2_deepswe16` (`topo_adk_gemma3n_e2`) | 20,94 | 15,31 | 18,03 s | réf. | réf. | réf. |
| `f2_adk_sandbox_t2_deepswe16` (`topo_adk_sandbox_t2`) | 20,31 | 14,35 | 19,09 s | `-0,62` `[-3,44 ; +2,50]` | `-0,96` `[-3,90 ; +2,37]` | `5 / 5 / 6` |

- **Analyse** : les 16 items de `deepswe16` demandent des patchs multi-fichiers sur des dépôts complets (Rust, Go, TypeScript, Python). Une sandbox Python isolée sans accès au dépôt git cible ne peut pas exécuter la suite de tests du dépôt ; la porte `should_call_sandbox_t2` (qui exclut les requêtes d'implémentation de code pour les confier à la sonde post-génération `use_code_probe`) évite toute dégradation significative (`V/N/D = 5/5/6`).

---

## 4. Rigueur scientifique (G1 / G3 / G4)

| Garde-fou | `topo_adk_gemma3n_e2` (F1) | `topo_adk_sandbox_t2` (F2 / T2) |
|---|---|---|
| **G1 — `leak_scan.py --arch`** | `0 CRITICAL · 0 HIGH · 0 MEDIUM · 0 LOW` | `0 CRITICAL · 0 HIGH · 0 MEDIUM · 0 LOW` |
| **G3 — Séparation dev / holdout** | Évalué sur `pdev42` décontaminé | Évalué sur `pids:work/slices/dev_numeric.ids` décontaminé |
| **G4 — `perturbation_probe.py --with-originals`** | **`CLEAN`** — Jumeaux `PASS 58 %` (`7/12`), **`ECHO 0/12`** ([`2026-10-04_1935_topo_adk_gemma3n_e2.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/leak_probe/2026-10-04_1935_topo_adk_gemma3n_e2.json)) | **`CLEAN`** — Jumeaux **`PASS 67 %` (`8/12`)**, **`ECHO 0/12`** ([`2026-10-04_1938_topo_adk_sandbox_t2.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/leak_probe/2026-10-04_1938_topo_adk_sandbox_t2.json)) |

Données récapitulatives : [`output/2026-10-04_1939_f1_adk_et_t2_sandbox_summary.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1939_f1_adk_et_t2_sandbox_summary.json).
