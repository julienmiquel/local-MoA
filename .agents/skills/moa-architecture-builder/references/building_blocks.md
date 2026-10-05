# 🧱 Catalogue des briques réutilisables (local_llm_adk)

Numéros de ligne relevés le 2026-09-26 (peuvent dériver : chercher le symbole). Chemins relatifs à `local_llm_adk/`.

## Appels modèles

| Symbole | Fichier | Signature / notes |
|---|---|---|
| `query_local_ollama` (alias `query_local_llm`) | `architectures/base_architecture.py` L246 | `(model, prompt, system_prompt="", temp=0.2, max_tokens=400, stream=False, on_chunk=None) -> dict`. Route vers llama-server (sauf modèles « diffusion »). |
| `query_llama_server` | `inference/llama_server_manager.py` L232 | `(model, prompt="", system_prompt="", temp, max_tokens, stream, on_chunk, host, port, tools=None, messages=None)`. OpenAI `/v1/chat/completions`, 3 essais, timeout 360 s. Retour : `response`, `reasoning_trace` (peut être une liste), `eval_count`, `backend_fallback`, `tool_calls` (non-stream). |
| `LlamaServerManager.ensure_server_running()` | idem L132 | Démarre `llama-server --models-dir models/gguf -ngl 99 -c 8192 -np 1 -fa on -ctk/-ctv q8_0 --models-max 4 --reasoning-budget 512`. Port `$LLAMA_SERVER_PORT` (8088). |
| `MODEL_ID_MAP`, `resolve_model_id` | idem L29 / L88 | Nom → GGUF. Tout inconnu → `qwen2.5_3b`. |
| `sanitize_thinking_output(text)` | `base_architecture.py` L146 | → `{clean_text, reasoning_trace, has_thinking}` (retire `<think>`/`<thought>`). |
| `clean_model_verbiage`, `safe_format(tpl, **kw)` | `base_architecture.py` L187 / L230 | `safe_format` remplace `{clé}` sans casser les autres accolades. |
| `AdkLlamaServerModel(BaseLlm)`, `run_adk_agent_once(agent, prompt, app_name) -> str` | `architectures/top3_architectures.py` L62 / L120 | Pont Google ADK ↔ llama-server ; à n'utiliser que si des outils ADK sont nécessaires (pattern async + `asyncio.gather`). |

## Routage

| Symbole | Fichier | Notes |
|---|---|---|
| `Cosci12SupremeCategoryHybridMoA.classify_intent_semantic(prompt) -> (cat, conf)` | `architectures/cosci_12_supreme_category_hybrid_moa.py` L114 | Prédicats lexicaux (0 regex), 6 catégories : FAST_FACTUAL, CODE_AST_INVARIANT, NON_MONOTONIC_LOGIC, SYSTEM_ARCHITECTURE, POLICY_RECONCILIATION, DEEP_COMPLEX_SYNTHESIS. Meilleur score de la matrice historique (97,67 sur 6 canoniques). |
| `TopoSLMNanoSwarmMoA.route_intent(prompt)` | `architectures/topo_slm_nano_swarm_tri_tier_moa.py` L63 | Mots-clés puis qwen0.5b (8 tokens). (bug KeyError `thinking_text` L178 corrigé le 2026-09-26 ; la clé de `sanitize_thinking_output` est `reasoning_trace`). |
| `FrugalCascadeRouter`, `AmdahlLatencyCalculator` | `collective_agents/routing.py` L42 / L145 | Cascade par coût, calcul du gain de parallélisme. |

## Vérification déterministe (asymétrie génération / vérification)

| Symbole | Fichier | Notes |
|---|---|---|
| `SafeProbeHarness.execute_python_probe(code, timeout_seconds=2.5) -> ProbeExecutionResult(success, output, error, latency_ms)` | `architectures/top3_architectures.py` L291/L349 | **Version à préférer** : allow-list AST + sous-processus `python -I` avec vrai timeout. |
| `extract_python_block_no_regex(text)` | idem L268 | Extrait le 1er bloc ```python. |
| `AdkSandboxCodeCalculator.generate_and_execute_async(problem)` / `get_sandbox_code_calculator()` | idem L437 / L607 | Le LLM écrit le code de calcul → exécution → auto-réparation. Idéal pour les questions numériques (ISS, géostationnaire). |
| `grounding.SafeProbeHarness.execute_python_probe(code, timeout_seconds=2.0)` | `grounding/safe_probe_harness.py` L116 | ⚠ `exec` in-process, timeout non appliqué, champ `execution_time_s`. Éviter. |

## Mémoire épistémique / révision non-monotone

| Symbole | Fichier | Notes |
|---|---|---|
| `DisjunctiveJTMS` : `add_node(node_id, label, gate_type, dependencies, k_threshold, initial_status, initial_belief, metadata)`, `verify_node(id, evidence, confidence)`, `refute_node(id, reason)` (cascade), `get_verified_knowledge_core()` | `epistemic/jtms.py` L74–L315 | `GateType{AND, OR, K_OF_N, DIRECT}`, `EpistemicStatus`. |
| `EpistemicBlackboard(session_id)` : `add_goal`, `add_hypothesis(hypothesis_id, claim, parent_goal_id, gate_type, dependencies, initial_belief)`, `record_evidence(source_agent, content, evidence_type, verified, linked_node_id)`, `get_knowledge_core_context()` | `epistemic/blackboard.py` L98–L404 | `record_evidence` vérifie/réfute le nœud JTMS lié. |
| Triplets AGM (thèse → avenant → sonde) | `.agents/skills/moa-bench-harness/resources/canonical_suites.json` (`agm_triplets_3`) | Pour tester la rétraction (skill `moa-test-protocol` §3B). |

## Agrégation / consensus

| Symbole | Fichier | Notes |
|---|---|---|
| `CondorcetJuryAggregator`, `NitzanParoushWeighter` | `collective_agents/condorcet.py` L29 / L102 | Vote pondéré par log(p/(1−p)) ; utile seulement si les erreurs sont décorrélées (modèles réellement différents !). |
| `MinoritySentinel`, `PopularityTrapDetector` | `collective_agents/sentinel.py` L106 / L52 | Protège contre la majorité fausse. |
| `PairRanker`, `GenFuser`, `MoALayer` | `collective_agents/moa.py` | MoA « classique » (rank + fuse). |
| `AdkReflectionEngine.run_reflection_passes_async(level, prompt, pass1_text, blackboard, extra_evidence) -> (text, meta)` / `get_reflection_engine()` | `architectures/top3_architectures.py` L629 / L1047 | NONE (1 passe, ~8 s), LOW (2, ~16 s), MEDIUM (3, ~23 s, critique r1), HIGH (4, ~36 s, ParallelAgent + sonde). |

## Archi 100 % JSON (sans Python)

`engines/declarative_moa_engine.py` — `DeclarativeMoAEngine.execute` lit `config["layers"]` :
fast-path `tier_1_fast_path`, proposeurs `heterogeneous_proposers|proposers|cot_streams|dynamic_proposers`
(items `model`, `prompt_template` avec `{ctx}{prompt}{id}`, `temperature`, `max_tokens`, `accuracy_prior`),
raisonneur `lemma_prover|cot_generator|tier_3_deep_reasoner`, pondération `credibility_weighting`,
votant `dag_intermediate_voter|arbitrator|cot_unifier`, synthèse `master_synthesizer|synthesizer|final_synthesizer`
(`{weighted_draft}{proof}{p1}{p2}{p3}{ctx}{prompt}`), sentinelle `completeness_sentinel|sentinel_loop`.
Tout JSON non mappé dans `ARCHITECTURE_CLASS_MAP` est exécuté par ce moteur. Lister :
`from local_llm_adk.architectures.registry import list_available_moa_architectures` (`is_class_mapped=False`).

## À NE PAS copier

- Réponses ISS/géostationnaire codées en dur retirées le 2026-09-26 de `google_adk_supreme_moa.py` et `top3_architectures.py` : ne jamais réintroduire de branche `if "iss" in p_low ...` ni d'outil qui pré-résout un prompt du benchmark. `scientific_orbital_calculator` ne renvoie plus que des constantes de référence.
- `google_adk_slm_nano_swarm_moa.py` : `LlmAgent` construits mais non utilisés (appels directs) — décoratif.
- Classes `Cosci02/10/11` de `top3_architectures.py` : homonymes des classes enregistrées dans `cosci_XX_*.py`, API différente (`execute_async(prompt, extra_context) -> (text, blackboard, meta)`).
