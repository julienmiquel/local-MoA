---
name: moa-architecture-builder
description: |
  Conception et implémentation rapide d'une nouvelle architecture Mixture-of-Agents (MoA) locale dans local-llm :
  scaffold automatique (module + config JSON + enregistrement registry vérifié), gabarit piloté par config avec ablation
  inline (`variant`), catalogue des briques réutilisables (routeur, SafeProbeHarness, JTMS/Blackboard, réflexion ADK,
  Condorcet/Nitzan-Paroush), modèles réellement disponibles et pièges connus du code existant.

  Utiliser ce skill dès qu'il faut :
    1. Créer une nouvelle topologie MoA (routeur → proposeurs → vérification → agrégateur) ou une variante d'une existante.
    2. Transformer une idée Co-Scientist / une hypothèse du journal en code exécutable et benchmarkable.
    3. Choisir les modèles SLM d'un essaim (qwen2.5 0.5b/3b, llama3.2 1b, smollm2 1.7b, deepseek-r1 1.5b, qwen3.8 27b…).
    4. Brancher une archi dans `registry.py` / `get_architecture()` ou comprendre pourquoi elle tombe sur DeclarativeMoAEngine.
license: Apache-2.0
metadata:
  version: v1.0
  author: Antigravity AI
---

# 🏗️ MoA Architecture Builder

## 1. Créer une architecture (≈ 1 minute)

```bash
.venv/bin/python .agents/skills/moa-architecture-builder/scripts/scaffold_architecture.py \
  --tag topo_<nom> --class-name <Nom>MoA --title "<description courte>" --hypothesis H-YYYYMMDD-NN --register
```

Crée `local_llm_adk/architectures/<nom>_moa.py` + `configs/topo_<nom>.json`, patche `registry.py` (import + entrée
`ARCHITECTURE_CLASS_MAP`) et vérifie `get_architecture("topo_<nom>")` — restauration automatique de `registry.py` en cas d'échec.
Variante de config seule d'une archi existante : `--tag topo_<nom>_v2 --from-config topo_<source>`.

Le gabarit ([architecture_template.py.tmpl](file:///Users/julienmiquel/PRIVATE/local-llm/.agents/skills/moa-architecture-builder/templates/architecture_template.py.tmpl), [config_template.json.tmpl](file:///Users/julienmiquel/PRIVATE/local-llm/.agents/skills/moa-architecture-builder/templates/config_template.json.tmpl)) fournit :
- Tier 0 routage lexical (0 ms) → Tier 1 routeur SLM optionnel (`flags.use_slm_router`) → catégories `CODE` / `REASONING` / `GENERAL`.
- Proposeurs par catégorie (liste JSON), fast-path mono-appel si un seul proposeur, sonde `SafeProbeHarness` sur la branche CODE (`flags.use_probe`), agrégateur.
- Détection du faux texte de repli backend, `metadata` riche : `routed_category`, `models_used`, `llm_calls`, `backend_fallbacks`, `traces` par étape.
- **Ablation sans fichier** : `execute(prompt, variant={...})` fusionne récursivement dans la config → `moa_bench.py run --arch-kwargs '{"variant": {...}}'`.

Puis immédiatement : `preflight.py --arch topo_<nom>` → `moa_bench.py run --arch topo_<nom> --suite smoke5` (skill `moa-bench-harness`).

## 2. Contrat d'une architecture (à respecter si on écrit à la main)

- Hériter de `BaseArchitecture` ([base_architecture.py](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/base_architecture.py)) ; `__init__(self, config_path=None, **kwargs)` — le registry instancie toujours `Cls(config_path=...)` (chemin **ou dict**).
- Surcharger `execute(self, prompt: str = "", context=None, **kwargs) -> ArchitectureOutput` (signature qui absorbe toutes les conventions d'appel de `OllamaMixtureOfAgents.execute_moa` et du harnais).
- Retourner `ArchitectureOutput(architecture_tag=..., synthesized_text=..., final_text=..., latency_seconds=..., proposals=..., metadata={...})`.
- Appels LLM : `query_local_ollama(model, prompt, system_prompt="", temp=0.2, max_tokens=400)` → **llama-server** (port 8088, pas Ollama malgré le nom). Clés : `response` (nettoyée des `<think>`), `reasoning_trace`, `wall_time_s`, `tps`, `eval_count`, `backend_fallback`.
- Toujours `sanitize_thinking_output()` sur deepseek-r1 / qwen3.x ; tester `backend_fallback` (sinon un serveur KO produit un texte factice de 0,05 s).
- Chaque clé de `ARCHITECTURE_CLASS_MAP` doit avoir un `configs/<clé>.json`, **ou** être déclarée dans `ARCHITECTURE_ALIASES` (alias court → tag canonique ; résolu avant le fuzzy match, ignoré par `load_all_architectures()`). Vérifié par `tests/test_registry_aliases_and_titan.py`.
- Gabarits de prompt en JSON : s'ils contiennent des accolades littérales (exemples `{"tool": …}`), ne pas utiliser `str.format` — substituer seulement les variables connues (cf. `_fill_template` dans `titan_extreme_moa_engine.py`).
- Nouvelles archis dans `local_llm_adk/architectures/` — **jamais** dans `_version/v1/` (release figée, vendorisée).

### Règles anti-fuite (skill `moa-scientific-rigor` §3 — vérifiées par `leak_scan.py`, bloquant dans `preflight --arch`)

- `execute()` ne prend **aucun** paramètre portant la réponse attendue (`required_facts`, `expected_*`, `reference`, `gold*`, id d'item connu) ; ne pas recopier le motif `missed_final` → prompt de raffinement des familles elastic/titan/…
- Aucun contenu dérivé d'un item évalué dans le code : ni valeur numérique de réponse, ni phrase d'énoncé en `if "…" in prompt`, ni plan/few-shot copié d'un canonique ou d'Alpaca.
- Routage à catégories génériques définies a priori ; les outils (calculatrice, sandbox) reçoivent des paramètres **extraits de l'énoncé**, jamais codés pour un problème connu (constantes physiques publiques autorisées).
- Pas de retouche conditionnelle de la sortie (ajout de mots/sections selon des mots-clés attendus), pas d'auto-score constant, repli backend marqué `backend_fallback=True`.
- Faux positif légitime : annoter la ligne `# leak-scan: ok <raison>` (relu par un humain). Tester l'absence de récitation : `perturbation_probe.py --arch <tag> --dry-run` puis en réel.

## 3. Modèles réellement disponibles (llama-server router, `models/gguf/`)

| Nom à utiliser | Params | Rôle éprouvé | Remarque |
|---|---|---|---|
| `qwen2.5:0.5b` | 0.5B | routeur / classifieur (max_tokens 8, T=0) | ~0,4 Go |
| `llama3.2:1b` | 1.2B | formatage / synthèse courte | |
| `deepseek-r1:1.5b` | 1.5B | raisonnement CoT, audit | émet `<think>` — nettoyer ; bavard |
| `smollm2:1.7b` | 1.7B | factuel court | hallucinations sur listes (Broadway) |
| `qwen2.5:3b` | 3B | généraliste / agrégateur SLM par défaut | cible de toutes les substitutions |
| `qwen3.6:35b-a3b-q4_K_M` | 35B MoE (3B actifs) | rapide (41 tok/s) | qualité 68.6 vs 91.7 pour 27B dense |
| `qwen3.8:27b-q4_K_M` | 27B dense | juge/agrégateur local de qualité | 12 tok/s, 15,8 Go ; `--reasoning-budget 512` + `max_tokens ≥ 3072` sinon la pensée mange la réponse |

⚠️ `gemma3n:latest`, `gemma3n`, `gemma` → **servis par qwen2.5_3b** ; `qwen2.5-coder:1.5b`, `llama3.2:3b` et tout nom inconnu → qwen2.5_3b. Un « essaim hétérogène » déclaré avec ces noms est en réalité homogène : vérifier avec `preflight.py --arch`.

## 4. Briques réutilisables

Voir [building_blocks.md](file:///Users/julienmiquel/PRIVATE/local-llm/.agents/skills/moa-architecture-builder/references/building_blocks.md) (signatures exactes, fichiers, lignes) : routeurs Cosci-12/SLM, `SafeProbeHarness` (version subprocess de `top3_architectures.py`), `AdkSandboxCodeCalculator`, `AdkReflectionEngine` (NONE/LOW/MEDIUM/HIGH), `DisjunctiveJTMS` + `EpistemicBlackboard`, `CondorcetJuryAggregator` / `NitzanParoushWeighter`, `MinoritySentinel`, `DeclarativeMoAEngine` (archi 100 % JSON).

## 5. Principes de conception validés par les mesures du dépôt

1. **Le routage paie, l'empilement non** : les gains mesurés viennent du routage (fast-path sur requêtes simples) et de la vérification déterministe (Tier-0 SWE router + SafeProbe : +18,7 composite DeepSWE), pas du nombre de passes.
2. **Vérifier plutôt que voter** (asymétrie P≠NP) : sonde exécutable / calcul sandbox / contrôle de mots-clés numériques > juge LLM local (corrélé au générateur).
3. **Chaque appel coûte ~0,8 pt/s de composite** : un appel qwen2.5:3b de 5 s doit rapporter > 4 pts de qualité.
4. **Le fast-path est aussi là où naissent les hallucinations** : garder un garde-fou (longueur mini, vérif numérique) sur la route rapide.
5. **Limiter la pensée** : > 600 mots de `<think>` corrèlent avec les échecs ; 100–250 mots = meilleurs scores.
6. **Toujours comparer au meilleur membre seul** (`moa_bench.py run --model qwen2.5:3b`).
