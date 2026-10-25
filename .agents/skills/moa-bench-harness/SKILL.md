---
name: moa-bench-harness
description: |
  Harnais UNIQUE et reproductible pour mesurer une architecture MoA locale (ou un modèle seul) du dépôt local-llm :
  suites de prompts à identifiants stables, méteur de tokens réel, juge Gemini sans repli silencieux, reprise automatique,
  comparaison appariée avec IC95 % bootstrap, σ_noise et décision ADOPT/REJECT/INCONCLUSIVE, rapport Markdown indexé.

  Utiliser ce skill dès qu'il faut :
    1. Benchmarker / évaluer une architecture MoA (`--arch <tag>`) ou un modèle seul (`--model qwen2.5:3b`) sur AlpacaEval, les 8 défis canoniques ou le long-form.
    2. Comparer une variante à une baseline (hill climbing, ablation, A/B) et décider si le gain est réel.
    3. Re-juger d'anciens résultats avec un juge homogène, estimer la durée d'un run, reprendre un run interrompu.
    4. Vérifier l'environnement avant une expérience (llama-server, substitutions silencieuses de modèles, contention GPU).
  À préférer à l'écriture d'un nouveau script `run_benchmark_*.py` (70 % de code dupliqué dans les 80+ scripts existants).
license: Apache-2.0
metadata:
  version: v1.1
  author: Antigravity AI
---

# 🧪 MoA Bench Harness — mesurer vite, juste et comparable

Scripts (toujours via `.venv/bin/python`, depuis la racine du dépôt) :

| Script | Rôle |
|---|---|
| [preflight.py](../../../.agents/skills/moa-bench-harness/scripts/preflight.py) | Santé serveurs, résolution RÉELLE des modèles, contention, RAM, ADC, provenance (arbre git propre ?). `--arch TAG`, `--ping MODEL` |
| [moa_bench.py](../../../.agents/skills/moa-bench-harness/scripts/moa_bench.py) | `run` / `judge` / `summary` / `status` / `suites` |
| [compare_runs.py](../../../.agents/skills/moa-bench-harness/scripts/compare_runs.py) | Comparaison appariée, décision, rapport `.md` + JSON des données + réindexation, `--decide H-…` |
| [moa_lab.py](../../../.agents/skills/moa-bench-harness/scripts/moa_lab.py) | Bibliothèque (suites, `Target`, `Judge`, `composite()`, stats) importable depuis vos scripts |
| [provenance.py](../../../.agents/skills/moa-bench-harness/scripts/provenance.py) | Empreinte d'un run (git, diff, moteur, environnement) ; `--json`, `--no-version` |
| [holdout_policy.py](../../../.agents/skills/moa-bench-harness/scripts/holdout_policy.py) | Politique d'accès aux holdouts (ouvert / diagnostic / scellé), fonction pure `evaluate_access()` |
| [judge_cache.py](../../../.agents/skills/moa-bench-harness/scripts/judge_cache.py) | Mémoïsation des jugements (texte identique → note identique) ; `--dir` pour les statistiques |
| [report_lint.py](../../../.agents/skills/moa-bench-harness/scripts/report_lint.py) | Superlatifs et formulations promotionnelles d'un rapport ; `--strict`, `--json` |

## 1. Workflow standard (copier-coller)

```bash
H=.agents/skills/moa-bench-harness/scripts
R=.agents/skills/moa-scientific-rigor/scripts
.venv/bin/python $H/preflight.py --arch <tag>                         # 0. PRÉREQUIS BLOQUANT : santé serveurs, résolution RÉELLE des modèles (0 substitution), leak_scan (0 CRITICAL), RAM, SWAP et DISQUE LIBRE (≥ 30-50 Go)
.venv/bin/python $H/moa_bench.py run --arch <tag> --suite smoke5 --dry-run   # 1. instanciation + ETA
.venv/bin/python $H/moa_bench.py run --arch <tag> --suite smoke5 --judge keywords  # 2. sanity (< 5 min, sans cloud)
.venv/bin/python $H/moa_bench.py run --arch <baseline> --suite dev42 --run-id base_dev42      # 3. baseline
.venv/bin/python $H/moa_bench.py run --arch <baseline> --suite dev42 --run-id base_dev42_bis  #    2e run → σ_noise
.venv/bin/python $H/moa_bench.py run --arch <tag> --suite dev42 --run-id cand_dev42 --hypothesis H-...
.venv/bin/python $H/compare_runs.py --baseline base_dev42 --noise base_dev42_bis \
    --candidate cand_dev42 --report output/YYYY-MM-DD_HHMM_hc_<sujet>_dev42.md --title "<sujet>"   # → ADOPT (provisoire, dev)
# 4. Confirmation UNIQUE sur holdout scellé (accès journalisé dans output/research/holdout_access.jsonl).
#    Commiter d'abord : un arbre git propre est exigé (§3bis). Suites Alpaca d'origine : holdout60 / holdout120.
.venv/bin/python $H/moa_bench.py run --arch <baseline> --suite pholdout_v4_60 --run-id base_ph4 --hypothesis H-... --confirm-holdout
.venv/bin/python $H/moa_bench.py run --arch <tag> --suite pholdout_v4_60 --run-id cand_ph4 --hypothesis H-... --confirm-holdout
.venv/bin/python $H/compare_runs.py --baseline base_ph4 --noise base_dev42 --noise base_dev42_bis --candidate cand_ph4 \
    --report output/YYYY-MM-DD_HHMM_<sujet>_ph4.md --decide H-...      # décision journalisée (seule à faire foi)
.venv/bin/python $R/perturbation_probe.py --arch <tag> --with-originals   # aucun ECHO, écart d'overfit faible
```

- **Prérequis système & dimensionnement `LLAMA_MODELS_MAX` (règles et recommandations)** :
  - **Espace disque libre & Swap macOS** : `preflight.py` vérifie l'espace disque disponible sur `/` (`df -h`). Pour tout run de benchmark ou file d'attente nocturne, il est impératif de disposer d'**au moins 30 à 50 Go libres** sur le SSD. Sous macOS, la mémoire virtuelle alloue dynamiquement des fichiers de swap en cas de contention de la RAM unifiée ; si l'espace disque tombe sous 15 Go (`LOW swap space`), le noyau bloque les opérations I/O, le démon utilisateur `watchdogd` cesse de répondre pendant > 90 s et le processeur déclenche un **redémarrage forcé d'urgence par Kernel Panic matériel (Watchdog Reset)**.
  - **Configuration `LLAMA_MODELS_MAX` (Transparence totale de la valeur réelle)** :
    - Il est **parfaitement possible d'avoir `LLAMA_MODELS_MAX=8`** si la mémoire unifiée et l'espace disque du système le permettent (par exemple lors de l'exécution conjointe de plusieurs SLM 3B ou 7B qui cohabitent dans les 48 Go de RAM unifiée sans provoquer de swap excessif).
    - **Règle absolue d'intégrité** : la valeur réelle de `LLAMA_MODELS_MAX` doit **toujours être claire et explicite** dans les paramètres de ce que l'on souhaite tester, et systématiquement consignée dans `meta.json` (`meta["llama_models_max"]`). **On ne cache jamais la valeur réelle, et il n'y a jamais de fallback invisible.**
    - Si l'expérience implique un modèle dense lourd (ex. Qwen 3.8 27B consommant ~18-20 Go de VRAM) en combinaison avec d'autres modèles et que l'espace disque libre est restreint (< 40 Go), il est recommandé soit de libérer immédiatement l'espace disque au préalable, soit de dimensionner explicitement `LLAMA_MODELS_MAX=2` ou `3` afin que `llama-server` décharge automatiquement les modèles inactifs au lieu d'accumuler 26 fichiers de swap sur le disque.

- **σ_noise (bruit A/A)** : `--noise` est **répétable** et accepte des runs d'une autre suite que la décision.
  `compare_runs` calcule l'écart-type par item des différences A/A (`s_AA`, poolé sur toutes les paires ; la baseline
  entre dans le pool si sa cible est identique), un biais systématique (décalage moyen non expliqué par le hasard), puis
  `σ(n) = max(1, s_AA·√(2/π)/√n + biais)` pour chaque comparaison de n paires. Mesurer une fois sur `dev92` (3 runs,
  ≈ 40 min pour un 3B) suffit pour décider sur s808 : inutile de refaire 808 items. `--sigma X` impose une valeur
  (à justifier ; jamais d'ADOPT avec un σ imposé) ; `--candidate` est optionnel avec `--noise` (rapport de bruit seul). Mesurer à part pour un système
  lent / multi-étapes (bruit de latence plus grand). Tests : `.venv/bin/python -m unittest tests.test_compare_runs_noise`.
  ```bash
  $H/compare_runs.py --baseline aa_dev92_a --noise aa_dev92_b --noise aa_dev92_c --report output/sigma_noise_<cible>_dev92.md
  $H/compare_runs.py --baseline ref_s808 --noise aa_dev92_a --noise aa_dev92_b --noise aa_dev92_c --candidate cand_s808
  ```

- Ablation **sans nouveau fichier** (architectures générées par `moa-architecture-builder`) :
  `--arch-kwargs '{"variant": {"flags": {"use_probe": false}}}'`. Autres archis : tout kwarg d'`execute()` (ex. `{"reflection_level": "LOW"}`, `{"mutation_level": "M3"}`).
- Baseline mono-modèle obligatoire au moins une fois par famille d'architecture : `--model qwen2.5:3b` (un MoA qui ne bat pas son meilleur membre seul n'apporte rien).
- Run long en tâche de fond : `nohup .venv/bin/python $H/moa_bench.py run ... > work/<run>.log 2>&1 &` puis `moa_bench.py status`.
- Reprise : relancer la même commande avec le même `--run-id` (les ids déjà générés sont sautés ; `--retry-errors` régénère les échecs). Si le code a changé depuis le début du run, la reprise est refusée (`--allow-code-change` pour forcer, tracé).
- Re-juger / changer de juge sans régénérer : `moa_bench.py judge --run-id <id> [--judge-model ...] [--retry-fallbacks]`.

## 2. Suites (identifiants stables `alpaca:<i>`, `can:<id>`, `lf:<i>`)

`moa_bench.py suites` affiche les tailles. Escalade recommandée (coût ∝ n × latence) :

| Étape | Suite | n | Usage |
|---|---|---:|---|
| Sanity | `smoke5` | 5 | l'archi répond, pas de repli backend |
| Criblage | `dev42` | 42 | Alpaca stratifiés **partition dev** (sha256 salé `moa-holdout-v1`, 70 %), aucun canonique |
| Confirmation dev | `dev92` / `dev_all` | 92 / 566 | si `INCONCLUSIVE` ; hill climbing libre |
| Confirmation finale | `holdout60` / `holdout120` / `holdout_all` | 60 / 120 / 239 | **une seule fois par hypothèse**, `--hypothesis` + `--confirm-holdout` obligatoires, accès journalisé |
| Confirmation scellée | `pholdout_v4_60` / `pholdout_v4_all` | 60 / 100 | holdout **scellé** (sceau sha256 [holdout_v4_seal.json](../../../output/research/holdout_v4_seal.json), énoncés jamais lus par les concepteurs) : hypothèse présente dans le journal, `--confirm-holdout`, arbre git propre ; **un seul run** non diagnostic par (hypothèse, suite, cible). Même règle pour `complex_holdout10` |
| Holdouts contaminés | `pholdout_v2*`, `pholdout_v3*` (tranches comprises), `pids2:`, `pids3:` | | ⚠️ **contaminés** (réutilisés par plusieurs hypothèses et utilisés pour la conception le 2026-10-21, revue §3.2) : `--confirm-holdout` refusé, run possible seulement avec `--diagnostic-contaminated` (tracé `diagnostic=true`), jamais d'ADOPT |
| Validation large | `s808` | 808 | champion final uniquement ; contient des canoniques et des items dev → traitée comme **contaminée** par `compare_runs` (jamais d'ADOPT) : la preuve vient du holdout |
| Historique / diagnostic | `strat50`, `strat100`, `s408`, `canonical8`, `sample50` | | ⚠️ **contaminés** (canoniques + Alpaca vus pendant le développement) : `compare_runs` avertit et plafonne la décision à INCONCLUSIVE |
| Spécialisées | `longform3`, `longform5`, `ids:<fichier>` | | |

Les 8 prompts canoniques sont figés dans [canonical_suites.json](../../../.agents/skills/moa-bench-harness/resources/canonical_suites.json) (copie verbatim de `run_hill_climbing_rsi.py`) — ne pas les modifier. Pour vérifier qu'une archi raisonne au lieu de réciter, utiliser les jumeaux contrefactuels de `moa-scientific-rigor/scripts/perturbation_probe.py`.

## 3. Mesure : ce que le harnais garantit

- **Juge** : `--judge gemini` (défaut, `gemini-3.8-flash`, T=0.0, Vertex `global` via ADC). Référence étiquetée explicitement : réponse Alpaca = `REF_LABEL_BASELINE` (« modèle plus ancien, peut être fausse ») ; canoniques = uniquement les `discriminative_keywords()` **absents du prompt** (`REF_LABEL_KEYFACTS`, vérifier la justesse et non la simple mention). Le juge ne voit jamais le nom de l'architecture. Un échec du juge (y compris score manquant/non numérique, désormais levé par `GeminiJudge`, qui expose `judge_fallback`) est enregistré `judge_fallback=True` et **exclu** des scores. `--judge keywords` = rappel de mots-clés (bornes de mots), **uniquement** sanity hors cloud sur les canoniques (un texte incohérent bourré de mots-clés y obtient 100 alors que Gemini lui donne 0). Mémoïsation et double jugement : §3bis.
- **Signature de juge** (`gemini__<model>__t<temp>__ref2`) stockée par fichier : `compare_runs` **refuse** de comparer des signatures différentes (`--allow-judge-mismatch` pour forcer, à justifier dans le rapport). Les jugements antérieurs à `__ref2` doivent être rejugés.
- **Tokens** : `gen_tokens` = somme réelle des `eval_count` llama-server de tous les appels internes (exact avec `--workers 1`), `llm_calls`, `backend_fallbacks` (faux texte « Synthèse et raisonnement local (… » détecté et exclu).
- **Composite** : `moa_lab.composite(quality=, latency_s=, cost_units=)` = Q − 0.02·coût − 0.80·latence, coût = mots de sortie (défaut, comparable à l'historique) ou `--cost-basis tokens`.
- **Stockage** : `output/moa_runs/<run_id>/{meta.json, responses.jsonl, judgements__<sig>.jsonl}` (append-only, fsync, reprise par id). `meta.json` trace git SHA, cible, kwargs, suite, seed, hypothèse, usage par modèle, et un bloc `provenance` complet (§3bis). Chaque réponse porte `wall_latency_s` et `latency_source` (`declared` si l'architecture fournit `measured_sequential_latency_s`).
- **Décision** (`compare_runs.py`) : analyse **ITT par défaut** (un échec candidat — erreur, repli backend, timeout — compte `itt_quality=0`, pas d'exclusion flatteuse ; `--valid-only` = ancien comportement, à titre descriptif). ADOPT si ΔComposite > σ ET IC95 bas > 0 (p bootstrap corrigé **Holm** dès 2 candidats) ET σ **mesuré** par runs A/A (`--noise`) ET taux d'échec candidat ≤ baseline + 5 pts ET suite non contaminée ; REJECT si Δ ≤ 0 ; sinon INCONCLUSIVE → suite plus grande. σ non mesuré ou imposé → « INCONCLUSIVE (σ non mesuré) » / « INCONCLUSIVE (σ imposé) » ; suite contaminée → « INCONCLUSIVE (suite contaminée : diagnostic seulement) ». Sur `dev*` / `pdev*` : « ADOPT (provisoire, dev) » → confirmation holdout obligatoire. Alerte « régression de qualité » si ΔQ < −σ, section « Intégrité » (leak_scan des modules comparés ; `--no-integrity` pour la sauter).

## 3bis. Traçabilité et discipline (revue critique du 2026-10-24)

Correctifs des constats de la [revue critique](../../../output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md) (§3 et §5). Tests : `.venv/bin/python -m unittest discover -s tests -p 'test_harness_*.py'` (aucun modèle, aucun juge réel).

- **Provenance** : `moa_bench.py run` écrit `meta.json["provenance"]` : sha git, branche, tag, `git_dirty`, `diff_sha256` (diff + fichiers non suivis), sha256 des scripts du harnais, preset llama-server, moteur (binaire, sha256, version, options), variables `LLAMA_*` / `MOA_*`, processus llama-server actifs.
  - Arbre sale → **run refusé**. `--allow-dirty` l'autorise et sauvegarde dans le run `code_diff.patch` (applicable par `git apply` sur le commit) et `untracked_files.txt`. En `--dry-run` : simple avertissement.
  - Reprise d'un run dont le code a changé (sha git ou `diff_sha256`) → refusée ; `--allow-code-change` l'autorise et l'inscrit dans `provenance_history` (`code_change`). Un changement de moteur ou d'environnement est tracé sans bloquer.
  - Les fichiers écrits par le harnais et les rapports (`NEUTRAL_GLOBS` : `output/moa_runs/`, `output/judge_cache/`, `output/research/*.jsonl`, rapports datés, traces) ne rendent pas l'arbre sale.
  - `provenance.py --json` affiche l'empreinte courante. `MOA_PROVENANCE_NO_VERSION=1` saute la sonde `--version` des binaires. `llama-server-rs` n'est **jamais** lancé avec `--version` (il ignore l'option et démarre un serveur) : sa version est lue dans `rust_llama_server/Cargo.toml`.
  - `compare_runs` liste dans « Ce qui n'est pas prouvé » les runs à provenance non vérifiable (méta antérieure au 2026-10-24, arbre sale, code modifié en cours de run).
- **Holdouts** : `holdout_policy.evaluate_access()` décide de chaque accès. Chaque accès est journalisé dans `output/research/holdout_access.jsonl` (`run_id`, `target_key`, `mode`, `diagnostic`, `sealed`, `resume`, `git_sha`, `diff_sha256`, `git_dirty`).
  - Contaminés (`pholdout_v2*`, `pholdout_v3*`, `pids2:`, `pids3:`) : `--confirm-holdout` refusé, `--diagnostic-contaminated` obligatoire.
  - Scellés (`pholdout_v4_60`, `pholdout_v4_all`, `complex_holdout10`) : `--hypothesis H-…` **présente dans le journal** (`MOA_RESEARCH_JOURNAL` respecté), `--confirm-holdout`, arbre propre sans `--allow-dirty`. Un seul run non diagnostic par (hypothèse, suite, cible) ; cible = nom + `arch_kwargs` (+ max_tokens / temperature pour `--model`), donc une ablation compte comme une autre cible. Relancer le même `--run-id` est une reprise. Le chargeur vérifie le sceau sha256 sur les octets lus.
  - Les énoncés scellés ne sont **jamais** lus ni affichés par les concepteurs : pas d'inspection item par item des réponses ni des échecs sur v4.
  - Autres `holdout*` : règle historique (une confirmation par hypothèse, `--hypothesis` + `--confirm-holdout`).
- **Juge** (kind `gemini` seulement ; keywords / family_bench / swebench sont déterministes) :
  - Mémoïsation active par défaut dans `moa_bench` : clé sha256 (signature, id, énoncé, réponse), la première note écrite fait foi. Fichier `output/judge_cache/<signature>.jsonl` (`MOA_JUDGE_CACHE_DIR` pour un autre dossier). Les jugements en échec ne sont jamais mis en cache. `--no-judge-cache` désactive ; `judge_cache.py --dir output/judge_cache` donne les statistiques.
  - `--double-judge [--dj-band 15]` (sur `run` et `judge`) : 2e appel frais pour les refus et les cas limites (|note − 70| ≤ bande), note finale = moyenne des deux. Signature suffixée `__dj` (`__dj<bande>` si bande ≠ 15), donc non comparable à une signature simple. Échec du 2e appel → `judge_fallback` (item exclu).
- **Décisions** : `compare_runs.py … --decide H-… [--decide-candidate RUN] [--journal PATH]` écrit la décision dans le journal de recherche avec ses champs calculés (suite, n, ΔQ/ΔObjectif + IC, ΔLat, p, p_Holm, σ et sa source, signature du juge, contamination, runs, sha256 du JSON). Seules ces décisions font foi (skill `moa-research-loop`).
- **Rapports** (`compare_runs.py --report`) :
  - Le rapport commence par « ## Synthèse (1 page) » : verdict, IC, σ et sa source, puis « Ce qui n'est pas prouvé », généré depuis les données (σ, contamination, partition dev, provenance, latences déclarées, n < 60, leak_scan).
  - Toutes les tables sont rendues depuis UN dict de données, écrit en JSON à côté du rapport (même nom, `.json`) : une table ne peut plus diverger de son JSON.
  - `report_lint.py` signale les superlatifs (« drastique », « record », « Tier S », 🏆…). C'est un avertissement dans `compare_runs`, bloquant avec `report_lint.py --strict output/<rapport>.md`. Placer les citations verbatim entre `<!-- report-lint: off -->` et `<!-- report-lint: on -->`.

## 4. Règles d'intégrité (non négociables)

Détail, taxonomie des fuites F1–F10 et gates G1–G6 : skill [`moa-scientific-rigor`](../../../.agents/skills/moa-scientific-rigor/SKILL.md).

1. **Cold only** : aucun cache/shard/baseline recopiée sur les prompts de test (le mode WARM des rapports RSI mesure de la mémorisation : 0,0004 s, composite 98,8). Le cache du juge (§3bis) ne mémorise que des notes, jamais des réponses.
2. **Aucune réponse ni donnée de référence dans le système testé** : ni réponse codée en dur, ni `required_facts`/`expected_*`/référence Alpaca/gold DeepSWE passés à l'architecture, ni routage calé sur la formulation exacte d'un prompt de benchmark. Contrôle automatique : `leak_scan.py --arch <tag>` (intégré à `preflight --arch`, CRITICAL bloquant) + `perturbation_probe.py` (jumeaux contrefactuels). Les fuites ISS/géostationnaire ont été retirées le 2026-09-26 ; les scores canoniques antérieurs ne sont pas des références valides.
3. **Contention** : si `preflight` liste un benchmark/llama-server actif, les latences ne sont pas comparables → attendre, ou documenter dans `--notes`. Ne jamais tuer un run d'autrui.
4. **Workers** : `LlamaServerManager` démarre llama-server avec `-np 1` → `--workers 1` (plus de workers = file d'attente comptée comme latence).
5. **Modèles et backend** (règle utilisateur du 2026-09-28) : **l'exécution passe exclusivement par llama-server** (llama.cpp Metal, `MOA_BACKEND=llama-server`, défaut du code et du harnais).
   - **Ollama ne sert qu'à télécharger des modèles**, jamais à les servir.
   - Procédure d'ajout d'un modèle :
     1. `brew services start ollama`, puis `ollama pull <nom>` ;
     2. lien `models/gguf/<nom_avec_underscore>.gguf` → blob `~/.ollama/models/blobs/sha256-…` (lire le digest dans `~/.ollama/models/manifests/registry.ollama.ai/library/<modèle>/<tag>`, couche `application/vnd.ollama.image.model`) ;
     3. entrée dans `MODEL_ID_MAP` (`llama_server_manager.py`) ;
     4. test de chargement : `llama.cpp/build/bin/llama-simple -m <gguf> -n 16 -ngl 99 "Hello"` ;
     5. `brew services stop ollama`.
   - Certains blobs Ollama ne sont pas chargeables par llama.cpp (ex. gemma3n : `per_layer_token_embd` 262400 ≠ 262144). Il faut alors télécharger directement le GGUF depuis Hugging Face (`curl -L -C - https://huggingface.co/<repo>/resolve/main/<fichier>.gguf`) et vérifier le sha256 (en-tête `x-linked-etag`). Cas traité le 2026-09-28 : `models/gguf/gemma3n_e4b.gguf` (unsloth/gemma-3n-E4B-it-GGUF Q4_K_M) ; le blob Ollama a été supprimé.
   - Chaque réponse porte `backend` et `model_resolution`.
   - `moa_bench.py run` est **strict par défaut** :
     - `MOA_STRICT_MODELS=1` : `ModelUnavailableError` si le modèle n'a pas de GGUF natif ;
     - `MOA_STRICT_LAYERS=1` : erreur si une config déclarative contient des couches ignorées par `DeclarativeMoAEngine` ou est dégénérée.
   - `--allow-substitution` tolère les substitutions (tracé dans `meta.json`).
   - `--backend auto` rétablit l'ancien routage Ollama → llama-server, **uniquement pour reproduire un run historique**. ref2 (B0), ref4 et le fast-path 3B de ref3 avaient été servis par Ollama : `llm_calls = 0` dans leurs réponses, latences non comparables à llama-server.
   - `preflight --arch` affiche la résolution llama-server et les couches réellement exécutées.
6. **Rapports** : générés par `compare_runs.py --report output/YYYY-MM-DD_HHMM_<nom>.md` (en-tête `**Date**: YYYY-MM-DD HH:MM` compris par l'indexeur) ; il écrit le JSON des données à côté (même nom), lance `build_rapport_index.py` et vérifie l'indexation (règle AGENTS.md). Pas de conclusion rédigée à la main contredisant les chiffres, pas de superlatifs (`report_lint.py`, §3bis). **Nom de fichier : toujours `YYYY-MM-DD_HHMM_<sujet>.md` (et `YYYY-MM-DD_HHMM_<sujet>.json` pour tout JSON de résultats écrit hors de `output/moa_runs/<run_id>/`)** — si `--report` n'a pas ce préfixe, `compare_runs.py` le préfixe avec la date du jour (message `ℹ Nom de rapport préfixé…`).
7. **Ollama : téléchargement seulement, puis arrêt immédiat** (règle utilisateur, 2026-09-28).
   - Le démon Ollama ne doit **jamais** servir un modèle ni rester à tourner à vide. Il garde des modèles en mémoire unifiée (gemma3n 7,8 GB…) et fait gonfler le swap, qui a déjà rempli le disque (swap 19,7 GB, 1 GB libre le 2026-09-28).
   - Démarrage : `brew services start ollama`, uniquement le temps d'un `ollama pull`.
   - Arrêt dès la fin, y compris en cas d'échec : `ollama ps` puis `ollama stop <modèle>` s'il en a chargé un, puis `brew services stop ollama`. Un simple `kill` ne suffit pas : launchd le relancerait.
   - Vérification : aucun processus `ollama` et `curl -s -m 2 http://127.0.0.1:11434/api/tags` échoue.
   - `preflight.py` signale ⚠️ tout démon Ollama actif.
   - Exception unique : ne pas l'arrêter si un **autre** agent est en train de télécharger (`pgrep -fl "ollama (pull|serve)"`, règle 3).
   - Scripts et files (`work/*_queue.py`) : ne jamais démarrer Ollama pour exécuter ; tout téléchargement doit être suivi d'un arrêt dans un bloc `finally`.

8. **Transparence des paramètres réels & Prérequis système (`LLAMA_MODELS_MAX`, Swap, Disque)** (règle 2026-09-30).
   - **Transparence absolue & Zéro fallback invisible** : Les paramètres d'exécution (`LLAMA_MODELS_MAX`, `MOA_BACKEND`, ports, options d'ablation) doivent toujours refléter la valeur réelle testée. Aucun paramètre ne doit être masqué et aucun repli silencieux vers une configuration par défaut ne doit avoir lieu. Chaque run consigne la valeur réelle dans `meta.json` (`llama_models_max`).
   - **Capacité système pour `LLAMA_MODELS_MAX`** :
     - `LLAMA_MODELS_MAX=8` est tout à fait possible et valide pour les architectures composées de modèles légers à moyens (SLM 3B, 7B, Gemma 3n E4B) tant que la RAM unifiée (48 Go) et le disque le permettent.
     - En revanche, en présence de modèles denses volumineux (ex. Qwen 3.8 27B, ~20 Go VRAM), la charge combinée peut saturer la mémoire physique et déclencher un swap intensif (26 swapfiles observés). Si le disque n'a pas assez d'espace libre (< 25-30 Go), le swap se bloque (`LOW swap space`), gelant `watchdogd` et provoquant un Kernel Panic matériel Apple Silicon (Watchdog timeout à 91 s).
   - **Vérification prérequis obligatoire (`preflight.py`)** :
     - Tout run doit être précédé de `preflight.py`. Il bloque si le disque libre est < 15 Go et alerte si < 40 Go.
     - L'expérimentateur doit libérer de l'espace disque (maintenir ≥ 40-50 Go libres) ou dimensionner explicitement `LLAMA_MODELS_MAX` à 2 ou 3 avant de lancer une longue file impliquant un modèle lourd.

## 5. Budget temps (M4 Pro 48 Go, mesures du dépôt)

| Cible | Latence typique / prompt | strat50 | s408 |
|---|---|---|---|
| SLM seul (qwen2.5:3b) | 3–8 s | ~5 min | ~40 min |
| MoA SLM 3–4 appels | 10–30 s | 10–25 min | 1,5–3,5 h |
| ADK Supreme + réflexion | 35–140 s | 30–120 min | 4–16 h |
| Qwen3.8-27B dense (12 tok/s) | 80–140 s | ~1,5 h | ~12 h |

`--dry-run` affiche l'ETA à partir des runs précédents de la même cible.
