# Harnais A/B des moteurs d'inférence (`engine_ab.py`)

**Script** : [`engine_ab.py`](../scripts/engine_ab.py) — **Tests** : [`test_engine_ab.py`](../../../../tests/test_engine_ab.py)
(`.venv/bin/python -m unittest tests/test_engine_ab.py`)

Compare en direct `llama-server` (C++, llama.cpp) et `llama-server-rs` (Rust) sur un même modèle GGUF : une seule
configuration pour les deux moteurs, ordre ABBA, un serveur neuf par cellule, intervalles de confiance appariés.
Aucune latence n'est rejouée depuis un spool.

## 1. Pourquoi ce harnais

La [revue critique du 2026-10-24](../../../../output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md) (§3.5 et
§5 point 7) a invalidé les comparaisons précédentes, dont le
[rapport 9 cibles](../../../../output/2026-10-23_1744_benchmark_9cibles_cpp_vs_rust_ressources.md).

| Défaut relevé | Correction dans `engine_ab.py` |
|---|---|
| Latences C++ rejouées depuis des spools, Rust mesuré en direct | Les deux moteurs sont mesurés en direct, par le même client HTTP, avec le même corps de requête et les mêmes prompts |
| C++ lancé avec ses défauts (cache de prompts 8 GiB contre 2 GiB, sans `--swa-full`, `-kvu` ni spéculatif) | Un seul dictionnaire `DEFAULT_CONFIG` génère les deux lignes de commande ; chaque option est passée explicitement et classée dans une table de parité |
| Échantillonneurs différents | Mêmes paramètres dans la requête (et en défaut CLI côté C++) ; valeurs codées en dur côté Rust vérifiées (top-k 40, top-p 0,95, min-p 0,05) ; parité des sorties mesurée à T=0 |
| Débit spéculatif publié sur une 2e passe (mémorisation n-gram) | Serveur neuf par cellule, prompts tous distincts, jamais de 2e passe : première exposition seulement |
| Mesure unique, sans IC | 5 répétitions ABBA par défaut, IC95 % bootstrap hiérarchique, verdict « no difference established » tant que l'IC contient 0, toutes les répétitions publiées |
| Mémoire mesurée en `phys_footprint` (poids projetés exclus) | RSS, `footprint` et `vmmap` (poids projetés compris), `phys_footprint` gardé pour comparaison, mémoire GPU `ioreg` |

## 2. Démarrage rapide

```bash
H=.agents/skills/moa-bench-harness/scripts

# 1) Plan à sec : commandes exactes, table de parité, options non prises en charge, ordre ABBA, durée estimée.
#    Ne démarre aucun processus. Code de sortie 2 si le run réel serait refusé.
.venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5 --dry-run

# 2) Run réel (aucun autre llama-server / llama-server-rs actif, port 8099 libre)
.venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5

# 3) Reprise d'un run interrompu (cellules terminées conservées ; même configuration exigée, vérifiée par empreinte)
.venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5 \
    --resume work/engine_ab/<YYYY-MM-DD_HHMM>_engine_ab_gemma4_26b_a4b_dev42l10_r5

# 4) Régénérer le rapport Markdown depuis le JSON de résultats
.venv/bin/python $H/engine_ab.py --report-from output/<YYYY-MM-DD_HHMM>_engine_ab_<sujet>.json

# Variante : décodage spéculatif n-gram, même algorithme sur les deux moteurs
.venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5 --spec ngram-mod
```

Préconditions du run réel, vérifiées par l'outil (qui refuse de démarrer sinon) :

- aucun autre processus `llama-server` / `llama-server-rs` : le serveur de production (port 8088) doit être arrêté par
  l'opérateur, l'outil n'arrête jamais un processus qui n'est pas le sien (`--allow-contention` force ; mesures alors
  déclarées non comparables) ;
- port 8099 libre ;
- espace disque libre ≥ 10 Gio (seuil de [`preflight.py`](../scripts/preflight.py) quand ≤ 3 modèles sont résidents,
  15 Gio sinon) ; 40 Gio recommandés ;
- binaires présents ; binaire Rust non antérieur à ses sources (`--allow-stale-binary` sinon) ;
- modèle résolu sans substitution (`--allow-substitution` sinon) ;
- aucune option asymétrique bloquante et même algorithme spéculatif des deux côtés (`--allow-asymmetric` sinon ;
  l'asymétrie est alors publiée dans le rapport) ;
- suite non holdout (règle G3 ; `--allow-holdout` pour forcer, déconseillé).

## 3. Options de la ligne de commande

| Option | Défaut | Rôle |
|---|---|---|
| `--model` | `gemma4:26b-a4b` | nom résolu comme `resolve_model` de [`llama_server_manager.py`](../../../../local_llm_adk/inference/llama_server_manager.py) |
| `--suite` / `--prompts-file` | `dev42` | suite du harnais (`moa_lab.load_suite`) ou fichier `.jsonl` / `.json` / `.txt` |
| `--limit` | — | N premiers prompts |
| `--reps` | 5 | répétitions (chacune lance un serveur neuf par moteur et par température) |
| `--temperature` | `0.0 0.2` | liste de températures |
| `--seed` | 42 | graine de l'échantillonneur (requête et défaut CLI C++) |
| `--max-tokens` | 512 | tokens générés au plus |
| `--spec` | `off` | `off`, `ngram-simple`, `ngram-mod` (même algorithme des deux côtés) |
| `--engines` | `cpp,rust` | ordre A,B ; les effets publiés sont B − A et B/A − 1 |
| `--port` | 8099 | port des serveurs testés (≠ 8088, production) |
| `--set KEY=VALUE` | — | surcharge une clé de `DEFAULT_CONFIG` (répétable), ex. `--set server_mode=single` |
| `--cpp-bin`, `--rust-bin` | binaires du dépôt | chemins des moteurs |
| `--out` | `output/<horodatage>_<sujet>.json` | JSON de résultats (préfixe `YYYY-MM-DD_HHMM_` ajouté si absent) ; rapport `.md` à côté |
| `--work-dir`, `--resume` | `work/engine_ab/<horodatage>_<sujet>/` | journaux serveur, `cells.jsonl`, `samples.jsonl` ; reprise |
| `--report-from` | — | régénère le rapport depuis un JSON |
| `--dry-run` | — | affiche le plan sans rien démarrer |
| `--allow-asymmetric`, `--allow-contention`, `--allow-substitution`, `--allow-stale-binary`, `--allow-holdout` | — | lèvent un refus (toujours publié) |
| `--cooldown-s` | 10 | pause après le retour de la mémoire GPU à sa référence |
| `--startup-timeout-s`, `--request-timeout-s` | 300, 900 | délais |
| `--warmup-max-tokens` | 16 | longueur de la requête d'échauffement écartée |
| `--sample-interval-s` | 0,5 | période d'échantillonnage RSS / phys_footprint |
| `--no-heavy-memory` | — | sans instantanés `footprint` / `vmmap` |
| `--qos` | `boost` | `taskpolicy -B -t 0 -l 0` sur nos processus serveur, comme en production |
| `--no-prime-page-cache` | — | ne pas lire le GGUF une fois avant la 1re cellule |
| `--no-caffeinate` | — | ne pas empêcher la mise en veille |
| `--n-boot`, `--boot-seed` | 4000, 12345 | bootstrap |
| `--eta-tps` | 45 | débit supposé pour l'estimation de durée |
| `--no-index` | — | ne pas lancer `build_rapport_index.py` |

## 4. Configuration unique et parité des options

Les deux lignes de commande sont la concaténation des arguments des lignes de la table de parité, elle-même calculée
depuis `DEFAULT_CONFIG` (et `--set`) : une option ne peut pas être passée à un moteur sans apparaître dans la table.

- Statuts par moteur : `flag` (option CLI), `request` (champ de la requête), `default` (défaut du moteur, égal à la
  valeur demandée), `fixed` (codé en dur), `absent`, `ignored` (acceptée puis ignorée), `inherent` (implémentation
  différente).
- Parités : `equal`, `equal_by_construction` (valeur codée en dur côté Rust égale à la valeur demandée), `inherent`,
  `engine_specific`, `ASYMMETRIC` (bloquant).
- Toute option dont un moteur a le statut `fixed`, `absent`, `ignored` ou `inherent` est listée dans « Options NON
  prises en charge » (dry-run, JSON, rapport) ; aucune n'est ignorée en silence.

Les noms d'options sont vérifiés avant tout démarrage : côté C++ dans
[`common/arg.cpp`](../../../../llama.cpp/common/arg.cpp) (option déclarée, non retirée, disponible pour le serveur) et
dans les chaînes du binaire `llama-server` et de ses bibliothèques ; côté Rust dans les bras du `match` de
`parse_cli()` de [`main.rs`](../../../../rust_llama_server/src/main.rs), en exigeant que le bras modifie la
configuration (un drapeau accepté puis ignoré est un problème bloquant). Dry-run du 2026-10-25 : C++ 33/33 options
trouvées dans `arg.cpp` et dans le binaire, Rust 17/17 options effectives.

Configuration par défaut (mode routeur, comme la production) :

| Option | Valeur | C++ | Rust | Parité |
|---|---|---|---|---|
| host, port | 127.0.0.1, 8099 | `--host`, `--port` | `--host`, `--port` | equal |
| models_dir, models_max | models/gguf, 1 | `--models-dir`, `--models-max 1` | idem | equal |
| process_architecture | routeur | routeur sans modèle + 1 enfant par modèle (proxy HTTP local) | 1 processus | inherent |
| models_preset | `llama_models_preset.ini` | `--models-preset` | ignored (accepté puis ignoré) | inherent ; ASYMMETRIC si la section du modèle contient autre chose que `jinja` |
| ctx_size | 8192 | `-c 8192` | `-c 8192` | equal |
| parallel | 1 | `-np 1` | `-np 1` (plafonné à 8) | equal |
| batch_size / ubatch_size | 2048 / 512 | `-b 2048 -ub 512` | fixed : min(2048, n_ctx) / min(512, n_batch) | equal_by_construction |
| threads / threads_batch | 8 / 8 | `-t 8 -tb 8` | `-t 8 -tb 8` | equal |
| n_gpu_layers | 99 | `-ngl 99` | `-ngl 99` | equal |
| flash_attn | on | `-fa on` | `-fa on` | equal |
| kv_cache_types | q8_0/q8_0 | `-ctk q8_0 -ctv q8_0` | idem (un seul booléen : K = V, q8_0 ou f16) | equal |
| cache_ram_mib | 2048 | `--cache-ram 2048` | `--cache-ram 2048` | equal (défauts : C++ 8192, Rust 2048) |
| swa_full | on | `--swa-full` | `--swa-full on` | equal |
| kv_unified | on | `-kvu` | fixed : toujours vrai (`c_shim.c`) | equal_by_construction |
| ctx_checkpoints | 8 | `--ctx-checkpoints 8` | `--ctx-checkpoints 8` | equal (défauts : C++ 32, Rust 8) |
| mmap | on | `--mmap` | défaut | equal |
| fit | off | `-fit off` | fixed : aucun ajustement automatique | equal_by_construction |
| reasoning | off | `--reasoning off` | `--reasoning off` | equal |
| chat_template | jinja | `--jinja` (gabarit du GGUF) | inherent : gabarit natif écrit en Rust | inherent (contrôlé à l'exécution) |
| spec_type | none | `--spec-type none` | `--spec-type none` | equal |
| temperature, seed | T, 42 | `--temp`, `--seed` + requête | requête | equal |
| top_k / top_p / min_p | 40 / 0,95 / 0,05 | `--top-k`, `--top-p`, `--min-p` + requête | fixed : codés en dur (`c_shim.c`), champ de requête ignoré | equal_by_construction |
| repeat_penalty / repeat_last_n | 1,0 / 64 | `--repeat-penalty`, `--repeat-last-n` | absent (= 1,0) / fixed : 64 | equal_by_construction |
| presence / frequency penalty | 0 / 0 | CLI + requête | requête | equal |
| sampler_rng, sampler_chain | graine fixe | `std::mt19937`, chaîne llama.cpp | xorshift, pool fixe de 40 candidats | inherent (sans effet à T=0) |
| max_tokens, cache_prompt, stream | 512, oui, oui | requête | requête | equal |
| rs_mem_budget_mib, rs_cache_min_tokens, rs_spec_reserve, rs_memory_tuning | défauts | absent | défauts Rust (60 % de la RAM, 256 tokens, 0, désactivés) | engine_specific |
| cpp_checkpoint_min_step, cpp_cache_idle_slots | défauts | `-cms` 8192, activé | 64 codé en dur ; pas d'équivalent | inherent |
| cpp_cache_reuse, cpp_warmup, cpp_context_shift, cpp_other_samplers | défauts | désactivés ; échauffement au chargement | absents (= désactivés) | engine_specific / equal_by_construction |

Toute valeur qu'un moteur ne peut pas suivre devient `ASYMMETRIC` et bloque le run, par exemple : `top_k ≠ 40`,
`top_p ≠ 0,95`, `min_p ≠ 0,05`, `kv_unified=off`, K ≠ V ou type hors q8_0/f16, `parallel > 8`, `flash_attn=off`
(Rust passe alors en AUTO), `batch_size ≠ min(2048, ctx_size)`, `ubatch_size ≠ 512`, `fit ≠ off`,
`cache_ram_mib = -1`, `repeat_penalty ≠ 1`, `repeat_last_n ≠ 64`.

Décodage spéculatif : `ngram-simple` et `ngram-mod` existent des deux côtés (Rust : réimplémentation du même
algorithme dans `engine.rs`). `ngram-map-k4v` et `ngram-cache` sont ramenés par Rust à `ngram-map-k` (autre
algorithme) : refusés. `--draft-max` est retiré de ce llama.cpp et n'est passé à aucun moteur. L'équivalence des
deux implémentations n'est pas prouvée : le rapport publie les taux d'acceptation de chaque moteur.

Variables retirées de l'environnement des serveurs (elles modifieraient la configuration en silence) : `LLAMA_ARG_*`,
`LLAMA_SPEC_TYPE`, `LLAMA_SPEC_DEFAULT`, `LLAMA_RS_PRELOAD`.

## 5. Protocole

Ordre : pour chaque répétition et chaque température, les deux moteurs tournent l'un après l'autre et l'ordre
s'inverse à chaque bloc. Avec 5 répétitions × 2 températures (20 cellules) :
`A B B A B A A B A B B A B A A B A B B A`. Sur chaque groupe de 2 répétitions, la position moyenne de A et celle de B
sont égales (dérive linéaire compensée).

Avant la 1re cellule : lecture du GGUF une fois (cache de pages chaud pour les deux moteurs), `caffeinate`, relevé
machine / git / thermique / swap / disque, sortie de `llama-server --version`.

Une cellule (répétition × température × moteur) :

1. refus si un autre moteur tourne ou si le port est occupé (aucun processus étranger n'est arrêté) ;
2. référence de la mémoire GPU, démarrage du serveur dans son propre groupe de processus, attente de `/health` = 200 ;
3. requête d'échauffement écartée (« Réponds uniquement par le mot : prêt. », 16 tokens, T=0) qui charge le modèle ;
   « démarrage à froid » = lancement → fin de l'échauffement ;
4. QoS comme en production, instantané 0 (rusage de chaque processus de l'arbre, temps GPU, `footprint`, `vmmap`),
   échantillonneur RSS / phys_footprint en arrière-plan ;
5. tous les prompts en série, en flux SSE (`/v1/chat/completions`, `stream: true`, `include_usage`) ;
6. instantané 1 ; tokenisation des sorties par le moteur lui-même (`/tokenize`) ; gabarit rendu (`/apply-template`) ;
   fichiers de poids ouverts (`lsof`) ; `/v1/models` ; `/v1/engine` (Rust) ;
7. arrêt du groupe (SIGTERM puis SIGKILL), élimination des restes de NOTRE arbre de processus, attente du port libre
   et du retour de la mémoire GPU à la référence (+256 Mio, 30 s au plus), pause `--cooldown-s` ;
8. lecture du journal serveur : configuration effective (C++ : n_ctx, n_batch, n_ubatch, kv_unified, types K/V, SWA
   pleine taille ; Rust : n_ctx, seq_slots, cache_ram, ctx_checkpoints, swa_full, spec, mmap) comparée à la
   configuration demandée ; tout écart est publié.

Chaque cellule est ajoutée à `cells.jsonl` dès qu'elle se termine (reprise possible). Une cellule fatale arrête le
run (statut `aborted`) ; Ctrl-C arrête le serveur en cours (statut `interrupted`). Dans les deux cas, le JSON et le
rapport sont produits avec les seules cellules terminées.

## 6. Métriques

Par requête : latence murale (`wall_s`), TTFT (1er fragment de contenu du flux), débit de décodage côté client
`(n − 1) / (t_dernier − t_premier)`, débits de décodage et de prefill déclarés par le serveur (`timings`), tokens
générés, tokens de prompt, compteurs spéculatifs (C++ : `timings.draft_n` / `draft_n_accepted` ; Rust :
`rust_engine.spec`).

Par cellule (un serveur lancé) :

| Métrique | Source |
|---|---|
| `rss_max_mib` | `proc_pid_rusage` (RUSAGE_INFO_V4) `ri_resident_size`, somme sur l'arbre (routeur + enfant pour le C++), échantillonnée toutes les 0,5 s : poids projetés COMPRIS |
| `footprint_resident_end_mib`, `footprint_mapped_file_end_mib` | `footprint -t -f bytes -j` sur l'arbre (dédupliqué entre processus) : résident = sale (hors swap) + propre + récupérable ; la catégorie « mapped file » contient les poids GGUF |
| `vmmap_resident_end_mib` | `vmmap -summary`, colonne RESIDENT de la ligne TOTAL, sommée sur les processus (sans déduplication) |
| `phys_footprint_max_mib` | `ri_phys_footprint` échantillonné : poids projetés EXCLUS (métrique de l'ancien rapport, gardée pour comparaison) |
| `gpu_in_use_delta_mib` | `ioreg` IOAccelerator « In use system memory » en fin de cellule moins sa valeur avant démarrage (compteur global de la machine) |
| `cpu_s_prompts`, `cpu_ms_per_token` | `ri_user_time + ri_system_time` (ticks mach convertis en ns) de chaque processus de l'arbre, instantané 1 − instantané 0, rapporté aux tokens générés |
| `gpu_ms_per_token` | `AGXDeviceUserClient.accumulatedGPUTime` par PID, même différence |
| `cold_start_s` | lancement → fin de l'échauffement |

## 7. Statistiques

- Appariement : par (répétition, prompt, température) pour les métriques par requête ; par (répétition,
  température) pour les métriques par cellule.
- Effet : différence B − A, et rapport B/A − 1 (moyenne des log-rapports) pour les grandeurs positives.
- IC95 % : bootstrap hiérarchique (tirage avec remise des prompts, puis des répétitions dans chaque prompt), 4000
  tirages, graine fixe.
- Verdict : « écart établi » (`difference established`) seulement si l'IC95 % exclut 0 ; sinon « aucun écart établi »
  (`no difference established`) ; « données insuffisantes » avec moins de 2 paires ou de 2 grappes.
- Correction de Holm sur la famille (métriques non neutres × températures) : publiée dans une colonne à part, elle
  ne modifie pas le verdict par IC.
- Médianes et IQR par moteur, médianes par répétition (toutes publiées, jamais la meilleure seule), médianes par prompt.
- Parité des sorties à T=0 : taux de textes identiques, taux d'égalité du nombre de tokens de prompt, position
  médiane du 1er token divergent (tokens de `/tokenize`, repli sur les mots), distance d'édition normalisée ;
  auto-cohérence de chaque moteur d'une répétition à l'autre ; égalité des gabarits rendus. À T>0 les générateurs
  aléatoires diffèrent par construction : aucune parité n'est attendue.

## 8. Sorties

- JSON `output/YYYY-MM-DD_HHMM_engine_ab_<modèle>_<suite>l<N>_r<reps>[_<spec>].json` : configuration et empreinte,
  commandes exactes, table de parité, options non prises en charge, vérifications statiques, binaires (sha256,
  bibliothèques chargées), corps de requête, ordre ABBA, échantillons bruts de chaque cellule (textes et tokens
  compris), résumés statistiques, parité, contrôles qualité, liste « ce qui n'est pas prouvé ».
- Rapport Markdown du même nom, généré depuis le JSON (`--report-from` le régénère à l'identique) : §1 synthèse d'une
  page (verdicts et IC95 %, parité à T=0, ce qui n'est PAS prouvé) ; §2 protocole, commandes, parité, binaires ;
  §3 résultats détaillés ; §4 mémoire, CPU et GPU par cellule ; §5 parité des sorties ; §6 spéculatif (si activé) ;
  §7 contrôles qualité.
- Dossier de travail `work/engine_ab/<horodatage>_<sujet>/` : `cells.jsonl`, `samples.jsonl`, `server_logs/`.
- `build_rapport_index.py` est lancé en fin de run (sauf `--no-index`).

## 9. Durée

Estimation affichée par le dry-run : amorçage 10 s + cellules × (démarrage 15 s + échauffement 3 s
+ prompts × (0,5 s + 0,8 × max_tokens / débit) + instantanés 8 s + post-traitement 3 s + arrêt 5 s
+ refroidissement 10 s). Pour `--suite dev42 --limit 10 --reps 5` avec `gemma4:26b-a4b` (2 températures,
20 cellules, ~45 tok/s supposés) : ~140 s par cellule, soit ~47 min (fourchette 35 à 63 min). `--eta-tps` ajuste
l'hypothèse de débit.

## 10. Tests

`.venv/bin/python -m unittest tests/test_engine_ab.py` (80 tests, quelques secondes, aucun processus démarré) :
construction des deux commandes depuis une configuration ; signalement de chaque option non prise en charge et
absence de clé de configuration sans ligne de parité ; valeurs asymétriques bloquantes ; symétrie spéculative ;
noms d'options vérifiés dans des sources synthétiques et dans les sources réelles ; ordre ABBA ; statistiques sur
échantillons synthétiques ; parité des sorties ; lecture de `vmmap`, `footprint`, `ioreg` et des journaux serveur ;
nommage des sorties ; run complet avec faux lanceur, faux client HTTP et fausse sonde ; reprise ; refus (contention,
port occupé, disque, plantage au démarrage) ; génération et régénération du rapport ; dry-run avec des faux et sur
le dépôt réel.

## 11. Limites (également listées dans chaque rapport)

- Aucune conclusion de qualité (pas de juge) : seule la parité textuelle à T=0 est mesurée.
- Mode routeur : un écart inclut l'architecture C++ (routeur + enfant, proxy HTTP local) ; `--set server_mode=single`
  isole le cœur d'inférence (`-m <gguf>` des deux côtés).
- Gabarit de chat Rust natif (non Jinja) : l'égalité des prompts n'est établie que si la parité des tokens de prompt
  et de `/apply-template` vaut 100 %.
- Mémoire GPU : compteur global de la machine ; `footprint` et `vmmap` sont des instantanés ; le pic continu est le
  RSS échantillonné.
- `llama-server-rs` n'a pas d'option `--version` : identité par sha256 du binaire, version déclarée lue sur `/health`.
- La table de parité côté Rust est tirée des sources : un binaire plus ancien que ses sources est refusé.
- Portée : cette machine, ce modèle, ces binaires, `-np 1`, prompts courts en série ; pas de généralisation aux
  charges concurrentes, aux contextes longs ni aux autres modèles.
