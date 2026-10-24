# Revue critique des résultats du 21 au 24 octobre 2026 : ce qui tient, ce qui ne tient pas, que faire

**Date**: 2026-10-24 14:21

- **Périmètre** : 18 rapports (index n° 238 à 255), 61 runs du harnais (6 805 items générés), 9 hypothèses du [journal](../output/research/journal.jsonl), code des architectures et du serveur Rust.
- **Méthode** :
  - trois relectures indépendantes en lecture seule (piste moteur Rust ; architectures et holdouts du 21/10 ; rapports de synthèse) ;
  - chiffres recalculés depuis `output/moa_runs/` ;
  - preuves principales contre-vérifiées (greps du code, journal d'accès holdout, métadonnées des runs).
- **Auto-critique** : l'auteur de cette revue a lui-même produit le [rapport 9 cibles](../output/2026-10-23_1744_benchmark_9cibles_cpp_vs_rust_ressources.md), sa §5 « N = 702 » et l'enregistrement de H-20261023-01. Ses erreurs sont listées ci-dessous comme les autres.

## 1. En une phrase

L'infrastructure de mesure est bonne et les données brutes sont complètes : c'est ce qui a permis de recalculer chaque chiffre. En revanche, le résultat phare des trois jours ne tient pas : la supériorité des MoA hybrides sur gemma4, ou de Rust sur C++.

- **MoA hybrides** : leur gain vient d'un plafond de 780 tokens imposé à la référence, d'outils taillés pour des items évalués et du bruit du juge.
- **Rust contre C++** : les comparaisons opposent des latences rejouées à des latences mesurées en direct, et des configurations différentes.

## 2. Ce qui est bien fait

| Point fort | Preuve |
|---|---|
| Données brutes complètes et recalculables | Q 95,57 / 94,86 / 92,10, McNemar b = 9 / c = 0 et holdouts reproduits à l'identique depuis `meta.json`, `responses.jsonl` et les jugements |
| Pré-enregistrement horodaté | chaque hypothèse du 21/10 est créée avant son premier accès holdout ([journal d'accès](../output/research/holdout_access.jsonl)) |
| Holdout v3 construit proprement | 239 items, sans référence, disjoints ; H-20261021-02 n'y a tourné qu'une fois, en live |
| Culture d'errata | erratum du [rapport WER](../output/2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.md), corrections du [benchmark v2](../output/2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust.md), sections « où C++ est meilleur » |
| Bon réflexe d'agrandissement de n | `topo_google_adk_supreme_moa` réfuté sur N = 563 (net −173, p ≈ 2·10⁻⁴⁵) après une illusion sur dev42 |
| Ingénierie Rust réelle | batching continu, checkpoints SWA, budget mémoire, chargement non bloquant, télémétrie `spec_*` ; alignement de l'échantillonneur en v7 |
| Vérificateur AST polyglotte | 12 familles de langages vérifiées par de vrais compilateurs ; défauts réels réparés (deepswe16 6 → 0, `p2alpaca:163`, `alpaca:464`) |
| Dernière hypothèse conforme au protocole | [porte U-Space v2](../output/2026-10-24_1350_uspace_gate_v2_evaluation.md) : calibration disjointe, A/A, ablation, décision `compare_runs`, REJECT assumé, G4 propre |

## 3. Problèmes, par gravité

### 3.1 Critique : le gain « MoA > gemma4 » n'est pas un effet d'ensemble

- **C0 identique** : dans les runs hybrides spoolés, les réponses C0 sont relues dans le spool de `n7_monogemma4_e2_devall`. Ce run est noté « E2 780t » : référence gemma4 plafonnée à **780 tokens**. Les 36 réponses C0 de dev42 sont identiques octet pour octet à gemma4 seul.
- **Décomposition du ΔQ** : sur dev42, ΔQ = +3,48 vient de 6 items.
  - Deux font +2,62 à eux seuls : `alpaca:461`, outil de date, et `alpaca:294`, Malbolge, bloc de code vide noté 70.
  - Sur les holdouts, tout le gain vient de C2, c'est-à-dire de la continuation de réponses coupées à 780 tokens.
- **Contre-épreuve en live (24/10, 1 600 tokens)** : l'hybride envoie 41/42 et 91/92 items en C0 (gemma4 seul), pour Q = 93,8 à 95,8.
- **McNemar « N = 702 »** (rapport 9 cibles §5) :
  - c = 0 est structurel, puisque les C0 sont des textes spoolés identiques ;
  - la ligne « TF » reprend en réalité `n7_uspace_combinatorial_hybrid_devall` : **aucun run ToolForge n'existe sur dev_all** ;
  - un des 9 sauvetages est le solveur de grille **codé en dur** `_solve_9x9_grid_from_prompt` (`alpaca:607`, 0 → 100), alors que le [panorama](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference.md) affirme « sans aucun solveur codé en dur ».

### 3.2 Critique : les holdouts du 21/10 ont servi de jeu de développement (G3)

- **Accès** : le 21/10, `pholdout_v2_60` a été ouvert 16 fois (H-01 : 11, H-02 : 3, H-03 : 2) et `pholdout_v3_60` 3 fois (H-02 : 2, H-03 : 1).
- **Conception** : H-20261021-02 a été conçue « depuis 2 échecs pholdout_v2_60 ». Le cache de remédiation montre 3 passages sur v2 avant tout run dev, et le code a été modifié ensuite.
- **Conséquence** : le 96,22 sur v2 et la décision ToolForge ne sont pas des confirmations hors échantillon.

### 3.3 Critique : les outils ToolForge sont dictés à partir d'items évalués

- **Prompt de synthèse** ([toolforge_registry.py](../local_llm_adk/architectures/toolforge_registry.py), l. 1104-1130) : il impose l'algorithme et le format.
  - correspondance des fêtes « christmas -> (12,25) … halloween » ;
  - gabarit « It is {delta} days » ;
  - parsing de grilles 9×9 en lignes à 10 « | » ;
  - défauts AST « unclosed docstring, indentation shift at a stitch boundary », ceux de deux items du holdout.
- **Détecteur calé sur une phrase** : `realtime_refusal` contient « need to know today's », la phrase exacte de gemma4 sur `alpaca:461` ([uspace_combinatorial_hybrid_moa.py](../local_llm_adk/architectures/uspace_combinatorial_hybrid_moa.py), l. 146).
- **Gabarit en dur** : « Here is the completed and verified 9x9 grid… » dans les deux orchestrateurs.
- **Aucune provenance** : pas d'item déclencheur ni d'empreinte de code dans le registre.
- **Angle mort de `leak_scan`** : il ne lit que le module de l'architecture et sa config, ni les modules importés ni les registres.
- **Juge incapable de vérifier une date** : la réponse « 105 days » sur `alpaca:461` était fausse (65 jours le 21/10) mais notée 90.

### 3.4 Élevé : décisions du journal contraires aux règles du dépôt

| Hypothèse | Inscrit | Recalcul selon la règle `compare_runs` |
|---|---|---|
| H-20261022-01 (ngram-mod Rust) | ADOPT, dc = 0,0, σ = null | ΔObjectif −0,067 [−0,69 ; +0,59] → **REJECT** ; latence +2,9 % ; contredit le 23/10 (3,5 % d'acceptation, +30-36 % de latence) |
| H-20261022-02 (ordonnancement Rust v6) | ADOPT, σ = null, dev42 seul | IC [−0,27 ; +7,75] → **INCONCLUSIVE** ; +3 points de qualité pour de l'ordonnancement est implausible (contrôle T = 0 : ΔQ = 0) |
| H-20261022-03 (panorama) | ADOPTED, dq = 29,59 contre qwen2.5:3b | un panorama n'est pas une intervention ; hypothèse créée après la plupart des runs |
| H-20261023-01 (9 cibles) | « ADOPTED_ON_DEV », enregistrement **hors schéma** (`event` au lieu de `type`/`data`) | prédictions ratées : −14 % d'empreinte sur gemma4 contre −80 % prédit, parité violée sur 4 cibles sur 9 |
| H-20261021-02 / -03 | ADOPT, σ = 1,0 saisi à la main | ToolForge sur v3 : +1,05, IC recalculé [−0,60 ; +3,07] ; critère « ≥ 95 % et 0 co-échec » non atteint |

- 7 décisions sur 8 sont des ADOPT avant la REJECT de H-20261024-01. C'est un signal de biais de confirmation.

### 3.5 Élevé : comparaisons de moteurs non équivalentes

- **Latences rejouées** : le harnais prend `measured_sequential_latency_s` déclaré par l'architecture (`moa_bench.py`, l. 157). Pour un run spoolé, c'est la somme des latences **enregistrées** (`uspace_toolforge_hybrid_moa.py`, l. 1726).
  - Le « −10,6 % pour Rust » oppose donc du rejoué à du live.
  - Sur les 36 items C0 communs, l'écart réel n'est que de −1,6 %.
  - `rv6_uspace_comb_hybrid_live_dev42` est lui aussi un spool (38/38 latences copiées).
- **Libellés et configurations** :
  - un run v5 est étiqueté « Rust v6 » ; le vrai run v6 donne ΔObjectif −2,38 [−4,47 ; −0,68] ;
  - C++ tourne avec ses réglages par défaut (cache de prompts 8 Gio contre 2 Gio côté Rust, sans `--swa-full`, `-kvu` ni ngram-mod) ;
  - en v6, l'échantillonnage et la tokenisation différaient (corrigé en v7, jamais re-mesuré).
- **Mémoire** : le « −77 % d'empreinte » est probablement un artefact.
  - `phys_footprint` exclut les poids mappés ;
  - la mémoire GPU est plus haute côté Rust ;
  - la croissance côté C++ colle à son cache par défaut.
- **Décodage spéculatif** (rapport du 22/10 17:11) : ce sont les débits de 2e passe qui sont publiés, gonflés par la mémorisation de la table n-gram (96/96 tokens acceptés sur un « poème inédit »). Le tableau ne correspond pas au JSON sur deux valeurs.
- **Mesures uniques** : sondes à un seul essai, ordre C++ puis Rust non alterné, aucune barre d'erreur.

### 3.6 Élevé : bruit du juge non maîtrisé

- **Même texte, notes différentes** : 6/22, 13/36 et 18-19/55-57 items re-notés différemment, jusqu'à ±5 à ±22 points.
- **Gain fantôme** : le « +2,60 contre C++ » repose sur 5 réponses identiques octet pour octet ; seul le juge a varié.
- **Malbolge** : le même refus reçoit 10 ou 90.
- **σ = 2,82** : estimé sur le modèle 3B, pas dans le régime 92-96 où se jouent les classements. Le « Tier S » et les rangs sont dans le bruit.
- **Chiffres faux** : β(70) = 0,00 % affiché pour 2,38 % réel ; β(70) du 3B incohérent entre rapports (33,3 / 42,86 / 47,62 %).

### 3.7 Moyen : reproductibilité et provenance

- **Aucun commit depuis le 2026-10-05** : 212 fichiers modifiés non commités, et les 61 runs portent `git_sha 3c5c6cd`. Le serveur Rust (`rust_llama_server/src`) n'est pas commité.
- **`meta.json` incomplet** : n'y figurent ni le moteur, ni sa version, ni les options de décodage spéculatif, ni `LLAMA_PARALLEL`.
- **Fichiers réécrits après coup** : registre « _1408 » réécrit jusqu'au 24/10, rapports réédités après décision, réponses réécrites après jugement, jugements recopiés hors harnais (H-20261021-02).
- **Disque** : 17 à 20 Go libres pendant les runs du 24/10, sous les 30-50 Go recommandés.

### 3.8 Mineur : lisibilité

- Rapports de 60 à 70 Ko, 22 images et beaucoup de superlatifs.
- Les conclusions et ce qui **n'est pas** prouvé sont difficiles à trouver.
- Plusieurs tableaux divergent de leur JSON.

## 4. Ce qui tient après audit

1. **gemma4:26b-a4b est de loin le meilleur modèle seul** :
   - dev_all Q 93,2 ;
   - holdout v2 : +5,92 [+2,57 ; +9,87] contre gemma3n (même juge, même suite, apparié).
2. **Avec un budget de tokens suffisant, l'hybride n'apporte pas de gain mesurable sur gemma4 seul** : 98 % des items en C0 en live.
3. **Le vérificateur AST polyglotte répare de vrais défauts syntaxiques**, vérifiés par compilateur. Une partie venait toutefois des coutures de continuation C2.
4. **Les essaims qui remplacent la réponse de gemma4 sans preuve de défaut régressent fortement** : c = 46 à 179 sur dev_all.
5. **La porte U-Space est rejetée** : l'entropie de tokens repère la créativité, pas l'ignorance.
6. **Le serveur Rust fonctionne**, mais aucun avantage de performance ou de qualité n'est établi face à un C++ correctement configuré.

## 5. Recommandations, par ordre de priorité

1. **Commiter maintenant**, avec un tag :
   - écrire dans `meta.json` l'empreinte du binaire, ses options et le `git diff` ;
   - faire refuser au harnais tout run sur arbre sale non tracé.
2. **Déclarer `pholdout_v2_60` et `pholdout_v3_60` contaminés** et sceller un holdout v4 : un seul accès par hypothèse, code gelé et commité avant l'accès.
3. **Comparer à gemma4 seul en live, à budget égal** (1 600 tokens, prompt E2, même jour) :
   - puis ablater C1, C2, C3 et AST un par un ;
   - ne garder que ce qui bat cette référence.
4. **Assainir ToolForge** :
   - retirer des prompts de synthèse les indices liés à des items (fêtes, 9×9, coutures) ;
   - retirer le gabarit et le solveur en dur ;
   - tracer l'item déclencheur et l'empreinte du code ;
   - synthétiser sur une partition disjointe ;
   - étendre `leak_scan` aux modules importés et aux registres.
5. **Discipline du journal** :
   - seules les décisions écrites par `compare_runs` font foi ;
   - σ toujours mesuré ;
   - panoramas et benchmarks hors du journal des hypothèses ;
   - requalifier H-20261022-01 (REJECT), H-20261022-02 (INCONCLUSIVE, ne garder que le gain de latence), H-20261023-01 (prédictions réfutées), H-20261021-02/-03 (dev seulement, holdout contaminé).
6. **Juge** :
   - mémoïser par empreinte de réponse (texte identique, note identique) ;
   - double jugement des refus et des cas limites ;
   - A/A sur gemma4 pour obtenir σ dans le régime 92-96.
7. **Moteurs** :
   - A/B live entrelacés, 5 répétitions au minimum ;
   - mêmes options (`--cache-ram`, `--swa-full`, `-kvu`, spéculatif), même échantillonneur, même graine ;
   - spéculatif publié en première exposition ;
   - mémoire totale, poids mappés inclus.
8. **Rapports** :
   - une page de synthèse d'abord (verdict, IC, ce qui n'est pas prouvé) ;
   - tableaux générés depuis le JSON ;
   - pas de superlatifs.
