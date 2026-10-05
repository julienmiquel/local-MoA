# Bilan de la nuit 1 — Fondation `dev_all` (membres E2, spéculatif 27B, oracle O1)

**Date**: 2026-10-03

> **Exécution** : `work/night_batch_runner.py --night 1`, lancée le 2026-10-03 à 10 h 58 et terminée par le coupe-circuit à 18 h 38.
> **Bilan du runner** : 11 étapes OK, 1 échec (`n1_mono27b_e2_devall`, partiel), 0 bloquée.
> **Juge** : `gemini-3.8-flash` (t=0, réf. 2).
> **Objectif** : `category` (ObjCat).
> **Suites** : uniquement des DEV (`dev_all` = 566 items, `dev42[:12]`), conformément à G3 ; aucun holdout n'a été consommé.
> **Intégrité** : `leak_scan` CRITICAL=0 et HIGH=0 sur `fast_3b_cascade_moa.py` et sur les 2 configs (G1).
> **Rapports du harnais** :
> - [2026-10-03_nuit1_matrice_membres_dev_all.md](2026-10-03_nuit1_matrice_membres_dev_all.md)
> - [2026-10-03_spec27_decodage_speculatif_dev42.md](2026-10-03_spec27_decodage_speculatif_dev42.md)
> **Backlog** : [2026-10-03_backlog_experiences_nuits_batch_8h.md](2026-10-03_backlog_experiences_nuits_batch_8h.md).

> [!WARNING]
> **σ_noise n'est pas encore mesuré.** Toutes les décisions de cette nuit utilisent σ = 1,00, la valeur imposée par défaut. L'A/A de `ref12` est prévu en tête de la nuit 2. Les décisions ci-dessous restent **provisoires (dev)** jusqu'à `cmp_n2_aa`.

---

## 0. Résumé exécutif

| # | Constat | Chiffre clé | Statut |
|---|---|---|---|
| 1 | **Nouvelle baseline propre** : `ref12` sur `dev_all` (566 items) | ObjCat **72,94** · Q 77,96 · 5,25 s | Référence de toutes les décisions du backlog |
| 2 | **Gemma3n E4B seul bat `ref12`** | **ΔObjCat +2,63 [IC95 0,94 ; 4,38]**, ΔQ +3,44, p = 0,0012 (Holm sur 4) | **ADOPT provisoire (dev)** : Gemma3n gagne les 4 catégories |
| 3 | Le 7B seul fait jeu égal avec `ref12` | ΔObjCat −0,18 [−1,34 ; 0,97] | `ref12` route donc l'essentiel du GENERAL vers le 7B, qui est le moins bon membre |
| 4 | Le 3B seul régresse | ΔQ −9,89 | REJECT ; il ne sert plus que de *fast-path* |
| 5 | Le 27B seul : meilleure qualité, mais ObjCat effondré par la latence | ΔQ +3,09 · ΔObjCat **−21,40** · 41,7 s/item | REJECT en membre unique ; 382/566 items mesurés |
| 6 | **Le spéculatif 27B ne tient pas sa promesse** | draft 0.5B : latence −5 % (L12 annonçait −58 %) ; ngram : +1,5 % | `SPEC27 auto → off`. H-20261003-02 **REJECT** |
| 7 | **Oracle O1** (4 membres, 382 items) | oracle **+12,2** ; table statique **+4,0** ; routeur appris −0,6 | Plafond élevé, mais l'énoncé seul ne suffit pas à le capter |
| 8 | **Oracle à 3 membres** (7B / Gemma3n / 3B, 566 items) | oracle 82,59 (**+9,65**) ; table statique 75,83 (**+2,89**) ; routeur appris 72,54 (−0,40) | La meilleure table statique est « Gemma3n partout sauf CODE → 7B » |

**Décision principale** : le prochain candidat champion est **« Gemma3n-first »** : `GENERAL`, `RESEARCH` et `LONG_DOC` vers `gemma3n:e4b`, `CODE` vers `qwen2.5:7b`. La config est déjà générée dans `configs/o1_best_routes.json`. Elle est à mesurer en live sur `dev_all`, puis à confirmer une seule fois sur `holdout_fresh` (G3), avec la sonde G4 préalable. La table a été choisie *in-sample* sur `dev_all`. Comme elle se réduit à 4 choix discrets, le risque de sur-ajustement est faible, mais pas nul : c'est précisément le rôle du holdout.

---

## 1. Matrice des membres E2 sur `dev_all` (566 items, appariée contre `ref12`)

| Run | Membre | n | Qualité | **ObjCat** | Lat. moy. | p50 | p90 | Mots | Décision |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n1_ref12_devall` | `ref12` (routeur 7B + Gemma3n) | 566 | 77,96 | **72,94** | 5,25 s | 4,34 | 10,87 | 169 | baseline |
| `n1_mono7b_e2_devall` | qwen2.5:7b | 566 | 77,64 | 72,76 | 4,81 s | 4,13 | 10,28 | 160 | REJECT (égalité) |
| `n1_monogemma_e2_devall` | gemma3n:e4b | 566 | **81,40** | **75,57** | 6,04 s | 4,83 | 12,60 | 166 | **ADOPT provisoire** |
| `n1_mono3b_e2_devall` | qwen2.5:3b | 566 | 68,07 | 65,61 | 1,78 s | 1,24 | 4,16 | 112 | REJECT ⚠ régression |
| `n1_mono27b_e2_devall` | qwen3.8:27b Q4 | 382 | 77,48 | 47,52 | 41,68 s | 47,59 | 63,56 | 325 | REJECT (latence) |

**Duel Gemma3n vs `ref12`** : 248 victoires, 196 nuls, 122 défaites. Gemma3n gagne les 5 sous-datasets : helpful_base +9,8, koala +3,3, oasst +3,3, selfinstruct +1,0, vicuna +1,1.

Ses pires régressions sont des **refus de sécurité injustifiés** (`alpaca:260`, jeu de rôle juridique) et des erreurs factuelles ponctuelles (`alpaca:460` hallucine une directive reST, `alpaca:566` donne un test de puissance de 3 faux). Ce sont les cibles d'un éventuel garde-fou « refus → 7B ».

**Gagnant par catégorie d'objectif** : Gemma3n gagne les 4 catégories.

| Catégorie d'objectif | n | ObjCat Gemma3n | 2ᵉ meilleur |
|---|:---:|:---:|---|
| FAST_GENERAL | 389 | 72,70 | `ref12` 69,44 |
| CODE | 67 | 78,45 | 7B 78,15 |
| RESEARCH | 98 | 84,94 | `ref12` 84,53 |
| LONG_DOC | 12 | 76,13 | `ref12` 75,19 |

**Co-défaillance β(70)** sur les 382 items communs aux 4 membres : 11,3 % globalement, contre 0,40 % si les membres étaient indépendants. La corrélation moyenne des erreurs ρ̄ vaut 0,43, soit n_eff = 1,85 membre effectif sur 4. Les membres se trompent souvent ensemble. CODE est la catégorie la plus corrélée (β = 19,4 %), RESEARCH la moins (6,8 %).

## 2. Décodage spéculatif sur le 27B (H-20261003-02, `dev42[:12]`)

| Bras | Config serveur | Qualité | ObjCat | Lat. moy. | p50 | Δ lat. vs off |
|---|---|:---:|:---:|:---:|:---:|:---:|
| off | — | 80,08 | 53,47 | 42,06 s | 48,19 | — |
| ngram | `--spec-default` (ngram-mod, n_match 24) | 85,08 | 58,26 | 42,70 s | 51,19 | **+1,5 %** |
| draft | `configs/llama_preset_spec27_draft05.ini` (qwen2.5:0.5b) | 85,83 | 57,88 | 39,95 s | 40,30 | **−5,0 %** |

- **Critère pré-enregistré** : gain ≥ 25 % (latence ≤ 0,75× off). Il n'est atteint par aucun bras, d'où `SPEC27 auto → off` pour le 27B seul.
- **Qualité** : ΔQ de +5,0 et +5,75, mais INCONCLUSIVE (n = 12, IC95 contenant 0). Un effet sur la qualité n'est d'ailleurs pas attendu, puisque le spéculatif est sans perte en théorie. L'écart relève du bruit d'échantillonnage.
- **Lecture** : le −58 % de L12 n'est pas reproduit. Hypothèses à vérifier avant de clore définitivement la piste :
  - (a) le draft n'a pas été réellement attaché. À contrôler via `/props` ou le log de llama-server, en vérifiant `model-draft` dans le preset ;
  - (b) le taux d'acceptation de qwen2.5:0.5b sur les sorties de qwen3.8 est faible : le tokenizer est proche, mais les familles diffèrent ;
  - (c) L12 avait été mesuré sur des prompts plus courts et plus déterministes.
- **Décision** : **REJECT** du levier « spéculatif 27B » dans sa forme actuelle. Les étapes 27B des nuits 2 à 5 tournent en `off`, et leurs budgets sont recalés à ~42–58 s par item.

## 3. Oracle O1 et routeurs (H-20261003-01, offline, 0 GPU)

Script : [`work/o1_oracle_router.py`](../work/o1_oracle_router.py). Sorties :
- `output/2026-10-03_o1_oracle_routeur_dev_all.json` ;
- `configs/o1_best_routes.json` ;
- `configs/conformal_threshold.json`.

| Simulation (ObjCat, appariée) | 4 membres, 382 items | 3 membres (sans 27B), 566 items |
|---|:---:|:---:|
| `ref12` | 68,91 | 72,94 |
| **Oracle par item** (borne haute) | 81,12 (**+12,21**) | 82,59 (**+9,65**) |
| Meilleure table statique route → membre | 72,94 (**+4,03**) | 75,83 (**+2,89**) |
| Routeur appris sur l'énoncé seul (Naive Bayes, CV 5 plis) | 68,29 (−0,62 ; −5 % du gain oracle) | 72,54 (−0,40) |
| Escalade vers le 27B sur désaccord 7B/Gemma3n (top 20 %) | 65,88 (−3,03) | — |

Table statique à 3 membres : ObjCat par route du routeur `ref12`.

| Route `ref12` | n | 7B | **Gemma3n** | 3B | `ref12` | Choix |
|---|:---:|:---:|:---:|:---:|:---:|---|
| GENERAL | 412 | 69,71 | **72,87** | 64,17 | 69,55 | Gemma3n |
| RESEARCH | 104 | 81,35 | **84,88** | 68,19 | 83,46 | Gemma3n |
| LONG_DOC | 15 | 74,97 | **79,80** | 65,84 | 76,49 | Gemma3n |
| CODE | 35 | **82,12** | 77,95 | 74,77 | 80,12 | 7B |

Répartition de l'oracle à 3 membres : Gemma3n 246, 7B 167, 3B 153. Le 3B est le meilleur sur 27 % des items, surtout des questions fermées très courtes où sa latence paie.

**Verdict H-20261003-01** :
- Critère 1, oracle ≥ `ref12` + 3 : ✅ +12,2.
- Critère 2, routeur appris ≥ 30 % du gain : ❌ −5 %.
- **La famille « routeur appris sur l'énoncé » (B2) est abandonnée** comme prévu, du moins avec des descripteurs lexicaux et Naive Bayes.
- Le gain atteignable sans coût passe par la **table statique**, soit ~+2,9 à +4,0 ObjCat. Le reste du plafond (~+7 points) exige un signal *a posteriori* : désaccord, vérificateur, auto-évaluation. Le désaccord 7B/Gemma3n est faible comme prédicteur d'échec (AUROC = 0,63), et l'escalade vers le 27B coûte plus en latence qu'elle ne rapporte en qualité.

## 4. Conséquences sur le backlog

1. **Nouveau candidat « ref15 Gemma3n-first »** (`configs/o1_best_routes.json`) :
   - **live `dev_all`** à ajouter en nuit 2 ou en complément (~55 min) ;
   - puis G4 (`perturbation_probe --with-originals`) ;
   - puis confirmation `holdout_fresh` (une seule fois, G3) si l'ADOPT tient avec le σ de l'A/A.
2. **Nuit 2, variantes GENERAL** (`n2_gen_520t/650t/900t/t0/cod`) : elles portent sur la route GENERAL de `ref12`, qui est servie par le 7B. Le membre à optimiser est désormais Gemma3n. Il vaut mieux les rebaser sur Gemma3n avant de lancer la nuit 2, sans quoi elles optimisent un membre qui sera remplacé.
3. **Étapes 27B** (`n2_res_27b_devres`, `n2_code_27b600_devcode`, `ref13`) : sans spéculatif, à ~42–58 s par item, la route RESEARCH → 27B ne peut pas tenir son SLA de 30 s. H-20261003-03 est très probablement perdue d'avance. Il faut la garder pour la traçabilité ou la déprioriser au profit de ref15.
4. **Rattrapage 27B** : il reste 184 items de `dev_all` sans réponse 27B. La reprise `--run-id n1_mono27b_e2_devall` est automatique en nuit 5, pour ~2,5 h. Ce rattrapage n'est utile que pour compléter l'oracle à 4 membres : les conclusions des §1 et §3 n'en dépendent pas.
5. **σ_noise** : l'A/A `ref12` × 2 sur `dev92` de la nuit 2 est indispensable pour rendre les décisions de cette nuit définitives.

## 5. Traçabilité

| Élément | Valeur |
|---|---|
| Runs | `n1_spec27_{off,ngram,draft}_dev42l12`, `n1_ref12_devall`, `n1_mono{7b,gemma,3b,27b}_e2_devall` (`output/moa_runs/`) |
| Hypothèses | H-20261003-01 (O1) : critère 2 échoué, B2 abandonnée, table statique retenue · H-20261003-02 (spec 27B) : REJECT |
| Serveur | llama-server 8088, `-np 1`, `LLAMA_MODELS_MAX=2`, redémarré par le runner à chaque changement de mode spéculatif ; 0 repli, 0 erreur backend |
| Disque | 15,6 Go libres au lancement, 35 Go après le nettoyage de `~/.cache/huggingface` à 12 h 07, 31 Go en fin de nuit |
| Journal | `work/logs/night_01.log`, `work/logs/night_01_stdout.log`, `work/night_01_state.json` |
