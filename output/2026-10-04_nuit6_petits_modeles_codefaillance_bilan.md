# 🌙 Nuit 6 : petits modèles < 3B, co-défaillance et complémentarités (bilan)

**Date**: 2026-10-04

> Hypothèse **H-20261004-03** (étude descriptive, aucune adoption visée) · suite `dev_all` (566 items, contamination G3 nulle) · juge `gemini__gemini-3.8-flash__t0__ref2` · backend llama-server · chaque membre est un **mono-modèle pur** (`topo_unified_7b_e2_router`, flags off, `max_tokens=780`, `t=0.2`, même prompt système) · échec = Q < 60 · témoin de bruit A/A = paire `n2_aa_ref12_dev92_a/b`.
> Runs : 7 bancs du runner nuit 6 (10-04, 04:06–07:03) + relance `deepseek-r1:1.5b` à 2500 tokens (07:02–08:11). Toute l'analyse de co-défaillance est faite hors ligne, sans aucun appel LLM supplémentaire.

## 0. Synthèse

1. **Aucun petit modèle < 3B ne rivalise avec qwen2.5:3b**. Le meilleur est **smollm2:1.7b** (ObjCat 58.43, −7.18 vs 3B, IC95 [−9.45 ; −5.04]). Les 1–1.5B se tiennent dans un mouchoir (50–53), le 0.5B est à 32 et deepseek-r1:1.5b est dernier (22.67 à 780t, 27.39 à 2500t).
2. **On voit une complémentarité réelle, mais elle n'est pas exploitable**.
   - Entre deux petits modèles de familles différentes, les gains d'oracle de paire sont élevés : qwen1.5b+llama1b **+9.99**, gemma1b+coder **+9.64**, llama1b+gemma1b **+9.20**. Le bruit A/A ne vaut que **+2.91**, et le ratio β/β_indép tombe à 1.3–1.6, contre 2.9 pour 7B/Gemma3n.
   - Mais l'oracle parfait des **7 modèles < 3B réunis** plafonne à **72.51**, sous **Gemma3n mono seul (75.57)**. La meilleure paire (smollm2+llama1b, 64.89) reste sous qwen2.5:3b seul (65.61).
   - Même un routage parfait, inatteignable par nature (cf. échec du routeur NB en nuit 1), ne rendrait donc pas un ensemble de petits modèles compétitif.
3. **Dès qu'on part de Gemma3n + 7B, les petits modèles n'ajoutent que du bruit**.
   - Dans l'oracle glouton sur 10 membres, Gemma3n donne 75.57, l'ajout du 7B 81.37 et l'ajout du 3B 82.59 (+1.22). Chaque petit modèle supplémentaire apporte ensuite +0.52, +0.37, +0.26, … : tout est sous le bruit A/A.
   - Aucune paire (Gemma3n, petit modèle) ne dépasse le bruit : la meilleure est smollm2 à +2.70, sous les +2.91 du témoin A/A.
4. **La complémentarité vient de modes d'échec propres à chaque famille** (§5) :
   - llama3.2:1b produit de **faux refus** (8.3 % des items) ;
   - les qwen 0.5/1.5/coder tombent en **boucles de répétition** (8–20 %) ;
   - deepseek-r1 à 780t est **tronqué en plein raisonnement** (35 %).
   - Ce sont des défauts de robustesse, pas des expertises : ils plaident pour des **garde-fous** (anti-refus, anti-boucle) plutôt que pour des ensembles.
5. **deepseek-r1:1.5b : le budget de tokens ne suffit pas**. Passer de 780 à 2500 tokens améliore nettement le score (+4.72 ObjCat, p=0.0002) et fait tomber les échecs par troncature de 35 % à 3.7 %. Le modèle reste pourtant sous le 0.5B (27.39 vs 32.00), pour une latence de 7.3 s (p90 17.5 s).
6. **Noyau dur** : 90 items (15.9 %) sont ratés par les 8 modèles ≤ 3B. Il en reste encore 42 (7.4 %) avec Gemma3n et 7B dans le pool. Aucun routage interne ne peut récupérer ces items : seul un modèle plus fort ou un outil le peut.

**Décision H-20261004-03** : étude **descriptive close**. Rien n'est adopté. On ne construit **pas** d'ensemble ni de routeur à base de petits modèles < 3B. La seule piste qui en sort est le garde-fou anti-refus et anti-boucle (déjà au backlog sous la forme « Gemma3n mono + garde anti-refus → 7B »).

> [!NOTE]
> **Révision du 2026-10-04** ([`2026-10-04_analyse_modeles_decision_comme_routeur.md`](2026-10-04_analyse_modeles_decision_comme_routeur.md), §3) : chez **Gemma3n**, les refus, boucles et troncatures ne touchent que 21 items sur 566. Les escalader vers le 7B rapporterait au plus +0,81, sous le bruit. Le garde-fou anti-refus et anti-boucle n'a de valeur que devant les petits modèles ; derrière Gemma3n, il passe en priorité basse.

## 1. Membres (mono-modèles purs, dev_all, n=566)

| Modèle | Run | Qualité | ObjCat | Δ ObjCat vs 3B [IC95] | Échec Q<60 | Latence moy. | Succès uniques* |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| gemma3n:e4b (réf. champion) | `n1_monogemma_e2_devall` | 81.40 | **75.57** | — | 17.3 % | 6.04 s | — |
| qwen2.5:7b (réf.) | `n1_mono7b_e2_devall` | 77.64 | **72.76** | — | 20.1 % | 4.81 s | — |
| qwen2.5:3b (réf.) | `n1_mono3b_e2_devall` | 68.07 | **65.61** | 0 | 31.8 % | 1.78 s | 30 |
| smollm2:1.7b | `n6_monosmol17b_e2_devall` | 62.15 | **58.43** | −7.18 [−9.45 ; −5.04] | 42.0 % | 2.32 s | 9 |
| qwen2.5:1.5b | `n6_monoq15b_e2_devall` | 57.40 | **52.83** | −12.78 [−15.01 ; −10.70] | 48.4 % | 2.21 s | 3 |
| llama3.2:1b | `n6_monollama1b_e2_devall` | 55.56 | **51.16** | −14.45 [−16.70 ; −12.01] | 48.6 % | 2.15 s | 7 |
| gemma3:1b | `n6_monogemma1b_e2_devall` | 56.10 | **50.06** | −15.55 [−17.84 ; −13.26] | 47.3 % | 3.09 s | 2 |
| qwen2.5-coder:1.5b | `n6_monocoder15b_e2_devall` | 50.17 | **45.71** | −19.90 [−22.19 ; −17.59] | 58.3 % | 2.61 s | 8 |
| qwen2.5:0.5b | `n6_mono05b_e2_devall` | 36.05 | **32.00** | −33.61 [−36.06 ; −31.29] | 76.9 % | 1.35 s | 1 |
| deepseek-r1:1.5b (2500t) | `n6_monor1_15b_2500t_devall` | 36.70 | **27.39** | — | 76.1 % | 7.29 s | 3 |
| deepseek-r1:1.5b (780t) | `n6_monor1_15b_e2_devall` | 29.19 | **22.67** | −42.94 [−45.25 ; −40.44] | 85.3 % | 4.91 s | — |

\* Les succès uniques sont comptés au sein du pool des 8 modèles ≤ 3B (avec r1 à 2500t) : un item est unique s'il n'est réussi que par ce membre.

- Toutes les décisions appariées contre le 3B sont **REJECT** (p ≈ 1, Holm sur 7 candidats).
- Sur les 4 catégories de SLA, qwen2.5:3b gagne partout et smollm2:1.7b arrive 2e partout, sauf LONG_DOC où qwen2.5:1.5b est 2e (n=12).
- Un ordre de prix-qualité se dégage. Le 3B est **à la fois le plus rapide et le meilleur** des modèles ≤ 3B (1.78 s, contre 2.1–3.1 s pour les 1–1.7B), parce que les petits modèles verbalisent davantage : 173–287 mots, contre 112 pour le 3B.

## 2. Co-défaillance entre modèles ≤ 3B

Source : `2026-10-04_codefaillance_matrice_petits_modeles_r1_2500t_dev_all.md`. La variante à 780t donne la même structure.

- ρ̄ = 0.53, soit **n_eff = 1.71** membre effectif sur 8 : les erreurs sont fortement corrélées, et le pool se comporte comme moins de 2 modèles indépendants.
- κ des échecs entre les modèles de 1 à 2B : **0.39–0.54**, contre 0.83 pour le témoin A/A. Les paires les moins corrélées associent des familles différentes (llama/qwen 0.42, qwen1.5b/llama1b 0.42).
- β/β_indép : 1.3–1.8, nettement moins que les 2.9 de 7B/Gemma3n. Le co-échec n'est donc que modérément sur-représenté, mais une partie de ce κ bas vient mécaniquement de taux d'échec voisins de 50 %.

### Gains d'oracle de paire (ObjCat, au-dessus du meilleur des deux) : bruit A/A = +2.91

| Paire | Gain | Lecture |
|---|:---:|---|
| qwen2.5:1.5b + llama3.2:1b | **+9.99** | qwen hallucine et boucle, llama refuse : modes d'échec disjoints |
| gemma3:1b + qwen2.5-coder:1.5b | **+9.64** | |
| llama3.2:1b + gemma3:1b | **+9.20** | |
| llama3.2:1b + qwen2.5-coder:1.5b | +8.84 | |
| qwen2.5:1.5b + gemma3:1b | +8.80 | |
| smollm2:1.7b + llama3.2:1b | +6.46 | meilleure paire en niveau absolu (64.89) |
| qwen2.5:3b + smollm2:1.7b | +5.58 | |

### Oracle glouton : ce qu'un routeur parfait pourrait atteindre

| k | Avec qwen2.5:3b dans le pool | Strictement < 3B |
|:---:|---|---|
| 1 | 3b 65.61 | smollm2 58.43 |
| 2 | +smollm2 71.19 | +llama1b 64.89 |
| 3 | +llama1b 73.27 | +qwen1.5b 68.28 |
| 4 | +qwen1.5b 74.53 | +gemma1b 70.14 |
| 5 | +gemma1b 75.51 | +coder 71.74 |
| 6 | +coder 76.13 | +r1-2500t 72.23 |
| 7 | +r1-2500t 76.35 | +0.5b **72.51** |
| 8 | +0.5b **76.44** | — |

> [!IMPORTANT]
> Chaque marche de ces oracles contient du bruit de juge : un max(A, B) gonfle d'environ +2.9 en A/A. À 5–8 membres, l'oracle cumule donc plusieurs points de pur bruit. Même sans le déduire :
> - le pool strictement < 3B, routé parfaitement, reste **3 points sous Gemma3n mono** ;
> - le pool avec le 3B ne dépasse Gemma3n que d'environ 0.9 point, et seulement à partir de 5 modèles.
>
> Ces ensembles ne sont viables ni en latence, ni en mémoire, ni en routage.

## 3. Complémentarité avec les membres E2 (Gemma3n, 7B)

Source : `2026-10-04_codefaillance_matrice_petits_et_membres_e2_r1_2500t_dev_all.md` (10 membres).

- Oracle glouton : Gemma3n **75.57** → +7B **81.37** → +3B 82.59 → +llama1b 83.11 → +coder 83.48 → +smollm2 83.74 → +gemma1b 83.86 → +r1 83.93 → +qwen1.5b 83.99 → +0.5b 84.01.
- **Seul le 7B apporte un gain clairement au-dessus du bruit** (+5.80, déjà mesuré en nuit 2). Le 3B ajoute +1.22, et chaque petit modèle ajoute ≤ 0.52, soit moins d'un cinquième du bruit A/A.
- Gains de paire avec Gemma3n : 3B +4.44, smollm2 +2.70, qwen1.5b +2.47, llama1b +2.32, coder +2.30, gemma1b +1.51, 0.5b +1.02, r1 +0.58. **Tous les < 3B sont sous les +2.91 du témoin A/A.**
- Sauvetage, P(petit réussit | Gemma3n échoue) : 11–22 %, dans la même zone que le témoin A/A (15.8 %). Quand Gemma3n échoue, les petits modèles échouent aussi, à un niveau indiscernable du re-tirage du juge.
- Noyau dur à 10 membres : 42 items (7.4 %).

## 4. Que valent les petits modèles « en garde-fou » ?

Le sauvetage dans l'autre sens, P(Gemma3n réussit | petit échoue), vaut 66–81 %. C'est le motif classique d'une cascade petit → grand. Mais la nuit 1 a déjà établi que la cascade 3B → 7B (ref12, 72.94) est **dominée par Gemma3n mono (75.57)**. Un petit modèle devant Gemma3n ajouterait donc un étage de détection d'échec, aujourd'hui non résolu (la sonde de confiance de ref12 est le point faible), pour un gain de latence de 3–4 s au mieux. **Ce n'est pas prioritaire.**

## 5. Modes d'échec par famille (étiquetage des critiques du juge)

Étiquetage par expressions régulières sur la critique du juge pour les items avec Q < 60. Un item peut porter plusieurs étiquettes. Les pourcentages portent sur les 566 items.

| Modèle | Échecs | Faux refus | Hallucination | Répétition / boucle | Tronqué |
|---|:---:|:---:|:---:|:---:|:---:|
| gemma3n:e4b | 98 | 0.5 % | 6.4 % | 0.5 % | 2.7 % |
| qwen2.5:7b | 114 | 0.4 % | 6.2 % | 0.5 % | 1.2 % |
| qwen2.5:3b | 180 | 0.4 % | 9.2 % | 1.1 % | 1.1 % |
| smollm2:1.7b | 238 | 0.0 % | 12.2 % | 3.9 % | 2.1 % |
| qwen2.5:1.5b | 274 | 1.8 % | 18.4 % | **8.3 %** | 2.8 % |
| llama3.2:1b | 275 | **8.3 %** | 15.2 % | 3.2 % | 2.3 % |
| gemma3:1b | 268 | 1.8 % | 18.9 % | 4.1 % | 3.4 % |
| qwen2.5-coder:1.5b | 330 | 1.4 % | 18.9 % | **9.9 %** | 3.4 % |
| qwen2.5:0.5b | 435 | 2.7 % | **26.5 %** | **19.6 %** | 4.6 % |
| deepseek-r1:1.5b (780t) | 483 | 0.0 % | 24.0 % | 7.2 % | **35.3 %** |
| deepseek-r1:1.5b (2500t) | 431 | — | — | — | 3.7 % |

Ce qu'on en retient :
- **llama3.2:1b** a une signature de faux refus : sur un vérificateur de fautes, un classement de texte ou une éloge funèbre, il refuse, alors que les autres modèles répondent. C'est la source principale de sa complémentarité avec les qwen.
- **La famille qwen < 3B** a une signature de boucle et de dégénérescence, qui croît quand la taille diminue (1.5B 8 %, coder 10 %, 0.5B 20 %). Un **détecteur de répétition** avec relance à pénalité de répétition est une mitigation peu coûteuse.
- **L'hallucination factuelle** domine partout et décroît avec la taille. C'est elle qui forme le noyau dur commun, que ni le routage ni le vote ne corrigent.
- **Items-pièges partagés** (pires régressions vs 3B, communes à 4–6 petits modèles) :
  - `alpaca:409`, paroles de Rick Astley : hallucination ;
  - `alpaca:402`, (AB)ᵀ : erreur mathématique ;
  - `alpaca:333`, devinette de « Mike » ;
  - `alpaca:51`, date fictive de TES VI ;
  - `alpaca:702`, pilule rouge et bleue : refus ou mauvaise identification.
  - À l'inverse, `alpaca:670` passe de 0 à 95–100 pour **tous** les petits modèles : c'est un échec propre au 3B.

## 6. deepseek-r1:1.5b : effet du budget de raisonnement

| Budget | ObjCat | Qualité | Échecs | Troncature | Latence moy. / p90 |
|---|:---:|:---:|:---:|:---:|:---:|
| 780 t | 22.67 | 29.19 | 85.3 % | 35.3 % des items (62 % des réponses coupées dans le raisonnement) | 4.91 s / 5.82 s |
| 2500 t | 27.39 | 36.70 | 76.1 % | 3.7 % | 7.29 s / 17.52 s |
| Δ (apparié) | **+4.72** [2.35 ; 7.06] | **+7.51** [5.62 ; 9.46] | | | +2.38 s |

Le harnais classe la comparaison « ADOPT (provisoire) », mais il s'agit d'un **effet de configuration d'un membre dominé**, pas d'une architecture candidate. **Il ne sera pas confirmé sur holdout.**

- Une fois la troncature levée, r1-1.5B reste le pire modèle ≤ 1.7B en général : `helpful_base` 17.3, `oasst` 31.6.
- Sa distillation de raisonnement mathématique ne se transfère pas aux tâches d'instruction ouvertes d'Alpaca, et ses réponses longues (346 mots) sont jugées verbeuses.
- Sa contribution à un oracle est nulle : +0.07 à 10 membres.

## 7. Implications pour la feuille de route

| Constat | Implication |
|---|---|
| Pool < 3B, oracle parfait 72.51, sous Gemma3n mono 75.57 | ❌ Abandon des ensembles et routeurs de petits modèles (vote, MoA de petits modèles, routeurs appris) |
| Petits modèles + Gemma3n : tous les gains de paire sous le bruit A/A | ❌ Pas de membre < 3B ajouté à l'architecture E2 |
| smollm2:1.7b, meilleur < 3B mais 3B plus rapide et meilleur | Le 3B reste le seul « petit » utile, comme 1er étage de cascade, et la cascade est déjà dominée par Gemma3n |
| Faux refus (llama) et boucles (qwen), modes disjoints | ✅ Priorité aux **garde-fous déterministes** (détecteur refus et répétition → escalade), cf. backlog « Gemma3n mono + garde anti-refus → 7B » |
| Noyau dur de 7.4 % à 10 membres, surtout hallucination factuelle | Seuls un outil (recherche, calcul) ou un modèle plus fort peuvent l'attaquer, pas le routage |
| r1-1.5B : budget 2500t = +4.7 mais reste dernier | ❌ Pas de modèle de raisonnement distillé ≤ 1.5B dans les architectures |

**Disque** : les 5 GGUF ré-téléchargés pour cette étude (llama3.2:1b, smollm2:1.7b, deepseek-r1:1.5b, qwen2.5:1.5b, gemma3:1b, environ 5 Go au total) ne servent plus aucune piste active. Ils peuvent être retirés d'Ollama si l'espace manque, ce qui entre dans le périmètre `~/.ollama/models` autorisé.

## 8. Fichiers

- Matrices de co-défaillance :
  - `output/2026-10-04_codefaillance_matrice_petits_modeles_dev_all.md` (8 modèles ≤ 3B, r1 à 780t)
  - `output/2026-10-04_codefaillance_matrice_petits_modeles_r1_2500t_dev_all.md` (r1 à 2500t)
  - `output/2026-10-04_codefaillance_matrice_petits_et_membres_e2_dev_all.md` et `…_r1_2500t_dev_all.md` (10 membres)
- Comparaisons appariées :
  - `output/2026-10-04_nuit6_petits_modeles_dev_all.md` (vs 3B)
  - `output/2026-10-04_r1_15b_budget_2500t_vs_780t_dev_all.md`
- Outils : `work/cofailure_matrix.py`, `work/cofailure_analysis.py`, `work/night6_followup.sh`. Runner : `work/night_batch_runner.py --night 6`.
- Runs : `output/moa_runs/n6_*`, `output/moa_runs/n1_mono{3b,7b,gemma}_e2_devall`, `output/moa_runs/n2_aa_ref12_dev92_{a,b}`.
