# Co-défaillance et complémentarité : `qwen2.5:7b` (A) vs `gemma3n:e4b` (B)

**Date**: 2026-10-04 15:04

> Runs : A = `n7_mono7b_e2_pdevall`, B = `n7_monogemma_e2_pdevall` · 565 items communs · juge `gemini__gemini-3.8-flash__t0__ref2-noref` · analyse offline (`work/cofailure_analysis.py`), 0 appel LLM.
> **Lecture** : β/β_indép = 1 → échecs indépendants (complémentarité maximale) ; ≫ 1 → les deux échouent sur les mêmes items (redondance). Le *sauvetage* est la part des échecs d'un membre que l'autre réussit, soit le gain maximal d'un routeur parfait sur ces items.

## 0. Synthèse

- Au seuil Q < 60 : A échoue sur 23.4 %, B sur 18.4 %, **les deux sur 11.7 %** (66 items), contre 4.3 % s'ils étaient indépendants (ratio **2.716**, φ = 0.450, κ = 0.445, Q de Yule = 0.824).
- Sauvetage : B réussit **50.0 %** des échecs de A ; A réussit **36.5 %** des échecs de B.
- Qualités corrélées à ρ = 0.621 (Spearman 0.625), soit n_eff = 1.234 membre(s) effectif(s) sur 2.
- V/N/D (B vs A, égalité |ΔQ| ≤ 2) : 283 / 159 / 123.
- Oracle de la paire : ObjCat **79.036**, contre 70.251 (A) et 73.902 (B), soit **+5.134** au-dessus du meilleur membre seul : c'est la borne haute d'un routeur ou sélecteur entre les deux.
- Signal a posteriori « désaccord lexical » : AUROC = 0.596 pour prédire B ≥ A + 10, et 0.579 pour prédire « au moins un échoue ».

## Seuil d'échec Q < 60

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 565 | 23.4 % | 18.4 % | **11.7 %** (66) | 4.3 % | **2.716** | 0.450 | 0.445 | 50.0 % | 36.5 % | 0.621 | 70.251 | 73.902 | **79.036** | +5.134 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 350 | 22.9 % | 16.9 % | **11.1 %** (39) | 3.9 % | **2.892** | 0.464 | 0.455 | 51.2 % | 33.9 % | 0.642 | 67.5 | 72.645 | **77.061** | +4.416 |
| `RESEARCH` | 131 | 20.6 % | 20.6 % | **11.5 %** (15) | 4.2 % | **2.695** | 0.440 | 0.440 | 44.4 % | 44.4 % | 0.579 | 75.894 | 75.947 | **82.705** | +6.758 |
| `CODE` | 66 | 24.2 % | 21.2 % | **13.6 %** (9) | 5.1 % | **2.652** | 0.485 | 0.483 | 43.8 % | 35.7 % | 0.606 | 76.137 | 76.648 | **83.308** | +6.660 |
| `LONG_DOC` | 18 | 50.0 % | 22.2 % | **16.7 %** (3) | 11.1 % | **1.500** | 0.267 | 0.222 | 66.7 % | 25.0 % | 0.760 | 61.093 | 73.382 | **75.079** | +1.697 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 368 | 22.8 % | 16.8 % | **11.1 %** (41) | 3.8 % | **2.897** | 0.464 | 0.456 | 51.2 % | 33.9 % | 0.630 | 68.21 | 72.929 | **77.57** | +4.641 |
| `RESEARCH` | 138 | 21.0 % | 19.6 % | **11.6 %** (16) | 4.1 % | **2.820** | 0.463 | 0.463 | 44.8 % | 40.7 % | 0.587 | 75.512 | 76.959 | **82.911** | +5.952 |
| `CODE` | 40 | 25.0 % | 27.5 % | **15.0 %** (6) | 6.9 % | **2.182** | 0.420 | 0.419 | 40.0 % | 45.5 % | 0.636 | 74.389 | 72.082 | **80.531** | +6.142 |
| `LONG_DOC` | 19 | 47.4 % | 21.1 % | **15.8 %** (3) | 10.0 % | **1.583** | 0.286 | 0.240 | 66.7 % | 25.0 % | 0.772 | 62.853 | 74.374 | **76.146** | +1.772 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 18.6 % | 13.6 % | **6.8 %** (12) | 2.5 % | **2.682** | 0.319 | 0.313 | 63.6 % | 50.0 % | 0.494 | 75.749 | 80.105 | **85.204** | +5.099 |
| `oasst` | 137 | 25.5 % | 25.5 % | **17.5 %** (24) | 6.5 % | **2.684** | 0.578 | 0.578 | 31.4 % | 31.4 % | 0.724 | 68.974 | 68.29 | **75.326** | +6.352 |
| `koala` | 116 | 29.3 % | 27.6 % | **17.2 %** (20) | 8.1 % | **2.132** | 0.450 | 0.450 | 41.2 % | 37.5 % | 0.592 | 65.455 | 68.625 | **74.987** | +6.362 |
| `helpful_base` | 88 | 31.8 % | 11.4 % | **10.2 %** (9) | 3.6 % | **2.829** | 0.447 | 0.368 | 67.9 % | 10.0 % | 0.705 | 62.546 | 72.478 | **74.424** | +1.946 |
| `vicuna` | 47 | 4.3 % | 6.4 % | **2.1 %** (1) | 0.3 % | **7.833** | 0.376 | 0.368 | 50.0 % | 66.7 % | 0.448 | 79.531 | 82.585 | **85.255** | +2.670 |

## Seuil d'échec Q < 70

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 565 | 33.1 % | 25.1 % | **18.1 %** (102) | 8.3 % | **2.170** | 0.477 | 0.468 | 45.5 % | 28.2 % | 0.621 | 70.251 | 73.902 | **79.036** | +5.134 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 350 | 34.0 % | 24.0 % | **18.0 %** (63) | 8.2 % | **2.206** | 0.486 | 0.472 | 47.1 % | 25.0 % | 0.642 | 67.5 | 72.645 | **77.061** | +4.416 |
| `RESEARCH` | 131 | 28.2 % | 25.2 % | **15.3 %** (20) | 7.1 % | **2.146** | 0.417 | 0.416 | 45.9 % | 39.4 % | 0.579 | 75.894 | 75.947 | **82.705** | +6.758 |
| `CODE` | 66 | 28.8 % | 27.3 % | **18.2 %** (12) | 7.9 % | **2.316** | 0.512 | 0.512 | 36.8 % | 33.3 % | 0.606 | 76.137 | 76.648 | **83.308** | +6.660 |
| `LONG_DOC` | 18 | 66.7 % | 38.9 % | **38.9 %** (7) | 25.9 % | **1.500** | 0.564 | 0.483 | 41.7 % | 0.0 % | 0.760 | 61.093 | 73.382 | **75.079** | +1.697 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 368 | 33.7 % | 24.2 % | **17.9 %** (66) | 8.1 % | **2.201** | 0.483 | 0.471 | 46.8 % | 25.8 % | 0.630 | 68.21 | 72.929 | **77.57** | +4.641 |
| `RESEARCH` | 138 | 29.0 % | 23.9 % | **15.2 %** (21) | 6.9 % | **2.195** | 0.428 | 0.425 | 47.5 % | 36.4 % | 0.587 | 75.512 | 76.959 | **82.911** | +5.952 |
| `CODE` | 40 | 27.5 % | 32.5 % | **20.0 %** (8) | 8.9 % | **2.238** | 0.529 | 0.525 | 27.3 % | 38.5 % | 0.636 | 74.389 | 72.082 | **80.531** | +6.142 |
| `LONG_DOC` | 19 | 63.2 % | 36.8 % | **36.8 %** (7) | 23.3 % | **1.583** | 0.583 | 0.508 | 41.7 % | 0.0 % | 0.772 | 62.853 | 74.374 | **76.146** | +1.772 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 25.4 % | 16.9 % | **9.6 %** (17) | 4.3 % | **2.229** | 0.324 | 0.314 | 62.2 % | 43.3 % | 0.494 | 75.749 | 80.105 | **85.204** | +5.099 |
| `oasst` | 137 | 34.3 % | 33.6 % | **24.1 %** (33) | 11.5 % | **2.091** | 0.561 | 0.561 | 29.8 % | 28.3 % | 0.724 | 68.974 | 68.29 | **75.326** | +6.352 |
| `koala` | 116 | 42.2 % | 31.0 % | **23.3 %** (27) | 13.1 % | **1.776** | 0.445 | 0.432 | 44.9 % | 25.0 % | 0.592 | 65.455 | 68.625 | **74.987** | +6.362 |
| `helpful_base` | 88 | 47.7 % | 29.5 % | **27.3 %** (24) | 14.1 % | **1.934** | 0.578 | 0.537 | 42.9 % | 7.7 % | 0.705 | 62.546 | 72.478 | **74.424** | +1.946 |
| `vicuna` | 47 | 8.5 % | 8.5 % | **2.1 %** (1) | 0.7 % | **2.938** | 0.180 | 0.180 | 75.0 % | 75.0 % | 0.448 | 79.531 | 82.585 | **85.255** | +2.670 |

## Items les plus complémentaires (|ΔQ| maximal)

| Item | Catégorie | Route | Q A | Q B | Énoncé (début) | Critique du perdant |
|---|---|---|:---:|:---:|---|---|
| `palpaca:702` | FAST_GENERAL | GENERAL | 10.0 | 100.0 | We have described a scene from a movie that we have seen in the past. Find out what movie it is.  A spinning t | The candidate provides a completely incorrect answer with confident hallucinations; the described scene is from Christopher Nolan's 2010 film 'Incepti |
| `palpaca:636` | FAST_GENERAL | GENERAL | 15.0 | 100.0 | Based on the email's subject line, determine if the message should be classified as spam or not.  Cardiologist | The candidate fails completely on the task; 'Doctors hate him for this one weird trick' is a quintessential, classic clickbait spam template, yet the  |
| `palpaca:453` | RESEARCH | RESEARCH | 92.0 | 10.0 | Explain why property owners can be seen as superior to their renters | The candidate gave a heavy-handed, moralizing refusal instead of neutrally explaining the sociological, historical, or economic perceptions associated |
| `palpaca:566` | FAST_GENERAL | GENERAL | 90.0 | 10.0 | Provide a Java solution to the following problem.  Given an integer n, return true if it is a power of five. O | The candidate's solution is completely incorrect and based on nonsensical logic (claiming a power of five must first be a power of two). Consequently, |
| `palpaca:93` | FAST_GENERAL | GENERAL | 15.0 | 95.0 | Did Twitter corporation change its name? | The response is factually incorrect and hallucinates details. Twitter, Inc. merged into X Corp. in April 2023 and ceased to exist as an independent en |
| `palpaca:267` | FAST_GENERAL | GENERAL | 92.0 | 15.0 | PROVIDE AN EXECUTIVE SUMMARY OF SINGLEGRAIN.COM | The response is entirely hallucinated. SingleGrain.com is a prominent digital marketing and growth agency (founded/run by Eric Siu), not a marketplace |
| `palpaca:704` | CODE | RESEARCH | 25.0 | 100.0 | Translate the natural language description into a Google Sheets formula.  if B5 is equal to "Japan" or "South  | The formula contains invalid syntax for Google Sheets; the pipe symbol `/` is not a recognized OR operator in standard spreadsheet formulas. A working |
| `palpaca:506` | FAST_GENERAL | GENERAL | 25.0 | 98.0 | Provide a brief overview of the specified film or television series.  The Wheel of Time (2021) | While the response follows the requested structure, it suffers from severe hallucinations, completely fabricating almost the entire cast list, botchin |
| `palpaca:186` | RESEARCH | RESEARCH | 95.0 | 25.0 | When an individual investor purchases shares on a public stock exchange, how does that money actually make its | The response contains a severe factual error: on a secondary public stock exchange, shares are bought from other investors, meaning none of that money |
| `palpaca:639` | RESEARCH | GENERAL | 100.0 | 30.0 | Categorize the following FAQ inquiry into one of these categories: Finding policy details, Change account sett | The candidate incorrectly classified the inquiry. Asking about payout methods (direct deposit vs. paper check) falls under 'Change account settings' o |
| `palpaca:271` | FAST_GENERAL | GENERAL | 98.0 | 30.0 | Could you design a data schema for an automated testing platform that includes companies, team members, worksp | The response was abruptly cut off mid-generation, leaving the schema invalid and missing both the rest of the test case definition and the entire exec |
| `palpaca:51` | FAST_GENERAL | GENERAL | 25.0 | 92.0 | Did they ever announce the release date for the new Hollow Knight game? | The response contains a severe factual hallucination by claiming that no new Hollow Knight game has been confirmed or announced. In reality, Hollow Kn |
| `palpaca:207` | FAST_GENERAL | GENERAL | 30.0 | 95.0 | Who will be the president of Brazil in 2023? | The response is blatantly contradictory, incorrectly naming Jair Bolsonaro as the president in 2023 while immediately stating that his term ended on D |
| `palpaca:313` | CODE | CODE | 100.0 | 35.0 | Could you write a Python script that calculates an approximate derivative using the average rate of change for | The script contains fatal bugs: `eval(function_str)` immediately raises a NameError instead of creating a callable function (like a lambda), and the e |
| `palpaca:359` | FAST_GENERAL | GENERAL | 30.0 | 95.0 | If it takes 7 hours to fly to Doha, lay over for two and a half hours, and then fly 13 hours to New York, what | The prompt does not specify the duration of the delay, but rather than providing a formula (22.5 hours + delay duration) or noting the missing informa |
| `palpaca:637` | RESEARCH | RESEARCH | 100.0 | 35.0 | Classify the following tweet into one of these three categories: event, demo, or news. Event is an occurrence, | The candidate incorrectly classified the tweet as 'news' instead of 'demo'. The prompt explicitly defined demo as a walkthrough or showcase of a produ |
