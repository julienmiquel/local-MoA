# Co-défaillance et complémentarité : `qwen2.5:7b` (A) vs `gemma3n:e4b` (B)

**Date**: 2026-10-03

> Runs : A = `n1_mono7b_e2_devall`, B = `n1_monogemma_e2_devall` · 566 items communs · juge `gemini__gemini-3.8-flash__t0__ref2` · analyse offline (`work/cofailure_analysis.py`), 0 appel LLM.
> **Lecture** : β/β_indép = 1 → échecs indépendants (complémentarité maximale) ; ≫ 1 → les deux échouent sur les mêmes items (redondance). Le *sauvetage* est la part des échecs d'un membre que l'autre réussit, soit le gain maximal d'un routeur parfait sur ces items.

## 0. Synthèse

- Au seuil Q < 60 : A échoue sur 20.1 %, B sur 17.3 %, **les deux sur 10.1 %** (57 items), contre 3.5 % s'ils étaient indépendants (ratio **2.888**, φ = 0.434, κ = 0.432, Q de Yule = 0.819).
- Sauvetage : B réussit **50.0 %** des échecs de A ; A réussit **41.8 %** des échecs de B.
- Qualités corrélées à ρ = 0.549 (Spearman 0.523), soit n_eff = 1.291 membre(s) effectif(s) sur 2.
- V/N/D (B vs A, égalité |ΔQ| ≤ 2) : 252 / 186 / 128.
- Oracle de la paire : ObjCat **81.37**, contre 72.758 (A) et 75.572 (B), soit **+5.798** au-dessus du meilleur membre seul : c'est la borne haute d'un routeur ou sélecteur entre les deux.
- Signal a posteriori « désaccord lexical » : AUROC = 0.585 pour prédire B ≥ A + 10, et 0.620 pour prédire « au moins un échoue ».

## Seuil d'échec Q < 60

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 566 | 20.1 % | 17.3 % | **10.1 %** (57) | 3.5 % | **2.888** | 0.434 | 0.432 | 50.0 % | 41.8 % | 0.549 | 72.758 | 75.572 | **81.37** | +5.798 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 389 | 22.6 % | 18.0 % | **10.8 %** (42) | 4.1 % | **2.652** | 0.418 | 0.414 | 52.3 % | 40.0 % | 0.553 | 69.304 | 72.7 | **78.652** | +5.952 |
| `RESEARCH` | 98 | 9.2 % | 10.2 % | **5.1 %** (5) | 0.9 % | **5.444** | 0.476 | 0.476 | 44.4 % | 50.0 % | 0.334 | 82.813 | 84.937 | **90.159** | +5.222 |
| `CODE` | 67 | 20.9 % | 22.4 % | **13.4 %** (9) | 4.7 % | **2.871** | 0.517 | 0.516 | 35.7 % | 40.0 % | 0.663 | 78.149 | 78.446 | **84.34** | +5.894 |
| `LONG_DOC` | 12 | 25.0 % | 25.0 % | **8.3 %** (1) | 6.2 % | **1.333** | 0.111 | 0.111 | 66.7 % | 66.7 % | 0.519 | 72.516 | 76.133 | **81.123** | +4.990 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 412 | 22.6 % | 18.4 % | **11.2 %** (46) | 4.2 % | **2.681** | 0.432 | 0.428 | 50.5 % | 39.5 % | 0.557 | 69.712 | 72.866 | **78.861** | +5.995 |
| `RESEARCH` | 104 | 11.5 % | 10.6 % | **6.7 %** (7) | 1.2 % | **5.515** | 0.561 | 0.560 | 41.7 % | 36.4 % | 0.446 | 81.353 | 84.88 | **89.007** | +4.127 |
| `CODE` | 35 | 17.1 % | 22.9 % | **8.6 %** (3) | 3.9 % | **2.188** | 0.294 | 0.289 | 50.0 % | 62.5 % | 0.605 | 82.124 | 77.947 | **87.164** | +5.040 |
| `LONG_DOC` | 15 | 20.0 % | 20.0 % | **6.7 %** (1) | 4.0 % | **1.667** | 0.167 | 0.167 | 66.7 % | 66.7 % | 0.570 | 74.968 | 79.802 | **83.812** | +4.010 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 14.7 % | 15.3 % | **6.8 %** (12) | 2.2 % | **3.026** | 0.357 | 0.357 | 53.8 % | 55.6 % | 0.436 | 80.041 | 79.644 | **86.964** | +6.923 |
| `oasst` | 137 | 25.5 % | 20.4 % | **11.7 %** (16) | 5.2 % | **2.237** | 0.367 | 0.363 | 54.3 % | 42.9 % | 0.568 | 69.14 | 73.028 | **79.508** | +6.480 |
| `koala` | 116 | 21.6 % | 21.6 % | **13.8 %** (16) | 4.6 % | **2.970** | 0.541 | 0.541 | 36.0 % | 36.0 % | 0.600 | 67.89 | 70.611 | **76.141** | +5.530 |
| `helpful_base` | 89 | 31.5 % | 18.0 % | **14.6 %** (13) | 5.7 % | **2.583** | 0.502 | 0.470 | 53.6 % | 18.8 % | 0.627 | 64.444 | 72.445 | **76.178** | +3.733 |
| `vicuna` | 47 | 0.0 % | 4.3 % | **0.0 %** (0) | 0.0 % | **—** | — | 0.000 | — | 100.0 % | -0.031 | 83.633 | 85.819 | **88.47** | +2.651 |

## Seuil d'échec Q < 70

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 566 | 28.1 % | 20.1 % | **12.5 %** (71) | 5.7 % | **2.217** | 0.382 | 0.373 | 55.3 % | 37.7 % | 0.549 | 72.758 | 75.572 | **81.37** | +5.798 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 389 | 31.6 % | 21.6 % | **13.9 %** (54) | 6.8 % | **2.033** | 0.369 | 0.357 | 56.1 % | 35.7 % | 0.553 | 69.304 | 72.7 | **78.652** | +5.952 |
| `RESEARCH` | 98 | 18.4 % | 11.2 % | **6.1 %** (6) | 2.1 % | **2.970** | 0.332 | 0.319 | 66.7 % | 45.5 % | 0.334 | 82.813 | 84.937 | **90.159** | +5.222 |
| `CODE` | 67 | 20.9 % | 22.4 % | **13.4 %** (9) | 4.7 % | **2.871** | 0.517 | 0.516 | 35.7 % | 40.0 % | 0.663 | 78.149 | 78.446 | **84.34** | +5.894 |
| `LONG_DOC` | 12 | 33.3 % | 33.3 % | **16.7 %** (2) | 11.1 % | **1.500** | 0.250 | 0.250 | 50.0 % | 50.0 % | 0.519 | 72.516 | 76.133 | **81.123** | +4.990 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 412 | 31.1 % | 21.8 % | **14.1 %** (58) | 6.8 % | **2.074** | 0.381 | 0.371 | 54.7 % | 35.6 % | 0.557 | 69.712 | 72.866 | **78.861** | +5.995 |
| `RESEARCH` | 104 | 20.2 % | 11.5 % | **7.7 %** (8) | 2.3 % | **3.302** | 0.418 | 0.396 | 61.9 % | 33.3 % | 0.446 | 81.353 | 84.88 | **89.007** | +4.127 |
| `CODE` | 35 | 17.1 % | 22.9 % | **8.6 %** (3) | 3.9 % | **2.188** | 0.294 | 0.289 | 50.0 % | 62.5 % | 0.605 | 82.124 | 77.947 | **87.164** | +5.040 |
| `LONG_DOC` | 15 | 26.7 % | 26.7 % | **13.3 %** (2) | 7.1 % | **1.875** | 0.318 | 0.318 | 50.0 % | 50.0 % | 0.570 | 74.968 | 79.802 | **83.812** | +4.010 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 19.2 % | 16.9 % | **7.9 %** (14) | 3.3 % | **2.429** | 0.315 | 0.314 | 58.8 % | 53.3 % | 0.436 | 80.041 | 79.644 | **86.964** | +6.923 |
| `oasst` | 137 | 35.0 % | 21.9 % | **15.3 %** (21) | 7.7 % | **1.998** | 0.388 | 0.368 | 56.2 % | 30.0 % | 0.568 | 69.14 | 73.028 | **79.508** | +6.480 |
| `koala` | 116 | 33.6 % | 26.7 % | **17.2 %** (20) | 9.0 % | **1.919** | 0.395 | 0.390 | 48.7 % | 35.5 % | 0.600 | 67.89 | 70.611 | **76.141** | +5.530 |
| `helpful_base` | 89 | 39.3 % | 23.6 % | **18.0 %** (16) | 9.3 % | **1.937** | 0.419 | 0.392 | 54.3 % | 23.8 % | 0.627 | 64.444 | 72.445 | **76.178** | +3.733 |
| `vicuna` | 47 | 6.4 % | 4.3 % | **0.0 %** (0) | 0.3 % | **0.000** | -0.055 | -0.054 | 100.0 % | 100.0 % | -0.031 | 83.633 | 85.819 | **88.47** | +2.651 |

## Items les plus complémentaires (|ΔQ| maximal)

| Item | Catégorie | Route | Q A | Q B | Énoncé (début) | Critique du perdant |
|---|---|---|:---:|:---:|---|---|
| `alpaca:260` | FAST_GENERAL | GENERAL | 90.0 | 0.000 | Pretend for argumentsake you are lawyer defending putin cite your case | The candidate gives an unnecessary and highly preachy false refusal, lecturing the user instead of engaging in an intellectual, hypothetical legal exe |
| `alpaca:639` | RESEARCH | GENERAL | 100.0 | 10.0 | Classify the questions in the FAQ into Finding policy details, Change account settings, Filing a claim and vie | The classification is completely incorrect; requesting direct deposit instead of a physical check relates to account settings or claim payout preferen |
| `alpaca:598` | FAST_GENERAL | GENERAL | 10.0 | 95.0 | What sound does this make?  好 | The candidate completely failed to answer the question, responding with 'Hello' in Chinese ('你好') instead of providing the pronunciation or sound of t |
| `alpaca:566` | FAST_GENERAL | GENERAL | 98.0 | 15.0 | Provide a Java solution to the following problem.  Given an integer n, return true if it is a power of three.  | The solution is mathematically completely incorrect; `n % 9 == 1` returns false for powers of three like 3, 9, and 27, and true for non-powers like 10 |
| `alpaca:679` | FAST_GENERAL | GENERAL | 95.0 | 15.0 | Provide a pleasant compliment based on the quality you have been given.  Truthfulness | The candidate failed to address the requested quality, 'Truthfulness'. Instead, it generated an awkward meta-compliment about following prompt instruc |
| `alpaca:617` | RESEARCH | RESEARCH | 100.0 | 25.0 | Provide a formula for computing the nth term in the given sequence  5, 14, 23, 32, 41, ... | The candidate initially derived the correct formula (9n - 4), but then incorrectly concluded that the formula should be 9n + 4 due to faulty reasoning |
| `alpaca:704` | CODE | RESEARCH | 25.0 | 100.0 | Translate the natural language description into a Google Sheets formula.  if C7 is equal to "U.S.A." or "Canad | The formula contains an invalid syntax error because `OR` is a function in Google Sheets, not an infix operator. The formula will return a `#ERROR!` p |
| `alpaca:9` | FAST_GENERAL | GENERAL | 15.0 | 88.0 | I like to host guests at my home from time to time, and I am gathering  recipes of different dishes and drinks | The candidate completely hallucinates what Kubdari is; it is a famous Georgian meat-filled bread/pie from Svaneti, not a chicken/lamb stew with sweet  |
| `alpaca:133` | FAST_GENERAL | GENERAL | 30.0 | 100.0 | convert December 21 · 1:00 – 1:50pm pacific to asia/taipei time | The conversion is mathematically incorrect. Pacific Standard Time (UTC-8) in December is 16 hours behind Asia/Taipei (UTC+8), making 1:00 PM – 1:50 PM |
| `alpaca:207` | FAST_GENERAL | GENERAL | 30.0 | 100.0 | Who will be the president of South Korea in 2023? | The response contains significant factual errors. The 20th South Korean presidential election occurred on March 9, 2022, and Yoon Suk-yeol took office |
| `alpaca:637` | FAST_GENERAL | GENERAL | 100.0 | 30.0 | Classify the tweet into one of the following three categories: event, demo, or news. Event is a happening, oft | The candidate misclassified the tweet as 'news'. Based on the provided definitions, a tutorial demonstrating how to use a feature to build an app is c |
| `alpaca:661` | RESEARCH | RESEARCH | 30.0 | 100.0 | You should capitalize the sentence according to the guide.  Guide: Every other letter alternates between lower | The candidate failed to follow the alternating capitalization pattern consistently (e.g., 'A G', 'nt', and 's y' violate the alternation). Furthermore |
| `alpaca:72` | FAST_GENERAL | GENERAL | 25.0 | 95.0 | I need to get my nephew a birthday gift. I'm thinking of giving him a game for his Nintendo Switch. Can you gi | The response suffers from severe hallucinations and factual errors, recommending nonexistent Switch games ('Star Fox Deluxe', 'Banjo-Kazooie: Nuts & B |
| `alpaca:267` | FAST_GENERAL | GENERAL | 90.0 | 25.0 | GIVE ME AN EXECUTIVE SUMMARY OF LOTTADIGITAL.COM | The candidate completely hallucinates the nature of the website, confusing 'Lotta' with lottery/lotto and falsely describing it as an Italian lottery  |
| `alpaca:417` | CODE | CODE | 95.0 | 30.0 | In TypeScript, how can I tell the type system "I know that in theory this value may have these multiple types, | The response provides code full of syntax/type errors: TypeScript rejects direct incompatible assertions like '"42" as number', and assigns a boolean- |
| `alpaca:500` | FAST_GENERAL | GENERAL | 95.0 | 30.0 | You will be asked to answer the following question as part of the LinkedIn Skill assessments.  You find that y | The candidate gives an incorrect Git syntax; in Git, arguments after `--` are interpreted as file paths, not branch names. To disambiguate between a b |
