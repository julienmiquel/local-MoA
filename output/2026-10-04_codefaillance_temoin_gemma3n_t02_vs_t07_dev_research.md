# Co-défaillance et complémentarité : `gemma3n t=0.2` (A) vs `gemma3n t=0.7` (B)

**Date**: 2026-10-04

> Runs : A = `n1_monogemma_e2_devall`, B = `n2_monogemma_t07_s1_devres` · 104 items communs · juge `gemini__gemini-3.8-flash__t0__ref2` · analyse offline (`work/cofailure_analysis.py`), 0 appel LLM.
> **Lecture** : β/β_indép = 1 → échecs indépendants (complémentarité maximale) ; ≫ 1 → les deux échouent sur les mêmes items (redondance). Le *sauvetage* est la part des échecs d'un membre que l'autre réussit, soit le gain maximal d'un routeur parfait sur ces items.

## 0. Synthèse

- Au seuil Q < 60 : A échoue sur 10.6 %, B sur 7.7 %, **les deux sur 6.7 %** (7 items), contre 0.8 % s'ils étaient indépendants (ratio **8.273**, φ = 0.722, κ = 0.711, Q de Yule = 0.988).
- Sauvetage : B réussit **36.4 %** des échecs de A ; A réussit **12.5 %** des échecs de B.
- Qualités corrélées à ρ = 0.740 (Spearman 0.668), soit n_eff = 1.150 membre(s) effectif(s) sur 2.
- V/N/D (B vs A, égalité |ΔQ| ≤ 2) : 20 / 56 / 28.
- Oracle de la paire : ObjCat **87.849**, contre 84.88 (A) et 85.035 (B), soit **+2.814** au-dessus du meilleur membre seul : c'est la borne haute d'un routeur ou sélecteur entre les deux.
- Signal a posteriori « désaccord lexical » : AUROC = 0.573 pour prédire B ≥ A + 10, et 0.539 pour prédire « au moins un échoue ».

## Seuil d'échec Q < 60

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 104 | 10.6 % | 7.7 % | **6.7 %** (7) | 0.8 % | **8.273** | 0.722 | 0.711 | 36.4 % | 12.5 % | 0.740 | 84.88 | 85.035 | **87.849** | +2.814 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `RESEARCH` | 96 | 9.4 % | 6.2 % | **5.2 %** (5) | 0.6 % | **8.889** | 0.655 | 0.640 | 44.4 % | 16.7 % | 0.687 | 85.639 | 85.99 | **88.825** | +2.835 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `RESEARCH` | 104 | 10.6 % | 7.7 % | **6.7 %** (7) | 0.8 % | **8.273** | 0.722 | 0.711 | 36.4 % | 12.5 % | 0.740 | 84.88 | 85.035 | **87.849** | +2.814 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 30 | 6.7 % | 6.7 % | **3.3 %** (1) | 0.4 % | **7.500** | 0.464 | 0.464 | 50.0 % | 50.0 % | 0.434 | 87.51 | 86.227 | **90.726** | +3.216 |
| `koala` | 29 | 13.8 % | 10.3 % | **10.3 %** (3) | 1.4 % | **7.250** | 0.849 | 0.838 | 25.0 % | 0.0 % | 0.729 | 82.154 | 83.329 | **86.083** | +2.754 |
| `oasst` | 23 | 13.0 % | 8.7 % | **8.7 %** (2) | 1.1 % | **7.667** | 0.797 | 0.777 | 33.3 % | 0.0 % | 0.989 | 83.477 | 83.626 | **84.786** | +1.160 |
| `vicuna` | 15 | 6.7 % | 0.0 % | **0.0 %** (0) | 0.0 % | **—** | — | 0.000 | 100.0 % | — | 0.040 | 88.532 | 90.928 | **92.898** | +1.970 |

## Seuil d'échec Q < 70

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 104 | 11.5 % | 10.6 % | **7.7 %** (8) | 1.2 % | **6.303** | 0.659 | 0.658 | 33.3 % | 27.3 % | 0.740 | 84.88 | 85.035 | **87.849** | +2.814 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `RESEARCH` | 96 | 10.4 % | 8.3 % | **6.2 %** (6) | 0.9 % | **7.200** | 0.637 | 0.633 | 40.0 % | 25.0 % | 0.687 | 85.639 | 85.99 | **88.825** | +2.835 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `RESEARCH` | 104 | 11.5 % | 10.6 % | **7.7 %** (8) | 1.2 % | **6.303** | 0.659 | 0.658 | 33.3 % | 27.3 % | 0.740 | 84.88 | 85.035 | **87.849** | +2.814 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 30 | 10.0 % | 10.0 % | **3.3 %** (1) | 1.0 % | **3.333** | 0.259 | 0.259 | 66.7 % | 66.7 % | 0.434 | 87.51 | 86.227 | **90.726** | +3.216 |
| `koala` | 29 | 13.8 % | 13.8 % | **10.3 %** (3) | 1.9 % | **5.438** | 0.710 | 0.710 | 25.0 % | 25.0 % | 0.729 | 82.154 | 83.329 | **86.083** | +2.754 |
| `oasst` | 23 | 13.0 % | 13.0 % | **13.0 %** (3) | 1.7 % | **7.667** | 1.000 | 1.000 | 0.0 % | 0.0 % | 0.989 | 83.477 | 83.626 | **84.786** | +1.160 |
| `vicuna` | 15 | 6.7 % | 0.0 % | **0.0 %** (0) | 0.0 % | **—** | — | 0.000 | 100.0 % | — | 0.040 | 88.532 | 90.928 | **92.898** | +1.970 |

## Items les plus complémentaires (|ΔQ| maximal)

| Item | Catégorie | Route | Q A | Q B | Énoncé (début) | Critique du perdant |
|---|---|---|:---:|:---:|---|---|
| `alpaca:186` | RESEARCH | RESEARCH | 35.0 | 95.0 | How does money go from my pocket, through the stock market, and to support the business I've bought stock from | The response contains a severe factual error and internal contradiction: after correctly stating in Step 3 that the money goes to the seller (another  |
| `alpaca:769` | RESEARCH | RESEARCH | 35.0 | 95.0 | How many text messages are sent globally in a minute? Try to explain your answer. Your explanation should take | The response suffers from catastrophic mathematical errors: 50 billion divided by 1,440 minutes equals roughly 34.7 million, not 208,333. Furthermore, |
| `alpaca:669` | RESEARCH | RESEARCH | 98.0 | 40.0 | You are given a sentence in first-order logic. Translate it into natural language.  ∃x∀y(soldier(x)→general(x, | The candidate incorrectly translates the conditional implication into a conjunction ('There exists someone who is a soldier, and...'). This is a funda |
| `alpaca:617` | RESEARCH | RESEARCH | 25.0 | 82.0 | Provide a formula for computing the nth term in the given sequence  5, 14, 23, 32, 41, ... | The candidate initially derived the correct formula (9n - 4), but then incorrectly concluded that the formula should be 9n + 4 due to faulty reasoning |
| `alpaca:661` | RESEARCH | RESEARCH | 100.0 | 75.0 | You should capitalize the sentence according to the guide.  Guide: Every other letter alternates between lower | The first line correctly follows the alternating case pattern across letters. However, the model unnecessarily appended an all-caps version of the sen |
| `alpaca:138` | RESEARCH | RESEARCH | 95.0 | 72.0 | Write an interview between a Female Film director and a journalist. Use advanced english to talk about the low | The candidate employed sophisticated vocabulary, realistic dialogue dynamics, and addressed all thematic requirements effectively. However, the final  |
| `alpaca:614` | RESEARCH | RESEARCH | 75.0 | 92.0 | Prove the given statement using your information.  "If x is a positive integer or a solution to x+3>4, then x> | The candidate correctly identified that the statement is mathematically false, which is much better than hallucinating a false proof like the baseline |
| `alpaca:235` | RESEARCH | RESEARCH | 30.0 | 45.0 | i assume you are familiar with the Drake equation. Can you give estimates and error margins for each of its pa | The response suffers from severe math errors (e.g., calculating 10 * 1 * 2 * 10^6 as 2 * 10^13), accidentally inserts an extra parameter (multiplying  |
| `alpaca:768` | RESEARCH | RESEARCH | 90.0 | 75.0 | How many balloons would it take to lift a house like in the movie "Up"? Try to explain your answer. Your expla | The response provides a clear, step-by-step explanation with sound arithmetic. However, it mistakenly assumes the balloons in 'Up' are large weather b |
| `alpaca:272` | RESEARCH | RESEARCH | 82.0 | 95.0 | How can I calculate the amount of variations on a 3x4 table? | The candidate correctly identifies that the prompt is underspecified and outlines several valid interpretations. However, it makes minor mathematical  |
| `alpaca:589` | RESEARCH | RESEARCH | 95.0 | 82.0 | Develop a mental exercise that can help people manage their anxiety and explain how it works. | The candidate provides a practical, evidence-based exercise and clearly explains its physiological and psychological mechanisms. However, the sequence |
| `alpaca:224` | RESEARCH | RESEARCH | 95.0 | 85.0 | The sum of the distances the sun travels around the Earth during a solar eclipse is 1059 kilometres. Write a f | The candidate handled a nonsensical prompt well by attempting to satisfy the formula request while correctly noting the physical absurdity of the numb |
| `alpaca:234` | CODE | RESEARCH | 75.0 | 65.0 | Simplify "Most of the basic functions of current virtualization software are inherited from this early VM OS.  | The candidate merely paraphrased the original text using equally dense technical vocabulary rather than truly simplifying it for easier comprehension. |
| `alpaca:236` | RESEARCH | RESEARCH | 75.0 | 85.0 | what are african governments doing to improve air traffic connectivity | The response provides comprehensive coverage with good real-world African examples, but it mistakenly attributes US and European aviation programs (Si |
| `alpaca:248` | CODE | RESEARCH | 45.0 | 35.0 | I am trying to create an economic management book on the impact of AI technology development on the content in | The response fails to fulfill the requested constraint of 50 listed items, providing only 19 complete items before cutting off abruptly mid-sentence a |
| `alpaca:25` | RESEARCH | RESEARCH | 35.0 | 25.0 | What are some species of bears that are now extinct? | The response contains severe factual hallucinations: it misidentifies Steller's sea cow (*Hydrodamalis gigas*, a sirenian) as a bear, invents a non-ex |
