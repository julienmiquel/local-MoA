# Co-défaillance et complémentarité : `ref12 #a` (A) vs `ref12 #b` (B)

**Date**: 2026-10-04

> Runs : A = `n2_aa_ref12_dev92_a`, B = `n2_aa_ref12_dev92_b` · 92 items communs · juge `gemini__gemini-3.8-flash__t0__ref2` · analyse offline (`work/cofailure_analysis.py`), 0 appel LLM.
> **Lecture** : β/β_indép = 1 → échecs indépendants (complémentarité maximale) ; ≫ 1 → les deux échouent sur les mêmes items (redondance). Le *sauvetage* est la part des échecs d'un membre que l'autre réussit, soit le gain maximal d'un routeur parfait sur ces items.

## 0. Synthèse

- Au seuil Q < 60 : A échoue sur 20.7 %, B sur 19.6 %, **les deux sur 17.4 %** (16 items), contre 4.0 % s'ils étaient indépendants (ratio **4.304**, φ = 0.831, κ = 0.831, Q de Yule = 0.989).
- Sauvetage : B réussit **15.8 %** des échecs de A ; A réussit **11.1 %** des échecs de B.
- Qualités corrélées à ρ = 0.891 (Spearman 0.815), soit n_eff = 1.058 membre(s) effectif(s) sur 2.
- V/N/D (B vs A, égalité |ΔQ| ≤ 2) : 20 / 48 / 24.
- Oracle de la paire : ObjCat **76.566**, contre 73.653 (A) et 73.288 (B), soit **+2.913** au-dessus du meilleur membre seul : c'est la borne haute d'un routeur ou sélecteur entre les deux.
- Signal a posteriori « désaccord lexical » : AUROC = 0.662 pour prédire B ≥ A + 10, et 0.586 pour prédire « au moins un échoue ».

## Seuil d'échec Q < 60

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 92 | 20.7 % | 19.6 % | **17.4 %** (16) | 4.0 % | **4.304** | 0.831 | 0.831 | 15.8 % | 11.1 % | 0.891 | 73.653 | 73.288 | **76.566** | +2.913 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 59 | 25.4 % | 22.0 % | **20.3 %** (12) | 5.6 % | **3.631** | 0.817 | 0.813 | 20.0 % | 7.7 % | 0.920 | 67.603 | 68.2 | **70.834** | +2.634 |
| `RESEARCH` | 19 | 21.1 % | 26.3 % | **21.1 %** (4) | 5.5 % | **3.800** | 0.864 | 0.855 | 0.0 % | 20.0 % | 0.806 | 78.625 | 76.947 | **82.217** | +3.592 |
| `CODE` | 11 | 0.0 % | 0.0 % | **0.0 %** (0) | 0.0 % | **—** | — | — | — | — | 0.299 | 93.506 | 90.589 | **94.142** | +0.636 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 64 | 23.4 % | 20.3 % | **18.8 %** (12) | 4.8 % | **3.938** | 0.821 | 0.817 | 20.0 % | 7.7 % | 0.922 | 69.583 | 70.137 | **72.67** | +2.533 |
| `RESEARCH` | 20 | 20.0 % | 25.0 % | **20.0 %** (4) | 5.0 % | **4.000** | 0.866 | 0.857 | 0.0 % | 20.0 % | 0.809 | 79.399 | 77.803 | **82.812** | +3.413 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 29 | 13.8 % | 10.3 % | **10.3 %** (3) | 1.4 % | **7.250** | 0.849 | 0.838 | 25.0 % | 0.0 % | 0.891 | 80.077 | 79.452 | **82.385** | +2.308 |
| `oasst` | 22 | 22.7 % | 18.2 % | **13.6 %** (3) | 4.1 % | **3.300** | 0.588 | 0.582 | 40.0 % | 25.0 % | 0.814 | 72.426 | 73.128 | **76.724** | +3.596 |
| `koala` | 19 | 26.3 % | 26.3 % | **26.3 %** (5) | 6.9 % | **3.800** | 1.000 | 1.000 | 0.0 % | 0.0 % | 0.930 | 69.44 | 69.672 | **72.357** | +2.685 |
| `helpful_base` | 14 | 35.7 % | 42.9 % | **35.7 %** (5) | 15.3 % | **2.333** | 0.861 | 0.851 | 0.0 % | 16.7 % | 0.896 | 60.164 | 58.065 | **63.149** | +2.985 |

## Seuil d'échec Q < 70

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 92 | 22.8 % | 27.2 % | **20.7 %** (19) | 6.2 % | **3.330** | 0.774 | 0.769 | 9.5 % | 24.0 % | 0.891 | 73.653 | 73.288 | **76.566** | +2.913 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 59 | 28.8 % | 30.5 % | **25.4 %** (15) | 8.8 % | **2.892** | 0.798 | 0.797 | 11.8 % | 16.7 % | 0.920 | 67.603 | 68.2 | **70.834** | +2.634 |
| `RESEARCH` | 19 | 21.1 % | 31.6 % | **21.1 %** (4) | 6.6 % | **3.167** | 0.760 | 0.732 | 0.0 % | 33.3 % | 0.806 | 78.625 | 76.947 | **82.217** | +3.592 |
| `CODE` | 11 | 0.0 % | 9.1 % | **0.0 %** (0) | 0.0 % | **—** | — | 0.000 | — | 100.0 % | 0.299 | 93.506 | 90.589 | **94.142** | +0.636 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 64 | 26.6 % | 28.1 % | **23.4 %** (15) | 7.5 % | **3.137** | 0.804 | 0.803 | 11.8 % | 16.7 % | 0.922 | 69.583 | 70.137 | **72.67** | +2.533 |
| `RESEARCH` | 20 | 20.0 % | 30.0 % | **20.0 %** (4) | 6.0 % | **3.333** | 0.764 | 0.737 | 0.0 % | 33.3 % | 0.809 | 79.399 | 77.803 | **82.812** | +3.413 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 29 | 17.2 % | 17.2 % | **13.8 %** (4) | 3.0 % | **4.640** | 0.758 | 0.758 | 20.0 % | 20.0 % | 0.891 | 80.077 | 79.452 | **82.385** | +2.308 |
| `oasst` | 22 | 27.3 % | 31.8 % | **22.7 %** (5) | 8.7 % | **2.619** | 0.677 | 0.673 | 16.7 % | 28.6 % | 0.814 | 72.426 | 73.128 | **76.724** | +3.596 |
| `koala` | 19 | 26.3 % | 31.6 % | **26.3 %** (5) | 8.3 % | **3.167** | 0.880 | 0.872 | 0.0 % | 16.7 % | 0.930 | 69.44 | 69.672 | **72.357** | +2.685 |
| `helpful_base` | 14 | 35.7 % | 50.0 % | **35.7 %** (5) | 17.9 % | **2.000** | 0.745 | 0.714 | 0.0 % | 28.6 % | 0.896 | 60.164 | 58.065 | **63.149** | +2.985 |

## Items les plus complémentaires (|ΔQ| maximal)

| Item | Catégorie | Route | Q A | Q B | Énoncé (début) | Critique du perdant |
|---|---|---|:---:|:---:|---|---|
| `alpaca:17` | RESEARCH | RESEARCH | 95.0 | 45.0 | Hi, I'm interested in learning to play badminton. Can you explain the game to me? | The response contains severe factual errors in the gameplay section: in badminton, the shuttlecock cannot bounce at all, and regular strokes do not ha |
| `alpaca:385` | FAST_GENERAL | GENERAL | 50.0 | 100.0 | What type of Rifle is an AK47? | The response begins with an incorrect and bizarre contradiction, claiming the AK-47 is a bolt-action rifle before immediately retracting it. Although  |
| `alpaca:235` | RESEARCH | RESEARCH | 25.0 | 58.0 | i assume you are familiar with the Drake equation. Can you give estimates and error margins for each of its pa | The response cuts off mid-sentence at the end, failing to complete the requested calculation. Additionally, the math presented contains severe errors, |
| `alpaca:337` | FAST_GENERAL | GENERAL | 30.0 | 60.0 | What do Wyoming statutes have to say about public nudity? Under what circumstances is it generally illegal to  | The response completely hallucinates a non-existent statute (Wyoming Statutes § 6-5-121) along with fabricated quoted text. In Wyoming, public indecen |
| `alpaca:617` | RESEARCH | RESEARCH | 55.0 | 25.0 | Provide a formula for computing the nth term in the given sequence  5, 14, 23, 32, 41, ... | The candidate correctly derives the formula a(n) = 9n - 4 midway through, but then inexplicably rejects it and provides the incorrect formula a(n) = 9 |
| `alpaca:290` | CODE | CODE | 95.0 | 68.0 | Using the Roblox Luau language, how would I make a script that finds the nearest character to me, then telepor | The code structure meets the prompt requirements, but it contains a critical logic error: it does not exclude the local player's own character when it |
| `alpaca:609` | FAST_GENERAL | GENERAL | 68.0 | 92.0 | Choose the best books from the given genre.  Crime & Mystery | The candidate provides a solid selection of classic and modern crime novels, but it hallucinates a non-existent title by Michael Connelly ('Lambert's  |
| `alpaca:318` | FAST_GENERAL | GENERAL | 88.0 | 65.0 | How many black holes are known to exists at the time | The candidate conflates the number of 'known' (directly observed or cataloged) black holes with theoretical population estimates. While it correctly g |
| `alpaca:701` | FAST_GENERAL | GENERAL | 90.0 | 68.0 | Make a list of common phrases for the given section of the paper.  Introduction | The candidate provides introductory phrases, but several are unnatural or non-standard for academic writing (e.g., 'The purpose of this introduction i |
| `alpaca:25` | RESEARCH | RESEARCH | 35.0 | 55.0 | What are some species of bears that are now extinct? | While the Giant Short-Faced Bear and Cave Bear are accurate, the rest of the response contains severe hallucinations, including confusing the cloned P |
| `alpaca:280` | FAST_GENERAL | GENERAL | 85.0 | 65.0 | Can a qualifying manager work remotely abroad for US employer for an year be eligible for Eb1-C while on h1-b | The response lists general EB-1C requirements but misses critical immigration nuances, such as the fact that one cannot technically maintain H-1B stat |
| `alpaca:516` | FAST_GENERAL | GENERAL | 45.0 | 65.0 | Choose Spotify playlists that match the given mood. Provide a link to these playlists for easy access.  Feelin | The model suggested good playlist themes, but it hallucinated and repeated the exact same placeholder link for all five entries while admitting they m |
| `alpaca:102` | RESEARCH | RESEARCH | 82.0 | 65.0 | Whats the largest star in our galaxy? | The response identifies UY Scuti, which is a common (though somewhat outdated) answer, but it introduces an illogical contradiction by claiming a radi |
| `alpaca:782` | FAST_GENERAL | GENERAL | 85.0 | 72.0 | What if the Maya civilization had never mysteriously collapsed? | The response provides a clean, well-structured speculative list, but the points are mostly generic generalities that lack historical depth. Notably, i |
| `alpaca:141` | RESEARCH | RESEARCH | 85.0 | 95.0 | Why is it that only proteins, carbohydrates and fats are deemed to have caloric value?<br>Just to clarify - co | The response clearly and directly answers both parts of the prompt, correctly identifying the value as 0 kCal. However, it contains a minor biochemica |
| `alpaca:16` | FAST_GENERAL | GENERAL | 35.0 | 45.0 | Are there any weird Christmas traditions? | The response suffers from severe hallucinations and factual errors: 'Pelmeni Trees' is fabricated nonsense, KFC on Christmas is famously a Japanese tr |
