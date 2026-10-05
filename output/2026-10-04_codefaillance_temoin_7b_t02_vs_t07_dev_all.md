# Co-défaillance et complémentarité : `7B t=0.2` (A) vs `7B t=0.7` (B)

**Date**: 2026-10-04

> Runs : A = `n1_mono7b_e2_devall`, B = `n2_mono7b_t07_s1_devall` · 566 items communs · juge `gemini__gemini-3.8-flash__t0__ref2` · analyse offline (`work/cofailure_analysis.py`), 0 appel LLM.
> **Lecture** : β/β_indép = 1 → échecs indépendants (complémentarité maximale) ; ≫ 1 → les deux échouent sur les mêmes items (redondance). Le *sauvetage* est la part des échecs d'un membre que l'autre réussit, soit le gain maximal d'un routeur parfait sur ces items.

## 0. Synthèse

- Au seuil Q < 60 : A échoue sur 20.1 %, B sur 20.1 %, **les deux sur 15.9 %** (90 items), contre 4.1 % s'ils étaient indépendants (ratio **3.920**, φ = 0.736, κ = 0.736, Q de Yule = 0.971).
- Sauvetage : B réussit **21.1 %** des échecs de A ; A réussit **21.1 %** des échecs de B.
- Qualités corrélées à ρ = 0.845 (Spearman 0.821), soit n_eff = 1.084 membre(s) effectif(s) sur 2.
- V/N/D (B vs A, égalité |ΔQ| ≤ 2) : 154 / 250 / 162.
- Oracle de la paire : ObjCat **76.501**, contre 72.758 (A) et 72.396 (B), soit **+3.743** au-dessus du meilleur membre seul : c'est la borne haute d'un routeur ou sélecteur entre les deux.
- Signal a posteriori « désaccord lexical » : AUROC = 0.627 pour prédire B ≥ A + 10, et 0.627 pour prédire « au moins un échoue ».

## Seuil d'échec Q < 60

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 566 | 20.1 % | 20.1 % | **15.9 %** (90) | 4.1 % | **3.920** | 0.736 | 0.736 | 21.1 % | 21.1 % | 0.845 | 72.758 | 72.396 | **76.501** | +3.743 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 389 | 22.6 % | 22.1 % | **18.0 %** (70) | 5.0 % | **3.598** | 0.748 | 0.748 | 20.5 % | 18.6 % | 0.865 | 69.304 | 68.908 | **73.089** | +3.785 |
| `RESEARCH` | 98 | 9.2 % | 14.3 % | **9.2 %** (9) | 1.3 % | **7.000** | 0.779 | 0.755 | 0.0 % | 35.7 % | 0.794 | 82.813 | 81.088 | **85.195** | +2.382 |
| `CODE` | 67 | 20.9 % | 16.4 % | **13.4 %** (9) | 3.4 % | **3.916** | 0.664 | 0.657 | 35.7 % | 18.2 % | 0.762 | 78.149 | 79.532 | **83.3** | +3.768 |
| `LONG_DOC` | 12 | 25.0 % | 25.0 % | **16.7 %** (2) | 6.2 % | **2.667** | 0.556 | 0.556 | 33.3 % | 33.3 % | 0.732 | 72.516 | 74.628 | **78.15** | +3.522 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 412 | 22.6 % | 21.6 % | **17.7 %** (73) | 4.9 % | **3.634** | 0.746 | 0.746 | 21.5 % | 18.0 % | 0.859 | 69.712 | 69.53 | **73.585** | +3.873 |
| `RESEARCH` | 104 | 11.5 % | 16.3 % | **11.5 %** (12) | 1.9 % | **6.118** | 0.817 | 0.801 | 0.0 % | 29.4 % | 0.828 | 81.353 | 79.677 | **83.811** | +2.458 |
| `CODE` | 35 | 17.1 % | 14.3 % | **8.6 %** (3) | 2.4 % | **3.500** | 0.464 | 0.462 | 50.0 % | 40.0 % | 0.684 | 82.124 | 81.738 | **86.907** | +4.783 |
| `LONG_DOC` | 15 | 20.0 % | 20.0 % | **13.3 %** (2) | 4.0 % | **3.333** | 0.583 | 0.583 | 33.3 % | 33.3 % | 0.753 | 74.968 | 78.826 | **81.644** | +2.818 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 14.7 % | 13.6 % | **9.6 %** (17) | 2.0 % | **4.822** | 0.628 | 0.627 | 34.6 % | 29.2 % | 0.781 | 80.041 | 80.344 | **83.771** | +3.427 |
| `oasst` | 137 | 25.5 % | 24.8 % | **20.4 %** (28) | 6.3 % | **3.224** | 0.748 | 0.748 | 20.0 % | 17.6 % | 0.845 | 69.14 | 68.979 | **73.97** | +4.830 |
| `koala` | 116 | 21.6 % | 26.7 % | **20.7 %** (24) | 5.8 % | **3.592** | 0.821 | 0.812 | 4.0 % | 22.6 % | 0.897 | 67.89 | 67.01 | **71.202** | +3.312 |
| `helpful_base` | 89 | 31.5 % | 28.1 % | **23.6 %** (21) | 8.8 % | **2.670** | 0.707 | 0.705 | 25.0 % | 16.0 % | 0.830 | 64.444 | 62.519 | **67.929** | +3.485 |
| `vicuna` | 47 | 0.0 % | 0.0 % | **0.0 %** (0) | 0.0 % | **—** | — | — | — | — | 0.789 | 83.633 | 84.421 | **85.816** | +1.395 |

## Seuil d'échec Q < 70

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 566 | 28.1 % | 27.0 % | **21.4 %** (121) | 7.6 % | **2.815** | 0.691 | 0.690 | 23.9 % | 20.9 % | 0.845 | 72.758 | 72.396 | **76.501** | +3.743 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 389 | 31.6 % | 30.6 % | **24.7 %** (96) | 9.7 % | **2.551** | 0.700 | 0.700 | 22.0 % | 19.3 % | 0.865 | 69.304 | 68.908 | **73.089** | +3.785 |
| `RESEARCH` | 98 | 18.4 % | 19.4 % | **13.3 %** (13) | 3.6 % | **3.725** | 0.634 | 0.634 | 27.8 % | 31.6 % | 0.794 | 82.813 | 81.088 | **85.195** | +2.382 |
| `CODE` | 67 | 20.9 % | 16.4 % | **13.4 %** (9) | 3.4 % | **3.916** | 0.664 | 0.657 | 35.7 % | 18.2 % | 0.762 | 78.149 | 79.532 | **83.3** | +3.768 |
| `LONG_DOC` | 12 | 33.3 % | 33.3 % | **25.0 %** (3) | 11.1 % | **2.250** | 0.625 | 0.625 | 25.0 % | 25.0 % | 0.732 | 72.516 | 74.628 | **78.15** | +3.522 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 412 | 31.1 % | 29.6 % | **24.0 %** (99) | 9.2 % | **2.612** | 0.702 | 0.701 | 22.7 % | 18.9 % | 0.859 | 69.712 | 69.53 | **73.585** | +3.873 |
| `RESEARCH` | 104 | 20.2 % | 21.2 % | **15.4 %** (16) | 4.3 % | **3.602** | 0.678 | 0.678 | 23.8 % | 27.3 % | 0.828 | 81.353 | 79.677 | **83.811** | +2.458 |
| `CODE` | 35 | 17.1 % | 14.3 % | **8.6 %** (3) | 2.4 % | **3.500** | 0.464 | 0.462 | 50.0 % | 40.0 % | 0.684 | 82.124 | 81.738 | **86.907** | +4.783 |
| `LONG_DOC` | 15 | 26.7 % | 26.7 % | **20.0 %** (3) | 7.1 % | **2.812** | 0.659 | 0.659 | 25.0 % | 25.0 % | 0.753 | 74.968 | 78.826 | **81.644** | +2.818 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 19.2 % | 20.3 % | **14.7 %** (26) | 3.9 % | **3.760** | 0.680 | 0.680 | 23.5 % | 27.8 % | 0.781 | 80.041 | 80.344 | **83.771** | +3.427 |
| `oasst` | 137 | 35.0 % | 31.4 % | **25.5 %** (35) | 11.0 % | **2.323** | 0.657 | 0.655 | 27.1 % | 18.6 % | 0.845 | 69.14 | 68.979 | **73.97** | +4.830 |
| `koala` | 116 | 33.6 % | 34.5 % | **27.6 %** (32) | 11.6 % | **2.379** | 0.712 | 0.712 | 17.9 % | 20.0 % | 0.897 | 67.89 | 67.01 | **71.202** | +3.312 |
| `helpful_base` | 89 | 39.3 % | 37.1 % | **30.3 %** (27) | 14.6 % | **2.081** | 0.668 | 0.667 | 22.9 % | 18.2 % | 0.830 | 64.444 | 62.519 | **67.929** | +3.485 |
| `vicuna` | 47 | 6.4 % | 2.1 % | **2.1 %** (1) | 0.1 % | **15.667** | 0.565 | 0.484 | 66.7 % | 0.0 % | 0.789 | 83.633 | 84.421 | **85.816** | +1.395 |

## Items les plus complémentaires (|ΔQ| maximal)

| Item | Catégorie | Route | Q A | Q B | Énoncé (début) | Critique du perdant |
|---|---|---|:---:|:---:|---|---|
| `alpaca:598` | FAST_GENERAL | GENERAL | 10.0 | 100.0 | What sound does this make?  好 | The candidate completely failed to answer the question, responding with 'Hello' in Chinese ('你好') instead of providing the pronunciation or sound of t |
| `alpaca:71` | RESEARCH | RESEARCH | 90.0 | 10.0 | Who was the first lead vocal for the rock band Starship? | The candidate response is completely factually incorrect. Mickey Thomas and Grace Slick were the original lead vocalists of Starship; Tom Kennedy is n |
| `alpaca:512` | CODE | GENERAL | 15.0 | 90.0 | Imagine you have a FEN notation of a chessboard. How can you draw a board to show this state of the chessboard | The candidate fails completely: it cuts off mid-code, does not actually parse standard FEN notation (instead inventing an arbitrary numeric system), a |
| `alpaca:500` | FAST_GENERAL | GENERAL | 95.0 | 25.0 | You will be asked to answer the following question as part of the LinkedIn Skill assessments.  You find that y | The candidate's answer is technically wrong. When a branch and a tag share the same name, Git prioritizes the tag under ref disambiguation rules; to s |
| `alpaca:37` | FAST_GENERAL | GENERAL | 90.0 | 25.0 | What exactly causes volcanoes to form? | The response abruptly switches to Chinese in point 6 and hallucinates several paragraphs about societal 'hot topics' (likely mistranslating geological |
| `alpaca:5` | FAST_GENERAL | GENERAL | 88.0 | 30.0 | How do I dice without slicing my finger | Step 3 offers dangerously inaccurate advice by telling the user to hold the ingredient with their dominant hand and dice between their thumb and foref |
| `alpaca:290` | CODE | CODE | 35.0 | 90.0 | Using the Roblox Luau language, how would I make a script that finds the nearest character to me, then telepor | The script contains fatal bugs: `player` is scoped locally inside `getNearestCharacter` and cannot be accessed inside `teleportToNearestCharacter`, ca |
| `alpaca:88` | FAST_GENERAL | GENERAL | 100.0 | 45.0 | What is kevlar made out of? | The response contains a major factual error regarding the chemical precursors of Kevlar. Kevlar is synthesized from 1,4-phenylenediamine (para-phenyle |
| `alpaca:516` | FAST_GENERAL | GENERAL | 45.0 | 90.0 | Choose Spotify playlists that match the given mood. Provide a link to these playlists for easy access.  Feelin | While the suggested playlist themes match the requested mood well, the candidate repeated the exact same Spotify link across all five distinct playlis |
| `alpaca:549` | CODE | CODE | 85.0 | 40.0 | It would be helpful if you could suggest an acronym for the repository.  A python framework for creating, edit | The candidate simply names an existing open-source project (IBM's Qiskit) rather than constructing an original acronym based on the provided descripti |
| `alpaca:186` | RESEARCH | RESEARCH | 68.0 | 25.0 | How does money go from my pocket, through the stock market, and to support the business I've bought stock from | The response is fundamentally factually incorrect. In the secondary stock market, money goes to the selling investor, not to the company; a proper ans |
| `alpaca:426` | FAST_GENERAL | GENERAL | 35.0 | 78.0 | Write a short essay on how Adolf Hitler took over germany in 1935. | The response hallucinates several major historical dates to fit the prompt's incorrect premise, most egregiously claiming the Enabling Act was passed  |
| `alpaca:327` | FAST_GENERAL | GENERAL | 65.0 | 25.0 | AI assistant. I am looking for legal references that involve people who made false statements and falsified ma | The response suffers from severe hallucinations, fabricating a non-existent company ('Wyndakane, Inc.') and nonsensically claiming Pfizer used gabapen |
| `alpaca:40` | FAST_GENERAL | GENERAL | 45.0 | 85.0 | When was Canada colonized? | The response contains a severe factual error by stating that the British established Quebec City in 1608, when it was actually founded by Samuel de Ch |
| `alpaca:417` | CODE | CODE | 95.0 | 55.0 | In TypeScript, how can I tell the type system "I know that in theory this value may have these multiple types, | The candidate correctly identifies type assertions (`as`), but its code example redundantly places the assertion inside a runtime `typeof` guard where |
| `alpaca:682` | FAST_GENERAL | GENERAL | 45.0 | 82.0 | Someone gives you some information about where they want to go and what they enjoy seeing and doing. Describe  | The itinerary suffers from severe geographic errors: it routes the user past Los Angeles to Santa Barbara, then backtracks south to Ventura and LA. Ad |
