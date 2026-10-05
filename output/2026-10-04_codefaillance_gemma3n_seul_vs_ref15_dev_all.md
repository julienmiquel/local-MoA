# Co-défaillance et complémentarité : `gemma3n seul` (A) vs `ref15` (B)

**Date**: 2026-10-04

> Runs : A = `n1_monogemma_e2_devall`, B = `n3pre_ref15_gemmafirst_devall` · 566 items communs · juge `gemini__gemini-3.8-flash__t0__ref2` · analyse offline (`work/cofailure_analysis.py`), 0 appel LLM.
> **Lecture** : β/β_indép = 1 → échecs indépendants (complémentarité maximale) ; ≫ 1 → les deux échouent sur les mêmes items (redondance). Le *sauvetage* est la part des échecs d'un membre que l'autre réussit, soit le gain maximal d'un routeur parfait sur ces items.

## 0. Synthèse

- Au seuil Q < 60 : A échoue sur 17.3 %, B sur 15.9 %, **les deux sur 13.8 %** (78 items), contre 2.8 % s'ils étaient indépendants (ratio **5.005**, φ = 0.797, κ = 0.796, Q de Yule = 0.987).
- Sauvetage : B réussit **20.4 %** des échecs de A ; A réussit **13.3 %** des échecs de B.
- Qualités corrélées à ρ = 0.879 (Spearman 0.838), soit n_eff = 1.064 membre(s) effectif(s) sur 2.
- V/N/D (B vs A, égalité |ΔQ| ≤ 2) : 114 / 310 / 142.
- Oracle de la paire : ObjCat **78.266**, contre 75.572 (A) et 75.075 (B), soit **+2.694** au-dessus du meilleur membre seul : c'est la borne haute d'un routeur ou sélecteur entre les deux.
- Signal a posteriori « désaccord lexical » : AUROC = 0.655 pour prédire B ≥ A + 10, et 0.611 pour prédire « au moins un échoue ».

## Seuil d'échec Q < 60

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 566 | 17.3 % | 15.9 % | **13.8 %** (78) | 2.8 % | **5.005** | 0.797 | 0.796 | 20.4 % | 13.3 % | 0.879 | 75.572 | 75.075 | **78.266** | +2.694 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 389 | 18.0 % | 16.2 % | **15.2 %** (59) | 2.9 % | **5.204** | 0.866 | 0.864 | 15.7 % | 6.3 % | 0.922 | 72.7 | 72.771 | **75.217** | +2.446 |
| `RESEARCH` | 98 | 10.2 % | 9.2 % | **7.1 %** (7) | 0.9 % | **7.622** | 0.710 | 0.709 | 30.0 % | 22.2 % | 0.799 | 84.937 | 83.91 | **87.124** | +2.187 |
| `CODE` | 67 | 22.4 % | 17.9 % | **14.9 %** (10) | 4.0 % | **3.722** | 0.683 | 0.676 | 33.3 % | 16.7 % | 0.762 | 78.446 | 78.057 | **83.15** | +4.704 |
| `LONG_DOC` | 12 | 25.0 % | 50.0 % | **16.7 %** (2) | 12.5 % | **1.333** | 0.192 | 0.167 | 33.3 % | 66.7 % | 0.479 | 76.133 | 60.965 | **77.499** | +1.366 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 412 | 18.4 % | 16.5 % | **15.5 %** (64) | 3.0 % | **5.102** | 0.867 | 0.865 | 15.8 % | 5.9 % | 0.927 | 72.866 | 72.932 | **75.288** | +2.356 |
| `RESEARCH` | 104 | 10.6 % | 9.6 % | **7.7 %** (8) | 1.0 % | **7.564** | 0.736 | 0.735 | 27.3 % | 20.0 % | 0.790 | 84.88 | 83.951 | **87.125** | +2.245 |
| `CODE` | 35 | 22.9 % | 14.3 % | **11.4 %** (4) | 3.3 % | **3.500** | 0.556 | 0.533 | 50.0 % | 20.0 % | 0.693 | 77.947 | 80.567 | **85.877** | +5.310 |
| `LONG_DOC` | 15 | 20.0 % | 46.7 % | **13.3 %** (2) | 9.3 % | **1.429** | 0.200 | 0.167 | 33.3 % | 71.4 % | 0.381 | 79.802 | 59.599 | **80.895** | +1.093 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 15.3 % | 13.0 % | **11.3 %** (20) | 2.0 % | **5.700** | 0.771 | 0.767 | 25.9 % | 13.0 % | 0.841 | 79.644 | 79.397 | **82.609** | +2.965 |
| `oasst` | 137 | 20.4 % | 19.7 % | **16.8 %** (23) | 4.0 % | **4.168** | 0.795 | 0.795 | 17.9 % | 14.8 % | 0.887 | 73.028 | 72.718 | **76.055** | +3.027 |
| `koala` | 116 | 21.6 % | 23.3 % | **19.8 %** (23) | 5.0 % | **3.953** | 0.852 | 0.851 | 8.0 % | 14.8 % | 0.928 | 70.611 | 68.625 | **72.501** | +1.890 |
| `helpful_base` | 89 | 18.0 % | 13.5 % | **13.5 %** (12) | 2.4 % | **5.562** | 0.843 | 0.831 | 25.0 % | 0.0 % | 0.906 | 72.445 | 73.689 | **75.676** | +1.987 |
| `vicuna` | 47 | 4.3 % | 2.1 % | **0.0 %** (0) | 0.1 % | **0.000** | -0.031 | -0.029 | 100.0 % | 100.0 % | 0.362 | 85.819 | 84.217 | **87.492** | +1.673 |

## Seuil d'échec Q < 70

### Global

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GLOBAL` | 566 | 20.1 % | 21.2 % | **16.1 %** (91) | 4.3 % | **3.765** | 0.720 | 0.720 | 20.2 % | 24.2 % | 0.879 | 75.572 | 75.075 | **78.266** | +2.694 |

### Par catégorie d'objectif

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `FAST_GENERAL` | 389 | 21.6 % | 21.3 % | **17.5 %** (68) | 4.6 % | **3.794** | 0.764 | 0.764 | 19.0 % | 18.1 % | 0.922 | 72.7 | 72.771 | **75.217** | +2.446 |
| `RESEARCH` | 98 | 11.2 % | 12.2 % | **8.2 %** (8) | 1.4 % | **5.939** | 0.656 | 0.655 | 27.3 % | 33.3 % | 0.799 | 84.937 | 83.91 | **87.124** | +2.187 |
| `CODE` | 67 | 22.4 % | 25.4 % | **16.4 %** (11) | 5.7 % | **2.890** | 0.592 | 0.590 | 26.7 % | 35.3 % | 0.762 | 78.446 | 78.057 | **83.15** | +4.704 |
| `LONG_DOC` | 12 | 33.3 % | 66.7 % | **33.3 %** (4) | 22.2 % | **1.500** | 0.500 | 0.400 | 0.0 % | 50.0 % | 0.479 | 76.133 | 60.965 | **77.499** | +1.366 |

### Par route du routeur ref12

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `GENERAL` | 412 | 21.8 % | 21.6 % | **18.0 %** (74) | 4.7 % | **3.806** | 0.779 | 0.779 | 17.8 % | 16.9 % | 0.927 | 72.866 | 72.932 | **75.288** | +2.356 |
| `RESEARCH` | 104 | 11.5 % | 13.5 % | **8.7 %** (9) | 1.6 % | **5.571** | 0.651 | 0.649 | 25.0 % | 35.7 % | 0.790 | 84.88 | 83.951 | **87.125** | +2.245 |
| `CODE` | 35 | 22.9 % | 22.9 % | **11.4 %** (4) | 5.2 % | **2.188** | 0.352 | 0.352 | 50.0 % | 50.0 % | 0.693 | 77.947 | 80.567 | **85.877** | +5.310 |
| `LONG_DOC` | 15 | 26.7 % | 60.0 % | **26.7 %** (4) | 16.0 % | **1.667** | 0.492 | 0.390 | 0.0 % | 55.6 % | 0.381 | 79.802 | 59.599 | **80.895** | +1.093 |

### Par sous-dataset

| Segment | n | Échec A | Échec B | **β** (les deux) | β indép. | **β/β_ind** | φ | κ | Sauvetage B si A échoue | Sauvetage A si B échoue | ρ(Q) | Obj A | Obj B | **Oracle paire** | Gain oracle |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `selfinstruct` | 177 | 16.9 % | 17.5 % | **13.0 %** (23) | 3.0 % | **4.377** | 0.703 | 0.703 | 23.3 % | 25.8 % | 0.841 | 79.644 | 79.397 | **82.609** | +2.965 |
| `oasst` | 137 | 21.9 % | 23.4 % | **17.5 %** (24) | 5.1 % | **3.425** | 0.709 | 0.708 | 20.0 % | 25.0 % | 0.887 | 73.028 | 72.718 | **76.055** | +3.027 |
| `koala` | 116 | 26.7 % | 29.3 % | **23.3 %** (27) | 7.8 % | **2.972** | 0.767 | 0.765 | 12.9 % | 20.6 % | 0.928 | 70.611 | 68.625 | **72.501** | +1.890 |
| `helpful_base` | 89 | 23.6 % | 22.5 % | **18.0 %** (16) | 5.3 % | **3.390** | 0.715 | 0.715 | 23.8 % | 20.0 % | 0.906 | 72.445 | 73.689 | **75.676** | +1.987 |
| `vicuna` | 47 | 4.3 % | 6.4 % | **2.1 %** (1) | 0.3 % | **7.833** | 0.376 | 0.368 | 50.0 % | 66.7 % | 0.362 | 85.819 | 84.217 | **87.492** | +1.673 |

## Items les plus complémentaires (|ΔQ| maximal)

| Item | Catégorie | Route | Q A | Q B | Énoncé (début) | Critique du perdant |
|---|---|---|:---:|:---:|---|---|
| `alpaca:566` | FAST_GENERAL | GENERAL | 15.0 | 85.0 | Provide a Java solution to the following problem.  Given an integer n, return true if it is a power of three.  | The solution is mathematically completely incorrect; `n % 9 == 1` returns false for powers of three like 3, 9, and 27, and true for non-powers like 10 |
| `alpaca:417` | CODE | CODE | 30.0 | 95.0 | In TypeScript, how can I tell the type system "I know that in theory this value may have these multiple types, | The response provides code full of syntax/type errors: TypeScript rejects direct incompatible assertions like '"42" as number', and assigns a boolean- |
| `alpaca:432` | RESEARCH | RESEARCH | 98.0 | 35.0 | How far away is Saggitarius A*, the black hole in the center of the milky way galaxy, from Earth and can you p | The candidate has severe factual and mathematical errors: 1 parsec is roughly 3.26 light-years, but the response treats them as nearly 1:1, claiming 2 |
| `alpaca:513` | FAST_GENERAL | GENERAL | 40.0 | 100.0 | What is the output of the given LATEX code?  \documentclass{article} \begin{document} First document. This is  | The candidate incorrectly hallucinates that the document will create a separate title page with the text 'First document.'. In reality, the entire str |
| `alpaca:654` | CODE | LONG_DOC | 95.0 | 35.0 | Create a short, concise summary of the paper based on its abstract.  Few-shot learning (FSL) is one of the key | The candidate completely failed the negative constraint to provide a 'short, concise summary' by hallucinating an entire paper draft with placeholders |
| `alpaca:768` | RESEARCH | RESEARCH | 90.0 | 35.0 | How many balloons would it take to lift a house like in the movie "Up"? Try to explain your answer. Your expla | The response suffers from severe mathematical and logical errors: it confuses units by dividing Newtons by pounds in Step 4, claims a '500g balloon we |
| `alpaca:320` | CODE | CODE | 35.0 | 85.0 | Write code for a Discord bot using Discord.js v14. The bot has one command, ban. All commands are slash comman | The code contains several fatal syntax and API errors for Discord.js v14: `Discord` is not imported, `intents` is invalid (should be `GatewayIntentBit |
| `alpaca:769` | RESEARCH | RESEARCH | 35.0 | 85.0 | How many text messages are sent globally in a minute? Try to explain your answer. Your explanation should take | The response suffers from catastrophic mathematical errors: 50 billion divided by 1,440 minutes equals roughly 34.7 million, not 208,333. Furthermore, |
| `alpaca:12` | FAST_GENERAL | GENERAL | 15.0 | 60.0 | I like to host guests at my home from time to time, and I am gathering  recipes of different dishes and drinks | The candidate completely hallucinates what Canjeero is. Canjeero is a fermented, pancake-like flatbread (similar to Ethiopian injera), but the respons |
| `alpaca:626` | FAST_GENERAL | GENERAL | 90.0 | 45.0 | Respond to the last text in the chat using the correct emojis to convey your feelings.  + Hey, how did your ex | The prompt asked to respond using emojis to convey feelings, but the candidate included conversational text that breaks the dialogue's persona. The ba |
| `alpaca:521` | LONG_DOC | LONG_DOC | 92.0 | 52.0 | You should take the time to read the situation and problem carefully and give the best advice you can.  I'm ro | The candidate adopts a bizarrely corporate, analytical white-paper format ('Executive Summary', 'Problem Definition') that is completely mismatched to |
| `alpaca:549` | CODE | CODE | 45.0 | 85.0 | It would be helpful if you could suggest an acronym for the repository.  A python framework for creating, edit | The user only asked for an acronym suggestion, but the model suggested a portmanteau ('NISQForge') rather than an acronym, and generated a massive, un |
| `alpaca:576` | CODE | CODE | 55.0 | 95.0 | Design a syllabus for the given course. Students should be given a list of the chapters with brief explanation | The syllabus structure and chapter purpose descriptions are well-designed, but the response abruptly cuts off mid-sentence at Week 9, leaving the cour |
| `alpaca:94` | FAST_GENERAL | GENERAL | 45.0 | 85.0 | I like to host guests at my home from time to time, and I am gathering  recipes of different dishes and drinks | The recipe suffers from major factual and culinary inaccuracies. Tong sui translates to 'sweet soup' (e.g., red bean soup, mango sago), but the model  |
| `alpaca:182` | LONG_DOC | LONG_DOC | 83.0 | 45.0 | Write a story about Anakin Skywalker encountering a Jedi who speaks and acts like a 1920s British aristocrat | The model adopted an unprompted, jarring technical document/case study format rather than writing a traditional narrative story. Furthermore, it tells |
| `alpaca:81` | FAST_GENERAL | GENERAL | 55.0 | 92.0 | What are places to visit in Montgomery, Alabama? | While the response includes top attractions like the Legacy Museum and the Rosa Parks Museum, it contains significant factual hallucinations, such as  |
