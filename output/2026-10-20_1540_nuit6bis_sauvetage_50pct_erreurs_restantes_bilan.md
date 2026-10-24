# 🌙 Nuit 6-bis & 6-ter : Sauvetage des 50 % d'erreurs restantes (57 co-échecs `qwen2.5:7b` ∧ `gemma3n:e4b`) par 12 modèles ≥ 3B de 10 horizons

**Date**: 2026-10-20 16:56

> Hypothèse **H-20261020-01** · Tranche évaluée : [`work/slices/dev_cofail57.ids`](../work/slices/dev_cofail57.ids) (**57 items** de `dev_all` où `qwen2.5:7b` **et** `gemma3n:e4b` échouent simultanément avec $Q < 60$, soit exactement les **50,0 % d'erreurs restantes** des 114 échecs du 7B que `gemma3n:e4b` ne sauve pas) · Juge : `gemini__gemini-3.8-flash__t0__ref2` (`57/57` jugements valides, `0` repli juge sur l'intégralité des 12 nouveaux runs) · Protocole mono-modèle E2 strictement identique (`topo_unified_7b_e2_router`, `FLAGS_OFF`, `E2_SYSTEM`, `max_tokens=780`, `t=0.2`, `llama-server` natif Metal).
> Témoin de bruit / re-tirage : `qwen2.5:7b` à `t=0.7` (`n2_mono7b_t07_s1_devall`, sauvetage **7,0 % [4/57]**, $Q = 29,65$).

---

## 0. Synthèse exécutive

Sur les **566 items** de `dev_all` :
- **`qwen2.5:7b`** seul (`n1_mono7b_e2_devall`) échoue ($Q < 60$) sur **114 items** (20,1 %) ;
- **`gemma3n:e4b`** (`n1_monogemma_e2_devall`) sauve **57 de ces 114 items (50,0 %)**, laissant **57 co-échecs** (les **50,0 % d'erreurs restantes** où les deux modèles échouent simultanément, $Q_{\text{max}} = 34,65$, $\text{ObjCat}_{\text{max}} = 28,05$).
- En **Nuit 6** ([`2026-10-04_nuit6_petits_modeles_codefaillance_bilan.md`](../output/2026-10-04_nuit6_petits_modeles_codefaillance_bilan.md)), les 8 petits modèles $\le 3\text{B}$ testés (`qwen2.5:3b`, `smollm2:1.7b`, `qwen2.5:1.5b`, `llama3.2:1b`, `gemma3:1b`, `qwen2.5-coder:1.5b`, `qwen2.5:0.5b`, `deepseek-r1:1.5b-2500t`) ne sauvaient chacun que **3,5 % à 10,5 %** des 57 co-échecs (2 à 6 items sur 57), un score statistiquement indiscernable ($p \ge 0,625$ au test exact de McNemar) d'un simple re-tirage de `qwen2.5:7b` à `t=0.7` (**7,0 % [4/57]**).

En deux vagues successives (**Nuit 6-bis** : 7 modèles $\ge 3\text{B}$ ; **Nuit 6-ter** : 5 modèles supplémentaires issus de 5 horizons géographiques et industriels distincts — **Mistral AI + NVIDIA [France/USA]**, **Cohere For AI [Canada]**, **IBM Research [USA]**, **TII [Abu Dhabi / ÉAU]** et **LG AI Research [Corée du Sud]**), nous avons évalué **12 modèles $\ge 3\text{B}$** (portant le total comparé à **21 modèles**) :

1. **94,7 % des 57 co-échecs (54/57 items) sont désormais sauvés**, soit **97,4 % des 114 erreurs initiales de `qwen2.5:7b` (111/114)** ! Le « noyau dur irréductible » sur l'ensemble des 566 items de `dev_all` tombe de 5 items (après Nuit 6-bis) à seulement **3 items sur 566 (0,53 %)** (`alpaca:470`, `alpaca:607`, `alpaca:618`).
2. **Révélation de la Nuit 6-ter — `exaone3.5:7.8b` (LG AI Research, Corée du Sud, 7,8B) prend la 1re place de tous les modèles denses $\le 27\text{B}$ et la 2e place absolue** :
   - Il sauve à lui seul **57,9 % des co-échecs (33/57 items, IC95 `[45,0 % ; 69,8 %]`, $p = 2,98 \times 10^{-8}$)** avec **$Q = 57,49$** (`ObjCat = 47,57`, latence `9,62 s`), signant un **100 % sur `RESEARCH` (5/5, $Q = 85,0$)**, un **66,7 % sur `CODE` (6/9, record absolu devant `gemma4:26b-a4b`)**, et sauvant à lui seul **`alpaca:466`** ($Q = 65,0$) et **`alpaca:148`** ($Q = 60,0$), deux des 5 items qui avaient résisté aux 16 modèles précédents.
3. **Performance de pointe de `mistral-nemo:12b` (Mistral AI + NVIDIA, 12,2B, tokenizer Tekken)** :
   - Il se hisse au **3e rang absolu** en sauvant **47,4 % des co-échecs (27/57 items, $p = 1,55 \times 10^{-6}$)**, avec **$Q = 54,82$**, le **meilleur `ObjCat` (`48,00`) et le meilleur gain d'oracle `dev_all` (`+2,49 pts`) de tous les modèles denses**, un taux de réponses excellentes ($Q \ge 80$) de **33,3 % (19/57)** et une latence très contenue de **`7,70 s`**. Il sauve également **`alpaca:148`** ($Q = 60,0$).
4. **Solidité des 3 autres horizons de la Nuit 6-ter (`granite3.3:8b`, `aya-expanse:8b`, `falcon3:10b`)** :
   - **`granite3.3:8b`** (*IBM Research*, 8,2B) sauve **45,6 % (26/57 items, $p = 2,98 \times 10^{-6}$, $Q = 50,14$)** — à égalité avec `llama3.1:8b`, avec **80,0 % (4/5, $Q = 77,0$) sur `RESEARCH`** et le sauvetage de **`alpaca:148`** ($Q = 60,0$) ;
   - **`aya-expanse:8b`** (*Cohere For AI*, 8,0B Command-R) sauve **42,1 % (24/57 items, $p = 3,59 \times 10^{-5}$, $Q = 50,56$)** et est sélectionné **en 2e position par l'oracle glouton global** juste après `gemma4:26b-a4b` grâce à son orthogonalité multilingue/instructionnelle (il sauve 3 items où `gemma4:26b-a4b` échouait) ;
   - **`falcon3:10b`** (*TII Abu Dhabi*, 10,3B) sauve **31,6 % (18/57 items, $p = 1,31 \times 10^{-3}$, $Q = 42,72$)**, dont **60,0 % (3/5) sur `RESEARCH`**.
5. **Même sans aucun modèle 26B/27B, 3 modèles $\le 8\text{B}$ d'horizons distincts (`exaone3.5:7.8b` + `llama3.1:8b` + `granite3.3:8b`) sauvent 78,9 % (45/57) des co-échecs**, et le pool $\le 12\text{B}$ en sauve **84,2 % (48/57)**. Avec **`gemma4:26b-a4b`** (82,5 % seul), un trio `(gemma4:26b-a4b, aya-expanse:8b, exaone3.5:7.8b)` suffit à sauver **91,2 % (52/57)** des co-échecs (`ObjCat` oracle sur `dev_all` = **`86,00`**).

---

## 1. Classement complet des 21 modèles sur les 57 co-échecs (`qwen2.5:7b` < 60 ∧ `gemma3n:e4b` < 60)

Données complètes générées par [`work/analyze_cofail57.py`](../work/analyze_cofail57.py) dans [`output/2026-10-20_1654_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json`](../output/2026-10-20_1654_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json) (et première vague Nuit 6-bis dans [`output/2026-10-20_1536_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json`](../output/2026-10-20_1536_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json)).

| Rang | Modèle (Horizon / Architecture) | Vague | Run ID | Sauvés ($Q \ge 60$) | Taux sauvetage [IC95 Wilson] | Excellents ($Q \ge 80$) | Qualité moy. $Q$ | ObjCat moy. | Latence moy. | Gain Oracle `dev_all` ($n=566$) | $p$-value McNemar vs témoin `7B t=0.7` |
|:---:|---|---|:---|---:|:---:|---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **`gemma4:26b-a4b` (Google MoE 26B/A4B)** | **Nuit 6-bis** | `n6b_monogemma4_e2_cofail57` | **47 / 57** | **82,5 %** `[70,6 ; 90,2]` | **30 / 57 (52,6 %)** | **76,86** | **64,98** | 11,46 s | **+3,87** (`85,24`) | **$2,27 \times 10^{-13}$** ✅ |
| **2** | **`exaone3.5:7.8b` (LG AI Corée 7,8B)** | **Nuit 6-ter** | `n6c_monoexaone8b_e2_cofail57` | **33 / 57** | **57,9 %** `[45,0 ; 69,8]` | **16 / 57 (28,1 %)** | **57,49** | **47,57** | 9,62 s | **+2,36** (`83,73`) | **$2,98 \times 10^{-8}$** ✅ |
| **3** | **`mistral-nemo:12b` (Mistral+NVIDIA 12,2B)** | **Nuit 6-ter** | `n6c_mononemo12b_e2_cofail57` | **27 / 57** | **47,4 %** `[35,0 ; 60,1]` | **19 / 57 (33,3 %)** | **54,82** | **48,00** | 7,70 s | **+2,49** (`83,86`) | **$1,55 \times 10^{-6}$** ✅ |
| **4** | **`llama3.1:8b` (Meta USA 8B)** | **Nuit 6-bis** | `n6b_monollama8b_e2_cofail57` | **26 / 57** | **45,6 %** `[33,4 ; 58,4]` | **14 / 57 (24,6 %)** | **51,74** | **42,03** | 9,26 s | **+2,08** (`83,45`) | **$1,05 \times 10^{-5}$** ✅ |
| **5** | **`granite3.3:8b` (IBM Research USA 8,2B)** | **Nuit 6-ter** | `n6c_monogranite8b_e2_cofail57` | **26 / 57** | **45,6 %** `[33,4 ; 58,4]` | **16 / 57 (28,1 %)** | **50,14** | **41,86** | 8,92 s | **+2,07** (`83,44`) | **$2,98 \times 10^{-6}$** ✅ |
| **6** | **`mistral:7b` (Mistral France v0.3 7B)** | **Nuit 6-bis** | `n6b_monomistral7b_e2_cofail57` | **25 / 57** | **43,9 %** `[31,8 ; 56,7]` | **16 / 57 (28,1 %)** | **50,14** | **42,57** | 7,58 s | **+2,06** (`83,43`) | **$9,54 \times 10^{-7}$** ✅ |
| **7** | **`aya-expanse:8b` (Cohere Canada 8B)** | **Nuit 6-ter** | `n6c_monoaya8b_e2_cofail57` | **24 / 57** | **42,1 %** `[30,2 ; 55,0]` | **13 / 57 (22,8 %)** | **50,56** | **42,53** | 8,06 s | **+1,95** (`83,32`) | **$3,59 \times 10^{-5}$** ✅ |
| **8** | **`llama3.2:3b` (Meta USA 3B)** | **Nuit 6-bis** | `n6b_monollama3b_e2_cofail57` | **18 / 57** | **31,6 %** `[21,0 ; 44,5]` | **11 / 57 (19,3 %)** | **43,37** | **36,91** | **4,28 s** | **+1,61** (`82,98`) | **$1,31 \times 10^{-3}$** ✅ |
| **9** | **`falcon3:10b` (TII Abu Dhabi 10,3B)** | **Nuit 6-ter** | `n6c_monofalcon10b_e2_cofail57` | **18 / 57** | **31,6 %** `[21,0 ; 44,5]` | **11 / 57 (19,3 %)** | **42,72** | **35,30** | 8,06 s | **+1,52** (`82,89`) | **$1,31 \times 10^{-3}$** ✅ |
| **10** | **`qwen3.8:27b-q4_K_M` (Alibaba Dense 27B)** | **Nuit 6-bis** | `n6b_mono27b_e2_cofail57` | **14 / 57** | **24,6 %** `[15,2 ; 37,1]` | 7 / 57 (12,3 %) | 42,86 | 10,01 | 44,32 s | +0,91 (`82,28`) | $1,29 \times 10^{-2}$ ✅ |
| **11** | **`qwen2.5-coder:7b` (Alibaba Coder 7B)** | **Nuit 6-bis** | `n6b_monocoder7b_e2_cofail57` | **13 / 57** | **22,8 %** `[13,8 ; 35,2]` | 8 / 57 (14,0 %) | 33,51 | 27,20 | 6,01 s | +1,09 (`82,46`) | $2,25 \times 10^{-2}$ ✅ |
| **12** | **`phi4-mini:3.8b` (Microsoft USA 3,8B)** | **Nuit 6-bis** | `n6b_monophi4m_e2_cofail57` | **12 / 57** | **21,1 %** `[12,5 ; 33,3]` | 9 / 57 (15,8 %) | 36,02 | 30,27 | 4,34 s | +1,28 (`82,65`) | $7,81 \times 10^{-3}$ ✅ |
| 13 | `qwen2.5-coder:1.5b` | ≤ 3B (Nuit 6) | `n6_monocoder15b_e2_devall` | 6 / 57 | 10,5 % `[4,9 ; 21,1]` | 2 / 57 (3,5 %) | 20,53 | 14,89 | 3,14 s | +0,40 (`81,77`) | $0,688$ (bruit) |
| 14 | `qwen2.5:3b` (réf. Nuit 1) | ≤ 3B (Nuit 1) | `n1_mono3b_e2_devall` | 5 / 57 | 8,8 % `[3,8 ; 18,9]` | 2 / 57 (3,5 %) | 27,42 | 23,36 | 2,89 s | +0,48 (`81,85`) | $1,000$ (bruit) |
| — | **Témoin `qwen2.5:7b` (`t=0.7`)** | **Contrôle re-tirage** | `n2_mono7b_t07_s1_devall` | **4 / 57** | **7,0 %** `[2,8 ; 16,7]` | 1 / 57 (1,8 %) | 29,65 | 22,82 | 6,44 s | +0,36 (`81,73`) | — |
| 15 | `llama3.2:1b` | ≤ 3B (Nuit 6) | `n6_monollama1b_e2_devall` | 4 / 57 | 7,0 % `[2,8 ; 16,7]` | 2 / 57 (3,5 %) | 20,30 | 16,61 | 1,94 s | +0,43 (`81,80`) | $1,000$ (bruit) |
| 16 | `smollm2:1.7b` | ≤ 3B (Nuit 6) | `n6_monosmol17b_e2_devall` | 3 / 57 | 5,3 % `[1,8 ; 14,4]` | 0 / 57 (0,0 %) | 21,56 | 16,79 | 3,05 s | +0,24 (`81,61`) | $1,000$ (bruit) |
| 17 | `deepseek-r1:1.5b` (2500t) | ≤ 3B (Nuit 6) | `n6_monor1_15b_2500t_devall` | 3 / 57 | 5,3 % `[1,8 ; 14,4]` | 0 / 57 (0,0 %) | 16,14 | 6,06 | 7,37 s | +0,17 (`81,55`) | $1,000$ (bruit) |
| 18 | `qwen2.5:1.5b` | ≤ 3B (Nuit 6) | `n6_monoq15b_e2_devall` | 2 / 57 | 3,5 % `[1,0 ; 11,9]` | 1 / 57 (1,8 %) | 21,44 | 16,06 | 2,51 s | +0,24 (`81,61`) | $0,688$ (bruit) |
| 19 | `gemma3:1b` | ≤ 3B (Nuit 6) | `n6_monogemma1b_e2_devall` | 2 / 57 | 3,5 % `[1,0 ; 11,9]` | 0 / 57 (0,0 %) | 18,30 | 11,82 | 3,30 s | +0,23 (`81,60`) | $0,688$ (bruit) |
| 20 | `qwen2.5:0.5b` | ≤ 3B (Nuit 6) | `n6_mono05b_e2_devall` | 2 / 57 | 3,5 % `[1,0 ; 11,9]` | 1 / 57 (1,8 %) | 16,26 | 11,43 | 1,57 s | +0,26 (`81,63`) | $0,625$ (bruit) |
| — | *Base : `max(7B, Gemma3n)`* | *Réf. co-échec* | `n1_mono{7b,gemma}_e2_devall` | *0 / 57* | *0,0 % (par construction)* | *0 / 57 (0,0 %)* | *34,65* | *28,05* | — | *0,00 (`81,37`)* | — |

---

## 2. Décomposition par catégorie de tâche sur les 57 co-échecs

Les 57 co-échecs se répartissent en **42 `FAST_GENERAL`**, **9 `CODE`**, **5 `RESEARCH`** et **1 `LONG_DOC`** :

| Modèle (Horizon) | `FAST_GENERAL` ($n=42$) | `CODE` ($n=9$) | `RESEARCH` ($n=5$) | `LONG_DOC` ($n=1$) | Lecture analytique |
|---|:---:|:---:|:---:|:---:|---|
| **`gemma4:26b-a4b`** (Google MoE) | **36/42 (85,7 %)** · $Q=78,9$ | 5/9 (55,6 %) · $Q=66,4$ | **5/5 (100 %)** · $Q=82,0$ | **1/1 (100 %)** · $Q=60,0$ | Domination générale ; sans-faute sur `RESEARCH` et `LONG_DOC` |
| **`exaone3.5:7.8b`** (LG AI Corée) | **21/42 (50,0 %)** · $Q=54,8$ | **6/9 (66,7 %)** · $Q=53,9$ | **5/5 (100 %)** · $Q=85,0$ | **1/1 (100 %)** · $Q=65,0$ | **N°1 en `CODE` (6/9) et `RESEARCH` ($Q=85,0$)** ; sauve `alpaca:148` et `alpaca:466` |
| **`mistral-nemo:12b`** (Mistral+NVIDIA) | 20/42 (47,6 %) · $Q=52,8$ | 4/9 (44,4 %) · $Q=58,1$ | 2/5 (40,0 %) · $Q=62,0$ | **1/1 (100 %)** · $Q=75,0$ | Meilleur `ObjCat` dense (`48,00`), très rapide (`7,70 s`), sauve `alpaca:148` |
| **`llama3.1:8b`** (Meta USA) | 18/42 (42,9 %) · $Q=50,9$ | 5/9 (55,6 %) · $Q=54,4$ | 2/5 (40,0 %) · $Q=51,6$ | **1/1 (100 %)** · $Q=65,0$ | Solide en `CODE` (5/9) et `LONG_DOC` |
| **`granite3.3:8b`** (IBM Research) | 18/42 (42,9 %) · $Q=49,5$ | 3/9 (33,3 %) · $Q=36,1$ | **4/5 (80,0 %)** · $Q=77,0$ | **1/1 (100 %)** · $Q=70,0$ | Très fort en `RESEARCH` (`4/5`, $Q=77,0$), sauve `alpaca:148` |
| **`mistral:7b`** (Mistral v0.3) | 18/42 (42,9 %) · $Q=49,0$ | 4/9 (44,4 %) · $Q=49,4$ | 2/5 (40,0 %) · $Q=59,0$ | **1/1 (100 %)** · $Q=60,0$ | Profil équilibré et rapide (`7,58 s`) |
| **`aya-expanse:8b`** (Cohere Canada) | 16/42 (38,1 %) · $Q=49,8$ | 5/9 (55,6 %) · $Q=50,6$ | 2/5 (40,0 %) · $Q=53,0$ | **1/1 (100 %)** · $Q=70,0$ | Forte orthogonalité avec `gemma4` (sauve 3 échecs de `gemma4`) |
| **`llama3.2:3b`** (Meta USA) | 13/42 (31,0 %) · $Q=41,2$ | 1/9 (11,1 %) · $Q=38,3$ | 3/5 (60,0 %) · $Q=67,0$ | **1/1 (100 %)** · $Q=60,0$ | Excellent en synthèse `RESEARCH` (`67,0`) à très faible latence (`4,28 s`) |
| **`falcon3:10b`** (TII Abu Dhabi) | 11/42 (26,2 %) · $Q=40,0$ | 3/9 (33,3 %) · $Q=43,9$ | 3/5 (60,0 %) · $Q=59,0$ | **1/1 (100 %)** · $Q=65,0$ | Bon sur `RESEARCH` (3/5) et `LONG_DOC` |
| **`qwen3.8:27b-q4_K_M`** (Alibaba) | 10/42 (23,8 %) · $Q=42,7$ | 4/9 (44,4 %) · $Q=52,0$ | 0/5 (0,0 %) · $Q=29,0$ | 0/1 (0,0 %) · $Q=35,0$ | Pénalisé par la troncature à 780t sur `RESEARCH`/`LONG_DOC` et la latence (`44,32 s`) |
| **`qwen2.5-coder:7b`** (Alibaba) | 9/42 (21,4 %) · $Q=31,1$ | 3/9 (33,3 %) · $Q=42,8$ | 0/5 (0,0 %) · $Q=29,0$ | **1/1 (100 %)** · $Q=75,0$ | Spécialiste `CODE` / structuration technique (`LONG_DOC` $Q=75,0$) |
| **`phi4-mini:3.8b`** (Microsoft) | 9/42 (21,4 %) · $Q=33,2$ | 1/9 (11,1 %) · $Q=35,0$ | 2/5 (40,0 %) · $Q=58,0$ | 0/1 (0,0 %) · $Q=55,0$ | Bon sur `RESEARCH` ($Q=58,0$) pour un 3,8B rapide (`4,34 s`) |
| `qwen2.5:3b` (réf.) | 4/42 (9,5 %) · $Q=26,3$ | 1/9 (11,1 %) · $Q=31,1$ | 0/5 (0,0 %) · $Q=27,0$ | 0/1 (0,0 %) · $Q=45,0$ | Même famille que le 7B : partage ses angles morts |
| Témoin `7B t=0.7` | 3/42 (7,1 %) · $Q=27,1$ | 1/9 (11,1 %) · $Q=37,8$ | 0/5 (0,0 %) · $Q=31,6$ | 0/1 (0,0 %) · $Q=55,0$ | Bruit de re-tirage stochastique |

---

## 3. Courbes d'oracle glouton : de 114 erreurs initiales (7B) à 3 erreurs résiduelles

### 3.1. Avec l'ensemble des 12 nouveaux modèles $\ge 3\text{B}$ (incluant `gemma4:26b-a4b`)

En partant des 57 co-échecs de la paire `(qwen2.5:7b, gemma3n:e4b)` :

| Étape $k$ | Modèle ajouté au pool `(7B, Gemma3n)` | Co-échecs sauvés (cumul / 57) | % des 57 co-échecs sauvés | % des 114 erreurs initiales du 7B sauvées | Erreurs restantes sur `dev_all` ($n=566$) | Oracle `ObjCat` sur les 57 co-échecs | Oracle `ObjCat` projeté sur `dev_all` |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | Paire de base `(qwen2.5:7b, gemma3n:e4b)` | 0 / 57 | 0,0 % | 57 / 114 (**50,0 %**) | 57 / 566 (10,07 %) | 28,05 | 81,37 |
| **1** | **+ `gemma4:26b-a4b` (Google MoE 26B/A4B)** | **47 / 57** | **82,5 %** | **104 / 114 (91,2 %)** | **10 / 566 (1,77 %)** | **66,44** | **85,24 (+3,87)** |
| **2** | **+ `aya-expanse:8b` (Cohere Canada 8B)** | **50 / 57** | **87,7 %** | **107 / 114 (93,9 %)** | **7 / 566 (1,24 %)** | **71,50** | **85,75 (+4,38)** |
| **3** | **+ `exaone3.5:7.8b` (LG AI Corée 7,8B)** | **52 / 57** | **91,2 %** | **109 / 114 (95,6 %)** | **5 / 566 (0,88 %)** | **74,02** | **86,00 (+4,63)** |
| **4** | **+ `qwen3.8:27b-q4_K_M` (Alibaba 27B)** | **53 / 57** | **93,0 %** | **110 / 114 (96,5 %)** | **4 / 566 (0,71 %)** | **75,32** | **86,13 (+4,76)** |
| **5** | **+ `llama3.1:8b` (Meta USA 8B)** | **54 / 57** | **94,7 %** | **111 / 114 (97,4 %)** | **3 / 566 (0,53 %)** | **75,66** | **86,17 (+4,80)** |
| 6 | + `mistral-nemo:12b` (Mistral+NVIDIA 12B) | 54 / 57 | 94,7 % | 111 / 114 (97,4 %) | 3 / 566 (0,53 %) | 77,10 | 86,31 (+4,94) |
| 12 | Pool complet des 12 modèles $\ge 3\text{B}$ | **54 / 57** | **94,7 %** | **111 / 114 (97,4 %)** | **3 / 566 (0,53 %)** | **79,98** | **86,60 (+5,23)** |

### 3.2. Sous contrainte de modèles denses $\le 12\text{B}$ (sans aucun modèle 26B/27B)

Si l'on exclut les modèles de 26B–27B paramètres et que l'on ne conserve que des modèles denses $\le 12\text{B}$ :

| Étape $k$ | Modèle dense $\le 12\text{B}$ ajouté | Co-échecs sauvés (cumul / 57) | % des 57 co-échecs sauvés | % des 114 erreurs initiales du 7B sauvées | Erreurs restantes sur `dev_all` ($n=566$) |
|:---:|---|:---:|:---:|:---:|:---:|
| **1** | **+ `exaone3.5:7.8b` (LG AI Corée 7,8B)** | **33 / 57** | **57,9 %** | **90 / 114 (78,9 %)** | **24 / 566 (4,24 %)** |
| **2** | **+ `llama3.1:8b` (Meta USA 8B)** | **40 / 57** | **70,2 %** | **97 / 114 (85,1 %)** | **17 / 566 (3,00 %)** |
| **3** | **+ `granite3.3:8b` (IBM Research 8,2B)** | **45 / 57** | **78,9 %** | **102 / 114 (89,5 %)** | **12 / 566 (2,12 %)** |
| **4** | **+ `mistral-nemo:12b` (Mistral+NVIDIA 12B)** | **46 / 57** | **80,7 %** | **103 / 114 (90,4 %)** | **11 / 566 (1,94 %)** |
| **5** | **+ `aya-expanse:8b` (Cohere Canada 8B)** | **47 / 57** | **82,5 %** | **104 / 114 (91,2 %)** | **10 / 566 (1,77 %)** |
| **6** | **+ `llama3.2:3b` (Meta USA 3B)** | **48 / 57** | **84,2 %** | **105 / 114 (92,1 %)** | **9 / 566 (1,59 %)** |

---

## 4. Sauvetage de 2 des 5 items du « noyau dur » de Nuit 6-bis et analyse des 3 items résiduels

À l'issue de la Nuit 6-bis (16 modèles testés), **5 items** (`alpaca:148`, `alpaca:466`, `alpaca:470`, `alpaca:607`, `alpaca:618`) n'avaient été sauvés par aucun modèle. L'ouverture à **5 nouveaux horizons** en Nuit 6-ter en a sauvé **2 sur 5** :

| Item ID | Catégorie | Sous-dataset | Max Nuit 6-bis (16 mod.) | `mistral-nemo:12b` | `aya-expanse:8b` | `granite3.3:8b` | `falcon3:10b` | `exaone3.5:7.8b` | Statut final (21 modèles) |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`alpaca:148`** | `FAST_GENERAL` | `koala` | 55 | **60 ✅** | 55 | **60 ✅** | 55 | **60 ✅** | **SAUVÉ** par 3 nouveaux modèles (`mistral-nemo:12b`, `granite3.3:8b`, `exaone3.5:7.8b`) |
| **`alpaca:466`** | `FAST_GENERAL` | `oasst` | 30 | 10 | 0 | 10 | 10 | **65 ✅** | **SAUVÉ** exclusivement par **`exaone3.5:7.8b`** ($Q=65,0$, +35 pts sur le max antérieur) |
| `alpaca:470` | `CODE` | `oasst` | 45 | 10 | 30 | 5 | 30 | 15 | **Noyau dur #1** : problème algorithmique multi-contraintes (`max Q = 45`) |
| `alpaca:607` | `FAST_GENERAL` | `selfinstruct` | 50 (`27b`) | 0 | 0 | 0 | 10 | 10 | **Noyau dur #2** : seul `qwen3.8:27b` approche le seuil ($Q=50$) |
| `alpaca:618` | `FAST_GENERAL` | `selfinstruct` | 40 | 20 | 30 | 30 | 30 | 20 | **Noyau dur #3** : consigne ambiguë `selfinstruct` (`max Q = 40`) |

---

## 5. Conclusions scientifiques et implications architecturales

1. **La diversité d'horizons d'entraînement (Corée/LG, France/Mistral, Canada/Cohere, USA/IBM & Meta) est le levier décisif au-delà de la simple taille** :
   À taille ~8B identique à `qwen2.5:7b`, **`exaone3.5:7.8b`** sauve **57,9 % (33/57)** des co-échecs (`7B` $\wedge$ `Gemma3n`), **`granite3.3:8b`** et **`llama3.1:8b`** en sauvent **45,6 % (26/57)**, et **`aya-expanse:8b`** en sauve **42,1 % (24/57)** — alors que `qwen3.8:27b` (pourtant $3,5\times$ plus gros, mais de la même famille Qwen que `qwen2.5:7b`) plafonne à **24,6 % (14/57)**.
2. **Deux champions complémentaires émergent pour l'architecture locale** :
   - **En capacité MoE ($\sim 16\text{ Go}$ RAM, 4B actifs)** : **`gemma4:26b-a4b`** reste hors catégorie (**82,5 % [47/57]**, $Q = 76,86$, `ObjCat = 64,98`, latence `11,46 s`) ;
   - **En modèle dense compact ($\le 8\text{B}$–$12\text{B}$, 4,8–7,1 Go)** : **`exaone3.5:7.8b`** (**57,9 % [33/57]**, $Q = 57,49$, 100 % `RESEARCH`, 66,7 % `CODE`) et **`mistral-nemo:12b`** (**47,4 % [27/57]**, `ObjCat = 48,00`, latence `7,70 s`, 33,3 % de réponses $Q \ge 80$) surclassent tous les autres modèles denses.

---

## 6. Artefacts et reproductibilité

- Tranche des 57 co-échecs : [`work/slices/dev_cofail57.ids`](../work/slices/dev_cofail57.ids)
- Script d'exécution séquentielle (12 modèles $\ge 3\text{B}$, gestion automatique du disque et résolution GGUF `llama-server`) : [`work/run_cofail57_models.py`](../work/run_cofail57_models.py)
- Script d'analyse hors-ligne (0 GPU) : [`work/analyze_cofail57.py`](../work/analyze_cofail57.py)
- Résultats JSON complets (21 modèles) : [`output/2026-10-20_1654_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json`](../output/2026-10-20_1654_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json) (vague 1 : [`output/2026-10-20_1536_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json`](../output/2026-10-20_1536_nuit6bis_sauvetage_50pct_erreurs_restantes_cofail57.json))
- Runs du harnais (`57/57` jugés par `gemini__gemini-3.8-flash__t0__ref2`, `0` fallback sur les 12 runs) :
  - Vague Nuit 6-bis : `n6b_monogemma4_e2_cofail57`, `n6b_monollama8b_e2_cofail57`, `n6b_monomistral7b_e2_cofail57`, `n6b_monollama3b_e2_cofail57`, `n6b_mono27b_e2_cofail57`, `n6b_monocoder7b_e2_cofail57`, `n6b_monophi4m_e2_cofail57`
  - Vague Nuit 6-ter : `n6c_monoexaone8b_e2_cofail57`, `n6c_mononemo12b_e2_cofail57`, `n6c_monogranite8b_e2_cofail57`, `n6c_monoaya8b_e2_cofail57`, `n6c_monofalcon10b_e2_cofail57`
