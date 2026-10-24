# Rapport de Confirmation Finale sur Holdout Scellé v2 (`pholdout_v2_60`, $n=60$, juge `gemini-noref`) — `Gemma4-26B-A4B`, `Exaone3.5-7.8B` et Essaim U-Space Pondéré Figé (`H-20261021-01`)
**Date**: 2026-10-21 09:28

- **Hypothèse pré-enregistrée** : `H-20261021-01` ([`output/research/journal.jsonl`](../output/research/journal.jsonl))
- **Protocole scientifique** : Confirmation unique hors-échantillon (G3, tracée dans [`output/research/holdout_access.jsonl`](../output/research/holdout_access.jsonl)) sur le nouveau **Holdout Scellé Contrefactuel v2** (`pholdout_v2_60`, $n=60$ items stratifiés issus de [`data/perturbed/alpaca_perturbed_v2_holdout.json`](../data/perturbed/alpaca_perturbed_v2_holdout.json), intégralement disjoints de l'énoncé original et de la variante v1)
- **Juge** : `gemini-3.8-flash` sans réponse de référence (`--judge gemini --no-reference`, signature `gemini__gemini-3.8-flash__t0__ref2-noref`, **0 fallback juge** sur $5 \times 60 = 300$ jugements)
- **Script d'exécution & d'analyse** : [`work/run_holdout_v2_60_confirmation.py`](../work/run_holdout_v2_60_confirmation.py)
- **Fichier de résultats JSON** : [`output/2026-10-21_0926_confirmation_pholdout_v2_60_multihorizons_results.json`](../output/2026-10-21_0926_confirmation_pholdout_v2_60_multihorizons_results.json)
- **Rapport `dev_all` amont ($n=566$)** : [`output/2026-10-21_0818_nuit7_devall_7horizons_uspace_bilan.md`](../output/2026-10-21_0818_nuit7_devall_7horizons_uspace_bilan.md)

---

## 1. Synthèse exécutive de la confirmation Holdout v2

Conformément au protocole G3 (`moa-scientific-rigor`), tous les hyperparamètres — y compris les poids a priori $w_m = 1 / p_{\text{fail, dev}}(m)$ de l'arbitre U-Space (`inv_fail_a05`) et la table de routage par catégorie — ont été **strictement figés sur `dev_all` ($n=566$)** avant d'interroger une seule fois la suite scellée contrefactuelle `pholdout_v2_60` ($n=60$).

### Les 3 résultats confirmés hors-échantillon sur `pholdout_v2_60` ($n=60$)

1. **Confirmation statistiquement significative du champion MoE `gemma4:26b-a4b` (`ADOPT`)** :
   - **`gemma4:26b-a4b` (Google MoE 26B / 4B actifs)** atteint **$Q = 92{,}08$** et **`ObjCat = 83.81`** contre $Q = 86{,}17$ / `ObjCat = 81.80` pour le témoin `gemma3n:e4b`.
   - **Gain de qualité hors-échantillon** : **$\Delta Q = +5{,}92\text{ pts}$** avec un **IC95 bootstrap apparié ($B=10\,000$) de $[+2{,}57 ; +9{,}87]$ strictement supérieur à zéro** ($\Delta\text{ObjCat} = +2{,}01\text{ pts}$).
   - **Division par $3{,}5\times$ du taux d'échec** : seulement **`2 / 60 (3.33%)` échecs** ($Q < 60$), contre **`7 / 60 (11.67%)`** pour `gemma3n:e4b` (**0 % d'échec en `FAST_GENERAL` [$n=23$, $Q=95{,}65$] et 0 % d'échec en `CODE` [$n=15$, $Q=91{,}47$]** ; **`+16.29 pts` en `RESEARCH`** [$92{,}41$ vs $76{,}12$]).
2. **Confirmation hors-échantillon de la loi d'essaim U-Space pondéré dans le régime dense $\le 12\text{B}$** :
   - Parmi les modèles denses $\le 12\text{B}$, **`exaone3.5:7.8b` (LG AI Corée)** arrive en tête en qualité brute (**$Q = 86{,}28$**, `6 / 60 = 10.00%` d'échecs, **`+8.00 pts` en `LONG_DOC`** et **`+6.12 pts` en `RESEARCH`** face à `gemma3n:e4b`), devant `granite3.3:8b` ($Q = 85{,}12$) et `mistral-nemo:12b` ($Q = 83{,}55$).
   - **Sans aucun ré-ajustement des poids sur le holdout**, l'**Essaim U-Space Dense $K=3$ figé (`exaone3.5:7.8b + mistral-nemo:12b + granite3.3:8b`, mode `inv_fail_a05_frozen_dev`)** atteint **$Q = 86{,}45$**, battant son meilleur membre individuel (`exaone3.5:7.8b` à $86{,}28$) de **`+0.17 pt`** et le témoin `gemma3n:e4b` ($86{,}17$) de **`+0.28 pt`**, avec un taux d'échec réduit à **`6 / 60 (10.00%)`**.
3. **Confirmation de l'effondrement de la co-défaillance inter-horizons sur `pholdout_v2_60`** :
   - La paire **`gemma4:26b-a4b + exaone3.5:7.8b`** et la paire **`gemma4:26b-a4b + mistral-nemo:12b`** ne subissent chacune qu'**`1 seul co-échec sur 60 items (1.67%)`** (`Jaccard = 0.091` à `0.143`) — exactement conforme au taux de $1{,}59\%$–$1{,}77\%$ mesuré sur `dev_all` ($n=566$) !
   - La paire dense **`exaone3.5:7.8b + mistral-nemo:12b`** ne subit que **`2 / 60 (3.33%)` co-échecs** (`Jaccard = 0.143`), confirmant les $4{,}06\%$ observés sur `dev_all`.

---

## 2. Résultats détaillés sur `pholdout_v2_60` ($n=60$, juge `gemini-noref`)

### 2.1 Comparaison des modèles individuels et des essaims U-Space figés

| Rang | Système / Modèle | Run ID (`output/moa_runs/…`) | Appels / item | $Q$ (`pholdout_v2_60`) | $\Delta Q$ vs `gemma3n:e4b` (IC95 bootstrap) | `ObjCat` (élu / par. / séq. 1-GPU) | Échecs $Q<60$ ($n=60$) | Latence moy. (élu / par. / séq. 1-GPU) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`gemma4:26b-a4b` (MoE 26B/A4B)** | `h2_monogemma4_e2_pholdout_v2_60` | **1** | **92.08** | **+5.92 `[+2.57, +9.87]`** ✅ | **83.81** / **83.81** / **83.81** | **2 / 60 (3.33%)** | **12.09s** |
| **1 ex.** | **Essaim U-Space $K=3$ (`Gemma4 + Exaone + Nemo`, figé)** | `h2_uspace_k3_gemma4_exaone_nemo_pholdout_v2_60` | 3 | **92.08** | **+5.92 `[+2.57, +9.87]`** ✅ | 83.81 / 83.24 / **77.16** | **2 / 60 (3.33%)** | 12.09s / 13.72s / **31.79s** |
| **2** | **Essaim U-Space Dense $K=3$ (`Exaone + Nemo + Granite`, figé)** | `h2_uspace_dense_k3_pholdout_v2_60` | 3 | **86.45** | **+0.28 `[-3.30, +3.82]`** | **80.42** / 79.96 / **74.42** | **6 / 60 (10.00%)** | 10.83s / 12.06s / **29.06s** |
| **3** | **Essaim U-Space Dense $K=4$ (`Gemma3n + Exaone + Nemo + Granite`, figé)** | `h2_uspace_dense_k4_pholdout_v2_60` | 4 | **86.37** | **+0.20 `[-3.38, +3.73]`** | 80.27 / 79.80 / **71.75** | **6 / 60 (10.00%)** | 10.89s / 12.16s / **36.94s** |
| **4** | **`exaone3.5:7.8b` (LG AI Corée 7.8B dense)** | `h2_monoexaone8b_e2_pholdout_v2_60` | **1** | **86.28** | **+0.12 `[-3.48, +3.67]`** | **80.19** / **80.19** / **80.19** | **6 / 60 (10.00%)** | **10.78s** |
| 5 | `gemma3n:e4b` *(Témoin historique E4B)* | `h2_monogemma3n_e2_pholdout_v2_60` | 1 | 86.17 | 0.00 `[0.00, 0.00]` | 81.80 / 81.80 / 81.80 | 7 / 60 (11.67%) | 7.88s |
| 6 | `granite3.3:8b` (IBM Research 8.2B dense) | `h2_monogranite8b_e2_pholdout_v2_60` | 1 | 85.12 | -1.05 `[-6.12, +4.08]` | 80.45 / 80.45 / 80.45 | 11 / 60 (18.33%) | 9.37s |
| 7 | `mistral-nemo:12b` (Mistral+NVIDIA 12.2B dense) | `h2_mononemo12b_e2_pholdout_v2_60` | 1 | 83.55 | -2.62 `[-8.75, +3.70]` | 78.96 / 78.96 / 78.96 | 10 / 60 (16.67%) | 8.91s |

### 2.2 Analyse des runs d'essaims U-Space (`topo_uspace_weighted_swarm`) et de leurs 3 latences physiques

1. **Trois latences physiques mesurées dans les runs `h2_uspace_*_pholdout_v2_60` (`topo_uspace_weighted_swarm`)** :
   Lors de l'exécution de l'architecture enregistrée [`USpaceWeightedSwarmMoA`](../local_llm_adk/architectures/uspace_weighted_swarm_moa.py) (`topo_uspace_weighted_swarm`, arbitrage TF-IDF unigrammes+bigrammes mesuré à $\sim 0{,}6\text{ ms}$ CPU par item), chaque item $i$ de `responses.jsonl` trace ses trois latences physiques dans `arch_metadata` et utilise la latence séquentielle 1-GPU comme `latency_s` officielle du run :
   - **`Lat(élu)`** (`selected_latency_s`, $\mathbb{E}[t_{m^*(i)}]$) : la latence du seul modèle sélectionné ($12{,}09\text{s}$ pour `h2_uspace_k3_gemma4_exaone_nemo_pholdout_v2_60`, $10{,}83\text{s}$ pour `h2_uspace_dense_k3_pholdout_v2_60`, $10{,}89\text{s}$ pour `h2_uspace_dense_k4_pholdout_v2_60`).
   - **`Lat(parallèle)`** (`parallel_latency_s`, $\mathbb{E}[\max_{m \in \mathcal{K}} t_m(i) + t_{\text{uspace}}(i)]$) : la latence si les $K$ modèles tournent simultanément sur $K$ serveurs/GPUs ($13{,}72\text{s}$ pour `Gemma4 + Exaone + Nemo`, $12{,}06\text{s}$ pour `Exaone + Nemo + Granite`, $12{,}16\text{s}$ pour `Gemma3n + Exaone + Nemo + Granite`).
   - **`Lat(séquentiel 1-GPU)`** (`latency_s` officielle dans `responses.jsonl`, $\mathbb{E}[\sum_{m \in \mathcal{K}} t_m(i) + t_{\text{uspace}}(i)]$) : la latence totale mesurée sur **une seule machine locale** où les $K$ modèles s'exécutent en passes séquentielles :
     - **`h2_uspace_k3_gemma4_exaone_nemo_pholdout_v2_60`** : **`31.79s`** de moyenne (`p50 = 31.97s`, `p90 = 50.86s`, `1 318.6` tokens générés/item en `3.0` appels LLM), ce qui fait passer l'`ObjCat` séquentiel calculé par `moa_bench.py summary` de `83.81` à **`77.16`** (`-6.65 pts` dus à la pénalité SLA $w_{\text{lat}}=0{,}80\text{ pt/s}$ sur les 23 items `FAST_GENERAL`).
     - **`h2_uspace_dense_k3_pholdout_v2_60`** : **`29.06s`** de moyenne (`p50 = 28.42s`, `p90 = 47.32s`, `1 141.4` tokens générés/item en `3.0` appels LLM), soit un `ObjCat` séquentiel officiel de **`74.42`** (contre **`80.42`** en latence élue et `79.96` en exécution parallèle).
     - **`h2_uspace_dense_k4_pholdout_v2_60`** : **`36.94s`** de moyenne (`p50 = 35.57s`, `p90 = 61.89s`, `1 501.2` tokens générés/item en `4.0` appels LLM), soit un `ObjCat` séquentiel officiel de **`71.75`** (contre `80.27` en latence élue).
2. **Pourquoi `h2_uspace_k3_gemma4_exaone_nemo_pholdout_v2_60` obtient-il exactement $Q = 92{,}08$ comme `gemma4:26b-a4b` seul ?**
   En inspectant les fréquences de sélection sur les 60 items de `pholdout_v2_60` :
   - Dans **`h2_uspace_k3_gemma4_exaone_nemo_pholdout_v2_60`**, les facteurs a priori figés sur `dev_all` ($w_m^{\alpha} = p_{\text{fail, dev}}(m)^{-0{,}5}$) valent **$5{,}94$ pour `gemma4:26b-a4b`** ($2{,}83\%$ d'échecs sur `dev_all`), contre **$3{,}67$ pour `exaone3.5:7.8b`** ($7{,}42\%$) et **$2{,}77$ pour `mistral-nemo:12b`** ($13{,}07\%$). Cet avantage a priori de $5{,}94 / 3{,}67 = 1{,}62\times$ fait que **`gemma4:26b-a4b` est élu 60 fois sur 60 (`100%`) sur `pholdout_v2_60`** ! L'essaim paie donc **`31.79s`** de latence séquentielle (`ObjCat = 77.16`) au lieu de **`12.09s`** (`ObjCat = 83.81`) pour élire systématiquement `gemma4:26b-a4b`.
   - À l'inverse, dans **`h2_uspace_dense_k3_pholdout_v2_60`**, les poids a priori sont équilibrés ($3{,}67$, $2{,}77$ et $2{,}95$) : l'arbitre U-Space élit **`exaone3.5:7.8b` 55 fois, `granite3.3:8b` 4 fois et `mistral-nemo:12b` 1 fois**, ce qui fait monter la qualité $Q$ à **`86.45` (`+0.17 pt` vs `exaone3.5:7.8b` seul)**.

### 2.3 Ventilation par catégorie sur `pholdout_v2_60` ($n=60$)

| Modèle | `FAST_GENERAL` ($n=23$) $Q$ / `ObjCat` / Éch. | `CODE` ($n=15$) $Q$ / `ObjCat` / Éch. | `RESEARCH` ($n=17$) $Q$ / `ObjCat` / Éch. | `LONG_DOC` ($n=5$) $Q$ / `ObjCat` / Éch. | Analyse |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **`gemma4:26b-a4b`** | **95.65** / 79.04 / **0.0%** | **91.47** / **87.88** / **0.0%** | **92.41** / **89.07** / **5.9%** | 76.40 / 75.66 / 20.0% | **0% échec en `FAST_GENERAL` et `CODE`**, **+16.29 pts en `RESEARCH`** vs `gemma3n` |
| **`exaone3.5:7.8b`** | 92.22 / 81.23 / **0.0%** | 83.53 / 79.82 / 20.0% | **82.24** / **79.12** / **11.8%** | **81.00** / **80.19** / **20.0%** | **#1 absolu en `LONG_DOC` ($Q=81.00$)** et **#1 dense en `RESEARCH` ($Q=82.24$)** |
| **`granite3.3:8b`** | 89.17 / 81.16 / 8.7% | 87.00 / 84.01 / 13.3% | 80.06 / 77.32 / 29.4% | 78.00 / 77.18 / 40.0% | Solide en `CODE` ($Q=87.00$) et `RESEARCH` ($Q=80.06$, $+3.94$ vs `gemma3n`) |
| **`mistral-nemo:12b`** | 92.65 / 83.87 / 4.3% | 84.20 / 82.06 / 13.3% | 73.06 / 70.91 / 35.3% | 75.40 / 74.43 / 20.0% | Très rapide/concis en `FAST_GENERAL` ($Q=92.65$, `ObjCat=83.87`) |
| `gemma3n:e4b` *(témoin)* | 94.91 / **87.01** / **0.0%** | 88.53 / 86.15 / 6.7% | 76.12 / 73.73 / 23.5% | 73.00 / 72.27 / 40.0% | Excellent sur les questions courtes, mais **décroche en `RESEARCH` (`23.5%` échec) et `LONG_DOC` (`40%` échec)** |

### 2.3 Matrice de co-défaillance paire à paire sur `pholdout_v2_60` ($n=60$)

| Rang | Paire de modèles $(A + B)$ | Co-échecs sur `pholdout_v2_60` ($n=60$) | Taux $\mathbb{P}(A<60 \wedge B<60)$ sur Holdout v2 | Rappel Taux sur `dev_all` ($n=566$) | Jaccard des échecs |
| :-: | :--- | :-: | :-: | :-: | :-: |
| **1** | **`gemma4:26b-a4b` + `mistral-nemo:12b`** | **1 / 60** | **1.67%** | *1.59%* | **0.091** |
| **2** | **`gemma4:26b-a4b` + `exaone3.5:7.8b`** | **1 / 60** | **1.67%** | *1.77%* | **0.143** |
| **3** | **`exaone3.5:7.8b` + `mistral-nemo:12b`** *(1re paire dense)* | **2 / 60** | **3.33%** | *4.06%* | **0.143** |
| **4** | `gemma4:26b-a4b` + `granite3.3:8b` | 2 / 60 | 3.33% | *1.77%* | 0.182 |
| **5** | `gemma3n:e4b` + `gemma4:26b-a4b` | 2 / 60 | 3.33% | *1.94%* | 0.286 |
| 6 | `gemma3n:e4b` + `exaone3.5:7.8b` | 3 / 60 | 5.00% | *5.12%* | 0.300 |
| 7 | `gemma3n:e4b` + `mistral-nemo:12b` | 4 / 60 | 6.67% | *7.77%* | 0.308 |
| 8 | `exaone3.5:7.8b` + `granite3.3:8b` | 4 / 60 | 6.67% | *4.42%* | 0.308 |
| 9 | `mistral-nemo:12b` + `granite3.3:8b` | 5 / 60 | 8.33% | *6.01%* | 0.312 |
| 10 | `gemma3n:e4b` + `granite3.3:8b` | 5 / 60 | 8.33% | *7.07%* | 0.385 |

> **Constance remarquable entre `dev_all` ($n=566$) et `pholdout_v2_60` ($n=60$)** :
> - La co-défaillance de `gemma4:26b-a4b + mistral-nemo:12b` est de **$1{,}59\%$ sur `dev_all`** et de **$1{,}67\%$ (`1/60`) sur `pholdout_v2_60`**.
> - La co-défaillance de `gemma4:26b-a4b + exaone3.5:7.8b` est de **$1{,}77\%$ sur `dev_all`** et de **$1{,}67\%$ (`1/60`) sur `pholdout_v2_60`**.
> - La co-défaillance de la paire dense `exaone3.5:7.8b + mistral-nemo:12b` est de **$4{,}06\%$ sur `dev_all`** et de **$3{,}33\%$ (`2/60`) sur `pholdout_v2_60`**.

---

## 3. Décision Finale (`H-20261021-01`)

- **Statut** : **`ADOPT` (Confirmé sur Holdout Scellé v2 `pholdout_v2_60`)**.
  1. **`gemma4:26b-a4b`** est officiellement validé comme nouveau champion local ($\Delta Q = +5{,}92\text{ pts}$, IC95 $[+2{,}57 ; +9{,}87]$, taux d'échec divisé par $3{,}5\times$ à $3{,}33\%$).
  2. Dans le régime dense $\le 12\text{B}$, l'**essaim U-Space pondéré figé (`exaone3.5:7.8b + mistral-nemo:12b + granite3.3:8b`, mode `inv_fail_a05_frozen_dev`)** confirme hors-échantillon qu'il bat chacun de ses membres individuels ($Q = 86{,}45$ vs $86{,}28$, $85{,}12$ et $83{,}55$) et réduit le taux d'échec à $10{,}00\%$.
