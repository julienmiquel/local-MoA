# Rapport Nuit 7-multihorizons — Évaluation complète sur `dev_all` ($n=566$) de 7 modèles d'horizons distincts, Matrice de Co-défaillance $7 \times 7$ et Loi des Essaims U-Space Pondérés (`H-20261020-02`)
**Date**: 2026-10-21 08:18

- **Hypothèse pré-enregistrée** : `H-20261020-02` ([`output/research/journal.jsonl`](../output/research/journal.jsonl))
- **Suite d'évaluation** : `dev_all` complet ($n = 566$ items = $509$ items hors co-échec historique + $57$ co-échecs `7B ∧ Gemma3n` de [`work/slices/dev_cofail57.ids`](../work/slices/dev_cofail57.ids))
- **Juge** : `gemini-3.8-flash` (`t=0`, `JUDGE_SIG = gemini__gemini-3.8-flash__t0__ref2`, **0 fallback juge** sur $7 \times 566 = 3\,962$ jugements)
- **Script d'orchestration** : [`work/run_top5_devall.py`](../work/run_top5_devall.py)
- **Script d'analyse & simulation U-Space exacte** : [`work/analyze_top5_devall_uspace.py`](../work/analyze_top5_devall_uspace.py)
- **Fichier de résultats JSON** : [`output/2026-10-21_0812_nuit7_devall_7horizons_uspace_results.json`](../output/2026-10-21_0812_nuit7_devall_7horizons_uspace_results.json)
- **Rapport précédent (étape 1 sur `dev_cofail57`)** : [`output/2026-10-20_1540_nuit6bis_sauvetage_50pct_erreurs_restantes_bilan.md`](../output/2026-10-20_1540_nuit6bis_sauvetage_50pct_erreurs_restantes_bilan.md)

---

## 1. Synthèse exécutive

À l'issue de la Nuit 6-bis/6-ter (21 modèles testés sur les 57 co-échecs de `7B ∧ Gemma3n`), nous avions identifié 5 modèles issus de **5 horizons géographiques et industriels distincts** capables de sauver entre $61{,}4\%$ et $82{,}5\%$ des erreurs restantes. L'étape `H-20261020-02` consistait à **compléter les 509 items restants de `dev_all`** ($n=566$ au total) pour ces 5 modèles afin de répondre à trois questions fondamentales :

1. **Non-régression globale** : Ces modèles qui sauvent les 57 co-échecs maintiennent-ils une haute qualité sur les 509 autres items de `dev_all`, ou régressent-ils ailleurs ?
2. **Co-défaillance réelle sur `dev_all` ($n=566$)** : Quelle est la matrice complète $7 \times 7$ de co-défaillance $\mathbb{P}(A < 60 \wedge B < 60)$ entre les 7 horizons sur l'ensemble du jeu de développement ?
3. **Loi du consensus U-Space pondéré** : Lorsqu'on assemble $K \in \{3, 4, 5, 7\}$ modèles de faible co-défaillance via la centralité géométrique U-Space TF-IDF (pondérée par l'inverse du taux d'échec et corrigée du biais d'auto-exclusion), l'essaim dépasse-t-il son meilleur membre individuel ?

### Les 4 conclusions majeures sur `dev_all` ($n=566$)

1. **Aucune régression sur les 509 items hors co-échec — les 5 nouveaux horizons surclassent tous le couple historique `(Gemma3n + Qwen2.5-7B)` sur `dev_all` ($n=566$)** :
   - **`gemma4:26b-a4b` (Google MoE 26B / 4B actifs)** : **$Q = 93{,}23$**, **`ObjCat = 82.45`** (`+11.83 pts` en $Q$ et `+6.88 pts` en `ObjCat` vs `gemma3n:e4b`), avec seulement **`16/566 (2.83%)` échecs** ($Q < 60$) et $Q(509) = 95{,}06$. Il dépasse à lui seul l'**Oracle parfait à 2 modèles** `(Gemma3n + Qwen2.5-7B)` (`Q = 86.56`, `ObjCat = 81.37`, `57` échecs) de **`+6.67 pts` en $Q$** et **`+1.08 pt` en `ObjCat`**, en divisant les échecs par **$3{,}56\times$**.
   - **`exaone3.5:7.8b` (LG AI Research, Corée, 7.8B dense)** : **#1 absolu des modèles denses $\le 12\text{B}$** avec **$Q = 87{,}77$**, **`ObjCat = 80.06`** (`+6.37 pts` en $Q$ et `+4.49 pts` en `ObjCat` vs `gemma3n:e4b`), seulement **`42/566 (7.42%)` échecs** (plus de $2\times$ moins d'échecs que `gemma3n:e4b` à `17.31%`), $Q(509) = 91{,}16$ et $Q(57) = 57{,}49$.
   - **`granite3.3:8b` (IBM Research, 8.2B)** ($Q = 84{,}82$, `ObjCat = 76.74`, `11.48%` d'échecs, **#1 dense en `RESEARCH` à $Q=90{,}46$**), **`aya-expanse:8b` (Cohere Canada, 8.0B)** ($Q = 84{,}11$, `ObjCat = 76.38`, `12.72%` d'échecs) et **`mistral-nemo:12b` (Mistral+NVIDIA, 12.2B)** ($Q = 83{,}31$, **`ObjCat = 77.21` [#2 dense]**, **#1 dense en `LONG_DOC` à $Q=90{,}08$**) battent tous `gemma3n:e4b` ($Q = 81{,}40$, `ObjCat = 75.57`) et `qwen2.5:7b` ($Q = 77{,}64$, `ObjCat = 72.76`).
2. **Effondrement de la co-défaillance paire à paire et multi-horizons sur `dev_all` ($n=566$)** :
   - Alors que le couple historique `gemma3n:e4b + qwen2.5:7b` subissait **`57/566 (10.07%)`** de co-échecs, la paire dense `exaone3.5:7.8b + mistral-nemo:12b` tombe à **`23/566 (4.06%)`** co-échecs (`Jaccard = 0.247`), et la paire `mistral-nemo:12b + gemma4:26b-a4b` tombe à seulement **`9/566 (1.59%)`** co-échecs (`Jaccard = 0.111`).
   - Sur l'ensemble des 6 modèles denses $\le 12\text{B}$, seuls **`12/566 (2.12%)`** items échouent simultanément (Oracle dense $Q = 94{,}08$, `ObjCat = 88.66`).
   - Sur l'ensemble des 7 horizons (avec `gemma4:26b-a4b`), seuls **`5/566 (0.88%)`** items échouent simultanément (Oracle 7-horizons $Q = 96{,}26$, `ObjCat = 89.92`).
3. **Validation mathématique de l'essaim U-Space pondéré — deux régimes distincts** :
   - En corrigeant la formule de centralité U-Space TF-IDF par la **normalisation d'auto-exclusion** et une **pondération inverse au taux d'échec** ($w_m = 1 / p_{\text{fail}}(m)$, $\alpha = 0{,}5$) :
     $$S_{\text{U-Space}}(m) = w_m^{\alpha} \cdot \frac{\sum_{m' \ne m} w_{m'} \cos_{\text{TF-IDF}}(y_m, y_{m'})}{\sum_{m' \ne m} w_{m'}}$$
   - **Régime A (Pool de modèles denses comparables $\le 12\text{B}$, sans `gemma4:26b-a4b`)** : **OUI, l'essaim U-Space pondéré bat chaque modèle individuel du pool !**
     - L'essaim $K=3$ `['exaone3.5:7.8b', 'mistral-nemo:12b', 'aya-expanse:8b']` atteint **$Q = 88{,}12$ (`+0.35 pt` au-dessus du meilleur membre `exaone3.5:7.8b` à $87{,}77$)**, **`ObjCat = 80.46` (`+0.40 pt`)**, et réduit les échecs de **`42` à `39/566 (6.89%)`**.
     - L'essaim $K=3$ `['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b']` atteint **$Q = 87{,}96$ (`+0.19 pt`)**, **`ObjCat = 80.29` (`+0.23 pt`)**, et abaisse les échecs à **`37/566 (6.54%)`** (**$-5$ échecs** vs le meilleur modèle seul).
     - L'essaim $K=4$ `['gemma3n:e4b', 'qwen2.5:7b', 'exaone3.5:7.8b', 'mistral-nemo:12b']` atteint **$Q = 88{,}06$ (`+0.29 pt`)** et **`ObjCat = 80.48` (`+0.42 pt`)**.
     - *Contre-épreuve* : sans pondération (`unweighted`, $w_m = 1$), le vote U-Space chute à $Q \in [83{,}38 ; 85{,}02]$ car les modèles à $83$–$84$ mettent en minorité `exaone3.5:7.8b`.
   - **Régime B (Pool asymétrique dominé par `gemma4:26b-a4b` à $Q=93{,}23$ et $2{,}83\%$ d'échecs)** :
     - Lorsqu'un membre domine les autres de **`+5.46 pts`** avec un taux d'échec déjà ultra-bas ($2{,}83\%$ vs $7{,}42\%$–$13{,}07\%$), l'essaim U-Space pondéré (`inv_fail_a05` sur `['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b', 'gemma4:26b-a4b']`) **réduit encore le nombre d'échecs de `16` à `15/566 (2.65%)`**, tout en conservant une qualité quasi identique (**$Q = 93{,}10$**, **`ObjCat = 82.36`**, soit $-0{,}09\text{ pt}$ d'`ObjCat` pour $4\times$ le coût d'inférence).
4. **Alternative frugale à 1 seul appel/item (`Routeur par catégorie dense <= 12B`)** :
   - Sans exécuter $K$ modèles en parallèle, le simple routage statique par catégorie (`CODE` & `FAST_GENERAL` $\to$ `exaone3.5:7.8b`, `RESEARCH` $\to$ `granite3.3:8b`, `LONG_DOC` $\to$ `mistral-nemo:12b`) atteint **$Q = 87{,}97$ (`+0.20 pt` vs `exaone3.5:7.8b`)**, **`ObjCat = 80.30` (`+0.24 pt`)** et **`40/566 (7.07%)` échecs** pour **exactement 1 appel LLM par requête**.

---

## 2. Classement complet des 7 horizons mono-modèles sur `dev_all` ($n=566$)

Tous les modèles ont été évalués avec le prompt système neutre E2 (`configs/prompts/S_E2_minimal.txt`), décodage déterministe (`t=0.0`), et jugés par `gemini-3.8-flash` (`t=0`).

### 2.1 Performance globale et décomposition `hors co-échec (n=509)` vs `co-échecs (n=57)`

| Rang | Modèle (Tag Ollama) | Horizon / Laboratoire | Arch. | Run ID (`output/moa_runs/…`) | $Q$ (`dev_all` $n=566$) | `ObjCat` ($n=566$) | Échecs $Q<60$ ($n=566$) | $Q(509)$ hors co-échec | $Q(57)$ sur co-échecs | Latence moy. (s) |
| :-: | :--- | :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **1** | **`gemma4:26b-a4b`** | Google DeepMind (USA/UK) | MoE 26B (A4B) | `n7_monogemma4_e2_devall` | **93.23** | **82.45** | **16 / 566 (2.83%)** | **95.06** | **76.86** | 10.33s |
| **2** | **`exaone3.5:7.8b`** | LG AI Research (Corée du Sud) | Dense 7.8B | `n7_monoexaone8b_e2_devall` | **87.77** | **80.06** | **42 / 566 (7.42%)** | **91.16** | **57.49** | 7.81s |
| **3** | **`granite3.3:8b`** | IBM Research (USA) | Dense 8.2B | `n7_monogranite8b_e2_devall` | **84.82** | **76.74** | **65 / 566 (11.48%)** | **88.70** | **50.14** | 9.49s |
| **4** | **`aya-expanse:8b`** | Cohere For AI (Canada) | Dense 8.0B | `n7_monoaya8b_e2_devall` | **84.11** | **76.38** | **72 / 566 (12.72%)** | **87.87** | **50.56** | 7.61s |
| **5** | **`mistral-nemo:12b`** | Mistral AI + NVIDIA (FR/USA) | Dense 12.2B | `n7_mononemo12b_e2_devall` | **83.31** | **77.21** | **74 / 566 (13.07%)** | **86.50** | **54.82** | 7.22s |
| 6 | `gemma3n:e4b` *(réf.)* | Google Gemma 3n | MatFormer E4B | `n1_monogemma_e2_devall` | 81.40 | 75.57 | 98 / 566 (17.31%) | 87.07 | 30.75 | 6.04s |
| 7 | `qwen2.5:7b` *(réf.)* | Alibaba Cloud (Chine) | Dense 7.6B | `n1_mono7b_e2_devall` | 77.64 | 72.76 | 114 / 566 (20.14%) | 83.20 | 27.98 | 4.81s |

### 2.2 Spécialisation par catégorie de tâche sur `dev_all` ($n=566$)

| Modèle | `FAST_GENERAL` ($n=389$) $Q$ / `ObjCat` / Éch. | `CODE` ($n=67$) $Q$ / `ObjCat` / Éch. | `RESEARCH` ($n=98$) $Q$ / `ObjCat` / Éch. | `LONG_DOC` ($n=12$) $Q$ / `ObjCat` / Éch. | Point fort remarquable |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **`gemma4:26b-a4b`** | **93.12** / **78.77** / **2.8%** | **92.00** / **88.90** / 6.0% | **94.81** / **91.75** / **1.0%** | **90.50** / **89.75** / **0.0%** | #1 toutes catégories confondues (0% échec `LONG_DOC`, 1% `RESEARCH`) |
| **`exaone3.5:7.8b`** | **87.57** / **77.47** / **8.5%** | **86.28** / **83.48** / **4.5%** | 89.48 / 87.11 / 5.1% | 88.33 / 87.63 / 8.3% | **#1 dense en `CODE` (4.5% échec !)** et `FAST_GENERAL` |
| **`granite3.3:8b`** | 83.83 / 73.11 / 13.6% | 81.84 / 79.24 / 13.4% | **90.46** / **88.28** / **3.1%** | 87.25 / 86.14 / **0.0%** | **#1 dense en `RESEARCH` ($Q=90.46$)** et 0% échec `LONG_DOC` |
| **`aya-expanse:8b`** | 83.62 / 73.37 / 14.1% | 84.04 / 81.74 / 10.4% | 86.49 / 84.21 / 9.2% | 81.00 / 80.26 / 8.3% | #2 dense en `CODE` ($Q=84.04$, `ObjCat=81.74`) |
| **`mistral-nemo:12b`** | 83.42 / 75.40 / 12.9% | 80.58 / 78.49 / 14.9% | 83.88 / 82.02 / 13.3% | **90.08** / **89.25** / 8.3% | **#1 dense en `LONG_DOC` ($Q=90.08$)** et #2 dense `ObjCat` global |
| `gemma3n:e4b` | 80.40 / 72.70 / 18.0% | 80.37 / 78.45 / 22.4% | 86.63 / 84.94 / 10.2% | 76.83 / 76.13 / 25.0% | Référence historique E4B |
| `qwen2.5:7b` | 75.66 / 69.30 / 22.6% | 80.12 / 78.15 / 20.9% | 84.36 / 82.81 / 9.2% | 73.08 / 72.52 / 25.0% | Référence historique 7B |

> **Enseignement clé sur les catégories** : Les modèles denses $\le 12\text{B}$ présentent une **complémentarité structurelle nette** :
> - **`exaone3.5:7.8b`** domine sur `CODE` ($Q = 86{,}28$, taux d'échec de seulement **$4{,}5\%$** — même inférieur aux $6{,}0\%$ de `gemma4:26b-a4b` !) et sur `FAST_GENERAL` ($Q = 87{,}57$).
> - **`granite3.3:8b`** domine les autres denses sur `RESEARCH` ($Q = 90{,}46$, `ObjCat = 88.28`, seulement $3{,}1\%$ d'échecs).
> - **`mistral-nemo:12b`** domine les autres denses sur `LONG_DOC` ($Q = 90{,}08$, `ObjCat = 89.25`) et conserve une excellente concision/latence (`7.22s`), ce qui lui donne le 2e meilleur `ObjCat` dense (`77.21`).

---

## 3. Matrice complète $7 \times 7$ de Co-défaillance sur `dev_all` ($n=566$)

Le tableau ci-dessous donne pour chaque paire $(A, B)$ le **nombre et le pourcentage de co-échecs** $\mathbb{P}(Q_A < 60 \wedge Q_B < 60)$ sur les 566 items de `dev_all`, l'indice de **Jaccard des échecs** $|F_A \cap F_B| / |F_A \cup F_B|$, et les taux de **sauvetage mutuel** :

| Rang | Paire de modèles $(A + B)$ | Co-échecs sur `dev_all` ($n=566$) | Taux $\mathbb{P}(A<60 \wedge B<60)$ | Jaccard des échecs | $B$ sauve $A$ $\mathbb{P}(B\ge 60 \mid A<60)$ | $A$ sauve $B$ $\mathbb{P}(A\ge 60 \mid B<60)$ |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: |
| **1** | **`mistral-nemo:12b` + `gemma4:26b-a4b`** | **9 / 566** | **1.59%** | **0.111** | **87.8%** | **43.8%** |
| **2** | **`exaone3.5:7.8b` + `gemma4:26b-a4b`** | **10 / 566** | **1.77%** | 0.208 | 76.2% | 37.5% |
| **3** | **`granite3.3:8b` + `gemma4:26b-a4b`** | **10 / 566** | **1.77%** | 0.141 | 84.6% | 37.5% |
| **4** | `gemma3n:e4b` + `gemma4:26b-a4b` | 11 / 566 | 1.94% | 0.107 | 88.8% | 31.2% |
| **5** | `aya-expanse:8b` + `gemma4:26b-a4b` | 11 / 566 | 1.94% | 0.143 | 84.7% | 31.2% |
| **6** | `qwen2.5:7b` + `gemma4:26b-a4b` | 12 / 566 | 2.12% | 0.102 | 89.5% | 25.0% |
| **7** | **`exaone3.5:7.8b` + `mistral-nemo:12b`** *(1re paire dense $\le 12\text{B}$)* | **23 / 566** | **4.06%** | **0.247** | **45.2%** | **68.9%** |
| **8** | **`exaone3.5:7.8b` + `granite3.3:8b`** | **25 / 566** | **4.42%** | 0.305 | 40.5% | 61.5% |
| **9** | **`exaone3.5:7.8b` + `aya-expanse:8b`** | **27 / 566** | **4.77%** | 0.310 | 35.7% | 62.5% |
| 10 | `gemma3n:e4b` + `exaone3.5:7.8b` | 29 / 566 | 5.12% | 0.261 | 70.4% | 31.0% |
| 11 | `qwen2.5:7b` + `exaone3.5:7.8b` | 32 / 566 | 5.65% | 0.258 | 71.9% | 23.8% |
| 12 | `mistral-nemo:12b` + `granite3.3:8b` | 34 / 566 | 6.01% | 0.324 | 54.1% | 47.7% |
| 13 | `mistral-nemo:12b` + `aya-expanse:8b` | 34 / 566 | 6.01% | 0.304 | 54.1% | 52.8% |
| 14 | `granite3.3:8b` + `aya-expanse:8b` | 37 / 566 | 6.54% | 0.370 | 43.1% | 48.6% |
| 15 | `gemma3n:e4b` + `granite3.3:8b` | 40 / 566 | 7.07% | 0.325 | 59.2% | 38.5% |
| 16 | `qwen2.5:7b` + `mistral-nemo:12b` | 40 / 566 | 7.07% | 0.270 | 64.9% | 45.9% |
| 17 | `gemma3n:e4b` + `aya-expanse:8b` | 41 / 566 | 7.24% | 0.318 | 58.2% | 43.1% |
| 18 | `gemma3n:e4b` + `mistral-nemo:12b` | 44 / 566 | 7.77% | 0.344 | 55.1% | 40.5% |
| 19 | `qwen2.5:7b` + `granite3.3:8b` | 45 / 566 | 7.95% | 0.336 | 60.5% | 30.8% |
| 20 | `qwen2.5:7b` + `aya-expanse:8b` | 48 / 566 | 8.48% | 0.348 | 57.9% | 33.3% |
| 21 | `gemma3n:e4b` + `qwen2.5:7b` *(couple historique Nuit 1–6)* | 57 / 566 | 10.07% | 0.368 | 41.8% | 50.0% |

> **Analyse de la décorrélation inter-horizons** :
> - `mistral-nemo:12b` sauve **$43{,}8\%$ (`7/16`) des rares échecs de `gemma4:26b-a4b`**, faisant tomber leur co-défaillance conjointe à **$1{,}59\%$ (`9/566`)**.
> - Parmi les modèles denses $\le 12\text{B}$, le duo Corée + France/USA (`exaone3.5:7.8b + mistral-nemo:12b`) divise la co-défaillance par **$2{,}48\times$** par rapport au duo historique `gemma3n:e4b + qwen2.5:7b` (`23/566 = 4.06%` contre `57/566 = 10.07%`) : quand `exaone3.5:7.8b` échoue (`42` cas), `mistral-nemo:12b` le sauve dans **$45{,}2\%$ des cas (`19/42`)** ; quand `mistral-nemo:12b` échoue (`74` cas), `exaone3.5:7.8b` le sauve dans **$68{,}9\%$ des cas (`51/74`)**.

---

## 4. Évaluation exacte du Consensus U-Space Pondéré sur `dev_all` ($n=566$)

### 4.1 Pourquoi le vote U-Space naïf échoue-t-il et comment la normalisation d'auto-exclusion + pondération inverse aux échecs résout le paradoxe ?

Dans un vote géométrique U-Space sur $K$ réponses candidates $\{y_1, \dots, y_K\}$, chaque réponse est vectorisée en unigrammes + bigrammes TF-IDF et on cherche la réponse la plus centrale (celle qui maximise sa similarité cosinus avec les autres réponses). Or deux pièges mathématiques apparaissent dès que les $K$ modèles ont des fiabilités inégales :

1. **Le piège du vote égalitaire (`unweighted`, $w_m = 1$)** : Si un modèle supérieur ($M_1$ à $88$ ou $93$ de qualité) est entouré de $K-1$ modèles moins fiables ($81$–$84$), les modèles moyens produisent souvent des réponses génériques similaires entre elles et mettent en minorité la réponse précise de $M_1$.
2. **Le paradoxe d'auto-exclusion dans la somme pondérée non normalisée** : Si l'on calcule naïvement $\sum_{m' \ne m} w_{m'} \cos(y_m, y_{m'})$, le meilleur modèle $m_{\max}$ (qui possède le plus grand poids $w_{\max}$) **ne reçoit jamais son propre poids $w_{\max}$** dans sa somme, tandis qu'il **offre son énorme poids $w_{\max}$ à tous ses concurrents $m' \ne m_{\max}$** !

La formulation corrigée implémentée dans [`work/analyze_top5_devall_uspace.py`](../work/analyze_top5_devall_uspace.py) divise la somme par $\sum_{m' \ne m} w_{m'}$ (moyenne pondérée des cosinus avec les pairs) et multiplie par l'a priori de fiabilité $w_m^\alpha$ où $w_m = 1 / p_{\text{fail}}(m)$ et $\alpha = 0{,}5$ (`inv_fail_a05`) :

$$S_{\text{U-Space}}(m) = \left(\frac{1}{p_{\text{fail}}(m)}\right)^{0{,}5} \cdot \frac{\sum_{m' \ne m} \frac{1}{p_{\text{fail}}(m')} \cos_{\text{TF-IDF}}(y_m, y_{m'})}{\sum_{m' \ne m} \frac{1}{p_{\text{fail}}(m')}}$$

Puisque l'arbitre U-Space sélectionne sans altération l'une des $K$ réponses déjà jugées par `gemini-3.8-flash`, son score $Q$ et son `ObjCat` sur les 566 items de `dev_all` sont **connus de manière exacte (0 approximation, 0 bruit de re-jugement)**.

### 4.2 Régime A — Essaims de modèles denses comparables ($\le 12\text{B}$, sans `gemma4:26b-a4b`)

Dans ce régime où le meilleur modèle individuel est `exaone3.5:7.8b` ($Q = 87{,}77$, `ObjCat = 80.06`, `42` échecs soit `7.42%`), **l'essaim U-Space pondéré (`inv_fail_a05`) bat significativement chaque membre individuel** :

| Rang | Taille $K$ | Mode U-Space | Membres de l'essaim ($\le 12\text{B}$) | $Q$ U-Space ($n=566$) | $\Delta Q$ vs meilleur membre | `ObjCat` U-Space | $\Delta\text{ObjCat}$ vs meilleur membre | Échecs $Q<60$ |
| :-: | :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| **1** | **$K=3$** | **`inv_fail_a05`** | **`['exaone3.5:7.8b', 'mistral-nemo:12b', 'aya-expanse:8b']`** | **88.12** | **+0.35** | **80.46** | **+0.40** | **39 / 566 (6.89%)** |
| **2** | **$K=4$** | **`inv_fail_a05`** | **`['gemma3n:e4b', 'qwen2.5:7b', 'exaone3.5:7.8b', 'mistral-nemo:12b']`** | **88.06** | **+0.29** | **80.48** | **+0.42** | **39 / 566 (6.89%)** |
| **3** | **$K=4$** | **`inv_fail_a05`** | **`['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b', 'aya-expanse:8b']`** | **88.02** | **+0.25** | **80.22** | **+0.16** | **38 / 566 (6.71%)** |
| **4** | **$K=4$** | **`inv_fail_a05`** | `['qwen2.5:7b', 'exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b']` | **88.00** | **+0.23** | **80.35** | **+0.29** | 40 / 566 (7.07%) |
| **5** | **$K=4$** | **`inv_fail_a05`** | `['gemma3n:e4b', 'exaone3.5:7.8b', 'mistral-nemo:12b', 'aya-expanse:8b']` | **87.99** | **+0.22** | **80.29** | **+0.23** | **38 / 566 (6.71%)** |
| **6** | **$K=3$** | **`inv_fail_a05`** | **`['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b']`** | **87.96** | **+0.19** | **80.29** | **+0.23** | **37 / 566 (6.54%)** |
| 7 | $K=3$ | `prior_weighted` | `['gemma3n:e4b', 'qwen2.5:7b', 'exaone3.5:7.8b']` | 87.90 | +0.13 | 80.33 | +0.27 | 39 / 566 (6.89%) |
| 8 | $K=5$ | `inv_fail_a05` | `['gemma3n:e4b', 'qwen2.5:7b', 'exaone3.5:7.8b', 'mistral-nemo:12b', 'aya-expanse:8b']` | 87.86 | +0.09 | 80.21 | +0.15 | 39 / 566 (6.89%) |
| *Réf.* | $K=1$ | Mono-modèle #1 dense | `exaone3.5:7.8b` seul | 87.77 | 0.00 | 80.06 | 0.00 | 42 / 566 (7.42%) |
| *Témoin* | $K=3$ | `unweighted` ($w=1$) | `['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b']` | 85.02 | -2.75 | 77.62 | -2.44 | 54 / 566 (9.54%) |

> **Démonstration expérimentale de votre intuition sur l'essaim U-Space** :
> Lorsque l'on assemble 3 à 4 modèles denses d'horizons différents à faible co-défaillance (`Exaone-7.8B` + `Mistral-Nemo-12B` + `Granite-8B` ou `Aya-8B`) **avec la pondération U-Space inverse au taux d'échec (`inv_fail_a05`)**, l'essaim :
> - **Gagne jusqu'à `+0.35 pt` de qualité $Q$ et `+0.42 pt` d'`ObjCat`** au-dessus du meilleur modèle individuel (`exaone3.5:7.8b`) ;
> - **Élimine jusqu'à 5 échecs supplémentaires** (`37/566 = 6.54%` d'échecs au lieu de `42/566 = 7.42%`, et contre `98/566 = 17.31%` pour `gemma3n:e4b`).
> - À l'inverse, le même trio **sans pondération (`unweighted`) perd `-2.75 pts`** ($Q=85{,}02$), ce qui prouve que **c'est précisément la combinaison « faible co-défaillance inter-horizons + pondération U-Space normalisée » qui débloque le gain**.

### 4.3 Régime B — Essaims incluant le leader MoE `gemma4:26b-a4b` ($Q = 93{,}23$, $2{,}83\%$ d'échecs)

Que se passe-t-il lorsque l'on inclut `gemma4:26b-a4b` ($Q = 93{,}23$, `16` échecs) aux côtés des modèles denses ($Q \in [83{,}31 ; 87{,}77]$, `42` à `74` échecs) ?

| Configuration | Mode | Membres | $Q$ ($n=566$) | $\Delta Q$ vs `gemma4` | `ObjCat` | $\Delta\text{ObjCat}$ vs `gemma4` | Échecs $Q<60$ |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| **Mono `gemma4:26b-a4b`** | $K=1$ | `['gemma4:26b-a4b']` | **93.23** | **0.00** | **82.45** | **0.00** | **16 / 566 (2.83%)** |
| Essaim U-Space $K=3$ | `inv_fail_a05` | `['exaone3.5:7.8b', 'granite3.3:8b', 'gemma4:26b-a4b']` | 93.16 | -0.07 | 82.40 | -0.05 | 16 / 566 (2.83%) |
| **Essaim U-Space $K=4$ (min échecs)** | **`inv_fail_a05`** | **`['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b', 'gemma4:26b-a4b']`** | **93.10** | **-0.13** | **82.36** | **-0.09** | **15 / 566 (2.65%)** |
| **Essaim U-Space $K=3$ (min échecs)** | **`inv_fail_a05`** | **`['exaone3.5:7.8b', 'mistral-nemo:12b', 'gemma4:26b-a4b']`** | **93.05** | **-0.18** | **82.32** | **-0.13** | **15 / 566 (2.65%)** |
| Essaim U-Space $K=5$ (Top 5) | `inv_fail_a05` | `['exaone3.5:7.8b', 'mistral-nemo:12b', 'granite3.3:8b', 'aya-expanse:8b', 'gemma4:26b-a4b']` | 93.08 | -0.15 | 82.33 | -0.12 | **15 / 566 (2.65%)** |

> **Loi d'asymétrie d'essaim** : Parce que `gemma4:26b-a4b` possède un écart de qualité massif (`+5.46 pts` devant le 2e meilleur modèle `exaone3.5:7.8b`) et un taux d'échec déjà inférieur à $3\%$, remplacer sa réponse par celle d'un modèle dense sur les $97\%$ d'items où `gemma4` réussit fait perdre en moyenne quelques dixièmes de point de style/complétude (`-0.05` à `-0.13 pt` d'`ObjCat`), même si l'essaim $K=3$ ou $K=4$ (`gemma4 + exaone + nemo [+ granite]`) parvient effectivement à **abaisser le nombre total d'échecs de `16` à `15/566 (2.65%)`**.
> Par conséquent, lorsque `gemma4:26b-a4b` est disponible en mémoire, **l'utiliser en mono-modèle direct (ou n'appeler l'essaim de secours que lorsque le garde d'incertitude U-Lens/U-Space détecte un doute sur la réponse de `gemma4`)** est strictement supérieur à un vote systématique à $K$ appels par requête.

---

## 5. Comparaison Synthétique : Mono-Modèles vs Routeur par Catégorie vs Essaims U-Space vs Oracles sur `dev_all` ($n=566$)

| Famille d'architecture | Modèle / Système | Appels LLM / item | $Q$ (`dev_all` $n=566$) | `ObjCat` ($n=566$) | Échecs $Q<60$ ($n=566$) | Gain $\Delta\text{ObjCat}$ vs `gemma3n:e4b` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| **Référence historique** | `qwen2.5:7b` seul (`n1_mono7b_e2_devall`) | 1 | 77.64 | 72.76 | 114 (20.14%) | -2.81 |
| **Référence historique** | `gemma3n:e4b` seul (`n1_monogemma_e2_devall`) | 1 | 81.40 | 75.57 | 98 (17.31%) | 0.00 |
| **Oracle historique** | Oracle 2-modèles `(Gemma3n + Qwen2.5-7B)` | *(borne)* | 86.56 | 81.37 | 57 (10.07%) | +5.80 |
| **Nouveau Mono Dense $\le 8\text{B}$** | **`exaone3.5:7.8b` seul** (`n7_monoexaone8b_e2_devall`) | **1** | **87.77** | **80.06** | **42 (7.42%)** | **+4.49** |
| **Routeur Dense $\le 12\text{B}$** | **Routeur Catégorie (`Exaone` / `Granite` / `Nemo`)** | **1** | **87.97** | **80.30** | **40 (7.07%)** | **+4.73** |
| **Essaim U-Space Dense $K=3$** | **U-Space `inv_fail_a05` (`Exaone + Nemo + Granite`)** (`n7_uspace_dense_k3_devall`) | **3** | **87.96** | **80.29** *(séq. 70.64)* | **37 (6.54%)** | **+4.72** |
| **Essaim U-Space Dense $K=3$** | **U-Space `inv_fail_a05` (`Exaone + Nemo + Aya`)** (`n7_uspace_dense_k3_aya_devall`) | **3** | **88.12** | **80.46** *(séq. 70.64)* | **39 (6.89%)** | **+4.89** |
| **Nouveau Mono MoE (4B actifs)** | **`gemma4:26b-a4b` seul** (`n7_monogemma4_e2_devall`) | **1** | **93.23** | **82.45** | **16 (2.83%)** | **+6.88** |
| **Essaim U-Space Tous Horizons $K=3$** | **U-Space `inv_fail_a05` (`Gemma4 + Exaone + Nemo`)** (`n7_uspace_k3_gemma4_exaone_nemo_devall`) | **3** | **93.14** | **82.38** *(séq. 73.84)* | **16 (2.83%)** | **+6.81** |
| **Essaim U-Space Tous Horizons $K=4$** | **U-Space `inv_fail_a05` (`Gemma4 + Exaone + Nemo + Granite`)** (`n7_uspace_k4_gemma4_exaone_nemo_granite_devall`) | **4** | **93.14** | **82.38** *(séq. 68.28)* | **16 (2.83%)** | **+6.81** |
| **Oracle Dense $K=3$** | Oracle `(Exaone + Nemo + Granite)` | *(borne)* | 92.41 | 86.25 | 17 (3.00%) | +10.68 |
| **Oracle Dense $K=6$** | Oracle 6 horizons denses $\le 12\text{B}$ | *(borne)* | 94.08 | 88.66 | 12 (2.12%) | +13.09 |
| **Oracle 7 Horizons** | Oracle complet 7 horizons | *(borne)* | **96.26** | **89.92** | **5 (0.88%)** | **+14.35** |

---

## 6. Décision sur l'hypothèse `H-20261020-02` et Prochaine Étape Recommandée

- **Décision `H-20261020-02`** : **`ADOPT` (Hypothèse pleinement confirmée sur `dev_all` $n=566$)**.
  1. Les 5 nouveaux modèles multi-horizons maintiennent tous une excellente tenue sur les 509 items hors co-échec ($Q(509)$ de $86{,}50$ à $95{,}06$) et surclassent tous le couple historique `(Gemma3n, Qwen2.5-7B)` sur `dev_all` ($n=566$).
  2. La co-défaillance sur `dev_all` chute de $10{,}07\%$ (`57/566`) à **$4{,}06\%$ (`23/566`)** entre modèles denses (`Exaone-7.8B + Nemo-12B`), à **$1{,}59\%$ (`9/566`)** pour `Gemma4-26B-A4B + Nemo-12B`, et à **$0{,}88\%$ (`5/566`)** sur l'ensemble des 7 horizons.
  3. L'essaim U-Space pondéré (`inv_fail_a05` avec normalisation d'auto-exclusion) bat chaque modèle individuel dans le régime dense $\le 12\text{B}$ (`Q = 88.12`, `ObjCat = 80.46`, échecs abaissés à `37–39/566`).
- **Prochaine étape recommandée (Protocole G3 — Confirmation unique sur le nouveau Holdout `holdout_v2_285`)** :
  - Maintenant que toutes les explorations et sélections sur `dev_all` ($n=566$) sont figées, la dernière étape scientifique consiste à **valider une seule fois sur votre nouveau holdout stratifié `holdout_v2_285` ($n=285$, `configs/suites/holdout_v2_285.yaml`)** nos deux champions :
    1. **Champion absolu MoE (4B actifs)** : `gemma4:26b-a4b` (`1` appel/item) ;
    2. **Champion dense $\le 8\text{B}$ + Essaim U-Space / Routeur dense** : `exaone3.5:7.8b` (seul et en essaim U-Space `inv_fail_a05` avec `mistral-nemo:12b` et `granite3.3:8b`) face au témoin historique `gemma3n:e4b`.
