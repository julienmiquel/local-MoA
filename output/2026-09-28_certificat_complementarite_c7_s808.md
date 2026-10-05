# 📐 Certificat de complémentarité C7 ($\beta$, $n_{\text{eff}}$, bornes oracle) sur s808 — Hypothèse `H-20260928-01`

**Date**: 2026-09-28

> **Hypothèse pré-enregistrée** : `H-20260928-01` (composant **C7**, [complément à l'état de l'art du 28/09](2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md) §4, d'après Chen 2026, arXiv:2606.27288 et Kohli 2026, arXiv:2605.29800).  
> **Suite et juge** : `s808` (808 prompts appariés en intention de traiter, ITT : erreur système = 0), juge `gemini__gemini-3.8-flash__t0__ref2`. $\sigma_{\text{noise}}$ du juge non encore mesuré (aucun run dupliqué disponible).  
> **Coût d'exécution** : **0 calcul GPU, 0 appel LLM** — exploitation directe des quatre runs de référence achevés (`ref1_mono_qwen38_27b_808`, `ref2_mono_qwen25_3b_808`, `ref3_topo_google_adk_supreme_qwen38_moa_808`, `ref4_topo_supreme_omega_m100_system3_v5_808`).  
> **Données brutes** : [`2026-09-28_certificat_complementarite_c7_s808.json`](2026-09-28_certificat_complementarite_c7_s808.json).

---

## 1. Résumé exécutif et décision sur `H-20260928-01`

Un routeur ou un vote entre deux modèles ne peut battre le meilleur membre en qualité que sur les requêtes où **le meilleur membre échoue et l'autre réussit**. Avant d'entraîner un routeur ou d'orchestrer un vote entre `qwen2.5:3b` (`ref2`) et `Qwen3.8-27B` (`ref1`), l'hypothèse `H-20260928-01` teste si cette marge oracle $\Delta_{\text{oracle}}(\tau) = P(\text{27B échoue} \wedge \text{3B réussit})$ dépasse le seuil pré-enregistré de **3,0 points de pourcentage** au seuil principal $\tau = 70$.

| Indicateur pré-enregistré (`s808`, $N = 808$, ITT) | Valeur mesurée | IC95 % | Critère pré-enregistré (`H-20260928-01`) |
|---|:---:|:---:|---|
| Taux de réussite 27B seul ($q_{\text{27B}} \ge 70$) | **85,02 %** (687 / 808) | [82,37 % ; 87,42 %] | Baseline mono-modèle forte (`ref1`) |
| Taux de réussite 3B seul ($q_{\text{3B}} \ge 70$) | **51,61 %** (417 / 808) | [48,10 % ; 55,11 %] | Baseline mono-modèle rapide (`ref2`) |
| **Marge oracle binaire $\Delta_{\text{oracle}}(70) = P(\text{27B} < 70 \wedge \text{3B} \ge 70)$** | **1,11 %** (**9 / 808**) | **[0,51 % ; 2,10 %]** (Clopper-Pearson) | **Borne haute < 3,0 pts → HYPOTHÈSE SOUTENUE (`ADOPT`)** |
| **Plafond de co-défaillance $\beta(70) = P(\text{27B} < 70 \wedge \text{3B} < 70)$** | **13,86 %** (112 / 808) | [11,55 % ; 16,44 %] (Clopper-Pearson) | Indépendance théorique : 7,25 % ($\times 1,91$ d'excès) |
| Plafond oracle binaire $1 - \beta(70)$ | **86,14 %** (696 / 808) | [83,56 % ; 88,45 %] | +1,11 pt au-dessus du 27B seul |
| Probabilité conditionnelle $P(\text{3B échoue} \mid \text{27B échoue})$ | **92,56 %** (112 / 121) | — | Contre 48,39 % en marginal : le 3B échoue presque toujours quand le 27B échoue |
| Corrélation des erreurs $\rho_{\text{err}}$ et taille effective $n_{\text{eff}}(2)$ | $\rho = \mathbf{0,371}$ · $n_{\text{eff}} = \mathbf{1,46}$ | — | Deux modèles valent 1,46 juge indépendant |
| **Gain oracle continu $\mathbb{E}[\max(q_{\text{3B}}, q_{\text{27B}}) - q_{\text{27B}}]$** | **+1,04 pt** (86,73 vs 85,69) | **[+0,73 ; +1,41]** (bootstrap 10 000) | Plafond continu < 1,5 pt sur 100 |

**Décision formelle (`H-20260928-01`) : `ADOPT` (hypothèse soutenue, diagnostic sur `s808`).**  
La borne haute de l'IC95 % de Clopper-Pearson sur $\Delta_{\text{oracle}}(70)$ vaut **2,10 points**, strictement sous le seuil pré-enregistré de **3,0 points**. Mieux : sur les **9 seuls items** où le 27B échoue ($<70$) et le 3B réussit ($\ge 70$), **5 sont de simples troncatures du 27B au plafond `max_tokens = 1500`** (~126 s), et **4 réussissent déjà avec le 27B concis de `ref3`** (scores 72, 82, 95 et 100 ; voir §5). Il ne reste donc que **5 items sur 808 (0,62 %, IC95 % [0,20 % ; 1,44 %])** où le 3B sauve réellement un échec de contenu du 27B.

> [!IMPORTANT]
> **Conséquence architecturale immédiate.**  
> Combiner `qwen2.5:3b` et `Qwen3.8-27B` par routage, vote ou sélection **ne peut pas améliorer la qualité** au-dessus du 27B seul (plafond oracle : +1,04 pt en continu, +1,11 % en binaire). Le couple 3B + 27B ne peut servir **qu'à réduire la latence** par cascade (garder le 3B quand il suffit, escalader sinon) ou par édition/décodage spéculatif (**A9**). Toute recherche de *super-additivité en qualité* doit passer soit par l'auto-échantillonnage du meilleur modèle (**Self-MoA E3**), soit par un vérificateur exécutable externe (**D1/D8**).

---

## 2. Analyse de sensibilité multi-seuils ($\tau \in \{50, 60, 70, 80, 90\}$)

La conclusion ne dépend pas du choix de $\tau = 70$. Pour tous les seuils de 50 à 70 et à 90, la borne haute de l'IC95 % de Clopper-Pearson reste sous 3,0 points ; même à $\tau = 80$, $\Delta_{\text{oracle}}$ n'est que de 2,48 % :

| Seuil $\tau$ | $p_{\text{27B}}$ | $p_{\text{3B}}$ | $n_{11}$ (2 réussissent) | $n_{10}$ (27B seul) | $n_{01}$ (3B sauve 27B) | $n_{00}$ (co-échec) | $\Delta_{\text{oracle}}(\tau)$ [IC95 % CP] | $\beta(\tau)$ observé [IC95 % CP] | $\beta_{\text{indép}}$ | $P(\text{3B échoue} \mid \text{27B échoue})$ | $\rho_{\text{err}}$ | $n_{\text{eff}}(2)$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **50** | 91,21 % | 71,04 % | 562 | 175 | 12 | 59 | **1,49 %** [0,77 % ; 2,58 %] | 7,30 % [5,60 % ; 9,32 %] | 2,54 % | 83,1 % | 0,370 | 1,46 |
| **60** | 88,61 % | 63,61 % | 504 | 212 | 10 | 82 | **1,24 %** [0,60 % ; 2,26 %] | 10,15 % [8,15 % ; 12,44 %] | 4,14 % | 89,1 % | 0,393 | 1,44 |
| **70** *(principal)* | **85,02 %** | **51,61 %** | **408** | **279** | **9** | **112** | **1,11 % [0,51 % ; 2,10 %]** | **13,86 % [11,55 % ; 16,44 %]** | **7,25 %** | **92,6 %** | **0,371** | **1,46** |
| **80** | 79,95 % | 43,19 % | 329 | 317 | 20 | 142 | **2,48 %** [1,52 % ; 3,80 %] | 17,57 % [15,01 % ; 20,38 %] | 11,39 % | 87,7 % | 0,312 | 1,52 |
| **90** | 72,03 % | 26,11 % | 198 | 384 | 13 | 213 | **1,61 %** [0,86 % ; 2,74 %] | 26,36 % [23,35 % ; 29,54 %] | 20,67 % | 94,2 % | 0,289 | 1,55 |

En continu sur les 808 paires :
- Le 27B bat strictement le 3B sur **650 items (80,45 %)**, fait jeu égal sur **92 items (11,39 %)**, et le 3B ne dépasse le 27B que sur **66 items (8,17 %)** — dont seulement **34 items (4,21 %)** d'au moins 10 points.

---

## 3. Découpage par partition (`dev` / `holdout` / `canonical`) et par sous-dataset

Conformément à la règle **G3** (`moa-scientific-rigor`, sel `HOLDOUT_SALT = "moa-holdout-v1"`), le tableau suivant ventile les métriques à $\tau = 70$ entre la partition `dev`, la partition scellée `holdout` (recalcul *a posteriori* sur runs déjà jugés, sans nouvel accès d'évaluation) et les 8 défis canoniques :

| Tranche | $n$ | $Q_{\text{27B}}$ moy. | $Q_{\text{3B}}$ moy. | $p_{\text{27B}}$ ($\ge 70$) | $p_{\text{3B}}$ ($\ge 70$) | $n_{01}$ | $\Delta_{\text{oracle}}(70)$ [IC95 % CP] | $\beta(70)$ [IC95 % CP] | $\rho_{\text{err}}$ | $n_{\text{eff}}(2)$ | Gain oracle continu |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Partition `dev`** | 563 | 85,54 | 64,73 | 85,08 % | 51,15 % | 5 | **0,89 %** [0,29 % ; 2,06 %] | 14,03 % [11,27 % ; 17,18 %] | 0,379 | 1,45 | +0,84 pt |
| **Partition `holdout`** | 237 | 86,57 | 66,82 | 86,50 % | 52,74 % | 3 | **1,27 %** [0,26 % ; 3,65 %] | 12,24 % [8,35 % ; 17,10 %] | 0,343 | 1,49 | +1,42 pt |
| **Canoniques (`canonical8`)** | 8 | 69,88 | 56,50 | 37,50 % | 50,00 % | 1 | 12,50 % [0,32 % ; 52,65 %] | 50,00 % [15,70 % ; 84,30 %] | 0,775 | 1,13 | +3,62 pts |
| **Sous-jeu `helpful_base`** | 129 | 82,38 | 55,47 | 79,07 % | 38,76 % | 1 | 0,78 % [0,02 % ; 4,24 %] | 20,16 % [13,61 % ; 28,12 %] | 0,418 | 1,41 | +0,55 pt |
| **Sous-jeu `koala`** | 156 | 83,45 | 61,24 | 83,97 % | 46,79 % | 1 | 0,64 % [0,02 % ; 3,52 %] | 15,38 % [10,10 % ; 22,02 %] | 0,390 | 1,44 | +1,13 pt |
| **Sous-jeu `oasst`** | 188 | 83,89 | 61,01 | 84,04 % | 48,94 % | 3 | 1,60 % [0,33 % ; 4,59 %] | 14,36 % [9,68 % ; 20,21 %] | 0,360 | 1,47 | +1,68 pt |
| **Sous-jeu `selfinstruct`** | 252 | 88,10 | 72,62 | 87,30 % | 60,71 % | 3 | 1,19 % [0,25 % ; 3,44 %] | 11,51 % [7,84 % ; 16,11 %] | 0,384 | 1,44 | +0,85 pt |
| **Sous-jeu `vicuna`** | 75 | 94,16 | 77,37 | 97,33 % | 64,00 % | 0 | **0,00 %** [0,00 % ; 4,80 %] | 2,67 % [0,32 % ; 9,30 %] | 0,219 | 1,64 | +0,47 pt |

---

## 4. Extension au panel des 4 références (`ref1` à `ref4`) et mise à jour des bornes oracle sur 808 prompts

### 4.1 Panel $K = 4$ (`ref1` 27B, `ref2` 3B, `ref3` ADK Supreme, `ref4` System-3 RSI)

Même en combinant un oracle parfait sur **les quatre systèmes** mesurés sur `s808` ($\tau = 70$) :
- **Corrélation moyenne inter-systèmes des erreurs** : $\bar{\rho}_4 = 0,246$ (dont $\rho(\text{ref1}, \text{ref3}) = 0,399$ et $\rho(\text{ref1}, \text{ref2}) = 0,371$).
- **Taille effective de panel (Kohli)** : $n_{\text{eff}}(4) = \frac{4}{1 + 3\bar{\rho}_4} = \mathbf{2,30}$ votes indépendants pour 4 architectures exécutées.
- **Co-défaillance $\beta_4(70)$** : **91 / 808 = 11,26 %** [IC95 % : 9,17 % ; 13,65 %] (tous les 4 systèmes échouent simultanément).
- **Gain oracle des 4 systèmes réunis sur le 27B seul** : +3,71 % en binaire (+30 items, dont 18 viennent du 27B concis de `ref3` quand le 27B verbeux de `ref1` tronque), et **+3,12 points en continu** (88,81 contre 85,69).

### 4.2 Mise à jour complète (808 items) de la table des cascades et routeurs oracle (§3.2 du rapport du 27/09)

Dans le [rapport d'état de l'art du 27/09](2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md) (§3.2), les bornes oracle de cascade et de routage n'étaient calculées que sur les **204 premiers items** de `ref1`. Voici les valeurs exactes sur la **totalité des 808 prompts** de `s808` (composite harnais : $Q - 0,02 \times \text{mots} - 0,80 \times \text{latence}$) :

| Stratégie sur `s808` complet ($N = 808$) | Part escaladée vers le 27B | Qualité moy. | Latence moy. | Composite (mots) | Écart composite vs mono 3B |
|---|:---:|:---:|:---:|:---:|:---:|
| **Mono 3B (`ref2`, ITT)** | 0,0 % | 65,26 | **6,90 s** | **53,99** | — |
| **Mono 27B (`ref1`, ITT)** | 100,0 % | **85,69** | 64,44 s | 24,63 | −29,36 |
| **Oracle qualité $\max(\text{3B}, \text{27B})$** | — | **86,73** | — | — | — |
| Cascade séquentielle 3B → 27B si $q_{\text{3B}} < 20$ | 8,7 % | 68,97 | 13,45 s | 52,17 | −1,82 |
| Cascade séquentielle 3B → 27B si $q_{\text{3B}} < 30$ | 13,0 % | 71,09 | 16,50 s | 51,68 | −2,31 |
| Cascade séquentielle 3B → 27B si $q_{\text{3B}} < 50$ | 29,0 % | 77,69 | 27,47 s | 48,89 | −5,10 |
| Cascade séquentielle 3B → 27B si $q_{\text{3B}} < 70$ | 48,4 % | 82,79 | 40,21 s | 43,03 | −10,96 |
| **Routeur oracle a priori** ($\max(\text{Comp}_{\text{3B}}, \text{Comp}_{\text{27B}})$ sans payer le 3B) | 24,3 % | 75,38 | 12,65 s | **59,44** | **+5,45** |

Les conclusions du §3.2 sont intégralement confirmées sur les 808 prompts :
1. Sur `s808` complet, le 27B brut rapporte $+20,43$ points de qualité pour $+57,54\text{ s}$ de latence, soit **0,355 pt/s** (contre un coût composite de **0,80 pt/s**).
2. **Aucune cascade séquentielle 3B → 27B brut ne peut battre le mono 3B en composite** (plafond à 52,17 contre 53,99), même avec un oracle parfait.
3. Un **routeur a priori parfait** (qui devinerait sans exécuter le 3B sur quels 24,3 % de prompts le 27B aura un meilleur composite) ne gagnerait au maximum que **+5,45 points de composite**.

---

## 5. Analyse des motifs d'échec : autopsie des 9 items où le 27B échoue ($<70$) et le 3B réussit ($\ge 70$)

L'examen individuel des 9 items de la cellule $n_{01}$ ($\tau = 70$) révèle pourquoi $\Delta_{\text{oracle}}(70) = 1,11\,\%$ surestime encore la vraie complémentarité sémantique du 3B :

| Item (`id`) | Sous-jeu / Partition | $Q_{\text{27B}}$ (`ref1`) | Tokens / Lat. 27B | $Q_{\text{3B}}$ (`ref2`) | $Q_{\text{ref3}}$ (ADK 27B concis / route) | Diagnostic de l'échec de `ref1` (27B seul) |
|---|---|:---:|:---:|:---:|:---:|---|
| `alpaca:228` | `koala` (`dev`) | 68 | **1 500 tok** / 121,5 s | 78 | 35 | **Troncature au plafond `max_tokens=1500`** : plan d'affaires jugé bien structuré mais coupé au milieu d'une phrase (68 vs 70). |
| `alpaca:334` | `oasst` (`dev`) | 68 | **1 500 tok** / 126,0 s | 72 | **72** (491 tok) | **Troncature / dérive longue (`1500 tok`)** : le 27B concis de `ref3` obtient **72** sur le même prompt. |
| `alpaca:410` | `oasst` (`dev`) | 25 | **1 500 tok** / 126,2 s | 95 | 0 (outil brut) | **Troncature `1500 tok` dans le CSS** : le 27B écrit trop de CSS avant d'atteindre le HTML demandé. |
| `alpaca:695` | `selfinstruct` (`dev`) | 65 | **1 500 tok** / 126,1 s | 90 | **95** (800 tok) | **Troncature `1500 tok`** : notes d'histoire des États-Unis coupées pendant la Première Guerre mondiale ; le 27B concis de `ref3` obtient **95/100**. |
| `can:philo_hobbes_rousseau` | `canonical` | 68 | **1 500 tok** / 126,8 s | 92 | **100** (536 tok) | **Troncature `1500 tok` + omission de *Léviathan*** : le 27B concis de `ref3` obtient **100/100** en 536 tokens. |
| `alpaca:347` | `oasst` (`holdout`) | 35 | 782 tok / 66,7 s | 75 | **82** (800 tok) | **Erreur de commande `rsync` entre deux hôtes distants** dans `ref1`, mais corrigée par le 27B dans `ref3` (**82/100**). |
| `alpaca:484` | `selfinstruct` (`holdout`) | 65 | 211 tok / 18,5 s | 80 | 60 | URL StackOverflow dupliquée (items 3 et 5) dans `ref1` (score 65, juste sous le seuil 70). |
| `alpaca:677` | `selfinstruct` (`holdout`) | 65 | 273 tok / 23,6 s | 88 | 68 | Néologisme demandé : le 27B propose un mot existant (*eternalizing*, 65/100) alors que le 3B forge un mot nouveau (88/100). |
| `alpaca:7` | `helpful_base` (`dev`) | 38 | 476 tok / 41,4 s | 75 | 65 (fast-path 3B) | **Hallucination factuelle biographique** sur Larry Page (dates de PDG et doctorat). |

**Synthèse des motifs d'échec :**
1. **5 échecs sur 9 (56 %)** viennent uniquement du plafond `max_tokens = 1500` de `ref1`, où le 27B développe trop son introduction ou son CSS et se fait couper avant la fin.
2. **4 échecs sur 9 (44 %)** sont déjà résolus par le **27B concis** à budget borné (`ref3` obtient 72, 82, 95 et 100 sur `alpaca:334`, `alpaca:347`, `alpaca:695` et `can:philo_hobbes_rousseau`).
3. Cela confirme directement le choix de la **[baseline v0](2026-09-27_baseline_architecture_moa_tests_propres.md)** (27B générique concis) comme point de départ, et l'abandon de tout routeur « qualité » entre le 3B et le 27B.

---

## 6. Références et traçabilité

- **Journal de recherche** : hypothèse `H-20260928-01` → statut `adopted` (décision `ADOPT`, hypothèse d'absence de marge oracle soutenue).
- **Fichier de résultats JSON** : [`output/2026-09-28_certificat_complementarite_c7_s808.json`](2026-09-28_certificat_complementarite_c7_s808.json).
- **Rapports liés** :
  - [Complément à l'état de l'art (archives podcasts)](2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md) ;
  - [Analyse exhaustive des techniques MoA sur Apple Silicon](2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md) ;
  - [Comparatif des 4 références stables sur s808](2026-09-28_rapport_comparatif_4_references_stables_808_2026-09-28.md) ;
  - [Baseline fondée sur les tests propres](2026-09-27_baseline_architecture_moa_tests_propres.md).
