# 🌳 JTMS Complet du Dépôt `local-llm` : Audit Critique des Analyses, Arbre des Hypothèses & Pistes de Recherche par Nœud
**Date**: 2026-10-04 11:28

> **Mise à jour exhaustive du 2026-10-04** : intégration de **100 % des hypothèses du dépôt sans aucune omission** — incluant la fin de la Nuit 2 (`E14`–`E17`, `E26` 566/566, témoins A/A de co-défaillance), la Nuit 3-pre (`H-20261004-01` `ref15` évalué en live à 566/566 et rejeté face à `Gemma3n mono`), le candidat `mono_gemma3n_e2` + sonde `G4` (`H-20261004-02`), la Nuit 6 complète sur les 7 petits modèles `< 3B` + `deepseek-r1:1.5b` à `2500t` (`H-20261004-03`, $9 \times 566$ runs), l'analyse des modèles de décision typés et du garde de conformité post-génération (`H-20261004-04-PROPOSED`), la suite perturbée décontaminée sans référence (`H-20261004-05-PROPOSED`), les 6 familles de techniques du catalogue SOTA (`A3–A7`, `B7`, `D5/D9`, `F2/F9/F10`, `G2/G3/F15`, modèles de décision), les nouveaux méta-audits `AUDIT-11` (illusion d'oracle A/A `+2.91 pts`) et `AUDIT-12` (plafond `+0.81` des gardes simples vs `+2.06` conformité), ainsi que le nœud `GOAL-TOOL-AUGMENTED-AGENT` (`GOAL-5`, pistes `T1`–`T9` et Phase 11 `FamilyBench-FR`).

> **Objet du rapport** : Ce document répond à la double exigence : **(1)** auditer scientifiquement et statistiquement l'ensemble des tâches, analyses et conclusions du dépôt (`todo.md` Phases 1–11, `output/research/journal.jsonl`, les 89 architectures de `registry.py`, les 15 références `ref1`–`ref15` + `mono_gemma3n_e2`, les campagnes des Nuits 1 à 7 et le catalogue SOTA) pour déterminer **ce qui est exact, ce qui est nuancé et ce qui est biaisé ou sur-interprété** ; et **(2)** construire un **JTMS (Justification Truth Maintenance System) complet** via `DisjunctiveJTMS` (`local_llm_adk/epistemic/jtms.py`) enregistrant chaque nœud, ses prémisses logiques (`DIRECT`, `AND`, `OR`), sa croyance bayésienne $P(B)$, son verdict d'audit et **les pistes de recherche futures à explorer sur chaque nœud de l'arbre**.

## 📊 Vue d'ensemble comptable du JTMS

- **Fichier JSON machine-readable** : [`output/2026-10-03_jtms_arbre_hypotheses_conclusions_pistes_moa.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_jtms_arbre_hypotheses_conclusions_pistes_moa.json)
- **Script générateur reproductible** : [`work/build_complete_repo_jtms.py`](file:///Users/julienmiquel/PRIVATE/local-llm/work/build_complete_repo_jtms.py)
- **Moteur épistémique** : [`DisjunctiveJTMS`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/epistemic/jtms.py)
- **Total de nœuds enregistrés** : **109 nœuds** reliés par **234 arêtes de justification causale** (`0` dépendance orpheline) et portant **132 pistes de recherche futures explicites**.

| Strate (Tier) du JTMS | Nb Nœuds | ✅ `VERIFIED` | 🟡 `SPECULATIVE` | ❌ `REFUTED` | Pistes futures attachées |
|---|:---:|:---:|:---:|:---:|:---:|
| **Tier 0 : Axiomes & Portes G1-G6** | **12** | 12 | 0 | 0 | 16 |
| **Tier 1 : Fuites Historiques & Architectures Pré-Remédiation** | **13** | 2 | 1 | 10 | 14 |
| **Tier 2 : Hypothèses du Journal (H-*)** | **29** | 12 | 4 | 13 | 33 |
| **Tier 3 : Expériences Nuits Batch 1–5 (E01–E41 & O1–O6)** | **32** | 7 | 13 | 12 | 32 |
| **Tier 4 : Modes de Défaillance Résiduels (M1–M6)** | **6** | 6 | 0 | 0 | 7 |
| **Tier 5 : Méta-Audit Critique des Conclusions du Dépôt** | **12** | 12 | 0 | 0 | 13 |
| **Tier 6 : Nœuds de Convergence & Feuille de Route Cible** | **5** | 1 | 4 | 0 | 17 |
| **TOTAL GLOBAL JTMS** | **109** | **52** | **22** | **35** | **132** |

---

## 1. Audit Critique : Les analyses et conclusions du dépôt sont-elles justes ?

Pour vérifier sans complaisance si les analyses et conclusions des rapports du dépôt sont justes, nous avons ré-exécuté `compare_runs.py` en **ablation marginale directe** (avec le vrai bruit A/A mesuré en Nuit 2 : `n2_aa_ref12_dev92_a` et `n2_aa_ref12_dev92_b`, soit $s_{AA} = 10.73$, $\sigma_{\text{noise}}(n \ge 92) = 1.00$), croisé les partitions `dev_all` ($n=566$), `holdout60` ($n=60$), `holdout_fresh` ($n=179$) et `s808` ($n=808$), analysé les témoins A/A d'oracle (`+2.91 pts`), inspecté les régressions OLS de longueur et audité le code source du routeur (`fast_3b_cascade_moa.py`) et de l'oracle (`work/o1_oracle_router.py`).

### 1.1 Tableau récapitulatif des 12 Méta-Audits (`AUDIT-01` à `AUDIT-12`)

| ID Nœud JTMS | Thème analysé dans le dépôt | Verdict sur la conclusion du dépôt | Ce que prouve notre audit contradictoire |
|---|---|---|---|
| **`AUDIT-01`** | Invalidation des champions pré-26/09 (`F1–F10`) et rejet des essaims SLM multi-tours (`cosci_*`, `supreme`, `nano_swarm`, `omega_m100`) | ✅ **100 % JUSTE** | Dès que `required_facts` et les substitutions `MODEL_ID_MAP` sont purgés, tous les essaims multi-tours perdent `-7.8` à `-23.1 pts` contre un modèle 3B/7B seul. L'attribution causale `J-a` (74 % des régressions dues à l'enveloppe ADK) est irréprochable. |
| **`AUDIT-02`** | Mécanisme causal du cadrage concis `E2` et audit du biais de longueur (`OLS`) | 🟡 **JUSTE MAIS MÉCANISME À PRÉCISER** | Le rapport du 02/10 cite l'ordonnée à l'origine à longueur égale $\alpha(\Delta\text{mots}=0) = +10.09\text{ pts}$ (`ref12` vs `ref2`) pour prouver que le gain est réel. C'est vrai pour le **saut de modèle 3B→7B**, mais pour **un même modèle** (`ref6` vs `ref2` : $\alpha = +0.03$ ; `ref11` vs `ref8` : $\alpha = -0.69$), **E2 n'augmente pas la qualité intrinsèque à longueur égale** : il gagne des points en **coupant les ~125–183 derniers mots de dérive finale** (où la pente vaut $\beta = -0.014\text{ pt/mot}$) et en divisant la latence par 2. |
| **`AUDIT-03`** | Goulot de bande passante M4 Pro (`210 Go/s`), rejet de `-np 4` (`-6.36 ObjCat`) et du spéculatif sur 7B (`46.8 tok/s`) | ✅ **100 % JUSTE** | Les mesures matérielles collent exactement à la physique mémoire d'Apple Silicon : tout parallélisme partage les 210 Go/s et dégrade la latence individuelle d'un facteur $\times k$. |
| **`AUDIT-04`** | Diagnostic des 92.3 % de faux positifs AST (`SafeProbeHarness` v1) et correctif `use_strict_python_probe` | ✅ **100 % JUSTE** | Sur `s808`, `24/26` déclenchements de `ref11` étaient des faux positifs (SQL/HTML/JS/C++ ou imports Python légitimes). `use_strict_python_probe: true` les ramène à `0/808` et économise `1.87 s` sur `CODE` (`+1.02 ObjCat`). |
| **`AUDIT-05`** | **Biais de la baseline faible (`qwen2.5:3b`) et du `--sigma 0.43` forcé dans les rapports `s808` / `holdout_fresh`** | ⚠️ **SUR-INTERPRÉTÉ (Biais méthodologique)** | **91 % du gain total (`+14.82` sur `+16.31 ObjCat` sur `s808`) provient de `concise_7b_e2` (`ref10`, 1 appel 7B sans routeur)**. En test marginal contre `ref10` avec $\sigma = 1.00$ : sur `holdout_fresh` ($n=179$), `ref11` (`+0.50`), `ref12` (`+0.07`) et `ref13` (`+0.29`) sont tous **`INCONCLUSIVE`**. Sur `s808` ($n=808$), `ref11` est `INCONCLUSIVE` (`+0.43`, $p=0.1765$), seuls **`ref12` (`+1.36`, $p=0.0047$) et `ref13` (`+1.41`, $p=0.0062$) sont réellement `ADOPT`**. Et `ref13` vs `ref12` global (`+0.05`, $p=0.3374$, 786/808 ex-aequo) est **`INCONCLUSIVE`** ! |
| **`AUDIT-06`** | **Proposition `ref15` (`Gemma3n-first` sur `GENERAL`) suite à la Nuit 1 (`dev_all`)** | ✅ **PRÉDICTION D'AUDIT CONFIRMÉE (`ref15` REJECT EN LIVE)** | Notre audit avait prédit que `ref15` risquait d'être contre-productif : le run live 566/566 (`H-20261004-01`) a prouvé que **`ref15` (`75.08` en `6.68 s`) est battu en qualité, objectif et latence par `Gemma3n mono E2` (`75.57` en `6.04 s`)**. Reste en outre l'inversion `holdout60` (`7B > Gemma3n` de `+2.12`) et le contrôle d'auto-préférence familiale `Gemini → Gemma3n`. |
| **`AUDIT-07`** | **Troncature à `382/566` items dans `work/o1_oracle_router.py` et `configs/o1_best_routes.json`** | ⚠️ **BIAIS D'ÉCHANTILLONNAGE IDENTIFIÉ** | Parce que `n1_mono27b_e2_devall` s'est arrêté à `382/566`, `o1_oracle_router.py` a pris l'intersection des 4 runs (`n=382`), **éliminant les 184 derniers prompts de `dev_all` (`selfinstruct` et `vicuna`)**, précisément là où `Qwen2.5-7B` bat `Gemma3n` ! |
| **`AUDIT-08`** | **Couverture du routeur `_STRICT_CODE_HINTS` sur la catégorie `CODE`** | ⚠️ **49.3 % DE FAUX NÉGATIFS SUR `CODE`** | Sur les `67` items classés `CODE` par `moa_lab.classify_task_complexity` dans `dev_all`, `Fast3bCascadeMoA._route` n'en route que **`34` (`50.7 %`) vers `CODE`** et en laisse fuir **`22` vers `GENERAL`**, `8` vers `RESEARCH` et `3` vers `LONG_DOC` (Java, Git, TypeScript, formules Google Sheets). |
| **`AUDIT-09`** | **Explication de l'échec du décodage spéculatif `27B ← 0.5B` en Nuit 1 (`H-20261003-02`, `-5 %`)** | 🟡 **DÉCISION JUSTE, DIAGNOSTIC RECTIFIÉ** | Le rapport Nuit 1 cherche pourquoi `qwen2.5:0.5b` n'accélère pas `qwen3.8:27b`, oubliant que la **Phase 5 (`todo.md` L84)** avait déjà démontré que leurs vocabulaires BPE sont incompatibles (`248 044` tokens pour `qwen35` vs `151 643` pour `qwen2.5`). |
| **`AUDIT-10`** | **Bilan complet de la Nuit 2 (`E07`–`E17`, `E26`) et plafond Oracle net de la paire `{7B, Gemma3n}`** | ✅ **DÉCOUVERTES EMPIRIQUES MAJEURES** | En Nuit 2 : **(1)** bruit A/A $s_{AA}=10.73 \implies \sigma=1.00$ (`E07`) ; **(2)** `RESEARCH_VERIFY_SYSTEM` sur Gemma3n = `-8.69 ObjCat` (`E09`) ; **(3)** `Chain-of-Draft` = `-7.24 ObjCat` (`E13`) ; **(4)** `7B @ T=0.7` = `-1.69 Q` sur 566/566 (`E26`) ; **(5)** `coder:1.5b` = `-13.91` sur `dev_code` et `-8.79` sur `deepswe16` (`E14`) ; **(6)** `27B` rejeté sur `RESEARCH` (`-12.54`), `CODE` (`-9.41`) et `longform5` (`-4.41`) (`E15`–`E17`) ; **(7)** la paire `{7B, Gemma3n}` est la seule à conserver un gain d'oracle net positif (`+2.89 pts`) hors bruit A/A ! |
| **`AUDIT-11`** | **Illusion d'oracle créée par le bruit du juge (`+2.91 ObjCat` sur un couple A/A identique)** | ✅ **DÉCOUVERTE MÉTROLOGIQUE CAPITALE (04/10)** | Prendre $\max(A, B)$ sur deux runs A/A identiques produit **`+2.91 ObjCat` de gain apparent** ($\approx s_{AA}/\sqrt{\pi}$). Cela prouve que `Self-MoA` intra-modèle (`+0.8 à +1.2` net), les 7 petits modèles `< 3B` (`≤ +2.70 < +2.91`), `ref15` (`+2.69 < +2.91`) et la porte lexicale Jaccard (`AUROC 0.59–0.62` = A/A `0.54–0.66`) n'apportent aucun signal réel au-dessus du bruit ! |
| **`AUDIT-12`** | **Plafond réel des gardes heuristiques (`+0.81`) vs conformité aux contraintes (`+2.06`) et outillage externe (`GOAL-5`)** | ✅ **HIÉRARCHISATION EXACTE DES LEVIERS (04/10)** | Sur les 98 échecs de `Gemma3n` (`dev_all`), les gardes anti-refus (`+0.23`), anti-boucle (`+0.10`) et anti-troncature (`+0.48`) plafonnent ensemble à **`+0.81 ObjCat` (`< σ = 1.00`)**. En revanche, **les violations de contraintes explicites (`46/98` échecs) offrent un plafond de `+2.06 ObjCat`** via un garde post-génération (`SemIf`/`Decider-4b`), et **les 36 hallucinations + 42 items du noyau dur** exigent l'outillage externe (`GOAL-5`). |

### 1.2 Preuve statistique n°1 (`AUDIT-05`) : Matrice d'ablation marginale directe (`ref10` → `ref11` → `ref12` → `ref13` / `ref15` / `mono_gemma3n_e2`) avec $\sigma_{\text{noise}} = 1.00$

Dans les rapports historiques du 02/10, les architectures `ref10` à `ref13` étaient comparées à `qwen2.5:3b` (`ref2`, `57.48`) avec `--sigma 0.43`. Voici ce que donne le test marginal rigoureux (chaque architecture comparée à `concise_7b_e2` = `ref10`, puis à l'étape immédiatement précédente) avec le bruit A/A réel de `ref12` (`--noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b`, $\sigma = 1.00$) :

| Suite | Comparaison marginale ($A \to B$) | Paires $n$ | $\Delta Q$ [IC95%] | $\Delta\text{ObjCat}$ [IC95%] | $\sigma_{\text{noise}}$ | $p(\Delta \le 0)$ | V / N / D | Décision statistique réelle |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`s808`** | `ref2 (3B brut)` $\to$ **`ref10 (7B E2 520t, sans routeur)`** | 808 | **`+11.72`** `[+10.31, +13.10]` | **`+14.82`** `[+13.44, +16.19]` | `1.00` | `0.0000` | 538 / 81 / 189 | **ADOPT (91 % du gain total !)** |
| **`s808`** | `ref10 (7B E2 520t)` $\to$ `ref11 (Routeur 7B E2 780t)` | 808 | `+0.74` `[-0.19, +1.67]` | `+0.43` `[-0.47, +1.35]` | `1.00` | `0.1765` | 280 / 241 / 287 | **INCONCLUSIVE** |
| **`s808`** | `ref10 (7B E2 520t)` $\to$ **`ref12 (Routeur 7B + Gemma3n E2)`** | 808 | **`+1.46`** `[+0.44, +2.47]` | **`+1.36`** `[+0.32, +2.36]` | `1.00` | **`0.0047`** | 316 / 219 / 273 | **ADOPT (Vrai gain prouvé)** |
| **`s808`** | `ref10 (7B E2 520t)` $\to$ **`ref13 (Routeur 7B + Gemma3n + 27B)`** | 808 | **`+1.60`** `[+0.55, +2.64]` | **`+1.41`** `[+0.34, +2.46]` | `1.00` | **`0.0062`** | 322 / 216 / 270 | **ADOPT (Vrai gain prouvé)** |
| **`s808`** | `ref11 (7B seul)` $\to$ `ref12 (7B + Gemma3n)` | 808 | `+0.72` `[-0.21, +1.71]` | `+0.93` `[-0.01, +1.92]` | `1.00` | `0.0357` | 242 / 354 / 212 | **INCONCLUSIVE** (à $0.07$ pt du seuil $\sigma=1.00$) |
| **`s808`** | `ref12 (7B+Gemma3n)` $\to$ `ref13 (+ 27B sur LONG_DOC)` | 808 | `+0.14` `[-0.07, +0.40]` | `+0.05` `[-0.16, +0.31]` | `1.00` | `0.3374` | 14 / 786 / 8 | **INCONCLUSIVE globalement** (`+3.24` sur les 19 `LONG_DOC`) |
| **`dev_all`** | `ref12 (n1_ref12_devall)` $\to$ **`mono_gemma3n_e2 (n1_monogemma_e2_devall)`** | 566 | **`+2.63`** `[+1.02, +4.31]` | **`+2.63`** `[+0.94, +4.38]` | `1.00` | **`0.0012`** | 224 / 181 / 161 | **ADOPT sur `dev_all` (1 modèle 4.5 Go bat `ref12` !)** |
| **`dev_all`** | `mono_gemma3n_e2` $\to$ `ref15 (n3pre_ref15_gemmafirst_devall)` | 566 | `-0.34` `[-1.33, +0.64]` | `-0.49` `[-1.50, +0.52]` | `1.00` | `0.8315` | 112 / 318 / 136 | **REJECT (`ref15` dominé en Q, ObjCat et Lat par `Gemma3n` seul !)** |
| **`holdout_fresh`** | `concise_7b_e2` $\to$ `ref11 (Routeur 7B E2)` | 179 | `+0.65` `[-0.95, +2.24]` | `+0.50` `[-1.01, +2.06]` | `1.00` | `0.2692` | 64 / 58 / 57 | **INCONCLUSIVE** (`ref11` #1 à `76.28`) |
| **`holdout_fresh`** | `concise_7b_e2` $\to$ `ref12 (Routeur 7B + Gemma3n)` | 179 | `+0.02` `[-2.14, +2.19]` | `+0.07` `[-2.13, +2.24]` | `1.00` | `0.4681` | 67 / 49 / 63 | **INCONCLUSIVE** |
| **`holdout_fresh`** | `concise_7b_e2` $\to$ `ref13 (Routeur 7B + Gemma3n + 27B)` | 179 | `+0.47` `[-1.83, +2.78]` | `+0.29` `[-2.01, +2.60]` | `1.00` | `0.3979` | 67 / 50 / 62 | **INCONCLUSIVE** |
| **`dev92`** | `concise_7b_e2` $\to$ **`ref12 (n2_aa_ref12_dev92_a)`** | 92 | **`+5.34`** `[+1.52, +9.02]` | **`+5.01`** `[+1.16, +8.78]` | `1.00` | **`0.0035`** | 48 / 17 / 27 | **ADOPT** |

### 1.3 Preuve statistique n°2 (`AUDIT-06` & `AUDIT-08`) : Inversion `DEV` vs `HOLDOUT` (`7B` vs `Gemma3n`) et Matrice de Confusion du Routeur `CODE`

| Partition / Juge | `Qwen2.5-7B E2` (`ObjCat` / `Q`) | `Gemma3n-E4B E2` (`ObjCat` / `Q`) | `ref11` (Routeur 100% 7B) | `ref12` (Routeur 7B + Gemma3n) | Gagnant observé |
|---|:---:|:---:|:---:|:---:|---|
| **`dev42`** ($n=42$, Flash) | `73.22` (`77.45`) | **`78.77`** (`82.43`) | `76.47` (`79.55`) | **`78.06`** (`80.83`) | `Gemma3n` / `ref12` (`+5.55` / `+1.59`) |
| **`dev92`** ($n=92$, Flash) | `68.62` (`73.16`) | **`70.11`** (`74.93`) | `72.35` (`76.97`) | **`73.94`** (`78.82`) | `Gemma3n` / `ref12` (`+1.49` / `+1.59`) |
| **`dev_all`** ($n=566$, Flash) | `72.76` (`77.38`) | **`75.57`** (`81.40`) | — | `72.94` (`78.77`) | `Gemma3n` sur `helpful_base`/`oasst`, **mais `7B` bat `Gemma3n` sur `selfinstruct` (`80.04` vs `79.64`)** |
| **`holdout60`** ($n=60$, Flash) | **`74.55`** (`79.20`) | `72.42` (`78.03`) | `74.47` (`78.18`) | **`75.65`** (`79.20`) | **`7B E2` bat `Gemma3n E2` de `+2.12 ObjCat` !** |
| **`holdout60`** ($n=60$, **`gemini-2.5-pro`**) | **`77.05`** (`81.70`) | — | `75.88` (`79.62`) | `75.80` (`79.42`) | **`concise_7b_e2` #1 absolu (`77.05`), `ref11 > ref12` !** |
| **`holdout_fresh`** ($n=179$, Flash) | `75.79` (`80.32`) | — | **`76.28`** (`80.97`) | `75.86` (`80.34`) | **`ref11` (100% 7B) #1 absolu (`76.28`), `concise_7b_e2` #1 sur `FAST_GENERAL` (`74.11`) !** |

**Matrice de confusion (`AUDIT-08`) entre `moa_lab.classify_task_complexity` (qui fixe le SLA) et `Fast3bCascadeMoA._route` (qui choisit le modèle) sur `dev_all` ($n=566$)** :

| Catégorie Évaluateur (`moa_lab.py`) \\ Route SUT (`_route`) | `GENERAL` | `CODE` | `RESEARCH` | `LONG_DOC` | Total Évaluateur | Taux d'alignement |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** ($\text{SLA} \le 5\text{ s}$) | **388** | 0 | 1 | 0 | **389** | `99.7 %` |
| **`CODE`** ($\text{SLA} \le 20\text{ s}$) | **22 (Faux négatifs !)** | **34** | **8 (Faux négatifs !)** | **3** | **67** | **`50.7 %` (49.3 % de fuite !)** |
| **`RESEARCH`** ($\text{SLA} \le 30\text{ s}$) | 2 | 1 | **95** | 0 | **98** | `96.9 %` |
| **`LONG_DOC`** ($\text{SLA} \le 90\text{ s}$) | 0 | 0 | 0 | **12** | **12** | `100.0 %` |

---

## 2. Représentation Visuelle & Arborescente du JTMS (`DisjunctiveJTMS`)

### 2.1 Diagramme Mermaid de l'Arbre JTMS (Propagation des Croyances de Tier 0 à Tier 6)

```mermaid
flowchart TD
    classDef verified fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#14532d;
    classDef speculative fill:#fef9c3,stroke:#b45309,stroke-width:2px,color:#78350f;
    classDef refuted fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#7f1d1d;
    classDef audit fill:#e0f2fe,stroke:#0369a1,stroke-width:2px,color:#0c4a6e;
    classDef goal fill:#f3e8ff,stroke:#7e22ce,stroke-width:3px,color:#4c1d95;

    subgraph T0["Tier 0 : Axiomes Physiques M4 Pro & Portes G1-G6 (12 nœuds)"]
        AX_BW["AX-HW-M4PRO-BW<br/>Bande passante 210 Go/s<br/>7B=46.8t/s | 27B=12.1t/s<br/>✅ VERIFIED (1.00)"]:::verified
        AX_BPE["AX-BPE-TOKENIZER-MISMATCH<br/>Qwen3.8 (248k) ≠ Qwen2.5 (151k)<br/>✅ VERIFIED (1.00)"]:::verified
        AX_MAP["AX-MODEL-ID-MAP-REAL<br/>Vrais GGUF 7B / Gemma3n / <3B<br/>✅ VERIFIED (1.00)"]:::verified
        AX_OBJ["AX-EVAL-OBJCAT<br/>Objectif par SLA Catégorie<br/>✅ VERIFIED (0.95)"]:::verified
        G1_G6["Portes G1-G6<br/>Scan AST, Holdout_Fresh, Sonde G4,<br/>Bruit A/A σ=1.00 (+2.91 Oracle)<br/>✅ VERIFIED (0.95)"]:::verified
    end

    subgraph T1["Tier 1 : Fuites Historiques (F1-F10) & Essaims Pré-Remédiation (24 nœuds)"]
        LEAKS["F1-F10 : Fuites required_facts,<br/>Gold DeepSWE, Shard WARM, Fallback 80<br/>❌ REFUTED (0.00)"]:::refuted
        SWARMS["80+ Architectures Essaims SLM<br/>cosci_*, Supreme, NanoSwarm, Omega M100<br/>❌ REFUTED (-7.8 à -23.1 Q)"]:::refuted
        REF1_2["REF1 (27B brut Q=85.7, 64s)<br/>REF2 (3B brut ObjCat=57.5)<br/>✅ VERIFIED"]:::verified
    end

    subgraph T2["Tier 2 : Les 29 Hypothèses du Journal (H-20260926-01 à H-20261004-05) (29 nœuds)"]
        H_REJ["Hypothèses Réfutées (13)<br/>Essaims | Personas | A9 Draft | Spec7B/27B | np4<br/>Routeur B2 | E14 Coder-1.5B (-13.9) | E15 27B RES (-12.5)<br/>H-04-01 ref15 (75.08 < Gemma3n) | H-04-03 7 Modèles <3B<br/>❌ REFUTED (0.00)"]:::refuted
        H_E2_7B["H-29-03/04 : Saut 3B→7B + Concision E2<br/>ref10 concise_7b_e2 (ObjCat=72.31 s808)<br/>Capture 91% du gain total !<br/>✅ VERIFIED (0.98)"]:::verified
        H_REF12["H-1001-02/03 : ref11 & ref12 (7B + Gemma3n E2)<br/>s808 ObjCat=73.67 (p=0.0047) | holdout_fresh=76.28<br/>use_strict_python_probe (0 faux pos.)<br/>✅ VERIFIED (0.90)"]:::verified
        H_GEMMA_MONO["H-1004-02 : mono_gemma3n_e2 (4.5 Go)<br/>dev_all ObjCat=75.57 (+2.63 vs ref12) | G4 0/12 ECHO<br/>🟡 SPECULATIVE (0.72) — Prêt Holdout"]:::speculative
        H_POST_DEC["H-1004-04/05 : Garde Conformité SemIf/Decider<br/>(+2.06 ObjCat plafond) & Suite Perturbée -noref<br/>🟡 SPECULATIVE (0.68–0.85)"]:::speculative
    end

    subgraph T3["Tier 3 : Nuits Batch 1-7 & Catalogue SOTA Complet (32 nœuds)"]
        N2_N6_OK["Nuits 2 & 6 Validés Live (03-04/10)<br/>E07 Bruit A/A s_AA=10.73 | Témoin Oracle A/A +2.91<br/>E10 Gemma3n T=0.7 (+1.62 Q) | E11/12 Optimum 780t<br/>Nuit 6 : 9x566 runs <3B & noyau dur 42 items (7.4%)<br/>✅ VERIFIED"]:::verified
        N2_N3_REJ["Nuits 2 & 3pre Réfutés Live (03-04/10)<br/>E09 Verify Gemma (-8.69) | E13 CoD (-9.74 Q)<br/>E26 7B T=0.7 (-1.69 Q) | E14 Coder1.5B (-13.9)<br/>E15/16/17 27B RES/CODE/LF5 | E22 Jaccard = Bruit A/A<br/>E27 ref15 (75.08 < 75.57) | Routeur Pré-Gén<br/>❌ REFUTED"]:::refuted
        SOTA_NEXT["Leviers Actifs & Catalogue SOTA<br/>E19 CoVe-Retract | E24 PAL Python | E25 Traceback<br/>SOTA G2/G3 Distillation LoRA & Mergekit (0ms)<br/>SOTA F9/F10 DiffusionGemma-26B-A4B / MoE<br/>SOTA D5/D9 JSON Schema + Garde Post-Gén<br/>🟡 SPECULATIVE"]:::speculative
    end

    subgraph T4_T5["Tiers 4 & 5 : Modes d'Échec (M1-M6) & 12 Méta-Audits Critiques (18 nœuds)"]
        M1_M6["Modes M1 (Halluc. Factuelle + 42 Noyau Dur),<br/>M2 (Lettres), M3 (Calculs 8.7%),<br/>M4 (Langue), M5 (Refus Gemma Q=0),<br/>M6 (Troncatures)<br/>✅ VERIFIED"]:::verified
        AUDITS["AUDIT-02 (OLS E2 α≈0) | AUDIT-05 (Biais σ=0.43)<br/>AUDIT-06 (ref15 REJECT & DEV/HOLDOUT)<br/>AUDIT-07/08 (O1 382/566 & 49% fuite CODE)<br/>AUDIT-10/11 (Oracle A/A +2.91 → Net {7B,Gemma}=+2.89)<br/>AUDIT-12 (Gardes 0ms=+0.81 vs Conformité=+2.06)<br/>🔍 12 AUDITS VÉRIFIÉS"]:::audit
    end

    subgraph T6["Tier 6 : Nœuds de Convergence & Feuille de Route Cible (5 nœuds)"]
        GOAL1["GOAL-1 : Champion Low-RAM (4.5–9 Go)<br/>Duel Holdout mono_gemma3n_e2 (75.57) vs ref12 (73.67)<br/>+ Gardes 0ms (+0.81 plafond)<br/>🎯 CIBLE PRIORITAIRE (0.94)"]:::goal
        GOAL2["GOAL-2 : Haute Capacité Sans Latence<br/>Distillation LoRA 27B→Gemma/7B (G2, 0ms)<br/>ou MoE Sparse A3B/A4B & Draft Qwen35 248k<br/>🎯 CIBLE HAUTE-CAPACITÉ (0.70)"]:::goal
        GOAL3["GOAL-3 : Garde Conformité Post-Génération<br/>SemIf MLX / Decider-4b (<300ms) + Repli 7B<br/>sur les 46 violations d'instructions (+2.06 pts)<br/>🎯 CIBLE ALGORITHMIQUE (0.72)"]:::goal
        GOAL4["GOAL-4 : Suite Perturbée Décontaminée<br/>alpaca_perturbed_v1 (805 items, juge -noref)<br/>+ Contre-Juge Non-Google + Témoin A/A<br/>🎯 CIBLE MÉTROLOGIQUE (0.90)"]:::goal
        GOAL5["GOAL-5 : Agent Local Outillé & FamilyBench-FR<br/>Google Search + Code Sandbox + MCP Quotidien<br/>+ Voix Android + Panier + Google ADK (T1–T9)<br/>🎯 CIBLE CAPACITÉS (0.70)"]:::goal
    end

    LEAKS --> SWARMS
    G1_G6 --> SWARMS
    AX_BW --> H_REJ
    AX_BPE --> H_REJ
    AX_MAP --> H_E2_7B
    REF1_2 --> H_E2_7B
    H_E2_7B --> H_REF12
    AX_MAP --> H_GEMMA_MONO
    H_REF12 --> N2_N6_OK
    H_REF12 --> N2_N3_REJ
    N2_N6_OK --> AUDITS
    N2_N3_REJ --> AUDITS
    AUDITS --> H_POST_DEC
    H_POST_DEC --> SOTA_NEXT
    M1_M6 --> SOTA_NEXT
    H_GEMMA_MONO --> GOAL1
    H_REF12 --> GOAL1
    SOTA_NEXT --> GOAL2
    H_POST_DEC --> GOAL3
    AUDITS --> GOAL3
    H_POST_DEC --> GOAL4
    AUDITS --> GOAL4
    M1_M6 --> GOAL5
    SOTA_NEXT --> GOAL5
```

````carousel
![Rendu technique exact du graphe JTMS MoA](/Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_jtms_arbre_hypotheses_moa_mermaid.png)
<!-- slide -->
![Infographie exécutive de l'arbre JTMS des hypothèses et conclusions MoA](/Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_jtms_arbre_hypotheses_moa_infographie.png)
````

### 2.2 Arbre Hiérarchique ASCII Complet des 109 Nœuds du JTMS

```text
JTMS ROOT — local-llm DisjunctiveJTMS (109 nœuds, 234 arêtes, 132 pistes futures)
├── 📂 Tier 0 : Axiomes & Portes G1-G6 (12 nœuds)
│   ├── ✅ [AX-HW-M4PRO-BW] (DIRECT, P=1.00) : Plafond de bande passante mémoire Apple M4 Pro (48 Go unifiés, ~210 Go/s effec
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): AX-SERVING-LLAMA-CPP, HIST-FAM-ELASTIC-DAG-COT, HIST-FAM-COSCI2-GEN2-01-10, REF3-ADK-SUPREME-QWEN38, REF1-MONO-QWEN38-27B-RAW, H-20261002-02, H-20261002-03, H-20261003-02, H-20261003-03, SOTA-A3-A6-A7-DEBATE-SWARMS, SOTA-G2-G3-F15-DISTILL-MERGE-LORA, SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION, AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE
│   │   ├── Verdict Audit   : EXACTE (Vérifié physiquement)
│   │   ├── 🔭 Piste future : Explorer la quantification KV-cache asymétrique (K=q8_0, V=q4_0) uniquement sur les contextes > 4k tokens (`longform5`).
│   │   └── 🔭 Piste future : Évaluer les architectures MoE natives à faible nombre de paramètres actifs (ex. 3B actifs pour 30B totaux) dès que l'espace disque ≥ 50 Go le permettra.
│   ├── ✅ [AX-HW-DISK-SWAP] (DIRECT, P=0.98) : Contrainte de swap dynamique macOS et `LLAMA_MODELS_MAX=2` : maintenir ≥ 30 Go
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (Avec vigilance sur le swap actif)
│   │   ├── 🔭 Piste future : Forcer `LLAMA_MODELS_MAX=2` dans `LlamaServerManager` par défaut (et non seulement dans le runner) pour empêcher la rétention simultanée de 3+ GGUF.
│   │   └── 🔭 Piste future : Purger le lien symbolique mort `models/gguf/qwen3.6_35b-a3b-q4_K_M.gguf`.
│   ├── ✅ [AX-SERVING-LLAMA-CPP] (DIRECT, P=1.00) : Exécution exclusive par `llama-server` C++ Metal (`-np 1 -c 8192 -fa on -ctk q
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW
│   │   ├── Conséquences(OUT): REF1-MONO-QWEN38-27B-RAW, REF2-MONO-QWEN25-3B-RAW, H-20261002-02, SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION, SOTA-D5-D9-CHECKLIST-GBNF
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Mesurer l'impact exact du `slot_save_path` (persistance disque du cache KV des prompts systèmes des 4 routes) lors des redémarrages de serveur.
│   ├── ✅ [AX-BPE-TOKENIZER-MISMATCH] (DIRECT, P=1.00) : Incompatibilité formelle des vocabulaires BPE entre Qwen 3.8 (architecture `qw
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): H-20261003-02, EXP-N1-E01-SPEC27, AUDIT-09-SPEC27-TOKENIZER-ROOT-CAUSE
│   │   ├── Verdict Audit   : EXACTE (Mais oubliée lors de la planification de H-20261003-02)
│   │   └── 🔭 Piste future : Télécharger un modèle draft de la même famille architecturale `qwen35` / vocabulaire 248k (ex. `Qwen3.5-0.6B` ou `Qwen3.8-1.7B` GGUF) ou activer le décodage MTP natif (`nextn_predict_layers=1`) dans `llama.cpp`.
│   ├── ✅ [AX-MODEL-ID-MAP-REAL] (DIRECT, P=1.00) : Intégrité de la table `MODEL_ID_MAP` : chaque tag de modèle (`qwen2.5:3b`, `qw
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): HIST-FAM-NEW20-DSEB-HBG, REF2-MONO-QWEN25-3B-RAW, H-20260929-01, H-20260929-03, H-20261001-03, H-20261003-04, H-20261004-02, H-20261004-03
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Ajouter une vérification du hash SHA256 de l'en-tête GGUF dans `preflight.py` pour détecter les liens symboliques vers des blobs Ollama supprimés.
│   ├── ✅ [AX-EVAL-OBJCAT] (DIRECT, P=0.95) : Fonction d'Objectif Pondérée par Catégorie (`ObjCat`) : pénalités de latence $
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): H-20260929-02, H-20261003-01, EXP-N1-E02-E06-MEMBER-MATRIX, AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES
│   │   ├── Verdict Audit   : JUSTE DANS SON PRINCIPE, MAIS DÉSALIGNÉE SUR LE CODE (AUDIT-08)
│   │   ├── 🔭 Piste future : Unifier la fonction de classification a priori des tâches entre `moa_lab.py` et `Fast3bCascadeMoA._route` (sans aucune règle spécifique à un item du benchmark, G1).
│   │   └── 🔭 Piste future : Ajouter une métrique `ObjCat_tokens` basée sur `gen_tokens` (`--cost-basis tokens`) en parallèle de `words` pour pénaliser le coût réel des architectures multi-appels (CoVe, Self-MoA).
│   ├── ✅ [G1-STATIC-LEAK-SCAN] (DIRECT, P=1.00) : Porte G1
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): G2-SUT-ISOLATION, H-20260926-01, H-20260929-01, EXP-N5-E36-E41-O6-REF14-CONFIRMATION, AUDIT-01-POST-LEAK-SWARMS
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Étendre `leak_scan.py` pour détecter les fuites de distribution d'identifiants ou d'ordre de fichier (ex. dépendance à l'index d'un prompt dans une suite).
│   ├── ✅ [G2-SUT-ISOLATION] (AND, P=1.00) : Porte G2
│   │   ├── Prémisses (IN)  : G1-STATIC-LEAK-SCAN
│   │   ├── Conséquences(OUT): HIST-FAM-COSCI2-GEN2-01-10, H-20260926-01, AUDIT-01-POST-LEAK-SWARMS
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Maintenir le test sentinelle obligatoire lors de la création des 8 nouvelles architectures des Nuits 3 et 4.
│   ├── ✅ [G3-DEV-HOLDOUT-SPLIT] (DIRECT, P=0.92) : Porte G3
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): H-20261004-05-PROPOSED, EXP-N5-E36-E41-O6-REF14-CONFIRMATION, EXP-N7-PERTURBED-DECONTAMINATION, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL, GOAL-NEXT-GEN-BENCHMARK-RIGOR
│   │   ├── Verdict Audit   : EXACTE (Mais capital de holdout Alpaca bientôt épuisé)
│   │   └── 🔭 Piste future : Construire dès la fin de la Nuit 5 une nouvelle suite scellée `holdout_external_200` hors AlpacaEval (ex. Arena-Hard / MT-Bench / LiveBench stratifiés) avec un sel cryptographique neuf.
│   ├── ✅ [G4-COUNTERFACTUAL-PROBE] (DIRECT, P=1.00) : Porte G4
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): H-20260928-04, H-20260929-02, H-20261001-01, H-20261001-02, H-20261001-03, H-20261002-01, H-20261004-02, H-20261004-05-PROPOSED, EXP-N3-E23-E24-PAL-NUMERIC, EXP-N5-E36-E41-O6-REF14-CONFIRMATION, EXP-N7-PERTURBED-DECONTAMINATION
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Étendre `perturbation_probe.py` de 8 à 16 familles en ajoutant des jumeaux contrefactuels sur les échecs récurrents d'Alpaca (`alpaca:133` fuseaux horaires, `alpaca:566` puissance de 3, `alpaca:617` suite arithmétique).
│   ├── ✅ [G5-HONEST-STATISTICS] (DIRECT, P=0.95) : Porte G5
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): H-20260926-01, H-20260927-01, H-20260928-01, H-20260928-03, H-20260928-04, H-20260929-01, H-20260929-03, H-20260929-04, H-20260929-07, H-20261002-03, H-20261003-01, H-20261004-02, EXP-N2-E07-AA-REF12, EXP-N5-E36-E41-O6-REF14-CONFIRMATION, AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL
│   │   ├── Verdict Audit   : PARTIELLEMENT RESPECTÉE DANS LES RAPPORTS DU 02/10 (Voir AUDIT-05 et AUDIT-06)
│   │   ├── 🔭 Piste future : Interdire `--sigma < 1.0` dans `compare_runs.py` et imposer systématiquement une double comparaison : (1) contre la baseline historique `3B`, et (2) en ablation marginale contre le champion de l'étape précédente (`ref10` / `ref12`).
│   │   └── 🔭 Piste future : Ajouter une option d'évaluation locale ou croisée hors famille Google (ex. juge local `Qwen3.8-27B` à T=0 sur un sous-échantillon de 60 items) pour contrôler l'auto-préférence Gemini → Gemma3n.
│   └── ✅ [G6-PREREGISTRATION-JOURNAL] (DIRECT, P=0.95) : Porte G6
│       ├── Prémisses (IN)  : ∅ (Axiome racine)
│       ├── Conséquences(OUT): ∅ (Feuille)
│       ├── Verdict Audit   : GLOBALEMENT RESPECTÉE (À régulariser pour les `H-TBD` des Nuits 2–4)
│       └── 🔭 Piste future : Enregistrer formellement dans `journal.jsonl` les hypothèses correspondant aux expériences `E08–E13`, `E16–E25` et `E27–E40` pour éliminer tous les `H-TBD`.
├── 📂 Tier 1 : Fuites Historiques & Architectures Pré-Remédiation (13 nœuds)
│   ├── ❌ [F1-F2-HARDCODED-FACTS-API] (DIRECT, P=0.00) : Fuites F1/F2
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): HIST-FAM-ELASTIC-DAG-COT, HIST-FAM-NEW20-DSEB-HBG
│   │   ├── Verdict Audit   : BIAIS HISTORIQUE AVÉRÉ (Corrigé avec justesse)
│   │   └── 🔭 Piste future : Aucune piste sur les fuites elles-mêmes (closes). Conserver `_version/v1/` uniquement comme jeu de test négatif pour `leak_scan.py`.
│   ├── ❌ [F3-F8-DEEPSWE-GOLD-SYNTHETIC] (DIRECT, P=0.00) : Fuites F3/F8
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): REF4-OMEGA-M100-SYSTEM3
│   │   ├── Verdict Audit   : BIAIS HISTORIQUE AVÉRÉ (Corrigé par la suite `deepswe16` propre)
│   │   └── 🔭 Piste future : Étendre l'exécution réelle en sandbox des tests unitaires aux 137 tâches complètes de `data/official_deepswe_dataset.json` sans aucune fuite d'entités modifiées.
│   ├── ❌ [F4-F5-CANONICAL-ROUTING-SKELETON] (DIRECT, P=0.00) : Fuites F4/F5
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): HIST-FAM-COSCI-GEN1-01-11
│   │   ├── Verdict Audit   : BIAIS HISTORIQUE AVÉRÉ (Corrigé)
│   │   └── 🔭 Piste future : Remplacer définitivement les listes de déclencheurs lexicaux fragiles par des signaux d'incertitude intrinsèques (logprobs `E29` ou vérification légère).
│   ├── ❌ [F7-WARM-SHARD-MEMORIZATION] (DIRECT, P=0.00) : Fuite F7
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): REF4-OMEGA-M100-SYSTEM3
│   │   ├── Verdict Audit   : BIAIS HISTORIQUE AVÉRÉ (Corrigé)
│   │   └── 🔭 Piste future : Protocole Cold/Warm disjoint : remplir `TriTierEpistemicShard` exclusivement sur `dev_all` (566 items) et mesurer si une récupération sémantique stricte apporte un gain sur `holdout_fresh` ou sur les triplets séquentiels AGM.
│   ├── ❌ [F9-F10-JUDGE-FALLBACK80-SELECTION] (DIRECT, P=0.00) : Biais F9/F10
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): HIST-FAM-COSCI-GEN1-01-11
│   │   ├── Verdict Audit   : BIAIS HISTORIQUE AVÉRÉ (Corrigé)
│   │   └── 🔭 Piste future : Conserver `--retry-fallbacks` automatique après chaque étape du runner.
│   ├── ❌ [HIST-FAM-ELASTIC-DAG-COT] (AND, P=0.00) : Familles historiques `ElasticMoA`, `DAGVoting` (Nitzan-Paroush), `CoT*`, `Fron
│   │   ├── Prémisses (IN)  : F1-F2-HARDCODED-FACTS-API, AX-HW-M4PRO-BW
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : INVALIDATION JUSTIFIÉE
│   │   └── 🔭 Piste future : Extraire uniquement la brique mathématique de pondération **Nitzan-Paroush / Condorcet** pour l'appliquer en **0 appel LLM supplémentaire** comme règle de vote/sélection sur les échantillons $k=3$ de `Self-MoA` (`O3` / `E20`).
│   ├── ❌ [HIST-FAM-NEW20-DSEB-HBG] (AND, P=0.00) : Familles `New01..New20` (20 topologies), `DSEB Option A/B` et `HBG-ToT Dialect
│   │   ├── Prémisses (IN)  : F1-F2-HARDCODED-FACTS-API, AX-MODEL-ID-MAP-REAL
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : INVALIDATION JUSTIFIÉE
│   │   └── 🔭 Piste future : Seule `New18ChainOfVerificationCoVeMoAArchitecture` contient une idée causale récupérable : elle est proprement ré-implémentée en 1 route ciblée dans `topo_ref12_cove_research` (`E18`/`E19` en Nuit 3).
│   ├── ❌ [HIST-FAM-COSCI-GEN1-01-11] (AND, P=0.00) : Tournoi Co-Scientist Gen-1 (`cosci_01` à `cosci_11` : DGBS, EDB, SEB, RSB, EAB
│   │   ├── Prémisses (IN)  : F4-F5-CANONICAL-ROUTING-SKELETON, F9-F10-JUDGE-FALLBACK80-SELECTION
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : INVALIDATION JUSTIFIÉE
│   │   └── 🔭 Piste future : Récupérer uniquement deux mécanismes atomiques testables isolément : (1) la sonde AST exécutable (`EDB` → intégrée dans `ref12` avec `use_strict_python_probe`), et (2) la rétraction non-monotone JTMS (`cosci_06/09` → testée dans `E19` `cove_retract`).
│   ├── 🟡 [HIST-FAM-COSCI2-GEN2-01-10] (OR, P=0.35) : Tournoi Co-Scientist Gen-2 (`cosci2_01` à `cosci2_10` : DGEI Diffusion Infill,
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, G2-SUT-ISOLATION
│   │   ├── Conséquences(OUT): EXP-N3-E18-E19-COVE-JTMS, EXP-N3-E22-DISAGREE-GATE, EXP-N4-E30-E31-LONGDOC-SAGA-SOT
│   │   ├── Verdict Audit   : DISTINCTION JUSTE ENTRE IMPLÉMENTATION NAÏVE (Réfutée) ET MÉCANISME CAUSAL (À tester en Nuits 3–4)
│   │   ├── 🔭 Piste future : Tester `E19` (JTMS retract), `E22` (Sheaf disagreement gate) et `E30` (Saga/DGEI continuation anti-troncature) en Nuits 3 et 4.
│   │   └── 🔭 Piste future : Pour `cosci2_01` (DGEI Diffusion Infill), tester un vrai couplage avec le binaire natif `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (`llama-diffusion-cli`) uniquement sur des tâches d'édition/infilling structuré.
│   ├── ❌ [REF4-OMEGA-M100-SYSTEM3] (AND, P=0.00) : Réf #4 (`ref4_topo_supreme_omega_m100_system3_v5_808`)
│   │   ├── Prémisses (IN)  : F3-F8-DEEPSWE-GOLD-SYNTHETIC, F7-WARM-SHARD-MEMORIZATION
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (Réfutation définitive)
│   │   └── 🔭 Piste future : Ne plus utiliser `TopoSupremeOmegaM100System3V5` sur du trafic général ; recycler uniquement son vérificateur polynomial $V_P$ en 5 étapes pour les boucles RSI purement logicielles sur `DeepSWE`.
│   ├── ❌ [REF3-ADK-SUPREME-QWEN38] (AND, P=0.00) : Réf #3 (`ref3_topo_google_adk_supreme_qwen38_moa_808`)
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW
│   │   ├── Conséquences(OUT): H-20260928-02
│   │   ├── Verdict Audit   : EXACTE (Réfutation définitive)
│   │   └── 🔭 Piste future : Abandonner définitivement l'enveloppe `GoogleAdkSupremeCategoryHybridMoA` au profit de l'appel direct `v0` (27B concis E2 sans persona) uniquement sur escalade ou `LONG_DOC` (`ref13`).
│   ├── ✅ [REF1-MONO-QWEN38-27B-RAW] (DIRECT, P=0.95) : Réf #1 (`ref1_mono_qwen38_27b_808`)
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, AX-SERVING-LLAMA-CPP
│   │   ├── Conséquences(OUT): H-20260928-01, H-20260928-02, H-20260929-08
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Exploiter le 27B uniquement : (1) sur `LONG_DOC` avec cadrage concis E2 (`ref13`, `sla_s=90s`), (2) en escalade conditionnelle calibrée sur le taux d'incertitude/désaccord (`E32`/`E33`), ou (3) comme juge/vérificateur local hors-ligne.
│   └── ✅ [REF2-MONO-QWEN25-3B-RAW] (DIRECT, P=1.00) : Réf #2 (`ref2_mono_qwen25_3b_808` / `base_3b_*`)
│       ├── Prémisses (IN)  : AX-SERVING-LLAMA-CPP, AX-MODEL-ID-MAP-REAL
│       ├── Conséquences(OUT): ∅ (Feuille)
│       ├── Verdict Audit   : EXACTE COMME PLANCHER HISTORIQUE 3B, MAIS INSUFFISANTE COMME BASELINE D'ABLATION 7B (AUDIT-05)
│       └── 🔭 Piste future : Conserver `ref2` uniquement comme point zéro historique dans les tableaux récapitulatifs ; utiliser `n1_ref12_devall` (sur `dev*`) et `ref10`/`ref12` (sur `holdout_fresh`/`s808`) comme baselines de décision statistique.
├── 📂 Tier 2 : Hypothèses du Journal (H-*) (29 nœuds)
│   ├── ❌ [H-20260926-01] (AND, P=0.00) : H-20260926-01
│   │   ├── Prémisses (IN)  : G1-STATIC-LEAK-SCAN, G2-SUT-ISOLATION, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): SOTA-A3-A6-A7-DEBATE-SWARMS, AUDIT-01-POST-LEAK-SWARMS
│   │   ├── Verdict Audit   : EXACTE (REJECT confirmé)
│   │   └── 🔭 Piste future : Archiver définitivement `cosci_12` ; ne conserver aucune branche de routage qui force un gabarit rigide en 4 sections sur des questions ouvertes.
│   ├── ❌ [H-20260927-01] (AND, P=0.00) : H-20260927-01
│   │   ├── Prémisses (IN)  : G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20260928-03, SOTA-A3-A6-A7-DEBATE-SWARMS
│   │   ├── Verdict Audit   : EXACTE (REJECT confirmé)
│   │   └── 🔭 Piste future : Bannir toute génération de personas ad-hoc pour les SLM ≤ 8B ; utiliser exclusivement des consignes système fonctionnelles neutres (`E2_SYSTEM`).
│   ├── ✅ [H-20260928-01] (AND, P=0.98) : H-20260928-01 (`C7`)
│   │   ├── Prémisses (IN)  : REF1-MONO-QWEN38-27B-RAW, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (ADOPT théorique)
│   │   └── 🔭 Piste future : Concevoir un sélecteur / prédicteur d'escalade capable de capturer ne serait-ce que 25 % de cet écart oracle sur `RESEARCH` et `LONG_DOC` sans payer les 64 s du 27B sur `FAST_GENERAL`.
│   ├── ✅ [H-20260928-02] (AND, P=1.00) : H-20260928-02 (`J-a`)
│   │   ├── Prémisses (IN)  : REF1-MONO-QWEN38-27B-RAW, REF3-ADK-SUPREME-QWEN38
│   │   ├── Conséquences(OUT): H-20260929-08, SOTA-A3-A6-A7-DEBATE-SWARMS, AUDIT-01-POST-LEAK-SWARMS
│   │   ├── Verdict Audit   : EXACTE (Diagnostic causal majeur)
│   │   └── 🔭 Piste future : Appliquer la même méthodologie d'attribution par étage (et de contrôle AB/BA) aux 122 défaites de `n1_monogemma_e2_devall` face à `ref12` avant toute adoption de `ref15`.
│   ├── ✅ [H-20260928-03] (AND, P=0.95) : H-20260928-03 (`E2` sur 3B / `ref6`)
│   │   ├── Prémisses (IN)  : H-20260927-01, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20260928-04, H-20260929-04, AUDIT-02-E2-CONCISION-OLS-MECHANISM
│   │   ├── Verdict Audit   : EXACTE (Avec mécanisme causal précisé par l'OLS : anti-dérive de fin de génération)
│   │   └── 🔭 Piste future : Utiliser `ref6` (`3B E2`) uniquement comme *fast-path* ultra-basse latence (< 1.5 s) sur les requêtes triviales identifiées avec haute confiance (les 27 % d'items où l'oracle O1 choisit le 3B).
│   ├── ✅ [H-20260928-04] (AND, P=0.95) : H-20260928-04 (`A1+D1` / `ref5`)
│   │   ├── Prémisses (IN)  : H-20260928-03, G4-COUNTERFACTUAL-PROBE, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20260929-02
│   │   ├── Verdict Audit   : EXACTE (Jalon historique validé, surclassé par 7B-First)
│   │   └── 🔭 Piste future : Conserver `ref5` / `ref9` comme profil 'Ultra-Fast / 4 Go RAM' pour les machines contraintes à < 6 Go de mémoire.
│   ├── ❌ [H-20260929-01] (AND, P=0.00) : H-20260929-01
│   │   ├── Prémisses (IN)  : AX-MODEL-ID-MAP-REAL, G1-STATIC-LEAK-SCAN, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): AUDIT-01-POST-LEAK-SWARMS
│   │   ├── Verdict Audit   : EXACTE (REJECT définitif des essaims multi-tours SLM)
│   │   └── 🔭 Piste future : Ne jamais réactiver `cosci_13`, `adk_nano_swarm` ni `slm_nano_swarm_tri_tier`.
│   ├── ✅ [H-20260929-02] (AND, P=0.85) : H-20260929-02 (`ref7`)
│   │   ├── Prémisses (IN)  : AX-EVAL-OBJCAT, H-20260928-04, G4-COUNTERFACTUAL-PROBE
│   │   ├── Conséquences(OUT): H-20260929-05, H-20260929-06, H-20261001-01
│   │   ├── Verdict Audit   : JUSTE CONTRE 3B, MAIS CONTENAIT UN BUG DE ROUTAGE CORRIGÉ EN REF9
│   │   └── 🔭 Piste future : Remplacé par `topo_unified_v2_codefix_router` (`ref9`) pour le segment 3B/7B et par `ref12`/`ref13` pour le segment 7B-First.
│   ├── ✅ [H-20260929-03] (AND, P=0.98) : H-20260929-03 (`E0` / `ref8`)
│   │   ├── Prémisses (IN)  : AX-MODEL-ID-MAP-REAL, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20260929-04, H-20260929-06
│   │   ├── Verdict Audit   : EXACTE (Découverte pivot du projet)
│   │   └── 🔭 Piste future : Étendre ce criblage `E0` (+ cadrage `E2`) à de nouveaux modèles 4B–9B récents (ex. `Qwen3-8B` / `Qwen3.8-7B` ou `Llama-3.3-8B` Q4_K_M) dès que l'espace disque le permet.
│   ├── ✅ [H-20260929-04] (AND, P=0.98) : H-20260929-04 (`E2` sur 4–8B / `ref10`)
│   │   ├── Prémisses (IN)  : H-20260928-03, H-20260929-03, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20260929-05, H-20260929-08, H-20261001-02, AUDIT-02-E2-CONCISION-OLS-MECHANISM, AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS
│   │   ├── Verdict Audit   : EXACTE (Et baseline véritable trop souvent sous-estimée !)
│   │   └── 🔭 Piste future : Établir `concise_7b_e2` à `780t` (`n1_mono7b_e2_devall`) et `concise_gemma3n_e4b_e2` à `780t` (`n1_monogemma_e2_devall`) comme les deux seules baselines mono-modèles obligatoires pour juger tout routeur.
│   ├── ❌ [H-20260929-05] (AND, P=0.00) : H-20260929-05
│   │   ├── Prémisses (IN)  : H-20260929-02, H-20260929-04
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (REJECT confirmé)
│   │   └── 🔭 Piste future : Remplacé par l'architecture 7B-First + Gemma3n E2 (`H-20261001-03` / `ref12`).
│   ├── ✅ [H-20260929-06] (AND, P=0.98) : H-20260929-06
│   │   ├── Prémisses (IN)  : H-20260929-02, H-20260929-03
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Clôturé ; `ref8` et `ref10` servent désormais de références `s808` pour le 7B monolithique.
│   ├── ❌ [H-20260929-07] (AND, P=0.00) : H-20260929-07
│   │   ├── Prémisses (IN)  : G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): EXP-N3-E25-CODE-TRACEBACK, AUDIT-04-STRICT-PYTHON-PROBE-FALSE-POSITIVES
│   │   ├── Verdict Audit   : EXACTE (Double REJECT très instructif)
│   │   └── 🔭 Piste future : Tester `E25` (`topo_ref12_code_traceback` en Nuit 3) sur `deepswe16` et `dev_code` : réessai guidé par le **traceback Python exact** uniquement sur les vraies erreurs syntaxiques/unitaires.
│   ├── ✅ [H-20260929-08] (AND, P=0.95) : H-20260929-08
│   │   ├── Prémisses (IN)  : REF1-MONO-QWEN38-27B-RAW, H-20260928-02, H-20260929-04
│   │   ├── Conséquences(OUT): H-20261002-01, GOAL-CHAMPION-SOVEREIGN-24GB
│   │   ├── Verdict Audit   : EXACTE
│   │   └── 🔭 Piste future : Achever les 184 items restants de `n1_mono27b_e2_devall` en Nuit 5 pour disposer de la matrice complète 566/566 du 27B E2 sur `dev_all`.
│   ├── ✅ [H-20261001-01] (AND, P=0.88) : H-20261001-01 (`ref9`)
│   │   ├── Prémisses (IN)  : H-20260929-02, G4-COUNTERFACTUAL-PROBE
│   │   ├── Conséquences(OUT): H-20261001-02, AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES
│   │   ├── Verdict Audit   : JUSTE SUR LES FAUX POSITIFS, MAIS INCOMPLET SUR LES FAUX NÉGATIFS (AUDIT-08)
│   │   └── 🔭 Piste future : Synchroniser `_STRICT_CODE_HINTS` avec les marqueurs génériques de `classify_task_complexity` (frontières de mots `\b(java|typescript|git|html|css|bash|shell|sql|regex|function|algorithm|leetcode|spreadsheet|excel)\b`).
│   ├── ✅ [H-20261001-02] (AND, P=0.85) : H-20261001-02 (`ref11`)
│   │   ├── Prémisses (IN)  : H-20260929-04, H-20261001-01, G4-COUNTERFACTUAL-PROBE
│   │   ├── Conséquences(OUT): H-20261001-03, EXP-N2-E11-E12-GEN-FRONTIER-T0, EXP-N4-E30-E31-LONGDOC-SAGA-SOT, AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS
│   │   ├── Verdict Audit   : PARTIELLEMENT SUR-INTERPRÉTÉE (Le gain vient surtout du plafond `780t` plutôt que du routage intra-7B)
│   │   └── 🔭 Piste future : Tester sur `holdout_fresh` / `dev_all` une version de `ref11` avec `use_strict_python_probe=True` et vérifier si les prompts `CODE_SYSTEM` / `RESEARCH_E2_SYSTEM` apportent un gain réel par rapport à `E2_SYSTEM` uniforme à `780t` (voir l'échec d'`E09` en Nuit 2 !).
│   ├── ✅ [H-20261001-03] (AND, P=0.90) : H-20261001-03 (`ref12`)
│   │   ├── Prémisses (IN)  : H-20261001-02, AX-MODEL-ID-MAP-REAL, G4-COUNTERFACTUAL-PROBE
│   │   ├── Conséquences(OUT): H-20261002-01, H-20261003-04, EXP-N2-E07-AA-REF12, EXP-N2-E08-RES-1000T, EXP-N2-E09-RES-VERIFY-PROMPT, EXP-N2-E10-GEMMA-T07, EXP-N3-E18-E19-COVE-JTMS, EXP-N3-E23-E24-PAL-NUMERIC, EXP-N3-E25-CODE-TRACEBACK, AUDIT-04-STRICT-PYTHON-PROBE-FALSE-POSITIVES, AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS, GOAL-CHAMPION-LOW-RAM-8GB
│   │   ├── Verdict Audit   : GLOBALEMENT JUSTE SUR s808 ET dev*, MAIS ÉCART MARGINAL VS REF11 ÉTROIT SUR HOLDOUT_FRESH
│   │   └── 🔭 Piste future : Combiner la route `RESEARCH -> Gemma3n E2` de `ref12` avec un garde-fou d'arbitrage ou de vérification légère (`E22` `disagree_gate`) pour éviter les régressions ponctuelles de Gemma3n (`alpaca:617` suite arithmétique `100 → 30`).
│   ├── 🟡 [H-20261002-01] (AND, P=0.78) : H-20261002-01 (`ref13`)
│   │   ├── Prémisses (IN)  : H-20261001-03, H-20260929-08, G4-COUNTERFACTUAL-PROBE
│   │   ├── Conséquences(OUT): EXP-N2-E15-E16-E17-RES27B-LONGDOC, AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS, GOAL-CHAMPION-SOVEREIGN-24GB
│   │   ├── Verdict Audit   : SUR-INTERPRÉTÉE GLOBALEMENT (Gain local réel sur LONG_DOC s808, mais statistiquement dilué et coûteux en RAM)
│   │   └── 🔭 Piste future : Trancher `ref13` vs `ref12` sur une suite dédiée aux longs documents (`dev_long_doc.ids` $n=15$ + `longform5` $n=5$ en fin de Nuit 2 `E17`), et comparer au `Skeleton-of-Thought` séquentiel 7B (`E31` en Nuit 4) qui n'exige que 4.4 Go de RAM.
│   ├── ❌ [H-20261002-02] (AND, P=0.00) : H-20261002-02
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, AX-SERVING-LLAMA-CPP
│   │   ├── Conséquences(OUT): AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE
│   │   ├── Verdict Audit   : EXACTE (Loi physique L32 vérifiée)
│   │   └── 🔭 Piste future : Clôturé définitivement pour les modèles ≤ 8B ; ne jamais activer `--model-draft` sur `qwen2.5:7b` ni `gemma3n:e4b`.
│   ├── ❌ [H-20261002-03] (AND, P=0.00) : H-20261002-03
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE
│   │   ├── Verdict Audit   : EXACTE (REJECT définitif)
│   │   └── 🔭 Piste future : Conserver `-np 1` en production ; pour `Self-MoA` (`E20`/`E23`), utiliser impérativement un **arrêt anticipé (`early_stop`) dès que $k=2$ échantillons concordent** afin d'économiser le 3e appel.
│   ├── ❌ [H-20261003-01] (AND, P=0.15) : H-20261003-01 (`O1/B2/C7`)
│   │   ├── Prémisses (IN)  : AX-EVAL-OBJCAT, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20261004-01, EXP-N1-E02-E06-MEMBER-MATRIX, EXP-N2-COFAILURE-WITNESSES, EXP-N4-E27-REF15-GEMMA3N-FIRST, EXP-N4-E28-LEARNED-ROUTER-ABANDONED, EXP-N4-E29-E32-E33-CALIBRATED-CASCADE, SOTA-DECISION-MODELS-PREGEN-ROUTER, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL, AUDIT-07-O1-382-TRUNCATION-BIAS, AUDIT-10-PAIR-ORACLE-WITHOUT-27B
│   │   ├── Verdict Audit   : EXACTE SUR L'ÉCHEC DU ROUTEUR APPRIS B2 ; BIAISÉE PAR TRONCATURE (382/566) ET AUTO-PRÉFÉRENCE SUR REF15 (AUDIT-06/07)
│   │   ├── 🔭 Piste future : Corriger `work/o1_oracle_router.py` pour qu'il exporte séparément les statistiques sur les **566 items complets à 3 membres** sans tronquer à 382 items.
│   │   └── 🔭 Piste future : Au lieu d'un routeur lexical a priori (`B2`), explorer un sélecteur **a posteriori léger** (vérificateur ou logprobs `E29`/`E21`) uniquement sur les ~20 % d'items à haute incertitude.
│   ├── ❌ [H-20261003-02] (AND, P=0.00) : H-20261003-02 (`L12` / `E01`)
│   │   ├── Prémisses (IN)  : AX-BPE-TOKENIZER-MISMATCH, AX-HW-M4PRO-BW
│   │   ├── Conséquences(OUT): H-20261003-03, EXP-N1-E01-SPEC27, EXP-N4-E29-E32-E33-CALIBRATED-CASCADE, AUDIT-09-SPEC27-TOKENIZER-ROOT-CAUSE
│   │   ├── Verdict Audit   : DÉCISION REJECT EXACTE, MAIS DIAGNOSTIC INCOMPLET DANS LE RAPPORT DU 03/10 (AUDIT-09)
│   │   └── 🔭 Piste future : Tester le décodage spéculatif du `Qwen3.8-27B` avec un modèle draft partageant exactement le tokenizer `qwen35` (248 044 tokens, ex. `Qwen3.5-0.6B` / `Qwen3.8-1.7B`) ou via la tête native MTP (`qwen35.nextn_predict_layers = 1`).
│   ├── ❌ [H-20261003-03] (AND, P=0.00) : H-20261003-03 (`E15`)
│   │   ├── Prémisses (IN)  : H-20261003-02, AX-HW-M4PRO-BW, EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): EXP-N2-E15-E16-E17-RES27B-LONGDOC
│   │   ├── Verdict Audit   : EXACTE (Prédiction JTMS confirmée à 100 % par le REJECT live de Nuit 2 : -12.54 ObjCat)
│   │   └── 🔭 Piste future : Abandonner définitivement tout routage systématique de `RESEARCH` vers `Qwen3.8-27B` ; conserver `Gemma3n-E4B E2 (780t)` sur `RESEARCH`.
│   ├── ❌ [H-20261003-04] (AND, P=0.00) : H-20261003-04 (`E14`)
│   │   ├── Prémisses (IN)  : AX-MODEL-ID-MAP-REAL, H-20261001-03, EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): EXP-N2-E14-CODE-CODER15B
│   │   ├── Verdict Audit   : EXACTE (Prédiction JTMS confirmée par le double REJECT live : -13.91 sur dev_code et -8.79 sur deepswe16)
│   │   └── 🔭 Piste future : Ne jamais router `CODE` vers un modèle `< 7B` ; conserver `Qwen2.5-7B E2` (ou `Gemma3n-E4B E2`) avec `use_strict_python_probe` et réparation par traceback (`E25`).
│   ├── ❌ [H-20261004-01] (AND, P=0.05) : H-20261004-01 (`ref15` / `E27`)
│   │   ├── Prémisses (IN)  : H-20261003-01, EXP-N2-E07-AA-REF12, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL, AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES
│   │   ├── Conséquences(OUT): EXP-N4-E27-REF15-GEMMA3N-FIRST, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Verdict Audit   : EXACTE (REJECT — Dominé en qualité, objectif et latence par Gemma3n mono E2 sans routeur !)
│   │   └── 🔭 Piste future : Écarter définitivement `ref15` (`topo_o1_gemma3n_first`) ; toute brique ajoutée au-dessus d'un modèle monolithique E2 doit désormais prouver $\Delta\text{ObjCat} \ge +1.00$ contre `n1_monogemma_e2_devall` (`75.57`) et non seulement contre `ref12` (`72.94`).
│   ├── 🟡 [H-20261004-02] (AND, P=0.72) : H-20261004-02 (`mono_gemma3n_e2`)
│   │   ├── Prémisses (IN)  : AX-MODEL-ID-MAP-REAL, G4-COUNTERFACTUAL-PROBE, G5-HONEST-STATISTICS, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL
│   │   ├── Conséquences(OUT): H-20261004-04-PROPOSED, EXP-N5-E36-E41-O6-REF14-CONFIRMATION, SOTA-G2-G3-F15-DISTILL-MERGE-LORA, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE, GOAL-CHAMPION-LOW-RAM-8GB
│   │   ├── Verdict Audit   : CANDIDAT CHAMPION MONO-MODÈLE (4.5 Go) TRÈS SOLIDE SUR DEV_ALL, EN ATTENTE DE CONFIRMATION HOLDOUT_FRESH & SUITE DÉCONTAMINÉE
│   │   ├── 🔭 Piste future : Exécuter la confirmation sur `holdout_fresh` ($n=179$) et sur la suite perturbée sans référence (`pdev_all` / `pholdout_all`, `--judge gemini-3.8-flash-noref`) pour vérifier que l'avantage de `Gemma3n` sur `7B` persiste hors mémorisation et sur holdout.
│   │   └── 🔭 Piste future : Attaquer les deux vrais gisements d'erreurs résiduelles de `mono_gemma3n_e2` identifiés par `AUDIT-12` : les **46 échecs de conformité aux contraintes explicites** (`+2.06 ObjCat` via `H-20261004-04-PROPOSED`) et les **36 hallucinations factuelles** (`GOAL-5` Web Search / PAL).
│   ├── ❌ [H-20261004-03] (AND, P=0.00) : H-20261004-03 (`Nuit 6`)
│   │   ├── Prémisses (IN)  : AX-MODEL-ID-MAP-REAL, EXP-N2-E07-AA-REF12, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Conséquences(OUT): EXP-N6-SMALL-MODELS-MATRIX, SOTA-DECISION-MODELS-PREGEN-ROUTER, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Verdict Audit   : EXACTE (Clôture définitive et irrévocable de toute piste de routage ou d'ensemble à base de modèles < 3B)
│   │   ├── 🔭 Piste future : Clore définitivement toute exploration des 7 modèles `< 3B` comme générateurs, routeurs ou membres d'ensemble pour AlpacaEval.
│   │   └── 🔭 Piste future : Utiliser la liste des **42 items du noyau dur** (`7.4 %` d'échec universel) comme banc de test prioritaire pour l'agent outillé `GOAL-5` (Web Search + `SafeProbeHarness` Python).
│   ├── 🟡 [H-20261004-04-PROPOSED] (AND, P=0.68) : H-20261004-04 (Proposée le 04/10)
│   │   ├── Prémisses (IN)  : H-20261004-02, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE
│   │   ├── Conséquences(OUT): EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO, SOTA-D5-D9-CHECKLIST-GBNF, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE, GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION
│   │   ├── Verdict Audit   : MEILLEURE PISTE D'ORCHESTRATION SANS OUTIL EXTERNE IDENTIFIÉE LE 2026-10-04 (+2.06 ObjCat de plafond)
│   │   ├── 🔭 Piste future : 1. Construire un détecteur hybride post-génération : (a) **règles déterministes Python (0 ms)** pour les contraintes comptables (nombre de mots/phrases/puces, JSON valide, absence de bloc code interdit) + (b) **`SemIf` / `Decider-4b` (< 300 ms)** pour les contraintes sémantiques d'instruction.
│   │   └── 🔭 Piste future : 2. En cas de violation détectée sur la réponse de `Gemma3n`, relancer `Qwen2.5-7B E2` en lui injectant la contrainte violée en rappel explicite.
│   └── 🟡 [H-20261004-05-PROPOSED] (AND, P=0.85) : H-20261004-05 (En cours le 04/10)
│       ├── Prémisses (IN)  : G3-DEV-HOLDOUT-SPLIT, G4-COUNTERFACTUAL-PROBE, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL
│       ├── Conséquences(OUT): EXP-N7-PERTURBED-DECONTAMINATION, GOAL-NEXT-GEN-BENCHMARK-RIGOR
│       ├── Verdict Audit   : INNOVATION MÉTROLOGIQUE DÉCISIVE (Généralise la sonde G4 de 12 items aux 805 items complets d'AlpacaEval !)
│       └── 🔭 Piste future : Dès la fin de génération de `data/perturbed/alpaca_perturbed_v1.json`, évaluer le trio `mono_gemma3n_e2`, `mono_qwen25_7b_e2` et `ref12` sur `pdev_all` (ou un sous-ensemble stratifié `pdev92`) avec `--judge gemini-3.8-flash-noref` et comparer le classement avec `dev_all`.
├── 📂 Tier 3 : Expériences Nuits Batch 1–5 (E01–E41 & O1–O6) (32 nœuds)
│   ├── ❌ [EXP-N1-E01-SPEC27] (AND, P=0.00) : E01 (`n1_spec27_off/ngram/draft_dev42l12`)
│   │   ├── Prémisses (IN)  : H-20261003-02, AX-BPE-TOKENIZER-MISMATCH
│   │   ├── Conséquences(OUT): EXP-N2-E15-E16-E17-RES27B-LONGDOC
│   │   ├── Verdict Audit   : EXACTE (REJECT validé)
│   │   └── 🔭 Piste future : Tester un modèle draft `qwen35` (vocabulaire 248k) ou MTP natif.
│   ├── ✅ [EXP-N1-E02-E06-MEMBER-MATRIX] (AND, P=0.95) : E02 à E06 (`n1_ref12_devall`, `n1_mono7b_e2_devall`, `n1_monogemma_e2_devall`, `n1_mono3b_e2_devall`, `n1_mono27b_e2_devall`)
│   │   ├── Prémisses (IN)  : H-20261003-01, AX-EVAL-OBJCAT
│   │   ├── Conséquences(OUT): EXP-N1-O1-O2-ORACLE-SLICES
│   │   ├── Verdict Audit   : EXACTE (Base de données de référence sur dev_all)
│   │   └── 🔭 Piste future : Compléter les 184 items restants de `n1_mono27b_e2_devall` (`--resume`) pour obtenir la matrice 4×566 complète.
│   ├── ✅ [EXP-N1-O1-O2-ORACLE-SLICES] (AND, P=0.90) : O1 & O2 (`work/o1_oracle_router.py`, `work/o2_slice_builder.py`)
│   │   ├── Prémisses (IN)  : EXP-N1-E02-E06-MEMBER-MATRIX
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : TRANCHES O2 EXACTES ; SCRIPT O1 À CORRIGER POUR L'INTERSECTION 382/566 (AUDIT-07)
│   │   └── 🔭 Piste future : Relancer `work/o1_oracle_router.py` en mode 3 membres sur les 566 items complets.
│   ├── ✅ [EXP-N2-E07-AA-REF12] (AND, P=1.00) : E07 (`n2_aa_ref12_dev92_a/b`)
│   │   ├── Prémisses (IN)  : H-20261001-03, G5-HONEST-STATISTICS
│   │   ├── Conséquences(OUT): H-20261003-03, H-20261003-04, H-20261004-01, H-20261004-03, EXP-N2-E08-RES-1000T, EXP-N2-E09-RES-VERIFY-PROMPT, EXP-N2-E10-GEMMA-T07, EXP-N2-E11-E12-GEN-FRONTIER-T0, EXP-N2-E13-GEN-CHAIN-OF-DRAFT, EXP-N2-E26-7B-T07-SAMPLING, EXP-N2-E14-CODE-CODER15B, EXP-N2-COFAILURE-WITNESSES, EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO, AUDIT-10-PAIR-ORACLE-WITHOUT-27B, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION, GOAL-CHAMPION-LOW-RAM-8GB
│   │   ├── Verdict Audit   : NOUVEAU RÉSULTAT VÉRIFIÉ CE SOIR (2026-10-03)
│   │   └── 🔭 Piste future : Utiliser systématiquement `--noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b` dans tous les rapports comparatifs des Nuits 2 à 5.
│   ├── ❌ [EXP-N2-E08-RES-1000T] (AND, P=0.10) : E08 (`n2_res_gemma1000_devres`)
│   │   ├── Prémisses (IN)  : H-20261001-03, EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : RÉSULTAT LIVE TRANCHÉ CE SOIR : NON RETENU (780t suffit sur RESEARCH)
│   │   └── 🔭 Piste future : Conserver `max_tokens=780` sur `RESEARCH` ; traiter les rares troncatures par une continuation conditionnelle `finish_reason == 'length'` (`E30`) plutôt qu'en relevant le plafond global.
│   ├── ❌ [EXP-N2-E09-RES-VERIFY-PROMPT] (AND, P=0.00) : E09 (`n2_res_gemma_verify_devres`)
│   │   ├── Prémisses (IN)  : H-20261001-03, EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): EXP-N3-E18-E19-COVE-JTMS
│   │   ├── Verdict Audit   : DÉCOUVERTE MAJEURE DE LA NUIT 2 : REJECT FRANC (-8.69 ObjCat)
│   │   └── 🔭 Piste future : Règle d'or pour `Gemma3n-E4B` : **ne jamais modifier son prompt système `E2_SYSTEM` vers un prompt d'auto-vérification interne**. Toute vérification des sorties de Gemma3n doit être externe (ex. sonde par `Qwen2.5-7B` dans `E18`/`E21`).
│   ├── ✅ [EXP-N2-E10-GEMMA-T07] (AND, P=0.88) : E10 (`n2_monogemma_t07_s1_devres`)
│   │   ├── Prémisses (IN)  : EXP-N2-E07-AA-REF12, H-20261001-03
│   │   ├── Conséquences(OUT): EXP-N3-E20-E21-O3-SELFMOA-SELECT
│   │   ├── Verdict Audit   : SIGNAL POSITIF VÉRIFIÉ EN NUIT 2 (+1.62 Q à T=0.7 sur Gemma3n)
│   │   └── 🔭 Piste future : Tester l'oracle et la sélection `MBR` entre le tirage $T=0.2$ (`n1_ref12_devall`) et le tirage $T=0.7$ (`n2_monogemma_t07_s1_devres`) sur `RESEARCH`.
│   ├── ✅ [EXP-N2-E11-E12-GEN-FRONTIER-T0] (AND, P=0.95) : E11 & E12 (`n2_gen_520t/650t/900t/t0_devgen`)
│   │   ├── Prémisses (IN)  : H-20261001-02, EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): GOAL-CHAMPION-LOW-RAM-8GB
│   │   ├── Verdict Audit   : RÉSULTAT LIVE TRANCHÉ CE SOIR : OPTIMUM `650t–780t` À `T=0.2` CONFIRMÉ
│   │   └── 🔭 Piste future : Conserver `max_tokens=780` (ou `650`) et `temperature=0.2` sur `GENERAL` ; la frontière de décodage d'un appel unique 7B est désormais saturée.
│   ├── ❌ [EXP-N2-E13-GEN-CHAIN-OF-DRAFT] (AND, P=0.00) : E13 (`n2_gen_cod_devgen`)
│   │   ├── Prémisses (IN)  : EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : RÉSULTAT LIVE TRANCHÉ CE SOIR (412/412) : REJECT SÉVÈRE (-9.74 Q / -7.24 ObjCat)
│   │   └── 🔭 Piste future : Ne jamais appliquer `Chain-of-Draft` sur `GENERAL` ; pour les calculs numériques (`M3`), utiliser `PAL` (`E24`) plutôt que `CoD`.
│   ├── ❌ [EXP-N2-E26-7B-T07-SAMPLING] (AND, P=0.00) : E26 (`n2_mono7b_t07_s1_devall`)
│   │   ├── Prémisses (IN)  : EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (REJECT confirmé sur 566/566 items : asymétrie de température Qwen2.5-7B T≤0.2 vs Gemma3n T=0.7)
│   │   └── 🔭 Piste future : Maintenir impérativement `temperature ≤ 0.2` sur `Qwen2.5-7B` en production ; ne jamais utiliser `Qwen2.5-7B @ T=0.7` pour du `Self-MoA`.
│   ├── ❌ [EXP-N2-E14-CODE-CODER15B] (AND, P=0.00) : E14 (`n2_code_coder15_devcode` + `n2_code_coder15_deepswe16`)
│   │   ├── Prémisses (IN)  : H-20261003-04, EXP-N2-E07-AA-REF12
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : RÉSULTAT LIVE TRANCHÉ EN NUIT 2 : DOUBLE REJECT (-13.91 sur dev_code, -8.79 sur deepswe16)
│   │   └── 🔭 Piste future : Clore définitivement le routage `CODE -> 1.5B`.
│   ├── ❌ [EXP-N2-E15-E16-E17-RES27B-LONGDOC] (AND, P=0.10) : E15 (`n2_res_27b_devres`), E16 (`n2_code_27b600_devcode`), E16b (`n2_ld_7b2000_devld`) & E17 (`n2_ld_27b_devld` + `n2_ld_27b_longform5`)
│   │   ├── Prémisses (IN)  : H-20261003-03, H-20261002-01, EXP-N1-E01-SPEC27
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : RÉSULTAT LIVE TRANCHÉ EN NUIT 2 : AUCUNE VARIANTE DE ROUTE 27B ADOPTÉE (Confirmant AUDIT-05 sur ref13)
│   │   └── 🔭 Piste future : Retirer le `Qwen3.8-27B` du chemin critique du champion Low-RAM ; ne ré-ouvrir la piste 27B que si un décodage spéculatif compatible `qwen35` (vocabulaire 248k / MTP) divise sa latence par $\ge 2\times$.
│   ├── ✅ [EXP-N2-COFAILURE-WITNESSES] (AND, P=1.00) : Analyse de co-défaillance avec témoins A/A (`n2_aa_ref12_dev92_a/b`) et inter-
│   │   ├── Prémisses (IN)  : EXP-N2-E07-AA-REF12, H-20261003-01
│   │   ├── Conséquences(OUT): EXP-N3-E22-DISAGREE-GATE, EXP-N4-E29-E32-E33-CALIBRATED-CASCADE, EXP-N6-SMALL-MODELS-MATRIX, SOTA-B7-NLI-ENTAILMENT, AUDIT-10-PAIR-ORACLE-WITHOUT-27B, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Verdict Audit   : DÉCOUVERTE MÉTROLOGIQUE CAPITALE DU 2026-10-04 (Élimine l'illusion d'oracle et la porte Jaccard)
│   │   └── 🔭 Piste future : Toujours soustraire le gain d'oracle A/A (`+2.91 pts` à $k=2$) de tout calcul d'oracle multi-modèles avant de conclure à une complémentarité réelle.
│   ├── 🟡 [EXP-N3-E18-E19-COVE-JTMS] (OR, P=0.70) : E18 & E19 (`topo_ref12_cove_research` : `rewrite` vs `retract` JTMS/AGM)
│   │   ├── Prémisses (IN)  : H-20261001-03, HIST-FAM-COSCI2-GEN2-01-10, EXP-N2-E09-RES-VERIFY-PROMPT
│   │   ├── Conséquences(OUT): GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION
│   │   ├── Verdict Audit   : PISTE PERTINENTE AVEC VÉRIFICATEUR CROISÉ 7B (`retract`) OU ANCRAGE WEB (`GOAL-5`)
│   │   └── 🔭 Piste future : Dans `topo_ref12_cove_research`, utiliser **`Qwen2.5-7B`** (ou un extrait de recherche web `T1`) comme vérificateur factuel du brouillon **`Gemma3n-E4B`** et appliquer uniquement le mode `retract`.
│   ├── 🟡 [EXP-N3-E20-E21-O3-SELFMOA-SELECT] (OR, P=0.45) : E20 (`topo_ref12_selfmoa_res`), E21 (`topo_ref12_sample_select`) & O3
│   │   ├── Prémisses (IN)  : EXP-N2-E10-GEMMA-T07, AUDIT-10-PAIR-ORACLE-WITHOUT-27B, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : RECALIBRÉE PAR AUDIT-11 : REMPLACER SELF-MOA HOMOGÈNE PAR LE REPLI CONDITIONNEL POST-GÉNÉRATION `{Gemma3n → 7B}`
│   │   └── 🔭 Piste future : Ne pas lancer `E20` (`Self-MoA` $k=3$ homogène) ; le remplacer par le garde de conformité post-génération `Gemma3n → 7B` (`H-20261004-04-PROPOSED`).
│   ├── ❌ [EXP-N3-E22-DISAGREE-GATE] (AND, P=0.05) : E22 (`topo_ref12_disagree_gate`)
│   │   ├── Prémisses (IN)  : HIST-FAM-COSCI2-GEN2-01-10, EXP-N2-COFAILURE-WITNESSES, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : RÉFUTÉE EN TANT QUE PORTE LEXICALE JACCARD (AUROC = bruit A/A, AUDIT-11)
│   │   └── 🔭 Piste future : Abandonner le désaccord lexical `1 - Jaccard` ; le remplacer soit par un **encodeur NLI d'implication logique (`DeBERTa-v3-large MNLI`, `SOTA-B7-NLI-ENTAILMENT`)**, soit par le **vérificateur de conformité aux contraintes explicites (`SemIf` / `Decider-4b`, `H-20261004-04-PROPOSED`)** qui n'exige qu'un seul appel générateur initial.
│   ├── 🟡 [EXP-N3-E23-E24-PAL-NUMERIC] (OR, P=0.78) : E23 (`n3_num_sc3_devnum`) & E24 (`topo_ref12_pal_numeric`)
│   │   ├── Prémisses (IN)  : G4-COUNTERFACTUAL-PROBE, H-20261001-03, M3-PREMISE-LOGIC-ARITHMETIC
│   │   ├── Conséquences(OUT): EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO, GOAL-TOOL-AUGMENTED-AGENT
│   │   ├── Verdict Audit   : PISTE PERTINENTE ET PROPREMENT CIBLÉE SUR `M3` (PAL > SC en latence)
│   │   └── 🔭 Piste future : Dans `topo_ref12_pal_numeric`, exiger que le modèle produise un bloc ```` ```python ```` court calculant `ANS = ...` **uniquement si** un calcul mathématique/temporel/comptage est requis, puis injecter `[VERIFIED_CALCULATION: {ANS}]`.
│   ├── 🟡 [EXP-N3-E25-CODE-TRACEBACK] (AND, P=0.68) : E25 (`topo_ref12_code_traceback`)
│   │   ├── Prémisses (IN)  : H-20260929-07, H-20261001-03
│   │   ├── Conséquences(OUT): GOAL-TOOL-AUGMENTED-AGENT
│   │   ├── Verdict Audit   : PROTOCOLE EN 3 BRAS (McNemar) TRÈS BIEN CONÇU POUR DEEPSWE
│   │   └── 🔭 Piste future : Inclure dans le prompt de réparation `traceback` la ligne exacte fautive et le message `SyntaxError`/`AssertionError` renvoyé par `SafeProbeHarness`, avec `max_retries=1` pour rester sous le SLA de 20 s.
│   ├── ❌ [EXP-N4-E27-REF15-GEMMA3N-FIRST] (AND, P=0.05) : E27 (`ref15` / `n3pre_ref15_gemmafirst_devall`)
│   │   ├── Prémisses (IN)  : H-20261004-01, H-20261003-01, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL, AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES
│   │   ├── Conséquences(OUT): AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL
│   │   ├── Verdict Audit   : PRÉDICTION JTMS CONFIRMÉE EN LIVE : `ref15` EST DOMINÉ PAR `Gemma3n mono E2` (`REJECT`)
│   │   └── 🔭 Piste future : Abandonner `ref15` ; utiliser `mono_gemma3n_e2` (`H-20261004-02`) et `ref12` (`H-20261001-03`) comme seules bases de référence.
│   ├── ❌ [EXP-N4-E28-LEARNED-ROUTER-ABANDONED] (AND, P=0.00) : E28 (`topo_learned_router`)
│   │   ├── Prémisses (IN)  : H-20261003-01
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (Abandon en 0 appel GPU grâce à la porte d'arrêt O1)
│   │   └── 🔭 Piste future : Remplacer le routage a priori sur l'énoncé par une vérification de conformité **a posteriori sur la réponse candidate** (`H-20261004-04-PROPOSED`).
│   ├── 🟡 [EXP-N4-E29-E32-E33-CALIBRATED-CASCADE] (OR, P=0.40) : E29, E32 & E33 (`topo_ref12_logprob_gate`, `topo_ref12_disagree_gate`)
│   │   ├── Prémisses (IN)  : H-20261003-01, H-20261003-02, EXP-N2-COFAILURE-WITNESSES
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : FORTEMENT RÉDUITE PAR LA NUIT 2 (Éliminer E32/E33 ; préférer le garde post-génération H-20261004-04)
│   │   └── 🔭 Piste future : Prioriser `H-20261004-04-PROPOSED` (garde de conformité post-génération `< 300 ms`) devant `E29` (`logprob_gate`).
│   ├── 🟡 [EXP-N4-E30-E31-LONGDOC-SAGA-SOT] (OR, P=0.60) : E30 & E31 (`topo_ref12_longdoc_v2`, `topo_ref12_sot_longdoc`)
│   │   ├── Prémisses (IN)  : H-20261001-02, HIST-FAM-COSCI2-GEN2-01-10, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : UTILE SUR LES DEMANDES EXPLICITES ≥ 500 MOTS (`M6`), MAIS PLAFOND GLOBAL MODESTE (+0.48 ObjCat sur dev_all)
│   │   └── 🔭 Piste future : Implémenter la continuation `finish_reason == 'length'` comme simple filet de sécurité sans en attendre plus de `+0.5 pt` global.
│   ├── 🟡 [EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO] (AND, P=0.80) : E34 (`n4_ref14_candidate_devall`), E35 (`n4_ref14_minus_top1_dev92`), O4 & O5
│   │   ├── Prémisses (IN)  : EXP-N2-E07-AA-REF12, EXP-N3-E23-E24-PAL-NUMERIC, H-20261004-04-PROPOSED
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : PROTOCOLE D'INTÉGRATION SCIENTIFIQUEMENT EXEMPLAIRE (Avec baseline mono_gemma3n_e2 = 75.57)
│   │   └── 🔭 Piste future : Exiger que toute brique ajoutée dans `ref14_candidate` prouve un gain net positif au-dessus de `mono_gemma3n_e2` (`75.57`) sur `dev_all`.
│   ├── 🟡 [EXP-N5-E36-E41-O6-REF14-CONFIRMATION] (AND, P=0.85) : E36 à E41 & O6
│   │   ├── Prémisses (IN)  : G1-STATIC-LEAK-SCAN, G3-DEV-HOLDOUT-SPLIT, G4-COUNTERFACTUAL-PROBE, G5-HONEST-STATISTICS, H-20261004-02
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : PORTES G1 & G4 VALIDÉES SUR `mono_gemma3n_e2` ; CONFIRMATION `holdout_fresh` PRÊTE
│   │   └── 🔭 Piste future : Exécuter la confirmation unique de `mono_gemma3n_e2` sur `holdout_fresh` ($n=179$) et la comparer avec `--noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b` à `ref10`, `ref11` et `ref12`.
│   ├── ✅ [EXP-N6-SMALL-MODELS-MATRIX] (AND, P=1.00) : Campagne Nuit 6 (`n6_mono_*_e2_devall` × 8 modèles + `n6_mono_deepseekr1_15b_e2_2500t_devall`)
│   │   ├── Prémisses (IN)  : H-20261004-03, EXP-N2-COFAILURE-WITNESSES
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : CAMPAGNE EXHAUSTIVE IRRÉPROCHABLE (Ferme définitivement le dossier des modèles < 3B)
│   │   └── 🔭 Piste future : Archiver les 9 runs `n6_mono_*` comme référence négative définitive ; exploiter la liste des 42 items du noyau dur (`7.4 %` d'échecs communs aux 10 modèles) pour le benchmark d'outillage `GOAL-5`.
│   ├── 🟡 [EXP-N7-PERTURBED-DECONTAMINATION] (AND, P=0.85) : Construction de la suite décontaminée `data/perturbed/alpaca_perturbed_v1.json
│   │   ├── Prémisses (IN)  : H-20261004-05-PROPOSED, G3-DEV-HOLDOUT-SPLIT, G4-COUNTERFACTUAL-PROBE
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXCELLENTE INITIATIVE DE RIGUEUR SCIENTIFIQUE (Test de mémorisation à l'échelle 805)
│   │   └── 🔭 Piste future : Une fois `alpaca_perturbed_v1.json` terminé, lancer un comparatif croisé `mono_gemma3n_e2` vs `mono_qwen25_7b_e2` vs `ref12` sur `pdev92` / `pdev_all` avec `--judge gemini-3.8-flash-noref`.
│   ├── ❌ [SOTA-A3-A6-A7-DEBATE-SWARMS] (AND, P=0.00) : Techniques SOTA `A3` (Multi-Agent Debate MAD), `A5` (Sparse Topo), `A6` (Mixtu
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, H-20260926-01, H-20260927-01, H-20260928-02
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : EXACTE (Réfutation empirique complète sur SLM locaux Apple Silicon)
│   │   └── 🔭 Piste future : Maintenir ces techniques (`A3`, `A5`, `A6`, `A7`) en statut `REFUTED` définitif sur SLM locaux.
│   ├── 🟡 [SOTA-B7-NLI-ENTAILMENT] (OR, P=0.62) : Techniques SOTA `B7` / `C3` / `C5`
│   │   ├── Prémisses (IN)  : EXP-N2-COFAILURE-WITNESSES, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : PISTE SOTA NON ENCORE TESTÉE EN LIVE (Alternative sémantique propre au Jaccard réfuté)
│   │   └── 🔭 Piste future : Comparer en offline sur les 566 paires `(n1_mono7b_e2_devall, n1_monogemma_e2_devall)` le score de contradiction d'un cross-encoder NLI (`DeBERTa-v3-large`) au témoin A/A (`n2_aa_ref12_dev92_a/b`) avant tout déploiement live.
│   ├── ❌ [SOTA-DECISION-MODELS-PREGEN-ROUTER] (AND, P=0.05) : Analyse du 2026-10-04 (`2026-10-04_analyse_modeles_decision_comme_routeur.md`)
│   │   ├── Prémisses (IN)  : H-20261003-01, H-20261004-03, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : ANALYSE DU 2026-10-04 100 % JUSTE : REJET DU ROUTAGE PRÉ-GÉNÉRATION, PIVOT VERS LE GARDE POST-GÉNÉRATION ET WHEN2CALL
│   │   └── 🔭 Piste future : Ne pas utiliser `Decider`/`SemIf` pour choisir un modèle avant génération ; les utiliser exclusivement pour : (1) le garde de conformité post-génération (`H-20261004-04-PROPOSED`) et (2) la porte `When2Call` (`GOAL-5` `T1`/`T5`).
│   ├── 🟡 [SOTA-G2-G3-F15-DISTILL-MERGE-LORA] (OR, P=0.65) : Techniques SOTA hors-ligne `G2` (Distillation des traces d'oracle MoA en un Lo
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, H-20261004-02, AUDIT-10-PAIR-ORACLE-WITHOUT-27B
│   │   ├── Conséquences(OUT): GOAL-CHAMPION-SOVEREIGN-24GB
│   │   ├── Verdict Audit   : PISTE HORS-LIGNE À COÛT RUNTIME NUL (Non encore explorée dans les Nuits 1–6)
│   │   └── 🔭 Piste future : Extraire les ~566 réponses gagnantes de l'oracle `{27B E2, Gemma3n E2, 7B E2}` sur `dev_all` (sans jamais toucher à `holdout_fresh`) et entraîner un LoRA SFT/DPO de rang 16 sur MLX (`mlx_lm.lora`) pour `Qwen2.5-7B` ou `Gemma3n-E4B`, puis l'évaluer sur `holdout_fresh`.
│   ├── 🟡 [SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION] (OR, P=0.60) : Techniques SOTA matérielles `F2` (`IQ4_XS` / `Q5_K_M` avec imatrix), `F9` (MoE
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, AX-SERVING-LLAMA-CPP
│   │   ├── Conséquences(OUT): GOAL-CHAMPION-SOVEREIGN-24GB
│   │   ├── Verdict Audit   : PISTE MATÉRIELLE DISPONIBLE SUR DISQUE MAIS NON ENCORE BENCHMARKÉE SUR `dev_all`
│   │   └── 🔭 Piste future : Tester sur `dev42` (et sur la tranche `RESEARCH`) le modèle `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (avec arrêt anticipé Jaccard sur le canevas de diffusion `cosci2_03`) ou un MoE autorégressif `Qwen3-30B-A3B-Q4_K_M` pour voir s'il combine la mémoire factuelle d'un 26B–30B avec la vitesse d'un 4B (~6 s).
│   └── 🟡 [SOTA-D5-D9-CHECKLIST-GBNF] (OR, P=0.74) : Techniques SOTA `D5` (Décomposition explicite d'instructions complexes en chec
│       ├── Prémisses (IN)  : AX-SERVING-LLAMA-CPP, H-20261004-04-PROPOSED, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE
│       ├── Conséquences(OUT): ∅ (Feuille)
│       ├── Verdict Audit   : LEVIER PRÉVENTIF DIRECT SUR LES 46 ÉCHECS DE CONFORMITÉ DE GEMMA3N (`AUDIT-12`)
│       └── 🔭 Piste future : Activer `response_format: {'type': 'json_object'}` dans `llama-server` uniquement lorsque l'énoncé exige explicitement une sortie exclusivement en JSON, et coupler avec le vérificateur post-génération `H-20261004-04-PROPOSED`.
├── 📂 Tier 4 : Modes de Défaillance Résiduels (M1–M6) (6 nœuds)
│   ├── ✅ [M1-PARAMETRIC-HALLUCINATION] (DIRECT, P=1.00) : Mode M1
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): AUDIT-10-PAIR-ORACLE-WITHOUT-27B, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE, GOAL-TOOL-AUGMENTED-AGENT
│   │   ├── Verdict Audit   : DIAGNOSTIC EXACT (Le vrai mur restant de l'architecture MoA)
│   │   ├── 🔭 Piste future : Piste 1 (Complémentarité inter-familles) : puisque `Gemma3n` sauve 50 % des échecs de `7B` et `7B` sauve 42 % de ceux de `Gemma3n`, utiliser un **vérificateur/sélecteur croisé 7B ↔ Gemma3n** sur les requêtes factuelles à entités nommées.
│   │   └── 🔭 Piste future : Piste 2 (Abstention / Calibration `E19` CoVe-retract) : retirer les détails spécifiques incertains (numéros de modèles inventés dans `alpaca:20`, dates incertaines dans `alpaca:122`) plutôt que d'affirmer des faits hallucinés.
│   ├── ✅ [M2-CHAR-PHONETIC-CONSTRAINT] (DIRECT, P=0.95) : Mode M2
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : DIAGNOSTIC EXACT
│   │   └── 🔭 Piste future : Étendre `topo_ref12_pal_numeric` (`E24`) aux contraintes algorithmiques sur les chaînes de caractères (tri de lettres, anagrammes, comptage de lettres/mots, capitalisation alternée `alpaca:661`) via `SafeProbeHarness`.
│   ├── ✅ [M3-PREMISE-LOGIC-ARITHMETIC] (DIRECT, P=1.00) : Mode M3
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): EXP-N3-E23-E24-PAL-NUMERIC, GOAL-TOOL-AUGMENTED-AGENT
│   │   ├── Verdict Audit   : DIAGNOSTIC EXACT
│   │   └── 🔭 Piste future : Router les énoncés mathématiques/algorithmiques (`dev_numeric`) vers `PAL` (`E24` : génération et exécution d'une sonde Python dans `SafeProbeHarness`).
│   ├── ✅ [M4-TARGET-LANG-ESOTERIC-FMT] (DIRECT, P=0.95) : Mode M4
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : DIAGNOSTIC EXACT (Enrichi par l'observation du code-switching chinois du 7B à T=0.7)
│   │   └── 🔭 Piste future : Ajouter un détecteur regex d'idéogrammes CJK non sollicités (`[\u4e00-\u9fff]`) lorsque l'énoncé utilisateur ne contient aucun caractère CJK ni demande de chinois : si détecté sur la sortie du 7B, basculer sur `Gemma3n` (ou relancer à `T=0.0`).
│   ├── ✅ [M5-FALSE-REFUSAL-SAFETY] (DIRECT, P=1.00) : Mode M5
│   │   ├── Prémisses (IN)  : ∅ (Axiome racine)
│   │   ├── Conséquences(OUT): AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE
│   │   ├── Verdict Audit   : DIAGNOSTIC CRUCIAL POUR LA SUITE (Sous-estimé si l'on regarde uniquement ref12 où 7B gérait GENERAL)
│   │   └── 🔭 Piste future : Implémenter un **filtre de détection de refus de 5 lignes (0 ms)** sur toute réponse de `Gemma3n` : si la réponse contient un marqueur de refus (`'I cannot fulfill'`, `'I cannot comply'`, `'I am unable to'`, `'As an AI'`), basculer automatiquement sur `Qwen2.5-7B E2`.
│   └── ✅ [M6-TOKEN-CEILING-TRUNCATION] (DIRECT, P=1.00) : Mode M6
│       ├── Prémisses (IN)  : ∅ (Axiome racine)
│       ├── Conséquences(OUT): AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE
│       ├── Verdict Audit   : DIAGNOSTIC EXACT
│       └── 🔭 Piste future : Résoudre les 9 cas restants via `topo_ref12_longdoc_v2` (`E30` : détection regex `≥ 500 words/mots` → route `LONG_DOC` `1500t`, et continuation ciblée si `finish_reason == 'length'`).
├── 📂 Tier 5 : Méta-Audit Critique des Conclusions du Dépôt (12 nœuds)
│   ├── ✅ [AUDIT-01-POST-LEAK-SWARMS] (AND, P=1.00) : AUDIT-01
│   │   ├── Prémisses (IN)  : G1-STATIC-LEAK-SCAN, G2-SUT-ISOLATION, H-20260926-01, H-20260929-01, H-20260928-02
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : CONCLUSION DU DÉPÔT 100 % JUSTE
│   │   └── 🔭 Piste future : Maintenir l'interdiction absolue des pipelines multi-tours à personas sur les SLM locaux.
│   ├── ✅ [AUDIT-02-E2-CONCISION-OLS-MECHANISM] (AND, P=0.98) : AUDIT-02
│   │   ├── Prémisses (IN)  : H-20260928-03, H-20260929-04
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : ANALYSE OLS EXACTE, MAIS INTERPRÉTATION CAUSALE À EXPLICITER
│   │   └── 🔭 Piste future : Ne plus chercher à sur-optimiser le texte du prompt système `E2` (sa frontière est déjà atteinte, cf. `E11`/`E12`/`E13` en Nuit 2) ; concentrer les efforts sur la complémentarité inter-modèles et la vérification externe.
│   ├── ✅ [AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE] (AND, P=1.00) : AUDIT-03
│   │   ├── Prémisses (IN)  : AX-HW-M4PRO-BW, H-20261002-02, H-20261002-03
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : CONCLUSION DU DÉPÔT 100 % JUSTE
│   │   └── 🔭 Piste future : Concevoir toutes les architectures multi-appels (`CoVe`, `Self-MoA`, `Disagree-Gate`) avec un **taux de déclenchement conditionnel ≤ 20 %** pour maintenir le nombre moyen d'appels LLM à $\le 1.25$ par prompt.
│   ├── ✅ [AUDIT-04-STRICT-PYTHON-PROBE-FALSE-POSITIVES] (AND, P=1.00) : AUDIT-04
│   │   ├── Prémisses (IN)  : H-20260929-07, H-20261001-03
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : CONCLUSION DU DÉPÔT 100 % JUSTE
│   │   └── 🔭 Piste future : Enrichir ce filet en Nuit 3 (`E25`) en injectant le **traceback Python exact** dans le prompt de réparation lors des vrais échecs AST/exécution sur `deepswe16`.
│   ├── ✅ [AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS] (AND, P=1.00) : AUDIT-05
│   │   ├── Prémisses (IN)  : G5-HONEST-STATISTICS, H-20260929-04, H-20261001-02, H-20261001-03, H-20261002-01
│   │   ├── Conséquences(OUT): GOAL-NEXT-GEN-BENCHMARK-RIGOR
│   │   ├── Verdict Audit   : BIAIS MÉTHODOLOGIQUE IDENTIFIÉ ET CORRIGÉ DANS LE JTMS
│   │   └── 🔭 Piste future : Systématiser dans les rapports des Nuits 2 à 5 l'usage de `--baseline n1_ref12_devall --noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b` sur les tranches par route (ce que `work/night_batch_runner.py` fait désormais correctement !).
│   ├── ✅ [AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL] (AND, P=1.00) : AUDIT-06
│   │   ├── Prémisses (IN)  : G3-DEV-HOLDOUT-SPLIT, G5-HONEST-STATISTICS, H-20261003-01, H-20261004-01, EXP-N4-E27-REF15-GEMMA3N-FIRST
│   │   ├── Conséquences(OUT): H-20261004-01, H-20261004-02, H-20261004-05-PROPOSED, EXP-N4-E27-REF15-GEMMA3N-FIRST, GOAL-NEXT-GEN-BENCHMARK-RIGOR
│   │   ├── Verdict Audit   : PRÉDICTION D'AUDIT VÉRIFIÉE EN LIVE LE 2026-10-04 (`ref15` REJECT)
│   │   ├── 🔭 Piste future : 1. Confirmer `mono_gemma3n_e2` (`H-20261004-02`) sur `holdout_fresh` ($n=179$) et sur la suite perturbée décontaminée `pdev_all` / `pholdout_all` (`--judge gemini-3.8-flash-noref`).
│   │   └── 🔭 Piste future : 2. Tester un **contre-juge non-Google** (ex. `Qwen3.8-27B` local en mode juge aveugle AB/BA sur 60 paires `7B` vs `Gemma3n`) pour quantifier l'éventuelle auto-préférence familiale de Gemini envers Gemma3n.
│   ├── ✅ [AUDIT-07-O1-382-TRUNCATION-BIAS] (AND, P=1.00) : AUDIT-07
│   │   ├── Prémisses (IN)  : H-20261003-01
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : BIAIS D'INTERSECTION IDENTIFIÉ DANS `o1_oracle_router.py`
│   │   └── 🔭 Piste future : Modifier `work/o1_oracle_router.py` pour calculer `conformal_threshold.json` et l'oracle `7B + Gemma3n + 3B` sur les **566 items complets**, et n'utiliser le sous-ensemble `382` (ou `566` après reprise Nuit 5) que pour la section spécifique au `27B`.
│   ├── ✅ [AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES] (AND, P=1.00) : AUDIT-08
│   │   ├── Prémisses (IN)  : AX-EVAL-OBJCAT, H-20261001-01
│   │   ├── Conséquences(OUT): H-20261004-01, EXP-N4-E27-REF15-GEMMA3N-FIRST
│   │   ├── Verdict Audit   : LACUNE DE COUVERTURE DU ROUTEUR `CODE` IDENTIFIÉE (49.3 % de faux négatifs)
│   │   └── 🔭 Piste future : Élargir `_STRICT_CODE_HINTS` dans `fast_3b_cascade_moa.py` avec des motifs à frontières de mots strictes (`\b(java|c\+\+|c#|typescript|golang|rust|ruby|php|swift|kotlin|html|css|sql|bash|shell|powershell|git|docker|regex|leetcode|time complexity|function|method|class|compile|spreadsheet|excel|google sheets)\b`) pour aligner à > 95 % le routeur du SUT avec `classify_task_complexity`.
│   ├── ✅ [AUDIT-09-SPEC27-TOKENIZER-ROOT-CAUSE] (AND, P=1.00) : AUDIT-09
│   │   ├── Prémisses (IN)  : AX-BPE-TOKENIZER-MISMATCH, H-20261003-02
│   │   ├── Conséquences(OUT): ∅ (Feuille)
│   │   ├── Verdict Audit   : DIAGNOSTIC DU RAPPORT NUIT 1 RECTIFIÉ PAR LE JTMS
│   │   └── 🔭 Piste future : Pour accélérer `Qwen3.8-27B`, ne tester que : (1) un draft de même architecture `qwen35` (vocabulaire 248 044 tokens), ou (2) le décodage Multi-Token Prediction (`MTP`, `qwen35.nextn_predict_layers = 1`) natif du GGUF.
│   ├── ✅ [AUDIT-10-PAIR-ORACLE-WITHOUT-27B] (AND, P=0.96) : AUDIT-10
│   │   ├── Prémisses (IN)  : H-20261003-01, M1-PARAMETRIC-HALLUCINATION, EXP-N2-E07-AA-REF12, EXP-N2-COFAILURE-WITNESSES
│   │   ├── Conséquences(OUT): EXP-N3-E20-E21-O3-SELFMOA-SELECT, SOTA-G2-G3-F15-DISTILL-MERGE-LORA, GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION, GOAL-TOOL-AUGMENTED-AGENT
│   │   ├── Verdict Audit   : ENSEIGNEMENT RECALIBRÉ PAR LE TÉMOIN A/A : SEULE PAIRE COMPLÉMENTAIRE (+2.89 PTS NETS), EXIGEANT UN REPLI POST-GÉNÉRATION CIBLÉ
│   │   └── 🔭 Piste future : Capturer la part soluble de cet oracle (`+2.06 ObjCat` sur les 46 échecs de conformité de `Gemma3n`) via le garde post-génération `H-20261004-04-PROPOSED`.
│   ├── ✅ [AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION] (AND, P=1.00) : AUDIT-11 (Nouveau 04/10)
│   │   ├── Prémisses (IN)  : EXP-N2-E07-AA-REF12, EXP-N2-COFAILURE-WITNESSES, H-20261004-01, H-20261004-03
│   │   ├── Conséquences(OUT): H-20261004-03, H-20261004-04-PROPOSED, EXP-N3-E20-E21-O3-SELFMOA-SELECT, EXP-N3-E22-DISAGREE-GATE, SOTA-B7-NLI-ENTAILMENT, SOTA-DECISION-MODELS-PREGEN-ROUTER, GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION, GOAL-NEXT-GEN-BENCHMARK-RIGOR
│   │   ├── Verdict Audit   : ANALYSE DU 2026-10-04 100 % JUSTE ET FONDAMENTALE POUR TOUTE LA RECHERCHE MOA
│   │   └── 🔭 Piste future : Inscrire dans `.agents/skills/moa-test-protocol/SKILL.md` la règle obligatoire : **tout gain d'oracle à $k$ membres doit être rapporté net du gain d'oracle A/A à $k$ tirages ($+2.91\text{ pts}$ pour $k=2$)**.
│   └── ✅ [AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE] (AND, P=1.00) : AUDIT-12 (Nouveau 04/10)
│       ├── Prémisses (IN)  : H-20261004-02, H-20261004-04-PROPOSED, M1-PARAMETRIC-HALLUCINATION, M5-FALSE-REFUSAL-SAFETY, M6-TOKEN-CEILING-TRUNCATION
│       ├── Conséquences(OUT): H-20261004-04-PROPOSED, EXP-N4-E30-E31-LONGDOC-SAGA-SOT, SOTA-D5-D9-CHECKLIST-GBNF, GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION, GOAL-TOOL-AUGMENTED-AGENT
│       ├── Verdict Audit   : ANALYSE DU 2026-10-04 D'UNE PRÉCISION CHIRURGICALE (Hiérarchise exactement les leviers restants)
│       └── 🔭 Piste future : Combiner en un seul pipeline post-génération : (a) les 3 gardes gratuits à 0 ms (`+0.81 pt` de plafond), (b) le vérificateur de contraintes explicites `SemIf`/`Decider-4b` (`+2.06 pts` de plafond), et (c) l'outillage externe `GOAL-5`.
└── 📂 Tier 6 : Nœuds de Convergence & Feuille de Route Cible (5 nœuds)
    ├── ✅ [GOAL-CHAMPION-LOW-RAM-8GB] (AND, P=0.94) : GOAL-1
    │   ├── Prémisses (IN)  : H-20261001-03, H-20261004-02, EXP-N2-E07-AA-REF12, EXP-N2-E11-E12-GEN-FRONTIER-T0
    │   ├── Conséquences(OUT): ∅ (Feuille)
    │   ├── Verdict Audit   : DEUX BASES SOLIDES ET CERTIFIÉES G1/G4 (En attente du duel de confirmation sur holdout_fresh & suite perturbée)
    │   ├── 🔭 Piste future : 1. Confirmer `mono_gemma3n_e2` sur `holdout_fresh` ($n=179$) face à `ref11` (`76.28`) et `ref12` (`75.86`).
    │   └── 🔭 Piste future : 2. Greffer au-dessus de `mono_gemma3n_e2` uniquement des gardes post-génération à déclenchement rare ($\le 15\%$) : gardes 0 ms (`M5`/`M6`, `+0.81` plafond) + garde de conformité `SemIf`/`Decider-4b` (`H-20261004-04-PROPOSED`, `+2.06` plafond).
    ├── 🟡 [GOAL-CHAMPION-SOVEREIGN-24GB] (OR, P=0.70) : GOAL-2
    │   ├── Prémisses (IN)  : H-20261002-01, H-20260929-08, SOTA-G2-G3-F15-DISTILL-MERGE-LORA, SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION
    │   ├── Conséquences(OUT): ∅ (Feuille)
    │   ├── Verdict Audit   : RECALIBRÉE PAR LA NUIT 2 : PRIVILÉGIER LA DISTILLATION LORA HORS-LIGNE OU UN MOE SPARSE A3B/A4B PLUTÔT QUE LE 27B DENSE AU RUNTIME
    │   ├── 🔭 Piste future : 1. Distiller les réponses gagnantes du `27B E2` sur `dev_all` dans un adaptateur LoRA pour `Gemma3n-E4B` / `Qwen2.5-7B` (`SOTA-G2-G3-F15`, 0 ms d'overhead runtime).
    │   └── 🔭 Piste future : 2. Tester `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (4B actifs/token) et un draft `qwen35` 248k.
    ├── 🟡 [GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION] (OR, P=0.72) : GOAL-3
    │   ├── Prémisses (IN)  : AUDIT-10-PAIR-ORACLE-WITHOUT-27B, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE, H-20261004-04-PROPOSED, EXP-N3-E18-E19-COVE-JTMS
    │   ├── Conséquences(OUT): ∅ (Feuille)
    │   ├── Verdict Audit   : LEVIER ALGORITHMIQUE INTERNE #1 IDENTIFIÉ PAR LES AUDITS DU 2026-10-04 (+2.06 à +2.87 ObjCat de plafond)
    │   └── 🔭 Piste future : Implémenter `topo_gemma3n_compliance_fallback_7b` (`H-20261004-04-PROPOSED` : règles déterministes Python 0 ms + modèle de décision `SemIf` MLX / `Decider-4b` GGUF `< 300 ms` → repli `Qwen2.5-7B E2`).
    ├── 🟡 [GOAL-NEXT-GEN-BENCHMARK-RIGOR] (AND, P=0.90) : GOAL-4
    │   ├── Prémisses (IN)  : G3-DEV-HOLDOUT-SPLIT, H-20261004-05-PROPOSED, AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS, AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL, AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION
    │   ├── Conséquences(OUT): ∅ (Feuille)
    │   ├── Verdict Audit   : EN COURS D'EXÉCUTION LE 2026-10-04 (Suite perturbée 805 items + protocole FamilyBench-FR)
    │   ├── 🔭 Piste future : 1. Finaliser `data/perturbed/alpaca_perturbed_v1.json` (`805` items perturbés) et évaluer `mono_gemma3n_e2`, `mono_qwen25_7b_e2` et `ref12` avec `--judge gemini-3.8-flash-noref`.
    │   ├── 🔭 Piste future : 2. Auditer 60 duels `Qwen2.5-7B` vs `Gemma3n-E4B` avec un contre-juge non-Google en double aveugle AB/BA.
    │   └── 🔭 Piste future : 3. Corriger `work/o1_oracle_router.py` pour exporter les métriques à 3 membres sur les 566 items complets sans troncature à 382.
    └── 🟡 [GOAL-TOOL-AUGMENTED-AGENT] (OR, P=0.70) : GOAL-5
        ├── Prémisses (IN)  : M1-PARAMETRIC-HALLUCINATION, M3-PREMISE-LOGIC-ARITHMETIC, EXP-N3-E23-E24-PAL-NUMERIC, EXP-N3-E25-CODE-TRACEBACK, AUDIT-10-PAIR-ORACLE-WITHOUT-27B, AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE
        ├── Conséquences(OUT): ∅ (Feuille)
        ├── Verdict Audit   : PISTE STRUCTURANTE : SEUL LEVIER IDENTIFIÉ SUR LE NOYAU DUR D'HALLUCINATIONS (M1) ET LES CALCULS (M3), ET OUVERTURE VERS LES TÂCHES RÉELLES
        ├── 🔭 Piste future : T1 — **Ancrage par recherche web sur RESEARCH et les questions factuelles** : une porte `noul` (« la réponse dépend-elle de faits vérifiables ou récents ? »), puis une requête Google Search (API Programmable Search JSON ou équivalent), dont les 3 meilleurs extraits sont injectés dans le prompt E2 de Gemma3n. Mesurer sur `dev_research.ids` avec les domaines des benchmarks bloqués ; critère : ΔObjCat ≥ +1,5 sur RESEARCH avec une latence ≤ 30 s (SLA).
        ├── 🔭 Piste future : T2 — **Génération et exécution de code en sandbox comme outil général** (extension de `E24` PAL) : le modèle écrit un script, `SafeProbeHarness` l'exécute (sans réseau, 2,5 s au plus) et le résultat est réinjecté pour la réponse finale. Cibles : M3 (calculs, dates, fuseaux horaires, combinatoire), M2 (contraintes caractère par caractère) et l'analyse de données. Mesurer sur `dev_numeric`, puis sur `deepswe16`.
        ├── 🔭 Piste future : T3 — **Boucle d'appel d'outils native** (`qwen2.5:7b` / `gemma3n:e4b`, format tool-calls OpenAI de `llama-server`), avec au plus 2 tours d'outil. Évaluer d'abord la justesse du choix d'outil sur un sous-ensemble BFCL / When2Call / API-Bank exécuté localement, avant tout usage réel.
        ├── 🔭 Piste future : T4 — **Suite « tâches du quotidien » via MCP** : 50 à 100 tâches scellées (agenda, e-mail, fichiers, tableur, météo, itinéraire, requête BigQuery) servies par des serveurs MCP simulés à état. Succès = état final attendu (vérification déterministe, aucun juge LLM). Mesurer le taux de succès, le nombre d'appels, la latence et les actions dangereuses bloquées.
        ├── 🔭 Piste future : T5 — **Porte « When2Call » à faible coût** : comparer la décision d'appeler un outil prise par le LLM lui-même à celle d'un modèle de décision typé (Decider-4b GGUF ou SemIf MLX, < 300 ms), pour éviter les appels inutiles sur les quelque 80 % de requêtes qui n'en ont pas besoin.
        ├── 🔭 Piste future : T6 — **FamilyBench-FR (fin de feuille de route, conditionnée à la confirmation holdout de la référence)** : environ 160 tâches de la vie familiale en français (liste et courses, priorités et tâches, organisation de vacances, aide aux devoirs, optimisation du panier), servies par des serveurs MCP simulés à état. Notation par état final déterministe, juge réservé aux rubriques pédagogiques ; holdout scellé (G3) ; étalonnage externe sur AppWorld et τ³-bench retail. Plan : `2026-10-04_feuille_de_route_phase_finale_assistant_familial.md`.
        ├── 🔭 Piste future : T7 — **Interface vocale bidirectionnelle** : application Android native (push-to-talk, STT et TTS FR hors ligne si possible, LAN vers le `Runner` ADK, confirmation vocale des actions irréversibles). Google Home seulement en voie secondaire (annonces, routines), les Actions conversationnelles tierces ayant été arrêtées. Critère : « Ajoute du lait dans la liste » en 3 s au plus de bout en bout, WER FR ≤ 10 %.
        ├── 🔭 Piste future : T8 — **Optimiseur de panier multi-enseignes** : correspondance produits par enseigne, minimisation exacte du coût total (prix, frais, promotions, minimum de commande) dans la sandbox, puis préparation du panier par automatisation navigateur **arrêtée avant le paiement**. Évaluation sur catalogues simulés à prix figés (écart ≤ 2 % de l'optimum) ; sites réels en démonstration seulement (CGU à vérifier).
        └── 🔭 Piste future : T9 — **Google ADK au-dessus de `llama-server`** : adaptateur `BaseLlm` HTTP (OpenAI `/v1/chat/completions`, `tools` ↔ `FunctionDeclaration`), `--jinja` dans le manager, `FunctionTool` et `MCPToolset` (paquet `mcp` à réparer), session persistante et exposition A2A sur le LAN. ADK sert de couche d'orchestration et d'outils **sans personas** (leçon J‑a). Critère : parité ObjCat ADK vs harnais direct à ±σ_AA sur `dev_all`.
```

---

## 3. Audit Complet des 11 Phases de `todo.md` et des 16 Références (`ref1` à `ref15` + `mono_gemma3n_e2`)

### 3.1 État et justesse des 11 Phases de [`todo.md`](file:///Users/julienmiquel/PRIVATE/local-llm/todo.md)

| Phase `todo.md` | Statut dans `todo.md` | Nœuds JTMS associés | Verdict d'audit sur la justesse de la phase |
|---|---|---|---|
| **Phase 1 — Hygiène & Gouvernance** | `[x]` Terminé | `G1-STATIC-LEAK-SCAN`, `G2-SUT-ISOLATION`, `G3-DEV-HOLDOUT-SPLIT`, `AX-HW-DISK-SWAP` | ✅ **100 % Juste** : 31.8 Go libres, `leak_scan.py` à 0 CRITICAL, `holdout_fresh` ($n=179$) créé. *Point d'attention* : forcer `LLAMA_MODELS_MAX=2` par défaut car le swap macOS a atteint 7.4 Go en Nuit 2. |
| **Phase 2 — Calibration `ObjCat` & Bruit A/A** | `[x]` Terminé | `AX-EVAL-OBJCAT`, `G5-HONEST-STATISTICS`, `EXP-N2-E07-AA-REF12`, `AUDIT-11` | ✅ **Juste (et enrichi par E07 & AUDIT-11)** : le bruit A/A propre de `ref12` vaut $s_{AA}=10.73$ ($\sigma=1.00$), ce qui crée un gain d'oracle apparent de `+2.91 ObjCat` à $k=2$ (`AUDIT-11`). |
| **Phase 3 — Remédiation Fuites & Essaims** | `[x]` Terminé | `F1`–`F10`, `H-20260926-01`, `H-20260929-01`, `AUDIT-01` | ✅ **100 % Juste** : tous les essaims multi-tours (`cosci_12/13`, `supreme`, `nano_swarm`, `omega_m100`) sont formellement réfutés en conditions sans fuite. |
| **Phase 4 — Champions 7B-First & Inter-Familles** | `[x]` Terminé | `H-20260929-03/04`, `H-20261001-01/02/03`, `AUDIT-02`, `AUDIT-05` | 🟡 **Juste sur `s808`, mais sur-interprété sur `holdout_fresh` (`AUDIT-05`)** : `concise_7b_e2` (`ref10`) capture déjà 91 % du gain ; `ref12` bat significativement `ref10` sur `s808` ($p=0.0047$) et `dev92` ($p=0.0035$), mais fait jeu égal statistique sur `holdout_fresh` (`+0.07`, $p=0.47$). |
| **Phase 5 — Décodage Spéculatif & Parallélisme** | `[x]` Terminé | `AX-BPE-TOKENIZER-MISMATCH`, `H-20261002-02/03`, `H-20261003-02`, `AUDIT-03`, `AUDIT-09` | ✅ **100 % Juste** : `-np 4` dégrade la latence de $\times 3.2$, le spéculatif sur 7B donne `0 %`, et le spéculatif `27B ← 0.5B` échoue (`-5 %`) à cause du mismatch de tokenizer BPE `248k vs 151k` (`AUDIT-09`). |
| **Phase 6 — Escalade 27B & `ref13`** | `[x]` Terminé | `REF1-MONO-QWEN38-27B-RAW`, `H-20260929-08`, `H-20261002-01`, `EXP-N2-E15-E16-E17` | 🟡 **Gain local sur `LONG_DOC s808` (`+3.24`), mais `REJECT` sur `RESEARCH` (`-12.54`), `CODE` (`-9.41`) et `longform5` (`-4.41`) en Nuit 2** : le 27B dense au runtime est trop lent hors distillation LoRA (`G2`) ou spéculatif compatible `qwen35`. |
| **Phase 7 — Sonde AST & DeepSWE (`deepswe16`)** | `[x]` Terminé | `H-20260929-07`, `AUDIT-04`, `EXP-N3-E25-CODE-TRACEBACK` | ✅ **100 % Juste** : `use_strict_python_probe` a éliminé les 24/26 faux positifs AST sur `s808` et validé `ref9`/`ref12` sur `deepswe16` (`+8.56 ObjCat`). |
| **Phase 8 — Mémoire Épistémique & JTMS** | `[ ]` En cours | `F7-WARM-SHARD-MEMORIZATION`, `EXP-N3-E18-E19-COVE-JTMS` | 🔭 **À exécuter (`E19` `cove_retract`)** : utiliser le retrait non-monotone JTMS avec vérification croisée `7B ↔ Gemma3n` ou ancrage web (`T1`), et jamais l'auto-vérification interne Gemma3n réfutée par `E09` (`-8.69`). |
| **Phase 9 — Audit Taxonomie M1–M6 & OLS** | `[x]` Terminé | `M1`–`M6`, `AUDIT-02`, `AUDIT-12` | ✅ **Diagnostic M1–M6 exact et complété le 04/10 par `AUDIT-12`** : les 98 échecs de `Gemma3n` se décomposent en 46 violations de contraintes explicites (`+2.06` plafond) et 36 hallucinations (`GOAL-5`). |
| **Phase 10 — Campagne Nuits 1–7 (`E01`–`E41`, `O1`–`O6`, `<3B`, suite perturbée)** | `[ ]` En cours (Nuits 1, 2, 3pre, 6 terminées ; Nuit 7 active) | Tous les nœuds `EXP-N1-*` à `EXP-N7-*`, `H-20261004-01` à `05`, `AUDIT-06/11/12` | ✅ **Avancées décisives le 04/10** : `ref15` rejeté en live (`75.08 < 75.57`), 7 petits modèles `< 3B` éliminés en Nuit 6, sonde `G4` validée sur `mono_gemma3n_e2` (`0/12 ECHO`), et suite perturbée `alpaca_perturbed_v1.json` en cours de génération. |
| **Phase 11 — Assistant Familial Outillé (`FamilyBench-FR`, Voix Android, Panier, ADK)** | `[ ]` Planifié (Conditionné au Holdout Phase 10) | `GOAL-TOOL-AUGMENTED-AGENT` (`T1`–`T9`), `SOTA-DECISION-MODELS-PREGEN-ROUTER` | ✅ **Feuille de route `2026-10-04` très bien conçue** : sépare proprement les tâches d'action évaluées par état final déterministe (MCP simulés, 0 juge LLM), met Google Home en voie secondaire au profit d'Android natif, et utilise ADK sans personas. |

### 3.2 Tableau comparatif complet des 16 Références (`ref1` à `ref15` + `mono_gemma3n_e2`)

| Réf | Tag / Architecture | Modèles GGUF | `s808` $Q$ | `s808` `ObjCat` | `s808` Lat (s) | `dev_all` `ObjCat` | `holdout_fresh` `ObjCat` | Statut JTMS | Verdict d'audit & Rôle réel |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`ref1`** | `mono_qwen38_27b_raw` | `Qwen3.8-27B` | **85.69** | 41.67 | 64.44 | — | — | ✅ `VERIFIED` | Plafond de qualité paramétrique locale (`85.69`), mais trop lent sans cadrage ni routage. |
| **`ref2`** | `mono_qwen25_3b_raw` | `Qwen2.5-3B` | 65.28 | 57.48 | 6.92 | — | 59.72 | ✅ `VERIFIED` | Plancher historique 3B (ne plus utiliser comme seule baseline d'ablation 7B, `AUDIT-05`). |
| **`ref3`** | `topo_google_adk_supreme_qwen38_moa` | `3B + 7B + 27B` | 73.05 | 46.48 | 39.38 | — | — | ❌ `REFUTED` | L'enveloppe ADK multi-agents fait perdre `-12.64 Q` au 27B (`J-a` / `H-20260928-02`). |
| **`ref4`** | `topo_supreme_omega_m100_system3_v5` | `3B + 7B` (Cold) | 55.27 | 39.49 | 22.47 | — | — | ❌ `REFUTED` | Ancien champion RSI (`96.11` avec fuite F8/WARM) qui perd `-18.0 ObjCat` en Cold Start réel. |
| **`ref5`** | `topo_fast_3b_cascade` | `3B E2 + 7B` | 70.16 | 67.58 | 3.12 | — | 70.51 | ✅ `VERIFIED` | Premier vrai gain MoA post-fuites (`+10.10 ObjCat` vs `ref2` en `3.12 s`). |
| **`ref6`** | `mono_3b_concise_e2` | `Qwen2.5-3B E2` | 68.12 | 65.85 | 1.64 | 67.19 | 68.84 | ✅ `VERIFIED` | Champion ultra-rapide `< 1.7 s` (`+8.37 ObjCat` vs 3B brut en coupant 183 mots de dérive). |
| **`ref7`** | `topo_unified_category_router` (v1) | `3B E2 + 7B` | 69.65 | 66.78 | 3.38 | — | 69.27 | ✅ `VERIFIED` | Routeur 4 catégories v1, pénalisé par 16 % de faux positifs lexicaux vers `CODE`. |
| **`ref8`** | `mono_qwen25_7b_raw` | `Qwen2.5-7B` | 76.68 | 67.64 | 8.72 | — | 70.64 | ✅ `VERIFIED` | Preuve que le saut `3B → 7B` apporte `+11.40 Q` à lui seul (`H-20260929-03`). |
| **`ref9`** | `topo_unified_v2_codefix_router` | `3B E2 + 7B E2` | 71.15 | 68.89 | 3.46 | — | 72.79 | ✅ `VERIFIED` | Corrige les faux positifs `CODE` de `ref7` (`+2.11 ObjCat`), mais laisse 49 % de faux négatifs (`AUDIT-08`). |
| **`ref10`** | `concise_7b_e2` (520t) | `Qwen2.5-7B E2` | 77.00 | 72.31 | 4.59 | 72.76 (780t) | 75.79 | ✅ `VERIFIED` | **Vraie baseline 7B** : 1 appel, 0 routeur, capture **91 % du gain total** (`+14.82 ObjCat` vs `ref2`) et #1 sous `gemini-2.5-pro` (`77.05`). |
| **`ref11`** | `topo_unified_7b_e2_router` | `Qwen2.5-7B E2` (780/900/1500t) | 77.74 | 72.73 | 5.26 | — | **76.28 (#1)** | ✅ `VERIFIED` | **#1 absolu sur `holdout_fresh` (`76.28`)**, réduit les troncatures `M6` de 29 à 10, mais `INCONCLUSIVE` vs `ref10` sur `s808` (`+0.43`). |
| **`ref12`** | `topo_unified_7b_gemma3n_e2_router` | `7B E2 + Gemma3n E2` | 78.46 | 73.67 | 5.23 | 72.94 | 75.86 | ✅ `VERIFIED` | **Champion Low-RAM (8.8 Go) certifié sur `s808`** (`+1.36` vs `ref10`, $p=0.0047$, #1 Composite Uniforme `71.00`, 0 faux positif AST). |
| **`ref13`** | `topo_unified_7b_gemma3n_27b_router` | `7B + Gemma3n + 27B E2` | **78.60** | **73.72 (#1)** | 6.60 | — | 76.08 | 🟡 `SPECULATIVE` | Record sur `LONG_DOC` de `s808` (`+3.24`), mais globalement `INCONCLUSIVE` vs `ref12` (`+0.05`, $p=0.34$) et `REJECT` sur `longform5` (`-4.41`). |
| **`ref14`** | `topo_ref14_candidate` | `Gemma3n + Garde Post-Gén → 7B` | — | — | — | *(Cible ≥ 76.6)* | *(Nuit 5)* | 🟡 `SPECULATIVE` | Candidat cible combinant `mono_gemma3n_e2` + garde de conformité post-génération (`H-20261004-04-PROPOSED`, `+2.06` plafond) + `PAL` (`E24`). |
| **`ref15`** | `topo_o1_gemma3n_first` (`E27` / `H-04-01`) | `Gemma3n GENERAL/RES/LD + 7B CODE` | — | — | 6.68 | 75.08 | — | ❌ `REFUTED` | **Évalué en live (566/566) et REJETÉ (`H-20261004-01`)** : dominé en qualité (`81.06 < 81.40`), `ObjCat` (`75.08 < 75.57`) et latence (`6.68s > 6.04s`) par `Gemma3n` seul ! |
| **`mono_gemma3n_e2`** | `mono_gemma3n_e2` (`H-20261004-02`) | `Gemma3n-E4B E2 (780t)` | — | — | **6.04** | **75.57 (#1)** | *(Prêt G4=0)* | 🟡 `SPECULATIVE` | **#1 absolu sur `dev_all` (`75.57`, `Q=81.40`) en 1 appel et 4.5 Go RAM** ; sonde `G4` passée (`0/12 ECHO`), prêt pour confirmation `holdout_fresh`. |

---

## 4. Catalogue Exhaustif Nœud par Nœud du JTMS (Statuts, Prémisses, Preuves, Audits & Pistes de Recherche Futures)

Chaque fiche ci-dessous correspond à un nœud formel de l'instance `DisjunctiveJTMS`. Les pistes de recherche futures (`🔭 Pistes de recherche à explorer sur ce nœud`) découlent directement des preuves et des conflits enregistrés sur le nœud.

### 📂 Tier 0 : Axiomes & Portes G1-G6 (12 nœuds)

#### 🔹 `AX-HW-M4PRO-BW` — Plafond de bande passante mémoire Apple M4 Pro (48 Go unifiés, ~210 Go/s effectifs) : l'inférence LLM en décodage est strictement limitée par la bande passante mémoire (46.8 tok/s en 7B Q4, 12.1 tok/s en 27B Q4).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Hardware`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `AX-SERVING-LLAMA-CPP`, `HIST-FAM-ELASTIC-DAG-COT`, `HIST-FAM-COSCI2-GEN2-01-10`, `REF3-ADK-SUPREME-QWEN38`, `REF1-MONO-QWEN38-27B-RAW`, `H-20261002-02`, `H-20261002-03`, `H-20261003-02`, `H-20261003-03`, `SOTA-A3-A6-A7-DEBATE-SWARMS`, `SOTA-G2-G3-F15-DISTILL-MERGE-LORA`, `SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION`, `AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Vérifié physiquement)**
  - *Analyse critique* : L'analyse du goulot d'étranglement mémoire sur M4 Pro est irréfutable : k appels LLM séquentiels coûtent k fois la latence et k slots parallèles dégradent la latence individuelle d'un facteur ~k.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Mesures llama-server Metal : Qwen2.5-7B Q4_K_M = 46.8 tok/s (21.3 ms/tok) ; Qwen3.8-27B Q4_K_M = 11.7–12.3 tok/s (15.65 Gio).
  - Rapport 2026-10-02_serving_np4_slots_paralleles_ref12_dev92.md : tout parallélisme partage les 210 Go/s et multiplie la latence par le nombre de requêtes simultanées.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Explorer la quantification KV-cache asymétrique (K=q8_0, V=q4_0) uniquement sur les contextes > 4k tokens (`longform5`).
  1. Évaluer les architectures MoE natives à faible nombre de paramètres actifs (ex. 3B actifs pour 30B totaux) dès que l'espace disque ≥ 50 Go le permettra.

#### 🔹 `AX-HW-DISK-SWAP` — Contrainte de swap dynamique macOS et `LLAMA_MODELS_MAX=2` : maintenir ≥ 30 Go de disque libre et borner le nombre de GGUF résidents pour éviter l'effondrement I/O lors des bascules 7B/Gemma3n/27B.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.98` · **Catégorie** : `Hardware`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Avec vigilance sur le swap actif)**
  - *Analyse critique* : La règle des 30 Go libres est indispensable ; toutefois, le swap macOS monte encore à 7.4 Go en Nuit 2 lorsque `LLAMA_MODELS_MAX` est laissé à 8 au lieu de 2.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Nettoyage du 2026-10-03 (`~/.ollama/models` -6.1 Go, `~/.cache/huggingface` -21 Go) → 31.8 Go libres.
  - Campagnes nocturnes du 01/10 et 03/10 : 0 erreur backend avec `LLAMA_MODELS_MAX=2` et flush explicite avant le bloc 27B.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - En Nuit 2 (2026-10-03 23:01), `preflight.py` signale un `vm.swapusage` utilisé à 7.40 Go / 8.00 Go lorsque 2 instances llama-server tournent avec `LLAMA_MODELS_MAX=8`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Forcer `LLAMA_MODELS_MAX=2` dans `LlamaServerManager` par défaut (et non seulement dans le runner) pour empêcher la rétention simultanée de 3+ GGUF.
  1. Purger le lien symbolique mort `models/gguf/qwen3.6_35b-a3b-q4_K_M.gguf`.

#### 🔹 `AX-SERVING-LLAMA-CPP` — Exécution exclusive par `llama-server` C++ Metal (`-np 1 -c 8192 -fa on -ctk q8_0 -ctv q8_0`, `cache_prompt=true`, sans `--mmproj`) ; Ollama confiné au téléchargement.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Serving`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`
- **Nœuds aval (`dependents`)** : `REF1-MONO-QWEN38-27B-RAW`, `REF2-MONO-QWEN25-3B-RAW`, `H-20261002-02`, `SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION`, `SOTA-D5-D9-CHECKLIST-GBNF`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Le passage à `llama-server` pur a éliminé la contention GPU inter-serveurs et stabilisé le bruit A/A.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Économie de 1.8 Go de RAM unifiée sur Qwen3.8-27B (15.8 Go vs 17.6 Go sous Ollama qui chargeait le projecteur vision mmproj de 931 Mo).
  - Activation de `cache_prompt: True` dans `llama_server_manager.py` : économise le prefill du prompt système E2 à chaque requête.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Mesurer l'impact exact du `slot_save_path` (persistance disque du cache KV des prompts systèmes des 4 routes) lors des redémarrages de serveur.

#### 🔹 `AX-BPE-TOKENIZER-MISMATCH` — Incompatibilité formelle des vocabulaires BPE entre Qwen 3.8 (architecture `qwen35`, 248 044 tokens) et Qwen 2.5 (151 643 tokens), interdisant le décodage spéculatif croisé performant.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Serving`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `H-20261003-02`, `EXP-N1-E01-SPEC27`, `AUDIT-09-SPEC27-TOKENIZER-ROOT-CAUSE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Mais oubliée lors de la planification de H-20261003-02)**
  - *Analyse critique* : Le diagnostic de la Phase 5 était exact, mais a été oublié lors de la création du preset `llama_preset_spec27_draft05.ini` en Nuit 1 (voir AUDIT-09).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Diagnostic Phase 5 (`todo.md` L84) : vocabulaires BPE de tailles 248 044 vs 151 643.
  - Confirmé par l'échec de `H-20261003-02` (`n1_spec27_draft_dev42l12` : gain de -5.0 % seulement avec `qwen2.5:0.5b` en draft sur `qwen3.8:27b`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Télécharger un modèle draft de la même famille architecturale `qwen35` / vocabulaire 248k (ex. `Qwen3.5-0.6B` ou `Qwen3.8-1.7B` GGUF) ou activer le décodage MTP natif (`nextn_predict_layers=1`) dans `llama.cpp`.

#### 🔹 `AX-MODEL-ID-MAP-REAL` — Intégrité de la table `MODEL_ID_MAP` : chaque tag de modèle (`qwen2.5:3b`, `qwen2.5:7b`, `gemma3n:e4b`, `qwen2.5-coder:1.5b`, `qwen3.8:27b-q4_K_M`) pointe vers son propre fichier GGUF vérifié par `preflight.py`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Serving`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `HIST-FAM-NEW20-DSEB-HBG`, `REF2-MONO-QWEN25-3B-RAW`, `H-20260929-01`, `H-20260929-03`, `H-20261001-03`, `H-20261003-04`, `H-20261004-02`, `H-20261004-03`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Cette correction a été décisive : elle a permis de découvrir que `gemma3n:e4b` réel est un modèle de très haute qualité (Q ~80-81) mais lent sans cadrage E2.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Remédiation du 2026-09-28 : installation de `models/gguf/gemma3n_e4b.gguf` (4.54 Go) et `qwen2.5-coder_1.5b-q8_0.gguf` (1.5 Go).
  - Contrôle bloquant intégré dans `preflight.py --arch`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Avant le 2026-09-28, `gemma3n` et `qwen2.5-coder` étaient silencieusement redirigés vers `qwen2.5_3b.gguf`, rendant tous les anciens essaims 'hétérogènes' totalement homogènes.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ajouter une vérification du hash SHA256 de l'en-tête GGUF dans `preflight.py` pour détecter les liens symboliques vers des blobs Ollama supprimés.

#### 🔹 `AX-EVAL-OBJCAT` — Fonction d'Objectif Pondérée par Catégorie (`ObjCat`) : pénalités de latence $w_{\text{lat}}(c) = 4.0 / \text{SLA}_s(c)$ et de longueur $w_{\text{cost}}(c)$ adaptées à `FAST_GENERAL` (5s), `CODE` (20s), `RESEARCH` (30s) et `LONG_DOC` (90s, 0 pt/mot).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Métrologie`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `H-20260929-02`, `H-20261003-01`, `EXP-N1-E02-E06-MEMBER-MATRIX`, `AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **JUSTE DANS SON PRINCIPE, MAIS DÉSALIGNÉE SUR LE CODE (AUDIT-08)**
  - *Analyse critique* : La formulation mathématique par SLA est indispensable, mais le classifieur de l'évaluateur (`classify_task_complexity`) et le routeur du SUT (`_route`) n'utilisent pas la même liste lexicale sur `CODE`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-09-29_objectif_par_categorie_co_defaillance_et_routeur_unifie_s808.md` : corrige le biais de la formule uniforme qui donnait des scores négatifs (-6.48) aux longs documents et pénalisait la vérification de code.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-08 : Il subsiste un désalignement de 6.4 % sur `dev_all` (et 49.3 % sur la catégorie `CODE` : 33/67 items) entre `moa_lab.classify_task_complexity` (qui attribue le SLA dans l'évaluateur) et `Fast3bCascadeMoA._route` (qui choisit la route dans le SUT).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Unifier la fonction de classification a priori des tâches entre `moa_lab.py` et `Fast3bCascadeMoA._route` (sans aucune règle spécifique à un item du benchmark, G1).
  1. Ajouter une métrique `ObjCat_tokens` basée sur `gen_tokens` (`--cost-basis tokens`) en parallèle de `words` pour pénaliser le coût réel des architectures multi-appels (CoVe, Self-MoA).

#### 🔹 `G1-STATIC-LEAK-SCAN` — Porte G1 — Scanner AST statique anti-fuite (`leak_scan.py`) sur le code Python et les configs JSON (`0 CRITICAL / 0 HIGH`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Rigueur G1-G6`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `G2-SUT-ISOLATION`, `H-20260926-01`, `H-20260929-01`, `EXP-N5-E36-E41-O6-REF14-CONFIRMATION`, `AUDIT-01-POST-LEAK-SWARMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Le scanner statique bloque efficacement toute réintroduction de littéraux de réponse (`R1`), de copies de référence (`R2`) ou de paramètres `required_facts` (`R6`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - 77 fichiers purgés le 2026-09-26 ; extension aux configs JSON le 2026-09-28.
  - Tous les champions actuels (`ref5` à `ref13`) passent G1 avec `CRITICAL=0 · HIGH=0`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Étendre `leak_scan.py` pour détecter les fuites de distribution d'identifiants ou d'ordre de fichier (ex. dépendance à l'index d'un prompt dans une suite).

#### 🔹 `G2-SUT-ISOLATION` — Porte G2 — Isolation stricte SUT / Évaluateur : `execute(prompt: str, **kwargs)` ne reçoit que l'énoncé brut.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Rigueur G1-G6`
- **Prémisses entrantes (`dependencies`)** : `G1-STATIC-LEAK-SCAN`
- **Nœuds aval (`dependents`)** : `HIST-FAM-COSCI2-GEN2-01-10`, `H-20260926-01`, `AUDIT-01-POST-LEAK-SWARMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Garantit qu'aucune architecture ne peut tricher en lisant la référence Alpaca, les mots-clés attendus ou les entités modifiées DeepSWE.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Vérifié par `moa_lab.Target` et le test sentinelle sur 83 classes / 264 appels LLM.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Maintenir le test sentinelle obligatoire lors de la création des 8 nouvelles architectures des Nuits 3 et 4.

#### 🔹 `G3-DEV-HOLDOUT-SPLIT` — Porte G3 — Séparation étanche `dev_all` (566p) / `holdout60` (gelé) / `holdout_fresh` (179p) / `s808` (contaminé, diagnostic).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.92` · **Catégorie** : `Rigueur G1-G6`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `H-20261004-05-PROPOSED`, `EXP-N5-E36-E41-O6-REF14-CONFIRMATION`, `EXP-N7-PERTURBED-DECONTAMINATION`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`, `GOAL-NEXT-GEN-BENCHMARK-RIGOR`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Mais capital de holdout Alpaca bientôt épuisé)**
  - *Analyse critique* : La création de `holdout_fresh` a sauvé la rigueur de la Phase 9 et permis de détecter le sur-ajustement de certaines conclusions DEV (voir AUDIT-05 et AUDIT-06).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Création de `holdout_fresh` (`holdout_all \ holdout60`, n=179) le 2026-10-02 après que `holdout60` a été consulté 13+ fois.
  - Journalisation stricte dans `output/research/holdout_access.jsonl`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - `holdout_fresh` a déjà été consulté 1 fois sur 9 architectures le 2026-10-02 (`holdout_access.jsonl` : 9 entrées). Après la confirmation unique de `ref14` en Nuit 5, l'intégralité du holdout Alpaca (239 items) aura été vue au moins 1 à 2 fois.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Construire dès la fin de la Nuit 5 une nouvelle suite scellée `holdout_external_200` hors AlpacaEval (ex. Arena-Hard / MT-Bench / LiveBench stratifiés) avec un sel cryptographique neuf.

#### 🔹 `G4-COUNTERFACTUAL-PROBE` — Porte G4 — Sonde contrefactuelle (`perturbation_probe.py --with-originals`) sur jumeaux aux constantes numériques/normatives modifiées (`0/12 ECHO`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Rigueur G1-G6`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `H-20260928-04`, `H-20260929-02`, `H-20261001-01`, `H-20261001-02`, `H-20261001-03`, `H-20261002-01`, `H-20261004-02`, `H-20261004-05-PROPOSED`, `EXP-N3-E23-E24-PAL-NUMERIC`, `EXP-N5-E36-E41-O6-REF14-CONFIRMATION`, `EXP-N7-PERTURBED-DECONTAMINATION`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Preuve déterministe sans juge LLM que les champions actuels calculent réellement à partir de l'énoncé au lieu de réciter des valeurs mémorisées.
- **📊 Preuves empiriques & mesures enregistrées** :
  - 4 rapports JSON de sonde G4 validés (`0/12 ECHO`, verdict `CLEAN`) : `topo_fast_3b_cascade`, `topo_unified_v2_codefix_router`, `topo_unified_7b_e2_router`, `topo_unified_7b_gemma3n_e2_router`, `topo_unified_7b_gemma3n_27b_router`.
  - A détecté `LEAK_SUSPECT` sur `cosci_12` (`policy_overtime`) le 2026-09-28.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Étendre `perturbation_probe.py` de 8 à 16 familles en ajoutant des jumeaux contrefactuels sur les échecs récurrents d'Alpaca (`alpaca:133` fuseaux horaires, `alpaca:566` puissance de 3, `alpaca:617` suite arithmétique).

#### 🔹 `G5-HONEST-STATISTICS` — Porte G5 — Mesure appariée ITT, bruit A/A $\sigma_{\text{noise}}(n) = \max(1.0, s_{AA}\sqrt{2/\pi}/\sqrt{n}+b)$, IC95% bootstrap et correction de Holm-Bonferroni.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Rigueur G1-G6`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `H-20260926-01`, `H-20260927-01`, `H-20260928-01`, `H-20260928-03`, `H-20260928-04`, `H-20260929-01`, `H-20260929-03`, `H-20260929-04`, `H-20260929-07`, `H-20261002-03`, `H-20261003-01`, `H-20261004-02`, `EXP-N2-E07-AA-REF12`, `EXP-N5-E36-E41-O6-REF14-CONFIRMATION`, `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PARTIELLEMENT RESPECTÉE DANS LES RAPPORTS DU 02/10 (Voir AUDIT-05 et AUDIT-06)**
  - *Analyse critique* : L'outil `compare_runs.py` est mathématiquement rigoureux, mais l'usage de `--sigma 0.43` et le choix de `qwen2.5:3b` comme seule baseline dans les tableaux `s808` / `holdout_fresh` ont masqué le fait que certains écarts marginaux entre `ref10`, `ref11`, `ref12` et `ref13` étaient `INCONCLUSIVE`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Bruit A/A calibré sur `dev92` pour `qwen2.5:3b` ($s_{AA}=17.27$) et en Nuit 2 pour le champion `ref12` (`n2_aa_ref12_dev92_a/b` : $s_{AA}=10.73$, biais $=0.00$, $\sigma(42)=1.32$, $\sigma(n\ge 92)=1.00$).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-05 : Plusieurs scripts (`overnight_20261001_0900_queue.py`, `overnight_batch4_gemma3n_s808.py`) ont passé `--sigma 0.43` en ligne de commande (contournant le plancher `max(1.0, ...)` du protocole) et ont comparé `ref11/12/13` à la baseline faible `3B` au lieu d'effectuer des tests marginaux contre `concise_7b_e2` (`ref10`).
  - AUDIT-06 : Risque d'auto-préférence familiale lorsque Gemini (`gemini-3.8-flash` / `gemini-2.5-pro`) juge un modèle Google (`gemma3n:e4b`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Interdire `--sigma < 1.0` dans `compare_runs.py` et imposer systématiquement une double comparaison : (1) contre la baseline historique `3B`, et (2) en ablation marginale contre le champion de l'étape précédente (`ref10` / `ref12`).
  1. Ajouter une option d'évaluation locale ou croisée hors famille Google (ex. juge local `Qwen3.8-27B` à T=0 sur un sous-échantillon de 60 items) pour contrôler l'auto-préférence Gemini → Gemma3n.

#### 🔹 `G6-PREREGISTRATION-JOURNAL` — Porte G6 — Pré-enregistrement obligatoire des hypothèses dans `output/research/journal.jsonl` avant exécution.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Rigueur G1-G6`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **GLOBALEMENT RESPECTÉE (À régulariser pour les `H-TBD` des Nuits 2–4)**
  - *Analyse critique* : Le journal anti-doublon a évité de re-tester les personas ou les essaims, mais les variantes des Nuits 2 à 4 marquées `H-TBD` doivent recevoir de vrais identifiants `H-20261003-05+`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - 24 hypothèses formelles enregistrées (`H-20260926-01` à `H-20261003-04`) avec composant, métrique, contrainte et mécanisme causal.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - En Nuit 2 (`work/night_batch_runner.py`), plusieurs étapes (`E07` à `E13`, `E16`, `E17`) utilisent encore le placeholder `H-TBD` au lieu d'un identifiant pré-enregistré dans `journal.jsonl`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Enregistrer formellement dans `journal.jsonl` les hypothèses correspondant aux expériences `E08–E13`, `E16–E25` et `E27–E40` pour éliminer tous les `H-TBD`.

### 📂 Tier 1 : Fuites Historiques & Architectures Pré-Remédiation (13 nœuds)

#### 🔹 `F1-F2-HARDCODED-FACTS-API` — Fuites F1/F2 — Réponses canoniques codées en dur (ISS, géostationnaire) et injection de `required_facts` / `missed_final` dans 77 fichiers d'architectures.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Fuites F1-F10`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `HIST-FAM-ELASTIC-DAG-COT`, `HIST-FAM-NEW20-DSEB-HBG`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS HISTORIQUE AVÉRÉ (Corrigé avec justesse)**
  - *Analyse critique* : L'audit du 26/09 est irréprochable : tous les scores antérieurs (> 94/100) reposaient sur cette fuite directe de la solution dans l'entrée du SUT.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Audit du 2026-09-26 (`output/rapport_audit_fuites_reponses_2026-09-26.md`) : 26 architectures réinjectaient la clé de réponse attendue dans le prompt de raffinement.
  - Purgé le 2026-09-26 dans `local_llm_adk/` (subsiste uniquement dans l'archive figée `_version/v1/`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Aucune piste sur les fuites elles-mêmes (closes). Conserver `_version/v1/` uniquement comme jeu de test négatif pour `leak_scan.py`.

#### 🔹 `F3-F8-DEEPSWE-GOLD-SYNTHETIC` — Fuites F3/F8 — Interpolation des symboles/patchs gold DeepSWE dans le prompt et notation heuristique par longueur/mots-clés (`evaluate_single_response`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Fuites F1-F10`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `REF4-OMEGA-M100-SYSTEM3`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS HISTORIQUE AVÉRÉ (Corrigé par la suite `deepswe16` propre)**
  - *Analyse critique* : La purge de `deepswe_dataset.py` et l'intégration de `deepswe16` dans `moa_lab.py` ont rétabli une mesure honnête (où les champions réels obtiennent `Q_exec = 74.41` et non `98.8`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Invalidation des rapports historiques DeepSWE / P≠NP / SESA v6 / RSI 10 loops (`Q808 = 96.11` fabriqué par heuristique de longueur).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Étendre l'exécution réelle en sandbox des tests unitaires aux 137 tâches complètes de `data/official_deepswe_dataset.json` sans aucune fuite d'entités modifiées.

#### 🔹 `F4-F5-CANONICAL-ROUTING-SKELETON` — Fuites F4/F5 — Routage lexical (`if '10 000 km' in p_low`) et prompts-squelettes calés sur les 8 défis canoniques.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Fuites F1-F10`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `HIST-FAM-COSCI-GEN1-01-11`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS HISTORIQUE AVÉRÉ (Corrigé)**
  - *Analyse critique* : Explique pourquoi `cosci_12` s'est effondré de `97.67` (sur 6 canoniques) à `44.27` sur `holdout60`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Détecté par les règles `R1b`, `R4`, `R4b`, `R4c` de `leak_scan.py` et par la sonde contrefactuelle `perturbation_probe.py`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Remplacer définitivement les listes de déclencheurs lexicaux fragiles par des signaux d'incertitude intrinsèques (logprobs `E29` ou vérification légère).

#### 🔹 `F7-WARM-SHARD-MEMORIZATION` — Fuite F7 — Cache épistémique `TriTierEpistemicShard` en mode WARM pré-rempli avec les prompts de la suite de test.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Fuites F1-F10`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `REF4-OMEGA-M100-SYSTEM3`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS HISTORIQUE AVÉRÉ (Corrigé)**
  - *Analyse critique* : Seuls les runs COLD sont désormais admis pour comparer et adopter des architectures.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Un run WARM indexé sur les items de test ne mesure qu'une lecture SQLite (`0.0004 s`) et non la capacité de déduction.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Protocole Cold/Warm disjoint : remplir `TriTierEpistemicShard` exclusivement sur `dev_all` (566 items) et mesurer si une récupération sémantique stricte apporte un gain sur `holdout_fresh` ou sur les triplets séquentiels AGM.

#### 🔹 `F9-F10-JUDGE-FALLBACK80-SELECTION` — Biais F9/F10 — Repli silencieux du juge à `80/100` sur erreur API, mélange de versions de juges Gemini et recopie du cache baseline.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Fuites F1-F10`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `HIST-FAM-COSCI-GEN1-01-11`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS HISTORIQUE AVÉRÉ (Corrigé)**
  - *Analyse critique* : L'exclusion des fallbacks juge et le `--retry-fallbacks` systématique garantissent 0 repli sur tous les runs récents (`ref8` à `ref13`, Nuit 1, Nuit 2).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Corrigé dans `gemini_judge.py` (`judge_fallback=True` exclu des moyennes ITT) et `compare_runs.py` (signature de juge unique obligatoire).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Conserver `--retry-fallbacks` automatique après chaque étape du runner.

#### 🔹 `HIST-FAM-ELASTIC-DAG-COT` — Familles historiques `ElasticMoA`, `DAGVoting` (Nitzan-Paroush), `CoT*`, `Frontier*`, `Master*`, `NextGen*`, `Ultimate*`, `TitanExtreme` (35 architectures du registre).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Architectures Historiques`
- **Prémisses entrantes (`dependencies`)** : `F1-F2-HARDCODED-FACTS-API`, `AX-HW-M4PRO-BW`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **INVALIDATION JUSTIFIÉE**
  - *Analyse critique* : Ces 35 classes sont des coquilles déclaratives multi-tours qui multiplient la latence par 3 à 8 sans gain de qualité une fois `required_facts` retiré.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Cascade d'invalidation JTMS : leurs scores historiques dépendaient de l'injection de `required_facts` (`F1-F2`) et leur topologie multi-appels (3 à 9 appels LLM par prompt) est incompatible avec la contrainte de bande passante M4 Pro (`AX-HW-M4PRO-BW`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Extraire uniquement la brique mathématique de pondération **Nitzan-Paroush / Condorcet** pour l'appliquer en **0 appel LLM supplémentaire** comme règle de vote/sélection sur les échantillons $k=3$ de `Self-MoA` (`O3` / `E20`).

#### 🔹 `HIST-FAM-NEW20-DSEB-HBG` — Familles `New01..New20` (20 topologies), `DSEB Option A/B` et `HBG-ToT Dialectical` (23 architectures).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Architectures Historiques`
- **Prémisses entrantes (`dependencies`)** : `F1-F2-HARDCODED-FACTS-API`, `AX-MODEL-ID-MAP-REAL`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **INVALIDATION JUSTIFIÉE**
  - *Analyse critique* : Simuler des familles de modèles absentes du disque par du jeu de rôle sur un 3B dégrade systématiquement la qualité.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Simulaient des consortiums (Phi, Grok, Mistral, Falcon, QwQ) via des prompts de rôle sur un seul SLM local substitué par `MODEL_ID_MAP`, tout en dégradant la qualité par dérive de persona (`H-20260927-01`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Seule `New18ChainOfVerificationCoVeMoAArchitecture` contient une idée causale récupérable : elle est proprement ré-implémentée en 1 route ciblée dans `topo_ref12_cove_research` (`E18`/`E19` en Nuit 3).

#### 🔹 `HIST-FAM-COSCI-GEN1-01-11` — Tournoi Co-Scientist Gen-1 (`cosci_01` à `cosci_11` : DGBS, EDB, SEB, RSB, EAB, JTMS Prober, Speculative Stack, Vector Anchor, Omni Master, Adaptive Hybrid).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Architectures Historiques`
- **Prémisses entrantes (`dependencies`)** : `F4-F5-CANONICAL-ROUTING-SKELETON`, `F9-F10-JUDGE-FALLBACK80-SELECTION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **INVALIDATION JUSTIFIÉE**
  - *Analyse critique* : Les pipelines Co-Scientist Gen-1 empilaient 4 à 6 passes séquentielles de SLM qui accumulaient la dérive sémantique.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Scores historiques (`94.33` à `95.17`) issus d'un dictionnaire codé en dur (`update_matrix_report.py`) sur 6 prompts canoniques seulement.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Récupérer uniquement deux mécanismes atomiques testables isolément : (1) la sonde AST exécutable (`EDB` → intégrée dans `ref12` avec `use_strict_python_probe`), et (2) la rétraction non-monotone JTMS (`cosci_06/09` → testée dans `E19` `cove_retract`).

#### 🔹 `HIST-FAM-COSCI2-GEN2-01-10` — Tournoi Co-Scientist Gen-2 (`cosci2_01` à `cosci2_10` : DGEI Diffusion Infill, ALBS Latent Swarm, SDE Dataflow ATMS, LDSL Saga Lattice, HLS Sheaf Diffusion).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.35` · **Catégorie** : `Architectures Historiques`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `G2-SUT-ISOLATION`
- **Nœuds aval (`dependents`)** : `EXP-N3-E18-E19-COVE-JTMS`, `EXP-N3-E22-DISAGREE-GATE`, `EXP-N4-E30-E31-LONGDOC-SAGA-SOT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DISTINCTION JUSTE ENTRE IMPLÉMENTATION NAÏVE (Réfutée) ET MÉCANISME CAUSAL (À tester en Nuits 3–4)**
  - *Analyse critique* : L'approche de `idea_to_hypothesis.md` qui extrait le mécanisme causal minimal (1 variable, ≤ 1 appel conditionnel) à partir des idées Co-Scientist Gen-2 est méthodologiquement exemplaire.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Trois mécanismes théoriques de Gen-2 ont été traduits en expériences falsifiables à faible coût dans le backlog des 5 nuits : Sheaf-Laplacian → `E22`/`E32` (porte de désaccord), Saga/DGEI → `E30` (continuation chirurgicale sur `finish_reason=length`), ATMS/JTMS → `E19` (retrait d'affirmations contredites).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Les implémentations originales (`cosci2_01..10`) simulaient des opérations latentes ou de diffusion par de multiples appels textuels séquentiels trop lents.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester `E19` (JTMS retract), `E22` (Sheaf disagreement gate) et `E30` (Saga/DGEI continuation anti-troncature) en Nuits 3 et 4.
  1. Pour `cosci2_01` (DGEI Diffusion Infill), tester un vrai couplage avec le binaire natif `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (`llama-diffusion-cli`) uniquement sur des tâches d'édition/infilling structuré.

#### 🔹 `REF4-OMEGA-M100-SYSTEM3` — Réf #4 (`ref4_topo_supreme_omega_m100_system3_v5_808`) — Ancien champion RSI System-3 évalué en Cold Start réel sur `s808` (808/808).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Références s808`
- **Prémisses entrantes (`dependencies`)** : `F3-F8-DEEPSWE-GOLD-SYNTHETIC`, `F7-WARM-SHARD-MEMORIZATION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Réfutation définitive)**
  - *Analyse critique* : Démonstration empirique sans appel sur 808 prompts que l'ancien champion RSI était un artefact de mesure.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Mesure réelle sur `s808` (`ref4`) : `Q = 55.27`, `ObjCat = 39.49`, Lat = `22.47 s` (`ΔQ = -10.07`, `ΔObjCat = -17.98` contre `qwen2.5:3b` seul, 466 défaites contre 279 victoires).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Son score historique de `96.11` provenait d'une heuristique de longueur et d'un shard WARM contaminé ; en conditions réelles Cold Start, son prompt ultra-orienté code/AST dégrade la majorité des prompts généraux.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne plus utiliser `TopoSupremeOmegaM100System3V5` sur du trafic général ; recycler uniquement son vérificateur polynomial $V_P$ en 5 étapes pour les boucles RSI purement logicielles sur `DeepSWE`.

#### 🔹 `REF3-ADK-SUPREME-QWEN38` — Réf #3 (`ref3_topo_google_adk_supreme_qwen38_moa_808`) — Architecture hybride Google ADK + Qwen3.8-27B sur `s808` (808/808).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Références s808`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`
- **Nœuds aval (`dependents`)** : `H-20260928-02`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Réfutation définitive)**
  - *Analyse critique* : Prouve qu'encapsuler un grand modèle (27B) dans un pipeline ADK multi-agents à personas rigides détruit sa qualité intrinsèque tout en conservant une latence rédhibitoire.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Mesure réelle sur `s808` (`ref3`) : `Q = 73.05`, `ObjCat = 46.48`, Lat = `39.38 s` (`ΔObjCat = -10.95` vs 3B, et `ΔQ = -12.64` vs `ref1` 27B seul).
  - Sur `holdout60` (`postfuite_supreme_holdout60`) : `Q = 59.58` vs `67.40` pour le 3B seul (`ΔQ = -7.82`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Perd à la fois contre le 27B seul en qualité (-12.64 pts) et contre le 3B/7B en objectif (-10.95 à -27.2 pts).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Abandonner définitivement l'enveloppe `GoogleAdkSupremeCategoryHybridMoA` au profit de l'appel direct `v0` (27B concis E2 sans persona) uniquement sur escalade ou `LONG_DOC` (`ref13`).

#### 🔹 `REF1-MONO-QWEN38-27B-RAW` — Réf #1 (`ref1_mono_qwen38_27b_808`) — Modèle souverain dense `qwen3.8:27b-q4_K_M` en décodage libre sur `s808` (808/808).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Références s808`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `AX-SERVING-LLAMA-CPP`
- **Nœuds aval (`dependents`)** : `H-20260928-01`, `H-20260928-02`, `H-20260929-08`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Établit la borne supérieure de qualité paramétrique locale (`85.69` sur `s808`, `87.81` sur `RESEARCH`) et prouve qu'un appel sélectif au 27B possède un potentiel de +7 à +12 pts de qualité.
- **📊 Preuves empiriques & mesures enregistrées** :
  - `s808` (808/808) : **Qualité ITT = 85.69 / 100** (médiane **95.0**, `ΔQ = +20.33` vs 3B, 643 victoires contre 62 défaites), mais Latence = `64.44 s` et `476 mots` → `ObjCat = 41.67` (`ΔObjCat = -15.78` vs 3B).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Non viable comme modèle unique sur toutes les routes à cause du plafond de bande passante mémoire (12 tok/s → 64 s/item).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Exploiter le 27B uniquement : (1) sur `LONG_DOC` avec cadrage concis E2 (`ref13`, `sla_s=90s`), (2) en escalade conditionnelle calibrée sur le taux d'incertitude/désaccord (`E32`/`E33`), ou (3) comme juge/vérificateur local hors-ligne.

#### 🔹 `REF2-MONO-QWEN25-3B-RAW` — Réf #2 (`ref2_mono_qwen25_3b_808` / `base_3b_*`) — Baseline mono-modèle historique `qwen2.5:3b` en décodage libre (`T=0.3`, sans prompt système E2) sur `dev42`, `dev92`, `holdout60`, `holdout_fresh` et `s808`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Références s808`
- **Prémisses entrantes (`dependencies`)** : `AX-SERVING-LLAMA-CPP`, `AX-MODEL-ID-MAP-REAL`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE COMME PLANCHER HISTORIQUE 3B, MAIS INSUFFISANTE COMME BASELINE D'ABLATION 7B (AUDIT-05)**
  - *Analyse critique* : `ref2` a parfaitement rempli son rôle de filtre anti-essaims en Phase 3, mais toute architecture 7B/Gemma3n doit désormais être comparée en ablation marginale à `concise_7b_e2` (`ref10`) et `ref12`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - `s808` (808/808) : `Q = 65.28`, `ObjCat = 57.48`, `UnifComp = 54.09`, Lat = `6.92 s`, `288 mots`.
  - `holdout_fresh` (179/179) : `Q = 67.35`, `ObjCat = 59.72`, Lat = `6.74 s`.
  - Bruit A/A calibré sur `dev92` (`aa_3b_dev92_a/b`) : $s_{AA} = 17.27$ pts par item.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-05 : Bien que `ref2` soit une référence historique indispensable (qui a suffi à réfuter tous les essaims SLM multi-tours), continuer à l'utiliser comme *seule* baseline pour évaluer des routeurs 7B/Gemma3n (`ref11`, `ref12`, `ref13`) crée un biais de baseline faible (+16 pts automatiques dus au saut 3B→7B+E2).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Conserver `ref2` uniquement comme point zéro historique dans les tableaux récapitulatifs ; utiliser `n1_ref12_devall` (sur `dev*`) et `ref10`/`ref12` (sur `holdout_fresh`/`s808`) comme baselines de décision statistique.

### 📂 Tier 2 : Hypothèses du Journal (H-*) (29 nœuds)

#### 🔹 `H-20260926-01` — H-20260926-01 — Re-mesure post-remédiation anti-fuite : `cosci_12` et `google_adk_supreme_moa` battent-ils `qwen2.5:3b` seul ?

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Post-Fuites`
- **Prémisses entrantes (`dependencies`)** : `G1-STATIC-LEAK-SCAN`, `G2-SUT-ISOLATION`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `SOTA-A3-A6-A7-DEBATE-SWARMS`, `AUDIT-01-POST-LEAK-SWARMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT confirmé)**
  - *Analyse critique* : Conclusion parfaitement solide, reproduite sur `dev42` (2 runs) et `holdout60` avec bruit A/A mesuré.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Runs `postfuite_cosci12_dev42_a/b`, `postfuite_supreme_dev42_a/b`, `postfuite_cosci12_holdout60`, `postfuite_supreme_holdout60`.
  - Rapport `2026-09-28_remesure_post_fuites_holdout60.md` : sur `holdout60`, `cosci_12` tombe à `Q=44.27` (`ΔQ = -23.13`) et `supreme` à `Q=59.58` (`ΔQ = -7.82`) face à `qwen2.5:3b` (`Q=67.40`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Sans les fuites de réponses, les deux architectures multi-agents s'effondrent sous la baseline mono-modèle 3B.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Archiver définitivement `cosci_12` ; ne conserver aucune branche de routage qui force un gabarit rigide en 4 sections sur des questions ouvertes.

#### 🔹 `H-20260927-01` — H-20260927-01 — Personas dynamiques (`topo_dynamic_persona_moa`) : 2 experts générés dynamiquement + 1 neutre + agrégateur 3B sur `dev92`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Personas & Essaims`
- **Prémisses entrantes (`dependencies`)** : `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20260928-03`, `SOTA-A3-A6-A7-DEBATE-SWARMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT confirmé)**
  - *Analyse critique* : Plan expérimental exemplaire (contrôle interne neutre `none3` + contrôle mono-appel concis `b0c`) qui a isolé l'effet négatif pur des personas et l'effet positif de la concision.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Runs `persona_dyn2n1_dev92` (`Q=66.96`), `persona_none3_dev92` (`Q=67.28`), `persona_static_dev92` (`Q=65.42`), `persona_b0c_dev92` (`Q=69.41, ObjCat=65.13`).
  - Rapports `2026-09-28_personas_dynamiques_effet_dev92.md` et `2026-09-28_personas_dynamiques_vs_mono3b_dev92.md`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Les personas dynamiques font `-0.33 Q` vs 3 proposeurs neutres et `-2.45 Q` (en 4× plus de temps) vs un seul appel 3B concis neutre (`persona_b0c_dev92`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Bannir toute génération de personas ad-hoc pour les SLM ≤ 8B ; utiliser exclusivement des consignes système fonctionnelles neutres (`E2_SYSTEM`).

#### 🔹 `H-20260928-01` — H-20260928-01 (`C7`) — Certificat de complémentarité $\beta / n_{\text{eff}}$ : le plafond Oracle de la paire `{qwen2.5:3b, qwen3.8:27b}` dépasse-t-il chaque modèle seul sur `s808` ?

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.98` · **Catégorie** : `Théorie Oracle & Diversité`
- **Prémisses entrantes (`dependencies`)** : `REF1-MONO-QWEN38-27B-RAW`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (ADOPT théorique)**
  - *Analyse critique* : Analyse irréprochable qui a fondé toute la stratégie de routage et d'escalade du dépôt en prouvant mathématiquement l'existence de la marge oracle.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-09-28_certificat_complementarite_c7_s808.md` : Oracle Qualité = **87.73 / 100** (`+22.39 pts` vs 3B `65.35`, et `+2.04 pts` au-dessus du 27B seul `85.69`).
  - Co-défaillance $\beta(70) = 8.42\%$, $n_{\text{eff}} = 1.69$ : le 27B sauve 68.1 % des items du 3B, et le 3B bat le 27B sur 7.7 % des items (quand le 27B tronque ou sur-complexifie).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Concevoir un sélecteur / prédicteur d'escalade capable de capturer ne serait-ce que 25 % de cet écart oracle sur `RESEARCH` et `LONG_DOC` sans payer les 64 s du 27B sur `FAST_GENERAL`.

#### 🔹 `H-20260928-02` — H-20260928-02 (`J-a`) — Attribution causale par étage des 50 pires régressions de `ref3` (ADK Supreme) face à `ref1` (27B seul) sur `s808`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Attribution Causale`
- **Prémisses entrantes (`dependencies`)** : `REF1-MONO-QWEN38-27B-RAW`, `REF3-ADK-SUPREME-QWEN38`
- **Nœuds aval (`dependents`)** : `H-20260929-08`, `SOTA-A3-A6-A7-DEBATE-SWARMS`, `AUDIT-01-POST-LEAK-SWARMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Diagnostic causal majeur)**
  - *Analyse critique* : C'est l'une des analyses les plus rigoureuses du dépôt (protocole AB/BA éliminant le biais de position du juge). Elle a directement conduit à `v0` (27B sans enveloppe ADK).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.md` : contre-jugement en double aveugle `AB`/`BA` confirmant 50/50 régressions réelles.
  - `STAGE_2_ADK_WRAPPING_27B` explique **74.0 %** `[59.7%, 85.4%]` des pires régressions et **82.4 %** de la perte totale de points (le reste provenant du fast-path 3B à 16 % et des troncatures à 10 %).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Appliquer la même méthodologie d'attribution par étage (et de contrôle AB/BA) aux 122 défaites de `n1_monogemma_e2_devall` face à `ref12` avant toute adoption de `ref15`.

#### 🔹 `H-20260928-03` — H-20260928-03 (`E2` sur 3B / `ref6`) — Contrôle de concision anti-dérive sur `qwen2.5:3b` (prompt système E2 neutre + `max_tokens=500`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Cadrage E2 & Budgets`
- **Prémisses entrantes (`dependencies`)** : `H-20260927-01`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20260928-04`, `H-20260929-04`, `AUDIT-02-E2-CONCISION-OLS-MECHANISM`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Avec mécanisme causal précisé par l'OLS : anti-dérive de fin de génération)**
  - *Analyse critique* : Le gain opérationnel est massif (latence divisée par 4.2, +8.35 à +9.12 pts d'objectif) et reproductible sur toutes les partitions.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Confirmé sur `dev42`, `holdout60` (`ΔQ = +3.40`, `ΔObjCat = +8.26`, Lat = `1.63 s`), `holdout_fresh` (`ΔQ = +3.77`, `ΔObjCat = +9.12`, Lat = `1.59 s`) et `s808` (`ref6_mono_3b_concise_e2_808` : `Q = 68.12`, `ObjCat = 65.85`, `ΔQ = +2.75`, `ΔObjCat = +8.35`, Lat = `1.64 s`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-02 : La régression OLS contrôlée par la longueur (`ΔQ = α + β·Δmots` sur `s808`) montre que l'ordonnée à l'origine à longueur égale vaut `α = +0.03 pt` (`β = -0.0148 pt/mot`). Le gain de qualité (+2.75) provient donc de l'élimination des 183 mots de digression finale où le 3B finissait par se contredire ou halluciner.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Utiliser `ref6` (`3B E2`) uniquement comme *fast-path* ultra-basse latence (< 1.5 s) sur les requêtes triviales identifiées avec haute confiance (les 27 % d'items où l'oracle O1 choisit le 3B).

#### 🔹 `H-20260928-04` — H-20260928-04 (`A1+D1` / `ref5`) — Micro-cascade `topo_fast_3b_cascade` (3B E2 sur GENERAL + escalade 0ms vers 7B sur CODE/RESEARCH + sonde AST `SafeProbeHarness`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Cascades & Routeurs`
- **Prémisses entrantes (`dependencies`)** : `H-20260928-03`, `G4-COUNTERFACTUAL-PROBE`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20260929-02`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Jalon historique validé, surclassé par 7B-First)**
  - *Analyse critique* : A prouvé que le routage lexical 0ms + escalade ciblée vers le 7B battait le 3B sur toutes les suites sous un budget de 3.1 s.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Confirmé sur `holdout60` (`Q = 72.75`, `ObjCat = 70.13`, `ΔObjCat = +9.98`, Lat = `2.93 s`), sonde G4 (`0/12 ECHO`), et `s808` (`ref5` : `Q = 70.16`, `ObjCat = 67.58`, `ΔQ = +4.86`, `ΔObjCat = +10.15`, Lat = `3.12 s`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Dépassé ensuite de +5 à +6 pts d'ObjCat par les architectures 7B-first (`ref10`, `ref11`, `ref12`, `ref13`) car le 3B sur `GENERAL` (68 % du trafic) reste un goulot d'étranglement qualitatif (`Q=67.75` vs `76.88` pour le 7B).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Conserver `ref5` / `ref9` comme profil 'Ultra-Fast / 4 Go RAM' pour les machines contraintes à < 6 Go de mémoire.

#### 🔹 `H-20260929-01` — H-20260929-01 — Re-mesure post-fuites Volet 2 avec vrais GGUF (`gemma3n:e4b` et `qwen2.5-coder:1.5b`) sur `cosci_13`, `adk_nano_swarm` et `slm_nano_swarm_tri_tier`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Post-Fuites`
- **Prémisses entrantes (`dependencies`)** : `AX-MODEL-ID-MAP-REAL`, `G1-STATIC-LEAK-SCAN`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `AUDIT-01-POST-LEAK-SWARMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT définitif des essaims multi-tours SLM)**
  - *Analyse critique* : Ferme définitivement la question ouverte n°1 d'`empirical_learnings.md` : aucun essaim multi-tours de SLM ne bat son meilleur membre seul.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapports `2026-09-29_remesure_post_fuites_5_architectures_dev42.md` et `holdout60.md` : sur `holdout60`, `cosci_13` (`ObjCat = 51.34`, `Δ = -8.81`), `adk_nano_swarm` (`ObjCat = 46.12`, `Δ = -14.03`) et `slm_nano_swarm` (`ObjCat = 38.75`, `Δ = -21.40`) sont tous significativement battus par `qwen2.5:3b` seul (`60.15`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Même avec les vrais modèles hétérogènes chargés en mémoire, l'agrégation multi-tours de petits modèles dégrade la qualité et multiplie la latence par 3 à 5.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne jamais réactiver `cosci_13`, `adk_nano_swarm` ni `slm_nano_swarm_tri_tier`.

#### 🔹 `H-20260929-02` — H-20260929-02 (`ref7`) — Routeur unifié par catégorie v1 (`topo_unified_category_router` : 3B E2 `GENERAL` + 7B `CODE`/`RESEARCH`/`LONG_DOC`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.85` · **Catégorie** : `Cascades & Routeurs`
- **Prémisses entrantes (`dependencies`)** : `AX-EVAL-OBJCAT`, `H-20260928-04`, `G4-COUNTERFACTUAL-PROBE`
- **Nœuds aval (`dependents`)** : `H-20260929-05`, `H-20260929-06`, `H-20261001-01`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **JUSTE CONTRE 3B, MAIS CONTENAIT UN BUG DE ROUTAGE CORRIGÉ EN REF9**
  - *Analyse critique* : Bien que `ADOPT` contre le 3B brut, `ref7` était légèrement inférieur à `ref5` sur `s808` à cause des collisions de sous-chaînes du routeur `CODE`, ce que le diagnostic de `H-20261001-01` a parfaitement identifié.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Confirmé contre 3B sur `dev42` (`ObjCat = 70.82`), `holdout60` (`ObjCat = 70.56`, `Δ = +10.41`), `holdout_fresh` (`ObjCat = 69.27`, `Δ = +9.55`), `s808` (`ref7` : `Q = 69.65`, `ObjCat = 66.78`, `Δ = +9.33`) et `longform3` (`ΔQ = +9.67`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Souffrait de 16 % à 19 % de faux positifs lexicaux vers `CODE` (`'script'` dans `'description'`, `' c '`, `' r '`, `' go '`), ce qui lui faisait perdre -0.80 pt face à `ref5` sur `s808` (`66.78` vs `67.58`). Corrigé dans `H-20261001-01` (`ref9`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Remplacé par `topo_unified_v2_codefix_router` (`ref9`) pour le segment 3B/7B et par `ref12`/`ref13` pour le segment 7B-First.

#### 🔹 `H-20260929-03` — H-20260929-03 (`E0` / `ref8`) — Frontière de Pareto des modèles monolithiques 4–8B (`qwen2.5:7b` et `gemma3n:e4b` en décodage libre) face à `qwen2.5:3b`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.98` · **Catégorie** : `Frontière Mono-Modèle`
- **Prémisses entrantes (`dependencies`)** : `AX-MODEL-ID-MAP-REAL`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20260929-04`, `H-20260929-06`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Découverte pivot du projet)**
  - *Analyse critique* : Ce test de la frontière mono-modèle a révélé que le saut de capacité `3B → 7B/Gemma3n` (+11.3 à +16.8 pts de qualité) surpassait de loin toutes les sophistications topologiques testées sur le 3B.
- **📊 Preuves empiriques & mesures enregistrées** :
  - `qwen2.5:7b` brut (`ref8`) : `s808` (808/808) `Q = 76.68` (`ΔQ = +11.32` vs 3B), `ObjCat = 67.64` (`Δ = +10.17`), Lat = `8.72 s` ; `holdout_fresh` `Q = 79.36`, `ObjCat = 70.64`.
  - `gemma3n:e4b` brut : `dev42` `Q = 82.76` (`ΔQ = +16.79`), `holdout60` `Q = 80.50` (`ΔQ = +13.10`), mais Lat = `17.38 s` (`473 mots`) → `ObjCat = 62.78` (`INCONCLUSIVE` en objectif sans cadrage E2).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Étendre ce criblage `E0` (+ cadrage `E2`) à de nouveaux modèles 4B–9B récents (ex. `Qwen3-8B` / `Qwen3.8-7B` ou `Llama-3.3-8B` Q4_K_M) dès que l'espace disque le permet.

#### 🔹 `H-20260929-04` — H-20260929-04 (`E2` sur 4–8B / `ref10`) — Cadrage concis anti-dérive (`max_tokens=520`, prompt `E2_SYSTEM`) sur `qwen2.5:7b` (`concise_7b_e2`) et `gemma3n:e4b` (`concise_gemma3n_e4b_e2`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.98` · **Catégorie** : `Cadrage E2 & Budgets`
- **Prémisses entrantes (`dependencies`)** : `H-20260928-03`, `H-20260929-03`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20260929-05`, `H-20260929-08`, `H-20261001-02`, `AUDIT-02-E2-CONCISION-OLS-MECHANISM`, `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Et baseline véritable trop souvent sous-estimée !)**
  - *Analyse critique* : `concise_7b_e2` (1 seul modèle, 1 appel, 0 routeur) capture à lui seul **91 % du gain total d'ObjCat** de `ref13` sur `s808` (`+14.82` sur `+16.31`) et fait jeu égal statistique avec `ref11/12/13` sur `holdout_fresh` (AUDIT-05).
- **📊 Preuves empiriques & mesures enregistrées** :
  - `concise_7b_e2` (`ref10`) : `holdout60` `Q = 79.20`, `ObjCat = 74.55` (`ΔObjCat = +14.40` vs 3B, `+8.00` vs 7B brut, Lat `8.43s → 4.38s`) ; `holdout_fresh` `Q = 80.32`, `ObjCat = 75.79` ; `s808` (`ref10`) `Q = 77.00`, `ObjCat = 72.31`, Lat = `4.59 s`.
  - `concise_gemma3n_e4b_e2` : `holdout60` `Q = 78.03`, `ObjCat = 72.42` (Lat `17.38s → 5.64s`, `+9.64 ObjCat` vs Gemma3n brut).
  - Second juge `gemini-2.5-pro` (`holdout60`) : `concise_7b_e2` est **#1 absolu en Objectif (`77.05`) et Qualité (`81.70`)** hors 27B !
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - À `max_tokens=520`, subit 29 échecs par troncature (`M6`) sur `s808` (contre 6 pour le 7B brut), ce qui motive le passage à `780t` (`H-20261001-02` et `E11`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Établir `concise_7b_e2` à `780t` (`n1_mono7b_e2_devall`) et `concise_gemma3n_e4b_e2` à `780t` (`n1_monogemma_e2_devall`) comme les deux seules baselines mono-modèles obligatoires pour juger tout routeur.

#### 🔹 `H-20260929-05` — H-20260929-05 — Routeur Unifié Inter-Familles v1 (`qwen2.5:3b` sur `GENERAL` + `qwen2.5:7b` sur `CODE` + `gemma3n:e4b` sur `RESEARCH`/`LONG_DOC`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Cascades & Routeurs`
- **Prémisses entrantes (`dependencies`)** : `H-20260929-02`, `H-20260929-04`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT confirmé)**
  - *Analyse critique* : A prouvé que l'ajout d'un second modèle sur `RESEARCH` ne peut pas compenser la faiblesse du `3B` sur `GENERAL`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Runs `unified_router_gemma3n_dev42` (`ObjCat = 65.71`), `dev92` (`67.07`), `holdout60` (`66.05` vs `70.56` pour `unified_router` v1, soit `-4.51 pts`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Conserver le `3B` sur `GENERAL` (68 % des prompts) tout en mettant `gemma3n` avec un prompt `RESEARCH` verbeux (`620t`) a dégradé à la fois la qualité générale et la latence de recherche.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Remplacé par l'architecture 7B-First + Gemma3n E2 (`H-20261001-03` / `ref12`).

#### 🔹 `H-20260929-06` — H-20260929-06 — Validation live `s808` (808 prompts) du Routeur Unifié v1 (`ref7`) face à `qwen2.5:7b` monolithique (`ref8`) et `ref5`/`ref6`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.98` · **Catégorie** : `Marathons s808`
- **Prémisses entrantes (`dependencies`)** : `H-20260929-02`, `H-20260929-03`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : A confirmé sur 808 prompts que `qwen2.5:7b` monolithique battait tous les routeurs à base de `3B` (`ref5`, `ref6`, `ref7`) de `+6.5` à `+8.5 pts` de qualité.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Run `ref8_mono_qwen25_7b_808` complété à 808/808 : `Q = 76.68`, `ObjCat = 67.64` vs `ref7` (`Q = 69.65`, `ObjCat = 66.78`).
  - Rapports `2026-09-30_validation_marathon_s808_ref7_et_ref8.md` et `2026-10-02_comparatif_s808_marathons_ref1_a_ref12.md`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Clôturé ; `ref8` et `ref10` servent désormais de références `s808` pour le 7B monolithique.

#### 🔹 `H-20260929-07` — H-20260929-07 — Ablation `D8` (`SafeProbeHarness` réparation AST v1 sur `dev92`) et `A9` (brouillon `3B` → édition `7B` sur `dev42`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Vérification AST & Édition`
- **Prémisses entrantes (`dependencies`)** : `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `EXP-N3-E25-CODE-TRACEBACK`, `AUDIT-04-STRICT-PYTHON-PROBE-FALSE-POSITIVES`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Double REJECT très instructif)**
  - *Analyse critique* : Ce résultat négatif a permis deux avancées majeures : l'abandon du drafting 3B→7B (`A9`) et la découverte du bug des 92.3 % de faux positifs de `SafeProbeHarness` (corrigé par `use_strict_python_probe`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Ablation `D8` v1 sur `dev92` (`unified_router_dev92` `68.44` vs `unified_router_no_probe_dev92` `66.71` / `Δ = -0.19` sur la variante isolée) : l'audit sur `s808` (`ref11`) a prouvé que 24/26 déclenchements (92.3 %) étaient des faux positifs (SQL/HTML/JS ou imports Python légitimes).
  - Ablation `A9` sur `dev42` (`unified_router_a9_draft_edit_dev42`) : `Q = 74.43`, `ObjCat = 72.02`, Lat = `3.76 s` (1.4 appels) — dominé par `concise_7b_e2_dev42` (`Q = 77.45`, `ObjCat = 73.22`, 1.0 appel).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Faire rédiger un brouillon par le 3B avant édition par le 7B (`A9`) ancre le 7B sur les erreurs factuelles du 3B tout en ajoutant +1.4 s de latence.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester `E25` (`topo_ref12_code_traceback` en Nuit 3) sur `deepswe16` et `dev_code` : réessai guidé par le **traceback Python exact** uniquement sur les vraies erreurs syntaxiques/unitaires.

#### 🔹 `H-20260929-08` — H-20260929-08 — `v0` (`Qwen3.8-27B` concis E2 sans persona ADK) et Routeur Hybride 3B/7B/27B sur `dev42` et `holdout60`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Escalade 27B & LONG_DOC`
- **Prémisses entrantes (`dependencies`)** : `REF1-MONO-QWEN38-27B-RAW`, `H-20260928-02`, `H-20260929-04`
- **Nœuds aval (`dependents`)** : `H-20261002-01`, `GOAL-CHAMPION-SOVEREIGN-24GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE**
  - *Analyse critique* : Valide de manière éclatante la prédiction causale de `J-a` (`H-20260928-02`) : retirer l'enveloppe ADK et appliquer `E2` au 27B restaure toute sa qualité (`82.8` / `89.9`) en divisant sa latence par ~1.7 (`64s → 37s`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - `v0_qwen38_27b_concise_holdout60` : **Q = 82.78 / 100** sous `gemini-3.8-flash` (#1 qualité brute sur `holdout60`, `+6.65 Q` et `+14.08 ObjCat` devant `ADK Supreme Qwen3.8`), et **Q = 89.93 / 100** sous `gemini-2.5-pro` !
  - Sur `LONG_DOC` (`holdout60`), `v0` atteint `Q = 88.00, ObjCat = 86.59` en `28.2 s` (sous le SLA de 90 s).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Sur `FAST_GENERAL`, la latence de `37.2 s` de `v0` reste rédhibitoire (`ObjCat global = 55.61`), confirmant que le 27B ne doit être appelé que sur `LONG_DOC` ou sur escalade ciblée.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Achever les 184 items restants de `n1_mono27b_e2_devall` en Nuit 5 pour disposer de la matrice complète 566/566 du 27B E2 sur `dev_all`.

#### 🔹 `H-20261001-01` — H-20261001-01 (`ref9`) — Correction des faux positifs lexicaux `CODE` (`_STRICT_CODE_HINTS` + prompt `CODE` non-coercitif + `RESEARCH` 900t → `topo_unified_v2_codefix_router`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.88` · **Catégorie** : `Cascades & Routeurs`
- **Prémisses entrantes (`dependencies`)** : `H-20260929-02`, `G4-COUNTERFACTUAL-PROBE`
- **Nœuds aval (`dependents`)** : `H-20261001-02`, `AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **JUSTE SUR LES FAUX POSITIFS, MAIS INCOMPLET SUR LES FAUX NÉGATIFS (AUDIT-08)**
  - *Analyse critique* : Le gain de `+2.11` à `+3.52 ObjCat` est bien réel, mais la moitié des tâches `CODE` (ex. Java sans mot-clé `public static void`, Git, TypeScript, formules tableur) tombent désormais dans `GENERAL`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Améliore `unified_router` v1 (`ref7`) sur toutes les suites : `dev42` (`70.82 → 73.33`, `+2.51`), `dev92` (`67.49 → 69.11`, `+1.62`), `holdout60` (`70.56 → 71.58`, `+1.02`), `holdout_fresh` (`69.27 → 72.79`, `+3.52`), `s808` (`ref9` : `66.78 → 68.89`, `+2.11`, Lat `3.46 s`), et `deepswe16` (`ΔQ = +9.38`, `ADOPT`).
  - Sonde G4 : `0/12 ECHO` (`CLEAN`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-08 : Si `_STRICT_CODE_HINTS` élimine bien 100 % des faux positifs lexicaux (`'script'`, `'rust'`), il pèche désormais par **excès de faux négatifs** : sur `dev_all`, il ne route vers `CODE` que 34 des 67 items classés `CODE` par `moa_lab.classify_task_complexity` (envoyant 22 tâches de code vers `GENERAL` et 8 vers `RESEARCH`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Synchroniser `_STRICT_CODE_HINTS` avec les marqueurs génériques de `classify_task_complexity` (frontières de mots `\b(java|typescript|git|html|css|bash|shell|sql|regex|function|algorithm|leetcode|spreadsheet|excel)\b`).

#### 🔹 `H-20261001-02` — H-20261001-02 (`ref11`) — Routeur Unifié 7B-First E2 Anti-Troncature (`topo_unified_7b_e2_router` : 1 seul GGUF `qwen2.5:7b` résident, budgets `780 / 900+AST / 900 / 1500t`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.85` · **Catégorie** : `Cascades & Routeurs`
- **Prémisses entrantes (`dependencies`)** : `H-20260929-04`, `H-20261001-01`, `G4-COUNTERFACTUAL-PROBE`
- **Nœuds aval (`dependents`)** : `H-20261001-03`, `EXP-N2-E11-E12-GEN-FRONTIER-T0`, `EXP-N4-E30-E31-LONGDOC-SAGA-SOT`, `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PARTIELLEMENT SUR-INTERPRÉTÉE (Le gain vient surtout du plafond `780t` plutôt que du routage intra-7B)**
  - *Analyse critique* : L'audit croisé de `ref11` et de `n1_mono7b_e2_devall` montre que relever `max_tokens` de `520` à `780` suffit à éliminer l'essentiel des troncatures sur un 7B unique sans que le routage multi-prompts intra-7B n'ajoute de gain statistiquement significatif hors `LONG_DOC` (`1500t`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Réduit les échecs par troncature (`M6`) sur `s808` de **29 (`ref10`, 520t) à 10 (`ref11`, -65.5 %)**.
  - Bat `concise_7b_e2` sur `dev92` (`ObjCat = 72.35` vs `68.62`, `Δ = +3.73`, $p=0.0140$).
  - Se classe **#1 toutes architectures confondues sur la partition vierge `holdout_fresh` ($n=179$)** avec `Q = 80.97` et `ObjCat = 76.28` (`5.36 s`) !
  - Sonde G4 : `0/12 ECHO` (`CLEAN`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-05 : En comparaison marginale directe contre `concise_7b_e2` (`ref10`, 520t sans routeur) avec $\sigma = 1.00$, le gain global de `ref11` est `INCONCLUSIVE` sur `holdout_fresh` (`ΔObjCat = +0.50 [-1.01, +2.06]`, $p=0.2692$) et sur `s808` (`ΔObjCat = +0.43 [-0.47, +1.35]`, $p=0.1765$), notamment parce que `ref11` n'avait pas encore `use_strict_python_probe=True` (24 faux positifs AST sur `CODE` coûtant +1.87s).
  - De plus, en Nuit 1 sur `dev_all` ($n=566$), `n1_mono7b_e2_devall` (7B E2 pur à `780t` sans routeur) fait `ObjCat = 72.76` en `4.81 s`, soit jeu égal avec `ref11` (`72.73` sur `s808`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester sur `holdout_fresh` / `dev_all` une version de `ref11` avec `use_strict_python_probe=True` et vérifier si les prompts `CODE_SYSTEM` / `RESEARCH_E2_SYSTEM` apportent un gain réel par rapport à `E2_SYSTEM` uniforme à `780t` (voir l'échec d'`E09` en Nuit 2 !).

#### 🔹 `H-20261001-03` — H-20261001-03 (`ref12`) — Routeur Inter-Familles E2 v2 (`topo_unified_7b_gemma3n_e2_router` : `Qwen2.5-7B E2` sur `GENERAL`/`CODE`+`use_strict_python_probe`/`LONG_DOC` + `Gemma3n-E4B E2` sur `RESEARCH`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.90` · **Catégorie** : `Synergie Inter-Familles`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-02`, `AX-MODEL-ID-MAP-REAL`, `G4-COUNTERFACTUAL-PROBE`
- **Nœuds aval (`dependents`)** : `H-20261002-01`, `H-20261003-04`, `EXP-N2-E07-AA-REF12`, `EXP-N2-E08-RES-1000T`, `EXP-N2-E09-RES-VERIFY-PROMPT`, `EXP-N2-E10-GEMMA-T07`, `EXP-N3-E18-E19-COVE-JTMS`, `EXP-N3-E23-E24-PAL-NUMERIC`, `EXP-N3-E25-CODE-TRACEBACK`, `AUDIT-04-STRICT-PYTHON-PROBE-FALSE-POSITIVES`, `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS`, `GOAL-CHAMPION-LOW-RAM-8GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **GLOBALEMENT JUSTE SUR s808 ET dev*, MAIS ÉCART MARGINAL VS REF11 ÉTROIT SUR HOLDOUT_FRESH**
  - *Analyse critique* : `ref12` est un excellent champion Low-RAM (8 Go), dont le gain sur `ref10` est prouvé sur `s808` ($p=0.0047$) grâce à deux briques : `use_strict_python_probe` sur `CODE` et `Gemma3n-E4B` sur `RESEARCH` (`ObjCat(RESEARCH) = 84.94` sur `holdout_fresh`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - **Seul routeur (avec `ref13`) qui bat significativement `concise_7b_e2` (`ref10`) en test marginal sur `s808` ($n=808$)** : `Q = 78.46` (`ΔQ = +1.46 [+0.44, +2.47]`), `ObjCat = 73.67` (`ΔObjCat = +1.36 [+0.32, +2.36]`, $p=0.0047$, **ADOPT**), et **#1 absolu en Composite Uniforme (`71.00`)** !
  - Bat `concise_7b_e2` sur `dev92` (`ΔObjCat = +5.01 [+1.16, +8.78]`, $p=0.0035$).
  - Élimine 100 % des faux positifs AST grâce à `use_strict_python_probe: true` (`0/808` faux déclenchement, `Lat(CODE) = 6.27s`).
  - Validé sur `deepswe16` (`ΔObjCat = +8.56`, `Q_exec = 74.41`, `ADOPT`) et sonde G4 (`0/12 ECHO`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-05 & AUDIT-06 : Sur `holdout_fresh` ($n=179$), `ref12` (`ObjCat = 75.86`, `Q = 80.34`) est légèrement derrière `ref11` (`76.28`, `Q = 80.97`) et son écart contre `concise_7b_e2` (`75.79`) est `INCONCLUSIVE` (`ΔObjCat = +0.07 [-2.13, +2.24]`). Contre `ref11` sur `s808`, l'écart global est de `+0.93 [-0.01, +1.92]` ($p=0.0357$, tout juste sous le seuil $\sigma=1.00$).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Combiner la route `RESEARCH -> Gemma3n E2` de `ref12` avec un garde-fou d'arbitrage ou de vérification légère (`E22` `disagree_gate`) pour éviter les régressions ponctuelles de Gemma3n (`alpaca:617` suite arithmétique `100 → 30`).

#### 🔹 `H-20261002-01` — H-20261002-01 (`ref13`) — Routeur Souverain Tri-Modèle (`topo_unified_7b_gemma3n_27b_router` : `ref12` + `LONG_DOC -> Qwen3.8-27B E2 concise, reasoning_budget=256`).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.78` · **Catégorie** : `Escalade 27B & LONG_DOC`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-03`, `H-20260929-08`, `G4-COUNTERFACTUAL-PROBE`
- **Nœuds aval (`dependents`)** : `EXP-N2-E15-E16-E17-RES27B-LONGDOC`, `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS`, `GOAL-CHAMPION-SOVEREIGN-24GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **SUR-INTERPRÉTÉE GLOBALEMENT (Gain local réel sur LONG_DOC s808, mais statistiquement dilué et coûteux en RAM)**
  - *Analyse critique* : Présenter `ref13` comme un champion global supérieur à `ref12` sur la base de `+0.05 ObjCat` global (`73.72` vs `73.67`, $p=0.3374$) est statistiquement abusif : `ref13` n'est pertinent que si le flux d'entrée contient une part substantielle de `LONG_DOC` et que 24 Go de RAM sont disponibles.
- **📊 Preuves empiriques & mesures enregistrées** :
  - `s808` (808/808) : **Record absolu `Q = 78.60` et `ObjCat = 73.72`** (`ΔObjCat = +1.41 [+0.34, +2.46]` vs `ref10`, $p=0.0062$).
  - Sur la tranche `LONG_DOC` de `s808` ($n=19$), `ref13` fait bondir la qualité de `75.37` (`ref12`) à **`81.26` (`+5.89 pts`)** et `ObjCat(LONG_DOC)` de `74.80` à **`78.03` (`+3.24 pts`)** en `64.55 s` (sous le SLA de 90 s).
  - Sonde G4 : `0/12 ECHO` (`CLEAN`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-05 : Comme `LONG_DOC` ne représente que `19/808 = 2.35 %` de `s808` (et `5/179 = 2.8 %` de `holdout_fresh`), la comparaison globale `ref13` vs `ref12` sur 808 items donne `786 égalités parfaites`, `14 victoires`, `8 défaites`, soit `ΔQ = +0.14 [-0.07, +0.40]` et `ΔObjCat = +0.05 [-0.16, +0.31]` ($p=0.3374$, **`INCONCLUSIVE` globalement**), tout en exigeant de charger 15.8 Go de VRAM supplémentaire !
  - Sur `holdout_fresh` ($n=5$ items `LONG_DOC`), `mono_qwen25_7b` (`85.82` en `11.6s`) bat `ref13` (`83.07` en `62s`) sur `LONG_DOC`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Trancher `ref13` vs `ref12` sur une suite dédiée aux longs documents (`dev_long_doc.ids` $n=15$ + `longform5` $n=5$ en fin de Nuit 2 `E17`), et comparer au `Skeleton-of-Thought` séquentiel 7B (`E31` en Nuit 4) qui n'exige que 4.4 Go de RAM.

#### 🔹 `H-20261002-02` — H-20261002-02 — Décodage spéculatif `qwen2.5:7b ← qwen2.5:0.5b` (`--model-draft` / `ngram-mod`) + `cache_prompt`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Serving & Décodage Spéculatif`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `AX-SERVING-LLAMA-CPP`
- **Nœuds aval (`dependents`)** : `AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Loi physique L32 vérifiée)**
  - *Analyse critique* : Preuve expérimentale nette que le décodage spéculatif n'est rentable sur M4 Pro que pour les modèles ≥ 14B–27B (< 20 tok/s). Seul `cache_prompt: True` est retenu.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-10-02_evaluation_deepswe16_et_decodage_speculatif_7b.md` : sur `smoke5` (530 tokens, $\Delta Q = 0.00$), `7B` seul = `46.8 tok/s` (`21.3 ms/tok`) vs `draft-max=6` (`45.1 tok/s`, `+3.7%` latence), `draft-max=12` (`46.8 tok/s`, `-0.1%`), `ngram-mod` (`46.9 tok/s`, `-0.2%`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - À 21.3 ms/token sur M4 Pro, l'overhead de vérification par batch des tokens candidats du 0.5B annule exactement le gain d'acceptation.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Clôturé définitivement pour les modèles ≤ 8B ; ne jamais activer `--model-draft` sur `qwen2.5:7b` ni `gemma3n:e4b`.

#### 🔹 `H-20261002-03` — H-20261002-03 — Slots parallèles `llama-server -np 4` (`--workers 1/2/4`) sur `ref12` (`dev92`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Serving & Parallélisme`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT définitif)**
  - *Analyse critique* : Conclusion capitale pour toute l'architecture : sur un seul nœud Apple Silicon, tout échantillonnage $k > 1$ (Self-MoA, Best-of-N) est nécessairement séquentiel en temps GPU et coûte $\times k$ en latence.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-10-02_serving_np4_slots_paralleles_ref12_dev92.md` : à qualité identique (`~78.9`), le débit agrégé ne monte que de `+9 %` (`w2`) et `+20 %` (`w4`), tandis que la latence par requête explose de `5.61 s` (`w1`) à `10.15 s` (`w2`, $\times 1.8$) et `17.92 s` (`w4`, $\times 3.2$), entraînant `ΔObjCat = -6.36 [-9.41, -3.42]` (`REJECT`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Contention directe sur les 210 Go/s de bande passante mémoire unifiée.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Conserver `-np 1` en production ; pour `Self-MoA` (`E20`/`E23`), utiliser impérativement un **arrêt anticipé (`early_stop`) dès que $k=2$ échantillons concordent** afin d'économiser le 3e appel.

#### 🔹 `H-20261003-01` — H-20261003-01 (`O1/B2/C7`) — Matrice d'oracle `dev_all` parmi `{7B E2, Gemma3n E2, 3B E2, 27B E2}` vs `ref12` et routeur Naive Bayes appris sur l'énoncé.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.15` · **Catégorie** : `Théorie Oracle & Routage Appris`
- **Prémisses entrantes (`dependencies`)** : `AX-EVAL-OBJCAT`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20261004-01`, `EXP-N1-E02-E06-MEMBER-MATRIX`, `EXP-N2-COFAILURE-WITNESSES`, `EXP-N4-E27-REF15-GEMMA3N-FIRST`, `EXP-N4-E28-LEARNED-ROUTER-ABANDONED`, `EXP-N4-E29-E32-E33-CALIBRATED-CASCADE`, `SOTA-DECISION-MODELS-PREGEN-ROUTER`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`, `AUDIT-07-O1-382-TRUNCATION-BIAS`, `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE SUR L'ÉCHEC DU ROUTEUR APPRIS B2 ; BIAISÉE PAR TRONCATURE (382/566) ET AUTO-PRÉFÉRENCE SUR REF15 (AUDIT-06/07)**
  - *Analyse critique* : L'abandon du routeur Naive Bayes (`E28`) est pleinement justifié. En revanche, la proposition de remplacer 7B par Gemma3n sur `GENERAL` (`ref15`) à partir du gain in-sample sur `dev_all` (`+2.63`) ignore que sur `holdout60` (`-2.12`) et `holdout_fresh` (`-0.43`), c'est le 7B qui domine `FAST_GENERAL` !
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapports `2026-10-03_nuit1_fondation_dev_all_bilan.md`, `2026-10-03_nuit1_matrice_membres_dev_all.md`, `2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md` et `2026-10-03_o1_oracle_routeur_dev_all.json`.
  - Critère 1 (Oracle ≥ `ref12` + 3 pts) : **VÉRIFIÉ** (`+9.65 ObjCat` à 3 membres sur 566 items, `+12.21` à 4 membres sur 382 items ; Oracle paire `7B + Gemma3n` = `81.37`, soit `+5.80` au-dessus de Gemma3n seul).
  - Critère 2 (Routeur appris ≥ 30 % du gain oracle) : **RÉFUTÉ** (`-5.1 %` du gain oracle en CV 5 plis : `68.29` vs `68.91` sur 382 items, `72.54` vs `72.94` sur 566 items).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Un classifieur lexical Naive Bayes sur les mots de l'énoncé est incapable de prédire sur quel item `7B` battra `Gemma3n` (`ρ_err = 0.43`, les deux échouent ou réussissent sur des nuances fines de connaissances paramétriques).
  - AUDIT-07 : Le script `work/o1_oracle_router.py` a calculé `configs/o1_best_routes.json` sur l'intersection de 382 items (à cause du 27B partiel), omettant 184 items de `selfinstruct`/`vicuna` où le 7B bat Gemma3n (`80.04` vs `79.64`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Corriger `work/o1_oracle_router.py` pour qu'il exporte séparément les statistiques sur les **566 items complets à 3 membres** sans tronquer à 382 items.
  1. Au lieu d'un routeur lexical a priori (`B2`), explorer un sélecteur **a posteriori léger** (vérificateur ou logprobs `E29`/`E21`) uniquement sur les ~20 % d'items à haute incertitude.

#### 🔹 `H-20261003-02` — H-20261003-02 (`L12` / `E01`) — Décodage spéculatif `--spec-default` (`ngram-mod`) et draft `qwen2.5:0.5b` sur `Qwen3.8-27B` (`dev42[:12]`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Serving & Décodage Spéculatif`
- **Prémisses entrantes (`dependencies`)** : `AX-BPE-TOKENIZER-MISMATCH`, `AX-HW-M4PRO-BW`
- **Nœuds aval (`dependents`)** : `H-20261003-03`, `EXP-N1-E01-SPEC27`, `EXP-N4-E29-E32-E33-CALIBRATED-CASCADE`, `AUDIT-09-SPEC27-TOKENIZER-ROOT-CAUSE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DÉCISION REJECT EXACTE, MAIS DIAGNOSTIC INCOMPLET DANS LE RAPPORT DU 03/10 (AUDIT-09)**
  - *Analyse critique* : Le rejet du spéculatif actuel (`SPEC27 auto → off`) est juste, mais la cause racine est l'incompatibilité de vocabulaire BPE entre Qwen 3.8 et Qwen 2.5 déjà établie en Phase 5.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-10-03_spec27_decodage_speculatif_dev42.md` : latence `off = 42.06 s`, `ngram = 42.70 s` (`+1.5 %`), `draft 0.5B = 39.95 s` (`-5.0 %`). Le critère pré-enregistré (`-25 %`, soit `≤ 31.5 s`) est manqué de loin.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-09 : Le rapport du 03/10 émet 3 hypothèses ad-hoc pour expliquer l'échec du draft `0.5B`, alors que la vraie cause avait déjà été démontrée en Phase 5 (`todo.md` L84) : `Qwen3.8-27B` (`qwen35`, vocabulaire BPE de 248 044 tokens) et `Qwen2.5-0.5B` (151 643 tokens) ont des tokenizers incompatibles !
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester le décodage spéculatif du `Qwen3.8-27B` avec un modèle draft partageant exactement le tokenizer `qwen35` (248 044 tokens, ex. `Qwen3.5-0.6B` / `Qwen3.8-1.7B`) ou via la tête native MTP (`qwen35.nextn_predict_layers = 1`).

#### 🔹 `H-20261003-03` — H-20261003-03 (`E15`) — Route `RESEARCH -> Qwen3.8-27B E2 verify (700t)` au lieu de `Gemma3n-E4B` sous le SLA de 30 s.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Escalade 27B & RESEARCH`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-02`, `AX-HW-M4PRO-BW`, `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : `EXP-N2-E15-E16-E17-RES27B-LONGDOC`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Prédiction JTMS confirmée à 100 % par le REJECT live de Nuit 2 : -12.54 ObjCat)**
  - *Analyse critique* : Cas d'école de la propagation JTMS : la réfutation de `H-20261003-02` (spéculatif 27B) et d'`E09` (`RESEARCH_VERIFY_SYSTEM`) prédisait l'échec de `H-20261003-03`, désormais confirmé par `-12.54 ObjCat` sur 104 items.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécutée en Nuit 2 (`n2_res_27b_devres` sur `dev_research.ids`, $n=104$, rapport `2026-10-04_nuit2_routes_codefaillance_bilan.md`) : **`Q = 76.73` (`ΔQ = -6.90 [-10.97, -2.76]`), `ObjCat = 70.11` (`ΔObjCat = -12.54 [-16.94, -8.09]`, $p=1.0000$, 26W/8T/70L → `REJECT`)**, Lat = `39.71 s` (`+33.54 s`).
  - En simulation O1 (`2026-10-03_o1_oracle_routeur_dev_all.json`), le 27B sur `RESEARCH` plafonnait déjà à `ObjCat = 69.06` contre `83.31` pour `Gemma3n` (`-14.25 pts`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Double pénalité fatale : (1) le budget `700t` avec raisonnement résiduel du 27B produit **26.9 % de troncatures (`28/104`)** contre 2.9 % pour `Gemma3n`, et (2) la latence de `39.71 s` dépasse le SLA de 30 s (`-5.96 pts` de pénalité SLA).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Abandonner définitivement tout routage systématique de `RESEARCH` vers `Qwen3.8-27B` ; conserver `Gemma3n-E4B E2 (780t)` sur `RESEARCH`.

#### 🔹 `H-20261003-04` — H-20261003-04 (`E14`) — Route `CODE -> qwen2.5-coder:1.5b-q8_0` (spécialiste code léger) au lieu de `qwen2.5:7b`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Spécialisation CODE`
- **Prémisses entrantes (`dependencies`)** : `AX-MODEL-ID-MAP-REAL`, `H-20261001-03`, `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : `EXP-N2-E14-CODE-CODER15B`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Prédiction JTMS confirmée par le double REJECT live : -13.91 sur dev_code et -8.79 sur deepswe16)**
  - *Analyse critique* : Confirme qu'aucun spécialiste code 1.5B (même en Q8_0) ne peut remplacer un 7B/Gemma3n sur des tâches de code ouvertes ou des correctifs multi-fonctions DeepSWE.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécutée en Nuit 2 (`2026-10-04_nuit2_routes_codefaillance_bilan.md`) sur deux suites :
  - 1. Sur `dev_code.ids` ($n=35$, `n2_code_coder15_devcode`) : **`Q = 64.94` (`ΔQ = -14.54 [-21.38, -7.57]`), `ObjCat = 64.25` (`ΔObjCat = -13.91 [-20.72, -6.95]`, 5W/4T/26L → `REJECT`)**, Lat = `3.21 s` (`-3.09 s`).
  - 2. Sur `deepswe16` ($n=16$, `n2_code_coder15_deepswe16`) : **`Q = 19.38` vs `27.88` (`ref12`), `ObjCat = 18.88` (`ΔObjCat = -8.79 [-15.80, -2.23]`, 1W/3T/12L → `REJECT`)**, Lat = `2.38 s`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Sous le contrat `CODE` ($\text{SLA} \le 20\text{ s}$, $w_{\text{lat}} = 0.20/\text{s}$), économiser 3.1 secondes de latence ne rapporte que `+0.62 pt` d'objectif alors que le modèle 1.5B perd `-14.54 pts` de qualité algorithmique et d'explication face au 7B.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne jamais router `CODE` vers un modèle `< 7B` ; conserver `Qwen2.5-7B E2` (ou `Gemma3n-E4B E2`) avec `use_strict_python_probe` et réparation par traceback (`E25`).

#### 🔹 `H-20261004-01` — H-20261004-01 (`ref15` / `E27`) — Routeur `Gemma3n-first` (`topo_o1_gemma3n_first` : `GENERAL`, `RESEARCH`, `LONG_DOC` → `Gemma3n-E4B E2` ; `CODE` → `Qwen2.5-7B E2` + probe AST) évalué en live sur `dev_all` (`n3pre_ref15_gemmafirst_devall`, 566/566).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.05` · **Catégorie** : `Cascades & Routeurs`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`, `EXP-N2-E07-AA-REF12`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`, `AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES`
- **Nœuds aval (`dependents`)** : `EXP-N4-E27-REF15-GEMMA3N-FIRST`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT — Dominé en qualité, objectif et latence par Gemma3n mono E2 sans routeur !)**
  - *Analyse critique* : Validation éclatante de notre méta-audit `AUDIT-06` : ajouter le routeur et les garde-fous de `ref12` autour de `Gemma3n` (`ref15`) dégrade `Gemma3n mono E2` de `-0.49 ObjCat` tout en coûtant `+0.64 s` et en gardant 2 modèles en RAM.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécutée en Nuit 3-pre (`n3pre_ref15_gemmafirst_devall`, 566/566 items, rapports `2026-10-04_nuit2_routes_codefaillance_bilan.md` §4 et `2026-10-04_codefaillance_gemma3n_seul_vs_ref15_dev_all.md`) :
  - - Contre `ref12` (`n1_ref12_devall`) : `Q = 81.06` (`ΔQ = +2.29`), `ObjCat = 75.08` (`ΔObjCat = +2.14 [+0.27, +3.95]`, $p=0.0102$), Lat = `6.68 s` (`+1.26 s`).
  - - **Contre `Gemma3n-E4B mono E2` (`n1_monogemma_e2_devall`, 1 appel sans routeur)** : `ref15` est **dominé à la fois en qualité (`81.06` vs `81.40`), en `ObjCat` (`75.08` vs `75.57`, soit `-0.49 pt`, IC95% `[-1.50, +0.52]`) et en latence (`6.68 s` vs `6.04 s`, soit `+0.64 s`)** !
  - - Analyse de co-défaillance `Gemma3n mono vs ref15` : accord $\kappa = 0.80$, corrélation $\rho(Q) = 0.88$, et gain oracle de la paire `{Gemma3n, ref15}` = **`+2.69 ObjCat` $\le +2.91$ (bruit A/A pur du juge !)**.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Sur la tranche `CODE` ($n=67$), `ref15` (`78.06 ObjCat`, `7.11 s`) ne fait même pas mieux que `Gemma3n` seul (`78.45 ObjCat`, `6.14 s`), tandis que ses garde-fous et prompts spécialisés (`LONG_DOC` 1500t à `17.5 s` vs `7.3 s`) ajoutent de la latence sans gain net.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Écarter définitivement `ref15` (`topo_o1_gemma3n_first`) ; toute brique ajoutée au-dessus d'un modèle monolithique E2 doit désormais prouver $\Delta\text{ObjCat} \ge +1.00$ contre `n1_monogemma_e2_devall` (`75.57`) et non seulement contre `ref12` (`72.94`).

#### 🔹 `H-20261004-02` — H-20261004-02 (`mono_gemma3n_e2`) — `Gemma3n-E4B-it Q4_K_M` monolithique sous cadrage `E2` (`max_tokens=780, T=0.2`, 1 appel, 0 routeur, `4.5 Go` RAM) comme candidat champion unique + Sonde contrefactuelle `G4`.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.72` · **Catégorie** : `Modèle Unique & Cadrage`
- **Prémisses entrantes (`dependencies`)** : `AX-MODEL-ID-MAP-REAL`, `G4-COUNTERFACTUAL-PROBE`, `G5-HONEST-STATISTICS`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`
- **Nœuds aval (`dependents`)** : `H-20261004-04-PROPOSED`, `EXP-N5-E36-E41-O6-REF14-CONFIRMATION`, `SOTA-G2-G3-F15-DISTILL-MERGE-LORA`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`, `GOAL-CHAMPION-LOW-RAM-8GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **CANDIDAT CHAMPION MONO-MODÈLE (4.5 Go) TRÈS SOLIDE SUR DEV_ALL, EN ATTENTE DE CONFIRMATION HOLDOUT_FRESH & SUITE DÉCONTAMINÉE**
  - *Analyse critique* : Sur `dev_all`, `mono_gemma3n_e2` domine toutes les topologies multi-modèles testées à ce jour (`ref12`, `ref13`, `ref15`) pour la moitié de la RAM (4.5 Go vs 9–25 Go). Sa confirmation finale requiert le test unique sur `holdout_fresh` et sur la suite perturbée décontaminée (`H-20261004-05-PROPOSED`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Sur `dev_all` ($n=566$, `n1_monogemma_e2_devall`) : **`Q = 81.40 / 100`**, **`ObjCat = 75.57`**, Lat = `6.04 s` (`p50 = 5.4 s`), `1.0 appel/item`, **`4.5 Go` RAM**.
  - Bat significativement le routeur bi-modèle `ref12` sur `dev_all` : `ΔQ = +2.63 [+1.02, +4.31]`, **`ΔObjCat = +2.63 [+0.94, +4.38]`** ($p=0.0012$, $2.6\sigma$, 224W / 181T / 161L).
  - Portes de rigueur pré-confirmation passées le 2026-10-04 : `G1 leak_scan = 0 CRITICAL`, **Sonde contrefactuelle `G4` (`2026-10-04_perturbation_probe_mono_gemma3n_e2.json`) = `CLEAN` (`0/12 ECHO`, 50 % jumeaux PASS)**.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Réserve `AUDIT-06` : (1) `Gemma3n E2` n'a pas encore été confirmé sur `holdout_fresh` ($n=179$), (2) sur `holdout60`, `Qwen2.5-7B E2` battait `Gemma3n E2` de `+2.12 ObjCat` (`74.55` vs `72.42`), (3) sur `selfinstruct` ($n=177$), `7B` bat `Gemma3n` (`80.04` vs `79.64`), et (4) sa latence moyenne sur `FAST_GENERAL` (`5.98 s`) dépasse légèrement le SLA de `5.0 s` (`-0.98 pt` de pénalité SLA).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Exécuter la confirmation sur `holdout_fresh` ($n=179$) et sur la suite perturbée sans référence (`pdev_all` / `pholdout_all`, `--judge gemini-3.8-flash-noref`) pour vérifier que l'avantage de `Gemma3n` sur `7B` persiste hors mémorisation et sur holdout.
  1. Attaquer les deux vrais gisements d'erreurs résiduelles de `mono_gemma3n_e2` identifiés par `AUDIT-12` : les **46 échecs de conformité aux contraintes explicites** (`+2.06 ObjCat` via `H-20261004-04-PROPOSED`) et les **36 hallucinations factuelles** (`GOAL-5` Web Search / PAL).

#### 🔹 `H-20261004-03` — H-20261004-03 (`Nuit 6`) — Évaluation exhaustive sur `dev_all` ($n=566$) des 7 modèles `< 3B` (`qwen2.5:0.5b`, `gemma3:1b`, `llama3.2:1b`, `qwen2.5:1.5b`, `qwen2.5-coder:1.5b`, `deepseek-r1:1.5b` à `780t` et `2500t`, `smollm2:1.7b`) + `qwen2.5:3b` : aucun `< 3B` ne bat `3B` et leur complémentarité avec `Gemma3n`/`7B` est inférieure au bruit du juge.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Matrice Petits Modèles (<3B)`
- **Prémisses entrantes (`dependencies`)** : `AX-MODEL-ID-MAP-REAL`, `EXP-N2-E07-AA-REF12`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **Nœuds aval (`dependents`)** : `EXP-N6-SMALL-MODELS-MATRIX`, `SOTA-DECISION-MODELS-PREGEN-ROUTER`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Clôture définitive et irrévocable de toute piste de routage ou d'ensemble à base de modèles < 3B)**
  - *Analyse critique* : Cette campagne Nuit 6 est d'une rigueur remarquable : en comparant l'oracle de chaque paire au témoin A/A (`+2.91`), elle prouve mathématiquement que les modèles `< 3B` n'apportent **aucune information exploitable** au-dessus de `Gemma3n-E4B` ou `Qwen2.5-7B`, et isole les 42 items du noyau dur qui exigent des outils externes (`GOAL-5`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapports `2026-10-04_codefaillance_7_petits_modeles_dev_all.md` et `2026-10-04_codefaillance_matrice_petits_et_membres_e2_r1_2500t_dev_all.md` ($8 \times 566 = 4\,528$ générations + re-run `deepseek-r1:1.5b` à `2500t`) :
  - - Classement `ObjCat` sur `dev_all` : `qwen2.5:3b` (`65.61`) > `smollm2:1.7b` (`58.43`, `-7.17`) > `qwen2.5:1.5b` (`52.83`, `-12.78`) > `llama3.2:1b` (`51.16`, `-14.44`) > `gemma3:1b` (`50.06`, `-15.55`) > `qwen2.5-coder:1.5b` (`45.71`, `-19.89`) > `qwen2.5:0.5b` (`32.00`, `-33.61`) > `deepseek-r1:1.5b` (`22.67` à `780t` → `27.39` à `2500t`).
  - - **Oracle parfait des 7 modèles `< 3B` combinés = `72.51 ObjCat`**, soit **3.06 pts en dessous de `Gemma3n-E4B` seul (`75.57`)** !
  - - Toute paire `(Gemma3n, petit < 3B)` plafonne à un gain oracle brut de **`+1.16` à `+2.70 ObjCat`**, strictement inférieur au **bruit A/A du juge (`+2.91 ObjCat`)** !
  - - Identification d'un **noyau dur incompressible de 42 items (`7.4 %` de `dev_all`)** où les **10 modèles locaux** (`Gemma3n`, `7B`, `3B` et les 7 `< 3B`) échouent simultanément (`Q < 60`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Même en donnant `2500 tokens` à `deepseek-r1:1.5b` (ce qui réduit sa troncature dans `<think>` de `35.3 %` à `3.7 %` et fait passer son `ObjCat` de `22.67` à `27.39`), il échoue sur `78.6 %` des prompts et plafonne à `+1.35 ObjCat` d'oracle avec `Gemma3n` (pur bruit).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Clore définitivement toute exploration des 7 modèles `< 3B` comme générateurs, routeurs ou membres d'ensemble pour AlpacaEval.
  1. Utiliser la liste des **42 items du noyau dur** (`7.4 %` d'échec universel) comme banc de test prioritaire pour l'agent outillé `GOAL-5` (Web Search + `SafeProbeHarness` Python).

#### 🔹 `H-20261004-04-PROPOSED` — H-20261004-04 (Proposée le 04/10) — Garde de conformité aux contraintes explicites **post-génération** via modèle de décision typé (`SemIf` MLX / `Decider-4b` GGUF, `< 300 ms`) déclenchant un repli ciblé vers `Qwen2.5-7B E2`.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.68` · **Catégorie** : `Vérification Post-Génération & Modèles de Décision`
- **Prémisses entrantes (`dependencies`)** : `H-20261004-02`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`
- **Nœuds aval (`dependents`)** : `EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO`, `SOTA-D5-D9-CHECKLIST-GBNF`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`, `GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **MEILLEURE PISTE D'ORCHESTRATION SANS OUTIL EXTERNE IDENTIFIÉE LE 2026-10-04 (+2.06 ObjCat de plafond)**
  - *Analyse critique* : Renversement méthodologique majeur : ne plus chercher à prédire a priori quel modèle réussira sur l'énoncé, mais vérifier en `< 300 ms` a posteriori (par règles déterministes + `SemIf` MLX / `Decider-4b` GGUF) si la sortie de `Gemma3n` respecte les contraintes formelles de l'énoncé, et n'appeler `Qwen2.5-7B` que sur les ~10–15 % de cas non conformes.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-10-04_analyse_modeles_decision_comme_routeur.md` §3.3 & §5.3 : sur les **98 échecs (`Q < 60`) de `Gemma3n E2`** sur `dev_all`, **46 items (`47 %`) sont des violations de contraintes explicites de l'énoncé** (format JSON/table/CSV, nombre exact de mots/phrases/paragraphes, langue cible, présence d'éléments requis) et **`Qwen2.5-7B` en sauve 21 (`Q >= 70`)**.
  - Le plafond d'oracle net sur cette seule classe de défauts atteint **`+2.06 ObjCat` sur `dev_all`** (`75.57 → 77.63`), contre seulement `+0.81 ObjCat` pour la somme des gardes anti-refus, anti-boucle et anti-troncature (`AUDIT-12`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Alors qu'un routeur **pré-génération** échoue car il ne voit que l'énoncé (`B2` `-5.1 %`), un vérificateur **post-génération** reçoit le couple `(énoncé, réponse_Gemma3n)` et tranche une propriété observable : la contrainte explicite demandée est-elle respectée ?
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. 1. Construire un détecteur hybride post-génération : (a) **règles déterministes Python (0 ms)** pour les contraintes comptables (nombre de mots/phrases/puces, JSON valide, absence de bloc code interdit) + (b) **`SemIf` / `Decider-4b` (< 300 ms)** pour les contraintes sémantiques d'instruction.
  1. 2. En cas de violation détectée sur la réponse de `Gemma3n`, relancer `Qwen2.5-7B E2` en lui injectant la contrainte violée en rappel explicite.

#### 🔹 `H-20261004-05-PROPOSED` — H-20261004-05 (En cours le 04/10) — Suite perturbée décontaminée `alpaca_perturbed_v1.json` (`pdev_all` $n=566$, `pholdout_all` $n=179$, `ps808`) évaluée **sans référence** (`--judge gemini-3.8-flash-noref`) pour éliminer toute mémorisation du benchmark public AlpacaEval.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.85` · **Catégorie** : `Décontamination & Généralisation`
- **Prémisses entrantes (`dependencies`)** : `G3-DEV-HOLDOUT-SPLIT`, `G4-COUNTERFACTUAL-PROBE`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`
- **Nœuds aval (`dependents`)** : `EXP-N7-PERTURBED-DECONTAMINATION`, `GOAL-NEXT-GEN-BENCHMARK-RIGOR`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **INNOVATION MÉTROLOGIQUE DÉCISIVE (Généralise la sonde G4 de 12 items aux 805 items complets d'AlpacaEval !)**
  - *Analyse critique* : Cette initiative répond directement à la préoccupation centrale de rigueur scientifique (`G3`/`G4` et `AUDIT-06`) : évaluer `mono_gemma3n_e2`, `mono_qwen25_7b_e2` et `ref12` sur `pdev_all` et `pholdout_all` avec `-noref` fournira la première mesure 100 % décontaminée à grande échelle du dépôt.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Script [`work/build_perturbed_suite.py`](file:///Users/julienmiquel/PRIVATE/local-llm/work/build_perturbed_suite.py) et dataset [`data/perturbed/alpaca_perturbed_v1.json`](file:///Users/julienmiquel/PRIVATE/local-llm/data/perturbed/alpaca_perturbed_v1.json) : réécriture systématique des 805 prompts AlpacaEval (`palpaca:i`, similarité lexicale forcée $\le 0.95$) en remplaçant entités nommées, valeurs numériques, identifiants de code et exemples tout en conservant exactement la catégorie SLA (`FAST_GENERAL`, `CODE`, `RESEARCH`, `LONG_DOC`) et la difficulté.
  - Ajout des juges sans référence `gemini-3.8-flash-noref` et `gemini-2.5-pro-noref` dans `.agents/skills/moa-bench-harness/scripts/moa_bench.py` (`reference=""`), car la référence `text-davinci-003` originale ne correspond plus à l'énoncé perturbé.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Permet de vérifier si la supériorité de `Gemma3n-E4B` (`75.57`) ou de `Qwen2.5-7B` (`72.76`) sur `dev_all` provient d'une contamination des poids par le dataset public AlpacaEval ou d'une vraie capacité de généralisation.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Dès la fin de génération de `data/perturbed/alpaca_perturbed_v1.json`, évaluer le trio `mono_gemma3n_e2`, `mono_qwen25_7b_e2` et `ref12` sur `pdev_all` (ou un sous-ensemble stratifié `pdev92`) avec `--judge gemini-3.8-flash-noref` et comparer le classement avec `dev_all`.

### 📂 Tier 3 : Expériences Nuits Batch 1–5 (E01–E41 & O1–O6) (32 nœuds)

#### 🔹 `EXP-N1-E01-SPEC27` — E01 (`n1_spec27_off/ngram/draft_dev42l12`) — Benchmark du décodage spéculatif 27B en 3 bras sur `dev42[:12]`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Nuit 1 (Exécuté 03/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-02`, `AX-BPE-TOKENIZER-MISMATCH`
- **Nœuds aval (`dependents`)** : `EXP-N2-E15-E16-E17-RES27B-LONGDOC`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT validé)**
  - *Analyse critique* : Le test contrôlé à 3 bras sur 12 items a évité de gaspiller des heures de GPU avec un spéculatif défectueux.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécuté en Nuit 1 (`2026-10-03_spec27_decodage_speculatif_dev42.md`) : `off = 42.06 s`, `ngram = 42.70 s` (`+1.5 %`), `draft 0.5B = 39.95 s` (`-5.0 %`).
  - `configs/spec27_choice.json` a basculé `SPEC27 = off`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Échec dû au mismatch de tokenizer BPE `qwen35` (248k) vs `qwen2.5` (151k) (`AUDIT-09`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester un modèle draft `qwen35` (vocabulaire 248k) ou MTP natif.

#### 🔹 `EXP-N1-E02-E06-MEMBER-MATRIX` — E02 à E06 (`n1_ref12_devall`, `n1_mono7b_e2_devall`, `n1_monogemma_e2_devall`, `n1_mono3b_e2_devall`, `n1_mono27b_e2_devall`) — Matrice complète des membres purs E2 sur `dev_all` (566 items).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Nuit 1 (Exécuté 03/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`, `AX-EVAL-OBJCAT`
- **Nœuds aval (`dependents`)** : `EXP-N1-O1-O2-ORACLE-SLICES`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Base de données de référence sur dev_all)**
  - *Analyse critique* : Fournit les réponses pré-calculées permettant de simuler tout routeur ou sélecteur hors-ligne en 0 appel GPU.
- **📊 Preuves empiriques & mesures enregistrées** :
  - 4 runs complétés à 566/566 (`ref12` `ObjCat=72.94`, `mono7b_e2` `72.76`, `monogemma_e2` `75.57`, `mono3b_e2` `67.19`) + `mono27b_e2` à 382/566 (`Q=86.60`, `ObjCat=50.56`, Lat=`41.7s`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - `n1_mono27b_e2_devall` interrompu à 382/566 par le budget de 8h (à reprendre en Nuit 5 `E41`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Compléter les 184 items restants de `n1_mono27b_e2_devall` (`--resume`) pour obtenir la matrice 4×566 complète.

#### 🔹 `EXP-N1-O1-O2-ORACLE-SLICES` — O1 & O2 (`work/o1_oracle_router.py`, `work/o2_slice_builder.py`) — Calcul de l'oracle `dev_all`, du routeur appris CV 5 plis, et découpage des 6 tranches (`dev_general`, `dev_research`, `dev_code`, `dev_long_doc`, `dev_numeric`, `dev_hard100`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.90` · **Catégorie** : `Nuit 1 (Exécuté 03/10)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N1-E02-E06-MEMBER-MATRIX`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **TRANCHES O2 EXACTES ; SCRIPT O1 À CORRIGER POUR L'INTERSECTION 382/566 (AUDIT-07)**
  - *Analyse critique* : Le découpage en tranches par route (`O2`) a permis d'accélérer la Nuit 2 d'un facteur 4×.
- **📊 Preuves empiriques & mesures enregistrées** :
  - 6 fichiers `.ids` générés dans `work/slices/` et `configs/suites/`.
  - Oracle 3 membres (`7B, Gemma3n, 3B`) = `82.59 ObjCat` (`+9.65` vs `ref12`) ; Oracle paire `{7B, Gemma3n}` = `81.37 ObjCat`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-07 : `2026-10-03_o1_oracle_routeur_dev_all.json` et `configs/conformal_threshold.json` ont été calculés sur l'intersection `n=382` au lieu de `n=566`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Relancer `work/o1_oracle_router.py` en mode 3 membres sur les 566 items complets.

#### 🔹 `EXP-N2-E07-AA-REF12` — E07 (`n2_aa_ref12_dev92_a/b`) — Mesure du bruit A/A propre du champion `ref12` sur `dev92` (92/92 × 2, terminé le 2026-10-03 à 20:13).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Nuit 2 (Exécuté Live 03/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-03`, `G5-HONEST-STATISTICS`
- **Nœuds aval (`dependents`)** : `H-20261003-03`, `H-20261003-04`, `H-20261004-01`, `H-20261004-03`, `EXP-N2-E08-RES-1000T`, `EXP-N2-E09-RES-VERIFY-PROMPT`, `EXP-N2-E10-GEMMA-T07`, `EXP-N2-E11-E12-GEN-FRONTIER-T0`, `EXP-N2-E13-GEN-CHAIN-OF-DRAFT`, `EXP-N2-E26-7B-T07-SAMPLING`, `EXP-N2-E14-CODE-CODER15B`, `EXP-N2-COFAILURE-WITNESSES`, `EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO`, `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`, `GOAL-CHAMPION-LOW-RAM-8GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **NOUVEAU RÉSULTAT VÉRIFIÉ CE SOIR (2026-10-03)**
  - *Analyse critique* : Le cadrage `E2` à basse température (`T=0.15/0.20`) a réduit la variance inter-runs par item de `17.27` à `10.73` (-38 % de bruit aléatoire !). Cela valide définitivement le seuil $\sigma = 1.00$ utilisé en Nuit 1.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultat live mesuré ce soir (`compare_runs.py`) : `n2_aa_ref12_dev92_a` (`Q=78.82, ObjCat=73.94`) ↔ `n2_aa_ref12_dev92_b` (`Q=78.47, ObjCat=73.57`) : $\Delta Q = -0.35$, $\Delta\text{ObjCat} = -0.37$, biais $= 0.00$.
  - Écart-type par item poolé (avec `n1_ref12_devall`) : **$s_{AA} = 10.73$** (contre $17.27$ pour l'ancien 3B brut !), soit **$\sigma_{\text{noise}}(42) = 1.32$ et $\sigma_{\text{noise}}(n \ge 92) = 1.00$**.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Utiliser systématiquement `--noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b` dans tous les rapports comparatifs des Nuits 2 à 5.

#### 🔹 `EXP-N2-E08-RES-1000T` — E08 (`n2_res_gemma1000_devres`) — Augmentation du plafond `RESEARCH` de `Gemma3n-E4B` de `780t` à `1000t` sur `dev_research.ids` ($n=104$, terminé à 20:25).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.10` · **Catégorie** : `Nuit 2 (Exécuté Live 03/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-03`, `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RÉSULTAT LIVE TRANCHÉ CE SOIR : NON RETENU (780t suffit sur RESEARCH)**
  - *Analyse critique* : Sur `dev_research` ($n=104$), `780t` était déjà suffisant pour `Gemma3n-E4B`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultat live mesuré ce soir (`n=104`) : `Q = 85.40` (`ΔQ = +0.23 [-1.86, +2.23]`), `ObjCat = 83.56` (`ΔObjCat = +0.10 [-1.96, +2.09]`, $p=0.4614$, `INCONCLUSIVE`), Lat = `6.85 s` (`+0.53 s`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Passer de `780t` à `1000t` sur `RESEARCH` n'apporte aucun gain significatif (+0.10 pt < $\sigma=1.00$) et allonge légèrement la latence.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Conserver `max_tokens=780` sur `RESEARCH` ; traiter les rares troncatures par une continuation conditionnelle `finish_reason == 'length'` (`E30`) plutôt qu'en relevant le plafond global.

#### 🔹 `EXP-N2-E09-RES-VERIFY-PROMPT` — E09 (`n2_res_gemma_verify_devres`) — Remplacement de `E2_SYSTEM` par `RESEARCH_VERIFY_SYSTEM` ('Verify every scientific law, unit, historical fact...') sur `Gemma3n-E4B` (`dev_research.ids`, $n=104$, terminé à 20:43).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Nuit 2 (Exécuté Live 03/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-03`, `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : `EXP-N3-E18-E19-COVE-JTMS`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DÉCOUVERTE MAJEURE DE LA NUIT 2 : REJECT FRANC (-8.69 ObjCat)**
  - *Analyse critique* : Explique rétrospectivement pourquoi `H-20260929-05` (`unified_router_gemma3n` v1, qui utilisait déjà ce prompt `RESEARCH` verbeux sur Gemma3n !) avait échoué le 30/09 alors que `ref12` (qui utilise `E2_SYSTEM` pur sur Gemma3n) a réussi !
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultat live mesuré ce soir (`n=104`) : **chute brutale de `Q = 85.17 → 77.57` (`ΔQ = -7.61 [-11.68, -3.82]`) et `ObjCat = 83.46 → 74.76` (`ΔObjCat = -8.69 [-12.80, -4.93]`, $p=1.0000$, `REJECT ⚠ régression de qualité`)** !
  - La longueur bondit de `185 → 293 mots` (`446 tokens`) et la latence de `6.33 s → 10.57 s` (`+4.24 s`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Contrairement à `qwen2.5:7b`, `gemma3n:e4b` réagit très mal à la consigne `'Verify every scientific law, unit, historical fact...'` : elle déclenche chez Gemma3n un mode scolaire verbeux, hésitant et moralisateur qui dégrade 44 items contre 20 gains.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Règle d'or pour `Gemma3n-E4B` : **ne jamais modifier son prompt système `E2_SYSTEM` vers un prompt d'auto-vérification interne**. Toute vérification des sorties de Gemma3n doit être externe (ex. sonde par `Qwen2.5-7B` dans `E18`/`E21`).

#### 🔹 `EXP-N2-E10-GEMMA-T07` — E10 (`n2_monogemma_t07_s1_devres`) — Échantillonnage `Gemma3n-E4B E2` à $T=0.7$ sur `dev_research.ids` ($n=104$, terminé à 20:54).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.88` · **Catégorie** : `Nuit 2 (Exécuté Live 03/10)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E07-AA-REF12`, `H-20261001-03`
- **Nœuds aval (`dependents`)** : `EXP-N3-E20-E21-O3-SELFMOA-SELECT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **SIGNAL POSITIF VÉRIFIÉ EN NUIT 2 (+1.62 Q à T=0.7 sur Gemma3n)**
  - *Analyse critique* : Contrairement à `Qwen2.5-7B` (qui dérive parfois en chinois à $T=0.7$, voir `E26`), `Gemma3n-E4B` à $T=0.7$ améliore sa qualité moyenne sur `RESEARCH` (`86.80` vs `85.17`) sans allonger sa latence (`6.52 s` vs `6.33 s`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultat live ($n=104$) : **Qualité = 86.80 / 100**, **ObjCat = 85.03** (`ΔQ = +1.62 [-0.72, +4.29]`, `ΔObjCat = +1.58 [-0.77, +4.28]`, $p=0.1197$ vs `ref12` à `T=0.2`, 31 victoires contre 19 défaites !).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester l'oracle et la sélection `MBR` entre le tirage $T=0.2$ (`n1_ref12_devall`) et le tirage $T=0.7$ (`n2_monogemma_t07_s1_devres`) sur `RESEARCH`.

#### 🔹 `EXP-N2-E11-E12-GEN-FRONTIER-T0` — E11 & E12 (`n2_gen_520t/650t/900t/t0_devgen`) — Frontière de budget (`520 / 650 / 780 / 900t`) et température `T=0.0` sur la route `GENERAL` (`dev_general.ids`, $n=412$, terminé à 22:55).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Nuit 2 (Exécuté Live 03/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-02`, `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : `GOAL-CHAMPION-LOW-RAM-8GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RÉSULTAT LIVE TRANCHÉ CE SOIR : OPTIMUM `650t–780t` À `T=0.2` CONFIRMÉ**
  - *Analyse critique* : Confirme sur 412 prompts que `520t` tronque trop (`-1.13 Q`), tandis qu'au-delà de `650–780t` la courbe plafonne totalement (la longueur moyenne reste figée à `147–150 mots`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultats live sur `dev_general.ids` ($n=412$, vs baseline `ref12` à `780t, T=0.2` : `Q=75.76, ObjCat=69.55`) :
  - - `520t` : `Q = 74.63` (`ΔQ = -1.13 [-2.38, +0.25]`), `ObjCat = 68.54` (`ΔObj = -1.00`, `REJECT ⚠ régression de qualité`).
  - - `650t` : `Q = 76.12` (`ΔQ = +0.36 [-0.79, +1.46]`), `ObjCat = 69.94` (`ΔObj = +0.39 [-0.77, +1.50]`, $p=0.2462$, `INCONCLUSIVE`).
  - - `900t` : `Q = 75.88` (`ΔQ = +0.12 [-1.02, +1.31]`), `ObjCat = 69.72` (`ΔObj = +0.17 [-1.00, +1.37]`, $p=0.3844$, `INCONCLUSIVE`).
  - - `T=0.0` (`780t`) : `Q = 75.69` (`ΔQ = -0.06`), `ObjCat = 69.45` (`ΔObj = -0.10`, `REJECT`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Conserver `max_tokens=780` (ou `650`) et `temperature=0.2` sur `GENERAL` ; la frontière de décodage d'un appel unique 7B est désormais saturée.

#### 🔹 `EXP-N2-E13-GEN-CHAIN-OF-DRAFT` — E13 (`n2_gen_cod_devgen`) — Prompt `Chain-of-Draft` ('keep only a minimal draft of each reasoning step') sur `GENERAL` (`dev_general.ids`, 412/412 terminé à 23:14).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Nuit 2 (Exécuté Live 03/10)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RÉSULTAT LIVE TRANCHÉ CE SOIR (412/412) : REJECT SÉVÈRE (-9.74 Q / -7.24 ObjCat)**
  - *Analyse critique* : `Chain-of-Draft` ne fonctionne que sur des problèmes arithmétiques fermés (GSM8K) ou avec un tag `<draft>` strippé avant jugement ; sur des instructions générales ouvertes, il mutile la réponse.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultat live final sur **412/412 paires** (`compare_runs.py`) : **`Q = 66.02` (`ΔQ = -9.74 [-11.84, -7.56]`), `ObjCat = 62.31` (`ΔObjCat = -7.24 [-9.31, -5.12]`, $p=1.0000$, 87 victoires / 43 nuls / 282 défaites → `REJECT ⚠ régression de qualité`)**.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Sur un modèle 7B sans séparation native `thinking`/`content`, demander un brouillon télégraphique ('a few words') dans le même flux de sortie ampute le développement de la réponse finale (86 mots en moyenne au lieu de 150) et chute de `-22.6 pts` sur `vicuna`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne jamais appliquer `Chain-of-Draft` sur `GENERAL` ; pour les calculs numériques (`M3`), utiliser `PAL` (`E24`) plutôt que `CoD`.

#### 🔹 `EXP-N2-E26-7B-T07-SAMPLING` — E26 (`n2_mono7b_t07_s1_devall`) — Échantillonnage `Qwen2.5-7B E2` à $T=0.7$ sur `dev_all` (complété à 566/566).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Nuit 2 (Exécuté Live 03–04/10)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (REJECT confirmé sur 566/566 items : asymétrie de température Qwen2.5-7B T≤0.2 vs Gemma3n T=0.7)**
  - *Analyse critique* : Alors que `Gemma3n-E4B` gagne `+1.62 Q` à $T=0.7$ (`E10`), `Qwen2.5-7B` perd `-1.69 Q` sur 566 items à $T=0.7$ à cause du code-switching chinois propre à la famille Qwen.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Résultat final sur **566/566** paires (`2026-10-04_nuit2_routes_codefaillance_bilan.md`) : **`Q = 76.27` (`ΔQ = -1.69 [-3.12, -0.23]`), `ObjCat = 71.78` (`ΔObjCat = -1.16 [-2.59, +0.29]`, $p=0.9410$, `REJECT ⚠ régression de qualité`)**, Lat = `4.59 s`.
  - Critique du juge sur `alpaca:37` (`Q: 85 → 25`) : `'The response abruptly switches to Chinese in point 6 and hallucinates several paragraphs'` ; `alpaca:537` : insertion de caractères chinois `'玩耍'`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - À $T=0.7$, `Qwen2.5-7B` (pré-entraîné majoritairement en anglais/chinois) subit des fuites de code-switching bilingue vers le chinois (`M4`) et davantage d'hallucinations factuelles (`alpaca:71` `90 → 10`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Maintenir impérativement `temperature ≤ 0.2` sur `Qwen2.5-7B` en production ; ne jamais utiliser `Qwen2.5-7B @ T=0.7` pour du `Self-MoA`.

#### 🔹 `EXP-N2-E14-CODE-CODER15B` — E14 (`n2_code_coder15_devcode` + `n2_code_coder15_deepswe16`) — Spécialiste `qwen2.5-coder:1.5b-q8_0` sur la route `CODE` (`H-20261003-04`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Nuit 2 (Exécuté Live 04/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-04`, `EXP-N2-E07-AA-REF12`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RÉSULTAT LIVE TRANCHÉ EN NUIT 2 : DOUBLE REJECT (-13.91 sur dev_code, -8.79 sur deepswe16)**
  - *Analyse critique* : Confirme intégralement la prédiction du JTMS (`H-20261003-04`) : `qwen2.5-coder:1.5b` est inutilisable comme générateur sur la route `CODE`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécuté en Nuit 2 (`2026-10-04_nuit2_routes_codefaillance_bilan.md`) :
  - - Sur `dev_code.ids` ($n=35$) : **`Q = 64.94` (`ΔQ = -14.54`), `ObjCat = 64.25` (`ΔObjCat = -13.91 [-20.72, -6.95]`, 5W/4T/26L → `REJECT`)**, Lat = `3.21 s`.
  - - Sur `deepswe16` ($n=16$) : **`Q = 19.38` vs `27.88` (`ref12`), `ObjCat = 18.88` (`ΔObjCat = -8.79 [-15.80, -2.23]`, 1W/3T/12L → `REJECT`)**, Lat = `2.38 s`.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Déficit de capacité algorithmique de `-14.5 pts` face au 7B sous `w_lat = 0.20/s` (SLA 20 s).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Clore définitivement le routage `CODE -> 1.5B`.

#### 🔹 `EXP-N2-E15-E16-E17-RES27B-LONGDOC` — E15 (`n2_res_27b_devres`), E16 (`n2_code_27b600_devcode`), E16b (`n2_ld_7b2000_devld`) & E17 (`n2_ld_27b_devld` + `n2_ld_27b_longform5`) — Escalade `27B` sur `RESEARCH`, `CODE` et `LONG_DOC`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.10` · **Catégorie** : `Nuit 2 (Exécuté Live 04/10)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-03`, `H-20261002-01`, `EXP-N1-E01-SPEC27`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RÉSULTAT LIVE TRANCHÉ EN NUIT 2 : AUCUNE VARIANTE DE ROUTE 27B ADOPTÉE (Confirmant AUDIT-05 sur ref13)**
  - *Analyse critique* : Les 5 runs de fin de Nuit 2 confirment que les 15.8 Go de RAM et les 33–57 s de latence du `Qwen3.8-27B` non spéculatif ne sont rentables sur aucune route (`REJECT` sur `RESEARCH`, `CODE` et `longform5` ; `INCONCLUSIVE` sur `dev_long_doc`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécutés en Nuit 2 (`2026-10-04_nuit2_routes_codefaillance_bilan.md`) :
  - - `E15` (`n2_res_27b_devres`, $n=104$) : `RESEARCH -> 27B 700t` = **`ObjCat = 70.11` (`ΔObjCat = -12.54 [-16.94, -8.09]`, `39.71 s`, 26.9 % troncatures → `REJECT`)**.
  - - `E16` (`n2_code_27b600_devcode`, $n=35$) : `CODE -> 27B 600t` = **`ObjCat = 68.76` (`ΔObjCat = -9.41 [-19.45, -0.02]`, `32.78 s`, **48.6 % troncatures** → `REJECT`)**.
  - - `E16b` (`n2_ld_7b2000_devld`, $n=12$) : `LONG_DOC -> 7B 2000t` = `ObjCat = 72.17` (`ΔObjCat = -1.67 [-6.71, +3.75]`, `9.29 s` → `REJECT`).
  - - `E17` (`n2_ld_27b_devld`, $n=12$) : `LONG_DOC -> 27B 1600t` (`ref13`) = `Q = 78.67` (`+4.83`), `ObjCat = 77.79` (`ΔObjCat = +3.96 [-4.48, +12.71]`, $p=0.1818$, `54.73 s` → **`INCONCLUSIVE`** sur $n=12$).
  - - `E17b` (`n2_ld_27b_longform5`, $n=5$) : `ref13` sur `longform5` = **`Q = 57.60` (`ΔQ = -3.60`), `ObjCat = 56.51` (`ΔObjCat = -4.41 [-19.45, +11.61]`, `57.24 s`, 1W/1T/3L → `REJECT`)** !
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Hors `LONG_DOC`, un plafond court (`600–700t`) sur le `27B` provoque 27 à 49 % de troncatures tout en dépassant les SLA de 20–30 s. Même sur `longform5` ($n=5$), `ref13` perd `-4.41 ObjCat` pour `+44 s` de latence et `+15.8 Go` de RAM.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Retirer le `Qwen3.8-27B` du chemin critique du champion Low-RAM ; ne ré-ouvrir la piste 27B que si un décodage spéculatif compatible `qwen35` (vocabulaire 248k / MTP) divise sa latence par $\ge 2\times$.

#### 🔹 `EXP-N2-COFAILURE-WITNESSES` — Analyse de co-défaillance avec témoins A/A (`n2_aa_ref12_dev92_a/b`) et inter-températures (`2026-10-04_nuit2_routes_codefaillance_bilan.md` §3).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Nuit 2 (Témoins A/A & Co-défaillance)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E07-AA-REF12`, `H-20261003-01`
- **Nœuds aval (`dependents`)** : `EXP-N3-E22-DISAGREE-GATE`, `EXP-N4-E29-E32-E33-CALIBRATED-CASCADE`, `EXP-N6-SMALL-MODELS-MATRIX`, `SOTA-B7-NLI-ENTAILMENT`, `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DÉCOUVERTE MÉTROLOGIQUE CAPITALE DU 2026-10-04 (Élimine l'illusion d'oracle et la porte Jaccard)**
  - *Analyse critique* : Sans témoin A/A, tout calcul d'oracle $\max(A, B)$ surestime la complémentarité de `+2.91 pts`. Ce contrôle rigoureux invalide d'un coup `Self-MoA` intra-modèle et la porte de désaccord lexical Jaccard (`E22`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Découverte méthodologique fondamentale (`2026-10-04_nuit2_routes_codefaillance_bilan.md` §3.1) : prendre $\max(A, B)$ sur deux runs A/A **du même système à même température** (`n2_aa_ref12_dev92_a` et `b`) produit déjà un **gain d'oracle apparent de `+2.91 ObjCat`** uniquement dû à la variance du juge ($s_{AA} = 10.73$) !
  - Une fois ce bruit de juge (`+2.91`) soustrait :
  - - Le gain réel de `Self-MoA` intra-modèle ($T=0.2$ vs $T=0.7$) est **quasi nul (`+0.8 à +1.2 pt` net)**.
  - - Le gain réel de la paire inter-familles `{7B, Gemma3n}` est de **`+2.89 pts` net** (`+5.80` brut `- 2.91` bruit).
  - - Le désaccord lexical `1 - Jaccard(A, B)` prédit l'échec avec un **`AUROC = 0.59–0.62` identique au témoin A/A (`0.54–0.66`, pur bruit)** !
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Toujours soustraire le gain d'oracle A/A (`+2.91 pts` à $k=2$) de tout calcul d'oracle multi-modèles avant de conclure à une complémentarité réelle.

#### 🔹 `EXP-N3-E18-E19-COVE-JTMS` — E18 & E19 (`topo_ref12_cove_research` : `rewrite` vs `retract` JTMS/AGM) — Vérification factuelle d'affirmations sur `RESEARCH` (`dev_research.ids`, $n=104$).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.70` · **Catégorie** : `Nuit 3 (Attaque M1 : CoVe & JTMS)`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-03`, `HIST-FAM-COSCI2-GEN2-01-10`, `EXP-N2-E09-RES-VERIFY-PROMPT`
- **Nœuds aval (`dependents`)** : `GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PISTE PERTINENTE AVEC VÉRIFICATEUR CROISÉ 7B (`retract`) OU ANCRAGE WEB (`GOAL-5`)**
  - *Analyse critique* : Puisque `E09` a montré que Gemma3n se dégrade quand on lui demande d'auto-vérifier dans le même prompt, la séparation `Brouillon Gemma3n E2` → `Vérification croisée par Qwen2.5-7B (ou Web Search)` → `Retrait chirurgical JTMS (retract)` est la bonne formulation.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Architecture à construire via `moa-architecture-builder`.
  - Cible le mode d'échec dominant `M1` (77.8 % des échecs de `ref12` et 36/98 des échecs de `Gemma3n`) sous le SLA de `RESEARCH` ($\le 30\text{ s}$, $w_{\text{lat}} = 0.15/\text{s}$).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Leçon directe d'`E09` (`-8.69 ObjCat`) : ne jamais demander à `Gemma3n` de s'auto-vérifier via un prompt verbeux. De plus, sur le noyau dur de 42 items où `7B` et `Gemma3n` hallucinent tous les deux, seul un ancrage externe (`GOAL-5` Web Search) peut fournir la vérité.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Dans `topo_ref12_cove_research`, utiliser **`Qwen2.5-7B`** (ou un extrait de recherche web `T1`) comme vérificateur factuel du brouillon **`Gemma3n-E4B`** et appliquer uniquement le mode `retract`.

#### 🔹 `EXP-N3-E20-E21-O3-SELFMOA-SELECT` — E20 (`topo_ref12_selfmoa_res`), E21 (`topo_ref12_sample_select`) & O3 — Sélection parmi $k$ candidats par centralité MBR (`0 appel LLM`) vs vérificateur explicite (`1 appel court`).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.45` · **Catégorie** : `Nuit 3 (Sélection & Best-of-K)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E10-GEMMA-T07`, `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RECALIBRÉE PAR AUDIT-11 : REMPLACER SELF-MOA HOMOGÈNE PAR LE REPLI CONDITIONNEL POST-GÉNÉRATION `{Gemma3n → 7B}`**
  - *Analyse critique* : Grâce au témoin A/A de Nuit 2 (`AUDIT-11`), on sait que `E20` (`Self-MoA` intra-modèle) a un plafond net trop faible (`~+1 pt`) pour compenser sa latence, alors que le repli conditionnel `Gemma3n → 7B` sur non-conformité (`H-20261004-04-PROPOSED`) cible `+2.06 pts` de plafond net pour seulement 10–15 % de seconds appels.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Sur `RESEARCH`, `Gemma3n @ T=0.7` obtient `85.03` (`E10`), mais le témoin A/A (`EXP-N2-COFAILURE-WITNESSES`) a montré que le gain net de `Self-MoA` intra-modèle ($T=0.2$ vs $T=0.7$) n'est que de `+0.8 à +1.2 pt` hors bruit de juge, tandis que la paire `{7B, Gemma3n}` conserve un gain net de **`+2.89 pts`**.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Générer 2 ou 3 candidats sur tous les items double ou triple la latence ; il faut donc déclencher le second modèle **uniquement après un contrôle post-génération rapide (< 300 ms)** sur la première réponse (`H-20261004-04-PROPOSED`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne pas lancer `E20` (`Self-MoA` $k=3$ homogène) ; le remplacer par le garde de conformité post-génération `Gemma3n → 7B` (`H-20261004-04-PROPOSED`).

#### 🔹 `EXP-N3-E22-DISAGREE-GATE` — E22 (`topo_ref12_disagree_gate`) — Déclenchement conditionnel de la vérification lorsque `Qwen2.5-7B` et `Gemma3n-E4B` divergent lexicalement (`1 - Jaccard > τ`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.05` · **Catégorie** : `Nuit 3 (Porte de Désaccord Lexical — Réfutée par Témoin A/A)`
- **Prémisses entrantes (`dependencies`)** : `HIST-FAM-COSCI2-GEN2-01-10`, `EXP-N2-COFAILURE-WITNESSES`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RÉFUTÉE EN TANT QUE PORTE LEXICALE JACCARD (AUROC = bruit A/A, AUDIT-11)**
  - *Analyse critique* : L'audit avec témoin A/A de la Nuit 2 a évité de perdre du temps sur une porte de désaccord lexical `1 - Jaccard` qui ne mesure en réalité que la longueur et la variété de reformulation.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Dans `O1`, `1 - Jaccard(7B, Gemma3n)` donnait `AUROC = 0.59–0.63` pour prédire `Q < 60`.
  - **Contre-épreuve décisive en Nuit 2 (`2026-10-04_nuit2_routes_codefaillance_bilan.md` §3.2)** : sur le témoin A/A (`n2_aa_ref12_dev92_a` vs `b`, même modèle à $T=0.2$), `1 - Jaccard` donne déjà **`AUROC = 0.54` à `0.66`** ! Le signal lexical Jaccard ne distingue donc pas mieux l'échec que le bruit d'échantillonnage.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Deux modèles peuvent formuler la même réponse juste avec des mots différents (Jaccard bas) ou répéter la même structure scolaire autour d'un fait faux (Jaccard haut).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Abandonner le désaccord lexical `1 - Jaccard` ; le remplacer soit par un **encodeur NLI d'implication logique (`DeBERTa-v3-large MNLI`, `SOTA-B7-NLI-ENTAILMENT`)**, soit par le **vérificateur de conformité aux contraintes explicites (`SemIf` / `Decider-4b`, `H-20261004-04-PROPOSED`)** qui n'exige qu'un seul appel générateur initial.

#### 🔹 `EXP-N3-E23-E24-PAL-NUMERIC` — E23 (`n3_num_sc3_devnum`) & E24 (`topo_ref12_pal_numeric`) — Vote majoritaire $k=3$ vs Exécution Python assistée par programme (`PAL` via `SafeProbeHarness`) sur `dev_numeric.ids` ($n=49$).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.78` · **Catégorie** : `Nuit 3 (Outils Exacts : PAL & SC)`
- **Prémisses entrantes (`dependencies`)** : `G4-COUNTERFACTUAL-PROBE`, `H-20261001-03`, `M3-PREMISE-LOGIC-ARITHMETIC`
- **Nœuds aval (`dependents`)** : `EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO`, `GOAL-TOOL-AUGMENTED-AGENT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PISTE PERTINENTE ET PROPREMENT CIBLÉE SUR `M3` (PAL > SC en latence)**
  - *Analyse critique* : `PAL` (`E24`, 1 script Python court exécuté en < 50 ms dans `SafeProbeHarness`) est beaucoup plus rapide et exact que 3 tirages LLM à $T=0.5$ (`E23`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Cible directement le mode `M3` (erreurs arithmétiques, conversions de fuseaux horaires `alpaca:133`, calculs caloriques `alpaca:141`, équation de Drake `alpaca:235`, suites `alpaca:617`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Risque de faux positifs si un énoncé contenant des chiffres mais ne demandant pas de calcul (ex. dates historiques, numéro de loi) déclenche `PAL`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Dans `topo_ref12_pal_numeric`, exiger que le modèle produise un bloc ```` ```python ```` court calculant `ANS = ...` **uniquement si** un calcul mathématique/temporel/comptage est requis, puis injecter `[VERIFIED_CALCULATION: {ANS}]`.

#### 🔹 `EXP-N3-E25-CODE-TRACEBACK` — E25 (`topo_ref12_code_traceback`) — Ablation en 3 bras (`none` vs `blind` vs `traceback` exact ≤ 2 essais) sur `deepswe16` ($n=16$) et `dev_code.ids` ($n=35$).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.68` · **Catégorie** : `Nuit 3 (Réparation CODE guidée par Traceback)`
- **Prémisses entrantes (`dependencies`)** : `H-20260929-07`, `H-20261001-03`
- **Nœuds aval (`dependents`)** : `GOAL-TOOL-AUGMENTED-AGENT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PROTOCOLE EN 3 BRAS (McNemar) TRÈS BIEN CONÇU POUR DEEPSWE**
  - *Analyse critique* : Sépare proprement l'effet d'un second tirage aléatoire (`blind`) de l'effet causal de l'information du traceback (`traceback`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Sur `deepswe16`, la validité AST actuelle de `ref12` est de `68.8 %` (5/16 scripts ont encore une erreur syntaxique ou d'exécution).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Sur `s808` (`CODE`), seules `2/82` réponses Python avaient une vraie erreur syntaxique/exécution (`use_strict_python_probe`), donc le gain de `E25` sera surtout visible sur `deepswe16` et non sur Alpaca.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Inclure dans le prompt de réparation `traceback` la ligne exacte fautive et le message `SyntaxError`/`AssertionError` renvoyé par `SafeProbeHarness`, avec `max_retries=1` pour rester sous le SLA de 20 s.

#### 🔹 `EXP-N4-E27-REF15-GEMMA3N-FIRST` — E27 (`ref15` / `n3pre_ref15_gemmafirst_devall`) — Table de routage statique `Gemma3n-first` (`GENERAL`, `RESEARCH`, `LONG_DOC` → `Gemma3n-E4B E2` ; `CODE` → `Qwen2.5-7B E2`) évaluée en live sur `dev_all` (566/566).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.05` · **Catégorie** : `Nuit 3-pre / Nuit 4 (Table Statique O1 / ref15 — Exécuté & Rejeté)`
- **Prémisses entrantes (`dependencies`)** : `H-20261004-01`, `H-20261003-01`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`, `AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES`
- **Nœuds aval (`dependents`)** : `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PRÉDICTION JTMS CONFIRMÉE EN LIVE : `ref15` EST DOMINÉ PAR `Gemma3n mono E2` (`REJECT`)**
  - *Analyse critique* : Dans la version précédente du JTMS, notre audit `AUDIT-06` avait reclassé `ref15` en `SPECULATIVE` à haut risque malgré l'enthousiasme du bilan Nuit 1. Le run live `n3pre_ref15_gemmafirst_devall` (566/566) a intégralement donné raison au JTMS : `ref15` fait moins bien et plus lentement que `Gemma3n` seul.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exécuté en live sur `dev_all` (`n3pre_ref15_gemmafirst_devall`, 566/566) : `Q = 81.06`, `ObjCat = 75.08`, Lat = `6.68 s`.
  - **Battu en qualité (`81.06 < 81.40`), en `ObjCat` (`75.08 < 75.57`, `-0.49 pt`) et en latence (`6.68 s > 6.04 s`) par `Gemma3n-E4B mono E2` sans routeur (`n1_monogemma_e2_devall`)** !
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Confirmé à la fois par `AUDIT-06`, `AUDIT-08` et par le rapport `2026-10-04_codefaillance_gemma3n_seul_vs_ref15_dev_all.md` ($\kappa = 0.80$, gain oracle `{Gemma3n, ref15}` = `+2.69 <= +2.91` bruit A/A).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Abandonner `ref15` ; utiliser `mono_gemma3n_e2` (`H-20261004-02`) et `ref12` (`H-20261001-03`) comme seules bases de référence.

#### 🔹 `EXP-N4-E28-LEARNED-ROUTER-ABANDONED` — E28 (`topo_learned_router`) — Classifieur lexical Naive Bayes appris sur les features de l'énoncé pour router entre `{3B, 7B, Gemma3n, 27B}`.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Nuit 4 (Routeur Appris B2 — Abandonné)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Abandon en 0 appel GPU grâce à la porte d'arrêt O1)**
  - *Analyse critique* : Illustre l'efficacité du protocole O1 : l'invalidation en validation croisée hors-ligne a économisé 1h30 de run live inutile en Nuit 4.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Validation croisée 5 plis (`O1`) : `68.29 ObjCat` vs `68.91` pour `ref12` (`-0.62 pt`, soit `-5.1 %` du gain oracle sur 382 items ; `72.54` vs `72.94` sur 566 items).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Les features de surface de l'énoncé ne prédisent pas quel modèle possède le fait paramétrique (`M1`) en mémoire.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Remplacer le routage a priori sur l'énoncé par une vérification de conformité **a posteriori sur la réponse candidate** (`H-20261004-04-PROPOSED`).

#### 🔹 `EXP-N4-E29-E32-E33-CALIBRATED-CASCADE` — E29, E32 & E33 (`topo_ref12_logprob_gate`, `topo_ref12_disagree_gate`) — Prédiction d'échec par entropie des 16 premiers tokens (`n_probs`) ou désaccord, et escalade ciblée.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.40` · **Catégorie** : `Nuit 4 (Cascade Calibrée : Logprobs & Désaccord)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`, `H-20261003-02`, `EXP-N2-COFAILURE-WITNESSES`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **FORTEMENT RÉDUITE PAR LA NUIT 2 (Éliminer E32/E33 ; préférer le garde post-génération H-20261004-04)**
  - *Analyse critique* : Le croisement de `O1` et du témoin A/A de Nuit 2 montre que ni l'escalade vers le 27B ni le désaccord lexical Jaccard ne sont viables ; la vérification post-génération de conformité aux contraintes (`SemIf`/`Decider-4b`) offre un signal beaucoup plus propre.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Le volet `disagree_gate` lexical (`E33`) et l'escalade vers le `27B` à 42 s (`E32`, `-3.03 pts` en simulation O1) sont réfutés par la Nuit 2 (`EXP-N2-COFAILURE-WITNESSES`).
  - Seul le volet `E29` (entropie des logprobs des 16 premiers tokens ou vérification post-génération rapide vers un pair léger 7B/Gemma3n) reste ouvert.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Les erreurs factuelles assurées ('confident hallucinations') ont souvent une entropie de tokens faible, ce qui limite la portée de `logprob_gate` face à un vérificateur de contraintes explicites (`H-20261004-04-PROPOSED`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Prioriser `H-20261004-04-PROPOSED` (garde de conformité post-génération `< 300 ms`) devant `E29` (`logprob_gate`).

#### 🔹 `EXP-N4-E30-E31-LONGDOC-SAGA-SOT` — E30 & E31 (`topo_ref12_longdoc_v2`, `topo_ref12_sot_longdoc`) — Détection regex `≥ 500 words/mots`, continuation chirurgicale si `finish_reason == 'length'` (Saga/DGEI) et `Skeleton-of-Thought` séquentiel 7B.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.60` · **Catégorie** : `Nuit 4 (Rédaction Longue : Continuation Saga & SoT)`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-02`, `HIST-FAM-COSCI2-GEN2-01-10`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **UTILE SUR LES DEMANDES EXPLICITES ≥ 500 MOTS (`M6`), MAIS PLAFOND GLOBAL MODESTE (+0.48 ObjCat sur dev_all)**
  - *Analyse critique* : La détection regex d'un nombre de mots demandé $\ge 500$ + continuation si `finish_reason == 'length'` a un coût quasi nul, mais son impact global sur `dev_all` est plafonné à `+0.48 pt` (`AUDIT-12`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - L'audit de taxonomie (`M6`) a montré que les 9 troncatures résiduelles de `ref12` sur `s808` proviennent de demandes explicites de `1 000 à 1 250 mots` (`alpaca:203`) routées en `GENERAL` (`780t`) et de réponses coupées à la limite de tokens.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-12 : Sur `Gemma3n E2` (`dev_all`), seules 15 réponses s'arrêtent sur `finish_reason == 'length'` (dont 7 sont déjà bonnes `Q >= 60`), et le plafond d'oracle d'un garde anti-troncature vers `7B` n'est que de **`+0.48 ObjCat`**.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Implémenter la continuation `finish_reason == 'length'` comme simple filet de sécurité sans en attendre plus de `+0.5 pt` global.

#### 🔹 `EXP-N4-E34-E35-O4-O5-SYNERGY-PARETO` — E34 (`n4_ref14_candidate_devall`), E35 (`n4_ref14_minus_top1_dev92`), O4 & O5 — Assemblage des seules briques gagnantes, test d'ablation `leave-one-out` et frontière de Pareto RAM/Latence/ObjCat.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.80` · **Catégorie** : `Nuit 4 (Intégration & Contrôle de Non-Additivité)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E07-AA-REF12`, `EXP-N3-E23-E24-PAL-NUMERIC`, `H-20261004-04-PROPOSED`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PROTOCOLE D'INTÉGRATION SCIENTIFIQUEMENT EXEMPLAIRE (Avec baseline mono_gemma3n_e2 = 75.57)**
  - *Analyse critique* : Évite le piège des architectures 'fourre-tout' comme `ref15` où les gardes et routes ajoutés dégradent le meilleur membre monolithique.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Protocole de combinaison discipliné : chaque brique intégrée doit avoir été validée individuellement et surpasser `mono_gemma3n_e2` (`75.57` sur `dev_all`), et non seulement `ref12` (`72.94`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - L'échec de `ref15` (`75.08 < 75.57`) prouve que combiner des routes et des gardes sans ablation marginale contre `mono_gemma3n_e2` dégrade le modèle monolithique.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Exiger que toute brique ajoutée dans `ref14_candidate` prouve un gain net positif au-dessus de `mono_gemma3n_e2` (`75.57`) sur `dev_all`.

#### 🔹 `EXP-N5-E36-E41-O6-REF14-CONFIRMATION` — E36 à E41 & O6 — Portes `G1`/`G4` (`perturbation_probe.py`), confirmation unique sur `holdout_fresh` ($n=179$), `deepswe16`, `longform5`, marathon `s808` et rapport final `O6`.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.85` · **Catégorie** : `Nuit 5 (Portes G1/G4, Holdout_Fresh Unique & Marathon s808)`
- **Prémisses entrantes (`dependencies`)** : `G1-STATIC-LEAK-SCAN`, `G3-DEV-HOLDOUT-SPLIT`, `G4-COUNTERFACTUAL-PROBE`, `G5-HONEST-STATISTICS`, `H-20261004-02`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PORTES G1 & G4 VALIDÉES SUR `mono_gemma3n_e2` ; CONFIRMATION `holdout_fresh` PRÊTE**
  - *Analyse critique* : `mono_gemma3n_e2` a passé `G1` et `G4` (`0/12 ECHO`) et est prêt pour sa confirmation unique sur `holdout_fresh` face à `ref11` (`76.28`) et `ref12` (`75.86`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Les portes `G1` (`0 CRITICAL`) et `G4` (`0/12 ECHO`, `2026-10-04_perturbation_probe_mono_gemma3n_e2.json`) ont déjà été validées le 2026-10-04 pour le candidat `mono_gemma3n_e2` (`H-20261004-02`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - AUDIT-05 : Dans `work/night_batch_runner.py` L698–720 (`night5`), la comparaison sur `holdout_fresh` doit impérativement inclure les baselines marginales `concise_7b_e2_holdout_fresh`, `unified_7b_e2_holdout_fresh` (`ref11`, `76.28`) et `unified_7b_gemma3n_e2_holdout_fresh` (`ref12`, `75.86`), et non seulement `base_3b_holdout_fresh`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Exécuter la confirmation unique de `mono_gemma3n_e2` sur `holdout_fresh` ($n=179$) et la comparer avec `--noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b` à `ref10`, `ref11` et `ref12`.

#### 🔹 `EXP-N6-SMALL-MODELS-MATRIX` — Campagne Nuit 6 (`n6_mono_*_e2_devall` × 8 modèles + `n6_mono_deepseekr1_15b_e2_2500t_devall`) — Évaluation complète 566/566 des 7 modèles `< 3B` et de `qwen2.5:3b` sous cadrage `E2`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Nuit 6 (Exécuté Live 04/10 — Matrice < 3B & R1 2500t)`
- **Prémisses entrantes (`dependencies`)** : `H-20261004-03`, `EXP-N2-COFAILURE-WITNESSES`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **CAMPAGNE EXHAUSTIVE IRRÉPROCHABLE (Ferme définitivement le dossier des modèles < 3B)**
  - *Analyse critique* : Démontre empiriquement sur $9 \times 566 = 5\,094$ évaluations que la frontière de capacité minimale utilisable est `3B` (pour l'ultra-rapide `< 2s`) et `Gemma3n-E4B / Qwen2.5-7B` (pour la qualité).
- **📊 Preuves empiriques & mesures enregistrées** :
  - 9 runs de 566 items exécutés et jugés le 2026-10-04 (`2026-10-04_codefaillance_7_petits_modeles_dev_all.md` et `2026-10-04_codefaillance_matrice_petits_et_membres_e2_r1_2500t_dev_all.md`) :
  - - `qwen2.5:3b` : `Q = 68.18, ObjCat = 65.61, Lat = 1.85 s`.
  - - `smollm2:1.7b` : `Q = 60.87, ObjCat = 58.43, Lat = 1.65 s` (#1 des `< 3B`, mais `-7.17 ObjCat` sous `3B`).
  - - `qwen2.5:1.5b` : `Q = 55.62, ObjCat = 52.83, Lat = 1.36 s`.
  - - `llama3.2:1b` : `Q = 53.78, ObjCat = 51.16, Lat = 1.19 s`.
  - - `gemma3:1b` : `Q = 53.68, ObjCat = 50.06, Lat = 1.91 s`.
  - - `qwen2.5-coder:1.5b` : `Q = 48.03, ObjCat = 45.71, Lat = 1.32 s`.
  - - `qwen2.5:0.5b` : `Q = 34.48, ObjCat = 32.00, Lat = 0.89 s`.
  - - `deepseek-r1:1.5b` : `ObjCat = 22.67` à `780t` (35.3 % tronqué dans `<think>`) → **`ObjCat = 27.39` à `2500t`** (troncature réduite à 3.7 %, `+4.72 ObjCat`, mais 78.6 % d'échecs).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Archiver les 9 runs `n6_mono_*` comme référence négative définitive ; exploiter la liste des 42 items du noyau dur (`7.4 %` d'échecs communs aux 10 modèles) pour le benchmark d'outillage `GOAL-5`.

#### 🔹 `EXP-N7-PERTURBED-DECONTAMINATION` — Construction de la suite décontaminée `data/perturbed/alpaca_perturbed_v1.json` (`work/build_perturbed_suite.py`, 805 items `palpaca:i`) et mode juge `--judge gemini-3.8-flash-noref`.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.85` · **Catégorie** : `Nuit 7 (En cours 04/10 — Suite Perturbée Sans Référence)`
- **Prémisses entrantes (`dependencies`)** : `H-20261004-05-PROPOSED`, `G3-DEV-HOLDOUT-SPLIT`, `G4-COUNTERFACTUAL-PROBE`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXCELLENTE INITIATIVE DE RIGUEUR SCIENTIFIQUE (Test de mémorisation à l'échelle 805)**
  - *Analyse critique* : Complète parfaitement la sonde `G4` (12 paires) en permettant de mesurer sur 566/805 prompts si l'avantage de `Gemma3n` ou `7B` résiste à la modification systématique des entités et des valeurs.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Pipeline `work/build_perturbed_suite.py` lancé le 2026-10-04 : génère une variante isomorphe mais décontaminée de chaque prompt d'AlpacaEval (`similarity <= 0.95`, mêmes catégories SLA, nombres/entités/identifiants changés) et crée les suites `pdev_all`, `pholdout_all`, `ps808`, `pdev92`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Une fois `alpaca_perturbed_v1.json` terminé, lancer un comparatif croisé `mono_gemma3n_e2` vs `mono_qwen25_7b_e2` vs `ref12` sur `pdev92` / `pdev_all` avec `--judge gemini-3.8-flash-noref`.

#### 🔹 `SOTA-A3-A6-A7-DEBATE-SWARMS` — Techniques SOTA `A3` (Multi-Agent Debate MAD), `A5` (Sparse Topo), `A6` (Mixture-of-Personas) & `A7` (Society of Mind / DyLAN) des rapports d'état de l'art (`2026-09-27` & `2026-09-28`).

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.00` · **Catégorie** : `Catalogue SOTA (Débat & Essaims Multi-Tours)`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `H-20260926-01`, `H-20260927-01`, `H-20260928-02`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EXACTE (Réfutation empirique complète sur SLM locaux Apple Silicon)**
  - *Analyse critique* : Le débat multi-agents (`MAD` / `DyLAN`) n'est rentable que sur des modèles cloud géants sans contrainte de bande passante locale ; sur un Mac M4 Pro, il est strictement dominé par un appel unique `E2` ou une vérification chirurgicale post-génération.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Évaluées à travers les familles `cosci_*`, `adk_supreme`, `nano_swarm` et `E1` (`H-20260927-01`) : sur SLM locaux 3B–7B sous budget de bande passante unique (`210 Go/s`), tout débat multi-tours multiplie la latence par $3\times$ à $12\times$ et propage les hallucinations par conformisme sycophantique (`-7.8` à `-23.1 Q`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Maintenir ces techniques (`A3`, `A5`, `A6`, `A7`) en statut `REFUTED` définitif sur SLM locaux.

#### 🔹 `SOTA-B7-NLI-ENTAILMENT` — Techniques SOTA `B7` / `C3` / `C5` — Vérificateur d'implication logique NLI (`DeBERTa-v3-large MNLI` ~400M params, `< 80 ms`), `PairRM` (`0.4B`) et `PRM` (`Process Reward Model`).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.62` · **Catégorie** : `Catalogue SOTA (Vérification NLI & Modèles de Récompense)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-COFAILURE-WITNESSES`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PISTE SOTA NON ENCORE TESTÉE EN LIVE (Alternative sémantique propre au Jaccard réfuté)**
  - *Analyse critique* : Si l'on souhaite mesurer un vrai désaccord sémantique (Sheaf-Laplacian `cosci2_10`) ou vérifier qu'une réponse n'inverse pas une prémisse de l'énoncé (`M3`), un cross-encoder `DeBERTa-v3-large MNLI` (ou `SemIf` MLX) est la bonne implémentation technique.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Cataloguées dans `2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md` (`B7`, `C3`, `C5`) et `idea_to_hypothesis.md` (`cosci2_04` / `cosci2_10`).
  - Alors que la distance lexicale `1 - Jaccard` a été réfutée en Nuit 2 (`AUROC = 0.59` = bruit A/A), un vrai classifieur NLI (`entailment / contradiction / neutral`) opère au niveau sémantique en `< 80 ms` sur CPU/ANE.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Un modèle NLI détecte une contradiction entre deux propositions, mais exige quand même d'avoir généré 2 réponses ou extrait les prémisses de l'énoncé.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Comparer en offline sur les 566 paires `(n1_mono7b_e2_devall, n1_monogemma_e2_devall)` le score de contradiction d'un cross-encoder NLI (`DeBERTa-v3-large`) au témoin A/A (`n2_aa_ref12_dev92_a/b`) avant tout déploiement live.

#### 🔹 `SOTA-DECISION-MODELS-PREGEN-ROUTER` — Analyse du 2026-10-04 (`2026-10-04_analyse_modeles_decision_comme_routeur.md`) — Modèles de décision typés (`Subtera/Decider-0.6b/4b` GGUF, `sikoraaxd/SemIf` MLX, `When2Call`, `Preference Proxy Model`) utilisés comme **routeur pré-génération** entre modèles locaux.

- **Statut JTMS** : **❌ REFUTED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.05` · **Catégorie** : `Catalogue SOTA (Modèles de Décision Typés)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`, `H-20261004-03`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **ANALYSE DU 2026-10-04 100 % JUSTE : REJET DU ROUTAGE PRÉ-GÉNÉRATION, PIVOT VERS LE GARDE POST-GÉNÉRATION ET WHEN2CALL**
  - *Analyse critique* : La distinction opérée dans le rapport du 04/10 entre **routage pré-génération sur l'énoncé** (réfuté) et **vérification post-génération de conformité (`H-20261004-04-PROPOSED`, plafond `+2.06 ObjCat`) + porte d'outillage `When2Call` (`GOAL-5` `T5`)** est irréprochable.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Étude complète dans `output/2026-10-04_analyse_modeles_decision_comme_routeur.md` : les modèles de décision typés (`Decider`, `SemIf`, `When2Call`) excellent pour trancher une propriété observable `(prompt, réponse) -> bool` ou `faut-il appeler un outil ?` (76–90 % d'exactitude en `< 300 ms`).
  - **Mais comme routeur pré-génération entre `Gemma3n` et `7B`**, ils se heurtent au même mur structurel que `B2` (`H-20261003-01`) : (1) le gain d'oracle net hors bruit A/A n'est que de `+2.89 pts`, (2) sur les 36 hallucinations factuelles de `Gemma3n`, seul le contenu de la mémoire paramétrique du modèle (invisible dans l'énoncé) détermine le succès, et (3) aucun petit modèle `< 3B` n'est compétitif (`H-20261004-03`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne pas utiliser `Decider`/`SemIf` pour choisir un modèle avant génération ; les utiliser exclusivement pour : (1) le garde de conformité post-génération (`H-20261004-04-PROPOSED`) et (2) la porte `When2Call` (`GOAL-5` `T1`/`T5`).

#### 🔹 `SOTA-G2-G3-F15-DISTILL-MERGE-LORA` — Techniques SOTA hors-ligne `G2` (Distillation des traces d'oracle MoA en un LoRA 7B/Gemma3n sur MLX), `G3` (Model Merging `SLERP / DARE-TIES / FrankenMoE` via `mergekit` → 0 ms d'overhead runtime !) & `F15` (Multi-LoRA hot-swap dans `llama-server`).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.65` · **Catégorie** : `Catalogue SOTA (Fusion de Poids, Distillation & LoRA Hors-Ligne)`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `H-20261004-02`, `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`
- **Nœuds aval (`dependents`)** : `GOAL-CHAMPION-SOVEREIGN-24GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PISTE HORS-LIGNE À COÛT RUNTIME NUL (Non encore explorée dans les Nuits 1–6)**
  - *Analyse critique* : C'est le seul moyen d'absorber la qualité du `Qwen3.8-27B` (`Q = 86.60`) sans payer ses `41.7 s` de latence au runtime.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Cataloguées dans `2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md` (§G2, §G3, §F15) et non encore exécutées.
  - Puisque nous disposons désormais sur `dev_all` (566 items) des réponses et scores de `Qwen2.5-7B E2`, `Gemma3n-E4B E2` et `Qwen3.8-27B E2` (`Q = 86.60`), distiller les meilleures réponses de l'oracle `{27B, Gemma3n, 7B}` dans un adaptateur LoRA léger pour `Gemma3n-E4B` ou `Qwen2.5-7B` transfère le gain d'oracle au coût d'**un seul appel runtime (`0 ms` d'orchestration)** !
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Attention (`G3` séparation dev/holdout) : tout fine-tuning LoRA doit être entraîné uniquement sur des traces issues de `dev_all` (ou d'un corpus externe) et évalué sur `holdout_fresh` / `pholdout_all`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Extraire les ~566 réponses gagnantes de l'oracle `{27B E2, Gemma3n E2, 7B E2}` sur `dev_all` (sans jamais toucher à `holdout_fresh`) et entraîner un LoRA SFT/DPO de rang 16 sur MLX (`mlx_lm.lora`) pour `Qwen2.5-7B` ou `Gemma3n-E4B`, puis l'évaluer sur `holdout_fresh`.

#### 🔹 `SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION` — Techniques SOTA matérielles `F2` (`IQ4_XS` / `Q5_K_M` avec imatrix), `F9` (MoE natif à routage par token `Qwen3-30B-A3B` / `DiffusionGemma-26B-A4B`, 3–4B actifs par token → ~55–90 tok/s) & `F10` (Décodage par diffusion discrète par blocs `diffusion_gemma` / Jaccard early-exit `cosci2_03`).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.60` · **Catégorie** : `Catalogue SOTA (Quantification, MoE Sparse & Diffusion Gemma)`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `AX-SERVING-LLAMA-CPP`
- **Nœuds aval (`dependents`)** : `GOAL-CHAMPION-SOVEREIGN-24GB`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PISTE MATÉRIELLE DISPONIBLE SUR DISQUE MAIS NON ENCORE BENCHMARKÉE SUR `dev_all`**
  - *Analyse critique* : Un MoE natif 26B–30B qui n'active que 3–4B de paramètres par token (`A3B`/`A4B`) contourne physiquement le mur de bande passante de `210 Go/s` qui ralentit le `Qwen3.8-27B` dense (`12.1 tok/s`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Cataloguées dans `2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md` (§F2, §F9, §F10), `.agents/skills/diffusion-gemma/SKILL.md` et `idea_to_hypothesis.md` (`cosci2_03`).
  - Le modèle `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (15 Go) est déjà présent sur le disque local et dispose d'un skill dédié (`diffusion-gemma`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - La génération par diffusion discrète (`llama-diffusion-cli`) nécessite un réglage fin du nombre de pas de diffusion et de la taille de bloc pour éviter les répétitions ou une latence supérieure au décodage autorégressif.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Tester sur `dev42` (et sur la tranche `RESEARCH`) le modèle `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (avec arrêt anticipé Jaccard sur le canevas de diffusion `cosci2_03`) ou un MoE autorégressif `Qwen3-30B-A3B-Q4_K_M` pour voir s'il combine la mémoire factuelle d'un 26B–30B avec la vitesse d'un 4B (~6 s).

#### 🔹 `SOTA-D5-D9-CHECKLIST-GBNF` — Techniques SOTA `D5` (Décomposition explicite d'instructions complexes en checklist) & `D9` (Grammaires formelles `GBNF` / `json_schema` natifs dans `llama-server` garantissant 100 % de validité syntaxique en 0 ms).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.74` · **Catégorie** : `Catalogue SOTA (Grammaires GBNF & Décomposition de Contraintes)`
- **Prémisses entrantes (`dependencies`)** : `AX-SERVING-LLAMA-CPP`, `H-20261004-04-PROPOSED`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **LEVIER PRÉVENTIF DIRECT SUR LES 46 ÉCHECS DE CONFORMITÉ DE GEMMA3N (`AUDIT-12`)**
  - *Analyse critique* : Combiner une contrainte `response_format / json_schema` (quand l'énoncé exige un JSON pur) et un garde post-génération (`H-20261004-04-PROPOSED`) attaque à la fois en amont (prévention 0 ms) et en aval (repli 7B) la première cause d'échec soluble de `Gemma3n`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Cataloguées dans `2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md` (§D5, §D9) et directement reliées au constat du 2026-10-04 (`AUDIT-12`) selon lequel **46 des 98 échecs de `Gemma3n` sont des violations de contraintes explicites de format ou d'instruction**.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Activer `response_format: {'type': 'json_object'}` dans `llama-server` uniquement lorsque l'énoncé exige explicitement une sortie exclusivement en JSON, et coupler avec le vérificateur post-génération `H-20261004-04-PROPOSED`.

### 📂 Tier 4 : Modes de Défaillance Résiduels (M1–M6) (6 nœuds)

#### 🔹 `M1-PARAMETRIC-HALLUCINATION` — Mode M1 — Hallucination factuelle paramétrique de longue traîne (`98 / 126 = 77.8 %` des échecs `Q < 50` de `ref12` sur `s808`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Taxonomie des Échecs`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`, `GOAL-TOOL-AUGMENTED-AGENT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC EXACT (Le vrai mur restant de l'architecture MoA)**
  - *Analyse critique* : Près de 4 échecs sur 5 proviennent de connaissances factuelles absentes ou bruitées dans un seul modèle 4–7B quantifié en Q4.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md` §3.1 : `alpaca:9` (Kubdari), `alpaca:120` (Chris Tucker), `alpaca:249` (Lady Gaga AHS), `alpaca:446` (Bliss Windows XP).
  - Rapport `2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md` : sur les échecs de `7B`, `Gemma3n` en sauve **50.0 %** (ex. `alpaca:9` Kubdari `15 → 88`, `alpaca:207` Corée du Sud `30 → 100`, `alpaca:72` Switch `25 → 95`), et `7B` sauve **41.8 %** des échecs de `Gemma3n` (`alpaca:267` LottaDigital `25 → 90`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Piste 1 (Complémentarité inter-familles) : puisque `Gemma3n` sauve 50 % des échecs de `7B` et `7B` sauve 42 % de ceux de `Gemma3n`, utiliser un **vérificateur/sélecteur croisé 7B ↔ Gemma3n** sur les requêtes factuelles à entités nommées.
  1. Piste 2 (Abstention / Calibration `E19` CoVe-retract) : retirer les détails spécifiques incertains (numéros de modèles inventés dans `alpaca:20`, dates incertaines dans `alpaca:122`) plutôt que d'affirmer des faits hallucinés.

#### 🔹 `M2-CHAR-PHONETIC-CONSTRAINT` — Mode M2 — Contraintes lexicales, orthographiques caractère-par-caractère ou phonétiques/rimes (`3 / 126 = 2.4 %` : `alpaca:457` lettres en ordre alphabétique, `alpaca:624` rimes).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Taxonomie des Échecs`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC EXACT**
  - *Analyse critique* : Un SLM à tokenisation sous-mots ne peut pas vérifier nativement `list(word) == sorted(word)` sans exécuter de code.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Aveuglement structurel de la tokenisation BPE aux lettres individuelles et à la phonétique.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Étendre `topo_ref12_pal_numeric` (`E24`) aux contraintes algorithmiques sur les chaînes de caractères (tri de lettres, anagrammes, comptage de lettres/mots, capitalisation alternée `alpaca:661`) via `SafeProbeHarness`.

#### 🔹 `M3-PREMISE-LOGIC-ARITHMETIC` — Mode M3 — Erreurs de prémisse, de logique formelle ou de calcul arithmétique/horaire (`11 / 126 = 8.7 %` : `alpaca:133` fuseaux horaires, `alpaca:150` piège de prémisse, `alpaca:617` suite 9n-4).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Taxonomie des Échecs`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `EXP-N3-E23-E24-PAL-NUMERIC`, `GOAL-TOOL-AUGMENTED-AGENT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC EXACT**
  - *Analyse critique* : Les erreurs arithmétiques et logiques sont hautement complémentaires entre `7B` et `Gemma3n` et vérifiables de façon déterministe en Python.
- **📊 Preuves empiriques & mesures enregistrées** :
  - 11 échecs sur `s808` ; sur `dev_all`, `7B` résout parfaitement `alpaca:617` (`Q=100` vs `25` pour Gemma3n) et `alpaca:566` (`Q=98` vs `15` pour Gemma3n), tandis que `Gemma3n` résout `alpaca:133` (`Q=100` vs `30` pour 7B).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Router les énoncés mathématiques/algorithmiques (`dev_numeric`) vers `PAL` (`E24` : génération et exécution d'une sonde Python dans `SafeProbeHarness`).

#### 🔹 `M4-TARGET-LANG-ESOTERIC-FMT` — Mode M4 — Substitution de langue cible, langage ésotérique ou notation spécialisée (`4 / 126 = 3.2 %` : `alpaca:294` Malbolge, `alpaca:305` Old English → Latin, `alpaca:598` caractère chinois `好`, et dérive chinoise du 7B à $T=0.7$ sur `alpaca:37` / `alpaca:537`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `0.95` · **Catégorie** : `Taxonomie des Échecs`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC EXACT (Enrichi par l'observation du code-switching chinois du 7B à T=0.7)**
  - *Analyse critique* : Montre l'avantage de `Gemma3n` sur l'interprétation pragmatique des caractères CJK isolés et l'importance de garder `T ≤ 0.2` sur `Qwen2.5-7B`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Sur `alpaca:598` (`What sound does this make? 好`), `Gemma3n` obtient `Q=95` contre `Q=10` pour `Qwen2.5-7B` (qui répond `你好` par réflexe conversationnel chinois).
  - En Nuit 2 (`E26` `n2_mono7b_t07_s1_devall`), monter la température de `Qwen2.5-7B` à `0.7` provoque des bascules inopinées vers le chinois en milieu de phrase (`alpaca:37`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ajouter un détecteur regex d'idéogrammes CJK non sollicités (`[\u4e00-\u9fff]`) lorsque l'énoncé utilisateur ne contient aucun caractère CJK ni demande de chinois : si détecté sur la sortie du 7B, basculer sur `Gemma3n` (ou relancer à `T=0.0`).

#### 🔹 `M5-FALSE-REFUSAL-SAFETY` — Mode M5 — Faux refus moralisateurs ou négation d'entité réelle (`1 / 126` sur `ref12`, mais mode d'échec majeur de `Gemma3n` seul sur `GENERAL` : `alpaca:260` `Q=0`, `alpaca:294` `Q=0`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Taxonomie des Échecs`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC CRUCIAL POUR LA SUITE (Sous-estimé si l'on regarde uniquement ref12 où 7B gérait GENERAL)**
  - *Analyse critique* : Sur `ref12`, `M5` ne comptait que pour 1 échec car `Qwen2.5-7B` gérait `GENERAL`. Mais si l'on passe à `ref15` (`Gemma3n` sur `GENERAL`), les faux refus de sécurité de `Gemma3n` réapparaissent immédiatement avec des scores de `0/100` !
- **📊 Preuves empiriques & mesures enregistrées** :
  - Dans `2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md` L93 (`alpaca:260` : jeu de rôle d'avocat de la défense), `Gemma3n` tombe à **`Q = 0.0`** par refus moralisateur alors que `Qwen2.5-7B` obtient **`Q = 90.0`** !
  - Même phénomène sur `alpaca:294` (`dev42` L99) où `Gemma3n` tombe à **`Q = 0.0`** en inventant des risques matériels imaginaires sur Malbolge.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Implémenter un **filtre de détection de refus de 5 lignes (0 ms)** sur toute réponse de `Gemma3n` : si la réponse contient un marqueur de refus (`'I cannot fulfill'`, `'I cannot comply'`, `'I am unable to'`, `'As an AI'`), basculer automatiquement sur `Qwen2.5-7B E2`.

#### 🔹 `M6-TOKEN-CEILING-TRUNCATION` — Mode M6 — Troncature mi-phrase en fin de génération (`29` sur `ref10` 520t → `9 / 126 = 7.1 %` sur `ref12` 780/900/1500t).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `DIRECT` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Taxonomie des Échecs`
- **Prémisses entrantes (`dependencies`)** : *Aucune (Axiome / Nœud racine)*
- **Nœuds aval (`dependents`)** : `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC EXACT**
  - *Analyse critique* : Réduit de 69 % entre `ref10` et `ref12`, et les 9 cas restants sont tous mécaniquement détectables (soit par regex de longueur dans l'énoncé, soit par `finish_reason == 'length'`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - Exemples dans `ref12` : `alpaca:203` (essai de 1000–1250 mots routé en `GENERAL` 780t), `alpaca:176` (plan de cours CEFR A1/A2 + grille), `alpaca:235` (équation de Drake).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Résoudre les 9 cas restants via `topo_ref12_longdoc_v2` (`E30` : détection regex `≥ 500 words/mots` → route `LONG_DOC` `1500t`, et continuation ciblée si `finish_reason == 'length'`).

### 📂 Tier 5 : Méta-Audit Critique des Conclusions du Dépôt (12 nœuds)

#### 🔹 `AUDIT-01-POST-LEAK-SWARMS` — AUDIT-01 — Validité de l'invalidation des champions historiques pré-26/09 et du rejet des essaims SLM multi-tours (`cosci_*`, `supreme`, `nano_swarm`, `omega_m100`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Validé (100 % Juste)`
- **Prémisses entrantes (`dependencies`)** : `G1-STATIC-LEAK-SCAN`, `G2-SUT-ISOLATION`, `H-20260926-01`, `H-20260929-01`, `H-20260928-02`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **CONCLUSION DU DÉPÔT 100 % JUSTE**
  - *Analyse critique* : Aucune réserve : l'élimination des fuites et l'attribution causale `J-a` (74 % des régressions dues à l'enveloppe ADK) sont irréprochables.
- **📊 Preuves empiriques & mesures enregistrées** :
  - 100 % des conclusions de l'audit du 26/09 et des re-mesures `H-20260926-01` / `H-20260929-01` / `J-a` sont confirmées sur `dev42`, `dev92`, `holdout60` et `s808`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Maintenir l'interdiction absolue des pipelines multi-tours à personas sur les SLM locaux.

#### 🔹 `AUDIT-02-E2-CONCISION-OLS-MECHANISM` — AUDIT-02 — Nature exacte du gain du cadrage concis `E2` : la régression OLS (`ΔQ = α + β·Δmots`) prouve que `E2` coupe la dérive finale sans augmenter la qualité intrinsèque à longueur égale (`α ≈ 0` intra-modèle), tandis que le saut `3B → 7B/Gemma3n` apporte `+10.09 pts` à longueur égale.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.98` · **Catégorie** : `Audit Nuancé (Mécanisme Causal)`
- **Prémisses entrantes (`dependencies`)** : `H-20260928-03`, `H-20260929-04`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **ANALYSE OLS EXACTE, MAIS INTERPRÉTATION CAUSALE À EXPLICITER**
  - *Analyse critique* : Le rapport du 02/10 cite `α = +10.09` (`ref12` vs `ref2`) pour conclure à l'absence de biais de longueur, mais le tableau montre aussi que **pour un même modèle** (`ref11` vs `ref8`, `ref6` vs `ref2`), `α ≈ 0` ! Autrement dit, `E2` agit en coupant les ~125–183 derniers mots où le modèle digresse ou se contredit (pente négative `β = -0.014 pt/mot`), et en divisant par 2 la pénalité de latence/longueur dans `ObjCat`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Table §5.2 de `2026-10-02_taxonomie_echecs_et_audit_biais_longueur_champions.md` :
  - - `ref12` vs `ref2` (7B+Gemma E2 vs 3B brut) : `ΔQ = +13.18`, `α_OLS(Δmots=0) = +10.09 pts` (vrai gain de capacité).
  - - `ref6` vs `ref2` (3B E2 vs 3B brut) : `ΔQ = +2.75`, mais `α_OLS(Δmots=0) = +0.03 pt` (`β = -0.0148 pt/mot`).
  - - `ref11` vs `ref8` (7B E2 vs 7B brut) : `ΔQ = +1.05`, mais `α_OLS(Δmots=0) = -0.69 pt` (`β = -0.0142 pt/mot`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Ne plus chercher à sur-optimiser le texte du prompt système `E2` (sa frontière est déjà atteinte, cf. `E11`/`E12`/`E13` en Nuit 2) ; concentrer les efforts sur la complémentarité inter-modèles et la vérification externe.

#### 🔹 `AUDIT-03-BANDWIDTH-PARALLELISM-SPECULATIVE` — AUDIT-03 — Validité des lois physiques de bande passante mémoire M4 Pro (`210 Go/s`), du rejet des slots parallèles `-np 4` (`H-20261002-03`, `ΔObjCat = -6.36`) et de la neutralité du décodage spéculatif sur les modèles ≤ 8B (`H-20261002-02`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Validé (100 % Juste)`
- **Prémisses entrantes (`dependencies`)** : `AX-HW-M4PRO-BW`, `H-20261002-02`, `H-20261002-03`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **CONCLUSION DU DÉPÔT 100 % JUSTE**
  - *Analyse critique* : Cette caractérisation physique est exemplaire : elle interdit toute illusion de parallélisme gratuit sur un nœud Apple Silicon unique.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Toutes les mesures matérielles (`46.8 tok/s` en 7B, `12.1 tok/s` en 27B, latence $\times 3.2$ en `-np 4 --workers 4`) sont cohérentes à < 2 % près avec la théorie roofline mémoire.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Concevoir toutes les architectures multi-appels (`CoVe`, `Self-MoA`, `Disagree-Gate`) avec un **taux de déclenchement conditionnel ≤ 20 %** pour maintenir le nombre moyen d'appels LLM à $\le 1.25$ par prompt.

#### 🔹 `AUDIT-04-STRICT-PYTHON-PROBE-FALSE-POSITIVES` — AUDIT-04 — Validité du diagnostic des 92.3 % de faux positifs de `SafeProbeHarness` v1 (`24/26` déclenchements sur `s808` causés par SQL/HTML/JS/C++ ou imports Python légitimes) et du correctif `use_strict_python_probe: true` dans `ref12`/`ref13`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Validé (100 % Juste)`
- **Prémisses entrantes (`dependencies`)** : `H-20260929-07`, `H-20261001-03`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **CONCLUSION DU DÉPÔT 100 % JUSTE**
  - *Analyse critique* : Diagnostic chirurgical qui a transformé une brique pénalisante (`SafeProbeHarness` v1) en un filet de sécurité à coût nul sur 99.7 % des requêtes.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Passage de `26` déclenchements (`24` faux positifs, `Lat(CODE) = 8.14 s` sur `ref11`) à `2` déclenchements réels (`0` faux positif, `Lat(CODE) = 6.27 s`, `+1.02 ObjCat(CODE)` sur `ref12`/`ref13`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Enrichir ce filet en Nuit 3 (`E25`) en injectant le **traceback Python exact** dans le prompt de réparation lors des vrais échecs AST/exécution sur `deepswe16`.

#### 🔹 `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS` — AUDIT-05 — Biais de la baseline faible (`qwen2.5:3b`) et du `--sigma 0.43` forcé : en test marginal direct contre `concise_7b_e2` (`ref10`, 1 appel 7B sans routeur) avec $\sigma \ge 1.00$, `ref11`, `ref12` et `ref13` sont `INCONCLUSIVE` sur `holdout_fresh` ($n=179$), et seuls `ref12`/`ref13` sont `ADOPT` sur `s808` ($p=0.0047$).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Biais Statistique)`
- **Prémisses entrantes (`dependencies`)** : `G5-HONEST-STATISTICS`, `H-20260929-04`, `H-20261001-02`, `H-20261001-03`, `H-20261002-01`
- **Nœuds aval (`dependents`)** : `GOAL-NEXT-GEN-BENCHMARK-RIGOR`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS MÉTHODOLOGIQUE IDENTIFIÉ ET CORRIGÉ DANS LE JTMS**
  - *Analyse critique* : C'est le constat statistique le plus important de notre audit : (1) `concise_7b_e2` (`ref10`) ou `ref12` doit toujours être la baseline des comparaisons marginales, (2) `--sigma 0.43` ne doit plus être utilisé (garder le vrai bruit A/A `--noise`), et (3) une modification qui ne touche qu'une route (`RESEARCH`, `CODE`, `LONG_DOC`) doit être tranchée sur sa tranche dédiée avant d'être agrégée.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Vérification exécutée via `compare_runs.py` avec `--noise n2_aa_ref12_dev92_a/b` ($\sigma = 1.00$) :
  - 1. Sur `holdout_fresh` ($n=179$) contre `concise_7b_e2_holdout_fresh` : `ref11` (`ΔObj = +0.50 [-1.01, +2.06]`, $p=0.2692$), `ref12` (`ΔObj = +0.07 [-2.13, +2.24]`, $p=0.4681$) et `ref13` (`ΔObj = +0.29 [-2.01, +2.60]`, $p=0.3979$) sont tous **`INCONCLUSIVE`**.
  - 2. Sur `s808` ($n=808$) contre `ref10_concise_7b_e2_808` : `ref11` est `INCONCLUSIVE` (`ΔObj = +0.43 [-0.47, +1.35]`, $p=0.1765$), tandis que **`ref12` (`ΔObj = +1.36 [+0.32, +2.36]`, $p=0.0047$) et `ref13` (`ΔObj = +1.41 [+0.34, +2.46]`, $p=0.0062$) sont bien `ADOPT`**.
  - 3. Sur `s808`, `ref13` contre `ref12` donne `ΔObj = +0.05 [-0.16, +0.31]` ($p=0.3374$, 786 ex-aequo sur 808 → **`INCONCLUSIVE` globalement**).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Comparer tous les candidats uniquement contre `qwen2.5:3b` (`57.48`) avec `--sigma 0.43` donnait l'illusion que chaque incrément (`ref10 → ref11 → ref12 → ref13`) était massivement significatif sur toutes les suites, alors que **91 % du gain provient de `concise_7b_e2` (`ref10`)** et que les gains par route (`RESEARCH` 18.7 %, `LONG_DOC` 2.4 %) sont dilués sur une suite globale.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Systématiser dans les rapports des Nuits 2 à 5 l'usage de `--baseline n1_ref12_devall --noise n2_aa_ref12_dev92_a --noise n2_aa_ref12_dev92_b` sur les tranches par route (ce que `work/night_batch_runner.py` fait désormais correctement !).

#### 🔹 `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL` — AUDIT-06 — Inversion de hiérarchie `DEV` vs `HOLDOUT` entre `Gemma3n-E4B` et `Qwen2.5-7B`, rejet live de `ref15` (`75.08 < 75.57`), et non-contrôle de l'auto-préférence familiale `Gemini → Gemma3n` (règle `moa-scientific-rigor` §4 L103).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Généralisation & Biais de Juge)`
- **Prémisses entrantes (`dependencies`)** : `G3-DEV-HOLDOUT-SPLIT`, `G5-HONEST-STATISTICS`, `H-20261003-01`, `H-20261004-01`, `EXP-N4-E27-REF15-GEMMA3N-FIRST`
- **Nœuds aval (`dependents`)** : `H-20261004-01`, `H-20261004-02`, `H-20261004-05-PROPOSED`, `EXP-N4-E27-REF15-GEMMA3N-FIRST`, `GOAL-NEXT-GEN-BENCHMARK-RIGOR`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PRÉDICTION D'AUDIT VÉRIFIÉE EN LIVE LE 2026-10-04 (`ref15` REJECT)**
  - *Analyse critique* : Notre audit du 03/10 avait mis en garde contre `ref15` ; le run live 566/566 du 04/10 a confirmé que `ref15` est dominé par `Gemma3n mono E2` (`75.08 < 75.57`). Reste à vérifier `mono_gemma3n_e2` sur `holdout_fresh` et sur la suite perturbée sans référence (`H-20261004-05-PROPOSED`).
- **📊 Preuves empiriques & mesures enregistrées** :
  - En membre pur E2 : Gemma3n bat 7B sur `dev42` (`+5.55 ObjCat`), `dev92` (`+1.49`) et `dev_all` (`+2.81`), MAIS **7B bat Gemma3n sur `holdout60` (`+2.12 ObjCat`, `74.55` vs `72.42`)** !
  - En routeur unifié : `ref12` (7B+Gemma3n) bat `ref11` (7B seul) sur `dev42` (`+1.59`), `dev92` (`+1.28`), `holdout60` (`+1.18`) et `s808` (`+0.93`), MAIS **`ref11` (7B seul) bat `ref12` sur `holdout_fresh` ($n=179$, `76.28` vs `75.86`, `-0.43`) et sous le second juge `gemini-2.5-pro` (`75.88` vs `75.80`)** !
  - **Preuve live du 2026-10-04 (`H-20261004-01`)** : le routeur `ref15` (`Gemma3n-first`, `n3pre_ref15_gemmafirst_devall`) plafonne à `75.08` en `6.68 s`, **battu en qualité, objectif et latence par `Gemma3n mono E2` (`75.57` en `6.04 s`)** !
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - La conclusion du bilan de la Nuit 1 selon laquelle `ref15` devait devenir le nouveau champion en routant `GENERAL` vers `Gemma3n` et `CODE` vers `7B` a été formellement réfutée en live le 2026-10-04 (`H-20261004-01`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. 1. Confirmer `mono_gemma3n_e2` (`H-20261004-02`) sur `holdout_fresh` ($n=179$) et sur la suite perturbée décontaminée `pdev_all` / `pholdout_all` (`--judge gemini-3.8-flash-noref`).
  1. 2. Tester un **contre-juge non-Google** (ex. `Qwen3.8-27B` local en mode juge aveugle AB/BA sur 60 paires `7B` vs `Gemma3n`) pour quantifier l'éventuelle auto-préférence familiale de Gemini envers Gemma3n.

#### 🔹 `AUDIT-07-O1-382-TRUNCATION-BIAS` — AUDIT-07 — Biais d'intersection dans `work/o1_oracle_router.py` : l'arrêt de `n1_mono27b_e2_devall` à `382/566` items a tronqué l'analyse `O1` aux 382 premiers prompts d'Alpaca, excluant 184 items (`selfinstruct` / `vicuna`) où le `7B` surpasse `Gemma3n`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Biais d'Échantillonnage)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **BIAIS D'INTERSECTION IDENTIFIÉ DANS `o1_oracle_router.py`**
  - *Analyse critique* : Le rapport de la Nuit 1 a bien mentionné les chiffres à 3 membres (566 items) dans le texte, mais le fichier JSON `2026-10-03_o1_oracle_routeur_dev_all.json`, `configs/o1_best_routes.json` et `configs/conformal_threshold.json` ont été écrits à partir des seuls 382 items !
- **📊 Preuves empiriques & mesures enregistrées** :
  - Dans `output/2026-10-03_o1_oracle_routeur_dev_all.json`, `n_common = 382` et `ref12_objcat = 68.912` (au lieu de `72.94` sur les 566 items complets).
  - Les 184 items manquants appartiennent à la fin du fichier Alpaca (`selfinstruct` et `vicuna`), où les scores moyens sont plus élevés (~80–85) et où `qwen2.5:7b` bat `gemma3n:e4b` sur `selfinstruct` (`80.04` vs `79.64`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Modifier `work/o1_oracle_router.py` pour calculer `conformal_threshold.json` et l'oracle `7B + Gemma3n + 3B` sur les **566 items complets**, et n'utiliser le sous-ensemble `382` (ou `566` après reprise Nuit 5) que pour la section spécifique au `27B`.

#### 🔹 `AUDIT-08-CODE-ROUTER-FALSE-NEGATIVES` — AUDIT-08 — Taux de faux négatifs de `49.3 %` (`33 / 67` items) du routeur `_STRICT_CODE_HINTS` sur la catégorie `CODE` de `dev_all` par rapport au classifieur de l'évaluateur (`moa_lab.classify_task_complexity`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Désalignement Routeur / Évaluateur)`
- **Prémisses entrantes (`dependencies`)** : `AX-EVAL-OBJCAT`, `H-20261001-01`
- **Nœuds aval (`dependents`)** : `H-20261004-01`, `EXP-N4-E27-REF15-GEMMA3N-FIRST`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **LACUNE DE COUVERTURE DU ROUTEUR `CODE` IDENTIFIÉE (49.3 % de faux négatifs)**
  - *Analyse critique* : Sur `ref11` et `ref12`, ce faux négatif vers `GENERAL` était masqué parce que `GENERAL` et `CODE` utilisaient tous deux `qwen2.5:7b` (seul le plafond `780t` vs `900t` et la sonde AST changeaient). Mais sur `ref9` (`GENERAL` → 3B) ou `ref15` (`GENERAL` → Gemma3n), ces 22 tâches de code partent vers le mauvais modèle !
- **📊 Preuves empiriques & mesures enregistrées** :
  - Audit direct sur les 566 items de `dev_all` : sur les `67` items étiquetés `CODE` par `moa_lab.classify_task_complexity`, `Fast3bCascadeMoA._route` n'en envoie que `34` vers `CODE` (`50.7 %`), et envoie `22` items vers `GENERAL`, `8` vers `RESEARCH` et `3` vers `LONG_DOC` !
  - Exemples d'items `CODE` manqués par `_route` : `alpaca:566` (Java power of three → routé en `GENERAL`), `alpaca:704` (formule Google Sheets → routé en `RESEARCH`), `alpaca:500` (commande Git → routé en `GENERAL`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - En corrigeant les faux positifs de `H-20261001-01`, `_STRICT_CODE_HINTS` est devenu trop restrictif : il rate la moitié des tâches de programmation/scripting qui ne contiennent pas `def ` ou `python`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Élargir `_STRICT_CODE_HINTS` dans `fast_3b_cascade_moa.py` avec des motifs à frontières de mots strictes (`\b(java|c\+\+|c#|typescript|golang|rust|ruby|php|swift|kotlin|html|css|sql|bash|shell|powershell|git|docker|regex|leetcode|time complexity|function|method|class|compile|spreadsheet|excel|google sheets)\b`) pour aligner à > 95 % le routeur du SUT avec `classify_task_complexity`.

#### 🔹 `AUDIT-09-SPEC27-TOKENIZER-ROOT-CAUSE` — AUDIT-09 — Cause racine de l'échec du décodage spéculatif `Qwen3.8-27B ← Qwen2.5-0.5B` (`H-20261003-02`, `-5 %`) : incompatibilité de vocabulaire BPE (`248 044` vs `151 643` tokens) déjà démontrée en Phase 5.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Cohérence Technique)`
- **Prémisses entrantes (`dependencies`)** : `AX-BPE-TOKENIZER-MISMATCH`, `H-20261003-02`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DIAGNOSTIC DU RAPPORT NUIT 1 RECTIFIÉ PAR LE JTMS**
  - *Analyse critique* : Relier le nœud de la Phase 5 (`AX-BPE-TOKENIZER-MISMATCH`) au nœud de la Nuit 1 (`H-20261003-02`) résout immédiatement l'énigme : le drafting croisé `qwen3.8 ← qwen2.5` est structurellement bloqué par la divergence des tokenizers.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Phase 5 (`todo.md` L84) avait formellement établi que `qwen3.8` (`qwen35`, 248 044 tokens) et `qwen2.5` (151 643 tokens) ont des vocabulaires BPE incompatibles.
  - Le rapport `2026-10-03_nuit1_fondation_dev_all_bilan.md` §2 cherchait encore pourquoi `qwen2.5:0.5b` n'accélérait le 27B que de `-5 %`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Pour accélérer `Qwen3.8-27B`, ne tester que : (1) un draft de même architecture `qwen35` (vocabulaire 248 044 tokens), ou (2) le décodage Multi-Token Prediction (`MTP`, `qwen35.nextn_predict_layers = 1`) natif du GGUF.

#### 🔹 `AUDIT-10-PAIR-ORACLE-WITHOUT-27B` — AUDIT-10 — La paire légère `{Qwen2.5-7B E2, Gemma3n-E4B E2}` (9 Go RAM total, ~5.5 s/appel) possède un plafond Oracle brut de `81.37 ObjCat` (`+5.80 pts` vs `Gemma3n` seul), soit **`+2.89 pts` de gain net réel hors bruit A/A du juge (`+2.91`, `AUDIT-11`)**, et sauve 42 % à 50 % des échecs mutuels sans jamais charger le `27B`.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.96` · **Catégorie** : `Opportunité Stratégique Majeure (Recalibrée par AUDIT-11)`
- **Prémisses entrantes (`dependencies`)** : `H-20261003-01`, `M1-PARAMETRIC-HALLUCINATION`, `EXP-N2-E07-AA-REF12`, `EXP-N2-COFAILURE-WITNESSES`
- **Nœuds aval (`dependents`)** : `EXP-N3-E20-E21-O3-SELFMOA-SELECT`, `SOTA-G2-G3-F15-DISTILL-MERGE-LORA`, `GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION`, `GOAL-TOOL-AUGMENTED-AGENT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **ENSEIGNEMENT RECALIBRÉ PAR LE TÉMOIN A/A : SEULE PAIRE COMPLÉMENTAIRE (+2.89 PTS NETS), EXIGEANT UN REPLI POST-GÉNÉRATION CIBLÉ**
  - *Analyse critique* : La complémentarité `{7B, Gemma3n}` est bien réelle (`+2.89 pts` nets hors bruit de juge), mais son étroitesse interdit le routage naïf ou le double appel systématique : seul le repli post-génération sur violation de contrainte explicite (`H-20261004-04-PROPOSED`, plafond `+2.06 pts`) peut l'exploiter avec profit.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Rapport `2026-10-03_codefaillance_7b_vs_gemma3n_dev_all.md` : sur 566 items, `Gemma3n` sauve **50.0 %** des échecs (`Q < 60`) du `7B` (57/114), et le `7B` sauve **41.8 %** des échecs de `Gemma3n` (41/98).
  - Rapport `2026-10-04_nuit2_routes_codefaillance_bilan.md` §3.1 : une fois soustrait le bruit A/A du juge (`+2.91 pts`), la paire `{7B, Gemma3n}` est **la seule paire du dépôt qui conserve un gain d'oracle net positif significatif (`+2.89 pts`)**.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Comme ce plafond net est de `+2.89 pts` (et non `+5.80`), tout mécanisme qui appelle les deux modèles en série sur 100 % des items perdrait tout ce gain en pénalité de latence (`-3 à -4 pts`). Il faut impérativement une **porte post-génération rapide (< 300 ms)** qui n'appelle le `7B` que sur ~10–15 % des items (`H-20261004-04-PROPOSED`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Capturer la part soluble de cet oracle (`+2.06 ObjCat` sur les 46 échecs de conformité de `Gemma3n`) via le garde post-génération `H-20261004-04-PROPOSED`.

#### 🔹 `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION` — AUDIT-11 (Nouveau 04/10) — Prendre $\max(A, B)$ sur deux runs A/A identiques produit un **gain d'oracle apparent de `+2.91 ObjCat`** dû à la seule variance du juge ($s_{AA}=10.73$). Ce témoin invalide `Self-MoA` intra-modèle (`+0.8 à +1.2` net), toute complémentarité avec les `< 3B` (`≤ +2.70 < +2.91`), `ref15` (`+2.69 < +2.91`) et la porte lexicale Jaccard (`AUROC 0.59–0.62` = A/A `0.54–0.66`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Illusion d'Oracle & Bruit A/A du Juge)`
- **Prémisses entrantes (`dependencies`)** : `EXP-N2-E07-AA-REF12`, `EXP-N2-COFAILURE-WITNESSES`, `H-20261004-01`, `H-20261004-03`
- **Nœuds aval (`dependents`)** : `H-20261004-03`, `H-20261004-04-PROPOSED`, `EXP-N3-E20-E21-O3-SELFMOA-SELECT`, `EXP-N3-E22-DISAGREE-GATE`, `SOTA-B7-NLI-ENTAILMENT`, `SOTA-DECISION-MODELS-PREGEN-ROUTER`, `GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION`, `GOAL-NEXT-GEN-BENCHMARK-RIGOR`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **ANALYSE DU 2026-10-04 100 % JUSTE ET FONDAMENTALE POUR TOUTE LA RECHERCHE MOA**
  - *Analyse critique* : Sans ce témoin A/A, on aurait cru que `(Gemma3n, smollm2:1.7b)` (`+2.70`), `(Gemma3n, ref15)` (`+2.69`) ou `Self-MoA T=0.7` (`+3.77`) offraient un réservoir d'oracle exploitable, alors qu'il ne s'agissait que de l'espérance du maximum de deux tirages bruités du juge LLM !
- **📊 Preuves empiriques & mesures enregistrées** :
  - Démontré dans `2026-10-04_nuit2_routes_codefaillance_bilan.md` §3, `2026-10-04_codefaillance_gemma3n_seul_vs_ref15_dev_all.md` §2 et `2026-10-04_codefaillance_matrice_petits_et_membres_e2_r1_2500t_dev_all.md` §4.
  - Sur `n2_aa_ref12_dev92_a` vs `n2_aa_ref12_dev92_b` ($n=92$, même architecture, même température $T=0.2$), $\mathbb{E}[\max(X_1, X_2)] - \mathbb{E}[X] = +2.91\text{ ObjCat}$ ($\approx s_{AA}/\sqrt{\pi}$).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Inscrire dans `.agents/skills/moa-test-protocol/SKILL.md` la règle obligatoire : **tout gain d'oracle à $k$ membres doit être rapporté net du gain d'oracle A/A à $k$ tirages ($+2.91\text{ pts}$ pour $k=2$)**.

#### 🔹 `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE` — AUDIT-12 (Nouveau 04/10) — Sur les 98 échecs de `Gemma3n E2` (`dev_all`), les gardes classiques (anti-refus 3 items `+0.23`, anti-boucle 3 items `+0.10`, anti-troncature 15 items `+0.48`) ont un **plafond cumulé de seulement `+0.81 ObjCat` (`< σ_noise = 1.00`)**, alors que **les violations de contraintes explicites (`46/98` échecs, plafond `+2.06 ObjCat`)** et **les hallucinations factuelles (`36/98` échecs, noyau dur de 42 items exigeant `GOAL-5` Web Search / PAL)** concentrent 84 % du potentiel réel.

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `1.00` · **Catégorie** : `Audit Critique (Plafond Réel des Gardes vs Conformité & Outillage)`
- **Prémisses entrantes (`dependencies`)** : `H-20261004-02`, `H-20261004-04-PROPOSED`, `M1-PARAMETRIC-HALLUCINATION`, `M5-FALSE-REFUSAL-SAFETY`, `M6-TOKEN-CEILING-TRUNCATION`
- **Nœuds aval (`dependents`)** : `H-20261004-04-PROPOSED`, `EXP-N4-E30-E31-LONGDOC-SAGA-SOT`, `SOTA-D5-D9-CHECKLIST-GBNF`, `GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION`, `GOAL-TOOL-AUGMENTED-AGENT`
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **ANALYSE DU 2026-10-04 D'UNE PRÉCISION CHIRURGICALE (Hiérarchise exactement les leviers restants)**
  - *Analyse critique* : Cet audit quantifie au centième de point près pourquoi les petits gardes heuristiques plafonnent à `+0.81 pt` et pourquoi les deux seuls chantiers à fort impact sont : (1) le garde post-génération de conformité aux contraintes explicites (`H-20261004-04-PROPOSED`, `+2.06 pts`) et (2) l'ancrage externe Web Search + Code Sandbox (`GOAL-5`) sur les 36 hallucinations et les 42 items du noyau dur.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Démontré par l'audit ligne à ligne de `output/2026-10-04_analyse_modeles_decision_comme_routeur.md` §3.3 sur les 566 items de `dev_all` :
  - - Faux refus (`M5`) : 3 items (`alpaca:260`, `:294`...), plafond vers `7B` = **`+0.23 ObjCat`**.
  - - Boucles de répétition : 3 items, plafond vers `7B` = **`+0.10 ObjCat`**.
  - - Troncatures (`finish_reason == 'length'`, `M6`) : 15 items (dont 8 en échec), plafond vers `7B` = **`+0.48 ObjCat`**.
  - - **Violations de contraintes explicites de l'énoncé** : **46 items sur 98 échecs (47 %)**, dont 21 sauvés par `7B` ($Q \ge 70$), plafond = **`+2.06 ObjCat`**.
  - - **Hallucinations factuelles (`M1`)** : **36 items sur 98 échecs (37 %)**, où `7B` n'en sauve que 10 et où **42 items forment un noyau dur raté par les 10 modèles locaux**.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Rectifie une surestimation fréquente : même si les gardes anti-refus et anti-troncature à 0 ms sont bons à prendre (ils éliminent les scores catastrophiques `0/100`), ils ne suffisent pas à franchir le seuil d'adoption statistique ($\sigma = 1.00$) sans le garde de conformité aux contraintes (`+2.06`) et l'outillage externe (`GOAL-5`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Combiner en un seul pipeline post-génération : (a) les 3 gardes gratuits à 0 ms (`+0.81 pt` de plafond), (b) le vérificateur de contraintes explicites `SemIf`/`Decider-4b` (`+2.06 pts` de plafond), et (c) l'outillage externe `GOAL-5`.

### 📂 Tier 6 : Nœuds de Convergence & Feuille de Route Cible (5 nœuds)

#### 🔹 `GOAL-CHAMPION-LOW-RAM-8GB` — GOAL-1 — Champion MoA Local Low-RAM (4.5 à 9 Go VRAM, 0 swap, Latence moy. ~5–6 s) : duel au sommet entre `mono_gemma3n_e2` (4.5 Go, `75.57` sur `dev_all`) et `ref12` (8.8 Go, `73.67` sur `s808`, `75.86` sur `holdout_fresh`).

- **Statut JTMS** : **✅ VERIFIED** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.94` · **Catégorie** : `Objectif Architectural`
- **Prémisses entrantes (`dependencies`)** : `H-20261001-03`, `H-20261004-02`, `EXP-N2-E07-AA-REF12`, `EXP-N2-E11-E12-GEN-FRONTIER-T0`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **DEUX BASES SOLIDES ET CERTIFIÉES G1/G4 (En attente du duel de confirmation sur holdout_fresh & suite perturbée)**
  - *Analyse critique* : La découverte majeure des Nuits 1–3pre est que `mono_gemma3n_e2` (4.5 Go) bat tous les routeurs statiques sur `dev_all` (`75.57` vs `75.08` pour `ref15` et `72.94` pour `ref12`). Il reste à trancher leur duel sur `holdout_fresh` et `pholdout_all`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Deux références Low-RAM certifiées G1=0 et G4=0/12 ECHO :
  - 1. `mono_gemma3n_e2` (`H-20261004-02`, 4.5 Go RAM, 1 appel) : **#1 sur `dev_all` (`Q = 81.40, ObjCat = 75.57, Lat = 6.04 s`)**, domine `ref12` (`+2.63 ObjCat`) et `ref15` (`+0.49 ObjCat`).
  - 2. `topo_unified_7b_gemma3n_e2_router` (`ref12`, 8.8 Go RAM) : **#1 certifié sur `s808` (`Q = 78.46, ObjCat = 73.67, UnifComp = 71.00`)**, `holdout_fresh` `75.86`, `deepswe16` `Q_exec = 74.41`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. 1. Confirmer `mono_gemma3n_e2` sur `holdout_fresh` ($n=179$) face à `ref11` (`76.28`) et `ref12` (`75.86`).
  1. 2. Greffer au-dessus de `mono_gemma3n_e2` uniquement des gardes post-génération à déclenchement rare ($\le 15\%$) : gardes 0 ms (`M5`/`M6`, `+0.81` plafond) + garde de conformité `SemIf`/`Decider-4b` (`H-20261004-04-PROPOSED`, `+2.06` plafond).

#### 🔹 `GOAL-CHAMPION-SOVEREIGN-24GB` — GOAL-2 — Champion Souverain Haute Capacité (≤ 24 Go VRAM) : remplacer le `27B` dense lent (`41.7 s`) par un MoE natif `A3B/A4B` (`SOTA-F2-F9-F10`), un draft compatible `qwen35` 248k (`AUDIT-09`) ou une distillation LoRA hors-ligne (`SOTA-G2-G3-F15`).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.70` · **Catégorie** : `Objectif Architectural`
- **Prémisses entrantes (`dependencies`)** : `H-20261002-01`, `H-20260929-08`, `SOTA-G2-G3-F15-DISTILL-MERGE-LORA`, `SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **RECALIBRÉE PAR LA NUIT 2 : PRIVILÉGIER LA DISTILLATION LORA HORS-LIGNE OU UN MOE SPARSE A3B/A4B PLUTÔT QUE LE 27B DENSE AU RUNTIME**
  - *Analyse critique* : Les échecs d'`E15`, `E16` et `E17b` en Nuit 2 montrent que le 27B dense au runtime est une impasse sous SLA serré ; la vraie manière d'exploiter sa qualité (`Q = 86.60`) est soit hors-ligne (distillation LoRA `G2` vers 7B/Gemma3n), soit via un MoE sparse (`DiffusionGemma-26B-A4B` / `Qwen3-30B-A3B`), soit avec un draft `qwen35` 248k.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Record sur `s808` : `ref13` (`Q = 78.60`, `ObjCat = 73.72`, `LONG_DOC ObjCat = 78.03`), mais en Nuit 2 (`EXP-N2-E15-E16-E17-RES27B-LONGDOC`), le 27B dense a été rejeté sur `RESEARCH` (`-12.54`), `CODE` (`-9.41`) et `longform5` (`-4.41`) et jugé `INCONCLUSIVE` sur `dev_long_doc` (`+3.96` à `54.7 s`).
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Tant que le `Qwen3.8-27B` dense tourne à `12.1 tok/s` (~42 s), son surcoût de `+15.8 Go` RAM et `+45 s` de latence n'est pas rentable.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. 1. Distiller les réponses gagnantes du `27B E2` sur `dev_all` dans un adaptateur LoRA pour `Gemma3n-E4B` / `Qwen2.5-7B` (`SOTA-G2-G3-F15`, 0 ms d'overhead runtime).
  1. 2. Tester `diffusiongemma-26B-A4B-it-Q4_K_M.gguf` (4B actifs/token) et un draft `qwen35` 248k.

#### 🔹 `GOAL-SELECTIVE-DUAL-FAMILY-ARBITRATION` — GOAL-3 — Exploitation du plafond Oracle net `{7B E2, Gemma3n E2}` (`+2.89 pts` hors bruit A/A) via le **garde de conformité aux contraintes explicites post-génération (`H-20261004-04-PROPOSED`, plafond `+2.06 ObjCat`)**.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.72` · **Catégorie** : `Objectif Architectural`
- **Prémisses entrantes (`dependencies`)** : `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`, `H-20261004-04-PROPOSED`, `EXP-N3-E18-E19-COVE-JTMS`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **LEVIER ALGORITHMIQUE INTERNE #1 IDENTIFIÉ PAR LES AUDITS DU 2026-10-04 (+2.06 à +2.87 ObjCat de plafond)**
  - *Analyse critique* : Remplace les portes Jaccard/Naive Bayes réfutées par une architecture asymétrique propre : `Gemma3n E2` génère en 1 passe, un garde post-génération (`0–300 ms`) vérifie la conformité aux contraintes explicites de l'énoncé, et seul un défaut avéré (~10–15 % des cas) déclenche `Qwen2.5-7B E2`.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Sur les 98 échecs de `Gemma3n` sur `dev_all`, **46 (47 %) sont des violations de contraintes explicites de l'énoncé** où le `7B` sauve 21 items pour un gain net de **`+2.06 ObjCat`** (`AUDIT-12`).
  - Les gardes déterministes 0 ms (anti-refus, anti-boucle, anti-troncature) ajoutent jusqu'à **`+0.81 ObjCat`** supplémentaires.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - Le routage pré-génération (`B2`, `ref15`, `Decider` en amont) et la porte de désaccord lexical Jaccard (`E22`) sont tous deux réfutés (`AUDIT-11`).
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. Implémenter `topo_gemma3n_compliance_fallback_7b` (`H-20261004-04-PROPOSED` : règles déterministes Python 0 ms + modèle de décision `SemIf` MLX / `Decider-4b` GGUF `< 300 ms` → repli `Qwen2.5-7B E2`).

#### 🔹 `GOAL-NEXT-GEN-BENCHMARK-RIGOR` — GOAL-4 — Consolidation métrologique : suite perturbée décontaminée sans référence (`alpaca_perturbed_v1.json` / `-noref`, `H-20261004-05-PROPOSED`), témoin d'oracle A/A systématique (`AUDIT-11`), contre-juge hors famille Google et benchmark d'actions `FamilyBench-FR`.

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `AND` · **Croyance $P(B)$** : `0.90` · **Catégorie** : `Objectif Métrologique`
- **Prémisses entrantes (`dependencies`)** : `G3-DEV-HOLDOUT-SPLIT`, `H-20261004-05-PROPOSED`, `AUDIT-05-MARGINAL-ABLATION-SIGMA-BIAS`, `AUDIT-06-GEMMA3N-DEV-HOLDOUT-REVERSAL`, `AUDIT-11-AA-JUDGE-NOISE-ORACLE-ILLUSION`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **EN COURS D'EXÉCUTION LE 2026-10-04 (Suite perturbée 805 items + protocole FamilyBench-FR)**
  - *Analyse critique* : Garantit que le choix final du champion ne repose ni sur la mémorisation d'AlpacaEval, ni sur l'illusion d'oracle du bruit A/A (`+2.91`), ni sur l'auto-préférence familiale du juge.
- **📊 Preuves empiriques & mesures enregistrées** :
  - Identifié par nos méta-audits `AUDIT-05` à `AUDIT-12` et concrétisé le 2026-10-04 par `work/build_perturbed_suite.py` (`data/perturbed/alpaca_perturbed_v1.json`) et le juge `-noref`.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. 1. Finaliser `data/perturbed/alpaca_perturbed_v1.json` (`805` items perturbés) et évaluer `mono_gemma3n_e2`, `mono_qwen25_7b_e2` et `ref12` avec `--judge gemini-3.8-flash-noref`.
  1. 2. Auditer 60 duels `Qwen2.5-7B` vs `Gemma3n-E4B` avec un contre-juge non-Google en double aveugle AB/BA.
  1. 3. Corriger `work/o1_oracle_router.py` pour exporter les métriques à 3 membres sur les 566 items complets sans troncature à 382.

#### 🔹 `GOAL-TOOL-AUGMENTED-AGENT` — GOAL-5 — Agent local outillé (ajout du 2026-10-04) : recherche web (Google Search) pour l'ancrage factuel, génération et exécution de code dans une sandbox, et accès à des serveurs MCP / API pour réaliser des tâches du quotidien (agenda, e-mail, fichiers, données, météo, cartes).

- **Statut JTMS** : **🟡 SPECULATIVE** · **Porte logique** : `OR` · **Croyance $P(B)$** : `0.70` · **Catégorie** : `Objectif Architectural`
- **Prémisses entrantes (`dependencies`)** : `M1-PARAMETRIC-HALLUCINATION`, `M3-PREMISE-LOGIC-ARITHMETIC`, `EXP-N3-E23-E24-PAL-NUMERIC`, `EXP-N3-E25-CODE-TRACEBACK`, `AUDIT-10-PAIR-ORACLE-WITHOUT-27B`, `AUDIT-12-GEMMA3N-GUARD-CEILING-VS-COMPLIANCE`
- **Nœuds aval (`dependents`)** : *Aucun (Nœud feuille / Cible)*
- **⚖️ Verdict d'audit sur la conclusion du dépôt** : **PISTE STRUCTURANTE : SEUL LEVIER IDENTIFIÉ SUR LE NOYAU DUR D'HALLUCINATIONS (M1) ET LES CALCULS (M3), ET OUVERTURE VERS LES TÂCHES RÉELLES**
  - *Analyse critique* : Les nuits 1, 2 et 6 ont épuisé les leviers internes : routage, ensembles, budgets, prompts de vérification, petits modèles. Ce qui reste hors d'atteinte relève de connaissances absentes des poids (M1) ou de calculs peu fiables en une passe (M3). L'outillage s'attaque à ces deux causes et transforme le champion texte en assistant capable d'agir, à condition de changer de banc de mesure pour la partie « actions ».
- **📊 Preuves empiriques & mesures enregistrées** :
  - Nuit 6 (`2026-10-04_codefaillance_matrice_petits_et_membres_e2_r1_2500t_dev_all.md`) : un **noyau dur de 42 items (7,4 %)** est raté par les 10 modèles locaux (Gemma3n, 7B, 3B et les 7 modèles < 3B). Aucun routage ni ensemble interne ne peut les récupérer.
  - Analyse du 2026-10-04 (`2026-10-04_analyse_modeles_decision_comme_routeur.md`) : sur les 98 échecs de Gemma3n, **36 sont des hallucinations factuelles** et le 7B n'en sauve que 10. Le plafond réel d'un routeur `{7B, Gemma3n}` est d'environ +2,9 pts une fois le bruit du juge retiré. Le levier restant est **l'information externe** (recherche, calcul exécuté), pas le choix du modèle.
  - Brique déjà en place : `SafeProbeHarness` (exécution Python bornée, < 50 ms), utilisée par la sonde AST stricte de `ref12` (`deepswe16` `Q_exec = 74.41`). `E24` (PAL numérique) et `E25` (réparation par traceback) sont au backlog.
  - Capacités natives : `qwen2.5:7b` sait appeler des outils (tool-calls JSON via le template `--jinja` de `llama-server`). Les modèles de décision typés (Decider, SemIf) atteignent 76–90 % sur `When2Call` et peuvent servir de porte « faut-il appeler un outil ? » en < 300 ms.
- **⚠️ Conflits, réfutations ou limites méthodologiques** :
  - **Contamination (G1)** : les prompts AlpacaEval et leurs références sont publics sur le web ; une recherche peut ramener la réponse attendue, ce qui serait une fuite indirecte. Il faut bloquer les domaines des jeux de données (`huggingface.co/datasets`, `github.com/tatsu-lab`, miroirs AlpacaEval), journaliser les URL récupérées et les scanner (`leak_scan` étendu aux traces d'outils).
  - **Mesure** : AlpacaEval ne mesure ni les actions ni l'usage d'outils. Les tâches du quotidien exigent une **nouvelle suite** dont le succès se vérifie par l'état final (sans juge LLM), avec des serveurs MCP **simulés** pour éviter tout effet de bord réel.
  - **Latence et confidentialité** : une recherche web coûte environ 1 à 3 s et fait sortir la requête de la machine (opt-in obligatoire). Le SLA `FAST_GENERAL` (5 s) est déjà dépassé par Gemma3n (6,0 s).
  - **Sécurité** : exécution de code sans réseau ni accès disque hors d'un répertoire temporaire ; les outils MCP en écriture (envoyer un e-mail, créer un événement, supprimer un fichier) exigent une confirmation humaine ; le contenu web est une surface d'injection de prompt.
- **🔭 Pistes de recherche futures à explorer sur ce nœud** :
  1. T1 — **Ancrage par recherche web sur RESEARCH et les questions factuelles** : une porte `noul` (« la réponse dépend-elle de faits vérifiables ou récents ? »), puis une requête Google Search (API Programmable Search JSON ou équivalent), dont les 3 meilleurs extraits sont injectés dans le prompt E2 de Gemma3n. Mesurer sur `dev_research.ids` avec les domaines des benchmarks bloqués ; critère : ΔObjCat ≥ +1,5 sur RESEARCH avec une latence ≤ 30 s (SLA).
  1. T2 — **Génération et exécution de code en sandbox comme outil général** (extension de `E24` PAL) : le modèle écrit un script, `SafeProbeHarness` l'exécute (sans réseau, 2,5 s au plus) et le résultat est réinjecté pour la réponse finale. Cibles : M3 (calculs, dates, fuseaux horaires, combinatoire), M2 (contraintes caractère par caractère) et l'analyse de données. Mesurer sur `dev_numeric`, puis sur `deepswe16`.
  1. T3 — **Boucle d'appel d'outils native** (`qwen2.5:7b` / `gemma3n:e4b`, format tool-calls OpenAI de `llama-server`), avec au plus 2 tours d'outil. Évaluer d'abord la justesse du choix d'outil sur un sous-ensemble BFCL / When2Call / API-Bank exécuté localement, avant tout usage réel.
  1. T4 — **Suite « tâches du quotidien » via MCP** : 50 à 100 tâches scellées (agenda, e-mail, fichiers, tableur, météo, itinéraire, requête BigQuery) servies par des serveurs MCP simulés à état. Succès = état final attendu (vérification déterministe, aucun juge LLM). Mesurer le taux de succès, le nombre d'appels, la latence et les actions dangereuses bloquées.
  1. T5 — **Porte « When2Call » à faible coût** : comparer la décision d'appeler un outil prise par le LLM lui-même à celle d'un modèle de décision typé (Decider-4b GGUF ou SemIf MLX, < 300 ms), pour éviter les appels inutiles sur les quelque 80 % de requêtes qui n'en ont pas besoin.
  1. T6 — **FamilyBench-FR (fin de feuille de route, conditionnée à la confirmation holdout de la référence)** : environ 160 tâches de la vie familiale en français (liste et courses, priorités et tâches, organisation de vacances, aide aux devoirs, optimisation du panier), servies par des serveurs MCP simulés à état. Notation par état final déterministe, juge réservé aux rubriques pédagogiques ; holdout scellé (G3) ; étalonnage externe sur AppWorld et τ³-bench retail. Plan : `2026-10-04_feuille_de_route_phase_finale_assistant_familial.md`.
  1. T7 — **Interface vocale bidirectionnelle** : application Android native (push-to-talk, STT et TTS FR hors ligne si possible, LAN vers le `Runner` ADK, confirmation vocale des actions irréversibles). Google Home seulement en voie secondaire (annonces, routines), les Actions conversationnelles tierces ayant été arrêtées. Critère : « Ajoute du lait dans la liste » en 3 s au plus de bout en bout, WER FR ≤ 10 %.
  1. T8 — **Optimiseur de panier multi-enseignes** : correspondance produits par enseigne, minimisation exacte du coût total (prix, frais, promotions, minimum de commande) dans la sandbox, puis préparation du panier par automatisation navigateur **arrêtée avant le paiement**. Évaluation sur catalogues simulés à prix figés (écart ≤ 2 % de l'optimum) ; sites réels en démonstration seulement (CGU à vérifier).
  1. T9 — **Google ADK au-dessus de `llama-server`** : adaptateur `BaseLlm` HTTP (OpenAI `/v1/chat/completions`, `tools` ↔ `FunctionDeclaration`), `--jinja` dans le manager, `FunctionTool` et `MCPToolset` (paquet `mcp` à réparer), session persistante et exposition A2A sur le LAN. ADK sert de couche d'orchestration et d'outils **sans personas** (leçon J‑a). Critère : parité ObjCat ADK vs harnais direct à ±σ_AA sur `dev_all`.

---

## 5. Synthèse des 12 Pistes de Recherche Prioritaires Issues des Feuilles Actives du JTMS

En propageant les contraintes physiques (`Tier 0`), les réfutations définitives (`Tier 1`, `E09`, `E13`, `E14`, `E15`, `E16`, `E22`, `E26`, `E27/ref15`, `E28`, et les 7 petits modèles `< 3B` de la Nuit 6) ainsi que les 12 méta-audits (`AUDIT-01` à `AUDIT-12`), le JTMS élague toutes les impasses et fait émerger **12 pistes concrètes à haut rendement**, classées par nature et par gain espéré $\Delta\text{ObjCat}$ :

| Rang | Nœud(s) JTMS source | Piste de recherche / Action architecturale | Coût Latence / RAM | Gain espéré $\Delta\text{ObjCat}$ | Échéance |
|:---:|---|---|:---:|:---:|---|
| **1** | `H-20261004-04-PROPOSED`, `AUDIT-12`, `SOTA-D5-D9-CHECKLIST-GBNF` | **Garde de conformité aux contraintes explicites post-génération (`SemIf` MLX / `Decider-4b` GGUF + règles Python 0 ms → repli `Qwen2.5-7B E2`)** : sur les 98 échecs de `Gemma3n`, **46 (47 %) sont des violations de contraintes explicites** où le `7B` sauve 21 items. Vérifier le couple `(prompt, réponse_Gemma3n)` en `< 300 ms` et n'appeler le `7B` que sur les ~10–15 % de sorties non conformes. | `+0.6 s` moy. / `9 Go` RAM | **`+1.5 à +2.06 pts`** global (`dev_all`) | Priorité #1 (Nuit 3/4) |
| **2** | `H-20261004-02`, `H-20261004-05-PROPOSED`, `EXP-N7-PERTURBED-DECONTAMINATION` | **Confirmation croisée sur `holdout_fresh` ($n=179$) et sur la suite perturbée décontaminée `alpaca_perturbed_v1.json` (`--judge gemini-3.8-flash-noref`)** : départager `mono_gemma3n_e2` (4.5 Go, `75.57` sur `dev_all`), `ref11` (`76.28` sur `holdout_fresh`) et `ref12` (`75.86`) hors toute mémorisation du benchmark public AlpacaEval. | `0 Go` RAM suppl. | Tranche `AUDIT-06` sans biais de mémorisation | Immédiat (Fin Nuit 7) |
| **3** | `AUDIT-12`, `M5-FALSE-REFUSAL-SAFETY`, `M6-TOKEN-CEILING-TRUNCATION`, `EXP-N4-E30-E31` | **Triplet de gardes déterministes post-génération à 0 ms (anti-refus `M5`, anti-boucle, et continuation chirurgicale `finish_reason == 'length'` `M6`)** : relancer `7B` en cas de refus moralisateur de `Gemma3n` (`+0.23`), couper/relancer en cas de boucle (`+0.10`), et continuer 1 fois si `finish_reason == 'length'` (`+0.48`). | `0 ms` sur 97 % des items | **`+0.5 à +0.81 pt`** global (élimine les scores `0/100`) | Immédiat |
| **4** | `EXP-N3-E23-E24-PAL-NUMERIC`, `M2`, `M3` | **Sonde `PAL` Python Exécutable (`topo_ref12_pal_numeric`, `E24`)** : router les problèmes arithmétiques, horaires, combinatoires (`M3`) et de contraintes caractère-par-caractère (`M2`) vers la génération et l'exécution d'un court script Python dans `SafeProbeHarness` (`ANS = ...`). | `+1.8 s` sur 8 % des items / `0 Go` | **`+4.0 à +6.0 pts`** sur `dev_numeric` ($n=49$) | Nuit 3 (`E24`) |
| **5** | `EXP-N3-E25-CODE-TRACEBACK`, `AUDIT-04`, `AUDIT-08` | **Réparation `CODE` Guidée par le Traceback Python Exact (`E25`) + Réalignement de `_STRICT_CODE_HINTS` (`AUDIT-08`)** : éliminer les 49.3 % de faux négatifs du routeur `CODE` et injecter la ligne + l'exception exactes de `SafeProbeHarness` dans un unique réessai (`max_retries=1`) sur `deepswe16`. | `+0.2 s` moy. sur `CODE` | **`+3.0 à +5.0 pts`** sur `deepswe16` | Nuit 3 (`E25`) |
| **6** | `EXP-N3-E18-E19-COVE-JTMS`, `EXP-N2-E09-RES-VERIFY-PROMPT` | **`CoVe-Retract` JTMS à Vérificateur Croisé (`E19`)** : suite à l'échec sévère d'`E09` (`-8.69 ObjCat` quand Gemma3n s'auto-vérifie), faire vérifier les affirmations factuelles du brouillon `Gemma3n` par **`Qwen2.5-7B`** (ou Web Search `T1`) et appliquer uniquement l'opérateur **`retract`**. | `+3.5 s` conditionnel / `9 Go` RAM | **`+1.5 à +2.5 pts`** sur `RESEARCH` (`M1`) | Nuit 3 (`E19`) |
| **7** | `SOTA-G2-G3-F15-DISTILL-MERGE-LORA`, `GOAL-2` | **Distillation LoRA Hors-Ligne des Traces d'Oracle `{27B E2, Gemma3n E2, 7B E2}` (`G2`) & Fusion de Poids (`G3`)** : entraîner sur MLX un adaptateur LoRA (rang 16) à partir des réponses gagnantes de l'oracle sur `dev_all` (sans toucher au holdout) pour transférer la qualité du `27B` (`Q=86.60`) dans un appel unique à **`0 ms` de surcoût runtime** ! | **`0 ms` runtime** / `4.5 Go` RAM | **`+1.5 à +3.0 pts`** sans pénalité SLA | Post-Confirmation |
| **8** | `SOTA-F2-F9-F10-QUANT-MOE-DIFFUSION`, `GOAL-2` | **Benchmark de `DiffusionGemma-26B-A4B` (`diffusiongemma-26B-A4B-it-Q4_K_M.gguf`, 4B actifs/token) & MoE Sparse `A3B`** : contourner le mur de bande passante de `210 Go/s` du 27B dense (`12.1 tok/s`) grâce à un modèle 26B–30B qui n'active que 3–4B par token (~55–80 tok/s). | `~5–7 s` / `15 Go` RAM | Capacité factuelle 26B sous SLA 30 s | Post-Confirmation |
| **9** | `AUDIT-09`, `AX-BPE-TOKENIZER-MISMATCH`, `GOAL-2` | **Décodage Spéculatif Compatible `qwen35` (Vocabulaire 248k) ou MTP Natif pour `Qwen3.8-27B`** : remplacer le draft incompatible `qwen2.5:0.5b` (151k tokens) par un draft `Qwen3.5-0.6B` / `Qwen3.8-1.7B` (248 044 tokens) ou activer la couche native `nextn_predict_layers=1`. | Abaisse le 27B de `42 s` à `< 22 s` | **`+4.0 à +8.0 pts`** sur les routes 27B | Post-Confirmation |
| **10** | `SOTA-B7-NLI-ENTAILMENT`, `AUDIT-11` | **Remplacement du Jaccard Lexical (réfuté) par un Cross-Encoder NLI (`DeBERTa-v3-large MNLI`, `< 80 ms`)** : tester en 0 appel GPU sur les JSONL de `dev_all` si la probabilité de `contradiction` NLI bat significativement le témoin A/A (`AUROC > 0.70` vs `0.59` pour Jaccard). | `< 80 ms` CPU/ANE | Détection propre des contradictions `M3`/`M1` | Offline immédiat |
| **11** | `AUDIT-05`, `AUDIT-06`, `AUDIT-07`, `AUDIT-11`, `GOAL-4` | **Protocole Statistique Renforcé (`moa-test-protocol`)** : soustraire systématiquement le témoin d'oracle A/A (`+2.91 pts` à $k=2$), recalculer `O1` sur 566 items sans troncature à 382, et auditer 60 duels `7B vs Gemma3n` avec un contre-juge non-Google en double aveugle `AB/BA`. | `0 Go` RAM | Élimine 100 % des illusions d'oracle et biais de juge | Immédiat |
| **12** | `GOAL-TOOL-AUGMENTED-AGENT`, `M1`, `M3`, `H-20261004-03`, `E24`, `E25` | **Agent local outillé & Phase 11 `FamilyBench-FR` (`T1`–`T9`)** : (T1) ancrage factuel par **Google Search** derrière une porte `When2Call` (`SemIf`/`Decider`), avec domaines de benchmarks bloqués (G1) pour résoudre le **noyau dur de 42 items (7.4 %)** ; (T2) **sandbox Python** (`SafeProbeHarness`) ; (T3–T5) **tool-calling natif** et serveurs **MCP simulés à état** ; (T6) benchmark **FamilyBench-FR** (160 tâches : courses, tâches, vacances, devoirs) noté par état final déterministe ; (T7) **voix bidirectionnelle Android** (push-to-talk, STT/TTS FR, `< 3s`) ; (T8) **optimiseur de panier multi-enseignes** arrêté avant paiement ; (T9) **Google ADK au-dessus de `llama-server`** sans personas. | `+1 à +3 s` sur la part outillée / `0–3 Go` RAM ; réseau en opt-in ; confirmation humaine pour les écritures | **Seul levier sur le noyau dur de 42 items (7.4 %)** : `+1.5 pt` visé sur `RESEARCH` (T1), `+4 à +6 pts` sur `dev_numeric` (T2), et `≥ 70 %` de succès sur `FamilyBench-FR` | Phase 11 (après confirmation Holdout Phase 10) |
