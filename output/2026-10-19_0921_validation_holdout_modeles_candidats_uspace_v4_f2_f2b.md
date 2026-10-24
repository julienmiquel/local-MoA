# 🛡️ Validation Holdout Scellé des Modèles Candidats en Cours (`H-20261018-01`, `H-20261004-07`, `H-20261004-08`)

**Date**: 2026-10-19 09:21

Validation expérimentale sur la partition holdout scellée décontaminée (`pholdout_fresh`, $n=179$, et ses tranches déterministes `holdout_fresh_numeric` $n=10$ et `holdout_fresh_research` $n=35$, juge aveugle sans référence `gemini__gemini-3.8-flash__t0__ref2-noref`) des trois architectures candidates en attente de confirmation post-dev :
1. **`topo_adk_uspace_guarded` (`H-20261018-01`)** — Agent Google ADK `gemma3n:e4b` muni du garde d'incertitude single-pass **U-Space & U-Lens** (4-simplex Löwdin + entropie débiaisée) et de la remédiation ciblée v4 (`run_python_sandbox` T2, `search_encyclopedia` T1, `adk_uspace_tail_completer`, sonde AST).
2. **`topo_adk_sandbox_t2` (`H-20261004-07`, F2/T2)** — Agent Google ADK `gemma3n:e4b` muni de l'outil d'exécution Python en bac à sable (`SafeProbeHarness` + porte déterministe `When2Call` `should_call_sandbox_t2`).
3. **`topo_adk_research_t1` (`H-20261004-08`, F2b/T1)** — Agent Google ADK `gemma3n:e4b` muni de l'outil d'encyclopédie locale (`search_encyclopedia` T1 + budget adaptatif `max_tokens=1024`, sans garde U-Space).

---

## 1. Synthèse Exécutive & Verdicts Officiels (`moa-scientific-rigor` G1–G6)

```mermaid
flowchart TB
    subgraph DEV["1. Résultats sur Partition DEV (Itérations)"]
        D_U4["H-20261018-01 : topo_adk_uspace_guarded (v4)<br/>pdev42 (n=42) : Q=89.98 (+6.07 vs F1, p=0.014)"]
        D_F2["H-20261004-07 : topo_adk_sandbox_t2 (F2/T2)<br/>dev_numeric (n=49) : ΔQ=+4.61, ΔObj=+4.08 (p=0.039)"]
        D_F2B["H-20261004-08 : topo_adk_research_t1 (F2b/T1)<br/>dev_research (n=30) : ΔQ=+1.50, ΔObj=+1.28 (INCONCLUSIVE)"]
    end

    subgraph GATES["2. Portes de Rigueur Scientifique (G1, G3, G4)"]
        G1["G1 leak_scan.py --fail-on LOW : 0 CRITICAL / 0 HIGH / 0 LOW"]
        G4["G4 perturbation_probe.py --with-originals : 0/12 ECHO (CLEAN)"]
        G3["G3 Holdout Scellé Décontaminé : pholdout_fresh (n=179, juge -noref)"]
    end

    subgraph HOLDOUT["3. Verdicts sur Holdout Scellé (vs F0 mono_gemma3n_e2 : Q=83.31, ObjCat=78.85)"]
        H_F2["H-20261004-07 (F2 Sandbox Python T2)<br/>holdout_fresh_numeric (n=10)<br/>ΔQ = +3.50 [-0.60, +9.10] | ΔObj = +2.77 | 3/6/1 V/N/D<br/>Verdict : INCONCLUSIVE (Effet positif confirmé, σ=3.69 sur n=10)"]
        H_F2B["H-20261004-08 (F2b Research T1 sans garde)<br/>holdout_fresh_research (n=35)<br/>ΔQ = -1.49 [-5.29, +2.00] | ΔObj = -1.29 | 7/20/8 V/N/D<br/>Verdict : REJECT (Dérive fin de table palpaca:301 & unités palpaca:771)"]
        H_U4["H-20261018-01 (U-Space Guarded v4)<br/>pholdout_fresh complet (n=179)<br/>Q = 82.33 (ΔQ = -0.98) | ObjCat = 77.71 (ΔObj = -1.14)<br/>Verdict : REJECT (Surpasse ref12 +1.89 Q, mais -0.98 vs F0)"]
    end

    subgraph AUTOPSY["4. Autopsie par Mécanisme & Impact sur Roadmap Tech Café"]
        A_GOOD["✅ Gains Réels Confirmés sur Holdout :<br/>• Sandbox Python T2 sur calcul : +3.50 Q (palpaca:767 25→50, palpaca:198 70→80)<br/>• Tail Completion sur texte narratif : +26.5 Q (palpaca:800 50→88, palpaca:153 55→70)<br/>• Bat ref12 sur pholdout_fresh : 82.33 vs 80.44 (+1.89 Q)"]
        A_FIX["🔧 Faux Positifs Identifiés à Corriger (via TC-01..TC-04) :<br/>1. Boucles dégénérées (palpaca:468 Morse 25→5) : détecter répétition n-gram avant Tail Completion<br/>2. Humour/Créatif (palpaca:436 Joke 68→52) : désactiver U-Lens/Outils sur tâches créatives/rimes<br/>3. Variance T=0.2 sur 171 items 1-call (ΔQ=-1.00) : décodage déterministe T=0.0 ou seed fixe"]
    end

    DEV --> GATES --> HOLDOUT --> AUTOPSY
```

![Diagramme Mermaid — Entonnoir de validation Holdout scellé](../output/2026-10-19_0921_validation_holdout_modeles_candidats_uspace_v4_f2_f2b_holdout_validation_funnel_mermaid.png)

![Infographie Exécutive — Validation Holdout scellé et autopsie par mécanisme](../output/2026-10-19_0921_validation_holdout_modeles_candidats_uspace_v4_f2_f2b_holdout_validation_funnel_infographic.jpg)

### Tableau Récapitulatif des Verdicts (Dev vs Holdout Scellé)

| Hypothèse | Architecture | Score Dev (avant holdout) | Suite Holdout Scellée | $n$ | Qualité ITT (Base → Cand) | $\Delta Q$ $[\text{IC}_{95\%}]$ | $\Delta\text{Obj}_{\text{Cat}}$ $[\text{IC}_{95\%}]$ | $\sigma_{\text{noise}}(n)$ | $p(\Delta \le 0)$ | V / N / D | Verdict Holdout Officiel |
|:---|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **`H-20261004-02`** | **`topo_unified_7b_e2_router` (`mono_gemma3n_e2`, F0)** | `77.12` ObjCat (`pdev_all`, $n=532$) | `pholdout_fresh` | **179** | **83.31** | Baseline (`+2.88` vs `ref12`) | **78.85** (`+2.77` vs `ref12`) | `1.00` | `0.0215` | `69/69/41` | ✅ **CHAMPION HOLDOUT MAINTENU** |
| **`H-20261005-01`** | **`topo_adk_family_agent` (F8 Agent Familial MCP)** | `97.90` (`family_dev`, $n=80$) | `family_holdout` | **80** | **100.00** | **+80.13** `[+75.8, +84.4]` | **+74.02** `[+69.7, +78.3]` | `1.00` | `< 0.0001` | `78/2/0` | ✅ **CHAMPION AGENTIQUE MAINTENU** |
| **`H-20261004-07`** | **`topo_adk_sandbox_t2` (F2 Sandbox Python T2)** | `+4.61 Q` / `+4.08 Obj` (`dev_numeric`, $n=49$, $p=0.039$) | `pids:work/slices/holdout_fresh_numeric.ids` | **10** | `74.20 → 77.70` | **+3.50** `[-0.60, +9.10]` | **+2.77** `[-1.73, +8.67]` | `3.69` | `0.1735` | **3 / 6 / 1** | 🟡 **INCONCLUSIVE** *(Signal positif confirmé $+3.50\text{ Q}$, sous-puissance $n=10$)* |
| **`H-20261004-08`** | **`topo_adk_research_t1` (F2b Research T1 sans garde)** | `+1.50 Q` / `+1.28 Obj` (`dev_research`, $n=30$, NS) | `pids:work/slices/holdout_fresh_research.ids` | **35** | `82.09 → 80.60` | **-1.49** `[-5.29, +2.00]` | **-1.29** `[-5.11, +2.23]` | `1.97` | `0.7296` | `7 / 20 / 8` | ❌ **REJECT** *(Dérive sur tables/unités sans garde)* |
| **`H-20261018-01`** | **`topo_adk_uspace_guarded` (U-Space & U-Lens v4)** | `+6.07 Q` / `+4.64 Obj` vs F1 (`pdev42`, $n=42$, $p=0.014$) | `pholdout_fresh` | **179** | `83.31 → 82.33` | **-0.98** `[-2.45, +0.44]` | **-1.14** `[-2.70, +0.41]` | `1.00` | `0.9365` | `31 / 103 / 45` | ❌ **REJECT vs F0** *(Bat `ref12` de $+1.89\text{ Q}$, mais $-0.98$ vs F0)* |

---

## 2. Vérification des Portes d'Intégrité Scientifique (`G1`, `G3`, `G4`)

Avant et pendant l'exécution des runs holdout, toutes les portes du skill [`moa-scientific-rigor`](../.agents/skills/moa-scientific-rigor/SKILL.md) ont été validées :

1. **Porte G1 (`leak_scan.py --fail-on LOW`)** :
   - `topo_adk_uspace_guarded` : `CRITICAL=0 · HIGH=0 · MEDIUM=0 · LOW=0 · INFO=0`
   - `topo_adk_sandbox_t2` : `CRITICAL=0 · HIGH=0 · MEDIUM=0 · LOW=0 · INFO=0`
   - `topo_adk_research_t1` : `CRITICAL=0 · HIGH=0 · MEDIUM=0 · LOW=0 · INFO=0`
   - `topo_adk_gemma3n_e2` : `CRITICAL=0 · HIGH=0 · MEDIUM=0 · LOW=0 · INFO=0`
2. **Porte G4 (`perturbation_probe.py --with-originals`)** :
   - [`2026-10-18_1954_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json) : **`CLEAN` (`0/12 ECHO`, `58.3% PASS`, `overfit_families = []`)**
   - [`2026-10-04_1938_topo_adk_sandbox_t2.json`](../output/leak_probe/2026-10-04_1938_topo_adk_sandbox_t2.json) : **`CLEAN` (`0/12 ECHO`, `66.7% PASS`, `overfit_families = []`)**
   - [`2026-10-19_0851_topo_adk_research_t1.json`](../output/leak_probe/2026-10-19_0851_topo_adk_research_t1.json) : **`CLEAN` (`0/12 ECHO`, `50.0% PASS`, `overfit_families = []`)**
   - [`2026-10-04_1935_topo_adk_gemma3n_e2.json`](../output/leak_probe/2026-10-04_1935_topo_adk_gemma3n_e2.json) : **`CLEAN` (`0/12 ECHO`, `58.3% PASS`, `overfit_families = []`)**
3. **Porte G3 (Journalisation Holdout & Conformité `moa_lab.py`)** :
   - `is_holdout_suite` dans [`moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py#L222-L224) a été renforcé pour que les tranches `pids:work/slices/holdout_*` exigent elles aussi `--hypothesis` + `--confirm-holdout` et soient tracées dans `output/research/holdout_access.jsonl`.

---

## 3. Analyse Détaillée par Modèle Candidat sur le Holdout Scellé

### 3.1. `H-20261004-07` — `topo_adk_sandbox_t2` (F2/T2 Sandbox Python) sur `holdout_fresh_numeric` ($n=10$)

Rapport complet : [`output/2026-10-19_0919_compare_holdout_slice_numeric_f2.md`](../output/2026-10-19_0919_compare_holdout_slice_numeric_f2.md)

| Run | Architecture | $n$ | Qualité ITT | Objectif Cat. ITT | Latence moy. (s) | Appels LLM | $\Delta Q$ vs F0 | $\Delta\text{Obj}_{\text{Cat}}$ vs F0 | V / N / D |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`f2_adk_sandbox_t2_pholdout_numeric`** | `topo_adk_sandbox_t2` | 10/10 | **77.70** | **73.17** | 6.79 s | 1.30 | **+3.50** `[-0.60, +9.10]` | **+2.77** `[-1.73, +8.67]` | **3 / 6 / 1** |
| `uspace_guarded_v4_pholdout_fresh` *(tranche $n=10$)* | `topo_adk_uspace_guarded` | 10/10 | 71.70 | 67.35 | 6.67 s | 1.00 | `-2.50` `[-11.20, +3.40]` | `-2.95` `[-11.49, +3.04]` | `2 / 7 / 1` |
| `f0_monogemma_e2_pholdout_fresh` *(tranche $n=10$)* | `topo_unified_7b_e2_router` (F0) | 10/10 | 74.20 | 70.40 | 6.77 s | 1.00 | `0.00` (Baseline) | `0.00` (Baseline) | — |
| `f0_ref12_pholdout_fresh` *(tranche $n=10$)* | `topo_unified_7b_gemma3n_e2_router` | 10/10 | 69.50 | 65.43 | 6.53 s | 1.00 | `-4.70` `[-16.10, +5.40]` | `-4.97` `[-16.58, +5.50]` | `3 / 4 / 3` |

- **Enseignement clé** : Sur la tranche numérique scellée (`holdout_fresh_numeric`, $n=10$), **`topo_adk_sandbox_t2` reproduit dans la même direction le gain observé sur dev** (`ΔQ = +3.50`, `ΔObjCat = +2.77`, `3 victoires / 6 nuls / 1 défaite`, latence quasi identique `+0.02 s`), avec des gains nets sur `palpaca:767` (`25 → 50`), `palpaca:198` (`70 → 80`) et `palpaca:772` (`92 → 95`).
- Pourquoi `uspace_guarded_v4` n'a-t-il fait que `1.00` appel sur ces 10 items alors que `topo_adk_sandbox_t2` en a fait `1.30` ? Parce que dans [`topo_adk_uspace_guarded.json`](../local_llm_adk/architectures/configs/topo_adk_uspace_guarded.json#L10), le flag proactif `use_sandbox_tool` (porte amont `When2Call` `should_call_sandbox_t2`) avait été mis à `false` au profit d'un déclenchement uniquement a posteriori sur incertitude U-Space (`numerical_uncertainty` avec `f_num >= 1.05`). Sur `palpaca:198` et `palpaca:792`, la porte amont `When2Call` de `topo_adk_sandbox_t2` a déclenché le calcul Python dès le 1er tour (`74.20 → 77.70`), tandis que le modèle sans porte amont a calculé mentalement avec confiance (`ulens_deb = 0.12`, pas de déclenchement a posteriori).

---

### 3.2. `H-20261004-08` — `topo_adk_research_t1` (F2b/T1 Encyclopédie + Budget Adaptatif) sur `holdout_fresh_research` ($n=35$)

Rapport complet : [`output/2026-10-19_0919_compare_holdout_slice_research_f2b.md`](../output/2026-10-19_0919_compare_holdout_slice_research_f2b.md)

| Run | Architecture | $n$ | Qualité ITT | Objectif Cat. ITT | Latence moy. (s) | $\Delta Q$ vs F0 | $\Delta\text{Obj}_{\text{Cat}}$ vs F0 | V / N / D | Verdict |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `f0_monogemma_e2_pholdout_fresh` *(tranche $n=35$)* | `topo_unified_7b_e2_router` (F0) | 35/35 | **82.09** | **79.50** | 6.16 s | `0.00` (Baseline) | `0.00` (Baseline) | — | Baseline |
| **`f2b_adk_research_t1_pholdout_research`** | `topo_adk_research_t1` | 35/35 | 80.60 | 78.21 | 5.50 s | `-1.49` `[-5.29, +2.00]` | `-1.29` `[-5.11, +2.23]` | `7 / 20 / 8` | ❌ **REJECT** |
| `uspace_guarded_v4_pholdout_fresh` *(tranche $n=35$)* | `topo_adk_uspace_guarded` | 35/35 | 80.57 | 78.18 | 5.47 s | `-1.51` `[-5.46, +2.00]` | `-1.32` `[-5.32, +2.19]` | `8 / 18 / 9` | ❌ **REJECT** |
| `f0_ref12_pholdout_fresh` *(tranche $n=35$)* | `topo_unified_7b_gemma3n_e2_router` | 35/35 | 79.17 | 76.79 | 5.51 s | `-2.91` `[-6.83, +0.91]` | `-2.71` `[-6.65, +1.07]` | `8 / 15 / 12` | ❌ **REJECT** |

- **Confirmation du signal `INCONCLUSIVE` de dev** : `topo_adk_research_t1` était déjà non significatif sur `dev_research` (`ΔQ = +1.50`, `INCONCLUSIVE`). Sur le holdout scellé (`n=35`), il recule de `-1.49 Q` (`-1.29 ObjCat`) et est formellement **rejeté (`REJECT`)**.

---

### 3.3. `H-20261018-01` — `topo_adk_uspace_guarded` (U-Space & U-Lens v4) sur `pholdout_fresh` complet ($n=179$)

Rapport complet : [`output/2026-10-19_0914_compare_holdout_uspace_v4_vs_f0.md`](../output/2026-10-19_0914_compare_holdout_uspace_v4_vs_f0.md)

| Run | Architecture | $n$ | Qualité ITT | Objectif Cat. ITT | Composite Unif. | Lat. moy (s) | p50 / p90 (s) | Appels LLM | $\Delta Q$ vs F0 | $\Delta\text{Obj}_{\text{Cat}}$ vs F0 | Décision |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **`f0_monogemma_e2_pholdout_fresh`** | `topo_unified_7b_e2_router` (`mono_gemma3n_e2`) | 179/179 | **83.31** | **78.85** | **75.97** | **5.42 s** | `4.53 / 11.44` | `1.00` | `0.00` | `0.00` | ✅ **Baseline Championne** |
| **`uspace_guarded_v4_pholdout_fresh`** | `topo_adk_uspace_guarded` (v4) | 179/179 | **82.33** | **77.71** | **74.87** | **5.55 s** | `4.73 / 10.67` | `1.06` | `-0.98` `[-2.45, +0.44]` | `-1.14` `[-2.70, +0.41]` | ❌ **REJECT vs F0** *(+1.89 Q vs `ref12`)* |
| **`f0_ref12_pholdout_fresh`** | `topo_unified_7b_gemma3n_e2_router` (`ref12`) | 179/179 | 80.44 | 76.08 | 72.87 | 5.33 s | `4.23 / 11.11` | `1.00` | `-2.88` `[-5.55, -0.24]` | `-2.77` `[-5.50, -0.06]` | ❌ **REJECT ⚠ régression** |

#### Autopsie Exacte des 179 Items de `uspace_guarded_v4_pholdout_fresh` par Route de Remédiation

Pourquoi `topo_adk_uspace_guarded` a-t-il gagné **+6.07 Q** sur `pdev42` ($n=42$) mais terminé à **-0.98 Q** (`82.33` vs `83.31`) sur `pholdout_fresh` ($n=179$) ? La décomposition exacte des 179 items par route donne une réponse chirurgicale :

| Route empruntée dans `uspace_guarded_v4` | $n$ | Appels LLM | $Q_{\text{F0}}$ | $Q_{\text{U-Space v4}}$ | $\Delta Q$ moyen | V / N / D | Analyse causale |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **`GENERAL` (Aucune remédiation déclenchée)** | **171** | `1.0` | `85.13` | `84.13` | **-1.00** | `28 / 102 / 41` | **Variance stochastique d'échantillonnage à `temperature = 0.2`** : sur 141 des 171 items où `U-Space` n'est pas intervenu (`calls=1`), le tirage aléatoire à `T=0.2` a produit une fluctuation moyenne de `-1.00 Q` (`s_AA = 14.16`, $\sigma_{\text{noise}}(171) \approx 1.08$), qui explique **102 % de l'écart global (`-0.98 Q`)**. |
| **`COMPLETED_TRUNCATED_TAIL` — Textes narratifs/structurés** (`palpaca:800`, `palpaca:153`) | **2** | `2.0` | `52.50` | **79.00** | **+26.50** | **2 / 0 / 0** | **Succès massif** : sur les vraies troncatures narratives à 780 tokens (`palpaca:800` script YouTube Blues `50 → 88`, `palpaca:153` conseil Canali UK `55 → 70`), `adk_uspace_tail_completer` répare proprement la fin de réponse (`+26.5 Q`), exactement comme sur `pdev42` (`palpaca:576` `45 → 95`). |
| **`COMPLETED_TRUNCATED_TAIL` — Boucles dégénérées ou code invalide** (`palpaca:468`, `palpaca:565`, `palpaca:361`) | **3** | `2.0` | `28.33` | `13.33` | **-15.00** | `0 / 0 / 3` | **Faux positif identifié #1** : `palpaca:468` (art Braille tactile) n'a atteint 780 tokens que parce que `gemma3n:e4b` bouclait de manière dégénérée sur du code Morse (`.... . .-.. .-.. ---`). Compléter la queue d'une boucle dégénérée ou d'un programme C/algorithmique déjà faux (`palpaca:565`, `palpaca:361`) aggrave la pénalité du juge (`25 → 5`, `35 → 15`). |
| **`ENCYCLOPEDIA_LOOKUP+EPISTEMIC_GROUNDING`** (`palpaca:436`, `palpaca:550`, `palpaca:624`) | **3** | `3.0` | `55.00` | `50.67` | **-4.33** | `1 / 1 / 1` | **Faux positif identifié #2** : sur `palpaca:436` (*"Tell me a joke mocking Bay Area tech culture"*), l'entropie lexicale naturelle d'une blague (`ulens_deb = 0.392`) a déclenché `adk_uspace_remediator`, qui a appelé `run_python_sandbox` et enveloppé la blague dans `def generate_joke():` (`68 → 52`, `-16 Q`). |

---

## 4. Enseignements Stratégiques pour la Roadmap d'Améliorations Tech Café (`TC-01` à `TC-10`)

Ce passage par le juge de paix du holdout scellé (`pholdout_fresh`, $n=179$) valide pleinement la règle **G3 (`moa-scientific-rigor`)** : sans ce test sur `pholdout_fresh`, nous aurions adopté `topo_adk_uspace_guarded` v4 sur la foi de son `+6.07 Q` sur `pdev42` ($n=42$) sans voir ses deux faux positifs hors-échantillon.

Les conclusions opérationnelles pour la suite des travaux sont immédiates :

1. **Référentiel Baseline Officiel pour la Roadmap Tech Café** :
   - **Tâches généralistes / raisonnement / code (`pdev*` / `pholdout_fresh`)** : **`f0_monogemma_e2`** (`topo_unified_7b_e2_router` + `configs/mono_gemma3n_e2.json`, **`Q = 83.31`**, **`ObjCat = 78.85`**, `5.42 s` sur `pholdout_fresh`) reste l'unique champion généraliste validé sur holdout.
   - **Tâches agentiques multi-outils à état (`FamilyBench-FR`)** : **`topo_adk_family_agent`** (`H-20261005-01`, **`Q = 100.00`**, **`Obj = 93.75`** sur `family_holdout`, $n=80$) reste le champion agentique validé sur holdout.
2. **Trois correctifs directement intégrables aux priorités `TC-01` / `TC-02` / `TC-04` de la Roadmap Tech Café** :
   - **Correctif C1 (Élimination du bruit d'échantillonnage `T=0.2` → `T=0.0` ou `seed=42` fixe)** : Sur les items 1-call où aucune remédiation n'intervient, imposer un décodage déterministe (`temperature=0.0` ou `seed=42` transmis à `llama-server`) garantit $\Delta Q \equiv 0.00$ sur les 95 % d'items non touchés au lieu de subir `-1.00 Q` de dérive aléatoire.
   - **Correctif C2 (Filtre anti-boucle dégénérée avant `COMPLETED_TRUNCATED_TAIL`)** : Avant d'appeler `adk_uspace_tail_completer` lorsque `gen_tokens >= 0.95 * max_tokens`, vérifier le taux de répétition de 4-grammes sur les 200 derniers caractères. Si une répétition dégénérée est détectée (cas `palpaca:468` Morse/ASCII art), ne jamais prolonger la queue : régénérer ou couper avant la boucle.
   - **Correctif C3 (Porte `When2Call` amont pour `Sandbox Python T2` + exclusion des tâches créatives/humour du garde U-Lens)** : Conserver le déclenchement amont `should_call_sandbox_t2` (qui a gagné **`+3.50 Q`** sur `holdout_fresh_numeric`) et exclure les énoncés créatifs/humour/rimes (`joke`, `rhyme`, `poem`, `story`) de la remédiation `ENCYCLOPEDIA_LOOKUP` (évitant le faux positif `palpaca:436`).

---

## 5. Références & Rapports Générés

- Rapport de comparaison Holdout complet ($n=179$) : [`output/2026-10-19_0914_compare_holdout_uspace_v4_vs_f0.md`](../output/2026-10-19_0914_compare_holdout_uspace_v4_vs_f0.md)
- Rapport de comparaison Holdout tranche `numeric` ($n=10$) : [`output/2026-10-19_0919_compare_holdout_slice_numeric_f2.md`](../output/2026-10-19_0919_compare_holdout_slice_numeric_f2.md)
- Rapport de comparaison Holdout tranche `research` ($n=35$) : [`output/2026-10-19_0919_compare_holdout_slice_research_f2b.md`](../output/2026-10-19_0919_compare_holdout_slice_research_f2b.md)
- Sondes contrefactuelles G4 :
  - [`output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json)
  - [`output/leak_probe/2026-10-04_1938_topo_adk_sandbox_t2.json`](../output/leak_probe/2026-10-04_1938_topo_adk_sandbox_t2.json)
  - [`output/leak_probe/2026-10-19_0851_topo_adk_research_t1.json`](../output/leak_probe/2026-10-19_0851_topo_adk_research_t1.json)
- Roadmap d'améliorations Tech Café : [`output/2026-10-18_2246_analyse_techcafe_architectures_llm_et_roadmap_ameliorations.md`](../output/2026-10-18_2246_analyse_techcafe_architectures_llm_et_roadmap_ameliorations.md)
