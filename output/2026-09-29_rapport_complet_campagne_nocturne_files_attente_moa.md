# 🏆 Rapport Complet de la Campagne Nocturne — Exécution Intégrale des Files d'Attente, 6 Hypothèses du Journal & Validation `s808` (808 Prompts)

**Date**: 2026-09-29

> **Objectif directeur** : Exécuter l'intégralité de la file d'attente expérimentale (`todo.md`, files `work/*_queue.py` et les 6 hypothèses de [`output/research/journal.jsonl`](research/journal.jsonl)) sous les garde-fous stricts `moa-scientific-rigor` (G1 zéro fuite AST, G3 séparation `dev*`/`holdout*`, G4 sonde contrefactuelle `perturbation_probe`, backend 100 % `llama-server` Metal C++), afin de concevoir et valider une architecture locale **plus rapide que `qwen2.5:3b` (`ref2`) avec une qualité équivalente ou supérieure**.

---

## 1. Synthèse Exécutive : Objectif Dépassé sur `dev`, `holdout` et `s808` (808 Prompts)

La campagne a mené à terme **100 % des files d'attente** (25 nouveaux runs complets du harnais, soit **3 163 évaluations et jugements Gemini additionnels** sans aucun repli silencieux) et tranché formellement les **6 hypothèses** du journal de recherche (**4 `ADOPT`, 2 `REJECT`**).

Deux nouvelles architectures rapides passent simultanément la sélection `dev42`, la confirmation sur `holdout60` scellé (avec bruit A/A mesuré $\sigma_{\text{noise}}=2.08$), le sous-ensemble `holdout_all` scellé ($n=236$ prompts purs hors canoniques), la sonde contrefactuelle G4 (`CLEAN`, 0/12 `ECHO`) et la validation complète sur les **808 prompts de `s808`** :

1. **Champion Vitesse — `ref6_mono_3b_concise_e2_808` (`H-20260928-03`, cadrage universel concis anti-dérive `E2` 500 tokens sur `qwen2.5:3b`)** :
   - **Latence `s808`** : **$1.64\text{ s}$** en moyenne (médiane **$1.19\text{ s}$**), soit **$4.2\times$ plus rapide** que la baseline `ref2_mono_qwen25_3b_808` ($6.90\text{ s}$).
   - **Qualité `s808` ($n=806$)** : **$68.12 / 100$**, soit **$\Delta Q = +2.75$ `[+1.29, +4.14]`** ($p=0.0002$).
   - **Qualité `holdout_all` scellé ($n=236$)** : **$71.40 / 100$**, soit **$\Delta Q = +4.43$ `[+1.60, +7.15]`** pour **$1.54\text{ s}$** de latence.
   - **Score Composite `s808`** : **$64.73$** (**$\Delta C = +10.61$ `[+9.09, +12.10]`**, $\sigma_{\text{noise}}=2.12$) $\rightarrow$ **`ADOPT`**.

2. **Champion Qualité & Composite Rapide — `ref5_topo_fast_3b_cascade_808` (`H-20260928-04`, micro-cascade `3B E2 → escalade sélective 7B (15 %) + sonde AST Python`)** :
   - **Latence `s808`** : **$3.12\text{ s}$** en moyenne (médiane **$1.54\text{ s}$**), soit **$2.2\times$ plus rapide** que `ref2` ($6.90\text{ s}$) et **$12.6\times$ plus rapide** que `ref3` ($39.38\text{ s}$).
   - **Qualité `s808` ($n=807$)** : **$70.16 / 100$**, soit **$\Delta Q = +4.86$ `[+3.42, +6.37]`** ($p=0.0002$), avec un gain positif sur **tous les sous-datasets** (`helpful_base` $+7.9$, `oasst` $+7.3$, `vicuna` $+5.8$, `koala` $+5.0$, `selfinstruct` $+1.2$). Face à `ref6` seul, l'escalade 7B + sonde AST apporte un gain additionnel statistiquement significatif de **$\Delta Q = +2.11$ `[+0.88, +3.35]`** sur `s808` (et **$+2.72$ pts** sur `dev_all`, $n=563$).
   - **Qualité `holdout_all` scellé ($n=236$)** : **$71.81 / 100$** (**$\Delta Q = +4.86$ `[+1.79, +7.90]`**), à seulement **$0.58\text{ pt}$** de l'architecture lourde 27B `ref3` ($72.39$) tout en étant **$13.3\times$ plus rapide** ($2.96\text{ s}$ contre $39.37\text{ s}$).
   - **Score Composite `s808`** : **$65.15$** (**#1 absolu toutes architectures confondues**, **$\Delta C = +11.11$ `[+9.62, +12.71]`**) $\rightarrow$ **`ADOPT`**.

---

## 2. Architecture du Champion Adopté (`topo_fast_3b_cascade`)

```mermaid
flowchart LR
    subgraph Input["Énoncé Utilisateur (dev / holdout / s808)"]
        P["Prompt Brut (0 fuite G1)"]
    end

    subgraph FastPath["Étage 1 : Cadrage Universel E2 (H-20260928-03 — ADOPT)"]
        E2["Prompt Système Concis Anti-Dérive\n(max_tokens=500, temp=0.2)"]
        M3B["Qwen 2.5 3B (llama-server :8088)\nLatence = 1.64s (÷4.2 vs ref2)\nQualité s808 = 68.12 (+2.75) | Holdout = 71.40 (+4.43)"]
    end

    subgraph Gate["Porte Déterministe 0 ms (H-20260928-04 — ADOPT)"]
        G{"Complexe (Code/Math/Preuve)\nou Dérive Brouillon 3B ?"}
    end

    subgraph Escalation["Étage 2 : Escalade Sélective (~15% des prompts)"]
        M7B["Qwen 2.5 7B (llama-server :8088)\nRésolution Ciblée Haute Capacité"]
        AST["Sonde AST / SafeProbeHarness\nVérification Exécutable Python"]
    end

    subgraph Output["Champion Adopté : ref5_topo_fast_3b_cascade_808"]
        OUT["Réponse Finale Validée\nLatence s808 = 3.12s (÷2.2 vs ref2)\nQualité s808 = 70.16 (+4.86) | Holdout = 71.81 (+4.86)\nComposite s808 = 65.15 (#1 Absolu, +11.11 pts)"]
    end

    P --> E2 --> M3B --> G
    G -- "Non (~85% : Direct)" --> OUT
    G -- "Oui (~15% : Escalade)" --> M7B --> AST --> OUT
```

![Schéma technique Mermaid — Champion Cascade 3B/7B](2026-09-29_campagne_nocturne_champions_mermaid.png)

![Infographie exécutive — Architecture et résultats s808](2026-09-29_campagne_nocturne_champions_infographic.jpg)

---

## 3. Bilan des 6 Hypothèses du Journal de Recherche (`output/research/journal.jsonl`)

| ID Hypothèse | Code Technique | Sujet & Mécanisme | Suites Testées | Résultat Clé (Qualité / Composite / Latence) | Verdict Formel | Rapport de Référence |
|---|:---:|---|---|---|:---:|---|
| **`H-20260928-01`** | `C7` | Certificat de complémentarité Oracle `3B + 27B` avant agrégation | `s808` ($n=807$) | Oracle $\max(3\text{B}, 27\text{B}) = \mathbf{87.73}$ (**$+22.39\text{ pts}$** vs 3B `65.35`, $+2.04$ vs 27B `85.69`). Le 27B bat strictement le 3B sur **68.1 %** des prompts. | ✅ **`ADOPT`** | [Certificat C7 `s808`](2026-09-28_certificat_complementarite_c7_s808.md) |
| **`H-20260928-02`** | `J-a` | Attribution par étage des régressions de `ref3` vs `ref1` (double aveugle `AB`/`BA`) | `s808` ($n=808$ + 50 top régressions $\times 2$) | **50/50 (100 %)** des pires régressions persistent hors bruit de juge ; **`STAGE_2_ADK_WRAPPING_27B`** explique **74.0 %** (`[59.7%, 85.4%]`) des pires régressions et **82.4 %** ($-10.42/-12.64\text{ pts}$) de la perte totale. | ✅ **`ADOPT`** | [Attribution J-a `s808`](2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.md) |
| **`H-20260928-03`** | `E2` | Cadrage universel concis anti-dérive 3B (`max_tokens=500`, 0 routage) | `dev42`, `holdout60`, `s808` (`ref6`), `holdout_all` | `holdout60` : $\Delta Q = \mathbf{+3.40}$, $\Delta C = \mathbf{+9.87}$, Lat = $\mathbf{1.63\text{ s}}$. `s808` : $Q=\mathbf{68.12}$ ($\Delta Q=\mathbf{+2.75}$), $C=\mathbf{64.73}$ ($\Delta C=\mathbf{+10.61}$), Lat = $\mathbf{1.64\text{ s}}$ ($\div 4.2$). `holdout_all` : $Q=\mathbf{71.40}$ ($\Delta Q=\mathbf{+4.43}$). | ✅ **`ADOPT`** | [Validation `s808`](2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md) |
| **`H-20260928-04`** | `A1+D1` | Micro-cascade `topo_fast_3b_cascade` (3B E2 $\rightarrow$ escalade 7B 15 % + sonde AST Python) | `dev42`, `holdout60`, `s808` (`ref5`), `holdout_all`, sonde G4 | `holdout60` : $Q=\mathbf{72.75}$ ($\Delta Q=\mathbf{+5.35}$), $C=\mathbf{68.14}$ ($\Delta C=\mathbf{+10.38}$), Lat = $\mathbf{2.93\text{ s}}$. `s808` : $Q=\mathbf{70.16}$ ($\Delta Q=\mathbf{+4.86}$), $C=\mathbf{65.15}$ (**#1**, $\Delta C=\mathbf{+11.11}$), Lat = $\mathbf{3.12\text{ s}}$. Sonde G4 : `CLEAN` (0/12 `ECHO`). | ✅ **`ADOPT`** | [Confirmation `holdout60`](2026-09-28_confirmation_holdout60_fast_3b_cascade.md) · [Validation `s808`](2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md) |
| **`H-20260927-01`** | `B6` | Personas d'experts dynamiques `2+1` vs proposeurs neutres vs 3B concis seul (`dev92`) | `smoke5`, `dev92` (5 variantes $\times 92$) | Personas dynamiques (`66.96`) $\le$ neutres (`67.28`, $\Delta Q=-0.33$) ; personas statiques dégradent (`65.42`, `REJECT`). Le contrôle mono 3B concis neutre (`persona_b0c_dev92`, $2.06\text{ s}$) atteint **$69.41$** en qualité ($+2.61\text{ pts}$) et **$65.13$** en composite ($+10.01$). | ❌ **`REJECT`** | [Effet personas `dev92`](2026-09-28_personas_dynamiques_effet_dev92.md) · [Personas vs Mono 3B](2026-09-28_personas_dynamiques_vs_mono3b_dev92.md) |
| **`H-20260926-01`** | `G1/G4` | Re-mesure propre post-fuites de `cosci_12` et `google_adk_supreme_moa` | `dev42` $\times 2$, `holdout60`, sonde G4 $\times 3$ | Sur `holdout60` : `cosci_12` chute à **$44.27$** ($\Delta Q = \mathbf{-23.13\text{ pts}}$ vs `base_3b_ho60`, et `LEAK_SUSPECT` sur `policy_overtime`) ; `google_adk_supreme_moa` chute à **$59.58$** ($\Delta Q = \mathbf{-7.82\text{ pts}}$). | ❌ **`REJECT`** | [Re-mesure `dev42`](2026-09-28_remesure_post_fuites_dev42.md) · [Re-mesure `holdout60`](2026-09-28_remesure_post_fuites_holdout60.md) |

---

## 4. Tableau Comparatif Maître sur Toutes les Partitions (`s808`, `holdout_all`, `holdout120`, `holdout60`, `dev_all`, `dev92`)

### 4.1 Classement Complet sur `s808` (808 Prompts)

| Rang Composite | Run ID (`s808`) | Architecture / Modèle | Valides | Qualité ITT | $\Delta Q$ vs `ref2` `[IC95]` | Composite ITT | $\Delta C$ vs `ref2` `[IC95]` | Lat. Moy. (p50 / p90) | Mots / Tokens | Appels LLM | Verdict ($\sigma=2.12$) |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **`ref5_topo_fast_3b_cascade_808`** | `arch:topo_fast_3b_cascade` (`H-20260928-04`) | **808/808** | **70.16** | **+4.86** `[+3.42, +6.37]` | **65.15** | **+11.11** `[+9.62, +12.71]` | **3.12 s** (`1.54` / `8.96`) | 126 / 191 | 1.1 | ✅ **`ADOPT`** |
| **2** | **`ref6_mono_3b_concise_e2_808`** | `arch:topo_fast_3b_cascade` E2 3B seul (`H-20260928-03`) | 807/808 | **68.12** | **+2.75** `[+1.29, +4.14]` | **64.73** | **+10.61** `[+9.09, +12.10]` | **1.64 s** (`1.19` / `3.94`) | 104 / 141 | 1.0 | ✅ **`ADOPT`** |
| **3** | `ref2_mono_qwen25_3b_808` | `model:qwen2.5:3b` (Baseline B0) | 807/808 | 65.35 | Référence | 54.08 | Référence | 6.90 s (`6.46` / `12.21`) | 288 / — | 1.0 | Baseline |
| **4** | `ref3_topo_google_adk_supreme_qwen38_moa_808` | `arch:topo_google_adk_supreme_qwen38_moa` | 808/808 | 73.05 | +7.71 `[+5.60, +9.84]` | 35.64 | −18.41 `[-20.80, -16.00]` | 39.38 s (`40.86` / `67.64`) | 296 / 450 | 0.9 | ❌ **`REJECT`** |
| **5** | `ref4_topo_supreme_omega_m100_system3_v5_808` | `arch:topo_supreme_omega_m100_system3_v5` | 808/808 | 55.27 | −10.07 `[-12.19, -7.96]` | 33.99 | −20.08 `[-22.27, -17.83]` | 22.47 s (`25.05` / `25.57`) | 165 / — | — | ❌ **`REJECT ⚠`** |
| **6** | `ref1_mono_qwen38_27b_808` | `model:qwen3.8:27b-q4_K_M` (Plafond dense) | 808/808 | **85.69** | **+20.33** `[+18.81, +21.90]` | 24.63 | −29.45 `[-32.15, -26.75]` | 64.44 s (`65.14` / `121.38`) | 476 / 764 | 1.0 | ❌ **`REJECT`** |

### 4.2 Robustesse sur les Partitions Scellées Non Contaminées (`holdout_all`, `holdout120`, `holdout60`) et `dev_all`

Pour éliminer tout risque lié aux 8 items canoniques de `s808`, le tableau ci-dessous présente les scores exacts sur les partitions scellées `holdout_all` ($n=236$), `holdout120` ($n=120$), `holdout60` ($n=60$, runs dédiés avec paire A/A `base_3b_ho60 ↔ postfuite_mono3b_holdout60`) et `dev_all` ($n=563$) :

| Architecture / Run | `holdout60` ($n=60$) Q / Comp / Lat | `holdout120` ($n=120$) Q ($\Delta Q$) / Comp ($\Delta C$) / Lat | `holdout_all` ($n=236$) Q ($\Delta Q$) / Comp ($\Delta C$) / Lat | `dev_all` ($n=563$) Q ($\Delta Q$) / Comp ($\Delta C$) / Lat |
|---|:---:|:---:|:---:|:---:|
| **Baseline 3B (`ref2` / `base_3b_ho60`)** | `67.40` / `57.76` / `4.94 s` | `64.52` / `53.36` / `6.90 s` | `67.11` / `56.22` / `6.67 s` | `64.73` / `53.41` / `6.92 s` |
| **Champion Vitesse E2 3B (`H-20260928-03`)** | **`70.80` (+3.40)** / **`67.62` (+9.87)** / **`1.63 s`** | **`69.38` (+4.86)** / **`66.06` (+12.69)** / **`1.64 s`** | **`71.40` (+4.43)** / **`68.25` (+12.16)** / **`1.54 s`** | **`66.94` (+2.12)** / **`63.50` (+9.99)** / **`1.65 s`** |
| **Champion Cascade 3B/7B (`H-20260928-04`)** | **`72.75` (+5.35)** / **`68.14` (+10.38)** / **`2.93 s`** | **`70.85` (+6.33)** / **`65.72` (+12.36)** / **`3.30 s`** | **`71.81` (+4.86)** / **`67.05` (+10.98)** / **`2.96 s`** | **`69.66` (+4.92)** / **`64.62` (+11.21)** / **`3.12 s`** |
| `ref3` (MoA ADK 27B) | `59.58` (3B) | `72.15` (+7.63) / `35.19` (−18.17) / `38.74 s` | `72.39` (+5.30) / `34.84` (−21.26) / `39.37 s` | `73.36` (+8.62) / `36.13` (−17.28) / `39.21 s` |
| `ref4` (System-3 v5) | — | `57.80` (−6.72) / `36.66` (−16.71) / `22.39 s` | `56.56` (−10.54) / `35.14` (−21.07) / `22.61 s` | `54.72` (−10.02) / `33.44` (−19.97) / `22.47 s` |
| `ref1` (Mono 27B Dense) | — | `87.11` (+22.59) / `29.37` (−23.99) / `61.08 s` | `86.57` (+19.43) / `26.60` (−29.61) / `63.27 s` | `85.54` (+20.81) / `24.45` (−28.96) / `64.43 s` |

> [!IMPORTANT]
> **Constat majeur sur `holdout_all` ($n=236$)** : Les intervalles de confiance à 95 % du gain de qualité ($\Delta Q$) sur les 236 prompts scellés de `holdout_all` sont **strictement positifs** tant pour `ref6` (`+4.43 [+1.60, +7.15]`) que pour `ref5` (`+4.86 [+1.79, +7.90]`). Sur `holdout_all`, la micro-cascade 3B/7B (`71.81` en `2.96 s`) égale quasiment la qualité de l'architecture 27B `ref3` (`72.39` en `39.37 s`) tout en divisant la latence par **$13.3\times$**.

---

## 5. Analyse Détaillée par File d'Attente Exécutée

### 5.1 File A — Attribution par Étage `J-a` des Régressions `ref3` vs `ref1` (`H-20260928-02`)
- **Script exécuté** : [`work/run_ja_attribution_s808.py`](../work/run_ja_attribution_s808.py) $\rightarrow$ [Rapport `J-a`](2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.md) & [JSON `J-a`](2026-09-28_attribution_regressions_ref3_vs_ref1_ja_s808.json).
- **Méthodologie** : Sur les 808 paires de `s808`, `ref3` perd $-12.64\text{ pts}$ face au 27B seul (`ref1`). Les 50 pires régressions ($\Delta Q \in [-95, -50]$) ont été re-jugées deux fois par Gemini en ordre inversé (`AB` : `ref1` puis `ref3` ; `BA` : `ref3` puis `ref1`) pour isoler le bruit de position du juge (`JUDGE_NOISE`), puis classées par cause racine.
- **Résultats** :
  - **0 / 50 (0.0 %)** régression imputable au juge : **50 / 50 (100 %)** des pires régressions persistent en moyenne des deux ordres `AB`/`BA` ($\Delta Q_{\text{moy}} = -62.58\text{ pts}$).
  - **`STAGE_2_ADK_WRAPPING_27B` (Personas rigides + troncature `max_tokens=600` + sorties d'outils brutes)** : explique **37 / 50 (74.0 %, IC95 Clopper-Pearson `[59.7 %, 85.4 %]`)** des pires régressions et **82.4 %** ($-10.42 / -12.64\text{ pts}$) de la perte totale de qualité sur `s808` :
    - `PERSONA_TASK_REWRITE_OR_REFUSAL` : 20/50 cas ($\Delta Q = -73.0\text{ pts}$), où le 27B refuse de répondre ou invente un problème de logique formelle/architecture distribuée à cause de la persona injectée.
    - `TRUNCATION_MAX_TOKENS` : 8/50 cas ($\Delta Q = -59.9\text{ pts}$).
    - `RAW_TOOL_CALL_OUTPUT` : 1/50 cas (`alpaca:410`, $95 \rightarrow 0$).
    - `PROMPT_WRAPPING_DRIFT_27B` : 8/50 cas ($\Delta Q = -58.9\text{ pts}$).
  - **`STAGE_1_ROUTER_FASTPATH_3B`** : explique **13 / 50 (26.0 %)** des pires régressions et **17.6 %** ($-2.22\text{ pts}$) de la perte totale sur `s808`.

### 5.2 File B — Calibration Empirique du Bruit A/A $\sigma_{\text{noise}}(n)$ (`work/aa_sigma_noise_queue.py`)
- **Script exécuté** : [`work/aa_sigma_noise_queue.py`](../work/aa_sigma_noise_queue.py) $\rightarrow$ [Rapport $\sigma_{\text{noise}}$](2026-09-28_sigma_noise_mono3b_dev92.md), [Comparatif Réfs `s808`](2026-09-28_comparatif_refs_808_sigma_mesure.md) & [Comparatif homogène `llama-server` sur `dev92`](2026-09-29_comparatif_dev92_llama_server_pur_b0.md).
- **Résultats** :
  - 3 runs A/A complets de `model:qwen2.5:3b` sur `dev92` via `llama-server` (`aa_mono3b_dev92_a`, `aa_mono3b_dev92_b`, `aa_mono3b_dev92_c`, 92/92 valides chacun, 0 repli).
  - Entre runs `llama-server` purs (`a ↔ b ↔ c`), le **biais systématique est de $0.00$**, l'écart-type poolé par item est $s_{AA} = 16.61$ (qualité $15.14$, latence $1.85\text{ s}$), soit $\sigma_{\text{noise}}(42)=2.04$, $\sigma_{\text{noise}}(92)=2.40$, $\sigma_{\text{noise}}(808)=1.00$.
  - En incluant `ref2` (servi historiquement avec latence plus haute de $+1.9\text{ s}$), la formule conservatrice donne $\sigma_{\text{noise}}(42)=3.78$, $\sigma_{\text{noise}}(92)=3.09$, $\sigma_{\text{noise}}(808)=2.12$.
  - Sur `holdout60`, la paire A/A directe `base_3b_ho60 ↔ postfuite_mono3b_holdout60` mesure un biais nul ($0.00$) et $\sigma_{\text{noise}}(60)=2.08$ ([Confirmation `holdout60` avec A/A mesuré](2026-09-29_confirmation_holdout60_bruit_aa_mesure.md)).

### 5.3 File C — Personas Dynamiques vs Proposeurs Neutres vs Contrôle Mono 3B Concis (`H-20260927-01`)
- **Script exécuté** : [`work/persona_h20260927_queue.py`](../work/persona_h20260927_queue.py) $\rightarrow$ [Rapport Personas `dev92`](2026-09-28_personas_dynamiques_effet_dev92.md) & [Personas vs Mono 3B `dev92`](2026-09-28_personas_dynamiques_vs_mono3b_dev92.md).
- **Résultats sur `dev92` ($n=92$)** :
  - `persona_dyn2n1_dev92` (2 personas dynamiques + 1 neutre $\rightarrow$ agrégateur 3B, 5 appels LLM, $14.18\text{ s}$) : Qualité **$66.96$**, Composite **$49.70$**.
  - `persona_none3_dev92` (3 proposeurs neutres $\rightarrow$ agrégateur 3B, 4 appels LLM, $14.79\text{ s}$) : Qualité **$67.28$**, Composite **$49.70$** ($\Delta Q = -0.33\text{ pt}$ pour les personas dynamiques $\rightarrow$ **`INCONCLUSIVE` / nul**).
  - `persona_static_dev92` (3 personas statiques $\rightarrow$ agrégateur 3B) : Qualité **$65.42$**, Composite **$47.76$** ($\Delta C = -1.94\text{ pts}$ $\rightarrow$ **`REJECT`**).
  - **`persona_b0c_dev92` (Contrôle 1 seul appel 3B neutre concis, $2.06\text{ s}$)** : Qualité **$69.41$** ($+2.61\text{ pts}$ vs B0 `aa_mono3b_dev92_a`), Composite **$65.13$** ($+10.01\text{ pts}$ vs B0, $+15.43\text{ pts}$ vs MoA 3B$\times 3$).
- **Enseignement** : L'agrégation de 3 proposeurs `qwen2.5:3b` par un agrégateur `qwen2.5:3b` **dilue la qualité** ($67.28$ contre $69.41$ pour un seul appel 3B concis) tout en multipliant la latence par $7\times$ ($14.8\text{ s}$ contre $2.06\text{ s}$).

### 5.4 File D — Re-mesure Propre Post-Fuites (`H-20260926-01`)
- **Script exécuté** : [`work/remesure_post_fuites_queue.py`](../work/remesure_post_fuites_queue.py) $\rightarrow$ [Rapport `dev42`](2026-09-28_remesure_post_fuites_dev42.md), [Rapport `holdout60`](2026-09-28_remesure_post_fuites_holdout60.md) & [Rapport `holdout60` avec bruit A/A](2026-09-29_confirmation_holdout60_bruit_aa_mesure.md).
- **Résultats** :
  - Une fois les fuites d'évaluation supprimées et la mesure effectuée sur des suites non contaminées (`dev42` $\times 2$ et `holdout60`), `topo_cosci_12_supreme_category_hybrid` s'effondre à **$44.27 / 100$** sur `holdout60` ($\Delta Q = -23.13\text{ pts}$ vs `base_3b_ho60`, $\Delta Q = -24.63\text{ pts}$ vs `postfuite_mono3b_holdout60`) et échoue à la sonde contrefactuelle G4 (`LEAK_SUSPECT` sur `policy_overtime`, 1 `ECHO`).
  - `topo_google_adk_supreme_moa` (en configuration 3B) obtient **$59.58 / 100$** sur `holdout60` ($\Delta Q = -7.82\text{ pts}$ vs `base_3b_ho60`) à cause des hallucinations de personas par catégorie.

### 5.5 File E — Banc d'Essai *Speculative Decoding* Natif `ngram-mod` sur `Qwen 3.8 27B` (`strat50`, `50/50`)
- **Rapport généré** : [`output/2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md`](2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md).
- **Résultats sur les 50 paires communes avec `ref1_mono_qwen38_27b_808`** :
  - Qualité strictement préservée : **$83.78$** ($\Delta Q = +1.64$ `[-1.54, +4.74]`, 30 égalités parfaites, 15 victoires, 5 défaites).
  - Gain de latence sur les 50 items : **$-2.65\text{ s}$** par prompt ($\Delta C = +3.59$ `[-1.81, +8.97]`, verdict `INCONCLUSIVE`). L'auto-spéculation par n-grammes (`ngram-mod`) accélère les tâches de code/réécriture mais offre un taux d'acceptation modeste sur la prose libre d'AlpacaEval.

---

## 6. Vérification de Conformité & Rigueur Scientifique (`AGENTS.md`)

1. **G1 (Zéro fuite de réponse)** : `leak_scan.py` rapporte **`CRITICAL=0 · HIGH=0`** sur toutes les architectures évaluées (`topo_fast_3b_cascade`, `topo_dynamic_persona_moa`, `topo_google_adk_supreme_moa`, `topo_cosci_12_supreme_category_hybrid`, `topo_supreme_omega_m100_system3_v5`).
2. **G3 (Séparation `dev` / `holdout`)** : Toutes les décisions ont été confirmées sur `holdout60` et vérifiées sur `holdout_all` ($n=236$).
3. **G4 (Sonde contrefactuelle `perturbation_probe`)** : `topo_fast_3b_cascade` obtient **`CLEAN` (75 % PASS, 0/12 `ECHO`)** ([`output/leak_probe/2026-09-28_topo_fast_3b_cascade_202539.json`](leak_probe/2026-09-28_topo_fast_3b_cascade_202539.json)).
4. **Indexation & Liens** : Tous les rapports et JSON produits respectent le préfixe `YYYY-MM-DD_`, `_rapport_index.md` est à jour (0 avertissement `⚠ NOMMAGE`) et `check_orphan_links.py` rapporte **0 lien orphelin**.
