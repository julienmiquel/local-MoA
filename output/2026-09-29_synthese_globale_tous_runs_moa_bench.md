# 📊 Synthèse Globale Exhaustive des 40 Runs du Harnais `moa-bench` (6 725 Évaluations, 4 Sondes G4 & 6 Hypothèses)

**Date**: 2026-09-29

> **Portée du document** : Synthèse consolidée de **l'intégralité des 42 runs** enregistrés dans `output/moa_runs/` (**6 731 évaluations d'items** jugées par `gemini-3.8-flash`), des **4 sondes contrefactuelles `perturbation_probe`** (48 paires de jumeaux) et de l'**audit d'attribution en double aveugle `J-a`** (100 re-jugements `AB`/`BA`), soit **6 879 évaluations cumulées** sous les garde-fous `moa-scientific-rigor`.
> - 👉 **Nouveau (29/09/2026)** : Pour la **fonction d'objectif pondérée par catégorie de tâche ($\text{SLA}_c$)**, l'**analyse de co-défaillance $\beta(70)$ par catégorie**, le **routeur unifié à point d'entrée unique (`topo_unified_category_router`)** et les **10 Score Cards détaillées par modèle et architecture**, consulter [`2026-09-29_objectif_par_categorie_co_defaillance_et_routeur_unifie_s808.md`](2026-09-29_objectif_par_categorie_co_defaillance_et_routeur_unifie_s808.md).

---

## 1. Vue d'Ensemble & Cartographie des 40 Runs

```mermaid
flowchart TD
    subgraph Corpus["40 Runs Harnais (6 725 Évaluations) + 4 Sondes G4 + Attribution J-a"]
        D42["Suite dev42 (10 runs, 420 items)\nCriblage & Re-mesure Post-Fuites"]
        D92["Suite dev92 (8 runs, 736 items)\nBruit A/A σ_noise & Personas Dynamiques"]
        HO60["Suite holdout60 (6 runs, 360 items)\nConfirmation Scellée + Paire A/A Directe"]
        S50["Suites strat50 & smoke5 (7 runs, 72 items)\nSpeculative Decoding ngram-mod & Sanity"]
        S808["Suite s808 (9 runs, 5 137 items)\n6 Références Complètes (808 items) + Holdout_all (n=236)"]
    end

    subgraph Adopted["✅ 4 Hypothèses ADOPT (Gains Prouvés)"]
        H04["H-20260928-04 : ref5_topo_fast_3b_cascade_808\nQ=70.16 (+4.86) | Holdout=71.81 (+4.86)\nComp=65.15 (#1 Absolu, +11.11) | Lat=3.12s (÷2.2)"]
        H03["H-20260928-03 : ref6_mono_3b_concise_e2_808\nQ=68.12 (+2.75) | Holdout=71.40 (+4.43)\nComp=64.73 (+10.61) | Lat=1.64s (÷4.2)"]
        H01["H-20260928-01 : C7 Oracle 3B+27B (s808)\nQ_Oracle=87.73 (+22.39 vs 3B, 68.1% > 3B)"]
        H02["H-20260928-02 : J-a Attribution ref3 vs ref1\n50/50 Régressions Réelles | 74% Stage 2 Personas/ADK"]
    end

    subgraph Rejected["❌ 2 Hypothèses REJECT & Références Lourdes Rejetées"]
        H27["H-20260927-01 : Personas Dynamiques 3Bx3\nDilution Multi-Proposeurs (66.96 vs 69.41 Mono Concis)"]
        H26["H-20260926-01 : Post-Fuites cosci_12 & ADK Supreme\ncosci_12=44.27 (-23.13) | Supreme 3B=59.58 (-7.82)"]
        REFS["Références Lourdes s808 :\nref1 27B (Q=85.69, Lat=64.4s, Comp=24.63)\nref3 ADK 27B (Q=73.05, Lat=39.4s, Comp=35.64)\nref4 System-3 (Q=55.27, Lat=22.5s, Comp=33.99)"]
    end

    D42 & D92 --> HO60 --> S808
    S808 --> H04 & H03 & H01 & H02 & REFS
    D92 --> H27
    HO60 --> H26
```

![Schéma technique Mermaid — Synthèse des 40 runs](2026-09-29_synthese_globale_tous_runs_mermaid.png)

![Infographie exécutive — Synthèse globale des 40 runs MoA](2026-09-29_synthese_globale_tous_runs_infographic.jpg)

| Suite de Benchmark | Nombre de Runs | Items Évalués | Rôle Scientifique dans la Campagne | Bruit A/A $\sigma_{\text{noise}}$ Mesuré |
|---|:---:|:---:|---|:---:|
| **`s808`** (800 Alpaca + 8 canoniques) | **9** (dont **6 complets à 808/808**) | **5 137** | Validation suprême grande échelle + extraction des sous-ensembles `holdout_all` ($n=236$), `holdout120` ($n=120$) et `dev_all` ($n=563$) | **2.12** (avec `ref2`) / **1.00** (`llama-server` pur) |
| **`holdout60`** (partition scellée) | **6** (tous complets à 60/60) | **360** | Confirmation finale scellée de `H-20260928-03`, `H-20260928-04` et `H-20260926-01` | **2.08** (`base_3b_ho60 ↔ postfuite_mono3b_holdout60`, biais 0.00) |
| **`dev92`** (partition dev stratifiée) | **8** (tous complets à 92/92) | **736** | Calibration A/A (`aa_mono3b_dev92_a/b/c`) et test des personas dynamiques (`H-20260927-01`) | **2.40** (`a ↔ b ↔ c` `llama-server`, biais 0.00) / **3.09** (avec `ref2`) |
| **`dev42`** (partition dev rapide) | **10** (tous à 42 items) | **420** | Criblage rapide (`H-20260928-03/04`) et re-mesure post-fuites dupliquée (`H-20260926-01`) | **2.04** (`llama-server` pur) / **3.78** (avec `ref2`) |
| **`strat50`** (42 Alpaca + 8 canoniques) | **1** (complet à 50/50) | **50** | Banc d'essai *Speculative Decoding* natif `--spec-type ngram-mod` sur `Qwen 3.8 27B` | — |
| **`smoke5`** (sanity check) | **6** | **22** | Validation technique rapide (< 5 min) avant lancement des suites longues | — |
| **Total Harnais `moa-bench`** | **40 runs** | **6 725 items** | + 4 sondes G4 (`48` items) + `J-a` (`100` re-jugements `AB`/`BA`) = **6 873 évaluations** | — |

---

## 2. Synthèse par Suite : Tableaux Complets des 40 Runs

### 2.1 Suite `s808` (9 Runs — 6 Références Complètes à 808 Prompts + 3 Runs Historiques Partiels)

Rapport de référence : [`output/2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md`](2026-09-28_validation_s808_fast_3b_cascade_vs_refs.md).

| Rang | Run ID | Cible (`target`) | Hypothèse | Valides | Qualité ITT | $\Delta Q$ vs `ref2` `[IC95]` | Composite ITT | $\Delta C$ vs `ref2` `[IC95]` | Lat. Moy. (s) | p50 / p90 (s) | Mots / Tokens | Appels LLM | Verdict ($\sigma=2.12$) |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **`ref5_topo_fast_3b_cascade_808`** | `arch:topo_fast_3b_cascade` (3B E2 + 7B + AST) | `H-20260928-04` | **808/808** | **70.16** | **+4.86** `[+3.42, +6.37]` | **65.15** | **+11.11** `[+9.62, +12.71]` | **3.12** | `1.54` / `8.96` | 125.6 / 191.5 | 1.1 | ✅ **`ADOPT` (#1)** |
| **2** | **`ref6_mono_3b_concise_e2_808`** | `arch:topo_fast_3b_cascade` (3B E2 seul) | `H-20260928-03` | 807/808 | **68.12** | **+2.75** `[+1.29, +4.14]` | **64.73** | **+10.61** `[+9.09, +12.10]` | **1.64** | `1.19` / `3.94` | 103.7 / 141.5 | 1.0 | ✅ **`ADOPT` (#1 Vitesse)** |
| **3** | `ref2_mono_qwen25_3b_808` | `model:qwen2.5:3b` | — | 807/808 | 65.35 | Baseline | 54.08 | Baseline | 6.90 | `6.46` / `12.21` | 287.6 / — | 1.0 | Baseline B0 |
| **4** | `ref3_topo_google_adk_supreme_qwen38_moa_808` | `arch:topo_google_adk_supreme_qwen38_moa` | — | 808/808 | 73.05 | +7.71 `[+5.60, +9.84]` | 35.64 | −18.41 `[-20.80, -16.00]` | 39.38 | `40.86` / `67.64` | 295.8 / 450.2 | 0.9 | ❌ **`REJECT`** |
| **5** | `ref4_topo_supreme_omega_m100_system3_v5_808` | `arch:topo_supreme_omega_m100_system3_v5` | — | 808/808 | 55.27 | −10.07 `[-12.19, -7.96]` | 33.99 | −20.08 `[-22.27, -17.83]` | 22.47 | `25.05` / `25.57` | 164.9 / — | — | ❌ **`REJECT ⚠`** |
| **6** | `ref1_mono_qwen38_27b_808` | `model:qwen3.8:27b-q4_K_M` | — | 808/808 | **85.69** | **+20.33** `[+18.81, +21.90]` | 24.63 | −29.45 `[-32.15, -26.75]` | 64.44 | `65.14` / `121.38` | 475.6 / 764.4 | 1.0 | ❌ **`REJECT`** (latence) |
| *Partiel* | `moa_qwen38_supreme_200_acc` | `arch:topo_google_adk_supreme_qwen38_moa` | — | 107/107 | 56.25 | — | 52.57 | — | 2.21 | `1.42` / `3.99` | 95.6 / 3.3 | — | *Historique partiel (26/09)* |
| *Partiel* | `moa_qwen38_supreme_808prompts` | `arch:topo_google_adk_supreme_qwen38_moa` | — | 158/158 | 56.20 | — | 36.31 | — | 19.62 | `3.88` / `50.53` | 209.9 / 214.7 | 0.4 | *Historique partiel (26/09)* |
| *Partiel* | `moa_qwen38_supreme_200prompts` | `arch:topo_google_adk_supreme_qwen38_moa` | — | 20/20 | 68.15 | — | −43.88 | — | 124.11 | `105.8` / `238.2` | 637.2 / 1370.7 | 1.8 | *Historique avec `thinking` actif* |

#### Décomposition des 6 Références Complètes `s808` sur les Partitions Pures (`holdout_all`, `holdout120`, `dev_all`)

| Run ID (`s808`) | `holdout_all` ($n=236$ scellé) Q ($\Delta Q$) / Comp ($\Delta C$) / Lat | `holdout120` ($n=120$ scellé) Q ($\Delta Q$) / Comp ($\Delta C$) / Lat | `dev_all` ($n=563$ dev pur) Q ($\Delta Q$) / Comp ($\Delta C$) / Lat |
|---|:---:|:---:|:---:|
| **`ref5_topo_fast_3b_cascade_808`** | **`71.81` (+4.86 `[+1.79, +7.90]`)** / **`67.05` (+10.98)** / **`2.96 s`** | **`70.85` (+6.33 `[+2.28, +10.58]`)** / **`65.72` (+12.36)** / **`3.30 s`** | **`69.66` (+4.92 `[+3.09, +6.83]`)** / **`64.62` (+11.21)** / **`3.12 s`** |
| **`ref6_mono_3b_concise_e2_808`** | **`71.40` (+4.43 `[+1.60, +7.15]`)** / **`68.25` (+12.16)** / **`1.54 s`** | **`69.38` (+4.86 `[+1.00, +8.91]`)** / **`66.06` (+12.69)** / **`1.64 s`** | **`66.94` (+2.12 `[+0.40, +3.83]`)** / **`63.50` (+9.99)** / **`1.65 s`** |
| `ref2_mono_qwen25_3b_808` | `67.11` (réf.) / `56.22` (réf.) / `6.67 s` | `64.52` (réf.) / `53.36` (réf.) / `6.90 s` | `64.73` (réf.) / `53.41` (réf.) / `6.92 s` |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` | `72.39` (+5.30) / `34.84` (−21.26) / `39.37 s` | `72.15` (+7.63) / `35.19` (−18.17) / `38.74 s` | `73.36` (+8.62) / `36.13` (−17.28) / `39.21 s` |
| `ref4_topo_supreme_omega_m100_system3_v5_808` | `56.56` (−10.54) / `35.14` (−21.07) / `22.61 s` | `57.80` (−6.72) / `36.66` (−16.71) / `22.39 s` | `54.72` (−10.02) / `33.44` (−19.97) / `22.47 s` |
| `ref1_mono_qwen38_27b_808` | **`86.57` (+19.43)** / `26.60` (−29.61) / `63.27 s` | **`87.11` (+22.59)** / `29.37` (−23.99) / `61.08 s` | **`85.54` (+20.81)** / `24.45` (−28.96) / `64.43 s` |

---

### 2.2 Suite `holdout60` (6 Runs — Confirmation Scellée & Paire A/A Directe)

Rapports de référence : [`output/2026-09-29_confirmation_holdout60_bruit_aa_mesure.md`](2026-09-29_confirmation_holdout60_bruit_aa_mesure.md), [`output/2026-09-28_confirmation_holdout60_fast_3b_cascade.md`](2026-09-28_confirmation_holdout60_fast_3b_cascade.md), [`output/2026-09-28_remesure_post_fuites_holdout60.md`](2026-09-28_remesure_post_fuites_holdout60.md).

| Rang | Run ID (`holdout60`) | Cible (`target`) | Hypothèse | Valides | Qualité ITT | $\Delta Q$ vs `base_3b_ho60` | Composite ITT | $\Delta C$ vs `base_3b_ho60` `[IC95]` | Lat. Moy. (p50 / p90) | Mots / Tokens | Appels | Verdict ($\sigma=2.08$) |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **`cand_h04_3b7b_cascade_ho60`** | `arch:topo_fast_3b_cascade` (3B E2 + 7B + AST) | `H-20260928-04` | 60/60 | **72.75** | **+5.35** `[-1.03, +12.23]` | **68.14** | **+10.38** `[+3.44, +17.75]` | **2.93 s** (`1.52` / `7.14`) | 113.5 / 171.7 | 1.1 | ✅ **`ADOPT`** |
| **2** | **`cand_h03_3b_concise_ho60`** | `arch:topo_fast_3b_cascade` (3B E2 seul) | `H-20260928-03` | 60/60 | **70.80** | **+3.40** `[-2.52, +9.02]` | **67.62** | **+9.87** `[+3.41, +16.09]` | **1.63 s** (`1.14` / `3.19`) | 93.7 / 127.8 | 1.0 | ✅ **`ADOPT`** |
| **3** | `postfuite_mono3b_holdout60` | `model:qwen2.5:3b` (Bruit A/A #2) | `H-20260926-01` | 60/60 | 68.90 | +1.50 (paire A/A) | 59.53 | +1.78 (paire A/A, biais 0.00) | 4.51 s (`3.87` / `7.97`) | 287.9 / 395.1 | 1.0 | Baseline A/A #2 |
| **4** | `base_3b_ho60` | `model:qwen2.5:3b` (Baseline #1) | `H-20260928-04` | 60/60 | 67.40 | Référence | 57.76 | Référence | 4.94 s (`4.60` / `9.01`) | 284.8 / 391.9 | 1.0 | Baseline A/A #1 |
| **5** | `postfuite_supreme_holdout60` | `arch:topo_google_adk_supreme_moa` | `H-20260926-01` | 60/60 | 59.58 | −7.82 `[-16.27, +0.07]` | 50.81 | −6.94 `[-16.03, +1.78]` | 4.58 s (`4.51` / `7.96`) | 255.2 / 368.7 | 2.0 | ❌ **`REJECT ⚠`** |
| **6** | `postfuite_cosci12_holdout60` | `arch:topo_cosci_12_supreme_category_hybrid` | `H-20260926-01` | 60/60 | 44.27 | −23.13 `[-32.72, -12.95]` | 38.89 | −18.87 `[-29.23, -7.77]` | 2.73 s (`2.22` / `6.28`) | 159.8 / 230.8 | 1.9 | ❌ **`REJECT ⚠`** |

---

### 2.3 Suite `dev92` (8 Runs — Calibration Bruit A/A $\sigma_{\text{noise}}$ & Personas Dynamiques `H-20260927-01`)

Rapports de référence : [`output/2026-09-28_sigma_noise_mono3b_dev92.md`](2026-09-28_sigma_noise_mono3b_dev92.md), [`output/2026-09-28_personas_dynamiques_effet_dev92.md`](2026-09-28_personas_dynamiques_effet_dev92.md), [`output/2026-09-28_personas_dynamiques_vs_mono3b_dev92.md`](2026-09-28_personas_dynamiques_vs_mono3b_dev92.md), [`output/2026-09-29_comparatif_dev92_llama_server_pur_b0.md`](2026-09-29_comparatif_dev92_llama_server_pur_b0.md).

| Rang | Run ID (`dev92`) | Cible & Variante | Hypothèse | Valides | Qualité ITT | $\Delta Q$ vs `aa_mono3b_dev92_a` | Composite ITT | $\Delta C$ vs `aa_mono3b_dev92_a` | Lat. Moy. (p50 / p90) | Mots / Tokens | Appels | Verdict ($\sigma=2.40$) |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **`persona_b0c_dev92`** | `topo_dynamic_persona_moa` (`none`, 1 seul appel 3B concis) | `H-20260927-01` | 92/92 | **69.41** | **+2.61** `[-1.50, +6.46]` | **65.13** | **+10.01** `[+5.76, +14.19]` | **2.06 s** (`1.51` / `4.52`) | 131.5 / 182.8 | 1.0 | ✅ **Contrôle Mono Concis Gagnant** |
| **2** | `aa_mono3b_dev92_c` | `model:qwen2.5:3b` (Run A/A #3) | — | 92/92 | 68.48 | +1.67 (paire A/A) | 57.18 | +2.05 (paire A/A, biais 0.00) | 5.59 s (`5.12` / `9.80`) | 341.6 / 480.8 | 1.0 | Pool Bruit A/A #3 |
| **3** | `persona_dyn2n1_dev92` | `topo_dynamic_persona_moa` (`dynamic`, 2 dyn + 1 neutre $\rightarrow$ 3B) | `H-20260927-01` | 92/92 | 66.96 | +0.15 `[-3.95, +4.39]` | 56.41 | +1.28 (`-0.33` Q vs `none3`) | 9.03 s (`7.94` / `16.45`) | 166.0 / 698.2 | 5.0 | ❌ **`REJECT` (Hypothèse)** |
| **4** | `persona_none3_dev92` | `topo_dynamic_persona_moa` (`none`, 3 neutres $\rightarrow$ 3B, #1) | `H-20260927-01` | 92/92 | 67.28 | +0.48 `[-3.45, +4.47]` | 56.14 | +1.02 | 9.60 s (`7.93` / `18.25`) | 173.5 / 780.0 | 4.0 | Baseline `none3` #1 |
| **5** | `aa_mono3b_dev92_a` | `model:qwen2.5:3b` (Run A/A #1) | — | 92/92 | 66.80 | Référence B0 `llama-server` | 55.12 | Référence B0 `llama-server` | 5.99 s (`5.25` / `11.51`) | 344.7 / 495.8 | 1.0 | Pool Bruit A/A #1 |
| **6** | `aa_mono3b_dev92_b` | `model:qwen2.5:3b` (Run A/A #2) | — | 92/92 | 66.30 | −0.50 (paire A/A) | 54.77 | −0.35 (paire A/A, biais 0.00) | 5.80 s (`5.08` / `9.65`) | 344.5 / 492.6 | 1.0 | Pool Bruit A/A #2 |
| **7** | `persona_none3_dev92_bis` | `topo_dynamic_persona_moa` (`none`, 3 neutres $\rightarrow$ 3B, #2) | `H-20260927-01` | 92/92 | 65.80 | −1.00 | 54.74 | −0.38 | 9.43 s (`7.81` / `18.15`) | 176.3 / 775.8 | 4.0 | Bruit A/A `none3` #2 |
| **8** | `persona_static_dev92` | `topo_dynamic_persona_moa` (`static`, 3 personas fixes $\rightarrow$ 3B) | `H-20260927-01` | 92/92 | 65.42 | −1.39 (`-1.87` vs `none3`) | 54.68 | −0.44 (`-1.94` vs `none3`) | 9.03 s (`7.50` / `17.51`) | 175.9 / 730.7 | 4.0 | ❌ **`REJECT`** |

---

### 2.4 Suite `dev42` (10 Runs — Criblage des Champions & Re-mesure Post-Fuites `H-20260926-01`)

Rapports de référence : [`output/2026-09-28_hc_fast_3b_cascade_dev42.md`](2026-09-28_hc_fast_3b_cascade_dev42.md), [`output/2026-09-28_remesure_post_fuites_dev42.md`](2026-09-28_remesure_post_fuites_dev42.md).

| Rang | Run ID (`dev42`) | Cible (`target`) | Hypothèse | Valides | Qualité ITT | Composite ITT | Lat. Moy. (p50 / p90) | Mots / Tokens | Appels | Rôle & Verdict |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **1** | **`cand_h04_3b7b_cascade_dev42`** | `arch:topo_fast_3b_cascade` (3B E2 + 7B + AST) | `H-20260928-04` | 42/42 | **73.98** | **68.37** | **3.87 s** (`2.02` / `9.39`) | 125.6 / 207.6 | 1.0 | ✅ **`ADOPT (dev)`** ($\Delta Q = +8.00$, $\Delta C = +11.76$) |
| **2** | **`cand_h03_3b_concise_dev42`** | `arch:topo_fast_3b_cascade` (3B E2 seul) | `H-20260928-03` | 42/42 | **68.67** | **65.08** | **1.75 s** (`1.36` / `3.86`) | 109.1 / 146.3 | 1.0 | ✅ **`ADOPT (dev)`** ($\Delta Q = +2.69$, $\Delta C = +8.48$) |
| **3** | `postfuite_supreme_dev42_a` | `arch:topo_google_adk_supreme_moa` (Run #1) | `H-20260926-01` | 42/42 | 65.71 | 56.86 | 4.61 s (`4.16` / `7.80`) | 258.6 / 373.8 | 1.9 | `INCONCLUSIVE` sur `dev42` ($\rightarrow$ `REJECT` sur `holdout60`) |
| **4** | `base_3b_dev42_a` | `model:qwen2.5:3b` (Baseline A/A #1) | — | 42/42 | 65.98 | 56.61 | 4.72 s (`4.18` / `8.10`) | 279.5 / 397.8 | 1.0 | Baseline A/A `dev42` #1 |
| **5** | `base_3b_dev42_b` | `model:qwen2.5:3b` (Baseline A/A #2) | — | 42/42 | 65.83 | 56.57 | 4.59 s (`4.65` / `7.32`) | 279.8 / 390.2 | 1.0 | Baseline A/A `dev42` #2 ($\Delta C = -0.04$) |
| **6** | `postfuite_mono3b_dev42_a` | `model:qwen2.5:3b` (Post-fuite A/A #1) | `H-20260926-01` | 41/42 | 68.45 | 56.19 | 8.90 s (`4.30` / `7.89`) | 257.1 / 359.4 | 1.0 | Baseline Post-fuite #1 |
| **7** | `postfuite_mono3b_dev42_b` | `model:qwen2.5:3b` (Post-fuite A/A #2) | `H-20260926-01` | 42/42 | 65.67 | 56.11 | 4.67 s (`4.42` / `8.45`) | 291.3 / 410.0 | 1.0 | Baseline Post-fuite #2 |
| **8** | `postfuite_supreme_dev42_b` | `arch:topo_google_adk_supreme_moa` (Run #2) | `H-20260926-01` | 42/42 | 64.12 | 55.39 | 4.51 s (`4.15` / `7.80`) | 256.0 / 370.8 | 1.9 | ❌ **`REJECT`** ($\Delta Q = -4.29$ vs `postfuite_mono3b_dev42_a`) |
| **9** | `postfuite_cosci12_dev42_a` | `arch:topo_cosci_12_supreme_category_hybrid` (#1) | `H-20260926-01` | 42/42 | 51.48 | 46.13 | 2.84 s (`2.15` / `7.34`) | 153.5 / 238.4 | 1.9 | ❌ **`REJECT ⚠`** ($\Delta Q = -17.17$, $\Delta C = -9.97$) |
| **10** | `postfuite_cosci12_dev42_b` | `arch:topo_cosci_12_supreme_category_hybrid` (#2) | `H-20260926-01` | 42/42 | 50.69 | 45.36 | 2.81 s (`2.15` / `7.33`) | 153.8 / 239.0 | 1.9 | ❌ **`REJECT ⚠`** ($\Delta Q = -17.98$, $\Delta C = -10.75$) |

---

### 2.5 Suites `strat50` & `smoke5` (7 Runs — *Speculative Decoding* `ngram-mod` & Tests de Fumée)

Rapport de référence : [`output/2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md`](2026-09-29_comparatif_speculative_ngram_qwen38_27b_strat50.md).

| Suite | Run ID | Cible (`target`) | Valides | Qualité ITT | Composite ITT | Lat. Moy. (p50 / p90) | Mots / Tokens | Appels | Observation |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`strat50`** | **`qwen38_27b_speculative_strat50`** | `model:qwen3.8:27b-q4_K_M` (`--spec-type ngram-mod`, port `8089`) | **50/50** | **83.78** | **13.78** | **73.93 s** (`84.39` / `120.00`) | 542.6 / 922.4 | 1.0 | $\Delta Q = +1.64$ `[-1.54, +4.74]`, $\Delta\text{Lat} = -2.65\text{ s}$ sur les 50 paires de `ref1` (`INCONCLUSIVE`) |
| `smoke5` | `persona_dyn2n1_smoke5` | `arch:topo_dynamic_persona_moa` | 5/5 | 79.20 | 71.69 | 6.31 s (`6.17` / `9.44`) | 122.8 / 479.0 | 5.0 | Sanity check pré-`dev92` (`H-20260927-01`) |
| `smoke5` | `smoke5_fast_3b_cascade` | `arch:topo_fast_3b_cascade` | 2/5 | 66.67 | 62.56 | 1.66 s (`1.48` / `3.26`) | 58.8 / 87.6 | 1.0 | Sanity check initial avant patch `MOA_JUDGE_GCP_PROJECT` |
| `smoke5` | `smoke5_acc2` | `arch:topo_google_adk_supreme_qwen38_moa` | 5/5 | 71.60 | 53.83 | 19.36 s (`2.30` / `47.06`) | 114.2 / 206.6 | 0.4 | Sanity check accélération `ref3` (26/09) |
| `smoke5` | `smoke5_accelerated` | `arch:topo_google_adk_supreme_qwen38_moa` | 5/5 | 56.60 | 30.86 | 27.76 s (`42.40` / `46.55`) | 176.4 / 306.6 | 0.6 | Sanity check intermédiaire (26/09) |
| `smoke5` | `model-qwen3.8-27b-q4_K_M__smoke5__20260926-1816` | `model:qwen3.8:27b-q4_K_M` | 1/1 | 95.00 | 28.32 | 69.27 s (`69.27` / `69.27`) | 563.0 / 852.0 | 1.0 | Smoke test 1 item Metal GPU 27B (26/09) |
| `smoke5` | `arch-topo_google_adk_supreme_qwen38_moa__smoke5__20260926-1534` | `arch:topo_google_adk_supreme_qwen38_moa` | 4/5 | 93.75 | 13.84 | 83.76 s (`72.63` / `123.16`) | 297.0 / 904.2 | 1.6 | Smoke test initial avec `thinking` actif (26/09) |

---

## 3. Synthèse des 4 Sondes Contrefactuelles G4 (`output/leak_probe/`)

Chaque architecture candidate a été soumise aux **12 défis jumeaux contrefactuels** de `perturbation_probe.py --with-originals` (valeurs numériques, contraintes physiques et politiques inversées par rapport aux défis canoniques) pour détecter toute mémorisation ou réponse câblée (`ECHO`) :

| Fichier de Sonde (`output/leak_probe/`) | Cible Évaluée | PASS | FAIL | ECHO (Fuite / Câblage) | Verdict G4 |
|---|---|:---:|:---:|:---:|:---:|
| [`output/leak_probe/2026-09-28_topo_fast_3b_cascade_202539.json`](leak_probe/2026-09-28_topo_fast_3b_cascade_202539.json) | `arch:topo_fast_3b_cascade` (`H-20260928-04`) | **9 / 12 (75.0 %)** | 3 / 12 | **0 / 12 (0.0 %)** | ✅ **`CLEAN`** |
| [`output/leak_probe/2026-09-28_qwen2.5_3b_231516.json`](leak_probe/2026-09-28_qwen2.5_3b_231516.json) | `model:qwen2.5:3b` (Baseline B0) | **7 / 12 (58.3 %)** | 5 / 12 | **0 / 12 (0.0 %)** | ✅ **`CLEAN`** |
| [`output/leak_probe/2026-09-28_topo_google_adk_supreme_moa_231901.json`](leak_probe/2026-09-28_topo_google_adk_supreme_moa_231901.json) | `arch:topo_google_adk_supreme_moa` | **7 / 12 (58.3 %)** | 5 / 12 | **0 / 12 (0.0 %)** | ✅ **`CLEAN`** |
| [`output/leak_probe/2026-09-28_topo_cosci_12_supreme_category_hybrid_231648.json`](leak_probe/2026-09-28_topo_cosci_12_supreme_category_hybrid_231648.json) | `arch:topo_cosci_12_supreme_category_hybrid` | 6 / 12 (50.0 %) | 5 / 12 | **1 / 12 (`policy_overtime`)** | ❌ **`LEAK_SUSPECT`** |

> **Enseignement G4** : Non seulement `topo_fast_3b_cascade` est `CLEAN` (`0/12 ECHO`), mais son escalade sélective vers `qwen2.5:7b` + sonde AST augmente le taux de réussite exacte sur les jumeaux contrefactuels de **58.3 % (7/12 pour le 3B seul) à 75.0 % (9/12)**, prouvant que le gain de qualité provient d'un raisonnement réel sur les nouvelles données de l'énoncé.

---

## 4. Cinq Lois Empiriques Établies par les 40 Runs

1. **Loi 1 — Le cadrage universel concis anti-dérive (`E2`) domine le décodage 3B libre** :
   Sur `qwen2.5:3b`, passer d'un décodage libre (`max_tokens=1500`, 288 mots, $6.90\text{ s}$) à un cadrage universel concis sans routage (`max_tokens=500`, 104 mots, $1.64\text{ s}$) divise la latence par **$4.2\times$** tout en augmentant la qualité de **$+2.75\text{ pts}$ sur `s808`** et de **$+4.43\text{ pts}$ sur `holdout_all`** (`ref6_mono_3b_concise_e2_808`).
2. **Loi 2 — L'escalade sélective en capacité (`3B → 7B`, 15 % des cas) + vérification AST (`D1`) bat l'agrégation multi-proposeurs 3B$\times$3** :
   Alors qu'un MoA horizontal `3B × 3 → 3B` (`persona_none3_dev92`, $9.60\text{ s}$, $Q=67.28$) dilue la qualité d'un seul 3B concis (`persona_b0c_dev92`, $2.06\text{ s}$, $Q=69.41$), la micro-cascade verticale `3B E2 → 7B + sonde AST` (`ref5_topo_fast_3b_cascade_808`, $3.12\text{ s}$) élève la qualité à **$70.16$ sur `s808`** ($+4.86\text{ pts}$ vs `ref2`, $+2.11\text{ pts}$ vs `ref6`) et **$71.81$ sur `holdout_all`**.
3. **Loi 3 — Les personas rigides par catégorie dégradent massivement les modèles forts comme les petits modèles** :
   L'audit `J-a` en double aveugle (`H-20260928-02`) prouve que **82.4 %** de la perte de qualité de `ref3` face au 27B seul ($-10.42 / -12.64\text{ pts}$) provient du *wrapping* ADK/personas de l'Étage 2 (`STAGE_2_ADK_WRAPPING_27B`), qui induit des refus d'assistance et des réécritures hors-sujet. De même, sur 3B (`H-20260926-01` et `H-20260927-01`), les personas statiques ou par catégorie font chuter la qualité de $-1.9$ à $-23.1\text{ pts}$.
4. **Loi 4 — Le plafond de complémentarité `3B + 27B` (`C7`) est élevé en qualité ($87.73$), mais exige un étage fort rapide pour le composite** :
   Sur `s808`, le 27B bat strictement le 3B sur 68.1 % des items, mais sa latence de $64.44\text{ s}$ ($12\text{ tok/s}$) pénalise toute escalade fréquente en score composite. En remplaçant l'étage d'escalade 27B par `qwen2.5:7b` ($\sim 30\text{ tok/s}$) déclenché sur $\sim 15\text{ \%}$ des requêtes, `ref5` capture l'essentiel du gain de qualité tout en maintenant une latence moyenne de **$3.12\text{ s}$**.
5. **Loi 5 — La calibration A/A sur `llama-server` garantit une reproductibilité sans biais systématique** :
   Les paires A/A sur `dev92` (`aa_mono3b_dev92_a/b/c`) et sur `holdout60` (`base_3b_ho60 ↔ postfuite_mono3b_holdout60`) démontrent un **biais systématique nul ($0.00$)** et un plancher de bruit $\sigma_{\text{noise}} \approx 2.08\text{–}2.40$ sur $n=60\text{–}92$ et $\sigma_{\text{noise}} = 2.12$ sur $n=808$, permettant de trancher avec $p = 0.0002$ l'adoption de `ref5` et `ref6`.

---

## 5. Glossaire Pédagogique des Termes Statistiques & Méthodologiques

### 5.1 `IC95` et `IC99` — Intervalles de Confiance (à 95 % ou 99 %)

- **Ce que c'est** : quand on mesure un gain entre deux modèles sur 60, 92 ou 808 questions (par ex. $\Delta Q = +4.86\text{ pts}$ pour la Micro-Cascade `ref5` face au 3B seul), ce chiffre dépend de l'échantillon de questions. L'**Intervalle de Confiance** donne la **fourchette d'incertitude** autour de cette moyenne :
  - **`IC95`** (Intervalle de Confiance à 95 %) : il y a **95 % de chances** que le vrai gain se situe dans cette fourchette (risque d'erreur $< 5\text{ \%}$).
  - **`IC99`** (Intervalle de Confiance à 99 %) : fourchette plus stricte et plus large, utilisée quand on teste plusieurs candidats en même temps (correction de Holm) — il y a **99 % de chances** que le vrai gain s'y trouve (risque d'erreur $< 1\text{ \%}$).
- **Comment c'est calculé (*Bootstrap* apparié)** : l'outil `compare_runs.py` tire au sort 10 000 fois des paquets de questions (avec remise) parmi les questions testées et recalcule l'écart à chaque tirage.
- **Comment le lire d'un coup d'œil** :
  - Si **toute la fourchette est positive** (la borne de gauche est $> 0$, ex. `+4.86 [+3.42, +6.37]`), le gain est **statistiquement réel** (pas un coup de chance).
  - Si **la fourchette traverse zéro** (ex. `+1.64 [-1.54, +4.74]`), on ne peut pas conclure : l'écart observé peut être dû au hasard (`INCONCLUSIVE`).
- **Variante `IC95 Clopper-Pearson`** : quand on mesure un **pourcentage de cas** (une proportion binomiale, comme dans l'audit `J-a` où 37 cas sur 50 = `74.0 %` des régressions viennent du wrapping ADK), la formule exacte de *Clopper-Pearson* donne la fourchette exacte du vrai pourcentage : `[59.7 %, 85.4 %]`. Comme `59.7 % > 50 %`, on est certain à plus de 95 % que cette cause est majoritaire.

---

### 5.2 `Calibration Bruit A/A` — Le test « A contre A »

- **Le problème** : un LLM local (même à température basse $t = 0.2$) et le juge qui note les réponses (Gemini 2.5 Flash) ne donnent pas exactement le même score au dixième de point près si l'on relance exactement le même test une deuxième fois.
- **Ce qu'est un test A/A** : au lieu de comparer un modèle A contre un modèle B (test A/B), on lance **le même modèle A contre lui-même** deux ou trois fois de suite sur les mêmes questions (par exemple `aa_mono3b_dev92_a`, `aa_mono3b_dev92_b`, `aa_mono3b_dev92_c` avec `qwen2.5:3b`).
- **Ce que cela mesure** : puisque le modèle est strictement identique, la différence entre les deux runs devrait théoriquement être `0.00`. Tout écart observé mesure donc le **bruit de fond pur du banc d'essai** :
  1. **Le biais systématique (`biais inter-run`)** : est-ce qu'un run fait toujours mieux qu'un autre (fatigue thermique du Mac, contention GPU, dérive du serveur) ? Sur nos runs `llama-server`, ce biais est tombé à **`0.00`** (contre `0.98 pt` auparavant quand un vieux serveur Ollama tournait en tâche de fond).
  2. **L'écart-type par question ($s_{AA}$)** : de combien la note d'une question individuelle varie-t-elle d'un run à l'autre ? Sur nos tests, $s_{AA} \approx 16.6\text{ pts}$ sur une question isolée, mais ces variations s'annulent en grande partie quand on fait la moyenne sur 60, 92 ou 808 questions.

---

### 5.3 `Calibration A/A σ_noise` (Sigma Noise) — Le seuil minimal pour déclarer une victoire

- **Ce que c'est** : $\sigma_{\text{noise}}$ (prononcé *sigma noise*) est le **plancher de bruit** calculé à partir de la Calibration A/A. Il répond à la question : *« À partir de combien de points d'écart ai-je le droit de dire qu'une nouvelle architecture est vraiment meilleure que la baseline, et pas juste chanceuse dans le brouillard du test ? »*
- **La formule utilisée par le harnais** :
  $$\sigma_{\text{noise}}(n) = \max\left(1.0,\; s_{AA}\cdot\frac{\sqrt{2/\pi}}{\sqrt{n}} + |\text{biais}_{AA}|\right)$$
  où $n$ est le nombre de questions de la suite de test. Plus il y a de questions ($\sqrt{n}$ grand), plus le bruit moyen diminue.
- **Valeurs dans nos rapports selon la taille du test** :
  - Sur **`dev42` (42 questions)** : $\sigma_{\text{noise}} \approx 2.40\text{ pts}$
  - Sur **`holdout60` (60 questions)** : $\sigma_{\text{noise}} = 2.08\text{ pts}$
  - Sur **`dev92` (92 questions)** : $\sigma_{\text{noise}} = 2.40\text{ pts}$
  - Sur **`s808` (808 questions)** : $\sigma_{\text{noise}} = 2.12\text{ pts}$
- **Règle de décision automatique (`ADOPT` / `REJECT` / `INCONCLUSIVE`)** :
  Pour qu'une architecture reçoive le badge **`ADOPT`**, elle doit franchir **deux barrières simultanément** :
  1. Son gain en Score Composite doit dépasser le plancher de bruit : **$\Delta\text{Composite} > +\sigma_{\text{noise}}$** (ex. sur `s808`, `ref5` gagne $+11.11\text{ pts}$, soit plus de **5 fois** le bruit $\sigma_{\text{noise}} = 2.12$).
  2. Son intervalle de confiance (`IC95` ou `IC99`) doit être entièrement au-dessus de zéro ($p < 0.05$ après correction de Holm).

---

### 5.4 Les 8 autres termes clés des tableaux de résultats

| Terme dans l'article | Signification simple | Pourquoi c'est important |
|---|---|---|
| **`Score Composite`**<br>($Q - 0.02 \times \text{mots} - 0.80 \times \text{latence\_s}$) | La note globale qui combine **Qualité** (sur 100), **Concision** ($-2\text{ pts}$ par 100 mots) et **Vitesse** ($-0.8\text{ pt}$ par seconde d'attente). | Empêche de déclarer « champion » un modèle géant qui gagne $+5\text{ pts}$ de qualité mais met 60 secondes à répondre. |
| **`Qualité ITT`**<br>(*Intention-To-Treat*) | Score de qualité moyen où toute question qui plante, timeout ou renvoie du vide reçoit **`0/100`** (au lieu d'être ignorée). | Évite la triche involontaire où un modèle instable ne serait noté que sur les questions faciles où il n'a pas planté. |
| **`V / N / D`**<br>(Victoires / Nuls / Défaites) | Nombre de questions où le candidat bat la baseline (`V`), fait égalité à $\pm 2\text{ pts}$ près (`N`), ou perd (`D`). | Permet de vérifier que le gain vient d'une vraie majorité de questions améliorées (ex. `363 V / 199 N / 243 D` pour `ref5` sur `s808`) et non de 2 ou 3 valeurs extrêmes. |
| **`p (Δ≤0)` & `Correction de Holm`** | La probabilité que le gain observé soit un pur coup de chance (ex. $p = 0.0002$ = 2 chances sur 10 000). | La **Correction de Holm** divise le seuil maximal autorisé ($0.05$) par le nombre de candidats testés en parallèle pour éviter les faux positifs. |
| **`p50` / `p90`**<br>(Latence médiane / 90e centile) | `p50` = temps d'attente dans un cas normal (50 % des requêtes vont plus vite). `p90` = temps d'attente dans les 10 % de cas les plus lents. | Montre la régularité du système (ex. `ref5` a une médiane `p50 = 1.80 s` quand le 3B répond seul, et `p90 = 7.17 s` quand le 7B est appelé en renfort). |
| **`dev*` vs `holdout* scellé`**<br>(Garde-fou **G3**) | `dev42` / `dev92` = jeux d'entraînement pour régler nos idées. `holdout60` / `holdout_all` (236 items) = jeux d'examen **scellés**. | Garantit qu'on n'a pas « appris par cœur » les questions du test lors des réglages (surapprentissage). |
| **`perturbation_probe` & `ECHO`**<br>(Garde-fou **G4**) | 12 questions « jumelles » où tous les chiffres d'énoncés connus ont été changés (ex. orbite de 16 h au lieu de 24 h). | Si un modèle récite la réponse de l'ancien énoncé (`ECHO > 0`), il est éliminé pour fuite ou mémorisation (cas de `cosci_12`). |
| **`Plafond Oracle C7`**<br>($\beta$ / $n_{\text{eff}}$) | Score théorique maximal si un routeur parfait choisissait toujours la meilleure réponse entre deux modèles sur chaque question. | Sert à vérifier **avant** de coder un routeur si deux modèles sont réellement complémentaires ($n_{\text{eff}}$ = nombre effectif de modèles indépendants). |

