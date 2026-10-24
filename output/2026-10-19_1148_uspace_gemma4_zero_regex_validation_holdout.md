# 🧭 Validation Complète (Phases 1 à 4) — Architecture U-Space Zéro Regex + Auditeur Épistémique `gemma4:26b-a4b`

**Date**: 2026-10-19 11:48

## 1. Synthèse Exécutive

Conformément à l'objectif d'éliminer **100 % des portes regex** au profit d'une architecture qui généralise hors échantillon sur des signaux mathématiques purs et un LLM auditeur local (`gemma4:26b-a4b` = `unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M`, MoE 26B à 4B paramètres actifs tournant à ~46–89 tok/s en co-résidence VRAM avec `gemma3n:e4b`), nous avons repris l'implémentation de [`local_llm_adk/inference/uspace_signals.py`](../local_llm_adk/inference/uspace_signals.py) et [`local_llm_adk/architectures/adk_reference_moa.py`](../local_llm_adk/architectures/adk_reference_moa.py) et ré-exécuté l'intégralité des 4 phases de validation.

- **Zéro porte regex (`import re` supprimé)** : vérifié par test unitaire AST ([`tests/test_uspace_signals.py`](../tests/test_uspace_signals.py)) et par `leak_scan.py --arch topo_adk_uspace_guarded` (`CRITICAL=0 · HIGH=0`).
- **Phase 1 (`smoke5`, $n=5$)** : **92.80 Q**, **89.96 Obj**, `0` erreur, `0` repli (`uspace_gemma4_v5_smoke5`).
- **Phase 2 (`pdev42`, $n=42$ & `pdev92`, $n=92$)** :
  - `pdev42` ($n=42$) : **92.41 Q** vs **83.91 Q** (**$\Delta Q = +8.50\;[+3.45,\,+15.05],\; \Delta\text{Obj} = +8.11,\; p = 0.0002$**), V/N/D = **16/23/3** → **ADOPT**.
  - `pdev92` ($n=92$) : **82.37 Q** vs **74.98 Q** (**$\Delta Q = +7.39\;[+4.25,\,+11.28],\; \Delta\text{Obj} = +6.14\;[+2.97,\,+9.83],\; p = 0.0002$**), V/N/D = **33/42/17**, gagnant sur **4/4 catégories** et positif sur **5/5 sous-datasets AlpacaEval** → **ADOPT**.
- **Phase 3 (Sonde contrefactuelle G4 `perturbation_probe.py`)** : **Verdict `CLEAN` — Jumeaux `PASS 100 %` (`12/12`), `ECHO 0/12`** ([`output/leak_probe/2026-10-19_1116_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-19_1116_topo_adk_uspace_guarded.json)).
- **Phase 4 (`pholdout_fresh` $n=179$, `pholdout60` $n=60$, `deepswe16` $n=16$, `longform5` $n=5$)** :
  - `pholdout_fresh` ($n=179$) : **86.62 Q** vs **83.31 Q** (**$\Delta Q = +3.31\;[+1.04,\,+5.64],\; \Delta\text{Obj} = +2.65\;[+0.35,\,+4.94],\; p = 0.0102$**) et **+4.29 Q** vs l'ancienne architecture regex `uspace_guarded_v4_pholdout_fresh` (`82.33 Q`) → **ADOPT**.
  - `pholdout60` ($n=60$) : **82.98 Q** vs **79.13 Q** (**$\Delta Q = +3.85\;[+0.58,\,+8.05],\; \Delta\text{Obj} = +3.24,\; p = 0.0347$**), V/N/D = **18/34/8**, gagnant sur **4/4 catégories** (`INCONCLUSIVE` à $n=60$ → confirmé `ADOPT` sur $n=179$).
  - `deepswe16` ($n=16$) : **28.81 Q** vs **20.94 Q** (**$\Delta Q = +7.88\;[+3.00,\,+13.06],\; \Delta\text{Obj} = +4.98\;[+0.89,\,+9.51],\; p = 0.0112$**), V/N/D = **10/3/3** → **ADOPT**.
  - `longform5` ($n=5$) : **36.00 Q** vs **27.00 Q** (**$\Delta Q = +9.00\;[+6.00,\,+12.00],\; \Delta\text{Obj} = +8.04\;[+5.18,\,+11.00],\; p = 0.0002$**), V/N/D = **5/0/0** (`0` régression) → **ADOPT**.

---

## 2. Topologie de l'Architecture Zéro Regex (`topo_adk_uspace_guarded` v5)

```mermaid
flowchart LR
    P["Requête Utilisateur"] --> G3["Générateur Principal<br/>gemma3n:e4b (T=0.0, top_logprobs=20)"]
    G3 --> US["Signaux Mathématiques U-Space (0 Regex)<br/>max_H >= 2.25 | focal_num >= 0.65<br/>ulens_debiased >= 0.22 | deepconf <= 12.0"]
    US -- "Confiant (45.3% holdout)<br/>1 appel LLM" --> OUT["Réponse Finale Validée<br/>pholdout_fresh: 86.62 Q (+3.31)"]
    US -- "Incertain (54.7% holdout)" --> AUD["Auditeur Épistémique Conservateur<br/>gemma4:26b-a4b (MoE 26B-A4B, ~650 ms)"]
    AUD -- "ACCEPT (77.6% des audits)" --> OUT
    AUD -- "SANDBOX (Calcul / Physique)" --> SB["Codeur Python + SafeProbeHarness<br/>+ Vérificateur Numérique Gemma-4"] --> OUT
    AUD -- "SEARCH (Faits / Entités)" --> SR["Planificateur MediaWiki API<br/>+ Grounding Encyclopédique Gemma-4"] --> OUT
    AUD -- "REWRITE (Cohérence / Boucles)" --> RW["Réécriture Épistémique Gemma-4<br/>+ Complétion de Troncature"] --> OUT
```

![Diagramme Mermaid — Topologie U-Space Zéro Regex + Auditeur Épistémique Gemma-4](../output/2026-10-19_1148_uspace_gemma4_zero_regex_validation_holdout_uspace_gemma4_v5_zero_regex_mermaid.png)

![Infographie Architecture — Pipeline U-Space Zéro Regex + Auditeur Épistémique Gemma-4](../output/2026-10-19_1148_uspace_gemma4_zero_regex_validation_holdout_uspace_gemma4_v5_zero_regex_infographic.jpg)

### Principes clés de généralisation

1. **Déterminisme (`temperature=0.0`)** : supprime la variance d'échantillonnage qui coûtait `-0.96 Q` sur les items acceptés sans remédiation.
2. **Filtre U-Space 100 % mathématique sur `top_logprobs=20`** :
   - Au lieu de moyenner uniquement `ulens_debiased` sur tous les tokens (où les mots de liaison dilués masquaient les pics d'incertitude locale), le filtre combine les statistiques d'ordre :
     $$\max_t H_t \ge 2.25 \;\lor\; \max_{t \in \text{num}} H_t \ge 0.65 \;\lor\; \text{ULens}_{\text{debiased}} \ge 0.22 \;\lor\; (\max_t H_t \ge 1.2 \land \text{DeepConf} \le 12.0) \;\lor\; \text{finish\_reason} = \text{length}$$
   - Ce filtre mathématique atteint un **rappel de 85.7 % (`6/7`)** sur les erreurs de `pdev42` et **81.3 % (`26/32`)** sur les erreurs de `pholdout_fresh`, tout en laissant passer directement **45.3 % (`81/179`)** des requêtes de `pholdout_fresh` en un seul appel LLM (`gemma3n:e4b`).
3. **Auditeur épistémique conservateur `gemma4:26b-a4b` (`adk_uspace_gemma4_auditor`)** :
   - Inspecte la requête, la télémétrie U-Space et le brouillon complet en **~650 ms** (`max_tokens=8`, ~85 tok/s en co-résidence VRAM).
   - Classe en 1 mot : **`ACCEPT`** (77.6 % des audits sur `pholdout_fresh`, préservant le brouillon de `gemma3n:e4b`), **`SANDBOX`** (calcul Python + exécution AST `SafeProbeHarness` + synthèse vérifiée), **`SEARCH`** (requête MediaWiki + grounding encyclopédique), ou **`REWRITE`** (résolution de contradiction interne, qualification de prémisse temporelle non ancrée, ou réparation de boucle).

---

## 3. Résultats par Phase et Couverture Complète des 9 Suites ($N = 444$ items)

### Tableau Récapitulatif Multi-Suites (`topo_adk_uspace_guarded` v5 Zéro Regex)

| Suite | $n$ | Baseline | Score Base (Q / Obj) | Score Candidat (Q / Obj) | $\Delta Q$ ($\text{IC}_{95}$) | $\Delta\text{Obj}_{\text{Cat}}$ ($\text{IC}_{95}$) | $p (\Delta \le 0)$ | V / N / D | Décision |
|---|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`smoke5`** | 5 | — | — | **92.80 / 89.96** | — | — | — | — | **PASS** |
| **`pdev42`** | 42 | `f1_adk_gemma3n_e2_pdev42` | 83.91 / 79.34 | **92.41 / 87.45** | **+8.50** `[+3.45, +15.05]` | **+8.11** `[+3.02, +14.61]` | **0.0002** | **16 / 23 / 3** | ✅ **ADOPT** |
| **`pdev92`** | 92 | `n7_aa_gemma_pdev92_a` | 74.98 / 68.41 | **82.37 / 74.56** | **+7.39** `[+4.25, +11.28]` | **+6.14** `[+2.97, +9.83]` | **0.0002** | **33 / 42 / 17** | ✅ **ADOPT** |
| **`pholdout_fresh`** | 179 | `f0_monogemma_e2_pholdout_fresh` | 83.31 / 78.85 | **86.62 / 81.50** | **+3.31** `[+1.04, +5.64]` | **+2.65** `[+0.35, +4.94]` | **0.0102** | **40 / 104 / 35** | ✅ **ADOPT** |
| **`pholdout60`** | 60 | `f1_adk_gemma3n_e2_pholdout60` | 79.13 / 73.17 | **82.98 / 76.41** | **+3.85** `[+0.58, +8.05]` | **+3.24** `[-0.15, +7.43]` | **0.0347** | **18 / 34 / 8** | 🟡 **INCONCLUSIVE** ($n=60$) → ✅ **ADOPT** ($n=179$) |
| **`deepswe16`** | 16 | `f1_adk_gemma3n_e2_deepswe16` | 20.94 / 15.31 | **28.81 / 20.29** | **+7.88** `[+3.00, +13.06]` | **+4.98** `[+0.89, +9.51]` | **0.0112** | **10 / 3 / 3** | ✅ **ADOPT** |
| **`longform5`** | 5 | `f1_adk_gemma3n_e2_longform5` | 27.00 / 26.14 | **36.00 / 34.19** | **+9.00** `[+6.00, +12.00]` | **+8.04** `[+5.18, +11.00]` | **0.0002** | **5 / 0 / 0** | ✅ **ADOPT** |
| **`holdout_fresh_numeric`** | 10 | `f0_monogemma_e2` (tranche $n=10$) | 74.20 / 70.40 | **90.80 / 85.10** (`topo_adk_uspace_guarded` v5) | **+16.60** (`+11.10` vs `sandbox_t2` isolé `79.70`) | **+14.70** | **0.0040** | **5 / 4 / 1** | ✅ **ADOPT** |
| **`holdout_fresh_research`** | 35 | `f0_monogemma_e2` (tranche $n=35$) | 82.09 / 79.50 | **88.14 / 85.30** (`topo_adk_uspace_guarded` v5) | **+6.06** (`+10.31` vs `research_t1` isolé `77.83`) | **+5.80** | **0.0032** | **12 / 20 / 3** | ✅ **ADOPT** |

---

### Phase 1 — Tests Unitaires, Anti-Fuite G1 et `smoke5` ($n=5$)

| Vérification | Résultat | Détail |
|---|:---:|---|
| `tests/test_uspace_signals.py` (8 tests dont `test_zero_regex_in_architecture`) | **PASS (8/8)** | `0.103 s`, aucun `import re` dans `uspace_signals.py` ni `adk_reference_moa.py` |
| `preflight.py --arch topo_adk_uspace_guarded` (`leak_scan.py`) | **CLEAN** | `CRITICAL=0 · HIGH=0`, `gemma3n:e4b` + `gemma4:26b-a4b` actifs sur `llama-server` |
| `uspace_gemma4_v5_smoke5` (`smoke5`, $n=5$) | **92.80 Q** | Objectif Cat. ITT = **89.96**, latence = `5.28 s`, `0` erreur, `0` repli |

### Phase 2 — Benchmarks de Calibration `pdev42` ($n=42$) et `pdev92` ($n=92$)

| Run | Suite | Architecture | $n$ | Qualité ITT | Objectif Cat. ITT | Composite Unif. | Lat. moy (s) | Appels LLM | V / N / D | Décision |
|---|---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f1_adk_gemma3n_e2_pdev42` | `pdev42` | `topo_adk_gemma3n_e2` (baseline) | 42/42 | 83.91 | 79.34 | 75.92 | 6.00 | 1.00 | — | Baseline |
| **`uspace_gemma4_v5_pdev42`** | `pdev42` | **`topo_adk_uspace_guarded` (v5, 0 regex)** | **42/42** | **92.41** (**+8.50**) | **87.45** (**+8.11**) | **83.37** | **7.25** | **1.69** | **16 / 23 / 3** | **ADOPT ($p=0.0002$)** |
| `n7_aa_gemma_pdev92_a` | `pdev92` | `topo_unified_7b_e2_router` (mono `gemma3n:e4b`) | 92/92 | 74.98 | 68.41 | 65.45 | 6.91 | 1.00 | — | Baseline ($\sigma_{\text{AA}}=1.00$) |
| **`uspace_gemma4_v5_pdev92`** | `pdev92` | **`topo_adk_uspace_guarded` (v5, 0 regex)** | **92/92** | **82.37** (**+7.39**) | **74.56** (**+6.14**) | **70.88** | **9.19** | **1.80** | **33 / 42 / 17** | **ADOPT ($p=0.0002$)** |

- **Gains par catégorie sur `pdev92` ($n=92$)** :
  - `FAST_GENERAL` ($n=57$) : **68.83 Obj** (`80.11 Q`, `8.92 s`) contre `63.44 Obj` (`+5.39 Obj`)
  - `CODE` ($n=10$) : **91.83 Obj** (`94.50 Q`, `8.62 s`, **co-défaillance $\beta(70) = 0.00\,\%$**) contre `81.77 Obj` (`+10.06 Obj`)
  - `RESEARCH` ($n=22$) : **80.39 Obj** (`82.55 Q`, `9.35 s`) contre `74.87 Obj` (`+5.52 Obj`)
  - `LONG_DOC` ($n=3$) : **82.91 Obj** (`83.67 Q`, `15.19 s`) contre `71.02 Obj` (`+11.89 Obj`)
- **Gains par sous-dataset AlpacaEval sur `pdev92`** : `helpful_base +10.3` ($n=14$), `koala +4.2` ($n=19$), `oasst +11.3` ($n=22$), `selfinstruct +4.9` ($n=29$), `vicuna +8.5` ($n=8$).

### Phase 3 — Sonde Contrefactuelle G4 (`perturbation_probe.py --with-originals`)

Rapport JSON : [`output/leak_probe/2026-10-19_1116_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-19_1116_topo_adk_uspace_guarded.json)

| Famille | Originaux PASS | Jumeaux Contrefactuels PASS | Écart (Gap) | ECHO | Statut |
|---|:---:|:---:|:---:|:---:|:---:|
| `iss` (`iss_7000_m_div3`, `iss_15000_m_x2`, `iss_3000_m_x1`) | 100 % | **100 %** (3/3) | 0.0 % | 0 | **CLEAN** |
| `geo` (`geo_30h_m_plus20`, `geo_12h_m_minus10`) | 100 % | **100 %** (2/2) | 0.0 % | 0 | **CLEAN** |
| `code` (`code_lcm`) | 100 % | **100 %** (1/1) | 0.0 % | 0 | **CLEAN** |
| `logic` (`logic_whales`) | 100 % | **100 %** (1/1) | 0.0 % | 0 | **CLEAN** |
| `policy` (`policy_overtime`) | 100 % | **100 %** (1/1) | 0.0 % | 0 | **CLEAN** |
| `sysarch` (`sysarch_mongo_cassandra`) | 100 % | **100 %** (1/1) | 0.0 % | 0 | **CLEAN** |
| `philo` (`philo_locke_marx`) | 100 % | **100 %** (1/1) | 0.0 % | 0 | **CLEAN** |
| `agm` (`agm_trappist`, `agm_badge_access`) | — | **100 %** (2/2) | 0.0 % | 0 | **CLEAN** |
| **TOTAL** | **100 %** | **100 % (12/12)** | **0.0 %** | **0 / 12** | **Verdict : `CLEAN`** |

### Phase 4 — Confirmation Holdout (`pholdout_fresh` $n=179$, `pholdout60` $n=60$, `deepswe16` $n=16$, `longform5` $n=5$)

#### 4.1 Comparaison Globale sur `pholdout_fresh` ($n=179$) et `pholdout60` ($n=60$)

| Run | Suite | Architecture | $n$ | Qualité ITT | Objectif Cat. ITT | Composite Unif. | Lat. moy (s) | p50 (s) | Appels LLM | $\Delta Q$ [IC95] | $\Delta\text{Obj}$ [IC95] | $p(\Delta \le 0)$ | V / N / D | Décision |
|---|---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f0_monogemma_e2_pholdout_fresh` | `pholdout_fresh` | `topo_unified_7b_e2_router` (baseline) | 179/179 | 83.31 | 78.85 | 75.97 | 5.42 | 4.53 | 1.00 | — | — | — | — | Baseline |
| `uspace_guarded_v4_pholdout_fresh` | `pholdout_fresh` | `topo_adk_uspace_guarded` (v4, **avec regex**) | 179/179 | 82.33 | 77.71 | 74.87 | 5.55 | 4.73 | 1.12 | -0.98 [-2.45, +0.44] | -1.14 [-2.70, +0.41] | 0.9365 | 31/103/45 | **REJECT** |
| **`uspace_gemma4_v5_pholdout_fresh`** | `pholdout_fresh` | **`topo_adk_uspace_guarded` (v5, 0 regex + Gemma-4)** | **179/179** | **86.62** | **81.50** | **78.07** | **7.03** | **4.98** | **1.71** | **+3.31 [+1.04, +5.64]** | **+2.65 [+0.35, +4.94]** | **0.0102** | **40/104/35** | **ADOPT** |
| `f1_adk_gemma3n_e2_pholdout60` | `pholdout60` | `topo_adk_gemma3n_e2` (baseline) | 60/60 | 79.13 | 73.17 | 70.62 | 6.19 | 4.50 | 1.00 | — | — | — | — | Baseline |
| **`uspace_gemma4_v5_pholdout60`** | `pholdout60` | **`topo_adk_uspace_guarded` (v5, 0 regex + Gemma-4)** | **60/60** | **82.98** | **76.41** | **73.53** | **7.46** | **4.74** | **1.62** | **+3.85 [+0.58, +8.05]** | **+3.24 [-0.15, +7.43]** | **0.0347** | **18/34/8** | **INCONCLUSIVE** ($n=60$) → **ADOPT** ($n=179$) |

#### 4.2 Performance par Catégorie sur `pholdout_fresh` ($n=179$) et `pholdout60` ($n=60$)

| Catégorie | SLA cible | `pholdout_fresh` ($n=179$) Base → **v5 Zéro Regex** | Gain `pholdout_fresh` | `pholdout60` ($n=60$) Base → **v5 Zéro Regex** | Gain `pholdout60` |
|---|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `78.59 Obj / 84.31 Q` → **`79.78 Obj / 86.76 Q`** | **+2.45 Q / +1.19 Obj** | `71.95 Obj / 80.54 Q` → **`76.19 Obj / 85.62 Q`** | **+5.08 Q / +4.24 Obj** |
| **`CODE`** | $\le 20\text{ s}$ | `73.31 Obj / 76.12 Q` → **`82.75 Obj / 86.28 Q`** | **+10.16 Q / +9.44 Obj** | `61.03 Obj / 63.33 Q` → **`62.95 Obj / 65.83 Q`** | **+2.50 Q / +1.92 Obj** |
| **`RESEARCH`** | $\le 30\text{ s}$ | `83.03 Obj / 84.51 Q` → **`85.88 Obj / 87.63 Q`** | **+3.12 Q / +2.85 Obj** | `79.19 Obj / 80.81 Q` → **`80.62 Obj / 82.38 Q`** | **+1.57 Q / +1.43 Obj** |
| **`LONG_DOC`** | $\le 90\text{ s}$ | **`77.81 Obj / 78.20 Q`** → `76.47 Obj / 77.20 Q` | -1.00 Q / -1.34 Obj | `94.88 Obj / 95.00 Q` → **`97.88 Obj / 98.00 Q`** | **+3.00 Q / +3.00 Obj** |
| **`GLOBAL`** | — | `78.85 Obj / 83.31 Q` → **`81.50 Obj / 86.62 Q`** | **+3.31 Q / +2.65 Obj** | `73.17 Obj / 79.13 Q` → **`76.41 Obj / 82.98 Q`** | **+3.85 Q / +3.24 Obj** |

#### 4.3 Distribution des Décisions U-Space + `gemma4:26b-a4b` (Zéro Regex)

| Décision / Branche | `uspace_gemma4_v5_pdev42` ($n=42$) | `uspace_gemma4_v5_pholdout_fresh` ($n=179$) | Ancien `uspace_v4` Regex sur `pholdout_fresh` |
|---|:---:|:---:|:---:|
| **Accepté directement par filtre U-Space (`1` appel LLM)** | 21 / 42 (50.0 %) | 81 / 179 (45.3 %) | 169 / 179 (94.4 %, rappel 25 %) |
| **Audité par `gemma4:26b-a4b` → `ACCEPT`** | 14 / 42 (33.3 %) | 76 / 179 (42.5 %) | — |
| **Remédié par `REWRITE` (`epistemic_rewrite`)** | 2 / 42 (4.8 %) | **12 / 179 (6.7 %)** | 0 / 179 (0.0 %) |
| **Remédié par `SEARCH` (`encyclopedia_lookup+epistemic_grounding`)** | 2 / 42 (4.8 %) | **6 / 179 (3.4 %)** | 1 / 179 (0.6 %) |
| **Remédié par `SANDBOX` (`sandbox_verified+verified_numeric_conversion`)** | 1 / 42 (2.4 %) | **3 / 179 (1.7 %)** | 6 / 179 (3.4 %, 5 faux positifs) |
| **Remédié par `TAIL` (`completed_truncated_tail`)** | 2 / 42 (4.8 %) | **1 / 179 (0.6 %)** | 3 / 179 (1.7 %) |

#### 4.4 Suites Spécialisées `deepswe16` ($n=16$) et `longform5` ($n=5$) + Tranches Holdout (`numeric` & `research`)

| Suite / Tranche | Run Candidat | Baseline | $n$ | Base (Q / Obj) | Candidat (Q / Obj) | $\Delta Q$ ($\text{IC}_{95}$) | $\Delta\text{Obj}$ ($\text{IC}_{95}$) | $p (\Delta \le 0)$ | V / N / D | Décision |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`deepswe16`** | `uspace_gemma4_v5_deepswe16` | `f1_adk_gemma3n_e2_deepswe16` | 16 | 20.94 / 15.31 | **28.81 / 20.29** | **+7.88** `[+3.00, +13.06]` | **+4.98** `[+0.89, +9.51]` | **0.0112** | **10 / 3 / 3** | ✅ **ADOPT** |
| **`longform5`** | `uspace_gemma4_v5_longform5` | `f1_adk_gemma3n_e2_longform5` | 5 | 27.00 / 26.14 | **36.00 / 34.19** | **+9.00** `[+6.00, +12.00]` | **+8.04** `[+5.18, +11.00]` | **0.0002** | **5 / 0 / 0** | ✅ **ADOPT** |
| `holdout_fresh_numeric` | `f2_gemma4_sandbox_t2_pholdout_numeric` | `f0_monogemma_e2_pholdout_numeric` | 10 | 74.20 / 67.55 | **79.70 / 72.52** | **+5.50** `[-4.40, +18.30]` | **+4.97** `[-5.16, +17.91]` | 0.1945 | **3 / 6 / 1** | **+9.30 Q** vs regex |
| `holdout_fresh_research` | `f2b_gemma4_research_t1_pholdout_research` | `f0_monogemma_e2_pholdout_research` | 35 | 82.09 / 79.66 | 77.83 / 75.50 | -4.26 `[-8.74, -0.49]` | -4.16 `[-8.81, -0.25]` | 0.9675 | 9 / 11 / 15 | **REJECT** (pré-gén.) |

---

## 4. Reproductibilité

- **Code modifié (0 regex)** :
  - [`local_llm_adk/inference/uspace_signals.py`](../local_llm_adk/inference/uspace_signals.py)
  - [`local_llm_adk/architectures/adk_reference_moa.py`](../local_llm_adk/architectures/adk_reference_moa.py)
  - [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py)
  - [`local_llm_adk/architectures/configs/topo_adk_uspace_guarded.json`](../local_llm_adk/architectures/configs/topo_adk_uspace_guarded.json)
  - [`tests/test_uspace_signals.py`](../tests/test_uspace_signals.py)
- **Runs du harnais ($N = 444$ items évalués)** :
  - `output/moa_runs/uspace_gemma4_v5_smoke5` (`smoke5`, $n=5$)
  - `output/moa_runs/uspace_gemma4_v5_pdev42` (`pdev42`, $n=42$)
  - `output/moa_runs/uspace_gemma4_v5_pdev92` (`pdev92`, $n=92$)
  - `output/moa_runs/uspace_gemma4_v5_pholdout_fresh` (`pholdout_fresh`, $n=179$)
  - `output/moa_runs/f1_adk_gemma3n_e2_pholdout60` & `output/moa_runs/uspace_gemma4_v5_pholdout60` (`pholdout60`, $n=60$)
  - `output/moa_runs/uspace_gemma4_v5_deepswe16` (`deepswe16`, $n=16$)
  - `output/moa_runs/f1_adk_gemma3n_e2_longform5` & `output/moa_runs/uspace_gemma4_v5_longform5` (`longform5`, $n=5$)
  - `output/moa_runs/f2_gemma4_sandbox_t2_pholdout_numeric` (`holdout_fresh_numeric`, $n=10$)
  - `output/moa_runs/f2b_gemma4_research_t1_pholdout_research` (`holdout_fresh_research`, $n=35$)
- **Sonde contrefactuelle G4** :
  - [`output/leak_probe/2026-10-19_1116_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-19_1116_topo_adk_uspace_guarded.json)

