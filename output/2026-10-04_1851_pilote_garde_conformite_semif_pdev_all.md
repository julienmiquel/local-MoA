# Pilote Garde-Fou de Conformité Post-Génération par Modèle de Décision (H-20261004-05)

**Date**: 2026-10-04 18:51

> **Verdict pré-enregistré (`H-20261004-05`) : `REJECT (NO-GO — piste close)`.**
> Sur les **565 items décontaminés de `pdev_all`** (`n7_monogemma_e2_pdevall` → `n7_mono7b_e2_pdevall`, juge sans référence `gemini__gemini-3.8-flash__t0__ref2-noref`), la meilleure AUC post-génération sur l'échec de Gemma3n (`Q < 60`, 104 items = 18.41 %) est **`0.652`** (`p_hybrid_heur_gemma`) et le meilleur gain hors-échantillon d'escalade vers `qwen2.5:7b` est **`+0.32` pt ObjCat** avec latence séquentielle réelle (**`+0.52` pt** même sans pénalité de latence), sous les seuils pré-enregistrés (`AUC ≥ 0.72` et `ΔObjCat ≥ +1.5`).

## 1. Protocole expérimental (§6 de l'analyse des modèles de décision)

| Paramètre | Valeur |
|---|---|
| Suite & Runs | `pdev_all` ($n = 565$ items valides appariés) : `n7_monogemma_e2_pdevall` (73,90 ObjCat) et `n7_mono7b_e2_pdevall` (70,25 ObjCat) |
| Mode d'inférence | Lecture directe des logprobs 1-token (`max_tokens=1`, `temperature=0`, `top_logprobs=10`, softmax sur `Yes`/`No`) via `llama-server --jinja` (style **SemIf / System-One**) |
| Garantie anti-fuite (G1) | La garde ne lit **que** `(instruction, gemma_response)` depuis `responses.jsonl` — zéro accès à `Q`, à la critique du juge ou à une référence |
| Questions `noul` testées | **Q1** respect des contraintes explicites · **Q2** complétude · **Q3** absence de refus/troncature · **Témoin pré-génération** sur l'énoncé seul |
| Calibration hors-échantillon (G3) | Seuil $\tau$ optimisé sur la moitié A ($n=282$) sous contrainte de taux d'escalade $\le 25\%$, évalué hors-échantillon sur la moitié B ($n=283$) et en validation croisée 2-fold |
| Critère Go / No-Go pré-enregistré | **GO** si $\text{AUC}(Q < 60) \ge 0,72$ **et** $\Delta\text{ObjCat}_{\text{OOS}} \ge +1,5$ pt à $\le 25\%$ d'escalade ; sinon **NO-GO** (clôture de la piste) |

## 2. Résultats : discrimination des échecs (AUC ROC) et gain d'escalade vers 7B

| Garde | Latence garde | AUC (`Q < 60`) [IC95] | AUC (`Q < 50`) | AUC (`7B > Gemma +10`) | % Escaladé (CV) | ΔObjCat CV (latence réelle) [IC95] | ΔObjCat CV (sans pénalité latence) [IC95] |
|---|---:|---|---:|---:|---:|---|---|
| `heur_0ms` (Heuristique 0 ms (refus/boucle/troncature/fence)) | 0 ms | **0.553** [0.516; 0.596] | 0.549 | 0.549 | 4.1 % | **-0.00** [-0.32; +0.36] | +0.41 [+0.03; +0.84] |
| `p_pregen_3b` (Témoin pré-génération 3B (énoncé seul)) | 76 ms | **0.443** [0.384; 0.503] | 0.441 | 0.439 | 0.0 % | **-0.04** [-0.04; -0.04] | +0.00 [+0.00; +0.00] |
| `p1_constraints` (SemIf-3B Q1 (contraintes explicites)) | 151 ms | **0.582** [0.515; 0.647] | 0.580 | 0.517 | 2.3 % | **+0.32** [-0.16; +0.85] | +0.44 [-0.04; +0.99] |
| `p2_completeness` (SemIf-3B Q2 (complétude)) | 151 ms | **0.556** [0.490; 0.621] | 0.557 | 0.517 | 0.0 % | **-0.08** [-0.09; -0.08] | +0.00 [+0.00; +0.00] |
| `p3_valid_ending` (SemIf-3B Q3 (non-refus / non-tronqué)) | 151 ms | **0.600** [0.534; 0.667] | 0.603 | 0.554 | 3.5 % | **+0.30** [-0.11; +0.74] | +0.49 [+0.08; +0.95] |
| `p_3b_mean` (SemIf-3B Moyenne (Q1+Q2+Q3)/3) | 454 ms | **0.584** [0.516; 0.651] | 0.585 | 0.520 | 1.8 % | **+0.19** [-0.14; +0.57] | +0.47 [+0.13; +0.86] |
| `p_3b_max` (SemIf-3B Max(Q1,Q2,Q3)) | 454 ms | **0.574** [0.508; 0.640] | 0.567 | 0.534 | 0.0 % | **-0.25** [-0.26; -0.24] | +0.00 [+0.00; +0.00] |
| `semif_gemma3n_p_no` (SemIf-Gemma3n 1-passe (auto-garde)) | 726 ms | **0.651** [0.586; 0.711] | 0.641 | 0.628 | 5.0 % | **-0.12** [-0.66; +0.41] | +0.52 [-0.19; +1.26] |
| `p_hybrid_heur_gemma` (Hybride max(Heur 0ms, SemIf-Gemma3n)) | 726 ms | **0.652** [0.584; 0.717] | 0.640 | 0.633 | 2.5 % | **-0.26** [-0.73; +0.21] | +0.37 [-0.49; +1.27] |

## 3. Décomposition par motif d'échec de Gemma3n (`Q < 60`)

| Motif d'échec | Items (% du total) | Plafond oracle (latence réelle) | Plafond oracle (switch pur) | AUC `heur_0ms` | AUC `SemIf-3B` | AUC `SemIf-Gemma3n` |
|---|---:|---:|---:|---:|---:|---:|
| `constraints_or_completeness` | 40 (7.1 %) | +0.92 | +1.10 | 0.500 | 0.532 | 0.629 |
| `hallucination` | 43 (7.6 %) | +1.00 | +1.24 | 0.487 | 0.561 | 0.610 |
| `truncation` | 15 (2.6 %) | +0.30 | +0.47 | 0.845 | 0.706 | 0.717 |
| `refusal` | 3 (0.5 %) | +0.17 | +0.18 | 0.463 | 0.863 | 1.000 |
| `repetition` | 3 (0.5 %) | +0.01 | +0.05 | 0.818 | 0.727 | 0.867 |

## 4. Analyse causale et confrontation aux prédictions

1. **Témoin pré-génération confirmé (< 0,65)** : sur l'énoncé seul (`p_pregen_3b`), l'AUC est de **0.443**, confirmant qu'un SLM ne peut pas deviner a priori sur quels items Gemma3n va échouer.
2. **Signal post-génération réel mais trop faible pour rentabiliser l'escalade vers 7B** : la lecture directe des logits 1-token (`SemIf-3B` et `SemIf-Gemma3n`) détecte très bien les refus et troncatures, mais plafonne autour de **0.652** d'AUC globale sur `Q < 60` parce que la majorité des échecs de Gemma3n relèvent d'erreurs de fond ou de complétude fine où un modèle 3B–4B en 1 passe partage les mêmes angles morts que le générateur.
3. **Pénalité séquentielle + faux positifs** : lorsqu'on escalade un item vers `qwen2.5:7b` (moyenne 70,25 vs 73,90 pour Gemma3n), chaque faux positif remplace une bonne réponse de Gemma3n par une réponse 7B en moyenne inférieure de −3,65 pts tout en ajoutant ~4,8 s de latence. Même en supprimant totalement la pénalité de latence (colonne *sans pénalité latence*), le gain hors-échantillon plafonne à **+0.52 pt** (loin du seuil de +1,5 pt).
4. **Décision** : conformément au protocole pré-enregistré (`H-20261004-05`), la piste « garde-fou post-génération par modèle de décision vers 7B » est **REJETÉE et close**. L'usage pertinent des portes `When2Call` reste le déclenchement d'outils déterministes externes (comme la sandbox Python T2 ou les outils MCP de la Phase 11), et non le routage entre deux SLM généralistes de même gamme.

Données brutes : [`2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.json) · cache logits : [`work/compliance_guard_pilot_checkpoint.json`](file:///Users/julienmiquel/PRIVATE/local-llm/work/compliance_guard_pilot_checkpoint.json).
