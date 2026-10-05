# Décontamination des énoncés : effet par modèle (nuit7_decontamination_dev_all)

**Date**: 2026-10-04 16:36

> Hypothèse : les LLM ont pu apprendre les réponses des benchmarks publics. Les énoncés dev ont été légèrement modifiés (`data/perturbed/alpaca_perturbed_v1.json`) ; juge identique sans référence (`-noref`) des deux côtés. Une baisse **commune** à tous les modèles reflète un changement de difficulté des énoncés ; une baisse **propre** à un modèle (différence-en-différences) est le signal de mémorisation. Analyse offline, 0 appel LLM.

## 1. Scores appariés par modèle

| Modèle | n | Q orig (réf.) | Q orig (sans réf.) | Q décont. | ΔQ juge | ΔQ décont. [IC95] | ObjCat orig → décont. | ΔObjCat [IC95] | Mémo. % |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `ref12` | 565 | 77.93 | 76.71 | 75.22 | -1.22 | -1.49 [-3.32; 0.3] | 71.68 → 70.34 | -1.34 [-3.16; 0.56] | 4.6 |
| `gemma3n:e4b` | 565 | 81.39 | 81.17 | 79.45 | -0.22 | -1.72 [-3.31; -0.21] | 75.34 → 73.9 | -1.44 [-3.12; 0.07] | 3.89 |
| `qwen2.5:7b` | 564 | 77.72 | 76.77 | 75.03 | -0.95 | -1.74 [-3.31; -0.21] | 71.89 → 70.37 | -1.52 [-3.1; 0.07] | 3.01 |
| `qwen2.5:3b` | 564 | 68.13 | 67.44 | 67.7 | -0.69 | +0.26 [-1.44; 1.98] | 64.97 → 65.21 | +0.24 [-1.48; 1.97] | 3.37 |
| `qwen3.8:27b` | 61 | 75.8 | 75.62 | 74.85 | -0.18 | -0.77 [-5.44; 3.66] | 43.01 → 43.56 | +0.54 [-5.95; 7.28] | 1.64 |

## 2. Différence-en-différences (chute propre au modèle vs la référence)

| Modèle | vs | n | DiD ObjCat | IC95 |
|---|---|---:|---:|---|
| `gemma3n:e4b` | `ref12` | 565 | -0.10 | [-2.14; 1.92] |
| `qwen2.5:7b` | `ref12` | 564 | -0.19 | [-1.8; 1.38] |
| `qwen2.5:3b` | `ref12` | 564 | +1.45 | [-0.74; 3.69] |
| `qwen3.8:27b` | `ref12` | 61 | +1.43 | [-6.6; 9.99] |

## 3. Témoins

- **A/A décontaminé** (`n7_aa_gemma_pdev92_a` vs `n7_aa_gemma_pdev92_b`, n = 92) : taux « réussi → raté » de pur bruit = **1.09 %** ; écart-type item à item de ΔObjCat = 14.55 ; Δ moyen = -0.52. Un taux de mémorisation nettement supérieur signale des items mémorisés.
- **Stabilité du classement** (modèles à n ≥ 200) : tau de Kendall original → décontaminé = **1.0**.

## 4. ΔObjCat par catégorie de tâche

| Modèle | CODE | FAST_GENERAL | LONG_DOC | RESEARCH |
|---|---:|---:|---:|---:|
| `ref12` | -1.01 (n=67) | +0.67 (n=388) | -5.83 (n=12) | -8.95 (n=98) |
| `gemma3n:e4b` | -1.66 (n=67) | +0.13 (n=388) | -2.18 (n=12) | -7.44 (n=98) |
| `qwen2.5:7b` | -3.19 (n=66) | -0.44 (n=388) | -2.23 (n=12) | -4.60 (n=98) |
| `qwen2.5:3b` | +1.58 (n=67) | +0.29 (n=387) | +0.34 (n=12) | -0.89 (n=98) |
| `qwen3.8:27b` | -5.36 (n=4) | +0.91 (n=43) | -3.93 (n=3) | +2.49 (n=11) |

Données : [`2026-10-04_1636_contamination_nuit7_decontamination_dev_all.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1636_contamination_nuit7_decontamination_dev_all.json) · script : `work/contamination_delta.py`.
