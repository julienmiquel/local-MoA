# Matrice de co-défaillance : 8 membres

**Date**: 2026-10-04

> 566 items communs · échec = Q < 60 · juge `gemini__gemini-3.8-flash__t0__ref2` · analyse offline (`work/cofailure_matrix.py`), 0 appel LLM.

## 0. Synthèse

- Corrélation moyenne des qualités ρ̄ = **0.51** → n_eff = **1.74** membre(s) effectif(s) sur 8.
- **Noyau dur** : 90 items (15.9 %) ratés par TOUS les membres : aucun routage entre eux ne les récupère.
- Oracle glouton : meilleur seul `qwen2.5:3b` 65.61 → +`smollm2:1.7b` 71.19 → +`llama3.2:1b` 73.27 → +`qwen2.5:1.5b` 74.53 → +`gemma3:1b` 75.51 → +`qwen2.5-coder:1.5b` 76.13 → +`deepseek-r1:1.5b` 76.30 → +`qwen2.5:0.5b` 76.39.
- Témoin A/A (`n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b`, n=92) : gain d'oracle de bruit **+2.91**, κ 0.83, sauvetage 15.8 %. Un gain de paire inférieur à ce niveau n'est pas une complémentarité exploitable.

## 1. Membres

| Membre | Run | Qualité | ObjCat | Échec (Q<60) | Latence | Succès uniques |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5:3b` | `n1_mono3b_e2_devall` | 68.07 | **65.61** | 31.8 % | 1.78 s | 31 |
| `smollm2:1.7b` | `n6_monosmol17b_e2_devall` | 62.15 | **58.43** | 42.0 % | 2.32 s | 9 |
| `qwen2.5:1.5b` | `n6_monoq15b_e2_devall` | 57.40 | **52.83** | 48.4 % | 2.21 s | 5 |
| `llama3.2:1b` | `n6_monollama1b_e2_devall` | 55.56 | **51.16** | 48.6 % | 2.15 s | 7 |
| `gemma3:1b` | `n6_monogemma1b_e2_devall` | 56.10 | **50.06** | 47.3 % | 3.09 s | 3 |
| `qwen2.5-coder:1.5b` | `n6_monocoder15b_e2_devall` | 50.17 | **45.71** | 58.3 % | 2.61 s | 8 |
| `qwen2.5:0.5b` | `n6_mono05b_e2_devall` | 36.05 | **32.00** | 76.9 % | 1.35 s | 1 |
| `deepseek-r1:1.5b` | `n6_monor1_15b_e2_devall` | 29.19 | **22.67** | 85.3 % | 4.91 s | 3 |

## 2. κ de Cohen des échecs (1 = mêmes échecs ; 0 = indépendants)

| ligne \ colonne | `qwen2.5:3b` | `smollm2:1.7b` | `qwen2.5:1.5b` | `llama3.2:1b` | `gemma3:1b` | `qwen2.5-coder:1.5b` | `qwen2.5:0.5b` | `deepseek-r1:1.5b` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5:3b` | · | 0.44 | 0.44 | 0.40 | 0.40 | 0.31 | 0.19 | 0.08 |
| `smollm2:1.7b` | 0.44 | · | 0.52 | 0.50 | 0.52 | 0.35 | 0.24 | 0.12 |
| `qwen2.5:1.5b` | 0.44 | 0.52 | · | 0.42 | 0.48 | 0.49 | 0.31 | 0.19 |
| `llama3.2:1b` | 0.40 | 0.50 | 0.42 | · | 0.54 | 0.39 | 0.28 | 0.11 |
| `gemma3:1b` | 0.40 | 0.52 | 0.48 | 0.54 | · | 0.33 | 0.20 | 0.11 |
| `qwen2.5-coder:1.5b` | 0.31 | 0.35 | 0.49 | 0.39 | 0.33 | · | 0.39 | 0.20 |
| `qwen2.5:0.5b` | 0.19 | 0.24 | 0.31 | 0.28 | 0.20 | 0.39 | · | 0.33 |
| `deepseek-r1:1.5b` | 0.08 | 0.12 | 0.19 | 0.11 | 0.11 | 0.20 | 0.33 | · |

## 3. Sauvetage : P(colonne réussit | ligne échoue)

| ligne échoue → colonne | `qwen2.5:3b` | `smollm2:1.7b` | `qwen2.5:1.5b` | `llama3.2:1b` | `gemma3:1b` | `qwen2.5-coder:1.5b` | `qwen2.5:0.5b` | `deepseek-r1:1.5b` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5:3b` | · | 25.6 % | 17.2 % | 20.0 % | 21.7 % | 16.1 % | 5.6 % | 6.7 % |
| `smollm2:1.7b` | 43.7 % | · | 21.0 % | 21.8 % | 22.3 % | 20.2 % | 7.6 % | 6.7 % |
| `qwen2.5:1.5b` | 45.6 % | 31.4 % | · | 29.6 % | 27.7 % | 16.4 % | 6.9 % | 4.7 % |
| `llama3.2:1b` | 47.6 % | 32.4 % | 29.8 % | · | 25.1 % | 21.5 % | 8.4 % | 8.7 % |
| `gemma3:1b` | 47.4 % | 31.0 % | 26.1 % | 23.1 % | · | 24.3 % | 12.3 % | 8.6 % |
| `qwen2.5-coder:1.5b` | 54.2 % | 42.4 % | 30.6 % | 34.5 % | 38.5 % | · | 7.9 % | 7.3 % |
| `qwen2.5:0.5b` | 60.9 % | 49.4 % | 41.4 % | 42.1 % | 46.0 % | 30.1 % | · | 8.0 % |
| `deepseek-r1:1.5b` | 65.2 % | 54.0 % | 46.0 % | 48.0 % | 49.3 % | 36.6 % | 17.2 % | · |

## 4. Gain d'oracle de la paire (ObjCat) au-dessus du meilleur des deux — bruit A/A = +2.91

| paire | `qwen2.5:3b` | `smollm2:1.7b` | `qwen2.5:1.5b` | `llama3.2:1b` | `gemma3:1b` | `qwen2.5-coder:1.5b` | `qwen2.5:0.5b` | `deepseek-r1:1.5b` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5:3b` | · | 5.58 | 4.01 | 4.27 | 4.09 | 2.88 | 1.52 | 1.15 |
| `smollm2:1.7b` | 5.58 | · | 5.96 | 6.46 | 5.86 | 5.43 | 2.31 | 1.91 |
| `qwen2.5:1.5b` | 4.01 | 5.96 | · | 9.99 | 8.80 | 5.76 | 2.83 | 1.90 |
| `llama3.2:1b` | 4.27 | 6.46 | 9.99 | · | 9.20 | 8.84 | 3.97 | 3.79 |
| `gemma3:1b` | 4.09 | 5.86 | 8.80 | 9.20 | · | 9.64 | 5.29 | 3.50 |
| `qwen2.5-coder:1.5b` | 2.88 | 5.43 | 5.76 | 8.84 | 9.64 | · | 4.10 | 3.35 |
| `qwen2.5:0.5b` | 1.52 | 2.31 | 2.83 | 3.97 | 5.29 | 4.10 | · | 6.20 |
| `deepseek-r1:1.5b` | 1.15 | 1.91 | 1.90 | 3.79 | 3.50 | 3.35 | 6.20 | · |

## 5. Ratio β/β_indép (co-échec observé / attendu si indépendants)

| paire | `qwen2.5:3b` | `smollm2:1.7b` | `qwen2.5:1.5b` | `llama3.2:1b` | `gemma3:1b` | `qwen2.5-coder:1.5b` | `qwen2.5:0.5b` | `deepseek-r1:1.5b` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5:3b` | · | 1.77 | 1.71 | 1.65 | 1.65 | 1.44 | 1.23 | 1.09 |
| `smollm2:1.7b` | 1.77 | · | 1.63 | 1.61 | 1.64 | 1.37 | 1.20 | 1.09 |
| `qwen2.5:1.5b` | 1.71 | 1.63 | · | 1.45 | 1.53 | 1.43 | 1.21 | 1.12 |
| `llama3.2:1b` | 1.65 | 1.61 | 1.45 | · | 1.58 | 1.35 | 1.19 | 1.07 |
| `gemma3:1b` | 1.65 | 1.64 | 1.53 | 1.58 | · | 1.30 | 1.14 | 1.07 |
| `qwen2.5-coder:1.5b` | 1.44 | 1.37 | 1.43 | 1.35 | 1.30 | · | 1.20 | 1.09 |
| `qwen2.5:0.5b` | 1.23 | 1.20 | 1.21 | 1.19 | 1.14 | 1.20 | · | 1.08 |
| `deepseek-r1:1.5b` | 1.09 | 1.09 | 1.12 | 1.07 | 1.07 | 1.09 | 1.08 | · |

## 6. Corrélation des qualités ρ

| paire | `qwen2.5:3b` | `smollm2:1.7b` | `qwen2.5:1.5b` | `llama3.2:1b` | `gemma3:1b` | `qwen2.5-coder:1.5b` | `qwen2.5:0.5b` | `deepseek-r1:1.5b` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `qwen2.5:3b` | · | 0.59 | 0.60 | 0.55 | 0.54 | 0.57 | 0.45 | 0.37 |
| `smollm2:1.7b` | 0.59 | · | 0.67 | 0.58 | 0.62 | 0.54 | 0.50 | 0.35 |
| `qwen2.5:1.5b` | 0.60 | 0.67 | · | 0.50 | 0.58 | 0.67 | 0.56 | 0.46 |
| `llama3.2:1b` | 0.55 | 0.58 | 0.50 | · | 0.60 | 0.51 | 0.50 | 0.31 |
| `gemma3:1b` | 0.54 | 0.62 | 0.58 | 0.60 | · | 0.48 | 0.43 | 0.34 |
| `qwen2.5-coder:1.5b` | 0.57 | 0.54 | 0.67 | 0.51 | 0.48 | · | 0.60 | 0.43 |
| `qwen2.5:0.5b` | 0.45 | 0.50 | 0.56 | 0.50 | 0.43 | 0.60 | · | 0.46 |
| `deepseek-r1:1.5b` | 0.37 | 0.35 | 0.46 | 0.31 | 0.34 | 0.43 | 0.46 | · |

## 7. Oracle glouton par taille d'ensemble

| k | Ajouté | ObjCat oracle |
|:---:|---|:---:|
| 1 | `qwen2.5:3b` | 65.61 |
| 2 | `smollm2:1.7b` | 71.19 |
| 3 | `llama3.2:1b` | 73.27 |
| 4 | `qwen2.5:1.5b` | 74.53 |
| 5 | `gemma3:1b` | 75.51 |
| 6 | `qwen2.5-coder:1.5b` | 76.13 |
| 7 | `deepseek-r1:1.5b` | 76.30 |
| 8 | `qwen2.5:0.5b` | 76.39 |
