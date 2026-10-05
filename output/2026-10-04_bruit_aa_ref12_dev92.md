# 📊 Bruit A/A du champion ref12 (dev92)

**Date**: 2026-10-04

Bruit A/A de `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`) sur 3 paire(s) de runs : s_AA = 10.73 pt/item (composite), biais systématique 0.00 → σ_noise = 1.32 (n=42), 1.00 (n=92), 1.00 (n=808).

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 10.7·√(2/π)/√566 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_a` | 92 | +0.98 | +1.00 | +0.16 | 10.13 | 10.00 | 1.69 | 0.00 |
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_b` | 92 | +0.63 | +0.64 | +0.02 | 10.02 | 9.81 | 1.18 | 0.00 |
| `n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b` | 92 | -0.35 | -0.37 | -0.13 | 11.94 | 11.88 | 1.51 | 0.00 |

**Poolé** : s_AA objectif = 10.73, qualité = 10.61, latence = 1.48 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.32 | 1.00 | 1.00 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` | arch:topo_unified_7b_gemma3n_e2_router | 566/566 | 77.96 | **72.94** | 70.39 | 5.25 | 4.34 | 10.87 | 169 | 243 | 1.0 | 0/0/0 |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

## Reproductibilité

- `n1_ref12_devall` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_ref12_devall`
- `n2_aa_ref12_dev92_a` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_a`
- `n2_aa_ref12_dev92_b` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_b`
