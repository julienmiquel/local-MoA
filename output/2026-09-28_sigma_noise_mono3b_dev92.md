# 📊 σ_noise A/A — mono qwen2.5:3b (3 × dev92 + ref2 s808)

**Date**: 2026-09-28

Bruit A/A de `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`) sur 6 paire(s) de runs : s_AA = 17.48 pt/item (composite), biais systématique 1.63 → σ_noise = 3.78 (n=42), 3.09 (n=92), 2.12 (n=808).

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 17.5·√(2/π)/√92 + biais 1.63, |Δ| observé même suite 2.40) = 3.09 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔComposite | ΔLatence (s) | σ item composite | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_b` | 92 | -0.50 | -0.35 | -0.18 | 17.87 | 15.92 | 2.08 | 0.00 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_c` | 92 | +1.67 | +2.05 | -0.40 | 16.13 | 14.43 | 2.07 | 0.00 |
| `aa_mono3b_dev92_a` ↔ `ref2_mono_qwen25_3b_808` | 91 | -2.13 | -3.07 | +1.80 | 19.50 | 17.07 | 2.91 | 0.00 |
| `aa_mono3b_dev92_b` ↔ `aa_mono3b_dev92_c` | 92 | +2.17 | +2.40 | -0.22 | 15.74 | 15.02 | 1.27 | 0.00 |
| `aa_mono3b_dev92_b` ↔ `ref2_mono_qwen25_3b_808` | 91 | -1.68 | -2.78 | +1.98 | 18.60 | 17.38 | 2.26 | 0.00 |
| `aa_mono3b_dev92_c` ↔ `ref2_mono_qwen25_3b_808` | 91 | -3.80 | -5.07 | +2.17 | 16.75 | 15.33 | 2.37 | 1.63 |

**Poolé** : s_AA composite = 17.48, qualité = 15.89, latence = 2.21 s ; biais systématique max = 1.63.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 3.78 | 3.09 | 2.91 | 2.32 | 2.12 |

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `aa_mono3b_dev92_a` | model:qwen2.5:3b | 92/92 | 66.80 | 55.12 | 5.99 | 5.25 | 11.51 | 345 | 496 | 1.0 | 0/0/0 |

## Reproductibilité

- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
- `ref2_mono_qwen25_3b_808` : cible `model:qwen2.5:3b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref2_mono_qwen25_3b_808`
