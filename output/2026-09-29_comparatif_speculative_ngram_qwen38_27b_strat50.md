# 📊 Banc d'essai Speculative Decoding Natif (ngram-mod) — Qwen 3.8 27B (strat50, 50/50 prompts)

**Date**: 2026-09-29

Comparaison appariée sur la suite `s808` contre la baseline `model:qwen3.8:27b-q4_K_M` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 1.00) — model:qwen3.8:27b-q4_K_M : ΔQ=+1.64, ΔComposite=+3.59 (n=50, σ=1.00) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

> [!WARNING]
> Suite différente pour qwen38_27b_speculative_strat50 (strat50 ≠ s808) : seules les paires communes comptent.

> [!WARNING]
> Suite `s808` contient des items canoniques sur lesquels le code du dépôt a été réglé (contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref1_mono_qwen38_27b_808` | model:qwen3.8:27b-q4_K_M | 808/808 | 85.69 | 24.63 | 64.44 | 65.14 | 121.38 | 476 | 764 | 1.0 | 0/0/0 |
| `qwen38_27b_speculative_strat50` | model:qwen3.8:27b-q4_K_M | 50/50 | 83.78 | 13.78 | 73.93 | 84.39 | 120.00 | 543 | 922 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| model:qwen3.8:27b-q4_K_M | 50 | +1.64 [-1.54, 4.74] | +3.59 [-1.81, 8.97] | 1.00 | 0.0787 | -2.65 | 0.0→0.0 | 15/30/5 | **INCONCLUSIVE → agrandir la suite** |

### model:qwen3.8:27b-q4_K_M — détail

ΔQ par sous-dataset : `canonical` +7.5 (n=8), `helpful_base` -0.4 (n=7), `koala` +0.2 (n=8), `oasst` +5.5 (n=10), `selfinstruct` -1.8 (n=13), `vicuna` -2.2 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:623` | 60 → 10 | 97.0 → 103.3 | The candidate completely misidentified the letter positions (pos 3 must be 'A' and pos 4 must be 'R', like in HEARD, HEART, or HOARD) and instead listed words s |
| `alpaca:268` | 78 → 60 | 62.8 → 99.3 | The response correctly identifies both the straightforward arithmetic answer and the logical gaps in the riddle, but it is severely overthought, rambling, and r |
| `alpaca:695` | 65 → 50 | 126.1 → 119.8 | The response is exceptionally well-structured and detailed up to the Gilded Age, but it cuts off abruptly mid-word ('Robber Bar') and completely omits the entir |
| `alpaca:768` | 80 → 72 | 126.7 → 119.5 | The physics explanation and step-by-step calculations are rigorous, clear, and well-structured. However, the response abruptly cuts off mid-sentence at the very |
| `alpaca:26` | 98 → 95 | 44.5 → 47.5 | The explanation is accurate, clear, and well-structured, covering the full scientific process from solar activity to atmospheric excitation and resulting colors |

Meilleurs gains : `alpaca:468` 55→85, `can:geostationary_earth_16h` 68→92, `alpaca:137` 78→98


## Reproductibilité

- `ref1_mono_qwen38_27b_808` : cible `model:qwen3.8:27b-q4_K_M` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref1_mono_qwen38_27b_808`
- `qwen38_27b_speculative_strat50` : cible `model:qwen3.8:27b-q4_K_M` , suite `strat50` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/qwen38_27b_speculative_strat50`
