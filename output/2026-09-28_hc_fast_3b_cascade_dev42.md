# 📊 Criblage dev42 : H-20260928-03 (3B concis E2) et H-20260928-04 (Micro-cascade 3B/7B + AST Probe) vs qwen2.5:3b

**Date**: 2026-09-28

Comparaison appariée sur la suite `dev42` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 2.96) — arch:topo_fast_3b_cascade : ΔQ=+2.69, ΔComposite=+8.47 (n=42, σ=2.96) → INCONCLUSIVE → agrandir la suite; arch:topo_fast_3b_cascade : ΔQ=+8.00, ΔComposite=+11.76 (n=42, σ=2.96) → ADOPT (provisoire, dev) → confirmer sur holdout*.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 24.1·√(2/π)/√42 + biais 0.00, |Δ| observé même suite 0.05) = 2.96 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔComposite | ΔLatence (s) | σ item composite | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_dev42_a` ↔ `base_3b_dev42_b` | 42 | -0.14 | -0.05 | -0.13 | 24.07 | 22.58 | 1.69 | 0.00 |

**Poolé** : s_AA composite = 24.07, qualité = 22.58, latence = 1.69 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.96 | 2.00 | 1.75 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_dev42_a` | model:qwen2.5:3b | 42/42 | 65.98 | 56.61 | 4.72 | 4.18 | 8.10 | 280 | 398 | 1.0 | 0/0/0 |
| `cand_h03_3b_concise_dev42` | arch:topo_fast_3b_cascade | 42/42 | 68.67 | 65.08 | 1.75 | 1.36 | 3.86 | 109 | 146 | 1.0 | 0/0/0 |
| `cand_h04_3b7b_cascade_dev42` | arch:topo_fast_3b_cascade | 42/42 | 73.98 | 68.37 | 3.87 | 2.02 | 9.39 | 126 | 208 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_fast_3b_cascade | 42 | +2.69 [-5.52, 10.52] | +8.47 [-0.18, 17.41] | 2.96 | 0.0302 | -2.96 | 0.0→0.0 | 18/11/13 | **INCONCLUSIVE → agrandir la suite** |
| arch:topo_fast_3b_cascade | 42 | +8.00 [0.26, 15.74] | +11.76 [3.24, 20.47] | 2.96 | 0.0022 | -0.85 | 0.0→0.0 | 22/8/12 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +8.4 (n=7), `koala` +14.1 (n=9), `oasst` +0.5 (n=10), `selfinstruct` -5.5 (n=13), `vicuna` -2.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:617` | 100 → 10 | 5.1 → 0.1 | The candidate formula is mathematically incorrect. While it yields 5 for n=1, it fails for all subsequent terms (e.g., n=2 gives 12 instead of 14); the correct  |
| `alpaca:474` | 82 → 25 | 3.2 → 1.4 | The candidate's analysis is fundamentally flawed and nonsensical, claiming that politely asking for help is 'Accusatory.' It also failed to analyze the requeste |
| `alpaca:553` | 82 → 50 | 3.0 → 1.3 | The model followed the formatting instructions well, but it only extracted points from Review 1 and completely ignored Reviews 2, 3, and 4. |
| `alpaca:294` | 35 → 10 | 1.2 → 0.5 | The candidate failed to output a valid Malbolge program, providing instead a meaningless string of characters that does not execute or print any coherent messag |
| `alpaca:506` | 95 → 75 | 1.5 → 1.2 | The description is concise, well-paced, and captures the core elements of the show. However, it includes a factual hallucination by claiming the series is set i |

Meilleurs gains : `alpaca:291` 25→90, `alpaca:259` 35→88, `alpaca:576` 25→75


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +5.0 (n=7), `koala` +16.0 (n=9), `oasst` +4.5 (n=10), `selfinstruct` +9.4 (n=13), `vicuna` -3.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 25 | 3.2 → 1.6 | The candidate completely misinterprets the tone, bizarrely claiming that polite requests for help and offering a coffee sound 'Accusatory'. It also fails to pro |
| `alpaca:17` | 68 → 25 | 8.1 → 11.2 | The response contains critical factual errors, such as claiming the shuttlecock must bounce once before being hit and that backhands use the non-dominant hand.  |
| `alpaca:442` | 92 → 65 | 6.7 → 3.6 | The model misinterpreted the prompt—which likely intended to ask about the AI's own process for generating responses—as a generic guide for a human writing an e |
| `alpaca:294` | 35 → 10 | 1.2 → 18.2 | The candidate completely hallucinates: it invents fake Malbolge code and writes a bogus Brainfuck-like Python interpreter that would not even output 'Hello, Wor |
| `alpaca:461` | 90 → 70 | 0.6 → 0.3 | The model correctly recognizes that it cannot calculate the remaining days without knowing the current date. However, it could be more helpful by explaining how |

Meilleurs gains : `alpaca:576` 25→92, `alpaca:259` 35→95, `alpaca:40` 25→85


## Reproductibilité

- `base_3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_a`
- `cand_h03_3b_concise_dev42` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/cand_h03_3b_concise_dev42`
- `cand_h04_3b7b_cascade_dev42` : cible `arch:topo_fast_3b_cascade` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/cand_h04_3b7b_cascade_dev42`
- `base_3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_b`
