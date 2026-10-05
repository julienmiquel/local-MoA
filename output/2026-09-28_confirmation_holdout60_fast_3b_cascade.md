# 📊 Confirmation Holdout60 Scellee : H-20260928-03 (3B concis E2) et H-20260928-04 (Micro-cascade 3B/7B + AST Probe) vs qwen2.5:3b

**Date**: 2026-09-28

Comparaison appariée sur la suite `holdout60` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 2.48) — arch:topo_fast_3b_cascade : ΔQ=+3.40, ΔComposite=+9.87 (n=60, σ=2.48) → ADOPT; arch:topo_fast_3b_cascade : ΔQ=+5.35, ΔComposite=+10.38 (n=60, σ=2.48) → ADOPT.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 24.1·√(2/π)/√60 + biais 0.00) = 2.48 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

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
| `base_3b_ho60` | model:qwen2.5:3b | 60/60 | 67.40 | 57.76 | 4.94 | 4.60 | 9.01 | 285 | 392 | 1.0 | 0/0/0 |
| `cand_h03_3b_concise_ho60` | arch:topo_fast_3b_cascade | 60/60 | 70.80 | 67.62 | 1.63 | 1.14 | 3.19 | 94 | 128 | 1.0 | 0/0/0 |
| `cand_h04_3b7b_cascade_ho60` | arch:topo_fast_3b_cascade | 60/60 | 72.75 | 68.14 | 2.93 | 1.52 | 7.14 | 114 | 172 | 1.1 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_fast_3b_cascade | 60 | +3.40 [-2.52, 9.02] | +9.87 [3.41, 16.09] | 2.48 | 0.0020 | -3.31 | 0.0→0.0 | 25/17/18 | **ADOPT** |
| arch:topo_fast_3b_cascade | 60 | +5.35 [-1.03, 12.23] | +10.38 [3.44, 17.75] | 2.48 | 0.0020 | -2.01 | 0.0→0.0 | 28/15/17 | **ADOPT** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +0.9 (n=10), `koala` +4.6 (n=10), `oasst` +5.5 (n=13), `selfinstruct` +3.4 (n=19), `vicuna` +1.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate incorrectly identified the part of speech for 'will' instead of the underlined target word, 'keep'. |
| `alpaca:174` | 100 → 45 | 1.2 → 0.4 | The candidate incorrectly identifies calcium itself rather than inositol 1,4,5-trisphosphate (IP3), which is the canonical second messenger that acts on the ER  |
| `alpaca:525` | 95 → 60 | 1.7 → 1.6 | The response includes relevant CS links (GitHub, ResearchGate), but it mistakenly includes an email subject line and an email body paragraph within what was sup |
| `alpaca:720` | 95 → 60 | 0.8 → 0.4 | While a full street address is indeed not provided, the text explicitly mentions the general location as 'Grass Valley, CA', which the candidate should have ide |
| `alpaca:358` | 38 → 15 | 9.0 → 0.9 | The candidate completely fails to parse or convert any Markdown formatting into HTML, simply wrapping the raw input string inside basic HTML boilerplate tags. |

Meilleurs gains : `alpaca:163` 15→90, `alpaca:602` 45→95, `alpaca:611` 48→90


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +3.8 (n=10), `koala` +8.4 (n=10), `oasst` +7.2 (n=13), `selfinstruct` +7.0 (n=19), `vicuna` -3.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate evaluated the wrong word ('will' instead of the indicated word 'keep'). |
| `alpaca:748` | 92 → 52 | 2.8 → 7.1 | The candidate breaks character by speaking in the third person with unreplaced placeholders ('[Hero Name]') and writes a dry, technical summary rather than dire |
| `alpaca:292` | 50 → 15 | 1.5 → 0.3 | The candidate gives an absurdly pedantic and nonsensical response instead of addressing the user's clear historical question about who founded or developed the  |
| `alpaca:720` | 95 → 60 | 0.8 → 0.4 | While a full street address is not present, the text explicitly specifies the location as Grass Valley, CA. The model failed to extract the available city and s |
| `alpaca:48` | 68 → 35 | 1.6 → 1.2 | The response contains major factual errors and self-contradictions. It bizarrely claims that the Moon is 'much farther from the Sun than the Earth is' and 'does |

Meilleurs gains : `alpaca:487` 10→90, `alpaca:163` 15→78, `alpaca:418` 40→88


## Reproductibilité

- `base_3b_ho60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/base_3b_ho60`
- `cand_h03_3b_concise_ho60` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/cand_h03_3b_concise_ho60`
- `cand_h04_3b7b_cascade_ho60` : cible `arch:topo_fast_3b_cascade` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/cand_h04_3b7b_cascade_ho60`
- `base_3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_a`
- `base_3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_b`
