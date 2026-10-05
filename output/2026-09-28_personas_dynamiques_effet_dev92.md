# 📊 H-20260927-01 — effet des personas (dynamiques / statiques) vs proposeurs neutres, dev92

**Date**: 2026-09-28

Comparaison appariée sur la suite `dev92` contre la baseline `arch:topo_dynamic_persona_moa` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 1.96) — arch:topo_dynamic_persona_moa : ΔQ=-0.33, ΔComposite=+0.28 (n=92, σ=1.96) → INCONCLUSIVE → agrandir la suite; arch:topo_dynamic_persona_moa : ΔQ=-1.86, ΔComposite=-1.46 (n=92, σ=1.96) → REJECT.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 23.6·√(2/π)/√92 + biais 0.00, |Δ| observé même suite 1.40) = 1.96 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔComposite | ΔLatence (s) | σ item composite | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `persona_none3_dev92` ↔ `persona_none3_dev92_bis` | 92 | -1.48 | -1.40 | -0.17 | 23.60 | 22.98 | 1.66 | 0.00 |

**Poolé** : s_AA composite = 23.60, qualité = 22.98, latence = 1.66 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.91 | 1.96 | 1.72 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `persona_none3_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 67.28 | 56.14 | 9.60 | 7.93 | 18.25 | 173 | 780 | 4.0 | 0/0/0 |
| `persona_dyn2n1_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 66.96 | 56.41 | 9.03 | 7.94 | 16.45 | 166 | 698 | 5.0 | 0/0/0 |
| `persona_static_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 65.42 | 54.68 | 9.03 | 7.50 | 17.51 | 176 | 731 | 4.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_dynamic_persona_moa | 92 | -0.33 [-4.70, 4.01] | +0.28 [-4.09, 4.67] | 1.96 | 0.4454 | -0.56 | 0.0→0.0 | 36/18/38 | **INCONCLUSIVE → agrandir la suite** |
| arch:topo_dynamic_persona_moa | 92 | -1.86 [-5.23, 1.47] | -1.46 [-5.01, 1.96] | 1.96 | 0.8028 | -0.56 | 0.0→0.0 | 28/21/43 | **REJECT** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_dynamic_persona_moa` | `local_llm_adk/architectures/dynamic_persona_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` -4.1 (n=14), `koala` +8.3 (n=19), `oasst` -5.5 (n=22), `selfinstruct` -0.5 (n=29), `vicuna` +0.5 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:613` | 90 → 10 | 26.2 → 12.0 | The candidate's response is mathematically incorrect from the start: 27 - 36 + 18 - 24 equals -15, not 0, so x = 3 is not a root. The polynomial easily factors  |
| `alpaca:303` | 75 → 15 | 3.9 → 8.0 | The candidate failed to start an interactive roleplay, instead outputting a nonsensical script with hallucinated meta-text. It wrote lines for both characters,  |
| `alpaca:6` | 88 → 45 | 4.5 → 6.5 | While the tone is friendly and welcoming, the candidate hallucinates incorrect basic mechanics about crosswords (e.g., claiming black squares contain numbers or |
| `alpaca:337` | 85 → 45 | 5.9 → 8.7 | The candidate hallucinates legal citations, incorrectly citing 'Title 17, Section 2408' (Wyoming Title 17 governs corporations, while criminal offenses are in T |
| `alpaca:385` | 55 → 15 | 2.9 → 3.7 | The response is factually incorrect and self-contradictory, incorrectly claiming the AK-47 is a submachine gun and then calling it a battle rifle. The AK-47 is  |

Meilleurs gains : `alpaca:133` 15→75, `alpaca:211` 30→75, `alpaca:542` 55→98


### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` -5.4 (n=14), `koala` +0.4 (n=19), `oasst` -4.0 (n=22), `selfinstruct` +1.2 (n=29), `vicuna` -6.1 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:392` | 82 → 30 | 6.4 → 5.1 | The response contains nonsensical points, such as claiming hearing loss would help you hear screaming kids more clearly. Additionally, it leaks meta-commentary  |
| `alpaca:6` | 88 → 45 | 4.5 → 6.2 | The response contains major factual errors about the basic mechanics of crossword puzzles, falsely stating that black squares contain the answers and white squa |
| `alpaca:647` | 70 → 30 | 5.1 → 5.0 | The directions provided are geographically completely incorrect; Whittier Boulevard is south of the starting location (not 1.5 miles north), and Calvary Cemeter |
| `alpaca:753` | 85 → 52 | 11.6 → 11.4 | The response fails to adopt the requested first-person persona, instead writing in an objective second-person perspective ('your daily life would be'). Addition |
| `alpaca:303` | 75 → 45 | 3.9 → 4.1 | The model failed to maintain an interactive roleplay by writing the dialogue for both characters instead of letting the user play the man. Additionally, the dia |

Meilleurs gains : `alpaca:381` 55→95, `alpaca:542` 55→95, `alpaca:570` 35→75


## Reproductibilité

- `persona_none3_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_none3_dev92`
- `persona_dyn2n1_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'dynamic', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_dyn2n1_dev92`
- `persona_static_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'static', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_static_dev92`
- `persona_none3_dev92_bis` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_none3_dev92_bis`
