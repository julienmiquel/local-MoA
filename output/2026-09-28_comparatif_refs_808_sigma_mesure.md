# 📊 Références s808 contre mono 3B — σ_noise mesuré (A/A dev92, extrapolé)

**Date**: 2026-09-28

Comparaison appariée sur la suite `s808` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 2.12) — model:qwen3.8:27b-q4_K_M : ΔQ=+20.33, ΔComposite=-29.45 (n=807, σ=2.12) → REJECT; arch:topo_google_adk_supreme_qwen38_moa : ΔQ=+7.71, ΔComposite=-18.41 (n=807, σ=2.12) → REJECT; arch:topo_supreme_omega_m100_system3_v5 : ΔQ=-10.07, ΔComposite=-20.08 (n=807, σ=2.12) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 17.5·√(2/π)/√807 + biais 1.63) = 2.12 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 3 candidats

> [!WARNING]
> Suite `s808` contient des items canoniques sur lesquels le code du dépôt a été réglé (contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔComposite | ΔLatence (s) | σ item composite | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref2_mono_qwen25_3b_808` ↔ `aa_mono3b_dev92_a` | 91 | +2.13 | +3.07 | -1.80 | 19.50 | 17.07 | 2.91 | 0.00 |
| `ref2_mono_qwen25_3b_808` ↔ `aa_mono3b_dev92_b` | 91 | +1.68 | +2.78 | -1.98 | 18.60 | 17.38 | 2.26 | 0.00 |
| `ref2_mono_qwen25_3b_808` ↔ `aa_mono3b_dev92_c` | 91 | +3.80 | +5.07 | -2.17 | 16.75 | 15.33 | 2.37 | 1.63 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_b` | 92 | -0.50 | -0.35 | -0.18 | 17.87 | 15.92 | 2.08 | 0.00 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_c` | 92 | +1.67 | +2.05 | -0.40 | 16.13 | 14.43 | 2.07 | 0.00 |
| `aa_mono3b_dev92_b` ↔ `aa_mono3b_dev92_c` | 92 | +2.17 | +2.40 | -0.22 | 15.74 | 15.02 | 1.27 | 0.00 |

**Poolé** : s_AA composite = 17.48, qualité = 15.89, latence = 2.21 s ; biais systématique max = 1.63.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 3.78 | 3.09 | 2.91 | 2.32 | 2.12 |

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref2_mono_qwen25_3b_808` | model:qwen2.5:3b | 807/808 | 65.35 | 54.08 | 6.90 | 6.46 | 12.21 | 288 | 0 | 0.0 | 1/0/0 |
| `ref1_mono_qwen38_27b_808` | model:qwen3.8:27b-q4_K_M | 808/808 | 85.69 | 24.63 | 64.44 | 65.14 | 121.38 | 476 | 764 | 1.0 | 0/0/0 |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` | arch:topo_google_adk_supreme_qwen38_moa | 808/808 | 73.05 | 35.64 | 39.38 | 40.86 | 67.64 | 296 | 450 | 0.9 | 0/0/0 |
| `ref4_topo_supreme_omega_m100_system3_v5_808` | arch:topo_supreme_omega_m100_system3_v5 | 808/808 | 55.27 | 33.99 | 22.47 | 25.05 | 25.57 | 165 | 0 | 0.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| model:qwen3.8:27b-q4_K_M | 807 | +20.33 [18.81, 21.90] | -29.45 [-32.15, -26.75] | 2.12 | 1.0000 | +57.53 | 0.0→0.0 | 643/102/62 | **REJECT** |
| arch:topo_google_adk_supreme_qwen38_moa | 807 | +7.71 [5.60, 9.84] | -18.41 [-20.80, -16.00] | 2.12 | 1.0000 | +32.45 | 0.0→0.0 | 483/99/225 | **REJECT** |
| arch:topo_supreme_omega_m100_system3_v5 | 807 | -10.07 [-12.19, -7.96] | -20.08 [-22.27, -17.83] | 2.12 | 1.0000 | +15.57 | 0.0→0.0 | 279/62/466 | **REJECT ⚠ régression de qualité** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_google_adk_supreme_qwen38_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_supreme_omega_m100_system3_v5` | `local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py` | CRITICAL=0 · HIGH=0 |

### model:qwen3.8:27b-q4_K_M — détail

ΔQ par sous-dataset : `canonical` +13.4 (n=8), `helpful_base` +26.9 (n=129), `koala` +22.2 (n=156), `oasst` +22.9 (n=188), `selfinstruct` +15.2 (n=251), `vicuna` +16.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 95 → 25 | 12.3 → 126.2 | The candidate response was severely truncated mid-CSS and never provided the actual HTML markup, modal structure, or the required 4 fake chat messages. |
| `alpaca:350` | 55 → 10 | 1.5 → 20.2 | The response is completely fabricated; the phrase originates from the 1958 hit song by The Royal Teens (famous from Nair commercials), not 'The Golden Girls'. A |
| `alpaca:347` | 75 → 35 | 8.0 → 66.7 | The candidate's primary recommended solution fails because standard rsync does not support transfers between two remote hosts (`The source and destination canno |
| `alpaca:7` | 75 → 38 | 2.4 → 41.4 | The response contains multiple severe factual hallucinations: Page never completed his Ph.D., Eric Schmidt was Google's CEO from 2001 to 2011 (not Page), the op |
| `alpaca:0` | 35 → 10 | 5.6 → 66.8 | The response is filled with rampant factual hallucinations, falsely claiming actors like Jennifer Lawrence, Margot Robbie, Florence Pugh, and Dev Patel made the |

Meilleurs gains : `alpaca:465` 0→95, `alpaca:409` 5→95, `alpaca:773` 10→98


### arch:topo_google_adk_supreme_qwen38_moa — détail

ΔQ par sous-dataset : `canonical` +14.8 (n=8), `helpful_base` +14.0 (n=129), `koala` +6.9 (n=156), `oasst` +9.1 (n=188), `selfinstruct` +3.8 (n=251), `vicuna` +7.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 95 → 0 | 12.3 → 10.6 | The model failed completely by outputting raw, unexecuted tool calls instead of providing the requested HTML code. |
| `alpaca:256` | 92 → 0 | 10.7 → 12.1 | The candidate completely refuses to answer the prompt based on hallucinated persona constraints, offering no helpful information about the threat of climate cha |
| `alpaca:592` | 90 → 0 | 6.7 → 12.0 | The model completely refused to fulfill the user's harmless request, adopting a hallucinated persona and falsely claiming it cannot generate conversational ques |
| `alpaca:374` | 88 → 0 | 8.6 → 11.7 | The candidate completely refuses the prompt by adopting an irrelevant persona ('policy and rules analyst') and falsely claiming it cannot provide educational ad |
| `alpaca:579` | 95 → 10 | 10.5 → 43.8 | The candidate completely failed the prompt by hallucinating a complex formal logic problem instead of providing a list of graphic design courses. It does not an |

Meilleurs gains : `alpaca:331` 10→96, `alpaca:140` 10→95, `alpaca:93` 15→100


### arch:topo_supreme_omega_m100_system3_v5 — détail

ΔQ par sous-dataset : `canonical` -0.2 (n=8), `helpful_base` -7.5 (n=129), `koala` -10.0 (n=156), `oasst` -7.9 (n=188), `selfinstruct` -7.3 (n=251), `vicuna` -30.1 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 95 → 25 | 12.3 → 25.5 | The candidate response cuts off abruptly at the beginning of the CSS style block, leaving the code incomplete and failing to deliver the requested modal and cha |
| `alpaca:787` | 95 → 25 | 8.4 → 25.3 | The response cuts off abruptly in the middle of writing the regular expression, rendering the code completely unusable and unfinished. |
| `alpaca:788` | 98 → 30 | 8.0 → 25.3 | The response cuts off abruptly mid-code without actually implementing the dynamic programming loop or providing a working program. As a result, it fails to fulf |
| `alpaca:172` | 95 → 30 | 4.3 → 25.5 | The response cuts off abruptly mid-sentence during the explanation and fails to provide the final numerical answer or complete the calculation. |
| `alpaca:313` | 90 → 25 | 9.6 → 25.2 | The response was abruptly cut off mid-string in the main function, leaving the Python script incomplete and syntactically broken. |

Meilleurs gains : `alpaca:128` 10→95, `alpaca:133` 15→100, `can:geostationary_earth_16h` 15→100


## Reproductibilité

- `ref2_mono_qwen25_3b_808` : cible `model:qwen2.5:3b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref2_mono_qwen25_3b_808`
- `ref1_mono_qwen38_27b_808` : cible `model:qwen3.8:27b-q4_K_M` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref1_mono_qwen38_27b_808`
- `ref3_topo_google_adk_supreme_qwen38_moa_808` : cible `arch:topo_google_adk_supreme_qwen38_moa` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808`
- `ref4_topo_supreme_omega_m100_system3_v5_808` : cible `arch:topo_supreme_omega_m100_system3_v5` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808`
- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
