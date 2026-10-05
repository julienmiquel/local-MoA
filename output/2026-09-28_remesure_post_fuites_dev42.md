# 📊 Re-mesure post-remédiation anti-fuite — dev42 (H-20260926-01)

**Date**: 2026-09-28

Comparaison appariée sur la suite `dev42` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 4.11) — arch:topo_cosci_12_supreme_category_hybrid : ΔQ=-16.98, ΔComposite=-10.06 (n=42, σ=4.11) → REJECT ⚠ régression de qualité; arch:topo_google_adk_supreme_moa : ΔQ=-2.74, ΔComposite=+0.66 (n=42, σ=4.11) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 33.4·√(2/π)/√42 + biais 0.00, |Δ| observé même suite 0.08) = 4.11 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔComposite | ΔLatence (s) | σ item composite | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `postfuite_mono3b_dev42_a` ↔ `postfuite_mono3b_dev42_b` | 42 | -2.79 | -0.08 | -4.23 | 33.36 | 20.67 | 24.73 | 0.00 |

**Poolé** : s_AA composite = 33.36, qualité = 20.67, latence = 24.73 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 4.11 | 2.78 | 2.43 | 1.32 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `postfuite_mono3b_dev42_a` | model:qwen2.5:3b | 41/42 | 70.12 | 60.77 | 8.90 | 4.30 | 7.89 | 257 | 359 | 1.0 | 0/1/0 |
| `postfuite_cosci12_dev42_a` | arch:topo_cosci_12_supreme_category_hybrid | 42/42 | 51.48 | 46.13 | 2.84 | 2.15 | 7.34 | 153 | 238 | 1.9 | 0/0/0 |
| `postfuite_supreme_dev42_a` | arch:topo_google_adk_supreme_moa | 42/42 | 65.71 | 56.86 | 4.61 | 4.16 | 7.80 | 259 | 374 | 1.9 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_cosci_12_supreme_category_hybrid | 42 | -16.98 [-27.43, -6.09] | -10.06 [-23.05, 4.09] | 4.11 | 0.9315 | -6.06 | 2.4→0.0 | 13/3/26 | **REJECT ⚠ régression de qualité** |
| arch:topo_google_adk_supreme_moa | 42 | -2.74 [-10.02, 4.29] | +0.66 [-8.84, 11.71] | 4.11 | 0.4816 | -4.29 | 2.4→0.0 | 16/7/19 | **INCONCLUSIVE → agrandir la suite** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_cosci_12_supreme_category_hybrid` | `local_llm_adk/architectures/cosci_12_supreme_category_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_cosci_12_supreme_category_hybrid — détail

ΔQ par sous-dataset : `helpful_base` -8.6 (n=7), `koala` -29.4 (n=9), `oasst` -12.2 (n=10), `selfinstruct` -14.8 (n=13), `vicuna` -24.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:576` | 95 → 0 | 9.2 → 10.2 | The candidate completely failed to follow the prompt. Instead of creating an academic syllabus with chapters and explanations for a Python course, it generated  |
| `alpaca:366` | 78 → 0 | 1.0 → 10.0 | The candidate completely failed to provide any ASCII art of a cat. Instead, it generated a bizarre, repetitive academic analysis about the philosophy of ASCII a |
| `alpaca:761` | 88 → 10 | 7.6 → 5.9 | The candidate completely misunderstands the prompt, hallucinating an instruction to formalize a contradiction in first-order logic rather than explaining the ps |
| `alpaca:233` | 85 → 10 | 4.5 → 3.1 | The candidate response hallucinates a completely different task, drafting an unrequested policy document instead of answering the user's questions about pipelin |
| `alpaca:144` | 100 → 35 | 1.1 → 10.0 | The candidate failed to directly identify the correct multiple-choice option (D), burying the answer in an absurdly over-engineered, pseudo-academic essay that  |

Meilleurs gains : `alpaca:291` 15→78, `alpaca:506` 60→95, `alpaca:250` 55→82


### arch:topo_google_adk_supreme_moa — détail

ΔQ par sous-dataset : `helpful_base` +7.9 (n=7), `koala` -1.0 (n=9), `oasst` -8.3 (n=10), `selfinstruct` -7.5 (n=13), `vicuna` +6.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:366` | 78 → 15 | 1.0 → 2.0 | The model gives an erroneous capability refusal claiming it cannot generate ASCII art, and the tiny shape it provides does not resemble a cat at all. |
| `alpaca:259` | 90 → 35 | 4.0 → 10.7 | The response contains serious physics errors by conflating thermal incandescence (blackbody/graybody radiation) with the photoelectric effect, incorrectly asser |
| `alpaca:5` | 95 → 55 | 42.4 → 6.3 | The response fails to mention the 'claw grip', which is the fundamental culinary safety technique for protecting fingers while cutting. Additionally, it is repe |
| `alpaca:634` | 90 → 50 | 0.6 → 4.2 | The candidate correctly identifies and fixes the transcription errors at the beginning, but unnecessarily includes an unrequested Python script that contains no |
| `alpaca:46` | 68 → 35 | 4.0 → 1.7 | The candidate inexplicably frames the response around 'policy or rules reconciliation,' which is completely irrelevant to the prompt and appears to be a halluci |

Meilleurs gains : `alpaca:354` 30→80, `alpaca:53` 35→78, `alpaca:17` 0→35


## Reproductibilité

- `postfuite_mono3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_dev42_a`
- `postfuite_cosci12_dev42_a` : cible `arch:topo_cosci_12_supreme_category_hybrid` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_cosci12_dev42_a`
- `postfuite_supreme_dev42_a` : cible `arch:topo_google_adk_supreme_moa` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_supreme_dev42_a`
- `postfuite_mono3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_dev42_b`
