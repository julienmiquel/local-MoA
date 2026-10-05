# 📊 Comparatif homogène llama-server pur sur dev92 — Baseline B0 (aa_mono3b_dev92_a) vs Champions E2 / Cascade 3B-7B / Références

**Date**: 2026-09-29

Comparaison appariée sur la suite `dev92` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 2.40) — arch:topo_dynamic_persona_moa : ΔQ=+2.61, ΔComposite=+10.01 (n=92, σ=2.40) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_fast_3b_cascade : ΔQ=+0.03, ΔComposite=+7.79 (n=91, σ=2.40) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_fast_3b_cascade : ΔQ=+0.87, ΔComposite=+6.75 (n=91, σ=2.40) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_google_adk_supreme_qwen38_moa : ΔQ=+5.44, ΔComposite=-21.22 (n=91, σ=2.40) → REJECT; arch:topo_supreme_omega_m100_system3_v5 : ΔQ=-15.99, ΔComposite=-27.51 (n=91, σ=2.40) → REJECT ⚠ régression de qualité; model:qwen3.8:27b-q4_K_M : ΔQ=+17.81, ΔComposite=-37.53 (n=91, σ=2.40) → REJECT.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 16.6·√(2/π)/√92 + biais 0.00, |Δ| observé même suite 2.40) = 2.40 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 6 candidats

> [!WARNING]
> Suite différente pour ref6_mono_3b_concise_e2_808 (s808 ≠ dev92) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour ref5_topo_fast_3b_cascade_808 (s808 ≠ dev92) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour ref3_topo_google_adk_supreme_qwen38_moa_808 (s808 ≠ dev92) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour ref4_topo_supreme_omega_m100_system3_v5_808 (s808 ≠ dev92) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour ref1_mono_qwen38_27b_808 (s808 ≠ dev92) : seules les paires communes comptent.

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔComposite | ΔLatence (s) | σ item composite | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_b` | 92 | -0.50 | -0.35 | -0.18 | 17.87 | 15.92 | 2.08 | 0.00 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_c` | 92 | +1.67 | +2.05 | -0.40 | 16.13 | 14.43 | 2.07 | 0.00 |
| `aa_mono3b_dev92_b` ↔ `aa_mono3b_dev92_c` | 92 | +2.17 | +2.40 | -0.22 | 15.74 | 15.02 | 1.27 | 0.00 |

**Poolé** : s_AA composite = 16.61, qualité = 15.14, latence = 1.85 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.04 | 2.40 | 1.21 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `aa_mono3b_dev92_a` | model:qwen2.5:3b | 92/92 | 66.80 | 55.12 | 5.99 | 5.25 | 11.51 | 345 | 496 | 1.0 | 0/0/0 |
| `persona_b0c_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 69.41 | 65.13 | 2.06 | 1.51 | 4.52 | 132 | 183 | 1.0 | 0/0/0 |
| `ref6_mono_3b_concise_e2_808` | arch:topo_fast_3b_cascade | 807/808 | 68.12 | 64.73 | 1.64 | 1.19 | 3.94 | 104 | 141 | 1.0 | 1/0/0 |
| `ref5_topo_fast_3b_cascade_808` | arch:topo_fast_3b_cascade | 808/808 | 70.16 | 65.15 | 3.12 | 1.54 | 8.96 | 126 | 191 | 1.1 | 0/0/0 |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` | arch:topo_google_adk_supreme_qwen38_moa | 808/808 | 73.05 | 35.64 | 39.38 | 40.86 | 67.64 | 296 | 450 | 0.9 | 0/0/0 |
| `ref4_topo_supreme_omega_m100_system3_v5_808` | arch:topo_supreme_omega_m100_system3_v5 | 808/808 | 55.27 | 33.99 | 22.47 | 25.05 | 25.57 | 165 | 0 | 0.0 | 0/0/0 |
| `ref1_mono_qwen38_27b_808` | model:qwen3.8:27b-q4_K_M | 808/808 | 85.69 | 24.63 | 64.44 | 65.14 | 121.38 | 476 | 764 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_dynamic_persona_moa | 92 | +2.61 [-1.50, 6.46] | +10.01 [5.76, 14.19] | 2.40 | 0.0002 | -3.93 | 0.0→0.0 | 43/20/29 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| arch:topo_fast_3b_cascade | 91 | +0.03 [-5.03, 4.89] | +7.79 [2.47, 13.07] | 2.40 | 0.0020 | -4.09 | 0.0→0.0 | 47/12/32 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| arch:topo_fast_3b_cascade | 91 | +0.87 [-4.26, 6.13] | +6.75 [1.41, 12.21] | 2.40 | 0.0082 | -2.43 | 0.0→0.0 | 42/17/32 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| arch:topo_google_adk_supreme_qwen38_moa | 91 | +5.44 [-0.77, 11.26] | -21.22 [-27.52, -15.50] | 2.40 | 1.0000 | +34.30 | 0.0→0.0 | 61/10/20 | **REJECT** |
| arch:topo_supreme_omega_m100_system3_v5 | 91 | -15.99 [-21.36, -10.41] | -27.51 [-32.90, -22.09] | 2.40 | 1.0000 | +18.49 | 0.0→0.0 | 29/4/58 | **REJECT ⚠ régression de qualité** |
| model:qwen3.8:27b-q4_K_M | 91 | +17.81 [13.93, 21.85] | -37.53 [-45.04, -30.21] | 2.40 | 1.0000 | +64.69 | 0.0→0.0 | 73/10/8 | **REJECT** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_dynamic_persona_moa` | `local_llm_adk/architectures/dynamic_persona_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_qwen38_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_supreme_omega_m100_system3_v5` | `local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` +3.8 (n=14), `koala` -0.5 (n=19), `oasst` +0.5 (n=22), `selfinstruct` +6.5 (n=29), `vicuna` -0.5 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 30 | 3.5 → 0.5 | The candidate's answer is factually incorrect. In computer science, a queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior, while arr |
| `alpaca:228` | 85 → 40 | 15.9 → 5.8 | The candidate failed to write an actual business plan, providing only a generic outline of instructions for each section. Furthermore, it did not integrate any  |
| `alpaca:385` | 45 → 10 | 2.3 → 0.4 | The response is factually incorrect; the AK-47 is an assault rifle firing an intermediate rifle cartridge, not a submachine gun. |
| `alpaca:133` | 45 → 15 | 4.4 → 1.5 | The conversion is completely incorrect. Adding 16 hours to 1:00 PM PST on December 21 results in 5:00 AM on December 22 in Taipei, not 7:00 PM on December 21, a |
| `alpaca:6` | 75 → 45 | 1.1 → 1.6 | The candidate fundamentally misunderstands how crossword puzzles work, incorrectly claiming that black squares are numbered and contain letters. While the welco |

Meilleurs gains : `alpaca:169` 15→75, `alpaca:280` 15→75, `alpaca:559` 30→85


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +8.4 (n=14), `koala` -2.8 (n=19), `oasst` +2.2 (n=22), `selfinstruct` -3.4 (n=29), `vicuna` -1.6 (n=7)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:616` | 100 → 10 | 4.1 → 1.2 | The candidate provides a completely contradictory and nonsensical response. It incorrectly claims the original true statement is false, suggests an incorrect qu |
| `alpaca:211` | 95 → 30 | 3.5 → 0.7 | The candidate's response is factually incorrect. In computer science, a queue is fundamentally an Abstract Data Type (ADT) defined by its interface (FIFO operat |
| `alpaca:570` | 95 → 30 | 2.2 → 0.6 | The candidate failed to identify and correct the major scientific error: excess zinc is indeed toxic/harmful and is primarily excreted through feces, not urine. |
| `alpaca:613` | 100 → 45 | 13.0 → 5.9 | The candidate's mathematical approach is sound and correctly factors the polynomial, but the response cuts off abruptly mid-equation at the very end without pro |
| `alpaca:701` | 90 → 35 | 3.0 → 0.8 | The candidate failed to follow the instruction; it listed the purposes and functions of an introduction section rather than providing actual common phrases to u |

Meilleurs gains : `alpaca:559` 30→95, `alpaca:609` 35→85, `alpaca:102` 35→75


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +2.8 (n=14), `koala` -2.2 (n=19), `oasst` +0.3 (n=22), `selfinstruct` +2.5 (n=29), `vicuna` +0.6 (n=7)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:613` | 100 → 20 | 13.0 → 10.8 | The response cuts off mid-sentence without finding any roots or solving the equation. Furthermore, it uses an inefficient trial-and-error approach instead of fa |
| `alpaca:211` | 95 → 20 | 3.5 → 0.4 | The response is factually incorrect. In computer science, a queue is a quintessential Abstract Data Type (ADT) defined by its behavior (FIFO), whereas concrete  |
| `alpaca:271` | 95 → 30 | 11.9 → 5.8 | The candidate provided an example JSON document instead of a proper data model schema, failed to follow the instruction regarding execution status ('passed or f |
| `alpaca:701` | 90 → 35 | 3.0 → 1.5 | The model failed to provide actual phrases or sentence starters for an academic introduction. Instead, it listed the functions or objectives of an introduction  |
| `alpaca:497` | 85 → 45 | 3.9 → 0.5 | The response provides a headline and contact card rather than a full first-person profile summary (About section) template. It is far too brief and lacks the de |

Meilleurs gains : `alpaca:167` 20→90, `alpaca:559` 30→95, `alpaca:609` 35→95


### arch:topo_google_adk_supreme_qwen38_moa — détail

ΔQ par sous-dataset : `helpful_base` +15.1 (n=14), `koala` -0.8 (n=19), `oasst` +6.8 (n=22), `selfinstruct` +4.4 (n=29), `vicuna` +3.1 (n=7)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:256` | 92 → 0 | 5.5 → 12.1 | The candidate completely refuses to answer the prompt based on hallucinated persona constraints, offering no helpful information about the threat of climate cha |
| `alpaca:763` | 90 → 10 | 5.6 → 5.2 | The candidate completely fails to answer the user's philosophical question, treating it as an input-dependent text reconciliation task and refusing to generate  |
| `alpaca:6` | 75 → 0 | 1.1 → 9.4 | The model completely refused to help with a benign request by adopting an irrelevant persona, and it even cut off mid-sentence. |
| `alpaca:220` | 52 → 0 | 4.7 → 12.6 | The model produced an unnecessary refusal, falsely claiming it cannot write creative rap songs and offering an overly preachy, bureaucratic lecture instead. |
| `alpaca:228` | 85 → 35 | 15.9 → 38.5 | The response began with strong, relevant content tailored specifically to Dwayne Meeks' book, but it cut off abruptly at Section 3 and failed to provide a compl |

Meilleurs gains : `alpaca:169` 15→85, `alpaca:53` 30→95, `alpaca:609` 35→95


### arch:topo_supreme_omega_m100_system3_v5 — détail

ΔQ par sous-dataset : `helpful_base` -10.2 (n=14), `koala` -19.7 (n=19), `oasst` -12.2 (n=22), `selfinstruct` -15.2 (n=29), `vicuna` -32.7 (n=7)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:616` | 100 → 35 | 4.1 → 25.6 | The response began a rigorous mathematical proof to verify the statement, but it cuts off abruptly mid-calculation without completing the proof or reaching a fi |
| `alpaca:576` | 92 → 30 | 11.5 → 25.6 | The response cuts off abruptly at Chapter 2, failing to provide the required list of chapters and explanations for the syllabus. |
| `alpaca:271` | 95 → 35 | 11.9 → 25.2 | The candidate response started with a well-structured entity relationship diagram, but the generation was abruptly cut off at the very beginning of the detailed |
| `alpaca:228` | 85 → 30 | 15.9 → 25.0 | The response abruptly cuts off at the beginning of section 2, leaving the business plan almost entirely unfinished. |
| `alpaca:613` | 100 → 45 | 13.0 → 25.7 | The response correctly identifies factoring by grouping and finds the real root $x = 4$, but it cuts off mid-generation and fails to complete Case 2 to find the |

Meilleurs gains : `alpaca:133` 45→100, `alpaca:303` 55→95, `alpaca:314` 55→95


### model:qwen3.8:27b-q4_K_M — détail

ΔQ par sous-dataset : `helpful_base` +23.1 (n=14), `koala` +19.6 (n=19), `oasst` +19.9 (n=22), `selfinstruct` +12.4 (n=29), `vicuna` +18.1 (n=7)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:496` | 95 → 65 | 14.0 → 127.2 | The assessment design is well-structured, covers relevant topics from beginner to intermediate levels, and provides clear expected answers. However, the respons |
| `alpaca:228` | 85 → 68 | 15.9 → 121.5 | The business plan is well-structured, detailed, and effectively integrates the themes from Dwayne Meeks' book. However, the response abruptly cuts off mid-sente |
| `alpaca:271` | 95 → 88 | 11.9 → 123.1 | The data model is thorough, well-structured, and accurately covers all requested entities and specific constraints (date, passed/failed status). The response wa |
| `alpaca:556` | 75 → 68 | 4.8 → 62.1 | The analysis offers thoughtful observations on framing, lighting, and motifs, but it contains a major factual hallucination by repeatedly crediting John Toll as |
| `alpaca:407` | 95 → 90 | 5.3 → 59.8 | The response is comprehensive, clearly organized, and highly informative. However, it makes a factual error regarding the operating temperature, confusing ~40 K |

Meilleurs gains : `alpaca:280` 15→92, `alpaca:290` 30→100, `alpaca:559` 30→95


## Reproductibilité

- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `persona_b0c_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 0, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_b0c_dev92`
- `ref6_mono_3b_concise_e2_808` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/ref6_mono_3b_concise_e2_808`
- `ref5_topo_fast_3b_cascade_808` : cible `arch:topo_fast_3b_cascade` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/ref5_topo_fast_3b_cascade_808`
- `ref3_topo_google_adk_supreme_qwen38_moa_808` : cible `arch:topo_google_adk_supreme_qwen38_moa` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808`
- `ref4_topo_supreme_omega_m100_system3_v5_808` : cible `arch:topo_supreme_omega_m100_system3_v5` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808`
- `ref1_mono_qwen38_27b_808` : cible `model:qwen3.8:27b-q4_K_M` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref1_mono_qwen38_27b_808`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
