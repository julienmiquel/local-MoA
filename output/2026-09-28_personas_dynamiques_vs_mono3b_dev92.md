# 📊 H-20260927-01 — variantes à personas vs mono qwen2.5:3b (B0), dev92

**Date**: 2026-09-28

Comparaison appariée sur la suite `dev92` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 2.40) — arch:topo_dynamic_persona_moa : ΔQ=+0.15, ΔComposite=+1.29 (n=92, σ=2.40) → INCONCLUSIVE → agrandir la suite; arch:topo_dynamic_persona_moa : ΔQ=+0.48, ΔComposite=+1.02 (n=92, σ=2.40) → INCONCLUSIVE → agrandir la suite; arch:topo_dynamic_persona_moa : ΔQ=-1.38, ΔComposite=-0.44 (n=92, σ=2.40) → REJECT; arch:topo_dynamic_persona_moa : ΔQ=-1.00, ΔComposite=-0.38 (n=92, σ=2.40) → REJECT; arch:topo_dynamic_persona_moa : ΔQ=+2.61, ΔComposite=+10.01 (n=92, σ=2.40) → ADOPT (provisoire, dev) → confirmer sur holdout*.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 16.6·√(2/π)/√92 + biais 0.00, |Δ| observé même suite 2.40) = 2.40 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 5 candidats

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
| `persona_dyn2n1_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 66.96 | 56.41 | 9.03 | 7.94 | 16.45 | 166 | 698 | 5.0 | 0/0/0 |
| `persona_none3_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 67.28 | 56.14 | 9.60 | 7.93 | 18.25 | 173 | 780 | 4.0 | 0/0/0 |
| `persona_static_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 65.42 | 54.68 | 9.03 | 7.50 | 17.51 | 176 | 731 | 4.0 | 0/0/0 |
| `persona_none3_dev92_bis` | arch:topo_dynamic_persona_moa | 92/92 | 65.80 | 54.74 | 9.43 | 7.81 | 18.15 | 176 | 776 | 4.0 | 0/0/0 |
| `persona_b0c_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 69.41 | 65.13 | 2.06 | 1.51 | 4.52 | 132 | 183 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_dynamic_persona_moa | 92 | +0.15 [-4.26, 4.05] | +1.29 [-3.16, 5.54] | 2.40 | 0.2909 | +3.04 | 0.0→0.0 | 41/17/34 | **INCONCLUSIVE → agrandir la suite** |
| arch:topo_dynamic_persona_moa | 92 | +0.48 [-4.18, 4.89] | +1.02 [-3.81, 5.61] | 2.40 | 0.3372 | +3.61 | 0.0→0.0 | 40/18/34 | **INCONCLUSIVE → agrandir la suite** |
| arch:topo_dynamic_persona_moa | 92 | -1.38 [-5.47, 2.46] | -0.44 [-4.71, 3.67] | 2.40 | 0.5884 | +3.04 | 0.0→0.0 | 31/16/45 | **REJECT** |
| arch:topo_dynamic_persona_moa | 92 | -1.00 [-6.50, 3.83] | -0.38 [-6.09, 4.78] | 2.40 | 0.5606 | +3.44 | 0.0→0.0 | 39/16/37 | **REJECT** |
| arch:topo_dynamic_persona_moa | 92 | +2.61 [-1.50, 6.46] | +10.01 [5.76, 14.19] | 2.40 | 0.0002 | -3.93 | 0.0→0.0 | 43/20/29 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_dynamic_persona_moa` | `local_llm_adk/architectures/dynamic_persona_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` +2.7 (n=14), `koala` +1.0 (n=19), `oasst` -3.0 (n=22), `selfinstruct` +0.7 (n=29), `vicuna` +0.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:613` | 100 → 10 | 13.0 → 12.0 | The candidate's response is mathematically incorrect from the start: 27 - 36 + 18 - 24 equals -15, not 0, so x = 3 is not a root. The polynomial easily factors  |
| `alpaca:303` | 55 → 15 | 5.7 → 8.0 | The candidate failed to start an interactive roleplay, instead outputting a nonsensical script with hallucinated meta-text. It wrote lines for both characters,  |
| `alpaca:392` | 85 → 45 | 5.1 → 8.1 | The candidate failed to format the response as a clear list of pros and cons as requested. Additionally, the content is repetitive, disorganized, and makes ques |
| `alpaca:616` | 100 → 60 | 4.1 → 8.7 | The mathematical proof provided is accurate and clearly verifies the statement. However, the response inappropriately includes meta-evaluation commentary refere |
| `alpaca:496` | 95 → 60 | 14.0 → 7.7 | The user requested a skill assessment questioner (questionnaire), but the model provided only a single coding question. While the single question and solution a |

Meilleurs gains : `alpaca:559` 30→92, `alpaca:609` 35→95, `alpaca:102` 35→70


### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` +6.9 (n=14), `koala` -7.3 (n=19), `oasst` +2.5 (n=22), `selfinstruct` +1.1 (n=29), `vicuna` -0.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 30 | 3.5 → 3.6 | The candidate provides a factually incorrect explanation. In computer science, a queue is fundamentally an Abstract Data Type (ADT) defined by its behavior (FIF |
| `alpaca:570` | 95 → 35 | 2.2 → 3.9 | The candidate failed to identify the major scientific error: excess zinc is indeed toxic and harmful, and it is primarily excreted through feces rather than uri |
| `alpaca:228` | 85 → 45 | 15.9 → 20.9 | Instead of actually writing a detailed business plan incorporating the specific themes and principles from Dwayne Meeks' book, the candidate provided a generic  |
| `alpaca:496` | 95 → 55 | 14.0 → 16.5 | The candidate provides only a single coding problem instead of a comprehensive assessment questionnaire. Additionally, the sample output provided contains logic |
| `alpaca:542` | 95 → 55 | 2.4 → 5.3 | The candidate correctly identifies option A and accurately defines the word. However, it bizarrely hallucinates an evaluation comparing non-existent 'Candidate  |

Meilleurs gains : `alpaca:559` 30→92, `alpaca:609` 35→95, `alpaca:102` 35→85


### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` +1.5 (n=14), `koala` -6.9 (n=19), `oasst` -1.5 (n=22), `selfinstruct` +2.3 (n=29), `vicuna` -6.4 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 30 | 3.5 → 3.9 | The candidate has the core concepts backwards. A queue is formally an Abstract Data Type (ADT) because it specifies behavior (FIFO, enqueue, dequeue) without di |
| `alpaca:392` | 85 → 30 | 5.1 → 5.1 | The response contains nonsensical points, such as claiming hearing loss would help you hear screaming kids more clearly. Additionally, it leaks meta-commentary  |
| `alpaca:496` | 95 → 45 | 14.0 → 12.2 | Instead of providing an actual skill assessment questionnaire with test questions, the candidate generated a meta-prompt and outline describing what such a ques |
| `alpaca:6` | 75 → 45 | 1.1 → 6.2 | The response contains major factual errors about the basic mechanics of crossword puzzles, falsely stating that black squares contain the answers and white squa |
| `alpaca:782` | 85 → 55 | 6.0 → 9.0 | The response contains serious historical inaccuracies, such as claiming Maya systems influenced European Renaissance scholars. It also shows muddled counterfact |

Meilleurs gains : `alpaca:559` 30→92, `alpaca:609` 35→85, `alpaca:102` 35→82


### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` +6.0 (n=14), `koala` -0.3 (n=19), `oasst` -4.2 (n=22), `selfinstruct` -3.6 (n=29), `vicuna` +3.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:616` | 100 → 0 | 4.1 → 7.8 | The candidate completely fails mathematically and logically. The mathematical statement is true, but the model claims it is false using an absurd 'counterexampl |
| `alpaca:211` | 95 → 25 | 3.5 → 3.8 | The candidate's answer is conceptually backwards: a queue is fundamentally an Abstract Data Type (ADT) defined by its behavior (FIFO, enqueue, dequeue) and impl |
| `alpaca:570` | 95 → 25 | 2.2 → 4.3 | The candidate failed to identify the major scientific error: excess zinc is indeed toxic and harmful (causing copper deficiency, nausea, immune dysfunction, etc |
| `alpaca:392` | 85 → 30 | 5.1 → 6.4 | The response contains serious factual contradictions—claiming that hearing damage protects against hearing damage—and bizarrely concludes with leaked evaluator  |
| `alpaca:610` | 95 → 45 | 1.3 → 5.5 | The response contains significant factual errors: it misstates the publication year as 1967 instead of 1988, and it incorrectly portrays Matilda's neglectful, a |

Meilleurs gains : `alpaca:559` 30→90, `alpaca:609` 35→95, `alpaca:133` 45→95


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


## Reproductibilité

- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `persona_dyn2n1_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'dynamic', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_dyn2n1_dev92`
- `persona_none3_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_none3_dev92`
- `persona_static_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'static', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_static_dev92`
- `persona_none3_dev92_bis` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 2, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_none3_dev92_bis`
- `persona_b0c_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 0, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_b0c_dev92`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
