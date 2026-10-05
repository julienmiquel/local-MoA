# 📊 Comparatif 4 Références Stables AlpacaEval 808 (MoA Corrigé vs Baselines Mono-Modèles & RSI)

**Date**: 2026-09-28

Comparaison appariée sur la suite `s808` contre la baseline `model:qwen3.8:27b-q4_K_M` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 1.00) — arch:topo_google_adk_supreme_qwen38_moa : ΔQ=-12.64, ΔComposite=+11.01 (n=808, σ=1.00) → ADOPT ⚠ régression de qualité; arch:topo_supreme_omega_m100_system3_v5 : ΔQ=-30.42, ΔComposite=+9.37 (n=808, σ=1.00) → ADOPT ⚠ régression de qualité; model:qwen2.5:3b : ΔQ=-20.33, ΔComposite=+29.45 (n=807, σ=1.00) → ADOPT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 3 candidats

> [!WARNING]
> Suite `s808` contient des items canoniques sur lesquels le code du dépôt a été réglé (contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.

## Classement

| Run | Cible | n valides/total | Qualité | Composite | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis juge/backend/erreurs |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref1_mono_qwen38_27b_808` | model:qwen3.8:27b-q4_K_M | 808/808 | 85.69 | 24.63 | 64.44 | 65.14 | 121.38 | 476 | 764 | 1.0 | 0/0/0 |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` | arch:topo_google_adk_supreme_qwen38_moa | 808/808 | 73.05 | 35.64 | 39.38 | 40.86 | 67.64 | 296 | 450 | 0.9 | 0/0/0 |
| `ref4_topo_supreme_omega_m100_system3_v5_808` | arch:topo_supreme_omega_m100_system3_v5 | 808/808 | 55.27 | 33.99 | 22.47 | 25.05 | 25.57 | 165 | 0 | 0.0 | 0/0/0 |
| `ref2_mono_qwen25_3b_808` | model:qwen2.5:3b | 807/808 | 65.35 | 54.08 | 6.90 | 6.46 | 12.21 | 288 | 0 | 0.0 | 1/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_google_adk_supreme_qwen38_moa | 808 | -12.64 [-14.52, -11.01] | +11.01 [8.09, 13.70] | 1.00 | 0.0002 | -25.07 | 0.0→0.0 | 141/238/429 | **ADOPT ⚠ régression de qualité** |
| arch:topo_supreme_omega_m100_system3_v5 | 808 | -30.42 [-32.05, -28.71] | +9.37 [7.40, 11.37] | 1.00 | 0.0002 | -41.97 | 0.0→0.0 | 54/125/629 | **ADOPT ⚠ régression de qualité** |
| model:qwen2.5:3b | 807 | -20.33 [-21.90, -18.81] | +29.45 [26.75, 32.15] | 1.00 | 0.0002 | -57.53 | 0.0→0.0 | 62/102/643 | **ADOPT ⚠ régression de qualité** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_google_adk_supreme_qwen38_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_supreme_omega_m100_system3_v5` | `local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_google_adk_supreme_qwen38_moa — détail

ΔQ par sous-dataset : `canonical` +1.4 (n=8), `helpful_base` -12.9 (n=129), `koala` -15.3 (n=156), `oasst` -13.8 (n=188), `selfinstruct` -11.5 (n=252), `vicuna` -9.0 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:300` | 100 → 0 | 77.6 → 7.6 | The response cut off prematurely with an unexecuted tool call and failed to provide any PyGame code or answer the prompt. |
| `alpaca:107` | 95 → 0 | 83.1 → 67.9 | The model hallucinates a persona, refuses to answer the user's straightforward DIY question, and provides an entirely irrelevant essay on software system archit |
| `alpaca:221` | 95 → 0 | 105.0 → 8.3 | The candidate provided an irrelevant refusal snippet instead of fulfilling the user's request for a business proposal. |
| `alpaca:256` | 95 → 0 | 84.2 → 12.1 | The candidate completely refuses to answer the prompt based on hallucinated persona constraints, offering no helpful information about the threat of climate cha |
| `alpaca:295` | 95 → 0 | 87.0 → 66.6 | The model completely failed to answer the user's prompt, hallucinating a restricted persona ('System Architecture Agent') and providing an unsolicited software  |

Meilleurs gains : `alpaca:169` 30→85, `alpaca:291` 35→85, `alpaca:471` 45→95


### arch:topo_supreme_omega_m100_system3_v5 — détail

ΔQ par sous-dataset : `canonical` -13.6 (n=8), `helpful_base` -34.5 (n=129), `koala` -32.2 (n=156), `oasst` -30.8 (n=188), `selfinstruct` -22.5 (n=252), `vicuna` -46.9 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:409` | 95 → 10 | 25.6 → 25.0 | The candidate provides a completely fabricated analysis claiming the song has no verses and only repeats the chorus, which is entirely false. Furthermore, the r |
| `alpaca:390` | 90 → 15 | 55.6 → 25.3 | The response suffered a severe generation failure, entering an infinite loop while drawing the ASCII art and cutting off completely without providing the reques |
| `alpaca:766` | 100 → 25 | 80.7 → 25.8 | The candidate's response cuts off abruptly mid-sentence during Step 2, failing to finish the calculation or provide the final answer to the user's question. |
| `alpaca:787` | 98 → 25 | 115.9 → 25.3 | The response cuts off abruptly in the middle of writing the regular expression, rendering the code completely unusable and unfinished. |
| `alpaca:109` | 85 → 15 | 37.3 → 25.0 | The response cuts off mid-sentence and completely hallucinates the song's genre, lyrics, and musical elements, entirely missing that it is a legendary Latin roc |

Meilleurs gains : `alpaca:161` 40→92, `can:geostationary_earth_16h` 68→100, `alpaca:120` 10→35


### model:qwen2.5:3b — détail

ΔQ par sous-dataset : `canonical` -13.4 (n=8), `helpful_base` -26.9 (n=129), `koala` -22.2 (n=156), `oasst` -22.9 (n=188), `selfinstruct` -15.2 (n=251), `vicuna` -16.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:465` | 95 → 0 | 50.4 → 1.5 | The model completely fails to identify one of the most famous historical documents in modern history, incorrectly claiming it does not have information and sugg |
| `alpaca:409` | 95 → 5 | 25.6 → 2.9 | The candidate completely hallucinates the lyrics of one of the most famous pop songs in history and contradicts itself by stating there is no third verse right  |
| `alpaca:773` | 98 → 10 | 67.6 → 10.1 | The candidate makes catastrophic reasoning errors: it inexplicably subtracts the time life began (3.5 billion years ago) from the age of the universe (13.8 bill |
| `alpaca:128` | 95 → 10 | 27.9 → 4.7 | The response is heavily hallucinated and factually incorrect, claiming the US-Canada border is not an international boundary and inventing bizarre border crossi |
| `alpaca:133` | 100 → 15 | 34.3 → 4.3 | The candidate's calculation is completely incorrect: Pacific Standard Time in December is UTC-8 (not UTC-7), the UTC conversion was done backwards, and the resu |

Meilleurs gains : `alpaca:410` 25→95, `alpaca:350` 10→55, `alpaca:347` 35→75


## Reproductibilité

- `ref1_mono_qwen38_27b_808` : cible `model:qwen3.8:27b-q4_K_M` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref1_mono_qwen38_27b_808`
- `ref3_topo_google_adk_supreme_qwen38_moa_808` : cible `arch:topo_google_adk_supreme_qwen38_moa` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808`
- `ref4_topo_supreme_omega_m100_system3_v5_808` : cible `arch:topo_supreme_omega_m100_system3_v5` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808`
- `ref2_mono_qwen25_3b_808` : cible `model:qwen2.5:3b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref2_mono_qwen25_3b_808`
