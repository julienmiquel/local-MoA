# 📊 Re-mesure post-remédiation anti-fuite — holdout60 (H-20260926-01)

**Date**: 2026-09-28

Comparaison appariée sur la suite `holdout60` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, σ_noise 3.44) — arch:topo_cosci_12_supreme_category_hybrid : ΔQ=-24.63, ΔComposite=-20.65 (n=60, σ=3.44) → REJECT ⚠ régression de qualité; arch:topo_google_adk_supreme_moa : ΔQ=-9.32, ΔComposite=-8.72 (n=60, σ=3.44) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 33.4·√(2/π)/√60 + biais 0.00) = 3.44 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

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
| `postfuite_mono3b_holdout60` | model:qwen2.5:3b | 60/60 | 68.90 | 59.53 | 4.51 | 3.87 | 7.97 | 288 | 395 | 1.0 | 0/0/0 |
| `postfuite_cosci12_holdout60` | arch:topo_cosci_12_supreme_category_hybrid | 60/60 | 44.27 | 38.89 | 2.73 | 2.22 | 6.28 | 160 | 231 | 1.9 | 0/0/0 |
| `postfuite_supreme_holdout60` | arch:topo_google_adk_supreme_moa | 60/60 | 59.58 | 50.81 | 4.58 | 4.51 | 7.96 | 255 | 369 | 2.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔComposite [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| arch:topo_cosci_12_supreme_category_hybrid | 60 | -24.63 [-34.02, -14.97] | -20.65 [-30.81, -9.86] | 3.44 | 1.0000 | -1.78 | 0.0→0.0 | 12/12/36 | **REJECT ⚠ régression de qualité** |
| arch:topo_google_adk_supreme_moa | 60 | -9.32 [-15.90, -2.87] | -8.72 [-15.56, -1.94] | 3.44 | 0.9943 | +0.07 | 0.0→0.0 | 21/7/32 | **REJECT ⚠ régression de qualité** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_cosci_12_supreme_category_hybrid` | `local_llm_adk/architectures/cosci_12_supreme_category_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_cosci_12_supreme_category_hybrid — détail

ΔQ par sous-dataset : `helpful_base` -1.1 (n=10), `koala` -32.3 (n=10), `oasst` -32.4 (n=13), `selfinstruct` -22.3 (n=19), `vicuna` -37.5 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:648` | 92 → 0 | 2.2 → 9.8 | The candidate completely failed to follow the instruction, hallucinating a large distributed system architecture document (Kafka, Flink, Cassandra, etc.) instea |
| `alpaca:23` | 95 → 10 | 5.8 → 3.0 | The candidate appears to have hallucinated a completely different prompt about reconciling conflicting policy rules regarding authorship recognition, entirely f |
| `alpaca:216` | 90 → 10 | 7.8 → 3.0 | The candidate completely misunderstood the prompt, generating a corporate compliance policy rather than ideas for a marketing quiz. It also abruptly cut off mid |
| `alpaca:315` | 90 → 10 | 4.6 → 3.0 | The candidate completely misunderstands the request, generating a rigid corporate/legal policy document about memoir writing rather than offering collaborative  |
| `alpaca:418` | 85 → 5 | 6.7 → 3.0 | The candidate completely failed to answer the question, instead generating a bizarre corporate/legal policy document template before cutting off mid-sentence. |

Meilleurs gains : `alpaca:484` 30→85, `alpaca:43` 45→92, `alpaca:20` 35→68


### arch:topo_google_adk_supreme_moa — détail

ΔQ par sous-dataset : `helpful_base` +3.0 (n=10), `koala` -12.3 (n=10), `oasst` -7.8 (n=13), `selfinstruct` -16.0 (n=19), `vicuna` -7.5 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:262` | 100 → 20 | 0.1 → 1.6 | The model gave the incorrect answer ('No') despite the sender explicitly wanting to arrange a chat because a chatbot could improve things. Furthermore, it faile |
| `alpaca:174` | 100 → 30 | 1.1 → 0.5 | The response is factually inaccurate; the canonical second messenger that acts on the endoplasmic reticulum to trigger calcium release is inositol 1,4,5-trispho |
| `alpaca:720` | 85 → 15 | 0.8 → 1.9 | The model failed to recognize that the provided text was the Airbnb excerpt and missed the location entirely ('Grass Valley, CA'), erroneously claiming the prom |
| `alpaca:717` | 65 → 10 | 1.0 → 1.1 | The model failed to recognize that the underscore was used to indicate the target word 'keep'. It incorrectly treated the actual word as a blank placeholder and |
| `alpaca:379` | 52 → 0 | 8.1 → 1.5 | The candidate failed completely by responding in French to an English prompt and incorrectly refusing the request under the false claim that average historical  |

Meilleurs gains : `alpaca:43` 45→88, `alpaca:163` 60→95, `alpaca:20` 35→65


## Reproductibilité

- `postfuite_mono3b_holdout60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_holdout60`
- `postfuite_cosci12_holdout60` : cible `arch:topo_cosci_12_supreme_category_hybrid` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_cosci12_holdout60`
- `postfuite_supreme_holdout60` : cible `arch:topo_google_adk_supreme_moa` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_supreme_holdout60`
- `postfuite_mono3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_dev42_a`
- `postfuite_mono3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_dev42_b`
