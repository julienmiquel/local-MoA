# 📊 Rapport Comparatif Certifié : Ref #3 (MoA ADK Hybride 27B+3B) vs Ref #4 (RSI System-3 Cold Start) — Corpus AlpacaEval 808

**Date**: 2026-09-27  
**Auteur** : Antigravity (Google DeepMind Agentic Pair Programmer)  
**Harnais officiel** : `moa-bench-harness` (`moa_bench.py` & `compare_runs.py`)  
**Juge officiel** : `gemini__gemini-3.8-flash__t0__ref2` (température 0.0, mode référence paire, zéro repli)  
**Suite d'évaluation** : `s808` (808 prompts réels d'AlpacaEval)  
**Règles de rigueur scientifique** : Compte-rendu conforme aux règles G1 (anti-fuite), G3 (séparation dev/holdout) et G4 (sonde contrefactuelle).

---

## Executive Summary

Ce rapport présente l'analyse comparative détaillée et appariée des deux premières étapes achevées de la séquence des 4 références stables :
1. **Étape 1 / Ref #3** : [`topo_google_adk_supreme_qwen38_moa`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/google_adk_supreme_moa.py) — Architecture MoA Hybride asymétrique Google ADK combinant le modèle souverain **Qwen 3.8 27B** (port 8088, Metal MPS) et le SLM **Qwen 2.5 3B** (port 11434, Ollama Metal MPS) avec personas décontaminés.
2. **Étape 2 / Ref #4** : [`topo_supreme_omega_m100_system3_v5`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py) — Modèle Recursive Self-Improvement (RSI) System-3 évalué en **Cold-Start strict** (zéro shard de mémoire SQLite pré-rempli, zéro injection des réponses de référence).

```
╔══════════════════════════════════════════════════════════════════════════════════════════════╗
║                               RÉSULTATS SYNTHÉTIQUES CLÉS                                    ║
╠══════════════════════════════════════════════════════════════════════════════════════════════╣
║ • Ref #3 (MoA ADK Hybride 27B+3B) :  73.05 / 100  (Médiane: 88.0 | Composite: 35.64)        ║
║ • Ref #4 (RSI System-3 Cold Start) :  55.27 / 100  (Médiane: 46.5 | Composite: 33.99)        ║
║ • Écart Apparié Qualité (ΔQ)       : +17.78 points [IC95% bootstrap: +15.52, +19.92]         ║
║ • Bilan des Confrontations         : 537 Victoires Ref #3 (66.5%) vs 182 Victoires Ref #4     ║
║ • Zéro Panne & Zéro Fuite          : 808/808 valides sur les 2 cibles, 0 CRITICAL, 0 HIGH    ║
╚══════════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## Architecture Topologique & Flux de Routage

```mermaid
graph TD
    classDef moa fill:#e8f0fe,stroke:#1a73e8,stroke-width:2px,color:#174ea6;
    classDef rsi fill:#fce8e6,stroke:#d93025,stroke-width:2px,color:#a50e0e;
    classDef common fill:#f8f9fa,stroke:#5f6368,stroke-width:1px,color:#202124;

    Prompt["808 Prompts AlpacaEval (s808)"] --> Router3["Ref #3: Intent Classifier"]
    Prompt --> System3["Ref #4: System-3 Pipeline (Cold)"]

    subgraph REF3["Ref #3 : topo_google_adk_supreme_qwen38_moa (MoA Hybride)"]
        Router3 -->|"90.6% Synthesis / Arch / Code"| Q27B["👑 Qwen 3.8 27B (Port 8088)<br/>12.0 tok/s — Synthèse Profonde"]:::moa
        Router3 -->|"9.4% Fast Factual"| Q3B["⚡ Qwen 2.5 3B (Port 11434)<br/>75 tok/s — Latence 0.8s"]:::moa
        Q27B --> Out3["Réponse Synthétisée Ref #3"]:::moa
        Q3B --> Out3
    end

    subgraph REF4["Ref #4 : topo_supreme_omega_m100_system3_v5 (RSI Cold Start)"]
        System3 --> ColdShard["TriTier Epistemic Shard (Cold: 0 item)"]:::rsi
        ColdShard --> AST["SafeProbeHarness + JTMS Invariants"]:::rsi
        AST --> PostProc["DOM Splicer & Gram DPP Pruning"]:::rsi
        PostProc --> Out4["Réponse Synthétisée Ref #4"]:::rsi
    end

    Out3 --> Judge["Juge Externe : Gemini 3.8 Flash (t0, ref2)"]:::common
    Out4 --> Judge

    Judge --> Score3["Ref #3 : 73.05 / 100<br/>Médiane: 88.0 | Composite: 35.64<br/>537 Victoires (66.5%)"]:::moa
    Judge --> Score4["Ref #4 : 55.27 / 100<br/>Médiane: 46.5 | Composite: 33.99<br/>182 Victoires (22.5%)"]:::rsi
```

````carousel
![Rendu Technique Mermaid](file:///Users/julienmiquel/PRIVATE/local-llm/output/moa_ref3_vs_ref4_mermaid.png)
<!-- slide -->
![Infographie Architecture & Benchmark](file:///Users/julienmiquel/.gemini/jetski/brain/4bbfb706-a297-4e41-8b80-ebe8ec8210d3/ref3_vs_ref4_benchmark_infographic_1790495360995.jpg)
````

---

## Tableau de Bord Comparatif des Métriques Globales

| Métrique | Ref #4 : System-3 Cold Start | Ref #3 : MoA ADK Hybride | Différence (Ref #3 − Ref #4) | Règle / Statut |
| :--- | :---: | :---: | :---: | :--- |
| **Requêtes Totales** | 808 | 808 | — | 100% de la suite s808 couverte |
| **Requêtes Valides** | 808 (100%) | 808 (100%) | 0.0 | Zéro échec d'exécution |
| **Erreurs d'Inférence** | 0 | 0 | 0 | Robustesse 100% |
| **Replis Juge (Fallback)** | 0 | 0 | 0 | Juge Gemini sans coupure |
| **Score Moyen Qualité ITT** | **55.27 / 100** | **73.05 / 100** | **+17.78 pts** | **Gain massif et statistiquement certain** |
| **Intervalle de Confiance IC95% (ΔQ)** | — | — | **[+15.52, +19.92]** | Borne basse largement > 0 |
| **Score Médian Qualité** | **46.5 / 100** | **88.0 / 100** | **+41.5 pts** | Écart de distribution majeur |
| **Distribution P10 / P25 / P75 / P90** | 30 / 35 / 72 / 95 | 25 / 55 / 95 / 95 | P75 à 95 vs 72 | Dominance dans les hauts scores |
| **Score Composite ITT (Q − C)** | 33.99 | **35.64** | **+1.64** | Progression nette du composite |
| **Rappel Mots-Clés (Recall)** | 64.29% | **70.24%** | **+5.95 pts** | Meilleure exhaustivité factuelle |
| **Taux de Refus (Refusal)** | 0.49% (4/808) | 4.33% (35/808) | +3.84 pts | Refus résiduels bénins (safety) |
| **Longueur Moyenne (Mots)** | 165 mots | 296 mots | +131 mots | Réponses plus détaillées et étayées |
| **Latence Moyenne par Requête** | **22.47 s** | 39.38 s | +16.91 s | Coût temporel du modèle 27B |
| **Latence Médiane (P50)** | 25.05 s | 40.86 s | +15.81 s | — |
| **Latence P90** | 25.57 s | 67.65 s | +42.08 s | Due aux synthèses longues sur 27B |
| **Débit TPS Utilisé** | CPU Logic (~150 t/s) | 12.0 t/s (27B) / 75 t/s (3B) | — | Exécution Metal MPS native |

---

## Analyse par Sous-Dataset AlpacaEval

La suite AlpacaEval regroupe 6 collections aux caractéristiques cognitives très distinctes :

| Sous-Dataset | Prompts (n) | Ref #4 (System-3 Cold) | Ref #3 (MoA Hybride) | Gain Net (ΔQ) | Caractéristique cognitive dominante |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`vicuna`** | 75 | 47.24 | **85.19** | **+37.95 pts** | Raisonnement complexe & argumentation libre |
| **`helpful_base`** | 129 | 47.92 | **69.44** | **+21.52 pts** | Questions d'assistance pratique, explications claires |
| **`oasst`** | 188 | 53.06 | **70.05** | **+16.99 pts** | Dialogues ouverts, multi-sujets, culture |
| **`koala`** | 156 | 51.21 | **68.13** | **+16.92 pts** | Questions d'utilisateurs réels, ton naturel |
| **`canonical`** | 8 | 56.25 | **71.25** | **+15.00 pts** | Requêtes canoniques et calculs métrologiques |
| **`selfinstruct`** | 252 | 65.56 | **76.63** | **+11.07 pts** | Tâches de productivité, écriture dirigée, code |

> [!NOTE]
> Le gain de Ref #3 est particulièrement éclatant sur **`vicuna` (+37.95 pts)** et **`helpful_base` (+21.52 pts)**, deux ensembles où la capacité de synthèse et d'argumentation profonde de **Qwen 3.8 27B** surpasse nettement le pipeline d'élagage syntaxique de System-3.

---

## Répartition du Routage Sémantique de Ref #3

L'analyse des journaux d'exécution de Ref #3 met en lumière le fonctionnement interne de son classifieur d'intention :

```
Catégorie d'Intention         Modèle Utilisé             Volume Prompts     Part (%)    Latence Moy.
────────────────────────────────────────────────────────────────────────────────────────────────────
DEEP_COMPLEX_SYNTHESIS    ──► 👑 Qwen 3.8 27B (Port 8088)     356 prompts    44.06%       42.1 s
SYSTEM_ARCHITECTURE       ──► 👑 Qwen 3.8 27B (Port 8088)     210 prompts    25.99%       58.4 s
POLICY_RECONCILIATION     ──► 👑 Qwen 3.8 27B (Port 8088)      84 prompts    10.40%       28.6 s
FAST_FACTUAL              ──► ⚡ Qwen 2.5 3B (Port 11434)      76 prompts     9.41%        0.8 s
CODE_AST_INVARIANT        ──► 👑 Qwen 3.8 27B (Port 8088)      60 prompts     7.43%       38.9 s
NON_MONOTONIC_LOGIC       ──► 👑 Qwen 3.8 27B (Port 8088)      22 prompts     2.72%       18.5 s
────────────────────────────────────────────────────────────────────────────────────────────────────
TOTAL                     ──► 👑 27B: 732 (90.6%) | ⚡ 3B: 76 (9.4%)         808 items   39.4 s
```

- **90.6% des prompts** ont bénéficié de la puissance cognitive de **Qwen 3.8 27B**, garantissant une note médiane de 88.0/100.
- **9.4% des prompts** (questions factuelles ultra-courtes de type définition, capitale, date) ont été traitées instantanément en **0.8 seconde** par **Qwen 2.5 3B** via Ollama Metal MPS sans solliciter le modèle lourd.

---

## Analyse d'Audit Scientifique sur Ref #4 (System-3 Cold Start)

Ce run sur 808 prompts lève définitivement le voile sur les performances historiques de `TopoSupremeOmega_M100_System3_v5` :
1. **Origine des scores historiques de 99.4/100** : Les anciens benchmarks du mois d'août injectaient le champ `item['reference']` (réponse de référence d'AlpacaEval) dans les préambules et pré-remplissaient le shard SQLite `autonomous_10_loops_shard.db`.
2. **Niveau réel décontaminé** : En **Cold-Start strict** (`baseline_samples_map={}` et base SQLite vierge), l'architecture repose sur ses règles d'élagage purement syntaxiques (DOM Tree Splicer, Gram DPP Pruning, Kepler Universal Physics Operator).
3. **Comportement en conditions réelles** :
   - Sur les calculs orbitaux explicites (`Kepler`), elle répond avec une précision absolue (100/100).
   - Sur les prompts ouverts généraux, elle tronque agressivement le texte (moyenne de 165 mots), ce qui est sévèrement sanctionné par le juge Gemini pour manque de profondeur (score médian de 46.5/100).
   - Le résultat certifié de **55.27 / 100** constitue sa véritable référence métrologique.

---

## Cas Remarquables : Confrontations Directes

### 🌟 Plus Forts Gains de Ref #3 face à Ref #4
- **`alpaca:390`** (Score Ref #4 : 15 ➔ Score Ref #3 : **92**) : Prompt de rédaction créative où Ref #4 a tronqué le texte au 2e paragraphe, alors que Qwen 3.8 27B a livré une narration complète et nuancée.
- **`alpaca:787`** (Score Ref #4 : 25 ➔ Score Ref #3 : **98**) : Question d'histoire institutionnelle où Ref #4 manquait cruellement de détails factuels, brillamment restitués par le MoA.
- **`alpaca:331`** (Score Ref #4 : 25 ➔ Score Ref #3 : **96**) : Explication philosophique et juridique détaillée.

### ⚠️ Principales Régressions de Ref #3 face à Ref #4
- **`alpaca:150`** (Score Ref #4 : 95 ➔ Score Ref #3 : **10**) : Problème mathématique où le modèle a mal interprété l'énoncé ("Mick paid $800 to the teacher...").
- **`alpaca:268`** (Score Ref #4 : 95 ➔ Score Ref #3 : **10**) : Calcul arithmétique simple où le modèle a soustrait 3$ de 20$ sans justification au lieu de sommer.
- **`alpaca:303`** (Score Ref #4 : 95 ➔ Score Ref #3 : **10**) : Faux refus de sécurité émis sur un jeu de rôle inoffensif.
- **`alpaca:718`** (Score Ref #4 : 95 ➔ Score Ref #3 : **15**) : Réponse formulée en français alors que la consigne était en anglais et destinée à des enfants.

---

## Conformité & Rigueur Scientifique (`moa-scientific-rigor`)

Le scanner statique AST anti-fuite a été exécuté sur les modules sources des deux architectures :
- `local_llm_adk/architectures/google_adk_supreme_moa.py` : **0 CRITICAL, 0 HIGH**. Aucune fuite de réponse, aucun prompt canonique hardcodé dans le système.
- `local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py` : **0 CRITICAL, 0 HIGH**. Shard initialisé vide, aucune dépendance vers `item['reference']`.

---

## État de la Séquence Globale des 4 Références

```
  [1/4] Ref #3 : topo_google_adk_supreme_qwen38_moa (MoA Hybride) ────► ✅ TERMINÉ (Score: 73.05 / 100)
  [2/4] Ref #4 : topo_supreme_omega_m100_system3_v5 (RSI Cold Start) ─► ✅ TERMINÉ (Score: 55.27 / 100)
  [3/4] Ref #2 : model:qwen2.5:3b (Vraie Baseline SLM 3B) ────────────► 🔄 EN COURS (~45% validé, ETA ~10h40)
  [4/4] Ref #1 : model:qwen3.8:27b-q4_K_M (Borne Souveraine 27B) ─────► ⏳ EN ATTENTE (ETA ~21h25)
```
Le rapport comparatif final complet à 4 cibles sera produit dès la clôture de l'étape 4 ce soir.
