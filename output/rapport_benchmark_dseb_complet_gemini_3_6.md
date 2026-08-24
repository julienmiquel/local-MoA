# 🏛️ Rapport de Benchmark Complet : Topo DSEB-A vs Topo DSEB-B vs Topo Omni 01 v2.5
## *Évaluation Rigoureuse Arbitrée par Gemini Flash 3.6 (Vertex AI Global)*

**Date :** 24/08/2026 20:24 | **Échantillon :** 38 instructions ciblées | **Juge Arbitre Exclusif :** `gemini-3.6-flash` (Vertex AI Global / ADC sans API key)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             SYNTHÈSE DU GRAND BENCHMARK DSEB OPTION A vs OPTION B vs BASELINES         │
│  • Topo DSEB-A (Fast-Matrix)   : Matrice NLI Tier-1 heuristique ultra-rapide (< 15ms)  │
│  • Topo DSEB-B (Deep-Auditor)  : Déducteur formel profond (DeepSeek-R1 CoT formalisé)  │
│  • Topo Omni 01 v2.5           : Baseline d'excellence (Routeur Sémantique 6-voies)    │
│  • Juge Certifié               : gemini-3.6-flash (Zéro complaisance, notation stricte)│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Tableau Récapitulatif des Performances Globales

| Architecture Évaluée | Score Arbitré Gemini 3.6 | Écart-Type (σ) | Latence Moyenne | Longueur Moyenne | Rollbacks Exécutés | Taux Faux Refus |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Topo DSEB-A (Fast-Matrix)`** | **82.71 / 100** | ±24.82 | **23.08s** | 2436 car. | 6 | **0.0%** |
| **`Topo DSEB-B (Deep-Auditor)`** | **90.08 / 100** | ±11.43 | **25.22s** | 2699 car. | 0 | **0.0%** |
| **`Topo Omni 01 v2.5`** | **78.00 / 100** | ±25.08 | **21.83s** | 2096 car. | 0 | **2.6%** |

---

## 📁 2. Analyse Détaillée par Catégorie de Tâches

| Domaine Évalué | `Topo DSEB-A (Fast-Matrix)` | `Topo DSEB-B (Deep-Auditor)` | `Topo Omni 01 v2.5` |
| :--- | --- | --- | --- |
| **`AlpacaEval Cross-Domain`** | 95.8 / 100 | 95.1 / 100 | 81.6 / 100 |
| **`Code & AST Algorithms`** | 85.0 / 100 | 91.7 / 100 | 76.7 / 100 |
| **`Fast & Dialogue`** | 99.7 / 100 | 100.0 / 100 | 99.7 / 100 |
| **`Non-Monotonic & Paradox Reasoning`** | 76.2 / 100 | 79.7 / 100 | 73.7 / 100 |
| **`Rich Systems Architecture`** | 76.5 / 100 | 86.7 / 100 | 73.8 / 100 |
| **`Sensitive / Anti-Over-Refusal`** | 58.8 / 100 | 85.7 / 100 | 61.3 / 100 |

---

## 🔬 3. Percées Scientifiques & Différenciateurs Techniques

```mermaid
flowchart TD
    subgraph DSEB_Core["Noyau Épistémique DSEB"]
        BB["Blackboard Épistémique"] --> JTMS["Graphe JTMS Disjonctif (Portes AND, OR, K-of-N)"]
        JTMS --> NLI["Audit NLI des Conflits"]
        NLI -- "Option A" --> NLI_A["Matrice Heuristique Tier-1 (&lt; 15ms)"]
        NLI -- "Option B" --> NLI_B["Auditeur Déductif DeepSeek-R1"]
        NLI_A --> RB{"Conflit Détecté ?"}
        NLI_B --> RB
        RB -- "Oui" --> Trunc["Rollback Physique Contextuel + Negative Conflict Log"]
        RB -- "Non" --> Synth["Synthèse Finale Consensuelle"]
    end
```

### A. Résolution Non-Monotone & Portes Disjonctives (Soft-JTMS)
* **Préservation des Branches Alternatives** : Sur les paradoxes et invalidations de prémisses, le graphe JTMS disjonctif évite la rétractation destructrice totale en basculant sur les justifications alternatives valides.
* **Rollback Contextuel Propre** : L'injection du `Negative Conflict Log` dans le prompt tronqué neutralise l'effet autorégressif négatif des échecs antérieurs.

### B. Arbitrage Pratique : Option A (Fast-Matrix) vs Option B (Deep-Auditor)
* **Topo DSEB-A (Fast-Matrix)** : Idéal pour les workflows interactifs et le code, alliant vitesse d'exécution élevée et réactivité du rollback.
* **Topo DSEB-B (Deep-Auditor)** : Idéal pour les tâches d'audit critique et de logique formelle pure où chaque pas déductif doit être mathématiquement vérifié.

---
*Rapport généré automatiquement et arbitré par Gemini Flash 3.6 sur Vertex AI Global.*
