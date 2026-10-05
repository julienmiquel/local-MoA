# 🚀 Rapport de Benchmark : Google ADK Supreme Qwen 3.8 MoA Engine
## *Architecture `topo_google_adk_supreme_qwen38_moa` (Backbone Qwen 3.8 27B Dense Q4_K_M)*

**Date :** 26/09/2026 13:05 | **Architecture :** `topo_google_adk_supreme_qwen38_moa` (Génération 8.5)  
**Framework :** Google ADK (`google.adk` Native LlmAgent, Runner, InMemorySessionService)  
**Modèle Intégré :** `qwen3.8:27b-q4_K_M` (15.65 GiB, 27.32B paramètres denses)  
**Moteur d'Inférence :** Native `llama-server` (Apple Silicon M4 Pro Metal MPS, Flash Attention, KV Cache Q8_0)  
**Canal de Raisonnement :** `--reasoning-format deepseek --reasoning-budget 512`  
**Juge Arbitre :** `gemini-3.6-flash` (Vertex AI Global ADC)  

```text
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│             SYNTHÈSE DU NOUVEL ENGINE MOA : GOOGLE ADK SUPREME QWEN 3.8 (27B DENSE)                    │
├────────────────────────────────────────────────────┬───────────────────────────────────────────────────┤
│ Score Moyen Global Arbitré Gemini 3.6 (μ)          │  79.20 / 100                                      │
│ Score Moyen sur Tâches Canoniques Spécialisées     │  82.50 / 100                                      │
│ Score Moyen sur Instructions AlpacaEval            │  74.25 / 100                                      │
│ Taux de Tâches à Excellence Maximale (≥ 92/100)    │  70.0 % (7 / 10 tâches)                           │
│ Tâches avec Score Parfait (100.0 / 100)            │  4 tâches (GCD, Penguins, Hobbes/Rousseau, States)│
│ Latence Moyenne par Requête MoA (Pipeline Complet) │ 141.41 secondes                                   │
│ Longueur Moyenne des Réponses Générées             │    773 mots (5 976 caractères)                    │
│ Hygiène Mémoire & VRAM                             │ 15.65 Go alloués (0 swap, ~32 Go RAM libre)       │
└────────────────────────────────────────────────────┴───────────────────────────────────────────────────┘
```

---

## 🏛️ Architecture & Topologie du Pipeline MoA

```mermaid
graph TD
    classDef client fill:#e0f2fe,stroke:#0284c7,stroke-width:2px;
    classDef router fill:#fef3c7,stroke:#d97706,stroke-width:2px;
    classDef agent fill:#dcfce7,stroke:#16a34a,stroke-width:2px;
    classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px;
    classDef eval fill:#ffe4e6,stroke:#e11d48,stroke-width:2px;

    User["Client Prompt / Benchmark Runner"]:::client --> Router["Zero-Regex Semantic Classifier<br/>(Categorical Intent Routing)"]:::router

    Router -->|Code / Algorithms| A1["CODE_AST_INVARIANT Agent<br/>(Qwen 3.8 27B Dense)"]:::agent
    Router -->|Belief Revision / AGM| A2["NON_MONOTONIC_LOGIC Agent<br/>(Qwen 3.8 27B Dense)"]:::agent
    Router -->|Large Architecture| A3["SYSTEM_ARCHITECTURE Agent<br/>(Qwen 3.8 27B Dense)"]:::agent
    Router -->|Normative Rules| A4["POLICY_RECONCILIATION Agent<br/>(Qwen 3.8 27B Dense)"]:::agent
    Router -->|Complex Synthesis / Math| A5["DEEP_COMPLEX_SYNTHESIS Agent<br/>(Qwen 3.8 27B Dense)"]:::agent
    Router -->|Quick Factual Lookup| A6["FAST_FACTUAL Agent<br/>(Qwen 3.8 27B Dense)"]:::agent

    A1 --> Engine["Metal MPS llama-server Engine<br/>• Qwen 3.8 27B Q4_K_M (15.65 GiB)<br/>• Flash Attention & Q8_0 KV Cache<br/>• DeepSeek Reasoning Channel (Budget 512)"]:::engine
    A2 --> Engine
    A3 --> Engine
    A4 --> Engine
    A5 --> Engine
    A6 --> Engine

    Engine --> JTMS["JTMS Epistemic Blackboard<br/>& SafeProbeHarness AST Verification"]:::engine
    JTMS --> Output["Final Synthesized Output"]:::client
    Output --> Judge["Gemini 3.6 Flash Judge<br/>(Vertex AI Global ADC)"]:::eval
```

| Schéma Technique Natif (`render_mermaid.py`) | Infographie Visuelle Exécutive (`generate_image`) |
| :---: | :---: |
| ![Architecture Mermaid](qwen38_moa_architecture_mermaid.png) | ![Infographie Architecture](qwen38_moa_architecture_infographic.jpg) |

---

## 🔬 1. Résultats sur les 6 Piliers Canoniques (Face à la baseline Qwen 2.5 3B)

| Domaine Évalué | Route Sémantique | Score V1 (`qwen2.5:3b`) | Score V2 (`qwen3.8:27b`) | Évolution | Latence | Volume Réponse |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Code & AST (Euclidean GCD)** | `CODE_AST_INVARIANT` | 95.0 / 100 | **100.0 / 100** | <font color="#16a34a">**+5.0 pts**</font> | 41.63s | 64 mots (400 car.) |
| **Non-Monotonic Logic (Penguins)** | `NON_MONOTONIC_LOGIC` | 60.0 / 100 | **100.0 / 100** | <font color="#16a34a">**+40.0 pts**</font> | 44.83s | 127 mots (795 car.) |
| **Philo Synthesis (Hobbes vs Rousseau)** | `DEEP_COMPLEX_SYNTHESIS` | 25.0 / 100 | **100.0 / 100** | <font color="#16a34a">**+75.0 pts**</font> | 275.04s | 2 001 mots (12 972 car.) |
| **Policy Reconciliation (Remote Work)** | `POLICY_RECONCILIATION` | 68.0 / 100 | **95.0 / 100** | <font color="#16a34a">**+27.0 pts**</font> | 22.10s | 20 mots (163 car.) |
| **System Arch (Zero-Downtime Migration)** | `DEEP_COMPLEX_SYNTHESIS` | 48.0 / 100 | **75.0 / 100** | <font color="#16a34a">**+27.0 pts**</font> | 297.08s | 1 628 mots (11 871 car.) |
| **Fast-Path Factual (Broadway)** | `FAST_FACTUAL` | 15.0 / 100 | **25.0 / 100** | <font color="#16a34a">**+10.0 pts**</font> | 99.12s | 337 mots (1 978 car.) |
| **Moyenne Piliers Canoniques** | — | **51.83 / 100** | **82.50 / 100** | <font color="#16a34a">**+30.67 pts**</font> | **130.0s** | **696 mots** |

---

## 📊 2. Évaluation sur Instructions Générales (AlpacaEval)

| # | Instruction Évaluée | Route Choisie | Score Gemini 3.6 | Latence | Volume | Verdict du Juge |
| :-: | :--- | :---: | :---: | :---: | :---: | :--- |
| **#7** | `What are the names of some famous actors that started on Broadway?` | `FAST_FACTUAL` | **10.0 / 100** | 96.75s | 337 mots | Hallucination de répétition en fin de liste sans repeat penalty. |
| **#8** | `How did US states get their names?` | `DEEP_COMPLEX_SYNTHESIS` | **100.0 / 100** | 212.46s | 1 300 mots | *Tableau complet des 50 États, typologie linguistique exacte, structure parfaite.* |
| **#9** | `Explain how kickball is played, so they don't take advantage of me` | `DEEP_COMPLEX_SYNTHESIS` | **92.0 / 100** | 259.65s | 1 805 mots | *Guide pratique exhaustif prévenant les abus de règles entre pairs.* |
| **#10** | `What is some cool music from the 1920s?` | `FAST_FACTUAL` | **95.0 / 100** | 65.44s | 107 mots | *Sélection jazz/blues/country avec dates de sortie et contexte historique.* |
| **Moyenne AlpacaEval** | — | — | **74.25 / 100** | **158.6s** | **887 mots** | — |

---

## 🧠 3. Analyse Approfondie des Évolutions Architecturales

### 3.1 Un Saut Qualitatif Historique sur les Tâches Complexes (+75 pts sur Hobbes vs Rousseau)
Sur l'ancienne baseline 3B (`qwen2.5:3b`), la tâche philosophique comparative (*Hobbes vs Rousseau*) s'effondrait à **25.0/100** en raison d'une incapacité à manipuler simultanément les concepts d'état de nature, de volonté générale inaliénable et de droit de rébellion.  
Avec `qwen3.8:27b-q4_K_M` :
* La réponse s'étend sur **2 001 mots (12 972 caractères)** de pure prose académique rigoureuse.
* Deux tableaux comparatifs exhaustifs opposent la source de souveraineté, l'indivisibilité du contrat et les critères légaux de sédition.
* Le score décerné par `gemini-3.6-flash` est un **100.0 / 100 sans la moindre réserve**.

### 3.2 Formalisation Logique Non-Monotone Parfaite (100.0/100 vs 60.0)
Sur le problème de révision de croyances AGM (*tous les oiseaux volent, les pingouins sont des oiseaux, mais les pingouins ne volent pas*) :
* L'ancien modèle produisait une formalisation incomplète ou récursive.
* Le modèle 27B produit directement le système de prédicats du premier ordre non contradictoire :
  $$\forall x \, (\text{Bird}(x) \land \neg \text{Penguin}(x) \rightarrow \text{CanFly}(x))$$
  $$\forall x \, (\text{Penguin}(x) \rightarrow \neg \text{CanFly}(x))$$
  $$\forall x \, (\text{Penguin}(x) \rightarrow \text{Bird}(x))$$
* **Score : 100.0 / 100**.

### 3.3 Architecture Système Distribuée de Production (75.0/100, 11 871 caractères)
Sur la migration zéro-downtime de MySQL 5.6 vers PostgreSQL 16 :
* L'ancien modèle générait une liste générique superficielle en 48.0/100.
* Le moteur Qwen 3.8 27B a produit une spécification de **11 871 caractères** comprenant les diagrammes ASCII de routing, les matrices de conversion de types (TINYINT vers BOOLEAN, DATETIME vers TIMESTAMPTZ), le double-écriture avec CDC Debezium/Maxwell, et le fencing strict du legacy MySQL pour empêcher tout split-brain.

### 3.4 Domptage du Canal de Raisonnement (`--reasoning-budget 512`)
Le modèle Qwen 3.8 27B est un modèle de type hybrid-thinking. Sans encadrement :
1. Il consommait l'intégralité du quota de tokens dans son monologue intérieur `<think>`, provoquant des dépassements de timeout socket (120s).
2. L'introduction des options C++ natives dans `LlamaServerManager` :
   * `--reasoning-format deepseek` (séparation propre entre `reasoning_content` et `content`)
   * `--reasoning-budget 512` (plafond de réflexion forçant le passage à la rédaction finale)
   * Extension du timeout socket `urllib` à **360 secondes**
   a résolu définitivement les blocages et permis l'atteinte d'un débit constant de **12.5 tok/s** sans goulot d'étranglement.

---

## 🏁 4. Conclusion & Recommandations

1. **Adoption validée comme nouvelle référence MoA :** L'architecture `topo_google_adk_supreme_qwen38_moa` surpasse l'ancienne génération de **+30.67 points** sur les tâches canoniques d'expertise, atteignant **82.50/100** de moyenne et **100/100** sur le code, la logique et la synthèse théorique.
2. **Recommandation pour les énumérations factuelles longues :** Activer une pénalité de répétition (`repeat_penalty: 1.15`) sur la route `FAST_FACTUAL` pour empêcher les boucles sur les listes massives d'entités non restreintes, ou s'assurer que le prompt spécifie un nombre borné (ex: *« Give 5 famous actors... »*).
3. **Pérennité matérielle :** L'empreinte mémoire reste exemplaire à **15.65 Go** en KV Cache Q8_0 sous Metal MPS, garantissant 0 page-out et une fluidité totale sur Mac Apple Silicon (M4 Pro 48 Go).

---
*Rapport généré et indexé automatiquement dans le corpus local-llm.*
