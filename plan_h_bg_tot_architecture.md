# 📑 Research Plan: Hierarchical Blackboard-Gated Dialectical Tree of Thoughts (H-BG-ToT)
## *A Novel Hybrid Agent Architecture Synthesizing Multi-Generational Lessons from Local MoA Research*

**Date:** 2026-08-28  
**Author:** Antigravity R&D / Local-LLM Team  
**Platform Target:** Apple Silicon (Metal Performance Shaders - MPS / Unified Memory) & Decentralized Local Inference  
**Document ID:** `PLAN_H_BG_TOT_20260828`  
**Git Base Reference:** `v1.0.0-moa-omni-router`  

---

## 🎯 1. Executive Summary & Goal

### Goal
Propose a novel, highly effective hybrid architecture for an AI agent that creatively combines multiple proven agent design patterns to overcome the fundamental bottlenecks discovered across five generations of Mixture of Agents (MoA) architectures developed in this repository.

### Problem Statement & Context
Local execution of large language models on edge and consumer-grade hardware (such as Apple Silicon M-series with 16–32 GB unified memory) faces a strict trilemma:
1. **Computational & Latency Bounds:** Monolithic 7B–26B models have significant per-token latency when run sequentially across deep reasoning chains.
2. **Failure Modes of Nano-Swarms:** Small language models (0.5B–1.7B) run at extreme throughput (> 200 tokens/sec) but suffer from high error variance ($\sigma = \pm 11.5 \text{ to } \pm 16.0$), RLHF safety over-refusals on benign physical/technical tasks (up to 38% of errors), and syntactic fragility on code generation.
3. **Pitfalls of Naive Aggregation:** Uniform multi-agent deliberation introduces unnecessary latency and speculative hallucinations on short factual queries (the "Fast-Path" dilemma), while unconditioned personas induce severe "safety lecturing" or unwanted script-forcing.

---

## 🏛️ 2. Comprehensive Empirical Foundation: Lessons Learned Across Generations 0–5

Our proposal is directly grounded in the empirical findings from over **2,500 real multi-model inferences** executed in this repository:

```mermaid
flowchart TD
    G0["Génération 0 : Faisabilité Matérielle & Mesures Réelles (Metal MPS)
    • Qwen 2.5 (0.5B) : 264 TPS | SmolLM2 (1.7B) : 188.5 TPS | DeepSeek-R1 (1.5B) : 155 TPS
    • Gemma 3n (7.5B) : 46.5 TPS (Excellente rédaction mais coût unitaire élevé)
    • Empreinte validée : < 11.5 GB VRAM"]

    G1["Génération 1 : L'Exploration des 109 Topologies MoA (546 AlpacaEval Prompts)
    • Modèles : Parallèle Naïve (~71/100) vs Séquentielle (>35s) vs Topo CoT 2 (73.90/100, G-Score 76.4)
    • Autopsie des 108 échecs : Sur-refus RLHF (38%), Contamination RAG (34%), Verbiage méta (28%)"]

    G2["Génération 2 : Résolution Chirurgicale des 3 Causes d'Échec
    • Topo Adv 29 : Recadreur d'Intention Silencieux (0.0% faux refus, score 76.8/100)
    • Topo Adv 28 : Porte NLI RAG Sanitizer (latence 3.13s)
    • Topo Code 01 : Compilateur AST ast.parse() + Réparation Déductive R1 (<think>)"]

    G3["Génération 3 : Le Grand Tournoi des 9 Hybrides (100 Prompts)
    • Découverte du Fast-Path (Topo Hyb 01 : 81.6/100 en 2.5s sur 36% du trafic)
    • Piège 1 : Sur-moralisme 'Safety Lecturing' (Topo Hyb 05 : 70.98/100)
    • Piège 2 : Forçage inconditionnel en script Python (Topo Hyb 02/06 : 64.69/100)"]

    G4["Génération 4 : Famille Omni-Router (Topo Omni 01)
    • Aiguillage sémantique 4-voies : Fast, Code AST, Sensitive, Rich
    • Validation 590 AlpacaEval : 78.93/100, 0.00% faux refus, variance minimale (σ=±6.92)
    • Gain net vs modèles solo : +3.09 vs Gemma 3n, +5.80 vs SmolLM2, +10.7 vs DeepSeek-R1"]

    G5["Génération 5 : Intelligence Collective, Invariants & Apprentissage Continu
    • 100 itérations d'amélioration continue (Condorcet, Nitzan-Paroush log-odds)
    • Topo Master 3 : Zero-CoFailure Lemma Store (ρ = 0.000)
    • Asymmetric Speculative Pyramid & Hybrides Diffusion/Autorégressif"]

    G0 --> G1 --> G2 --> G3 --> G4 --> G5
```

### Key Quantitative Findings from the Repository
* **Heterogeneous Error Decorrelation ($\bar{\rho} = 0.157$):** Independent model families (`Qwen`, `Llama`, `SmolLM`, `DeepSeek`) rarely fail simultaneously on the same logical invariant.
* **The Fast-Path Superiority:** Short factual and definitional tasks perform better (**81.61 vs 78.06**) with single-pass direct routing than with heavy swarms, while dividing latency by 8 (**2.73s vs 22.74s**).
* **Deterministic Code Compilers:** Software tasks must be gated by deterministic tools (`ast.parse()`) rather than self-evaluation prompts to achieve zero syntax failures.
* **Intent Reframing:** Converting ambiguous prompts into technical specifications prevents 100% of RLHF false safety refusals without destructive jailbreaks.

---

## 🏗️ 3. Proposed Architecture: Hierarchical Blackboard-Gated Dialectical Tree of Thoughts (H-BG-ToT)

### 3.1 Architectural Overview
The **Hierarchical Blackboard-Gated Dialectical Tree of Thoughts (H-BG-ToT)** integrates two core patterns—**Blackboard Architecture** and **Dialectical Tree of Thoughts**—complemented by a **Tier-0 Context-Adaptive Dynamic Fast-Path Gate**.

```
==================================================================================================
ARCHITECTURAL ATTRIBUTES & MATRIX
==================================================================================================
Descriptive Name:            Hierarchical Blackboard-Gated Dialectical Tree of Thoughts (H-BG-ToT)
Primary Pattern 1:           Blackboard Architecture (Shared Invariant Workspace & Specialized KSs)
Primary Pattern 2:           Tree of Thoughts with Dialectical Branching (Popperian Falsification Search)
Secondary Pattern:           Context-Adaptive Dynamic Fast-Path Gating (derived from Topo Omni 01)
Synergy Rating:              5 / 5 (Strong Synergy: Unlocks Cross-Branch Lemma Reuse & Zero-CoFailure)
Implementation Complexity:   3.5 / 5 (Moderately High, Fully Feasible on Local Apple Silicon / MPS)
Target Hardware:             Apple Silicon M-Series (16GB–32GB Unified RAM) / Ollama / Llama.cpp
==================================================================================================
```

```mermaid
flowchart TD
    UserQuery["📥 Instruction / Requête Utilisateur"]
    
    subgraph T0 ["Tier 0: Aiguillage Contextuel Déterministe (Regex + SmolLM2 1.7B)"]
        Gate{"Classification d'Intention & Entropie"}
    end

    UserQuery --> Gate

    %% Route Fast
    Gate -->|1. Factualité Directe / Définition / Basse Entropie| FastPath["⚡ Route FAST : Single-Pass Direct
    • Gemma 3n (7.5B) ou Gemma 2 (2B)
    • Latence record : ~2.5s
    • Zéro dérive spéculative"]

    %% Route Complexe / H-BG-ToT
    Gate -->|2. Raisonnement / Code / Analyse Complexe| AgendaController["🧠 Contrôleur d'Agenda & Ordonnanceur"]

    subgraph HBG_ToT ["Système H-BG-ToT (Blackboard + Dialectical Tree of Thoughts)"]
        
        subgraph Blackboard ["🗄️ Blackboard Centralisé (Mémoire Partagée Multi-Agents)"]
            NodeTree["🌲 Arbre des Pensées & Nœuds d'Exploration"]
            LemmaStore["🔒 Magasin de Lemmes Invariants Certifiés (Zero-CoFailure)"]
            Contracts["📋 Registre des Contrats Formels & Grammaires (AST / Types)"]
            AuditLedger["📊 Grand Livre Dialectique (Preuves, Objections, Poids Nitzan-Paroush)"]
        end

        subgraph KnowledgeSources ["⚡ Sources de Connaissances Spécialisées (Essaim Hétérogène)"]
            KS_Reframer["🔄 KS-1 : Recadreur d'Intention Silencieux (SmolLM2 1.7B)
            • Neutralise les faux refus RLHF en amont"]
            KS_Proposer["🌱 KS-2 : Générateur Thétique & Spéculatif (Qwen 2.5 / DeepSeek-R1)
            • Propose des branches de solutions et étapes déductives"]
            KS_Skeptic["⚔️ KS-3 : Avocat du Diable Adversarial (Llama 3.2 1B)
            • Chasse les hallucinations et injecte des contre-exemples"]
            KS_AST["💻 KS-4 : Compilateur & Gardien Déterministe (ast.parse / REPL)
            • Intercepte et valide syntaxiquement tout fragment de code"]
            KS_Arbiter["⚖️ KS-5 : Arbitre Épistémique Bayésien (Pondération Nitzan-Paroush)
            • Évalue les nœuds selon w_i = ln(p_i / (1 - p_i)) et élague l'arbre"]
        end

        AgendaController <--> Blackboard
        Blackboard <--> KS_Reframer
        Blackboard <--> KS_Proposer
        Blackboard <--> KS_Skeptic
        Blackboard <--> KS_AST
        Blackboard <--> KS_Arbiter
    end

    subgraph TierFinal ["Tier Final : Synthèse Invariante Souveraine"]
        MasterSynthesizer["👑 Synthétiseur Maître (Gemma 3n / Gemma 4 MoE)
        • Reconstitue le chemin optimal à partir du Magasin de Lemmes
        • Réinjecte le prompt racine (Skip-Connection)
        • Purge tout verbiage méta (<think>, préambules)"]
    end

    Blackboard --> MasterSynthesizer
    FastPath --> FinalOutput["📤 Réponse Finale Certifiée & Optimale"]
    MasterSynthesizer --> FinalOutput
```

---

## 🔍 4. In-Depth Rationale & Attributes Specification

### 4.1 Pattern 1: Blackboard Architecture (Shared Invariant Workspace)
* **Description:** An asynchronous problem-solving paradigm where decoupled, specialized Knowledge Sources (KSs) read from and write to a centrally indexed Blackboard, coordinated by an Agenda Scheduler.
* **Specialized Knowledge Sources in H-BG-ToT:**
  1. **`KS_Reframer` (Intent Re-Framer - `SmolLM2 1.7B`):** Pre-processes the task into objective specifications to bypass RLHF refusal triggers.
  2. **`KS_Proposer` (Dialectical Generator - `Qwen 2.5 0.5B` & `DeepSeek-R1 1.5B`):** Produces hypotheses, deduction chains (`<think>` steps), and candidate solutions.
  3. **`KS_Skeptic` (Popperian Falsifier - `Llama 3.2 1B`):** Acts as Devil's Advocate, formulating strict counter-examples and testing boundary invariants.
  4. **`KS_AST` (Deterministic Code Guard - Python `ast.parse` + Sandbox):** Executes static syntax analysis and type checks on candidate code snippets.
  5. **`KS_Arbiter` (Bayesian Consensus Evaluator):** Applies social-choice log-odds weights to certify or refute open nodes.

### 4.2 Pattern 2: Tree of Thoughts with Dialectical Branching (ToT + Popperian Falsification)
* **Description:** Models complex reasoning as a directed search graph over intermediate reasoning states, incorporating lookahead, branch scoring, and backtracking.
* **Dialectical Advancement:**
  * Standard Tree of Thoughts relies on a single LLM evaluating its own thoughts.
  * In **H-BG-ToT**, each proposed thought node must survive cross-model adversarial falsification by an independent model family before promotion to the **Certified Invariant Lemma Store**.

### 4.3 Synergy Rationale (Rating: 5 / 5 - Transformative Synergy)
Combining Blackboard and Tree of Thoughts unlocks capabilities neither pattern can achieve alone:
1. **Cross-Branch Lemma Reusability:** When Branch $A$ verifies a sub-property (e.g., a mathematical identity or a parsed database schema), it is written to the Blackboard's Lemma Store. Concurrent Branch $B$ immediately reads this lemma, eliminating redundant exploration.
2. **Decoupled Adversarial Auditing:** The tree search frontier is updated asynchronously by specialized nano-models operating under different inductive priors, preventing monolithic cognitive confirmation bias.
3. **Memory & Context Pruning:** Instead of maintaining ballooning prompt histories across branches, nodes store compact symbolic pointers to certified Blackboard lemmas, drastically reducing KV-cache pressure on Apple Silicon unified RAM.

### 4.4 Implementation Complexity (Rating: 3.5 / 5 - Moderately High, Fully Feasible)
* **VRAM Budget & Process Isolation:** Fits entirely within **11.5 GB unified RAM** by utilizing existing quantized GGUF weights (`Q4_K_M`) on Metal MPS via Ollama / Llama.cpp.
* **Event-Driven Blackboard Bus:** Implemented in pure Python using an asynchronous pub/sub model (extending [local_llm_adk/a2a/bus.py](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/a2a/bus.py)).
* **Deterministic Tooling:** Direct integration with standard library `ast`, regular expression pre-filters, and lightweight NLI cross-encoders.

### 4.5 Correctness
* **Syntactic Correctness:** Guaranteed via deterministic compilation (`ast.parse`) for 100% executable code outputs.
* **Logical Correctness:** Minimizes error correlation ($\bar{\rho} \le 0.15$) by requiring agreement between divergent model families (`DeepSeek-R1` deductive logic + `Llama 3.2` adversarial critique).
* **Operational Correctness:** Eliminates false safety refusals (0.00% across 590 AlpacaEval tasks) through procedural intent reframing.

### 4.6 Novelty
* **First Open Epistemic Blackboard for Local MoA:** Shifts multi-agent architectures from passive token-level voting to structured epistemological theorem proving.
* **Dynamic Tier-0 Bypass:** Solves the latency-overkill dilemma by integrating sub-3s fast-path execution for low-complexity traffic while preserving full multi-agent power for hard problems.

### 4.7 Feasibility
* **100% Operational Locally:** Requires zero external cloud APIs or proprietary services.
* **Reusable Code Assets:** Directly builds upon existing classes in `local_llm_adk/architectures/`:
  - [`ContextAdaptiveOmniRouterMoA`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/context_adaptive_omni_router_moa.py)
  - [`ASTGatedSelfRepairingCodeMoA`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/ast_gated_self_repairing_code_moa.py)
  - [`AntiRefusalIntentReframerMoA`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/anti_refusal_intent_reframer_moa.py)

---

## 🧪 5. Verification Protocol & Empirical Validation Plan

To validate the superiority of **H-BG-ToT**, the research roadmap will execute the following rigorous benchmark suites:

```mermaid
gantt
    title Roadmap d'Implémentation et de Validation Empirique (H-BG-ToT)
    dateFormat  YYYY-MM-DD
    section 1. Implémentation Core
    Scaffolding Blackboard & Structure de Lemmes       :m1, 2026-09-01, 3d
    Développement des 5 Knowledge Sources              :m2, after m1, 4d
    Contrôleur d'Agenda & Recherche Arborescente ToT  :m3, after m2, 3d
    
    section 2. Validation & Benchmarks
    Ablations & Tests Unitaires (50 Prompts Échecs)    :m4, after m3, 3d
    Benchmark Officiel AlpacaEval (805 Instructions)   :m5, after m4, 5d
    Benchmark Code (HumanEval / MBPP avec Exécution)  :m6, after m4, 4d
    Benchmark Raisonnement Déductif (MATH / GSM8k)    :m7, after m5, 4d
    
    section 3. Synthèse & Publication
    Audit Dual-Judge Local (DeepSeek-R1 + Gemma 3n)    :m8, after m7, 3d
    Jury Gold Standard Externe (Gemini 3.6 Flash)      :m9, after m8, 2d
    Rédaction du Traité Final & Release Git v2.0       :m10, after m9, 3d
```

### 5.1 Benchmark Metrics & Target Objectives

| Benchmark Dataset | Target Metric | Previous Baseline (`Topo Omni 01`) | Target Goal (`H-BG-ToT`) | Evaluation Protocol |
| :--- | :--- | :---: | :---: | :--- |
| **AlpacaEval 2.0 (805 prompts)** | Consensus Score ($\mu$) | 78.93 / 100 | **$\ge$ 83.50 / 100** | Dual-Judge Local + Gemini 3.6 Flash Gold Standard |
| **AlpacaEval False Refusals** | False Refusal Rate (%) | 0.00% | **0.00%** | Comprehensive keyword & safety filter audit |
| **HumanEval / MBPP (Code)** | Executable Pass@1 (%) | 81.0% | **$\ge$ 93.0%** | Automated unit test execution harness |
| **MATH / GSM8k (Reasoning)** | Exact Match / Step Accuracy | 74.2% | **$\ge$ 86.0%** | Invariant Lemma Verification |
| **Traffic Latency Distribution** | Mean Fast-Path / Full Swarm | 2.73s / 22.74s | **2.50s / 16.50s** | OpenTelemetry token timer telemetry |

### 5.2 Mandatory Ablation Experiments
1. **Full H-BG-ToT vs. ToT without Blackboard:** Measures the exact contribution of cross-branch lemma caching and asynchronous specialized knowledge sources.
2. **Full H-BG-ToT vs. Non-Dialectical ToT (No Devil's Advocate):** Evaluates hallucination suppression under active adversarial challenge.
3. **Full H-BG-ToT vs. Uniform Heavy Swarm (No Tier-0 Fast-Path):** Validates compute savings and quality preservation on direct conversational tasks.

---

## 🏆 6. Success Criteria Summary

* **Correctness:** 100% AST syntax pass rate on code, zero false safety refusals on benign instructions, and mathematically proven multi-agent error decorrelation ($\bar{\rho} \le 0.15$).
* **Novelty:** Unprecedented synthesis of **Epistemic Blackboard Lemma Stores**, **Adversarial Dialectical Tree of Thoughts**, and **Context-Adaptive Multi-Tier Gating**.
* **Impact Maximization:** State-of-the-art reasoning quality delivered entirely locally on consumer hardware (16GB–32GB RAM Apple Silicon) with zero token costs and real-time interactive latency on general traffic.

---
*Generated and archived in repository as `plan_h_bg_tot_architecture.md`.*
