---
name: coscientist-research-architect
description: |
  Méthodologie formelle, ingénierie de prompt et générateur de tournois Co-Scientist (IdeaForge / Spark Dogfood)
  pour concevoir des questions de recherche à fort impact et haute nouveauté (Elo > 2000).
  Directement calibré sur les archives réelles de tournois de recherche du dépôt (`local_llm_adk/research-docs/`).

  Utiliser ce skill dès que l'utilisateur ou un agent souhaite :
    1. Formuler une question de recherche ou un objectif de tournoi Co-Scientist novateur et rigoureux.
    2. Générer une configuration JSON complète de tournoi IdeaForge (Title, Goal, Attributes, Preferences, Constraints).
    3. Éviter les pièges de pénalisation Co-Scientist (manque de nouveauté, simples tuyaux séquentiels, inventaires plats).
    4. Calibrer les contraintes matérielles locales (Apple Silicon Metal MPS, unified memory <= 16-32GB, essaims de SLMs, zéro cloud).
    5. Intégrer les patrons architecturaux formels avancés (JTMS/ATMS, P≠NP asymétrique, laplacien de faisceaux cellulaires, diffusion discrète masquée, transactions Saga).
    6. Auditer et évaluer la qualité d'une question de recherche avant soumission via le script de validation pre-flight.
license: Apache-2.0
metadata:
  version: v1.0
  author: Antigravity AI
---

# 🔬 Skill Co-Scientist Research Architect — Conception de Recherches IA à Haute Nouveauté (Elo > 2000)

Ce skill formalise l'art et la science de concevoir des questions de recherche et des configurations de tournois pour le système **Co-Scientist** (moteur *IdeaForge* / *Spark Dogfood* de Google Research), en s'appuyant directement sur le retour d'expérience des trois tournois majeurs archivés dans [`local_llm_adk/research-docs/`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/research-docs).

---

## 🧭 1. Comprendre la Mécanique du Tournoi Co-Scientist

Dans Co-Scientist, une recherche n'est pas une simple requête de complétion. C'est un **tournoi génétique et dialectique à grande échelle** :

```text
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                      DYNAMIQUE INTERNE D'UN TOURNOI CO-SCIENTIST                      │
│                                                                                       │
│  [Question & Goal] ──► [Génération Massive : > 1 000 Idées]                           │
│                              │                                                        │
│                              ▼                                                        │
│                        [Clustering Sémantique : > 700 Catégories]                     │
│                              │                                                        │
│                              ▼                                                        │
│                        [Matches Face-à-Face & Notation Elo par Jury LLM]              │
│                              │                                                        │
│                              ▼                                                        │
│                        [Deep Verification & Stress Tests Contradictoires]             │
│                              │                                                        │
│                              ▼                                                        │
│                        [Convergence vers le TOP 5 Suprême (Elo > 2 000)]             │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

### Le Risque d'Effondrement du Tournoi :
- **Si la question est banale** (*« Quels sont les meilleurs modèles pour notre MoA ? »*) : le jury LLM attribue des scores d'originalité médiocres (<1400 Elo), et le système converge vers des platitudes (ex: simple cascade pipeline, vote majoritaire naïf).
- **Si la question pose un conflit dialectique / trilemme irréconciliable** avec contraintes physiques strictes : Co-Scientist est forcé de franchir les frontières de disciplines différentes (systèmes distribués, méthodes formelles, topologie différentielle, physique statistique), produisant des percées de niveau publication (comme `DGEI` à **2055.2 Elo** ou `ALBS` à **2044.8 Elo**).

---

## 💎 2. Les 5 Principes d'Or de Formulation (Extraits de `research-docs/`)

### Règle 1 : Toujours Poser un Conflit Dialectique (Le Trilemme Fondamental)
Ne jamais poser une question ouverte unilatérale. Décomposer le problème sous forme d'un **trilemme** où l'optimisation naïve d'une branche détruit les deux autres.

*Exemple canonique (Session 866868)* :
1. *Irréversibilité autorégressive* (un mauvais token contamine tout le contexte).
2. *Satisfaction déterministe des contraintes* (garanties formelles de vérification sans crash).
3. *Allocation dynamique de calcul frugal* (budget mémoire unifiée < 16-32 Go, modèles 0.5B à 7.5B).

### Règle 2 : Rédiger Impérativement la Clause d'Anti-Nouveauté
Co-Scientist intègre un filtre anti-tuyauterie stricte. Il faut **systématiquement expliciter les contre-exemples interdits** dans le `goal` :
```text
Important: Strongly prefer a more novel groundbreaking idea. We are interested in true novelty which would be interesting to domain experts.
Examples of not truly novel ideas:
- combinations of existing well known mechanisms have limited novelty and is not groundbreaking.
- suggesting that an already known mechanism is the main mechanism has limited novelty.
- suggesting that influence is direct when the influence is already known has limited novelty.
- suggesting a known mechanism and testing it in a new way has limited novelty.
```

### Règle 3 : Exiger une Synergie Transformative Multi-Paradigmes ($S \ge 4$)
Le prompt doit exiger la combinaison d'au moins **deux patrons distincts** :
- **Pattern 1** : Patron d'échantillonnage, d'intention ou d'allocation de calcul (ex: *Asymmetric Latent Gating via Sub-1B Probes*, *Discrete Diffusion Canvas*).
- **Pattern 2** : Patron de maintien de vérité, de preuve ou d'invariance formelle (ex: *Justification-based Truth Maintenance System*, *Cellular Sheaf Laplacian*, *Saga Transaction Compensation*).
- **Synergie attendue** : L'émergence d'une propriété impossible pour chaque patron pris isolément.

### Règle 4 : L'Ancrage Matériel Frugal & Zéro-Cloud (Hardware Invariants)
Fixer expressément les contraintes d'exécution réelles :
- Matériel cible : **Apple Silicon Metal MPS / RAM Unifiée 16–32 Go** (ou <8 Go pour essaim nano).
- Zéro dépendance vers des APIs cloud privatives.
- Mécanismes bas niveau valorisés : mémoire partagée sans copie ($0$-copy pointers), troncature de cache KV en temps $O(1)$, encodage FP16/INT8 évitant les pièges de déquantisation sub-1B.

### Règle 5 : L'Exploitation de l'Asymétrie $P \neq NP$ (Génération vs Vérification)
La synthèse d'une hypothèse ou d'un raisonnement complexe par un SLM relève d'une recherche heuristique complexe (analogue à $\text{NP-hard}$), mais sa validation peut être menée en **temps déterministe polynomial $P$** par des sondes statiques :
- Parseurs AST syntaxiques (`SafeProbeHarness`).
- Résolveurs logiques formels / solveurs SAT/SMT.
- Graphes de dépendances causales JTMS (vérification de propagation d'étiquettes en temps linéaire).

---

## 📝 3. Le Gabarit Universel de Question de Recherche (The Golden Template)

Toute question de recherche destinée à Co-Scientist doit adopter la structure suivante :

```text
Title: [Adjectif de Rupture] [Domaine Principal] : [Résultat Émergent Visé] via [Mécanisme 1] and [Mécanisme 2]

Goal:
[PARAGRAPHE 1 : ÉNONCÉ DE LA MISSION FONDAMENTALE]
Propose a single, novel, and mathematically grounded hybrid AI agent architecture that [objectif clé] operating under [contraintes matérielles strictes, ex: Apple Silicon Metal MPS <= 16-32 GB, zero cloud].

[PARAGRAPHE 2 : LE TRILEMME DIALECTIQUE OU TÉTRALEMME]
The proposed architecture must resolve the fundamental trilemma of [nom du domaine] :
1. [Conflit A : ex. Erreur autorégressive en cascade / Fragilité des petits modèles]
2. [Conflit B : ex. Incohérence des représentations latentes / Conflit de tokenizers]
3. [Conflit C : ex. Inflation de latence inter-agents / Saturation de bande passante mémoire]

[PARAGRAPHE 3 : CLAUSE D'ANTI-NOUVEAUTÉ EXPLICITE]
Important: Strongly prefer a truly groundbreaking idea that domain experts in [Disciplines Clés] would find non-trivial.
Examples of ideas that lack novelty and will be scored down:
- Merely cascading models in a static sequential pipeline (e.g., generator -> judge -> refiner).
- Traditional majority voting or naive reciprocal rank fusion without formal truth maintenance.
- Proposing generic agent personas without structural, algorithmic, and state-machine formulations.
- Suggesting existing prompt-engineering templates without hardware-aware architectural integration.

[PARAGRAPHE 4 : INVARIANTS SYSTÈME & GARANTIES ATTENDUES]
The proposal must explicitly formalize the execution lifecycle, state transitions, causal failure recovery, and asymptotic memory complexity O(...) under local execution.
```

---

## 📊 4. Schéma de Configuration JSON Officiel Co-Scientist (IdeaForge)

Pour créer un fichier de tournoi conforme aux archives de [`local_llm_adk/research-docs/`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/research-docs), utiliser ce schéma :

```json
{
  "title": "<Titre Perforant>",
  "goal": "<Texte complet du Goal rédigé selon le Golden Template>",
  "attributes": [
    {
      "name": "Pattern 1",
      "extractor": "Identify the primary architectural pattern governing generative synthesis, capacity allocation, or routing."
    },
    {
      "name": "Pattern 2",
      "extractor": "Identify the secondary architectural pattern governing epistemic verification, truth maintenance, or consensus."
    },
    {
      "name": "Synergy",
      "extractor": "Rate the synergy from 1 to 5: 1: Simple linear pipeline. 3: Modular optimization. 5: Transformative super-additive intelligence unlocking emergent capabilities impossible individually. Provide causal justification."
    },
    {
      "name": "Implementation Complexity",
      "extractor": "Estimate the implementation complexity on local Metal MPS runtimes from 1 to 5. 1: Trivial Python wrapper. 3: Moderate multi-process agent pipeline. 5: Advanced C++/Metal zero-copy memory buffer management and custom KV-cache pointer manipulators."
    },
    {
      "name": "Novelty",
      "extractor": "Evaluate whether the proposed mechanism represents a genuine architectural breakthrough or an incremental prompt re-arrangement."
    },
    {
      "name": "Correctness",
      "extractor": "Verify mathematical, epistemic, and distributed systems correctness."
    },
    {
      "name": "Hardware Grounding",
      "extractor": "Assess whether the architecture strictly complies with local edge memory constraints (<16-32GB active VRAM, >100 TPS throughput)."
    }
  ],
  "preferences": [
    "The architecture must integrate at least two distinct, advanced AI paradigms into a coherent whole.",
    "The proposal must incorporate deterministic validation gates (AST parsers, type checkers, SMT constraints, or JTMS dependency trackers).",
    "The mechanism must feature non-monotonic revision capabilities (invalidating false intermediate lemmas without regenerating unaffected context branches).",
    "The proposal must detail memory lifecycle and communication protocols, explicitly avoiding serial text-context bloat.",
    "The proposal must include a formal name and acronym for the new architecture."
  ],
  "shouldBeNovel": true,
  "shouldBeCorrect": true,
  "shouldMaximizeImpact": true,
  "shouldBeFeasible": true
}
```

---

## 🏛️ 5. Analyse Rétrospective des Percées du Dépôt (`research-docs/`)

| Session | Titre du Tournoi | Elo Max | Architectures Gagnantes | Principes Clés Validés |
|:---:|---|:---:|---|---|
| **`349502`** | Novel AI Agent Architecture | `1 940` | `Tree-of-Thoughts + JTMS` | Première formalisation de la révision de croyance couplée à un espace de recherche arborescent. |
| **`866868`** | Hybrid AI Agent for Local Runtimes | **`2 055.2`** | 🥇 **`DGEI`** (Diffusion + JTMS)<br>🥈 **`ALBS`** (Blackboard + 0-copy)<br>🥉 **`SDE`** (ATMS + Diff Dataflow)<br>🏅 **`LDSL`** (Saga + SAE)<br>🎖️ **`HLS`** (Sheaf Laplacian) | Résolution de l'irréversibilité autorégressive ; élimination du piège de la quantification 4-bit pour les SLMs ; gestion de l'obstruction cohomologique ($H^1$). |
| **`650339`** | Recursive Self-Improvement (RSI) AI | **`2 048.7`** | 🥇 **`Omega-RSI`** (P≠NP Asymétrie)<br>🥈 **`DeepSWE-Saga`** | Auto-amélioration bornée par vérification polynomiale $P$ sur benchmark logiciel réel. |

---

## 🔍 6. Grille d'Audit Pre-Flight (Avant Soumission à Co-Scientist)

Avant d'injecter une requête dans Co-Scientist, valider impérativement les **8 critères d'excellence** :

| N° | Critère de Rigueur | Description | Statut Requis |
|:---:|---|---|:---:|
| 1 | **Titre Perforant** | Contient le mécanisme d'action et la propriété émergente visée (pas de titre vague). | ✅ OBLIGATOIRE |
| 2 | **Trilemme Explicite** | 3 tensions contradictoires numérotées empêchant toute solution naïve. | ✅ OBLIGATOIRE |
| 3 | **Anti-Nouveauté Formelle** | Liste explicite d'au moins 4 idées rejetées (pipeline statique, vote simple, personas vagues). | ✅ OBLIGATOIRE |
| 4 | **Binarité Multi-Paradigmes** | Mention explicite de `Pattern 1` et `Pattern 2` distincts. | ✅ OBLIGATOIRE |
| 5 | **Ancrage Matériel** | Contraintes matérielles chiffrées (RAM unifiée, Metal MPS, VRAM max, débit TPS). | ✅ OBLIGATOIRE |
| 6 | **Non-Monotonicité** | Prise en compte de la révision de croyance / invalidation de lemme sans crash. | ✅ OBLIGATOIRE |
| 7 | **Garanties Asymptotiques** | Exigence de formulation mathématique ou de machine à états finis. | ✅ OBLIGATOIRE |
| 8 | **Nom & Acronyme Imposés** | Consigne imposant un nom distinct et mémorable pour l'architecture. | ✅ OBLIGATOIRE |

---

## 🛠️ 7. Script d'Audit et de Génération Automatisé

Le script Python associé [`skills/coscientist-research-architect/scripts/validate_and_format_query.py`](file:///Users/julienmiquel/PRIVATE/local-llm/skills/coscientist-research-architect/scripts/validate_and_format_query.py) permet d'auditer et de formater automatiquement toute proposition de question de recherche :

```bash
# Vérifier la conformité d'une configuration de tournoi JSON
.venv/bin/python skills/coscientist-research-architect/scripts/validate_and_format_query.py --file ma_recherche.json

# Générer une configuration standardisée à partir d'un fichier texte ou prompt
.venv/bin/python skills/coscientist-research-architect/scripts/validate_and_format_query.py --prompt "Concevoir un essaim de SLMs pour l'analyse de code formel"
```
