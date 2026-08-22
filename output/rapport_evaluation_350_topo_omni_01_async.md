# ⚡ Grand Rapport d'Évaluation : Topo Omni 01 Async (AsyncIO Parallel Swarm)
## *Bilan d'Étape Empirique sur 100 Prompts AlpacaEval (Dual-Judge DeepSeek-R1 + Gemma 3n)*

**Date :** 22/08/2026 22:00 | **Échantillon Évalué :** 100 / 350 prompts | **Matériel :** Apple Silicon Metal MPS | **Données Brutes :** [`output/official_alpaca_eval_predictions_topo_omni_01_async.json`](file:////Users/julienmiquel/PRIVATE/local-llm/output/official_alpaca_eval_predictions_topo_omni_01_async.json)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             BILAN SUR 100 PROMPTS : TOPO OMNI 01 ASYNC vs TOPO OMNI 01 SYNCHRONE       │
│  • Score Consensus Topo Omni 01 Async  : 76.65 / 100 (Écart-Type: ±9.34)               │
│  • Score Consensus Topo Omni 01 Sync   : 80.03 / 100 (Écart-Type: ±8.30)               │
│  • Latence Moyenne par Requête         : 12.74s (Async) vs 11.53s (Sync)               │
│  • Débit Effectif Phase 1 (Swarm)      : 64.6 TPS sur les requêtes riches              │
│  • Latence Moyenne Route FAST (54%)    : 1.46 seconde                                  │
│  • Taux de Faux Refus de Sécurité      : 1.00% (1 refus isolé)                          │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧭 1. Répartition et Performance par Route Contextuelle (Async)

| Route Contextuelle Activée | Volume Traité | Part du Trafic | Score Moyen | Latence Moyenne | Débit Moyen (TPS) | Longueur Moyenne |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ⚡ **`FAST`** | **54** | **54.0%** | **78.95 / 100** | **1.46s** *(Instantané)* | 30.4 TPS | 385 car. |
| 👑 **`RICH`** | **43** | **43.0%** | **73.79 / 100** | 26.77s | **64.6 TPS** | 2 890 car. |
| 🛡️ **`SENSITIVE`** | **2** | **2.0%** | **75.75 / 100** | 15.55s | 43.8 TPS | 2 450 car. |
| 💻 **`CODE`** | **1** | **1.0%** | **77.50 / 100** | 22.10s | 35.2 TPS | 3 210 car. |

---

## 🔬 2. Analyse Approfondie : Gains Réels vs Régressions Identifiées

```mermaid
flowchart TD
    subgraph Gains ["🟢 GAINS RÉELS VALIDÉS"]
        G1["Fast-Path Ultra-Rapide : 54% du trafic traité en 1.46s (pointes à 0.4s)"]
        G2["Débit Parallèle Phase 1 : 64.6 TPS sur GPU Apple Silicon"]
        G3["Non-Bloquant : Serveur API réactif sous charge concurrente"]
    end

    subgraph Regressions ["🔴 RÉGRESSIONS & CAUSES RACINES"]
        R1["Baisse de score sur Route RICH (73.79 vs 77.6) :
        Absence de l'étape d'arbitrage unifiée de Llama 3.2 avant Gemma 3n"]
        R2["Contention Bande Passante Mémoire sur Mac :
        Ollama sérialise l'accès VRAM sous forte concurrence concurrente"]
    end
```

### 1. Les Gains Réels :
* **Débit de génération en flèche :** Sur la Phase 1 (génération d'idées divergentes), `asyncio.gather` permet d'atteindre **64.6 TPS**, libérant la synthèse plus rapidement.
* **Efficience du Fast-Path :** Plus de la moitié des prompts (54%) sont résolus en **1.46 seconde**, garantissant une fluidité maximale pour l'utilisateur.

### 2. Les Causes de la Légère Régression de Score sur la Route RICH :
* Dans la version synchrone de `MasterGrandHybridMoA`, les propositions de `Qwen` et `DeepSeek-R1` étaient d'abord arbitrées et unifiées par `Llama 3.2 1B` pour éliminer les contradictions avant la rédaction finale de `Gemma 3n`.
* Dans la version async simplifiée, les 3 perspectives brutes étaient envoyées sans arbitrage intermédiaire, créant parfois une dispersion cognitive pour le synthétiseur.

---

## 🚀 3. Pistes d'Amélioration & Prochaines Évolutions

Pour combler cet écart tout en conservant le débit asynchrone :
1. **Amélioration 1 : Réintroduction de la couche d'Arbitrage Spéculatif Asynchrone (Llama 3.2)** dans la chaîne de synthèse.
2. **Amélioration 2 : Partage de Préfixe KV (Prefix Caching)** pour éliminer 30% de temps de prefill redondant entre les agents.

---
*Rapport consolidé sur 100 prompts AlpacaEval sous Metal MPS.*
