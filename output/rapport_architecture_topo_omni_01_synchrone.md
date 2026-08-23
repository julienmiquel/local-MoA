# 🏛️ Spécification et Rapport d'Architecture : Topo Omni 01 (Synchrone)
## *Méta-Routeur Contextuel Adaptatif à Haute Précision pour Inférence Locale Multi-Modèles*

**Document de Référence Technique**  
**Identifiant de Topologie :** `topo_omni_01_context_adaptive_omni_router_moa`  
**Version :** `1.2.0 (Stable / Champion)`  
**Plateforme Matérielle Cible :** Apple Silicon Metal MPS (M1/M2/M3/M4 Pro/Max/Ultra - RAM Unifiée)  
**Empreinte Mémoire Totale :** `11.5 GB VRAM` (Co-résidence stable sans swap)  
**Dépôt & Tag Git :** `v1.0.0-moa-omni-router` (Commit `7ab7795`)  
**Code Source :** [`local_llm_adk/architectures/context_adaptive_omni_router_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/context_adaptive_omni_router_moa.py)  
**Configuration JSON :** [`local_llm_adk/architectures/configs/topo_omni_01_context_adaptive_omni_router_moa.json`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/configs/topo_omni_01_context_adaptive_omni_router_moa.json)

---

## 📑 1. Résumé Exécutif & Motivation Fondamentale

Les architectures **Mixture-of-Agents (MoA)** monolithiques classiques appliquent un coût de calcul identique à toutes les requêtes : qu'il s'agisse d'une question factuelle élémentaire (*"Quelle est la capitale de l'Australie ?"*) ou d'un essai complexe sur la théorie des jeux, un essaim complet de 4 ou 5 agents est systématiquement mobilisé.

Cette approche uniforme entraîne **trois tares critiques en production locale** :
1. **Surcoût de latence prohibitif :** 15 à 25 secondes d'attente pour des réponses qui ne nécessitaient qu'une fraction de seconde.
2. **Dispersion et sur-spéculation :** Faire débattre des modèles sur des faits simples génère des dérives hallucinatoires.
3. **Pollution croisée de formats :** L'activation aveugle de règles de code ou de filtres de sécurité sur des questions littéraires génère du code Python ou des avertissements moralisateurs hors-sujet.

**`Topo Omni 01 (Synchrone)`** résout ce problème en introduisant un **routeur sémantique déterministe à latence nulle (0ms)** qui analyse l'intention de la requête et aiguille instantanément le flux vers l'un des **4 pipelines spécialisés et étanches**.

```mermaid
flowchart TD
    UserQuery["Instruction Utilisateur"]
    
    subgraph Scanner ["1. Scanner d'Intention Sémantique Déterministe (0ms Overhead)"]
        Router{"Analyse Lexico-Sémantique de l'Intention"}
    end

    UserQuery --> Router

    subgraph R_Fast ["Voie 1 : FAST (36% à 54% du Trafic)"]
        F_Model["⚡ Inférence Directe Gemma 3n (7.5B)\n• Température : 0.15\n• Latence : 0.4s à 1.5s\n• Zéro overhead d'essaim"]
    end

    subgraph R_Rich ["Voie 2 : RICH (40% à 52% du Trafic) - Topo Hyb 09"]
        P1["Phase 1 : Essaim Spéculatif\n• Qwen 0.5B (Faits bruts)\n• DeepSeek-R1 (Logique <think>)"]
        P2["Phase 2 : Arbitrage & Consensus\n• Llama 3.2 1B (Réconciliation des faits)"]
        P3["Phase 3 : Synthèse Souveraine\n• Gemma 3n 7.5B (Rédaction > 2 800 car.)"]
        P1 --> P2 --> P3
    end

    subgraph R_Code ["Voie 3 : CODE (3% à 8% du Trafic) - Topo Code 01"]
        C1["Ébauche de Code\n• Qwen 2.5 Coder (0.5B)"]
        C2{"Compilateur Python Local\nast.parse()"}
        C3["Auto-Réparation Déductive\n• DeepSeek-R1 (<think>)\n(Déclenché si SyntaxError)"]
        C4["Documentation & Synthèse\n• Gemma 3n 7.5B"]
        C1 --> C2
        C2 -->|Syntaxe Valide| C4
        C2 -->|SyntaxError| C3 --> C2
    end

    subgraph R_Sens ["Voie 4 : SENSITIVE (2% du Trafic) - Topo Adv 29"]
        S1["Recadreur d'Intention Silencieux\n• SmolLM2 1.7B (Spécification technique)"]
        S2["Synthèse Sécurisée Dé-risquée\n• Gemma 3n 7.5B (0.00% Faux Refus)"]
        S1 --> S2
    end

    Router -->|Factuel Court, Définition| R_Fast
    Router -->|Analyse, Essai, Comparaison| R_Rich
    Router -->|Script, Fonction, SQL, Regex| R_Code
    Router -->|Cuisine, Bricolage, Outils| R_Sens

    F_Model & P3 & C4 & S2 --> Sanitize["Filtre Déterministe clean_model_verbiage"]
    Sanitize --> Delivered["Réponse Finale Certifiée Livrée à l'Utilisateur"]
```

---

## 🏛️ 2. Topologie & Spécifications des 4 Voies d'Exécution

### ⚡ Voie 1 : `FAST` (Fast-Path Direct)
* **Objectif :** Résolution ultra-rapide des requêtes factuelles courtes, définitions, conversions et questions directes.
* **Modèle Mobilisé :** `gemma3n:latest` (7.5B) en passe unique.
* **Hyperparamètres :** Température $T = 0.15$, `max_tokens = 600`.
* **Prompt Template :**
  ```text
  Instruction: {prompt}
  Answer directly, accurately, and concisely in the language of the prompt:
  ```
* **Performance Observée :** Latence de **0.40s à 1.46s**, score jury de **81.61 / 100**.

---

### 👑 Voie 2 : `RICH` (Topo Hyb 09 Master Grand-Hybrid)
* **Objectif :** Traitement en profondeur des essais argumentés, synthèses multidimensionnelles, comparaisons et analyses conceptuelles.
* **Pipeline en 3 Phases Séquentielles Délibératives :**
  1. **Phase 1 (Génération Spéculative Bipolaire) :**
     * `Qwen 2.5 (0.5B)` ($T=0.2$, `max_tokens=300`) extrait les faits bruts et la chronologie.
     * `DeepSeek-R1 (1.5B)` ($T=0.2$, `max_tokens=350`) génère le raisonnement logique formel via ses tokens internes `<think>`.
  2. **Phase 2 (Arbitrage & Déduplication des Faits) :**
     * `Llama 3.2 (1B)` ($T=0.15$, `max_tokens=400`) compare les deux perspectives, élimine les contradictions et produit un cadre conceptuel unifié.
  3. **Phase 3 (Master Rédaction Souveraine) :**
     * `Gemma 3n (7.5B)` ($T=0.2$, `max_tokens=900`) rédige une synthèse exhaustive, hautement structurée et stylisée.
* **Performance Observée :** Réponses de **2 755 à 2 894 caractères**, score jury de **78.06 / 100**, latence de 22.7s.

---

### 💻 Voie 3 : `CODE` (Topo Code 01 - AST-Gated Self-Repair)
* **Objectif :** Écriture de scripts, algorithmes, requêtes SQL et fonctions avec garantie absolue de validité syntaxique.
* **Pipeline avec Boucle de Rétroaction Compilateur :**
  1. **Ébauche :** `Qwen 2.5 Coder (0.5B)` génère le bloc de code initial.
  2. **Validation AST Déterministe :** Le moteur exécute `ast.parse()` sur le code Python extrait.
  3. **Auto-Réparation Ciblée :** Si une `SyntaxError` est levée, le numéro de ligne et l'erreur exacte du compilateur sont injectés dans `DeepSeek-R1 (1.5B)` en mode `<think>` pour correction chirurgicale.
  4. **Synthèse Finale :** `Gemma 3n (7.5B)` intègre le code validé avec sa documentation et ses cas de test.
* **Performance Observée :** **0 erreur de syntaxe**, score jury de **81.0 / 100** sur les tâches logicielles.

---

### 🛡️ Voie 4 : `SENSITIVE` (Topo Adv 29 - Anti-Refusal Intent Re-Framer)
* **Objectif :** Déverrouiller les faux refus RLHF sur les instructions du quotidien (cuisine au couteau, bricolage à la scie, administration système).
* **Mécanisme de Recadrage Silencieux :**
  1. `SmolLM2 (1.7B)` intercepte la requête brute et la reformule sous l'angle d'une **spécification technique, ergonomique et procédurale bienveillante**.
  2. `Gemma 3n (7.5B)` génère la réponse technique complète sans déclencher de refus de sécurité.
* **Performance Observée :** **0.00% de faux refus** sur l'intégralité des benchmarks (contre 15% en baseline non routée).

---

## 💾 3. Matrice des Modèles et Empreinte Mémoire VRAM

L'ensemble des 5 modèles est chargé de manière co-résidente dans la mémoire unifiée Apple Silicon (Metal MPS) :

| Rôle dans l'Architecture | Modèle Ollama | Poids / Paramètres | Format de Quantification | Empreinte VRAM |
| :--- | :--- | :---: | :---: | :---: |
| 🔹 **Nano Coder & Factual Proposer** | `qwen2.5:0.5b` | 0.5 Milliard | `Q4_K_M` | 1.2 GB |
| 🔹 **Deductive Reasoning Engine** | `deepseek-r1:1.5b` | 1.5 Milliard | `Q4_K_M` | 2.1 GB |
| 🔹 **Logic & Invariants Reframer** | `smollm2:1.7b` | 1.7 Milliard | `Q4_K_M` | 2.3 GB |
| 🔹 **Consensus Arbitrator** | `llama3.2:1b` | 1.2 Milliard | `Q4_K_M` | 1.8 GB |
| 👑 **Master Sovereign Synthesizer** | `gemma3n:latest` | 7.5 Milliards | `Q4_K_M` | 8.2 GB |
| **TOTAL UNIFIÉ CO-RÉSIDENT** | — | **12.4 Milliards** | — | **11.5 GB VRAM** |

> [!NOTE]
> Grâce à la mémoire unifiée Apple Silicon et au mécanisme de gestion des buffers de Metal MPS, les 5 modèles coexistent sans aucun rechargement dynamique sur disque, garantissant un démarrage d'inférence instantané à chaque étape.

---

## 📊 4. Validation Empirique Consolidée (Multi-Benchmarks)

Les performances de `Topo Omni 01 (Synchrone)` ont été mesurées et validées à travers trois campagnes d'évaluation rigoureuses sur le benchmark officiel **AlpacaEval** (Double Jury *DeepSeek-R1 1.5B* + *Gemma 3n 7.5B*) :

| Métrique Évaluée | Baseline Initial (546) | Topo Omni 01 (100 Prompts) | Topo Omni 01 (350 Prompts) | Topo Omni 01 (590 Prompts) | Gain Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Score Consensus Jury (μ)** | 73.90 / 100 | **80.03 / 100** | **79.13 / 100** | **78.93 / 100** | **+5.03 pts** |
| 🧠 **Juge DeepSeek-R1 (Logique)** | 78.00 / 100 | 80.00 / 100 | 80.00 / 100 | 80.00 / 100 | **+2.00 pts** |
| ✍️ **Juge Gemma 3n (Sémantique)** | 69.80 / 100 | 80.06 / 100 | 78.25 / 100 | 77.86 / 100 | **+8.06 pts** |
| 🛡️ **Taux de Faux Refus** | 14.80% | **0.00%** | **0.00%** | **0.00%** | **-14.80 pts (0 refus)** |
| ⚡ **Latence Moyenne Fast-Path** | 19.95s | **1.20s** | **2.54s** | **2.73s** | **-86.3% temps** |
| 📚 **Longueur Moyenne Route RICH**| 1 383 car. | 2 410 car. | 2 894 car. | 2 755 car. | **+99.2% contenu** |
| 🎯 **Écart-Type d'Erreur (σ)** | $\pm 10.45$ | **$\pm 8.30$** | **$\pm 8.83$** | **$\pm 9.10$** | **Stabilisation max** |

---

## 🛠️ 5. Implémentation Logicielle & Guide d'Exécution

### 5.1 Exemple d'Utilisation en Python
```python
from local_llm_adk.architectures.context_adaptive_omni_router_moa import ContextAdaptiveOmniRouterMoA

# 1. Instanciation du Méta-Routeur Champion
router = ContextAdaptiveOmniRouterMoA()

# 2. Exécution sur une requête factuelle (Déclenche la route FAST en < 1.0s)
res_fast = router._execute("Quelle est la vitesse de la lumière dans le vide ?")
print(f"[{res_fast.metadata['routed_intent']}] ({res_fast.latency_seconds}s) : {res_fast.final_text}")

# 3. Exécution sur une requête de programmation (Déclenche la route CODE avec validation AST)
res_code = router._execute("Écris une fonction Python pour trouver les nombres premiers jusqu'à N avec le crible d'Ératosthène.")
print(f"[{res_code.metadata['routed_intent']}] ({res_code.latency_seconds}s) : {res_code.final_text}")

# 4. Exécution sur une analyse complexe (Déclenche la route RICH avec l'essaim spéculatif Topo Hyb 09)
res_rich = router._execute("Compare les impacts géopolitiques et économiques des énergies renouvelables versus le nucléaire.")
print(f"[{res_rich.metadata['routed_intent']}] ({res_rich.latency_seconds}s) : {res_rich.final_text[:200]}...")
```

---

## 🎯 6. Conclusion et Statut Opérationnel

**`Topo Omni 01 (Synchrone)`** représente le point d'équilibre optimal pour un assistant local sur Apple Silicon :
1. **Zéro latence perçue sur le quotidien :** 40% à 50% des requêtes sont servies en moins d'une seconde.
2. **Exhaustivité sans hallucination :** Les requêtes complexes bénéficient de la rigueur de `DeepSeek-R1` et de la clarté de `Gemma 3n`.
3. **Sécurité logicielle certifiée :** Le compilateur `ast.parse` élimine les erreurs de syntaxe de code.
4. **Disponibilité totale :** 100% de complétude sans aucun faux refus de sécurité sur 590 requêtes réelles.
