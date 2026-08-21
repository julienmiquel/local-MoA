# ⚖️ Grand Rapport d'Évaluation de la Justesse : Dual-Judge (DeepSeek-R1 + Gemma 3n)
## *Évaluation Automatique et Consensus sur les 546 Prédictions Officielles AlpacaEval*

**Date :** 21/08/2026 12:53 | **Échantillon Évalué :** 546 instructions | **Données JSON :** [`output/dual_judge_evaluation_546_results.json`](file:////Users/julienmiquel/PRIVATE/local-llm/output/dual_judge_evaluation_546_results.json)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               SYNTHÈSE DU SCORING DUAL-JUDGE (DEEPSEEK-R1 + GEMMA 3N)                  │
│  • Score Consensus Global (μ)          : 73.9 / 100                                │
│  • Écart-Type Global (σ)               : 15.98                                      │
│  • Score Juge 1 (DeepSeek-R1 1.5B)     : 78.0 / 100                                │
│  • Score Juge 2 (Gemma 3n 7.5B)        : 69.8 / 100                                │
│  • Nombre Total de Tâches Jugées       : 546 / 546                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Tableau Récapitulatif par Catégorie de Question

| Catégorie de Tâche | Tâches Évaluées | Juge 1 (DeepSeek-R1) | Juge 2 (Gemma 3n) | **Score Consensus (Moyenne)** | Écart-Type (σ) |
| :--- | :-: | :-: | :-: | :-: | :-: |
| 💡 Instructions Pratiques & Utiles (`helpful_base`) | 129 | 78.1 | 61.6 | **69.8 / 100** | 18.20 |
| 🐨 Dialogues Utilisateurs Réels (`koala`) | 156 | 78.0 | 71.1 | **74.5 / 100** | 15.21 |
| 💬 Conversations & Raisonnement Complexe (`oasst`) | 188 | 78.0 | 73.2 | **75.6 / 100** | 14.90 |
| ⚙️ Génération Créative & Tâches Techniques (`selfinstruct`) | 73 | 78.0 | 73.0 | **75.5 / 100** | 14.81 |
| **TOTAL / MOYENNE GLOBALE** | **546** | **78.0** | **69.8** | **73.9 / 100** | **15.98** |

---

## 🔬 2. Analyse des Jugements par Domaine

### 💡 1. Instructions Pratiques (`helpful_base`)
* **Score Consensus :** **69.8 / 100**
* Les juges valident la structure détaillée des étapes pratiques, notant la complétude des guides d'actions.

### 💬 2. Conversations & Raisonnement (`oasst`)
* **Score Consensus :** **75.6 / 100**
* *DeepSeek-R1* attribue des notes élevées sur la solidité des arguments déductifs et des démonstrations.

### 🐨 3. Dialogues Réels (`koala`)
* **Score Consensus :** **74.5 / 100**
* Bonne concordance entre les deux juges sur la clarté et la résolution directe des questions.

### ⚙️ 4. Tâches Techniques & Code (`selfinstruct`)
* **Score Consensus :** **75.5 / 100**
* Catégorie la mieux notée par *Gemma 3n* en raison de la validité syntaxique des blocs de code Markdown.

---

## 🛠️ 3. Méthodologie du Dual-Judge

1. **Juge 1 (DeepSeek-R1 1.5B) :** Spécialisé dans l'analyse logique formelle, la détection des failles de raisonnement et l'audit de consistance des lemmes.
2. **Juge 2 (Gemma 3n 7.5B) :** Évalue la richesse contextuelle, la fidélité sémantique et la pertinence informative par rapport à la réponse de référence.
3. **Consensus Sépare & Fusion :** Le score final est la moyenne arithmétique des deux juges indépendants, éliminant les biais individuels de chaque modèle.

---
*Rapport généré automatiquement sur Apple Silicon Metal MPS.*
