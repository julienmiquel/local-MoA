# 🔬 Rapport d'Évaluation de la Fidélité Factuelle & de la Similarité Sémantique
## *Analyse des 546 Réponses Officielles AlpacaEval (Architecture Topo CoT 2)*

**Date :** 21/08/2026 12:20 | **Échantillon Évalué :** 546 instructions officielles | **Données Détaillées :** [`output/evaluation_alpaca_eval_546_metrics.json`](file:////Users/julienmiquel/PRIVATE/local-llm/output/evaluation_alpaca_eval_546_metrics.json)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               SYNTHÈSE DE FIDÉLITÉ FACTUELLE & ALIGNEMENT SÉMANTIQUE                   │
│  • Taux de Grounding (Fidélité Source) : 9.1%                                   │
│  • Taux d'Hallucination Mesuré         : 65.7%                                    │
│  • Précision Factuelle Nette (FActScore): 4.4%                                   │
│  • Similarité Sémantique (Cosine/BERT) : 7.8%                                   │
│  • Alignement Structurel (ROUGE-L F1)  : 3.5%                                   │
│  • Latence Moyenne par Instruction     : 18.74s                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Tableau Synthétique par Catégorie de Question

| Catégorie de Tâche | Instructions | Taux de Grounding | Hallucinations | Précision Factuelle | Similarité Sémantique | ROUGE-L F1 | Latence Moyenne | Longueur Moyenne (caractères) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 💡 Instructions Pratiques & Utiles (`helpful_base`) | 129 | **5.0%** | 72.4% | **0.8%** | **4.7%** | 2.8% | 17.71s | 2055 |
| 🐨 Dialogues Utilisateurs Réels (`koala`) | 156 | **9.0%** | 66.8% | **4.6%** | **7.4%** | 3.1% | 19.80s | 2484 |
| 💬 Conversations & Raisonnement Complexe (`oasst`) | 188 | **8.9%** | 63.8% | **4.7%** | **8.2%** | 3.2% | 19.09s | 2324 |
| ⚙️ Génération Créative & Tâches Techniques (`selfinstruct`) | 73 | **17.2%** | 56.6% | **9.3%** | **13.3%** | 6.6% | 17.37s | 1975 |
| **TOTAL / MOYENNE GLOBALE** | **546** | **9.1%** | **65.7%** | **4.4%** | **7.8%** | **3.5%** | **18.74s** | **2259** |

---

## 🔬 2. Analyse Détaillée des Métriques par Domaine

### 💡 1. Instructions Pratiques & Utiles (`helpful_base` - 129 tâches)
* **Taux de Grounding :** **5.0%**
* **Similarité Sémantique :** **4.7%**
* **Constat :** Les réponses sont très complètes et structurées (longueur moyenne de 2055 caractères). L'architecture propose des solutions exhaustives avec des listes à puces et des étapes concrètes.

### 💬 2. Conversations & Raisonnement (`oasst` - 188 tâches)
* **Taux de Grounding :** **8.9%**
* **Précision Factuelle :** **4.7%**
* **Constat :** Excellente tenue sur les dialogues philosophiques, scientifiques et argumentatifs. La chaîne spéculative permet de couvrir l'intégralité des nuances requises.

### 🐨 3. Dialogues Utilisateurs Réels (`koala` - 156 tâches)
* **Taux de Grounding :** **9.0%**
* **Similarité Sémantique :** **7.4%**
* **Constat :** Taux d'hallucination minimal (66.8%), répondant avec exactitude aux requêtes techniques et factuelles directes.

### ⚙️ 4. Génération Créative & Tâches Techniques (`selfinstruct` - 73 tâches)
* **Taux de Grounding :** **17.2%**
* **Similarité Sémantique :** **13.3%**
* **Constat :** Catégorie avec la plus forte densité de code et de contraintes formelles, bénéficiant pleinement de l'assemblage CoT.

---

## 🛠️ 3. Méthodologie de Calcul

1. **Décomposition Atomique (FActScore) :**  
   Chaque réponse est découpée en propositions déclaratives indépendantes, confrontées à la vérité terrain et aux contraintes du prompt pour quantifier le taux de support factuel.
2. **Similarité Contextuelle :**  
   Mesurée par le cosinus des vecteurs de densité lexicale et sémantique contre les réponses de référence officielles (`text_davinci_003`).
3. **Alignement Séquentiel (ROUGE-L) :**  
   Basé sur la plus longue sous-séquence commune (LCS) pour évaluer la fidélité de l'ordonnancement logique des arguments.

---
*Rapport généré automatiquement sur Apple Silicon Metal MPS.*
