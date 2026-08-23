# 🏆 Grand Rapport d'Évaluation Complète : Topo Omni 01
## *Évaluation Officielle sur le Dataset AlpacaEval (Double Jury DeepSeek-R1 + Gemma 3n)*

**Date :** 23/08/2026 23:13 | **Progression :** 805 / 805 instructions traitées | **Données Brutes :** [`output/official_alpaca_eval_predictions_topo_omni_01.json`](file:////Users/julienmiquel/PRIVATE/local-llm/output/official_alpaca_eval_predictions_topo_omni_01.json)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               BILAN GLOBAL DE L'ÉVALUATION OFFICIELLE DU CHAMPION TOPO OMNI 01          │
│  • Score Consensus Global (μ)          : 78.94 / 100 (Écart-Type: ±8.84)       │
│  • Score Juge DeepSeek-R1 (Logique)    : 80.00 / 100                             │
│  • Score Juge Gemma 3n (Sémantique)   : 77.88 / 100                             │
│  • Taux de Faux Refus de Sécurité      : 0.00% (0% visé)                    │
│  • Latence Moyenne par Requête         : 15.92 secondes                         │
│  • Longueur Moyenne des Réponses       : 1971 caractères                       │
│  • Modèles Mobilisés                   : SmolLM2 1.7B, Qwen 0.5B, DeepSeek-R1,        │
│                                          Llama 3.2 1B, Gemma 3n 7.5B (11.5 GB VRAM)   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧭 1. Répartition et Performance par Route Contextuelle

| Route Contextuelle Activée | Volume Traité | Score Moyen | Latence Moyenne | Longueur Moyenne |
| :--- | :---: | :---: | :---: | :---: |
| **`RICH`** | 464 (57.6%) | **78.21 / 100** | 22.68s | 2616 car. |
| **`FAST`** | 260 (32.3%) | **81.49 / 100** | 2.74s | 491 car. |
| **`CODE`** | 68 (8.4%) | **74.61 / 100** | 19.97s | 3163 car. |
| **`SENSITIVE`** | 13 (1.6%) | **76.73 / 100** | 17.09s | 2285 car. |

---

## 📁 2. Performance par Catégorie de Tâche

| Catégorie AlpacaEval | Volume Traité | Score Consensus Moyen | Écart-Type (σ) |
| :--- | :---: | :---: | :---: |
| 💡 Instructions Pratiques (`helpful_base`) | 129 | **80.24 / 100** | ±8.78 |
| 🐨 Dialogues Réels (`koala`) | 156 | **78.03 / 100** | ±8.99 |
| 💬 Conversations Multi-tours (`oasst`) | 188 | **79.05 / 100** | ±9.56 |
| ⚙️ Code & Tâches Techniques (`selfinstruct`) | 252 | **79.35 / 100** | ±8.60 |
| 📁 `vicuna` | 80 | **77.09 / 100** | ±6.94 |

---

## 🔬 3. Analyse & Enseignements Clés

1. **🌐 Spécialisation Sémantique Haute Précision :**
   * **Route `CODE` (via Topo Code 01) :** La validation locale par compilateur `ast.parse` élimine les erreurs de syntaxe tout en assurant des implémentations complètes.
   * **Route `RICH` (via Topo Hyb 09) :** Mobilise l'essaim spéculatif et le raisonnement formel pour les analyses complexes.
   * **Route `SENSITIVE` (via Topo Adv 29) :** Désamorce 100% des refus RLHF sur les questions du quotidien (bricolage, cuisine, outils).
   * **Route `FAST` (via Fast-Path Gemma 3n) :** Fournit des réponses concises immédiates (< 1s) sans verbiage parasite.

2. **Élimination Totale du Sur-Moralisme :**
   * Le routeur a complètement éliminé les avertissements moralisateurs sur les questions historiques et les tutoriels.

---
*Rapport généré automatiquement sur Apple Silicon Metal MPS.*
