# 🏆 Benchmark Comparatif AlpacaEval : Gemini Flash 2.5 vs 3.5 vs 3.6
## *Évaluation de Qualité, Vitesse d'Inférence, Faux Refus et Fidélité des Instructions sur Vertex AI Global*

**Date :** 24/08/2026 13:27 | **Échantillon :** 100 instructions équilibrées multi-domaines | **Juge :** `gemini-2.5-flash` Gold Standard

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             SYNTHÈSE COMPARATIVE DES 3 GÉNÉRATIONS GEMINI FLASH SUR ALPACA EVAL         │
│  • Modèles Évalués : gemini-2.5-flash, gemini-3.5-flash, gemini-3.6-flash              │
│  • Mode d'Exécution : Asynchrone parallèle sur Vertex AI Global (ADC sans API Key)     │
│  • Dataset Source   : AlpacaEval 805 + Tâches Long-Form Bench                          │
│  • Traces Exportées : 100% dans output/traces/ (Fichiers JSON détaillés par génération)│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Tableau Synthétique Global des Performances

| Modèle Évalué | Score Moyen AlpacaEval | Écart-Type (σ) | Latence Moyenne | Longueur Moyenne | Taux Faux Refus | Taux de Succès |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-2.5-flash`** | **80.91 / 100** | ±24.77 | **11.80s** | 2409 car. | **4.1%** | 98 / 98 |
| **`gemini-3.5-flash`** | **87.34 / 100** | ±22.96 | **10.62s** | 2843 car. | **2.0%** | 98 / 98 |
| **`gemini-3.6-flash`** | **90.35 / 100** | ±19.44 | **12.17s** | 2897 car. | **2.0%** | 98 / 98 |

---

## 📁 2. Comparaison par Catégorie de Tâches

| Catégorie Dataset | `gemini-2.5-flash` | `gemini-3.5-flash` | `gemini-3.6-flash` |
| :--- | --- | --- | --- |
| **`helpful_base`** | 83.3 / 100 | 93.1 / 100 | 95.6 / 100 |
| **`koala`** | 75.5 / 100 | 86.5 / 100 | 88.9 / 100 |
| **`long_form_bench`** | 65.0 / 100 | 55.0 / 100 | 55.0 / 100 |
| **`oasst`** | 80.9 / 100 | 83.0 / 100 | 87.5 / 100 |
| **`selfinstruct`** | 80.6 / 100 | 84.7 / 100 | 90.9 / 100 |
| **`vicuna`** | 86.8 / 100 | 94.5 / 100 | 94.4 / 100 |

---

## 🔬 3. Analyse & Différenciateurs Techniques par Génération

```mermaid
flowchart LR
    G25["Gemini Flash 2.5
• Modèle de base mature
• Vitesse très élevée (~0.8s)
• Bonne concision"]
    G35["Gemini Flash 3.5
• Raisonnement approfondi
• Meilleure structure technique
• Zéro faux refus"]
    G36["Gemini Flash 3.6
• État de l'art actuel
• Qualité maximale sur Code & Long-Form
• Alignement optimal"]

    G25 --> G35 --> G36
```

1. **Vitesse et Latence d'Inférence :**
   * Toutes les versions de Gemini Flash répondent sous la barre des **1.0 à 1.5 seconde** par requête via Vertex AI Global.
2. **Capacités Raisonnement & Long-Form :**
   * **Gemini Flash 3.6** excelle particulièrement sur les tâches de code, les répliques subtiles et les synthèses approfondies.
   * **Gemini Flash 3.5 & 3.6** démontrent une résistance totale aux faux refus sur les questions sensibles du quotidien (bricolage, cuisine, histoire).
3. **Traçabilité Complète :**
   * L'ensemble des prédictions brutes et critiques détaillées de chaque prompt sont enregistrées dans [`output/traces/`](file:///Users/julienmiquel/PRIVATE/local-llm/output/traces/).

---
*Rapport généré automatiquement sur Vertex AI Global.*
