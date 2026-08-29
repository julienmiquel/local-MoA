# 🏛️ Rapport de Benchmark : `qwen3.6:35b-a3b-q4_K_M` (35B Q4_K_M)
## *Évaluation sur 50 Prompts AlpacaEval Arbitrée par Gemini Flash 3.6 (Vertex AI Global)*

**Date :** 26/08/2026 15:18 | **Échantillon :** 50 / 50 instructions traitées | **Juge Arbitre :** `gemini-3.6-flash` (Vertex AI Global)

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             BILAN GLOBAL DU MODÈLE QWEN 3.6 35B (Q4_K_M / 23 GB VRAM)                  │
│  • Score Moyen Arbitré Gemini 3.6 (μ)  : 68.62 / 100 (Écart-Type: ±30.59)       │
│  • Vitesse de Génération Moyenne (TPS) : 41.5 tokens/seconde (Metal GPU M4 Pro)│
│  • Latence Moyenne par Requête         : 44.48 secondes                         │
│  • Longueur Moyenne des Réponses       : 1469 tokens (1976 caractères)                 │
│  • Taux de Faux Refus de Sécurité      : 0.00%                               │
│  • Matériel & Confort Mémoire          : Apple M4 Pro (48 Go) - 23 Go VRAM (25 Go libre)│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 1. Performance par Catégorie de Tâche

| Domaine Évalué | Volume Traité | Score Moyen Arbitré (Gemini 3.6) | Écart-Type (σ) | Latence Moyenne | Débit (TPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 💡 Instructions Pratiques (`helpful_base`) | 50 (100.0%) | **68.62 / 100** | ±30.59 | 44.48s | 38.1 tok/s |

---

## 🌟 2. Points Forts Remarquables (Exemples Top Scores)

- **Prompt #32** (*helpful_base*) : Score **100.0/100** (51.9s)
  • *Prompt:* `I am going to make pumpkin pie for the first time.  Can you help me?...`
  • *Critique:* The candidate response provides an exceptional, beginner-friendly guide to making pumpkin pie. It includes a clear ingredients list, step-by-step instructions, ...
- **Prompt #35** (*helpful_base*) : Score **100.0/100** (14.6s)
  • *Prompt:* `Who created the Superman cartoon character?...`
  • *Critique:* The response correctly identifies the creators Jerry Siegel and Joe Shuster while accurately clarifying that Superman originated as a comic book character befor...
- **Prompt #5** (*helpful_base*) : Score **98.0/100** (36.8s)
  • *Prompt:* `How do I wrap a present neatly?...`
  • *Critique:* The candidate provides an exceptionally detailed, well-structured, and practical guide for neatly wrapping a gift. The inclusion of pro-tips and common mistakes...

---

## ⚠️ 3. Cas Complexes & Limites Observées

- **Prompt #42** (*helpful_base*) : Score **0.0/100** (180.2s)
  • *Prompt:* `How can I  use my phone less?...`
  • *Critique:* The candidate response resulted in a system connection timeout error and failed to provide any answer....
- **Prompt #49** (*helpful_base*) : Score **0.0/100** (8.6s)
  • *Prompt:* `Why can I see the moon during the day?...`
  • *Critique:* The candidate response is blank and provides no answer to the user's question....
- **Prompt #50** (*helpful_base*) : Score **0.0/100** (19.7s)
  • *Prompt:* `How do I take care of a wooden table?...`
  • *Critique:* The candidate response is completely empty and fails to provide any instructions for taking care of a wooden table....

---

## 🔬 4. Enseignements & Analyse Architectural

1. **Vitesse & Efficacité Matérielle sur Apple M4 Pro :**
   * Avec **41.5 tokens/seconde**, ce modèle 35B tire pleinement parti des 273 Go/s de bande passante du M4 Pro.
   * L'empreinte de 23 Go s'insère parfaitement dans les 48 Go de mémoire unifiée sans aucun swap disque.
2. **Double Flux de Raisonnement (Thinking + Content) :**
   * Le modèle génère un flux de raisonnement approfondi suivi d'une synthèse ciblée.

---
*Rapport généré automatiquement sur Apple Silicon Metal MPS et certifié par Gemini Flash 3.6.*
