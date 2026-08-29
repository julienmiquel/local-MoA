# 📊 Rapport Comparatif : Modèle Local vs Serveur Déporté (LAN)

**Date du Benchmark** : 2026-08-24 15:53:42

## 1. Tableau Récapitulatif Global

| Métrique | Modèle Local (MacBook M-Series / Ollama) | Serveur Déporté (LAN 192.168.86.250:8000) | Modèle Local Llama 3.2 1B (Ollama) |
| :--- | :---: | :---: | :---: |
| **Modèle** | `qwen2.5:0.5b` | `qwen2.5-0.5b-instruct-q4_k_m` | `llama3.2:1b` |
| **Hôte & Endpoint** | `http://localhost:11434/v1` | `http://192.168.86.250:8000/v1` | `http://localhost:11434/v1` |
| **Débit Moyen (Tokens/sec)** | **223.5 tok/s** | **11.6 tok/s** | **134.8 tok/s** |
| **Time-to-First-Token (TTFT)** | 176.6 ms | 2149.8 ms | 501.4 ms |
| **Latence Totale Moyenne** | 1.93 s | 17.44 s | 4.06 s |
| **Score Qualité Composite** | **67.0 / 100** | **15.0 / 100** | **55.2 / 100** |
| **Total Tokens Générés** | 2141 | 1579 | 2678 |

## 2. Analyse Détaillée par Tâche

### 🎯 Tâche : Mathématique & Probabilités

> **Prompt testé :** *"Résous ce problème : Un système de vote distribué comporte 5 nœuds indépendants. Chaque nœud a une probabilité p = 0.8 de voter correctement. Quelle est la probabilité exacte qu'une majorité stricte (au moins 3 nœuds) vote correctement ? Donne les calculs étape par étape et la valeur décimale finale exacte."*

| Cible | TTFT (ms) | Durée (s) | Débit (tok/s) | Score Qualité | Observations Clés |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Modèle Local (MacBook M-Series / Ollama)** | 612.0 ms | 2.63 s | 186.3 | **55/100** | ❌ Résultat numérique erroné ou manquant <br> ✅ Mention explicite de la loi binomiale <br> ✅ Démonstration détaillée étape par étape |
| **Serveur Déporté (LAN 192.168.86.250:8000)** | 3186.9 ms | 46.64 s | 16.5 | **30/100** | ❌ Résultat numérique erroné ou manquant <br> ✅ Démonstration détaillée étape par étape |
| **Modèle Local Llama 3.2 1B (Ollama)** | 2125.8 ms | 7.28 s | 105.4 | **30/100** | ❌ Résultat numérique erroné ou manquant <br> ✅ Démonstration détaillée étape par étape |

### 🎯 Tâche : Architecture Code Python

> **Prompt testé :** *"Écris une fonction Python asynchrone 'async def fetch_all(urls: list[str], max_concurrent: int = 3)' qui utilise asyncio.Semaphore pour limiter la concurrence, gère les exceptions avec 2 retries, et retourne un dictionnaire {url: result_or_error}."*

| Cible | TTFT (ms) | Durée (s) | Débit (tok/s) | Score Qualité | Observations Clés |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Modèle Local (MacBook M-Series / Ollama)** | 63.8 ms | 3.20 s | 239.9 | **100/100** | ✅ Signature de fonction correcte <br> ✅ Utilisation d'asyncio.Semaphore pour limiter la concurrence <br> ✅ Mécanisme de retry présent <br> ✅ Structure de retour sous forme de dictionnaire {url: ...} <br> ✅ Bloc de code propre et formaté |
| **Serveur Déporté (LAN 192.168.86.250:8000)** | 1644.6 ms | 2.29 s | 7.8 | **0/100** |  |
| **Modèle Local Llama 3.2 1B (Ollama)** | 90.4 ms | 5.11 s | 148.4 | **75/100** | ✅ Signature de fonction correcte <br> ✅ Utilisation d'asyncio.Semaphore pour limiter la concurrence <br> ✅ Structure de retour sous forme de dictionnaire {url: ...} <br> ✅ Bloc de code propre et formaté |

### 🎯 Tâche : Suivi d'Instructions & JSON Strict

> **Prompt testé :** *"Extrais les entités de ce texte sous format JSON strict avec les clés 'serveur', 'ip', 'port', 'statut', 'capacites' (liste) :
"Le serveur de calcul IA hébergé sur 192.168.86.250 écoute sur le port 8000. Il est actuellement actif et fournit des capacités d'inférence LLM, d'analyse et de streaming.""*

| Cible | TTFT (ms) | Durée (s) | Débit (tok/s) | Score Qualité | Observations Clés |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Modèle Local (MacBook M-Series / Ollama)** | 70.8 ms | 0.65 s | 220.1 | **100/100** | ✅ JSON 100% valide et parsable <br> ✅ Clés conformes (5/5) <br> ✅ Valeurs extraites exactes |
| **Serveur Déporté (LAN 192.168.86.250:8000)** | 2527.7 ms | 3.03 s | 4.6 | **15/100** | ❌ JSON invalide (Expecting value: line 1 column 1 (char 0)) |
| **Modèle Local Llama 3.2 1B (Ollama)** | 97.7 ms | 0.56 s | 126.0 | **66/100** | ✅ JSON 100% valide et parsable <br> ✅ Clés conformes (2/5) |

### 🎯 Tâche : Raisonnement Épistémique & Conceptuel

> **Prompt testé :** *"Explique la différence fondamentale entre P(Preuve | Innocent) et P(Innocent | Preuve) dans le sophisme du procureur (Prosecutor's Fallacy). Donne un exemple numérique simple montrant comment confondre les deux conduit à une erreur judiciaire grave."*

| Cible | TTFT (ms) | Durée (s) | Débit (tok/s) | Score Qualité | Observations Clés |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Modèle Local (MacBook M-Series / Ollama)** | 61.3 ms | 1.44 s | 237.2 | **15/100** | ✅ Explication approfondie et structurée |
| **Serveur Déporté (LAN 192.168.86.250:8000)** | 1957.8 ms | 33.40 s | 23.0 | **15/100** | ✅ Explication approfondie et structurée |
| **Modèle Local Llama 3.2 1B (Ollama)** | 95.4 ms | 4.39 s | 147.8 | **40/100** | ✅ Exemple numérique illustratif présent <br> ✅ Explication approfondie et structurée |

### 🎯 Tâche : Synthèse & Maîtrise de la Langue Française

> **Prompt testé :** *"Rédige une synthèse en 3 points distincts sur les compromis entre l'inférence LLM locale sur machine de travail et l'inférence déportée sur un serveur local dédié (Edge Server)."*

| Cible | TTFT (ms) | Durée (s) | Débit (tok/s) | Score Qualité | Observations Clés |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Modèle Local (MacBook M-Series / Ollama)** | 74.9 ms | 1.71 s | 233.8 | **65/100** | ✅ Structure en 3 points distincts respectée <br> ✅ Pertinence thématique (1 notions clés identifiées) <br> ✅ Richesse et clarté du vocabulaire français |
| **Serveur Déporté (LAN 192.168.86.250:8000)** | 1432.1 ms | 1.82 s | 6.0 | **15/100** | ⚠️ Structure en points partielle <br> ✅ Pertinence thématique (0 notions clés identifiées) |
| **Modèle Local Llama 3.2 1B (Ollama)** | 97.7 ms | 2.95 s | 146.3 | **65/100** | ⚠️ Structure en points partielle <br> ✅ Pertinence thématique (3 notions clés identifiées) <br> ✅ Richesse et clarté du vocabulaire français |

## 3. Visualisation Comparative (Mermaid)

```mermaid
gantt
    title Comparaison Débit de Génération (Tokens/sec)
    dateFormat X
    axisFormat %s tok/s
    section Modèle Local (MacBook M-Series / Ollama)
    qwen2.5:0.5b (223.5 tps) : 0, 223
    section Serveur Déporté (LAN 192.168.86.250:8000)
    qwen2.5-0.5b-instruct-q4_k_m (11.6 tps) : 0, 11
    section Modèle Local Llama 3.2 1B (Ollama)
    llama3.2:1b (134.8 tps) : 0, 134
```

## 4. Conclusions & Recommandations Architecturales

- **Vitesse & Débit d'inférence** : `Modèle Local (MacBook M-Series / Ollama)` est le plus rapide avec **223.5 tok/s** (facteur x19.27 par rapport à `Serveur Déporté (LAN 192.168.86.250:8000)`).
- **Réactivité Initiale (TTFT)** : `Modèle Local (MacBook M-Series / Ollama)` offre le meilleur temps de réponse initial avec **176.6 ms**.
- **Précision & Qualité** : Les scores de qualité démontrent la cohérence entre les moteurs d'inférence sur architecture Qwen 2.5.

