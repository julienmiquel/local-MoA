# 🔬 Guide de Sélection & Benchmark : Les 10 Meilleurs Petits Modèles Open Source (SLM) Locaux

> **Date de publication** : 2026-09-26  
> **Auteur** : Antigravity Local LLM Research  
> **Catégorie** : ⚙️ Faisabilité & Benchmarks Modèles  
> **Périmètre** : Modèles SLM (*Small Language Models*) ≤ 8B paramètres, optimisés pour l'exécution locale (CPU, Apple Silicon Metal MPS, GPU grand public).

---

## 🧭 Introduction : La Révolution des SLM (*Small Language Models*)

Ces derniers mois ont marqué un tournant fondamental dans l'écosystème de l'intelligence artificielle open source. Grâce à trois innovations majeures :
1. **La distillation de connaissances** à partir de modèles géants de frontière (DeepSeek-R1, Gemini, Llama 405B),
2. **Le filtrage synthétique extrême des données d'entraînement** (ex: *Textbooks*, *Cosmopedia v2*, *FineWeb-Edu*),
3. **Le raisonnement délibératif par chaîne de pensée native** (`<think> ... </think>`),

des modèles compacts de **0.5B à 7B paramètres** rivalisent aujourd'hui avec les modèles de 70B de l'année précédente, tout en consommant entre **400 Mo et 5 Go de mémoire RAM**.

---

## 🏆 Le Top 10 des Petits Modèles Open Source à Tester

| N° | Modèle | Paramètres | Empreinte RAM (Q4) | Licence | Spécialité Clé |
|:--:|---|:---:|:---:|:---:|---|
| 1 | **DeepSeek-R1-Distill-Qwen-1.5B** | `1.5B` | `~1.1 Go` | MIT | Raisonnement délibératif `<think>`, Logique formelle |
| 2 | **Qwen 2.5 3B Instruct** | `3.1B` | `~1.9 Go` | Apache 2.0 | Champion généraliste, 128k contexte, Multilingue |
| 3 | **Qwen 2.5-Coder 1.5B / 3B Instruct** | `1.5B / 3B` | `~1.0 à 1.9 Go` | Apache 2.0 | Copilot local, Complétion FIM, Débogage |
| 4 | **Llama 3.2 3B Instruct (ou 1B)** | `3.2B` | `~2.0 Go` | Llama 3.2 Comm. | Suivi strict d'instructions, Résumé, On-Device |
| 5 | **Phi-3.5-mini-instruct (3.8B)** | `3.8B` | `~2.3 Go` | MIT | Raisonnement mathématique dense, 128k contexte |
| 6 | **SmolLM2 1.7B Instruct** | `1.7B` | `~1.8 Go` | Apache 2.0 | Débit extrême, Concision, Données ultra-propres |
| 7 | **Gemma 2 2B Instruct** | `2.6B` | `~1.6 Go` | Gemma Terms | Distillation de pointe, Qualité rédactionnelle |
| 8 | **Qwen 2.5 0.5B Instruct** | `0.49B` | `~397 Mo` | Apache 2.0 | Ultra-léger, Démarrage instantané, Routage sémantique |
| 9 | **IBM Granite 3.1 2B Instruct** | `2.5B` | `~1.5 Go` | Apache 2.0 | Entreprise, Tool Calling, Données tabulaires & RAG |
| 10 | **DeepSeek-R1-Distill-Qwen-7B** | `7.6B` | `~4.7 Go` | MIT | Raisonnement complexe de frontière, Rival d'o1-mini |

---

## 🔍 Fiches Détaillées : Pourquoi sont-ils Pertinents et Pour Faire Quoi ?

### 1. 🧠 DeepSeek-R1-Distill-Qwen-1.5B
* **Créateur** : DeepSeek | **Paramètres** : 1.78B | **Licence** : MIT (entièrement permissive).
* **Empreinte VRAM** : ~1.1 Go en Q4_K_M (tourne sur n'importe quel smartphone, Raspberry Pi ou laptop).
* **Pourquoi il est pertinent** :
  - Premier modèle sub-2B doté de la capacité de réflexion native (`<think> ... </think>`).
  - Distillé directement à partir des trajectoires de raisonnement du titan DeepSeek-R1 (671B MoE).
  - Isole les lemmes intermédiaires, explore différentes hypothèses et corrige ses propres erreurs avant d'émettre sa conclusion.
* **Pour faire quoi ?** :
  - Résolution d'énigmes logiques et de petits problèmes mathématiques.
  - Rôle de **juge/critique intermédiaire** dans un pipeline multi-agents : vérifier la cohérence d'une proposition sans mobiliser un GPU lourd.
  - Décomposition séquentielle de problèmes complexes.

---

### 2. ⚡ Qwen 2.5 3B Instruct
* **Créateur** : Alibaba Cloud | **Paramètres** : 3.09B | **Licence** : Apache 2.0.
* **Empreinte VRAM** : ~1.9 Go en Q4_K_M.
* **Pourquoi il est pertinent** :
  - C'est le **champion généraliste incontesté** du segment 3B.
  - Pré-entraîné sur plus de 18 000 milliards de tokens (18T).
  - Supporte nativement une fenêtre de contexte allant jusqu'à **128k tokens**.
  - Remarquable compréhension du français et respect quasi-parfait des sorties JSON structurées.
* **Pour faire quoi ?** :
  - Cerveau principal pour un chatbot d'assistance bureautique ou personnel 100% local.
  - RAG local (Retrieval-Augmented Generation) sur vos documents PDF / Markdown.
  - Extraction de données d'entités structurées (NER, JSON strict).

---

### 3. 💻 Qwen 2.5-Coder 1.5B / 3B Instruct
* **Créateur** : Alibaba Cloud | **Paramètres** : 1.54B ou 3.09B | **Licence** : Apache 2.0.
* **Empreinte VRAM** : ~1.0 Go (1.5B) ou ~1.9 Go (3B).
* **Pourquoi il est pertinent** :
  - Modèle entièrement dédié et spécialisé dans la programmation, entraîné sur 5.5T tokens de code.
  - Supporte le *Fill-in-the-Middle* (FIM) pour compléter le code à l'intérieur d'un fichier existant.
  - Bat largement les anciens modèles de code 7B (comme CodeLlama 7B) tout en étant 4 fois plus léger et 3 fois plus rapide.
* **Pour faire quoi ?** :
  - **Copilot local et confidentiel** dans VSCode via l'extension *Continue.dev*.
  - Autocomplétion de code en temps réel (latence < 100 ms).
  - Écriture de tests unitaires (pytest, jest) et refactoring de fonctions.

---

### 4. 🦙 Llama 3.2 3B Instruct (ou version 1B)
* **Créateur** : Meta AI | **Paramètres** : 3.21B (et 1.23B) | **Licence** : Llama 3.2 Community License.
* **Empreinte VRAM** : ~2.0 Go (3B) ou ~1.3 Go (1B).
* **Pourquoi il est pertinent** :
  - Spécialement calibré par Meta pour l'exécution *on-device* (processeurs ARM, Qualcomm Snapdragon, Apple Silicon).
  - Utilise l'architecture *Grouped-Query Attention* (GQA) pour un décodage très économe en bande passante mémoire.
  - Excellence reconnue dans la fidélité au prompt système (*system prompt adherence*) et la synthèse d'instructions complexes.
* **Pour faire quoi ?** :
  - Résumé de textes longs et de réunions.
  - Reformulation, réécriture stylistique et vérification de conformité rédactionnelle.
  - Déploiement sur terminaux mobiles, tablettes et edge devices.

---

### 5. 🔬 Microsoft Phi-3.5-mini-instruct (3.8B)
* **Créateur** : Microsoft Research | **Paramètres** : 3.82B | **Licence** : MIT.
* **Empreinte VRAM** : ~2.3 Go en Q4_K_M.
* **Pourquoi il est pertinent** :
  - Fruit de la méthodologie révolutionnaire *"Textbooks Are All You Need"*, privilégiant la qualité synthétique des données au volume brut.
  - Fenêtre de contexte de **128k tokens** avec maintien impressionnant de la mémoire contextuelle (test de l'aiguille dans une botte de foin).
  - Capacités de raisonnement logique et scientifique très au-dessus de sa catégorie de poids.
* **Pour faire quoi ?** :
  - Analyse approfondie de documents techniques, académiques et juridiques denses.
  - Raisonnement en plusieurs étapes et déductions logiques.
  - Assistants conversationnels nécessitant une grande rigueur intellectuelle.

---

### 6. 🚀 SmolLM2 1.7B Instruct
* **Créateur** : Hugging Face | **Paramètres** : 1.71B (variantes 360M et 135M) | **Licence** : Apache 2.0.
* **Empreinte VRAM** : ~1.8 Go.
* **Pourquoi il est pertinent** :
  - Entraîné sur des corpus entièrement ouverts et audités (*Cosmopedia v2*, *FineWeb-Edu*, *UltraFeedback*).
  - Modèle extrêmement "propre", sobre, direct et évitant le verbiage superflu.
  - Débit exceptionnel (> 90 à 120 tokens/seconde sur machine Apple Silicon standard).
* **Pour faire quoi ?** :
  - Micro-agents ultra-légers dans des architectures multi-agents distribuées.
  - Exécution directe dans le navigateur web via WebAssembly / ONNX (*Transformers.js*).
  - Tâches de reformulation rapide, classification d'intentions et formatage d'APIs.

---

### 7. 💎 Gemma 2 2B Instruct
* **Créateur** : Google DeepMind | **Paramètres** : 2.61B | **Licence** : Gemma Terms of Use.
* **Empreinte VRAM** : ~1.6 Go en Q4_K_M.
* **Pourquoi il est pertinent** :
  - Construit avec la technologie de distillation avancée de Google à partir de modèles géants (27B).
  - Utilise l'attention par fenêtre glissante (*sliding window attention*) et le *logit soft-capping* pour éviter l'explosion des poids.
  - Excellente qualité d'écriture littéraire et nuance lexicale remarquable pour un modèle de 2.6 milliards de paramètres.
* **Pour faire quoi ?** :
  - Rédaction et correction de courriers, articles et présentations.
  - Vulgarisation pédagogique et explication de concepts abstraits.
  - Support utilisateur poli, mesuré et fluide.

---

### 8. ⚡ Qwen 2.5 0.5B Instruct
* **Créateur** : Alibaba Cloud | **Paramètres** : 0.49B | **Licence** : Apache 2.0.
* **Empreinte VRAM** : **397 Mo** (tient dans n'importe quel micro-service ou conteneur Docker minimal).
* **Pourquoi il est pertinent** :
  - Le champion absolu de la catégorie "Nano" (< 500 Mo).
  - Débit record (> 150 à 250 tokens/seconde sur CPU / Metal MPS).
  - Temps de chargement en mémoire quasi nul (inférieur à 50 millisecondes).
* **Pour faire quoi ?** :
  - **Routeur sémantique d'entrée** : analyser la question de l'utilisateur pour déterminer quel outil, agent ou grand modèle doit être activé.
  - Pré-filtrage de requêtes, détection de langue et vérification de sécurité (anti-jailbreak).
  - Extraction rapide de mots-clés ou étiquetage de données à très grande échelle.

---

### 9. 🏛️ IBM Granite 3.1 2B Instruct
* **Créateur** : IBM Research | **Paramètres** : 2.5B | **Licence** : Apache 2.0.
* **Empreinte VRAM** : ~1.5 Go en Q4_K_M.
* **Pourquoi il est pertinent** :
  - Conçu spécifiquement pour les cas d'usage d'entreprise avec une transparence totale sur les données d'entraînement.
  - Fortes compétences natives pour l'appel de fonctions (*Tool Calling / Function Calling*).
  - Haut niveau de garde-fous éthiques et résistance aux injections de prompt.
* **Pour faire quoi ?** :
  - RAG d'entreprise sécurisé sur bases de connaissances internes.
  - Automatisation de processus métier avec déclenchement d'APIs et de webhooks.
  - Interrogation de données tabulaires et génération de requêtes SQL simples.

---

### 10. 🎯 DeepSeek-R1-Distill-Qwen-7B (ou Llama-8B)
* **Créateur** : DeepSeek | **Paramètres** : 7.61B | **Licence** : MIT.
* **Empreinte VRAM** : ~4.7 Go en Q4_K_M (compatible avec tout GPU 8 Go ou Mac 16 Go).
* **Pourquoi il est pertinent** :
  - La référence absolue du raisonnement profond local à l'échelle grand public.
  - Bat ou égale OpenAI o1-mini sur MATH-500 (score > 92%) et AIME 2024.
  - Chaîne de pensée auto-corrective extrêmement rigoureuse.
* **Pour faire quoi ?** :
  - Audit d'architecture logicielle, débogage de bugs algorithmiques subtils.
  - Démonstrations mathématiques et scientifiques avancées.
  - Nœud "Super-Juge" ou arbitre final pour valider les sorties d'essaims de petits modèles.

---

## 📊 Matrice Décisionnelle de Sélection

| Cas d'Usage Principal | Modèle Recommandé | Modèle Alternatif | Vitesse Attendue |
|---|---|---|:---:|
| 🧠 **Raisonnement logique & Algorithmes** | `deepseek-r1:1.5b` | `deepseek-r1:7b` | Élevée (120 TPS) |
| 🌐 **Chatbot polyvalent & RAG local** | `qwen2.5:3b` | `llama3.2:3b` | Très élevée (100 TPS) |
| 💻 **Copilot de code & Autocomplétion** | `qwen2.5-coder:1.5b` | `qwen2.5-coder:3b` | Fulgurante (130 TPS) |
| 📝 **Suivi strict de format & Résumé** | `llama3.2:3b` | `smollm2:1.7b` | Très élevée (110 TPS) |
| ⚡ **Aiguillage / Routeur sémantique** | `qwen2.5:0.5b` | `smollm2:1.7b` | Instantanée (>200 TPS) |
| 🛡️ **Tool calling & Données d'entreprise** | `granite3.1-dense:2b` | `qwen2.5:3b` | Très élevée (90 TPS) |
| 📚 **Analyse de documents longs (128k)** | `phi3.5:mini` | `qwen2.5:3b` | Élevée (80 TPS) |
| ✍️ **Rédaction soignée & Pédagogie** | `gemma2:2b` | `llama3.2:3b` | Élevée (90 TPS) |

---

## 🛠️ Guide Pratique : Comment les Tester Immédiatement ?

Tous ces modèles sont téléchargeables et exécutables en une ligne de commande via **Ollama** ou **llama.cpp** :

```bash
# 1. Raisonnement pas-à-pas délibératif (1.1 Go)
ollama run deepseek-r1:1.5b

# 2. Champion généraliste 3B (1.9 Go)
ollama run qwen2.5:3b

# 3. Spécialiste du code & copilot local (1.0 Go)
ollama run qwen2.5-coder:1.5b

# 4. Suivi d'instructions Meta (2.0 Go)
ollama run llama3.2:3b

# 5. Raisonnement dense Microsoft (2.3 Go)
ollama run phi3.5:mini

# 6. Concision Hugging Face (1.8 Go)
ollama run smollm2:1.7b

# 7. Distillation Google (1.6 Go)
ollama run gemma2:2b

# 8. Routeur ultra-léger sub-1B (397 Mo)
ollama run qwen2.5:0.5b

# 9. Entreprise & Tool Calling IBM (1.5 Go)
ollama run granite3-dense:2b

# 10. Flagship de raisonnement lourd (4.7 Go)
ollama run deepseek-r1:7b
```

---

## 💡 Approche Recommandée : L'Essaim Multi-Agents (MoA)

Plutôt que de choisir un unique modèle, la meilleure stratégie consiste à créer un **essaim collaboratif local** :
- **Étage 1 (Aiguillage)** : `qwen2.5:0.5b` analyse la demande en 20 ms et choisit la route.
- **Étage 2 (Exécution parallèle)** : 
  - Code ? $\rightarrow$ `qwen2.5-coder:1.5b`
  - Fait / RAG ? $\rightarrow$ `qwen2.5:3b`
  - Raisonnement ? $\rightarrow$ `deepseek-r1:1.5b`
- **Étage 3 (Arbitrage / Synthèse)** : `llama3.2:3b` reformule et garantit le respect strict des contraintes utilisateur.

L'ensemble de ce pipeline consomme **moins de 5 Go de VRAM cumulée**, tourne à pleine vitesse sur un ordinateur portable, et égale ou surpasse un modèle unique de 70 milliards de paramètres.
