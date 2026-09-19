# 📋 Feuille de Route & Tâches (TODO) : Qwen 3.8 27B

Ce document répertorie les tâches et étapes pour le téléchargement, l'évaluation et l'intégration du nouveau modèle **Qwen 3.8 (27B Q4_K_M)** d'Alibaba sur machine Apple Silicon M4 Pro.

---

## 📌 Statut Général du Projet Qwen 3.8

| Étape | Statut | Cible | Durée Estimée | Livrable |
| :--- | :---: | :---: | :---: | :--- |
| **Phase 1 : Outillage & Scripts** | ✅ **Terminé** | Codebase local | - | Scripts `download_qwen3_8.py` & `run_benchmark_qwen3_8.py` |
| **Phase 2 : Téléchargement Ollama** | ⏳ **En attente** | `qwen3.8:27b-q4_K_M` | ~5-15 min (selon réseau) | Modèle Ollama (16.5 Go VRAM) |
| **Phase 3 : Test 50 Prompts** | ⏳ **En attente (plus tard)** | AlpacaEval (50) | ~20-30 min | `output/rapport_benchmark_qwen3_8_27b_50.md` |
| **Phase 4 : Test 808 Prompts** | ⏳ **En attente (encore plus tard)** | AlpacaEval (808) | ~5-7 h (en tâche de fond) | `output/rapport_benchmark_qwen3_8_27b_808.md` |
| **Phase 5 : Intégration Matrice & MoA**| ⏳ **À planifier** | Rapports de synthèse | ~15 min | `output/rapport_matrice_globale_comparative_toutes_architectures.md` |

---

## 🛠️ Détail des Phases & Tâches

### ✅ Phase 1 : Outillage et Scripts de Préparation
- [x] Créer le script de téléchargement et de validation : [`download_qwen3_8.py`](file:///Users/julienmiquel/PRIVATE/local-llm/download_qwen3_8.py)
  - Téléchargement automatisé via l'API / CLI Ollama (`qwen3.8:27b-q4_K_M`).
  - Enregistrement automatique dans [`local_llm_adk/configs/ollama_models_registry.json`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/ollama_models_registry.json).
  - Test de fumée (Smoke Test) Metal GPU avec mesure de débit et latence.
- [x] Créer le runner de benchmark universel : [`run_benchmark_qwen3_8.py`](file:///Users/julienmiquel/PRIVATE/local-llm/run_benchmark_qwen3_8.py)
  - Support paramétrable pour 50 et 808 prompts (`--prompts 50` / `--prompts 808`).
  - Tolérance aux pannes et reprise sur incident (checkpoint JSON après chaque prompt).
  - Prise en charge native du mode réflexion (`thinking`) et de la réponse (`content`).
  - Évaluation stricte de la qualité par `gemini-3.6-flash` (Vertex AI Global via ADC).
  - Génération automatique des traces détaillées dans `output/traces/`.
  - Production du rapport Markdown complet et réindexation automatique via [`build_rapport_index.py`](file:///Users/julienmiquel/PRIVATE/local-llm/build_rapport_index.py).
- [x] Créer le script d'orchestration rapide : [`scripts/prepare_and_benchmark_qwen3_8.sh`](file:///Users/julienmiquel/PRIVATE/local-llm/scripts/prepare_and_benchmark_qwen3_8.sh)
- [x] Valider les structures en mode `--dry-run` pour 50 et 808 prompts.
- [x] Adapter [`build_rapport_index.py`](file:///Users/julienmiquel/PRIVATE/local-llm/build_rapport_index.py) pour exclure `todo.md` de l'index des rapports.

---

### ⏳ Phase 2 : Téléchargement du Modèle (Pour plus tard)
- [ ] Lancer le téléchargement de `qwen3.8:27b-q4_K_M` via Ollama :
  ```bash
  .venv/bin/python download_qwen3_8.py
  # Ou via le script shell :
  ./scripts/prepare_and_benchmark_qwen3_8.sh download
  ```
- [ ] Confirmer que le smoke test d'inférence s'exécute sans erreur sur Metal GPU.
- [ ] Vérifier la bonne inscription dans `ollama_models_registry.json`.

---

### ⏳ Phase 3 : Benchmark Intermédiaire sur 50 Prompts (Pour plus tard)
- [ ] Lancer l'évaluation sur l'échantillon standard de 50 prompts AlpacaEval :
  ```bash
  .venv/bin/python run_benchmark_qwen3_8.py --prompts 50
  # Ou via le script shell :
  ./scripts/prepare_and_benchmark_qwen3_8.sh test50
  ```
- [ ] Vérifier la génération des traces dans `output/traces/trace_qwen38_27b_*.json`.
- [ ] Consulter le rapport de synthèse généré : `output/rapport_benchmark_qwen3_8_27b_50.md`.
- [ ] Comparer le score et le débit (tokens/s) face à `qwen3.6:35b` (score précédent : 68.62/100, 41.5 tok/s).

---

### ⏳ Phase 4 : Benchmark Complet sur 808 Prompts (Encore plus tard)
- [ ] Lancer l'évaluation exhaustive sur l'ensemble du dataset officiel (808 prompts) :
  ```bash
  .venv/bin/python run_benchmark_qwen3_8.py --prompts 808
  # Ou via le script shell :
  ./scripts/prepare_and_benchmark_qwen3_8.sh test808
  ```
  *(Note : Le script est résilient. En cas d'interruption, relancer la commande reprend exactement là où elle s'était arrêtée).*
- [ ] Vérifier la génération du rapport complet : `output/rapport_benchmark_qwen3_8_27b_808.md`.
- [ ] Confirmer que le rapport est bien réindexé dans `_rapport_index.md` et `output/_rapport_index.md`.

---

### ⏳ Phase 5 : Intégration dans la Matrice Globale & Architectures MoA
- [ ] Mettre à jour `output/rapport_matrice_globale_comparative_toutes_architectures.md` avec la ligne Qwen 3.8.
- [ ] Évaluer l'opportunité d'intégrer Qwen 3.8 comme observateur ou critique souverain dans les topologies Co-Scientist (ex. Topo 10 Omni-Sovereign).

---

## 🚀 Aide-Mémoire des Commandes Disponibles

```bash
# Menu interactif
./scripts/prepare_and_benchmark_qwen3_8.sh

# Téléchargement seul (+ smoke test)
.venv/bin/python download_qwen3_8.py

# Test 50 prompts
.venv/bin/python run_benchmark_qwen3_8.py --prompts 50

# Test 808 prompts complet
.venv/bin/python run_benchmark_qwen3_8.py --prompts 808

# Test en tâche de fond pour les 808 prompts
nohup .venv/bin/python run_benchmark_qwen3_8.py --prompts 808 > work/benchmark_qwen3_8_808.log 2>&1 &
```
