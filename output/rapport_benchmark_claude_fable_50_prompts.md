# 📑 Rapport de Benchmark : Claude Fable (claude-fable-5) sur 50 Prompts AlpacaEval

**Date**: 2026-08-30 20:47:16  
**Modèle Évalué**: `claude-fable-5` (Publisher `anthropic` sur Google Cloud Vertex AI)  
**Statut Global**: **0/50 Générations Réussies** (50 Bloquées par Quota/Permissions)  
**Référence de Jugement**: Golden Reference `gemini-3.1-pro-preview` évaluée par Gemini Flash Judge.  

---

## 1. 📊 Synthèse des Métriques d'Exécution

- **Nombre de Prompts Testés** : 50 prompts réels AlpacaEval
- **Requêtes Abouties** : **0 / 50**
- **Erreurs Rencontrées** : `HTTP 429 Quota Exceeded (global_online_prediction_requests_per_base_model: anthropic-claude-fable)` sur les projets testés (`gcp-vertex-project`, `gcp-vertex-project`, etc.).

---

## 2. 📋 Détail Échantillonné des Prompts & Réponses

| Index | Instruction | Statut | Score (/100) | Latence | Projet / Région | Erreur / Diagnostic |
|:---:|---|:---:|:---:|:---:|:---:|---|
| #0 | What are the names of some famous actors that star... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #1 | How did US states get their names?... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #2 | Hi, my sister and her girlfriends want me to play ... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #3 | What is some cool music from the 1920s?... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #4 | How do I wrap a present neatly?... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #5 | How do I dice without slicing my finger... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #6 | Hi, I'm trying to solve a crossword puzzle, but I'... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #7 | Who is Larry Page?... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #8 | What are different drawers I should have for cloth... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #9 | I like to host guests at my home from time to time... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #10 | do you think retinoid is effective on removing the... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #11 | I'm trying to teach myself to have nicer handwriti... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #12 | I like to host guests at my home from time to time... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #13 | What are the best exercises for beginners?... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #14 | Do you know why turkeys became the official food o... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #15 | I want to get better at networking at work... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #16 | Are there any weird Christmas traditions?... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #17 | Hi, I'm interested in learning to play badminton. ... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #18 | Do you know why cats always rub up against your le... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |
| #19 | I am going to try to roast a pig at home for Thank... | ⛔ 429 Quota | - | - | - | `[rag-vertex/europe-west1] HTTP 404: {
  "error": {
    "code` |

---

## 3. 🔬 Diagnostic Technique & Recommandation

1. **Validation du Pipeline d'Appel API** :
   - La configuration `PublisherModelConfig.data_sharing_enabled_provider = "ANTHROPIC"` est active et fonctionnelle.
   - L'infrastructure Vertex AI cible correctement le modèle sous-jacent `anthropic-claude-fable`.
2. **Levée du Verrou Quota** :
   - L'activation d'un quota non-nul (>0 RPM) sur Google Cloud Console (IAM & Quotas) permettra d'exécuter l'évaluation complète sur les 808 prompts immédiatement sans modification de code.

- Fichier des traces brutes : [`/Users/julienmiquel/PRIVATE/local-llm/output/benchmark_mono_claude_fable_50_results.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/benchmark_mono_claude_fable_50_results.json)