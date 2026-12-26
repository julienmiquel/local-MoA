# 🍎 Kit d'Exécution Multi-Instances : Mac M1 Max 64 Go & Mac 48 Go

Ce kit autonome (`Python 3.9+` standard library uniquement, zéro dépendance `pip`) prépare et exécute exactement le même protocole de benchmark sur vos deux Macs Apple Silicon afin de mesurer :
1. **Décodage borné par la bande passante mémoire (`tg128`)** : bus 512-bit LPDDR5 du **M1 Max 64 Go (~400 Go/s théoriques)** face au **Mac 48 Go (~273 Go/s théoriques sur M4 Pro)** ;
2. **Prefill borné par le calcul GPU/SME (`pp512` → `pp2048`)** et gain réel du décodage spéculatif **`draft-mtp`** embarqué avec Gemma 4 (`E4B` et `26B-A4B`) ;
3. **Les 4 Paliers de Co-Résidence Simultanée en VRAM Metal (`-ngl 99 -ctk q8_0 -ctv q8_0`)** :
   - **Palier 1 (~21 Gio)** : `gemma4:26b` + `exaone3.5:7.8b` *(passe sur 48 Go & 64 Go)*
   - **Palier 2 (~29 Gio)** : `gemma4:26b` + `exaone3.5:7.8b` + `mistral-nemo:12b` *(optimum 48 Go)*
   - **Palier 3 (~39 Gio — Frontière 48 Go / 64 Go)** : **Dual-MoE co-résident** `gemma4:26b` + `qwen3.6:35b-a3b` simultanés
   - **Palier 4 (~50 Gio — Exclusivité 64 Go)** : **Pack A complet** (`gemma4:26b` + `qwen3.6:35b-a3b` + `mistral-nemo:12b` + `exaone3.5:7.8b` simultanés à `0 ms` de rechargement).

---

## 1. Déploiement Rapide sur les Deux Macs

Copiez l'archive `mac_benchmark_bundle.tar.gz` (ou le dossier `instances_bench/`) sur chaque Mac :

```bash
mkdir -p ~/bench_local_llm && tar -xzf mac_benchmark_bundle.tar.gz -C ~/bench_local_llm
cd ~/bench_local_llm/instances_bench
chmod +x prepare_mac_instance.sh run_instance_benchmark.py compare_instances.py
```

---

## 2. Commandes sur l'Instance 1 — **Mac M1 Max 64 Go**

```bash
# 1. Préparation : vérifie llama.cpp (Homebrew), débloque le working set Metal à 54 Gio
#    (garde 10 Gio pour macOS) et télécharge le socle commun (+ optionnellement --with-80b pour Qwen3-Coder-Next Q4_K_M)
./prepare_mac_instance.sh --profile m1max-64gb --tune-metal

# (Optionnel : ajouter Qwen3-Coder-Next 80B-A3B Q4_K_M 45.2 Gio si >= 105 Gio disque libre)
# ./prepare_mac_instance.sh --profile m1max-64gb --tune-metal --with-80b

# 2. Exécution complète sous caffeinate (empêche toute baisse de QoS Darwin / mise en veille)
caffeinate -dimsu python3 run_instance_benchmark.py --profile m1max-64gb
```
Sortie générée : `output_instances/latest_m1max-64gb.json` (+ rapport horodaté `report_m1max-64gb_*.md`).

---

## 3. Commandes sur l'Instance 2 — **Mac 48 Go**

> Sur le Mac 48 Go, si vos modèles GGUF existent déjà dans `~/PRIVATE/local-llm/models/gguf`, le runner les détecte automatiquement sans les re-télécharger !

```bash
# 1. Préparation : configure le working set Metal à 40 Gio (garde 8 Gio pour macOS)
#    et complète les modèles manquants du socle commun
./prepare_mac_instance.sh --profile mac-48gb --tune-metal

# (Si vous avez peu d'espace disque libre sur le Mac 48 Go, vérifiez d'abord sans télécharger :)
# ./prepare_mac_instance.sh --profile mac-48gb --check-only

# 2. Exécution complète (ajoutez --extra-models-dir si vos GGUF sont dans un dossier dédié)
caffeinate -dimsu python3 run_instance_benchmark.py \
  --profile mac-48gb \
  --extra-models-dir "$HOME/PRIVATE/local-llm/models/gguf"
```
Sortie générée : `output_instances/latest_mac-48gb.json` (+ rapport horodaté `report_mac-48gb_*.md`).

---

## 4. Fusion & Rapport Comparatif Final des Instances

Rassemblez les fichiers `latest_m1max-64gb.json` et `latest_mac-48gb.json` sur l'une des machines puis lancez :

```bash
python3 compare_instances.py \
  output_instances/latest_m1max-64gb.json \
  output_instances/latest_mac-48gb.json \
  --out output_instances/comparatif_m1max64_vs_mac48.md
```
