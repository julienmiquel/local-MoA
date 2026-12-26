#!/usr/bin/env bash
# ==============================================================================
# Préparation d'instance macOS Apple Silicon pour le Benchmark Multi-Instances
# Cibles :
#   - Mac M1 Max 64 Go  (--profile m1max-64gb ou auto)
#   - Mac 48 Go         (--profile mac-48gb   ou auto)
#
# Usage :
#   ./prepare_mac_instance.sh                     # Auto-détection + pull du socle commun (Gemma4 26B, Qwen3.6 35B, Nemo 12B, Exaone 7.8B, Gemma4 E4B)
#   ./prepare_mac_instance.sh --with-80b          # Ajoute Qwen3-Coder-Next 80B (Q4_K_M sur 64 Go, UD-IQ3_XXS sur 48 Go)
#   ./prepare_mac_instance.sh --tune-metal        # Applique le plafond Metal recommandé via sudo sysctl iogpu.wired_limit_mb
#   ./prepare_mac_instance.sh --check-only        # Vérifie uniquement le matériel, llama.cpp, Metal et l'espace disque
# ==============================================================================

set -euo pipefail

PROFILE="auto"
WITH_80B=0
TUNE_METAL=0
CHECK_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="$2"
      shift 2
      ;;
    --with-80b)
      WITH_80B=1
      shift
      ;;
    --tune-metal)
      TUNE_METAL=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Option inconnue : $1" >&2
      exit 1
      ;;
  esac
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [[ "$OS_NAME" == "Darwin" ]]; then
  CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
  MEM_BYTES="$(sysctl -n hw.memsize)"
  MEM_GIB="$(( MEM_BYTES / 1024 / 1024 / 1024 ))"
  P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)"
  E_CORES="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)"
  WIRED_MB="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)"
  FREE_DISK_GIB="$(df -g . | awk 'NR==2 {print $4}')"
else
  CHIP="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | xargs || echo 'Linux CPU')"
  MEM_KB="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
  MEM_GIB="$(( MEM_KB / 1024 / 1024 ))"
  P_CORES="$(lscpu 2>/dev/null | awk '/^Core\(s\) per socket:/ {c=$4} /^Socket\(s\):/ {s=$2} END {if(c&&s) print c*s; else print 6}')"
  E_CORES=0
  WIRED_MB=0
  FREE_DISK_GIB="$(df -BG . | awk 'NR==2 {gsub("G","",$4); print $4}')"
fi

if [[ "$PROFILE" == "auto" ]]; then
  if [[ "$MEM_GIB" -ge 60 ]]; then
    PROFILE="m1max-64gb"
  elif [[ "$MEM_GIB" -ge 44 ]]; then
    PROFILE="mac-48gb"
  else
    PROFILE="host-${MEM_GIB}gb"
  fi
fi

echo "=================================================================="
echo "  PRÉPARATION D'INSTANCE BENCHMARK LOCAL-LLM"
echo "=================================================================="
echo "  OS / Arch         : $OS_NAME / $ARCH_NAME"
echo "  Puce détectée     : $CHIP"
echo "  RAM unifiée       : ${MEM_GIB} Gio"
echo "  Cœurs CPU         : ${P_CORES} P-cores + ${E_CORES} E-cores (threads recommandés : -t ${P_CORES})"
echo "  Profil sélectionné: ${PROFILE}"
echo "  Disque libre      : ${FREE_DISK_GIB} Gio"
if [[ "$OS_NAME" == "Darwin" ]]; then
  echo "  iogpu.wired_limit : ${WIRED_MB} Mo (0 = défaut macOS ~75%)"
fi
echo "=================================================================="

# 1. Plafond Metal working set recommandé sur macOS pour les paliers 3 & 4
if [[ "$OS_NAME" == "Darwin" ]]; then
  if [[ "$PROFILE" == "m1max-64gb" ]]; then
    REC_WIRED_MB=55296  # 54 Gio (garde 10 Gio pour macOS + WindowServer)
  elif [[ "$PROFILE" == "mac-48gb" ]]; then
    REC_WIRED_MB=40960  # 40 Gio (garde 8 Gio pour macOS)
  else
    REC_WIRED_MB=0
  fi

  if [[ "$REC_WIRED_MB" -gt 0 ]]; then
    if [[ "$TUNE_METAL" -eq 1 ]]; then
      echo "[+] Application du plafond GPU Metal : sudo sysctl iogpu.wired_limit_mb=${REC_WIRED_MB}"
      sudo sysctl -w "iogpu.wired_limit_mb=${REC_WIRED_MB}"
    elif [[ "$WIRED_MB" -eq 0 ]]; then
      echo "[i] Conseil Metal : pour autoriser la co-résidence maximale en VRAM sans swap,"
      echo "    vous pouvez exécuter : sudo sysctl -w iogpu.wired_limit_mb=${REC_WIRED_MB}"
      echo "    (ou relancer ce script avec --tune-metal)."
    fi
  fi
fi

# 2. Vérification des binaires llama-bench, llama-server et ollama
LLAMA_SERVER_BIN="$(command -v llama-server || true)"
LLAMA_BENCH_BIN="$(command -v llama-bench || true)"

for cand_dir in \
  "/opt/homebrew/bin" \
  "/usr/local/bin" \
  "$HOME/PRIVATE/local-llm/llama.cpp/build/bin" \
  "$HOME/llama.cpp/build/bin" \
  "$HOME/claude_workspace/llm-experiments/llama.cpp/build/bin"; do
  [[ -z "$LLAMA_SERVER_BIN" && -x "$cand_dir/llama-server" ]] && LLAMA_SERVER_BIN="$cand_dir/llama-server"
  [[ -z "$LLAMA_BENCH_BIN"  && -x "$cand_dir/llama-bench"  ]] && LLAMA_BENCH_BIN="$cand_dir/llama-bench"
done

if [[ -z "$LLAMA_SERVER_BIN" || -z "$LLAMA_BENCH_BIN" ]]; then
  echo "[!] llama-server ou llama-bench introuvable."
  if [[ "$OS_NAME" == "Darwin" ]] && command -v brew >/dev/null 2>&1 && [[ "$CHECK_ONLY" -eq 0 ]]; then
    echo "[+] Installation automatique via Homebrew (brew install llama.cpp)..."
    brew install llama.cpp
    LLAMA_SERVER_BIN="$(command -v llama-server)"
    LLAMA_BENCH_BIN="$(command -v llama-bench)"
  else
    echo "    Installez llama.cpp avec : brew install llama.cpp" >&2
    [[ "$CHECK_ONLY" -eq 1 ]] || exit 1
  fi
fi

echo "[+] llama-server : ${LLAMA_SERVER_BIN:-ABSENT}"
echo "[+] llama-bench  : ${LLAMA_BENCH_BIN:-ABSENT}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "[!] 'ollama' introuvable dans le PATH. Installez Ollama (brew install --cask ollama) ou passez --extra-models-dir au runner Python." >&2
  [[ "$CHECK_ONLY" -eq 1 ]] || exit 1
else
  echo "[+] ollama       : $(ollama --version 2>/dev/null || echo 'installé')"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[OK] Vérification pré-vol terminée (--check-only)."
  exit 0
fi

# 3. Vérification de la marge disque minimale (toujours garder >= 20 Gio libres sur macOS pour le swap dynamique)
MIN_REQUIRED_GIB=55
[[ "$WITH_80B" -eq 1 && "$PROFILE" == "m1max-64gb" ]] && MIN_REQUIRED_GIB=105
[[ "$WITH_80B" -eq 1 && "$PROFILE" == "mac-48gb" ]] && MIN_REQUIRED_GIB=82

if [[ "$FREE_DISK_GIB" -lt 25 ]]; then
  echo "[ERREUR] Moins de 25 Gio libres (${FREE_DISK_GIB} Gio) : risque de blocage swap macOS. Libérez du disque avant de télécharger." >&2
  exit 1
elif [[ "$FREE_DISK_GIB" -lt "$MIN_REQUIRED_GIB" ]]; then
  echo "[ATTENTION] Disque libre (${FREE_DISK_GIB} Gio) juste pour les modèles non encore en cache (cible ~${MIN_REQUIRED_GIB} Gio si cache vide)."
fi

# 4. Téléchargement résilient du socle commun (comparaison strictement iso-modèles 48 Go vs 64 Go)
MODELS=(
  "gemma4:e4b"
  "exaone3.5:7.8b"
  "mistral-nemo:12b"
  "gemma4:26b"
  "qwen3.6:35b-a3b"
)

if [[ "$WITH_80B" -eq 1 ]]; then
  if [[ "$PROFILE" == "m1max-64gb" ]]; then
    MODELS+=("qwen3-coder-next:q4_K_M")
  else
    # Sur Mac 48 Go (working set 37.4 Gio), Q4_K_M (45.2 Gio) ne tient pas : on tire la variante 3-bit Unsloth (26.5 Gio)
    MODELS+=("hf.co/unsloth/Qwen3-Coder-Next-GGUF:UD-IQ3_XXS")
  fi
fi

pull_with_retry() {
  local tag="$1"
  echo ""
  echo ">>> [$(date '+%H:%M:%S')] Vérification / téléchargement de $tag..."
  for attempt in $(seq 1 15); do
    if ollama pull "$tag"; then
      echo "    [OK] $tag prêt."
      return 0
    fi
    echo "    [WARN] Tentative $attempt/15 interrompue, reprise dans 8s..."
    sleep 8
  done
  echo "    [ERREUR] Échec sur $tag après 15 tentatives." >&2
  return 1
}

for m in "${MODELS[@]}"; do
  pull_with_retry "$m"
done

# Libérer toute mémoire Ollama résidente avant de lancer llama-bench / llama-server natif
for m in $(ollama ps 2>/dev/null | awk 'NR>1 {print $1}'); do
  ollama stop "$m" 2>/dev/null || true
done

echo ""
echo "=================================================================="
echo "  INSTANCE ${PROFILE} PRÊTE POUR LE BENCHMARK !"
echo "  Lancez maintenant :"
echo "    caffeinate -dimsu python3 run_instance_benchmark.py --profile ${PROFILE}"
echo "=================================================================="
