#!/usr/bin/env python3
"""
Download & Model Verification Utility for Qwen 3.8 27B
------------------------------------------------------
Downloads the requested Qwen 3.8 quantization (default: qwen3.8:27b-q4_K_M)
via Ollama, registers it in local_llm_adk/configs/ollama_models_registry.json,
and performs a quick inference smoke test on Apple Silicon Metal.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTRY_PATH = os.path.join(BASE_DIR, "local_llm_adk", "configs", "ollama_models_registry.json")
DEFAULT_MODEL = "qwen3.8:27b-q4_K_M"
OLLAMA_API_BASE = "http://localhost:11434"


def check_ollama_running() -> bool:
    """Verifies that the Ollama daemon is accessible."""
    try:
        r = requests.get(f"{OLLAMA_API_BASE}/api/version", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


def get_installed_models() -> list[str]:
    """Returns list of model names currently installed in Ollama."""
    try:
        r = requests.get(f"{OLLAMA_API_BASE}/api/tags", timeout=5.0)
        if r.status_code == 200:
            data = r.json()
            return [m.get("name") for m in data.get("models", [])]
    except Exception:
        pass
    return []


def pull_model(model_name: str) -> bool:
    """Invokes ollama pull with streaming output."""
    print(f"\n📥 Lancement du téléchargement de '{model_name}' via Ollama...")
    print("   (La taille estimée pour Q4_K_M est d'environ ~16-17 Go)")
    print("   Veuillez patienter pendant le téléchargement des couches GGUF...\n")

    cmd = ["ollama", "pull", model_name]
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        process.wait()
        return process.returncode == 0
    except Exception as e:
        print(f"❌ Erreur lors de l'exécution de 'ollama pull': {e}")
        return False


def update_registry(model_name: str, model_details: Dict[str, Any] | None = None) -> None:
    """Registers the model in the project registry file."""
    if not os.path.exists(REGISTRY_PATH):
        print(f"⚠️ Fichier de registre non trouvé : {REGISTRY_PATH}")
        return

    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        models = data.setdefault("models", {})
        param_size = "27B"
        vram_est = 16.5
        if model_details:
            details = model_details.get("details", {})
            param_size = details.get("parameter_size", "27B")

        models[model_name] = {
            "display_name": f"Qwen 3.8 ({param_size})",
            "family": "qwen3.8",
            "parameters": param_size,
            "vram_gb": vram_est,
            "is_installed_locally": True,
            "already_used": False,
            "usage_count": 0,
            "last_used_timestamp": datetime.now().isoformat(),
            "quantization": "Q4_K_M",
            "context_length": 262144,
        }
        data["last_synced"] = datetime.now().isoformat()

        with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✓ Modèle '{model_name}' enregistré dans {os.path.relpath(REGISTRY_PATH, BASE_DIR)}")
    except Exception as e:
        print(f"⚠️ Erreur lors de la mise à jour du registre : {e}")


def run_smoke_test(model_name: str) -> bool:
    """Performs a quick 1-prompt generation to test GPU offloading and Metal execution."""
    print(f"\n🔬 Exécution du test de fumée (Smoke Test) sur {model_name}...")
    prompt = "Bonjour ! Peux-tu te présenter brièvement en une seule phrase ?"
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{OLLAMA_API_BASE}/api/chat",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 100,
                },
            },
            timeout=120.0,
        )
        if resp.status_code != 200:
            print(f"❌ Échec de la requête Ollama (Code {resp.status_code}): {resp.text}")
            return False

        res_json = resp.json()
        latency = round(time.perf_counter() - t0, 2)
        msg = res_json.get("message", {})
        content = msg.get("content", "").strip()
        eval_count = res_json.get("eval_count", 0)
        eval_duration_s = res_json.get("eval_duration", 1) / 1e9
        tps = eval_count / max(0.01, eval_duration_s)

        print("✓ Test de fumée réussi avec succès !")
        print(f"   • Latence initiale     : {latency}s")
        print(f"   • Vitesse d'inférence  : {tps:.1f} tokens/s")
        print(f"   • Tokens générés       : {eval_count}")
        print(f"   • Réponse du modèle    : \"{content}\"")
        return True
    except Exception as e:
        print(f"❌ Erreur lors du smoke test : {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Téléchargement et vérification de Qwen 3.8")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Tag du modèle Ollama à télécharger (défaut : {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Ignorer le smoke test d'inférence après téléchargement",
    )
    args = parser.parse_args()

    print("=" * 80)
    print(f"🤖 GESTIONNAIRE DE TÉLÉCHARGEMENT & VALIDATION : {args.model}")
    print("=" * 80)

    if not check_ollama_running():
        print("❌ Le service Ollama n'est pas accessible sur http://localhost:11434.")
        print("   Veuillez démarrer Ollama (`ollama serve` ou application Mac) puis réessayer.")
        sys.exit(1)
    print("✓ Service Ollama opérationnel.")

    installed = get_installed_models()
    if args.model in installed:
        print(f"✓ Le modèle '{args.model}' est DÉJÀ installé localement.")
    else:
        print(f"ℹ️ Le modèle '{args.model}' n'est pas encore présent localement.")
        success = pull_model(args.model)
        if not success:
            print(f"❌ Échec du téléchargement de '{args.model}'.")
            sys.exit(1)
        print(f"🎉 Modèle '{args.model}' téléchargé avec succès !")

    update_registry(args.model)

    if not args.skip_smoke_test:
        test_ok = run_smoke_test(args.model)
        if not test_ok:
            print("⚠️ Le test de fumée a échoué. Vérifiez les logs d'Ollama.")
            sys.exit(1)

    print("\n✅ Préparation du modèle Qwen 3.8 terminée et validée.")


if __name__ == "__main__":
    main()
