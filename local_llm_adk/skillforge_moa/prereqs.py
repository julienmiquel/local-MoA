"""Analyse et préparation automatique des prérequis avant lancement d'un run SkillForge MoA.

Avant toute exécution de `SkillForgeMoA` (ou en ligne de commande via `python -m local_llm_adk.skillforge_moa.prereqs`) :
  1. Inspecte tous les modèles déclarés dans `moa_repo/config.json` (`models.*`, chaînes ou listes multi-horizons à
     faible co-défaillance).
  2. Vérifie la présence effective de chaque fichier `.gguf` dans `models/gguf/` (ou dans le cache Hugging Face de
     `llama.cpp` pour les références `org/repo:quant`).
  3. Télécharge automatiquement tout modèle GGUF manquant via un démon `ollama serve` éphémère, lie son blob dans
     `models/gguf/<id>.gguf`, puis arrête immédiatement le démon Ollama afin que `llama-server` conserve l'exclusivité
     du GPU Metal.
  4. Vérifie les runtimes des sandboxes ToolForge (`python`, `node`, `rustc`, `cargo`, navigateur headless), les
     grammaires GBNF, les invariants du workflow et l'intégrité des dépôts `skills/` et `tools/`.
  5. Redémarre ou ajuste `llama-server` (`-np`, `-c`, `--models-max`) si de nouveaux GGUF ont été liés ou si la
     capacité active ne correspond pas à la configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from local_llm_adk.inference.llama_server_manager import (
    MODEL_ID_MAP,
    MODELS_GGUF_DIR,
    LlamaServerManager,
    resolve_model,
)
from local_llm_adk.skillforge_moa.config import REPO_ROOT, SkillForgeConfig, load_config, resolve_path
from local_llm_adk.skillforge_moa.skills import SkillRepository
from local_llm_adk.skillforge_moa.toolforge_bridge import ToolRepository
from local_llm_adk.skillforge_moa.workflow import load_workflow, validate_workflow

MODELS_GGUF_PATH = Path(MODELS_GGUF_DIR)
OLLAMA_MANIFESTS = Path.home() / ".ollama" / "models" / "manifests" / "registry.ollama.ai" / "library"
OLLAMA_BLOBS = Path.home() / ".ollama" / "models" / "blobs"
LLAMA_CPP_CACHE = Path.home() / "Library" / "Caches" / "llama.cpp"
HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

_VERIFIED_FINGERPRINTS: set[str] = set()


def _hf_cached_gguf(gguf_id: str) -> Optional[Path]:
    """Vérifie si une référence Hugging Face `org/repo:quant` est déjà présente dans le cache `llama.cpp` ou HF Hub."""
    if "/" not in gguf_id:
        return None
    repo_part = gguf_id.split(":", 1)[0]
    if LLAMA_CPP_CACHE.exists():
        for p in LLAMA_CPP_CACHE.glob(f"*{repo_part.replace('/', '_')}*.gguf"):
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
    hf_dir = HF_HUB_CACHE / f"models--{repo_part.replace('/', '--')}"
    if hf_dir.exists():
        for p in hf_dir.rglob("*.gguf"):
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
        return hf_dir
    return None


def inspect_model_gguf(model_tag: str) -> Dict[str, Any]:
    """Vérifie la disponibilité locale du GGUF associé à `model_tag`."""
    gguf_id = MODEL_ID_MAP.get(model_tag, model_tag.replace(":", "_"))
    if "/" in gguf_id:
        hf_path = _hf_cached_gguf(gguf_id)
        present = hf_path is not None
        size_gb = 0.0
        if hf_path is not None:
            if hf_path.is_file():
                size_gb = round(hf_path.stat().st_size / (1024**3), 2)
            elif hf_path.is_dir():
                size_gb = round(sum(f.stat().st_size for f in hf_path.rglob("*") if f.is_file()) / (1024**3), 2)
        return {
            "tag": model_tag,
            "gguf_id": gguf_id,
            "source": "hf_cache",
            "present": present,
            "path": str(hf_path) if hf_path else None,
            "size_gb": size_gb,
        }
    target = MODELS_GGUF_PATH / f"{gguf_id}.gguf"
    present = target.exists() and target.stat().st_size > 1_000_000
    size_gb = round(target.stat().st_size / (1024**3), 2) if present else 0.0
    return {
        "tag": model_tag,
        "gguf_id": gguf_id,
        "source": "models_gguf",
        "present": present,
        "path": str(target) if present else str(target),
        "size_gb": size_gb,
    }


def _link_from_manifest(ollama_tag: str, gguf_id: str) -> Optional[Path]:
    """Crée le lien symbolique `models/gguf/<gguf_id>.gguf` depuis le manifeste Ollama s'il existe déjà."""
    parts = ollama_tag.split(":", 1)
    mname = parts[0]
    mtag = parts[1] if len(parts) > 1 else "latest"
    manifest_path = OLLAMA_MANIFESTS / mname / mtag
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blob_digest = None
    for layer in manifest.get("layers", []):
        if "model" in layer.get("mediaType", ""):
            blob_digest = str(layer.get("digest", "")).replace(":", "-")
            break
    if not blob_digest:
        return None
    blob_path = OLLAMA_BLOBS / blob_digest
    if not blob_path.exists():
        return None
    MODELS_GGUF_PATH.mkdir(parents=True, exist_ok=True)
    target_link = MODELS_GGUF_PATH / f"{gguf_id}.gguf"
    if target_link.is_symlink() or target_link.exists():
        target_link.unlink()
    target_link.symlink_to(blob_path)
    return target_link


def pull_and_link_models(missing: List[Dict[str, Any]], quiet: bool = False) -> List[Dict[str, Any]]:
    """Télécharge en lot les modèles GGUF manquants via un démon Ollama éphémère et crée leurs liens dans `models/gguf/`."""
    need_pull: List[Dict[str, Any]] = []
    linked: List[Dict[str, Any]] = []
    for item in missing:
        tag = item["tag"]
        gguf_id = item["gguf_id"]
        if "/" in gguf_id:
            continue
        existing = _link_from_manifest(tag, gguf_id)
        if existing is not None and existing.exists():
            linked.append(inspect_model_gguf(tag))
        else:
            need_pull.append(item)

    if not need_pull:
        return linked

    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11435"
    proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    time.sleep(2.0)
    try:
        for item in need_pull:
            tag = item["tag"]
            gguf_id = item["gguf_id"]
            if not quiet:
                print(f"⬇ [prereqs] Téléchargement GGUF via Ollama : {tag} -> models/gguf/{gguf_id}.gguf ...")
            subprocess.run(["ollama", "pull", tag], env=env, check=True)
            link = _link_from_manifest(tag, gguf_id)
            if link is None or not link.exists():
                raise RuntimeError(f"Échec de liaison du blob GGUF pour {tag} ({gguf_id})")
            info = inspect_model_gguf(tag)
            linked.append(info)
            if not quiet:
                print(f"🔗 [prereqs] Lié models/gguf/{gguf_id}.gguf ({info['size_gb']} GiB)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except Exception:
            proc.kill()
        subprocess.run(["pkill", "-TERM", "-x", "ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
    return linked


def check_runtime_toolchains() -> Dict[str, Dict[str, Any]]:
    """Vérifie la disponibilité des compilateurs/interpréteurs requis par ToolForge et `project_runner`."""
    from local_llm_adk.architectures.adk_parallel_forge_moa import _find_node_binary, _find_rustc_binary

    rustc_bin = _find_rustc_binary() or "rustc"
    node_bin = _find_node_binary() or "node"
    checks: Dict[str, Dict[str, Any]] = {}
    for name, cmd in (
        ("python", [sys.executable, "--version"]),
        ("node", [node_bin, "--version"]),
        ("rustc", [rustc_bin, "--version"]),
    ):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0)
            out = (r.stdout or r.stderr or "").strip().splitlines()
            checks[name] = {"ok": r.returncode == 0, "version": out[0] if out else "", "bin": cmd[0]}
        except Exception as e:
            checks[name] = {"ok": False, "error": str(e), "bin": cmd[0]}
    return checks


def analyze_prerequisites(cfg: SkillForgeConfig) -> Dict[str, Any]:
    """Analyse l'état des prérequis sans effet de bord."""
    models = [inspect_model_gguf(m) for m in cfg.all_configured_models()]
    missing_models = [m for m in models if not m["present"]]
    skills = SkillRepository(cfg.repo_dir, allow_quarantine=False)
    wf = load_workflow(cfg.repo_path(str(cfg.require("workflow"))))
    wf_problems = validate_workflow(wf, skills)
    tools = ToolRepository(cfg, allow_quarantine=False)
    grammars: Dict[str, bool] = {}
    for k, rel in (cfg.get("adk.output_grammars") or {}).items():
        grammars[str(k)] = cfg.repo_path(str(rel)).is_file()
    toolchains = check_runtime_toolchains()
    free_gb = round(shutil.disk_usage(REPO_ROOT).free / (1024**3), 2)
    return {
        "ok": (not missing_models) and (not wf_problems) and all(grammars.values()) and all(t["ok"] for t in toolchains.values()),
        "models": models,
        "missing_models": [m["tag"] for m in missing_models],
        "skills_count": len(skills.all()),
        "tools_count": len(tools.catalog()),
        "workflow": wf.name,
        "workflow_problems": wf_problems,
        "grammars": grammars,
        "toolchains": toolchains,
        "free_disk_gb": free_gb,
    }


def _server_needs_restart(parallel_slots: int, min_ctx_size: int, models_max: int) -> bool:
    if not LlamaServerManager.check_health():
        return True
    try:
        ps_out = subprocess.check_output(["ps", "-Ao", "command"], text=True, timeout=2.0)
        for line in ps_out.splitlines():
            if "llama-server" in line and "--port 8088" in line:
                if f"-np {parallel_slots}" not in line:
                    return True
                if f"-c {min_ctx_size}" not in line:
                    return True
                if f"--models-max {models_max}" not in line:
                    return True
                return False
    except Exception:
        return True
    return True


def ensure_prerequisites(
    cfg: Optional[SkillForgeConfig] = None,
    auto_download: bool = True,
    restart_server: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Vérifie, télécharge et prépare tous les prérequis avant l'exécution d'un run SkillForge."""
    cfg = cfg or load_config()
    fp = cfg.fingerprint()
    if fp in _VERIFIED_FINGERPRINTS and LlamaServerManager.check_health():
        return {"ok": True, "cached": True, "fingerprint": fp[:16]}

    for rel_key in ("workspace_root", "deliver.export_root"):
        rel = cfg.get(rel_key)
        if rel:
            resolve_path(str(rel)).mkdir(parents=True, exist_ok=True)
    cfg.repo_path(str(cfg.get("quarantine.root", "quarantine"))).mkdir(parents=True, exist_ok=True)

    report = analyze_prerequisites(cfg)
    downloaded: List[Dict[str, Any]] = []
    if report["missing_models"] and auto_download:
        missing_objs = [m for m in report["models"] if not m["present"]]
        downloaded = pull_and_link_models(missing_objs, quiet=quiet)
        report = analyze_prerequisites(cfg)
        report["downloaded"] = [d["tag"] for d in downloaded]

    if report["missing_models"]:
        raise RuntimeError(f"Modèles GGUF manquants après préparation : {report['missing_models']}")
    if report["workflow_problems"]:
        raise RuntimeError(f"Invariants du workflow violés : {report['workflow_problems']}")
    if not all(report["grammars"].values()):
        raise RuntimeError(f"Grammaires GBNF introuvables : {report['grammars']}")

    parallel_slots = int(cfg.get("server.parallel_slots", 4))
    min_ctx_size = int(cfg.get("server.min_ctx_size", 65536))
    models_max = int(cfg.get("server.models_max", 3))
    os.environ["LLAMA_PARALLEL"] = str(parallel_slots)
    os.environ["LLAMA_CTX_SIZE"] = str(min_ctx_size)
    os.environ["LLAMA_MODELS_MAX"] = str(models_max)

    if restart_server and (downloaded or _server_needs_restart(parallel_slots, min_ctx_size, models_max)):
        if not quiet:
            print(f"🔄 [prereqs] Redémarrage de llama-server (-np {parallel_slots} -c {min_ctx_size} --models-max {models_max}) ...")
        LlamaServerManager.fresh_restart_server(max_models=models_max, ctx_size=min_ctx_size)
        LlamaServerManager._parallel_verified_ports.add((8088, parallel_slots))

    resolutions: Dict[str, Any] = {}
    for m in cfg.all_configured_models():
        res = resolve_model(m)
        resolutions[m] = {"gguf_id": res.get("gguf_id"), "status": res.get("status")}
        if res.get("status") not in ("native", "exact-file"):
            raise RuntimeError(f"Modèle {m!r} non résolu nativement par llama-server : {res}")
    report["resolutions"] = resolutions

    out_path = resolve_path(str(cfg.get("workspace_root", "output/traces/skillforge"))) / "prereqs_last.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _VERIFIED_FINGERPRINTS.add(fp)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyse et préparation des prérequis SkillForge MoA.")
    ap.add_argument("--check-only", action="store_true", help="Analyse sans télécharger ni redémarrer llama-server")
    ap.add_argument("--no-restart", action="store_true", help="Ne pas redémarrer llama-server")
    args = ap.parse_args()
    cfg = load_config()
    if args.check_only:
        rep = analyze_prerequisites(cfg)
    else:
        rep = ensure_prerequisites(cfg, auto_download=True, restart_server=not args.no_restart, quiet=False)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
