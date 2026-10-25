"""Configuration SkillForge : un fichier JSON du dépôt (`moa_repo/config.json`) + variantes fusionnées récursivement.

Aucune valeur métier n'est codée ici : les seules constantes sont les noms de fichiers par défaut du dépôt.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_DIR = "moa_repo"
DEFAULT_CONFIG_FILE = "config.json"


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fusion récursive (les dicts sont fusionnés, toute autre valeur de `override` remplace celle de `base`)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_path(p: Union[str, Path], base: Path = REPO_ROOT) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (base / pp)


class SkillForgeConfig:
    """Vue typée minimale sur le dict de configuration (les clés restent celles du fichier)."""

    def __init__(self, raw: Dict[str, Any], repo_dir: Path) -> None:
        self.raw = raw
        self.repo_dir = repo_dir
        self._role_counters: Dict[str, int] = {}

    # Accès générique par chemin pointé : cfg.get("loop.max_iterations", 3)
    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def require(self, dotted: str) -> Any:
        val = self.get(dotted, None)
        if val is None:
            raise KeyError(f"clé de configuration SkillForge manquante : {dotted}")
        return val

    def repo_path(self, rel: str) -> Path:
        return resolve_path(rel, self.repo_dir)

    def model_for_role(self, role: str, index: Optional[int] = None) -> str:
        models = self.require("models")
        if role not in models:
            raise KeyError(f"rôle de modèle inconnu dans config.models : {role}")
        val = models[role]
        if isinstance(val, list):
            if not val:
                raise ValueError(f"liste de modèles vide pour config.models.{role}")
            if index is None:
                index = self._role_counters.get(role, 0)
                self._role_counters[role] = index + 1
            return str(val[int(index) % len(val)])
        return str(val)

    def all_configured_models(self) -> list[str]:
        """Liste dédoublonnée (dans l'ordre de déclaration) de tous les modèles référencés par `config.models`."""
        models = self.require("models")
        seen: list[str] = []
        for val in (models or {}).values():
            items = val if isinstance(val, list) else [val]
            for m in items:
                ms = str(m).strip()
                if ms and ms not in seen:
                    seen.append(ms)
        return seen

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_config(arch_cfg: Union[str, Path, Dict[str, Any], None] = None,
                variant: Optional[Dict[str, Any]] = None) -> SkillForgeConfig:
    """Charge `repo_dir/config_file` (déclarés dans la config d'architecture) puis applique la variante."""
    if isinstance(arch_cfg, (str, Path)):
        arch = json.loads(resolve_path(arch_cfg).read_text(encoding="utf-8"))
    else:
        arch = dict(arch_cfg or {})
    repo_dir = resolve_path(arch.get("repo_dir", DEFAULT_REPO_DIR))
    cfg_file = resolve_path(arch.get("config_file", str(Path(arch.get("repo_dir", DEFAULT_REPO_DIR)) / DEFAULT_CONFIG_FILE)))
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    raw = deep_merge(raw, arch.get("overrides") or {})
    raw = deep_merge(raw, variant or {})
    return SkillForgeConfig(raw, repo_dir)
