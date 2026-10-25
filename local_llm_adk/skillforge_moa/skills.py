"""Dépôt de skills SkillForge : fichiers `skills/<nom>/SKILL.md` (en-tête YAML + instructions).

En-tête attendu (toutes les valeurs viennent du fichier ; rien n'est supposé par le code) :
    name, description, kind (planning|reasoning|generation|analysis|evaluation|meta|routing|orchestration),
    model_role (clé de config.models), budget: {min, default, max}, temperature, output (json|markdown|text|code)

Corps : instructions avec variables `{{nom}}` substituées par le moteur (seules les variables fournies sont
remplacées ; les accolades simples du code restent intactes). Quarantaine : `quarantine/skills/<nom>/SKILL.md` +
`provenance.json` ; un skill en quarantaine n'est utilisable que s'il a passé la vérification automatique.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
REQUIRED_KEYS = ("name", "description", "kind", "model_role", "budget", "temperature", "output")
KINDS = {"planning", "reasoning", "generation", "analysis", "evaluation", "meta", "routing", "orchestration"}


class SkillError(ValueError):
    pass


@dataclass
class Skill:
    name: str
    description: str
    kind: str
    model_role: str
    budget_min: int
    budget_default: int
    budget_max: int
    temperature: float
    output: str
    body: str
    path: Path
    sha256: str
    status: str = "repo"  # repo | quarantine
    meta: Dict[str, Any] = field(default_factory=dict)

    def clamp_budget(self, requested: Optional[int]) -> int:
        b = int(requested) if requested else self.budget_default
        return max(self.budget_min, min(self.budget_max, b))

    def variables(self) -> List[str]:
        return sorted(set(_VAR_RE.findall(self.body)))

    def render(self, variables: Dict[str, Any]) -> str:
        return render_text(self.body, variables).strip()


def render_text(text: str, variables: Dict[str, Any]) -> str:
    """Substitue les variables `{{nom}}` fournies (les autres restent intactes ; accolades simples non touchées)."""

    def sub(m: "re.Match[str]") -> str:
        key = m.group(1)
        if key not in variables:
            return m.group(0)
        val = variables[key]
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False, indent=1)
        return str(val)

    return _VAR_RE.sub(sub, text or "")


def parse_skill_text(text: str, path: Path, status: str = "repo") -> Skill:
    m = _FRONTMATTER_RE.match(text.replace("\r\n", "\n"))
    if not m:
        raise SkillError(f"{path}: en-tête YAML absent")
    try:
        head = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise SkillError(f"{path}: en-tête YAML invalide ({e})") from e
    missing = [k for k in REQUIRED_KEYS if k not in head]
    if missing:
        raise SkillError(f"{path}: clés manquantes {missing}")
    if head["kind"] not in KINDS:
        raise SkillError(f"{path}: kind inconnu {head['kind']!r}")
    bud = head["budget"] or {}
    try:
        bmin, bdef, bmax = int(bud["min"]), int(bud["default"]), int(bud["max"])
    except (KeyError, TypeError, ValueError) as e:
        raise SkillError(f"{path}: budget invalide (min/default/max requis)") from e
    if not (0 < bmin <= bdef <= bmax):
        raise SkillError(f"{path}: budget incohérent ({bmin}, {bdef}, {bmax})")
    body = m.group(2)
    if not body.strip():
        raise SkillError(f"{path}: corps vide")
    return Skill(
        name=str(head["name"]), description=str(head["description"]).strip(), kind=str(head["kind"]),
        model_role=str(head["model_role"]), budget_min=bmin, budget_default=bdef, budget_max=bmax,
        temperature=float(head["temperature"]), output=str(head["output"]), body=body, path=path,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), status=status,
        meta={k: v for k, v in head.items() if k not in REQUIRED_KEYS},
    )


class SkillRepository:
    def __init__(self, repo_dir: Path, quarantine_dir: Optional[Path] = None, allow_quarantine: bool = True) -> None:
        self.repo_dir = repo_dir
        self.skills_dir = repo_dir / "skills"
        self.quarantine_dir = quarantine_dir or (repo_dir / "quarantine" / "skills")
        self.allow_quarantine = allow_quarantine
        self._skills: Dict[str, Skill] = {}
        self.load()

    def load(self) -> None:
        self._skills = {}
        for f in sorted(self.skills_dir.glob("*/SKILL.md")):
            sk = parse_skill_text(f.read_text(encoding="utf-8"), f, "repo")
            if sk.name != f.parent.name:
                raise SkillError(f"{f}: name={sk.name!r} différent du dossier {f.parent.name!r}")
            self._skills[sk.name] = sk
        if self.allow_quarantine and self.quarantine_dir.is_dir():
            for f in sorted(self.quarantine_dir.glob("*/SKILL.md")):
                prov_f = f.parent / "provenance.json"
                prov = json.loads(prov_f.read_text(encoding="utf-8")) if prov_f.is_file() else {}
                if not prov.get("verified") or prov.get("name") in self._skills:
                    continue
                try:
                    sk = parse_skill_text(f.read_text(encoding="utf-8"), f, "quarantine")
                except SkillError:
                    continue
                self._skills[sk.name] = sk

    def get(self, name: str) -> Skill:
        if name not in self._skills:
            raise SkillError(f"skill inconnu : {name} (disponibles : {', '.join(sorted(self._skills))})")
        return self._skills[name]

    def has(self, name: str) -> bool:
        return name in self._skills

    def all(self) -> List[Skill]:
        return [self._skills[k] for k in sorted(self._skills)]

    def catalog(self, kinds: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Description compacte des skills pour le planificateur (nom, type, rôle, budgets, description)."""
        out = []
        for sk in self.all():
            if kinds and sk.kind not in kinds:
                continue
            out.append({"name": sk.name, "kind": sk.kind, "description": sk.description,
                        "budget": {"min": sk.budget_min, "default": sk.budget_default, "max": sk.budget_max},
                        "status": sk.status})
        return out

    def fingerprint(self) -> str:
        """Empreinte du dépôt (skills du dépôt seulement, triés) : tracée dans les métadonnées de chaque réponse."""
        h = hashlib.sha256()
        for sk in sorted((s for s in self._skills.values() if s.status == "repo"), key=lambda s: s.name):
            h.update(sk.name.encode("utf-8"))
            h.update(sk.sha256.encode("utf-8"))
        return h.hexdigest()

    def propose(self, text: str, provenance: Dict[str, Any], verifier) -> Dict[str, Any]:
        """Écrit un skill proposé en quarantaine ; `verifier(skill) -> (ok, raison)` décide s'il est utilisable."""
        tmp_path = self.quarantine_dir / "_incoming" / "SKILL.md"
        sk = parse_skill_text(text, tmp_path, "quarantine")
        if sk.name in self._skills and self._skills[sk.name].status == "repo":
            return {"ok": False, "reason": f"un skill du dépôt porte déjà le nom {sk.name}"}
        if not re.fullmatch(r"[a-z][a-z0-9\-]{2,40}", sk.name):
            return {"ok": False, "reason": "nom de skill invalide (minuscules, chiffres, tirets)"}
        ok, reason = verifier(sk)
        dst = self.quarantine_dir / sk.name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "SKILL.md").write_text(text, encoding="utf-8")
        prov = {**provenance, "name": sk.name, "sha256": sk.sha256, "verified": bool(ok), "reason": reason,
                "created_at": datetime.datetime.now().isoformat(timespec="seconds")}
        (dst / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")
        if ok:
            self._skills[sk.name] = parse_skill_text(text, dst / "SKILL.md", "quarantine")
        return {"ok": bool(ok), "reason": reason, "name": sk.name}
