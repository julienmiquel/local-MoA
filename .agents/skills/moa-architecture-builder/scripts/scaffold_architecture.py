#!/usr/bin/env python3
"""
scaffold_architecture.py — Crée une nouvelle architecture MoA prête à benchmarker en < 1 minute.

Génère :
  local_llm_adk/architectures/<module>.py        (depuis templates/architecture_template.py.tmpl)
  local_llm_adk/architectures/configs/<tag>.json  (depuis templates/config_template.json.tmpl)
et, avec --register, patche registry.py (import + entrée ARCHITECTURE_CLASS_MAP), puis vérifie
que get_architecture(<tag>) instancie bien la classe (sans aucun appel LLM).

Usage :
  .venv/bin/python .agents/skills/moa-architecture-builder/scripts/scaffold_architecture.py \\
      --tag topo_slm_verifier_cascade --class-name SLMVerifierCascadeMoA \\
      --title "SLM Verifier Cascade (r1 audit + qwen3b synthèse)" --hypothesis H-20260926-01 --register
  # Variante d'une config existante (même classe, autre JSON) : --from-config topo_xxx (copie le JSON seulement)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
ARCH_DIR = REPO / "local_llm_adk" / "architectures"
CFG_DIR = ARCH_DIR / "configs"
REGISTRY = ARCH_DIR / "registry.py"


def render(tpl: Path, **kw: str) -> str:
    s = tpl.read_text(encoding="utf-8")
    for k, v in kw.items():
        s = s.replace("{{" + k + "}}", v)
    return s


def register(module: str, cls: str, tag: str) -> None:
    src = REGISTRY.read_text(encoding="utf-8")
    imp = f"from local_llm_adk.architectures.{module} import {cls}"
    if imp not in src:
        anchor = src.index("\nCONFIGS_DIR")
        head, tail = src[:anchor], src[anchor:]
        last_import = max(head.rfind("\nfrom local_llm_adk.architectures."), head.rfind("\nimport "))
        eol = head.index("\n", last_import + 1)
        # si l'import précédent est multi-lignes (parenthèses), aller jusqu'à la parenthèse fermante
        if head[last_import:eol].rstrip().endswith("("):
            eol = head.index(")", eol) + 1
            eol = head.index("\n", eol) if "\n" in head[eol:] else len(head)
        head = head[:eol] + "\n" + imp + head[eol:]
        src = head + tail
    entry = f'    "{tag}": {cls},'
    if entry not in src:
        m = re.search(r"ARCHITECTURE_CLASS_MAP[^\n]*=\s*\{\n", src)
        if not m:
            sys.exit("ARCHITECTURE_CLASS_MAP introuvable dans registry.py")
        src = src[: m.end()] + f"    # {cls} (scaffold moa-architecture-builder)\n" + entry + "\n" + src[m.end():]
    REGISTRY.write_text(src, encoding="utf-8")


def verify(tag: str) -> int:
    code = (
        "from local_llm_adk.architectures.registry import get_architecture\n"
        f"a = get_architecture({tag!r})\n"
        "print('OK', type(a).__name__, a.architecture_tag)\n"
    )
    r = subprocess.run([str(REPO / ".venv" / "bin" / "python"), "-c", code], cwd=REPO, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip()[-1500:])
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="topo_<nom> (doit commencer par topo_)")
    ap.add_argument("--class-name", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--module", default="", help="Nom du module python (défaut: tag sans 'topo_' + '_moa')")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--from-config", default="", help="Copier le JSON d'une archi existante (variante de config uniquement)")
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if not re.fullmatch(r"topo_[a-z0-9_]+", a.tag):
        sys.exit("--tag doit matcher topo_[a-z0-9_]+")
    cfg_path = CFG_DIR / f"{a.tag}.json"
    if cfg_path.exists() and not a.force:
        sys.exit(f"{cfg_path} existe déjà (--force pour écraser)")

    if a.from_config:
        src_cfg = CFG_DIR / f"{a.from_config}.json"
        data = json.loads(src_cfg.read_text(encoding="utf-8"))
        data["architecture_tag"] = a.tag
        data["name"] = a.title or f"Variante de {a.from_config}"
        data["derived_from"] = a.from_config
        if a.hypothesis:
            data["hypothesis_id"] = a.hypothesis
        cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"✓ Config variante : {cfg_path.relative_to(REPO)}")
        print("  ⚠ Si la classe de la source est mappée dans ARCHITECTURE_CLASS_MAP, ajouter l'entrée "
              f'"{a.tag}": <MêmeClasse>, sinon DeclarativeMoAEngine sera utilisé.')
        return verify(a.tag)

    if not a.class_name or not a.title:
        sys.exit("--class-name et --title sont requis (sauf --from-config)")
    module = a.module or (a.tag[len("topo_"):] + ("" if a.tag.endswith("_moa") else "_moa"))
    py_path = ARCH_DIR / f"{module}.py"
    if py_path.exists() and not a.force:
        sys.exit(f"{py_path} existe déjà (--force pour écraser)")

    kw = dict(TAG=a.tag, CLASS=a.class_name, TITLE=a.title, HYPOTHESIS=a.hypothesis)
    py_path.write_text(render(SKILL / "templates" / "architecture_template.py.tmpl", **kw), encoding="utf-8")
    cfg_path.write_text(render(SKILL / "templates" / "config_template.json.tmpl", **kw), encoding="utf-8")
    json.loads(cfg_path.read_text(encoding="utf-8"))  # valide le JSON
    print(f"✓ Module  : {py_path.relative_to(REPO)}\n✓ Config  : {cfg_path.relative_to(REPO)}")
    if a.register:
        shutil.copy(REGISTRY, REGISTRY.with_suffix(".py.bak"))
        register(module, a.class_name, a.tag)
        print(f"✓ registry.py patché (sauvegarde registry.py.bak)")
        rc = verify(a.tag)
        if rc != 0:
            shutil.copy(REGISTRY.with_suffix(".py.bak"), REGISTRY)
            print("✗ Vérification échouée : registry.py restauré")
            return rc
        REGISTRY.with_suffix(".py.bak").unlink(missing_ok=True)
    else:
        print(f"ℹ Sans --register : get_architecture('{a.tag}') utilisera DeclarativeMoAEngine (config non reconnue) → "
              "ajouter --register pour brancher la classe.")
    print(f"\nÉtape suivante :\n  .venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py run --arch {a.tag} --suite smoke5 --dry-run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
