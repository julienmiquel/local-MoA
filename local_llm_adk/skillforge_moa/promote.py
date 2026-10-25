"""Promotion hors ligne des skills, tools et JTMS persistants mis en quarantaine pendant un run (point 9).

    .venv/bin/python -m local_llm_adk.skillforge_moa.promote --session <horodatage> [--dry-run]
    .venv/bin/python -m local_llm_adk.skillforge_moa.promote --list

Un élément n'est promu dans `moa_repo/` (versionné dans git) que s'il a passé la vérification structurelle du run,
la re-vérification ici (en-tête du skill ; AST + imports + auto-test du tool) et le scan anti-fuite complet
(`leak_scan.py --fail-on HIGH`), qui charge les corpus de benchmark et ne tourne donc jamais dans le système évalué.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from local_llm_adk.skillforge_moa.config import REPO_ROOT, load_config
from local_llm_adk.skillforge_moa.forging import verify_forged_skill
from local_llm_adk.skillforge_moa.skills import SkillError, SkillRepository, parse_skill_text
from local_llm_adk.skillforge_moa.toolforge_bridge import ToolRepository

LEAK_SCAN = REPO_ROOT / ".agents" / "skills" / "moa-scientific-rigor" / "scripts" / "leak_scan.py"
ARCH_CFG = "local_llm_adk/architectures/configs/topo_adk_skillforge_moa.json"


def leak_clean(path: Path) -> bool:
    p = subprocess.run([sys.executable, str(LEAK_SCAN), "--paths", str(path), "--fail-on", "HIGH", "--min-severity", "HIGH"],
                       cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    return p.returncode == 0


def promote_session(session: str, dry_run: bool = False) -> Dict[str, Any]:
    cfg = load_config(ARCH_CFG)
    qroot = cfg.repo_path(str(cfg.get("quarantine.root", "quarantine"))) / session
    if not qroot.is_dir():
        raise SystemExit(f"session de quarantaine absente : {qroot}")
    report: Dict[str, Any] = {"session": session, "skills": [], "tools": [], "jtms": [], "dry_run": dry_run,
                              "at": datetime.datetime.now().isoformat(timespec="seconds")}
    repo = SkillRepository(cfg.repo_dir, allow_quarantine=False)
    for f in sorted((qroot / "skills").glob("*/SKILL.md")):
        prov = json.loads((f.parent / "provenance.json").read_text(encoding="utf-8")) if (f.parent / "provenance.json").is_file() else {}
        rec = {"name": f.parent.name, "promoted": False}
        try:
            sk = parse_skill_text(f.read_text(encoding="utf-8"), f, "quarantine")
            ok, reason = verify_forged_skill(sk, cfg)
        except SkillError as e:
            ok, reason = False, str(e)
        if ok and repo.has(sk.name):
            ok, reason = False, "nom déjà présent dans le dépôt"
        if ok and not prov.get("verified"):
            ok, reason = False, "non vérifié pendant le run"
        if ok and not leak_clean(f):
            ok, reason = False, "scan anti-fuite en échec"
        rec.update({"ok": ok, "reason": reason})
        if ok and not dry_run:
            dst = cfg.repo_dir / "skills" / sk.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / "SKILL.md")
            (dst / "PROVENANCE.json").write_text(json.dumps({**prov, "promoted_from": session}, ensure_ascii=False, indent=2), encoding="utf-8")
            rec["promoted"] = True
        report["skills"].append(rec)
    tools = ToolRepository(cfg, allow_quarantine=False)
    reg_path = tools.registry_path
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for f in sorted((qroot / "tools").glob("*/tool.py")):
        prov = json.loads((f.parent / "provenance.json").read_text(encoding="utf-8")) if (f.parent / "provenance.json").is_file() else {}
        ok, reason, meta = tools.verify_source(f.read_text(encoding="utf-8"))
        name = str(meta.get("name") or f.parent.name)
        if ok and tools.has(name):
            ok, reason = False, "nom déjà présent dans le dépôt"
        if ok and not leak_clean(f):
            ok, reason = False, "scan anti-fuite en échec"
        rec = {"name": name, "ok": ok, "reason": reason, "promoted": False}
        if ok and not dry_run:
            dst = reg_path.parent / "forged" / f"{name}.py"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            reg.setdefault("forged", {})[name] = {"file": f"forged/{name}.py", "description": meta.get("description", ""),
                                                  "params": meta.get("params", {}), "sha256": prov.get("sha256"),
                                                  "promoted_from": session}
            rec["promoted"] = True
        report["tools"].append(rec)
    if not dry_run and any(t["promoted"] for t in report["tools"]):
        reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for f in sorted((qroot / "jtms").glob("*.json")):
        ok = leak_clean(f)
        rec = {"name": f.name, "ok": ok, "promoted": False}
        if ok and not dry_run:
            dst = cfg.repo_path(str(cfg.require("jtms.snapshot_dir"))) / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            rec["promoted"] = True
        report["jtms"].append(rec)
    if not dry_run:
        (qroot / "PROMOTION.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(ARCH_CFG)
    qbase = cfg.repo_path(str(cfg.get("quarantine.root", "quarantine")))
    if a.list or not a.session:
        for d in sorted(p for p in qbase.glob("*") if p.is_dir()):
            counts = {k: len(list((d / k).glob("*"))) if (d / k).is_dir() else 0 for k in ("skills", "tools", "jtms")}
            print(d.name, counts, "(promu)" if (d / "PROMOTION.json").is_file() else "")
        return 0
    print(json.dumps(promote_session(a.session, a.dry_run), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
