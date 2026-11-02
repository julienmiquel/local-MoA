#!/usr/bin/env python3
"""
Index Generator for all Research & Benchmark Reports.
------------------------------------------------------
Parses all .md reports across the project (root, output/, work/),
extracts metadata (title, dates, summary, category),
sorts them chronologically, and generates `_rapport_index.md` & `output/_rapport_index.md`.
"""

import datetime
import os
import re
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
ROOT_INDEX_PATH = os.path.join(BASE_DIR, "_rapport_index.md")
OUTPUT_INDEX_PATH = os.path.join(OUTPUT_DIR, "_rapport_index.md")

# Excluded paths / patterns
EXCLUDED_PATTERNS = [
    ".git", ".venv", "llama.cpp", "node_modules", "skills",
    "generated_apps", "traces", "moa_runs", "judge_cache",
    "_rapport_index.md", "README.md", "tutorial.md", "todo.md", "TODO.md"
]

# Convention de nommage (AGENTS.md « Nom et date des rapports ») : YYYY-MM-DD_HHMM_<sujet>.md + **Date**: YYYY-MM-DD HH:MM
# (v1 du 2026-09-27 : YYYY-MM-DD_<sujet>.md ; v2 du 2026-10-04 : heure et minute ajoutées pour simplifier le classement)
FILENAME_DATE_RE = re.compile(r"^([0-9]{4}-[0-9]{2}-[0-9]{2})_.+\.md$")
FILENAME_DATETIME_RE = re.compile(r"^([0-9]{4}-[0-9]{2}-[0-9]{2})_([0-2][0-9])([0-5][0-9])_.+\.(md|json)$")
HEADER_DATE_RE = re.compile(
    r"\*\*Date(?:\*\*\s*:|\s*:\s*\*\*)\s*([0-9]{4}-[0-9]{2}-[0-9]{2}(?: [0-9]{2}:[0-9]{2}(?::[0-9]{2})?)?)"
)
# Seuls les rapports créés à partir de cette date sont contrôlés (les anciens gardent leur nom : liens existants)
NAMING_CONVENTION_START = datetime.datetime(2026, 9, 27)
# Heure+minute exigées dans le nom pour les fichiers créés à partir de cet instant (convention v2)
NAMING_TIME_START = datetime.datetime(2026, 10, 4, 11, 15)
NAMING_EXEMPT = {"AGENTS.md", "GEMINI.md", "CLAUDE.md", "CHANGELOG.md", "CONTRIBUTING.md"}


def _clean_stem(name: str) -> str:
    stem = re.sub(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}_([0-2][0-9][0-5][0-9]_)?", "", name)
    stem = re.sub(r"_?20[0-9]{2}-?[0-9]{2}-?[0-9]{2}(_[0-9]{4,6})?", "", stem)
    return re.sub(r"^rapport_", "", stem) or "rapport"


def naming_issues(filepath: str, rel_path: str, content: str) -> List[str]:
    """Écarts à la convention pour un rapport créé depuis NAMING_CONVENTION_START (sinon [])."""
    base = os.path.basename(rel_path)
    if base in NAMING_EXEMPT:
        return []
    st = os.stat(filepath)
    created = datetime.datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_mtime))
    if created < NAMING_CONVENTION_START:
        return []
    issues = []
    if created >= NAMING_TIME_START:
        if not FILENAME_DATETIME_RE.match(base):
            issues.append(f"nom sans préfixe date+heure → renommer en {created:%Y-%m-%d_%H%M}_{_clean_stem(base[:-3])}.md")
    elif not FILENAME_DATE_RE.match(base):
        issues.append(f"nom sans préfixe de date → renommer en {created:%Y-%m-%d}_{_clean_stem(base[:-3])}.md")
    if not HEADER_DATE_RE.search(content):
        issues.append("en-tête « **Date**: YYYY-MM-DD HH:MM » absent ou non ISO")
    return issues


# JSON de résultats : même convention de nom (pas d'en-tête). Exemptés : internes des runs du harnais,
# traces, états/checkpoints/configs, jeux de données (hors périmètre output/ work/ racine).
JSON_EXEMPT_DIRS = {"moa_runs", "traces", "generated_apps", "judge_cache", "research", "configs", ".git", ".venv",
                    "node_modules", "llama.cpp", "llama.cpp-upstream", "_version", "models", "data", "skills", ".agents"}
JSON_EXEMPT_RE = re.compile(r"(state|checkpoint|config|lock|package(-lock)?|tsconfig|request)\b.*\.json$|^\.", re.I)
FILENAME_DATE_JSON_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}_.+\.json$")


def json_naming_issues() -> List[str]:
    """Liste « chemin : problème » pour les .json de résultats créés depuis NAMING_CONVENTION_START."""
    out = []
    for top in ("output", "work", ""):
        base_dir = os.path.join(BASE_DIR, top) if top else BASE_DIR
        if not os.path.isdir(base_dir):
            continue
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in JSON_EXEMPT_DIRS]
            if not top:
                dirs[:] = []  # racine : fichiers de premier niveau seulement
            for f in files:
                if not f.endswith(".json") or JSON_EXEMPT_RE.search(f):
                    continue
                full = os.path.join(root, f)
                st = os.stat(full)
                created = datetime.datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_mtime))
                if created < NAMING_CONVENTION_START:
                    continue
                if created >= NAMING_TIME_START:
                    if FILENAME_DATETIME_RE.match(f):
                        continue
                    want = f"{created:%Y-%m-%d_%H%M}_{_clean_stem(f[:-5])}.json"
                elif FILENAME_DATE_JSON_RE.match(f):
                    continue
                else:
                    want = f"{created:%Y-%m-%d}_{_clean_stem(f[:-5])}.json"
                out.append(f"{os.path.relpath(full, BASE_DIR)} : nom non conforme → "
                           f"renommer en {want} (et mettre à jour ses références)")
    return out

def is_report_file(rel_path: str) -> bool:
    for pattern in EXCLUDED_PATTERNS:
        if pattern in rel_path.split(os.sep):
            return False
    if not rel_path.endswith(".md"):
        return False
    # Only consider reports in output/, root, or work/
    if rel_path.startswith("output/") or rel_path.startswith("work/") or rel_path.count(os.sep) == 0:
        return True
    return False

def extract_report_metadata(filepath: str, rel_path: str) -> Dict[str, Any]:
    stat = os.stat(filepath)
    mtime = datetime.datetime.fromtimestamp(stat.st_mtime)
    
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # 1. Extract Title
    title = ""
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("# "):
            title = line[2:].strip()
            # Clean icons or tags if needed
            break
    if not title:
        title = os.path.basename(rel_path).replace(".md", "").replace("_", " ").title()

    # 2. Extract Date : préfixe du nom (convention YYYY-MM-DD_<sujet>.md), puis **Date**: YYYY-MM-DD, puis 1re date 2026, puis mtime
    date_str = ""
    name_match = FILENAME_DATE_RE.match(os.path.basename(rel_path))
    dt_match = FILENAME_DATETIME_RE.match(os.path.basename(rel_path))
    date_match = HEADER_DATE_RE.search(content)
    if dt_match:
        date_str = f"{dt_match.group(1)} {dt_match.group(2)}:{dt_match.group(3)}"
    elif name_match:
        date_str = name_match.group(1)
    elif date_match:
        date_str = date_match.group(1).strip()
    else:
        date_match2 = re.search(r"2026-[0-9]{2}-[0-9]{2}", content)
        if date_match2:
            date_str = date_match2.group(0)
        else:
            date_str = mtime.strftime("%Y-%m-%d %H:%M:%S")

    # 3. Extract Summary (First meaningful paragraph after headers)
    summary = ""
    paragraphs = re.split(r"\n\s*\n", content)
    for p in paragraphs:
        p_clean = p.strip()
        if not p_clean:
            continue
        if p_clean.startswith("#") or p_clean.startswith("```") or p_clean.startswith("---"):
            continue
        if p_clean.startswith("|") or p_clean.startswith("**Date**") or p_clean.startswith("**Author**"):
            continue
        # Clean markdown formatting for summary preview
        summary_clean = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", p_clean)
        summary_clean = summary_clean.replace("**", "").replace("*", "").replace("`", "").replace("\n", " ")
        if len(summary_clean) > 30:
            summary = summary_clean[:220] + ("..." if len(summary_clean) > 220 else "")
            break
            
    if not summary:
        summary = "Rapport technique et résultats expérimentaux d'évaluation multi-agents."

    # 4. Determine Category
    category = "Général & R&D"
    lower_path = rel_path.lower()
    lower_title = title.lower()
    if "cosci" in lower_path or "hbg" in lower_path or "h_bg" in lower_path or "h-bg" in lower_path or "200" in lower_path:
        category = "🚀 Co-Scientist Top-10 & H-BG-ToT (Génération 6)"
    elif "gemini_judge" in lower_path or "dual_judge" in lower_path or "juge" in lower_title:
        category = "⚖️ Audits Dual-Judge & Gemini Flash (Gold Standard)"
    elif "omni_01" in lower_path or "omni" in lower_path:
        category = "🌐 Famille Omni-Router & Aiguillage Sémantique (Génération 4)"
    elif "100_iterations" in lower_path or "collective" in lower_path or "traite" in lower_path or "master" in lower_path:
        category = "🧠 Intelligence Collective & Théorèmes de Lemmes (Génération 5)"
    elif "top9" in lower_path or "hybrids" in lower_path or "30_combina" in lower_path:
        category = "🏆 Grand Tournoi des Hybrides & Fast-Path (Génération 3)"
    elif "alpaca" in lower_path or "546" in lower_path or "cot" in lower_path or "109" in lower_path or "100_archi" in lower_path or "104" in lower_path or "108" in lower_path:
        category = "📊 Exploration Large-Scale 100+ Topologies MoA (Génération 1-2)"
    elif "vllm" in lower_path or "diffusion" in lower_path or "petits_modeles" in lower_path or "serving" in lower_path:
        category = "⚙️ Faisabilité Matérielle & Benchmarks Servage / Diffusion (Génération 0)"

    return {
        "rel_path": rel_path,
        "title": title,
        "date_str": date_str,
        "mtime": mtime,
        "summary": summary,
        "category": category,
        "size_kb": round(stat.st_size / 1024, 1),
        "naming_issues": naming_issues(filepath, rel_path, content),
    }


def build_index():
    all_reports: List[Dict[str, Any]] = []

    for root, dirs, files in os.walk(BASE_DIR):
        for f in files:
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, BASE_DIR)
            if is_report_file(rel_path):
                meta = extract_report_metadata(full_path, rel_path)
                all_reports.append(meta)

    # Sort reports chronologically by date string / mtime
    all_reports.sort(key=lambda x: (x["date_str"], x["mtime"]))

    lines = [
        "# 📚 Index Chronologique des Rapports de Recherche & Benchmarks",
        "",
        f"> **Dernière mise à jour automatique** : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"> **Total des rapports indexés** : {len(all_reports)} documents  ",
        "",
        "Ce document répertorie, résume et classe chronologiquement l'ensemble des rapports d'expérimentations, d'analyses comparatives et de benchmarks de Mixture of Agents (MoA) réalisés dans le projet.",
        "",
        "---",
        "",
        "## 🧭 Sommaire Thématique des Catégories",
        "",
        "1. [🚀 Co-Scientist Top-10 & H-BG-ToT (Génération 6)](#-co-scientist-top-10--h-bg-tot-génération-6)",
        "2. [🧠 Intelligence Collective & Théorèmes de Lemmes (Génération 5)](#-intelligence-collective--théorèmes-de-lemmes-génération-5)",
        "3. [🌐 Famille Omni-Router & Aiguillage Sémantique (Génération 4)](#-famille-omni-router--aiguillage-sémantique-génération-4)",
        "4. [🏆 Grand Tournoi des Hybrides & Fast-Path (Génération 3)](#-grand-tournoi-des-hybrides--fast-path-génération-3)",
        "5. [📊 Exploration Large-Scale 100+ Topologies MoA (Génération 1-2)](#-exploration-large-scale-100-topologies-moa-génération-1-2)",
        "6. [⚖️ Audits Dual-Judge & Gemini Flash (Gold Standard)](#️-audits-dual-judge--gemini-flash-gold-standard)",
        "7. [⚙️ Faisabilité Matérielle & Benchmarks Servage / Diffusion (Génération 0)](#️-faisabilité-matérielle--benchmarks-servage--diffusion-génération-0)",
        "8. [📑 Tous les Rapports par Ordre Chronologique Complet](#-tous-les-rapports-par-ordre-chronologique-complet)",
        "",
        "---",
        "",
        "## 📑 Tous les Rapports par Ordre Chronologique Complet",
        "",
        "| N° | Date | Rapport | Catégorie | Taille | Résumé Synthétique |",
        "|:---:|:---:|---|---|:---:|---|",
    ]

    for idx, r in enumerate(all_reports, 1):
        rel = r["rel_path"]
        title_link = f"[{r['title']}](file://{os.path.join(BASE_DIR, rel)})"
        lines.append(f"| {idx} | `{r['date_str'][:16]}` | **{title_link}**<br>`{rel}` | {r['category'].split(' ')[0]} {r['category'].split(' ')[1]} | {r['size_kb']} Ko | {r['summary']} |")

    # Group by category
    categories = [
        "🚀 Co-Scientist Top-10 & H-BG-ToT (Génération 6)",
        "🧠 Intelligence Collective & Théorèmes de Lemmes (Génération 5)",
        "🌐 Famille Omni-Router & Aiguillage Sémantique (Génération 4)",
        "🏆 Grand Tournoi des Hybrides & Fast-Path (Génération 3)",
        "📊 Exploration Large-Scale 100+ Topologies MoA (Génération 1-2)",
        "⚖️ Audits Dual-Judge & Gemini Flash (Gold Standard)",
        "⚙️ Faisabilité Matérielle & Benchmarks Servage / Diffusion (Génération 0)",
        "Général & R&D",
    ]

    for cat in categories:
        cat_reports = [r for r in all_reports if r["category"] == cat]
        if not cat_reports:
            continue
        lines.extend([
            "",
            "---",
            "",
            f"## {cat}",
            "",
        ])
        for r in cat_reports:
            rel = r["rel_path"]
            title_link = f"[{r['title']}](file://{os.path.join(BASE_DIR, rel)})"
            lines.extend([
                f"### 📄 {title_link}",
                f"- **Chemin** : [`{rel}`](file://{os.path.join(BASE_DIR, rel)})",
                f"- **Date** : `{r['date_str']}` | **Taille** : {r['size_kb']} Ko",
                f"- **Résumé Exécutif** : {r['summary']}",
                "",
            ])

    # Write files
    report_content = "\n".join(lines)
    with open(ROOT_INDEX_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)
    with open(OUTPUT_INDEX_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"✓ Index mis à jour avec succès ({len(all_reports)} rapports) :")
    print(f"  - {ROOT_INDEX_PATH}")
    print(f"  - {OUTPUT_INDEX_PATH}")

    bad = [f"{r['rel_path']} : {issue}" for r in all_reports for issue in r["naming_issues"]]
    bad += json_naming_issues()
    if bad:
        print(f"\n⚠ NOMMAGE : {len(bad)} écart(s) récent(s) à la convention YYYY-MM-DD_HHMM_<sujet>.md|.json "
              f"+ « **Date**: YYYY-MM-DD HH:MM » (AGENTS.md) — à corriger puis relancer ce script :")
        for line in bad:
            print(f"  - {line}")

if __name__ == "__main__":
    build_index()
