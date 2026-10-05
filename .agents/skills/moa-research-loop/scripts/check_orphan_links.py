#!/usr/bin/env python3
"""Détecte les liens locaux orphelins (cible inexistante) dans les .md du dépôt.

Couvre : liens Markdown [txt](cible) et images ![](cible), cibles file:///abs, chemins relatifs
au fichier, ou relatifs à la racine. Ignore http(s), mailto, ancres pures, placeholders (<…>, YYYY).
Usage : python check_orphan_links.py [--json out.json] [racine]
"""
import json
import os
import re
import sys
from urllib.parse import unquote

ROOT = os.path.abspath(sys.argv[-1]) if len(sys.argv) > 1 and not sys.argv[-1].endswith(".json") and sys.argv[-1] != "--json" else os.getcwd()
SKIP_DIRS = {".git", ".venv", "node_modules", "llama.cpp", "_version", "models", "__pycache__", ".pytest_cache", "traces", "llama.cpp-upstream"}
LINK_RE = re.compile(r"!?\[(?:[^\]\[]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")


def md_files():
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith(".md"):
                yield os.path.join(d, f)


def resolve(src, target):
    t = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not t:
        return None
    if t.startswith("file://"):
        return t[len("file://"):]
    if re.match(r"^[a-z][a-z0-9+.-]*:", t):  # http:, mailto:, conversation:, etc.
        return None
    if any(p in t for p in ("<", ">", "YYYY", "{", "}", "*")):
        return None
    if t.startswith("/"):
        return t
    cand = os.path.normpath(os.path.join(os.path.dirname(src), t))
    return cand


def main():
    broken = []
    for f in md_files():
        try:
            txt = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        in_code = False
        for ln, line in enumerate(txt.splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in LINK_RE.finditer(line):
                p = resolve(f, m.group(1))
                if p and not os.path.exists(p):
                    broken.append({"file": os.path.relpath(f, ROOT), "line": ln, "target": m.group(1)})
    for b in broken:
        print(f"{b['file']}:{b['line']}  →  {b['target']}")
    print(f"\n{len(broken)} lien(s) orphelin(s) dans {len({b['file'] for b in broken})} fichier(s)")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        json.dump(broken, open(out, "w"), ensure_ascii=False, indent=1)
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
