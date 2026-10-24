#!/usr/bin/env python3
"""Audit, build, verify, and publish the single-page MoA research article to Google Cloud Storage.

Usage:
    .venv/bin/python .agents/skills/cloud-storage-article-publisher/scripts/publish_article.py --audit
    .venv/bin/python .agents/skills/cloud-storage-article-publisher/scripts/publish_article.py --build-only
    .venv/bin/python .agents/skills/cloud-storage-article-publisher/scripts/publish_article.py --publish
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SITE_BUILD = ROOT / "site" / "build_site.py"
SITE_TEMPLATE_FR = ROOT / "site" / "template.html"
SITE_TEMPLATE_EN = ROOT / "site" / "template_en.html"
DIST_INDEX_FR = ROOT / "site" / "dist" / "index.html"
DIST_INDEX_FR_ALIAS = ROOT / "site" / "dist" / "index_fr.html"
DIST_INDEX_EN = ROOT / "site" / "dist" / "index_en.html"
DIST_PODCAST = ROOT / "site" / "dist" / "podcast_statut_projet.mp3"
AST_VALIDATE = ROOT / ".agents" / "skills" / "python-ast-guard" / "scripts" / "ast_validate.py"
RAPPORT_INDEX_SCRIPT = ROOT / "build_rapport_index.py"

DEFAULT_BUCKET = os.environ.get("BUCKET", "gs://customer-demo-01-moa-research")
DEFAULT_PROJECT = os.environ.get("GCP_PROJECT", "customer-demo-01")
DEFAULT_ACCOUNT = os.environ.get("GCLOUD_ACCOUNT", "julien-dev@julienmiquel.altostrat.com")


def _gcloud_env() -> dict[str, str]:
    """Return environment with mandatory Data Cloud resource attribution."""
    env = dict(os.environ)
    cur = env.get("CLOUDSDK_METRICS_ENVIRONMENT", "").strip()
    tag = "datacloud.antigravity"
    if tag not in cur.split():
        env["CLOUDSDK_METRICS_ENVIRONMENT"] = f"{cur} {tag}".strip() if cur else tag
    return env


def load_site_docs() -> list[tuple[str, str, str, str]]:
    """Dynamically load DOCS from site/build_site.py."""
    if str(SITE_BUILD.parent) not in sys.path:
        sys.path.insert(0, str(SITE_BUILD.parent))
    spec = importlib.util.spec_from_file_location("site_build", SITE_BUILD)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossible de charger {SITE_BUILD}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(getattr(mod, "DOCS", []))


def audit_docs(validate_markdown: bool = True) -> dict[str, object]:
    """Check that all DOCS in site/build_site.py exist, pass AST/link validation, and list unindexed recent reports."""
    docs = load_site_docs()
    missing_files: list[str] = []
    doc_paths: set[str] = set()

    for doc_id, _group, _label, rel in docs:
        doc_paths.add(rel)
        p = ROOT / rel
        if not p.exists():
            missing_files.append(f"{doc_id}: {rel}")

    if missing_files:
        raise FileNotFoundError(f"Fichiers manquants dans DOCS : {missing_files}")

    if validate_markdown:
        py = str(ROOT / ".venv" / "bin" / "python")
        # Validate all reports created under the v2 relative-link & Mermaid-prefix rules (2026-10-19+)
        v2_docs = [
            str(ROOT / rel)
            for _, _, _, rel in docs
            if Path(rel).name.startswith("2026-") and Path(rel).name >= "2026-10-19"
        ]
        if v2_docs:
            cmd = [py, str(AST_VALIDATE)] + v2_docs
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Échec de validation ast_validate.py sur les documents récents de DOCS :\n{res.stdout}\n{res.stderr}"
                )

    # Identify recent synthesis reports in output/ not yet listed in DOCS
    output_dir = ROOT / "output"
    recent_unlisted: list[str] = []
    for md_file in sorted(output_dir.glob("2026-10-*.md"), reverse=True):
        rel = f"output/{md_file.name}"
        if rel not in doc_paths:
            recent_unlisted.append(rel)

    return {
        "total_docs_in_site": len(docs),
        "top_5_docs": [{"id": d[0], "group": d[1], "path": d[3]} for d in docs[:5]],
        "recent_unlisted_reports": recent_unlisted[:10],
    }


def _verify_single_html(path: Path, docs: list[tuple[str, str, str, str]]) -> dict[str, object]:
    """Verify integrity of a generated HTML file (FR or EN)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} n'a pas été généré.")
    html_text = path.read_text(encoding="utf-8")
    size_bytes = path.stat().st_size

    # 1. Check for missing images ([image : ...])
    missing_imgs = re.findall(r'title="image absente">\[image\s*:\s*([^\]]+)\]', html_text)
    if missing_imgs:
        raise RuntimeError(f"Images absentes détectées dans {path} : {missing_imgs}")

    # 2. Check that all DOCS sections exist in the generated HTML
    missing_sections = [doc_id for doc_id, _, _, _ in docs if f'id="{doc_id}"' not in html_text]
    if missing_sections:
        raise RuntimeError(f"Sections manquantes dans {path} : {missing_sections}")

    # 3. Verify zero family-assistant references
    fam_hits = re.findall(r"familial|FamilyBench", html_text, flags=re.I)
    if fam_hits:
        raise RuntimeError(f"Références 'familial/FamilyBench' détectées dans {path} ({len(fam_hits)} occurrences)")

    # 4. Verify interactive glossary JSON parses cleanly
    m_gloss = re.search(r'<script id="glossary-data" type="application/json">(.*?)</script>', html_text, flags=re.S)
    if not m_gloss:
        raise RuntimeError(f"Bloc #glossary-data manquant dans {path}")
    glossary_obj = json.loads(m_gloss.group(1))
    tip_count = len(re.findall(r'class="[^"]*\bterm-tip\b[^"]*"', html_text))
    inlined_webp_count = len(re.findall(r'src="data:image/webp;base64,', html_text))

    return {
        "file": str(path.relative_to(ROOT)),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 1),
        "inlined_webp_images": inlined_webp_count,
        "glossary_terms": len(glossary_obj),
        "interactive_term_tips": tip_count,
        "missing_images": 0,
        "family_refs": 0,
    }


def build_and_verify_html() -> dict[str, object]:
    """Run build_rapport_index.py and site/build_site.py, then verify FR and EN HTML integrity."""
    py = str(ROOT / ".venv" / "bin" / "python")

    # 1. Keep _rapport_index.md up to date
    subprocess.run([py, str(RAPPORT_INDEX_SCRIPT)], cwd=ROOT, check=True)

    # 2. Build site/dist/index.html (FR), site/dist/index_fr.html (FR), and site/dist/index_en.html (EN)
    build_res = subprocess.run([py, str(SITE_BUILD)], cwd=ROOT, capture_output=True, text=True, check=True)

    docs = load_site_docs()
    fr_info = _verify_single_html(DIST_INDEX_FR, docs)
    en_info = _verify_single_html(DIST_INDEX_EN, docs)

    return {
        "build_stdout": build_res.stdout.strip(),
        "docs_count": len(docs),
        "fr": fr_info,
        "en": en_info,
    }


def verify_gcp_auth(account: str) -> str:
    """Verify that gcloud has active credentials before attempting GCS operations."""
    res = subprocess.run(
        ["gcloud", "auth", "list", "--format=json"],
        cwd=ROOT,
        env=_gcloud_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    accounts = json.loads(res.stdout or "[]")
    if not accounts:
        raise RuntimeError(
            "Aucun compte GCP authentifié. Exécutez `gcloud auth login` et `gcloud auth application-default login`."
        )
    known = {a.get("account", "") for a in accounts}
    if account not in known:
        active = next((a.get("account", "") for a in accounts if a.get("status") == "ACTIVE"), "")
        if not active:
            raise RuntimeError(f"Compte {account} introuvable dans gcloud auth list ({known}).")
        return active
    return account


def publish_to_gcs(bucket: str, project: str, account: str, upload_podcast: bool = False) -> dict[str, object]:
    """Upload FR (index.html, index_fr.html) and EN (index_en.html) editions to the target GCS bucket."""
    effective_account = verify_gcp_auth(account)
    bucket_uri = bucket.rstrip("/")
    targets = [
        (DIST_INDEX_FR, f"{bucket_uri}/index.html"),
        (DIST_INDEX_FR_ALIAS, f"{bucket_uri}/index_fr.html"),
        (DIST_INDEX_EN, f"{bucket_uri}/index_en.html"),
    ]

    for local_file, remote_uri in targets:
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                f"--account={effective_account}",
                f"--project={project}",
                f"--billing-project={project}",
                str(local_file),
                remote_uri,
                "--content-type=text/html; charset=utf-8",
                "--cache-control=no-cache, max-age=0",
            ],
            cwd=ROOT,
            env=_gcloud_env(),
            check=True,
        )

    if upload_podcast and DIST_PODCAST.exists():
        subprocess.run(
            [
                "gcloud",
                "storage",
                "cp",
                f"--account={effective_account}",
                f"--project={project}",
                f"--billing-project={project}",
                str(DIST_PODCAST),
                f"{bucket_uri}/",
                "--cache-control=public, max-age=3600",
            ],
            cwd=ROOT,
            env=_gcloud_env(),
            check=True,
        )

    ls_res = subprocess.run(
        [
            "gcloud",
            "storage",
            "ls",
            "-l",
            f"--account={effective_account}",
            f"--project={project}",
            f"--billing-project={project}",
            f"{bucket_uri}/index*.html",
        ],
        cwd=ROOT,
        env=_gcloud_env(),
        capture_output=True,
        text=True,
        check=True,
    )

    bucket_name = bucket_uri.replace("gs://", "")
    return {
        "bucket": bucket_uri,
        "project": project,
        "account": effective_account,
        "public_console_url_fr": f"https://storage.cloud.google.com/{bucket_name}/index.html",
        "public_console_url_fr_alias": f"https://storage.cloud.google.com/{bucket_name}/index_fr.html",
        "public_console_url_en": f"https://storage.cloud.google.com/{bucket_name}/index_en.html",
        "remote_ls": ls_res.stdout.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build, verify, and publish the Cloud Storage MoA article.")
    parser.add_argument("--audit", action="store_true", help="Audit DOCS and recent reports without building.")
    parser.add_argument("--build-only", action="store_true", help="Audit and build site/dist/index.html without GCS upload.")
    parser.add_argument("--publish", action="store_true", help="Audit, build, verify, and upload to Cloud Storage.")
    parser.add_argument("--include-podcast", action="store_true", help="Also upload podcast_statut_projet.mp3 to GCS.")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help=f"Target GCS bucket (default: {DEFAULT_BUCKET})")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help=f"GCP project (default: {DEFAULT_PROJECT})")
    parser.add_argument("--account", default=DEFAULT_ACCOUNT, help=f"GCP account (default: {DEFAULT_ACCOUNT})")
    args = parser.parse_args()

    if not (args.audit or args.build_only or args.publish):
        args.publish = True

    summary: dict[str, object] = {}
    summary["audit"] = audit_docs(validate_markdown=True)

    if args.build_only or args.publish:
        summary["build"] = build_and_verify_html()

    if args.publish:
        summary["publish"] = publish_to_gcs(
            bucket=args.bucket,
            project=args.project,
            account=args.account,
            upload_podcast=args.include_podcast,
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
