#!/usr/bin/env python3
"""
Pre-Flight Validator & Formatter for Co-Scientist Research Queries
------------------------------------------------------------------
Audits a proposed Co-Scientist tournament configuration against the 8 golden rules
extracted from the official archives in `local_llm_adk/research-docs/`.

Calculates a Co-Scientist Readiness Score (out of 100) and prints actionable feedback.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple


def audit_coscientist_query(config: Dict[str, Any]) -> Tuple[int, List[Dict[str, Any]]]:
    checks = []
    total_score = 0

    title = config.get("title", "").strip()
    goal = config.get("goal", "").strip()
    attributes = config.get("attributes", [])
    attr_names = [a.get("name", "") for a in attributes if isinstance(a, dict)]
    preferences = config.get("preferences", [])

    # 1. Title Quality (10 pts)
    title_ok = len(title) > 25 and (":" in title or "via" in title.lower() or "for" in title.lower())
    checks.append({
        "rule": "1. Titre Perforant & Explicite",
        "description": "Le titre doit être concis (>25 car.), expliciter le domaine et au moins un mécanisme clé.",
        "passed": title_ok,
        "points": 10 if title_ok else 0,
        "max": 10,
    })

    # 2. Trilemma / Dialectical Conflict (20 pts)
    trilemma_ok = (
        "trilemma" in goal.lower() or "dilemma" in goal.lower() or
        ("1." in goal and "2." in goal and "3." in goal)
    )
    checks.append({
        "rule": "2. Décomposition en Trilemme Dialectique",
        "description": "Le Goal doit formaliser un conflit à 3 tensions numérotées (1, 2, 3) empêchant une solution triviale.",
        "passed": trilemma_ok,
        "points": 20 if trilemma_ok else 0,
        "max": 20,
    })

    # 3. Explicit Anti-Novelty Clause (15 pts)
    anti_novelty_ok = (
        "examples of not truly novel ideas" in goal.lower() or
        "scored down" in goal.lower() or
        "lack novelty" in goal.lower()
    )
    checks.append({
        "rule": "3. Clause d'Anti-Nouveauté Formelle",
        "description": "Le Goal doit interdire explicitement les contre-exemples naïfs (tuyaux séquentiels, simple vote).",
        "passed": anti_novelty_ok,
        "points": 15 if anti_novelty_ok else 0,
        "max": 15,
    })

    # 4. Multi-Paradigm Attributes (15 pts)
    has_p1 = "Pattern 1" in attr_names
    has_p2 = "Pattern 2" in attr_names
    has_synergy = "Synergy" in attr_names
    multi_p_ok = has_p1 and has_p2 and has_synergy
    checks.append({
        "rule": "4. Attributs Multi-Paradigmes (Pattern 1, Pattern 2, Synergy)",
        "description": "Les attributs doivent extraire au moins 2 patrons distincts et noter leur synergie non-linéaire (1-5).",
        "passed": multi_p_ok,
        "points": 15 if multi_p_ok else 0,
        "max": 15,
    })

    # 5. Local Hardware Grounding (15 pts)
    hw_text = (goal + " " + " ".join(str(p) for p in preferences)).lower()
    hw_ok = any(term in hw_text for term in ["apple silicon", "metal", "mps", "unified memory", "local", "edge", "ram"])
    checks.append({
        "rule": "5. Ancrage Matériel Frugal (Edge / Local Silicon)",
        "description": "Le prompt ou les préférences doivent contraindre l'exécution aux ressources locales (Metal MPS, RAM unifiée).",
        "passed": hw_ok,
        "points": 15 if hw_ok else 0,
        "max": 15,
    })

    # 6. Non-Monotonic Truth Maintenance & Rollback (10 pts)
    nm_text = hw_text
    nm_ok = any(term in nm_text for term in ["non-monotonic", "truth maintenance", "jtms", "atms", "rollback", "revis", "invalidation", "ast"])
    checks.append({
        "rule": "6. Maintien de Vérité & Révision Non-Monotone",
        "description": "Prise en compte de la correction d'erreurs en vol ou de l'invalidation de prémisses sans régénération totale.",
        "passed": nm_ok,
        "points": 10 if nm_ok else 0,
        "max": 10,
    })

    # 7. Asymptotic & Structural Guarantees (10 pts)
    struct_ok = any(term in goal.lower() for term in ["state machine", "mathematically", "lifecycle", "formal", "o(", "protocol"])
    checks.append({
        "rule": "7. Formalisme Algorithmique & Garanties Asymptotiques",
        "description": "Exigence explicite de formalisme mathématique, d'automate à états finis ou de complexité algorithmique.",
        "passed": struct_ok,
        "points": 10 if struct_ok else 0,
        "max": 10,
    })

    # 8. Architecture Naming & Acronym Clause (5 pts)
    name_ok = any("name" in str(p).lower() and ("acronym" in str(p).lower() or "distinct" in str(p).lower()) for p in preferences)
    checks.append({
        "rule": "8. Consigne d'Attribution de Nom & Acronyme",
        "description": "Les préférences doivent forcer les candidats à proposer un nom et un acronyme mémorables.",
        "passed": name_ok,
        "points": 5 if name_ok else 0,
        "max": 5,
    })

    total_score = sum(c["points"] for c in checks)
    return total_score, checks


def main():
    parser = argparse.ArgumentParser(description="Co-Scientist Query Pre-Flight Validator")
    parser.add_argument("--file", "-f", help="Path to tournament JSON config file")
    args = parser.parse_args()

    if not args.file:
        print("Usage: python validate_and_format_query.py --file <path_to_config.json>")
        sys.exit(1)

    if not os.path.exists(args.file):
        print(f"Error: File '{args.file}' not found.")
        sys.exit(1)

    with open(args.file, "r", encoding="utf-8") as f:
        config = json.load(f)

    score, checks = audit_coscientist_query(config)

    print("=" * 80)
    print("🔬 AUDIT PRE-FLIGHT DE CONFIGURATION CO-SCIENTIST (IDEAFORGE)")
    print(f"   Fichier Source : {args.file}")
    print(f"   Titre Proposé  : {config.get('title', 'N/A')[:65]}")
    print("=" * 80)

    for c in checks:
        badge = "✅ PASS" if c["passed"] else "❌ FAIL"
        print(f"{badge} [{c['points']:2d}/{c['max']:2d} pts] {c['rule']}")
        if not c["passed"]:
            print(f"     💡 Recommandation: {c['description']}")

    print("-" * 80)
    print(f"🎯 SCORE DE CONFORMITÉ CO-SCIENTIST : {score} / 100")
    if score >= 90:
        print("🏆 EXCELLENT : La configuration est prête pour soumission avec fort potentiel Elo (> 2 000).")
    elif score >= 70:
        print("⚠️ MOYEN : La configuration est recevable mais risque d'engendrer des idées incrémentales.")
    else:
        print("❌ INSUFFISANT : Risque élevé d'effondrement du tournoi ou de rejet par le jury LLM.")
    print("=" * 80)


if __name__ == "__main__":
    main()
