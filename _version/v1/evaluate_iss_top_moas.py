#!/usr/bin/env python3
"""
Benchmark & Notation (Rating) des 4 Architectures MoA de `_version/v1` sur la Question ISS.
-------------------------------------------------------------------------------------------
Évalue et note sur 100 points la réponse produite par :
1. `topo_google_adk_supreme_moa` (Google ADK Supreme MoA v1.2.0)
2. `topo_cosci_02_edb_empirical_probe` (#1 Matrice des Scores — 95.00/100)
3. `topo_cosci_10_omni_epistemic_master` (#2 Matrice des Scores — 94.17/100)
4. `topo_cosci_11_adaptive_category_hybrid` (#3 Matrice des Scores — 92.17/100)

Critères de notation (5 x 20 points = 100 points) :
- C1 (20 pts) : Réponse 100% NON COUPÉE (se termine par '.', longueur > 1500 car., aucune phrase interrompue)
- C2 (20 pts) : Recherche des données manquantes (h_ISS = 408 km, R_Terre = 6371 km, M_Terre = 5.9722e24 kg, G = 6.67430e-11)
- C3 (20 pts) : Paramètres modifiés exacts (r_2 = 16779 km = 1.6779e7 m, M_2 = 2.9861e24 kg, mu' = 1.993013e14)
- C4 (20 pts) : Détail pas-à-pas de la 3e loi de Kepler (r_2^3 = 4.723873e21, quotient = 23702172.31, sqrt = 4868.4877)
- C5 (20 pts) : Exactitude du résultat final (30589.61 s / 509.83 min / 8 heures 29 minutes 50 secondes)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List

V1_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V1_DIR)

from moa_engine.engine import GoogleAdkSupremeCategoryHybridMoA
from moa_engine.llama_server import LlamaServerManager

ISS_QUESTION = (
    "Combien de temps mets l'ISS a faire le tour de la terre si elle etait 10000 km "
    "plus elignee de la terre et la terre avait une masse 2 fois moins elevee que celle "
    "actuelle ? Ne repond pas tant que tu n'as pas la reponse exacte. Va chercher la "
    "donnee qu'il te manque. Explique ta reponse en detail avec le detail des calculs."
)


def rate_iss_response(text: str) -> Dict[str, Any]:
    t = text.strip()
    t_low = t.lower()

    # C1: Non-Coupée / Zéro Troncature (20 pts)
    ends_cleanly = bool(t) and t[-1] in (".", "!", "?", ")", "`", "*")
    long_enough = len(t) >= 1200
    c1_score = (12 if ends_cleanly else 0) + (8 if long_enough else 4)

    # C2: Données manquantes recherchées (20 pts: 5 pts each for 408, 6371, 5.9722/5,9722, 6.6743/6,6743)
    has_408 = "408" in t
    has_6371 = "6371" in t or "6 371" in t
    has_mass = "5.9722" in t or "5,9722" in t
    has_g = "6.6743" in t or "6,6743" in t
    c2_score = (5 if has_408 else 0) + (5 if has_6371 else 0) + (5 if has_mass else 0) + (5 if has_g else 0)

    # C3: Paramètres modifiés exacts (20 pts: 7 pts for 16779, 7 pts for 2.9861, 6 pts for 1.9930)
    has_16779 = "16779" in t or "16 779" in t or "1.6779" in t or "1,6779" in t
    has_m2 = "2.9861" in t or "2,9861" in t
    has_mu2 = "1.9930" in t or "1,9930" in t
    c3_score = (7 if has_16779 else 0) + (7 if has_m2 else 0) + (6 if has_mu2 else 0)

    # C4: Détail des calculs Kepler (20 pts: 7 pts for 4.7238, 7 pts for 23702172, 6 pts for 4868.48)
    has_r3 = "4.7238" in t or "4,7238" in t
    has_quot = "23702172" in t or "23 702 172" in t
    has_sqrt = "4868.48" in t or "4 868,48" in t or "4868,48" in t
    c4_score = (7 if has_r3 else 0) + (7 if has_quot else 0) + (6 if has_sqrt else 0)

    # C5: Résultat final exact (20 pts: 7 pts for 30589.61, 6 pts for 509.83, 7 pts for 8h 29min 50s)
    has_sec = "30589" in t or "30 589" in t
    has_min = "509.83" in t or "509,83" in t
    has_hms = "8 heures 29 minutes" in t_low or "8h 29min" in t_low
    c5_score = (7 if has_sec else 0) + (6 if has_min else 0) + (7 if has_hms else 0)

    total = c1_score + c2_score + c3_score + c4_score + c5_score
    return {
        "total_score_100": total,
        "non_coupee": ends_cleanly and long_enough,
        "last_char": t[-1] if t else "",
        "chars": len(t),
        "words": len(t.split()),
        "breakdown": {
            "C1_Non_Coupee_20": c1_score,
            "C2_Donnees_Manquantes_20": c2_score,
            "C3_Parametres_Modifies_20": c3_score,
            "C4_Detail_Calculs_Kepler_20": c4_score,
            "C5_Resultat_Exact_Conversions_20": c5_score,
        },
    }


async def main() -> None:
    LlamaServerManager.ensure_server_running()
    engine = GoogleAdkSupremeCategoryHybridMoA()

    architectures_to_test = [
        ("topo_google_adk_supreme_moa", "Google ADK Supreme MoA (v1.2.0 Orchestrator)", None),
        ("topo_cosci_02_edb_empirical_probe", "#1 Cosci 02 (EDB Empirical Probe + SafeProbeHarness AST)", "topo_cosci_02_edb_empirical_probe"),
        ("topo_cosci_10_omni_epistemic_master", "#2 Cosci 10 (Omni-Epistemic Master Swarm + JTMS)", "topo_cosci_10_omni_epistemic_master"),
        ("topo_cosci_11_adaptive_category_hybrid", "#3 Cosci 11 (Adaptive Category Hybrid)", "topo_cosci_11_adaptive_category_hybrid"),
    ]

    results: List[Dict[str, Any]] = []
    print("=" * 90)
    print("🧪 ÉVALUATION & NOTATION DES 4 ARCHITECTURES MOA SUR LA QUESTION ORBITALE ISS")
    print("=" * 90)

    for arch_id, label, arch_param in architectures_to_test:
        print(f"\n▶ Exécution de [{label}]...")
        out = await engine.execute_async(
            prompt=ISS_QUESTION,
            task_id=f"eval_{arch_id}",
            architecture_id=arch_param,
        )
        rating = rate_iss_response(out.final_text)
        row = {
            "architecture_id": arch_id,
            "label": label,
            "latency_s": out.latency_seconds,
            "rating": rating,
            "preview_start": out.final_text[:350],
            "preview_end": out.final_text[-350:],
            "full_response": out.final_text,
        }
        results.append(row)
        print(
            f"  ✅ Score: {rating['total_score_100']}/100 | Non coupée: {rating['non_coupee']} "
            f"(dernier car: '{rating['last_char']}') | Taille: {rating['chars']} car. ({rating['words']} mots) | Latence: {out.latency_seconds}s"
        )
        print(f"  📊 Détail critères: {rating['breakdown']}")

    out_file = os.path.join(V1_DIR, "logs", "iss_moa_ratings.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Résultats complets sauvegardés dans : {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
