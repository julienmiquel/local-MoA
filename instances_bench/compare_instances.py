#!/usr/bin/env python3
"""
Agrégateur Comparatif Multi-Instances (Mac M1 Max 64 Go vs Mac 48 Go vs Linux)
==============================================================================
Prend en entrée 2 ou N fichiers JSON produits par `run_instance_benchmark.py`
et génère un rapport comparatif unifié (`comparatif_multi_instances.md`) :
  - Bande passante mémoire effective réelle (Gio/s) — Decode M1 Max vs Mac 48 Go
  - Scaling Prefill (`pp512` & `pp2048`) — Compute GPU M1 Max vs M4 Pro 48 Go
  - Latences et débits de bout en bout par modèle (`short_factual`, `code_swe`, `long_arch`, `draft-mtp`)
  - Verdict des 4 Paliers de Co-Résidence Simultanée (21 Gio → 29 Gio → 39 Gio Dual-MoE → 50 Gio Pack A)

Usage :
  python3 compare_instances.py output_instances/latest_m1max-64gb.json output_instances/latest_mac-48gb.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List


def load_run(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    hw = data["hardware"]
    label = f"{hw['profile']} ({hw['chip']}, {hw['total_ram_gib']} Gio)"
    data["_label"] = label
    return data


def build_comparison_markdown(runs: List[Dict[str, Any]]) -> str:
    md: List[str] = []
    md.append("# 🏆 Comparatif Empirique Multi-Instances : Mac M1 Max 64 Go vs Mac 48 Go\n")
    md.append(f"**Généré le :** {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    md.append(f"**Instances comparées :** {len(runs)}\n")

    # 1. Tableau matériel & bande passante mesurée
    headers = ["Caractéristique"] + [f"**{r['hardware']['profile']}**" for r in runs]
    md.append("## 1. Profil Matériel & Bande Passante Effective Mesurée\n")
    md.append("| " + " | ".join(headers) + " |")
    md.append("| :--- | " + " | ".join([":---:" for _ in runs]) + " |")

    rows_hw = [
        ("Hôte", [f"`{r['hardware']['hostname']}`" for r in runs]),
        ("Puce", [r["hardware"]["chip"] for r in runs]),
        ("OS", [r["hardware"]["os"] for r in runs]),
        ("RAM totale", [f"**{r['hardware']['total_ram_gib']} Gio**" for r in runs]),
        ("Working Set GPU / Utilisable", [f"**{r['hardware']['usable_working_set_gib']} Gio**" for r in runs]),
        ("Threads P-cores (`-t`)", [str(r["hardware"]["recommended_threads"]) for r in runs]),
        ("`iogpu.wired_limit_mb`", [str(r["hardware"]["iogpu_wired_limit_mb"]) for r in runs]),
        ("**Bande passante effective (`tg128`)**", [f"**`{r['calibrated_effective_bw_gib_s']} Gio/s`**" for r in runs]),
    ]
    for title, vals in rows_hw:
        md.append(f"| {title} | " + " | ".join(vals) + " |")

    # 2. Comparaison modèle par modèle (slot commun)
    all_slots: List[str] = []
    slot_titles: Dict[str, str] = {}
    for r in runs:
        for m in r.get("models", []):
            s = m["slot"]
            if s not in all_slots:
                all_slots.append(s)
                slot_titles[s] = m.get("title", s)

    md.append("\n---\n")
    md.append("## 2. Débit Prefill (`pp512` / `pp2048`) & Génération (`tg128`) par Modèle\n")
    col_hdr = ["Modèle (Slot)", "Métrique"] + [f"**{r['hardware']['profile']}**" for r in runs]
    md.append("| " + " | ".join(col_hdr) + " |")
    md.append("| :--- | :---: | " + " | ".join([":---:" for _ in runs]) + " |")

    for s in all_slots:
        per_run = [next((m for m in r.get("models", []) if m["slot"] == s and not m.get("skipped")), None) for r in runs]
        for metric_key, metric_lbl in (
            ("pp512_tps", "Prefill `pp512` (t/s)"),
            ("pp2048_tps", "Prefill `pp2048` (t/s)"),
            ("tg128_tps", "**Decode `tg128` (t/s)**"),
        ):
            cells = []
            for m in per_run:
                val = (m or {}).get("llama_bench", {}).get(metric_key)
                cells.append(f"**{val}**" if (val is not None and metric_key == "tg128_tps") else (str(val) if val is not None else "—"))
            if any(c != "—" for c in cells):
                md.append(f"| **{slot_titles[s]}** | {metric_lbl} | " + " | ".join(cells) + " |")

    # 3. Comparaison des 4 Paliers de Co-Résidence Multi-Serveurs
    md.append("\n---\n")
    md.append("## 3. Frontière 48 Go vs 64 Go — Échelle de Co-Résidence Simultanée\n")
    md.append("| Palier de Co-Résidence | " + " | ".join([f"**{r['hardware']['profile']}**" for r in runs]) + " |")
    md.append("| :--- | " + " | ".join([":---:" for _ in runs]) + " |")

    all_rungs: List[str] = []
    rung_titles: Dict[str, str] = {}
    for r in runs:
        for lr in r.get("coresidency_ladder", []):
            rid = lr["rung_id"]
            if rid not in all_rungs:
                all_rungs.append(rid)
                rung_titles[rid] = lr.get("title", rid)

    for rid in all_rungs:
        cells = []
        for r in runs:
            lr = next((x for x in r.get("coresidency_ladder", []) if x["rung_id"] == rid), None)
            if not lr:
                cells.append("—")
            elif lr["status"] == "pass":
                tps_str = ", ".join(f"{k.split('_')[-1]}:{v}" for k, v in lr["co_resident_decode_tps"].items())
                cells.append(f"✅ **PASS** (`{lr['total_phys_footprint_gib']} Gio`, `{tps_str} t/s`, tour chaud `{lr['round2_full_chain_s']} s`)")
            else:
                cells.append(f"❌ `{lr['status']}`")
        md.append(f"| **{rung_titles[rid]}** | " + " | ".join(cells) + " |")

    return "\n".join(md) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare les JSON multi-instances (M1 Max 64 Go vs Mac 48 Go)")
    parser.add_argument("json_files", nargs="+", help="Fichiers JSON générés par run_instance_benchmark.py")
    parser.add_argument("--out", default="output_instances/comparatif_multi_instances.md", help="Chemin du rapport Markdown")
    args = parser.parse_args()

    runs = [load_run(p) for p in args.json_files]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    md = build_comparison_markdown(runs)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[+] Rapport comparatif multi-instances généré : {args.out}")


if __name__ == "__main__":
    main()
