"""
High-Headroom Evaluation Suites for Code, Long-Form Documents & Complete Applications.
--------------------------------------------------------------------------------------
Provides clean Dev / Sealed-Holdout separation (skill `moa-scientific-rigor` G1 & G3) across
three high-headroom engineering and analytical domains:
  1. Complete Applications (`app_dev4` from `/prompts/*` vs sealed `app_holdout4`):
     Multi-subsystem runnable HTML5/Canvas/WebGL/WebAudio applications.
  2. Long-Form Documents (`longdoc_dev8` vs sealed `longdoc_holdout3`):
     Multi-chapter Science-Fiction fiction novellas, Eurozone macroeconomic reports,
     and deep systems engineering whitepapers.
  3. Multi-Function Code & Software Engineering (`code_dev8` vs `code_holdout8` / `complex_holdout10`):
     Real-world software engineering modules from `deepswe16` requiring AST-valid,
     self-tested implementations.

Unified Suites:
  - `complex_dev12`     : 4 Complete Apps (`prompts/*`) + 4 Long Docs + 4 Code/SWE tasks (Dev).
  - `complex_holdout10` : 4 Unseen Complete Apps + 3 Unseen Long Docs + 3 Unseen Code/SWE tasks
                          (Sealed Holdout with sha256 verification in `output/research/complex_holdout_seal.json`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = REPO_ROOT / "prompts"
DATA_DIR = REPO_ROOT / "data"
LONGFORM_FILE = DATA_DIR / "long_form_bench_sample.json"
COMPLEX_HOLDOUT_DATA_FILE = DATA_DIR / "perturbed" / "complex_holdout_v1.json"
COMPLEX_HOLDOUT_SEAL_FILE = REPO_ROOT / "output" / "research" / "complex_holdout_seal.json"

COMPLEX_DEV_SUITES = (
    "app_dev4",
    "longdoc_dev8",
    "code_dev8",
    "complex_dev12",
)
COMPLEX_SEALED_HOLDOUT_SUITES = (
    "complex_holdout10",
)

EXTENDED_LONGDOC_DEV_SPECS: List[Dict[str, Any]] = [
    {
        "id": "lf8:06_sf_fiction_novella",
        "domain": "Science-Fiction Narrative",
        "target_words": 2200,
        "instruction": (
            "Write a compelling, atmospheric Hard Science-Fiction novella titled 'The Lagrange Silence' "
            "structured into 4 complete chapters: (Chapter 1: Orbital Insertion at L2 & The Relativistic Drift Anomaly), "
            "(Chapter 2: Decoding the Cherenkov Telemetry inside the Cryo-Vault), "
            "(Chapter 3: Mutiny and Epistemic Dilemma Aboard the Telemetry Array), and "
            "(Chapter 4: The Causal Horizon Protocol & Final Transmission). "
            "Maintain consistent named characters (Dr. Elena Vance, Chief Engineer Kaelen Thorne, and the heuristic "
            "core 'Aethelgard'), rigorous orbital physics, vivid sensory prose, and complete narrative arcs in every chapter."
        ),
    },
    {
        "id": "lf8:07_eurozone_macro_report",
        "domain": "Eurozone Macroeconomics",
        "target_words": 2200,
        "instruction": (
            "Write an exhaustive, institutional-grade macroeconomic research report on the Euro Area titled "
            "'Monetary Policy Transmission, Sovereign Debt Sustainability, and Industrial Competitiveness in the Eurozone'. "
            "Structure the report into 4 rigorous analytical chapters: "
            "(1) ECB Monetary Transmission Channels, Taylor Rule Calibration, and Quantitative Tightening (PEPP/APP runoff), "
            "(2) Sovereign Bond Spreads (BTP-Bund), the Transmission Protection Instrument (TPI), and Reformed EU Fiscal Rules, "
            "(3) Core-Periphery Industrial Productivity Divergence, Energy Cost Shocks, and Capital Markets Union, and "
            "(4) Quantitative Stress-Test Scenarios (Stagflation vs Disinflationary Rebalancing) and Policy Recommendations. "
            "Include explicit macroeconomic identities, quantitative mechanisms, and comparative institutional analysis."
        ),
    },
    {
        "id": "lf8:08_compiler_runtime_treatise",
        "domain": "Systems & Compiler Architecture",
        "target_words": 2200,
        "instruction": (
            "Write a comprehensive technical treatise titled 'Designing a Deterministic Sandboxed Bytecode VM and "
            "Tracing JIT Compiler for Multi-Tenant Edge Compute'. Structure the treatise into 4 deep engineering chapters: "
            "(1) SSA Intermediate Representation (IR), Control-Flow Graph Dominance, and Type Specialization, "
            "(2) Linear-Scan Register Allocation, Deoptimization Guards, and On-Stack Replacement (OSR), "
            "(3) Capability-Based Memory Isolation, Arena Garbage Collection, and Deterministic Fuel Metering, and "
            "(4) Complete Reference Implementation in Python of a Bytecode Verifier and Linear-Scan Allocator with unit tests."
        ),
    },
]


def load_app_dev4_items() -> List[Dict[str, Any]]:
    """Loads the 4 complete application specifications from `/prompts/*.md`."""
    mapping = [
        ("app:05_retro_tetris", "05-retro-tetris-oneshot.md", "retro_tetris"),
        ("app:07_retro_mario_1", "07-retro-mario-1-oneshot.md", "retro_mario_1"),
        ("app:11_gta1_liberty_city", "11-gta1-oneshot.md", "gta1_liberty_city"),
        ("app:12_gta5_los_santos", "12-gta5-oneshot.md", "gta5_los_santos"),
    ]
    out: List[Dict[str, Any]] = []
    for idx, (item_id, filename, slug) in enumerate(mapping):
        p = PROMPTS_DIR / filename
        if not p.exists():
            raise FileNotFoundError(f"Missing application prompt file: {p}")
        raw_text = p.read_text(encoding="utf-8").strip()
        target_folder = f"output/generated_apps/{slug}"
        resolved_text = raw_text.replace("<TARGET_FOLDER>", target_folder)
        instruction = (
            f"{resolved_text}\n\n"
            "IMPORTANT DELIVERABLE REQUIREMENT: Provide the complete, self-contained, runnable HTML5/JavaScript/CSS "
            "application source code (all subsystems implemented without `// TODO` placeholders) inside a ```html "
            "code block so it can be executed directly in a headless browser and verified by `node --check`, "
            "accompanied by a concise architectural module summary."
        )
        out.append(
            {
                "id": item_id,
                "index": idx,
                "dataset": "prompts_complete_apps",
                "category": "COMPLETE_APP",
                "instruction": instruction,
                "reference": None,
                "expected_keywords": [],
                "target_folder": target_folder,
            }
        )
    return out


def load_longdoc_dev8_items() -> List[Dict[str, Any]]:
    """Loads the 5 `longform5` items + 3 extended long-document tasks (SF fiction, Eurozone report, Compiler treatise)."""
    out: List[Dict[str, Any]] = []
    raw_lf5 = json.loads(LONGFORM_FILE.read_text(encoding="utf-8"))
    for i, it in enumerate(raw_lf5):
        out.append(
            {
                "id": f"lf5:{it.get('id', i)}",
                "index": i,
                "dataset": "long_form_5",
                "category": f"LONG_FORM/{it.get('domain', '')}",
                "instruction": it["instruction"],
                "reference": None,
                "expected_keywords": [],
                "target_words": it.get("target_words", 2000),
            }
        )
    for j, spec in enumerate(EXTENDED_LONGDOC_DEV_SPECS, start=len(out)):
        out.append(
            {
                "id": spec["id"],
                "index": j,
                "dataset": "long_doc_extended",
                "category": f"LONG_FORM/{spec['domain']}",
                "instruction": spec["instruction"],
                "reference": None,
                "expected_keywords": [],
                "target_words": spec["target_words"],
            }
        )
    return out


def load_code_dev8_items() -> List[Dict[str, Any]]:
    """Loads the first 8 software engineering / code tasks from `deepswe16`."""
    from local_llm_adk.benchmarks.deepswe_dataset import DEEPSWE_MINI_16_SPECS

    out: List[Dict[str, Any]] = []
    for i, (tname, spec) in enumerate(list(DEEPSWE_MINI_16_SPECS.items())[:8]):
        out.append(
            {
                "id": f"deepswe:{tname}",
                "index": i,
                "dataset": "deepswe_mini_16",
                "category": "CODE",
                "instruction": spec["problem_statement"],
                "reference": None,
                "expected_keywords": [],
            }
        )
    return out


def load_complex_dev12_items() -> List[Dict[str, Any]]:
    """Unified 12-item high-headroom dev suite: 4 Complete Apps + 4 Long Docs + 4 Code/SWE tasks."""
    apps = load_app_dev4_items()
    longdocs_all = load_longdoc_dev8_items()
    # Pick the SF fiction novella, Eurozone macro report, tech whitepaper, and software handbook
    by_id = {x["id"]: x for x in longdocs_all}
    longdocs = [
        by_id["lf8:06_sf_fiction_novella"],
        by_id["lf8:07_eurozone_macro_report"],
        by_id["lf5:long_01_tech_whitepaper"],
        by_id["lf5:long_03_software_handbook"],
    ]
    codes = load_code_dev8_items()[:4]
    combined = apps + longdocs + codes
    for idx, item in enumerate(combined):
        item = dict(item)
        item["index"] = idx
        combined[idx] = item
    return combined


def verify_and_load_complex_holdout10() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Verifies sha256 seal of `complex_holdout10` and returns `(seal_dict, items)`."""
    if not COMPLEX_HOLDOUT_SEAL_FILE.exists():
        raise ValueError(
            f"Holdout scellé complex_holdout10 : sceau absent ({COMPLEX_HOLDOUT_SEAL_FILE})."
        )
    if not COMPLEX_HOLDOUT_DATA_FILE.exists():
        raise ValueError(
            f"Holdout scellé complex_holdout10 : fichier de données absent ({COMPLEX_HOLDOUT_DATA_FILE})."
        )
    seal = json.loads(COMPLEX_HOLDOUT_SEAL_FILE.read_text(encoding="utf-8"))
    raw_bytes = COMPLEX_HOLDOUT_DATA_FILE.read_bytes()
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    want_sha = str(seal.get("sha256") or "")
    if got_sha != want_sha:
        raise ValueError(
            f"Holdout scellé complex_holdout10 : sha256={got_sha[:16]}… != sceau={want_sha[:16]}… (accès refusé)."
        )
    payload = json.loads(raw_bytes.decode("utf-8"))
    items = payload.get("items") or []
    want_ids = seal.get("item_ids") or []
    got_ids = [x.get("id") for x in items]
    if got_ids != want_ids:
        raise ValueError("Holdout scellé complex_holdout10 : liste `item_ids` incohérente avec le sceau.")
    return seal, items


def load_complex_suite(name: str) -> List[Dict[str, Any]]:
    """Entrypoint called by `moa_lab.load_suite` for complex high-headroom suites."""
    if name == "app_dev4":
        return load_app_dev4_items()
    if name == "longdoc_dev8":
        return load_longdoc_dev8_items()
    if name == "code_dev8":
        return load_code_dev8_items()
    if name == "complex_dev12":
        return load_complex_dev12_items()
    if name == "complex_holdout10":
        return verify_and_load_complex_holdout10()[1]
    raise ValueError(f"Unknown complex suite: {name}")
