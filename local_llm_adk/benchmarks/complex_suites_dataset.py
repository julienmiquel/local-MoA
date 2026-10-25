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


POLYGLOT_RUST_DEV_SPECS: List[Dict[str, Any]] = [
    {
        "id": "polyglot_rust:01_zoxide_frecency_aging",
        "instruction": (
            "Write a complete, self-contained **Rust (edition 2021)** module inside a single ```rust code block "
            "using only the Rust standard library (`std`).\n\n"
            "### Problem Statement\n"
            "Implement a deterministic frecency-ranked directory store inspired by `zoxide`:\n"
            "1. `pub struct DirEntry { pub path: String, pub rank: f64, pub last_accessed: f64 }`\n"
            "2. `pub struct FrecencyStore` (with `pub fn new() -> Self`)\n"
            "3. `pub fn record_visit(&mut self, path: &str, now_ts: f64)`:\n"
            "   - If `path` already exists, increment `rank` by `1.0` and set `last_accessed = now_ts`.\n"
            "   - Otherwise insert `DirEntry { path: path.to_string(), rank: 1.0, last_accessed: now_ts }`.\n"
            "4. `pub fn frecency_score(entry: &DirEntry, now_ts: f64) -> f64`:\n"
            "   - Let `age = (now_ts - entry.last_accessed).max(0.0)`.\n"
            "   - Multiplier is `4.0` if `age <= 3600.0`, `2.0` if `age <= 86400.0`, `0.5` if `age <= 604800.0`, else `0.25`.\n"
            "   - Return `entry.rank * multiplier`.\n"
            "5. `pub fn apply_aging(&mut self, max_total_rank: f64)`:\n"
            "   - If the sum of `rank` across all entries strictly exceeds `max_total_rank` (and `max_total_rank > 0.0`), "
            "multiply every entry's `rank` by `0.9 * max_total_rank / total_rank` and remove any entry whose new `rank < 1.0`.\n"
            "6. `pub fn query_best(&self, keywords: &[&str], now_ts: f64) -> Option<String>`:\n"
            "   - Filter entries whose `path` (lowercased) contains ALL `keywords` (lowercased) in order.\n"
            "   - Return the `path` with the highest `frecency_score(entry, now_ts)` (tie-break by lexicographically smallest `path`).\n\n"
            "Include a `fn main()` that runs `assert_eq!` unit tests covering visits, score multipliers, aging, and `query_best`."
        ),
    },
    {
        "id": "polyglot_rust:02_scc_bounded_spill_merger",
        "instruction": (
            "Write a complete, self-contained **Rust (edition 2021)** module inside a single ```rust code block "
            "using only the Rust standard library (`std`).\n\n"
            "### Problem Statement\n"
            "Implement a deterministic LSM sorted-run merger with sequence numbers and tombstones:\n"
            "1. `#[derive(Clone, Debug, PartialEq, Eq)] pub struct RunRecord { pub key: String, pub seq: u64, pub value: Option<i64> }`\n"
            "   - `value: Some(v)` is a live put; `value: None` is a deletion tombstone.\n"
            "2. `pub fn merge_sorted_runs(runs: Vec<Vec<RunRecord>>, limit: usize) -> Vec<(String, i64)>`:\n"
            "   - Across all input `runs`, group records by `key`.\n"
            "   - For each unique `key`, select the single record with the strictly highest `seq` (if tied on `seq`, `Some(v)` wins over `None`, and larger `v` wins).\n"
            "   - If the winning record has `value == None` (tombstone), omit the key from the output.\n"
            "   - Return the surviving `(key, value)` pairs sorted in ascending lexicographical order of `key`, truncated to at most `limit` items.\n\n"
            "Include a `fn main()` that runs `assert_eq!` unit tests verifying multi-run deduplication, tombstone suppression, sequence precedence, and `limit` truncation."
        ),
    },
    {
        "id": "polyglot_rust:03_prometheus_transactional_reloader",
        "instruction": (
            "Write a complete, self-contained **Rust (edition 2021)** module inside a single ```rust code block "
            "using only the Rust standard library (`std`).\n\n"
            "### Problem Statement\n"
            "Implement an atomic transactional configuration reloader inspired by Prometheus scrape manager:\n"
            "1. `#[derive(Clone, Debug, PartialEq, Eq)] pub struct ScrapeTarget { pub job: String, pub endpoint: String, pub interval_s: u64 }`\n"
            "2. `pub struct ReloaderState { pub generation: u64, pub active_targets: Vec<ScrapeTarget> }` (with `pub fn new() -> Self`)\n"
            "3. `pub fn parse_target_line(line: &str) -> Result<ScrapeTarget, String>`:\n"
            "   - Parses `job=<name>,endpoint=<url>,interval_s=<uint>` (trimmed).\n"
            "   - Rejects with `Err(...)` if `job` is empty, `endpoint` does not start with `http://` or `https://`, or `interval_s` is not in `1..=3600`.\n"
            "4. `impl ReloaderState { pub fn apply_reload(&mut self, raw_lines: &[&str]) -> Result<usize, String> }`:\n"
            "   - Ignores blank lines and lines starting with `#`.\n"
            "   - Parses all remaining lines transactionally: if ANY line fails validation OR if two lines have the exact same `(job, endpoint)` pair, "
            "return `Err(...)` and leave `self.generation` and `self.active_targets` completely unchanged (atomic rollback).\n"
            "   - On success, sort `active_targets` by `(job, endpoint)`, increment `self.generation` by 1, replace `self.active_targets`, and return `Ok(self.active_targets.len())`.\n\n"
            "Include a `fn main()` that runs `assert!` and `assert_eq!` tests verifying valid reloads, comment skipping, duplicate rejection, and atomic rollback preserving the previous state."
        ),
    },
]

POLYGLOT_NODEJS_DEV_SPECS: List[Dict[str, Any]] = [
    {
        "id": "polyglot_nodejs:01_ofetch_origin_circuit_breaker",
        "instruction": (
            "Write a complete, self-contained **Node.js (JavaScript)** module inside a single ```javascript code block "
            "using only Node.js built-in modules (`node:assert/strict`, `node:url`).\n\n"
            "### Problem Statement\n"
            "Implement a per-origin circuit breaker class `OriginCircuitBreaker`:\n"
            "1. `constructor({ failureThreshold = 3, cooldownMs = 5000 } = {})`\n"
            "2. Normalize any URL string to its origin (`new URL(urlStr).origin.toLowerCase()`).\n"
            "3. States per origin: `'CLOSED'` (default), `'OPEN'`, `'HALF_OPEN'`.\n"
            "4. `getState(urlStr, nowMs)`:\n"
            "   - If state is `'OPEN'` and `nowMs - openedAtMs >= this.cooldownMs`, transition to `'HALF_OPEN'` and return `'HALF_OPEN'`.\n"
            "   - Otherwise return current state (`'CLOSED'`, `'OPEN'`, or `'HALF_OPEN'`).\n"
            "5. `canRequest(urlStr, nowMs)`:\n"
            "   - Returns `true` if `getState(urlStr, nowMs)` is `'CLOSED'` or `'HALF_OPEN'`, and `false` if `'OPEN'`.\n"
            "6. `recordFailure(urlStr, statusCode, nowMs)`:\n"
            "   - Only count transient server/rate-limit failures (`statusCode === 429 || statusCode >= 500`); ignore 4xx client errors like `400` or `404`.\n"
            "   - If current state (via `getState`) is `'HALF_OPEN'`, immediately transition back to `'OPEN'` with `openedAtMs = nowMs`.\n"
            "   - In `'CLOSED'`, increment consecutive failures; when `failures >= this.failureThreshold`, transition to `'OPEN'` with `openedAtMs = nowMs`.\n"
            "7. `recordSuccess(urlStr, nowMs)`:\n"
            "   - Reset consecutive failures to `0` and set state to `'CLOSED'`.\n\n"
            "At the bottom of the script, run self-tests using `require('node:assert/strict')` covering origin isolation, 404 ignore, threshold tripping to `'OPEN'`, cooldown to `'HALF_OPEN'`, and recovery to `'CLOSED'`."
        ),
    },
    {
        "id": "polyglot_nodejs:02_dynamodb_lazy_recursive_schema",
        "instruction": (
            "Write a complete, self-contained **Node.js (JavaScript)** module inside a single ```javascript code block "
            "using only Node.js built-in modules (`node:assert/strict`).\n\n"
            "### Problem Statement\n"
            "Implement a deterministic recursive schema hydrator and validator `validateAndHydrate(schema, payload)`:\n"
            "1. Does NOT mutate `payload`; returns `{ valid: boolean, value: any, errors: string[] }`.\n"
            "2. Supported schema node properties:\n"
            "   - `type`: `'object' | 'array' | 'string' | 'number' | 'boolean'`\n"
            "   - `required`: `boolean` (default `false`)\n"
            "   - `default`: static value OR zero-arg function `() => val` applied when input is `undefined`\n"
            "   - `enum`: array of allowed primitive values\n"
            "   - `properties`: object mapping field names to child schemas (when `type === 'object'`)\n"
            "   - `items`: child schema for elements (when `type === 'array'`)\n"
            "3. Validation rules:\n"
            "   - Apply `default` before checking `required`.\n"
            "   - If value is still `undefined` or `null`: if `required: true`, record error at path (e.g. `'user.role is required'`); otherwise omit/keep undefined without error.\n"
            "   - Check `type` (note: arrays are NOT valid `'object'`, `NaN` is NOT a valid `'number'`).\n"
            "   - If `enum` is specified and value is not in `enum`, record error.\n"
            "   - Recursively validate and hydrate `'object'` `properties` and `'array'` `items`.\n\n"
            "At the bottom of the script, run self-tests with `require('node:assert/strict')` verifying lazy function defaults, nested objects/arrays, immutability, and error reporting."
        ),
    },
    {
        "id": "polyglot_nodejs:03_shiki_grammar_scope_injector",
        "instruction": (
            "Write a complete, self-contained **Node.js (JavaScript)** module inside a single ```javascript code block "
            "using only Node.js built-in modules (`node:assert/strict`).\n\n"
            "### Problem Statement\n"
            "Implement a deterministic syntax highlighter span resolver inspired by `shiki`:\n"
            "1. `escapeHtml(str)`: escapes `&` -> `&amp;`, `<` -> `&lt;`, `>` -> `&gt;`, `\"` -> `&quot;`.\n"
            "2. `resolveLineTokens(lineText, spans)`:\n"
            "   - `lineText` is a string of length $N$.\n"
            "   - `spans` is an array of `{ start, end, scope, priority }` ($0 \\le start < end \\le N$).\n"
            "   - For each character index $i \\in [0, N)$, the active scope is the span covering $i$ (`start <= i < end`) with the strictly highest `priority` (or `null` if no span covers $i$).\n"
            "   - Merge contiguous characters with the exact same active `scope` into segments: `[{ text, scope }]`.\n"
            "3. `renderHighlightedHtml(lineText, spans, themeMap)`:\n"
            "   - Uses `resolveLineTokens(lineText, spans)`.\n"
            "   - For each segment, if `scope` is non-null and `themeMap[scope]` exists, wrap the HTML-escaped `text` in `<span style=\"color:${themeMap[scope]}\">${escaped}</span>`; otherwise output the HTML-escaped `text` directly.\n\n"
            "At the bottom of the script, run self-tests with `require('node:assert/strict')` verifying overlapping priorities, adjacent segment merging, and HTML escaping of `<script>` tags."
        ),
    },
]


def load_polyglot_dev12_items() -> List[Dict[str, Any]]:
    """
    Unified 12-item Polyglot SWE & Complete Application benchmark suite (`polyglot_dev12`):
      - 3 Python SWE tasks (`deepswe:aiomonitor-task-snapshots-diff`, `deepswe:bandit-structured-nosec-directives`, `deepswe:dasel-html-document-format`)
      - 3 Rust SWE tasks (`polyglot_rust:01..03`)
      - 3 Node.js SWE tasks (`polyglot_nodejs:01..03`)
      - 3 JavaScript / HTML5 Complete App tasks (`app:05_retro_tetris`, `app:07_retro_mario_1`, `app:11_gta1_liberty_city`)
    """
    py_codes = []
    for item in load_code_dev8_items()[:3]:
        it = dict(item)
        it["category"] = "CODE_PYTHON"
        py_codes.append(it)

    rust_codes = [
        {
            "id": spec["id"],
            "index": i,
            "dataset": "polyglot_rust_dev",
            "category": "CODE_RUST",
            "instruction": spec["instruction"],
            "reference": None,
            "expected_keywords": [],
        }
        for i, spec in enumerate(POLYGLOT_RUST_DEV_SPECS)
    ]

    nodejs_codes = [
        {
            "id": spec["id"],
            "index": i,
            "dataset": "polyglot_nodejs_dev",
            "category": "CODE_NODEJS",
            "instruction": spec["instruction"],
            "reference": None,
            "expected_keywords": [],
        }
        for i, spec in enumerate(POLYGLOT_NODEJS_DEV_SPECS)
    ]

    apps = load_app_dev4_items()[:3]
    combined = py_codes + rust_codes + nodejs_codes + apps
    for idx, item in enumerate(combined):
        cp = dict(item)
        cp["index"] = idx
        combined[idx] = cp
    return combined


def load_skillforge_dev18_items() -> List[Dict[str, Any]]:
    """
    Suite DEV `skillforge_dev18` : union dédoublonnée (par id, ordre de première apparition) de `polyglot_dev12` et
    `complex_dev12` — 4 applications complètes, 4 documents longs et 10 tâches de code (Python, Rust, Node.js).
    Aucun contenu nouveau : seulement la réunion de deux suites DEV existantes.
    """
    seen = set()
    combined: List[Dict[str, Any]] = []
    for item in load_polyglot_dev12_items() + load_complex_dev12_items():
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        cp = dict(item)
        cp["index"] = len(combined)
        combined.append(cp)
    return combined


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
    if name == "polyglot_dev12":
        return load_polyglot_dev12_items()
    if name == "skillforge_dev18":
        return load_skillforge_dev18_items()
    if name == "complex_holdout10":
        return verify_and_load_complex_holdout10()[1]
    raise ValueError(f"Unknown complex suite: {name}")

