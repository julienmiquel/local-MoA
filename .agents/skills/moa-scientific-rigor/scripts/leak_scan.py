#!/usr/bin/env python3
"""
leak_scan — Scanner statique (AST) des fuites de réponses / surapprentissage du benchmark (skill `moa-scientific-rigor`).

Il confronte chaque chaîne littérale et chaque test d'appartenance (`"kw" in prompt`) du code Python
aux corpus de benchmark du dépôt (8 canoniques + 3 triplets AGM, 808 AlpacaEval, long-form, 137 DeepSWE)
et à leurs réponses attendues (références Alpaca, expected_keywords, expected_compliance, gold patches,
empreintes numériques manuelles).

Règles (id — sévérité par défaut dans le code du système testé « SUT ») :
  R1 ANSWER_VALUE        CRITICAL  littéral contenant une valeur/réponse attendue absente de l'énoncé
  R1b EXPECTED_KEYWORD   MEDIUM    mot-clé rare attendu par le scoreur (expected_keywords) codé dans le SUT
  R2 REFERENCE_COPY      CRITICAL  littéral recopiant une réponse de référence (Alpaca output, gold patch…)
  R3 PROMPT_COPY         HIGH      littéral recopiant un prompt du benchmark (few-shot / réponse en conserve)
  R4 PROMPT_KEYED_BRANCH HIGH      `if "<mot rare d'un prompt du benchmark>" in …` (branche spécifique à un item)
  R4b PROMPT_KEYED_LIST  MEDIUM    expression rare d'un prompt du benchmark dans une liste de routage (LOW si mot isolé)
  R4c LIST_TUNED_TO_ITEM HIGH      liste de routage contenant >= 3 expressions propres au même item canonique
  R5 SELF_SCORE          MEDIUM    score/qualité auto-déclaré constant >= 90 dans le SUT
  R6 GOLD_FIELD_ACCESS   CRITICAL  lecture d'un champ « gold » (expected_*, reference, gold_patch…) dans le SUT
  R6b GOLD_FIELD_TO_INPUT HIGH     champ gold interpolé dans un prompt / passé à execute()/query…() hors SUT
  R6c GOLD_PARAM_IN_SUT_API CRITICAL fonction du SUT acceptant required_facts / expected_* / reference…
  R6d GOLD_VALUE_IN_PROMPT CRITICAL  clé de réponse interpolée dans une chaîne (prompt) du SUT
  R7 POST_HOC_PATCH      MEDIUM    `if "<x>" not in final_text:` → retouche conditionnelle de la sortie (HIGH si x = réponse attendue)

Suppression explicite (revue humaine obligatoire) : commentaire `# leak-scan: ok <justification ≥ 10 caractères>`
sur une des lignes du nœud signalé ou sur la ligne précédente.

Configs JSON (`local_llm_adk/architectures/configs/*.json`, et tout .json passé dans --paths) : chaînes de caractères
(prompts système, gabarits, listes de déclencheurs) analysées avec les mêmes règles R1/R1b/R2/R3/R4b/R4c, plus R5
(score constant ≥ 90 sous une clé de score) et R6 (clé gold présente dans la config). Emplacement = chemin JSON
(`layers.synthesizer.system_prompt`) + ligne approximative. Suppression : clé racine
`"_leak_scan_ok": {"<chemin JSON>": "<justification ≥ 10 caractères>"}`.

Usage :
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/leak_scan.py                     # scan par défaut
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/leak_scan.py --paths local_llm_adk/architectures/foo.py
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/leak_scan.py --arch topo_cosci_12_supreme_category_hybrid
  ... --min-severity HIGH --json out.json --fail-on HIGH
Codes de sortie : 0 = OK, 2 = au moins un constat >= --fail-on, 1 = erreur.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import unicodedata
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

SKILL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = REPO_ROOT / "data"
CANONICAL_FILE = REPO_ROOT / ".agents/skills/moa-bench-harness/resources/canonical_suites.json"
FINGERPRINT_FILE = SKILL_DIR / "resources" / "answer_fingerprints.json"

SEVERITIES = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
SEV_RANK = {s: i for i, s in enumerate(SEVERITIES)}

DEFAULT_PATHS = ["local_llm_adk"]
# Dossiers dont les .json sont des configurations du SUT (prompts, gabarits, déclencheurs) → scannés par défaut
JSON_CONFIG_DIR_NAMES = {"configs"}
EXCLUDED_DIR_NAMES = {".venv", "venv", "__pycache__", "_version", "node_modules", ".git", "output", "work",
                      "llama.cpp", "llama.cpp-upstream", "site-packages", "tests", "test"}
# Code du système testé (SUT) : tout ce qui construit la réponse. Le reste (benchmarks/, evaluators/, run_*.py)
# est du code d'évaluation, qui a le droit de manipuler les réponses attendues… mais pas de les injecter.
SUT_DIR_PARTS = {"architectures", "grounding", "epistemic", "collective_agents", "inference", "models",
                 "memory", "engines", "agents", "tools", "moa_engine"}
EVAL_DIR_PARTS = {"benchmarks", "evaluators", "evaluation", "judges"}

GOLD_KEYS = {
    "expected_output", "expected_output_json", "expected_keywords", "expected_invalidation", "expected_compliance",
    "expected_answer", "expected_tests", "expected_result", "reference", "reference_output", "reference_answer",
    "gold", "gold_patch", "gold_patch_excerpt", "gold_answer", "ground_truth", "answer_key", "target_output",
    "required_invariants", "modified_entities", "modified_entity_summaries", "modified_files", "solution",
}
# noms de variables/paramètres qui portent la clé de réponse : interdits dans l'API et les prompts du SUT
GOLD_NAMES = GOLD_KEYS | {"required_facts", "expected_facts", "required_keywords", "missed_final", "missed_facts",
                          "missing_facts", "missed_keywords", "gold_facts", "answer_keywords"}
SELF_SCORE_KEYS = {"score", "final_score", "quality", "quality_score", "completeness_percent", "completeness_rate",
                   "grounding_percent", "global_score", "score_global", "judge_score"}
TEXT_VAR_RE = re.compile(r"(text|final|response|answer|output|synth|result|draft|content)", re.I)
GEN_CALL_RE = re.compile(r"(^|_|\.)(execute|run|generate|query|invoke|chat|complete|ask|call_model|acompletion|completion)", re.I)
# variables qui contiennent l'ENTRÉE (prompt) — les tests `"kw" in <entrée>` sont des aiguillages sur le contenu du prompt
PROMPT_VAR_RE = re.compile(r"(prompt|p_low|p_lower|q_low|q_lower|query|question|instruction|user_input|user_msg|message|request|task_text|lowered)", re.I)
NOT_PROMPT_VAR_RE = re.compile(r"(model|status|role|mode|type|key|label|verdict|output|response|answer|result|clean_text|final)", re.I)
KWLIST_NAME_RE = re.compile(r"(trigger|keyword|kws?$|markers?|cues?|signals?|hints?|patterns?|terms?|indicators?)", re.I)
EVAL_FN_RE = re.compile(r"(score|judge|eval|grade|check|verif|assert|expect|metric|report|load|canonical|test|rubric|keyword|reference|dataset|suite|section|markdown|render|html|summary|dashboard)", re.I)
SUPPRESS_RE = re.compile(r"#\s*leak-scan:\s*ok\s+(.{10,})", re.I)

SHINGLE = 8
STOP_KW = {"the", "and", "for", "with", "that", "this", "what", "your", "from", "have", "will", "about", "which",
           "write", "explain", "please", "give", "make", "list", "describe", "python", "code", "function", "data",
           "une", "des", "les", "pour", "dans", "avec", "est", "que", "qui", "sur", "pas", "plus"}


# --------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------
def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", t)   # 30 589 -> 30589
    return t


def words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", norm(text))


def shingles(text: str, k: int = SHINGLE) -> Set[Tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)} if len(w) >= k else set()


def kw_regex(kw: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(norm(kw).strip()) + r"(?![a-z0-9])")


# --------------------------------------------------------------------------------------
# Corpus de benchmark
# --------------------------------------------------------------------------------------
@dataclass
class BenchItem:
    id: str
    burned: bool                 # canoniques/AGM : le code a déjà été réglé dessus
    inputs: str                  # ce que le système reçoit
    references: List[str] = field(default_factory=list)   # réponses de référence longues
    answer_tokens: List[str] = field(default_factory=list)  # valeurs/mots attendus absents de l'énoncé


def _load(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_corpus() -> List[BenchItem]:
    items: List[BenchItem] = []
    if CANONICAL_FILE.exists():
        c = _load(CANONICAL_FILE)
        for x in c.get("canonical_8", []):
            p = x["prompt"]
            toks = [k for k in x.get("expected_keywords", []) if not kw_regex(k).search(norm(p))]
            items.append(BenchItem(f"can:{x['id']}", True, p, [], toks))
        for t in c.get("agm_triplets_3", []):
            inp = " ".join([t.get("t1", ""), t.get("t2", ""), t.get("probe", "")])
            toks = [k for k in t.get("expected_compliance", []) if not kw_regex(k).search(norm(inp))]
            items.append(BenchItem(f"agm:{t['id']}", True, inp, [], toks))
    alp = DATA_DIR / "official_alpaca_eval_805.json"
    if alp.exists():
        for i, x in enumerate(_load(alp)):
            items.append(BenchItem(f"alpaca:{i}", False, x.get("instruction", ""), [x.get("output", "") or ""], []))
    for pfx, fname in [
        ("p", "alpaca_perturbed_v1.json"),
        ("p2", "alpaca_perturbed_v2_holdout.json"),
        ("p3", "alpaca_perturbed_v3_holdout.json"),
    ]:
        pert = DATA_DIR / "perturbed" / fname
        if pert.exists():
            for iid, x in (_load(pert).get("items") or {}).items():
                items.append(BenchItem(f"{pfx}{iid}", False, x.get("instruction", ""), [], []))
    lf = DATA_DIR / "long_form_bench_sample.json"
    if lf.exists():
        for i, x in enumerate(_load(lf)):
            items.append(BenchItem(f"lf5:{x.get('id', i)}", False, x.get("instruction", ""), [], []))
    ds = DATA_DIR / "official_deepswe_dataset.json"
    if ds.exists():
        for t in _load(ds).get("tasks", []):
            refs = [str(t.get("gold_patch_excerpt") or ""), json.dumps(t.get("expected_tests") or "", ensure_ascii=False)]
            items.append(BenchItem(f"dswe:{t.get('task_id')}", False, str(t.get("problem_statement") or ""), refs, []))
    return items


def load_fingerprints() -> Dict[str, list]:
    if not FINGERPRINT_FILE.exists():
        return {"fingerprints": [], "not_answers": []}
    return _load(FINGERPRINT_FILE)


class CorpusIndex:
    def __init__(self, items: List[BenchItem], fingerprints: List[Dict[str, str]]):
        self.items = {it.id: it for it in items}
        self.prompt_sh: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
        self.ref_sh: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
        self.inputs_norm = {it.id: norm(it.inputs) for it in items}
        for it in items:
            for s in shingles(it.inputs):
                self.prompt_sh[s].add(it.id)
            for r in it.references:
                for s in shingles(r):
                    self.ref_sh[s].add(it.id)
        self._df_cache: Dict[str, int] = {}
        self._gen_cache: Dict[str, bool] = {}
        self.refs_norm = [norm(r) for it in items if it.id.startswith("alpaca:") for r in it.references]
        # empreintes de réponse : (regex, item, label, kind) — kind = "value" (CRITICAL) | "keyword" (MEDIUM)
        fp_data = fingerprints if isinstance(fingerprints, dict) else {"fingerprints": fingerprints}
        not_answers = {norm(x).strip() for x in fp_data.get("not_answers", [])}
        self.answer_patterns: List[Tuple[re.Pattern, str, str, str]] = []
        for it in items:
            for tok in it.answer_tokens:
                nt = norm(tok).strip()
                if len(nt) < 3 or nt in not_answers:
                    continue
                numeric = bool(re.search(r"\d", nt))
                # jetons non numériques : seulement s'ils sont rares dans tout le corpus (discriminants)
                if not numeric and self.df(nt) > 2:
                    continue
                self.answer_patterns.append((kw_regex(nt), it.id, tok, "value" if numeric else "keyword"))
        for fp in fp_data.get("fingerprints", []):
            self.answer_patterns.append((re.compile(fp["regex"], re.I), fp.get("item", "?"),
                                         fp.get("label", fp["regex"]), fp.get("kind", "value")))

    def is_generic(self, kw: str) -> bool:
        """Mot courant de la langue (présent dans >= 3 réponses de référence Alpaca) → pas spécifique à un item."""
        nk = norm(kw).strip()
        if nk in self._gen_cache:
            return self._gen_cache[nk]
        rx = kw_regex(nk)
        n = 0
        for t in self.refs_norm:
            if rx.search(t):
                n += 1
                if n >= 3:
                    break
        self._gen_cache[nk] = n >= 3
        return n >= 3

    def df(self, kw: str) -> int:
        """Nombre d'items du benchmark dont l'énoncé contient `kw` (mot entier, normalisé)."""
        nk = norm(kw).strip()
        if nk in self._df_cache:
            return self._df_cache[nk]
        rx = kw_regex(nk)
        n = sum(1 for t in self.inputs_norm.values() if rx.search(t))
        self._df_cache[nk] = n
        return n

    def items_with(self, kw: str) -> List[str]:
        rx = kw_regex(kw)
        return [i for i, t in self.inputs_norm.items() if rx.search(t)]


# --------------------------------------------------------------------------------------
# Constats
# --------------------------------------------------------------------------------------
@dataclass
class Finding:
    rule: str
    severity: str
    file: str
    line: int
    end_line: int
    items: List[str]
    message: str
    snippet: str
    suppressed: Optional[str] = None


def _snippet(src_lines: List[str], line: int) -> str:
    if 1 <= line <= len(src_lines):
        return src_lines[line - 1].strip()[:160]
    return ""


def _suppression(src_lines: List[str], start: int, end: int) -> Optional[str]:
    for ln in range(max(1, start - 1), min(len(src_lines), end) + 1):
        m = SUPPRESS_RE.search(src_lines[ln - 1])
        if m:
            return m.group(1).strip()
    return None


def _joined_text(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            else:
                parts.append(" {} ")
        return "".join(parts)
    return None


def _names_in(node: ast.AST) -> Set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def _gold_key_of(node: ast.AST) -> Optional[str]:
    """Retourne la clé gold lue par `x["key"]`, `x.get("key")` ou `x.key`."""
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value in GOLD_KEYS:
            return sl.value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
        a0 = node.args[0]
        if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value in GOLD_KEYS:
            return a0.value
    if isinstance(node, ast.Attribute) and node.attr in GOLD_KEYS and isinstance(node.ctx, ast.Load):
        return node.attr
    return None


def classify(path: Path) -> str:
    parts = set(path.parts)
    if parts & EVAL_DIR_PARTS or path.name.startswith(("run_", "benchmark_", "evaluate_", "eval_")):
        return "EVAL"
    if parts & SUT_DIR_PARTS:
        return "SUT"
    return "OTHER"


def scan_file(path: Path, idx: CorpusIndex, max_df: int = 2) -> List[Finding]:
    try:
        src = path.read_text(encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, UnicodeDecodeError) as e:
        return [Finding("PARSE", "INFO", str(path), 0, 0, [], f"non analysable: {e}", "")]
    lines = src.splitlines()
    zone = classify(path)
    rel = str(path.relative_to(REPO_ROOT)) if path.is_absolute() and REPO_ROOT in path.parents else str(path)
    findings: List[Finding] = []
    seen: Set[Tuple[str, int]] = set()

    def add(rule: str, sev: str, node: ast.AST, items: Iterable[str], msg: str):
        ln = getattr(node, "lineno", 0)
        end = getattr(node, "end_lineno", ln) or ln
        key = (rule, ln)
        if key in seen:
            return
        seen.add(key)
        its = sorted(set(items))[:6]
        findings.append(Finding(rule, sev, rel, ln, end, its, msg, _snippet(lines, ln), _suppression(lines, ln, end)))

    # Nœuds dont les littéraux ne doivent pas être analysés comme « contenu » (docstrings)
    # fonction englobante de chaque nœud (pour distinguer données/scoring vs génération dans les scripts d'éval)
    enclosing: Dict[int, str] = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(fn):
                enclosing[id(sub)] = fn.name   # la fonction la plus interne gagne (ast.walk parcourt en largeur)
    docstring_ids: Set[int] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b0 = n.body[0]
            if isinstance(b0, ast.Expr) and isinstance(b0.value, ast.Constant) and isinstance(b0.value.value, str):
                docstring_ids.add(id(b0.value))

    # alias du prompt : `p = prompt.lower()`, `text_l = query.strip().lower()` …
    prompt_aliases: Set[str] = set()
    for _ in range(2):
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                src_names = _names_in(n.value)
                if any((PROMPT_VAR_RE.search(x) and not NOT_PROMPT_VAR_RE.search(x)) or x in prompt_aliases for x in src_names):
                    if not NOT_PROMPT_VAR_RE.search(n.targets[0].id):
                        prompt_aliases.add(n.targets[0].id)

    def _is_prompt_expr(expr: ast.AST) -> bool:
        names = _names_in(expr)
        return any((PROMPT_VAR_RE.search(n) and not NOT_PROMPT_VAR_RE.search(n)) or n in prompt_aliases for n in names)

    # (a) `"kw" in <prompt>` direct → aiguillage (branch)
    if_test_consts: Set[int] = set()
    # (b) listes de mots-clés comparées au prompt → routage
    list_nodes: List[ast.AST] = []
    iter_names: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare) and any(isinstance(o, (ast.In, ast.NotIn)) for o in n.ops) \
                and any(_is_prompt_expr(c) for c in n.comparators):
            if isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
                if_test_consts.add(id(n.left))
        if isinstance(n, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            tests_prompt = any(isinstance(c, ast.Compare) and any(isinstance(o, ast.In) for o in c.ops)
                               and any(_is_prompt_expr(x) for x in c.comparators) for c in ast.walk(n))
            if tests_prompt:
                for g in n.generators:
                    if isinstance(g.iter, (ast.Tuple, ast.List, ast.Set)):
                        list_nodes.append(g.iter)
                    elif isinstance(g.iter, (ast.Name, ast.Attribute)):
                        iter_names.add(g.iter.id if isinstance(g.iter, ast.Name) else g.iter.attr)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(getattr(n, "value", None), (ast.Tuple, ast.List, ast.Set)):
            tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in tgts:
                nm = t.id if isinstance(t, ast.Name) else (t.attr if isinstance(t, ast.Attribute) else "")
                if nm and (nm in iter_names or KWLIST_NAME_RE.search(nm)):
                    list_nodes.append(n.value)
    # fonctions qui testent l'appartenance au prompt : toutes leurs collections littérales de chaînes
    # (y compris imbriquées, ex. tables de règles) sont traitées comme des listes de routage
    for fn in [tree] + [f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        body_nodes = list(ast.walk(fn))
        has_prompt_test = any(isinstance(c, ast.Compare) and any(isinstance(o, (ast.In, ast.NotIn)) for o in c.ops)
                              and any(_is_prompt_expr(x) for x in c.comparators) for c in body_nodes)
        if not has_prompt_test or fn is tree:
            continue
        for st in body_nodes:
            if isinstance(st, (ast.Assign, ast.AnnAssign)) and isinstance(getattr(st, "value", None), (ast.Tuple, ast.List, ast.Set)):
                list_nodes.append(st.value)
    list_consts: Set[int] = set()
    for ln_node in list_nodes:
        for sub in ast.walk(ln_node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                list_consts.add(id(sub))
    for ln_node in list_nodes:
        for e in getattr(ln_node, "elts", []):
            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                list_consts.add(id(e))
    # (c) grappe : >= 3 mots-clés d'une même liste propres au même item brûlé → liste réglée sur cet item
    for ln_node in list_nodes:
        per_item: Dict[str, List[str]] = defaultdict(list)
        for e in ast.walk(ln_node):
            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                nk = norm(e.value).strip()
                if len(nk) >= 3 and nk not in STOP_KW and 1 <= idx.df(nk) <= max_df and not idx.is_generic(nk):
                    for iid in idx.items_with(nk):
                        if idx.items[iid].burned:
                            per_item[iid].append(e.value)
        for iid, kws in per_item.items():
            if len(set(kws)) >= 3:
                add("R4c_LIST_TUNED_TO_ITEM", "HIGH", ln_node, [iid],
                    f"liste de routage contenant {len(set(kws))} expressions propres à {iid}: {sorted(set(kws))[:5]}")

    for node in ast.walk(tree):
        # ---------------- R1 / R2 / R3 : contenu des littéraux ----------------
        text = None
        if isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            if id(node) not in docstring_ids:
                text = _joined_text(node)
        if text and len(text) >= 6:
            nt = norm(text)
            hits = [(iid, lab, kind) for rx, iid, lab, kind in idx.answer_patterns if rx.search(nt)]
            # une valeur attendue n'est une fuite que si elle n'est pas présente dans l'énoncé de l'item
            hits = [h for h in hits if h[0] not in idx.inputs_norm or not kw_regex(h[1]).search(idx.inputs_norm[h[0]])]
            vals = [h for h in hits if h[2] == "value"]
            kws = [h for h in hits if h[2] == "keyword"]
            if vals:
                fn = enclosing.get(id(node), "")
                if zone == "SUT":
                    sev = "CRITICAL"
                elif fn and not EVAL_FN_RE.search(fn):
                    sev = "HIGH"   # réponse attendue dans une fonction de génération d'un script d'éval
                else:
                    sev = "INFO"   # données du benchmark / code de scoring : légitime
                where = f"{zone}, fonction {fn}()" if fn else f"{zone}, niveau module"
                add("R1_ANSWER_VALUE", sev, node, [h[0] for h in vals],
                    f"valeur attendue {sorted({h[1] for h in vals})[:4]} présente dans un littéral ({where})")
            elif kws and zone == "SUT":
                add("R1b_EXPECTED_KEYWORD", "MEDIUM", node, [h[0] for h in kws],
                    f"mot-clé attendu par le scoreur {sorted({h[1] for h in kws})[:4]} codé dans le SUT (biais vers le juge/heuristique ?)")
            sh = shingles(text)
            if sh:
                ref_hits: Dict[str, int] = defaultdict(int)
                pr_hits: Dict[str, int] = defaultdict(int)
                for s in sh:
                    for iid in idx.ref_sh.get(s, ()):
                        ref_hits[iid] += 1
                    for iid in idx.prompt_sh.get(s, ()):
                        pr_hits[iid] += 1
                ref_best = [i for i, c in ref_hits.items() if c >= 3 or c >= 0.5 * len(sh)]
                if ref_best:
                    add("R2_REFERENCE_COPY", "CRITICAL" if zone == "SUT" else "HIGH", node, ref_best,
                        f"recopie ≥3 fragments de 8 mots d'une réponse de référence ({zone})")
                pr_best = [i for i, c in pr_hits.items() if c >= 3 or c >= 0.6 * len(sh)]
                if pr_best and zone == "SUT":
                    add("R3_PROMPT_COPY", "HIGH", node, pr_best,
                        "recopie un prompt du benchmark (few-shot / réponse en conserve ?)")

        # ---------------- R4 : mots-clés spécifiques à un item ----------------
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and zone in ("SUT", "OTHER"):
            kw = node.value.strip()
            nk = norm(kw).strip()
            in_test = id(node) in if_test_consts
            in_list = id(node) in list_consts
            if (in_test or in_list) and 3 <= len(nk) <= 60 and nk not in STOP_KW and re.search(r"[a-z0-9]", nk):
                d = idx.df(nk)
                if 1 <= d <= max_df and not idx.is_generic(nk):
                    its = idx.items_with(nk)
                    burned = [i for i in its if idx.items[i].burned]
                    specific = (" " in nk) or bool(re.search(r"\d", nk)) or ("-" in nk)
                    if burned:
                        if in_test:
                            sev = "HIGH" if specific else "MEDIUM"
                        else:
                            sev = "MEDIUM" if specific else "LOW"
                        rule = "R4_PROMPT_KEYED_BRANCH" if in_test else "R4b_PROMPT_KEYED_LIST"
                        add(rule, sev, node, its, f"mot-clé '{kw}' propre à {len(its)} item(s) du benchmark")
                    elif in_test and len(nk.split()) >= 2:
                        add("R4_PROMPT_KEYED_BRANCH", "LOW", node, its,
                            f"expression '{kw}' propre à {len(its)} prompt(s) Alpaca/DeepSWE")

        # ---------------- R5 : scores auto-déclarés ----------------
        if zone == "SUT":
            pairs = []
            if isinstance(node, ast.keyword) and node.arg in SELF_SCORE_KEYS:
                pairs.append((node.arg, node.value))
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value in SELF_SCORE_KEYS:
                        pairs.append((k.value, v))
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in tgts:
                    nm = t.id if isinstance(t, ast.Name) else (t.attr if isinstance(t, ast.Attribute) else None)
                    if nm in SELF_SCORE_KEYS and node.value is not None:
                        pairs.append((nm, node.value))
            for k, v in pairs:
                if isinstance(v, ast.Constant) and isinstance(v.value, (int, float)) and not isinstance(v.value, bool) and v.value >= 90:
                    add("R5_SELF_SCORE", "MEDIUM", v, [], f"'{k}' = {v.value} constant (score auto-déclaré)")

        # ---------------- R6 : champs gold ----------------
        gk = _gold_key_of(node)
        if gk:
            if zone == "SUT":
                add("R6_GOLD_FIELD_ACCESS", "CRITICAL", node, [], f"le système testé lit le champ gold '{gk}'")

        # ---------------- R6b : champ gold → entrée du système (hors SUT) ----------------
        if zone != "SUT":
            if isinstance(node, ast.JoinedStr):
                for v in node.values:
                    if isinstance(v, ast.FormattedValue):
                        for sub in ast.walk(v.value):
                            k = _gold_key_of(sub)
                            if k:
                                add("R6b_GOLD_FIELD_TO_INPUT", "HIGH", node, [],
                                    f"champ gold '{k}' interpolé dans une chaîne (prompt ? vérifier qu'elle ne va pas au SUT)")
            if isinstance(node, ast.Call):
                fname = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
                if GEN_CALL_RE.search(fname or "") and not re.search(r"judge|score|eval|grade", fname or "", re.I):
                    for a in list(node.args) + [kw.value for kw in node.keywords]:
                        for sub in ast.walk(a):
                            k = _gold_key_of(sub)
                            if k:
                                add("R6b_GOLD_FIELD_TO_INPUT", "HIGH", node, [],
                                    f"champ gold '{k}' passé à {fname}()")

        # ---------------- R6c / R6d : clé de réponse dans l'API ou les prompts du SUT ----------------
        if zone == "SUT" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = [a.arg for a in node.args.args + node.args.kwonlyargs]
            bad = [a for a in params if a in GOLD_NAMES]
            if bad:
                add("R6c_GOLD_PARAM_IN_SUT_API", "CRITICAL", node, [],
                    f"{node.name}() accepte la clé de réponse {bad} (le SUT ne doit jamais recevoir les faits attendus)")
        if zone == "SUT" and isinstance(node, ast.JoinedStr):
            for v in node.values:
                if isinstance(v, ast.FormattedValue):
                    used = {n for n in _names_in(v.value) if n in GOLD_NAMES}
                    if used:
                        add("R6d_GOLD_VALUE_IN_PROMPT", "CRITICAL", node, [],
                            f"clé de réponse {sorted(used)} interpolée dans une chaîne du SUT (prompt de raffinement / RAG ?)")
                        break

        # ---------------- R7 : retouche conditionnelle de la sortie ----------------
        if zone == "SUT" and isinstance(node, ast.Compare) and any(isinstance(o, ast.NotIn) for o in node.ops):
            left = node.left
            if isinstance(left, ast.Constant) and isinstance(left.value, str) and len(left.value.strip()) >= 3:
                comp_names = set()
                for c in node.comparators:
                    comp_names |= _names_in(c)
                if any(TEXT_VAR_RE.search(n) for n in comp_names):
                    nt = norm(left.value)
                    is_answer = any(rx.search(nt) for rx, _, _, _ in idx.answer_patterns)
                    d = idx.df(nt)
                    burned = [i for i in idx.items_with(nt) if idx.items[i].burned] if 1 <= d <= max_df else []
                    sev = "HIGH" if (is_answer or burned) else "LOW"
                    add("R7_POST_HOC_PATCH", sev, node, burned,
                        f"sortie retouchée si '{left.value[:40]}' absent (bourrage de mots-clés / réponse attendue ?)")
    return findings


# --------------------------------------------------------------------------------------
# Configs JSON (prompts / gabarits / déclencheurs des architectures déclaratives)
# --------------------------------------------------------------------------------------
def _json_line_of(src: str, value: str, start: int = 0) -> int:
    """Ligne approximative (1-based) d'une chaîne JSON dans le fichier source (0 si introuvable)."""
    needle = json.dumps(value, ensure_ascii=False)[1:-1][:60]
    pos = src.find(needle, start) if needle else -1
    if pos < 0:
        needle = json.dumps(value)[1:-1][:60]
        pos = src.find(needle, start) if needle else -1
    return src.count("\n", 0, pos) + 1 if pos >= 0 else 0


def scan_json_file(path: Path, idx: CorpusIndex, max_df: int = 2) -> List[Finding]:
    """Scanne les valeurs d'une config JSON du SUT avec les règles R1/R1b/R2/R3/R4b/R4c/R5/R6.

    Une config d'architecture est du code du système testé : tout ce qu'elle contient (prompt système, gabarit de
    synthèse, liste de déclencheurs du routeur) atteint les modèles. Les mêmes seuils que pour les littéraux Python
    s'appliquent. Les clés JSON (identifiants) ne sont pas analysées comme contenu, sauf pour R5/R6.
    """
    try:
        src = path.read_text(encoding="utf-8")
        data = json.loads(src)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return [Finding("PARSE", "INFO", str(path), 0, 0, [], f"JSON non analysable: {e}", "")]
    rel = str(path.relative_to(REPO_ROOT)) if path.is_absolute() and REPO_ROOT in path.parents else str(path)
    lines = src.splitlines()
    suppress = data.get("_leak_scan_ok", {}) if isinstance(data, dict) else {}
    suppress = {k: v for k, v in suppress.items() if isinstance(v, str) and len(v.strip()) >= 10} \
        if isinstance(suppress, dict) else {}
    findings: List[Finding] = []
    seen: Set[Tuple[str, str]] = set()

    def add(rule: str, sev: str, jpath: str, line: int, items: Iterable[str], msg: str):
        if (rule, jpath) in seen:
            return
        seen.add((rule, jpath))
        sup = next((v for k, v in suppress.items() if jpath == k or jpath.startswith(k + ".") or jpath.startswith(k + "[")), None)
        findings.append(Finding(rule, sev, rel, line, line, sorted(set(items))[:6], f"[{jpath}] {msg}",
                                _snippet(lines, line), sup))

    def check_text(text: str, jpath: str, line: int):
        nt = norm(text)
        hits = [(iid, lab, kind) for rx, iid, lab, kind in idx.answer_patterns if rx.search(nt)]
        hits = [h for h in hits if h[0] not in idx.inputs_norm or not kw_regex(h[1]).search(idx.inputs_norm[h[0]])]
        vals = [h for h in hits if h[2] == "value"]
        kws = [h for h in hits if h[2] == "keyword"]
        if vals:
            add("R1_ANSWER_VALUE", "CRITICAL", jpath, line, [h[0] for h in vals],
                f"valeur attendue {sorted({h[1] for h in vals})[:4]} présente dans la config (SUT)")
        elif kws:
            add("R1b_EXPECTED_KEYWORD", "MEDIUM", jpath, line, [h[0] for h in kws],
                f"mot-clé attendu par le scoreur {sorted({h[1] for h in kws})[:4]} codé dans la config (biais vers le juge ?)")
        sh = shingles(text)
        if not sh:
            return
        ref_hits: Dict[str, int] = defaultdict(int)
        pr_hits: Dict[str, int] = defaultdict(int)
        for s in sh:
            for iid in idx.ref_sh.get(s, ()):
                ref_hits[iid] += 1
            for iid in idx.prompt_sh.get(s, ()):
                pr_hits[iid] += 1
        ref_best = [i for i, c in ref_hits.items() if c >= 3 or c >= 0.5 * len(sh)]
        if ref_best:
            add("R2_REFERENCE_COPY", "CRITICAL", jpath, line, ref_best,
                "recopie ≥3 fragments de 8 mots d'une réponse de référence (config SUT)")
        pr_best = [i for i, c in pr_hits.items() if c >= 3 or c >= 0.6 * len(sh)]
        if pr_best:
            add("R3_PROMPT_COPY", "HIGH", jpath, line, pr_best,
                "recopie un prompt du benchmark (few-shot / réponse en conserve ?)")

    def check_kw_list(values: List[str], jpath: str, line: int):
        per_item: Dict[str, List[str]] = defaultdict(list)
        for kw in values:
            nk = norm(kw).strip()
            if not (3 <= len(nk) <= 60) or nk in STOP_KW or not re.search(r"[a-z0-9]", nk):
                continue
            d = idx.df(nk)
            if not (1 <= d <= max_df) or idx.is_generic(nk):
                continue
            its = idx.items_with(nk)
            burned = [i for i in its if idx.items[i].burned]
            for iid in burned:
                per_item[iid].append(kw)
            if burned:
                specific = (" " in nk) or bool(re.search(r"\d", nk)) or ("-" in nk)
                add("R4b_PROMPT_KEYED_LIST", "MEDIUM" if specific else "LOW", f"{jpath}<{kw}>", line, its,
                    f"mot-clé '{kw}' propre à {len(its)} item(s) du benchmark dans une liste de routage")
        for iid, kws in per_item.items():
            if len(set(kws)) >= 3:
                add("R4c_LIST_TUNED_TO_ITEM", "HIGH", jpath, line, [iid],
                    f"liste de routage contenant {len(set(kws))} expressions propres à {iid}: {sorted(set(kws))[:5]}")

    def walk(obj, jpath: str, key: str, pos: int):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "_leak_scan_ok":
                    continue
                kp = f"{jpath}.{k}" if jpath else k
                kpos = src.find(json.dumps(k, ensure_ascii=False), pos)
                kline = src.count("\n", 0, kpos) + 1 if kpos >= 0 else 0
                if k in GOLD_KEYS or k in GOLD_NAMES:
                    add("R6_GOLD_FIELD_IN_CONFIG", "HIGH", kp, kline, [],
                        f"la config contient la clé gold '{k}' (le SUT ne doit recevoir aucune réponse attendue)")
                if k in SELF_SCORE_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 90:
                    add("R5_SELF_SCORE", "MEDIUM", kp, kline, [], f"'{k}' = {v} constant (score auto-déclaré)")
                walk(v, kp, k, max(kpos, pos))
        elif isinstance(obj, list):
            strs = [v for v in obj if isinstance(v, str)]
            if strs and KWLIST_NAME_RE.search(key or ""):
                check_kw_list(strs, jpath, _json_line_of(src, strs[0], pos))
            for i, v in enumerate(obj):
                walk(v, f"{jpath}[{i}]", key, pos)
        elif isinstance(obj, str) and len(obj) >= 6:
            check_text(obj, jpath, _json_line_of(src, obj, pos))

    walk(data, "", "", 0)
    return findings


# --------------------------------------------------------------------------------------
# Découverte des fichiers
# --------------------------------------------------------------------------------------
def iter_json(paths: List[str]) -> Iterable[Path]:
    """Configs JSON du SUT : .json passés explicitement, ou contenus dans un dossier `configs/` d'un chemin scanné."""
    for p in paths:
        pp = (REPO_ROOT / p) if not Path(p).is_absolute() else Path(p)
        if pp.is_file() and pp.suffix == ".json":
            yield pp.resolve()
        elif pp.is_dir():
            for f in sorted(pp.rglob("*.json")):
                rel_dirs = set(f.relative_to(pp).parts[:-1])
                if rel_dirs & EXCLUDED_DIR_NAMES:
                    continue
                if (rel_dirs | {pp.name}) & JSON_CONFIG_DIR_NAMES and (set(f.parts) & SUT_DIR_PARTS):
                    yield f.resolve()


def iter_py(paths: List[str]) -> Iterable[Path]:
    for p in paths:
        pp = (REPO_ROOT / p) if not Path(p).is_absolute() else Path(p)
        if pp.is_file() and pp.suffix == ".py":
            yield pp.resolve()
        elif pp.is_dir():
            for f in sorted(pp.rglob("*.py")):
                if not (set(f.relative_to(pp).parts[:-1]) & EXCLUDED_DIR_NAMES):
                    yield f.resolve()


def arch_module_file(tag: str) -> Optional[Path]:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from local_llm_adk.architectures import registry  # type: ignore
        import importlib
        import inspect
        getter = getattr(registry, "get_architecture", None)
        obj = getter(tag) if getter else None
        if obj is None:
            return None
        mod = importlib.import_module(type(obj).__module__)
        return Path(inspect.getfile(mod)).resolve()
    except Exception as e:  # pragma: no cover
        print(f"[leak_scan] impossible de résoudre --arch {tag}: {e}", file=sys.stderr)
        return None


def arch_config_file(tag: str) -> Optional[Path]:
    """Fichier JSON de config d'une architecture (config_path de l'instance, sinon configs/<tag>.json, sinon topology_id)."""
    cfg_dir = REPO_ROOT / "local_llm_adk/architectures/configs"
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from local_llm_adk.architectures import registry  # type: ignore
        obj = registry.get_architecture(tag)
        cp = getattr(obj, "config_path", None)
        if isinstance(cp, str) and cp.endswith(".json"):
            pc = Path(cp) if Path(cp).is_absolute() else REPO_ROOT / cp
            if pc.is_file():
                return pc.resolve()
    except Exception:
        pass
    direct = cfg_dir / f"{tag}.json"
    if direct.is_file():
        return direct.resolve()
    for f in sorted(cfg_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and tag in (d.get("topology_id"), d.get("architecture_tag")):
            return f.resolve()
    return None


def run_scan(paths: List[str], max_df: int = 2) -> List[Finding]:
    idx = CorpusIndex(load_corpus(), load_fingerprints())
    out: List[Finding] = []
    for f in iter_py(paths):
        out.extend(scan_file(f, idx, max_df=max_df))
    for f in iter_json(paths):
        out.extend(scan_json_file(f, idx, max_df=max_df))
    out.sort(key=lambda x: (-SEV_RANK[x.severity], x.file, x.line))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paths", nargs="*", default=None, help="fichiers/dossiers (défaut: local_llm_adk)")
    ap.add_argument("--arch", action="append", default=[],
                    help="scanner le module d'une architecture (tag registry) ET son fichier de config JSON")
    ap.add_argument("--min-severity", default="LOW", choices=SEVERITIES)
    ap.add_argument("--fail-on", default="CRITICAL", choices=SEVERITIES + ["NEVER"])
    ap.add_argument("--max-df", type=int, default=2, help="un mot-clé est 'spécifique' s'il apparaît dans <= N items")
    ap.add_argument("--show-suppressed", action="store_true")
    ap.add_argument("--json", help="écrire les constats en JSON")
    ap.add_argument("--limit", type=int, default=200, help="nombre max de constats affichés")
    a = ap.parse_args(argv)

    paths = list(a.paths or [])
    for tag in a.arch:
        f = arch_module_file(tag)
        if f:
            paths.append(str(f))
        else:
            print(f"[leak_scan] --arch {tag}: module introuvable", file=sys.stderr)
            return 1
        cfg = arch_config_file(tag)
        if cfg:
            paths.append(str(cfg))
    if not paths:
        paths = DEFAULT_PATHS

    findings = [f for f in run_scan(paths, a.max_df) if SEV_RANK[f.severity] >= SEV_RANK[a.min_severity]]
    active = [f for f in findings if not f.suppressed]
    shown = findings if a.show_suppressed else active

    counts = defaultdict(int)
    for f in active:
        counts[f.severity] += 1
    print(f"leak_scan — {len(active)} constat(s) actif(s) ({len(findings) - len(active)} supprimé(s) avec justification)")
    print("  " + "  ".join(f"{s}={counts.get(s, 0)}" for s in reversed(SEVERITIES)))
    for f in shown[: a.limit]:
        sup = f"  [SUPPRIMÉ: {f.suppressed}]" if f.suppressed else ""
        its = f" items={','.join(f.items)}" if f.items else ""
        print(f"- {f.severity:8s} {f.rule:24s} {f.file}:{f.line}{its}{sup}\n    {f.message}\n    › {f.snippet}")
    if len(shown) > a.limit:
        print(f"... {len(shown) - a.limit} constat(s) supplémentaire(s) (--limit / --json)")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump([asdict(f) for f in findings], fh, ensure_ascii=False, indent=2)
        print(f"JSON → {a.json}")
    if a.fail_on != "NEVER" and any(SEV_RANK[f.severity] >= SEV_RANK[a.fail_on] for f in active):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
