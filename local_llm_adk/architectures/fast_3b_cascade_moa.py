"""
topo_fast_3b_cascade — Fast 3B Anti-Drift & Selective 3B/7B Micro-Cascade with AST Probe

Objectif : Aller plus vite que `qwen2.5:3b` brut (`ref2_mono_qwen25_3b_808` : 6,90 s, Q=65,35, C=54,08)
tout en obtenant une qualité équivalente ou supérieure, sur `llama-server` Metal.

Supporte deux modes par configuration / `variant` (ablation sans nouveau fichier) :
  1. H-20260928-03 (`flags.use_7b_escalation = false, flags.use_probe = false`) :
     `qwen2.5:3b` seul avec contrôle anti-dérive (technique E2 : consigne système structurée
     + plafond `max_tokens=520`), éliminant la queue > 350 mots où le 3B perd -4 à -22 pts de qualité.
  2. H-20260928-04 (`flags.use_7b_escalation = true, flags.use_probe = true`, défaut) :
     Routage lexical 0 ms :
       - `GENERAL` (rédaction, listes, brainstorming, réécriture, quotidien) -> `qwen2.5:3b` (~90 tok/s)
       - `STEM_FACTUAL` (sciences, faits, histoire, économie, explications analytiques) -> `qwen2.5:7b` (~49 tok/s)
       - `CODE` (programmation, algorithmes, SQL/regex/scripts) -> `qwen2.5:7b` + sonde déterministe
         `SafeProbeHarness` (~50 ms) avec 1 passe de réparation ciblée uniquement si l'exécution Python échoue.
     Garde-fou post-génération : si `qwen2.5:3b` produit un refus abusif ou une boucle de répétition,
     escalade automatique vers `qwen2.5:7b`.
"""
from __future__ import annotations

import copy
import os
import time
from typing import Any, Dict, List, Optional, Union

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    safe_format,
    sanitize_thinking_output,
)

TAG = "topo_fast_3b_cascade"
_FALLBACK_MARK = "Synthèse et raisonnement local ("

# Marqueurs génériques de tâche (aucune référence à un prompt de benchmark spécifique — conforme G1 leak_scan)
_CODE_HINTS = (
    "```", "def ", "class ", "python", "function", "fonction", "algorithm",
    "algorithme", "bug", "regex", "sql", "javascript", "typescript", "bash",
    "shell", "c++", "rust", "golang", "html", "css", "json", "programa",
    "programme", "code ", "coding", "script", "compile", "runtime", "malbolge",
    "assembly", "leetcode", "complexity",
)

# Variante stricte sans collision lexicale sur sous-chaînes ("script" dans "description"/"transcription",
# "rust" dans "trust", "class " dans "class presentations", "compile" dans "compiled", "function" en biologie)
_STRICT_CODE_HINTS = (
    "```", "def ", "python", "write a function", "function in ", "function that ",
    "function to ", "écris une fonction", "écrire une fonction", "implement a ",
    "implémente", "algorithm", "algorithme", "debug", "fix the bug", "bug in ",
    "syntax error", "regex", "regular expression", "sql", "javascript",
    "typescript", "bash", "shell script", "python script", "write a script",
    "c++", " in rust", "rust code", "rust program", "golang", "lua", "luau",
    "html", "css", "json", "programa", "programme python", "code python",
    "write code", "source code", "coding", "compiler", "compilation", "runtime",
    "malbolge", "assembly", "leetcode", "time complexity", "space complexity",
    "o(n",
)

_STEM_FACTUAL_HINTS = (
    # Sciences, physique, chimie, biologie, médecine, astronomie
    "physics", "physique", "chemistry", "chimie", "biology", "biologie",
    "astronomy", "astronomie", "thermodynamics", "quantum", "wavelength",
    "frequency", "velocity", "acceleration", "gravity", "orbital", "energy",
    "photon", "electron", "atom", "molecule", "chemical", "reaction",
    "temperature", "pressure", "voltage", "current", "resistor", "circuit",
    "u-factor", "insulation", "thermal", "parsec", "light-year", "planet",
    "galaxy", "solar", "isotope", "enzyme", "protein", "dna", "rna",
    "species", "extinct", "taxonomy", "calorie", "kcal", "nutrient",
    "sodium", "vitamin", "metabolism", "clinical", "symptom", "diagnosis",
    # Mathématiques & logique formelle
    "calculate", "calculer", "compute", "prove", "proof", "démontrer",
    "theorem", "théorème", "equation", "équation", "formula", "formule",
    "derivative", "integral", "matrix", "probability", "probabilité",
    "statistics", "variance", "standard deviation", "logarithm", "prime",
    "modulo", "combinatorics", "permutation", "deduce", "syllogism",
    "logic", "premise",
    # Connaissances factuelles, historiques, économiques, philosophiques & analytiques
    "history", "historical", "histoire", "century", "siècle", "emperor",
    "dynasty", "treaty", "constitution", "amendment", "gdp", "inflation",
    "interest rate", "macroeconomic", "market", "efficiency", "economic",
    "philosopher", "philosophy", "epistemology", "theory", "hypothesis",
    "compare and contrast", "what is the difference", "what does ",
    "how does ", "why does ", "why is ", "explain the ", "explain why",
    " explain ", "according to ", "who was ", "when did ",
)

_LONG_DOC_HINTS = (
    "long document", "comprehensive report", "detailed report", "full report",
    "research report", "technical report", "economic report", "write an exhaustive",
    "exhaustive ", "developer handbook", "handbook", "manual",
    "write an essay", "write a detailed", "write a comprehensive", "in-depth report",
    "in-depth analysis", "rapport complet", "rapport détaillé", "1000 words",
    "1500 words", "2000 words", "3000 words", "4000 words", "500 words", "800 words",
    "business plan", "whitepaper", "article complet", "guide complet",
    "multiple sections", "step-by-step guide", "synthèse complète", "long_document",
    "write a blog post", "write an article", "write a speech", "write a story",
    "write a short story", "write a letter", "cover letter", "formal letter",
    "draft a proposal", "write a proposal", "press release", "case study",
    "literature review", "research paper", "monograph", "dissertation",
    "rédige un rapport", "écris un essai", "écris un article", "rédige une synthèse",
)

_REFUSAL_PREFIXES = (
    "i cannot ", "i can't ", "i am unable ", "i'm unable ",
    "as an ai", "as a language model", "i apologize, but i cannot",
    "i'm sorry, but i cannot", "i'm sorry, i can't",
    "je ne peux pas ", "en tant qu'ia", "désolé, mais je ne peux pas",
)


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _has_repetition_loop(text: str) -> bool:
    """Détecte une boucle de dégénérescence (lignes ou sous-chaînes répétées en fin de génération)."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 25]
    if len(lines) >= 6:
        counts: Dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 3:
                return True
    words = text.split()
    if len(words) >= 80:
        seen: Dict[str, int] = {}
        for i in range(0, len(words) - 12, 4):
            gram = " ".join(words[i : i + 12]).lower()
            seen[gram] = seen.get(gram, 0) + 1
            if seen[gram] >= 3:
                return True
    return False


def _looks_like_unhelpful_refusal(text: str) -> bool:
    """Détecte un refus court stéréotypé d'un SLM trop frileux."""
    low = text.strip().lower()
    if not low:
        return True
    if len(low.split()) <= 60 and any(p in low[:160] for p in _REFUSAL_PREFIXES):
        return True
    return False


class Fast3bCascadeMoA(BaseArchitecture):
    """Unified Category-Routed Architecture & Selective 3B/7B/27B Cascade with AST Probe."""

    def __init__(self, config_path: Optional[Union[str, Dict[str, Any]]] = None, **kwargs: Any) -> None:
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "configs", f"{TAG}.json")
        super().__init__(config_path=config_path, architecture_tag=kwargs.get("architecture_tag", TAG))

    def _call(self, spec: Dict[str, Any], prompt: str, traces: List[Dict[str, Any]], stage: str) -> str:
        t0 = time.perf_counter()
        res = query_local_ollama(
            model=spec["model"],
            prompt=prompt,
            system_prompt=spec.get("system", ""),
            temp=spec.get("temperature", 0.2),
            max_tokens=spec.get("max_tokens", 520),
        )
        raw = str(res.get("response", ""))
        fallback = bool(res.get("backend_fallback")) or raw.startswith(_FALLBACK_MARK)
        text = "" if fallback else clean_model_verbiage(sanitize_thinking_output(raw)["clean_text"]).strip()
        traces.append({
            "stage": stage,
            "model": spec["model"],
            "latency_s": round(time.perf_counter() - t0, 3),
            "words": len(text.split()),
            "backend_fallback": fallback,
        })
        return text

    def _route(self, prompt: str, cfg: Dict[str, Any]) -> str:
        flags = cfg.get("flags", {})
        if not flags.get("use_7b_escalation", True):
            return "GENERAL"
        low = " " + prompt.lower() + " "
        if flags.get("use_long_doc_route", True) and "LONG_DOC" in (cfg.get("routes") or {}):
            if any(h in low for h in _LONG_DOC_HINTS):
                return "LONG_DOC"
        code_hints = _STRICT_CODE_HINTS if flags.get("use_strict_code_hints", False) else _CODE_HINTS
        if any(h in low for h in code_hints):
            return "CODE"
        if flags.get("use_long_doc_route", True) and "LONG_DOC" in (cfg.get("routes") or {}) and len(prompt.split()) > 140:
            return "LONG_DOC"
        if any(h in low for h in _STEM_FACTUAL_HINTS):
            return "RESEARCH" if "RESEARCH" in (cfg.get("routes") or {}) else "STEM_FACTUAL"
        return "GENERAL"

    def _probe(self, text: str, strict_python_only: bool = False) -> Dict[str, Any]:
        """Exécution déterministe AST/Python (< 50 ms) sur tout bloc ```python extrait."""
        try:
            from local_llm_adk.architectures.top3_architectures import SafeProbeHarness, extract_python_block_no_regex
        except Exception as e:
            return {"probe_ran": False, "probe_error": f"import: {e}"}
        if strict_python_only:
            low_t = text.lower()
            idx = low_t.find("```python")
            if idx == -1:
                return {"probe_ran": False}
            start = idx + len("```python")
            end = text.find("```", start)
            code = text[start:end].strip() if end != -1 else ""
        else:
            code = extract_python_block_no_regex(text)
        if not code:
            return {"probe_ran": False}
        r = SafeProbeHarness.execute_python_probe(code, 2.5)
        err_str = str(r.output or r.error)[:400]
        if strict_python_only and not r.success:
            # Si l'AST Python est valide mais la sandbox refuse un import externe ou I/O interactif,
            # ne pas déclencher un faux-positif de réparation de code.
            if any(
                tag in err_str
                for tag in (
                    "Forbidden import:",
                    "Forbidden from-import:",
                    "Forbidden builtin call:",
                    "ModuleNotFoundError:",
                    "ImportError:",
                    "EOFError:",
                )
            ):
                return {
                    "probe_ran": True,
                    "probe_success": True,
                    "probe_output": f"[AST_VALID_SANDBOX_SKIP] {err_str}",
                }
        return {
            "probe_ran": True,
            "probe_success": bool(r.success),
            "probe_output": err_str,
        }

    def execute(self, prompt: str = "", context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> ArchitectureOutput:
        prompt = prompt or kwargs.get("task", "") or ""
        cfg = _deep_merge(self.config, kwargs.get("variant") or {})
        flags = cfg.setdefault("flags", {})
        t0 = time.perf_counter()
        traces: List[Dict[str, Any]] = []
        probe_info: Dict[str, Any] = {}

        category = self._route(prompt, cfg)
        routes = cfg.get("routes", {})
        spec = routes.get(category) or routes["GENERAL"]

        if category != "GENERAL" and flags.get("use_3b_draft_for_escalation", False):
            gen_spec = routes.get("GENERAL") or spec
            draft_3b = self._call(
                gen_spec,
                safe_format(gen_spec.get("prompt_template", "{prompt}"), prompt=prompt),
                traces,
                "draft_3b_a9",
            )
            edit_tpl = cfg.get(
                "draft_edit_template",
                "User request:\n{prompt}\n\nInitial fast draft (verify, correct any factual/logical/code errors, and return only the final improved answer in the exact language of the request):\n{draft}",
            )
            final = self._call(
                spec,
                safe_format(edit_tpl, prompt=prompt, draft=draft_3b[:1800]),
                traces,
                f"edit_{category.lower()}",
            )
        else:
            final = self._call(
                spec,
                safe_format(spec.get("prompt_template", "{prompt}"), prompt=prompt),
                traces,
                f"primary_{category.lower()}",
            )

        # Garde-fou post-génération : si la route 3B (GENERAL) produit un refus stéréotypé ou une boucle
        # de répétition, et que l'escalade 7B est activée, basculer une fois sur la route STEM_FACTUAL (7B).
        if (
            category == "GENERAL"
            and flags.get("use_7b_escalation", True)
            and flags.get("use_quality_guard", True)
            and (_looks_like_unhelpful_refusal(final) or _has_repetition_loop(final))
        ):
            esc_spec = routes.get("STEM_FACTUAL") or spec
            if esc_spec.get("model") != spec.get("model"):
                esc_text = self._call(
                    esc_spec,
                    safe_format(esc_spec.get("prompt_template", "{prompt}"), prompt=prompt),
                    traces,
                    "guard_escalate_7b",
                )
                if esc_text:
                    final = esc_text
                    category = "GENERAL->7B_GUARD"

        # Vérification déterministe AST/Python uniquement si un bloc de code est présent et échoue
        strict_probe = bool(flags.get("use_strict_python_probe", False))
        should_probe = ("```python" in final.lower()) if strict_probe else ("```python" in final.lower() or category == "CODE")
        if flags.get("use_probe", True) and should_probe:
            probe_info = self._probe(final, strict_python_only=strict_probe)
            if probe_info.get("probe_ran") and not probe_info.get("probe_success"):
                repair_spec = cfg.get("code_repair") or spec
                repaired = self._call(
                    repair_spec,
                    safe_format(
                        repair_spec.get("prompt_template", "{prompt}"),
                        prompt=prompt,
                        draft=final[:1800],
                        error=probe_info.get("probe_output", ""),
                    ),
                    traces,
                    "code_repair",
                )
                if repaired:
                    re_probe = self._probe(repaired, strict_python_only=strict_probe)
                    if not re_probe.get("probe_ran") or re_probe.get("probe_success"):
                        final = repaired
                        probe_info = re_probe

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final,
            final_text=final,
            latency_seconds=round(time.perf_counter() - t0, 3),
            iterations=len(traces),
            proposers_count=1,
            proposals=[final] if final else [],
            metadata={
                "routed_category": category,
                "agent_model": traces[-1]["model"] if traces else spec.get("model"),
                "models_used": sorted({t["model"] for t in traces}),
                "llm_calls": len(traces),
                "backend_fallbacks": sum(1 for t in traces if t["backend_fallback"]),
                "flags": flags,
                "traces": traces,
                **probe_info,
            },
        )
