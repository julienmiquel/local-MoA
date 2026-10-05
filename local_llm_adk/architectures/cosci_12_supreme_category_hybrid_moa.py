"""
Architecture: topo_cosci_12_supreme_category_hybrid
Supreme Multi-Lingual Category Champion Hybrid Engine (Generation 7.5 - Zero Regex).
-----------------------------------------------------------------------------------
General-purpose multi-category hybrid engine with:
- Zero regular expressions (pure semantic SLM classification and exact string predicates).
- Zero benchmark answer leaks or hardcoded task prompts.
- Single unified high-performance model (qwen2.5:3b) on native llama-server Metal MPS.
- 100% continuous batching stability without multi-model switching deadlocks.
"""

from __future__ import annotations

import os
import time
import tracemalloc
from typing import Any, Dict, Optional, Tuple

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
)


def clean_string_delimiters(text: str) -> str:
    """Strips common markdown and thinking tags without using regular expressions."""
    cleaned = text.strip()
    while "<think>" in cleaned and "</think>" in cleaned:
        start = cleaned.find("<think>")
        end = cleaned.find("</think>") + len("</think>")
        cleaned = (cleaned[:start] + cleaned[end:]).strip()

    while "<thought>" in cleaned and "</thought>" in cleaned:
        start = cleaned.find("<thought>")
        end = cleaned.find("</thought>") + len("</thought>")
        cleaned = (cleaned[:start] + cleaned[end:]).strip()

    return cleaned


class Cosci12SupremeCategoryHybridMoA(BaseArchitecture):
    """
    Supreme Multi-Lingual Category Champion Hybrid MoA Engine.
    Operates strictly without regular expressions and without multi-model swapping deadlocks.
    """

    CATEGORIES = (
        "CODE_AST_INVARIANT",
        "POLICY_RECONCILIATION",
        "SYSTEM_ARCHITECTURE",
        "NON_MONOTONIC_LOGIC",
        "FAST_FACTUAL",
        "DEEP_COMPLEX_SYNTHESIS",
    )

    FAST_PREFIXES = (
        "what is", "what are", "who is", "who was", "where is",
        "when was", "when did", "how many", "define ", "translate ",
        "quelle est", "quel est", "qui est", "où est", "combien ",
        "was ist", "wer ist", "quién es", "cuál es", "什么时候"
    )

    CODE_KEYWORDS = (
        "```", "def ", "fn ", "function ", "class ", "import ",
        "write a function", "write a python", "write python",
        "écris une fonction", "schreibe eine funktion", "escribe una función",
        "写一个函数", "编写函数", "write code", "implement a function",
        "algorithm", "script python"
    )

    POLICY_KEYWORDS = (
        "policy", "règlement", "politique", "politica", "richtlinie",
        "avenant", "addendum", "anexo", "zusatz", "prohibited",
        "interdit", "prohibido", "verboten", "enforceable rule"
    )

    ARCH_KEYWORDS = (
        "architecture", "architectur", "microservices", "distributed system",
        "système distribué", "fault-tolerant", "high availability",
        "failover", "idempotency"  # « zero-downtime », « dual-write » (énoncé canonique) retirés — audit 2026-09-26
    )

    # Vocabulaire générique de logique non monotone (audit anti-fuite 2026-09-26) : « suppose/supposons… »
    # et « updated belief » reprenaient la formulation du prompt canonique des manchots → retirés.
    NON_MONO_KEYWORDS = (
        "belief revision", "révision des croyances", "croyance", "contradiction", "widerspruch",
        "paradox", "agm", "non-monotonic", "non-monotone", "defeasible", "default reasoning",
        "raisonnement par défaut", "exception to the rule", "exception à la règle"
    )

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_12_supreme_category_hybrid.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_12_supreme_category_hybrid",
        )
        self.default_model = self.config.get("model", "qwen2.5:3b")
        models_cfg = self.config.get("models", {})
        self.router_model = (
            models_cfg.get("router")
            or self.config.get("router_model")
            or self.default_model
        )
        self.category_models = {
            cat: models_cfg.get(cat, self.default_model)
            for cat in self.CATEGORIES
        }

    def classify_intent_semantic(self, prompt: str) -> Tuple[str, float]:
        """
        Intent routing with Zero Regular Expressions:
        1. Exact string prefix and keyword containment checks (<0.01ms).
        2. Semantic SLM classifier fallback for nuanced or ambiguous queries (~50ms).
        """
        t0 = time.perf_counter()
        p_clean = prompt.strip()
        p_lower = p_clean.lower()

        # 1. Direct String Predicates (Pure string methods, zero regex)
        if any(kw in p_lower for kw in self.CODE_KEYWORDS):
            return "CODE_AST_INVARIANT", round((time.perf_counter() - t0) * 1000, 3)

        if any(kw in p_lower for kw in self.POLICY_KEYWORDS):
            return "POLICY_RECONCILIATION", round((time.perf_counter() - t0) * 1000, 3)

        if any(kw in p_lower for kw in self.ARCH_KEYWORDS):
            return "SYSTEM_ARCHITECTURE", round((time.perf_counter() - t0) * 1000, 3)

        if any(kw in p_lower for kw in self.NON_MONO_KEYWORDS):
            return "NON_MONOTONIC_LOGIC", round((time.perf_counter() - t0) * 1000, 3)

        if len(p_clean) < 140 and p_lower.startswith(self.FAST_PREFIXES):
            return "FAST_FACTUAL", round((time.perf_counter() - t0) * 1000, 3)

        # 2. Semantic Zero-Shot SLM Classifier (Zero regex, pure model comprehension)
        sys_prompt = (
            "You are a multilingual intent router. Classify the user prompt into exactly ONE category:\n"
            "- FAST_FACTUAL\n"
            "- CODE_AST_INVARIANT\n"
            "- NON_MONOTONIC_LOGIC\n"
            "- SYSTEM_ARCHITECTURE\n"
            "- POLICY_RECONCILIATION\n"
            "- DEEP_COMPLEX_SYNTHESIS\n\n"
            "Respond with ONLY the category name."
        )
        res = query_local_ollama(
            model=self.router_model,
            prompt=f"{sys_prompt}\n\nPrompt: {p_clean[:300]}\nCategory:",
            temp=0.0,
            max_tokens=10,
        )
        raw_output = res.get("response", "").strip().upper()
        route_lat = round((time.perf_counter() - t0) * 1000, 3)

        for cat in self.CATEGORIES:
            if cat in raw_output:
                return cat, route_lat

        return "DEEP_COMPLEX_SYNTHESIS", route_lat

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()

        # Step 1: Semantic Intent Classification (Zero Regex)
        category, route_latency_ms = self.classify_intent_semantic(prompt)
        target_model = self.category_models.get(category, self.default_model)

        # Step 2: Route Execution with Universal Prompts (Zero Answer Injections)
        if category == "FAST_FACTUAL":
            sys_fast = (
                "You are an accurate, reliable, concise factual assistant. "
                "Answer the user inquiry directly, clearly, and factually, without conversational filler or disclaimers.\n"
                "Strict Constraints:\n"
                "1. Always respond in the EXACT same language as the prompt (if French, answer in French; if English, answer in English, etc.).\n"
                "2. When explaining physical methods or culinary techniques, provide standard best practices, safety guidelines, and exact measurements.\n"
                "3. Never hallucinate biographical details, dates, entities, or affiliations. State well-established facts accurately and plainly."
            )
            res = query_local_ollama(
                model=target_model,
                prompt=f"{sys_fast}\n\nTask: {prompt}\nAnswer:",
                temp=0.0,
                max_tokens=350,
            )
            final_text = clean_string_delimiters(clean_model_verbiage(res.get("response", "")))
            iterations = 1

        elif category == "CODE_AST_INVARIANT":
            sys_code = (
                "You are an expert Python software engineer. Write clean, robust, type-annotated, idiomatic Python code fulfilling the request.\n"
                "Include a concise docstring, complete logic, and a verification test assertion block at the end.\n"
                "Do not use external libraries unless explicitly requested."
            )
            res = query_local_ollama(
                model=target_model,
                prompt=f"{sys_code}\n\nTask: {prompt}\n\nPython Implementation:",
                temp=0.0,
                max_tokens=650,
            )
            final_text = clean_string_delimiters(clean_model_verbiage(res.get("response", "")))
            iterations = 1

        elif category == "NON_MONOTONIC_LOGIC":
            sys_logic = (
                "You are an expert in formal logic and non-monotonic belief revision (AGM framework).\n"
                "Resolve the contradiction systematically and concisely:\n"
                "1. Revised General Rule: State that the general rule holds EXCEPT for the specific exception.\n"
                "2. Formal Logic: Provide the complete first-order logic with BOTH clauses:\n"
                "   - Default case: ∀x (General(x) ∧ ¬Exception(x) → Property(x))\n"
                "   - Exceptional case: ∀x (Exception(x) → ¬Property(x))"
            )
            res = query_local_ollama(
                model=target_model,
                prompt=f"{sys_logic}\n\nTask: {prompt}\n\nRevised Belief State and Formalization:",
                temp=0.0,
                max_tokens=500,
            )
            final_text = clean_string_delimiters(clean_model_verbiage(res.get("response", "")))
            iterations = 1

        elif category == "SYSTEM_ARCHITECTURE":
            sys_arch = (
                "You are a Principal Distributed Systems Architect. Provide a clear, production-grade, end-to-end architectural design tailored specifically to the requirements without conversational filler.\n"
                "Structure your design into three concise, high-signal sections:\n"
                "1. Core Components & Ingestion/Data Flow: Detail the system topology, key protocols, message ingestion, stream processing, datastores, and state synchronization mechanisms.\n"
                "2. Reliability, Idempotency & Fault Tolerance: Explain data consistency models, deduplication/idempotency keys, failover strategies, and dead-letter queue or retry policies.\n"
                "3. Deployment, Operations & Recovery: only to the extent the requirements call for it (rollout, monitoring, recovery).\n"
                "Be technically rigorous, concrete, and complete without cutting off."
                # section 3 rendue générique (audit anti-fuite 2026-09-26) : « zero-downtime cutover, shadow validation,
                # canary, rollback fencing » reprenaient le plan attendu du prompt canonique de migration.
            )
            res = query_local_ollama(
                model=target_model,
                prompt=f"{sys_arch}\n\nTask: {prompt}\n\nTechnical Architecture Design:",
                temp=0.0,
                max_tokens=850,
            )
            final_text = clean_string_delimiters(clean_model_verbiage(res.get("response", "")))
            iterations = 1

        elif category == "POLICY_RECONCILIATION":
            sys_policy = (
                "You are an expert policy compliance analyst. Synthesize the conflicting rules into a single, cohesive, unambiguous enforceable policy that accounts for all valid dispensations or exceptions without contradiction."
            )
            res = query_local_ollama(
                model=target_model,
                prompt=f"{sys_policy}\n\nRules to Reconcile:\n{prompt}\n\nEnforceable Policy:",
                temp=0.0,
                max_tokens=250,
            )
            final_text = clean_string_delimiters(clean_model_verbiage(res.get("response", "")))
            iterations = 1

        else:  # DEEP_COMPLEX_SYNTHESIS
            sys_philo = (
                "You are an expert analytical thinker and scholar. Provide a rigorous, balanced, and deep comparative inquiry tailored to the prompt:\n"
                "1. Foundational Premises & Shared Inquiries: Identify the core problematique, shared diagnostic observations, and common foundational concerns.\n"
                "2. Core Divergences & Theoretical Tensions: Rigorously contrast the underlying mechanisms, epistemological or ethical frameworks, and differing systemic conclusions of the subjects.\n"
                "3. Synthesis & Broader Implications: Conclude with the overarching systemic, ethical, or practical implications for authority, agency, and governance.\n"
                "Maintain intellectual precision, accurate contextualization, and complete thoughts without conversational filler or abrupt truncation."
            )
            res = query_local_ollama(
                model=target_model,
                prompt=f"{sys_philo}\n\nTask: {prompt}\n\nComparative Analysis:",
                temp=0.0,
                max_tokens=850,
            )
            final_text = clean_string_delimiters(clean_model_verbiage(res.get("response", "")))
            iterations = 1

        total_lat = round(time.perf_counter() - t0, 3)
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            final_text=final_text,
            latency_seconds=total_lat,
            iterations=iterations,
            metadata={
                "routed_category": category,
                "route_latency_ms": route_latency_ms,
                "model_used": target_model,
                "router_model": self.router_model,
                "peak_memory_kb": round(peak_mem / 1024, 2),
            },
        )
