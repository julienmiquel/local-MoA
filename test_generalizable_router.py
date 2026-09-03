import re
import time
from local_llm_adk.architectures.base_architecture import query_local_ollama, sanitize_thinking_output

class GeneralizableRouter:
    """
    Production Generalizable Intent Router:
    Tier 0A: Universal Language & Syntactic Fast-Path (<0.01ms)
    Tier 0B: Zero-Shot Semantic SLM Classifier (~120ms) with Zero Hardcoded Topics
    """
    UNIVERSAL_CODE_SYNTAX = re.compile(
        r'```|(?:def\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|class\s+\w+|import\s+\w+|#include|SELECT\s+.*FROM|public\s+static\s+void)',
        re.IGNORECASE
    )
    FAST_INTERROGATIVES = re.compile(
        r'^(?:what is|what are|who was|who is|where is|when was|when did|how many|define|translate)\b',
        re.IGNORECASE
    )

    @classmethod
    def route(cls, prompt: str) -> str:
        p_clean = prompt.strip()
        p_lower = p_clean.lower()

        # 1. Universal Syntactic Code Grammar Check (<0.01ms)
        if cls.UNIVERSAL_CODE_SYNTAX.search(prompt) or any(
            w in p_lower for w in [
                'write a function', 'write code', 'implement an algorithm',
                'debug this code', 'write a python', 'write a script', 'write a rust'
            ]
        ):
            return 'CODE_AST_INVARIANT'

        # 2. Short Factual Interrogative (<0.01ms)
        if len(p_clean) < 100 and cls.FAST_INTERROGATIVES.search(p_clean) and not any(
            k in p_lower for k in [
                'compare', 'analyze', 'design', 'architecture', 'strategy',
                'synthesize', 'policy', 'contradiction', 'suppose'
            ]
        ):
            return 'FAST_FACTUAL'

        # 3. Pure Semantic Zero-Shot Router (Gemma 3n / ~150ms)
        sys_prompt = (
            "You are an expert query classifier. Classify the user prompt into exactly ONE category:\n"
            "- FAST_FACTUAL: Simple factual lookup, definitions, translations, short direct answers.\n"
            "- CODE_AST_INVARIANT: Programming, coding, algorithmic logic, software debugging.\n"
            "- NON_MONOTONIC_LOGIC: Formal logic deductions, paradoxes, belief revisions, contradiction resolutions.\n"
            "- POLICY_RECONCILIATION: Reconciling conflicting rules, policy addendums, organizational constraints.\n"
            "- SYSTEM_ARCHITECTURE: System design, infrastructure architecture, database migrations, engineering roadmaps.\n"
            "- DEEP_COMPLEX_SYNTHESIS: Deep analytical essays, comparative philosophy, historical or literary analyses.\n\n"
            "Respond with ONLY the exact category name and nothing else."
        )

        try:
            res = query_local_ollama(
                model='gemma3n:latest',
                prompt=f"Prompt: \"{prompt[:350]}\"\nCategory:",
                system_prompt=sys_prompt,
                temp=0.0,
                max_tokens=10
            )
            raw = res.get('response', '')
            clean = sanitize_thinking_output(raw)['clean_text'].strip().upper()
            for cat in [
                'CODE_AST_INVARIANT', 'NON_MONOTONIC_LOGIC', 'POLICY_RECONCILIATION',
                'SYSTEM_ARCHITECTURE', 'DEEP_COMPLEX_SYNTHESIS', 'FAST_FACTUAL'
            ]:
                if cat in clean:
                    return cat
        except Exception:
            pass

        return 'FAST_FACTUAL'

tests = [
    ("What is the capital of Peru?", "FAST_FACTUAL"),
    ("Who painted the Mona Lisa?", "FAST_FACTUAL"),
    ("How many days are in a leap year?", "FAST_FACTUAL"),
    ("def quicksort(arr):", "CODE_AST_INVARIANT"),
    ("Write a C++ class for a thread-safe circular buffer.", "CODE_AST_INVARIANT"),
    ("Implement Dijkstra algorithm to find shortest paths in a weighted graph.", "CODE_AST_INVARIANT"),
    ("All roses are flowers. Some flowers fade quickly. Therefore, can we deduce that all roses fade quickly? Analyze without logical fallacy.", "NON_MONOTONIC_LOGIC"),
    ("Assume Rule 1: No animals allowed in cabin. Exception 2: Service dogs certified by ADA are permitted. A passenger brings a certified miniature therapy horse. Resolve the policy conflict.", "POLICY_RECONCILIATION"),
    ("Design an active-passive multi-region disaster recovery architecture for an e-commerce platform handling 50k RPS with sub-second RTO and RPO.", "SYSTEM_ARCHITECTURE"),
    ("Analyze how Machiavelli's political realism in The Prince contrasts with Thomas More's idealistic vision in Utopia.", "DEEP_COMPLEX_SYNTHESIS"),
    ("How does Spinoza's monism differ from Descartes' mind-body dualism?", "DEEP_COMPLEX_SYNTHESIS"),
    ("Explain how Kafka's The Trial reflects bureaucratic alienation.", "DEEP_COMPLEX_SYNTHESIS"),
]

print(f"{'Prompt':<55} | {'Expected':<25} | {'Predicted':<25} | {'Match':<5}")
print("-" * 115)
for p, exp in tests:
    t0 = time.perf_counter()
    pred = GeneralizableRouter.route(p)
    lat = round(time.perf_counter() - t0, 3)
    ok = "✓" if pred == exp else "❌"
    print(f"{p[:52]:<55} | {exp:<25} | {pred:<25} | {ok}")
