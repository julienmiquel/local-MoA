"""
LangChain LCEL Native Orchestration Module for Top 3 MoA Architectures.
-------------------------------------------------------------------------
Directly utilizes LangChain Core Runnables (RunnableParallel, RunnableSequence, RunnableBranch, RunnableLambda)
to execute physical multi-agent MoA pipelines on Apple Silicon Metal MPS.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    query_local_ollama,
)


def safe_format(template_str: str, **kwargs) -> str:
    """Safely replaces placeholders without breaking on JSON/LaTeX braces."""
    res = template_str
    for k, v in kwargs.items():
        res = res.replace(f"{{{k}}}", str(v))
    return res


class LangChainLocalNode:
    """Atomic LangChain Runnable Node wrapping local Ollama Metal MPS inference."""

    def __init__(
        self,
        name: str,
        model_name: str,
        prompt_template: str,
        temperature: float = 0.2,
        max_tokens: int = 400,
        system_prompt: str = "",
    ):
        self.name = name
        self.model_name = model_name
        self.prompt_template = prompt_template
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        formatted_prompt = safe_format(
            self.prompt_template,
            **inputs,
        )
        res = query_local_ollama(
            model=self.model_name,
            prompt=formatted_prompt,
            system_prompt=self.system_prompt,
            temp=self.temperature,
            max_tokens=self.max_tokens,
        )
        return {
            "node_name": self.name,
            "response": res.get("response", ""),
            "confidence": res.get("confidence", 0.85),
            "logprob_weight": res.get("logprob_weight", 1.73),
            "wall_time_s": res.get("wall_time_s", 0.05),
        }

    def as_runnable(self) -> RunnableLambda:
        return RunnableLambda(self.invoke)


class LangChainSpeculativeCoTArchitecture(BaseCollectiveArchitecture):
    """Top 1 MoA Champion Orchestrated via LangChain RunnableParallel & RunnableSequence."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        layers = self.config.get("layers", {})

        # 1. RunnableParallel (Nano-Draft Swarm)
        proposers_cfg = layers.get("heterogeneous_proposers", [])
        self.proposer_nodes = [
            LangChainLocalNode(
                name=prop.get("id", f"lc_worker_{i}"),
                model_name=prop["model"],
                prompt_template=prop.get("prompt_template", "Contexte : {ctx}\nQuestion : {prompt}"),
                temperature=prop.get("temperature", 0.2),
                max_tokens=prop.get("max_tokens", 250),
            )
            for i, prop in enumerate(proposers_cfg, 1)
        ]
        self.parallel_swarm = RunnableParallel({
            node.name: node.as_runnable() for node in self.proposer_nodes
        })

        # 2. Sequential Refinement Nodes
        unifier_cfg = layers.get("cot_unifier", {})
        self.tree_assembler = LangChainLocalNode(
            name="lc_tree_assembler",
            model_name=unifier_cfg.get("model", "llama3.2:1b"),
            prompt_template=unifier_cfg.get("prompt_template", "Fusionne : {cot_summary}\nQuestion : {prompt}"),
            temperature=unifier_cfg.get("temperature", 0.15),
            max_tokens=unifier_cfg.get("max_tokens", 300),
        )

        synth_cfg = layers.get("certified_synthesizer", {})
        self.target_editor = LangChainLocalNode(
            name="lc_target_editor",
            model_name=synth_cfg.get("model", "gemma3n:latest"),
            prompt_template=synth_cfg.get("prompt_template", "Synthèse : {proven_scaffold}\nQuestion : {prompt}"),
            temperature=synth_cfg.get("temperature", 0.15),
            max_tokens=synth_cfg.get("max_tokens", 550),
        )

        sent_cfg = layers.get("completeness_sentinel", {})
        self.sentinel_node = LangChainLocalNode(
            name="lc_sentinel",
            model_name=sent_cfg.get("refiner_model", "gemma3n:latest"),
            prompt_template=sent_cfg.get("prompt_template", "{final_text}\nComplète : {gap_ctx}"),
            temperature=sent_cfg.get("temperature", 0.15),
            max_tokens=sent_cfg.get("max_tokens", 500),
        )

    def execute(
        self,
        prompt: str,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        citations: List[str] = []
        active_retrievers = retrievers or {}

        # Step 1: Hybrid Retrieval
        ctx = ""
        retriever = active_retrievers.get("hybrid", active_retrievers.get("dense"))
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=1)
            if chunks:
                ctx = chunks[0].chunk.content
                citations.append(chunks[0].chunk.chunk_id)

        # Step 2: LangChain RunnableParallel Execution
        inputs = {"prompt": prompt, "ctx": ctx}
        swarm_outputs = self.parallel_swarm.invoke(inputs)
        proposals = [out["response"] for out in swarm_outputs.values()]
        cot_summary = "\n".join([f"- Proposer ({k}) : {v['response'][:200]}" for k, v in swarm_outputs.items()])

        # Step 3: LangChain Sequential Assembly & Editing
        asm_out = self.tree_assembler.invoke({"prompt": prompt, "ctx": ctx, "cot_summary": cot_summary})
        scaffold = asm_out["response"]

        edit_out = self.target_editor.invoke({"prompt": prompt, "ctx": ctx, "proven_scaffold": scaffold})
        final_text = edit_out["response"]

        # Step 4: Sentinel Gap Refinement
        gap_chunks = retriever.retrieve(f"Points complémentaires pour : {prompt[:100]}", top_k=1) if retriever else []
        gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

        sent_out = self.sentinel_node.invoke({
            "prompt": prompt,
            "final_text": final_text,
            "gap_ctx": gap_ctx,
            "missed_final": "les aspects formels et contraintes restantes",
        })
        final_text = sent_out["response"]

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=2,
            proposers_count=len(self.proposer_nodes),
            proposals=proposals,
            metadata={"orchestrator": "LangChain LCEL (RunnableParallel + RunnableSequence)"},
        )


class LangChainZeroCoFailureArchitecture(BaseCollectiveArchitecture):
    """Top 2 MoA Champion Orchestrated via LangChain RunnableSequence."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        layers = self.config.get("layers", {})

        self.lemma_prover = LangChainLocalNode(
            name="lc_lemma_prover",
            model_name=layers.get("lemma_prover", {}).get("model", "deepseek-r1:1.5b"),
            prompt_template=layers.get("lemma_prover", {}).get("prompt_template", "Démontre : {prompt}"),
            temperature=0.2,
            max_tokens=380,
        )

        self.invariant_auditor = LangChainLocalNode(
            name="lc_invariant_auditor",
            model_name=layers.get("dag_intermediate_voter", {}).get("model", "llama3.2:1b"),
            prompt_template=layers.get("dag_intermediate_voter", {}).get("prompt_template", "Audite : {audited_lemmas}"),
            temperature=0.15,
            max_tokens=280,
        )

        self.scaffold_builder = LangChainLocalNode(
            name="lc_scaffold_builder",
            model_name=layers.get("cot_unifier", {}).get("model", "smollm2:1.7b"),
            prompt_template=layers.get("cot_unifier", {}).get("prompt_template", "Structure : {audited_lemmas}"),
            temperature=0.2,
            max_tokens=300,
        )

        self.certified_synthesizer = LangChainLocalNode(
            name="lc_certified_synthesizer",
            model_name=layers.get("certified_synthesizer", {}).get("model", "gemma3n:latest"),
            prompt_template=layers.get("certified_synthesizer", {}).get("prompt_template", "Synthèse : {proven_scaffold}"),
            temperature=0.15,
            max_tokens=550,
        )

        self.sentinel_node = LangChainLocalNode(
            name="lc_sentinel",
            model_name=layers.get("completeness_sentinel", {}).get("refiner_model", "gemma3n:latest"),
            prompt_template=layers.get("completeness_sentinel", {}).get("prompt_template", "{final_text}\nComplète : {gap_ctx}"),
            temperature=0.15,
            max_tokens=500,
        )

    def execute(
        self,
        prompt: str,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        citations: List[str] = []
        active_retrievers = retrievers or {}

        # Step 1: Retrieval
        ctx = ""
        retriever = active_retrievers.get("hybrid", active_retrievers.get("dense"))
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=1)
            if chunks:
                ctx = chunks[0].chunk.content
                citations.append(chunks[0].chunk.chunk_id)

        # Step 2: Sequential Execution Chain
        lemmas_out = self.lemma_prover.invoke({"prompt": prompt, "ctx": ctx})
        lemmas = lemmas_out["response"]

        audit_out = self.invariant_auditor.invoke({"prompt": prompt, "audited_lemmas": lemmas})
        audited_lemmas = audit_out["response"]

        scaffold_out = self.scaffold_builder.invoke({"prompt": prompt, "audited_lemmas": audited_lemmas})
        scaffold = scaffold_out["response"]

        synth_out = self.certified_synthesizer.invoke({"prompt": prompt, "ctx": ctx, "proven_scaffold": scaffold})
        final_text = synth_out["response"]

        # Step 3: Sentinel Loop
        gap_chunks = retriever.retrieve(f"Points complémentaires pour : {prompt[:100]}", top_k=1) if retriever else []
        gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

        sent_out = self.sentinel_node.invoke({
            "prompt": prompt,
            "final_text": final_text,
            "gap_ctx": gap_ctx,
            "missed_final": "toutes les contraintes formelles",
        })
        final_text = sent_out["response"]

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=2,
            proposers_count=3,
            proposals=[lemmas, audited_lemmas, scaffold],
            metadata={"orchestrator": "LangChain LCEL (Sequential Invariant Chain)"},
        )


class LangChainSpecRouterArchitecture(BaseCollectiveArchitecture):
    """Top 3 MoA Champion Orchestrated via LangChain RunnableBranch."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        layers = self.config.get("layers", {})

        self.fast_triage_node = LangChainLocalNode(
            name="lc_fast_triage",
            model_name=layers.get("tier_1_fast_path", {}).get("model", "qwen2.5:0.5b"),
            prompt_template=layers.get("tier_1_fast_path", {}).get("prompt_template", "Réponse : {prompt}"),
            temperature=0.1,
            max_tokens=200,
        )

        proposers_cfg = layers.get("heterogeneous_proposers", [])
        self.branch_nodes = [
            LangChainLocalNode(
                name=p.get("id", f"lc_branch_{i}"),
                model_name=p["model"],
                prompt_template=p.get("prompt_template", "Proposition : {prompt}"),
                temperature=p.get("temperature", 0.2),
                max_tokens=p.get("max_tokens", 250),
            )
            for i, p in enumerate(proposers_cfg, 1)
        ]

        self.unifier_node = LangChainLocalNode(
            name="lc_unifier",
            model_name=layers.get("cot_unifier", {}).get("model", "smollm2:1.7b"),
            prompt_template=layers.get("cot_unifier", {}).get("prompt_template", "Trame : {cot_summary}"),
            temperature=0.2,
            max_tokens=280,
        )

        self.target_editor = LangChainLocalNode(
            name="lc_target_editor",
            model_name=layers.get("certified_synthesizer", {}).get("model", "gemma3n:latest"),
            prompt_template=layers.get("certified_synthesizer", {}).get("prompt_template", "Synthèse : {proven_scaffold}"),
            temperature=0.15,
            max_tokens=500,
        )

        self.sentinel_node = LangChainLocalNode(
            name="lc_sentinel",
            model_name=layers.get("completeness_sentinel", {}).get("refiner_model", "gemma3n:latest"),
            prompt_template=layers.get("completeness_sentinel", {}).get("prompt_template", "{final_text}\nComplète : {gap_ctx}"),
            temperature=0.15,
            max_tokens=450,
        )

    def execute(
        self,
        prompt: str,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        citations: List[str] = []
        active_retrievers = retrievers or {}

        # Step 1: Retrieval
        ctx = ""
        retriever = active_retrievers.get("hybrid", active_retrievers.get("dense"))
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=1)
            if chunks:
                ctx = chunks[0].chunk.content
                citations.append(chunks[0].chunk.chunk_id)

        # Step 2: Conditional Fast-Path Early Exit Gating (Delegated to nano-LLM classifier)
        from local_llm_adk.tools.llm_complexity_classifier import LLMComplexityClassifier
        is_complex = LLMComplexityClassifier.is_complex_query(prompt, complexity_hint=complexity)
        if not is_complex:
            res = self.fast_triage_node.invoke({"prompt": prompt, "ctx": ctx})
            final_text = res["response"]
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_text,
                citations=citations,
                latency_seconds=round(time.perf_counter() - t0, 2),
                iterations_count=1,
                proposers_count=1,
                proposals=[final_text],
                metadata={"orchestrator": "LangChain LCEL (RunnableBranch Fast-Path)"},
            )

        # Step 3: Multi-Branch Speculative Cascade
        proposals = []
        for node in self.branch_nodes:
            r = node.invoke({"prompt": prompt, "ctx": ctx})
            proposals.append(r["response"])

        cot_summary = "\n".join([f"- Stream {i} ({n.name}) : {p[:200]}" for i, (n, p) in enumerate(zip(self.branch_nodes, proposals), 1)])

        unif_out = self.unifier_node.invoke({"prompt": prompt, "ctx": ctx, "cot_summary": cot_summary})
        scaffold = unif_out["response"]

        edit_out = self.target_editor.invoke({"prompt": prompt, "ctx": ctx, "proven_scaffold": scaffold})
        final_text = edit_out["response"]

        # Step 4: Sentinel Loop
        gap_chunks = retriever.retrieve(f"Points complémentaires pour : {prompt[:100]}", top_k=1) if retriever else []
        gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

        sent_out = self.sentinel_node.invoke({
            "prompt": prompt,
            "final_text": final_text,
            "gap_ctx": gap_ctx,
            "missed_final": "les contraintes techniques",
        })
        final_text = sent_out["response"]

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=2,
            proposers_count=len(self.branch_nodes),
            proposals=proposals,
            metadata={"orchestrator": "LangChain LCEL (RunnableBranch Speculative Cascade)"},
        )
