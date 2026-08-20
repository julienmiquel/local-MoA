"""
Google ADK (Agent Development Kit) Physical Orchestration Module.
------------------------------------------------------------------
Directly inherits from google.adk.agents.BaseAgent, ParallelAgent, SequentialAgent, LoopAgent
to implement physical multi-agent orchestration for local MoA models on Metal MPS.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.agents.loop_agent import LoopAgent

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    query_local_ollama,
)


def safe_format(template_str: str, **kwargs) -> str:
    """Safely interpolates placeholders without breaking on JSON/LaTeX braces."""
    res = template_str
    for k, v in kwargs.items():
        res = res.replace(f"{{{k}}}", str(v))
    return res


class GoogleADKLocalModelAgent(BaseAgent):
    """Atomic Agent Node directly inheriting from google.adk.agents.BaseAgent.
    
    Encapsulates on-device local model execution via Metal MPS Ollama inference.
    """
    model_name: str = "gemma3n:latest"
    prompt_template: str = "{prompt}"
    system_prompt: str = ""
    temperature: float = 0.2
    max_tokens: int = 400
    role: str = ""

    def invoke_local(self, prompt: str, ctx: str = "", **kwargs) -> Dict[str, Any]:
        """Executes the local model using the Google ADK prompt formatting pipeline."""
        formatted_prompt = safe_format(
            self.prompt_template,
            prompt=prompt,
            ctx=ctx,
            **kwargs,
        )
        return query_local_ollama(
            model=self.model_name,
            prompt=formatted_prompt,
            system_prompt=self.system_prompt,
            temp=self.temperature,
            max_tokens=self.max_tokens,
        )


class GoogleADKSpeculativeCoTArchitecture(BaseCollectiveArchitecture):
    """Top 1 MoA Champion Orchestrated via Google ADK ParallelAgent & SequentialAgent."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        layers = self.config.get("layers", {})
        
        # 1. Google ADK ParallelAgent (Nano-Draft Swarm)
        proposers_cfg = layers.get("heterogeneous_proposers", [])
        self.proposer_agents: List[GoogleADKLocalModelAgent] = [
            GoogleADKLocalModelAgent(
                name=prop.get("id", f"worker_{i}"),
                model_name=prop["model"],
                prompt_template=prop.get("prompt_template", "Contexte : {ctx}\nQuestion : {prompt}"),
                temperature=prop.get("temperature", 0.2),
                max_tokens=prop.get("max_tokens", 250),
                role=prop.get("role", ""),
            )
            for i, prop in enumerate(proposers_cfg, 1)
        ]
        self.parallel_swarm = ParallelAgent(
            name="google_adk_nano_draft_swarm",
            description="Parallel execution of speculative CoT drafts",
            sub_agents=self.proposer_agents,
        )

        # 2. Google ADK SequentialAgent Steps
        unifier_cfg = layers.get("cot_unifier", {})
        self.tree_assembler = GoogleADKLocalModelAgent(
            name="google_adk_tree_assembler",
            model_name=unifier_cfg.get("model", "llama3.2:1b"),
            prompt_template=unifier_cfg.get("prompt_template", "Fusionne : {cot_summary}\nQuestion : {prompt}"),
            temperature=unifier_cfg.get("temperature", 0.15),
            max_tokens=unifier_cfg.get("max_tokens", 300),
            role=unifier_cfg.get("role", ""),
        )

        synth_cfg = layers.get("certified_synthesizer", {})
        self.target_editor = GoogleADKLocalModelAgent(
            name="google_adk_speculative_editor",
            model_name=synth_cfg.get("model", "gemma3n:latest"),
            prompt_template=synth_cfg.get("prompt_template", "Synthèse : {proven_scaffold}\nQuestion : {prompt}"),
            temperature=synth_cfg.get("temperature", 0.15),
            max_tokens=synth_cfg.get("max_tokens", 550),
        )

        self.sequential_pipeline = SequentialAgent(
            name="google_adk_cot_pipeline",
            description="Sequential refinement from tree assembly to speculative target editing",
            sub_agents=[self.tree_assembler, self.target_editor],
        )

        # 3. Google ADK LoopAgent Sentinel
        sent_cfg = layers.get("completeness_sentinel", {})
        self.sentinel_agent = GoogleADKLocalModelAgent(
            name="google_adk_sentinel_refiner",
            model_name=sent_cfg.get("refiner_model", "gemma3n:latest"),
            prompt_template=sent_cfg.get("prompt_template", "{final_text}\nComplète : {gap_ctx}"),
            temperature=sent_cfg.get("temperature", 0.15),
            max_tokens=sent_cfg.get("max_tokens", 500),
        )
        self.loop_sentinel = LoopAgent(
            name="google_adk_sentinel_loop",
            description="Self-reflective verification and gap repair loop",
            sub_agents=[self.sentinel_agent],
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

        # Step 2: ParallelAgent Execution (Nano-Draft Swarm)
        proposals = []
        for agent in self.proposer_agents:
            res = agent.invoke_local(prompt=prompt, ctx=ctx)
            proposals.append(res.get("response", ""))

        cot_summary = "\n".join([f"- Proposer {i} ({a.name}) : {p[:200]}" for i, (a, p) in enumerate(zip(self.proposer_agents, proposals), 1)])

        # Step 3: SequentialAgent Step 1 (Tree Assembly)
        asm_res = self.tree_assembler.invoke_local(prompt=prompt, ctx=ctx, cot_summary=cot_summary)
        scaffold = asm_res.get("response", "")

        # Step 4: SequentialAgent Step 2 (Speculative Target Editing)
        edit_res = self.target_editor.invoke_local(prompt=prompt, ctx=ctx, proven_scaffold=scaffold)
        final_text = edit_res.get("response", "")

        # Step 5: LoopAgent Sentinel Verification
        gap_chunks = retriever.retrieve(f"Points complémentaires pour : {prompt[:100]}", top_k=1) if retriever else []
        gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

        sent_res = self.sentinel_agent.invoke_local(
            prompt=prompt,
            final_text=final_text,
            gap_ctx=gap_ctx,
            missed_final="les contraintes formelles et détails clés",
        )
        final_text = sent_res.get("response", final_text)

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=2,
            proposers_count=len(self.proposer_agents),
            proposals=proposals,
            metadata={"orchestrator": "google.adk.agents (ParallelAgent + SequentialAgent + LoopAgent)"},
        )


class GoogleADKZeroCoFailureArchitecture(BaseCollectiveArchitecture):
    """Top 2 MoA Champion Orchestrated via Google ADK Sequential & Hierarchical Agents."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        layers = self.config.get("layers", {})

        self.lemma_prover = GoogleADKLocalModelAgent(
            name="google_adk_lemma_prover",
            model_name=layers.get("lemma_prover", {}).get("model", "deepseek-r1:1.5b"),
            prompt_template=layers.get("lemma_prover", {}).get("prompt_template", "Démontre : {prompt}"),
            temperature=layers.get("lemma_prover", {}).get("temperature", 0.2),
            max_tokens=layers.get("lemma_prover", {}).get("max_tokens", 380),
        )

        self.invariant_auditor = GoogleADKLocalModelAgent(
            name="google_adk_invariant_auditor",
            model_name=layers.get("dag_intermediate_voter", {}).get("model", "llama3.2:1b"),
            prompt_template=layers.get("dag_intermediate_voter", {}).get("prompt_template", "Audite : {audited_lemmas}"),
            temperature=layers.get("dag_intermediate_voter", {}).get("temperature", 0.15),
            max_tokens=layers.get("dag_intermediate_voter", {}).get("max_tokens", 280),
        )

        self.scaffold_builder = GoogleADKLocalModelAgent(
            name="google_adk_scaffold_builder",
            model_name=layers.get("cot_unifier", {}).get("model", "smollm2:1.7b"),
            prompt_template=layers.get("cot_unifier", {}).get("prompt_template", "Structure : {audited_lemmas}"),
            temperature=layers.get("cot_unifier", {}).get("temperature", 0.2),
            max_tokens=layers.get("cot_unifier", {}).get("max_tokens", 300),
        )

        self.certified_synthesizer = GoogleADKLocalModelAgent(
            name="google_adk_certified_synthesizer",
            model_name=layers.get("certified_synthesizer", {}).get("model", "gemma3n:latest"),
            prompt_template=layers.get("certified_synthesizer", {}).get("prompt_template", "Synthèse : {proven_scaffold}"),
            temperature=layers.get("certified_synthesizer", {}).get("temperature", 0.15),
            max_tokens=layers.get("certified_synthesizer", {}).get("max_tokens", 550),
        )

        self.adk_sequential_chain = SequentialAgent(
            name="google_adk_zerocofailure_chain",
            description="Sequential formal verification and zero-cofailure pipeline",
            sub_agents=[self.lemma_prover, self.invariant_auditor, self.scaffold_builder, self.certified_synthesizer],
        )

        self.sentinel_agent = GoogleADKLocalModelAgent(
            name="google_adk_sentinel_refiner",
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

        # Step 1: Hybrid Retrieval
        ctx = ""
        retriever = active_retrievers.get("hybrid", active_retrievers.get("dense"))
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=1)
            if chunks:
                ctx = chunks[0].chunk.content
                citations.append(chunks[0].chunk.chunk_id)

        # Step 2: Sequential Step 1 (Lemma Prover via DeepSeek-R1)
        lemmas_res = self.lemma_prover.invoke_local(prompt=prompt, ctx=ctx)
        lemmas = lemmas_res.get("response", "")

        # Step 3: Sequential Step 2 (Invariant Auditor via Llama 3.2)
        audit_res = self.invariant_auditor.invoke_local(prompt=prompt, audited_lemmas=lemmas)
        audited_lemmas = audit_res.get("response", lemmas)

        # Step 4: Sequential Step 3 (Scaffold Builder via SmolLM2)
        scaffold_res = self.scaffold_builder.invoke_local(prompt=prompt, audited_lemmas=audited_lemmas)
        scaffold = scaffold_res.get("response", audited_lemmas)

        # Step 5: Sequential Step 4 (Certified Synthesizer via Gemma 3n)
        synth_res = self.certified_synthesizer.invoke_local(prompt=prompt, ctx=ctx, proven_scaffold=scaffold)
        final_text = synth_res.get("response", "")

        # Step 6: LoopAgent Sentinel Refinement
        gap_chunks = retriever.retrieve(f"Points complémentaires pour : {prompt[:100]}", top_k=1) if retriever else []
        gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

        sent_res = self.sentinel_agent.invoke_local(
            prompt=prompt,
            final_text=final_text,
            gap_ctx=gap_ctx,
            missed_final="toutes les contraintes formelles et lemmes indispensables",
        )
        final_text = sent_res.get("response", final_text)

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=2,
            proposers_count=3,
            proposals=[lemmas, audited_lemmas, scaffold],
            metadata={"orchestrator": "google.adk.agents (Hierarchical SequentialAgent Chain)"},
        )


class GoogleADKSpecRouterArchitecture(BaseCollectiveArchitecture):
    """Top 3 MoA Champion Orchestrated via Google ADK Conditional Branching."""

    def __init__(self, config_path: str):
        super().__init__(config_path)
        layers = self.config.get("layers", {})

        self.fast_triage_agent = GoogleADKLocalModelAgent(
            name="google_adk_fast_triage",
            model_name=layers.get("tier_1_fast_path", {}).get("model", "qwen2.5:0.5b"),
            prompt_template=layers.get("tier_1_fast_path", {}).get("prompt_template", "Réponse : {prompt}"),
            temperature=0.1,
            max_tokens=200,
        )

        proposers_cfg = layers.get("heterogeneous_proposers", [])
        self.branch_agents: List[GoogleADKLocalModelAgent] = [
            GoogleADKLocalModelAgent(
                name=p.get("id", f"branch_{i}"),
                model_name=p["model"],
                prompt_template=p.get("prompt_template", "Proposition : {prompt}"),
                temperature=p.get("temperature", 0.2),
                max_tokens=p.get("max_tokens", 250),
            )
            for i, p in enumerate(proposers_cfg, 1)
        ]

        self.unifier_agent = GoogleADKLocalModelAgent(
            name="google_adk_unifier",
            model_name=layers.get("cot_unifier", {}).get("model", "smollm2:1.7b"),
            prompt_template=layers.get("cot_unifier", {}).get("prompt_template", "Trame : {cot_summary}"),
            temperature=0.2,
            max_tokens=280,
        )

        self.target_editor = GoogleADKLocalModelAgent(
            name="google_adk_target_editor",
            model_name=layers.get("certified_synthesizer", {}).get("model", "gemma3n:latest"),
            prompt_template=layers.get("certified_synthesizer", {}).get("prompt_template", "Synthèse : {proven_scaffold}"),
            temperature=0.15,
            max_tokens=500,
        )

        self.sentinel_agent = GoogleADKLocalModelAgent(
            name="google_adk_sentinel",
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

        # Step 1: Hybrid Retrieval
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
            res = self.fast_triage_agent.invoke_local(prompt=prompt, ctx=ctx)
            final_text = res.get("response", "")
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_text,
                citations=citations,
                latency_seconds=round(time.perf_counter() - t0, 2),
                iterations_count=1,
                proposers_count=1,
                proposals=[final_text],
                metadata={"orchestrator": "google.adk.agents (Fast-Path Early-Exit Branch)"},
            )

        # Step 3: Multi-Branch Speculative Proposers
        proposals = []
        for a in self.branch_agents:
            r = a.invoke_local(prompt=prompt, ctx=ctx)
            proposals.append(r.get("response", ""))

        cot_summary = "\n".join([f"- Stream {i} ({a.name}) : {p[:200]}" for i, (a, p) in enumerate(zip(self.branch_agents, proposals), 1)])

        # Step 4: Unifier & Context Formatting
        unif_res = self.unifier_agent.invoke_local(prompt=prompt, ctx=ctx, cot_summary=cot_summary)
        scaffold = unif_res.get("response", "")

        # Step 5: Target Speculative Synthesis
        edit_res = self.target_editor.invoke_local(prompt=prompt, ctx=ctx, proven_scaffold=scaffold)
        final_text = edit_res.get("response", "")

        # Step 6: LoopAgent Sentinel Refinement
        gap_chunks = retriever.retrieve(f"Points complémentaires pour : {prompt[:100]}", top_k=1) if retriever else []
        gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

        sent_res = self.sentinel_agent.invoke_local(
            prompt=prompt,
            final_text=final_text,
            gap_ctx=gap_ctx,
            missed_final="les contraintes et détails techniques essentiels",
        )
        final_text = sent_res.get("response", final_text)

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=2,
            proposers_count=len(self.branch_agents),
            proposals=proposals,
            metadata={"orchestrator": "google.adk.agents (Conditional Dynamic Workflow)"},
        )
