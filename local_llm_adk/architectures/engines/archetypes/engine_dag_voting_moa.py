"""
Option B - Archétype 2: DAG Voting & Graph-of-Thoughts MoA Engine.
------------------------------------------------------------------
Specialized in intermediate DAG node voting, Nitzan-Paroush log-odds weighting,
semantic gating, discrepancy arbitration, and backtrack exploration.
COMPLETELY INDEPENDENT of benchmark and evaluation frameworks.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    query_local_ollama,
)


class DAGVotingMoAEngine(BaseCollectiveArchitecture):
    """Archétype DAG Voting : Graph-of-Thoughts + Nitzan-Paroush + Arbitrage."""

    def execute(
        self,
        *args,
        prompt: Optional[str] = None,
        task_id: str = "default_task",
        required_facts: Optional[List[str]] = None,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ArchitectureOutput:
        if len(args) == 1:
            prompt = args[0]
        elif len(args) == 2:
            task_id, prompt = args[0], args[1]
        elif len(args) == 3:
            task_id, prompt, required_facts = args[0], args[1], args[2]
        elif len(args) == 4:
            task_id, prompt, required_facts, complexity = args[0], args[1], args[2], args[3]
        elif len(args) >= 5:
            task_id, prompt, required_facts, complexity, retrievers = args[0], args[1], args[2], args[3], args[4]

        prompt = prompt or ""
        required_facts = required_facts or []

        t0 = time.perf_counter()
        citations: List[str] = []
        iterations = 1
        cfg = self.config.get("layers", {})
        active_retrievers = retrievers or {}

        # Retrieval
        retriever_type = cfg.get("synthesizer", {}).get("retriever_type", "hybrid")
        active_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
        c = active_retriever.retrieve(prompt, top_k=1) if active_retriever else []
        ctx = c[0].chunk.content if c else ""
        if c:
            citations.append(c[0].chunk.chunk_id)

        # Node 1: Multi-Proposers or DAG Branches
        proposals = []
        weights = []
        props_cfg = cfg.get("proposers") or cfg.get("dynamic_proposers") or cfg.get("dag_nodes", [])

        for idx, prop in enumerate(props_cfg, 1):
            p_tpl = prop.get("prompt_template", "Contexte : {ctx}\nQuestion : {prompt}\nNœud DAG :")
            res = query_local_ollama(
                model=prop["model"],
                prompt=p_tpl.format(ctx=ctx[:250], prompt=prompt, id=prop.get("id", f"node_{idx}")),
                temp=prop.get("temperature", 0.2),
                max_tokens=prop.get("max_tokens", 250),
            )
            txt = res.get("response", "")
            proposals.append(txt)

            p_i = prop.get("accuracy_prior", 0.80)
            weights.append(math.log(p_i / max(0.01, 1.0 - p_i)))

        # Node 2: Intermediate Voting & Aggregation (SmolLM2 or Llama)
        voter_cfg = cfg.get("dag_intermediate_voter") or cfg.get("arbitrator") or {}
        if voter_cfg and len(proposals) >= 2:
            vote_tpl = voter_cfg.get(
                "prompt_template",
                "Évalue et classe ces propositions par ordre de pertinence :\n1. {p1}\n2. {p2}",
            )
            vote_prompt = vote_tpl.format(
                p1=proposals[0][:200] if len(proposals) > 0 else "",
                p2=proposals[1][:200] if len(proposals) > 1 else "",
            )
            vote_res = query_local_ollama(
                model=voter_cfg.get("model", "smollm2:1.7b"),
                prompt=vote_prompt,
                temp=voter_cfg.get("temperature", 0.2),
                max_tokens=voter_cfg.get("max_tokens", 250),
            )
            voted_context = vote_res.get("response", "")
        else:
            draft_lines = [f"Nœud {i} (Poids w={w:.2f}) :\n{t[:250]}" for i, (t, w) in enumerate(zip(proposals, weights), 1)]
            voted_context = "\n\n".join(draft_lines)

        # Node 3: Final Synthesis (Gemma 3n)
        synth_cfg = cfg.get("synthesizer") or cfg.get("certified_synthesizer") or cfg.get("adaptive_aggregator", {})
        synth_tpl = synth_cfg.get(
            "prompt_template",
            "Synthèse finale certifiée à partir des nœuds du DAG validés :\n\n{voted_context}\n\nContexte RAG : {ctx}\nQuestion : {prompt}\n\nRéponse définitive :",
        )
        synth_prompt = synth_tpl.format(
            voted_context=voted_context,
            weighted_draft=voted_context,
            p1=proposals[0][:200] if len(proposals) > 0 else "",
            p2=proposals[1][:200] if len(proposals) > 1 else "",
            p3=proposals[2][:200] if len(proposals) > 2 else "",
            ctx=ctx,
            prompt=prompt,
        )
        synth_res = query_local_ollama(
            model=synth_cfg.get("model", "gemma3n:latest"),
            prompt=synth_prompt,
            temp=synth_cfg.get("temperature", 0.2),
            max_tokens=synth_cfg.get("max_tokens", 500),
        )
        final_text = synth_res.get("response", "")

        # Node 4: Completeness Sentinel Loop
        sent_cfg = cfg.get("completeness_sentinel", {})
        if sent_cfg.get("enabled", True):
            iterations += 1
            gap_chunks = active_retriever.retrieve(f"Points complémentaires pour: {prompt[:100]}", top_k=1) if active_retriever else []
            gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""
            sent_tpl = sent_cfg.get(
                "prompt_template",
                "{final_text}\nComplément RAG: {gap_ctx}\nComplète et affine pour la question : {prompt}",
            )
            sent_prompt = sent_tpl.format(final_text=final_text, gap_ctx=gap_ctx, prompt=prompt, missed_final="")
            refine_res = query_local_ollama(
                model=sent_cfg.get("refiner_model", "gemma3n:latest"),
                prompt=sent_prompt,
                temp=sent_cfg.get("temperature", 0.2),
                max_tokens=sent_cfg.get("max_tokens", 500),
            )
            final_text = refine_res.get("response", final_text)

        total_lat = round(time.perf_counter() - t0, 2)

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=total_lat,
            iterations_count=iterations,
            proposers_count=len(proposals),
            proposals=proposals,
        )
