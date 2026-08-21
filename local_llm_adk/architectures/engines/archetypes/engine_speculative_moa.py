"""
Option B - Archétype 1: Speculative Draft-Target MoA Engine.
------------------------------------------------------------
Specialized in fast multi-proposer draft swarm at 260 TPS + speculative editor + sentinel loop.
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


class SpeculativeDraftTargetMoAEngine(BaseCollectiveArchitecture):
    """Archétype Spéculatif : Essaim Draft Nano + Édition Gemma 3n + Sentinel Loop."""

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
        retriever_type = cfg.get("speculative_target_editor", {}).get("retriever_type", "hybrid")
        active_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
        c = active_retriever.retrieve(prompt, top_k=1) if active_retriever else []
        ctx = c[0].chunk.content if c else ""
        if c:
            citations.append(c[0].chunk.chunk_id)

        # Stage 1: Fast Nano Proposer Drafts
        proposals = []
        weights = []
        swarm_cfg = cfg.get("heterogeneous_proposers") or \
                    cfg.get("nano_cot_draft_swarm") or \
                    cfg.get("draft_swarm") or \
                    cfg.get("tier_2_speculative_swarm", [])

        for idx, prop in enumerate(swarm_cfg, 1):
            p_tpl = prop.get("prompt_template", "Contexte : {ctx}\nQuestion : {prompt}\nÉbauche :")
            res = query_local_ollama(
                model=prop["model"],
                prompt=p_tpl.format(ctx=ctx[:250], prompt=prompt),
                temp=prop.get("temperature", 0.2),
                max_tokens=prop.get("max_tokens", 250),
            )
            txt = res.get("response", "")
            proposals.append(txt)

            p_i = prop.get("accuracy_prior", 0.80)
            weights.append(math.log(p_i / max(0.01, 1.0 - p_i)))

        # Build Weighted Draft
        cred_cfg = cfg.get("credibility_weighting", {})
        header_tpl = cred_cfg.get("draft_header_template", "Proposer {idx} (Poids w={w:.2f}) :\n{txt}")
        draft_lines = [header_tpl.format(idx=i, w=w, txt=t[:250]) for i, (t, w) in enumerate(zip(proposals, weights), 1)]
        weighted_draft = "\n\n".join(draft_lines)

        # Stage 2: Speculative Target Editor (Gemma 3n)
        editor_cfg = cfg.get("speculative_target_editor") or cfg.get("speculative_cot_editor") or cfg.get("synthesizer", {})
        editor_tpl = editor_cfg.get(
            "prompt_template",
            "Tu es l'Éditeur Principal Certifié. À partir des propositions de l'essaim :\n\n{weighted_draft}\n\nContexte RAG : {ctx}\nQuestion : {prompt}\n\nRéponse finale :",
        )
        editor_prompt = editor_tpl.format(weighted_draft=weighted_draft, ctx=ctx, prompt=prompt)
        editor_res = query_local_ollama(
            model=editor_cfg.get("model", "gemma3n:latest"),
            prompt=editor_prompt,
            temp=editor_cfg.get("temperature", 0.2),
            max_tokens=editor_cfg.get("max_tokens", 500),
        )
        final_text = editor_res.get("response", "")

        # Stage 3: Sentinel Loop
        sent_cfg = cfg.get("completeness_sentinel") or cfg.get("sentinel_loop", {})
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
