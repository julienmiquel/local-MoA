"""
Option B - Archétype 3: Chain-of-Thought & Deliberative MoA Engine.
-------------------------------------------------------------------
Specialized in step-by-step CoT reasoning streams, lemma cache storage,
unit invariant auditing, and self-reflective correction loops.
COMPLETELY INDEPENDENT of benchmark and evaluation frameworks.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    query_local_ollama,
)


class CoTDeliberativeMoAEngine(BaseCollectiveArchitecture):
    """Archétype CoT Délibératif : Preuve Pas-à-Pas + Audit Unitaire + Correction Réflexive."""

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
        retriever_type = cfg.get("certified_synthesizer", {}).get("retriever_type", "hybrid")
        active_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
        c = active_retriever.retrieve(prompt, top_k=1) if active_retriever else []
        ctx = c[0].chunk.content if c else ""
        if c:
            citations.append(c[0].chunk.chunk_id)

        # Stage 1: CoT Streams or Lemma Prover
        cot_outputs = []
        cot_streams = cfg.get("cot_streams", [])
        if cot_streams:
            for stream in cot_streams:
                s_tpl = stream.get("prompt_template", "Preuve CoT pas-à-pas :\nContexte : {ctx}\nQuestion : {prompt}")
                res = query_local_ollama(
                    model=stream["model"],
                    prompt=s_tpl.format(ctx=ctx[:250], prompt=prompt),
                    temp=stream.get("temperature", 0.2),
                    max_tokens=stream.get("max_tokens", 300),
                )
                txt = res.get("response", "")
                cot_outputs.append(txt)

        # Single Lemma / Proof Generator (DeepSeek-R1)
        lemma_cfg = cfg.get("lemma_prover") or cfg.get("cot_generator")
        lemmas = ""
        if lemma_cfg:
            l_tpl = lemma_cfg.get("prompt_template", "Démontre les lemmes :\nContexte : {ctx}\nQuestion : {prompt}")
            l_res = query_local_ollama(
                model=lemma_cfg["model"],
                prompt=l_tpl.format(ctx=ctx[:250], prompt=prompt),
                temp=lemma_cfg.get("temperature", 0.2),
                max_tokens=lemma_cfg.get("max_tokens", 350),
            )
            lemmas = l_res.get("response", "")
            cot_outputs.append(lemmas)

        # Stage 2: Invariant Audit / Critique
        auditor_cfg = cfg.get("unit_invariant_auditor") or cfg.get("cot_step_auditor") or cfg.get("red_team_auditor")
        audited_lemmas = lemmas
        if auditor_cfg and lemmas:
            a_tpl = auditor_cfg.get("prompt_template", "Audite les invariants et contradictions :\n{lemmas}\nQuestion : {prompt}")
            a_res = query_local_ollama(
                model=auditor_cfg["model"],
                prompt=a_tpl.format(lemmas=lemmas[:250], prompt=prompt),
                temp=auditor_cfg.get("temperature", 0.2),
                max_tokens=auditor_cfg.get("max_tokens", 250),
            )
            audited_lemmas = a_res.get("response", lemmas)

        # Stage 3: CoT Unifier / Skeleton Builder
        unifier_cfg = cfg.get("cot_unifier") or cfg.get("speculative_skeleton_builder")
        if unifier_cfg and cot_outputs:
            u_tpl = unifier_cfg.get("prompt_template", "Extrais et ordonne les étapes de raisonnement validées :\n{cot_summary}")
            cot_summary = "\n".join([f"- CoT {i}: {t[:200]}" for i, t in enumerate(cot_outputs, 1)])
            u_res = query_local_ollama(
                model=unifier_cfg["model"],
                prompt=u_tpl.format(cot_summary=cot_summary, audited_lemmas=audited_lemmas[:250], prompt=prompt),
                temp=unifier_cfg.get("temperature", 0.2),
                max_tokens=unifier_cfg.get("max_tokens", 300),
            )
            proven_scaffold = u_res.get("response", "")
        else:
            proven_scaffold = audited_lemmas or (cot_outputs[0] if cot_outputs else "")

        # Stage 4: Certified Synthesis (Gemma 3n)
        synth_cfg = cfg.get("certified_synthesizer") or cfg.get("final_synthesizer", {})
        synth_tpl = synth_cfg.get(
            "prompt_template",
            "Synthèse certifiée définitive fondée sur la chaîne de raisonnement CoT validée :\n\n{proven_scaffold}\n\nContexte RAG : {ctx}\nQuestion : {prompt}\n\nRéponse finale :",
        )
        synth_prompt = synth_tpl.format(
            proven_scaffold=proven_scaffold,
            unified_cot=proven_scaffold,
            perfected_cot=proven_scaffold,
            skeleton=proven_scaffold,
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

        # Stage 5: Sentinel Completeness Loop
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
            proposers_count=max(1, len(cot_outputs)),
            proposals=cot_outputs,
        )
