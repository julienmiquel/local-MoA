"""
Option A: Universal Declarative MoA Engine.
--------------------------------------------
A single unified execution engine capable of executing any declarative architecture
configuration from local_llm_adk/architectures/configs/*.json.

COMPLETELY INDEPENDENT of the evaluation / benchmark framework.

Pipeline Flow:
1. Context Retrieval (Hybrid, Dense, BM25, Multi-RAG or None)
2. Routing & Complexity Gating (Fast-Path Early Exit if configured)
3. Proposers / Deliberators Execution (Parallel Swarm, CoT Streams, Branching)
4. Consensus & Arbitrage (Nitzan-Paroush Log-Odds, Voting, Discrepancy Extraction, Invariant Audit)
5. Target Synthesis / Speculative Editing (Gemma 3n or configured model)
6. Guardrail Sentinel Loop (Self-Reflective Completeness & Gap Refinement)
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    query_local_ollama,
)
from local_llm_adk.architectures.prompt_checklist import prompt_checklist_from


def safe_format(template_str: str, **kwargs) -> str:
    """Safely replaces declared placeholder variables without failing on arbitrary JSON or LaTeX braces."""
    res = template_str
    for k, v in kwargs.items():
        res = res.replace(f"{{{k}}}", str(v))
    return res


# Clés de couche effectivement interprétées par execute() (toute autre clé est ignorée).
PROPOSER_KEYS = ("heterogeneous_proposers", "proposers", "cot_streams", "dynamic_proposers",
                 "nano_cot_draft_swarm", "tier_2_speculative_swarm")
REASONER_KEYS = ("lemma_prover", "cot_generator", "tier_3_deep_reasoner")
VOTER_KEYS = ("dag_intermediate_voter", "arbitrator", "cot_unifier", "speculative_skeleton_builder")
SYNTH_KEYS = ("certified_synthesizer", "speculative_target_editor", "master_synthesizer", "final_synthesizer",
              "adaptive_aggregator", "synthesizer", "mono_model")
FAST_KEYS = ("tier_1_fast_path", "tier_1_fast_nano")
SENTINEL_KEYS = ("completeness_sentinel", "sentinel_loop")
OTHER_KEYS = ("logprob_weighting", "credibility_weighting", "tier_2_deliberative_cot")
RECOGNIZED_LAYER_KEYS = frozenset(PROPOSER_KEYS + REASONER_KEYS + VOTER_KEYS + SYNTH_KEYS + FAST_KEYS
                                  + SENTINEL_KEYS + OTHER_KEYS)
_logger = logging.getLogger(__name__)
_WARNED_TAGS: set = set()


def audit_layers(config: Dict[str, Any]) -> Dict[str, Any]:
    """Pipeline RÉELLEMENT exécuté par le moteur pour une config (échecs bruyants, rapport 2026-09-27).

    `degenerate` = aucun proposeur NI synthétiseur reconnu → un seul appel au synthétiseur par défaut.
    """
    layers = config.get("layers") or {}
    keys = set(layers.keys())
    has = lambda group: any(k in keys for k in group)  # noqa: E731
    stages = [name for name, group in (("fast_path", FAST_KEYS), ("proposers", PROPOSER_KEYS),
                                       ("reasoner", REASONER_KEYS), ("voter", VOTER_KEYS),
                                       ("synthesizer", SYNTH_KEYS), ("sentinel", SENTINEL_KEYS)) if has(group)]
    unrecognized = sorted(keys - RECOGNIZED_LAYER_KEYS)
    return {
        "effective_stages": stages,
        "unrecognized_layers": unrecognized,
        "degenerate": not has(PROPOSER_KEYS) and not has(SYNTH_KEYS) and not has(REASONER_KEYS),
        "default_synthesizer": not has(SYNTH_KEYS),
    }


def strict_layers() -> bool:
    return str(os.environ.get("MOA_STRICT_LAYERS", "0")).strip().lower() in ("1", "true", "yes", "on")


class DeclarativeMoAEngine(BaseCollectiveArchitecture):
    """Universal Declarative MoA Architecture Engine (Option A)."""

    def layer_audit(self) -> Dict[str, Any]:
        """Audit mis en cache ; avertit une fois par tag si des couches sont ignorées ; lève en mode strict."""
        audit = getattr(self, "_layer_audit_cache", None)
        if audit is None:
            audit = audit_layers(self.config)
            self._layer_audit_cache = audit
        problem = audit["unrecognized_layers"] or audit["degenerate"]
        if problem and strict_layers():
            raise ValueError(
                f"[{self.architecture_tag}] config non exécutable fidèlement par DeclarativeMoAEngine : couches ignorées "
                f"{audit['unrecognized_layers']} ; étapes réelles {audit['effective_stages'] or ['synthèse par défaut seule']}"
                f"{' (DÉGÉNÉRÉE : un seul appel au synthétiseur par défaut)' if audit['degenerate'] else ''}. "
                f"MOA_STRICT_LAYERS=0 pour exécuter quand même.")
        if problem and self.architecture_tag not in _WARNED_TAGS:
            _WARNED_TAGS.add(self.architecture_tag)
            _logger.warning("[%s] couches ignorées par DeclarativeMoAEngine : %s ; étapes réelles : %s%s",
                            self.architecture_tag, audit["unrecognized_layers"], audit["effective_stages"],
                            " — DÉGÉNÉRÉE (1 appel au synthétiseur par défaut)" if audit["degenerate"] else "")
        return audit

    def _should_fast_path_exit(self, prompt: str, complexity: str) -> bool:
        """Determines if a query qualifies for early-exit fast-path routing."""
        routing_cfg = self.config.get("layers", {}).get("tier_1_fast_path") or \
                      self.config.get("layers", {}).get("tier_1_fast_nano")
        if not routing_cfg:
            return False
        from local_llm_adk.tools.llm_complexity_classifier import LLMComplexityClassifier
        is_complex = LLMComplexityClassifier.is_complex_query(prompt, complexity_hint=complexity)
        return not is_complex

    def execute(
        self,
        *args,
        prompt: Optional[str] = None,
        task_id: str = "default_task",
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ArchitectureOutput:
        # Resolve positional arguments
        if len(args) == 1:
            prompt = args[0]
        elif len(args) == 2:
            task_id, prompt = args[0], args[1]
        elif len(args) == 3:
            task_id, prompt, _ = args[0], args[1], args[2]
        elif len(args) == 4:
            task_id, prompt, _, complexity = args[0], args[1], args[2], args[3]
        elif len(args) >= 5:
            task_id, prompt, _, complexity, retrievers = args[0], args[1], args[2], args[3], args[4]

        prompt = prompt or ""
        audit = self.layer_audit()
        prompt_checklist = prompt_checklist_from(prompt)

        t0 = time.perf_counter()
        citations: List[str] = []
        iterations = 1
        layers = self.config.get("layers", {})
        active_retrievers = retrievers or {}

        # ---------------------------------------------------------
        # Phase 1: Dynamic Retrieval
        # ---------------------------------------------------------
        retriever_type = "hybrid"
        for l_key in ["synthesizer", "certified_synthesizer", "speculative_target_editor", "master_synthesizer", "tier_2_deliberative_cot"]:
            if l_key in layers and "retriever_type" in layers[l_key]:
                retriever_type = layers[l_key]["retriever_type"]
                break

        ctx = ""
        if retriever_type != "none":
            active_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
            if active_retriever:
                chunks = active_retriever.retrieve(prompt, top_k=1)
                if chunks:
                    ctx = chunks[0].chunk.content
                    citations.append(chunks[0].chunk.chunk_id)

        # ---------------------------------------------------------
        # Phase 2: Fast-Path Early Exit Gating
        # ---------------------------------------------------------
        if self._should_fast_path_exit(prompt, complexity):
            fast_cfg = layers.get("tier_1_fast_path") or layers.get("tier_1_fast_nano")
            template = fast_cfg.get("prompt_template", "Réponse directe :\nContexte : {ctx}\nQuestion : {prompt}")
            res = query_local_ollama(
                model=fast_cfg["model"],
                prompt=safe_format(template, ctx=ctx, prompt=prompt),
                temp=fast_cfg.get("temperature", 0.1),
                max_tokens=fast_cfg.get("max_tokens", 250),
            )
            final_text = res.get("response", "")
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_text,
                citations=citations,
                latency_seconds=round(time.perf_counter() - t0, 2),
                iterations_count=iterations,
                proposers_count=1,
                proposals=[final_text],
                metadata={"layer_audit": audit, "routed_category": "FAST_PATH"},
            )

        # ---------------------------------------------------------
        # Phase 3: Proposers / Deliberators Execution
        # ---------------------------------------------------------
        proposals: List[str] = []
        weights: List[float] = []

        proposer_list = layers.get("heterogeneous_proposers") or \
                        layers.get("proposers") or \
                        layers.get("cot_streams") or \
                        layers.get("dynamic_proposers") or \
                        layers.get("nano_cot_draft_swarm") or \
                        layers.get("tier_2_speculative_swarm")

        if proposer_list:
            for idx, prop in enumerate(proposer_list, 1):
                p_template = prop.get("prompt_template", "Contexte : {ctx}\nQuestion : {prompt}\nProposition :")
                p_prompt = safe_format(
                    p_template,
                    ctx=ctx[:250],
                    prompt=prompt,
                    id=prop.get("id", f"p{idx}"),
                )
                res = query_local_ollama(
                    model=prop["model"],
                    prompt=p_prompt,
                    temp=prop.get("temperature", 0.2),
                    max_tokens=prop.get("max_tokens", 250),
                )
                txt = res.get("response", "")
                proposals.append(txt)

                # Nitzan-Paroush Log-Odds or Dynamic LogProb Certainty weight
                if "logprob_weighting" in layers or prop.get("use_logprob", False):
                    w = res.get("logprob_weight", math.log(prop.get("accuracy_prior", 0.80) / max(0.01, 1.0 - prop.get("accuracy_prior", 0.80))))
                else:
                    p_i = prop.get("accuracy_prior", 0.80)
                    w = math.log(p_i / max(0.01, 1.0 - p_i))
                weights.append(w)

        # Handle Single Reasoner / Lemma Prover (e.g. DeepSeek-R1 / Lemma Store)
        reasoner_cfg = layers.get("lemma_prover") or layers.get("cot_generator") or layers.get("tier_3_deep_reasoner")
        lemma_proof = ""
        if reasoner_cfg:
            r_template = reasoner_cfg.get("prompt_template", "Démontre les lemmes formels :\nContexte : {ctx}\nQuestion : {prompt}")
            r_res = query_local_ollama(
                model=reasoner_cfg.get("model") or reasoner_cfg.get("reasoner_model", "deepseek-r1:1.5b"),
                prompt=safe_format(r_template, ctx=ctx[:250], prompt=prompt),
                temp=reasoner_cfg.get("temperature", 0.2),
                max_tokens=reasoner_cfg.get("max_tokens", 350),
            )
            lemma_proof = r_res.get("response", "")
            proposals.append(lemma_proof)

        # ---------------------------------------------------------
        # Phase 4: Consensus, Weighting & Intermediate Arbitration
        # ---------------------------------------------------------
        intermediate_draft = ""
        cred_cfg = layers.get("credibility_weighting")
        if cred_cfg and proposals:
            header_tpl = cred_cfg.get("draft_header_template", "Proposer {idx} (Poids w={w:.2f}) :\n{txt}")
            draft_lines = [
                safe_format(header_tpl, idx=i, w=w, txt=t[:250])
                for i, (t, w) in enumerate(zip(proposals, weights), 1)
            ]
            intermediate_draft = "\n\n".join(draft_lines)

        # Intermediate DAG Node Voter / Discrepancy Extractor / CoT Unifier
        voter_cfg = layers.get("dag_intermediate_voter") or \
                    layers.get("arbitrator") or \
                    layers.get("cot_unifier") or \
                    layers.get("speculative_skeleton_builder")
        if voter_cfg and proposals:
            v_template = voter_cfg.get("prompt_template", "Évalue et classe ces propositions :\n{p1}\n{p2}")
            v_prompt = safe_format(
                v_template,
                p1=proposals[0][:200] if len(proposals) > 0 else "",
                p2=proposals[1][:200] if len(proposals) > 1 else "",
                cot_summary="\n".join([f"- Stream {i}: {p[:150]}" for i, p in enumerate(proposals, 1)]),
                audited_lemmas=lemma_proof[:250],
                prompt=prompt,
            )
            v_res = query_local_ollama(
                model=voter_cfg["model"],
                prompt=v_prompt,
                temp=voter_cfg.get("temperature", 0.2),
                max_tokens=voter_cfg.get("max_tokens", 300),
            )
            intermediate_draft = v_res.get("response", intermediate_draft)

        # ---------------------------------------------------------
        # Phase 5: Target Synthesis / Speculative Editing (Gemma 3n)
        # ---------------------------------------------------------
        synth_cfg = layers.get("certified_synthesizer") or \
                    layers.get("speculative_target_editor") or \
                    layers.get("master_synthesizer") or \
                    layers.get("final_synthesizer") or \
                    layers.get("adaptive_aggregator") or \
                    layers.get("synthesizer") or \
                    layers.get("mono_model")

        synth_model = synth_cfg.get("model", "gemma3n:latest") if synth_cfg else "gemma3n:latest"
        default_synth_tpl = (
            "Synthèse certifiée définitive :\n\n"
            "{weighted_draft}\n"
            "{proof}\n"
            "Contexte RAG : {ctx}\n"
            "Question : {prompt}\n\n"
            "Réponse finale :"
        )
        synth_tpl = synth_cfg.get("prompt_template", default_synth_tpl) if synth_cfg else default_synth_tpl

        synth_prompt = safe_format(
            synth_tpl,
            weighted_draft=intermediate_draft,
            drafts=intermediate_draft,
            skeleton=intermediate_draft or lemma_proof,
            proof=lemma_proof,
            lemmas=lemma_proof,
            proven_scaffold=intermediate_draft or lemma_proof,
            unified_cot=intermediate_draft or lemma_proof,
            perfected_cot=intermediate_draft or lemma_proof,
            voted_context=intermediate_draft,
            d1=proposals[0][:200] if len(proposals) > 0 else "",
            d2=proposals[1][:200] if len(proposals) > 1 else "",
            p1=proposals[0][:200] if len(proposals) > 0 else "",
            p2=proposals[1][:200] if len(proposals) > 1 else "",
            p3=proposals[2][:200] if len(proposals) > 2 else "",
            ctx=ctx,
            prompt=prompt,
        )

        synth_res = query_local_ollama(
            model=synth_model,
            prompt=synth_prompt,
            temp=synth_cfg.get("temperature", 0.2) if synth_cfg else 0.2,
            max_tokens=synth_cfg.get("max_tokens", 500) if synth_cfg else 500,
        )
        final_text = synth_res.get("response", "")

        # ---------------------------------------------------------
        # Phase 6: Sentinel Completeness & Guardrail Loop
        # ---------------------------------------------------------
        sent_cfg = layers.get("completeness_sentinel") or layers.get("sentinel_loop")
        if sent_cfg and sent_cfg.get("enabled", True):
            iterations += 1
            gap_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
            gap_chunks = gap_retriever.retrieve(f"Points complémentaires pour: {prompt[:100]}", top_k=1) if gap_retriever else []
            gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""

            sent_tpl = sent_cfg.get(
                "prompt_template",
                "{final_text}\nComplément RAG: {gap_ctx}\nVérifie et complète si nécessaire pour la question : {prompt}",
            )
            sent_prompt = safe_format(
                sent_tpl,
                final_text=final_text,
                gap_ctx=gap_ctx,
                prompt=prompt,
                missed_final="les contraintes et détails techniques clés",
            )
            refine_res = query_local_ollama(
                model=sent_cfg.get("refiner_model", "gemma3n:latest"),
                prompt=sent_prompt,
                temp=sent_cfg.get("temperature", 0.2),
                max_tokens=sent_cfg.get("max_tokens", 500),
            )
            final_text = refine_res.get("response", final_text)

        n_proposers = max(1, len(proposals))
        total_lat = round(time.perf_counter() - t0, 2)

        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()] if prompt_checklist else []
        completeness = ((len(matched) / max(1, len(prompt_checklist))) * 100.0) if prompt_checklist else 100.0
        final_score = completeness

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=total_lat,
            iterations_count=iterations,
            proposers_count=n_proposers,
            proposals=proposals,
            score=round(final_score, 1),
            completeness_percent=round(completeness, 1),
            grounding_percent=round(completeness, 1),
            task_id=task_id,
            metadata={"layer_audit": audit},
        )
