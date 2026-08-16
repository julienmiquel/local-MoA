"""
Agent Factory for Google ADK Pipeline Phases.
--------------------------------------------
Constructs ADK LlmAgent instances configured with specialized prompt templates,
OpenTelemetry instrumentation hooks, A2A messaging, and state mappings for each pipeline phase.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext

from local_llm_adk.nodes.node_config import NodeConfig
from local_llm_adk.telemetry import get_tracer, record_step_event

logger = logging.getLogger("adk.factory")


def _build_before_agent_callback(node: NodeConfig, phase_name: str):
    def callback(callback_context: Optional[CallbackContext] = None, **kwargs):
        tracer = get_tracer("adk.agent")
        with tracer.start_as_current_span(f"agent.{phase_name}.{node.node_id}") as span:
            span.set_attribute("node.id", node.node_id)
            span.set_attribute("node.name", node.name)
            span.set_attribute("node.role", node.role)
            span.set_attribute("model.name", node.model_spec)
            span.set_attribute("phase.name", phase_name)
            record_step_event(
                span,
                "agent_invocation_started",
                {"session_id": getattr(callback_context, "session_id", "") if callback_context else ""},
            )
        return None
    return callback


def _build_after_agent_callback(node: NodeConfig, phase_name: str):
    def callback(callback_context: Optional[CallbackContext] = None, **kwargs):
        return None
    return callback


def create_phase1_agent(node: NodeConfig) -> LlmAgent:
    """
    Creates an ADK LlmAgent for Phase 1 (Parallel Initial Generation).
    """
    instruction = (
        f"{node.persona_prompt}\n\n"
        f"[PHASE 1 - GÉNÉRATION INITIALE EN PARALLÈLE]\n"
        f"Tu es le {node.name} ({node.role}).\n"
        f"Analyse la requête fournie par l'utilisateur selon ton expertise.\n"
        f"Formule une analyse dense, argumentée et structurée en 3 points clés prioritaires (environ 150-250 mots)."
    )

    return LlmAgent(
        name=f"p1_{node.node_id}",
        description=f"Phase 1 parallel generator for {node.name}",
        model=node.model_spec,
        instruction=instruction,
        output_key=f"p1_{node.node_id}_output",
        before_agent_callback=_build_before_agent_callback(node, "phase1_generation"),
        after_agent_callback=_build_after_agent_callback(node, "phase1_generation"),
    )


def create_phase2_synthesis_agent(
    synthesizer_node: NodeConfig, all_nodes: List[NodeConfig]
) -> LlmAgent:
    """
    Creates an ADK LlmAgent for Phase 2 (Synthesis of Diverse Perspectives).
    """
    nodes_summary_list = "\n".join(
        [f"- {n.node_id} ({n.name} - {n.role})" for n in all_nodes]
    )

    instruction = (
        f"{synthesizer_node.persona_prompt}\n\n"
        f"[PHASE 2 - SYNTHÈSE & RÉSUMÉ DES POINTS DE VUE]\n"
        f"Les {len(all_nodes)} nœuds locaux ont terminé leur analyse initiale en parallèle :\n{nodes_summary_list}\n\n"
        f"Ta mission :\n"
        f"1. Résume les convergences majeures entre les nœuds.\n"
        f"2. Souligne les complémentarités et divergences techniques.\n"
        f"3. Rédige une synthèse intermédiaire claire (environ 200 mots) pour cadrer la revue critique."
    )

    return LlmAgent(
        name="phase2_synthesizer",
        description="Phase 2 perspective synthesizer",
        model=synthesizer_node.model_spec,
        instruction=instruction,
        output_key="phase2_synthesis",
        before_agent_callback=_build_before_agent_callback(synthesizer_node, "phase2_synthesis"),
        after_agent_callback=_build_after_agent_callback(synthesizer_node, "phase2_synthesis"),
    )


def create_phase3_review_agent(
    node: NodeConfig, all_nodes: List[NodeConfig]
) -> LlmAgent:
    """
    Creates an ADK LlmAgent for Phase 3 (Parallel Peer Review & Improvement Analysis).
    """
    other_nodes = [n for n in all_nodes if n.node_id != node.node_id]
    peers_list = "\n".join([f"- {n.node_id} ({n.name} - {n.role})" for n in other_nodes])

    instruction = (
        f"{node.persona_prompt}\n\n"
        f"[PHASE 3 - REVUE CRITIQUE & PROPOSITIONS D'AMÉLIORATION]\n"
        f"Tu es le {node.name} ({node.role}).\n"
        f"Voici la liste de tes pairs experts : {peers_list}\n\n"
        f"Ta mission :\n"
        f"1. Évalue la pertinence de la synthèse et des idées des pairs.\n"
        f"2. Identifie 1 à 2 points faibles ou angles morts majeurs.\n"
        f"3. Formule 2 propositions d'amélioration concrètes et immédiatement applicables."
    )

    return LlmAgent(
        name=f"p3_review_{node.node_id}",
        description=f"Phase 3 peer reviewer for {node.name}",
        model=node.model_spec,
        instruction=instruction,
        output_key=f"p3_{node.node_id}_review",
        before_agent_callback=_build_before_agent_callback(node, "phase3_review"),
        after_agent_callback=_build_after_agent_callback(node, "phase3_review"),
    )


def create_phase4_aggregation_agent(
    aggregator_node: NodeConfig, all_nodes: List[NodeConfig]
) -> LlmAgent:
    """
    Creates an ADK LlmAgent for Phase 4 (Final Consensus Aggregation & Presentation).
    """
    nodes_summary_list = "\n".join(
        [f"- {n.node_id} ({n.name} - {n.role})" for n in all_nodes]
    )

    instruction = (
        f"{aggregator_node.persona_prompt}\n\n"
        f"[PHASE 4 - AGRÉGATION FINALE & PRÉSENTATION À L'UTILISATEUR]\n"
        f"Tu es le Nœud d'Agrégation Finale.\n"
        f"Tu as accès à l'ensemble du cycle de délibération des {len(all_nodes)} nœuds ({nodes_summary_list}).\n\n"
        f"Ta mission :\n"
        f"1. Synthétise le consensus final multi-agents.\n"
        f"2. Intègre les meilleures améliorations issues de la Phase 3.\n"
        f"3. Présente un résultat final exhaustif et élégamment formaté en Markdown avec : Titre, Synthèse Exécutive, Piliers Techniques et Plan d'Action Recommandé."
    )

    return LlmAgent(
        name="phase4_final_aggregator",
        description="Phase 4 final consensus aggregator",
        model=aggregator_node.model_spec,
        instruction=instruction,
        output_key="phase4_final_result",
        before_agent_callback=_build_before_agent_callback(aggregator_node, "phase4_aggregation"),
        after_agent_callback=_build_after_agent_callback(aggregator_node, "phase4_aggregation"),
    )
