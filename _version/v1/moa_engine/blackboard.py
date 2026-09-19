"""
Epistemic Blackboard with Stigmergic State and Certified Knowledge Core.
-------------------------------------------------------------------------
Standalone v1 module: structured workspace for Goal Trees, Hypotheses,
Empirical Evidence, and Non-Monotone Truth States via DisjunctiveJTMS.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .jtms import DisjunctiveJTMS, EpistemicNode, EpistemicStatus, GateType

logger = logging.getLogger("moa_v1.blackboard")


@dataclass
class BlackboardGoal:
    goal_id: str
    description: str
    parent_id: Optional[str] = None
    subgoal_ids: List[str] = field(default_factory=list)
    status: str = "PENDING"
    assigned_worker: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    resolution_text: str = ""


@dataclass
class EvidenceEntry:
    entry_id: str
    source_agent: str
    content: str
    evidence_type: str
    timestamp: float = field(default_factory=time.time)
    verified: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AssertionEntry:
    assertion_id: str
    text: str
    status: str = "UNVERIFIED"
    source_step: int = 0
    linked_evidence_ids: List[str] = field(default_factory=list)
    reconciliation_trace: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class EvidenceAnchorEntry:
    anchor_id: str
    assertion_id: str
    evidence_text: str
    source_type: str
    similarity_or_confidence: float = 1.0
    contradicts_assertion: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class HypothesisPanelEntry:
    hypothesis_id: str
    claim: str
    belief_score: float = 0.5
    status: str = "ACTIVE"
    supporting_evidence: List[str] = field(default_factory=list)
    refuting_evidence: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class EpistemicBlackboard:
    """
    Central Stigmergic Workspace for Multi-Agent Epistemic Reasoning.
    """

    def __init__(self, session_id: str = "default_session"):
        self.session_id = session_id
        self.jtms = DisjunctiveJTMS()
        self.goals: Dict[str, BlackboardGoal] = {}
        self.evidence_history: List[EvidenceEntry] = []
        self.conflict_logs: List[Dict[str, Any]] = []
        self.stigmergy_events: List[Dict[str, Any]] = []
        self.subscribers: List[Callable[[Dict[str, Any]], None]] = []

        self.assertion_log: Dict[str, AssertionEntry] = {}
        self.evidence_anchors: List[EvidenceAnchorEntry] = []
        self.hypothesis_panel: Dict[str, HypothesisPanelEntry] = {}
        self.fact_base: List[str] = []

    def emit_event(self, event_type: str, data: Dict[str, Any]) -> None:
        evt = {
            "event_type": event_type,
            "timestamp": time.time(),
            "data": data,
        }
        self.stigmergy_events.append(evt)
        for sub in self.subscribers:
            try:
                sub(evt)
            except Exception as e:
                logger.warning(f"Subscriber notification failed: {e}")

    def add_goal(
        self,
        goal_id: str,
        description: str,
        parent_id: Optional[str] = None,
    ) -> BlackboardGoal:
        goal = BlackboardGoal(
            goal_id=goal_id,
            description=description,
            parent_id=parent_id,
        )
        self.goals[goal_id] = goal
        if parent_id and parent_id in self.goals:
            self.goals[parent_id].subgoal_ids.append(goal_id)

        self.jtms.add_node(
            node_id=f"goal_{goal_id}",
            label=description,
            gate_type=GateType.AND,
            initial_status=EpistemicStatus.SPECULATIVE,
        )
        self.emit_event("goal_created", {"goal_id": goal_id, "description": description})
        return goal

    def add_hypothesis(
        self,
        hypothesis_id: str,
        claim: str,
        parent_goal_id: Optional[str] = None,
        gate_type: GateType = GateType.OR,
        dependencies: Optional[List[str]] = None,
        initial_belief: float = 0.5,
    ) -> EpistemicNode:
        node = self.jtms.add_node(
            node_id=hypothesis_id,
            label=claim,
            gate_type=gate_type,
            dependencies=dependencies,
            initial_status=EpistemicStatus.SPECULATIVE,
            initial_belief=initial_belief,
        )
        if parent_goal_id:
            self.jtms.add_dependency(dependent_id=f"goal_{parent_goal_id}", premise_id=hypothesis_id)

        self.hypothesis_panel[hypothesis_id] = HypothesisPanelEntry(
            hypothesis_id=hypothesis_id,
            claim=claim,
            belief_score=initial_belief,
            status="ACTIVE",
        )

        self.emit_event("hypothesis_posted", {
            "hypothesis_id": hypothesis_id,
            "claim": claim,
            "gate_type": gate_type.value,
            "belief_score": initial_belief,
        })
        return node

    def record_evidence(
        self,
        source_agent: str,
        content: str,
        evidence_type: str = "EMPIRICAL_PROBE",
        verified: bool = True,
        linked_node_id: Optional[str] = None,
    ) -> EvidenceEntry:
        entry_id = f"ev_{len(self.evidence_history) + 1}_{int(time.time()*1000)%10000}"
        entry = EvidenceEntry(
            entry_id=entry_id,
            source_agent=source_agent,
            content=content,
            evidence_type=evidence_type,
            verified=verified,
            metadata={"linked_node_id": linked_node_id},
        )
        self.evidence_history.append(entry)

        if verified:
            self.fact_base.append(content)

        if linked_node_id:
            if verified:
                self.jtms.verify_node(linked_node_id, evidence=content)
                if linked_node_id in self.hypothesis_panel:
                    hp = self.hypothesis_panel[linked_node_id]
                    hp.supporting_evidence.append(content[:100])
                    hp.belief_score = min(1.0, hp.belief_score + 0.3)
                    hp.status = "CONFIRMED"
                self.emit_event("node_verified", {"node_id": linked_node_id, "evidence": content[:120]})
            else:
                invalidated = self.jtms.refute_node(linked_node_id, reason=content)
                if linked_node_id in self.hypothesis_panel:
                    hp = self.hypothesis_panel[linked_node_id]
                    hp.refuting_evidence.append(content[:100])
                    hp.belief_score = 0.0
                    hp.status = "REFUTED"
                self.emit_event("node_refuted", {
                    "node_id": linked_node_id,
                    "reason": content[:120],
                    "invalidated_count": len(invalidated),
                })

        return entry

    def record_assertion(
        self,
        assertion_id: str,
        text: str,
        source_step: int = 0,
    ) -> AssertionEntry:
        entry = AssertionEntry(
            assertion_id=assertion_id,
            text=text,
            status="UNVERIFIED",
            source_step=source_step,
        )
        self.assertion_log[assertion_id] = entry
        self.emit_event("assertion_posted", {"assertion_id": assertion_id, "text": text})
        return entry

    def record_evidence_anchor(
        self,
        assertion_id: str,
        evidence_text: str,
        source_type: str = "VECTOR_RAG",
        confidence: float = 1.0,
        contradicts: bool = False,
    ) -> EvidenceAnchorEntry:
        anchor_id = f"anchor_{len(self.evidence_anchors) + 1}_{int(time.time()*1000)%10000}"
        anchor = EvidenceAnchorEntry(
            anchor_id=anchor_id,
            assertion_id=assertion_id,
            evidence_text=evidence_text,
            source_type=source_type,
            similarity_or_confidence=confidence,
            contradicts_assertion=contradicts,
        )
        self.evidence_anchors.append(anchor)

        if assertion_id in self.assertion_log:
            ass = self.assertion_log[assertion_id]
            ass.linked_evidence_ids.append(anchor_id)
            ass.status = "CONFLICT_DETECTED" if contradicts else "VERIFIED"

        self.emit_event("evidence_anchored", {
            "anchor_id": anchor_id,
            "assertion_id": assertion_id,
            "contradicts": contradicts,
        })
        return anchor

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "goals_count": len(self.goals),
            "evidence_count": len(self.evidence_history),
            "conflicts_count": len(self.conflict_logs),
            "assertions_count": len(self.assertion_log),
            "evidence_anchors_count": len(self.evidence_anchors),
            "hypotheses_count": len(self.hypothesis_panel),
            "facts_count": len(self.fact_base),
            "jtms_summary": self.jtms.to_dict(),
        }
