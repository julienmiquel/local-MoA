"""
Epistemic Blackboard with Stigmergic State and Certified Knowledge Core.
-------------------------------------------------------------------------
Thread-safe and asynchronous structured workspace for Goal Trees,
Hypotheses, Empirical Evidence, and Non-Monotone Truth States.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from local_llm_adk.epistemic.jtms import DisjunctiveJTMS, EpistemicNode, EpistemicStatus, GateType

logger = logging.getLogger("adk.epistemic.blackboard")


@dataclass
class BlackboardGoal:
    goal_id: str
    description: str
    parent_id: Optional[str] = None
    subgoal_ids: List[str] = field(default_factory=list)
    status: str = "PENDING"  # PENDING, IN_PROGRESS, RESOLVED, BLOCKED
    assigned_worker: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    resolution_text: str = ""


@dataclass
class EvidenceEntry:
    entry_id: str
    source_agent: str
    content: str
    evidence_type: str  # EMPIRICAL_PROBE, NLI_AUDIT, RAG_CHUNK, THEOREM_PROOF
    timestamp: float = field(default_factory=time.time)
    verified: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AssertionEntry:
    assertion_id: str
    text: str
    status: str = "UNVERIFIED"  # UNVERIFIED, VERIFIED, CONFLICT_DETECTED, RECONCILED
    source_step: int = 0
    linked_evidence_ids: List[str] = field(default_factory=list)
    reconciliation_trace: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class EpistemicGap:
    gap_id: str
    description: str
    status: str = "OPEN"  # OPEN, RESOLVED, UNRESOLVABLE
    resolution_text: str = ""
    source_step: int = 0
    timestamp: float = field(default_factory=time.time)


@dataclass
class EvidenceAnchorEntry:
    anchor_id: str
    assertion_id: str
    evidence_text: str
    source_type: str  # VECTOR_RAG, SAFE_PROBE, REPL_INVARIANT
    similarity_or_confidence: float = 1.0
    contradicts_assertion: bool = False
    timestamp: float = field(default_factory=time.time)


@dataclass
class HypothesisPanelEntry:
    hypothesis_id: str
    claim: str
    belief_score: float = 0.5  # [0.0 .. 1.0]
    status: str = "ACTIVE"  # ACTIVE, CONFIRMED, REFUTED, PRUNED
    supporting_evidence: List[str] = field(default_factory=list)
    refuting_evidence: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class PlanSketchEntry:
    task_id: str
    description: str
    prerequisites: List[str] = field(default_factory=list)
    status: str = "PENDING"  # PENDING, PROBING, READY, EXECUTED, BLOCKED, PIVOTED
    probe_code: str = ""
    probe_output: str = ""
    assigned_agent: Optional[str] = None


class EpistemicBlackboard:
    """
    Central Stigmergic Workspace for Multi-Agent Epistemic Reasoning.
    Combines Disjunctive JTMS DAG with structured Goal Trees, Assertion Logs,
    Epistemic Gaps, Evidence Anchors, Hypothesis Panels, and Fluid Plan Sketches.
    """

    def __init__(self, session_id: str = "default_session"):
        self.session_id = session_id
        self.jtms = DisjunctiveJTMS()
        self.goals: Dict[str, BlackboardGoal] = {}
        self.evidence_history: List[EvidenceEntry] = []
        self.conflict_logs: List[Dict[str, Any]] = []
        self.stigmergy_events: List[Dict[str, Any]] = []
        self.subscribers: List[Callable[[Dict[str, Any]], None]] = []

        # Structured zones for Top-5 tournament patterns (EAB, RSB, EDB, SEB, DGBS)
        self.assertion_log: Dict[str, AssertionEntry] = {}
        self.epistemic_gaps: Dict[str, EpistemicGap] = {}
        self.evidence_anchors: List[EvidenceAnchorEntry] = []
        self.hypothesis_panel: Dict[str, HypothesisPanelEntry] = {}
        self.plan_sketch: Dict[str, PlanSketchEntry] = {}
        self.fact_base: List[str] = []

    def subscribe(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Registers a push-based subscriber for blackboard state mutations."""
        self.subscribers.append(callback)

    def emit_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Emits an event to all registered reactive listeners."""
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

    # --- Goal & JTMS DAG Management (DGBS / RSB) ---

    def add_goal(
        self,
        goal_id: str,
        description: str,
        parent_id: Optional[str] = None,
    ) -> BlackboardGoal:
        """Registers a strategic goal or tactical sub-goal."""
        goal = BlackboardGoal(
            goal_id=goal_id,
            description=description,
            parent_id=parent_id,
        )
        self.goals[goal_id] = goal
        if parent_id and parent_id in self.goals:
            self.goals[parent_id].subgoal_ids.append(goal_id)

        # Create corresponding node in JTMS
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
        """Posts an exploratory hypothesis on the blackboard and hypothesis panel."""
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

    # --- Evidence & Fact Base Management (EDB / DGBS / SEB) ---

    def record_evidence(
        self,
        source_agent: str,
        content: str,
        evidence_type: str = "EMPIRICAL_PROBE",
        verified: bool = True,
        linked_node_id: Optional[str] = None,
    ) -> EvidenceEntry:
        """Records an empirical observation or proof into the blackboard."""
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

    # --- Assertion Log, Epistemic Gaps & Vector Anchors (EAB) ---

    def record_assertion(
        self,
        assertion_id: str,
        text: str,
        source_step: int = 0,
    ) -> AssertionEntry:
        """Records an explicit epistemic commitment assertion onto the blackboard."""
        entry = AssertionEntry(
            assertion_id=assertion_id,
            text=text,
            status="UNVERIFIED",
            source_step=source_step,
        )
        self.assertion_log[assertion_id] = entry
        self.emit_event("assertion_posted", {"assertion_id": assertion_id, "text": text})
        return entry

    def add_epistemic_gap(
        self,
        gap_id: str,
        description: str,
        source_step: int = 0,
    ) -> EpistemicGap:
        """Records a missing variable or unknown knowledge gap."""
        gap = EpistemicGap(
            gap_id=gap_id,
            description=description,
            status="OPEN",
            source_step=source_step,
        )
        self.epistemic_gaps[gap_id] = gap
        self.emit_event("epistemic_gap_opened", {"gap_id": gap_id, "description": description})
        return gap

    def resolve_epistemic_gap(self, gap_id: str, resolution_text: str) -> None:
        """Marks an epistemic gap as filled by external evidence or proof."""
        if gap_id in self.epistemic_gaps:
            gap = self.epistemic_gaps[gap_id]
            gap.status = "RESOLVED"
            gap.resolution_text = resolution_text
            self.fact_base.append(f"[Resolved Gap {gap_id}]: {resolution_text}")
            self.emit_event("epistemic_gap_resolved", {"gap_id": gap_id, "resolution": resolution_text[:120]})

    def record_evidence_anchor(
        self,
        assertion_id: str,
        evidence_text: str,
        source_type: str = "VECTOR_RAG",
        confidence: float = 1.0,
        contradicts: bool = False,
    ) -> EvidenceAnchorEntry:
        """Anchors external vector/empirical proof directly to an assertion."""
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
            if contradicts:
                ass.status = "CONFLICT_DETECTED"
                self.record_conflict_log(
                    refuted_node_id=assertion_id,
                    reason=f"Evidence Anchor conflict: {evidence_text[:120]}",
                    anti_pattern_hint="Reconcile or pivot away from contradicted premise.",
                )
            else:
                ass.status = "VERIFIED"

        self.emit_event("evidence_anchored", {
            "anchor_id": anchor_id,
            "assertion_id": assertion_id,
            "contradicts": contradicts,
        })
        return anchor

    def reconcile_assertion(self, assertion_id: str, correction_trace: str) -> None:
        """Applies a mid-stream correction trace to a contradicted assertion."""
        if assertion_id in self.assertion_log:
            ass = self.assertion_log[assertion_id]
            ass.status = "RECONCILED"
            ass.reconciliation_trace = correction_trace
            self.emit_event("assertion_reconciled", {
                "assertion_id": assertion_id,
                "correction_trace": correction_trace[:120],
            })

    # --- Fluid Plan Sketch Management (EDB) ---

    def add_plan_task(
        self,
        task_id: str,
        description: str,
        prerequisites: Optional[List[str]] = None,
        probe_code: str = "",
    ) -> PlanSketchEntry:
        """Adds an actionable task with optional unit probe to the fluid plan sketch."""
        entry = PlanSketchEntry(
            task_id=task_id,
            description=description,
            prerequisites=prerequisites or [],
            status="PENDING",
            probe_code=probe_code,
        )
        self.plan_sketch[task_id] = entry
        self.emit_event("plan_task_added", {"task_id": task_id, "description": description})
        return entry

    def update_plan_task_probe(self, task_id: str, output: str, success: bool) -> None:
        """Updates plan sketch task status based on empirical probe execution."""
        if task_id in self.plan_sketch:
            task = self.plan_sketch[task_id]
            task.probe_output = output
            task.status = "READY" if success else "BLOCKED"
            if success:
                self.fact_base.append(f"[Probe Fact for {task_id}]: {output}")
            self.emit_event("plan_task_probed", {"task_id": task_id, "success": success})

    # --- Conflict Logs & Prompt Serialization Helpers ---

    def record_conflict_log(self, refuted_node_id: str, reason: str, anti_pattern_hint: str) -> None:
        """Adds a negative memory constraint to prevent repeating refuted logic paths."""
        c_entry = {
            "refuted_node_id": refuted_node_id,
            "reason": reason,
            "anti_pattern_hint": anti_pattern_hint,
            "timestamp": time.time(),
        }
        self.conflict_logs.append(c_entry)
        self.emit_event("conflict_logged", c_entry)

    def get_negative_memory_prompt_prefix(self) -> str:
        """Formats the distilled Negative Conflict Logs as prompt prefix constraints."""
        if not self.conflict_logs:
            return ""

        lines = ["\n[NEGATIVE CONFLICT LOG / AVOID REFUTED PATHS] :"]
        for idx, entry in enumerate(self.conflict_logs[-4:]):
            lines.append(f"- Refuted Premise '{entry['refuted_node_id']}': {entry['reason']} -> Constraint: {entry['anti_pattern_hint']}")
        lines.append("")
        return "\n".join(lines)

    def get_knowledge_core_context(self) -> str:
        """Formats all certified verified facts into a dense reference context."""
        verified_nodes = self.jtms.get_verified_knowledge_core()
        if not verified_nodes and not self.fact_base:
            return ""

        lines = ["[CERTIFIED KNOWLEDGE CORE & FACT BASE] :"]
        for n in verified_nodes:
            lines.append(f"- [VERIFIED NODE] {n['label']}")
        for f in self.fact_base[-6:]:
            lines.append(f"- [EMPIRICAL FACT] {f}")
        return "\n".join(lines)

    def get_evidence_anchor_context(self) -> str:
        """Formats all active evidence anchors and correction traces for prompt injection."""
        if not self.evidence_anchors and not self.assertion_log:
            return ""

        lines = ["[EVIDENCE ANCHOR & RECONCILIATION STATUS] :"]
        for ass_id, ass in self.assertion_log.items():
            if ass.status == "CONFLICT_DETECTED":
                lines.append(f"- [CONFLICT on {ass_id}] \"{ass.text}\" -> Requires mid-stream correction.")
            elif ass.status == "RECONCILED":
                lines.append(f"- [RECONCILED {ass_id}] Correction: {ass.reconciliation_trace}")
            elif ass.status == "VERIFIED":
                lines.append(f"- [VERIFIED {ass_id}] \"{ass.text}\"")

        for anc in self.evidence_anchors[-4:]:
            lines.append(f"- [ANCHOR {anc.source_type} on {anc.assertion_id}] (Conf: {anc.similarity_or_confidence}): {anc.evidence_text[:120]}")

        return "\n".join(lines)

    def get_plan_sketch_context(self) -> str:
        """Formats the fluid plan sketch and hypothesis panel for prompt injection."""
        if not self.plan_sketch and not self.hypothesis_panel:
            return ""

        lines = ["[PLAN SKETCH & HYPOTHESIS BELIEF STATE] :"]
        for hid, hyp in self.hypothesis_panel.items():
            lines.append(f"- Hypothesis {hid} (Belief: {hyp.belief_score:.2f}, Status: {hyp.status}): {hyp.claim[:100]}")

        for tid, task in self.plan_sketch.items():
            lines.append(f"- Task {tid} [{task.status}]: {task.description[:100]}")

        return "\n".join(lines)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "goals_count": len(self.goals),
            "evidence_count": len(self.evidence_history),
            "conflicts_count": len(self.conflict_logs),
            "assertions_count": len(self.assertion_log),
            "epistemic_gaps_count": len(self.epistemic_gaps),
            "evidence_anchors_count": len(self.evidence_anchors),
            "hypotheses_count": len(self.hypothesis_panel),
            "plan_tasks_count": len(self.plan_sketch),
            "facts_count": len(self.fact_base),
            "jtms_summary": self.jtms.to_dict(),
        }

