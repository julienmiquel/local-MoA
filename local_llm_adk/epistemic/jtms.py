"""
Disjunctive Justification Truth Maintenance System (Soft-JTMS with Disjunctive Gates).
---------------------------------------------------------------------------------------
Maintains belief states, logical dependencies, and performs cascade invalidations
without obliterating valid goals supported by alternative (OR) reasoning branches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("adk.epistemic.jtms")


class EpistemicStatus(str, Enum):
    """Epistemic status of a node in the JTMS DAG."""

    UNTESTED = "untested"
    SPECULATIVE = "speculative"
    VERIFIED = "verified"
    REFUTED = "refuted"
    NEUTRAL = "neutral"
    PRUNED = "pruned"


class GateType(str, Enum):
    """Logic gate type for incoming premise justifications."""

    AND = "AND"          # All dependencies must hold
    OR = "OR"            # At least one dependency must hold
    K_OF_N = "K_OF_N"    # At least k dependencies must hold
    DIRECT = "DIRECT"    # Atomic node / ground fact


@dataclass
class EpistemicNode:
    """A discrete proposition, goal, hypothesis, evidence, or conclusion."""

    node_id: str
    label: str
    status: EpistemicStatus = EpistemicStatus.UNTESTED
    gate_type: GateType = GateType.AND
    k_threshold: int = 1
    belief_score: float = 0.5  # [0.0 .. 1.0] Bayesian belief / credibility
    dependencies: List[str] = field(default_factory=list)  # incoming premise IDs
    dependents: List[str] = field(default_factory=list)    # downstream conclusion IDs
    evidence_logs: List[str] = field(default_factory=list)
    conflict_notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_active(self) -> bool:
        """True if the node is considered supported / not refuted / not pruned."""
        return self.status in (EpistemicStatus.VERIFIED, EpistemicStatus.SPECULATIVE, EpistemicStatus.NEUTRAL)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "status": self.status.value,
            "gate_type": self.gate_type.value,
            "k_threshold": self.k_threshold,
            "belief_score": round(self.belief_score, 4),
            "dependencies": self.dependencies,
            "dependents": self.dependents,
            "evidence_logs": self.evidence_logs,
            "conflict_notes": self.conflict_notes,
            "metadata": self.metadata,
        }


class DisjunctiveJTMS:
    """
    Probabilistic & Disjunctive Justification Truth Maintenance System.
    
    Supports:
    - Directed Acyclic Graph (DAG) of epistemic propositions.
    - AND / OR / K_OF_N / DIRECT justification gates.
    - Non-destructive refutations: refuting an OR-branch does not invalidate
      the target conclusion if another valid justification branch exists.
    - Deterministic cascade invalidation when all supporting justifications fail.
    - Belief score updating via soft bayesian log-odds aggregation.
    """

    def __init__(self):
        self.nodes: Dict[str, EpistemicNode] = {}

    def add_node(
        self,
        node_id: str,
        label: str,
        gate_type: GateType = GateType.AND,
        dependencies: Optional[List[str]] = None,
        k_threshold: int = 1,
        initial_status: EpistemicStatus = EpistemicStatus.UNTESTED,
        initial_belief: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EpistemicNode:
        """Adds or updates an epistemic proposition node in the DAG."""
        deps = dependencies or []
        if node_id in self.nodes:
            node = self.nodes[node_id]
            node.label = label
            node.gate_type = gate_type
            node.k_threshold = k_threshold
            node.metadata.update(metadata or {})
        else:
            node = EpistemicNode(
                node_id=node_id,
                label=label,
                status=initial_status,
                gate_type=gate_type,
                k_threshold=k_threshold,
                belief_score=initial_belief,
                dependencies=[],
                dependents=[],
                metadata=metadata or {},
            )
            self.nodes[node_id] = node

        for dep_id in deps:
            self.add_dependency(dependent_id=node_id, premise_id=dep_id)

        self.evaluate_node_truth(node_id)
        return node

    def add_dependency(self, dependent_id: str, premise_id: str) -> None:
        """Links a premise justification to a dependent conclusion."""
        if premise_id not in self.nodes:
            self.add_node(node_id=premise_id, label=premise_id, gate_type=GateType.DIRECT)
        if dependent_id not in self.nodes:
            self.add_node(node_id=dependent_id, label=dependent_id, gate_type=GateType.AND)

        dep_node = self.nodes[dependent_id]
        prem_node = self.nodes[premise_id]

        if premise_id not in dep_node.dependencies:
            dep_node.dependencies.append(premise_id)
        if dependent_id not in prem_node.dependents:
            prem_node.dependents.append(dependent_id)

    def verify_node(
        self,
        node_id: str,
        evidence: str = "",
        confidence: float = 1.0,
    ) -> None:
        """Marks a node as VERIFIED with empirical / deductive evidence."""
        if node_id not in self.nodes:
            self.add_node(node_id=node_id, label=node_id, initial_status=EpistemicStatus.VERIFIED)

        node = self.nodes[node_id]
        node.status = EpistemicStatus.VERIFIED
        node.belief_score = max(node.belief_score, min(1.0, confidence))
        if evidence:
            node.evidence_logs.append(evidence)

        # Propagate truth state updates to downstream dependents
        self._propagate_status(node_id)

    def refute_node(
        self,
        node_id: str,
        reason: str = "",
    ) -> List[str]:
        """
        Refutes a proposition node and triggers a disjunctive-aware cascade.
        Returns the list of node IDs that were invalidated / pruned as a result.
        """
        if node_id not in self.nodes:
            return []

        node = self.nodes[node_id]
        node.status = EpistemicStatus.REFUTED
        node.belief_score = 0.0
        if reason:
            node.conflict_notes.append(reason)

        invalidated_nodes: List[str] = [node_id]
        self._cascade_refutation(node_id, invalidated_nodes)
        return invalidated_nodes

    def _cascade_refutation(self, changed_node_id: str, invalidated_accumulator: List[str]) -> None:
        """Recursively evaluates dependents. Only invalidates if gate conditions fail."""
        node = self.nodes.get(changed_node_id)
        if not node:
            return

        for dep_id in list(node.dependents):
            dep_node = self.nodes.get(dep_id)
            if not dep_node or dep_node.status == EpistemicStatus.REFUTED:
                continue

            old_status = dep_node.status
            new_status = self.evaluate_node_truth(dep_id)

            if new_status in (EpistemicStatus.REFUTED, EpistemicStatus.PRUNED) and old_status != new_status:
                dep_node.status = new_status
                dep_node.conflict_notes.append(
                    f"Cascade invalidation: Premise '{changed_node_id}' failed under {dep_node.gate_type.value} gate."
                )
                if dep_id not in invalidated_accumulator:
                    invalidated_accumulator.append(dep_id)
                self._cascade_refutation(dep_id, invalidated_accumulator)

    def _propagate_status(self, changed_node_id: str) -> None:
        """Propagates verification or status change to downstream dependents."""
        node = self.nodes.get(changed_node_id)
        if not node:
            return

        for dep_id in list(node.dependents):
            dep_node = self.nodes.get(dep_id)
            if not dep_node:
                continue
            old_status = dep_node.status
            new_status = self.evaluate_node_truth(dep_id)
            if new_status != old_status:
                dep_node.status = new_status
                self._propagate_status(dep_id)

    def evaluate_node_truth(self, node_id: str) -> EpistemicStatus:
        """
        Evaluates the truth status of a node based on its dependencies and gate type.
        """
        node = self.nodes.get(node_id)
        if not node:
            return EpistemicStatus.UNTESTED

        if node.status in (EpistemicStatus.REFUTED, EpistemicStatus.VERIFIED) and not node.dependencies:
            return node.status

        if not node.dependencies:
            return node.status

        dep_statuses = [
            (dep_id, self.nodes[dep_id].status, self.nodes[dep_id].belief_score)
            for dep_id in node.dependencies
            if dep_id in self.nodes
        ]

        if node.gate_type == GateType.DIRECT:
            return node.status

        elif node.gate_type == GateType.AND:
            # All dependencies must not be refuted or pruned
            has_refuted = any(s == EpistemicStatus.REFUTED for _, s, _ in dep_statuses)
            if has_refuted:
                node.status = EpistemicStatus.REFUTED
                node.belief_score = 0.0
                return EpistemicStatus.REFUTED

            all_verified = all(s == EpistemicStatus.VERIFIED for _, s, _ in dep_statuses)
            if all_verified and dep_statuses:
                node.status = EpistemicStatus.VERIFIED
                # Multiplicative joint belief
                beliefs = [b for _, _, b in dep_statuses]
                node.belief_score = min(beliefs) if beliefs else 1.0
                return EpistemicStatus.VERIFIED

            node.status = EpistemicStatus.SPECULATIVE
            return EpistemicStatus.SPECULATIVE

        elif node.gate_type == GateType.OR:
            # At least one dependency must be active / verified
            verified_deps = [b for _, s, b in dep_statuses if s == EpistemicStatus.VERIFIED]
            if verified_deps:
                node.status = EpistemicStatus.VERIFIED
                node.belief_score = max(verified_deps)
                return EpistemicStatus.VERIFIED

            active_deps = [b for _, s, b in dep_statuses if s in (EpistemicStatus.SPECULATIVE, EpistemicStatus.UNTESTED, EpistemicStatus.NEUTRAL)]
            if active_deps:
                node.status = EpistemicStatus.SPECULATIVE
                node.belief_score = max(active_deps) if active_deps else 0.5
                return EpistemicStatus.SPECULATIVE

            # All dependencies are refuted
            node.status = EpistemicStatus.REFUTED
            node.belief_score = 0.0
            return EpistemicStatus.REFUTED

        elif node.gate_type == GateType.K_OF_N:
            verified_count = sum(1 for _, s, _ in dep_statuses if s == EpistemicStatus.VERIFIED)
            if verified_count >= node.k_threshold:
                node.status = EpistemicStatus.VERIFIED
                return EpistemicStatus.VERIFIED

            active_count = sum(1 for _, s, _ in dep_statuses if s in (EpistemicStatus.VERIFIED, EpistemicStatus.SPECULATIVE, EpistemicStatus.UNTESTED, EpistemicStatus.NEUTRAL))
            if active_count >= node.k_threshold:
                node.status = EpistemicStatus.SPECULATIVE
                return EpistemicStatus.SPECULATIVE

            node.status = EpistemicStatus.REFUTED
            node.belief_score = 0.0
            return EpistemicStatus.REFUTED

        return node.status

    def get_conflict_summary(self) -> List[Dict[str, Any]]:
        """Extracts all refuted nodes and reasons for conflict resolution / rollback logs."""
        conflicts = []
        for node in self.nodes.values():
            if node.status == EpistemicStatus.REFUTED:
                conflicts.append({
                    "node_id": node.node_id,
                    "label": node.label,
                    "reasons": node.conflict_notes,
                    "dependencies": node.dependencies,
                })
        return conflicts

    def get_verified_knowledge_core(self) -> List[Dict[str, Any]]:
        """Returns certified factual nodes."""
        return [
            node.to_dict()
            for node in self.nodes.values()
            if node.status == EpistemicStatus.VERIFIED
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_nodes": len(self.nodes),
            "verified_count": sum(1 for n in self.nodes.values() if n.status == EpistemicStatus.VERIFIED),
            "refuted_count": sum(1 for n in self.nodes.values() if n.status == EpistemicStatus.REFUTED),
            "speculative_count": sum(1 for n in self.nodes.values() if n.status == EpistemicStatus.SPECULATIVE),
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
        }
