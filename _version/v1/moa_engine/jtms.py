"""
Disjunctive Justification Truth Maintenance System (Soft-JTMS with Disjunctive Gates).
---------------------------------------------------------------------------------------
Standalone v1 module: maintains belief states, logical dependencies, and performs cascade
invalidations without obliterating valid goals supported by alternative (OR) reasoning branches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger("moa_v1.jtms")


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

    AND = "AND"
    OR = "OR"
    K_OF_N = "K_OF_N"
    DIRECT = "DIRECT"


@dataclass
class EpistemicNode:
    """A discrete proposition, goal, hypothesis, evidence, or conclusion."""

    node_id: str
    label: str
    status: EpistemicStatus = EpistemicStatus.UNTESTED
    gate_type: GateType = GateType.AND
    k_threshold: int = 1
    belief_score: float = 0.5
    dependencies: List[str] = field(default_factory=list)
    dependents: List[str] = field(default_factory=list)
    evidence_logs: List[str] = field(default_factory=list)
    conflict_notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_active(self) -> bool:
        return self.status in (
            EpistemicStatus.VERIFIED,
            EpistemicStatus.SPECULATIVE,
            EpistemicStatus.NEUTRAL,
        )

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
        if node_id not in self.nodes:
            self.add_node(node_id=node_id, label=node_id, initial_status=EpistemicStatus.VERIFIED)

        node = self.nodes[node_id]
        node.status = EpistemicStatus.VERIFIED
        node.belief_score = max(node.belief_score, min(1.0, confidence))
        if evidence:
            node.evidence_logs.append(evidence)

        self._propagate_status(node_id)

    def refute_node(
        self,
        node_id: str,
        reason: str = "",
    ) -> List[str]:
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
            has_refuted = any(s == EpistemicStatus.REFUTED for _, s, _ in dep_statuses)
            if has_refuted:
                node.status = EpistemicStatus.REFUTED
                node.belief_score = 0.0
                return EpistemicStatus.REFUTED

            all_verified = all(s == EpistemicStatus.VERIFIED for _, s, _ in dep_statuses)
            if all_verified and dep_statuses:
                node.status = EpistemicStatus.VERIFIED
                beliefs = [b for _, _, b in dep_statuses]
                node.belief_score = min(beliefs) if beliefs else 1.0
                return EpistemicStatus.VERIFIED

            node.status = EpistemicStatus.SPECULATIVE
            return EpistemicStatus.SPECULATIVE

        elif node.gate_type == GateType.OR:
            verified_deps = [b for _, s, b in dep_statuses if s == EpistemicStatus.VERIFIED]
            if verified_deps:
                node.status = EpistemicStatus.VERIFIED
                node.belief_score = max(verified_deps)
                return EpistemicStatus.VERIFIED

            active_deps = [
                b
                for _, s, b in dep_statuses
                if s in (EpistemicStatus.SPECULATIVE, EpistemicStatus.UNTESTED, EpistemicStatus.NEUTRAL)
            ]
            if active_deps:
                node.status = EpistemicStatus.SPECULATIVE
                node.belief_score = max(active_deps) if active_deps else 0.5
                return EpistemicStatus.SPECULATIVE

            node.status = EpistemicStatus.REFUTED
            node.belief_score = 0.0
            return EpistemicStatus.REFUTED

        elif node.gate_type == GateType.K_OF_N:
            verified_count = sum(1 for _, s, _ in dep_statuses if s == EpistemicStatus.VERIFIED)
            if verified_count >= node.k_threshold:
                node.status = EpistemicStatus.VERIFIED
                return EpistemicStatus.VERIFIED

            active_count = sum(
                1
                for _, s, _ in dep_statuses
                if s in (EpistemicStatus.VERIFIED, EpistemicStatus.SPECULATIVE, EpistemicStatus.UNTESTED, EpistemicStatus.NEUTRAL)
            )
            if active_count >= node.k_threshold:
                node.status = EpistemicStatus.SPECULATIVE
                return EpistemicStatus.SPECULATIVE

            node.status = EpistemicStatus.REFUTED
            node.belief_score = 0.0
            return EpistemicStatus.REFUTED

        return node.status

    def get_verified_knowledge_core(self) -> List[Dict[str, Any]]:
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
