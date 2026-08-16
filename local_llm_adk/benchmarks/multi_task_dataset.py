"""
Multi-Domain Benchmark Dataset for Cross-Task Agent Generalization.
-------------------------------------------------------------------
Provides a diverse set of 5 challenging academic & engineering tasks across:
  1. Distributed Systems & Hardware-Aware Consensus (Systems & Concurrency)
  2. Formal Logic & Mathematical Proofs (MATH / GSM8K style)
  3. Software Engineering & Async Resilient Code Architecture (SWE style)
  4. Epistemic Science & Fallacy Elimination / Causal Inference (MMLU style)
  5. Dialectic Policy & Multidimensional Pareto Trade-Offs (Arena-Hard style)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class BenchmarkTask:
    """Represents a standardized evaluation task with domain metadata."""

    task_id: str
    name: str
    domain: str
    academic_benchmark_equivalent: str
    prompt: str
    key_concepts: List[str]
    evaluation_criteria: Dict[str, float]  # weights for scoring
    description: str


def get_standard_multi_task_dataset() -> List[BenchmarkTask]:
    """Returns the standardized suite of 5 multi-domain tasks."""
    return [
        BenchmarkTask(
            task_id="task_systems",
            name="Systèmes Distribués & Consensus sous Contraintes Matérielles",
            domain="Distributed Systems & Hardware Optimization",
            academic_benchmark_equivalent="Distributed-Bench / MLSys",
            prompt=(
                "Concevoir une architecture distribuée multi-agents tolérante aux pannes byzantines, "
                "optimisant le front de Pareto entre latence d'inférence sous Apple Silicon Metal MPS, "
                "décorrélation des erreurs de raisonnement stochastiques et consommation de bande passante mémoire unifiée. "
                "Spécifier les protocoles de consensus, les lois d'Amdahl associées et les mécanismes de synchronisation A2A."
            ),
            key_concepts=[
                "byzantine", "tolérance", "metal", "mps", "bande passante", "mémoire unifiée",
                "amdahl", "décorrélation", "erreur", "stochastique", "condorcet", "nitzan",
                "pareto", "frugalgpt", "latence", "asynchrone", "moa", "consensus"
            ],
            evaluation_criteria={"systems_rigor": 0.4, "hardware_awareness": 0.3, "formalism": 0.3},
            description="Évalue la capacité à concevoir une infrastructure distribuée haute performance respectant des contraintes physiques précises.",
        ),
        BenchmarkTask(
            task_id="task_math_logic",
            name="Preuves Formelles, Théorie des Jeux & Bornes Asymptotiques",
            domain="Formal Mathematics & Logic Proofs",
            academic_benchmark_equivalent="MATH / GSM8K / Putnam-Bench",
            prompt=(
                "Démontrer formellement l'existence d'un équilibre de Nash dans un jeu bayésien à information incomplète avec N agents. "
                "Établir ensuite la borne de convergence de la probabilité collective via l'inégalité de Chernoff et le théorème de Condorcet généralisé. "
                "Fournir les lemmes, les équations LaTeX et la preuve pas à pas de l'asymptotique."
            ),
            key_concepts=[
                "nash", "bayésien", "chernoff", "équilibre", "probabilité", "borne",
                "convergence", "condorcet", "lemme", "théorème", "preuve", "inégalité",
                "asymptotique", "information incomplète", "log-odds", "loi de poisson"
            ],
            evaluation_criteria={"formal_proof": 0.5, "mathematical_validity": 0.3, "latex_clarity": 0.2},
            description="Évalue la rigueur déductive, la validité mathématique et l'absence d'hallucinations dans les démonstrations formelles.",
        ),
        BenchmarkTask(
            task_id="task_software_code",
            name="Architecture Logicielle Asynchrone & Résilience (Deadlock-Free)",
            domain="Software Engineering & Code Generation",
            academic_benchmark_equivalent="SWE-bench / HumanEval",
            prompt=(
                "Spécifier et concevoir l'architecture d'un moteur d'exécution asynchrone non-bloquant sans interblocage (deadlock-free). "
                "Intégrer une gestion adaptative de la contre-pression (backpressure) par fenêtre glissante, "
                "un disjoncteur (circuit breaker) résilient avec basculement exponentiel, et les structures de données thread-safe sous-jacentes."
            ),
            key_concepts=[
                "deadlock", "asynchrone", "backpressure", "circuit breaker", "non-bloquant",
                "thread-safe", "mutex", "fenêtre glissante", "résilience", "pool",
                "exception", "fail-fast", "event loop", "latence"
            ],
            evaluation_criteria={"code_correctness": 0.4, "architectural_cohesion": 0.3, "robustness": 0.3},
            description="Évalue la compétence d'ingénierie logicielle, la robustesse algorithmique et la prévention des bugs de concurrence.",
        ),
        BenchmarkTask(
            task_id="task_epistemic_science",
            name="Raisonnement Épistémique, Paradoxe Causal & Détection de Sophismes",
            domain="Epistemic Science & Causal Reasoning",
            academic_benchmark_equivalent="MMLU-Pro / ARC-Challenge",
            prompt=(
                "Analyser et résoudre le paradoxe de Simpson dans les études observationnelles en utilisant le formalisme des graphes causaux (DAG de Pearl) et le do-calculus. "
                "Démontrer comment identifier les variables de confusion cachées et distinguer une corrélation statistique d'une relation causale réelle. "
                "Exposer les sophismes classiques associés."
            ),
            key_concepts=[
                "simpson", "pearl", "causal", "confusion", "do-calculus", "paradoxe",
                "dag", "statistique", "biais", "corrélation", "contre-factuel",
                "sophisme", "inférence", "ajustement", "variable confondante"
            ],
            evaluation_criteria={"causal_depth": 0.4, "fallacy_immunity": 0.3, "epistemic_clarity": 0.3},
            description="Évalue la résistance aux pièges cognitifs, la compréhension causale profonde et l'immunité au raisonnement fallacieux.",
        ),
        BenchmarkTask(
            task_id="task_dialectic_policy",
            name="Arbitrage Dialectique & Front de Pareto Économique / Frugal",
            domain="Dialectic Policy & Multidimensional Optimization",
            academic_benchmark_equivalent="MT-Bench / Arena-Hard",
            prompt=(
                "Arbitrer le compromis de Pareto multidimensionnel entre la souveraineté absolue des données (traitement 100% on-device local), "
                "la frugalité thermique/énergétique (TDP contraint sous 25W), et la performance cognitive maximale d'un essaim d'agents autonomes. "
                "Fournir une matrice décisionnelle quantifiée, les compromis incontournables et la synthèse politique finale."
            ),
            key_concepts=[
                "pareto", "souveraineté", "on-device", "frugalité", "thermique", "tdp",
                "arbitrage", "compromis", "matrice", "efficience", "consommation",
                "confidentialité", "gouvernance", "politique", "énergie"
            ],
            evaluation_criteria={"tradeoff_depth": 0.4, "pareto_optimality": 0.3, "synthesis_quality": 0.3},
            description="Évalue la capacité de synthèse dialectique, l'analyse d'impact multidimensionnelle et la prise de décision sous contraintes contradictoires.",
        ),
    ]
