"""
Benchmarks Package for Multi-Agent Topologies, Combinatorics & Cross-Task Generalization.
"""

from local_llm_adk.benchmarks.alpacaeval_evaluator import AlpacaEvalMetricsEvaluator
from local_llm_adk.benchmarks.combinatorial_generator import (
    CombinatorialConfig,
    build_30_combinatorial_configs,
)
from local_llm_adk.benchmarks.cross_task_runner import MultiTaskGeneralizationRunner
from local_llm_adk.benchmarks.evaluator import BenchmarkEvaluation, CombinatorialEvaluator
from local_llm_adk.benchmarks.multi_task_dataset import BenchmarkTask, get_standard_multi_task_dataset
from local_llm_adk.benchmarks.runner import STANDARDIZED_BENCHMARK_TASK, BenchmarkRunner
from local_llm_adk.benchmarks.deepswe_dataset import (
    DeepSWETask,
    download_and_build_official_deepswe_dataset,
    load_official_deepswe_tasks,
)
from local_llm_adk.benchmarks.deepswe_evaluator import (
    DeepSWEArchitectureEvaluator,
    DeepSWETaskEvaluation,
)
from local_llm_adk.benchmarks.stability_evaluator import (
    CrossTaskStabilityEvaluator,
    CrossTaskTopologySummary,
    GlobalStabilityAnalysis,
)

__all__ = [
    "AlpacaEvalMetricsEvaluator",
    "CombinatorialConfig",
    "build_30_combinatorial_configs",
    "BenchmarkEvaluation",
    "CombinatorialEvaluator",
    "BenchmarkRunner",
    "STANDARDIZED_BENCHMARK_TASK",
    "BenchmarkTask",
    "get_standard_multi_task_dataset",
    "CrossTaskStabilityEvaluator",
    "CrossTaskTopologySummary",
    "GlobalStabilityAnalysis",
    "MultiTaskGeneralizationRunner",
    "DeepSWETask",
    "download_and_build_official_deepswe_dataset",
    "load_official_deepswe_tasks",
    "DeepSWEArchitectureEvaluator",
    "DeepSWETaskEvaluation",
]
