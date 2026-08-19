"""
Modular Multi-Agent Architectures Package.
------------------------------------------
"""

from local_llm_adk.architectures.base_architecture import (
    ArchitectureExecutionResult,
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    compute_co_failure_rate,
    query_local_ollama,
)
from local_llm_adk.architectures.registry import (
    ARCHITECTURE_CLASS_MAP,
    load_all_architectures,
)

__all__ = [
    "BaseCollectiveArchitecture",
    "ArchitectureOutput",
    "ArchitectureExecutionResult",
    "compute_co_failure_rate",
    "query_local_ollama",
    "ARCHITECTURE_CLASS_MAP",
    "load_all_architectures",
]
