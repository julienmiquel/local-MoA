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
    ARCHITECTURE_ALIASES,
    ARCHITECTURE_CLASS_MAP,
    get_architecture,
    get_moa_config,
    list_available_moa_architectures,
    list_available_moa_ids,
    load_all_architectures,
    resolve_architecture_alias,
)

__all__ = [
    "BaseCollectiveArchitecture",
    "ArchitectureOutput",
    "ArchitectureExecutionResult",
    "compute_co_failure_rate",
    "query_local_ollama",
    "ARCHITECTURE_ALIASES",
    "ARCHITECTURE_CLASS_MAP",
    "load_all_architectures",
    "get_architecture",
    "get_moa_config",
    "list_available_moa_ids",
    "list_available_moa_architectures",
    "resolve_architecture_alias",
]
