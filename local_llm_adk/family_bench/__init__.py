"""FamilyBench-FR package (Jalon F3, F4, F6, F8 — T6 & T8)."""

from local_llm_adk.family_bench.basket_optimizer import (
    CATALOG_PRICES,
    STORE_METADATA,
    BasketOptimizationResult,
    compute_item_line_cost,
    compute_store_subbasket_cost,
    normalize_item_key,
    optimize_family_basket,
)
from local_llm_adk.family_bench.mcp_servers import (
    VOYAGE_CATALOG,
    FamilyEnvironment,
    get_active_family_env,
    get_family_adk_tools,
    set_active_family_env,
)

__all__ = [
    "CATALOG_PRICES",
    "STORE_METADATA",
    "VOYAGE_CATALOG",
    "BasketOptimizationResult",
    "FamilyEnvironment",
    "compute_item_line_cost",
    "compute_store_subbasket_cost",
    "get_active_family_env",
    "get_family_adk_tools",
    "normalize_item_key",
    "optimize_family_basket",
    "set_active_family_env",
]
