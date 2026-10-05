#!/usr/bin/env python3
"""
Architecture Adapter for TopoSupremeOmega_M100_System3_v5
---------------------------------------------------------
Exposes the autonomous RSI champion agent from `local_autonomous_rsi_champion.py`
as a clean BaseCollectiveArchitecture compliant with moa_bench.py and moa-scientific-rigor.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
)


class TopoSupremeOmegaM100System3V5Architecture(BaseCollectiveArchitecture):
    """Clean adapter for TopoSupremeOmega_M100_System3_v5 in pure cold mode."""

    def __init__(self, config_path: Optional[str] = None):
        cfg = config_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "configs",
            "topo_supreme_omega_m100_system3_v5.json",
        )
        super().__init__(config_path=cfg)
        from local_autonomous_rsi_champion import build_unified_omega_v5_champion_agent
        self.agent = build_unified_omega_v5_champion_agent(
            db_path="output/autonomous_10_loops_shard_cold.db",
            baseline_samples_map={},
        )

    def execute(self, prompt: str, **kwargs: Any) -> ArchitectureOutput:
        item = {"instruction": prompt, "id": kwargs.get("id", prompt[:40])}
        res = self.agent.execute_prompt(item)
        text = res.get("text", "")
        return ArchitectureOutput(
            architecture_tag="topo_supreme_omega_m100_system3_v5",
            synthesized_text=text,
            metadata={
                "route": res.get("route", "COLD_RSI_SYSTEM3"),
                "latency_s": res.get("latency", 0.0),
                "tokens": res.get("tokens", 0),
            },
        )
