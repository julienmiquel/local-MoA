"""
Trace Exporter and Audit Trail Manager for Benchmark Executions
--------------------------------------------------------------
Saves granular stage-by-step intermediate traces, decomposed reasoning tokens (<think>, CoT),
and routing decisions to individual JSON trace files keyed by generation ID.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

from local_llm_adk.architectures.base_architecture import ArchitectureOutput

DEFAULT_TRACES_DIR = "output/traces"


def export_generation_trace(
    generation_id: Any,
    instruction: str,
    arch_output: ArchitectureOutput,
    dataset: str = "benchmark",
    traces_dir: str = DEFAULT_TRACES_DIR,
    extra_eval: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Exports a comprehensive audit JSON trace for an individual generation.

    Args:
        generation_id: Integer or string uniquely identifying the generation / prompt index.
        instruction: Prompt / instruction given to the architecture.
        arch_output: ArchitectureOutput instance produced by the architecture.
        dataset: Dataset tag or name (e.g. 'alpaca_eval', 'long_form_bench').
        traces_dir: Target directory where trace files are stored.
        extra_eval: Optional judge scores or verification metrics.

    Returns:
        Absolute filepath to the written JSON trace file.
    """
    os.makedirs(traces_dir, exist_ok=True)

    routed_intent = arch_output.metadata.get("routed_intent", "UNKNOWN")
    if isinstance(generation_id, int):
        filename = f"trace_gen_{generation_id:04d}_{routed_intent}.json"
    else:
        filename = f"trace_gen_{generation_id}_{routed_intent}.json"

    filepath = os.path.join(traces_dir, filename)

    trace_data = {
        "generation_id": generation_id,
        "timestamp": datetime.now().isoformat(),
        "dataset": dataset,
        "instruction": instruction,
        "architecture_tag": arch_output.architecture_tag,
        "routed_intent": routed_intent,
        "routing_engine": arch_output.metadata.get("routing_engine", "unknown"),
        "routing_latency_s": arch_output.metadata.get("routing_latency_s", 0.0),
        "total_latency_s": arch_output.latency_seconds,
        "tokens_count": arch_output.total_tokens,
        "char_len": len(arch_output.final_text),
        "word_len": len(arch_output.final_text.split()),
        "intermediate_stages_count": len(arch_output.intermediate_traces),
        "intermediate_traces": arch_output.intermediate_traces,
        "decomposed_reasoning_tokens": arch_output.raw_reasoning_tokens,
        "evaluation": extra_eval or {},
        "final_output": arch_output.final_text,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(trace_data, f, indent=2, ensure_ascii=False)

    return filepath
