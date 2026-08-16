"""
Google ADK Multi-Node Local LLM Orchestration Suite
====================================================
A parallel multi-agent system built on Google ADK (Agent Development Kit),
orchestrating 2 to N distinct local LLMs with OpenTelemetry instrumentation.
"""

__version__ = "1.0.0"

from local_llm_adk.telemetry import init_telemetry, get_tracer, get_meter
from local_llm_adk.models.base import BaseLocalLlm
from local_llm_adk.models.registry import register_local_models
from local_llm_adk.pipeline.workflow import AdkMultiNodePipeline, PipelineConfig

__all__ = [
    "init_telemetry",
    "get_tracer",
    "get_meter",
    "BaseLocalLlm",
    "register_local_models",
    "AdkMultiNodePipeline",
    "PipelineConfig",
]
