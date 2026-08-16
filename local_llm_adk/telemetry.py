"""
OpenTelemetry Instrumentation for Google ADK Local LLM Multi-Node Orchestration.
--------------------------------------------------------------------------------
Provides full distributed tracing, live console span streaming, metrics collection,
and structured telemetry logging across all pipeline phases, parallel agents, and local LLM calls.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import sys
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode

logger = logging.getLogger("adk.telemetry")


class LiveConsoleSpanProcessor(SpanProcessor):
    """
    Custom SpanProcessor that renders human-readable OpenTelemetry span events
    live in the terminal as spans start, execute, add events, and finish.
    """

    def __init__(self, enabled: bool = True, show_details: bool = True):
        self.enabled = enabled
        self.show_details = show_details

    def on_start(self, span: ReadableSpan, parent_context: Optional[Any] = None) -> None:
        if not self.enabled:
            return
        now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        span_id = format(span.get_span_context().span_id, "016x")
        trace_id = format(span.get_span_context().trace_id, "032x")
        
        cyan = "\033[96m"
        green = "\033[92m"
        dim = "\033[2m"
        reset = "\033[0m"

        prefix = "📡 [OTel START]"
        if span.name.startswith("phase.") or "phase" in span.name.lower():
            prefix = f"{cyan}🌐 [OTel PHASE START]{reset}"
        elif span.name.startswith("node.") or span.name.startswith("agent."):
            prefix = f"{green}🤖 [OTel NODE START]{reset}"
        elif span.name.startswith("local_llm."):
            prefix = f"⚡ [OTel LLM CALL]"

        print(
            f"{dim}[{now_str}]{reset} {prefix} {span.name:<34} "
            f"{dim}(span: {span_id[:8]}.. trace: {trace_id[:8]}..){reset}",
            file=sys.stderr,
            flush=True,
        )

    def on_end(self, span: ReadableSpan) -> None:
        if not self.enabled:
            return
        now_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        span_id = format(span.get_span_context().span_id, "016x")
        
        duration_ms = 0.0
        if span.end_time and span.start_time:
            duration_ms = (span.end_time - span.start_time) / 1e6

        status_str = "OK" if span.status.status_code in (StatusCode.OK, StatusCode.UNSET) else "ERROR"
        
        attrs = span.attributes or {}
        attr_summary = []
        if "node.id" in attrs:
            attr_summary.append(f"node={attrs['node.id']}")
        if "model.name" in attrs:
            attr_summary.append(f"model={attrs['model.name']}")
        if "tokens.generated" in attrs:
            attr_summary.append(f"tokens={attrs['tokens.generated']}")
        if "tokens_per_second" in attrs:
            attr_summary.append(f"speed={attrs['tokens_per_second']:.1f}t/s")
        if "nodes.count" in attrs:
            attr_summary.append(f"nodes_count={attrs['nodes.count']}")

        attr_text = f" [{', '.join(attr_summary)}]" if attr_summary else ""
        
        color = "\033[92m" if status_str == "OK" else "\033[91m"
        dim = "\033[2m"
        reset = "\033[0m"

        print(
            f"{dim}[{now_str}]{reset} {color}✔ [OTel END]{reset}   {span.name:<34} "
            f"duration={duration_ms:>7.1f}ms status={status_str}{attr_text}",
            file=sys.stderr,
            flush=True,
        )

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class TelemetryManager:
    """
    Singleton manager for OpenTelemetry traces, metrics, and memory collectors.
    """

    _instance: Optional[TelemetryManager] = None

    def __init__(
        self,
        service_name: str = "google-adk-local-llm",
        service_version: str = "1.0.0",
        enable_live_console: bool = True,
        enable_raw_console_exporter: bool = False,
    ):
        self.service_name = service_name
        self.service_version = service_version
        self.in_memory_exporter = InMemorySpanExporter()
        self.metric_reader = InMemoryMetricReader()
        
        # Build resource
        self.resource = Resource.create(
            {
                "service.name": service_name,
                "service.version": service_version,
                "environment": "local-silicon",
                "framework": "google-adk",
                "orchestrator.type": "multi-node-parallel",
            }
        )

        # Set up TracerProvider
        self.tracer_provider = TracerProvider(resource=self.resource)
        
        # Attach in-memory exporter
        self.tracer_provider.add_span_processor(
            SimpleSpanProcessor(self.in_memory_exporter)
        )

        # Attach live console processor
        self.live_processor = LiveConsoleSpanProcessor(enabled=enable_live_console)
        self.tracer_provider.add_span_processor(self.live_processor)

        if enable_raw_console_exporter:
            self.tracer_provider.add_span_processor(
                SimpleSpanProcessor(ConsoleSpanExporter())
            )

        # Safely assign global TracerProvider only if not already configured
        current_tp = trace.get_tracer_provider()
        if not isinstance(current_tp, TracerProvider):
            try:
                trace.set_tracer_provider(self.tracer_provider)
            except Exception:
                pass
            
        self.tracer = self.tracer_provider.get_tracer(service_name, service_version)

        # Set up MeterProvider
        self.meter_provider = MeterProvider(
            resource=self.resource,
            metric_readers=[self.metric_reader],
        )
        current_mp = metrics.get_meter_provider()
        if not isinstance(current_mp, MeterProvider):
            try:
                metrics.set_meter_provider(self.meter_provider)
            except Exception:
                pass
        self.meter = self.meter_provider.get_meter(service_name, service_version)

        # Register Metrics
        self.pipeline_duration_hist = self.meter.create_histogram(
            name="adk_pipeline_duration_seconds",
            description="Total duration of the ADK multi-node pipeline execution in seconds",
            unit="s",
        )
        self.node_duration_hist = self.meter.create_histogram(
            name="adk_node_execution_seconds",
            description="Execution duration of individual ADK nodes in seconds",
            unit="s",
        )
        self.tokens_generated_counter = self.meter.create_counter(
            name="adk_tokens_generated_total",
            description="Total tokens generated across all local LLM nodes",
            unit="tokens",
        )
        self.tokens_speed_hist = self.meter.create_histogram(
            name="adk_tokens_per_second",
            description="Generation speed in tokens per second for local LLMs",
            unit="tokens/s",
        )
        self.phase_counter = self.meter.create_counter(
            name="adk_phases_executed_total",
            description="Count of executed pipeline phases",
            unit="phases",
        )
        self.node_invocations_counter = self.meter.create_counter(
            name="adk_node_invocations_total",
            description="Total number of agent node invocations",
            unit="invocations",
        )

    @classmethod
    def get_instance(cls) -> TelemetryManager:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def init(
        cls,
        service_name: str = "google-adk-local-llm",
        service_version: str = "1.0.0",
        enable_live_console: bool = True,
        enable_raw_console_exporter: bool = False,
    ) -> TelemetryManager:
        if cls._instance is not None:
            cls._instance.live_processor.enabled = enable_live_console
            cls._instance.clear_spans()
            return cls._instance

        cls._instance = cls(
            service_name=service_name,
            service_version=service_version,
            enable_live_console=enable_live_console,
            enable_raw_console_exporter=enable_raw_console_exporter,
        )
        return cls._instance

    def get_collected_spans(self) -> List[ReadableSpan]:
        """Returns all spans collected by the in-memory exporter."""
        return self.in_memory_exporter.get_finished_spans()

    def clear_spans(self) -> None:
        """Clears collected spans in the in-memory exporter."""
        self.in_memory_exporter.clear()

    def format_span_report(self) -> str:
        """Generates a structured OpenTelemetry Trace Breakdown report."""
        spans = self.get_collected_spans()
        if not spans:
            return "No OpenTelemetry spans collected."

        lines = [
            "=" * 86,
            "📊 OPENTELEMETRY DISTRIBUTED TRACE REPORT",
            "=" * 86,
            f"{'Span Name':<36} {'Kind':<10} {'Duration (ms)':<14} {'Status':<8} {'Key Attributes'}",
            "-" * 86,
        ]

        for s in spans:
            duration_ms = (
                (s.end_time - s.start_time) / 1e6
                if s.end_time and s.start_time
                else 0.0
            )
            status_code = "OK" if s.status.status_code in (StatusCode.OK, StatusCode.UNSET) else "ERROR"
            
            attrs = s.attributes or {}
            attr_strs = []
            for k in ("node.id", "model.name", "tokens.generated", "tokens_per_second", "phase.name", "nodes.count"):
                if k in attrs:
                    v = attrs[k]
                    if isinstance(v, float):
                        attr_strs.append(f"{k}={v:.1f}")
                    else:
                        attr_strs.append(f"{k}={v}")
            attr_line = ", ".join(attr_strs) if attr_strs else ""

            lines.append(
                f"{s.name:<36} {str(s.kind).replace('SpanKind.', ''):<10} {duration_ms:>12.1f}ms {status_code:<8} {attr_line}"
            )

        lines.append("=" * 86)
        return "\n".join(lines)


def init_telemetry(
    service_name: str = "google-adk-local-llm",
    enable_live_console: bool = True,
) -> TelemetryManager:
    """Convenience initialization for OpenTelemetry."""
    return TelemetryManager.init(
        service_name=service_name,
        enable_live_console=enable_live_console,
    )


def get_tracer(name: Optional[str] = None) -> trace.Tracer:
    """Returns the configured OpenTelemetry tracer."""
    mgr = TelemetryManager.get_instance()
    return mgr.tracer_provider.get_tracer(name or mgr.service_name, mgr.service_version)


def get_meter(name: Optional[str] = None) -> metrics.Meter:
    """Returns the configured OpenTelemetry meter."""
    mgr = TelemetryManager.get_instance()
    return mgr.meter_provider.get_meter(name or mgr.service_name, mgr.service_version)


def trace_span(span_name: str, attributes: Optional[Dict[str, Any]] = None) -> Callable:
    """
    Decorator for wrapping async or sync functions within an OpenTelemetry span.
    """
    def decorator(func: Callable) -> Callable:
        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                tracer = get_tracer()
                with tracer.start_as_current_span(span_name) as span:
                    if attributes:
                        for k, v in attributes.items():
                            span.set_attribute(k, v)
                    try:
                        result = await func(*args, **kwargs)
                        span.set_status(Status(StatusCode.OK))
                        return result
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                tracer = get_tracer()
                with tracer.start_as_current_span(span_name) as span:
                    if attributes:
                        for k, v in attributes.items():
                            span.set_attribute(k, v)
                    try:
                        result = func(*args, **kwargs)
                        span.set_status(Status(StatusCode.OK))
                        return result
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        raise
            return sync_wrapper
    return decorator


def record_step_event(span: trace.Span, event_name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
    """Records an OpenTelemetry event on the given span."""
    span.add_event(event_name, attributes=attributes or {})
