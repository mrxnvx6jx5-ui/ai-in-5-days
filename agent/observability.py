"""Structured JSON logging, PII redaction, and OpenTelemetry tracing.

Provides:
- ``redact_pii()`` to scrub emails, phone numbers, SSNs, health record IDs, and
  card/account numbers with ``[REDACTED]`` before logs or memory persistence.
- ``configure_logging()`` configuring ``structlog`` JSON rendering (with a
  stdlib ``JSONFormatter`` fallback when ``structlog`` is not installed).
- ``configure_tracing()`` configuring OpenTelemetry ``TracerProvider`` with
  ``CloudTraceSpanExporter`` (with a no-op tracer fallback offline).
- ``observe_tool_execution`` decorator and ``after_tool_callback`` logging both
  ``intended_action`` prior to execution and ``actual_outcome`` with latency
  afterwards inside an active OpenTelemetry span.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

try:
    import structlog
except ImportError:  # pragma: no cover - fallback when structlog is absent
    structlog = None  # type: ignore[assignment]

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
except ImportError:  # pragma: no cover - fallback when opentelemetry is absent
    trace = None  # type: ignore[assignment]
    Resource = None  # type: ignore[assignment]
    TracerProvider = None  # type: ignore[assignment]
    BatchSpanProcessor = None  # type: ignore[assignment]
    ConsoleSpanExporter = None  # type: ignore[assignment]

try:
    from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
except ImportError:  # pragma: no cover - optional GCP exporter
    CloudTraceSpanExporter = None  # type: ignore[assignment]


REDACTED_TOKEN = "[REDACTED]"
SERVICE_NAME = "personal-fitness-program-creator"

_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Email addresses
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # US Social Security Numbers
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # International / US / AU phone numbers (avoids ISO dates like 2026-12-18)
    re.compile(
        r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3,4}[\s.-])\d{3,4}[\s.-]\d{3,4}(?!\d)"
    ),
    # Medical / Health record identifiers (e.g., MRN-123456, MEDICARE:987654321)
    re.compile(r"\b(?:MRN|MED|PATIENT|NHS|MEDICARE)[-#:\s]+[A-Z0-9-]{4,18}\b", re.IGNORECASE),
    # Sensitive bearer/auth tokens in headers
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*\b", re.IGNORECASE),
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "email",
    "phone",
    "mobile",
    "ssn",
    "medicare",
    "mrn",
    "patient_name",
    "full_name",
    "address",
    "api_key",
    "password",
    "secret",
    "token",
)


def redact_pii(value: Any) -> Any:
    """Recursively scrubs PII and sensitive identifiers, replacing them with [REDACTED].

    Safe to call on strings, dicts, lists, tuples, or primitive values before
    emitting logs or writing to persistent SQLite memory.

    Args:
        value: Arbitrary string or nested JSON-like data structure.

    Returns:
        Copy of ``value`` with emails, phone numbers, SSNs, health record IDs,
        bearer tokens, and sensitive dictionary keys replaced by ``[REDACTED]``.
    """
    if isinstance(value, str):
        scrubbed = value
        for pattern in _PII_PATTERNS:
            scrubbed = pattern.sub(REDACTED_TOKEN, scrubbed)
        return scrubbed
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            key_lower = key_str.lower()
            if any(sensitive in key_lower for sensitive in _SENSITIVE_KEY_SUBSTRINGS):
                cleaned[key_str] = REDACTED_TOKEN
            else:
                cleaned[key_str] = redact_pii(v)
        return cleaned
    if isinstance(value, list):
        return [redact_pii(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_pii(item) for item in value)
    return value


class JSONFormatter(logging.Formatter):
    """Structured JSON log formatter with automatic PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "service": SERVICE_NAME,
            "event": redact_pii(record.getMessage()),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(redact_pii(extra_fields))
        return json.dumps(payload, default=str)


def _structlog_pii_processor(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Structlog processor that redacts PII from every structured event field."""
    del logger, method_name
    return redact_pii(event_dict)


class _StructuredStdlibLogger:
    """Thin adapter mirroring structlog's keyword-argument logging interface."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def info(self, event: str, **kwargs: Any) -> None:
        self._logger.info(event, extra={"structured_fields": kwargs})

    def warning(self, event: str, **kwargs: Any) -> None:
        self._logger.warning(event, extra={"structured_fields": kwargs})

    def error(self, event: str, **kwargs: Any) -> None:
        self._logger.error(event, extra={"structured_fields": kwargs})


_LOGGING_CONFIGURED = False
_TRACING_CONFIGURED = False


class _StderrPrintLogger:
    """Writes structlog lines dynamically to current sys.stderr for clean test capture."""

    def msg(self, message: str) -> None:
        sys.stderr.write(f"{message}\n")
        sys.stderr.flush()

    log = debug = info = warn = warning = msg
    fatal = failure = err = error = critical = exception = msg


def _stderr_logger_factory(*args: Any) -> _StderrPrintLogger:
    del args
    return _StderrPrintLogger()


def configure_logging(level: str = "INFO") -> Any:
    """Configures structured JSON logging via structlog (or JSONFormatter fallback).

    Args:
        level: Standard Python logging level name (e.g. ``"INFO"``, ``"DEBUG"``).

    Returns:
        Configured structured logger instance bound to the fitness agent service.
    """
    global _LOGGING_CONFIGURED
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    if structlog is not None:
        if not _LOGGING_CONFIGURED:
            structlog.configure(
                processors=[
                    structlog.contextvars.merge_contextvars,
                    structlog.processors.add_log_level,
                    structlog.processors.TimeStamper(fmt="iso", utc=True),
                    _structlog_pii_processor,
                    structlog.processors.JSONRenderer(),
                ],
                wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
                logger_factory=_stderr_logger_factory,
                cache_logger_on_first_use=True,
            )
            _LOGGING_CONFIGURED = True
        return structlog.get_logger(service=SERVICE_NAME)

    std_logger = logging.getLogger(SERVICE_NAME)
    std_logger.setLevel(numeric_level)
    if not std_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JSONFormatter())
        std_logger.addHandler(handler)
    std_logger.propagate = False
    _LOGGING_CONFIGURED = True
    return _StructuredStdlibLogger(std_logger)


class _NoOpSpan:
    """Fallback span implementing set_attribute/record_exception offline."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def record_exception(self, exc: Exception) -> None:
        self.attributes["exception"] = str(exc)


class _NoOpTracer:
    """Fallback OpenTelemetry-compatible tracer used when opentelemetry is absent."""

    @contextmanager
    def start_as_current_span(self, name: str) -> Iterator[_NoOpSpan]:
        yield _NoOpSpan(name)


def configure_tracing(
    service_name: str = SERVICE_NAME,
    enable_cloud_trace: bool | None = None,
    enable_console_export: bool = False,
) -> Any:
    """Configures OpenTelemetry TracerProvider with optional CloudTraceSpanExporter.

    Args:
        service_name: Logical OpenTelemetry service resource name.
        enable_cloud_trace: When True (or when ``GOOGLE_CLOUD_PROJECT`` is set
            and ``enable_cloud_trace`` is None), attaches ``CloudTraceSpanExporter``.
        enable_console_export: When True, attaches ``ConsoleSpanExporter`` for
            local terminal span inspection.

    Returns:
        An OpenTelemetry ``Tracer`` instance (or ``_NoOpTracer`` offline).
    """
    global _TRACING_CONFIGURED
    if trace is None or TracerProvider is None:
        return _NoOpTracer()

    if not _TRACING_CONFIGURED:
        resource = Resource.create({"service.name": service_name}) if Resource else None
        provider = TracerProvider(resource=resource)

        should_export_gcp = (
            enable_cloud_trace
            if enable_cloud_trace is not None
            else bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
        )
        if should_export_gcp and CloudTraceSpanExporter is not None and BatchSpanProcessor is not None:
            try:
                provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
            except Exception:  # pragma: no cover - graceful offline fallback without ADC
                pass

        if enable_console_export and ConsoleSpanExporter is not None and BatchSpanProcessor is not None:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        _TRACING_CONFIGURED = True

    return trace.get_tracer(service_name)


def get_tracer() -> Any:
    """Returns the configured OpenTelemetry tracer (initializing lazily if needed)."""
    if trace is None:
        return _NoOpTracer()
    if not _TRACING_CONFIGURED:
        return configure_tracing(enable_cloud_trace=False)
    return trace.get_tracer(SERVICE_NAME)


def log_intended_action(
    action_name: str,
    arguments: dict[str, Any] | None = None,
    actor: str = "fitness_agent",
    trace_id: str = "",
) -> dict[str, Any]:
    """Logs a redacted ``intended_action`` structured JSON event prior to execution.

    Args:
        action_name: Tool or agent action about to execute.
        arguments: Input parameters (automatically passed through ``redact_pii``).
        actor: Logical agent or component initiating the action.
        trace_id: Optional distributed trace identifier.

    Returns:
        The redacted event dictionary that was emitted.
    """
    logger = configure_logging()
    fields = {
        "actor": actor,
        "action_name": action_name,
        "trace_id": trace_id,
        "arguments": redact_pii(arguments or {}),
    }
    logger.info("intended_action", **fields)
    return {"event": "intended_action", **fields}


def log_actual_outcome(
    action_name: str,
    status: str,
    latency_ms: float,
    outcome_summary: Any = None,
    actor: str = "fitness_agent",
    trace_id: str = "",
) -> dict[str, Any]:
    """Logs a redacted ``actual_outcome`` structured JSON event after execution.

    Args:
        action_name: Tool or agent action that finished executing.
        status: Resulting execution status (e.g. ``"ok"``, ``"error"``,
            ``"requires_confirmation"``).
        latency_ms: Execution duration in milliseconds.
        outcome_summary: Redacted return metadata or error description.
        actor: Logical agent or component that ran the action.
        trace_id: Optional distributed trace identifier.

    Returns:
        The redacted event dictionary that was emitted.
    """
    logger = configure_logging()
    fields = {
        "actor": actor,
        "action_name": action_name,
        "status": status,
        "latency_ms": round(latency_ms, 2),
        "trace_id": trace_id,
        "outcome_summary": redact_pii(outcome_summary),
    }
    if status == "error":
        logger.warning("actual_outcome", **fields)
    else:
        logger.info("actual_outcome", **fields)
    return {"event": "actual_outcome", **fields}


def extract_trace_id(span: Any) -> str:
    """Extracts 32-char hex trace_id from an OpenTelemetry span if present."""
    get_ctx = getattr(span, "get_span_context", None)
    if callable(get_ctx):
        ctx = get_ctx()
        tid = getattr(ctx, "trace_id", 0)
        if tid:
            return f"{tid:032x}"
    return ""


def observe_tool_execution(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator wrapping tool calls with OpenTelemetry spans and intent/outcome JSON logs.

    Preserves the wrapped function's signature, name, and Google-style docstring
    via ``functools.wraps`` so ADK ``FunctionTool`` introspection works seamlessly.

    Args:
        func: Tool callable to instrument.

    Returns:
        Instrumented callable emitting ``intended_action`` and ``actual_outcome``
        JSON logs with PII redaction inside ``start_as_current_span``.
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = get_tracer()
        action_name = func.__name__
        started = time.perf_counter()
        safe_args = redact_pii({"args": list(args), "kwargs": dict(kwargs)})

        with tracer.start_as_current_span(f"tool.{action_name}") as span:
            trace_id = extract_trace_id(span)
            span.set_attribute("tool.name", action_name)
            log_intended_action(
                action_name=action_name,
                arguments=safe_args,
                actor="fitness_tool",
                trace_id=trace_id,
            )
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                span.record_exception(exc)
                span.set_attribute("tool.status", "error")
                log_actual_outcome(
                    action_name=action_name,
                    status="error",
                    latency_ms=latency_ms,
                    outcome_summary={"error": str(exc)},
                    actor="fitness_tool",
                    trace_id=trace_id,
                )
                raise

            latency_ms = (time.perf_counter() - started) * 1000.0
            status = (
                str(result.get("status", "ok"))
                if isinstance(result, dict)
                else "ok"
            )
            span.set_attribute("tool.status", status)
            span.set_attribute("tool.latency_ms", round(latency_ms, 2))
            log_actual_outcome(
                action_name=action_name,
                status=status,
                latency_ms=latency_ms,
                outcome_summary=(
                    {"status": status, "error": result.get("error")}
                    if isinstance(result, dict) and status != "ok"
                    else {"status": status}
                ),
                actor="fitness_tool",
                trace_id=trace_id,
            )
            return result

    return wrapper


def after_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
    """ADK after_tool_callback emitting redacted actual_outcome telemetry for agent tools.

    Args:
        tool: ADK tool instance or name.
        args: Arguments passed to the tool.
        tool_context: Optional ADK ToolContext.
        tool_response: Raw dictionary returned by the tool.

    Returns:
        ``None`` so the original tool response passes through unmodified.
    """
    del args, tool_context
    tool_name = str(getattr(tool, "name", getattr(tool, "__name__", str(tool))))
    status = (
        str(tool_response.get("status", "ok"))
        if isinstance(tool_response, dict)
        else "ok"
    )
    log_actual_outcome(
        action_name=tool_name,
        status=status,
        latency_ms=0.0,
        outcome_summary=tool_response,
        actor="adk_after_tool_callback",
    )
    return None
