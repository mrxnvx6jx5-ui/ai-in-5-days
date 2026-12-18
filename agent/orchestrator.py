"""Multi-agent ADK orchestration and strategic model routing.

Composes a ``SequentialAgent`` pipeline with three specialized sub-agents:
1. ``intake_agent`` (``gemini-2.5-flash``) — fast intake normalization, HR zone
   calculation, and injury contraindication screening.
2. ``planner_agent`` (``gemini-2.5-pro``) — deep reasoning for periodized 4-week
   training program synthesis with conservative <= 10% progression.
3. ``safety_reviewer_agent`` (``gemini-2.5-flash``) — final contraindication
   verification and Human-in-the-Loop persistence gating.
"""

from __future__ import annotations

import pathlib
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from agent.guardrails import (
    after_model_callback,
    before_model_callback,
    before_tool_callback,
)
from agent.memory import build_compaction_config, create_session_service
from agent.observability import (
    after_tool_callback,
    configure_logging,
    configure_tracing,
    extract_trace_id,
    get_tracer,
    log_actual_outcome,
    log_intended_action,
    redact_pii,
)
from agent.prompts import (
    INTAKE_AGENT_INSTRUCTION,
    PLANNER_AGENT_INSTRUCTION,
    SAFETY_REVIEWER_AGENT_INSTRUCTION,
)
from agent.schemas import FitnessGoal
from agent.tools import (
    calculate_training_zones,
    check_injury_contraindications,
    generate_weekly_split,
    save_fitness_program,
)

try:
    from google.adk.agents import LlmAgent, SequentialAgent
except ImportError:  # pragma: no cover - lightweight stand-ins when google-adk is absent
    @dataclass
    class LlmAgent:  # type: ignore[no-redef]
        """Offline stand-in mirroring google.adk.agents.LlmAgent attributes."""

        name: str
        model: str
        description: str = ""
        instruction: str = ""
        tools: list[Any] = field(default_factory=list)
        output_key: str | None = None
        output_schema: Any | None = None
        before_model_callback: Any | None = None
        after_model_callback: Any | None = None
        before_tool_callback: Any | None = None
        after_tool_callback: Any | None = None

    @dataclass
    class SequentialAgent:  # type: ignore[no-redef]
        """Offline stand-in mirroring google.adk.agents.SequentialAgent attributes."""

        name: str
        description: str = ""
        sub_agents: list[Any] = field(default_factory=list)


try:
    from google.adk.apps.app import App
except ImportError:  # pragma: no cover - lightweight stand-in when google-adk is absent
    @dataclass
    class App:  # type: ignore[no-redef]
        """Offline stand-in mirroring google.adk.apps.app.App attributes."""

        name: str
        root_agent: Any
        events_compaction_config: Any | None = None


FAST_MODEL = "gemini-2.5-flash"
PLANNING_MODEL = "gemini-2.5-pro"

MODEL_ROUTING_POLICY: dict[str, dict[str, str]] = {
    "intake_agent": {
        "model": FAST_MODEL,
        "rationale": "Low-latency structured intake extraction, HR zone math, and triage.",
    },
    "planner_agent": {
        "model": PLANNING_MODEL,
        "rationale": "Complex 4-week periodization, constraint balancing, and progression synthesis.",
    },
    "safety_reviewer_agent": {
        "model": FAST_MODEL,
        "rationale": "Fast deterministic contraindication audit and HITL confirmation gate.",
    },
}


def build_intake_agent() -> LlmAgent:
    """Creates the fast intake sub-agent routed to gemini-2.5-flash.

    Returns:
        Configured ADK ``LlmAgent`` for synthetic athlete intake and screening.
    """
    return LlmAgent(
        name="intake_agent",
        model=FAST_MODEL,
        description=(
            "Collects synthetic FitnessGoal inputs, computes 5-zone heart rates, "
            "and screens injury contraindications."
        ),
        instruction=INTAKE_AGENT_INSTRUCTION,
        tools=[calculate_training_zones, check_injury_contraindications],
        output_key="intake_summary",
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def build_goal_structurer_agent() -> LlmAgent:
    """Creates an optional strict-schema goal extractor bound to FitnessGoal.

    Returns:
        ADK ``LlmAgent`` with ``output_schema=FitnessGoal`` for strict JSON output.
    """
    return LlmAgent(
        name="goal_structurer_agent",
        model=FAST_MODEL,
        description="Normalizes raw synthetic intake notes into a strict FitnessGoal JSON payload.",
        instruction=INTAKE_AGENT_INSTRUCTION,
        output_schema=FitnessGoal,
        output_key="structured_goal",
        before_model_callback=before_model_callback,
    )


def build_planner_agent() -> LlmAgent:
    """Creates the deep-reasoning planner sub-agent routed to gemini-2.5-pro.

    Returns:
        Configured ADK ``LlmAgent`` for 4-week periodized training split synthesis.
    """
    return LlmAgent(
        name="planner_agent",
        model=PLANNING_MODEL,
        description=(
            "Synthesizes a 4-week periodized training split aligned to goals, "
            "heart-rate zones, equipment, and injury substitutions."
        ),
        instruction=PLANNER_AGENT_INSTRUCTION,
        tools=[generate_weekly_split],
        output_key="draft_weekly_split",
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def build_safety_reviewer_agent() -> LlmAgent:
    """Creates the safety audit & HITL persistence sub-agent routed to gemini-2.5-flash.

    Returns:
        Configured ADK ``LlmAgent`` enforcing contraindication audits and
        explicit human confirmation prior to ``save_fitness_program``.
    """
    return LlmAgent(
        name="safety_reviewer_agent",
        model=FAST_MODEL,
        description=(
            "Audits drafted plans for contraindications and enforces explicit "
            "human confirmation before saving the final 4-week fitness program."
        ),
        instruction=SAFETY_REVIEWER_AGENT_INSTRUCTION,
        tools=[check_injury_contraindications, save_fitness_program],
        output_key="safety_review",
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def build_fitness_orchestrator() -> SequentialAgent:
    """Builds the SequentialAgent pipeline: intake -> planner -> safety_reviewer.

    Returns:
        Configured ADK ``SequentialAgent`` orchestrating the three specialist agents.
    """
    intake_agent = build_intake_agent()
    planner_agent = build_planner_agent()
    safety_reviewer_agent = build_safety_reviewer_agent()

    return SequentialAgent(
        name="fitness_program_orchestrator",
        description=(
            "Personal Fitness Program Creator sequential workflow: "
            "intake_agent (gemini-2.5-flash) -> planner_agent (gemini-2.5-pro) -> "
            "safety_reviewer_agent (gemini-2.5-flash)."
        ),
        sub_agents=[intake_agent, planner_agent, safety_reviewer_agent],
    )


def create_fitness_app(
    db_path: str | pathlib.Path | None = None,
    compaction_interval: int = 6,
    overlap_size: int = 2,
    enable_cloud_trace: bool | None = None,
) -> tuple[App, Any]:
    """Creates the wired ADK App with observability, compaction, and SQLite sessions.

    Args:
        db_path: Optional filesystem path for SQLite session persistence.
        compaction_interval: Turn interval for ``EventsCompactionConfig``.
        overlap_size: Verbatim overlap turns retained across compactions.
        enable_cloud_trace: Optional toggle for OpenTelemetry CloudTraceSpanExporter.

    Returns:
        Tuple of ``(app, session_service)`` ready for an ADK ``Runner``.
    """
    configure_logging()
    configure_tracing(enable_cloud_trace=enable_cloud_trace)
    pipeline = build_fitness_orchestrator()
    compaction_cfg = build_compaction_config(
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )
    session_service = create_session_service(db_path=db_path)
    app = App(
        name="personal_fitness_program_creator",
        root_agent=pipeline,
        events_compaction_config=compaction_cfg,
    )
    return app, session_service


@contextmanager
def trace_orchestrator_turn(
    athlete_id: str,
    user_message: str,
) -> Iterator[Any]:
    """Wraps a top-level orchestrator turn in an OpenTelemetry span and intent/outcome logs.

    Args:
        athlete_id: Synthetic athlete identifier for trace correlation.
        user_message: User prompt text (scrubbed via ``redact_pii`` before logging).

    Yields:
        Active OpenTelemetry span for the pipeline turn.
    """
    tracer = get_tracer()
    started = time.perf_counter()
    safe_message = redact_pii(user_message)
    with tracer.start_as_current_span("orchestrator.fitness_turn") as span:
        trace_id = extract_trace_id(span)
        span.set_attribute("athlete.id", athlete_id)
        log_intended_action(
            action_name="fitness_program_orchestrator",
            arguments={"athlete_id": athlete_id, "message_preview": str(safe_message)[:160]},
            actor="orchestrator",
            trace_id=trace_id,
        )
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            log_actual_outcome(
                action_name="fitness_program_orchestrator",
                status="error",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                outcome_summary={"error": str(exc)},
                actor="orchestrator",
                trace_id=trace_id,
            )
            raise
        else:
            log_actual_outcome(
                action_name="fitness_program_orchestrator",
                status="ok",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                outcome_summary={"athlete_id": athlete_id},
                actor="orchestrator",
                trace_id=trace_id,
            )


# Standard ADK root_agent export for `adk web` / `adk run`.
root_agent = build_fitness_orchestrator()
