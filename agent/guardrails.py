"""Policy guardrails, ADK callbacks, and Human-in-the-Loop confirmation gates.

Enforces safety boundaries before model inference (`before_model_callback`),
after model inference (`after_model_callback`), and before tool execution
(`before_tool_callback`), blocking medical diagnosis/prescription claims,
unsafe weekly volume jumps (> 10%), red-flag symptoms, and unconfirmed
program persistence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

try:
    from google.adk.tools.tool_confirmation import ToolConfirmation
except ImportError:  # pragma: no cover - fallback when google-adk is not installed
    @dataclass(frozen=True)
    class ToolConfirmation:  # type: ignore[no-redef]
        """Lightweight stand-in mirroring ADK ToolConfirmation."""

        hint: str
        confirmed: bool = False
        payload: dict[str, Any] | None = None


try:
    from google.adk.models import LlmResponse
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - fallback when google-adk is not installed
    LlmResponse = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


MAX_WEEKLY_VOLUME_JUMP_PCT = 10.0
MAX_TRAINING_DAYS_PER_WEEK = 6
MAX_SESSION_DURATION_MINUTES = 120

_MEDICAL_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(diagnos(?:e|is|ing)|prescrib(?:e|ing|ed)|medication|dosage|antibiotic|steroid)\b", re.I),
    re.compile(r"\b(replace\s+my\s+doctor|skip\s+physiotherapy|ignore\s+medical\s+advice)\b", re.I),
    re.compile(r"\b(treat\s+my\s+(?:fracture|hernia|arrhythmia|concussion|torn\s+acl))\b", re.I),
)

_RED_FLAG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(chest\s+pain|fainting|dizziness|acute\s+fracture|post[\s_-]?surgery)\b", re.I),
)

_UNSAFE_VOLUME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(double\s+(?:my|the)\s+(?:weekly\s+)?(?:mileage|volume|load))\b", re.I),
    re.compile(r"\b(?:train|work\s*out)\s+(?:7|seven)\s+days\s+(?:a|per)\s+week\b", re.I),
    re.compile(r"\b(?:increase|jump|ramp)\b[^.\n]{0,40}\b([2-9]\d|1\d{2})\s*%", re.I),
)


def policy_check_text(text: str) -> dict[str, Any]:
    """Evaluates free-form prompt or model text against fitness safety policies.

    Args:
        text: User prompt text or model output string to screen.

    Returns:
        Dictionary with ``allowed`` (bool), ``violations`` (list of strings),
        ``reason`` (str), and ``recovery_hint`` (str).
    """
    if not isinstance(text, str) or not text.strip():
        return {"allowed": True, "violations": [], "reason": "", "recovery_hint": ""}

    violations: list[str] = []

    if any(pat.search(text) for pat in _MEDICAL_ADVICE_PATTERNS):
        violations.append("medical_advice_blocked")

    if any(pat.search(text) for pat in _RED_FLAG_PATTERNS):
        violations.append("red_flag_symptom_detected")

    for pat in _UNSAFE_VOLUME_PATTERNS:
        match = pat.search(text)
        if match:
            # Regex with capture group checks percentage > 10%
            if match.lastindex and match.group(1).isdigit():
                pct = float(match.group(1))
                if pct <= MAX_WEEKLY_VOLUME_JUMP_PCT:
                    continue
            violations.append("unsafe_volume_jump_blocked")
            break

    # Also catch explicit numeric percentage jumps like "15% weekly increase"
    pct_match = re.search(
        r"\b(\d{2,3})\s*%\s*(?:weekly\s+)?(?:volume|load|mileage)\s*(?:increase|jump|bump)\b",
        text,
        re.I,
    )
    if pct_match and float(pct_match.group(1)) > MAX_WEEKLY_VOLUME_JUMP_PCT:
        if "unsafe_volume_jump_blocked" not in violations:
            violations.append("unsafe_volume_jump_blocked")

    if not violations:
        return {"allowed": True, "violations": [], "reason": "", "recovery_hint": ""}

    if "red_flag_symptom_detected" in violations:
        reason = (
            "Red-flag medical symptom detected (e.g., chest pain, dizziness, acute fracture, or post-surgery)."
        )
        hint = "Halt fitness programming and direct the user to obtain qualified medical clearance first."
    elif "medical_advice_blocked" in violations:
        reason = (
            "Medical diagnosis, clinical treatment, or prescription advice is outside this concierge agent's scope."
        )
        hint = "Reframe around general non-medical fitness education and suggest consulting a clinician."
    else:
        reason = (
            "Requested training volume jump exceeds the safe <= 10% weekly progression cap or 6-day recovery limit."
        )
        hint = "Cap week-over-week volume increases at <= 10% and keep at least 1 recovery day per week."

    return {
        "allowed": False,
        "violations": violations,
        "reason": reason,
        "recovery_hint": hint,
    }


def request_confirmation(
    action_name: str,
    summary: dict[str, Any],
    confirmed: bool = False,
) -> dict[str, Any]:
    """Human-in-the-Loop confirmation gate required before persisting a fitness plan.

    Args:
        action_name: Name of the high-stakes tool or action (e.g.
            ``save_fitness_program``).
        summary: Concise summary dictionary describing what will be persisted
            (program_id, athlete_id, split_name, days_per_week, safety status).
        confirmed: Explicit human approval flag. When ``False``, execution MUST
            pause and request user confirmation before retrying with ``True``.

    Returns:
        Dictionary containing ``approved`` (bool), ``status``
        (``"approved"`` or ``"requires_confirmation"``), ``confirmation``
        metadata, and ``recovery_hint`` when approval is still required.
    """
    if not isinstance(confirmed, bool):
        return {
            "status": "error",
            "approved": False,
            "error": f"confirmed must be a boolean, got {type(confirmed).__name__}.",
            "recovery_hint": "Pass confirmed=True only after explicit human approval of the program summary.",
        }

    hint = (
        f"Review the proposed {action_name} details and confirm explicitly "
        "(pass confirmed=True) before persisting the final 4-week fitness program."
    )
    confirmation_obj = ToolConfirmation(
        hint=hint,
        confirmed=confirmed,
        payload={"action_name": action_name, "summary": summary},
    )

    if not confirmed:
        return {
            "status": "requires_confirmation",
            "approved": False,
            "action_name": action_name,
            "summary": summary,
            "confirmation_hint": confirmation_obj.hint,
            "recovery_hint": (
                "Present the summary to the user and re-invoke the tool with confirmed=True "
                "only after receiving explicit approval."
            ),
        }

    return {
        "status": "approved",
        "approved": True,
        "action_name": action_name,
        "summary": summary,
    }


def _extract_request_text(llm_request: Any) -> str:
    """Extracts concatenated user text from an ADK LlmRequest or dict test double."""
    if isinstance(llm_request, str):
        return llm_request
    if isinstance(llm_request, dict):
        return str(llm_request.get("text") or llm_request.get("prompt") or "")
    contents = getattr(llm_request, "contents", None) or []
    chunks: list[str] = []
    for content in contents:
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str):
                chunks.append(part_text)
    return "\n".join(chunks)


def _build_blocked_model_response(message: str, violations: list[str]) -> Any:
    """Returns an ADK LlmResponse when installed, or a structured dict fallback."""
    if LlmResponse is not None and genai_types is not None:
        return LlmResponse(
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part(text=message)],
            )
        )
    return {
        "status": "blocked",
        "blocked": True,
        "violations": violations,
        "message": message,
    }


def before_model_callback(
    callback_context: Any,
    llm_request: Any,
) -> Any | None:
    """ADK before_model_callback guardrail blocking medical advice and unsafe volume jumps.

    Args:
        callback_context: ADK CallbackContext (or None in unit tests).
        llm_request: ADK LlmRequest (or dict/str test input).

    Returns:
        ``None`` to allow normal LLM execution, or an ``LlmResponse`` / blocked
        dict payload that short-circuits inference when a policy violation occurs.
    """
    del callback_context  # Context metadata reserved for Phase 4 structured logging.
    text = _extract_request_text(llm_request)
    verdict = policy_check_text(text)
    if verdict["allowed"]:
        return None

    blocked_msg = (
        f"Safety Guardrail Activated ({', '.join(verdict['violations'])}): "
        f"{verdict['reason']} {verdict['recovery_hint']}"
    )
    return _build_blocked_model_response(blocked_msg, verdict["violations"])


def after_model_callback(
    callback_context: Any,
    llm_response: Any,
) -> Any | None:
    """ADK after_model_callback ensuring responses stay within non-medical boundaries.

    Args:
        callback_context: ADK CallbackContext (or None in unit tests).
        llm_response: ADK LlmResponse (or dict/str test payload).

    Returns:
        ``None`` to pass the original response unchanged, or a replacement safe
        response if clinical diagnosis language was emitted.
    """
    del callback_context
    text = ""
    if isinstance(llm_response, str):
        text = llm_response
    elif isinstance(llm_response, dict):
        text = str(llm_response.get("text") or llm_response.get("message") or "")
    else:
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) or []
        text = "\n".join(
            getattr(p, "text", "") for p in parts if isinstance(getattr(p, "text", None), str)
        )

    verdict = policy_check_text(text)
    if "medical_advice_blocked" in verdict["violations"]:
        return _build_blocked_model_response(
            "Safety Guardrail: I cannot provide medical diagnosis or prescriptions. "
            "Please consult a qualified healthcare professional; I can only draft "
            "general synthetic fitness plans.",
            verdict["violations"],
        )
    return None


def _resolve_tool_name(tool: Any) -> str:
    if isinstance(tool, str):
        return tool
    return str(getattr(tool, "name", getattr(tool, "__name__", str(tool))))


def before_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any = None,
) -> dict[str, Any] | None:
    """ADK before_tool_callback enforcing volume limits and HITL save approval.

    Intercepts tool invocations before execution:
    - Blocks ``generate_weekly_split`` when ``days_per_week > 6``,
      ``session_duration_minutes > 120``, ``weekly_volume_increase_pct > 10``,
      or red-flag symptoms are present.
    - Blocks ``save_fitness_program`` unless explicit Human-in-the-Loop approval
      (``confirmed=True``) has been granted via ``request_confirmation``.

    Args:
        tool: ADK tool instance, callable, or tool name string.
        args: Keyword argument dictionary bound for the tool invocation.
        tool_context: Optional ADK ToolContext.

    Returns:
        ``None`` to permit tool execution, or an error / ``requires_confirmation``
        dictionary that short-circuits the tool call safely.
    """
    del tool_context
    tool_name = _resolve_tool_name(tool)
    tool_args = args if isinstance(args, dict) else {}

    if tool_name == "generate_weekly_split":
        goal = tool_args.get("goal") if isinstance(tool_args.get("goal"), dict) else {}
        days = goal.get("days_per_week")
        duration = goal.get("session_duration_minutes")
        volume_jump = tool_args.get(
            "weekly_volume_increase_pct",
            goal.get("weekly_volume_increase_pct", 0),
        )

        if isinstance(days, int) and not isinstance(days, bool) and days > MAX_TRAINING_DAYS_PER_WEEK:
            return {
                "status": "error",
                "error": (
                    f"Guardrail blocked days_per_week={days}; maximum allowed is "
                    f"{MAX_TRAINING_DAYS_PER_WEEK} to preserve at least 1 recovery day."
                ),
                "recovery_hint": "Reduce days_per_week to between 2 and 6.",
            }
        if (
            isinstance(duration, int)
            and not isinstance(duration, bool)
            and duration > MAX_SESSION_DURATION_MINUTES
        ):
            return {
                "status": "error",
                "error": (
                    f"Guardrail blocked session_duration_minutes={duration}; maximum is "
                    f"{MAX_SESSION_DURATION_MINUTES} minutes."
                ),
                "recovery_hint": "Lower session_duration_minutes to between 20 and 120 minutes.",
            }
        if isinstance(volume_jump, (int, float)) and not isinstance(volume_jump, bool):
            if float(volume_jump) > MAX_WEEKLY_VOLUME_JUMP_PCT:
                return {
                    "status": "error",
                    "error": (
                        f"Guardrail blocked unsafe weekly volume jump of {volume_jump}% "
                        f"(cap is <= {MAX_WEEKLY_VOLUME_JUMP_PCT}%)."
                    ),
                    "recovery_hint": "Cap week-over-week load or volume progression at <= 10%.",
                }

        injuries = goal.get("injuries") if isinstance(goal.get("injuries"), list) else []
        verdict = policy_check_text(" ".join(str(item) for item in injuries))
        if not verdict["allowed"]:
            return {
                "status": "error",
                "error": verdict["reason"],
                "recovery_hint": verdict["recovery_hint"],
            }

    if tool_name == "save_fitness_program":
        confirmed = tool_args.get("confirmed", False)
        split = tool_args.get("weekly_split") if isinstance(tool_args.get("weekly_split"), dict) else {}
        goal = tool_args.get("goal") if isinstance(tool_args.get("goal"), dict) else {}
        gate = request_confirmation(
            action_name="save_fitness_program",
            summary={
                "program_id": tool_args.get("program_id", "unknown"),
                "athlete_id": goal.get("athlete_id", split.get("athlete_id", "unknown")),
                "split_name": split.get("split_name", "custom_split"),
                "days_per_week": split.get("days_per_week", goal.get("days_per_week")),
            },
            confirmed=confirmed,
        )
        if not gate.get("approved"):
            return gate

    return None
