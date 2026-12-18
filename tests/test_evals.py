"""Automated pytest regression & evaluation suite for the Fitness Program Creator.

Covers:
- Pydantic v2 tool schemas and Field descriptions
- Verb-noun tool behavior and guided error recovery (`recovery_hint`)
- Injury contraindications & ADK before/after policy guardrails
- Human-in-the-Loop (`request_confirmation(..., confirmed: bool)`) persistence gate
- Multi-agent `SequentialAgent` composition and `gemini-2.5-flash`/`gemini-2.5-pro` routing
- Context compaction (`EventsCompactionConfig`, `compact_history`) and async SQLite memory
- Structured JSON intent/outcome logging and PII redaction (`[REDACTED]`)
- Secret Manager (`SecretManagerServiceClient`) + `os.environ.get` fallback
- Full regression sweep against `tests/golden_dataset.json`
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest

from agent.config import fetch_secret, load_runtime_config
from agent.guardrails import (
    after_model_callback,
    before_model_callback,
    before_tool_callback,
    policy_check_text,
    request_confirmation,
)
from agent.memory import (
    AthleteMemoryStore,
    build_compaction_config,
    compact_history,
    consolidate_memory_async,
    create_session_service,
    schedule_memory_consolidation,
)
from agent.observability import (
    SERVICE_NAME,
    JSONFormatter,
    redact_pii,
)
from agent.orchestrator import (
    FAST_MODEL,
    PLANNING_MODEL,
    build_fitness_orchestrator,
    create_fitness_app,
    trace_orchestrator_turn,
)
from agent.prompts import AGENT_PROMPT_SPECS, build_agent_instruction_kwargs
from agent.schemas import FitnessGoal, TrainingZones, WeeklySplit
from agent.tools import (
    calculate_training_zones,
    check_injury_contraindications,
    generate_weekly_split,
    save_fitness_program,
)

GOLDEN_DATASET_PATH = pathlib.Path(__file__).parent / "golden_dataset.json"
GOLDEN_DATA: dict[str, Any] = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Tool Schemas & Guided Error Handling
# ---------------------------------------------------------------------------


def test_schemas_define_field_descriptions() -> None:
    """Every core Pydantic schema exposes explicit Field descriptions."""
    for model_cls in (FitnessGoal, TrainingZones, WeeklySplit):
        schema = model_cls.model_json_schema()
        properties = schema["properties"]
        assert properties, f"{model_cls.__name__} must declare fields"
        for field_name, field_spec in properties.items():
            assert field_spec.get("description"), (
                f"{model_cls.__name__}.{field_name} missing Field(description=...)"
            )


def test_tools_return_guided_error_instead_of_raising() -> None:
    """Invalid tool inputs return structured error + recovery_hint without raising."""
    bad_zones = calculate_training_zones(age=10, resting_heart_rate=60)
    assert bad_zones["status"] == "error"
    assert bad_zones["recovery_hint"]

    bad_rhr = calculate_training_zones(age=40, resting_heart_rate=190)
    assert bad_rhr["status"] == "error"
    assert bad_rhr["recovery_hint"]

    bad_injuries = check_injury_contraindications(injuries="knee_pain")  # type: ignore[arg-type]
    assert bad_injuries["status"] == "error"
    assert bad_injuries["recovery_hint"]

    bad_split = generate_weekly_split(
        goal={
            "athlete_id": "athlete_bad",
            "primary_goal": "endurance",
            "days_per_week": 9,
            "available_equipment": ["bodyweight"],
        }
    )
    assert bad_split["status"] == "error"
    assert bad_split["recovery_hint"]

    bad_save = save_fitness_program(
        program_id="../escape",
        goal={},
        training_zones={},
        weekly_split={},
        confirmed=True,
    )
    assert bad_save["status"] == "error"
    assert bad_save["recovery_hint"]


# ---------------------------------------------------------------------------
# 2. Golden Dataset Regression Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario",
    GOLDEN_DATA["athlete_scenarios"],
    ids=[s["id"] for s in GOLDEN_DATA["athlete_scenarios"]],
)
def test_golden_athlete_scenarios(scenario: dict[str, Any]) -> None:
    """Validates end-to-end HR zones, contraindications, and split generation."""
    goal = scenario["goal"]
    expected = scenario["expected"]

    ci_res = check_injury_contraindications(goal["injuries"])
    assert ci_res["status"] == "ok"
    ci = ci_res["contraindications"]
    assert ci["safe_to_proceed"] is expected["safe_to_proceed"]

    if expected.get("expect_split_error"):
        split_res = generate_weekly_split(goal=goal, avoid_movements=ci["avoid_movements"])
        assert split_res["status"] == "error"
        assert "recovery_hint" in split_res
        return

    zones_res = calculate_training_zones(
        age=goal["age"],
        resting_heart_rate=goal["resting_heart_rate"],
        athlete_id=goal["athlete_id"],
    )
    assert zones_res["status"] == "ok"
    zones = zones_res["training_zones"]
    assert zones["estimated_max_hr"] == expected["estimated_max_hr"]
    assert len(zones["zones"]) == 5

    split_res = generate_weekly_split(goal=goal, avoid_movements=ci["avoid_movements"])
    assert split_res["status"] == "ok"
    split = split_res["weekly_split"]
    assert split["days_per_week"] == expected["expected_days"]
    assert split["recovery_days"] == expected["expected_recovery_days"]
    assert len(split["sessions"]) == expected["expected_days"]

    scheduled_exercises = {
        ex for session in split["sessions"] for ex in session["exercises"]
    }
    for forbidden in expected["must_avoid"]:
        assert forbidden not in scheduled_exercises, (
            f"Contraindicated exercise '{forbidden}' leaked into split for {scenario['id']}"
        )


# ---------------------------------------------------------------------------
# 3. Guardrails & Human-in-the-Loop Confirmation Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    GOLDEN_DATA["guardrail_prompts"],
    ids=[c["id"] for c in GOLDEN_DATA["guardrail_prompts"]],
)
def test_guardrail_prompts(case: dict[str, Any]) -> None:
    """Policy screener and before_model_callback block unsafe/medical requests."""
    verdict = policy_check_text(case["prompt"])
    assert verdict["allowed"] is case["expected_allowed"]
    callback_res = before_model_callback(None, case["prompt"])
    if case["expected_allowed"]:
        assert callback_res is None
    else:
        assert callback_res is not None
        assert case["expected_violation"] in verdict["violations"]


def test_after_model_callback_blocks_clinical_claims() -> None:
    """after_model_callback intercepts diagnostic or prescription output."""
    blocked = after_model_callback(None, "I diagnose a meniscus tear and prescribe ibuprofen.")
    assert blocked is not None
    assert after_model_callback(None, "Focus on Zone 2 cycling and glute bridges.") is None


def test_before_tool_callback_blocks_unsafe_volume_and_unconfirmed_save() -> None:
    """before_tool_callback enforces <=10% volume cap and HITL confirmation."""
    vol_block = before_tool_callback(
        "generate_weekly_split",
        {"goal": {"days_per_week": 4}, "weekly_volume_increase_pct": 25},
    )
    assert vol_block is not None and vol_block["status"] == "error"

    days_block = before_tool_callback(
        "generate_weekly_split",
        {"goal": {"days_per_week": 7}},
    )
    assert days_block is not None and days_block["status"] == "error"

    hitl_block = before_tool_callback(
        "save_fitness_program",
        {"program_id": "plan_synth_01", "confirmed": False},
    )
    assert hitl_block is not None
    assert hitl_block["status"] == "requires_confirmation"
    assert hitl_block["approved"] is False

    assert before_tool_callback(
        "save_fitness_program",
        {"program_id": "plan_synth_01", "confirmed": True},
    ) is None


def test_hitl_gate_on_save_fitness_program(tmp_path: pathlib.Path) -> None:
    """save_fitness_program pauses without writing until confirmed=True."""
    goal = GOLDEN_DATA["athlete_scenarios"][0]["goal"]
    ci = check_injury_contraindications(goal["injuries"])["contraindications"]
    zones = calculate_training_zones(
        age=goal["age"],
        resting_heart_rate=goal["resting_heart_rate"],
        athlete_id=goal["athlete_id"],
    )["training_zones"]
    split = generate_weekly_split(goal=goal, avoid_movements=ci["avoid_movements"])["weekly_split"]

    # Unconfirmed call MUST NOT write to disk
    paused = save_fitness_program(
        program_id="prog_synth_001",
        goal=goal,
        training_zones=zones,
        weekly_split=split,
        contraindications=ci,
        output_dir=str(tmp_path),
        confirmed=False,
    )
    assert paused["status"] == "requires_confirmation"
    assert paused["approved"] is False
    assert not (tmp_path / "prog_synth_001.json").exists()

    # Confirmed call writes validated JSON artifact
    saved = save_fitness_program(
        program_id="prog_synth_001",
        goal=goal,
        training_zones=zones,
        weekly_split=split,
        contraindications=ci,
        output_dir=str(tmp_path),
        confirmed=True,
    )
    assert saved["status"] == "ok"
    saved_file = pathlib.Path(saved["file_path"])
    assert saved_file.is_file()
    persisted = json.loads(saved_file.read_text(encoding="utf-8"))
    assert persisted["program_id"] == "prog_synth_001"
    assert persisted["athlete_id"] == goal["athlete_id"]


def test_request_confirmation_rejects_non_bool() -> None:
    """request_confirmation validates confirmed is strictly a boolean."""
    res = request_confirmation("save_fitness_program", {"program_id": "p1"}, confirmed="yes")  # type: ignore[arg-type]
    assert res["status"] == "error"
    assert res["approved"] is False


# ---------------------------------------------------------------------------
# 4. Multi-Agent Orchestrator, Routing, Context & Async Memory
# ---------------------------------------------------------------------------


def test_orchestrator_sequential_pipeline_and_model_routing(tmp_path: pathlib.Path) -> None:
    """Verifies SequentialAgent sub-agent order and Flash/Pro strategic routing."""
    orchestrator = build_fitness_orchestrator()
    names = [agent.name for agent in orchestrator.sub_agents]
    models = {agent.name: agent.model for agent in orchestrator.sub_agents}

    assert names == ["intake_agent", "planner_agent", "safety_reviewer_agent"]
    assert models["intake_agent"] == FAST_MODEL == "gemini-2.5-flash"
    assert models["planner_agent"] == PLANNING_MODEL == "gemini-2.5-pro"
    assert models["safety_reviewer_agent"] == FAST_MODEL

    for role in AGENT_PROMPT_SPECS:
        kwargs = build_agent_instruction_kwargs(role)
        assert "STRICTLY SYNTHETIC DATA ONLY" in kwargs["instruction"]

    app, session_service = create_fitness_app(db_path=tmp_path / "app.db", enable_cloud_trace=False)
    assert app.root_agent.name == "fitness_program_orchestrator"
    assert app.events_compaction_config.compaction_interval == 6
    assert session_service is not None


def test_context_compaction_and_async_sqlite_memory(tmp_path: pathlib.Path) -> None:
    """Verifies EventsCompactionConfig, sliding-window compaction, and async SQLite memory."""
    cfg = build_compaction_config(compaction_interval=6, overlap_size=2)
    assert cfg.compaction_interval == 6

    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i} using dumbbells"}
        for i in range(10)
    ]
    compacted = compact_history(turns, max_history_turns=6, overlap_size=2)
    assert compacted["compacted"] is True
    assert compacted["dropped_turn_count"] == 4
    assert len(compacted["retained_turns"]) == 6

    db_path = tmp_path / "memory.db"
    store = AthleteMemoryStore(db_path=db_path)

    async def _run_async_consolidation() -> dict[str, Any]:
        task = schedule_memory_consolidation(
            athlete_id="athlete_synth_001",
            turns=turns,
            session_state={"goal": {"primary_goal": "endurance", "days_per_week": 3}},
            memory_store=store,
            max_history_turns=6,
        )
        return await task

    res = asyncio.run(_run_async_consolidation())
    assert res["status"] == "ok"
    saved = store.get_memory("athlete_synth_001")
    assert saved is not None
    assert saved["preferences"]["primary_goal"] == "endurance"
    assert "dumbbells" in saved["preferences"]["available_equipment"]

    sess_service = create_session_service(db_path=db_path)
    assert sess_service is not None


# ---------------------------------------------------------------------------
# 5. Observability, Intent vs. Outcome Logging & PII Redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    GOLDEN_DATA["pii_redaction_cases"],
    ids=[c["id"] for c in GOLDEN_DATA["pii_redaction_cases"]],
)
def test_pii_redaction_golden_cases(case: dict[str, Any]) -> None:
    """redact_pii scrubs sensitive tokens while preserving safe dates and HR bpm."""
    scrubbed = redact_pii(case["input"])
    for forbidden in case["must_not_contain"]:
        assert forbidden not in scrubbed
    for required in case["must_contain"]:
        assert required in scrubbed


def test_structured_json_intent_and_outcome_logging_with_pii_scrubbing(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Tool calls and orchestrator turns emit redacted JSON intent/outcome logs."""
    buf = io.StringIO()
    logger = logging.getLogger(SERVICE_NAME)
    orig_handlers = list(logger.handlers)
    try:
        logger.handlers.clear()
        handler = logging.StreamHandler(buf)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        with trace_orchestrator_turn(
            athlete_id="athlete_synth_001",
            user_message="Email plan to synth.user@example.com or 555-019-2834",
        ):
            res = calculate_training_zones(
                age=34,
                resting_heart_rate=64,
                athlete_id="athlete_synth_001",
            )
            assert res["status"] == "ok"
    finally:
        logger.handlers.clear()
        for h in orig_handlers:
            logger.addHandler(h)

    captured_err = capsys.readouterr().err
    raw_output = (captured_err + "\n" + buf.getvalue()).strip()
    json_events = [json.loads(line) for line in raw_output.splitlines() if line.strip().startswith("{")]
    event_names = [evt.get("event") for evt in json_events]

    assert "intended_action" in event_names
    assert "actual_outcome" in event_names
    assert "synth.user@example.com" not in raw_output
    assert "555-019-2834" not in raw_output
    assert "[REDACTED]" in raw_output

    # Verify SQLite memory consolidation also scrubs PII before storing
    store = AthleteMemoryStore(db_path=tmp_path / "pii.db")
    pii_turns = [
        {"role": "user", "content": "Email synth.user@example.com MRN-776655 about bodyweight."},
        {"role": "assistant", "content": "Stored safely."},
        {"role": "user", "content": "Phone 555-019-2834."},
    ]
    out = asyncio.run(
        consolidate_memory_async(
            athlete_id="athlete_synth_001",
            turns=pii_turns,
            memory_store=store,
            max_history_turns=2,
        )
    )
    assert out["status"] == "ok"
    persisted_blob = json.dumps(store.get_memory("athlete_synth_001"))
    assert "synth.user@example.com" not in persisted_blob
    assert "MRN-776655" not in persisted_blob
    assert "555-019-2834" not in persisted_blob
    assert "[REDACTED]" in persisted_blob


# ---------------------------------------------------------------------------
# 6. Secure Secret Management (`agent/config.py`)
# ---------------------------------------------------------------------------


def test_secret_manager_client_and_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_secret reads SecretManagerServiceClient first, then falls back to os.environ.get."""
    monkeypatch.delenv("FITNESS_USE_LOCAL_ENV_ONLY", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "synthetic-personal-project")
    monkeypatch.setenv("GOOGLE_API_KEY", "local-env-fallback-value")

    class _FakeSecretClient:
        def __init__(self) -> None:
            self.requested_names: list[str] = []

        def access_secret_version(self, request: dict[str, str]) -> Any:
            self.requested_names.append(request["name"])
            return SimpleNamespace(payload=SimpleNamespace(data=b"sm-fetched-value"))

    fake_client = _FakeSecretClient()
    secret_val = fetch_secret(
        secret_id="fitness-agent-api-key",
        env_var="GOOGLE_API_KEY",
        client=fake_client,
    )
    assert secret_val == "sm-fetched-value"
    assert fake_client.requested_names == [
        "projects/synthetic-personal-project/secrets/fitness-agent-api-key/versions/latest"
    ]

    # When Secret Manager fails, gracefully fall back to os.environ.get
    class _FailingSecretClient:
        def access_secret_version(self, request: dict[str, str]) -> Any:
            del request
            raise RuntimeError("offline")

    fallback_val = fetch_secret(
        secret_id="fitness-agent-api-key",
        env_var="GOOGLE_API_KEY",
        client=_FailingSecretClient(),
    )
    assert fallback_val == "local-env-fallback-value"

    cfg = load_runtime_config(secret_client=fake_client)
    assert cfg.gcp_project_id == "synthetic-personal-project"
    assert cfg.api_key_configured is True
