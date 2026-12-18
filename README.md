# Personal Fitness Program Creator (ADK-Python)

An AI-powered **Personal Fitness Program Creator** built with the **Google Agent Development Kit (ADK-Python)** for the **Concierge Agents** track.

> **Synthetic Data & Non-Medical Disclaimer:** All athlete profiles, heart-rate metrics, injury scenarios, and generated training splits in this repository are **100% synthetic** and intended solely for educational demonstration. This agent does not provide medical diagnosis or clinical rehabilitation advice.

## Project Structure

```text
ai-in-5-days/
├── .github/workflows/ci.yml  # GitHub Actions CI running pytest -q on pushes & PRs
├── agent/
│   ├── __init__.py       # Package exports across all agent modules
│   ├── config.py         # SecretManagerServiceClient + os.environ.get runtime config
│   ├── guardrails.py     # ADK before/after callbacks, safety policies & HITL request_confirmation
│   ├── memory.py         # SQLite DatabaseSessionService, EventsCompactionConfig & async consolidation (PII-scrubbed)
│   ├── observability.py  # structlog JSON logging, redact_pii(), OpenTelemetry spans & intent/outcome wrapper
│   ├── orchestrator.py   # SequentialAgent (intake -> planner -> safety_reviewer), model routing & turn tracing
│   ├── prompts.py        # Structured system instruction constitutions per agent role
│   ├── schemas.py        # Pydantic BaseModel schemas with Field descriptions
│   └── tools.py          # Verb-noun fitness tools with guided error handling, tracing & HITL save gate
├── infra/
│   ├── main.tf           # Terraform GCP APIs, Secret Manager secret & least-privilege runner SA
│   ├── outputs.tf        # Resource outputs and adk deploy cloud_run hint
│   └── variables.tf      # Parameterized personal GCP project_id, region & secret_id
├── tests/
│   ├── golden_dataset.json  # Strictly synthetic athlete, guardrail & PII evaluation scenarios
│   └── test_evals.py        # Automated pytest regression suite
├── .env.example          # Safe placeholder environment variables (zero secrets)
├── .gitignore
├── pyproject.toml
└── README.md
```

## Infrastructure, Secrets & Automated Evals (`infra/`, `agent/config.py`, `tests/`)

- **Terraform IaC (`infra/main.tf`)**: Enables Vertex AI, Secret Manager, Cloud Trace, Cloud Logging, and Cloud Run APIs, provisions `google_secret_manager_secret`, and creates a least-privilege runner service account.
- **Secret Management (`agent/config.py`)**: Loads runtime secrets via `SecretManagerServiceClient.access_secret_version` with automatic fallback to `os.environ.get` for local tests.
- **Golden Evals (`tests/golden_dataset.json`, `tests/test_evals.py`)**: Validates Pydantic schemas, injury guardrails, HITL confirmation blocks, PII redaction, async SQLite memory, and multi-agent routing via `pytest -q`.

## Observability, Tracing & PII Redaction (`agent/observability.py`)

- **Structured JSON Logging**: `configure_logging()` wires `structlog` JSON output (with a stdlib `JSONFormatter` fallback) with automatic PII scrubbing on every log event.
- **PII Redaction (`redact_pii`)**: Recursively replaces emails, phone numbers, SSNs, health record IDs (`MRN`/`MEDICARE`), bearer tokens, and sensitive dictionary keys with `[REDACTED]` before both log emission and SQLite memory storage.
- **Distributed Tracing**: `configure_tracing()` sets up OpenTelemetry `TracerProvider` + `CloudTraceSpanExporter` + `start_as_current_span`.
- **Intent vs. Outcome Capture**: `@observe_tool_execution` (wired onto every tool in `agent/tools.py`), `after_tool_callback`, and `trace_orchestrator_turn()` in `agent/orchestrator.py` emit paired `intended_action` (before) and `actual_outcome` (after, with latency) JSON logs.

## Multi-Agent Orchestration, Routing & Guardrails (`agent/orchestrator.py`, `agent/guardrails.py`)

- **Sequential Pipeline (`SequentialAgent`)**: `intake_agent` → `planner_agent` → `safety_reviewer_agent` (`root_agent`).
- **Strategic Model Routing**: `intake_agent` and `safety_reviewer_agent` route to `gemini-2.5-flash` for low-latency screening and policy checks; `planner_agent` routes to `gemini-2.5-pro` for 4-week periodized split synthesis.
- **Policy Guardrails**: `before_model_callback`, `after_model_callback`, and `before_tool_callback` block medical diagnosis/prescription claims, red-flag symptoms, `> 6` training days/week, and `> 10%` weekly volume jumps.
- **Human-in-the-Loop (HITL) Gate**: `request_confirmation(..., confirmed: bool)` blocks `save_fitness_program` at both the ADK `before_tool_callback` and tool execution layers until explicit human confirmation (`confirmed=True`) is supplied.

## Context & Memory (`agent/prompts.py`, `agent/memory.py`)

- `agent/prompts.py`: Defines explicit `instruction=` constitutions (`INTAKE_AGENT_INSTRUCTION`, `PLANNER_AGENT_INSTRUCTION`, `SAFETY_REVIEWER_AGENT_INSTRUCTION`, `COORDINATOR_AGENT_INSTRUCTION`) covering role, synthetic-only scope, `<= 10%` progression rules, safety guardrails, and output formats.
- `agent/memory.py`: Configures SQLite-backed ADK `DatabaseSessionService` (`create_session_service`), `EventsCompactionConfig` plus deterministic sliding-window compaction (`build_compaction_config`, `compact_history`), long-term SQLite preference storage (`AthleteMemoryStore`), and non-blocking background memory consolidation (`consolidate_memory_async`, `schedule_memory_consolidation` via `asyncio.create_task`).

## Domain Schemas (`agent/schemas.py`)

- `FitnessGoal`: Captures synthetic athlete goal, experience tier, `days_per_week` (2–6), `session_duration_minutes` (20–120), `available_equipment`, `injuries`, `age`, and `resting_heart_rate`.
- `TrainingZones` & `HeartRateZone`: Represents 5 structured aerobic/anaerobic heart-rate zones derived via the Karvonen (Heart Rate Reserve) or percent-of-max-HR method.
- `ContraindicationResult`: Captures flagged injury patterns, movements to avoid, low-impact substitutions, and red-flag safety escalations.
- `WeeklySplit` & `DaySession`: Represents a balanced weekly training schedule tailored to equipment, experience level, and injury constraints.
- `FitnessProgramRecord`: Validated persistence envelope written to local JSON storage.

## Domain Tools (`agent/tools.py`)

Every tool uses `verb_noun` naming, full Google-style docstrings (`Args:` / `Returns:`), Pydantic schema validation, and guided error dictionaries (`{"status": "error", "error": ..., "recovery_hint": ...}`) instead of raising unhandled exceptions:

1. `calculate_training_zones`: Computes 5 personalized heart-rate training zones from synthetic age and resting heart rate.
2. `check_injury_contraindications`: Screens synthetic movement limitations for high-risk exercises, substitutions, and red-flag safety stops.
3. `generate_weekly_split`: Builds a goal- and equipment-aware weekly training split while filtering out contraindicated exercises.
4. `save_fitness_program`: Validates and persists the complete fitness program record to disk with path-traversal protection.

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Run tests (once test suite is populated):

```bash
pytest -q
```
