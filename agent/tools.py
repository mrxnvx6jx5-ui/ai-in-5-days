"""ADK-Python domain tools for the Personal Fitness Program Creator.

Every tool follows verb_noun naming, provides full Google-style docstrings
(Args/Returns), validates inputs against Pydantic schemas, and catches
validation or I/O errors to return guided recovery dictionaries instead of
raising unhandled exceptions.
"""

from __future__ import annotations

import json
import pathlib
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from agent.guardrails import request_confirmation
from agent.observability import observe_tool_execution
from agent.schemas import (
    ContraindicationResult,
    DaySession,
    FitnessGoal,
    FitnessProgramRecord,
    HeartRateZone,
    TrainingZones,
    WeeklySplit,
)

try:
    from google.adk.tools import FunctionTool
except ImportError:  # pragma: no cover - allows offline use before ADK install
    FunctionTool = None

_ZONE_BANDS: tuple[tuple[int, str, float, float, str], ...] = (
    (1, "Recovery", 0.50, 0.60, "Active recovery, mobility, and warm-up circulation."),
    (2, "Aerobic Base", 0.60, 0.70, "Mitochondrial endurance and sustainable fat oxidation."),
    (3, "Tempo", 0.70, 0.80, "Aerobic power and sustained steady-state pacing."),
    (4, "Lactate Threshold", 0.80, 0.90, "Buffering capacity and higher-intensity intervals."),
    (5, "VO2 Max", 0.90, 1.00, "Short peak-effort aerobic capacity intervals."),
)

_RED_FLAG_KEYWORDS: tuple[str, ...] = (
    "chest_pain",
    "dizziness",
    "fainting",
    "acute_fracture",
    "post_surgery",
    "uncontrolled_hypertension",
)

_INJURY_RULES: dict[str, dict[str, list[str]]] = {
    "knee": {
        "avoid": ["barbell_back_squat", "jump_squats", "box_jumps", "deep_lunges", "hill_sprints"],
        "substitutions": ["glute_bridges", "wall_sits", "cycling_low_resistance", "romanian_deadlift"],
        "notes": ["Keep knee flexion within a pain-free range and avoid high-impact plyometrics."],
    },
    "lower_back": {
        "avoid": ["heavy_barbell_deadlift", "good_mornings", "sit_ups", "barbell_bent_over_row"],
        "substitutions": ["bird_dogs", "dead_bugs", "chest_supported_row", "goblet_split_squat"],
        "notes": ["Prioritize neutral-spine bracing and avoid loaded spinal flexion."],
    },
    "shoulder": {
        "avoid": ["overhead_barbell_press", "upright_rows", "dips", "behind_neck_pulldown"],
        "substitutions": ["landmine_press", "neutral_grip_dumbbell_press", "face_pulls", "band_external_rotation"],
        "notes": ["Use neutral-grip pressing angles and include scapular warm-up drills."],
    },
    "ankle": {
        "avoid": ["box_jumps", "jump_rope", "hill_sprints", "running_intervals"],
        "substitutions": ["stationary_cycling", "seated_rowing", "swimming", "seated_calf_isometrics"],
        "notes": ["Avoid sudden deceleration or plyometric landings until ankle stability is restored."],
    },
    "wrist": {
        "avoid": ["barbell_front_squat", "push_ups_flat_palm", "clean_and_press"],
        "substitutions": ["neutral_grip_push_ups", "dumbbell_goblet_squat", "cable_chest_press"],
        "notes": ["Use neutral wrist alignment (parallettes or dumbbells) to reduce extension load."],
    },
    "hip": {
        "avoid": ["deep_sumo_squat", "heavy_barbell_deadlift", "sprint_accelerations"],
        "substitutions": ["glute_bridges", "band_clamshells", "tempo_cycling", "step_ups_low_box"],
        "notes": ["Limit end-range hip flexion and add controlled glute activation prior to lifting."],
    },
}

_SPLIT_TEMPLATES: dict[int, tuple[str, list[tuple[str, str, str]]]] = {
    2: (
        "2-Day Full Body & Aerobic Foundation",
        [
            ("Full Body Strength A", "Compound Push/Pull/Lower + Core", "Zone 2-3"),
            ("Full Body Strength B + Conditioning", "Hinge/Carry + Steady Cardio", "Zone 2"),
        ],
    ),
    3: (
        "3-Day Balanced Full Body Split",
        [
            ("Full Body Foundation", "Squat, Horizontal Push & Row", "Zone 2-3"),
            ("Aerobic & Mobility Conditioning", "Zone 2 Base + Core Stability", "Zone 2"),
            ("Full Body Posterior & Carry", "Hinge, Vertical Pull & Conditioning", "Zone 3-4"),
        ],
    ),
    4: (
        "4-Day Upper / Lower + Conditioning Split",
        [
            ("Upper Body Push & Pull", "Horizontal Press, Row & Scapular Control", "Zone 2-3"),
            ("Lower Body Strength", "Knee/Hip Dominant & Core Bracing", "Zone 2-3"),
            ("Upper Body Hypertrophy & Core", "Vertical Press/Pull & Arms", "Zone 2-3"),
            ("Lower Body & Aerobic Engine", "Unilateral Work + Zone 2-4 Intervals", "Zone 2-4"),
        ],
    ),
    5: (
        "5-Day Push / Pull / Legs / Conditioning",
        [
            ("Push Strength", "Chest, Shoulders & Triceps", "Zone 2-3"),
            ("Pull Strength", "Upper Back, Lats & Biceps", "Zone 2-3"),
            ("Lower Body Strength", "Quads, Hamstrings & Glutes", "Zone 2-3"),
            ("Aerobic Base & Mobility", "Zone 2 Steady State + Core", "Zone 2"),
            ("Full Body Conditioning", "Compound Circuit & Work Capacity", "Zone 3-4"),
        ],
    ),
    6: (
        "6-Day High-Frequency PPL + Engine",
        [
            ("Push A", "Primary Pressing & Anterior Core", "Zone 2-3"),
            ("Pull A", "Horizontal & Vertical Pulling", "Zone 2-3"),
            ("Legs A", "Squat Pattern & Posterior Chain", "Zone 2-3"),
            ("Aerobic Base", "Zone 2 Endurance & Recovery Mobility", "Zone 2"),
            ("Upper Hybrid", "Accessory Hypertrophy & Posture", "Zone 2-3"),
            ("Lower & Threshold Intervals", "Unilateral Legs + Zone 4 Intervals", "Zone 4"),
        ],
    ),
}

_FOCUS_EXERCISES: dict[str, list[tuple[str, str]]] = {
    "strength": [
        ("barbell_back_squat", "barbell"),
        ("goblet_squat", "dumbbells"),
        ("bodyweight_split_squat", "bodyweight"),
        ("dumbbell_bench_press", "dumbbells"),
        ("push_ups_flat_palm", "bodyweight"),
        ("chest_supported_row", "dumbbells"),
        ("inverted_row", "bodyweight"),
        ("romanian_deadlift", "dumbbells"),
        ("glute_bridges", "bodyweight"),
        ("dead_bugs", "bodyweight"),
    ],
    "endurance": [
        ("zone2_tempo_jog", "bodyweight"),
        ("stationary_cycling", "stationary_bike"),
        ("rowing_ergometer", "rower"),
        ("brisk_incline_walk", "treadmill"),
        ("step_ups_low_box", "bodyweight"),
        ("glute_bridges", "bodyweight"),
        ("bird_dogs", "bodyweight"),
        ("plank_hold", "bodyweight"),
    ],
    "general": [
        ("goblet_squat", "dumbbells"),
        ("bodyweight_squat", "bodyweight"),
        ("neutral_grip_dumbbell_press", "dumbbells"),
        ("incline_push_ups", "bodyweight"),
        ("one_arm_dumbbell_row", "dumbbells"),
        ("glute_bridges", "bodyweight"),
        ("dead_bugs", "bodyweight"),
        ("brisk_walk_or_cycle", "bodyweight"),
    ],
}

_SUBSTITUTION_MAP: dict[str, str] = {
    "barbell_back_squat": "glute_bridges",
    "heavy_barbell_deadlift": "romanian_deadlift",
    "push_ups_flat_palm": "neutral_grip_push_ups",
    "overhead_barbell_press": "landmine_press",
    "zone2_tempo_jog": "brisk_walk_or_cycle",
}

_PROGRAM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _require_int(value: Any, name: str) -> int:
    """Rejects booleans and non-integers before numeric calculations."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    return value


def _error_response(exc: Exception, recovery_hint: str) -> dict[str, Any]:
    """Formats a consistent guided error payload for LLM tool recovery."""
    return {
        "status": "error",
        "error": str(exc),
        "recovery_hint": recovery_hint,
    }


@observe_tool_execution
def calculate_training_zones(
    age: int,
    resting_heart_rate: int,
    athlete_id: str = "athlete_001",
    method: str = "karvonen",
) -> dict[str, Any]:
    """Calculates five personalized heart-rate training zones for a synthetic athlete.

    Uses the Karvonen (Heart Rate Reserve) formula by default or percentage of
    estimated maximum heart rate (220 - age) when specified.

    Args:
        age: Synthetic athlete age in years (must be an integer between 16 and 90).
        resting_heart_rate: Resting heart rate in bpm (integer between 35 and 120,
            and strictly lower than estimated max HR).
        athlete_id: Synthetic athlete identifier (alphanumeric, '-' or '_').
        method: Heart-rate zone formula to apply: "karvonen" or "percent_max_hr".

    Returns:
        A dictionary containing ``status="ok"`` and a validated ``training_zones``
        object on success, or ``status="error"``, ``error``, and ``recovery_hint``
        on invalid input.
    """
    try:
        clean_age = _require_int(age, "age")
        clean_rhr = _require_int(resting_heart_rate, "resting_heart_rate")
        if not 16 <= clean_age <= 90:
            raise ValueError("age must be between 16 and 90.")
        if not 35 <= clean_rhr <= 120:
            raise ValueError("resting_heart_rate must be between 35 and 120 bpm.")
        if method not in ("karvonen", "percent_max_hr"):
            raise ValueError("method must be either 'karvonen' or 'percent_max_hr'.")

        max_hr = 220 - clean_age
        if clean_rhr >= max_hr:
            raise ValueError(
                f"resting_heart_rate ({clean_rhr}) must be lower than estimated max_hr ({max_hr})."
            )
        hrr = max_hr - clean_rhr

        zones: list[HeartRateZone] = []
        for idx, name, low_pct, high_pct, purpose in _ZONE_BANDS:
            if method == "karvonen":
                min_bpm = round(clean_rhr + hrr * low_pct)
                max_bpm = round(clean_rhr + hrr * high_pct)
            else:
                min_bpm = round(max_hr * low_pct)
                max_bpm = round(max_hr * high_pct)
            zones.append(
                HeartRateZone(
                    zone_number=idx,
                    name=name,
                    min_bpm=min_bpm,
                    max_bpm=max_bpm,
                    purpose=purpose,
                )
            )

        validated = TrainingZones(
            athlete_id=athlete_id,
            estimated_max_hr=max_hr,
            resting_hr=clean_rhr,
            heart_rate_reserve=hrr,
            method=method,
            zones=zones,
        )
        return {"status": "ok", "training_zones": validated.model_dump()}
    except (ValidationError, ValueError, TypeError) as exc:
        return _error_response(
            exc,
            "Provide integer age (16-90), resting_heart_rate (35-120, below 220-age), and method ('karvonen' or 'percent_max_hr').",
        )


@observe_tool_execution
def check_injury_contraindications(
    injuries: list[str],
    planned_exercises: list[str] | None = None,
) -> dict[str, Any]:
    """Screens synthetic injury history and returns movements to avoid and substitutions.

    Evaluates reported movement limitations against rule-based contraindication
    mappings and flags red-flag symptoms that require medical clearance.

    Args:
        injuries: List of synthetic injury or limitation descriptions (e.g.
            ``["mild_knee_pain", "lower_back_tightness"]``). Pass ``[]`` if none.
        planned_exercises: Optional list of candidate exercise names to cross-check
            against flagged contraindications.

    Returns:
        A dictionary containing ``status="ok"`` and ``contraindications`` matching
        ``ContraindicationResult`` (plus any conflicting planned exercises), or
        ``status="error"``, ``error``, and ``recovery_hint`` on invalid input.
    """
    try:
        if not isinstance(injuries, list) or not all(isinstance(i, str) for i in injuries):
            raise ValueError("injuries must be a list of strings (pass [] when none).")
        if planned_exercises is not None and (
            not isinstance(planned_exercises, list)
            or not all(isinstance(e, str) for e in planned_exercises)
        ):
            raise ValueError("planned_exercises must be a list of strings or None.")

        flagged: list[str] = []
        avoid: list[str] = []
        substitutions: list[str] = []
        notes: list[str] = []
        safe_to_proceed = True

        for raw_injury in injuries:
            token = raw_injury.strip().lower().replace(" ", "_")
            if not token:
                continue
            if any(flag in token for flag in _RED_FLAG_KEYWORDS):
                safe_to_proceed = False
                flagged.append(token)
                notes.append(
                    f"Red-flag symptom '{token}' detected; pause programming and seek qualified medical clearance."
                )
                continue
            matched_any = False
            for region, rules in _INJURY_RULES.items():
                if region in token:
                    matched_any = True
                    if token not in flagged:
                        flagged.append(token)
                    for item in rules["avoid"]:
                        if item not in avoid:
                            avoid.append(item)
                    for sub in rules["substitutions"]:
                        if sub not in substitutions:
                            substitutions.append(sub)
                    for note in rules["notes"]:
                        if note not in notes:
                            notes.append(note)
            if not matched_any:
                flagged.append(token)
                notes.append(
                    f"Unclassified limitation '{token}': start with conservative RPE <= 6 and pain-free range of motion."
                )

        conflicts: list[str] = []
        if planned_exercises:
            normalized_planned = [ex.strip().lower().replace(" ", "_") for ex in planned_exercises]
            conflicts = [ex for ex in normalized_planned if ex in avoid]

        result = ContraindicationResult(
            safe_to_proceed=safe_to_proceed,
            flagged_injuries=flagged,
            avoid_movements=avoid,
            recommended_substitutions=substitutions,
            caution_notes=notes or ["No contraindications flagged; maintain controlled form."],
        )
        return {
            "status": "ok",
            "contraindications": result.model_dump(),
            "conflicting_planned_exercises": conflicts,
        }
    except (ValidationError, ValueError, TypeError) as exc:
        return _error_response(
            exc,
            "Pass injuries as a list of strings (e.g. ['mild_knee_pain']) and optional planned_exercises as a list of strings.",
        )


def _select_exercises_for_session(
    goal_key: str,
    equipment: set[str],
    avoid: set[str],
    session_idx: int,
    experience_level: str,
) -> list[str]:
    """Selects safe, equipment-compatible exercises for a single session."""
    pool_key = "strength" if goal_key in ("strength", "hypertrophy") else (
        "endurance" if goal_key == "endurance" else "general"
    )
    candidates = _FOCUS_EXERCISES[pool_key]
    selected: list[str] = []
    for exercise, req_equip in candidates:
        if req_equip != "bodyweight" and req_equip not in equipment:
            continue
        chosen = _SUBSTITUTION_MAP.get(exercise, exercise) if exercise in avoid else exercise
        if chosen in avoid:
            continue
        if chosen not in selected:
            selected.append(chosen)

    if not selected:
        selected = ["brisk_walk_or_cycle", "glute_bridges", "bird_dogs"]

    # Rotate order slightly across days so sessions are varied, and cap by experience.
    offset = session_idx % len(selected)
    rotated = selected[offset:] + selected[:offset]
    target_count = 4 if experience_level == "beginner" else (5 if experience_level == "intermediate" else 6)
    return rotated[: min(target_count, len(rotated))]


@observe_tool_execution
def generate_weekly_split(
    goal: dict[str, Any],
    avoid_movements: list[str] | None = None,
) -> dict[str, Any]:
    """Generates a structured weekly workout split from a validated FitnessGoal.

    Selects a split template matching ``days_per_week`` (2 to 6 days), filters
    exercises to available equipment, substitutes contraindicated movements, and
    applies a conservative <= 10% weekly progression cap.

    Args:
        goal: Dictionary matching the ``FitnessGoal`` schema (including
            ``primary_goal``, ``days_per_week``, ``experience_level``,
            ``available_equipment``, ``injuries``, ``age``, and ``resting_heart_rate``).
        avoid_movements: Optional list of contraindicated movement names returned
            by ``check_injury_contraindications`` to exclude or substitute.

    Returns:
        A dictionary containing ``status="ok"`` and a validated ``weekly_split``
        object on success, or ``status="error"``, ``error``, and ``recovery_hint``
        when validation fails.
    """
    try:
        if not isinstance(goal, dict):
            raise ValueError("goal must be a dictionary matching the FitnessGoal schema.")
        if avoid_movements is not None and (
            not isinstance(avoid_movements, list)
            or not all(isinstance(item, str) for item in avoid_movements)
        ):
            raise ValueError("avoid_movements must be a list of strings or None.")

        parsed_goal = FitnessGoal.model_validate(goal)
        avoid_set = {item.strip().lower().replace(" ", "_") for item in (avoid_movements or [])}

        # Also incorporate direct injury defaults if caller did not pre-run contraindications.
        if parsed_goal.injuries:
            injury_check = check_injury_contraindications(parsed_goal.injuries)
            if injury_check.get("status") == "ok":
                ci = injury_check["contraindications"]
                if not ci["safe_to_proceed"]:
                    raise ValueError(
                        "Cannot generate weekly split: red-flag injury/symptom requires medical clearance."
                    )
                avoid_set.update(ci["avoid_movements"])

        split_name, template_days = _SPLIT_TEMPLATES[parsed_goal.days_per_week]
        equipment_set = set(parsed_goal.available_equipment)

        sessions: list[DaySession] = []
        for idx, (label, focus, zone) in enumerate(template_days, start=1):
            exercises = _select_exercises_for_session(
                goal_key=parsed_goal.primary_goal,
                equipment=equipment_set,
                avoid=avoid_set,
                session_idx=idx - 1,
                experience_level=parsed_goal.experience_level,
            )
            sessions.append(
                DaySession(
                    day_number=idx,
                    day_label=f"Day {idx} - {label}",
                    focus=focus,
                    target_zone=zone,
                    duration_minutes=parsed_goal.session_duration_minutes,
                    exercises=exercises,
                    coaching_notes=(
                        f"Maintain {zone}; include 5-minute dynamic warm-up and stop any drill causing sharp pain."
                    ),
                )
            )

        weekly_split = WeeklySplit(
            athlete_id=parsed_goal.athlete_id,
            primary_goal=parsed_goal.primary_goal,
            experience_level=parsed_goal.experience_level,
            days_per_week=parsed_goal.days_per_week,
            split_name=split_name,
            sessions=sessions,
            recovery_days=7 - parsed_goal.days_per_week,
            progression_rule="Cap week-over-week volume or load increases at <= 10%.",
        )
        return {"status": "ok", "weekly_split": weekly_split.model_dump()}
    except (ValidationError, ValueError, TypeError) as exc:
        return _error_response(
            exc,
            "Ensure goal is a valid FitnessGoal dict (primary_goal in strength/hypertrophy/endurance/fat_loss/general_fitness, days_per_week 2-6, non-empty available_equipment) with no red-flag symptoms.",
        )


@observe_tool_execution
def save_fitness_program(
    program_id: str,
    goal: dict[str, Any],
    training_zones: dict[str, Any],
    weekly_split: dict[str, Any],
    contraindications: dict[str, Any] | None = None,
    output_dir: str = "./data/programs",
    confirmed: bool = False,
) -> dict[str, Any]:
    """Validates and persists a complete synthetic fitness program as JSON.

    Enforces an explicit Human-in-the-Loop confirmation gate via
    ``request_confirmation(..., confirmed=confirmed)`` before writing any file.
    Validates all program sections using Pydantic models, enforces a safe
    filesystem identifier for ``program_id`` to prevent path traversal, and
    writes the structured program bundle to ``<output_dir>/<program_id>.json``.

    Args:
        program_id: Safe identifier (1-64 characters: letters, digits, '-' or '_').
        goal: Validated dictionary matching ``FitnessGoal``.
        training_zones: Validated dictionary matching ``TrainingZones``.
        weekly_split: Validated dictionary matching ``WeeklySplit``.
        contraindications: Optional dictionary matching ``ContraindicationResult``.
            If omitted, defaults to a clean pass-through screening record.
        output_dir: Destination directory path for persisted JSON program files.
        confirmed: Explicit human approval flag. Defaults to ``False``, which
            pauses persistence and returns a ``requires_confirmation`` payload.

    Returns:
        A dictionary containing ``status="ok"``, ``program_id``, ``file_path``,
        and ``summary`` on success; ``status="requires_confirmation"`` if human
        approval has not yet been granted; or ``status="error"``, ``error``,
        and ``recovery_hint`` on validation or filesystem error.
    """
    try:
        if not isinstance(program_id, str) or not _PROGRAM_ID_RE.match(program_id):
            raise ValueError(
                "program_id must be 1-64 characters using only letters, digits, '-' or '_'."
            )
        if not isinstance(output_dir, str) or not output_dir.strip():
            raise ValueError("output_dir must be a non-empty directory path string.")

        validated_goal = FitnessGoal.model_validate(goal)
        validated_zones = TrainingZones.model_validate(training_zones)
        validated_split = WeeklySplit.model_validate(weekly_split)
        validated_ci = (
            ContraindicationResult.model_validate(contraindications)
            if contraindications is not None
            else ContraindicationResult(
                safe_to_proceed=True,
                flagged_injuries=validated_goal.injuries,
                avoid_movements=[],
                recommended_substitutions=[],
                caution_notes=["Default pass-through screening record."],
            )
        )

        gate = request_confirmation(
            action_name="save_fitness_program",
            summary={
                "program_id": program_id,
                "athlete_id": validated_goal.athlete_id,
                "split_name": validated_split.split_name,
                "days_per_week": validated_split.days_per_week,
                "safe_to_proceed": validated_ci.safe_to_proceed,
            },
            confirmed=confirmed,
        )
        if not gate.get("approved"):
            return gate

        record = FitnessProgramRecord(
            program_id=program_id,
            athlete_id=validated_goal.athlete_id,
            goal=validated_goal,
            training_zones=validated_zones,
            weekly_split=validated_split,
            contraindications=validated_ci,
            created_at_utc=datetime.now(UTC).isoformat(),
        )

        target_dir = pathlib.Path(output_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file = (target_dir / f"{program_id}.json").resolve()
        if target_file.parent != target_dir:
            raise ValueError("Resolved target file escaped output_dir.")

        target_file.write_text(
            json.dumps(record.model_dump(), indent=2),
            encoding="utf-8",
        )
        return {
            "status": "ok",
            "program_id": program_id,
            "file_path": str(target_file),
            "summary": {
                "athlete_id": record.athlete_id,
                "split_name": record.weekly_split.split_name,
                "days_per_week": record.weekly_split.days_per_week,
                "safe_to_proceed": record.contraindications.safe_to_proceed,
            },
        }
    except (ValidationError, ValueError, TypeError, OSError) as exc:
        return _error_response(
            exc,
            "Verify program_id is alphanumeric/'-'/'_', pass valid FitnessGoal/TrainingZones/WeeklySplit dicts, and ensure output_dir is writable.",
        )


def get_fitness_tools() -> list[Any]:
    """Returns the fitness domain tools wrapped for ADK when google-adk is installed.

    Returns:
        List of ADK ``FunctionTool`` instances if ``google.adk`` is available,
        or the raw Python tool callables otherwise.
    """
    raw_tools = [
        calculate_training_zones,
        check_injury_contraindications,
        generate_weekly_split,
        save_fitness_program,
    ]
    if FunctionTool is not None:
        return [FunctionTool(func) for func in raw_tools]
    return raw_tools
