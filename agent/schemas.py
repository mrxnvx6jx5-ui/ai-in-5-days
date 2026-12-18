"""Pydantic v2 domain schemas for the Personal Fitness Program Creator.

All models capture strictly synthetic athlete profiles, heart-rate training
zones, injury contraindication checks, weekly training splits, and persisted
program records.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _normalize_string_list(values: list[str], field_name: str) -> list[str]:
    """Normalizes a list of non-empty tags to lowercase snake-style tokens."""
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    normalized: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} entries must be non-empty strings.")
        token = item.strip().lower().replace(" ", "_")
        if token not in normalized:
            normalized.append(token)
    return normalized


class FitnessGoal(BaseModel):
    """Structured synthetic athlete goal and physiological baseline."""

    athlete_id: str = Field(
        default="athlete_001",
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="Synthetic athlete identifier containing only letters, digits, '-' or '_'.",
    )
    primary_goal: Literal[
        "strength",
        "hypertrophy",
        "endurance",
        "fat_loss",
        "general_fitness",
    ] = Field(
        description=(
            "Primary training objective: strength, hypertrophy, endurance, "
            "fat_loss, or general_fitness."
        ),
    )
    experience_level: Literal["beginner", "intermediate", "advanced"] = Field(
        default="beginner",
        description="Training experience tier used to scale volume and intensity.",
    )
    days_per_week: int = Field(
        ge=2,
        le=6,
        description="Planned number of training days per week (between 2 and 6).",
    )
    session_duration_minutes: int = Field(
        default=45,
        ge=20,
        le=120,
        description="Target workout duration per session in minutes (20 to 120).",
    )
    available_equipment: list[str] = Field(
        default_factory=lambda: ["bodyweight"],
        min_length=1,
        description="Equipment available to the synthetic athlete (e.g. bodyweight, dumbbells, barbell).",
    )
    injuries: list[str] = Field(
        default_factory=list,
        description="Reported synthetic injury history or movement limitations (e.g. mild_knee_pain).",
    )
    age: int = Field(
        default=32,
        ge=16,
        le=90,
        description="Synthetic athlete age in years (16 to 90).",
    )
    resting_heart_rate: int = Field(
        default=62,
        ge=35,
        le=120,
        description="Synthetic athlete resting heart rate in beats per minute (35 to 120).",
    )

    @field_validator("available_equipment")
    @classmethod
    def _validate_equipment(cls, value: list[str]) -> list[str]:
        normalized = _normalize_string_list(value, "available_equipment")
        if not normalized:
            raise ValueError("available_equipment must contain at least one item.")
        return normalized

    @field_validator("injuries")
    @classmethod
    def _validate_injuries(cls, value: list[str]) -> list[str]:
        return _normalize_string_list(value, "injuries")

    @model_validator(mode="after")
    def _validate_heart_rate_bounds(self) -> FitnessGoal:
        estimated_max = 220 - self.age
        if self.resting_heart_rate >= estimated_max:
            raise ValueError(
                f"resting_heart_rate ({self.resting_heart_rate}) must be lower than "
                f"estimated max HR ({estimated_max})."
            )
        return self


class HeartRateZone(BaseModel):
    """Single heart-rate training intensity band."""

    zone_number: int = Field(
        ge=1,
        le=5,
        description="Zone index from 1 (Recovery) to 5 (VO2 Max).",
    )
    name: str = Field(
        min_length=1,
        description="Human-readable training zone label (e.g. Aerobic Base).",
    )
    min_bpm: int = Field(
        ge=40,
        le=220,
        description="Lower heart-rate boundary for this zone in bpm.",
    )
    max_bpm: int = Field(
        ge=40,
        le=220,
        description="Upper heart-rate boundary for this zone in bpm.",
    )
    purpose: str = Field(
        min_length=1,
        description="Physiological adaptation targeted by training in this zone.",
    )

    @model_validator(mode="after")
    def _validate_bpm_range(self) -> HeartRateZone:
        if self.min_bpm > self.max_bpm:
            raise ValueError(
                f"Zone {self.zone_number} min_bpm ({self.min_bpm}) cannot exceed "
                f"max_bpm ({self.max_bpm})."
            )
        return self


class TrainingZones(BaseModel):
    """Five-zone heart-rate model calculated for a synthetic athlete."""

    athlete_id: str = Field(
        min_length=1,
        max_length=64,
        description="Synthetic athlete identifier associated with these zones.",
    )
    estimated_max_hr: int = Field(
        ge=100,
        le=220,
        description="Estimated maximum heart rate in bpm (220 - age).",
    )
    resting_hr: int = Field(
        ge=35,
        le=120,
        description="Resting heart rate in bpm used for Karvonen calculations.",
    )
    heart_rate_reserve: int = Field(
        ge=20,
        le=185,
        description="Heart-rate reserve in bpm (estimated_max_hr - resting_hr).",
    )
    method: Literal["karvonen", "percent_max_hr"] = Field(
        description="Calculation methodology used: karvonen or percent_max_hr.",
    )
    zones: list[HeartRateZone] = Field(
        min_length=5,
        max_length=5,
        description="Ordered list of five HeartRateZone definitions (Zone 1 through Zone 5).",
    )


class ContraindicationResult(BaseModel):
    """Screening output for reported synthetic injuries and planned movements."""

    safe_to_proceed: bool = Field(
        description="False when red-flag symptoms require medical clearance before training.",
    )
    flagged_injuries: list[str] = Field(
        default_factory=list,
        description="Normalized injury or limitation tokens matched by the screener.",
    )
    avoid_movements: list[str] = Field(
        default_factory=list,
        description="Exercise patterns or movements that should be excluded from the split.",
    )
    recommended_substitutions: list[str] = Field(
        default_factory=list,
        description="Lower-impact alternative movements compatible with the flagged limitations.",
    )
    caution_notes: list[str] = Field(
        default_factory=list,
        description="Non-diagnostic coaching guardrails and warm-up reminders.",
    )


class DaySession(BaseModel):
    """One scheduled workout session within a weekly split."""

    day_number: int = Field(
        ge=1,
        le=7,
        description="Training slot index within the 7-day week (1 to 7).",
    )
    day_label: str = Field(
        min_length=1,
        description="Short session title (e.g. Day 1 - Full Body Foundation).",
    )
    focus: str = Field(
        min_length=1,
        description="Primary movement pattern or energy system targeted.",
    )
    target_zone: str = Field(
        min_length=1,
        description="Primary target heart-rate zone or RPE guidance.",
    )
    duration_minutes: int = Field(
        ge=20,
        le=120,
        description="Planned session duration in minutes.",
    )
    exercises: list[str] = Field(
        min_length=1,
        description="Ordered list of exercises filtered for equipment and injury constraints.",
    )
    coaching_notes: str = Field(
        min_length=1,
        description="Session pacing, form, or recovery cue for the athlete.",
    )


class WeeklySplit(BaseModel):
    """Complete weekly training schedule aligned to goal, equipment, and injuries."""

    athlete_id: str = Field(
        min_length=1,
        max_length=64,
        description="Synthetic athlete identifier associated with this weekly split.",
    )
    primary_goal: str = Field(
        min_length=1,
        description="Primary training objective reflected in the split design.",
    )
    experience_level: str = Field(
        min_length=1,
        description="Experience tier used to calibrate exercise selection and volume.",
    )
    days_per_week: int = Field(
        ge=2,
        le=6,
        description="Number of active training days scheduled per week.",
    )
    split_name: str = Field(
        min_length=1,
        description="Descriptive name of the weekly split structure.",
    )
    sessions: list[DaySession] = Field(
        min_length=2,
        max_length=6,
        description="Scheduled training sessions matching days_per_week.",
    )
    recovery_days: int = Field(
        ge=1,
        le=5,
        description="Number of dedicated rest or active recovery days per week (7 - days_per_week).",
    )
    progression_rule: str = Field(
        min_length=1,
        description="Conservative week-over-week progression cap (e.g. <= 10% weekly load/volume).",
    )

    @model_validator(mode="after")
    def _validate_session_count(self) -> WeeklySplit:
        if len(self.sessions) != self.days_per_week:
            raise ValueError(
                f"sessions count ({len(self.sessions)}) must equal days_per_week "
                f"({self.days_per_week})."
            )
        return self


class FitnessProgramRecord(BaseModel):
    """Validated fitness program bundle persisted for a synthetic athlete."""

    program_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="Filesystem-safe unique program identifier.",
    )
    athlete_id: str = Field(
        min_length=1,
        max_length=64,
        description="Synthetic athlete identifier owning this program.",
    )
    goal: FitnessGoal = Field(
        description="Validated FitnessGoal used to build the program.",
    )
    training_zones: TrainingZones = Field(
        description="Validated 5-zone heart-rate model for the athlete.",
    )
    weekly_split: WeeklySplit = Field(
        description="Validated weekly workout schedule.",
    )
    contraindications: ContraindicationResult = Field(
        description="Injury screening and movement substitution summary.",
    )
    created_at_utc: str = Field(
        min_length=1,
        description="ISO-8601 UTC timestamp when the program record was saved.",
    )
