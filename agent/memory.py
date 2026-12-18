"""Persistent session state, history compaction, and async memory consolidation.

Wires Google ADK's ``DatabaseSessionService`` (SQLite) and
``EventsCompactionConfig`` when ``google-adk`` is installed, alongside a
dependency-free SQLite preference store and non-blocking ``asyncio.create_task``
memory consolidation pipeline so multi-turn fitness coaching sessions persist
without blocking user turns.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from agent.observability import redact_pii

try:
    from google.adk.apps.app import EventsCompactionConfig
except ImportError:  # pragma: no cover - fallback when google-adk is not installed
    @dataclass(frozen=True)
    class EventsCompactionConfig:  # type: ignore[no-redef]
        """Lightweight stand-in mirroring ADK EventsCompactionConfig."""

        compaction_interval: int = 6
        overlap_size: int = 2


try:
    from google.adk.sessions import DatabaseSessionService
except ImportError:  # pragma: no cover - fallback when google-adk is not installed
    DatabaseSessionService = None  # type: ignore[assignment]


DEFAULT_SQLITE_DB_PATH = pathlib.Path("./data/fitness_sessions.db")
DEFAULT_COMPACTION_INTERVAL = 6
DEFAULT_OVERLAP_SIZE = 2
DEFAULT_MAX_HISTORY_TURNS = 8

# Keep strong references to active background tasks so Python's event loop does
# not garbage-collect fire-and-forget consolidation coroutines mid-execution.
_ACTIVE_MEMORY_TASKS: set[asyncio.Task[dict[str, Any]]] = set()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def resolve_sqlite_db_path(db_path: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolves and prepares the parent directory for the SQLite state database.

    Args:
        db_path: Optional explicit filesystem path to the SQLite database file.
            Defaults to ``FITNESS_SESSION_DB_PATH`` env var or
            ``./data/fitness_sessions.db``.

    Returns:
        Resolved ``pathlib.Path`` pointing to the SQLite database file.
    """
    raw = str(db_path) if db_path is not None else os.environ.get(
        "FITNESS_SESSION_DB_PATH",
        str(DEFAULT_SQLITE_DB_PATH),
    )
    resolved = pathlib.Path(raw).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def build_sqlite_db_url(db_path: str | pathlib.Path | None = None) -> str:
    """Builds an async SQLAlchemy SQLite connection URL for DatabaseSessionService.

    Args:
        db_path: Optional filesystem path to the SQLite database file.

    Returns:
        Connection URL formatted as ``sqlite+aiosqlite:///<absolute_path>``.
    """
    resolved = resolve_sqlite_db_path(db_path)
    return f"sqlite+aiosqlite:///{resolved}"


class SQLiteSessionFallback:
    """Minimal SQLite-backed session table used when google-adk is unavailable.

    Persists multi-turn session events and state snapshots in SQLite so local
    unit tests and offline runs still exercise real database persistence.
    """

    def __init__(self, db_path: str | pathlib.Path | None = None) -> None:
        self.db_path = resolve_sqlite_db_path(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    athlete_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_session(
        self,
        session_id: str,
        athlete_id: str,
        state: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> None:
        """Upserts a session's state and turn history into SQLite."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, athlete_id, state_json, events_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    athlete_id = excluded.athlete_id,
                    state_json = excluded.state_json,
                    events_json = excluded.events_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    athlete_id,
                    json.dumps(redact_pii(state)),
                    json.dumps(redact_pii(events)),
                    _utc_now_iso(),
                ),
            )
            conn.commit()

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        """Loads a previously saved session by ID, or returns None if missing."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, athlete_id, state_json, events_json, updated_at "
                "FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "session_id": row["session_id"],
            "athlete_id": row["athlete_id"],
            "state": json.loads(row["state_json"]),
            "events": json.loads(row["events_json"]),
            "updated_at": row["updated_at"],
        }


def create_session_service(
    db_path: str | pathlib.Path | None = None,
    db_url: str | None = None,
) -> Any:
    """Creates a persistent SQLite-backed ADK DatabaseSessionService.

    Args:
        db_path: Optional filesystem path to the local SQLite database file.
        db_url: Optional explicit SQLAlchemy DB URL overriding ``db_path``.

    Returns:
        An ADK ``DatabaseSessionService`` instance when ``google-adk`` is
        installed, or ``SQLiteSessionFallback`` for offline unit testing.
    """
    effective_url = db_url or os.environ.get("FITNESS_SESSION_DB_URL") or build_sqlite_db_url(db_path)
    if DatabaseSessionService is not None:
        return DatabaseSessionService(db_url=effective_url)
    return SQLiteSessionFallback(db_path=db_path)


def build_compaction_config(
    compaction_interval: int = DEFAULT_COMPACTION_INTERVAL,
    overlap_size: int = DEFAULT_OVERLAP_SIZE,
) -> EventsCompactionConfig:
    """Constructs an ADK EventsCompactionConfig to prevent conversation context bloat.

    Args:
        compaction_interval: Number of user/agent invocation turns before
            older events are compacted into a summary (must be >= 2).
        overlap_size: Number of recent turns retained verbatim across
            compaction boundaries (must be >= 0 and < compaction_interval).

    Returns:
        Configured ``EventsCompactionConfig`` instance ready for ADK ``App``.

    Raises:
        ValueError: If ``compaction_interval`` or ``overlap_size`` are invalid.
    """
    if compaction_interval < 2:
        raise ValueError("compaction_interval must be at least 2.")
    if overlap_size < 0 or overlap_size >= compaction_interval:
        raise ValueError("overlap_size must be >= 0 and strictly less than compaction_interval.")
    return EventsCompactionConfig(
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
    )


def compact_history(
    turns: list[dict[str, Any]],
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
    overlap_size: int = DEFAULT_OVERLAP_SIZE,
) -> dict[str, Any]:
    """Compacts older conversation turns into a deterministic sliding-window summary.

    Keeps the most recent turns verbatim while summarizing earlier turns so
    long coaching sessions remain bounded within token budgets.

    Args:
        turns: Ordered list of conversation turn dicts (each containing at least
            ``role`` and ``content``).
        max_history_turns: Maximum number of recent turns to keep verbatim
            before compacting older messages (must be >= 2).
        overlap_size: Number of boundary turns mirrored into the summary window.

    Returns:
        Dictionary with ``compacted`` (bool), ``summary`` (str),
        ``retained_turns`` (list), and ``dropped_turn_count`` (int).
    """
    if max_history_turns < 2:
        raise ValueError("max_history_turns must be at least 2.")
    if len(turns) <= max_history_turns:
        return {
            "compacted": False,
            "summary": "",
            "retained_turns": list(turns),
            "dropped_turn_count": 0,
        }

    keep_count = max(1, max_history_turns)
    split_idx = len(turns) - keep_count
    older_end = min(len(turns), split_idx + max(0, overlap_size))
    older_slice = turns[:older_end]
    retained = list(turns[split_idx:])

    snippets: list[str] = []
    for item in older_slice:
        role = str(item.get("role", "user")).strip()
        content = " ".join(str(item.get("content", "")).split())
        if content:
            snippets.append(f"[{role}] {content[:120]}")

    summary = (
        f"Compacted summary of {split_idx} earlier turns: "
        + " | ".join(snippets[:8])
    )
    return {
        "compacted": True,
        "summary": summary,
        "retained_turns": retained,
        "dropped_turn_count": split_idx,
    }


class AthleteMemoryStore:
    """SQLite-backed long-term memory store for synthetic athlete preferences."""

    def __init__(self, db_path: str | pathlib.Path | None = None) -> None:
        self.db_path = resolve_sqlite_db_path(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS athlete_memories (
                    athlete_id TEXT PRIMARY KEY,
                    preferences_json TEXT NOT NULL,
                    compacted_summary TEXT NOT NULL,
                    session_count INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_memory(
        self,
        athlete_id: str,
        preferences: dict[str, Any],
        compacted_summary: str,
    ) -> dict[str, Any]:
        """Merges and persists consolidated synthetic athlete preferences."""
        existing = self.get_memory(athlete_id)
        merged_prefs: dict[str, Any] = dict(existing["preferences"]) if existing else {}
        for key, value in preferences.items():
            if isinstance(value, list) and isinstance(merged_prefs.get(key), list):
                combined = list(merged_prefs[key])
                for item in value:
                    if item not in combined:
                        combined.append(item)
                merged_prefs[key] = combined
            elif value not in (None, "", []):
                merged_prefs[key] = value

        session_count = (existing["session_count"] + 1) if existing else 1
        updated_at = _utc_now_iso()
        merged_prefs = redact_pii(merged_prefs)
        summary_text = redact_pii(
            compacted_summary or (existing["compacted_summary"] if existing else "")
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO athlete_memories (
                    athlete_id, preferences_json, compacted_summary, session_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(athlete_id) DO UPDATE SET
                    preferences_json = excluded.preferences_json,
                    compacted_summary = excluded.compacted_summary,
                    session_count = excluded.session_count,
                    updated_at = excluded.updated_at
                """,
                (
                    athlete_id,
                    json.dumps(merged_prefs),
                    summary_text,
                    session_count,
                    updated_at,
                ),
            )
            conn.commit()

        return {
            "athlete_id": athlete_id,
            "preferences": merged_prefs,
            "compacted_summary": summary_text,
            "session_count": session_count,
            "updated_at": updated_at,
        }

    def get_memory(self, athlete_id: str) -> dict[str, Any] | None:
        """Retrieves consolidated long-term memory for a synthetic athlete."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT athlete_id, preferences_json, compacted_summary, session_count, updated_at "
                "FROM athlete_memories WHERE athlete_id = ?",
                (athlete_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "athlete_id": row["athlete_id"],
            "preferences": json.loads(row["preferences_json"]),
            "compacted_summary": row["compacted_summary"],
            "session_count": int(row["session_count"]),
            "updated_at": row["updated_at"],
        }


def _extract_durable_preferences(
    session_state: dict[str, Any],
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extracts durable synthetic athlete facts from state and recent turns."""
    prefs: dict[str, Any] = {}
    goal = session_state.get("goal")
    if isinstance(goal, dict):
        for field_name in (
            "primary_goal",
            "experience_level",
            "days_per_week",
            "available_equipment",
            "injuries",
        ):
            if field_name in goal and goal[field_name] not in (None, ""):
                prefs[field_name] = goal[field_name]

    for key in ("preferred_split", "avoid_movements", "last_program_id"):
        if key in session_state and session_state[key]:
            prefs[key] = session_state[key]

    # Capture explicit synthetic preference hints mentioned in conversation turns.
    detected_equipment: list[str] = list(prefs.get("available_equipment", []))
    for turn in turns:
        text = str(turn.get("content", "")).lower()
        for equip in ("dumbbells", "barbell", "kettlebell", "stationary_bike", "rower", "bodyweight"):
            if equip.replace("_", " ") in text or equip in text:
                if equip not in detected_equipment:
                    detected_equipment.append(equip)
    if detected_equipment:
        prefs["available_equipment"] = detected_equipment
    return prefs


async def consolidate_memory_async(
    athlete_id: str,
    turns: list[dict[str, Any]],
    session_state: dict[str, Any] | None = None,
    memory_store: AthleteMemoryStore | None = None,
    adk_memory_service: Any | None = None,
    adk_session: Any | None = None,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
) -> dict[str, Any]:
    """Asynchronously compacts session turns and consolidates durable athlete memory.

    Designed to run off the critical response path via ``asyncio.create_task`` so
    database writes and ADK ``add_session_to_memory`` calls never block the UI.

    Args:
        athlete_id: Synthetic athlete identifier (e.g. ``athlete_001``).
        turns: Conversation history turns from the current coaching session.
        session_state: Optional structured ADK session state dictionary.
        memory_store: Optional ``AthleteMemoryStore`` (SQLite) instance.
        adk_memory_service: Optional ADK memory service supporting
            ``add_session_to_memory(session)``.
        adk_session: Optional ADK ``Session`` object passed to
            ``adk_memory_service.add_session_to_memory``.
        max_history_turns: Sliding-window turn limit for ``compact_history``.

    Returns:
        Dictionary containing ``status``, ``athlete_id``, ``compaction``,
        ``persisted_memory``, and ``adk_memory_synced`` status flag.
    """
    try:
        if not isinstance(athlete_id, str) or not athlete_id.strip():
            raise ValueError("athlete_id must be a non-empty synthetic identifier.")

        state_dict = redact_pii(session_state) if isinstance(session_state, dict) else {}
        safe_turns = redact_pii(turns)
        store = memory_store or AthleteMemoryStore()

        compaction = compact_history(safe_turns, max_history_turns=max_history_turns)
        preferences = _extract_durable_preferences(state_dict, safe_turns)

        # Offload SQLite write to a worker thread so the event loop stays responsive.
        persisted = await asyncio.to_thread(
            store.upsert_memory,
            athlete_id.strip(),
            preferences,
            compaction["summary"],
        )

        adk_synced = False
        if adk_memory_service is not None and adk_session is not None:
            add_fn = getattr(adk_memory_service, "add_session_to_memory", None)
            if callable(add_fn):
                maybe_coro = add_fn(adk_session)
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
                adk_synced = True

        return {
            "status": "ok",
            "athlete_id": athlete_id.strip(),
            "compaction": {
                "compacted": compaction["compacted"],
                "dropped_turn_count": compaction["dropped_turn_count"],
                "retained_turn_count": len(compaction["retained_turns"]),
            },
            "persisted_memory": persisted,
            "adk_memory_synced": adk_synced,
        }
    except (ValueError, TypeError, sqlite3.Error, OSError) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "recovery_hint": (
                "Pass a non-empty synthetic athlete_id, a list of turn dicts, and a writable SQLite path."
            ),
        }


def schedule_memory_consolidation(
    athlete_id: str,
    turns: list[dict[str, Any]],
    session_state: dict[str, Any] | None = None,
    memory_store: AthleteMemoryStore | None = None,
    adk_memory_service: Any | None = None,
    adk_session: Any | None = None,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
) -> asyncio.Task[dict[str, Any]]:
    """Schedules ``consolidate_memory_async`` on the active event loop without blocking.

    Args:
        athlete_id: Synthetic athlete identifier.
        turns: Conversation turns to compact and mine for durable preferences.
        session_state: Optional session state dict containing goal/split context.
        memory_store: Optional ``AthleteMemoryStore`` instance.
        adk_memory_service: Optional ADK memory service.
        adk_session: Optional ADK session object.
        max_history_turns: Sliding-window turn limit before compaction triggers.

    Returns:
        An ``asyncio.Task`` running ``consolidate_memory_async`` in the background.
    """
    task: asyncio.Task[dict[str, Any]] = asyncio.create_task(
        consolidate_memory_async(
            athlete_id=athlete_id,
            turns=turns,
            session_state=session_state,
            memory_store=memory_store,
            adk_memory_service=adk_memory_service,
            adk_session=adk_session,
            max_history_turns=max_history_turns,
        ),
        name=f"memory_consolidation_{athlete_id}",
    )
    _ACTIVE_MEMORY_TASKS.add(task)
    task.add_done_callback(_ACTIVE_MEMORY_TASKS.discard)
    return task
