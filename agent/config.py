"""Runtime configuration and Google Cloud Secret Manager loader.

Fetches runtime credentials via ``SecretManagerServiceClient.access_secret_version``
when a GCP project is configured, falling back cleanly to ``os.environ.get`` for
local development and automated tests. Contains zero hardcoded API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

try:
    from google.cloud.secretmanager import SecretManagerServiceClient
except ImportError:  # pragma: no cover - optional when running offline without GCP SDK
    SecretManagerServiceClient = None  # type: ignore[assignment]


DEFAULT_REGION = "us-central1"
DEFAULT_SECRET_ID = "fitness-agent-api-key"
DEFAULT_SESSION_DB_PATH = "./data/fitness_sessions.db"
DEFAULT_DATA_DIR = "./data/programs"


@dataclass(frozen=True)
class AgentRuntimeConfig:
    """Validated runtime settings for the Personal Fitness Program Creator."""

    gcp_project_id: str
    gcp_location: str
    secret_id: str
    session_db_path: str
    programs_output_dir: str
    use_vertex_ai: bool
    enable_cloud_trace: bool
    api_key_configured: bool


def fetch_secret(
    secret_id: str,
    env_var: str | None = None,
    project_id: str | None = None,
    version: str = "latest",
    client: Any | None = None,
) -> str | None:
    """Loads a secret from GCP Secret Manager with safe os.environ.get fallback.

    Never hardcodes or logs secret payloads. When ``client`` is provided or a
    GCP ``project_id`` is configured (and ``FITNESS_USE_LOCAL_ENV_ONLY`` is not
    set to ``true``), attempts ``access_secret_version`` first before falling
    back to ``os.environ.get``.

    Args:
        secret_id: Secret Manager secret identifier (e.g. ``fitness-agent-api-key``).
        env_var: Optional local environment variable name fallback. Defaults to
            the upper-cased snake_case version of ``secret_id``.
        project_id: Optional GCP project ID; defaults to ``GOOGLE_CLOUD_PROJECT``.
        version: Secret Manager version alias or number (defaults to ``"latest"``).
        client: Optional pre-built ``SecretManagerServiceClient`` (or test double).

    Returns:
        Secret string value if found in Secret Manager or environment, else ``None``.
    """
    fallback_env = env_var or secret_id.upper().replace("-", "_")
    resolved_project = (project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")).strip()
    local_only = os.environ.get("FITNESS_USE_LOCAL_ENV_ONLY", "").strip().lower() == "true"

    if not local_only and resolved_project:
        sm_client = client
        if sm_client is None and SecretManagerServiceClient is not None:
            try:
                sm_client = SecretManagerServiceClient()
            except Exception:  # pragma: no cover - offline without ADC
                sm_client = None

        if sm_client is not None:
            resource_name = (
                f"projects/{resolved_project}/secrets/{secret_id}/versions/{version}"
            )
            try:
                response = sm_client.access_secret_version(request={"name": resource_name})
                payload_bytes = response.payload.data
                decoded = (
                    payload_bytes.decode("utf-8")
                    if isinstance(payload_bytes, (bytes, bytearray))
                    else str(payload_bytes)
                ).strip()
                if decoded:
                    return decoded
            except Exception:
                # Fall back cleanly to local environment variable during local dev/tests.
                pass

    env_value = os.environ.get(fallback_env)
    return env_value.strip() if isinstance(env_value, str) and env_value.strip() else None


def load_runtime_config(secret_client: Any | None = None) -> AgentRuntimeConfig:
    """Loads environment and Secret Manager runtime configuration without leaking secrets.

    Args:
        secret_client: Optional ``SecretManagerServiceClient`` (or mock) for tests.

    Returns:
        Frozen ``AgentRuntimeConfig`` instance.
    """
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", DEFAULT_REGION).strip() or DEFAULT_REGION
    secret_id = os.environ.get("FITNESS_SECRET_ID", DEFAULT_SECRET_ID).strip() or DEFAULT_SECRET_ID
    session_db_path = (
        os.environ.get("FITNESS_SESSION_DB_PATH", DEFAULT_SESSION_DB_PATH).strip()
        or DEFAULT_SESSION_DB_PATH
    )
    programs_output_dir = (
        os.environ.get("FITNESS_DATA_DIR", DEFAULT_DATA_DIR).strip() or DEFAULT_DATA_DIR
    )
    use_vertex_ai = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "TRUE").strip().upper() == "TRUE"
    enable_cloud_trace = (
        os.environ.get("ENABLE_CLOUD_TRACE", "FALSE").strip().upper() == "TRUE"
    )

    api_key = fetch_secret(
        secret_id=secret_id,
        env_var="GOOGLE_API_KEY",
        project_id=project_id,
        client=secret_client,
    )

    return AgentRuntimeConfig(
        gcp_project_id=project_id,
        gcp_location=location,
        secret_id=secret_id,
        session_db_path=session_db_path,
        programs_output_dir=programs_output_dir,
        use_vertex_ai=use_vertex_ai,
        enable_cloud_trace=enable_cloud_trace,
        api_key_configured=bool(api_key),
    )
