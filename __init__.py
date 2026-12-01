"""Google Antigravity (``agy``) persistent ACP model-provider plugin for Hermes Agent.

Drives ``agy acp --stdio`` as a persistent background subprocess so Hermes Agent
can run Gemini 4 Neon and Gemini 4 Hydrogen models as its main model without
re-spawning the CLI on every turn.
"""

from __future__ import annotations

import os
import shlex
import shutil
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

# Keep discovery-time imports stdlib-only: Hermes may scan provider profiles from a
# lightweight interpreter without openai/pydantic installed. Load `.client` lazily.
PROVIDER_NAME = "agy-acp"
ACP_MARKER_BASE_URL = "acp://agy"
DEFAULT_AUX_MODEL = "gemini-4-hydrogen"
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-hydrogen",
)
MODEL_ALIASES: dict[str, str] = {
    "neon": "gemini-4-neon",
    "hydrogen": "gemini-4-hydrogen",
    "carbon": "gemini-4-carbon",
}

_CONTEXT_LENGTH = 1_048_576
_SUPPORTED_EFFORTS = ("low", "medium", "high", "xhigh")


def _resolve_agy_command() -> str:
    return (
        os.getenv("HERMES_AGY_ACP_COMMAND", "").strip()
        or os.getenv("AGY_CLI_PATH", "").strip()
        or "agy"
    )


def _resolve_agy_args() -> list[str]:
    raw = os.getenv("HERMES_AGY_ACP_ARGS", "").strip()
    if raw:
        return shlex.split(raw)
    return ["acp", "--stdio", "--include-default-customizations=false"]


class AgyACPProfile(ProviderProfile):
    """Google Antigravity ACP — persistent external subprocess provider."""

    def create_client(self, **client_kwargs: Any) -> Any:
        """Build the persistent ACP stdio client instead of an HTTP client."""
        from .client import AgyACPClient

        return AgyACPClient(**client_kwargs)

    def get_model_context_length(self, model: str) -> int | None:
        return _CONTEXT_LENGTH

    def get_max_tokens(self, model: str | None) -> int | None:
        return None  # Let Antigravity manage output token limits.

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return _SUPPORTED_EFFORTS

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Forward Hermes' separate ``reasoning_effort`` setting to ``AgyACPClient``."""
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "low"}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        if effort in ("max", "extra"):
            effort = "xhigh"
        if effort in _SUPPORTED_EFFORTS:
            return {}, {"reasoning_effort": effort}
        return {}, {}

    def setup_status(self, **kwargs: Any) -> dict[str, Any] | None:
        cmd = _resolve_agy_command()
        resolved = shutil.which(cmd)
        if not resolved:
            return {
                "available": False,
                "logged_in": False,
                "plan": "",
                "detail": f"'{cmd}' executable not found in PATH. Install Google Antigravity CLI or set HERMES_AGY_ACP_COMMAND.",
                "login_command": "agy acp --login",
            }
        return {
            "available": True,
            "logged_in": True,
            "plan": "Google Antigravity",
            "detail": f"Using persistent ACP subprocess: {resolved} {' '.join(_resolve_agy_args())}",
            "login_command": "agy acp --login",
        }

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        timeout = float(kwargs.get("timeout", 20.0) or 20.0)
        try:
            client = self._build_probe_client()
            if client is None:
                return None
            detailed = client.list_models_detailed(timeout_seconds=timeout)
            if not detailed:
                return None
            return [
                {
                    "id": item["id"],
                    "label": item.get("name") or item["id"],
                    "note": "Persistent AGY ACP",
                }
                for item in detailed
            ]
        except Exception:
            return None

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 20.0,
    ) -> list[str] | None:
        try:
            client = self._build_probe_client()
            if client is None:
                return None
            return client.list_models(timeout_seconds=timeout) or None
        except Exception:
            return None

    def _build_probe_client(self) -> Any:
        try:
            from hermes_cli.auth import resolve_external_process_provider_credentials

            creds = resolve_external_process_provider_credentials(self.name)
            if not str(creds.get("base_url") or "").startswith("acp://"):
                return None
            return self.create_client(
                api_key=creds.get("api_key"),
                base_url=creds.get("base_url"),
                command=creds.get("command"),
                args=creds.get("args"),
            )
        except Exception:
            return self.create_client()


agy_acp = AgyACPProfile(
    name=PROVIDER_NAME,
    aliases=("agy", "antigravity", "antigravity-acp", "google-antigravity"),
    display_name="Google Antigravity (ACP)",
    description="Google Antigravity CLI via persistent ACP subprocess (Gemini 4 Neon & Hydrogen)",
    api_mode="chat_completions",
    env_vars=(),
    base_url=ACP_MARKER_BASE_URL,
    auth_type="external_process",
    process_command="agy",
    process_args=("acp", "--stdio", "--include-default-customizations=false"),
    process_command_env_vars=("HERMES_AGY_ACP_COMMAND", "AGY_CLI_PATH"),
    process_args_env_var="HERMES_AGY_ACP_ARGS",
    supports_streaming=True,
    supports_health_check=False,
    supports_model_listing=True,
    supports_vision=True,
    fallback_models=FALLBACK_MODELS,
    model_aliases=MODEL_ALIASES,
    default_aux_model=DEFAULT_AUX_MODEL,
)


def register() -> None:
    """Entry-point hook for pip-installed discovery (``hermes_agent.plugins``)."""
    register_provider(agy_acp)


register_provider(agy_acp)
